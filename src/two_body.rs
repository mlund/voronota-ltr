// Copyright (c) 2026 Kliment Olechnovic and Mikael Lund
// Part of the voronota-ltr project, licensed under the MIT License.
// SPDX-License-Identifier: MIT

//! Contact area between two rigid bodies over many poses of the second.

use std::fmt;

use nalgebra::{Quaternion, UnitQuaternion, Vector3};
use rayon::prelude::*;

use crate::{Ball, compute_contacts_only};

/// Which of the two bodies an error refers to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Body {
    /// The fixed body.
    A,
    /// The body that [`RigidPose`] moves.
    B,
}

/// Invalid input to [`TwoBody`] or [`RigidPose`], or a GPU failure.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TwoBodyError {
    /// A ball has a non-finite coordinate or a radius that is not positive.
    InvalidBall {
        /// Body the ball belongs to.
        body: Body,
        /// Index of the ball within its body.
        index: usize,
    },
    /// The probe radius is negative or not finite.
    InvalidProbe(f64),
    /// A selection mask does not have one entry per ball.
    MaskLength {
        /// Body the mask belongs to.
        body: Body,
        /// Number of balls.
        balls: usize,
        /// Number of mask entries.
        mask: usize,
    },
    /// A body has no selected ball, so every area would be zero.
    NothingSelected {
        /// Body with nothing selected.
        body: Body,
    },
    /// The rotation is not a unit quaternion, or the translation is not finite.
    InvalidPose,
    /// The GPU device failed or was lost.
    #[cfg(feature = "wgpu")]
    Gpu(String),
}

impl fmt::Display for TwoBodyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidBall { body, index } => write!(
                f,
                "ball {index} of body {body:?} needs finite coordinates and a positive radius"
            ),
            Self::InvalidProbe(p) => write!(f, "probe radius {p} must be finite and >= 0"),
            Self::MaskLength { body, balls, mask } => write!(
                f,
                "body {body:?} has {balls} balls but its selection mask has {mask} entries"
            ),
            Self::NothingSelected { body } => write!(f, "no ball of body {body:?} is selected"),
            Self::InvalidPose => {
                write!(f, "a pose needs a unit quaternion and a finite translation")
            }
            #[cfg(feature = "wgpu")]
            Self::Gpu(msg) => write!(f, "GPU: {msg}"),
        }
    }
}

impl std::error::Error for TwoBodyError {}

/// Rotation then translation that places body B in body A's frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RigidPose {
    rotation: UnitQuaternion<f64>,
    translation: Vector3<f64>,
}

impl RigidPose {
    /// `rotation` is a unit quaternion `[w, x, y, z]`; a point p of B lands at
    /// rotation·p + `translation`.
    ///
    /// # Errors
    /// If a component is not finite, or the quaternion's norm is off unity
    /// by more than 1e-6: such a value is a caller's bug, not rounding drift.
    pub fn new(rotation: [f64; 4], translation: [f64; 3]) -> Result<Self, TwoBodyError> {
        let [w, x, y, z] = rotation;
        let q = Quaternion::new(w, x, y, z);
        let finite = rotation.iter().chain(&translation).all(|v| v.is_finite());
        if !finite || (q.norm() - 1.0).abs() > 1e-6 {
            return Err(TwoBodyError::InvalidPose);
        }
        Ok(Self {
            rotation: UnitQuaternion::from_quaternion(q),
            translation: Vector3::from(translation),
        })
    }

    /// Where B's body-frame point `p` lands in A's frame.
    #[must_use]
    pub fn place(&self, p: [f64; 3]) -> [f64; 3] {
        self.place_vector(&Vector3::from(p)).into()
    }

    pub(crate) fn place_vector(&self, p: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * p + self.translation
    }

    /// Unit quaternion as `[w, x, y, z]`.
    #[cfg(feature = "wgpu")]
    pub(crate) fn rotation(&self) -> [f64; 4] {
        let q = self.rotation.quaternion();
        [q.w, q.i, q.j, q.k]
    }
}

/// Two rigid ball sets, and which of their balls' mutual contacts count.
///
/// Every ball of both bodies takes part in the tessellation: unselected balls
/// still trim the contact faces of their neighbours, but only faces between a
/// selected ball of A and a selected ball of B are summed. Contacts within a
/// body are never counted.
#[derive(Debug, Clone)]
pub struct TwoBody {
    pub(crate) a: Vec<Ball>,
    pub(crate) b: Vec<Ball>,
    pub(crate) selected_a: Vec<bool>,
    pub(crate) selected_b: Vec<bool>,
    pub(crate) probe: f64,
    /// Bounding spheres of the ball centres, each in its body's own frame.
    pub(crate) bounds_a: Bound,
    pub(crate) bounds_b: Bound,
    /// 2·(largest radius + probe): a ball farther than this from every ball of
    /// the other body can neither touch it nor trim one of its faces.
    pub(crate) reach: f64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Bound {
    pub(crate) center: Vector3<f64>,
    pub(crate) radius: f64,
}

impl Bound {
    fn of(balls: &[Ball]) -> Self {
        let center = balls
            .iter()
            .map(|b| Vector3::new(b.x, b.y, b.z))
            .sum::<Vector3<f64>>()
            / balls.len() as f64;
        let radius = balls
            .iter()
            .map(|b| (Vector3::new(b.x, b.y, b.z) - center).norm())
            .fold(0.0, f64::max);
        Self { center, radius }
    }
}

impl TwoBody {
    /// Body `a` stays put; `b` is given in its own frame and placed by each
    /// [`RigidPose`]. `probe` is added to every radius.
    ///
    /// # Errors
    /// If a ball has a non-finite coordinate or a radius ≤ 0, the probe is
    /// negative or not finite, a mask's length differs from its body's, or a
    /// body has no selected ball.
    pub fn new(
        a: &[Ball],
        b: &[Ball],
        selected_a: &[bool],
        selected_b: &[bool],
        probe: f64,
    ) -> Result<Self, TwoBodyError> {
        if !(probe.is_finite() && probe >= 0.0) {
            return Err(TwoBodyError::InvalidProbe(probe));
        }
        for (body, balls, mask) in [(Body::A, a, selected_a), (Body::B, b, selected_b)] {
            let bad = |b: &Ball| !([b.x, b.y, b.z, b.r].iter().all(|v| v.is_finite()) && b.r > 0.0);
            if let Some(index) = balls.iter().position(bad) {
                return Err(TwoBodyError::InvalidBall { body, index });
            }
            if mask.len() != balls.len() {
                return Err(TwoBodyError::MaskLength {
                    body,
                    balls: balls.len(),
                    mask: mask.len(),
                });
            }
            if !mask.contains(&true) {
                return Err(TwoBodyError::NothingSelected { body });
            }
        }
        let max_radius = a.iter().chain(b).map(|b| b.r).fold(0.0, f64::max);
        Ok(Self {
            a: a.to_vec(),
            b: b.to_vec(),
            selected_a: selected_a.to_vec(),
            selected_b: selected_b.to_vec(),
            probe,
            bounds_a: Bound::of(a),
            bounds_b: Bound::of(b),
            reach: 2.0 * (max_radius + probe),
        })
    }

    /// Summed contact area (Å² for Å input) between selected balls of A and B,
    /// one per pose, in pose order.
    #[must_use]
    pub fn areas(&self, poses: &[RigidPose]) -> Vec<f64> {
        poses.par_iter().map(|p| self.area(p)).collect()
    }

    fn area(&self, pose: &RigidPose) -> f64 {
        let center_b = pose.place_vector(&self.bounds_b.center);
        if (center_b - self.bounds_a.center).norm()
            > self.bounds_a.radius + self.bounds_b.radius + self.reach
        {
            return 0.0;
        }
        // Balls beyond the other body's bounding sphere plus `reach` change no
        // inter-body face, so leaving them out is exact and shrinks the
        // tessellation at all but the closest separations.
        let near_a = self.bounds_b.radius + self.reach;
        let near_b = self.bounds_a.radius + self.reach;
        let mut balls = Vec::new();
        let mut groups = Vec::new();
        let mut selected = Vec::new();
        for (ball, &sel) in self.a.iter().zip(&self.selected_a) {
            if (Vector3::new(ball.x, ball.y, ball.z) - center_b).norm() <= near_a {
                balls.push(*ball);
                groups.push(0);
                selected.push(sel);
            }
        }
        for (ball, &sel) in self.b.iter().zip(&self.selected_b) {
            let p = pose.place_vector(&Vector3::new(ball.x, ball.y, ball.z));
            if (p - self.bounds_a.center).norm() <= near_b {
                balls.push(Ball::new(p.x, p.y, p.z, ball.r));
                groups.push(1);
                selected.push(sel);
            }
        }
        // A fold from +0.0, since an empty f64 `sum` is −0.0.
        let area = compute_contacts_only(&balls, self.probe, None, Some(&groups))
            .iter()
            .filter(|c| selected[c.id_a] && selected[c.id_b])
            .fold(0.0, |sum, c| sum + c.area);
        debug_assert!(area.is_finite() && area >= 0.0, "contact area {area}");
        area
    }
}
