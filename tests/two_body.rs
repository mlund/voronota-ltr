//! `TwoBody`: summed selected inter-body contact area over rigid poses.

use std::f64::consts::FRAC_1_SQRT_2;

use proptest::prelude::*;

use voronota_ltr::{Ball, Body, RigidPose, TwoBody, TwoBodyError, compute_contacts_only};

mod fixture;
use fixture::protein;

const IDENTITY: [f64; 4] = [1.0, 0.0, 0.0, 0.0];

fn pose(rotation: [f64; 4], translation: [f64; 3]) -> RigidPose {
    RigidPose::new(rotation, translation).unwrap()
}

/// Same geometry and area as `contacts_only_two_body_reference`, with B
/// given in its own frame and placed by the pose.
#[test]
fn two_body_matches_contacts_only_reference() {
    let a = [Ball::new(0.0, 0.0, 0.0, 1.5), Ball::new(1.0, 0.0, 0.0, 1.5)];
    let b = [Ball::new(0.0, 0.0, 0.0, 2.0), Ball::new(1.0, 0.0, 0.0, 2.0)];
    let body = TwoBody::new(&a, &b, &[true; 2], &[true; 2], 1.4).unwrap();
    let area = body.areas(&[pose(IDENTITY, [4.0, 0.0, 0.0])])[0];
    assert!((area - 23.434_317_700_371_36).abs() < 1e-6, "{area}");
}

/// B is rotated, *then* translated, and the rotation has the right sense. Two
/// probe-inflated spheres of R = 4.4 Å at d = 6 Å meet on a disc of radius²
/// 4.4² − 3² = 10.36 Å²; a wrong sense puts B on top of A, a wrong order puts
/// it at √18 Å.
#[test]
fn pose_rotates_then_translates() {
    let a = [Ball::new(0.0, 0.0, 0.0, 3.0)];
    let b = [Ball::new(3.0, 0.0, 0.0, 3.0)];
    let body = TwoBody::new(&a, &b, &[true], &[true], 1.4).unwrap();
    let quarter_turn_z = [FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2];
    let area = body.areas(&[pose(quarter_turn_z, [0.0, 3.0, 0.0])])[0];
    assert!((area - std::f64::consts::PI * 10.36).abs() < 1e-9, "{area}");
}

/// Culling beads far from the other body must not change any area: compare
/// against one tessellation of every bead of both bodies.
#[test]
fn culling_is_exact_on_protein_dimer() {
    let (balls, selected) = protein();
    let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
    let poses: Vec<RigidPose> = [22.0, 26.0, 30.0, 34.0]
        .into_iter()
        .enumerate()
        .map(|(k, r)| {
            let k = k as f64;
            let dir = [(0.3 * k).cos(), (0.3 * k).sin(), 0.4];
            fixture::pose([1.0, k, 0.5], 0.7 + k, dir, r)
        })
        .collect();
    let areas = body.areas(&poses);
    assert!(areas.iter().filter(|&&a| a > 0.0).count() >= 2, "{areas:?}");

    for (p, area) in poses.iter().zip(areas) {
        let placed_b = balls.iter().map(|b| {
            let [x, y, z] = p.place([b.x, b.y, b.z]);
            Ball::new(x, y, z, b.r)
        });
        let all: Vec<Ball> = balls.iter().copied().chain(placed_b).collect();
        let n = balls.len();
        let groups: Vec<i32> = (0..2 * n).map(|i| i32::from(i >= n)).collect();
        let picked = |i: usize| selected[i % n];
        let expected: f64 = compute_contacts_only(&all, 1.4, None, Some(&groups))
            .iter()
            .filter(|c| picked(c.id_a) && picked(c.id_b))
            .map(|c| c.area)
            .sum();
        assert!((area - expected).abs() < 1e-9, "{area} vs {expected}");
    }
}

/// Beyond reach the area is zero, not a rounding residue.
#[test]
fn far_poses_are_exactly_zero() {
    let (balls, selected) = protein();
    let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
    let areas = body.areas(&[pose(IDENTITY, [500.0, 0.0, 0.0])]);
    assert_eq!(areas, [0.0]);
}

#[test]
fn two_body_rejects_bad_input() {
    let ok = [Ball::new(0.0, 0.0, 0.0, 1.0)];
    let new = |a: &[Ball], sa: &[bool], sb: &[bool], probe| TwoBody::new(a, &ok, sa, sb, probe);

    let nan = [Ball::new(f64::NAN, 0.0, 0.0, 1.0)];
    let flat = [Ball::new(0.0, 0.0, 0.0, 0.0)];
    assert!(matches!(
        new(&nan, &[true], &[true], 1.4),
        Err(TwoBodyError::InvalidBall {
            body: Body::A,
            index: 0
        })
    ));
    assert!(matches!(
        new(&flat, &[true], &[true], 1.4),
        Err(TwoBodyError::InvalidBall {
            body: Body::A,
            index: 0
        })
    ));
    assert!(matches!(
        new(&ok, &[true], &[true], -0.1),
        Err(TwoBodyError::InvalidProbe(_))
    ));
    assert!(matches!(
        new(&ok, &[true, true], &[true], 1.4),
        Err(TwoBodyError::MaskLength { body: Body::A, .. })
    ));
    // Else every area is zero, without a word.
    assert!(matches!(
        new(&ok, &[true], &[false], 1.4),
        Err(TwoBodyError::NothingSelected { body: Body::B })
    ));
    assert!(new(&ok, &[true], &[true], 0.0).is_ok());
}

#[test]
fn rigid_pose_rejects_bad_input() {
    assert!(RigidPose::new([2.0, 0.0, 0.0, 0.0], [0.0; 3]).is_err());
    assert!(RigidPose::new([f64::NAN, 0.0, 0.0, 0.0], [0.0; 3]).is_err());
    assert!(RigidPose::new(IDENTITY, [0.0, f64::INFINITY, 0.0]).is_err());
}

fn protein_poses() -> Vec<RigidPose> {
    [22.0, 26.0, 30.0]
        .into_iter()
        .enumerate()
        .map(|(k, r)| {
            let k = k as f64;
            fixture::pose([1.0, k, 0.5], 0.7 + k, [k.cos(), k.sin(), 0.4], r)
        })
        .collect()
}

// Invariant: unit weights leave every area bit-identical.
#[test]
fn unit_weights_are_bit_identical() {
    let (balls, selected) = protein();
    let plain = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
    let ones = vec![1.0; balls.len()];
    let weighted = plain.clone().with_weights(&ones, &ones).unwrap();
    let poses = protein_poses();
    let areas = plain.areas(&poses);
    assert!(areas.iter().any(|&a| a > 0.0), "{areas:?}");
    assert_eq!(weighted.areas(&poses), areas);
    assert!(!weighted.is_weighted());
}

/// A selected pair counts as the mean of its two weights times its area.
#[test]
fn pair_weight_is_the_mean_of_its_balls() {
    let a = [Ball::new(0.0, 0.0, 0.0, 3.0)];
    let b = [Ball::new(0.0, 0.0, 0.0, 3.0)];
    let plain = TwoBody::new(&a, &b, &[true], &[true], 1.4).unwrap();
    let weighted = plain.clone().with_weights(&[0.2], &[0.8]).unwrap();
    let at = [pose(IDENTITY, [6.0, 0.0, 0.0])];
    let full = plain.areas(&at)[0];
    assert!((full - std::f64::consts::PI * 10.36).abs() < 1e-9, "{full}");
    assert!((weighted.areas(&at)[0] - 0.5 * full).abs() < 1e-12);
    assert!(weighted.is_weighted());
}

// Invariant: a weight is finite and ≥ 0, with one per ball.
#[test]
fn with_weights_rejects_bad_weights() {
    let ok = [Ball::new(0.0, 0.0, 0.0, 1.0)];
    let body = TwoBody::new(&ok, &ok, &[true], &[true], 1.4).unwrap();
    let weigh = |wa: &[f64], wb: &[f64]| body.clone().with_weights(wa, wb);
    assert!(matches!(
        weigh(&[1.0, 1.0], &[1.0]),
        Err(TwoBodyError::WeightLength {
            body: Body::A,
            balls: 1,
            weights: 2
        })
    ));
    assert!(matches!(
        weigh(&[1.0], &[f64::NAN]),
        Err(TwoBodyError::InvalidWeight {
            body: Body::B,
            index: 0
        })
    ));
    assert!(matches!(
        weigh(&[-0.1], &[1.0]),
        Err(TwoBodyError::InvalidWeight {
            body: Body::A,
            index: 0
        })
    ));
    assert!(matches!(
        weigh(&[f64::INFINITY], &[1.0]),
        Err(TwoBodyError::InvalidWeight { body: Body::A, .. })
    ));
    assert!(weigh(&[0.0], &[0.0]).is_ok());
}

// Invariant: a pair counts iff both balls are selected; unselected weights
// change nothing.
#[test]
fn unselected_weights_change_nothing() {
    let (balls, selected) = protein();
    let plain = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
    let heavy: Vec<f64> = selected
        .iter()
        .map(|&s| if s { 1.0 } else { 5.0 })
        .collect();
    let weighted = plain.clone().with_weights(&heavy, &heavy).unwrap();
    let poses = protein_poses();
    assert_eq!(weighted.areas(&poses), plain.areas(&poses));
    assert!(!weighted.is_weighted());
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]
    /// Area is linear in a common weight scale.
    #[test]
    fn area_scales_with_weights(
        w0 in 0.0..2.0f64,
        k in 0.1..10.0f64,
    ) {
        let (balls, selected) = protein();
        let n = balls.len();
        let w: Vec<f64> = (0..n).map(|i| w0 + (i % 7) as f64 * 0.1).collect();
        let kw: Vec<f64> = w.iter().map(|x| k * x).collect();
        let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
        let poses = protein_poses();
        let base = body.clone().with_weights(&w, &w).unwrap().areas(&poses);
        let scaled = body.with_weights(&kw, &kw).unwrap().areas(&poses);
        for (s, b) in scaled.iter().zip(&base) {
            prop_assert!((s - k * b).abs() <= 1e-12 * (k * b).abs().max(1.0), "{s} vs {k}·{b}");
        }
    }
}

/// Huge but finite weights saturate to infinity rather than panic.
#[test]
fn huge_weights_saturate() {
    let a = [Ball::new(0.0, 0.0, 0.0, 3.0)];
    let body = TwoBody::new(&a, &a, &[true], &[true], 1.4)
        .unwrap()
        .with_weights(&[f64::MAX], &[f64::MAX])
        .unwrap();
    assert_eq!(
        body.areas(&[pose(IDENTITY, [6.0, 0.0, 0.0])]),
        [f64::INFINITY]
    );
}

/// Culling drops and renumbers balls; each weight must still follow its ball,
/// checked against one unculled tessellation.
#[test]
fn weighted_matches_brute_force() {
    let (balls, selected) = protein();
    let n = balls.len();
    let wa: Vec<f64> = (0..n).map(|i| 0.1 + (i % 5) as f64 * 0.7).collect();
    let wb: Vec<f64> = (0..n).map(|i| 2.0 + (i % 3) as f64 * 1.3).collect();
    let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4)
        .unwrap()
        .with_weights(&wa, &wb)
        .unwrap();
    let poses: Vec<RigidPose> = (0..5)
        .map(|k| {
            let k = f64::from(k);
            fixture::pose(
                [1.0, k, 0.5],
                0.7 + k,
                [(0.3 * k).cos(), (0.3 * k).sin(), 0.4],
                24.0,
            )
        })
        .collect();
    let areas = body.areas(&poses);
    assert!(areas.iter().any(|&a| a > 0.0), "{areas:?}");
    for (p, area) in poses.iter().zip(areas) {
        let placed = balls.iter().map(|b| {
            let [x, y, z] = p.place([b.x, b.y, b.z]);
            Ball::new(x, y, z, b.r)
        });
        let all: Vec<Ball> = balls.iter().copied().chain(placed).collect();
        let groups: Vec<i32> = (0..2 * n).map(|i| i32::from(i >= n)).collect();
        let w = |i: usize| if i < n { wa[i] } else { wb[i - n] };
        let expected: f64 = compute_contacts_only(&all, 1.4, None, Some(&groups))
            .iter()
            .filter(|c| selected[c.id_a % n] && selected[c.id_b % n])
            .map(|c| 0.5 * (w(c.id_a) + w(c.id_b)) * c.area)
            .sum();
        assert!((area - expected).abs() < 1e-9, "{area} vs {expected}");
    }
}

/// A valid weight, however small, is not rounded away.
#[test]
fn subnormal_weights_keep_their_mean() {
    let a = [Ball::new(0.0, 0.0, 0.0, 3.0)];
    let at = [pose(IDENTITY, [6.0, 0.0, 0.0])];
    let plain = TwoBody::new(&a, &a, &[true], &[true], 1.4).unwrap();
    let full = plain.areas(&at)[0];
    let w = f64::from_bits(1); // smallest positive subnormal
    let area = plain.with_weights(&[w], &[w]).unwrap().areas(&at)[0];
    assert!(area > 0.0, "mean weight {w} times area {full} gave {area}");
}

/// The mean of two huge weights does not overflow: on a face under 1 Å² the
/// weighted area stays finite.
#[test]
fn mean_of_huge_weights_stays_finite() {
    let a = [Ball::new(0.0, 0.0, 0.0, 1.0)];
    let at = [pose(IDENTITY, [1.99, 0.0, 0.0])];
    let plain = TwoBody::new(&a, &a, &[true], &[true], 0.0).unwrap();
    let full = plain.areas(&at)[0];
    assert!(full > 0.0 && full < 1.0, "{full}");
    let area = plain
        .with_weights(&[f64::MAX], &[f64::MAX])
        .unwrap()
        .areas(&at)[0];
    let expected = f64::MAX * full;
    assert!(
        (area - expected).abs() <= 1e-12 * expected,
        "{area} vs {expected}"
    );
}
