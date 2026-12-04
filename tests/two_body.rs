//! `TwoBody`: summed selected inter-body contact area over rigid poses.

use std::f64::consts::FRAC_1_SQRT_2;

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
