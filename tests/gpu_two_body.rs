//! `GpuTwoBody` against the CPU `TwoBody`. Skipped, with a notice, when no
//! GPU adapter exists, unless `REQUIRE_GPU` is set.
#![cfg(feature = "wgpu")]

use proptest::prelude::*;
use voronota_ltr::{Ball, GpuTwoBody, RigidPose, TwoBody};

mod fixture;
use fixture::{device, protein};

fn gpu(body: &TwoBody) -> Option<GpuTwoBody> {
    let (device, queue) = device()?;
    Some(GpuTwoBody::new(device, queue, body.clone()).unwrap())
}

fn gpu_and_cpu(body: &TwoBody, poses: &[RigidPose]) -> Option<(Vec<f64>, Vec<f64>)> {
    let areas = pollster::block_on(gpu(body)?.areas(poses)).unwrap();
    Some((areas, body.areas(poses)))
}

fn weighted_dimer(wa: &[f64], wb: &[f64]) -> TwoBody {
    let (balls, selected) = protein();
    TwoBody::new(&balls, &balls, &selected, &selected, 1.4)
        .unwrap()
        .with_weights(wa, wb)
        .unwrap()
}

/// V1: |Δ| ≤ 1e-3·A + 0.05 Å².
fn assert_close(gpu: &[f64], cpu: &[f64]) {
    assert_close_weighted(gpu, cpu, 1.0);
}

/// W1: as V1, the absolute term scaled by the largest weight.
fn assert_close_weighted(gpu: &[f64], cpu: &[f64], w_max: f64) {
    assert_eq!(gpu.len(), cpu.len());
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        assert!(
            (g - c).abs() <= 1e-3 * c + 0.05 * w_max,
            "pose {i}: GPU {g} vs CPU {c}"
        );
    }
}

/// Deterministic dense cluster: `n` balls of radius 1–2.5 Å packed in a
/// sphere of radius 9 Å, so faces are cut many times; every other one selected.
fn cluster(n: usize, seed: u64) -> (Vec<Ball>, Vec<bool>) {
    let mut s = seed;
    let mut next = || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut balls = Vec::new();
    while balls.len() < n {
        let p = [2.0 * next() - 1.0, 2.0 * next() - 1.0, 2.0 * next() - 1.0];
        if p.iter().map(|x| x * x).sum::<f64>() <= 1.0 {
            balls.push(Ball::new(
                9.0 * p[0],
                9.0 * p[1],
                9.0 * p[2],
                1.0 + 1.5 * next(),
            ));
        }
    }
    let selected = (0..n).map(|i| i % 2 == 0).collect();
    (balls, selected)
}

/// A random rotation, and B's centroid at distance `r` in a random direction.
fn poses(r: std::ops::Range<f64>) -> impl Strategy<Value = RigidPose> {
    (
        prop::array::uniform4(-1.0..1.0f64),
        prop::array::uniform3(-1.0..1.0f64),
        r,
    )
        .prop_filter_map("degenerate direction", |(q, d, r)| {
            let nq = q.iter().map(|x| x * x).sum::<f64>().sqrt();
            let nd = d.iter().map(|x| x * x).sum::<f64>().sqrt();
            (nq > 0.1 && nd > 0.1)
                .then(|| RigidPose::new(q.map(|x| x / nq), d.map(|x| r * x / nd)).unwrap())
        })
}

/// One weight per ball, a third of them zero.
fn weights(n: usize, max: f64) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(prop_oneof![1 => Just(0.0), 2 => 0.0..max], n)
}

/// Two isolated probe-inflated spheres, R = 4.4 Å at d = 6 Å, meet on a
/// disc of radius² 4.4² − 3² = 10.36 Å².
#[test]
fn isolated_pair_is_the_radical_disc() {
    let one = [Ball::new(0.0, 0.0, 0.0, 3.0)];
    let body = TwoBody::new(&one, &one, &[true], &[true], 1.4).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let pose = RigidPose::new([1.0, 0.0, 0.0, 0.0], [0.0, 6.0, 0.0]).unwrap();
    let area = pollster::block_on(gpu.areas(&[pose])).unwrap()[0];
    assert!((area - std::f64::consts::PI * 10.36).abs() < 1e-3, "{area}");
}

/// Clipping depends on neighbour order. Here B182 nearly engulfs a and must
/// cut first, as the CPU's sorted neighbour list has it; visited in index
/// order, it is wrongly skipped and the face keeps 4.9 Å².
#[test]
fn engulfing_neighbour_clips_first() {
    let a = [
        Ball::new(-1.734_953_7, 4.413_476_1, -3.604_877_7, 1.867_287_6),
        Ball::new(-4.228_881_6, 5.794_025_0, -1.161_513_8, 2.228_993_8),
        Ball::new(-0.956_722_8, 5.298_709_9, -5.857_882_3, 2.289_458_2),
        Ball::new(-4.182_990_1, 2.857_768_7, -3.688_252_0, 2.132_780_0),
    ];
    let b = [
        Ball::new(-2.228_420_8, 5.700_248_5, -4.116_945_2, 2.333_239_9),
        Ball::new(-0.114_457_0, 5.160_561_6, -1.207_788_1, 2.375_159_3),
        Ball::new(-1.886_180_6, 4.678_425_1, -4.072_963_6, 2.229_560_6),
    ];
    let sel_a = [true, false, false, false];
    let sel_b = [true, false, false];
    let body = TwoBody::new(&a, &b, &sel_a, &sel_b, 1.4).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let pose = [RigidPose::new([1.0, 0.0, 0.0, 0.0], [0.0; 3]).unwrap()];
    assert_eq!(body.areas(&pose), [0.0]);
    assert_eq!(pollster::block_on(gpu.areas(&pose)).unwrap(), [0.0]);
}

/// V2: whether a nearly coincident twin contains a ball is below f32
/// resolution; the kernel must defer such a pair to the CPU, not drop it.
#[test]
fn near_coincident_balls_fall_back_to_cpu() {
    let one = [Ball::new(0.0, 0.0, 0.0, 1.0)];
    let body = TwoBody::new(&one, &one, &[true], &[true], 0.0).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let pose = [RigidPose::new([1.0, 0.0, 0.0, 0.0], [1e-5, 0.0, 0.0]).unwrap()];
    let cpu = body.areas(&pose);
    assert!((cpu[0] - std::f64::consts::PI).abs() < 1e-3, "{cpu:?}");
    assert_eq!(pollster::block_on(gpu.areas(&pose)).unwrap(), cpu);
}

/// V1: c's radical plane with a lies at the a–b disc's distance from a (1 Å),
/// tilted by δ, so it halves the disc (3π → ≈3π/2). For small δ the planes'
/// f32 cosine rounds to 1, which reads as parallel and keeps the whole disc.
#[test]
fn nearly_parallel_plane_still_halves_the_disc() {
    let a = [Ball::new(0.0, 0.0, 0.0, 2.0)];
    for delta in [1e-3, 1e-4, 1e-6] {
        let (c, s) = (f64::cos(delta), f64::sin(delta));
        // (r_a² + d² − r_c²)/2d = (4 + 9 − 7)/6 = 1 Å, as for b.
        let b = [
            Ball::new(2.0, 0.0, 0.0, 2.0),
            Ball::new(3.0 * c, 3.0 * s, 0.0, 7f64.sqrt()),
        ];
        let body = TwoBody::new(&a, &b, &[true], &[true, false], 0.0).unwrap();
        let Some(gpu) = gpu(&body) else { return };
        let pose = [RigidPose::new([1.0, 0.0, 0.0, 0.0], [0.0; 3]).unwrap()];
        let cpu = body.areas(&pose);
        let g = pollster::block_on(gpu.areas(&pose)).unwrap();
        assert!(
            (cpu[0] - 1.5 * std::f64::consts::PI).abs() < 0.01,
            "δ {delta}: {cpu:?}"
        );
        assert_close(&g, &cpu);
    }
}

/// V1: a huge unselected ball sets the kernel's length scale, so two small
/// balls overlap by less than its tolerance. Their disc, π(1 − 0.75²), must
/// not vanish.
#[test]
fn small_balls_beside_a_huge_one_keep_their_contact() {
    let a = [Ball::new(0.0, 0.0, 0.0, 1.0)];
    let b = [
        Ball::new(1.5, 0.0, 0.0, 1.0),
        Ball::new(3000.0, 0.0, 0.0, 1000.0),
    ];
    let body = TwoBody::new(&a, &b, &[true], &[true, false], 0.0).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let pose = [RigidPose::new([1.0, 0.0, 0.0, 0.0], [0.0; 3]).unwrap()];
    let cpu = body.areas(&pose);
    assert!(
        (cpu[0] - std::f64::consts::PI * 0.4375).abs() < 1e-9,
        "{cpu:?}"
    );
    assert_close(&pollster::block_on(gpu.areas(&pose)).unwrap(), &cpu);
}

/// V3: beyond reach the area is exactly zero; results follow pose order.
#[test]
fn far_poses_are_zero_and_order_is_kept() {
    let (balls, selected) = protein();
    let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let at = |x: f64| RigidPose::new([1.0, 0.0, 0.0, 0.0], [x, 0.0, 0.0]).unwrap();
    let poses = [at(500.0), at(24.0), at(28.0), at(500.0), at(32.0)];
    let areas = pollster::block_on(gpu.areas(&poses)).unwrap();
    assert_eq!((areas[0], areas[3]), (0.0, 0.0));
    let reversed: Vec<RigidPose> = poses.iter().rev().copied().collect();
    let mut back = pollster::block_on(gpu.areas(&reversed)).unwrap();
    back.reverse();
    assert_eq!(areas, back);
    assert_close(&areas, &body.areas(&poses));
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// V1 on a coarse-grained protein dimer, from overlap to just touching.
    #[test]
    fn gpu_matches_cpu_on_protein(poses in prop::collection::vec(poses(18.0..40.0), 32)) {
        let (balls, selected) = protein();
        let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
        let Some(gpu) = gpu(&body) else { return Ok(()) };
        assert_close(&pollster::block_on(gpu.areas(&poses)).unwrap(), &body.areas(&poses));
    }

    /// V1 where faces are cut by many neighbours: dense clusters, interpenetrating.
    #[test]
    fn gpu_matches_cpu_on_dense_cluster(poses in prop::collection::vec(poses(4.0..24.0), 16)) {
        let (a, sa) = cluster(200, 1);
        let (b, sb) = cluster(200, 2);
        let body = TwoBody::new(&a, &b, &sa, &sb, 1.4).unwrap();
        let Some(gpu) = gpu(&body) else { return Ok(()) };
        assert_close(&pollster::block_on(gpu.areas(&poses)).unwrap(), &body.areas(&poses));
    }

    /// W1/W2 on the protein. A and B weigh differently, so swapping them
    /// shows, and the wider poses cull B balls, so misaligned weights do too.
    #[test]
    fn weighted_gpu_matches_cpu_on_protein(
        poses in prop::collection::vec(poses(18.0..40.0), 32),
        wa in weights(protein().0.len(), 1.0),
        wb in weights(protein().0.len(), 5.0),
    ) {
        let body = weighted_dimer(&wa, &wb);
        let Some((got, cpu)) = gpu_and_cpu(&body, &poses) else { return Ok(()) };
        assert_close_weighted(&got, &cpu, 5.0);
    }

    /// W1/W2 on dense clusters.
    #[test]
    fn weighted_gpu_matches_cpu_on_dense_cluster(
        poses in prop::collection::vec(poses(4.0..24.0), 16),
        wa in weights(200, 5.0),
        wb in weights(200, 1.0),
    ) {
        let (a, sa) = cluster(200, 1);
        let (b, sb) = cluster(200, 2);
        let body = TwoBody::new(&a, &b, &sa, &sb, 1.4)
            .unwrap()
            .with_weights(&wa, &wb)
            .unwrap();
        let Some((got, cpu)) = gpu_and_cpu(&body, &poses) else { return Ok(()) };
        assert_close_weighted(&got, &cpu, 5.0);
    }
}

/// V1/V2 in nanometres (CALVADOS' native unit): the kernel's fixed EPS
/// (1e-4, tuned in Å) is scale-dependent, so at 0.1× scale f32 decisions
/// inside the band are neither right nor deferred to the CPU.
#[test]
fn gpu_matches_cpu_in_nanometres() {
    let (balls, selected) = protein();
    let nm: Vec<Ball> = balls
        .iter()
        .map(|b| Ball::new(0.1 * b.x, 0.1 * b.y, 0.1 * b.z, 0.1 * b.r))
        .collect();
    let body = TwoBody::new(&nm, &nm, &selected, &selected, 0.14).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let poses: Vec<RigidPose> = (0..400)
        .map(|k| {
            let k = f64::from(k);
            let dir = [(0.37 * k).cos(), (0.37 * k).sin(), (0.11 * k).cos()];
            fixture::pose([1.0, 0.3 * k, 0.5], 0.7 * k, dir, 1.8 + 0.005 * k)
        })
        .collect();
    let cpu = body.areas(&poses);
    let gpu = pollster::block_on(gpu.areas(&poses)).unwrap();
    // Areas in nm²: scale the Å² tolerance's absolute term by 0.01.
    let bad: Vec<String> = gpu
        .iter()
        .zip(&cpu)
        .enumerate()
        .filter(|(_, (g, c))| (*g - *c).abs() > 1e-3 * *c + 5e-4)
        .map(|(i, (g, c))| format!("{i}: {g:.4} vs {c:.4}"))
        .collect();
    assert!(
        bad.is_empty(),
        "{} of {} poses off: {bad:?}",
        bad.len(),
        cpu.len()
    );
}

/// V1/V2: a neighbour whose a–c radical plane only grazes the a–b disc
/// (here within ~1e-4 Å of tangency) removes ~nothing on the CPU, but the
/// kernel's EPS bands drop the whole disc, without deferring the pose.
#[test]
fn grazing_neighbour_plane_keeps_the_disc() {
    // a, b: R = 2 at d = 2, disc radius √3 in the plane x = 1. c (unselected)
    // puts its radical plane with a tangent to that disc's rim.
    let icr = 3f64.sqrt();
    let cy = 3.5;
    let rc = (3.0 + cy * cy - 2.0 * cy * icr).sqrt();
    let a = [Ball::new(0.0, 0.0, 0.0, 2.0)];
    let b = [Ball::new(0.0, 0.0, 0.0, 2.0), Ball::new(-1.0, cy, 0.0, rc)];
    let body = TwoBody::new(&a, &b, &[true], &[true, false], 0.0).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let poses: Vec<RigidPose> = [-1.5e-4, -1e-4, -5e-5]
        .map(|y| RigidPose::new([1.0, 0.0, 0.0, 0.0], [2.0, y, 0.0]).unwrap())
        .to_vec();
    let cpu = body.areas(&poses);
    // The full disc, 3π Å², to 1e-5.
    assert!(
        cpu.iter()
            .all(|c| (c - 3.0 * std::f64::consts::PI).abs() < 1e-5),
        "{cpu:?}"
    );
    assert_close(&pollster::block_on(gpu.areas(&poses)).unwrap(), &cpu);
}

/// V1: a protein pose (found by CI's proptest) whose small faces have contour
/// points ~0.04 Å apart; merging them as coincident cut 1 % off the area.
#[test]
fn close_contour_points_are_not_merged() {
    let (balls, selected) = protein();
    let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
    let Some(gpu) = gpu(&body) else { return };
    let pose = [RigidPose::new(
        [0.285_686_042, -0.444_996_765, 0.569_312_708, -0.629_479_472],
        [13.221_552_479, -7.778_561_231, -30.583_576_119],
    )
    .unwrap()];
    assert_close(
        &pollster::block_on(gpu.areas(&pose)).unwrap(),
        &body.areas(&pose),
    );
}

/// Protein dimer poses in contact, some with part of B culled.
fn contact_poses() -> Vec<RigidPose> {
    (0..8)
        .map(|k| {
            let k = f64::from(k);
            fixture::pose([1.0, k, 0.5], 0.7 * k, [1.0, 0.2 * k, 0.4], 22.0 + k)
        })
        .collect()
}

/// The protein dimer's GPU and CPU areas at [`contact_poses`].
fn dimer_areas(wa: &[f64], wb: &[f64]) -> Option<(Vec<f64>, Vec<f64>)> {
    gpu_and_cpu(&weighted_dimer(wa, wb), &contact_poses())
}

/// Weights are uploaded relative to the largest, so a uniform 2 runs the
/// weighted kernel at unit weight: exactly twice the unweighted sum, but for
/// the two shaders' codegen.
#[test]
fn uniform_weights_scale_the_unweighted_kernel() {
    let n = protein().0.len();
    let (one, two) = (vec![1.0; n], vec![2.0; n]);
    let Some((plain, _)) = dimer_areas(&one, &one) else {
        return;
    };
    let (doubled, _) = dimer_areas(&two, &two).unwrap();
    assert!(plain.iter().any(|&a| a > 0.0), "{plain:?}");
    for (d, p) in doubled.iter().zip(&plain) {
        assert!((d - 2.0 * p).abs() <= 2e-5 * p, "{d} vs 2 × {p}");
    }
}

// Invariant W6: every weight the CPU accepts works, though f32 can't hold it.
#[test]
fn weights_beyond_f32_range_match_the_cpu() {
    let n = protein().0.len();
    let ramp: Vec<f64> = (0..n).map(|i| (i % 4) as f64 / 3.0).collect();
    for scale in [1e-300, 1e300] {
        let w: Vec<f64> = ramp.iter().map(|w| w * scale).collect();
        let Some((got, cpu)) = dimer_areas(&w, &w) else {
            return;
        };
        assert!(cpu.iter().any(|&a| a > 0.0), "{cpu:?}");
        assert_close_weighted(&got, &cpu, scale);
    }
}

#[test]
fn huge_weights_saturate_and_zero_weights_vanish() {
    let n = protein().0.len();
    let (huge, zero) = (vec![f64::MAX; n], vec![0.0; n]);
    let Some((got, cpu)) = dimer_areas(&huge, &huge) else {
        return;
    };
    assert!(cpu.contains(&f64::INFINITY), "{cpu:?}");
    // The dimer's smallest face stays finite.
    for (g, c) in got.iter().zip(&cpu) {
        // Any g is within an infinite tolerance, so compare infinities exactly.
        let close = c.is_finite() && (g - c).abs() <= 1e-3 * c;
        assert!(g == c || close, "{got:?} vs {cpu:?}");
    }
    let (got, _) = dimer_areas(&zero, &zero).unwrap();
    assert!(got.iter().all(|&a| a == 0.0), "{got:?}");
}

/// W1: a heavy ball far away sets the weight scale, yet the light contact keeps
/// its area, also when its relative weight underflows f32.
#[test]
fn distant_heavy_ball_keeps_a_light_contact() {
    let a = [Ball::new(0.0, 0.0, 0.0, 3.0)];
    let b = [
        Ball::new(6.0, 0.0, 0.0, 3.0),
        Ball::new(100.0, 0.0, 0.0, 3.0),
    ];
    let plain = TwoBody::new(&a, &b, &[true], &[true; 2], 1.4).unwrap();
    let pose = [RigidPose::new([1.0, 0.0, 0.0, 0.0], [0.0; 3]).unwrap()];
    for heavy in [1e20, 1e37, 1e40, 1e100, f64::MAX] {
        let body = plain.clone().with_weights(&[1.0], &[1.0, heavy]).unwrap();
        let Some((got, cpu)) = gpu_and_cpu(&body, &pose) else {
            return;
        };
        assert!((cpu[0] - std::f64::consts::PI * 10.36).abs() < 1e-9);
        assert!(
            (got[0] - cpu[0]).abs() <= 1e-3 * cpu[0],
            "{heavy:e}: {got:?} vs {cpu:?}"
        );
    }
}

// Invariant W4: a huge weight on an unselected ball must not set the scale,
// which would round the selected ones to zero.
#[test]
fn unselected_weights_do_not_set_the_scale() {
    let (_, selected) = protein();
    let w: Vec<f64> = (0..selected.len())
        .map(|i| {
            if selected[i] {
                0.5 + (i % 3) as f64
            } else {
                1e300
            }
        })
        .collect();
    let Some((got, cpu)) = dimer_areas(&w, &w) else {
        return;
    };
    assert_close_weighted(&got, &cpu, 2.5);
}

/// Weights on unselected balls change nothing: the body stays unweighted.
#[test]
fn gpu_accepts_unselected_weights() {
    let Some((device, queue)) = device() else {
        return;
    };
    let (balls, selected) = protein();
    let heavy: Vec<f64> = selected
        .iter()
        .map(|&s| if s { 1.0 } else { 9.0 })
        .collect();
    let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4)
        .unwrap()
        .with_weights(&heavy, &heavy)
        .unwrap();
    let poses = [fixture::pose([1.0, 0.0, 0.5], 0.7, [1.0, 0.0, 0.4], 24.0)];
    let cpu = body.areas(&poses);
    let gpu = GpuTwoBody::new(device, queue, body).unwrap();
    let got = pollster::block_on(gpu.areas(&poses)).unwrap();
    assert!(
        (got[0] - cpu[0]).abs() <= 1e-3 * cpu[0].max(1.0),
        "{got:?} vs {cpu:?}"
    );
}
