//! Shared by the two-body tests and benchmark.
#![allow(dead_code)] // each test crate uses a subset

use nalgebra::{Unit, UnitQuaternion, Vector3};
use voronota_ltr::{Ball, RigidPose};

/// 2CDS CALVADOS3 beads centred on their centroid, and whether each is
/// hydrophobic.
pub fn protein() -> (Vec<Ball>, Vec<bool>) {
    const HYDROPHOBIC: [&str; 9] = [
        "ALA", "VAL", "ILE", "LEU", "MET", "PHE", "TRP", "PRO", "GLY",
    ];
    let mut balls = Vec::new();
    let mut selected = Vec::new();
    for line in include_str!("../data/2cds_cg.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let f: Vec<&str> = line.split_whitespace().collect();
        let x: Vec<f64> = f[1..5].iter().map(|s| s.parse().unwrap()).collect();
        balls.push(Ball::new(x[0], x[1], x[2], x[3]));
        selected.push(HYDROPHOBIC.contains(&f[0]));
    }
    let n = balls.len() as f64;
    let c = balls
        .iter()
        .fold([0.0; 3], |c, b| [c[0] + b.x, c[1] + b.y, c[2] + b.z]);
    for b in &mut balls {
        b.x -= c[0] / n;
        b.y -= c[1] / n;
        b.z -= c[2] / n;
    }
    (balls, selected)
}

/// B turned by `angle` about `axis`, its centroid at distance `r` along
/// `dir`; neither vector need be unit.
pub fn pose(axis: [f64; 3], angle: f64, dir: [f64; 3], r: f64) -> RigidPose {
    let q = UnitQuaternion::from_axis_angle(&Unit::new_normalize(Vector3::from(axis)), angle);
    let t = Vector3::from(dir).normalize() * r;
    RigidPose::new([q.w, q.i, q.j, q.k], t.into()).unwrap()
}

/// The default GPU, shared by all tests of a crate; None, with a notice,
/// without one, unless `REQUIRE_GPU` is set (as in CI), so a broken driver
/// can't pass by skipping.
#[cfg(feature = "wgpu")]
pub fn device() -> Option<&'static (wgpu::Device, wgpu::Queue)> {
    use std::sync::OnceLock;
    static DEVICE: OnceLock<Option<(wgpu::Device, wgpu::Queue)>> = OnceLock::new();
    let device = DEVICE.get_or_init(|| {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default())).ok()?;
        pollster::block_on(adapter.request_device(&Default::default())).ok()
    });
    if device.is_none() {
        assert!(
            std::env::var_os("REQUIRE_GPU").is_none(),
            "REQUIRE_GPU set, but no adapter"
        );
        eprintln!("no GPU adapter: skipping");
    }
    device.as_ref()
}
