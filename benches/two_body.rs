//! `TwoBody` areas on the CPU, and with `--features wgpu` on the GPU, for a
//! coarse-grained protein dimer at 10⁴ poses spanning its contact range.

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use std::hint::black_box;
use voronota_ltr::{RigidPose, TwoBody};

#[path = "../tests/fixture/mod.rs"]
mod fixture;

const POSES: usize = 10_000;

/// Deterministic poses: scattered rotations, centroids 20–40 Å apart.
fn poses() -> Vec<RigidPose> {
    (0..POSES)
        .map(|i| {
            let t = i as f64;
            let axis = [(2.4 * t).cos(), (2.4 * t).sin(), (0.7 * t).cos()];
            let dir = [(1.3 * t).cos(), (1.3 * t).sin(), (0.9 * t).sin()];
            fixture::pose(axis, t, dir, 20.0 + 20.0 * (t / POSES as f64))
        })
        .collect()
}

fn bench_two_body(c: &mut Criterion) {
    let (balls, selected) = fixture::protein();
    let body = TwoBody::new(&balls, &balls, &selected, &selected, 1.4).unwrap();
    let poses = poses();
    let mut group = c.benchmark_group("two_body_areas");
    group.sample_size(10);
    group.throughput(Throughput::Elements(POSES as u64));
    group.bench_function("cpu", |b| b.iter(|| body.areas(black_box(&poses))));

    #[cfg(feature = "wgpu")]
    {
        if let Some((device, queue)) = fixture::device() {
            let gpu = voronota_ltr::GpuTwoBody::new(device, queue, body.clone()).unwrap();
            group.bench_function("gpu", |b| {
                b.iter(|| pollster::block_on(gpu.areas(black_box(&poses))).unwrap());
            });
            let weights: Vec<f64> = (0..balls.len()).map(|i| 0.5 + (i % 3) as f64).collect();
            let weighted = body.clone().with_weights(&weights, &weights).unwrap();
            let gpu = voronota_ltr::GpuTwoBody::new(device, queue, weighted).unwrap();
            group.bench_function("gpu_weighted", |b| {
                b.iter(|| pollster::block_on(gpu.areas(black_box(&poses))).unwrap());
            });
        }
    }
    group.finish();
}

criterion_group!(benches, bench_two_body);
criterion_main!(benches);
