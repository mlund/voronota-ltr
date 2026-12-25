// Copyright (c) 2026 Kliment Olechnovic and Mikael Lund
// Part of the voronota-ltr project, licensed under the MIT License.
// SPDX-License-Identifier: MIT

//! [`TwoBody`] areas on a wgpu device, natively or in a browser (WebGPU).

use bytemuck::{Pod, Zeroable};
use nalgebra::Vector3;
use wgpu::util::DeviceExt;

use crate::spheres_searcher::SpheresSearcher;
use crate::two_body::{Body, RigidPose, TwoBody, TwoBodyError};
use crate::types::Sphere;

/// Kernel array sizes, prepended to `contacts.wgsl` by [`pipeline`]. The
/// interface list is sized per body below its cap, since workgroup memory
/// limits how many poses a GPU core runs at once: shrinking it from 768 to
/// 256 makes a protein dimer 4× faster.
const MAX_INTERFACE: u32 = 768;
const MAX_CONTOUR: u32 = 32;
const MAX_NEIGHBOURS: u32 = 48;
const WORKGROUP_SIZE: u32 = 64;
/// Storage buffers the kernel binds; a weighted body adds one.
const STORAGE_BUFFERS: u32 = 5;
/// Poses per dispatch at most: short enough for any driver watchdog. The
/// device's binding limit may lower it.
const MAX_BATCH: usize = 1 << 16;
/// A weight this far below the largest is left to the CPU. Well above f32's
/// 1e-38 underflow, so that its product with a small face is safe too.
const MIN_RELATIVE_WEIGHT: f64 = 1e-30;
/// Workgroups per dispatch dimension, WebGPU's guaranteed minimum.
const MAX_GROUPS_X: u32 = 65_535;

/// The kernel's output for a pose it flags: −flag, never a valid area.
#[cfg(test)]
const FLAG_INTERFACE: f32 = -1.0;
#[cfg(test)]
const FLAG_PAIR: f32 = -2.0;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    n_sel_a: u32,
    near_b: f32,
    near_a: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuPose {
    q: [f32; 4],
    t: [f32; 4],
}

/// [`TwoBody`] whose areas are computed on a GPU.
///
/// Results agree with [`TwoBody::areas`] to f32 rounding. A pose the kernel
/// can't hold (too many B balls near A, too complex a contact face, or weights
/// spanning more than f32's range) is recomputed on the CPU, so no area is
/// ever truncated.
pub struct GpuTwoBody {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    a_balls: wgpu::Buffer,
    b_balls: wgpu::Buffer,
    a_ids: wgpu::Buffer,
    /// Bound only for a weighted body, whose kernel differs.
    weights: Option<wgpu::Buffer>,
    /// The weight that the kernel's areas are relative to.
    scale: f64,
    /// The CPU fallback, and the source of the frames poses are mapped into.
    body: TwoBody,
    /// Poses per dispatch, within the device's binding limit.
    batch: usize,
}

impl GpuTwoBody {
    /// Uploads `body` once; later calls send only poses.
    ///
    /// # Errors
    /// If the device's limits are below what the kernel needs. A weighted body
    /// (see [`TwoBody::is_weighted`]) needs slightly more.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        body: TwoBody,
    ) -> Result<Self, TwoBodyError> {
        Self::with_caps(device, queue, body, MAX_INTERFACE, MAX_CONTOUR)
    }

    /// As [`Self::new`], with smaller kernel arrays so tests can force the
    /// CPU fallback.
    pub(crate) fn with_caps(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        body: TwoBody,
        max_interface: u32,
        max_contour: u32,
    ) -> Result<Self, TwoBodyError> {
        let (weights, scale) = relative_weights(&body).unzip();
        let weighted = weights.is_some();
        // No more B balls than B has can be near A.
        let interface_size = count(body.b.len())
            .next_multiple_of(WORKGROUP_SIZE)
            .min(max_interface);
        // iface (and iface_weight), scan, sums, flag: see the shaders'
        // workgroup variables. WebGPU counts each in multiples of 16 bytes.
        let slot_bytes = if weighted { 20 } else { 16 };
        let workgroup_storage = interface_size * slot_bytes + 2 * WORKGROUP_SIZE * 4 + 16;
        let storage_buffers = STORAGE_BUFFERS + u32::from(weighted);
        let limits = device.limits();
        if limits.max_compute_workgroup_storage_size < workgroup_storage
            || limits.max_storage_buffers_per_shader_stage < storage_buffers
            // The params uniform is bound too.
            || limits.max_bindings_per_bind_group < storage_buffers + 1
            || limits.max_compute_invocations_per_workgroup < WORKGROUP_SIZE
        {
            return Err(TwoBodyError::Gpu(
                "device limits are below the contact kernel's needs".into(),
            ));
        }

        // Radius negated for an unselected B ball: radii are positive, so
        // the sign is free to carry the mask.
        let inflate = |b: &crate::Ball, c: &Vector3<f64>, selected: bool| {
            let r = (b.r + body.probe) as f32;
            [
                (b.x - c.x) as f32,
                (b.y - c.y) as f32,
                (b.z - c.z) as f32,
                if selected { r } else { -r },
            ]
        };
        let a_balls: Vec<[f32; 4]> = body
            .a
            .iter()
            .map(|b| inflate(b, &body.bounds_a.center, true))
            .collect();
        let b_balls: Vec<[f32; 4]> = body
            .b
            .iter()
            .zip(&body.selected_b)
            .map(|(b, &s)| inflate(b, &body.bounds_b.center, s))
            .collect();
        let (a_ids, n_sel_a) = a_index(&body);

        // Checked before any upload, since wgpu panics on an oversized buffer
        // rather than returning an error. Within these limits every count
        // also fits a u32.
        let max_bytes = limits
            .max_storage_buffer_binding_size
            .min(limits.max_buffer_size);
        let largest = [
            16 * a_balls.len(),
            16 * b_balls.len(),
            4 * a_ids.len(),
            4 * weights.as_ref().map_or(0, Vec::len),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let pairs = u64::from(n_sel_a) * u64::from(interface_size);
        let batch = MAX_BATCH.min(usize::try_from(max_bytes / 32).unwrap_or(usize::MAX));
        if largest as u64 > max_bytes || pairs > u64::from(u32::MAX) || batch == 0 {
            return Err(TwoBodyError::Gpu(format!(
                "bodies too large for this device ({largest} B buffer, limit {max_bytes} B; \
                 {pairs} candidate pairs per pose)"
            )));
        }

        let params = Params {
            n_sel_a,
            near_b: (body.bounds_a.radius + body.reach) as f32,
            near_a: (body.bounds_b.radius + body.reach) as f32,
            _pad: 0,
        };

        let init = |label, contents: &[u8], usage| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents,
                usage,
            })
        };
        let storage = wgpu::BufferUsages::STORAGE;
        let (pipeline, layout) = pipeline(device, interface_size, max_contour, weighted);
        Ok(Self {
            device: device.clone(),
            queue: queue.clone(),
            pipeline,
            layout,
            params: init(
                "two-body params",
                bytemuck::bytes_of(&params),
                wgpu::BufferUsages::UNIFORM,
            ),
            a_balls: init("two-body A", bytemuck::cast_slice(&a_balls), storage),
            b_balls: init("two-body B", bytemuck::cast_slice(&b_balls), storage),
            a_ids: init("two-body A ids", bytemuck::cast_slice(&a_ids), storage),
            weights: weights.map(|w| init("two-body weights", bytemuck::cast_slice(&w), storage)),
            scale: scale.unwrap_or(1.0),
            body,
            batch,
        })
    }

    /// Same contract as [`TwoBody::areas`]: one area per pose, in order.
    /// Never blocks in a browser; natively it waits for the device, so
    /// callers may `pollster::block_on` it.
    ///
    /// # Errors
    /// If the device is lost or a readback fails.
    pub async fn areas(&self, poses: &[RigidPose]) -> Result<Vec<f64>, TwoBodyError> {
        let mut areas = Vec::with_capacity(poses.len());
        for chunk in poses.chunks(self.batch) {
            let raw = self.run(chunk).await?;
            areas.extend(raw.into_iter().map(|a| f64::from(a) * self.scale));
        }
        // A flagged pose comes back negative, also when scaled.
        let flagged: Vec<usize> = (0..areas.len()).filter(|&i| areas[i] < 0.0).collect();
        let redo: Vec<RigidPose> = flagged.iter().map(|&i| poses[i]).collect();
        for (i, area) in flagged.into_iter().zip(self.body.areas(&redo)) {
            areas[i] = area;
        }
        // Infinite only if a weighted area exceeds `f64::MAX`, as on the CPU.
        debug_assert!(areas.iter().all(|a| *a >= 0.0));
        Ok(areas)
    }

    /// One dispatch: f32 areas, or −flag for a pose the kernel couldn't do.
    async fn run(&self, poses: &[RigidPose]) -> Result<Vec<f32>, TwoBodyError> {
        let gpu_poses: Vec<GpuPose> = poses.iter().map(|p| self.to_gpu(p)).collect();
        let n = poses.len();
        let size = (n * 4) as u64;
        let poses_buf = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("two-body poses"),
                contents: bytemuck::cast_slice(&gpu_poses),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let out_area = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("two-body areas"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("two-body readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let buffers = [
            &self.params,
            &self.a_balls,
            &self.b_balls,
            &self.a_ids,
            &poses_buf,
            &out_area,
        ];
        let entries: Vec<_> = (0u32..)
            .zip(buffers.into_iter().chain(&self.weights))
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        });

        let n_groups = count(n);
        let groups_x = n_groups.min(MAX_GROUPS_X);
        let groups_y = n_groups.div_ceil(groups_x);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(groups_x, groups_y, 1);
        }
        encoder.copy_buffer_to_buffer(&out_area, 0, &staging, 0, size);
        let submission = self.queue.submit(std::iter::once(encoder.finish()));

        let (sender, mapped) = futures_channel::oneshot::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = sender.send(r);
        });
        // A browser maps by itself; a native device only when polled.
        #[cfg(not(target_arch = "wasm32"))]
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: None,
            })
            .map_err(gpu_error)?;
        #[cfg(target_arch = "wasm32")]
        let _ = submission;
        mapped
            .await
            .map_err(|_| TwoBodyError::Gpu("the GPU was lost".into()))?
            .map_err(gpu_error)?;
        let areas = {
            let view = staging.slice(..).get_mapped_range().map_err(gpu_error)?;
            bytemuck::pod_collect_to_vec::<u8, f32>(&view)
        };
        staging.unmap();
        Ok(areas)
    }

    /// The pose in the kernel's frames: both bodies centred on their centroids.
    fn to_gpu(&self, pose: &RigidPose) -> GpuPose {
        let [w, x, y, z] = pose.rotation();
        // x_A = q·(p' + c_B) + t, and the kernel's A frame is shifted by −c_A.
        let t = pose.place_vector(&self.body.bounds_b.center) - self.body.bounds_a.center;
        GpuPose {
            q: [x as f32, y as f32, z as f32, w as f32],
            t: [t.x as f32, t.y as f32, t.z as f32, 0.0],
        }
    }
}

fn gpu_error(e: impl std::fmt::Display) -> TwoBodyError {
    TwoBodyError::Gpu(e.to_string())
}

/// Saturates, but a body whose counts overflow a u32 fails the buffer-size
/// check in [`GpuTwoBody::with_caps`] before any count reaches the GPU.
fn count(n: usize) -> u32 {
    u32::try_from(n).unwrap_or(u32::MAX)
}

/// `[selected unhidden A ids][CSR starts, n_a + 1][CSR entries]`, where each
/// ball's entries are its A neighbours as the CPU searcher finds them, and
/// the number of selected ids.
fn a_index(body: &TwoBody) -> (Vec<u32>, u32) {
    let spheres: Vec<Sphere> = body
        .a
        .iter()
        .map(|b| Sphere::from_ball(b, body.probe))
        .collect();
    let searcher = SpheresSearcher::new(spheres);
    let collisions: Vec<_> = (0..body.a.len())
        .map(|i| searcher.find_colliding_ids(i, true))
        .collect();
    let mut ids: Vec<u32> = (0..body.a.len())
        .filter(|&i| body.selected_a[i] && !collisions[i].excluded)
        .map(count)
        .collect();
    let n_sel = count(ids.len());
    let entries_start = ids.len() + body.a.len() + 1;
    let mut start = entries_start;
    for c in &collisions {
        ids.push(count(start));
        start += c.colliding_ids.len();
    }
    ids.push(count(start));
    for c in &collisions {
        ids.extend(c.colliding_ids.iter().map(|v| count(v.index)));
    }
    (ids, n_sel)
}

/// `[A weights][B weights]` relative to the largest, and that largest weight;
/// None if unweighted. Relative, since a valid f64 weight may overflow f32; one
/// that would underflow instead is −1, which defers its contacts to the CPU.
fn relative_weights(body: &TwoBody) -> Option<(Vec<f32>, f64)> {
    if !body.is_weighted() {
        return None;
    }
    // Unselected balls enter no sum, so they must not set the scale either.
    let picks = || {
        body.picks(Body::A)
            .chain(body.picks(Body::B))
            .map(|w| w.unwrap_or(0.0))
    };
    let largest = picks().fold(0.0, f64::max);
    let scale = if largest > 0.0 { largest } else { 1.0 };
    let relative = |w: f64| match w / scale {
        r if w > 0.0 && r < MIN_RELATIVE_WEIGHT => -1.0,
        r => r as f32,
    };
    Some((picks().map(relative).collect(), scale))
}

/// The kernel with its array sizes; the shader declares none of its own.
fn pipeline(
    device: &wgpu::Device,
    interface_size: u32,
    contour_size: u32,
    weighted: bool,
) -> (wgpu::ComputePipeline, wgpu::BindGroupLayout) {
    let weight_hooks = if weighted {
        include_str!("weighted.wgsl")
    } else {
        include_str!("unweighted.wgsl")
    };
    let source = format!(
        "const WG: u32 = {WORKGROUP_SIZE}u;\n\
         const MAX_INTERFACE: u32 = {interface_size}u;\n\
         const MAX_CONTOUR: u32 = {contour_size}u;\n\
         const MAX_NEIGHBOURS: u32 = {MAX_NEIGHBOURS}u;\n{}\n{weight_hooks}",
        include_str!("contacts.wgsl")
    );
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let read = wgpu::BufferBindingType::Storage { read_only: true };
    let write = wgpu::BufferBindingType::Storage { read_only: false };
    let mut entries = vec![entry(0, wgpu::BufferBindingType::Uniform)];
    entries.extend((1..=4).map(|b| entry(b, read)));
    entries.push(entry(5, write));
    entries.extend(weighted.then(|| entry(6, read)));
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("two-body contacts"),
        entries: &entries,
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("two-body contacts"),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("two-body contacts"),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("two-body contacts"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    (pipeline, layout)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Ball;

    fn device() -> Option<(wgpu::Device, wgpu::Queue)> {
        device_with(wgpu::Limits::default())
    }

    /// None, with a notice, without a GPU, unless `REQUIRE_GPU` is set.
    fn device_with(required_limits: wgpu::Limits) -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let descriptor = wgpu::DeviceDescriptor {
            required_limits,
            ..Default::default()
        };
        let device = pollster::block_on(instance.request_adapter(&Default::default()))
            .ok()
            .and_then(|adapter| pollster::block_on(adapter.request_device(&descriptor)).ok());
        if device.is_none() {
            assert!(
                std::env::var_os("REQUIRE_GPU").is_none(),
                "REQUIRE_GPU set, but no device"
            );
            eprintln!("no GPU device: skipping GPU test");
        }
        device
    }

    /// Two 3×3×3 lattices of touching balls, face to face.
    fn lattices() -> (TwoBody, Vec<RigidPose>) {
        let lattice: Vec<Ball> = (0..27)
            .map(|i| {
                let [x, y, z] = [i % 3, (i / 3) % 3, i / 9].map(|k| 3.0 * f64::from(k));
                Ball::new(x - 3.0, y - 3.0, z - 3.0, 1.6)
            })
            .collect();
        let all = vec![true; lattice.len()];
        let body = TwoBody::new(&lattice, &lattice, &all, &all, 1.4).unwrap();
        let poses = [8.5, 9.0, 9.5]
            .map(|x| RigidPose::new([1.0, 0.0, 0.0, 0.0], [x, 0.4, -0.3]).unwrap())
            .to_vec();
        (body, poses)
    }

    // Invariant V2: a pose the kernel can't hold is flagged and its area
    // recomputed on the CPU, never truncated.
    #[test]
    fn overflowing_pose_falls_back_to_cpu() {
        assert_overflow_falls_back(lattices());
    }

    // Invariant W5: it is recomputed with its weights, and the kernel's
    // weight scale is not applied to it.
    #[test]
    fn weighted_overflow_falls_back_to_weighted_cpu() {
        assert_overflow_falls_back(weighted_lattices());
    }

    fn assert_overflow_falls_back((body, poses): (TwoBody, Vec<RigidPose>)) {
        let Some((device, queue)) = device() else {
            return;
        };
        let cpu = body.areas(&poses);
        assert!(cpu.iter().all(|&a| a > 0.0), "{cpu:?}");

        // Else the differential tests could pass on the fallback alone.
        let gpu = GpuTwoBody::new(&device, &queue, body.clone()).unwrap();
        let raw = pollster::block_on(gpu.run(&poses)).unwrap();
        assert!(raw.iter().all(|&a| a > 0.0), "{raw:?}");

        for (caps, flag) in [
            ((4, MAX_CONTOUR), FLAG_INTERFACE),
            ((MAX_INTERFACE, 6), FLAG_PAIR),
        ] {
            let gpu = GpuTwoBody::with_caps(&device, &queue, body.clone(), caps.0, caps.1).unwrap();
            let raw = pollster::block_on(gpu.run(&poses)).unwrap();
            assert_eq!(raw, [flag; 3], "caps {caps:?}");
            assert_eq!(pollster::block_on(gpu.areas(&poses)).unwrap(), cpu);
        }
    }

    // wgpu panics on a buffer above the device's limits, so `new` must
    // refuse such a body with an error first.
    #[test]
    fn oversized_body_is_an_error_not_a_panic() {
        let Some((device, queue)) = device_with(wgpu::Limits {
            max_storage_buffer_binding_size: 1024,
            ..wgpu::Limits::default()
        }) else {
            return;
        };
        // 100 balls are 1600 B of f32 vec4s.
        let balls: Vec<Ball> = (0..100)
            .map(|i| Ball::new(3.0 * f64::from(i), 0.0, 0.0, 1.0))
            .collect();
        let all = vec![true; balls.len()];
        let body = TwoBody::new(&balls, &balls, &all, &all, 1.4).unwrap();
        assert!(matches!(
            GpuTwoBody::new(&device, &queue, body),
            Err(TwoBodyError::Gpu(_))
        ));
    }

    // `new` checks only the body's buffers against the device's limits; a
    // pose batch whose buffer exceeds them must also be an error, not a
    // wgpu validation panic.
    #[test]
    fn oversized_pose_batch_is_an_error_not_a_panic() {
        let Some((device, queue)) = device_with(wgpu::Limits {
            max_storage_buffer_binding_size: 1 << 20,
            ..wgpu::Limits::default()
        }) else {
            return;
        };
        let one = [Ball::new(0.0, 0.0, 0.0, 1.0)];
        let body = TwoBody::new(&one, &one, &[true], &[true], 1.4).unwrap();
        let gpu = GpuTwoBody::new(&device, &queue, body).unwrap();
        // 40 000 poses are 1.28 MB of GpuPose, above the 1 MiB binding limit.
        let poses = vec![RigidPose::new([1.0, 0.0, 0.0, 0.0], [3.0, 0.0, 0.0]).unwrap(); 40_000];
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pollster::block_on(gpu.areas(&poses))
        }));
        assert!(
            result.is_ok(),
            "areas panicked instead of returning an error"
        );
    }

    // WebGL-class (downlevel) devices offer four storage buffers; the kernel
    // binds five, so `new` must refuse rather than panic in layout creation.
    #[test]
    fn downlevel_device_is_an_error_not_a_panic() {
        let Some((device, queue)) = device_with(wgpu::Limits::downlevel_defaults()) else {
            return;
        };
        let one = [Ball::new(0.0, 0.0, 0.0, 1.0)];
        let body = TwoBody::new(&one, &one, &[true], &[true], 1.4).unwrap();
        assert!(matches!(
            GpuTwoBody::new(&device, &queue, body),
            Err(TwoBodyError::Gpu(_))
        ));
    }

    /// [`lattices`] with distinct weights for A and B.
    fn weighted_lattices() -> (TwoBody, Vec<RigidPose>) {
        let (body, poses) = lattices();
        let wa: Vec<f64> = (0..27).map(|i| f64::from(i % 4)).collect();
        let wb: Vec<f64> = (0..27).map(|i| 7.0 - f64::from(i % 5)).collect();
        (body.with_weights(&wa, &wb).unwrap(), poses)
    }

    // Invariant W7: weights need one more storage buffer and more workgroup
    // memory; a device with room for the plain kernel only must refuse them
    // rather than panic.
    #[test]
    fn device_without_room_for_weights_is_an_error_not_a_panic() {
        // 27 balls round up to 64 slots: 1552 B plain, 1808 B weighted.
        let tight = [
            wgpu::Limits {
                max_storage_buffers_per_shader_stage: 5,
                ..wgpu::Limits::default()
            },
            wgpu::Limits {
                max_bindings_per_bind_group: 6,
                ..wgpu::Limits::default()
            },
            wgpu::Limits {
                max_compute_workgroup_storage_size: 1600,
                ..wgpu::Limits::default()
            },
        ];
        for limits in tight {
            let Some((device, queue)) = device_with(limits) else {
                return;
            };
            assert!(GpuTwoBody::new(&device, &queue, lattices().0).is_ok());
            assert!(matches!(
                GpuTwoBody::new(&device, &queue, weighted_lattices().0),
                Err(TwoBodyError::Gpu(_))
            ));
        }
    }

    // The largest interface must still fit WebGPU's guaranteed 16 KiB.
    #[test]
    fn largest_weighted_interface_fits_default_limits() {
        let Some((device, queue)) = device() else {
            return;
        };
        let balls: Vec<Ball> = (0..MAX_INTERFACE + 1)
            .map(|i| Ball::new(3.0 * f64::from(i), 0.0, 0.0, 1.0))
            .collect();
        let all = vec![true; balls.len()];
        let weights = vec![0.5; balls.len()];
        let body = TwoBody::new(&balls, &balls, &all, &all, 1.4)
            .unwrap()
            .with_weights(&weights, &weights)
            .unwrap();
        assert!(GpuTwoBody::new(&device, &queue, body).is_ok());
    }
}
