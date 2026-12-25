// Copyright (c) 2026 Kliment Olechnovic and Mikael Lund
// Part of the voronota-ltr project, licensed under the MIT License.
// SPDX-License-Identifier: MIT
//
// `contacts.wgsl`'s weight hooks for a weighted body. A separate source, as
// any mention of the binding would oblige unweighted bodies to bind it too.

// [A weights][B weights], relative to the largest so sums can't overflow f32;
// negative if too small for f32 on that scale.
@group(0) @binding(6) var<storage, read> weights: array<f32>;

// Weights of the balls in iface.
var<workgroup> iface_weight: array<f32, MAX_INTERFACE>;

// B ball i was placed in iface[slot].
fn keep_weight(slot: u32, i: u32) {
    iface_weight[slot] = weights[arrayLength(&a_balls) + i];
}

// The face between A ball ai and iface[j] counts by its balls' mean weight. If
// f32 can't hold a weight, the pair is deferred to the CPU.
fn weigh(area: f32, ai: u32, j: u32) -> f32 {
    let wa = weights[ai];
    let wb = iface_weight[j];
    if area > 0.0 && min(wa, wb) < 0.0 {
        defer = true;
        return 0.0;
    }
    return 0.5 * (wa + wb) * area;
}
