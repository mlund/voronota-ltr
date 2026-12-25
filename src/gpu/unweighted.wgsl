// Copyright (c) 2026 Kliment Olechnovic and Mikael Lund
// Part of the voronota-ltr project, licensed under the MIT License.
// SPDX-License-Identifier: MIT
//
// `contacts.wgsl`'s weight hooks for a body without weights: no-ops, so it
// pays for no weight buffer or workgroup memory. See weighted.wgsl.

fn keep_weight(slot: u32, i: u32) {}

fn weigh(area: f32, ai: u32, j: u32) -> f32 {
    return area;
}
