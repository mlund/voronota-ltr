// Copyright (c) 2026 Kliment Olechnovic and Mikael Lund
// Part of the voronota-ltr project, licensed under the MIT License.
// SPDX-License-Identifier: MIT
//
// Summed selected A–B contact area, optionally weighted, per rigid pose of B;
// one workgroup per pose.
// A port of `clip_contact` (src/contact.rs) to f32. Coordinates are taken
// relative to ball a of each pair, so magnitudes stay near a few reach lengths.
//
// The host prepends WG, MAX_INTERFACE, MAX_CONTOUR and MAX_NEIGHBOURS
// (`src/gpu/mod.rs`, `pipeline`), sizing the arrays below, and appends
// `keep_weight` and `weigh` from weighted.wgsl or unweighted.wgsl.
// f32 stand-in for the CPU's 1e-10; validated against it by the
// differential tests, not derived.
const EPS: f32 = 1e-4;
// sin θ below which a plane near the circle's centre is deferred to the CPU.
const SIN_DEFER: f32 = 1e-3;
const PI: f32 = 3.14159265358979;
const TAU: f32 = 6.28318530717959;
// 1.19 ≈ 1/cos(30°): the starting hexagon contains the circle.
const HEXAGON_SCALE: f32 = 1.19;

const INSIDE: u32 = 0u;
const OUTSIDE: u32 = 1u;

// A flagged pose's output is −flag, which the host recomputes on the CPU.
const FLAG_INTERFACE: u32 = 1u;
// A pair outgrew its contour or neighbour list, or its geometry or weights are
// beyond f32.
const FLAG_PAIR: u32 = 2u;

struct Params {
    // a_ids[n_sel_a + i] is where ball i's neighbour list starts in a_ids.
    n_sel_a: u32,
    // B balls within this of A's centroid (the origin) are kept.
    near_b: f32,
    // A balls within this of B's centroid can take part in a pair.
    near_a: f32,
    _pad: u32,
}

struct Pose {
    // Unit quaternion (x, y, z, w).
    q: vec4<f32>,
    // xyz: B's centroid in A's centroid frame.
    t: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// xyz relative to A's centroid; w = radius + probe.
@group(0) @binding(1) var<storage, read> a_balls: array<vec4<f32>>;
// xyz relative to B's centroid; |w| = radius + probe, negative if unselected.
@group(0) @binding(2) var<storage, read> b_balls: array<vec4<f32>>;
// [selected, unhidden A ids][CSR starts, n_a + 1][CSR entries]
@group(0) @binding(3) var<storage, read> a_ids: array<u32>;
@group(0) @binding(4) var<storage, read> poses: array<Pose>;
@group(0) @binding(5) var<storage, read_write> out_area: array<f32>;

// B balls near A, placed; w as in b_balls.
var<workgroup> iface: array<vec4<f32>, MAX_INTERFACE>;
var<workgroup> scan: array<u32, WG>;
var<workgroup> sums: array<f32, WG>;
var<workgroup> wg_flag: atomic<u32>;

var<private> cp: array<vec3<f32>, MAX_CONTOUR>;
var<private> cl: array<u32, MAX_CONTOUR>;
var<private> cr: array<u32, MAX_CONTOUR>;
var<private> cang: array<f32, MAX_CONTOUR>;
var<private> cst: array<u32, MAX_CONTOUR>;
var<private> cn: u32;
var<private> nb_key: array<f32, MAX_NEIGHBOURS>;
var<private> nb_id: array<u32, MAX_NEIGHBOURS>;
// The pair needs the CPU: it outgrew a private array, or is too close to
// degenerate for f32.
var<private> defer: bool;

// ---- geometry (src/geometry.rs) ----

fn rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let u = q.xyz;
    return v + 2.0 * cross(u, cross(u, v) + q.w * v);
}

fn intersects(ca: vec3<f32>, ra: f32, cb: vec3<f32>, rb: f32) -> bool {
    let d = cb - ca;
    let s = ra + rb;
    return dot(d, d) + EPS < s * s;
}

// Whether sphere a contains sphere b. Within EPS of the boundary f32 can't
// tell what the CPU's 1e-10 would decide (e.g. twins 0.001 Å apart), so the
// pair is deferred to the CPU.
fn contains(ca: vec3<f32>, ra: f32, cb: vec3<f32>, rb: f32) -> bool {
    if ra + EPS < rb {
        return false;
    }
    let d = cb - ca;
    let dr = ra - rb;
    let margin = dot(d, d) - dr * dr;
    if margin > EPS {
        return false;
    }
    if margin < -EPS && ra > rb + EPS {
        return true;
    }
    defer = true;
    return true;
}

fn halfspace(pc: vec3<f32>, n: vec3<f32>, x: vec3<f32>) -> i32 {
    let sd = dot(n, x - pc);
    if sd - EPS > 0.0 {
        return 1;
    }
    if sd + EPS < 0.0 {
        return -1;
    }
    return 0;
}

// Centre of the a–c intersection circle, with a at the origin.
fn radical_center(ra: f32, cc: vec3<f32>, rc: f32) -> vec3<f32> {
    let d = length(cc);
    if d < EPS {
        return vec3<f32>(0.0);
    }
    let cos_g = (ra * ra + d * d - rc * rc) / (2.0 * ra * d);
    return cc * (ra * cos_g / d);
}

fn plane_segment(pc: vec3<f32>, n: vec3<f32>, a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let da = dot(n, a - pc);
    let db = dot(n, b - pc);
    if abs(da - db) < EPS {
        return a;
    }
    return a + (b - a) * (da / (da - db));
}

// The CPU's 1e-10, not EPS: a component of 1e-5 is not zero, and treating
// it as one tilts the starting hexagon out of the contact plane.
fn any_normal(a: vec3<f32>) -> vec3<f32> {
    let zx = abs(a.x) <= 1e-10;
    let zy = abs(a.y) <= 1e-10;
    let zz = abs(a.z) <= 1e-10;
    if !zx && (!zy || !zz) {
        return normalize(cross(a, vec3<f32>(-a.x, a.y, a.z)));
    }
    if !zy && (!zx || !zz) {
        return normalize(cross(a, vec3<f32>(a.x, -a.y, a.z)));
    }
    if !zx {
        return vec3<f32>(0.0, 1.0, 0.0);
    }
    return vec3<f32>(1.0, 0.0, 0.0);
}

// Rodrigues rotation of p about the unit axis k.
fn rotate_axis(k: vec3<f32>, angle: f32, p: vec3<f32>) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return p * c + cross(k, p) * s + k * (dot(k, p) * (1.0 - c));
}

fn directed_angle(o: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    let v1 = normalize(a - o);
    let v2 = normalize(b - o);
    let angle = acos(clamp(dot(v1, v2), -1.0, 1.0));
    if dot(c - o, cross(v1, v2)) >= 0.0 {
        return angle;
    }
    return TAU - angle;
}

fn tri_area(a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> f32 {
    return length(cross(b - a, c - a)) * 0.5;
}

// ---- contour storage ----

fn set_point(i: u32, p: vec3<f32>, left: u32, right: u32) {
    cp[i] = p;
    cl[i] = left;
    cr[i] = right;
    cang[i] = 0.0;
    cst[i] = INSIDE;
}

fn copy_point(dst: u32, src: u32) {
    cp[dst] = cp[src];
    cl[dst] = cl[src];
    cr[dst] = cr[src];
    cang[dst] = cang[src];
    cst[dst] = cst[src];
}

// Insert before `pos`; false, deferring the pair, if full.
fn insert_point(pos: u32, p: vec3<f32>, left: u32, right: u32) -> bool {
    if cn >= MAX_CONTOUR {
        defer = true;
        return false;
    }
    var i = cn;
    while i > pos {
        copy_point(i, i - 1u);
        i -= 1u;
    }
    set_point(pos, p, left, right);
    cn += 1u;
    return true;
}

// Remove [lo, hi).
fn remove_range(lo: u32, hi: u32) {
    let k = hi - lo;
    for (var i = lo; i + k < cn; i += 1u) {
        copy_point(i, i + k);
    }
    cn -= k;
}

// ---- clipping (src/contact.rs) ----

fn init_contour(a_id: u32, icc: vec3<f32>, icr: f32, axis: vec3<f32>) {
    let first = any_normal(axis) * (icr * HEXAGON_SCALE);
    cn = 6u;
    for (var i = 0u; i < 6u; i += 1u) {
        let rotated = rotate_axis(axis, f32(i) * (PI / 3.0), first);
        set_point(i, icc + rotated, a_id, a_id);
    }
}

fn contour_cuttable(cut: vec3<f32>) -> bool {
    let threshold = dot(cut, cut);
    for (var i = 0u; i < cn; i += 1u) {
        if dot(cp[i], cp[i]) >= threshold {
            return true;
        }
    }
    return false;
}

fn is_marked(i: u32, c_id: u32) -> bool {
    return cl[i] == c_id && cr[i] == c_id;
}

fn cut_contour(pc: vec3<f32>, n: vec3<f32>, c_id: u32) {
    if cn < 3u {
        return;
    }
    var start = cn;
    var end = 0u;
    for (var i = 0u; i < cn; i += 1u) {
        if is_marked(i, c_id) {
            if start == cn {
                start = i;
            }
            end = i;
        }
    }
    if start == cn {
        return;
    }
    if start == 0u && end == cn - 1u {
        end = 0u;
        while end + 1u < cn && is_marked(end + 1u, c_id) {
            end += 1u;
        }
        start = cn - 1u;
        while start > 0u && is_marked(start - 1u, c_id) {
            start -= 1u;
        }
    }
    if start == end {
        if !insert_point(start, cp[start], cl[start], cr[start]) {
            return;
        }
        end = start + 1u;
    } else if start < end {
        if start + 1u < end {
            remove_range(start + 1u, end);
        }
        end = start + 1u;
    } else {
        if start + 1u < cn {
            remove_range(start + 1u, cn);
        }
        if end > 0u {
            remove_range(0u, end);
        }
        start = cn - 1u;
        end = 0u;
    }

    var i_left = cn - 1u;
    if start > 0u {
        i_left = start - 1u;
    }
    let left_p = plane_segment(pc, n, cp[start], cp[i_left]);
    let left_l = cr[i_left];
    let left_r = cl[start];
    set_point(start, left_p, left_l, left_r);

    var i_right = 0u;
    if end + 1u < cn {
        i_right = end + 1u;
    }
    let right_p = plane_segment(pc, n, cp[end], cp[i_right]);
    let right_l = cr[end];
    let right_r = cl[i_right];
    set_point(end, right_p, right_l, right_r);

    // Coincident within EPS (a length), so the squared gap is held to EPS².
    let gap = cp[end] - cp[start];
    if !(dot(gap, gap) - EPS * EPS > 0.0) {
        cr[start] = cr[end];
        remove_range(end, end + 1u);
    }
}

fn mark_and_cut(pc: vec3<f32>, n: vec3<f32>, c_id: u32) {
    var outsiders = 0u;
    for (var i = 0u; i < cn; i += 1u) {
        if halfspace(pc, n, cp[i]) >= 0 {
            cl[i] = c_id;
            cr[i] = c_id;
            outsiders += 1u;
        }
    }
    if outsiders == 0u {
        return;
    }
    if outsiders >= cn {
        cn = 0u;
        return;
    }
    cut_contour(pc, n, c_id);
}

fn project_inside_line(o: vec3<f32>, a: vec3<f32>, b: vec3<f32>, res: ptr<function, vec3<f32>>) -> bool {
    let ab = b - a;
    let v = normalize(ab);
    let l = dot(v, o - a);
    if l > 0.0 && l * l <= dot(ab, ab) {
        *res = a + v * l;
        return true;
    }
    return false;
}

fn segment_circle(icc: vec3<f32>, icr: f32, p_in: vec3<f32>, p_out: vec3<f32>, res: ptr<function, vec3<f32>>) -> bool {
    let dist = length(p_in - p_out);
    if dist <= 0.0 {
        return false;
    }
    let v = (p_in - p_out) / dist;
    let s = p_out + v * dot(v, icc - p_out);
    let cs = icc - s;
    let ll = icr * icr - dot(cs, cs);
    if ll >= 0.0 {
        *res = s - v * sqrt(ll);
        return true;
    }
    return false;
}

// Restricts the contour to the circle and sets its arc angles.
fn restrict_to_circle(icc: vec3<f32>, icr: f32, axis: vec3<f32>, a_id: u32) {
    var outsiders = 0u;
    let r2 = icr * icr;
    for (var i = 0u; i < cn; i += 1u) {
        let d = cp[i] - icc;
        if dot(d, d) <= r2 {
            cst[i] = INSIDE;
        } else {
            cst[i] = OUTSIDE;
            outsiders += 1u;
        }
    }
    if outsiders == 0u {
        return;
    }

    var insertions = 0u;
    var i = 0u;
    while i < cn {
        let next = (i + 1u) % cn;
        let s1 = cst[i];
        let s2 = cst[next];
        if s1 == OUTSIDE || s2 == OUTSIDE {
            if s1 == OUTSIDE && s2 == OUTSIDE {
                var mp: vec3<f32>;
                var ip1: vec3<f32>;
                var ip2: vec3<f32>;
                if project_inside_line(icc, cp[i], cp[next], &mp) {
                    let dm = mp - icc;
                    if dot(dm, dm) <= r2 && segment_circle(icc, icr, mp, cp[i], &ip1)
                        && segment_circle(icc, icr, mp, cp[next], &ip2) {
                        let right = cr[i];
                        let left = cl[next];
                        if !insert_point(i + 1u, ip1, a_id, right) || !insert_point(i + 2u, ip2, left, a_id) {
                            return;
                        }
                        insertions += 2u;
                        i += 2u;
                    }
                }
            } else if s1 == OUTSIDE {
                var ip: vec3<f32>;
                if segment_circle(icc, icr, cp[next], cp[i], &ip) {
                    if !insert_point(i + 1u, ip, a_id, cr[i]) {
                        return;
                    }
                    insertions += 1u;
                    i += 1u;
                } else {
                    cl[next] = a_id;
                    cr[next] = cr[i];
                }
            } else {
                var ip: vec3<f32>;
                if segment_circle(icc, icr, cp[i], cp[next], &ip) {
                    if !insert_point(i + 1u, ip, cl[next], a_id) {
                        return;
                    }
                    insertions += 1u;
                    i += 1u;
                } else {
                    cl[i] = cl[next];
                    cr[i] = a_id;
                }
            }
        }
        i += 1u;
    }

    if insertions == 0u {
        cn = 0u;
        return;
    }

    var kept = 0u;
    for (var j = 0u; j < cn; j += 1u) {
        if cst[j] != OUTSIDE {
            copy_point(kept, j);
            kept += 1u;
        }
    }
    cn = kept;
    if cn < 2u {
        cn = 0u;
        return;
    }

    var sum = 0.0;
    for (var j = 0u; j < cn; j += 1u) {
        let next = (j + 1u) % cn;
        if cr[j] == a_id && cl[next] == a_id {
            let angle = directed_angle(icc, cp[j], cp[next], icc + axis);
            cang[j] = angle;
            sum += angle;
        }
    }
    if sum + EPS > TAU || (cn > 2u && abs(sum - TAU) <= EPS) {
        cn = 0u;
        return;
    }
}

fn contour_area(icr: f32) -> f32 {
    var bary = vec3<f32>(0.0);
    for (var i = 0u; i < cn; i += 1u) {
        bary += cp[i];
    }
    bary /= f32(cn);
    var area = 0.0;
    for (var i = 0u; i < cn; i += 1u) {
        let next = (i + 1u) % cn;
        area += tri_area(bary, cp[i], cp[next]);
        if cang[i] > 0.0 {
            area += icr * icr * (cang[i] - sin(cang[i])) * 0.5;
        }
    }
    return area;
}

// `SpheresSearcher`'s sort key: distance from a's centre to the a–c
// intersection circle's plane, a at the origin.
fn order_key(ra: f32, cc: vec3<f32>, rc: f32) -> f32 {
    let d = length(cc);
    if d < EPS {
        return 0.0;
    }
    return (ra * ra + d * d - rc * rc) / (2.0 * d);
}

// Neighbour c of a (a at the origin): trim the a–b contour by the a–c
// radical plane. Returns false when the contact is discarded.
fn clip_by(
    ra: f32, bc: vec3<f32>, rb: f32, icc: vec3<f32>, icr: f32, axis: vec3<f32>,
    a_id: u32, cc: vec3<f32>, rc: f32, c_id: u32, initialized: ptr<function, bool>,
) -> bool {
    if !intersects(icc, icr, cc, rc) || !intersects(bc, rb, cc, rc) {
        return true;
    }
    let origin = vec3<f32>(0.0);
    if contains(cc, rc, origin, ra) || contains(cc, rc, bc, rb) {
        return false;
    }
    let acp = radical_center(ra, cc, rc);
    let acn = normalize(cc);
    // The plane cuts the circle iff l < r·sin θ, θ the planes' angle (the
    // CPU's xl < r without dividing by sin θ). The sine comes from the cross
    // product, as √(1 − cos²) is lost to rounding near parallel. Only a nearly
    // parallel plane near the circle's centre is beyond f32: defer it.
    let sin_val = length(cross(normalize(icc), normalize(acp)));
    let l = abs(dot(acn, icc - acp));
    if sin_val < SIN_DEFER && l < 2.0 * icr * SIN_DEFER {
        defer = true;
        return false;
    }
    if l >= icr * sin_val {
        return halfspace(acp, acn, icc) < 0;
    }
    if !*initialized {
        init_contour(a_id, icc, icr, axis);
        *initialized = true;
    } else if !contour_cuttable(acp) {
        return true;
    }
    mark_and_cut(acp, acn, c_id);
    return cn > 0u && !defer;
}

// In units of a's radius, so every EPS is relative to the pair: a small pair
// beside a huge ball, or nm input, is resolved as finely as any other.
fn pair_area(ai: u32, bj: u32, n_iface: u32) -> f32 {
    defer = false;
    let a = a_balls[ai];
    let unit = a.w;
    return unit * unit * unit_pair_area(ai, a.xyz, 1.0 / unit, bj, n_iface);
}

fn unit_pair_area(ai: u32, ac: vec3<f32>, inv: f32, bj: u32, n_iface: u32) -> f32 {
    let ra = 1.0;
    let bc = (iface[bj].xyz - ac) * inv;
    let rb = abs(iface[bj].w) * inv;
    let origin = vec3<f32>(0.0);
    if !intersects(origin, ra, bc, rb) || contains(origin, ra, bc, rb) || contains(bc, rb, origin, ra) {
        return 0.0;
    }
    let d = length(bc);
    if d < EPS {
        defer = true;
        return 0.0;
    }
    let cos_g = (ra * ra + d * d - rb * rb) / (2.0 * ra * d);
    let icr = ra * sqrt(max(1.0 - cos_g * cos_g, 0.0));
    let icc = bc * (ra * cos_g / d);
    let axis = bc / d;
    if icr <= 0.0 {
        return 0.0;
    }

    cn = 0u;
    var initialized = false;

    // a's B neighbours, sorted by the CPU's key. Clipping depends on
    // neighbour order (a ball engulfing most of a must cut first), so the
    // kernel visits neighbours exactly as `SpheresSearcher` lists them.
    var nb_n = 0u;
    for (var j = 0u; j < n_iface; j += 1u) {
        if j == bj {
            continue;
        }
        let c = iface[j];
        let cc = (c.xyz - ac) * inv;
        // As the CPU neighbour search: c must meet a and not lie inside it.
        let rc = abs(c.w) * inv;
        if !intersects(origin, ra, cc, rc) || contains(origin, ra, cc, rc) {
            continue;
        }
        if nb_n == MAX_NEIGHBOURS {
            defer = true;
            return 0.0;
        }
        let key = order_key(ra, cc, rc);
        var k = nb_n;
        while k > 0u && nb_key[k - 1u] > key {
            nb_key[k] = nb_key[k - 1u];
            nb_id[k] = nb_id[k - 1u];
            k -= 1u;
        }
        nb_key[k] = key;
        nb_id[k] = j;
        nb_n += 1u;
    }

    // Merge with a's A neighbours, already in order; on a tie A comes first,
    // as its ids precede B's in the CPU's combined numbering.
    var ka = a_ids[params.n_sel_a + ai];
    let stop = a_ids[params.n_sel_a + ai + 1u];
    var kb = 0u;
    while ka < stop || kb < nb_n {
        var take_a = kb == nb_n;
        var key_a = 0.0;
        if ka < stop {
            let c = a_balls[a_ids[ka]];
            key_a = order_key(ra, (c.xyz - ac) * inv, c.w * inv);
            take_a = take_a || key_a <= nb_key[kb];
        }
        var cc: vec3<f32>;
        var rc: f32;
        var c_id: u32;
        if take_a {
            c_id = a_ids[ka];
            let c = a_balls[c_id];
            cc = (c.xyz - ac) * inv;
            rc = c.w * inv;
            ka += 1u;
        } else {
            let j = nb_id[kb];
            c_id = arrayLength(&a_balls) + j;
            cc = (iface[j].xyz - ac) * inv;
            rc = abs(iface[j].w) * inv;
            kb += 1u;
        }
        if !clip_by(ra, bc, rb, icc, icr, axis, ai, cc, rc, c_id, &initialized) {
            return 0.0;
        }
    }

    if !initialized {
        return PI * icr * icr;
    }
    if cn == 0u {
        return 0.0;
    }
    restrict_to_circle(icc, icr, axis, ai);
    if defer || cn == 0u {
        return 0.0;
    }
    return max(contour_area(icr), 0.0);
}

@compute @workgroup_size(WG)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) nwg: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let pose_id = wid.x + wid.y * nwg.x;
    if pose_id >= arrayLength(&poses) {
        return;
    }
    let pose = poses[pose_id];
    if lid == 0u {
        atomicStore(&wg_flag, 0u);
    }

    // Compact B balls near A into workgroup memory, in index order so the
    // neighbour order, and hence rounding, is reproducible.
    var count = 0u;
    let n_b = arrayLength(&b_balls);
    for (var base = 0u; base < n_b; base += WG) {
        let i = base + lid;
        var keep = 0u;
        var placed = vec4<f32>(0.0);
        if i < n_b {
            let b = b_balls[i];
            let x = rotate(pose.q, b.xyz) + pose.t.xyz;
            placed = vec4<f32>(x, b.w);
            if length(x) <= params.near_b {
                keep = 1u;
            }
        }
        scan[lid] = keep;
        workgroupBarrier();
        for (var off = 1u; off < WG; off *= 2u) {
            var v = 0u;
            if lid >= off {
                v = scan[lid - off];
            }
            workgroupBarrier();
            scan[lid] += v;
            workgroupBarrier();
        }
        let slot = count + scan[lid] - keep;
        if keep == 1u && slot < MAX_INTERFACE {
            iface[slot] = placed;
            keep_weight(slot, i);
        }
        count += scan[WG - 1u];
        workgroupBarrier();
    }

    var local_sum = 0.0;
    if count > MAX_INTERFACE {
        if lid == 0u {
            atomicOr(&wg_flag, FLAG_INTERFACE);
        }
    } else {
        let n_pairs = params.n_sel_a * count;
        for (var k = lid; k < n_pairs; k += WG) {
            let j = k % count;
            let ai = a_ids[k / count];
            if iface[j].w < 0.0 {
                continue;
            }
            // Beyond this, a can't reach B; the CPU culls it too.
            if length(a_balls[ai].xyz - pose.t.xyz) > params.near_a {
                continue;
            }
            local_sum += weigh(pair_area(ai, j, count), ai, j);
            if defer {
                atomicOr(&wg_flag, FLAG_PAIR);
            }
        }
    }

    sums[lid] = local_sum;
    workgroupBarrier();
    for (var off = WG / 2u; off > 0u; off /= 2u) {
        if lid < off {
            sums[lid] += sums[lid + off];
        }
        workgroupBarrier();
    }
    if lid == 0u {
        let flag = atomicLoad(&wg_flag);
        out_area[pose_id] = select(sums[0], -f32(flag), flag != 0u);
    }
}
