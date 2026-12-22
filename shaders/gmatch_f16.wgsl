enable f16;
// gmatch.wgsl on a device with shader-f16, the same sums in the same order: the keys pass through workgroup memory in
// the features' own f16, and a thread keeps its query in registers. In f32 this would not fit into 16 KiB of workgroup
// memory, and the registers without the f16 keys are slower than gmatch.wgsl.
struct Par { c: u32, h: u32, w: u32, x0: u32, s: f32, _b: u32, _c: u32, _d: u32 };
@group(0) @binding(0) var<storage, read> fa: array<f16>;
@group(0) @binding(1) var<storage, read> fb: array<f16>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> pp: Par;

// a workgroup takes QB queries, each over KL lanes with an online softmax per lane, merged at the end; the keys pass
// through workgroup memory TK at a time as rows of vec4 shared by all QB queries, RS = 17 vec4 apart: at 16 every
// lane would read the same bank. A key's cell coordinates come once per tile with its inverse norm, not from a u32
// division for every query and key, and a lane runs its two keys of a tile as independent dot chains.
const QB: u32 = 16u;
const KL: u32 = 16u;
const TK: u32 = 32u;
const RS: u32 = 17u;
var<workgroup> q: array<vec4<f32>, 272>;
var<workgroup> keys: array<vec4<f16>, 544>;
var<workgroup> lanes: array<vec4<f32>, 256>;   // the lanes' states for the merge
var<workgroup> kinv: array<f32, 32>;
var<workgroup> kxy: array<vec2<f32>, 32>;

fn query(dir: u32, i: u32) -> f32 {
    if (dir == 0u) { return f32(fa[i]); }
    return f32(fb[i]);
}
fn key(dir: u32, i: u32) -> f16 {
    if (dir == 0u) { return fb[i]; }
    return fa[i];
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let cells = pp.h * pp.w; let dir = wg.y; let c4 = pp.c / 4u;
    let qi = li / KL; let lane = li % KL;
    let wx = wg.x + pp.x0; let n = wx * QB + qi;
    {
        let a = li / 16u; let v4 = li % 16u; let nn = wx * QB + a;
        var v = vec4<f32>(0.0);
        if (nn < cells && v4 < c4) {
            let c = 4u * v4;
            v = vec4<f32>(query(dir, c * cells + nn), query(dir, (c + 1u) * cells + nn), query(dir, (c + 2u) * cells + nn),
                          query(dir, (c + 3u) * cells + nn));
        }
        q[a * RS + v4] = v;
    }
    workgroupBarrier();
    // the thread's own query, zeros from channel c on
    let q0 = q[qi * RS]; let q1 = q[qi * RS + 1u];
    let q2 = q[qi * RS + 2u]; let q3 = q[qi * RS + 3u];
    let q4 = q[qi * RS + 4u]; let q5 = q[qi * RS + 5u];
    let q6 = q[qi * RS + 6u]; let q7 = q[qi * RS + 7u];
    let q8 = q[qi * RS + 8u]; let q9 = q[qi * RS + 9u];
    let q10 = q[qi * RS + 10u]; let q11 = q[qi * RS + 11u];
    let q12 = q[qi * RS + 12u]; let q13 = q[qi * RS + 13u];
    let q14 = q[qi * RS + 14u]; let q15 = q[qi * RS + 15u];
    var qn = 0.0;
    qn += dot(q0, q0); qn += dot(q1, q1);
    qn += dot(q2, q2); qn += dot(q3, q3);
    qn += dot(q4, q4); qn += dot(q5, q5);
    qn += dot(q6, q6); qn += dot(q7, q7);
    qn += dot(q8, q8); qn += dot(q9, q9);
    qn += dot(q10, q10); qn += dot(q11, q11);
    qn += dot(q12, q12); qn += dot(q13, q13);
    qn += dot(q14, q14); qn += dot(q15, q15);
    let qs = pp.s / max(sqrt(qn), 1e-12);
    var mx = -1e30; var sum = 0.0; var ex = 0.0; var ey = 0.0;
    for (var m0 = 0u; m0 < cells; m0 += TK) {
        let tn = min(TK, cells - m0);
        workgroupBarrier();
        for (var j = li; j < TK * 16u; j += 256u) {
            let v4 = j / TK; let k = j % TK;
            var v = vec4<f16>(0.0h);
            if (k < tn && v4 < c4) {
                let c = 4u * v4; let m = m0 + k;
                v = vec4<f16>(key(dir, c * cells + m), key(dir, (c + 1u) * cells + m), key(dir, (c + 2u) * cells + m),
                              key(dir, (c + 3u) * cells + m));
            }
            keys[k * RS + v4] = v;
        }
        workgroupBarrier();
        if (li < TK) {
            var s2 = 0.0;
            for (var j = 0u; j < c4; j++) { let v = vec4<f32>(keys[li * RS + j]); s2 += dot(v, v); }
            kinv[li] = 1.0 / max(sqrt(s2), 1e-12);
            let m = m0 + li;
            kxy[li] = vec2<f32>(f32(m % pp.w), f32(m / pp.w));
        }
        workgroupBarrier();
        if (n < cells) {
            // a lane's two keys (lane, lane + 16) get independent accumulators: the dot chains overlap, the softmax
            // updates still run in key order.
            let k0 = lane; let k1 = lane + KL;
            var d0 = 0.0; var d1 = 0.0;
            d0 += dot(q0, vec4<f32>(keys[k0 * RS])); d1 += dot(q0, vec4<f32>(keys[k1 * RS]));
            d0 += dot(q1, vec4<f32>(keys[k0 * RS + 1u])); d1 += dot(q1, vec4<f32>(keys[k1 * RS + 1u]));
            d0 += dot(q2, vec4<f32>(keys[k0 * RS + 2u])); d1 += dot(q2, vec4<f32>(keys[k1 * RS + 2u]));
            d0 += dot(q3, vec4<f32>(keys[k0 * RS + 3u])); d1 += dot(q3, vec4<f32>(keys[k1 * RS + 3u]));
            d0 += dot(q4, vec4<f32>(keys[k0 * RS + 4u])); d1 += dot(q4, vec4<f32>(keys[k1 * RS + 4u]));
            d0 += dot(q5, vec4<f32>(keys[k0 * RS + 5u])); d1 += dot(q5, vec4<f32>(keys[k1 * RS + 5u]));
            d0 += dot(q6, vec4<f32>(keys[k0 * RS + 6u])); d1 += dot(q6, vec4<f32>(keys[k1 * RS + 6u]));
            d0 += dot(q7, vec4<f32>(keys[k0 * RS + 7u])); d1 += dot(q7, vec4<f32>(keys[k1 * RS + 7u]));
            d0 += dot(q8, vec4<f32>(keys[k0 * RS + 8u])); d1 += dot(q8, vec4<f32>(keys[k1 * RS + 8u]));
            d0 += dot(q9, vec4<f32>(keys[k0 * RS + 9u])); d1 += dot(q9, vec4<f32>(keys[k1 * RS + 9u]));
            d0 += dot(q10, vec4<f32>(keys[k0 * RS + 10u])); d1 += dot(q10, vec4<f32>(keys[k1 * RS + 10u]));
            d0 += dot(q11, vec4<f32>(keys[k0 * RS + 11u])); d1 += dot(q11, vec4<f32>(keys[k1 * RS + 11u]));
            d0 += dot(q12, vec4<f32>(keys[k0 * RS + 12u])); d1 += dot(q12, vec4<f32>(keys[k1 * RS + 12u]));
            d0 += dot(q13, vec4<f32>(keys[k0 * RS + 13u])); d1 += dot(q13, vec4<f32>(keys[k1 * RS + 13u]));
            d0 += dot(q14, vec4<f32>(keys[k0 * RS + 14u])); d1 += dot(q14, vec4<f32>(keys[k1 * RS + 14u]));
            d0 += dot(q15, vec4<f32>(keys[k0 * RS + 15u])); d1 += dot(q15, vec4<f32>(keys[k1 * RS + 15u]));
            for (var t = 0u; t < 2u; t++) {
                let k = k0 + t * KL;
                if (k < tn) {
                    let l = select(d0, d1, t == 1u) * qs * kinv[k];
                    let xy = kxy[k];
                    let x = xy.x; let y = xy.y;
                    if (l > mx) {
                        let r = exp(mx - l); sum = sum * r + 1.0; ex = ex * r + x; ey = ey * r + y; mx = l;
                    } else {
                        let e = exp(l - mx); sum += e; ex += e * x; ey += e * y;
                    }
                }
            }
        }
    }
    workgroupBarrier();
    lanes[li] = vec4<f32>(mx, sum, ex, ey);
    workgroupBarrier();
    if (lane != 0u || n >= cells) { return; }
    var top = -1e30;
    for (var k = 0u; k < KL; k++) { top = max(top, lanes[qi * KL + k].x); }
    var s = 0.0; var sx = 0.0; var sy = 0.0;
    for (var k = 0u; k < KL; k++) {
        let p = lanes[qi * KL + k];
        let r = exp(p.x - top);
        s += p.y * r; sx += p.z * r; sy += p.w * r;
    }
    let px = f32(n % pp.w); let py = f32(n / pp.w);
    let o = 2u * dir;
    outp[o * cells + n] = f16(sx / s - px);
    outp[(o + 1u) * cells + n] = f16(sy / s - py);
    outp[(4u + dir) * cells + n] = f16(1.0 / s);
}
