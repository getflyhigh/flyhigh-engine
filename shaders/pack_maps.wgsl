enable f16;
// The quarter-cell maps of the fast render as the layers of a texture: flow (4); classes, what the render needs of the
// visibility (A's share of the two sources, the in-place class' share of the whole, the coherent pick or 0, 0);
// residual (3, BGR, 0) where the model has one. The render reads each with one sample of the hardware's bilinear filter
// instead of four loads and the arithmetic per interpolated channel, which on GPUs with few shader cores cost more than
// its texture reads; the shares are worked out here once a pair, not at every pixel of every frame.
// nv: visibility classes, 3 or 4; vs: the visibility's scale; picks, residual: whether pick and R_t are bound
struct P { hq: u32, wq: u32, f0: u32, v0: u32, nv: u32, vs: f32, picks: u32, residual: u32 };
@group(0) @binding(0) var<storage, read> flow_tq: array<f16>;
@group(0) @binding(1) var<storage, read> vis_tq: array<f16>;
@group(0) @binding(2) var<storage, read> R_t: array<f16>;
@group(0) @binding(3) var maps: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(4) var<uniform> p: P;
@group(0) @binding(5) var<storage, read> pick: array<f16>;   // pick.wgsl

// an in-place share below this moves no pixel by a level of 8 bits and counts as none, which spares the render the
// pixel's own texels
const IN_PLACE_MIN: f32 = 1.0 / 256.0;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let plane = p.hq * p.wq; let o = gid.x;
    if (o >= plane) { return; }
    let f = p.f0 * plane + o; let v = p.v0 * plane + o;
    let c = vec2<i32>(i32(o % p.wq), i32(o / p.wq));
    textureStore(maps, c, 0, vec4<f32>(f32(flow_tq[f]), f32(flow_tq[f + plane]), f32(flow_tq[f + 2u * plane]),
                                       f32(flow_tq[f + 3u * plane])));
    let l = vec3<f32>(f32(vis_tq[v]), f32(vis_tq[v + plane]), f32(vis_tq[v + 2u * plane])) * p.vs;
    let m = max(l.x, max(l.y, l.z));
    let e = exp(l - m); let s = e.x + e.y + e.z;
    var in_place = 0.0;
    if (p.nv == 4u) {
        let l3 = f32(vis_tq[v + 3u * plane]) * p.vs;
        let m4 = max(m, l3);
        let e3 = exp(l3 - m4);
        in_place = e3 / (s * exp(m - m4) + e3);
        if (in_place < IN_PLACE_MIN) { in_place = 0.0; }
    }
    var a = 0.0;
    if (p.picks != 0u) { a = f32(pick[o]); }
    textureStore(maps, c, 1, vec4<f32>((e.x + 0.5 * e.z) / s, in_place, a, 0.0));
    if (p.residual != 0u) {
        textureStore(maps, c, 2, vec4<f32>(f32(R_t[o]), f32(R_t[o + plane]), f32(R_t[o + 2u * plane]), 0.0));
    }
}
