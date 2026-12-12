enable f16;
// Static protection on the fast path: keep_static_change.wgsl reading the two source textures
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, planes: u32, fw: u32, fh: u32, scale: u32, _a: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> pix: array<f16>;   // per pixel of the w x h plane

var<workgroup> changed: atomic<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    if (li == 0u) { atomicStore(&changed, 0u); }
    workgroupBarrier();
    if (gid.x < p.w && gid.y < p.h) {
        var c = false;
        // a cell of the half-resolution plane changed where any of its source pixels did
        for (var k = 0u; k < p.scale * p.scale; k++) {
            let t = vec2<i32>(i32(min(gid.x * p.scale + k % p.scale, p.fw - 1u)), i32(min(gid.y * p.scale + k / p.scale, p.fh - 1u)));
            let d = abs(textureLoad(tex_a, t, 0).rgb - textureLoad(tex_b, t, 0).rgb);
            c = c || max(d.r, max(d.g, d.b)) >= p.thr;
        }
        pix[gid.y * p.w + gid.x] = f16(select(0.0, 1.0, c));
        if (c) { atomicOr(&changed, 1u); }
    }
    workgroupBarrier();
    if (li == 0u) { outp[wid.y * ((p.w + 7u) / 8u) + wid.x] = f16(f32(atomicLoad(&changed))); }
}
