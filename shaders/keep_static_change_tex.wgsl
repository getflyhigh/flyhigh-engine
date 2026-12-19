enable f16;
// Static protection on the fast path: keep_static_change.wgsl reading the two source textures, with each tile's share
// of changed pixels instead of whether any did; for FH_Anchor's hold (anchor_hold.wgsl), its cells' luma and change
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, planes: u32, fw: u32, fh: u32, scale: u32, _a: u32, hold: u32, hwp: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read_write> pix: array<f16>;   // per pixel of the w x h plane
// per cell of `hold` x `hold` positions, [hp][hwp]: the luma (levels 0..255) of its mean in A and in B, 1/128 level a
// step, in bits 0..14 and 16..31, and in bit 15 whether no channel of the mean changed by more than QUIET; none
// without `hold`
@group(0) @binding(5) var<storage, read_write> luma: array<u32>;
@group(0) @binding(6) var samp: sampler;

const QUIET: f32 = 8.5 / 255.0;
const LUMA: vec3<f32> = vec3<f32>(76.245, 149.685, 29.07);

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
        if (c) { atomicAdd(&changed, 1u); }
        if (p.hold != 0u && gid.x % p.hold == 0u && gid.y % p.hold == 0u) {
            let n = p.hold * p.scale;
            var a = vec3<f32>(0.0); var b = vec3<f32>(0.0);
            if (n % 2u == 0u) {
                // a bilinear sample between 2 x 2 pixels is their mean
                let size = vec2<f32>(f32(p.fw), f32(p.fh));
                for (var k = 0u; k < n * n / 4u; k++) {
                    let q = vec2<f32>(gid.xy * p.scale + 2u * vec2<u32>(k % (n / 2u), k / (n / 2u)) + 1u) / size;
                    a += textureSampleLevel(tex_a, samp, q, 0.0).rgb; b += textureSampleLevel(tex_b, samp, q, 0.0).rgb;
                }
                a /= f32(n * n / 4u); b /= f32(n * n / 4u);
            } else {
                for (var k = 0u; k < n * n; k++) {
                    let t = vec2<i32>(min(gid.xy * p.scale + vec2<u32>(k % n, k / n), vec2<u32>(p.fw - 1u, p.fh - 1u)));
                    a += textureLoad(tex_a, t, 0).rgb; b += textureLoad(tex_b, t, 0).rgb;
                }
                a /= f32(n * n); b /= f32(n * n);
            }
            let d = abs(a - b);
            let quiet = select(0u, 0x8000u, max(d.r, max(d.g, d.b)) <= QUIET);
            luma[gid.y / p.hold * p.hwp + gid.x / p.hold] =
                u32(round(128.0 * dot(a, LUMA))) | quiet | (u32(round(128.0 * dot(b, LUMA))) << 16u);
        }
    }
    workgroupBarrier();
    if (li == 0u) { outp[wid.y * ((p.w + 7u) / 8u) + wid.x] = f16(f32(atomicLoad(&changed)) / 64.0); }
}
