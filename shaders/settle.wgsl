enable f16;
// The motion a coarser level hands to the fine block, cell by cell: zero where the frames are nearly equal in place and
// clearly less so along that motion. The coarse level blurs a small repeating pattern and pulls it along with what moves
// nearby; the fine block would slide that motion to the nearest fit, a whole period of the pattern away. Nearly equal, not
// just better: a fence the camera carries by its own period fits in place too, but the ground in its gaps does not. Where
// both fit, the motion found stays.
// a, b: the level's quarter picture, 2 x 2 texels a cell; flow: the middle to A and to B, in pixels of the level.
struct Par { h: u32, w: u32, qh: u32, qw: u32, f0: u32, fs: f32, a0: u32, b0: u32 };
@group(0) @binding(0) var<storage, read> a: array<f16>;
@group(0) @binding(1) var<storage, read> b: array<f16>;
@group(0) @binding(2) var<storage, read> flow: array<f16>;
@group(0) @binding(3) var<storage, read_write> outp: array<f16>;
@group(0) @binding(4) var<uniform> pp: Par;

fn place(x: i32, y: i32) -> u32 {
    return u32(clamp(y, 0, i32(pp.qh) - 1)) * pp.qw + u32(clamp(x, 0, i32(pp.qw) - 1));
}
fn at_a(x: i32, y: i32) -> vec3<f32> {
    let n = pp.qh * pp.qw; let i = pp.a0 * n + place(x, y);
    return vec3<f32>(f32(a[i]), f32(a[i + n]), f32(a[i + 2u * n]));
}
fn at_b(x: i32, y: i32) -> vec3<f32> {
    let n = pp.qh * pp.qw; let i = pp.b0 * n + place(x, y);
    return vec3<f32>(f32(b[i]), f32(b[i + n]), f32(b[i + 2u * n]));
}
fn bi_a(p: vec2<f32>) -> vec3<f32> {
    let f = floor(p); let i = vec2<i32>(f); let r = p - f;
    return mix(mix(at_a(i.x, i.y), at_a(i.x + 1, i.y), r.x), mix(at_a(i.x, i.y + 1), at_a(i.x + 1, i.y + 1), r.x), r.y);
}
fn bi_b(p: vec2<f32>) -> vec3<f32> {
    let f = floor(p); let i = vec2<i32>(f); let r = p - f;
    return mix(mix(at_b(i.x, i.y), at_b(i.x + 1, i.y), r.x), mix(at_b(i.x, i.y + 1), at_b(i.x + 1, i.y + 1), r.x), r.y);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pp.w || gid.y >= pp.h) { return; }
    let n = pp.h * pp.w; let i = gid.y * pp.w + gid.x;
    let j = pp.f0 * n + i;
    let f = vec4<f32>(f32(flow[j]), f32(flow[j + n]), f32(flow[j + 2u * n]), f32(flow[j + 3u * n])) * pp.fs;
    let g = f * 0.25;
    // 6 x 6 texels round the cell's four
    var still = 0.0; var along = 0.0; var mean = vec3<f32>(0.0); var square = 0.0;
    for (var y = -2; y < 4; y++) {
        for (var x = -2; x < 4; x++) {
            let p = vec2<i32>(gid.xy) * 2 + vec2<i32>(x, y);
            let ca = at_a(p.x, p.y);
            let d = ca - at_b(p.x, p.y);
            let e = bi_a(vec2<f32>(p) + g.xy) - bi_b(vec2<f32>(p) + g.zw);
            still += dot(d, d); along += dot(e, e); mean += ca; square += dot(ca, ca);
        }
    }
    still = sqrt(still / 108.0); along = sqrt(along / 108.0); mean /= 36.0;
    let own = sqrt(max(square / 36.0 - dot(mean, mean), 0.0) / 3.0);
    let stands = still < max(0.05 * own, 0.004) && along > 1.5 * still + 0.012;
    let o = select(f, vec4<f32>(0.0), stands);
    outp[i] = f16(o.x); outp[i + n] = f16(o.y); outp[i + 2u * n] = f16(o.z); outp[i + 3u * n] = f16(o.w);
}
