enable f16;
// FH_Anchor, the motion around each 1/8 cell, A to B in the frame's pixels: the mean over about 120
// pixels of a 1080-line frame weighted by the motion's own length, so what moves leads it and a HUD the network
// already holds does not
struct P { h: u32, w: u32, c0: u32, step: i32, sx: f32, sy: f32, half: u32, _a: u32 };
@group(0) @binding(0) var<storage, read> flow: array<f16>;   // to A (x, y), to B (x, y)
@group(0) @binding(1) var<storage, read_write> outp: array<f16>;   // [2][h][w]
@group(0) @binding(2) var<uniform> p: P;

const R: i32 = 3;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let at = gid.xy << vec2<u32>(p.half);
    if (at.x >= p.w || at.y >= p.h) { return; }
    let n = p.h * p.w;
    var sum = vec2<f32>(0.0); var all = 0.0;
    for (var dy = -R; dy <= R; dy++) {
        let y = u32(clamp(i32(at.y) + dy * p.step, 0, i32(p.h) - 1));
        for (var dx = -R; dx <= R; dx++) {
            let i = p.c0 * n + y * p.w + u32(clamp(i32(at.x) + dx * p.step, 0, i32(p.w) - 1));
            let d = vec2<f32>(f32(flow[2u * n + i]) - f32(flow[i]), f32(flow[3u * n + i]) - f32(flow[n + i]))
                * vec2<f32>(p.sx, p.sy);
            let l = length(d) + 1e-3;
            sum += d * l; all += l;
        }
    }
    let w = p.w >> p.half;
    let o = gid.y * w + gid.x;
    outp[o] = f16(sum.x / all); outp[(p.h >> p.half) * w + o] = f16(sum.y / all);
}
