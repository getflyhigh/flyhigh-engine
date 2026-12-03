enable f16;
// Static protection: the largest age in every 8 x 8 tile of the plane grown by one pixel.
// The render reads the age plane nine times around each of a pixel's two sources and once at the pixel itself; where
// the tile's largest age is below what those reads look for, their answer is known without them.
struct P { w: u32, h: u32, wp: u32, tw: u32, th: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read> age: array<f16>;
@group(0) @binding(1) var<storage, read_write> outp: array<f16>;
@group(0) @binding(2) var<uniform> p: P;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.tw || gid.y >= p.th) { return; }
    let x0 = i32(gid.x) * 8 - 1; let y0 = i32(gid.y) * 8 - 1;
    var m = -65504.0;
    for (var dy = 0; dy < 10; dy++) {
        let row = u32(clamp(y0 + dy, 0, i32(p.h) - 1)) * p.wp;
        for (var dx = 0; dx < 10; dx++) {
            m = max(m, f32(age[row + u32(clamp(x0 + dx, 0, i32(p.w) - 1))]));
        }
    }
    outp[gid.y * p.tw + gid.x] = f16(m);
}
