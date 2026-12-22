// keep_static_age_tex.wgsl's 3 x 3 test from workgroup memory, on the frame's own pixels: the workgroup's of the two
// frames and the ring around them, [10][34], are read from the textures once, a word each, r | g << 8 | b << 16. The
// frames static protection reads have 8 bits a channel in every session (an HDR one's analysis view too), and FLAT lies
// between 7 and 8 of 255, so the test is a difference of 8 levels or more. A cell of the half-resolution plane is a mean
// with bits of its own, which a word does not hold: there the test reads the textures.
const RING: u32 = 34u;
var<workgroup> ring_a: array<u32, 340>;
var<workgroup> ring_b: array<u32, 340>;
const LOW: u32 = 0x00ff00ffu;
// bit 15 of a 16-bit half of (a + UP) - b is set exactly where a - b >= 8
const UP: u32 = 0x7ff87ff8u;
fn stage(wid: vec3<u32>, li: u32) {
    if (p.scale != 1u) { return; }
    let first = vec2<i32>(wid.xy * vec2<u32>(32u, 8u)) - vec2<i32>(1);
    let last = vec2<i32>(i32(p.w) - 1, i32(p.h) - 1);
    for (var i = li; i < RING * 10u; i += 256u) {
        let q = clamp(first + vec2<i32>(i32(i % RING), i32(i / RING)), vec2<i32>(0), last);
        ring_a[i] = pack4x8unorm(vec4<f32>(textureLoad(tex_a, q, 0).rgb, 0.0));
        ring_b[i] = pack4x8unorm(vec4<f32>(textureLoad(tex_b, q, 0).rgb, 0.0));
    }
}
fn apart(a: u32, b: u32) -> u32 { return ((a + UP) - b) | ((b + UP) - a); }
fn greens(a: u32, b: u32) -> u32 { return ((a >> 8u) & 255u) | (((b >> 8u) & 255u) << 16u); }
fn textured(gid: vec3<u32>, lid: vec3<u32>, t: vec2<i32>, hi: vec2<i32>) -> bool {
    // a thread of the plane's padding stands for the frame's last cell, whose ring is not its own
    if (p.scale != 1u || gid.x >= p.w || gid.y >= p.h) { return textured_at(t, hi); }
    let c = (lid.y + 1u) * RING + lid.x + 1u;
    let a = ring_a[c] & LOW; let b = ring_b[c] & LOW; let g = greens(ring_a[c], ring_b[c]);
    var any = 0u;
    for (var k = 0u; k < 9u; k++) {
        let j = (lid.y + k / 3u) * RING + lid.x + k % 3u;
        let x = ring_a[j]; let y = ring_b[j];
        any |= apart(x & LOW, a) | apart(y & LOW, b) | apart(greens(x, y), g);
    }
    return (any & 0x80008000u) != 0u;
}
