enable f16;
// Static protection on the fast path: keep_static_change.wgsl reading the two source textures, with each tile's share
// of changed pixels instead of whether any did; whether frame B varies around a position; for FH_Anchor's hold
// (anchor_hold.wgsl), its cells' luma and change. Entry pinned also makes FH_Pin's statistics as pin_stats.wgsl does.
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, planes: u32, fw: u32, fh: u32, scale: u32, _a: u32, hold: u32, hwp: u32, frame: u32, alone: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> p: P;
// bit x % 32 of word (y, x / 32), rows of (w + 31) / 32 words: whether position (x, y) of the w x h plane changed
@group(0) @binding(4) var<storage, read_write> pix: array<atomic<u32>>;
// per cell of `hold` x `hold` positions, [hp][hwp]: the luma (levels 0..255) of its mean in A and in B, 1/128 level a
// step, in bits 0..14 and 16..31, and in bit 15 whether no channel of the mean changed by more than QUIET; none
// without `hold`
@group(0) @binding(5) var<storage, read_write> luma: array<u32>;
@group(0) @binding(6) var samp: sampler;
// as `pix`, from word `frame` on: whether the 3 x 3 around a position varies by FLAT or more in frame B; with `alone`
// only this is asked for
@group(0) @binding(7) var<storage, read_write> varied: array<atomic<u32>>;
@group(0) @binding(8) var<storage, read_write> pin: array<u32>;   // pin_stats.wgsl's

const QUIET: f32 = 8.5 / 255.0;
const LUMA: vec3<f32> = vec3<f32>(76.245, 149.685, 29.07);
const PIN_HI: f32 = 0.02;
const PIN_TEX: f32 = 0.02;
// a flat 3 x 3 is no evidence of standing still (a panned flat fill); an overlay has an edge of its own
const FLAT: f32 = 0.03;
// set by keep_static_change_pin_hold: entry pinned makes `luma` for cells of one pixel, from the pixels it stages
const PIXEL_CELLS: bool = false;

var<workgroup> changed: atomic<u32>;
// per row of the workgroup, its bits of `pix` and of `varied`
var<workgroup> rows: array<atomic<u32>, 16>;
var<workgroup> rows_varied: array<atomic<u32>, 16>;
// row y's bits of `mask` from position x0 on, workgroup row r; the word's others belong to the workgroups beside this one
fn put_row(x0: u32, y: u32, mask: u32, r: u32) {
    let i = y * ((p.w + 31u) / 32u) + x0 / 32u;
    let s = x0 % 32u;
    atomicAnd(&pix[i], ~(mask << s));
    atomicOr(&pix[i], atomicLoad(&rows[r]) << s);
    atomicAnd(&varied[p.frame + i], ~(mask << s));
    atomicOr(&varied[p.frame + i], atomicLoad(&rows_varied[r]) << s);
}
// entry main: frame B at the workgroup's positions and the ring around them
var<workgroup> ring: array<vec3<f32>, 100>;
// entry pinned: a workgroup is four tiles, and pin_stats.wgsl's staging of its pixels and the two around them
var<workgroup> counts: array<atomic<u32>, 4>;
var<workgroup> weighs: atomic<u32>;   // pin_stats.wgsl's word of the workgroup
var<workgroup> dg: array<vec2<f32>, 400>;   // the difference and the grey
// frame B's 8-bit channels, r | g << 8 | b << 16, and in the top byte whether the pixel changed
var<workgroup> bb: array<u32, 400>;
const LOW: u32 = 0x00ff00ffu;
// bit 15 of a 16-bit half of (a + UP) - b is set exactly where a - b >= 8, and FLAT lies between 7 and 8 levels
const UP: u32 = 0x7ff87ff8u;
fn apart(a: u32, b: u32) -> u32 { return ((a + UP) - b) | ((b + UP) - a); }
fn greens(a: u32, b: u32) -> u32 { return ((a >> 8u) & 255u) | (((b >> 8u) & 255u) << 16u); }

// whether any source pixel of plane position q changed
fn changed_at(q: vec2<u32>) -> bool {
    var c = false;
    for (var k = 0u; k < p.scale * p.scale; k++) {
        let t = vec2<i32>(i32(min(q.x * p.scale + k % p.scale, p.fw - 1u)), i32(min(q.y * p.scale + k / p.scale, p.fh - 1u)));
        let d = abs(textureLoad(tex_a, t, 0).rgb - textureLoad(tex_b, t, 0).rgb);
        c = c || max(d.r, max(d.g, d.b)) >= p.thr;
    }
    return c;
}
// frame B at plane position q: the pixel, or the mean of a 2 x 2 cell from the bilinear sample at its centre
fn cell(q: vec2<i32>) -> vec3<f32> {
    if (p.scale == 1u) { return textureLoad(tex_b, q, 0).rgb; }
    let c = vec2<f32>(q * 2 + vec2<i32>(1)) / vec2<f32>(f32(p.fw), f32(p.fh));
    return textureSampleLevel(tex_b, samp, c, 0.0).rgb;
}
// the luma of the hold cell that plane position q starts, if it starts one
fn hold_luma(q: vec2<u32>) {
    if (p.hold == 0u || q.x % p.hold != 0u || q.y % p.hold != 0u) { return; }
    let n = p.hold * p.scale;
    var a = vec3<f32>(0.0); var b = vec3<f32>(0.0);
    if (n % 2u == 0u) {
        // a bilinear sample between 2 x 2 pixels is their mean
        let size = vec2<f32>(f32(p.fw), f32(p.fh));
        for (var k = 0u; k < n * n / 4u; k++) {
            let s = vec2<f32>(q * p.scale + 2u * vec2<u32>(k % (n / 2u), k / (n / 2u)) + 1u) / size;
            a += textureSampleLevel(tex_a, samp, s, 0.0).rgb; b += textureSampleLevel(tex_b, samp, s, 0.0).rgb;
        }
        a /= f32(n * n / 4u); b /= f32(n * n / 4u);
    } else {
        for (var k = 0u; k < n * n; k++) {
            let t = vec2<i32>(min(q * p.scale + vec2<u32>(k % n, k / n), vec2<u32>(p.fw - 1u, p.fh - 1u)));
            a += textureLoad(tex_a, t, 0).rgb; b += textureLoad(tex_b, t, 0).rgb;
        }
        a /= f32(n * n); b /= f32(n * n);
    }
    put_luma(q, a, b);
}
fn put_luma(q: vec2<u32>, a: vec3<f32>, b: vec3<f32>) {
    let d = abs(a - b);
    let quiet = select(0u, 0x8000u, max(d.r, max(d.g, d.b)) <= QUIET);
    luma[q.y / p.hold * p.hwp + q.x / p.hold] =
        u32(round(128.0 * dot(a, LUMA))) | quiet | (u32(round(128.0 * dot(b, LUMA))) << 16u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li == 0u) { atomicStore(&changed, 0u); }
    if (li < 8u) { atomicStore(&rows[li], 0u); atomicStore(&rows_varied[li], 0u); }
    let o = vec2<i32>(wid.xy * 8u) - vec2<i32>(1);
    for (var i = li; i < 100u; i += 64u) {
        ring[i] = cell(clamp(o + vec2<i32>(i32(i % 10u), i32(i / 10u)), vec2<i32>(0), vec2<i32>(i32(p.w) - 1, i32(p.h) - 1)));
    }
    workgroupBarrier();
    if (gid.x < p.w && gid.y < p.h) {
        if (changed_at(gid.xy)) {
            atomicAdd(&changed, 1u);
            atomicOr(&rows[lid.y], 1u << lid.x);
        }
        let c = ring[(lid.y + 1u) * 10u + lid.x + 1u];
        var most = vec3<f32>(0.0);
        for (var k = 0u; k < 9u; k++) { most = max(most, abs(ring[(lid.y + k / 3u) * 10u + lid.x + k % 3u] - c)); }
        if (max(most.r, max(most.g, most.b)) >= FLAT) { atomicOr(&rows_varied[lid.y], 1u << lid.x); }
        if (p.alone == 0u) { hold_luma(gid.xy); }
    }
    workgroupBarrier();
    if (li < 8u && wid.y * 8u + li < p.h) { put_row(wid.x * 8u, wid.y * 8u + li, 0xffu, li); }
    if (li == 0u) { outp[wid.y * ((p.w + 7u) / 8u) + wid.x] = f16(f32(atomicLoad(&changed)) / 64.0); }
}

// on the frame's own pixels
@compute @workgroup_size(16, 16, 1)
fn pinned(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
          @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li < 4u) { atomicStore(&counts[li], 0u); }
    if (li == 0u) { atomicStore(&weighs, 0u); }
    if (li < 16u) { atomicStore(&rows[li], 0u); atomicStore(&rows_varied[li], 0u); }
    let o = vec2<i32>(wid.xy * 16u) - vec2<i32>(2);
    let hi = vec2<i32>(i32(p.fw) - 1, i32(p.fh) - 1);
    for (var i = li; i < 400u; i += 256u) {
        let q = clamp(o + vec2<i32>(i32(i % 20u), i32(i / 20u)), vec2<i32>(0), hi);
        let qa = textureLoad(tex_a, q, 0).rgb; let qb = textureLoad(tex_b, q, 0).rgb;
        let d = abs(qa - qb);
        if (PIXEL_CELLS && p.alone == 0u) {
            let c = vec2<i32>(i32(i % 20u), i32(i / 20u)) - vec2<i32>(2);
            if (all(c >= vec2<i32>(0)) && all(c < vec2<i32>(16)) && all(q == o + c + vec2<i32>(2))) { put_luma(vec2<u32>(q), qa, qb); }
        }
        dg[i] = vec2<f32>(dot(d, vec3<f32>(1.0 / 3.0)), dot(qa + qb, vec3<f32>(1.0 / 6.0)));
        bb[i] = pack4x8unorm(vec4<f32>(qb, select(0.0, 1.0, max(d.r, max(d.g, d.b)) >= p.thr)));
    }
    workgroupBarrier();
    if (gid.x < p.w && gid.y < p.h) {
        let me = (lid.y + 2u) * 20u + lid.x + 2u;
        if ((bb[me] >> 24u) != 0u) {
            atomicAdd(&counts[lid.y / 8u * 2u + lid.x / 8u], 1u);
            atomicOr(&rows[lid.y], 1u << lid.x);
        }
        let c = bb[me] & LOW; let g = greens(bb[me], bb[me]);
        var any = 0u;
        for (var k = 0u; k < 3u; k++) {
            let j = (lid.y + 1u + k) * 20u + lid.x + 1u;
            let x = bb[j]; let y = bb[j + 1u]; let z = bb[j + 2u];
            any |= apart(x & LOW, c) | apart(y & LOW, c) | apart(z & LOW, c) | apart(greens(x, y), g) | apart(greens(z, z), g);
        }
        if ((any & 0x80008000u) != 0u) { atomicOr(&rows_varied[lid.y], 1u << lid.x); }
    }
    if (gid.x < p.w && gid.y < p.h && p.alone == 0u) {
        let me = (lid.y + 2u) * 20u + lid.x + 2u;
        if (!PIXEL_CELLS) { hold_luma(gid.xy); }
        var es = 0.0; var f = 0.0;
        if (dg[me].x < 5.0 * PIN_HI) {
            var s1 = 0.0; var s2 = 0.0;
            for (var dy = 0u; dy < 5u; dy++) {
                // written out: a loop guard in here is a third of the pass
                let i = (lid.y + dy) * 20u + lid.x;
                let v0 = dg[i + 0u]; es += v0.x; s1 += v0.y; s2 += v0.y * v0.y;
                let v1 = dg[i + 1u]; es += v1.x; s1 += v1.y; s2 += v1.y * v1.y;
                let v2 = dg[i + 2u]; es += v2.x; s1 += v2.y; s2 += v2.y * v2.y;
                let v3 = dg[i + 3u]; es += v3.x; s1 += v3.y; s2 += v3.y * v3.y;
                let v4 = dg[i + 4u]; es += v4.x; s1 += v4.y; s2 += v4.y * v4.y;
            }
            es = es / 25.0;
            let sd = sqrt(max(s2 / 25.0 - (s1 / 25.0) * (s1 / 25.0), 0.0));
            f = clamp((PIN_HI - es) / (0.5 * PIN_HI), 0.0, 1.0) * clamp((sd - PIN_TEX) / PIN_TEX, 0.0, 1.0);
        }
        pin[gid.y * p.fw + gid.x] = pack2x16unorm(vec2<f32>(es * 16.0, f));
        if (f > 0.0) { atomicOr(&weighs, 1u << ((lid.y / 2u) * 4u + lid.x / 4u)); }
    }
    workgroupBarrier();
    if (li == 0u) { pin[p.fw * p.fh + wid.y * ((p.fw + 15u) / 16u) + wid.x] = atomicLoad(&weighs); }
    if (li < 16u && wid.y * 16u + li < p.h) { put_row(wid.x * 16u, wid.y * 16u + li, 0xffffu, li); }
    let tw = (p.w + 7u) / 8u;
    let t = wid.xy * 2u + vec2<u32>(li % 2u, li / 2u);
    if (li < 4u && t.x < tw && t.y < (p.h + 7u) / 8u) {
        outp[t.y * tw + t.x] = f16(f32(atomicLoad(&counts[li])) / 64.0);
    }
}
