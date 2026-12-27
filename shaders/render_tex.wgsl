enable f16;
// Fast render (option fast_render): render.wgsl from the source textures straight to the output, static folded in
// sa / sb / sr: linear-t reuse of t = 0.5 maps (option linear_t), 1 / 1 / 1 = as computed; R_t is BGR
struct Par { w: u32, h: u32, wp: u32, hp: u32, hq: u32, wq: u32, fsx: f32, fsy: f32, min_age: f32, use_static: u32, sa: f32, sb: f32, sr: f32, cubic: u32, decisive: u32, levels: u32, mw: u32, ss: u32, sw: u32, sh: u32, swp: u32, t: f32, cx: f32, cy: f32, gx: f32, gy: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
// pack_maps.wgsl: the quarter-cell maps, layer 0 flow (4), 1 classes (A's share of the two sources, the in-place class'
// share of the whole, the coherent pick), 2 residual (3, BGR; decisive bit 9: the model has one)
@group(0) @binding(3) var maps: texture_2d_array<f32>;
@group(0) @binding(6) var<storage, read> age: array<f16>;
@group(0) @binding(7) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var<uniform> pp: Par;
@group(0) @binding(9) var<storage, read> marks: array<u32>;   // keep_static_raise.wgsl, its two bits a position from word `levels` on
@group(0) @binding(10) var<storage, read> smask: array<u32>;   // static_mask_bits.wgsl
@group(0) @binding(11) var<storage, read> pin: array<u32>;   // pin_stats.wgsl
@group(0) @binding(12) var<storage, read> photo: array<f32>;   // photo_stats.wgsl

// what the render compares and writes: SDR frames as they are; HDR frames get hdr_render.wgsl's (hdr.rs). A fade's
// gain and offset are measured on what `ana` gives: `relit` takes a sample and that, relit, which here is the sample's
fn ana(c: vec3<f32>) -> vec3<f32> { return c; }
fn lim(c: vec3<f32>) -> vec3<f32> { return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)); }
fn add_res(c: vec3<f32>, r: vec3<f32>) -> vec3<f32> { return c + r; }
fn pix(c: vec3<f32>) -> vec4<f32> { return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0); }
fn relit(c: vec3<f32>, a: vec3<f32>) -> vec3<f32> { return a; }
fn seen(s: vec3<f32>) {}
fn bound(c: vec3<f32>) -> vec3<f32> { return c; }

// motion and visibility are read this many quarter cells in from the border, where the network's own are unreliable
const EDGE_Q: f32 = 4.0;
// FH_Pin: the margin the warped difference must clear on top of three times the sources' own (pin_stats.wgsl), in 0..1
const PIN_M: f32 = 0.01;
// the coherent pick off the middle: none of the nearer source within PICK_NEAR of the middle (in 1 - 2t), where the
// vote does better, all of it from a quarter of the interval out
const PICK_NEAR: f32 = 0.2;
// a map at quarter-cell position (x, y), bilinear and clamped at the border like the cells' own interpolation
fn mq(layer: i32, x: f32, y: f32) -> vec4<f32> {
    return textureSampleLevel(maps, samp, vec2<f32>((x + 0.5) / f32(pp.wq), (y + 0.5) / f32(pp.hq)), layer, 0.0);
}
// = grid_sample bilinear, align_corners=True, border padding, at pixel indices (x, y)
fn bi(t: texture_2d<f32>, x: f32, y: f32) -> vec3<f32> {
    let s = textureSampleLevel(t, samp, vec2<f32>((x + 0.5) / f32(pp.w), (y + 0.5) / f32(pp.h)), 0.0).rgb;
    seen(s);
    return s;
}
fn held(t: texture_2d<f32>, at: vec2<i32>) -> vec3<f32> {
    let s = textureLoad(t, at, 0).rgb;
    seen(s);
    return s;
}
fn sample(t: texture_2d<f32>, gx: f32, gy: f32) -> vec3<f32> {
    if (pp.cubic != 0u) { return sample_cubic(t, gx, gy); }
    return bi(t, gx, gy);
}
// Keys cubic convolution, a = -0.75, border clamp (= grid_sample bicubic, align_corners=True, border padding), from 5
// bilinear samples instead of 16 texels: the two inner taps of each axis carry positive weights, so one bilinear
// sample between them gives both (3 x 3 samples), and the four corner samples, products of two negative lobes, weigh
// at most about 1 % each and are left out, the rest renormalized. Texture units, not arithmetic, limit the render on
// GPUs with few of them; the sampler's interpolation weights are coarser than f32 (8 fractional bits on NVIDIA).
const KEYS_A: f32 = -0.75;
// an axis' weights at t past the second tap: the outer taps' (lo, hi), the inner two's together (mid), and where
// between those one sample gives both (at); u = a t (1 - t) is the part they share
struct Axis { lo: f32, mid: f32, hi: f32, at: f32 };
fn axis(t: f32) -> Axis {
    let r = 1.0 - t;
    let u = KEYS_A * t * r;
    let mid = 1.0 - u;
    return Axis(u * r, mid, u * t, (((KEYS_A + 2.0) * r - (KEYS_A + 3.0)) * r * r + 1.0) / mid);
}
fn sample_cubic(t: texture_2d<f32>, gx: f32, gy: f32) -> vec3<f32> {
    let px = floor(gx); let py = floor(gy);
    let ax = axis(gx - px); let ay = axis(gy - py);
    let x = vec3<f32>(px - 1.0, px + ax.at, px + 2.0);
    let y = vec3<f32>(py - 1.0, py + ay.at, py + 2.0);
    let mid = bi(t, x.x, y.y) * ax.lo + bi(t, x.y, y.y) * ax.mid + bi(t, x.z, y.y) * ax.hi;
    let col = bi(t, x.y, y.x) * ay.lo + bi(t, x.y, y.z) * ay.hi;
    // the kept weights sum to ay.mid (middle row) plus ax.mid * (ay.lo + ay.hi) (middle column), as each axis sums to 1
    return (mid * ay.mid + col * ax.mid) / (ay.mid + ax.mid * (1.0 - ay.mid));
}
// 1 on the frame (pixel centres 0 .. w - 1), down to 0 a pixel beyond it, where a sample repeats the edge
fn inside(gx: f32, gy: f32) -> f32 {
    return clamp(min(min(gx, f32(pp.w) - 1.0 - gx), min(gy, f32(pp.h) - 1.0 - gy)) + 1.0, 0.0, 1.0);
}
// the age at (x, y) of the static plane, the frame's pixels or its 2 x 2 cells (ss = 1, the half-resolution protection):
// what is further from min_age than the ramp counts as 0
fn age_at(x: u32, y: u32) -> f32 {
    let i = pp.levels + 2u * (y * pp.mw + x / 32u);
    let short = ((marks[i] >> (x % 32u)) & 1u) != 0u;
    let more = ((marks[i + 1u] >> (x % 32u)) & 1u) != 0u;
    if (short) { return select(pp.min_age - 1.0, pp.min_age, more); }
    if (more) { return f32(age[y * pp.swp + x]); }
    return 0.0;
}
fn on_static(gx: f32, gy: f32) -> bool {
    let cx = i32(round(gx)); let cy = i32(round(gy));
    let sx = cx >> pp.ss; let sy = cy >> pp.ss;
    // inside the frame the mask holds this test's answer; outside, the clamped neighbours are other cells' and it runs
    if (cx >= 0 && cx < i32(pp.w) && cy >= 0 && cy < i32(pp.h)) {
        return ((smask[u32(sy) * pp.mw + u32(sx) / 32u] >> (u32(sx) % 32u)) & 1u) != 0u;
    }
    for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
        let xx = u32(clamp(sx + dx, 0, i32(pp.sw) - 1)); let yy = u32(clamp(sy + dy, 0, i32(pp.sh) - 1));
        if (age_at(xx, yy) >= pp.min_age) { return true; }
    } }
    return false;
}

// pin_stats.wgsl's bit of the pixel's 4 x 2 block: whether any pin's weight there is above zero
fn may_pin(x: u32, y: u32) -> bool {
    let word = pin[pp.w * pp.h + (y / 16u) * ((pp.w + 15u) / 16u) + x / 16u];
    return ((word >> (((y % 16u) / 2u) * 4u + (x % 16u) / 4u)) & 1u) != 0u;
}
// frame position p in cells of the maps, and the position in them where flow and classes are read for it
fn cell(p: vec2<f32>) -> vec2<f32> {
    return (p + 0.5) * vec2<f32>(f32(pp.wq), f32(pp.hq)) / vec2<f32>(f32(pp.wp), f32(pp.hp)) - 0.5;
}
fn within(q: vec2<f32>) -> vec2<f32> {
    return clamp(q, vec2<f32>(EDGE_Q), vec2<f32>(f32(pp.wq), f32(pp.hq)) - 1.0 - EDGE_Q);
}
// the maps hold the motion to A and to B from the same point, so their difference is A to B at any phase; frame pixels
fn motion(q: vec2<f32>) -> vec2<f32> {
    let f = mq(0, q.x, q.y);
    return (f.zw - f.xy) * vec2<f32>(pp.fsx, pp.fsy);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x; let y = gid.y;
    if (x >= pp.w || y >= pp.h) { return; }
    let here = vec2<i32>(gid.xy);
    var p = vec2<f32>(gid.xy);
    // the camera warp's middles, in frame pixels: (cx, cy) the shift from the sources' blended camera to the camera
    // at this frame's moment, (gx, gy) the camera's motion A to B; what stands still on the screen while it turns stays
    if (pp.cx != 0.0 || pp.cy != 0.0) {
        // world content moves on the screen with the turn, whatever its own motion; a weapon, a HUD or a target the
        // crosshair tracks stands still on it
        let lg = max(2.0, length(vec2<f32>(pp.gx, pp.gy)));
        p -= vec2<f32>(pp.cx, pp.cy) * clamp((length(motion(within(cell(p)))) - 0.25 * lg) / (0.5 * lg), 0.0, 1.0);
    }
    // linear_t reuses the maps of the middle: what is at this pixel at phase t stood (0.5 - t) of its motion away from
    // it at the middle, and its maps are there (sa = 2t). One step of the fixed point: where the motion is smooth a
    // second one moves nothing. Bit 10: the finer maps of precise motion, whose edges a second one still finds
    var at = cell(p);
    if (pp.sa != 1.0) {
        at = cell(p - 0.5 * (pp.sa - 1.0) * motion(within(at)));
        if ((pp.decisive & 1024u) != 0u) { at = cell(p - 0.5 * (pp.sa - 1.0) * motion(within(at))); }
    }
    let q = within(at);
    let fl = mq(0, q.x, q.y);
    let kind = mq(1, q.x, q.y);
    let gxa = p.x + fl.x * pp.fsx * pp.sa; let gya = p.y + fl.y * pp.fsy * pp.sa;
    let gxb = p.x + fl.z * pp.fsx * pp.sb; let gyb = p.y + fl.w * pp.fsy * pp.sb;
    var wa = kind.x * (2.0 - pp.sa); var wb = (1.0 - kind.x) * (2.0 - pp.sb);
    let wn = max(wa + wb, 1e-6); wa = wa / wn; wb = wb / wn;
    var r_k = pp.sr; var raw = 0.0;
    // at a panning edge one source looks beyond the frame; the other one shows what is there
    let ka = inside(gxa, gya); let kb = inside(gxb, gyb);
    if (min(ka, kb) < 1.0 && wa * ka + wb * kb > 1e-4) {
        let n = wa * ka + wb * kb; wa = wa * ka / n; wb = wb * kb / n; r_k = r_k * min(ka, kb);
    }
    var ca = sample(tex_a, gxa, gya); var cb = sample(tex_b, gxb, gyb);
    var aa = ana(ca); var ab = ana(cb);
    // bit 8: under a change of light over the whole picture (photo_stats.wgsl) both warped sources are relit to the
    // phase's light, so the pick and the mix follow the fade and the sources differ only by what moved
    var flat = 0.0;
    if ((pp.decisive & 256u) != 0u) {
        flat = photo[7];
        let e = photo[6];
        if (e > 0.0) {
            let g = vec3<f32>(photo[0], photo[1], photo[2]); let o = vec3<f32>(photo[3], photo[4], photo[5]);
            aa = lim(mix(aa, g * aa + o, pp.t * e));
            ab = lim(mix(ab, (ab - o) / g, (1.0 - pp.t) * e));
            ca = relit(ca, aa); cb = relit(cb, ab);
        }
    }
    let ef = dot(abs(aa - ab), vec3<f32>(1.0 / 3.0));
    if ((pp.decisive & 1u) != 0u) {
        // a frame of one colour (a fade from or to black) has nothing to pick: the soft blend fades
        let k = clamp((ef - 0.04) / 0.08, 0.0, 1.0) * (1.0 - flat);
        var pa = select(0.0, 1.0, wa >= wb);
        // bit 6: the coherent pick (pick.wgsl)
        // with linear_t the pick is voted at the middle; off it, the nearer source moves its pixels less and errs less
        if ((pp.decisive & 64u) != 0u) {
            pa = kind.z;
            if (pp.sa != 1.0) {
                let u = 1.0 - 2.0 * pp.t;
                pa = mix(pa, select(0.0, 1.0, u > 0.0), clamp((abs(u) - PICK_NEAR) / (0.5 - PICK_NEAR), 0.0, 1.0));
            }
        }
        wa = mix(wa, pa, k); wb = mix(wb, 1.0 - pa, k); r_k = r_k * (1.0 - k);
    }
    if (pp.use_static != 0u) {
        let sa = on_static(gxa, gya); let sb = on_static(gxb, gyb);
        if (sa && sb) { r_k = 0.0; raw = 1.0; } else if (sa) { r_k = 0.0; wa = 0.0; wb = 1.0; } else if (sb) { r_k = 0.0; wa = 1.0; wb = 0.0; }
    }
    var c = ca * wa + cb * wb;
    if ((pp.decisive & 512u) != 0u) { c = add_res(c, mq(2, at.x, at.y).zyx * r_k); }   // BGR -> RGB
    c = bound(c);
    // bit 4: the fourth class, in place: its share goes from the warped blend to the unwarped sources mixed by t
    if ((pp.decisive & 16u) != 0u && kind.y > 0.0) {
        c = mix(c, mix(held(tex_a, here), held(tex_b, here), pp.t), kind.y);
    }
    // bit 7: FH_Pin (options.rs); the patch's statistics come from the pair stage (pin_stats.wgsl). Most pixels leave at
    // the first test, where the warped sources agree, or at the second: the patch is no place for a pin
    if ((pp.decisive & 128u) != 0u && ef > PIN_M && may_pin(x, y)) {
        let s = unpack2x16unorm(pin[y * pp.w + x]);
        if (s.y > 0.0) {
            let w = clamp((ef - 3.0 * s.x / 16.0 - PIN_M) / PIN_M, 0.0, 1.0) * s.y;
            c = mix(c, 0.5 * (held(tex_a, here) + held(tex_b, here)), w);
        }
    }
    if (pp.use_static != 0u) {
        // age 0 is a pixel that changed in this pair: no share of the mean even at the shortest ramp (frames 1)
        let ag = age_at(x >> pp.ss, y >> pp.ss);
        let k = select(0.0, clamp((ag - pp.min_age + 2.0) / 2.0, 0.0, 1.0), ag >= 1.0);
        if (raw > 0.0 || k > 0.0) {
            // mixed by the phase: what FH_Anchor holds shows the world through, which goes on from one source to the other
            let own = mix(held(tex_a, here), held(tex_b, here), pp.t);
            c = mix(c, own, raw);
            c = mix(c, own, k);
        }
    }
    textureStore(dst, here, pix(c));
}
