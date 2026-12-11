enable f16;
// Fast render (option render "fast"): render.wgsl from the source textures straight to the output, static folded in
// sa / sb / sr: linear-t reuse of t = 0.5 maps (option linear_t), 1 / 1 / 1 = as computed; R_t is BGR
struct Par { w: u32, h: u32, wp: u32, hp: u32, hq: u32, wq: u32, f0: u32, v0: u32, fsx: f32, fsy: f32, vs: f32, min_age: f32, use_static: u32, sa: f32, sb: f32, sr: f32, cubic: u32, decisive: u32, tw: u32, _c: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
// pack_maps.wgsl: per quarter cell flow (4), visibility (3, 0), residual (3, 0, BGR)
@group(0) @binding(3) var<storage, read> maps: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read> age: array<f16>;
@group(0) @binding(7) var dst: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(8) var<uniform> pp: Par;
@group(0) @binding(9) var<storage, read> tiles: array<f16>;   // age_tiles.wgsl

// motion and visibility are read this many quarter cells in from the border, where the network's own are unreliable
const EDGE_Q: f32 = 4.0;
fn bil4(v00: f32, v01: f32, v10: f32, v11: f32, fx: f32, fy: f32) -> f32 {
    return (v00 * (1.0 - fx) + v01 * fx) * (1.0 - fy) + (v10 * (1.0 - fx) + v11 * fx) * fy;
}
fn q(buf_sel: u32, ch: u32, y0: u32, y1: u32, x0: u32, x1: u32, fx: f32, fy: f32) -> f32 {
    let w = pp.wq;
    return bil4(f32(maps[(y0 * w + x0) * 3u + buf_sel][ch]), f32(maps[(y0 * w + x1) * 3u + buf_sel][ch]),
                f32(maps[(y1 * w + x0) * 3u + buf_sel][ch]), f32(maps[(y1 * w + x1) * 3u + buf_sel][ch]), fx, fy);
}
// = grid_sample bilinear, align_corners=True, border padding, at pixel indices (x, y)
fn sample(t: texture_2d<f32>, gx: f32, gy: f32) -> vec3<f32> {
    if (pp.cubic != 0u) { return sample_cubic(t, gx, gy); }
    return textureSampleLevel(t, samp, vec2<f32>((gx + 0.5) / f32(pp.w), (gy + 0.5) / f32(pp.h)), 0.0).rgb;
}
// Keys cubic convolution, a = -0.75, border clamp (= grid_sample bicubic, align_corners=True, border padding), from 9
// bilinear samples instead of 16 texels: the two inner taps of each axis carry positive weights, so one bilinear
// sample between them gives both. Texture units, not arithmetic, limit the render on GPUs with few of them; the
// sampler's interpolation weights are coarser than f32 (8 fractional bits on NVIDIA).
fn cub1(x: f32) -> f32 { let a = -0.75; return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
fn cub2(x: f32) -> f32 { let a = -0.75; return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a; }
fn cubw(t: f32) -> vec4<f32> { return vec4<f32>(cub2(t + 1.0), cub1(t), cub1(1.0 - t), cub2(2.0 - t)); }
fn bi(t: texture_2d<f32>, x: f32, y: f32) -> vec3<f32> {
    return textureSampleLevel(t, samp, vec2<f32>((x + 0.5) / f32(pp.w), (y + 0.5) / f32(pp.h)), 0.0).rgb;
}
fn sample_cubic(t: texture_2d<f32>, gx: f32, gy: f32) -> vec3<f32> {
    let px = floor(gx); let py = floor(gy);
    let cx = cubw(gx - px); let cy = cubw(gy - py);
    let x = vec3<f32>(px - 1.0, px + cx.z / (cx.y + cx.z), px + 2.0); let wx = vec3<f32>(cx.x, cx.y + cx.z, cx.w);
    let y = vec3<f32>(py - 1.0, py + cy.z / (cy.y + cy.z), py + 2.0); let wy = vec3<f32>(cy.x, cy.y + cy.z, cy.w);
    let r0 = bi(t, x.x, y.x) * wx.x + bi(t, x.y, y.x) * wx.y + bi(t, x.z, y.x) * wx.z;
    let r1 = bi(t, x.x, y.y) * wx.x + bi(t, x.y, y.y) * wx.y + bi(t, x.z, y.y) * wx.z;
    let r2 = bi(t, x.x, y.z) * wx.x + bi(t, x.y, y.z) * wx.y + bi(t, x.z, y.z) * wx.z;
    return r0 * wy.x + r1 * wy.y + r2 * wy.z;
}
// 1 on the frame (pixel centres 0 .. w - 1), down to 0 a pixel beyond it, where a sample repeats the edge
fn inside(gx: f32, gy: f32) -> f32 {
    return clamp(min(min(gx, f32(pp.w) - 1.0 - gx), min(gy, f32(pp.h) - 1.0 - gy)) + 1.0, 0.0, 1.0);
}
// the largest age within a pixel of (x, y), or more: every age read around a position inside the frame is covered
fn oldest(x: u32, y: u32) -> f32 { return f32(tiles[(y / 8u) * pp.tw + x / 8u]); }
fn on_static(gx: f32, gy: f32) -> bool {
    let cx = i32(round(gx)); let cy = i32(round(gy));
    if (oldest(u32(clamp(cx, 0, i32(pp.w) - 1)), u32(clamp(cy, 0, i32(pp.h) - 1))) < pp.min_age) { return false; }
    for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
        let xx = u32(clamp(cx + dx, 0, i32(pp.w) - 1)); let yy = u32(clamp(cy + dy, 0, i32(pp.h) - 1));
        if (f32(age[yy * pp.wp + xx]) >= pp.min_age) { return true; }
    } }
    return false;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x; let y = gid.y;
    if (x >= pp.w || y >= pp.h) { return; }
    let iy = (f32(y) + 0.5) * f32(pp.hq) / f32(pp.hp) - 0.5; let ix = (f32(x) + 0.5) * f32(pp.wq) / f32(pp.wp) - 0.5;
    let qy0 = i32(floor(iy)); let qx0 = i32(floor(ix));
    let fy = iy - f32(qy0); let fx = ix - f32(qx0);
    let y0 = u32(clamp(qy0, 0, i32(pp.hq) - 1)); let y1 = u32(clamp(qy0 + 1, 0, i32(pp.hq) - 1));
    let x0 = u32(clamp(qx0, 0, i32(pp.wq) - 1)); let x1 = u32(clamp(qx0 + 1, 0, i32(pp.wq) - 1));
    let my = clamp(iy, EDGE_Q, f32(pp.hq) - 1.0 - EDGE_Q); let mx = clamp(ix, EDGE_Q, f32(pp.wq) - 1.0 - EDGE_Q);
    let my0 = i32(floor(my)); let mx0 = i32(floor(mx)); let mfy = my - f32(my0); let mfx = mx - f32(mx0);
    let m_y0 = u32(clamp(my0, 0, i32(pp.hq) - 1)); let m_y1 = u32(clamp(my0 + 1, 0, i32(pp.hq) - 1));
    let m_x0 = u32(clamp(mx0, 0, i32(pp.wq) - 1)); let m_x1 = u32(clamp(mx0 + 1, 0, i32(pp.wq) - 1));
    let gxa = f32(x) + q(0u, 0u, m_y0, m_y1, m_x0, m_x1, mfx, mfy) * pp.fsx * pp.sa; let gya = f32(y) + q(0u, 1u, m_y0, m_y1, m_x0, m_x1, mfx, mfy) * pp.fsy * pp.sa;
    let gxb = f32(x) + q(0u, 2u, m_y0, m_y1, m_x0, m_x1, mfx, mfy) * pp.fsx * pp.sb; let gyb = f32(y) + q(0u, 3u, m_y0, m_y1, m_x0, m_x1, mfx, mfy) * pp.fsy * pp.sb;
    let v0 = q(1u, 0u, m_y0, m_y1, m_x0, m_x1, mfx, mfy) * pp.vs; let v1 = q(1u, 1u, m_y0, m_y1, m_x0, m_x1, mfx, mfy) * pp.vs; let v2 = q(1u, 2u, m_y0, m_y1, m_x0, m_x1, mfx, mfy) * pp.vs;
    let m = max(v0, max(v1, v2));
    let e0 = exp(v0 - m); let e1 = exp(v1 - m); let e2 = exp(v2 - m); let s = e0 + e1 + e2;
    var wa = (e0 + 0.5 * e2) / s * (2.0 - pp.sa); var wb = (e1 + 0.5 * e2) / s * (2.0 - pp.sb);
    let wn = max(wa + wb, 1e-6); wa = wa / wn; wb = wb / wn;
    var r_k = pp.sr; var raw = 0.0;
    // at a panning edge one source looks beyond the frame; the other one shows what is there
    let ka = inside(gxa, gya); let kb = inside(gxb, gyb);
    if (min(ka, kb) < 1.0 && wa * ka + wb * kb > 1e-4) {
        let n = wa * ka + wb * kb; wa = wa * ka / n; wb = wb * kb / n; r_k = r_k * min(ka, kb);
    }
    let ca = sample(tex_a, gxa, gya); let cb = sample(tex_b, gxb, gyb);
    var stillw = 0.0;
    if ((pp.decisive & 2u) != 0u) {
        var es = 0.0;
        // the weight is zero once es reaches 0.03 or the warped difference; es only grows, so the first row can decide
        var open = true;
        for (var dy = -1; dy <= 1 && open; dy++) {
            for (var dx = -1; dx <= 1; dx++) {
                let q = vec2<i32>(clamp(i32(x) + dx, 0, i32(pp.w) - 1), clamp(i32(y) + dy, 0, i32(pp.h) - 1));
                es += dot(abs(textureLoad(tex_a, q, 0).rgb - textureLoad(tex_b, q, 0).rgb), vec3<f32>(1.0 / 3.0));
            }
            if (dy == -1) { open = es / 9.0 < min(dot(abs(ca - cb), vec3<f32>(1.0 / 3.0)), 0.03); }
        }
        if (open) {
            es = es / 9.0;
            let ef = dot(abs(ca - cb), vec3<f32>(1.0 / 3.0));
            stillw = clamp((ef - es) / 0.04, 0.0, 1.0) * select(0.0, 1.0, es < 0.03);
        }
    }
    if ((pp.decisive & 1u) != 0u) {
        let k = clamp((dot(abs(ca - cb), vec3<f32>(1.0 / 3.0)) - 0.04) / 0.08, 0.0, 1.0);
        let pa = select(0.0, 1.0, wa >= wb);
        wa = mix(wa, pa, k); wb = mix(wb, 1.0 - pa, k); r_k = r_k * (1.0 - k);
    }
    if (pp.use_static != 0u) {
        let sa = on_static(gxa, gya); let sb = on_static(gxb, gyb);
        if (sa && sb) { r_k = 0.0; raw = 1.0; } else if (sa) { r_k = 0.0; wa = 0.0; wb = 1.0; } else if (sb) { r_k = 0.0; wa = 1.0; wb = 0.0; }
    }
    let res = vec3<f32>(q(2u, 2u, y0, y1, x0, x1, fx, fy), q(2u, 1u, y0, y1, x0, x1, fx, fy), q(2u, 0u, y0, y1, x0, x1, fx, fy));   // BGR -> RGB
    var c = ca * wa + cb * wb + res * r_k;
    if (stillw > 0.0) {
        let here = vec2<i32>(i32(x), i32(y));
        c = mix(c, 0.5 * (textureLoad(tex_a, here, 0).rgb + textureLoad(tex_b, here, 0).rgb), stillw);
    }
    // both weights below are zero unless a source stood on a protected pixel or this one is within two pairs of it
    if (pp.use_static != 0u && (raw > 0.0 || oldest(x, y) > pp.min_age - 2.0)) {
        let own = 0.5 * (textureLoad(tex_a, vec2<i32>(i32(x), i32(y)), 0).rgb + textureLoad(tex_b, vec2<i32>(i32(x), i32(y)), 0).rgb);
        c = mix(c, own, raw);
        let k = clamp((f32(age[y * pp.wp + x]) - pp.min_age + 2.0) / 2.0, 0.0, 1.0);
        c = mix(c, own, k);
    }
    textureStore(dst, vec2<i32>(i32(x), i32(y)), vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
