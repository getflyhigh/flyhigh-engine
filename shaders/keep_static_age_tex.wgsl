enable f16;
// Static protection, age pass on the fast path: keep_static_age.wgsl reading the two source textures
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, _b: u32, fw: u32, fh: u32, scale: u32, _a: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> p: P;
// protection mask (option protection_mask): 1 = never interpolate, read as age 255; zeros when use_mask is 0
@group(0) @binding(4) var<storage, read> mask: array<f16>;
@group(0) @binding(5) var<storage, read_write> state: array<f16>;   // [2][hp][wp], then a lock per 8 x 8 tile
@group(0) @binding(6) var<storage, read> near: array<f16>;   // keep_static_near.wgsl
@group(0) @binding(7) var<storage, read> pix: array<u32>;   // keep_static_change_tex.wgsl, a bit a position
@group(0) @binding(8) var<storage, read_write> own: array<f16>;   // per 8 x 8 tile, its largest age (age_tiles.wgsl)
@group(0) @binding(9) var lin: sampler;   // the half-resolution plane: a cell's mean is one bilinear sample
// bit x % 32 of word (y, x / 32): whether the age at (x, y) reaches min_age (static_mask_bits.wgsl)
@group(0) @binding(10) var<storage, read_write> old: array<u32>;

// state: [0] unchanged pairs + 256 x those with change around (up to VERIFIED, max 767, exact in f16), [1] the run
const VERIFIED: f32 = 2.0;
// a flat 3 x 3 is no evidence of standing still (a panned flat fill); an overlay has an edge of its own
const FLAT: f32 = 0.03;
// a screen-locked tile (a HUD): TILE_MIN pixels unchanged in this pair that stood while the picture moved for two pairs
// or more gain a step of lock, fewer lose LOCK_DROP; keep_static_lock.wgsl reads the locks
const TILE_MIN: u32 = 12u;
const LOCK_MAX: f32 = 7.0;
const LOCK_DROP: f32 = 2.0;
// per tile of the workgroup's four
var<workgroup> standing: array<atomic<u32>, 4>;
var<workgroup> amax: array<atomic<u32>, 4>;
// per row of the workgroup: one word of `old`
var<workgroup> row_old: array<atomic<u32>, 8>;
fn lock_tile(tile: u32, k: u32, planes: u32) {
    let at = planes * p.hp * p.wp + tile;
    let l = f32(state[at]);
    state[at] = f16(select(max(l - LOCK_DROP, 0.0), min(l + 1.0, LOCK_MAX), atomicLoad(&standing[k]) >= TILE_MIN));
}
// cell q of the plane in frame t: the pixel, or the mean of a 2 x 2 cell from the bilinear sample at its centre
fn cell(t: texture_2d<f32>, q: vec2<i32>) -> vec3<f32> {
    if (p.scale == 1u) { return textureLoad(t, q, 0).rgb; }
    let c = vec2<f32>(q * 2 + vec2<i32>(1)) / vec2<f32>(f32(p.fw), f32(p.fh));
    return textureSampleLevel(t, lin, c, 0.0).rgb;
}
// whether the 3 x 3 around t varies by FLAT or more in either frame; done at the first neighbour that does, which on
// the edges of an overlay is one of the first
fn textured_at(t: vec2<i32>, hi: vec2<i32>) -> bool {
    let ca = cell(tex_a, t);
    let cb = cell(tex_b, t);
    for (var k = 0; k < 9; k++) {
        let q = clamp(t + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), hi);
        let da = abs(cell(tex_a, q) - ca);
        let db = abs(cell(tex_b, q) - cb);
        if (max(max(da.r, max(da.g, da.b)), max(db.r, max(db.g, db.b))) >= FLAT) { return true; }
    }
    return false;
}
// keep_static_age_ring.wgsl takes these two over outside a browser (gpu/pipeline.rs)
fn stage(wid: vec3<u32>, li: u32) {}
fn textured(gid: vec3<u32>, lid: vec3<u32>, t: vec2<i32>, hi: vec2<i32>) -> bool { return textured_at(t, hi); }
// `pix` a word at a time: word k of row y with the plane's edge pixels repeated beyond it, as a clamped position reads
fn word(y: i32, k: i32) -> u32 {
    let n = i32((p.w + 31u) / 32u);
    let row = u32(clamp(y, 0, i32(p.h) - 1)) * u32(n);
    let end = (p.w - 1u) % 32u;
    if (k < 0) { return 0u - (pix[row] & 1u); }
    let v = pix[row + u32(min(k, n - 1))];
    if (k < n - 1) { return v; }
    let past = 0u - ((v >> end) & 1u);
    if (k > n - 1) { return past; }
    return v | (past << end);
}
// per row of the workgroup, a bit a pixel: whether it changed, and whether anything around it did (the 3 x 3, and
// eight directions at 4, 8, 16 and 32 pixels)
var<workgroup> row_changed: array<u32, 8>;
var<workgroup> row_moved: array<atomic<u32>, 8>;
// whether a tile within reach of the tile changed, a byte of ones each
var<workgroup> row_near: atomic<u32>;
const ROWS: u32 = 11u;
fn around(wid: vec3<u32>, li: u32) {
    if (li >= 8u * ROWS) { return; }
    let r = li / ROWS; let k = i32(li % ROWS);
    var by = k - 1;   // -1, 0, 1, then the four distances up and down
    if (k > 2) { by = select(1, -1, k % 2 == 0) * (4i << u32((k - 3) / 2)) / i32(p.scale); }
    let y = i32(min(wid.y * 8u + r, p.h - 1u)) + by;
    let x = i32(wid.x);
    let l = word(y, x - 1); let m = word(y, x); let h = word(y, x + 1);
    var v = 0u;
    if (by == 0) { row_changed[r] = m; } else { v = m; }
    for (var i = 0u; i < 5u; i++) {
        var s = 1u;
        if (i > 0u) { s = (2u << i) / p.scale; }
        // straight up and down the search looks sideways as far as it looks up
        if (by == 0 || u32(abs(by)) == s) {
            if (s == 32u) { v |= l | h; } else { v |= (m >> s) | (h << (32u - s)) | (m << s) | (l >> (32u - s)); }
        }
    }
    atomicOr(&row_moved[r], v);
}

// a workgroup is four 8 x 8 tiles side by side: its rows of 32 pixels read whole memory segments
@compute @workgroup_size(32, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li < 4u) {
        atomicStore(&standing[li], 0u);
        atomicStore(&amax[li], 0u);
    }
    if (li < 8u) { atomicStore(&row_old[li], 0u); atomicStore(&row_moved[li], 0u); }
    if (li == 0u) { atomicStore(&row_near, 0u); }
    stage(wid, li);
    workgroupBarrier();
    around(wid, li);
    let nx = wid.x * 4u + li;
    if (li < 4u && nx * 8u < p.w
        && f32(near[min(wid.y * 8u, p.h - 1u) / 8u * ((p.w + 7u) / 8u) + nx]) > 0.0) {
        atomicOr(&row_near, 0xffu << (8u * li));
    }
    workgroupBarrier();
    if (gid.x < p.wp && gid.y < p.hp) { age(gid, lid); }
    workgroupBarrier();
    let tw = (p.wp + 7u) / 8u;
    let mw = (p.wp + 31u) / 32u;
    if (li < 8u && wid.y * 8u + li < p.hp && wid.x < mw) {
        old[(wid.y * 8u + li) * mw + wid.x] = atomicLoad(&row_old[li]);
    }
    if (li < 4u && wid.x * 4u + li < tw) {
        let tile = wid.y * tw + wid.x * 4u + li;
        lock_tile(tile, li, 2u);
        own[tile] = f16(f32(i32(atomicLoad(&amax[li]))) - 256.0);
    }
}

fn age(gid: vec3<u32>, lid: vec3<u32>) {
    let k = lid.x / 8u;
    // a position of the padding stands for the frame's last one of its row, whose bit is in the same word
    let t = vec2<i32>(i32(min(gid.x, p.w - 1u)), i32(min(gid.y, p.h - 1u)));
    let hi = vec2<i32>(i32(p.w) - 1, i32(p.h) - 1);
    let o = gid.y * p.wp + gid.x;
    let plane = p.hp * p.wp;
    let bit = u32(t.x) % 32u;
    let same = ((row_changed[lid.y] >> bit) & 1u) == 0u;
    var raw = 0.0; var seen = 0.0; var run = 0.0;
    if (same) {
        run = min(f32(state[plane + o]) + 1.0, 255.0);
        if (textured(gid, lid, t, hi)) {
            let moved = ((atomicLoad(&row_moved[lid.y]) & atomicLoad(&row_near)) >> bit) & 1u;
            let both = f32(state[o]);
            let before = floor(both / 256.0);
            raw = min(both - before * 256.0 + 1.0, 255.0);
            seen = min(before + f32(moved), VERIFIED);
        }
    }
    state[o] = f16(raw + seen * 256.0);
    state[plane + o] = f16(run);
    // the run goes out negated where unprotected: the still test only trusts several unchanged pairs
    let aged = f16(select(-run, raw, seen >= VERIFIED));
    let final_age = select(aged, f16(255.0), p.use_mask != 0u && f32(mask[o]) > 0.5);
    outp[o] = final_age;
    if (gid.x < p.w && f32(final_age) >= p.min_age) { atomicOr(&row_old[lid.y], 1u << lid.x); }
    // ages are whole numbers in [-255, 255]
    atomicMax(&amax[k], u32(i32(f32(final_age)) + 256));
    if (raw >= 1.0 && seen >= 2.0) { atomicAdd(&standing[k], 1u); }
}
