enable f16;
// Static protection, age pass on the fast path: keep_static_age.wgsl reading the two source textures
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, _b: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> outp: array<f16>;
@group(0) @binding(3) var<uniform> p: P;
// protection mask (option protection_mask): 1 = never interpolate, read as age 255; zeros when use_mask is 0
@group(0) @binding(4) var<storage, read> mask: array<f16>;
@group(0) @binding(5) var<storage, read_write> state: array<f16>;   // [2][hp][wp], then a lock per 8 x 8 tile
@group(0) @binding(6) var<storage, read> near: array<f16>;   // keep_static_near.wgsl
@group(0) @binding(7) var<storage, read> pix: array<f16>;   // keep_static_change_tex.wgsl, 1 = changed
@group(0) @binding(8) var<storage, read_write> own: array<f16>;   // per 8 x 8 tile, its largest age (age_tiles.wgsl)

// state: [0] unchanged pairs + 256 x those with change around (up to VERIFIED, max 767, exact in f16), [1] the run
const R: i32 = 1;
const DIRS = array<vec2<i32>, 8>(vec2<i32>(1, 0), vec2<i32>(-1, 0), vec2<i32>(0, 1), vec2<i32>(0, -1),
                                 vec2<i32>(1, 1), vec2<i32>(-1, 1), vec2<i32>(1, -1), vec2<i32>(-1, -1));
const FAR = array<i32, 4>(4, 8, 16, 32);
const VERIFIED: f32 = 2.0;
// a flat 3 x 3 is no evidence of standing still (a panned flat fill); an overlay has an edge of its own
const FLAT: f32 = 0.03;
// the run goes out negated where unprotected: the still test only trusts several unchanged pairs
fn decide(o: u32, plane: u32, still: bool, moved: bool, same: bool) -> f16 {
    var raw = 0.0; var seen = 0.0; var run = 0.0;
    if (still) {
        let both = f32(state[o]);
        let before = floor(both / 256.0);
        raw = min(both - before * 256.0 + 1.0, 255.0);
        seen = min(before + select(0.0, 1.0, moved), VERIFIED);
    }
    if (same) { run = min(f32(state[plane + o]) + 1.0, 255.0); }
    state[o] = f16(raw + seen * 256.0);
    state[plane + o] = f16(run);
    return f16(select(-run, raw, seen >= VERIFIED));
}
// a screen-locked tile (a HUD): TILE_MIN pixels unchanged in this pair that stood while the picture moved for two pairs
// or more gain a step of lock, fewer lose LOCK_DROP; keep_static_lock.wgsl reads the locks
const TILE_MIN: u32 = 12u;
const LOCK_MAX: f32 = 7.0;
const LOCK_DROP: f32 = 2.0;
var<workgroup> standing: atomic<u32>;
var<workgroup> amax: atomic<u32>;
var<workgroup> anysame: atomic<u32>;
// the tile's 10 x 10 neighbourhood of both frames: spread() reads nine texels around each pixel, from here instead of
// the texture units (twenty fetches a pixel on a still frame); entry i holds the texel at clamp(o0 + i)
var<workgroup> na: array<vec3<f32>, 100>;
var<workgroup> nb: array<vec3<f32>, 100>;
fn lock_tile(tile: u32, planes: u32) {
    let at = planes * p.hp * p.wp + tile;
    let l = f32(state[at]);
    state[at] = f16(select(max(l - LOCK_DROP, 0.0), min(l + 1.0, LOCK_MAX), atomicLoad(&standing) >= TILE_MIN));
}
fn at(q: vec2<i32>, o0: vec2<i32>) -> u32 {
    let i = q - o0;
    return u32(i.y) * 10u + u32(i.x);
}
fn spread(t: vec2<i32>, hi: vec2<i32>, o0: vec2<i32>) -> f32 {
    let ca = na[at(t, o0)];
    let cb = nb[at(t, o0)];
    var m = 0.0;
    for (var dy = -1; dy <= 1; dy++) { for (var dx = -1; dx <= 1; dx++) {
        let q = at(clamp(t + vec2<i32>(dx, dy), vec2<i32>(0), hi), o0);
        let da = abs(na[q] - ca);
        let db = abs(nb[q] - cb);
        m = max(m, max(max(da.r, max(da.g, da.b)), max(db.r, max(db.g, db.b))));
    } }
    return m;
}
fn changed(t: vec2<i32>) -> bool {
    return f32(pix[u32(t.y) * p.w + u32(t.x)]) > 0.5;
}

// a workgroup is one 8 x 8 tile
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        atomicStore(&standing, 0u);
        atomicStore(&amax, 0u);
        atomicStore(&anysame, 0u);
    }
    workgroupBarrier();
    let inb = gid.x < p.wp && gid.y < p.hp;
    let t = vec2<i32>(i32(min(gid.x, p.w - 1u)), i32(min(gid.y, p.h - 1u)));
    let same = inb && !changed(t);
    if (same) { atomicOr(&anysame, 1u); }
    workgroupBarrier();
    // a tile beyond the frame reads its clamped edge, so the corner comes from the clamped origin
    let hi = vec2<i32>(i32(p.w) - 1, i32(p.h) - 1);
    let o0 = min(vec2<i32>(wid.xy * 8u), hi) - vec2<i32>(1);
    if (atomicLoad(&anysame) != 0u) {
        for (var e = li; e < 100u; e += 64u) {
            let q = clamp(o0 + vec2<i32>(i32(e % 10u), i32(e / 10u)), vec2<i32>(0), hi);
            na[e] = textureLoad(tex_a, q, 0).rgb;
            nb[e] = textureLoad(tex_b, q, 0).rgb;
        }
    }
    workgroupBarrier();
    if (inb) { age(gid, t, same, o0); }
    workgroupBarrier();
    if (li == 0u) {
        let tile = wid.y * ((p.wp + 7u) / 8u) + wid.x;
        lock_tile(tile, 2u);
        own[tile] = f16(f32(i32(atomicLoad(&amax))) - 256.0);
    }
}

fn age(gid: vec3<u32>, t: vec2<i32>, same: bool, o0: vec2<i32>) {
    let hi = vec2<i32>(i32(p.w) - 1, i32(p.h) - 1);
    let o = gid.y * p.wp + gid.x;
    var still = false;
    if (same) { still = spread(t, hi, o0) >= FLAT; }
    var moved = false;
    if (still && f32(near[u32(t.y / 8) * ((p.w + 7u) / 8u) + u32(t.x / 8)]) > 0.0) {
        for (var k = 0; k < 9 && !moved; k++) {
            moved = changed(clamp(t + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), hi));
        }
        for (var k = 0; k < 32 && !moved; k++) {
            moved = changed(clamp(t + DIRS[k / 4] * FAR[k % 4], vec2<i32>(0), hi));
        }
    }
    let aged = decide(o, p.hp * p.wp, still, moved, same);
    let final_age = select(aged, f16(255.0), p.use_mask != 0u && f32(mask[o]) > 0.5);
    outp[o] = final_age;
    // ages are whole numbers in [-255, 255]
    atomicMax(&amax, u32(i32(f32(final_age)) + 256));
    let both = f32(state[o]);
    let seen = floor(both / 256.0);
    if (both - seen * 256.0 >= 1.0 && seen >= 2.0) { atomicAdd(&standing, 1u); }
}
