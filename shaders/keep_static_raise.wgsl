enable f16;
// Static protection on the fast path, what the render holds: the ages keep_static_age_bits.wgsl counted, a HUD's pixels
// around a locked tile, and FH_Anchor's: where held contours are dense (anchor_spread.wgsl), near held where they are
// about to be (the render's two-pair ramp), and where anchor_hold.wgsl holds
struct P { w: u32, h: u32, wp: u32, hp: u32, tw: u32, th: u32, scale: u32, min_age: f32, hold: u32, hw: u32, hh: u32, hwp: u32, hhp: u32, reach: u32, tile: f32, planes: u32, use_mask: u32, every: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> dense: array<f16>;   // [th][tw], `tile` x `tile` frame pixels each
// the ages the ramp gives; with `every`, all of them, those further from min_age than the ramp as -1 (pan_apply.wgsl)
@group(0) @binding(1) var<storage, read_write> ages: array<f16>;
@group(0) @binding(2) var<uniform> p: P;
// bits as in keep_static_age_bits.wgsl. [hp][mw]: what no warped sample is taken from (static_mask_bits.wgsl); then
// [hp][mw][2], a position's two bits: both, the age reaches min_age; the first, it is one short of it; the second, it
// is in `ages`
@group(0) @binding(3) var<storage, read_write> marks: array<u32>;
@group(0) @binding(4) var<storage, read> state: array<u32>;   // keep_static_age_bits.wgsl's
// anchor_hold.wgsl's held bits, [hhp][hwp / 32], of its cells of `hold` x `hold` positions, and those cells' luma
// (keep_static_change_tex.wgsl) for whether they are nearly unchanged; none without `hold`
@group(0) @binding(5) var<storage, read> held: array<u32>;
@group(0) @binding(6) var<storage, read> luma: array<u32>;
// the host's protection mask as bits, [hp][mw], read with use_mask
@group(0) @binding(7) var<storage, read> mask: array<u32>;
@group(0) @binding(8) var<storage, read> pix: array<u32>;   // keep_static_change_tex.wgsl's
const QUIET: u32 = 0x8000u;

// the density from which a pixel starts to be held, and from which it is
const LO: f32 = 0.08;
const HI: f32 = 0.25;
// a pixel unchanged this pair within LOCK_REACH tiles of a locked one is held at once, the digit a counter has just lit
// too, which has no history of its own
const LOCK: u32 = 4u;
const LOCK_REACH: i32 = 3;

// a workgroup is 8 words of 8 rows, one row of 32 tiles; a thread takes a word
const WORDS: u32 = 64u;
// the locked tiles of the rows within LOCK_REACH, a bit a column from LOCK_REACH before the workgroup's first
const SIDE: i32 = 38;
var<workgroup> locks: array<atomic<u32>, 2>;
// the held words of the rows within reach of the workgroup (RW from its first), and those widened by `reach` cells
const RW: u32 = 10u;
var<workgroup> raw: array<u32, 240>;
var<workgroup> wide: array<u32, 240>;
// the words with a position to look at by itself: near a held one, or where the density is above LO
var<workgroup> busy: array<u32, WORDS>;
var<workgroup> busy_count: atomic<u32>;
// per word, a bit a position: the age is one short of min_age; FH_Anchor holds the position; it holds it, but not what
// is sampled from it; the ramp gives its age
var<workgroup> short: array<u32, WORDS>;
var<workgroup> kept_row: array<atomic<u32>, WORDS>;
var<workgroup> own_row: array<atomic<u32>, WORDS>;
var<workgroup> ramp_row: array<atomic<u32>, WORDS>;

fn at(x: i32, y: i32) -> f32 {
    return f32(dense[u32(clamp(y, 0, i32(p.th) - 1)) * p.tw + u32(clamp(x, 0, i32(p.tw) - 1))]);
}
// 2 where the cell of position (x, y) is held, 1 where it is nearly unchanged with a held cell within `reach` (the
// hold reaches into a glyph's inside), else 0; `y0` and `w0` are the window's first row and word
fn kept(x: u32, y: u32, y0: i32, w0: u32) -> u32 {
    let hx = x / p.hold; let hy = y / p.hold;
    let j = u32(i32(hy) - y0) * RW + hx / 32u - w0;
    if (((raw[j] >> (hx % 32u)) & 1u) != 0u) { return 2u; }
    if ((luma[hy * p.hwp + hx] & QUIET) == 0u) { return 0u; }
    var w = 0u;
    for (var dy = -i32(p.reach); dy < i32(p.reach) + 1; dy++) { w |= wide[u32(i32(j) + dy * i32(RW))]; }
    return (w >> (hx % 32u)) & 1u;
}

// position gid of the plane, column lx of the workgroup's word i
fn raise(gid: vec2<u32>, i: u32, lx: u32, y0: i32, w0: u32) {
    if (gid.x >= p.w || gid.y >= p.h) { return; }
    let q = (vec2<f32>(gid.xy) + 0.5) * f32(p.scale) / p.tile - 0.5;
    let t = vec2<i32>(floor(q)); let f = q - floor(q);
    let d = mix(mix(at(t.x, t.y), at(t.x + 1, t.y), f.x), mix(at(t.x, t.y + 1), at(t.x + 1, t.y + 1), f.x), f.y);
    var kp = 0u;
    if (p.hold != 0u) { kp = kept(gid.x, gid.y, y0, w0); }
    if (kp == 2u) { atomicOr(&kept_row[i], 1u << lx); }
    // the reach takes in still background beside the contours too, where what moves past keeps its samples
    else if (kp == 1u) { atomicOr(&own_row[i], 1u << lx); }
    else if (d > LO) {
        let k = smoothstep(LO, HI, d);
        if (k >= 1.0) { atomicOr(&kept_row[i], 1u << lx); return; }
        let age = select(-1.0, p.min_age - 1.0, ((short[i] >> lx) & 1u) != 0u);
        ages[gid.y * p.wp + gid.x] = max(f16(age), f16(p.min_age - 2.0 + 2.0 * k));
        atomicOr(&ramp_row[i], 1u << lx);
    }
}
// the word's positions whose age is n
fn counted(o: u32, plane: u32, n: u32) -> u32 {
    var v = state[(p.planes + 1u) * plane + o];
    for (var b = 0u; b < p.planes; b++) { v &= state[b * plane + o] ^ (((n >> b) & 1u) - 1u); }
    return v;
}

// whether any density that the positions of the word from (x, y) on are interpolated from is above LO
fn dense_near(x: u32, y: u32) -> bool {
    let q0 = vec2<i32>(floor((vec2<f32>(f32(x), f32(y)) + 0.5) * f32(p.scale) / p.tile - 0.5));
    let q1 = i32(floor((f32(x + 31u) + 0.5) * f32(p.scale) / p.tile - 0.5)) + 1;
    var most = 0.0;
    for (var i = q0.x; i < q1 + 1; i++) { most = max(most, max(at(i, q0.y), at(i, q0.y + 1))); }
    return most > LO;
}
// whether a held position is within reach of the word from (x, y) on
fn held_near(x: u32, y: u32, y0: i32, w0: u32) -> bool {
    let row = i32(u32(i32(y / p.hold) - y0) * RW - w0);
    let a = row + i32(x / p.hold / 32u); let b = row + i32((x + 31u) / p.hold / 32u);
    var w = 0u;
    for (var dy = -i32(p.reach); dy < i32(p.reach) + 1; dy++) {
        w |= wide[u32(a + dy * i32(RW))] | wide[u32(b + dy * i32(RW))];
    }
    return w != 0u;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(global_invocation_id) gid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let mw = (p.wp + 31u) / 32u;
    let plane = p.hp * mw;
    let o = gid.y * mw + gid.x;
    let inside = gid.x < mw && gid.y < p.h;
    if (li < 2u) { atomicStore(&locks[li], 0u); }
    if (li == 0u) { atomicStore(&busy_count, 0u); }
    atomicStore(&kept_row[li], 0u); atomicStore(&own_row[li], 0u); atomicStore(&ramp_row[li], 0u);
    var one_short = 0u;
    if (inside) {
        // at a min_age of 1 the ages one short of it are 0, those of the changed positions
        if (p.min_age > 1.0) { one_short = counted(o, plane, u32(p.min_age) - 1u); } else { one_short = pix[o]; }
    }
    short[li] = one_short;
    workgroupBarrier();
    let ptw = (p.wp + 7u) / 8u; let pth = (p.hp + 7u) / 8u;
    for (var e = i32(li); e < SIDE * (2 * LOCK_REACH + 1); e += 64) {
        let c = e % SIDE;
        let t = vec2<i32>(i32(wid.x) * 32 + c - LOCK_REACH, i32(wid.y) + e / SIDE - LOCK_REACH);
        if (all(t >= vec2<i32>(0)) && t.x < i32(ptw) && t.y < i32(pth)
            && state[(p.planes + 2u) * plane + u32(t.y) * ptw + u32(t.x)] >= LOCK) {
            atomicOr(&locks[c / 32], 1u << u32(c % 32));
        }
    }
    // the words of held cells within reach of the workgroup's positions
    let r = i32(p.reach);
    let y0 = i32(wid.y * 8u / max(p.hold, 1u)) - r;
    let n = i32((wid.y * 8u + 7u) / max(p.hold, 1u)) + r - y0 + 1;
    let w0 = max(i32(wid.x * 256u / max(p.hold, 1u)) - r, 0) / 32;
    let nw = min(i32((wid.x * 256u + 255u) / max(p.hold, 1u)) + r, i32(p.hw) - 1) / 32 - w0 + 1;
    if (p.hold != 0u) {
        for (var e = i32(li); e < n * nw; e += 64) {
            let yy = y0 + e / nw;
            var v = 0u;
            if (yy >= 0 && yy < i32(p.hh)) { v = held[u32(yy) * (p.hwp / 32u) + u32(w0 + e % nw)]; }
            raw[u32(e / nw) * RW + u32(e % nw)] = v;
        }
        workgroupBarrier();
        for (var e = i32(li); e < n * nw; e += 64) {
            let j = u32(e / nw) * RW + u32(e % nw);
            let c = raw[j];
            var l = 0u; var rr = 0u;
            if (e % nw > 0) { l = raw[j - 1u]; }
            if (e % nw < nw - 1) { rr = raw[j + 1u]; }
            var v = c;
            for (var s = 1u; s < p.reach + 1u; s++) {
                v |= (c << s) | (l >> (32u - s)) | (c >> s) | (rr << (32u - s));
            }
            wide[j] = v;
        }
    }
    workgroupBarrier();
    let x = gid.x * 32u;
    if (inside && x < p.w) {
        var near = dense_near(x, gid.y);
        if (p.hold != 0u && !near) { near = held_near(x, gid.y, y0, u32(w0)); }
        if (near) { busy[atomicAdd(&busy_count, 1u)] = li; }
    }
    workgroupBarrier();
    // the threads share the positions of the busy words
    let positions = 32u * atomicLoad(&busy_count);
    for (var e = li; e < positions; e += 64u) {
        let i = busy[e / 32u]; let lx = e % 32u;
        raise(vec2<u32>((wid.x * 8u + i % 8u) * 32u + lx, wid.y * 8u + i / 8u), i, lx, y0, u32(w0));
    }
    workgroupBarrier();
    if (!inside) { return; }
    // the locks within LOCK_REACH of the word's tiles: 7 columns from that of its number on
    let first = lid.x * 4u;
    var around = atomicLoad(&locks[0]) >> first;
    if (first != 0u) { around |= atomicLoad(&locks[1]) << (32u - first); }
    var near_lock = 0u;
    for (var b = 0u; b < 4u; b++) { if (((around >> b) & 0x7fu) != 0u) { near_lock |= 0xffu << (8u * b); } }
    var live = 0u;
    for (var b = 0u; b < p.planes; b++) { live |= state[b * plane + o]; }
    var old = counted(o, plane, u32(p.min_age)) | (live & near_lock) | atomicLoad(&kept_row[li]);
    if (p.use_mask != 0u) { old |= mask[o]; }
    let end = p.w - x;
    if (end < 32u) { old &= (1u << end) - 1u; }
    let held_here = old | atomicLoad(&own_row[li]);
    let ramp = atomicLoad(&ramp_row[li]);
    let m = vec2<u32>(held_here | (one_short & ~ramp), held_here | ramp);
    marks[o] = old;
    marks[plane + 2u * o] = m.x;
    marks[plane + 2u * o + 1u] = m.y;
    if (p.every != 0u) {
        for (var lx = 0u; lx < 32u; lx++) {
            let c = (m >> vec2<u32>(lx)) & vec2<u32>(1u);
            if (x + lx < p.w && (c.x != 0u || c.y == 0u)) {
                ages[gid.y * p.wp + x + lx] = f16(select(-1.0, p.min_age - 1.0 + f32(c.y), c.x != 0u));
            }
        }
    }
}
