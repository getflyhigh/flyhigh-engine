enable f16;
// Static protection, age pass on the fast path: keep_static_age.wgsl's counters as planes of bits, 32 positions of a row
// a word, bit x % 32 of word (y, x / 32); a thread counts a word
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, planes: u32, fw: u32, fh: u32, scale: u32, _a: u32 };
@group(0) @binding(0) var<storage, read> pix: array<u32>;   // keep_static_change_tex.wgsl's, [h][mw]
@group(0) @binding(1) var<storage, read> varied: array<u32>;   // the same, [2][hp][mw], of the pair's two frames in either order
// [planes + 2][hp][mw], then a lock per 8 x 8 tile. The planes are the bits, low first, of the unchanged pairs up to
// min_age, then of those with change around up to 2
@group(0) @binding(2) var<storage, read_write> state: array<u32>;
@group(0) @binding(3) var<uniform> p: P;
@group(0) @binding(4) var<storage, read> near: array<f16>;   // keep_static_near.wgsl

// a screen-locked tile (a HUD): TILE_MIN pixels unchanged in this pair that stood while the picture moved for two pairs
// or more gain a step of lock, fewer lose LOCK_DROP; keep_static_raise.wgsl reads the locks
const TILE_MIN: u32 = 12u;
const LOCK_MAX: u32 = 7u;
const LOCK_DROP: u32 = 2u;
// per tile of the workgroup, of a row of 32
var<workgroup> standing: array<atomic<u32>, 32>;

// word k of row y of `pix`, the plane's edge pixels repeated beyond it
fn word(y: i32, k: i32) -> u32 {
    let n = i32((p.w + 31u) / 32u);
    let row = u32(clamp(y, 0, i32(p.h) - 1)) * u32(n);
    if (k < 0) { return 0u - (pix[row] & 1u); }
    let v = pix[row + u32(min(k, n - 1))];
    if (k < n - 1) { return v; }
    let last = repeated(v);
    return select(last, 0u - (last >> 31u), k > n - 1);
}
// a row's last word with the plane's last position repeated in the bits past it
fn repeated(v: u32) -> u32 {
    let end = (p.w - 1u) % 32u;
    return v | ((0u - ((v >> end) & 1u)) << end);
}
// which positions of word k see a change in row y, straight or `s` columns to either side
fn row_changed(y: i32, k: i32, s: u32) -> u32 {
    let m = word(y, k); let l = word(y, k - 1); let h = word(y, k + 1);
    if (s == 32u) { return m | l | h; }
    return m | (m >> s) | (h << (32u - s)) | (m << s) | (l >> (32u - s));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li < 32u) { atomicStore(&standing[li], 0u); }
    workgroupBarrier();
    let mw = (p.wp + 31u) / 32u;
    let plane = p.hp * mw;
    if (gid.x < mw && gid.y < p.hp) {
        // a position of the padding counts as the frame's last one of its row or column
        let y = min(gid.y, p.h - 1u); let k = i32(gid.x);
        let i = y * mw + gid.x;
        // the 3 x 3, and eight directions at 4, 8, 16 and 32 frame pixels
        var moved = 0u;
        for (var d = 0u; d < 5u; d++) {
            var s = 1u;
            if (d > 0u) { s = (2u << d) / p.scale; }
            moved |= row_changed(i32(y), k, s) | row_changed(i32(y) - i32(s), k, s) | row_changed(i32(y) + i32(s), k, s);
        }
        // a tile with no change within reach has none around its pixels
        let tw = (p.w + 7u) / 8u;
        let tile = min(wid.y * 8u, p.h - 1u) / 8u * tw;
        var reached = 0u;
        for (var b = 0u; b < 4u; b++) {
            if (gid.x * 4u + b < tw && f32(near[tile + gid.x * 4u + b]) > 0.0) { reached |= 0xffu << (8u * b); }
        }
        moved &= reached;
        var live = ~pix[i] & (varied[i] | varied[plane + i]);
        if (gid.x == mw - 1u) { live = repeated(live); moved = repeated(moved); }

        let at = gid.y * mw + gid.x;
        let most = u32(p.min_age);
        var full = 0xffffffffu;
        for (var b = 0u; b < p.planes; b++) { full &= state[b * plane + at] ^ (((most >> b) & 1u) - 1u); }
        var carry = ~full;
        for (var b = 0u; b < p.planes; b++) {
            let v = state[b * plane + at];
            state[b * plane + at] = (v ^ carry) & live;
            carry &= v;
        }
        let one = state[p.planes * plane + at]; let two = state[(p.planes + 1u) * plane + at];
        let verified = (two | (one & moved)) & live;
        state[p.planes * plane + at] = (one ^ moved) & ~verified & live;
        state[(p.planes + 1u) * plane + at] = verified;
        for (var b = 0u; b < 4u; b++) {
            atomicAdd(&standing[lid.x * 4u + b], countOneBits((verified >> (8u * b)) & 0xffu));
        }
    }
    workgroupBarrier();
    let tw = (p.wp + 7u) / 8u;
    let tx = wid.x * 32u + li;
    if (li < 32u && tx < tw && wid.y * 8u < p.hp) {
        let t = (p.planes + 2u) * plane + wid.y * tw + tx;
        let l = state[t];
        state[t] = select(max(l, LOCK_DROP) - LOCK_DROP, min(l + 1u, LOCK_MAX), atomicLoad(&standing[li]) >= TILE_MIN);
    }
}
