enable f16;
// Static protection on the fast path: bit x % 32 of word (y, x / 32) is whether an age within a pixel of (x, y), each
// neighbour clamped to the frame, reaches min_age. render_tex.wgsl's test for a warped position inside the frame is
// then one read of a mask that stays in cache instead of up to nine reads of the frame-sized ages.
struct P { w: u32, h: u32, wp: u32, tw: u32, mw: u32, min_age: f32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read> age: array<f16>;     // [hp][wp]
@group(0) @binding(1) var<storage, read> tiles: array<f16>;   // age_tiles.wgsl: never below an age within a pixel
@group(0) @binding(2) var<storage, read_write> mask: array<u32>;   // [h][mw]
@group(0) @binding(3) var<uniform> p: P;

const MAX_WORDS: u32 = 256u;   // frames up to 8192 pixels wide
// column x of this row: whether one of the ages at (x, y - 1 .. y + 1) reaches min_age
var<workgroup> cols: array<atomic<u32>, MAX_WORDS>;

fn old(x: u32, y: i32) -> bool {
    let yy = u32(clamp(y, 0, i32(p.h) - 1));
    return f32(age[yy * p.wp + x]) >= p.min_age;
}

// a workgroup is one row; its threads read the columns side by side
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let y = wid.y;
    for (var k = li; k < p.mw; k += 64u) { atomicStore(&cols[k], 0u); }
    workgroupBarrier();
    for (var x = li; x < p.w; x += 64u) {
        // a tile below min_age has no such age within a pixel of any of its pixels
        if (f32(tiles[(y / 8u) * p.tw + x / 8u]) >= p.min_age
            && (old(x, i32(y) - 1) || old(x, i32(y)) || old(x, i32(y) + 1))) {
            atomicOr(&cols[x / 32u], 1u << (x % 32u));
        }
    }
    workgroupBarrier();
    for (var k = li; k < p.mw; k += 64u) {
        let a = atomicLoad(&cols[k]);
        // the column left of the word (column 0 itself at the frame's edge) and right of it (none past the frame:
        // the last pixel's clamped neighbour is that pixel)
        var left = a & 1u;
        if (k > 0u) { left = atomicLoad(&cols[k - 1u]) >> 31u; }
        var right = 0u;
        if (k + 1u < p.mw) { right = atomicLoad(&cols[k + 1u]) & 1u; }
        mask[y * p.mw + k] = a | ((a << 1u) | left) | ((a >> 1u) | (right << 31u));
    }
}
