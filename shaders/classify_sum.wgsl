// How many tiles of the pair were found nowhere in the other frame, and how many changed tiles moved unlike every
// neighbour: what moves, moves together, and the tiles of an unrelated picture match all over the place. Both again
// among the tiles that have a texture, with their number.
struct Par { gw: u32, gh: u32, floor: u32, cut: u32, flash: u32, luma: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var<storage, read_write> stats: array<atomic<u32>, 10>;
@group(0) @binding(1) var<storage, read> tiles: array<u32>;
@group(0) @binding(2) var<uniform> pp: Par;

const TILES_X = 12;
const TILES_Y = 9;

fn shift(t: u32) -> vec2<i32> {
    return vec2<i32>(i32(t & 63u), i32((t >> 6u) & 63u));
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let sum = atomicLoad(&stats[0]);
    if (sum < pp.cut && (sum < pp.flash || atomicLoad(&stats[2]) < pp.luma)) { return; }
    let plane = TILES_X * TILES_Y;
    let i = i32(gid.x);
    if (i >= 2 * plane) { return; }
    let layer = i / plane;
    let x = i % TILES_X;
    let y = (i % plane) / TILES_X;
    let t = tiles[i];
    let has_texture = (t >> 29u) & 1u;
    let lost = t >> 31u;
    if (lost != 0u) { atomicAdd(&stats[3], 1u); }
    if (has_texture != 0u) { atomicAdd(&stats[7], 1u); }
    if ((lost & has_texture) != 0u) { atomicAdd(&stats[8], 1u); }
    if ((t & 0x40000000u) == 0u) { return; }
    var alone = true;
    for (var n = 0; n < 4; n++) {
        let p = vec2<i32>(x, y) + vec2<i32>(i32(n == 0) - i32(n == 1), i32(n == 2) - i32(n == 3));
        if (p.x < 0 || p.y < 0 || p.x >= TILES_X || p.y >= TILES_Y) { continue; }
        let d = abs(shift(tiles[(layer * TILES_Y + p.y) * TILES_X + p.x]) - shift(t));
        if (d.x <= 2 && d.y <= 2) { alone = false; }
    }
    if (alone) {
        atomicAdd(&stats[4], 1u);
        if (has_texture != 0u) { atomicAdd(&stats[9], 1u); }
    }
}
