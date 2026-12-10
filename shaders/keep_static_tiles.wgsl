enable f16;
// Static protection, screen-locked tiles (a HUD): per 8 x 8 tile, the pixels unchanged in this pair that stood while
// the picture moved for two pairs or more; TILE_MIN of them gain a step of lock, fewer lose LOCK_DROP
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, planes: u32 };
@group(0) @binding(0) var<storage, read_write> state: array<f16>;   // [planes][hp][wp], then a lock per 8 x 8 tile
@group(0) @binding(1) var<uniform> p: P;

const TILE_MIN: u32 = 12u;
const LOCK_MAX: f32 = 7.0;
const LOCK_DROP: f32 = 2.0;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tw = (p.wp + 7u) / 8u;
    let th = (p.hp + 7u) / 8u;
    if (gid.x >= tw * th) { return; }
    let x0 = (gid.x % tw) * 8u;
    let y0 = (gid.x / tw) * 8u;
    let plane = p.hp * p.wp;
    var standing = 0u;
    for (var y = y0; y < min(y0 + 8u, p.hp); y++) {
        for (var x = x0; x < min(x0 + 8u, p.wp); x++) {
            let o = y * p.wp + x;
            // the exact path keeps unchanged and verified pairs in two planes, the fast path packs them in one
            var raw = f32(state[o]);
            var seen = f32(state[plane + o]);
            if (p.planes == 2u) {
                seen = floor(raw / 256.0);
                raw = raw - seen * 256.0;
            }
            standing += u32(raw >= 1.0 && seen >= 2.0);
        }
    }
    let at = p.planes * plane + gid.x;
    let l = f32(state[at]);
    state[at] = f16(select(max(l - LOCK_DROP, 0.0), min(l + 1.0, LOCK_MAX), standing >= TILE_MIN));
}
