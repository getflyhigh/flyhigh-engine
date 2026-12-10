enable f16;
// Static protection, the HUD around a screen-locked tile (keep_static_age*.wgsl count them): a pixel unchanged this pair
// within REACH tiles of one is held at once, the digit a counter has just lit too, which has no history of its own
struct P { w: u32, h: u32, wp: u32, hp: u32, thr: f32, min_age: f32, use_mask: u32, planes: u32 };
@group(0) @binding(0) var<storage, read> state: array<f16>;   // [planes][hp][wp], then a lock per 8 x 8 tile
@group(0) @binding(1) var<storage, read_write> ages: array<f16>;
@group(0) @binding(2) var<uniform> p: P;
@group(0) @binding(3) var<storage, read_write> own: array<f16>;   // per tile, its largest age

const LOCK: f32 = 4.0;
const REACH: i32 = 3;

var<workgroup> near_lock: atomic<u32>;

// a workgroup is one 8 x 8 tile; its first (2 REACH + 1)^2 threads look at one tile around it each
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_index) li: u32) {
    if (li == 0u) { atomicStore(&near_lock, 0u); }
    workgroupBarrier();
    let side = u32(2 * REACH + 1);
    if (li < side * side) {
        let tw = i32((p.wp + 7u) / 8u);
        let th = i32((p.hp + 7u) / 8u);
        let t = vec2<i32>(wid.xy) + vec2<i32>(i32(li % side), i32(li / side)) - vec2<i32>(REACH);
        let base = p.planes * p.hp * p.wp;
        if (all(t >= vec2<i32>(0)) && t.x < tw && t.y < th && f32(state[base + u32(t.y * tw + t.x)]) >= LOCK) {
            atomicOr(&near_lock, 1u);
        }
    }
    workgroupBarrier();
    let near = atomicLoad(&near_lock) != 0u;
    if (li == 0u && near) {
        let tile = wid.y * ((p.wp + 7u) / 8u) + wid.x;
        own[tile] = max(own[tile], f16(p.min_age));
    }
    if (gid.x >= p.wp || gid.y >= p.hp || !near) { return; }
    let o = gid.y * p.wp + gid.x;
    // the fast path packs 256 x the verified pairs above the unchanged ones
    let both = f32(state[o]);
    if (both - floor(both / 256.0) * 256.0 >= 1.0) {
        ages[o] = max(ages[o], f16(p.min_age));
    }
}
