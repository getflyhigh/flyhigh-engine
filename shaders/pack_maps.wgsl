enable f16;
// The quarter-cell maps of the fast render interleaved per cell: flow (4), visibility (3, 0), residual (3, 0). The
// render reads three vectors a corner instead of ten channels from three planes.
struct P { hq: u32, wq: u32, f0: u32, v0: u32 };
@group(0) @binding(0) var<storage, read> flow_tq: array<f16>;
@group(0) @binding(1) var<storage, read> vis_tq: array<f16>;
@group(0) @binding(2) var<storage, read> R_t: array<f16>;
@group(0) @binding(3) var<storage, read_write> maps: array<vec4<f16>>;
@group(0) @binding(4) var<uniform> p: P;

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let plane = p.hq * p.wq; let o = gid.x;
    if (o >= plane) { return; }
    let f = p.f0 * plane + o; let v = p.v0 * plane + o;
    maps[o * 3u] = vec4<f16>(flow_tq[f], flow_tq[f + plane], flow_tq[f + 2u * plane], flow_tq[f + 3u * plane]);
    maps[o * 3u + 1u] = vec4<f16>(vis_tq[v], vis_tq[v + plane], vis_tq[v + 2u * plane], f16(0.0));
    maps[o * 3u + 2u] = vec4<f16>(R_t[o], R_t[o + plane], R_t[o + 2u * plane], f16(0.0));
}
