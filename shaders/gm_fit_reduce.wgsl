enable f16;
// GMHS fit step 1: partial normal equations of a robust (Huber-like) affine fit a0 + a1 x + a2 y per E8 flow channel
struct Par { h: u32, w: u32, nwg: u32, use_w: u32, delta: f32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(0) var<storage, read> flow: array<f16>;
@group(0) @binding(1) var<storage, read> coef: array<f32>;        // [4][4]: a0, a1, a2, pad per channel
@group(0) @binding(2) var<storage, read_write> part: array<f32>;  // [nwg][4][9]
@group(0) @binding(3) var<uniform> pp: Par;

// one sum at a time: WebGPU zeroes workgroup memory first, and Firefox's D3D12 path does that one element at a time
// in code the driver takes about 0.3 ms per element to compile
var<workgroup> sh: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
    let n = pp.h * pp.w; let tid = lid.x; let stride = 256u * pp.nwg;
    let sx = 2.0 / f32(max(pp.w - 1u, 1u)); let sy = 2.0 / f32(max(pp.h - 1u, 1u));
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
        var s: array<f32, 9>;
        var i: u32 = wid.x * 256u + tid;
        loop {
            if (i >= n) { break; }
            let yy = i / pp.w; let xx = i - yy * pp.w;
            let x = -1.0 + sx * f32(xx); let y = -1.0 + sy * f32(yy);
            let f = f32(flow[c * n + i]);
            var w2: f32 = 1.0;
            if (pp.use_w != 0u) {
                let r = abs(f - (coef[c * 4u] + coef[c * 4u + 1u] * x + coef[c * 4u + 2u] * y));
                w2 = pp.delta / max(pp.delta, r);
            }
            s[0] = s[0] + w2; s[1] = s[1] + w2 * x; s[2] = s[2] + w2 * y;
            s[3] = s[3] + w2 * x * x; s[4] = s[4] + w2 * x * y; s[5] = s[5] + w2 * y * y;
            s[6] = s[6] + w2 * f; s[7] = s[7] + w2 * x * f; s[8] = s[8] + w2 * y * f;
            i = i + stride;
        }
        for (var k: u32 = 0u; k < 9u; k = k + 1u) {
            sh[tid] = s[k];
            workgroupBarrier();
            for (var off: u32 = 128u; off > 0u; off = off >> 1u) {
                if (tid < off) { sh[tid] = sh[tid] + sh[tid + off]; }
                workgroupBarrier();
            }
            if (tid == 0u) { part[(wid.x * 4u + c) * 9u + k] = sh[0]; }
            workgroupBarrier();
        }
    }
}
