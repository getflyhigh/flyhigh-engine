// The two frames of a pair averaged on a 96 x 54 grid (16 bilinear samples per cell) for classify_move.wgsl, and the
// brightness the frame gained and lost between them. Nothing is done for a pair that barely changed.
struct Par { gw: u32, gh: u32, floor: u32, cut: u32, flash: u32, luma: u32, _a: u32, _b: u32 };
@group(0) @binding(0) var tex_a: texture_2d<f32>;
@group(0) @binding(1) var tex_b: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read_write> stats: array<atomic<u32>, 10>;
@group(0) @binding(4) var<storage, read_write> cells: array<u32>;
@group(0) @binding(5) var<uniform> pp: Par;

const W = 96u;
const H = 54u;

@compute @workgroup_size(8, 6, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (atomicLoad(&stats[0]) < pp.floor) { return; }
    var a = vec3<f32>(0.0);
    var b = vec3<f32>(0.0);
    for (var y = 0u; y < 4u; y++) {
        for (var x = 0u; x < 4u; x++) {
            let uv = (vec2<f32>(gid.xy) + (vec2<f32>(f32(x), f32(y)) + 0.5) * 0.25) / vec2<f32>(f32(W), f32(H));
            a += textureSampleLevel(tex_a, samp, uv, 0.0).rgb;
            b += textureSampleLevel(tex_b, samp, uv, 0.0).rgb;
        }
    }
    a /= 16.0;
    b /= 16.0;
    let i = gid.y * W + gid.x;
    cells[i] = pack4x8unorm(vec4<f32>(a, 0.0));
    cells[W * H + i] = pack4x8unorm(vec4<f32>(b, 0.0));
    let luma = dot(b - a, vec3<f32>(0.2126, 0.7152, 0.0722)) * 1020.0;
    if (luma > 0.0) { atomicAdd(&stats[5], u32(luma)); } else { atomicAdd(&stats[6], u32(-luma)); }
}
