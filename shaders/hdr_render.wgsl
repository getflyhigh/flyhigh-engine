fn ana(c: vec3<f32>) -> vec3<f32> {
    let l = dec(hp.wdom, c, hp.wwhite);
    // SDR content compares what the cubic read gives, past 0 and 1 too, as an rgba8 frame's render does: FH_Pin and the
    // pick turn on small differences
    if (hp.wdom == 0u) { return lin_srgb(to_709(l)); }
    return view(l);
}
fn lim(c: vec3<f32>) -> vec3<f32> { return max(c, vec3<f32>(0.0)); }
// the view's levels are not the samples': a fade relights what the pick compares, the samples stay as they are
fn relit(c: vec3<f32>, a: vec3<f32>) -> vec3<f32> { return c; }
// the residual is in sRGB levels, the render's own only when it works in sRGB (wdom 0)
fn add_res(c: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    if (hp.wdom == 0u) { return c + r; }
    return enc(hp.wdom, srgb_lin(lin_srgb(dec(hp.wdom, c, hp.wwhite)) + r), hp.wwhite);
}
// above SDR white, where an rgba8 frame clamps, a pixel is no brighter than the brightest sample it is made of: the
// cubic weights go past an edge, and a little further in PQ codes is several times the light
var<private> top: vec3<f32>;
fn seen(s: vec3<f32>) { top = max(top, s); }
fn no_brighter(c: vec3<f32>) -> vec3<f32> { return min(c, max(top, vec3<f32>(hp.wcode))); }
fn bound(c: vec3<f32>) -> vec3<f32> { return select(no_brighter(c), c, hp.wdom == 0u); }
// no clamp below: a float frame may hold colours outside BT.709 as negative values, a 10-bit one clamps as it is stored
// SDR content is bounded here, after everything is mixed, as an rgba8 frame clamps
fn pix(p: vec3<f32>) -> vec4<f32> {
    let c = select(p, no_brighter(p), hp.wdom == 0u);
    if (hp.rt == 0u) { return vec4<f32>(c, 1.0); }
    return vec4<f32>(enc(hp.enc, dec(hp.wdom, c, hp.wwhite), hp.white), 1.0);
}
