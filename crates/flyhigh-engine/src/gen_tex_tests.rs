use super::*;
use crate::api::Engine;
use crate::gpu::readback::Readback;
use std::path::Path;

const W: u32 = 256;
const H: u32 = 192;

fn engine() -> Engine {
    Engine::load_with(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models"), &crate::EngineOptions::from_env())
        .expect("FlyHigh model and native GPU")
}

fn anime(e: &Engine, w: u32, h: u32) -> GenTex {
    anime_near(e, w, h, false)
}

fn anime_near(e: &Engine, w: u32, h: u32, near: bool) -> GenTex {
    let mut opts = TexOptions::new(w, h);
    opts.mode = TexMode::Video;
    opts.cadence = true;
    opts.protection_mask = true;
    opts.near = near;
    GenTex::new(&e.gpu, &e.blob, &e.ops, opts, None).unwrap()
}

fn cel(draw: u32, pan: u32, cut: bool) -> Vec<u8> {
    let mut rgba = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let bx = x + pan;
            let wall = (bx / 17 + y / 23) % 3;
            let ink = if bx.is_multiple_of(17) || y.is_multiple_of(23) { 12 } else { 52 + wall as u8 * 23 };
            let cx = 75 + ((draw % 4) * 31) as i32;
            let dx = (x as i32 - cx).abs();
            let px = if cut {
                [242, 229, 215, 255]
            } else if dx < 27 && (58..136).contains(&y) {
                if dx > 23 || (58..62).contains(&y) || (132..136).contains(&y) {
                    [17, 12, 23, 255]
                } else if (80..99).contains(&y) && (10..17).contains(&dx) {
                    [250, 220, 160, 255]
                } else {
                    [196, 57, 78, 255]
                }
            } else {
                [ink, ink + 23, ink + 44, 255]
            };
            rgba.extend_from_slice(&px);
        }
    }
    rgba
}

fn write(gpu: &Gpu, gen: &GenTex, slot: usize, rgba: &[u8]) {
    let t = &gen.ins[slot].0;
    let (w, h) = (t.width(), t.height());
    gpu.queue.write_texture(
        t.as_image_copy(),
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
}

fn fingerprint(gpu: &Gpu, t: &wgpu::Texture) -> u64 {
    pixels(gpu, t).iter().fold(0xcbf29ce484222325_u64, |h, x| (h ^ u64::from(*x)).wrapping_mul(0x100000001b3))
}

fn pixels(gpu: &Gpu, t: &wgpu::Texture) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let stage = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(w * h * 4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit(Some(enc.finish()));
    Readback::new(stage, Box::new(|d: &[u8]| d.to_vec()), None).block(gpu).unwrap()
}

/// A textured picture panned `pan` px to the left: fine detail over a slow gradient.
fn pan_picture(w: u32, h: u32, pan: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let u = (x + pan) as f32;
            let fine = ((u * 0.9).sin() * (y as f32 * 0.7).cos() * 40.0) as i32;
            let base = 128.0 + 60.0 * (u * 0.05).sin() + 30.0 * (y as f32 * 0.04).cos();
            let g = (base as i32 + fine).clamp(0, 255) as u8;
            v.extend_from_slice(&[g, g.saturating_add(20), 255 - g, 255]);
        }
    }
    v
}

/// The worst PSNR between the in-betweens of two generators fed the same pan, and the last pair of frames.
fn worst_agreement(gpu: &Gpu, a: &mut GenTex, b: &mut GenTex, w: u32, h: u32) -> (f64, Vec<u8>, Vec<u8>) {
    let mut worst = f64::INFINITY;
    let mut last = (Vec::new(), Vec::new());
    for i in 0..8u32 {
        let (slot, rgba) = ((i % 3) as usize, pan_picture(w, h, i * 7));
        write(gpu, a, slot, &rgba);
        write(gpu, b, slot, &rgba);
        a.push_slot(gpu, slot).unwrap();
        b.push_slot(gpu, slot).unwrap();
        if i < 2 {
            continue;
        }
        assert!(a.generate(gpu, 0.5, 0).unwrap() && b.generate(gpu, 0.5, 0).unwrap());
        let (pa, pb) = (pixels(gpu, &a.outs[0].0), pixels(gpu, &b.outs[0].0));
        let mse = pa.iter().zip(&pb).map(|(p, q)| f64::from(p.abs_diff(*q)).powi(2)).sum::<f64>() / pa.len() as f64;
        worst = worst.min(10.0 * (255.0f64.powi(2) / mse.max(1e-9)).log10());
        last = (pa, pb);
    }
    (worst, last.0, last.1)
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_pixels_and_decisions() {
    let e = engine();
    let gpu = &e.gpu;
    let mut gen = anime(&e, W, H);
    gen.write_mask(gpu, &(0..W * H).map(|i| u8::from(i % W < 21)).collect::<Vec<_>>()).unwrap();
    for _ in 0..4 {
        gen.add_input(gpu);
    }
    for _ in 0..2 {
        gen.add_output(gpu);
    }
    let mut report = String::new();
    for (hold, pan) in [(2, false), (3, false), (2, true), (3, true)] {
        gen.reset_history();
        let mut retimed = 0;
        for i in 0..22 {
            let slot = i % 4;
            let cut = (13..15).contains(&i);
            if i == 15 {
                gen.reset_history();
            }
            let image = cel((i / hold) as u32, if pan { 3 * i as u32 } else { 0 }, cut);
            write(gpu, &gen, slot, &image);
            let pushed = gen.push_slot(gpu, slot).unwrap();
            gen.resolve_stats(gpu).unwrap();
            assert_eq!(pushed.ready, i >= 2 && !(15..17).contains(&i));
            if i == 13 {
                assert!(gen.stats()[2].cut);
            }
            if !pushed.ready {
                continue;
            }
            for t in [0.0, 0.25, 0.5, 0.75] {
                let decision = gen.retime(t);
                if cut {
                    assert!(decision.is_none(), "never retime through a detected cut");
                }
                retimed += usize::from(decision.is_some());
                let written = gen.generate(gpu, t, 0).unwrap();
                assert_eq!(written, t > 0.0 || decision.is_some());
                let pixels = written.then(|| fingerprint(gpu, &gen.outs[0].0));
                report.push_str(&format!("{hold} {pan} {i} {t} {decision:?} {pixels:016x?}\n"));
            }
            if i == 7 {
                let sc = gen.scratch.as_ref().unwrap();
                let bg = &gen.sess[gen.order[1]];
                for (full, which, out) in [(true, 1, 0), (false, 0, 1), (false, 2, 0)] {
                    let elem = &gen.sess[gen.order[which]];
                    gmhs::composite_frame(gpu, sc, (bg, 0.25), (elem, 0.75), (elem, full), out, &gen.outs[out].1)
                        .unwrap();
                    report.push_str(&format!(
                        "composite {hold} {pan} {full} {which} {:016x}\n",
                        fingerprint(gpu, &gen.outs[out].0)
                    ));
                }
            }
        }
        if !pan {
            assert!(retimed > 0, "held drawings must exercise retiming");
        }
    }
    if let Some(path) = std::env::var_os("FH_CADENCE_CAPTURE") {
        std::fs::write(path, &report).unwrap();
    }
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_1080p_memory() {
    let e = engine();
    let core = crate::Engine::from_shared(e.gpu.clone());
    let before = core.report().memory;
    let mut tensors = Vec::new();
    for near in [false, true] {
        let mut gen = anime_near(&e, 1920, 1080, near);
        assert_render_shared(&gen);
        for _ in 0..4 {
            gen.add_input(&e.gpu);
        }
        for _ in 0..2 {
            gen.add_output(&e.gpu);
        }
        let active = core.report().memory;
        let scratch = gen.scratch.as_ref().unwrap();
        assert_eq!(
            active.cadence_scratch.live_bytes,
            [&scratch.bg_copy, &scratch.mask_a, &scratch.mask_b, &scratch.trust_a, &scratch.trust_b, &scratch.part]
                .iter()
                .map(|b| b.size())
                .sum::<u64>(),
            "no full-size composite intermediate"
        );
        eprintln!("1080p cadence memory (nearest source {near}): {}", serde_json::to_string(&active).unwrap());
        tensors.push(active.tensors.live_bytes);
        drop(gen);
        assert_eq!(core.report().memory.live_bytes, before.live_bytes);
    }
    assert!(tensors[1] <= tensors[0] + tensors[0] / 20, "nearest source keeps the shared workspace: {tensors:?}");
}

#[test]
#[ignore = "requires a GPU"]
fn nearest_source_in_video_mode_never_crossfades_where_motion_is_lost() {
    let e = engine();
    let gpu = &e.gpu;
    let (a, b) = (cel(0, 0, false), cel(0, 0, true));
    let mae = |x: &[u8], y: &[u8]| {
        x.iter().zip(y).map(|(p, q)| u64::from(p.abs_diff(*q))).sum::<u64>() as f64 / x.len() as f64
    };
    let off_both = |near: bool, t: f32| {
        let mut opts = TexOptions::new(W, H);
        opts.mode = TexMode::Video;
        opts.cadence = true;
        opts.near = near;
        let mut gen = GenTex::new(gpu, &e.blob, &e.ops, opts, None).unwrap();
        for _ in 0..3 {
            gen.add_input(gpu);
        }
        gen.add_output(gpu);
        for (slot, image) in [&a, &b, &b].into_iter().enumerate() {
            write(gpu, &gen, slot, image);
            gen.push_slot(gpu, slot).unwrap();
        }
        assert!(gen.generate(gpu, t, 0).unwrap());
        let out = pixels(gpu, &gen.outs[0].0);
        mae(&out, &a).min(mae(&out, &b))
    };
    // cadence re-timing moves the phase across the held frames, so which real picture is nearer is the engine's call
    for t in [0.25, 0.75] {
        let (blend, near) = (off_both(false, t), off_both(true, t));
        assert!(
            near < blend / 3.0,
            "t {t}: difference from whichever real picture is closest: blend {blend:.2}, nearest source {near:.2}"
        );
    }
}

fn assert_render_shared(gen: &GenTex) {
    assert!(gen.sess.iter().all(|s| std::rc::Rc::ptr_eq(&s.render.buf, &gen.sess[0].render.buf)));
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_shares_render_at_native_resolution() {
    assert_render_shared(&anime(&engine(), W, H));
}

#[test]
#[ignore = "requires a GPU"]
fn video_plans_share_immutable_convolution_weights() {
    let e = engine();
    let generator = anime(&e, W, H);
    let first_conv_weights: Vec<_> = generator
        .sess
        .iter()
        .map(|s| {
            let conv = s
                .plan_pair
                .iter()
                .find(|s| {
                    matches!(s, Step::Compute { pipe, .. }
            if ["conv", "implicit", "fused", "tconv", "fdirect"].iter().any(|prefix| pipe.starts_with(prefix)))
                })
                .unwrap();
            conv.allocations().nth(1).unwrap().clone()
        })
        .collect();
    assert!(first_conv_weights.iter().all(|w| std::rc::Rc::ptr_eq(w, &first_conv_weights[0])));
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_shares_transient_inference_buffers_but_keeps_pair_data() {
    let e = engine();
    let gen = anime(&e, W, H);
    let other = anime(&e, W, H);
    let (a, b) = (&gen.sess[0], &gen.sess[1]);
    let temps = |s: &SessionExt| {
        s.plan_mid
            .iter()
            .flat_map(Step::allocations)
            .filter(|c| c.is_tensor() && !std::rc::Rc::ptr_eq(c, &s.render.buf.charge))
            .map(std::rc::Rc::as_ptr)
            .collect::<std::collections::HashSet<_>>()
    };
    if std::env::var_os("FH_NO_ARENA").is_none() {
        // how many depends on the kernels the autotune picks (Winograd scratch counts): some, not a number
        assert!(temps(a).intersection(&temps(b)).count() > 0, "mid kernels reuse one workspace");
    }
    assert!(temps(a).is_disjoint(&temps(&other.sess[0])), "independent streams never alias workspace");
    for field in ["gm_maps", "static:age"] {
        if let (Some(x), Some(y)) = (a.env.get(field), b.env.get(field)) {
            assert!(!std::rc::Rc::ptr_eq(&x.buf.charge, &y.buf.charge), "{field} is the pair's own");
        }
    }
    for field in ["static:state", "mask"] {
        assert!(std::rc::Rc::ptr_eq(&a.env[field].buf, &b.env[field].buf), "one {field} sees every pair in order");
    }
    assert!(!std::rc::Rc::ptr_eq(&a.a.buf.charge, &b.a.buf.charge));
    assert!(!std::rc::Rc::ptr_eq(&a.b.buf.charge, &b.b.buf.charge));
}

#[test]
#[ignore = "requires a GPU"]
fn cadence_readbacks_follow_their_pair_and_reset_generation() {
    let e = engine();
    let gpu = &e.gpu;
    let mut generator = anime(&e, W, H);
    for _ in 0..4 {
        generator.add_input(gpu);
    }
    let cel_a = cel(0, 0, false);
    let cut = cel(0, 0, true);
    let push = |g: &mut GenTex, slot, data| {
        write(gpu, g, slot, data);
        g.push_slot(gpu, slot).unwrap();
    };
    let poll = || gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();

    push(&mut generator, 0, &cel_a);
    push(&mut generator, 1, &cut);
    let older_cut = generator.take_stats().unwrap();
    push(&mut generator, 2, &cut);
    generator.resolve_stats(gpu).unwrap();
    poll();
    generator.set_stats(pollster::block_on(older_cut.finish()).unwrap());
    assert!(generator.stats()[1].cut && !generator.stats()[2].cut, "a late cut belongs to its older interval");

    for reset in [true, false] {
        generator.reset_history();
        push(&mut generator, 0, &cel_a);
        push(&mut generator, 1, &cut);
        let discarded_cut = generator.take_stats().unwrap();
        if reset {
            generator.reset_history();
            push(&mut generator, 0, &cut);
            push(&mut generator, 1, &cut);
        } else {
            for i in 0..=HIST {
                push(&mut generator, (i + 2) % 4, &cut);
                generator.resolve_stats(gpu).unwrap();
            }
        }
        generator.resolve_stats(gpu).unwrap();
        poll();
        generator.set_stats(pollster::block_on(discarded_cut.finish()).unwrap());
        assert!(generator.stats().iter().all(|s| !s.cut), "seek and evicted intervals must discard stale cuts");
    }
}

// fast path: counters packed in one plane from the textures; exact path: a plane per counter from the tensors
/// A pan with uneven steps and holds under a still overlay, a flat patch and a flickering corner.
fn overlay_pan(i: u32) -> Vec<u8> {
    let pan =
        [0, 3, 6, 9, 9, 9, 9, 12, 15, 15, 18, 21, 24, 24, 24, 27, 30, 33, 36, 39, 42, 42, 45, 48][i as usize % 24];
    let mut v = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let u = (x + pan) as f32 * 0.19;
            let px = if (30..110).contains(&x) && (20..70).contains(&y) {
                let on = (x / 3 + y / 2) % 2 == 0;
                [if on { 235 } else { 20 }, if on { 235 } else { 20 }, 60]
            } else if (140..230).contains(&x) && (100..170).contains(&y) {
                [30, 30, 34]
            } else if (200..216).contains(&x) && (10..26).contains(&y) {
                let n = (x * 31 + y * 17 + i * 7919) % 5;
                [(n * 50) as u8, 90, 200]
            } else {
                [
                    (128.0 + 100.0 * u.sin()) as u8,
                    (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.21).cos()) as u8,
                    (y % 251) as u8,
                ]
            };
            v.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    }
    v
}

#[test]
#[ignore = "requires a GPU"]
fn fast_and_exact_paths_count_the_same_ages() {
    let e = engine();
    let gpu = &e.gpu;
    for frames in [1, 2, 3, 8] {
        let build = |fast: bool| {
            // FH_Anchor raises the fast path's ages alone
            let mut o = TexOptions { anchor: false, ..TexOptions::new(W, H) };
            o.keep_static = true;
            o.static_frames = frames;
            o.fast_render = fast;
            o.linear_t = fast;
            o.repair = 2;
            o.iw = 128;
            o.ih = 96;
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..3 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut fast, mut exact) = (build(true), build(false));
        // the fast path writes the ages out for the pan repair: up to the protecting one, and -1 below its ramp
        let same_ages = |fast: &GenTex, exact: &GenTex, what: &str| {
            let a = gpu.readback(&fast.sess[0].env["fast:age"].buf, (W * H) as usize);
            let b = gpu.readback(&exact.sess[0].env["static:age"].buf, (W * H) as usize);
            let min = frames as f32;
            let out = |v: f32| if v >= min - 1.0 { v.min(min) } else { -1.0 };
            let differ = a.iter().zip(&b).filter(|(x, y)| **x != out(**y)).count();
            assert_eq!(differ, 0, "{what}, protecting age {frames}: {differ} ages differ");
            b
        };
        let mut protected = 0;
        for i in 0..24u32 {
            // a reset, and the next frame in the slot of the last one before it
            let slot = if i < 13 { i % 3 } else { (i + 2) % 3 } as usize;
            if i == 13 {
                fast.reset_history();
                exact.reset_history();
            }
            let rgba = overlay_pan(i);
            write(gpu, &fast, slot, &rgba);
            write(gpu, &exact, slot, &rgba);
            if i % 4 == 3 {
                fast.push_slot_idle(gpu, slot).unwrap();
                exact.push_slot_idle(gpu, slot).unwrap();
            } else {
                fast.push_slot(gpu, slot).unwrap();
                exact.push_slot(gpu, slot).unwrap();
            }
            // an idle pair and the first frame count, and write no ages
            if i % 4 != 3 && i != 0 && i != 13 {
                let ages = same_ages(&fast, &exact, &format!("pair {i}"));
                protected = ages.iter().filter(|v| **v >= frames as f32).count();
            }
        }
        assert!(protected > 500, "the overlay ends up protected ({protected} pixels, protecting age {frames})");
        if frames != 3 {
            continue;
        }
        // long enough for a counter to reach its ceiling of 255 and stay there
        for i in 24..300u32 {
            let (slot, rgba) = ((i % 3) as usize, overlay_pan(i));
            write(gpu, &fast, slot, &rgba);
            write(gpu, &exact, slot, &rgba);
            if i % 23 == 0 || i > 290 {
                fast.push_slot(gpu, slot).unwrap();
                exact.push_slot(gpu, slot).unwrap();
                let ages = same_ages(&fast, &exact, &format!("pair {i}"));
                assert!(i < 290 || ages.contains(&255.0), "a counter at its ceiling");
            } else {
                fast.push_slot_idle(gpu, slot).unwrap();
                exact.push_slot_idle(gpu, slot).unwrap();
            }
        }
    }
}

/// A steady 3 px pan around a still panel of vertical lines 3 px apart: at the middle the pan's two samples of a
/// panel pixel agree with each other, a line and a half off the pixel itself.
fn lined_panel_pan(i: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((W * H * 4) as usize);
    for y in 0..H {
        for x in 0..W {
            let u = (x + 3 * i) as f32 * 0.19;
            let px = if (96..160).contains(&x) && (96..160).contains(&y) {
                let line = if x % 3 == 0 { 235 } else { 20 };
                [line, line, 60]
            } else {
                [
                    (128.0 + 100.0 * u.sin()) as u8,
                    (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.21).cos()) as u8,
                    (y % 251) as u8,
                ]
            };
            v.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
    }
    v
}

#[test]
#[ignore = "requires a GPU"]
fn the_pan_repair_keeps_what_2x2_cells_protect() {
    let e = engine();
    let gpu = &e.gpu;
    let mut o = TexOptions { anchor: false, ..TexOptions::new(W, H) };
    o.keep_static = true;
    o.static_frames = 3;
    o.static_half = true;
    o.fast_render = true;
    o.linear_t = true;
    o.repair = 2;
    (o.iw, o.ih) = (128, 96);
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    let mut last = Vec::new();
    for i in 0..12u32 {
        last = lined_panel_pan(i);
        write(gpu, &g, (i % 3) as usize, &last);
        g.push_slot(gpu, (i % 3) as usize).unwrap();
    }
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    let out = pixels(gpu, &g.outs[0].0);
    let mut repainted = 0;
    for y in 104..152 {
        for x in 104..152 {
            let p = ((y * W + x) * 4) as usize;
            repainted += usize::from((0..3).any(|c| out[p + c].abs_diff(last[p + c]) > 8));
        }
    }
    assert_eq!(repainted, 0, "{repainted} pixels of the still panel took the pan's picture");
}

#[test]
#[ignore = "requires a GPU"]
fn fast_render_matches_the_exact_render_on_a_pan() {
    let e = engine();
    let gpu = &e.gpu;
    let build = |fast: bool| {
        // the same blend in both: FH_V1 and FH_Pin are the fast render's
        let mut o = TexOptions { blend: crate::Blend::Soft, pin: false, anchor: false, ..TexOptions::new(W, H) };
        o.fast_render = fast;
        o.linear_t = fast;
        o.iw = 128;
        o.ih = 96;
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut fast, mut exact) = (build(true), build(false));
    let (worst, _, _) = worst_agreement(gpu, &mut fast, &mut exact, W, H);
    assert!(worst > 45.0, "the fast render departs from the exact render on a pan: {worst:.1} dB");
}

/// A list scrolled `offset` px: rows of `row` px that look alike, a rule above and the same mark at the head, and
/// carry lines of text of their own.
fn list_picture(w: u32, h: u32, row: u32, offset: u32) -> Vec<u8> {
    let u = row / 12;
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        let (r, ry) = ((y + offset) / row, (y + offset) % row);
        let hash = |a: u32, b: u32| (r.wrapping_mul(2654435761) ^ a.wrapping_mul(40503) ^ b.wrapping_mul(977)) >> 7;
        for x in 0..w {
            let ink = if ry < u / 2 {
                true
            } else if x < 4 * u {
                (u..3 * u).contains(&x) && (3 * u..9 * u).contains(&ry)
            } else {
                let (gx, gy) = ((x - 4 * u) / (2 * u), ry / (3 * u));
                (1..4).contains(&gy) && gx < 8 + hash(0, gy) % 40 && hash(gx, gy) % 3 != 0
            };
            let g = if ink { 30 } else { 230 };
            v.extend_from_slice(&[g, g, g, 255]);
        }
    }
    v
}

/// How far the in-between of a list is off the truth with FH_Crosswind: rows of 48 lines of a 1080-line frame
/// scrolled 80 lines a frame, which alias on the network's reduced picture (off by some 16 without them).
fn list_middle_off(e: &Engine, w: u32, h: u32) -> f64 {
    let gpu = &e.gpu;
    let (row, step) = (48 * h / 1080, 80 * h / 1080);
    // a small network keeps the test short on a software device
    let o = TexOptions {
        fast_render: true,
        linear_t: true,
        iw: 256,
        ih: 128,
        crosswind: true,
        vernier: false,
        ..TexOptions::new(w, h)
    };
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    for slot in 0..3 {
        write(gpu, &g, slot, &list_picture(w, h, row, step * slot as u32));
        g.push_slot(gpu, slot).unwrap();
    }
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    let (out, truth) = (pixels(gpu, &g.outs[0].0), list_picture(w, h, row, 3 * step / 2));
    out.iter().zip(&truth).map(|(a, b)| f64::from(a.abs_diff(*b))).sum::<f64>() / out.len() as f64
}

#[test]
#[ignore = "requires a GPU"]
fn fh_crosswind_repairs_a_scrolled_list() {
    let off = list_middle_off(&engine(), 1920, 1080);
    assert!(off < 1.0, "the middle of the list is off by {off:.2}");
}

#[test]
#[ignore = "requires a GPU"]
fn fh_crosswind_repairs_a_scrolled_list_at_4k() {
    // at scale 1 the scroll would lie past the search's reach
    let off = list_middle_off(&engine(), 3840, 2160);
    assert!(off < 1.0, "the middle of the list is off by {off:.2}");
}

/// `list_picture` under a header of `head` lines that stays in place.
fn headed_list_picture(w: u32, h: u32, row: u32, offset: u32, head: u32) -> Vec<u8> {
    let mut v = list_picture(w, h, row, offset);
    for y in 0..head {
        for x in 0..w {
            let g = if (x / 40 + y / 20) % 2 == 0 { 70 } else { 110 };
            v[((y * w + x) * 4) as usize..][..3].fill(g);
        }
    }
    v
}

/// A list scrolled 80 lines a frame under a header: how far the in-between at `t` is off the truth in the band under
/// the header that only the first frame shows, in the band at the bottom that only the second shows, and elsewhere.
fn headed_list_off(e: &Engine, t: f32) -> [f64; 3] {
    let gpu = &e.gpu;
    let (w, h, row, step, head) = (1920u32, 1080u32, 48u32, 80u32, 160u32);
    let o = TexOptions {
        fast_render: true,
        linear_t: true,
        iw: 256,
        ih: 128,
        crosswind: true,
        vernier: false,
        ..TexOptions::new(w, h)
    };
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    for slot in 0..3 {
        write(gpu, &g, slot, &headed_list_picture(w, h, row, step * slot as u32, head));
        g.push_slot(gpu, slot).unwrap();
    }
    assert!(g.generate(gpu, t, 0).unwrap());
    let moved = (step as f32 * (1.0 + t)).round() as u32;
    let (out, truth) = (pixels(gpu, &g.outs[0].0), headed_list_picture(w, h, row, moved, head));
    let (first_only, second_only) = (head + step - (step as f32 * t) as u32, h - (step as f32 * t) as u32);
    let off = |rows: std::ops::Range<u32>| {
        let (a, b) = ((rows.start * w * 4) as usize, (rows.end * w * 4) as usize);
        out[a..b].iter().zip(&truth[a..b]).map(|(x, y)| f64::from(x.abs_diff(*y))).sum::<f64>() / (b - a).max(1) as f64
    };
    [off(head..first_only), off(second_only..h), off(first_only..second_only)]
}

#[test]
#[ignore = "requires a GPU"]
fn rows_that_one_frame_shows_keep_that_frame_off_the_middle() {
    let e = engine();
    for t in [0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75] {
        let [first, second, rest] = headed_list_off(&e, t);
        eprintln!("t {t:.2}: off by {first:.2} under the header, {second:.2} at the bottom, {rest:.2} elsewhere");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_removed_slot_leaves_fh_crosswind_its_planes() {
    let e = engine();
    let gpu = &e.gpu;
    let build = || {
        let o =
            TexOptions { fast_render: true, linear_t: true, crosswind: true, vernier: true, ..TexOptions::new(W, H) };
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut kept, mut removed) = (build(), build());
    for slot in 0..3 {
        let rgba = pan_picture(W, H, 7 * slot as u32);
        for g in [&mut kept, &mut removed] {
            write(gpu, g, slot, &rgba);
            g.push_slot(gpu, slot).unwrap();
        }
        if slot == 1 {
            // frame B of this pair is carried over as the next pair's frame A, and a removed slot drops all planes
            let out = removed.add_output(gpu);
            removed.remove_output(gpu, out).unwrap();
        }
    }
    assert!(kept.generate(gpu, 0.5, 0).unwrap() && removed.generate(gpu, 0.5, 0).unwrap());
    assert!(pixels(gpu, &kept.outs[0].0) == pixels(gpu, &removed.outs[0].0), "the in-betweens differ");
}

#[test]
#[ignore = "requires a GPU"]
fn a_network_at_the_frames_own_size_carries_frames_over() {
    let models = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
    // 340 lines are padded to 352
    let cases = [("", 640, 340), ("flyhighfg2", 640, 340), ("flyhighfg2s", 640, 340)];
    for (model, w, h) in cases {
        let e = Engine::load(&models.join(model)).unwrap();
        let gpu = &e.gpu;
        let build = || {
            // FH_Contrail starts anew with a pair that is not carried
            let mut o = TexOptions { contrail: crate::Contrail::Off, ..TexOptions::new(w, h) };
            (o.iw, o.ih, o.fast_render, o.linear_t, o.static_frames) = (w, h, true, true, 1);
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..3 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut carried, mut fresh) = (build(), build());
        assert!(carried.sess[0].carries(), "{model} {w}x{h}");
        for i in 0..7 {
            let rgba = pan_picture(w, h, 7 * (i * i) as u32);
            for g in [&mut carried, &mut fresh] {
                write(gpu, g, i % 3, &rgba);
                if i == 4 {
                    g.push_slot_idle(gpu, i % 3).unwrap();
                } else {
                    g.push_slot(gpu, i % 3).unwrap();
                }
            }
            fresh.encoded = None;
            if i > 0 && i != 4 {
                assert!(carried.generate(gpu, 0.5, 0).unwrap() && fresh.generate(gpu, 0.5, 0).unwrap());
                let same = pixels(gpu, &carried.outs[0].0) == pixels(gpu, &fresh.outs[0].0);
                assert!(same, "{model} {w}x{h} pair {i}: the frames differ");
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_timed_pair_is_a_source_frame_without_its_in_betweens() {
    let e = engine();
    let gpu = &e.gpu;
    for linear_t in [false, true] {
        let o = TexOptions { fast_render: true, linear_t, ..TexOptions::new(W, H) };
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for slot in 0..2 {
            g.add_input(gpu);
            write(gpu, &g, slot, &pan_picture(W, H, 7 * slot as u32));
            g.push_slot(gpu, slot).unwrap();
        }
        g.add_output(gpu);
        let pipes = |steps: Option<Vec<Step>>| -> Vec<&'static str> {
            let steps = steps.expect("two frames pushed");
            steps.iter().map(|s| if let Step::Compute { pipe, .. } = s { *pipe } else { "copy" }).collect()
        };
        // with linear_t the t-dependent network at the middle runs once a pair, before the first in-between
        let (pair, frame) = (pipes(g.last_pair_steps(gpu)), pipes(g.last_source_frame_steps(gpu, 0, 0)));
        assert_eq!(pair, frame, "linear_t {linear_t}");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_timed_pair_and_source_frame_count_fh_crosswind_and_fh_vernier() {
    let e = engine();
    let gpu = &e.gpu;
    let o = TexOptions { fast_render: true, linear_t: true, crosswind: true, vernier: true, ..TexOptions::new(W, H) };
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for slot in 0..2 {
        g.add_input(gpu);
        write(gpu, &g, slot, &pan_picture(W, H, 7 * slot as u32));
        g.push_slot(gpu, slot).unwrap();
    }
    g.add_output(gpu);
    let pipes = |steps: Vec<Step>| -> Vec<&'static str> {
        steps.iter().filter_map(|s| if let Step::Compute { pipe, .. } = s { Some(*pipe) } else { None }).collect()
    };
    for (what, steps) in [("pair", g.last_pair_steps(gpu)), ("source frame", g.last_source_frame_steps(gpu, 0, 1))] {
        let p = pipes(steps.expect("two frames pushed"));
        for pass in ["plane_luma", "crosswind_score", "crosswind_grow", "vernier_solve", "maps_apply"] {
            assert!(p.contains(&pass), "the {what} runs {pass}");
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn video_without_cadence_keeps_two_pairs_and_takes_the_fast_render() {
    let e = engine();
    let gpu = &e.gpu;
    let build = |fast: bool| {
        let mut o = TexOptions { anchor: false, ..TexOptions::new(W, H) };
        o.mode = TexMode::Video;
        o.cadence = false;
        o.fast_render = fast;
        o.linear_t = fast;
        (o.iw, o.ih) = (128, 96);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut fast, mut exact) = (build(true), build(false));
    assert_eq!((fast.sess.len(), exact.sess.len()), (2, 2), "the pair before the current one is cadence's alone");
    assert!(fast.sess[0].is_fast() && !exact.sess[0].is_fast());
    let state = |g: &GenTex, i: usize| g.sess[i].env["static:state"].buf.clone();
    assert!(Rc::ptr_eq(&state(&fast, 0), &state(&fast, 1)), "one set of static counters for both pairs");
    let (worst, _, _) = worst_agreement(gpu, &mut fast, &mut exact, W, H);
    assert!(worst > 45.0, "the fast render departs from the exact render in video mode: {worst:.1} dB");
}

#[test]
#[ignore = "requires a GPU"]
fn fast_render_with_precise_motion_matches_the_exact_render() {
    // above 960 px for the cascade, the internal size below the frame for the fast render
    let (w, h) = (1408, 320);
    let e = engine();
    let gpu = &e.gpu;
    let build = |fast: bool, precise: bool| {
        let mut o = TexOptions { blend: crate::Blend::Soft, pin: false, anchor: false, ..TexOptions::new(w, h) };
        o.fast_render = fast;
        o.linear_t = fast;
        o.precise = precise;
        (o.iw, o.ih) = (704, 160);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g
    };
    let (mut fast, mut exact) = (build(true, true), build(false, true));
    let (worst, precise_frame, _) = worst_agreement(gpu, &mut fast, &mut exact, w, h);
    assert!(worst > 45.0, "the fast render departs from the exact render with precise motion: {worst:.1} dB");
    let (mut plain, mut plain_exact) = (build(true, false), build(false, false));
    let (_, plain_frame, _) = worst_agreement(gpu, &mut plain, &mut plain_exact, w, h);
    assert_ne!(precise_frame, plain_frame, "precise motion is in effect on the fast render");
}

#[test]
#[ignore = "requires a GPU"]
fn video_counts_static_ages_like_realtime() {
    let e = engine();
    let gpu = &e.gpu;
    for fast in [false, true] {
        let build = |mode: TexMode| {
            let mut o = TexOptions::new(W, H);
            o.mode = mode;
            o.cadence = false;
            o.keep_static = true;
            o.static_frames = 3;
            o.fast_render = fast;
            o.linear_t = fast;
            o.repair = 2;
            (o.iw, o.ih) = (128, 96);
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..4 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut rt, mut video) = (build(TexMode::Realtime), build(TexMode::Video));
        let key = if fast { "fast:age" } else { "static:age" };
        for i in 0..24u32 {
            let (slot, rgba) = ((i % 4) as usize, overlay_pan(i));
            write(gpu, &rt, slot, &rgba);
            write(gpu, &video, slot, &rgba);
            rt.push_slot(gpu, slot).unwrap();
            video.push_slot(gpu, slot).unwrap();
            if i == 0 {
                continue;
            }
            let a = gpu.readback_t(&rt.sess[0].env[key]);
            let b = gpu.readback_t(&video.sess[video.order[2]].env[key]);
            let differ = a.iter().zip(&b).filter(|(x, y)| x != y).count();
            assert_eq!(differ, 0, "pair {i} (fast render {fast}): {differ} ages differ from realtime's");
        }
    }
}

// a pair's frames are made after the next pair's stage has run, which must not leak into them
#[test]
#[ignore = "requires a GPU"]
fn video_holds_what_realtime_holds_with_the_motion_off_the_maps() {
    let models = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models"));
    let e = Engine::load(&models.join("flyhighfg2s")).unwrap();
    let gpu = &e.gpu;
    for (hold, half) in [(false, false), (true, false), (true, true)] {
        let build = |mode: TexMode| {
            let mut o =
                TexOptions { mode, anchor: true, anchor_hold: hold, static_half: half, ..TexOptions::new(W, H) };
            (o.iw, o.ih, o.fast_render, o.linear_t, o.static_frames) = (128, 96, true, true, 3);
            (o.blend, o.contrail, o.pin) = (crate::Blend::Soft, crate::Contrail::Off, false);
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..4 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut rt, mut video) = (build(TexMode::Realtime), build(TexMode::Video));
        assert!(rt.sess[0].net.anchor_maps && video.sess[0].net.anchor_maps);
        let mut last = Vec::new();
        for i in 0..24u32 {
            let (slot, rgba) = ((i % 4) as usize, overlay_pan(i));
            write(gpu, &rt, slot, &rgba);
            write(gpu, &video, slot, &rgba);
            rt.push_slot(gpu, slot).unwrap();
            video.push_slot(gpu, slot).unwrap();
            if i > 1 {
                assert!(video.generate(gpu, 0.5, 0).unwrap());
                let same = pixels(gpu, &video.outs[0].0) == last;
                assert!(same, "pair {} (hold {hold}, half {half}): the frames differ from realtime's", i - 1);
            }
            if i > 0 {
                assert!(rt.generate(gpu, 0.5, 0).unwrap());
                last = pixels(gpu, &rt.outs[0].0);
            }
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_fused_fine_input_gives_the_frames_of_the_steps_it_replaces() {
    let e = engine();
    let gpu = &e.gpu;
    if !crate::net::fuse::enabled() {
        return;
    }
    // precise motion (the shifted input of the direct convolution) and the plain pair stage
    for (w, h, precise) in [(1408u32, 320u32, true), (1408, 320, false), (W, H, false)] {
        let build = |fuse: bool| {
            crate::net::fuse::OFF.with(|off| off.set(!fuse));
            let mut o = TexOptions::new(w, h);
            o.fast_render = true;
            o.linear_t = true;
            o.precise = precise;
            if precise {
                (o.iw, o.ih) = (704, 160);
            }
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for _ in 0..3 {
                g.add_input(gpu);
            }
            g.add_output(gpu);
            g
        };
        let (mut fused, mut steps) = (build(true), build(false));
        crate::net::fuse::OFF.with(|off| off.set(false));
        let fine = |g: &GenTex| {
            g.sess[0]
                .plan_pair
                .iter()
                .filter(|s| matches!(s, Step::Compute { pipe, .. } if pipe.starts_with("fine_")))
                .count()
        };
        assert!(fine(&fused) > 0 && fine(&steps) == 0, "{w}x{h}: the fusion applies, and is off when asked");
        let (worst, a, b) = worst_agreement(gpu, &mut fused, &mut steps, w, h);
        // bit-exact where f16 rounds alike in both kernels; Turing rounds some values one step apart (64 dB)
        assert!(
            a == b || worst > 60.0,
            "{w}x{h} precise {precise}: the fused input changes the frames ({worst:.1} dB)"
        );
    }
}

#[test]
#[ignore = "requires a GPU"]
fn timing_a_pair_again_keeps_its_bend() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2s");
    let e = Engine::load_with(&dir, &crate::EngineOptions::from_env()).expect("FlyHighFG2s and native GPU");
    let gpu = &e.gpu;
    let mut o = TexOptions { contrail: crate::Contrail::On, ..TexOptions::new(W, H) };
    o.fast_render = true;
    o.linear_t = true;
    o.iw = 128;
    o.ih = 96;
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    // a start from still, which FH_Contrail bends
    for (slot, pan) in [(0, 0), (1, 0), (2, 16)] {
        write(gpu, &g, slot, &pan_picture(W, H, pan));
        g.push_slot(gpu, slot).unwrap();
    }
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    let before = pixels(gpu, &g.outs[0].0);
    gpu.replay(&g.last_source_frame_steps(gpu, 0, 1).expect("two frames pushed"));
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    let after = pixels(gpu, &g.outs[0].0);
    let mae = before.iter().zip(&after).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / before.len() as f64;
    assert!(mae < 0.05, "the frame after the timing run differs by {mae:.3}");
}

#[test]
#[ignore = "requires a GPU"]
fn timing_a_pair_leaves_the_later_frames_alone() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2s");
    let e = Engine::load(&dir).unwrap();
    let gpu = &e.gpu;
    let frames = |mode: TexMode, fast: bool, timed: bool| {
        let mut o = TexOptions { mode, anchor_hold: true, ..TexOptions::new(W, H) };
        (o.iw, o.ih, o.fast_render, o.linear_t, o.static_frames) = (128, 96, fast, fast, 5);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..4 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        g.add_output(gpu);
        let mut made = Vec::new();
        for i in 0..7u32 {
            let slot = (i % 4) as usize;
            write(gpu, &g, slot, &overlay_pan(14 + i));
            let ready = g.push_slot(gpu, slot).unwrap().ready;
            // before a pair's frames in either session of video, and between them
            if timed && (i == 3 || i == 4) {
                gpu.replay(&g.last_pair_steps(gpu).unwrap());
            }
            for t in [0.5, 0.25].into_iter().filter(|_| ready) {
                assert!(g.generate(gpu, t, 0).unwrap());
                made.push(fingerprint(gpu, &g.outs[0].0));
                if timed && i == 4 {
                    gpu.replay(&g.last_pair_steps(gpu).unwrap());
                    gpu.replay(&g.last_mid_steps(gpu, 1).unwrap());
                }
            }
        }
        made
    };
    let mut differ = Vec::new();
    for mode in [TexMode::Realtime, TexMode::Video] {
        for fast in [true, false] {
            if frames(mode, fast, true) != frames(mode, fast, false) {
                differ.push(format!("{mode:?}, fast render {fast}"));
            }
        }
    }
    assert!(differ.is_empty(), "the frames differ: {differ:?}");
}

/// The middle of the last pair of a pan whose source frames stand at `pans` px, on FlyHighFG2s.
fn fg2s_middle(e: &Engine, contrail: crate::Contrail, pans: &[u32]) -> Vec<u8> {
    let gpu = &e.gpu;
    let mut o = TexOptions { contrail, ..TexOptions::new(W, H) };
    o.fast_render = true;
    o.linear_t = true;
    o.iw = 128;
    o.ih = 96;
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    for (i, &pan) in pans.iter().enumerate() {
        write(gpu, &g, i % 3, &pan_picture(W, H, pan));
        g.push_slot(gpu, i % 3).unwrap();
    }
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    pixels(gpu, &g.outs[0].0)
}

// the cadence step leaves the bend to a speed-up and a start from still (which pairs it drops: the plan-level test
// in gpu_smoke.rs; this picture's motion at 128 x 96 is too coarse for a held frame or a doubled step)
#[test]
#[ignore = "requires a GPU"]
fn the_bend_stays_on_a_speed_up_and_a_start_from_still() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2s");
    let e = Engine::load_with(&dir, &crate::EngineOptions::from_env()).expect("FlyHighFG2s and native GPU");
    let mae =
        |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / a.len() as f64;
    let bend =
        |pans: &[u32]| mae(&fg2s_middle(&e, crate::Contrail::On, pans), &fg2s_middle(&e, crate::Contrail::Off, pans));
    for (what, pans) in [("a speed-up", [0, 10, 21, 33, 46]), ("a start from still", [0, 0, 0, 0, 12])] {
        let kept = bend(&pans);
        eprintln!("{what}: {kept:.3} off the straight middle");
        assert!(kept > 0.1, "{what} keeps the bend: {kept:.3}");
    }
}

/// `GenTex` on FlyHighFG2 after a start from still to a 16 px move, which the learned bend holds back.
fn after_a_start(e: &Engine, contrail: crate::Contrail) -> GenTex {
    let gpu = &e.gpu;
    let mut o = TexOptions { contrail, ..TexOptions::new(W, H) };
    o.fast_render = true;
    o.linear_t = true;
    o.iw = 128;
    o.ih = 96;
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    for (slot, pan) in [(0, 0), (1, 0), (2, 16)] {
        write(gpu, &g, slot, &pan_picture(W, H, pan));
        g.push_slot(gpu, slot).unwrap();
    }
    g
}

#[test]
#[ignore = "requires a GPU"]
fn the_mouse_gate_drops_the_bend_on_a_large_move() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2");
    let e = Engine::load_with(&dir, &crate::EngineOptions::from_env()).expect("FlyHighFG2 and native GPU");
    let gpu = &e.gpu;
    let middle = |contrail, gate: bool| {
        let mut g = after_a_start(&e, contrail);
        g.set_contrail_gate(gpu, gate);
        assert!(g.generate(gpu, 0.5, 0).unwrap());
        pixels(gpu, &g.outs[0].0)
    };
    let mae =
        |a: &[u8], b: &[u8]| a.iter().zip(b).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / a.len() as f64;
    let off = middle(crate::Contrail::Off, false);
    let bent = mae(&middle(crate::Contrail::Mouse, false), &off);
    let gated = mae(&middle(crate::Contrail::Mouse, true), &off);
    eprintln!("to the straight middle: gate off {bent:.3}, gate on {gated:.3}");
    assert!(bent > 1.0, "the bend shows while the gate is off: {bent:.3}");
    assert!(gated < 0.25 * bent, "16 px of a 192-line frame is past the gate: {gated:.3} of {bent:.3}");
}

// tex_down_sep.wgsl finds a tile's rows and a pixel's rows apart, and at some ratios (padded heights of 864, 1056 and
// 1568 to 800 lines) a bound is exactly whole: one row too many there, never filled, made the whole frame black
#[test]
#[ignore = "requires a GPU"]
fn no_frame_height_turns_the_fast_render_black() {
    let e = engine();
    let gpu = &e.gpu;
    for h in (26..=51).map(|n| n * 32) {
        let mut o = TexOptions { blend: crate::Blend::Soft, pin: false, anchor: false, ..TexOptions::new(128, h) };
        o.fast_render = true;
        o.linear_t = true;
        o.keep_static = false;
        // repair keeps the network's input at its own size, as precise motion does
        o.repair = 1;
        (o.iw, o.ih) = (64, 800);
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        let still = pan_picture(128, h, 0);
        for slot in 0..2 {
            g.add_input(gpu);
            write(gpu, &g, slot, &still);
        }
        g.add_output(gpu);
        g.push_slot(gpu, 0).unwrap();
        g.push_slot(gpu, 1).unwrap();
        assert!(g.generate(gpu, 0.5, 0).unwrap());
        let out = pixels(gpu, &g.outs[0].0);
        let off = out.iter().zip(&still).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / out.len() as f64;
        assert!(off < 8.0, "{h} lines: a still picture comes out {off:.1} levels off");
    }
}

/// `pan_picture` with a HUD over it that the world shows through: a half-dark panel with bars and a ring on it.
fn hud_picture(w: u32, h: u32, pan: u32) -> (Vec<u8>, Vec<bool>) {
    let mut v = pan_picture(w, h, pan);
    let mut hud = vec![false; (w * h) as usize];
    for y in h / 2..h / 2 + 64 {
        for x in w / 2..w / 2 + 96 {
            let (i, dx, dy) = ((y * w + x) as usize, x - w / 2, y - h / 2);
            hud[i] = true;
            let r = (dx as f32 - 70.0).hypot(dy as f32 - 32.0);
            let lit = (dx % 12 < 4 && (10..54).contains(&dy) && dx < 44) || (14.0..18.0).contains(&r);
            for c in 0..3 {
                let under = v[4 * i + c] as f32;
                v[4 * i + c] = if lit { 0.4 * under + 0.6 * 250.0 } else { 0.5 * under } as u8;
            }
        }
    }
    (v, hud)
}

/// The middle of the last pair of a pan of `frames` frames, with and without FH_Anchor, and what a middle should show.
fn anchored_middles(
    e: &Engine,
    set: TexOptions,
    step: u32,
    frames: u32,
    picture: impl Fn(u32) -> (Vec<u8>, Vec<bool>),
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<bool>) {
    anchored_at(e, set, step, frames, (0.5, step / 2), picture)
}

/// `anchored_middles` for the in-between at `at.0` of the pair, where the pan has moved `at.1` px into it.
fn anchored_at(
    e: &Engine,
    set: TexOptions,
    step: u32,
    frames: u32,
    at: (f32, u32),
    picture: impl Fn(u32) -> (Vec<u8>, Vec<bool>),
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<bool>) {
    let gpu = &e.gpu;
    let middle = |anchor: bool| {
        let o = TexOptions { anchor, anchor_hold: anchor, fast_render: true, ..set.clone() };
        let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
        for _ in 0..3 {
            g.add_input(gpu);
        }
        g.add_output(gpu);
        for i in 0..frames {
            write(gpu, &g, (i % 3) as usize, &picture(i * step).0);
            g.push_slot(gpu, (i % 3) as usize).unwrap();
        }
        assert!(g.generate(gpu, at.0, 0).unwrap());
        pixels(gpu, &g.outs[0].0)
    };
    let (truth, mask) = picture((frames - 2) * step + at.1);
    (middle(false), middle(true), truth, mask)
}

fn words(gpu: &Gpu, b: &crate::gpu::memory::Buffer, n: usize) -> Vec<u32> {
    let size = 4 * n as u64;
    let stage = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    enc.copy_buffer_to_buffer(b.raw(), b.offset(), &stage, 0, size);
    gpu.queue.submit(Some(enc.finish()));
    Readback::new(stage, Box::new(|d: &[u8]| bytemuck::pod_collect_to_vec(d)), None).block(gpu).unwrap()
}

// the render reads a pixel's statistics only where its block's bit is set: a weight without one would be a pin lost
#[test]
#[ignore = "requires a GPU"]
fn the_pin_s_bits_cover_its_weights() {
    let e = engine();
    let gpu = &e.gpu;
    // a frame the network's padding adds nothing to, and one that divides into neither blocks nor workgroups
    for (w, h) in [(256u32, 160u32), (250, 150)] {
        // a pan under a still panel with a pattern on it, which is what a pin is for
        let picture = |pan: u32| {
            let mut v = pan_picture(w, h, pan);
            for (x, y) in (20..90).flat_map(|y| (30..150).map(move |x| (x, y))) {
                let i = 4 * (y * w + x) as usize;
                v[i..i + 3].fill(if (x / 3 + y / 2) % 2 == 0 { 235 } else { 20 });
            }
            v
        };
        let run = |anchor: bool| {
            let mut o = TexOptions { fast_render: true, linear_t: true, pin: true, anchor, ..TexOptions::new(w, h) };
            (o.iw, o.ih) = (128, 96);
            let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
            for slot in 0..2 {
                g.add_input(gpu);
                write(gpu, &g, slot, &picture(9 * slot as u32));
                g.push_slot(gpu, slot).unwrap();
            }
            let blocks = (w.div_ceil(16) * h.div_ceil(16)) as usize;
            words(gpu, &g.sess[0].env["fast:pin"].buf, (w * h) as usize + blocks)
        };
        // static protection's change pass makes them with FH_Anchor, a pass of its own without
        let (shared, own) = (run(true), run(false));
        assert_eq!(shared, own, "{w}x{h}: the two passes agree");
        let (stats, bits) = own.split_at((w * h) as usize);
        let bit = |x: u32, y: u32| {
            bits[(y / 16 * w.div_ceil(16) + x / 16) as usize] >> (y % 16 / 2 * 4 + x % 16 / 4) & 1 == 1
        };
        let weighs = |x: u32, y: u32| stats[(y * w + x) as usize] >> 16 != 0;
        let (mut set, mut clear, mut weights) = (0, 0, 0);
        for y in 0..h {
            for x in 0..w {
                weights += u32::from(weighs(x, y));
                assert!(bit(x, y) || !weighs(x, y), "{w}x{h}: the weight at {x}, {y} has no bit");
                if bit(x, y) {
                    set += 1;
                } else {
                    clear += 1;
                }
            }
        }
        eprintln!("{w}x{h}: {weights} weights, {set} pixels under a bit, {clear} not");
        assert!(weights > 5000 && clear > set, "{w}x{h}: {weights} weights, {set} pixels under a bit, {clear} not");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn an_overlay_is_held_off_the_middle_of_a_pair() {
    let e = engine();
    for linear_t in [true, false] {
        let set = TexOptions { linear_t, iw: 192, ih: 128, ..TexOptions::new(256, 160) };
        for at in [(0.25, 3), (0.5, 6), (0.75, 9)] {
            let (without, with, truth, hud) =
                anchored_at(&e, set.clone(), 12, 13, at, |pan| hud_picture(256, 160, pan));
            let off = |v: &[u8], on: bool| {
                let at = hud.iter().enumerate().filter(|(_, h)| **h == on).map(|(i, _)| i);
                let sum: f64 = at.flat_map(|i| 4 * i..4 * i + 3).map(|k| f64::from(v[k].abs_diff(truth[k]))).sum();
                sum / (3 * hud.iter().filter(|h| **h == on).count()) as f64
            };
            eprintln!(
                "linear_t {linear_t}, t {}: the HUD is off by {:.2}, with FH_Anchor {:.2}; the world by {:.2} and {:.2}",
                at.0,
                off(&without, true),
                off(&with, true),
                off(&without, false),
                off(&with, false)
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn an_overlay_the_world_shows_through_is_held() {
    let e = engine();
    for half in [false, true] {
        let set = TexOptions { static_half: half, iw: 192, ih: 128, ..TexOptions::new(256, 160) };
        let (without, with, truth, hud) = anchored_middles(&e, set, 10, 13, |pan| hud_picture(256, 160, pan));
        let off = |v: &[u8]| {
            let at = hud.iter().enumerate().filter(|(_, h)| **h).map(|(i, _)| i);
            let sum: f64 = at.flat_map(|i| 4 * i..4 * i + 3).map(|k| f64::from(v[k].abs_diff(truth[k]))).sum();
            sum / (3 * hud.iter().filter(|h| **h).count()) as f64
        };
        eprintln!(
            "cells {}: the HUD is off by {:.2}, with FH_Anchor {:.2}",
            half as u32 + 1,
            off(&without),
            off(&with)
        );
        assert!(off(&with) < 0.7 * off(&without), "held: {:.2} of {:.2}", off(&with), off(&without));
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_moving_world_has_nothing_to_anchor() {
    let e = engine();
    let set = TexOptions { iw: 192, ih: 128, ..TexOptions::new(256, 160) };
    let (without, with, ..) = anchored_middles(&e, set, 10, 9, |pan| (pan_picture(256, 160, pan), Vec::new()));
    assert!(with == without, "no contour stays, so no pixel changes");
}

/// Moved by its own period, a pattern stays where it is, as a fence can, and is the world all the same.
#[test]
#[ignore = "requires a GPU"]
fn a_pan_by_the_pattern_s_period_is_not_anchored() {
    let e = engine();
    let set = TexOptions { precise: true, iw: 352, ih: 160, ..TexOptions::new(704, 320) };
    let (without, with, ..) = anchored_middles(&e, set, 7, 13, |pan| (pan_picture(704, 320, pan), Vec::new()));
    let off = with.iter().zip(&without).filter(|(a, b)| a != b).count() as f64 / with.len() as f64;
    eprintln!("a pan by the pattern's period: {:.2} % of the picture held", 100.0 * off);
    assert!(off < 0.05, "{:.2} % of the picture held", 100.0 * off);
}

/// `pan_picture` with a row of HUD digits over it: bright strokes with antialiased edges and a dark shadow, drawn at
/// 85 % over the world, so the glyphs' edges and insides change with the world under them.
fn glyph_picture(w: u32, h: u32, pan: u32) -> (Vec<u8>, Vec<bool>) {
    let mut v = pan_picture(w, h, pan);
    let mut hud = vec![false; (w * h) as usize];
    let (x0, y0) = (w / 2 - 64, h / 2 - 16);
    // an 8 in every 32 px: two rings of radius 6, strokes 3 px wide, covered by the distance to the stroke
    let cover = |x: f32, y: f32| {
        let cx = (x / 32.0).floor() * 32.0 + 16.0;
        let ring = |cy: f32| ((x - cx).hypot(y - cy) - 6.0).abs() - 1.5;
        (0.5 - ring(9.5).min(ring(22.5))).clamp(0.0, 1.0)
    };
    for y in y0..y0 + 32 {
        for x in x0..x0 + 128 {
            let (fx, fy) = ((x - x0) as f32 + 0.5, (y - y0) as f32 + 0.5);
            let (c, shadow) = (cover(fx, fy), cover(fx - 1.0, fy - 1.0));
            if c + shadow == 0.0 {
                continue;
            }
            let i = (y * w + x) as usize;
            hud[i] = true;
            for px in &mut v[4 * i..4 * i + 3] {
                let under = f32::from(*px) * (1.0 - 0.6 * shadow * (1.0 - c));
                *px = (under * (1.0 - 0.85 * c) + 0.85 * 240.0 * c) as u8;
            }
        }
    }
    (v, hud)
}

/// `pan_picture` with thin lines along the pan, lighter and darker along their length: their contours stay in place
/// while what is on them moves.
fn rail_picture(w: u32, h: u32, pan: u32) -> Vec<u8> {
    let mut v = pan_picture(w, h, pan);
    for y in (16..h - 16).filter(|y| y % 24 < 2) {
        for x in 0..w {
            let g = (200.0 + 50.0 * ((x + pan) as f32 * 0.05).sin()) as u8;
            let i = 4 * (y * w + x) as usize;
            v[i..i + 3].copy_from_slice(&[g, g, g]);
        }
    }
    v
}

#[test]
#[ignore = "requires a GPU"]
fn an_antialiased_glyph_is_held_from_the_second_pair() {
    let e = engine();
    for half in [false, true] {
        let set = TexOptions { static_half: half, iw: 384, ih: 256, ..TexOptions::new(512, 320) };
        // four pairs: fewer than FH_Anchor's contours (five) and static protection (eight) need
        let (without, with, truth, hud) = anchored_middles(&e, set, 10, 5, |pan| glyph_picture(512, 320, pan));
        let off = |v: &[u8]| {
            let at = hud.iter().enumerate().filter(|(_, h)| **h).map(|(i, _)| i);
            let sum: f64 = at.flat_map(|i| 4 * i..4 * i + 3).map(|k| f64::from(v[k].abs_diff(truth[k]))).sum();
            sum / (3 * hud.iter().filter(|h| **h).count()) as f64
        };
        eprintln!("cells {}: the glyphs are off by {:.2}, held {:.2}", half as u32 + 1, off(&without), off(&with));
        assert!(off(&with) < 0.6 * off(&without), "held: {:.2} of {:.2}", off(&with), off(&without));
    }
}

/// `pan_picture` three times as coarse, a crosshair standing over it, a white plus of 1 px lines, and a small bright
/// square going 5 px a frame the other way on its own. A plus over a texture as fine as itself is not told from it.
fn crosshair_picture(w: u32, h: u32, pan: u32) -> (Vec<u8>, Vec<bool>) {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let (u, t) = ((x + pan) as f32 / 3.0, y as f32 / 3.0);
            let fine = ((u * 0.9).sin() * (t * 0.7).cos() * 40.0) as i32;
            let g = ((128.0 + 60.0 * (u * 0.05).sin() + 30.0 * (t * 0.04).cos()) as i32 + fine).clamp(0, 255) as u8;
            v.extend_from_slice(&[g, g.saturating_add(20), 255 - g, 255]);
        }
    }
    let mut cross = vec![false; (w * h) as usize];
    let (cx, cy) = (w / 4, h / 2);
    for d in 0..9 {
        for (x, y) in [(cx + d - 4, cy), (cx, cy + d - 4)] {
            let i = (y * w + x) as usize;
            cross[i] = true;
            v[4 * i..4 * i + 3].copy_from_slice(&[240, 240, 240]);
        }
    }
    let (sx, sy) = mover(w, h, pan);
    for (x, y) in [(sx, sy), (sx + 1, sy), (sx, sy + 1), (sx + 1, sy + 1)] {
        let i = 4 * (y * w + x) as usize;
        v[i..i + 3].copy_from_slice(&[255, 60, 40]);
    }
    (v, cross)
}

fn mover(w: u32, h: u32, pan: u32) -> (u32, u32) {
    (w * 3 / 4 - pan / 2, h / 3)
}

#[test]
#[ignore = "requires a GPU"]
fn a_crosshair_is_held_and_a_small_thing_moving_by_is_not() {
    let e = engine();
    let set = TexOptions { iw: 384, ih: 256, ..TexOptions::new(512, 320) };
    // four pairs: fewer than static protection needs
    let (without, with, truth, cross) = anchored_middles(&e, set, 10, 5, |pan| crosshair_picture(512, 320, pan));
    let off = |v: &[u8], at: &[usize]| {
        let sum: f64 = at.iter().flat_map(|i| 4 * i..4 * i + 3).map(|k| f64::from(v[k].abs_diff(truth[k]))).sum();
        sum / (3 * at.len()) as f64
    };
    let at: Vec<usize> = cross.iter().enumerate().filter(|(_, c)| **c).map(|(i, _)| i).collect();
    let (sx, sy) = mover(512, 320, 35);
    let square: Vec<usize> =
        [(sx, sy), (sx + 1, sy), (sx, sy + 1), (sx + 1, sy + 1)].iter().map(|&(x, y)| (y * 512 + x) as usize).collect();
    eprintln!(
        "the crosshair is off by {:.2}, with FH_Anchor {:.2}; the square {:.2}, with FH_Anchor {:.2}",
        off(&without, &at),
        off(&with, &at),
        off(&without, &square),
        off(&with, &square)
    );
    assert!(off(&with, &at) < 0.5 * off(&without, &at), "held: {:.2} of {:.2}", off(&with, &at), off(&without, &at));
    assert!(off(&with, &square) < off(&without, &square) + 2.0, "the square is held in place");
}

#[test]
#[ignore = "requires a GPU"]
fn lines_moving_along_themselves_are_not_frozen() {
    let e = engine();
    let set = TexOptions { iw: 384, ih: 256, ..TexOptions::new(512, 320) };
    let (without, with, truth, _) = anchored_middles(&e, set, 10, 17, |pan| (rail_picture(512, 320, pan), Vec::new()));
    let held = with.iter().zip(&without).filter(|(a, b)| a != b).count() as f64 / with.len() as f64;
    let off = |v: &[u8]| v.iter().zip(&truth).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>() / v.len() as f64;
    eprintln!(
        "lines along the pan: {:.3} % of the picture held; off by {:.4}, without FH_Anchor {:.4}",
        100.0 * held,
        off(&with),
        off(&without)
    );
    assert!(off(&with) < off(&without) + 0.01, "off by {:.4}, without FH_Anchor {:.4}", off(&with), off(&without));
}

/// The middle of the last two of `frames` pictures `grey(t, x, y)`, with precise motion and no protection.
fn precise_middle(e: &Engine, w: u32, h: u32, frames: usize, grey: impl Fn(f32, f32, f32) -> f32) -> Vec<u8> {
    let gpu = &e.gpu;
    let set = TexOptions {
        precise: true,
        iw: w,
        ih: h,
        fast_render: true,
        linear_t: true,
        keep_static: false,
        ..TexOptions::new(w, h)
    };
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, set, None).unwrap();
    g.add_input(gpu);
    g.add_input(gpu);
    g.add_output(gpu);
    for i in 0..frames {
        write(gpu, &g, i % 2, &grey_picture(w, h, |x, y| grey(i as f32, x, y)));
        g.push_slot(gpu, i % 2).unwrap();
    }
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    pixels(gpu, &g.outs[0].0)
}

fn grey_picture(w: u32, h: u32, grey: impl Fn(f32, f32) -> f32) -> Vec<u8> {
    (0..w * h)
        .flat_map(|i| {
            let v = grey((i % w) as f32, (i / w) as f32).round() as u8;
            [v, v, v, 255]
        })
        .collect()
}

#[test]
#[ignore = "requires a GPU"]
fn a_still_pattern_stays_where_a_bar_moves_over_it() {
    let (e, w, h) = (engine(), 1024, 576);
    // squares of 18 px, 40 levels apart, and a bar of 90 px that goes 56 px a frame
    let grey = |t: f32, x: f32, y: f32| {
        let left = 150.0 + 56.0 * t;
        if (left..left + 90.0).contains(&x) {
            return 235.0;
        }
        40.0 + 40.0 * (((x / 18.0).floor() + (y / 18.0).floor()) % 2.0)
    };
    let out = precise_middle(&e, w, h, 6, grey);
    // within 110 px of the bar, not where it was, is or will be
    let (from, to) = (150.0 + 56.0 * 4.0, 150.0 + 56.0 * 5.0 + 90.0);
    let mut wrong = [0usize; 2];
    for (i, p) in out.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = ((i as u32 % w) as f32, (i as u32 / w) as f32);
        let gap = (from - x).max(x - to);
        if (6.0..110.0).contains(&gap) {
            wrong[0] += usize::from((f32::from(p[1]) - grey(4.5, x, y)).abs() > 12.0);
            wrong[1] += 1;
        }
    }
    let share = wrong[0] as f64 / wrong[1] as f64;
    eprintln!("a still pattern beside a moving bar: {:.1} % of it wrong", 100.0 * share);
    assert!(share < 0.02, "{:.1} % of the still pattern wrong", 100.0 * share);
}

#[test]
#[ignore = "requires a GPU"]
fn a_fence_carried_by_its_period_is_drawn_no_worse() {
    let (e, w, h) = (engine(), 1024, 576);
    // posts of 4 px every 18, carried by 18 px a frame, over ground that goes half as far
    let ground = |x: f32, y: f32| {
        150.0 + 28.0 * (x * 0.061 + y * 0.023).sin() + 22.0 * (x * 0.107 - y * 0.041).cos() + 12.0 * (y * 0.09).sin()
    };
    let grey = |t: f32, x: f32, y: f32| {
        let post = (2.5 - ((x + 18.0 * t).rem_euclid(18.0) - 9.0).abs()).clamp(0.0, 1.0);
        let over = if (60.0..420.0).contains(&y) { post } else { 0.0 };
        ground(x + if y < 420.0 { 9.0 } else { 18.0 } * t, y) * (1.0 - over) + 35.0 * over
    };
    let out = precise_middle(&e, w, h, 6, grey);
    let mut sum = 0.0;
    for (i, p) in out.as_chunks::<4>().0.iter().enumerate() {
        let (x, y) = ((i as u32 % w) as f32, (i as u32 / w) as f32);
        if (60.0..960.0).contains(&x) && (60.0..420.0).contains(&y) {
            sum += f64::from(f32::from(p[1]) - grey(4.5, x, y)).powi(2);
        }
    }
    let off = sum / (900.0 * 360.0);
    eprintln!("a fence carried by its period: squared error {off:.1}");
    assert!(off < 4600.0, "squared error {off:.1}");
}

#[test]
fn the_time_of_a_pair_over_the_last_ones() {
    let mut times = PairTimes::default();
    let mut push = |t: Option<f64>| {
        times.next = t;
        times.pushed()
    };
    // steps as long as each other are exactly 1, however far the clock has run
    for start in [0.0, 1e9] {
        push(None);
        for i in 0..200_000 {
            assert_eq!(push(Some(start + f64::from(i) * 1001.0 / 60.0)), 1.0, "frame {i} from {start}");
        }
    }
    push(None);
    assert_eq!(
        [Some(10.0), Some(20.0), Some(33.0), Some(40.0)].map(&mut push),
        [1.0, 1.0, 1.3, (7.0f64 / 13.0) as f32]
    );
    // no time, one that stands still or goes back, and the pair after each
    assert_eq!([None, Some(60.0), Some(70.0), Some(90.0)].map(&mut push), [1.0, 1.0, 1.0, 2.0]);
    assert_eq!([Some(90.0), Some(100.0), Some(5.0), Some(15.0), Some(25.0)].map(&mut push), [1.0; 5]);
    assert_eq!(push(Some(f64::NAN)), 1.0);
}

/// Plan level: the plane at the middle of the last pair, and the motion kept for it, after pairs that step `steps` px
/// in `times`; `told` whether the pairs know their times.
fn last_plane(gpu: &Gpu, steps: &[f32], times: &[f32], told: bool) -> (f32, f32) {
    let (h, w) = (12u32, 20u32);
    let n = (h * w) as usize;
    let motions: Vec<crate::Tensor> = steps
        .iter()
        .map(|d| {
            let mut v = vec![0f32; 4 * n];
            v[..n].fill(-d / 2.0);
            v[2 * n..3 * n].fill(d / 2.0);
            crate::Tensor { buf: gpu.buf(&v), c: 4, h, w, c0: 0, scale: 1.0 }
        })
        .collect();
    let last = motions.last().unwrap();
    let state = gpu.contrail_state(last);
    let mut plan = vec![gpu.contrail_save(&motions[0], &state, false), gpu.contrail_cadence(&motions[0], &state, 1.0)];
    for i in 1..steps.len() {
        let save = gpu.contrail_save(&motions[i - 1], &state, true);
        if told {
            crate::ops::contrail::set_ratio(gpu, &save, times[i] / times[i - 1]);
        }
        plan.push(save);
        plan.push(gpu.contrail_cadence(&motions[i], &state, 1.0));
    }
    let (tau, tau_steps, _) = gpu.contrail_tau(last, &state, 1.0, 0.5);
    gpu.replay(&plan);
    gpu.replay(&tau_steps);
    gpu.wait();
    let at = (h / 2 * w + w / 2) as usize;
    let kept = gpu.readback(&state, 4 * n);
    (gpu.readback(&tau.buf, n)[at], kept[2 * n + at] - kept[at])
}

#[test]
#[ignore = "requires a GPU"]
fn a_steady_speed_over_uneven_times_is_no_change_of_speed() {
    let e = engine();
    let gpu = &e.gpu;
    let even = last_plane(gpu, &[8.0; 5], &[1.0; 5], true);
    assert_eq!(even, last_plane(gpu, &[8.0; 5], &[1.0; 5], false));
    for r in [1.3f32, 0.7] {
        // the steps go up and down in turn, the last one r times the one before
        let times = [r, 1.0, r, 1.0, r];
        let steps = times.map(|t| 8.0 * t);
        let (tau, kept) = last_plane(gpu, &steps, &times, true);
        let blind = last_plane(gpu, &steps, &times, false).0;
        eprintln!("{r}: tau {tau:.4}, {blind:.4} without times, kept {:.3} px a unit of time", kept / r);
        assert!((kept / r - even.1).abs() < 0.02, "the kept motion is {} px a unit of time", kept / r);
        assert!((tau - 0.5).abs() < 0.001 && (blind - 0.5).abs() > 0.02, "{r}: {tau}, {blind} without times");
        // a real change of speed on uneven times bends as on even ones
        let faster = last_plane(gpu, &[6.0 * r, 6.0, 6.0 * r, 6.0, 8.0 * r], &times, true).0;
        assert!((faster - last_plane(gpu, &[6.0, 6.0, 6.0, 6.0, 8.0], &[1.0; 5], true).0).abs() < 0.001, "{faster}");
    }
    // a step past the limits: the pair's path stays straight, and the next pair's is told by the steps before it
    for r in [3.0f32, 0.5] {
        let (tau, _) = last_plane(gpu, &[4.0, 4.0, 4.0, 8.0 * r], &[1.0, 1.0, 1.0, r], true);
        assert!((tau - 0.5).abs() < 1e-3, "after a step of {r}: {tau}");
        let held = last_plane(gpu, &[8.0 * r, 8.0, 8.0, 0.0, 8.0], &[r, 1.0, 1.0, 1.0, 1.0], true).0;
        assert!((held - 0.5).abs() < 1e-3, "a held frame after a step of {r}: {held}");
    }
}

/// Every quarter of every pair of a pan that steps to `pans`, pushed at `times`; a reset before frame `reset`.
fn quarters(
    e: &Engine,
    contrail: crate::Contrail,
    pans: &[u32],
    times: Option<&[f64]>,
    reset: Option<usize>,
) -> Vec<Vec<u8>> {
    let gpu = &e.gpu;
    let mut o = TexOptions { contrail, ..TexOptions::new(W, H) };
    (o.fast_render, o.linear_t, o.iw, o.ih) = (true, true, 128, 96);
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..3 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    let mut made = Vec::new();
    for (i, &pan) in pans.iter().enumerate() {
        if reset == Some(i) {
            g.reset_history();
        }
        write(gpu, &g, i % 3, &pan_picture(W, H, pan));
        if let Some(t) = times {
            g.set_time(t[i]);
        }
        if g.push_slot(gpu, i % 3).unwrap().ready {
            for t in [0.25, 0.5, 0.75] {
                assert!(g.generate(gpu, t, 0).unwrap());
                made.push(pixels(gpu, &g.outs[0].0));
            }
        }
    }
    made
}

#[test]
#[ignore = "requires a GPU"]
fn the_bend_follows_the_times_of_the_frames() {
    use crate::Contrail::{Off, On};
    for model in ["flyhighfg2s", "flyhighfg2"] {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models").join(model);
        let e = Engine::load_with(&dir, &crate::EngineOptions::from_env()).expect("the model and a native GPU");
        let faster = [0, 0, 0, 6, 16, 30, 48];
        let even: Vec<f64> = (0..7).map(|i| 1000.0 + f64::from(i) * 1001.0 / 60.0).collect();
        let untold = quarters(&e, On, &faster, None, None);
        assert!(untold == quarters(&e, On, &faster, Some(&even), None), "{model}: even times change the frames");
        assert!(untold != quarters(&e, Off, &faster, None, None), "{model}: no bend to compare");
        // after a reset the times before it count for nothing
        let hitch = [0.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0];
        let (cut, whole) =
            (quarters(&e, On, &faster, Some(&hitch), Some(2)), quarters(&e, On, &faster[2..], None, None));
        assert!(cut[3..] == whole[..], "{model}: a reset keeps a time from before it");

        // a steady 2 px a unit of time, seen at steps of 5 and 9 units
        let times = [0.0, 5.0, 14.0, 19.0, 28.0, 33.0, 42.0];
        let pans = times.map(|t| 2 * t as u32);
        let straight = quarters(&e, Off, &pans, None, None);
        let off_by = |made: Vec<Vec<u8>>| -> f64 {
            let (mut sum, mut n) = (0.0, 0);
            for (p, q) in made.iter().zip(&straight).skip(3) {
                sum += p.iter().zip(q).map(|(p, q)| f64::from(p.abs_diff(*q))).sum::<f64>();
                n += p.len();
            }
            sum / n as f64
        };
        let (told, untold) =
            (off_by(quarters(&e, On, &pans, Some(&times), None)), off_by(quarters(&e, On, &pans, None, None)));
        eprintln!(
            "{model}: a steady pan on uneven times, {told:.3} off the straight path, {untold:.3} without the times"
        );
        assert!(told < 0.5 * untold, "{model}: {told:.3} with the times, {untold:.3} without");
    }
}

/// The middle of the last of three pairs on a speed-up, under `contrail`.
fn sped_up(e: &Engine, contrail: crate::Contrail) -> Vec<u8> {
    let gpu = &e.gpu;
    let mut o = TexOptions { fast_render: true, linear_t: true, contrail, ..TexOptions::new(W, H) };
    (o.iw, o.ih) = (128, 96);
    let mut g = GenTex::new(gpu, &e.blob, &e.ops, o, None).unwrap();
    for _ in 0..4 {
        g.add_input(gpu);
    }
    g.add_output(gpu);
    for (i, pan) in [0, 3, 9, 18].into_iter().enumerate() {
        write(gpu, &g, i, &pan_picture(W, H, pan));
        g.push_slot(gpu, i).unwrap();
    }
    assert!(g.generate(gpu, 0.5, 0).unwrap());
    pixels(gpu, &g.outs[0].0)
}

#[test]
#[ignore = "requires a GPU"]
fn the_bend_is_on_by_default_only_with_the_models_it_helps() {
    use crate::Contrail::{Auto, Mouse, Off, On};
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    for (model, default) in [("flyhighfg2s", Off), ("flyhighfg2", Mouse)] {
        let e = Engine::load(&models.join(model)).expect("the model and a native GPU");
        let made = |c| sped_up(&e, c);
        assert!(made(Auto) == made(default), "{model}: auto is not {default:?}");
        assert!(made(On) != made(Off) && made(Mouse) != made(Off), "{model}: asked for, the bend runs");
    }
}
