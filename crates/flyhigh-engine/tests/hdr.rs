// HDR frames (`SessionOptions::frames`): SDR content in the HDR forms, highlights through an in-between, PQ and scRGB
// alike, and the refusals.
use flyhigh_engine::stream::{Stream, StreamOptions};
use flyhigh_engine::{Encoding, Engine, EngineOptions, FrameFormat, Frames, Internal, Model, Session, SessionOptions};
use half::f16;
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 144;

fn model_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")
}

fn engine() -> Option<Engine> {
    // the fixed routing: the largest difference between two forms of a frame moves with the kernels the timing picks
    match Engine::new(&EngineOptions { autotune: false, ..EngineOptions::default() }) {
        Ok(e) => Some(e),
        Err(e) => {
            eprintln!("skipped: {e:#}");
            None
        }
    }
}

fn srgb_lin(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn lin_srgb(l: f32) -> f32 {
    if l <= 0.0031308 {
        12.92 * l
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

// SMPTE ST 2084's m1, m2, c1, c2, c3
const PQ: (f32, f32, f32, f32, f32) =
    (2610.0 / 16384.0, 2523.0 / 4096.0 * 128.0, 3424.0 / 4096.0, 2413.0 / 4096.0 * 32.0, 2392.0 / 4096.0 * 32.0);

fn lin_pq(y: f32) -> f32 {
    let (m1, m2, c1, c2, c3) = PQ;
    let p = y.clamp(0.0, 1.0).powf(m1);
    ((c1 + c2 * p) / (1.0 + c3 * p)).powf(m2)
}

fn pq_lin(e: f32) -> f32 {
    let (m1, m2, c1, c2, c3) = PQ;
    let p = e.clamp(0.0, 1.0).powf(1.0 / m2);
    ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
}

// grey frames: BT.709 and BT.2020 agree on them, so PQ needs no matrix here
type Picture = Vec<f32>;

/// A dark textured ground and, moving 6.3 px right and 1.7 px down a frame, discs of radius 9 px at `peaks` times SDR
/// white; boxes of 4 x 4 samples in linear light, so the frame at t = 0.5 is the truth of an in-between.
fn scene(t: f32, peaks: &[f32]) -> Picture {
    let mut v = vec![0f32; (W * H) as usize];
    for y in 0..H {
        for x in 0..W {
            let mut s = 0.0;
            for sy in 0..4 {
                for sx in 0..4 {
                    let (px, py) = (x as f32 + (sx as f32 + 0.5) / 4.0, y as f32 + (sy as f32 + 0.5) / 4.0);
                    let mut l = 0.02 + 0.06 * (0.5 + 0.5 * (px * 0.21).sin() * (py * 0.17).cos());
                    for (i, p) in peaks.iter().enumerate() {
                        let (cx, cy) = (40.0 + 70.0 * i as f32 + 6.3 * t, 60.0 + 1.7 * t);
                        if (px - cx).powi(2) + (py - cy).powi(2) <= 81.0 {
                            l = *p;
                        }
                    }
                    s += l;
                }
            }
            v[(y * W + x) as usize] = s / 16.0;
        }
    }
    v
}

/// SDR content: a textured gradient in 0..1 moving 5.2 px a frame.
fn sdr_scene(t: f32) -> Picture {
    (0..W * H)
        .map(|i| {
            let (x, y) = ((i % W) as f32 - 5.2 * t, (i / W) as f32);
            let c = 0.5 + 0.35 * (x * 0.11).sin() * (y * 0.07).cos() + 0.1 * ((x + y) * 0.31).sin();
            srgb_lin((c * 255.0).round().clamp(0.0, 255.0) / 255.0)
        })
        .collect()
}

/// The texels of `p` in `frames` (linear relative to SDR white; PQ with SDR white at 203 nits).
fn texels(frames: &Frames, p: &Picture) -> Vec<u8> {
    let mut out = Vec::new();
    for &l in p {
        let v = match frames.encoding {
            Encoding::Srgb => lin_srgb(l),
            Encoding::Linear => l,
            Encoding::Pq => lin_pq(l * 203.0 / 1e4),
        };
        match frames.format {
            FrameFormat::Rgba8 => out.extend([(v * 255.0).round() as u8; 3].into_iter().chain([255])),
            FrameFormat::Rgba16Float => {
                for c in [v, v, v, 1.0] {
                    out.extend(f16::from_f32(c).to_le_bytes());
                }
            }
            FrameFormat::Rgb10a2 => {
                let q = (v.clamp(0.0, 1.0) * 1023.0).round() as u32;
                out.extend((q | q << 10 | q << 20 | 3 << 30).to_le_bytes());
            }
        }
    }
    out
}

/// Texels back to linear relative to SDR white, the first channel.
fn picture(frames: &Frames, t: &[u8]) -> Picture {
    let px = frames.bytes_per_pixel() as usize;
    t.chunks(px)
        .map(|c| {
            let v = match frames.format {
                FrameFormat::Rgba8 => c[0] as f32 / 255.0,
                FrameFormat::Rgba16Float => f16::from_le_bytes([c[0], c[1]]).to_f32(),
                FrameFormat::Rgb10a2 => (u32::from_le_bytes([c[0], c[1], c[2], c[3]]) & 1023) as f32 / 1023.0,
            };
            match frames.encoding {
                Encoding::Srgb => srgb_lin(v),
                Encoding::Linear => v,
                Encoding::Pq => pq_lin(v) * 1e4 / 203.0,
            }
        })
        .collect()
}

fn hdr(format: FrameFormat, encoding: Encoding, headroom: f32) -> Frames {
    Frames { format, encoding, sdr_white: 0.0, headroom }
}

/// The in-between at 0.5 of (`a`, `b`) through a Session.
fn inbetween(e: &Engine, m: &Model, frames: Frames, a: &Picture, b: &Picture) -> Picture {
    let o = SessionOptions { fast_render: true, linear_t: true, frames, ..SessionOptions::new(W, H) };
    let mut s = Session::new(e, m, &o).unwrap();
    let (ia, ib, out) = (s.add_input(), s.add_input(), s.add_output());
    s.write_rgba(ia, &texels(&frames, a)).unwrap();
    s.write_rgba(ib, &texels(&frames, b)).unwrap();
    s.generate(ia, ib, 0.5, out).unwrap();
    picture(&frames, &s.read_rgba(out).unwrap().block(e.gpu()).unwrap())
}

/// 8-bit sRGB levels, as an rgba8 output stores them
fn levels(p: &Picture) -> Vec<f32> {
    p.iter().map(|&l| (lin_srgb(l.clamp(0.0, 1.0)) * 255.0).round()).collect()
}

#[test]
#[ignore]
fn sdr_content_in_the_hdr_forms_gives_the_sdr_result() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let (a, b) = (sdr_scene(0.0), sdr_scene(1.0));
    let sdr = levels(&inbetween(&e, &m, Frames::default(), &a, &b));
    // headroom 1: the frames go no higher than SDR white, and the network sees exactly the SDR frames; what is left
    // is the precision of the formats and of the sampler on them
    let mut far = Vec::new();
    for (frames, most, mean) in [
        (hdr(FrameFormat::Rgba16Float, Encoding::Srgb, 1.0), 3.0, 0.35),
        (hdr(FrameFormat::Rgba16Float, Encoding::Linear, 1.0), 3.0, 0.35),
        (hdr(FrameFormat::Rgba16Float, Encoding::Pq, 1.0), 3.0, 0.35),
        (hdr(FrameFormat::Rgb10a2, Encoding::Pq, 1.0), 4.0, 0.5),
        (hdr(FrameFormat::Rgb10a2, Encoding::Srgb, 1.0), 3.0, 0.35),
    ] {
        let got = levels(&inbetween(&e, &m, frames, &a, &b));
        let d: Vec<f32> = got.iter().zip(&sdr).map(|(x, y)| (x - y).abs()).collect();
        let (max, avg) = (d.iter().cloned().fold(0.0, f32::max), d.iter().sum::<f32>() / d.len() as f32);
        let over = d.iter().filter(|&&x| x > 1.0).count() as f32 / d.len() as f32;
        eprintln!("{frames:?}: largest difference {max:.0} levels, mean {avg:.3}, {:.3} % over one", 100.0 * over);
        // the same motion: a difference of more than a level is a rounding of two formats meeting, rare
        if max > most || avg > mean || over > 0.001 {
            far.push(format!("{frames:?}: {max} / {avg} levels from the SDR in-between"));
        }
    }
    assert!(far.is_empty(), "{far:?}");
}

/// Whether the device's sampler keeps fractions of a level between two rgba8 texels: halfway from 0 to 255 lies 127.5,
/// which lavapipe gives as a whole level.
fn filters_rgba8_below_a_level(e: &Engine) -> bool {
    let (d, q) = (&e.gpu().device, &e.gpu().queue);
    let code = "@group(0) @binding(0) var t: texture_2d<f32>;
        @group(0) @binding(1) var s: sampler;
        @group(0) @binding(2) var<storage, read_write> o: array<f32>;
        @compute @workgroup_size(1) fn main() { o[0] = textureSampleLevel(t, s, vec2<f32>(0.5), 0.0).r; }";
    let source = wgpu::ShaderSource::Wgsl(code.into());
    let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source });
    let pipe = d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let size = wgpu::Extent3d { width: 2, height: 1, depth_or_array_layers: 1 };
    let tex = d.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let rows = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(8), rows_per_image: None };
    q.write_texture(tex.as_image_copy(), &[0, 0, 0, 255, 255, 255, 255, 255], rows, size);
    let linear = wgpu::FilterMode::Linear;
    let sampler =
        d.create_sampler(&wgpu::SamplerDescriptor { mag_filter: linear, min_filter: linear, ..Default::default() });
    let buffer =
        |usage| d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage, mapped_at_creation: false });
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let read = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&tex.create_view(&Default::default())),
            },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            wgpu::BindGroupEntry { binding: 2, resource: out.as_entire_binding() },
        ],
    });
    let mut enc = d.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    enc.copy_buffer_to_buffer(&out, 0, &read, 0, 4);
    q.submit([enc.finish()]);
    read.slice(..).map_async(wgpu::MapMode::Read, |r| r.unwrap());
    d.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let bytes = read.slice(..).get_mapped_range().unwrap().to_vec();
    let half = f32::from_le_bytes(bytes.try_into().unwrap()) * 255.0;
    eprintln!("halfway from 0 to 255 the sampler gives {half:.3}");
    (half - 127.5).abs() < 1.0 / 16.0
}

#[test]
#[ignore]
fn a_still_panel_of_sdr_content_is_held_alike_in_hdr_forms() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    // white and black strokes that stand while the ground moves: the cubic read goes past both, and FH_Pin holds them
    let scene = |t: f32| -> Picture {
        let mut p = sdr_scene(2.0 * t);
        for (i, l) in p.iter_mut().enumerate() {
            let (x, y) = (i as u32 % W, i as u32 / W);
            if (40..200).contains(&x) && (30..100).contains(&y) {
                *l = if (x / 2 + y / 5) % 3 == 0 { 1.0 } else { 0.0 };
            }
        }
        p
    };
    let (a, b) = (scene(0.0), scene(1.0));
    let sdr = levels(&inbetween(&e, &m, Frames::default(), &a, &b));
    // where the sampler rounds rgba8 to whole levels the SDR in-between is the inexact one: that moves the difference
    // of its sources by more than FH_Pin's whole range (below) and flips the pin on single pixels, never on a panel
    let exact = filters_rgba8_below_a_level(&e);
    let mut bad = Vec::new();
    for encoding in [Encoding::Srgb, Encoding::Linear] {
        let got = levels(&inbetween(&e, &m, hdr(FrameFormat::Rgba16Float, encoding, 1.0), &a, &b));
        let d: Vec<f32> = got.iter().zip(&sdr).map(|(x, y)| (x - y).abs()).collect();
        let far = d.iter().cloned().fold(0.0, f32::max);
        // 40 = 255 * 0.4 / 2.55: FH_Pin goes from none to all over 2.55 levels between the sources, and half floats
        // move that by up to 0.4 (1/16 a code, 1.6 with the linear form's second rounding, both sources, 1.9 for the
        // cubic weights)
        let over = d.iter().filter(|&&x| x > 40.0).count();
        eprintln!("{encoding:?}: largest difference {far:.0} levels, {over} pixels over 40");
        // a hundredth of the panel's 160 x 70 pixels
        if over > if exact { 0 } else { 112 } {
            bad.push(format!("{encoding:?}: {over} pixels over 40 levels from the SDR in-between, the largest {far}"));
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

#[test]
#[ignore]
fn highlights_survive_an_in_between() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let peaks = [2.0, 4.0, 10.0];
    let (a, b, truth) = (scene(0.0, &peaks), scene(1.0, &peaks), scene(0.5, &peaks));
    for frames in [hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0), hdr(FrameFormat::Rgb10a2, Encoding::Pq, 0.0)] {
        let got = inbetween(&e, &m, frames, &a, &b);
        for (i, p) in peaks.iter().enumerate() {
            // the disc's centre at t = 0.5 and its 3 x 3 pixels
            let (cx, cy) = ((40.0 + 70.0 * i as f32 + 3.15) as u32, (60.0 + 0.85) as u32);
            let top = (0..9).map(|k| got[((cy + k / 3 - 1) * W + cx + k % 3 - 1) as usize]).fold(0.0, f32::max);
            eprintln!("{frames:?}: disc at {p}x SDR white, in-between peak {top:.3}");
            assert!((top - p).abs() <= 0.05 * p, "{frames:?}: the {p}x disc peaks at {top}");
        }
        // nothing held at SDR white where the truth is above it, nothing bright where the truth is dark
        let near = |i: usize| {
            let (x, y) = ((i as u32 % W) as i32, (i as u32 / W) as i32);
            (-3..=3).any(|dy: i32| {
                (-3..=3).any(|dx: i32| {
                    let (xx, yy) = ((x + dx).clamp(0, W as i32 - 1), (y + dy).clamp(0, H as i32 - 1));
                    truth[(yy as u32 * W + xx as u32) as usize] > 1.0
                })
            })
        };
        let clipped = (0..got.len()).filter(|&i| truth[i] > 1.05 && (got[i] - 1.0).abs() < 0.004).count();
        let halo = (0..got.len()).filter(|&i| got[i] > 1.0 && !near(i)).count();
        eprintln!("{frames:?}: {clipped} pixels held at SDR white, {halo} bright pixels off the highlights");
        assert_eq!((clipped, halo), (0, 0), "{frames:?}");
    }
}

/// Hard-edged boxes of 1 to 40 px at `peak` times SDR white on a dark ground, moving 5 px right and 3 px down a frame:
/// the middle reads them between texels, where the cubic weights go past an edge.
fn boxes(t: f32, peak: f32) -> Picture {
    let (dx, dy) = ((5.0 * t) as i32, (3.0 * t) as i32);
    let inside = |x: i32, y: i32| {
        [1, 2, 3, 6, 12, 40].iter().enumerate().any(|(i, s)| {
            let (x0, y0) = (12 + 36 * i as i32 + dx, 40 + 12 * (i as i32 % 2) + dy);
            (x0..x0 + s).contains(&x) && (y0..y0 + s).contains(&y)
        })
    };
    (0..W * H).map(|i| if inside((i % W) as i32, (i / W) as i32) { peak } else { 0.02 }).collect()
}

#[test]
#[ignore]
fn an_in_between_is_no_brighter_than_its_sources() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    for (format, encoding, headroom, peak) in [
        (FrameFormat::Rgba16Float, Encoding::Linear, 0.0, 10.0),
        (FrameFormat::Rgb10a2, Encoding::Pq, 0.0, 10.0),
        (FrameFormat::Rgba16Float, Encoding::Srgb, 1.0, 1.0),
        (FrameFormat::Rgba16Float, Encoding::Linear, 1.0, 1.0),
    ] {
        let frames = hdr(format, encoding, headroom);
        let got = inbetween(&e, &m, frames, &boxes(0.0, peak), &boxes(1.0, peak));
        let most = got.iter().cloned().fold(0.0, f32::max);
        let over = got.iter().filter(|&&l| l > 1.02 * peak).count();
        eprintln!("{frames:?}: brightest {most:.3} of boxes at {peak}, {over} pixels over");
        assert!(over == 0, "{frames:?}: {over} pixels over the sources, the brightest {most}");
        assert!(most > 0.98 * peak, "{frames:?}: the boxes fall to {most}");
    }
}

#[test]
#[ignore]
fn pq_and_scrgb_forms_of_the_same_frames_agree() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let peaks = [2.0, 4.0, 10.0];
    let (a, b) = (scene(0.0, &peaks), scene(1.0, &peaks));
    let lin = inbetween(&e, &m, hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0), &a, &b);
    let pq = inbetween(&e, &m, hdr(FrameFormat::Rgb10a2, Encoding::Pq, 0.0), &a, &b);
    // in PQ code values, where a 10-bit step is 1 / 1023
    let d: Vec<f32> =
        lin.iter().zip(&pq).map(|(x, y)| (lin_pq(x * 203.0 / 1e4) - lin_pq(y * 203.0 / 1e4)).abs() * 1023.0).collect();
    let max = d.iter().cloned().fold(0.0, f32::max);
    let avg = d.iter().sum::<f32>() / d.len() as f32;
    eprintln!("scRGB against PQ: largest difference {max:.2} 10-bit PQ steps, mean {avg:.3}");
    assert!(max <= 4.0 && avg <= 0.5, "{max} / {avg} PQ steps apart");
}

#[test]
#[ignore]
fn a_stream_carries_hdr_frames() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let frames = hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0);
    let o = SessionOptions { fast_render: true, linear_t: true, frames, ..SessionOptions::new(W, H) };
    let mut s = Stream::open(&e, &m, &o, &StreamOptions::default()).unwrap();
    let gpu = e.gpu();
    let px = frames.bytes_per_pixel();
    let peaks = [10.0];
    for (i, t) in [0.0f32, 1.0, 2.0].iter().enumerate() {
        gpu.queue.write_texture(
            s.input_texture(i).as_image_copy(),
            &texels(&frames, &scene(*t, &peaks)),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * px), rows_per_image: Some(H) },
            s.input_texture(i).size(),
        );
        if i > 0 {
            let c = s.classify(gpu, i - 1, i).expect("a classifier").block(gpu).unwrap();
            assert_eq!(c.kind, flyhigh_engine::stream::IntervalKind::Motion, "a moving highlight is motion: {c:?}");
        }
        s.push(gpu, i, i as f64 * 33.0).unwrap();
    }
    assert_eq!(s.generate(gpu, 0.5, 0).unwrap(), flyhigh_engine::stream::Generated::Written);
    let r = s.report();
    let f = r.frames.expect("the report says what runs on HDR frames");
    assert_eq!(
        (f.format, f.encoding, f.sdr_white, f.headroom),
        (FrameFormat::Rgba16Float, Encoding::Linear, 1.0, 16.0)
    );
    s.mouse(gpu, 0.0, 10.0, 0.0);
    assert!(s.report().camera_warp.is_none(), "the camera warp turns 8-bit pictures and stays off");
}

#[test]
#[ignore]
fn a_frame_classified_and_never_pushed_does_not_stand_in_for_the_next_in_its_slot() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let frames = hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0);
    let o = SessionOptions { fast_render: true, linear_t: true, frames, ..SessionOptions::new(W, H) };
    let peaks = [10.0];
    let run = |dropped: bool| {
        let mut s = Stream::open(&e, &m, &o, &StreamOptions::default()).unwrap();
        let gpu = e.gpu();
        write_in(&e, &s, 0, &frames, &scene(0.0, &peaks));
        s.push(gpu, 0, 0.0).unwrap();
        if dropped {
            write_in(&e, &s, 1, &frames, &scene(9.0, &peaks));
            s.classify(gpu, 0, 1).expect("a classifier").block(gpu).unwrap();
        }
        s.reset();
        write_in(&e, &s, 1, &frames, &scene(1.0, &peaks));
        s.push(gpu, 1, 100.0).unwrap();
        write_in(&e, &s, 2, &frames, &scene(2.0, &peaks));
        s.push(gpu, 2, 133.0).unwrap();
        assert_eq!(s.generate(gpu, 0.5, 0).unwrap(), flyhigh_engine::stream::Generated::Written);
        picture(&frames, &read_out(&e, s.output_texture(0), frames.bytes_per_pixel()))
    };
    let (clean, after_a_drop) = (run(false), run(true));
    let off = clean.iter().zip(&after_a_drop).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    assert!(off < 1e-3, "the in-between after a frame classified and dropped is {off} of SDR white off");
}

#[test]
#[ignore]
fn what_cannot_run_is_refused_with_the_reason() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let refused = |o: SessionOptions, why: &str| {
        let err = Session::new(&e, &m, &o).err().map(|e| format!("{e:#}")).unwrap_or_default();
        assert!(err.contains(why), "{:?} gave '{err}', not '{why}'", o.frames);
    };
    let f16 = hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0);
    refused(SessionOptions { frames: f16, ..SessionOptions::new(W, H) }, "need fast_render");
    let fast = SessionOptions { fast_render: true, ..SessionOptions::new(W, H) };
    refused(SessionOptions { frames: f16, repair: 2, ..fast.clone() }, "repair 0 or 1");
    refused(SessionOptions { frames: hdr(FrameFormat::Rgb10a2, Encoding::Linear, 0.0), ..fast.clone() }, "band");
    refused(SessionOptions { frames: hdr(FrameFormat::Rgba8, Encoding::Pq, 0.0), ..fast.clone() }, "8 bits band");
    refused(
        SessionOptions { frames: hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.5), ..fast.clone() },
        "headroom",
    );
    // a host's texture in another format than the session's frames
    let mut s = Session::new(&e, &m, &SessionOptions { frames: f16, ..fast.clone() }).unwrap();
    let t = e.gpu().input_texture(W, H);
    let err = s.add_input_texture(t).unwrap_err().to_string();
    assert!(err.contains("Rgba16Float"), "{err}");
    // a device made without the adapter's own format features writes rgb10a2unorm from no compute shader
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        return;
    };
    let features = adapter.features() & wgpu::Features::SHADER_F16;
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("host"),
        required_features: features,
        required_limits: wgpu::Limits::default(),
        memory_hints: wgpu::MemoryHints::Performance,
        experimental_features: wgpu::ExperimentalFeatures::disabled(),
        trace: wgpu::Trace::Off,
    }))
    .expect("device");
    let host = Engine::with_device(instance, adapter, device, queue, &EngineOptions::default()).unwrap();
    let o = SessionOptions { frames: hdr(FrameFormat::Rgb10a2, Encoding::Pq, 0.0), ..fast };
    let err = Session::new(&host, &m, &o).err().map(|e| format!("{e:#}")).unwrap_or_default();
    assert!(err.contains("cannot write them from a compute shader"), "{err}");
}

/// A stream output slot's texels, waiting for the GPU.
fn read_out(e: &Engine, tex: &wgpu::Texture, px: u32) -> Vec<u8> {
    let gpu = e.gpu();
    let bpr = (W * px).div_ceil(256) * 256;
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (bpr * H) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bpr), rows_per_image: Some(H) };
    enc.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buf, layout }, tex.size());
    gpu.queue.submit(Some(enc.finish()));
    buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None }).unwrap();
    let d = buf.slice(..).get_mapped_range().unwrap();
    (0..H as usize).flat_map(|y| d[y * bpr as usize..][..(W * px) as usize].to_vec()).collect()
}

fn write_in(e: &Engine, s: &Stream, slot: usize, frames: &Frames, p: &Picture) {
    e.gpu().queue.write_texture(
        s.input_texture(slot).as_image_copy(),
        &texels(frames, p),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(W * frames.bytes_per_pixel()),
            rows_per_image: Some(H),
        },
        s.input_texture(slot).size(),
    );
}

#[test]
#[ignore]
fn an_hdr_stream_on_a_ladder_runs_on_both_models() {
    let Some(e) = engine() else { return };
    let root = model_dir();
    let models =
        [Model::from_dir(&root.join("flyhighfg2")).unwrap(), Model::from_dir(&root.join("flyhighfg2s")).unwrap()];
    let frames = hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0);
    let o = SessionOptions {
        fast_render: true,
        linear_t: true,
        precise_budget_ms: 4.0,
        frames,
        ..SessionOptions::new(W, H)
    };
    let mut s = Stream::open_ladder(&e, &models, &o, &StreamOptions::default()).unwrap();
    let gpu = e.gpu();
    let check = |s: &mut Stream, t0: f32| {
        for (i, t) in [t0, t0 + 1.0, t0 + 2.0].iter().enumerate() {
            write_in(&e, s, i, &frames, &scene(*t, &[10.0]));
            s.push(gpu, i, (t0 + i as f32) as f64 * 33.0).unwrap();
        }
        assert_eq!(s.generate(gpu, 0.5, 0).unwrap(), flyhigh_engine::stream::Generated::Written);
        let got = picture(&frames, &read_out(&e, s.output_texture(0), 8));
        let (cx, cy) = ((40.0 + 6.3 * (t0 + 1.5)) as u32, (60.0 + 1.7 * (t0 + 1.5)) as u32);
        let top = (0..9).map(|k| got[((cy + k / 3 - 1) * W + cx + k % 3 - 1) as usize]).fold(0.0, f32::max);
        let r = s.report();
        eprintln!("{}: the 10x disc peaks at {top:.3} in the in-between", r.model);
        assert!((top - 10.0).abs() <= 0.5, "{}: the 10x disc peaks at {top}", r.model);
        assert_eq!(r.frames.map(|f| f.format), Some(FrameFormat::Rgba16Float), "{}", r.model);
    };
    assert_eq!(s.report().model_index, 0);
    check(&mut s, 0.0);
    while s.report().model_index == 0 {
        assert!(s.precise_probe(gpu).unwrap().is_some());
        s.precise_settle(gpu, 9.0).unwrap();
    }
    assert_eq!(s.report().model, "FlyHighFG2s", "the next model");
    check(&mut s, 4.0);
}

#[test]
#[ignore]
fn the_exact_held_test_compares_the_frames_the_host_gave() {
    use flyhigh_engine::stream::classify::HeldTest;
    use flyhigh_engine::stream::IntervalKind;
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let gpu = e.gpu();
    // a capture host: every pixel compared, a repeat only when nothing changed
    let exact = HeldTest { region: None, exact: Some(0) };
    for frames in [hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0), hdr(FrameFormat::Rgb10a2, Encoding::Pq, 0.0)] {
        let o = SessionOptions { fast_render: true, linear_t: true, frames, ..SessionOptions::new(W, H) };
        let mut s = Stream::open(&e, &m, &o, &StreamOptions::default()).unwrap();
        s.set_held_test(exact).unwrap();
        let first = scene(0.0, &[20.0]);
        // only past `headroom`, where the 8-bit view is white in both: the view is the same, the frame is not
        let mut brighter = first.clone();
        for l in brighter.iter_mut().filter(|l| **l > 16.0) {
            *l = 30.0;
        }
        write_in(&e, &s, 0, &frames, &first);
        s.push(gpu, 0, 0.0).unwrap();
        let kind = |s: &mut Stream, slot: usize, p: &Picture| {
            write_in(&e, s, slot, &frames, p);
            s.classify(gpu, 0, slot).expect("a classifier").block(gpu).unwrap().kind
        };
        assert_eq!(kind(&mut s, 1, &first), IntervalKind::Hold, "{frames:?}: the same frame again is a repeat");
        assert_ne!(kind(&mut s, 2, &brighter), IntervalKind::Hold, "{frames:?}: a change only HDR values show is new");
    }
}

#[test]
#[ignore]
fn the_estimate_counts_the_views_and_converted_frames() {
    // the same kernels for both, and a first stream that takes what an engine allocates once
    let Ok(e) = Engine::new(&EngineOptions { autotune: false, ..EngineOptions::default() }) else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let so = StreamOptions::default();
    let fast = SessionOptions { fast_render: true, linear_t: true, ..SessionOptions::new(W, H) };
    e.estimate(&m, &SessionOptions { precise_budget_ms: 5.0, ..fast.clone() }, &so).unwrap();
    let sdr = e.estimate(&m, &fast, &so).unwrap().bytes;
    let frames = hdr(FrameFormat::Rgba16Float, Encoding::Linear, 0.0);
    let got = e.estimate(&m, &SessionOptions { frames, ..fast }, &so).unwrap().bytes;
    // every slot 4 bytes a pixel more, every input slot its view (4) and its converted frame (8)
    let px = u64::from(W * H);
    let want = sdr + u64::from(so.inputs + so.outputs) * 4 * px + u64::from(so.inputs) * 12 * px;
    eprintln!("rgba8 {sdr} bytes, scRGB {got}, {want} expected");
    assert!(got >= want && got < want + 65536, "{got} bytes, {want} expected");
}

/// A list of rows alike `row` lines high (a rule, the same mark, blocks of text), scrolled by `offset` lines.
fn list(w: u32, h: u32, row: u32, offset: u32) -> Picture {
    let u = row / 12;
    let mut v = Vec::with_capacity((w * h) as usize);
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
            v.push(srgb_lin(if ink { 30.0 } else { 230.0 } / 255.0));
        }
    }
    v
}

/// FH_Crosswind on PQ frames reads each frame's 8-bit view, as the network does: rows of 48 lines scrolled 80
/// a frame, which alias on the network's reduced picture, come out in place.
#[test]
#[ignore]
fn fh_crosswind_repairs_a_scrolled_list_in_hdr_frames() {
    let Some(e) = engine() else { return };
    let m = Model::from_dir(&model_dir()).unwrap();
    let (w, h, row, step) = (1920, 1080, 48, 80);
    let frames = hdr(FrameFormat::Rgba16Float, Encoding::Pq, 0.0);
    // a small network keeps the test short on a software device
    let o = SessionOptions {
        internal: Internal::Size(256, 128),
        fast_render: true,
        linear_t: true,
        crosswind: true,
        vernier: false,
        frames,
        ..SessionOptions::new(w, h)
    };
    let mut s = Session::new(&e, &m, &o).unwrap();
    assert!(s.report().crosswind);
    let (ia, ib, out) = (s.add_input(), s.add_input(), s.add_output());
    s.write_rgba(ia, &texels(&frames, &list(w, h, row, 0))).unwrap();
    s.write_rgba(ib, &texels(&frames, &list(w, h, row, step))).unwrap();
    s.generate(ia, ib, 0.5, out).unwrap();
    let got = levels(&picture(&frames, &s.read_rgba(out).unwrap().block(e.gpu()).unwrap()));
    let truth = levels(&list(w, h, row, step / 2));
    let off = got.iter().zip(&truth).map(|(a, b)| (a - b).abs()).sum::<f32>() / got.len() as f32;
    // some 25 levels where the rows slide; a software device's PQ round trip leaves a level or two
    assert!(off < 3.0, "the middle of the list is off by {off:.2} levels");
}
