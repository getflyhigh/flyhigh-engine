// The Core and the Stream over C; the tests that need a GPU are ignored by default.
use flyhigh::{
    fh_engine_create, fh_engine_destroy, fh_engine_estimate_ladder, fh_engine_info, fh_engine_options_default,
    fh_generator_create, fh_generator_destroy, fh_generator_pop, fh_generator_push, fh_generator_set_time,
    fh_model_destroy, fh_model_from_bytes, fh_model_info, fh_model_load, fh_options_init, fh_pacer_create,
    fh_pacer_destroy, fh_pacer_report_json, fh_pacer_source_frame, fh_session_add_input, fh_session_add_output,
    fh_session_create, fh_session_destroy, fh_session_mid, fh_session_options_default, fh_session_pair,
    fh_session_read_rgba, fh_session_report_json, fh_session_write_rgba, fh_stream_add_output, fh_stream_classified,
    fh_stream_classify, fh_stream_classify_begin, fh_stream_create, fh_stream_create_ladder, fh_stream_destroy,
    fh_stream_generate, fh_stream_next_input, fh_stream_options_default, fh_stream_push, fh_stream_push_idle,
    fh_stream_read_rgba, fh_stream_remove_input, fh_stream_remove_output, fh_stream_report_json,
    fh_stream_set_held_test, fh_stream_set_warp_options, fh_stream_write_rgba, fh_warp_options_init, FhClassification,
    FhCosts, FhOptions, FhPush, FhSessionOptions, FhSourceFrame, FhStreamOptions, FhWarpOptions,
};
use flyhigh_engine::stream::{HeldFrames, Mode, SceneCut, StreamOptions};
use flyhigh_engine::{
    Anchor, Blend, Contrail, Encoding, FrameFormat, Frames, Internal, PreciseMotion, RenderSampling, SessionOptions,
    StaticProtection,
};
use std::ffi::{c_char, CStr, CString};

const W: u32 = 256;
const H: u32 = 192;

fn last_error() -> String {
    unsafe { CStr::from_ptr(flyhigh::fh_last_error()) }.to_string_lossy().to_string()
}

#[test]
fn session_options_round_trip_through_the_c_struct() {
    let d = fh_session_options_default(1920, 1080);
    assert_eq!((d.width, d.height, d.internal_w, d.internal_h, d.k, d.repair, d.render), (1920, 1080, 0, 0, 0, 0, 0));
    assert_eq!(unsafe { d.to_rust() }.unwrap(), SessionOptions::new(1920, 1080));
    for o in [
        SessionOptions { internal: Internal::Frame, k: 2, ..SessionOptions::new(640, 480) },
        SessionOptions {
            internal: Internal::Size(428, 240),
            render: RenderSampling::Bicubic,
            ..SessionOptions::new(1280, 720)
        },
        SessionOptions {
            static_protection: Some(StaticProtection { frames: 12, tolerance: 6, cell: 2, anchor: Anchor::Contours }),
            fast_render: true,
            linear_t: true,
            keep_maps: true,
            ..SessionOptions::new(1920, 1080)
        },
        SessionOptions {
            protection_mask: true,
            nearest_source: true,
            precise_motion: PreciseMotion::On,
            ..SessionOptions::new(2560, 1440)
        },
        SessionOptions {
            precise_motion: PreciseMotion::Auto,
            precise_budget_ms: 2.5,
            precise_iterations: 2,
            refine: false,
            ..SessionOptions::new(1920, 1080)
        },
        SessionOptions { blend: Blend::Soft, pin: false, contrail: Contrail::Off, ..SessionOptions::new(1920, 1080) },
        SessionOptions { blend: Blend::Decisive, contrail: Contrail::On, ..SessionOptions::new(1280, 720) },
        SessionOptions {
            fast_render: true,
            frames: Frames { format: FrameFormat::Rgb10a2, encoding: Encoding::Pq, sdr_white: 250.0, headroom: 4.0 },
            ..SessionOptions::new(3840, 2160)
        },
        SessionOptions { fast_render: true, linear_t: true, crosswind: true, ..SessionOptions::new(1920, 1080) },
        SessionOptions { fast_render: true, linear_t: true, vernier: true, ..SessionOptions::new(3840, 2160) },
    ] {
        assert_eq!(unsafe { FhSessionOptions::from_rust(&o).to_rust() }.unwrap(), o);
    }
    let bad = FhSessionOptions { k: 7, ..fh_session_options_default(W, H) };
    assert!(unsafe { bad.to_rust() }.unwrap_err().contains("k"));
    let bad = FhSessionOptions { frame_format: 3, ..fh_session_options_default(W, H) };
    assert!(unsafe { bad.to_rust() }.unwrap_err().contains("frame_format"));
    let bad = FhSessionOptions { frame_format: 1, encoding: 1, ..fh_session_options_default(W, H) };
    assert!(unsafe { bad.to_rust() }.unwrap_err().contains("fast_render"), "HDR frames need the fast render");
}

#[test]
fn stream_options_round_trip_through_the_c_struct() {
    let d = fh_stream_options_default();
    assert_eq!((d.mode, d.cadence, d.held_frames, d.inputs, d.outputs), (0, 0, 0, 4, 4));
    assert!((d.scene_cut - 0.06).abs() < 1e-6);
    assert_eq!(d.to_rust().unwrap(), StreamOptions::default());
    let o = StreamOptions {
        mode: Mode::Video,
        cadence: true,
        scene_cut: None,
        held_frames: Some(HeldFrames::default()),
        inputs: 6,
        outputs: 3,
    };
    assert_eq!(FhStreamOptions::from_rust(&o).to_rust().unwrap(), o);
    let custom = StreamOptions { scene_cut: Some(SceneCut { threshold: 0.2 }), ..StreamOptions::default() };
    let back = FhStreamOptions::from_rust(&custom).to_rust().unwrap();
    assert!((back.scene_cut.unwrap().threshold - 0.2).abs() < 1e-6);
    assert!(FhStreamOptions { mode: 5, ..fh_stream_options_default() }.to_rust().is_err());
}

fn frame(dx: f32) -> Vec<u8> {
    let mut v = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let u = (x as f32 - dx) * 0.07;
            let w = y as f32 * 0.05;
            let o = ((y * W + x) * 4) as usize;
            v[o] = (128.0 + 100.0 * u.sin()) as u8;
            v[o + 1] = (128.0 + 100.0 * (u * 0.7 + w).cos()) as u8;
            v[o + 2] = (128.0 + 90.0 * (u + w).sin()) as u8;
            v[o + 3] = 255;
        }
    }
    v
}

fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.len() as f64
}

fn assert_inbetween(got: &[u8]) {
    let (f0, f1, mid) = (frame(0.0), frame(8.0), frame(4.0));
    let (to_mid, to_f0, to_f1) = (mae(got, &mid), mae(got, &f0), mae(got, &f1));
    eprintln!("MAE to the true middle {to_mid:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}");
    assert!(to_mid < to_f0 && to_mid < to_f1 && to_mid < 6.0, "the in-between lies between its neighbours");
}

#[test]
#[ignore]
fn a_c_host_generates_an_inbetween_through_the_core_and_the_stream() {
    let o = fh_engine_options_default();
    let e = unsafe { fh_engine_create(&o) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return;
    }
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
    let mut json = vec![0u8; 4096];
    let n = unsafe { fh_engine_info(e, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0, "{}", last_error());
    eprintln!("{}", std::str::from_utf8(&json[..n as usize]).unwrap());
    let n = unsafe { fh_model_info(m, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0 && std::str::from_utf8(&json[..n as usize]).unwrap().contains("\"graph_ops\""));

    let so = fh_session_options_default(W, H);
    let s = unsafe { fh_session_create(e, m, &so) };
    assert!(!s.is_null(), "{}", last_error());
    let (a, b, out) = unsafe { (fh_session_add_input(s), fh_session_add_input(s), fh_session_add_output(s)) };
    assert_eq!((a, b, out), (0, 1, 0));
    let (f0, f1) = (frame(0.0), frame(8.0));
    assert_eq!(unsafe { fh_session_write_rgba(s, 0, f0.as_ptr(), f0.len()) }, 0);
    assert_eq!(unsafe { fh_session_write_rgba(s, 1, f1.as_ptr(), f1.len()) }, 0);
    assert_eq!(unsafe { fh_session_pair(s, 0, 1) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_session_mid(s, 0.5, 0) }, 0, "{}", last_error());
    let mut got = vec![0u8; (W * H * 4) as usize];
    let n = unsafe { fh_session_read_rgba(s, 0, got.as_mut_ptr(), got.len()) };
    assert_eq!(n as usize, got.len(), "{}", last_error());
    assert_inbetween(&got);
    assert!(unsafe { fh_session_mid(s, 0.5, 9) } < 0 && last_error().contains("bad output slot"));
    let n = unsafe { fh_session_report_json(s, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0 && std::str::from_utf8(&json[..n as usize]).unwrap().contains("\"pair_steps\""));
    let left_out = r#""dropped":[{"option":"blend","needs":["fast_render"]}"#;
    assert!(std::str::from_utf8(&json[..n as usize]).unwrap().contains(left_out), "the exact render names FH_V1");
    unsafe { fh_session_destroy(s) };

    let sto = fh_stream_options_default();
    let st = unsafe { fh_stream_create(e, m, &so, &sto) };
    assert!(!st.is_null(), "{}", last_error());
    let mut wo = unsafe { std::mem::zeroed::<FhWarpOptions>() };
    assert_eq!(unsafe { fh_warp_options_init(&mut wo, std::mem::size_of::<FhWarpOptions>()) }, 0);
    wo.reserved = 1;
    assert_eq!(unsafe { fh_stream_set_warp_options(st, e, &wo) }, -1);
    assert!(last_error().contains("reserved"), "{}", last_error());
    wo.reserved = 0;
    assert_eq!(unsafe { fh_stream_set_warp_options(st, e, &wo) }, 0, "{}", last_error());
    let s0 = unsafe { fh_stream_next_input(st, std::ptr::null(), 0) };
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, s0 as u32, f0.as_ptr(), f0.len()) }, 0, "{}", last_error());
    let mut push = FhPush { ready: 0, base_slot: 0, stats_pending: 0, start_pts: 0.0, end_pts: 0.0 };
    assert_eq!(unsafe { fh_stream_push(st, e, s0 as u32, 0.0, &mut push) }, 0, "{}", last_error());
    assert_eq!(push.ready, 0, "one frame is no interval");
    let s1 = unsafe { fh_stream_next_input(st, &[s0 as u32] as *const u32, 1) };
    assert!(s1 >= 0 && s1 != s0);
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, s1 as u32, f1.as_ptr(), f1.len()) }, 0);
    let mut c = FhClassification { kind: 9, mean: 0.0, max: 0.0, black: 0, motion: 0.0 };
    assert_eq!(unsafe { fh_stream_classify(st, e, s0 as u32, s1 as u32, &mut c) }, 1, "{}", last_error());
    assert!(c.mean > 0.08, "an 8 px shift of the soft pattern is over the cut threshold: {c:?}");
    assert_eq!(c.kind, 0, "and still motion: {c:?}");
    assert_eq!(unsafe { fh_stream_push(st, e, s1 as u32, 41.7, &mut push) }, 0, "{}", last_error());
    assert_eq!((push.ready, push.base_slot, push.start_pts, push.end_pts), (1, s0, 0.0, 41.7));
    assert_eq!(unsafe { fh_stream_generate(st, e, 0.0, 0) }, 0, "the source frame is enough at t 0");
    assert_eq!(unsafe { fh_stream_generate(st, e, 0.5, 0) }, 1, "{}", last_error());
    let n = unsafe { fh_stream_read_rgba(st, e, 0, got.as_mut_ptr(), got.len()) };
    assert_eq!(n as usize, got.len(), "{}", last_error());
    assert_inbetween(&got);
    let s2 = unsafe { fh_stream_next_input(st, &[s0 as u32, s1 as u32] as *const u32, 2) };
    assert!(s2 >= 0 && s2 != s0 && s2 != s1);
    let all = [0u32, 1, 2, 3];
    assert_eq!(unsafe { fh_stream_next_input(st, all.as_ptr(), all.len()) }, -1);
    assert!(last_error().contains("add inputs"), "{}", last_error());
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, s2 as u32, f0.as_ptr(), f0.len()) }, 0);
    assert_eq!(unsafe { fh_stream_push_idle(st, e, s2 as u32, 83.4, &mut push) }, 0, "{}", last_error());
    assert_eq!(push.ready, 0);
    assert_eq!(unsafe { fh_stream_generate(st, e, 0.5, 0) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_stream_remove_input(st, e, s1 as u32) }, -1, "the stream still reads it");
    assert!(last_error().contains("still reads"), "{}", last_error());
    let spare = (0..4u32).find(|&i| ![s0, s1, s2].contains(&(i as i32))).unwrap();
    assert_eq!(unsafe { fh_stream_remove_input(st, e, spare) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_stream_write_rgba(st, e, spare, f0.as_ptr(), f0.len()) }, -1, "a removed slot is no slot");
    assert_eq!(unsafe { fh_stream_remove_output(st, e, 0) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_stream_read_rgba(st, e, 0, got.as_mut_ptr(), got.len()) }, -1);
    assert_eq!(unsafe { fh_stream_add_output(st, e) }, 0, "the next output takes the removed index");
    let ladder = [m as *const _, m as *const _];
    let lst = unsafe { fh_stream_create_ladder(e, ladder.as_ptr(), ladder.len(), &so, &sto) };
    assert!(!lst.is_null(), "{}", last_error());
    let n = unsafe { fh_stream_report_json(lst, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0 && std::str::from_utf8(&json[..n as usize]).unwrap().contains("\"model_index\":0"));
    unsafe { fh_stream_destroy(lst) };
    assert!(unsafe { fh_stream_create_ladder(e, ladder.as_ptr(), 0, &so, &sto) }.is_null());
    assert!(last_error().contains("no model"), "{}", last_error());
    let mut costs = FhCosts { pair_ms: 0.0, mid_ms: 0.0, bytes: 0 };
    let est = unsafe { fh_engine_estimate_ladder(e, ladder.as_ptr(), ladder.len(), &so, &sto, &mut costs) };
    assert_eq!(est, 0, "{}", last_error());
    assert!(costs.bytes > 0 && costs.pair_ms.is_nan(), "{costs:?}");
    assert_eq!(unsafe { fh_engine_estimate_ladder(e, ladder.as_ptr(), 0, &so, &sto, &mut costs) }, -1);
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

fn json_field(json: &[u8], n: i32, key: &str) -> f64 {
    let v: serde_json::Value = serde_json::from_slice(&json[..n as usize]).unwrap();
    let path: Vec<&str> = key.split('.').collect();
    path.iter().fold(&v, |v, k| &v[*k]).as_f64().unwrap_or_else(|| panic!("{key} in the report"))
}

#[test]
#[ignore]
fn a_capture_host_drops_repeats_and_the_pacer_counts_unique_frames_over_c() {
    capture_host(true);
}

#[test]
#[ignore]
fn a_capture_host_that_never_waits_drops_repeats_over_c() {
    capture_host(false);
}

// `waiting`: fh_stream_classify; else fh_stream_classify_begin and fh_stream_classified asked until the answer is back
fn capture_host(waiting: bool) {
    let o = fh_engine_options_default();
    let e = unsafe { fh_engine_create(&o) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return;
    }
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
    let (so, sto) = (fh_session_options_default(W, H), fh_stream_options_default());
    let st = unsafe { fh_stream_create(e, m, &so, &sto) };
    assert!(!st.is_null(), "{}", last_error());
    assert_eq!(unsafe { fh_stream_set_held_test(st, 0, 0, 0, 0, 256) }, -1);
    assert!(last_error().contains("noise level"), "{}", last_error());
    assert_eq!(unsafe { fh_stream_set_held_test(st, 0, 0, 0, 0, 0) }, 0, "{}", last_error());
    // a 60 fps game captured at 240 Hz: every fourth capture is new
    let (pacer_drop, pacer_hold) = unsafe { (fh_pacer_create(std::ptr::null()), fh_pacer_create(std::ptr::null())) };
    let mut push = FhPush { ready: 0, base_slot: 0, stats_pending: 0, start_pts: 0.0, end_pts: 0.0 };
    let mut c = FhClassification { kind: 9, mean: 0.0, max: 0.0, black: 0, motion: 0.0 };
    let (mut accepted, mut repeats) = (-1, 0);
    for k in 0..48u32 {
        let pts = k as f64 * 1000.0 / 240.0;
        let capture = frame((k / 4) as f32 * 2.0);
        let in_use = [accepted.max(0) as u32];
        let slot = unsafe { fh_stream_next_input(st, in_use.as_ptr(), (accepted >= 0) as usize) };
        assert!(slot >= 0, "{}", last_error());
        assert_eq!(unsafe { fh_stream_write_rgba(st, e, slot as u32, capture.as_ptr(), capture.len()) }, 0);
        let kind = if accepted < 0 {
            0
        } else if waiting {
            assert_eq!(unsafe { fh_stream_classify(st, e, accepted as u32, slot as u32, &mut c) }, 1);
            c.kind
        } else {
            assert_eq!(unsafe { fh_stream_classify_begin(st, e, accepted as u32, slot as u32) }, 1);
            let back = loop {
                match unsafe { fh_stream_classified(st, e, &mut c) } {
                    0 => std::thread::yield_now(),
                    r => break r,
                }
            };
            assert_eq!(back, 1, "{}", last_error());
            c.kind
        };
        assert_eq!(kind, if k % 4 == 0 { 0 } else { 2 }, "capture {k}: {c:?}");
        let source =
            |kind| FhSourceFrame { id: slot as u32, pts_ms: pts, kind, has_motion: 0, motion: 0.0, skipped: 0 };
        assert!(unsafe { fh_pacer_source_frame(pacer_hold, pts, &source(kind)) } >= 0);
        if kind == 2 {
            repeats += 1;
            continue;
        }
        assert!(unsafe { fh_pacer_source_frame(pacer_drop, pts, &source(0)) } >= 0);
        assert_eq!(unsafe { fh_stream_push(st, e, slot as u32, pts, &mut push) }, 0, "{}", last_error());
        accepted = slot;
    }
    assert_eq!(repeats, 36);
    let mut json = vec![0u8; 1 << 16];
    let n = unsafe { fh_stream_report_json(st, json.as_mut_ptr() as *mut c_char, json.len()) };
    assert!(n > 0, "{}", last_error());
    assert_eq!(json_field(&json, n, "counters.pairs"), 11.0, "a pair for each new frame after the first only");
    let timeless = FhSourceFrame { id: 0, pts_ms: 0.0, kind: 0, has_motion: 0, motion: 0.0, skipped: 0 };
    assert_eq!(unsafe { fh_pacer_source_frame(pacer_drop, f64::NAN, &timeless) }, -1, "a time that is not a number");
    for p in [pacer_drop, pacer_hold] {
        let n = unsafe { fh_pacer_report_json(p, json.as_mut_ptr() as *mut c_char, json.len()) };
        assert!(n > 0, "{}", last_error());
        let unique = json_field(&json, n, "unique_interval_ms");
        eprintln!("unique interval {unique:.2} ms");
        assert!((unique - 1000.0 / 60.0).abs() < 1.7, "the source's own rate: {unique:.2} ms");
        unsafe { fh_pacer_destroy(p) };
    }
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

#[test]
#[ignore]
fn a_c_generator_takes_the_times_of_its_frames() {
    assert_eq!(unsafe { fh_generator_set_time(std::ptr::null_mut(), 0.0) }, -1);
    let e = unsafe { fh_engine_create(&fh_engine_options_default()) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return;
    }
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/flyhighfg2s")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
    let mut o = unsafe { std::mem::zeroed::<FhOptions>() };
    assert_eq!(unsafe { fh_options_init(&mut o, std::mem::size_of::<FhOptions>(), W, H) }, 0);
    (o.fast_render, o.linear_t, o.contrail) = (1, 1, 1);
    let textured = |pan: f32| -> Vec<u8> {
        let pixel = |i: u32| {
            let (u, y) = ((i % W) as f32 + pan, (i / W) as f32);
            let g =
                128.0 + 60.0 * (u * 0.05).sin() + 30.0 * (y * 0.04).cos() + 40.0 * (u * 0.9).sin() * (y * 0.7).cos();
            [g as u8, g as u8, 255 - g as u8, 255]
        };
        (0..W * H).flat_map(pixel).collect()
    };
    // the last in-between of a pan whose steps go 8, 8, 8 and 16 px
    let last = |times: Option<[f64; 5]>| {
        let g = unsafe { fh_generator_create(e, m, &o) };
        assert!(!g.is_null(), "{}", last_error());
        let mut got = vec![0u8; (W * H * 4) as usize];
        let mut mid = Vec::new();
        for (i, pan) in [0.0, 8.0, 16.0, 24.0, 40.0].into_iter().enumerate() {
            if let Some(t) = times {
                assert_eq!(unsafe { fh_generator_set_time(g, t[i]) }, 0, "{}", last_error());
            }
            let f = textured(pan);
            assert!(unsafe { fh_generator_push(g, f.as_ptr(), f.len(), 2) } > 0, "{}", last_error());
            let (mut phase, mut real) = (0f32, 0i32);
            while unsafe { fh_generator_pop(g, got.as_mut_ptr(), got.len(), &mut phase, &mut real) } == 1 {
                if real == 0 {
                    mid.clone_from(&got);
                }
            }
        }
        unsafe { fh_generator_destroy(g) };
        mid
    };
    let untold = last(None);
    assert!(untold == last(Some([0.0, 16.0, 32.0, 48.0, 64.0])), "even times are no times");
    assert!(untold != last(Some([0.0, 8.0, 16.0, 24.0, 40.0])), "the times of a steady pan change its path");
    unsafe {
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

#[test]
#[ignore]
fn a_c_generator_takes_the_realtime_options_and_refuses_unknown_ones() {
    let e = unsafe { fh_engine_create(&fh_engine_options_default()) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return;
    }
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models/flyhighfg2s")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
    let mut o = unsafe { std::mem::zeroed::<FhOptions>() };
    assert_eq!(unsafe { fh_options_init(&mut o, std::mem::size_of::<FhOptions>(), W, H) }, 0);
    assert_eq!((o.blend, o.skip_pin, o.contrail), (0, 0, 0));
    for (field, value, message) in [(0, 7, "unknown blend 7"), (2, 9, "unknown contrail 9")] {
        let mut bad = o;
        *[&mut bad.blend, &mut bad.skip_pin, &mut bad.contrail][field] = value;
        assert!(unsafe { fh_generator_create(e, m, &bad) }.is_null());
        assert!(last_error().contains(message), "{}", last_error());
    }
    let mut mids = Vec::new();
    for (blend, contrail) in [(0, 0), (2, 2)] {
        let o = FhOptions { blend, skip_pin: 1, contrail, fast_render: 1, ..o };
        let g = unsafe { fh_generator_create(e, m, &o) };
        assert!(!g.is_null(), "{}", last_error());
        let (f0, f1) = (frame(0.0), frame(8.0));
        assert_eq!(unsafe { fh_generator_push(g, f0.as_ptr(), f0.len(), 2) }, 1, "{}", last_error());
        let mut got = vec![0u8; (W * H * 4) as usize];
        let (mut phase, mut real) = (0f32, 0i32);
        assert_eq!(unsafe { fh_generator_pop(g, got.as_mut_ptr(), got.len(), &mut phase, &mut real) }, 1);
        assert_eq!(unsafe { fh_generator_push(g, f1.as_ptr(), f1.len(), 2) }, 2, "{}", last_error());
        assert_eq!(unsafe { fh_generator_pop(g, got.as_mut_ptr(), got.len(), &mut phase, &mut real) }, 1);
        assert_eq!((phase, real), (0.5, 0));
        assert_inbetween(&got);
        mids.push(got);
        unsafe { fh_generator_destroy(g) };
    }
    assert!(mae(&mids[0], &mids[1]) > 0.0, "soft blend without FH_Contrail is another render than the defaults");
    unsafe {
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

#[test]
fn a_malformed_model_is_an_error_message_over_c() {
    let graph = br#"{"ops": [{"op": "conv", "in": ["a"], "out": ["b"], "w": ["w0"]}]}"#;
    let manifest = br#"{"tensors": {"w0": {"shape": [2, "3"], "offset": 0}}}"#;
    let weights = [0u8; 64];
    let m = unsafe {
        fh_model_from_bytes(
            graph.as_ptr(),
            graph.len(),
            manifest.as_ptr(),
            manifest.len(),
            weights.as_ptr(),
            weights.len(),
        )
    };
    assert!(m.is_null());
    assert!(last_error().contains("tensor w0"), "{}", last_error());
}

#[test]
fn an_unknown_option_value_is_refused_not_replaced() {
    let o = flyhigh::FhEngineOptions { precision: 7, ..fh_engine_options_default() };
    assert!(unsafe { fh_engine_create(&o) }.is_null());
    assert!(last_error().contains("precision 7"), "{}", last_error());
}

#[test]
fn a_missing_model_directory_is_an_error() {
    let missing = CString::new("no such model directory").unwrap();
    assert!(unsafe { fh_model_load(missing.as_ptr()) }.is_null());
    assert!(!last_error().is_empty());
}

#[test]
fn a_panic_inside_a_call_becomes_an_error_not_an_abort() {
    let r = flyhigh::guard(-1, || -> i32 { panic!("boom") });
    assert_eq!(r, -1);
    assert!(last_error().contains("boom"), "{}", last_error());
}

#[test]
fn vulkan_interop_calls_check_their_arguments_over_c() {
    assert_eq!(flyhigh::fh_vk_row_pitch(1), 256);
    assert_eq!(flyhigh::fh_vk_row_pitch(1920), 7680);
    assert_eq!(flyhigh::fh_vk_row_pitch(1366), 5632);
    let memory = flyhigh::FhVkMemory { handle: 0, allocation_size: 0, memory_type_index: 0 };
    assert!(unsafe { flyhigh::fh_vk_buffer_import(std::ptr::null(), &memory, 1024) }.is_null());
    assert!(last_error().contains("null"), "{}", last_error());
    assert!(unsafe { flyhigh::fh_vk_semaphore_import(std::ptr::null(), 0, 1) }.is_null());
    assert_eq!(unsafe { flyhigh::fh_engine_vulkan_interop(std::ptr::null(), std::ptr::null_mut()) }, -1);
    assert_eq!(unsafe { flyhigh::fh_vk_signal(std::ptr::null(), std::ptr::null(), 1) }, -1);
    unsafe {
        flyhigh::fh_vk_buffer_destroy(std::ptr::null_mut());
        flyhigh::fh_vk_semaphore_destroy(std::ptr::null_mut());
    }
}
