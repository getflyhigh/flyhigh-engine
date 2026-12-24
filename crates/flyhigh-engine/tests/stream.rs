use flyhigh_engine::api::Engine;
use flyhigh_engine::gen_tex::TexOptions;
use flyhigh_engine::gpu::readback::Readback;
use flyhigh_engine::stream::classify::{Before, Classification, HeldTest, Movement, Thresholds, GRID};
use flyhigh_engine::stream::{Classifier, Generated, HeldFrames, IntervalKind, Mode, Stream, StreamOptions};
use std::path::PathBuf;

const W: u32 = 256;
const H: u32 = 192;

#[test]
fn classification_thresholds_are_pure() {
    let th = Thresholds {
        cut_mean: Some(0.08),
        hold_mean: Some(0.0033),
        hold_max: 0.06,
        step_after_hold: true,
        burst: true,
    };
    let cells = GRID.0 * GRID.1;
    let identical = Classification::from_stats(0, 0, cells, &th);
    assert_eq!((identical.kind, identical.black), (IntervalKind::Hold, true));
    let cut = Classification::from_stats(cells * 765 / 5, 765, cells, &th);
    assert_eq!(cut.kind, IntervalKind::Cut, "a mean difference of 0.2 is a cut");
    let motion = Classification::from_stats(cells * 20, 400, cells, &th);
    assert_eq!(motion.kind, IntervalKind::Motion);
    assert!((motion.motion - 20.0).abs() < 0.01, "the Pacer's motion units are the mean cell difference");
    let noise = Classification::from_stats(cells, 30, cells, &th);
    assert_eq!(noise.kind, IntervalKind::Hold, "codec noise on a held frame stays a hold");
    let off = Thresholds { cut_mean: None, hold_mean: None, hold_max: 0.0, step_after_hold: false, burst: false };
    assert_eq!(Classification::from_stats(cells * 765, 765, cells, &off).kind, IntervalKind::Motion);
    // a cut: textured tiles found nowhere in the other frame, scattered all over, and out of line with earlier pairs
    let moved = |lost, astray| Movement {
        lost,
        astray,
        textured: 1.0,
        lost_textured: lost,
        astray_textured: astray,
        tile_luma: 80,
        gained: 12.0,
        darkened: 10.0,
    };
    let none = Before::default();
    let action = none.then(&cut, &moved(0.2, 0.3));
    assert_eq!(
        cut.with_movement(&moved(0.2, 0.3), &none, &th).kind,
        IntervalKind::Motion,
        "action out of a still shot"
    );
    assert_eq!(cut.with_movement(&moved(0.7, 0.3), &action, &th).kind, IntervalKind::Motion, "a fast zoom");
    assert_eq!(cut.with_movement(&moved(0.2, 0.6), &action, &th).kind, IntervalKind::Motion, "a turning background");
    assert_eq!(cut.with_movement(&moved(0.6, 0.65), &action, &th).kind, IntervalKind::Cut, "a cut in the action");
    assert_eq!(cut.with_movement(&moved(0.5, 0.35), &none, &th).kind, IntervalKind::Cut, "a cut out of a still shot");
    assert_eq!(cut.with_movement(&moved(0.5, 0.35), &action, &th).kind, IntervalKind::Motion, "the same, mid action");
    let later = (0..3).fold(action, |b, _| b.then(&motion, &moved(0.0, 0.0)));
    assert_eq!(cut.with_movement(&moved(0.5, 0.35), &later, &th).kind, IntervalKind::Cut, "the action is over");
    // two figures on black: the black tiles are found anywhere and do not count
    let on_black = Movement {
        lost: 0.1,
        astray: 0.05,
        textured: 0.1,
        lost_textured: 1.0,
        astray_textured: 0.5,
        ..moved(0.0, 0.0)
    };
    assert_eq!(cut.with_movement(&on_black, &action, &th).kind, IntervalKind::Cut);
    assert_eq!(cut.with_movement(&on_black, &action, &th).lost, 1.0, "the shares reported are those of textured tiles");
    assert_eq!(motion.with_movement(&moved(0.6, 0.65), &none, &th).kind, IntervalKind::Motion);
    assert_eq!(noise.with_movement(&moved(0.0, 0.0), &none, &th).kind, IntervalKind::Hold);
    // a flash goes one way and is found nowhere; a bright shape that moves darkens what it left
    let step = Classification::from_stats(cells * 765 / 20, 400, cells, &th);
    let flash = Movement { lost: 0.2, tile_luma: 64, gained: 12.0, ..Movement::default() };
    let clear = Movement { gained: 0.0, darkened: 12.0, ..flash };
    assert_eq!(step.kind, IntervalKind::Motion, "a mean difference of 0.05 is under the cut threshold");
    let onset = step.with_movement(&flash, &none, &th);
    assert_eq!(onset.kind, IntervalKind::Cut);
    let lit = none.then(&onset, &flash);
    assert_eq!(step.with_movement(&clear, &lit, &th).kind, IntervalKind::Cut, "the frame after the flash");
    assert_eq!(
        step.with_movement(&flash, &none.then(&step, &moved(0.2, 0.2)), &th).kind,
        IntervalKind::Cut,
        "in a pan"
    );
    assert_eq!(step.with_movement(&flash, &lit, &th).kind, IntervalKind::Motion, "the next step of a fade");
    assert_eq!(cut.with_movement(&Movement { lost: 1.0, ..flash }, &lit, &th).kind, IntervalKind::Cut, "far brighter");
    assert_eq!(step.with_movement(&Movement { darkened: 4.0, ..flash }, &none, &th).kind, IntervalKind::Motion);
    assert_eq!(step.with_movement(&Movement { lost: 0.1, ..flash }, &none, &th).kind, IntervalKind::Motion);
    assert_eq!(step.with_movement(&Movement { tile_luma: 16, ..flash }, &none, &th).kind, IntervalKind::Motion);
    assert_eq!(step.with_movement(&flash, &none, &off).kind, IntervalKind::Motion);
    // lightning redrawn in every frame looks like a cut every other pair: after two such pairs the shot is a burst
    let bolt = moved(0.7, 0.6);
    let first = cut.with_movement(&bolt, &none, &th);
    assert_eq!(first.kind, IntervalKind::Cut, "the first is a cut");
    let one = none.then(&first, &bolt).then(&motion, &moved(0.1, 0.1));
    let second = cut.with_movement(&bolt, &one, &th);
    assert_eq!(second.kind, IntervalKind::Cut, "a second is too");
    let burst = one.then(&second, &bolt);
    let third = cut.with_movement(&bolt, &burst, &th);
    assert_eq!(third.kind, IntervalKind::Motion, "then the shot is smoothed throughout");
    assert!(third.sudden, "and still counts towards the burst");
    let realtime = Thresholds { burst: false, ..th };
    assert_eq!(cut.with_movement(&bolt, &burst, &realtime).kind, IntervalKind::Cut, "realtime capture has no bursts");
    assert_eq!(cut.with_movement(&moved(0.9, 0.7), &burst, &th).kind, IntervalKind::Cut, "a new picture still cuts");
    let calm = (0..8).fold(burst.then(&third, &bolt), |b, _| b.then(&motion, &moved(0.1, 0.1)));
    assert_eq!(cut.with_movement(&bolt, &calm, &th).kind, IntervalKind::Cut, "the burst is over");
    let after = step.with_movement(&clear, &lit, &th);
    let flashed = lit.then(&after, &clear);
    assert_eq!(
        cut.with_movement(&moved(0.6, 0.65), &flashed, &th).kind,
        IntervalKind::Cut,
        "a flash is one run, not a burst"
    );
    assert_eq!(motion.after_hold(true, &th).kind, IntervalKind::Cut);
    assert_eq!(motion.after_hold(false, &th).kind, IntervalKind::Motion);
    assert_eq!(noise.after_hold(true, &th).kind, IntervalKind::Hold);
    assert_eq!(motion.after_hold(true, &off).kind, IntervalKind::Motion);
}

/// Frames above 800 lines run on a discrete GPU only: a software renderer (CI's lavapipe) takes minutes for them.
fn large_frames(gpu: &flyhigh_engine::Gpu) -> bool {
    gpu.adapter.get_info().device_type == wgpu::DeviceType::DiscreteGpu
}

fn engine() -> Option<Engine> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    match Engine::load(&dir) {
        Ok(e) => Some(e),
        Err(e) if format!("{e:#}").contains("shader-f16") || format!("{e:#}").contains("adapter") => {
            eprintln!("skipped: {e:#}");
            None
        }
        Err(e) => panic!("engine: {e:#}"),
    }
}

#[test]
#[ignore = "requires a GPU"]
fn precise_auto_keeps_precise_motion_within_its_budget_only() {
    use flyhigh_engine::{Anchor, Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    // above 960 px for precise motion to apply, a small internal size for a software adapter
    let (w, h) = (1024, 256);
    let open = |budget_ms| {
        let session = SessionOptions {
            internal: Internal::Size(512, 128),
            fast_render: true,
            linear_t: true,
            protection_mask: true,
            precise_motion: PreciseMotion::Auto,
            precise_budget_ms: budget_ms,
            ..SessionOptions::new(w, h)
        };
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap()
    };

    // each case its own budget: a stage settled on a time is where the next open with the same options starts
    let mut s = open(1e-6);
    let host = e.gpu.input_texture(w, h);
    let slot = s.add_input_texture(host.clone()).unwrap();
    let mask = vec![0u8; (w * h) as usize];
    s.write_mask(&e.gpu, &mask).unwrap();
    // the times given, as a GPU over the budget would measure them; one measured follows
    for ms in [9.0, 9.0, 1e-7] {
        assert!(s.precise_probe(&e.gpu).unwrap().is_some());
        s.precise_settle(&e.gpu, ms).unwrap();
    }
    let r = s.report();
    assert!(!r.precise_motion, "a pair past the budget gives precise motion up");
    assert!(r.precise_pair_ms.is_some(), "after measuring it");
    assert!(s.has_input(slot) && s.gen().ins[slot].0 == host, "the host's texture keeps its slot");
    let (other, out) = (s.add_input(&e.gpu), s.add_output(&e.gpu));
    s.push(&e.gpu, slot, 0.0).unwrap();
    s.push(&e.gpu, other, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "and the rebuilt stream generates");

    let mut s = open(1e6);
    s.warm_up(&e.gpu).unwrap();
    let r = s.report();
    assert!(r.precise_motion, "within the budget precise motion stays, by the clock where the device cannot time");
    assert_eq!(r.precise_iterations, 3, "with three iterations");

    // the steps, with the pair times given instead of measured
    let stage =
        |s: &Stream| (s.report().precise_motion, s.report().precise_iterations, s.report().k, s.report().refine);
    let mut s = open(4.0);
    assert_eq!(stage(&s), (true, 3, 1, true), "three refinements first");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (true, 2, 1, true), "over the budget: two refinements");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "timed again");
    s.precise_settle(&e.gpu, 5.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 2, true), "still over: the plain stage with two passes");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "timed again");
    s.precise_settle(&e.gpu, 4.5).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, true), "with one");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "timed again");
    s.precise_settle(&e.gpu, 4.2).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, false), "and one without the residual head");
    for (ms, anchor) in [(4.1, Anchor::Contours), (4.05, Anchor::Off)] {
        assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "timed again");
        s.precise_settle(&e.gpu, ms).unwrap();
        assert_eq!(s.report().anchor, anchor, "then without FH_Anchor's hold, then without FH_Anchor");
    }
    assert!(s.precise_probe(&e.gpu).unwrap().is_none(), "settled: the cheapest at a fixed size, untimed");
    let s = open(4.0);
    assert_eq!((stage(&s), s.report().anchor), ((false, 0, 1, false), Anchor::Off), "the next open starts there");
    let mut s = open(5.0);
    for ms in [9.0, 9.0, 1.0] {
        assert!(s.precise_probe(&e.gpu).unwrap().is_some());
        s.precise_settle(&e.gpu, ms).unwrap();
    }
    assert_eq!(stage(&s), (false, 0, 2, true), "the plain stage with two passes fits");
    let mut s = open(5.0);
    assert_eq!(stage(&s), (false, 0, 2, true), "reopened, it starts there");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some(), "still timed");
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, true), "and steps down from there when it no longer fits");
    let mut s = open(3.5);
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 3.0).unwrap();
    assert_eq!(stage(&s), (true, 3, 1, true), "a pair within the budget keeps three");
    let mut s = open(4.5);
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, f64::NAN).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, false), "nothing measured: the cheapest stage at once");
    assert!(s.precise_probe(&e.gpu).unwrap().is_none(), "and nothing more to time");

    // a host that remembers two refinements starts there
    let session = SessionOptions {
        internal: Internal::Size(512, 128),
        fast_render: true,
        linear_t: true,
        protection_mask: true,
        precise_motion: PreciseMotion::Auto,
        precise_iterations: 2,
        ..SessionOptions::new(w, h)
    };
    let mut s =
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap();
    assert_eq!(stage(&s), (true, 2, 1, true), "two refinements first");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 2, true), "over the budget: the plain stage");
    assert!(SessionOptions { precise_iterations: 4, ..session }.validate().is_err(), "at most three");

    // k auto alone, precise motion off, at the sizes and with the mask above: their kernels are compiled
    let plain = |k| {
        let session = SessionOptions {
            k,
            internal: Internal::Size(512, 128),
            fast_render: true,
            linear_t: true,
            protection_mask: true,
            precise_motion: PreciseMotion::Off,
            ..SessionOptions::new(w, h)
        };
        Stream::open(&core, &model, &session, &StreamOptions::default()).unwrap()
    };
    let mut s = plain(0);
    assert_eq!(stage(&s), (false, 0, 2, true), "two passes first");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, true), "one over the budget");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (false, 0, 1, false), "then without the residual head");
    let out = s.add_output(&e.gpu);
    let (a, b) = (s.add_input(&e.gpu), s.add_input(&e.gpu));
    s.push(&e.gpu, a, 0.0).unwrap();
    s.push(&e.gpu, b, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "which generates");
    assert_eq!(stage(&plain(3)), (false, 0, 3, true), "a k the host gives stays");
}

#[test]
#[ignore = "requires a GPU"]
fn precise_auto_tries_the_frames_own_size_only_where_it_can_fit() {
    use flyhigh_engine::{Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    // the order on any device: the unit tests of `stream::start_tiers` and `stream::full_bound_ms`
    if !large_frames(&e.gpu) {
        eprintln!("skipped: no discrete GPU");
        return;
    }
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    // above 800 lines: precise motion's own rung is below the frame
    let (w, h) = (1280, 864);
    let open = || {
        let session = SessionOptions {
            fast_render: true,
            linear_t: true,
            precise_motion: PreciseMotion::Auto,
            precise_budget_ms: 4.0,
            ..SessionOptions::new(w, h)
        };
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap()
    };
    let stage = |s: &Stream| {
        let r = s.report();
        (r.precise_motion, r.precise_iterations, r.internal_width, r.internal_height)
    };
    let mut s = open();
    assert_eq!(stage(&s), (true, 3, 1184, 800), "the 800-line rung first");
    let area = (1280.0 * 864.0) / (1184.0 * 800.0);
    let bound = 2.0 / (1.0 + flyhigh_engine::options::PRECISE_FULL_GROWTH * (area - 1.0));
    assert!((s.probe_budget_ms() - bound).abs() < 1e-9, "timed down to what the frame's own size needs");
    assert!(s.precise_probe(&e.gpu).unwrap().is_some());
    s.precise_settle(&e.gpu, 3.0).unwrap();
    assert_eq!(stage(&s), (true, 3, 1184, 800), "within it, but the frame's own size cannot fit half of it from there");
    assert!(s.precise_probe(&e.gpu).unwrap().is_none(), "so it is not built");
    let mut s = open();
    assert_eq!(s.probe_budget_ms(), 4.0, "reopened from the rung it kept, timed to the budget");
    s.precise_settle(&e.gpu, 1.5).unwrap();
    assert_eq!(stage(&s), (true, 3, 1280, 864), "where it can, the frame's own size is built next");
    assert_eq!(s.probe_budget_ms(), 2.0, "and held to half the budget");
    s.precise_settle(&e.gpu, 3.0).unwrap();
    assert_eq!(stage(&s), (true, 3, 1184, 800), "over that: back to the rung, which fits");
    assert_eq!(s.report().precise_pair_ms, Some(1.5), "with the rung's time");
    assert!(s.precise_probe(&e.gpu).unwrap().is_none(), "settled");
    let mut s = open();
    s.precise_settle(&e.gpu, 9.0).unwrap();
    assert_eq!(stage(&s), (true, 2, 1184, 800), "a rung over the budget steps down without the frame's own size");
    assert_eq!(s.probe_budget_ms(), 4.0, "to the whole budget");
    let mut s = open();
    s.precise_settle(&e.gpu, 1.5).unwrap();
    s.precise_settle(&e.gpu, 1.5).unwrap();
    assert_eq!(stage(&s), (true, 3, 1280, 864), "a GPU with room keeps the frame's own size");
    let reopened = open();
    assert_eq!(stage(&reopened), (true, 3, 1280, 864), "and the next open on it builds that first");
    assert_eq!(reopened.probe_budget_ms(), 2.0, "timed within its share");
    let (a, b, out) = (s.add_input(&e.gpu), s.add_input(&e.gpu), s.add_output(&e.gpu));
    s.push(&e.gpu, a, 0.0).unwrap();
    s.push(&e.gpu, b, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "and generates");
}

#[test]
#[ignore = "requires a GPU"]
fn the_budget_follows_the_source_rate_and_counts_every_in_between() {
    use flyhigh_engine::{Model, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    // `k` auto times the stages as precise motion does, on a frame small enough for a software adapter
    let options = |source_fps, factor, fast| SessionOptions {
        fast_render: fast,
        linear_t: fast,
        source_fps,
        factor,
        ..SessionOptions::new(W, H)
    };
    let open = |o: &SessionOptions| Stream::open(&core, &model, o, &StreamOptions::default()).unwrap();
    for (fps, budget) in [(0.0, 6.0), (60.0, 6.0), (24.0, 15.0), (120.0, 3.0)] {
        assert_eq!(open(&options(fps, 0, true)).probe_budget_ms(), budget, "{fps} fps");
    }
    let steps = |factor, fast| open(&options(0.0, factor, fast)).precise_probe(&e.gpu).unwrap().unwrap().len();
    assert_eq!(steps(2, true), steps(0, true), "x2 by default");
    assert_eq!(steps(4, true), steps(2, true) + 2, "an in-between more is one more render");
    // FlyHighFG's exact render runs its t-dependent network for every frame
    let frame = steps(3, false) - steps(2, false);
    assert!(frame > 3 && steps(5, false) == steps(2, false) + 3 * frame, "{frame} steps a frame");
    for (fps, factor, field) in [(-1.0, 0, "source_fps"), (f64::NAN, 0, "source_fps"), (0.0, 1, "factor")] {
        assert_eq!(options(fps, factor, true).validate().unwrap_err().field, field);
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_device_without_timestamps_times_the_stages_by_its_clock() {
    use flyhigh_engine::{EngineOptions, Internal, Model, PreciseMotion, SessionOptions};
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
        eprintln!("skipped: no adapter");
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
    let core =
        flyhigh_engine::Engine::with_device(instance, adapter, device, queue, &EngineOptions::default()).unwrap();
    assert!(!core.info().timestamps, "the host did not ask for timestamp queries");
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    let open = |budget_ms| {
        let session = SessionOptions {
            internal: Internal::Size(704, 160),
            fast_render: true,
            linear_t: true,
            precise_motion: PreciseMotion::Auto,
            precise_budget_ms: budget_ms,
            ..SessionOptions::new(1408, 320)
        };
        let mut s = Stream::open(&core, &model, &session, &StreamOptions::default()).unwrap();
        s.warm_up(core.gpu()).unwrap();
        s.report()
    };
    let room = open(1e6);
    assert!(room.precise_motion && room.precise_iterations == 3, "a budget it fits keeps the most precise stage");
    let ms = room.precise_pair_ms.expect("timed");
    assert!(ms.is_finite() && ms > 0.0, "by the clock: {ms} ms");
}

#[test]
#[ignore = "requires a GPU"]
fn a_ladder_goes_on_to_the_next_model_and_starts_there_again() {
    use flyhigh_engine::{EngineOptions, Model, SessionOptions};
    let dir = std::env::temp_dir().join(format!("fh-ladder-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let opts = EngineOptions { tune_cache: Some(dir.clone()), autotune: false, ..EngineOptions::default() };
    let Ok(core) = flyhigh_engine::Engine::new(&opts) else {
        eprintln!("skipped: no device");
        return;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let models = [Model::from_dir(&root).unwrap(), Model::from_dir(&root.join("flyhighfg2s")).unwrap()];
    let session =
        SessionOptions { fast_render: true, linear_t: true, precise_budget_ms: 4.0, ..SessionOptions::new(W, H) };
    let open = |core: &flyhigh_engine::Engine| {
        Stream::open_ladder(core, &models, &session, &StreamOptions::default()).unwrap()
    };
    let which = |s: &Stream| (s.report().model, s.report().model_index);
    let mut s = open(&core);
    assert_eq!(which(&s), ("FlyHighFG".into(), 0), "the first model first");
    let mut over = 0;
    while s.report().model_index == 0 {
        assert!(s.precise_probe(core.gpu()).unwrap().is_some(), "each of its stages timed");
        s.precise_settle(core.gpu(), 9.0).unwrap();
        over += 1;
    }
    assert!(over >= 2, "all its stages at this size before the next model's, not {over}");
    assert_eq!(which(&s), ("FlyHighFG2s".into(), 1), "then the next model");
    assert!(s.precise_probe(core.gpu()).unwrap().is_some());
    s.precise_settle(core.gpu(), 1.0).unwrap();
    assert!(s.precise_probe(core.gpu()).unwrap().is_none(), "kept where it fits");
    let measured = s.measure_costs(core.gpu()).unwrap();
    assert!(measured.pair_ms.is_some() && measured.mid_ms.is_some(), "{measured:?}");
    let alone = |m: usize| core.estimate(&models[m], &session, &StreamOptions::default()).unwrap();
    let times = |c: flyhigh_engine::Costs| (c.pair_ms, c.mid_ms);
    assert_eq!(times(alone(1)), times(measured), "measured costs are kept under the model that runs");
    assert_eq!(times(alone(0)), (None, None), "not under the first");
    let ladder = core.estimate_ladder(&models, &session, &StreamOptions::default()).unwrap();
    assert_eq!(times(ladder), times(measured), "the ladder's estimate is the model it starts on");
    assert_eq!(which(&open(&core)), ("FlyHighFG2s".into(), 1), "reopened, it starts there");
    drop(s);
    let next = flyhigh_engine::Engine::new(&opts).unwrap();
    assert_eq!(which(&open(&next)), ("FlyHighFG2s".into(), 1), "and so does another engine on the same cache");
    let names: Vec<String> =
        std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into()).collect();
    assert!(names.iter().any(|n| n.starts_with("stages-")), "kept beside the autotune table: {names:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A stream opened at the stage a warm-up kept is the stream that walked down to it: the same stage, the same bytes
/// whether the other is still open or not, the same frames bit for bit, and the estimate of its options says those
/// bytes, with FH_Crosswind and FH_Vernier too. The walk builds each stage while the one before still holds the small
/// buffers' slab.
#[test]
#[ignore = "requires a GPU"]
fn a_stream_opened_where_a_warm_up_ended_is_the_one_that_walked_there() {
    use flyhigh_engine::{Model, SessionOptions};
    let Some(e) = engine() else { return };
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let model = Model::from_dir(&root).unwrap();
    let plain = SessionOptions { fast_render: true, linear_t: true, ..SessionOptions::new(W, H) };
    let opts = StreamOptions::default();
    let stage = |s: &Stream| {
        let r = s.report();
        (r.internal_width, r.internal_height, r.k, r.refine, r.static_cell, r.precise_motion, r.precise_iterations)
    };
    for session in [plain.clone(), SessionOptions { crosswind: true, vernier: true, ..plain }] {
        let mut walked = Stream::open(&core, &model, &session, &opts).unwrap();
        let mut steps = 0;
        // the walk where no stage fits, decided without the GPU's times
        while walked.precise_probe(&e.gpu).unwrap().is_some() {
            walked.precise_settle(&e.gpu, 1e9).unwrap();
            steps += 1;
        }
        assert!(steps >= 2, "a walk down several stages, not {steps}");
        let mut reopened = Stream::open(&core, &model, &session, &opts).unwrap();
        reopened.warm_up(&e.gpu).unwrap();
        assert_eq!(stage(&reopened), stage(&walked), "opened at the stage the walk kept");
        let bytes = walked.report().costs.bytes;
        assert_eq!(reopened.report().costs.bytes, bytes, "the same bytes beside it");
        let mut outs = Vec::new();
        for s in [&mut walked, &mut reopened] {
            let mut frames = Vec::new();
            for i in 0..4 {
                let slot = s.next_input(|_| false).unwrap();
                write(&e, s, slot, &frame(4.0 * i as f32));
                s.push(&e.gpu, slot, 40.0 * i as f64).unwrap();
                if i > 0 {
                    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
                    frames.push(read_output(&e, s, 0));
                }
            }
            outs.push(frames);
        }
        assert!(outs[0] == outs[1], "the same frames bit for bit");
        drop((walked, reopened));
        let alone = Stream::open(&core, &model, &session, &opts).unwrap();
        assert_eq!(alone.report().costs.bytes, bytes, "the same bytes on its own");
        drop(alone);
        assert_eq!(core.estimate(&model, &session, &opts).unwrap().bytes, bytes, "the estimate says them");
    }
}

/// A stream warming up in steps on an engine whose other stream goes on making frames between them: those come out as
/// they do alone, the warm-up keeps the stage the blocking one keeps, and no step waits on the GPU.
#[test]
#[ignore = "requires a GPU"]
fn a_stream_warms_up_in_steps_while_another_on_the_engine_makes_its_frames() {
    use flyhigh_engine::stream::Progress;
    use flyhigh_engine::{Model, SessionOptions};
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let models = [Model::from_dir(&root).unwrap(), Model::from_dir(&root.join("flyhighfg2s")).unwrap()];
    let other = TexOptions { iw: 128, ih: 96, fast_render: true, linear_t: true, ..TexOptions::new(W, H) };
    let frames = 24;
    // frame i of the other stream, then its middle once it holds two
    let tick = |e: &Engine, b: &mut Stream, i: usize, outs: &mut Vec<Vec<u8>>| {
        let slot = b.next_input(|_| false).unwrap();
        write(e, b, slot, &frame(4.0 * (i % 6) as f32));
        b.push(&e.gpu, slot, 40.0 * i as f64).unwrap();
        if i > 0 {
            assert_eq!(b.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
            outs.push(read_output(e, b, 0));
        }
    };
    let kept = |s: &Stream| {
        let r = s.report();
        (r.model_index, r.internal_width, r.internal_height, r.k, r.precise_motion, r.refine, r.static_cell)
    };
    // budgets that decide alike at any speed: no stage fits, every stage fits. The device remembers a kept stage per
    // options: the blocking warm-up's spell out the source rate the others leave at its default, so neither starts
    // where the other ended. The warming stream takes no frames: a small one walks fast
    let budgets = [1e-6, 1e6];
    let session = |budget, source_fps| SessionOptions {
        fast_render: true,
        linear_t: true,
        precise_budget_ms: budget,
        source_fps,
        ..SessionOptions::new(W / 2, H / 2)
    };
    let Some(e) = engine() else { return };
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    // the other stream alone first: a second build finds the kernels this one chose
    let mut alone = Vec::new();
    let mut b = Stream::new(&e.gpu, &e.blob, &e.ops, other.clone(), &StreamOptions::default(), None).unwrap();
    for i in 0..frames {
        tick(&e, &mut b, i, &mut alone);
    }
    drop(b);
    let blocked: Vec<_> = budgets
        .iter()
        .map(|&budget| {
            let t = std::time::Instant::now();
            let mut s = Stream::open_ladder(&core, &models, &session(budget, 60.0), &StreamOptions::default()).unwrap();
            if budget < 1.0 {
                // the blocking warm-up's walk where no stage fits, without the GPU's times: a software renderer's keep
                // improving by more than the 2 % that ends a stage's timing for dozens of batches
                while s.precise_probe(&e.gpu).unwrap().is_some() {
                    s.precise_settle(&e.gpu, 1e9).unwrap();
                }
            } else {
                s.warm_up(&e.gpu).unwrap();
            }
            (kept(&s), t.elapsed().as_secs_f64())
        })
        .collect();
    for (&budget, (blocked, blocking_s)) in budgets.iter().zip(blocked) {
        let t = std::time::Instant::now();
        let mut a = Stream::open_ladder(&core, &models, &session(budget, 0.0), &StreamOptions::default()).unwrap();
        let mut b = Stream::new(&e.gpu, &e.blob, &e.ops, other.clone(), &StreamOptions::default(), None).unwrap();
        a.warm_up_begin(&e.gpu).unwrap();
        let (mut outs, mut done, mut i, mut during, mut waits) = (Vec::new(), false, 0, 0, Vec::new());
        while !done || i < frames {
            if i < frames {
                tick(&e, &mut b, i, &mut outs);
                i += 1;
            }
            if !done {
                assert!(a.push(&e.gpu, 0, 0.0).is_err(), "no frames into a stream warming up");
                let t = std::time::Instant::now();
                let step = a.warm_up_step(&e.gpu).unwrap();
                if step == Progress::Waiting {
                    waits.push(t.elapsed().as_secs_f64() * 1e3);
                }
                done = step == Progress::Done;
                during += usize::from(i < frames);
            }
        }
        let longest_wait = waits.iter().copied().fold(0.0, f64::max);
        eprintln!(
            "budget {budget}: kept {blocked:?} (blocking {blocking_s:.1} s, in steps beside the other stream {:.1} s), \
             {during} steps among the other's frames, waits up to {longest_wait:.2} ms",
            t.elapsed().as_secs_f64()
        );
        assert_eq!(kept(&a), blocked, "the stage the blocking warm-up keeps");
        assert_eq!(outs, alone, "the other stream's frames as it makes them alone");
        assert!(during > 0, "steps went between the other stream's frames");
        assert!(longest_wait < 50.0, "a waiting step only looks: {longest_wait:.2} ms");
        let slot = a.next_input(|_| false).unwrap();
        a.push(&e.gpu, slot, 0.0).unwrap();
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_ladder_that_ends_on_flyhighfg2s_keeps_fh_crosswind_and_its_own_memory() {
    use flyhigh_engine::{Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let models =
        [Model::from_dir(&root.join("flyhighfg2")).unwrap(), Model::from_dir(&root.join("flyhighfg2s")).unwrap()];
    // one stage a model, on a small network: short on a software device
    let on = SessionOptions {
        internal: Internal::Size(128, 96),
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        static_protection: None,
        refine: false,
        pin: false,
        crosswind: true,
        vernier: true,
        ..SessionOptions::new(W, H)
    };
    let off = SessionOptions { crosswind: false, vernier: false, ..on.clone() };
    let open =
        |session: &SessionOptions| Stream::open_ladder(&core, &models, session, &StreamOptions::default()).unwrap();
    let mut s = open(&on);
    assert_eq!(s.report().model_index, 0);
    // over the budget: on to the cheaper model's stage, the last, which the device keeps
    s.precise_settle(&e.gpu, 9.0).unwrap();
    let r = s.report();
    assert_eq!((r.model.as_str(), r.crosswind, r.vernier), ("FlyHighFG2s", true, true));
    for i in 0..3 {
        write(&e, &s, i, &frame(6.0 * i as f32));
        s.push(&e.gpu, i, i as f64 * 16.7).unwrap();
    }
    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    drop(s);
    assert_eq!(open(&on).report().model_index, 1, "reopened, it starts where that warm-up kept");
    assert_eq!(open(&off).report().model_index, 0, "options without them have a memory of their own");
}

/// What a stream with FH_Crosswind and FH_Vernier reserves: their textures, the planes they keep of
/// every input slot from its first pair on, and two small buffers; the estimate knows it before the stream opens.
#[test]
#[ignore = "requires a GPU"]
fn the_estimate_counts_what_fh_crosswind_and_fh_vernier_keep() {
    use flyhigh_engine::{Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model = Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models/flyhighfg2")).unwrap();
    let off = SessionOptions {
        internal: Internal::Size(128, 96),
        k: 1,
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        crosswind: false,
        vernier: false,
        ..SessionOptions::new(W, H)
    };
    let on = SessionOptions { crosswind: true, vernier: true, ..off.clone() };
    let opts = StreamOptions::default();
    // the first build on an engine also keeps what every later one shares (the weights)
    core.estimate(&model, &off, &opts).unwrap();
    let (without, with) = (core.estimate(&model, &off, &opts).unwrap(), core.estimate(&model, &on, &opts).unwrap());
    let textures = || core.report().memory.auxiliary_textures.live_bytes;
    let before = textures();
    let mut s = Stream::open(&core, &model, &on, &opts).unwrap();
    let inputs = s.report().inputs;
    for i in 0..=inputs {
        write(&e, &s, i % inputs, &frame(6.0 * i as f32));
        s.push(&e.gpu, i % inputs, i as f64 * 16.7).unwrap();
        if i > 0 {
            assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
        }
    }
    let stage = textures() - before;
    assert_eq!(s.report().costs.bytes, with.bytes, "the stream reserves what the estimate said");
    let more = with.bytes - without.bytes;
    assert!(stage > 0 && more >= stage && more - stage < 64 << 10, "{more} bytes more, {stage} of textures");
    drop(s);
    assert_eq!(textures(), before, "a dropped stream frees them");
}

#[test]
#[ignore = "requires a GPU"]
fn a_ladder_of_flyhighfg2_and_flyhighfg2s_keeps_the_larger_network_first() {
    use flyhigh_engine::{Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    if !large_frames(&e.gpu) {
        eprintln!("skipped: no discrete GPU");
        return;
    }
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let models =
        [Model::from_dir(&root.join("flyhighfg2")).unwrap(), Model::from_dir(&root.join("flyhighfg2s")).unwrap()];
    let session = SessionOptions {
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        precise_budget_ms: 4.25,
        ..SessionOptions::new(1920, 1080)
    };
    let mut s = Stream::open_ladder(&core, &models, &session, &StreamOptions::default()).unwrap();
    let mut walk = vec![(s.report().model_index, s.report().internal_height)];
    while s.precise_probe(&e.gpu).unwrap().is_some() {
        s.precise_settle(&e.gpu, 9.0).unwrap();
        walk.push((s.report().model_index, s.report().internal_height));
    }
    let first_light = walk.iter().position(|&(m, _)| m == 1).expect("FlyHighFG2s reached");
    assert_eq!(walk[first_light], (1, 480), "FlyHighFG2s at 480 lines once FlyHighFG2 has none left there: {walk:?}");
    assert!(walk[..first_light].iter().all(|&(m, ih)| m == 0 && ih >= 480), "{walk:?}");
    assert!(
        walk.contains(&(0, 352)) && walk.contains(&(1, 264)),
        "then 352 and 264 lines, each model in turn: {walk:?}"
    );
    assert!(walk.windows(2).all(|w| w[0].1 >= w[1].1), "never a larger network after a smaller: {walk:?}");
    assert_eq!(s.report().model, "FlyHighFG2s", "the last, cheapest stage");
}

#[test]
#[ignore = "requires a GPU"]
fn k_auto_halves_static_protection_below_one_pass() {
    use flyhigh_engine::{Anchor, Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    let (w, h) = (704, 160);
    let session = SessionOptions {
        internal: Internal::Size(352, 80),
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        precise_budget_ms: 4.0,
        ..SessionOptions::new(w, h)
    };
    let mut s =
        Stream::open(&core, &model, &session, &StreamOptions { inputs: 0, outputs: 0, ..Default::default() }).unwrap();
    let stage = |s: &Stream| (s.report().k, s.report().refine, s.report().static_cell, s.report().anchor);
    assert_eq!(stage(&s), (2, true, 1, Anchor::Hold));
    for want in [
        (1, true, 1, Anchor::Hold),
        (1, false, 1, Anchor::Hold),
        (1, false, 2, Anchor::Hold),
        (1, false, 2, Anchor::Contours),
        (1, false, 2, Anchor::Off),
    ] {
        assert!(s.precise_probe(&e.gpu).unwrap().is_some());
        s.precise_settle(&e.gpu, 9.0).unwrap();
        assert_eq!(stage(&s), want, "over the budget: the next stage");
    }
    assert!(
        s.precise_probe(&e.gpu).unwrap().is_none(),
        "static protection on 2 x 2 cells without FH_Anchor is the cheapest here"
    );
    let (a, b, out) = (s.add_input(&e.gpu), s.add_input(&e.gpu), s.add_output(&e.gpu));
    s.push(&e.gpu, a, 0.0).unwrap();
    s.push(&e.gpu, b, 16.7).unwrap();
    assert!(s.generate(&e.gpu, 0.5, out).is_ok(), "and it generates");
}

#[test]
#[ignore = "requires a GPU"]
fn a_dropped_stream_frees_its_gpu_resources_at_once() {
    let e = engine().expect("a GPU is required for this test");
    let open = || Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    let live = || {
        let c = e.gpu.device.get_internal_counters();
        (c.hal.buffers.read(), c.hal.buffer_memory.read(), c.hal.texture_memory.read())
    };
    let warmed = || {
        let mut s = open();
        s.warm_up(&e.gpu).unwrap();
        s
    };
    drop(warmed());
    let before = live();
    // wgpu counts bytes on Vulkan and DX12 only; on Metal the number of buffers is compared
    assert!(before.1 > 0 || cfg!(target_vendor = "apple"), "wgpu counts its memory (the `counters` feature)");
    for _ in 0..3 {
        drop(open());
        assert_eq!(live(), before, "a stream dropped before its first submission leaves nothing behind");
        drop(warmed());
        assert_eq!(live(), before, "nor does one dropped right after its work");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn memory_returns_to_baseline_after_stream_drop() {
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let baseline = core.report().memory;
    let open = |mode, cadence| {
        let opts = StreamOptions { mode, cadence, ..Default::default() };
        Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap()
    };

    let realtime = open(Mode::Realtime, false);
    let real = core.report().memory;
    let slot_bytes = u64::from(W) * u64::from(H) * 4;
    assert_eq!(
        real.frame_textures.live_bytes,
        slot_bytes * (realtime.report().inputs + realtime.report().outputs) as u64
    );
    assert!(real.tensors.live_bytes > 0);
    assert_eq!(real.cadence_scratch.live_bytes, 0);
    drop(realtime);
    assert_eq!(core.report().memory.live_bytes, baseline.live_bytes);

    let video = open(Mode::Video, false);
    let video_mem = core.report().memory;
    assert_eq!(video_mem.cadence_scratch.live_bytes, 0);
    assert!(video_mem.tensors.live_bytes > real.tensors.live_bytes);
    drop(video);

    let mut anime = open(Mode::Video, true);
    anime.warm_up(&e.gpu).unwrap();
    let active = core.report().memory;
    assert!(active.cadence_scratch.live_bytes > 0);
    assert_eq!(active.frame_textures.live_bytes, video_mem.frame_textures.live_bytes);
    anime.reset();
    assert_eq!(core.report().memory.live_bytes, active.live_bytes);
    anime.add_input_texture(e.gpu.input_texture(W, H)).unwrap();
    assert_eq!(core.report().memory.live_bytes, active.live_bytes);
    drop(anime);
    let stopped = core.report().memory;
    assert_eq!(stopped.live_bytes, baseline.live_bytes);
    assert_eq!(stopped.frame_textures.live_bytes, 0);
    assert_eq!(stopped.cadence_scratch.live_bytes, 0);
    assert_eq!(stopped.peak_bytes, active.peak_bytes);
    assert!(stopped.peak_bytes >= active.live_bytes);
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

fn write(e: &Engine, s: &Stream, slot: usize, rgba: &[u8]) {
    e.gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: s.input_texture(slot),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
}

fn read_output(e: &Engine, s: &Stream, slot: usize) -> Vec<u8> {
    let stage = e.gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (W * H * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = e.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: s.output_texture(slot),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &stage,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
        },
        wgpu::Extent3d { width: W, height: H, depth_or_array_layers: 1 },
    );
    e.gpu.queue.submit(Some(enc.finish()));
    Readback::new(stage, Box::new(|d: &[u8]| d.to_vec()), None).block(&e.gpu).unwrap()
}

fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.len() as f64
}

#[test]
#[ignore]
fn the_classifier_tells_cuts_holds_and_motion_apart() {
    let Some(e) = engine() else { return };
    let opts = StreamOptions { held_frames: Some(HeldFrames::default()), ..Default::default() };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    let flat = vec![30u8; (W * H * 4) as usize];
    write(&e, &s, 0, &frame(0.0));
    write(&e, &s, 1, &frame(2.0));
    write(&e, &s, 2, &frame(0.0));
    write(&e, &s, 3, &flat);
    let motion = s.classify(&e.gpu, 0, 1).unwrap().block(&e.gpu).unwrap();
    let hold = s.classify(&e.gpu, 0, 2).unwrap().block(&e.gpu).unwrap();
    let cut = s.classify(&e.gpu, 0, 3).unwrap().block(&e.gpu).unwrap();
    eprintln!("motion {motion:?}\nhold {hold:?}\ncut {cut:?}");
    assert_eq!(motion.kind, IntervalKind::Motion);
    assert!(motion.mean > 0.0033 && motion.mean < 0.08 && !motion.black);
    assert_eq!((hold.kind, hold.black), (IntervalKind::Hold, true), "identical frames");
    assert_eq!(cut.kind, IntervalKind::Cut);
    assert_eq!(s.counters().classified, 3);
}

#[test]
#[ignore]
fn a_local_flash_and_its_clear_frame_are_discontinuities() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    let original = [48u8, 48, 48, 255].repeat((W * H) as usize);
    let mut flash = original.clone();
    for row in flash.as_chunks_mut::<{ (W * 4) as usize }>().0 {
        for pixel in row[(3 * W) as usize..].as_chunks_mut::<4>().0 {
            pixel[..3].fill(112);
        }
    }
    write(&e, &s, 0, &original);
    write(&e, &s, 1, &flash);
    let onset = s.classify(&e.gpu, 0, 1).unwrap().block(&e.gpu).unwrap();
    let clear = s.classify(&e.gpu, 1, 0).unwrap().block(&e.gpu).unwrap();
    assert!(onset.mean < 0.08, "the localized flash is below the ordinary cut threshold");
    assert_eq!((onset.kind, clear.kind), (IntervalKind::Cut, IntervalKind::Cut));
}

fn thrown(x: i32) -> Vec<u8> {
    let mut v = vec![255u8; (W * H * 4) as usize];
    for py in 0..H as i32 {
        for px in 0..W as i32 {
            let ground = 20 + ((px / 12 * 37 + py / 12 * 53) % 23);
            let (sx, sy) = (px - x, py - 48);
            let inside = (0..80).contains(&sx) && (0..96).contains(&sy);
            let value = if inside { 150 + ((sx / 10 * 29 + sy / 10 * 41) % 90) } else { ground };
            v[((py * W as i32 + px) * 4) as usize..][..3].fill(value as u8);
        }
    }
    v
}

#[test]
#[ignore]
fn fast_motion_is_not_a_cut_or_a_flash() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    for (slot, x) in [20, 56, 92].into_iter().enumerate() {
        write(&e, &s, slot, &thrown(x));
    }
    write(&e, &s, 3, &frame(40.0));
    let calm = s.classify(&e.gpu, 0, 0).unwrap().block(&e.gpu).unwrap();
    let first = s.classify(&e.gpu, 0, 1).unwrap().block(&e.gpu).unwrap();
    let next = s.classify(&e.gpu, 1, 2).unwrap().block(&e.gpu).unwrap();
    let cut = s.classify(&e.gpu, 2, 3).unwrap().block(&e.gpu).unwrap();
    eprintln!(
        "{calm:?}
{first:?}
{next:?}
{cut:?}"
    );
    assert!(first.mean > 0.08 && next.mean > 0.08, "over the cut threshold");
    assert_eq!((first.kind, next.kind), (IntervalKind::Motion, IntervalKind::Motion), "thrown after a still frame");
    assert_eq!(cut.kind, IntervalKind::Cut, "a cut in the middle of fast motion");
}

// waves or coloured blocks in picture units (the short side is 1) shifted by `dx`, each pixel the mean over its area
fn scene(w: u32, h: u32, dx: f32, blocks: bool) -> Vec<u8> {
    let short = w.min(h) as f32;
    let block = |i: i32, j: i32| {
        let hash = ((i as u32).wrapping_mul(73856093) ^ (j as u32).wrapping_mul(19349663)).wrapping_mul(2654435761);
        [(hash >> 24) as f32, (hash >> 16 & 255) as f32, (hash >> 8 & 255) as f32]
    };
    // the blocks a pixel's span [a, b) covers, 40 to the short side, and how much of it each
    let spans = |a: f32, b: f32| {
        let (i, j) = ((a * 40.0).floor(), (b * 40.0).floor());
        let cut = ((j / 40.0 - a) / (b - a)).clamp(0.0, 1.0);
        [(i as i32, cut.max((i == j) as u32 as f32)), (j as i32, 1.0 - cut.max((i == j) as u32 as f32))]
    };
    let mut v = vec![255u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let (u, t) = (x as f32 / short - dx, y as f32 / short);
            let o = ((y * w + x) * 4) as usize;
            let rgb = if blocks {
                let mut c = [0.0; 3];
                for (i, cx) in spans(u, u + 1.0 / short) {
                    for (j, cy) in spans(t, t + 1.0 / short) {
                        let b = block(i, j);
                        (0..3).for_each(|k| c[k] += cx * cy * b[k]);
                    }
                }
                c
            } else {
                let (u, t) = (u + 0.5 / short, t + 0.5 / short);
                let a = (u * 23.0 + t * 7.0).sin() + (t * 19.0 - u * 5.0).cos();
                let b = ((u + t) * 31.0).sin() * (u * 11.0 - t * 13.0).cos();
                [128.0 + 55.0 * a, 128.0 + 90.0 * b, 128.0 + 40.0 * a - 50.0 * b]
            };
            (0..3).for_each(|k| v[o + k] = rgb[k] as u8);
        }
    }
    v
}

#[test]
#[ignore]
fn the_classifier_decides_alike_at_any_size_and_aspect() {
    let Some(e) = engine() else { return };
    let th = Thresholds {
        cut_mean: Some(0.06),
        hold_mean: Some(0.0033),
        hold_max: 0.06,
        step_after_hold: false,
        burst: false,
    };
    // a pan over 0.18 of the short side (past a sixth of a portrait frame's width), the same frame again, a new scene,
    // a slow pan in it
    let frames = [(0.0, false), (0.18, false), (0.18, false), (0.0, true), (0.002, true)];
    let want = [IntervalKind::Motion, IntervalKind::Hold, IntervalKind::Cut, IntervalKind::Motion];
    let mut motion_at_1080 = Vec::new();
    for (w, h) in [(1920, 1080), (1080, 1920), (2520, 1080), (640, 360), (2560, 1440)] {
        let size = wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 };
        let slots: Vec<_> = (0..2)
            .map(|_| {
                let t = e.gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let v = t.create_view(&Default::default());
                (t, v)
            })
            .collect();
        let mut c = Classifier::new(&e.gpu, th);
        let mut got = Vec::new();
        for (n, (dx, blocks)) in frames.into_iter().enumerate() {
            let slot = n % 2;
            e.gpu.queue.write_texture(
                slots[slot].0.as_image_copy(),
                &scene(w, h, dx, blocks),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: Some(h) },
                size,
            );
            if n > 0 {
                let prev = 1 - slot;
                got.push(
                    c.begin(&e.gpu, (prev, &slots[prev].1), (slot, &slots[slot].1)).unwrap().block(&e.gpu).unwrap(),
                );
            }
            c.pushed(slot);
        }
        eprintln!("{w}x{h}: {got:?}");
        assert_eq!(got.iter().map(|c| c.kind).collect::<Vec<_>>(), want, "{w}x{h}");
        let motion: Vec<f64> = got.iter().map(|c| c.motion).collect();
        if motion_at_1080.is_empty() {
            motion_at_1080 = motion;
            continue;
        }
        for (m, r) in motion.iter().zip(&motion_at_1080) {
            assert!((m - r).abs() <= 0.2 * r + 0.5, "{w}x{h}: motion {m:.2} where 1920x1080 reads {r:.2}");
        }
    }
}

// a still desktop with a region whose content sits `dx` pixels along (each pixel the mean over its area), the cursor
// at (20, 150) shown or not, and one pixel inside the region lit or not
fn desktop(dx: f32, cursor: bool, dot: bool) -> Vec<u8> {
    let mut v = vec![255u8; (W * H * 4) as usize];
    let picture = |x: f32, y: f32| 90.0 + 60.0 * (x * 0.11).sin() * (y * 0.07).cos();
    for y in 0..H {
        for x in 0..W {
            let o = ((y * W + x) * 4) as usize;
            let inside = (64..192).contains(&x) && (32..128).contains(&y);
            let value = if inside {
                let (a, b) = (x as f32 - dx, x as f32 - dx + 1.0);
                // a column of 8 px wide bars, its integral over the pixel's span
                let bars = |u: f32| (u / 8.0).floor() * 4.0 + (u % 8.0).min(4.0);
                (bars(b) - bars(a)) * 120.0 + picture(x as f32, y as f32) * 0.5
            } else if cursor && (20..24).contains(&x) && (150..166).contains(&y) {
                250.0
            } else {
                30.0 + ((x / 16 + y / 16) % 2) as f32 * 20.0
            };
            v[o..o + 3].fill(value as u8);
        }
    }
    if dot {
        let o = ((77 * W + 141) * 4) as usize;
        v[o] ^= 0x40;
    }
    v
}

#[test]
#[ignore]
fn the_exact_held_test_finds_any_change_in_its_region_and_nothing_outside() {
    let Some(e) = engine() else { return };
    // held frames on: the change after a held drawing would be shown as drawn, the change after a repeat is not
    let opts = StreamOptions { held_frames: Some(HeldFrames::default()), ..Default::default() };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    assert!(s.set_held_test(HeldTest { region: Some([200, 0, 64, 10]), exact: Some(0) }).is_err(), "past the right");
    s.set_held_test(HeldTest { region: Some([64, 32, 128, 96]), exact: Some(0) }).unwrap();
    let accepted = desktop(0.0, false, false);
    write(&e, &s, 0, &accepted);
    let kind = |s: &mut Stream, frame: &[u8]| {
        write(&e, s, 1, frame);
        s.classify(&e.gpu, 0, 1).unwrap().block(&e.gpu).unwrap().kind
    };
    assert_eq!(kind(&mut s, &accepted), IntervalKind::Hold, "the same frame again");
    assert_eq!(kind(&mut s, &desktop(0.0, true, false)), IntervalKind::Hold, "only the cursor outside changed");
    assert_eq!(kind(&mut s, &desktop(0.0, false, true)), IntervalKind::Motion, "one pixel of the region changed");
    assert_eq!(kind(&mut s, &desktop(0.3, false, false)), IntervalKind::Motion, "the region's picture moved 0.3 px");
    s.set_held_test(HeldTest { region: None, exact: Some(0) }).unwrap();
    assert_eq!(kind(&mut s, &desktop(0.0, true, false)), IntervalKind::Motion, "the whole frame: the cursor counts");
    s.set_held_test(HeldTest { region: None, exact: Some(1) }).unwrap();
    assert_eq!(kind(&mut s, &desktop(0.0, true, false)), IntervalKind::Motion, "over the noise level");
    s.set_held_test(HeldTest::default()).unwrap();
    assert_eq!(kind(&mut s, &accepted), IntervalKind::Hold, "the sampled test of held_frames");
}

#[test]
#[ignore]
fn a_rigid_pan_keeps_thin_repeated_lines_aligned() {
    let Some(e) = engine() else { return };
    let panning = |shift: i32| {
        let mut rgb = Vec::new();
        for y in 0..H as i32 {
            let y = y - shift;
            for x in 0..W as i32 {
                let value = if (45..210).contains(&x) && (35..165).contains(&y) && y % 9 < 2 {
                    216
                } else if !(45..=210).contains(&x) && !(24..166).contains(&y) {
                    34 + ((x * 19 + y * 31).rem_euclid(79)) as u8
                } else {
                    let edge = x > 26 + y / 4 && y > 21 && y < 148 - x / 7;
                    if edge {
                        75
                    } else {
                        33
                    }
                };
                rgb.extend_from_slice(&[value, value, value, 255]);
            }
        }
        rgb
    };
    let mut opts = TexOptions::new(W, H);
    opts.repair = 2;
    opts.iw = 128;
    opts.ih = 96;
    for (mode, fast) in [(Mode::Realtime, false), (Mode::Realtime, true), (Mode::Video, false)] {
        opts.fast_render = fast;
        opts.linear_t = fast;
        let stream = StreamOptions { mode, cadence: mode == Mode::Video, ..StreamOptions::default() };
        let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, opts.clone(), &stream, None).unwrap();
        write(&e, &s, 0, &panning(0));
        write(&e, &s, 1, &panning(-8));
        s.push(&e.gpu, 0, 0.0).unwrap();
        s.push(&e.gpu, 1, 41.7).unwrap();
        if mode == Mode::Video {
            s.resolve_stats(&e.gpu).unwrap();
            write(&e, &s, 2, &panning(-16));
            s.push(&e.gpu, 2, 83.4).unwrap();
            s.resolve_stats(&e.gpu).unwrap();
        }
        assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
        let reference = panning(-4);
        let output = read_output(&e, &s, 0);
        let interior = (24 * W * 4) as usize..((H - 24) * W * 4) as usize;
        let error = mae(&output[interior.clone()], &reference[interior]);
        assert!(error < 1.0, "moving lines should match the known midpoint ({mode:?}, fast={fast}, MAE={error:.3})");
        let strip_bytes = (4 * W * 4) as usize;
        let top = mae(&output[..strip_bytes], &reference[..strip_bytes]);
        let bottom = mae(&output[output.len() - strip_bytes..], &reference[reference.len() - strip_bytes..]);
        assert!(
            top < 1.0 && bottom < 1.0,
            "pan edges should use available source ({mode:?}, fast={fast}, MAE={top:.3}/{bottom:.3})"
        );
    }
}

#[test]
#[ignore]
fn a_panned_line_with_different_contrast_stays_continuous() {
    let Some(e) = engine() else { return };
    let draw = |shift: u32, value: u8| {
        let mut rgba = frame(shift as f32);
        for pixel in rgba.as_chunks_mut::<4>().0 {
            let background = 16 + pixel[0] / 4 + pixel[1] / 8 + pixel[2] / 8;
            pixel[..3].fill(background);
        }
        for y in 48..140 {
            for x in (80 + shift)..(84 + shift) {
                let offset = ((y * W + x) * 4) as usize;
                rgba[offset..offset + 3].fill(value);
            }
        }
        rgba
    };
    let mut opts = TexOptions::new(W, H);
    opts.repair = 2;
    opts.iw = 128;
    opts.ih = 96;
    opts.fast_render = true;
    opts.linear_t = true;
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, opts, &StreamOptions::default(), None).unwrap();
    write(&e, &s, 0, &draw(0, 210));
    write(&e, &s, 1, &draw(8, 186));
    s.push(&e.gpu, 0, 0.0).unwrap();
    s.push(&e.gpu, 1, 41.7).unwrap();
    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    let output = read_output(&e, &s, 0);
    for y in 54..134 {
        let offset = ((y * W + 85) * 4) as usize;
        assert!(
            output[offset].abs_diff(198) < 8,
            "line at row {y} differs from the aligned midpoint: {}",
            output[offset]
        );
    }
}

#[test]
#[ignore = "requires a GPU"]
fn removed_slots_free_their_memory_and_come_back() {
    let Some(e) = engine() else { return };
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    let slot_bytes = u64::from(W) * u64::from(H) * 4;
    let (n_in, n_out) = (s.inputs(), s.outputs());
    assert!(n_in >= 4 && n_out >= 2);
    for i in 0..4 {
        write(&e, &s, i, &frame(8.0 * i as f32));
        s.push(&e.gpu, i, 41.7 * i as f64).unwrap();
    }
    assert_eq!(s.generate(&e.gpu, 0.5, 1).unwrap(), Generated::Written);
    let before = core.report().memory.frame_textures.live_bytes;
    assert!(s.remove_input(&e.gpu, 2).is_err(), "a slot of the frames the stream still reads stays");
    s.remove_input(&e.gpu, 0).unwrap();
    s.remove_output(&e.gpu, 1).unwrap();
    assert_eq!(core.report().memory.frame_textures.live_bytes, before - 2 * slot_bytes);
    assert!(s.remove_input(&e.gpu, 0).is_err(), "removed once");
    assert!(!s.has_input(0) && !s.has_output(1) && s.has_input(1));
    assert_eq!((s.inputs(), s.outputs()), (n_in, n_out), "the other slots keep their indices");
    let free: Vec<usize> = (0..n_in).filter(|&i| s.has_input(i) && !(1..4).contains(&i)).collect();
    assert_eq!(s.next_input(|_| false), free.first().copied(), "the ring skips a removed slot");
    assert!(s.generate(&e.gpu, 0.5, 1).is_err(), "nothing generates into a removed output");
    assert_eq!(s.add_input(&e.gpu), 0, "a new slot takes the removed index");
    assert_eq!(s.add_output(&e.gpu), 1);
    assert_eq!(core.report().memory.frame_textures.live_bytes, before);
    // slot 0 and output 1 were read and written before: their cached steps must not reach the old textures
    write(&e, &s, 0, &frame(32.0));
    s.push(&e.gpu, 0, 166.8).unwrap();
    assert_eq!(s.generate(&e.gpu, 0.5, 1).unwrap(), Generated::Written);
    let out = read_output(&e, &s, 1);
    let (to_mid, to_old) = (mae(&out, &frame(28.0)), mae(&out, &frame(12.0)));
    assert!(to_mid < 6.0 && to_mid < to_old, "the in-between of the new frame: {to_mid:.2} (old pair {to_old:.2})");
}

#[test]
#[ignore]
fn realtime_pushes_give_timestamped_intervals_and_mids() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    assert_eq!(s.warmup(), 2);
    let s0 = s.next_input(|_| false).unwrap();
    write(&e, &s, s0, &frame(0.0));
    assert!(s.push(&e.gpu, s0, 0.0).unwrap().interval.is_none(), "one frame is no interval");
    let s1 = s.next_input(|_| false).unwrap();
    assert_ne!(s0, s1);
    write(&e, &s, s1, &frame(8.0));
    let p = s.push(&e.gpu, s1, 41.7).unwrap();
    let iv = p.interval.expect("an interval after two frames");
    assert_eq!((iv.base, iv.start_pts, iv.end_pts, p.stats_pending), (s0, 0.0, 41.7, false));
    assert_eq!(s.generate(&e.gpu, 0.0, 0).unwrap(), Generated::SourceIsEnough);
    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    let (f0, f1, mid) = (frame(0.0), frame(8.0), frame(4.0));
    let out = read_output(&e, &s, 0);
    let (to_mid, to_f0, to_f1) = (mae(&out, &mid), mae(&out, &f0), mae(&out, &f1));
    eprintln!("MAE to the true middle {to_mid:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}");
    assert!(to_mid < to_f0 && to_mid < to_f1 && to_mid < 6.0, "the mid lies between its neighbours");
    let c = &s.report().counters;
    assert_eq!((c.pushes, c.pairs, c.mids, c.source_enough), (2, 1, 1, 1));
    let s2 = s.next_input(|_| false).unwrap();
    assert!(s2 != s0 && s2 != s1, "the ring never hands out a slot the generator still reads");
    assert_eq!(s.next_input(|slot| slot == s2), Some((s2 + 1) % 4), "nor one the host still shows");
    s.reset();
    assert_eq!(s.report().pushed, 0);
}

#[test]
#[ignore]
fn timed_push_and_generate_report_gpu_time() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    s.warm_up(&e.gpu).unwrap();
    e.gpu.wait();
    let s0 = s.next_input(|_| false).unwrap();
    write(&e, &s, s0, &frame(0.0));
    let (_, run) = s.push_timed(&e.gpu, s0, 0.0).unwrap();
    assert!(run.is_none(), "one frame runs no pair");
    let s1 = s.next_input(|_| false).unwrap();
    write(&e, &s, s1, &frame(8.0));
    let (p, run) = s.push_timed(&e.gpu, s1, 41.7).unwrap();
    assert!(p.interval.is_some());
    let pair_ms = run.map(|r| r.block(&e.gpu));
    let (g, run) = s.generate_timed(&e.gpu, 0.5, 0).unwrap();
    assert_eq!(g, Generated::Written);
    let mid_ms = run.map(|r| r.block(&e.gpu));
    eprintln!("pair {pair_ms:?} ms, mid {mid_ms:?} ms");
    if e.gpu.timestamps {
        let (pair_ms, mid_ms) = (pair_ms.unwrap(), mid_ms.unwrap());
        assert!(pair_ms.is_finite() && pair_ms > 0.0 && mid_ms.is_finite() && mid_ms > 0.0);
    } else {
        assert!(pair_ms.is_none() && mid_ms.is_none(), "no timestamp queries, no times");
    }
    assert_eq!(s.report().counters.mids, 1, "a timed generate counts like any other");
}

#[test]
#[ignore]
fn timing_pressure_never_changes_a_generated_frame() {
    let Some(e) = engine() else { return };
    let tex = TexOptions { iw: 128, ih: 96, fast_render: true, linear_t: true, ..TexOptions::new(W, H) };
    let opts = StreamOptions { outputs: 2, ..Default::default() };
    let mut timed = Stream::new(&e.gpu, &e.blob, &e.ops, tex.clone(), &opts, None).unwrap();
    let mut plain = Stream::new(&e.gpu, &e.blob, &e.ops, tex, &opts, None).unwrap();
    for s in [&mut timed, &mut plain] {
        for (i, shift) in [0.0, 8.0].into_iter().enumerate() {
            let slot = s.next_input(|_| false).unwrap();
            write(&e, s, slot, &frame(shift));
            s.push(&e.gpu, slot, i as f64 * 40.0).unwrap();
        }
    }
    let mut runs = Vec::new();
    for _ in 0..4 {
        let (written, run) = timed.generate_timed(&e.gpu, 0.25, 0).unwrap();
        assert_eq!(written, Generated::Written);
        if let Some(run) = run {
            runs.push(run);
        }
    }
    let (written, exhausted) = timed.generate_timed(&e.gpu, 0.75, 1).unwrap();
    assert_eq!(written, Generated::Written);
    assert!(exhausted.is_none(), "no new timing buffer is allocated under pressure");
    plain.generate(&e.gpu, 0.25, 0).unwrap();
    plain.generate(&e.gpu, 0.75, 1).unwrap();
    assert_eq!(read_output(&e, &timed, 0), read_output(&e, &plain, 0));
    assert_eq!(read_output(&e, &timed, 1), read_output(&e, &plain, 1));
    if e.gpu.timestamps {
        assert_eq!(runs.len(), 4);
        drop(runs.pop());
        assert!(timed.generate_timed(&e.gpu, 0.5, 1).unwrap().1.is_some(), "abandoned samples release their slot");
    }
}

#[test]
#[ignore]
fn linear_timing_reports_setup_once_for_each_pair() {
    let Some(e) = engine() else { return };
    if !e.gpu.timestamps {
        return;
    }
    let tex = TexOptions { iw: 128, ih: 96, fast_render: true, linear_t: true, ..TexOptions::new(W, H) };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, tex, &StreamOptions::default(), None).unwrap();
    s.warm_up(&e.gpu).unwrap();
    e.gpu.wait();
    for i in 0..5 {
        let slot = s.next_input(|_| false).unwrap();
        write(&e, &s, slot, &frame(i as f32 * 4.0));
        s.push(&e.gpu, slot, f64::from(i) * 40.0).unwrap();
        if i == 0 {
            continue;
        }
        let p = |s: &mut Stream, t| s.generate_timed(&e.gpu, t, 0).unwrap().1.unwrap().block_parts(&e.gpu).unwrap();
        let first = p(&mut s, 0.25);
        let later = p(&mut s, 0.75);
        assert!(first.setup_ms.unwrap() > 0.0);
        assert!(first.total_ms > first.frame_ms);
        assert_eq!(later.setup_ms, None);
        assert_eq!(later.total_ms, later.frame_ms);
    }
    assert!(s.frame_cost_ms(&e.gpu, 0).unwrap() > 0.0);
}

#[test]
#[ignore]
fn two_streams_share_one_engine() {
    let Some(e) = engine() else { return };
    let opts = StreamOptions::default();
    let mut a = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    let mut b = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    let run = |s: &mut Stream, dx0: f32, dx1: f32| {
        let s0 = s.next_input(|_| false).unwrap();
        write(&e, s, s0, &frame(dx0));
        s.push(&e.gpu, s0, 0.0).unwrap();
        let s1 = s.next_input(|_| false).unwrap();
        write(&e, s, s1, &frame(dx1));
        s.push(&e.gpu, s1, 41.7).unwrap();
        assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    };
    run(&mut a, 0.0, 8.0);
    let kernels = e.gpu.p.borrow().len();
    run(&mut b, 4.0, 8.0);
    assert_eq!(e.gpu.p.borrow().len(), kernels, "the second stream runs the kernels the first one compiled");
    let (out_a, out_b) = (read_output(&e, &a, 0), read_output(&e, &b, 0));
    let (to_a, to_b) = (mae(&out_a, &frame(4.0)), mae(&out_b, &frame(6.0)));
    eprintln!("MAE to the true middles {to_a:.2} and {to_b:.2}");
    assert!(to_a < 6.0 && to_b < 6.0, "each stream keeps its own frames and intervals");
    assert_eq!((a.report().counters.mids, b.report().counters.mids), (1, 1));
}

#[test]
#[ignore]
fn video_mode_has_one_frame_of_lookahead_and_cadence_statistics() {
    let Some(e) = engine() else { return };
    let opts = StreamOptions { mode: Mode::Video, cadence: true, inputs: 5, ..Default::default() };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &opts, None).unwrap();
    assert_eq!(s.warmup(), 3);
    let mut slots = Vec::new();
    for (i, (dx, pts)) in [(0.0, 0.0), (8.0, 41.7), (16.0, 83.4)].into_iter().enumerate() {
        let slot = s.next_input(|_| false).unwrap();
        write(&e, &s, slot, &frame(dx));
        let p = s.push(&e.gpu, slot, pts).unwrap();
        slots.push(slot);
        if i < 2 {
            assert!(p.interval.is_none(), "video mode waits for the lookahead frame");
        } else {
            let iv = p.interval.expect("the interval [f0, f1)");
            assert_eq!((iv.base, iv.start_pts, iv.end_pts), (slots[0], 0.0, 41.7));
            assert!(p.stats_pending, "cadence statistics are read back asynchronously");
            s.resolve_stats(&e.gpu).unwrap();
        }
    }
    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
    assert!(s.report().cadence);
}

#[test]
#[ignore = "requires a GPU"]
fn a_video_stream_starts_clean_after_its_warm_up() {
    use flyhigh_engine::{Model, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    let opts = StreamOptions { mode: Mode::Video, inputs: 5, ..Default::default() };
    let mut s = Stream::open(&core, &model, &SessionOptions::new(W, H), &opts).unwrap();
    s.warm_up(&e.gpu).unwrap();
    assert_eq!(s.probe_budget_ms(), 0.0, "nothing is left to settle");
    for i in 0..2 {
        let slot = s.next_input(|_| false).unwrap();
        write(&e, &s, slot, &frame(i as f32 * 8.0));
        let p = s.push(&e.gpu, slot, f64::from(i) * 41.7).unwrap();
        assert!(p.interval.is_none(), "push {i} pairs with a frame of the warm-up");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_classification_given_up_frees_its_readback() {
    let Some(e) = engine() else { return };
    let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, TexOptions::new(W, H), &StreamOptions::default(), None).unwrap();
    write(&e, &s, 0, &frame(0.0));
    write(&e, &s, 1, &frame(8.0));
    for i in 0..8 {
        let given_up = s.classify(&e.gpu, 0, 1);
        assert!(given_up.is_some(), "classification {i}: none is in flight");
        // one dropped while its mapping is on its way, the next with the mapping done
        if i % 2 == 1 {
            e.gpu.wait();
        }
    }
    s.classify(&e.gpu, 0, 1).expect("a free readback").block(&e.gpu).unwrap();
}

// an idle pair must still keep the static protection counting
#[test]
#[ignore]
fn frames_do_not_depend_on_the_pairs_left_out() {
    let Some(e) = engine() else { return };
    let picture = |i: u32| -> Vec<u8> {
        let mut v = vec![0u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let o = ((y * W + x) * 4) as usize;
                let u = (x as f32 - i as f32 * 3.0) * 0.11;
                let overlay = (40..120).contains(&x) && (20..60).contains(&y);
                let (r, g, b) = if overlay {
                    let on = (x / 3 + y / 2) % 2 == 0;
                    (if on { 235 } else { 20 }, if on { 235 } else { 20 }, 60)
                } else {
                    (
                        (128.0 + 100.0 * u.sin()) as u8,
                        (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.09).cos()) as u8,
                        (128.0 + 80.0 * (y as f32 * 0.13).sin()) as u8,
                    )
                };
                v[o..o + 4].copy_from_slice(&[r, g, b, 255]);
            }
        }
        v
    };
    let left_out = |i: u32| matches!(i, 2 | 3 | 6 | 7 | 8 | 12);
    for (fast, small) in [(true, true), (false, true), (false, false)] {
        // FH_Anchor counts only the pairs the network runs on: it needs their motion
        let mut opts = TexOptions { anchor: false, ..TexOptions::new(W, H) };
        opts.keep_static = true;
        opts.static_frames = 3;
        opts.fast_render = fast;
        opts.linear_t = fast;
        if small {
            opts.iw = 128;
            opts.ih = 96;
        }
        let frames = |idle: bool| -> (Vec<Vec<u8>>, u64) {
            let mut s = Stream::new(&e.gpu, &e.blob, &e.ops, opts.clone(), &StreamOptions::default(), None).unwrap();
            let mut out = Vec::new();
            for i in 0..16u32 {
                let slot = (i % 3) as usize;
                write(&e, &s, slot, &picture(i));
                let pts = i as f64 * 16.7;
                if idle && left_out(i) {
                    assert!(s.push_idle(&e.gpu, slot, pts).unwrap().interval.is_none());
                    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::SourceIsEnough);
                    continue;
                }
                let pushed = s.push(&e.gpu, slot, pts).unwrap();
                if i > 0 {
                    // also right after an idle push: the frame it took is where this interval starts
                    let interval = pushed.interval.expect("the second frame on closes an interval");
                    assert_eq!((interval.base, interval.start_pts), (((i - 1) % 3) as usize, (i - 1) as f64 * 16.7));
                }
                if i > 0 && !left_out(i) {
                    assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
                    out.push(read_output(&e, &s, 0));
                }
            }
            assert_eq!(s.counters().pushes, 16);
            (out, s.counters().pairs_idle)
        };
        let (every, none_idle) = frames(false);
        let (around, idle) = frames(true);
        assert_eq!((none_idle, idle), (0, 6));
        assert_eq!(every.len(), around.len());
        for (i, (a, b)) in every.iter().zip(&around).enumerate() {
            assert!(a == b, "generated frame {i} differs (fast={fast}, small={small})");
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_report_says_which_render_decisions_are_in_effect() {
    use flyhigh_engine::{Blend, Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let fast = SessionOptions {
        internal: Internal::Size(352, 80),
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        ..SessionOptions::new(704, 160)
    };
    let open = |dir: &str, session: &SessionOptions, mode: Mode| {
        let model = Model::from_dir(&models.join(dir)).unwrap();
        let opts = StreamOptions { mode, inputs: 0, outputs: 0, ..Default::default() };
        let r = Stream::open(&core, &model, session, &opts).unwrap().report();
        (r.blend, r.pin, r.contrail, r.k)
    };
    assert_eq!(open("flyhighfg2", &fast, Mode::Realtime), (Blend::FhV1, true, true, 1));
    assert_eq!(open("", &fast, Mode::Realtime), (Blend::FhV1, true, false, 2), "FlyHighFG has no plane of phases");
    assert_eq!(open("flyhighfg2", &fast, Mode::Video), (Blend::Soft, false, false, 1), "video mode keeps soft");
    let exact = SessionOptions { fast_render: false, linear_t: false, internal: Internal::Frame, ..fast.clone() };
    let (blend, pin, ..) = open("flyhighfg2", &exact, Mode::Realtime);
    assert_eq!((blend, pin), (Blend::Soft, false), "FH_V1 and FH_Pin need the fast render");
    let model = Model::from_dir(&models.join("flyhighfg2")).unwrap();
    let session = flyhigh_engine::Session::new(&core, &model, &fast).unwrap().report();
    assert!(!session.contrail, "a Core session cannot tell which pair came before");
    assert!(session.dropped.is_empty(), "{:?}", session.dropped);
}

/// An option that needs another one is left out with its name and what it needs in the report, by a session and a
/// stream alike, and what the report names is what does not run.
#[test]
#[ignore = "requires a GPU"]
fn the_report_names_the_options_that_are_left_out() {
    use flyhigh_engine::{Dropped, Internal, Model, Session, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let model = Model::from_dir(&models.join("flyhighfg2s")).unwrap();
    let asked = SessionOptions {
        internal: Internal::Size(352, 160),
        fast_render: true,
        crosswind: true,
        vernier: true,
        nearest_source: true,
        ..SessionOptions::new(704, 320)
    };
    let needs = |list: &[Dropped], option: &str| {
        list.iter()
            .find(|d| d.option == option)
            .map(|d| d.needs.iter().map(String::as_str).collect::<Vec<_>>().join("+"))
    };
    let realtime = StreamOptions { inputs: 0, outputs: 0, ..Default::default() };
    for linear_t in [false, true] {
        let o = SessionOptions { linear_t, ..asked.clone() };
        let s = Session::new(&core, &model, &o).unwrap().report();
        let st = Stream::open(&core, &model, &o, &realtime).unwrap().report();
        assert_eq!((s.crosswind, s.vernier, st.crosswind, st.vernier), (linear_t, linear_t, linear_t, linear_t));
        for list in [&s.dropped, &st.dropped] {
            let want = (!linear_t).then(|| "linear_t".to_string());
            assert_eq!((needs(list, "crosswind"), needs(list, "vernier")), (want.clone(), want), "{list:?}");
            assert_eq!(needs(list, "nearest_source").as_deref(), Some("fast_render off"));
        }
        assert!(!s.nearest_source);
    }
    let video = StreamOptions { mode: Mode::Video, ..realtime.clone() };
    let r = Stream::open(&core, &model, &asked, &video).unwrap().report();
    assert!(!r.pin && needs(&r.dropped, "pin").as_deref() == Some("mode realtime"), "{:?}", r.dropped);
    let cadence = StreamOptions { cadence: true, ..realtime };
    let r = Stream::open(&core, &model, &asked, &cadence).unwrap().report();
    assert!(!r.cadence && needs(&r.dropped, "cadence").as_deref() == Some("mode video"), "{:?}", r.dropped);
}

/// What `gpu_times` tells a host a source frame costs, its pair and (factor - 1) in-betweens, is what the GPU spends
/// on it: the push and every in-between timed and awaited. With `linear_t`, and on FlyHighFG2's exact render, the
/// t-dependent network runs once a pair with the first in-between.
#[test]
#[ignore = "requires a GPU"]
fn the_gpu_times_of_a_source_frame_add_up_to_its_work() {
    use flyhigh_engine::{Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    // a software device's times are the CPU's, shared with whatever else runs: some ten per cent apart run to run
    if !e.gpu.timestamps || e.gpu.adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        eprintln!("skipped: no GPU timestamps");
        return;
    }
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let model = Model::from_dir(&root.join("flyhighfg2")).unwrap();
    let n = 4u32;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    for fast in [true, false] {
        let session = SessionOptions {
            fast_render: fast,
            linear_t: fast,
            precise_motion: PreciseMotion::Off,
            ..SessionOptions::new(W, H)
        };
        let opts = StreamOptions { outputs: n - 1, ..Default::default() };
        let mut s = Stream::open(&core, &model, &session, &opts).unwrap();
        for slot in 0..4 {
            write(&e, &s, slot, &frame(6.0 * slot as f32));
        }
        // every other source frame timed and awaited, the ones between told by `gpu_times`
        s.set_gpu_timing(true);
        let (mut spent, mut pairs, mut mids, mut seen) = (Vec::new(), Vec::new(), Vec::new(), (0, 0));
        for i in 0..28 {
            let pts = i as f64 * 16.7;
            if i % 2 == 0 {
                let mut runs: Vec<_> = s.push_timed(&e.gpu, i % 4, pts).unwrap().1.into_iter().collect();
                for f in (1..n).filter(|_| i > 0) {
                    runs.extend(s.generate_timed(&e.gpu, f as f32 / n as f32, (f - 1) as usize).unwrap().1);
                }
                let ms: f64 = runs.into_iter().map(|r| r.block(&e.gpu)).sum();
                if i >= 8 {
                    spent.push(ms);
                }
                continue;
            }
            s.push(&e.gpu, i % 4, pts).unwrap();
            for f in 1..n {
                s.generate(&e.gpu, f as f32 / n as f32, (f - 1) as usize).unwrap();
            }
            e.gpu.wait();
            let t = s.gpu_times(&e.gpu);
            if i >= 8 && t.pairs > seen.0 {
                pairs.push(t.pair_ms.unwrap());
            }
            if i >= 8 && t.mids > seen.1 {
                mids.push(t.mid_ms.unwrap());
            }
            seen = (t.pairs, t.mids);
        }
        let (told, total) = (median(pairs) + f64::from(n - 1) * median(mids), median(spent));
        assert!((told / total - 1.0).abs() < 0.1, "fast render {fast}: told {told:.3} ms, spent {total:.3}");
    }
}

#[test]
#[ignore = "requires a GPU"]
fn a_pair_pushed_in_slices_gives_the_frames_of_a_whole_pair() {
    use flyhigh_engine::{Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    // a moving picture under a still overlay, so static protection and the state carried between pairs take part
    let picture = |i: u32| -> Vec<u8> {
        let mut v = vec![0u8; (W * H * 4) as usize];
        for y in 0..H {
            for x in 0..W {
                let o = ((y * W + x) * 4) as usize;
                let u = (x as f32 - i as f32 * 5.0) * 0.09;
                let on = (40..120).contains(&x) && (20..60).contains(&y) && (x / 3 + y / 2) % 2 == 0;
                v[o] = if on { 235 } else { (128.0 + 100.0 * u.sin()) as u8 };
                v[o + 1] = (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.09).cos()) as u8;
                v[o + 2] = (128.0 + 80.0 * (y as f32 * 0.13 + u * 0.3).sin()) as u8;
                v[o + 3] = 255;
            }
        }
        v
    };
    // FH_Crosswind and FH_Vernier read planes the pair makes
    for (dir, fast, shifts) in [("flyhighfg2", true, true), ("flyhighfg2", false, false), ("", true, false)] {
        let model = Model::from_dir(&models.join(dir)).unwrap();
        let session = SessionOptions {
            internal: Internal::Size(128, 96),
            k: 1,
            fast_render: fast,
            linear_t: fast,
            precise_motion: PreciseMotion::Off,
            crosswind: shifts,
            vernier: shifts,
            ..SessionOptions::new(W, H)
        };
        let frames = |slices: u32| {
            let mut s = Stream::open(&core, &model, &session, &StreamOptions::default()).unwrap();
            s.set_pair_slices(slices);
            let (mut out, mut costs) = (Vec::new(), Vec::new());
            for i in 0..14u32 {
                let slot = (i % 3) as usize;
                write(&e, &s, slot, &picture(i));
                let pts = i as f64 * 41.7;
                // a timed run resolves once the last slice is out: blocked on after the generate
                let run = if i % 3 == 1 {
                    s.push_timed(&e.gpu, slot, pts).unwrap().1
                } else {
                    s.push(&e.gpu, slot, pts).unwrap();
                    None
                };
                match i % 4 {
                    1 => {
                        while s.slices_left() > 0 {
                            s.slice();
                        }
                    }
                    2 => {
                        s.slice();
                    }
                    3 if i == 7 => {
                        // a seek with slices left: they go first, so later pairs see the state of a whole one
                        s.reset();
                        costs.push(run.map(|r| r.block(&e.gpu)));
                        continue;
                    }
                    // the generate submits the slices left first
                    _ => {}
                }
                if s.report().pushed >= 2 {
                    for (o, t) in [(0, 0.25), (1, 0.75)] {
                        assert_eq!(s.generate(&e.gpu, t, o).unwrap(), Generated::Written);
                        out.push(read_output(&e, &s, o));
                    }
                }
                costs.push(run.map(|r| r.block(&e.gpu)));
            }
            (out, costs, s.report())
        };
        let (whole, _, _) = frames(1);
        let (sliced, costs, report) = frames(5);
        assert_eq!((report.crosswind, report.vernier), (shifts, shifts));
        assert_eq!(whole.len(), sliced.len());
        for (i, (a, b)) in whole.iter().zip(&sliced).enumerate() {
            assert!(a == b, "frame {i} of a sliced pair differs ({dir:?}, fast render {fast})");
        }
        // on Metal a timed pair goes out whole (its timestamps resolve in a later submit): the five timed ones here
        let sliced = if cfg!(target_os = "macos") { 7 } else { 10 };
        assert!(report.counters.pairs_sliced >= sliced, "{:?}", report.counters);
        assert_eq!(report.pair_slices, 5);
        if e.gpu.timestamps {
            assert!(report.slice_costs, "the first sliced pair measured what each step costs");
            assert!(
                costs.iter().flatten().any(|ms| ms.is_finite() && *ms > 0.0),
                "a timed sliced push times all its slices: {costs:?}"
            );
        }
    }
}

#[test]
#[ignore = "requires a GPU"]
fn the_global_match_in_parts_gives_the_frames_of_one_dispatch() {
    use flyhigh_engine::{Internal, Model, PreciseMotion, SessionOptions};
    let e = engine().expect("a GPU is required for this test");
    let core = flyhigh_engine::Engine::from_shared(e.gpu.clone());
    let models = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models");
    let model = Model::from_dir(&models.join("flyhighfg2")).unwrap();
    // 48 x 24 cells of 16 px: enough workgroups for the match to run in two parts
    let (w, h) = (768u32, 384u32);
    let picture = |i: u32| -> Vec<u8> {
        let mut v = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let o = ((y * w + x) * 4) as usize;
                let u = (x as f32 - i as f32 * 7.0) * 0.06;
                v[o..o + 4].copy_from_slice(&[
                    (128.0 + 100.0 * u.sin()) as u8,
                    (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.05).cos()) as u8,
                    (128.0 + 80.0 * (y as f32 * 0.09 + u * 0.3).sin()) as u8,
                    255,
                ]);
            }
        }
        v
    };
    let session = SessionOptions {
        internal: Internal::Frame,
        k: 1,
        fast_render: true,
        linear_t: true,
        precise_motion: PreciseMotion::Off,
        ..SessionOptions::new(w, h)
    };
    let frames = |slices: u32| {
        let mut s = Stream::open(&core, &model, &session, &StreamOptions::default()).unwrap();
        s.set_pair_slices(slices);
        let mut out = Vec::new();
        for i in 0..5u32 {
            let slot = (i % 3) as usize;
            let tex = s.input_texture(slot);
            e.gpu.queue.write_texture(
                tex.as_image_copy(),
                &picture(i),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w * 4), rows_per_image: None },
                tex.size(),
            );
            s.push(&e.gpu, slot, i as f64 * 41.7).unwrap();
            while s.slices_left() > 0 {
                s.slice();
            }
            if i > 0 {
                assert_eq!(s.generate(&e.gpu, 0.5, 0).unwrap(), Generated::Written);
                let stage = e.gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (w * h * 4) as u64,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                let mut enc = e.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                enc.copy_texture_to_buffer(
                    s.output_texture(0).as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: &stage,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(w * 4),
                            rows_per_image: None,
                        },
                    },
                    s.output_texture(0).size(),
                );
                e.gpu.queue.submit(Some(enc.finish()));
                out.push(Readback::new(stage, Box::new(|d: &[u8]| d.to_vec()), None).block(&e.gpu).unwrap());
            }
        }
        (out, s.report().counters.pairs_sliced)
    };
    let (whole, _) = frames(1);
    let (parts, sliced) = frames(6);
    assert_eq!(sliced, 4, "every pair went out in slices");
    for (i, (a, b)) in whole.iter().zip(&parts).enumerate() {
        assert!(a == b, "frame {i}: the match in parts differs from one dispatch");
    }
}
