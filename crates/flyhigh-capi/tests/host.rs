// What a capture host, a player or a game-streaming client asks around its frames, over C. The tests that need a GPU
// are ignored by default.
use flyhigh::{
    fh_adapters_json, fh_engine_compiled_kernels_json, fh_engine_create, fh_engine_destroy, fh_engine_estimate,
    fh_engine_info, fh_engine_lost, fh_engine_options_default, fh_engine_precompile, fh_last_error_code,
    fh_model_destroy, fh_model_load, fh_pacer_create, fh_pacer_destroy, fh_pacer_options_default, fh_pacer_report_json,
    fh_session_options_default, fh_stream_classified, fh_stream_classify_begin, fh_stream_create, fh_stream_destroy,
    fh_stream_generate, fh_stream_gpu_times, fh_stream_measure_costs, fh_stream_measure_costs_begin,
    fh_stream_measure_costs_step, fh_stream_next_input, fh_stream_options_default, fh_stream_push, fh_stream_read_rgba,
    fh_stream_report_json, fh_stream_set_gpu_timing, fh_stream_warm_up, fh_stream_warm_up_begin,
    fh_stream_warm_up_step, fh_stream_write_rgba, fh_version, FhClassification, FhCosts, FhEngineOptions, FhGpuTimes,
    FhPush, FhSessionOptions, FH_ERROR_BUFFER_TOO_SMALL, FH_ERROR_DEVICE_LOST, FH_ERROR_FAILED,
};
use flyhigh_engine::{Engine, Model};
use std::ffi::{c_char, CStr, CString};
use std::time::{Duration, Instant};

const W: u32 = 256;
const H: u32 = 192;

fn last_error() -> String {
    unsafe { CStr::from_ptr(flyhigh::fh_last_error()) }.to_string_lossy().to_string()
}

fn frame(dx: f32) -> Vec<u8> {
    let mut v = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let u = (x as f32 - dx) * 0.07;
            let o = ((y * W + x) * 4) as usize;
            v[o] = (128.0 + 100.0 * u.sin()) as u8;
            v[o + 1] = (128.0 + 100.0 * (u * 0.7 + y as f32 * 0.05).cos()) as u8;
            v[o + 2] = (128.0 + 90.0 * (u + y as f32 * 0.05).sin()) as u8;
            v[o + 3] = 255;
        }
    }
    v
}

fn json(write: impl Fn(*mut c_char, usize) -> i32) -> serde_json::Value {
    let mut buf = vec![0u8; 1 << 16];
    let n = write(buf.as_mut_ptr() as *mut c_char, buf.len());
    assert!(n > 0, "{}", last_error());
    serde_json::from_slice(&buf[..n as usize]).unwrap()
}

fn engine(adapter: Option<&CString>) -> Option<*mut Engine> {
    let o =
        FhEngineOptions { adapter: adapter.map_or(std::ptr::null(), |a| a.as_ptr()), ..fh_engine_options_default() };
    let e = unsafe { fh_engine_create(&o) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return None;
    }
    Some(e)
}

fn model() -> *mut Model {
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
    m
}

#[test]
fn the_version_is_the_release() {
    let v = unsafe { CStr::from_ptr(fh_version()) }.to_str().unwrap();
    assert_eq!(v, flyhigh_engine::VERSION);
    assert_eq!(v.split('.').count(), 3, "{v}");
}

#[test]
fn a_buffer_too_small_is_told_apart_from_other_failures() {
    let p = unsafe { fh_pacer_create(&fh_pacer_options_default()) };
    let mut small = [0u8; 8];
    assert_eq!(unsafe { fh_pacer_report_json(p, small.as_mut_ptr() as *mut c_char, small.len()) }, -1);
    assert_eq!(fh_last_error_code(), FH_ERROR_BUFFER_TOO_SMALL, "{}", last_error());
    assert!(last_error().contains("needed"), "{}", last_error());
    assert_eq!(unsafe { fh_pacer_report_json(p, std::ptr::null_mut(), 0) }, -1);
    assert_eq!(fh_last_error_code(), FH_ERROR_FAILED, "{}", last_error());
    unsafe { fh_pacer_destroy(p) };
}

#[test]
fn an_adapter_selector_that_names_nothing_is_refused() {
    for (sel, message) in [("luid:zz", "16 hex digits"), ("uuid:12", "32 hex digits")] {
        let sel = CString::new(sel).unwrap();
        let o = FhEngineOptions { adapter: sel.as_ptr(), ..fh_engine_options_default() };
        let mut buf = vec![0u8; 4096];
        assert_eq!(unsafe { fh_adapters_json(&o, buf.as_mut_ptr() as *mut c_char, buf.len()) }, -1);
        assert!(last_error().contains(message), "{}", last_error());
    }
}

/// The list a settings screen shows: every adapter with the selector that picks it; the engine made with an entry's
/// selector reports that entry as its adapter, and a selector of no adapter fails with the list.
#[test]
#[ignore]
fn the_adapters_listed_are_the_ones_an_engine_runs_on() {
    let list = json(|b, c| unsafe { fh_adapters_json(std::ptr::null(), b, c) });
    eprintln!("{list:#}");
    let list = list.as_array().unwrap();
    assert!(!list.is_empty());
    for entry in list {
        let selector = entry["selector"].as_str().unwrap();
        assert!(["luid:", "uuid:"].iter().any(|p| selector.starts_with(p)) || selector.contains(':'), "{selector}");
    }
    let first = CString::new(list[0]["selector"].as_str().unwrap()).unwrap();
    let Some(e) = engine(Some(&first)) else { return };
    let info = json(|b, c| unsafe { fh_engine_info(e, b, c) });
    eprintln!("{info:#}");
    assert_eq!(info["adapter"]["selector"], list[0]["selector"]);
    assert!(info["skipped"].as_array().unwrap().is_empty(), "the first adapter tried made a device");
    unsafe { fh_engine_destroy(e) };

    let none = CString::new("uuid:00000000000000000000000000000000").unwrap();
    let o = FhEngineOptions { adapter: none.as_ptr(), ..fh_engine_options_default() };
    assert!(unsafe { fh_engine_create(&o) }.is_null());
    assert!(last_error().contains("no adapter matches"), "{}", last_error());
}

/// The kernels one engine compiled, recorded and handed to the next one a name a call: each call compiles one, a
/// name compiled before or unknown compiles none, and the stream opened after compiles nothing new.
#[test]
#[ignore]
fn a_c_host_precompiles_what_an_earlier_run_compiled() {
    let names = |e: *mut Engine| -> Vec<String> {
        let list = json(|b, c| unsafe { fh_engine_compiled_kernels_json(e, b, c) });
        list.as_array().unwrap().iter().map(|n| n.as_str().unwrap().to_string()).collect()
    };
    // one stage and no autotune: the compiles are all a software renderer spends its time on here
    let so = FhSessionOptions { k: 1, precise_motion: 0, ..fh_session_options_default(W, H) };
    let sto = fh_stream_options_default();
    let quick = || {
        let e = unsafe { fh_engine_create(&FhEngineOptions { autotune: 0, ..fh_engine_options_default() }) };
        (!e.is_null()).then_some(e)
    };
    let m = model();
    let Some(e) = quick() else { return };
    let st = unsafe { fh_stream_create(e, m, &so, &sto) };
    assert!(!st.is_null(), "{}", last_error());
    assert_eq!(unsafe { fh_stream_warm_up(st, e) }, 0, "{}", last_error());
    let recorded = names(e);
    assert!(recorded.len() > 10, "{recorded:?}");
    let mut short = [0 as c_char; 4];
    assert_eq!(unsafe { fh_engine_compiled_kernels_json(e, short.as_mut_ptr(), short.len()) }, -1);
    assert_eq!(fh_last_error_code(), FH_ERROR_BUFFER_TOO_SMALL);
    unsafe {
        fh_stream_destroy(st);
        fh_engine_destroy(e);
    }

    let e = quick().unwrap();
    assert!(names(e).is_empty(), "a new engine has compiled nothing");
    let c_names: Vec<CString> = recorded.iter().map(|n| CString::new(n.as_str()).unwrap()).collect();
    for n in &c_names {
        assert_eq!(unsafe { fh_engine_precompile(e, &n.as_ptr(), 1) }, 1, "{n:?}: {}", last_error());
    }
    let all: Vec<*const c_char> = c_names.iter().map(|n| n.as_ptr()).collect();
    assert_eq!(unsafe { fh_engine_precompile(e, all.as_ptr(), all.len()) }, 0, "compiled before");
    let unknown = CString::new("not a kernel").unwrap();
    assert_eq!(unsafe { fh_engine_precompile(e, &unknown.as_ptr(), 1) }, 0, "unknown names are skipped");
    assert_eq!(unsafe { fh_engine_precompile(e, std::ptr::null(), 0) }, 0);
    let st = unsafe { fh_stream_create(e, m, &so, &sto) };
    assert!(!st.is_null(), "{}", last_error());
    assert_eq!(unsafe { fh_stream_warm_up(st, e) }, 0, "{}", last_error());
    let (mut before, mut after) = (recorded.clone(), names(e));
    before.sort();
    after.sort();
    assert_eq!(after, before, "the stream compiled nothing the list did not have");
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

/// The warm-up and the measurement of costs in steps: the stream takes no frames until the last, which leaves it as the
/// blocking calls do.
#[test]
#[ignore]
fn a_c_host_warms_up_and_measures_in_steps() {
    let Some(e) = engine(None) else { return };
    let m = model();
    let st = unsafe { fh_stream_create(e, m, &fh_session_options_default(W, H), &fh_stream_options_default()) };
    assert!(!st.is_null(), "{}", last_error());
    let mut push = FhPush { ready: 0, base_slot: 0, stats_pending: 0, start_pts: 0.0, end_pts: 0.0 };
    let mut drive = |step: &mut dyn FnMut() -> i32| {
        let mut counts = [0; 3];
        loop {
            let r = step();
            assert!(r >= 0, "{}", last_error());
            counts[r as usize] += 1;
            if r == 2 {
                return counts;
            }
            assert_eq!(unsafe { fh_stream_push(st, e, 0, 0.0, &mut push) }, -1, "no frames meanwhile");
            if r == 0 {
                std::thread::sleep(Duration::from_micros(200));
            }
        }
    };
    assert_eq!(unsafe { fh_stream_warm_up_begin(st, e) }, 0, "{}", last_error());
    let warm = drive(&mut || unsafe { fh_stream_warm_up_step(st, e) });
    let mut costs = FhCosts { pair_ms: 0.0, mid_ms: 0.0, bytes: 0 };
    assert_eq!(unsafe { fh_stream_measure_costs_begin(st, e) }, 0, "{}", last_error());
    let measure = drive(&mut || unsafe { fh_stream_measure_costs_step(st, e, &mut costs) });
    eprintln!("warm-up steps (waiting, working, done) {warm:?}, measuring {measure:?}: {costs:?}");
    assert!(costs.bytes > 0 && (costs.pair_ms > 0.0 || costs.pair_ms.is_nan()), "{costs:?}");
    let slot = unsafe { fh_stream_next_input(st, std::ptr::null(), 0) };
    assert_eq!(unsafe { fh_stream_push(st, e, slot as u32, 0.0, &mut push) }, 0, "{}", last_error());
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

/// A host's whole loop runs without a blocking call: the classification and the GPU times come back on later calls.
#[test]
#[ignore]
fn a_c_host_classifies_and_times_its_stream_without_waiting() {
    let Some(e) = engine(None) else { return };
    let m = model();
    let st = unsafe { fh_stream_create(e, m, &fh_session_options_default(W, H), &fh_stream_options_default()) };
    assert!(!st.is_null(), "{}", last_error());
    assert_eq!(unsafe { fh_stream_warm_up(st, e) }, 0, "{}", last_error());
    assert_eq!(unsafe { fh_stream_set_gpu_timing(st, 1) }, 0);
    let mut times = FhGpuTimes { pair_ms: 0.0, mid_ms: 0.0, pairs: 0, mids: 0 };
    let mut class = FhClassification { kind: 9, mean: 0.0, max: 0.0, black: 0, motion: 0.0 };
    let mut push = FhPush { ready: 0, base_slot: 0, stats_pending: 0, start_pts: 0.0, end_pts: 0.0 };
    assert_eq!(unsafe { fh_stream_classified(st, e, &mut class) }, -1, "no classification started");
    let (mut previous, mut slowest) = (None, Duration::ZERO);
    for i in 0..6 {
        let slot = unsafe { fh_stream_next_input(st, std::ptr::null(), 0) };
        let f = frame(4.0 * i as f32);
        assert_eq!(unsafe { fh_stream_write_rgba(st, e, slot as u32, f.as_ptr(), f.len()) }, 0);
        let start = Instant::now();
        if let Some(p) = previous {
            assert_eq!(unsafe { fh_stream_classify_begin(st, e, p, slot as u32) }, 1, "{}", last_error());
            assert_eq!(unsafe { fh_stream_classify_begin(st, e, p, slot as u32) }, -1, "one at a time");
            let mut polls = 0;
            while unsafe { fh_stream_classified(st, e, &mut class) } == 0 {
                polls += 1;
                std::thread::sleep(Duration::from_millis(1));
            }
            eprintln!("classified after {polls} polls: {class:?}");
            assert_eq!(class.kind, 0, "a 4 px move of the pattern is motion");
        }
        assert_eq!(unsafe { fh_stream_push(st, e, slot as u32, i as f64 * 16.7, &mut push) }, 0, "{}", last_error());
        if push.ready == 1 {
            assert_eq!(unsafe { fh_stream_generate(st, e, 0.5, 0) }, 1, "{}", last_error());
        }
        assert_eq!(unsafe { fh_stream_gpu_times(st, e, &mut times) }, 0);
        slowest = slowest.max(start.elapsed());
        previous = Some(slot as u32);
    }
    let deadline = Instant::now() + Duration::from_secs(20);
    while (times.pairs < 5 || times.mids < 5) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(unsafe { fh_stream_gpu_times(st, e, &mut times) }, 0);
    }
    eprintln!("{times:?}; the slowest frame's calls took {slowest:?}");
    let info = json(|b, c| unsafe { fh_engine_info(e, b, c) });
    if info["timestamps"] == true {
        assert_eq!((times.pairs, times.mids), (5, 5), "every pair and in-between came back");
        assert!(times.pair_ms > 0.0 && times.mid_ms > 0.0, "{times:?}");
        let report = json(|b, c| unsafe { fh_stream_report_json(st, b, c) });
        assert_eq!(report["costs"]["pair_ms"], times.pair_ms, "the report shows the latest");
    } else {
        assert_eq!((times.pairs, times.mids), (0, 0), "a device without timestamps times nothing");
    }
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

/// The estimate knows a stream's memory before it opens and its times once a stream of the same options measured
/// them on this device.
#[test]
#[ignore]
fn the_estimate_is_what_a_stream_of_those_options_measured() {
    let Some(e) = engine(None) else { return };
    let m = model();
    let (so, sto) = (fh_session_options_default(W, H), fh_stream_options_default());
    let mut before = FhCosts { pair_ms: 0.0, mid_ms: 0.0, bytes: 0 };
    assert_eq!(unsafe { fh_engine_estimate(e, m, &so, std::ptr::null(), &mut before) }, 0, "{}", last_error());
    eprintln!("estimate before any stream: {before:?}");
    assert!(before.pair_ms.is_nan() && before.mid_ms.is_nan(), "no time is guessed");
    assert!(before.bytes > (W * H * 4 * 8) as u64, "the plans and the 8 slots: {before:?}");

    let st = unsafe { fh_stream_create(e, m, &so, &sto) };
    assert!(!st.is_null(), "{}", last_error());
    assert_eq!(unsafe { fh_stream_warm_up(st, e) }, 0, "{}", last_error());
    let mut measured = FhCosts { pair_ms: 0.0, mid_ms: 0.0, bytes: 0 };
    let start = Instant::now();
    assert_eq!(unsafe { fh_stream_measure_costs(st, e, &mut measured) }, 0, "{}", last_error());
    eprintln!("measured in {:?}: {measured:?}", start.elapsed());
    assert!(measured.pair_ms > 0.0 && measured.mid_ms > 0.0, "{measured:?}");
    let report = json(|b, c| unsafe { fh_stream_report_json(st, b, c) });
    assert_eq!(report["costs"]["bytes"], measured.bytes);

    let mut after = FhCosts { pair_ms: 0.0, mid_ms: 0.0, bytes: 0 };
    assert_eq!(unsafe { fh_engine_estimate(e, m, &so, &sto, &mut after) }, 0, "{}", last_error());
    assert_eq!((after.pair_ms, after.mid_ms, after.bytes), (measured.pair_ms, measured.mid_ms, measured.bytes));
    let mut bad = so;
    bad.k = 9;
    assert_eq!(unsafe { fh_engine_estimate(e, m, &bad, &sto, &mut after) }, -1);
    assert!(last_error().contains('k'), "{}", last_error());
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
}

/// A lost device fails the calls on it with an error, never a crash or a hang, `fh_engine_lost` says so, and
/// everything made on it can still be destroyed. `Device::destroy` stands in for a driver reset.
#[test]
#[ignore]
fn a_lost_device_fails_calls_and_says_so() {
    lose_the_device(&fh_session_options_default(W, H));
}

#[test]
#[ignore]
fn a_lost_device_fails_calls_with_fh_crosswind_and_fh_vernier() {
    lose_the_device(&FhSessionOptions {
        fast_render: 1,
        linear_t: 1,
        crosswind: 1,
        vernier: 1,
        ..fh_session_options_default(W, H)
    });
}

fn lose_the_device(so: &FhSessionOptions) {
    let Some(e) = engine(None) else { return };
    let m = model();
    let st = unsafe { fh_stream_create(e, m, so, &fh_stream_options_default()) };
    assert!(!st.is_null(), "{}", last_error());
    let mut push = FhPush { ready: 0, base_slot: 0, stats_pending: 0, start_pts: 0.0, end_pts: 0.0 };
    for (slot, pts) in [(0u32, 0.0), (1, 16.7)] {
        let f = frame(slot as f32 * 4.0);
        assert_eq!(unsafe { fh_stream_write_rgba(st, e, slot, f.as_ptr(), f.len()) }, 0);
        assert_eq!(unsafe { fh_stream_push(st, e, slot, pts, &mut push) }, 0, "{}", last_error());
    }
    assert_eq!(unsafe { fh_stream_generate(st, e, 0.5, 0) }, 1, "{}", last_error());
    assert_eq!(unsafe { fh_engine_lost(e) }, 0);
    let f = frame(0.0);

    unsafe { (*e).gpu().device.destroy() };
    let start = Instant::now();
    let mut lost = 0;
    while lost == 0 && start.elapsed() < Duration::from_secs(10) {
        lost = unsafe { fh_engine_lost(e) };
    }
    assert_eq!(lost, 1, "the loss shows");
    assert_eq!(fh_last_error_code(), FH_ERROR_DEVICE_LOST);
    eprintln!("{}", last_error());
    let mut out = vec![0u8; f.len()];
    let calls = [
        unsafe { fh_stream_write_rgba(st, e, 2, f.as_ptr(), f.len()) },
        unsafe { fh_stream_push(st, e, 2, 33.4, &mut push) },
        unsafe { fh_stream_generate(st, e, 0.5, 0) },
        unsafe { fh_stream_read_rgba(st, e, 0, out.as_mut_ptr(), out.len()) },
    ];
    assert_eq!(calls, [-1; 4], "every call on the lost device fails");
    assert_eq!(fh_last_error_code(), FH_ERROR_DEVICE_LOST, "{}", last_error());
    unsafe {
        fh_stream_destroy(st);
        fh_model_destroy(m);
        fh_engine_destroy(e);
    }
    assert!(start.elapsed() < Duration::from_secs(30), "nothing hung");
}
