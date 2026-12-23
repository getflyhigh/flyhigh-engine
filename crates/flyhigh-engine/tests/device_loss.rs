// NOTE: a process of its own: on Metal other devices' timestamps came back void around a device's loss
use flyhigh_engine::stream::{Progress, Stream, StreamOptions};
use flyhigh_engine::{Engine, EngineOptions, Model, SessionOptions, Timing};
use std::path::PathBuf;

/// A timing on a lost device ends without a time, where its steps waited for runs that never came back, and a stream
/// measuring its costs fails with the loss. `Device::destroy` stands in for a driver reset.
#[test]
#[ignore = "requires a GPU"]
fn a_lost_device_ends_a_timing() {
    let core = Engine::new(&EngineOptions { autotune: false, ..EngineOptions::default() })
        .expect("a GPU is required for this test");
    let gpu = core.gpu();
    let model =
        Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap();
    let session = SessionOptions { fast_render: true, linear_t: true, ..SessionOptions::new(256, 192) };
    let mut s = Stream::open(&core, &model, &session, &StreamOptions::default()).unwrap();
    s.warm_up(gpu).unwrap();
    let (pair, _) = s.measure_steps(gpu).unwrap();
    let no_clock = || f64::NAN;
    let mut timing = gpu.budget_timing(4, 0.0, 0.0);
    timing.step(gpu, &pair, 4, &no_clock);
    s.measure_costs_begin(gpu).unwrap();
    assert!(s.measure_costs_step(gpu).unwrap() != Progress::Done);

    gpu.device.destroy();
    let start = std::time::Instant::now();
    while core.lost().is_none() && start.elapsed().as_secs() < 10 {
        std::thread::yield_now();
    }
    assert!(core.lost().is_some(), "the loss shows");
    let ended = |t: Timing| matches!(t, Timing::Done(ms) if ms.is_nan());
    assert!(ended(timing.step(gpu, &pair, 4, &no_clock)), "a timing with runs on the device");
    assert!(pollster::block_on(gpu.time_for_budget_ms_async(&pair, 4, 0.0, 0.0, &no_clock)).is_nan(), "a new one");
    let failed = s.measure_costs_step(gpu).unwrap_err();
    assert!(format!("{failed:#}").contains("lost"), "{failed:#}");
}
