// NOTE: a process of its own: on Metal other devices' timestamps came back void around a device's loss
use flyhigh::{
    fh_engine_create, fh_engine_destroy, fh_engine_lost, fh_engine_options_default, fh_last_error_code,
    fh_model_destroy, fh_model_load, fh_session_options_default, fh_stream_create, fh_stream_destroy,
    fh_stream_generate, fh_stream_options_default, fh_stream_push, fh_stream_read_rgba, fh_stream_write_rgba, FhPush,
    FhSessionOptions, FH_ERROR_DEVICE_LOST,
};
use std::ffi::{CStr, CString};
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
    let e = unsafe { fh_engine_create(&fh_engine_options_default()) };
    if e.is_null() {
        eprintln!("skipped: {}", last_error());
        return;
    }
    let dir = CString::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../models")).unwrap();
    let m = unsafe { fh_model_load(dir.as_ptr()) };
    assert!(!m.is_null(), "{}", last_error());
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
