use flyhigh_engine::pacer::costs::RollingCost;
use flyhigh_engine::pacer::display::measure_display_hz;
use flyhigh_engine::pacer::plan::{plan_source_cadence, Kind};
use flyhigh_engine::pacer::queue::{Entry, PresentationQueue};
use flyhigh_engine::pacer::rate::{presentation_delay_ms, target_fps};
use flyhigh_engine::pacer::source::estimate_source_cadence;
use flyhigh_engine::pacer::trace::{replay, Replay, Trace, TraceEvent};
use flyhigh_engine::pacer::{
    Frame, IntervalKind, Pacer, PacerOptions, RateMode, RateState, Request, SourceFrame, Stage,
};

#[test]
fn a_recording_pacer_writes_the_trace_its_replay_reproduces() {
    let opts = PacerOptions::default();
    let mut live = Pacer::new(&opts).unwrap();
    live.record("test");
    let mut outputs = 0u32;
    let mut drive = |p: &mut Pacer, now: f64, reqs: Vec<Request>| {
        for r in reqs {
            outputs += 1;
            p.generated(now, r.id, Frame::Output(outputs));
        }
    };
    let mut t = 0.0;
    for i in 0..600u32 {
        t += 1000.0 / 240.0;
        if i % 10 == 0 {
            let frame = SourceFrame {
                id: (i / 10) % 8,
                pts_ms: (i / 10) as f64 * 1000.0 / 24.0,
                kind: IntervalKind::Motion,
                motion: Some(10.0),
                skipped: 0,
            };
            let reqs = live.source_frame(t, frame);
            drive(&mut live, t, reqs);
        }
        if i == 300 {
            live.cost_sample(t, Stage::Pair, 3.0);
            live.cost_sample(t, Stage::Mid, 1.5);
        }
        if i == 400 {
            live.host_stall(t, 60.0);
        }
        if i == 450 {
            live.mode_change(t);
        }
        let tick = live.display_tick(t);
        drive(&mut live, t, tick.generate);
        if i % 7 == 0 {
            let tick = live.poll(t + 2.0);
            drive(&mut live, t + 2.0, tick.generate);
        }
    }
    let trace = live.stop_recording().expect("recording");
    assert_eq!(trace.options.as_ref(), Some(&opts));
    assert!(trace.events.iter().any(|e| matches!(e, TraceEvent::Stall { .. })));
    assert!(trace.events.iter().any(|e| matches!(e, TraceEvent::ModeChange { .. })));
    assert_eq!(trace.events.iter().filter(|e| matches!(e, TraceEvent::Tick { .. })).count(), 600);
    let again = replay(&trace, &opts).unwrap();
    assert_eq!(again.report, live.report(), "the replay of what the pacer recorded is the pacer");
    assert!(live.trace().is_none(), "stopped");
}

#[test]
fn display_rates_snap_but_capacity_does_not() {
    let m = measure_display_hz(8.4, 0.0);
    assert_eq!(m.display_hz, 120.0, "119 Hz is labelled 120");
    assert!(m.capacity_hz < 119.1 && m.capacity_hz > 119.0, "scheduling stays on the measured {}", m.capacity_hz);
    let firefox = measure_display_hz(4.2, 7.0);
    assert_eq!(firefox.display_hz, 240.0);
    assert!((firefox.capacity_hz - 142.86).abs() < 0.01, "the host's 7 ms present limit caps the capacity");
    assert!(!measure_display_hz(100.0, 0.0).measured, "unmeasured displays are assumed 60 Hz");
    for (ms, hz) in [(1000.0 / 540.0, 540.0), (1000.0 / 1000.0, 1000.0)] {
        let m = measure_display_hz(ms, 0.0);
        assert!(m.measured && m.display_hz == hz, "a {hz} Hz display is measured: {m:?}");
    }
}

#[test]
fn displays_past_500_hz_get_their_factors() {
    let game = |hz: f64| synth(10_000.0, 60.0, 0.2, 0.4, move |_| 1000.0 / hz);
    let opts = |max_factor| PacerOptions {
        low_latency: true,
        max_factor,
        queue_capacity: 64,
        mid_cost_seed_ms: 0.2,
        pair_cost_seed_ms: 0.4,
        ..PacerOptions::default()
    };
    for (hz, max_factor, at_least) in [(540.0, 8, 400), (1000.0, 8, 400), (1000.0, 16, 800)] {
        let r = run(&game(hz), &opts(max_factor));
        let per_second = presents_per_second(&r, 3);
        let low = *per_second.iter().min().unwrap();
        eprintln!("60 fps on {hz} Hz, max_factor {max_factor}: {per_second:?} presents a second");
        assert!(low >= at_least, "{hz} Hz, max_factor {max_factor}: {low} presents a second");
        assert_eq!(r.report.counters.drops, 0);
    }
}

#[test]
fn source_cadence_trims_jitter_and_snaps() {
    let (short, long) = (1000.0 / 24.0 - 8.0, 1000.0 / 24.0 + 8.0);
    let jittered: Vec<f64> = (0..32).map(|i| if i % 2 == 0 { short } else { long }).collect();
    let e = estimate_source_cadence(&jittered, 42.0);
    assert!((e.source_hz - 24.0).abs() < 1e-9, "alternating short / long timestamps are 24 fps: {}", e.source_hz);
    let film: Vec<f64> = vec![41.708; 16];
    assert!((estimate_source_cadence(&film, 42.0).source_hz - 24000.0 / 1001.0).abs() < 1e-9);
    assert_eq!(estimate_source_cadence(&[], 1000.0 / 30.0).source_hz, 30.0, "no samples: the fallback, snapped");
}

#[test]
fn exact_grid_shows_a_source_frame_only_where_a_tick_lands_on_it() {
    for source_hz in [24.0, 24000.0 / 1001.0] {
        let interval = 1000.0 / source_hz;
        let mut next_at = 0.0;
        let mut phase = 0.0;
        let mut start = 1000.0;
        let mut counts = Vec::new();
        for _ in 0..12 {
            let g = plan_source_cadence(next_at, phase, start, interval, 60.0, true);
            assert!(!g.overflowed);
            for s in &g.slots {
                let on_frame = s.t.min(1.0 - s.t) * interval <= 0.05 * g.step_ms;
                assert_eq!(s.kind != Kind::Interpolate, on_frame, "{:?}", g.slots);
            }
            counts.push(g.slots.len());
            for w in g.slots.windows(2) {
                assert!((w[1].at - w[0].at - g.step_ms).abs() < 1e-6, "deadlines are one step apart");
            }
            next_at = g.next_at;
            phase = g.next_phase_ms;
            start += interval;
        }
        assert!(counts.iter().all(|c| *c == 2 || *c == 3), "{counts:?}");
    }
    let cut = plan_source_cadence(0.0, 0.0, 0.0, 1000.0 / 24.0, 60.0, false);
    assert!(cut.slots.iter().all(|s| s.kind != Kind::Interpolate), "a cut keeps the grid on source frames");
    // and on the frame that is due, not the nearest one
    let interval = 1000.0 / 24.0;
    let (mut next_at, mut phase, mut start) = (0.0, 0.0, 1000.0);
    for _ in 0..12 {
        let g = plan_source_cadence(next_at, phase, start, interval, 160.0, false);
        for s in &g.slots {
            let on_next = (1.0 - s.t) * interval <= 0.05 * g.step_ms;
            assert_eq!(s.kind == Kind::Current, on_next, "t {:.3}: {:?}", s.t, s.kind);
        }
        next_at = g.next_at;
        phase = g.next_phase_ms;
        start += interval;
    }
}

fn entry(due: f64, id: u32) -> Entry {
    Entry {
        due,
        frame: Some(Frame::Source(id)),
        fallback: Frame::Source(id),
        request: None,
        mid: false,
        quiet_skip: false,
    }
}

#[test]
fn queue_recovers_inside_the_lateness_contract_and_drops_beyond() {
    let mut q = PresentationQueue::new(24);
    for (i, due) in [100.0, 120.0, 140.0, 160.0].iter().enumerate() {
        q.enqueue(entry(*due, i as u32));
    }
    let s = q.select_due(165.0, 50.0, 60.0, 3.0);
    assert_eq!((s.index, s.due_count, s.drop_count), (Some(1), 4, 1), "100 is 65 ms late, past 60 ms: dropped");
    let s = q.select_due(165.0, 50.0, 30.0, 3.0);
    assert_eq!((s.index, s.drop_count), (Some(3), 3));
    assert_eq!(q.select_due(50.0, 50.0, 60.0, 3.0).index, None, "nothing due yet");
    let shown = q.present(1);
    assert_eq!((shown.frame, q.len()), (Some(Frame::Source(1)), 2));
    q.enqueue(entry(110.0, 9));
    assert_eq!(q.remove_stale(), 1, "a deadline before the last presented one would step time backwards");
    let mut small = PresentationQueue::new(2);
    small.enqueue(entry(1.0, 0));
    small.enqueue(entry(2.0, 1));
    assert_eq!(small.enqueue(entry(3.0, 2)).map(|e| e.due), Some(1.0), "over capacity the oldest gives way");
}

#[test]
fn costs_attack_fast_and_relax_slowly() {
    let mut c = RollingCost::default();
    c.push(2.0);
    assert_eq!(c.value(), 2.0);
    c.push(6.0);
    assert_eq!(c.value(), 4.0, "a slower sample is real work: halfway at once");
    for _ in 0..20 {
        c.push(2.0);
    }
    assert!(c.value() > 2.0 && c.value() < 2.5, "relaxation is gradual: {}", c.value());
    c.push(500.0);
    assert!(c.value() < 2.5, "samples above 80 ms are artefacts");
}

#[test]
fn costs_forget_a_spike_that_is_over() {
    let mut c = RollingCost::default();
    for _ in 0..16 {
        c.push(30.0);
    }
    c.push(2.0);
    c.push(2.5);
    assert!(c.value() > 20.0, "two fast samples do not end a spike: {}", c.value());
    c.push(2.2);
    assert_eq!(c.value(), 2.5, "three in a row do, at the slowest of them");
    c.push(2.0);
    assert!(c.value() <= 2.5, "and the window is theirs: {}", c.value());

    let mut busy = RollingCost::default();
    for _ in 0..16 {
        busy.push(30.0);
    }
    for _ in 0..10 {
        busy.push(2.0);
        busy.push(2.0);
        busy.push(30.0);
    }
    assert!(busy.value() > 20.0, "fast samples between slow ones are a GPU still shared: {}", busy.value());
}

#[test]
fn delay_and_target_sanitising() {
    assert_eq!(presentation_delay_ms(false, 41.7, 10.0, 4.0, 0.0, 60.0, 180.0), 60.0, "the floor covers small costs");
    assert_eq!(presentation_delay_ms(true, 41.7, 10.0, 4.0, 0.0, 60.0, 180.0), 41.7 + 4.0 + 20.0 + 25.0);
    assert_eq!(presentation_delay_ms(false, 41.7, 60.0, 40.0, 60.0, 60.0, 180.0), 180.0, "capped at the maximum");
    assert_eq!(target_fps(59.996), Some(60.0));
    assert_eq!(target_fps(0.5), Some(2.0));
    assert_eq!(target_fps(-1.0), None);
}

#[test]
fn options_validate_and_round_trip() {
    let mut o = PacerOptions::default();
    assert!(o.validate().is_ok());
    o.display_headroom = 1.5;
    assert_eq!(o.validate().unwrap_err().field, "display_headroom");
    o = PacerOptions { mode: RateMode::Factor(33), ..PacerOptions::default() };
    assert_eq!(o.validate().unwrap_err().field, "mode");
    o = PacerOptions { spread: 0.2, ..PacerOptions::default() };
    assert_eq!(o.validate().unwrap_err().field, "spread");
    let text = serde_json::to_string(&PacerOptions::default()).unwrap();
    let back: PacerOptions = serde_json::from_str(&text).unwrap();
    assert_eq!(back, PacerOptions::default());
    let partial: PacerOptions = serde_json::from_str(r#"{ "mode": { "factor": 3 }, "settle_ms": 500 }"#).unwrap();
    assert_eq!((partial.mode, partial.settle_ms, partial.max_factor), (RateMode::Factor(3), 500.0, 8));
}

/// A session: ticks spaced by `gap(t)`, a source at `source_fps` with exact timestamps, GPU costs every 250 ms.
fn synth(duration_ms: f64, source_fps: f64, mid_ms: f64, pair_ms: f64, gap: impl Fn(f64) -> f64) -> Trace {
    let mut events = Vec::new();
    let mut t = 0.0;
    while t < duration_ms {
        events.push(TraceEvent::Tick { t });
        t += gap(t);
    }
    let interval = 1000.0 / source_fps;
    let mut t = 5.0;
    let mut n = 0u32;
    while t < duration_ms {
        events.push(TraceEvent::Source {
            t,
            id: n % 16,
            pts: n as f64 * interval,
            kind: IntervalKind::Motion,
            motion: Some(10.0),
            skipped: 0,
        });
        n += 1;
        t += interval;
    }
    let mut t = 50.0;
    while t < duration_ms {
        events.push(TraceEvent::Cost { t, stage: Stage::Mid, ms: mid_ms });
        events.push(TraceEvent::Cost { t, stage: Stage::Pair, ms: pair_ms });
        t += 250.0;
    }
    events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    Trace { version: 1, host: "synthetic".into(), notes: String::new(), options: None, events }
}

fn with_motion(mut trace: Trace, motion_at: impl Fn(f64) -> f64) -> Trace {
    for e in &mut trace.events {
        if let TraceEvent::Source { t, motion, .. } = e {
            *motion = Some(motion_at(*t));
        }
    }
    trace
}

#[test]
fn auto_keeps_its_factor_through_a_run_of_camera_moves() {
    let flicks =
        with_motion(
            synth(14_000.0, 60.0, 0.4, 2.0, |_| 1000.0 / 240.0),
            |t| if t % 1500.0 < 300.0 { 70.0 } else { 8.0 },
        );
    let r = run(&flicks, &PacerOptions::default());
    let factors: Vec<u32> = r.seconds[3..13].iter().map(|s| s.factor).collect();
    assert!(factors.iter().all(|f| *f == 4), "one factor through the moves: {factors:?}");
    let presents = presents_per_second(&r, 3);
    assert!(presents.iter().all(|p| *p >= 230), "every second at the display's rate: {presents:?}");
    let fast = with_motion(synth(14_000.0, 60.0, 0.4, 2.0, |_| 1000.0 / 240.0), |_| 70.0);
    let r = run(&fast, &PacerOptions::default());
    let factors: Vec<u32> = r.seconds[8..13].iter().map(|s| s.factor).collect();
    assert!(factors.iter().all(|f| *f == 2), "lasting fast motion keeps the low factor: {factors:?}");
}

/// Requests per second: 24 fps at a fixed x5 with lookahead on 120 Hz, pairs of the kinds `pattern` repeats.
fn lookahead_requests(pattern: &[IntervalKind]) -> f64 {
    let opts = PacerOptions { mode: RateMode::Factor(5), lookahead: true, ..PacerOptions::default() };
    let mut p = Pacer::new(&opts).unwrap();
    let (mut t, mut requests, mut outputs) = (0.0, 0u32, 0u32);
    let seconds = 6.0;
    for i in 0..(seconds * 120.0) as u32 {
        t += 1000.0 / 120.0;
        let mut reqs = Vec::new();
        if i % 5 == 0 {
            let n = i / 5;
            let frame = SourceFrame {
                id: n % 8,
                pts_ms: n as f64 * 1000.0 / 24.0,
                kind: pattern[n as usize % pattern.len()],
                motion: Some(10.0),
                skipped: 0,
            };
            reqs.extend(p.source_frame(t, frame));
        }
        reqs.extend(p.display_tick(t).generate);
        for r in reqs {
            outputs += 1;
            // the first second is the start
            if t > 1000.0 {
                requests += 1;
            }
            p.generated(t, r.id, Frame::Output(outputs));
        }
    }
    requests as f64 / (seconds - 1.0)
}

#[test]
fn lookahead_asks_for_the_held_frames_next_to_a_change() {
    use IntervalKind::{Hold, Motion};
    let ones = lookahead_requests(&[Motion]);
    assert!(ones > 90.0, "every interval of continuous motion: {ones}");
    let threes = lookahead_requests(&[Hold, Hold, Motion]);
    assert!((threes - ones).abs() < 6.0, "on threes: {threes} of {ones}");
    let twos = lookahead_requests(&[Hold, Motion]);
    assert!((twos - ones).abs() < 6.0, "on twos: {twos} of {ones}");
    // a drawing held for six frames: only the frames next to the change
    let sixes = lookahead_requests(&[Hold, Hold, Hold, Hold, Hold, Motion]);
    assert!((sixes - ones / 2.0).abs() < 6.0, "on sixes: {sixes} of {ones}");
    assert_eq!(lookahead_requests(&[Hold]), 0.0, "a still picture");
}

fn run(trace: &Trace, opts: &PacerOptions) -> Replay {
    replay(trace, opts).expect("valid options")
}

fn presents_per_second(r: &Replay, skip: usize) -> Vec<u64> {
    r.steady(skip).iter().map(|s| s.presents).collect()
}

#[test]
fn steady_chrome_fills_a_120hz_display_from_24fps_without_drops() {
    let trace = synth(12_000.0, 24.0, 2.0, 3.0, |_| 1000.0 / 120.0);
    let r = run(&trace, &PacerOptions::default());
    let steady = r.steady(3);
    assert!(steady.iter().all(|s| s.factor == 5), "x5 is the display's own 120 Hz, one frame per tick: {steady:?}");
    assert!(steady.iter().all(|s| s.drops == 0), "{steady:?}");
    let presents = presents_per_second(&r, 3);
    assert!(presents.iter().all(|p| (118..=122).contains(p)), "120 presentations per second: {presents:?}");
    assert_eq!(r.penalty_max, 0);
    assert_eq!(r.report.counters.late_fallbacks, 0, "every requested mid was there in time");
    assert!(r.report.history_frames >= 4);
}

#[test]
fn auto_keeps_to_the_display_cadence_above_half_its_rate() {
    // 60 fps on 240 Hz: x3 would show pictures 4.2, 4.2 and 8.3 ms apart; x4 is one per tick
    let trace = synth(12_000.0, 60.0, 0.3, 1.5, |_| 1000.0 / 240.0);
    let r = run(&trace, &PacerOptions::default());
    let steady = r.steady(3);
    assert!(steady.iter().all(|s| s.factor == 4 && s.drops == 0), "{steady:?}");
    assert!(presents_per_second(&r, 3).iter().all(|p| (238..=242).contains(p)));
    // 24 fps on 144 Hz with the factor capped at 4: 4 does not divide 6 (ticks 1, 2, 1, 2), 3 does
    let trace = synth(12_000.0, 24.0, 0.3, 1.5, |_| 1000.0 / 144.0);
    let r = run(&trace, &PacerOptions { motion_adaptive: false, max_factor: 4, ..PacerOptions::default() });
    assert!(r.steady(3).iter().all(|s| s.factor == 3), "{:?}", r.steady(3));
    // 5 has no divisor between 1 and 5: a GPU short of x5 keeps an uneven factor rather than stopping
    let trace = synth(12_000.0, 24.0, 9.0, 3.0, |_| 1000.0 / 120.0);
    let r = run(&trace, &PacerOptions::default());
    assert!(r.steady(3).iter().all(|s| s.factor >= 2 && s.mids > 0), "{:?}", r.steady(3));
}

#[test]
fn the_drop_penalty_steps_along_the_even_factors() {
    use flyhigh_engine::pacer::rate::{auto_factor, AutoInputs};
    let inputs = |source_hz: f64, display_hz: f64, penalty: u32| AutoInputs {
        max_factor: 6,
        mid_cost_ms: 0.3,
        pair_cost_ms: 1.5,
        source_hz,
        unique_interval_ms: 1000.0 / source_hz,
        wall_interval_ms: 1000.0 / source_hz,
        display_capacity_hz: display_hz,
        display_hz,
        even_cadence: true,
        cadence_hz: source_hz,
        limit_to_display: true,
        queue_capacity_hz: f64::INFINITY,
        headroom: 0.97,
        motion_avg: 10.0,
        motion_adaptive: true,
        penalty,
    };
    let f = |s, d, p| auto_factor(&inputs(s, d, p)).factor;
    // 60 fps on 240 Hz: x4, then x2 (x3 would judder), then x1
    assert_eq!((f(60.0, 240.0, 0), f(60.0, 240.0, 1), f(60.0, 240.0, 2)), (4, 2, 1));
    // 24 fps on 120 Hz has no even factor between x5 and x1: one step at a time
    assert_eq!((f(24.0, 120.0, 0), f(24.0, 120.0, 1)), (5, 4));
}

#[test]
fn the_tick_lock_keeps_the_cadence_through_jittered_arrivals() {
    let opts = PacerOptions { mode: RateMode::Factor(5), mid_cost_seed_ms: 0.3, ..PacerOptions::default() };
    let mut pacer = Pacer::new(&opts).unwrap();
    let (tick, interval) = (1000.0 / 240.0, 1000.0 / 24.0);
    let mut seed = 7u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let arrivals: Vec<f64> = (0..240).map(|n| 20.0 + n as f64 * interval + (rnd() - 0.5) * 24.0).collect();
    let (mut next, mut outputs, mut last, mut gaps) = (0usize, 0u32, None::<i64>, Vec::new());
    for i in 0..(10_000.0 / tick) as i64 {
        let now = i as f64 * tick;
        while next < arrivals.len() && arrivals[next] <= now {
            let f = SourceFrame {
                id: next as u32,
                pts_ms: next as f64 * interval,
                kind: IntervalKind::Motion,
                motion: Some(8.0),
                skipped: 0,
            };
            for r in pacer.source_frame(arrivals[next], f) {
                outputs += 1;
                pacer.generated(arrivals[next], r.id, Frame::Output(outputs));
            }
            next += 1;
        }
        let t = pacer.display_tick(now);
        for r in t.generate {
            outputs += 1;
            pacer.generated(now, r.id, Frame::Output(outputs));
        }
        if t.present.is_some() {
            if let (Some(l), true) = (last, now > 3000.0) {
                gaps.push(i - l);
            }
            last = Some(i);
        }
    }
    let off = gaps.iter().filter(|g| **g != 2).count();
    assert!(gaps.len() > 700, "x5 runs: {} presents", gaps.len());
    assert!(off * 100 <= gaps.len(), "{off} of {} pictures were not up for two ticks", gaps.len());
}

// What each presenting tick showed after the first 3 s: (tick index, media time in wall ms, factor).
fn shown(opts: &PacerOptions, tick_ms: f64, frames: &[(f64, f64)], rate: f64) -> Vec<(i64, f64, u32)> {
    let mut pacer = Pacer::new(opts).unwrap();
    let mut content: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
    let (mut next, mut outputs, mut out) = (0usize, 0u32, Vec::new());
    let mut issue =
        |pacer: &mut Pacer, now: f64, reqs: Vec<Request>, content: &mut std::collections::HashMap<u32, f64>| {
            for r in reqs {
                outputs += 1;
                let (a, b) = (frames[r.previous as usize].1, frames[r.current as usize].1);
                content.insert(outputs, (a + r.t as f64 * (b - a)) / rate);
                pacer.generated(now, r.id, Frame::Output(outputs));
            }
        };
    let end = frames.last().unwrap().0;
    for i in 0..(end / tick_ms) as i64 {
        let now = i as f64 * tick_ms;
        while next < frames.len() && frames[next].0 <= now {
            let f = SourceFrame {
                id: next as u32,
                pts_ms: frames[next].1,
                kind: IntervalKind::Motion,
                motion: Some(8.0),
                skipped: 0,
            };
            let flush = pacer.source_frame(frames[next].0, f);
            issue(&mut pacer, frames[next].0, flush, &mut content);
            next += 1;
        }
        let t = pacer.display_tick(now);
        issue(&mut pacer, now, t.generate, &mut content);
        if let (Some(p), true) = (t.present, now > 3000.0) {
            let media = match p.frame {
                Frame::Source(id) => frames[id as usize].1 / rate,
                Frame::Output(id) => content[&id],
            };
            out.push((i, media, t.factor));
        }
    }
    out
}

// Share of pictures up longer or shorter than their media time by over half a tick (a repeat counts as up).
fn off_pace(shown: &[(i64, f64, u32)], tick_ms: f64) -> f64 {
    let mut pictures: Vec<(i64, f64)> = Vec::new();
    for &(i, media, _) in shown {
        if pictures.last().is_none_or(|l| (l.1 - media).abs() > 0.01) {
            pictures.push((i, media));
        }
    }
    let steps: Vec<f64> = pictures.windows(2).map(|w| (w[1].1 - w[0].1) - (w[1].0 - w[0].0) as f64 * tick_ms).collect();
    steps.iter().filter(|e| e.abs() > tick_ms / 2.0).count() as f64 / steps.len().max(1) as f64
}

fn regular(fps: f64, seconds: f64) -> Vec<(f64, f64)> {
    (0..(seconds * fps) as usize).map(|n| (20.0 + n as f64 * 1000.0 / fps, n as f64 * 1000.0 / fps)).collect()
}

#[test]
fn auto_takes_the_exact_grid_where_no_factor_is_even() {
    let auto = PacerOptions { mid_cost_seed_ms: 0.3, ..PacerOptions::default() };
    let s = shown(&auto, 1000.0 / 60.0, &regular(24.0, 12.0), 1.0);
    assert!(s.len() as f64 > 8.9 * 59.0, "a picture on every tick: {}", s.len());
    assert!(off_pace(&s, 1000.0 / 60.0) < 0.01, "24 fps on 60 Hz: {:.3} off pace", off_pace(&s, 1000.0 / 60.0));
    let s = shown(&auto, 1000.0 / 60.0, &regular(25.0, 12.0), 1.0);
    assert!(off_pace(&s, 1000.0 / 60.0) < 0.01, "25 fps on 60 Hz: {:.3}", off_pace(&s, 1000.0 / 60.0));
    let s = shown(&auto, 1000.0 / 120.0, &regular(50.0, 12.0), 1.0);
    assert!(s.len() as f64 > 8.9 * 118.0 && off_pace(&s, 1000.0 / 120.0) < 0.01, "50 fps on 120 Hz");
    let s = shown(&auto, 1000.0 / 240.0, &regular(60.0, 12.0), 1.0);
    assert!(s.iter().all(|x| x.2 == 4), "60 fps on 240 Hz is x4");
    assert!(off_pace(&s, 1000.0 / 240.0) < 0.01);
    let s = shown(&auto, 1000.0 / 75.0, &regular(60.0, 12.0), 1.0);
    assert!(s.len() as f64 > 8.9 * 74.0 && off_pace(&s, 1000.0 / 75.0) < 0.01, "60 fps on 75 Hz: {}", s.len());
    let s = shown(&auto, 1000.0 / 60.0, &regular(50.0, 12.0), 1.0);
    assert!(s.len() as f64 > 8.9 * 59.0 && off_pace(&s, 1000.0 / 60.0) < 0.01, "50 fps on 60 Hz: {}", s.len());
    for (fps, hz) in
        [(24000.0 / 1001.0, 180.0), (24000.0 / 1001.0, 144.0), (24000.0 / 1001.0, 165.0), (60.0, 144.0), (60.0, 165.0)]
    {
        let s = shown(&auto, 1000.0 / hz, &regular(fps, 12.0), 1.0);
        let off = off_pace(&s, 1000.0 / hz);
        eprintln!(
            "{fps:.3} fps on {hz} Hz: {:.1} pictures a second, {:.2} % off pace",
            s.len() as f64 / 9.0,
            off * 100.0
        );
        assert!(
            s.len() as f64 > 9.0 * 2.0 * fps * 0.97 && off < 0.02,
            "{fps} fps on {hz} Hz: {off:.3} off pace, {}",
            s.len()
        );
    }
    let s = shown(&auto, 1000.0 / 60.0, &regular(60.0, 12.0), 1.0);
    assert!(s.iter().all(|x| x.2 == 1));
}

#[test]
fn gaming_refresh_rates_take_their_own_grid() {
    // 175 Hz read as the 180 Hz of a list without it took 60 fps for 3x and played 120 fps on 175 ticks
    let auto = PacerOptions { mid_cost_seed_ms: 0.3, ..PacerOptions::default() };
    for hz in [175.0, 170.0, 169.9, 185.0, 160.0] {
        let s = shown(&auto, 1000.0 / hz, &regular(60.0, 12.0), 1.0);
        let off = off_pace(&s, 1000.0 / hz);
        eprintln!("60 fps on {hz} Hz: {:.1} pictures a second, {:.2} % off pace", s.len() as f64 / 9.0, off * 100.0);
        assert!(s.len() as f64 > 9.0 * hz * 0.97 && off < 0.02, "60 fps on {hz} Hz: {off:.3} off pace, {}", s.len());
    }
    for hz in [160.0, 170.0, 175.0, 185.0, 200.0, 280.0, 300.0, 390.0] {
        let m = measure_display_hz(1000.0 / hz, 0.0);
        assert_eq!(m.display_hz, hz, "a {hz} Hz display is labelled as such");
    }
}

#[test]
fn compute_budget_caps_auto_and_a_fixed_factor() {
    // 60 fps on 240 Hz, a 4 ms pair and 2 ms an in-between: x4 takes 10 of the 16.7 ms, x2 takes 6
    let game = synth(12_000.0, 60.0, 2.0, 4.0, |_| 1000.0 / 240.0);
    let opts = |mode, budget| PacerOptions {
        mode,
        compute_budget: budget,
        mid_cost_seed_ms: 2.0,
        pair_cost_seed_ms: 4.0,
        ..PacerOptions::default()
    };
    for mode in [RateMode::Auto, RateMode::Factor(4)] {
        let full = run(&game, &opts(mode, 0.9));
        let tight = run(&game, &opts(mode, 0.4));
        eprintln!("{mode:?}: budget 0.9 up to x{}, budget 0.4 up to x{}", full.factor_max, tight.factor_max);
        assert_eq!(full.factor_max, 4, "{mode:?}: the default budget takes x4");
        assert_eq!(tight.factor_max, 2, "{mode:?}: 40 % of the interval leaves room for x2 only (x3 takes 48 %)");
    }
}

#[test]
fn an_fps_limit_keeps_to_the_display_grid() {
    let opts = |limit: f64| PacerOptions { mid_cost_seed_ms: 0.3, fps_limit: Some(limit), ..PacerOptions::default() };
    for (limit, hz, want) in [(100.0, 180.0, 90.0), (100.0, 165.0, 82.5), (100.0, 240.0, 80.0), (100.0, 120.0, 100.0)] {
        let s = shown(&opts(limit), 1000.0 / hz, &regular(30.0, 12.0), 1.0);
        let mut pictures = s.iter().map(|x| x.1).collect::<Vec<_>>();
        pictures.dedup_by(|a, b| (*a - *b).abs() < 0.01);
        let rate = pictures.len() as f64 / 9.0;
        let off = off_pace(&s, 1000.0 / hz);
        eprintln!("limit {limit} on {hz} Hz: {rate:.1} pictures a second, {:.2} % off pace", off * 100.0);
        assert!((rate - want).abs() < want * 0.03, "limit {limit} on {hz} Hz: {rate:.1} a second, want {want}");
        if want < limit {
            assert!(off < 0.02, "limit {limit} on {hz} Hz: {off:.3} off pace");
        }
    }
}

#[test]
fn a_source_that_skips_frames_is_paced_by_its_timestamps() {
    // 60 fps at 1.5x: two of every three frames arrive, media steps of one and two frames
    let auto = PacerOptions { mid_cost_seed_ms: 0.3, playback_rate: 1.5, ..PacerOptions::default() };
    let frames: Vec<(f64, f64)> =
        (0..720).map(|n| (20.0 + n as f64 * 1000.0 / 60.0, ((n / 2) * 3 + n % 2) as f64 * 1000.0 / 60.0)).collect();
    let s = shown(&auto, 1000.0 / 240.0, &frames, 1.5);
    assert!(s.len() as f64 > 8.9 * 115.0, "generates: {} presents in 9 s", s.len());
    assert!(off_pace(&s, 1000.0 / 240.0) < 0.02, "{:.3} off pace", off_pace(&s, 1000.0 / 240.0));
}

#[test]
fn firefox_stalls_are_not_charged_to_auto() {
    let trace = synth(15_000.0, 24.0, 2.0, 3.0, |t| if t.rem_euclid(1500.0) < 16.7 { 70.0 } else { 1000.0 / 60.0 });
    let opts = PacerOptions { min_present_interval_ms: 7.0, ..PacerOptions::default() };
    let r = run(&trace, &opts);
    assert_eq!(r.penalty_max, 0, "an isolated stall every 1.5 s never pins the factor");
    assert!(r.steady(3).iter().all(|s| s.factor >= 2), "24 fps on the 60 Hz grid: {:?}", r.steady(3));
    let presents = presents_per_second(&r, 3);
    assert!(presents.iter().all(|p| *p >= 54), "60 per second minus the stalled ticks: {presents:?}");
    assert!(r.report.counters.drops_stall_exempt > 0, "the drops after the stalls exist and are exempt");
}

#[test]
fn stalls_that_a_lower_factor_does_not_cure_stop_costing_frames() {
    let trace = synth(24_000.0, 24.0, 2.0, 3.0, |t| if t.rem_euclid(400.0) < 8.4 { 70.0 } else { 1000.0 / 120.0 });
    let r = run(&trace, &PacerOptions::default());
    let late = &r.seconds[8..23];
    let full = late.iter().filter(|s| s.factor >= 4).count();
    assert!(full >= 12, "back at the full factor for most of the time: {late:?}");
    assert!(late.iter().map(|s| s.presents).sum::<u64>() / late.len() as u64 >= 70, "{late:?}");
}

#[test]
fn a_saturated_loop_steps_auto_down_and_a_clean_stretch_recovers_it() {
    let trace = synth(28_000.0, 24.0, 2.0, 3.0, |t| if (3000.0..6000.0).contains(&t) { 30.0 } else { 1000.0 / 120.0 });
    let r = run(&trace, &PacerOptions::default());
    assert!(r.seconds[2].penalty == 0 && r.seconds[2].factor == 5, "{:?}", r.seconds[2]);
    assert!(r.seconds[3].penalty >= 1, "the first step lands within the first overloaded second: {:?}", r.seconds[3]);
    assert!(r.penalty_max >= 2, "sustained overload keeps stepping: {}", r.penalty_max);
    assert!(r.seconds[5].factor < 5, "{:?}", r.seconds[5]);
    assert_eq!(r.report.penalty, 0, "6 s clean per step: recovered by 28 s ({:?})", r.seconds.last());
    assert_eq!(r.seconds.last().map(|s| s.factor), Some(5));
}

#[test]
fn a_mode_change_settles_without_penalty() {
    let trace = synth(9_000.0, 24.0, 2.0, 3.0, |t| if (5000.0..5300.0).contains(&t) { 300.0 } else { 1000.0 / 60.0 });
    let mut events = trace.events.clone();
    events.push(TraceEvent::ModeChange { t: 4999.0 });
    events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    let trace = Trace { events, ..trace };
    let r = run(&trace, &PacerOptions::default());
    assert_eq!(r.penalty_max, 0, "the reflow stall is not a GPU limit");
    assert!(r.report.counters.drops_settle_exempt + r.report.counters.drops_stall_exempt > 0);
    assert!(
        r.seconds[7].presents >= 56 && r.seconds[7].factor >= 2,
        "24 fps on the 60 Hz grid again: {:?}",
        r.seconds[7]
    );
}

#[test]
fn a_mode_change_forgets_the_present_cost() {
    let mut p = Pacer::new(&PacerOptions::default()).unwrap();
    for i in 0..4 {
        assert!(p.cost_sample(1000.0 + i as f64, Stage::Present, 26.0));
    }
    assert!((p.report().present_cost_ms - 26.0).abs() < 0.01);
    p.mode_change(2000.0);
    assert_eq!(p.report().present_cost_ms, 0.0, "the host may no longer run what it measured");
}

#[test]
fn display_hz_mode_places_frames_on_the_display_grid() {
    let trace = synth(10_000.0, 24.0, 2.0, 3.0, |_| 1000.0 / 60.0);
    let opts = PacerOptions { mode: RateMode::DisplayHz, ..PacerOptions::default() };
    let r = run(&trace, &opts);
    let plan = r.report.plan.clone().expect("an exact mode has a plan");
    assert_eq!(plan.state, RateState::Active, "{plan:?}");
    let out = plan.output_hz.unwrap();
    assert!((out - 60.0).abs() < 0.3, "the display's own rate, no headroom: {out}");
    let presents = presents_per_second(&r, 3);
    assert!(presents.iter().all(|p| (59..=61).contains(p)), "a frame on every tick: {presents:?}");
    assert!(r.steady(3).iter().all(|s| s.drops == 0), "{:?}", r.steady(3));
    assert!(r.report.counters.presented_mids > r.report.counters.presented_sources, "most grid ticks are mids");
}

#[test]
fn a_fixed_factor_and_a_cut_keep_the_source_frames() {
    let mut trace = synth(6_000.0, 30.0, 2.0, 3.0, |_| 1000.0 / 120.0);
    for e in &mut trace.events {
        if let TraceEvent::Source { t, kind, .. } = e {
            if (2000.0..2100.0).contains(t) {
                *kind = IntervalKind::Cut;
            }
        }
    }
    let opts = PacerOptions { mode: RateMode::Factor(3), ..PacerOptions::default() };
    let r = run(&trace, &opts);
    assert!(r.steady(1).iter().all(|s| s.factor == 3), "{:?}", r.steady(1));
    assert_eq!(r.report.counters.cuts, 3);
    let presents = presents_per_second(&r, 1);
    assert!(presents.iter().all(|p| (84..=92).contains(p)), "90 per second, 6 fewer around the cut: {presents:?}");
    assert_eq!(r.report.counters.drops, 0);
}

#[test]
fn a_fixed_factor_at_the_gpu_limit_holds_instead_of_flapping() {
    // x8 asked of 60 fps: x4 alternately just over and just under the budget every 2 s, then the work halves
    let mut trace = synth(26_000.0, 60.0, 2.65, 5.5, |_| 1000.0 / 240.0);
    for e in &mut trace.events {
        if let TraceEvent::Cost { t, stage, ms } = e {
            let (mid, pair) = if *t >= 12_000.0 {
                (1.3, 2.7)
            } else if (*t / 2000.0) as u32 % 2 == 1 {
                (3.1, 6.2)
            } else {
                (2.65, 5.5)
            };
            *ms = if *stage == Stage::Mid { mid } else { pair };
        }
    }
    let r = run(&trace, &PacerOptions { mode: RateMode::Factor(8), ..PacerOptions::default() });
    let factors: Vec<u32> = r.seconds.iter().map(|s| s.factor).collect();
    assert!(factors[3..12].iter().all(|f| *f == 3), "held below the edge: {factors:?}");
    // as high as the queue holds, which caps x8 at 60 fps with the defaults
    assert_eq!(*factors.last().unwrap(), 6, "back up once the work fits: {factors:?}");
}

#[test]
fn trace_json_round_trips() {
    let trace = synth(1000.0, 24.0, 2.0, 3.0, |_| 1000.0 / 60.0);
    let text = trace.to_json();
    let back = Trace::from_json(&text).unwrap();
    assert_eq!(back, trace);
    assert!(text.contains(r#""kind":"tick""#) && text.contains(r#""kind_of":"motion""#));
    assert!(Trace::from_json(r#"{ "version": 2, "events": [] }"#).is_err());
}

fn recorded(name: &str) -> Trace {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/traces/");
    let text = std::fs::read_to_string(format!("{path}{name}.json")).expect("the recorded trace");
    Trace::from_json(&text).expect("trace v1")
}

#[test]
fn recorded_chrome_session_replays_without_drops_or_penalties() {
    let trace = recorded("chrome-anime-auto");
    let opts = trace.options.clone().expect("the host recorded its options");
    let r = replay(&trace, &opts).unwrap();
    assert_eq!((r.report.counters.drops, r.penalty_max, r.report.counters.late_fallbacks), (0, 0, 0));
    let total: u64 = r.seconds.iter().map(|s| s.presents).sum();
    assert!((3200..=3450).contains(&total), "about 110 presents per second over 30 s: {total}");
    let tail = &r.seconds[23..29];
    assert!(
        tail.iter().all(|s| s.factor == 5 && s.presents >= 110),
        "x5 is 120 Hz, every second tick, where x6 would hold every third picture twice as long: {tail:?}"
    );
}

#[test]
fn recorded_firefox_session_keeps_auto_through_its_stalls() {
    let trace = recorded("firefox-anime-auto");
    let opts = trace.options.clone().expect("the host recorded its options");
    assert_eq!(opts.min_present_interval_ms, 7.0);
    let r = replay(&trace, &opts).unwrap();
    assert_eq!(r.penalty_max, 0, "an isolated stall never pins the factor");
    assert_eq!(r.factor_max, 5, "the host's present limit caps the factor");
    let c = &r.report.counters;
    assert!(c.drops <= 6 && c.drops == c.drops_stall_exempt, "every drop follows a stall: {c:?}");
    let total: u64 = r.seconds.iter().map(|s| s.presents).sum();
    assert!((3000..=3250).contains(&total), "about 105 presents per second over 30 s: {total}");
}

#[test]
fn recorded_firefox_reference_host_runs_a_minute_without_stalls() {
    // Firefox has no timestamp queries: Auto sizes by the host's cost seed throughout
    let trace = recorded("firefox-refhost-auto");
    let opts = trace.options.clone().expect("the host recorded its options");
    assert_eq!((opts.min_present_interval_ms, opts.gpu_timestamps), (7.0, false));
    let r = replay(&trace, &opts).unwrap();
    let c = &r.report.counters;
    assert_eq!((c.stalls, c.host_stalls, r.penalty_max), (0, 0, 0), "{c:?}");
    assert!(c.drops <= 2, "{c:?}");
    assert!(r.factor_max <= 5, "the 7 ms limit caps the factor at 142.86 Hz: {}", r.factor_max);
    let total: u64 = r.seconds.iter().map(|s| s.presents).sum();
    assert!((5700..=6100).contains(&total), "about 107 presents per second over 55 s: {total}");
    assert!(c.cuts > 100, "the anime fixture's cuts are classified: {}", c.cuts);
}

#[test]
fn recorded_player_session_replays_to_the_report_the_host_wrote() {
    let trace = recorded("player-anime-auto");
    let opts = trace.options.clone().expect("the host recorded its options");
    let r = replay(&trace, &opts).unwrap();
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/traces/player-anime-auto.report.json");
    let written = std::fs::read_to_string(path).expect("the report the player wrote");
    assert_eq!(r.report.to_json(), written);
    assert!(r.report.pair_cost_ms > 0.0 && r.report.mid_cost_ms > 0.0, "costs came from timestamp queries");
    assert_eq!((r.report.penalty, r.factor_max), (0, 5), "x5 lands on every second tick of 240 Hz, x6 would not");
}

// A 60 fps game on 240 Hz: ~1 ms arrival jitter, 3 % of frames 3 to 5 ms late, the 1080p texture path's costs.
fn game_trace() -> flyhigh_engine::pacer::trace::Trace {
    use flyhigh_engine::pacer::trace::{Trace, TraceEvent};
    use flyhigh_engine::pacer::{IntervalKind, Stage};
    let mut seed = 12345u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut ev = Vec::new();
    let mut tick = 1000.0;
    while tick < 13000.0 {
        ev.push(TraceEvent::Tick { t: tick });
        tick += 1000.0 / 240.0;
    }
    for n in 0..720u32 {
        let jitter = rnd() * 1.5 + if rnd() < 0.03 { 3.0 + 2.0 * rnd() } else { 0.0 };
        let t = 1005.0 + n as f64 * 1000.0 / 60.0 + jitter;
        ev.push(TraceEvent::Source {
            t,
            id: n,
            pts: n as f64 * 1000.0 / 60.0,
            kind: IntervalKind::Motion,
            motion: Some(20.0),
            skipped: 0,
        });
        if n % 10 == 0 {
            ev.push(TraceEvent::Cost { t: t + 2.0, stage: Stage::Pair, ms: 1.5 });
            ev.push(TraceEvent::Cost { t: t + 2.3, stage: Stage::Mid, ms: 0.3 });
        }
    }
    ev.sort_by(|a, b| a.t().partial_cmp(&b.t()).unwrap());
    let mut tr = Trace::new("synthetic game, 60 fps to 240 Hz");
    tr.events = ev;
    tr
}

#[test]
fn low_latency_shows_a_game_frame_within_a_source_interval_or_so() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    use flyhigh_engine::pacer::PacerOptions;
    let tr = game_trace();
    let compute = Some(Compute { pair_ms: 1.5, mid_ms: 0.3 });
    let video = replay_with(&tr, &PacerOptions::default(), compute).unwrap();
    let game = replay_with(&tr, &PacerOptions { low_latency: true, ..PacerOptions::default() }, compute).unwrap();
    eprintln!(
        "source frame to screen: video {:.1} ms (p95 {:.1}), low latency {:.1} ms (p95 {:.1}); drops {} / {}",
        video.latency.mean_ms,
        video.latency.p95_ms,
        game.latency.mean_ms,
        game.latency.p95_ms,
        video.report.counters.drops,
        game.report.counters.drops
    );
    assert!(video.latency.mean_ms > 55.0, "the video default keeps its 60 ms floor");
    assert!(game.latency.mean_ms < 20.0, "low latency: (1 - 1/N) of an interval plus the work and the jitter");
    assert!(game.latency.p95_ms < 24.0);
    assert_eq!(game.report.counters.drops, 0, "Auto keeps headroom: no drops for the lower delay");
    assert!(game.report.counters.late_fallbacks <= 2, "the in-betweens are still ready in time");
    assert!(game.seconds.iter().skip(2).all(|s| s.mids > 0), "and it still generates");
}

// The idle push is safe only if no request ever names a frame `wants_pair` said no for.
#[test]
fn wants_pair_follows_what_will_be_generated() {
    let feed = |opts: &PacerOptions, tick_ms: f64, fps: f64, kinds: &[IntervalKind]| -> (Vec<bool>, usize) {
        let mut p = Pacer::new(opts).unwrap();
        let (mut t, mut wants, mut asked) = (0.0, Vec::new(), 0);
        let mut wanted = [false; 8];
        // a second of ticks first: the display rate is measured before the first frame
        for _ in 0..(1000.0 / tick_ms) as u32 {
            t += tick_ms;
            p.display_tick(t);
        }
        for (i, kind) in kinds.iter().enumerate() {
            let id = (i % 8) as u32;
            let frame =
                SourceFrame { id, pts_ms: i as f64 * 1000.0 / fps, kind: *kind, motion: Some(10.0), skipped: 0 };
            wanted[id as usize] = false;
            for r in p.source_frame(t, frame) {
                assert!(
                    wanted[r.current as usize],
                    "a flushed request for frame {} of a pair that was not wanted",
                    r.current
                );
                asked += 1;
                p.skipped(r.id);
            }
            wanted[id as usize] = p.wants_pair();
            wants.push(p.wants_pair());
            for _ in 0..(1000.0 / fps / tick_ms).round() as u32 {
                t += tick_ms;
                for r in p.display_tick(t).generate {
                    assert!(
                        wanted[r.current as usize],
                        "a request for frame {} of a pair that was not wanted",
                        r.current
                    );
                    asked += 1;
                    p.generated(t, r.id, Frame::Output(0));
                }
            }
        }
        (wants, asked)
    };
    use IntervalKind::{Cut, Hold, Motion};
    let mut kinds = vec![Motion; 40];
    kinds[30] = Cut;
    kinds[35] = Hold;
    let fixed = PacerOptions { mode: RateMode::Factor(2), ..PacerOptions::default() };
    let (wants, asked) = feed(&fixed, 1000.0 / 120.0, 30.0, &kinds);
    assert!(!wants[0], "the first frame closes no pair");
    assert!(wants[20..30].iter().all(|w| *w), "moving pairs are generated from");
    assert!(!wants[30] && !wants[35], "a cut and a held frame are not");
    assert!(wants[31] && wants[36]);
    assert!(asked > 30);
    // 30 fps on a 30 Hz display: no tick is free for an in-between
    let auto = PacerOptions::default();
    assert_eq!(feed(&auto, 1000.0 / 30.0, 30.0, &kinds), (vec![false; 40], 0));
    // 120 fps on the cost seeds (a pair and a frame take 14 ms of the 8.3 between two frames): no GPU time for a pair
    assert_eq!(feed(&fixed, 1000.0 / 240.0, 120.0, &kinds), (vec![false; 40], 0));
    let grid = PacerOptions { mode: RateMode::DisplayHz, ..PacerOptions::default() };
    let (wants, asked) = feed(&grid, 1000.0 / 120.0, 30.0, &kinds);
    assert!(
        !wants[0] && !wants[30] && !wants[35] && wants[20..30].iter().all(|w| *w) && asked > 30,
        "{wants:?} {asked}"
    );
    let video = PacerOptions { lookahead: true, ..fixed };
    assert!(feed(&video, 1000.0 / 120.0, 30.0, &kinds).0.iter().all(|w| *w));
}

/// The source frames in the order shown, the longest any stayed up after the first second, and the report.
fn shown_sources(trace: &Trace, opts: &PacerOptions) -> (Vec<u32>, f64, flyhigh_engine::pacer::PacerReport) {
    let mut p = Pacer::new(opts).unwrap();
    let t0 = trace.events.first().map_or(0.0, TraceEvent::t);
    let (mut shown, mut longest, mut last, mut outputs) = (Vec::new(), 0.0f64, None::<f64>, 0);
    let mut generate = |p: &mut Pacer, t: f64, requests: Vec<Request>| {
        for r in requests {
            outputs += 1;
            p.generated(t, r.id, Frame::Output(outputs));
        }
    };
    for e in &trace.events {
        match *e {
            TraceEvent::Tick { t } | TraceEvent::Poll { t } => {
                let tick = if matches!(e, TraceEvent::Poll { .. }) { p.poll(t) } else { p.display_tick(t) };
                if let Some(present) = tick.present {
                    if let Frame::Source(id) = present.frame {
                        shown.push(id);
                    }
                    if let Some(l) = last.filter(|_| t - t0 > 1000.0) {
                        longest = longest.max(t - l);
                    }
                    last = Some(t);
                }
                generate(&mut p, t, tick.generate);
            }
            TraceEvent::Source { t, id, pts, kind, motion, skipped } => {
                let flush = p.source_frame(t, SourceFrame { id, pts_ms: pts, kind, motion, skipped });
                generate(&mut p, t, flush);
            }
            TraceEvent::Cost { t, stage, ms } => {
                p.cost_sample(t, stage, ms);
            }
            TraceEvent::Stall { t, ms } => p.host_stall(t, ms),
            TraceEvent::ModeChange { t } => p.mode_change(t),
            TraceEvent::Reset { t } => p.reset(t),
            TraceEvent::Options { t, ref options } => p.set_options(t, options).unwrap(),
            TraceEvent::PairReady { t } => {
                let soon = p.pair_ready(t);
                generate(&mut p, t, soon);
            }
        }
    }
    (shown, longest, p.report())
}

fn sources_of(trace: &Trace) -> Vec<u32> {
    trace.events.iter().filter_map(|e| if let TraceEvent::Source { id, .. } = e { Some(*id) } else { None }).collect()
}

#[test]
fn recorded_desktop_capture_shows_every_frame_through_its_rate_changes() {
    // frames 16 ms apart with two or three 4 ms apart in between: judged on single steps the cadence changed seven
    // times, on the window's mean it settles once the drag starts
    let trace = recorded("desktop-drag-low-latency");
    let opts = trace.options.clone().expect("the host recorded its options");
    assert!(opts.low_latency && !opts.lookahead);
    let (shown, longest, report) = shown_sources(&trace, &opts);
    let c = &report.counters;
    assert!(c.rate_transitions <= 2, "{c:?}");
    assert_eq!((c.drops, c.stale, c.evicted, c.discarded), (0, 0, 0, 0), "{c:?}");
    let sources = sources_of(&trace);
    let newest = *shown.last().expect("frames were shown");
    let due: Vec<u32> = sources.iter().copied().filter(|id| *id <= newest).collect();
    assert_eq!(shown, due, "every frame that arrived is shown, in order");
    assert!(sources.len() - due.len() <= 8, "the tail still waits in the queue: {} of {}", due.len(), sources.len());
    assert!(longest < 21.0, "no frame stays up longer than the source's own 17 ms gaps: {longest}");
}

#[test]
fn a_captured_video_keeps_one_source_rate_through_the_display_ticks() {
    // steps of 4, 8, 12, 17 and 21 ms on the 240 Hz ticks around a 13 ms average: judged on single steps the rate
    // changed fourteen times in ten seconds, each time moving the output grid and dropping planned in-betweens
    let trace = recorded("video-capture-60fps-x8-low-latency");
    let opts = trace.options.clone().expect("the host recorded its options");
    let (_, _, report) = shown_sources(&trace, &opts);
    let c = &report.counters;
    assert!(c.rate_transitions <= 2, "{c:?}");
    assert_eq!((c.drops, c.stale, c.evicted), (0, 0, 0), "{c:?}");
}

/// A source at `first_fps` for two seconds, then at `second_fps` for two, on a 240 Hz display.
fn rate_change(first_fps: f64, second_fps: f64) -> Trace {
    let mut events = Vec::new();
    let mut t = 0.0;
    while t < 4000.0 {
        events.push(TraceEvent::Tick { t });
        t += 1000.0 / 240.0;
    }
    let (mut t, mut id) = (5.0, 0);
    while t < 4000.0 {
        events.push(TraceEvent::Source { t, id, pts: t, kind: IntervalKind::Motion, motion: Some(10.0), skipped: 0 });
        id += 1;
        t += 1000.0 / if t < 2000.0 { first_fps } else { second_fps };
    }
    events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    Trace { version: 1, host: "synthetic".into(), notes: String::new(), options: None, events }
}

#[test]
fn a_source_rate_change_keeps_the_frames_in_the_queue() {
    for (first, second) in [(60.0, 120.0), (120.0, 60.0), (30.0, 60.0)] {
        for low_latency in [false, true] {
            let trace = rate_change(first, second);
            let opts = PacerOptions { mode: RateMode::Factor(1), low_latency, ..PacerOptions::default() };
            let (shown, longest, report) = shown_sources(&trace, &opts);
            let c = &report.counters;
            let case = format!("{first} to {second} fps, low latency {low_latency}: {c:?}");
            assert_eq!(c.rate_transitions, 1, "{case}");
            assert_eq!((c.drops, c.stale, c.discarded), (0, 0, 0), "{case}");
            let newest = *shown.last().unwrap();
            assert_eq!(shown, (0..=newest).collect::<Vec<u32>>(), "{case}");
            assert!(longest < 1000.0 / first.min(second) + 9.0, "{case}: a frame stayed up {longest} ms");
        }
    }
}

#[test]
fn frames_given_up_at_a_reset_are_counted() {
    let mut p = Pacer::new(&PacerOptions { mode: RateMode::Factor(1), ..PacerOptions::default() }).unwrap();
    for id in 0..3u32 {
        let t = id as f64 * 10.0;
        p.source_frame(t, SourceFrame { id, pts_ms: t, kind: IntervalKind::Motion, motion: None, skipped: 0 });
    }
    assert_eq!(p.report().queued, 3);
    p.reset(25.0);
    assert_eq!((p.report().queued, p.counters().discarded), (0, 3));
}

#[test]
fn a_factor_above_the_display_still_shows_a_frame_on_every_tick() {
    // 480 frames a second is more than the queue holds: the factor steps down to x2
    for hz in [60.0, 240.0] {
        for lookahead in [false, true] {
            let trace = synth(6_000.0, 120.0, 0.6, 2.0, |_| 1000.0 / hz);
            let opts = PacerOptions { mode: RateMode::Factor(4), lookahead, ..PacerOptions::default() };
            let r = run(&trace, &opts);
            let presents = presents_per_second(&r, 2);
            assert!(
                presents.iter().all(|p| *p as f64 >= 0.9 * hz),
                "{hz} Hz, lookahead {lookahead}: {presents:?}, {:?}",
                r.report.counters
            );
        }
    }
}

// A video-mode host: after frame n the Stream generates (n - 2, n - 1) whatever a request names. Returns what `shown`
// does after the first 3 s, the re-timed real slots and the requests that named another interval.
fn shown_video(hz: f64, fps: f64, pattern: &[IntervalKind]) -> (Vec<(i64, f64, u32)>, u32, u32) {
    let opts = PacerOptions { lookahead: true, mid_cost_seed_ms: 0.3, ..PacerOptions::default() };
    let mut pacer = Pacer::new(&opts).unwrap();
    let tick_ms = 1000.0 / hz;
    let frames = regular(fps, 12.0);
    let mut content: std::collections::HashMap<u32, f64> = std::collections::HashMap::new();
    let (mut next, mut outputs, mut retimed, mut astray, mut out) = (0usize, 0u32, 0u32, 0u32, Vec::new());
    let mut issue = |pacer: &mut Pacer,
                     now: f64,
                     reqs: Vec<Request>,
                     pushed: usize,
                     content: &mut std::collections::HashMap<u32, f64>| {
        for r in reqs {
            if pushed < 3 {
                pacer.skipped(r.id);
                continue;
            }
            let (a, b) = (pushed - 3, pushed - 2);
            if (r.previous as usize, r.current as usize) != (a, b) {
                astray += 1;
            }
            if r.retime {
                retimed += 1;
            }
            outputs += 1;
            content.insert(outputs, frames[a].1 + r.t as f64 * (frames[b].1 - frames[a].1));
            pacer.generated(now, r.id, Frame::Output(outputs));
        }
    };
    let end = frames.last().unwrap().0;
    for i in 0..(end / tick_ms) as i64 {
        let now = i as f64 * tick_ms;
        while next < frames.len() && frames[next].0 <= now {
            let f = SourceFrame {
                id: next as u32,
                pts_ms: frames[next].1,
                kind: if next == 0 { IntervalKind::Motion } else { pattern[next % pattern.len()] },
                motion: Some(8.0),
                skipped: 0,
            };
            let flush = pacer.source_frame(frames[next].0, f);
            issue(&mut pacer, frames[next].0, flush, next, &mut content);
            next += 1;
        }
        let t = pacer.display_tick(now);
        issue(&mut pacer, now, t.generate, next, &mut content);
        if let (Some(p), true) = (t.present, now > 3000.0) {
            let media = match p.frame {
                Frame::Source(id) => frames[id as usize].1,
                Frame::Output(id) => content[&id],
            };
            out.push((i, media, t.factor));
        }
    }
    (out, retimed, astray)
}

#[test]
fn video_mode_on_the_grid_generates_the_interval_the_stream_has() {
    use IntervalKind::{Hold, Motion};
    // 23.976 fps on displays no factor fits, so Auto runs the grid
    for hz in [160.0, 165.0, 100.0, 60.0] {
        for pattern in [&[Motion][..], &[Hold, Motion][..], &[Hold, Hold, Motion][..]] {
            let (s, retimed, astray) = shown_video(hz, 24000.0 / 1001.0, pattern);
            let back = s.windows(2).filter(|w| w[1].1 < w[0].1 - 0.01).count();
            let off = off_pace(&s, 1000.0 / hz);
            eprintln!(
                "{hz} Hz, {pattern:?}: {} pictures, {back} back, {:.2} % off pace, {retimed} re-timed",
                s.len(),
                off * 100.0
            );
            assert_eq!(astray, 0, "{hz} Hz {pattern:?}: requests for another interval than the Stream's");
            assert_eq!(back, 0, "{hz} Hz {pattern:?}: the picture stepped back");
            assert!(off < 0.02, "{hz} Hz {pattern:?}: {off:.3} off pace");
            assert!(s.len() as f64 > 8.9 * hz * 0.97, "{hz} Hz {pattern:?}: a picture on every tick, {}", s.len());
            if pattern.len() > 1 {
                assert!(retimed > 0, "{hz} Hz {pattern:?}: real slots on the grid are re-timed");
            }
        }
    }
}

/// Each source frame's wait from its arrival to its first presentation, in arrival order, with the arrival time.
fn source_waits(trace: &Trace, opts: &PacerOptions) -> Vec<(f64, f64)> {
    let mut p = Pacer::new(opts).unwrap();
    let mut arrived = std::collections::HashMap::new();
    let mut waits = Vec::new();
    let mut outputs = 0;
    for e in &trace.events {
        match *e {
            TraceEvent::Tick { t } | TraceEvent::Poll { t } => {
                let tick = if matches!(e, TraceEvent::Poll { .. }) { p.poll(t) } else { p.display_tick(t) };
                if let Some(Frame::Source(id)) = tick.present.map(|present| present.frame) {
                    if let Some(at) = arrived.remove(&id) {
                        waits.push((at, t - at));
                    }
                }
                for r in tick.generate {
                    outputs += 1;
                    p.generated(t, r.id, Frame::Output(outputs));
                }
            }
            TraceEvent::Source { t, id, pts, kind, motion, skipped } => {
                arrived.insert(id, t);
                for r in p.source_frame(t, SourceFrame { id, pts_ms: pts, kind, motion, skipped }) {
                    outputs += 1;
                    p.generated(t, r.id, Frame::Output(outputs));
                }
            }
            TraceEvent::Cost { t, stage, ms } => {
                p.cost_sample(t, stage, ms);
            }
            TraceEvent::Stall { t, ms } => p.host_stall(t, ms),
            TraceEvent::ModeChange { t } => p.mode_change(t),
            TraceEvent::Reset { t } => p.reset(t),
            TraceEvent::Options { t, ref options } => p.set_options(t, options).unwrap(),
            TraceEvent::PairReady { t } => {
                for r in p.pair_ready(t) {
                    outputs += 1;
                    p.generated(t, r.id, Frame::Output(outputs));
                }
            }
        }
    }
    waits.sort_by(|a, b| a.0.total_cmp(&b.0));
    waits
}

#[test]
fn low_latency_shows_a_desktop_capture_a_tick_after_each_frame_arrives() {
    // A desktop captured at 240 Hz, a window dragged for 1.5 s after 3 s of rest, four times; factor 1.
    let trace = recorded("desktop-idle-drag-low-latency");
    let opts = trace.options.clone().expect("the host recorded its options");
    assert!(opts.low_latency && !opts.lookahead);
    let waits = source_waits(&trace, &opts);
    let t0 = waits[0].0;
    // Split at the rests; the first two seconds are the start-up.
    let mut drags: Vec<Vec<f64>> = Vec::new();
    let mut last = f64::NEG_INFINITY;
    for &(at, wait) in waits.iter().filter(|(at, _)| at - t0 > 2000.0) {
        if at - last > 300.0 {
            drags.push(Vec::new());
        }
        drags.last_mut().unwrap().push(wait);
        last = at;
    }
    drags.retain(|d| d.len() > 30);
    assert_eq!(drags.len(), 4, "{drags:?}");
    for (i, drag) in drags.iter().enumerate() {
        let mut sorted = drag.clone();
        sorted.sort_by(f64::total_cmp);
        let (median, max) = (sorted[sorted.len() / 2], sorted[sorted.len() - 1]);
        assert!(median < 6.5, "drag {i}: a frame waits {median:.1} ms for its tick (median)");
        assert!(max < 12.0, "drag {i}: up to {max:.1} ms");
        let start = drag.iter().take(8).fold(0.0f64, |a, w| a.max(*w));
        assert!(start < 10.0, "drag {i}: the first frames of a move wait up to {start:.1} ms: {:?}", &drag[..8]);
    }
    // Every frame after the start-up is shown, but for the few still queued at the end.
    let arrived = trace.events.iter().filter(|e| matches!(e, TraceEvent::Source { t, .. } if t - t0 > 2000.0)).count();
    let shown: usize = drags.iter().map(Vec::len).sum();
    assert!(arrived - shown <= 4, "{shown} of {arrived} frames shown after the start-up");
}

#[test]
fn low_latency_at_factor_1_holds_no_reserve_for_work_it_does_not_do() {
    // A source just under the display's rate: nothing is generated and no pair or frame cost is measured.
    let mut trace = synth(6000.0, 236.0, 0.3, 1.5, |_| 1000.0 / 240.0);
    trace.events.retain(|e| !matches!(e, TraceEvent::Cost { .. }));
    let opts = PacerOptions { low_latency: true, ..PacerOptions::default() };
    let r = run(&trace, &opts);
    assert!(r.seconds.iter().skip(1).all(|s| s.factor == 1 && s.mids == 0), "nothing generated: {:?}", r.seconds);
    eprintln!("latency {:?}, delay {:.1}", r.latency, r.report.delay_ms);
    assert!(
        r.latency.mean_ms < 6.0,
        "source frame to screen {:.1} ms (p95 {:.1})",
        r.latency.mean_ms,
        r.latency.p95_ms
    );
    assert!(r.report.delay_ms < 4.0, "delay {:.1} ms", r.report.delay_ms);
    assert!(r.seconds.iter().skip(1).all(|s| s.drops == 0), "{:?}", r.seconds);
}

#[test]
fn low_latency_shows_the_first_frames_of_a_motion_after_a_rest_without_a_backlog() {
    // Windows dragged after rests, Auto up to x2: the capture hands some frames over 10 to 20 ms after their timestamps
    let trace = recorded("desktop-idle-drag-x2-low-latency");
    let opts = trace.options.clone().expect("the host recorded its options");
    assert!(opts.low_latency && !opts.lookahead && opts.max_factor == 2);
    let waits = source_waits(&trace, &opts);
    let start = waits[0].0 + 2000.0;
    let (mut after_rest, mut moving) = (Vec::new(), Vec::new());
    let mut resumed = f64::NEG_INFINITY;
    for pair in waits.windows(2) {
        let (at, wait) = pair[1];
        if at - pair[0].0 > 1000.0 {
            resumed = at;
        }
        if at < start {
            continue;
        }
        if at - resumed < 500.0 {
            after_rest.push(wait);
        } else {
            moving.push(wait);
        }
    }
    let mean = |w: &[f64]| w.iter().sum::<f64>() / w.len() as f64;
    let p95 = |w: &mut Vec<f64>| {
        w.sort_by(f64::total_cmp);
        w[w.len() * 95 / 100]
    };
    let (rest_mean, moving_mean) = (mean(&after_rest), mean(&moving));
    let rest_p95 = p95(&mut after_rest);
    assert!(rest_mean < 18.0 && rest_p95 < 26.0, "after a rest: mean {rest_mean:.1}, p95 {rest_p95:.1}");
    assert!(moving_mean < 13.5, "moving: mean {moving_mean:.1}");
    let r = run(&trace, &opts);
    assert_eq!(r.report.counters.drops, 0);
    assert!(r.report.counters.presented_mids > 1300, "in-betweens: {}", r.report.counters.presented_mids);
}

fn display_rate_after_stall(opts: &PacerOptions, hold_every: u32) -> (f64, u64) {
    let mut pacer = Pacer::new(opts).unwrap();
    let tick = 1000.0 / 60.0;
    let (mut next, mut outputs) = (0u32, 0u32);
    let mut arrivals = std::collections::HashMap::new();
    let mut waits = Vec::new();
    for i in 0..1800 {
        let now = i as f64 * tick + if i >= 60 { 50.0 } else { 0.0 };
        while 5.0 + next as f64 * tick <= now {
            let at = 5.0 + next as f64 * tick;
            let held = hold_every > 0 && next % hold_every == hold_every - 1;
            let kind = if held { IntervalKind::Hold } else { IntervalKind::Motion };
            let f = SourceFrame { id: next % 64, pts_ms: next as f64 * tick, kind, motion: Some(8.0), skipped: 0 };
            arrivals.insert(next % 64, at);
            for r in pacer.source_frame(at, f) {
                outputs += 1;
                pacer.generated(at, r.id, Frame::Output(outputs));
            }
            next += 1;
        }
        let t = pacer.display_tick(now);
        if let (Some(Frame::Source(id)), true) = (t.present.map(|p| p.frame), i >= 1500) {
            waits.push((now - arrivals[&id]) / tick);
        }
    }
    (waits.iter().sum::<f64>() / waits.len() as f64, pacer.report().counters.backlog_skips)
}

#[test]
fn a_display_rate_source_drains_its_backlog_where_a_skip_does_not_show() {
    let base = PacerOptions::default();
    let (wait, skips) = display_rate_after_stall(&base, 40);
    assert!(wait < 5.0 && skips > 0, "repeats give the backlog up: {wait:.2} ticks, {skips} skips");
    let (wait, skips) = display_rate_after_stall(&base, 0);
    assert!(skips == 0 && wait > 6.0, "without a repeat or a cut nothing is skipped: {wait:.2} ticks, {skips} skips");
    let low = PacerOptions { low_latency: true, ..PacerOptions::default() };
    let (wait, skips) = display_rate_after_stall(&low, 0);
    assert!(
        wait < 1.0 && skips > 0,
        "low_latency shows a frame the tick after it came: {wait:.2} ticks, {skips} skips"
    );
}

#[test]
fn low_latency_reserves_no_arrival_jitter_a_late_in_between_can_wait_out() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    // A game at 64 fps captured on a 240 Hz display, Auto up to x2: the capture's timestamps sit on the display's
    // grid, so frames come 0 to 4 ms late against an even clock. GPU time charged as the host measured it.
    let trace = recorded("game-capture-64fps-x2-low-latency");
    let opts = trace.options.clone().expect("the host recorded its options");
    assert!(opts.low_latency && !opts.lookahead && opts.max_factor == 2);
    let r = replay_with(&trace, &opts, Some(Compute { pair_ms: 0.21, mid_ms: 1.34 })).unwrap();
    let c = &r.report.counters;
    eprintln!(
        "source frame to screen {:.1} ms (p95 {:.1}), in-between {:.1} ms after its later frame (p95 {:.1}); \
         {} of {} requests shown, {} late fallbacks, {} waits",
        r.latency.mean_ms,
        r.latency.p95_ms,
        r.mid_latency.mean_ms,
        r.mid_latency.p95_ms,
        c.presented_mids,
        c.requests,
        c.late_fallbacks,
        c.late_waits
    );
    // 16.0 and 8.3 ms with a reserve for the whole jitter
    assert!(r.latency.mean_ms < 14.0, "source frames {:.1} ms after they came", r.latency.mean_ms);
    assert!(r.mid_latency.mean_ms < 7.0, "in-betweens {:.1} ms after their later frame", r.mid_latency.mean_ms);
    assert_eq!((c.drops, c.late_fallbacks), (0, 0));
    assert!(c.presented_mids + 2 >= c.requests, "every in-between asked for is shown");
}

#[test]
fn an_in_between_late_from_the_gpu_is_waited_for_while_the_next_frame_is_not_due() {
    // 60 fps to 240 Hz at x2; each in-between is ready only just after the tick it is due on
    let opts = PacerOptions { mode: RateMode::Factor(2), ..PacerOptions::default() };
    let mut p = Pacer::new(&opts).unwrap();
    let tick = 1000.0 / 240.0;
    let mut t = 0.0;
    for _ in 0..240 {
        t += tick;
        p.display_tick(t);
    }
    let (mut owed, mut outputs) = (Vec::<(f64, u64)>::new(), 0u32);
    let (mut mids, mut fallbacks) = (0, 0);
    for n in 0..240u32 {
        let pts_ms = n as f64 * 4.0 * tick;
        let f = SourceFrame { id: n % 16, pts_ms, kind: IntervalKind::Motion, motion: Some(10.0), skipped: 0 };
        owed.extend(p.source_frame(t + 0.5, f).iter().map(|r| (r.due_ms, r.id)));
        for _ in 0..4 {
            t += tick;
            let out = p.display_tick(t);
            if let Some(shown) = out.present.filter(|_| n >= 60) {
                mids += shown.mid as u32;
                fallbacks += shown.fallback as u32;
            }
            owed.extend(out.generate.iter().map(|r| (r.due_ms, r.id)));
            owed.retain(|&(due, id)| {
                if due > t {
                    return true;
                }
                let deadline = p.deadline_ms(id).expect("still waited for");
                assert!(t + 0.1 <= deadline, "generated at {:.1}, worth it until {deadline:.1}", t + 0.1);
                outputs += 1;
                p.generated(t + 0.1, id, Frame::Output(outputs));
                false
            });
        }
    }
    let waits = p.report().counters.late_waits;
    eprintln!("after the start: {mids} in-betweens shown, {fallbacks} anchors shown instead; {waits} ticks waited");
    assert!(waits >= 170, "every in-between comes after its slot");
    assert!(mids >= 170 && fallbacks == 0, "and is shown a tick late rather than dropped");
}

#[test]
fn the_tick_lock_does_not_let_an_even_stream_fall_behind() {
    // a game held to its frame limit, shown on 240 Hz at x2: the entries come a little faster than every second tick
    for fps in [62.0, 64.0] {
        let opts = PacerOptions {
            mode: RateMode::Factor(2),
            low_latency: true,
            mid_cost_seed_ms: 0.3,
            pair_cost_seed_ms: 0.5,
            ..PacerOptions::default()
        };
        let mut p = Pacer::new(&opts).unwrap();
        let (tick, interval) = (1000.0 / 240.0, 1000.0 / fps);
        let (mut next, mut outputs) = (0u32, 0u32);
        let (mut arrivals, mut waits) = (std::collections::HashMap::new(), Vec::new());
        for i in 0..(8000.0 / tick) as i64 {
            let now = i as f64 * tick;
            while 3.0 + next as f64 * interval <= now {
                let at = 3.0 + next as f64 * interval;
                let pts_ms = next as f64 * interval;
                let f =
                    SourceFrame { id: next % 64, pts_ms, kind: IntervalKind::Motion, motion: Some(8.0), skipped: 0 };
                arrivals.insert(next % 64, at);
                for r in p.source_frame(at, f) {
                    outputs += 1;
                    p.generated(at, r.id, Frame::Output(outputs));
                }
                next += 1;
            }
            let t = p.display_tick(now);
            for r in t.generate {
                outputs += 1;
                p.generated(now, r.id, Frame::Output(outputs));
            }
            if let (Some(shown), true) = (t.present, now > 3000.0) {
                if let (Frame::Source(id), false) = (shown.frame, shown.mid) {
                    waits.push(now - arrivals[&id]);
                }
            }
        }
        let mean = waits.iter().sum::<f64>() / waits.len() as f64;
        let worst = waits.iter().cloned().fold(0.0, f64::max);
        eprintln!("{fps} fps x2 on 240 Hz: a source frame waits {mean:.1} ms for the screen (worst {worst:.1})");
        assert!(waits.len() > 250, "{fps} fps: {} source frames shown", waits.len());
        assert!(mean < 15.0, "{fps} fps: a source frame waits {mean:.1} ms for the screen");
    }
}

#[test]
fn pair_ready_starts_the_in_betweens_with_their_pair() {
    use flyhigh_engine::pacer::trace::{replay_host, Compute, Host};
    // a 64 fps game at x2 on 240 Hz, its frames evened out by the host; the work charged as a mid-range GPU does it
    let trace = recorded("game-capture-even-64fps-x2-low-latency");
    let opts = trace.options.clone().expect("the host recorded its options");
    assert!(opts.low_latency && !opts.lookahead);
    let compute = Some(Compute { pair_ms: 0.3, mid_ms: 2.6 });
    let at_tick = replay_host(&trace, &opts, Host { compute, ..Host::default() }).unwrap();
    let at_pair = replay_host(&trace, &opts, Host { compute, pair_ready: true, ..Host::default() }).unwrap();
    let (c, m) = (&at_pair.report.counters, &at_pair.mid_latency);
    eprintln!(
        "in-betweens {:.1} ms after their later frame with pair_ready, {:.1} at the next tick; {} of {} shown",
        m.mean_ms, at_tick.mid_latency.mean_ms, c.presented_mids, c.requests
    );
    assert!(m.mean_ms < at_tick.mid_latency.mean_ms - 0.7, "generation starts with the pair");
    assert_eq!(c.late_fallbacks, 0, "and every in-between is still shown");
    assert!(c.presented_mids + 2 >= c.requests);
    assert!(at_pair.latency.mean_ms <= at_tick.latency.mean_ms + 0.2, "the source frames are no later");
}

fn in_between_phases(trace: &Trace, opts: &PacerOptions) -> Vec<f32> {
    let mut p = Pacer::new(opts).unwrap();
    let (mut outputs, mut phases) = (0u32, Vec::new());
    for e in &trace.events {
        let reqs = match *e {
            TraceEvent::Tick { t } => p.display_tick(t).generate,
            TraceEvent::Source { t, id, pts, kind, motion, skipped } => {
                let mut reqs = p.source_frame(t, SourceFrame { id, pts_ms: pts, kind, motion, skipped });
                reqs.extend(p.pair_ready(t));
                reqs
            }
            TraceEvent::Cost { t, stage, ms } => {
                p.cost_sample(t, stage, ms);
                Vec::new()
            }
            _ => Vec::new(),
        };
        for r in reqs {
            if e.t() > 2000.0 {
                phases.push(r.t);
            }
            outputs += 1;
            p.generated(e.t(), r.id, Frame::Output(outputs));
        }
    }
    phases
}

#[test]
fn a_spread_moves_the_in_between_towards_its_frame_where_the_display_has_room() {
    let opts = |spread| PacerOptions { low_latency: true, max_factor: 2, spread, ..PacerOptions::default() };
    let roomy = synth(6000.0, 64.0, 1.0, 0.5, |_| 1000.0 / 240.0);
    let even = in_between_phases(&roomy, &opts(1.0));
    assert!(even.len() > 200 && even.iter().all(|t| *t == 0.5), "evenly spread by default");
    // the in-between keeps a whole tick before its frame
    let a_tick_before = 1.0 - (1000.0 / 240.0) / (1000.0 / 64.0);
    let spread = in_between_phases(&roomy, &opts(0.5));
    assert!(spread.len() > 200);
    assert!(spread.iter().all(|t| (*t as f64 - a_tick_before).abs() < 0.01), "{:?}", &spread[..8]);
    let full = synth(6000.0, 60.0, 1.0, 0.5, |_| 1000.0 / 120.0);
    let phases = in_between_phases(&full, &opts(0.5));
    assert!(phases.len() > 200 && phases.iter().all(|t| (*t - 0.5).abs() < 0.01), "no room at the display's rate");
}

#[test]
fn a_spread_on_a_full_display_schedules_as_without_one() {
    // x4 from 60 fps on 240 Hz fills every tick; the source frames arrive up to 1.5 ms off their pace
    let mut trace = synth(20000.0, 60.0, 1.0, 0.5, |_| 1000.0 / 240.0);
    let mut seed = 7u32;
    for e in &mut trace.events {
        if let TraceEvent::Source { t, .. } = e {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *t += (seed >> 8) as f64 / (1u32 << 24) as f64 * 3.0 - 1.5;
        }
    }
    trace.events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    let opts =
        |spread| PacerOptions { low_latency: true, mode: RateMode::Factor(4), spread, ..PacerOptions::default() };
    let even = replay(&trace, &opts(1.0)).unwrap();
    let spread = replay(&trace, &opts(0.5)).unwrap();
    let c = (&even.report.counters, &spread.report.counters);
    assert!(c.0.presented_mids > 3000, "{}", c.0.presented_mids);
    assert_eq!(
        (c.1.drops, c.1.late_fallbacks, c.1.presented_mids),
        (c.0.drops, c.0.late_fallbacks, c.0.presented_mids)
    );
    assert_eq!(spread.latency.mean_ms, even.latency.mean_ms);
    assert_eq!(spread.mid_latency.mean_ms, even.mid_latency.mean_ms);
    assert_eq!(in_between_phases(&trace, &opts(0.5)), in_between_phases(&trace, &opts(1.0)));
}

#[test]
fn a_polling_host_and_a_spread_show_a_game_frame_sooner() {
    use flyhigh_engine::pacer::trace::{replay_host, Compute, Host};
    for name in ["game-capture-even-64fps-x2-low-latency", "game-capture-64fps-x2-low-latency"] {
        let trace = recorded(name);
        let opts = trace.options.clone().expect("the host recorded its options");
        let host = Host { compute: Some(Compute { pair_ms: 0.3, mid_ms: 2.6 }), pair_ready: true, poll: false };
        let ticks = replay_host(&trace, &opts, host).unwrap();
        let polled = replay_host(&trace, &opts, Host { poll: true, ..host }).unwrap();
        let spread = PacerOptions { spread: 0.5, ..opts.clone() };
        let both = replay_host(&trace, &spread, Host { poll: true, ..host }).unwrap();
        let no_pair_ready = replay_host(&trace, &spread, Host { poll: true, pair_ready: false, ..host }).unwrap();
        eprintln!(
            "{name}: source frames {:.1} / {:.1} / {:.1} ms, in-betweens {:.1} / {:.1} / {:.1} (ticks / poll / spread 0.5)",
            ticks.latency.mean_ms,
            polled.latency.mean_ms,
            both.latency.mean_ms,
            ticks.mid_latency.mean_ms,
            polled.mid_latency.mean_ms,
            both.mid_latency.mean_ms
        );
        assert!(polled.latency.mean_ms < ticks.latency.mean_ms - 1.5, "{name}: shown when due, not on the next tick");
        assert!(polled.mid_latency.mean_ms < ticks.mid_latency.mean_ms - 1.5);
        assert!(both.latency.mean_ms < ticks.latency.mean_ms - 4.5, "{name}: sooner by the rest of the interval");
        for r in [&polled, &both, &no_pair_ready] {
            let c = &r.report.counters;
            assert_eq!((c.late_fallbacks, c.drops, c.stale), (0, 0, 0), "{name}");
            assert!(c.presented_mids + 2 >= c.requests, "{name}: {} of {} shown", c.presented_mids, c.requests);
        }
    }
}

fn rest_trace(rest_s: f64, idle_ms: f64, after_s: f64) -> Trace {
    let frame = 1000.0 / 60.0;
    let (rest_end, end) = (3000.0 + rest_s * 1000.0, 3000.0 + (rest_s + after_s) * 1000.0);
    let mut sources = Vec::new();
    let mut t = 0.0;
    while t < end {
        sources.push(t);
        t += if (3000.0..rest_end).contains(&t) { idle_ms } else { frame };
    }
    let mut events = Vec::new();
    for (n, pts) in sources.into_iter().enumerate() {
        let t = pts + 6.0;
        events.push(TraceEvent::Source {
            t,
            id: n as u32,
            pts,
            kind: IntervalKind::Motion,
            motion: Some(0.5),
            skipped: 0,
        });
        events.push(TraceEvent::Cost { t: t + 0.5, stage: Stage::Pair, ms: 0.4 });
        events.push(TraceEvent::PairReady { t: t + 0.6 });
    }
    let mut tick = 0.0;
    while tick < end + 50.0 {
        events.push(TraceEvent::Tick { t: tick });
        tick += 1000.0 / 240.0;
    }
    events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    Trace { version: 1, host: "synthetic: a game at rest".into(), notes: String::new(), options: None, events }
}

#[test]
fn low_latency_comes_back_from_a_rest_with_the_delay_it_had() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    let opts = PacerOptions { low_latency: true, max_factor: 2, ..PacerOptions::default() };
    let compute = Some(Compute { pair_ms: 0.4, mid_ms: 2.0 });
    let busy = replay_with(&rest_trace(0.0, 500.0, 0.5), &opts, compute).unwrap().report.delay_ms;
    for (rest_s, idle_ms) in [(60.0, 500.0), (300.0, 500.0), (300.0, 1000.0)] {
        let back = replay_with(&rest_trace(rest_s, idle_ms, 0.1), &opts, compute).unwrap().report.delay_ms;
        eprintln!(
            "{rest_s} s at a frame every {idle_ms} ms, then 0.1 s of play: delay {back:.1} ms ({busy:.1} without)"
        );
        assert!(
            back < busy + 2.0,
            "a blinking cursor is not a 2 fps source: {back:.1} ms after the rest, {busy:.1} without"
        );
    }
}
