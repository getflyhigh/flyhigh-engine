use flyhigh_engine::pacer::costs::RollingCost;
use flyhigh_engine::pacer::display::measure_display_hz;
use flyhigh_engine::pacer::plan::{plan_source_cadence, Kind};
use flyhigh_engine::pacer::queue::{Entry, PresentationQueue};
use flyhigh_engine::pacer::rate::{presentation_delay_ms, target_fps};
use flyhigh_engine::pacer::source::estimate_source_cadence;
use flyhigh_engine::pacer::trace::{replay, Replay, Trace, TraceEvent};
use flyhigh_engine::pacer::{
    Frame, IntervalKind, Pacer, PacerOptions, PacerReport, RateMode, RateState, Request, SourceFrame, Stage,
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
        picture: id as f64,
        frame: Some(Frame::Source(id)),
        fallback: Frame::Source(id),
        fallback_picture: id as f64,
        request: None,
        mid: false,
        overdue: false,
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
    let (shown, newer) = q.present(1);
    assert!(newer);
    assert_eq!((shown.frame, q.len()), (Some(Frame::Source(1)), 2));
    q.enqueue(entry(110.0, 9));
    assert_eq!(q.remove_stale(), 1, "a deadline before the last presented one would step time backwards");
    let mut small = PresentationQueue::new(2);
    small.enqueue(entry(1.0, 0));
    small.enqueue(entry(2.0, 1));
    assert_eq!(small.enqueue(entry(3.0, 2)).map(|e| e.due), Some(1.0), "over capacity the oldest gives way");
}

#[test]
fn queue_passes_the_slot_of_a_picture_from_before_the_one_on_screen() {
    let owed = |due, picture, anchor: u32, request| Entry {
        picture,
        frame: None,
        request: Some(request),
        mid: true,
        ..entry(due, anchor)
    };
    let mut q = PresentationQueue::new(24);
    q.enqueue(owed(10.0, 4.2, 4, 1));
    q.enqueue(owed(20.0, 4.4, 4, 2));
    q.enqueue(owed(30.0, 4.6, 5, 3));
    q.enqueue(owed(40.0, 4.8, 5, 4));
    q.enqueue(entry(50.0, 5));
    assert!(q.fill(1, Frame::Output(1)) && q.fill(4, Frame::Output(4)));
    let shown: Vec<bool> = (0..5).map(|_| q.present(0).1).collect();
    // 4.2 is there; 4.4 is late and 4 is before it; 4.6 is late and 5 is not; 4.8 is there and 5 is up; 5 stays up
    assert_eq!(shown, [true, false, true, false, true]);
    assert_eq!(q.last_presented_due(), 50.0);
    assert!(q.has_shown(5.0) && !q.has_shown(5.1));
    q.enqueue(owed(60.0, 5.6, 6, 5));
    assert!(q.resolve_fallback(5) && q.present(0).1 && q.has_shown(6.0), "the source frame was enough: 6, not 5.6");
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
        // the first second measures the costs
        let settled = tight.seconds[1..].iter().map(|s| s.factor).max();
        assert_eq!(settled, Some(2), "{mode:?}: 40 % of the interval leaves room for x2 only (x3 takes 48 %)");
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
    assert!((3250..=3450).contains(&total), "about 112 presents per second over 30 s: {total}");
}

#[test]
fn recorded_firefox_reference_host_runs_a_minute_without_stalls() {
    // Firefox has no timestamp queries: no cost is ever measured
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
    // 120 fps from the first frame: the cost seeds (14 ms of the 8.3 between two frames) are no reason to refuse a pair
    let (wants, _) = feed(&fixed, 1000.0 / 240.0, 120.0, &kinds);
    assert!(wants[1..30].iter().all(|w| *w), "{wants:?}");
    let grid = PacerOptions { mode: RateMode::DisplayHz, ..PacerOptions::default() };
    let (wants, asked) = feed(&grid, 1000.0 / 120.0, 30.0, &kinds);
    assert!(
        !wants[0] && !wants[30] && !wants[35] && wants[20..30].iter().all(|w| *w) && asked > 30,
        "{wants:?} {asked}"
    );
    let video = PacerOptions { lookahead: true, ..fixed };
    assert!(feed(&video, 1000.0 / 120.0, 30.0, &kinds).0.iter().all(|w| *w));
}

/// 60 fps on a 120 Hz display with a 3 ms pair and a 1 ms in-between, and one in-between sample of 60 ms at 3 s. A
/// request asked for is generated and, when it is a probe, timed at `probed` ms. The second after which every pair is
/// wanted again, and the probe requests.
fn recovery_after_a_cost_spike(opts: &PacerOptions, probed: f64, seconds: f64) -> (Option<u32>, u32) {
    let mut p = Pacer::new(opts).unwrap();
    let tick = 1000.0 / 120.0;
    let mut t = 0.0;
    for _ in 0..120 {
        t += tick;
        p.display_tick(t);
    }
    let (mut probes, mut wanted_since) = (0, None);
    for i in 0..(seconds * 60.0) as u32 {
        let frame = SourceFrame {
            id: i % 8,
            pts_ms: f64::from(i) * 1000.0 / 60.0,
            kind: IntervalKind::Motion,
            motion: Some(10.0),
            skipped: 0,
        };
        let mut asked = p.source_frame(t, frame);
        if i == 60 {
            for _ in 0..8 {
                p.cost_sample(t, Stage::Pair, 3.0);
                p.cost_sample(t, Stage::Mid, 1.0);
            }
        }
        if i == 180 {
            assert!(p.wants_pair(), "generating before the spike");
            p.cost_sample(t, Stage::Mid, 60.0);
        }
        if i >= 180 {
            wanted_since = if p.wants_pair() { wanted_since.or(Some(i / 60)) } else { None };
        }
        for _ in 0..2 {
            t += tick;
            asked.extend(p.display_tick(t).generate);
            for r in asked.drain(..) {
                p.generated(t, r.id, Frame::Output(0));
                if r.probe {
                    probes += 1;
                    p.cost_sample(t, Stage::Mid, probed);
                }
            }
        }
    }
    (wanted_since, probes)
}

#[test]
fn a_cost_spike_does_not_end_generation_for_good() {
    let seeds = PacerOptions { mid_cost_seed_ms: 1.0, pair_cost_seed_ms: 3.0, ..PacerOptions::default() };
    let capped = PacerOptions { fps_limit: Some(120.0), ..seeds.clone() };
    for (mode, base) in [
        (RateMode::DisplayHz, &seeds),
        (RateMode::Auto, &seeds),
        (RateMode::Factor(2), &seeds),
        (RateMode::Auto, &capped),
    ] {
        let opts = PacerOptions { mode, ..base.clone() };
        let (back, probes) = recovery_after_a_cost_spike(&opts, 1.0, 40.0);
        eprintln!("{mode:?}: wanted again from second {back:?}, {probes} probe requests");
        // Auto's factors go on while the GPU keeps up, whatever the estimate says
        assert!(probes >= 3 || mode == RateMode::Auto, "{mode:?}: the estimate is checked by probes: {probes}");
        assert!(back.is_some_and(|s| s < 10), "{mode:?}: generation is back once they come in fast: {back:?}");
        // a GPU that stays slow is asked a few pairs at growing intervals, not all the time
        let (back, probes) = recovery_after_a_cost_spike(&opts, 60.0, 40.0);
        eprintln!("{mode:?}, still slow: wanted again from second {back:?}, {probes} probe requests");
        assert!(probes <= 30 && (back.is_none() || mode == RateMode::Auto), "{mode:?}: {probes} probes, {back:?}");
    }
}

/// `seconds` of `fps` frames on a 120 Hz display from `t` on, every request generated: the requests asked for and the
/// pictures presented.
fn play(p: &mut Pacer, t: &mut f64, frame: &mut u32, fps: f64, seconds: f64) -> (u32, u32) {
    let (tick, end, mut asked, mut presented) = (1000.0 / 120.0, *t + seconds * 1000.0, 0, 0);
    let mut due = *t;
    while *t < end {
        *t += tick;
        let mut requests = Vec::new();
        while due <= *t {
            let f = SourceFrame {
                id: *frame % 8,
                pts_ms: f64::from(*frame) * 1000.0 / fps,
                kind: IntervalKind::Motion,
                motion: Some(10.0),
                skipped: 0,
            };
            requests.extend(p.source_frame(due, f));
            *frame += 1;
            due += 1000.0 / fps;
        }
        let shown = p.display_tick(*t);
        presented += u32::from(shown.present.is_some());
        requests.extend(shown.generate);
        for r in requests {
            asked += 1;
            p.generated(*t, r.id, Frame::Output(0));
        }
    }
    (asked, presented)
}

#[test]
fn a_time_that_is_not_a_number_does_not_cost_the_clock() {
    let opts = PacerOptions { mid_cost_seed_ms: 0.5, pair_cost_seed_ms: 1.0, ..PacerOptions::default() };
    let mut p = Pacer::new(&opts).unwrap();
    let (mut t, mut frame) = (0.0, 0);
    let (_, before) = play(&mut p, &mut t, &mut frame, 60.0, 2.0);
    let bad = SourceFrame {
        id: frame % 8,
        pts_ms: f64::from(frame) * 1000.0 / 60.0,
        kind: IntervalKind::Motion,
        motion: Some(10.0),
        skipped: u32::MAX,
    };
    for now in [f64::NAN, f64::INFINITY] {
        let _ = (p.source_frame(now, bad), p.display_tick(now), p.poll(now), p.pair_ready(now));
        let _ = p.cost_sample(now, Stage::Mid, 0.5);
    }
    frame += 1;
    play(&mut p, &mut t, &mut frame, 60.0, 1.0);
    let (_, after) = play(&mut p, &mut t, &mut frame, 60.0, 2.0);
    assert!(after + 4 >= before, "{after} pictures in two seconds after the bad calls, {before} before them");
}

#[test]
fn a_fixed_factor_after_auto_plans_as_from_a_fresh_start() {
    // 50 fps on 120 Hz puts Auto on its exact grid; 90 fps with low_latency in the band over half the display's rate
    for (fps, low_latency) in [(50.0, false), (90.0, true)] {
        let seeds =
            PacerOptions { mid_cost_seed_ms: 0.5, pair_cost_seed_ms: 1.0, low_latency, ..PacerOptions::default() };
        let fixed = PacerOptions { mode: RateMode::Factor(2), ..seeds.clone() };
        let run = |first: &PacerOptions| {
            let mut p = Pacer::new(first).unwrap();
            let (mut t, mut frame) = (0.0, 0);
            for _ in 0..120 {
                t += 1000.0 / 120.0;
                p.display_tick(t);
            }
            play(&mut p, &mut t, &mut frame, fps, 4.0);
            p.set_options(t, &fixed).unwrap();
            play(&mut p, &mut t, &mut frame, fps, 1.0).0
        };
        let (fresh, after_auto) = (run(&fixed), run(&seeds));
        eprintln!("{fps} fps, low_latency {low_latency}: {fresh} requests a second, {after_auto} after Auto");
        // 90 fps leaves 30 of the display's ticks free
        let room = fps.min(120.0 - fps);
        assert!(fresh as f64 > 0.9 * room, "x2 of {fps} fps generates: {fresh}");
        assert!(
            after_auto + 2 >= fresh,
            "{fps} fps: {after_auto} requests in the second after Auto, {fresh} without it"
        );
    }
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
    assert_eq!((c.stale, c.evicted, c.discarded), (0, 0, 0), "{c:?}");
    assert!(c.drops == c.drops_source_exempt && c.drops <= 1, "an in-between gave way to a source frame: {c:?}");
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

struct SlicingRun {
    pacer: Pacer,
    slices: Vec<u32>,
    // a request: when it was handed out, its due time, and the slices of its pair still unsubmitted then
    handed: Vec<(f64, f64, u32)>,
}

// A 24 fps source on 240 Hz whose pair costs `pair_ms`: the host cuts each pair into `pair_slices()` slices, submits
// the first with the push and one more after each tick's present, and calls `pair_ready` after the last (`ready`).
fn slicing_host(opts: &PacerOptions, pair_ms: f64, ready: bool) -> SlicingRun {
    let mut run = SlicingRun { pacer: Pacer::new(opts).unwrap(), slices: Vec::new(), handed: Vec::new() };
    let tick = 1000.0 / 240.0;
    let (mut outputs, mut left) = (0u32, 0u32);
    let mut take = |p: &mut Pacer, now: f64, reqs: Vec<Request>, left: u32, handed: &mut Vec<(f64, f64, u32)>| {
        for r in reqs {
            handed.push((now, r.due_ms, left));
            outputs += 1;
            p.generated(now, r.id, Frame::Output(outputs));
        }
    };
    for i in 0..2400u32 {
        let now = 1000.0 + i as f64 * tick;
        let p = &mut run.pacer;
        if i % 10 == 5 {
            p.cost_sample(now, Stage::Pair, pair_ms);
            p.cost_sample(now, Stage::Mid, 1.0);
            let n = i / 10;
            let frame = SourceFrame {
                id: n % 12,
                pts_ms: n as f64 * 1000.0 / 24.0,
                kind: IntervalKind::Motion,
                motion: Some(10.0),
                skipped: 0,
            };
            let flush = p.source_frame(now, frame);
            take(p, now, flush, 0, &mut run.handed);
            run.slices.push(p.pair_slices());
            left = p.pair_slices() - 1;
        }
        let t = p.display_tick(now);
        take(p, now, t.generate, left, &mut run.handed);
        if left > 0 {
            left -= 1;
            if left == 0 && ready {
                let due = p.pair_ready(now);
                take(p, now, due, 0, &mut run.handed);
            }
        }
    }
    run
}

#[test]
fn a_pair_over_a_tick_and_a_half_is_sliced_and_its_frames_wait_for_the_last_slice() {
    for mode in [RateMode::DisplayHz, RateMode::Factor(10)] {
        let opts = PacerOptions { mode, slice_pair: true, ..PacerOptions::default() };
        let sliced = slicing_host(&opts, 20.0, true);
        let whole = slicing_host(&PacerOptions { slice_pair: false, ..opts.clone() }, 20.0, true);
        let steady = |r: &SlicingRun| r.slices[60..].to_vec();
        assert!(steady(&whole).iter().all(|&n| n == 1), "{mode:?}: off by default");
        let n = *sliced.slices.last().unwrap();
        assert!((4..=8).contains(&n), "{mode:?}: 20 ms on 4.17 ms ticks in about half-tick slices: {n}");
        assert!(steady(&sliced).iter().all(|&s| s > 1), "{mode:?}: {:?}", steady(&sliced));
        assert_eq!(sliced.pacer.report().pair_slices, n);
        assert!(
            sliced.handed.iter().all(|&(_, _, left)| left == 0),
            "{mode:?}: no in-between of a pair is asked for while its slices go out"
        );
        let late: Vec<_> = sliced.handed.iter().filter(|h| h.0 > 5000.0 && h.0 + 1.0 > h.1).collect();
        assert!(late.is_empty(), "{mode:?}: every in-between is asked for in time: {late:?}");
        let (ds, dw) = (sliced.pacer.report().delay_ms, whole.pacer.report().delay_ms);
        assert!(ds > dw, "{mode:?}: the delay covers the ticks a pair spans: {ds:.1} against {dw:.1}");
        let c = sliced.pacer.counters();
        assert!(c.presented_mids > 8 * whole.pacer.counters().presented_mids / 10, "{mode:?}: {c:?}");
    }
}

#[test]
fn slices_stay_off_for_a_cheap_pair_and_with_lookahead() {
    let opts = PacerOptions { mode: RateMode::DisplayHz, slice_pair: true, ..PacerOptions::default() };
    assert!(slicing_host(&opts, 5.0, true).slices.iter().all(|&n| n == 1), "5 ms is under a tick and a half");
    let video = PacerOptions { lookahead: true, ..opts };
    assert!(slicing_host(&video, 20.0, true).slices.iter().all(|&n| n == 1), "video mode pushes whole");
}

#[test]
fn a_host_that_does_not_call_pair_ready_gets_the_frames_a_tick_after_the_last_slice() {
    let opts = PacerOptions { mode: RateMode::DisplayHz, slice_pair: true, ..PacerOptions::default() };
    let run = slicing_host(&opts, 20.0, false);
    assert!(*run.slices.last().unwrap() > 1);
    assert!(run.handed.iter().all(|&(_, _, left)| left == 0));
    assert!(run.pacer.counters().presented_mids > 1500, "{:?}", run.pacer.counters());
}

/// A game without a frame limiter: each interval anywhere from 12 to 42 ms, each frame handed over 0.3 to 2.3 ms after
/// its capture. (arrival, capture time) per frame.
fn uneven_game(seconds: f64) -> Vec<(f64, f64)> {
    let mut seed = 2024u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut t, mut frames) = (20.0, Vec::new());
    while t < seconds * 1000.0 {
        frames.push((t + 0.3 + 2.0 * rnd(), t));
        t += 12.0 + 30.0 * rnd();
    }
    frames
}

/// Each present from `from_ms` on, (tick index, previous, current, phase; 1 for a source frame), with the frames handed
/// over at their arrival with `pts` as their timestamps, and the report at the end.
fn presents(
    opts: &PacerOptions,
    tick_ms: f64,
    frames: &[(f64, f64)],
    pts: &[f64],
    from_ms: f64,
) -> (Vec<(i64, u32, u32, f64)>, PacerReport) {
    let mut p = Pacer::new(opts).unwrap();
    let mut made: std::collections::HashMap<u32, Request> = std::collections::HashMap::new();
    let (mut next, mut out, mut shown) = (0usize, 0u32, Vec::new());
    let mut give = |p: &mut Pacer, now: f64, reqs: Vec<Request>, made: &mut std::collections::HashMap<u32, Request>| {
        for r in reqs {
            out += 1;
            made.insert(out, r);
            p.generated(now, r.id, Frame::Output(out));
        }
    };
    let end = frames.last().unwrap().0;
    for i in 0..(end / tick_ms) as i64 {
        let now = i as f64 * tick_ms;
        while next < frames.len() && frames[next].0 <= now {
            let f = SourceFrame {
                id: next as u32,
                pts_ms: pts[next],
                kind: IntervalKind::Motion,
                motion: Some(20.0),
                skipped: 0,
            };
            let flush = p.source_frame(frames[next].0, f);
            give(&mut p, frames[next].0, flush, &mut made);
            let soon = p.pair_ready(frames[next].0);
            give(&mut p, frames[next].0, soon, &mut made);
            next += 1;
        }
        let t = p.display_tick(now);
        give(&mut p, now, t.generate, &mut made);
        if let (Some(pr), true) = (t.present, now > from_ms) {
            shown.push(match pr.frame {
                Frame::Source(id) => (i, id, id, 1.0),
                Frame::Output(o) => (i, made[&o].previous, made[&o].current, made[&o].t as f64),
            });
        }
    }
    (shown, p.report())
}

/// How even the presents are: the share a regular step apart, the screen standing 20 ms or more a second, and how far
/// the picture's step strays from the screen's on average, with `at` the moment each frame shows.
fn evenness(shown: &[(i64, u32, u32, f64)], tick_ms: f64, at: &[f64]) -> (f64, f64, f64) {
    let content = |&(_, a, b, t): &(i64, u32, u32, f64)| at[a as usize] + t * (at[b as usize] - at[a as usize]);
    let gaps: Vec<i64> = shown.windows(2).map(|w| w[1].0 - w[0].0).collect();
    let mut counts = std::collections::HashMap::new();
    for g in &gaps {
        *counts.entry(*g).or_insert(0usize) += 1;
    }
    let regular = *counts.values().max().unwrap() as f64 / gaps.len() as f64;
    let span = (shown[shown.len() - 1].0 - shown[0].0) as f64 * tick_ms / 1000.0;
    let stalls = gaps.iter().filter(|g| **g as f64 * tick_ms >= 20.0).count() as f64 / span;
    let error = shown
        .windows(2)
        .map(|w| ((content(&w[1]) - content(&w[0])) - (w[1].0 - w[0].0) as f64 * tick_ms).abs())
        .sum::<f64>()
        / gaps.len() as f64;
    (regular, stalls, error)
}

#[test]
fn uneven_source_even_shows_an_uneven_game_at_an_even_pace() {
    use flyhigh_engine::pacer::UnevenSource;
    let frames = uneven_game(14.0);
    let captured: Vec<f64> = frames.iter().map(|f| f.1).collect();
    // the moment a frame of such a game shows: the arrival of the one before, when the game started it
    let shows: Vec<f64> =
        (0..frames.len()).map(|k| if k == 0 { frames[0].0 - 25.0 } else { frames[k - 1].0 }).collect();
    let opts = |uneven_source| PacerOptions {
        low_latency: true,
        uneven_source,
        mid_cost_seed_ms: 1.0,
        pair_cost_seed_ms: 2.0,
        ..PacerOptions::default()
    };
    for hz in [240.0, 144.0, 120.0] {
        let tick = 1000.0 / hz;
        // Auto takes the grid once its own factors generate: at 120 Hz a 12 ms interval is a rate whose double the
        // display does not hold, and the factors come and go for the first seconds
        let from = 6000.0;
        let (fast, fast_report) = presents(&opts(UnevenSource::Fast), tick, &frames, &captured, from);
        let (even, even_report) = presents(&opts(UnevenSource::Even), tick, &frames, &captured, from);
        let (stamped, stamped_report) = presents(&opts(UnevenSource::Even), tick, &frames, &shows, from);
        let (fast_delay, even_delay, stamped_delay) =
            (fast_report.delay_ms, even_report.delay_ms, stamped_report.delay_ms);
        let (f, e, s) =
            (evenness(&fast, tick, &captured), evenness(&even, tick, &captured), evenness(&stamped, tick, &shows));
        let by_game = evenness(&even, tick, &shows).2;
        eprintln!(
            "{hz} Hz: Fast {:.0} % at the regular step, {:.1} stands a second, step error {:.1} ms, \
             delay {fast_delay:.1}; Even {:.0} %, {:.1}, {:.1} ms ({by_game:.1} by the game's time), delay \
             {even_delay:.1}; Even on the game's time {:.0} %, {:.1}, {:.1} ms, delay {stamped_delay:.1}",
            f.0 * 100.0,
            f.1,
            f.2,
            e.0 * 100.0,
            e.1,
            e.2,
            s.0 * 100.0,
            s.1,
            s.2
        );
        assert!(e.0 > 0.95 && e.1 < 0.5, "{hz} Hz: Even at the regular step {:.2}, {:.1} stands a second", e.0, e.1);
        assert!(f.0 < e.0 - 0.2 && f.1 > e.1, "{hz} Hz: Fast is the uneven side: {f:?}");
        assert!(
            e.2 < f.2 / 2.0,
            "{hz} Hz: the picture's steps follow the screen's on the grid: {:.1} of {:.1}",
            e.2,
            f.2
        );
        assert!(s.2 < 1.0 && s.2 < by_game / 2.0, "{hz} Hz: timestamps at the game's own moments: {:.2}", s.2);
        assert!(s.0 > 0.95 && s.1 < 0.5, "{hz} Hz: {s:?}");
        // the price: the wait for the long intervals, about one interval of this source over Fast's delay
        assert!(even_delay > fast_delay && even_delay < fast_delay + 45.0, "{even_delay:.1} against {fast_delay:.1}");
    }
}

#[test]
fn uneven_source_even_leaves_an_even_source_as_it_was() {
    use flyhigh_engine::pacer::UnevenSource;
    let opts = |uneven_source| PacerOptions { low_latency: true, uneven_source, ..PacerOptions::default() };
    // regular sources whose capture times land on the display's ticks: 60 fps on 144 Hz comes 2 and 3 ticks apart
    for (fps, hz) in [(60.0, 144.0), (100.0, 240.0), (50.0, 144.0), (40.0, 165.0)] {
        let tick = 1000.0 / hz;
        let frames: Vec<(f64, f64)> = (0..(12.0 * fps) as usize)
            .map(|n| (n as f64 * 1000.0 / fps / tick).ceil() * tick)
            .map(|captured| (captured + 0.5, captured))
            .collect();
        let pts: Vec<f64> = frames.iter().map(|f| f.1).collect();
        let fast = presents(&opts(UnevenSource::Fast), tick, &frames, &pts, 3000.0);
        assert_eq!(presents(&opts(UnevenSource::Even), tick, &frames, &pts, 3000.0), fast, "{fps} fps on {hz} Hz");
    }
    for name in [
        "desktop-drag-low-latency",
        "desktop-idle-drag-low-latency",
        "desktop-idle-drag-x2-low-latency",
        "game-capture-64fps-x2-low-latency",
        "game-capture-even-64fps-x2-low-latency",
        "video-capture-60fps-x8-low-latency",
    ] {
        let trace = recorded(name);
        let fast = trace.options.clone().expect("the host recorded its options");
        let even = PacerOptions { uneven_source: UnevenSource::Even, ..fast.clone() };
        assert_eq!(run(&trace, &even), run(&trace, &fast), "{name}");
    }
}

#[test]
fn a_source_rate_change_on_the_grid_keeps_its_in_betweens() {
    // 40 fps, 55 fps, 40 fps on 240 Hz in the display's rate: the rate is not measured again for eight frames a change
    let mut frames = Vec::new();
    let mut t = 20.0;
    while t < 9000.0 {
        frames.push((t + 1.0, t));
        t += 1000.0 / if (3000.0..6000.0).contains(&t) { 55.0 } else { 40.0 };
    }
    let pts: Vec<f64> = frames.iter().map(|f| f.1).collect();
    let opts = PacerOptions {
        mode: RateMode::DisplayHz,
        mid_cost_seed_ms: 1.0,
        pair_cost_seed_ms: 2.0,
        ..PacerOptions::default()
    };
    let (shown, report) = presents(&opts, 1000.0 / 240.0, &frames, &pts, 2000.0);
    let with_mids: std::collections::HashSet<u32> = shown.iter().filter(|s| s.3 < 1.0).map(|s| s.2).collect();
    let (first, last) = (shown[0].2, shown[shown.len() - 1].2);
    let bare: Vec<u32> = (first + 1..last).filter(|k| !with_mids.contains(k)).collect();
    assert!(report.counters.rate_transitions >= 2, "{:?}", report.counters);
    assert!(bare.is_empty(), "pairs without in-betweens: {bare:?}");
}

#[test]
fn the_queue_holds_what_a_fast_display_shows() {
    // 24 entries at a 60 ms delay are 400 frames a second: x4 of 144 fps on 576 Hz showed nothing at all
    for (fps, hz) in [(120.0, 480.0), (144.0, 576.0), (100.0, 500.0), (60.0, 520.0)] {
        let trace = synth(10_000.0, fps, 0.3, 1.0, move |_| 1000.0 / hz);
        for mode in [RateMode::Auto, RateMode::DisplayHz] {
            let r = run(&trace, &PacerOptions { mode, ..PacerOptions::default() });
            // the last second loses the frames due after the trace ends
            let mut presents = presents_per_second(&r, 3);
            presents.pop();
            eprintln!("{fps} fps on {hz} Hz, {mode:?}: {presents:?} presents a second, {:?}", r.report.counters);
            assert_eq!(r.report.counters.evicted, 0, "{fps} fps on {hz} Hz, {mode:?}");
            assert!(presents.iter().all(|p| *p as f64 >= 0.9 * hz), "{fps} fps on {hz} Hz, {mode:?}: {presents:?}");
        }
    }
}

#[test]
fn a_display_between_listed_rates_keeps_its_own() {
    for hz in [288.0, 400.0, 610.0, 155.0] {
        let m = measure_display_hz(1000.0 / hz, 0.0);
        assert!((m.display_hz - hz).abs() < 0.01 && (m.capacity_hz - hz).abs() < 0.01, "{hz} Hz: {m:?}");
    }
    let auto = PacerOptions { mid_cost_seed_ms: 0.3, ..PacerOptions::default() };
    for (fps, hz) in [(24.0, 288.0), (60.0, 288.0), (24.0, 400.0), (60.0, 400.0)] {
        let s = shown(&auto, 1000.0 / hz, &regular(fps, 12.0), 1.0);
        let off = off_pace(&s, 1000.0 / hz);
        eprintln!("{fps} fps on {hz} Hz: {:.1} pictures a second, {:.2} % off pace", s.len() as f64 / 9.0, off * 100.0);
        assert!(off < 0.01, "{fps} fps on {hz} Hz: {off:.3} off pace");
    }
}

#[test]
fn low_latency_waits_for_a_slow_game_that_moves() {
    // under 10 fps a source was at rest whatever it showed: its delay stood at the start, short of an in-between's wait
    for (fps, hz) in [(6.0, 60.0), (8.0, 60.0), (9.0, 144.0)] {
        let trace = synth(14_000.0, fps, 1.0, 2.0, move |_| 1000.0 / hz);
        let r = run(&trace, &PacerOptions { low_latency: true, ..PacerOptions::default() });
        let first = (1.0 - 1.0 / r.report.factor as f64) * 1000.0 / fps;
        eprintln!(
            "{fps} fps on {hz} Hz at x{}: delay {:.1}, the first in-between waits {first:.1}",
            r.report.factor, r.report.delay_ms
        );
        assert!(r.report.delay_ms >= first, "{fps} fps on {hz} Hz: delay {:.1}, {first:.1} needed", r.report.delay_ms);
        // 6 fps at x8 waits longest: its delay has risen by the seventh second
        assert!(r.steady(7).iter().all(|s| s.drops == 0 && s.mids > 0), "{fps} fps on {hz} Hz: {:?}", r.steady(7));
    }
}

#[test]
fn a_slow_source_on_the_factors_gets_its_in_betweens_in_time() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    // x8 of 12 fps: the first in-between waits seven eighths of an 83 ms interval, past the 60 ms video floor
    for hz in [240.0, 480.0] {
        let trace = synth(12_000.0, 12.0, 1.0, 2.0, move |_| 1000.0 / hz);
        let r = replay_with(&trace, &PacerOptions::default(), Some(Compute { pair_ms: 2.0, mid_ms: 1.0 })).unwrap();
        let c = &r.report.counters;
        eprintln!("12 fps on {hz} Hz at x{}: delay {:.1}, {c:?}", r.report.factor, r.report.delay_ms);
        assert!(c.late_fallbacks <= 8, "12 fps on {hz} Hz: {c:?}");
        let seconds = r.steady(3);
        let whole = &seconds[..seconds.len() - 1];
        assert!(whole.iter().all(|s| s.mids >= 80), "12 fps on {hz} Hz: {whole:?}");
    }
}

#[test]
fn a_grid_the_gpu_limits_keeps_a_slot_on_each_source_frame() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    // the GPU allows three slots an interval, one of them the source frame; one uneven step of the source's clock (a
    // browser's media time) moved the slots off the frames for good, each slot an in-between, one more than fits, and
    // every interval was given up to its source frames. In video mode the slot on the frame is a re-time, free on
    // moving content.
    for lookahead in [false, true] {
        for (fps, hz, pair, mid) in
            [(24.0, 240.0, 24.0, 5.3), (30.0, 144.0, 18.5, 4.2), (24.0, 165.0, 24.0, 5.3), (25.0, 240.0, 22.0, 5.0)]
        {
            let mut trace = synth(14_000.0, fps, mid, pair, move |_| 1000.0 / hz);
            let mut n = 0.0;
            for e in &mut trace.events {
                if let TraceEvent::Source { pts, .. } = e {
                    if n >= 4.0 * fps {
                        *pts += 2.33;
                    }
                    n += 1.0;
                }
            }
            let opts = PacerOptions { mode: RateMode::DisplayHz, lookahead, ..PacerOptions::default() };
            let r = replay_with(&trace, &opts, Some(Compute { pair_ms: pair, mid_ms: mid })).unwrap();
            let plan = r.report.plan.as_ref().and_then(|p| p.output_hz).unwrap_or(0.0);
            let per = (plan / fps).round();
            let seconds = r.steady(6);
            let whole = &seconds[..seconds.len() - 1];
            let mids = whole.iter().map(|s| s.mids).sum::<u64>() as f64 / whole.len() as f64;
            let c = &r.report.counters;
            let case = format!("{fps} fps on {hz} Hz, lookahead {lookahead}");
            eprintln!("{case}: plan {plan:.1}, {mids:.1} in-betweens a second, {c:?}");
            assert!(per >= 3.0, "{case}: plan {plan:.1}");
            assert!(mids >= 0.9 * (per - 1.0) * fps, "{case}: {mids:.1} of {:.0}", (per - 1.0) * fps);
        }
    }
}

/// The pictures a trace shows and the in-betweens it asks for, by source frame (1.5 is halfway from 1 to 2). The GPU takes
/// no time, and the source frame is enough where a re-timing is asked for. The trace uses no id again.
fn pictures(trace: &Trace) -> (Vec<f64>, Vec<f64>) {
    let mut pacer = Pacer::new(trace.options.as_ref().unwrap()).unwrap();
    let (mut shown, mut asked) = (Vec::new(), Vec::new());
    let issue = |pacer: &mut Pacer, now: f64, reqs: Vec<Request>, asked: &mut Vec<f64>| {
        for r in reqs {
            if r.retime {
                pacer.skipped(r.id);
                continue;
            }
            asked.push(r.previous as f64 + r.t as f64);
            pacer.generated(now, r.id, Frame::Output(asked.len() as u32 - 1));
        }
    };
    for e in &trace.events {
        match *e {
            TraceEvent::Source { t, id, pts, kind, motion, skipped } => {
                let flush = pacer.source_frame(t, SourceFrame { id, pts_ms: pts, kind, motion, skipped });
                issue(&mut pacer, t, flush, &mut asked);
            }
            TraceEvent::Tick { t } => {
                let tick = pacer.display_tick(t);
                issue(&mut pacer, t, tick.generate, &mut asked);
                if let Some(p) = tick.present {
                    let picture = match p.frame {
                        Frame::Source(id) => id as f64,
                        Frame::Output(n) => asked[n as usize],
                    };
                    shown.push(picture);
                }
            }
            _ => unreachable!("the trace has ticks and source frames only"),
        }
    }
    (shown, asked)
}

#[test]
fn a_gap_in_video_mode_leaves_out_what_is_past_and_nothing_else() {
    let (shown, asked) = pictures(&recorded("video-gap-x2"));
    assert_eq!(shown, [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0], "every source frame, and the in-betweens after the gap");
    assert_eq!(asked, [1.5, 2.5], "nothing is generated between 0 and 1, which is up");
}

#[test]
fn a_late_in_between_does_not_bring_back_the_frame_before_it() {
    // some in-betweens of a pair are in time and the next is not: its anchor is the pair's first frame, already past
    for (mode, low) in [(RateMode::Factor(5), true), (RateMode::DisplayHz, true), (RateMode::DisplayHz, false)] {
        for hz in [144.0, 165.0, 240.0] {
            for mid_ms in [5.0, 6.5, 7.8] {
                let opts = PacerOptions { mode, low_latency: low, ..PacerOptions::default() };
                let mut h = GpuHost::new(&opts, hz, 4.4, mid_ms, true);
                h.play(24.0, 4.0);
                let case = format!("{mode:?} on {hz} Hz, {mid_ms} ms, low latency {low}");
                assert_eq!(steps_back(&h.shown, 0.0), 0, "{case}: pictures went back");
                assert!(h.longest_stand(1000.0) <= 1000.0 / 24.0 + 2000.0 / hz, "{case}: the picture stood");
            }
        }
    }
}

#[test]
fn a_late_re_timing_does_not_land_on_another_frame_in_its_slot() {
    // eight slots by turns; the re-timing of the first frame in slot 0 comes when slot 0 holds the ninth
    let opts = PacerOptions { mode: RateMode::Factor(2), lookahead: true, delay_floor_ms: 100.0, ..Default::default() };
    let mut pacer = Pacer::new(&opts).unwrap();
    let (mut tick, mut first, mut shown) = (0.0, None, Vec::new());
    for n in 0..20u32 {
        let now = n as f64 * 40.0;
        while tick < now {
            let t = pacer.display_tick(tick);
            shown.extend(t.present.map(|p| p.frame));
            for r in t.generate {
                if r.retime && first.is_none() {
                    first = Some(r);
                } else {
                    pacer.skipped(r.id);
                }
            }
            tick += 1000.0 / 120.0;
        }
        let frame = SourceFrame { id: n % 8, pts_ms: now, kind: IntervalKind::Motion, motion: Some(8.0), skipped: 0 };
        for r in pacer.source_frame(now, frame) {
            pacer.skipped(r.id);
        }
        if n == 8 {
            let late = first.expect("a re-timing was asked for");
            assert_eq!((late.previous, pacer.deadline_ms(late.id)), (0, None), "its frame is long gone");
            pacer.generated(now, late.id, Frame::Output(999));
        }
    }
    assert!(!shown.contains(&Frame::Output(999)), "the first frame's re-timing took the ninth's place");
}

#[test]
fn a_probe_is_spent_on_pairs_that_are_still_to_come() {
    // no x2 fits these costs. A pair planned after a gap is up already: no probe starts with it, and a probe of three
    // pairs goes past it
    for gaps in [&[51][..], &[64, 65][..]] {
        let opts = PacerOptions { mode: RateMode::Factor(2), lookahead: true, ..PacerOptions::default() };
        let mut pacer = Pacer::new(&opts).unwrap();
        pacer.cost_sample(0.0, Stage::Pair, 80.0);
        pacer.cost_sample(0.0, Stage::Mid, 70.0);
        let (mut tick, mut at, mut probes) = (0.0, 0.0, Vec::new());
        let probe = |r: &Request| r.probe && !r.retime;
        for id in 0..72 {
            at += if gaps.contains(&id) { 600.0 } else { 0.0 };
            while tick < at {
                probes.extend(pacer.display_tick(tick).generate.into_iter().filter(probe).map(|r| r.previous));
                tick += 1000.0 / 120.0;
            }
            let frame = SourceFrame { id, pts_ms: at, kind: IntervalKind::Motion, motion: Some(8.0), skipped: 0 };
            probes.extend(pacer.source_frame(at, frame).into_iter().filter(probe).map(|r| r.previous));
            if id == 51 && gaps == [51] {
                assert_eq!(pacer.counters().probes, 0, "a probe of a pair that is up");
            }
            at += 40.0;
        }
        assert_eq!((pacer.counters().probes, probes.len()), (1, 3), "gaps before {gaps:?}: {probes:?}");
    }
}

/// Source frames through a grid in video mode, `gap_ms` more before frame 36. The GPU takes no time but never makes the
/// second half of the pair before it, whose slots pass once frame 36 is up in their place. What is shown, and when.
fn grid_with_a_lost_half(fps: f64, hz: f64, gap_ms: f64) -> Vec<(f64, f64)> {
    let opts = PacerOptions { mode: RateMode::DisplayHz, lookahead: true, ..PacerOptions::default() };
    let mut pacer = Pacer::new(&opts).unwrap();
    let (mut tick, mut at, mut outputs, mut shown) = (0.0, 3.0, Vec::new(), Vec::new());
    let make = |pacer: &mut Pacer, now: f64, reqs: Vec<Request>, outputs: &mut Vec<f64>| {
        for r in reqs {
            if r.retime {
                pacer.skipped(r.id);
            } else if r.previous != 35 || r.t < 0.5 {
                outputs.push(r.previous as f64 + r.t as f64);
                pacer.generated(now, r.id, Frame::Output(outputs.len() as u32 - 1));
            }
        }
    };
    for id in 0..50 {
        at += if id == 36 { gap_ms } else { 0.0 };
        while tick < at {
            let t = pacer.display_tick(tick);
            if let Some(p) = t.present {
                let picture = match p.frame {
                    Frame::Source(id) => id as f64,
                    Frame::Output(n) => outputs[n as usize],
                };
                shown.push((tick, picture));
            }
            make(&mut pacer, tick, t.generate, &mut outputs);
            tick += 1000.0 / hz;
        }
        let frame = SourceFrame { id, pts_ms: at, kind: IntervalKind::Motion, motion: Some(8.0), skipped: 0 };
        let flush = pacer.source_frame(at, frame);
        make(&mut pacer, at, flush, &mut outputs);
        at += 1000.0 / fps;
    }
    shown
}

#[test]
fn a_slot_that_passes_leaves_the_schedule_as_it_was() {
    // with the past entries thrown out early the lateness they stood for was lost, and with it frames 37 to 42
    let shown = grid_with_a_lost_half(25.0, 144.0, 235.0);
    assert!(shown.windows(2).all(|w| w[0].1 <= w[1].1), "{shown:?}");
    for id in 36..=42 {
        assert!(shown.iter().any(|s| s.1 == id as f64), "source frame {id} is missing: {shown:?}");
    }
    // and the tick lock took the next picture for a tick later than it was
    let shown = grid_with_a_lost_half(24.0, 75.0, 95.0);
    let up = shown.iter().find(|s| s.1 == 36.0).expect("frame 36").0;
    let next = shown.iter().find(|s| s.1 > 36.0).expect("the next picture").0;
    assert!(next - up < 5.5 * 1000.0 / 75.0, "frame 36 stood {:.1} ms", next - up);
}

#[test]
fn a_poll_asks_for_nothing_it_has_just_left_behind() {
    let mut pacer = Pacer::new(&PacerOptions { mode: RateMode::Factor(2), ..PacerOptions::default() }).unwrap();
    for (id, at) in [(0, 0.0), (1, 40.0)] {
        let frame = SourceFrame { id, pts_ms: at, kind: IntervalKind::Motion, motion: Some(8.0), skipped: 0 };
        assert!(pacer.source_frame(at, frame).is_empty());
    }
    let tick = pacer.poll(180.0);
    assert_eq!(tick.present.map(|p| p.frame), Some(Frame::Source(1)));
    assert!(tick.generate.is_empty(), "{:?}", tick.generate);
}

#[test]
fn video_mode_does_not_step_back_after_a_gap() {
    // a gap longer than the delay puts a frame on screen before the next one brings the in-betweens that lead up to it
    let (mut sessions, mut back) = (0, Vec::new());
    for hz in [60.0, 120.0, 144.0, 240.0] {
        for fps in [24.0, 30.0, 48.0, 60.0] {
            // (frames the gap starts with, the interval there): one long interval, or a second of slow ones
            for (n, ms) in [(1, 120.0), (1, 170.0), (1, 300.0), (1, 600.0), (5, 200.0), (3, 333.0), (2, 500.0)] {
                let mut t = 20.0;
                let frames: Vec<(f64, f64)> = (0..(8.0 * fps) as usize)
                    .map(|i| {
                        let from = (4.0 * fps) as usize;
                        t += if (from..from + n).contains(&i) { ms } else { 1000.0 / fps };
                        (t, t)
                    })
                    .collect();
                for mode in [RateMode::Factor(2), RateMode::Factor(4), RateMode::Auto, RateMode::DisplayHz] {
                    let opts = PacerOptions { mode, lookahead: true, mid_cost_seed_ms: 0.3, ..PacerOptions::default() };
                    let s: Vec<(f64, f64)> =
                        shown(&opts, 1000.0 / hz, &frames, 1.0).iter().map(|p| (p.0 as f64, p.1)).collect();
                    sessions += 1;
                    if steps_back(&s, 0.0) > 0 {
                        back.push(format!("{mode:?}, {fps} fps on {hz} Hz, {n} x {ms} ms"));
                    }
                }
            }
        }
    }
    assert!(back.is_empty(), "pictures went back in {} of {sessions} sessions: {back:#?}", back.len());
}

#[test]
fn a_grid_that_starts_anew_does_not_step_back() {
    // a change of the source's rate starts the grid again, its first slot before pictures of the pairs before
    let (mut sessions, mut back) = (0, Vec::new());
    for hz in [120.0, 144.0, 165.0, 240.0] {
        for (from, to) in [(24.0, 50.0), (25.0, 30.0), (25.0, 60.0), (30.0, 25.0), (50.0, 60.0), (60.0, 24.0)] {
            for (slow_fps, lookahead) in [(4.0, false), (7.0, false), (from, false), (4.0, true), (7.0, true)] {
                for mode in [RateMode::Auto, RateMode::DisplayHz] {
                    let mut t = 20.0;
                    let mut frames = Vec::new();
                    while t < 9000.0 {
                        frames.push((t, t));
                        let fps = match t {
                            t if t < 4000.0 => from,
                            t if t < 5000.0 => slow_fps,
                            t if t < 6000.0 => from,
                            _ => to,
                        };
                        t += 1000.0 / fps;
                    }
                    let opts = PacerOptions { mode, lookahead, mid_cost_seed_ms: 0.3, ..PacerOptions::default() };
                    let s: Vec<(f64, f64)> =
                        shown(&opts, 1000.0 / hz, &frames, 1.0).iter().map(|p| (p.0 as f64, p.1)).collect();
                    sessions += 1;
                    if steps_back(&s, 0.0) > 0 {
                        back.push(format!(
                            "{mode:?}, {from} to {to} fps over {slow_fps} on {hz} Hz, video {lookahead}"
                        ));
                    }
                }
            }
        }
    }
    assert!(back.is_empty(), "pictures went back in {} of {sessions} sessions: {back:#?}", back.len());
}

#[test]
fn video_mode_takes_a_looping_clip_without_standing_still() {
    // a clip that loops steps its timestamps four frames on while its frames keep coming at their pace: the video
    // mode's grid placed the interval before that frame the jump early, its slots in the past, and the picture stood
    for hz in [240.0, 144.0] {
        let tick_ms = 1000.0 / hz;
        let mut frames = regular(24.0, 12.0);
        for (n, f) in frames.iter_mut().enumerate() {
            if n >= 150 {
                f.1 += 4.0 * 1000.0 / 24.0;
            }
        }
        let opts = PacerOptions {
            mode: RateMode::DisplayHz,
            lookahead: true,
            mid_cost_seed_ms: 0.3,
            ..PacerOptions::default()
        };
        let s = shown(&opts, tick_ms, &frames, 1.0);
        let mut changes: Vec<i64> = Vec::new();
        for w in s.windows(2) {
            if (w[1].1 - w[0].1).abs() > 0.01 {
                changes.push(w[1].0);
            }
        }
        let stood = changes.windows(2).map(|w| w[1] - w[0]).max().unwrap_or(0);
        eprintln!("{hz} Hz: the picture stood {stood} ticks at most");
        assert!(stood <= 2, "{hz} Hz: the picture stood {stood} ticks");
    }
}

#[test]
fn a_cost_that_rises_past_the_plan_lowers_it_at_once() {
    // the in-between cost rising from 3.6 to 4.6 ms leaves four slots an interval over the GPU's share; the plan held
    // for its sixteen frames gave up each one's in-betweens to the source frames meanwhile
    let mut trace = synth(14_000.0, 24.0, 3.6, 24.2, |_| 1000.0 / 240.0);
    for e in &mut trace.events {
        if let TraceEvent::Cost { t, stage: Stage::Mid, ms } = e {
            if *t >= 7000.0 {
                *ms = 4.6;
            }
        }
    }
    let r = run(&trace, &PacerOptions { mode: RateMode::DisplayHz, ..PacerOptions::default() });
    let plan = r.report.plan.as_ref().and_then(|p| p.output_hz).unwrap_or(0.0);
    let c = &r.report.counters;
    let last = &r.seconds[r.seconds.len() - 4..r.seconds.len() - 1];
    let mids = last.iter().map(|s| s.mids).sum::<u64>() as f64 / last.len() as f64;
    eprintln!("plan {plan:.1}, {mids:.1} in-betweens a second at the end, {c:?}");
    assert_eq!(plan, 72.0, "three slots an interval fit the risen cost");
    assert!(c.pairs_skipped_gpu <= 1, "{} intervals given up", c.pairs_skipped_gpu);
    assert!(mids >= 0.9 * 48.0, "{mids:.1} in-betweens a second");
}

#[test]
fn display_hz_does_not_run_over_a_fast_display() {
    // within 1 % of the ratio alone 24 fps on 500 Hz counted as 21x: the grid ran at 504 a second, and four ticks a
    // second had two frames for one
    for (fps, hz) in [(24.0, 500.0), (12.0, 500.0), (20.0, 576.0), (23.976, 500.0)] {
        let trace = synth(12_000.0, fps, 0.3, 1.0, move |_| 1000.0 / hz);
        let r = run(&trace, &PacerOptions { mode: RateMode::DisplayHz, ..PacerOptions::default() });
        let drops: u64 = r.steady(4).iter().map(|s| s.drops).sum();
        let plan = r.report.plan.as_ref().and_then(|p| p.output_hz).unwrap_or(0.0);
        eprintln!("{fps} fps on {hz} Hz: plan {plan:.1}, {drops} drops in the steady seconds");
        assert!(plan <= hz && drops == 0, "{fps} fps on {hz} Hz: plan {plan:.1}, {drops} drops");
    }
}

/// A game whose rate wanders around `fps` (a random walk of the rate, as far at 72 fps as at 120 in proportion; each
/// interval 0.85 to 1.2 of it), costs measured.
fn wandering_game(fps: f64, hz: f64, seconds: f64, seed: u64) -> Trace {
    let mut seed = seed;
    let mut random = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1_u64 << 31) as f64
    };
    let mut events = Vec::new();
    let end = seconds * 1000.0;
    let mut t = 1000.0 / hz;
    while t < end {
        events.push(TraceEvent::Tick { t });
        t += 1000.0 / hz;
    }
    let (mut wander, mut next, mut id) = (0.0, 5.0, 0u32);
    while next < end {
        let pts = next;
        events.push(TraceEvent::Source {
            t: next,
            id,
            pts,
            kind: IntervalKind::Motion,
            motion: Some(12.0),
            skipped: 0,
        });
        if id.is_multiple_of(4) {
            events.push(TraceEvent::Cost { t: next + 4.0, stage: Stage::Pair, ms: 4.5 });
            events.push(TraceEvent::Cost { t: next + 5.0, stage: Stage::Mid, ms: 1.6 });
        }
        id += 1;
        wander = 0.97 * wander + (random() - 0.5) * 14.0 * fps / 120.0;
        next += 1000.0 / (fps + wander) * (0.85 + 0.35 * random());
    }
    events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    Trace { version: 1, host: "synthetic".into(), notes: String::new(), options: None, events }
}

#[test]
fn auto_keeps_x2_over_half_the_display_rate() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    // Auto allowed x2 only while twice the fastest recent interval's rate fit the display: a game wandering around
    // half the display's rate went off and on 30 to 60 times a minute, x1 most of the time
    for (fps, hz) in [(110.0, 240.0), (125.0, 240.0), (72.0, 144.0), (82.0, 165.0)] {
        let trace = wandering_game(fps, hz, 40.0, 7);
        let opts = PacerOptions { low_latency: true, ..PacerOptions::default() };
        let r = replay_with(&trace, &opts, Some(Compute { pair_ms: 4.5, mid_ms: 1.6 })).unwrap();
        let seconds = &r.steady(5)[..r.steady(5).len() - 1];
        let at_x1 = seconds.iter().filter(|s| s.factor < 2).count();
        let mids = seconds.iter().map(|s| s.mids).sum::<u64>() as f64 / seconds.len() as f64;
        let drops: u64 = seconds.iter().map(|s| s.drops).sum();
        eprintln!("{fps} fps on {hz} Hz: {at_x1} seconds at x1, {mids:.0} in-betweens a second, {drops} drops");
        assert!(at_x1 == 0 && drops <= 1, "{fps} fps on {hz} Hz: {at_x1} seconds at x1, {drops} drops");
        assert!(mids >= 0.8 * (hz - fps).min(fps), "{fps} fps on {hz} Hz: {mids:.0} in-betweens a second");
    }
}

#[test]
fn over_half_the_display_rate_x2_asks_only_for_in_betweens_with_a_tick() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    // 150 fps on 240 Hz is 1.6 ticks a frame: six pairs in ten have a tick between their frames' ticks
    let mut trace = synth(14_000.0, 100.0, 1.0, 2.0, |_| 1000.0 / 240.0);
    trace.events.retain(|e| !matches!(e, TraceEvent::Source { t, .. } if *t >= 4000.0));
    let (mut t, mut id) = (4000.0, 1000u32);
    while t < 14_000.0 {
        trace.events.push(TraceEvent::Source {
            t,
            id,
            pts: t,
            kind: IntervalKind::Motion,
            motion: Some(10.0),
            skipped: 0,
        });
        id += 1;
        t += 1000.0 / 150.0;
    }
    trace.events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    let opts = PacerOptions { low_latency: true, ..PacerOptions::default() };
    let r = replay_with(&trace, &opts, Some(Compute { pair_ms: 2.0, mid_ms: 1.0 })).unwrap();
    let seconds = &r.steady(6)[..r.steady(6).len() - 1];
    let mids = seconds.iter().map(|s| s.mids).sum::<u64>() as f64 / seconds.len() as f64;
    let requests = seconds.iter().map(|s| s.requests).sum::<u64>() as f64 / seconds.len() as f64;
    let drops: u64 = seconds.iter().map(|s| s.drops).sum();
    eprintln!("150 fps on 240 Hz: {mids:.0} in-betweens a second of {requests:.0} asked for, {drops} drops");
    assert!(seconds.iter().all(|s| s.factor == 2 && s.presents <= 241), "{seconds:?}");
    assert!(
        drops == 0 && (80.0..=100.0).contains(&mids) && requests <= mids + 2.0,
        "{mids:.0} of {requests:.0}, {drops} drops"
    );
}

#[test]
fn half_rate_fast_keeps_x1_over_half_the_display_rate() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    use flyhigh_engine::pacer::HalfRate;
    // the least delay a host can ask for there without leaving Auto: x1 kept, not x1 and x2 by turns
    for (fps, hz) in [(115.0, 240.0), (125.0, 240.0), (82.0, 165.0)] {
        let trace = wandering_game(fps, hz, 40.0, 7);
        let opts = |half_rate| PacerOptions { low_latency: true, half_rate, ..PacerOptions::default() };
        let compute = Some(Compute { pair_ms: 4.5, mid_ms: 1.6 });
        let fast = replay_with(&trace, &opts(HalfRate::Fast), compute).unwrap();
        let smooth = replay_with(&trace, &opts(HalfRate::Smooth), compute).unwrap();
        let seconds = &fast.steady(5)[..fast.steady(5).len() - 1];
        let at_x2 = seconds.iter().filter(|s| s.factor >= 2).count();
        let (fast_ms, smooth_ms) = (fast.latency.mean_ms, smooth.latency.mean_ms);
        eprintln!("{fps} fps on {hz} Hz, Fast: {at_x2} s at x2, {fast_ms:.1} ms from arrival, Smooth {smooth_ms:.1}");
        assert!(at_x2 <= 2, "{fps} fps on {hz} Hz: {at_x2} seconds at x2");
        assert!(fast_ms < smooth_ms - 3.0, "{fps} fps on {hz} Hz: {fast_ms:.1} against {smooth_ms:.1}");
    }
}

/// A captured desktop: some 30 fps, with bursts of 60 to 140 fps for a tenth of a second to a second in between.
fn bursty_desktop(hz: f64, seconds: f64) -> Trace {
    let mut seed = 11u64;
    let mut random = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as f64 / (1_u64 << 31) as f64
    };
    let end = seconds * 1000.0;
    let mut trace = synth(end, 30.0, 0.5, 1.5, move |_| 1000.0 / hz);
    trace.events.retain(|e| !matches!(e, TraceEvent::Source { .. }));
    let (mut t, mut id, mut fps, mut until) = (5.0, 0u32, 30.0, 2000.0);
    while t < end {
        trace.events.push(TraceEvent::Source {
            t,
            id,
            pts: t,
            kind: IntervalKind::Motion,
            motion: Some(10.0),
            skipped: 0,
        });
        id += 1;
        if t >= until {
            let burst = fps == 30.0;
            fps = if burst { 60.0 + 80.0 * random() } else { 30.0 };
            until = t + if burst { 100.0 + 900.0 * random() } else { 300.0 + 2200.0 * random() };
        }
        t += 1000.0 / fps * (0.8 + 0.4 * random());
    }
    trace.events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    trace
}

/// Of a replay past its first 3 seconds: how long each factor held before it changed, and the share of time at x2 up.
fn factor_runs(trace: &Trace, opts: &PacerOptions) -> (Vec<f64>, f64) {
    let mut p = Pacer::new(opts).unwrap();
    let (mut runs, mut at, mut from, mut ticks, mut on) = (Vec::new(), None, 0.0, 0u32, 0u32);
    let mut outputs = 0;
    for e in &trace.events {
        let (t, requests) = match *e {
            TraceEvent::Tick { t } => {
                let tick = p.display_tick(t);
                if t >= 3000.0 {
                    ticks += 1;
                    on += (tick.factor >= 2) as u32;
                    match at {
                        Some(factor) if (factor >= 2) != (tick.factor >= 2) => {
                            runs.push(t - from);
                            (at, from) = (Some(tick.factor), t);
                        }
                        None => (at, from) = (Some(tick.factor), t),
                        _ => {}
                    }
                }
                (t, tick.generate)
            }
            TraceEvent::Source { t, id, pts, kind, motion, skipped } => {
                (t, p.source_frame(t, SourceFrame { id, pts_ms: pts, kind, motion, skipped }))
            }
            TraceEvent::Cost { t, stage, ms } => {
                p.cost_sample(t, stage, ms);
                continue;
            }
            _ => continue,
        };
        for r in requests {
            outputs += 1;
            p.generated(t, r.id, Frame::Output(outputs));
        }
    }
    (runs, on as f64 / ticks as f64)
}

#[test]
fn auto_keeps_generating_through_bursts_of_a_slow_source() {
    // two quick frames of the last four were enough for twice their rate not to fit the display: x2 off at every
    // burst, back a second after it
    for hz in [180.0, 240.0] {
        let trace = bursty_desktop(hz, 60.0);
        let opts = |max_factor| PacerOptions { low_latency: true, max_factor, ..PacerOptions::default() };
        let (plain, _, _) = shown_sources(&trace, &PacerOptions { mode: RateMode::Factor(1), ..opts(1) });
        for max_factor in [2, 8] {
            let (runs, on) = factor_runs(&trace, &opts(max_factor));
            let (shown, _, report) = shown_sources(&trace, &opts(max_factor));
            let c = &report.counters;
            eprintln!(
                "bursts on {hz} Hz, at most x{max_factor}: {} switches, x2 up {:.0} % of the time, {} source frames \
                 shown of {} at x1, {} drops, {} the source's, penalty {}",
                runs.len(),
                on * 100.0,
                shown.len(),
                plain.len(),
                c.drops,
                c.drops_source_exempt,
                report.penalty
            );
            assert!(runs.len() <= 1 && on > 0.98, "{hz} Hz, x{max_factor}: {runs:?}, {on:.2}");
            assert!(shown.len() as f64 >= 0.985 * plain.len() as f64, "{hz} Hz: {} of {}", shown.len(), plain.len());
            assert_eq!(report.penalty, 0, "{c:?}");
        }
    }
}

#[test]
fn half_rate_fast_leaves_x1_only_for_a_source_that_stays_slow() {
    use flyhigh_engine::pacer::HalfRate;
    for hz in [180.0, 240.0] {
        let trace = bursty_desktop(hz, 60.0);
        let opts = PacerOptions { low_latency: true, half_rate: HalfRate::Fast, ..PacerOptions::default() };
        let (runs, on) = factor_runs(&trace, &opts);
        eprintln!("bursts on {hz} Hz, Fast: {} switches, x2 up {:.0} % of the time", runs.len(), on * 100.0);
        assert!(runs.len() <= 16 && on < 0.5, "{hz} Hz: {runs:?}, {on:.2}");
    }
    let slow = synth(12_000.0, 30.0, 0.5, 1.5, |_| 1000.0 / 180.0);
    let opts = PacerOptions { low_latency: true, half_rate: HalfRate::Fast, ..PacerOptions::default() };
    assert!(run(&slow, &opts).steady(5).iter().all(|s| s.factor >= 2), "a source that stays slow gets its in-betweens");
}

#[test]
fn a_fixed_factor_over_the_display_rate_gives_up_in_betweens_not_source_frames() {
    // the queue shows the newest of what is due on a tick, and that was as often an in-between as a source frame
    for (fps, hz) in [(0.0, 180.0), (0.0, 240.0), (100.0, 144.0), (90.0, 165.0), (50.0, 60.0)] {
        let trace =
            if fps == 0.0 { bursty_desktop(hz, 30.0) } else { synth(12_000.0, fps, 0.5, 1.5, move |_| 1000.0 / hz) };
        for low_latency in [true, false] {
            let opts = |n| PacerOptions { mode: RateMode::Factor(n), low_latency, ..PacerOptions::default() };
            let (plain, _, _) = shown_sources(&trace, &opts(1));
            for n in [2, 4] {
                let (shown, _, report) = shown_sources(&trace, &opts(n));
                let mids = report.counters.presented_mids;
                eprintln!(
                    "{fps} fps on {hz} Hz at x{n}, low_latency {low_latency}: {} source frames of {}, {mids} \
                     in-betweens",
                    shown.len(),
                    plain.len()
                );
                assert!(
                    shown.len() as f64 >= 0.98 * plain.len() as f64 - 2.0,
                    "{fps} fps on {hz} Hz x{n}: {} of {}",
                    shown.len(),
                    plain.len()
                );
                // steady over half the display's rate the source leaves hz - fps ticks a second free
                let free = if fps == 0.0 { 1000.0 } else { 12.0 * (hz - fps) };
                assert!(mids as f64 > 0.85 * free, "{fps} fps on {hz} Hz x{n}: {mids} in-betweens of {free:.0}");
            }
        }
    }
}

#[test]
fn a_fixed_factor_with_no_free_tick_holds_no_backlog() {
    // 60 fps on 60 Hz: every tick is a source frame's, and those that wait from the start would stand there for good
    let trace = synth(20_000.0, 60.0, 0.5, 1.5, |_| 1000.0 / 60.0);
    for low_latency in [true, false] {
        let opts = |n| PacerOptions { mode: RateMode::Factor(n), low_latency, ..PacerOptions::default() };
        let (plain, doubled) = (run(&trace, &opts(1)), run(&trace, &opts(2)));
        let (one, two) = (plain.latency.mean_ms, doubled.latency.mean_ms);
        eprintln!("60 fps on 60 Hz, low_latency {low_latency}: {one:.1} ms from arrival at x1, {two:.1} at x2");
        assert!(two < one + 10.0, "low_latency {low_latency}: {two:.1} against {one:.1}");
        assert!(doubled.steady(5).iter().all(|s| s.presents >= 59), "{:?}", doubled.steady(5));
    }
}

/// Each present of a replay on a GPU that takes `pair_ms` and `mid_ms` one after another and does not report its
/// costs: when, the moment of the source it shows, and the factor. A pair the GPU is too far behind for is left out.
fn on_a_gpu(trace: &Trace, opts: &PacerOptions, pair_ms: f64, mid_ms: f64) -> Vec<(f64, f64, u32)> {
    let mut p = Pacer::new(opts).unwrap();
    let mut jobs: std::collections::VecDeque<(f64, Option<Request>)> = Default::default();
    let mut at: Vec<f64> = Vec::new();
    let mut made: Vec<Request> = Vec::new();
    let (mut free, mut shown) = (0.0f64, Vec::new());
    for e in &trace.events {
        let now = e.t();
        let mut asked = Vec::new();
        while jobs.front().is_some_and(|j| j.0 <= now) {
            let (done, request) = jobs.pop_front().unwrap();
            let Some(r) = request else {
                for r in p.pair_ready(done) {
                    free = free.max(done) + mid_ms;
                    jobs.push_back((free, Some(r)));
                }
                continue;
            };
            p.generated(done, r.id, Frame::Output(made.len() as u32));
            made.push(r);
        }
        match *e {
            TraceEvent::Source { t, pts, motion, .. } => {
                let id = at.len() as u32;
                at.push(t);
                let kind = IntervalKind::Motion;
                asked = p.source_frame(t, SourceFrame { id, pts_ms: pts, kind, motion, skipped: 0 });
                if p.wants_pair() && free < t + pair_ms {
                    free = free.max(t) + pair_ms;
                    jobs.push_back((free, None));
                }
            }
            TraceEvent::Tick { t } => {
                let tick = p.display_tick(t);
                if let Some(present) = tick.present {
                    let moment = match present.frame {
                        Frame::Source(id) => at[id as usize],
                        Frame::Output(n) => {
                            let (a, b) =
                                (at[made[n as usize].previous as usize], at[made[n as usize].current as usize]);
                            a + (b - a) * made[n as usize].t as f64
                        }
                    };
                    shown.push((t, moment, tick.factor));
                }
                asked = tick.generate;
            }
            _ => {}
        }
        for r in asked {
            free = free.max(now) + mid_ms;
            jobs.push_back((free, Some(r)));
        }
    }
    shown
}

#[test]
fn a_late_in_between_does_not_show_the_picture_going_back() {
    // the source frame shown for one of the second half is newer than the in-betweens behind it
    let opts = |mode| PacerOptions {
        mode,
        low_latency: true,
        pair_cost_seed_ms: 1.0,
        mid_cost_seed_ms: 1.0,
        gpu_timestamps: false,
        ..PacerOptions::default()
    };
    for (fps, mode) in [(24.0, RateMode::Auto), (24.0, RateMode::Factor(4)), (0.0, RateMode::Auto)] {
        let trace =
            if fps == 0.0 { bursty_desktop(180.0, 30.0) } else { synth(12_000.0, fps, 0.5, 1.5, |_| 1000.0 / 165.0) };
        let shown = on_a_gpu(&trace, &opts(mode), 9.0, 4.0);
        let back = shown.windows(2).filter(|w| w[1].1 < w[0].1 - 0.01).count();
        eprintln!("{fps} fps, {mode:?}: {back} steps back of {} pictures", shown.len());
        assert_eq!(back, 0, "{fps} fps, {mode:?}");
    }
}

#[test]
fn half_rate_fast_keeps_the_delay_of_x1_through_bursts() {
    use flyhigh_engine::pacer::HalfRate;
    for hz in [60.0, 144.0] {
        let trace = bursty_desktop(hz, 60.0);
        let opts =
            |mode| PacerOptions { mode, low_latency: true, half_rate: HalfRate::Fast, ..PacerOptions::default() };
        let (one, auto) = (run(&trace, &opts(RateMode::Factor(1))), run(&trace, &opts(RateMode::Auto)));
        let (one, auto) = (one.latency.mean_ms, auto.latency.mean_ms);
        eprintln!("bursts on {hz} Hz: {one:.1} ms from arrival at x1, {auto:.1} with Fast");
        assert!(auto < one + 4.0, "{hz} Hz: {auto:.1} ms against {one:.1}");
    }
}

#[test]
fn a_gpu_too_slow_for_the_free_ticks_lowers_auto() {
    // without GPU timestamps the in-betweens that do not come are all Auto has to go by
    let trace = bursty_desktop(240.0, 60.0);
    let opts = PacerOptions {
        low_latency: true,
        max_factor: 4,
        pair_cost_seed_ms: 1.0,
        mid_cost_seed_ms: 1.0,
        gpu_timestamps: false,
        ..PacerOptions::default()
    };
    for (pair_ms, mid_ms, least, most) in [(1.0, 1.0, 0.95, 1.0), (9.0, 4.0, 0.0, 0.5)] {
        let shown = on_a_gpu(&trace, &opts, pair_ms, mid_ms);
        let on = shown.iter().filter(|s| s.2 >= 2).count() as f64 / shown.len() as f64;
        eprintln!("bursts on 240 Hz, {pair_ms} + {mid_ms} ms: x2 or over {:.0} % of the time", on * 100.0);
        assert!((least..=most).contains(&on), "{pair_ms} + {mid_ms} ms: {on:.2}");
    }
}

#[test]
fn auto_leaves_x2_where_most_in_betweens_come_too_late() {
    // a source that takes x2 at 100 fps and goes on at 130, where 240 Hz has a free tick a frame or less, keeps x2
    let mut trace = synth(60_000.0, 1.0, 0.5, 1.5, |_| 1000.0 / 240.0);
    trace.events.retain(|e| !matches!(e, TraceEvent::Source { .. }));
    let (mut t, mut id) = (5.0, 0u32);
    while t < 60_000.0 {
        let kind = IntervalKind::Motion;
        trace.events.push(TraceEvent::Source { t, id, pts: t, kind, motion: Some(10.0), skipped: 0 });
        id += 1;
        t += 1000.0 / if t < 3000.0 { 100.0 } else { 130.0 };
    }
    trace.events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    let opts = PacerOptions {
        low_latency: true,
        max_factor: 2,
        pair_cost_seed_ms: 1.0,
        mid_cost_seed_ms: 1.0,
        gpu_timestamps: false,
        ..PacerOptions::default()
    };
    for (pair_ms, mid_ms, least, most) in [(1.0, 1.0, 1.0, 1.0), (6.0, 1.5, 1.0, 1.0), (9.0, 4.0, 0.0, 0.5)] {
        let shown = on_a_gpu(&trace, &opts, pair_ms, mid_ms);
        let settled: Vec<_> = shown.iter().filter(|s| s.0 >= 5000.0).collect();
        let on = settled.iter().filter(|s| s.2 >= 2).count() as f64 / settled.len() as f64;
        eprintln!("130 fps on 240 Hz, {pair_ms} + {mid_ms} ms: at x2 {:.0} % of the time", on * 100.0);
        assert!((least..=most).contains(&on), "{pair_ms} + {mid_ms} ms: {on:.2}");
    }
}

#[test]
fn auto_keeps_the_frames_of_a_source_of_bursts() {
    // each burst moved Auto on to its exact grid or off it, and the grid shows few frames of a rate it is no multiple of
    for hz in [120.0, 180.0, 240.0] {
        let trace = bursty_desktop(hz, 60.0);
        let opts = PacerOptions { pair_cost_seed_ms: 1.0, mid_cost_seed_ms: 1.0, ..PacerOptions::default() };
        let shown = on_a_gpu(&trace, &opts, 1.0, 1.0);
        let arrived: Vec<f64> = trace
            .events
            .iter()
            .filter_map(|e| matches!(e, TraceEvent::Source { .. }).then_some(e.t()))
            .filter(|t| (10_000.0..59_000.0).contains(t))
            .collect();
        let moments: std::collections::HashSet<u64> = shown.iter().map(|s| s.1.to_bits()).collect();
        let share = arrived.iter().filter(|t| moments.contains(&t.to_bits())).count() as f64 / arrived.len() as f64;
        let settled: Vec<_> = shown.iter().filter(|s| s.0 >= 10_000.0).collect();
        let switches = settled.windows(2).filter(|w| (w[0].2 >= 2) != (w[1].2 >= 2)).count();
        eprintln!("bursts on {hz} Hz: {:.0} % of the source frames, {switches} switches", share * 100.0);
        assert!(share > 0.9, "{hz} Hz: {share:.2}");
        assert_eq!(switches, 0, "{hz} Hz");
    }
}

#[test]
fn a_pause_of_a_quick_source_is_no_slower_rate() {
    // 160 fps that stands still for 0.7 s every second: a pause and a few quick frames averaged as 5 fps, and the delay
    // went to that rate's
    let mut trace = synth(30_000.0, 160.0, 0.5, 1.5, |_| 1000.0 / 240.0);
    trace.events.retain(|e| !matches!(e, TraceEvent::Source { t, .. } if t % 1000.0 > 300.0));
    for e in &mut trace.events {
        if let TraceEvent::Source { t, pts, .. } = e {
            *pts = *t;
        }
    }
    for low_latency in [false, true] {
        let opts = PacerOptions { low_latency, ..PacerOptions::default() };
        let r = run(&trace, &opts);
        eprintln!(
            "low_latency {low_latency}: {:.1} ms, {} rate changes",
            r.latency.max_ms, r.report.counters.rate_transitions
        );
        assert_eq!(r.report.counters.rate_transitions, 0, "low_latency {low_latency}");
        assert!(r.report.delay_ms < 65.0, "low_latency {low_latency}: {:.1} ms", r.report.delay_ms);
    }
}

#[test]
fn the_factor_of_a_grid_that_generates_is_two_or_more() {
    // 100 fps on 144 Hz: an interval holds one of the grid's slots or two, every one an in-between
    let r = run(&synth(10_000.0, 100.0, 0.5, 1.0, |_| 1000.0 / 144.0), &PacerOptions::default());
    assert!(r.report.plan.as_ref().is_some_and(|p| p.interpolation_allowed));
    assert!(r.steady(3).iter().all(|s| s.factor >= 2), "{:?}", r.steady(3));
}

#[test]
fn one_stop_or_another_video_keeps_auto_on_its_grid() {
    let grid = |sources: Vec<f64>| {
        let mut trace = synth(20_000.0, 1.0, 0.5, 1.5, |_| 1000.0 / 60.0);
        trace.events.retain(|e| !matches!(e, TraceEvent::Source { .. }));
        for (n, t) in sources.into_iter().enumerate() {
            let (id, kind) = (n as u32 % 16, IntervalKind::Motion);
            trace.events.push(TraceEvent::Source { t, id, pts: t, kind, motion: Some(10.0), skipped: 0 });
        }
        trace.events.sort_by(|a, b| a.t().total_cmp(&b.t()));
        run(&trace, &PacerOptions::default()).report.plan.is_some()
    };
    let every =
        |from: f64, to: f64, fps: f64| (0..).map(move |n| from + n as f64 * 1000.0 / fps).take_while(move |t| *t < to);
    assert!(grid(every(5.0, 8000.0, 25.0).chain(every(8600.0, 11_000.0, 25.0)).collect()), "one stop");
    assert!(grid(every(5.0, 8000.0, 50.0).chain(every(8020.0, 11_000.0, 25.0)).collect()), "another video");
}

/// Whether Auto is on its exact grid three seconds after two stops of `ms`, at 8 s and 5 s after its end. `media`: the
/// timestamps stand with the frames. `host`: the ticks stand too, and the frame that waited comes before or after the
/// late one.
fn grid_after_two_stops(fps: f64, hz: f64, rate: f64, ms: f64, media: bool, host: Option<f64>) -> bool {
    let second = 8000.0 + ms + 5000.0;
    let stop = |t: f64| [8000.0, second].into_iter().find(|at| (*at..at + ms).contains(&t));
    let mut trace = synth(second + ms + 3000.0, 1.0, 0.5, 1.5, |_| 1000.0 / hz);
    trace.events.retain(|e| !matches!(e, TraceEvent::Source { .. }) && (host.is_none() || stop(e.t()).is_none()));
    let (mut t, mut pts, mut id) = (5.0, 0.0, 0);
    while t < second + ms + 3000.0 {
        trace.events.push(TraceEvent::Source {
            t,
            id: id % 16,
            pts: pts * rate,
            kind: IntervalKind::Motion,
            motion: Some(10.0),
            skipped: 0,
        });
        let step = 1000.0 / fps;
        let next = match stop(t + step) {
            Some(at) => at + ms + host.unwrap_or(0.0),
            None => t + step,
        };
        pts += if media { step } else { next - t };
        (t, id) = (next, id + 1);
    }
    trace.events.sort_by(|a, b| a.t().total_cmp(&b.t()));
    let opts = PacerOptions { playback_rate: rate, ..PacerOptions::default() };
    run(&trace, &opts).report.plan.is_some()
}

#[test]
fn a_video_that_is_paused_or_buffers_stays_on_autos_grid() {
    for (fps, hz) in [(24.0, 60.0), (25.0, 60.0), (30.0, 144.0), (60.0, 144.0)] {
        for ms in [300.0, 600.0, 3000.0] {
            assert!(grid_after_two_stops(fps, hz, 1.0, ms, true, None), "{fps} fps on {hz} Hz, {ms} ms");
        }
        assert!(grid_after_two_stops(fps, hz, 2.0, 600.0, true, None), "{fps} fps on {hz} Hz at double speed");
    }
}

#[test]
fn a_host_that_stands_still_leaves_auto_on_its_grid() {
    for (fps, hz) in [(24.0, 60.0), (60.0, 144.0)] {
        // the frame that waited comes before the late tick or up to a tick after it
        for after in [0.0, 5.0, 10.0, 16.0] {
            assert!(grid_after_two_stops(fps, hz, 1.0, 700.0, false, Some(after)), "{fps} fps on {hz} Hz, {after} ms");
        }
    }
}

#[test]
fn a_game_that_hitches_stays_on_autos_grid_and_one_that_rests_leaves_it() {
    for (fps, hz) in [(60.0, 144.0), (60.0, 75.0), (100.0, 144.0)] {
        for ms in [150.0, 400.0] {
            assert!(grid_after_two_stops(fps, hz, 1.0, ms, false, None), "{fps} fps on {hz} Hz, {ms} ms");
        }
        assert!(!grid_after_two_stops(fps, hz, 1.0, 800.0, false, None), "{fps} fps on {hz} Hz at rest");
    }
}

#[test]
fn a_fixed_factor_over_the_display_rate_keeps_the_delay_of_its_mode() {
    use flyhigh_engine::pacer::trace::{replay_with, Compute};
    // a queue that is a tick behind where every tick has its frame stays behind
    let video = |n| PacerOptions { mode: RateMode::Factor(n), lookahead: true, ..PacerOptions::default() };
    let plain = |n| PacerOptions { mode: RateMode::Factor(n), ..PacerOptions::default() };
    let game = |n| PacerOptions { mode: RateMode::Factor(n), low_latency: true, ..PacerOptions::default() };
    let capped = |n| PacerOptions { min_present_interval_ms: 1000.0 / 90.0, ..game(n) };
    type Options<'a> = &'a dyn Fn(u32) -> PacerOptions;
    let cases: [(&str, Options, f64, f64, u32, f64); 7] = [
        ("video", &video, 60.0, 60.0, 2, 18.0),
        ("video", &video, 30.0, 60.0, 4, 18.0),
        ("video", &video, 24.0, 60.0, 4, 18.0),
        ("factors", &plain, 24.0, 60.0, 4, 18.0),
        ("low_latency", &game, 120.0, 120.0, 2, 9.0),
        ("low_latency", &game, 120.0, 60.0, 4, 9.0),
        ("low_latency on a host with a present limit", &capped, 60.0, 120.0, 2, 18.0),
    ];
    for (name, opts, fps, hz, n, more) in cases {
        let trace = synth(20_000.0, fps, 0.5, 1.5, |_| 1000.0 / hz);
        let trace = Trace {
            events: trace.events.into_iter().filter(|e| !matches!(e, TraceEvent::Cost { .. })).collect(),
            ..trace
        };
        let latency = |n| replay_with(&trace, &opts(n), Some(Compute { pair_ms: 1.0, mid_ms: 1.0 })).unwrap().latency;
        let (one, many) = (latency(1), latency(n));
        eprintln!(
            "{name}, {fps} fps on {hz} Hz: {:.1} ms from arrival at x1, {:.1} at x{n}",
            one.mean_ms, many.mean_ms
        );
        assert!(many.mean_ms < one.mean_ms + more, "{name}, {fps} fps on {hz} Hz: {many:?} against {one:?}");
        assert!(many.max_ms < many.mean_ms + 2000.0 / hz + 1.0, "{name}, {fps} fps on {hz} Hz: {many:?}");
    }
}

#[test]
fn arrival_timestamps_show_an_uneven_game_at_its_own_moments() {
    use flyhigh_engine::pacer::{Timestamps, UnevenSource};
    // the host passes the capture times and says so; the game starts each frame as the one before is shown
    let frames = uneven_game(14.0);
    let captured: Vec<f64> = frames.iter().map(|f| f.1).collect();
    let shows: Vec<f64> =
        (0..frames.len()).map(|k| if k == 0 { frames[0].0 - 25.0 } else { frames[k - 1].0 }).collect();
    let opts = |uneven_source, timestamps| PacerOptions {
        low_latency: true,
        uneven_source,
        timestamps,
        mid_cost_seed_ms: 1.0,
        pair_cost_seed_ms: 2.0,
        ..PacerOptions::default()
    };
    for hz in [240.0, 144.0] {
        let tick = 1000.0 / hz;
        let (content, _) = presents(&opts(UnevenSource::Even, Timestamps::Content), tick, &frames, &captured, 6000.0);
        let (arrival, _) = presents(&opts(UnevenSource::Even, Timestamps::Arrival), tick, &frames, &captured, 6000.0);
        let (by_host, _) = presents(&opts(UnevenSource::Even, Timestamps::Content), tick, &frames, &shows, 6000.0);
        let (c, a, h) =
            (evenness(&content, tick, &shows), evenness(&arrival, tick, &shows), evenness(&by_host, tick, &shows));
        eprintln!(
            "{hz} Hz, step error by the game's moments: capture times {:.2} ms, Arrival {:.2}, the host's own {:.2}",
            c.2, a.2, h.2
        );
        assert!(a.2 < c.2 / 2.0 && a.2 < h.2 + 0.5, "{hz} Hz: {:.2} against {:.2} and {:.2}", a.2, c.2, h.2);
        assert!(a.0 > 0.9 && a.1 < 0.5, "{hz} Hz: {a:?}");
    }
    // frames that come evenly keep their own timestamps: the same pictures as with Content
    for (fps, hz) in [(60.0, 144.0), (100.0, 240.0), (40.0, 165.0)] {
        let tick = 1000.0 / hz;
        let frames: Vec<(f64, f64)> = (0..(12.0 * fps) as usize)
            .map(|n| (n as f64 * 1000.0 / fps / tick).ceil() * tick)
            .map(|captured| (captured + 0.5, captured))
            .collect();
        let pts: Vec<f64> = frames.iter().map(|f| f.1).collect();
        for uneven in [UnevenSource::Fast, UnevenSource::Even] {
            let content = presents(&opts(uneven, Timestamps::Content), tick, &frames, &pts, 3000.0);
            assert_eq!(
                presents(&opts(uneven, Timestamps::Arrival), tick, &frames, &pts, 3000.0),
                content,
                "{fps} on {hz}"
            );
        }
    }
}

#[test]
fn spread_auto_shows_the_source_frame_sooner_when_polled() {
    // a polling host's half-tick spacing lets a game's source frame come 0.6 of a tick sooner; on ticks the floor of
    // a tick apart keeps the even layout
    let tick = 1000.0 / 144.0;
    let frames: Vec<(f64, f64)> =
        (0..600).map(|n| (n as f64 * 1000.0 / 60.0, n as f64 * 1000.0 / 60.0 - 0.5)).collect();
    let pts: Vec<f64> = frames.iter().map(|f| f.1).collect();
    let opts = |spread| PacerOptions { low_latency: true, spread, ..PacerOptions::default() };
    assert!(PacerOptions { spread: 0.1, ..PacerOptions::default() }.validate().is_err());
    let (even, _) = presents(&opts(1.0), tick, &frames, &pts, 3000.0);
    let (auto, _) = presents(&opts(0.0), tick, &frames, &pts, 3000.0);
    assert_eq!(auto, even, "on ticks");
}

/// A host with a GPU of its own speed on a `hz` display: one queue, each stage taking its time, a frame reported
/// `generated` when it is done and one past its deadline left out.
struct GpuHost {
    pacer: Pacer,
    hz: f64,
    pair_ms: f64,
    mid_ms: f64,
    /// What the very first pair takes on top.
    cold_ms: f64,
    timestamps: bool,
    kind: fn(u32) -> IntervalKind,
    ticks: u32,
    frame: u32,
    next_frame: f64,
    work: std::collections::VecDeque<(f64, Option<Request>)>,
    free_at: f64,
    done: std::collections::VecDeque<(f64, Stage, f64, Option<u64>)>,
    /// The time each source frame and each generated one shows.
    pts: Vec<f64>,
    of_output: std::collections::HashMap<u32, f64>,
    /// When in-betweens were asked for, and every present: when, and the time it shows.
    asked: Vec<f64>,
    shown: Vec<(f64, f64)>,
}

impl GpuHost {
    fn new(opts: &PacerOptions, hz: f64, pair_ms: f64, mid_ms: f64, timestamps: bool) -> GpuHost {
        GpuHost {
            pacer: Pacer::new(opts).unwrap(),
            hz,
            pair_ms,
            mid_ms,
            cold_ms: 0.0,
            timestamps,
            kind: |_| IntervalKind::Motion,
            ticks: 0,
            frame: 0,
            next_frame: 0.0,
            work: Default::default(),
            free_at: 0.0,
            done: Default::default(),
            pts: vec![0.0],
            of_output: Default::default(),
            asked: Vec::new(),
            shown: Vec::new(),
        }
    }

    fn run_gpu(&mut self, now: f64) {
        while let Some((at, request)) = self.work.front().copied() {
            let start = self.free_at.max(at);
            if start > now {
                break;
            }
            self.work.pop_front();
            if request.is_some_and(|r| self.pacer.deadline_ms(r.id).is_none_or(|d| d < start)) {
                continue;
            }
            let (stage, ms) = match request {
                Some(_) => (Stage::Mid, self.mid_ms),
                None => (Stage::Pair, self.pair_ms + std::mem::take(&mut self.cold_ms)),
            };
            self.free_at = start + ms;
            self.done.push_back((self.free_at, stage, ms, request.map(|r| r.id)));
        }
        while let Some((at, stage, ms, request)) = self.done.front().copied().filter(|d| d.0 <= now) {
            self.done.pop_front();
            if let Some(id) = request {
                self.pacer.generated(at, id, Frame::Output(id as u32));
            }
            if self.timestamps {
                self.pacer.cost_sample(at, stage, ms);
            }
        }
    }

    fn submit(&mut self, now: f64, requests: Vec<Request>) {
        for r in requests {
            self.asked.push(now);
            let (a, b) = (self.pts[r.previous as usize], self.pts[r.current as usize]);
            self.of_output.insert(r.id as u32, a + (b - a) * f64::from(r.t));
            self.work.push_back((now, Some(r)));
        }
        self.run_gpu(now);
    }

    fn play(&mut self, fps: f64, seconds: f64) {
        let end = f64::from(self.ticks) * 1000.0 / self.hz + seconds * 1000.0;
        loop {
            let tick = f64::from(self.ticks) * 1000.0 / self.hz;
            let now = tick.min(self.next_frame);
            if now >= end {
                break;
            }
            self.run_gpu(now);
            if self.next_frame <= tick {
                self.frame += 1;
                self.pts.push(now);
                let kind = (self.kind)(self.frame);
                let f = SourceFrame { id: self.frame, pts_ms: now, kind, motion: Some(5.0), skipped: 0 };
                let left = self.pacer.source_frame(now, f);
                self.submit(now, left);
                if self.pacer.wants_pair() {
                    self.work.push_back((now, None));
                }
                let ready = self.pacer.pair_ready(now);
                self.submit(now, ready);
                self.next_frame += 1000.0 / fps;
            } else {
                let t = self.pacer.display_tick(now);
                self.shown.extend(t.present.map(|p| match p.frame {
                    Frame::Source(id) => (now, self.pts[id as usize]),
                    Frame::Output(id) => (now, self.of_output[&id]),
                }));
                self.submit(now, t.generate);
                self.ticks += 1;
            }
        }
    }

    fn now(&self) -> f64 {
        f64::from(self.ticks) * 1000.0 / self.hz
    }

    fn asked_from(&self, from: f64) -> usize {
        self.asked.iter().filter(|t| **t >= from).count()
    }

    fn pictures_from(&self, from: f64) -> usize {
        self.shown.iter().filter(|s| s.0 >= from).count()
    }

    /// The longest one picture stood from `from` on.
    fn longest_stand(&self, from: f64) -> f64 {
        self.shown.windows(2).filter(|w| w[1].0 >= from).map(|w| w[1].0 - w[0].0).fold(0.0, f64::max)
    }
}

/// Pictures from `from` on that show an earlier time than the one before.
fn steps_back(shown: &[(f64, f64)], from: f64) -> usize {
    shown.windows(2).filter(|w| w[1].0 >= from && w[1].1 < w[0].1 - 0.01).count()
}

fn low_latency(mode: RateMode) -> PacerOptions {
    PacerOptions { mode, low_latency: true, ..PacerOptions::default() }
}

#[test]
fn a_quick_source_gets_in_betweens_from_its_first_pair() {
    let limited = PacerOptions { fps_limit: Some(200.0), ..low_latency(RateMode::Auto) };
    for (opts, within_ms) in [
        (low_latency(RateMode::Factor(2)), 20.0),
        (low_latency(RateMode::Factor(4)), 20.0),
        (PacerOptions { low_latency: false, ..low_latency(RateMode::Factor(2)) }, 40.0),
        // the exact grids measure the source first
        (low_latency(RateMode::DisplayHz), 150.0),
        (limited, 150.0),
    ] {
        for fps in [60.0, 83.0, 100.0, 118.0] {
            for timestamps in [true, false] {
                let mut h = GpuHost::new(&opts, 240.0, 1.3, 0.2, timestamps);
                h.play(fps, 10.0);
                let first = h.asked.first().copied();
                let case = format!("{:?} {:?} {fps} fps, timestamps {timestamps}", opts.mode, opts.fps_limit);
                eprintln!("{case}: first at {first:?} ms, {} in-betweens of {} frames", h.asked.len(), h.frame);
                assert!(first.is_some_and(|t| t <= within_ms), "{case}: first at {first:?}");
                assert!(h.asked.len() as f64 >= 0.95 * f64::from(h.frame), "{case}: {}", h.asked.len());
                assert_eq!(h.pacer.counters().probes, 0, "{case}");
            }
        }
    }
}

#[test]
fn a_mode_change_of_the_host_does_not_stop_a_quick_source() {
    let mut h = GpuHost::new(&low_latency(RateMode::Factor(2)), 240.0, 1.3, 0.2, true);
    h.play(100.0, 3.0);
    let now = h.now();
    h.pacer.mode_change(now);
    h.play(100.0, 1.0);
    assert!(h.asked_from(now) >= 97, "{} in the second after it", h.asked_from(now));
}

#[test]
fn a_cold_first_pair_does_not_stop_a_fixed_factor() {
    for mode in [RateMode::Factor(2), RateMode::Factor(4)] {
        let mut h = GpuHost::new(&low_latency(mode), 240.0, 1.3, 0.2, true);
        h.cold_ms = 25.0;
        h.play(100.0, 1.0);
        assert!(h.asked.len() >= 90, "{mode:?}: {} in the first second", h.asked.len());
    }
}

#[test]
fn a_gpu_too_slow_and_not_measured_ends_without_generation() {
    for (mode, fps) in [
        (RateMode::Factor(2), 100.0),
        (RateMode::Factor(4), 100.0),
        (RateMode::Factor(8), 144.0),
        (RateMode::Factor(8), 222.0),
    ] {
        let mut h = GpuHost::new(&low_latency(mode), 240.0, 14.0, 4.0, false);
        h.play(fps, 40.0);
        let (asked, stand) = (h.asked_from(1000.0), h.longest_stand(500.0));
        let pictures = h.pictures_from(10_000.0) as f64 / 30.0;
        eprintln!("{mode:?} at {fps} fps: {asked} asked for after the first second, stood {stand:.0} ms, {pictures:.0} a second");
        assert!(asked <= 1500, "{mode:?} at {fps} fps: {asked} asked for");
        assert!(stand <= 100.0, "{mode:?} at {fps} fps: a picture stood {stand:.0} ms");
        assert!(pictures >= 0.95 * fps, "{mode:?} at {fps} fps: {pictures:.0} pictures a second");
    }
}

#[test]
fn a_source_too_quick_at_first_gets_its_in_betweens_once_it_slows() {
    for timestamps in [true, false] {
        let mut h = GpuHost::new(&low_latency(RateMode::Factor(2)), 240.0, 1.3, 0.2, timestamps);
        h.play(222.0, 60.0);
        let now = h.now();
        h.play(100.0, 2.0);
        let asked = h.asked_from(now);
        assert!(asked >= 190, "timestamps {timestamps}: {asked} in two seconds at 100 fps");
    }
}

#[test]
fn a_gpu_busy_for_a_minute_gets_its_factor_back() {
    let mut h = GpuHost::new(&low_latency(RateMode::Factor(2)), 240.0, 14.0, 4.0, true);
    h.play(100.0, 60.0);
    (h.pair_ms, h.mid_ms) = (1.3, 0.2);
    h.play(100.0, 25.0);
    let asked = h.asked_from(h.now() - 1000.0);
    assert!(asked >= 98, "{asked} in the last second");
}

#[test]
fn a_probe_is_not_spent_on_held_frames() {
    let mut h = GpuHost::new(&low_latency(RateMode::Factor(2)), 240.0, 1.3, 0.2, true);
    h.kind = |id| if id % 3 == 0 { IntervalKind::Motion } else { IntervalKind::Hold };
    h.play(60.0, 3.0);
    let now = h.now();
    for _ in 0..4 {
        h.pacer.cost_sample(now, Stage::Pair, 60.0);
    }
    h.play(60.0, 6.0);
    let asked = h.asked_from(h.now() - 1000.0);
    assert!(asked >= 19, "{asked} in-betweens in the last second of 20 moving pairs");
    assert_eq!(h.pacer.counters().probes, 1);
}

#[test]
fn a_new_mode_starts_at_its_own_delay_without_a_stand() {
    let (f, auto, display) = (RateMode::Factor, RateMode::Auto, RateMode::DisplayHz);
    for (low, video) in [(true, false), (false, false), (false, true)] {
        for (from, to) in [
            (auto, f(2)),
            (f(2), auto),
            (f(2), f(4)),
            (f(4), f(2)),
            (f(2), f(1)),
            (f(1), f(2)),
            (display, f(2)),
            (f(2), display),
        ] {
            for fps in [60.0, 90.0] {
                let mut opts = PacerOptions { max_factor: 2, low_latency: low, lookahead: video, ..low_latency(from) };
                let mut h = GpuHost::new(&opts, 240.0, 1.3, 0.2, true);
                h.play(fps, 5.0);
                let (now, before) = (h.now(), h.pacer.delay_ms());
                opts.mode = to;
                h.pacer.set_options(now, &opts).unwrap();
                let after = h.pacer.delay_ms();
                h.play(fps, 1.0);
                let stand = h.longest_stand(now);
                h.play(fps, 6.0);
                let settled = h.pacer.delay_ms();
                let case = format!("{from:?} to {to:?}, {fps} fps, low latency {low}, video {video}");
                eprintln!("{case}: {before:.1} ms, {after:.1} after, {settled:.1} settled, stood {stand:.1} ms");
                // the costs are not known yet where nothing was generated before
                let known = from != f(1);
                if known {
                    // an exact mode finds its rate first, and rises by an interval a frame
                    assert!((after - settled).abs() <= 20.0, "{case}: {after:.1} against {settled:.1} settled");
                }
                if known && low && to != display {
                    assert!((after - settled).abs() <= 3.0, "{case}: {after:.1} against {settled:.1} settled");
                }
                let least = 1000.0 / fps + (after - before).max(0.0);
                assert!(stand <= least + 9.0, "{case}: a picture stood {stand:.1} ms, {least:.1} at the least");
                assert_eq!(steps_back(&h.shown, now), 0, "{case}: pictures went back");
            }
        }
    }
}

#[test]
fn a_spike_does_not_stop_a_limited_auto_for_good() {
    let opts = PacerOptions { fps_limit: Some(120.0), ..low_latency(RateMode::Auto) };
    let mut h = GpuHost::new(&opts, 240.0, 1.3, 0.2, true);
    h.play(60.0, 3.0);
    let now = h.now();
    h.pacer.cost_sample(now, Stage::Pair, 60.0);
    h.play(60.0, 8.0);
    let asked = h.asked_from(h.now() - 1000.0);
    assert!(asked >= 58, "{asked} in-betweens in the last second");

    let mut h = GpuHost::new(&opts, 240.0, 14.0, 4.0, true);
    h.play(100.0, 40.0);
    let (asked, pictures) = (h.asked_from(1000.0), h.pictures_from(10_000.0) as f64 / 30.0);
    assert!(asked <= 100, "a GPU too slow for x2: {asked} asked for after the first second");
    assert!(pictures >= 97.0, "a GPU too slow for x2: {pictures:.0} pictures a second");
}

/// Uneven frames as (captured, handed over): each interval 0.35 to 1.65 of `1000 / fps`, handed over 1.3 to 14 ms later.
fn late_game(seed: u64, fps: f64, seconds: f64) -> Vec<(f64, f64)> {
    let mut seed = seed;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let (mut t, mut handed, mut frames) = (20.0, 0.0f64, Vec::new());
    while t < seconds * 1000.0 {
        handed = (t + 1.3 + 12.7 * rnd().powi(2)).max(handed + 0.3);
        frames.push((t, handed));
        t += 1000.0 / fps * (0.35 + 1.3 * rnd());
    }
    frames
}

struct TextureRun {
    /// (handed over, the Pacer's delay after it)
    delays: Vec<(f64, f64)>,
    /// (when, the pair's frames)
    shown: Vec<(f64, u32, u32)>,
    missed: usize,
}

impl TextureRun {
    fn most_delay(&self) -> f64 {
        self.delays.iter().fold(0.0, |most, d| most.max(d.1))
    }

    fn longest_stand(&self, end: f64) -> f64 {
        let times = self.shown.iter().map(|s| s.0).chain([end]);
        times.fold((0.0, 0.0f64), |(last, most), t| (t, most.max(t - last))).1
    }
}

/// Rules: `textures` in all; a capture with none free is missed, as is one `missed` names; a texture is free once a later
/// frame is shown.
fn texture_host(
    opts: &PacerOptions,
    hz: f64,
    frames: &[(f64, f64)],
    textures: usize,
    missed: impl Fn(usize) -> bool,
) -> TextureRun {
    let mut p = Pacer::new(opts).unwrap();
    let mut run = TextureRun { delays: Vec::new(), shown: Vec::new(), missed: 0 };
    let mut made: std::collections::HashMap<u32, Request> = std::collections::HashMap::new();
    let (mut busy, mut taken) = (Vec::<u32>::new(), std::collections::VecDeque::<(usize, u32)>::new());
    let (mut next, mut gap) = (0, 0);
    let give = |p: &mut Pacer, now: f64, reqs: Vec<Request>, made: &mut std::collections::HashMap<u32, Request>| {
        for r in reqs {
            let out = made.len() as u32;
            made.insert(out, r);
            p.generated(now, r.id, Frame::Output(out));
        }
    };
    let tick = 1000.0 / hz;
    for i in 0..(frames.last().unwrap().0 / tick) as i64 {
        let now = i as f64 * tick;
        loop {
            let captured = frames.get(next).map_or(f64::INFINITY, |f| f.0);
            let handed = taken.front().map_or(f64::INFINITY, |t| frames[t.0].1);
            if captured.min(handed) > now {
                break;
            }
            if captured <= handed {
                if missed(next) || busy.len() >= textures {
                    gap += 1;
                    run.missed += 1;
                } else {
                    busy.push(next as u32);
                    taken.push_back((next, std::mem::take(&mut gap)));
                }
                next += 1;
                continue;
            }
            let (k, skipped) = taken.pop_front().unwrap();
            let f = SourceFrame {
                id: k as u32,
                pts_ms: frames[k].0,
                kind: IntervalKind::Motion,
                motion: Some(5.0),
                skipped,
            };
            let flush = p.source_frame(handed, f);
            give(&mut p, handed, flush, &mut made);
            let soon = p.pair_ready(handed);
            give(&mut p, handed, soon, &mut made);
            p.cost_sample(handed, Stage::Pair, 5.0);
            p.cost_sample(handed, Stage::Mid, 0.7);
            run.delays.push((handed, p.delay_ms()));
        }
        let t = p.display_tick(now);
        give(&mut p, now, t.generate, &mut made);
        if let Some(present) = t.present {
            let (a, b) = match present.frame {
                Frame::Source(id) => (id, id),
                Frame::Output(o) => (made[&o].previous, made[&o].current),
            };
            busy.retain(|id| *id >= a);
            run.shown.push((now, a, b));
        }
    }
    run
}

fn even_on_arrivals() -> PacerOptions {
    use flyhigh_engine::pacer::{Timestamps, UnevenSource};
    PacerOptions {
        low_latency: true,
        uneven_source: UnevenSource::Even,
        timestamps: Timestamps::Arrival,
        delay_floor_ms: 10.0,
        mid_cost_seed_ms: 1.0,
        pair_cost_seed_ms: 2.0,
        ..PacerOptions::default()
    }
}

#[test]
fn even_does_not_run_away_with_a_host_short_of_textures() {
    // six textures hold 150 ms of a 40 fps game: a delay that grew with the gaps would keep more of them busy and make
    // more gaps
    for seed in 1..=6 {
        let frames = late_game(seed, 40.0, 40.0);
        // every eighth frame is missed for a while whatever the textures, which sets the circle going
        let hiccup = |k: usize| (200..500).contains(&k) && k % 8 == 0;
        let run = texture_host(&even_on_arrivals(), 180.0, &frames, 6, hiccup);
        let end = frames.last().unwrap().0;
        let most = run.most_delay();
        eprintln!("seed {seed}: {most:.0} ms at the most, stood {:.0}, {} missed", run.longest_stand(end), run.missed);
        assert!(most < 80.0, "seed {seed}: {most:.0} ms");
        assert!(run.longest_stand(end) < 170.0, "seed {seed}: stood {:.0} ms", run.longest_stand(end));
        assert!(run.missed <= 45, "seed {seed}: {} frames missed", run.missed);
    }
}

#[test]
fn even_keeps_its_delay_within_delay_max() {
    use flyhigh_engine::pacer::Timestamps;
    let mut seed = 11u64;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for run in 0..200 {
        let mut frames = Vec::new();
        let (mut t, mut handed) = (20.0, 0.0f64);
        while t < 15_000.0 {
            let stall = if rnd() < 0.02 { 300.0 * rnd() } else { 0.0 };
            handed = (t + 1.0 + 20.0 * rnd() + stall).max(handed + 0.3);
            frames.push((t, handed));
            t += if rnd() < 0.01 { 900.0 * rnd() } else { 5.0 + 50.0 * rnd() };
        }
        let gaps: Vec<bool> = (0..frames.len()).map(|_| rnd() < 0.1).collect();
        let max = 40.0 + 140.0 * rnd();
        let timestamps = if run % 2 == 0 { Timestamps::Arrival } else { Timestamps::Content };
        let mode = if run % 4 < 2 { RateMode::Auto } else { RateMode::DisplayHz };
        let opts = PacerOptions { delay_max_ms: max, timestamps, mode, ..even_on_arrivals() };
        let most = texture_host(&opts, 180.0, &frames, 4 + run % 9, |k| gaps[k]).most_delay();
        assert!(most <= max, "run {run}: {most:.1} ms, {max:.1} allowed");
    }
}

#[test]
fn even_comes_out_of_a_pause_at_the_delay_it_had() {
    for pause in [600.0, 3000.0] {
        for seed in 1..=4 {
            let frames = late_game(seed, 40.0, 26.0);
            let missed = |k: usize| {
                let t = frames[k].0;
                k % 9 == 8 || [12_000.0, 17_000.0].iter().any(|from| (*from..from + pause).contains(&t))
            };
            let run = texture_host(&even_on_arrivals(), 180.0, &frames, 64, missed);
            for from in [12_000.0, 17_000.0] {
                let back = from + pause;
                let before = run.delays.iter().rfind(|d| d.0 < from).unwrap().1;
                let after = run.delays.iter().filter(|d| (back..back + 2000.0).contains(&d.0));
                let after = after.fold(0.0f64, |most, d| most.max(d.1));
                let first = (0..frames.len()).find(|k| frames[*k].0 >= back).unwrap() as u32;
                let between = run.shown.iter().find(|s| s.1 >= first && s.1 != s.2).unwrap().2;
                eprintln!("{pause} ms, seed {seed}: {before:.0} ms before, {after:.0} after, at {}", between - first);
                assert!(after < before + 15.0, "{pause} ms, seed {seed}: {before:.0} ms before, {after:.0} after");
                assert!(between <= first + 3, "{pause} ms, seed {seed}: in-betweens from frame {}", between - first);
            }
        }
    }
}

#[test]
fn even_shows_the_source_frames_until_its_delay_covers_the_pairs() {
    for fps in [30.0, 40.0, 60.0] {
        for seed in 1..=6 {
            let frames = late_game(seed, fps, 8.0);
            let run = texture_host(&even_on_arrivals(), 180.0, &frames, 6, |_| false);
            let stand = run.longest_stand(frames.last().unwrap().0);
            eprintln!("{fps} fps, seed {seed}: stood {stand:.0} ms, {} missed", run.missed);
            assert!(stand < 100.0, "{fps} fps, seed {seed}: stood {stand:.0} ms");
        }
    }
}

/// A game `wander` off its pace, captured on the display's ticks, and a host that ticks 1 ms after them, but for the span
/// `free`, where it ticks every millisecond: (when each frame was shown, how often the grid started, the share of the
/// time it was on).
fn on_ticks(
    fps: f64,
    hz: f64,
    wander: f64,
    seed: u64,
    seconds: f64,
    free: std::ops::Range<f64>,
) -> (Vec<f64>, u32, f64) {
    let mut seed = seed;
    let mut rnd = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut p = Pacer::new(&PacerOptions { max_factor: 8, ..even_on_arrivals() }).unwrap();
    let (mut now, mut at, mut id, mut out) = ((0.02 * hz).ceil() * 1000.0 / hz + 1.0, 20.0, 0u32, 0u32);
    let (mut shown, mut starts, mut on, mut on_ms) = (Vec::new(), 0, false, 0.0);
    // one frame after the other: (done at, request)
    let (mut gpu, mut free_at) = (std::collections::VecDeque::<(f64, u64)>::new(), 0.0f64);
    while now < seconds * 1000.0 {
        let mut ask = |at: f64, reqs: Vec<Request>, gpu: &mut std::collections::VecDeque<(f64, u64)>| {
            for r in reqs {
                free_at = free_at.max(at) + 0.25;
                gpu.push_back((free_at, r.id));
            }
        };
        let captured = (at * hz / 1000.0).ceil() * 1000.0 / hz;
        if captured + 1.0 <= now {
            let arrived = captured + 1.0;
            id += 1;
            let f = SourceFrame { id, pts_ms: captured, kind: IntervalKind::Motion, motion: Some(5.0), skipped: 0 };
            let mut reqs = p.source_frame(arrived, f);
            reqs.extend(p.pair_ready(arrived + 0.5));
            ask(arrived + 2.8, reqs, &mut gpu);
            p.cost_sample(arrived, Stage::Pair, 2.8);
            p.cost_sample(arrived, Stage::Mid, 0.25);
            p.cost_sample(arrived, Stage::Present, 0.25);
            at += 1000.0 / fps * (1.0 - wander + 2.0 * wander * rnd());
        }
        while gpu.front().is_some_and(|(done, _)| *done <= now) {
            let (done, r) = gpu.pop_front().unwrap();
            out += 1;
            p.generated(done, r, Frame::Output(out));
        }
        let t = p.display_tick(now);
        ask(now, t.generate, &mut gpu);
        if t.present.is_some() {
            shown.push(now);
        }
        let grid = p.report().plan.is_some_and(|plan| plan.output_hz.is_some());
        starts += u32::from(grid && !on);
        on = grid;
        let next = now + if free.contains(&now) { 1.0 } else { 1000.0 / hz };
        on_ms += if on { next - now } else { 0.0 };
        now = next;
    }
    (shown, starts, on_ms / now)
}

#[test]
fn even_stays_on_its_grid_through_an_even_stretch() {
    for seed in 1..=6 {
        let (_, starts, on) = on_ticks(90.0, 240.0, 0.33, seed, 60.0, 0.0..0.0);
        eprintln!("seed {seed}: {starts} starts, on {:.0} %", on * 100.0);
        assert!(starts <= 2, "seed {seed}: the grid started {starts} times in a minute");
        assert!(on > 0.7, "seed {seed}: on the grid {:.0} % of the time", on * 100.0);
    }
}

#[test]
fn even_forgets_the_drops_of_another_tick_rate() {
    // the host leaves the compositor for 0.6 s and ticks on a 1 ms timer: what was dropped then is no limit of 240 Hz
    for seed in 1..=6 {
        let after = |away: bool| {
            let free = if away { 12_000.0..12_600.0 } else { 0.0..0.0 };
            let (shown, ..) = on_ticks(64.0, 240.0, 0.6, seed, 16.0, free);
            shown.iter().filter(|t| **t >= 13_000.0).count() / 3
        };
        let (stayed, away) = (after(false), after(true));
        eprintln!("seed {seed}: {away} a second after it, {stayed} without it");
        assert!(away * 10 >= stayed * 9, "seed {seed}: {away} frames a second after it, {stayed} without it");
    }
}

#[test]
fn even_does_not_take_a_short_delay_for_a_slow_gpu() {
    for seed in 1..=8 {
        let (shown, ..) = on_ticks(40.0, 240.0, 0.6, seed, 8.0, 0.0..0.0);
        let first = shown.iter().filter(|t| (2_000.0..8_000.0).contains(*t)).count() / 6;
        eprintln!("seed {seed}: {first} a second at the start");
        assert!(first > 220, "seed {seed}: {first} frames a second at the start");
    }
}
