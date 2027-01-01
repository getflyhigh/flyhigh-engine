//! Generated sessions through the Pacer: options, rates, GPU costs and disturbances are drawn together, and a session
//! that breaks a rule is shrunk to a small one. `PROPTEST_CASES` sets how many, `PROPTEST_RNG_SEED` another draw.
use flyhigh_engine::pacer::{Frame, IntervalKind, Pacer, PacerOptions, RateMode, Request, SourceFrame, Stage};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngSeed};
use std::collections::VecDeque;

/// What happens to the source or the host. One ends before the next begins.
#[derive(Clone, Copy, Debug)]
enum Event {
    /// The source gives nothing for this long.
    Gap { ms: f64 },
    /// The source runs at this rate from here on.
    Rate { fps: f64 },
    /// The source runs at this rate for a second.
    Slow { fps: f64 },
    /// The host's loop stands still: no ticks, and the source frames of that time are missed.
    Stall { ms: f64 },
    /// The host reports a resize or a fullscreen change.
    ModeChange,
}

#[derive(Clone, Debug)]
struct Session {
    hz: f64,
    fps: f64,
    mode: RateMode,
    lookahead: bool,
    low_latency: bool,
    /// How late a frame arrives against its timestamp, at most, as a share of the source interval.
    jitter: f64,
    /// What a pair and an in-between take on the GPU, which does one thing at a time.
    pair_ms: f64,
    mid_ms: f64,
    /// Each event, and the time since the end of the one before.
    events: Vec<(f64, Event)>,
    seed: u32,
}

fn event() -> impl Strategy<Value = Event> {
    prop_oneof![
        (50u32..800).prop_map(|ms| Event::Gap { ms: ms as f64 }),
        prop::sample::select(vec![24.0, 25.0, 30.0, 50.0, 60.0]).prop_map(|fps| Event::Rate { fps }),
        (1u32..12).prop_map(|fps| Event::Slow { fps: fps as f64 }),
        (60u32..400).prop_map(|ms| Event::Stall { ms: ms as f64 }),
        Just(Event::ModeChange),
    ]
}

fn session() -> impl Strategy<Value = Session> {
    (
        prop::sample::select(vec![60.0, 75.0, 120.0, 144.0, 165.0, 240.0]),
        prop::sample::select(vec![24.0, 25.0, 30.0, 50.0, 60.0]),
        prop_oneof![(2u32..6).prop_map(RateMode::Factor), Just(RateMode::Auto), Just(RateMode::DisplayHz)],
        // video mode is for videos, low latency for games
        prop::sample::select(vec![(false, false), (true, false), (false, true)]),
        prop_oneof![Just(0.0), 0.0..0.2],
        (prop_oneof![Just(0.5), 0.5..8.0], prop_oneof![Just(0.2), 0.2..8.0]),
        prop::collection::vec((200u32..2000, event()), 0..4),
        any::<u32>(),
    )
        .prop_map(|(hz, fps, mode, (lookahead, low_latency), jitter, (pair_ms, mid_ms), events, seed)| Session {
            hz,
            fps,
            mode,
            lookahead,
            low_latency,
            jitter,
            pair_ms,
            mid_ms,
            events: events.into_iter().map(|(ms, e)| (ms as f64, e)).collect(),
            seed,
        })
}

/// A call the host makes.
#[derive(Clone, Copy, Debug)]
enum Call {
    Source { pts_ms: f64, skipped: u32 },
    ModeChange,
    Stall { ms: f64 },
    Tick,
}

/// The time the source still runs undisturbed after the last event, and the time the host ticks on without it.
const QUIET_MS: f64 = 3000.0;
const DRAIN_MS: f64 = 1000.0;

/// The host's calls in order of time, and when the source ends.
fn calls(s: &Session) -> (Vec<(f64, Call)>, f64) {
    let mut end = 1000.0;
    let mut spans = Vec::new();
    for &(after, e) in &s.events {
        let from = end + after;
        end = from
            + match e {
                Event::Gap { ms } | Event::Stall { ms } => ms,
                Event::Slow { .. } => 1000.0,
                Event::Rate { .. } | Event::ModeChange => 0.0,
            };
        spans.push((from, end, e));
    }
    end += QUIET_MS;
    let during = |t: f64| spans.iter().find(|s| (s.0..s.1).contains(&t)).map(|s| s.2);
    let stalled = |t: f64| matches!(during(t), Some(Event::Stall { .. }));

    let mut state = s.seed | 1;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f64 / u32::MAX as f64
    };
    let mut calls = Vec::new();
    let (mut t, mut arrival, mut skipped) = (5.0, 0.0, 0);
    while t < end {
        let rate =
            spans
                .iter()
                .rev()
                .find_map(|s| if let Event::Rate { fps } = s.2 { (s.0 <= t).then_some(fps) } else { None });
        let fps = match during(t) {
            Some(Event::Gap { .. }) => {
                t = spans.iter().find(|s| t < s.1).unwrap().1;
                continue;
            }
            Some(Event::Slow { fps }) => fps,
            _ => rate.unwrap_or(s.fps),
        };
        arrival = (t + random() * s.jitter * 1000.0 / fps).max(arrival + 0.5);
        if stalled(arrival) {
            skipped += 1;
        } else {
            calls.push((arrival, Call::Source { pts_ms: t, skipped: std::mem::take(&mut skipped) }));
        }
        t += 1000.0 / fps;
    }
    calls.extend(spans.iter().filter(|s| matches!(s.2, Event::ModeChange)).map(|s| (s.0, Call::ModeChange)));
    let (mut last, mut behind) = (0.0, false);
    for i in 0..((end + DRAIN_MS) * s.hz / 1000.0) as u64 {
        let now = i as f64 * 1000.0 / s.hz;
        if stalled(now) {
            behind = true;
            continue;
        }
        if std::mem::take(&mut behind) {
            calls.push((now, Call::Stall { ms: now - last }));
        }
        calls.push((now, Call::Tick));
        last = now;
    }
    // stable: on equal times the source goes first and the tick last
    calls.sort_by(|a, b| a.0.total_cmp(&b.0));
    (calls, end)
}

enum Work {
    Pair,
    /// The request, and the output it fills.
    Mid(u64, u32),
}

struct Host<'a> {
    s: &'a Session,
    pacer: Pacer,
    /// What the GPU has still to finish, and when it does.
    gpu: VecDeque<(f64, Work)>,
    /// By source frame: its timestamp, and whether frames before it were missed.
    frames: Vec<(f64, bool)>,
    /// By output: the media time it shows.
    outputs: Vec<f64>,
    /// The media time on screen.
    screen: f64,
}

/// Textures the host keeps its source frames in, by turns: the id it gives the Pacer.
const SLOTS: usize = 128;

impl Host<'_> {
    fn submit(&mut self, now: f64, ms: f64, work: Work) {
        let free = self.gpu.back().map_or(now, |w| w.0.max(now));
        self.gpu.push_back((free + ms, work));
    }

    fn finish(&mut self, now: f64) {
        while self.gpu.front().is_some_and(|w| w.0 <= now) {
            let (at, work) = self.gpu.pop_front().unwrap();
            match work {
                Work::Pair => {
                    self.pacer.cost_sample(at, Stage::Pair, self.s.pair_ms);
                }
                Work::Mid(request, output) => {
                    self.pacer.generated(at, request, Frame::Output(output));
                    self.pacer.cost_sample(at, Stage::Mid, self.s.mid_ms);
                }
            }
        }
    }

    /// The frame last written into the slot.
    fn in_slot(&self, id: u32) -> usize {
        let newest = self.frames.len() - 1;
        newest - (newest + SLOTS - id as usize) % SLOTS
    }

    /// Generates from the pair the Stream has: the last two frames pushed, in video mode the two before the last.
    fn generate(&mut self, now: f64, requests: Vec<Request>) -> Result<(), String> {
        for r in requests {
            let (a, b) = (self.in_slot(r.previous), self.in_slot(r.current));
            if b + 1 + self.s.lookahead as usize != self.frames.len() || a + 1 != b || !(0.0..1.0).contains(&r.t) {
                return Err(format!(
                    "at {now:.1} ms, {} frames in: asked for {} between {a} and {b}",
                    self.frames.len(),
                    r.t
                ));
            }
            if self.frames[b].1 {
                return Err(format!("at {now:.1} ms: asked for a frame across the ones missed before {b}"));
            }
            if r.retime {
                // everything moves: the source frame is enough
                self.pacer.skipped(r.id);
                continue;
            }
            let (from, to) = (self.frames[a].0, self.frames[b].0);
            let picture = from + r.t as f64 * (to - from);
            if picture <= self.screen {
                return Err(format!(
                    "at {now:.1} ms: asked for the picture of {picture:.2} ms, {:.2} is up",
                    self.screen
                ));
            }
            self.outputs.push(picture);
            self.submit(now, self.s.mid_ms, Work::Mid(r.id, self.outputs.len() as u32 - 1));
        }
        Ok(())
    }
}

/// Plays the session and checks it: requests are for the pair the Stream has and for pictures still to come, the picture
/// never goes back, it moves on while the source does, and it ends on the source's last frames.
fn play(s: &Session) -> Result<(), String> {
    let opts =
        PacerOptions { mode: s.mode, lookahead: s.lookahead, low_latency: s.low_latency, ..PacerOptions::default() };
    let pacer = Pacer::new(&opts).unwrap();
    let mut h =
        Host { s, pacer, gpu: VecDeque::new(), frames: Vec::new(), outputs: Vec::new(), screen: f64::NEG_INFINITY };
    let (calls, end) = calls(s);
    // undisturbed for two seconds the picture stands two source intervals at the most; before, twice the longest wait for
    // a frame, which the video mode's delay can add to itself
    let last_rate = |fps, e: &(f64, Event)| if let Event::Rate { fps } = e.1 { fps } else { fps };
    let margin = 2.0 * 1000.0 / s.events.iter().fold(s.fps, last_rate).min(s.fps) + 2.0 * 1000.0 / s.hz;
    let (mut wait, mut arrived) = (0.0f64, 0.0);
    let mut since = 0.0;
    for (now, call) in calls {
        h.finish(now);
        match call {
            Call::ModeChange => h.pacer.mode_change(now),
            Call::Stall { ms } => h.pacer.host_stall(now, ms),
            Call::Source { pts_ms, skipped } => {
                (wait, arrived) = (wait.max(now - arrived), now);
                let id = (h.frames.len() % SLOTS) as u32;
                let kind = IntervalKind::Motion;
                let rest = h.pacer.source_frame(now, SourceFrame { id, pts_ms, kind, motion: Some(8.0), skipped });
                h.generate(now, rest)?;
                h.frames.push((pts_ms, skipped > 0));
                // the first pair takes two frames, in video mode three
                if h.pacer.wants_pair() && h.frames.len() >= 2 + s.lookahead as usize {
                    h.submit(now, s.pair_ms, Work::Pair);
                }
            }
            Call::Tick => {
                let tick = h.pacer.display_tick(now);
                if let Some(p) = tick.present {
                    let picture = match p.frame {
                        Frame::Source(id) => h.frames[h.in_slot(id)].0,
                        Frame::Output(id) => h.outputs[id as usize],
                    };
                    if picture < h.screen {
                        return Err(format!("at {now:.1} ms the picture of {:.2} ms, then {picture:.2}", h.screen));
                    }
                    if picture > h.screen {
                        (h.screen, since) = (picture, now);
                    }
                }
                h.generate(now, tick.generate)?;
                let longest =
                    if now < end - QUIET_MS + 2000.0 { 2.0 * wait.max(now - arrived) + margin } else { margin };
                if h.screen.is_finite() && now < end && now - since > longest {
                    return Err(format!(
                        "at {now:.1} ms the picture stood {:.1} ms, {longest:.1} at most",
                        now - since
                    ));
                }
            }
        }
    }
    // in video mode the last pair is never planned, and the grid need not land on the last frame it covers
    let last = h.frames[h.frames.len() - 3 - s.lookahead as usize].0;
    if h.screen < last {
        return Err(format!("the screen ends on the picture of {:.2} ms, the source at {last:.2} or later", h.screen));
    }
    Ok(())
}

proptest! {
    #![proptest_config(Config { rng_seed: RngSeed::Fixed(1), failure_persistence: None, ..Config::with_cases(300) })]

    #[test]
    fn the_picture_goes_on_and_never_back(s in session()) {
        if let Err(what) = play(&s) {
            prop_assert!(false, "{}", what);
        }
    }
}
