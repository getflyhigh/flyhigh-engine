//! The Pacer: a pure scheduler between timestamped source frames and display ticks. The host feeds events with its
//! own monotonic clock in milliseconds. It never calls the GPU and never reads a clock, so a recorded trace replays
//! exactly ([`trace`]).
//!
//! Per display tick the host calls [`Pacer::display_tick`], presents `tick.present` (or nothing), generates
//! `tick.generate` through the Stream and reports each with [`Pacer::generated`]. Per source frame, once its kind is
//! known, the host calls [`Pacer::source_frame`], generates the requests it returns (they must go out before the pair
//! changes) and then pushes the frame into the Stream. Costs come in through [`Pacer::cost_sample`].
pub mod control;
pub mod costs;
pub mod display;
pub mod plan;
pub mod queue;
pub mod rate;
pub mod source;
pub mod trace;

use crate::options::Options;
use control::{AutoController, ControlOptions, DropCharge};
use costs::RollingCost;
use display::DisplayEstimator;
pub use display::{DisplayMeasure, DISPLAY_RATES};
use plan::{plan_source_cadence, Kind, Slot, ON_FRAME_STEPS};
pub use queue::Frame;
use queue::{Entry, PresentationQueue, Selection};
use rate::{
    auto_factor_within, fixed_factor_runs, fixed_factor_within, pair_gpu_cost, presentation_delay_ms,
    resolve_output_rate, AutoInputs, FixedCosts, RateInputs, RateStabilizer,
};
pub use rate::{ClampReason, OutputPlan, RateMode, RateState};
use serde::{Deserialize, Serialize};
pub use source::COMMON_VIDEO_RATES;
use source::{target_needs_interpolation, SourceEstimator, REST_INTERVAL_MS};
use std::collections::HashMap;
use trace::{Trace, TraceEvent};

pub use crate::stream::IntervalKind;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    Pair,
    Mid,
    Present,
}

/// A source frame as the host hands it over.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SourceFrame {
    /// The host's id for the frame (a slot index); comes back in [`Frame::Source`].
    pub id: u32,
    /// Media or capture time in milliseconds.
    pub pts_ms: f64,
    #[serde(default)]
    pub kind: IntervalKind,
    /// The pair's mean cell difference in 0..765 units (`Classification::motion`), for the motion-adaptive factor and
    /// to tell a slow source from one at rest.
    #[serde(default)]
    pub motion: Option<f64>,
    /// Frames the host knows it missed before this one (a coalesced callback): no interpolation across the gap.
    #[serde(default)]
    pub skipped: u32,
}

/// A frame to generate: phase `t` of the pair (`previous`, `current`), wanted on screen at `due_ms`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub id: u64,
    pub previous: u32,
    pub current: u32,
    pub t: f32,
    pub due_ms: f64,
    /// The interval's real slot re-timed (cadence): `t` is 0 and the result replaces the queued source frame. The
    /// Stream may answer that the source is enough; the host then calls [`Pacer::skipped`].
    pub retime: bool,
    /// A probe: generate it even over budget, so its cost sample reaches the controller.
    pub probe: bool,
}

/// What to show on this tick.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Present {
    pub frame: Frame,
    pub due_ms: f64,
    pub late_ms: f64,
    pub mid: bool,
    /// The generated frame was not there in time: this is its anchor instead.
    pub fallback: bool,
}

#[derive(Clone, Debug, PartialEq, Default, Serialize, Deserialize)]
pub struct Tick {
    pub present: Option<Present>,
    pub generate: Vec<Request>,
    /// The factor in force (for the host's UI).
    pub factor: u32,
    /// Frames skipped on this tick to show the newest due one.
    pub dropped: u32,
}

/// What `low_latency` does with a source whose frames come unevenly (`PacerOptions::uneven_source`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UnevenSource {
    /// The least delay; the pictures come as unevenly as the frames.
    #[default]
    Fast,
    /// An even grid, at the delay of the source's long intervals.
    Even,
}

/// What `low_latency` Auto does with a source near half the display's rate (`PacerOptions::half_rate`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HalfRate {
    /// x2 kept, through bursts too, with the in-betweens the display's ticks have room for, at x2's delay.
    #[default]
    Smooth,
    /// x1 kept, the least delay, until two seconds pass without a burst.
    Fast,
}

/// What a frame's `pts` is (`PacerOptions::timestamps`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Timestamps {
    /// The moment the picture shows: a video's media time, the capture time of anything held to its rate.
    #[default]
    Content,
    /// The moment the frame came; the Pacer works out the moment it shows.
    Arrival,
}

/// The Pacer's settings: what to present on a display tick and what to generate for the coming ones. Times in
/// milliseconds, rates in Hz. They may change live (`set_options`); the defaults are tuned on the recorded sessions in
/// `crates/flyhigh-engine/tests/traces/`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Options)]
#[serde(default, deny_unknown_fields)]
pub struct PacerOptions {
    /// How many frames to generate per source frame: a fixed factor (exactly Nx), Auto (as many as the display and
    /// the GPU allow, capped by motion), the display's rate, or a target rate. Auto uses whole factors where the
    /// display runs at a whole multiple of the source rate, else an even grid on the display's ticks (24 fps on 60 Hz
    /// is 60 even pictures, not 48 uneven ones).
    #[option(
        values = "Auto, Factor(n), DisplayHz, Target(fps)",
        c = "mode (0 auto, 1 factor, 2 display Hz, 3 target), factor, target_fps"
    )]
    pub mode: RateMode,
    /// The highest factor Auto may use. Above 8 for displays past 500 Hz.
    #[option(values = "1 to 32")]
    pub max_factor: u32,
    /// Auto capped at this many presentations per second: a strict ceiling, never raised to the 2x floor. With
    /// `limit_to_display` it comes down to a rate the display holds for whole ticks (100 on 180 Hz is 90) unless that
    /// costs over a third. Off = the display's rate.
    #[option(values = "off, or a rate", c = "fps_limit (0 = off)")]
    pub fps_limit: Option<f64>,
    /// Generate one source interval back (the Stream's video mode), so the real slot may still be re-timed.
    #[option(values = "on, off", c = "lookahead (0, 1)")]
    pub lookahead: bool,
    /// The measured refresh rate is a ceiling on the output rate: a factor that asks for more gives up in-betweens,
    /// not source frames. Off lets the GPU generate above it; each tick shows the newest frame due, and the others are
    /// superseded, not dropped.
    #[option(values = "on, off", c = "limit_to_display (0, 1)")]
    pub limit_to_display: bool,
    /// The exact modes use the whole rate of a host that cannot present on every tick, instead of leaving the headroom
    /// (a display's own rate is used whole either way).
    #[option(values = "on, off", c = "fill_display (0, 1)")]
    pub fill_display: bool,
    /// Fraction of the presentation rate Auto's factors, a capped Auto and a host with a present limit may use; the
    /// rest absorbs hitches. A display's own rate and its whole fractions are used exactly (every tick one frame).
    #[option(values = "above 0, up to 1")]
    pub display_headroom: f64,
    /// Fraction of the source interval the GPU may spend per interval; the factor is capped so the measured costs fit.
    /// Auto, a fixed factor and the exact modes all keep to it (Auto to 0.85 / 0.9 of it), so a host that shares the
    /// GPU with a game lowers it to leave the game the rest.
    #[option(values = "0 to 1")]
    pub compute_budget: f64,
    /// The least presentation delay: how far ahead of their arrival source frames are shown, so that their in-betweens
    /// have time to be generated.
    pub delay_floor_ms: f64,
    /// For games and anything driven by a mouse: the presentation delay is the least that still lets the in-betweens
    /// be generated ((1 - 1/N) of a source interval at factor N, plus the measured pair and frame cost and the arrival
    /// jitter beyond what a late in-between can wait) instead of the video window (`delay_floor_ms`). Auto and a fixed
    /// factor only; the exact modes keep their own delay unless `uneven_source` is `Even`. A source slower than 10 fps
    /// leaves the delay where it is.
    #[option(values = "on, off", c = "low_latency (0, 1)")]
    pub low_latency: bool,
    /// With `low_latency`: the share of a source interval its in-betweens and the next source frame take (1 = even).
    /// Less shows the source frame sooner, the in-betweens nearer to it in time and on screen, and a late frame holds
    /// back only itself instead of every frame waiting for the jitter. Frames stay a tick apart (half when polling).
    /// 0 = auto: the source frame 0.6 of a display tick sooner, what a game whose frame times wander takes before its
    /// picture stands 20 ms or more once a second more often. On ticks the tick's own floor keeps that at 1; polled
    /// it saves 1 to 3 ms at 30 to 90 fps. Not the default: it trades evenness for delay.
    #[option(values = "0 (auto), 0.25 to 1")]
    pub spread: f64,
    /// The most presentation delay the controller may grow to (the exact modes may grow to 2500, on the grid of
    /// `uneven_source` `Even` to this). In-betweens that would need more are given up.
    pub delay_max_ms: f64,
    /// How late a frame may still be shown, in output intervals; later ones are dropped for the newest due one.
    pub lateness_intervals: f64,
    /// Pending presentations the queue holds at the least. With `limit_to_display` it holds what the display shows
    /// over the delay, however fast the display; capacity over the delay caps the frames a second in flight, and a
    /// factor that asks for more steps down.
    pub queue_capacity: usize,
    /// Memory of the drop pressure integrator: how long a drop keeps weighing.
    pub pressure_tau_ms: f64,
    /// Pressure that costs Auto one step of factor.
    pub penalty_up: f64,
    /// Pressure that costs two steps at once.
    pub penalty_burst: f64,
    /// The least time between two penalties.
    pub penalty_min_gap_ms: f64,
    /// The most steps Auto may be penalised below its ceiling.
    pub penalty_max: u32,
    /// Clean time (pressure below 0.15) before Auto recovers one step.
    pub recovery_after_ms: f64,
    /// Drops within this window after a host stall are not charged to the GPU.
    pub stall_window_ms: f64,
    /// Stalls per 2 s above which they stop being exempt: that often, the GPU is the cause.
    pub stall_rate_limit: f64,
    /// How long drops stay exempt after a mode change (fullscreen, resize): the reflow stall is not a GPU limit.
    pub settle_ms: f64,
    /// Fewer in-betweens on fast scenes, where they are worth less and cost the same. On a display at a whole multiple
    /// of the source rate the limit rounds up to a factor that lands evenly on its ticks.
    #[option(values = "on, off", c = "motion_adaptive (0, 1)")]
    pub motion_adaptive: bool,
    /// The host's present spacing limit: presentations closer than this are held to it; 0 = none. For a compositor
    /// that stalls on closer presents (the Firefox adapter sets 7 for a canvas that is not `bgra8unorm`).
    pub min_present_interval_ms: f64,
    /// Media seconds per wall second (a player's speed).
    pub playback_rate: f64,
    /// The GPU cost per generated frame the delay assumes until the first measurement. It refuses no generation until
    /// most in-betweens come late. The default fits 848 x 480; scale it with the output resolution.
    pub mid_cost_seed_ms: f64,
    /// The pair cost assumed until the first measurement, as `mid_cost_seed_ms`.
    pub pair_cost_seed_ms: f64,
    /// The host measures GPU time with timestamp queries; the exact modes' cost probes run only then.
    #[option(values = "on, off", c = "gpu_timestamps (0, 1)")]
    pub gpu_timestamps: bool,
    /// The host can submit the pair stage in slices between display ticks (`Stream::set_pair_slices`, one
    /// `Stream::slice` a tick), so a present waits behind a slice instead of the whole pair. A pair measured over one
    /// and a half ticks is then cut into slices of about half a tick (`pair_slices`), spread over at most 0.8 of the
    /// source interval and never past the pair's first in-between; its in-betweens are asked for once its last slice
    /// is out (`pair_ready`, at the latest a tick later), and the delay covers the ticks it spans. Not with
    /// `lookahead`.
    #[option(values = "on, off", c = "slice_pair (0, 1)")]
    pub slice_pair: bool,
    /// With `low_latency`, a source whose frames come unevenly, further apart and closer than the display's ticks
    /// explain (a game without a frame limiter). `Fast` keeps the least delay: in-betweens at k / n of each pair, so
    /// a short pair's come close together and a long pair's far apart, and on a pair longer than the delay covers
    /// the screen stands still until its second frame is in. `Even` shows such a source on an even grid: Auto takes
    /// it where its own factors generate and leaves it after five seconds or so of even frames, and on the grid
    /// (Auto's or an exact mode's) the delay covers the wait for the second frame of all but the longest pairs plus
    /// the work, instead of `Fast`'s average interval and the exact modes' video window. The motion then moves at
    /// the source's own pace and the screen seldom stands, for half a source interval to a whole one more delay than
    /// `Fast`. An even source, and one whose frames merely land on the display's ticks, is shown the same either way.
    #[option(values = "Fast, Even", c = "uneven_source (0 fast, 1 even)")]
    pub uneven_source: UnevenSource,
    /// With `low_latency`, Auto for a source whose rate crosses half the display's, the line where x2 fits the display:
    /// a game that wanders around it, a slow source with bursts of quick frames (a captured desktop). `Smooth` keeps
    /// x2 while the display has 1.5 ticks a frame (by the steady interval, a second past it before x2 goes) and asks
    /// only for the in-betweens its ticks have room for, at x2's delay (a picture 14 ms old on average for a game
    /// wandering around 120 fps on 240 Hz). `Fast` goes to x1 with the first quick frames and keeps it until the source
    /// has been under the line for two seconds, near it 2.5 ticks a frame: the least delay without leaving Auto (8 ms
    /// for that game). A source steady over half the rate is at x1 either way.
    #[option(values = "Smooth, Fast", c = "half_rate (0 smooth, 1 fast)")]
    pub half_rate: HalfRate,
    /// What `pts` is. `Content`: the moment the picture shows, a video's media time and the capture time of anything
    /// held to its rate. `Arrival`: the moment the frame came, for a host that cannot tell whether a game holds a frame
    /// limiter: while the frame times wander the Pacer takes the moment the frame before came as a frame's (such a game
    /// starts each frame as the one before is shown), while they are even the timestamp itself, and moves between the
    /// two over ten frames. Not for content that changes on input (a desktop), whose uneven frames show their own
    /// moment.
    #[option(values = "Content, Arrival", c = "timestamps (0 content, 1 arrival)")]
    pub timestamps: Timestamps,
}

impl Default for PacerOptions {
    fn default() -> Self {
        PacerOptions {
            mode: RateMode::Auto,
            max_factor: 8,
            fps_limit: None,
            lookahead: false,
            limit_to_display: true,
            fill_display: false,
            display_headroom: 0.97,
            compute_budget: DEFAULT_COMPUTE_BUDGET,
            delay_floor_ms: 60.0,
            low_latency: false,
            spread: 1.0,
            delay_max_ms: 180.0,
            lateness_intervals: 3.0,
            queue_capacity: 24,
            pressure_tau_ms: 300.0,
            penalty_up: 1.2,
            penalty_burst: 3.0,
            penalty_min_gap_ms: 500.0,
            penalty_max: 3,
            recovery_after_ms: 6000.0,
            stall_window_ms: 20.0,
            stall_rate_limit: 4.0,
            settle_ms: 1200.0,
            motion_adaptive: true,
            min_present_interval_ms: 0.0,
            playback_rate: 1.0,
            mid_cost_seed_ms: 10.0,
            pair_cost_seed_ms: 4.0,
            gpu_timestamps: true,
            slice_pair: false,
            uneven_source: UnevenSource::Fast,
            half_rate: HalfRate::Smooth,
            timestamps: Timestamps::Content,
        }
    }
}

pub use crate::options::OptionsError;

impl PacerOptions {
    /// The presentation delay a reset starts from: the video floor, or with `low_latency` at most 30 ms.
    pub fn start_delay_ms(&self) -> f64 {
        if self.low_latency {
            self.delay_floor_ms.min(30.0)
        } else {
            self.delay_floor_ms
        }
    }

    pub fn validate(&self) -> Result<(), OptionsError> {
        let err = |field, reason: String| Err(OptionsError { field, reason });
        match self.mode {
            RateMode::Factor(f) if !(1..=rate::MAX_FACTOR).contains(&f) => {
                return err("mode", format!("factor {f} is not 1..={}", rate::MAX_FACTOR))
            }
            RateMode::Target(fps) if rate::target_fps(fps).is_none() => {
                return err("mode", format!("target {fps} is not a positive rate"))
            }
            _ => {}
        }
        if !(1..=rate::MAX_FACTOR).contains(&self.max_factor) {
            return err("max_factor", format!("{} is not 1..={}", self.max_factor, rate::MAX_FACTOR));
        }
        if let Some(l) = self.fps_limit {
            if rate::target_fps(l).is_none() {
                return err("fps_limit", format!("{l} is not a positive rate"));
            }
        }
        if !(self.display_headroom > 0.0 && self.display_headroom <= 1.0) {
            return err("display_headroom", format!("{} is not in (0, 1]", self.display_headroom));
        }
        if !(self.compute_budget > 0.0 && self.compute_budget <= 1.0) {
            return err("compute_budget", format!("{} is not in (0, 1]", self.compute_budget));
        }
        if !(self.spread == 0.0 || (0.25..=1.0).contains(&self.spread)) {
            return err("spread", format!("{} is not 0 (auto) or in [0.25, 1]", self.spread));
        }
        let positive = |v: f64| v.is_finite() && v > 0.0;
        let non_negative = |v: f64| v.is_finite() && v >= 0.0;
        if !non_negative(self.delay_floor_ms) || !non_negative(self.delay_max_ms - self.delay_floor_ms) {
            return err("delay_max_ms", "must be at least delay_floor_ms, both non-negative".into());
        }
        if !non_negative(self.lateness_intervals) {
            return err("lateness_intervals", "must be non-negative".into());
        }
        if self.queue_capacity < 2 {
            return err("queue_capacity", "must hold at least 2 presentations".into());
        }
        for (field, v) in [
            ("pressure_tau_ms", self.pressure_tau_ms),
            ("penalty_up", self.penalty_up),
            ("penalty_burst", self.penalty_burst),
            ("recovery_after_ms", self.recovery_after_ms),
            ("playback_rate", self.playback_rate),
            ("mid_cost_seed_ms", self.mid_cost_seed_ms),
        ] {
            if !positive(v) {
                return err(field, format!("{v} must be positive"));
            }
        }
        for (field, v) in [
            ("penalty_min_gap_ms", self.penalty_min_gap_ms),
            ("stall_window_ms", self.stall_window_ms),
            ("stall_rate_limit", self.stall_rate_limit),
            ("settle_ms", self.settle_ms),
            ("min_present_interval_ms", self.min_present_interval_ms),
            ("pair_cost_seed_ms", self.pair_cost_seed_ms),
        ] {
            if !non_negative(v) {
                return err(field, format!("{v} must be non-negative"));
            }
        }
        Ok(())
    }

    fn control(&self) -> ControlOptions {
        ControlOptions {
            pressure_tau_ms: self.pressure_tau_ms,
            penalty_up: self.penalty_up,
            penalty_burst: self.penalty_burst,
            penalty_min_gap_ms: self.penalty_min_gap_ms,
            penalty_max: self.penalty_max,
            recovery_after_ms: self.recovery_after_ms,
            recovery_below: 0.15,
            stall_window_ms: self.stall_window_ms,
            stall_rate_limit: self.stall_rate_limit,
            strain_threshold: 1.7,
            strain_release_ms: 500.0,
            probe_initial_ms: PROBE_FIRST_MS,
            probe_max_ms: PROBE_MAX_MS,
        }
    }

    fn exact_cadence(&self) -> bool {
        self.mode.exact() || (self.mode == RateMode::Auto && self.fps_limit.is_some())
    }
}

/// Exact modes let the delay grow to a whole lookahead interval.
const EXACT_DELAY_MAX_MS: f64 = 2500.0;
/// A factor change is a visible hitch: unforced, it waits until asked this long and `AUTO_HOLD_MS` after the last.
const AUTO_ASK_MS: f64 = 250.0;
/// Source frames in a row that must agree before Auto switches between factors and the exact grid.
const AUTO_GRID_VOTES: u32 = 4;
/// Pairs a probe of the exact modes or of a fixed factor generates: the fast samples in a row that end a cost spike.
const PROBE_PAIRS: u32 = RollingCost::SPIKE_OVER_AFTER as u32;
/// The wait before the first probe of an estimate that refuses generation; it doubles up to `PROBE_MAX_MS`.
const PROBE_FIRST_MS: f64 = 2500.0;
const PROBE_MAX_MS: f64 = 20_000.0;
/// While a stage's cost is not measured its seed refuses nothing: whether the in-betweens come in time says how the GPU
/// does. A share of late ones over this makes the seeds count, for `PROBE_FIRST_MS` and twice as long each time after.
const LATE_SHARE: f64 = 0.5;
/// How much each in-between weighs in that share: some eleven late ones in a row, a few of which any start has.
const LATE_WEIGHT: f64 = 1.0 / 16.0;
/// `UnevenSource::Even`: the grid is left after this many even frames in a row (ten to twenty seconds of a game): each
/// switch restarts the output and moves the delay, a game's pace turns even and uneven with the scene, and an even
/// source on the grid costs a few milliseconds of delay.
const UNEVEN_GRID_LEAVE_VOTES: u32 = 960;
/// A rate that turns back within this is a burst; one that takes longer is a rate the grid follows.
const BURST_TURN_MS: f64 = 3000.0;
/// A source counts as one of bursts until this long after the last of them.
const BURST_MS: f64 = 10_000.0;
/// A source stands still when its next frame takes this many of its intervals, and `PAUSE_MS`: a game's hitch is shorter.
const PAUSE_INTERVALS: f64 = 4.0;
const PAUSE_MS: f64 = 500.0;
/// `UnevenSource::Even`: the share of pairs whose second frame the delay waits for. The rest is the odd long frame:
/// a delay that covered it too would be paid on every frame.
const PAIR_WAIT_SHARE: f64 = 0.95;
/// The delay rises fast while it is this far short of what the in-betweens wait for (`UnevenSource::Even`'s pairs, a
/// slow source's first in-between), since until then they come too late for their ticks; slower, the screen would stand
/// still for a second or more on the way.
const UNEVEN_DELAY_RISE_MS: f64 = 1.0;
const UNEVEN_DELAY_SHORT_MS: f64 = 6.0;
/// The grid needs no 2x: 60 fps on 75 Hz is 75 even pictures at their own media time.
const AUTO_GRID_MIN_RATIO: f64 = 1.15;
const LIMIT_GRID_MIN_SHARE: f64 = 0.66;
const AUTO_HOLD_MS: f64 = 1000.0;
/// Auto at x2 stays there while the display has this many ticks a source frame (by the steady wall interval, not the
/// fastest one, which a burst of two frames sets), and an in-between without a tick of its own is not asked for: below
/// it the plain frames show the motion better than a share of them with in-betweens.
const HALF_RATE_TICKS: f64 = 1.5;
/// `HalfRate::Fast` holds x1 up to this many ticks a frame. Over it the source is well under half the display's rate
/// and Auto's own rule stands.
const HALF_RATE_TICKS_ABOVE: f64 = 3.0;
/// `HalfRate::Fast`: how long Auto must ask for x2 without a break, so a source that comes in bursts keeps x1.
const HALF_RATE_FAST_ASK_MS: f64 = 2000.0;
/// How long the source must stay past `HALF_RATE_TICKS` (`HALF_RATE_FAST_TICKS`) before Auto leaves x2 (x1) for it: a
/// wandering game crosses it every few frames.
const HALF_RATE_LEAVE_MS: f64 = 1000.0;
/// `HalfRate::Fast` keeps x1 until the display has this many ticks a frame: as far under half its rate as `Smooth`
/// keeps x2 over it.
const HALF_RATE_FAST_TICKS: f64 = 2.5;
/// A fixed factor stepped down under the GPU budget rises again only once the higher one fits this share of the
/// interval: at the budget's edge the measured costs wobble across it every interval.
const FIXED_RISE_SHARE: f64 = 0.8;
/// `PacerOptions::compute_budget` by default.
pub const DEFAULT_COMPUTE_BUDGET: f64 = 0.9;
/// Long enough to describe the scene, not one camera move, so a run of moves keeps one factor.
const MOTION_CEILING_MS: f64 = 3000.0;
/// Longer than any jitter backlog.
const BACKLOG_QUIET_MS: f64 = 500.0;
/// With `low_latency`, and at a factor the display has no free tick for, the delay outweighs one visible skip.
const BACKLOG_FORCE_MS: f64 = 2000.0;
/// With `low_latency` a source slower than 10 fps (`REST_INTERVAL_MS`) is at rest unless this many frames in a row came
/// that slowly and moved (a mean cell difference of `REST_MOTION` or more): a slow game is waited for, while the first
/// frames of a motion after a rest still find the delay they had. Without motion values any source that slow is.
const SLOW_MOVING_FRAMES: u32 = 4;
const REST_MOTION: f64 = 1.0;
/// `spread` 0 shows the source frame this share of a display tick sooner. Measured over 30 to 120 fps on 60 to 240 Hz,
/// on ticks and polled, for a game whose frame times wander: about the most delay saved before the picture stands
/// 20 ms or more once a second more often than at 1; an even source could go further, but the Pacer cannot tell a
/// game's wander from its jitter soon enough.
const SPREAD_AUTO_TICKS: f64 = 0.6;
/// A source frame `spread` would show less than about a tick sooner lands on the same tick: on a full display that
/// little room is the arrival jitter, not room.
const ROOM_SPACINGS: f64 = 0.9;
/// `slice_pair`: a pair up to this many display ticks goes whole; it delays one present by part of a tick.
const SLICE_ABOVE_TICKS: f64 = 1.5;
/// `slice_pair`: a slice's share of a tick, the rest for the tick's present and in-between.
const SLICE_TICK_SHARE: f64 = 0.5;
/// `slice_pair`: the share of a source interval a sliced pair may span, the rest for its in-betweens.
const SLICE_SPAN_SHARE: f64 = 0.8;

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Counters {
    pub ticks: u64,
    pub sources: u64,
    pub presents: u64,
    pub presented_mids: u64,
    pub presented_sources: u64,
    pub requests: u64,
    /// Frames skipped to show a newer due one, with the display as the ceiling.
    pub drops: u64,
    pub drops_stall_exempt: u64,
    pub drops_settle_exempt: u64,
    /// Drops the source caused: frames closer together than the ticks, or in-betweens of a pair that came too late.
    #[serde(default)]
    pub drops_source_exempt: u64,
    /// Frames due before the last presented one (a resynced grid), or of a picture from before the one on screen.
    pub stale: u64,
    /// Frames the compositor could not show while generating above the refresh rate.
    pub superseded: u64,
    /// Entries pushed out of a full queue.
    pub evicted: u64,
    /// Queued frames given up unshown: at a reset, at a new mode, or behind a newer frame after a source rate change.
    #[serde(default)]
    pub discarded: u64,
    /// Generated frames that were not there in time (the anchor was shown, or the screen kept a later picture).
    pub late_fallbacks: u64,
    /// Ticks a due generated frame still on its way was waited for instead of showing its anchor.
    #[serde(default)]
    pub late_waits: u64,
    /// Presents held back by the host's present spacing limit.
    pub held_by_host_limit: u64,
    pub backlog_skips: u64,
    pub cuts: u64,
    pub holds: u64,
    pub stalls: u64,
    pub host_stalls: u64,
    pub probes: u64,
    pub rate_transitions: u64,
    pub rate_plan_resets: u64,
    pub history_breaks: u64,
    pub pairs_skipped_gpu: u64,
    pub resets: u64,
}

/// Everything the Pacer decided and measured.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PacerReport {
    pub display: DisplayMeasure,
    pub display_floor_ms: f64,
    pub display_ready: bool,
    pub source_interval_ms: f64,
    pub source_hz: Option<f64>,
    pub unique_interval_ms: f64,
    pub source_ready: bool,
    pub mode: RateMode,
    pub plan: Option<OutputPlan>,
    pub factor: u32,
    pub penalty: u32,
    pub strain_penalty: u32,
    pub pressure: f64,
    pub strain_pressure: f64,
    pub stall_load: f64,
    pub settle_active: bool,
    pub delay_ms: f64,
    pub late_avg_ms: f64,
    pub late_tail_ms: f64,
    pub motion_avg: f64,
    pub pair_cost_ms: f64,
    pub mid_cost_ms: f64,
    pub present_cost_ms: f64,
    /// Slices the pair stage of the last source frame goes out in (`slice_pair`), 1 = whole.
    #[serde(default)]
    pub pair_slices: u32,
    pub queued: usize,
    /// Source frames a host must keep to serve the presentation delay.
    pub history_frames: u32,
    pub counters: Counters,
}

impl PacerReport {
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }
}

#[derive(Clone, Copy, Debug)]
struct Prev {
    id: u32,
    /// Its count among the source frames: hosts use their ids again.
    picture: f64,
    /// These describe the interval ending at this frame.
    interpolate: bool,
    held: bool,
    /// Its length on the schedule clock.
    span_ms: f64,
}

/// `span_ms` is on the schedule clock.
struct SourceInterval {
    prev: Prev,
    cur: Prev,
    sched_t: f64,
    span_ms: f64,
    start_at: f64,
    wall_pair: f64,
    /// When the previous source frame is due, as it was queued.
    prev_due: f64,
    /// And the one before it.
    prev2_due: f64,
    /// The schedule clock's step on this frame where it did not take the timestamp's (`stamp_jumped`).
    clock_step: Option<f64>,
}

/// A held interval next to a moving one gets in-betweens too: re-timing spreads the change over the held frames.
fn interpolates_back(p2: Prev, prev: Prev, cur: Prev) -> bool {
    prev.interpolate || (prev.held && (cur.interpolate || p2.interpolate))
}

#[derive(Debug, Clone)]
struct Job {
    requests: Vec<Request>,
    /// The pair's first frame (`Prev::picture`).
    first: f64,
    next: usize,
    /// One of the probe's pairs (`probe_pairs`), until a frame of it is asked for.
    probe: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Trigger {
    Tick,
    Poll,
}

#[derive(Debug, Clone, Copy)]
enum Pending {
    Mid,
    /// Of the source frame `Prev::picture`.
    Retime {
        source: f64,
    },
}

#[derive(Debug, Clone)]
pub struct Pacer {
    opts: PacerOptions,
    control_opts: ControlOptions,
    display: DisplayEstimator,
    source: SourceEstimator,
    pair_cost: RollingCost,
    mid_cost: RollingCost,
    present_cost: RollingCost,
    control: AutoController,
    queue: PresentationQueue,
    rate: RateStabilizer,
    last_plan: Option<OutputPlan>,
    gpu_probe_started: Option<f64>,
    gpu_probe_last: f64,
    /// The wait before the next probe of the exact modes, 0 while the plan fits: doubled by each probe that leaves the
    /// plan refused, so a GPU that is too slow is not asked over and over.
    gpu_probe_gap_ms: f64,
    /// Pairs the probe under way still generates whatever the estimates say.
    probe_pairs: u32,
    /// The share of late in-betweens while a cost is not measured; until when they make the seeds count, and for how
    /// long the last time.
    late_share: f64,
    seeds_until: f64,
    seeds_for_ms: f64,
    recording: Option<Trace>,
    grid_next_at: f64,
    grid_phase_ms: f64,
    /// The display's rate the penalty was taken at.
    penalty_hz: f64,
    /// Video mode on the grid: the frame the last interval's final tick landed on, and when; the next plan re-times it.
    grid_end_anchor: Option<(u32, f64)>,
    bridge: bool,
    /// The mode changed since the last source frame.
    new_mode: bool,
    delay_ms: f64,
    late_avg: f64,
    late_tail_ms: f64,
    late_tail_t: f64,
    motion_avg: f64,
    motion_ceiling: f64,
    motion_ceiling_at: f64,
    factor: u32,
    /// Since when Auto has asked for a higher (true) or a lower factor than the one in use.
    auto_candidate: Option<(bool, f64)>,
    auto_changed_at: f64,
    /// The factor asks for more pictures than the display has ticks: in-betweens go on the ticks its source frames
    /// leave free.
    on_free_ticks: bool,
    /// Which of the last 32 in-betweens due on free ticks were not there, the newest in the lowest bit.
    late_mids: u32,
    /// Whether the last accepted rate change was to a faster source, and when.
    rate_turn: Option<(bool, f64)>,
    /// When the source last stood still.
    paused_at: Option<f64>,
    /// When the host's loop last came back from standing still, and for how long it had.
    host_stood: (f64, f64),
    /// Until when the source counts as one of bursts (`note_rate`).
    bursting_until: f64,
    /// Since when the source has been past the bound of `half_rate`.
    half_rate_past: Option<f64>,
    last_source_due: Option<f64>,
    prev_source_due: Option<f64>,
    /// The fixed factor in use under the GPU budget.
    fixed_n: Option<u32>,
    auto_exact: bool,
    auto_exact_votes: u32,
    /// The latest time any event carried: what the report's `settle_active` is judged at before the first tick.
    seen: f64,
    last_tick: Option<f64>,
    last_present_wall: f64,
    /// This tick waits for a generated frame (`worth_waiting`); the present after a wait is off the tick lock.
    waiting: bool,
    last_present_waited: bool,
    polled_at: f64,
    source_at: f64,
    /// Its last `pair_ready`.
    pair_ready_at: f64,
    backlog_since: Option<f64>,
    /// Frames in a row that came over `REST_INTERVAL_MS` apart and moved.
    slow_moving: u32,
    last_pts: Option<f64>,
    /// `Timestamps::Arrival`: the timestamp given last, and how much of a frame's own interval its content time lies
    /// before it (0 its own, 1 the frame before's).
    last_given_pts: Option<f64>,
    arrival_share: f64,
    prev: Option<Prev>,
    prev2: Option<Prev>,
    job: Option<Job>,
    /// `slice_pair`: the slices of the pair the last source frame closed, and the ticks its in-betweens wait for
    /// `pair_ready`.
    slices: u32,
    held_ticks: Option<u32>,
    next_request: u64,
    pending: HashMap<u64, Pending>,
    /// Output frames in the queue that stand for a source frame (its re-timed slot), not in-betweens.
    stand_ins: std::collections::HashSet<Frame>,
    counters: Counters,
}

impl Pacer {
    pub fn new(opts: &PacerOptions) -> Result<Pacer, OptionsError> {
        opts.validate()?;
        let control_opts = opts.control();
        let mut source = SourceEstimator::new();
        source.set_playback_rate(opts.playback_rate);
        Ok(Pacer {
            opts: opts.clone(),
            control_opts,
            display: DisplayEstimator::new(opts.min_present_interval_ms),
            source,
            pair_cost: RollingCost::default(),
            mid_cost: RollingCost::default(),
            present_cost: RollingCost::default(),
            control: AutoController::new(0.0, &control_opts),
            queue: PresentationQueue::new(opts.queue_capacity),
            rate: RateStabilizer::default(),
            last_plan: None,
            gpu_probe_started: None,
            gpu_probe_last: f64::NEG_INFINITY,
            gpu_probe_gap_ms: 0.0,
            probe_pairs: 0,
            late_share: 0.0,
            seeds_until: f64::NEG_INFINITY,
            seeds_for_ms: 0.0,
            recording: None,
            grid_next_at: 0.0,
            penalty_hz: 0.0,
            grid_phase_ms: 0.0,
            grid_end_anchor: None,
            bridge: false,
            new_mode: false,
            delay_ms: opts.start_delay_ms(),
            late_avg: 0.0,
            late_tail_ms: 0.0,
            late_tail_t: 0.0,
            motion_avg: 0.0,
            motion_ceiling: 0.0,
            motion_ceiling_at: f64::NEG_INFINITY,
            factor: 2,
            auto_candidate: None,
            auto_changed_at: f64::NEG_INFINITY,
            on_free_ticks: false,
            late_mids: 0,
            rate_turn: None,
            paused_at: None,
            host_stood: (f64::NEG_INFINITY, 0.0),
            bursting_until: f64::NEG_INFINITY,
            half_rate_past: None,
            last_source_due: None,
            prev_source_due: None,
            fixed_n: None,
            auto_exact: false,
            auto_exact_votes: 0,
            seen: f64::NEG_INFINITY,
            last_tick: None,
            last_present_wall: f64::NEG_INFINITY,
            waiting: false,
            last_present_waited: false,
            polled_at: f64::NEG_INFINITY,
            source_at: f64::NEG_INFINITY,
            pair_ready_at: f64::NEG_INFINITY,
            backlog_since: None,
            slow_moving: 0,
            last_pts: None,
            last_given_pts: None,
            arrival_share: 0.0,
            prev: None,
            prev2: None,
            job: None,
            slices: 1,
            held_ticks: None,
            next_request: 1,
            pending: HashMap::new(),
            stand_ins: std::collections::HashSet::new(),
            counters: Counters::default(),
        })
    }

    pub fn options(&self) -> &PacerOptions {
        &self.opts
    }

    /// A host's time that is not a number, read as the latest time seen: one such call does not cost the clock.
    fn time(&self, now: f64) -> f64 {
        match (now.is_finite(), self.seen.is_finite()) {
            (true, _) => now,
            (false, true) => self.seen,
            (false, false) => 0.0,
        }
    }

    /// Changes options live. A new mode restarts the controller and the output grid; it starts at the delay
    /// it would settle at, and the frames queued before its first pair are still shown.
    pub fn set_options(&mut self, now: f64, opts: &PacerOptions) -> Result<(), OptionsError> {
        let now = self.time(now);
        opts.validate()?;
        self.log(TraceEvent::Options { t: now, options: Box::new(opts.clone()) });
        let mode_changed = opts.mode != self.opts.mode || opts.fps_limit != self.opts.fps_limit;
        self.opts = opts.clone();
        self.control_opts = opts.control();
        self.display.set_host_min_present(opts.min_present_interval_ms);
        self.source.set_playback_rate(opts.playback_rate);
        self.queue.set_capacity(opts.queue_capacity);
        if mode_changed {
            self.control.reset(now, &self.control_opts);
            self.trust_unmeasured();
            self.reset_output_cadence(false);
            self.new_mode = true;
            self.fixed_n = None;
            self.probe_pairs = 0;
            self.on_free_ticks = false;
            self.half_rate_past = None;
            if opts.mode != RateMode::Auto || opts.fps_limit.is_some() {
                self.auto_exact = false;
                self.auto_exact_votes = 0;
            }
            if let RateMode::Factor(f) = opts.mode {
                self.factor = f;
            }
            self.delay_ms = self.settled_delay_ms();
        }
        Ok(())
    }

    /// A seek, a decoder gap, a new source: forget the history, keep the estimators' knowledge of the display.
    pub fn reset(&mut self, now: f64) {
        let now = self.time(now);
        self.log(TraceEvent::Reset { t: now });
        self.counters.resets += 1;
        self.new_mode = false;
        self.source.reset();
        self.control.reset(now, &self.control_opts);
        self.reset_output_cadence(true);
        self.queue.reset();
        self.delay_ms = self.opts.start_delay_ms();
        self.late_avg = 0.0;
        self.late_tail_ms = 0.0;
        self.motion_avg = 0.0;
        self.motion_ceiling = 0.0;
        self.motion_ceiling_at = f64::NEG_INFINITY;
        self.auto_candidate = None;
        self.auto_changed_at = f64::NEG_INFINITY;
        self.on_free_ticks = false;
        self.rate_turn = None;
        self.paused_at = None;
        self.bursting_until = f64::NEG_INFINITY;
        self.half_rate_past = None;
        self.last_source_due = None;
        self.prev_source_due = None;
        self.fixed_n = None;
        self.probe_pairs = 0;
        self.last_pts = None;
        self.last_given_pts = None;
        self.arrival_share = 0.0;
        self.prev = None;
        self.prev2 = None;
        self.last_present_wall = f64::NEG_INFINITY;
        self.waiting = false;
        self.last_present_waited = false;
        self.backlog_since = None;
        self.slow_moving = 0;
    }

    /// A fullscreen change or a resize. Drops are exempt for `settle_ms` (the reflow stall is not a GPU limit); the
    /// controller and every cost estimate restart, the present cost too, since a host's work per present depends on
    /// the mode.
    pub fn mode_change(&mut self, now: f64) {
        let now = self.time(now);
        self.log(TraceEvent::ModeChange { t: now });
        self.seen = self.seen.max(now);
        self.control.settle(now, self.opts.settle_ms);
        self.control.reset(now, &self.control_opts);
        self.mid_cost.reset();
        self.pair_cost.reset();
        self.present_cost.reset();
        self.trust_unmeasured();
    }

    /// The host's loop stood still for `ms` (the Pacer also infers stalls from tick gaps).
    pub fn host_stall(&mut self, now: f64, ms: f64) {
        let now = self.time(now);
        self.log(TraceEvent::Stall { t: now, ms });
        self.host_stood = (now, ms);
        self.counters.host_stalls += 1;
        self.control.stall(now);
    }

    /// A measured GPU cost (timestamp queries) of one stage. Returns whether it was taken: samples inside the settle
    /// window after a mode change are not (the reflow inflates them), and a host measuring once should measure again.
    pub fn cost_sample(&mut self, now: f64, stage: Stage, ms: f64) -> bool {
        let now = self.time(now);
        self.log(TraceEvent::Cost { t: now, stage, ms });
        if !self.control.settled(now) {
            return false;
        }
        match stage {
            Stage::Pair => self.pair_cost.push(ms),
            Stage::Mid => {
                self.mid_cost.push(ms);
                self.gpu_probe_started = None;
            }
            Stage::Present => self.present_cost.push(ms),
        }
        true
    }

    /// The host generated (submitted) the frame of a request.
    pub fn generated(&mut self, _now: f64, request: u64, frame: Frame) {
        self.stand_ins.remove(&frame);
        match self.pending.remove(&request) {
            Some(Pending::Mid) => {
                self.queue.fill(request, frame);
            }
            Some(Pending::Retime { source }) => {
                let replaced = self.queue.replace_source(source, frame);
                if replaced {
                    self.stand_ins.insert(frame);
                }
            }
            None => {}
        }
    }

    /// After `source_frame` and the push of that frame's pair: the requests from the new pair that are due soon, at
    /// once instead of with the next display tick, so their generation starts with the pair. Generate them like a
    /// tick's. A host that does not call it gets them with the next tick.
    pub fn pair_ready(&mut self, now: f64) -> Vec<Request> {
        let now = self.time(now);
        self.log(TraceEvent::PairReady { t: now });
        self.seen = self.seen.max(now);
        self.pair_ready_at = now;
        self.held_ticks = None;
        self.drive_job(now)
    }

    /// After `source_frame`: the slices to cut the new pair's stage into (`Stream::set_pair_slices`), 1 = whole. Above
    /// 1 the host submits one slice per display tick after its present and calls `pair_ready` once the last is out;
    /// the pair's in-betweens wait for it (at the latest a tick past the last slice). Always 1 without `slice_pair`.
    pub fn pair_slices(&self) -> u32 {
        self.slices
    }

    /// After `source_frame`: whether anything will be generated from the pair that frame closed. False on a cut, a
    /// held frame, a factor of 1 and a pair the GPU has no time for: the host then hands the frame to the Stream
    /// with `push_idle`, which leaves the pair stage out. With `lookahead` (video mode) every pair is read: true.
    /// A host that samples the pair cost from its own pushes keeps timing a real push now and then: without a fresh
    /// sample an estimate that says the GPU has no time for a pair never comes down.
    pub fn wants_pair(&self) -> bool {
        self.opts.lookahead || self.job.is_some()
    }

    /// The Stream answered that the source frame is enough for a request (a re-time that was not needed).
    pub fn skipped(&mut self, request: u64) {
        if let Some(Pending::Mid) = self.pending.remove(&request) {
            self.queue.resolve_fallback(request);
        }
    }

    pub fn report(&self) -> PacerReport {
        let wall_pair = self.source.wall_pair_ms();
        PacerReport {
            display: self.display.measure(),
            display_floor_ms: self.display.floor_ms(),
            display_ready: self.display.ready(),
            source_interval_ms: self.source.decoded_ms(),
            source_hz: self.source.source_hz(),
            unique_interval_ms: self.source.unique_ms(),
            source_ready: self.source.ready(),
            mode: self.opts.mode,
            plan: self.last_plan.clone(),
            factor: self.factor(),
            penalty: self.control.durable_penalty(),
            strain_penalty: self.control.strain_penalty(),
            pressure: self.control.pressure(),
            strain_pressure: self.control.strain_pressure(),
            stall_load: self.control.stall_load(),
            settle_active: !self.control.settled(self.seen),
            delay_ms: self.delay_ms(),
            late_avg_ms: self.late_avg,
            late_tail_ms: self.late_tail_ms,
            motion_avg: self.motion_avg,
            pair_cost_ms: self.pair_cost.value(),
            mid_cost_ms: self.mid_cost.value(),
            present_cost_ms: self.present_cost.value(),
            pair_slices: self.slices,
            queued: self.queue.len(),
            history_frames: (self.delay_ms / wall_pair.max(1.0)).ceil() as u32 + 3,
            counters: self.counters.clone(),
        }
    }

    /// Records every call from now on into a `trace v1` named after `host`, with the options in force: the session a
    /// bug report needs, replayable bit for bit (`trace::replay`, `flyhigh-dev replay`).
    pub fn record(&mut self, host: &str) {
        let mut t = Trace::new(host);
        t.options = Some(self.opts.clone());
        self.recording = Some(t);
    }

    /// The recording so far (None when `record` was not called).
    pub fn trace(&self) -> Option<&Trace> {
        self.recording.as_ref()
    }

    /// Ends the recording and hands it over.
    pub fn stop_recording(&mut self) -> Option<Trace> {
        self.recording.take()
    }

    fn log(&mut self, e: TraceEvent) {
        if let Some(t) = &mut self.recording {
            t.events.push(e);
        }
    }

    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    /// The factor in force. An exact grid that generates reads 2 at the least: an interval that holds one of its slots
    /// is no pause.
    pub fn factor(&self) -> u32 {
        let generating = self.exact() && self.last_plan.as_ref().is_some_and(|p| p.interpolation_allowed);
        if generating {
            self.factor.max(2)
        } else {
            self.factor
        }
    }

    pub fn penalty(&self) -> u32 {
        self.control.penalty()
    }

    /// How long after its arrival a source frame is due. On the timestamp clock (`UnevenSource::Even` on the grid)
    /// the average: the clock runs through the frame that came soonest, and the others come later against it.
    pub fn delay_ms(&self) -> f64 {
        if self.stamped() {
            (self.delay_ms - self.source.stamped_late_ms()).max(0.0)
        } else {
            self.delay_ms
        }
    }

    fn mid_cost(&self) -> f64 {
        self.mid_cost.or(self.opts.mid_cost_seed_ms)
    }

    fn pair_cost(&self) -> f64 {
        self.pair_cost.or(self.opts.pair_cost_seed_ms)
    }

    /// The mid and pair costs generation is refused or limited by: a seed is no measurement, and one that refused the
    /// work would never be replaced by one.
    fn judged_costs(&self) -> (f64, f64) {
        let seeds = if self.seen < self.seeds_until { 1.0 } else { 0.0 };
        (self.mid_cost.or(seeds * self.opts.mid_cost_seed_ms), self.pair_cost.or(seeds * self.opts.pair_cost_seed_ms))
    }

    fn costs_measured(&self) -> bool {
        self.mid_cost.value() > 0.0 && self.pair_cost.value() > 0.0
    }

    /// An in-between's slot was reached, with its frame there or not.
    fn note_mid(&mut self, now: f64, late: bool) {
        if self.costs_measured() || now < self.seeds_until {
            return;
        }
        self.late_share += (f64::from(u8::from(late)) - self.late_share) * LATE_WEIGHT;
        if self.late_share > LATE_SHARE {
            let again = now - self.seeds_until < PROBE_MAX_MS;
            self.seeds_for_ms = if again { (2.0 * self.seeds_for_ms).min(PROBE_MAX_MS) } else { PROBE_FIRST_MS };
            self.seeds_until = now + self.seeds_for_ms;
            self.late_share = 0.0;
        }
    }

    fn trust_unmeasured(&mut self) {
        self.late_share = 0.0;
        self.seeds_until = f64::NEG_INFINITY;
    }

    /// `slice_pair`: the slices a pair over `SLICE_ABOVE_TICKS` ticks takes, `SLICE_TICK_SHARE` of a tick each, within
    /// `SLICE_SPAN_SHARE` of the source interval; 1 = whole.
    fn wanted_slices(&self) -> u32 {
        if !self.opts.slice_pair || self.opts.lookahead || !self.display.ready() {
            return 1;
        }
        let tick = self.display.period_ms();
        let pair = self.pair_cost();
        if !pair.is_finite() || pair <= SLICE_ABOVE_TICKS * tick {
            return 1;
        }
        let span = (SLICE_SPAN_SHARE * self.source.wall_ms() / tick).floor().max(2.0);
        (pair / (SLICE_TICK_SHARE * tick)).ceil().clamp(2.0, span) as u32
    }

    /// From the push until the pair is done on the GPU: its cost, or with `slices` one slice a tick.
    fn pair_span_ms(&self, slices: u32) -> f64 {
        if slices > 1 {
            (slices - 1) as f64 * self.display.period_ms() + self.pair_cost() / slices as f64
        } else {
            self.pair_cost()
        }
    }

    fn enqueue(&mut self, e: Entry) {
        if let Some(out) = self.queue.enqueue(e) {
            self.counters.evicted += 1;
            self.counters.drops += 1;
            if out.mid && out.frame.is_none() {
                self.note_mid(self.seen, true);
            }
        }
    }

    fn enqueue_source(&mut self, source: Prev, at: f64, quiet_skip: bool) {
        self.enqueue(Entry {
            due: at,
            picture: source.picture,
            frame: Some(Frame::Source(source.id)),
            fallback: Frame::Source(source.id),
            fallback_picture: source.picture,
            request: None,
            mid: false,
            overdue: false,
            quiet_skip,
        });
    }

    fn reset_grid(&mut self) {
        self.grid_next_at = 0.0;
        self.grid_phase_ms = 0.0;
        self.grid_end_anchor = None;
    }

    fn reset_output_cadence(&mut self, clear_queue: bool) {
        self.reset_grid();
        self.rate.reset();
        self.last_plan = None;
        self.job = None;
        if clear_queue {
            self.counters.discarded += self.queue.clear() as u64;
            self.pending.clear();
            self.stand_ins.clear();
        }
    }

    fn presentation_target_hz(&self) -> f64 {
        if self.exact() {
            return self.rate.snapshot().and_then(|p| p.output_hz).unwrap_or(0.0);
        }
        // the decoded cadence once known: the arrival average can read x4 of 60 fps as more than 240 Hz
        let iv = if self.source.ready() { self.source.wall_pair_ms() } else { self.source.wall_ms() };
        if iv <= 0.0 {
            return 0.0;
        }
        let source_hz = 1000.0 / iv;
        let hz = self.factor.max(1) as f64 * source_hz;
        if self.on_free_ticks {
            hz.min(self.display.measure().capacity_hz.max(source_hz))
        } else {
            hz
        }
    }

    /// A frame due n whole ticks after the last waits n ticks after it was shown, so jitter at a tick boundary cannot
    /// hold a picture a tick too long. Not for entries due faster than that, and not for a frame over half a tick
    /// late, more than the quarter-tick jitter the lock allows on either side: held to n ticks, each would fall
    /// further behind.
    fn tick_lock(&self, now: f64, due: Option<usize>) -> Option<usize> {
        // counted from a frame shown late, the lock would hold the next one late too
        if due != Some(0) || !self.display.ready() || self.last_present_waited {
            return due;
        }
        let head = &self.queue.entries()[0];
        let tick = self.display.floor_ms();
        let spacing = head.due - self.queue.last_presented_due();
        let n = (spacing / tick).round();
        let off = spacing - n * tick;
        if !(spacing.is_finite() && (2.0..=8.0).contains(&n) && (-0.1 * tick..=0.25 * tick).contains(&off)) {
            return due;
        }
        let elapsed = ((now - self.last_present_wall) / tick).round();
        due.filter(|_| elapsed >= n || now - head.due > 0.5 * tick)
    }

    /// A generated frame due now but still on its way is worth waiting for while the entry after it is not due yet:
    /// shown late it keeps the motion, its anchor shown now drops it (at x2 the anchor is the next source frame,
    /// early). Ready only on the tick the next entry is due, it still goes first and that entry a tick later.
    fn worth_waiting(&self, now: f64, index: usize) -> bool {
        let e = &self.queue.entries()[index];
        e.frame.is_none() && e.mid && self.display.ready() && now < self.wait_limit(index)
    }

    /// The generated frame at `index` is not there and the source frame shown instead is the pair's second, with more
    /// of the pair's in-betweens behind it: shown now, the picture would go back with the next one.
    fn steps_back(&self, index: usize) -> bool {
        let entries = &self.queue.entries()[index..];
        let e = &entries[0];
        self.opts.limit_to_display
            && !self.exact()
            && e.frame.is_none()
            && entries.iter().take_while(|n| n.frame != Some(e.fallback)).skip(1).any(|n| n.mid)
            && entries.iter().any(|n| n.frame == Some(e.fallback))
    }

    /// Until when the generated frame at queue `index` is still shown: the slot of the entry after it (an even spacing
    /// past it while the in-betweens are spread unevenly), its own slot while the display is not measured.
    fn wait_limit(&self, index: usize) -> f64 {
        let entries = self.queue.entries();
        let e = &entries[index];
        if !self.display.ready() {
            return e.due;
        }
        let n = self.factor.max(1);
        let even = self.source.wall_ms() / n as f64;
        let spread = self.spread_for(n, self.source.wall_ms());
        let next = entries.get(index + 1).map_or(e.due + spread * even, |n| n.due);
        let stretch = if spread < 1.0 { even } else { 0.0 };
        next.max(e.due) + stretch
    }

    /// Until when generating `request` is still worth it (the host's milliseconds): an in-between reported `generated`
    /// by then is shown, at the latest when the entry after it is due, later than its `due_ms`; after that the anchor
    /// is shown instead. A re-time is worth it until the source frame it replaces is shown, which can be before its
    /// `due_ms`. None once the Pacer no longer waits for it (its anchor was shown, it was dropped or skipped). A host
    /// that saves GPU time drops a request past this, not past its `due_ms`.
    pub fn deadline_ms(&self, request: u64) -> Option<f64> {
        let entries = self.queue.entries();
        match self.pending.get(&request)? {
            Pending::Mid => entries.iter().position(|e| e.request == Some(request)).map(|i| self.wait_limit(i)),
            Pending::Retime { source } => entries.iter().find(|e| !e.mid && e.picture == *source).map(|e| e.due),
        }
    }

    fn backlog_skip(&mut self, now: f64, selection: &Selection) -> bool {
        // on the grid two due frames are its own timing, not a backlog
        if selection.index != Some(0) || selection.due_count < 2 || self.exact() || !self.at_display_rate() {
            self.backlog_since = None;
            return false;
        }
        let since = *self.backlog_since.get_or_insert(now);
        let head = &self.queue.entries()[0];
        let skip = (now - since >= BACKLOG_QUIET_MS && head.quiet_skip)
            || ((self.opts.low_latency || self.on_free_ticks) && now - since >= BACKLOG_FORCE_MS && !head.mid);
        if skip {
            self.backlog_since = None;
        }
        skip
    }

    /// One display tick: what to present now and what to generate for the coming ticks.
    pub fn display_tick(&mut self, now: f64) -> Tick {
        let now = self.time(now);
        self.log(TraceEvent::Tick { t: now });
        self.seen = self.seen.max(now);
        self.counters.ticks += 1;
        let mut sample = None;
        self.held_ticks = self.held_ticks.and_then(|n| n.checked_sub(1)).filter(|n| *n > 0);
        if let Some(last) = self.last_tick {
            let d = now - last;
            sample = self.display.sample(d);
            if d > 25f64.max(self.display.floor_ms() * 4.0) {
                self.host_stood = (now, d);
                self.counters.stalls += 1;
                self.control.stall(now);
            } else if self.display.ready() && d > self.display.floor_ms() * 1.5 {
                // a missed vsync is the compositor's, not the GPU's (the stall budget still charges a run of them)
                self.control.stall(now);
            }
        }
        self.last_tick = Some(now);
        self.control.decay(now, self.opts.pressure_tau_ms);
        let (present, dropped) = self.present_due(now, Trigger::Tick);

        let generate = self.drive_job(now);
        self.forget_other_rate(now);
        if self.opts.mode == RateMode::Auto && self.control.settled(now) {
            if let Some(d) = sample {
                if self.display.floor_ms() < 90.0 {
                    self.control.charge_strain(now, d, self.display.floor_ms(), &self.control_opts);
                }
            }
            self.control.step(now, &self.control_opts);
        }
        Tick { present, generate, factor: self.factor(), dropped }
    }

    /// `UnevenSource::Even`: frames dropped at one tick rate say nothing about another, as when a host leaves the
    /// compositor for a moment and ticks on a timer. Nor do those a grid drops that has not yet followed the display
    /// down, or that are still queued from it.
    fn forget_other_rate(&mut self, now: f64) {
        if !(self.stamped() && self.display.ready()) {
            return;
        }
        let hz = self.display.measure().display_hz;
        let too_fast = self.presentation_target_hz() > 1.05 * hz;
        if too_fast {
            self.control.exempt_drops(now + self.delay_ms + 2.0 * self.source.wall_pair_ms());
        }
        if too_fast || self.control.durable_penalty() > 0 && (hz / self.penalty_hz - 1.0).abs() > 0.1 {
            self.control.forgive();
        }
        if self.control.durable_penalty() == 0 {
            self.penalty_hz = hz;
        }
    }

    /// Between ticks, for a host that can present at any moment (tearing, variable refresh): what is due now. Call it
    /// after `generated` and at `next_due_ms`; `display_tick` still runs every tick.
    pub fn poll(&mut self, now: f64) -> Tick {
        let now = self.time(now);
        self.log(TraceEvent::Poll { t: now });
        self.seen = self.seen.max(now);
        self.polled_at = now;
        // an in-between not yet asked for is not in the queue, and the frame after it must not go out first
        let mut generate = self.drive_job(now);
        let (present, dropped) = self.present_due(now, Trigger::Poll);
        // what is shown now can have left some of it behind
        generate.retain(|r| r.retime || self.queue.entries().iter().any(|e| e.request == Some(r.id)));
        Tick { present, generate, factor: self.factor(), dropped }
    }

    /// For a host that polls: when to poll next unless a frame is generated before (may be past); None when idle.
    pub fn next_due_ms(&self) -> Option<f64> {
        let job = self.job.as_ref().filter(|_| self.held_ticks.is_none());
        let ask = job.and_then(|j| j.requests.get(j.next)).map(|r| r.due_ms - self.request_lead_ms());
        let show = self.queue.entries().first().map(|e| {
            let at = if e.frame.is_none() { self.wait_limit(0) } else { e.due };
            at.max(self.last_present_wall + self.present_gap_ms())
        });
        match (ask, show) {
            (Some(a), Some(s)) => Some(a.min(s)),
            (a, s) => a.or(s),
        }
    }

    fn polling(&self) -> bool {
        self.seen - self.polled_at < 1000.0
    }

    fn present_gap_ms(&self) -> f64 {
        let half_tick = if self.polling() && self.display.ready() { 0.5 * self.display.floor_ms() } else { 0.0 };
        self.opts.min_present_interval_ms.max(half_tick)
    }

    fn least_spacing_ms(&self) -> f64 {
        if self.polling() {
            0.5 * self.display.floor_ms()
        } else {
            self.display.floor_ms()
        }
    }

    fn spread_for(&self, n: u32, interval_ms: f64) -> f64 {
        if !self.opts.low_latency || self.exact() || n < 2 || !self.display.ready() {
            return 1.0;
        }
        let asked = if self.opts.spread > 0.0 { self.opts.spread } else { self.auto_spread(interval_ms) };
        if asked >= 1.0 {
            return 1.0;
        }
        let spacing = self.least_spacing_ms().max(self.opts.min_present_interval_ms);
        let spread = asked.max(n as f64 * spacing / interval_ms).min(1.0);
        if (1.0 - spread) * interval_ms < ROOM_SPACINGS * spacing {
            1.0
        } else {
            spread
        }
    }

    /// `spread` 0: the source frame `SPREAD_AUTO_TICKS` of a tick sooner.
    fn auto_spread(&self, interval_ms: f64) -> f64 {
        (1.0 - SPREAD_AUTO_TICKS * self.display.period_ms() / interval_ms).clamp(0.25, 1.0)
    }

    fn present_due(&mut self, now: f64, trigger: Trigger) -> (Option<Present>, u32) {
        let stale = self.queue.remove_stale();
        self.counters.stale += stale as u64;
        if self.opts.limit_to_display {
            self.counters.drops += stale as u64;
        }
        let target_hz = self.presentation_target_hz();
        let capacity_hz = self.display.measure().capacity_hz;
        // on the timestamp clock a frame over a step late holds every frame after it late for good on a grid at the
        // display's rate: the one due after it goes instead
        let lateness =
            if self.stamped() { self.opts.lateness_intervals.min(1.0) } else { self.opts.lateness_intervals };
        let mut selection = self.queue.select_due(now, target_hz, capacity_hz, lateness);
        selection.index = selection.index.map(|i| self.source_first(now, i, selection.due_count));
        let backlog_skip = trigger == Trigger::Tick && self.backlog_skip(now, &selection);
        // the lock holds whole ticks: a polling host shows frames between them
        let mut due = if backlog_skip {
            Some(1)
        } else if trigger == Trigger::Tick && !self.polling() {
            self.tick_lock(now, selection.index)
        } else {
            selection.index
        };
        if due.is_some() && now - self.last_present_wall < self.present_gap_ms() {
            due = None;
            self.counters.held_by_host_limit += 1;
        }
        if due.is_some_and(|i| self.steps_back(i)) {
            due = None;
        }
        if due.is_some_and(|i| !backlog_skip && self.worth_waiting(now, i)) {
            due = None;
            self.waiting = true;
            self.counters.late_waits += 1;
        }

        let mut present = None;
        let mut dropped = 0;
        if let Some(index) = due {
            dropped = index as u32;
            if backlog_skip {
                self.counters.backlog_skips += 1;
            } else if self.opts.limit_to_display {
                self.counters.drops += index as u64;
                if index == 1 && self.at_display_rate() {
                    // one too many at the display's own rate is a fast source or a clock slip, not the GPU
                    self.control.stall(now);
                }
                // fewer in-betweens would not have prevented a drop among source frames closer than the ticks, nor one
                // of in-betweens whose pair came after their time; on free ticks only the one the GPU did not finish
                let charged = |e: &Entry| e.mid && !e.overdue && (e.frame.is_none() || !self.on_free_ticks);
                let generated = self.queue.entries()[..=index].iter().any(charged);
                match generated.then(|| self.control.charge_drops(now, index, &self.control_opts)) {
                    None => self.counters.drops_source_exempt += index as u64,
                    Some(DropCharge::Charged) => {}
                    Some(DropCharge::StallExempt) => self.counters.drops_stall_exempt += index as u64,
                    Some(DropCharge::SettleExempt) => self.counters.drops_settle_exempt += index as u64,
                }
            } else {
                self.counters.superseded += index as u64;
            }
            let missed = self.queue.entries()[..index].iter().filter(|e| e.mid && e.frame.is_none()).count();
            for _ in 0..missed {
                self.note_mid(now, true);
            }
            let (entry, newer) = self.queue.present(index);
            if entry.mid {
                self.note_mid(now, entry.frame.is_none());
            }
            let late = now - entry.due;
            if self.control.settled(now) {
                // learn fast, forget slowly; the decaying tail lets the delay pre-buffer delivery bursts
                self.late_avg = if late > self.late_avg {
                    self.late_avg * 0.7 + late * 0.3
                } else {
                    self.late_avg * 0.985 + late * 0.015
                };
                self.late_tail_ms = late.max(self.late_tail_ms * libm::exp((self.late_tail_t - now) / 700.0));
                self.late_tail_t = now;
            }
            let (frame, fallback) = match entry.frame {
                Some(f) => (f, false),
                None => {
                    self.counters.late_fallbacks += 1;
                    if let Some(r) = entry.request {
                        self.pending.remove(&r);
                    }
                    (entry.fallback, true)
                }
            };
            let mid = entry.mid && !fallback;
            if entry.mid && !entry.overdue {
                self.note_free_tick_mid(now, fallback);
            }
            self.last_present_wall = now;
            self.last_present_waited = std::mem::take(&mut self.waiting);
            if newer {
                self.counters.presents += 1;
                if mid {
                    self.counters.presented_mids += 1;
                } else {
                    self.counters.presented_sources += 1;
                }
                present = Some(Present { frame, due_ms: entry.due, late_ms: late, mid, fallback });
            } else {
                self.counters.stale += 1;
            }
        }
        (present, dropped)
    }

    /// On free ticks a late in-between leaves its tick to the pair's second frame, and none is dropped: a GPU that is
    /// always that late shows in nothing but this. A few late ones are the bursts'; past half, each counts as a drop.
    fn note_free_tick_mid(&mut self, now: f64, late: bool) {
        if !self.on_free_ticks {
            self.late_mids = 0;
            return;
        }
        self.late_mids = self.late_mids << 1 | late as u32;
        if late && self.late_mids.count_ones() > 16 {
            self.control.charge_drops(now, 1, &self.control_opts);
        }
    }

    /// `index`, or the source frame due that it would leave behind: with the display as the ceiling a generated frame
    /// does not take a source frame's tick. On free ticks an in-between whose tick is over gives way as well.
    fn source_first(&self, now: f64, index: usize, due_count: usize) -> usize {
        if !self.opts.limit_to_display || self.exact() {
            return index;
        }
        let entries = &self.queue.entries()[..due_count];
        let source = |e: &Entry| !e.mid || e.frame.is_some_and(|f| self.stand_ins.contains(&f));
        let first = entries[..=index].iter().rposition(source).unwrap_or(index);
        if !self.on_free_ticks || source(&entries[first]) {
            return first;
        }
        // where every tick has its frame, one shown a tick late makes all after it late: a source that wanders (Auto's)
        // makes that up, at a fixed factor it may stand for good. With `low_latency` a host without `pair_ready` has
        // every in-between of a short pair that late.
        let fixed = self.opts.mode != RateMode::Auto;
        let ticks = if !self.opts.low_latency || fixed && self.asked_at_once() { 1.0 } else { 1.5 };
        let late = ticks * self.display.period_ms();
        entries[first..].iter().position(|e| source(e) || now - e.due < late).map_or(first, |i| first + i)
    }

    /// Whether the host calls `pair_ready`; one that does not is given a pair's requests with the next tick.
    fn asked_at_once(&self) -> bool {
        self.seen - self.pair_ready_at < 1000.0
    }

    /// The least time between a pair's second frame and the requests of its in-betweens, whatever the GPU.
    fn ask_wait_ms(&self) -> f64 {
        if self.asked_at_once() {
            0.0
        } else {
            self.display.period_ms()
        }
    }

    /// A mid is requested this long before its slot, so present blits interleave with computes.
    fn request_lead_ms(&self) -> f64 {
        let lead = self.pair_cost() / self.slices as f64 + 2.0 * (self.mid_cost() + self.present_cost.value()) + 8.0;
        if (self.stamped() || self.on_free_ticks) && self.display.ready() {
            // there is no slack for a slot asked for on the tick it is due: on a slow display (60 Hz) it is asked for
            // on the tick before
            lead.max(self.display.period_ms() + self.mid_cost() + self.present_cost.value())
        } else {
            lead
        }
    }

    fn drive_job(&mut self, now: f64) -> Vec<Request> {
        let lead = self.request_lead_ms();
        let mut out = Vec::new();
        if self.held_ticks.is_some() {
            return out;
        }
        let Some(mut job) = self.job.take() else { return out };
        while job.next < job.requests.len() && job.requests[job.next].due_ms - now <= lead {
            let r = job.requests[job.next];
            job.next += 1;
            if self.issue(r, &mut job) {
                out.push(r);
            }
        }
        self.job = Some(job).filter(|j| j.next < j.requests.len());
        out
    }

    /// Queues the request's frame. False for one the host need not make: the screen shows it or a later picture already,
    /// and its slot goes to the source frame.
    fn issue(&mut self, r: Request, job: &mut Job) -> bool {
        let picture = job.first + r.t as f64;
        let past = self.queue.has_shown(picture);
        if r.retime {
            if !past {
                self.counters.requests += 1;
                self.pending.insert(r.id, Pending::Retime { source: job.first });
            }
            return !past;
        }
        let (anchor, fallback_picture) = if r.t < 0.5 { (r.previous, job.first) } else { (r.current, job.first + 1.0) };
        if !past {
            self.counters.requests += 1;
            self.pending.insert(r.id, Pending::Mid);
            if std::mem::take(&mut job.probe) {
                self.probe_pairs = self.probe_pairs.saturating_sub(1);
            }
        }
        let fallback = Frame::Source(anchor);
        self.enqueue(Entry {
            due: r.due_ms,
            picture,
            frame: past.then_some(fallback),
            fallback,
            fallback_picture,
            request: (!past).then_some(r.id),
            mid: !past,
            overdue: r.due_ms < self.source_at + self.ask_wait_ms(),
            quiet_skip: false,
        });
        !past
    }

    fn flush_job(&mut self) -> Vec<Request> {
        let Some(mut job) = self.job.take() else { return Vec::new() };
        let mut rest = job.requests.split_off(job.next);
        rest.retain(|r| self.issue(*r, &mut job));
        rest
    }

    fn request(&mut self, previous: u32, current: u32, t: f64, due_ms: f64, retime: bool, probe: bool) -> Request {
        let id = self.next_request;
        self.next_request += 1;
        Request { id, previous, current, t: t as f32, due_ms, retime, probe }
    }

    fn rate_plan(&mut self, now: f64) -> OutputPlan {
        let source_hz = self.source.measured_hz();
        let ((mid, pair), present) = (self.judged_costs(), self.present_cost.value());
        let capped = self.opts.mode == RateMode::Auto && self.opts.fps_limit.is_some();
        // the cap where costs that do not fit x2 leave Auto the source's own rate under it
        let mut refused_cap = None;
        let mode = match (self.opts.mode, self.opts.fps_limit) {
            (RateMode::Auto, None) if self.auto_exact => {
                let display_hz = self.display.measure().display_hz;
                RateMode::Target(self.auto_grid_hz().unwrap_or(display_hz))
            }
            (RateMode::Auto, Some(limit)) => {
                let limit = self.limit_on_grid(limit);
                let requested = match source_hz {
                    Some(hz) => {
                        let policy = self.auto_policy(hz, self.opts.motion_adaptive);
                        if policy.runnable {
                            limit.min(policy.presentation_hz)
                        } else {
                            refused_cap = (policy.factor > 1 && target_needs_interpolation(hz, limit)).then_some(limit);
                            limit.min(hz)
                        }
                    }
                    None => limit,
                };
                RateMode::Target(requested)
            }
            (m, _) => m,
        };
        let queue_capacity_hz =
            if self.opts.limit_to_display { f64::INFINITY } else { self.queue.capacity_hz(self.delay_ms) };
        let inputs = RateInputs {
            mode,
            strict_ceiling: capped,
            display: self.display.measure(),
            display_ready: self.display.ready(),
            source_hz,
            mid_cost_ms: mid,
            pair_cost_ms: pair,
            present_cost_ms: present,
            fill_display: self.opts.fill_display,
            limit_to_display: self.opts.limit_to_display,
            queue_capacity_hz,
            headroom: self.opts.display_headroom,
            compute_budget: self.opts.compute_budget,
            max_mids: self.queue.capacity() - 1,
            min_ratio: if self.auto_exact { AUTO_GRID_MIN_RATIO } else { 2.0 },
        };
        let mut plan = resolve_output_rate(&inputs);
        // a GPU that looks too slow for 2x is measured by one real pair with tiny assumed costs every 2.5 s
        let probe_timeout = source_hz.map_or(1500.0, |hz| (2.0 * 1000.0 / hz + 250.0).max(1500.0));
        if let Some(started) = self.gpu_probe_started {
            if !self.opts.gpu_timestamps || now - started > probe_timeout {
                self.gpu_probe_started = None;
            }
        }
        let refused = plan.state == RateState::NoTwoXGpu || refused_cap.is_some();
        if !refused {
            self.gpu_probe_gap_ms = 0.0;
        }
        let initial = self.control_opts.probe_initial_ms;
        if self.gpu_probe_started.is_none()
            && self.opts.gpu_timestamps
            && refused
            && now >= self.seeds_until
            && now - self.gpu_probe_last >= self.gpu_probe_gap_ms.max(initial)
        {
            self.gpu_probe_started = Some(now);
            self.gpu_probe_last = now;
            self.gpu_probe_gap_ms = (2.0 * self.gpu_probe_gap_ms).clamp(initial, self.control_opts.probe_max_ms);
            self.probe_pairs = PROBE_PAIRS;
            self.counters.probes += 1;
        }
        if self.gpu_probe_started.is_some() {
            let minimum = plan.minimum_hz.unwrap_or(0.0);
            let mut probe = resolve_output_rate(&RateInputs {
                mode: RateMode::Target(refused_cap.map_or(minimum, |cap| cap.min(minimum))),
                strict_ceiling: capped,
                mid_cost_ms: 0.1,
                pair_cost_ms: 0.1,
                ..inputs
            });
            probe.requested_hz = plan.requested_hz;
            probe.state = RateState::ProbingGpu;
            probe.clamp = Some(ClampReason::GpuProbe);
            probe.warning = Some("Checking GPU capacity at 2x".into());
            probe.probe = true;
            plan = probe;
        }
        let (plan, transitioned) = self.rate.sync(plan);
        if transitioned {
            // queued frames drain on the old grid; the just-arrived frame gets an arrival-time slot
            self.counters.rate_plan_resets += 1;
            self.bridge = true;
            self.reset_grid();
            self.job = None;
        }
        self.last_plan = Some(plan.clone());
        plan
    }

    fn at_display_rate(&self) -> bool {
        let display_hz = self.display.measure().display_hz;
        // on free ticks a source at the display's rate leaves room for nothing else
        let factor = if self.on_free_ticks { 1 } else { self.factor };
        self.source
            .source_hz()
            .is_some_and(|hz| (factor as f64 * hz - display_hz).abs() <= display_hz * rate::CADENCE_TOLERANCE)
    }

    fn exact(&self) -> bool {
        self.opts.exact_cadence() || self.auto_exact
    }

    /// The grid of `UnevenSource::Even`: the clock on the frames' timestamps, the delay on the pairs' waits.
    fn stamped(&self) -> bool {
        self.opts.low_latency && self.opts.uneven_source == UnevenSource::Even && self.exact()
    }

    /// Snaps to the measured tick period, since a tiny rate error slips a tick every few seconds; a multiple of the
    /// source stays.
    fn on_ticks(&self, output_hz: f64) -> f64 {
        let tick_hz = 1000.0 / self.display.period_ms();
        let k = (tick_hz / output_hz).round();
        let of_source = self
            .source
            .measured_hz()
            .is_some_and(|s| ((output_hz / s).round() * s - output_hz).abs() <= 0.005 * output_hz);
        if !self.display.ready() || of_source || k < 1.0 || (tick_hz / k - output_hz).abs() > 0.015 * output_hz {
            output_hz
        } else {
            tick_hz / k
        }
    }

    /// 100 fps on 180 Hz alternates 1- and 2-tick holds.
    fn limit_on_grid(&self, limit: f64) -> f64 {
        let d = self.display.measure();
        let Some(source_hz) = self.source.measured_hz() else { return limit };
        if !self.opts.limit_to_display || !self.display.ready() || !d.measured || d.host_capped() {
            return limit;
        }
        let least = (limit * LIMIT_GRID_MIN_SHARE).max(AUTO_GRID_MIN_RATIO * source_hz);
        let tol = rate::CADENCE_TOLERANCE;
        match (1..=8).map(|k| d.display_hz / k as f64).find(|r| *r <= limit * (1.0 + tol)) {
            Some(grid) if grid >= least && grid < limit * (1.0 - tol) => grid,
            _ => limit,
        }
    }

    /// Auto's exact grid rate, or None where factors land evenly or the host cannot present on every tick.
    fn auto_grid_hz(&self) -> Option<f64> {
        let source_hz = self.source.measured_hz()?;
        let d = self.display.measure();
        if !d.measured || d.host_capped() {
            return None;
        }
        if self.source.regular() && rate::display_multiple(source_hz, d.display_hz).is_some() {
            return None;
        }
        let interval = 1000.0 / source_hz;
        let share = rate::AUTO_GPU_SHARE * self.budget_scale();
        let (mid, pair) = self.judged_costs();
        let by_gpu = 1.0 + ((share * interval - pair) / mid.max(0.01)).max(0.0);
        // with low_latency the grid is an uneven source's, whose in-betweens even its pace on fast motion most of
        // all: a rate that followed the motion would restart the output at every change
        let by_motion = if !self.opts.motion_adaptive || self.opts.low_latency {
            f64::INFINITY
        } else if self.motion_ceiling > rate::MOTION_LEVELS[2] {
            2.5
        } else if self.motion_ceiling > rate::MOTION_LEVELS[1] {
            3.75
        } else if self.motion_ceiling > rate::MOTION_LEVELS[0] {
            5.0
        } else {
            f64::INFINITY
        };
        let limit = by_gpu.min(by_motion).min(self.opts.max_factor as f64 + 1.0);
        let least = AUTO_GRID_MIN_RATIO * source_hz;
        let rates: Vec<f64> = (1..=8).map(|k| d.display_hz / k as f64).filter(|r| *r >= least).collect();
        let first = rates.iter().position(|r| r / source_hz <= limit).unwrap_or(rates.len().checked_sub(1)?);
        rates.get((first + self.control.penalty() as usize).min(rates.len() - 1)).copied()
    }

    /// A source whose rate went up and down again (either way round) within `BURST_TURN_MS`, or that stood still twice
    /// within `BURST_MS`, comes in bursts: a captured desktop, a game that loads as it runs. One change (a video after
    /// another) or one stop is not that. Nor is a stop of the playback (a pause, a buffering stall), which the media time
    /// stands through, or of the host, whose frames were there: `dt` is the wait for this frame, `step_ms` its step in
    /// media time.
    fn note_rate(&mut self, now: f64, dt: f64, step_ms: f64, decoded_ms: f64, changed: bool) {
        let mut turned = false;
        if changed {
            let faster = self.source.decoded_ms() < decoded_ms;
            turned = self.rate_turn.is_some_and(|(way, at)| way != faster && now - at <= BURST_TURN_MS);
            self.rate_turn = Some((faster, now));
        }
        let rate = self.source.playback_rate();
        let still = dt.min(step_ms / rate);
        // the late tick may come after the frame that waited with it
        let (at, ms) = self.host_stood;
        let host = if now - at < dt { ms } else { 0.0 }.max(self.last_tick.map_or(0.0, |t| now - t));
        if still.is_finite() && still > PAUSE_MS.max(PAUSE_INTERVALS * decoded_ms / rate) && host < 0.5 * dt {
            turned |= self.paused_at.is_some_and(|at| now - at <= BURST_MS);
            self.paused_at = Some(now);
        }
        if turned || changed && self.bursting() {
            self.bursting_until = now + BURST_MS;
        }
    }

    fn bursting(&self) -> bool {
        self.source_at < self.bursting_until
    }

    fn vote_auto_grid(&mut self) {
        let eligible = self.opts.mode == RateMode::Auto && self.opts.fps_limit.is_none() && self.opts.limit_to_display;
        let grid_hz = if eligible && self.display.ready() { self.auto_grid_hz() } else { None };
        // low_latency: the grid only for an uneven source the host wants even, where Auto's factors generate (frames
        // as fast as the ticks get nothing from it but its delay); a rate read off a few frames does not end it
        let even = self.opts.uneven_source == UnevenSource::Even;
        let source_hz = self.source.measured_hz().unwrap_or(f64::INFINITY);
        let generating = grid_hz.is_some_and(|hz| self.auto_exact || (hz >= 2.0 * source_hz && self.factor >= 2));
        let want = match grid_hz {
            Some(_) if !self.opts.low_latency => !self.bursting(),
            Some(_) => even && generating && self.source.uneven(self.display.period_ms()),
            None => false,
        };
        if want == self.auto_exact {
            self.auto_exact_votes = 0;
            return;
        }
        self.auto_exact_votes += 1;
        let leaving_on_even_frames = self.auto_exact && self.opts.low_latency && even && generating;
        let votes = if leaving_on_even_frames { UNEVEN_GRID_LEAVE_VOTES } else { AUTO_GRID_VOTES };
        if self.auto_exact_votes >= votes {
            self.auto_exact = want;
            self.auto_exact_votes = 0;
            self.reset_output_cadence(false);
        }
    }

    /// The factor the mode settles at regardless of motion: what the delay floor is sized for.
    fn steady_factor(&self) -> u32 {
        match self.opts.mode {
            RateMode::Auto if self.fast_keeps_one() => 1,
            RateMode::Auto if !self.exact() => self.auto_policy(self.source.auto_source_hz(), false).factor,
            RateMode::Factor(f) => f,
            // the grid's frames per source frame, whole: the slots of one interval come and go with its length
            _ => match (self.rate.snapshot().and_then(|p| p.output_hz), self.source.measured_hz()) {
                (Some(out), Some(source)) if out > 0.0 && source > 0.0 => (out / source).floor().max(1.0) as u32,
                _ => self.factor,
            },
        }
    }

    /// `HalfRate::Fast` at x1, and x2 more than a second away: the delay is x1's until then, and rises for x2 in it.
    fn fast_keeps_one(&self) -> bool {
        let rises = |since: f64| self.source_at - since >= HALF_RATE_FAST_ASK_MS - AUTO_HOLD_MS;
        self.opts.low_latency
            && self.opts.half_rate == HalfRate::Fast
            && !self.exact()
            && self.factor <= 1
            && !self.auto_candidate.is_some_and(|(up, since)| up && rises(since))
    }

    /// Auto's factor for this interval and whether it runs (see `AUTO_HOLD_MS`).
    fn auto_settled_factor(&mut self, now: f64, source_hz: f64) -> (u32, bool) {
        let mut policy = self.auto_policy(source_hz, self.opts.motion_adaptive);
        let current = self.factor;
        let capped = policy.factor;
        let held = self.half_rate_policy(now, source_hz, current, capped);
        if let Some(held) = held {
            policy = held;
        }
        if self.auto_changed_at == f64::NEG_INFINITY {
            // the start counts as a change: the queue fills and the estimates settle before the first rise
            self.auto_changed_at = now;
        }
        if policy.factor == current {
            self.auto_candidate = None;
            self.on_free_ticks = held.is_some() && current >= 2;
            return (current, policy.runnable);
        }
        let free = held.unwrap_or_else(|| self.auto_policy(source_hz, false));
        let up = policy.factor > current;
        let since = match self.auto_candidate {
            Some((dir, since)) if dir == up => since,
            _ => {
                self.auto_candidate = Some((up, now));
                now
            }
        };
        // the display's cap alone is no reason to hurry: until then the in-betweens keep to the free ticks
        let fits = if self.smooth_on_ticks() && policy.factor >= 2 {
            self.auto_policy_within(source_hz, false, self.opts.max_factor, false)
        } else {
            free
        };
        self.on_free_ticks = false;
        let fast = self.opts.low_latency && self.opts.half_rate == HalfRate::Fast;
        let ask = if fast && current <= 1 { HALF_RATE_FAST_ASK_MS } else { AUTO_ASK_MS };
        if current > fits.factor || (now - since >= ask && now - self.auto_changed_at >= AUTO_HOLD_MS) {
            self.auto_candidate = None;
            self.auto_changed_at = now;
            self.on_free_ticks = held.is_some() && policy.factor >= 2;
            return (policy.factor, policy.runnable);
        }
        self.on_free_ticks = current > free.factor;
        // the factor in use fits wherever the motion-free factor does
        (current, fits.runnable)
    }

    /// Auto's factor near half the display's rate (`half_rate`), in place of `capped`, the display's cap: `Smooth`
    /// keeps x2 to `HALF_RATE_TICKS` while the in-betweens the ticks have room for fit the GPU, `Fast` keeps x1 to
    /// `HALF_RATE_FAST_TICKS`; neither takes its factor in the band, so a source steady there stays where Auto put it.
    /// Without low_latency a source of bursts comes here from Auto's grid: x2 taken and kept as far as the grid's rates
    /// went.
    fn half_rate_policy(&mut self, now: f64, source_hz: f64, current: u32, capped: u32) -> Option<rate::AutoPolicy> {
        let wall = self.source.wall_ms();
        let ticks = wall / self.display.period_ms();
        let fast = self.opts.low_latency && self.opts.half_rate == HalfRate::Fast;
        let bound = match (self.opts.low_latency, fast) {
            (true, true) => HALF_RATE_FAST_TICKS,
            (true, false) => HALF_RATE_TICKS,
            (false, _) => AUTO_GRID_MIN_RATIO,
        };
        // Smooth leaves x2 once the rate is over the bound, Fast leaves x1 once it is under
        let past = ticks.is_nan() || if fast { ticks >= bound } else { ticks < bound };
        self.half_rate_past = if past { self.half_rate_past.or(Some(now)) } else { None };
        let left = self.half_rate_past.is_some_and(|since| now - since >= HALF_RATE_LEAVE_MS);
        // without low_latency any other source near half the display's rate goes on Auto's exact grid, which fills the
        // ticks itself
        let band = self.opts.limit_to_display
            && (self.opts.low_latency || self.bursting())
            && self.opts.max_factor >= 2
            && self.display.ready()
            && !left;
        let band = band && (ticks <= HALF_RATE_TICKS_ABOVE || !fast && self.smooth_on_ticks());
        if fast {
            let one = self.auto_policy_within(source_hz, false, 1, false);
            return (band && current <= 1 && capped >= 2).then_some(one);
        }
        // a pair is made only for an interval that gets an in-between: one in (ticks - 1) over half the rate. Kept
        // while the GPU keeps up: Auto's own margin is for taking a factor, and at its edge the costs wobble across it
        let work = (ticks - 1.0).clamp(0.0, 1.0) * (self.pair_cost() + self.mid_cost());
        // a penalty is the pressure of the factor in use: one from x8 leaves x2 room
        let eased = self.control.penalty() == 0
            || self.auto_policy_within(source_hz, false, self.opts.max_factor, false).factor >= 2;
        let fits = work <= self.budget_scale() * wall && eased;
        let two = self.auto_policy_within(source_hz, false, 2, false);
        (band && (current >= 2 || !self.opts.low_latency) && capped < 2 && fits).then_some(rate::AutoPolicy {
            factor: 2,
            runnable: true,
            ..two
        })
    }

    /// Auto on the factors with `HalfRate::Smooth`, or off its grid for a source of bursts: a factor over the display's
    /// rate keeps to the free ticks.
    fn smooth_on_ticks(&self) -> bool {
        let smooth = if self.opts.low_latency { self.opts.half_rate == HalfRate::Smooth } else { self.bursting() };
        smooth && self.fills_ticks()
    }

    /// Whether in-betweens can be placed on single ticks: not by a host that skips some of them.
    fn fills_ticks(&self) -> bool {
        self.opts.limit_to_display && self.display.ready() && !self.display.measure().host_capped()
    }

    /// On free ticks with a source at the display's rate or over it: there are none.
    fn no_free_tick(&self) -> bool {
        self.on_free_ticks
            && self.source.wall_ms() <= self.display.period_ms() * (1.0 + source::VIDEO_RATE_MATCH_TOLERANCE)
    }

    /// `compute_budget` against its default: the GPU shares of Auto and of a fixed factor scale with it.
    fn budget_scale(&self) -> f64 {
        self.opts.compute_budget / DEFAULT_COMPUTE_BUDGET
    }

    fn auto_policy(&self, source_hz: f64, motion_adaptive: bool) -> rate::AutoPolicy {
        self.auto_policy_within(source_hz, motion_adaptive, self.opts.max_factor, self.opts.limit_to_display)
    }

    fn auto_policy_within(
        &self,
        source_hz: f64,
        motion_adaptive: bool,
        max_factor: u32,
        limit_to_display: bool,
    ) -> rate::AutoPolicy {
        let display = self.display.policy_measure();
        let (mid_cost_ms, pair_cost_ms) = self.judged_costs();
        auto_factor_within(
            &AutoInputs {
                max_factor,
                mid_cost_ms,
                pair_cost_ms,
                source_hz,
                unique_interval_ms: self.source.unique_ms(),
                wall_interval_ms: self.source.wall_ms(),
                display_capacity_hz: display.capacity_hz,
                display_hz: display.display_hz,
                even_cadence: self.display.ready() && !self.opts.low_latency,
                cadence_hz: self.source.source_hz().unwrap_or(source_hz),
                limit_to_display,
                queue_capacity_hz: self.queue.capacity_hz(self.delay_ms),
                headroom: self.opts.display_headroom,
                motion_avg: self.motion_ceiling,
                motion_adaptive,
                penalty: self.control.penalty(),
            },
            rate::AUTO_GPU_SHARE * self.budget_scale(),
        )
    }

    fn history_break(&mut self) {
        self.counters.history_breaks += 1;
        self.job = None;
        self.prev = None;
        self.prev2 = None;
        self.reset_grid();
    }

    /// A source frame arrived, its interval kind known. Returns the requests that must be generated before the pair
    /// changes (leftovers of the previous pair).
    pub fn source_frame(&mut self, now: f64, frame: SourceFrame) -> Vec<Request> {
        let now = self.time(now);
        self.seen = self.seen.max(now);
        self.log(TraceEvent::Source {
            t: now,
            id: frame.id,
            pts: frame.pts_ms,
            kind: frame.kind,
            motion: frame.motion,
            skipped: frame.skipped,
        });
        self.counters.sources += 1;
        let dt = self.source.wall_sample(now);
        let moved = frame.motion.is_some_and(|m| m >= REST_MOTION);
        let slow_moving = dt > REST_INTERVAL_MS && source::plausible_frame_step(dt) && moved;
        self.slow_moving = if slow_moving { self.slow_moving + 1 } else { 0 };
        let pts_ms = self.content_pts(frame.pts_ms, frame.skipped);
        let pts_step = self.last_pts.map(|p| (pts_ms - p) / self.source.playback_rate());
        let decoded = match self.last_pts {
            Some(p) => (pts_ms - p) / (f64::from(frame.skipped) + 1.0),
            None => dt,
        };
        self.last_pts = Some(pts_ms);
        if frame.skipped > 0 {
            // never interpolate across the missing frame; keep the clock if the timestamp step spans it
            self.history_break();
            if !pts_step.is_some_and(source::plausible_frame_step) && !self.stamped() {
                self.source.reset_clock();
            }
        }
        let decoded_ms = self.source.decoded_ms();
        let rate_changed = self.source.push_decoded(decoded);
        if rate_changed {
            self.counters.rate_transitions += 1;
        }
        self.note_rate(now, dt, decoded, decoded_ms, rate_changed);
        // queue, clock and delay carry on, or a source whose rate wanders loses its queued frames at every change. The
        // grid keeps its pair and requests and starts again on the delay, which its slots drift up to a step from.
        if rate_changed && !self.exact() {
            self.reset_output_cadence(false);
            self.prev = None;
            self.prev2 = None;
        } else if rate_changed && !self.stamped() {
            self.reset_grid();
        }
        if self.stamped() {
            self.delay_ms += self.source.advance_clock_stamped(now, pts_step, frame.skipped == 0);
        } else {
            let tick_ms = if self.display.ready() { self.display.floor_ms() } else { 0.0 };
            self.source.advance_clock(now, pts_step, tick_ms);
            if self.opts.low_latency && !self.exact() {
                self.source.clock_not_after(now);
            }
        }

        // the delay must cover the batch compute (own plus the previous draining), or high factors drop early mids
        let wall_pair = self.source.wall_pair_ms();
        self.vote_auto_grid();
        let exact = self.exact();
        self.on_free_ticks &= !exact;
        if rate_changed && !exact {
            // k / n in-betweens planned for the old rate may exceed the display; on the exact grid they stay
            let stand_ins = &self.stand_ins;
            let gone = self.queue.discard(|e| e.mid && !e.frame.is_some_and(|f| stand_ins.contains(&f)));
            self.counters.discarded += gone as u64;
        }
        self.update_delay(exact, wall_pair);
        self.sync_queue_capacity();

        let sched_t = self.source.sched_t();
        let src_at = sched_t + self.delay_ms;
        if rate_changed {
            self.counters.discarded += self.queue.discard_after(src_at) as u64;
        }
        // the clock's step, not the arrival average; on the exact grid the timestamp step, for sources that skip frames
        let interval = if exact {
            pts_step.filter(|d| source::plausible_frame_step(*d)).unwrap_or(wall_pair)
        } else {
            self.source.sched_step_ms().unwrap_or(self.source.wall_ms())
        };
        let start_at = sched_t - interval + self.delay_ms;
        let new_mode = std::mem::take(&mut self.new_mode);
        let before = self.last_source_due.replace(src_at).filter(|_| !new_mode);
        let prev2_due = std::mem::replace(&mut self.prev_source_due, before).filter(|_| !new_mode).unwrap_or(start_at);
        let prev_due = before.unwrap_or(start_at);
        let plan = if exact { Some(self.rate_plan(now)) } else { None };
        let cadence_mode = plan.as_ref().is_some_and(|p| p.interpolation_allowed);
        if new_mode {
            self.hand_over_queue(start_at, !cadence_mode);
        }
        if frame.kind == IntervalKind::Cut {
            self.queue.mark_last_source_quiet();
        }
        let cur = Prev {
            id: frame.id,
            picture: self.counters.sources as f64,
            interpolate: frame.kind == IntervalKind::Motion,
            held: frame.kind == IntervalKind::Hold,
            span_ms: interval,
        };
        // the timestamp clock's grid takes over at its own slots; a frame at its arrival slot among them would hold
        // every slot after it a tick late on a grid at the display's rate
        let queued = !cadence_mode || (self.bridge && !self.stamped());
        if queued {
            self.enqueue_source(cur, src_at, frame.kind == IntervalKind::Hold);
        }
        self.bridge = false;

        self.note_motion(now, frame.motion);
        match frame.kind {
            IntervalKind::Cut => {
                self.counters.cuts += 1;
                self.source.mark_unique_at(now);
            }
            IntervalKind::Hold => self.counters.holds += 1,
            IntervalKind::Motion => self.source.note_unique(now),
        }
        let Some(prev) = self.prev else {
            if cadence_mode && !queued {
                self.enqueue_source(cur, src_at, false);
            }
            self.prev = Some(cur);
            return Vec::new();
        };
        let flush = self.flush_job();
        self.source_at = now;
        let clock_step = self.source.sched_step_ms().filter(|_| self.source.stamp_jumped());
        let iv = SourceInterval {
            prev,
            cur,
            sched_t,
            span_ms: interval,
            start_at,
            wall_pair,
            prev_due,
            prev2_due,
            clock_step,
        };
        if exact {
            self.plan_exact_interval(now, plan.filter(|p| p.interpolation_allowed), &iv);
        } else {
            self.plan_factor_interval(now, &iv);
        }
        self.advance(prev, cur);
        self.slices = self.slices_before_due(now);
        self.held_ticks = (self.slices > 1 && self.job.is_some()).then_some(self.slices);
        flush
    }

    /// What the old mode queued goes on until the new one's first pair starts, one interval back in video mode. The
    /// frames of that pair still queued take their new slots; with `sources` off the grid sets those itself.
    fn hand_over_queue(&mut self, start_at: f64, sources: bool) {
        let first = self.prev2.zip(self.prev).filter(|_| self.opts.lookahead);
        let first = first.map(|(p2, prev)| (p2, start_at - prev.span_ms));
        let from = first.map_or(start_at, |f| f.1);
        let mut moved = Vec::new();
        for (source, at) in first.into_iter().chain(self.prev.map(|p| (p, start_at))) {
            let queued = |e: &Entry| e.frame == Some(Frame::Source(source.id)) && (e.due > from || at > from);
            if self.queue.discard(queued) > 0 {
                moved.push((source, at));
            }
        }
        self.counters.discarded += self.queue.discard_after(from) as u64;
        if sources {
            for (source, at) in moved {
                self.enqueue_source(source, at, false);
            }
        }
    }

    /// `wanted_slices`, fewer where the pair's first in-between is due before that many ticks (with the frame and
    /// present it waits for); whole below two.
    fn slices_before_due(&self, now: f64) -> u32 {
        let wanted = self.wanted_slices();
        let Some(first) = self.job.as_ref().and_then(|j| j.requests.first()) else { return wanted };
        let room = first.due_ms - now - self.mid_cost() - self.present_cost.value();
        let fit = (room / self.display.period_ms()).floor();
        if wanted < 2 || fit < 2.0 {
            1
        } else {
            wanted.min(fit as u32)
        }
    }

    /// What the display shows over the delay and the requests' lead, `queue_capacity` at the least: a count of its own
    /// fits one display (24 at a 60 ms delay are 400 frames a second, short of 480 Hz).
    fn sync_queue_capacity(&mut self) {
        let shown = if self.opts.limit_to_display && self.display.ready() {
            let ms = self.delay_ms + self.request_lead_ms();
            (self.display.measure().capacity_hz * ms / 1000.0).ceil() as usize + 2
        } else {
            0
        };
        self.queue.set_capacity(self.opts.queue_capacity.max(shown));
    }

    fn at_rest(&self) -> bool {
        self.source.wall_ms() > REST_INTERVAL_MS && self.slow_moving < SLOW_MOVING_FRAMES
    }

    fn update_delay(&mut self, exact: bool, wall_pair: f64) {
        if self.stamped() {
            self.delay_ms = self.delay_ms.min(self.opts.delay_max_ms);
        }
        if self.opts.low_latency && (!exact || self.stamped()) && self.at_rest() {
            return;
        }
        if let Some((target, fall, rise)) = self.delay_target(exact, wall_pair) {
            self.delay_ms += (target - self.delay_ms).clamp(-fall, rise);
        }
    }

    /// The delay a new mode starts from: the one it would come to on this source at these costs. The start delay while
    /// the source is not measured, and no more than that for one at rest.
    fn settled_delay_ms(&self) -> f64 {
        let start = self.opts.start_delay_ms();
        if !self.source.ready() {
            return start;
        }
        let exact = self.exact();
        match self.delay_target(exact, self.source.wall_pair_ms()) {
            Some((target, ..)) if self.opts.low_latency && !exact && self.at_rest() => target.min(start),
            Some((target, ..)) => target,
            None => start,
        }
    }

    /// Where the delay goes, and the most it may fall and rise on one source frame. None while the timestamp clock has
    /// too few pairs to tell.
    fn delay_target(&self, exact: bool, wall_pair: f64) -> Option<(f64, f64, f64)> {
        if self.stamped() {
            // A pair's in-betweens start at its first frame's time and none can be made before its second frame is
            // in: the delay is that wait and the work, with no video window on top.
            let wait = self.source.pair_wait_ms(PAIR_WAIT_SHARE)?;
            let work = self.pair_span_ms(self.wanted_slices()) + self.mid_cost() + self.present_cost.value();
            let target = (wait + work).min(self.opts.delay_max_ms);
            let rise = if target - self.delay_ms > UNEVEN_DELAY_SHORT_MS { UNEVEN_DELAY_RISE_MS } else { 0.25 };
            return Some((target, 0.25, rise));
        }
        let burst_pad = ((self.late_avg - 4.0) * 2.0).max((self.late_tail_ms - 8.0) * 2.0).clamp(0.0, 60.0);
        let lookahead = if self.opts.lookahead { wall_pair.min(120.0) } else { 0.0 };
        let measured_mid = self.mid_cost.value();
        let wanted = self.wanted_slices();
        let pair = self.pair_span_ms(wanted);
        // on what holds still, not the factor of the moment: a moving floor moves the picture's timeline
        let fast = measured_mid > 0.0 && measured_mid < 6.0 && self.steady_factor() <= 3;
        let floor = if fast { self.opts.delay_floor_ms * 0.7 } else { self.opts.delay_floor_ms } + lookahead;
        let max = if exact { EXACT_DELAY_MAX_MS } else { self.opts.delay_max_ms } + lookahead;
        // the factors' first in-between is due 1/N of an interval after its pair's first frame and needs the second:
        // past the video window when the source is slow (under about 16 fps)
        let n = self.steady_factor().max(self.factor).max(1) as f64;
        let first = if exact || self.opts.low_latency {
            0.0
        } else {
            ((1.0 - 1.0 / n) * wall_pair + pair + self.mid_cost() + self.present_cost.value()).min(max)
        };
        let target = if self.opts.low_latency && !exact {
            // The first in-between is due 1/N of an interval after its source frame and needs the next one.
            // At factor 1 nothing is generated, so no generation term. No burst pad: at the display's rate
            // the lateness it would pad is the queue's own backlog, and a longer delay does not shorten it.
            let n = if self.no_free_tick() { 1 } else { self.steady_factor().max(self.factor) };
            let wall = self.source.wall_ms();
            let spread = self.spread_for(n, wall);
            // over half the display's rate the in-between is due just before the tick after its first frame's
            let tick = self.display.period_ms();
            let wait = if self.on_free_ticks && wall <= n.max(3) as f64 * tick { wall - 0.9 * tick } else { 0.0 };
            let work =
                if n >= 2 { (spread * (1.0 - 1.0 / n as f64) * wall).max(wait) + pair + self.mid_cost() } else { 0.0 };
            // a late in-between is waited for until a tick before the next entry (`worth_waiting`), and a late
            // source frame goes out on the next tick: the arrival jitter needs a reserve only beyond that window
            let window = if self.display.ready() {
                (spread * wall / n.max(1) as f64 - self.least_spacing_ms()).max(0.0)
            } else {
                0.0
            };
            let jitter = if spread < 1.0 { 0.0 } else { (self.source.arrival_late_ms() - window).max(0.0) };
            (work + self.present_cost.value() + jitter).min(max)
        } else {
            // a sliced pair is done that long after its frame, and the factors' first in-between is due (1 - 1/N) of
            // an interval before the frame
            let pair = if wanted > 1 && !exact { pair + (1.0 - 1.0 / n) * wall_pair } else { pair };
            presentation_delay_ms(
                exact,
                wall_pair,
                self.mid_cost() + self.present_cost.value(),
                pair,
                burst_pad,
                floor,
                max,
            )
            .max(first)
        };
        // each ms the delay moves shifts the picture's timeline: 2 ms per frame is a visible hitch, 0.25 is not
        let (rise, fall) = if exact {
            (wall_pair.max(2.0), 2.0)
        } else if self.opts.low_latency {
            // a faster rise chases the uneven start of a motion and holds its first frames back; under 10 fps the
            // delay moves as far a second as at 60 fps, or a slow game waits a minute for it
            let step = if self.source.wall_ms() > REST_INTERVAL_MS { 0.015 * self.source.wall_ms() } else { 0.25 };
            (step, step)
        } else {
            let rise = if burst_pad > 0.0 {
                2.0
            } else if first - self.delay_ms > UNEVEN_DELAY_SHORT_MS {
                UNEVEN_DELAY_RISE_MS
            } else {
                0.25
            };
            (rise, 0.25)
        };
        Some((target, fall, rise))
    }

    fn note_motion(&mut self, now: f64, motion: Option<f64>) {
        if let Some(m) = motion {
            if m < 90.0 {
                self.motion_avg = self.motion_avg * 0.7 + m * 0.3;
            }
        }
        if let Some(m) = motion.filter(|m| *m < 90.0) {
            if self.motion_ceiling_at == f64::NEG_INFINITY {
                self.motion_ceiling = m;
            } else {
                let k = 1.0 - (-(now - self.motion_ceiling_at).max(0.0) / MOTION_CEILING_MS).exp();
                self.motion_ceiling += (m - self.motion_ceiling) * k;
            }
            self.motion_ceiling_at = now;
        }
    }

    /// By the pair's own span (the clock step when its second frame came), not the current step. Back from the current
    /// frame by the step the clock took: a timestamp that jumped ahead of its frame (a clip that loops) moved the clock
    /// by the arrival's step only, and the pair's own slots would land that jump early.
    fn lookahead_start(&self, iv: &SourceInterval) -> f64 {
        iv.sched_t - iv.clock_step.unwrap_or(iv.span_ms) - iv.prev.span_ms + self.delay_ms
    }

    fn plan_exact_interval(&mut self, now: f64, plan: Option<OutputPlan>, iv: &SourceInterval) {
        let Some(plan) = plan else {
            self.factor = 1;
            return;
        };
        let (prev, cur) = (iv.prev, iv.cur);
        let ((mid, pair), present) = (self.judged_costs(), self.present_cost.value());
        let output_hz = self.on_ticks(plan.output_hz.unwrap_or(0.0));
        // video mode: the Stream generates one interval back, (prev2, prev), so the grid plans that one
        let (first, second, start, span, wanted) = if self.opts.lookahead {
            let Some(p2) = self.prev2 else { return };
            (p2, prev, self.lookahead_start(iv), prev.span_ms, interpolates_back(p2, prev, cur))
        } else {
            (prev, cur, iv.start_at, iv.span_ms, cur.interpolate)
        };
        let interpolate = wanted && target_needs_interpolation(1000.0 / iv.wall_pair, output_hz);
        if self.stamped() && self.grid_next_at > 0.0 {
            // each slot shows the moment the delay before it, on the grid's ticks: a grid left behind a rising delay
            // would show a pair's first slots before its second frame can be in
            let step = 1000.0 / output_hz;
            // a source captured on the display's ticks has its frames on the slots: a rounding error is no slot missed
            let behind = start - self.grid_next_at;
            if behind > step * 1e-3 {
                self.grid_next_at += (behind / step - 1e-3).ceil() * step;
            }
            self.grid_phase_ms = (self.grid_next_at - start).max(0.0);
        } else if interpolate {
            self.keep_on_frames(output_hz, start, span, iv.wall_pair);
        }
        let mut grid = plan_source_cadence(self.grid_next_at, self.grid_phase_ms, start, span, output_hz, interpolate);
        self.grid_next_at = grid.next_at;
        self.grid_phase_ms = grid.next_phase_ms;
        let mut too_late = false;
        if self.stamped() {
            // slots a late second frame left in the past are given up: shown late, each would hold every slot after
            // it a tick late for good on a grid at the display's rate
            let planned = !grid.slots.is_empty();
            let ready = now + self.pair_span_ms(self.wanted_slices()) + self.mid_cost() + self.present_cost.value();
            grid.slots.retain(|s| s.at >= if s.kind == Kind::Interpolate { ready } else { now });
            too_late = planned && grid.slots.is_empty();
            // what is dropped while the delay is still short of the pairs says nothing about the GPU
            if too_late && self.delay_target(true, iv.wall_pair).is_some_and(|(ms, ..)| ms > self.delay_ms + 1.0) {
                self.control.exempt_drops(now + self.delay_ms + 2.0 * iv.wall_pair);
            }
        }
        // a delay short of every pair would leave the picture standing, and a host that keeps each frame until it is
        // shown out of frames
        if too_late && self.queue.entries().last().is_none_or(|e| e.due <= now) {
            self.enqueue_source(second, now, false);
        }
        self.schedule_anchors(&grid.slots, first, second);
        self.factor = grid.slots.len().max(1) as u32;
        let end_anchor = self.grid_end_anchor.take().filter(|(id, _)| *id == first.id);
        if grid.overflowed {
            self.enqueue_source(second, start + span, false);
            return;
        }
        if self.opts.lookahead {
            self.grid_end_anchor = grid.slots.last().filter(|s| s.kind == Kind::Current).map(|s| (second.id, s.at));
        }
        let mids: Vec<Slot> = grid.slots.iter().copied().filter(|s| s.kind == Kind::Interpolate).collect();
        if !interpolate || mids.is_empty() {
            return;
        }
        let budget = iv.wall_pair * self.opts.compute_budget;
        // a probe's pairs are the ones that measure the costs this would refuse them by
        let probing = plan.probe && self.probe_pairs > 0;
        let fits = probing || pair_gpu_cost(mids.len() as u32, grid.slots.len() as f64, mid, present, pair) <= budget;
        // a lower plan helps where it still has an in-between an interval. Not with every tick an in-between: the grid
        // is off the frames (`keep_on_frames`), not past its plan; not with `low_latency`: a game's rate wanders, and
        // the held plan rides out those swings
        let lower_helps = pair_gpu_cost(1, 2.0, mid, present, pair) <= budget;
        self.rate.note_fit(fits || mids.len() == grid.slots.len() || !lower_helps || self.opts.low_latency);
        if !fits {
            self.counters.pairs_skipped_gpu += 1;
            let mut anchors = mids.clone();
            plan::fallback_to_anchors(&mut anchors);
            self.schedule_anchors(&anchors, first, second);
            return;
        }
        let mut requests = Vec::new();
        if self.opts.lookahead {
            let real = end_anchor
                .map(|(_, at)| at)
                .or_else(|| grid.slots.iter().find(|s| s.kind == Kind::Previous).map(|s| s.at));
            if let Some(at) = real {
                requests.push(self.request(first.id, second.id, 0.0, at, true, plan.probe));
            }
        }
        for s in &mids {
            requests.push(self.request(first.id, second.id, s.t, s.at, false, plan.probe));
        }
        self.job = Some(Job { requests, first: first.picture, next: 0, probe: probing });
    }

    /// A grid of whole steps per source interval whose slots slipped off the source frames (an uneven step of the
    /// source's clock) has an in-between in every slot, one more than its plan counts on; when that one does not fit
    /// the interval, the phase goes back onto the frames, the picture by half a step at most, instead of every
    /// in-between of the interval being given up. Not where that would take the grid more than a step from its clock:
    /// it would skip a slot to catch up.
    fn keep_on_frames(&mut self, output_hz: f64, start: f64, span: f64, wall_pair: f64) {
        let step = 1000.0 / output_hz;
        let n = (span / step).round();
        let phase = self.grid_phase_ms.rem_euclid(step);
        let whole = n >= 2.0 && (span - n * step).abs() <= ON_FRAME_STEPS * step;
        if self.grid_next_at <= 0.0 || !whole || phase.min(step - phase) <= ON_FRAME_STEPS * step {
            return;
        }
        let on_frames = (self.grid_phase_ms / step).round() * step;
        if (start + on_frames - self.grid_next_at).abs() > step {
            return;
        }
        let ((mid, pair), present) = (self.judged_costs(), self.present_cost.value());
        let budget = wall_pair * self.opts.compute_budget;
        let k = n as u32;
        if pair_gpu_cost(k, n, mid, present, pair) > budget && pair_gpu_cost(k - 1, n, mid, present, pair) <= budget {
            self.grid_phase_ms = on_frames;
        }
    }

    fn fixed_held_factor(&mut self, requested: u32, source_hz: f64, interval_ms: f64) -> u32 {
        let (mid_ms, pair_ms) = self.judged_costs();
        let costs = FixedCosts {
            mid_ms,
            present_ms: self.present_cost.value(),
            pair_ms,
            source_hz,
            unique_interval_ms: self.source.unique_ms(),
            source_interval_ms: interval_ms,
        };
        let fits = |share| fixed_factor_within(requested, share, costs);
        let cap = fits(0.9 * self.budget_scale());
        let n = match self.fixed_n.map(|n| n.min(requested)) {
            Some(held) if cap >= held => held.max(fits(FIXED_RISE_SHARE * self.budget_scale())),
            _ => cap,
        };
        self.fixed_n = Some(n);
        n
    }

    fn plan_factor_interval(&mut self, now: f64, iv: &SourceInterval) {
        let (prev, cur) = (iv.prev, iv.cur);
        let ((mid, pair), present) = (self.judged_costs(), self.present_cost.value());
        let source_hz = self.source.auto_source_hz();
        // `lookahead` plans a pair a source interval after its second frame, which is up by then after a gap longer than
        // the delay: nothing is generated of it (`issue`), so it is no probe
        let past = self.opts.lookahead && self.queue.has_shown(prev.picture);
        let (n, run, probe) = match self.opts.mode {
            RateMode::Auto => {
                let (mut n, runnable) = self.auto_settled_factor(now, source_hz);
                let mut run = runnable || (n > 1 && self.control.gpu_keeping_up(&self.control_opts));
                let mut probe = false;
                if run {
                    self.control.probe_reset(now, &self.control_opts);
                } else if n > 1 && !past && self.control.probe_due(now) {
                    n = 2;
                    run = true;
                    probe = true;
                    self.counters.probes += 1;
                    self.control.probe_fire(now, &self.control_opts);
                }
                (n, run, probe)
            }
            RateMode::Factor(f) => {
                // no more in flight than the queue holds, or each new one evicts the frame about to be shown
                let by_queue = (self.queue.capacity_hz(self.delay_ms) / source_hz.max(1.0)).floor().max(1.0) as u32;
                let n = self.fixed_held_factor(f, source_hz, self.source.wall_ms()).min(by_queue);
                let costs = FixedCosts {
                    mid_ms: mid,
                    present_ms: present,
                    pair_ms: pair,
                    source_hz,
                    unique_interval_ms: self.source.unique_ms(),
                    source_interval_ms: iv.wall_pair,
                };
                let interval = if self.source.ready() { iv.wall_pair } else { self.source.wall_ms() };
                let capacity_hz = self.display.measure().capacity_hz * (1.0 + source::VIDEO_RATE_MATCH_TOLERANCE);
                self.on_free_ticks =
                    self.fills_ticks() && !self.polling() && n as f64 * 1000.0 / interval > capacity_hz;
                if fixed_factor_runs(n, costs) {
                    self.control.probe_reset(now, &self.control_opts);
                    // the first samples of a cold GPU come in high: the pairs after them are generated all the same
                    self.probe_pairs = if self.costs_measured() { 0 } else { PROBE_PAIRS };
                    (n, true, false)
                } else {
                    // nothing generated means no cost sample either: the estimate that refuses it is checked as Auto's
                    let probe_due = !past && now >= self.seeds_until && self.control.probe_due(now);
                    if self.probe_pairs == 0 && n > 1 && probe_due {
                        self.counters.probes += 1;
                        self.control.probe_fire(now, &self.control_opts);
                        self.probe_pairs = PROBE_PAIRS;
                    }
                    if self.probe_pairs > 0 {
                        (2, true, true)
                    } else {
                        (n, false, false)
                    }
                }
            }
            RateMode::DisplayHz | RateMode::Target(_) => unreachable!("exact modes planned above"),
        };
        self.factor = n;
        if run && n > 1 {
            if self.opts.lookahead {
                // the interval before, (prev2, prev); its t 0 slot may be re-timed and replace the queued source
                if let Some(p2) = self.prev2 {
                    if interpolates_back(p2, prev, cur) {
                        let at = self.lookahead_start(iv);
                        let mut requests = vec![self.request(p2.id, prev.id, 0.0, at, true, probe)];
                        let even = |k: u32| (k as f64 / n as f64, at + k as f64 / n as f64 * prev.span_ms);
                        let slots =
                            self.free_ticks(n, iv.prev2_due, iv.prev_due).unwrap_or_else(|| (1..n).map(even).collect());
                        for (t, due) in slots {
                            requests.push(self.request(p2.id, prev.id, t, due, false, probe));
                        }
                        self.job = Some(Job { requests, first: p2.picture, next: 0, probe });
                    }
                }
            } else if let Some(slots) =
                self.free_ticks(n, iv.prev_due, iv.start_at + iv.span_ms).filter(|_| cur.interpolate)
            {
                let requests =
                    slots.into_iter().map(|(t, due)| self.request(prev.id, cur.id, t, due, false, probe)).collect();
                self.job = Some(Job { requests, first: prev.picture, next: 0, probe });
            } else if cur.interpolate {
                // a long interval after a skipped frame has room the steady rate does not: compressing its in-betweens
                // crowds the short ones after it
                let spread = self.spread_for(n, iv.span_ms).max(self.spread_for(n, self.source.wall_ms()));
                let requests = (1..n)
                    .map(|k| {
                        let even = k as f64 / n as f64;
                        let t = if spread < 1.0 { 1.0 - spread * (1.0 - even) } else { even };
                        self.request(prev.id, cur.id, t, iv.start_at + t * iv.span_ms, false, probe)
                    })
                    .collect();
                self.job = Some(Job { requests, first: prev.picture, next: 0, probe });
            }
        }
    }

    /// With `on_free_ticks`, for a pair due at `from` and `to` with fewer ticks between its two frames' ticks than
    /// factor `n` asks for: those ticks, each as the phase that spaces the picture evenly over them and a due time that
    /// falls to it (none where the frames are a tick apart). None for a pair that has room for all `n - 1`.
    fn free_ticks(&self, n: u32, from: f64, to: f64) -> Option<Vec<(f64, f64)>> {
        let last = self.last_tick.filter(|_| self.on_free_ticks)?;
        let period = self.display.period_ms();
        let first = ((from - last) / period).ceil();
        let ticks = ((to - last) / period).ceil() - first;
        if ticks > n.max(3) as f64 {
            return None;
        }
        // due just before its tick: the latest it can be generated
        let at = |k: u32| (k as f64 / ticks, last + (first + k as f64 - 0.1) * period);
        Some((1..n.min(ticks.max(1.0) as u32)).map(at).collect())
    }

    /// `Timestamps::Arrival`: a frame's content time, the arrival of the frame before while the frame times wander (a
    /// game without a limiter starts each frame as the one before is shown), its own while they are even. A tenth a
    /// frame between the two, so the picture's timeline does not jump.
    fn content_pts(&mut self, pts: f64, skipped: u32) -> f64 {
        let before = self.last_given_pts.replace(pts);
        if self.opts.timestamps == Timestamps::Content {
            return pts;
        }
        let wander = self.display.ready() && self.source.uneven(self.display.period_ms());
        self.arrival_share = (self.arrival_share + if wander { 0.1 } else { -0.1 }).clamp(0.0, 1.0);
        // missed frames or a long stand hide the frame before: the timestamp clock takes a usual interval in its place,
        // or the next frame would have this one's moment
        let interval = match before.map(|b| (pts - b) / (f64::from(skipped) + 1.0)) {
            Some(d) if source::plausible_frame_step(d) && (skipped == 0 || self.stamped()) => d,
            Some(d) if d > 0.5 && self.stamped() => self.source.decoded_ms(),
            _ => 0.0,
        };
        pts - self.arrival_share * interval
    }

    fn advance(&mut self, prev: Prev, cur: Prev) {
        self.prev2 = Some(prev);
        self.prev = Some(cur);
    }

    fn schedule_anchors(&mut self, slots: &[Slot], previous: Prev, current: Prev) {
        for s in slots {
            match s.kind {
                Kind::Previous => self.enqueue_source(previous, s.at, false),
                Kind::Current => self.enqueue_source(current, s.at, false),
                Kind::Interpolate => {}
            }
        }
    }
}
