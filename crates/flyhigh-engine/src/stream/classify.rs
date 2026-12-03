//! The pair classifier: is the interval between two source frames motion, a scene cut or a held frame. A tiny
//! compute pass over the two textures (classify.wgsl) and a 40-byte readback; the decision lands asynchronously,
//! before the interval's first mid is due.
use super::IntervalKind;
use crate::gpu::memory::Buffer;
use crate::gpu::readback::Readback;
use crate::Gpu;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Cells sampled per frame.
pub const GRID: (u32, u32) = (48, 27);
/// Readbacks that may be in flight at once (two are, at 120 fps sources); beyond that a pair counts as motion.
const IN_FLIGHT: usize = 3;
/// The kernel's unit: the rgb absolute difference of one cell, 0..765 in 1/255 steps.
const CELL_MAX: f32 = 765.0;
const STATS_BYTES: u64 = 40;
/// The grid and the tiles of the movement search (classify_cells.wgsl, classify_move.wgsl), for each of the two frames.
const CELLS: u64 = 96 * 54;
const TILES: (u32, u32) = (12, 9);
/// Pairs under this mean difference are not prepared for the search (and their brightness drift is not taken); the
/// search itself runs only where it can decide (classify_move.wgsl).
const SEARCH_MEAN: f32 = 0.03;
/// The kernel sums brightness changes in quarter levels.
const LUMA_UNITS: f32 = 4.0;
// A coherent tile must change brightness by at least 32 levels, with enough change across the frame to distinguish
// a flash from a small moving highlight.
const FLASH_LUMA: u32 = 32;
const FLASH_MEAN: f32 = 0.045;
/// A flash leaves tiles that are nowhere in the other frame, and all of the frame gets brighter or all of it darker. A
/// bright shape that moves is found again and darkens what it left. A drift is the share of the change that goes one
/// way, less the share that goes the other, -1 to 1.
const FLASH_LOST: f32 = 0.15;
const FLASH_DRIFT: f32 = 0.9;
/// A fade is a run of such steps in one direction: one that is at most this many times the step before goes on with it.
const FADE_STEP: f32 = 2.0;
/// Two pictures: the share of textured tiles found nowhere in the other frame, plus `CUT_ASTRAY` times the share that
/// moves unlike every neighbour, plus `CUT_RISE` times how far the change stands out of the moving pairs before it (the
/// logarithm of the ratio of the means, `RISE_MIN` to `RISE_MAX`), reaches `CUT_SCORE`. Flat tiles are left out: a
/// black background is found anywhere in another black background, and a cut between two figures on black counted as
/// one picture. Speed lines, debris and effects drawn anew in every frame lose and scatter tiles as well, but all
/// through a shot, so the pair does not stand out of the ones before it; a cut does. Weighed on a 24-minute episode
/// labelled by eye (524 cuts, 884 pairs of fast motion inside one shot).
const CUT_ASTRAY: f32 = 2.0;
const CUT_RISE: f32 = 0.2;
const CUT_SCORE: f32 = 1.55;
const RISE_MIN: f32 = -1.0;
const RISE_MAX: f32 = 3.0;
/// The moving pairs before: the last three that are not a repeated frame; a still shot before a cut counts as this much
/// motion at least.
const RISE_MOVING: f32 = 0.0033;
const RISE_FLOOR: f32 = 0.01;
/// Effects redrawn in every frame (lightning, fire, smears) look like a cut in one pair out of two or three, all through
/// one shot; shown as drawn, those pairs turn the shot into a judder between the full rate and the drawn one. Once this
/// many separate runs of such pairs (a flash and the frame after it are one) fall in the last `BURST_PAIRS` pairs, the
/// shot is such a burst: only a pair that keeps almost nothing of the frame before (`CUT_LOST_SURE`) is still a cut. On
/// four 24-minute episodes of two series, sampled by eye, the pairs a burst smooths were mostly redrawn effects; the
/// few real cuts among them need `nearest_source` to step cleanly.
const BURST_PAIRS: u32 = 8;
const BURST_SUDDEN: u32 = 2;
const CUT_LOST_SURE: f32 = 0.85;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ClassifyParams {
    gw: u32,
    gh: u32,
    /// Sums of cell differences: from `floor` the frames are averaged for the search and the brightness drift taken,
    /// from `cut`, or from `flash` with a tile step of `luma`, the search runs.
    floor: u32,
    cut: u32,
    flash: u32,
    luma: u32,
    _a: u32,
    _b: u32,
}

/// Where motion ends and a cut or a hold begins, in mean per-channel difference (0..1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// A pair whose mean difference is above this is tested for a scene cut; None = never.
    pub cut_mean: Option<f32>,
    /// A pair whose mean difference is below this and whose largest cell is below `hold_max` is a held frame.
    pub hold_mean: Option<f32>,
    pub hold_max: f32,
    /// The first change after a held frame is not interpolated (see `Classification::after_hold`).
    pub step_after_hold: bool,
    /// Sudden pairs close together are a burst whose pairs are motion (`BURST_PAIRS`); counted in pairs and tuned on
    /// 24 fps video, so off for realtime capture, and off without nearest source: the real cuts it lets through are
    /// ghosts as a blend.
    pub burst: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Classification {
    pub kind: IntervalKind,
    /// Mean per-channel absolute difference, 0..1.
    pub mean: f32,
    /// The most different cell, 0..1.
    pub max: f32,
    /// Both frames identical (a black or frozen source, or a protected one the capture could not read).
    pub black: bool,
    /// The statistic the Pacer's motion-adaptive ceiling expects: the mean cell difference in 0..765 units.
    pub motion: f64,
    /// The share of the pair's textured tiles found nowhere in the other frame, 0..1.
    #[serde(default)]
    pub lost: f32,
    /// The share of the pair's textured tiles that changed and moved unlike every neighbour, 0..1.
    #[serde(default)]
    pub astray: f32,
    /// The share of the pair's tiles that have a texture to be found by, 0..1.
    #[serde(default)]
    pub textured: f32,
    /// The movement search found a cut or a flash, whether or not a burst kept it as motion.
    #[serde(default)]
    pub sudden: bool,
}

/// What the movement search found in a pair (classify_move.wgsl, classify_sum.wgsl).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Movement {
    /// Shares of all the tiles: found nowhere in the other frame, and changed and moved unlike every neighbour.
    pub lost: f32,
    pub astray: f32,
    /// The share of the tiles that have a texture, and the same two shares among those.
    pub textured: f32,
    pub lost_textured: f32,
    pub astray_textured: f32,
    /// The strongest one-direction brightness step of a tile, 0..255.
    pub tile_luma: u32,
    /// The brightness the frame gained and lost, in mean levels.
    pub gained: f32,
    pub darkened: f32,
}

impl Movement {
    fn from_stats(s: &[u32]) -> Movement {
        let tiles = (2 * TILES.0 * TILES.1) as f32;
        let levels = LUMA_UNITS * CELLS as f32;
        let textured = (s[7] as f32).max(1.0);
        Movement {
            lost: s[3] as f32 / tiles,
            astray: s[4] as f32 / tiles,
            textured: s[7] as f32 / tiles,
            lost_textured: s[8] as f32 / textured,
            astray_textured: s[9] as f32 / textured,
            tile_luma: s[2],
            gained: s[5] as f32 / levels,
            darkened: s[6] as f32 / levels,
        }
    }

    /// How unlike one picture the two frames are (`CUT_SCORE`), for a pair of mean difference `mean` after `before`.
    fn unrelated(&self, mean: f32, before: &Before) -> f32 {
        let moving = before.moving.into_iter().fold(RISE_FLOOR, f32::max);
        let rise = (mean.max(f32::MIN_POSITIVE) / moving).ln().clamp(RISE_MIN, RISE_MAX);
        self.lost_textured + CUT_ASTRAY * self.astray_textured + CUT_RISE * rise
    }

    /// How far the change goes one way: 1 the frame only gets brighter, -1 only darker.
    fn drift(&self) -> f32 {
        (self.gained - self.darkened) / (self.gained + self.darkened).max(f32::MIN_POSITIVE)
    }
}

/// The pairs before the one to decide, as their readbacks landed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Before {
    /// The mean difference of the last pairs that were not a repeated frame.
    moving: [f32; 3],
    drift: f32,
    mean: f32,
    /// One bit per pair, newest lowest: the movement search found a cut or a flash.
    sudden: u32,
}

impl Before {
    /// What the pair that was decided as `c` leaves for the next one.
    pub fn then(mut self, c: &Classification, m: &Movement) -> Before {
        if c.mean >= RISE_MOVING {
            self.moving = [self.moving[1], self.moving[2], c.mean];
        }
        self.sudden = ((self.sudden << 1) | u32::from(c.sudden)) & ((1 << BURST_PAIRS) - 1);
        let searched = c.mean >= SEARCH_MEAN;
        (self.drift, self.mean) = if searched { (m.drift(), c.mean) } else { (0.0, 0.0) };
        self
    }
}

impl Classification {
    /// From the kernel's sums: `sum` and `max` in cell units (0..765), over `cells` cells.
    pub fn from_stats(sum: u32, max: u32, cells: u32, th: &Thresholds) -> Classification {
        let mean = sum as f32 / cells.max(1) as f32 / CELL_MAX;
        let max = max as f32 / CELL_MAX;
        let kind = match th.cut_mean {
            Some(c) if mean > c => IntervalKind::Cut,
            _ => match th.hold_mean {
                Some(h) if mean < h && max < th.hold_max => IntervalKind::Hold,
                _ => IntervalKind::Motion,
            },
        };
        let motion = mean as f64 * CELL_MAX as f64;
        Classification {
            kind,
            mean,
            max,
            black: max == 0.0,
            motion,
            lost: 0.0,
            astray: 0.0,
            textured: 0.0,
            sudden: false,
        }
    }

    /// The same pair once it is known whether the pair before it was a held frame. A change that follows a held frame
    /// is animation drawn on twos or threes (a mouth, a blink, a character against a still background), not motion:
    /// its in-betweens morphed one drawing into the next within one frame time and then stood still for two, four
    /// generated frames in 41 ms and none for 83, which read as a smeared mouth and as a rate jumping between 24 and
    /// 120. Such a pair is shown as it is drawn (a cut for the scheduler: no in-betweens, a new frame). Motion that
    /// goes on from frame to frame is interpolated as ever, from its second pair.
    pub fn after_hold(mut self, held_before: bool, th: &Thresholds) -> Classification {
        if th.step_after_hold && held_before && self.kind == IntervalKind::Motion {
            self.kind = IntervalKind::Cut;
        }
        self
    }

    /// The same pair once the movement search is in. How much two frames differ does not tell a cut or a flash from
    /// fast motion: a shape thrown across the screen, a blade or a pan differs as much from frame to frame. What moves
    /// is found again somewhere in the other frame, together with its neighbourhood; an unrelated picture is not.
    pub fn with_movement(mut self, m: &Movement, before: &Before, th: &Thresholds) -> Classification {
        (self.lost, self.astray, self.textured) = (m.lost_textured, m.astray_textured, m.textured);
        if th.cut_mean.is_none() || self.kind == IntervalKind::Hold {
            return self;
        }
        let cut = self.kind == IntervalKind::Cut && m.unrelated(self.mean, before) >= CUT_SCORE;
        let drift = m.drift();
        let flash =
            self.mean >= FLASH_MEAN && m.tile_luma >= FLASH_LUMA && m.lost >= FLASH_LOST && drift.abs() >= FLASH_DRIFT;
        let fading = drift.abs() >= FLASH_DRIFT
            && drift * before.drift >= FLASH_DRIFT * FLASH_DRIFT
            && self.mean <= FADE_STEP * before.mean;
        self.sudden = (cut || flash) && !fading;
        let runs = before.sudden & !(before.sudden >> 1);
        let burst = th.burst && runs.count_ones() >= BURST_SUDDEN;
        let kept = self.sudden && (!burst || m.lost >= CUT_LOST_SURE);
        self.kind = if kept { IntervalKind::Cut } else { IntervalKind::Motion };
        self
    }
}

pub struct Classifier {
    sampler: wgpu::Sampler,
    stats: Buffer,
    cells: Buffer,
    tiles: Buffer,
    params: Buffer,
    stages: Vec<(Rc<Buffer>, Rc<Cell<bool>>)>,
    /// Per pair of slots: the grid pass and the cells pass, which read the two textures.
    bind_groups: HashMap<(usize, usize), [wgpu::BindGroup; 2]>,
    /// The search and its sum, which read buffers only.
    search: Option<[wgpu::BindGroup; 2]>,
    thresholds: Thresholds,
    before: Rc<Cell<Before>>,
    last_held: Rc<Cell<bool>>,
    /// Whether the pair that ends at an input slot was a held frame, as its readback landed.
    held: Rc<RefCell<HashMap<usize, bool>>>,
    /// Slots whose current frame a classification was begun for.
    classified: HashSet<usize>,
}

impl Classifier {
    pub fn new(gpu: &Gpu, thresholds: Thresholds) -> Classifier {
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("fh_classify"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let stats = gpu.buffer(&wgpu::BufferDescriptor {
            label: Some("fh_classify_stats"),
            size: STATS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sum = |mean: f32| (mean * CELL_MAX * (GRID.0 * GRID.1) as f32) as u32;
        let cut = thresholds.cut_mean;
        let params = gpu.buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("fh_classify_params"),
            contents: bytemuck::bytes_of(&ClassifyParams {
                gw: GRID.0,
                gh: GRID.1,
                // a cut threshold under the search's own floor still gets its search
                floor: sum(cut.map_or(SEARCH_MEAN, |c| c.min(SEARCH_MEAN))),
                cut: cut.map_or(u32::MAX, sum),
                flash: cut.map_or(u32::MAX, |_| sum(FLASH_MEAN)),
                luma: FLASH_LUMA,
                _a: 0,
                _b: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let storage = |label, size| {
            gpu.buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let cells = storage("fh_classify_cells", 2 * CELLS * 4);
        let tiles = storage("fh_classify_tiles", 2 * (TILES.0 * TILES.1) as u64 * 4);
        let stages = (0..IN_FLIGHT)
            .map(|_| {
                let b = gpu.buffer(&wgpu::BufferDescriptor {
                    label: Some("fh_classify_stage"),
                    size: STATS_BYTES,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                (Rc::new(b), Rc::new(Cell::new(false)))
            })
            .collect();
        Classifier {
            sampler,
            stats,
            cells,
            tiles,
            params,
            stages,
            bind_groups: HashMap::new(),
            search: None,
            thresholds,
            before: Rc::new(Cell::new(Before::default())),
            last_held: Rc::new(Cell::new(false)),
            held: Rc::new(RefCell::new(HashMap::new())),
            classified: HashSet::new(),
        }
    }

    pub fn thresholds(&self) -> &Thresholds {
        &self.thresholds
    }

    /// Submits the classification of the pair (`a`, `b`) (slot index and view each). None when every readback is
    /// still in flight: the pair then counts as ordinary motion.
    pub fn begin(
        &mut self,
        gpu: &Gpu,
        a: (usize, &wgpu::TextureView),
        b: (usize, &wgpu::TextureView),
    ) -> Option<Readback<Classification>> {
        let (stage, busy) = self.stages.iter().find(|(_, busy)| !busy.get()).map(|(s, b)| (s.clone(), b.clone()))?;
        busy.set(true);
        let pipes = ["classify", "classify_cells", "classify_move", "classify_sum"].map(|k| gpu.pipeline(k));
        let group = |pipe: &wgpu::ComputePipeline, resources: &[wgpu::BindingResource]| {
            let entries: Vec<_> = resources
                .iter()
                .enumerate()
                .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
                .collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fh_classify"),
                layout: &pipe.get_bind_group_layout(0),
                entries: &entries,
            })
        };
        let (stats, cells) = (self.stats.as_entire_binding(), self.cells.as_entire_binding());
        let (tiles, params) = (self.tiles.as_entire_binding(), self.params.as_entire_binding());
        let pair = self.bind_groups.entry((a.0, b.0)).or_insert_with(|| {
            let [va, vb] = [a.1, b.1].map(wgpu::BindingResource::TextureView);
            let sampler = wgpu::BindingResource::Sampler(&self.sampler);
            [
                group(&pipes[0], &[va.clone(), vb.clone(), sampler.clone(), stats.clone(), params.clone()]),
                group(&pipes[1], &[va, vb, sampler, stats.clone(), cells.clone(), params.clone()]),
            ]
        });
        let search = self.search.get_or_insert_with(|| {
            [
                group(&pipes[2], &[stats.clone(), cells.clone(), tiles.clone(), params.clone()]),
                group(&pipes[3], &[stats.clone(), tiles.clone(), params.clone()]),
            ]
        });
        // one stats buffer serves overlapping classifications: the zeroing, the dispatch and the copy out are
        // queue-ordered per submit
        gpu.queue.write_buffer(&self.stats, 0, &[0u8; STATS_BYTES as usize]);
        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("fh_classify") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            let groups = [&pair[0], &pair[1], &search[0], &search[1]];
            let sizes = [
                (GRID.0.div_ceil(8), GRID.1.div_ceil(9), 1),
                (12, 9, 1),
                (TILES.0, TILES.1, 2),
                ((2 * TILES.0 * TILES.1).div_ceil(64), 1, 1),
            ];
            for ((pipe, group), (x, y, z)) in pipes.iter().zip(groups).zip(sizes) {
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, group, &[]);
                pass.dispatch_workgroups(x, y, z);
            }
        }
        enc.copy_buffer_to_buffer(&self.stats, 0, &stage, 0, STATS_BYTES);
        gpu.queue.submit(Some(enc.finish()));
        let th = self.thresholds;
        let cells = GRID.0 * GRID.1;
        let before = self.before.clone();
        let last_held = self.last_held.clone();
        let (held_by_slot, slot) = (self.held.clone(), b.0);
        held_by_slot.borrow_mut().remove(&slot);
        self.classified.insert(slot);
        Some(Readback::tracked(
            &stage,
            Box::new(move |d: &[u8]| {
                let s: &[u32] = bytemuck::cast_slice(&d[..STATS_BYTES as usize]);
                let m = Movement::from_stats(s);
                let c = Classification::from_stats(s[0], s[1], cells, &th).with_movement(&m, &before.get(), &th);
                before.set(before.get().then(&c, &m));
                let held = c.kind == IntervalKind::Hold;
                let c = c.after_hold(last_held.get(), &th);
                last_held.set(held);
                held_by_slot.borrow_mut().insert(slot, held);
                c
            }),
            Some(Box::new(move || busy.set(false))),
        ))
    }

    /// The input textures were recreated: the cached bind groups refer to the old ones.
    pub fn forget_textures(&mut self) {
        self.bind_groups.clear();
    }

    /// A seek or a new source: the pair before the next one is no longer the one this saw.
    pub fn forget_history(&self) {
        self.last_held.set(false);
        self.before.set(Before::default());
        self.held.borrow_mut().clear();
    }

    /// A new frame was pushed into `slot`. Without a classification of its pair (the host did not ask, or every
    /// readback was in flight) what the slot's earlier frame was no longer holds.
    pub fn pushed(&mut self, slot: usize) {
        if !self.classified.remove(&slot) {
            self.held.borrow_mut().remove(&slot);
        }
    }

    /// Whether the pair that ends at input slot `slot` was classified as a held frame.
    pub fn held(&self, slot: usize) -> bool {
        self.held.borrow().get(&slot).copied().unwrap_or(false)
    }
}
