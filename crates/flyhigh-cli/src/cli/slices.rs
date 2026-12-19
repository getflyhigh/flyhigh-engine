//! A host's display loop on the real clock, with and without pair slices: source frames through the Pacer into a
//! Stream, a present (a copy into a canvas texture) on every display tick, and when each present's GPU work completes.
use super::{model_dir, parse_size};
use anyhow::Result;
use flyhigh_engine::pacer::{Frame, IntervalKind, Pacer, PacerOptions, RateMode, Request, SourceFrame, Stage};
use flyhigh_engine::stream::{Generated, Stream, StreamOptions};
use flyhigh_engine::{Engine, Gpu, Internal, Model, PreciseMotion, SessionOptions, TimedRun};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    /// frame width
    pub w: u32,
    /// frame height
    pub h: u32,
    /// internal network size as WxH (default the 1080 rung, 1920x1088)
    #[arg(long, value_parser = parse_size)]
    pub internal: Option<(u32, u32)>,
    /// precise motion on the internal size
    #[arg(long)]
    pub precise: bool,
    /// display tick in ms
    #[arg(long, default_value_t = 1000.0 / 240.0)]
    pub tick: f64,
    /// source frames a second
    #[arg(long, default_value_t = 24.0)]
    pub fps: f64,
    /// seconds a run, the first 3 not counted
    #[arg(long, default_value_t = 15.0)]
    pub seconds: f64,
    /// a fixed factor instead of the display's rate
    #[arg(long)]
    pub factor: Option<u32>,
    /// the runs, in order: whole, sliced
    #[arg(long, default_value = "whole,sliced")]
    pub runs: String,
}

const SKIP_MS: f64 = 3000.0;
const COST_EVERY: u64 = 10;
const OUTPUT_HOLD_MS: f64 = 250.0;

type Cost = (Stage, Pin<Box<dyn Future<Output = f64>>>);
/// Per present: when it was submitted and when its GPU work was done (host ms).
type Presents = Arc<Mutex<Vec<(f64, Option<f64>)>>>;

fn frame(w: u32, h: u32, dx: f32) -> Vec<u8> {
    let mut v = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let o = ((y * w + x) * 4) as usize;
            let u = (x as f32 - dx) * 0.05;
            v[o] = (128.0 + 100.0 * u.sin()) as u8;
            v[o + 1] = (128.0 + 90.0 * (u * 0.7 + y as f32 * 0.03).cos()) as u8;
            v[o + 2] = (128.0 + 80.0 * (y as f32 * 0.04 + u * 0.2).sin()) as u8;
            v[o + 3] = 255;
        }
    }
    v
}

struct Host<'a> {
    gpu: &'a Gpu,
    stream: Stream,
    pacer: Pacer,
    sliced: bool,
    t0: Instant,
    canvas: wgpu::Texture,
    outputs: Vec<(Option<u32>, f64)>,
    costs: Vec<Cost>,
    pushes: u64,
    mids: u64,
    presents: Presents,
}

impl Host<'_> {
    fn now(&self) -> f64 {
        self.t0.elapsed().as_secs_f64() * 1e3
    }

    fn timed(&mut self, stage: Stage, run: Option<TimedRun>) {
        if let Some(run) = run {
            self.costs.push((stage, Box::pin(run.finish())));
        }
    }

    fn take_costs(&mut self) {
        let now = self.now();
        let mut cx = Context::from_waker(Waker::noop());
        let mut i = 0;
        while i < self.costs.len() {
            if let Poll::Ready(ms) = self.costs[i].1.as_mut().poll(&mut cx) {
                let (stage, _) = self.costs.swap_remove(i);
                if ms.is_finite() {
                    self.pacer.cost_sample(now, stage, ms);
                }
            } else {
                i += 1;
            }
        }
    }

    fn generate(&mut self, requests: Vec<Request>) -> Result<()> {
        for r in requests {
            let now = self.now();
            let Some(out) = self.outputs.iter().position(|o| o.1 <= now) else {
                self.pacer.skipped(r.id);
                continue;
            };
            self.outputs[out] = (None, now.max(r.due_ms) + OUTPUT_HOLD_MS);
            self.mids += 1;
            let written = if self.mids.is_multiple_of(COST_EVERY) {
                let (g, run) = self.stream.generate_timed(self.gpu, r.t, out)?;
                self.timed(Stage::Mid, run);
                g
            } else {
                self.stream.generate(self.gpu, r.t, out)?
            };
            if written == Generated::Written {
                self.outputs[out].0 = Some(r.id as u32);
                self.pacer.generated(now, r.id, Frame::Output(r.id as u32));
            } else {
                self.outputs[out].1 = 0.0;
                self.pacer.skipped(r.id);
            }
        }
        Ok(())
    }

    fn source(&mut self, slot: usize, pts: f64) -> Result<()> {
        let now = self.now();
        let frame = SourceFrame { id: slot as u32, pts_ms: pts, kind: IntervalKind::Motion, motion: None, skipped: 0 };
        let flush = self.pacer.source_frame(now, frame);
        self.generate(flush)?;
        self.stream.set_pair_slices(if self.sliced { self.pacer.pair_slices() } else { 1 });
        self.pushes += 1;
        if self.pushes.is_multiple_of(COST_EVERY) {
            let (_, run) = self.stream.push_timed(self.gpu, slot, pts)?;
            self.timed(Stage::Pair, run);
        } else if self.pacer.wants_pair() {
            self.stream.push(self.gpu, slot, pts)?;
        } else {
            self.stream.push_idle(self.gpu, slot, pts)?;
        }
        Ok(())
    }

    fn tick(&mut self, last_source: usize) -> Result<()> {
        let now = self.now();
        let tick = self.pacer.display_tick(now);
        if let Some(p) = tick.present {
            let src = match p.frame {
                Frame::Source(id) => self.stream.input_texture(id as usize),
                Frame::Output(token) => match self.outputs.iter().position(|o| o.0 == Some(token)) {
                    Some(out) => {
                        self.outputs[out] = (None, 0.0);
                        self.stream.output_texture(out)
                    }
                    None => self.stream.input_texture(last_source),
                },
            };
            let mut enc = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            enc.copy_texture_to_texture(src.as_image_copy(), self.canvas.as_image_copy(), src.size());
            self.gpu.queue.submit(Some(enc.finish()));
            let (presents, t0) = (self.presents.clone(), self.t0);
            let index = {
                let mut p = presents.lock().unwrap();
                p.push((self.now(), None));
                p.len() - 1
            };
            self.gpu.queue.on_submitted_work_done(move || {
                presents.lock().unwrap()[index].1 = Some(t0.elapsed().as_secs_f64() * 1e3);
            });
        }
        let mut requests = tick.generate;
        if self.sliced && self.stream.slices_left() > 0 && self.stream.slice() == 0 {
            requests.extend(self.pacer.pair_ready(self.now()));
        }
        self.generate(requests)
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn run_one(cmd: &Args, engine: &Engine, model: &Model, frames: &[wgpu::Texture], sliced: bool) -> Result<()> {
    let gpu = engine.gpu();
    let (iw, ih) = cmd.internal.unwrap_or((1920, 1088));
    let session = SessionOptions {
        internal: Internal::Size(iw, ih),
        k: 1,
        fast_render: true,
        linear_t: true,
        nearest_source: true,
        precise_motion: if cmd.precise { PreciseMotion::On } else { PreciseMotion::Off },
        ..SessionOptions::new(cmd.w, cmd.h)
    };
    let opts = StreamOptions { scene_cut: None, inputs: 12, outputs: 8, ..Default::default() };
    let mut stream = Stream::open(engine, model, &session, &opts)?;
    stream.warm_up(gpu)?;
    gpu.wait();
    let pacer = Pacer::new(&PacerOptions {
        mode: cmd.factor.map_or(RateMode::DisplayHz, RateMode::Factor),
        mid_cost_seed_ms: 1.0,
        slice_pair: sliced,
        ..PacerOptions::default()
    })
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let canvas = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("canvas"),
        size: wgpu::Extent3d { width: cmd.w, height: cmd.h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let mut host = Host {
        gpu,
        stream,
        pacer,
        sliced,
        t0: Instant::now(),
        canvas,
        outputs: vec![(None, 0.0); 8],
        costs: Vec::new(),
        pushes: 0,
        mids: 0,
        presents: Arc::new(Mutex::new(Vec::new())),
    };
    let interval = 1000.0 / cmd.fps;
    let (mut next_tick, mut next_source, mut n) = (cmd.tick, 0.5 * cmd.tick, 0usize);
    let mut recent: Vec<usize> = Vec::new();
    let mut last_source = 0;
    while host.now() < cmd.seconds * 1e3 {
        while host.now() < next_tick.min(next_source) {
            let _ = gpu.device.poll(wgpu::PollType::Poll);
            host.take_costs();
        }
        if host.now() >= next_source {
            next_source += interval;
            let Some(slot) = host.stream.next_input(|s| recent.contains(&s)) else { continue };
            // a copy on the GPU, as a browser's from its decoder: a CPU upload would hold the loop up for milliseconds
            let src = &frames[n % frames.len()];
            let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            enc.copy_texture_to_texture(
                src.as_image_copy(),
                host.stream.input_texture(slot).as_image_copy(),
                src.size(),
            );
            gpu.queue.submit(Some(enc.finish()));
            host.source(slot, n as f64 * interval)?;
            n += 1;
            last_source = slot;
            recent.push(slot);
            let history = (host.pacer.delay_ms() / interval).ceil() as usize + 3;
            while recent.len() > history {
                recent.remove(0);
            }
        }
        if host.now() >= next_tick {
            next_tick += cmd.tick;
            host.tick(last_source)?;
        }
    }
    let _ = gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
    let presents = host.presents.lock().unwrap().clone();
    let mut late: Vec<f64> =
        presents.iter().filter(|p| p.0 >= SKIP_MS).filter_map(|(at, done)| done.map(|d| d - at)).collect();
    late.sort_by(f64::total_cmp);
    let secs = (cmd.seconds * 1e3 - SKIP_MS) / 1e3;
    let share = |over: f64| 100.0 * late.iter().filter(|&&l| l > over).count() as f64 / late.len().max(1) as f64;
    let r = host.pacer.report();
    let c = &r.counters;
    println!(
        "{:<6} display {:>5.1} Hz{} | pair {:>5.2} ms mid {:>4.2} slices {:>2} delay {:>5.1} | presents {:>5.1}/s, GPU done after p50 {:.2} \
         p95 {:.2} p99 {:.2} max {:.2} ms, over half a tick {:>4.1} %, over a tick {:>4.1} % | fallbacks {} waits {} \
         drops {} | pairs sliced {}",
        if sliced { "sliced" } else { "whole" },
        r.display.display_hz,
        if r.display_ready { "" } else { " (not measured)" },
        r.pair_cost_ms,
        r.mid_cost_ms,
        r.pair_slices,
        r.delay_ms,
        late.len() as f64 / secs,
        percentile(&late, 0.5),
        percentile(&late, 0.95),
        percentile(&late, 0.99),
        late.last().copied().unwrap_or(f64::NAN),
        share(0.5 * cmd.tick),
        share(cmd.tick),
        c.late_fallbacks,
        c.late_waits,
        c.drops,
        host.stream.report().counters.pairs_sliced
    );
    Ok(())
}

pub fn run(cmd: Args) -> Result<()> {
    let gpu = Gpu::new()?;
    let engine = Engine::from_shared(std::rc::Rc::new(gpu));
    let model = Model::from_dir(&model_dir())?;
    let frames: Vec<wgpu::Texture> = (0..6)
        .map(|i| {
            let t = engine.gpu().input_texture_l(cmd.w, cmd.h, "frame");
            engine.gpu().queue.write_texture(
                t.as_image_copy(),
                &frame(cmd.w, cmd.h, 6.0 * i as f32),
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(cmd.w * 4), rows_per_image: None },
                t.size(),
            );
            t
        })
        .collect();
    println!(
        "slices {}x{} internal {:?} precise {} ({}): tick {:.3} ms, {} fps, {}",
        cmd.w,
        cmd.h,
        cmd.internal.unwrap_or((1920, 1088)),
        cmd.precise,
        engine.gpu().name,
        cmd.tick,
        cmd.fps,
        cmd.factor.map_or("the display's rate".to_string(), |f| format!("x{f}"))
    );
    for run in cmd.runs.split(',') {
        run_one(&cmd, &engine, &model, &frames, run.trim() == "sliced")?;
    }
    Ok(())
}
