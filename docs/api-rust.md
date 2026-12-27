# Rust API

The crate is `flyhigh-engine` (`crates/flyhigh-engine/`). The public API has four layers: the Core
(`Engine`, `Model`, `Session`: two frames in, one frame at phase `t` out), the Stream (frames with timestamps in,
intervals out), the Pacer (what to present on this display tick and what to generate for the coming ones) and the
hosts' own glue. Enter at the level you need. All options and their defaults: [options.md](options.md).

## Core: `Engine`, `Model`, `Session`

```rust
use flyhigh_engine::{Engine, EngineOptions, Model, Session, SessionOptions};

let engine = Engine::new(&EngineOptions::default())?;          // the device, once
let model = Model::from_dir(std::path::Path::new("models"))?;  // weights and graph, CPU data
let mut s = Session::new(&engine, &model, &SessionOptions::new(1920, 1080))?;   // the plans for one size

let (a, b) = (s.add_input(), s.add_input());                  // rgba8 textures the session owns
let out = s.add_output();
s.write_rgba(a, &frame0)?;                                    // or write into s.input_texture(a) yourself
s.write_rgba(b, &frame1)?;
s.pair(a, b)?;                                                // the motion of the interval: the expensive half
s.mid(0.5, out)?;                                             // phase 0.5 into the output slot: the cheap half
let rgba = s.read_rgba(out)?.block(engine.gpu())?;            // or present s.output_texture(out)
```

- `Engine::new(&EngineOptions)` creates a device (adapter, features, limits per the options);
  `Engine::with_device(instance, adapter, device, queue, &EngineOptions)` runs the engine on a device the application
  already has and never reconfigures it (shader-f16 or the f32 path, cooperative matrices and timestamp queries when
  the device was created with them). `engine.info()` names the device, its kernel class (`tc-f16`,
  `portable-f16`, `portable-f32`) and, on DX12, the HLSL compiler wgpu loaded (`shader_compiler`: `dxc`, or `fxc`
  without `dxcompiler.dll`, see `EngineOptions::dxc_path`); `engine.report()` counts compiled kernels, autotune
  entries, cumulative `tensor_bytes`, and live and peak GPU allocation bytes in
  [`memory`](../ARCHITECTURE.md#options-and-reports). Kernel-level tensor buffers use
  `gpu::memory::Buffer`, which dereferences to `wgpu::Buffer` for queue operations.
  `engine.gpu()` is the wgpu context for the host's own surfaces and copies. `engine.info().adapter` is the adapter
  the device is on (`AdapterEntry`: its selector, name, backend, type, ids, LUID on Windows, Vulkan `deviceUUID`) and
  `skipped` the adapters tried before it that made no device, with why; `adapter_order(&opts)` lists the adapters
  `Engine::new(&opts)` would try, in that order, and `EngineOptions::adapter` takes an entry's `selector`
  (`luid:...`, `uuid:...`). `engine.lost()` says why the device is lost, None while it works: then drop everything
  made on it and the engine and create a new one. `flyhigh_engine::VERSION` is the release.
- `Model::from_dir(dir)` / `Model::from_bytes(graph, manifest, weights)` load and validate a checkpoint
  (`model.info()`: name, training step, graph size, render sampler, format version). Several models may live beside
  one engine.
- `SessionOptions::new(w, h)` is the defaults; fields: `internal` (`Auto`: the 480-line rung above 960 px, lines on
  the short side; `Frame`; `Size(w, h)`), `k` (0 auto, 1 to 3), `repair` (0 to 2), `render` (`Model`, `Bilinear`,
  `Bicubic`),
  `static_protection` (`Some(StaticProtection { frames, tolerance, cell, anchor })`, `anchor`: `Anchor::Auto` (all of
  FH_Anchor under the auto settings, given up before a smaller network; the dense contours with fixed settings), `Hold`,
  `Contours`, `Off`), `fast_render`, `linear_t`, `keep_maps`, `protection_mask`, `nearest_source`, `precise_motion`
  (`Off`, `On`, `Auto`) with `precise_budget_ms` / `source_fps` / `factor` / `precise_iterations`, `refine`, `tune`, and
  for realtime `blend` (`Blend::FhV1`, `Decisive`, `Soft`), `pin` and `contrail` (`Contrail::Auto`, `Mouse`, `On`,
  `Off`; FlyHighFG and a Core `Session` ignore it, a `Stream` or a `Generator` runs it). FH_V1 and FH_Pin need
  `fast_render`; FH_Crosswind (`crosswind`) and FH_Vernier (`vernier`), off by default, need `fast_render` and
  `linear_t`. `frames` (`Frames { format, encoding, sdr_white, headroom }`; `FrameFormat::Rgba8`, `Rgba16Float`,
  `Rgb10a2`; `Encoding::Srgb`, `Linear`, `Pq`) takes HDR frames in and gives them out
  ([integration](integration.md#hdr-frames)); slots, `write_rgba` and `read_rgba` then carry the format's texels,
  `report().frames` says what runs. `validate()` names the field and the reason; `Session::new` validates.
- `Session`: `add_input` / `add_output`, `input_texture` / `output_texture` (and views), `write_rgba`, `write_mask`
  (the protection mask of `protection_mask`, one byte per pixel), `read_rgba`
  (a `Readback<Vec<u8>>`: native `block(gpu)`, browser `finish().await`), `pair(a, b)`, `mid(t, out)`,
  `generate(a, b, t, out)`, `pair_timed` / `mid_timed` (GPU ms from timestamp queries), `warm_up` (compile every
  kernel before the first real frame), `report()` (its `dropped`, as the stream's, lists the options that were on and are
  left out, with what each needs: `Dropped { option, needs }`). For a host that keeps its frames in its own ring, `pair_views` /
  `mid_views` take `(id, &TextureView)` pairs; the view behind an id must never change. `add_input_texture(texture)`
  makes a texture the host owns an input slot (the frame size, rgba8 or bgra8, sampleable; HDR frames the session's
  format); on Windows `interop::d3d11_shared_texture(&engine, handle, &SharedTexture::rgba8(w, h))` (HDR frames:
  `SharedTexture { width, height, format }`) imports a D3D11 shared texture into
  the Vulkan device without a copy for exactly that. A host on its own Vulkan device (Windows, Linux) hands frames over
  through `vulkan_interop`: exported buffers (`import_buffer`) and timeline semaphores (`import_semaphore`), with
  `copy_in` into an input slot after a wait and `copy_out` from an output slot before a signal
  ([C API](api-c.md#vulkan-interop)). The three imports are `unsafe`: the engine cannot check that a raw handle names
  what the host says it does.

## Stream

```rust
use flyhigh_engine::stream::{Stream, StreamOptions, Mode, Generated};

let mut stream = Stream::open(&engine, &model, &SessionOptions::new(w, h), &StreamOptions::default())?;
// per source frame, with its timestamp (media or capture time, milliseconds):
let slot = stream.next_input(|s| still_shown(s)).unwrap();      // the ring slot to write the frame into
write(stream.input_texture(slot));
let kind = stream.classify(engine.gpu(), previous, slot).map(|r| r.block(engine.gpu()).unwrap().kind);  // motion / cut / hold
let p = stream.push(engine.gpu(), slot, pts_ms)?;               // runs the pair; p.interval = what can be generated now
if p.stats_pending { stream.resolve_stats(engine.gpu())?; }    // video + cadence
match stream.generate(engine.gpu(), 0.5, out)? { Generated::Written => present(out), Generated::SourceIsEnough => present(p.interval.unwrap().base) }
```

`StreamOptions`: `mode` (`Realtime`, `Video` with one frame of lookahead), `cadence` (anime on twos, video mode),
`scene_cut` (`Some(SceneCut { threshold })`, default 0.06), `held_frames` (`Some(HeldFrames { mean, max })`, default
off), `inputs` / `outputs` created up front. `push_timed` and `generate_timed` submit the same work and return no
`TimedRun` when timing is unavailable or all readback slots are busy. Await `TimedRun::finish` (or `block(gpu)`
natively) for total GPU milliseconds, or `finish_parts` (`block_parts(gpu)` natively) to see the once-per-pair
linear-path setup and the frame render separately. `stream.report()` counts pushes, pairs, mids and classifications.
`stream.set_held_test(HeldTest { region, exact })` (`flyhigh_engine::stream::classify::HeldTest`) says what makes a
frame new rather than a repeat: a region in frame pixels (a cursor or a clock outside it does not count) and, with
`exact: Some(noise)`, every pixel of it compared, for a capture host that drops its repeats
([integration.md](integration.md#realtime-or-video-mode)). Details: [ARCHITECTURE.md](../ARCHITECTURE.md).

`SessionOptions { precise_motion: PreciseMotion::Auto, k: 0, precise_budget_ms, .. }` (`k` 0, auto, is the default):
`stream.warm_up(gpu)` times what a source frame costs (the pair stage, the t-dependent network and the
`factor - 1` in-betweens, one at x2) against `precise_budget_ms` at the source's frame interval (`source_fps`) and
steps down until it fits: precise motion with three refinements (or `precise_iterations`) on the 800-line picture,
where it fits followed by the frame's own size (frames above 800 lines with `internal` auto and
`precise_iterations` 0) when that stage's time says it can fit half the budget, then two refinements, then the plain
stage with two passes, one, one without the
residual head (`refine`) and FH_Pin, that with static protection on 2 x 2 cells (`StaticProtection::cell` 2, with the
fast render and no protection mask), with `StaticProtection::anchor` `Auto` that without FH_Anchor's hold and that
without FH_Anchor, and, with `internal` auto, a network on 352 and on 264 lines of a 1080p frame (slots, imported
textures and the mask stay); `report().precise_motion`, `precise_iterations`, `k`, `refine`, `static_cell`, `anchor` and
`precise_pair_ms` say which and why. The timing submits runs back to back until one fits the budget or, for the first
stage, for `PRECISE_PROBE_RAMP_MS` of GPU time, so a GPU that idled is not judged by its lower clocks; while the frame's
own size may follow, the 800-line stage is timed down to the time that needs. In a browser, where the GPU time comes
back asynchronously, `precise_probe` gives the steps to time, `Gpu::time_for_budget_ms_async` times them against
`probe_budget_ms` and `precise_settle` takes the result (`settle_precise().await` does all three). A device without
timestamp queries is timed by the host's clock, from a submit to the queue's report that the work is done
(`Gpu::gpu_time_for_budget_ms_async`, without a clock, gives NaN there and the cheapest stage follows). A stream opened
again on the same engine with the same options starts at the stage the last warm-up kept, still timed, and steps down
from there when it no longer fits; with `EngineOptions::tune_cache` set, the next process does too.

The warm-up in steps, for a host that keeps other streams of the engine or its own loop going meanwhile:
`stream.warm_up_begin(gpu)?` (the warm-up runs), then `stream.warm_up_step(gpu)?` until it returns `Progress::Done`. A
step takes a stage's pair to time, submits a timed run or finds it back, applies a batch of runs, or builds the next
stage; it never waits on the GPU and keeps at most one timed run of the stream on it, so work submitted between steps
waits behind one pair at most. `Progress::Waiting` says nothing was done because the GPU still has the run: call again
after other work. The longest step builds a stage: tens of milliseconds, more where its kernels are new to the device
(`Gpu::precompile`) and, with autotune, its convolution shapes, which it times then (once per GPU with a tune cache); on
a device without timestamp queries a timing step waits for its batch, which the clock has to see back to back. The stage
kept is the one `warm_up` keeps (`warm_up` and `settle_precise` run on the same steps, a whole batch submitted at once).
Until `Done` the stream refuses `push` and `generate`; any other stream of the engine can be used between steps.
`measure_costs_begin` / `measure_costs_step` take `measure_costs` the same way, and `settle_precise_begin` starts the
settling alone, after a `warm_up` that did not settle, a batch of timed runs at a time (the browser module).
`Gpu::budget_timing` is the timing itself in steps (`BudgetTiming::step`), for a host that times its own plans.

A host that cannot await each `TimedRun` (a display loop, the C ABI) turns on `stream.set_gpu_timing(true)`: `push`
and `generate` then go out under timestamp queries and `stream.gpu_times(gpu)` returns, without waiting, the latest
pair and in-between times that came back and how many of each (`GpuTimes`), for the Pacer's `cost_sample`.
`classify_begin` / `classified` hold a classification's readback in the stream for such a host. What a stream costs:
`stream.measure_costs(gpu)` (after `warm_up`, before the first real frame; `measure_costs_async`, or
`measure_steps` and `measured` around the host's own timing, in a browser) times its pair stage and one in-between
and `engine.estimate(&model, &session, &stream_options)` gives those times for the same options later, the memory
by building the plans and freeing them (`Costs`); `report().costs` has them for the stream.

`Stream::open_ladder(&engine, &[fg2, fg2s], &session, &stream_options)` opens a stream with models in order of
preference: the auto settings walk the stages of all of them, the larger network first and at one size the models in
their order, so FlyHighFG2s runs where FlyHighFG2 would step below the 480-line network FlyHighFG2s holds within the
budget. A model's network is built only when the walk reaches one of its stages, and precise motion on the frame's
own size is tried for the first model only. `report().model` and `model_index` say which runs; the kept stage is
remembered with its model. `Stream::open` is a ladder of one. A ladder stream remembers what it measures under the
model that runs, and `engine.estimate_ladder(&models, &session, &stream_options)` gives the costs of the model it
starts on: the one whose stage a warm-up with these options kept on the device, else the first.

Native Metal resolves timestamp counters only after the sampling submission completes. Native asynchronous hosts
must keep polling the device until the result is ready; the blocking methods handle both submissions.

Camera warp (experimental) for games: `stream.mouse(gpu, t_ms, dx, dy)` per mouse event (on the clock of `push`'s timestamps:
arrival times in host ms), `stream.set_mouse_captured(bool)`, and at present time
`stream.warp(gpu, Shown::Input(slot) | Shown::Output(slot), out, now_ms)?`: true when output slot `out` holds the
turned frame. `stream.set_warp_options(gpu, WarpOptions { hfov_deg, .. })?` sets the game's field of view, the
screen-lock thresholds and `middles` (realtime with the fast render: each generated frame rendered from the camera
the mouse had at its own moment) at any time ([options.md](options.md#warp-options)); with `protection_mask` in the
session options, the pixels `write_mask` protects are also kept in place by the warp and left out of its shift
search. The pieces are public for other hosts: `warp::CameraWarp` (GPU measurement and render on any textures) and
`warp::InputCalibrator` (pure logic) ([integration guide](integration.md#input-latency-the-camera-warp)).

## Pacer

```rust
use flyhigh_engine::pacer::{Pacer, PacerOptions, SourceFrame, Frame};

let mut pacer = Pacer::new(&PacerOptions::default())?;          // Auto
// per display tick (vsync, rAF), in the host's milliseconds:
let tick = pacer.display_tick(now);
if let Some(p) = tick.present { show(p.frame); }               // Frame::Source(slot) | Frame::Output(slot)
for r in tick.generate {                                       // mids wanted for the coming ticks
    match stream.generate(engine.gpu(), r.t, out)? { Generated::Written => pacer.generated(now, r.id, Frame::Output(out)), _ => pacer.skipped(r.id) }
}
// per source frame, once its kind is known: the requests it returns go out before the pair changes
let flush = pacer.source_frame(now, SourceFrame { id: slot, pts_ms, kind, motion, skipped: 0 });
// generate `flush`, then push the frame: without the pair stage where nothing will be generated from the new pair
// (a cut, a held frame, a factor of 1)
if pacer.wants_pair() { stream.push(engine.gpu(), slot, pts_ms)?; } else { stream.push_idle(engine.gpu(), slot, pts_ms)?; }
```

A host that takes the pair cost from its own timed pushes keeps timing a real `push` now and then while `wants_pair()`
is false: the Pacer uses that cost to decide whether the GPU has time for a pair. `pacer.deadline_ms(id)` says until
when a request is still worth generating (for an in-between later than its `due_ms`, for a re-time the slot of the
source frame it replaces): a host that drops late requests drops them past that. A tick on another thread between
`source_frame` and the push of that frame may ask for the new pair already: hold such a request until the push.
After the push, `pacer.pair_ready(now)` returns the requests of the new pair that are due soon, at once instead of
with the next tick: generate them like a tick's. A host that presents at any moment (tearing, variable refresh) calls
`pacer.poll(now)` after each `generated` and at `pacer.next_due_ms()` and handles the `Tick` like a tick's, still
calling `display_tick` on every tick. With `low_latency`, `PacerOptions::uneven_source` chooses for a source whose
frames come unevenly, a game without a frame limiter: `UnevenSource::Fast` (the default) keeps the least delay,
`UnevenSource::Even` shows it on an even grid for about half a source interval to a whole one more
([integration.md](integration.md)). `PacerOptions::half_rate` chooses what Auto does with `low_latency` for a source
near half the display's rate: `HalfRate::Smooth` (the default) keeps x2 with the in-betweens the ticks have room for,
`HalfRate::Fast` keeps x1, the least delay. `PacerOptions::timestamps` says what `SourceFrame::pts_ms` is:
`Timestamps::Content` (the default) the moment the picture shows, `Timestamps::Arrival` the moment the frame came,
for a capture host that cannot tell whether a game holds a frame limiter. `PacerOptions::spread` 0 is auto.

A pair stage that costs several display ticks holds back the presents submitted behind it on the GPU. With the Pacer
option `slice_pair`, a host cuts such a pair into slices that go out between its presents:

```rust
// per source frame, after source_frame and its requests:
stream.set_pair_slices(pacer.pair_slices());                   // 1 = whole: the pair costs under 1.5 ticks
stream.push(engine.gpu(), slot, pts_ms)?;                      // submits the first slice
// per display tick, after the present:
if stream.slices_left() > 0 && stream.slice() == 0 {           // the next slice; 0 left: the pair is all out
    for r in pacer.pair_ready(now) { /* generate like a tick's */ }
}
```

The slices are of about equal GPU time: the first sliced pair of a stream measures what each step costs. The pair's
in-betweens wait for `pair_ready` (at the latest a tick past its last slice), and the presentation delay covers the
ticks the pair spans. Anything else run on the stream first submits the slices left (`generate`, a push, `reset`,
`write_mask`), so every frame is the frame of a whole pair. A timed push in slices times them all together; its run
resolves once the last slice is out, so a native host blocks on it only after that. Realtime mode; video mode pushes
whole.

`flyhigh_engine::set_gpu_priority(GpuPriority::Realtime)` puts the whole process's GPU work ahead of other
processes' on Windows (`Ok(false)` elsewhere): see [integration.md](integration.md).

`pacer.cost_sample(now, Stage::Mid, ms)` feeds measured GPU times, `mode_change` opens the settle window after a
fullscreen change, `reset` forgets the history on a seek, `report()` says what was decided, measured and dropped and
why; `record(host)` makes the pacer record every call from then on as a `trace v1` (`trace()`, `stop_recording()`)
that `pacer::trace::replay` reproduces bit for bit. Its tunable heuristics are options of `PacerOptions` with the
defaults in [ARCHITECTURE.md](../ARCHITECTURE.md). `pacer::trace` records and replays sessions (`flyhigh-dev replay`).
`examples/player` is the whole loop in one file.

## CPU convenience: `api::Engine` and `api::Generator`

For hosts that move frames through the CPU:

```rust
use flyhigh_engine::api::{Engine, Generator, Mode, Options};

let engine = Engine::load(std::path::Path::new("models"))?;        // GPU and model in one
let mut gen = Generator::new(&engine, Options::new(1920, 1080))?;
for frame in source_frames {                                       // RGBA8, width * height * 4 bytes, display order
    for out in gen.push(&engine, &frame, 2)? { present(&out.rgba, out.phase, out.real); }
}
```

`Options` holds the session options a CPU host sets (not precise motion, `nearest_source`, the protection mask or
`keep_maps`) plus `mode` and `cadence`; `push` returns the frames to display in order (realtime: the in-betweens of
(previous, this), then this frame; video: the interval two frames back after the third push). In realtime
`push_at(&engine, &frame, &[0.3, 0.7])` generates the in-betweens at the given phases, each in (0, 1), instead of
evenly spaced ones; video mode refuses it. It uploads and reads back every frame; GPU hosts use the Core and the
Stream instead.

## Lower level

`Gpu`, `gen_tex::GenTex` (the generator under the Stream), `PlanSession` (byte frames, one fixed t),
`SessionExt` (the plans under `Session`) and `build_network_ex` are public for tools and
experiments. Their network options travel in `NetOpts`. They are not a stable interface.
