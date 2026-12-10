# Integration guide

## Pick an API

| Your frames are | Use |
|---|---|
| CPU bytes (decoded video, screenshots, any language) | the Core through [C](api-c.md) (`fh_session_*`) or [Rust](api-rust.md) (`Session::write_rgba` / `read_rgba`), or the CPU convenience `api::Generator` / `fh_generator_*`: RGBA8 in, RGBA8 out, one upload and one readback per frame |
| GPU textures in a Rust / wgpu app | [`Session`](api-rust.md) on your own views, or the [`Stream`](api-rust.md#stream) when frames carry timestamps: no CPU copies; `examples/player/src/main.rs` |
| GPU images on your own Vulkan device (an emulator, a game) | [Vulkan interop](api-c.md#vulkan-interop): frames in and out through buffers you export, ordered by semaphores; the engine keeps its own device on the same GPU |
| A `<video>`, canvas or `ImageBitmap` in a page or extension | the [JavaScript classes](api-js.md): `FhStream` and `FhPacer` over textures on the engine's `GPUDevice` (`engine.device()`); `examples/web/main.js` |
| frames of a game or a capture, on their own display | the [Pacer](api-rust.md#pacer) in any of the three APIs: it says what to present on each tick and what to generate |

All of them run the same network and the same WGSL kernels with the same [defaults](options.md).

## Realtime or video mode

- **Realtime** (default): each new source frame produces the in-betweens of (previous, new). No lookahead. Use it for
  games, screen capture and anything interactive.
- **Video**: one source frame of lookahead. Needed for `cadence` (anime drawn on twos), and gives the engine the pair
  statistics before it renders an interval. Use it for video players.

Frame generation by interpolation always needs the newer frame first, so the output trails the source:

| Mode | Extra latency (factor 2) |
|---|---|
| realtime | half a source interval (the in-between is shown first, the new frame one output interval later) |
| video | one more source interval (lookahead) |

<div align="center">

<img src="../assets/latency-light.svg#gh-light-mode-only" alt="At factor 2, realtime mode shows each source frame half a source interval after it arrives, video mode one and a half">
<img src="../assets/latency-dark.svg#gh-dark-mode-only" alt="At factor 2, realtime mode shows each source frame half a source interval after it arrives, video mode one and a half">

</div>

At 24 fps that is about 21 ms (realtime) and about 63 ms (video). Players hide it by delaying audio by the same amount.

That is the floor. The Pacer's default is made for video and keeps 60 ms at least, which a player never notices and
a hand on a mouse feels at once. Games and anything interactive turn on `low_latency`: the Pacer then keeps the delay
at what the next in-between needs, (1 - 1/N) of a source interval plus the measured work and the arrival jitter
beyond what a late in-between can wait. On a
60 fps stream to a 240 Hz display that is 18 ms from a source frame's arrival to the screen instead of 61 (replayed with
the work charged, no drops in Auto); 30 fps sources come out at about 31 ms, one interval being 33.

Two more steps trade for it. A host that presents at any moment polls the Pacer (below), so frames go out when due
instead of on the next tick. `spread` below 1 shows the source frame sooner by the rest of its interval: the
in-betweens move towards it in time and on screen alike, so the motion keeps its speed, the frames are held unevenly,
and a source frame that comes late holds back only itself instead of every frame waiting for the jitter. A recorded
64 fps game at x2 on 240 Hz, with the work of a mid-range GPU: source frames 12.3 ms after their arrival on ticks,
10.0 polled, 6.5 polled with `spread` 0.5; in-betweens 5.4, 3.2 and 3.2; all of them shown.

On Windows a game's own frames also hold the in-betweens back: the GPU works through the game's queue first. A host
for games raises its process to `set_gpu_priority(GpuPriority::Realtime)` (C `fh_set_gpu_priority(1)`, Python
`set_gpu_priority("realtime")`, C++ `fh::setGpuPriority(fh::GpuPriority::Realtime)`) and the engine's work goes
first; the game loses no more GPU time than before, only later. It applies to the whole process, so a host that renders
heavy work of its own makes that realtime too. On an RTX 4060 Ti with another process saturating the GPU, a 1080p pair
and in-between took 18.3 ms from submission to done at the normal priority (8.3 with the GPU to itself), 18.0 at the
scheduler's high class and 8.4 at realtime. Elsewhere the call does nothing and returns false.

## Presenting and pacing

The Pacer does this for you: feed it the display ticks, the source frames with their timestamps and kinds, and the
measured GPU costs; present what it says and generate what it asks for ([ARCHITECTURE.md](../ARCHITECTURE.md)).

- A request is worth generating until `pacer.deadline_ms(id)` (C `fh_pacer_request_deadline`), not until its
  `due_ms`: an in-between reported generated after its slot is still shown, until the entry after it is due.
  A host that drops late requests to save GPU time drops them past the deadline, or it loses in-betweens the Pacer
  would have shown (with `low_latency` most of them come after their slot). A re-time (`retime`, video) is the
  exception: it is worth it only until the source frame it replaces is shown, which can be before its `due_ms`.
- A host that ticks the Pacer on another thread than the one that pushes frames to the Stream may get a request for
  the new pair between `source_frame` and the push of that frame: hold it until the push, do not drop it.
- Call `pacer.pair_ready(now)` right after the push and generate what it returns: the requests of the new pair that
  are due soon come out then instead of with the next display tick. With `low_latency` the in-betweens reach the
  screen 1 to 2 ms sooner (a tick at 240 Hz is 4.2 ms, and the generation has to wait for it otherwise).
- A host that can present between ticks (tearing, or a variable refresh rate) calls `pacer.poll(now)` after each
  `generated` and at `pacer.next_due_ms()`, presents what it returns and generates what it asks for, and keeps
  calling `display_tick` on every tick: the ticks measure the display. Polled frames stay half a tick apart or more.

A host that paces itself follows the same rules:

- Ask for the phases you want per source interval: factor 2 is t = 0.5; factor 3 is t = 1/3, 2/3; any t in (0, 1)
  works (`mid(t, out)` takes any t without a rebuild).
- Present the outputs in the order returned, at **source interval / factor** spacing, from a clock tied to the
  display (vsync / `requestAnimationFrame`), not from when the GPU finished. Uneven spacing looks worse than no
  frame generation.
- Measure the source interval from the source timestamps (media time, capture time), not from arrival times.
- If a generated frame is not ready when it is due, skip it and show the next real frame. Never stall the source.

## Input latency: the camera warp

For games, pass the mouse to the Stream and present through `warp`: the camera then answers the mouse at once,
however late the picture is (interpolation, network, encoder). Per mouse event, the counts as sent to the game, on
the clock of `push`'s timestamps (use arrival times in host milliseconds for both):

```rust
stream.mouse(gpu, now_ms, dx, dy);                     // every relative mouse event
stream.set_mouse_captured(captured);                   // when the host captures or releases the mouse
// at present time, instead of presenting `frame` directly:
if stream.warp(gpu, Shown::Output(out), out, now_ms)? { /* present out (turned) */ } else { /* present as is */ }
```

`frame` is the frame you were about to present: `Shown::Input(slot)` for a source frame, `Shown::Output(slot)` for a
generated one; the result goes into an output slot (the same one is fine). Nothing to configure: the Stream measures
whether the mouse turns the picture, by how much and how late, and stays off until the fit is strong (two seconds of
play with some turning), in menus (a released mouse at once, otherwise within a few frames), and for games whose
mouse drives a cursor. `stream.report().camera_warp` shows what it believes. Costs 0.07 ms per source frame and
0.06 ms per presented frame at 1080p; a host that never calls `mouse` pays nothing. Rotation only
([ARCHITECTURE.md](../ARCHITECTURE.md#camera-warp)).

Two things only the host knows. The game's horizontal field of view: give it with `set_warp_options` (`hfov_deg`,
default 106), and the zoomed one while a scope is up, or the edges of a turned frame move too far or not far enough.
And the overlays it draws itself or knows the place of (its own HUD, a crosshair): with `protection_mask` in the
session options, the pixels `write_mask` protects are kept in place by the warp too, from the next source frame,
without waiting for the warp to find them.

## Events the host must handle

| Event | Do |
|---|---|
| seek, decoder gap, dropped source frame | `stream.reset()` and `pacer.reset(now)`; with the Core alone, start a new pair. Otherwise the next in-between interpolates across the gap |
| scene cut | the Stream classifies it (`scene_cut`, on by default) and the Pacer shows the source frames across it. With the Core alone, compare consecutive frames yourself and present the new frame directly |
| frame size change | build a new session (or stream) for the new size: tens of milliseconds, plus the autotune once per new size |
| GPU device lost | drop the engine and create a new one, then the model, sessions and streams |
| paused video | stop pushing; nothing to generate |
| repeated source frames (duplicates in a stream) | the Stream's `held_frames` option detects them (on for anime); otherwise push only distinct frames with their real timestamps |
| a fullscreen change or a resize of the page | `pacer.modeChange(now)`: the reflow stall is not a GPU limit |
| the mouse released (a menu, alt-tab, the cursor shown) and captured again | `stream.set_mouse_captured(false / true)`: the camera warp stops at once instead of within a few frames |

## Performance

GPU time per generated frame with the defaults: about 1 ms at 720p on an RTX 5090, 2.1 ms at 720p and 2.4 ms at 1080p
on an RTX 4060 Ti (native). Levers, in order of effect:

1. **Internal size.** The automatic size keeps the network at about 480 lines; a smaller one saves time on weak GPUs.
2. **Autotune.** Native: on by default, persisted through `tune_cache`. Browser: `await engine.autotune(model,
   sessionOptions)` once per GPU and size while idle, store the text it resolves with (for example in `localStorage`,
   keyed by GPU, size and `k`) and pass it as the `tune` session option.
3. **k.** 1 is the default; 2 costs about 20% more.
4. **Higher factors are cheaper per frame**: the pair stage runs once per source interval and only the mid stage per
   generated frame (3x costs about two thirds of 2x per generated frame).
5. **Fast render with linear t** (`fastRender`, `linearT`): the same picture, 30 to 40% less per generated frame, and
   each further phase of an interval costs only the render.
6. **repair** costs 0.2 to 0.6 ms per source pair depending on GPU and network size; set 0 only if you have measured
   that you need the time.

Keep the engine on the same `GPUDevice` / `wgpu::Device` as your presentation so nothing is copied between devices.

## Platform notes

- DX12: wgpu compiles the kernels through DXC when `dxcompiler.dll` and `dxil.dll` are beside the engine library or
  your executable (the Windows release archive ships them next to `flyhigh.dll`; `sh tools/fetch_dxc.sh` fetches
  them for a checkout), or where `EngineOptions::dxc_path` points. Without them it falls back to FXC: the kernels take
  minutes to compile and the device has no `shader-f16`, so the f32 kernels run; `DeviceInfo::shader_compiler` tells
  you which happened. Vulkan stays the primary native backend on Windows ([platforms.md](platforms.md)).
- macOS (Metal) and Safari: nothing platform-specific in the code; Metal runs in CI, Safari is untested.
- Tensor cores: the cooperative-matrix kernels run where the driver exposes them (NVIDIA on Vulkan today); elsewhere
  the portable kernels run, within a few percent of the same speed on this network.

## Browser notes

- WebGPU in Chrome / Edge 120+ and Firefox 141+ on Windows. Firefox needs three host rules, all in the engine or the
  reference host: presents at least 7 ms apart (`min_present_interval_ms`), kernels warmed up before playback, a
  submit every millisecond while a readback is pending ([platforms.md](platforms.md)).
- Chrome MV3 extensions: add `'wasm-unsafe-eval'` to `content_security_policy.extension_pages`. Pages whose CSP
  forbids wasm cannot run the engine from a content script.
- Firefox cannot `copyExternalImageToTexture` from a `<video>`: sample the video with `importExternalTexture` in your
  own render pass and draw it into `inputTexture(slot)`, or push an `ImageBitmap`.
- Firefox content scripts cannot patch DOM prototypes; use `engine.device()` and the texture getters instead of
  intercepting `requestDevice` / `createTexture`.
- A GPU to CPU readback (`readRgba`) costs about 100 ms in Firefox; the presentation path never reads back.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `precision F16 requested but the device lacks shader-f16` | the GPU or browser has no f16 shaders; leave `precision` automatic and the f32 kernels run |
| `unknown field` in an options object | a typo in a JavaScript options key; the message lists the valid keys |
| `option k: 4 is not 1..=3` and the like | an option out of range; the field is named |
| in-betweens smear across a cut or after a seek | the host pushed across a cut with scene cuts off, or did not reset after a seek (see Events) |
| the first build takes seconds | the autotune at a new size: persist it (`tune_cache` natively, the `tune` option in the browser) or turn `autotune` off |
| fences or window grids wobble during camera pans | `repair` is 0; use 1 (default) or 2 for drawn content |
| anime characters stutter while the background pans smoothly | animation on twos: use video mode with `cadence` |
| a HUD or subtitles are dragged along with the motion | turn on `static_protection`, or paint the host's `protection_mask` |
