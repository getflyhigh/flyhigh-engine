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

## Pick a model

Three models ship ([models/README.md](../models/README.md)); load the directory with `Model::from_dir`,
`fh_model_load` or, in the browser, `engine.loadModel` on its three files.

| Model | Directory | For |
|---|---|---|
| FlyHighFG2 | `models/flyhighfg2/` | games and video |
| FlyHighFG2s | `models/flyhighfg2s/` | a GPU that FlyHighFG2 does not fit: the same design without the global match and the learned path bend, a third of the parameters |
| FlyHighFG | `models/` | the model the examples load |

Open the stream with FlyHighFG2 and FlyHighFG2s as a ladder (`Stream::open_ladder`, `fh_stream_create_ladder`,
`engine.streamLadder`) and the defaults (`k` auto, `internal` auto): the warm-up runs FlyHighFG2 where it keeps its
480-line network within the budget, and FlyHighFG2s where FlyHighFG2 would have to go below it, since its cheaper
pair stage keeps a larger network on the same GPU. The report's `model` says which runs. FlyHighFG2s is built only
then; loaded, it holds its weights (0.5 MB) in memory. A stream opened again with the same models and options starts
at the model and stage the last warm-up kept; with `EngineOptions::tune_cache` set, so does the next process.

## Scrolling text and fine detail

Two session options correct what the network cannot see on its reduced picture, on the fast render with `linear_t`
(both are left out elsewhere, and on frames of 128 lines or fewer; HDR frames give them the 8-bit views the network
reads). Both are off by default: they cost GPU time on every pair, also where they change nothing. The stream's report
says whether each runs, and its `dropped` what is missing for one that was asked for and does not.

- FH_Crosswind (`crosswind`, the same word in C, the browser and Python): rows alike that scroll by more than a row a
  frame, as a list, a document, a chat, code or credits do, come out of the network as rows sliding the wrong way in
  the in-betweens. With this option the pair is searched for shifts of the whole picture, and the parts of the frame
  that follow one take it. Turn it on for a desktop or browser capture, a document viewer, screen recordings; a game
  or a film gains nothing from it on most frames.
- FH_Vernier (`vernier`, the same word in C, the browser and Python): the motion the network finds is placed to a
  fraction of a pixel of its own grid, and fine edges and text that move land off by up to a pixel or two, which reads
  as a soft or wobbling in-between. With this option a step of a fraction of a pixel, solved from the two frames
  around each part of the picture, moves them where they belong. It helps games and video a little everywhere, text
  and HUDs over a moving picture most.

What they cost ([performance.md](performance.md)): on an RTX 4090 about 0.1 ms a pair for FH_Crosswind and 0.2 ms for
both, from 720p to 4K (above 1080 lines the frame is read at a reduced size); on a GTX 1060 at 1080p both take a
source frame at x2 from 6.0 to 7.4 ms. They are for GPUs with time to spare. The pair's time that `gpu_times`,
`measure_costs` and `Engine::estimate` give counts them, and so do the auto settings: on a GPU with little to spare
they keep both on and may run a cheaper stage of the network to make room for them. Memory: about 32 MB at 1080p and
4K, 14 at 720p, and 5.2 MB a source slot (2.3 at 720p). `FH_CROSSWIND=1` and `FH_VERNIER=1` in the environment turn
them on for a host that does not set them.

## What to draw after the engine

The engine gives each pixel one motion. A pattern that stands on the display while the picture moves behind it needs
two: scan lines, a CRT or LED mask, halftone dots, dither. The engine then moves the pattern with the picture or blends
it away, and the pattern is weaker in the generated frames than in the source frames, which shows as flicker. Film
grain that is new on every frame has no motion at all, and a title or a menu in the way hides the picture the engine
needs.

So give the engine the picture alone, and draw these over every frame it hands back, source frames and generated ones
alike:

- scan lines, CRT and LED filters, halftone, dither, mosaic;
- film grain and noise, new for every frame shown;
- titles, subtitles, menus and the host's own overlays, at the output's rate.

An emulator or a player with a filter chain runs the engine between the decoded picture and the filters. A filter that
changes the size runs after it too, which also makes the engine's frames smaller and cheaper.

`protection_mask` does not replace this. It keeps places: a masked pixel is not interpolated at all, so a mask over the
whole frame would stop the picture as well. It is for an overlay that is already in the frame and whose place the host
knows. A host that captures finished frames and cannot get the picture without the pattern has no option for it: turn
the filter off in the source and draw it in the host.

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
beyond what a late in-between can wait. The Pacer's tests replay a synthetic 60 fps game to a 240 Hz display with
1.5 ms per pair and 0.3 ms per generated frame charged (`low_latency_shows_a_game_frame_within_a_source_interval_or_so`
in `crates/flyhigh-engine/tests/pacer.rs`): 18 ms from a source frame's arrival to the screen instead of 61, with no
drops in Auto (engine 0.2.0, 2026-11-02).

Two more steps trade for it. A host that presents at any moment polls the Pacer (below), so frames go out when due
instead of on the next tick. `spread` below 1 shows the source frame sooner by the rest of its interval: the in-betweens
move towards it in time and on screen alike, so the motion keeps its speed, the frames are held unevenly, and a source
frame that comes late holds back only itself instead of every frame waiting for the jitter. A 64 fps game at x2 on 240
Hz (`crates/flyhigh-engine/tests/traces/game-capture-even-64fps-x2-low-latency.json`), replayed with 0.3 ms per pair and
2.6 ms per generated frame charged (engine 0.15.0, 2026-12-10): source frames 12.3 ms after their arrival on ticks, 10.0
polled, 6.5 polled with `spread` 0.5; in-betweens 5.4, 3.2 and 3.2; all of them shown. How far `spread` can go depends
on how evenly the frames come, which a host seldom knows: `spread` 0 (auto) shows the source frame 0.6 of a display tick
sooner, what a game whose frame times wander takes before its picture stands 20 ms or more once a second more often
(games at 30 to 120 fps on 60 to 240 Hz). On ticks the floor of a tick apart keeps that at 1; polled it saves 1 to 3 ms.
A source that comes evenly (a game at its limiter) could take 0.25 with nothing lost, a third less delay polled; set it
by hand for such a source.

A game without a frame limiter is harder still: its frame time wanders (from 12 to 42 ms at 37 fps, say), the
in-betweens at k / n of each pair come close together in a short pair and far apart in a long one, and a pair longer
than the delay covers leaves the screen standing until its second frame is in. What to do with such a source is the
host's choice, `uneven_source`:

- `Fast`, the default, keeps the delay above: the least there is, the picture as uneven as the frames. `spread` and a
  fixed factor go further that way, less delay for a picture that stands still more often.
- `Even` puts such a source on an even grid, in Auto and in the exact modes alike, and sizes the delay for the wait
  for a pair's second frame, all but the longest of them: the motion keeps the game's own pace and the screen seldom
  stands, for about half a source interval to a whole one more delay. Auto takes the grid where its own factors
  generate, and goes back to them after ten to twenty seconds of even frames.

On that grid the delay never passes `delay_max_ms`. A pair whose second frame comes too late for it gets the
in-betweens there is still time for, or none: its second frame is then shown as it comes. The Pacer stays on the grid; a
host that would rather have `Fast` there sets it with `set_options`.

The delay is also how many source frames wait to be shown. A host with a fixed set of textures keeps the report's
`history_frames` of them, or sets `delay_max_ms` to what its set holds, (textures - 3) source intervals: with fewer it
runs out and has to miss frames. It tells the Pacer how many it missed, in `skipped` of the next frame it hands over.
Nothing is generated across the gap, the picture stands there, and the gap does not count towards the delay.

A source that is even, or one whose frames merely land on the display's ticks (60 fps on 144 Hz comes two ticks and
three apart), is shown the same either way. The synthetic game above on 240 Hz, every frame shown and generated at
once (`uneven_source_even_shows_an_uneven_game_at_an_even_pace` in `crates/flyhigh-engine/tests/pacer.rs`): with
`Fast` 47 % of the pictures come a regular step apart, the screen stands 20 ms or more every other second, and a frame
is due 26 ms after its arrival; with `Even` 100 %, never, and 42 ms.

A game near half the display's rate (100 to 130 fps on 240 Hz, 65 to 85 on 144) wanders over and under the line
where x2 fits the display. With `low_latency` Auto keeps one factor there instead of changing with every wander, and
`half_rate` chooses which: `Smooth`, the default, keeps x2 while the display has 1.5 ticks a frame and asks only for
the in-betweens its ticks have room for, at x2's delay; `Fast` keeps x1 until the source is as far under half the rate
for a second, the least delay without giving up Auto's in-betweens under the band. A game wandering around 120 fps on
240 Hz: Smooth shows about 95 in-betweens a second and a picture 14 ms old on average, Fast 3 and 8 ms; Auto before
either went off and on 40 times a minute. A source steady over half the rate is at x1 either way.

A source far under half the rate that comes in bursts (a captured desktop: 30 fps, and 60 to 140 for a moment when
something moves) crosses the same line with every burst, and `half_rate` chooses there too. `Smooth` keeps generating:
the in-betweens go on the ticks the source frames leave free, and every source frame the display has a tick for is
shown. The burst then comes at x2's delay, 8 to 12 ms more than x1's on 180 Hz and up to 17 on 60 Hz. `Fast` drops to x1
with the first quick frames and goes back once two seconds pass without any: the delay is x1's until a second before
that, and generation goes off and on with the source. A fixed factor over the display's rate places its in-betweens the
same way, and so does Auto without `low_latency`, which leaves its exact grid while a source comes in bursts: its rate
goes up and back within three seconds, or it rests for half a second or more twice within ten. A video that is paused
or buffers does neither, which the Pacer tells by its media time: give it that as `pts`, not the time of arrival, or
two pauses close together read as rests, ten seconds of less even steps.

What to pass as `pts`: the moment the picture shows. The Pacer places the in-betweens by the timestamps; a video's media
time is that moment, and for most captures the capture time is. A game without a frame limiter starts each frame as soon
as the one before is shown, so frame k shows the world as it was when frame k - 1 came, not when frame k was captured:
with its intervals uneven, a capture time puts the picture off its moment by the difference of two of them. A capture
host cannot tell whether a game holds a limiter, so it passes the capture times and sets `timestamps` to `Arrival`:
while the frame times wander the Pacer takes the arrival of the frame before as each frame's moment, while they are even
(a limiter, vsync) the timestamp itself, moving between the two over ten frames. After frames the host missed
(`skipped`) the frame before is not known: `Even` takes the gap's average interval in its place, `Fast` the timestamp
itself. With `Even` the picture then steps with the screen, for more delay: in the synthetic game above (`arrival_timestamps_show_an_uneven_game_at_its_own_moments`)
its step strays from the game's own by 0.1 ms instead of 1.5 on 240 Hz, 0.0 with the host passing the arrival of the
frame before itself. With `Fast` the steps stray less as well, but the frames come about an
interval later against those times, and the delay grows by that much or the screen stands more often. Frames that come
evenly are shown exactly as with `Content`. Keep `Content` for content that changes on input (a desktop, a document),
whose uneven frames show their own moment; a host that knows it captures such a game may also pass the arrival of the
frame before itself, with `Content`.

A capture host gets a frame at every refresh of the display whether the content changed or not, and on a whole monitor
the content that matters may be one window, with a clock, a cursor or a chat changing elsewhere. The Stream tells which
captures are new: `stream.set_held_test(HeldTest { region: Some([x, y, w, h]), exact: Some(0) })` (C
`fh_stream_set_held_test(stream, x, y, w, h, 0)`, browser `setHeldTest([x, y, w, h], 0)`), then classify each capture
against the last frame the host accepted, `classify(accepted, capture)`, or `classify_begin(accepted, capture)` and
`classified()` on the next tick for a loop that must not wait (the exact test rides the same readback;
`examples/c/sliced.c`). A held frame is a repeat: no channel of any pixel in the region changed (`exact` is the noise
level in levels; 0 for a capture, whose repeats are exact). Drop it: neither `source_frame` nor `push`, and `accepted`
stays, so the next capture is compared with the same frame and the Pacer sees each new picture once, at its own time,
and measures the source's own rate. A new frame goes to `pacer.source_frame` and `push` as usual and becomes `accepted`.
The exact test reads every pixel of the region in both frames, 17 MB at 1080p and 66 MB at 4K for a whole-frame repeat
(a new frame stops at its first change): a few hundredths of a millisecond on a desktop GPU, at an integrated GPU's
memory speed a few tenths at 1080p; a smaller region reads less. Without `exact` the held test samples the frame on the
classifier's grid and tolerates codec noise, as a decoded video needs, and a change smaller than a cell (a cursor, one
digit) can pass for a repeat. Where the region lies (the game's or the video's window on a monitor) is the host's to
find; without one any change counts. A host that wants a change outside the region to show after a while accepts any
change once no new frame has come for a quarter of a second or so.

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
- On a fast display a pair stage of more than a tick or two holds back the presents submitted behind it on the GPU,
  late in a burst on every source frame. Turn on `slice_pair` and push the pair in the slices the Pacer asks for
  (`pair_slices`, `Stream::set_pair_slices`), one more per tick after the present (`Stream::slice`), and call
  `pair_ready` when the last is out: a present then waits for a slice at most. It costs the delay the ticks the pair
  spans; the Pacer turns it on only for a pair over 1.5 ticks.
- A host that can present between ticks (tearing, or a variable refresh rate) calls `pacer.poll(now)` after each
  `generated` and at `pacer.next_due_ms()`, presents what it returns and generates what it asks for, and keeps
  calling `display_tick` on every tick: the ticks measure the display. Polled frames stay half a tick apart or more.
- Ticks from a timer faster than the display are taken for a faster display, and frames are made for it that nobody
  sees. A host that has to change what it ticks on (fullscreen past the compositor and back) calls
  `pacer.mode_change(now)` at each change.

A host that paces itself follows the same rules:

- Ask for the phases you want per source interval: factor 2 is t = 0.5; factor 3 is t = 1/3, 2/3; any t in (0, 1)
  works (`mid(t, out)` takes any t without a rebuild).
- Present the outputs in the order returned, at **source interval / factor** spacing, from a clock tied to the
  display (vsync / `requestAnimationFrame`), not from when the GPU finished. Uneven spacing looks worse than no
  frame generation.
- Measure the source interval from the source timestamps (media time, capture time), not from arrival times.
- If a generated frame is not ready when it is due, skip it and show the next real frame. Never stall the source.

## HDR frames

A host whose frames go past SDR white hands them over as they are and gets the in-betweens in the same format, the
highlights kept. Set `frames` in the session options (C: `frame_format`, `encoding`, `sdr_white`, `headroom`;
browser: `frames: { format, encoding, sdrWhite, headroom }`; Python: `frames={...}`). Without it a session takes
rgba8 frames and runs exactly as it always has.

| The host has | `format` | `encoding` | `sdr_white` |
|---|---|---|---|
| a Windows HDR desktop or window, captured as `R16G16B16A16_FLOAT` (Windows.Graphics.Capture, desktop duplication) | `rgba16float` | `linear` | the SDR white level / 80 (`DISPLAYCONFIG_SDR_WHITE_LEVEL`: `SDRWhiteLevel` / 1000) |
| a game's scRGB swap chain (`R16G16B16A16_FLOAT`, `DXGI_COLOR_SPACE_RGB_FULL_G10_NONE_P709`; Vulkan `EXTENDED_SRGB_LINEAR`) | `rgba16float` | `linear` | the game's paper white / 80 |
| an HDR10 swap chain (`R10G10B10A2_UNORM`, `DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020`; Vulkan `HDR10_ST2084`) or HDR10 video converted to RGB | `rgb10a2` | `pq` | 203 nits, the reference white of HDR video, or the host's paper white |
| a WebGPU texture or canvas in `rgba16float` with extended range (`toneMapping: { mode: 'extended' }`) | `rgba16float` | `srgb` | 1.0, always |
| a canvas in `srgb-linear` (`rgba16float`) | `rgba16float` | `linear` | 1.0 |

`sdr_white` is in the encoding's own terms: a value for linear frames (scRGB's 1.0 is 80 nits), nits for PQ.
`headroom` is how far the content goes above SDR white, in times it: the display's peak over SDR white
(`IDXGIOutput6::GetDesc1`: `MaxLuminance`), a video's brightest pixel (MaxCLL) over 203 nits; 16 by default. 1 says the
frames hold SDR content in an HDR format: the engine then treats them exactly as SDR frames.

What happens to them:

- The network, the scene classifier, static protection, FH_Pin, FH_Anchor and every threshold counted in levels read
  an 8-bit view of each frame, the kind of picture the network was trained on: up to half of SDR white's light the
  frame's own colours, above that the highlights rolled off so that `headroom` times SDR white reaches 255. A highlight
  beyond `headroom` is white in the view and keeps its value in the in-between.
- The in-between is rendered from the frames themselves, blended in PQ code values: a highlight keeps its peak, its
  colour and its edges, nothing is clamped at SDR white, and where the motion misses one it leaves a dim ghost rather
  than a bright one (blending light leaves the brightest). Linear and sRGB-coded frames are converted to PQ once, when
  the frame comes in; PQ frames are rendered from as they are.
- With `headroom` 1 the view is the SDR picture and the render blends in sRGB codes as for rgba8 frames: SDR content
  in any HDR format gives the in-betweens the same frames in rgba8 give, to the precision of the format.
- The output has the frames' format and encoding. `rgba16float` outputs are not clamped below 0: scRGB's colours outside
  BT.709 stay.
- HDR frames need `fast_render` and take `repair` 0 or 1; a Stream's camera warp stays off and the CPU `Generator`
  takes rgba8 only. A session refuses anything else with the reason, never a clamped picture.
- `rgb10a2` outputs are written from a compute shader, which a device does only where its adapter says so: the engine
  asks for the adapter's own format features (Vulkan, DX12, Metal; most desktop GPUs write it). The browser backend
  does not have them: use `rgba16float` there. `rgba16float` works everywhere.
- The scene classifier reads the 8-bit view; the exact held test of a capture host (`HeldTest::exact`) compares the
  frames as the host gave them, a level 1/255 of their values, so at 0 any change at all makes a new frame.
- Imports take the session's format: `fh_*_import_d3d11` a DXGI `R16G16B16A16_FLOAT` or `R10G10B10A2_UNORM` texture,
  `vulkan_interop` buffers of the frames' texels (8 or 4 bytes a pixel, rows a multiple of 256).
- What it costs: one pass per new frame that writes the 8-bit view (and the converted frame), and the render's few
  extra operations a pixel. Memory, beside the slots themselves (8 bytes a pixel in `rgba16float`): 4 bytes a pixel per
  input slot for the view, 8 more where the frame is converted (linear and sRGB-coded frames; PQ frames with
  `headroom` 1); at 3840 x 2160 a slot is 66 MB, the view 33 MB, the converted frame 66 MB. `report().frames` says what
  runs and what it holds; `Engine::estimate` counts it for every input slot.
- Browsers: a page renders or decodes HDR into `rgba16float` itself; `copyExternalImageToTexture` and
  `importExternalTexture` hand a page video only as SDR today.

## Input latency: the camera warp

**Experimental.** The camera warp does not hold up in real play yet: try it, do not build on it.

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
mouse drives a cursor. `stream.report().camera_warp` shows what it believes. A host that never calls `mouse` pays
nothing; what the warp costs is in [performance.md](performance.md#other-measurements). Rotation only
([ARCHITECTURE.md](../ARCHITECTURE.md#camera-warp)).

Two things only the host knows. The game's horizontal field of view: give it with `set_warp_options` (`hfov_deg`,
default 106), and the zoomed one while a scope is up, or the edges of a turned frame move too far or not far enough.
And the overlays it draws itself or knows the place of (its own HUD, a crosshair): with `protection_mask` in the
session options, the pixels `write_mask` protects are kept in place by the warp too, from the next source frame,
without waiting for the warp to find them.

With `fast_render`, the warp option `middles` also renders each generated frame from the camera the mouse had at its
own moment, so a turn that speeds up or slows down between two source frames is shown where the camera was.

## The GPU and what it costs

What a host that captures a window or a monitor, plays video or shows a game stream needs to know about the GPU, from
the engine rather than measured or guessed on its side.

- **The GPU of the frames.** Textures can be shared only on one GPU. A host whose frames live on a D3D11 device
  creates the engine on that device's adapter: its LUID (`DXGI_ADAPTER_DESC1::AdapterLuid`) as the adapter
  selector, `"luid:"` and the 16 hex digits of `HighPart` then `LowPart`. On a laptop with two GPUs, or when the user
  picks one, the engine then runs where the capture is. A host on its own Vulkan device passes `"uuid:"` and its
  `deviceUUID`. A texture of another GPU is refused at the import with both GPUs named, so the host can create the
  engine again on the right one; copying frames through the CPU is the last resort, not the silent default. Software
  adapters share their textures whatever their LUIDs and are let through.
- **The GPU list.** `adapter_order` (C `fh_adapters_json`, Python `flyhigh.adapters()`) lists the adapters the
  engine would try with the host's options, in that order, each with the selector that picks it: what a settings
  screen shows. Leave the backend automatic: with no adapter set the engine tries the platform's pick and then every
  other adapter of every backend until one makes a device, the discrete GPU first; with a selector, every backend that
  reaches that GPU. The engine's info has the adapter it runs on and the ones it skipped, with why.
- **What a setting costs.** `Engine::estimate` (C `fh_engine_estimate`, browser `engine.estimate`) gives, before a
  stream opens, the GPU memory it would reserve and the GPU time of its pair stage (with the work once a pair before
  its first in-between: under `linear_t` the t-dependent network at the middle) and of an in-between as a stream
  with the same options measured them on this device; unknown times stay unknown, not guessed. A settings screen that
  wants a time it has not seen opens the stream, warms it up, calls `measure_costs` (about half a second) and closes
  it; with `tune_cache` set the engine remembers the result across runs. A running stream's report has its costs too.
- **GPU times while it runs.** A host that cannot await each timed run (a display loop in C or C#) turns on
  `set_gpu_timing` and reads `gpu_times` once a tick: the GPU milliseconds of the last pair and in-between that came
  back, for the Pacer's `cost_sample`; the pair's carry the work once a pair that runs with its first in-between, so a
  pair and its in-betweens add up to what a source frame costs. Timing by the CPU's clock and fence waits counts the
  time the work waits behind other programs' work, which the Pacer takes for a slow GPU; and a wait on every pair is
  what pair slices exist to avoid. With `classify_begin` / `classified` (the classification read back on a later tick)
  no call of the loop waits for the GPU: `examples/c/sliced.c`. On Metal a pair under timestamp queries goes out
  whole, since its timestamps resolve in a later submit: a host that slices its pairs there times one now and then
  (`push_timed`) and leaves `set_gpu_timing` off.
- **Several streams on one engine.** The streams of one engine are one group, used from one thread at a time, so a
  host with several sources on one GPU (monitors, windows) takes turns. The long call is the warm-up: from 0.1 s at a
  remembered stage to seconds on a first open at 4K or a ladder that walks down on a weak GPU, most of it the GPU
  timing the stages. `warm_up_begin` and then `warm_up_step` (C `fh_stream_warm_up_begin` / `fh_stream_warm_up_step`,
  Python `warm_up_begin` / `warm_up_step`) take it in steps: no step waits on the GPU, the stream keeps at most one
  timed run on it, and the longest step builds one stage, tens of milliseconds on a fast GPU. Take the group for one
  step, let the other streams push, generate and present between steps, and the stream ends on the stage the
  blocking `warm_up` keeps; it takes no frames until then. `measure_costs_begin` / `measure_costs_step` do the same
  for `measure_costs`. In the browser `settlePrecise` already goes a step at a time. What a step cannot split: the
  build of one stage with what it meets for the first time on the GPU, the compilation of its new kernels (below)
  and, with autotune, the timing of its new convolution shapes (up to about a second for a stage; with `tune_cache`
  once per GPU and driver). `Engine::estimate` builds one stage's plans and times nothing.
- **No long call at a first open.** A driver that has not seen the engine's kernels (a new driver, a new engine
  version, a cleared cache) compiles them inside the first open and its warm-up: on a 4090 about 2 s of compiles,
  the open alone 1.0 to 1.3 s. Record the kernels after each warm-up (`compiled_kernels`; C
  `fh_engine_compiled_kernels_json`, Python `Engine.compiled_kernels`, browser `compiledKernels`), keep the union of
  the lists with the host's settings and, at the next start, pass them to `precompile` (C `fh_engine_precompile`) one
  name a call before opening the stream, with other work between the calls. It is done when every name was passed;
  a name compiled already costs nothing, one this engine version does not know is skipped. A call then costs the
  compile of one kernel (up to 0.3 s on a 4090 on a cold driver cache) and the open takes about 25 ms. With autotune
  on, a new driver or engine version also starts a new tune file, and the first build of each stage on it times its
  convolution shapes inside the build: on a 4090 1.3 to 1.5 s for the open's stage and up to 1 s for a stage the
  warm-up steps down to, once per GPU, driver and engine version where `tune_cache` is set. `precompile` does not
  cover that: a host that cannot have even those calls opens with autotune off (`EngineOptions::autotune`) and runs
  on the fixed kernel choices.
- **A lost device.** A driver reset or update, a GPU removed, and on some drivers sleep and resume lose the device:
  every call on it fails from then on. After a failed call, `Engine::lost` (C `fh_engine_lost`, browser
  `engine.lost()`) tells; drop the streams, sessions and generators made on the engine, then the engine, create a new
  engine (on the same selector) and open the streams again. Nothing waits on the dead device when it is dropped.
- **The version.** `flyhigh_engine::VERSION` (C `fh_version()`, Python `flyhigh.version()`, browser `version()`) for a
  host that keys its caches by the engine release.

## Events the host must handle

| Event | Do |
|---|---|
| seek, decoder gap, dropped source frame | `stream.reset()` and `pacer.reset(now)`; with the Core alone, start a new pair. Otherwise the next in-between interpolates across the gap |
| scene cut | the Stream classifies it (`scene_cut`, on by default) and the Pacer shows the source frames across it. With the Core alone, compare consecutive frames yourself and present the new frame directly |
| frame size change | build a new session (or stream) for the new size: tens of milliseconds, plus the autotune once per new size |
| GPU device lost (a call fails and `engine.lost()` says so) | drop the sessions and streams, then the engine; create a new engine, then sessions and streams (models stay) |
| paused video | stop pushing; nothing to generate |
| repeated source frames (duplicates in a stream) | the Stream's `held_frames` option detects them (on for anime); a capture host compares each capture with the last frame it accepted under an exact held test and drops the repeats ([Realtime or video mode](#realtime-or-video-mode)); otherwise push only distinct frames with their real timestamps |
| a fullscreen change or a resize of the page | `pacer.modeChange(now)`: the reflow stall is not a GPU limit |
| the mouse released (a menu, alt-tab, the cursor shown) and captured again | `stream.set_mouse_captured(false / true)`: the camera warp stops at once instead of within a few frames |

## Performance

GPU time per generated frame at 2x, `k` 1, Vulkan: 2.1 ms at 720p and 2.4 ms at 1080p on an RTX 4060 Ti (repair 1),
about 1 ms at 720p on an RTX 5090 (repair off); [performance.md](performance.md) has the setups and dates. Levers, in
order of effect:

1. Internal size. The automatic size keeps the network at about 480 lines; a smaller one saves time on weak GPUs.
2. Autotune. Native: on by default, persisted through `tune_cache`. Browser: `await engine.autotune(model,
   sessionOptions)` once per GPU and size while idle, store the text it resolves with (for example in `localStorage`,
   keyed by GPU, size and `k`) and pass it as the `tune` session option.
3. `k`. Auto (the default) runs two passes where a Stream's warm-up finds time for them, else one, and never more than
   the model's `default_K` (one for the FlyHighFG2 models); each pass beyond the first adds about 0.3 ms on an RTX 4060
   Ti ([performance.md](performance.md)).
4. Higher factors are cheaper per frame: the pair stage runs once per source interval and only the mid stage per
   generated frame (3x costs about two thirds of 2x per generated frame).
5. Fast render with linear t (`fast_render`, `linear_t`): cheaper per generated frame, and each further phase of an
   interval costs only the render; motion that bends within an interval is followed less closely.
6. `repair` is off by default; 1 or 2 add work once per source pair.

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
  reference host: a canvas in the preferred format (`bgra8unorm`), kernels warmed up before playback, a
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
| `option k: 4 is not 0 (auto) or 1..=3` and the like | an option out of range; the field is named |
| in-betweens smear across a cut or after a seek | the host pushed across a cut with scene cuts off, or did not reset after a seek (see Events) |
| the first build takes seconds | the autotune at a new size: persist it (`tune_cache` natively, the `tune` option in the browser) or turn `autotune` off |
| fences or window grids wobble during camera pans | `repair` is 0 (the default); use 1, or 2 for drawn content |
| anime characters stutter while the background pans smoothly | animation on twos: use video mode with `cadence` |
| scan lines, a CRT mask or a dot pattern flickers, bends or fades in the generated frames | it was drawn before the engine; draw it over the engine's frames ([What to draw after the engine](#what-to-draw-after-the-engine)) |
| a HUD or subtitles are dragged along with the motion | turn on `static_protection`, or paint the host's `protection_mask` |
