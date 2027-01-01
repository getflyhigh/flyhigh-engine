# Recorded host traces (`trace v1`)

Sessions recorded from real hosts and replayed through the Pacer in `crates/flyhigh-engine/tests/pacer.rs`. Each
file is the host's events only (ticks, source frames with their interval kind, GPU cost samples, mode changes), so a
replay is a pure function of the file: the same decisions on every machine, with no GPU.

| File | Host | Session |
|---|---|---|
| `chrome-anime-auto.json` | Chrome 156, 240 Hz display, RTX 4060 Ti | the Framegen extension on the engine runtime, 1080p anime fixture (`anime_1080_12m.webm`, 24 fps), Auto, 720p network, 30 s after a 1 s warm-up. The extension measured 101.7 presents/s, 0 drops, factor up to 6 |
| `firefox-anime-auto.json` | Firefox 159, the same display and GPU | the same session; the 7 ms present limit caps the capacity at 142.86 Hz, so the factor peaks at 5. The extension measured 91.8 presents/s, 0.1 drops/s |
| `player-anime-auto.json` + `.report.json` | the reference native host (`examples/player`, a window with timer ticks at the monitor's 240 Hz), Vulkan on the 4060 Ti | 12 s of the same video, Auto, GPU costs from timestamp queries (pair 1.37 ms, mid 0.25 ms): factor up to 5, about 106 presents/s, no drops. The player wrote its own report next to the trace and the replay reproduces it byte for byte |
| `firefox-refhost-auto.json` | Firefox 159, the same display and GPU | the reference web host (`examples/web`, nothing on the page but the Stream and the Pacer), 60 s of the same video, Auto: no compositor stalls in a minute, one drop, about 84 presents/s. The extension's remaining Firefox stalls are therefore its own page work, not the engine or WebGPU |
| `desktop-drag-low-latency.json` | a desktop capture host, monitor capture at 1920x1080 on a 240 Hz display | a window dragged across the desktop for 8.4 s, Auto with low latency, nothing generated (factor 1). The capture delivers a frame per change: the window moves every 16 ms and two or three frames 4 ms apart come in between, so the decoded cadence changes 7 times. On 0.7.0 each change cleared the queue: 18 of 979 frames never shown, uncounted |
| `desktop-idle-drag-low-latency.json` | the same kind of host and display (monitor capture at 1920x1080, 240 Hz, FlyHigh 0.8.0) | 16.6 s: 3 s with nothing moving, then a window dragged for 1.5 s, four times. Auto with low latency, nothing generated (factor 1). Through 0.8.0 each frame waited 25 to 47 ms for its tick, and the first frames of each drag stood 35 ms |
| `video-capture-60fps-x8-low-latency.json` | a desktop capture host, a browser window playing 60 fps video, 240 Hz display, RTX 4060 Ti | 9.7 s at fixed x8 with low latency, the GPU costs of the session. The capture hands over frames 4 to 21 ms apart on the display's ticks, 13 ms on average. Through 0.17.0 the source rate changed 14 times, each change moving the output grid |
| `desktop-idle-drag-x2-low-latency.json` | a desktop capture host, monitor capture at 1920x1080, 240 Hz, FlyHigh 0.8.1, RTX 4060 Ti | the first 36 s of a session: windows dragged after rests of 1 to 6 s, Auto up to x2 with low latency. Some frames reach the host 10 to 20 ms after their capture timestamps. Through 0.8.1 the first frames of a drag waited 25 ms on average for their tick (p95 39) |
| `video-gap-x2.json` | none: written by hand, 37 events | 24 fps on 60 Hz at a fixed x2 in video mode, with one gap of 170 ms. Through 0.26.0 the in-between that leads up to a frame came after the frame |

Recorded 2026-11-01 (the player's session again 2026-11-09, for the even pacing) through the browser harness: the extension's product-bench bridge (`trace` command), the
reference web host's `window.fhHost.trace()` and the player's `trace=` option. Times
are rounded to 0.01 ms. `desktop-idle-drag-low-latency.json` and `desktop-idle-drag-x2-low-latency.json` were recorded 2026-12-04 by a desktop capture host through
`fh_pacer_record`. A new host finding becomes a trace here and an assertion in the tests.
