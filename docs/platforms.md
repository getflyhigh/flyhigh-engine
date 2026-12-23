# Platforms

What the engine runs on, verified, with the date and the machine. "Supported" here means: the kernels pass the
self-tests and the full-graph parity against the PyTorch golden of the model shipped then on that backend, and the
numbers below were measured there. Anything else is listed as what it is.

Rig for the hand measurements: Windows 11, NVIDIA GeForce RTX 4060 Ti, 240 Hz display; Vulkan driver 610.88, D3D12
driver 32.0.16.1088; the FlyHighFG model shipped then, 1280 x 720 frames at the 856 x 480 rung, repair 1. Parity:
that model's golden (K 2, t 0.5), flow L1 in network pixels and render PSNR against torch. FlyHighFG as shipped since
0.15.0 (`models/`) against its own golden on an RTX 4090, Vulkan, 2026-12-10: flow 0.0016 px, 72.60 dB with
cooperative matrices, 72.55 dB on the portable kernels.

## Where it runs, at a glance (0.25.0, 2026-12-19)

Three kinds of answer. **Works**: run or measured on that hardware. **CI only**: passes on a virtual or software
device, never on the real thing. **Not verified**: nothing in the engine is written for one vendor, but nobody has run
it there for us; a report from any such row is welcome.

| Where | Status | What that rests on |
|---|---|---|
| NVIDIA RTX 20 to RTX 50, Vulkan (Linux, Windows) | works | the whole test suite on an RTX 4090 for every release; RTX 2060, 3050, 3060 and 4060 at 0.20; daily use on an RTX 4060 Ti; an RTX 5070 Ti by a contributor |
| NVIDIA GTX 10 and GTX 16, Vulkan | works | the whole suite of 0.25.0 on a GTX 1060 6GB (no tensor cores, no shader-f16: the f32 kernels); GTX 1060 3GB, 1070, 1660 Super and 1660 Ti at 0.20. What it costs there: [performance.md](performance.md) |
| NVIDIA on DX12 (Windows) | works | measured below; D3D11 textures shared into the engine in daily use. New in 0.25.0 and run on a software adapter only: the engine by LUID, HDR textures through the D3D11 import |
| AMD Radeon | works on one integrated chip | a contributor's laptop with a Radeon 890M, on Vulkan and on DX12: his runs and timings stand behind several merged changes; two of the D3D11 import tests hang there, not looked at yet. In Chrome the extension runs on an RDNA 4 card (a user's log). No desktop Radeon run natively |
| Intel Arc and integrated Intel | not verified | no run of ours |
| Apple silicon, Metal | CI only | every GPU test passes on GitHub's macOS runner, a virtual GPU; no real Mac measured. A pair under timestamp queries is not sliced there |
| Software Vulkan (lavapipe), software DX12 (WARP) | CI only | correct, far too slow to use |
| Android | runs, far too slow on a TV | built for 32-bit ARM and run on a TV with a Mali-G52 (Android 11, Vulkan 1.1, no timestamp queries, 2026-12-19): it starts and makes frames, at about half a second a source frame on a 640x360 picture with the lightest stage of FlyHighFG2s. Framegen Android ([projects.md](projects.md)) runs the engine on phones; no numbers of ours there |
| iOS, native | not built by us | in a browser it works: the next table |
| OpenGL | not a target | the row in the next table says why |

| Browser | Status | What that rests on |
|---|---|---|
| Chrome and Edge on Windows | works | the extension's main target, measured on an RTX 4060 Ti at 240 Hz |
| Chrome on Linux | works | run for every release on an RTX 4090 (Vulkan underneath) |
| Firefox 142 and later on Windows | works | the same 240 Hz machine; the extension keeps fixed settings there (no stage search) and no HDR canvas |
| Safari and Chrome on iPhone | works | the web demo run by hand on an iPhone (2026-12-23), in both; every browser on iOS is the same WebKit |
| Firefox on Linux and macOS, Safari and Chrome on macOS, Chrome on Android and ChromeOS | not verified | |

The tables below are the dated measurements behind the "works" rows.

## Native backends (wgpu)

| Backend | Date | Kernel class | Parity | GPU time at 720p | Notes |
|---|---|---|---|---|---|
| Vulkan | 2026-11-02 | `tc-f16` (cooperative matrices, shader-f16, subgroups, timestamps) | flow 0.0037 px, 72.1 dB | pair 1.47 ms, generated frame 0.60 ms (texture path); 2.08 ms per frame on the plan-session path at K 1, 2.40 at K 2, 2.70 at K 3 | the reference backend; a plan builds in 0.86 s with the autotune, 10 ms after |
| DX12 | 2026-11-02 | `portable-f16` with DXC (shader-f16, subgroups, timestamps; no cooperative matrices exposed) | flow 0.0036 px, 72.2 dB (f32 path: 0.0033 px, 84.1 dB) | pair 1.76 ms, generated frame 0.74 ms (autotuned, texture path; the f32 path 1.71 / 0.74); 2.54 ms per frame on the plan-session path at K 1 | wgpu compiles HLSL through `dxcompiler.dll` (with `dxil.dll` beside it) when it finds one: beside the engine's own module or the executable, at `EngineOptions::dxc_path`, or on the DLL search path. The Windows release archive ships both DLLs beside `flyhigh.dll` and `flyhigh-dev`; for a checkout, `sh tools/fetch_dxc.sh` puts the pinned Microsoft release (v1.9.2609) in `target/release`, and the Windows SDK ships one too. The kernel set of that date (24 kernels) then compiles in 4 s and a plan with the autotune builds in 9.6 s (Vulkan: 16 ms and 0.86 s). Without the DLL wgpu falls back to FXC, `portable-f32` only: 139 s for the kernel set (`tconv32` alone 78 s), 460 s for the first autotuned plan, pair 2.30 / mid 0.95 ms with fixed routing. `DeviceInfo::shader_compiler` reports which one loaded |
| Metal | 2026-11-01 | `portable-f16` (the cooperative-matrix feature is exposed with 8 x 8 tiles only, which the kernels do not use) | CI: the GPU tests and the golden plans pass on the GitHub macOS runner | not measured on a real Mac | numbers wanted from an Apple GPU |
| Vulkan on lavapipe (software) | 2026-11-02 | `portable-f32` | CI: the golden plans and the GPU smoke tests pass on every push | not meaningful | the structure check of every change |
| OpenGL | | | | | not a target: the kernels need compute shaders with large storage buffers, rgba8 storage textures and 16 KB of workgroup storage, which wgpu's GL backend offers only in part (GLES 3.1 / GL 4.3 with gaps), and no platform that lacks Vulkan, D3D12 or Metal is one the engine aims at |

## Browsers (WebGPU)

| Browser | Date | Kernel class | Result | Notes |
|---|---|---|---|---|
| Chrome 156 (Windows, D3D12 underneath) | 2026-11-02 | `portable-f16` (shader-f16, timestamp-query, bgra8unorm-storage, subgroups) | the reference web host: 95 presents/s at Auto from 24 fps anime, no drops, no penalties; the extension's recorded session replays in the tests (`crates/flyhigh-engine/tests/traces/chrome-anime-auto.json`) | all kernels compile in 1.8 s in parallel |
| Edge | | the same engine as Chrome | not measured separately | |
| Firefox 159 (Windows) | 2026-11-02 | `portable-f16` (shader-f16, timestamp-query, bgra8unorm-storage; no subgroups) | the reference web host: 97 presents/s at Auto, a minute without a compositor stall (`crates/flyhigh-engine/tests/traces/firefox-refhost-auto.json`) | three host rules, all in the engine or its adapter: presents at least 7 ms apart (the compositor stalls 40 to 90 ms below that; the Pacer option `min_present_interval_ms`), kernels warmed up before playback (pipelines compile serially in the GPU process, 0.1 to 2 s each), an empty submit every millisecond while a readback is pending (mapAsync resolves only on GPU polls, 70 to 100 ms otherwise). `copyExternalImageToTexture` rejects `<video>`: the host blits through `importExternalTexture` |
| Safari on iPhone | 2026-12-23 | not recorded | the web demo runs and generates up to the display's 120 Hz, in Safari and in Chrome (WebKit both) | run by hand, no parity run there |
| Safari on macOS | | | not measured (needs a Mac) | |

## Interop

| Path | Date | Result |
|---|---|---|
| D3D11 shared texture into the Vulkan engine (Windows) | 2026-11-02 | `interop::d3d11_shared_texture`: two frames written by a D3D11 device, imported without a copy, their in-between at MAE 0.26 to the true middle (the same as uploaded frames); the 4060 Ti exposes `VK_KHR_external_memory_win32` |
| Another Vulkan device's memory and semaphores (Windows, Linux) | 2026-11-16 | `vulkan_interop`: a host device of its own on the same GPU writes two frames into exported buffers and signals a timeline semaphore; the engine waits for it, generates and signals back; the in-between is byte for byte the one from uploaded frames (4060 Ti, `tests/interop_vulkan.rs`). The engine enables `VK_KHR_external_memory_*` and `VK_KHR_external_semaphore_*` whenever the adapter has both |
| D3D12 shared handles, Vulkan external memory on Android, Metal IOSurface | | open |

## Mobile

Android (Vulkan): `cargo build --release -p flyhigh-cli --target armv7-linux-androideabi` with the NDK's clang as the
linker builds as it is; the one run is the TV in the table above. iOS (Metal): not built by us. In mobile
browsers: an iPhone runs the web demo (the browser table above); Chrome on Android is not measured.

## Reproducing

```sh
flyhigh-dev selftest                                 # kernels and the full-graph parity (FlyHighFG's golden)
FH_BACKEND=dx12 flyhigh-dev selftest                 # the same on another backend; FH_PRECISION=f32 forces the f32 path
flyhigh-dev bench 1280 720 --internal 856x480        # GPU time per generated frame, plan-session path, K 1 / 2 / 3
flyhigh-dev texbench 1280 720                        # the texture path: pair and generated frame apart
sh tools/fetch_dxc.sh target/release                 # Windows, DX12: the DXC DLLs beside flyhigh-dev (else FXC)
```

The browser numbers come from the reference web host (`examples/web/`, run as [development.md](development.md)
says); the recorded sessions in `crates/flyhigh-engine/tests/traces/` replay in `cargo test`.
