#![cfg(windows)]
use flyhigh_engine::interop::{
    d3d11_import_supported, d3d11_shared_output, d3d11_shared_texture, import_d3d11_fence_dx12, signal_dx12,
    SharedTexture,
};
use flyhigh_engine::vulkan_interop::{import_d3d11_fence, signal};
use flyhigh_engine::{Engine, EngineOptions, Model, Session, SessionOptions};
use std::path::PathBuf;
use windows::core::{Interface, PCWSTR};
use windows::Win32::Graphics::Direct3D::D3D_DRIVER_TYPE_UNKNOWN;
use windows::Win32::Graphics::Direct3D11::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1, IDXGIResource1, DXGI_ADAPTER_FLAG_SOFTWARE,
    DXGI_SHARED_RESOURCE_READ, DXGI_SHARED_RESOURCE_WRITE,
};

const W: u32 = 256;
const H: u32 = 192;

fn frame(dx: f32) -> Vec<u8> {
    let mut v = vec![0u8; (W * H * 4) as usize];
    for y in 0..H {
        for x in 0..W {
            let u = (x as f32 - dx) * 0.07;
            let w = y as f32 * 0.05;
            let o = ((y * W + x) * 4) as usize;
            v[o] = (128.0 + 100.0 * u.sin()) as u8;
            v[o + 1] = (128.0 + 100.0 * (u * 0.7 + w).cos()) as u8;
            v[o + 2] = (128.0 + 90.0 * (u + w).sin()) as u8;
            v[o + 3] = 255;
        }
    }
    v
}

fn mae(a: &[u8], b: &[u8]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.len() as f64
}

struct D3d {
    device: ID3D11Device,
    ctx: ID3D11DeviceContext,
}

impl D3d {
    /// On the engine's own GPU: a texture of another one is refused (`a_texture_of_another_gpu_is_refused_...`).
    fn new(engine: &wgpu::AdapterInfo) -> Option<D3d> {
        let adapter = adapters().into_iter().find(|a: &IDXGIAdapter1| {
            unsafe { a.GetDesc1() }.is_ok_and(|d| d.VendorId == engine.vendor && d.DeviceId == engine.device)
        })?;
        D3d::on(&adapter)
    }

    fn on(adapter: &IDXGIAdapter1) -> Option<D3d> {
        let (mut device, mut ctx) = (None, None);
        unsafe {
            D3D11CreateDevice(
                adapter,
                D3D_DRIVER_TYPE_UNKNOWN,
                windows::Win32::Foundation::HMODULE::default(),
                D3D11_CREATE_DEVICE_FLAG(0),
                None,
                D3D11_SDK_VERSION,
                Some(&mut device),
                None,
                Some(&mut ctx),
            )
        }
        .ok()?;
        Some(D3d { device: device?, ctx: ctx? })
    }

    fn shared(&self, rgba: &[u8]) -> (ID3D11Texture2D, isize) {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: W,
            Height: H,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
        };
        let mut tex = None;
        unsafe { self.device.CreateTexture2D(&desc, None, Some(&mut tex)) }.expect("CreateTexture2D");
        let tex = tex.expect("texture");
        unsafe { self.ctx.UpdateSubresource(&tex, 0, None, rgba.as_ptr() as *const _, W * 4, 0) };
        // a staging copy mapped for reading waits for the GPU: the shared texture is complete when we hand it over
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };
        let mut staging = None;
        unsafe { self.device.CreateTexture2D(&staging_desc, None, Some(&mut staging)) }.expect("staging");
        let staging = staging.expect("staging texture");
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            self.ctx.CopyResource(&staging, &tex);
            self.ctx.Flush();
            self.ctx.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).expect("Map");
            self.ctx.Unmap(&staging, 0);
        }
        let res: IDXGIResource1 = tex.cast().expect("IDXGIResource1");
        let handle = unsafe {
            res.CreateSharedHandle(None, DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0, PCWSTR::null())
        }
        .expect("CreateSharedHandle");
        (tex, handle.0 as isize)
    }

    /// A shared texture the engine writes into, not yet written on this side.
    fn output(&self) -> (ID3D11Texture2D, isize) {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: W,
            Height: H,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_SHADER_RESOURCE.0 | D3D11_BIND_UNORDERED_ACCESS.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: (D3D11_RESOURCE_MISC_SHARED.0 | D3D11_RESOURCE_MISC_SHARED_NTHANDLE.0) as u32,
        };
        let mut tex = None;
        unsafe { self.device.CreateTexture2D(&desc, None, Some(&mut tex)) }.expect("CreateTexture2D");
        let tex = tex.expect("texture");
        let res: IDXGIResource1 = tex.cast().expect("IDXGIResource1");
        let handle = unsafe {
            res.CreateSharedHandle(None, DXGI_SHARED_RESOURCE_READ.0 | DXGI_SHARED_RESOURCE_WRITE.0, PCWSTR::null())
        }
        .expect("CreateSharedHandle");
        (tex, handle.0 as isize)
    }

    fn fence(&self) -> (ID3D11Fence, isize) {
        let device: ID3D11Device5 = self.device.cast().expect("ID3D11Device5");
        let mut fence: Option<ID3D11Fence> = None;
        unsafe { device.CreateFence(0, D3D11_FENCE_FLAG_SHARED, &mut fence) }.expect("CreateFence");
        let fence = fence.expect("fence");
        let handle =
            unsafe { fence.CreateSharedHandle(None, windows::Win32::Foundation::GENERIC_ALL.0, PCWSTR::null()) }
                .expect("fence CreateSharedHandle");
        (fence, handle.0 as isize)
    }

    /// The texture's bytes once `fence` reaches `value`, read on this device.
    fn read_after(&self, tex: &ID3D11Texture2D, fence: &ID3D11Fence, value: u64) -> Vec<u8> {
        let ctx: ID3D11DeviceContext4 = self.ctx.cast().expect("ID3D11DeviceContext4");
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { tex.GetDesc(&mut desc) };
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
            ..desc
        };
        let mut staging = None;
        unsafe { self.device.CreateTexture2D(&staging_desc, None, Some(&mut staging)) }.expect("staging");
        let staging = staging.expect("staging texture");
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        let mut out = vec![0u8; (W * H * 4) as usize];
        unsafe {
            ctx.Wait(fence, value).expect("Wait");
            ctx.CopyResource(&staging, tex);
            ctx.Map(&staging, 0, D3D11_MAP_READ, 0, Some(&mut mapped)).expect("Map");
            for y in 0..H as usize {
                let row = std::slice::from_raw_parts(
                    (mapped.pData as *const u8).add(y * mapped.RowPitch as usize),
                    W as usize * 4,
                );
                out[y * W as usize * 4..(y + 1) * W as usize * 4].copy_from_slice(row);
            }
            ctx.Unmap(&staging, 0);
        }
        out
    }
}

/// An engine on `backend` that imports D3D11 textures and a D3D11 device on its GPU; None (the test skips) elsewhere.
/// DX12 falls back to WARP, the software adapter, where there is no GPU.
fn setup(backend: wgpu::Backends) -> Option<(Engine, D3d)> {
    let opts = EngineOptions { backend: Some(backend), ..EngineOptions::default() };
    let engine = match Engine::new(&opts).or_else(|e| match backend {
        wgpu::Backends::DX12 => Engine::new(&EngineOptions { adapter: Some("basic render".into()), ..opts.clone() }),
        _ => Err(e),
    }) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("skipped: no {backend:?} engine ({e:#})");
            return None;
        }
    };
    if !d3d11_import_supported(&engine) {
        eprintln!("skipped: {} cannot import D3D11 textures", engine.info().name);
        return None;
    }
    eprintln!("engine on {} ({:?})", engine.info().name, engine.gpu().adapter.get_info().backend);
    let Some(d3d) = D3d::new(&engine.gpu().adapter.get_info()) else {
        eprintln!("skipped: no D3D11 device on {}", engine.info().name);
        return None;
    };
    Some((engine, d3d))
}

fn model() -> Model {
    Model::from_dir(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("models")).unwrap()
}

/// The rgba8 bytes of an engine texture with `COPY_SRC`.
fn read(engine: &Engine, tex: &wgpu::Texture) -> Vec<u8> {
    let gpu = engine.gpu();
    let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(W * H * 4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) },
        },
        tex.size(),
    );
    gpu.queue.submit([enc.finish()]);
    buf.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let bytes = buf.slice(..).get_mapped_range().expect("mapped").to_vec();
    bytes
}

/// The import alone, without the network: quick enough for the software adapter in CI.
#[test]
#[ignore]
fn d3d11_textures_round_trip() {
    round_trip(wgpu::Backends::VULKAN);
}

#[test]
#[ignore]
fn dx12_d3d11_textures_round_trip() {
    round_trip(wgpu::Backends::DX12);
}

fn round_trip(backend: wgpu::Backends) {
    let Some((engine, d3d)) = setup(backend) else { return };
    let (_keep, in_handle) = d3d.shared(&frame(0.0));
    // SAFETY: a live shared rgba8 texture of this size, kept alive by `_keep`
    let input = unsafe { d3d11_shared_texture(&engine, in_handle, &SharedTexture::rgba8(W, H)) }.expect("import");
    assert!(read(&engine, &input) == frame(0.0), "the engine reads an imported input as D3D11 wrote it");

    let (out_tex, out_handle) = d3d.output();
    let (fence, fence_handle) = d3d.fence();
    // SAFETY: a live shared rgba8 texture of this size with unordered access, kept alive by `out_tex`
    let output = unsafe { d3d11_shared_output(&engine, out_handle, &SharedTexture::rgba8(W, H)) }.expect("import");
    let want = frame(8.0);
    let layout = wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(W * 4), rows_per_image: Some(H) };
    engine.gpu().queue.write_texture(output.as_image_copy(), &want, layout, output.size());
    // SAFETY: a live shared fence of a D3D11 device on the engine's GPU, kept alive by `fence`
    if backend == wgpu::Backends::DX12 {
        let fence12 = unsafe { import_d3d11_fence_dx12(&engine, fence_handle) }.expect("import the fence");
        signal_dx12(&engine, &fence12, 1).unwrap();
    } else {
        let semaphore = unsafe { import_d3d11_fence(&engine, fence_handle) }.expect("import the fence");
        signal(&engine, &semaphore, 1).unwrap();
    }
    assert!(d3d.read_after(&out_tex, &fence, 1) == want, "D3D11 reads what the engine wrote, after the fence");
}

#[test]
#[ignore]
fn a_d3d11_texture_feeds_the_engine_without_a_copy() {
    feeds(wgpu::Backends::VULKAN);
}

#[test]
#[ignore]
fn dx12_a_d3d11_texture_feeds_the_engine_without_a_copy() {
    feeds(wgpu::Backends::DX12);
}

fn feeds(backend: wgpu::Backends) {
    let Some((engine, d3d)) = setup(backend) else { return };
    let (_keep_a, ha) = d3d.shared(&frame(0.0));
    let (_keep_b, hb) = d3d.shared(&frame(8.0));
    let desc = SharedTexture::rgba8(W, H);
    // SAFETY: both handles are live shared rgba8 textures of this size, kept alive by `_keep_a` and `_keep_b`
    let (ta, tb) = unsafe { (d3d11_shared_texture(&engine, ha, &desc), d3d11_shared_texture(&engine, hb, &desc)) };
    let (ta, tb) = (ta.expect("import a"), tb.expect("import b"));
    assert_eq!((ta.width(), ta.height(), ta.format()), (W, H, wgpu::TextureFormat::Rgba8Unorm));

    let model = model();
    let mut s = Session::new(&engine, &model, &SessionOptions::new(W, H)).unwrap();
    let a = s.add_input_texture(ta).unwrap();
    let b = s.add_input_texture(tb).unwrap();
    let out = s.add_output();
    s.pair(a, b).unwrap();
    s.mid(0.5, out).unwrap();
    let got = s.read_rgba(out).unwrap().block(engine.gpu()).unwrap();
    let (f0, f1, mid) = (frame(0.0), frame(8.0), frame(4.0));
    let (to_mid, to_f0, to_f1) = (mae(&got, &mid), mae(&got, &f0), mae(&got, &f1));
    eprintln!("imported D3D11 frames: MAE to the true middle {to_mid:.2}, to f0 {to_f0:.2}, to f1 {to_f1:.2}");
    assert!(
        to_mid < to_f0 && to_mid < to_f1 && to_mid < 6.0,
        "the in-between of two imported frames lies between them"
    );
    let wrong = s.add_input_texture(engine.gpu().output_texture(W, H));
    assert!(wrong.is_ok(), "an output-class texture is sampleable too");
    let small = engine.gpu().input_texture(64, 64);
    assert!(s.add_input_texture(small).is_err(), "a texture of another size is refused");
}

#[test]
#[ignore]
fn the_engine_writes_its_in_between_into_a_d3d11_texture() {
    writes(wgpu::Backends::VULKAN);
}

#[test]
#[ignore]
fn dx12_the_engine_writes_its_in_between_into_a_d3d11_texture() {
    writes(wgpu::Backends::DX12);
}

fn writes(backend: wgpu::Backends) {
    let Some((engine, d3d)) = setup(backend) else { return };
    let (out_tex, out_handle) = d3d.output();
    let (fence, fence_handle) = d3d.fence();
    let model = model();
    let mut s = Session::new(&engine, &model, &SessionOptions::new(W, H)).unwrap();
    let (a, b) = (s.add_input(), s.add_input());
    s.write_rgba(a, &frame(0.0)).unwrap();
    s.write_rgba(b, &frame(8.0)).unwrap();
    let own = s.add_output();
    // SAFETY: a live shared rgba8 texture of this size with unordered access, kept alive by `out_tex`
    let tex = unsafe { d3d11_shared_output(&engine, out_handle, &SharedTexture::rgba8(W, H)) }.expect("import");
    let imported = s.add_output_texture(tex).unwrap();
    s.pair(a, b).unwrap();
    s.mid(0.5, own).unwrap();
    s.mid(0.5, imported).unwrap();
    // SAFETY: a live shared fence of a D3D11 device on the engine's GPU, kept alive by `fence`
    if backend == wgpu::Backends::DX12 {
        let fence12 = unsafe { import_d3d11_fence_dx12(&engine, fence_handle) }.expect("import the fence");
        signal_dx12(&engine, &fence12, 1).unwrap();
    } else {
        let semaphore = unsafe { import_d3d11_fence(&engine, fence_handle) }.expect("import the fence");
        signal(&engine, &semaphore, 1).unwrap();
    }
    let got = d3d.read_after(&out_tex, &fence, 1);
    let want = s.read_rgba(own).unwrap().block(engine.gpu()).unwrap();
    let differ = got.iter().zip(&want).filter(|(x, y)| x != y).count();
    assert_eq!(differ, 0, "D3D11 reads the engine's in-between from its own texture, after the fence");
    assert!(mae(&got, &frame(4.0)) < 6.0, "and it is the in-between");
    let small = engine.gpu().output_texture(64, 64);
    assert!(s.add_output_texture(small).is_err(), "an output of another size is refused");
    assert!(s.add_output_texture(engine.gpu().input_texture(W, H)).is_err(), "an input-class texture is no output");
}

fn adapters() -> Vec<IDXGIAdapter1> {
    let Ok(factory) = (unsafe { CreateDXGIFactory1::<IDXGIFactory1>() }) else { return Vec::new() };
    (0..).map_while(|i| unsafe { factory.EnumAdapters1(i) }.ok()).collect()
}

/// The selector of a DXGI adapter's LUID, as `EngineOptions::adapter` takes it.
fn luid_of(adapter: &IDXGIAdapter1) -> String {
    let l = unsafe { adapter.GetDesc1() }.expect("GetDesc1").AdapterLuid;
    format!("luid:{:08x}{:08x}", l.HighPart as u32, l.LowPart)
}

/// A host that has a D3D11 device puts the engine on the same GPU by the device's LUID, through either backend that
/// reaches it, and imports its textures.
#[test]
#[ignore]
fn the_engine_runs_on_the_gpu_a_luid_names() {
    for backend in [wgpu::Backends::VULKAN, wgpu::Backends::DX12] {
        for adapter in adapters() {
            let luid = luid_of(&adapter);
            let opts =
                EngineOptions { backend: Some(backend), adapter: Some(luid.clone()), ..EngineOptions::default() };
            let engine = match Engine::new(&opts) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("{backend:?} {luid}: no engine ({e:#})");
                    continue;
                }
            };
            let info = engine.info();
            eprintln!("{backend:?} {luid}: {} ({:?})", info.name, info.adapter);
            assert_eq!(info.adapter.selector, luid, "the engine is on the GPU the LUID names and reports it");
            let Some(d3d) = D3d::on(&adapter) else { continue };
            if !d3d11_import_supported(&engine) {
                continue;
            }
            let (_keep, handle) = d3d.shared(&frame(0.0));
            // SAFETY: a live shared rgba8 texture of this size, kept alive by `_keep`
            let tex = unsafe { d3d11_shared_texture(&engine, handle, &SharedTexture::rgba8(W, H)) };
            assert!(read(&engine, &tex.expect("import on the same GPU")) == frame(0.0));
        }
    }
}

/// A texture of another GPU than the engine's is refused with both GPUs named, not imported into garbage or an
/// out-of-memory error. Needs two adapters (a GPU and WARP, the software one, count).
#[test]
#[ignore]
fn a_texture_of_another_gpu_is_refused_with_both_named() {
    let all = adapters();
    // two software adapters share their textures: one of the two has to be a GPU
    let software =
        |a: &IDXGIAdapter1| unsafe { a.GetDesc1() }.is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0);
    let Some((theirs, ours)) = all
        .iter()
        .find_map(|a| Some((a, all.iter().find(|b| luid_of(b) != luid_of(a) && !(software(a) && software(b)))?)))
    else {
        eprintln!("skipped: no GPU beside another adapter");
        return;
    };
    for backend in [wgpu::Backends::VULKAN, wgpu::Backends::DX12] {
        let opts = EngineOptions { backend: Some(backend), adapter: Some(luid_of(ours)), ..EngineOptions::default() };
        let (Ok(engine), Some(d3d)) = (Engine::new(&opts), D3d::on(theirs)) else { continue };
        if !d3d11_import_supported(&engine) {
            continue;
        }
        let (_keep, handle) = d3d.shared(&frame(0.0));
        // SAFETY: a live shared rgba8 texture of this size on the other GPU, kept alive by `_keep`
        let err = unsafe { d3d11_shared_texture(&engine, handle, &SharedTexture::rgba8(W, H)) }.unwrap_err();
        let message = format!("{err:#}");
        eprintln!("{backend:?}: {message}");
        assert!(message.contains("another GPU"), "{message}");
        assert!(message.contains(&luid_of(theirs)[5..]) && message.contains(&luid_of(ours)[5..]), "{message}");
    }
}
