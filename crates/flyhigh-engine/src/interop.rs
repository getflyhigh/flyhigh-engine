//! External texture interop (ARCHITECTURE.md): textures another API produced, imported into the engine's device
//! without a copy, so a capture or a game hands frames over on the GPU. Windows: a D3D11 texture shared through an
//! NT handle (`D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE`, `IDXGIResource1::CreateSharedHandle`)
//! into the Vulkan device through `VK_KHR_external_memory_win32`, or into the DX12 device through
//! `ID3D12Device::OpenSharedHandle`. The engine requests the Vulkan feature whenever the adapter has it;
//! `d3d11_import_supported` says whether this device can.
//!
//! Synchronisation is the host's: D3D11 writes must be complete before the engine samples an input (flush and wait
//! on the D3D11 side), and D3D11 reads an output after the engine wrote it: the host signals a shared `ID3D11Fence`
//! from the engine's queue (Vulkan: `vulkan_interop::import_d3d11_fence`, then `vulkan_interop::signal`; DX12:
//! `import_d3d11_fence_dx12`, then `signal_dx12`) and waits on it in D3D11. The engine only reads imported inputs, so the image layout Vulkan settles on is kept across later D3D11
//! writes. Import a texture before D3D11 first writes it: NVIDIA's driver counts one written before the import twice
//! in the process's video memory.
use crate::Engine;
use anyhow::{Context, Result};
use windows::Win32::Foundation::{HANDLE, LUID};
use windows::Win32::Graphics::Direct3D12::{ID3D12Fence, ID3D12Resource};
use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4};

/// What the shared texture is: its size and one of `Rgba8Unorm` / `Bgra8Unorm`, or for HDR frames (`Frames`)
/// `Rgba16Float` (DXGI `R16G16B16A16_FLOAT`) / `Rgb10a2Unorm` (DXGI `R10G10B10A2_UNORM`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedTexture {
    pub width: u32,
    pub height: u32,
    pub format: wgpu::TextureFormat,
}

impl SharedTexture {
    pub fn rgba8(width: u32, height: u32) -> SharedTexture {
        SharedTexture { width, height, format: wgpu::TextureFormat::Rgba8Unorm }
    }
}

/// Whether the engine's device can import D3D11 shared textures: the Vulkan backend with external memory, or DX12.
pub fn d3d11_import_supported(engine: &Engine) -> bool {
    let gpu = engine.gpu();
    match gpu.adapter.get_info().backend {
        wgpu::Backend::Vulkan => gpu.device.features().contains(wgpu::Features::VULKAN_EXTERNAL_MEMORY_WIN32),
        wgpu::Backend::Dx12 => true,
        _ => false,
    }
}

/// Imports the D3D11 texture behind `handle` (an NT shared handle, as `isize`) as a texture the engine samples and
/// copies from (`TEXTURE_BINDING | COPY_SRC`). The texture stays valid while the handle's resource lives; add it to a
/// session or a stream with `add_input_texture`.
///
/// # Safety
/// `handle` is an NT handle to a shared D3D11 texture on the engine's GPU, `desc` matches it, and the texture outlives
/// the returned one.
pub unsafe fn d3d11_shared_texture(engine: &Engine, handle: isize, desc: &SharedTexture) -> Result<wgpu::Texture> {
    use wgpu::TextureFormat as F;
    anyhow::ensure!(
        matches!(desc.format, F::Rgba8Unorm | F::Bgra8Unorm | F::Rgba16Float | F::Rgb10a2Unorm),
        "shared texture format {:?}: rgba8unorm, bgra8unorm, rgba16float or rgb10a2unorm",
        desc.format
    );
    let uses = wgpu::TextureUses::RESOURCE | wgpu::TextureUses::COPY_SRC;
    let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
    unsafe { import(engine, handle, desc, uses, usage) }
}

/// Imports the D3D11 texture behind `handle` as an output the engine writes the in-betweens into, no copy: rgba8unorm
/// (HDR frames: rgba16float, or rgb10a2unorm where the device writes it from a compute shader), created in D3D11 with `D3D11_BIND_UNORDERED_ACCESS` (the render writes it as a storage texture) beside
/// `D3D11_BIND_SHADER_RESOURCE`. Add it to a session or a stream with `add_output_texture`.
///
/// # Safety
/// As `d3d11_shared_texture`.
pub unsafe fn d3d11_shared_output(engine: &Engine, handle: isize, desc: &SharedTexture) -> Result<wgpu::Texture> {
    use wgpu::TextureFormat as F;
    anyhow::ensure!(
        matches!(desc.format, F::Rgba8Unorm | F::Rgba16Float | F::Rgb10a2Unorm),
        "shared output format {:?}: rgba8unorm, rgba16float or rgb10a2unorm",
        desc.format
    );
    anyhow::ensure!(
        crate::hdr::writes(engine.gpu(), desc.format),
        "shared output format {:?}: this device cannot write it from a compute shader",
        desc.format
    );
    let uses = wgpu::TextureUses::RESOURCE
        | wgpu::TextureUses::STORAGE_READ_ONLY
        | wgpu::TextureUses::STORAGE_WRITE_ONLY
        | wgpu::TextureUses::STORAGE_READ_WRITE
        | wgpu::TextureUses::COPY_SRC
        | wgpu::TextureUses::COPY_DST;
    unsafe { import(engine, handle, desc, uses, crate::gen_tex::OUTPUT_USAGE) }
}

fn luid_u64(l: LUID) -> u64 {
    (u64::from(l.HighPart as u32) << 32) | u64::from(l.LowPart)
}

/// The LUID of a DX12 adapter's GPU.
pub(crate) fn dx12_luid(adapter: &wgpu::Adapter) -> Option<u64> {
    let hal = unsafe { adapter.as_hal::<wgpu::hal::api::Dx12>() }?;
    let desc = unsafe { hal.raw_adapter().GetDesc2() }.ok()?;
    Some(luid_u64(desc.AdapterLuid))
}

/// Microsoft's software rasterizer (the Basic Render Driver), by its PCI ids: a machine without a GPU lists it more
/// than once, not always flagged as software, and its adapters share their textures.
fn basic_render(vendor: u32, device: u32) -> bool {
    (vendor, device) == (0x1414, 0x8c)
}

/// The LUID of the GPU a shared resource's NT handle belongs to, that GPU's name and whether it is the software
/// rasterizer.
fn shared_resource_adapter(handle: isize) -> Option<(u64, String, bool)> {
    let factory: IDXGIFactory4 = unsafe { CreateDXGIFactory1() }.ok()?;
    let luid = unsafe { factory.GetSharedResourceAdapterLuid(HANDLE(handle as *mut _)) }.ok()?;
    let desc = unsafe { factory.EnumAdapterByLuid::<IDXGIAdapter1>(luid) }.and_then(|a| unsafe { a.GetDesc1() }).ok();
    let name = desc
        .as_ref()
        .map(|d| String::from_utf16_lossy(&d.Description).trim_end_matches('\0').to_string())
        .unwrap_or_default();
    let software = desc.as_ref().is_some_and(|d| basic_render(d.VendorId, d.DeviceId));
    Some((luid_u64(luid), name, software))
}

/// A texture of another GPU than the engine's cannot be imported: the error names both. The software rasterizer's
/// adapters are let through whatever their LUIDs.
fn same_gpu(engine: &Engine, handle: isize) -> Result<()> {
    let (Some(ours), Some((theirs, name, software))) = (engine.gpu().identity.luid, shared_resource_adapter(handle))
    else {
        return Ok(());
    };
    let ours_info = engine.gpu().adapter.get_info();
    let both_software = software && basic_render(ours_info.vendor, ours_info.device);
    anyhow::ensure!(
        ours == theirs || both_software,
        "the texture is on another GPU: {name} (luid:{theirs:016x}), the engine on {} (luid:{ours:016x}); create \
         the engine with adapter \"luid:{theirs:016x}\" to share textures with it",
        engine.gpu().name
    );
    Ok(())
}

unsafe fn import(
    engine: &Engine,
    handle: isize,
    desc: &SharedTexture,
    uses: wgpu::TextureUses,
    usage: wgpu::TextureUsages,
) -> Result<wgpu::Texture> {
    anyhow::ensure!(handle != 0, "shared texture handle is null");
    anyhow::ensure!(
        d3d11_import_supported(engine),
        "this device cannot import D3D11 textures (DX12, or Vulkan with VK_KHR_external_memory_win32)"
    );
    same_gpu(engine, handle)?;
    let device = &engine.gpu().device;
    let size = wgpu::Extent3d { width: desc.width, height: desc.height, depth_or_array_layers: 1 };
    let wgpu_desc = wgpu::TextureDescriptor {
        label: Some("fh_imported"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: desc.format,
        usage,
        view_formats: &[],
    };
    if engine.gpu().adapter.get_info().backend == wgpu::Backend::Dx12 {
        let hal_tex = unsafe {
            let hal = device.as_hal::<wgpu::hal::api::Dx12>().context("the engine device is not DX12")?;
            let mut resource: Option<ID3D12Resource> = None;
            hal.raw_device()
                .OpenSharedHandle(HANDLE(handle as *mut _), &mut resource)
                .context("opening the D3D11 texture in D3D12")?;
            let resource = resource.context("OpenSharedHandle gave no resource")?;
            wgpu::hal::dx12::Device::texture_from_raw(resource, desc.format, wgpu::TextureDimension::D2, size, 1, 1)
        };
        // a resource another device shares starts in the common state, which is what wgpu takes uninitialized for
        return Ok(unsafe {
            device.create_texture_from_hal::<wgpu::hal::api::Dx12>(
                hal_tex,
                &wgpu_desc,
                wgpu::TextureUses::UNINITIALIZED,
            )
        });
    }
    let hal_desc = wgpu::hal::TextureDescriptor {
        label: Some("fh_imported"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: desc.format,
        usage: uses,
        memory_flags: wgpu::hal::MemoryFlags::empty(),
        view_formats: vec![],
    };
    let hal_tex = unsafe {
        let hal = device.as_hal::<wgpu::hal::api::Vulkan>().context("the engine device is not Vulkan")?;
        hal.texture_from_d3d11_shared_handle(windows::Win32::Foundation::HANDLE(handle as *mut _), &hal_desc)
            .map_err(|e| anyhow::anyhow!("importing the D3D11 texture: {e:?}"))?
    };
    // after wgpu's first transition an input is only read here, so later D3D11 writes land in a layout Vulkan keeps
    Ok(unsafe {
        device.create_texture_from_hal::<wgpu::hal::api::Vulkan>(hal_tex, &wgpu_desc, wgpu::TextureUses::UNINITIALIZED)
    })
}

/// A shared `ID3D11Fence` opened on the engine's DX12 device; `signal_dx12` sets it from the engine's queue.
pub struct D3d12Fence(ID3D12Fence);

/// Opens the D3D11 fence behind `handle` (an NT handle from `ID3D11Fence::CreateSharedHandle`, created with
/// `D3D11_FENCE_FLAG_SHARED`) on the engine's DX12 device.
///
/// # Safety
/// `handle` is an NT handle to a shared fence of a D3D11 device on the engine's GPU.
pub unsafe fn import_d3d11_fence_dx12(engine: &Engine, handle: isize) -> Result<D3d12Fence> {
    anyhow::ensure!(handle != 0, "shared fence handle is null");
    let device = &engine.gpu().device;
    let mut fence: Option<ID3D12Fence> = None;
    unsafe {
        let hal = device.as_hal::<wgpu::hal::api::Dx12>().context("the engine device is not DX12")?;
        hal.raw_device().OpenSharedHandle(HANDLE(handle as *mut _), &mut fence).context("opening the D3D11 fence")?;
    }
    Ok(D3d12Fence(fence.context("OpenSharedHandle gave no fence")?))
}

/// Sets `fence` to `value` once every earlier submit of the engine is done.
pub fn signal_dx12(engine: &Engine, fence: &D3d12Fence, value: u64) -> Result<()> {
    let queue = &engine.gpu().queue;
    // writes staged on the queue reach the D3D12 queue only with a submission, and the fence must follow them too
    queue.submit([]);
    // SAFETY: the raw queue is only asked to signal after the work wgpu already submitted on it
    unsafe {
        let hal = queue.as_hal::<wgpu::hal::api::Dx12>().context("the engine queue is not DX12")?;
        hal.as_raw().Signal(&fence.0, value).context("signalling the fence")?;
    }
    Ok(())
}
