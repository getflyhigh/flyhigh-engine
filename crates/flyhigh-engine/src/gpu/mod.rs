//! The GPU context: device, queue, compiled pipelines, the buffer arena and the autotune table.

pub mod alloc;
pub mod device;
pub mod dxc;
pub mod exec;
pub mod memory;
pub mod pipeline;
pub mod readback;
pub mod timing;

use crate::TuneTable;
use memory::{Buffer, Charge, Memory};
use std::collections::HashMap;
use std::rc::Rc;

pub struct Gpu {
    pub f32_mode: bool,
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub p: std::cell::RefCell<HashMap<&'static str, Rc<wgpu::ComputePipeline>>>,
    pub zero: Rc<Buffer>,
    pub ones: Rc<Buffer>,
    pub name: String,
    pub coop: bool,
    pub autotune: bool,
    pub tune: std::cell::RefCell<TuneTable>,
    pub tune_file: Option<std::path::PathBuf>,
    pub(crate) memory: Memory,
    pub(crate) live: std::cell::RefCell<Vec<std::rc::Weak<Charge>>>,
    pub bgra_storage: bool,
    pub timestamps: bool,
    pub ts_inside: bool, // + TIMESTAMP_QUERY_INSIDE_ENCODERS (native): per-step profile_plan
    pub(crate) timing: std::cell::RefCell<timing::TimingState>,
    pub shader_compiler: Option<dxc::ShaderCompiler>,
    // Some while a plan is built: dead tensors' buffers go to later ones, safe because the plan is static
    pub arena: std::cell::RefCell<Option<Vec<Rc<Buffer>>>>,
    pub(crate) workspace: std::cell::RefCell<Option<alloc::Workspace>>,
    // by address; the Weak pins the allocation, so a non-arena buffer cannot reuse a dropped one's address
    pub arena_ids: std::cell::RefCell<HashMap<usize, std::rc::Weak<Buffer>>>,
    /// while set, a tensor of this many bytes gets a buffer no step has written (see `net::build::FreshOutput`)
    pub(crate) fresh_bytes: std::cell::Cell<Option<u64>>,
    pub(crate) reused: std::cell::RefCell<std::collections::HashSet<usize>>,
    pub scratch: std::cell::RefCell<Vec<Rc<Buffer>>>,
    pub alloc_bytes: std::cell::Cell<u64>,
    // 0 = one compute pass / submit per plan; n = split every n dispatches (shared-GPU experiments)
    pub pass_split: std::cell::Cell<usize>,
    pub submit_split: std::cell::Cell<usize>,
}
