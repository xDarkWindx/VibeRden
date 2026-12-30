//! Declarative Vulkan 1.3 present filter & post-AA pass chain executor (`unsafe-island`,
//! `docs/architecture.md` §8.4).
//!
//! Executes any [`viberden_session::PresentPassChain`] planned by
//! [`viberden_session::plan_present_chain`] (`Nearest`, `Bilinear`, `Bicubic`, `Lanczos`,
//! `ScaleForce`, `FSR 1.0` EASU+RCAS with push-constant sharpness, `FXAA`, `SMAA`, and
//! `AspectRatioMode` letterbox/pillarbox with `background_rgba` clear) without dynamic dispatch.
//!
//! Every `unsafe` block holds at most one Vulkan operation with an explicit `// SAFETY:` invariant.

use std::collections::HashMap;
use std::ops::BitOr;

use ash::vk;
use ash::vk::Handle as _;
use viberden_gpu_core::PresentFilterMode;
use viberden_session::{
    DisplayConfig, Extent2D, MAX_FSR_SHARPNESS_PERCENT, PresentAaMode, PresentPassChain,
    PresentPassStep, PresentRect, plan_present_chain,
};

use crate::VkBackendError as E;
use crate::cmd_ops::{WaitOutcome, classify_wait_result};
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::resources::{VkBufferEntry, create_2d_image_and_mem, dev_handles};
use crate::shaders::{PRESENT_FULLSCREEN_VERT_SPV, PresentShaderKind, validate_spirv_words};

type Res<T> = Result<T, E>;

const MAX_CHAIN_STEPS: usize = 3;
pub(crate) const MAX_PRESENT_FRAME_SLOTS: usize = 3;
const PUSH_CONSTANT_BYTES: u32 = 16;

const COLOR_SUBRESOURCE_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
    aspect_mask: vk::ImageAspectFlags::COLOR,
    base_mip_level: 0,
    level_count: 1,
    base_array_layer: 0,
    layer_count: 1,
};

/// Declarative GPU execution recipe for a single [`PresentPassStep`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentPassRecipe {
    /// Pre-assembled SPIR-V 1.3 fragment shader kind.
    pub shader: PresentShaderKind,
    /// `true` to bind the linear clamp-to-edge sampler, `false` for nearest.
    pub linear_sampler: bool,
    /// Sharpness strength percentage (`0..=100`, non-zero only for `Sharpen`).
    pub sharpness_percent: u8,
}

/// Maps a single [`PresentPassStep`] to its static [`PresentPassRecipe`] (zero dynamic dispatch).
pub fn recipe_for_step(step: PresentPassStep) -> Res<PresentPassRecipe> {
    match step {
        PresentPassStep::PostAa(PresentAaMode::Fxaa) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::Fxaa,
            linear_sampler: true,
            sharpness_percent: 0,
        }),
        PresentPassStep::PostAa(PresentAaMode::Smaa) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::Smaa,
            linear_sampler: true,
            sharpness_percent: 0,
        }),
        PresentPassStep::PostAa(PresentAaMode::None) => {
            Err(E::UnsupportedPacket("present_aa_none_step"))
        }
        PresentPassStep::ScaleFilter(PresentFilterMode::Nearest) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::Copy,
            linear_sampler: false,
            sharpness_percent: 0,
        }),
        PresentPassStep::ScaleFilter(PresentFilterMode::Bilinear) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::Copy,
            linear_sampler: true,
            sharpness_percent: 0,
        }),
        PresentPassStep::ScaleFilter(PresentFilterMode::Bicubic) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::Bicubic,
            linear_sampler: true,
            sharpness_percent: 0,
        }),
        PresentPassStep::ScaleFilter(PresentFilterMode::Lanczos) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::Lanczos,
            linear_sampler: true,
            sharpness_percent: 0,
        }),
        PresentPassStep::ScaleFilter(PresentFilterMode::ScaleForce) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::ScaleForce,
            linear_sampler: true,
            sharpness_percent: 0,
        }),
        PresentPassStep::ScaleFilter(PresentFilterMode::Fsr1) => Ok(PresentPassRecipe {
            shader: PresentShaderKind::Fsr1Easu,
            linear_sampler: true,
            sharpness_percent: 0,
        }),
        PresentPassStep::Sharpen { sharpness_percent } => {
            if sharpness_percent > MAX_FSR_SHARPNESS_PERCENT {
                return Err(E::RecorderStateViolation("sharpness_percent_oob"));
            }
            Ok(PresentPassRecipe {
                shader: PresentShaderKind::Fsr1Rcas,
                linear_sampler: false,
                sharpness_percent,
            })
        }
    }
}

/// Encodes the 16-byte fragment push constant payload (`vec4(sharpness, inv_w, inv_h, 0.0)`).
#[must_use]
#[expect(
    clippy::cast_precision_loss,
    reason = "present surface dimensions (<= 16384) fit losslessly in IEEE-754 f32 mantissa"
)]
pub fn build_push_constants(recipe: PresentPassRecipe, src_w: u32, src_h: u32) -> [u8; 16] {
    let sharpness = f32::from(recipe.sharpness_percent) / f32::from(MAX_FSR_SHARPNESS_PERCENT);
    let inv_w = if src_w > 0 {
        1.0_f32 / (src_w as f32)
    } else {
        0.0
    };
    let inv_h = if src_h > 0 {
        1.0_f32 / (src_h as f32)
    } else {
        0.0
    };
    let mut out = [0_u8; 16];
    out[0..4].copy_from_slice(&sharpness.to_le_bytes());
    out[4..8].copy_from_slice(&inv_w.to_le_bytes());
    out[8..12].copy_from_slice(&inv_h.to_le_bytes());
    out
}

/// Converts an `[R, G, B, A]` `u8` clear color into normalized Vulkan `f32` clear values.
#[must_use]
pub fn background_clear_rgba_f32(rgba: [u8; 4]) -> [f32; 4] {
    [
        f32::from(rgba[0]) / 255.0_f32,
        f32::from(rgba[1]) / 255.0_f32,
        f32::from(rgba[2]) / 255.0_f32,
        f32::from(rgba[3]) / 255.0_f32,
    ]
}

/// Checked RGBA8 tight-row byte size (`w * h * 4`), failing closed on overflow.
pub(crate) fn checked_rgba8_byte_len(w: u32, h: u32, reason: &'static str) -> Res<(u64, usize)> {
    let bytes_u64 = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| E::ReadbackError(String::from(reason)))?;
    let bytes_usize =
        usize::try_from(bytes_u64).map_err(|_| E::ReadbackError(String::from(reason)))?;
    Ok((bytes_u64, bytes_usize))
}

/// Classifies `vkWaitForFences` into `(result, safe_to_destroy_in_flight_resources)`.
///
/// Teardown is permitted ONLY on `WaitOutcome::Completed` or `WaitOutcome::DeviceLost`; under
/// `WaitOutcome::StillInFlight` (e.g. `VK_TIMEOUT`), resources referenced by the submitted command
/// buffer must NOT be destroyed to avoid GPU use-after-free (`VUID-00922` / `VUID-00045`).
pub(crate) fn resolve_wait_teardown(wait_raw: Result<(), vk::Result>) -> (Res<()>, bool) {
    match classify_wait_result("vkWaitForFences", wait_raw) {
        WaitOutcome::Completed => (Ok(()), true),
        WaitOutcome::DeviceLost => (
            Err(vk_err("vkWaitForFences", vk::Result::ERROR_DEVICE_LOST)),
            true,
        ),
        WaitOutcome::StillInFlight(err) => (Err(err), false),
    }
}

/// Builds a Vulkan 1.1+ viewport for `target_rect`, applying vertical inversion via negative height
/// when `flip_v` is `true` so only the image inside `target_rect` flips without moving letterbox bounds.
#[expect(
    clippy::cast_precision_loss,
    reason = "present surface dimensions (<= 16384) fit losslessly in IEEE-754 f32 mantissa"
)]
pub(crate) fn viewport_for_target_rect(target_rect: PresentRect, flip_v: bool) -> vk::Viewport {
    let rect_y = target_rect.y as f32;
    let rect_h = target_rect.height as f32;
    let (y, height) = if flip_v {
        (rect_y + rect_h, -rect_h)
    } else {
        (rect_y, rect_h)
    };
    vk::Viewport {
        x: target_rect.x as f32,
        y,
        width: target_rect.width as f32,
        height,
        min_depth: 0.0,
        max_depth: 1.0,
    }
}

/// Validates present chain step count, `target_rect`, and source/destination extents.
pub fn validate_present_bounds(
    step_count: usize,
    rect: PresentRect,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Res<()> {
    if step_count == 0 || step_count > MAX_CHAIN_STEPS {
        return Err(E::RecorderStateViolation("invalid_present_chain_len"));
    }
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(E::InvalidSwapchainExtent {
            width: dst_w,
            height: dst_h,
        });
    }
    if rect.width == 0 || rect.height == 0 {
        return Err(E::RecorderStateViolation("invalid_present_target_rect"));
    }
    let rx = u32::try_from(rect.x)
        .map_err(|_| E::RecorderStateViolation("invalid_present_target_rect"))?;
    let ry = u32::try_from(rect.y)
        .map_err(|_| E::RecorderStateViolation("invalid_present_target_rect"))?;
    let end_x = rx
        .checked_add(rect.width)
        .ok_or(E::RecorderStateViolation("invalid_present_target_rect"))?;
    let end_y = ry
        .checked_add(rect.height)
        .ok_or(E::RecorderStateViolation("invalid_present_target_rect"))?;
    if end_x > dst_w || end_y > dst_h {
        return Err(E::RecorderStateViolation("present_target_rect_oob"));
    }
    Ok(())
}

/// Validates present chain multiplicity, source/destination extents, and `target_rect` bounds.
pub fn validate_chain_extents(
    chain: &PresentPassChain,
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Res<()> {
    validate_present_bounds(chain.len(), chain.target_rect(), src_w, src_h, dst_w, dst_h)
}

/// Computes the intermediate output extent for non-final pass `step` (`PostAa` stays at `src`
/// resolution; `ScaleFilter` renders at `target_rect` resolution before `Sharpen`).
#[must_use]
pub const fn intermediate_step_extent(
    step: PresentPassStep,
    src_w: u32,
    src_h: u32,
    target_rect: PresentRect,
) -> (u32, u32) {
    match step {
        PresentPassStep::PostAa(_) => (src_w, src_h),
        PresentPassStep::ScaleFilter(_) | PresentPassStep::Sharpen { .. } => {
            (target_rect.width, target_rect.height)
        }
    }
}

#[derive(Debug)]
pub(crate) struct ScratchImage {
    pub(crate) image: vk::Image,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) view: vk::ImageView,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) format: vk::Format,
}

impl ScratchImage {
    pub(crate) fn create(
        ctx: &VkHeadlessContext,
        width: u32,
        height: u32,
        format: vk::Format,
        extra_usage: vk::ImageUsageFlags,
    ) -> Res<Self> {
        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT
            .bitor(vk::ImageUsageFlags::SAMPLED)
            .bitor(extra_usage);
        let (image, memory) = create_2d_image_and_mem(ctx, width, height, format, usage)?;
        let (_, dev) = dev_handles(ctx)?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(format)
            .subresource_range(COLOR_SUBRESOURCE_RANGE);
        // SAFETY: `image` is live and bound to `memory` on `dev`.
        let view = match unsafe { dev.create_image_view(&view_info, None) } {
            Ok(v) => v,
            Err(e) => {
                // SAFETY: `image` is unreferenced after view creation failure.
                unsafe { dev.destroy_image(image, None) };
                // SAFETY: `memory` is unreferenced after `image` destruction.
                unsafe { dev.free_memory(memory, None) };
                return Err(vk_err("vkCreateImageView", e));
            }
        };
        Ok(Self {
            image,
            memory,
            view,
            width,
            height,
            format,
        })
    }

    pub(crate) fn destroy(self, dev: &ash::Device) {
        // SAFETY: Caller ensures GPU work referencing `self.view` has completed.
        unsafe { dev.destroy_image_view(self.view, None) };
        // SAFETY: `self.view` is destroyed and no GPU work references `self.image`.
        unsafe { dev.destroy_image(self.image, None) };
        // SAFETY: `self.image` is destroyed and `self.memory` belongs to `dev`.
        unsafe { dev.free_memory(self.memory, None) };
    }
}

fn create_shader_module(dev: &ash::Device, words: &[u32]) -> Res<vk::ShaderModule> {
    validate_spirv_words(words)?;
    let info = vk::ShaderModuleCreateInfo::default().code(words);
    // SAFETY: `dev` is live and `words` is a validated SPIR-V 1.3 word slice.
    unsafe { dev.create_shader_module(&info, None) }.map_err(|e| vk_err("vkCreateShaderModule", e))
}

fn create_sampler(dev: &ash::Device, filter: vk::Filter) -> Res<vk::Sampler> {
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(filter)
        .min_filter(filter)
        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE);
    // SAFETY: `dev` is live and `info` has valid Vulkan 1.3 sampler parameters.
    unsafe { dev.create_sampler(&info, None) }.map_err(|e| vk_err("vkCreateSampler", e))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal single-image Vulkan layout transition barrier helper"
)]
pub(crate) fn transition_image(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    src_stage: vk::PipelineStageFlags,
    src_access: vk::AccessFlags,
    dst_stage: vk::PipelineStageFlags,
    dst_access: vk::AccessFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(COLOR_SUBRESOURCE_RANGE)
        .src_access_mask(src_access)
        .dst_access_mask(dst_access);
    // SAFETY: `cmd` is recording on `dev` and `image` is live outside any dynamic render pass.
    unsafe {
        dev.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

fn scratch_matches(
    cur_w: u32,
    cur_h: u32,
    cur_fmt: vk::Format,
    req_w: u32,
    req_h: u32,
    req_fmt: vk::Format,
) -> bool {
    cur_w == req_w && cur_h == req_h && cur_fmt == req_fmt
}

/// Stateful gate retaining an in-flight present submission across `VK_TIMEOUT` (`#310 [B2]`)
/// so descriptor sets, scratch images, and transient handles are never overwritten or destroyed
/// while still referenced by the GPU.
struct PendingSubmissionGate<T> {
    pending: Option<T>,
}

impl<T> std::fmt::Debug for PendingSubmissionGate<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingSubmissionGate")
            .field("has_pending", &self.pending.is_some())
            .finish()
    }
}

impl<T> PendingSubmissionGate<T> {
    const fn new() -> Self {
        Self { pending: None }
    }

    #[cfg(test)]
    const fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    fn store_in_flight(&mut self, item: T) {
        self.pending = Some(item);
    }

    fn poll_before_use<F, D>(&mut self, poll: F, destroy: D) -> Res<()>
    where
        F: FnOnce(&T) -> Result<(), vk::Result>,
        D: FnOnce(T),
    {
        let Some(item) = self.pending.as_ref() else {
            return Ok(());
        };
        let (wait_res, safe_to_destroy) = resolve_wait_teardown(poll(item));
        if safe_to_destroy && let Some(old) = self.pending.take() {
            destroy(old);
        }
        wait_res
    }

    fn try_reap_for_destroy<F, D>(&mut self, poll: F, destroy: D) -> bool
    where
        F: FnOnce(&T) -> Result<(), vk::Result>,
        D: FnOnce(T),
    {
        let Some(item) = self.pending.as_ref() else {
            return true;
        };
        let (_, safe_to_destroy) = resolve_wait_teardown(poll(item));
        if safe_to_destroy {
            if let Some(old) = self.pending.take() {
                destroy(old);
            }
            true
        } else {
            false
        }
    }
}

struct PendingPresentSubmission {
    fence: vk::Fence,
    cmd: vk::CommandBuffer,
    upload_buf: VkBufferEntry,
    readback_buf: VkBufferEntry,
    src_img: ScratchImage,
    dst_img: ScratchImage,
    #[cfg(any(test, feature = "test-hooks"))]
    test_wait_semaphore: Option<vk::Semaphore>,
    #[cfg(any(test, feature = "test-hooks"))]
    test_signaller: Option<std::thread::JoinHandle<()>>,
}

impl PendingPresentSubmission {
    fn destroy(self, ctx: &VkHeadlessContext) {
        #[cfg(any(test, feature = "test-hooks"))]
        if let Some(handle) = self.test_signaller {
            // Happens-before: ensure `vkSignalSemaphore` returned before destroying `sem` or `dev`.
            let _ = handle.join();
        }
        if let Ok((h, dev)) = dev_handles(ctx) {
            // SAFETY: Caller verified fence reached `Completed` or `DeviceLost`.
            unsafe { dev.destroy_fence(self.fence, None) };
            // SAFETY: Caller verified fence reached `Completed` or `DeviceLost`.
            unsafe { dev.free_command_buffers(h.command_pool, &[self.cmd]) };
            #[cfg(any(test, feature = "test-hooks"))]
            if let Some(sem) = self.test_wait_semaphore {
                // SAFETY: Signaller joined above and fence for the submit waiting on `sem` completed.
                unsafe { dev.destroy_semaphore(sem, None) };
            }
            self.src_img.destroy(dev);
            self.dst_img.destroy(dev);
        }
        self.upload_buf.destroy(ctx);
        self.readback_buf.destroy(ctx);
    }
}

/// Cached Vulkan 1.3 fullscreen-pass executor for [`PresentPassChain`] presentation chains.
///
/// Pipelines are compiled lazily and cached by `(PresentShaderKind, VkFormat)`. Intermediate
/// ping-pong scratch targets are allocated on demand when `chain.len() > 1`.
#[derive(Debug)]
pub struct PresentPassExecutor {
    owner_device_raw: u64,
    vert_module: vk::ShaderModule,
    frag_modules: HashMap<PresentShaderKind, vk::ShaderModule>,
    descriptor_set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    linear_sampler: vk::Sampler,
    nearest_sampler: vk::Sampler,
    descriptor_pool: vk::DescriptorPool,
    descriptor_sets: Vec<vk::DescriptorSet>,
    pipelines: HashMap<(PresentShaderKind, vk::Format), vk::Pipeline>,
    scratches: [[Option<ScratchImage>; 2]; MAX_PRESENT_FRAME_SLOTS],
    pending_submission: PendingSubmissionGate<PendingPresentSubmission>,
}

struct ExecutorInitGuard<'a> {
    dev: &'a ash::Device,
    vert_module: Option<vk::ShaderModule>,
    frag_modules: HashMap<PresentShaderKind, vk::ShaderModule>,
    descriptor_set_layout: Option<vk::DescriptorSetLayout>,
    pipeline_layout: Option<vk::PipelineLayout>,
    linear_sampler: Option<vk::Sampler>,
    nearest_sampler: Option<vk::Sampler>,
    descriptor_pool: Option<vk::DescriptorPool>,
}

impl<'a> ExecutorInitGuard<'a> {
    fn new(dev: &'a ash::Device) -> Self {
        Self {
            dev,
            vert_module: None,
            frag_modules: HashMap::with_capacity(PresentShaderKind::ALL.len()),
            descriptor_set_layout: None,
            pipeline_layout: None,
            linear_sampler: None,
            nearest_sampler: None,
            descriptor_pool: None,
        }
    }

    fn finish(mut self, descriptor_sets: Vec<vk::DescriptorSet>) -> Res<PresentPassExecutor> {
        let missing = || E::RecorderStateViolation("executor_init_incomplete");
        let exec = PresentPassExecutor {
            owner_device_raw: self.dev.handle().as_raw(),
            vert_module: self.vert_module.take().ok_or_else(missing)?,
            frag_modules: std::mem::take(&mut self.frag_modules),
            descriptor_set_layout: self.descriptor_set_layout.take().ok_or_else(missing)?,
            pipeline_layout: self.pipeline_layout.take().ok_or_else(missing)?,
            linear_sampler: self.linear_sampler.take().ok_or_else(missing)?,
            nearest_sampler: self.nearest_sampler.take().ok_or_else(missing)?,
            descriptor_pool: self.descriptor_pool.take().ok_or_else(missing)?,
            descriptor_sets,
            pipelines: HashMap::new(),
            scratches: std::array::from_fn(|_| [None, None]),
            pending_submission: PendingSubmissionGate::new(),
        };
        Ok(exec)
    }
}

impl Drop for ExecutorInitGuard<'_> {
    fn drop(&mut self) {
        if let Some(pool) = self.descriptor_pool.take() {
            // SAFETY: Rollback of freshly created unused descriptor pool after init failure.
            unsafe { self.dev.destroy_descriptor_pool(pool, None) };
        }
        if let Some(s) = self.nearest_sampler.take() {
            // SAFETY: Rollback of freshly created unused sampler after init failure.
            unsafe { self.dev.destroy_sampler(s, None) };
        }
        if let Some(s) = self.linear_sampler.take() {
            // SAFETY: Rollback of freshly created unused sampler after init failure.
            unsafe { self.dev.destroy_sampler(s, None) };
        }
        if let Some(pl) = self.pipeline_layout.take() {
            // SAFETY: Rollback of freshly created unused pipeline layout after init failure.
            unsafe { self.dev.destroy_pipeline_layout(pl, None) };
        }
        if let Some(dsl) = self.descriptor_set_layout.take() {
            // SAFETY: Rollback of freshly created unused descriptor set layout after init failure.
            unsafe { self.dev.destroy_descriptor_set_layout(dsl, None) };
        }
        for (_, m) in self.frag_modules.drain() {
            // SAFETY: Rollback of freshly created unused fragment shader module after init failure.
            unsafe { self.dev.destroy_shader_module(m, None) };
        }
        if let Some(vm) = self.vert_module.take() {
            // SAFETY: Rollback of freshly created unused vertex shader module after init failure.
            unsafe { self.dev.destroy_shader_module(vm, None) };
        }
    }
}

impl PresentPassExecutor {
    /// Creates a new [`PresentPassExecutor`] with shared descriptor layout, samplers, and shader modules.
    pub fn new(ctx: &VkHeadlessContext) -> Res<Self> {
        let (_, dev) = dev_handles(ctx)?;
        let mut guard = ExecutorInitGuard::new(dev);
        guard.vert_module = Some(create_shader_module(dev, PRESENT_FULLSCREEN_VERT_SPV)?);
        for &kind in PresentShaderKind::ALL {
            let m = create_shader_module(dev, kind.fragment_spv())?;
            guard.frag_modules.insert(kind, m);
        }

        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        let dsl_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));
        // SAFETY: `dev` is live and `dsl_info` describes Set 0 Binding 0 combined image sampler.
        let dsl = unsafe { dev.create_descriptor_set_layout(&dsl_info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorSetLayout", e))?;
        guard.descriptor_set_layout = Some(dsl);

        let push_range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::FRAGMENT)
            .offset(0)
            .size(PUSH_CONSTANT_BYTES);
        let pl_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(std::slice::from_ref(&dsl))
            .push_constant_ranges(std::slice::from_ref(&push_range));
        // SAFETY: `dev` and `dsl` are live.
        let pl = unsafe { dev.create_pipeline_layout(&pl_info, None) }
            .map_err(|e| vk_err("vkCreatePipelineLayout", e))?;
        guard.pipeline_layout = Some(pl);

        guard.linear_sampler = Some(create_sampler(dev, vk::Filter::LINEAR)?);
        guard.nearest_sampler = Some(create_sampler(dev, vk::Filter::NEAREST)?);

        let total_sets = MAX_PRESENT_FRAME_SLOTS.saturating_mul(MAX_CHAIN_STEPS);
        let pool_size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(u32::try_from(total_sets).unwrap_or(9));
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(u32::try_from(total_sets).unwrap_or(9))
            .pool_sizes(std::slice::from_ref(&pool_size));
        // SAFETY: `dev` is live; creates pool for up to `MAX_PRESENT_FRAME_SLOTS * MAX_CHAIN_STEPS` present sets.
        let pool = unsafe { dev.create_descriptor_pool(&pool_info, None) }
            .map_err(|e| vk_err("vkCreateDescriptorPool", e))?;
        guard.descriptor_pool = Some(pool);

        let layouts = [dsl; MAX_PRESENT_FRAME_SLOTS * MAX_CHAIN_STEPS];
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        // SAFETY: `dev` and `pool` are live with capacity `MAX_PRESENT_FRAME_SLOTS * MAX_CHAIN_STEPS`.
        let descriptor_sets = unsafe { dev.allocate_descriptor_sets(&alloc_info) }
            .map_err(|e| vk_err("vkAllocateDescriptorSets", e))?;

        guard.finish(descriptor_sets)
    }

    /// Number of currently cached `(PresentShaderKind, VkFormat)` graphics pipelines.
    #[must_use]
    pub fn cached_pipeline_count(&self) -> usize {
        self.pipelines.len()
    }

    fn ensure_owner_device(&self, ctx: &VkHeadlessContext) -> Res<()> {
        let (_, dev) = dev_handles(ctx)?;
        if dev.handle().as_raw() != self.owner_device_raw {
            return Err(E::RecorderStateViolation(
                "present_executor_foreign_context",
            ));
        }
        Ok(())
    }

    fn poll_pending_submission(&mut self, ctx: &VkHeadlessContext) -> Res<()> {
        self.pending_submission.poll_before_use(
            |pending| {
                let Ok((_, dev)) = dev_handles(ctx) else {
                    return Err(vk::Result::ERROR_DEVICE_LOST);
                };
                // SAFETY: `pending.fence` was submitted on `dev` and is still owned by `self`.
                unsafe { dev.wait_for_fences(&[pending.fence], true, 0) }
            },
            |pending| pending.destroy(ctx),
        )
    }

    fn ensure_pipeline(
        &mut self,
        dev: &ash::Device,
        shader: PresentShaderKind,
        format: vk::Format,
    ) -> Res<vk::Pipeline> {
        if let Some(&pipe) = self.pipelines.get(&(shader, format)) {
            return Ok(pipe);
        }
        let &frag_module = self
            .frag_modules
            .get(&shader)
            .ok_or(E::UnsupportedPacket("missing_present_fragment_shader"))?;
        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(self.vert_module)
                .name(c"main"),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(frag_module)
                .name(c"main"),
        ];
        let vert_in = vk::PipelineVertexInputStateCreateInfo::default();
        let ia = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let vp = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rast = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(vk::CullModeFlags::NONE)
            .front_face(vk::FrontFace::CLOCKWISE)
            .line_width(1.0);
        let ms = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let att = vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        let cb = vk::PipelineColorBlendStateCreateInfo::default()
            .attachments(std::slice::from_ref(&att));
        let dyn_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let ds = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyn_states);
        let mut rendering = vk::PipelineRenderingCreateInfo::default()
            .color_attachment_formats(std::slice::from_ref(&format));
        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vert_in)
            .input_assembly_state(&ia)
            .viewport_state(&vp)
            .rasterization_state(&rast)
            .multisample_state(&ms)
            .color_blend_state(&cb)
            .dynamic_state(&ds)
            .layout(self.pipeline_layout)
            .push_next(&mut rendering);
        // SAFETY: `dev`, shader modules, and `pipeline_layout` are live with dynamic rendering enabled.
        let created =
            unsafe { dev.create_graphics_pipelines(vk::PipelineCache::null(), &[ci], None) }
                .map_err(|(_, e)| vk_err("vkCreateGraphicsPipelines", e))?;
        let pipe = created.first().copied().ok_or(E::VulkanApi {
            op: "vkCreateGraphicsPipelines",
            code: vk::Result::ERROR_UNKNOWN.as_raw(),
        })?;
        self.pipelines.insert((shader, format), pipe);
        Ok(pipe)
    }

    fn ensure_scratch(
        ctx: &VkHeadlessContext,
        slot: &mut Option<ScratchImage>,
        width: u32,
        height: u32,
        format: vk::Format,
    ) -> Res<(vk::Image, vk::ImageView)> {
        let reuse = slot
            .as_ref()
            .is_some_and(|s| scratch_matches(s.width, s.height, s.format, width, height, format));
        if !reuse {
            let (_, dev) = dev_handles(ctx)?;
            if let Some(old) = slot.take() {
                old.destroy(dev);
            }
            *slot = Some(ScratchImage::create(
                ctx,
                width,
                height,
                format,
                vk::ImageUsageFlags::empty(),
            )?);
        }
        let s = slot
            .as_ref()
            .ok_or(E::RecorderStateViolation("scratch_image_missing"))?;
        Ok((s.image, s.view))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal single-pass fullscreen draw helper binding descriptor, dynamic rendering, and push constants"
    )]
    fn record_single_pass(
        &self,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        set_idx: usize,
        pipeline: vk::Pipeline,
        recipe: PresentPassRecipe,
        src_view: vk::ImageView,
        src_w: u32,
        src_h: u32,
        dst_view: vk::ImageView,
        dst_w: u32,
        dst_h: u32,
        target_rect: PresentRect,
        clear_rgba: [f32; 4],
        flip_v: bool,
    ) -> Res<()> {
        let ds = self
            .descriptor_sets
            .get(set_idx)
            .copied()
            .ok_or(E::RecorderStateViolation("present_descriptor_set_oob"))?;
        let sampler = if recipe.linear_sampler {
            self.linear_sampler
        } else {
            self.nearest_sampler
        };
        let img_info = vk::DescriptorImageInfo::default()
            .sampler(sampler)
            .image_view(src_view)
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(ds)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(std::slice::from_ref(&img_info));
        // SAFETY: `dev`, `ds`, `sampler`, and `src_view` are live and not in use by the GPU.
        unsafe { dev.update_descriptor_sets(&[write], &[]) };

        let color_att = vk::RenderingAttachmentInfo::default()
            .image_view(dst_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: clear_rgba,
                },
            });
        let render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D {
                width: dst_w,
                height: dst_h,
            },
        };
        let ri = vk::RenderingInfo::default()
            .render_area(render_area)
            .layer_count(1)
            .color_attachments(std::slice::from_ref(&color_att));
        // SAFETY: `cmd` is recording on `dev` and `dst_view` is in `COLOR_ATTACHMENT_OPTIMAL`.
        unsafe { dev.cmd_begin_rendering(cmd, &ri) };

        let vp = viewport_for_target_rect(target_rect, flip_v);
        let sc = vk::Rect2D {
            offset: vk::Offset2D {
                x: target_rect.x,
                y: target_rect.y,
            },
            extent: vk::Extent2D {
                width: target_rect.width,
                height: target_rect.height,
            },
        };
        // SAFETY: `cmd` is inside dynamic rendering with dynamic viewport state.
        unsafe { dev.cmd_set_viewport(cmd, 0, &[vp]) };
        // SAFETY: `cmd` is inside dynamic rendering with dynamic scissor state.
        unsafe { dev.cmd_set_scissor(cmd, 0, &[sc]) };
        // SAFETY: `pipeline` was created on `dev` matching `dst_view`'s format.
        unsafe { dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, pipeline) };
        // SAFETY: `ds` matches `self.pipeline_layout` Set 0.
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::GRAPHICS,
                self.pipeline_layout,
                0,
                &[ds],
                &[],
            );
        }
        let pc_bytes = build_push_constants(recipe, src_w, src_h);
        // SAFETY: `pc_bytes` is 16 bytes matching the `FRAGMENT` push constant range.
        unsafe {
            dev.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::FRAGMENT,
                0,
                &pc_bytes,
            );
        }
        // SAFETY: Fullscreen triangle draw (`gl_VertexIndex` 0..3) requires no vertex buffers.
        unsafe { dev.cmd_draw(cmd, 3, 1, 0, 0) };
        // SAFETY: Matches the `cmd_begin_rendering` call above.
        unsafe { dev.cmd_end_rendering(cmd) };
        Ok(())
    }

    /// Records the full [`PresentPassChain`] into `cmd`.
    ///
    /// Expects `src_view`'s backing image to already be in `SHADER_READ_ONLY_OPTIMAL`. Transitions
    /// `dst_image` from `UNDEFINED` -> `COLOR_ATTACHMENT_OPTIMAL` for the final pass and leaves it
    /// in `COLOR_ATTACHMENT_OPTIMAL` for the caller's final transfer/present barrier.
    #[expect(
        clippy::too_many_arguments,
        reason = "Vulkan present chain recorder taking explicit source/destination handles and display config"
    )]
    pub(crate) fn record_chain(
        &mut self,
        ctx: &VkHeadlessContext,
        cmd: vk::CommandBuffer,
        chain: &PresentPassChain,
        src_view: vk::ImageView,
        src_w: u32,
        src_h: u32,
        dst_image: vk::Image,
        dst_view: vk::ImageView,
        dst_w: u32,
        dst_h: u32,
        dst_format: vk::Format,
        background_rgba: [u8; 4],
        flip_v: bool,
    ) -> Res<()> {
        self.record_chain_for_slot(
            ctx,
            cmd,
            chain,
            src_view,
            src_w,
            src_h,
            dst_image,
            dst_view,
            dst_w,
            dst_h,
            dst_format,
            background_rgba,
            flip_v,
            0,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Vulkan present chain recorder taking explicit source/destination handles, display config, and frame slot"
    )]
    pub(crate) fn record_chain_for_slot(
        &mut self,
        ctx: &VkHeadlessContext,
        cmd: vk::CommandBuffer,
        chain: &PresentPassChain,
        src_view: vk::ImageView,
        src_w: u32,
        src_h: u32,
        dst_image: vk::Image,
        dst_view: vk::ImageView,
        dst_w: u32,
        dst_h: u32,
        dst_format: vk::Format,
        background_rgba: [u8; 4],
        flip_v: bool,
        frame_slot: usize,
    ) -> Res<()> {
        if frame_slot >= MAX_PRESENT_FRAME_SLOTS {
            return Err(E::RecorderStateViolation("present_frame_slot_oob"));
        }
        let slot_set_base = frame_slot
            .checked_mul(MAX_CHAIN_STEPS)
            .ok_or(E::RecorderStateViolation("present_frame_slot_oob"))?;
        self.ensure_owner_device(ctx)?;
        self.poll_pending_submission(ctx)?;
        validate_chain_extents(chain, src_w, src_h, dst_w, dst_h)?;
        let (_, dev) = dev_handles(ctx)?;
        let steps: Vec<PresentPassStep> = chain.iter().collect();
        let mut recipes = Vec::with_capacity(steps.len());
        let mut pipes = Vec::with_capacity(steps.len());
        for &step in &steps {
            let recipe = recipe_for_step(step)?;
            let pipe = self.ensure_pipeline(dev, recipe.shader, dst_format)?;
            recipes.push(recipe);
            pipes.push(pipe);
        }

        let mut cur_view = src_view;
        let mut cur_w = src_w;
        let mut cur_h = src_h;
        let last_idx = steps.len().saturating_sub(1);

        for (idx, ((&step, &recipe), &pipe)) in steps
            .iter()
            .zip(recipes.iter())
            .zip(pipes.iter())
            .enumerate()
        {
            let set_idx = slot_set_base
                .checked_add(idx)
                .ok_or(E::RecorderStateViolation("present_descriptor_set_oob"))?;
            let is_last = idx == last_idx;
            if is_last {
                // `COLOR_ATTACHMENT_OUTPUT` matches `vkQueueSubmit`'s `image_available` wait stage
                // so swapchain image acquisition synchronizes the layout transition cleanly.
                transition_image(
                    dev,
                    cmd,
                    dst_image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::empty(),
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                );
                self.record_single_pass(
                    dev,
                    cmd,
                    set_idx,
                    pipe,
                    recipe,
                    cur_view,
                    cur_w,
                    cur_h,
                    dst_view,
                    dst_w,
                    dst_h,
                    chain.target_rect(),
                    background_clear_rgba_f32(background_rgba),
                    flip_v,
                )?;
            } else {
                let (out_w, out_h) =
                    intermediate_step_extent(step, src_w, src_h, chain.target_rect());
                let slot = self
                    .scratches
                    .get_mut(frame_slot)
                    .and_then(|s| s.get_mut(idx))
                    .ok_or(E::RecorderStateViolation("scratch_slot_oob"))?;
                let (out_img, out_view) =
                    Self::ensure_scratch(ctx, slot, out_w, out_h, dst_format)?;
                transition_image(
                    dev,
                    cmd,
                    out_img,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::AccessFlags::empty(),
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                );
                let full_rect = PresentRect {
                    x: 0,
                    y: 0,
                    width: out_w,
                    height: out_h,
                };
                self.record_single_pass(
                    dev,
                    cmd,
                    set_idx,
                    pipe,
                    recipe,
                    cur_view,
                    cur_w,
                    cur_h,
                    out_view,
                    out_w,
                    out_h,
                    full_rect,
                    [0.0, 0.0, 0.0, 1.0],
                    false,
                )?;
                transition_image(
                    dev,
                    cmd,
                    out_img,
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                    vk::PipelineStageFlags::FRAGMENT_SHADER,
                    vk::AccessFlags::SHADER_READ,
                );
                cur_view = out_view;
                cur_w = out_w;
                cur_h = out_h;
            }
        }
        Ok(())
    }

    /// Uploads `src_rgba` (`src_w * src_h * 4` bytes), executes the planned [`DisplayConfig`]
    /// present pass chain on the GPU, and reads back the resulting `dst_w * dst_h * 4` RGBA8 image.
    #[expect(
        clippy::too_many_arguments,
        reason = "high-level headless GPU present-chain runner taking source pixels, dimensions, and display config"
    )]
    pub fn execute_rgba8(
        &mut self,
        ctx: &VkHeadlessContext,
        src_rgba: &[u8],
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        config: &DisplayConfig,
    ) -> Res<Vec<u8>> {
        self.ensure_owner_device(ctx)?;
        self.poll_pending_submission(ctx)?;
        let chain = plan_present_chain(
            Extent2D {
                width: src_w,
                height: src_h,
            },
            Extent2D {
                width: dst_w,
                height: dst_h,
            },
            config,
        )
        .map_err(|_| E::RecorderStateViolation("invalid_display_config"))?;
        let (src_bytes_u64, src_bytes) = checked_rgba8_byte_len(src_w, src_h, "src_size_overflow")?;
        if src_rgba.len() != src_bytes {
            return Err(E::ReadbackError(String::from("src_rgba_len_mismatch")));
        }
        let (dst_bytes_u64, dst_bytes) = checked_rgba8_byte_len(dst_w, dst_h, "dst_size_overflow")?;

        let host_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
        let upload_buf = VkBufferEntry::create(
            ctx,
            src_bytes_u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            host_flags,
            false,
        )?;
        if let Err(e) = upload_buf.write_host(ctx, src_rgba) {
            upload_buf.destroy(ctx);
            return Err(e);
        }
        let readback_buf = match VkBufferEntry::create_readback(
            ctx,
            dst_bytes_u64,
            vk::BufferUsageFlags::TRANSFER_DST,
        ) {
            Ok(b) => b,
            Err(e) => {
                upload_buf.destroy(ctx);
                return Err(e);
            }
        };
        let src_img = match ScratchImage::create(
            ctx,
            src_w,
            src_h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST,
        ) {
            Ok(img) => img,
            Err(e) => {
                readback_buf.destroy(ctx);
                upload_buf.destroy(ctx);
                return Err(e);
            }
        };
        let dst_img = match ScratchImage::create(
            ctx,
            dst_w,
            dst_h,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_SRC,
        ) {
            Ok(img) => img,
            Err(e) => {
                if let Ok((_, dev)) = dev_handles(ctx) {
                    src_img.destroy(dev);
                }
                readback_buf.destroy(ctx);
                upload_buf.destroy(ctx);
                return Err(e);
            }
        };
        self.submit_and_readback(
            ctx,
            &chain,
            upload_buf,
            src_img,
            dst_img,
            readback_buf,
            dst_bytes,
            config.background_rgba,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "command buffer record, submit, fence wait, and readback helper"
    )]
    fn submit_and_readback(
        &mut self,
        ctx: &VkHeadlessContext,
        chain: &PresentPassChain,
        upload_buf: VkBufferEntry,
        src_img: ScratchImage,
        dst_img: ScratchImage,
        readback_buf: VkBufferEntry,
        dst_bytes: usize,
        background_rgba: [u8; 4],
    ) -> Res<Vec<u8>> {
        let destroy_transients = |ctx: &VkHeadlessContext,
                                  up: VkBufferEntry,
                                  si: ScratchImage,
                                  di: ScratchImage,
                                  rb: VkBufferEntry| {
            if let Ok((_, dev)) = dev_handles(ctx) {
                si.destroy(dev);
                di.destroy(dev);
            }
            up.destroy(ctx);
            rb.destroy(ctx);
        };
        let (h, dev) = match dev_handles(ctx) {
            Ok(pair) => pair,
            Err(e) => {
                destroy_transients(ctx, upload_buf, src_img, dst_img, readback_buf);
                return Err(e);
            }
        };
        let cmd_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(h.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `dev` and `h.command_pool` are live.
        let cmds = match unsafe { dev.allocate_command_buffers(&cmd_info) } {
            Ok(c) => c,
            Err(e) => {
                destroy_transients(ctx, upload_buf, src_img, dst_img, readback_buf);
                return Err(vk_err("vkAllocateCommandBuffers", e));
            }
        };
        let Some(&cmd) = cmds.first() else {
            destroy_transients(ctx, upload_buf, src_img, dst_img, readback_buf);
            return Err(E::VulkanApi {
                op: "vkAllocateCommandBuffers",
                code: vk::Result::ERROR_UNKNOWN.as_raw(),
            });
        };
        if let Err(e) = self.record_transfer_and_chain(
            ctx,
            dev,
            cmd,
            chain,
            &upload_buf,
            &src_img,
            &dst_img,
            &readback_buf,
            background_rgba,
        ) {
            // SAFETY: Command buffer was never submitted; safe to free on recording error.
            unsafe { dev.free_command_buffers(h.command_pool, &cmds) };
            destroy_transients(ctx, upload_buf, src_img, dst_img, readback_buf);
            return Err(e);
        }

        // SAFETY: `dev` is live; creates unsignaled fence for bounded completion wait.
        let fence = match unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: Command buffer was never submitted; safe to free after fence creation failure.
                unsafe { dev.free_command_buffers(h.command_pool, &cmds) };
                destroy_transients(ctx, upload_buf, src_img, dst_img, readback_buf);
                return Err(vk_err("vkCreateFence", e));
            }
        };
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        // SAFETY: `h.queue` and `cmd` are live; `fence` is unsignaled and owned by this call.
        if let Err(e) = unsafe { dev.queue_submit(h.queue, &[submit], fence) } {
            // SAFETY: Submission failed; `fence` is idle.
            unsafe { dev.destroy_fence(fence, None) };
            // SAFETY: Submission failed; `cmds` are not in flight.
            unsafe { dev.free_command_buffers(h.command_pool, &cmds) };
            destroy_transients(ctx, upload_buf, src_img, dst_img, readback_buf);
            return Err(vk_err("vkQueueSubmit", e));
        }
        // SAFETY: `fence` was submitted above and belongs to `dev`.
        let wait_raw = unsafe { dev.wait_for_fences(&[fence], true, 5_000_000_000) };
        let (wait_res, safe_to_destroy) = resolve_wait_teardown(wait_raw);
        if !safe_to_destroy {
            self.pending_submission
                .store_in_flight(PendingPresentSubmission {
                    fence,
                    cmd,
                    upload_buf,
                    readback_buf,
                    src_img,
                    dst_img,
                    #[cfg(any(test, feature = "test-hooks"))]
                    test_wait_semaphore: None,
                    #[cfg(any(test, feature = "test-hooks"))]
                    test_signaller: None,
                });
            return Err(wait_res
                .err()
                .unwrap_or_else(|| vk_err("vkWaitForFences", vk::Result::TIMEOUT)));
        }
        let read_res = match wait_res {
            Ok(()) => readback_buf.read_host(ctx, dst_bytes),
            Err(e) => Err(e),
        };
        PendingPresentSubmission {
            fence,
            cmd,
            upload_buf,
            readback_buf,
            src_img,
            dst_img,
            #[cfg(any(test, feature = "test-hooks"))]
            test_wait_semaphore: None,
            #[cfg(any(test, feature = "test-hooks"))]
            test_signaller: None,
        }
        .destroy(ctx);
        read_res
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "records upload copy, present pass chain, and readback copy into a single command buffer"
    )]
    fn record_transfer_and_chain(
        &mut self,
        ctx: &VkHeadlessContext,
        dev: &ash::Device,
        cmd: vk::CommandBuffer,
        chain: &PresentPassChain,
        upload_buf: &VkBufferEntry,
        src_img: &ScratchImage,
        dst_img: &ScratchImage,
        readback_buf: &VkBufferEntry,
        background_rgba: [u8; 4],
    ) -> Res<()> {
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cmd` is freshly allocated on `dev`.
        unsafe { dev.begin_command_buffer(cmd, &begin) }
            .map_err(|e| vk_err("vkBeginCommandBuffer", e))?;

        transition_image(
            dev,
            cmd,
            src_img.image,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::AccessFlags::empty(),
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
        );
        let copy_to_src = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: src_img.width,
                height: src_img.height,
                depth: 1,
            });
        // SAFETY: `upload_buf` holds `src_img` bytes and `src_img` is in `TRANSFER_DST_OPTIMAL`.
        unsafe {
            dev.cmd_copy_buffer_to_image(
                cmd,
                upload_buf.buffer,
                src_img.image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy_to_src],
            );
        }
        transition_image(
            dev,
            cmd,
            src_img.image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::FRAGMENT_SHADER,
            vk::AccessFlags::SHADER_READ,
        );

        self.record_chain(
            ctx,
            cmd,
            chain,
            src_img.view,
            src_img.width,
            src_img.height,
            dst_img.image,
            dst_img.view,
            dst_img.width,
            dst_img.height,
            dst_img.format,
            background_rgba,
            false,
        )?;

        transition_image(
            dev,
            cmd,
            dst_img.image,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        );
        let copy_from_dst = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D {
                width: dst_img.width,
                height: dst_img.height,
                depth: 1,
            });
        // SAFETY: `dst_img` is in `TRANSFER_SRC_OPTIMAL` and `readback_buf` has `dst_bytes` capacity.
        unsafe {
            dev.cmd_copy_image_to_buffer(
                cmd,
                dst_img.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                readback_buf.buffer,
                &[copy_from_dst],
            );
        }
        // SAFETY: `cmd` is recording on `dev`.
        unsafe { dev.end_command_buffer(cmd) }.map_err(|e| vk_err("vkEndCommandBuffer", e))
    }

    /// Destroys all cached Vulkan handles owned by this executor once no submission is in flight
    /// and `ctx` matches the owning device (`#310 [B2]`, `#311 [B2]`, `#314`).
    ///
    /// Non-blocking (`timeout = 0`): on refusal (foreign context or an in-flight timed-out
    /// submission), returns `Err((self, err))` so the caller retains ownership and can retry
    /// teardown on the owning context once GPU work finishes without leaking Vulkan handles.
    #[expect(
        clippy::result_large_err,
        reason = "returns ownership of Self on teardown refusal so caller can retry destroy without leaking Vulkan handles"
    )]
    pub fn destroy(self, ctx: &VkHeadlessContext) -> Result<(), (Self, crate::VkBackendError)> {
        self.destroy_with_timeout(ctx, 0)
    }

    /// Bounded-wait shutdown teardown (`#322 [B1]`): validates `ctx` owns this executor, waits on
    /// any in-flight pending fence for up to `timeout_ns` (never blind `vkDeviceWaitIdle`), reaps
    /// the pending submission once on `VK_SUCCESS`/`ERROR_DEVICE_LOST`, and destroys all executor
    /// handles. Returns `Err((self, err))` if `ctx` does not match or the wait still times out.
    #[expect(
        clippy::result_large_err,
        reason = "returns ownership of Self on teardown refusal so caller never destroys VkDevice with live children"
    )]
    pub fn drain_and_destroy_on_shutdown(
        self,
        ctx: &VkHeadlessContext,
        timeout_ns: u64,
    ) -> Result<(), (Self, crate::VkBackendError)> {
        self.destroy_with_timeout(ctx, timeout_ns)
    }

    #[expect(
        clippy::result_large_err,
        reason = "returns ownership of Self on teardown refusal so caller can retry destroy without leaking Vulkan handles"
    )]
    fn destroy_with_timeout(
        mut self,
        ctx: &VkHeadlessContext,
        timeout_ns: u64,
    ) -> Result<(), (Self, crate::VkBackendError)> {
        if let Err(err) = self.ensure_owner_device(ctx) {
            return Err((self, err));
        }
        let safe_to_destroy = self.pending_submission.try_reap_for_destroy(
            |pending| {
                let Ok((_, dev)) = dev_handles(ctx) else {
                    return Err(vk::Result::ERROR_DEVICE_LOST);
                };
                // SAFETY: `pending.fence` was submitted on `dev` and is still owned by `self`.
                unsafe { dev.wait_for_fences(&[pending.fence], true, timeout_ns) }
            },
            |pending| pending.destroy(ctx),
        );
        if !safe_to_destroy {
            return Err((
                self,
                E::RecorderStateViolation("present_pass_submission_still_in_flight"),
            ));
        }
        let (_, dev) = match dev_handles(ctx) {
            Ok(h) => h,
            Err(err) => return Err((self, err)),
        };
        for frame_scratches in &mut self.scratches {
            for slot in frame_scratches {
                if let Some(s) = slot.take() {
                    s.destroy(dev);
                }
            }
        }
        for (_, pipe) in self.pipelines.drain() {
            // SAFETY: Caller ensures GPU work referencing `pipe` has completed.
            unsafe { dev.destroy_pipeline(pipe, None) };
        }
        // SAFETY: All pipelines are destroyed and no GPU work references `descriptor_pool`.
        unsafe { dev.destroy_descriptor_pool(self.descriptor_pool, None) };
        // SAFETY: No descriptor sets reference `linear_sampler`.
        unsafe { dev.destroy_sampler(self.linear_sampler, None) };
        // SAFETY: No descriptor sets reference `nearest_sampler`.
        unsafe { dev.destroy_sampler(self.nearest_sampler, None) };
        // SAFETY: All pipelines referencing `pipeline_layout` are destroyed.
        unsafe { dev.destroy_pipeline_layout(self.pipeline_layout, None) };
        // SAFETY: `pipeline_layout` is destroyed.
        unsafe { dev.destroy_descriptor_set_layout(self.descriptor_set_layout, None) };
        for (_, m) in self.frag_modules.drain() {
            // SAFETY: All pipelines referencing `m` are destroyed.
            unsafe { dev.destroy_shader_module(m, None) };
        }
        // SAFETY: All pipelines referencing `vert_module` are destroyed.
        unsafe { dev.destroy_shader_module(self.vert_module, None) };
        Ok(())
    }

    #[cfg(any(test, feature = "test-hooks"))]
    fn build_pending_submission_for_test(
        ctx: &VkHeadlessContext,
        test_wait_semaphore: Option<vk::Semaphore>,
    ) -> Res<PendingPresentSubmission> {
        let (h, dev) = dev_handles(ctx)?;
        let host_flags =
            vk::MemoryPropertyFlags::HOST_VISIBLE.bitor(vk::MemoryPropertyFlags::HOST_COHERENT);
        let upload_buf = VkBufferEntry::create(
            ctx,
            4,
            vk::BufferUsageFlags::TRANSFER_SRC,
            host_flags,
            false,
        )?;
        let readback_buf = match VkBufferEntry::create(
            ctx,
            4,
            vk::BufferUsageFlags::TRANSFER_DST,
            host_flags,
            false,
        ) {
            Ok(b) => b,
            Err(err) => {
                upload_buf.destroy(ctx);
                return Err(err);
            }
        };
        let src_img = match ScratchImage::create(
            ctx,
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_DST,
        ) {
            Ok(img) => img,
            Err(err) => {
                upload_buf.destroy(ctx);
                readback_buf.destroy(ctx);
                return Err(err);
            }
        };
        let dst_img = match ScratchImage::create(
            ctx,
            1,
            1,
            vk::Format::R8G8B8A8_UNORM,
            vk::ImageUsageFlags::TRANSFER_SRC,
        ) {
            Ok(img) => img,
            Err(err) => {
                src_img.destroy(dev);
                upload_buf.destroy(ctx);
                readback_buf.destroy(ctx);
                return Err(err);
            }
        };
        let cmd_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(h.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: `dev` and `h.command_pool` are live.
        let cmds = match unsafe { dev.allocate_command_buffers(&cmd_info) } {
            Ok(c) => c,
            Err(e) => {
                src_img.destroy(dev);
                dst_img.destroy(dev);
                upload_buf.destroy(ctx);
                readback_buf.destroy(ctx);
                return Err(vk_err("vkAllocateCommandBuffers", e));
            }
        };
        let Some(&cmd) = cmds.first() else {
            src_img.destroy(dev);
            dst_img.destroy(dev);
            upload_buf.destroy(ctx);
            readback_buf.destroy(ctx);
            return Err(vk_err(
                "vkAllocateCommandBuffers",
                vk::Result::ERROR_UNKNOWN,
            ));
        };
        let fence_info = vk::FenceCreateInfo::default();
        // SAFETY: `dev` is live; creates an unsignaled fence owned by `PendingPresentSubmission`.
        let fence = match unsafe { dev.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(e) => {
                // SAFETY: `cmd` was never submitted; safe to free on error.
                unsafe { dev.free_command_buffers(h.command_pool, &[cmd]) };
                src_img.destroy(dev);
                dst_img.destroy(dev);
                upload_buf.destroy(ctx);
                readback_buf.destroy(ctx);
                return Err(vk_err("vkCreateFence", e));
            }
        };
        Ok(PendingPresentSubmission {
            fence,
            cmd,
            upload_buf,
            readback_buf,
            src_img,
            dst_img,
            test_wait_semaphore,
            test_signaller: None,
        })
    }

    /// Test-only helper (gated behind `test-hooks`) submitting a real Vulkan 1.3
    /// timeline-semaphore-gated queue submission whose fence stays genuinely in-flight until a
    /// background thread calls `vkSignalSemaphore` after `delay` (`#322 [B1]`). The signaller
    /// thread handle is owned by `PendingPresentSubmission` and joined before `destroy_semaphore`.
    #[cfg(any(test, feature = "test-hooks"))]
    #[doc(hidden)]
    pub fn inject_delayed_pending_submission_for_shutdown_test(
        &mut self,
        ctx: &VkHeadlessContext,
        delay: std::time::Duration,
    ) -> Res<()> {
        self.ensure_owner_device(ctx)?;
        let (h, dev) = dev_handles(ctx)?;
        let mut type_info = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut type_info);
        // SAFETY: `dev` is a Vulkan 1.3 device with timelineSemaphore enabled.
        let sem = unsafe { dev.create_semaphore(&sem_info, None) }
            .map_err(|e| vk_err("vkCreateSemaphore", e))?;
        let mut pending = match Self::build_pending_submission_for_test(ctx, Some(sem)) {
            Ok(p) => p,
            Err(err) => {
                // SAFETY: `sem` was not submitted; safe to destroy on error.
                unsafe { dev.destroy_semaphore(sem, None) };
                return Err(err);
            }
        };
        let wait_val = [1u64];
        let mut tl_info =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_val);
        let wait_sems = [sem];
        let wait_stages = [vk::PipelineStageFlags::TOP_OF_PIPE];
        let submit = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .push_next(&mut tl_info);
        // SAFETY: `h.queue`, `sem`, and `pending.fence` belong to `dev`; `pending.fence` stays
        // genuinely in-flight until the spawned thread signals `sem = 1`.
        if let Err(e) = unsafe { dev.queue_submit(h.queue, &[submit], pending.fence) } {
            pending.destroy(ctx);
            return Err(vk_err("vkQueueSubmit", e));
        }
        let dev_clone = dev.clone();
        pending.test_signaller = Some(std::thread::spawn(move || {
            std::thread::sleep(delay);
            let sig = vk::SemaphoreSignalInfo::default().semaphore(sem).value(1);
            // SAFETY: `sem` remains alive until `test_signaller` is joined in `PendingPresentSubmission::destroy`.
            let _ = unsafe { dev_clone.signal_semaphore(&sig) };
        }));
        self.pending_submission.store_in_flight(pending);
        Ok(())
    }

    #[cfg(test)]
    fn inject_pending_submission_for_test(&mut self, ctx: &VkHeadlessContext) -> Res<vk::Fence> {
        let pending = Self::build_pending_submission_for_test(ctx, None)?;
        let fence = pending.fence;
        self.pending_submission.store_in_flight(pending);
        Ok(fence)
    }
}

#[cfg(test)]
mod tests {
    use viberden_gpu_core::PresentFilterMode;
    use viberden_session::{
        AspectRatioMode, DisplayConfig, Extent2D, PresentAaMode, PresentPassStep, PresentRect,
        plan_present_chain,
    };

    use super::{
        PresentPassRecipe, background_clear_rgba_f32, build_push_constants, checked_rgba8_byte_len,
        intermediate_step_extent, recipe_for_step, resolve_wait_teardown, scratch_matches,
        validate_chain_extents, validate_present_bounds,
    };
    use crate::VkBackendError;
    use crate::shaders::PresentShaderKind;

    #[test]
    fn recipe_for_step_covers_all_filters_aa_and_sharpen_bounds() {
        assert_eq!(
            recipe_for_step(PresentPassStep::PostAa(PresentAaMode::Fxaa)),
            Ok(PresentPassRecipe {
                shader: PresentShaderKind::Fxaa,
                linear_sampler: true,
                sharpness_percent: 0,
            })
        );
        assert_eq!(
            recipe_for_step(PresentPassStep::PostAa(PresentAaMode::Smaa)),
            Ok(PresentPassRecipe {
                shader: PresentShaderKind::Smaa,
                linear_sampler: true,
                sharpness_percent: 0,
            })
        );
        assert_eq!(
            recipe_for_step(PresentPassStep::PostAa(PresentAaMode::None)),
            Err(VkBackendError::UnsupportedPacket("present_aa_none_step"))
        );

        let expected_filters = [
            (PresentFilterMode::Nearest, PresentShaderKind::Copy, false),
            (PresentFilterMode::Bilinear, PresentShaderKind::Copy, true),
            (PresentFilterMode::Bicubic, PresentShaderKind::Bicubic, true),
            (PresentFilterMode::Lanczos, PresentShaderKind::Lanczos, true),
            (
                PresentFilterMode::ScaleForce,
                PresentShaderKind::ScaleForce,
                true,
            ),
            (PresentFilterMode::Fsr1, PresentShaderKind::Fsr1Easu, true),
        ];
        for (mode, shader, linear_sampler) in expected_filters {
            assert_eq!(
                recipe_for_step(PresentPassStep::ScaleFilter(mode)),
                Ok(PresentPassRecipe {
                    shader,
                    linear_sampler,
                    sharpness_percent: 0,
                })
            );
        }

        assert_eq!(
            recipe_for_step(PresentPassStep::Sharpen {
                sharpness_percent: 88
            }),
            Ok(PresentPassRecipe {
                shader: PresentShaderKind::Fsr1Rcas,
                linear_sampler: false,
                sharpness_percent: 88,
            })
        );
        assert_eq!(
            recipe_for_step(PresentPassStep::Sharpen {
                sharpness_percent: 100
            }),
            Ok(PresentPassRecipe {
                shader: PresentShaderKind::Fsr1Rcas,
                linear_sampler: false,
                sharpness_percent: 100,
            })
        );
        assert_eq!(
            recipe_for_step(PresentPassStep::Sharpen {
                sharpness_percent: 101
            }),
            Err(VkBackendError::RecorderStateViolation(
                "sharpness_percent_oob"
            ))
        );
    }

    #[test]
    fn push_constants_clear_color_and_chain_extent_validation() {
        let r = recipe_for_step(PresentPassStep::Sharpen {
            sharpness_percent: 50,
        })
        .unwrap();
        let pc = build_push_constants(r, 4, 8);
        assert_eq!(f32::from_le_bytes(pc[0..4].try_into().unwrap()), 0.5_f32);
        assert_eq!(f32::from_le_bytes(pc[4..8].try_into().unwrap()), 0.25_f32);
        assert_eq!(f32::from_le_bytes(pc[8..12].try_into().unwrap()), 0.125_f32);
        assert_eq!(f32::from_le_bytes(pc[12..16].try_into().unwrap()), 0.0_f32);

        let pc_zero = build_push_constants(r, 0, 0);
        assert_eq!(
            f32::from_le_bytes(pc_zero[4..8].try_into().unwrap()),
            0.0_f32
        );
        assert_eq!(
            f32::from_le_bytes(pc_zero[8..12].try_into().unwrap()),
            0.0_f32
        );

        let clear = background_clear_rgba_f32([0, 255, 51, 255]);
        assert!((clear[0] - 0.0).abs() < 1e-6);
        assert!((clear[1] - 1.0).abs() < 1e-6);
        assert!((clear[2] - 0.2).abs() < 1e-6);
        assert!((clear[3] - 1.0).abs() < 1e-6);

        let cfg = DisplayConfig {
            present_filter: PresentFilterMode::Fsr1,
            present_aa: PresentAaMode::Fxaa,
            aspect_ratio: AspectRatioMode::Force4x3,
            ..DisplayConfig::default()
        };
        let chain = plan_present_chain(
            Extent2D {
                width: 64,
                height: 36,
            },
            Extent2D {
                width: 160,
                height: 90,
            },
            &cfg,
        )
        .unwrap();
        assert_eq!(validate_chain_extents(&chain, 64, 36, 160, 90), Ok(()));
        assert!(validate_chain_extents(&chain, 0, 36, 160, 90).is_err());
        assert!(validate_chain_extents(&chain, 64, 0, 160, 90).is_err());
        assert!(validate_chain_extents(&chain, 64, 36, 0, 90).is_err());
        assert_eq!(
            validate_chain_extents(&chain, 64, 36, 160, 0),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 160,
                height: 0,
            })
        );
        assert_eq!(
            validate_chain_extents(&chain, 64, 36, 100, 90),
            Err(VkBackendError::RecorderStateViolation(
                "present_target_rect_oob"
            ))
        );
        assert_eq!(
            validate_chain_extents(&chain, 64, 36, 160, 80),
            Err(VkBackendError::RecorderStateViolation(
                "present_target_rect_oob"
            ))
        );

        let rect = PresentRect {
            x: 20,
            y: 0,
            width: 120,
            height: 90,
        };
        assert_eq!(
            intermediate_step_extent(PresentPassStep::PostAa(PresentAaMode::Fxaa), 64, 36, rect),
            (64, 36)
        );
        assert_eq!(
            intermediate_step_extent(
                PresentPassStep::ScaleFilter(PresentFilterMode::Fsr1),
                64,
                36,
                rect
            ),
            (120, 90)
        );
    }

    #[test]
    fn present_bounds_and_scratch_matching_boundaries() {
        let valid_rect = PresentRect {
            x: 0,
            y: 0,
            width: 120,
            height: 90,
        };
        assert_eq!(
            validate_present_bounds(0, valid_rect, 64, 36, 160, 90),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_present_chain_len"
            ))
        );
        assert_eq!(
            validate_present_bounds(4, valid_rect, 64, 36, 160, 90),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_present_chain_len"
            ))
        );
        assert_eq!(
            validate_present_bounds(
                1,
                PresentRect {
                    x: -1,
                    y: 0,
                    width: 10,
                    height: 10
                },
                64,
                36,
                160,
                90
            ),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_present_target_rect"
            ))
        );
        assert_eq!(
            validate_present_bounds(
                1,
                PresentRect {
                    x: 0,
                    y: -1,
                    width: 10,
                    height: 10
                },
                64,
                36,
                160,
                90
            ),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_present_target_rect"
            ))
        );
        assert_eq!(
            validate_present_bounds(
                1,
                PresentRect {
                    x: 0,
                    y: 0,
                    width: 0,
                    height: 10
                },
                64,
                36,
                160,
                90
            ),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_present_target_rect"
            ))
        );
        assert_eq!(
            validate_present_bounds(
                1,
                PresentRect {
                    x: 0,
                    y: 0,
                    width: 10,
                    height: 0
                },
                64,
                36,
                160,
                90
            ),
            Err(VkBackendError::RecorderStateViolation(
                "invalid_present_target_rect"
            ))
        );
        assert_eq!(
            validate_present_bounds(
                1,
                PresentRect {
                    x: 10,
                    y: 5,
                    width: 10,
                    height: 10
                },
                64,
                36,
                160,
                90
            ),
            Ok(())
        );

        let rgba = ash::vk::Format::R8G8B8A8_UNORM;
        let bgra = ash::vk::Format::B8G8R8A8_UNORM;
        assert!(scratch_matches(64, 36, rgba, 64, 36, rgba));
        assert!(!scratch_matches(64, 36, rgba, 32, 36, rgba));
        assert!(!scratch_matches(64, 36, rgba, 64, 18, rgba));
        assert!(!scratch_matches(64, 36, rgba, 64, 36, bgra));

        // [D2] checked_rgba8_byte_len rejects overflow instead of saturating.
        assert_eq!(checked_rgba8_byte_len(64, 36, "overflow"), Ok((9216, 9216)));
        assert_eq!(
            checked_rgba8_byte_len(u32::MAX, u32::MAX, "src_size_overflow"),
            Err(VkBackendError::ReadbackError(String::from(
                "src_size_overflow"
            )))
        );

        // [B3] resolve_wait_teardown guards GPU use-after-free under VK_TIMEOUT.
        assert_eq!(resolve_wait_teardown(Ok(())), (Ok(()), true));
        assert_eq!(
            resolve_wait_teardown(Err(ash::vk::Result::ERROR_DEVICE_LOST)),
            (
                Err(VkBackendError::VulkanApi {
                    op: "vkWaitForFences",
                    code: ash::vk::Result::ERROR_DEVICE_LOST.as_raw(),
                }),
                true
            )
        );
        assert_eq!(
            resolve_wait_teardown(Err(ash::vk::Result::TIMEOUT)),
            (
                Err(VkBackendError::VulkanApi {
                    op: "vkWaitForFences",
                    code: ash::vk::Result::TIMEOUT.as_raw(),
                }),
                false
            )
        );
    }

    fn build_high_contrast_test_image(w: u32, h: u32) -> Vec<u8> {
        let cap = usize::try_from(w.saturating_mul(h).saturating_mul(4)).unwrap_or(0);
        let mut rgba = Vec::with_capacity(cap);
        for y in 0..h {
            for x in 0..w {
                let px = if x < w / 2 {
                    // Left half: crisp diagonal edge (white above diagonal, dark blue below).
                    if x.saturating_mul(h) >= y.saturating_mul(w / 2) {
                        [240_u8, 240, 240, 255]
                    } else {
                        [16_u8, 32, 80, 255]
                    }
                } else {
                    // Right half: 2x2 high-contrast checkerboard.
                    if ((x / 2) ^ (y / 2)) & 1 == 0 {
                        [230_u8, 60, 40, 255]
                    } else {
                        [30_u8, 200, 180, 255]
                    }
                };
                rgba.extend_from_slice(&px);
            }
        }
        rgba
    }

    fn pixel_at(rgba: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
        let idx = usize::try_from(y.saturating_mul(width).saturating_add(x).saturating_mul(4))
            .unwrap_or(0);
        [
            rgba[idx],
            rgba[idx.saturating_add(1)],
            rgba[idx.saturating_add(2)],
            rgba[idx.saturating_add(3)],
        ]
    }

    fn run_present_cfg(
        exec: &mut super::PresentPassExecutor,
        ctx: &crate::VkHeadlessContext,
        src: &[u8],
        cfg: &DisplayConfig,
    ) -> Vec<u8> {
        exec.execute_rgba8(ctx, src, 64, 36, 160, 90, cfg).unwrap()
    }

    fn run_stretch(
        exec: &mut super::PresentPassExecutor,
        ctx: &crate::VkHeadlessContext,
        src: &[u8],
        filter: PresentFilterMode,
        aa: PresentAaMode,
        sharpness: u8,
    ) -> Vec<u8> {
        let cfg = DisplayConfig {
            present_filter: filter,
            present_aa: aa,
            fsr_sharpness_percent: sharpness,
            aspect_ratio: AspectRatioMode::Stretch,
            ..DisplayConfig::default()
        };
        run_present_cfg(exec, ctx, src, &cfg)
    }

    #[test]
    fn rtx_w26a2_present_filters_and_aa_chain() {
        use super::PresentPassExecutor;
        use crate::{VkHeadlessConfig, VkHeadlessContext};

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let mut exec = PresentPassExecutor::new(&ctx).unwrap();
        let (src_w, src_h, dst_w, dst_h) = (64_u32, 36_u32, 160_u32, 90_u32);
        let src = build_high_contrast_test_image(src_w, src_h);

        // Fail-closed error checks on invalid input length and invalid config.
        assert!(
            exec.execute_rgba8(
                &ctx,
                &src[..16],
                src_w,
                src_h,
                dst_w,
                dst_h,
                &DisplayConfig::default(),
            )
            .is_err()
        );
        let bad_cfg = DisplayConfig {
            fsr_sharpness_percent: 101,
            ..DisplayConfig::default()
        };
        assert!(
            exec.execute_rgba8(&ctx, &src, src_w, src_h, dst_w, dst_h, &bad_cfg)
                .is_err()
        );

        let none = PresentAaMode::None;

        // 1. All PresentFilterMode variants (Stretch so full 160x90 is active).
        let out_nearest = run_stretch(&mut exec, &ctx, &src, PresentFilterMode::Nearest, none, 0);
        let out_bilinear = run_stretch(&mut exec, &ctx, &src, PresentFilterMode::Bilinear, none, 0);
        let out_bicubic = run_stretch(&mut exec, &ctx, &src, PresentFilterMode::Bicubic, none, 0);
        let out_lanczos = run_stretch(&mut exec, &ctx, &src, PresentFilterMode::Lanczos, none, 0);
        let out_scaleforce = run_stretch(
            &mut exec,
            &ctx,
            &src,
            PresentFilterMode::ScaleForce,
            none,
            0,
        );
        let out_fsr0 = run_stretch(&mut exec, &ctx, &src, PresentFilterMode::Fsr1, none, 0);
        let out_fsr88 = run_stretch(&mut exec, &ctx, &src, PresentFilterMode::Fsr1, none, 88);

        let expected_len = usize::try_from(dst_w.saturating_mul(dst_h).saturating_mul(4)).unwrap();
        assert_eq!(out_nearest.len(), expected_len);
        // [D3] Lock non-inverted orientation and RGBA channel order on interior regions of out_nearest.
        assert_eq!(pixel_at(&out_nearest, dst_w, 50, 5), [240, 240, 240, 255]);
        assert_eq!(pixel_at(&out_nearest, dst_w, 10, 80), [16, 32, 80, 255]);
        assert_eq!(pixel_at(&out_nearest, dst_w, 81, 1), [230, 60, 40, 255]);
        assert_ne!(out_nearest, out_bilinear);
        assert_ne!(out_bilinear, out_bicubic);
        assert_ne!(out_bicubic, out_lanczos);
        assert_ne!(out_bilinear, out_scaleforce);
        assert_ne!(
            out_fsr0, out_fsr88,
            "FSR RCAS sharpness 88% must differ from 0%"
        );

        // 2. All PresentAaMode variants (None, FXAA, SMAA) including 3-pass PostAa -> EASU -> RCAS.
        let out_fxaa = run_stretch(
            &mut exec,
            &ctx,
            &src,
            PresentFilterMode::Bilinear,
            PresentAaMode::Fxaa,
            0,
        );
        let out_smaa = run_stretch(
            &mut exec,
            &ctx,
            &src,
            PresentFilterMode::Bilinear,
            PresentAaMode::Smaa,
            0,
        );
        let out_smaa_fsr = run_stretch(
            &mut exec,
            &ctx,
            &src,
            PresentFilterMode::Fsr1,
            PresentAaMode::Smaa,
            88,
        );
        assert_ne!(out_fxaa, out_bilinear);
        assert_ne!(out_smaa, out_bilinear);
        assert_ne!(out_smaa_fsr, out_fsr88);
        assert_eq!(exec.cached_pipeline_count(), 8);

        // 3. AspectRatioMode::Force4x3 pillarbox verification with custom background_rgba.
        let bg = [16_u8, 48, 96, 255];
        let cfg_4x3 = DisplayConfig {
            present_filter: PresentFilterMode::Fsr1,
            present_aa: PresentAaMode::Fxaa,
            fsr_sharpness_percent: 88,
            aspect_ratio: AspectRatioMode::Force4x3,
            background_rgba: bg,
            ..DisplayConfig::default()
        };
        let out_4x3 = run_present_cfg(&mut exec, &ctx, &src, &cfg_4x3);
        assert_eq!(pixel_at(&out_4x3, dst_w, 5, 45), bg);
        assert_eq!(pixel_at(&out_4x3, dst_w, 155, 45), bg);
        assert_ne!(pixel_at(&out_4x3, dst_w, 80, 45), bg);
        assert_eq!(exec.cached_pipeline_count(), 8);

        exec.destroy(&ctx).unwrap();
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w26a2_executor_init_guard_drop_cleans_up_with_zero_vl_leaks() {
        use super::{ExecutorInitGuard, create_sampler, create_shader_module};
        use crate::resources::dev_handles;
        use crate::shaders::PRESENT_FULLSCREEN_VERT_SPV;
        use crate::{VkHeadlessConfig, VkHeadlessContext};

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        {
            let (_, dev) = dev_handles(&ctx).unwrap();
            let mut guard = ExecutorInitGuard::new(dev);
            guard.vert_module =
                Some(create_shader_module(dev, PRESENT_FULLSCREEN_VERT_SPV).unwrap());
            guard.linear_sampler = Some(create_sampler(dev, ash::vk::Filter::LINEAR).unwrap());
            // Drop `guard` without calling `finish()`: rollback must destroy both handles cleanly.
        }
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn w26_delta1_b2_pending_submission_gate_lifecycle() {
        use super::PendingSubmissionGate;
        use ash::vk;

        let mut gate: PendingSubmissionGate<u32> = PendingSubmissionGate::new();
        assert!(!gate.has_pending());
        let mut destroyed = Vec::new();
        assert!(
            gate.poll_before_use(|_| Err(vk::Result::ERROR_UNKNOWN), |id| destroyed.push(id))
                .is_ok()
        );
        assert!(
            gate.try_reap_for_destroy(|_| Err(vk::Result::ERROR_UNKNOWN), |id| destroyed.push(id))
        );

        // 1. Timeout stores in-flight submission.
        gate.store_in_flight(42);
        assert!(gate.has_pending());

        // 2. Retry while still in flight -> fails closed, does NOT destroy or clear pending.
        let retry_err = gate
            .poll_before_use(
                |&id| {
                    assert_eq!(id, 42);
                    Err(vk::Result::TIMEOUT)
                },
                |id| destroyed.push(id),
            )
            .unwrap_err();
        assert!(matches!(
            retry_err,
            VkBackendError::VulkanApi {
                op: "vkWaitForFences",
                ..
            }
        ));
        assert!(gate.has_pending());
        assert!(format!("{gate:?}").contains("has_pending: true"));
        assert_eq!(destroyed, Vec::<u32>::new());

        // 3. Destroy while still in flight -> blocked (returns false), does NOT destroy or clear pending.
        assert!(!gate.try_reap_for_destroy(
            |&id| {
                assert_eq!(id, 42);
                Err(vk::Result::TIMEOUT)
            },
            |id| destroyed.push(id),
        ));
        assert!(gate.has_pending());
        assert!(format!("{gate:?}").contains("has_pending: true"));
        assert_eq!(destroyed, Vec::<u32>::new());

        // 4. Completion -> reaps and destroys pending submission exactly once, unblocking reuse & teardown.
        assert!(
            gate.poll_before_use(
                |&id| {
                    assert_eq!(id, 42);
                    Ok(())
                },
                |id| destroyed.push(id),
            )
            .is_ok()
        );
        assert!(!gate.has_pending());
        assert_eq!(destroyed, vec![42]);
        assert!(
            gate.try_reap_for_destroy(|_| Err(vk::Result::ERROR_UNKNOWN), |id| destroyed.push(id))
        );

        // 5. DeviceLost on poll_before_use -> reaps once and propagates ERROR_DEVICE_LOST.
        gate.store_in_flight(99);
        let lost_err = gate
            .poll_before_use(
                |_| Err(vk::Result::ERROR_DEVICE_LOST),
                |id| destroyed.push(id),
            )
            .unwrap_err();
        assert_eq!(
            lost_err,
            VkBackendError::VulkanApi {
                op: "vkWaitForFences",
                code: vk::Result::ERROR_DEVICE_LOST.as_raw(),
            }
        );
        assert!(!gate.has_pending());
        assert_eq!(destroyed, vec![42, 99]);

        // 6. DeviceLost on try_reap_for_destroy -> reaps once and permits executor teardown.
        gate.store_in_flight(100);
        assert!(gate.try_reap_for_destroy(
            |_| Err(vk::Result::ERROR_DEVICE_LOST),
            |id| destroyed.push(id),
        ));
        assert!(!gate.has_pending());
        assert_eq!(destroyed, vec![42, 99, 100]);
    }

    #[test]
    fn rtx_w26_delta1_b2_foreign_context_rejected_before_ffi() {
        use super::PresentPassExecutor;
        use crate::{VkHeadlessConfig, VkHeadlessContext};

        let mk_ctx = || {
            VkHeadlessContext::new(&VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            })
            .unwrap()
        };
        let ctx_a = mk_ctx();
        let ctx_b = mk_ctx();
        let mut exec = PresentPassExecutor::new(&ctx_a).unwrap();
        let err = exec
            .execute_rgba8(
                &ctx_b,
                &[255, 0, 0, 255],
                1,
                1,
                1,
                1,
                &DisplayConfig::default(),
            )
            .unwrap_err();
        assert_eq!(
            err,
            VkBackendError::RecorderStateViolation("present_executor_foreign_context")
        );
        exec.destroy(&ctx_a).unwrap();
        assert_eq!(ctx_a.finish().unwrap().error_count, 0);
        assert_eq!(ctx_b.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w26_delta2_foreign_destroy_preserves_ownership_and_cleans_up() {
        use super::PresentPassExecutor;
        use crate::{VkHeadlessConfig, VkHeadlessContext};

        let mk_ctx = || {
            VkHeadlessContext::new(&VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            })
            .unwrap()
        };
        let ctx_a = mk_ctx();
        let ctx_b = mk_ctx();
        let exec = PresentPassExecutor::new(&ctx_a).unwrap();

        let (exec, err) = exec.destroy(&ctx_b).unwrap_err();
        assert_eq!(
            err,
            VkBackendError::RecorderStateViolation("present_executor_foreign_context")
        );

        exec.destroy(&ctx_a).unwrap();
        assert_eq!(ctx_a.finish().unwrap().error_count, 0);
        assert_eq!(ctx_b.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w26_delta2_timeout_destroy_refused_then_completion_reaps_once() {
        use ash::vk;

        use super::PresentPassExecutor;
        use crate::resources::dev_handles;
        use crate::{VkHeadlessConfig, VkHeadlessContext};

        let ctx = VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let mut exec = PresentPassExecutor::new(&ctx).unwrap();
        let fence = exec.inject_pending_submission_for_test(&ctx).unwrap();

        let exec_err = exec
            .execute_rgba8(
                &ctx,
                &[255, 0, 0, 255],
                1,
                1,
                1,
                1,
                &DisplayConfig::default(),
            )
            .unwrap_err();
        assert_eq!(
            exec_err,
            VkBackendError::VulkanApi {
                op: "vkWaitForFences",
                code: vk::Result::TIMEOUT.as_raw(),
            }
        );

        let (exec, destroy_err) = exec.destroy(&ctx).unwrap_err();
        assert_eq!(
            destroy_err,
            VkBackendError::RecorderStateViolation("present_pass_submission_still_in_flight")
        );

        // Signal the real Vulkan fence on the real queue and wait for GPU completion.
        let (h, dev) = dev_handles(&ctx).unwrap();
        // SAFETY: `h.queue` and `fence` belong to `dev`; empty submit signals `fence` once queued work completes.
        unsafe { dev.queue_submit(h.queue, &[], fence) }.unwrap();
        // SAFETY: `fence` was just submitted on `dev`.
        unsafe { dev.wait_for_fences(&[fence], true, u64::MAX) }.unwrap();

        exec.destroy(&ctx).unwrap();
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn rtx_w27_d1_b1_drain_and_destroy_on_shutdown_reaps_signaled_fence() {
        use super::PresentPassExecutor;
        use crate::{VkHeadlessConfig, VkHeadlessContext};

        let mk_ctx = || {
            VkHeadlessContext::new(&VkHeadlessConfig {
                require_validation: true,
                extra_instance_extensions: Vec::new(),
                extra_device_extensions: Vec::new(),
                device_name_filter: None,
            })
            .unwrap()
        };
        let ctx = mk_ctx();
        let foreign_ctx = mk_ctx();
        let mut exec = PresentPassExecutor::new(&ctx).unwrap();
        exec.inject_delayed_pending_submission_for_shutdown_test(
            &ctx,
            std::time::Duration::from_millis(40),
        )
        .unwrap();

        // 1. Foreign context rejected before FFI, retaining ownership of `exec`.
        let (exec, foreign_err) = exec
            .drain_and_destroy_on_shutdown(&foreign_ctx, 1_000_000)
            .unwrap_err();
        assert_eq!(
            foreign_err,
            VkBackendError::RecorderStateViolation("present_executor_foreign_context")
        );

        // 2. Short timeout (1 ms < 40 ms) still times out cleanly, returning ownership of `exec`.
        let (exec, timeout_err) = exec
            .drain_and_destroy_on_shutdown(&ctx, 1_000_000)
            .unwrap_err();
        assert_eq!(
            timeout_err,
            VkBackendError::RecorderStateViolation("present_pass_submission_still_in_flight")
        );

        // 3. Shutdown drain (5 s) waits on the named fence until signaller submits, joins
        //    signaller before destroy_semaphore, reaps once, and ctx.finish() reports 0 VL errors.
        exec.drain_and_destroy_on_shutdown(&ctx, 5_000_000_000)
            .unwrap();
        assert_eq!(ctx.finish().unwrap().error_count, 0);
        assert_eq!(foreign_ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn viewport_for_target_rect_flips_only_inside_rect() {
        let rect = PresentRect {
            x: 16,
            y: 8,
            width: 224,
            height: 128,
        };
        let normal = super::viewport_for_target_rect(rect, false);
        assert_eq!(normal.x.to_bits(), 16.0_f32.to_bits());
        assert_eq!(normal.y.to_bits(), 8.0_f32.to_bits());
        assert_eq!(normal.width.to_bits(), 224.0_f32.to_bits());
        assert_eq!(normal.height.to_bits(), 128.0_f32.to_bits());
        assert_eq!(normal.min_depth.to_bits(), 0.0_f32.to_bits());
        assert_eq!(normal.max_depth.to_bits(), 1.0_f32.to_bits());

        let flipped = super::viewport_for_target_rect(rect, true);
        assert_eq!(flipped.x.to_bits(), 16.0_f32.to_bits());
        assert_eq!(flipped.y.to_bits(), 136.0_f32.to_bits());
        assert_eq!(flipped.width.to_bits(), 224.0_f32.to_bits());
        assert_eq!(flipped.height.to_bits(), (-128.0_f32).to_bits());
        assert_eq!(flipped.min_depth.to_bits(), 0.0_f32.to_bits());
        assert_eq!(flipped.max_depth.to_bits(), 1.0_f32.to_bits());
    }
}
