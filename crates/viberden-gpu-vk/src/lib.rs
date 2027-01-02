//! Vulkan 1.3+ GPU backend contracts and unsafe island for VibeRden (Layer 2).
//!
//! Pure contract submodules carry `#![forbid(unsafe_code)]` and run headlessly without a Vulkan
//! driver; controlled `unsafe` `ash` FFI islands live alongside them inside this crate.

pub mod astc;
pub(crate) mod astc_gpu;
pub(crate) mod bindless_heap;
pub(crate) mod by_address;
pub(crate) mod cache_budget;
pub(crate) mod clock_hold;
pub(crate) mod cmd_ops;
pub mod context;
pub(crate) mod context_probe;
pub(crate) mod crash_trail;
pub mod device_policy;
#[cfg(target_os = "android")]
pub(crate) mod driver_file;
pub mod fermi_2d_sink;
pub(crate) mod gpu_profiler;
pub mod headless;
pub(crate) mod held_surfaces;
pub mod kepler_compute_sink;
pub mod maxwell_3d;
pub(crate) mod maxwell_3d_pool;
pub mod maxwell_3d_sink;
pub mod maxwell_3d_state;
pub mod present_passes;
pub mod rdc_capture;
pub mod recorder;
pub(crate) mod renderdoc_api;
pub(crate) mod resident_surfaces;
pub(crate) mod resources;
pub mod seams;
pub mod shader_disk_cache;
pub mod shaders;
pub(crate) mod shaders_ahead;
pub(crate) mod shared_list;
pub(crate) mod spans;
pub(crate) mod surface_bytes;
pub(crate) mod swapchain;
pub(crate) mod upload_arena;
#[cfg(windows)]
pub(crate) mod win32_headless;
pub mod window_presenter;

use std::{error::Error, fmt};

use viberden_gpu_core::PixelFormat;
use viberden_shader::ShaderError;

pub use clock_hold::clock_hold_outcome;
pub use context::{
    HeadlessSurfaceKind, ValidationReport, VkAdapterSummary, VkHeadlessConfig, VkHeadlessContext,
    probe_selected_gpu_summary,
};
pub use crash_trail::crash_trail_report;
#[cfg(target_os = "android")]
pub use driver_file::{check_driver_file, driver_file, set_driver_file};
pub use device_policy::{
    DRIVER_QUIRKS, DeviceCaps, DeviceFacts, DeviceFeatureBits, DevicePolicy, DeviceType, DriverId,
    DriverQuirkSpec, DriverVersion, QuirkEffect, QuirkLogEntry, QuirkMatch, VENDOR_AMD, VENDOR_ARM,
    VENDOR_INTEL, VENDOR_MESA, VENDOR_NVIDIA, VENDOR_QUALCOMM, VulkanApiVersion,
    decode_driver_version, evaluate_device_policy, evaluate_device_policy_with_quirks,
};
pub use fermi_2d_sink::{VkFermi2dSink, VkFermi2dSinkConfig};
pub use headless::{HeadlessRenderSummary, RenderedFrame, VkHeadlessRenderer};
pub use kepler_compute_sink::{
    ComputeImageContext, ComputeImageContextPerf, ComputePerfSnapshot, VkKeplerComputeSink,
    VkKeplerComputeSinkConfig,
};
pub use maxwell_3d::{
    AsyncPipelineCompileMode, ForgottenLeftovers, Maxwell3dClearColor, Maxwell3dDeviceLimits,
    Maxwell3dDrawDesc, Maxwell3dIndexType, Maxwell3dPipelineKey, Maxwell3dScissor,
    Maxwell3dSessionConfig, Maxwell3dSharedSsboGroup, Maxwell3dStorageImageInput,
    Maxwell3dTessellationStages, Maxwell3dTopology, Maxwell3dVertexAttribute,
    Maxwell3dVertexFormat, Maxwell3dVertexInputRate, Maxwell3dVertexLayout,
    Maxwell3dVertexStreamLayout, Maxwell3dViewport, Maxwell3dVkPipeline, Maxwell3dVkSession,
    PipelineCacheIdentity, PipelineCompileRequest, Vk3dPerfSnapshot, color_output_type_for_rt,
    decode_pipeline_cache_blob, encode_pipeline_cache_blob, global_desc_diag, global_desc_pm_diag,
    global_desc_ubo_np_split, global_driver_times, global_gpu_cond_diag,
    global_deferred_clear_diag, global_fb_top_shapes, global_outside_break_diag,
    global_render_pass_diag,
    load_pipeline_cache_from_disk, map_rt_format_to_vk, pixel_format_to_maxwell_rt,
    record_gpu_cond_cpu_fallback, record_gpu_cond_cpu_fast, record_gpu_cond_cpu_fast_n,
    save_pipeline_cache_to_disk,
};
pub use maxwell_3d_pool::{
    DEFAULT_MAX_COMPILED_PIPELINES, MAX_PREFETCH_QUEUE_DEPTH, ShaderBuildCounters,
    ShaderBuildSnapshot, VramHolders, VramUsageCounters, VramUsageSnapshot,
};
pub use maxwell_3d_sink::{
    ActiveDescPools, CPU_READ, CbufCacheDiag, DataOpSeqGuard, DmaBlit, EarlyLandOutcome,
    EarlySsboBatchLandCallback, EarlySsboLandCallback, EarlySsboLandItem, EarlySsboLandSpans,
    ImageOp, ImageOpSeqGuard,
    ImageWritesInFlight, ImageWritesQuickSnapshot, LandedSsbo, LandedSsbos,
    MAX_ASTC_DECODED_SURFACE_BYTES,
    MAX_SHADER_CODE_BYTES, QueuedFrame, ShaderDumpTarget, SharedImageWrites, SplitDataStage,
    SplitImageStage, UndoJournal, UndoJournalDiag, UndoWriteScratch, UnknownWriteSrc,
    VkMaxwell3dLandHandle,
    VkMaxwell3dPresentHandle,
    VkMaxwell3dSink, VkMaxwell3dSinkConfig, VkMaxwell3dWindowPresentConfig, WordInFlight,
    global_clear_diag, global_cp_ssbo_diag, global_draw_ssbo_hot_diag, global_draw_ssbo_miss_diag,
    global_geom_inline_diag, global_heap_diag,
    global_heap_ns_diag, global_heap_slow_why_diag, current_ssbo_arm_site,
    global_image_write_wait_causes, global_rt_miss_diag, global_tex_memo_abs_diag,
    global_ssbo_patch_diag,
    global_ssbo_no_stamps_samples, global_ssbo_probe_diag, global_unknown_write_src_counts,
    ReportPhysOverlap, ZPassNarrowReason, enter_data_op_seq, enter_image_op_seq,
    fetch_maxwell_shader_bytecode,
    fetch_maxwell_textures_2d, map_maxwell_blend_factor, map_maxwell_blend_op,
    map_maxwell_compare_op, map_maxwell_cull_face, map_maxwell_front_face, map_maxwell_rt_format,
    map_maxwell_stencil_op, map_maxwell_topology, map_maxwell_vertex_format,
    map_maxwell_vertex_layout, map_maxwell_viewport, read_rt_pixels_from_bus,
    read_zeta_d32_from_bus, resolve_msaa_sample_count, write_rt_readback_to_bus,
    write_zeta_d32_to_bus,
};
pub use maxwell_3d_state::{
    BlendFactor, BlendOp, BlendState, CompareOp, CullMode, DepthBiasMode, DepthBiasParams,
    DepthState, FrontFace, ListRestart, LogicOp, MAX_TEXTURE_2D_SLOTS, Maxwell3dAddressMode,
    Maxwell3dFilter, Maxwell3dSampleCount, Maxwell3dSamplerConfig, Maxwell3dSamplerReduction,
    Maxwell3dTexture2dUpload, MaxwellDepthFormat, PolygonMode, PrimitiveRestartMode,
    RasterizerState, SampleGrid, StencilFaceState, StencilOp, StencilState,
};
pub use present_passes::{
    PresentPassExecutor, PresentPassRecipe, background_clear_rgba_f32, build_push_constants,
    intermediate_step_extent, recipe_for_step, validate_chain_extents,
};
pub use rdc_capture::{RdcCapture, RdcCaptureState};
pub use recorder::{DrawBindMask, OpenPassState, RecordedAction, RecorderState};
pub use seams::{
    BASELINE_DEVICE_EXTENSIONS, BASELINE_INSTANCE_EXTENSIONS, GlobalDrainReason,
    HEADLESS_INSTANCE_EXTENSIONS, MAX_VK_EXTENSION_NAME_BYTES, PresentSlotQueue,
    PresentSlotReservation, PresentSlotToken, SwapchainHookPhase, SwapchainHookState,
    VALIDATION_INSTANCE_EXTENSIONS, VALIDATION_LAYER_NAME, VkExtensionRequests,
    validate_swapchain_format,
};
pub use shader_disk_cache::{ShaderDiskCache, ShaderDiskCacheStats};
pub use shaders::{
    PRESENT_BICUBIC_FRAG_SPV, PRESENT_COPY_FRAG_SPV, PRESENT_FSR1_EASU_FRAG_SPV,
    PRESENT_FSR1_RCAS_FRAG_SPV, PRESENT_FULLSCREEN_VERT_SPV, PRESENT_FXAA_FRAG_SPV,
    PRESENT_LANCZOS_FRAG_SPV, PRESENT_SCALEFORCE_FRAG_SPV, PRESENT_SMAA_FRAG_SPV,
    PresentShaderKind, QUAD_FRAG_SPV, QUAD_VERT_SPV, SPIRV_MAGIC, validate_spirv_words,
};
pub use shaders_ahead::shaders_ahead_outcome;
pub use swapchain::PresentModeSelection;
pub use window_presenter::{
    PresentedScreenshot, SwapchainPresentConfig, SwapchainPresentStats, VkSwapchainPresenter,
};

/// Typed error returned by pure Vulkan contracts (`0.6c`) and the Vulkan backend (`0.6d`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VkBackendError {
    /// Required Vulkan 1.3 baseline feature, extension, or device limit is absent.
    MissingBaselineFeature(&'static str),
    /// The Vulkan driver that the player chose does not open.
    DriverFile { file: String, reason: String },
    /// Validation was requested but `VK_LAYER_KHRONOS_validation` or `VK_EXT_debug_utils` is missing.
    ValidationLayerUnavailable(&'static str),
    /// One or more Vulkan validation errors were captured during execution.
    ValidationError(String),
    /// Raw Vulkan API call returned a negative `VkResult` error code.
    VulkanApi { op: &'static str, code: i32 },
    /// `vkAllocateMemory` refused `size_bytes` of the memory type with `flags`
    /// (`VkMemoryPropertyFlags`).
    MemoryAllocation {
        size_bytes: u64,
        flags: u32,
        code: i32,
    },
    /// Extra Vulkan instance or device extension name violated ASCII or length rules.
    InvalidExtensionName(String),
    /// Swapchain pixel format is rejected (or forbidden while Frame Generation is active).
    UnsupportedSwapchainFormat(PixelFormat),
    /// Active swapchain must be suspended via `suspend()` before resize, recreate, or detach.
    SwapchainNotSuspended,
    /// Swapchain hook state machine rejected an operation in its current phase.
    SwapchainStateViolation(&'static str),
    /// Swapchain extent had zero width or height.
    InvalidSwapchainExtent { width: u32, height: u32 },
    /// Present backpressure slot queue has no free slot available (`docs/architecture.md` §8.4).
    PresentQueueFull { capacity: u32 },
    /// Present slot reservation/bind/release contract violation (stale generation, incomplete fence, or double release).
    PresentSlotViolation(&'static str),
    /// Command-buffer recorder rejected a packet or lifecycle transition (VUID / bounds guard).
    RecorderStateViolation(&'static str),
    /// Packet variant or operand kind is unsupported by the current backend stage.
    UnsupportedPacket(&'static str),
    /// Optional host Vulkan device format or feature required by the guest is unsupported.
    UnsupportedDeviceFeature(&'static str),
    /// Monotonic `GpuFenceSeq` counter reached `u64::MAX` and cannot advance further.
    FenceExhausted,
    /// Referenced generational resource handle is unknown or retired in the backend table.
    UnknownResourceHandle(&'static str),
    /// GPU readback or staging transfer failed.
    ReadbackError(String),
    /// Guest shader parsing, lowering, or SPIR-V emission/validation failed.
    Shader(ShaderError),
}

impl fmt::Display for VkBackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingBaselineFeature(x) => write!(f, "missing Vulkan 1.3 baseline: {x}"),
            Self::DriverFile { file, reason } => {
                write!(f, "the Vulkan driver `{file}` does not open: {reason}")
            }
            Self::ValidationLayerUnavailable(x) => write!(f, "validation unavailable: {x}"),
            Self::ValidationError(m) => write!(f, "Vulkan validation error: {m}"),
            Self::VulkanApi { op, code } => write!(f, "Vulkan `{op}` failed: VkResult({code})"),
            Self::MemoryAllocation {
                size_bytes,
                flags,
                code,
            } => write!(
                f,
                "Vulkan `vkAllocateMemory` failed: VkResult({code}) flags={flags:#x} len={size_bytes}"
            ),
            Self::InvalidExtensionName(n) => write!(f, "invalid Vulkan extension name: `{n}`"),
            Self::UnsupportedSwapchainFormat(p) => write!(f, "unsupported swapchain format: {p:?}"),
            Self::SwapchainNotSuspended => write!(f, "swapchain not suspended"),
            Self::SwapchainStateViolation(r) => write!(f, "swapchain state violation: {r}"),
            Self::InvalidSwapchainExtent {
                width: w,
                height: h,
            } => {
                write!(f, "invalid swapchain extent: {w}x{h}")
            }
            Self::PresentQueueFull { capacity } => {
                write!(f, "present slot queue full (capacity {capacity})")
            }
            Self::PresentSlotViolation(r) => write!(f, "present slot violation: {r}"),
            Self::RecorderStateViolation(r) => write!(f, "recorder state violation: {r}"),
            Self::UnsupportedPacket(k) => write!(f, "unsupported render packet: {k}"),
            Self::UnsupportedDeviceFeature(k) => {
                write!(f, "unsupported Vulkan device feature: {k}")
            }
            Self::FenceExhausted => write!(f, "GPU fence sequence exhausted"),
            Self::UnknownResourceHandle(k) => write!(f, "unknown resource handle: {k}"),
            Self::ReadbackError(m) => write!(f, "GPU readback error: {m}"),
            Self::Shader(err) => write!(f, "shader translation error: {err}"),
        }
    }
}

impl Error for VkBackendError {}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use viberden_gpu_core::PixelFormat;
    use viberden_shader::ShaderError;

    use super::VkBackendError;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn vk_backend_error_display_and_traits_cover_all_variants() {
        assert_send_sync::<VkBackendError>();

        let cases: [(VkBackendError, &[&str]); 19] = [
            (
                VkBackendError::DriverFile {
                    file: String::from("vulkan.so"),
                    reason: String::from("no such file"),
                },
                &["vulkan.so", "no such file"],
            ),
            (
                VkBackendError::MissingBaselineFeature("dynamic_rendering"),
                &["missing Vulkan 1.3 baseline", "dynamic_rendering"],
            ),
            (
                VkBackendError::ValidationLayerUnavailable("VK_LAYER_KHRONOS_validation"),
                &["validation unavailable", "VK_LAYER_KHRONOS_validation"],
            ),
            (
                VkBackendError::ValidationError(String::from("VUID-04007")),
                &["Vulkan validation error", "VUID-04007"],
            ),
            (
                VkBackendError::VulkanApi {
                    op: "vkQueueSubmit",
                    code: -4,
                },
                &["vkQueueSubmit", "VkResult(-4)"],
            ),
            (
                VkBackendError::InvalidExtensionName(String::from("bad ext")),
                &["invalid Vulkan extension name", "bad ext"],
            ),
            (
                VkBackendError::UnsupportedSwapchainFormat(PixelFormat::Rgb565Unorm),
                &["unsupported swapchain format", "Rgb565Unorm"],
            ),
            (
                VkBackendError::SwapchainNotSuspended,
                &["swapchain not suspended"],
            ),
            (
                VkBackendError::SwapchainStateViolation("acquire_while_detached"),
                &["swapchain state violation", "acquire_while_detached"],
            ),
            (
                VkBackendError::InvalidSwapchainExtent {
                    width: 0,
                    height: 720,
                },
                &["invalid swapchain extent", "0x720"],
            ),
            (
                VkBackendError::PresentQueueFull { capacity: 1 },
                &["present slot queue full", "capacity 1"],
            ),
            (
                VkBackendError::PresentSlotViolation("stale_present_slot_generation"),
                &["present slot violation", "stale_present_slot_generation"],
            ),
            (
                VkBackendError::RecorderStateViolation("draw_outside_pass"),
                &["recorder state violation", "draw_outside_pass"],
            ),
            (
                VkBackendError::UnsupportedPacket("TemporalUpscale"),
                &["unsupported render packet", "TemporalUpscale"],
            ),
            (
                VkBackendError::UnsupportedDeviceFeature("d24_unorm_s8_uint"),
                &["unsupported Vulkan device feature", "d24_unorm_s8_uint"],
            ),
            (
                VkBackendError::FenceExhausted,
                &["GPU fence sequence exhausted"],
            ),
            (
                VkBackendError::UnknownResourceHandle("BufferHandle"),
                &["unknown resource handle", "BufferHandle"],
            ),
            (
                VkBackendError::ReadbackError(String::from("map_failed")),
                &["GPU readback error", "map_failed"],
            ),
            (
                VkBackendError::Shader(ShaderError::UnknownOpcode {
                    offset: 8,
                    word: 0xDEAD,
                }),
                &["shader translation error", "unknown Maxwell opcode"],
            ),
        ];

        for (err, expected_substrings) in cases {
            let rendered = err.to_string();
            for needle in expected_substrings {
                assert!(
                    rendered.contains(needle),
                    "expected `{needle}` in `{rendered}`"
                );
            }
            let as_dyn: &dyn Error = &err;
            assert!(as_dyn.source().is_none());
        }
    }
}
