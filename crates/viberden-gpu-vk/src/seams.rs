#![forbid(unsafe_code)]

//! Pure Vulkan 1.3 extension negotiation and swapchain hook lifecycle contracts
//! (`docs/architecture.md` §8.6.2, §8.6.3, §15).
//!
//! Keeps extension lists free of Vulkan 1.2/1.3 core-promoted extensions (`dynamicRendering`,
//! `timelineSemaphore`, and `extended_dynamic_state` live in core feature structs) and enforces
//! fail-closed swapchain suspension before resize, recreate, or detach.

use viberden_gpu_core::PixelFormat;
use viberden_types::{FrameId, GpuFenceSeq};

use crate::VkBackendError;

use SwapchainHookPhase as P;
use VkBackendError as E;

/// Maximum Vulkan extension name length in bytes (`VK_MAX_EXTENSION_NAME_SIZE - 1`, excluding NUL).
pub const MAX_VK_EXTENSION_NAME_BYTES: usize = 255;
/// Canonical Khronos Vulkan validation layer name.
pub const VALIDATION_LAYER_NAME: &str = "VK_LAYER_KHRONOS_validation";
/// Baseline instance extensions required for Vulkan 1.3+ presentation.
pub const BASELINE_INSTANCE_EXTENSIONS: &[&str] = &["VK_KHR_surface"];
/// Additional instance extensions required for headless replay (`VK_EXT_headless_surface`).
pub const HEADLESS_INSTANCE_EXTENSIONS: &[&str] = &["VK_EXT_headless_surface"];
/// Additional instance extensions required when validation layers are requested.
pub const VALIDATION_INSTANCE_EXTENSIONS: &[&str] =
    &["VK_EXT_debug_utils", "VK_EXT_validation_features"];
/// Baseline device extensions (omits Vulkan 1.2/1.3 core-promoted features).
pub const BASELINE_DEVICE_EXTENSIONS: &[&str] = &["VK_KHR_swapchain"];

/// Validated, deterministically deduplicated Vulkan instance/device extension and layer requests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VkExtensionRequests {
    pub instance_extensions: Vec<String>,
    pub device_extensions: Vec<String>,
    pub layers: Vec<String>,
}

type Res<T> = Result<T, VkBackendError>;

fn push_unique(out: &mut Vec<String>, items: &[&str]) {
    for &name in items {
        if !out.iter().any(|existing| existing == name) {
            out.push(name.to_owned());
        }
    }
}

fn push_validated_extras(out: &mut Vec<String>, extras: &[&str]) -> Res<()> {
    for &name in extras {
        let valid = !name.is_empty()
            && name.len() <= MAX_VK_EXTENSION_NAME_BYTES
            && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
        if !valid {
            return Err(E::InvalidExtensionName(name.to_owned()));
        }
        push_unique(out, &[name]);
    }
    Ok(())
}

impl VkExtensionRequests {
    /// Builds validated, deduplicated Vulkan instance/device extensions and layers for a session.
    ///
    /// Extra extension names must be `1..=MAX_VK_EXTENSION_NAME_BYTES` ASCII `[A-Za-z0-9_]` bytes.
    pub fn for_session(
        headless: bool,
        validation: bool,
        extra_instance: &[&str],
        extra_device: &[&str],
    ) -> Res<Self> {
        let mut instance_extensions = Vec::new();
        push_unique(&mut instance_extensions, BASELINE_INSTANCE_EXTENSIONS);
        if headless {
            push_unique(&mut instance_extensions, HEADLESS_INSTANCE_EXTENSIONS);
        }
        let mut layers = Vec::new();
        if validation {
            push_unique(&mut instance_extensions, VALIDATION_INSTANCE_EXTENSIONS);
            layers.push(VALIDATION_LAYER_NAME.to_owned());
        }
        push_validated_extras(&mut instance_extensions, extra_instance)?;

        let mut device_extensions = Vec::new();
        push_unique(&mut device_extensions, BASELINE_DEVICE_EXTENSIONS);
        push_validated_extras(&mut device_extensions, extra_device)?;

        Ok(Self {
            instance_extensions,
            device_extensions,
            layers,
        })
    }

    /// Leaves out what only a session that shows its pictures needs.
    pub(crate) fn leave_out_windows(&mut self) {
        (self.instance_extensions)
            .retain(|name| !BASELINE_INSTANCE_EXTENSIONS.contains(&name.as_str()));
        (self.device_extensions)
            .retain(|name| !BASELINE_DEVICE_EXTENSIONS.contains(&name.as_str()));
    }
}

/// Validates whether `format` is supported for a Vulkan swapchain surface (§8.6.3).
///
/// Accepts SDR/HDR10 formats (`Rgba8Unorm`, `Bgra8Unorm`, `Rgba8Srgb`, `A2B10G10R10Unorm`),
/// rejects `Rgb565Unorm`, and accepts `Rgba16Float` only when Frame Generation is inactive.
pub const fn validate_swapchain_format(format: PixelFormat, frame_gen_active: bool) -> Res<()> {
    use PixelFormat as F;
    match format {
        F::Rgba8Unorm | F::Bgra8Unorm | F::Rgba8Srgb | F::A2B10G10R10Unorm => Ok(()),
        F::Rgba16Float if !frame_gen_active => Ok(()),
        F::Rgb565Unorm | F::Rgba16Float => Err(E::UnsupportedSwapchainFormat(format)),
    }
}

/// Observable lifecycle phase of the Vulkan swapchain hook state machine (§8.6.2, §8.6.3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwapchainHookPhase {
    #[default]
    Detached,
    Active {
        format: PixelFormat,
        width: u32,
        height: u32,
    },
    Suspended,
}

/// Fail-closed Vulkan swapchain dispatch-hook state machine (`vkCreateSwapchainKHR`,
/// `vkAcquireNextImageKHR`, `vkQueuePresentKHR`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SwapchainHookState {
    phase: SwapchainHookPhase,
    create_count: u64,
    suspend_count: u64,
    detach_count: u64,
    acquire_count: u64,
    present_count: u64,
}

impl SwapchainHookState {
    /// Creates a new detached swapchain hook tracker with zeroed counters.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn phase(&self) -> SwapchainHookPhase {
        self.phase
    }

    #[must_use]
    pub const fn create_count(&self) -> u64 {
        self.create_count
    }

    #[must_use]
    pub const fn suspend_count(&self) -> u64 {
        self.suspend_count
    }

    #[must_use]
    pub const fn detach_count(&self) -> u64 {
        self.detach_count
    }

    #[must_use]
    pub const fn acquire_count(&self) -> u64 {
        self.acquire_count
    }

    #[must_use]
    pub const fn present_count(&self) -> u64 {
        self.present_count
    }

    fn activate(&mut self, fmt: PixelFormat, w: u32, h: u32, fg: bool) -> Res<()> {
        if w == 0 || h == 0 {
            return Err(E::InvalidSwapchainExtent {
                width: w,
                height: h,
            });
        }
        validate_swapchain_format(fmt, fg)?;
        self.phase = P::Active {
            format: fmt,
            width: w,
            height: h,
        };
        self.create_count = self.create_count.saturating_add(1);
        Ok(())
    }

    /// Creates (or recreates from `Suspended`) an active swapchain after validating extent/format.
    pub fn create(&mut self, format: PixelFormat, width: u32, height: u32, fg: bool) -> Res<()> {
        if matches!(self.phase, P::Active { .. }) {
            return Err(E::SwapchainNotSuspended);
        }
        self.activate(format, width, height, fg)
    }

    /// Transitions `Active -> Suspended` (idempotent no-op when already `Suspended` or `Detached`).
    pub const fn suspend(&mut self) {
        if matches!(self.phase, P::Active { .. }) {
            self.phase = P::Suspended;
            self.suspend_count = self.suspend_count.saturating_add(1);
        }
    }

    /// Recreates a suspended swapchain with new extent/format (rejects `Active` and `Detached`).
    pub fn begin_resize(&mut self, fmt: PixelFormat, w: u32, h: u32, fg: bool) -> Res<()> {
        match self.phase {
            P::Active { .. } => return Err(E::SwapchainNotSuspended),
            P::Detached => return Err(E::SwapchainStateViolation("begin_resize_while_detached")),
            P::Suspended => {}
        }
        self.activate(fmt, w, h, fg)
    }

    /// Detaches a suspended swapchain (`Suspended -> Detached`; idempotent in `Detached`).
    pub const fn detach(&mut self) -> Result<(), VkBackendError> {
        match self.phase {
            P::Active { .. } => return Err(E::SwapchainNotSuspended),
            P::Suspended => {
                self.phase = P::Detached;
                self.detach_count = self.detach_count.saturating_add(1);
            }
            P::Detached => {}
        }
        Ok(())
    }

    /// Records one `vkAcquireNextImageKHR` call, requiring `Active` phase.
    pub const fn record_acquire(&mut self) -> Result<(), VkBackendError> {
        if !matches!(self.phase, P::Active { .. }) {
            return Err(E::SwapchainStateViolation("acquire_while_inactive"));
        }
        self.acquire_count = self.acquire_count.saturating_add(1);
        Ok(())
    }

    /// Records one `vkQueuePresentKHR` call, requiring `Active` phase.
    pub const fn record_present(&mut self) -> Result<(), VkBackendError> {
        if !matches!(self.phase, P::Active { .. }) {
            return Err(E::SwapchainStateViolation("present_while_inactive"));
        }
        self.present_count = self.present_count.saturating_add(1);
        Ok(())
    }
}

/// Permitted explicit boundaries for global GPU device drains (`vkDeviceWaitIdle`, §5.3).
///
/// Frame-path waits must use named timeline/fence/present synchronization and never invoke a global
/// device or queue drain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GlobalDrainReason {
    Shutdown,
    Reset,
    DeviceLostRecovery,
    TraceSnapshot,
}

impl GlobalDrainReason {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Shutdown => "shutdown",
            Self::Reset => "reset",
            Self::DeviceLostRecovery => "device_lost_recovery",
            Self::TraceSnapshot => "trace_snapshot",
        }
    }
}

impl std::fmt::Display for GlobalDrainReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pre-submit reservation for one guest presentation backpressure slot (`docs/architecture.md` §8.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentSlotReservation {
    slot_id: u32,
    generation: u64,
    frame_id: FrameId,
    free_slots_after_reserve: u32,
}

impl PresentSlotReservation {
    #[must_use]
    pub const fn slot_id(self) -> u32 {
        self.slot_id
    }

    #[must_use]
    pub const fn generation(self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn frame_id(self) -> FrameId {
        self.frame_id
    }

    /// Number of free present slots remaining immediately after this reservation was acquired.
    #[must_use]
    pub const fn free_slots_after_reserve(self) -> u32 {
        self.free_slots_after_reserve
    }
}

/// Post-submit ownership token binding `(slot_id, generation, frame_id, fence_seq)` until the GPU
/// proves completion of the read or an explicit recovery drain runs (`docs/architecture.md` §8.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentSlotToken {
    slot_id: u32,
    generation: u64,
    frame_id: FrameId,
    fence_seq: GpuFenceSeq,
}

impl PresentSlotToken {
    #[must_use]
    pub const fn slot_id(self) -> u32 {
        self.slot_id
    }

    #[must_use]
    pub const fn generation(self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn frame_id(self) -> FrameId {
        self.frame_id
    }

    #[must_use]
    pub const fn fence_seq(self) -> GpuFenceSeq {
        self.fence_seq
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PresentSlotState {
    Free,
    Reserved {
        frame_id: FrameId,
    },
    Bound {
        frame_id: FrameId,
        fence_seq: GpuFenceSeq,
    },
    Retained {
        frame_id: FrameId,
        fence_seq: GpuFenceSeq,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PresentSlotEntry {
    generation: u64,
    state: PresentSlotState,
}

/// Execution-owned backpressure queue for guest present slots (`docs/architecture.md` §8.4).
///
/// Enforces:
/// - reserve before submit (yielding live `free_slots_after_reserve`),
/// - pre-submit abort releases the slot immediately,
/// - submit binds `(slot, generation, frame_id, fence_seq)`,
/// - release requires matching generation and `completed_fence >= fence_seq`,
/// - post-submit errors retain the slot until fence completion or explicit drain recovery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PresentSlotQueue {
    slots: Vec<PresentSlotEntry>,
    last_submitted_frame: FrameId,
    last_submitted_fence: GpuFenceSeq,
    completed_releases: u64,
    recovered_releases: u64,
}

impl PresentSlotQueue {
    /// Creates a present slot queue with `capacity` slots (`>= 1`).
    pub fn new(capacity: u32) -> Res<Self> {
        let len = usize::try_from(capacity)
            .ok()
            .filter(|&n| n > 0)
            .ok_or(E::PresentSlotViolation("zero_present_slot_capacity"))?;
        Ok(Self {
            slots: vec![
                PresentSlotEntry {
                    generation: 1,
                    state: PresentSlotState::Free,
                };
                len
            ],
            last_submitted_frame: FrameId::ZERO,
            last_submitted_fence: GpuFenceSeq::ZERO,
            completed_releases: 0,
            recovered_releases: 0,
        })
    }

    /// Creates the synchronous `exact`-mode present slot queue (`capacity = 1`).
    #[must_use]
    pub fn exact_sync() -> Self {
        Self {
            slots: vec![PresentSlotEntry {
                generation: 1,
                state: PresentSlotState::Free,
            }],
            last_submitted_frame: FrameId::ZERO,
            last_submitted_fence: GpuFenceSeq::ZERO,
            completed_releases: 0,
            recovered_releases: 0,
        }
    }

    #[must_use]
    pub fn capacity(&self) -> u32 {
        u32::try_from(self.slots.len()).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub fn free_slots(&self) -> u32 {
        let count = self
            .slots
            .iter()
            .filter(|s| matches!(s.state, PresentSlotState::Free))
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub fn retained_slots(&self) -> u32 {
        let count = self
            .slots
            .iter()
            .filter(|s| matches!(s.state, PresentSlotState::Retained { .. }))
            .count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub const fn completed_releases(&self) -> u64 {
        self.completed_releases
    }

    #[must_use]
    pub const fn recovered_releases(&self) -> u64 {
        self.recovered_releases
    }

    fn slot_mut(&mut self, slot_id: u32) -> Res<&mut PresentSlotEntry> {
        let idx = usize::try_from(slot_id)
            .map_err(|_| E::PresentSlotViolation("invalid_present_slot_id"))?;
        self.slots
            .get_mut(idx)
            .ok_or(E::PresentSlotViolation("invalid_present_slot_id"))
    }

    /// Reserves one free present slot before submission, failing closed if the queue is full or
    /// `frame_id` is zero / not strictly greater than the last submitted frame.
    pub fn reserve(&mut self, frame_id: FrameId) -> Res<PresentSlotReservation> {
        if frame_id <= self.last_submitted_frame {
            return Err(E::PresentSlotViolation("non_monotonic_present_frame_id"));
        }
        let Some((idx, entry)) = self
            .slots
            .iter_mut()
            .enumerate()
            .find(|(_, s)| matches!(s.state, PresentSlotState::Free))
        else {
            return Err(E::PresentQueueFull {
                capacity: self.capacity(),
            });
        };
        let slot_id =
            u32::try_from(idx).map_err(|_| E::PresentSlotViolation("invalid_present_slot_id"))?;
        let generation = entry.generation;
        entry.state = PresentSlotState::Reserved { frame_id };
        Ok(PresentSlotReservation {
            slot_id,
            generation,
            frame_id,
            free_slots_after_reserve: self.free_slots(),
        })
    }

    /// Releases a pre-submit reservation immediately, advancing the slot's generation.
    pub fn abort_reservation(&mut self, res: PresentSlotReservation) -> Res<()> {
        let entry = self.slot_mut(res.slot_id)?;
        if entry.generation != res.generation {
            return Err(E::PresentSlotViolation("stale_present_slot_generation"));
        }
        match entry.state {
            PresentSlotState::Reserved { frame_id } if frame_id == res.frame_id => {
                entry.state = PresentSlotState::Free;
                entry.generation = entry.generation.saturating_add(1);
                Ok(())
            }
            _ => Err(E::PresentSlotViolation("present_slot_not_reserved")),
        }
    }

    /// Binds a reserved slot to its submitted `fence_seq` on submit success.
    pub fn bind_submit(
        &mut self,
        res: PresentSlotReservation,
        fence_seq: GpuFenceSeq,
    ) -> Res<PresentSlotToken> {
        if fence_seq <= self.last_submitted_fence {
            return Err(E::PresentSlotViolation("non_monotonic_present_fence"));
        }
        let last_submitted_frame = self.last_submitted_frame;
        let entry = self.slot_mut(res.slot_id)?;
        if entry.generation != res.generation {
            return Err(E::PresentSlotViolation("stale_present_slot_generation"));
        }
        match entry.state {
            PresentSlotState::Reserved { frame_id } if frame_id == res.frame_id => {
                if frame_id <= last_submitted_frame {
                    return Err(E::PresentSlotViolation("non_monotonic_present_frame_id"));
                }
                entry.state = PresentSlotState::Bound {
                    frame_id,
                    fence_seq,
                };
                self.last_submitted_frame = frame_id;
                self.last_submitted_fence = fence_seq;
                Ok(PresentSlotToken {
                    slot_id: res.slot_id,
                    generation: res.generation,
                    frame_id,
                    fence_seq,
                })
            }
            _ => Err(E::PresentSlotViolation("present_slot_not_reserved")),
        }
    }

    /// Marks a submitted slot as retained after a post-submit error/timeout so it remains occupied
    /// until fence completion or explicit recovery.
    pub fn retain_on_error(&mut self, token: PresentSlotToken) -> Res<()> {
        let entry = self.slot_mut(token.slot_id)?;
        if entry.generation != token.generation {
            return Err(E::PresentSlotViolation("stale_present_slot_generation"));
        }
        match entry.state {
            PresentSlotState::Bound {
                frame_id,
                fence_seq,
            } if frame_id == token.frame_id && fence_seq == token.fence_seq => {
                entry.state = PresentSlotState::Retained {
                    frame_id,
                    fence_seq,
                };
                Ok(())
            }
            _ => Err(E::PresentSlotViolation("present_slot_not_bound")),
        }
    }

    /// Releases a bound or retained slot only when `token.generation` matches and
    /// `completed_fence >= token.fence_seq` proves the GPU finished reading that slot.
    pub fn release_on_fence(
        &mut self,
        token: PresentSlotToken,
        completed_fence: GpuFenceSeq,
    ) -> Res<()> {
        let entry = self.slot_mut(token.slot_id)?;
        if matches!(entry.state, PresentSlotState::Free) {
            return Err(E::PresentSlotViolation("present_slot_already_released"));
        }
        if entry.generation != token.generation {
            return Err(E::PresentSlotViolation("stale_present_slot_generation"));
        }
        let expected_fence = match entry.state {
            PresentSlotState::Bound {
                frame_id,
                fence_seq,
            }
            | PresentSlotState::Retained {
                frame_id,
                fence_seq,
            } if frame_id == token.frame_id && fence_seq == token.fence_seq => fence_seq,
            _ => return Err(E::PresentSlotViolation("present_slot_state_mismatch")),
        };
        if completed_fence < expected_fence {
            return Err(E::PresentSlotViolation("present_fence_not_completed"));
        }
        entry.state = PresentSlotState::Free;
        entry.generation = entry.generation.saturating_add(1);
        self.completed_releases = self.completed_releases.saturating_add(1);
        Ok(())
    }

    /// Releases every retained slot whose bound fence is `<= completed_fence`.
    pub fn release_retained_up_to(&mut self, completed_fence: GpuFenceSeq) -> u32 {
        let mut released = 0_u32;
        for entry in &mut self.slots {
            if let PresentSlotState::Retained { fence_seq, .. } = entry.state
                && completed_fence >= fence_seq
            {
                entry.state = PresentSlotState::Free;
                entry.generation = entry.generation.saturating_add(1);
                self.completed_releases = self.completed_releases.saturating_add(1);
                released = released.saturating_add(1);
            }
        }
        released
    }

    /// Explicit recovery after device-lost or shutdown/reset drain: frees every occupied slot and
    /// advances its generation so old tokens remain permanently invalid.
    pub fn recover_all_after_drain(&mut self) -> u32 {
        let mut recovered = 0_u32;
        for entry in &mut self.slots {
            if !matches!(entry.state, PresentSlotState::Free) {
                entry.state = PresentSlotState::Free;
                entry.generation = entry.generation.saturating_add(1);
                self.recovered_releases = self.recovered_releases.saturating_add(1);
                recovered = recovered.saturating_add(1);
            }
        }
        recovered
    }
}

#[cfg(test)]
mod tests {
    use viberden_gpu_core::PixelFormat;

    use super::{
        BASELINE_DEVICE_EXTENSIONS, BASELINE_INSTANCE_EXTENSIONS, HEADLESS_INSTANCE_EXTENSIONS,
        MAX_VK_EXTENSION_NAME_BYTES, SwapchainHookPhase, SwapchainHookState,
        VALIDATION_INSTANCE_EXTENSIONS, VALIDATION_LAYER_NAME, VkExtensionRequests,
        validate_swapchain_format,
    };
    use crate::VkBackendError;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn extension_constants_exclude_vulkan_1_2_and_1_3_core_promotions() {
        assert_send_sync::<VkExtensionRequests>();
        assert_send_sync::<SwapchainHookPhase>();
        assert_send_sync::<SwapchainHookState>();

        assert_eq!(MAX_VK_EXTENSION_NAME_BYTES, 255);
        assert_eq!(VALIDATION_LAYER_NAME, "VK_LAYER_KHRONOS_validation");
        assert_eq!(BASELINE_INSTANCE_EXTENSIONS, &["VK_KHR_surface"]);
        assert_eq!(HEADLESS_INSTANCE_EXTENSIONS, &["VK_EXT_headless_surface"]);
        assert_eq!(
            VALIDATION_INSTANCE_EXTENSIONS,
            &["VK_EXT_debug_utils", "VK_EXT_validation_features"]
        );
        assert_eq!(BASELINE_DEVICE_EXTENSIONS, &["VK_KHR_swapchain"]);

        for promoted in [
            "VK_KHR_dynamic_rendering",
            "VK_KHR_timeline_semaphore",
            "VK_EXT_extended_dynamic_state",
        ] {
            assert!(!BASELINE_DEVICE_EXTENSIONS.contains(&promoted));
        }
    }

    #[test]
    fn extension_requests_build_dedup_and_validate_names() {
        let minimal = VkExtensionRequests::for_session(false, false, &[], &[]).unwrap();
        assert_eq!(minimal.instance_extensions, vec!["VK_KHR_surface"]);
        assert_eq!(minimal.device_extensions, vec!["VK_KHR_swapchain"]);
        assert_eq!(minimal.layers, Vec::<String>::new());

        let headless_only = VkExtensionRequests::for_session(true, false, &[], &[]).unwrap();
        assert_eq!(
            headless_only.instance_extensions,
            vec!["VK_KHR_surface", "VK_EXT_headless_surface"]
        );
        assert_eq!(headless_only.layers, Vec::<String>::new());

        let validation_only = VkExtensionRequests::for_session(false, true, &[], &[]).unwrap();
        assert_eq!(
            validation_only.instance_extensions,
            vec![
                "VK_KHR_surface",
                "VK_EXT_debug_utils",
                "VK_EXT_validation_features",
            ]
        );
        assert_eq!(validation_only.layers, vec![VALIDATION_LAYER_NAME]);

        let max_len_name = "V".repeat(MAX_VK_EXTENSION_NAME_BYTES);
        let full = VkExtensionRequests::for_session(
            true,
            true,
            &[
                "VK_KHR_surface",
                "VK_KHR_win32_surface",
                "VK_KHR_win32_surface",
                &max_len_name,
            ],
            &[
                "VK_KHR_swapchain",
                "VK_EXT_external_memory_host",
                "VK_EXT_graphics_pipeline_library",
                "VK_EXT_external_memory_host",
            ],
        )
        .unwrap();
        assert_eq!(
            full.instance_extensions,
            vec![
                String::from("VK_KHR_surface"),
                String::from("VK_EXT_headless_surface"),
                String::from("VK_EXT_debug_utils"),
                String::from("VK_EXT_validation_features"),
                String::from("VK_KHR_win32_surface"),
                max_len_name,
            ]
        );
        assert_eq!(
            full.device_extensions,
            vec![
                "VK_KHR_swapchain",
                "VK_EXT_external_memory_host",
                "VK_EXT_graphics_pipeline_library",
            ]
        );
        assert_eq!(full.layers, vec![VALIDATION_LAYER_NAME]);

        let too_long = "X".repeat(MAX_VK_EXTENSION_NAME_BYTES + 1);
        for bad in [
            "",
            too_long.as_str(),
            "VK_EXT_bad\0name",
            "VK_EXT bad",
            "VK_EXT-dash",
            "VK_EXT_utf8_\u{00E9}",
        ] {
            assert_eq!(
                VkExtensionRequests::for_session(false, false, &[bad], &[]),
                Err(VkBackendError::InvalidExtensionName(bad.to_owned()))
            );
            assert_eq!(
                VkExtensionRequests::for_session(false, false, &[], &[bad]),
                Err(VkBackendError::InvalidExtensionName(bad.to_owned()))
            );
        }
    }

    #[test]
    fn validate_swapchain_format_handles_sdr_hdr10_rgb565_and_fp16_frame_gen() {
        for ok_fmt in [
            PixelFormat::Rgba8Unorm,
            PixelFormat::Bgra8Unorm,
            PixelFormat::Rgba8Srgb,
            PixelFormat::A2B10G10R10Unorm,
        ] {
            assert_eq!(validate_swapchain_format(ok_fmt, false), Ok(()));
            assert_eq!(validate_swapchain_format(ok_fmt, true), Ok(()));
        }

        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgb565Unorm, false),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );
        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgb565Unorm, true),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );

        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgba16Float, false),
            Ok(())
        );
        assert_eq!(
            validate_swapchain_format(PixelFormat::Rgba16Float, true),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgba16Float
            ))
        );
    }

    #[test]
    fn swapchain_hook_state_rejects_invalid_detached_and_active_operations() {
        let mut sc = SwapchainHookState::new();
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.create_count(), 0);
        assert_eq!(sc.suspend_count(), 0);
        assert_eq!(sc.detach_count(), 0);
        assert_eq!(sc.acquire_count(), 0);
        assert_eq!(sc.present_count(), 0);

        // Detached guards: suspend/detach are idempotent; resize/acquire/present fail closed.
        sc.suspend();
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.suspend_count(), 0);
        assert_eq!(sc.detach(), Ok(()));
        assert_eq!(sc.detach_count(), 0);
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgba8Unorm, 1280, 720, false),
            Err(VkBackendError::SwapchainStateViolation(
                "begin_resize_while_detached"
            ))
        );
        assert_eq!(
            sc.record_acquire(),
            Err(VkBackendError::SwapchainStateViolation(
                "acquire_while_inactive"
            ))
        );
        assert_eq!(
            sc.record_present(),
            Err(VkBackendError::SwapchainStateViolation(
                "present_while_inactive"
            ))
        );

        // Zero extent and forbidden format rejected without mutating phase or counters.
        assert_eq!(
            sc.create(PixelFormat::Rgba8Unorm, 0, 720, false),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 0,
                height: 720
            })
        );
        assert_eq!(
            sc.create(PixelFormat::Rgba8Unorm, 1280, 0, false),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 1280,
                height: 0
            })
        );
        assert_eq!(
            sc.create(PixelFormat::Rgba16Float, 1280, 720, true),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgba16Float
            ))
        );
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.create_count(), 0);

        // Create -> Active; Active rejects create, begin_resize, and detach without suspend().
        assert_eq!(sc.create(PixelFormat::Bgra8Unorm, 1280, 720, false), Ok(()));
        assert_eq!(
            sc.phase(),
            SwapchainHookPhase::Active {
                format: PixelFormat::Bgra8Unorm,
                width: 1280,
                height: 720,
            }
        );
        assert_eq!(sc.create_count(), 1);
        assert_eq!(
            sc.create(PixelFormat::Rgba8Unorm, 1920, 1080, false),
            Err(VkBackendError::SwapchainNotSuspended)
        );
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgba8Unorm, 1920, 1080, false),
            Err(VkBackendError::SwapchainNotSuspended)
        );
        assert_eq!(sc.detach(), Err(VkBackendError::SwapchainNotSuspended));
    }

    #[test]
    fn swapchain_hook_state_enforces_suspend_resize_and_detach_lifecycle() {
        let mut sc = SwapchainHookState::new();
        assert_eq!(sc.create(PixelFormat::Bgra8Unorm, 1280, 720, false), Ok(()));

        // Acquire and present work while Active.
        assert_eq!(sc.record_acquire(), Ok(()));
        assert_eq!(sc.record_present(), Ok(()));
        assert_eq!(sc.acquire_count(), 1);
        assert_eq!(sc.present_count(), 1);

        // Suspend is idempotent after first transition.
        sc.suspend();
        sc.suspend();
        assert_eq!(sc.phase(), SwapchainHookPhase::Suspended);
        assert_eq!(sc.suspend_count(), 1);

        // Suspended rejects acquire/present and invalid resize inputs.
        assert_eq!(
            sc.record_acquire(),
            Err(VkBackendError::SwapchainStateViolation(
                "acquire_while_inactive"
            ))
        );
        assert_eq!(
            sc.record_present(),
            Err(VkBackendError::SwapchainStateViolation(
                "present_while_inactive"
            ))
        );
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgba8Unorm, 0, 1080, false),
            Err(VkBackendError::InvalidSwapchainExtent {
                width: 0,
                height: 1080
            })
        );
        assert_eq!(
            sc.begin_resize(PixelFormat::Rgb565Unorm, 1920, 1080, false),
            Err(VkBackendError::UnsupportedSwapchainFormat(
                PixelFormat::Rgb565Unorm
            ))
        );
        assert_eq!(sc.phase(), SwapchainHookPhase::Suspended);

        // Resize succeeds from Suspended -> Active.
        assert_eq!(
            sc.begin_resize(PixelFormat::A2B10G10R10Unorm, 1920, 1080, true),
            Ok(())
        );
        assert_eq!(
            sc.phase(),
            SwapchainHookPhase::Active {
                format: PixelFormat::A2B10G10R10Unorm,
                width: 1920,
                height: 1080,
            }
        );
        assert_eq!(sc.create_count(), 2);

        // Suspend -> create also recreates cleanly from Suspended.
        sc.suspend();
        assert_eq!(sc.suspend_count(), 2);
        assert_eq!(sc.create(PixelFormat::Rgba16Float, 640, 360, false), Ok(()));
        assert_eq!(sc.create_count(), 3);

        // Suspend -> detach -> Detached (and second detach is idempotent).
        sc.suspend();
        assert_eq!(sc.detach(), Ok(()));
        assert_eq!(sc.phase(), SwapchainHookPhase::Detached);
        assert_eq!(sc.detach_count(), 1);
        assert_eq!(sc.detach(), Ok(()));
        assert_eq!(sc.detach_count(), 1);
    }

    #[test]
    fn present_slot_queue_enforces_capacity_pre_submit_abort_and_fence_proof() {
        use super::{PresentSlotQueue, PresentSlotReservation, PresentSlotToken};
        use viberden_types::{FrameId, GpuFenceSeq};

        assert_send_sync::<PresentSlotQueue>();
        assert_send_sync::<PresentSlotReservation>();
        assert_send_sync::<PresentSlotToken>();
        assert_eq!(
            PresentSlotQueue::new(0),
            Err(VkBackendError::PresentSlotViolation(
                "zero_present_slot_capacity"
            ))
        );

        let mut q = PresentSlotQueue::exact_sync();
        assert_eq!(q.capacity(), 1);
        assert_eq!(q.free_slots(), 1);
        assert_eq!(q.retained_slots(), 0);
        assert_eq!(q.completed_releases(), 0);
        assert_eq!(q.recovered_releases(), 0);

        // Zero FrameId rejected without consuming a slot.
        assert_eq!(
            q.reserve(FrameId::ZERO),
            Err(VkBackendError::PresentSlotViolation(
                "non_monotonic_present_frame_id"
            ))
        );

        // Reserve -> full queue rejected -> pre-submit abort returns slot and bumps generation.
        let r1 = q.reserve(FrameId::new(1)).unwrap();
        assert_eq!(
            (
                r1.slot_id(),
                r1.generation(),
                r1.frame_id(),
                r1.free_slots_after_reserve()
            ),
            (0, 1, FrameId::new(1), 0)
        );
        assert_eq!(q.free_slots(), 0);
        assert_eq!(
            q.reserve(FrameId::new(2)),
            Err(VkBackendError::PresentQueueFull { capacity: 1 })
        );
        assert_eq!(q.abort_reservation(r1), Ok(()));
        assert_eq!(q.free_slots(), 1);
        // Re-aborting or binding a stale aborted reservation fails closed.
        assert_eq!(
            q.abort_reservation(r1),
            Err(VkBackendError::PresentSlotViolation(
                "stale_present_slot_generation"
            ))
        );
        assert_eq!(
            q.bind_submit(r1, GpuFenceSeq::new(1)),
            Err(VkBackendError::PresentSlotViolation(
                "stale_present_slot_generation"
            ))
        );

        // Retrying FrameId(1) after pre-submit abort succeeds with bumped generation (2).
        let r1_retry = q.reserve(FrameId::new(1)).unwrap();
        assert_eq!(r1_retry.generation(), 2);
        assert_eq!(
            q.bind_submit(r1_retry, GpuFenceSeq::ZERO),
            Err(VkBackendError::PresentSlotViolation(
                "non_monotonic_present_fence"
            ))
        );
        let tok1 = q.bind_submit(r1_retry, GpuFenceSeq::new(5)).unwrap();
        assert_eq!(
            (
                tok1.slot_id(),
                tok1.generation(),
                tok1.frame_id(),
                tok1.fence_seq()
            ),
            (0, 2, FrameId::new(1), GpuFenceSeq::new(5))
        );
        // Aborting or re-binding an already-bound reservation fails closed.
        assert_eq!(
            q.abort_reservation(r1_retry),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_not_reserved"
            ))
        );
        assert_eq!(
            q.bind_submit(r1_retry, GpuFenceSeq::new(6)),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_not_reserved"
            ))
        );

        // Earlier fence cannot release the slot.
        assert_eq!(
            q.release_on_fence(tok1, GpuFenceSeq::new(4)),
            Err(VkBackendError::PresentSlotViolation(
                "present_fence_not_completed"
            ))
        );
        assert_eq!(q.free_slots(), 0);
        // Exact fence releases the slot; double release on Free slot fails closed.
        assert_eq!(q.release_on_fence(tok1, GpuFenceSeq::new(5)), Ok(()));
        assert_eq!((q.free_slots(), q.completed_releases()), (1, 1));
        assert_eq!(
            q.release_on_fence(tok1, GpuFenceSeq::new(5)),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_already_released"
            ))
        );
    }

    #[test]
    fn present_slot_queue_rejects_stale_generation_and_non_monotonic_rebinds() {
        use super::PresentSlotQueue;
        use viberden_types::{FrameId, GpuFenceSeq};

        let mut q = PresentSlotQueue::exact_sync();
        let r1 = q.reserve(FrameId::new(1)).unwrap();
        let tok1 = q.bind_submit(r1, GpuFenceSeq::new(5)).unwrap();
        assert_eq!(q.release_on_fence(tok1, GpuFenceSeq::new(5)), Ok(()));

        // Non-monotonic FrameId and non-monotonic submit fence fail closed after frame 1 submitted.
        assert_eq!(
            q.reserve(FrameId::new(1)),
            Err(VkBackendError::PresentSlotViolation(
                "non_monotonic_present_frame_id"
            ))
        );
        let r2 = q.reserve(FrameId::new(2)).unwrap();
        assert_eq!(r2.generation(), 2);
        assert_eq!(
            q.bind_submit(r2, GpuFenceSeq::new(5)),
            Err(VkBackendError::PresentSlotViolation(
                "non_monotonic_present_fence"
            ))
        );
        let tok2 = q.bind_submit(r2, GpuFenceSeq::new(8)).unwrap();
        // Stale token from frame 1 (generation 1) rejected while frame 2 owns slot 0 (generation 2).
        assert_eq!(
            q.release_on_fence(tok1, GpuFenceSeq::new(8)),
            Err(VkBackendError::PresentSlotViolation(
                "stale_present_slot_generation"
            ))
        );
        assert_eq!(
            q.retain_on_error(tok1),
            Err(VkBackendError::PresentSlotViolation(
                "stale_present_slot_generation"
            ))
        );
        // Later fence (>= bound fence) releases cleanly.
        assert_eq!(q.release_on_fence(tok2, GpuFenceSeq::new(10)), Ok(()));
        assert_eq!((q.free_slots(), q.completed_releases()), (1, 2));
    }

    #[test]
    fn present_slot_queue_retains_on_error_and_recovers_after_drain() {
        use super::PresentSlotQueue;
        use viberden_types::{FrameId, GpuFenceSeq};

        let mut q = PresentSlotQueue::new(2).unwrap();
        assert_eq!((q.capacity(), q.free_slots()), (2, 2));
        let r1 = q.reserve(FrameId::new(1)).unwrap();
        assert_eq!(r1.free_slots_after_reserve(), 1);
        let tok1 = q.bind_submit(r1, GpuFenceSeq::new(3)).unwrap();
        let r2 = q.reserve(FrameId::new(2)).unwrap();
        assert_eq!((r2.slot_id(), r2.free_slots_after_reserve()), (1, 0));
        let tok2 = q.bind_submit(r2, GpuFenceSeq::new(7)).unwrap();
        assert_eq!(tok2.slot_id(), 1);
        assert_eq!(
            q.reserve(FrameId::new(3)),
            Err(VkBackendError::PresentQueueFull { capacity: 2 })
        );

        // Post-submit error retains slot 0; duplicate retain fails; earlier fence keeps it retained.
        assert_eq!(q.retain_on_error(tok1), Ok(()));
        assert_eq!((q.free_slots(), q.retained_slots()), (0, 1));
        assert_eq!(
            q.retain_on_error(tok1),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_not_bound"
            ))
        );
        assert_eq!(q.release_retained_up_to(GpuFenceSeq::new(2)), 0);
        assert_eq!(q.retained_slots(), 1);
        assert_eq!(q.release_retained_up_to(GpuFenceSeq::new(3)), 1);
        assert_eq!(
            (q.free_slots(), q.retained_slots(), q.completed_releases()),
            (1, 0, 1)
        );

        // Direct release_on_fence also works on a Retained slot once fence completes.
        assert_eq!(q.retain_on_error(tok2), Ok(()));
        assert_eq!(q.release_on_fence(tok2, GpuFenceSeq::new(7)), Ok(()));
        assert_eq!(
            (q.free_slots(), q.retained_slots(), q.completed_releases()),
            (2, 0, 2)
        );

        // Explicit recovery frees Bound/Retained/Reserved slots and bumps generations.
        let r3 = q.reserve(FrameId::new(3)).unwrap();
        let tok3 = q.bind_submit(r3, GpuFenceSeq::new(9)).unwrap();
        assert_eq!(q.retain_on_error(tok3), Ok(()));
        let r4 = q.reserve(FrameId::new(4)).unwrap();
        assert_eq!(q.free_slots(), 0);
        assert_eq!(q.recover_all_after_drain(), 2);
        assert_eq!((q.free_slots(), q.recovered_releases()), (2, 2));
        assert_eq!(q.recover_all_after_drain(), 0);
        assert_eq!(
            q.abort_reservation(r4),
            Err(VkBackendError::PresentSlotViolation(
                "stale_present_slot_generation"
            ))
        );
    }

    #[test]
    fn present_slot_queue_rejects_foreign_and_out_of_bounds_tokens() {
        use super::PresentSlotQueue;
        use viberden_types::{FrameId, GpuFenceSeq};

        let mut q_small = PresentSlotQueue::exact_sync();
        let rs = q_small.reserve(FrameId::new(1)).unwrap();
        let _ts = q_small.bind_submit(rs, GpuFenceSeq::new(1)).unwrap();
        let mut q_other = PresentSlotQueue::new(2).unwrap();
        let ro0 = q_other.reserve(FrameId::new(1)).unwrap();
        let to_bad_fence = q_other.bind_submit(ro0, GpuFenceSeq::new(99)).unwrap();
        let ro1 = q_other.reserve(FrameId::new(2)).unwrap();
        let to_oob_slot = q_other.bind_submit(ro1, GpuFenceSeq::new(100)).unwrap();
        assert_eq!(
            q_small.release_on_fence(to_oob_slot, GpuFenceSeq::new(100)),
            Err(VkBackendError::PresentSlotViolation(
                "invalid_present_slot_id"
            ))
        );
        assert_eq!(
            q_small.release_on_fence(to_bad_fence, GpuFenceSeq::new(100)),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_state_mismatch"
            ))
        );
        assert_eq!(
            q_small.retain_on_error(to_bad_fence),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_not_bound"
            ))
        );
        let mut q_frame_mismatch = PresentSlotQueue::exact_sync();
        let rf = q_frame_mismatch.reserve(FrameId::new(9)).unwrap();
        let tf = q_frame_mismatch
            .bind_submit(rf, GpuFenceSeq::new(1))
            .unwrap();
        assert_eq!(
            q_small.release_on_fence(tf, GpuFenceSeq::new(1)),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_state_mismatch"
            ))
        );
        assert_eq!(
            q_small.retain_on_error(tf),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_not_bound"
            ))
        );
        let mut q_res_mismatch = PresentSlotQueue::exact_sync();
        let r_a = q_res_mismatch.reserve(FrameId::new(1)).unwrap();
        let mut q_res_other = PresentSlotQueue::exact_sync();
        let r_b = q_res_other.reserve(FrameId::new(2)).unwrap();
        assert_eq!(
            q_res_mismatch.abort_reservation(r_b),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_not_reserved"
            ))
        );
        assert_eq!(
            q_res_mismatch.bind_submit(r_b, GpuFenceSeq::new(1)),
            Err(VkBackendError::PresentSlotViolation(
                "present_slot_not_reserved"
            ))
        );
        assert_eq!(q_res_mismatch.abort_reservation(r_a), Ok(()));
    }

    #[test]
    fn global_drain_reason_tokens_cover_every_permitted_boundary() {
        use super::GlobalDrainReason as R;

        assert_send_sync::<R>();
        for (reason, token) in [
            (R::Shutdown, "shutdown"),
            (R::Reset, "reset"),
            (R::DeviceLostRecovery, "device_lost_recovery"),
            (R::TraceSnapshot, "trace_snapshot"),
        ] {
            assert_eq!(reason.as_str(), token);
            assert_eq!(reason.to_string(), token);
        }
    }

    #[test]
    fn multi_slot_bind_submit_enforces_monotonic_frame_id() {
        use viberden_types::{FrameId, GpuFenceSeq};

        use super::PresentSlotQueue;

        let mut q = PresentSlotQueue::new(2).unwrap();
        let r2 = q.reserve(FrameId::new(2)).unwrap();
        let r1 = q.reserve(FrameId::new(1)).unwrap();
        let t2 = q.bind_submit(r2, GpuFenceSeq::new(1)).unwrap();
        assert_eq!(q.last_submitted_frame, FrameId::new(2));

        // Submitting an older reserved FrameId must fail closed without regressing monotonicity.
        assert_eq!(
            q.bind_submit(r1, GpuFenceSeq::new(2)),
            Err(VkBackendError::PresentSlotViolation(
                "non_monotonic_present_frame_id"
            ))
        );
        assert_eq!(q.last_submitted_frame, FrameId::new(2));
        assert_eq!(q.abort_reservation(r1), Ok(()));
        assert_eq!(
            q.reserve(FrameId::new(2)),
            Err(VkBackendError::PresentSlotViolation(
                "non_monotonic_present_frame_id"
            ))
        );
        assert_eq!(q.release_on_fence(t2, GpuFenceSeq::new(1)), Ok(()));
        assert_eq!(q.free_slots(), 2);
    }
}
