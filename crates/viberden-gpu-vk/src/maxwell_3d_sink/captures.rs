//! Buffers in which draws capture vertices (transform feedback).
//!
//! Games compute the skin of their characters like this and draw from those buffers right after, so
//! the vertices stay in the buffers that the GPU keeps.

use viberden_gpu_core::maxwell::GpuMemoryBus;
use viberden_types::GpuVAddr;

use super::VkMaxwell3dSink;
use super::ssbo_cache::BindingReach;
use super::written_ssbos::{WrittenRange, add_written_range};
use crate::maxwell_3d::XfbBufferTarget;

/// Buffers may be looked up this many times until none of them replaces another.
const PASSES: usize = 4;

/// Where vertices land in a buffer that the GPU keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct KeptCapture {
    entry_base: u64,
    content_id: u64,
    offset: u64,
}

/// A buffer in which a draw captures vertices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct CaptureTarget {
    pub(super) slot: u8,
    pub(super) address: GpuVAddr,
    /// The most that the draw can write.
    pub(super) size: u32,
    /// `None` for vertices that the draw brings back to memory.
    kept: Option<KeptCapture>,
}

impl CaptureTarget {
    pub(super) fn new(slot: u8, address: GpuVAddr, size: u32) -> Self {
        Self {
            slot,
            address,
            size,
            kept: None,
        }
    }

    pub(super) fn is_kept(&self) -> bool {
        self.kept.is_some()
    }

    /// What the worker binds.
    pub(super) fn bound(&self) -> XfbBufferTarget {
        XfbBufferTarget {
            slot: self.slot,
            size_bytes: self.size,
            kept: self.kept.map(|kept| (kept.content_id, kept.offset)),
        }
    }

    /// Adds what the draw may write in a buffer that the GPU keeps.
    pub(super) fn add_written(&self, ranges: &mut Vec<WrittenRange>) {
        if let Some(kept) = self.kept {
            let size = u64::from(self.size);
            add_written_range(ranges, kept.entry_base, kept.content_id, kept.offset, size);
        }
    }
}

impl VkMaxwell3dSink {
    /// Finds `targets` in the buffers that the GPU keeps, all of them or none.
    pub(super) fn keep_captures(
        &mut self,
        targets: &mut [CaptureTarget],
        bus: &mut dyn GpuMemoryBus,
    ) {
        for _ in 0..PASSES {
            for target in targets.iter_mut() {
                target.kept = self.find_kept_capture(target, bus);
            }
            if targets.iter().any(|target| target.kept.is_none()) {
                break;
            }
            if !self.lost_a_capture(targets) {
                return;
            }
        }
        self.bring_back(targets);
    }

    /// Lets the draw bring its vertices back when one of its buffers was replaced since.
    pub(super) fn check_captures(&self, targets: &mut [CaptureTarget]) {
        if self.lost_a_capture(targets) {
            self.bring_back(targets);
        }
    }

    fn lost_a_capture(&self, targets: &[CaptureTarget]) -> bool {
        let named = targets.iter().filter_map(|target| target.kept);
        (self.ssbo_content_cache).any_retired(named.map(|kept| kept.content_id))
    }

    fn bring_back(&self, targets: &mut [CaptureTarget]) {
        for target in targets {
            target.kept = None;
        }
    }

    fn find_kept_capture(
        &mut self,
        target: &CaptureTarget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Option<KeptCapture> {
        let caps = &self.translate_config.device_caps;
        let align = u64::from(caps.effective_ssbo_offset_align()).max(1);
        let into = target.address.get().checked_rem(align)?;
        let start = target.address.get().saturating_sub(into);
        let len = into.checked_add(u64::from(target.size))?;
        let (bytes, _) = self
            .ssbo_content_cache
            .get_or_probe_for_access(
                start,
                BindingReach::exactly(len),
                align,
                true,
                Some(&self.dirty_surfaces),
                Some(&self.perf),
                bus,
            )
            .ok()?;
        let window = u64::try_from(bytes.offset).ok()?;
        let offset = window.checked_add(into)?;
        let holds_it = bytes.content_id != 0 && bytes.len() as u64 >= len;
        // Vulkan starts a capture at a word.
        (holds_it && offset.is_multiple_of(4)).then_some(KeptCapture {
            entry_base: start.saturating_sub(window),
            content_id: bytes.content_id,
            offset,
        })
    }
}
