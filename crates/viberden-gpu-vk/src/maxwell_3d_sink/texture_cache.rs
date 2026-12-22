//! Decoded texture cache and its page epochs.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_hw_spec::maxwell::TicDescriptor;
use viberden_policy::GpuResidencyMode;
use viberden_shader::TexTarget;
use viberden_types::{
    ByteLen, ContentEpoch, GpuVAddr, PageIndex, REGION_WRITE_EPOCH_PAGE_SHIFT,
    REGION_WRITE_EPOCH_SHIFT,
};

use super::bindless_heap::{BatchTexPrepare, PendingBatchTexDecode};
use super::dirty_ssbo::DirtySsboIndex;
use super::ranges::effective_mapping_epochs;
use super::tic::{
    MAX_CACHEABLE_TEXTURE_BYTES, TicDecodedData, compute_tic_cache_footprint, read_from_snapshot,
    read_tic_texture_data_with_gob_swap, read_tic_texture_data_with_reader,
};
use super::worker::empty_page_stamps;
use crate::cache_budget::{CacheBudget, collect_lru};
use crate::maxwell_3d::MAX_COLOR_ATTACHMENTS;
use crate::resident_surfaces::{FxHashMap, FxHashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct TextureDecodeCacheKey {
    guest_va: u64,
    raw_header: [u32; 8],
}

pub(super) const TEXTURE_VOLATILE_PROMOTION_THRESHOLD: u32 = 4;
pub(super) const TEXTURE_VOLATILE_COOLDOWN_HITS: u32 = 64;

#[inline]
pub(super) fn read_armed_region_epoch(bus: &dyn GpuMemoryBus, reg: usize) -> Option<u64> {
    bus.physical_region_armed_invalidation_epoch(reg)
        .or_else(|| bus.physical_region_write_epoch(reg))
}

/// Per-2 MiB physical region epochs backed by `GpuMemoryBus::physical_region_armed_invalidation_epoch`
/// (falling back to `physical_region_write_epoch` when armed tracking is unavailable).
///
/// Sound for any range whose `page_stamps` were strictly RO-`Armed` at capture time: writes to
/// unarmed (`Quiet`/`Volatile`/hot) pages in the same 2 MiB region and armed disarms in other
/// regions never invalidate this snapshot.
#[derive(Clone, Default)]
pub(super) struct ArmedRegionEpochs(RegionEpochs);

impl ArmedRegionEpochs {
    pub(super) const NONE: Self = Self(RegionEpochs::None);

    pub(super) fn capture(bus: &dyn GpuMemoryBus, stamps: &[(PageIndex, ContentEpoch)]) -> Self {
        Self::capture_from_slices(bus, &[stamps])
    }

    pub(super) fn capture_from_slices(
        bus: &dyn GpuMemoryBus,
        stamp_slices: &[&[(PageIndex, ContentEpoch)]],
    ) -> Self {
        let mut regs = [0usize; RegionEpochs::MAX_TRACKED_REGIONS];
        let mut len = 0usize;
        for &stamps in stamp_slices {
            for &(page, _) in stamps {
                let Ok(reg) = usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT) else {
                    return Self::NONE;
                };
                let tracked = regs.get(..len).unwrap_or(&regs);
                if tracked.last() == Some(&reg) || tracked.contains(&reg) {
                    continue;
                }
                let Some(slot) = regs.get_mut(len) else {
                    return Self::NONE;
                };
                *slot = reg;
                len = len.saturating_add(1);
            }
        }
        match len {
            0 => Self::NONE,
            1 => read_armed_region_epoch(bus, regs[0])
                .map_or(Self::NONE, |ep| Self(RegionEpochs::One(regs[0], ep))),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = read_armed_region_epoch(bus, reg) else {
                        return Self::NONE;
                    };
                    pairs.push((reg, ep));
                }
                Self(RegionEpochs::Many(pairs.into_boxed_slice()))
            }
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[inline]
    pub(super) fn is_valid(&self, bus: &dyn GpuMemoryBus) -> bool {
        match &self.0 {
            RegionEpochs::None => false,
            RegionEpochs::One(reg, ep) => read_armed_region_epoch(bus, *reg) == Some(*ep),
            RegionEpochs::Many(pairs) => pairs
                .iter()
                .all(|&(reg, ep)| read_armed_region_epoch(bus, reg) == Some(ep)),
        }
    }

    pub(super) fn refresh_in_place(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        match &mut self.0 {
            RegionEpochs::None => false,
            RegionEpochs::One(reg, ep) => {
                if let Some(cur) = read_armed_region_epoch(bus, *reg) {
                    *ep = cur;
                    true
                } else {
                    false
                }
            }
            RegionEpochs::Many(pairs) => {
                for (reg, ep) in pairs.iter_mut() {
                    let Some(cur) = read_armed_region_epoch(bus, *reg) else {
                        return false;
                    };
                    *ep = cur;
                }
                true
            }
        }
    }

    pub(super) fn collect_dirty_regions(
        &self,
        bus: &dyn GpuMemoryBus,
        out: &mut [usize; RegionEpochs::MAX_TRACKED_REGIONS],
    ) -> Option<usize> {
        match &self.0 {
            RegionEpochs::None => None,
            RegionEpochs::One(reg, ep) => {
                let cur = read_armed_region_epoch(bus, *reg)?;
                if cur == *ep {
                    Some(0)
                } else {
                    out[0] = *reg;
                    Some(1)
                }
            }
            RegionEpochs::Many(pairs) => {
                let mut n = 0usize;
                for &(reg, ep) in pairs {
                    let cur = read_armed_region_epoch(bus, reg)?;
                    if cur != ep {
                        *out.get_mut(n)? = reg;
                        n = n.saturating_add(1);
                    }
                }
                Some(n)
            }
        }
    }
}

#[derive(Clone, Default)]
pub(super) enum RegionEpochs {
    #[default]
    None,
    One(usize, u64),
    Many(Box<[(usize, u64)]>),
}

impl RegionEpochs {
    pub(super) const MAX_TRACKED_REGIONS: usize = 128;

    pub(super) fn capture(bus: &dyn GpuMemoryBus, stamps: &[(PageIndex, ContentEpoch)]) -> Self {
        let mut regs = [0usize; Self::MAX_TRACKED_REGIONS];
        let mut len = 0usize;
        for &(page, _) in stamps {
            let Ok(reg) = usize::try_from(page.get() >> REGION_WRITE_EPOCH_PAGE_SHIFT) else {
                return Self::None;
            };
            let tracked = regs.get(..len).unwrap_or(&regs);
            // Neighbouring pages usually share a region, so the last one is checked first.
            if tracked.last() == Some(&reg) || tracked.contains(&reg) {
                continue;
            }
            let Some(slot) = regs.get_mut(len) else {
                return Self::None;
            };
            *slot = reg;
            len = len.saturating_add(1);
        }
        match len {
            0 => Self::None,
            1 => bus
                .physical_region_write_epoch(regs[0])
                .map_or(Self::None, |ep| Self::One(regs[0], ep)),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = bus.physical_region_write_epoch(reg) else {
                        return Self::None;
                    };
                    pairs.push((reg, ep));
                }
                Self::Many(pairs.into_boxed_slice())
            }
        }
    }

    pub(super) fn from_pairs(pairs: &[(usize, u64)]) -> Self {
        match pairs {
            [] => Self::None,
            &[(r, ep)] => Self::One(r, ep),
            _ if pairs.len() <= Self::MAX_TRACKED_REGIONS => Self::Many(Box::from(pairs)),
            _ => Self::None,
        }
    }

    pub(super) fn capture_from_phys_spans(
        bus: &dyn GpuMemoryBus,
        spans: impl IntoIterator<Item = (u64, u64)>,
    ) -> Self {
        let mut regs = [0usize; Self::MAX_TRACKED_REGIONS];
        let mut len = 0usize;
        for (paddr, span_len) in spans {
            if span_len == 0 {
                continue;
            }
            let end_incl = paddr.saturating_add(span_len).saturating_sub(1);
            let start_reg = paddr >> REGION_WRITE_EPOCH_SHIFT;
            let end_reg = end_incl >> REGION_WRITE_EPOCH_SHIFT;
            for reg_u64 in start_reg..=end_reg {
                let Ok(reg) = usize::try_from(reg_u64) else {
                    return Self::None;
                };
                let tracked = regs.get(..len).unwrap_or(&regs);
                if tracked.last() == Some(&reg) || tracked.contains(&reg) {
                    continue;
                }
                let Some(slot) = regs.get_mut(len) else {
                    return Self::None;
                };
                *slot = reg;
                len = len.saturating_add(1);
            }
        }
        match len {
            0 => Self::None,
            1 => bus
                .physical_region_write_epoch(regs[0])
                .map_or(Self::None, |ep| Self::One(regs[0], ep)),
            _ => {
                let mut pairs = Vec::with_capacity(len);
                for &reg in regs.iter().take(len) {
                    let Some(ep) = bus.physical_region_write_epoch(reg) else {
                        return Self::None;
                    };
                    pairs.push((reg, ep));
                }
                Self::Many(pairs.into_boxed_slice())
            }
        }
    }

    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline]
    pub(super) fn is_valid(&self, bus: &dyn GpuMemoryBus) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, ep) => bus.physical_region_write_epoch(*reg) == Some(*ep),
            Self::Many(pairs) => pairs
                .iter()
                .all(|&(reg, ep)| bus.physical_region_write_epoch(reg) == Some(ep)),
        }
    }

    pub(super) fn refresh_in_place(&mut self, bus: &dyn GpuMemoryBus) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, ep) => {
                if let Some(cur) = bus.physical_region_write_epoch(*reg) {
                    *ep = cur;
                    true
                } else {
                    false
                }
            }
            Self::Many(pairs) => {
                for (reg, ep) in pairs.iter_mut() {
                    let Some(cur) = bus.physical_region_write_epoch(*reg) else {
                        return false;
                    };
                    *ep = cur;
                }
                true
            }
        }
    }

    pub(super) fn append_unique_regions(&self, out: &mut Vec<(usize, u64)>) -> bool {
        match self {
            Self::None => false,
            Self::One(reg, ep) => {
                if !out.iter().any(|&(r, _)| r == *reg) {
                    if out.len() >= Self::MAX_TRACKED_REGIONS {
                        return false;
                    }
                    out.push((*reg, *ep));
                }
                true
            }
            Self::Many(pairs) => {
                for &(reg, ep) in pairs {
                    if !out.iter().any(|&(r, _)| r == reg) {
                        if out.len() >= Self::MAX_TRACKED_REGIONS {
                            return false;
                        }
                        out.push((reg, ep));
                    }
                }
                true
            }
        }
    }
}

pub(super) struct TextureDecodeCacheEntry {
    last_used: u64,
    footprint: u64,
    decoded_bytes: usize,
    content_hash: (u64, u64),
    decoded: TicDecodedData,
    uploaded_target: Option<TexTarget>,
    ever_uploaded: bool,
    write_epoch: Option<u64>,
    gmmu_mapping_gen: Option<u64>,
    host_mapping_epoch: Option<u64>,
    region_epochs: RegionEpochs,
    page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    cpu_invalidation_count: u32,
    unchanged_hits: u32,
    volatile: bool,
}

const DRAW_SCRATCH_BUFFER_CAP_BYTES: usize = 16_777_216;

#[derive(Default)]
pub(super) struct DrawScratchBuffers {
    rt_linear: Vec<Vec<u8>>,
    rt_swizzled: Vec<Vec<u8>>,
    zeta_linear: Vec<u8>,
    zeta_swizzled: Vec<u8>,
    depth_readback: Vec<u8>,
    stencil_readback: Vec<u8>,
    tex_raw_scratch: Vec<u8>,
}

fn resize_scratch_no_clear(buf: &mut Vec<u8>, len: usize) {
    if buf.len() >= len {
        buf.truncate(len);
    } else {
        buf.resize(len, 0);
    }
}

impl DrawScratchBuffers {
    pub(super) fn take_rt_linear_uninit(&mut self) -> Vec<u8> {
        let mut buf = self.rt_linear.pop().unwrap_or_default();
        buf.clear();
        buf
    }

    pub(super) fn take_rt_linear(&mut self, len: usize) -> Vec<u8> {
        let mut buf = self.rt_linear.pop().unwrap_or_default();
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_rt_linear(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES
            && self.rt_linear.len() < MAX_COLOR_ATTACHMENTS
        {
            self.rt_linear.push(buf);
        }
    }

    pub(super) fn take_rt_swizzled(&mut self, len: usize) -> Vec<u8> {
        let mut buf = self.rt_swizzled.pop().unwrap_or_default();
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_rt_swizzled(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES
            && self.rt_swizzled.len() < MAX_COLOR_ATTACHMENTS
        {
            self.rt_swizzled.push(buf);
        }
    }

    pub(super) fn take_zeta_linear(&mut self, len: usize) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.zeta_linear);
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_zeta_linear(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            self.zeta_linear = buf;
        }
    }

    pub(super) fn take_zeta_swizzled(&mut self, len: usize) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.zeta_swizzled);
        resize_scratch_no_clear(&mut buf, len);
        buf
    }

    pub(super) fn return_zeta_swizzled(&mut self, buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            self.zeta_swizzled = buf;
        }
    }

    pub(super) fn take_depth_readback(&mut self) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.depth_readback);
        buf.clear();
        buf
    }

    pub(super) fn return_depth_readback(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            buf.clear();
            self.depth_readback = buf;
        }
    }

    pub(super) fn take_stencil_readback(&mut self) -> Vec<u8> {
        let mut buf = std::mem::take(&mut self.stencil_readback);
        buf.clear();
        buf
    }

    pub(super) fn return_stencil_readback(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() <= DRAW_SCRATCH_BUFFER_CAP_BYTES {
            buf.clear();
            self.stencil_readback = buf;
        }
    }

    pub(super) fn prepare_tex_raw(&mut self, len: usize) -> &mut [u8] {
        if self.tex_raw_scratch.capacity() > DRAW_SCRATCH_BUFFER_CAP_BYTES
            && len <= DRAW_SCRATCH_BUFFER_CAP_BYTES
        {
            self.tex_raw_scratch = Vec::new();
        }
        resize_scratch_no_clear(&mut self.tex_raw_scratch, len);
        &mut self.tex_raw_scratch
    }
}

pub(super) struct TextureDecodeCache {
    residency_mode: GpuResidencyMode,
    turing_gob_swap: bool,
    pub(super) gpu_astc_decode: bool,
    pub(super) dirty_ssbos: Arc<DirtySsboIndex>,
    pub(super) entries: FxHashMap<TextureDecodeCacheKey, TextureDecodeCacheEntry>,
    content_id_to_key: FxHashMap<u64, TextureDecodeCacheKey>,
    pinned_content_ids: FxHashSet<u64>,
    pending_evictions: Vec<u64>,
    /// Pinned content ids whose entry is gone: the draw being built may still name them, so the
    /// worker is told to drop them only with the message after that draw.
    evict_after_next_draw: Vec<u64>,
    content_stamps: FxHashMap<u64, Arc<[(PageIndex, ContentEpoch)]>>,
    pub(super) eviction_gen: u64,
    pub(super) total_bytes: usize,
    pub(super) budget: CacheBudget,
    seq: u64,
    next_content_id: u64,
    pub(super) hits: u64,
    pub(super) misses: u64,
    pub(super) epoch_fast_hits: u64,
    pub(super) epoch_fallback_hits: u64,
    pub(super) volatile_promotions: u64,
    pub(super) verify_mismatches: u64,
}

impl Default for TextureDecodeCache {
    fn default() -> Self {
        Self::with_residency_mode(GpuResidencyMode::Exact)
    }
}

pub(super) const fn is_cacheable_texture_footprint(len: usize) -> bool {
    len > 0 && len <= MAX_CACHEABLE_TEXTURE_BYTES
}

impl TextureDecodeCache {
    pub(super) fn with_residency_mode(residency_mode: GpuResidencyMode) -> Self {
        Self::with_residency_and_gob_swap(residency_mode, false)
    }

    pub(super) fn with_residency_and_gob_swap(
        residency_mode: GpuResidencyMode,
        turing_gob_swap: bool,
    ) -> Self {
        Self {
            residency_mode,
            turing_gob_swap,
            gpu_astc_decode: false,
            dirty_ssbos: Arc::new(DirtySsboIndex::default()),
            entries: FxHashMap::default(),
            content_id_to_key: FxHashMap::default(),
            pinned_content_ids: FxHashSet::default(),
            pending_evictions: Vec::new(),
            evict_after_next_draw: Vec::new(),
            content_stamps: FxHashMap::default(),
            eviction_gen: 0,
            total_bytes: 0,
            budget: CacheBudget::from_device_local(0),
            seq: 0,
            next_content_id: 0,
            hits: 0,
            misses: 0,
            epoch_fast_hits: 0,
            epoch_fallback_hits: 0,
            volatile_promotions: 0,
            verify_mismatches: 0,
        }
    }

    /// Sizes the cache for the device the worker opened (`0` keeps the unknown-device budget).
    pub(super) fn set_device_local_bytes(&mut self, device_local_bytes: u64) {
        self.budget = CacheBudget::textures_from_device_local(device_local_bytes);
    }

    /// Recompress decoded ASTC textures to BC3 in `Resident` mode (`4x` VRAM reduction, matching
    /// Vibeden `AstcRecompression::Bc3`, required so large bindless heaps with 6k+ ASTC textures
    /// stay comfortably inside 8–16 GiB VRAM budgets).
    #[inline]
    pub(super) const fn should_recompress_astc_bc3(&self) -> bool {
        matches!(self.residency_mode, GpuResidencyMode::Resident)
    }

    #[inline]
    pub(super) const fn should_gpu_decode_astc(&self) -> bool {
        self.should_recompress_astc_bc3() && self.gpu_astc_decode
    }

    pub(super) fn take_pending_evictions(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.pending_evictions)
    }

    /// Evictions that travel with a draw or dispatch. Once it is queued, every heap slot has been
    /// rebound, so the replaced pinned textures may leave with the next message.
    pub(super) fn take_evictions_for_draw(&mut self) -> Vec<u64> {
        std::mem::replace(
            &mut self.pending_evictions,
            std::mem::take(&mut self.evict_after_next_draw),
        )
    }

    pub(super) fn clear_pinned_content_ids(&mut self) {
        self.pinned_content_ids.clear();
        self.pending_evictions
            .append(&mut self.evict_after_next_draw);
    }

    /// Tells the worker to drop the image of an entry this cache no longer tracks. The worker never
    /// evicts these images by itself, so a missed notice keeps the image in VRAM for good.
    fn release_uploaded(&mut self, gone: &TextureDecodeCacheEntry) {
        let content_id = gone.decoded.content_id;
        if !gone.ever_uploaded || content_id == 0 {
            return;
        }
        if self.pinned_content_ids.contains(&content_id) {
            self.evict_after_next_draw.push(content_id);
        } else {
            self.pending_evictions.push(content_id);
        }
    }

    pub(super) fn pin_content_id(&mut self, content_id: u64) {
        if content_id != 0 {
            self.pinned_content_ids.insert(content_id);
        }
    }

    pub(super) fn is_uploaded(&self, content_id: u64, uploaded_target: TexTarget) -> bool {
        if content_id == 0 {
            return false;
        }
        let Some(&key) = self.content_id_to_key.get(&content_id) else {
            return false;
        };
        self.entries.get(&key).is_some_and(|e| {
            e.decoded.content_id == content_id && e.uploaded_target == Some(uploaded_target)
        })
    }

    /// Releases host-RAM decoded pixel bytes once the texture has been queued in-order to the
    /// Vulkan worker for upload into `resident_textures`. Only active in `Resident` mode when
    /// uploaded under its native decoded target, so `Verify`/`Exact`/retargets remain unaffected.
    pub(super) fn mark_uploaded(&mut self, content_id: u64, uploaded_target: TexTarget) {
        if self.residency_mode != GpuResidencyMode::Resident || content_id == 0 {
            return;
        }
        let Some(&key) = self.content_id_to_key.get(&content_id) else {
            return;
        };
        if let Some(entry) = self.entries.get_mut(&key)
            && entry.decoded.content_id == content_id
            && !entry.decoded.is_texel_buffer
        {
            entry.ever_uploaded = true;
            if entry.decoded.target == uploaded_target {
                entry.uploaded_target = Some(uploaded_target);
                if !entry.decoded.pixels.is_empty() {
                    entry.decoded.pixels = Arc::from([]);
                }
            }
        }
    }

    /// Drops entries whose host pixels were elided when a fresh Vulkan worker starts.
    pub(super) fn on_worker_reset(&mut self) {
        self.forget_uploaded_entries();
        self.pending_evictions.clear();
    }

    /// Forgets every texture handed to a worker that reported an error, since any of them may have
    /// failed to upload. The worker lives on and still holds the others: it is told to drop them,
    /// or each error would leave one more copy of the whole texture table in VRAM.
    pub(super) fn on_worker_error(&mut self) {
        self.forget_uploaded_entries();
    }

    fn forget_uploaded_entries(&mut self) {
        self.clear_pinned_content_ids();
        let mut stale_keys = Vec::new();
        for (k, e) in &self.entries {
            if e.uploaded_target.is_some() {
                stale_keys.push(*k);
            }
        }
        for k in stale_keys {
            if let Some(removed) = self.entries.remove(&k) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.decoded_bytes);
                self.content_id_to_key.remove(&removed.decoded.content_id);
                self.content_stamps.remove(&removed.decoded.content_id);
                self.eviction_gen = self.eviction_gen.wrapping_add(1);
                self.release_uploaded(&removed);
            }
        }
        self.eviction_gen = self.eviction_gen.wrapping_add(1);
    }

    pub(super) fn page_stamps_for_content_id(
        &self,
        content_id: u64,
    ) -> Arc<[(PageIndex, ContentEpoch)]> {
        self.content_stamps
            .get(&content_id)
            .cloned()
            .unwrap_or_else(empty_page_stamps)
    }

    #[inline]
    pub(super) fn has_content_stamps(&self, content_id: u64) -> bool {
        self.content_stamps
            .get(&content_id)
            .is_some_and(|s| !s.is_empty())
    }

    #[inline]
    pub(super) fn validate_content_id_pages(
        &self,
        content_id: u64,
        bus: &dyn GpuMemoryBus,
    ) -> bool {
        self.content_stamps
            .get(&content_id)
            .is_some_and(|stamps| !stamps.is_empty() && bus.validate_gpu_page_epochs(stamps))
    }

    pub(super) fn region_epochs_for_content_id(&self, content_id: u64) -> RegionEpochs {
        let Some(&key) = self.content_id_to_key.get(&content_id) else {
            return RegionEpochs::None;
        };
        self.entries
            .get(&key)
            .filter(|e| e.decoded.content_id == content_id && !e.volatile)
            .map_or(RegionEpochs::None, |e| e.region_epochs.clone())
    }

    pub(super) fn read_and_hash_guest_bytes(
        address: GpuVAddr,
        footprint: u64,
        is_sparse: bool,
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
    ) -> Option<(u64, u64)> {
        let len = usize::try_from(footprint).ok()?;
        if !is_cacheable_texture_footprint(len) {
            return None;
        }
        let raw = scratch.prepare_tex_raw(len);
        if is_sparse {
            bus.read_gpu_zero_unmapped(address, raw).ok()?;
        } else {
            bus.read_gpu(address, raw).ok()?;
        }
        Some(crate::maxwell_3d::fnv1a_128_fast(raw))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal cache insertion helper preserves RO epoch stamps and volatile state"
    )]
    pub(super) fn insert_entry(
        &mut self,
        key: TextureDecodeCacheKey,
        seq: u64,
        footprint: u64,
        content_hash: (u64, u64),
        decoded: &mut TicDecodedData,
        write_epoch: Option<u64>,
        gmmu_mapping_gen: Option<u64>,
        host_mapping_epoch: Option<u64>,
        region_epochs: RegionEpochs,
        page_stamps: Vec<(PageIndex, ContentEpoch)>,
        cpu_invalidation_count: u32,
        volatile: bool,
    ) {
        let entry_bytes = decoded.resident_vram_bytes();
        if !is_cacheable_texture_footprint(entry_bytes) {
            return;
        }
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.decoded_bytes);
            self.content_id_to_key.remove(&prev.decoded.content_id);
            self.content_stamps.remove(&prev.decoded.content_id);
            self.eviction_gen = self.eviction_gen.wrapping_add(1);
            self.release_uploaded(&prev);
        }
        let victims = collect_lru(
            self.budget,
            u64::try_from(self.total_bytes).unwrap_or(u64::MAX),
            u64::try_from(entry_bytes).unwrap_or(u64::MAX),
            self.entries
                .iter()
                .filter(|(_, e)| !self.pinned_content_ids.contains(&e.decoded.content_id))
                .map(|(k, e)| {
                    (
                        *k,
                        e.last_used,
                        u64::try_from(e.decoded_bytes).unwrap_or(u64::MAX),
                    )
                }),
        );
        for evict_key in victims {
            if let Some(removed) = self.entries.remove(&evict_key) {
                self.total_bytes = self.total_bytes.saturating_sub(removed.decoded_bytes);
                self.content_id_to_key.remove(&removed.decoded.content_id);
                self.content_stamps.remove(&removed.decoded.content_id);
                self.eviction_gen = self.eviction_gen.wrapping_add(1);
                self.release_uploaded(&removed);
            }
        }
        self.next_content_id = self.next_content_id.wrapping_add(1);
        if self.next_content_id == 0 {
            self.next_content_id = 1;
        }
        decoded.content_id = self.next_content_id;
        let stamps_arc: Arc<[(PageIndex, ContentEpoch)]> = Arc::from(page_stamps);
        if !stamps_arc.is_empty() {
            self.content_stamps
                .insert(decoded.content_id, Arc::clone(&stamps_arc));
        }
        self.content_id_to_key.insert(decoded.content_id, key);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.insert(
            key,
            TextureDecodeCacheEntry {
                last_used: seq,
                footprint,
                decoded_bytes: entry_bytes,
                content_hash,
                decoded: decoded.clone(),
                uploaded_target: None,
                ever_uploaded: false,
                write_epoch,
                gmmu_mapping_gen,
                host_mapping_epoch,
                region_epochs,
                page_stamps: stamps_arc,
                cpu_invalidation_count,
                unchanged_hits: 0,
                volatile,
            },
        );
    }

    #[expect(
        clippy::too_many_lines,
        reason = "lookup, revalidation and decode share the borrowed cache entry"
    )]
    pub(super) fn get_or_decode_inner(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
        allow_resident_fast_path: bool,
    ) -> Result<TicDecodedData, GpuExecError> {
        let key = TextureDecodeCacheKey {
            guest_va: tic.address.get(),
            raw_header,
        };
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        // 1) Hit-first fast path & page-epoch fallback for resident RO textures (`Lote 3B` / `#375`):
        //    look up `entries` using the cached `footprint` before `compute_tic_cache_footprint`,
        //    and check `physical_region_write_epoch` in O(1) for single-region surfaces.
        if allow_resident_fast_path {
            let (cur_gmmu_gen, cur_host_epoch) = effective_mapping_epochs(bus);
            let mut hit_invalidated = false;
            if let Some(entry) = self.entries.get_mut(&key)
                && !entry.volatile
                && !self
                    .dirty_ssbos
                    .overlaps_va(tic.address.get(), entry.footprint)
                && let Some(cur_gen) = cur_gmmu_gen
            {
                let mapping_same = entry.gmmu_mapping_gen == Some(cur_gen)
                    && entry.host_mapping_epoch == cur_host_epoch;
                let cached_fp = entry.footprint;
                if mapping_same {
                    if entry.region_epochs.is_valid(bus) {
                        entry.last_used = seq;
                        entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        self.hits = self.hits.saturating_add(1);
                        self.epoch_fast_hits = self.epoch_fast_hits.saturating_add(1);
                        return Ok(entry.decoded.clone());
                    }
                    let cur_epoch = bus
                        .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(cached_fp))
                        .or_else(|| bus.global_write_epoch());
                    if let (Some(cur_epoch), Some(cached_epoch)) = (cur_epoch, entry.write_epoch) {
                        if cur_epoch == cached_epoch {
                            entry.last_used = seq;
                            entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                            if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                                entry.cpu_invalidation_count = 0;
                            }
                            self.hits = self.hits.saturating_add(1);
                            self.epoch_fast_hits = self.epoch_fast_hits.saturating_add(1);
                            return Ok(entry.decoded.clone());
                        }
                        let pre_regions = RegionEpochs::capture(bus, &entry.page_stamps);
                        if !entry.page_stamps.is_empty()
                            && bus.validate_gpu_page_epochs(&entry.page_stamps)
                        {
                            entry.write_epoch = Some(cur_epoch);
                            entry.region_epochs = pre_regions;
                            entry.last_used = seq;
                            entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                            if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                                entry.cpu_invalidation_count = 0;
                            }
                            self.hits = self.hits.saturating_add(1);
                            self.epoch_fallback_hits = self.epoch_fallback_hits.saturating_add(1);
                            return Ok(entry.decoded.clone());
                        }
                        hit_invalidated = true;
                    }
                } else if !entry.page_stamps.is_empty() {
                    let pre_epoch = bus
                        .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(cached_fp))
                        .or_else(|| bus.global_write_epoch());
                    let pre_regions = RegionEpochs::capture(bus, &entry.page_stamps);
                    if bus.validate_gpu_page_epochs_for_range(
                        tic.address,
                        ByteLen::new(cached_fp),
                        &entry.page_stamps,
                    ) {
                        entry.gmmu_mapping_gen = Some(cur_gen);
                        entry.host_mapping_epoch = cur_host_epoch;
                        entry.write_epoch = pre_epoch;
                        entry.region_epochs = pre_regions;
                        entry.last_used = seq;
                        entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        self.hits = self.hits.saturating_add(1);
                        self.epoch_fallback_hits = self.epoch_fallback_hits.saturating_add(1);
                        return Ok(entry.decoded.clone());
                    }
                }
            }
            if hit_invalidated && let Some(entry) = self.entries.get_mut(&key) {
                entry.unchanged_hits = 0;
                entry.cpu_invalidation_count = entry.cpu_invalidation_count.saturating_add(1);
                entry.write_epoch = None;
                entry.gmmu_mapping_gen = None;
                entry.host_mapping_epoch = None;
                entry.region_epochs = RegionEpochs::None;
                entry.page_stamps = Arc::from([]);
                self.content_stamps.remove(&entry.decoded.content_id);
                if entry.cpu_invalidation_count >= TEXTURE_VOLATILE_PROMOTION_THRESHOLD {
                    entry.volatile = true;
                    self.volatile_promotions = self.volatile_promotions.saturating_add(1);
                }
            }
        }
        if let Some(footprint) = compute_tic_cache_footprint(tic)
            && usize::try_from(footprint).is_ok_and(is_cacheable_texture_footprint)
        {
            let allow_resident_fast_path = allow_resident_fast_path
                && !self.dirty_ssbos.overlaps_va(tic.address.get(), footprint);

            let (prev_invalidation_count, is_volatile) = self
                .entries
                .get(&key)
                .map_or((0, false), |e| (e.cpu_invalidation_count, e.volatile));
            let (armed_stamps, armed_epoch, armed_gmmu_gen, armed_host_epoch, armed_region_epochs) =
                if !allow_resident_fast_path || is_volatile {
                    (None, None, None, None, RegionEpochs::None)
                } else {
                    // Read epoch, GMMU generation, and host epoch BEFORE `arm_ro_gpu_range` (`[D3]`).
                    let pre_epoch = bus
                        .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint))
                        .or_else(|| bus.global_write_epoch());
                    let (pre_gmmu_gen, pre_host_epoch) = effective_mapping_epochs(bus);
                    let stamps = match bus.arm_ro_gpu_range(tic.address, ByteLen::new(footprint)) {
                        Ok(stamps) => stamps,
                        Err(GpuExecError::UnmappedGpuVa { .. }) => None,
                        Err(err) => return Err(err),
                    };
                    if let Some(ref st) = stamps {
                        // Read region epochs after arming and BEFORE `read_and_hash_guest_bytes`.
                        let region_eps = RegionEpochs::capture(bus, st);
                        (stamps, pre_epoch, pre_gmmu_gen, pre_host_epoch, region_eps)
                    } else {
                        (None, None, None, None, RegionEpochs::None)
                    }
                };

            if let Some(content_hash) =
                Self::read_and_hash_guest_bytes(tic.address, footprint, tic.is_sparse, bus, scratch)
            {
                if let Some(entry) = self.entries.get_mut(&key)
                    && entry.footprint == footprint
                    && entry.content_hash == content_hash
                {
                    entry.last_used = seq;
                    entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                    if entry.volatile {
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.volatile = false;
                            entry.cpu_invalidation_count = 0;
                            entry.unchanged_hits = 0;
                        }
                    } else {
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        if let (Some(stamps), Some(epoch), Some(gmmu_gen)) =
                            (armed_stamps, armed_epoch, armed_gmmu_gen)
                        {
                            let stamps_arc: Arc<[(PageIndex, ContentEpoch)]> = Arc::from(stamps);
                            if !stamps_arc.is_empty() {
                                self.content_stamps
                                    .insert(entry.decoded.content_id, Arc::clone(&stamps_arc));
                            }
                            entry.page_stamps = stamps_arc;
                            entry.write_epoch = Some(epoch);
                            entry.gmmu_mapping_gen = Some(gmmu_gen);
                            entry.host_mapping_epoch = armed_host_epoch;
                            entry.region_epochs = armed_region_epochs;
                        }
                    }
                    self.hits = self.hits.saturating_add(1);
                    return Ok(entry.decoded.clone());
                }
                let base = tic.address.get();
                let raw_guest = scratch.tex_raw_scratch.as_slice();
                let recompress_bc3 = self.should_recompress_astc_bc3();
                let gpu_astc = self.should_gpu_decode_astc();
                let mut decoded = read_tic_texture_data_with_reader(
                    tic,
                    self.turing_gob_swap,
                    recompress_bc3,
                    gpu_astc,
                    &mut |va, dst| read_from_snapshot(base, raw_guest, va, dst),
                )?;
                self.misses = self.misses.saturating_add(1);
                self.insert_entry(
                    key,
                    seq,
                    footprint,
                    content_hash,
                    &mut decoded,
                    armed_epoch,
                    armed_gmmu_gen,
                    armed_host_epoch,
                    armed_region_epochs,
                    armed_stamps.unwrap_or_default(),
                    prev_invalidation_count,
                    is_volatile,
                );
                return Ok(decoded);
            }
        }
        let recompress_bc3 = self.should_recompress_astc_bc3();
        let gpu_astc = self.should_gpu_decode_astc();
        let decoded = read_tic_texture_data_with_reader(
            tic,
            self.turing_gob_swap,
            recompress_bc3,
            gpu_astc,
            &mut |va, dst| {
                if tic.is_sparse {
                    bus.read_gpu_zero_unmapped(va, dst).map(|_| ())
                } else {
                    bus.read_gpu(va, dst)
                }
            },
        )?;
        self.misses = self.misses.saturating_add(1);
        Ok(decoded)
    }

    pub(super) fn get_or_decode_with_fast_path(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
        force_no_fast_path: bool,
    ) -> Result<TicDecodedData, GpuExecError> {
        if force_no_fast_path {
            return self.get_or_decode_inner(tic, raw_header, bus, scratch, false);
        }
        self.get_or_decode(tic, raw_header, bus, scratch)
    }

    /// Checks cache + content hash and, on a cacheable miss, snapshots the raw guest texture
    /// bytes so callers can deswizzle/decode/transcode a batch of textures in parallel across
    /// CPU cores without holding `&mut dyn GpuMemoryBus`.
    #[expect(
        clippy::too_many_lines,
        reason = "splits a draw into cache hits and parallel decode jobs"
    )]
    pub(super) fn prepare_batch_decode(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        force_no_fast_path: bool,
    ) -> Result<BatchTexPrepare, GpuExecError> {
        let allow_resident_fast_path = !force_no_fast_path;
        let key = TextureDecodeCacheKey {
            guest_va: tic.address.get(),
            raw_header,
        };
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        if allow_resident_fast_path {
            let (cur_gmmu_gen, cur_host_epoch) = effective_mapping_epochs(bus);
            let mut hit_invalidated = false;
            if let Some(entry) = self.entries.get_mut(&key)
                && !entry.volatile
                && !self
                    .dirty_ssbos
                    .overlaps_va(tic.address.get(), entry.footprint)
                && let Some(cur_gen) = cur_gmmu_gen
            {
                let mapping_same = entry.gmmu_mapping_gen == Some(cur_gen)
                    && entry.host_mapping_epoch == cur_host_epoch;
                let cached_fp = entry.footprint;
                if mapping_same {
                    if entry.region_epochs.is_valid(bus) {
                        entry.last_used = seq;
                        entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        self.hits = self.hits.saturating_add(1);
                        self.epoch_fast_hits = self.epoch_fast_hits.saturating_add(1);
                        return Ok(BatchTexPrepare::Hit(entry.decoded.clone()));
                    }
                    let cur_epoch = bus
                        .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(cached_fp))
                        .or_else(|| bus.global_write_epoch());
                    if let (Some(cur_epoch), Some(cached_epoch)) = (cur_epoch, entry.write_epoch) {
                        if cur_epoch == cached_epoch {
                            entry.last_used = seq;
                            entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                            if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                                entry.cpu_invalidation_count = 0;
                            }
                            self.hits = self.hits.saturating_add(1);
                            self.epoch_fast_hits = self.epoch_fast_hits.saturating_add(1);
                            return Ok(BatchTexPrepare::Hit(entry.decoded.clone()));
                        }
                        let pre_regions = RegionEpochs::capture(bus, &entry.page_stamps);
                        if !entry.page_stamps.is_empty()
                            && bus.validate_gpu_page_epochs(&entry.page_stamps)
                        {
                            entry.write_epoch = Some(cur_epoch);
                            entry.region_epochs = pre_regions;
                            entry.last_used = seq;
                            entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                            if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                                entry.cpu_invalidation_count = 0;
                            }
                            self.hits = self.hits.saturating_add(1);
                            self.epoch_fallback_hits = self.epoch_fallback_hits.saturating_add(1);
                            return Ok(BatchTexPrepare::Hit(entry.decoded.clone()));
                        }
                        hit_invalidated = true;
                    }
                } else if !entry.page_stamps.is_empty() {
                    let pre_epoch = bus
                        .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(cached_fp))
                        .or_else(|| bus.global_write_epoch());
                    let pre_regions = RegionEpochs::capture(bus, &entry.page_stamps);
                    if bus.validate_gpu_page_epochs_for_range(
                        tic.address,
                        ByteLen::new(cached_fp),
                        &entry.page_stamps,
                    ) {
                        entry.gmmu_mapping_gen = Some(cur_gen);
                        entry.host_mapping_epoch = cur_host_epoch;
                        entry.write_epoch = pre_epoch;
                        entry.region_epochs = pre_regions;
                        entry.last_used = seq;
                        entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
                        if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                            entry.cpu_invalidation_count = 0;
                        }
                        self.hits = self.hits.saturating_add(1);
                        self.epoch_fallback_hits = self.epoch_fallback_hits.saturating_add(1);
                        return Ok(BatchTexPrepare::Hit(entry.decoded.clone()));
                    }
                }
            }
            if hit_invalidated && let Some(entry) = self.entries.get_mut(&key) {
                entry.unchanged_hits = 0;
                entry.cpu_invalidation_count = entry.cpu_invalidation_count.saturating_add(1);
                entry.write_epoch = None;
                entry.gmmu_mapping_gen = None;
                entry.host_mapping_epoch = None;
                entry.region_epochs = RegionEpochs::None;
                entry.page_stamps = Arc::from([]);
                self.content_stamps.remove(&entry.decoded.content_id);
                if entry.cpu_invalidation_count >= TEXTURE_VOLATILE_PROMOTION_THRESHOLD {
                    entry.volatile = true;
                    self.volatile_promotions = self.volatile_promotions.saturating_add(1);
                }
            }
        }
        let Some(footprint) = compute_tic_cache_footprint(tic) else {
            return Ok(BatchTexPrepare::Uncacheable);
        };
        let Ok(len) = usize::try_from(footprint) else {
            return Ok(BatchTexPrepare::Uncacheable);
        };
        if !is_cacheable_texture_footprint(len) {
            return Ok(BatchTexPrepare::Uncacheable);
        }
        let allow_resident_fast_path =
            allow_resident_fast_path && !self.dirty_ssbos.overlaps_va(tic.address.get(), footprint);
        let (prev_invalidation_count, is_volatile) = self
            .entries
            .get(&key)
            .map_or((0, false), |e| (e.cpu_invalidation_count, e.volatile));
        let (armed_stamps, armed_epoch, armed_gmmu_gen, armed_host_epoch, armed_region_epochs) =
            if !allow_resident_fast_path || is_volatile {
                (None, None, None, None, RegionEpochs::None)
            } else {
                let pre_epoch = bus
                    .region_write_epoch_for_gpu_range(tic.address, ByteLen::new(footprint))
                    .or_else(|| bus.global_write_epoch());
                let (pre_gmmu_gen, pre_host_epoch) = effective_mapping_epochs(bus);
                let stamps = match bus.arm_ro_gpu_range(tic.address, ByteLen::new(footprint)) {
                    Ok(stamps) => stamps,
                    Err(GpuExecError::UnmappedGpuVa { .. }) => None,
                    Err(err) => return Err(err),
                };
                if let Some(ref st) = stamps {
                    let region_eps = RegionEpochs::capture(bus, st);
                    (stamps, pre_epoch, pre_gmmu_gen, pre_host_epoch, region_eps)
                } else {
                    (None, None, None, None, RegionEpochs::None)
                }
            };
        let mut raw_guest = vec![0u8; len];
        let read_res = if tic.is_sparse {
            bus.read_gpu_zero_unmapped(tic.address, &mut raw_guest)
                .map(|_| ())
        } else {
            bus.read_gpu(tic.address, &mut raw_guest)
        };
        read_res?;
        let content_hash = crate::maxwell_3d::fnv1a_128_fast(&raw_guest);
        if let Some(entry) = self.entries.get_mut(&key)
            && entry.footprint == footprint
            && entry.content_hash == content_hash
        {
            entry.last_used = seq;
            entry.unchanged_hits = entry.unchanged_hits.saturating_add(1);
            if entry.volatile {
                if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                    entry.volatile = false;
                    entry.cpu_invalidation_count = 0;
                    entry.unchanged_hits = 0;
                }
            } else {
                if entry.unchanged_hits >= TEXTURE_VOLATILE_COOLDOWN_HITS {
                    entry.cpu_invalidation_count = 0;
                }
                if let (Some(stamps), Some(epoch), Some(gmmu_gen)) =
                    (armed_stamps, armed_epoch, armed_gmmu_gen)
                {
                    let stamps_arc: Arc<[(PageIndex, ContentEpoch)]> = Arc::from(stamps);
                    if !stamps_arc.is_empty() {
                        self.content_stamps
                            .insert(entry.decoded.content_id, Arc::clone(&stamps_arc));
                    }
                    entry.page_stamps = stamps_arc;
                    entry.write_epoch = Some(epoch);
                    entry.gmmu_mapping_gen = Some(gmmu_gen);
                    entry.host_mapping_epoch = armed_host_epoch;
                    entry.region_epochs = armed_region_epochs;
                }
            }
            self.hits = self.hits.saturating_add(1);
            return Ok(BatchTexPrepare::Hit(entry.decoded.clone()));
        }
        Ok(BatchTexPrepare::Pending(PendingBatchTexDecode {
            key,
            seq,
            tic: *tic,
            footprint,
            content_hash,
            raw_guest,
            armed_epoch,
            armed_gmmu_gen,
            armed_host_epoch,
            armed_region_epochs,
            armed_stamps: armed_stamps.unwrap_or_default(),
            prev_invalidation_count,
            is_volatile,
        }))
    }

    pub(super) fn commit_batch_decode(
        &mut self,
        pending: PendingBatchTexDecode,
        mut decoded: TicDecodedData,
    ) -> TicDecodedData {
        // Two heap slots with the same descriptor in one batch both miss. The second keeps the
        // content id of the first; a new one would upload a second image that nothing tracks.
        if let Some(entry) = self.entries.get_mut(&pending.key)
            && entry.footprint == pending.footprint
            && entry.content_hash == pending.content_hash
            && !entry.decoded.pixels.is_empty()
        {
            entry.last_used = pending.seq;
            self.hits = self.hits.saturating_add(1);
            return entry.decoded.clone();
        }
        self.misses = self.misses.saturating_add(1);
        self.insert_entry(
            pending.key,
            pending.seq,
            pending.footprint,
            pending.content_hash,
            &mut decoded,
            pending.armed_epoch,
            pending.armed_gmmu_gen,
            pending.armed_host_epoch,
            pending.armed_region_epochs,
            pending.armed_stamps,
            pending.prev_invalidation_count,
            pending.is_volatile,
        );
        decoded
    }

    pub(super) fn get_or_decode(
        &mut self,
        tic: &TicDescriptor,
        raw_header: [u32; 8],
        bus: &mut dyn GpuMemoryBus,
        scratch: &mut DrawScratchBuffers,
    ) -> Result<TicDecodedData, GpuExecError> {
        match self.residency_mode {
            GpuResidencyMode::Exact => {
                self.get_or_decode_inner(tic, raw_header, bus, scratch, false)
            }
            GpuResidencyMode::Resident => {
                self.get_or_decode_inner(tic, raw_header, bus, scratch, true)
            }
            GpuResidencyMode::Verify => {
                let cached = self.get_or_decode_inner(tic, raw_header, bus, scratch, true)?;
                let exact = read_tic_texture_data_with_gob_swap(tic, self.turing_gob_swap, bus)?;
                if cached.pixels != exact.pixels
                    || cached.width != exact.width
                    || cached.height != exact.height
                    || cached.depth != exact.depth
                    || cached.vk_format != exact.vk_format
                {
                    self.verify_mismatches = self.verify_mismatches.saturating_add(1);
                    let key = TextureDecodeCacheKey {
                        guest_va: tic.address.get(),
                        raw_header,
                    };
                    if let Some(removed) = self.entries.remove(&key) {
                        self.total_bytes = self.total_bytes.saturating_sub(removed.decoded_bytes);
                        self.content_id_to_key.remove(&removed.decoded.content_id);
                        self.content_stamps.remove(&removed.decoded.content_id);
                        self.release_uploaded(&removed);
                    }
                    return Ok(exact);
                }
                Ok(cached)
            }
        }
    }
}

#[cfg(test)]
mod armed_region_epochs_tests {
    use super::*;
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    struct RegEpochBus {
        armed_eps: [u64; 4],
    }
    impl GpuMemoryReader for RegEpochBus {
        fn read_gpu(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
    }
    impl GpuMemoryBus for RegEpochBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn timestamp_ns(&self) -> u64 {
            0
        }
        fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
            self.armed_eps.get(region_idx).copied()
        }
    }

    #[test]
    fn capture_from_slices_deduplicates_regions_and_detects_targeted_armed_bump() {
        let mut bus = RegEpochBus {
            armed_eps: [10, 20, 30, 40],
        };
        let p_reg0 = (PageIndex::new(1), ContentEpoch::new(1));
        let p_reg0_b = (PageIndex::new(5), ContentEpoch::new(1));
        let p_reg2 = (
            PageIndex::new(2u64 << REGION_WRITE_EPOCH_PAGE_SHIFT),
            ContentEpoch::new(1),
        );
        // Single-region deduplication across two slices -> `One`.
        let one = ArmedRegionEpochs::capture_from_slices(&bus, &[&[p_reg0], &[p_reg0_b]]);
        assert!(!one.is_empty());
        assert!(one.is_valid(&bus));
        // Unrelated region 1 bumps -> still valid!
        bus.armed_eps[1] = 21;
        assert!(one.is_valid(&bus));
        // Multi-region capture across two slices -> `Many`.
        let many = ArmedRegionEpochs::capture_from_slices(&bus, &[&[p_reg0, p_reg0_b], &[p_reg2]]);
        assert!(many.is_valid(&bus));
        bus.armed_eps[3] = 41;
        assert!(many.is_valid(&bus));
        bus.armed_eps[2] = 31;
        assert!(!many.is_valid(&bus));
        assert!(one.is_valid(&bus));
        bus.armed_eps[0] = 11;
        assert!(!one.is_valid(&bus));
    }
}
