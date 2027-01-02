//! Host memory where the uploads of one batch wait for the GPU.
//!
//! It grows by pieces: most batches upload little, and a few a lot, as when a game loads a scene.
//! Everything in it starts over together, once the GPU is done with the batch.

use std::ops::BitOr as _;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

use ash::vk;
use ash::vk::MemoryPropertyFlags as Mpf;

use crate::context::VkHeadlessContext;
use crate::resources::VkBufferEntry;

const PIECE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Batches in a row that leave a piece alone before it is given back.
const IDLE_BATCHES: u32 = 256;

/// Size of the persistent static circular UBO slab at the start of the single UBO `VkBuffer`
/// (`16 MiB`, power of two). Cross-frame UBOs evicted by the dynamic ring are promoted here so
/// streaming per-draw UBO churn never evicts static constant buffers.
pub(crate) const STATIC_UBO_SLAB_BYTES: u64 = 16 * 1024 * 1024;
/// Bitmask converting an absolute static UBO slab byte offset into its physical offset.
pub(crate) const STATIC_UBO_MASK: u64 = STATIC_UBO_SLAB_BYTES - 1;
/// Reuse window inside the static UBO slab (`8 MiB`).
pub(crate) const STATIC_UBO_REUSE_WINDOW: u64 = STATIC_UBO_SLAB_BYTES / 2;
/// Tag bit on `pos_abs` indicating an entry resides in `[0, STATIC_UBO_SLAB_BYTES)` rather than
/// the dynamic ring `[STATIC_UBO_SLAB_BYTES, UBO_RING_TOTAL_BYTES)`.
pub(crate) const STATIC_UBO_POS_BIT: u64 = 1_u64 << 63;

/// Size of the circular dynamic UBO ring region (`64 MiB`, power of two).
pub(crate) const UBO_RING_BYTES: u64 = 64 * 1024 * 1024;
/// Bitmask converting an absolute dynamic UBO ring byte offset into its ring-relative offset.
pub(crate) const UBO_RING_MASK: u64 = UBO_RING_BYTES - 1;
/// Base physical byte offset of the `gpu-back` direct-mapped streaming UBO ring inside the single
/// persistent UBO `VkBuffer` (`80 MiB`).
pub(crate) const BACK_UBO_RING_BASE: u64 = STATIC_UBO_SLAB_BYTES + UBO_RING_BYTES;
/// Size of the `gpu-back` direct-mapped streaming UBO ring (`16 MiB`, power of two).
pub(crate) const BACK_UBO_RING_BYTES: u64 = 16 * 1024 * 1024;
/// Maximum byte distance behind `head_abs` for reusing a `PreStaged` streaming UBO within a submit
/// (`1/4` of the ring = `4 MiB`, leaving `12 MiB` of guaranteed non-overlapping streaming headroom).
pub(crate) const BACK_UBO_REUSE_WINDOW: u64 = BACK_UBO_RING_BYTES / 4;
/// Base physical byte offset of the `gpu-front` direct-mapped streaming UBO ring (`96 MiB`).
pub(crate) const FRONT_UBO_RING_BASE: u64 = BACK_UBO_RING_BASE + BACK_UBO_RING_BYTES;
/// Size of the `gpu-front` direct-mapped streaming UBO ring (`64 MiB`, power of two).
pub(crate) const FRONT_UBO_RING_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum byte distance behind `head_abs` for reusing a `gpu-front` `PreStaged` streaming UBO
/// within a submit (`1/4` of the ring = `16 MiB`, leaving `48 MiB` of guaranteed non-overlapping
/// streaming headroom).
pub(crate) const FRONT_UBO_REUSE_WINDOW: u64 = FRONT_UBO_RING_BYTES / 4;
/// Bit flag distinguishing `gpu-front` ring IDs (`0x8001..=0xFFFF`) from `gpu-back` ring IDs
/// (`1..=0x7FFF`) inside the 16-bit packed `ring_id` field of `PreStaged` UBOs.
pub(crate) const FRONT_UBO_RING_ID_BIT: u16 = 1 << 15;
/// Total size of the single persistent UBO `VkBuffer` (`16 MiB` static + `64 MiB` worker dynamic +
/// `16 MiB` direct `gpu-back` + `64 MiB` direct `gpu-front` = `160 MiB`).
pub(crate) const UBO_RING_TOTAL_BYTES: u64 = FRONT_UBO_RING_BASE + FRONT_UBO_RING_BYTES;

#[derive(Clone, Copy)]
struct DirectUboRingLease {
    base_ptr: NonNull<u8>,
    align: u64,
    max_ubo_range: u32,
    ring_id: u16,
}

// SAFETY: `base_ptr` points into persistently mapped `HOST_VISIBLE | HOST_COHERENT` Vulkan memory
// owned by `Maxwell3dVkSession::ubo_ring`. Its lifetime is strictly bracketed by
// `SharedDirectUboRing::mapping` (`RwLock`): the single producer (`gpu-back` or `gpu-front`) only
// writes to its disjoint `[base_off, base_off + ring_bytes)` slice while holding a shared read
// guard, and `vk-maxwell3d` acquires the exclusive write guard and clears `mapping` to `None`
// before unmapping or destroying the underlying `VkBufferEntry`.
unsafe impl Send for DirectUboRingLease {}
// SAFETY: See `Send` invariant above; each `SharedDirectUboRing` instance has a single producer
// writing a disjoint slice and advancing `head_abs` monotonically within `safe_end_abs`.
unsafe impl Sync for DirectUboRingLease {}

/// Shared single-producer (`gpu-back` or `gpu-front`) / single-consumer (`vk-maxwell3d`) control
/// block for zero-copy direct streaming of changing UBOs into a disjoint slice of the persistent
/// `UboRingBuffer`.
pub(crate) struct SharedDirectUboRing {
    base_off: u64,
    ring_bytes: u64,
    ring_mask: u64,
    reuse_window: u64,
    id_bit: u16,
    mapping: RwLock<Option<DirectUboRingLease>>,
    active_ring_id: AtomicU64,
    safe_end_abs: AtomicU64,
    head_abs: AtomicU64,
    next_ring_id: AtomicU64,
}

pub(crate) type SharedBackUboRing = SharedDirectUboRing;

impl Default for SharedDirectUboRing {
    fn default() -> Self {
        Self::new_back()
    }
}

impl SharedDirectUboRing {
    #[must_use]
    pub(crate) fn new_back() -> Self {
        Self::with_layout(BACK_UBO_RING_BASE, BACK_UBO_RING_BYTES, BACK_UBO_REUSE_WINDOW, 0)
    }

    #[must_use]
    pub(crate) fn new_front() -> Self {
        Self::with_layout(
            FRONT_UBO_RING_BASE,
            FRONT_UBO_RING_BYTES,
            FRONT_UBO_REUSE_WINDOW,
            FRONT_UBO_RING_ID_BIT,
        )
    }

    #[must_use]
    fn with_layout(base_off: u64, ring_bytes: u64, reuse_window: u64, id_bit: u16) -> Self {
        debug_assert!(ring_bytes.is_power_of_two());
        Self {
            base_off,
            ring_bytes,
            ring_mask: ring_bytes.saturating_sub(1),
            reuse_window,
            id_bit,
            mapping: RwLock::new(None),
            active_ring_id: AtomicU64::new(0),
            safe_end_abs: AtomicU64::new(0),
            head_abs: AtomicU64::new(0),
            next_ring_id: AtomicU64::new(1),
        }
    }

    /// Publishes a live persistently mapped `UboRingBuffer` `[base_off, base_off + ring_bytes)`
    /// region for direct producer writes. Returns the assigned non-zero `ring_id`.
    pub(crate) fn publish(&self, mapped_base: NonNull<u8>, align: u64, max_ubo_range: u32) -> u16 {
        let mut guard = self.mapping.write().unwrap_or_else(PoisonError::into_inner);
        let raw_id = self.next_ring_id.fetch_add(1, Ordering::Relaxed);
        let seq = ((raw_id % u64::from(0x7FFF_u16)) as u16).max(1);
        let ring_id = seq | self.id_bit;
        // SAFETY: `mapped_base` covers `UBO_RING_TOTAL_BYTES >= self.base_off + self.ring_bytes`.
        let slice_ptr = unsafe { mapped_base.as_ptr().add(self.base_off as usize) };
        let base_ptr = NonNull::new(slice_ptr).unwrap_or(mapped_base);
        self.head_abs.store(0, Ordering::Relaxed);
        self.safe_end_abs.store(self.ring_bytes, Ordering::Release);
        *guard = Some(DirectUboRingLease {
            base_ptr,
            align: align.max(1),
            max_ubo_range,
            ring_id,
        });
        self.active_ring_id
            .store(u64::from(ring_id), Ordering::Release);
        ring_id
    }

    /// Revokes the mapped lease before `UboRingBuffer::destroy` unmaps/frees the `VkBufferEntry`.
    pub(crate) fn revoke(&self) {
        self.active_ring_id.store(0, Ordering::Release);
        let mut guard = self.mapping.write().unwrap_or_else(PoisonError::into_inner);
        *guard = None;
    }

    /// Advances the upper absolute byte bound the producer may safely write into without
    /// overlapping any live `PreStaged` UBO in channels, `pending_cb`, or in-flight GPU batches.
    #[inline]
    pub(crate) fn publish_safe_end(&self, safe_end_abs: u64) {
        self.safe_end_abs.store(safe_end_abs, Ordering::Release);
    }

    /// O(1) lock-free check whether a cached `PreStaged` UBO from the current submit is still
    /// within the active session and safe reuse window.
    #[inline]
    pub(crate) fn is_live_for_reuse(&self, ring_id: u16, pos_abs: u64) -> bool {
        ring_id != 0
            && self.active_ring_id.load(Ordering::Relaxed) == u64::from(ring_id)
            && self
                .head_abs
                .load(Ordering::Relaxed)
                .saturating_sub(pos_abs)
                <= self.reuse_window
    }

    /// Reserves an aligned `len_usize`-byte slot in this direct ring slice and populates it in
    /// place via `writer`. Returns `Some((ring_id, aligned_abs, phys_off_u32))` on success, or
    /// `None` if no session is active, the ring lacks headroom, or `writer` returns `false`.
    #[inline]
    pub(crate) fn try_write_with<F>(
        &self,
        len_usize: usize,
        local_ring_id: &mut u16,
        local_safe_end: &mut u64,
        writer: F,
    ) -> Option<(u16, u64, u32)>
    where
        F: FnOnce(&mut [u8]) -> bool,
    {
        if len_usize == 0 || (len_usize as u64) > self.reuse_window {
            return None;
        }
        if self.active_ring_id.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let guard = self.mapping.read().ok()?;
        let lease = (*guard)?;
        let len_u64 = len_usize as u64;
        if len_u64 > u64::from(lease.max_ubo_range) {
            return None;
        }
        if *local_ring_id != lease.ring_id {
            *local_ring_id = lease.ring_id;
            *local_safe_end = self.safe_end_abs.load(Ordering::Acquire);
        }
        let head = self.head_abs.load(Ordering::Relaxed);
        let mut aligned_abs = align_up_u64(head, lease.align)?;
        let mut ring_off = aligned_abs & self.ring_mask;
        if ring_off.checked_add(len_u64)? > self.ring_bytes {
            aligned_abs = aligned_abs
                .checked_sub(ring_off)?
                .checked_add(self.ring_bytes)?;
            ring_off = 0;
        }
        let end_abs = aligned_abs.checked_add(len_u64)?;
        if end_abs >= (1_u64 << 48) {
            return None;
        }
        if end_abs > *local_safe_end {
            *local_safe_end = self.safe_end_abs.load(Ordering::Acquire);
            if end_abs > *local_safe_end {
                return None;
            }
        }
        // SAFETY: `guard` guarantees `lease.base_ptr` remains mapped for `self.ring_bytes`,
        // `ring_off + len_u64 <= self.ring_bytes`, this producer is the sole writer, and
        // `end_abs <= safe_end_abs` ensures no live channel/pending/GPU draw reads this range.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(
                lease.base_ptr.as_ptr().add(ring_off as usize),
                len_usize,
            )
        };
        if !writer(dst) {
            return None;
        }
        self.head_abs.store(end_abs, Ordering::Relaxed);
        let phys_off = u32::try_from(self.base_off + ring_off).ok()?;
        Some((lease.ring_id, aligned_abs, phys_off))
    }
}

/// Converts a tagged `pos_abs` into its physical byte offset inside the single UBO `VkBuffer`.
#[inline(always)]
pub(crate) const fn ubo_pos_phys_off(pos_abs: u64) -> u64 {
    if (pos_abs & STATIC_UBO_POS_BIT) != 0 {
        (pos_abs & !STATIC_UBO_POS_BIT) & STATIC_UBO_MASK
    } else {
        STATIC_UBO_SLAB_BYTES + (pos_abs & UBO_RING_MASK)
    }
}

/// Returns whether a tagged `pos_abs` is still within the reuse window of its ring.
#[inline(always)]
pub(crate) const fn ubo_pos_is_valid(pos_abs: u64, dyn_head: u64, static_head: u64) -> bool {
    if (pos_abs & STATIC_UBO_POS_BIT) != 0 {
        static_head.saturating_sub(pos_abs & !STATIC_UBO_POS_BIT) <= STATIC_UBO_REUSE_WINDOW
    } else {
        dyn_head.saturating_sub(pos_abs) <= UBO_RING_REUSE_WINDOW
    }
}

#[inline(always)]
const fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        Some(val)
    } else if align.is_power_of_two() {
        let mask = align - 1;
        match val.checked_add(mask) {
            Some(sum) => Some(sum & !mask),
            None => None,
        }
    } else {
        val.checked_next_multiple_of(align)
    }
}
/// Maximum byte distance behind `head_abs` for reusing a cached static UBO in [`UboRingBuffer`].
/// Keeping this at `1/2` of the ring guarantees at least `32 MiB` of safe headroom ahead of any
/// reused static UBO across in-flight batches while doubling cross-frame `UniformKeepCache` hits.
pub(crate) const UBO_RING_REUSE_WINDOW: u64 = UBO_RING_BYTES / 2;

/// Persistent single-`VkBuffer` circular ring for dynamic UBO uploads.
///
/// Because the `vk::Buffer` handle never changes across `Present` boundaries, dynamic UBO
/// descriptors `(buffer, offset = 0, range)` remain stable across frames and static UBOs stay
/// cached in [`super::maxwell_3d::descriptors::UniformKeepCache`] without per-frame re-copies.
pub(crate) struct UboRingBuffer {
    buffer: Option<VkBufferEntry>,
    head_abs: u64,
    batch_min_ref_abs: Option<u64>,
    size_bytes: u64,
    static_head_abs: u64,
    batch_static_min_ref_abs: Option<u64>,
    static_size_bytes: u64,
    back_ring_id: u16,
    batch_back_min_ref_abs: Option<u64>,
    last_consumed_back_end_abs: u64,
    last_published_back_safe_end: u64,
    shared_back: Option<Arc<SharedDirectUboRing>>,
    front_ring_id: u16,
    batch_front_min_ref_abs: Option<u64>,
    last_consumed_front_end_abs: u64,
    last_published_front_safe_end: u64,
    shared_front: Option<Arc<SharedDirectUboRing>>,
}

impl Default for UboRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl UboRingBuffer {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            buffer: None,
            head_abs: 0,
            batch_min_ref_abs: None,
            size_bytes: UBO_RING_BYTES,
            static_head_abs: 0,
            batch_static_min_ref_abs: None,
            static_size_bytes: STATIC_UBO_SLAB_BYTES,
            back_ring_id: 0,
            batch_back_min_ref_abs: None,
            last_consumed_back_end_abs: 0,
            last_published_back_safe_end: 0,
            shared_back: None,
            front_ring_id: 0,
            batch_front_min_ref_abs: None,
            last_consumed_front_end_abs: 0,
            last_published_front_safe_end: 0,
            shared_front: None,
        }
    }

    /// Eagerly creates the persistent UBO ring buffer and publishes its disjoint `gpu-back` and
    /// `gpu-front` regions for direct zero-copy UBO streaming.
    pub(crate) fn init_and_publish_direct(
        &mut self,
        ctx: &VkHeadlessContext,
        align: u64,
        max_ubo_range: u32,
        shared_back: Arc<SharedDirectUboRing>,
        shared_front: Arc<SharedDirectUboRing>,
    ) {
        if self.buffer.is_none() {
            self.ensure_buffer(ctx);
        }
        if let Some(mapped_base) = self.buffer.as_ref().and_then(VkBufferEntry::mapped_ptr) {
            let back_id = shared_back.publish(mapped_base, align, max_ubo_range);
            self.back_ring_id = back_id;
            self.batch_back_min_ref_abs = None;
            self.last_consumed_back_end_abs = 0;
            self.last_published_back_safe_end = BACK_UBO_RING_BYTES;
            self.shared_back = Some(shared_back);

            let front_id = shared_front.publish(mapped_base, align, max_ubo_range);
            self.front_ring_id = front_id;
            self.batch_front_min_ref_abs = None;
            self.last_consumed_front_end_abs = 0;
            self.last_published_front_safe_end = FRONT_UBO_RING_BYTES;
            self.shared_front = Some(shared_front);
        }
    }

    /// Revokes both direct mapped leases before `UboRingBuffer::destroy` unmaps the `VkBufferEntry`.
    pub(crate) fn revoke_direct(&mut self) {
        self.back_ring_id = 0;
        self.front_ring_id = 0;
        if let Some(shared) = self.shared_back.take() {
            shared.revoke();
        }
        if let Some(shared) = self.shared_front.take() {
            shared.revoke();
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn batch_back_min_ref_abs(&self) -> Option<u64> {
        self.batch_back_min_ref_abs
    }

    #[inline]
    #[must_use]
    pub(crate) const fn last_consumed_back_end_abs(&self) -> u64 {
        self.last_consumed_back_end_abs
    }

    #[inline]
    #[must_use]
    pub(crate) const fn batch_front_min_ref_abs(&self) -> Option<u64> {
        self.batch_front_min_ref_abs
    }

    #[inline]
    #[must_use]
    pub(crate) const fn last_consumed_front_end_abs(&self) -> u64 {
        self.last_consumed_front_end_abs
    }

    /// Validates `r_id` against the active `gpu-back` or `gpu-front` direct ring and records the
    /// batch watermark. Returns `false` if `r_id` belongs to a stale/revoked session.
    #[inline]
    pub(crate) fn note_reuse_prestaged(&mut self, r_id: u16, pos_abs: u64, len: u64) -> bool {
        if r_id != 0 && r_id == self.back_ring_id {
            self.batch_back_min_ref_abs = Some(match self.batch_back_min_ref_abs {
                Some(prev) => prev.min(pos_abs),
                None => pos_abs,
            });
            let end = pos_abs.saturating_add(len);
            if end > self.last_consumed_back_end_abs {
                self.last_consumed_back_end_abs = end;
            }
            true
        } else if r_id != 0 && r_id == self.front_ring_id {
            self.batch_front_min_ref_abs = Some(match self.batch_front_min_ref_abs {
                Some(prev) => prev.min(pos_abs),
                None => pos_abs,
            });
            let end = pos_abs.saturating_add(len);
            if end > self.last_consumed_front_end_abs {
                self.last_consumed_front_end_abs = end;
            }
            true
        } else {
            false
        }
    }

    #[inline]
    pub(crate) fn publish_back_safe_end(&mut self, safe_end_abs: u64) {
        if safe_end_abs > self.last_published_back_safe_end
            && let Some(shared) = self.shared_back.as_ref()
        {
            self.last_published_back_safe_end = safe_end_abs;
            shared.publish_safe_end(safe_end_abs);
        }
    }

    #[inline]
    pub(crate) fn publish_front_safe_end(&mut self, safe_end_abs: u64) {
        if safe_end_abs > self.last_published_front_safe_end
            && let Some(shared) = self.shared_front.as_ref()
        {
            self.last_published_front_safe_end = safe_end_abs;
            shared.publish_safe_end(safe_end_abs);
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn vk_buffer(&self) -> vk::Buffer {
        self.buffer
            .as_ref()
            .map_or(vk::Buffer::null(), |b| b.buffer)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn head_abs(&self) -> u64 {
        self.head_abs
    }

    #[inline]
    #[must_use]
    pub(crate) const fn static_head_abs(&self) -> u64 {
        self.static_head_abs
    }

    #[inline]
    #[must_use]
    pub(crate) const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    #[inline]
    #[must_use]
    pub(crate) const fn static_size_bytes(&self) -> u64 {
        self.static_size_bytes
    }

    #[inline]
    #[must_use]
    pub(crate) const fn batch_min_ref_abs(&self) -> Option<u64> {
        self.batch_min_ref_abs
    }

    #[inline]
    #[must_use]
    pub(crate) const fn batch_static_min_ref_abs(&self) -> Option<u64> {
        self.batch_static_min_ref_abs
    }

    #[inline]
    pub(crate) fn note_reuse(&mut self, pos_abs: u64) {
        if (pos_abs & STATIC_UBO_POS_BIT) != 0 {
            self.note_reuse_static(pos_abs & !STATIC_UBO_POS_BIT);
        } else {
            self.note_reuse_dyn(pos_abs);
        }
    }

    #[inline]
    pub(crate) fn note_reuse_dyn(&mut self, pos_abs: u64) {
        self.batch_min_ref_abs = Some(match self.batch_min_ref_abs {
            Some(prev) => prev.min(pos_abs),
            None => pos_abs,
        });
    }

    #[inline]
    pub(crate) fn note_reuse_static(&mut self, static_pos_abs: u64) {
        self.batch_static_min_ref_abs = Some(match self.batch_static_min_ref_abs {
            Some(prev) => prev.min(static_pos_abs),
            None => static_pos_abs,
        });
    }

    #[inline]
    pub(crate) fn take_batch_watermarks(
        &mut self,
    ) -> (Option<u64>, Option<u64>, Option<u64>, Option<u64>) {
        (
            self.batch_min_ref_abs.take(),
            self.batch_static_min_ref_abs.take(),
            self.batch_back_min_ref_abs.take(),
            self.batch_front_min_ref_abs.take(),
        )
    }

    #[cold]
    #[inline(never)]
    fn ensure_buffer(&mut self, ctx: &VkHeadlessContext) {
        let usage = vk::BufferUsageFlags::UNIFORM_BUFFER
            .bitor(vk::BufferUsageFlags::STORAGE_BUFFER)
            .bitor(vk::BufferUsageFlags::TRANSFER_SRC)
            .bitor(vk::BufferUsageFlags::TRANSFER_DST);
        let memory = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        self.buffer = VkBufferEntry::create(ctx, UBO_RING_TOTAL_BYTES, usage, memory, false).ok();
    }

    /// Stages `bytes` into the circular dynamic ring `[STATIC_UBO_SLAB_BYTES, UBO_RING_TOTAL_BYTES)`
    /// if `[aligned_abs, end_abs) <= safe_end_abs` without updating `batch_min_ref_abs`.
    /// Returns `Some((vk_buffer, phys_offset, aligned_abs))`, or `None` to fall back to `UploadArena`.
    #[inline]
    pub(crate) fn stage_ubo_no_reuse(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
        safe_end_abs: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let len = bytes.len() as u64;
        if len == 0 || len > UBO_RING_REUSE_WINDOW {
            return None;
        }
        if self.buffer.is_none() {
            self.ensure_buffer(ctx);
        }
        let buf = self.buffer.as_ref()?;
        let mut aligned_abs = align_up_u64(self.head_abs, align)?;
        let mut ring_off = aligned_abs & UBO_RING_MASK;
        if ring_off.checked_add(len)? > UBO_RING_BYTES {
            aligned_abs = aligned_abs
                .checked_sub(ring_off)?
                .checked_add(UBO_RING_BYTES)?;
            ring_off = 0;
        }
        let end_abs = aligned_abs.checked_add(len)?;
        if end_abs > safe_end_abs {
            return None;
        }
        let phys_off = STATIC_UBO_SLAB_BYTES + ring_off;
        if !buf.write_host_at_fast(phys_off, bytes) {
            return None;
        }
        let vk_buf = buf.buffer;
        self.head_abs = end_abs;
        Some((vk_buf, phys_off, aligned_abs))
    }

    /// Stages a proven long-lived static UBO into `[0, STATIC_UBO_SLAB_BYTES)` of the same
    /// `VkBuffer` if `[aligned_abs, end_abs) <= static_safe_end_abs` without updating watermarks.
    /// Returns `Some((vk_buffer, phys_offset, STATIC_UBO_POS_BIT | aligned_abs))`.
    #[inline]
    pub(crate) fn stage_static_ubo_no_reuse(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
        static_safe_end_abs: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let len = bytes.len() as u64;
        if len == 0 || len > STATIC_UBO_REUSE_WINDOW {
            return None;
        }
        if self.buffer.is_none() {
            self.ensure_buffer(ctx);
        }
        let buf = self.buffer.as_ref()?;
        let mut aligned_abs = align_up_u64(self.static_head_abs, align)?;
        let mut phys_off = aligned_abs & STATIC_UBO_MASK;
        if phys_off.checked_add(len)? > STATIC_UBO_SLAB_BYTES {
            aligned_abs = aligned_abs
                .checked_sub(phys_off)?
                .checked_add(STATIC_UBO_SLAB_BYTES)?;
            phys_off = 0;
        }
        let end_abs = aligned_abs.checked_add(len)?;
        if end_abs > static_safe_end_abs {
            return None;
        }
        if !buf.write_host_at_fast(phys_off, bytes) {
            return None;
        }
        let vk_buf = buf.buffer;
        self.static_head_abs = end_abs;
        Some((vk_buf, phys_off, STATIC_UBO_POS_BIT | aligned_abs))
    }

    /// Stages `bytes` into the circular dynamic ring if `[aligned_abs, end_abs) <= safe_end_abs`.
    /// Returns `Some((vk_buffer, phys_offset, aligned_abs))`, or `None` to fall back to `UploadArena`.
    #[inline]
    pub(crate) fn stage_ubo(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
        safe_end_abs: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let (vk_buf, phys_off, aligned_abs) =
            self.stage_ubo_no_reuse(ctx, bytes, align, safe_end_abs)?;
        self.note_reuse_dyn(aligned_abs);
        Some((vk_buf, phys_off, aligned_abs))
    }

    /// Reserves `len` aligned bytes inside the circular dynamic ring without copying from host
    /// memory (used as GPU `vkCmdCopyBuffer` destination for unaligned resident SSBO-as-UBO views).
    /// Marks `batch_min_ref_abs` so in-flight batch tracking protects the reserved range until the
    /// GPU completes.
    #[inline]
    pub(crate) fn reserve_ubo_space(
        &mut self,
        ctx: &VkHeadlessContext,
        len: u64,
        align: u64,
        safe_end_abs: u64,
    ) -> Option<(vk::Buffer, u64)> {
        if len == 0 || len > UBO_RING_REUSE_WINDOW {
            return None;
        }
        if self.buffer.is_none() {
            self.ensure_buffer(ctx);
        }
        let buf = self.buffer.as_ref()?;
        let mut aligned_abs = align_up_u64(self.head_abs, align)?;
        let mut ring_off = aligned_abs & UBO_RING_MASK;
        if ring_off.checked_add(len)? > UBO_RING_BYTES {
            aligned_abs = aligned_abs
                .checked_sub(ring_off)?
                .checked_add(UBO_RING_BYTES)?;
            ring_off = 0;
        }
        let end_abs = aligned_abs.checked_add(len)?;
        if end_abs > safe_end_abs {
            return None;
        }
        let phys_off = STATIC_UBO_SLAB_BYTES + ring_off;
        let vk_buf = buf.buffer;
        self.head_abs = end_abs;
        self.note_reuse_dyn(aligned_abs);
        Some((vk_buf, phys_off))
    }

    /// Stages a promoted static UBO into the static circular slab if headroom permits.
    #[inline]
    pub(crate) fn stage_static_ubo(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
        static_safe_end_abs: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let (vk_buf, phys_off, tagged_abs) =
            self.stage_static_ubo_no_reuse(ctx, bytes, align, static_safe_end_abs)?;
        self.note_reuse_static(tagged_abs & !STATIC_UBO_POS_BIT);
        Some((vk_buf, phys_off, tagged_abs))
    }

    pub(crate) fn destroy(mut self, ctx: &VkHeadlessContext) {
        self.revoke_direct();
        if let Some(buf) = self.buffer {
            buf.destroy(ctx);
        }
    }
}

struct Piece {
    buffer: VkBufferEntry,
    used: u64,
    idle_batches: u32,
}

impl Piece {
    fn place(&self, len: u64, align: u64) -> Option<u64> {
        let at = align_up_u64(self.used, align)?;
        (at.checked_add(len)? <= self.buffer.size_bytes).then_some(at)
    }

    const fn room(&self) -> u64 {
        self.buffer.size_bytes.saturating_sub(self.used)
    }
}

pub(crate) struct UploadArena {
    pieces: Vec<Piece>,
    /// The piece that is tried first.
    current: usize,
    piece_bytes: u64,
    max_bytes: u64,
}

impl Default for UploadArena {
    fn default() -> Self {
        Self::new(PIECE_BYTES, MAX_BYTES)
    }
}

impl UploadArena {
    const fn new(piece_bytes: u64, max_bytes: u64) -> Self {
        Self {
            pieces: Vec::new(),
            current: 0,
            piece_bytes,
            max_bytes,
        }
    }

    /// The size of a new piece for `len` bytes, if the arena may grow by it.
    fn next_piece(&self, len: u64) -> Option<u64> {
        let size = len.max(1).checked_next_multiple_of(self.piece_bytes)?;
        let held = (self.pieces.iter()).fold(0, |sum: u64, piece| {
            sum.saturating_add(piece.buffer.size_bytes)
        });
        (held.checked_add(size)? <= self.max_bytes).then_some(size)
    }

    /// Whether [`Self::stage`] takes `len` more bytes of this batch.
    pub(crate) fn has_room(&self, len: u64, align: u64) -> bool {
        self.pieces.iter().any(|p| p.place(len, align).is_some()) || self.next_piece(len).is_some()
    }

    /// Copies `bytes` where the GPU can read them until the batch ends. `None` when the arena is
    /// full, or the host has no memory left for it.
    pub(crate) fn stage(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
    ) -> Option<(vk::Buffer, u64)> {
        let len = u64::try_from(bytes.len()).ok()?;
        let fits = |piece: &Piece| piece.place(len, align).is_some();
        let index = if self.pieces.get(self.current).is_some_and(fits) {
            self.current
        } else if let Some(other) = self.pieces.iter().position(fits) {
            other
        } else {
            let buffer = create_buffer(ctx, self.next_piece(len)?)?;
            self.pieces.push(Piece {
                buffer,
                used: 0,
                idle_batches: 0,
            });
            self.pieces.len().checked_sub(1)?
        };
        let piece = self.pieces.get_mut(index)?;
        let at = piece.place(len, align)?;
        piece.buffer.write_host_at(at, bytes).ok()?;
        piece.used = at.checked_add(len)?;
        let (buffer, room) = (piece.buffer.buffer, piece.room());
        // A large upload may leave less in its new piece than there is in the one before.
        if self
            .pieces
            .get(self.current)
            .is_none_or(|p| p.room() < room)
        {
            self.current = index;
        }
        Some((buffer, at))
    }

    /// Reserves `len` aligned bytes in the batch arena without writing from the host (used as a
    /// GPU `vkCmdCopyBuffer` destination when the persistent UBO ring cannot reserve space).
    pub(crate) fn reserve(
        &mut self,
        ctx: &VkHeadlessContext,
        len: u64,
        align: u64,
    ) -> Option<(vk::Buffer, u64)> {
        let fits = |piece: &Piece| piece.place(len, align).is_some();
        let index = if self.pieces.get(self.current).is_some_and(fits) {
            self.current
        } else if let Some(other) = self.pieces.iter().position(fits) {
            other
        } else {
            let buffer = create_buffer(ctx, self.next_piece(len)?)?;
            self.pieces.push(Piece {
                buffer,
                used: 0,
                idle_batches: 0,
            });
            self.pieces.len().checked_sub(1)?
        };
        let piece = self.pieces.get_mut(index)?;
        let at = piece.place(len, align)?;
        piece.used = at.checked_add(len)?;
        let (buffer, room) = (piece.buffer.buffer, piece.room());
        if self
            .pieces
            .get(self.current)
            .is_none_or(|p| p.room() < room)
        {
            self.current = index;
        }
        Some((buffer, at))
    }

    /// Starts over, and gives back the pieces that no batch needed for a while. The GPU has
    /// finished whatever reads the arena.
    pub(crate) fn reset(&mut self, ctx: &VkHeadlessContext) {
        self.current = 0;
        let mut kept: usize = 0;
        for mut piece in std::mem::take(&mut self.pieces) {
            piece.idle_batches = if piece.used == 0 {
                piece.idle_batches.saturating_add(1)
            } else {
                0
            };
            piece.used = 0;
            if kept > 0 && piece.idle_batches >= IDLE_BATCHES {
                piece.buffer.destroy(ctx);
            } else {
                kept = kept.saturating_add(1);
                self.pieces.push(piece);
            }
        }
    }

    /// Gives everything back. The GPU has finished whatever reads the arena.
    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        for piece in self.pieces {
            piece.buffer.destroy(ctx);
        }
    }
}

fn create_buffer(ctx: &VkHeadlessContext, size: u64) -> Option<VkBufferEntry> {
    let usage = vk::BufferUsageFlags::TRANSFER_SRC
        .bitor(vk::BufferUsageFlags::TRANSFER_DST)
        .bitor(vk::BufferUsageFlags::VERTEX_BUFFER)
        .bitor(vk::BufferUsageFlags::INDEX_BUFFER)
        .bitor(vk::BufferUsageFlags::UNIFORM_BUFFER)
        .bitor(vk::BufferUsageFlags::STORAGE_BUFFER)
        .bitor(vk::BufferUsageFlags::INDIRECT_BUFFER);
    let memory = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
    VkBufferEntry::create(ctx, size, usage, memory, false).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VkHeadlessConfig;

    fn val_ctx() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap()
    }

    fn sizes(arena: &UploadArena) -> Vec<u64> {
        (arena.pieces.iter()).map(|p| p.buffer.size_bytes).collect()
    }

    #[test]
    fn an_arena_grows_by_pieces_up_to_its_limit() {
        let ctx = val_ctx();
        let mut arena = UploadArena::new(256, 1024);
        assert!(arena.has_room(1024, 16) && !arena.has_room(1025, 16));
        assert_eq!(arena.stage(&ctx, &[0; 1025], 16), None);
        assert_eq!(sizes(&arena), []);

        let (first, at) = arena.stage(&ctx, &[1; 13], 16).unwrap();
        assert_eq!((sizes(&arena), at), (vec![256], 0));
        assert_eq!(arena.stage(&ctx, &[2; 100], 64), Some((first, 64)));
        // What does not fit goes to a piece of its own, as long as it needs.
        let (large, at) = arena.stage(&ctx, &[3; 500], 16).unwrap();
        assert_eq!((sizes(&arena), at), (vec![256, 512], 0));
        assert_ne!(first, large);
        // The first one has more room, and it still serves.
        assert_eq!(arena.stage(&ctx, &[4; 80], 16), Some((first, 176)));
        assert_eq!(arena.stage(&ctx, &[5; 8], 4), Some((large, 500)));

        // The last piece reaches the limit.
        assert!(arena.has_room(256, 16) && !arena.has_room(257, 16));
        let (last, _) = arena.stage(&ctx, &[6; 200], 16).unwrap();
        assert_eq!(sizes(&arena), [256, 512, 256]);
        assert_eq!(arena.current, 2, "the one with most room is tried first");
        assert_eq!(arena.stage(&ctx, &[7; 64], 16), None);
        assert!(!arena.has_room(64, 16) && arena.has_room(48, 16));
        assert_eq!(arena.stage(&ctx, &[7; 48], 16), Some((last, 208)));

        let mut bytes = Vec::new();
        arena.pieces[0]
            .buffer
            .read_host_into(256, &mut bytes)
            .unwrap();
        assert_eq!(bytes[..13], [1; 13]);
        assert_eq!(bytes[64..164], [2; 100]);
        assert_eq!(bytes[176..], [4; 80]);
        arena.destroy(&ctx);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn an_arena_gives_back_what_no_batch_needs_anymore() {
        let ctx = val_ctx();
        let mut arena = UploadArena::new(256, 1024);
        arena.stage(&ctx, &[1; 700], 16).unwrap();
        arena.stage(&ctx, &[1; 200], 16).unwrap();
        arena.reset(&ctx);
        assert_eq!(sizes(&arena), [768, 256]);
        // A batch that needs both starts the count again.
        for batch in 1..=IDLE_BATCHES + 10 {
            assert_eq!(sizes(&arena), [768, 256], "{batch}");
            assert_eq!(arena.stage(&ctx, &[2; 16], 16).unwrap().1, 0);
            if batch == 10 {
                arena.stage(&ctx, &[2; 752], 16).unwrap();
                arena.stage(&ctx, &[2; 16], 16).unwrap();
            }
            arena.reset(&ctx);
        }
        assert_eq!(sizes(&arena), [768]);
        for _ in 0..=IDLE_BATCHES {
            arena.reset(&ctx);
        }
        assert_eq!(sizes(&arena), [768], "one stays ready");
        arena.destroy(&ctx);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }
}
