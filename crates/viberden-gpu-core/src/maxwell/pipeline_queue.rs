//! Bounded `GPUFront -> GPUBack` batching queue, position-based wait progress, and allocation
//! return channel (`P16`).
//!
//! Pure Layer 1 (`#![forbid(unsafe_code)]`): owns zero Vulkan or HOS dependencies so the exact
//! same queue, barrier, and recycling primitives run both in deterministic Layer 1 contract tests
//! and in the 3-stage `viberden-gpu-front || viberden-gpu-back || viberden-vk-worker` runtime.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex};

use viberden_types::{ChannelHandle, GpuVAddr};

use super::dma::{DmaOperandLayout, I2mLayout};
use super::list_indirect::ListEntryProbe;
use super::queued_releases::{InQueue, QueuedReleases};
use super::{
    AcquireCheck, BackDrawBase, BackDrawDelta, BackOp, BackOpSink, ConstantsMemory,
    ConstantsShared, ConstantsTracker, Fermi2dEngine, GpuExecError, InlineCbufBatch,
    MaxwellComputeEngine, ParkedAcquire, SemaphoreAcquireOp,
};

/// Default maximum [`BackOp`]s buffered on `GPUFront` before publishing a batch to `GPUBack`.
pub const DEFAULT_FRONT_BATCH_LIMIT: usize = 128;

/// Recycled allocation returned non-blockingly from `GPUBack` back to `GPUFront`.
#[derive(Debug)]
pub enum BackReturnItem {
    /// Cleared `Vec<BackOp>` batch container retaining capacity.
    OpBatch(Vec<BackOp>),
    /// Cleared [`BackDrawBase`] allocation retaining inner state/Vec/ahead capacities.
    DrawBase(Box<BackDrawBase>),
    /// Cleared [`BackDrawDelta`] allocation retaining inner `Vec` capacities.
    DrawDelta(Box<BackDrawDelta>),
    /// Cleared [`InlineCbufBatch`] allocation retaining `runs`/`bytes` capacities.
    CbufBatch(Box<InlineCbufBatch>),
    /// Cleared [`ConstantsAhead`] allocation retaining `found` capacity.
    ConstantsAhead(Box<super::ConstantsAhead>),
}

/// Diagnostic counters recorded by [`QueuedBackOpSink`] for front-end batching and waits.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct QueuedFrontDiag {
    /// Number of non-empty [`BackOp`] batches sent to `GPUBack`.
    pub batches_sent: u64,
    /// Total [`BackOp`]s emitted into the queue.
    pub ops_enqueued: u64,
    /// Number of GPFIFO `sync` pushbuffer reads that had to wait for `GPUBack`.
    pub sync_pb_waits: u64,
    /// Number of 3D macro memory reads that waited for `GPUBack`.
    pub macro_read_waits: u64,
    /// Number of Puller semaphore acquires that waited for `GPUBack`.
    pub acquire_waits: u64,
    /// Those of `acquire_waits` for which a release in the queue leaves another value.
    pub acquire_waits_other_value: u64,
    /// Those of `acquire_waits` for which the queue leaves a value that is not known.
    pub acquire_waits_unknown_value: u64,
    /// Acquires that a release still in the queue met.
    pub acquires_met_in_queue: u64,
    /// Acquires that the word in memory met while the queue was not empty.
    pub acquires_met_in_memory: u64,
    /// Acquires that left their channel parked without a wait for the queue.
    pub acquires_parked_at_once: u64,
    /// Cumulative nanoseconds spent waiting for `GPUBack` progress or batch sends (when timed).
    pub wait_ns: u64,
    /// The part of `wait_ns` that macros and semaphores waited.
    pub macro_wait_ns: u64,
    pub acquire_wait_ns: u64,
    /// Front-side QMD release tracking outcomes (noted vs miss reasons).
    pub qmd_noted: u64,
    pub qmd_miss_macro: u64,
    pub qmd_miss_read: u64,
    pub qmd_miss_sched: u64,
    pub qmd_miss_sched_err: u64,
    pub qmd_first_err: Option<&'static str>,
    pub qmd_rd_dma: u64,
    pub qmd_rd_inl: u64,
    pub qmd_rd_phys: u64,
    pub qmd_rd_mem: u64,
    pub qmd_miss_other: u64,
    pub qmd_state_invalidated: u64,
}

impl QueuedFrontDiag {
    /// Accumulates counters from `other` into `self` with saturating addition.
    pub fn merge_from(&mut self, other: &Self) {
        self.batches_sent = self.batches_sent.saturating_add(other.batches_sent);
        self.ops_enqueued = self.ops_enqueued.saturating_add(other.ops_enqueued);
        self.sync_pb_waits = self.sync_pb_waits.saturating_add(other.sync_pb_waits);
        self.macro_read_waits = self.macro_read_waits.saturating_add(other.macro_read_waits);
        self.acquire_waits = self.acquire_waits.saturating_add(other.acquire_waits);
        self.acquire_waits_other_value = self
            .acquire_waits_other_value
            .saturating_add(other.acquire_waits_other_value);
        self.acquire_waits_unknown_value = self
            .acquire_waits_unknown_value
            .saturating_add(other.acquire_waits_unknown_value);
        self.acquires_met_in_queue = self
            .acquires_met_in_queue
            .saturating_add(other.acquires_met_in_queue);
        self.acquires_met_in_memory = self
            .acquires_met_in_memory
            .saturating_add(other.acquires_met_in_memory);
        self.acquires_parked_at_once = self
            .acquires_parked_at_once
            .saturating_add(other.acquires_parked_at_once);
        self.wait_ns = self.wait_ns.saturating_add(other.wait_ns);
        self.macro_wait_ns = self.macro_wait_ns.saturating_add(other.macro_wait_ns);
        self.acquire_wait_ns = self.acquire_wait_ns.saturating_add(other.acquire_wait_ns);
        self.qmd_noted = self.qmd_noted.saturating_add(other.qmd_noted);
        self.qmd_miss_macro = self.qmd_miss_macro.saturating_add(other.qmd_miss_macro);
        self.qmd_miss_read = self.qmd_miss_read.saturating_add(other.qmd_miss_read);
        self.qmd_miss_sched = self.qmd_miss_sched.saturating_add(other.qmd_miss_sched);
        self.qmd_miss_sched_err = self
            .qmd_miss_sched_err
            .saturating_add(other.qmd_miss_sched_err);
        if self.qmd_first_err.is_none() {
            self.qmd_first_err = other.qmd_first_err;
        }
        self.qmd_rd_dma = self.qmd_rd_dma.saturating_add(other.qmd_rd_dma);
        self.qmd_rd_inl = self.qmd_rd_inl.saturating_add(other.qmd_rd_inl);
        self.qmd_rd_phys = self.qmd_rd_phys.saturating_add(other.qmd_rd_phys);
        self.qmd_rd_mem = self.qmd_rd_mem.saturating_add(other.qmd_rd_mem);
        self.qmd_miss_other = self.qmd_miss_other.saturating_add(other.qmd_miss_other);
        self.qmd_state_invalidated = self
            .qmd_state_invalidated
            .saturating_add(other.qmd_state_invalidated);
    }
}

/// Shared monotonic completion progress published by `GPUBack` and waited on by `GPUFront`.
///
/// Uses a lock-free fast path (`consumed_seq >= target_seq`, and nobody waits for a sequence that
/// was reached) with a Dekker-ordered `SeqCst` handshake so `advance_to` never locks before it is
/// far enough for somebody and `wait_for` can never miss a wakeup or hang after
/// `mark_disconnected`.
#[derive(Debug)]
pub struct BackStageProgress {
    consumed_seq: AtomicU64,
    /// The lowest sequence that somebody waits for, [`NOBODY_WAITS`] without one.
    wanted_seq: AtomicU64,
    /// The lowest sequence that the front wants a message about, [`NOBODY_WAITS`] without one.
    told_seq: AtomicU64,
    disconnected: AtomicBool,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
}

const NOBODY_WAITS: u64 = u64::MAX;

impl Default for BackStageProgress {
    fn default() -> Self {
        Self::new()
    }
}

impl BackStageProgress {
    /// Creates a fresh progress tracker starting at sequence `0`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            consumed_seq: AtomicU64::new(0),
            wanted_seq: AtomicU64::new(NOBODY_WAITS),
            told_seq: AtomicU64::new(NOBODY_WAITS),
            disconnected: AtomicBool::new(false),
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    /// Returns the highest [`BackOp`] sequence number completely consumed by `GPUBack`.
    #[inline]
    #[must_use]
    pub fn consumed_seq(&self) -> u64 {
        self.consumed_seq.load(Ordering::Acquire)
    }

    /// Returns `true` after `GPUBack` has disconnected or shut down.
    #[inline]
    #[must_use]
    pub fn is_disconnected(&self) -> bool {
        self.disconnected.load(Ordering::Acquire)
    }

    /// Advances `consumed_seq` monotonically to at least `seq` and wakes a `GPUFront` thread that
    /// waits for no more than that. Returns whether there was one.
    #[inline]
    pub fn advance_to(&self, seq: u64) -> bool {
        let consumed = self.consumed_seq.fetch_max(seq, Ordering::SeqCst).max(seq);
        let is_wanted = self.wanted_seq.load(Ordering::SeqCst) <= consumed;
        if is_wanted {
            let _guard = self
                .wait_mu
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            // Whoever waits for more says so again.
            self.wanted_seq.store(NOBODY_WAITS, Ordering::SeqCst);
            self.wait_cv.notify_all();
        }
        is_wanted
    }

    /// Whether the back got to `seq`. If not, [`Self::take_told`] says so once it did.
    pub fn is_reached_or_tell(&self, seq: u64) -> bool {
        if self.consumed_seq() >= seq {
            return true;
        }
        let _ = self.told_seq.fetch_min(seq, Ordering::SeqCst);
        // The back may have got there before it could see who asks.
        self.consumed_seq.load(Ordering::SeqCst) >= seq
    }

    /// Whether the back got to what the front asked for in [`Self::is_reached_or_tell`], once for
    /// all that was asked so far: whoever wants to know of more asks again when it is told.
    pub fn take_told(&self) -> bool {
        let mut told = self.told_seq.load(Ordering::SeqCst);
        while told <= self.consumed_seq.load(Ordering::SeqCst) {
            match (self.told_seq).compare_exchange(
                told,
                NOBODY_WAITS,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return true,
                Err(now) => told = now,
            }
        }
        false
    }

    /// Marks `GPUBack` as disconnected and wakes every waiter immediately so `GPUFront` returns an
    /// explicit error instead of hanging.
    pub fn mark_disconnected(&self) {
        self.disconnected.store(true, Ordering::SeqCst);
        let _guard = self
            .wait_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        self.wait_cv.notify_all();
    }

    /// Blocks until `consumed_seq >= target_seq`, returning `Err` immediately if `GPUBack`
    /// disconnects before reaching `target_seq`.
    pub fn wait_for(&self, target_seq: u64) -> Result<(), GpuExecError> {
        const WAIT_SPIN_ITERS: usize = 512;
        if target_seq == 0 || self.consumed_seq.load(Ordering::Acquire) >= target_seq {
            return Ok(());
        }
        let _traced = viberden_frame_trace::span(viberden_frame_trace::Kind::WaitStage, target_seq);
        for _ in 0..WAIT_SPIN_ITERS {
            std::hint::spin_loop();
            if self.consumed_seq.load(Ordering::Acquire) >= target_seq {
                return Ok(());
            }
            if self.disconnected.load(Ordering::Acquire) {
                return Err(GpuExecError::InvalidSurface("gpu_back_stage_disconnected"));
            }
        }
        if self.disconnected.load(Ordering::Acquire) {
            return Err(GpuExecError::InvalidSurface("gpu_back_stage_disconnected"));
        }
        let mut guard = self
            .wait_mu
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let is_reached = || self.consumed_seq.load(Ordering::SeqCst) >= target_seq;
        let res = loop {
            // Whoever is there already wants nothing more. The second look is for a batch that
            // ended before it could see who waits for it.
            if is_reached() {
                break Ok(());
            }
            self.wanted_seq.fetch_min(target_seq, Ordering::SeqCst);
            if is_reached() {
                break Ok(());
            }
            if self.disconnected.load(Ordering::SeqCst) {
                break Err(GpuExecError::InvalidSurface("gpu_back_stage_disconnected"));
            }
            guard = self
                .wait_cv
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        };
        drop(guard);
        res
    }
}

/// What the front stage reads memory for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrontRead {
    /// Words of a command list.
    Commands,
    /// Words that a macro asks for.
    Macro,
    /// The word of a semaphore.
    Semaphore,
}

impl FrontRead {
    /// Name for the log.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Commands => "commands",
            Self::Macro => "macro",
            Self::Semaphore => "semaphore",
        }
    }
}

/// Transport and read-only coherent guest-memory bridge used by [`QueuedBackOpSink`].
///
/// Enforces the `GPUFront` ownership boundary: `GPUFront` may publish [`BackOp`] batches, wait for
/// `GPUBack` to reach a sequence number, request `GPUBack` to land dirty GPU ranges or read
/// syncpoint shim state, and read guest RAM — it never writes guest RAM or lands surfaces itself.
pub trait FrontReadBridge: ConstantsMemory {
    /// Sends a non-empty batch of [`BackOp`]s ending at `end_seq` to `GPUBack`.
    fn send_batch(&mut self, ops: Vec<BackOp>, end_seq: u64) -> Result<(), GpuExecError>;

    /// Returns the currently known `GPUBack` consumed sequence without blocking.
    fn back_consumed_seq(&self) -> u64;

    /// Highest sequence number already executed by `GPUBack` (`DataStage`).
    fn data_consumed_seq(&self) -> u64 {
        self.back_consumed_seq()
    }

    /// Blocks until `GPUBack` has consumed at least `target_seq` (or errors on disconnect).
    fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError>;

    /// Blocks until `GPUBack` (`DataStage`) has consumed at least `target_seq` without waiting on
    /// downstream `ImageStage`.
    fn wait_for_data_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
        self.wait_for_back_seq(target_seq)
    }

    /// Reads `dst.len()` bytes starting at `gpu_va`. The caller has waited for `GPUBack` to
    /// consume every op that these bytes may depend on.
    ///
    /// Implementations must:
    /// 1. Route syncpoint shim reads to `GPUBack` (after flushing/waiting all prior ops).
    /// 2. Check `DirtySurfaceIndex`/`DirtySsboIndex` (complete up to those ops); on overlap,
    ///    request `GPUBack` to land those ranges rather than landing on `GPUFront`.
    /// 3. Read guest RAM and revalidate `invalidation_epoch`, retrying on concurrent unmap/remap.
    fn read_gpu_coherent(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
        by: FrontRead,
    ) -> Result<(), GpuExecError>;

    /// Asks `GPUBack` what it decided about the last [`BackOp::RenderCondition`] it was sent.
    fn read_render_condition(&mut self) -> Result<bool, GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "render_condition_read",
        })
    }

    /// If `gpu_va` targets this address space's Host1x syncpoint shim, returns
    /// `(syncpoint_id, global_published_value)` lock-free without contacting `GPUBack`.
    /// Returns `None` for normal guest memory addresses or when published syncpoints are absent.
    fn try_read_syncpoint_shim_published(&self, _gpu_va: GpuVAddr) -> Option<(u32, u32)> {
        None
    }

    /// Non-blockingly polls one recycled allocation returned by `GPUBack`.
    fn try_recv_recycled(&mut self) -> Option<BackReturnItem> {
        None
    }

    /// Bulk-drains recycled allocations from `GPUBack` into `pools` without blocking.
    /// Defaults to polling [`Self::try_recv_recycled`] one item at a time.
    fn drain_recycled_into(&mut self, pools: &mut FrontRecyclePools) {
        while let Some(item) = self.try_recv_recycled() {
            pools.push_return_item(item);
        }
    }

    /// Non-blockingly reads clean guest memory at `gpu_va` into `dst` without contacting `GPUBack`
    /// or landing dirty GPU buffers/surfaces. Returns `false` if any dirty surface/SSBO overlaps
    /// the range, if the address targets a syncpoint shim, or if translation misses the fast path.
    fn try_read_gpu_clean_nonblocking(&mut self, _gpu_va: GpuVAddr, _dst: &mut [u8]) -> bool {
        false
    }

    /// Non-blockingly resolves `[gpu_va, gpu_va + len)` to physical `(paddr, len)` segments.
    /// Returns `false` if unmapped or unavailable (caller falls back to `last_dma_write_seq`).
    fn try_resolve_gpu_phys_nonblocking(
        &mut self,
        _gpu_va: GpuVAddr,
        _len: u64,
        _out: &mut Vec<(u64, u64)>,
    ) -> bool {
        false
    }

    /// Address space that `gpu_va`s are in. Channels with the same one share their semaphores.
    fn address_space_id(&self) -> u64 {
        0
    }

    /// Whether somebody runs a parked channel again as soon as a release meets its acquire.
    fn resumes_released_channels(&self) -> bool {
        false
    }

    /// SL-5: probes whether `[gpu_va, gpu_va + byte_len)` is contiguously mapped (`Some(dirty_now)`)
    /// or unmapped / non-contiguous / unsupported (`None`).
    fn probe_list_entry_nonblocking(&mut self, _gpu_va: GpuVAddr, _byte_len: u64) -> Option<bool> {
        None
    }

    /// SL-5: asks `GPUBack` / Vulkan worker to download raw 3-word payloads for `slots`.
    fn read_list_slots(
        &mut self,
        _slots: &[u32],
        _out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        Err(GpuExecError::UnsupportedOp {
            op: "list_indirect_read_slots",
        })
    }
}

/// 2048-slot × 256-byte direct-mapped `max_seq` filter (16 KiB, L1-resident) replacing a
/// per-piece `HashMap<u64, u64>` for `QueuedWrites::record_inline_run` (eliminates millions of
/// `HashMap::insert` calls on `gpu-front` with conservative max-seq semantics on collision).
#[derive(Debug)]
struct InlinePieceMaxSeq(Box<[u64; 2048]>);

impl Default for InlinePieceMaxSeq {
    fn default() -> Self {
        Self(Box::new([0; 2048]))
    }
}

/// Fixed 1024-slot ring buffer of exact inline-write VA intervals `(va_start, va_end_excl, op_seq)`
/// in non-decreasing `op_seq` order: O(1) push with zero heap growth or `Vec::drain` memmoves
/// while eliminating false stalls from 2048-slot `InlinePieceMaxSeq` hash collisions.
#[derive(Debug)]
struct InlineVaRing(Box<[(u64, u64, u64); 1024]>);

impl Default for InlineVaRing {
    fn default() -> Self {
        Self(Box::new([(0, 0, 0); 1024]))
    }
}

/// 512-slot × 128 KiB physical-block `max_seq` filter (4 KiB, L1-resident) fronting
/// `QueuedWrites::dma_phys_intervals` so disjoint pushbuffer/QMD reads reject in O(1) without
/// scanning the interval list.
#[derive(Debug)]
struct DmaBlockMaxSeq(Box<[u64; 512]>);

impl Default for DmaBlockMaxSeq {
    fn default() -> Self {
        Self(Box::new([0; 512]))
    }
}

/// What the queue writes into one address space, for reads of commands and of what dispatches are
/// described by. Kept from one submit to the next.
#[derive(Debug, Default)]
struct QueuedWrites {
    initialized: bool,
    last_as_id: u64,
    last_unknown_mem_write_seq: u64,
    last_unknown_sem_write_seq: u64,
    last_dma_write_seq: u64,
    last_dma_write_kind: u8,
    /// Upper-bound `op_seq` per 256-byte VA piece bucket (direct-mapped O(1) rejection filter).
    inline_pieces: InlinePieceMaxSeq,
    /// Ring buffer of exact inline-write VA intervals `(va_start, va_end_excl, op_seq)`.
    inline_va_ring: InlineVaRing,
    /// Monotonic count of entries pushed into `inline_va_ring` since the last `reset_for`.
    inline_va_head: u64,
    inline_runs_overflow_seq: u64,
    /// Coalesced page-aligned physical intervals `(p0, p1_inclusive, op_seq)` of queued DMA/I2M
    /// and image-stage writes in monotonically non-decreasing `op_seq` order.
    /// Replaces per-4KiB-page `HashMap` expansion so large clears/draws/I2Ms record in O(1).
    dma_phys_intervals: Vec<(u64, u64, u64)>,
    /// Per-128 KiB physical block upper-bound `op_seq` for O(1) negative rejection in
    /// `latest_dma_phys_overlap_seq`.
    dma_block_max_seq: DmaBlockMaxSeq,
    /// Highest `op_seq` of a range exceeding `DMA_WIDE_BLOCK_LIMIT` blocks (bypasses block filter).
    dma_wide_max_seq: u64,
    /// Highest `op_seq` currently recorded in `dma_phys_intervals`.
    dma_phys_max_seq: u64,
    /// Reusable scratch buffer for non-blocking physical range translation.
    phys_scratch: Vec<(u64, u64)>,
}

/// Spreads a piece's number over the table: the numbers are addresses, close to each other.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct PieceHasher(u64);

impl std::hash::Hasher for PieceHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn write_u64(&mut self, value: u64) {
        let mixed = (self.0 ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = mixed ^ (mixed >> 29);
    }
}

impl QueuedWrites {
    const PIECE_SHIFT: u32 = 8;
    /// A write of more pieces than this is kept as one that every read waits for.
    const MAX_PIECES_OF_A_WRITE: u64 = 4096;
    /// Fixed power-of-two capacity of `inline_va_ring`.
    const INLINE_VA_RING_CAP: u64 = 1024;
    const INLINE_VA_RING_MASK: u64 = Self::INLINE_VA_RING_CAP - 1;

    /// Maximum tracked DMA/I2M physical intervals before pruning/fallback.
    const MAX_DMA_PHYS_INTERVALS: usize = 4096;
    /// Physical block size for the L1-hot O(1) rejection filter (128 KiB).
    const DMA_BLOCK_SHIFT: u32 = 17;
    /// Maximum 128 KiB blocks marked per range (16 MiB) before bumping `dma_wide_max_seq`.
    const DMA_WIDE_BLOCK_LIMIT: u64 = 128;

    #[inline(always)]
    fn inline_piece_slot(piece: u64) -> usize {
        usize::try_from((piece ^ (piece >> 11)) & 2047).unwrap_or(0)
    }

    #[inline]
    fn dma_block_slot(block: u64) -> usize {
        usize::try_from((block ^ (block >> 9)) & 511).unwrap_or(0)
    }

    fn reset_for(&mut self, as_id: u64, base_seq: u64) {
        self.initialized = true;
        self.last_as_id = as_id;
        self.last_unknown_mem_write_seq = base_seq;
        self.last_unknown_sem_write_seq = base_seq;
        self.last_dma_write_seq = base_seq;
        self.last_dma_write_kind = 0;
        self.inline_pieces.0.fill(base_seq);
        self.inline_va_head = 0;
        self.inline_runs_overflow_seq = base_seq;
        self.dma_phys_intervals.clear();
        self.dma_block_max_seq.0.fill(base_seq);
        self.dma_wide_max_seq = base_seq;
        self.dma_phys_max_seq = base_seq;
    }

    fn pieces(start: u64, len: u64) -> std::ops::RangeInclusive<u64> {
        let last = start.saturating_add(len.saturating_sub(1));
        (start >> Self::PIECE_SHIFT)..=(last >> Self::PIECE_SHIFT)
    }

    fn record_inline_run(&mut self, start: u64, len: u64, op_seq: u64, consumed: u64) {
        if len == 0 {
            return;
        }
        let pieces = Self::pieces(start, len);
        let count = pieces
            .end()
            .saturating_sub(*pieces.start())
            .saturating_add(1);
        if count > Self::MAX_PIECES_OF_A_WRITE {
            self.inline_runs_overflow_seq = self.inline_runs_overflow_seq.max(op_seq);
            return;
        }
        for piece in pieces {
            if let Some(slot) = self.inline_pieces.0.get_mut(Self::inline_piece_slot(piece)) {
                *slot = (*slot).max(op_seq);
            }
        }
        let end = start.saturating_add(len);
        let head = self.inline_va_head;
        if head > 0 {
            let prev_idx = usize::try_from((head - 1) & Self::INLINE_VA_RING_MASK).unwrap_or(0);
            if let Some(last) = self.inline_va_ring.0.get_mut(prev_idx) {
                if last.0 == start && last.1 == end {
                    last.2 = last.2.max(op_seq);
                    return;
                }
                if last.2 == op_seq && start <= last.1 && last.0 <= end {
                    last.0 = last.0.min(start);
                    last.1 = last.1.max(end);
                    return;
                }
            }
        }
        let slot_idx = usize::try_from(head & Self::INLINE_VA_RING_MASK).unwrap_or(0);
        if let Some(slot) = self.inline_va_ring.0.get_mut(slot_idx) {
            if head >= Self::INLINE_VA_RING_CAP && slot.2 > consumed {
                self.inline_runs_overflow_seq = self.inline_runs_overflow_seq.max(slot.2);
            }
            *slot = (start, end, op_seq);
        }
        self.inline_va_head = head.saturating_add(1);
    }

    fn inline_overlaps_unconsumed(&self, start: u64, len: u64, consumed: u64) -> bool {
        if consumed < self.inline_runs_overflow_seq {
            return true;
        }
        if len == 0 {
            return false;
        }
        let bucket_hit = Self::pieces(start, len).any(|piece| {
            self.inline_pieces
                .0
                .get(Self::inline_piece_slot(piece))
                .is_some_and(|&seq| seq > consumed)
        });
        if !bucket_hit {
            return false;
        }
        let end = start.saturating_add(len);
        let mut cur = self.inline_va_head;
        let stop = cur.saturating_sub(Self::INLINE_VA_RING_CAP);
        while cur > stop {
            cur -= 1;
            let idx = usize::try_from(cur & Self::INLINE_VA_RING_MASK).unwrap_or(0);
            let Some(&(is, ie, seq)) = self.inline_va_ring.0.get(idx) else {
                break;
            };
            if seq <= consumed {
                break;
            }
            if start < ie && is < end {
                return true;
            }
        }
        false
    }

    fn record_dma_phys_ranges(&mut self, ranges: &[(u64, u64)], op_seq: u64, consumed: u64) -> bool {
        let mut any = false;
        if self.dma_phys_intervals.len().saturating_add(ranges.len())
            >= Self::MAX_DMA_PHYS_INTERVALS
        {
            let keep_from = self
                .dma_phys_intervals
                .partition_point(|&(_, _, seq)| seq <= consumed);
            if keep_from > 0 {
                let _ = self.dma_phys_intervals.drain(..keep_from);
            }
            if self.dma_phys_intervals.len().saturating_add(ranges.len())
                >= Self::MAX_DMA_PHYS_INTERVALS
            {
                self.dma_phys_intervals.clear();
                return false;
            }
        }
        for &(pa, len) in ranges {
            if len == 0 {
                continue;
            }
            any = true;
            let last_byte = pa.saturating_add(len.saturating_sub(1));
            let b0 = pa >> Self::DMA_BLOCK_SHIFT;
            let b1 = last_byte >> Self::DMA_BLOCK_SHIFT;
            if b1.saturating_sub(b0) < Self::DMA_WIDE_BLOCK_LIMIT {
                for b in b0..=b1 {
                    if let Some(slot) = self.dma_block_max_seq.0.get_mut(Self::dma_block_slot(b)) {
                        *slot = (*slot).max(op_seq);
                    }
                }
            } else {
                self.dma_wide_max_seq = self.dma_wide_max_seq.max(op_seq);
            }
            let p0 = pa >> 12;
            let p1 = last_byte >> 12;
            if let Some(last) = self.dma_phys_intervals.last_mut() {
                if last.0 == p0 && last.1 == p1 {
                    last.2 = last.2.max(op_seq);
                    continue;
                }
                if last.2 == op_seq
                    && p0 <= last.1.saturating_add(1)
                    && last.0 <= p1.saturating_add(1)
                {
                    last.0 = last.0.min(p0);
                    last.1 = last.1.max(p1);
                    continue;
                }
            }
            self.dma_phys_intervals.push((p0, p1, op_seq));
        }
        if any {
            self.dma_phys_max_seq = self.dma_phys_max_seq.max(op_seq);
        }
        true
    }

    fn latest_dma_phys_overlap_seq(&self, ranges: &[(u64, u64)], consumed: u64) -> u64 {
        if consumed >= self.dma_phys_max_seq || self.dma_phys_intervals.is_empty() {
            return 0;
        }
        if consumed >= self.dma_wide_max_seq {
            let mut maybe_hit = false;
            'filter: for &(pa, len) in ranges {
                if len == 0 {
                    continue;
                }
                let last_byte = pa.saturating_add(len.saturating_sub(1));
                let b0 = pa >> Self::DMA_BLOCK_SHIFT;
                let b1 = last_byte >> Self::DMA_BLOCK_SHIFT;
                if b1.saturating_sub(b0) >= Self::DMA_WIDE_BLOCK_LIMIT {
                    maybe_hit = true;
                    break 'filter;
                }
                for b in b0..=b1 {
                    if self
                        .dma_block_max_seq
                        .0
                        .get(Self::dma_block_slot(b))
                        .copied()
                        .unwrap_or(0)
                        > consumed
                    {
                        maybe_hit = true;
                        break 'filter;
                    }
                }
            }
            if !maybe_hit {
                return 0;
            }
        }
        // `dma_phys_intervals` is ordered by monotonically non-decreasing `op_seq`, so scanning
        // in reverse finds the exact maximum overlapping `op_seq` on the very first hit.
        for &(ip0, ip1, seq) in self.dma_phys_intervals.iter().rev() {
            if seq <= consumed {
                break;
            }
            for &(pa, len) in ranges {
                if len == 0 {
                    continue;
                }
                let p0 = pa >> 12;
                let p1 = pa.saturating_add(len.saturating_sub(1)) >> 12;
                if p0 <= ip1 && ip0 <= p1 {
                    return seq;
                }
            }
        }
        0
    }

    fn latest_inline_only_overlap_seq(&self, start: u64, len: u64, consumed: u64) -> u64 {
        if consumed < self.inline_runs_overflow_seq {
            return self.inline_runs_overflow_seq;
        }
        if len == 0 {
            return 0;
        }
        let bucket_max = Self::pieces(start, len)
            .filter_map(|piece| self.inline_pieces.0.get(Self::inline_piece_slot(piece)).copied())
            .max()
            .unwrap_or(0);
        if bucket_max <= consumed {
            return 0;
        }
        let end = start.saturating_add(len);
        let mut cur = self.inline_va_head;
        let stop = cur.saturating_sub(Self::INLINE_VA_RING_CAP);
        while cur > stop {
            cur -= 1;
            let idx = usize::try_from(cur & Self::INLINE_VA_RING_MASK).unwrap_or(0);
            let Some(&(is, ie, seq)) = self.inline_va_ring.0.get(idx) else {
                break;
            };
            if seq <= consumed {
                break;
            }
            if start < ie && is < end {
                return seq;
            }
        }
        0
    }
}

static FRONT_PB_MID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_PART: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_DMA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_INL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_CLEAN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_DMA_K_I2M: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_DMA_K_COPY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_DMA_K_CLEAR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_PB_DMA_K_2D: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FRONT_3F_DIAG: [std::sync::atomic::AtomicU64; 26] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 26];

/// Records timing-gated (`--stats full`) `GPUFront` sub-phase duration/count into slot `0..26`.
#[inline]
pub(crate) fn add_front_3f_diag(slot: usize, delta: u64) {
    if let Some(atom) = FRONT_3F_DIAG.get(slot) {
        atom.fetch_add(delta, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Returns timing-gated `GPUFront` sub-phase counters:
/// `[single_ns, macro_ns, cbuf_ns, reg_ns, drain_ns, comp_ns, oth_ns, ca_ns, rc_ns,
///   single_ops, burst_ops, comp_ops, oth_ops,
///   ca_inl_ns, ca_inl_n, ca_drw_ns, ca_drw_n, ca_l0, ca_rd_chg, ca_rd_same,
///   ca_rd_dsub, ca_rd_ps_ok, ca_rd_st0, gen_burst_ns, gen_burst_n, ca_rd_c1]`.
#[must_use]
pub fn global_front_3f_diag() -> [u64; 26] {
    std::array::from_fn(|i| FRONT_3F_DIAG[i].load(std::sync::atomic::Ordering::Relaxed))
}

#[inline]
fn record_front_pb_dma_kind(kind: u8) {
    use std::sync::atomic::Ordering::Relaxed;
    match kind {
        1 => {
            FRONT_PB_DMA_K_I2M.fetch_add(1, Relaxed);
        }
        2 => {
            FRONT_PB_DMA_K_COPY.fetch_add(1, Relaxed);
        }
        3 => {
            FRONT_PB_DMA_K_CLEAR.fetch_add(1, Relaxed);
        }
        4 => {
            FRONT_PB_DMA_K_2D.fetch_add(1, Relaxed);
        }
        _ => {}
    }
}

/// Returns global `GPUFront` pushbuffer wait-cause counters
/// `[mid_method, partial_wait, dma_full, inl_full, clean_fail, dma_k_i2m, dma_k_copy, dma_k_clear, dma_k_2d]`.
#[must_use]
pub fn global_front_pb_diag() -> [u64; 9] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        FRONT_PB_MID.load(Relaxed),
        FRONT_PB_PART.load(Relaxed),
        FRONT_PB_DMA.load(Relaxed),
        FRONT_PB_INL.load(Relaxed),
        FRONT_PB_CLEAN.load(Relaxed),
        FRONT_PB_DMA_K_I2M.load(Relaxed),
        FRONT_PB_DMA_K_COPY.load(Relaxed),
        FRONT_PB_DMA_K_CLEAR.load(Relaxed),
        FRONT_PB_DMA_K_2D.load(Relaxed),
    ]
}

/// Reusable allocation pools retained on `GPUFront` across submits/channels.
#[derive(Debug, Default)]
pub struct FrontRecyclePools {
    op_batches: Vec<Vec<BackOp>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled base boxes keep inner state/Vec/ahead allocations intact across submits"
    )]
    draw_bases: Vec<Box<BackDrawBase>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled delta boxes keep inner Vec capacities intact across draws"
    )]
    draw_deltas: Vec<Box<BackDrawDelta>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled inline cbuf batches keep runs/bytes capacities intact across draws"
    )]
    cbuf_batches: Vec<Box<InlineCbufBatch>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled ConstantsAhead boxes keep found Vec capacities intact across DrawBases"
    )]
    constants_ahead: Vec<Box<super::ConstantsAhead>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled ComputeMethodRun boxes keep writes Vec capacities warm across bursts"
    )]
    compute_runs: Vec<Box<super::ComputeMethodRun>>,
    writes: QueuedWrites,
    /// What the queue does to semaphores of every address space.
    releases: QueuedReleases,
    /// Per-channel shadow Fermi 2D register banks for exact blit destination tracking on `GPUFront`.
    #[expect(
        clippy::vec_box,
        reason = "shadow Fermi2dEngine is ~2.4 KiB; boxing keeps FrontRecyclePools compact"
    )]
    fermi2d_shadows: Vec<(ChannelHandle, Box<Fermi2dEngine>)>,
    constants: ConstantsTracker,
    /// Advisory front-side hint set when a clean `BackOp::RenderCondition` evaluates to false,
    /// allowing speculative `constants_ahead` lookups to be skipped on conditional draws while
    /// `GPUBack` still evaluates the condition authoritatively.
    front_cond_likely_false: bool,
}

impl FrontRecyclePools {
    const MAX_OP_BATCHES: usize = 256;
    const MAX_DRAW_STATES: usize = 512;
    const MAX_DRAW_DELTAS: usize = 1024;
    const MAX_CBUF_BATCHES: usize = 1024;
    const MAX_CONSTANTS_AHEAD: usize = 512;
    const MAX_COMPUTE_RUNS: usize = 256;

    /// Creates empty pools.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates empty pools of a front that looks up constants for the data stage of `shared`.
    #[must_use]
    pub fn with_constants(shared: std::sync::Arc<ConstantsShared>) -> Self {
        Self {
            constants: ConstantsTracker::new(shared),
            ..Self::default()
        }
    }

    /// Inserts one recycled [`BackReturnItem`] if its pool is below capacity.
    pub fn push_return_item(&mut self, item: BackReturnItem) {
        match item {
            BackReturnItem::OpBatch(mut batch) => {
                if self.op_batches.len() < Self::MAX_OP_BATCHES {
                    batch.clear();
                    self.op_batches.push(batch);
                }
            }
            BackReturnItem::DrawBase(mut base) => {
                if self.draw_bases.len() < Self::MAX_DRAW_STATES {
                    base.clear_for_recycle();
                    self.draw_bases.push(base);
                }
            }
            BackReturnItem::DrawDelta(mut delta) => {
                if self.draw_deltas.len() < Self::MAX_DRAW_DELTAS {
                    delta.clear_for_recycle();
                    self.draw_deltas.push(delta);
                }
            }
            BackReturnItem::CbufBatch(mut batch) => {
                if self.cbuf_batches.len() < Self::MAX_CBUF_BATCHES {
                    batch.clear();
                    self.cbuf_batches.push(batch);
                }
            }
            BackReturnItem::ConstantsAhead(mut ahead) => {
                if self.constants_ahead.len() < Self::MAX_CONSTANTS_AHEAD {
                    if !ahead.found.is_empty() {
                        ahead.found.clear();
                    }
                    self.constants_ahead.push(ahead);
                }
            }
        }
    }

    /// Moves recycled allocations in bulk from shared vectors into local pools up to capacity.
    #[expect(
        clippy::vec_box,
        reason = "recycled boxes keep inner Vec/Box capacities intact across threads"
    )]
    pub fn extend_from_shared(
        &mut self,
        op_batches: &mut Vec<Vec<BackOp>>,
        draw_bases: &mut Vec<Box<BackDrawBase>>,
        draw_deltas: &mut Vec<Box<BackDrawDelta>>,
        cbuf_batches: &mut Vec<Box<InlineCbufBatch>>,
        constants_ahead: &mut Vec<Box<super::ConstantsAhead>>,
        compute_runs: &mut Vec<Box<super::ComputeMethodRun>>,
    ) {
        for mut batch in op_batches.drain(..) {
            if self.op_batches.len() < Self::MAX_OP_BATCHES {
                batch.clear();
                self.op_batches.push(batch);
            }
        }
        for mut base in draw_bases.drain(..) {
            if self.draw_bases.len() < Self::MAX_DRAW_STATES {
                base.clear_for_recycle();
                self.draw_bases.push(base);
            }
        }
        for mut delta in draw_deltas.drain(..) {
            if self.draw_deltas.len() < Self::MAX_DRAW_DELTAS {
                delta.clear_for_recycle();
                self.draw_deltas.push(delta);
            }
        }
        for mut batch in cbuf_batches.drain(..) {
            if self.cbuf_batches.len() < Self::MAX_CBUF_BATCHES {
                batch.clear();
                self.cbuf_batches.push(batch);
            }
        }
        for mut ahead in constants_ahead.drain(..) {
            if self.constants_ahead.len() < Self::MAX_CONSTANTS_AHEAD {
                if !ahead.found.is_empty() {
                    ahead.found.clear();
                }
                self.constants_ahead.push(ahead);
            }
        }
        for mut run in compute_runs.drain(..) {
            if self.compute_runs.len() < Self::MAX_COMPUTE_RUNS {
                run.clear_for_recycle();
                self.compute_runs.push(run);
            }
        }
    }

    /// Drains all currently queued recycled items from `bridge` into local pools without blocking.
    pub fn drain_from_bridge<B: FrontReadBridge>(&mut self, bridge: &mut B) {
        bridge.drain_recycled_into(self);
    }

    /// Whether a release that `GPUBack` has not run yet meets `acquire` in the address space.
    pub fn release_meets(&mut self, space: u64, acquire: &ParkedAcquire, consumed: u64) -> bool {
        let word = (space, acquire.addr.get());
        matches!(
            self.releases.at(word, consumed),
            InQueue::Value(value) if AcquireCheck::of(value, acquire.payload, acquire.op).met
        )
    }

    fn take_op_batch(&mut self, cap: usize) -> Vec<BackOp> {
        self.op_batches
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(cap))
    }

    fn take_draw_base(&mut self) -> Option<Box<BackDrawBase>> {
        self.draw_bases.pop()
    }

    fn take_draw_delta(&mut self) -> Option<Box<BackDrawDelta>> {
        self.draw_deltas.pop()
    }

    fn take_cbuf_batch(&mut self) -> Option<Box<InlineCbufBatch>> {
        self.cbuf_batches.pop()
    }

    fn take_constants_ahead(&mut self) -> Option<Box<super::ConstantsAhead>> {
        self.constants_ahead.pop()
    }
}

/// Queued [`BackOpSink`] connecting `MaxwellFrontExecutor` to an asynchronous `GPUBack` thread.
///
/// Buffers [`BackOp`]s in a recycled `Vec<BackOp>` up to `batch_limit` and guarantees partial-batch
/// publication before every position-based read barrier (`GPFIFO.sync`, macro DMA, semaphore
/// acquire), eliminating circular stalls even on a capacity-1 channel.
pub struct QueuedBackOpSink<'a, B: FrontReadBridge> {
    bridge: &'a mut B,
    pools: &'a mut FrontRecyclePools,
    seq: &'a mut u64,
    /// Address space of the channel.
    space: u64,
    last_flushed_seq: u64,
    last_primer_seq: u64,
    pending_syncpoint_deltas: [(u32, u32); 8],
    pending_syncpoint_deltas_len: usize,
    syncpoint_deltas_overflowed: bool,
    batch_limit: usize,
    pending_ops: Vec<BackOp>,
    /// True when a `BackOp::CpuMemorySync` was pushed and no subsequent cache-using op has run yet.
    cpu_sync_pending: bool,
    timing_enabled: bool,
    diag: QueuedFrontDiag,
}

impl<B: FrontReadBridge> fmt::Debug for QueuedBackOpSink<'_, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QueuedBackOpSink")
            .field("seq", &*self.seq)
            .field("last_flushed_seq", &self.last_flushed_seq)
            .field("batch_limit", &self.batch_limit)
            .field("pending_ops_len", &self.pending_ops.len())
            .field("timing_enabled", &self.timing_enabled)
            .field("diag", &self.diag)
            .finish_non_exhaustive()
    }
}

impl<'a, B: FrontReadBridge> QueuedBackOpSink<'a, B> {
    /// Creates a new queued sink sharing persistent `seq` and `pools` on the `GPUFront` thread.
    pub fn new(
        bridge: &'a mut B,
        pools: &'a mut FrontRecyclePools,
        seq: &'a mut u64,
        batch_limit: usize,
        timing_enabled: bool,
    ) -> Self {
        let cap = batch_limit.max(1);
        let pending_ops = pools.take_op_batch(cap);
        let last_flushed_seq = *seq;
        let as_id = bridge.address_space_id();
        if !pools.writes.initialized || pools.writes.last_as_id != as_id {
            pools.writes.reset_for(as_id, last_flushed_seq);
        }
        pools.front_cond_likely_false = false;
        pools.constants.begin_submit(as_id);
        Self {
            bridge,
            pools,
            seq,
            space: as_id,
            last_flushed_seq,
            last_primer_seq: u64::MAX,
            pending_syncpoint_deltas: [(0, 0); 8],
            pending_syncpoint_deltas_len: 0,
            syncpoint_deltas_overflowed: false,
            batch_limit: cap,
            pending_ops,
            cpu_sync_pending: false,
            timing_enabled,
            diag: QueuedFrontDiag::default(),
        }
    }

    /// Publishes any currently buffered [`BackOp`]s to `GPUBack` immediately.
    pub fn flush_pending(&mut self) -> Result<(), GpuExecError> {
        if self.pending_ops.is_empty() {
            return Ok(());
        }
        self.pools.drain_from_bridge(self.bridge);
        let next_batch = self.pools.take_op_batch(self.batch_limit);
        let batch = std::mem::replace(&mut self.pending_ops, next_batch);
        let end_seq = *self.seq;
        let t0 = self.timing_enabled.then(std::time::Instant::now);
        let res = self.bridge.send_batch(batch, end_seq);
        if let Some(t) = t0 {
            self.diag.wait_ns = self
                .diag
                .wait_ns
                .saturating_add(u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
        }
        res?;
        self.last_flushed_seq = end_seq;
        self.diag.batches_sent = self.diag.batches_sent.saturating_add(1);
        Ok(())
    }

    /// Flushes remaining ops, returns the empty scratch batch to `pools`, and returns diagnostics.
    pub fn finish(mut self) -> Result<QueuedFrontDiag, GpuExecError> {
        self.flush_pending()?;
        let empty = std::mem::take(&mut self.pending_ops);
        if empty.capacity() > 0 && self.pools.op_batches.len() < FrontRecyclePools::MAX_OP_BATCHES {
            self.pools.op_batches.push(empty);
        }
        Ok(self.diag)
    }

    /// Returns diagnostic counters accumulated so far.
    #[must_use]
    pub const fn diag(&self) -> QueuedFrontDiag {
        self.diag
    }

    fn record_syncpoint_increment(&mut self, id: u32) {
        if self.syncpoint_deltas_overflowed {
            return;
        }
        for slot in self
            .pending_syncpoint_deltas
            .get_mut(..self.pending_syncpoint_deltas_len)
            .unwrap_or(&mut [])
        {
            if slot.0 == id {
                slot.1 = slot.1.wrapping_add(1);
                return;
            }
        }
        if let Some(slot) = self
            .pending_syncpoint_deltas
            .get_mut(self.pending_syncpoint_deltas_len)
        {
            *slot = (id, 1);
            self.pending_syncpoint_deltas_len = self.pending_syncpoint_deltas_len.saturating_add(1);
        } else {
            self.syncpoint_deltas_overflowed = true;
        }
    }

    fn pending_syncpoint_delta(&self, id: u32) -> u32 {
        for &(sp_id, delta) in self
            .pending_syncpoint_deltas
            .get(..self.pending_syncpoint_deltas_len)
            .unwrap_or(&[])
        {
            if sp_id == id {
                return delta;
            }
        }
        0
    }

    fn note_release(&mut self, addr: GpuVAddr, payload: Option<u32>, byte_len: u8, seq: u64) {
        let len = u64::from(byte_len);
        // Shorter ones do not have the whole value.
        if len < 4 {
            return self.note_write(addr, len, seq);
        }
        let consumed = self.bridge.back_consumed_seq();
        let word = (self.space, addr.get());
        self.pools
            .releases
            .release(word, len, payload, seq, consumed);
    }

    fn note_write(&mut self, addr: GpuVAddr, len: u64, seq: u64) {
        self.pools
            .releases
            .write((self.space, addr.get()), len, seq);
    }

    /// The same for a write whose bytes commands or a dispatch may be read from.
    fn note_ranged_write(&mut self, addr: GpuVAddr, len: u64, seq: u64) {
        let consumed = self.bridge.back_consumed_seq();
        (self.pools.writes).record_inline_run(addr.get(), len, seq, consumed);
        self.note_write(addr, len, seq);
    }

    /// The same for a copy, clear or upload when its physical pages cannot be tracked.
    fn note_unranged_write_kind(&mut self, seq: u64, kind: u8) {
        let writes = &mut self.pools.writes;
        writes.last_unknown_mem_write_seq = seq;
        writes.last_unknown_sem_write_seq = seq;
        writes.last_dma_write_seq = seq;
        writes.last_dma_write_kind = kind;
    }

    /// Records an image-stage ranged write (such as `CounterReport`) by physical 4 KiB pages
    /// against `back_consumed_seq` without tainting `last_unknown_sem_write_seq` or `inline_pieces`.
    fn note_image_ranged_write(&mut self, dst_va: GpuVAddr, byte_len: u64, op_seq: u64, kind: u8) {
        self.note_write(dst_va, byte_len, op_seq);
        if byte_len == 0 {
            return;
        }
        let mut scratch = std::mem::take(&mut self.pools.writes.phys_scratch);
        let resolved = self
            .bridge
            .try_resolve_gpu_phys_nonblocking(dst_va, byte_len, &mut scratch);
        let consumed = self.bridge.back_consumed_seq();
        let recorded = resolved
            && self
                .pools
                .writes
                .record_dma_phys_ranges(&scratch, op_seq, consumed);
        self.pools.writes.phys_scratch = scratch;
        if !recorded {
            self.pools.writes.last_dma_write_seq = op_seq;
            self.pools.writes.last_dma_write_kind = kind;
        }
    }

    /// Records a DMA/I2M write to `[dst_va, dst_va + byte_len)` by physical 4 KiB pages when
    /// non-blocking physical translation succeeds, falling back to `last_dma_write_seq` and
    /// `last_unknown_sem_write_seq` only when physical tracking fails or overflows.
    fn note_dma_ranged_write(&mut self, dst_va: GpuVAddr, byte_len: u64, op_seq: u64, kind: u8) {
        self.pools.writes.last_unknown_mem_write_seq = op_seq;
        self.note_write(dst_va, byte_len, op_seq);
        if byte_len == 0 {
            return;
        }
        let mut scratch = std::mem::take(&mut self.pools.writes.phys_scratch);
        let resolved = self
            .bridge
            .try_resolve_gpu_phys_nonblocking(dst_va, byte_len, &mut scratch);
        let consumed = self.bridge.back_consumed_seq();
        let recorded = resolved
            && self
                .pools
                .writes
                .record_dma_phys_ranges(&scratch, op_seq, consumed);
        self.pools.writes.phys_scratch = scratch;
        if !recorded {
            self.pools.writes.last_dma_write_seq = op_seq;
            self.pools.writes.last_dma_write_kind = kind;
            self.pools.writes.last_unknown_sem_write_seq = op_seq;
        }
    }

    fn dma_phys_overlap_seq(
        &mut self,
        gpu_va: GpuVAddr,
        len: u64,
        consumed: u64,
        fallback_seq: u64,
    ) -> u64 {
        if consumed >= self.pools.writes.dma_phys_max_seq || len == 0 {
            return 0;
        }
        let mut scratch = std::mem::take(&mut self.pools.writes.phys_scratch);
        let ok = self
            .bridge
            .try_resolve_gpu_phys_nonblocking(gpu_va, len, &mut scratch);
        let seq = if ok {
            self.pools
                .writes
                .latest_dma_phys_overlap_seq(&scratch, consumed)
        } else {
            fallback_seq
        };
        self.pools.writes.phys_scratch = scratch;
        seq
    }

    fn try_read_clean_nonblocking_inner(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
        record_qmd_diag: bool,
    ) -> bool {
        let consumed = self.bridge.back_consumed_seq();
        let data_consumed = self.bridge.data_consumed_seq();
        let len_u64 = u64::try_from(dst.len()).unwrap_or(u64::MAX);
        {
            let writes = &self.pools.writes;
            if consumed < writes.last_dma_write_seq {
                if record_qmd_diag {
                    self.diag.qmd_rd_dma = self.diag.qmd_rd_dma.saturating_add(1);
                }
                return false;
            }
            if writes.inline_overlaps_unconsumed(gpu_va.get(), len_u64, data_consumed) {
                if record_qmd_diag {
                    self.diag.qmd_rd_inl = self.diag.qmd_rd_inl.saturating_add(1);
                }
                return false;
            }
        }
        if self.dma_phys_overlap_seq(gpu_va, len_u64, consumed, u64::MAX) > consumed {
            if record_qmd_diag {
                self.diag.qmd_rd_phys = self.diag.qmd_rd_phys.saturating_add(1);
            }
            return false;
        }
        let ok = self.bridge.try_read_gpu_clean_nonblocking(gpu_va, dst);
        if !ok && record_qmd_diag {
            self.diag.qmd_rd_mem = self.diag.qmd_rd_mem.saturating_add(1);
        }
        ok
    }

    /// What the word at `addr` holds when the queue is over, if that is known without a wait.
    fn word_after_queue(&mut self, addr: GpuVAddr) -> Option<u32> {
        let consumed = self.bridge.back_consumed_seq();
        let data_consumed = self.bridge.data_consumed_seq();
        let word = (self.space, addr.get());
        let unknown_until = self
            .pools
            .writes
            .last_unknown_sem_write_seq
            .max(self.dma_phys_overlap_seq(addr, 4, consumed, u64::MAX));
        match self.pools.releases.at(word, consumed) {
            InQueue::Value(value) => {
                let is_last = self.pools.releases.last_write(word) > Some(unknown_until);
                is_last.then_some(value)
            }
            InQueue::Unknown => None,
            InQueue::Nothing => {
                if consumed < unknown_until
                    || (self.pools.writes).inline_overlaps_unconsumed(addr.get(), 4, data_consumed)
                {
                    return None;
                }
                let mut raw = [0_u8; 4];
                (self.bridge.try_read_gpu_clean_nonblocking(addr, &mut raw))
                    .then(|| u32::from_le_bytes(raw))
            }
        }
    }

    /// Keeps what the operation does to words that acquires wait for. No acquire is ordered after
    /// what draws, dispatches, clears and blits write; the releases of dispatches come from
    /// [`BackOpSink::note_dispatch_release`].
    fn track_pushed_op(&mut self, op: &BackOp, op_seq: u64) {
        match op {
            BackOp::SyncpointIncrement { id } => {
                self.record_syncpoint_increment(*id);
            }
            BackOp::Barrier3d { .. }
            | BackOp::RenderCondition { .. }
            | BackOp::SemaphoreReportAcquire { .. }
            | BackOp::ZPassCounter { .. }
            | BackOp::SnapshotListWords { .. }
            | BackOp::ReleaseListSlot { .. }
            | BackOp::PatchComputeListState(_)
            | BackOp::CpuMemorySync => {}
            BackOp::SemaphoreRelease {
                addr,
                payload,
                byte_len,
            }
            | BackOp::SemaphoreReportRelease {
                addr,
                payload,
                byte_len,
            } => self.note_release(*addr, Some(*payload), *byte_len, op_seq),
            BackOp::DmaQueryReport(report) => {
                let len_u8 = u8::try_from(report.byte_len.get()).unwrap_or(0);
                self.note_release(report.addr, Some(report.payload), len_u8, op_seq);
            }
            BackOp::InlineCbufBatch(batch) => {
                for &(va, _, run_len) in &batch.runs {
                    self.note_ranged_write(GpuVAddr::new(va), run_len as u64, op_seq);
                }
            }
            BackOp::CounterReport { addr, byte_len, .. } => {
                self.note_image_ranged_write(*addr, u64::from(*byte_len), op_seq, 4);
            }
            BackOp::LandListWords { dst_va, count, .. } => {
                self.note_ranged_write(*dst_va, u64::from(*count).saturating_mul(4), op_seq);
            }
            BackOp::DrawBase(_) | BackOp::DrawDelta(_) | BackOp::ClearSurface { .. } => {
                self.pools.writes.last_unknown_mem_write_seq = op_seq;
            }
            BackOp::I2mUpload { upload, .. } => match upload.layout {
                I2mLayout::Linear {
                    pitch,
                    line_length,
                    line_count,
                } => {
                    let span = if line_count == 0 {
                        0
                    } else if line_count == 1 {
                        u64::from(line_length)
                    } else {
                        u64::from(pitch)
                            .saturating_mul(u64::from(line_count.saturating_sub(1)))
                            .saturating_add(u64::from(line_length))
                    };
                    self.note_dma_ranged_write(upload.dst_va, span, op_seq, 1);
                }
                I2mLayout::BlockLinear { .. } => {
                    self.note_unranged_write_kind(op_seq, 1);
                    self.note_write(upload.dst_va, upload.bytes.len() as u64, op_seq);
                }
            },
            BackOp::DmaCopy { copy, .. } => {
                if !matches!(copy.dst_layout, DmaOperandLayout::Pitch2D { pitch } if pitch < 0) {
                    self.note_dma_ranged_write(copy.dst_va, copy.dst_byte_len.get(), op_seq, 2);
                } else {
                    self.note_unranged_write_kind(op_seq, 2);
                    self.note_write(copy.dst_va, copy.dst_byte_len.get(), op_seq);
                }
            }
            BackOp::DmaClear { clear, .. } => {
                if !matches!(clear.dst_layout, DmaOperandLayout::Pitch2D { pitch } if pitch < 0) {
                    self.note_dma_ranged_write(clear.dst_va, clear.byte_len.get(), op_seq, 3);
                } else {
                    self.note_unranged_write_kind(op_seq, 3);
                    self.note_write(clear.dst_va, clear.byte_len.get(), op_seq);
                }
            }
            BackOp::Fermi2dMethod {
                channel, dispatch, ..
            } => {
                let dst_range = if let Some((_, shadow)) = self
                    .pools
                    .fermi2d_shadows
                    .iter_mut()
                    .find(|(ch, _)| *ch == *channel)
                {
                    shadow.track_method_dst_range(dispatch.method, dispatch.argument)
                } else if self.pools.fermi2d_shadows.len() < 32 {
                    let mut shadow = Box::new(Fermi2dEngine::new());
                    let r = shadow.track_method_dst_range(dispatch.method, dispatch.argument);
                    self.pools.fermi2d_shadows.push((*channel, shadow));
                    r
                } else {
                    None
                };
                if Fermi2dEngine::method_triggers_blit(dispatch.method) {
                    if let Some(range) = dst_range {
                        self.note_dma_ranged_write(range.gpu_va(), range.len().get(), op_seq, 4);
                    } else {
                        self.note_unranged_write_kind(op_seq, 4);
                    }
                }
            }
            BackOp::ComputeMethod { dispatch, .. } => {
                if MaxwellComputeEngine::method_may_write_memory(*dispatch) {
                    self.pools.writes.last_unknown_mem_write_seq = op_seq;
                }
            }
            // Methods join only in the queue.
            BackOp::ComputeMethods(_) => self.pools.writes.last_unknown_mem_write_seq = op_seq,
        }
    }

    fn wait_until(&mut self, target_seq: u64, by: FrontRead) -> Result<(), GpuExecError> {
        if target_seq == 0 || self.bridge.back_consumed_seq() >= target_seq {
            return Ok(());
        }
        let t0 = self.timing_enabled.then(std::time::Instant::now);
        let res = self.bridge.wait_for_back_seq(target_seq);
        if let Some(t) = t0 {
            let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            let diag = &mut self.diag;
            diag.wait_ns = diag.wait_ns.saturating_add(ns);
            let part = match by {
                FrontRead::Commands => return res,
                FrontRead::Macro => &mut diag.macro_wait_ns,
                FrontRead::Semaphore => &mut diag.acquire_wait_ns,
            };
            *part = part.saturating_add(ns);
        }
        res
    }
}

impl<B: FrontReadBridge> BackOpSink for QueuedBackOpSink<'_, B> {
    fn push_op(&mut self, mut op: BackOp) -> Result<u64, GpuExecError> {
        if matches!(op, BackOp::CpuMemorySync) {
            self.pools.constants.note_guest_may_have_written();
            if self.cpu_sync_pending {
                return Ok(*self.seq);
            }
            self.cpu_sync_pending = true;
        } else {
            self.cpu_sync_pending = false;
            // Only `ComputeMethod` can coalesce into the previous op: gating before `join` avoids
            // moving ~160-byte `BackOp` values into and back out of `join` on 30M+ non-compute ops.
            if let BackOp::ComputeMethod { dispatch, .. } = &op {
                let may_write = MaxwellComputeEngine::method_may_write_memory(*dispatch);
                if let Some(last) = self.pending_ops.last_mut() {
                    match last.join_pooled(op, &mut self.pools.compute_runs) {
                        Ok(()) => {
                            if may_write {
                                self.pools.writes.last_unknown_mem_write_seq = *self.seq;
                            }
                            return Ok(*self.seq);
                        }
                        Err(returned) => op = returned,
                    }
                }
            }
        }
        *self.seq = self.seq.saturating_add(1);
        let op_seq = *self.seq;
        self.track_pushed_op(&op, op_seq);
        if let BackOp::RenderCondition { addr, test } = &op {
            let t_rc = self.timing_enabled.then(std::time::Instant::now);
            let len = test.byte_len();
            let mut raw = [0_u8; super::render_condition::RENDER_REPORT_BYTES];
            let likely_false = if len > 0
                && len <= raw.len()
                && let Some(dst) = raw.get_mut(..len)
            {
                let consumed = self.bridge.back_consumed_seq();
                !self
                    .pools
                    .writes
                    .inline_overlaps_unconsumed(addr.get(), len as u64, consumed)
                    && self.bridge.try_read_gpu_clean_nonblocking(*addr, dst)
                    && !test.paints(&raw)
            } else {
                false
            };
            self.pools.front_cond_likely_false = likely_false;
            if let Some(t) = t_rc {
                add_front_3f_diag(8, u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX));
            }
        }
        let skip_cond_lookup = self.pools.front_cond_likely_false;
        let t_ca = self.timing_enabled.then(std::time::Instant::now);
        let constants = &mut self.pools.constants;
        let mut ca_kind = 0_u8;
        match &mut op {
            BackOp::InlineCbufBatch(batch) => {
                constants.note_inline(batch, op_seq, self.bridge);
                ca_kind = 1;
            }
            BackOp::DrawBase(base) => {
                constants.for_base_with_skip(base, base.conditional && skip_cond_lookup, self.bridge);
                ca_kind = 2;
            }
            BackOp::DrawDelta(delta) => {
                constants.for_delta_with_skip(
                    delta,
                    delta.conditional && skip_cond_lookup,
                    self.bridge,
                );
                ca_kind = 2;
            }
            _ => {}
        }
        if ca_kind != 0 && let Some(t) = t_ca {
            let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            add_front_3f_diag(7, ns);
            if ca_kind == 1 {
                add_front_3f_diag(13, ns);
                add_front_3f_diag(14, 1);
            } else {
                add_front_3f_diag(15, ns);
                add_front_3f_diag(16, 1);
            }
        }
        self.pending_ops.push(op);
        self.diag.ops_enqueued = self.diag.ops_enqueued.saturating_add(1);
        // One-shot adaptive primer batch: when `GPUBack` has drained everything published so far,
        // flush ONE small primer batch (up to 4 ops) to wake `GPUBack` immediately, then coalesce
        // a full `batch_limit` batch even if `GPUBack` finishes the primer quickly (preventing
        // back-to-back micro-batch ping-pong on lightweight register streams). Check the local
        // queue length and `last_primer_seq` BEFORE reading the cross-thread `back_consumed_seq`
        // atomic to avoid constant cache-line bouncing on `GPUFront`.
        let pending_len = self.pending_ops.len();
        if pending_len >= self.batch_limit {
            self.flush_pending()?;
            // Bounded lead cap against `DataStage` only (never draining downstream `ImageStage`):
            // keeps `DataStage` continuously fed (>= 384 ops buffered) while preventing runaway
            // multi-thousand-op front lead from inflating `constants_ahead.compared`/`order_unknown`.
            const MAX_FRONT_LEAD: u64 = 512;
            const TARGET_FRONT_LEAD: u64 = 384;
            let data_consumed = self.bridge.data_consumed_seq();
            if op_seq.saturating_sub(data_consumed) > MAX_FRONT_LEAD {
                let target = op_seq.saturating_sub(TARGET_FRONT_LEAD);
                self.bridge.wait_for_data_seq(target)?;
            }
        } else if self.last_flushed_seq != self.last_primer_seq
            && pending_len >= (self.batch_limit / 16).clamp(1, 4)
            && self.bridge.back_consumed_seq() >= self.last_flushed_seq
        {
            self.flush_pending()?;
            self.last_primer_seq = self.last_flushed_seq;
        }
        Ok(op_seq)
    }

    fn push_compute_plain_burst(
        &mut self,
        subchannel: u8,
        class: viberden_hw_spec::maxwell::MaxwellEngineClass,
        mode: viberden_hw_spec::maxwell::SubmissionMode,
        method: u16,
        incremented_once: bool,
        words: &[u32],
        is_last_call_flag: bool,
        turing_gob_swap: bool,
        may_write: bool,
    ) -> Result<u64, GpuExecError> {
        use viberden_hw_spec::maxwell::SubmissionMode;
        if words.is_empty() {
            return Ok(*self.seq);
        }
        self.cpu_sync_pending = false;
        let mut cur_method = method;
        let mut inc_once = incremented_once;
        let mut idx = 0_usize;
        let advance = |m: &mut u16, io: &mut bool| match mode {
            SubmissionMode::Increasing | SubmissionMode::IncreasingOld => {
                *m = m.wrapping_add(1);
            }
            SubmissionMode::IncreasingOnce => {
                if !*io {
                    *m = m.wrapping_add(1);
                    *io = true;
                }
            }
            SubmissionMode::NonIncreasing
            | SubmissionMode::NonIncreasingOld
            | SubmissionMode::Inline => {}
        };

        // First try appending into an already-queued tail `BackOp::ComputeMethods` run.
        if let Some(BackOp::ComputeMethods(run)) = self.pending_ops.last_mut()
            && run.matches_header(subchannel, class, turing_gob_swap)
        {
            let take = run.remaining_cap().min(words.len());
            if take > 0
                && let Some(slice) = words.get(..take)
            {
                for &w in slice {
                    run.push_write(cur_method, w);
                    advance(&mut cur_method, &mut inc_once);
                }
                idx = take;
                if may_write {
                    self.pools.writes.last_unknown_mem_write_seq = *self.seq;
                }
            }
        }

        while idx < words.len() {
            let chunk = (words.len().saturating_sub(idx)).min(super::ComputeMethodRun::MAX_WRITES);
            let Some(&first_arg) = words.get(idx) else {
                break;
            };
            let first = super::EngineMethodDispatch {
                subchannel,
                class,
                method: cur_method,
                argument: first_arg,
                is_last_call: is_last_call_flag,
            };
            let mut run = super::ComputeMethodRun::take_or_new(
                &mut self.pools.compute_runs,
                first,
                turing_gob_swap,
                chunk,
            );
            if let Some(slice) = words.get(idx..idx.saturating_add(chunk)) {
                for &w in slice {
                    run.push_write(cur_method, w);
                    advance(&mut cur_method, &mut inc_once);
                }
            }
            idx = idx.saturating_add(chunk);
            *self.seq = self.seq.saturating_add(1);
            let op_seq = *self.seq;
            self.pools.writes.last_unknown_mem_write_seq = op_seq;
            self.pending_ops.push(BackOp::ComputeMethods(run));
            self.diag.ops_enqueued = self.diag.ops_enqueued.saturating_add(1);
            let pending_len = self.pending_ops.len();
            if pending_len >= self.batch_limit {
                self.flush_pending()?;
                const MAX_FRONT_LEAD: u64 = 512;
                const TARGET_FRONT_LEAD: u64 = 384;
                let data_consumed = self.bridge.data_consumed_seq();
                if op_seq.saturating_sub(data_consumed) > MAX_FRONT_LEAD {
                    let target = op_seq.saturating_sub(TARGET_FRONT_LEAD);
                    self.bridge.wait_for_data_seq(target)?;
                }
            } else if self.last_flushed_seq != self.last_primer_seq
                && pending_len >= (self.batch_limit / 16).clamp(1, 4)
                && self.bridge.back_consumed_seq() >= self.last_flushed_seq
            {
                self.flush_pending()?;
                self.last_primer_seq = self.last_flushed_seq;
            }
        }
        Ok(*self.seq)
    }

    #[inline]
    fn current_seq(&self) -> u64 {
        *self.seq
    }

    fn take_recycled_draw_base(&mut self) -> Option<Box<BackDrawBase>> {
        if let Some(base) = self.pools.take_draw_base() {
            return Some(base);
        }
        self.pools.drain_from_bridge(self.bridge);
        self.pools.take_draw_base()
    }

    fn take_recycled_draw_delta(&mut self) -> Option<Box<BackDrawDelta>> {
        if let Some(delta) = self.pools.take_draw_delta() {
            return Some(delta);
        }
        self.pools.drain_from_bridge(self.bridge);
        self.pools.take_draw_delta()
    }

    fn take_recycled_cbuf_batch(&mut self) -> Option<Box<InlineCbufBatch>> {
        if let Some(batch) = self.pools.take_cbuf_batch() {
            return Some(batch);
        }
        self.pools.drain_from_bridge(self.bridge);
        self.pools.take_cbuf_batch()
    }

    fn take_recycled_constants_ahead(&mut self) -> Option<Box<super::ConstantsAhead>> {
        if let Some(ahead) = self.pools.take_constants_ahead() {
            return Some(ahead);
        }
        self.pools.drain_from_bridge(self.bridge);
        self.pools.take_constants_ahead()
    }

    fn read_pushbuffer(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
        wait_seq: u64,
    ) -> Result<(), GpuExecError> {
        if wait_seq > 0 {
            if wait_seq > self.last_flushed_seq {
                self.flush_pending()?;
            }
            if self.bridge.back_consumed_seq() < wait_seq {
                self.diag.sync_pb_waits = self.diag.sync_pb_waits.saturating_add(1);
                self.wait_until(wait_seq, FrontRead::Commands)?;
            }
        }
        self.bridge
            .read_gpu_coherent(gpu_va, dst, FrontRead::Commands)
    }

    fn read_pushbuffer_entry(
        &mut self,
        gpu_va: GpuVAddr,
        dst: &mut [u8],
        wait_seq: u64,
        between_methods: bool,
    ) -> Result<(), GpuExecError> {
        use std::sync::atomic::Ordering::Relaxed;
        // Between-methods GPFIFO entries (`puller.in_method() == false`) are CPU-written command
        // lists unless an unconsumed inline/I2M/DMA write overlaps or a GPU producer owns the
        // backing page. Mid-method entries (GPU-written indirect arguments) always wait on
        // `wait_seq` so `GPUBack` lands the producer before `GPUFront` reads the arguments.
        if wait_seq > 0 && between_methods {
            if self.try_read_clean_nonblocking_inner(gpu_va, dst, false) {
                return Ok(());
            }
            let consumed = self.bridge.back_consumed_seq();
            let data_consumed = self.bridge.data_consumed_seq();
            let len_u64 = u64::try_from(dst.len()).unwrap_or(u64::MAX);
            let dma_seq = self.pools.writes.last_dma_write_seq;
            let dma_kind = self.pools.writes.last_dma_write_kind;
            let inl_seq = self
                .pools
                .writes
                .latest_inline_only_overlap_seq(gpu_va.get(), len_u64, data_consumed);
            let phys_seq = self.dma_phys_overlap_seq(gpu_va, len_u64, consumed, wait_seq);
            let inl_wait = if data_consumed < inl_seq { inl_seq } else { 0 };
            let needed = dma_seq.max(inl_wait).max(phys_seq).min(wait_seq);
            if consumed < needed && needed < wait_seq {
                if consumed < dma_seq {
                    record_front_pb_dma_kind(dma_kind);
                }
                if needed > self.last_flushed_seq {
                    self.flush_pending()?;
                }
                self.wait_until(needed, FrontRead::Commands)?;
                FRONT_PB_PART.fetch_add(1, Relaxed);
                if self.try_read_clean_nonblocking_inner(gpu_va, dst, false) {
                    return Ok(());
                }
            }
            let consumed_after = self.bridge.back_consumed_seq();
            let data_consumed_after = self.bridge.data_consumed_seq();
            if consumed_after < wait_seq {
                if consumed_after < dma_seq {
                    record_front_pb_dma_kind(dma_kind);
                    FRONT_PB_DMA.fetch_add(1, Relaxed);
                } else if data_consumed_after < inl_seq {
                    FRONT_PB_INL.fetch_add(1, Relaxed);
                } else {
                    FRONT_PB_CLEAN.fetch_add(1, Relaxed);
                }
            }
        } else if wait_seq > 0 && !between_methods && self.bridge.back_consumed_seq() < wait_seq {
            FRONT_PB_MID.fetch_add(1, Relaxed);
        }
        self.read_pushbuffer(gpu_va, dst, wait_seq)
    }

    fn read_macro(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        self.flush_pending()?;
        let target = *self.seq;
        if target > 0 {
            self.diag.macro_read_waits = self.diag.macro_read_waits.saturating_add(1);
            self.wait_until(target, FrontRead::Macro)?;
        }
        self.bridge.read_gpu_coherent(gpu_va, dst, FrontRead::Macro)
    }

    fn defers_render_conditions(&self) -> bool {
        true
    }

    fn render_condition(&mut self) -> Result<bool, GpuExecError> {
        self.flush_pending()?;
        self.diag.macro_read_waits = self.diag.macro_read_waits.saturating_add(1);
        let t0 = self.timing_enabled.then(std::time::Instant::now);
        let paints = self.bridge.read_render_condition();
        if let Some(t) = t0 {
            let ns = u64::try_from(t.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.diag.wait_ns = self.diag.wait_ns.saturating_add(ns);
            self.diag.macro_wait_ns = self.diag.macro_wait_ns.saturating_add(ns);
        }
        paints
    }

    fn read_acquire_u32(
        &mut self,
        gpu_va: GpuVAddr,
        watch: &dyn Fn(),
    ) -> Result<u32, GpuExecError> {
        self.flush_pending()?;
        let target = *self.seq;
        if target > 0 {
            self.diag.acquire_waits = self.diag.acquire_waits.saturating_add(1);
            self.wait_until(target, FrontRead::Semaphore)?;
        }
        watch();
        let mut raw = [0_u8; 4];
        self.bridge
            .read_gpu_coherent(gpu_va, &mut raw, FrontRead::Semaphore)?;
        Ok(u32::from_le_bytes(raw))
    }

    fn check_acquire(
        &mut self,
        gpu_va: GpuVAddr,
        payload: u32,
        op: SemaphoreAcquireOp,
        watch: &dyn Fn(),
    ) -> Result<AcquireCheck, GpuExecError> {
        // Fast path 1: Host1x syncpoint shim `Gequal`. Syncpoints are strictly monotonically
        // non-decreasing, so `global_published + local_submit_increments` is a sound lower bound
        // on the shim value at this point in the stream (zero GPUBack stall or shim round-trip).
        if let Some((sp_id, published)) = self.bridge.try_read_syncpoint_shim_published(gpu_va) {
            if op == SemaphoreAcquireOp::Gequal && !self.syncpoint_deltas_overflowed {
                let est = published.wrapping_add(self.pending_syncpoint_delta(sp_id));
                let check = AcquireCheck::of(est, payload, op);
                if check.met {
                    self.pools.constants.note_guest_may_have_written();
                    return Ok(check);
                }
            }
            let word = self.read_acquire_u32(gpu_va, watch)?;
            return Ok(AcquireCheck::of(word, payload, op));
        }

        let consumed = self.bridge.back_consumed_seq();
        let word = (self.space, gpu_va.get());
        match self.pools.releases.at(word, consumed) {
            InQueue::Value(value) => {
                let check = AcquireCheck::of(value, payload, op);
                if check.met {
                    self.diag.acquires_met_in_queue =
                        self.diag.acquires_met_in_queue.saturating_add(1);
                    return Ok(check);
                }
                self.diag.acquire_waits_other_value =
                    self.diag.acquire_waits_other_value.saturating_add(1);
            }
            InQueue::Unknown => {
                self.diag.acquire_waits_unknown_value =
                    self.diag.acquire_waits_unknown_value.saturating_add(1);
            }
            InQueue::Nothing => {
                watch();
                let mut raw = [0_u8; 4];
                self.bridge
                    .read_gpu_coherent(gpu_va, &mut raw, FrontRead::Semaphore)?;
                let check = AcquireCheck::of(u32::from_le_bytes(raw), payload, op);
                let is_over = consumed >= *self.seq;
                if check.met && !is_over {
                    self.diag.acquires_met_in_memory =
                        self.diag.acquires_met_in_memory.saturating_add(1);
                }
                if check.met || is_over {
                    if check.met {
                        let _ = self.push_op(BackOp::CpuMemorySync)?;
                    }
                    return Ok(check);
                }
                // The queue has no release of the front's own to this word. Another channel may have
                // one that comes only after this wait, or a dispatch in the queue.
                if self.bridge.resumes_released_channels() {
                    self.diag.acquires_parked_at_once =
                        self.diag.acquires_parked_at_once.saturating_add(1);
                    return Ok(check);
                }
            }
        }
        let word = self.read_acquire_u32(gpu_va, watch)?;
        let check = AcquireCheck::of(word, payload, op);
        if check.met {
            let _ = self.push_op(BackOp::CpuMemorySync)?;
        }
        Ok(check)
    }

    fn back_consumed_seq(&self) -> u64 {
        self.bridge.back_consumed_seq()
    }

    fn data_consumed_seq(&self) -> u64 {
        self.bridge.data_consumed_seq()
    }

    fn try_read_qmd_nonblocking(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> bool {
        self.try_read_clean_nonblocking_inner(gpu_va, dst, true)
    }

    fn record_front_write_range(&mut self, addr: GpuVAddr, len: u64, op_seq: u64) {
        self.note_ranged_write(addr, len, op_seq);
    }

    fn latest_inline_overlap_seq(&mut self, addr: GpuVAddr, len: u64) -> u64 {
        let consumed = self.bridge.back_consumed_seq();
        let data_consumed = self.bridge.data_consumed_seq();
        if consumed < self.pools.writes.last_dma_write_seq {
            return u64::MAX;
        }
        let inl_seq = self
            .pools
            .writes
            .latest_inline_only_overlap_seq(addr.get(), len, data_consumed);
        let dma_seq = self.dma_phys_overlap_seq(addr, len, consumed, u64::MAX);
        inl_seq.max(dma_seq)
    }

    fn has_write_after_seq(&mut self, addr: GpuVAddr, len: u64, seq: u64) -> bool {
        let consumed = self.bridge.back_consumed_seq();
        let data_consumed = self.bridge.data_consumed_seq();
        if consumed < self.pools.writes.last_dma_write_seq {
            return true;
        }
        if self
            .pools
            .writes
            .latest_inline_only_overlap_seq(addr.get(), len, data_consumed)
            > seq
        {
            return true;
        }
        if seq >= self.pools.writes.dma_phys_max_seq {
            return false;
        }
        self.dma_phys_overlap_seq(addr, len, consumed, u64::MAX) > seq
    }

    fn note_dispatch_release(&mut self, addr: GpuVAddr, payload: u32, is_added: bool, op_seq: u64) {
        let value = if is_added {
            (self.word_after_queue(addr)).map(|before| before.wrapping_add(payload))
        } else {
            Some(payload)
        };
        self.note_release(addr, value, 4, op_seq);
    }

    fn finish_compute_release_tracking(&mut self, op_seq: u64, all_releases_noted: bool) {
        if !all_releases_noted {
            let writes = &mut self.pools.writes;
            writes.last_unknown_sem_write_seq = writes.last_unknown_sem_write_seq.max(op_seq);
        }
    }

    fn note_qmd_diag(&mut self, kind: u8) {
        match kind {
            0 => self.diag.qmd_noted = self.diag.qmd_noted.saturating_add(1),
            1 => self.diag.qmd_miss_macro = self.diag.qmd_miss_macro.saturating_add(1),
            2 => self.diag.qmd_miss_read = self.diag.qmd_miss_read.saturating_add(1),
            3 => self.diag.qmd_miss_sched = self.diag.qmd_miss_sched.saturating_add(1),
            5 => {
                self.diag.qmd_state_invalidated = self.diag.qmd_state_invalidated.saturating_add(1);
            }
            6 => {
                self.diag.qmd_miss_sched = self.diag.qmd_miss_sched.saturating_add(1);
                self.diag.qmd_miss_sched_err = self.diag.qmd_miss_sched_err.saturating_add(1);
            }
            _ => self.diag.qmd_miss_other = self.diag.qmd_miss_other.saturating_add(1),
        }
    }

    fn note_qmd_sched_err(&mut self, err: &'static str) {
        if self.diag.qmd_first_err.is_none() {
            self.diag.qmd_first_err = Some(err);
        }
    }

    fn probe_list_entry(
        &mut self,
        gpu_va: GpuVAddr,
        byte_len: u64,
        wait_seq: u64,
    ) -> ListEntryProbe {
        let Some(dirty_now) = self.bridge.probe_list_entry_nonblocking(gpu_va, byte_len) else {
            return ListEntryProbe::Fallback;
        };
        if dirty_now {
            return ListEntryProbe::CarryCandidate;
        }
        let consumed = self.bridge.back_consumed_seq();
        let writes = &self.pools.writes;
        if (wait_seq > 0 && consumed < wait_seq)
            || consumed < writes.last_unknown_mem_write_seq
            || consumed < writes.last_dma_write_seq
            || writes.inline_overlaps_unconsumed(gpu_va.get(), byte_len, consumed)
        {
            ListEntryProbe::CarryCandidate
        } else {
            ListEntryProbe::Clean
        }
    }

    fn read_list_slots(
        &mut self,
        slots: &[u32],
        out_words: &mut [u32],
    ) -> Result<(), GpuExecError> {
        self.flush_pending()?;
        let target = *self.seq;
        if target > 0 {
            self.wait_until(target, FrontRead::Macro)?;
        }
        self.bridge.read_list_slots(slots, out_words)
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::type_complexity,
    reason = "deterministic Layer 1 P16 contract tests"
)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::mpsc::{self, Receiver, SyncSender};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use viberden_hw_spec::maxwell::{
        GpfifoEntry, MaxwellEngineClass, MethodHeader, SubmissionMode, ampere_compute_reg, dma_reg,
        puller_method,
    };
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WordCount, WorkSeq};

    use super::{
        BackReturnItem, BackStageProgress, FrontRead, FrontReadBridge, FrontRecyclePools,
        QueuedBackOpSink,
    };
    use crate::maxwell::{
        BackDrawKind, BackOp, BackOpSink, ConstantsMemory, FailClosed3dSink, GpuExecError,
        GpuExecLimits, GpuMemoryBus, GpuMemoryReader, KeplerComputeDispatchSnapshot,
        KeplerComputeSink, LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER,
        LOAD_MME_START_ADDRESS_RAM, LOAD_MME_START_ADDRESS_RAM_POINTER, Maxwell3dClearSnapshot,
        Maxwell3dDrawSink, Maxwell3dDrawSnapshot, MaxwellBackExecutor, MaxwellChannelExecutor,
        MaxwellFrontExecutor, NativeQmdScheduler, RenderTest, SubmitStats, TuringMmeSharedContext,
        maxwell_compute_reg, maxwell3d_reg,
    };

    /// Shared mock guest RAM with optional GPU VA physical-alias mapping and simulated dirty
    /// GPU range tracking (verifying `GPUFront` never lands dirty ranges itself).
    #[derive(Default)]
    struct SharedTestRam {
        phys: BTreeMap<u64, u8>,
        /// Optional `(va_start, va_len, phys_start)` alias overrides.
        aliases: Vec<(u64, u64, u64)>,
        /// Simulated GPU-dirty physical address -> pending bytes not yet landed to `phys`.
        dirty_gpu: BTreeMap<u64, Vec<u8>>,
        front_land_requests: u64,
        syncpoints: Vec<u32>,
    }

    impl SharedTestRam {
        fn translate(&self, va: u64) -> u64 {
            for &(start, len, phys_base) in &self.aliases {
                if va >= start && va < start + len {
                    return phys_base + (va - start);
                }
            }
            va
        }

        fn write_phys(&mut self, phys: u64, bytes: &[u8]) {
            for (i, &b) in bytes.iter().enumerate() {
                self.phys.insert(phys + i as u64, b);
            }
        }

        fn write_u32_va(&mut self, va: u64, word: u32) {
            let p = self.translate(va);
            self.write_phys(p, &word.to_le_bytes());
        }

        fn write_words_va(&mut self, va: u64, words: &[u32]) {
            for (i, &w) in words.iter().enumerate() {
                self.write_u32_va(va + (i as u64) * 4, w);
            }
        }

        fn read_u32_va(&self, va: u64) -> u32 {
            let mut raw = [0_u8; 4];
            for (i, slot) in raw.iter_mut().enumerate() {
                let p = self.translate(va + i as u64);
                *slot = *self.phys.get(&p).unwrap_or(&0);
            }
            u32::from_le_bytes(raw)
        }

        fn overlaps_dirty(&self, va: u64, len: usize) -> bool {
            let p_start = self.translate(va);
            let p_end = p_start + len as u64;
            self.dirty_gpu.iter().any(|(&d_start, bytes)| {
                let d_end = d_start + bytes.len() as u64;
                p_start < d_end && d_start < p_end
            })
        }

        fn land_overlapping(&mut self, va: u64, len: usize) {
            let p_start = self.translate(va);
            let p_end = p_start + len as u64;
            let keys: Vec<u64> = self
                .dirty_gpu
                .iter()
                .filter_map(|(&d_start, bytes)| {
                    let d_end = d_start + bytes.len() as u64;
                    (p_start < d_end && d_start < p_end).then_some(d_start)
                })
                .collect();
            for k in keys {
                if let Some(bytes) = self.dirty_gpu.remove(&k) {
                    self.write_phys(k, &bytes);
                }
            }
        }
    }

    struct SharedRamBus {
        ram: Arc<Mutex<SharedTestRam>>,
    }

    impl GpuMemoryReader for SharedRamBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            let mut ram = self.ram.lock().unwrap();
            let len = dst.len();
            ram.land_overlapping(gpu_va.get(), len);
            for (i, slot) in dst.iter_mut().enumerate() {
                let p = ram.translate(gpu_va.get() + i as u64);
                *slot = *ram.phys.get(&p).ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(len as u64),
                })?;
            }
            Ok(())
        }
    }

    impl GpuMemoryBus for SharedRamBus {
        fn write_gpu(&mut self, gpu_va: GpuVAddr, src: &[u8]) -> Result<(), GpuExecError> {
            let mut ram = self.ram.lock().unwrap();
            ram.land_overlapping(gpu_va.get(), src.len());
            for (i, &b) in src.iter().enumerate() {
                let p = ram.translate(gpu_va.get() + i as u64);
                ram.phys.insert(p, b);
            }
            Ok(())
        }

        fn increment_syncpoint(&mut self, id: u32) -> Result<(), GpuExecError> {
            self.ram.lock().unwrap().syncpoints.push(id);
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            42_000
        }
    }

    enum TestBackMsg {
        Batch {
            ch: usize,
            ops: Vec<BackOp>,
            end_seq: u64,
        },
        LandRange {
            va: GpuVAddr,
            len: usize,
            reply: SyncSender<Result<(), GpuExecError>>,
        },
        Shutdown,
    }

    struct TestFrontBridge {
        ch: usize,
        tx: SyncSender<TestBackMsg>,
        ret_rx: Receiver<BackReturnItem>,
        progress: Arc<BackStageProgress>,
        ram: Arc<Mutex<SharedTestRam>>,
    }

    impl ConstantsMemory for TestFrontBridge {}

    impl FrontReadBridge for TestFrontBridge {
        fn send_batch(&mut self, ops: Vec<BackOp>, end_seq: u64) -> Result<(), GpuExecError> {
            self.tx
                .send(TestBackMsg::Batch {
                    ch: self.ch,
                    ops,
                    end_seq,
                })
                .map_err(|_| GpuExecError::InvalidSurface("gpu_back_stage_disconnected"))
        }

        fn back_consumed_seq(&self) -> u64 {
            self.progress.consumed_seq()
        }

        fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
            self.progress.wait_for(target_seq)
        }

        fn read_gpu_coherent(
            &mut self,
            gpu_va: GpuVAddr,
            dst: &mut [u8],
            _by: FrontRead,
        ) -> Result<(), GpuExecError> {
            let needs_land = self
                .ram
                .lock()
                .unwrap()
                .overlaps_dirty(gpu_va.get(), dst.len());
            if needs_land {
                self.ram.lock().unwrap().front_land_requests += 1;
                let (reply_tx, reply_rx) = mpsc::sync_channel(1);
                self.tx
                    .send(TestBackMsg::LandRange {
                        va: gpu_va,
                        len: dst.len(),
                        reply: reply_tx,
                    })
                    .map_err(|_| GpuExecError::InvalidSurface("gpu_back_stage_disconnected"))?;
                reply_rx
                    .recv()
                    .map_err(|_| GpuExecError::InvalidSurface("gpu_back_stage_disconnected"))??;
            }
            let len = dst.len();
            let ram = self.ram.lock().unwrap();
            for (i, slot) in dst.iter_mut().enumerate() {
                let p = ram.translate(gpu_va.get() + i as u64);
                *slot = *ram.phys.get(&p).ok_or(GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(len as u64),
                })?;
            }
            Ok(())
        }

        fn try_recv_recycled(&mut self) -> Option<BackReturnItem> {
            self.ret_rx.try_recv().ok()
        }
    }

    fn hdr(subchannel: u8, mode: SubmissionMode, method: u16, count: u16) -> u32 {
        MethodHeader {
            method,
            subchannel,
            arg_or_count: count,
            mode,
        }
        .encode()
        .unwrap()
    }

    fn gpfifo(addr: u64, words: usize, sync: bool) -> u64 {
        GpfifoEntry {
            addr: GpuVAddr::new(addr),
            word_count: WordCount::new(words as u64),
            sync,
            allow_flush: false,
            is_push_buffer: false,
        }
        .encode()
        .unwrap()
    }

    /// Packs a 96-bit Turing MME64 instruction (same layout as `mme_turing.rs` tests).
    fn encode_mme64_emit_method(method: u16, arg: u32, end_next: bool) -> [u32; 3] {
        // ALU0: op=0 (ADD), dst=r1, srcA=Zero(24), srcB=Imm(25), imm=method
        // ALU1: op=0 (ADD), dst=r2, srcA=Zero(24), srcB=Imm(25), imm=arg (low 16)
        // Method0=Alu0(1), Emit0=Alu1(2). Keep arg <= u16::MAX for compact test instructions.
        let mut bits: u128 = 0;
        let put = |b: &mut u128, shift: u32, width: u32, val: u32| {
            let mask = (1_u128 << width) - 1;
            *b |= (u128::from(val) & mask) << shift;
        };
        put(&mut bits, 0, 1, u32::from(end_next));
        put(&mut bits, 1, 4, 0); // pred_mode = UUUU (always)
        put(&mut bits, 5, 5, 24); // pred_reg = Zero
        // ALU0: ADD r1 = Zero + Imm(method)
        put(&mut bits, 10, 5, 0); // op0 = ADD
        put(&mut bits, 15, 5, 1); // dst0 = r1
        put(&mut bits, 20, 5, 24); // src_a0 = Zero
        put(&mut bits, 25, 5, 25); // src_b0 = Imm
        put(&mut bits, 30, 16, u32::from(method));
        // ALU1: ADD r2 = Zero + Imm(arg)
        put(&mut bits, 46, 5, 0); // op1 = ADD
        put(&mut bits, 51, 5, 2); // dst1 = r2
        put(&mut bits, 56, 5, 24); // src_a1 = Zero
        put(&mut bits, 61, 5, 25); // src_b1 = Imm
        put(&mut bits, 66, 16, arg & 0xFFFF);
        // Output 0: method = Alu0 (1), emit = Alu1 (2)
        put(&mut bits, 82, 3, 1);
        put(&mut bits, 85, 3, 2);
        // Output 1: None
        put(&mut bits, 88, 3, 0);
        put(&mut bits, 91, 3, 0);
        let w0 = (bits & 0xFFFF_FFFF) as u32;
        let w1 = ((bits >> 32) & 0xFFFF_FFFF) as u32;
        let w2 = ((bits >> 64) & 0xFFFF_FFFF) as u32;
        [w2, w1, w0]
    }

    fn encode_mme64_nop(end_next: bool) -> [u32; 3] {
        let mut bits: u128 = 0;
        let put = |b: &mut u128, shift: u32, width: u32, val: u32| {
            let mask = (1_u128 << width) - 1;
            *b |= (u128::from(val) & mask) << shift;
        };
        put(&mut bits, 0, 1, u32::from(end_next));
        put(&mut bits, 5, 5, 24);
        put(&mut bits, 15, 5, 24);
        put(&mut bits, 20, 5, 24);
        put(&mut bits, 25, 5, 24);
        put(&mut bits, 51, 5, 24);
        put(&mut bits, 56, 5, 24);
        put(&mut bits, 61, 5, 24);
        let w0 = (bits & 0xFFFF_FFFF) as u32;
        let w1 = ((bits >> 32) & 0xFFFF_FFFF) as u32;
        let w2 = ((bits >> 64) & 0xFFFF_FFFF) as u32;
        [w2, w1, w0]
    }

    /// Packs a Turing MME64 DMA `op 7` instruction (`x=0x1000, y=1`) reading 1 word from GPU VA
    /// `(p0 << 32) | p1` into FIFO and emitting it to `out_method`.
    fn encode_mme64_dma_read_and_emit(out_method: u16) -> Vec<[u32; 3]> {
        let pack = |f: &dyn Fn(&mut dyn FnMut(u32, u32, u32))| -> [u32; 3] {
            let mut bits: u128 = 0;
            let mut put = |shift: u32, width: u32, val: u32| {
                let mask = (1_u128 << width) - 1;
                bits |= (u128::from(val) & mask) << shift;
            };
            f(&mut put);
            [
                ((bits >> 64) & 0xFFFF_FFFF) as u32,
                ((bits >> 32) & 0xFFFF_FFFF) as u32,
                (bits & 0xFFFF_FFFF) as u32,
            ]
        };
        // i0: emit 0x154 (DMA addr_high) = load[0], 0x155 (DMA addr_low) = load[1] (inc=1)
        let i0 = pack(&|put| {
            put(5, 5, 24);
            put(15, 5, 24);
            put(20, 5, 24);
            put(25, 5, 24);
            put(30, 16, 0x1154); // method 0x154, inc 1
            put(51, 5, 24);
            put(56, 5, 24);
            put(61, 5, 24);
            put(82, 3, 5); // out0 method = imm0
            put(85, 4, 3); // out0 emit = load[0]
            put(89, 3, 0); // out1 method = none
            put(92, 4, 4); // out1 emit = load[1]
        });
        // i1: emit 0x158 (DMA count) = 1
        let i1 = pack(&|put| {
            put(5, 5, 24);
            put(15, 5, 24);
            put(20, 5, 24);
            put(25, 5, 24);
            put(30, 16, 0x0158);
            put(51, 5, 24);
            put(56, 5, 24);
            put(61, 5, 24);
            put(66, 16, 1);
            put(82, 3, 5); // out0 method = imm0 (0x158)
            put(85, 4, 6); // out0 emit = imm1 (1)
        });
        // i2: op 7 EXTENDED with x=0x1000 (imm0), y=1 (imm1) -> reads 1 word into DMA FIFO
        let i2 = pack(&|put| {
            put(5, 5, 24);
            put(10, 5, 7); // EXTENDED
            put(15, 5, 24);
            put(20, 5, 25); // imm0
            put(25, 5, 26); // imm1
            put(30, 16, 0x1000);
            put(51, 5, 24);
            put(56, 5, 24);
            put(61, 5, 24);
            put(66, 16, 1);
        });
        // i3 (end_next=1): emit out_method = load[0] (word read from DMA FIFO)
        let i3 = pack(&|put| {
            put(0, 1, 1); // end_next
            put(5, 5, 24);
            put(15, 5, 24);
            put(20, 5, 24);
            put(25, 5, 24);
            put(30, 16, u32::from(out_method));
            put(51, 5, 24);
            put(56, 5, 24);
            put(61, 5, 24);
            put(82, 3, 5); // out0 method = imm0
            put(85, 4, 3); // out0 emit = load[0]
        });
        let i4_delay = encode_mme64_nop(false);
        vec![i0, i1, i2, i3, i4_delay]
    }

    fn spawn_back_thread<S3d, Scp>(
        mut backs: Vec<MaxwellBackExecutor>,
        rx: Receiver<TestBackMsg>,
        ret_tx: SyncSender<BackReturnItem>,
        progress: Arc<BackStageProgress>,
        ram: Arc<Mutex<SharedTestRam>>,
        mut sink_3d: S3d,
        mut sink_cp: Scp,
        gate: Option<Arc<(Mutex<bool>, std::sync::Condvar)>>,
        per_batch_delay: Duration,
    ) -> std::thread::JoinHandle<(
        Vec<MaxwellBackExecutor>,
        S3d,
        Scp,
        SubmitStats,
        Vec<GpuExecError>,
    )>
    where
        S3d: Maxwell3dDrawSink + Send + 'static,
        Scp: KeplerComputeSink + Send + 'static,
    {
        std::thread::spawn(move || {
            let mut bus = SharedRamBus {
                ram: Arc::clone(&ram),
            };
            let mut stats = SubmitStats::default();
            let mut errors = Vec::new();
            while let Ok(msg) = rx.recv() {
                match msg {
                    TestBackMsg::Batch {
                        ch,
                        mut ops,
                        end_seq,
                    } => {
                        if let Some(ref g) = gate {
                            let (mu, cv) = &**g;
                            let mut open = mu.lock().unwrap();
                            while !*open {
                                open = cv.wait(open).unwrap();
                            }
                        }
                        if !per_batch_delay.is_zero() {
                            std::thread::sleep(per_batch_delay);
                        }
                        let back = &mut backs[ch];
                        for op in ops.drain(..) {
                            if let Err(err) = back.execute_op(
                                op,
                                &mut bus,
                                &mut sink_3d,
                                Some(&mut sink_cp),
                                None,
                                &mut stats,
                            ) {
                                errors.push(err);
                            }
                            while let Some(b) = back.take_recycled_draw_base() {
                                let _ = ret_tx.try_send(BackReturnItem::DrawBase(b));
                            }
                            while let Some(d) = back.take_recycled_draw_delta() {
                                let _ = ret_tx.try_send(BackReturnItem::DrawDelta(d));
                            }
                            while let Some(c) = back.take_recycled_cbuf_batch() {
                                let _ = ret_tx.try_send(BackReturnItem::CbufBatch(c));
                            }
                            while let Some(a) = back.take_recycled_constants_ahead() {
                                let _ = ret_tx.try_send(BackReturnItem::ConstantsAhead(a));
                            }
                        }
                        let _ = ret_tx.try_send(BackReturnItem::OpBatch(ops));
                        progress.advance_to(end_seq);
                    }
                    TestBackMsg::LandRange { va, len, reply } => {
                        ram.lock().unwrap().land_overlapping(va.get(), len);
                        let _ = reply.send(Ok(()));
                    }
                    TestBackMsg::Shutdown => break,
                }
            }
            progress.mark_disconnected();
            (backs, sink_3d, sink_cp, stats, errors)
        })
    }

    struct NoopComputeSink;
    impl KeplerComputeSink for NoopComputeSink {
        fn dispatch(
            &mut self,
            _snapshot: &KeplerComputeDispatchSnapshot,
            _bus: &mut dyn GpuMemoryBus,
        ) -> Result<(), GpuExecError> {
            Ok(())
        }
    }

    /// Contract Test #1 + §2.7: Compute macro queued before a later MME64 upload executes with the
    /// snapshot captured at queue time; nested MME64 upload inside a compute macro fails explicitly
    /// in queued mode while continuing to work in `exact` mode.
    #[test]
    fn contract_01_compute_macro_snapshot_and_nested_upload_policy() {
        let turing_ctx = TuringMmeSharedContext::new_shared();
        let qmd_sched = Arc::new(Mutex::new(NativeQmdScheduler::default()));
        let ch = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let mut front = MaxwellFrontExecutor::with_shared_turing_context(
            ch,
            GpuExecLimits::default(),
            Arc::clone(&turing_ctx),
        )
        .unwrap();
        let back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            Arc::clone(&turing_ctx),
            Arc::clone(&qmd_sched),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel(64);
        let (ret_tx, ret_rx) = mpsc::sync_channel(64);
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));

        let back_handle = spawn_back_thread(
            vec![back],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            FailClosed3dSink,
            NoopComputeSink,
            Some(Arc::clone(&gate)),
            Duration::ZERO,
        );

        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram: Arc::clone(&ram),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;

        // Upload macro 0 writing compute native reg 0x0080 = 0x1111, invoke macro 0, THEN overwrite
        // macro 0 to write reg 0x0081 = 0x2222 and invoke macro 0 again — all while Back is gated!
        let prog_a = [
            encode_mme64_emit_method(0x0080, 0x1111, true),
            encode_mme64_nop(false),
        ];
        let prog_b = [
            encode_mme64_emit_method(0x0081, 0x2222, true),
            encode_mme64_nop(false),
        ];

        let mut pb = vec![
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::AmpereCompute as u32,
            // Upload prog_a at PC 0 and bind macro 0 -> PC 0.
            hdr(
                0,
                SubmissionMode::Increasing,
                ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER,
                1,
            ),
            0,
            hdr(
                0,
                SubmissionMode::NonIncreasing,
                ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM,
                6,
            ),
        ];
        for inst in prog_a {
            pb.extend_from_slice(&inst);
        }
        pb.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER,
            1,
        ));
        pb.push(0);
        pb.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM,
            1,
        ));
        pb.push(0);
        // Invoke macro 0 (method 0x0E00) while Back is still blocked at gate!
        pb.push(hdr(
            0,
            SubmissionMode::Increasing,
            maxwell_compute_reg::MACRO_REGISTERS_START,
            1,
        ));
        pb.push(0);

        // Now overwrite macro 0 with prog_b at PC 0 BEFORE Back has consumed the first invocation!
        pb.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER,
            1,
        ));
        pb.push(0);
        pb.push(hdr(
            0,
            SubmissionMode::NonIncreasing,
            ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM,
            6,
        ));
        for inst in prog_b {
            pb.extend_from_slice(&inst);
        }
        pb.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER,
            1,
        ));
        pb.push(0);
        pb.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM,
            1,
        ));
        pb.push(0);
        // Invoke macro 0 again (must execute prog_b).
        pb.push(hdr(
            0,
            SubmissionMode::Increasing,
            maxwell_compute_reg::MACRO_REGISTERS_START,
            1,
        ));
        pb.push(0);

        let pb_va = 0x0010_0000_u64;
        ram.lock().unwrap().write_words_va(pb_va, &pb);
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 8, false);
            front
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo(pb_va, pb.len(), false)],
                    &mut sink,
                )
                .unwrap();
            sink.finish().unwrap();
        }
        // Release Back gate so both queued macro calls execute now.
        {
            let (mu, cv) = &*gate;
            *mu.lock().unwrap() = true;
            cv.notify_all();
        }
        progress.wait_for(seq).unwrap();

        // Also test nested MME upload emitted from INSIDE a compute macro (queued -> explicit error).
        let prog_nested = [
            encode_mme64_emit_method(
                ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER,
                0,
                true,
            ),
            encode_mme64_nop(false),
        ];
        let mut pb2 = Vec::new();
        pb2.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM_POINTER,
            1,
        ));
        pb2.push(0);
        pb2.push(hdr(
            0,
            SubmissionMode::NonIncreasing,
            ampere_compute_reg::LOAD_MME_INSTRUCTION_RAM,
            6,
        ));
        for inst in prog_nested {
            pb2.extend_from_slice(&inst);
        }
        pb2.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM_POINTER,
            1,
        ));
        pb2.push(0);
        pb2.push(hdr(
            0,
            SubmissionMode::Increasing,
            ampere_compute_reg::LOAD_MME_START_ADDRESS_RAM,
            1,
        ));
        pb2.push(0);
        pb2.push(hdr(
            0,
            SubmissionMode::Increasing,
            maxwell_compute_reg::MACRO_REGISTERS_START,
            1,
        ));
        pb2.push(0);
        let nested_pb_va = 0x0011_0000_u64;
        ram.lock().unwrap().write_words_va(nested_pb_va, &pb2);
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 8, false);
            front
                .submit_gpfifo(
                    WorkSeq::new(2),
                    &[gpfifo(nested_pb_va, pb2.len(), false)],
                    &mut sink,
                )
                .unwrap();
            sink.finish().unwrap();
        }
        progress.wait_for(seq).unwrap();
        tx.send(TestBackMsg::Shutdown).unwrap();
        let (backs, _, _, back_stats, back_errors) = back_handle.join().unwrap();

        // First macro ran with prog_a (wrote 0x0080=0x1111); second ran with prog_b (0x0081=0x2222).
        assert_eq!(backs[0].maxwell_compute().read_reg(0x0080), Some(0x1111));
        assert_eq!(backs[0].maxwell_compute().read_reg(0x0081), Some(0x2222));
        // Nested upload inside macro failed explicitly with counter in queued mode.
        assert_eq!(back_stats.queued_compute_macro_mme_upload_errors, 1);
        assert_eq!(
            back_errors,
            vec![GpuExecError::UnsupportedOp {
                op: "queued_compute_macro_mme_upload",
            }]
        );

        // Verify the exact same nested macro upload still SUCCEEDS in synchronous `exact` mode.
        let mut exact_exec = MaxwellChannelExecutor::with_defaults(ch).unwrap();
        let mut exact_ram = SharedRamBus {
            ram: Arc::new(Mutex::new(SharedTestRam::default())),
        };
        let mut pb_exact = vec![
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::AmpereCompute as u32,
        ];
        pb_exact.extend_from_slice(&pb2);
        exact_ram
            .ram
            .lock()
            .unwrap()
            .write_words_va(nested_pb_va, &pb_exact);
        let mut fail3d = FailClosed3dSink;
        let mut cp_sink = NoopComputeSink;
        let exact_stats = exact_exec
            .submit_gpfifo_with_sinks(
                WorkSeq::new(1),
                &[gpfifo(nested_pb_va, pb_exact.len(), false)],
                &mut exact_ram,
                &mut fail3d,
                &mut cp_sink,
            )
            .unwrap();
        assert_eq!(exact_stats.queued_compute_macro_mme_upload_errors, 0);
    }

    /// Contract Test #2: DMA writes next pushbuffer entry via physical alias; GPFIFO `sync` bit
    /// (both on the entry itself and on a preceding zero-length `sync` entry) forces Front to wait
    /// for Back before reading the aliased pushbuffer bytes.
    #[test]
    fn contract_02_dma_writes_next_pushbuffer_via_physical_alias_with_sync_bit() {
        let ch = ChannelHandle::from_raw_parts(2, 1).unwrap();
        let mut front = MaxwellFrontExecutor::new(ch, GpuExecLimits::default()).unwrap();
        let back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let src_va = 0x0010_0000_u64;
        let dst_va = 0x0020_0000_u64;
        let alias_pb_va = 0x0030_0000_u64;
        let pb0_va = 0x0040_0000_u64;
        {
            let mut r = ram.lock().unwrap();
            // Alias `alias_pb_va` -> same physical backing as `dst_va`!
            r.aliases.push((alias_pb_va, 0x1000, dst_va));
            // Initially `dst_va` holds NOP/zeros (old pushbuffer); `src_va` holds the NEW
            // pushbuffer that increments syncpoint 7.
            let new_pb = [
                hdr(
                    0,
                    SubmissionMode::Increasing,
                    puller_method::SYNCPOINT_PAYLOAD,
                    1,
                ),
                0,
                hdr(
                    0,
                    SubmissionMode::Increasing,
                    puller_method::SYNCPOINT_ACTION,
                    1,
                ),
                (7_u32 << 8) | 1, // id=7, incr=1
            ];
            r.write_words_va(src_va, &new_pb);
            r.write_words_va(dst_va, &[0_u32; 4]);

            // Entry 0: Maxwell DMA 1D linear copy (16 bytes) from `src_va` -> `dst_va`.
            let pb0 = [
                hdr(1, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
                MaxwellEngineClass::MaxwellDma as u32,
                hdr(1, SubmissionMode::Increasing, dma_reg::OFFSET_IN_HIGH, 4),
                (src_va >> 32) as u32,
                src_va as u32,
                (dst_va >> 32) as u32,
                dst_va as u32,
                hdr(1, SubmissionMode::Increasing, dma_reg::LINE_LENGTH_IN, 2),
                16,
                1,
                hdr(1, SubmissionMode::Increasing, dma_reg::LAUNCH_DMA, 1),
                0x182, // data_transfer_type=non_pipelined(2), src_linear(1<<7), dst_linear(1<<8)
            ];
            r.write_words_va(pb0_va, &pb0);
        }

        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel(4);
        let (ret_tx, ret_rx) = mpsc::sync_channel(16);
        let back_handle = spawn_back_thread(
            vec![back],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            FailClosed3dSink,
            NoopComputeSink,
            None,
            Duration::from_millis(15), // artificial Back delay
        );
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram: Arc::clone(&ram),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;

        // Test BOTH: zero-length sync entry followed by non-sync aliased entry!
        let entries = [
            gpfifo(pb0_va, 12, false),
            gpfifo(0x0010_0000, 0, true), // zero-word sync fence!
            gpfifo(alias_pb_va, 4, false),
        ];
        let diag = {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            let fstats = front
                .submit_gpfifo(WorkSeq::new(1), &entries, &mut sink)
                .unwrap();
            assert_eq!(fstats.gpfifo_sync_entries, 1);
            sink.finish().unwrap()
        };
        assert_eq!(diag.sync_pb_waits, 1);
        progress.wait_for(seq).unwrap();
        tx.send(TestBackMsg::Shutdown).unwrap();
        let (_, _, _, back_stats, errors) = back_handle.join().unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(back_stats.dma_copies, 1);
        assert_eq!(back_stats.syncpoint_increments, 1);
        assert_eq!(ram.lock().unwrap().syncpoints, vec![7]);
    }

    /// Contract Test #3: Draw/Compute writes a GPU-dirty SSBO, followed immediately by an Ampere
    /// MME64 DMA `op 7` read on Front -> Front waits for Back, detects dirty overlap, asks Back
    /// to land the range (Front never lands itself), and reads the new bytes.
    #[test]
    fn contract_03_dirty_ssbo_write_visible_to_mme64_dma_read_via_back_land() {
        struct DirtySsboWritingDrawSink {
            ram: Arc<Mutex<SharedTestRam>>,
            ssbo_va: u64,
            value: u32,
        }
        impl Maxwell3dDrawSink for DirtySsboWritingDrawSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn draw(
                &mut self,
                _cmd: &Maxwell3dDrawSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                // Simulate GPU-resident dirty SSBO write (not yet landed to guest RAM!).
                let mut r = self.ram.lock().unwrap();
                let p = r.translate(self.ssbo_va);
                r.dirty_gpu.insert(p, self.value.to_le_bytes().to_vec());
                Ok(())
            }
        }

        let ch = ChannelHandle::from_raw_parts(3, 1).unwrap();
        let mut front = MaxwellFrontExecutor::new(ch, GpuExecLimits::default()).unwrap();
        let back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let ssbo_va = 0x0050_0000_u64;
        let pb_va = 0x0060_0000_u64;
        ram.lock().unwrap().write_u32_va(ssbo_va, 0xDEAD_0000); // stale RAM value

        let dma_prog = encode_mme64_dma_read_and_emit(maxwell3d_reg::SHADOW_SCRATCH_BASE);
        let mut pb = vec![
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::Ampere3d as u32,
            // Upload MME64 DMA macro into graphics store at PC 0, slot 0.
            hdr(
                0,
                SubmissionMode::Increasing,
                LOAD_MME_INSTRUCTION_RAM_POINTER,
                1,
            ),
            0,
            hdr(
                0,
                SubmissionMode::NonIncreasing,
                LOAD_MME_INSTRUCTION_RAM,
                (dma_prog.len() * 3) as u16,
            ),
        ];
        for inst in &dma_prog {
            pb.extend_from_slice(inst);
        }
        pb.extend_from_slice(&[
            hdr(
                0,
                SubmissionMode::Increasing,
                LOAD_MME_START_ADDRESS_RAM_POINTER,
                1,
            ),
            0,
            hdr(0, SubmissionMode::Increasing, LOAD_MME_START_ADDRESS_RAM, 1),
            0,
            // Trigger a DrawArrays on Back (writes 0xCAFE_4242 into dirty_gpu[ssbo_va]).
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_COUNT,
                1,
            ),
            3,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
            // Immediately invoke MME64 macro 0 with (ssbo_va >> 32, ssbo_va as u32) -> writes
            // read word to SHADOW_SCRATCH_BASE!
            hdr(
                0,
                SubmissionMode::IncreasingOnce,
                maxwell3d_reg::MACRO_REGISTERS_START,
                2,
            ),
            (ssbo_va >> 32) as u32,
            ssbo_va as u32,
        ]);
        ram.lock().unwrap().write_words_va(pb_va, &pb);

        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel(4);
        let (ret_tx, ret_rx) = mpsc::sync_channel(16);
        let sink_3d = DirtySsboWritingDrawSink {
            ram: Arc::clone(&ram),
            ssbo_va,
            value: 0xCAFE_4242,
        };
        let back_handle = spawn_back_thread(
            vec![back],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            sink_3d,
            NoopComputeSink,
            None,
            Duration::from_millis(15),
        );
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram: Arc::clone(&ram),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;

        let fstats = {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            let s = front
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo(pb_va, pb.len(), false)],
                    &mut sink,
                )
                .unwrap();
            let diag = sink.finish().unwrap();
            assert_eq!(diag.macro_read_waits, 1);
            s
        };
        assert_eq!(fstats.macro_reads, 1);
        assert_eq!(
            front
                .maxwell_3d()
                .regs()
                .read(maxwell3d_reg::SHADOW_SCRATCH_BASE),
            0xCAFE_4242
        );
        assert_eq!(ram.lock().unwrap().front_land_requests, 1);

        tx.send(TestBackMsg::Shutdown).unwrap();
        let (_, _, _, back_stats, errors) = back_handle.join().unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(back_stats.draws_3d, 1);
    }

    /// Contract Test #4: `InlineCbufBatch -> Draw -> InlineCbufBatch -> Draw` on the exact same
    /// constant buffer address preserves strict per-draw visibility.
    #[test]
    fn contract_04_inline_cbuf_draw_inline_cbuf_draw_same_address() {
        struct CbufObservingDrawSink {
            cb_va: u64,
            observed: Vec<u32>,
        }
        impl Maxwell3dDrawSink for CbufObservingDrawSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn draw(
                &mut self,
                _cmd: &Maxwell3dDrawSnapshot,
                bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                let mut raw = [0_u8; 4];
                bus.read_gpu(GpuVAddr::new(self.cb_va), &mut raw)?;
                self.observed.push(u32::from_le_bytes(raw));
                Ok(())
            }
        }

        let ch = ChannelHandle::from_raw_parts(4, 1).unwrap();
        let mut front = MaxwellFrontExecutor::new(ch, GpuExecLimits::default()).unwrap();
        let back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let cb_va = 0x0070_0000_u64;
        let pb_va = 0x0071_0000_u64;
        ram.lock().unwrap().write_u32_va(cb_va, 0);

        let pb = [
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::Maxwell3d as u32,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::CONST_BUFFER_SIZE,
                4,
            ),
            0x100,
            (cb_va >> 32) as u32,
            cb_va as u32,
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
                1,
            ),
            0xAAAA_1111,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_COUNT,
                1,
            ),
            3,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
            // Rewrite same address before Draw 2.
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::CONST_BUFFER_OFFSET,
                2,
            ),
            0,
            0xBBBB_2222,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
        ];
        ram.lock().unwrap().write_words_va(pb_va, &pb);

        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel(8);
        let (ret_tx, ret_rx) = mpsc::sync_channel(16);
        let back_handle = spawn_back_thread(
            vec![back],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            CbufObservingDrawSink {
                cb_va,
                observed: Vec::new(),
            },
            NoopComputeSink,
            None,
            Duration::from_millis(5),
        );
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram: Arc::clone(&ram),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            front
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo(pb_va, pb.len(), false)],
                    &mut sink,
                )
                .unwrap();
            sink.finish().unwrap();
        }
        progress.wait_for(seq).unwrap();
        tx.send(TestBackMsg::Shutdown).unwrap();
        let (_, sink_3d, _, back_stats, errors) = back_handle.join().unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(sink_3d.observed, vec![0xAAAA_1111, 0xBBBB_2222]);
        assert_eq!(back_stats.draw_bases, 1);
        assert_eq!(back_stats.draw_deltas, 1);
    }

    /// Draws and clears under a condition paint the same from a front that runs ahead as from the
    /// synchronous executor, with the reports as they were when the mode was written, and the front
    /// waits for none of them.
    #[test]
    fn render_conditions_are_decided_on_the_back_without_a_wait() {
        #[derive(Default)]
        struct PaintSink {
            painted: Vec<(u32, u32)>,
        }
        impl Maxwell3dDrawSink for PaintSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.painted.push((u32::MAX, 0));
                Ok(())
            }
            fn draw(
                &mut self,
                cmd: &Maxwell3dDrawSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.painted.push((cmd.vertex_first, cmd.topology));
                Ok(())
            }
        }

        let (equal, differ, pb_va) = (0x0070_0000_u64, 0x0070_1000_u64, 0x0071_0000_u64);
        let mut pb = vec![
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::Maxwell3d as u32,
        ];
        let reg = |pb: &mut Vec<u32>, method: u16, words: &[u32]| {
            pb.push(hdr(
                0,
                SubmissionMode::Increasing,
                method,
                words.len() as u16,
            ));
            pb.extend_from_slice(words);
        };
        for (i, word) in [0, 0x0010_0000, 16, 4, 0xD5].into_iter().enumerate() {
            reg(&mut pb, maxwell3d_reg::RT_BASE + i as u16, &[word]);
        }
        let condition = |pb: &mut Vec<u32>, at: u64, mode: u32| {
            reg(
                pb,
                maxwell3d_reg::RENDER_ENABLE_ADDRESS_HIGH,
                &[(at >> 32) as u32, at as u32, mode],
            );
        };
        let paint = |pb: &mut Vec<u32>, first: u32| {
            reg(pb, maxwell3d_reg::CLEAR_SURFACE, &[0x3C]);
            reg(pb, maxwell3d_reg::VERTEX_BUFFER_FIRST, &[first, 3]);
            reg(pb, maxwell3d_reg::DRAW_BEGIN, &[first % 6]);
            reg(pb, maxwell3d_reg::DRAW_END, &[0]);
        };
        paint(&mut pb, 1);
        condition(&mut pb, equal, 3);
        paint(&mut pb, 2);
        condition(&mut pb, equal, 4);
        // Held back, the first draw of a state and one that follows it.
        reg(&mut pb, maxwell3d_reg::DEPTH_TEST_ENABLE, &[1]);
        paint(&mut pb, 3);
        paint(&mut pb, 4);
        condition(&mut pb, differ, 4);
        // The reports change after the mode is written: too late for these.
        reg(
            &mut pb,
            maxwell3d_reg::CONST_BUFFER_SIZE,
            &[0x100, (differ >> 32) as u32, differ as u32, 0, 9],
        );
        paint(&mut pb, 5);
        condition(&mut pb, differ, 4);
        paint(&mut pb, 6);
        condition(&mut pb, equal, 0);
        paint(&mut pb, 7);
        condition(&mut pb, equal, 1);
        // Nobody asks the condition for these, neither the first draw of a state nor the next one.
        paint(&mut pb, 8);
        paint(&mut pb, 9);

        let memory = || {
            let mut ram = SharedTestRam::default();
            ram.write_words_va(equal, &[5, 6, 0, 0, 5, 6]);
            ram.write_words_va(differ, &[7, 6, 0, 0, 9, 6]);
            ram.write_words_va(pb_va, &pb);
            Arc::new(Mutex::new(ram))
        };
        let entries = [gpfifo(pb_va, pb.len(), false)];
        let limits = GpuExecLimits::default();
        let channel = ChannelHandle::from_raw_parts(4, 1).unwrap();

        let mut exact = PaintSink::default();
        MaxwellChannelExecutor::new(channel, limits)
            .unwrap()
            .submit_gpfifo_with_3d_sink(
                WorkSeq::new(1),
                &entries,
                &mut SharedRamBus { ram: memory() },
                &mut exact,
            )
            .unwrap();
        let clear = (u32::MAX, 0);
        let expected = [(1, 1), (2, 2), (5, 5), (8, 2), (9, 3)].map(|draw| [clear, draw]);
        let expected = expected.as_flattened();
        assert_eq!(exact.painted, expected);

        let mut front = MaxwellFrontExecutor::new(channel, limits).unwrap();
        let back = MaxwellBackExecutor::with_shared_contexts(
            limits,
            front.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();
        let ram = memory();
        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel(8);
        let (ret_tx, ret_rx) = mpsc::sync_channel(16);
        let back_handle = spawn_back_thread(
            vec![back],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            PaintSink::default(),
            NoopComputeSink,
            None,
            Duration::from_millis(2),
        );
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram,
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
        front
            .submit_gpfifo(WorkSeq::new(1), &entries, &mut sink)
            .unwrap();
        assert_eq!(sink.finish().unwrap().macro_read_waits, 0);
        progress.wait_for(seq).unwrap();
        tx.send(TestBackMsg::Shutdown).unwrap();
        let (_, queued, _, stats, errors) = back_handle.join().unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(queued.painted, expected);
        assert_eq!((stats.render_conditions, stats.draws_culled), (4, 6));
    }

    #[test]
    fn a_channel_that_starts_again_paints() {
        let contexts = || {
            (
                TuringMmeSharedContext::new_shared(),
                Arc::new(Mutex::new(NativeQmdScheduler::default())),
            )
        };
        let (programs, work) = contexts();
        let limits = GpuExecLimits::default();
        let mut back =
            MaxwellBackExecutor::with_shared_contexts(limits, programs, work, false).unwrap();
        let mut ram = SharedTestRam::default();
        ram.write_words_va(0x5000, &[0; 6]);
        let mut bus = SharedRamBus {
            ram: Arc::new(Mutex::new(ram)),
        };
        let condition = BackOp::RenderCondition {
            addr: GpuVAddr::new(0x5000),
            test: RenderTest::Differ,
        };
        let mut stats = SubmitStats::default();
        back.execute_op(
            condition,
            &mut bus,
            &mut FailClosed3dSink,
            None,
            None,
            &mut stats,
        )
        .unwrap();
        assert!(!back.render_condition());
        let (programs, work) = contexts();
        back.reset_with_contexts(programs, work);
        assert!(back.render_condition());
    }

    /// Contract Test #5: Two channels alternating draws with identical numeric `draw_state_gen`
    /// emit distinct `state_epoch` values and maintain isolated per-channel base/delta snapshots.
    #[test]
    fn contract_05_two_channels_alternating_draws_identical_numeric_gens() {
        #[derive(Default)]
        struct EpochRecorderSink {
            draws: Vec<(u64, u32, u32)>, // (state_epoch, vertex_count, point_size_bits)
        }
        impl Maxwell3dDrawSink for EpochRecorderSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn draw(
                &mut self,
                cmd: &Maxwell3dDrawSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.draws.push((0, cmd.vertex_count, cmd.point_size_bits));
                Ok(())
            }
            fn draw_with_state_epoch(
                &mut self,
                cmd: &Maxwell3dDrawSnapshot,
                state_epoch: u64,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.draws
                    .push((state_epoch, cmd.vertex_count, cmd.point_size_bits));
                Ok(())
            }
        }

        let ch_a = ChannelHandle::from_raw_parts(10, 1).unwrap();
        let ch_b = ChannelHandle::from_raw_parts(11, 1).unwrap();
        let mut front_a = MaxwellFrontExecutor::new(ch_a, GpuExecLimits::default()).unwrap();
        let mut front_b = MaxwellFrontExecutor::new(ch_b, GpuExecLimits::default()).unwrap();
        let back_a = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front_a.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();
        let back_b = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front_b.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let make_pb = |point_size: u32, vcount: u32| -> Vec<u32> {
            vec![
                hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
                MaxwellEngineClass::Maxwell3d as u32,
                hdr(0, SubmissionMode::Increasing, maxwell3d_reg::POINT_SIZE, 1),
                point_size,
                hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
                0,
                hdr(
                    0,
                    SubmissionMode::Increasing,
                    maxwell3d_reg::VERTEX_BUFFER_COUNT,
                    1,
                ),
                vcount,
                hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
                0,
            ]
        };
        let make_delta_pb = |vcount: u32| -> Vec<u32> {
            vec![
                hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
                0,
                hdr(
                    0,
                    SubmissionMode::Increasing,
                    maxwell3d_reg::VERTEX_BUFFER_COUNT,
                    1,
                ),
                vcount,
                hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
                0,
            ]
        };
        let first_base = make_pb(0x3F80_0000, 3);
        let second_base = make_pb(0x4000_0000, 6);
        let first_delta = make_delta_pb(9);
        let second_delta = make_delta_pb(12);
        {
            let mut r = ram.lock().unwrap();
            r.write_words_va(0x1000, &first_base);
            r.write_words_va(0x2000, &second_base);
            r.write_words_va(0x3000, &first_delta);
            r.write_words_va(0x4000, &second_delta);
        }

        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel(8);
        let (ret_tx, ret_rx) = mpsc::sync_channel(16);
        let back_handle = spawn_back_thread(
            vec![back_a, back_b],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            EpochRecorderSink::default(),
            NoopComputeSink,
            None,
            Duration::ZERO,
        );
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram: Arc::clone(&ram),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;

        // Interleave ch0 Base -> ch1 Base -> ch0 Delta -> ch1 Delta.
        for (ch_idx, va, len, wseq) in [
            (0usize, 0x1000_u64, first_base.len(), 1_u64),
            (1usize, 0x2000_u64, second_base.len(), 2_u64),
            (0usize, 0x3000_u64, first_delta.len(), 3_u64),
            (1usize, 0x4000_u64, second_delta.len(), 4_u64),
        ] {
            bridge.ch = ch_idx;
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            let f = if ch_idx == 0 {
                &mut front_a
            } else {
                &mut front_b
            };
            f.submit_gpfifo(WorkSeq::new(wseq), &[gpfifo(va, len, false)], &mut sink)
                .unwrap();
            sink.finish().unwrap();
        }
        progress.wait_for(seq).unwrap();
        tx.send(TestBackMsg::Shutdown).unwrap();
        let (_, sink_3d, _, back_stats, errors) = back_handle.join().unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(back_stats.draw_bases, 2);
        assert_eq!(back_stats.draw_deltas, 2);
        assert_eq!(sink_3d.draws.len(), 4);
        // Channel A's Base & Delta share epoch_a and point_size 0x3F80_0000; Channel B's share epoch_b and 0x4000_0000.
        assert_ne!(sink_3d.draws[0].0, 0);
        assert_ne!(sink_3d.draws[1].0, 0);
        assert_ne!(sink_3d.draws[0].0, sink_3d.draws[1].0);
        assert_eq!(sink_3d.draws[0].0, sink_3d.draws[2].0);
        assert_eq!(sink_3d.draws[1].0, sink_3d.draws[3].0);
        assert_eq!(sink_3d.draws[0].2, 0x3F80_0000);
        assert_eq!(sink_3d.draws[2].2, 0x3F80_0000);
        assert_eq!(sink_3d.draws[1].2, 0x4000_0000);
        assert_eq!(sink_3d.draws[3].2, 0x4000_0000);
        assert_eq!(
            sink_3d.draws.iter().map(|d| d.1).collect::<Vec<_>>(),
            vec![3, 6, 9, 12]
        );
    }

    /// Contract Test #7: Disconnected Back with full queue AND pending barrier returns an explicit
    /// error immediately without hanging.
    #[test]
    fn contract_07_disconnected_back_with_full_queue_and_pending_barrier_errors_without_hang() {
        // Part A: Full capacity-1 queue -> receiver dropped -> next send errors immediately.
        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel::<TestBackMsg>(1);
        let (_ret_tx, ret_rx) = mpsc::sync_channel::<BackReturnItem>(1);
        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx,
            ret_rx,
            progress: Arc::clone(&progress),
            ram,
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 1, false);
            // Fills the capacity-1 channel.
            sink.push_op(BackOp::SyncpointIncrement { id: 1 }).unwrap();
            // Drop Back receiver while queue is full.
            drop(rx);
            let err = sink
                .push_op(BackOp::SyncpointIncrement { id: 2 })
                .unwrap_err();
            assert_eq!(
                err,
                GpuExecError::InvalidSurface("gpu_back_stage_disconnected")
            );
        }

        // Part B: Front parked inside `BackStageProgress::wait_for(10)` wakes immediately when
        // Back disconnects.
        let p2 = Arc::new(BackStageProgress::new());
        let p2_waiter = Arc::clone(&p2);
        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = p2_waiter.wait_for(10);
            let _ = done_tx.send(res);
        });
        std::thread::sleep(Duration::from_millis(10));
        p2.mark_disconnected();
        let res = done_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            res,
            Err(GpuExecError::InvalidSurface("gpu_back_stage_disconnected"))
        );
        handle.join().unwrap();
    }

    #[test]
    fn only_the_batch_that_somebody_waits_for_wakes_them() {
        use std::sync::atomic::Ordering;

        let progress = Arc::new(BackStageProgress::new());
        let until_wanted = |seq: u64| {
            let limit = Instant::now() + Duration::from_secs(5);
            while progress.wanted_seq.load(Ordering::SeqCst) != seq {
                assert!(Instant::now() < limit, "nobody waits for {seq}");
                std::thread::yield_now();
            }
        };
        assert!(!progress.advance_to(1));
        let wait_for = |seq: u64| {
            let waiter = Arc::clone(&progress);
            let handle = std::thread::spawn(move || {
                waiter.wait_for(seq).unwrap();
                waiter.consumed_seq()
            });
            until_wanted(seq);
            handle
        };
        let last = wait_for(20);
        let first = wait_for(10);
        assert!((2..10).all(|seq| !progress.advance_to(seq)));
        assert!(progress.advance_to(10));
        assert_eq!(first.join().unwrap(), 10);
        // The other one goes on waiting for its own.
        until_wanted(20);
        assert!((11..20).all(|seq| !progress.advance_to(seq)));
        assert!(!last.is_finished());
        // More than what somebody waits for is enough.
        assert!(progress.advance_to(25));
        assert_eq!(last.join().unwrap(), 25);
        assert!(!progress.advance_to(26));
    }

    #[test]
    fn whoever_asks_about_a_command_is_told_once_when_it_ran() {
        let progress = BackStageProgress::new();
        progress.advance_to(4);
        assert!(!progress.take_told(), "nobody asked");
        assert!(progress.is_reached_or_tell(4) && !progress.take_told());
        assert!(!progress.is_reached_or_tell(6) && !progress.is_reached_or_tell(9));
        progress.advance_to(5);
        assert!(!progress.take_told());
        progress.advance_to(6);
        assert!(progress.take_told() && !progress.take_told());
        // The later one asks again.
        assert!(progress.is_reached_or_tell(6) && !progress.is_reached_or_tell(9));
        progress.advance_to(12);
        assert!(progress.take_told() && !progress.take_told());
    }

    #[test]
    fn a_parked_channel_reads_the_word_again_after_the_commands_that_it_came_with() {
        struct SlowBridge {
            ram: SharedTestRam,
            consumed: u64,
        }
        impl ConstantsMemory for SlowBridge {}

        impl FrontReadBridge for SlowBridge {
            fn send_batch(&mut self, _: Vec<BackOp>, _: u64) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn back_consumed_seq(&self) -> u64 {
                self.consumed
            }
            fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
                panic!("the front waits for {target_seq}")
            }
            fn read_gpu_coherent(
                &mut self,
                gpu_va: GpuVAddr,
                dst: &mut [u8],
                _by: FrontRead,
            ) -> Result<(), GpuExecError> {
                for (at, byte) in (gpu_va.get()..).zip(dst) {
                    *byte = *self.ram.phys.get(&self.ram.translate(at)).unwrap_or(&0);
                }
                Ok(())
            }
            fn resumes_released_channels(&self) -> bool {
                true
            }
        }

        let (pb_va, sem_va) = (0x0082_0000_u64, 0x0083_0000_u64);
        let one = |method, value| [hdr(0, SubmissionMode::Increasing, method, 1), value];
        let increment = || one(puller_method::SYNCPOINT_ACTION, 1 | (5 << 8));
        let pb = [
            increment(),
            increment(),
            one(puller_method::SEMAPHORE_ADDRESS_HIGH, 0),
            one(puller_method::SEMAPHORE_ADDRESS_LOW, 0x0083_0000),
            one(puller_method::SEMAPHORE_SEQUENCE, 7),
            one(puller_method::SEMAPHORE_TRIGGER, 1),
            increment(),
            one(puller_method::SEMAPHORE_SEQUENCE, 9),
            one(puller_method::SEMAPHORE_TRIGGER, 1),
        ]
        .concat();
        let mut bridge = SlowBridge {
            ram: SharedTestRam::default(),
            consumed: 0,
        };
        bridge.ram.write_words_va(pb_va, &pb);
        bridge.ram.write_words_va(sem_va, &[0; 4]);
        let channel = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let mut front = MaxwellFrontExecutor::new(channel, GpuExecLimits::default()).unwrap();
        let (mut pools, mut seq) = (FrontRecyclePools::new(), 0);
        let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
        let entry = [gpfifo(pb_va, pb.len(), false)];
        (front.submit_gpfifo(WorkSeq::new(1), &entry, &mut sink)).unwrap();
        sink.finish().unwrap();
        assert!(front.is_parked());
        assert_eq!((seq, front.unseen_seq()), (2, Some(2)));

        // Commands of others come, and the ones it came with have not run yet.
        let mut retry = |consumed: u64, word: u32| {
            bridge.consumed = consumed;
            bridge.ram.write_words_va(sem_va, &[word]);
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            sink.push_op(BackOp::SyncpointIncrement { id: 6 }).unwrap();
            front.resume(&mut sink).unwrap();
            sink.finish().unwrap();
            (front.is_parked(), front.unseen_seq())
        };
        assert_eq!(retry(1, 0), (true, Some(2)));
        // They ran, and the word is what it was: more looks would never end.
        assert_eq!(retry(2, 0), (true, None));
        // The next acquire has commands of its own before it: three of others, the
        // `CpuMemorySync` emitted by the RAM-satisfied acquire, and one more.
        assert_eq!(retry(2, 7), (true, Some(7)));
        assert_eq!(retry(7, 9), (false, None));
    }

    /// Contract Test #9: Queue capacity = 1 with `batch_limit = 64` proves partial flush executes
    /// before every barrier (semaphore acquire + macro read) with zero circular stall.
    #[test]
    fn contract_09_capacity_one_queue_partial_flush_before_barrier() {
        let ch = ChannelHandle::from_raw_parts(9, 1).unwrap();
        let mut front = MaxwellFrontExecutor::new(ch, GpuExecLimits::default()).unwrap();
        let back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let sem_va = 0x0080_0000_u64;
        let pb_va = 0x0081_0000_u64;
        ram.lock().unwrap().write_words_va(sem_va, &[0; 4]);

        // Build a single entry containing: 10 syncpoint increments, a long semaphore release, an
        // acquire of its time, which only `GPUBack` knows, and 10 more syncpoint increments — all
        // well under batch_limit=64, on a capacity-1 queue!
        let mut pb = Vec::new();
        for i in 0..10_u32 {
            pb.push(hdr(
                0,
                SubmissionMode::Increasing,
                puller_method::SYNCPOINT_ACTION,
                1,
            ));
            pb.push((i << 8) | 1);
        }
        pb.extend_from_slice(&[
            hdr(
                0,
                SubmissionMode::Increasing,
                puller_method::SEMAPHORE_ADDRESS_HIGH,
                4,
            ),
            (sem_va >> 32) as u32,
            sem_va as u32,
            1,
            // Release (op=2), 16-byte long report (bit 28 = 0)
            2,
            hdr(
                0,
                SubmissionMode::Increasing,
                puller_method::SEMAPHORE_ADDRESS_HIGH,
                4,
            ),
            (sem_va >> 32) as u32,
            sem_va as u32 + 8,
            1,
            // Acquire Gequal (op=4)
            4,
        ]);
        for i in 10..20_u32 {
            pb.push(hdr(
                0,
                SubmissionMode::Increasing,
                puller_method::SYNCPOINT_ACTION,
                1,
            ));
            pb.push((i << 8) | 1);
        }
        ram.lock().unwrap().write_words_va(pb_va, &pb);

        let progress = Arc::new(BackStageProgress::new());
        // Queue capacity = 1!
        let (tx, rx) = mpsc::sync_channel(1);
        let (ret_tx, ret_rx) = mpsc::sync_channel(4);
        let back_handle = spawn_back_thread(
            vec![back],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            FailClosed3dSink,
            NoopComputeSink,
            None,
            Duration::from_millis(5),
        );
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram: Arc::clone(&ram),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        let diag = {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            front
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo(pb_va, pb.len(), false)],
                    &mut sink,
                )
                .unwrap();
            sink.finish().unwrap()
        };
        assert_eq!(diag.acquire_waits, 1);
        assert!(!front.is_parked());
        progress.wait_for(seq).unwrap();
        tx.send(TestBackMsg::Shutdown).unwrap();
        let (_, _, _, back_stats, errors) = back_handle.join().unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(back_stats.syncpoint_increments, 20);
        assert_eq!(back_stats.semaphore_releases, 1);
        assert_eq!(ram.lock().unwrap().read_u32_va(sem_va), 1);
    }

    /// Contract Test #10: A `DrawBase` whose sink draw fails (with `skip_failed == true`) still
    /// installs its base snapshot so a subsequent `DrawDelta` binds to the NEW base rather than an
    /// older base; and a bare `DrawDelta` with no matching base fails explicitly with counter.
    #[test]
    fn contract_10_failing_draw_followed_by_delta_uses_installed_base() {
        struct FailSecondDrawSink {
            call: usize,
            observed_point_sizes: Vec<u32>,
        }
        impl Maxwell3dDrawSink for FailSecondDrawSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn draw(
                &mut self,
                cmd: &Maxwell3dDrawSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.call += 1;
                if self.call == 2 {
                    return Err(GpuExecError::UnsupportedOp {
                        op: "injected_fail",
                    });
                }
                self.observed_point_sizes.push(cmd.point_size_bits);
                Ok(())
            }
            fn skip_failed(&mut self, _err: &GpuExecError) -> bool {
                true
            }
        }

        let ch = ChannelHandle::from_raw_parts(12, 1).unwrap();
        let mut front = MaxwellFrontExecutor::new(ch, GpuExecLimits::default()).unwrap();
        let back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let pb_va = 0x0090_0000_u64;
        let pb = [
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::Maxwell3d as u32,
            // Draw 1 (Base A: point_size = 1.0) -> succeeds
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::POINT_SIZE, 1),
            1.0_f32.to_bits(),
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_COUNT,
                1,
            ),
            3,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
            // Draw 2 (Base B: point_size = 7.0) -> fails in sink with skip_failed=true!
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::POINT_SIZE, 1),
            7.0_f32.to_bits(),
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
            // Draw 3 (Delta against Base B: point_size unchanged, vertex_count=6) -> MUST see 7.0!
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_COUNT,
                1,
            ),
            6,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
        ];
        ram.lock().unwrap().write_words_va(pb_va, &pb);

        let progress = Arc::new(BackStageProgress::new());
        let (tx, rx) = mpsc::sync_channel(8);
        let (ret_tx, ret_rx) = mpsc::sync_channel(16);
        let back_handle = spawn_back_thread(
            vec![back],
            rx,
            ret_tx,
            Arc::clone(&progress),
            Arc::clone(&ram),
            FailSecondDrawSink {
                call: 0,
                observed_point_sizes: Vec::new(),
            },
            NoopComputeSink,
            None,
            Duration::ZERO,
        );
        let mut bridge = TestFrontBridge {
            ch: 0,
            tx: tx.clone(),
            ret_rx,
            progress: Arc::clone(&progress),
            ram: Arc::clone(&ram),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            front
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo(pb_va, pb.len(), false)],
                    &mut sink,
                )
                .unwrap();
            sink.finish().unwrap();
        }
        progress.wait_for(seq).unwrap();
        tx.send(TestBackMsg::Shutdown).unwrap();
        let (mut backs, sink_3d, _, back_stats, errors) = back_handle.join().unwrap();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(back_stats.draw_bases, 2);
        assert_eq!(back_stats.draw_deltas, 1);
        assert_eq!(back_stats.draws_3d, 2); // Draw 1 + Draw 3 succeeded; Draw 2 skipped.
        assert_eq!(
            sink_3d.observed_point_sizes,
            vec![1.0_f32.to_bits(), 7.0_f32.to_bits()]
        );

        // Bare DrawDelta against mismatched/missing base fails explicitly and increments counter.
        let mut bus = SharedRamBus {
            ram: Arc::clone(&ram),
        };
        let mut fail_sink = FailClosed3dSink;
        let mut miss_stats = SubmitStats::default();
        let mut orphan_delta = Box::new(crate::maxwell::BackDrawDelta::empty());
        orphan_delta.gens.draw_state_gen = 999_999;
        let err = backs[0]
            .execute_op(
                BackOp::DrawDelta(orphan_delta),
                &mut bus,
                &mut fail_sink,
                None,
                None,
                &mut miss_stats,
            )
            .unwrap_err();
        assert_eq!(
            err,
            GpuExecError::InvalidSurface("maxwell3d_draw_delta_without_base")
        );
        assert_eq!(miss_stats.draw_delta_missing_base_errors, 1);
    }

    /// Contract Test #13: Submitting the exact same command stream as a single burst GPFIFO entry
    /// vs split into 1-word GPFIFO entries produces an equivalent `BackOp` stream and identical
    /// guest RAM / draw state.
    #[test]
    fn contract_13_word_by_word_vs_burst_emits_identical_backop_sequence() {
        struct RecordingOpSink {
            ram: Arc<Mutex<SharedTestRam>>,
            seq: u64,
            tags: Vec<String>,
        }
        impl BackOpSink for RecordingOpSink {
            fn push_op(&mut self, op: BackOp) -> Result<u64, GpuExecError> {
                self.seq += 1;
                let tag = match op {
                    BackOp::InlineCbufBatch(b) => {
                        // Normalize by flattening word writes so boundary-coalesced batches compare
                        // identically against exact RAM effect; also record total words.
                        let mut ram = self.ram.lock().unwrap();
                        for &(va, off, len) in &b.runs {
                            let p = ram.translate(va);
                            ram.write_phys(p, &b.bytes[off..off + len]);
                        }
                        format!("cbuf({})", b.bytes.len())
                    }
                    BackOp::DrawBase(b) => {
                        let kind = match b.kind {
                            BackDrawKind::Arrays {
                                first_vertex,
                                vertex_count,
                            } => format!("arr({first_vertex},{vertex_count})"),
                            BackDrawKind::Indexed {
                                first_index,
                                index_count,
                                ..
                            } => format!("idx({first_index},{index_count})"),
                        };
                        format!(
                            "DrawBase(gen={},vs={},cb={},amp={},{},pt={})",
                            b.gens.draw_state_gen,
                            b.gens.vertex_stream_range_gen,
                            b.gens.const_buffers_gen,
                            b.gens.ampere_mode,
                            kind,
                            b.state.point_size_bits
                        )
                    }
                    BackOp::DrawDelta(d) => {
                        let kind = match d.kind {
                            BackDrawKind::Arrays {
                                first_vertex,
                                vertex_count,
                            } => format!("arr({first_vertex},{vertex_count})"),
                            BackDrawKind::Indexed {
                                first_index,
                                index_count,
                                ..
                            } => format!("idx({first_index},{index_count})"),
                        };
                        format!(
                            "DrawDelta(gen={},vs={},cb={},amp={},{},cbu={},rtu={})",
                            d.gens.draw_state_gen,
                            d.gens.vertex_stream_range_gen,
                            d.gens.const_buffers_gen,
                            d.gens.ampere_mode,
                            kind,
                            d.const_buffer_updates.len(),
                            d.root_table_updates.len()
                        )
                    }
                    BackOp::SyncpointIncrement { id } => format!("Sync({id})"),
                    BackOp::SemaphoreRelease {
                        addr,
                        payload,
                        byte_len,
                    } => format!("SemRel(0x{:x},{payload},{byte_len})", addr.get()),
                    BackOp::Barrier3d { method } => format!("Barrier(0x{method:x})"),
                    other => format!("{other:?}"),
                };
                self.tags.push(tag);
                Ok(self.seq)
            }
            fn current_seq(&self) -> u64 {
                self.seq
            }
            fn read_pushbuffer(
                &mut self,
                gpu_va: GpuVAddr,
                dst: &mut [u8],
                _wait_seq: u64,
            ) -> Result<(), GpuExecError> {
                let ram = self.ram.lock().unwrap();
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = *ram.phys.get(&(gpu_va.get() + i as u64)).unwrap_or(&0);
                }
                Ok(())
            }
            fn read_macro(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                self.read_pushbuffer(gpu_va, dst, 0)
            }
            fn read_acquire_u32(
                &mut self,
                gpu_va: GpuVAddr,
                _watch: &dyn Fn(),
            ) -> Result<u32, GpuExecError> {
                Ok(self.ram.lock().unwrap().read_u32_va(gpu_va.get()))
            }
        }

        let cb_va = 0x00A0_0000_u64;
        let pb_va = 0x00A1_0000_u64;
        let pb = [
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::Ampere3d as u32,
            // Plain reg burst
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::POINT_SIZE, 1),
            3.0_f32.to_bits(),
            // Root table burst
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::SET_ROOT_TABLE_SELECTOR,
                1,
            ),
            0,
            hdr(
                0,
                SubmissionMode::NonIncreasing,
                maxwell3d_reg::SET_ROOT_TABLE_DATA,
                3,
            ),
            0x11,
            0x22,
            0x33,
            // Const buffer burst
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::CONST_BUFFER_SIZE,
                4,
            ),
            0x100,
            (cb_va >> 32) as u32,
            cb_va as u32,
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
                2,
            ),
            0xDEAD_BEEF,
            0xCAFE_BABE,
            // DrawBase
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_COUNT,
                1,
            ),
            3,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
            // Update root table bank 0 + DrawDelta
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::SET_ROOT_TABLE_SELECTOR,
                1,
            ),
            0,
            hdr(
                0,
                SubmissionMode::NonIncreasing,
                maxwell3d_reg::SET_ROOT_TABLE_DATA,
                1,
            ),
            0x44,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_COUNT,
                1,
            ),
            6,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
            // Barrier + Syncpoint
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::WAIT_FOR_IDLE,
                1,
            ),
            0,
            hdr(
                0,
                SubmissionMode::Increasing,
                puller_method::SYNCPOINT_ACTION,
                1,
            ),
            (5_u32 << 16) | 1,
        ];

        let run_stream = |split_words: bool| -> (Vec<String>, Vec<u32>) {
            let ch = ChannelHandle::from_raw_parts(13, 1).unwrap();
            let mut front = MaxwellFrontExecutor::new(ch, GpuExecLimits::default()).unwrap();
            let ram = Arc::new(Mutex::new(SharedTestRam::default()));
            ram.lock().unwrap().write_words_va(pb_va, &pb);
            let mut sink = RecordingOpSink {
                ram: Arc::clone(&ram),
                seq: 0,
                tags: Vec::new(),
            };
            let entries: Vec<u64> = if split_words {
                (0..pb.len())
                    .map(|i| gpfifo(pb_va + (i as u64) * 4, 1, false))
                    .collect()
            } else {
                vec![gpfifo(pb_va, pb.len(), false)]
            };
            front
                .submit_gpfifo(WorkSeq::new(1), &entries, &mut sink)
                .unwrap();
            let r = ram.lock().unwrap();
            let cb_words = vec![r.read_u32_va(cb_va), r.read_u32_va(cb_va + 4)];
            // Strip cbuf batch boundaries (1-word entries flush at entry boundary) while checking
            // exact non-cbuf op sequence + exact final RAM bytes!
            let non_cbuf: Vec<String> = sink
                .tags
                .into_iter()
                .filter(|t| !t.starts_with("cbuf("))
                .collect();
            (non_cbuf, cb_words)
        };

        let (burst_ops, burst_cb) = run_stream(false);
        let (word_ops, word_cb) = run_stream(true);
        assert_eq!(burst_ops, word_ops);
        assert_eq!(burst_cb, vec![0xDEAD_BEEF, 0xCAFE_BABE]);
        assert_eq!(burst_cb, word_cb);
        let unique_ops: BTreeSet<&str> = burst_ops.iter().map(String::as_str).collect();
        assert!(unique_ops.iter().any(|s| s.starts_with("DrawBase(")));
        assert!(unique_ops.iter().any(|s| s.starts_with("DrawDelta(")));
    }

    #[test]
    fn adaptive_primer_flush_wakes_idle_back_early_then_batches_full() {
        struct CountingBridge {
            consumed: u64,
            batch_sizes: Vec<usize>,
        }
        impl ConstantsMemory for CountingBridge {}

        impl FrontReadBridge for CountingBridge {
            fn send_batch(&mut self, ops: Vec<BackOp>, _end_seq: u64) -> Result<(), GpuExecError> {
                self.batch_sizes.push(ops.len());
                Ok(())
            }
            fn back_consumed_seq(&self) -> u64 {
                self.consumed
            }
            fn wait_for_back_seq(&mut self, _target_seq: u64) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn read_gpu_coherent(
                &mut self,
                _gpu_va: GpuVAddr,
                _dst: &mut [u8],
                _by: FrontRead,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
        }

        let mut bridge = CountingBridge {
            consumed: 0,
            batch_sizes: Vec::new(),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            // Push 68 ops while `consumed` stays 0:
            // - First 4 ops trigger primer flush (`consumed (0) >= last_flushed_seq (0)`) -> batch len 4.
            // - Next 64 ops see Back busy (`consumed (0) < last_flushed_seq (4)`) -> batch len 64.
            for _ in 0..68 {
                let _ = sink.push_op(BackOp::SyncpointIncrement { id: 1 }).unwrap();
            }
            let _ = sink.finish().unwrap();
        }
        assert_eq!(bridge.batch_sizes, vec![4, 64]);
    }

    #[test]
    fn acquire_fast_paths_elide_waits_soundly_and_invalidate_on_writes() {
        use crate::maxwell::{InlineCbufBatch, SemaphoreAcquireOp};

        struct MockAcquireBridge {
            consumed: u64,
            wait_calls: u64,
            ram: BTreeMap<u64, u32>,
            shim_va: u64,
            shim_published: u32,
        }
        impl ConstantsMemory for MockAcquireBridge {}

        impl FrontReadBridge for MockAcquireBridge {
            fn send_batch(&mut self, _ops: Vec<BackOp>, _end_seq: u64) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn back_consumed_seq(&self) -> u64 {
                self.consumed
            }
            fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
                self.wait_calls += 1;
                self.consumed = self.consumed.max(target_seq);
                Ok(())
            }
            fn read_gpu_coherent(
                &mut self,
                gpu_va: GpuVAddr,
                dst: &mut [u8],
                _by: FrontRead,
            ) -> Result<(), GpuExecError> {
                let w = self.ram.get(&gpu_va.get()).copied().unwrap_or(0);
                dst.copy_from_slice(&w.to_le_bytes());
                Ok(())
            }
            fn try_read_syncpoint_shim_published(&self, gpu_va: GpuVAddr) -> Option<(u32, u32)> {
                if gpu_va.get() == self.shim_va {
                    Some((0, self.shim_published))
                } else {
                    None
                }
            }
        }

        let sem_a = GpuVAddr::new(0x5523_8000);
        let sem_b = GpuVAddr::new(0x5523_8010);
        let shim = GpuVAddr::new(0xBFFF_FF00);
        let mut bridge = MockAcquireBridge {
            consumed: 0,
            wait_calls: 0,
            ram: BTreeMap::from([(sem_a.get(), 10), (sem_b.get(), 4599)]),
            shim_va: shim.get(),
            shim_published: 5,
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        let diag = {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);

            // Fast path 1: Syncpoint shim `Gequal` uses `published(5) + local(2) = 7 >= 7` with 0 waits.
            let _ = sink.push_op(BackOp::SyncpointIncrement { id: 0 }).unwrap();
            let _ = sink.push_op(BackOp::SyncpointIncrement { id: 0 }).unwrap();
            assert!(
                sink.check_acquire(shim, 7, SemaphoreAcquireOp::Gequal, &|| {})
                    .unwrap()
                    .met
            );
            assert_eq!(sink.diag().acquire_waits, 0);

            // Fast path 2: Same-channel `SemaphoreReportRelease(sem_a, 8654)` -> `Acquire Gequal 8654`
            // passes with 0 waits even when another release to a different address follows.
            let _ = sink
                .push_op(BackOp::SemaphoreReportRelease {
                    addr: sem_a,
                    payload: 8654,
                    byte_len: 4,
                })
                .unwrap();
            let _ = sink
                .push_op(BackOp::SemaphoreReportRelease {
                    addr: GpuVAddr::new(0x9063_16000),
                    payload: 0,
                    byte_len: 16,
                })
                .unwrap();
            assert!(
                sink.check_acquire(sem_a, 8654, SemaphoreAcquireOp::Gequal, &|| {})
                    .unwrap()
                    .met
            );
            assert_eq!(sink.diag().acquire_waits, 0);

            // Fast path 3: Clean unconsumed prefix (`consumed == 0 >= last_unknown_mem_write_seq == 0`)
            // and `sem_b` is untouched by pending releases -> reads 4599 >= 4585 with 0 waits.
            assert!(
                sink.check_acquire(sem_b, 4585, SemaphoreAcquireOp::Gequal, &|| {})
                    .unwrap()
                    .met
            );
            assert_eq!(sink.diag().acquire_waits, 0);

            // Overlapping `InlineCbufBatch` invalidates `sem_a`'s pending release so a subsequent
            // `Gequal 8654` MUST wait on GPUBack (and read RAM value 10 < 8654 -> false).
            let mut cbuf = Box::new(InlineCbufBatch::default());
            cbuf.runs.push((sem_a.get(), 0, 4));
            cbuf.bytes.extend_from_slice(&10u32.to_le_bytes());
            let _ = sink.push_op(BackOp::InlineCbufBatch(cbuf)).unwrap();
            assert!(
                !sink
                    .check_acquire(sem_a, 8654, SemaphoreAcquireOp::Gequal, &|| {})
                    .unwrap()
                    .met
            );
            assert_eq!(sink.diag().acquire_waits, 1);

            // The release in the queue decides, not the word in memory, which would do.
            let _ = sink
                .push_op(BackOp::SemaphoreRelease {
                    addr: sem_b,
                    payload: 1,
                    byte_len: 4,
                })
                .unwrap();
            let check = sink.check_acquire(sem_b, 1, SemaphoreAcquireOp::Equal, &|| {});
            assert!(check.unwrap().met);
            assert_eq!(sink.diag().acquire_waits, 1);
            let _ = sink
                .check_acquire(sem_b, 4585, SemaphoreAcquireOp::Gequal, &|| {})
                .unwrap();
            assert_eq!(sink.diag().acquire_waits, 2);

            sink.finish().unwrap()
        };
        assert_eq!(diag.acquire_waits, 2);
        assert_eq!(diag.acquire_waits_unknown_value, 1);
        assert_eq!(diag.acquire_waits_other_value, 1);
        assert_eq!(diag.acquires_met_in_queue, 2);
        assert_eq!(diag.acquires_met_in_memory, 1);
        assert_eq!(bridge.wait_calls, 2);
    }

    /// Runs nothing until somebody waits for it.
    struct IdleBridge {
        space: u64,
        consumed: u64,
        word: u32,
        resumes: bool,
        /// Whether the word can be read without somebody who lands it first.
        is_clean: bool,
    }

    impl ConstantsMemory for IdleBridge {}

    impl FrontReadBridge for IdleBridge {
        fn send_batch(&mut self, _ops: Vec<BackOp>, _end_seq: u64) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn back_consumed_seq(&self) -> u64 {
            self.consumed
        }
        fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
            self.consumed = target_seq;
            Ok(())
        }
        fn read_gpu_coherent(
            &mut self,
            _gpu_va: GpuVAddr,
            dst: &mut [u8],
            _by: FrontRead,
        ) -> Result<(), GpuExecError> {
            dst.copy_from_slice(&self.word.to_le_bytes());
            Ok(())
        }
        fn address_space_id(&self) -> u64 {
            self.space
        }
        fn resumes_released_channels(&self) -> bool {
            self.resumes
        }
        fn try_read_gpu_clean_nonblocking(&mut self, _gpu_va: GpuVAddr, dst: &mut [u8]) -> bool {
            dst.copy_from_slice(&self.word.to_le_bytes());
            self.is_clean
        }
    }

    #[test]
    fn a_channel_parks_without_a_wait_unless_its_own_release_is_in_the_queue() {
        use crate::maxwell::ParkedAcquire;
        use crate::maxwell::SemaphoreAcquireOp::Equal;
        let (semaphore, other) = (GpuVAddr::new(0x5523_8000), GpuVAddr::new(0x5523_9000));
        // Where the release goes, whether the front looks for released channels, waits.
        for (released, resumes, waits) in [
            (other, true, 0),
            (other, false, 1),
            (semaphore, true, 1),
            (semaphore, false, 1),
        ] {
            let mut pools = FrontRecyclePools::new();
            let mut seq = 0_u64;
            let mut bridge = IdleBridge {
                space: 7,
                consumed: 0,
                word: 1,
                resumes,
                is_clean: true,
            };
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            sink.push_op(BackOp::SemaphoreRelease {
                addr: released,
                payload: 5,
                byte_len: 4,
            })
            .unwrap();
            let check = sink.check_acquire(semaphore, 2, Equal, &|| {}).unwrap();
            assert_eq!((check.met, check.word), (false, 1));
            let diag = sink.finish().unwrap();
            assert_eq!(diag.acquire_waits, waits, "{released:?} {resumes}");
            assert_eq!(diag.acquires_parked_at_once, 1 - waits);

            // The release that comes later, while the back has not run it.
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            sink.push_op(BackOp::SemaphoreRelease {
                addr: semaphore,
                payload: 2,
                byte_len: 4,
            })
            .unwrap();
            sink.finish().unwrap();
            let acquire = |payload| ParkedAcquire {
                addr: semaphore,
                payload,
                op: Equal,
                word: 1,
            };
            assert!(pools.release_meets(7, &acquire(2), seq - 1));
            assert!(!pools.release_meets(7, &acquire(3), seq - 1));
            assert!(!pools.release_meets(8, &acquire(2), seq - 1));
            assert!(!pools.release_meets(7, &acquire(2), seq));
        }
    }

    #[test]
    fn a_release_of_another_channel_meets_an_acquire_while_it_is_in_the_queue() {
        use crate::maxwell::SemaphoreAcquireOp::Equal;
        let semaphore = GpuVAddr::new(0x5523_8000);
        for (space, waits) in [(7, 0), (8, 1)] {
            let mut pools = FrontRecyclePools::new();
            let mut seq = 0_u64;
            let mut releasing = IdleBridge {
                space: 7,
                consumed: 0,
                word: 1,
                resumes: false,
                is_clean: true,
            };
            let mut sink = QueuedBackOpSink::new(&mut releasing, &mut pools, &mut seq, 64, false);
            sink.push_op(BackOp::SemaphoreRelease {
                addr: semaphore,
                payload: 2,
                byte_len: 4,
            })
            .unwrap();
            sink.finish().unwrap();
            let mut acquiring = IdleBridge {
                space,
                consumed: 0,
                word: 1,
                resumes: false,
                is_clean: true,
            };
            let mut sink = QueuedBackOpSink::new(&mut acquiring, &mut pools, &mut seq, 64, false);
            let check = sink.check_acquire(semaphore, 2, Equal, &|| {}).unwrap();
            assert_eq!(check.met, waits == 0, "{space}");
            assert_eq!(sink.finish().unwrap().acquire_waits, waits, "{space}");
        }
    }

    #[test]
    fn the_description_of_a_dispatch_comes_from_the_queue_until_memory_has_it() {
        use crate::maxwell::QMD_WORDS;
        let at = 0x5523_8000;
        let uploads = [(at - 256, [1; QMD_WORDS], 3), (at, [7; QMD_WORDS], 3)];
        // How far the back is, what else is written and when, whether the upload counts.
        for (consumed, other, expected) in [
            (2, None, true),
            (3, None, false),
            (50, None, false),
            (2, Some((at + 8, 4)), false),
            (2, Some((at + 256, 4)), true),
            (2, Some((at, 2)), true),
        ] {
            let mut pools = FrontRecyclePools::new();
            let mut seq = 2_u64;
            // The writes enter one after the other.
            let mut bridge = IdleBridge {
                space: 7,
                consumed: 0,
                word: 0,
                resumes: true,
                is_clean: true,
            };
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            sink.record_front_write_range(GpuVAddr::new(at), 256, 3);
            if let Some((at, seq)) = other {
                sink.record_front_write_range(GpuVAddr::new(at), 4, seq);
            }
            sink.bridge.wait_for_back_seq(consumed).unwrap();
            let found = MaxwellFrontExecutor::queued_front_qmd(&uploads, at, &mut sink);
            let wanted = expected.then_some([7; QMD_WORDS]);
            assert_eq!(found, wanted, "{consumed} {other:?}");
            assert_eq!(
                MaxwellFrontExecutor::queued_front_qmd(&uploads, at + 256, &mut sink),
                None
            );
        }
    }

    #[test]
    fn releases_of_dispatches_meet_acquires_while_they_are_in_the_queue() {
        use crate::maxwell::SemaphoreAcquireOp::Equal;
        let (semaphore, other) = (GpuVAddr::new(0x5523_8000), GpuVAddr::new(0x5523_9000));
        let dispatch = || BackOp::ComputeMethod {
            dispatch: crate::maxwell::EngineMethodDispatch {
                class: MaxwellEngineClass::AmpereCompute,
                subchannel: 1,
                method: maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
                argument: maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
                is_last_call: true,
            },
            mme_snapshot: None,
            front_applied_mme_upload: false,
            turing_gob_swap: true,
        };
        let write = |addr: GpuVAddr| {
            let mut batch = Box::new(crate::maxwell::InlineCbufBatch::default());
            batch.runs.push((addr.get(), 0, 4));
            batch.bytes.extend_from_slice(&[0; 4]);
            BackOp::InlineCbufBatch(batch)
        };
        let release = |payload| BackOp::SemaphoreRelease {
            addr: semaphore,
            payload,
            byte_len: 4,
        };
        // What is in the queue before a dispatch that adds 3 and whether its releases are all
        // known, whether memory (which has 10) is clean, the value that is known after another one
        // that adds 1.
        for (case, before, all_known, is_clean, known) in [
            ("memory", None, true, true, Some(14)),
            ("memory that owes", None, true, false, None),
            ("a release", Some(release(20)), true, false, Some(24)),
            ("a write", Some(write(semaphore)), true, true, None),
            (
                "a write elsewhere",
                Some(write(other)),
                true,
                true,
                Some(14),
            ),
            ("a dispatch that nobody knows", None, false, true, None),
            ("a release before one", Some(release(20)), false, true, None),
        ] {
            let mut pools = FrontRecyclePools::new();
            let mut seq = 0_u64;
            let mut bridge = IdleBridge {
                space: 7,
                consumed: 0,
                word: 10,
                resumes: true,
                is_clean,
            };
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            if let Some(op) = before {
                let _ = sink.push_op(op).unwrap();
            }
            if !all_known {
                let at = sink.push_op(dispatch()).unwrap();
                sink.finish_compute_release_tracking(at, false);
            }
            for added in [3, 1] {
                let at = sink.push_op(dispatch()).unwrap();
                sink.note_dispatch_release(semaphore, added, true, at);
                sink.finish_compute_release_tracking(at, true);
            }
            let check = sink
                .check_acquire(semaphore, known.unwrap_or(14), Equal, &|| {})
                .unwrap();
            assert_eq!(check.met, known.is_some(), "{case}");
            let waits = u64::from(known.is_none());
            assert_eq!(sink.diag().acquire_waits_unknown_value, waits, "{case}");

            // A plain value needs nothing of what was before.
            let at = sink.push_op(dispatch()).unwrap();
            sink.note_dispatch_release(semaphore, 99, false, at);
            sink.finish_compute_release_tracking(at, true);
            assert!(
                sink.check_acquire(semaphore, 99, Equal, &|| {})
                    .unwrap()
                    .met
            );
            assert_eq!(sink.finish().unwrap().acquire_waits, waits, "{case}");
        }
    }

    #[test]
    fn a_word_that_the_guest_reset_after_a_release_ran_does_not_meet_the_next_acquire() {
        use crate::maxwell::SemaphoreAcquireOp::{Equal, Gequal};
        let semaphore = GpuVAddr::new(0x5523_8000);
        for op in [Equal, Gequal] {
            let mut pools = FrontRecyclePools::new();
            let mut seq = 0_u64;
            let mut bridge = IdleBridge {
                space: 7,
                consumed: 0,
                word: 0,
                resumes: true,
                is_clean: true,
            };
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            let _ = sink
                .push_op(BackOp::SemaphoreRelease {
                    addr: semaphore,
                    payload: 5,
                    byte_len: 4,
                })
                .unwrap();
            assert!(sink.check_acquire(semaphore, 5, op, &|| {}).unwrap().met);
            sink.finish().unwrap();
            // The back ran the release, and the guest wrote a zero over it.
            bridge.consumed = seq;
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            assert!(!sink.check_acquire(semaphore, 5, op, &|| {}).unwrap().met);
            sink.finish().unwrap();
        }
    }

    #[test]
    fn a_release_of_less_than_a_word_leaves_the_word_unknown() {
        use crate::maxwell::SemaphoreAcquireOp::Equal;
        let semaphore = GpuVAddr::new(0x5523_8000);
        for (byte_len, waits) in [(2, 1), (4, 0)] {
            let mut pools = FrontRecyclePools::new();
            let mut seq = 0_u64;
            let mut bridge = IdleBridge {
                space: 7,
                consumed: 0,
                word: 0x0001_0005,
                resumes: true,
                is_clean: true,
            };
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            for (payload, byte_len) in [(0x0001_0000, 4), (5, byte_len)] {
                let addr = semaphore;
                let release = BackOp::SemaphoreRelease {
                    addr,
                    payload,
                    byte_len,
                };
                sink.push_op(release).unwrap();
            }
            let check = sink.check_acquire(semaphore, 5, Equal, &|| {}).unwrap();
            // The upper half is what the longer one left there.
            assert_eq!(check.met, waits == 0);
            assert_eq!(sink.finish().unwrap().acquire_waits, waits);
        }
    }

    /// Consumes everything it is sent, except what `behind` keeps back until somebody waits for it.
    /// Each read of the semaphore is overtaken by a release of the awaited value and the next one.
    struct OvertakingBridge {
        behind: u64,
        sent: u64,
        waiters: crate::maxwell::AcquireWaiters,
        waited: Vec<u64>,
    }

    impl ConstantsMemory for OvertakingBridge {}

    impl FrontReadBridge for OvertakingBridge {
        fn send_batch(&mut self, _ops: Vec<BackOp>, end_seq: u64) -> Result<(), GpuExecError> {
            self.sent = end_seq;
            Ok(())
        }
        fn back_consumed_seq(&self) -> u64 {
            self.sent.saturating_sub(self.behind)
        }
        fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
            self.behind = 0;
            self.waited.push(target_seq);
            Ok(())
        }
        fn read_gpu_coherent(
            &mut self,
            gpu_va: GpuVAddr,
            dst: &mut [u8],
            _by: FrontRead,
        ) -> Result<(), GpuExecError> {
            dst.copy_from_slice(&1_u32.to_le_bytes());
            self.waiters.landed(gpu_va, 2);
            self.waiters.landed(gpu_va, 3);
            Ok(())
        }
    }

    #[test]
    fn a_queued_acquire_watches_for_releases_before_it_reads_the_word() {
        use crate::maxwell::SemaphoreAcquireOp::Equal;
        let semaphore = GpuVAddr::new(0x5523_8000);
        let channel = ChannelHandle::from_raw_parts(1, 1).unwrap();
        for (behind, waited) in [(0, vec![]), (1, vec![1])] {
            let waiters = crate::maxwell::AcquireWaiters::default();
            let mut bridge = OvertakingBridge {
                behind,
                sent: 0,
                waiters: waiters.clone(),
                waited: Vec::new(),
            };
            let mut pools = FrontRecyclePools::new();
            let mut seq = 0_u64;
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 1, false);
            // A release of its own to the same word: the channel must not wait before that ran.
            sink.push_op(BackOp::SemaphoreRelease {
                addr: semaphore,
                payload: 1,
                byte_len: 4,
            })
            .unwrap();
            let watch = || {
                let _ = waiters.wait(channel, semaphore, 2, Equal);
            };
            let check = sink.check_acquire(semaphore, 2, Equal, &watch).unwrap();
            assert_eq!((check.met, check.word), (false, 1));
            sink.finish().unwrap();
            assert!(waiters.wait(channel, semaphore, 2, Equal), "{behind}");
            assert_eq!(bridge.waited, waited);
        }
    }

    #[test]
    fn blend_only_change_emits_draw_delta_and_updates_back_snapshot() {
        use crate::maxwell::Maxwell3dDrawSnapshot;

        #[derive(Default)]
        struct CaptureBlendSink {
            blends: Vec<(bool, u32, [u32; 4])>,
        }
        impl Maxwell3dDrawSink for CaptureBlendSink {
            fn clear(
                &mut self,
                _cmd: &Maxwell3dClearSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn draw(
                &mut self,
                cmd: &Maxwell3dDrawSnapshot,
                _bus: &mut dyn GpuMemoryBus,
            ) -> Result<(), GpuExecError> {
                self.blends.push((
                    cmd.blend_states[0].enable,
                    cmd.blend_states[0].src_color_factor,
                    cmd.blend_color_bits,
                ));
                Ok(())
            }
        }

        struct CollectBridge {
            ram: Arc<Mutex<SharedTestRam>>,
            ops: Vec<BackOp>,
        }
        impl ConstantsMemory for CollectBridge {}

        impl FrontReadBridge for CollectBridge {
            fn send_batch(&mut self, ops: Vec<BackOp>, _end_seq: u64) -> Result<(), GpuExecError> {
                self.ops.extend(ops);
                Ok(())
            }
            fn back_consumed_seq(&self) -> u64 {
                0
            }
            fn wait_for_back_seq(&mut self, _target_seq: u64) -> Result<(), GpuExecError> {
                Ok(())
            }
            fn read_gpu_coherent(
                &mut self,
                gpu_va: GpuVAddr,
                dst: &mut [u8],
                _by: FrontRead,
            ) -> Result<(), GpuExecError> {
                let ram = self.ram.lock().unwrap();
                for (i, slot) in dst.iter_mut().enumerate() {
                    let p = ram.translate(gpu_va.get() + i as u64);
                    *slot = *ram.phys.get(&p).unwrap_or(&0);
                }
                Ok(())
            }
        }

        let ch = ChannelHandle::from_raw_parts(12, 1).unwrap();
        let mut front = MaxwellFrontExecutor::new(ch, GpuExecLimits::default()).unwrap();
        let mut back = MaxwellBackExecutor::with_shared_contexts(
            GpuExecLimits::default(),
            front.shared_turing_context(),
            Arc::new(Mutex::new(NativeQmdScheduler::default())),
            true,
        )
        .unwrap();

        let ram = Arc::new(Mutex::new(SharedTestRam::default()));
        let pb_va = 0x0082_0000_u64;
        let pb = vec![
            // Bind Maxwell 3D on subchannel 0.
            hdr(0, SubmissionMode::Increasing, puller_method::SET_OBJECT, 1),
            MaxwellEngineClass::Maxwell3d as u32,
            // Draw 1: blend enabled with src_color_factor = 2 (One).
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::BLEND_PER_TARGET_ENABLED,
                1,
            ),
            1,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::BLEND_ENABLE_BASE,
                1,
            ),
            1,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::BLEND_PER_TARGET_BASE + 2,
                1,
            ),
            2,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::BLEND_COLOR_BASE,
                1,
            ),
            0x3F80_0000,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            4,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_FIRST,
                2,
            ),
            0,
            3,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
            // Draw 2: ONLY blend registers change (src_color_factor = 5, blend_color[0] = 0.5).
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::BLEND_PER_TARGET_BASE + 2,
                1,
            ),
            5,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::BLEND_COLOR_BASE,
                1,
            ),
            0x3F00_0000,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_BEGIN, 1),
            4,
            hdr(
                0,
                SubmissionMode::Increasing,
                maxwell3d_reg::VERTEX_BUFFER_FIRST,
                2,
            ),
            0,
            3,
            hdr(0, SubmissionMode::Increasing, maxwell3d_reg::DRAW_END, 1),
            0,
        ];
        ram.lock().unwrap().write_words_va(pb_va, &pb);

        let mut bus = SharedRamBus {
            ram: Arc::clone(&ram),
        };
        let mut sink_3d = CaptureBlendSink::default();
        let mut sink_compute = NoopComputeSink;
        let mut collected: Vec<BackOp> = Vec::new();
        let mut bridge = CollectBridge {
            ram: Arc::clone(&ram),
            ops: Vec::new(),
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            front
                .submit_gpfifo(
                    WorkSeq::new(1),
                    &[gpfifo(pb_va, pb.len(), false)],
                    &mut sink,
                )
                .unwrap();
            let _ = sink.finish().unwrap();
        }
        collected.append(&mut bridge.ops);
        let base_count = collected
            .iter()
            .filter(|op| matches!(op, BackOp::DrawBase(_)))
            .count();
        let delta_count = collected
            .iter()
            .filter(|op| matches!(op, BackOp::DrawDelta(d) if d.blend_changed))
            .count();
        assert_eq!(
            base_count, 1,
            "blend-only change must NOT emit a second DrawBase"
        );
        assert_eq!(
            delta_count, 1,
            "blend-only change must emit DrawDelta with blend_changed=true"
        );

        let mut stats = SubmitStats::default();
        for op in collected {
            back.execute_op(
                op,
                &mut bus,
                &mut sink_3d,
                Some(&mut sink_compute),
                None,
                &mut stats,
            )
            .unwrap();
        }
        assert_eq!(
            sink_3d.blends,
            vec![
                (true, 2, [0x3F80_0000, 0, 0, 0]),
                (true, 5, [0x3F00_0000, 0, 0, 0]),
            ]
        );
    }

    #[test]
    fn non_writing_2d_compute_and_dma_query_report_preserve_acquire_fast_paths() {
        struct RecordingBridge {
            consumed: u64,
            waits: u64,
            batches: Vec<usize>,
            ram_word: u32,
        }
        impl ConstantsMemory for RecordingBridge {}

        impl FrontReadBridge for RecordingBridge {
            fn send_batch(&mut self, ops: Vec<BackOp>, end_seq: u64) -> Result<(), GpuExecError> {
                self.batches.push(ops.len());
                // Simulate GPUBack consuming only the initial 4-op primer immediately so we test
                // both anti-ping-pong batching and a real in-flight compute barrier wait.
                if end_seq <= 4 {
                    self.consumed = self.consumed.max(end_seq);
                }
                Ok(())
            }
            fn back_consumed_seq(&self) -> u64 {
                self.consumed
            }
            fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
                self.waits += 1;
                self.consumed = self.consumed.max(target_seq);
                Ok(())
            }
            fn read_gpu_coherent(
                &mut self,
                _gpu_va: GpuVAddr,
                dst: &mut [u8],
                _by: FrontRead,
            ) -> Result<(), GpuExecError> {
                let bytes = self.ram_word.to_le_bytes();
                for (d, s) in dst.iter_mut().zip(bytes.iter().cycle()) {
                    *d = *s;
                }
                Ok(())
            }
        }

        let mut bridge = RecordingBridge {
            consumed: 0,
            waits: 0,
            batches: Vec::new(),
            ram_word: 0x1234,
        };
        let mut pools = FrontRecyclePools::new();
        let mut seq = 0_u64;
        let sem_va = GpuVAddr::new(0x0040_0000);
        let ch = ChannelHandle::from_raw_parts(1, 1).unwrap();

        let diag = {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 128, false);
            // DmaQueryReport is an exact semaphore release and should satisfy Equal/Gequal fast path.
            let _ = sink
                .push_op(BackOp::DmaQueryReport(crate::maxwell::DmaQueryReport {
                    addr: sem_va,
                    payload: 77,
                    byte_len: ByteLen::new(4),
                    flush_enable: false,
                }))
                .unwrap();
            // Pure register setup writes on 2D and Compute must NOT trigger micro-batch primer
            // flushes.
            for i in 0..12_u32 {
                let _ = sink
                    .push_op(BackOp::ComputeMethod {
                        dispatch: crate::maxwell::EngineMethodDispatch {
                            class: MaxwellEngineClass::AmpereCompute,
                            subchannel: 1,
                            method: 0x0060,
                            argument: i,
                            is_last_call: true,
                        },
                        mme_snapshot: None,
                        front_applied_mme_upload: false,
                        turing_gob_swap: true,
                    })
                    .unwrap();
                let _ = sink
                    .push_op(BackOp::Fermi2dMethod {
                        pos: viberden_memory_model::WritePos::new(WorkSeq::new(1), i),
                        channel: ch,
                        dispatch: crate::maxwell::EngineMethodDispatch {
                            class: MaxwellEngineClass::Fermi2d,
                            subchannel: 2,
                            method: 0x0080,
                            argument: i,
                            is_last_call: true,
                        },
                        turing_gob_swap: true,
                    })
                    .unwrap();
            }
            assert!(
                sink.check_acquire(
                    sem_va,
                    77,
                    crate::maxwell::SemaphoreAcquireOp::Gequal,
                    &|| {}
                )
                .unwrap()
                .met
            );
            assert!(
                sink.check_acquire(
                    sem_va,
                    70,
                    crate::maxwell::SemaphoreAcquireOp::Gequal,
                    &|| {}
                )
                .unwrap()
                .met
            );
            assert_eq!(sink.diag().acquire_waits, 0);
            // Exactly 1 initial 4-op primer batch; the next 21 ops coalesce without micro-batching
            // even though the mock bridge immediately consumed the primer batch.
            assert_eq!(sink.diag().batches_sent, 1);

            // No acquire is ordered after what a dispatch writes: the release is still known.
            let _ = sink
                .push_op(BackOp::SemaphoreRelease {
                    addr: sem_va,
                    payload: 77,
                    byte_len: 4,
                })
                .unwrap();
            let _ = sink
                .push_op(BackOp::ComputeMethod {
                    dispatch: crate::maxwell::EngineMethodDispatch {
                        class: MaxwellEngineClass::AmpereCompute,
                        subchannel: 1,
                        method: maxwell_compute_reg::SEND_SIGNALING_PCAS_B,
                        argument: maxwell_compute_reg::SEND_SIGNALING_PCAS_B_SCHEDULE,
                        is_last_call: true,
                    },
                    mme_snapshot: None,
                    front_applied_mme_upload: false,
                    turing_gob_swap: true,
                })
                .unwrap();
            let check = sink
                .check_acquire(
                    sem_va,
                    77,
                    crate::maxwell::SemaphoreAcquireOp::Equal,
                    &|| {},
                )
                .unwrap();
            assert!(check.met);
            assert_eq!(sink.diag().acquire_waits, 0);
            // The dispatch may release another value, so an acquire of one waits for it.
            assert!(
                sink.check_acquire(
                    sem_va,
                    0x1234,
                    crate::maxwell::SemaphoreAcquireOp::Equal,
                    &|| {}
                )
                .unwrap()
                .met
            );
            sink.finish().unwrap()
        };

        assert_eq!(bridge.waits, 1);
        assert_eq!(diag.acquire_waits, 1);
        assert_eq!(diag.acquire_waits_other_value, 1);
        assert_eq!(diag.acquires_met_in_queue, 1);
        assert_eq!(diag.acquires_met_in_memory, 2);
    }

    #[test]
    fn cpu_memory_sync_emitted_only_for_ram_satisfied_acquires() {
        use crate::maxwell::SemaphoreAcquireOp;

        struct RecordingBridge {
            consumed: u64,
            ram: BTreeMap<u64, u32>,
            sent: Vec<BackOp>,
        }
        impl ConstantsMemory for RecordingBridge {}

        impl FrontReadBridge for RecordingBridge {
            fn send_batch(&mut self, ops: Vec<BackOp>, _end_seq: u64) -> Result<(), GpuExecError> {
                self.sent.extend(ops);
                Ok(())
            }
            fn back_consumed_seq(&self) -> u64 {
                self.consumed
            }
            fn wait_for_back_seq(&mut self, target_seq: u64) -> Result<(), GpuExecError> {
                self.consumed = self.consumed.max(target_seq);
                Ok(())
            }
            fn read_gpu_coherent(
                &mut self,
                gpu_va: GpuVAddr,
                dst: &mut [u8],
                _by: FrontRead,
            ) -> Result<(), GpuExecError> {
                let w = self.ram.get(&gpu_va.get()).copied().unwrap_or(0);
                dst.copy_from_slice(&w.to_le_bytes());
                Ok(())
            }
        }

        let sem_q = GpuVAddr::new(0x5523_9000);
        let sem_m = GpuVAddr::new(0x5523_9010);
        let mut bridge = RecordingBridge {
            consumed: 0,
            ram: BTreeMap::from([(sem_m.get(), 42)]),
            sent: Vec::new(),
        };
        let mut seq = 0u64;
        let mut pools = FrontRecyclePools::default();
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            // 1) Satisfied in-queue: must NOT emit CpuMemorySync.
            sink.push_op(BackOp::SemaphoreRelease {
                addr: sem_q,
                payload: 7,
                byte_len: 4,
            })
            .unwrap();
            assert!(
                sink.check_acquire(sem_q, 7, SemaphoreAcquireOp::Equal, &|| {})
                    .unwrap()
                    .met
            );
            sink.flush_pending().unwrap();
        }
        let syncs_after_queue = bridge
            .sent
            .iter()
            .filter(|op| matches!(op, BackOp::CpuMemorySync))
            .count();
        assert_eq!(syncs_after_queue, 0);

        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            // 2) Satisfied by reading guest RAM: MUST emit CpuMemorySync.
            assert!(
                sink.check_acquire(sem_m, 42, SemaphoreAcquireOp::Equal, &|| {})
                    .unwrap()
                    .met
            );
            sink.flush_pending().unwrap();
        }
        let syncs_after_mem = bridge
            .sent
            .iter()
            .filter(|op| matches!(op, BackOp::CpuMemorySync))
            .count();
        assert_eq!(syncs_after_mem, 1);

        // 3) Back-to-back RAM-satisfied acquires must coalesce to a single CpuMemorySync;
        //    an intervening op resets coalescing so the next acquire emits a fresh one.
        bridge.sent.clear();
        {
            let mut sink = QueuedBackOpSink::new(&mut bridge, &mut pools, &mut seq, 64, false);
            assert!(
                sink.check_acquire(sem_m, 42, SemaphoreAcquireOp::Equal, &|| {})
                    .unwrap()
                    .met
            );
            assert!(
                sink.check_acquire(sem_m, 42, SemaphoreAcquireOp::Equal, &|| {})
                    .unwrap()
                    .met
            );
            sink.push_op(BackOp::SyncpointIncrement { id: 1 }).unwrap();
            assert!(
                sink.check_acquire(sem_m, 42, SemaphoreAcquireOp::Equal, &|| {})
                    .unwrap()
                    .met
            );
            sink.flush_pending().unwrap();
        }
        let syncs_coalesced = bridge
            .sent
            .iter()
            .filter(|op| matches!(op, BackOp::CpuMemorySync))
            .count();
        assert_eq!(syncs_coalesced, 2);
    }
}
