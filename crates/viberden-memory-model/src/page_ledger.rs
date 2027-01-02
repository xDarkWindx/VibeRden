//! Session-owned [`PageLedger`] with separated domains and host-page protection (`docs/architecture.md` §7.2, §15).
//!
//! Enforces five structural invariants:
//! 1. Logical guest state lives on 4 KiB [`PageIndex`] records separated by domain (`Buffer` vs
//!    `Image` for watches/live resources; `BufferProducer` / `ImageProducer` / `QueryProducer` for
//!    GPU producers), while physical host protection runs on runtime-probed [`HostPageSize`] (4, 16,
//!    or 64 KiB).
//! 2. `Producer` and `Landing` pages never degrade to `Quiet` on CPU/HLE writes (`land-first`).
//! 3. GPU producer disarming requires matching arm generation and confirmed [`WorkSeq`].
//! 4. Page ownership uses explicit reference counts (`u32`), never single-owner bits.
//! 5. Host protection transitions are coalesced across contiguous [`HostPageIndex`] runs and no-ops
//!    are skipped and counted.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_policy::ReadTrapMode;
use viberden_types::{
    BufferHandle, ByteLen, ContentEpoch, FrameId, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr,
    HostPageIndex, HostPageSize, ImageHandle, MappingEpoch, PageIndex, QueryHandle, SpanSegment,
    VisibilityState, WorkSeq,
};

use crate::address_space::{AddressSpace, StaleSpanError, ValidatedSpan, VirtualAddress};
use crate::page_owners::{OwnersByPage, RemoveOutcome};
use crate::page_stamps::{PageStampMirror, settle};

/// Number of 4 KiB guest pages allocated per demand chunk (4 MiB guest span per chunk).
pub const PAGE_LEDGER_CHUNK_PAGES: usize = 1024;

/// Maximum retained per-session recovery producer discard audit records (`docs/architecture.md` §2).
///
/// Exact totals always remain monotonic in [`PageLedgerCounters::recovery_producer_discards`] and
/// [`PageLedgerCounters::recovery_discarded_bytes`].
pub const MAX_RECOVERY_DISCARD_RECORDS: usize = 64;

const CHUNK_PAGES_U64: u64 = PAGE_LEDGER_CHUNK_PAGES as u64;

/// Shared lock-free monotonic [`ContentEpoch`] generator (`docs/architecture.md` §5.2, §7.2).
///
/// Shared across [`PageLedger`] and CPU/HLE write loggers so writes stamped outside the ledger
/// remain ordered on the exact same monotonic timeline as `PageLedger` guest RAM writes.
/// Reserved high bit in [`PageLedger::packed_page_stamp`] indicating that the page has an
/// active GPU producer or in-flight readback landing covering bytes not exempted by
/// `stamped_beside_producer`.
pub const PAGE_STAMP_GPU_DIRTY_BIT: u64 = 1_u64 << 63;

/// Bit of [`PageLedger::packed_page_stamp`] of a page that only the holder of the coherence gate
/// may write: a cache watches it (`Armed`), or a producer holds any byte of it, those too that the
/// page was stamped beside.
pub const PAGE_STAMP_CLOSED_BIT: u64 = 1_u64 << 62;

/// Bit of [`PageLedger::packed_page_stamp`] indicating the host fastmem PTE was left closed after
/// a producer disarmed (`left_closed`). CPU software reads still fall through to reopen the PTE,
/// while ungated GPU inline writes directly to backing DRAM can proceed without the coherence gate.
pub const PAGE_STAMP_LEFT_CLOSED_BIT: u64 = 1_u64 << 61;

/// Mask extracting the monotonic [`ContentEpoch`] from [`PageLedger::packed_page_stamp`].
pub const PAGE_STAMP_EPOCH_MASK: u64 =
    !(PAGE_STAMP_GPU_DIRTY_BIT | PAGE_STAMP_CLOSED_BIT | PAGE_STAMP_LEFT_CLOSED_BIT);

/// Shared monotonic session clock generating strictly increasing [`ContentEpoch`] values.
#[derive(Debug, Clone)]
pub struct ContentEpochClock(Arc<AtomicU64>);

impl Default for ContentEpochClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ContentEpochClock {
    /// Creates a clean session clock starting at [`ContentEpoch::ZERO`].
    #[must_use]
    pub fn new() -> Self {
        Self(Arc::new(AtomicU64::new(ContentEpoch::ZERO.get())))
    }

    /// Reads the current monotonic [`ContentEpoch`] with `Acquire` ordering.
    #[must_use]
    pub fn current(&self) -> ContentEpoch {
        ContentEpoch::new(self.0.load(Ordering::Acquire))
    }

    /// Advances the shared clock by 1, returning `EpochExhausted` before colliding with
    /// [`PAGE_STAMP_CLOSED_BIT`].
    pub fn advance(&self) -> Result<ContentEpoch, PageLedgerError> {
        let prev = self
            .0
            .try_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                let next = cur.checked_add(1)?;
                (next <= PAGE_STAMP_EPOCH_MASK).then_some(next)
            })
            .map_err(|_| PageLedgerError::EpochExhausted)?;
        Ok(ContentEpoch::new(prev.saturating_add(1)))
    }

    #[cfg(test)]
    pub(crate) fn set_for_test(&self, epoch: ContentEpoch) {
        self.0.store(epoch.get(), Ordering::Release);
    }
}

/// Cache / write-watch resource domain (`docs/architecture.md` §7.2).
///
/// Buffer writes never invalidate or stall the texture cache and vice versa.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceDomain {
    /// Vertex, index, uniform, or storage buffer cache.
    Buffer,
    /// Render target, sampled texture, or storage image cache.
    Image,
}

/// Identifies a resource registration owner for idempotent write-watches (`docs/architecture.md` §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResourceOwner {
    /// Buffer resource owning a write-watch range.
    Buffer(BufferHandle),
    /// Image resource owning a write-watch range.
    Image(ImageHandle),
}

impl ResourceOwner {
    /// Returns the cache domain corresponding to this resource owner.
    #[must_use]
    pub const fn domain(self) -> ResourceDomain {
        match self {
            Self::Buffer(_) => ResourceDomain::Buffer,
            Self::Image(_) => ResourceDomain::Image,
        }
    }
}

/// GPU producer sub-domain for `gpu_producer` tracking (`docs/architecture.md` §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProducerDomain {
    /// GPU wrote to a buffer (storage/copy/transform-feedback).
    BufferProducer,
    /// GPU wrote to an image (color/depth render target or storage image).
    ImageProducer,
    /// GPU wrote a query report.
    QueryProducer,
}

/// Identifies a GPU producer resource owner for extent-granular tracking (`docs/architecture.md` §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ProducerOwner {
    /// Buffer written by the GPU (storage/copy/transform-feedback).
    Buffer(BufferHandle),
    /// Image written by the GPU (render target / storage image).
    Image(ImageHandle),
    /// Query pool report written by the GPU.
    Query(QueryHandle),
}

impl ProducerOwner {
    /// Returns the [`ProducerDomain`] corresponding to this owner.
    #[must_use]
    pub const fn domain(self) -> ProducerDomain {
        match self {
            Self::Buffer(_) => ProducerDomain::BufferProducer,
            Self::Image(_) => ProducerDomain::ImageProducer,
            Self::Query(_) => ProducerDomain::QueryProducer,
        }
    }
}

/// Internal lexicographical GPU write position `(WorkSeq, op_ordinal)` (`docs/architecture.md` §7.3).
///
/// Distinguishes multiple GPU operations emitted within a single `WorkSeq` submit without altering
/// the `.vrtrace` v1 wire format.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[derive(viberden_state::SaveState)]
pub struct WritePos {
    /// Guest submission order (`WorkSeq`).
    pub work_seq: WorkSeq,
    /// Operation ordinal within `work_seq`.
    pub op_ordinal: u32,
}

impl WritePos {
    /// Sentinel zero write position `(WorkSeq(0), 0)`.
    pub const ZERO: Self = Self {
        work_seq: WorkSeq::ZERO,
        op_ordinal: 0,
    };

    /// Constructs a write position `(work_seq, op_ordinal)`.
    #[must_use]
    pub const fn new(work_seq: WorkSeq, op_ordinal: u32) -> Self {
        Self {
            work_seq,
            op_ordinal,
        }
    }

    /// Returns the end-of-submit ceiling `(work_seq, u32::MAX)` covering all operations in `work_seq`.
    #[must_use]
    pub const fn submit_end(work_seq: WorkSeq) -> Self {
        Self {
            work_seq,
            op_ordinal: u32::MAX,
        }
    }
}

impl fmt::Display for WritePos {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.work_seq.get(), self.op_ordinal)
    }
}

/// Disjoint byte-range GPU producer extent tracked per owner (`docs/architecture.md` §7.2–§7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProducerExtent {
    /// Owner resource of this producer write.
    pub owner: ProducerOwner,
    /// Starting guest physical address of the producer byte range.
    pub paddr: GuestPAddr,
    /// Non-zero byte length of the producer extent.
    pub len: ByteLen,
    /// Full lexicographical GPU write position `(WorkSeq, op_ordinal)` when produced.
    pub write_pos: WritePos,
    /// Host fence expected to complete this extent.
    pub fence_seq: GpuFenceSeq,
    /// Monotonic ledger arm generation stamped when this extent was armed.
    pub arm_gen: u64,
}

impl ProducerExtent {
    /// Returns the [`ProducerDomain`] corresponding to this extent's owner.
    #[must_use]
    pub const fn domain(self) -> ProducerDomain {
        self.owner.domain()
    }

    /// Returns the submission-level [`WorkSeq`] of this extent.
    #[must_use]
    pub const fn work_seq(self) -> WorkSeq {
        self.write_pos.work_seq
    }

    /// Returns the exclusive end guest physical byte address of this extent.
    #[must_use]
    pub const fn end_paddr(self) -> u64 {
        self.paddr.get().saturating_add(self.len.get())
    }
}

/// Per-guest-page protection state machine (`docs/architecture.md` §7.2).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageProtectionState {
    /// No write-watch and no active GPU producer (`ReadWrite`).
    #[default]
    Untracked,
    /// Write-watch armed (`ReadOnly`); first CPU write transitions to `Quiet`.
    Armed,
    /// CPU write observed since last GPU arm (`ReadWrite`); stays `Quiet` until GPU re-arms.
    Quiet,
    /// Reserved state for pages re-written every frame under [`PageRewatchConfig::Learned`]
    /// (`ReadWrite`; consumers always re-read guest RAM and never have an active GPU producer).
    Volatile,
    /// Page holds unlanded GPU producer output (`NoAccess` on fastmem).
    Producer,
    /// GPU readback is in flight for the given [`GpuFenceSeq`] (`NoAccess` until landed).
    Landing(GpuFenceSeq),
}

impl PageProtectionState {
    /// Returns the host-page protection required by this logical guest page.
    #[must_use]
    pub const fn required_host_access(self) -> HostPageAccess {
        match self {
            Self::Untracked | Self::Quiet | Self::Volatile => HostPageAccess::ReadWrite,
            Self::Armed => HostPageAccess::ReadOnly,
            Self::Producer | Self::Landing(_) => HostPageAccess::NoAccess,
        }
    }

    /// Returns `true` when the page is in [`Self::Producer`] or [`Self::Landing`].
    #[must_use]
    pub const fn is_producer_or_landing(self) -> bool {
        matches!(self, Self::Producer | Self::Landing(_))
    }
}

/// Effective protection permission for a runtime-probed OS host page (`HostPageIndex`).
///
/// Ordered strictly from least restrictive ([`Self::ReadWrite`]) to most restrictive
/// ([`Self::NoAccess`]).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HostPageAccess {
    /// CPU fastmem may read and write directly.
    #[default]
    ReadWrite,
    /// CPU fastmem may read, but writes trap (`Armed` write-watch).
    ReadOnly,
    /// CPU fastmem reads and writes both trap (`Producer` or `Landing`).
    NoAccess,
}

impl HostPageAccess {
    /// Returns the stricter of two host access permissions required by sibling guest pages.
    #[must_use]
    pub fn strictest(self, other: Self) -> Self {
        self.max(other)
    }
}

/// One contiguous run of host protection pages sharing the same target [`HostPageAccess`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProtectionTransition {
    /// First host page in the contiguous run.
    pub start_host_page: HostPageIndex,
    /// Number of consecutive host pages (`>= 1`).
    pub host_page_count: u64,
    /// Target OS protection permission.
    pub access: HostPageAccess,
}

/// Coalesced host-page protection updates produced by a [`PageLedger`] state transition.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ProtectionBatch {
    /// Minimal contiguous transitions to hand to the OS memory backend.
    pub transitions: Vec<ProtectionTransition>,
    /// Number of affected host pages whose required permission already matched current state.
    pub skipped_noop_host_pages: u64,
}

impl ProtectionBatch {
    /// Returns `true` when zero host protection calls need to be issued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }

    /// Returns the coalesced transitions slice.
    #[must_use]
    pub fn transitions(&self) -> &[ProtectionTransition] {
        &self.transitions
    }

    /// Returns how many affected host pages were skipped because their permission was unchanged.
    #[must_use]
    pub const fn skipped_noop_host_pages(&self) -> u64 {
        self.skipped_noop_host_pages
    }

    fn push_host_page(&mut self, host_page: HostPageIndex, access: HostPageAccess) {
        if let Some(last) = self.transitions.last_mut()
            && last.access == access
            && last
                .start_host_page
                .get()
                .saturating_add(last.host_page_count)
                == host_page.get()
        {
            last.host_page_count = last.host_page_count.saturating_add(1);
            return;
        }
        self.transitions.push(ProtectionTransition {
            start_host_page: host_page,
            host_page_count: 1,
            access,
        });
    }

    /// Appends transitions and no-op counts from `other`, coalescing across the boundary when contiguous.
    pub fn merge_from(&mut self, other: &Self) {
        self.skipped_noop_host_pages = self
            .skipped_noop_host_pages
            .saturating_add(other.skipped_noop_host_pages);
        for &tr in &other.transitions {
            if let Some(last) = self.transitions.last_mut()
                && last.access == tr.access
                && last
                    .start_host_page
                    .get()
                    .saturating_add(last.host_page_count)
                    == tr.start_host_page.get()
            {
                last.host_page_count = last.host_page_count.saturating_add(tr.host_page_count);
            } else {
                self.transitions.push(tr);
            }
        }
    }
}

/// Eligibility of a guest range for host-page fastmem protection (`docs/architecture.md` §15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostMappingEligibility {
    /// Range aligns cleanly to the probed [`HostPageSize`] and may use fastmem page protection.
    FastmemEligible,
    /// Range does not align to [`HostPageSize`] (e.g. 4 KiB guest region on a 16 KiB host) and
    /// falls back to the reference software MMU path.
    SoftwareMmuFallback {
        /// Probed host page size that rejected fastmem alignment.
        host_page_size: HostPageSize,
    },
}

/// Configuration for the reserved `Volatile` write-watch optimization (`docs/architecture.md` §7.2).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageRewatchConfig {
    /// Exact mode: always re-arms pages on GPU use and never promotes to `Volatile`.
    #[default]
    Always,
    /// Learned mode: promotes a non-producer page to `Volatile` after `K` consecutive written
    /// frames and demotes it back after `M` clean frames without CPU writes.
    Learned {
        /// Consecutive re-arm + CPU-write frames required to enter `Volatile` (`>= 1`).
        promote_after_consecutive_frames: u32,
        /// Clean frames without writes required to leave `Volatile` (`>= 1`).
        demote_after_quiet_frames: u32,
    },
}

impl PageRewatchConfig {
    /// Validates and constructs a [`Self::Learned`] configuration, rejecting zero thresholds.
    pub const fn learned(
        promote_after_consecutive_frames: u32,
        demote_after_quiet_frames: u32,
    ) -> Result<Self, PageLedgerError> {
        if promote_after_consecutive_frames == 0 || demote_after_quiet_frames == 0 {
            return Err(PageLedgerError::InvalidRewatchThreshold);
        }
        Ok(Self::Learned {
            promote_after_consecutive_frames,
            demote_after_quiet_frames,
        })
    }
}

/// Authoritative write source entering [`PageLedger::record_guest_ram_write`] (§7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EmulatorWriteKind {
    /// Guest CPU write observed via trap/MMU callback.
    CpuTrapWrite,
    /// Host HLE service writing via `GuestPtr<T>`.
    HleServiceWrite,
    /// GPU query report written to guest RAM.
    QueryReport,
    /// GPU semaphore payload release written to guest RAM.
    SemaphoreRelease,
    /// DMA / copy engine write into guest RAM.
    DmaWrite,
    /// Inline-to-memory GPU write into guest RAM.
    InlineToMemory,
    /// Safe GPU -> host readback landing into guest RAM.
    ReadbackLanding,
    /// Kernel zero-fill on memory map.
    KernelZeroOnMap,
    /// Kernel zero/invalidation on memory free or unmap.
    KernelFreeOrUnmap,
}

/// Token issued when arming a page as a GPU producer; required to disarm safely (Rule 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProducerArmToken {
    /// Target 4 KiB guest page index.
    pub page: PageIndex,
    /// Specific resource owner armed by this token.
    pub owner: ProducerOwner,
    /// Generation stamped on `owner` at arm time.
    pub arm_gen: u64,
    /// Full lexicographical GPU write position `(WorkSeq, op_ordinal)` at arm time.
    pub write_pos: WritePos,
    /// Physical host fence expected to complete this write.
    pub fence_seq: GpuFenceSeq,
}

impl ProducerArmToken {
    /// Returns the [`ProducerDomain`] corresponding to this token's owner.
    #[must_use]
    pub const fn domain(self) -> ProducerDomain {
        self.owner.domain()
    }

    /// Returns the submission-level [`WorkSeq`] of this token.
    #[must_use]
    pub const fn work_seq(self) -> WorkSeq {
        self.write_pos.work_seq
    }
}

/// Result of attempting to disarm a GPU producer page with [`ProducerArmToken`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisarmOutcome {
    /// Token matched current generation and `WorkSeq`; slot cleared.
    Disarmed {
        /// `true` if another [`ProducerOwner`] or newer extent still holds an active producer on this page.
        page_still_producer: bool,
        /// Host protection updates (empty while `page_still_producer == true`).
        protection_batch: ProtectionBatch,
    },
    /// A newer GPU write superseded this token (`arm_gen` or `WorkSeq` mismatch); kept `Producer`.
    StaleSuperseded {
        /// Active generation on the page's producer slot.
        current_arm_gen: u64,
        /// Latest [`WorkSeq`] recorded on the page's producer slot.
        latest_work_seq: WorkSeq,
    },
    /// No active producer existed on that domain when disarm was attempted.
    NotActive,
}

/// Outcome of [`PageLedger::arm_ro_and_snapshot_pages`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmRoPagesOutcome {
    /// Every page is watched, either `Armed` or, beside a producer of other bytes, already
    /// `NoAccess`; returns pages whose protection state changed and all
    /// `(PageIndex, ContentEpoch)` snapshots.
    Armed {
        /// Pages that transitioned into `Armed` and require fastmem protection synchronization.
        changed_pages: Vec<PageIndex>,
        /// Snapshot of `(PageIndex, ContentEpoch)` for every input page.
        stamps: Vec<(PageIndex, ContentEpoch)>,
    },
    /// At least one page is `Volatile`; no pages were mutated.
    Volatile,
    /// A GPU producer holds at least one of the bytes asked for; no pages were mutated.
    ProducerBlocked,
}

/// Outcome of [`PageLedger::arm_ro_and_snapshot_pages_partial`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArmRoPartialOutcome {
    /// Non-volatile pages were armed (or kept beside disjoint producers); `unarmed_volatile` lists
    /// the skipped `Volatile` pages (`len <= max_volatile`), and `producer_pages` lists producer
    /// pages accepted by `allow_producer` (left with `PAGE_STAMP_GPU_DIRTY_BIT` intact).
    Armed {
        /// Pages that transitioned into `Armed` and require fastmem protection synchronization.
        changed_pages: Vec<PageIndex>,
        /// Snapshot of `(PageIndex, ContentEpoch)` for every non-volatile, non-overlapping page.
        stamps: Vec<(PageIndex, ContentEpoch)>,
        /// `Volatile` pages left unarmed so the caller can byte-compare them.
        unarmed_volatile: Vec<PageIndex>,
        /// Producer pages whose overlapping owners were accepted by `allow_producer`.
        producer_pages: Vec<PageIndex>,
    },
    /// More than `max_volatile` pages were `Volatile`; no pages were mutated.
    TooManyVolatile {
        /// Total `Volatile` pages seen across the input slice.
        volatile_pages: usize,
        /// Total pages in the input slice.
        total_pages: usize,
    },
    /// A GPU producer holds at least one of the bytes asked for; no pages were mutated.
    ProducerBlocked,
}

/// Result of [`PageLedger::record_guest_ram_write`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CpuWriteOutcome {
    /// Write recorded, `ContentEpoch` bumped, and host transitions computed.
    Applied {
        /// `true` if at least one written page carried a buffer write-watch.
        affected_buffers: bool,
        /// `true` if at least one written page carried an image write-watch.
        affected_images: bool,
        /// Highest resulting [`ContentEpoch`] across the written range.
        latest_content_epoch: ContentEpoch,
        /// Coalesced host protection updates.
        protection_batch: ProtectionBatch,
    },
    /// Write hit a `Producer` or `Landing` page in `land-first` (`exact`) mode; no page mutated.
    BlockedByProducer {
        /// First encountered producer page blocking direct overwrite.
        page: PageIndex,
        /// Fence sequence the caller must wait and land before retrying the write.
        fence_seq: GpuFenceSeq,
        /// Latest GPU work sequence on that page.
        work_seq: WorkSeq,
    },
}

/// Read-only snapshot of one GPU producer domain slot on a guest page.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProducerSlotSnapshot {
    /// Active reference count of overlapping GPU writes in this domain.
    pub active_count: u32,
    /// Generation bumped on each producer arm; prevents stale readbacks from disarming newer writes.
    pub arm_gen: u64,
    /// Latest guest command sequence that produced data in this domain.
    pub latest_work_seq: WorkSeq,
    /// Latest host fence associated with this domain's producer writes.
    pub latest_fence_seq: GpuFenceSeq,
}

/// Separated per-fact snapshot of a single 4 KiB guest page (`docs/architecture.md` §4.2, §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageSnapshot {
    /// Protection state machine state.
    pub protection_state: PageProtectionState,
    /// Host/device authoritative copy visibility (Fact 10).
    pub visibility: VisibilityState,
    /// Byte content mutation epoch (Fact 1).
    pub content_epoch: ContentEpoch,
    /// Address-space mapping epoch (Fact 2).
    pub mapping_epoch: MappingEpoch,
    /// Live buffer resource count on this page.
    pub live_buffers: u32,
    /// Live image resource count on this page.
    pub live_images: u32,
    /// Buffer write-watch reference count on this page.
    pub watch_buffers: u32,
    /// Image write-watch reference count on this page.
    pub watch_images: u32,
    /// Active buffer producer tracking.
    pub buffer_producer: ProducerSlotSnapshot,
    /// Active image producer tracking.
    pub image_producer: ProducerSlotSnapshot,
    /// Active query producer tracking.
    pub query_producer: ProducerSlotSnapshot,
    /// Guest RAM has the bytes of the producers too, until one of them writes again.
    pub producers_in_ram: bool,
    /// The last producer has gone, and the page stays closed until the CPU wants it.
    pub left_closed: bool,
}

impl PageSnapshot {
    /// Returns `true` when any GPU producer domain has an active reference on this page.
    #[must_use]
    pub const fn has_any_producer(&self) -> bool {
        self.buffer_producer.active_count > 0
            || self.image_producer.active_count > 0
            || self.query_producer.active_count > 0
    }

    /// Returns `true` when either buffer or image write-watch is registered on this page.
    #[must_use]
    pub const fn has_any_watch(&self) -> bool {
        self.watch_buffers > 0 || self.watch_images > 0
    }

    /// Returns `true` when any live buffer or image covers this page.
    #[must_use]
    pub const fn has_live_resources(&self) -> bool {
        self.live_buffers > 0 || self.live_images > 0
    }

    /// What the CPU may do on this page without anyone's help.
    #[must_use]
    pub const fn cpu_access(&self) -> HostPageAccess {
        if self.producers_in_ram && matches!(self.protection_state, PageProtectionState::Producer) {
            HostPageAccess::ReadOnly
        } else if self.left_closed {
            HostPageAccess::NoAccess
        } else {
            self.protection_state.required_host_access()
        }
    }

    /// Returns the snapshot for one specific [`ProducerDomain`].
    #[must_use]
    pub const fn producer_slot(&self, domain: ProducerDomain) -> ProducerSlotSnapshot {
        match domain {
            ProducerDomain::BufferProducer => self.buffer_producer,
            ProducerDomain::ImageProducer => self.image_producer,
            ProducerDomain::QueryProducer => self.query_producer,
        }
    }

    /// Returns the highest [`WorkSeq`] across active producer domains, if any domain is active.
    #[must_use]
    pub const fn max_producer_work_seq(&self) -> Option<WorkSeq> {
        let mut best: Option<u64> = None;
        best = max_active_u64(
            best,
            self.buffer_producer.active_count,
            self.buffer_producer.latest_work_seq.get(),
        );
        best = max_active_u64(
            best,
            self.image_producer.active_count,
            self.image_producer.latest_work_seq.get(),
        );
        best = max_active_u64(
            best,
            self.query_producer.active_count,
            self.query_producer.latest_work_seq.get(),
        );
        match best {
            Some(v) => Some(WorkSeq::new(v)),
            None => None,
        }
    }

    /// Returns the highest [`GpuFenceSeq`] across active producer domains, if any domain is active.
    #[must_use]
    pub const fn max_producer_fence_seq(&self) -> Option<GpuFenceSeq> {
        let mut best: Option<u64> = None;
        best = max_active_u64(
            best,
            self.buffer_producer.active_count,
            self.buffer_producer.latest_fence_seq.get(),
        );
        best = max_active_u64(
            best,
            self.image_producer.active_count,
            self.image_producer.latest_fence_seq.get(),
        );
        best = max_active_u64(
            best,
            self.query_producer.active_count,
            self.query_producer.latest_fence_seq.get(),
        );
        match best {
            Some(v) => Some(GpuFenceSeq::new(v)),
            None => None,
        }
    }

    /// Returns the effective fence sequence a reader/writer must wait on (`max(landing, producer)`).
    #[must_use]
    pub fn effective_wait_fence_seq(&self) -> Option<GpuFenceSeq> {
        let prod = self.max_producer_fence_seq();
        match self.protection_state {
            PageProtectionState::Landing(landing_fence) => Some(prod.map_or(landing_fence, |p| {
                GpuFenceSeq::new(landing_fence.get().max(p.get()))
            })),
            PageProtectionState::Producer
            | PageProtectionState::Untracked
            | PageProtectionState::Armed
            | PageProtectionState::Quiet
            | PageProtectionState::Volatile => prod,
        }
    }

    /// Returns `true` when this page is in `Volatile` state and consumers must re-read guest RAM.
    #[must_use]
    pub const fn requires_reread(&self) -> bool {
        matches!(self.protection_state, PageProtectionState::Volatile)
    }
}

const fn max_active_u64(current: Option<u64>, active_count: u32, candidate: u64) -> Option<u64> {
    if active_count == 0 {
        return current;
    }
    match current {
        Some(prev) if prev >= candidate => Some(prev),
        _ => Some(candidate),
    }
}

/// Explicit lifecycle/recovery reason authorizing discarding unlanded GPU producer bytes
/// (`PRINCIPLES.md`, `docs/architecture.md` §7.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProducerDiscardReason {
    /// Session teardown at the shutdown boundary.
    SessionShutdown,
    /// Recovery after unrecoverable GPU device loss.
    DeviceLostRecovery,
    /// Declared policy eviction mitigation with alarm.
    PolicyEvictionRecovery,
}

/// Audit record logged when unlanded GPU producer bytes are explicitly discarded in recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProducerDiscardRecord {
    /// Producer owner whose unlanded extents were discarded.
    pub owner: ProducerOwner,
    /// Authorized recovery reason.
    pub reason: ProducerDiscardReason,
    /// Total unlanded producer bytes discarded for `owner`.
    pub discarded_bytes: ByteLen,
}

/// Outcome of [`PageLedger::discard_producer_owner_for_recovery`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ProducerDiscardOutcome {
    /// Total unlanded producer bytes discarded (`ByteLen::ZERO` when `owner` had no live extents).
    pub discarded_bytes: ByteLen,
    /// Coalesced host-page protection updates resulting from clearing `owner`.
    pub protection_batch: ProtectionBatch,
}

/// Diagnostic and invariant counters maintained inside [`PageLedger`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageLedgerCounters {
    /// Host pages skipped because their required access already matched current protection.
    pub noop_protection_skips: u64,
    /// Disarm attempts rejected due to stale generation or superseded [`WorkSeq`].
    pub stale_disarm_rejections: u64,
    /// CPU/HLE writes blocked from turning a `Producer`/`Landing` page into `Quiet`.
    pub producer_quiet_rejections: u64,
    /// Unaligned guest ranges routed to software MMU instead of fastmem host protection.
    pub software_mmu_alignment_fallbacks: u64,
    /// Pages promoted into [`PageProtectionState::Volatile`].
    pub volatile_promotions: u64,
    /// Pages demoted out of [`PageProtectionState::Volatile`] after quiet frames.
    pub volatile_demotions: u64,
    /// Non-empty recovery discards of unlanded GPU producer owners.
    pub recovery_producer_discards: u64,
    /// Cumulative unlanded GPU producer bytes discarded in recovery.
    pub recovery_discarded_bytes: u64,
    /// Pages that stayed closed when their last producer went.
    pub pages_left_closed: u64,
}

/// Structured error returned by [`PageLedger`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageLedgerError {
    /// Ledger cannot cover zero guest pages.
    ZeroTotalPages,
    /// `Learned` promote/demote frame thresholds must be `>= 1`.
    InvalidRewatchThreshold,
    /// Guest page index exceeded configured `total_guest_pages`.
    PageOutOfBounds {
        /// Offending guest page index.
        page: PageIndex,
        /// Configured total guest page count.
        total_pages: u64,
    },
    /// Byte range `paddr + len` overflowed `u64`.
    RangeOverflow {
        /// Starting guest physical address.
        paddr: GuestPAddr,
        /// Requested byte length.
        len: ByteLen,
    },
    /// Range length cannot be zero.
    EmptyRange,
    /// Reference count on a page reached `u32::MAX` and cannot increment without wrap.
    RefCountOverflow {
        /// Offending guest page index.
        page: PageIndex,
    },
    /// Reference count underflowed while decrementing an owner/watch count already at zero.
    RefCountUnderflow {
        /// Offending guest page index.
        page: PageIndex,
    },
    /// A `u64` epoch or generation counter reached `u64::MAX`.
    EpochExhausted,
    /// `begin_landing` was called on a page without an active GPU producer.
    NotProducerPage {
        /// Guest page index lacking an active producer.
        page: PageIndex,
    },
    /// Two overlapping GPU writes shared the exact same `(WorkSeq, op_ordinal)` write position
    /// and therefore lacked a representable order (`docs/architecture.md` §7.3).
    AmbiguousWriteOrder {
        /// Owner attempting the conflicting producer write.
        owner: ProducerOwner,
        /// Existing live owner on the overlapping bytes, or `None` if already landed.
        conflicting_owner: Option<ProducerOwner>,
        /// Ambiguous write position shared by both writes.
        write_pos: WritePos,
        /// First overlapping guest physical byte address.
        paddr: GuestPAddr,
    },
    /// [`ValidatedSpan`] failed current `AddressSpace` / `MappingEpoch` revalidation (`§7.1`).
    StaleSpan(StaleSpanError),
    /// Exact-path producer removal was attempted while `owner` still holds unlanded GPU bytes.
    UnlandedProducerBytes {
        /// Producer owner that still holds live extents.
        owner: ProducerOwner,
        /// Sum of unlanded producer extent lengths still held by `owner`.
        remaining_bytes: ByteLen,
    },
    /// Producer write position cannot be `WritePos::ZERO` (reserved as the unlanded sentinel).
    InvalidWritePos,
    /// Same producer attempted to register an older `(WorkSeq, op_ordinal)` over bytes already
    /// owned by a newer live write of that same producer (`§7.3`).
    RegressedWritePos {
        /// Producer owner attempting the out-of-order regression.
        owner: ProducerOwner,
        /// Newer live write position already covering the overlapping bytes.
        existing_pos: WritePos,
        /// Older write position attempted by the caller.
        attempted_pos: WritePos,
        /// First overlapping guest physical byte address.
        paddr: GuestPAddr,
    },
}

impl From<StaleSpanError> for PageLedgerError {
    fn from(err: StaleSpanError) -> Self {
        Self::StaleSpan(err)
    }
}

impl fmt::Display for PageLedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ZeroTotalPages => write!(f, "page ledger total_guest_pages must be non-zero"),
            Self::InvalidRewatchThreshold => {
                write!(f, "page rewatch learned thresholds must be >= 1 frame")
            }
            Self::PageOutOfBounds { page, total_pages } => write!(
                f,
                "guest page {} out of bounds (total_pages={total_pages})",
                page.get()
            ),
            Self::RangeOverflow { paddr, len } => {
                write!(f, "guest range ({paddr}, {len}) overflows 64-bit space")
            }
            Self::EmptyRange => write!(f, "page ledger range length cannot be zero"),
            Self::RefCountOverflow { page } => {
                write!(f, "reference count overflow on guest page {}", page.get())
            }
            Self::RefCountUnderflow { page } => {
                write!(f, "reference count underflow on guest page {}", page.get())
            }
            Self::EpochExhausted => {
                write!(
                    f,
                    "page ledger epoch/generation exhausted without wraparound"
                )
            }
            Self::NotProducerPage { page } => {
                write!(f, "guest page {} has no active GPU producer", page.get())
            }
            Self::AmbiguousWriteOrder {
                owner,
                conflicting_owner,
                write_pos,
                paddr,
            } => write!(
                f,
                "ambiguous GPU write order at {paddr} for {owner:?} vs {conflicting_owner:?} at write_pos {write_pos}",
            ),
            Self::StaleSpan(err) => write!(f, "stale validated span: {err}"),
            Self::UnlandedProducerBytes {
                owner,
                remaining_bytes,
            } => write!(
                f,
                "cannot unregister producer {owner:?} with {remaining_bytes} unlanded bytes remaining",
            ),
            Self::InvalidWritePos => {
                write!(
                    f,
                    "producer write_pos cannot be WritePos::ZERO (reserved unlanded sentinel)"
                )
            }
            Self::RegressedWritePos {
                owner,
                existing_pos,
                attempted_pos,
                paddr,
            } => write!(
                f,
                "same-producer write_pos regression at {paddr} for {owner:?}: attempted {attempted_pos} behind live {existing_pos}",
            ),
        }
    }
}

impl Error for PageLedgerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::StaleSpan(err) => Some(err),
            Self::ZeroTotalPages
            | Self::InvalidRewatchThreshold
            | Self::PageOutOfBounds { .. }
            | Self::RangeOverflow { .. }
            | Self::EmptyRange
            | Self::RefCountOverflow { .. }
            | Self::RefCountUnderflow { .. }
            | Self::EpochExhausted
            | Self::NotProducerPage { .. }
            | Self::AmbiguousWriteOrder { .. }
            | Self::UnlandedProducerBytes { .. }
            | Self::InvalidWritePos
            | Self::RegressedWritePos { .. } => None,
        }
    }
}

/// What the extents of `owners` say of a page, and of those after it with the same owners up to
/// `until`.
struct ProducerSlots {
    owners: Vec<ProducerOwner>,
    until: PageIndex,
    buffer: ProducerSlotSnapshot,
    image: ProducerSlotSnapshot,
    query: ProducerSlotSnapshot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PageRecord {
    protection_state: PageProtectionState,
    visibility: VisibilityState,
    /// Cached host protection permission when `host_page_size == GUEST_PAGE_SIZE` (4 KiB),
    /// eliminating `BTreeMap` lookups on `x86_64` hosts.
    host_access: HostPageAccess,
    content_epoch: ContentEpoch,
    mapping_epoch: MappingEpoch,
    live_buffers: u32,
    live_images: u32,
    watch_buffers: u32,
    watch_images: u32,
    buffer_producer: ProducerSlotSnapshot,
    image_producer: ProducerSlotSnapshot,
    query_producer: ProducerSlotSnapshot,
    producers_in_ram: bool,
    left_closed: bool,
    /// Set when `Armed` was entered/retained directly from GPU producer landing so a subsequent
    /// CPU write fault identifies read-then-write buffers that should stop re-arming `RO` on land.
    rearmed_by_land: bool,
    /// Saturating streak of `land -> Armed -> CPU write fault` cycles (not wiped by GPU marks).
    land_write_streak: u8,
    volatile_write_streak: u32,
    volatile_clean_streak: u32,
    last_written_frame: Option<FrameId>,
}

impl Default for PageRecord {
    fn default() -> Self {
        Self {
            protection_state: PageProtectionState::Untracked,
            visibility: VisibilityState::GuestAuthoritative,
            host_access: HostPageAccess::ReadWrite,
            content_epoch: ContentEpoch::ZERO,
            mapping_epoch: MappingEpoch::ZERO,
            live_buffers: 0,
            live_images: 0,
            watch_buffers: 0,
            watch_images: 0,
            buffer_producer: ProducerSlotSnapshot::default(),
            image_producer: ProducerSlotSnapshot::default(),
            query_producer: ProducerSlotSnapshot::default(),
            producers_in_ram: false,
            left_closed: false,
            rearmed_by_land: false,
            land_write_streak: 0,
            volatile_write_streak: 0,
            volatile_clean_streak: 0,
            last_written_frame: None,
        }
    }
}

impl PageRecord {
    const fn to_snapshot(self) -> PageSnapshot {
        PageSnapshot {
            protection_state: self.protection_state,
            visibility: self.visibility,
            content_epoch: self.content_epoch,
            mapping_epoch: self.mapping_epoch,
            live_buffers: self.live_buffers,
            live_images: self.live_images,
            watch_buffers: self.watch_buffers,
            watch_images: self.watch_images,
            buffer_producer: self.buffer_producer,
            image_producer: self.image_producer,
            query_producer: self.query_producer,
            producers_in_ram: self.producers_in_ram,
            left_closed: self.left_closed,
        }
    }

    const fn cpu_access(self) -> HostPageAccess {
        self.to_snapshot().cpu_access()
    }

    #[inline]
    const fn has_any_producer(self) -> bool {
        self.buffer_producer.active_count > 0
            || self.image_producer.active_count > 0
            || self.query_producer.active_count > 0
    }

    #[inline]
    const fn is_gpu_dirty(self) -> bool {
        self.has_any_producer() || self.protection_state.is_producer_or_landing()
    }

    /// See [`PageLedger::packed_page_stamp`]. `is_beside` for a page of `stamped_beside_producer`.
    #[inline]
    const fn packed_stamp(&self, is_beside: bool) -> u64 {
        let mut stamp = self.content_epoch.get() & PAGE_STAMP_EPOCH_MASK;
        let is_gpu_dirty = self.is_gpu_dirty();
        if is_gpu_dirty && !is_beside {
            stamp |= PAGE_STAMP_GPU_DIRTY_BIT;
        }
        if is_gpu_dirty || matches!(self.protection_state, PageProtectionState::Armed) {
            stamp |= PAGE_STAMP_CLOSED_BIT;
        }
        if self.left_closed {
            stamp |= PAGE_STAMP_LEFT_CLOSED_BIT;
        }
        stamp
    }

    #[inline]
    const fn required_host_access_4k(self, read_trap_mode: ReadTrapMode) -> HostPageAccess {
        if matches!(read_trap_mode, ReadTrapMode::Verify)
            && (self.live_buffers > 0 || self.live_images > 0)
        {
            HostPageAccess::NoAccess
        } else {
            self.cpu_access()
        }
    }

    const fn has_any_watch(self) -> bool {
        self.watch_buffers > 0 || self.watch_images > 0
    }

    fn reset_volatile_streaks(&mut self) {
        self.volatile_write_streak = 0;
        self.volatile_clean_streak = 0;
        self.last_written_frame = None;
    }

    /// Whether the page, whose producers go now, was closed to the CPU by them.
    const fn is_closed_by_producer(self) -> bool {
        self.protection_state.is_producer_or_landing() && !self.producers_in_ram
    }

    const fn settled_non_producer_state(self) -> PageProtectionState {
        if self.has_any_watch() {
            if self.land_write_streak >= 2 {
                PageProtectionState::Quiet
            } else {
                PageProtectionState::Armed
            }
        } else {
            PageProtectionState::Untracked
        }
    }

    fn record_cpu_write(&mut self, rewatch: PageRewatchConfig, frame_id: Option<FrameId>) -> bool {
        match self.protection_state {
            PageProtectionState::Armed => {
                self.protection_state = PageProtectionState::Quiet;
                if self.rearmed_by_land {
                    self.rearmed_by_land = false;
                    self.land_write_streak = self.land_write_streak.saturating_add(1).min(8);
                }
                if let PageRewatchConfig::Learned {
                    promote_after_consecutive_frames,
                    ..
                } = rewatch
                    && let Some(fid) = frame_id
                {
                    let next_streak = match self.last_written_frame {
                        Some(prev) if prev == fid => self.volatile_write_streak,
                        Some(prev) if fid.get() == prev.get().saturating_add(1) => {
                            self.volatile_write_streak.saturating_add(1)
                        }
                        None | Some(_) => 1,
                    };
                    self.volatile_write_streak = next_streak;
                    self.last_written_frame = Some(fid);
                    if self.volatile_write_streak >= promote_after_consecutive_frames {
                        self.protection_state = PageProtectionState::Volatile;
                        self.volatile_clean_streak = 0;
                        return true;
                    }
                }
                false
            }
            PageProtectionState::Volatile => {
                if let Some(fid) = frame_id {
                    self.last_written_frame = Some(fid);
                }
                self.volatile_clean_streak = 0;
                false
            }
            PageProtectionState::Untracked
            | PageProtectionState::Quiet
            | PageProtectionState::Producer
            | PageProtectionState::Landing(_) => false,
        }
    }
}

/// Tracks a recent sequential CPU write disarm streak on contiguous `Armed` host pages.
#[derive(Debug, Clone, Copy, Default)]
struct ArmedWriteStreak {
    next_page: u64,
    prev_start_page: u64,
    last_epoch: u64,
    last_arm_seq: u64,
    streak: u8,
}

/// Session-owned logical & host-protection ledger (`docs/architecture.md` §7.2, §15).
///
/// Allocates logical 4 KiB page chunks on demand (never eagerly allocating gigabytes of metadata)
/// and derives coalesced OS host protection transitions for any probed [`HostPageSize`].
#[derive(Debug, Clone)]
pub struct PageLedger {
    total_guest_pages: u64,
    host_page_size: HostPageSize,
    rewatch: PageRewatchConfig,
    read_trap_mode: ReadTrapMode,
    content_epoch_clock: ContentEpochClock,
    chunks: Vec<Option<Box<[PageRecord]>>>,
    allocated_chunks: usize,
    high_water_allocated_chunks: usize,
    next_arm_gen: u64,
    watch_owners: BTreeMap<ResourceOwner, Vec<(PageIndex, PageIndex)>>,
    producer_extents: BTreeMap<ProducerOwner, Vec<ProducerExtent>>,
    page_producers: OwnersByPage,
    page_landings: BTreeMap<PageIndex, BTreeMap<ProducerOwner, GpuFenceSeq>>,
    landed_work_seq: BTreeMap<u64, (u64, WritePos)>,
    host_access: BTreeMap<HostPageIndex, HostPageAccess>,
    counters: PageLedgerCounters,
    recovery_discards: Vec<ProducerDiscardRecord>,
    /// Set of guest pages currently in [`PageProtectionState::Volatile`], enabling O(volatile)
    /// per-frame aging without scanning untouched DRAM.
    volatile_pages: BTreeSet<PageIndex>,
    /// `Producer`/`Landing` pages whose current `ContentEpoch` was handed out as a stamp for bytes
    /// that no producer of the page holds. Small images share 4 KiB pages, so a page can be
    /// GPU-dirty for one of them and plain guest RAM for another; `NoAccess` already traps every
    /// CPU write the stamp has to notice.
    stamped_beside_producer: BTreeSet<PageIndex>,
    /// Inclusive minimum page index in `stamped_beside_producer` (`u64::MAX` when empty).
    stamped_beside_min: u64,
    /// Inclusive maximum page index in `stamped_beside_producer` (`0` when empty).
    stamped_beside_max: u64,
    /// Coalesced half-open `[start_page, end_page)` ranges whose [`Self::packed_page_stamp`]
    /// value changed since the last [`Self::take_dirty_stamp_ranges`] mirror flush.
    dirty_stamp_ranges: Vec<(u64, u64)>,
    /// Monotonic counter bumped whenever any `PageProtectionState::Armed` page has its
    /// `ContentEpoch` advanced or transitions out of `Armed` (write-watch disarm, producer mark,
    /// or unwatch), enabling O(1) validation of RO-armed texture/descriptor pools.
    armed_invalidation_epoch: u64,
    /// Per-2 MiB physical DRAM region (`page >> 9`) armed-invalidation counter, bumped ONLY when
    /// a `PageProtectionState::Armed` page inside that exact 2 MiB region leaves `Armed` or has
    /// its epoch advanced while `Armed`. Unaffected by writes to unarmed (`Quiet`/`Volatile`)
    /// pages in the same 2 MiB region or armed disarms in other regions.
    region_armed_invalidation_epochs: Box<[u64]>,
    /// Region indices whose `region_armed_invalidation_epochs` entry advanced since the last
    /// [`Self::drain_dirty_armed_regions`] mirror sync.
    dirty_armed_regions: Vec<usize>,
    /// Per-64 KiB physical DRAM sub-region (`page >> 4`, 16 guest pages) armed-invalidation
    /// counter (`u32::MAX` is reserved as an expired sentinel in caches and never stored).
    subregion_armed_invalidation_epochs: Box<[u32]>,
    /// Sub-region indices whose `subregion_armed_invalidation_epochs` entry advanced since the
    /// last [`Self::drain_dirty_armed_subregions`] mirror sync.
    dirty_armed_subregions: Vec<usize>,
    /// Monotonic high-water mark of every `ProducerExtent::write_pos` inserted into `producer_extents`.
    max_producer_write_pos: WritePos,
    /// Monotonic high-water mark of every `WritePos` inserted into `landed_work_seq`.
    max_landed_write_pos: WritePos,
    /// Recent sequential `Armed -> Quiet` write-disarm streaks (4 slots for concurrent guest cores).
    armed_write_streaks: [ArmedWriteStreak; 4],
    armed_write_streak_cursor: usize,
    /// Monotonic counter bumped whenever any RO write-watch arm runs, resetting sequential write
    /// disarm streaks across GPU frame/re-arm boundaries so ring-buffer writes never overshoot.
    ro_arm_seq: u64,
}

impl PageLedger {
    /// Creates a clean session-owned [`PageLedger`] with a fresh [`ContentEpochClock`].
    pub fn new(
        total_guest_pages: u64,
        host_page_size: HostPageSize,
        rewatch: PageRewatchConfig,
    ) -> Result<Self, PageLedgerError> {
        Self::with_content_epoch_clock(
            total_guest_pages,
            host_page_size,
            rewatch,
            ContentEpochClock::new(),
        )
    }

    /// Creates a clean session-owned [`PageLedger`] sharing an existing [`ContentEpochClock`].
    pub fn with_content_epoch_clock(
        total_guest_pages: u64,
        host_page_size: HostPageSize,
        rewatch: PageRewatchConfig,
        content_epoch_clock: ContentEpochClock,
    ) -> Result<Self, PageLedgerError> {
        if total_guest_pages == 0 {
            return Err(PageLedgerError::ZeroTotalPages);
        }
        if let PageRewatchConfig::Learned {
            promote_after_consecutive_frames,
            demote_after_quiet_frames,
        } = rewatch
            && (promote_after_consecutive_frames == 0 || demote_after_quiet_frames == 0)
        {
            return Err(PageLedgerError::InvalidRewatchThreshold);
        }

        let raw_chunk_count = total_guest_pages.div_ceil(CHUNK_PAGES_U64);
        let chunk_count =
            usize::try_from(raw_chunk_count).map_err(|_| PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(total_guest_pages.saturating_sub(1)),
                total_pages: total_guest_pages,
            })?;

        let region_count = usize::try_from(total_guest_pages.div_ceil(512))
            .unwrap_or(1)
            .max(1);
        let subregion_count = usize::try_from(total_guest_pages.div_ceil(16))
            .unwrap_or(1)
            .max(1);

        Ok(Self {
            total_guest_pages,
            host_page_size,
            rewatch,
            read_trap_mode: ReadTrapMode::Owner,
            content_epoch_clock,
            chunks: vec![None; chunk_count],
            allocated_chunks: 0,
            high_water_allocated_chunks: 0,
            next_arm_gen: 0,
            watch_owners: BTreeMap::new(),
            producer_extents: BTreeMap::new(),
            page_producers: OwnersByPage::default(),
            page_landings: BTreeMap::new(),
            landed_work_seq: BTreeMap::new(),
            host_access: BTreeMap::new(),
            counters: PageLedgerCounters::default(),
            recovery_discards: Vec::new(),
            volatile_pages: BTreeSet::new(),
            stamped_beside_producer: BTreeSet::new(),
            stamped_beside_min: u64::MAX,
            stamped_beside_max: 0,
            dirty_stamp_ranges: Vec::new(),
            armed_invalidation_epoch: 0,
            region_armed_invalidation_epochs: vec![0u64; region_count].into_boxed_slice(),
            dirty_armed_regions: Vec::new(),
            subregion_armed_invalidation_epochs: vec![0u32; subregion_count].into_boxed_slice(),
            dirty_armed_subregions: Vec::new(),
            max_producer_write_pos: WritePos::ZERO,
            max_landed_write_pos: WritePos::ZERO,
            armed_write_streaks: [ArmedWriteStreak::default(); 4],
            armed_write_streak_cursor: 0,
            ro_arm_seq: 0,
        })
    }

    /// Returns the packed lock-free stamp for `page`: bits `0..63` hold `ContentEpoch` and bit
    /// 63 ([`PAGE_STAMP_GPU_DIRTY_BIT`]) is set iff a GPU producer or in-flight landing owns the
    /// page without a `stamped_beside_producer` exemption.
    #[must_use]
    pub fn packed_page_stamp(&self, page: PageIndex) -> u64 {
        let Some(rec) = self.read_record_ref(page) else {
            return 0;
        };
        rec.packed_stamp(self.is_stamped_beside(page))
    }

    /// Returns `true` when one or more pages have un-synced packed stamp changes.
    #[must_use]
    pub fn has_dirty_stamp_ranges(&self) -> bool {
        !self.dirty_stamp_ranges.is_empty()
    }

    /// Flushes dirty packed page stamps directly into `mirror` chunk-by-chunk using `Release`
    /// stores so lock-free `Acquire` readers never observe a fresh stamp before preceding bytes.
    ///
    /// No write without the gate is left on a page that this closes.
    pub fn flush_dirty_page_stamps_into_mirror(&mut self, mirror: &PageStampMirror) {
        if self.settle_dirty_page_stamps(mirror) {
            mirror.wait_for_writes();
            // Those that were waited for may have left newer epochs.
            let _ = self.settle_dirty_page_stamps(mirror);
        }
        self.dirty_stamp_ranges.clear();
    }

    /// Brings the dirty ranges of the ledger and of `mirror` together, and returns whether that
    /// closed a page.
    fn settle_dirty_page_stamps(&mut self, mirror: &PageStampMirror) -> bool {
        let mut is_closing = false;
        let has_beside = !self.stamped_beside_producer.is_empty();
        let (bmin, bmax) = (self.stamped_beside_min, self.stamped_beside_max);
        for &(start_page, end_page) in &self.dirty_stamp_ranges {
            let mut cur = start_page;
            while cur < end_page {
                let raw_chunk_idx = cur / CHUNK_PAGES_U64;
                let chunk_end = raw_chunk_idx
                    .saturating_add(1)
                    .saturating_mul(CHUNK_PAGES_U64)
                    .min(end_page);
                let (Ok(chunk_idx), Ok(lo), Ok(first), Ok(count)) = (
                    usize::try_from(raw_chunk_idx),
                    usize::try_from(cur % CHUNK_PAGES_U64),
                    usize::try_from(cur),
                    usize::try_from(chunk_end.saturating_sub(cur)),
                ) else {
                    break;
                };
                // A chunk that was never made has only pages that the mirror tells right of.
                if let Some(slots) = mirror.get(first..)
                    && let Some(chunk) = self
                        .chunks
                        .get_mut(chunk_idx)
                        .and_then(Option::as_deref_mut)
                    && let Some(recs) = chunk.get_mut(lo..lo.saturating_add(count))
                {
                    let may_be_beside = has_beside && chunk_end > bmin && cur <= bmax;
                    for (page, (rec, slot)) in (cur..).zip(recs.iter_mut().zip(slots)) {
                        let is_beside = may_be_beside
                            && (self.stamped_beside_producer).contains(&PageIndex::new(page));
                        let packed = rec.packed_stamp(is_beside);
                        rec.content_epoch = settle(slot, packed, &mut is_closing);
                    }
                }
                cur = chunk_end;
            }
        }
        is_closing
    }

    #[inline]
    fn mark_stamp_mirror_dirty_range(&mut self, start_page: u64, end_page: u64) {
        if start_page >= end_page {
            return;
        }
        if let Some(last) = self.dirty_stamp_ranges.last_mut()
            && start_page <= last.1
            && end_page >= last.0
        {
            last.0 = last.0.min(start_page);
            last.1 = last.1.max(end_page);
            return;
        }
        self.dirty_stamp_ranges.push((start_page, end_page));
    }

    #[inline]
    fn is_stamped_beside(&self, page: PageIndex) -> bool {
        if self.stamped_beside_producer.is_empty() {
            return false;
        }
        let p = page.get();
        p >= self.stamped_beside_min
            && p <= self.stamped_beside_max
            && self.stamped_beside_producer.contains(&page)
    }

    #[inline]
    fn insert_stamped_beside(&mut self, page: PageIndex) {
        if self.stamped_beside_producer.insert(page) {
            let p = page.get();
            self.stamped_beside_min = self.stamped_beside_min.min(p);
            self.stamped_beside_max = self.stamped_beside_max.max(p);
            self.mark_stamp_mirror_dirty_range(p, p.saturating_add(1));
        }
    }

    #[inline]
    fn remove_stamped_beside(&mut self, page: PageIndex) {
        if self.stamped_beside_producer.is_empty() {
            return;
        }
        let p = page.get();
        if p < self.stamped_beside_min || p > self.stamped_beside_max {
            return;
        }
        if self.stamped_beside_producer.remove(&page) {
            if self.stamped_beside_producer.is_empty() {
                self.stamped_beside_min = u64::MAX;
                self.stamped_beside_max = 0;
            } else {
                if p == self.stamped_beside_min {
                    self.stamped_beside_min = self
                        .stamped_beside_producer
                        .first()
                        .map_or(u64::MAX, |first| first.get());
                }
                if p == self.stamped_beside_max {
                    self.stamped_beside_max = self
                        .stamped_beside_producer
                        .last()
                        .map_or(0, |last| last.get());
                }
            }
            self.mark_stamp_mirror_dirty_range(p, p.saturating_add(1));
        }
    }

    /// Returns the monotonic epoch bumped whenever any [`PageProtectionState::Armed`] page is
    /// written, unwatched, or claimed by a GPU producer.
    #[must_use]
    pub const fn armed_invalidation_epoch(&self) -> u64 {
        self.armed_invalidation_epoch
    }

    /// Returns the monotonic armed-invalidation counter for 2 MiB physical region `region_idx`
    /// (`page >> 9`), or `None` when out of bounds.
    #[must_use]
    pub fn region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
        self.region_armed_invalidation_epochs
            .get(region_idx)
            .copied()
    }

    /// Drains all `(region_idx, latest_epoch)` pairs updated since the previous call so
    /// `HostMemory` can publish them to its lock-free atomic mirror in `O(touched_regions)`.
    pub fn drain_dirty_armed_regions(&mut self) -> impl Iterator<Item = (usize, u64)> + '_ {
        let epochs = &self.region_armed_invalidation_epochs;
        self.dirty_armed_regions
            .drain(..)
            .filter_map(|reg| epochs.get(reg).copied().map(|ep| (reg, ep)))
    }

    /// Returns the monotonic armed-invalidation counter for 64 KiB physical sub-region `sub_idx`
    /// (`page >> 4`), or `None` when out of bounds.
    #[must_use]
    pub fn subregion_armed_invalidation_epoch(&self, sub_idx: usize) -> Option<u32> {
        self.subregion_armed_invalidation_epochs
            .get(sub_idx)
            .copied()
    }

    /// Drains all `(subregion_idx, latest_epoch)` pairs updated since the previous call so
    /// `HostMemory` can publish them to its lock-free atomic mirror in `O(touched_subregions)`.
    pub fn drain_dirty_armed_subregions(&mut self) -> impl Iterator<Item = (usize, u32)> + '_ {
        let epochs = &self.subregion_armed_invalidation_epochs;
        self.dirty_armed_subregions
            .drain(..)
            .filter_map(|sub| epochs.get(sub).copied().map(|ep| (sub, ep)))
    }

    #[inline]
    fn bump_armed_subregion_only(&mut self, sub: usize) {
        if let Some(slot) = self.subregion_armed_invalidation_epochs.get_mut(sub) {
            let next = slot.wrapping_add(1);
            *slot = if next == u32::MAX { 0 } else { next };
            if self.dirty_armed_subregions.last() != Some(&sub) {
                self.dirty_armed_subregions.push(sub);
            }
        }
    }

    #[inline]
    fn bump_armed_invalidation_for_page(&mut self, page: PageIndex) {
        self.armed_invalidation_epoch = self.armed_invalidation_epoch.wrapping_add(1);
        if let Ok(sub) = usize::try_from(page.get() >> 4) {
            self.bump_armed_subregion_only(sub);
        }
        if let Ok(reg) = usize::try_from(page.get() >> 9)
            && let Some(slot) = self.region_armed_invalidation_epochs.get_mut(reg)
        {
            *slot = slot.wrapping_add(1);
            if self.dirty_armed_regions.last() != Some(&reg) {
                self.dirty_armed_regions.push(reg);
            }
        }
    }

    #[inline]
    fn bump_armed_region_only(&mut self, reg: usize) {
        if let Some(slot) = self.region_armed_invalidation_epochs.get_mut(reg) {
            *slot = slot.wrapping_add(1);
            if self.dirty_armed_regions.last() != Some(&reg) {
                self.dirty_armed_regions.push(reg);
            }
        }
    }

    /// Returns a clone of the shared session [`ContentEpochClock`].
    #[must_use]
    pub fn content_epoch_clock(&self) -> ContentEpochClock {
        self.content_epoch_clock.clone()
    }

    /// Returns the runtime-probed [`HostPageSize`] bound to this ledger.
    #[must_use]
    pub const fn host_page_size(&self) -> HostPageSize {
        self.host_page_size
    }

    /// Returns the configured logical 4 KiB guest page capacity.
    #[must_use]
    pub const fn total_guest_pages(&self) -> u64 {
        self.total_guest_pages
    }

    /// Returns the configured [`PageRewatchConfig`].
    #[must_use]
    pub const fn rewatch_config(&self) -> PageRewatchConfig {
        self.rewatch
    }

    /// Returns the active [`ReadTrapMode`] enforced for live-resource pages (`§7.2`, `§10.1`).
    #[must_use]
    pub const fn read_trap_mode(&self) -> ReadTrapMode {
        self.read_trap_mode
    }

    /// Updates [`ReadTrapMode`] and recomputes host protections for pages holding live resources.
    pub fn set_read_trap_mode(&mut self, mode: ReadTrapMode) -> ProtectionBatch {
        if self.read_trap_mode == mode {
            return ProtectionBatch::default();
        }
        self.read_trap_mode = mode;
        let mut host_pages = Vec::new();
        for (chunk_idx, chunk_opt) in (0_u64..).zip(self.chunks.iter()) {
            let Some(chunk) = chunk_opt.as_ref() else {
                continue;
            };
            let chunk_base = chunk_idx.saturating_mul(CHUNK_PAGES_U64);
            for (gp_raw, rec) in (chunk_base..).zip(chunk.iter()) {
                if rec.live_buffers != 0 || rec.live_images != 0 {
                    host_pages.push(self.host_page_size.host_page_of(PageIndex::new(gp_raw)));
                }
            }
        }
        host_pages.sort_unstable();
        host_pages.dedup();
        let mut batch = ProtectionBatch::default();
        for hp in host_pages {
            self.apply_host_page_access(hp, &mut batch);
        }
        batch
    }

    /// Returns how many 1024-page chunks have been allocated on demand so far.
    #[must_use]
    pub const fn allocated_chunks(&self) -> usize {
        self.allocated_chunks
    }

    /// Returns the peak number of allocated chunks observed in this session.
    #[must_use]
    pub const fn high_water_allocated_chunks(&self) -> usize {
        self.high_water_allocated_chunks
    }

    /// Returns current ledger invariant and optimization counters.
    #[must_use]
    pub const fn counters(&self) -> PageLedgerCounters {
        self.counters
    }

    /// Returns the audit trail of explicit recovery discards of unlanded GPU producer bytes.
    #[must_use]
    pub fn recovery_discards(&self) -> &[ProducerDiscardRecord] {
        &self.recovery_discards
    }

    /// Returns the session-global monotonic [`ContentEpoch`] of the latest guest RAM write.
    #[must_use]
    pub fn current_content_epoch(&self) -> ContentEpoch {
        self.content_epoch_clock.current()
    }

    /// Returns the maximum page [`ContentEpoch`] across `[paddr, paddr + len)`.
    pub fn max_content_epoch_in_range(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<ContentEpoch, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        let mut max_epoch = ContentEpoch::ZERO;
        for idx in start_page.get()..end_page.get() {
            let page_epoch = self
                .read_record_or_default(PageIndex::new(idx))
                .content_epoch;
            max_epoch = ContentEpoch::new(max_epoch.get().max(page_epoch.get()));
        }
        Ok(max_epoch)
    }

    /// Returns a read-only snapshot of `page` without allocating an untouched chunk.
    pub fn page_snapshot(&self, page: PageIndex) -> Result<PageSnapshot, PageLedgerError> {
        self.validate_page(page)?;
        Ok(self
            .read_record_ref(page)
            .copied()
            .unwrap_or_default()
            .to_snapshot())
    }

    /// Returns `true` iff every `(page, expected_epoch)` in `stamps` is in bounds, still holds
    /// `expected_epoch`, and has no active GPU producer or in-flight landing over stamped bytes.
    ///
    /// Caches the active chunk slice across consecutive stamps to avoid per-page chunk lookups
    /// and [`PageSnapshot`] copies.
    #[must_use]
    pub fn all_page_epochs_clean(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
        let mut cached_raw_chunk = u64::MAX;
        let mut cached_chunk: Option<&[PageRecord]> = None;
        for &(page, expected_epoch) in stamps {
            let p = page.get();
            if p >= self.total_guest_pages {
                return false;
            }
            let raw_chunk = p / CHUNK_PAGES_U64;
            if raw_chunk != cached_raw_chunk {
                cached_raw_chunk = raw_chunk;
                cached_chunk = usize::try_from(raw_chunk)
                    .ok()
                    .and_then(|idx| self.chunks.get(idx))
                    .and_then(Option::as_deref);
            }
            let clean = if let Some(chunk) = cached_chunk {
                let in_chunk = usize::try_from(p % CHUNK_PAGES_U64).unwrap_or(usize::MAX);
                chunk.get(in_chunk).is_some_and(|rec| {
                    rec.content_epoch == expected_epoch
                        && (!rec.is_gpu_dirty() || self.is_stamped_beside(page))
                })
            } else {
                expected_epoch == ContentEpoch::ZERO
            };
            if !clean {
                return false;
            }
        }
        true
    }

    /// Appends every `(page, expected_epoch)` in `stamps` whose current epoch or producer state
    /// no longer matches into `out_dirty_pages` without constructing per-page [`PageSnapshot`]s.
    pub fn collect_dirty_page_epochs(
        &self,
        stamps: &[(PageIndex, ContentEpoch)],
        out_dirty_pages: &mut Vec<PageIndex>,
    ) {
        let mut cached_raw_chunk = u64::MAX;
        let mut cached_chunk: Option<&[PageRecord]> = None;
        for &(page, expected_epoch) in stamps {
            let p = page.get();
            if p >= self.total_guest_pages {
                out_dirty_pages.push(page);
                continue;
            }
            let raw_chunk = p / CHUNK_PAGES_U64;
            if raw_chunk != cached_raw_chunk {
                cached_raw_chunk = raw_chunk;
                cached_chunk = usize::try_from(raw_chunk)
                    .ok()
                    .and_then(|idx| self.chunks.get(idx))
                    .and_then(Option::as_deref);
            }
            let clean = if let Some(chunk) = cached_chunk {
                let in_chunk = usize::try_from(p % CHUNK_PAGES_U64).unwrap_or(usize::MAX);
                chunk.get(in_chunk).is_some_and(|rec| {
                    rec.content_epoch == expected_epoch
                        && (!rec.is_gpu_dirty() || self.is_stamped_beside(page))
                })
            } else {
                expected_epoch == ContentEpoch::ZERO
            };
            if !clean {
                out_dirty_pages.push(page);
            }
        }
    }

    /// Compares each `(page, expected_epoch)` in `stamps` against the current ledger epoch,
    /// updating changed entries in place and appending their indices to `out_dirty_indices`.
    pub fn refresh_dirty_page_epochs(
        &self,
        stamps: &mut [(PageIndex, ContentEpoch)],
        out_dirty_indices: &mut Vec<usize>,
    ) {
        let mut cached_raw_chunk = u64::MAX;
        let mut cached_chunk: Option<&[PageRecord]> = None;
        for (idx, (page, expected_epoch)) in stamps.iter_mut().enumerate() {
            let p = page.get();
            if p >= self.total_guest_pages {
                out_dirty_indices.push(idx);
                continue;
            }
            let raw_chunk = p / CHUNK_PAGES_U64;
            if raw_chunk != cached_raw_chunk {
                cached_raw_chunk = raw_chunk;
                cached_chunk = usize::try_from(raw_chunk)
                    .ok()
                    .and_then(|cidx| self.chunks.get(cidx))
                    .and_then(Option::as_deref);
            }
            let (cur_epoch, producer_blocked) = if let Some(chunk) = cached_chunk {
                let in_chunk = usize::try_from(p % CHUNK_PAGES_U64).unwrap_or(usize::MAX);
                chunk
                    .get(in_chunk)
                    .map_or((ContentEpoch::ZERO, false), |rec| {
                        (rec.content_epoch, rec.is_gpu_dirty())
                    })
            } else {
                (ContentEpoch::ZERO, false)
            };
            let clean = cur_epoch == *expected_epoch
                && (!producer_blocked || self.is_stamped_beside(*page));
            if !clean {
                // A new epoch beside a producer says nothing about whose bytes it covers.
                if !producer_blocked {
                    *expected_epoch = cur_epoch;
                }
                out_dirty_indices.push(idx);
            }
        }
    }

    /// Validates that `[paddr, paddr + len)` is non-empty, non-overflowing, and within ledger
    /// bounds without touching chunk storage or copying page metadata.
    pub fn validate_physical_range(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<(PageIndex, PageIndex), PageLedgerError> {
        self.validate_byte_range(paddr, len)
    }

    /// Returns the first `Producer` or `Landing` page in `[start_page, end_page)`, skipping
    /// unallocated chunks in O(1) and returning immediately when no active producers exist.
    pub fn first_producer_or_landing_in_range(
        &self,
        start_page: PageIndex,
        end_page: PageIndex,
    ) -> Result<Option<(PageIndex, PageSnapshot)>, PageLedgerError> {
        if start_page.get() >= end_page.get() {
            return Ok(None);
        }
        self.validate_page(PageIndex::new(end_page.get().saturating_sub(1)))?;
        if self.page_producers.is_empty() && self.page_landings.is_empty() {
            return Ok(None);
        }
        let mut page = start_page.get();
        let end = end_page.get();
        while page < end {
            let chunk_base = page.saturating_sub(page % CHUNK_PAGES_U64);
            let chunk_end = chunk_base.saturating_add(CHUNK_PAGES_U64).min(end);
            let chunk = usize::try_from(page / CHUNK_PAGES_U64)
                .ok()
                .and_then(|idx| self.chunks.get(idx))
                .and_then(Option::as_ref);
            if let Some(chunk) = chunk {
                let start_in = usize::try_from(page.saturating_sub(chunk_base)).unwrap_or(0);
                let end_in = usize::try_from(chunk_end.saturating_sub(chunk_base))
                    .unwrap_or(chunk.len())
                    .min(chunk.len());
                if let Some(slice) = chunk.get(start_in..end_in) {
                    for (offset, rec) in slice.iter().enumerate() {
                        if rec.protection_state.is_producer_or_landing() {
                            let hit_page = PageIndex::new(
                                page.saturating_add(u64::try_from(offset).unwrap_or(0)),
                            );
                            return Ok(Some((hit_page, rec.to_snapshot())));
                        }
                    }
                }
            }
            page = chunk_end;
        }
        Ok(None)
    }

    /// CPU access to pages `[start, start + count)` as maximal `(first, count, access)` runs.
    ///
    /// Unallocated chunks hold default records and are reported a chunk at a time, so a range
    /// over untouched DRAM costs its number of chunks, not its number of pages.
    pub fn cpu_access_runs(
        &self,
        start: PageIndex,
        count: u64,
    ) -> Result<Vec<(PageIndex, u64, HostPageAccess)>, PageLedgerError> {
        let mut out: Vec<(PageIndex, u64, HostPageAccess)> = Vec::new();
        if count == 0 {
            return Ok(out);
        }
        let end = start.get().saturating_add(count);
        self.validate_page(PageIndex::new(end.saturating_sub(1)))?;
        let mut push = |first: u64, n: u64, access: HostPageAccess| {
            if let Some(last) = out.last_mut()
                && last.0.get().saturating_add(last.1) == first
                && last.2 == access
            {
                last.1 = last.1.saturating_add(n);
            } else {
                out.push((PageIndex::new(first), n, access));
            }
        };
        let mut page = start.get();
        while page < end {
            let chunk_base = page.saturating_sub(page % CHUNK_PAGES_U64);
            let chunk_end = chunk_base.saturating_add(CHUNK_PAGES_U64).min(end);
            let chunk = usize::try_from(page / CHUNK_PAGES_U64)
                .ok()
                .and_then(|idx| self.chunks.get(idx))
                .and_then(Option::as_ref);
            if let Some(chunk) = chunk {
                for p in page..chunk_end {
                    let access = usize::try_from(p.saturating_sub(chunk_base))
                        .ok()
                        .and_then(|i| chunk.get(i))
                        .copied()
                        .unwrap_or_default()
                        .cpu_access();
                    push(p, 1, access);
                }
            } else {
                let access = PageRecord::default().cpu_access();
                push(page, chunk_end.saturating_sub(page), access);
            }
            page = chunk_end;
        }
        Ok(out)
    }

    /// Returns the currently tracked protection permission for `host_page`.
    #[must_use]
    pub fn host_page_access(&self, host_page: HostPageIndex) -> HostPageAccess {
        if self.host_page_size.get() == GUEST_PAGE_SIZE {
            return self
                .read_record_ref(PageIndex::new(host_page.get()))
                .map_or(HostPageAccess::ReadWrite, |rec| rec.host_access);
        }
        self.host_access
            .get(&host_page)
            .copied()
            .unwrap_or(HostPageAccess::ReadWrite)
    }

    /// Pure alignment predicate checking whether `[paddr, paddr + len)` aligns to [`HostPageSize`]
    /// without overflowing `u64`.
    #[must_use]
    pub const fn is_host_page_aligned(&self, paddr: GuestPAddr, len: ByteLen) -> bool {
        !len.is_zero()
            && paddr.checked_add(len).is_some()
            && self.host_page_size.is_aligned(paddr.get())
            && self.host_page_size.is_aligned(len.get())
    }

    /// Classifies a guest range for fastmem vs software MMU fallback (`docs/architecture.md` §15),
    /// incrementing `software_mmu_alignment_fallbacks` when unaligned to [`HostPageSize`].
    pub fn check_host_page_alignment(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> HostMappingEligibility {
        if self.is_host_page_aligned(paddr, len) {
            HostMappingEligibility::FastmemEligible
        } else {
            self.counters.software_mmu_alignment_fallbacks = self
                .counters
                .software_mmu_alignment_fallbacks
                .saturating_add(1);
            HostMappingEligibility::SoftwareMmuFallback {
                host_page_size: self.host_page_size,
            }
        }
    }

    /// Increments the live-resource refcount in `domain` across `[paddr, paddr + len)` and returns
    /// any host protection transitions (non-empty when [`ReadTrapMode::Verify`] arms new pages).
    pub fn register_live_resource(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        domain: ResourceDomain,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        for idx in start_page.get()..end_page.get() {
            let page = PageIndex::new(idx);
            let rec = self.read_record_or_default(page);
            let count = match domain {
                ResourceDomain::Buffer => rec.live_buffers,
                ResourceDomain::Image => rec.live_images,
            };
            if count.checked_add(1).is_none() {
                return Err(PageLedgerError::RefCountOverflow { page });
            }
        }

        for idx in start_page.get()..end_page.get() {
            if let Some(rec) = self.ensure_record_mut(PageIndex::new(idx)) {
                match domain {
                    ResourceDomain::Buffer => rec.live_buffers = rec.live_buffers.saturating_add(1),
                    ResourceDomain::Image => rec.live_images = rec.live_images.saturating_add(1),
                }
            }
        }
        if self.read_trap_mode == ReadTrapMode::Verify {
            Ok(self.recompute_host_page_range(start_page, end_page))
        } else {
            Ok(ProtectionBatch::default())
        }
    }

    /// Decrements the live-resource refcount in `domain` across `[paddr, paddr + len)` and returns
    /// any host protection transitions when [`ReadTrapMode::Verify`] relaxes vacated pages.
    pub fn unregister_live_resource(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        domain: ResourceDomain,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        for idx in start_page.get()..end_page.get() {
            let page = PageIndex::new(idx);
            let rec = self.read_record_or_default(page);
            let count = match domain {
                ResourceDomain::Buffer => rec.live_buffers,
                ResourceDomain::Image => rec.live_images,
            };
            if count == 0 {
                return Err(PageLedgerError::RefCountUnderflow { page });
            }
        }

        for idx in start_page.get()..end_page.get() {
            if let Some(rec) = self.ensure_record_mut(PageIndex::new(idx)) {
                match domain {
                    ResourceDomain::Buffer => rec.live_buffers = rec.live_buffers.saturating_sub(1),
                    ResourceDomain::Image => rec.live_images = rec.live_images.saturating_sub(1),
                }
            }
        }
        if self.read_trap_mode == ReadTrapMode::Verify {
            Ok(self.recompute_host_page_range(start_page, end_page))
        } else {
            Ok(ProtectionBatch::default())
        }
    }

    /// Registers an idempotent write-watch for `owner` across `[paddr, paddr + len)` and arms
    /// host protection (`Untracked`/`Quiet` -> `Armed`, §7.2).
    pub fn watch_write(
        &mut self,
        owner: ResourceOwner,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        self.watch_write_ranges(owner, &[(paddr, len)])
    }

    /// Registers an idempotent multi-segment write-watch for `owner`, replacing any prior segments
    /// owned by `owner` and arming host protection once per unique affected host page (`§7.2`).
    pub fn watch_write_ranges(
        &mut self,
        owner: ResourceOwner,
        ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<ProtectionBatch, PageLedgerError> {
        if ranges.is_empty() {
            return Err(PageLedgerError::EmptyRange);
        }
        let mut parsed = Vec::with_capacity(ranges.len());
        for &(paddr, len) in ranges {
            parsed.push(self.validate_byte_range(paddr, len)?);
        }
        let new_ranges = normalize_page_ranges(parsed);
        let domain = owner.domain();
        let existing = self.watch_owners.get(&owner).cloned().unwrap_or_default();

        for &(start_page, end_page) in &new_ranges {
            for idx in start_page.get()..end_page.get() {
                if page_in_ranges(idx, &existing) {
                    continue;
                }
                let page = PageIndex::new(idx);
                let rec = self.read_record_or_default(page);
                let count = match domain {
                    ResourceDomain::Buffer => rec.watch_buffers,
                    ResourceDomain::Image => rec.watch_images,
                };
                if count.checked_add(1).is_none() {
                    return Err(PageLedgerError::RefCountOverflow { page });
                }
            }
        }

        for &(old_start, old_end) in &existing {
            for idx in old_start.get()..old_end.get() {
                if !page_in_ranges(idx, &new_ranges) {
                    self.remove_watch_from_page(PageIndex::new(idx), domain);
                }
            }
        }

        for &(start_page, end_page) in &new_ranges {
            for idx in start_page.get()..end_page.get() {
                if let Some(rec) = self.ensure_record_mut(PageIndex::new(idx)) {
                    if !page_in_ranges(idx, &existing) {
                        match domain {
                            ResourceDomain::Buffer => {
                                rec.watch_buffers = rec.watch_buffers.saturating_add(1);
                            }
                            ResourceDomain::Image => {
                                rec.watch_images = rec.watch_images.saturating_add(1);
                            }
                        }
                    }
                    if matches!(
                        rec.protection_state,
                        PageProtectionState::Untracked | PageProtectionState::Quiet
                    ) {
                        rec.protection_state = PageProtectionState::Armed;
                    }
                }
            }
            self.mark_stamp_mirror_dirty_range(start_page.get(), end_page.get());
        }

        let mut recompute_ranges = existing;
        recompute_ranges.extend_from_slice(&new_ranges);
        let _ = self.watch_owners.insert(owner, new_ranges);
        Ok(self.recompute_host_page_ranges(&recompute_ranges))
    }

    /// Returns the first page in `ranges` where a GPU producer holds bytes inside `ranges`,
    /// passing over pages where producers only hold other bytes.
    pub fn first_producer_of_bytes(
        &self,
        ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<Option<(PageIndex, PageSnapshot)>, PageLedgerError> {
        for &(paddr, len) in ranges {
            if len.is_zero() {
                continue;
            }
            let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
            let end = paddr.get().saturating_add(len.get());
            let mut from = start_page;
            while let Some((page, snap)) =
                self.first_producer_or_landing_in_range(from, end_page)?
            {
                if self.producer_holds_page_bytes(page, paddr.get(), end) {
                    return Ok(Some((page, snap)));
                }
                from = PageIndex::new(page.get().saturating_add(1));
            }
        }
        Ok(None)
    }

    /// `true` when a producer of `page` holds a byte of `[start, end)` that lies in `page`. A dirty
    /// page without a known owner counts as fully held.
    fn producer_holds_page_bytes(&self, page: PageIndex, start: u64, end: u64) -> bool {
        let (page_start, page_end) = page_byte_bounds(page);
        let (start, end) = (start.max(page_start), end.min(page_end));
        let holds = |owner: &ProducerOwner| {
            self.producer_extents
                .get(owner)
                .is_none_or(|extents| extent_slice_intersects_range(extents, start, end))
        };
        let owners = self.page_producers.of(page);
        owners.is_empty() || owners.iter().any(holds)
    }

    /// Watches `pages`, the pages of `ranges`, for writes and returns a `(PageIndex, ContentEpoch)`
    /// stamp for each.
    ///
    /// Returns `true` when `page` has repeatedly taken CPU write faults immediately after
    /// GPU producer landing, so landing should leave it `Quiet`/`Untracked` (`RW` on CPU open)
    /// instead of re-arming `PAGE_READONLY` and triggering a second `RO -> RW` write fault.
    #[inline]
    #[must_use]
    pub fn page_skip_land_rearm(&self, page: PageIndex) -> bool {
        self.read_record_or_default(page).land_write_streak >= 2
    }

    /// Like [`Self::arm_ro_and_snapshot_pages`], marking armed pages as `rearmed_by_land` so
    /// subsequent CPU write faults can adaptively disable speculative post-land RO re-arming.
    pub fn arm_ro_and_snapshot_pages_for_land(
        &mut self,
        pages: &[PageIndex],
        ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<ArmRoPagesOutcome, PageLedgerError> {
        self.arm_ro_and_snapshot_pages_inner(pages, ranges, true)
    }

    /// A page that a GPU producer holds only outside `ranges` keeps its producer: it is stamped
    /// with an epoch of its own, which ends as soon as the page is written or a producer reaches
    /// bytes it did not hold.
    pub fn arm_ro_and_snapshot_pages(
        &mut self,
        pages: &[PageIndex],
        ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<ArmRoPagesOutcome, PageLedgerError> {
        self.arm_ro_and_snapshot_pages_inner(pages, ranges, false)
    }

    fn arm_ro_and_snapshot_pages_inner(
        &mut self,
        pages: &[PageIndex],
        ranges: &[(GuestPAddr, ByteLen)],
        from_land: bool,
    ) -> Result<ArmRoPagesOutcome, PageLedgerError> {
        for &page in pages {
            self.validate_page(page)?;
            let rec = self.read_record_or_default(page);
            match rec.protection_state {
                PageProtectionState::Volatile => return Ok(ArmRoPagesOutcome::Volatile),
                PageProtectionState::Producer | PageProtectionState::Landing(_) => {
                    if ranges.iter().any(|&(paddr, len)| {
                        let start = paddr.get();
                        let end = start.saturating_add(len.get());
                        let (page_start, page_end) = page_byte_bounds(page);
                        start < page_end
                            && end > page_start
                            && self.producer_holds_page_bytes(page, start, end)
                    }) {
                        return Ok(ArmRoPagesOutcome::ProducerBlocked);
                    }
                }
                PageProtectionState::Armed
                | PageProtectionState::Untracked
                | PageProtectionState::Quiet => {}
            }
            if !rec.has_any_watch() {
                if rec.watch_images.checked_add(1).is_none() {
                    return Err(PageLedgerError::RefCountOverflow { page });
                }
                if stamp_watch_owner(page).is_none() {
                    return Err(PageLedgerError::PageOutOfBounds {
                        page,
                        total_pages: self.total_guest_pages,
                    });
                }
            }
        }

        let mut changed_pages = Vec::new();
        let mut stamps = Vec::with_capacity(pages.len());
        for &page in pages {
            let state = self.read_record_or_default(page).protection_state;
            if state.is_producer_or_landing() && !self.is_stamped_beside(page) {
                // Older stamps of this page never proved which bytes the producer holds.
                let epoch = self.content_epoch_clock.advance()?;
                if let Some(rec) = self.ensure_record_mut(page) {
                    rec.content_epoch = epoch;
                }
                self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
                self.insert_stamped_beside(page);
            }
            let Some(rec) = self.ensure_record_mut(page) else {
                continue;
            };
            if matches!(
                state,
                PageProtectionState::Untracked | PageProtectionState::Quiet
            ) {
                rec.protection_state = PageProtectionState::Armed;
                changed_pages.push(page);
            }
            if from_land {
                if rec.protection_state == PageProtectionState::Armed {
                    rec.rearmed_by_land = true;
                }
            } else {
                rec.rearmed_by_land = false;
                rec.land_write_streak = rec.land_write_streak.saturating_sub(1);
            }
            stamps.push((page, rec.content_epoch));
            if !rec.has_any_watch() {
                rec.watch_images = rec.watch_images.saturating_add(1);
                if let Some(owner) = stamp_watch_owner(page) {
                    let next_page = PageIndex::new(page.get().saturating_add(1));
                    let _ = self.watch_owners.insert(owner, vec![(page, next_page)]);
                }
            }
        }
        for &page in &changed_pages {
            self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
        }
        if !changed_pages.is_empty() {
            self.ro_arm_seq = self.ro_arm_seq.wrapping_add(1);
            let _ = self.recompute_host_pages_slice(&changed_pages);
        }
        Ok(ArmRoPagesOutcome::Armed {
            changed_pages,
            stamps,
        })
    }

    /// Like [`Self::arm_ro_and_snapshot_pages`], but tolerates up to `max_volatile`
    /// `Volatile` pages and producer pages whose overlapping owners all satisfy
    /// `allow_producer`. Allowed overlapping producer pages are returned in `producer_pages`
    /// without inserting into `stamped_beside_producer`, keeping `PAGE_STAMP_GPU_DIRTY_BIT` intact.
    /// Returns `TooManyVolatile` or `ProducerBlocked` with zero mutations if limits are violated.
    pub fn arm_ro_and_snapshot_pages_partial(
        &mut self,
        pages: &[PageIndex],
        ranges: &[(GuestPAddr, ByteLen)],
        max_volatile: usize,
        allow_producer: impl Fn(ProducerOwner) -> bool,
    ) -> Result<ArmRoPartialOutcome, PageLedgerError> {
        let mut volatile_count = 0_usize;
        let mut allowed_prod_pages: Vec<PageIndex> = Vec::new();
        for &page in pages {
            self.validate_page(page)?;
            let rec = self.read_record_or_default(page);
            match rec.protection_state {
                PageProtectionState::Volatile => {
                    volatile_count = volatile_count.saturating_add(1);
                    continue;
                }
                PageProtectionState::Producer | PageProtectionState::Landing(_) => {
                    let (page_start, page_end) = page_byte_bounds(page);
                    let mut overlaps_producer = false;
                    for &owner in self.page_producers.of(page) {
                        let Some(exts) = self.producer_extents.get(&owner) else {
                            continue;
                        };
                        let hits = exts.iter().any(|ext| {
                            let es = ext.paddr.get().max(page_start);
                            let ee = ext.end_paddr().min(page_end);
                            es < ee
                                && ranges.iter().any(|&(paddr, len)| {
                                    let rs = paddr.get();
                                    let re = rs.saturating_add(len.get());
                                    rs < ee && re > es
                                })
                        });
                        if hits {
                            if !allow_producer(owner) {
                                return Ok(ArmRoPartialOutcome::ProducerBlocked);
                            }
                            overlaps_producer = true;
                        }
                    }
                    if overlaps_producer {
                        allowed_prod_pages.push(page);
                    }
                }
                PageProtectionState::Armed
                | PageProtectionState::Untracked
                | PageProtectionState::Quiet => {}
            }
            if !rec.has_any_watch() {
                if rec.watch_images.checked_add(1).is_none() {
                    return Err(PageLedgerError::RefCountOverflow { page });
                }
                if stamp_watch_owner(page).is_none() {
                    return Err(PageLedgerError::PageOutOfBounds {
                        page,
                        total_pages: self.total_guest_pages,
                    });
                }
            }
        }

        if volatile_count > max_volatile {
            return Ok(ArmRoPartialOutcome::TooManyVolatile {
                volatile_pages: volatile_count,
                total_pages: pages.len(),
            });
        }

        let mut changed_pages = Vec::new();
        let mut stamps = Vec::with_capacity(
            pages
                .len()
                .saturating_sub(volatile_count)
                .saturating_sub(allowed_prod_pages.len()),
        );
        let mut unarmed_volatile = Vec::with_capacity(volatile_count);
        let mut producer_pages = Vec::with_capacity(allowed_prod_pages.len());
        let mut allowed_idx = 0_usize;
        for &page in pages {
            let state = self.read_record_or_default(page).protection_state;
            if state == PageProtectionState::Volatile {
                unarmed_volatile.push(page);
                continue;
            }
            if allowed_prod_pages.get(allowed_idx) == Some(&page) {
                allowed_idx = allowed_idx.saturating_add(1);
                if let Some(rec) = self.ensure_record_mut(page)
                    && !rec.has_any_watch()
                {
                    rec.watch_images = rec.watch_images.saturating_add(1);
                    if let Some(owner) = stamp_watch_owner(page) {
                        let next_page = PageIndex::new(page.get().saturating_add(1));
                        let _ = self.watch_owners.insert(owner, vec![(page, next_page)]);
                    }
                }
                producer_pages.push(page);
                continue;
            }
            if state.is_producer_or_landing() && !self.is_stamped_beside(page) {
                let epoch = self.content_epoch_clock.advance()?;
                if let Some(rec) = self.ensure_record_mut(page) {
                    rec.content_epoch = epoch;
                }
                self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
                self.insert_stamped_beside(page);
            }
            let Some(rec) = self.ensure_record_mut(page) else {
                continue;
            };
            if matches!(
                state,
                PageProtectionState::Untracked | PageProtectionState::Quiet
            ) {
                rec.protection_state = PageProtectionState::Armed;
                changed_pages.push(page);
            }
            rec.rearmed_by_land = false;
            rec.land_write_streak = rec.land_write_streak.saturating_sub(1);
            stamps.push((page, rec.content_epoch));
            if !rec.has_any_watch() {
                rec.watch_images = rec.watch_images.saturating_add(1);
                if let Some(owner) = stamp_watch_owner(page) {
                    let next_page = PageIndex::new(page.get().saturating_add(1));
                    let _ = self.watch_owners.insert(owner, vec![(page, next_page)]);
                }
            }
        }
        for &page in &changed_pages {
            self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
        }
        if !changed_pages.is_empty() {
            self.ro_arm_seq = self.ro_arm_seq.wrapping_add(1);
            let _ = self.recompute_host_pages_slice(&changed_pages);
        }
        Ok(ArmRoPartialOutcome::Armed {
            changed_pages,
            stamps,
            unarmed_volatile,
            producer_pages,
        })
    }

    /// Ends the stamps handed out beside a producer on `[start_page, end_page)`, which was written.
    fn end_stamps_beside_producer(&mut self, start_page: PageIndex, end_page: PageIndex) {
        if self.stamped_beside_producer.is_empty()
            || end_page.get() <= self.stamped_beside_min
            || start_page.get() > self.stamped_beside_max
        {
            return;
        }
        while let Some(&page) = self
            .stamped_beside_producer
            .range(start_page..end_page)
            .next()
        {
            self.remove_stamped_beside(page);
            self.bump_armed_invalidation_for_page(page);
        }
    }

    /// Ends the stamps handed out beside a producer on every page where `owner` is about to hold
    /// bytes of `[range_start, range_end)` that it did not hold yet.
    fn end_stamps_reached_by_producer(
        &mut self,
        owner: ProducerOwner,
        start_page: PageIndex,
        end_page: PageIndex,
        range_start: u64,
        range_end: u64,
    ) {
        if self.stamped_beside_producer.is_empty()
            || end_page.get() <= self.stamped_beside_min
            || start_page.get() > self.stamped_beside_max
        {
            return;
        }
        let held = self
            .producer_extents
            .get(&owner)
            .map_or(&[][..], Vec::as_slice);
        let reached: Vec<PageIndex> = self
            .stamped_beside_producer
            .range(start_page..end_page)
            .copied()
            .filter(|&page| {
                let (page_start, page_end) = page_byte_bounds(page);
                !extent_slice_covers_range(
                    held,
                    range_start.max(page_start),
                    range_end.min(page_end),
                )
            })
            .collect();
        for page in reached {
            self.remove_stamped_beside(page);
            self.bump_armed_invalidation_for_page(page);
        }
    }

    /// Revalidates `span` against `space` (`§7.1`) and registers an idempotent multi-segment
    /// write-watch covering every [`SpanSegment::Mapped`] run captured in `span`.
    ///
    /// Fails closed with [`PageLedgerError::StaleSpan`] without mutating the ledger if `space`
    /// changed mapping epoch or does not match the span's originating address space.
    pub fn watch_write_span<A: VirtualAddress>(
        &mut self,
        owner: ResourceOwner,
        space: &AddressSpace<A>,
        span: &ValidatedSpan<A>,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        let segments = span.check_current(space)?;
        let mut ranges = Vec::new();
        for &segment in segments {
            if let SpanSegment::Mapped { paddr, len, .. } = segment {
                ranges.push((paddr, len));
            }
        }
        self.watch_write_ranges(owner, &ranges)
    }

    /// Removes `owner`'s write-watch registration idempotently across all its registered segments.
    pub fn unwatch_write(&mut self, owner: ResourceOwner) -> ProtectionBatch {
        let Some(ranges) = self.watch_owners.remove(&owner) else {
            return ProtectionBatch::default();
        };
        let domain = owner.domain();
        for &(start_page, end_page) in &ranges {
            for idx in start_page.get()..end_page.get() {
                self.remove_watch_from_page(PageIndex::new(idx), domain);
            }
        }
        self.recompute_host_page_ranges(&ranges)
    }

    /// Re-arms `Quiet -> Armed` on already-watched pages inside `[paddr, paddr + len)` without
    /// modifying watch ownership or reference counts (`docs/architecture.md` §7.2).
    pub fn rearm_write_watch(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        for idx in start_page.get()..end_page.get() {
            let page = PageIndex::new(idx);
            let rec = self.read_record_or_default(page);
            if rec.has_any_watch()
                && rec.protection_state == PageProtectionState::Quiet
                && let Some(rec_mut) = self.ensure_record_mut(page)
            {
                rec_mut.protection_state = PageProtectionState::Armed;
            }
        }
        self.mark_stamp_mirror_dirty_range(start_page.get(), end_page.get());
        Ok(self.recompute_host_page_range(start_page, end_page))
    }

    fn remove_watch_from_page(&mut self, page: PageIndex, domain: ResourceDomain) {
        let mut invalidated_armed = false;
        if let Some(rec) = self.ensure_record_mut(page) {
            match domain {
                ResourceDomain::Buffer => rec.watch_buffers = rec.watch_buffers.saturating_sub(1),
                ResourceDomain::Image => rec.watch_images = rec.watch_images.saturating_sub(1),
            }
            if !rec.has_any_watch() && !rec.protection_state.is_producer_or_landing() {
                if rec.protection_state == PageProtectionState::Armed {
                    invalidated_armed = true;
                }
                let was_volatile = rec.protection_state == PageProtectionState::Volatile;
                rec.protection_state = PageProtectionState::Untracked;
                rec.reset_volatile_streaks();
                if was_volatile {
                    let _ = self.volatile_pages.remove(&page);
                }
            }
        }
        self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
        if invalidated_armed {
            self.bump_armed_invalidation_for_page(page);
        }
    }

    /// Marks `[paddr, paddr + len)` as a GPU producer for `owner` at lexicographical write position
    /// `write_pos = (WorkSeq, op_ordinal)` with `NoAccess` protection (`§7.2`–`§7.3`).
    ///
    /// Fails closed without mutating the ledger if any overlapping live or landed write shares the
    /// exact same `write_pos` ([`PageLedgerError::AmbiguousWriteOrder`]), or if `owner` already
    /// holds a newer live write on overlapping bytes ([`PageLedgerError::RegressedWritePos`]).
    pub fn mark_gpu_producer_at(
        &mut self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        write_pos: WritePos,
        fence_seq: GpuFenceSeq,
    ) -> Result<(Vec<ProducerArmToken>, ProtectionBatch), PageLedgerError> {
        if write_pos == WritePos::ZERO {
            return Err(PageLedgerError::InvalidWritePos);
        }
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        self.check_write_order_conflicts(
            owner,
            start_page,
            end_page,
            range_start,
            range_end,
            write_pos,
        )?;
        let Some(arm_gen) = self.next_arm_gen.checked_add(1) else {
            return Err(PageLedgerError::EpochExhausted);
        };
        self.next_arm_gen = arm_gen;

        self.end_stamps_reached_by_producer(owner, start_page, end_page, range_start, range_end);
        self.max_producer_write_pos = self.max_producer_write_pos.max(write_pos);
        let extents = self.producer_extents.entry(owner).or_default();
        put_extent(
            extents,
            ProducerExtent {
                owner,
                paddr,
                len,
                write_pos,
                fence_seq,
                arm_gen,
            },
        );
        let single_extent = extents.len() == 1;
        let fast_slot = ProducerSlotSnapshot {
            active_count: 1,
            arm_gen,
            latest_work_seq: write_pos.work_seq,
            latest_fence_seq: fence_seq,
        };
        let page_count =
            usize::try_from(end_page.get().saturating_sub(start_page.get())).unwrap_or(0);
        let mut tokens = Vec::with_capacity(page_count);
        let mut slots = None;
        for idx in start_page.get()..end_page.get() {
            let page = PageIndex::new(idx);
            let sole_owner = self.page_producers.add(page, owner);
            if sole_owner && single_extent && self.page_landings.is_empty() {
                let _ =
                    self.apply_single_owner_producer_page(page, owner.domain(), fast_slot, true);
            } else {
                if let Some(rec) = self.ensure_record_mut(page) {
                    rec.reset_volatile_streaks();
                }
                self.sync_page_after(page, &mut slots);
            }
            tokens.push(ProducerArmToken {
                page,
                owner,
                arm_gen,
                write_pos,
                fence_seq,
            });
        }

        let batch = self.recompute_host_page_range(start_page, end_page);
        Ok((tokens, batch))
    }

    /// Marks `[paddr, paddr + len)` as a GPU producer for `owner` at `WritePos::new(work_seq, 0)`
    /// (`op_ordinal = 0`, single-write-per-submit convenience wrapper, `§7.2`–`§7.3`).
    ///
    /// Prefer [`Self::mark_gpu_producer_at`] with explicit `(WorkSeq, op_ordinal)` in new
    /// integrations that may record multiple writes within the same submit.
    pub fn mark_gpu_producer(
        &mut self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
    ) -> Result<(Vec<ProducerArmToken>, ProtectionBatch), PageLedgerError> {
        self.mark_gpu_producer_at(owner, paddr, len, WritePos::new(work_seq, 0), fence_seq)
    }

    /// Returns `Ok(Some((page, is_left_closed)))` when `page_paddr` is a valid 4 KiB-aligned page
    /// with no watches, no sibling stamps, and no live GPU producer extents — eligible for
    /// unprotected whole-page report tracking (`Vibeden` `query_cache` model, zero `NOACCESS`
    /// `VirtualProtect` churn).
    pub fn is_page_unwatched_for_report(
        &self,
        page_paddr: GuestPAddr,
    ) -> Result<Option<(PageIndex, bool)>, PageLedgerError> {
        if (page_paddr.get() & (GUEST_PAGE_SIZE - 1)) != 0 {
            return Ok(None);
        }
        let (page, _) = self.validate_byte_range(page_paddr, ByteLen::new(GUEST_PAGE_SIZE))?;
        let rec = self.read_record_or_default(page);
        let eligible = !rec.has_any_watch()
            && !self.is_stamped_beside(page)
            && self.page_producers.of(page).is_empty();
        Ok(eligible.then_some((page, rec.left_closed)))
    }

    /// Marks `page_paddr` as a whole-page GPU producer when no watcher, sibling `stamped_beside_producer`,
    /// or other producer shares the 4 KiB page; otherwise falls back to exact `[exact_paddr, exact_paddr + exact_len)`.
    /// Returns `(true, batch)` when the whole page was registered.
    pub fn mark_gpu_producer_whole_page_if_unwatched(
        &mut self,
        owner: ProducerOwner,
        page_paddr: GuestPAddr,
        exact_paddr: GuestPAddr,
        exact_len: ByteLen,
        work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
    ) -> Result<(bool, ProtectionBatch), PageLedgerError> {
        let page_start = page_paddr.get();
        let page_end = page_start.saturating_add(GUEST_PAGE_SIZE);
        let exact_end = exact_paddr.get().saturating_add(exact_len.get());
        let valid_page = (page_start & (GUEST_PAGE_SIZE - 1)) == 0
            && exact_paddr.get() >= page_start
            && exact_end <= page_end;
        if !valid_page {
            let batch = self.mark_gpu_producer_batch_only(
                owner,
                exact_paddr,
                exact_len,
                work_seq,
                fence_seq,
            )?;
            return Ok((false, batch));
        }
        let (page, _) = self.validate_byte_range(page_paddr, ByteLen::new(GUEST_PAGE_SIZE))?;
        let rec = self.read_record_or_default(page);
        let has_other_owner = self.page_producers.of(page).iter().any(|&o| o != owner);
        let unwatched = !rec.has_any_watch() && !self.is_stamped_beside(page) && !has_other_owner;
        if unwatched {
            let batch = self.mark_gpu_producer_batch_only(
                owner,
                page_paddr,
                ByteLen::new(GUEST_PAGE_SIZE),
                work_seq,
                fence_seq,
            )?;
            Ok((true, batch))
        } else {
            let batch = self.mark_gpu_producer_batch_only(
                owner,
                exact_paddr,
                exact_len,
                work_seq,
                fence_seq,
            )?;
            Ok((false, batch))
        }
    }

    /// Narrows a previously whole-page producer extent for `owner` on `page_paddr` down to
    /// `exact_ranges` clipped to that 4 KiB page. Protection state stays `Producer` (`NoAccess`).
    pub fn narrow_gpu_producer_page_extents(
        &mut self,
        owner: ProducerOwner,
        page_paddr: GuestPAddr,
        exact_ranges: &[(GuestPAddr, ByteLen)],
    ) -> Result<bool, PageLedgerError> {
        let page_start = page_paddr.get();
        if (page_start & (GUEST_PAGE_SIZE - 1)) != 0 || exact_ranges.is_empty() {
            return Ok(false);
        }
        let _ = self.validate_byte_range(page_paddr, ByteLen::new(GUEST_PAGE_SIZE))?;
        let page_end = page_start.saturating_add(GUEST_PAGE_SIZE);
        let mut clipped: Vec<(u64, u64)> = Vec::with_capacity(exact_ranges.len());
        for &(pa, len) in exact_ranges {
            let s = pa.get().max(page_start);
            let e = pa.get().saturating_add(len.get()).min(page_end);
            if s < e {
                clipped.push((s, e));
            }
        }
        if clipped.is_empty() {
            return Ok(false);
        }
        let Some(extents) = self.producer_extents.get_mut(&owner) else {
            return Ok(false);
        };
        let Some(covering) = extents_on(extents, page_start, page_end)
            .iter()
            .find(|ext| ext.paddr.get() <= page_start && ext.end_paddr() >= page_end)
            .copied()
        else {
            return Ok(false);
        };
        let (write_pos, fence_seq, arm_gen) =
            (covering.write_pos, covering.fence_seq, covering.arm_gen);
        subtract_extent_range(extents, page_start, page_end, |_| true);
        for (s, e) in clipped {
            put_extent(
                extents,
                ProducerExtent {
                    owner,
                    paddr: GuestPAddr::new(s),
                    len: ByteLen::new(e.saturating_sub(s)),
                    write_pos,
                    fence_seq,
                    arm_gen,
                },
            );
        }
        Ok(true)
    }

    /// Returns `true` when `page` has no producer other than `owner` and is currently `Armed`
    /// or already `stamped_beside_producer`, so a partial-page self-write by `owner` can safely
    /// preserve a beside-stamp for `owner`'s own cache window.
    #[must_use]
    pub fn is_page_eligible_for_self_beside(&self, owner: ProducerOwner, page: PageIndex) -> bool {
        if !self.page_producers.of(page).iter().all(|&o| o == owner) {
            return false;
        }
        let rec = self.read_record_or_default(page);
        rec.protection_state == PageProtectionState::Armed || self.is_stamped_beside(page)
    }

    /// Like [`Self::restamp_sole_producer_beside_page`], returning `(prev_epoch, new_epoch)` so
    /// callers can prove no intervening write touched `page` even if an unrelated region bumped
    /// the global `armed_invalidation_epoch`.
    pub fn restamp_sole_producer_beside_page_with_prev(
        &mut self,
        owner: ProducerOwner,
        page: PageIndex,
    ) -> Result<Option<(ContentEpoch, ContentEpoch)>, PageLedgerError> {
        let owners = self.page_producers.of(page);
        if owners.len() != 1 || owners.first().copied() != Some(owner) {
            return Ok(None);
        }
        let rec_snap = self.read_record_or_default(page);
        if !rec_snap.protection_state.is_producer_or_landing() {
            return Ok(None);
        }
        let prev_epoch = rec_snap.content_epoch;
        if self.is_stamped_beside(page) {
            return Ok(Some((prev_epoch, prev_epoch)));
        }
        let need_watch = !rec_snap.has_any_watch();
        let watch_owner = if need_watch {
            if rec_snap.watch_images.checked_add(1).is_none() {
                return Err(PageLedgerError::RefCountOverflow { page });
            }
            let Some(wo) = stamp_watch_owner(page) else {
                return Err(PageLedgerError::PageOutOfBounds {
                    page,
                    total_pages: self.total_guest_pages,
                });
            };
            Some(wo)
        } else {
            None
        };
        let epoch = self.content_epoch_clock.advance()?;
        if let Some(rec) = self.ensure_record_mut(page) {
            rec.content_epoch = epoch;
            if let Some(wo) = watch_owner {
                rec.watch_images = rec.watch_images.saturating_add(1);
                let next_page = PageIndex::new(page.get().saturating_add(1));
                let _ = self.watch_owners.insert(wo, vec![(page, next_page)]);
            }
        }
        self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
        self.insert_stamped_beside(page);
        Ok(Some((prev_epoch, epoch)))
    }

    /// Re-stamps `page` in `stamped_beside_producer` when `owner` is its sole active producer.
    ///
    /// If `page` is already stamped beside `owner`, returns its existing `ContentEpoch` without
    /// advancing the clock. Otherwise advances `ContentEpoch` (invalidating any other reader's
    /// older stamp on `page`), ensures a watch refcount is active so `page` settles back to
    /// `Armed` on landing, and inserts `page` into `stamped_beside_producer`.
    pub fn restamp_sole_producer_beside_page(
        &mut self,
        owner: ProducerOwner,
        page: PageIndex,
    ) -> Result<Option<ContentEpoch>, PageLedgerError> {
        Ok(self
            .restamp_sole_producer_beside_page_with_prev(owner, page)?
            .map(|(_, ep)| ep))
    }

    /// Marks `[paddr, paddr + len)` as a GPU producer for `owner` without allocating per-page
    /// [`ProducerArmToken`]s when the caller only needs the resulting [`ProtectionBatch`].
    pub fn mark_gpu_producer_batch_only(
        &mut self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        let write_pos = WritePos::new(work_seq, 0);
        if write_pos == WritePos::ZERO {
            return Err(PageLedgerError::InvalidWritePos);
        }
        let Some(arm_gen) = self.next_arm_gen.checked_add(1) else {
            return Err(PageLedgerError::EpochExhausted);
        };
        self.next_arm_gen = arm_gen;
        self.mark_gpu_producer_batch_only_with_arm_gen(
            owner, paddr, len, write_pos, fence_seq, arm_gen,
        )
    }

    /// Marks multiple physical ranges of one `(owner, work_seq, fence_seq)` GPU producer write
    /// under a single shared `arm_gen` so multi-segment surfaces stay on the fast chunk path
    /// during both arming and subsequent hand-over discards.
    pub fn mark_gpu_producer_ranges_batch_only(
        &mut self,
        owner: ProducerOwner,
        ranges: &[(GuestPAddr, ByteLen)],
        work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        if ranges.is_empty() {
            return Ok(ProtectionBatch {
                transitions: Vec::new(),
                skipped_noop_host_pages: 0,
            });
        }
        let write_pos = WritePos::new(work_seq, 0);
        if write_pos == WritePos::ZERO {
            return Err(PageLedgerError::InvalidWritePos);
        }
        let Some(arm_gen) = self.next_arm_gen.checked_add(1) else {
            return Err(PageLedgerError::EpochExhausted);
        };
        self.next_arm_gen = arm_gen;
        if let &[(paddr, len)] = ranges {
            return self.mark_gpu_producer_batch_only_with_arm_gen(
                owner, paddr, len, write_pos, fence_seq, arm_gen,
            );
        }
        let mut transitions = Vec::new();
        let mut skipped_noop_host_pages = 0_u64;
        for &(paddr, len) in ranges {
            let batch = self.mark_gpu_producer_batch_only_with_arm_gen(
                owner, paddr, len, write_pos, fence_seq, arm_gen,
            )?;
            skipped_noop_host_pages =
                skipped_noop_host_pages.saturating_add(batch.skipped_noop_host_pages);
            if !batch.transitions.is_empty() {
                transitions.extend(batch.transitions);
            }
        }
        Ok(ProtectionBatch {
            transitions,
            skipped_noop_host_pages,
        })
    }

    /// Shared single-pass chunk walk replacing all `old_owners -> new_owner` across `ranges` with
    /// zero `Empty`/`left_closed` intermediate state or `PageStampMirror` churn when pages were
    /// already exclusively owned by `old_owners` in `Producer` / `NoAccess` state.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper sharing the single-pass chunk replacement walk"
    )]
    fn replace_owners_ranges_chunked(
        &mut self,
        old_owners: &[ProducerOwner],
        new_owner: ProducerOwner,
        ranges: &[(GuestPAddr, ByteLen)],
        write_pos: WritePos,
        fence_seq: GpuFenceSeq,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        let Some(arm_gen) = self.next_arm_gen.checked_add(1) else {
            return Err(PageLedgerError::EpochExhausted);
        };
        self.next_arm_gen = arm_gen;
        self.max_producer_write_pos = self.max_producer_write_pos.max(write_pos);
        let mut new_exts = Vec::with_capacity(ranges.len());
        for &(paddr, len) in ranges {
            new_exts.push(ProducerExtent {
                owner: new_owner,
                paddr,
                len,
                write_pos,
                fence_seq,
                arm_gen,
            });
        }
        self.producer_extents.insert(new_owner, new_exts);

        let domain = new_owner.domain();
        let fast_slot = ProducerSlotSnapshot {
            active_count: 1,
            arm_gen,
            latest_work_seq: write_pos.work_seq,
            latest_fence_seq: fence_seq,
        };
        let mut slots = None;
        let mut statuses = [0_u8; 256];
        let mut volatile_to_remove: Vec<PageIndex> = Vec::new();
        let mut armed_to_bump: Vec<PageIndex> = Vec::new();
        let mut fallback_pages: Vec<PageIndex> = Vec::new();
        let mut all_transitions = Vec::new();
        let mut total_skipped = 0_u64;

        for &(paddr, len) in ranges {
            let start_page = PageIndex::from_paddr(paddr);
            let end_page = PageIndex::new(
                paddr
                    .get()
                    .saturating_add(len.get())
                    .div_ceil(GUEST_PAGE_SIZE),
            );
            let range_start = paddr.get();
            let range_end = range_start.saturating_add(len.get());
            self.end_stamps_reached_by_producer(
                new_owner,
                start_page,
                end_page,
                range_start,
                range_end,
            );
            let mut any_prot_change = false;
            let mut cur_idx = start_page.get();
            let end_idx = end_page.get();
            while cur_idx < end_idx {
                let n = self.page_producers.replace_owners_chunk_statuses(
                    cur_idx,
                    end_idx,
                    old_owners,
                    new_owner,
                    &mut statuses,
                );
                if n == 0 {
                    break;
                }
                if let Some(rec_slice) = self.ensure_chunk_slice_mut(cur_idx, n) {
                    let mut any_mirror_dirty = false;
                    volatile_to_remove.clear();
                    armed_to_bump.clear();
                    fallback_pages.clear();
                    let st_slice = statuses.get(..n).unwrap_or(&[]);
                    for (rel, (rec, &status)) in rec_slice.iter_mut().zip(st_slice.iter()).enumerate() {
                        if status == 0
                            && rec.protection_state == PageProtectionState::Producer
                            && rec.host_access == HostPageAccess::NoAccess
                            && !rec.left_closed
                        {
                            if domain == ProducerDomain::ImageProducer
                                && rec.buffer_producer.active_count == 0
                                && rec.query_producer.active_count == 0
                                && !rec.rearmed_by_land
                                && rec.volatile_write_streak == 0
                                && rec.volatile_clean_streak == 0
                                && !rec.producers_in_ram
                                && rec.visibility == VisibilityState::DeviceDirty
                            {
                                rec.image_producer = fast_slot;
                            } else {
                                rec.rearmed_by_land = false;
                                rec.reset_volatile_streaks();
                                rec.buffer_producer = ProducerSlotSnapshot::default();
                                rec.image_producer = ProducerSlotSnapshot::default();
                                rec.query_producer = ProducerSlotSnapshot::default();
                                match domain {
                                    ProducerDomain::BufferProducer => {
                                        rec.buffer_producer = fast_slot;
                                    }
                                    ProducerDomain::ImageProducer => {
                                        rec.image_producer = fast_slot;
                                    }
                                    ProducerDomain::QueryProducer => {
                                        rec.query_producer = fast_slot;
                                    }
                                }
                                rec.producers_in_ram = false;
                                rec.visibility = VisibilityState::DeviceDirty;
                            }
                        } else if status == 0 || status == 1 {
                            let was_producer = rec.protection_state == PageProtectionState::Producer;
                            let was_armed = rec.protection_state == PageProtectionState::Armed;
                            let was_volatile = rec.protection_state == PageProtectionState::Volatile;
                            if was_armed && rec.rearmed_by_land {
                                rec.land_write_streak = rec.land_write_streak.saturating_sub(1);
                            }
                            rec.rearmed_by_land = false;
                            if rec.host_access != HostPageAccess::NoAccess {
                                any_prot_change = true;
                            }
                            rec.reset_volatile_streaks();
                            rec.buffer_producer = ProducerSlotSnapshot::default();
                            rec.image_producer = ProducerSlotSnapshot::default();
                            rec.query_producer = ProducerSlotSnapshot::default();
                            match domain {
                                ProducerDomain::BufferProducer => rec.buffer_producer = fast_slot,
                                ProducerDomain::ImageProducer => rec.image_producer = fast_slot,
                                ProducerDomain::QueryProducer => rec.query_producer = fast_slot,
                            }
                            rec.producers_in_ram = false;
                            let was_left_closed = rec.left_closed;
                            rec.left_closed = false;
                            rec.protection_state = PageProtectionState::Producer;
                            rec.visibility = VisibilityState::DeviceDirty;
                            if !was_producer || was_left_closed {
                                any_mirror_dirty = true;
                            }
                            if was_volatile {
                                volatile_to_remove
                                    .push(PageIndex::new(cur_idx.saturating_add(rel as u64)));
                            }
                            if was_armed {
                                armed_to_bump
                                    .push(PageIndex::new(cur_idx.saturating_add(rel as u64)));
                            }
                        } else {
                            fallback_pages.push(PageIndex::new(cur_idx.saturating_add(rel as u64)));
                        }
                    }
                    if any_mirror_dirty {
                        self.mark_stamp_mirror_dirty_range(
                            cur_idx,
                            cur_idx.saturating_add(n as u64),
                        );
                    }
                    for &p in &volatile_to_remove {
                        let _ = self.volatile_pages.remove(&p);
                    }
                    for &p in &armed_to_bump {
                        self.bump_armed_invalidation_for_page(p);
                    }
                    for &p in &fallback_pages {
                        let stayed = self.sync_page_after_opt(p, &mut slots, false, true);
                        any_prot_change |= !stayed;
                    }
                } else {
                    for rel in 0..n {
                        let page = PageIndex::new(cur_idx.saturating_add(rel as u64));
                        let stayed = self.sync_page_after_opt(page, &mut slots, false, true);
                        any_prot_change |= !stayed;
                    }
                }
                cur_idx = cur_idx.saturating_add(n as u64);
            }
            if !any_prot_change {
                let skipped = end_page.get().saturating_sub(start_page.get());
                self.counters.noop_protection_skips =
                    self.counters.noop_protection_skips.saturating_add(skipped);
                total_skipped = total_skipped.saturating_add(skipped);
            } else {
                let batch = self.recompute_host_page_range(start_page, end_page);
                total_skipped = total_skipped.saturating_add(batch.skipped_noop_host_pages);
                if !batch.transitions.is_empty() {
                    all_transitions.extend(batch.transitions);
                }
            }
        }
        Ok(ProtectionBatch {
            transitions: all_transitions,
            skipped_noop_host_pages: total_skipped,
        })
    }

    /// Returns `true` iff every `(start, end)` interval in `sub` is completely covered by
    /// sorted/merged `ranges`.
    fn intervals_covered_by_ranges(
        sub: &[(u64, u64)],
        ranges: &[(GuestPAddr, ByteLen)],
    ) -> bool {
        sub.iter().all(|&(s, e)| {
            ranges.iter().any(|&(paddr, len)| {
                let rs = paddr.get();
                let re = rs.saturating_add(len.get());
                rs <= s && e <= re
            })
        })
    }

    fn replace_owner_ranges_chunked(
        &mut self,
        old_owner: ProducerOwner,
        new_owner: ProducerOwner,
        ranges: &[(GuestPAddr, ByteLen)],
        write_pos: WritePos,
        fence_seq: GpuFenceSeq,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        self.replace_owners_ranges_chunked(&[old_owner], new_owner, ranges, write_pos, fence_seq)
    }

    /// Checks write-order conflicts for `new_owner` over `ranges` at `write_pos`, ignoring every
    /// owner in `replaced_owners` (which are being removed from those pages in the same atomic
    /// hand-over step).
    fn check_write_order_conflicts_except_many(
        &self,
        new_owner: ProducerOwner,
        replaced_owners: &[ProducerOwner],
        ranges: &[(GuestPAddr, ByteLen)],
        write_pos: WritePos,
    ) -> Result<(), PageLedgerError> {
        if write_pos > self.max_producer_write_pos && write_pos > self.max_landed_write_pos {
            return Ok(());
        }
        for &(paddr, len) in ranges {
            let range_start = paddr.get();
            let range_end = range_start.saturating_add(len.get());
            if write_pos <= self.max_producer_write_pos {
                if self.producer_extents.len() <= 256 {
                    for (&other, exts) in &self.producer_extents {
                        if replaced_owners.contains(&other) {
                            continue;
                        }
                        for ext in extents_on(exts, range_start, range_end) {
                            let paddr = GuestPAddr::new(ext.paddr.get().max(range_start));
                            match ext.write_pos.cmp(&write_pos) {
                                std::cmp::Ordering::Equal => {
                                    return Err(PageLedgerError::AmbiguousWriteOrder {
                                        owner: new_owner,
                                        conflicting_owner: Some(other),
                                        write_pos,
                                        paddr,
                                    });
                                }
                                std::cmp::Ordering::Greater if other == new_owner => {
                                    return Err(PageLedgerError::RegressedWritePos {
                                        owner: new_owner,
                                        existing_pos: ext.write_pos,
                                        attempted_pos: write_pos,
                                        paddr,
                                    });
                                }
                                std::cmp::Ordering::Greater | std::cmp::Ordering::Less => {}
                            }
                        }
                    }
                } else {
                    let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
                    let mut stack_owners = [new_owner; 8];
                    let mut heap_owners = Vec::new();
                    let n = self.page_producers.collect_distinct_owners_in_range(
                        start_page,
                        end_page,
                        &mut stack_owners,
                        &mut heap_owners,
                    );
                    for &other in stack_owners
                        .get(..n)
                        .unwrap_or(&[])
                        .iter()
                        .chain(heap_owners.iter())
                    {
                        if !replaced_owners.contains(&other) {
                            self.check_write_order_after(
                                other,
                                new_owner,
                                (range_start, range_end),
                                write_pos,
                            )?;
                        }
                    }
                }
            }
            if write_pos <= self.max_landed_write_pos {
                for (&start, &(end, landed_pos)) in self.landed_work_seq.range(..range_end).rev() {
                    if end <= range_start {
                        break;
                    }
                    if landed_pos == write_pos {
                        return Err(PageLedgerError::AmbiguousWriteOrder {
                            owner: new_owner,
                            conflicting_owner: None,
                            write_pos,
                            paddr: GuestPAddr::new(start.max(range_start)),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// Checks write-order conflicts for `new_owner` over `ranges` at `write_pos`, ignoring
    /// `replaced_owner` (which is being removed from those pages in the same atomic step).
    fn check_write_order_conflicts_except(
        &self,
        new_owner: ProducerOwner,
        replaced_owner: ProducerOwner,
        ranges: &[(GuestPAddr, ByteLen)],
        write_pos: WritePos,
    ) -> Result<(), PageLedgerError> {
        self.check_write_order_conflicts_except_many(new_owner, &[replaced_owner], ranges, write_pos)
    }

    /// Multi-owner generalized single-pass hand-over for `mark_and_trim_image_producers_batch`.
    ///
    /// Fuses all eligible `discards` and `trims` (up to 64 of each) whose removed 4 KiB page
    /// intervals lie inside `new_owner`'s merged page span (and whose remaining extents, if any,
    /// do not touch `new_owner`'s pages) into ONE `replace_owners_ranges_chunked` walk —
    /// supporting non-4 KiB-aligned BlockLinear `ranges` and multiple simultaneous source
    /// surfaces without `One -> Two -> One` churn.
    ///
    /// Returns `Some(Ok((batch, handled_discards_mask, handled_trims_mask)))` on success, or
    /// `None` without mutating state when no discard/trim is eligible or preconditions fail.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "fuses multi-discard and multi-trim hand-overs under one single-pass ledger walk"
    )]
    pub fn try_replace_producers_for_mark_batch_only(
        &mut self,
        discards: &[(ProducerOwner, ProducerDiscardReason)],
        trims: &[(ProducerOwner, &[(GuestPAddr, ByteLen)])],
        new_owner: ProducerOwner,
        ranges: &[(GuestPAddr, ByteLen)],
        work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
    ) -> Option<Result<(ProtectionBatch, u64, u64), PageLedgerError>> {
        if (discards.is_empty() && trims.is_empty())
            || ranges.is_empty()
            || self.host_page_size.get() != GUEST_PAGE_SIZE
            || self.producer_extents.contains_key(&new_owner)
        {
            return None;
        }
        let write_pos = WritePos::new(work_seq, 0);
        if write_pos == WritePos::ZERO {
            return None;
        }
        // Build merged 4 KiB page intervals covered by `ranges`, validating bounds and ensuring
        // no active landing intersects `ranges`.
        let mut new_page_intervals: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for &(paddr, len) in ranges {
            if len.is_zero() {
                return None;
            }
            let Ok((sp, ep)) = self.validate_byte_range(paddr, len) else {
                return None;
            };
            if !self.page_landings.is_empty()
                && self.page_landings.range(sp..ep).next().is_some()
            {
                return None;
            }
            new_page_intervals.push((sp.get(), ep.get()));
        }
        merge_u64_intervals(&mut new_page_intervals);
        let page_interval_covered = |ps: u64, pe: u64| -> bool {
            let idx = new_page_intervals.partition_point(|&(_, e)| e <= ps);
            new_page_intervals
                .get(idx)
                .is_some_and(|&(ns, ne)| ns <= ps && pe <= ne)
        };
        let page_interval_disjoint = |ps: u64, pe: u64| -> bool {
            let idx = new_page_intervals.partition_point(|&(_, e)| e <= ps);
            new_page_intervals
                .get(idx)
                .is_none_or(|&(ns, _)| ns >= pe)
        };

        let mut replaced_owners: Vec<ProducerOwner> = Vec::with_capacity(discards.len().saturating_add(trims.len()));
        let mut accepted_discards: Vec<(usize, ProducerOwner, ProducerDiscardReason, u64)> = Vec::new();
        let mut accepted_trims: Vec<(usize, ProducerOwner, Vec<ProducerExtent>)> = Vec::new();
        let mut handled_discards_mask: u64 = 0;
        let mut handled_trims_mask: u64 = 0;

        for (di, &(old_owner, reason)) in discards.iter().enumerate().take(64) {
            if old_owner == new_owner
                || old_owner.domain() != new_owner.domain()
                || replaced_owners.contains(&old_owner)
            {
                continue;
            }
            let Some(old_extents) = self.producer_extents.get(&old_owner) else {
                continue;
            };
            if old_extents.is_empty() {
                continue;
            }
            let mut discarded_bytes = 0_u64;
            let mut all_pages_covered = true;
            for ext in old_extents {
                let ps = PageIndex::from_paddr(ext.paddr).get();
                let pe = ext.end_paddr().div_ceil(GUEST_PAGE_SIZE);
                if !page_interval_covered(ps, pe) {
                    all_pages_covered = false;
                    break;
                }
                discarded_bytes = discarded_bytes.saturating_add(ext.len.get());
            }
            if all_pages_covered {
                replaced_owners.push(old_owner);
                accepted_discards.push((di, old_owner, reason, discarded_bytes));
                handled_discards_mask |= 1_u64 << di;
            }
        }

        let mut cuts_scratch: Vec<(u64, u64)> = Vec::new();
        for (ti, &(old_owner, cut_ranges)) in trims.iter().enumerate().take(64) {
            if old_owner == new_owner
                || old_owner.domain() != new_owner.domain()
                || cut_ranges.is_empty()
                || replaced_owners.contains(&old_owner)
            {
                continue;
            }
            let Some(old_extents) = self.producer_extents.get(&old_owner) else {
                continue;
            };
            cuts_scratch.clear();
            for &(paddr, len) in cut_ranges {
                if !len.is_zero() {
                    let start = paddr.get();
                    cuts_scratch.push((start, start.saturating_add(len.get())));
                }
            }
            if cuts_scratch.is_empty() {
                continue;
            }
            merge_u64_intervals(&mut cuts_scratch);
            let (updated, mut removed_page_intervals, discarded_bytes) =
                trim_extents_by_cuts(old_extents, &cuts_scratch);
            if discarded_bytes == 0 || removed_page_intervals.is_empty() {
                continue;
            }
            merge_u64_intervals(&mut removed_page_intervals);
            if !removed_page_intervals
                .iter()
                .all(|&(ps, pe)| page_interval_covered(ps, pe))
            {
                continue;
            }
            let updated_disjoint = updated.iter().all(|ext| {
                let es = PageIndex::from_paddr(ext.paddr).get();
                let ee = ext.end_paddr().div_ceil(GUEST_PAGE_SIZE);
                page_interval_disjoint(es, ee)
            });
            if !updated_disjoint {
                continue;
            }
            replaced_owners.push(old_owner);
            accepted_trims.push((ti, old_owner, updated));
            handled_trims_mask |= 1_u64 << ti;
        }

        if replaced_owners.is_empty() {
            return None;
        }
        if self
            .check_write_order_conflicts_except_many(new_owner, &replaced_owners, ranges, write_pos)
            .is_err()
        {
            return None;
        }
        if self.next_arm_gen.checked_add(1).is_none() {
            return Some(Err(PageLedgerError::EpochExhausted));
        }

        for &(_, old_owner, _, _) in &accepted_discards {
            let _ = self.producer_extents.remove(&old_owner);
        }
        for (_, old_owner, updated) in accepted_trims {
            if updated.is_empty() {
                let _ = self.producer_extents.remove(&old_owner);
            } else {
                self.producer_extents.insert(old_owner, updated);
            }
        }
        let res = self.replace_owners_ranges_chunked(
            &replaced_owners,
            new_owner,
            ranges,
            write_pos,
            fence_seq,
        );
        match res {
            Ok(batch) => {
                for &(_, old_owner, reason, discarded_bytes) in &accepted_discards {
                    self.counters.recovery_producer_discards =
                        self.counters.recovery_producer_discards.saturating_add(1);
                    self.counters.recovery_discarded_bytes = self
                        .counters
                        .recovery_discarded_bytes
                        .saturating_add(discarded_bytes);
                    if self.recovery_discards.len() < MAX_RECOVERY_DISCARD_RECORDS {
                        self.recovery_discards.push(ProducerDiscardRecord {
                            owner: old_owner,
                            reason,
                            discarded_bytes: ByteLen::new(discarded_bytes),
                        });
                    }
                }
                Some(Ok((batch, handled_discards_mask, handled_trims_mask)))
            }
            Err(err) => Some(Err(err)),
        }
    }

    /// Single-pass atomic RT hand-over: when `old_owner` is being discarded (full extent removal)
    /// and all of `old_owner`'s extents are covered by `new_owner`'s page-aligned physical byte
    /// `ranges` with no in-flight landings or write-order conflicts, replaces
    /// `One(old_owner) -> One(new_owner)` (and marks any extra uncovered pages) in one chunk walk
    /// without `Empty`/`left_closed` intermediate state or `PageStampMirror` churn.
    ///
    /// Returns `None` when preconditions do not hold so the caller falls back to the general
    /// two-step discard + mark path with zero state mutated.
    #[expect(
        clippy::too_many_arguments,
        reason = "single-pass owner replacement fuses discard and mark under one chunk walk"
    )]
    pub fn try_replace_discarded_producer_owner_batch_only(
        &mut self,
        old_owner: ProducerOwner,
        reason: ProducerDiscardReason,
        new_owner: ProducerOwner,
        ranges: &[(GuestPAddr, ByteLen)],
        work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
    ) -> Option<Result<ProtectionBatch, PageLedgerError>> {
        if old_owner == new_owner
            || old_owner.domain() != new_owner.domain()
            || ranges.is_empty()
            || self.host_page_size.get() != GUEST_PAGE_SIZE
            || self.producer_extents.contains_key(&new_owner)
        {
            return None;
        }
        let write_pos = WritePos::new(work_seq, 0);
        if write_pos == WritePos::ZERO {
            return None;
        }
        let old_extents = self.producer_extents.get(&old_owner)?;
        if old_extents.is_empty() {
            return None;
        }
        for &(paddr, len) in ranges {
            let start = paddr.get();
            let byte_len = len.get();
            if byte_len == 0
                || (start & (GUEST_PAGE_SIZE - 1)) != 0
                || (byte_len & (GUEST_PAGE_SIZE - 1)) != 0
            {
                return None;
            }
            let Ok((sp, ep)) = self.validate_byte_range(paddr, len) else {
                return None;
            };
            if !self.page_landings.is_empty()
                && self.page_landings.range(sp..ep).next().is_some()
            {
                return None;
            }
        }
        let mut discarded_bytes = 0_u64;
        for ext in old_extents {
            let es = ext.paddr.get();
            let el = ext.len.get();
            let ee = es.saturating_add(el);
            let covered = ranges.iter().any(|&(paddr, len)| {
                let rs = paddr.get();
                let re = rs.saturating_add(len.get());
                rs <= es && ee <= re
            });
            if !covered {
                return None;
            }
            discarded_bytes = discarded_bytes.saturating_add(el);
        }
        if self
            .check_write_order_conflicts_except(new_owner, old_owner, ranges, write_pos)
            .is_err()
        {
            return None;
        }
        if self.next_arm_gen.checked_add(1).is_none() {
            return Some(Err(PageLedgerError::EpochExhausted));
        }
        let _ = self.producer_extents.remove(&old_owner);
        let res = self.replace_owner_ranges_chunked(old_owner, new_owner, ranges, write_pos, fence_seq);
        if res.is_ok() {
            self.counters.recovery_producer_discards =
                self.counters.recovery_producer_discards.saturating_add(1);
            self.counters.recovery_discarded_bytes = self
                .counters
                .recovery_discarded_bytes
                .saturating_add(discarded_bytes);
            if self.recovery_discards.len() < MAX_RECOVERY_DISCARD_RECORDS {
                self.recovery_discards.push(ProducerDiscardRecord {
                    owner: old_owner,
                    reason,
                    discarded_bytes: ByteLen::new(discarded_bytes),
                });
            }
        }
        Some(res)
    }

    /// Single-pass atomic trim + mark hand-over when `old_owner` is trimmed by `cut_ranges`
    /// whose removed page intervals are covered by `new_owner`'s page-aligned `ranges`.
    ///
    /// Returns `None` without mutating state when preconditions do not hold.
    #[expect(
        clippy::too_many_arguments,
        reason = "single-pass trim + mark hand-over avoids two full-surface walks under the gate"
    )]
    pub fn try_replace_trimmed_producer_owner_batch_only(
        &mut self,
        old_owner: ProducerOwner,
        cut_ranges: &[(GuestPAddr, ByteLen)],
        new_owner: ProducerOwner,
        ranges: &[(GuestPAddr, ByteLen)],
        work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
    ) -> Option<Result<ProtectionBatch, PageLedgerError>> {
        if old_owner == new_owner
            || old_owner.domain() != new_owner.domain()
            || cut_ranges.is_empty()
            || ranges.is_empty()
            || self.host_page_size.get() != GUEST_PAGE_SIZE
            || self.producer_extents.contains_key(&new_owner)
        {
            return None;
        }
        let write_pos = WritePos::new(work_seq, 0);
        if write_pos == WritePos::ZERO {
            return None;
        }
        let old_extents = self.producer_extents.get(&old_owner)?;
        for &(paddr, len) in ranges {
            let start = paddr.get();
            let byte_len = len.get();
            if byte_len == 0
                || (start & (GUEST_PAGE_SIZE - 1)) != 0
                || (byte_len & (GUEST_PAGE_SIZE - 1)) != 0
            {
                return None;
            }
            let Ok((sp, ep)) = self.validate_byte_range(paddr, len) else {
                return None;
            };
            if !self.page_landings.is_empty()
                && self.page_landings.range(sp..ep).next().is_some()
            {
                return None;
            }
        }
        let mut cuts: Vec<(u64, u64)> = Vec::with_capacity(cut_ranges.len());
        for &(paddr, len) in cut_ranges {
            if !len.is_zero() {
                let start = paddr.get();
                cuts.push((start, start.saturating_add(len.get())));
            }
        }
        if cuts.is_empty() {
            return None;
        }
        merge_u64_intervals(&mut cuts);
        if !Self::intervals_covered_by_ranges(&cuts, ranges) {
            return None;
        }
        let (updated, mut removed_page_intervals, discarded_bytes) =
            trim_extents_by_cuts(old_extents, &cuts);
        if discarded_bytes == 0 || removed_page_intervals.is_empty() {
            return None;
        }
        merge_u64_intervals(&mut removed_page_intervals);
        // Every page where `old_owner` is being removed must lie inside `ranges`, and no remaining
        // extent of `old_owner` may still touch any page inside `ranges` (so replacing `old_owner`
        // across all of `ranges` removes `old_owner` from the exact `removed_page_intervals`).
        let removed_covered = removed_page_intervals.iter().all(|&(ps, pe)| {
            ranges.iter().any(|&(paddr, len)| {
                let s = PageIndex::from_paddr(paddr).get();
                let e = paddr
                    .get()
                    .saturating_add(len.get())
                    .div_ceil(GUEST_PAGE_SIZE);
                s <= ps && pe <= e
            })
        });
        if !removed_covered {
            return None;
        }
        let updated_disjoint_from_ranges = updated.iter().all(|ext| {
            let es = PageIndex::from_paddr(ext.paddr).get();
            let ee = ext.end_paddr().div_ceil(GUEST_PAGE_SIZE);
            ranges.iter().all(|&(paddr, len)| {
                let rs = PageIndex::from_paddr(paddr).get();
                let re = paddr
                    .get()
                    .saturating_add(len.get())
                    .div_ceil(GUEST_PAGE_SIZE);
                ee <= rs || es >= re
            })
        });
        if !updated_disjoint_from_ranges {
            return None;
        }
        if self
            .check_write_order_conflicts_except(new_owner, old_owner, ranges, write_pos)
            .is_err()
        {
            return None;
        }
        if self.next_arm_gen.checked_add(1).is_none() {
            return Some(Err(PageLedgerError::EpochExhausted));
        }
        if updated.is_empty() {
            let _ = self.producer_extents.remove(&old_owner);
        } else {
            self.producer_extents.insert(old_owner, updated);
        }
        Some(self.replace_owner_ranges_chunked(
            old_owner,
            new_owner,
            ranges,
            write_pos,
            fence_seq,
        ))
    }

    fn mark_gpu_producer_batch_only_with_arm_gen(
        &mut self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        write_pos: WritePos,
        fence_seq: GpuFenceSeq,
        arm_gen: u64,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        self.check_write_order_conflicts(
            owner,
            start_page,
            end_page,
            range_start,
            range_end,
            write_pos,
        )?;

        self.end_stamps_reached_by_producer(owner, start_page, end_page, range_start, range_end);
        self.max_producer_write_pos = self.max_producer_write_pos.max(write_pos);
        let extents = self.producer_extents.entry(owner).or_default();
        put_extent(
            extents,
            ProducerExtent {
                owner,
                paddr,
                len,
                write_pos,
                fence_seq,
                arm_gen,
            },
        );
        let single_extent = if extents.len() == 1 {
            true
        } else if let Ok(idx) = extents.binary_search_by_key(&paddr.get(), |e| e.paddr.get()) {
            let prev_ok = idx == 0
                || extents
                    .get(idx.saturating_sub(1))
                    .is_some_and(|e| e.end_paddr().div_ceil(GUEST_PAGE_SIZE) <= start_page.get());
            let next_ok = idx.saturating_add(1) == extents.len()
                || extents
                    .get(idx.saturating_add(1))
                    .is_some_and(|e| PageIndex::from_paddr(e.paddr).get() >= end_page.get());
            prev_ok && next_ok
        } else {
            false
        };
        let fast_slot = ProducerSlotSnapshot {
            active_count: 1,
            arm_gen,
            latest_work_seq: write_pos.work_seq,
            latest_fence_seq: fence_seq,
        };

        let range_no_landings = self.page_landings.is_empty()
            || self
                .page_landings
                .range(start_page..end_page)
                .next()
                .is_none();
        let mut slots = None;
        let mut any_prot_change = self.host_page_size.get() != GUEST_PAGE_SIZE;
        let domain = owner.domain();
        let mut statuses = [0_u8; 256];
        let mut cur_idx = start_page.get();
        let end_idx = end_page.get();
        let mut volatile_to_remove: Vec<PageIndex> = Vec::new();
        let mut armed_to_bump: Vec<PageIndex> = Vec::new();
        let mut fallback_pages: Vec<PageIndex> = Vec::new();
        while cur_idx < end_idx {
            let n = self
                .page_producers
                .add_chunk_statuses(cur_idx, end_idx, owner, &mut statuses);
            if n == 0 {
                break;
            }
            if single_extent
                && range_no_landings
                && let Some(rec_slice) = self.ensure_chunk_slice_mut(cur_idx, n)
            {
                let mut any_mirror_dirty = false;
                volatile_to_remove.clear();
                armed_to_bump.clear();
                fallback_pages.clear();
                let st_slice = statuses.get(..n).unwrap_or(&[]);
                for (rel, (rec, &status)) in rec_slice.iter_mut().zip(st_slice.iter()).enumerate() {
                    let sole_owner = (status & 1) != 0;
                    let added_new = (status & 2) != 0;
                    if sole_owner {
                        let was_producer = rec.protection_state == PageProtectionState::Producer;
                        let was_armed = rec.protection_state == PageProtectionState::Armed;
                        let was_volatile = rec.protection_state == PageProtectionState::Volatile;
                        if was_armed && rec.rearmed_by_land {
                            rec.land_write_streak = rec.land_write_streak.saturating_sub(1);
                        }
                        rec.rearmed_by_land = false;
                        if rec.host_access != HostPageAccess::NoAccess {
                            any_prot_change = true;
                        }
                        rec.reset_volatile_streaks();
                        rec.buffer_producer = ProducerSlotSnapshot::default();
                        rec.image_producer = ProducerSlotSnapshot::default();
                        rec.query_producer = ProducerSlotSnapshot::default();
                        match domain {
                            ProducerDomain::BufferProducer => rec.buffer_producer = fast_slot,
                            ProducerDomain::ImageProducer => rec.image_producer = fast_slot,
                            ProducerDomain::QueryProducer => rec.query_producer = fast_slot,
                        }
                        rec.producers_in_ram = false;
                        rec.left_closed = false;
                        rec.protection_state = PageProtectionState::Producer;
                        rec.visibility = VisibilityState::DeviceDirty;
                        if !was_producer {
                            any_mirror_dirty = true;
                        }
                        if was_volatile {
                            volatile_to_remove.push(PageIndex::new(cur_idx.saturating_add(rel as u64)));
                        }
                        if was_armed {
                            armed_to_bump.push(PageIndex::new(cur_idx.saturating_add(rel as u64)));
                        }
                    } else if rec.protection_state == PageProtectionState::Producer {
                        let slot = match domain {
                            ProducerDomain::BufferProducer => &mut rec.buffer_producer,
                            ProducerDomain::ImageProducer => &mut rec.image_producer,
                            ProducerDomain::QueryProducer => &mut rec.query_producer,
                        };
                        let can_fast_update = if added_new {
                            slot.active_count = slot.active_count.saturating_add(1);
                            true
                        } else {
                            slot.active_count > 0
                                && fast_slot.arm_gen >= slot.arm_gen
                                && fast_slot.latest_work_seq >= slot.latest_work_seq
                                && fast_slot.latest_fence_seq >= slot.latest_fence_seq
                        };
                        if can_fast_update {
                            if rec.host_access != HostPageAccess::NoAccess {
                                any_prot_change = true;
                            }
                            slot.arm_gen = slot.arm_gen.max(fast_slot.arm_gen);
                            slot.latest_work_seq =
                                slot.latest_work_seq.max(fast_slot.latest_work_seq);
                            slot.latest_fence_seq =
                                slot.latest_fence_seq.max(fast_slot.latest_fence_seq);
                            rec.reset_volatile_streaks();
                            rec.producers_in_ram = false;
                            rec.left_closed = false;
                            rec.visibility = VisibilityState::DeviceDirty;
                        } else {
                            fallback_pages.push(PageIndex::new(cur_idx.saturating_add(rel as u64)));
                        }
                    } else {
                        fallback_pages.push(PageIndex::new(cur_idx.saturating_add(rel as u64)));
                    }
                }
                if any_mirror_dirty {
                    self.mark_stamp_mirror_dirty_range(cur_idx, cur_idx.saturating_add(n as u64));
                }
                for &p in &volatile_to_remove {
                    let _ = self.volatile_pages.remove(&p);
                }
                for &p in &armed_to_bump {
                    self.bump_armed_invalidation_for_page(p);
                }
                for &p in &fallback_pages {
                    let stayed = self.sync_page_after_opt(p, &mut slots, false, true);
                    any_prot_change |= !stayed;
                }
            } else {
                for (rel, &status) in statuses.get(..n).unwrap_or(&[]).iter().enumerate() {
                    let page = PageIndex::new(cur_idx.saturating_add(rel as u64));
                    let sole_owner = (status & 1) != 0;
                    let added_new = (status & 2) != 0;
                    let stayed_noaccess = if sole_owner && single_extent && range_no_landings {
                        self.apply_single_owner_producer_page(page, domain, fast_slot, true)
                    } else if added_new && single_extent && range_no_landings {
                        match self.apply_added_owner_producer_page(page, domain, fast_slot) {
                            Some(stayed) => stayed,
                            None => self.sync_page_after_opt(page, &mut slots, false, true),
                        }
                    } else if !added_new && range_no_landings {
                        match self.apply_existing_owner_producer_page(page, domain, fast_slot) {
                            Some(stayed) => stayed,
                            None => self.sync_page_after_opt(page, &mut slots, false, true),
                        }
                    } else {
                        self.sync_page_after_opt(page, &mut slots, !range_no_landings, true)
                    };
                    any_prot_change |= !stayed_noaccess;
                }
            }
            cur_idx = cur_idx.saturating_add(n as u64);
        }

        if !any_prot_change {
            let skipped = end_page.get().saturating_sub(start_page.get());
            self.counters.noop_protection_skips =
                self.counters.noop_protection_skips.saturating_add(skipped);
            return Ok(ProtectionBatch {
                transitions: Vec::new(),
                skipped_noop_host_pages: skipped,
            });
        }

        Ok(self.recompute_host_page_range(start_page, end_page))
    }

    fn check_write_order_conflicts(
        &self,
        owner: ProducerOwner,
        start_page: PageIndex,
        end_page: PageIndex,
        range_start: u64,
        range_end: u64,
        write_pos: WritePos,
    ) -> Result<(), PageLedgerError> {
        if write_pos > self.max_producer_write_pos && write_pos > self.max_landed_write_pos {
            return Ok(());
        }
        let range = (range_start, range_end);
        let page_count = end_page.get().saturating_sub(start_page.get());
        if write_pos <= self.max_producer_write_pos {
            if page_count == 1 {
                for &other in self.page_producers.of(start_page) {
                    self.check_write_order_after(other, owner, range, write_pos)?;
                }
            } else if page_count > 16 && self.producer_extents.len() <= 256 {
                for (&other, exts) in &self.producer_extents {
                    for ext in extents_on(exts, range_start, range_end) {
                        let paddr = GuestPAddr::new(ext.paddr.get().max(range_start));
                        match ext.write_pos.cmp(&write_pos) {
                            std::cmp::Ordering::Equal => {
                                return Err(PageLedgerError::AmbiguousWriteOrder {
                                    owner,
                                    conflicting_owner: Some(other),
                                    write_pos,
                                    paddr,
                                });
                            }
                            std::cmp::Ordering::Greater if other == owner => {
                                return Err(PageLedgerError::RegressedWritePos {
                                    owner,
                                    existing_pos: ext.write_pos,
                                    attempted_pos: write_pos,
                                    paddr,
                                });
                            }
                            std::cmp::Ordering::Greater | std::cmp::Ordering::Less => {}
                        }
                    }
                }
            } else {
                let mut stack_owners = [owner; 8];
                let mut heap_owners = Vec::new();
                let n = self.page_producers.collect_distinct_owners_in_range(
                    start_page,
                    end_page,
                    &mut stack_owners,
                    &mut heap_owners,
                );
                for &other in stack_owners
                    .get(..n)
                    .unwrap_or(&[])
                    .iter()
                    .chain(heap_owners.iter())
                {
                    self.check_write_order_after(other, owner, range, write_pos)?;
                }
            }
        }
        if write_pos <= self.max_landed_write_pos {
            for (&start, &(end, landed_pos)) in self.landed_work_seq.range(..range_end).rev() {
                if end <= range_start {
                    break;
                }
                if landed_pos == write_pos {
                    return Err(PageLedgerError::AmbiguousWriteOrder {
                        owner,
                        conflicting_owner: None,
                        write_pos,
                        paddr: GuestPAddr::new(start.max(range_start)),
                    });
                }
            }
        }
        Ok(())
    }

    /// Whether `owner` may write `range` at `write_pos` after what `other` wrote there.
    fn check_write_order_after(
        &self,
        other: ProducerOwner,
        owner: ProducerOwner,
        (range_start, range_end): (u64, u64),
        write_pos: WritePos,
    ) -> Result<(), PageLedgerError> {
        let extents = self.producer_extents.get(&other);
        for ext in extents.map_or(&[][..], |all| extents_on(all, range_start, range_end)) {
            let paddr = GuestPAddr::new(ext.paddr.get().max(range_start));
            match ext.write_pos.cmp(&write_pos) {
                std::cmp::Ordering::Equal => {
                    return Err(PageLedgerError::AmbiguousWriteOrder {
                        owner,
                        conflicting_owner: Some(other),
                        write_pos,
                        paddr,
                    });
                }
                std::cmp::Ordering::Greater if other == owner => {
                    return Err(PageLedgerError::RegressedWritePos {
                        owner,
                        existing_pos: ext.write_pos,
                        attempted_pos: write_pos,
                        paddr,
                    });
                }
                std::cmp::Ordering::Greater | std::cmp::Ordering::Less => {}
            }
        }
        Ok(())
    }

    /// Records an in-flight readback landing for `owner` (`fence_seq`) across `pages`, transitioning
    /// active `Producer` pages into `Landing(max_fence_seq)` while keeping `NoAccess`.
    pub fn begin_landing(
        &mut self,
        owner: ProducerOwner,
        pages: &[PageIndex],
        fence_seq: GpuFenceSeq,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        for &page in pages {
            self.validate_page(page)?;
            if !self.page_producers.of(page).contains(&owner) {
                return Err(PageLedgerError::NotProducerPage { page });
            }
        }

        for &page in pages {
            let landings = self.page_landings.entry(page).or_default();
            let merged = landings.get(&owner).map_or(fence_seq, |prev| {
                GpuFenceSeq::new(prev.get().max(fence_seq.get()))
            });
            let _ = landings.insert(owner, merged);
            self.sync_page_producer_state(page);
        }

        Ok(self.recompute_host_pages_slice(pages))
    }

    /// Disarms only matching extents of `token.owner` on `token.page` (`Rule 3–4`, `§7.3 Rule 1`),
    /// retiring completed `Landing` markers up to `completed_fence_seq`.
    ///
    /// Interprets `confirmed_work_seq` conservatively as `WritePos::new(confirmed_work_seq, 0)`
    /// (matching [`Self::mark_gpu_producer`]) so sub-submit writes at `op_ordinal > 0` are never
    /// disarmed by a bare `WorkSeq` cutoff, unlike query/ticket helpers which use
    /// [`WritePos::submit_end`]. Prefer [`Self::disarm_gpu_producer_at`] in new integrations.
    pub fn disarm_gpu_producer(
        &mut self,
        token: ProducerArmToken,
        confirmed_work_seq: WorkSeq,
        completed_fence_seq: GpuFenceSeq,
    ) -> Result<DisarmOutcome, PageLedgerError> {
        self.disarm_gpu_producer_at(
            token,
            WritePos::new(confirmed_work_seq, 0),
            completed_fence_seq,
        )
    }

    /// Disarms only matching extents of `token.owner` on `token.page` up to `confirmed_write_pos`,
    /// enforcing exact token identity and `completed_fence_seq >= ext.fence_seq` (`§7.3 Rule 1`).
    pub fn disarm_gpu_producer_at(
        &mut self,
        token: ProducerArmToken,
        confirmed_write_pos: WritePos,
        completed_fence_seq: GpuFenceSeq,
    ) -> Result<DisarmOutcome, PageLedgerError> {
        self.validate_page(token.page)?;
        let (page_start, _) = page_byte_bounds(token.page);
        self.disarm_gpu_producer_ranges_at(
            token,
            &[(GuestPAddr::new(page_start), ByteLen::new(GUEST_PAGE_SIZE))],
            confirmed_write_pos,
            completed_fence_seq,
        )
    }

    /// Disarms only matching extents of `token.owner` intersecting `ranges` within `token.page`,
    /// preserving untouched sub-ranges of the same page (`Rule 3–4`, `§7.3 Rule 1`).
    ///
    /// Interprets `confirmed_work_seq` conservatively as `WritePos::new(confirmed_work_seq, 0)`
    /// so sub-submit writes at `op_ordinal > 0` are never disarmed without an explicit [`WritePos`].
    /// Prefer [`Self::disarm_gpu_producer_ranges_at`] in new integrations.
    pub fn disarm_gpu_producer_ranges(
        &mut self,
        token: ProducerArmToken,
        ranges: &[(GuestPAddr, ByteLen)],
        confirmed_work_seq: WorkSeq,
        completed_fence_seq: GpuFenceSeq,
    ) -> Result<DisarmOutcome, PageLedgerError> {
        self.disarm_gpu_producer_ranges_at(
            token,
            ranges,
            WritePos::new(confirmed_work_seq, 0),
            completed_fence_seq,
        )
    }

    /// Disarms only matching extents of `token.owner` intersecting `ranges` within `token.page`
    /// whose `(arm_gen, write_pos, fence_seq)` match `token`, `ext.write_pos <= confirmed_write_pos`,
    /// and `completed_fence_seq >= ext.fence_seq` (`Rule 3–4`, `§7.3 Rule 1`).
    ///
    /// `completed_fence_seq` is the host GPU fence that physically completed for this readback
    /// (which may be newer than `token.fence_seq`), used both to prove the producer fence completed
    /// and to retire completed `Landing` markers without disturbing newer in-flight readbacks.
    pub fn disarm_gpu_producer_ranges_at(
        &mut self,
        token: ProducerArmToken,
        ranges: &[(GuestPAddr, ByteLen)],
        confirmed_write_pos: WritePos,
        completed_fence_seq: GpuFenceSeq,
    ) -> Result<DisarmOutcome, PageLedgerError> {
        self.validate_page(token.page)?;
        for &(paddr, len) in ranges {
            let _ = self.validate_byte_range(paddr, len)?;
        }

        let (page_start, page_end) = page_byte_bounds(token.page);
        let mut clipped = Vec::with_capacity(ranges.len());
        for &(paddr, len) in ranges {
            let start = paddr.get().max(page_start);
            let end = paddr.get().saturating_add(len.get()).min(page_end);
            clipped.push((start, end));
        }
        merge_u64_intervals(&mut clipped);
        if clipped.is_empty() {
            return Ok(DisarmOutcome::NotActive);
        }

        let (has_intersecting, has_matching, max_gen, max_work) = self
            .producer_extents
            .get(&token.owner)
            .map_or((false, false, 0, WorkSeq::ZERO), |exts| {
                summarize_owner_intervals_extents(
                    exts,
                    &clipped,
                    token,
                    confirmed_write_pos,
                    completed_fence_seq,
                )
            });

        if !has_intersecting {
            if self.clear_page_landing_for_owner(token.page, token.owner, Some(completed_fence_seq))
            {
                self.sync_page_producer_state(token.page);
            }
            return Ok(DisarmOutcome::NotActive);
        }
        if !has_matching {
            self.counters.stale_disarm_rejections =
                self.counters.stale_disarm_rejections.saturating_add(1);
            if self.clear_page_landing_for_owner(token.page, token.owner, Some(completed_fence_seq))
            {
                self.sync_page_producer_state(token.page);
            }
            return Ok(DisarmOutcome::StaleSuperseded {
                current_arm_gen: max_gen,
                latest_work_seq: max_work,
            });
        }

        let owner_still_on_page = if let Some(extents) = self.producer_extents.get_mut(&token.owner)
        {
            for &(cut_start, cut_end) in &clipped {
                subtract_extent_range(extents, cut_start, cut_end, |ext| {
                    extent_disarmable_by_token(ext, token, confirmed_write_pos, completed_fence_seq)
                });
            }
            if extents.is_empty() {
                let _ = self.producer_extents.remove(&token.owner);
                false
            } else {
                extent_slice_intersects_range(extents, page_start, page_end)
            }
        } else {
            false
        };

        if owner_still_on_page {
            let _ = self.clear_page_landing_for_owner(
                token.page,
                token.owner,
                Some(completed_fence_seq),
            );
        } else {
            self.page_producers.remove(token.page, token.owner);
            let _ = self.clear_page_landing_for_owner(token.page, token.owner, None);
        }
        self.sync_page_producer_state(token.page);

        let page_still_producer = !self.page_producers.of(token.page).is_empty();
        let protection_batch = if page_still_producer {
            ProtectionBatch::default()
        } else {
            self.recompute_host_pages_slice(&[token.page])
        };

        Ok(DisarmOutcome::Disarmed {
            page_still_producer,
            protection_batch,
        })
    }

    /// Bulk-disarms a single producer extent `[paddr, paddr + len)` for `owner` in one pass
    /// instead of repeating extent subtraction and host-page recomputation once per 4 KiB page.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ProducerArmToken fields plus confirmed_write_pos and completed_fence_seq"
    )]
    pub fn disarm_gpu_producer_extent_at(
        &mut self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        arm_gen: u64,
        write_pos: WritePos,
        fence_seq: GpuFenceSeq,
        confirmed_write_pos: WritePos,
        completed_fence_seq: GpuFenceSeq,
    ) -> Result<DisarmOutcome, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        let cut_start = paddr.get();
        let cut_end = cut_start.saturating_add(len.get());
        let clipped = [(cut_start, cut_end)];
        let probe_token = ProducerArmToken {
            page: start_page,
            owner,
            arm_gen,
            write_pos,
            fence_seq,
        };
        let (has_intersecting, has_matching, max_gen, max_work) = self
            .producer_extents
            .get(&owner)
            .map_or((false, false, 0, WorkSeq::ZERO), |exts| {
                summarize_owner_intervals_extents(
                    exts,
                    &clipped,
                    probe_token,
                    confirmed_write_pos,
                    completed_fence_seq,
                )
            });

        if !has_intersecting {
            for idx in start_page.get()..end_page.get() {
                let page = PageIndex::new(idx);
                if self.clear_page_landing_for_owner(page, owner, Some(completed_fence_seq)) {
                    self.sync_page_producer_state(page);
                }
            }
            return Ok(DisarmOutcome::NotActive);
        }
        if !has_matching {
            self.counters.stale_disarm_rejections =
                self.counters.stale_disarm_rejections.saturating_add(1);
            for idx in start_page.get()..end_page.get() {
                let page = PageIndex::new(idx);
                if self.clear_page_landing_for_owner(page, owner, Some(completed_fence_seq)) {
                    self.sync_page_producer_state(page);
                }
            }
            return Ok(DisarmOutcome::StaleSuperseded {
                current_arm_gen: max_gen,
                latest_work_seq: max_work,
            });
        }

        let owner_removed = if let Some(extents) = self.producer_extents.get_mut(&owner) {
            subtract_extent_range(extents, cut_start, cut_end, |ext| {
                extent_disarmable_by_token(
                    ext,
                    probe_token,
                    confirmed_write_pos,
                    completed_fence_seq,
                )
            });
            if extents.is_empty() {
                let _ = self.producer_extents.remove(&owner);
                true
            } else {
                false
            }
        } else {
            true
        };

        let has_remaining_in_range = !owner_removed
            && start_page.get() < end_page.get()
            && self.producer_extents.get(&owner).is_some_and(|exts| {
                let range_start = page_byte_bounds(start_page).0;
                let range_end =
                    page_byte_bounds(PageIndex::new(end_page.get().saturating_sub(1))).1;
                extent_slice_intersects_range(exts, range_start, range_end)
            });

        let mut any_still_producer = false;
        let mut any_cleared = false;
        let mut pages_to_recompute: Vec<PageIndex> = Vec::new();
        let no_landings = self.page_landings.is_empty();
        for idx in start_page.get()..end_page.get() {
            let page = PageIndex::new(idx);
            let owner_still_on_page = if !has_remaining_in_range {
                false
            } else {
                let (page_start, page_end) = page_byte_bounds(page);
                self.producer_extents
                    .get(&owner)
                    .is_some_and(|exts| extent_slice_intersects_range(exts, page_start, page_end))
            };
            let page_still_producer = if owner_still_on_page {
                if !no_landings {
                    let _ =
                        self.clear_page_landing_for_owner(page, owner, Some(completed_fence_seq));
                }
                self.sync_page_producer_state(page);
                !self.page_producers.of(page).is_empty()
            } else {
                let emptied = self.page_producers.remove(page, owner);
                if !no_landings {
                    let _ = self.clear_page_landing_for_owner(page, owner, None);
                }
                if emptied && no_landings {
                    self.clear_producer_state_on_empty_page(page);
                    false
                } else {
                    self.sync_page_producer_state(page);
                    !self.page_producers.of(page).is_empty()
                }
            };
            if page_still_producer {
                if !any_still_producer && any_cleared {
                    pages_to_recompute.extend((start_page.get()..idx).map(PageIndex::new));
                }
                any_still_producer = true;
            } else {
                any_cleared = true;
                if any_still_producer {
                    pages_to_recompute.push(page);
                }
            }
        }

        let protection_batch = if !any_cleared {
            ProtectionBatch::default()
        } else if !any_still_producer {
            self.recompute_host_page_range(start_page, end_page)
        } else {
            self.recompute_host_pages_slice(&pages_to_recompute)
        };

        Ok(DisarmOutcome::Disarmed {
            page_still_producer: any_still_producer,
            protection_batch,
        })
    }

    /// Verifies that `owner` has no unlanded GPU producer extents remaining on the exact path
    /// (`docs/architecture.md` §7.2).
    ///
    /// Fails closed with [`PageLedgerError::UnlandedProducerBytes`] without mutating the ledger
    /// while `owner` still holds live producer extents. To discard unlanded GPU output under a
    /// declared lifecycle or recovery boundary, call [`Self::discard_producer_owner_for_recovery`].
    pub fn unregister_producer_owner(
        &mut self,
        owner: ProducerOwner,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        if let Some(extents) = self.producer_extents.get(&owner) {
            let remaining = extents
                .iter()
                .fold(0_u64, |acc, ext| acc.saturating_add(ext.len.get()));
            return Err(PageLedgerError::UnlandedProducerBytes {
                owner,
                remaining_bytes: ByteLen::new(remaining),
            });
        }
        Ok(ProtectionBatch::default())
    }

    /// Explicitly discards all unlanded GPU producer extents belonging to `owner` under a declared
    /// lifecycle or recovery boundary (`PRINCIPLES.md`, `docs/architecture.md` §7.2).
    ///
    /// Non-empty discards increment [`PageLedgerCounters::recovery_producer_discards`] and
    /// [`PageLedgerCounters::recovery_discarded_bytes`] and append an audit record (capped at
    /// [`MAX_RECOVERY_DISCARD_RECORDS`]) visible through [`Self::recovery_discards`]. Idempotent
    /// when `owner` has no live extents.
    pub fn discard_producer_owner_for_recovery(
        &mut self,
        owner: ProducerOwner,
        reason: ProducerDiscardReason,
    ) -> ProducerDiscardOutcome {
        let Some(extents) = self.producer_extents.remove(&owner) else {
            return ProducerDiscardOutcome::default();
        };
        let mut discarded_bytes = 0_u64;
        let mut stack_intervals = [(0_u64, 0_u64); 8];
        let mut heap_intervals: Vec<(u64, u64)> = Vec::new();
        let merged_intervals: &[(u64, u64)] = if extents.len() <= stack_intervals.len() {
            let mut count = 0usize;
            for ext in extents {
                discarded_bytes = discarded_bytes.saturating_add(ext.len.get());
                let start = PageIndex::from_paddr(ext.paddr).get();
                let end = ext.end_paddr().div_ceil(GUEST_PAGE_SIZE);
                if start < end
                    && let Some(slot) = stack_intervals.get_mut(count)
                {
                    *slot = (start, end);
                    count = count.saturating_add(1);
                }
            }
            let used = stack_intervals.get_mut(..count).unwrap_or(&mut []);
            let merged_len = merge_u64_intervals_in_place(used);
            stack_intervals.get(..merged_len).unwrap_or(&[])
        } else {
            heap_intervals.reserve(extents.len());
            for ext in extents {
                discarded_bytes = discarded_bytes.saturating_add(ext.len.get());
                let start = PageIndex::from_paddr(ext.paddr).get();
                let end = ext.end_paddr().div_ceil(GUEST_PAGE_SIZE);
                if start < end {
                    heap_intervals.push((start, end));
                }
            }
            merge_u64_intervals(&mut heap_intervals);
            heap_intervals.as_slice()
        };
        let protection_batch = self.remove_owner_page_intervals_chunked(owner, merged_intervals);
        self.counters.recovery_producer_discards =
            self.counters.recovery_producer_discards.saturating_add(1);
        self.counters.recovery_discarded_bytes = self
            .counters
            .recovery_discarded_bytes
            .saturating_add(discarded_bytes);
        if self.recovery_discards.len() < MAX_RECOVERY_DISCARD_RECORDS {
            self.recovery_discards.push(ProducerDiscardRecord {
                owner,
                reason,
                discarded_bytes: ByteLen::new(discarded_bytes),
            });
        }
        ProducerDiscardOutcome {
            discarded_bytes: ByteLen::new(discarded_bytes),
            protection_batch,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "chunked 256-page owner-removal fast path shared by discard and trim"
    )]
    fn remove_owner_page_intervals_chunked(
        &mut self,
        owner: ProducerOwner,
        merged_intervals: &[(u64, u64)],
    ) -> ProtectionBatch {
        let no_landings_global = self.page_landings.is_empty();
        let mut slots = None;
        let mut last_sole: Option<(ProducerOwner, Option<ProducerSlotSnapshot>)> = None;
        let mut any_prot_change = self.host_page_size.get() != GUEST_PAGE_SIZE;
        let mut total_pages = 0_u64;
        let mut outcomes = [RemoveOutcome::Empty; 256];
        let mut volatile_to_remove: Vec<PageIndex> = Vec::new();
        let mut armed_to_bump: Vec<PageIndex> = Vec::new();
        let mut empty_beside_pages: Vec<PageIndex> = Vec::new();
        let mut fallback_pages: Vec<PageIndex> = Vec::new();
        for &(start, end) in merged_intervals {
            total_pages = total_pages.saturating_add(end.saturating_sub(start));
            let range_no_landings = no_landings_global
                || self
                    .page_landings
                    .range(PageIndex::new(start)..PageIndex::new(end))
                    .next()
                    .is_none();
            let mut cur_idx = start;
            while cur_idx < end {
                let n = self
                    .page_producers
                    .remove_chunk_outcomes(cur_idx, end, owner, &mut outcomes);
                if n == 0 {
                    break;
                }
                let out_slice = outcomes.get(..n).unwrap_or(&[]);
                if range_no_landings {
                    // Resolve the primary remaining sole owner (typical hand-over case) once
                    // before borrowing the 256-page chunk slice mutably.
                    let mut chunk_sole: Option<(ProducerOwner, ProducerSlotSnapshot)> = None;
                    for &rem in out_slice {
                        if let RemoveOutcome::Sole(sole_rem) = rem {
                            let fast_slot = match last_sole {
                                Some((cached_owner, cached_slot)) if cached_owner == sole_rem => {
                                    cached_slot
                                }
                                _ => {
                                    let resolved = self.producer_extents.get(&sole_rem).and_then(
                                        |exts| match exts.as_slice() {
                                            [ext] => Some(ProducerSlotSnapshot {
                                                active_count: 1,
                                                arm_gen: ext.arm_gen,
                                                latest_work_seq: ext.write_pos.work_seq,
                                                latest_fence_seq: ext.fence_seq,
                                            }),
                                            [first, rest @ ..] => {
                                                let same_meta = rest.iter().all(|e| {
                                                    e.arm_gen == first.arm_gen
                                                        && e.write_pos.work_seq
                                                            == first.write_pos.work_seq
                                                        && e.fence_seq == first.fence_seq
                                                });
                                                let page_disjoint = same_meta
                                                    && exts.windows(2).all(|w| {
                                                        w.first().zip(w.get(1)).is_some_and(
                                                            |(a, b)| {
                                                                a.end_paddr()
                                                                    .div_ceil(GUEST_PAGE_SIZE)
                                                                    <= PageIndex::from_paddr(
                                                                        b.paddr,
                                                                    )
                                                                    .get()
                                                            },
                                                        )
                                                    });
                                                page_disjoint.then_some(ProducerSlotSnapshot {
                                                    active_count: 1,
                                                    arm_gen: first.arm_gen,
                                                    latest_work_seq: first.write_pos.work_seq,
                                                    latest_fence_seq: first.fence_seq,
                                                })
                                            }
                                            [] => None,
                                        },
                                    );
                                    last_sole = Some((sole_rem, resolved));
                                    resolved
                                }
                            };
                            if let Some(slot) = fast_slot {
                                chunk_sole = Some((sole_rem, slot));
                            }
                            break;
                        }
                    }
                    let has_beside = !self.stamped_beside_producer.is_empty();
                    if let Some(rec_slice) = self.ensure_chunk_slice_mut(cur_idx, n) {
                        let mut any_mirror_dirty = false;
                        let mut left_closed_count = 0_u64;
                        volatile_to_remove.clear();
                        armed_to_bump.clear();
                        empty_beside_pages.clear();
                        fallback_pages.clear();
                        for (rel, (rec, &rem)) in rec_slice.iter_mut().zip(out_slice.iter()).enumerate() {
                            match rem {
                                RemoveOutcome::Empty => {
                                    any_mirror_dirty = true;
                                    let was_armed =
                                        rec.protection_state == PageProtectionState::Armed;
                                    let was_volatile =
                                        rec.protection_state == PageProtectionState::Volatile;
                                    let was_closed = rec.is_closed_by_producer();
                                    rec.left_closed |= was_closed;
                                    left_closed_count =
                                        left_closed_count.saturating_add(u64::from(was_closed));
                                    rec.buffer_producer = ProducerSlotSnapshot::default();
                                    rec.image_producer = ProducerSlotSnapshot::default();
                                    rec.query_producer = ProducerSlotSnapshot::default();
                                    rec.visibility = VisibilityState::GuestAuthoritative;
                                    rec.protection_state = rec.settled_non_producer_state();
                                    if rec.host_access != rec.cpu_access() {
                                        any_prot_change = true;
                                    }
                                    if has_beside {
                                        empty_beside_pages.push(PageIndex::new(
                                            cur_idx.saturating_add(rel as u64),
                                        ));
                                    }
                                    if was_volatile
                                        && rec.protection_state != PageProtectionState::Volatile
                                    {
                                        volatile_to_remove.push(PageIndex::new(
                                            cur_idx.saturating_add(rel as u64),
                                        ));
                                    }
                                    if was_armed
                                        && rec.protection_state != PageProtectionState::Armed
                                    {
                                        armed_to_bump.push(PageIndex::new(
                                            cur_idx.saturating_add(rel as u64),
                                        ));
                                    }
                                }
                                RemoveOutcome::Sole(sole_rem) => {
                                    if let Some((cached_owner, fast_slot)) = chunk_sole
                                        && cached_owner == sole_rem
                                    {
                                        if rec.protection_state == PageProtectionState::Producer
                                            && rec.host_access == HostPageAccess::NoAccess
                                        {
                                            rec.buffer_producer = ProducerSlotSnapshot::default();
                                            rec.image_producer = ProducerSlotSnapshot::default();
                                            rec.query_producer = ProducerSlotSnapshot::default();
                                            match sole_rem.domain() {
                                                ProducerDomain::BufferProducer => {
                                                    rec.buffer_producer = fast_slot;
                                                }
                                                ProducerDomain::ImageProducer => {
                                                    rec.image_producer = fast_slot;
                                                }
                                                ProducerDomain::QueryProducer => {
                                                    rec.query_producer = fast_slot;
                                                }
                                            }
                                            rec.producers_in_ram = false;
                                            rec.left_closed = false;
                                            rec.visibility = VisibilityState::DeviceDirty;
                                        } else {
                                            let was_producer = rec.protection_state
                                                == PageProtectionState::Producer;
                                            let was_armed =
                                                rec.protection_state == PageProtectionState::Armed;
                                            let was_volatile = rec.protection_state
                                                == PageProtectionState::Volatile;
                                            if rec.host_access != HostPageAccess::NoAccess {
                                                any_prot_change = true;
                                            }
                                            rec.buffer_producer = ProducerSlotSnapshot::default();
                                            rec.image_producer = ProducerSlotSnapshot::default();
                                            rec.query_producer = ProducerSlotSnapshot::default();
                                            match sole_rem.domain() {
                                                ProducerDomain::BufferProducer => {
                                                    rec.buffer_producer = fast_slot;
                                                }
                                                ProducerDomain::ImageProducer => {
                                                    rec.image_producer = fast_slot;
                                                }
                                                ProducerDomain::QueryProducer => {
                                                    rec.query_producer = fast_slot;
                                                }
                                            }
                                            rec.producers_in_ram = false;
                                            rec.left_closed = false;
                                            rec.protection_state = PageProtectionState::Producer;
                                            rec.visibility = VisibilityState::DeviceDirty;
                                            if !was_producer {
                                                any_mirror_dirty = true;
                                            }
                                            if was_volatile {
                                                volatile_to_remove.push(PageIndex::new(
                                                    cur_idx.saturating_add(rel as u64),
                                                ));
                                            }
                                            if was_armed {
                                                armed_to_bump.push(PageIndex::new(
                                                    cur_idx.saturating_add(rel as u64),
                                                ));
                                            }
                                        }
                                    } else {
                                        fallback_pages.push(PageIndex::new(
                                            cur_idx.saturating_add(rel as u64),
                                        ));
                                    }
                                }
                                RemoveOutcome::Many => {
                                    fallback_pages.push(PageIndex::new(
                                        cur_idx.saturating_add(rel as u64),
                                    ));
                                }
                            }
                        }
                        self.counters.pages_left_closed = self
                            .counters
                            .pages_left_closed
                            .saturating_add(left_closed_count);
                        if any_mirror_dirty {
                            self.mark_stamp_mirror_dirty_range(
                                cur_idx,
                                cur_idx.saturating_add(n as u64),
                            );
                        }
                        for &p in &empty_beside_pages {
                            self.remove_stamped_beside(p);
                        }
                        for &p in &volatile_to_remove {
                            let _ = self.volatile_pages.remove(&p);
                        }
                        for &p in &armed_to_bump {
                            self.bump_armed_invalidation_for_page(p);
                        }
                        for &p in &fallback_pages {
                            let stayed = self.sync_page_after_opt(p, &mut slots, false, false);
                            any_prot_change |= !stayed;
                        }
                        cur_idx = cur_idx.saturating_add(n as u64);
                        continue;
                    }
                }
                for (rel, &rem) in out_slice.iter().enumerate() {
                    let page = PageIndex::new(cur_idx.saturating_add(rel as u64));
                    if !range_no_landings {
                        let _ = self.clear_page_landing_for_owner(page, owner, None);
                    }
                    match rem {
                        RemoveOutcome::Empty => {
                            any_prot_change = true;
                            if range_no_landings {
                                self.clear_producer_state_on_empty_page(page);
                            } else {
                                let _ = self.sync_page_after_opt(page, &mut slots, true, false);
                            }
                        }
                        RemoveOutcome::Sole(_) | RemoveOutcome::Many => {
                            let stayed_noaccess = self.sync_page_after_opt(
                                page,
                                &mut slots,
                                !range_no_landings,
                                false,
                            );
                            any_prot_change |= !stayed_noaccess;
                        }
                    }
                }
                cur_idx = cur_idx.saturating_add(n as u64);
            }
        }
        if any_prot_change {
            let mut stack_ranges = [(PageIndex::new(0), PageIndex::new(0)); 8];
            let mut heap_ranges: Vec<(PageIndex, PageIndex)> = Vec::new();
            let page_ranges: &[(PageIndex, PageIndex)] =
                if merged_intervals.len() <= stack_ranges.len() {
                    for (slot, &(s, e)) in stack_ranges.iter_mut().zip(merged_intervals.iter()) {
                        *slot = (PageIndex::new(s), PageIndex::new(e));
                    }
                    stack_ranges.get(..merged_intervals.len()).unwrap_or(&[])
                } else {
                    heap_ranges.extend(
                        merged_intervals
                            .iter()
                            .map(|&(s, e)| (PageIndex::new(s), PageIndex::new(e))),
                    );
                    heap_ranges.as_slice()
                };
            self.recompute_host_page_ranges(page_ranges)
        } else {
            self.counters.noop_protection_skips = self
                .counters
                .noop_protection_skips
                .saturating_add(total_pages);
            ProtectionBatch {
                transitions: Vec::new(),
                skipped_noop_host_pages: total_pages,
            }
        }
    }

    /// Subtracts `cut_ranges` from `owner`'s live unlanded GPU producer extents without disturbing
    /// `owner`'s remaining extents (`write_pos`, `fence_seq`, `arm_gen`).
    ///
    /// `owner` is removed from `page_producers` only on guest 4 KiB pages where no remaining
    /// extent of `owner` intersects the page; boundary pages where `owner` still holds bytes stay
    /// intact. When all extents of `owner` are trimmed away, `owner` is removed cleanly.
    pub fn trim_producer_owner_ranges(
        &mut self,
        owner: ProducerOwner,
        cut_ranges: &[(GuestPAddr, ByteLen)],
    ) -> ProducerDiscardOutcome {
        let mut cuts: Vec<(u64, u64)> = Vec::with_capacity(cut_ranges.len());
        for &(paddr, len) in cut_ranges {
            if len.is_zero() {
                continue;
            }
            let start = paddr.get();
            cuts.push((start, start.saturating_add(len.get())));
        }
        if cuts.is_empty() {
            return ProducerDiscardOutcome::default();
        }
        merge_u64_intervals(&mut cuts);

        let Some(extents) = self.producer_extents.remove(&owner) else {
            return ProducerDiscardOutcome::default();
        };

        let (updated, mut removed_page_intervals, discarded_bytes) =
            trim_extents_by_cuts(&extents, &cuts);
        if discarded_bytes == 0 {
            if !updated.is_empty() {
                self.producer_extents.insert(owner, updated);
            }
            return ProducerDiscardOutcome::default();
        }
        if !updated.is_empty() {
            self.producer_extents.insert(owner, updated);
        }

        if removed_page_intervals.is_empty() {
            return ProducerDiscardOutcome {
                discarded_bytes: ByteLen::new(discarded_bytes),
                protection_batch: ProtectionBatch::default(),
            };
        }

        merge_u64_intervals(&mut removed_page_intervals);
        let protection_batch =
            self.remove_owner_page_intervals_chunked(owner, &removed_page_intervals);

        ProducerDiscardOutcome {
            discarded_bytes: ByteLen::new(discarded_bytes),
            protection_batch,
        }
    }

    /// Returns the number of tracked `landed_work_seq` intervals currently retained.
    #[must_use]
    pub fn landed_write_pos_entry_count(&self) -> usize {
        self.landed_work_seq.len()
    }

    /// Prunes settled `landed_work_seq` high-water marks whose [`WritePos`] is `<= settled_up_to`
    /// and whose covered guest pages have no active GPU producer (`docs/architecture.md` §7.2–§7.3).
    ///
    /// Returns the number of pruned interval entries. Entries covering any page that still holds
    /// an active GPU producer (or landing in flight) are retained so late readbacks remain guarded.
    pub fn prune_landed_write_pos_up_to(&mut self, settled_up_to: WritePos) -> usize {
        let before = self.landed_work_seq.len();
        self.landed_work_seq.retain(|&start, &mut (end, pos)| {
            if pos > settled_up_to {
                return true;
            }
            let start_page = PageIndex::from_paddr(GuestPAddr::new(start)).get();
            let end_page = end.div_ceil(GUEST_PAGE_SIZE);
            let pages = (PageIndex::new(start_page), PageIndex::new(end_page));
            self.page_producers
                .in_range(pages.0, pages.1)
                .next()
                .is_some()
        });
        before.saturating_sub(self.landed_work_seq.len())
    }

    /// Records a monotonic `landed_work_seq` high-water mark at `(WorkSeq, op_ordinal)` over
    /// `[paddr, paddr + len)` (`§7.2`–`§7.3`).
    pub fn record_landed_write_pos(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        write_pos: WritePos,
    ) -> Result<(), PageLedgerError> {
        let _ = self.validate_byte_range(paddr, len)?;
        if write_pos == WritePos::ZERO {
            return Ok(());
        }

        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        let overlapping_keys: Vec<u64> = self
            .landed_work_seq
            .range(..=range_end)
            .rev()
            .take_while(|&(_, &(end, _))| end >= range_start)
            .map(|(&start, _)| start)
            .collect();

        let mut removed = Vec::with_capacity(overlapping_keys.len());
        let mut points =
            Vec::with_capacity(overlapping_keys.len().saturating_mul(2).saturating_add(2));
        points.push(range_start);
        points.push(range_end);
        for start in overlapping_keys {
            if let Some((end, existing_pos)) = self.landed_work_seq.remove(&start) {
                removed.push((start, end, existing_pos));
                points.push(start);
                points.push(end);
            }
        }
        points.sort_unstable();
        points.dedup();

        let coalesced =
            build_coalesced_landed_pieces(&points, &removed, range_start, range_end, write_pos);
        for (start, end, pos) in coalesced {
            self.max_landed_write_pos = self.max_landed_write_pos.max(pos);
            let _ = self.landed_work_seq.insert(start, (end, pos));
        }
        Ok(())
    }

    /// Records a monotonic `landed_work_seq` high-water mark at `(work_seq, 0)` over
    /// `[paddr, paddr + len)` (`§7.2`).
    pub fn record_landed_work_seq(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        work_seq: WorkSeq,
    ) -> Result<(), PageLedgerError> {
        self.record_landed_write_pos(paddr, len, WritePos::new(work_seq, 0))
    }

    /// Returns merged `[start, end)` intervals inside `[paddr, paddr + len)` whose already-landed
    /// GPU [`WritePos`] strictly exceeds `min_write_pos` (`§7.3` Rule 1).
    pub fn landed_write_pos_intervals_above(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
        min_write_pos: WritePos,
    ) -> Result<Vec<(u64, u64)>, PageLedgerError> {
        let _ = self.validate_byte_range(paddr, len)?;
        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        let mut intervals = Vec::new();
        for (&start, &(end, pos)) in self.landed_work_seq.range(..range_end).rev() {
            if end <= range_start {
                break;
            }
            if pos > min_write_pos {
                intervals.push((start.max(range_start), end.min(range_end)));
            }
        }
        // `merge_u64_intervals` drops any clipped pair where `start >= end`.
        merge_u64_intervals(&mut intervals);
        Ok(intervals)
    }

    /// Returns merged `[start, end)` intervals inside `[paddr, paddr + len)` whose already-landed
    /// GPU [`WorkSeq`] strictly exceeds `min_work_seq` (`§7.3` Rule 1).
    ///
    /// Maps `min_work_seq` to [`WritePos::submit_end`] (`(min_work_seq, u32::MAX)`) to span the
    /// entire submit. Prefer [`Self::landed_write_pos_intervals_above`] for sub-submit cutoffs.
    pub fn landed_work_seq_intervals_above(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
        min_work_seq: WorkSeq,
    ) -> Result<Vec<(u64, u64)>, PageLedgerError> {
        self.landed_write_pos_intervals_above(paddr, len, WritePos::submit_end(min_work_seq))
    }

    /// Returns merged `[start, end)` intervals inside `[paddr, paddr + len)` covered by any live
    /// GPU producer extent whose [`WritePos`] strictly exceeds `min_write_pos` (`§7.3` Rule 1).
    pub fn live_producer_intervals_above_pos(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
        min_write_pos: WritePos,
    ) -> Result<Vec<(u64, u64)>, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        let owners = self.collect_owners_in_page_range(start_page, end_page);
        let mut intervals = Vec::new();
        for owner in owners {
            if let Some(extents) = self.producer_extents.get(&owner) {
                for ext in extents {
                    if ext.write_pos > min_write_pos {
                        intervals.push((
                            ext.paddr.get().max(range_start),
                            ext.end_paddr().min(range_end),
                        ));
                    }
                }
            }
        }
        // `merge_u64_intervals` drops any clipped pair where `start >= end`.
        merge_u64_intervals(&mut intervals);
        Ok(intervals)
    }

    /// Returns merged `[start, end)` intervals inside `[paddr, paddr + len)` covered by any live
    /// GPU producer extent whose [`WorkSeq`] strictly exceeds `min_work_seq` (`§7.3` Rule 1).
    ///
    /// Maps `min_work_seq` to [`WritePos::submit_end`] (`(min_work_seq, u32::MAX)`) to span the
    /// entire submit. Prefer [`Self::live_producer_intervals_above_pos`] for sub-submit cutoffs.
    pub fn live_producer_intervals_above(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
        min_work_seq: WorkSeq,
    ) -> Result<Vec<(u64, u64)>, PageLedgerError> {
        self.live_producer_intervals_above_pos(paddr, len, WritePos::submit_end(min_work_seq))
    }

    /// Returns live GPU producer extents of `owner` clipped to `[paddr, paddr + len)` whose
    /// [`WritePos`] does not exceed `max_write_pos`, sorted by ascending physical address (`§7.3`).
    pub fn owner_extents_in_range_at(
        &self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        max_write_pos: WritePos,
    ) -> Result<Vec<ProducerExtent>, PageLedgerError> {
        let _ = self.validate_byte_range(paddr, len)?;
        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        let Some(extents) = self.producer_extents.get(&owner) else {
            return Ok(Vec::new());
        };
        let mut out = Vec::new();
        for ext in extents_on(extents, range_start, range_end) {
            if ext.write_pos > max_write_pos {
                continue;
            }
            let s = ext.paddr.get().max(range_start);
            let e = ext.end_paddr().min(range_end);
            if s < e {
                out.push(ProducerExtent {
                    paddr: GuestPAddr::new(s),
                    len: ByteLen::new(e.saturating_sub(s)),
                    ..*ext
                });
            }
        }
        Ok(out)
    }

    /// Returns live GPU producer extents of `owner` clipped to `[paddr, paddr + len)` whose
    /// [`WorkSeq`] does not exceed `max_work_seq`, sorted by ascending physical address (`§7.3`).
    ///
    /// Maps `max_work_seq` to [`WritePos::submit_end`] (`(max_work_seq, u32::MAX)`) to include all
    /// sub-submit writes in `max_work_seq`. Prefer [`Self::owner_extents_in_range_at`] for exact
    /// sub-submit cutoffs.
    pub fn owner_extents_in_range(
        &self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        max_work_seq: WorkSeq,
    ) -> Result<Vec<ProducerExtent>, PageLedgerError> {
        self.owner_extents_in_range_at(owner, paddr, len, WritePos::submit_end(max_work_seq))
    }

    /// Returns merged `[start, end)` intervals inside `[paddr, paddr + len)` clipped to
    /// `token.page` where `owner` still holds a live GPU producer extent matching `token`'s exact
    /// `(owner, arm_gen, work_seq, fence_seq)`.
    pub fn owner_exact_extent_intervals(
        &self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
        token: ProducerArmToken,
    ) -> Result<Vec<(u64, u64)>, PageLedgerError> {
        let _ = self.validate_byte_range(paddr, len)?;
        self.validate_page(token.page)?;
        let (page_start, page_end) = page_byte_bounds(token.page);
        let clip_start = paddr.get().max(page_start);
        let clip_end = paddr.get().saturating_add(len.get()).min(page_end);
        let Some(extents) = self.producer_extents.get(&owner) else {
            return Ok(Vec::new());
        };
        let mut intervals = Vec::new();
        for ext in extents {
            if extent_matches_token(ext, token) {
                intervals.push((
                    ext.paddr.get().max(clip_start),
                    ext.end_paddr().min(clip_end),
                ));
            }
        }
        // `merge_u64_intervals` drops any clipped pair where `start >= end`.
        merge_u64_intervals(&mut intervals);
        Ok(intervals)
    }

    /// Evaluates `page` after landing all captured `(token, slices)` of `owner` together:
    /// returns `(has_disarmable_extent, page_keeps_producer_after)` (`§7.2`–`§7.3`).
    pub fn page_producer_disposition_after_tokens(
        &self,
        page: PageIndex,
        owner: ProducerOwner,
        token_slices: &[(ProducerArmToken, Vec<(u64, u64)>)],
    ) -> Result<(bool, bool), PageLedgerError> {
        self.validate_page(page)?;
        let owners = self.page_producers.of(page);
        if owners.is_empty() {
            return Ok((false, false));
        }
        let has_sibling = owners.iter().any(|&other| other != owner);
        let (page_start, page_end) = page_byte_bounds(page);

        let mut merged_by_token: Vec<(ProducerArmToken, Vec<(u64, u64)>)> =
            Vec::with_capacity(token_slices.len());
        for (token, slices) in token_slices {
            if token.page != page {
                continue;
            }
            let mut clipped = Vec::with_capacity(slices.len());
            for &(s, e) in slices {
                clipped.push((s.max(page_start), e.min(page_end)));
            }
            merge_u64_intervals(&mut clipped);
            merged_by_token.push((*token, clipped));
        }

        let mut has_disarmable = false;
        let mut owner_keeps = false;
        if let Some(extents) = self.producer_extents.get(&owner) {
            for ext in extents {
                let s = ext.paddr.get().max(page_start);
                let e = ext.end_paddr().min(page_end);
                if s >= e {
                    continue;
                }
                if let Some((_, clipped)) = merged_by_token
                    .iter()
                    .find(|(tok, _)| extent_matches_token(ext, *tok))
                    && intervals_intersect_range(clipped, s, e)
                {
                    has_disarmable = true;
                    if !intervals_cover_range(clipped, s, e) {
                        owner_keeps = true;
                    }
                } else {
                    owner_keeps = true;
                }
            }
        }
        Ok((has_disarmable, has_sibling || owner_keeps))
    }

    /// Disarms every captured `(token, slices)` of `owner` atomically and recomputes host page
    /// protection once across all pages whose producer/landing state actually changed (`§7.2`–`§7.3`).
    pub(crate) fn disarm_ticket_tokens_batch(
        &mut self,
        owner: ProducerOwner,
        token_slices: &[(ProducerArmToken, Vec<(u64, u64)>)],
        ticket_fence_seq: GpuFenceSeq,
    ) -> Result<(usize, usize, ProtectionBatch), PageLedgerError> {
        for (token, _) in token_slices {
            self.validate_page(token.page)?;
        }

        let mut candidate_pages = BTreeSet::new();
        let mut disarmed_pages = BTreeSet::new();
        let mut disarmed_tokens = 0usize;
        let mut superseded_tokens = 0usize;

        for (token, slices) in token_slices {
            let _ = candidate_pages.insert(token.page);
            let mut has_intersecting = false;
            let mut has_matching = false;
            if let Some(extents) = self.producer_extents.get(&owner) {
                for ext in extents {
                    let ext_start = ext.paddr.get();
                    let ext_end = ext.end_paddr();
                    if intervals_intersect_range(slices, ext_start, ext_end) {
                        has_intersecting = true;
                        if extent_matches_token(ext, *token) {
                            has_matching = true;
                        }
                    }
                }
            }
            if !has_intersecting {
                continue;
            }
            if !has_matching {
                self.counters.stale_disarm_rejections =
                    self.counters.stale_disarm_rejections.saturating_add(1);
                superseded_tokens = superseded_tokens.saturating_add(1);
                continue;
            }
            if let Some(extents) = self.producer_extents.get_mut(&owner) {
                for &(cut_start, cut_end) in slices {
                    subtract_extent_range(extents, cut_start, cut_end, |ext| {
                        extent_matches_token(ext, *token)
                    });
                }
            }
            let _ = disarmed_pages.insert(token.page);
            disarmed_tokens = disarmed_tokens.saturating_add(1);
        }

        if self.producer_extents.get(&owner).is_some_and(Vec::is_empty) {
            let _ = self.producer_extents.remove(&owner);
        }

        let mut synced_pages = Vec::new();
        for page in candidate_pages {
            let page_disarmed = disarmed_pages.contains(&page);
            let (page_start, page_end) = page_byte_bounds(page);
            let owner_still_on_page = self
                .producer_extents
                .get(&owner)
                .is_some_and(|exts| extent_slice_intersects_range(exts, page_start, page_end));
            let landing_cleared = if owner_still_on_page {
                self.clear_page_landing_for_owner(page, owner, Some(ticket_fence_seq))
            } else {
                self.page_producers.remove(page, owner);
                self.clear_page_landing_for_owner(page, owner, None)
            };
            if page_disarmed || landing_cleared {
                self.sync_page_producer_state(page);
                synced_pages.push(page);
            }
        }

        let protection_batch = self.recompute_host_pages_slice(&synced_pages);
        Ok((disarmed_tokens, superseded_tokens, protection_batch))
    }

    /// Returns live GPU producer extents of `owner` intersecting `page`.
    pub fn owner_extents_on_page(
        &self,
        page: PageIndex,
        owner: ProducerOwner,
    ) -> Result<Vec<ProducerExtent>, PageLedgerError> {
        self.validate_page(page)?;
        let (page_start, page_end) = page_byte_bounds(page);
        let Some(extents) = self.producer_extents.get(&owner) else {
            return Ok(Vec::new());
        };
        Ok(extents
            .iter()
            .copied()
            .filter(|ext| ext.paddr.get() < page_end && ext.end_paddr() > page_start)
            .collect())
    }

    /// What the producers of `page` wrote on it, the oldest write first, each cut to the page.
    pub fn writes_on_page(&self, page: PageIndex) -> Result<Vec<ProducerExtent>, PageLedgerError> {
        let (page_start, page_end) = page_byte_bounds(page);
        let mut writes = Vec::new();
        for &owner in self.page_producers.of(page) {
            for ext in self.owner_extents_on_page(page, owner)? {
                let start = ext.paddr.get().max(page_start);
                writes.push(ProducerExtent {
                    paddr: GuestPAddr::new(start),
                    len: ByteLen::new(ext.end_paddr().min(page_end).saturating_sub(start)),
                    ..ext
                });
            }
        }
        writes.sort_by_key(|ext| ext.write_pos);
        Ok(writes)
    }

    /// Guest RAM now has what [`Self::writes_on_page`] tells, so the CPU may read `page` until the
    /// next GPU write. Its writes still have to wait for the producers.
    pub fn note_producers_in_ram(
        &mut self,
        page: PageIndex,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        self.validate_page(page)?;
        if let Some(rec) = self.ensure_record_mut(page) {
            rec.producers_in_ram = rec.protection_state == PageProtectionState::Producer;
        }
        Ok(self.recompute_host_pages_slice(&[page]))
    }

    /// The CPU wants the pages of `[start_page, end_page)`: opens those that a producer left closed,
    /// with their neighbours in the same host page, and tells which those are. Whoever asks gives
    /// them their new protection, all of them: nobody hears of them again.
    pub fn open_left_closed(
        &mut self,
        start_page: PageIndex,
        end_page: PageIndex,
    ) -> Vec<PageIndex> {
        self.open_left_closed_run(start_page, end_page, 0, false)
    }

    /// Like [`Self::open_left_closed`], also coalescing up to `max_extra_guest_pages` contiguous
    /// `left_closed` host-page neighbors matching the target protection state into one batch so
    /// streaming CPU accesses over a landed buffer take 1 fastmem fault + `VirtualProtect` syscall
    /// instead of one per host page.
    pub fn open_left_closed_run(
        &mut self,
        start_page: PageIndex,
        end_page: PageIndex,
        max_extra_guest_pages: u64,
        require_quiet_neighbors: bool,
    ) -> Vec<PageIndex> {
        let per_host_page = self.host_page_size.guest_pages_per_host_page().max(1);
        let start =
            (self.host_page_size.host_page_of(start_page).get()).saturating_mul(per_host_page);
        let end = end_page
            .get()
            .next_multiple_of(per_host_page)
            .min(self.total_guest_pages);
        let mut first_closed_state: Option<PageProtectionState> = None;
        for page in (start..end).map(PageIndex::new) {
            if let Some(rec) = self.read_record_ref(page)
                && rec.left_closed
            {
                first_closed_state = Some(rec.protection_state);
                break;
            }
        }
        let Some(first_state) = first_closed_state else {
            return Vec::new();
        };
        let mut run_start = start;
        let mut run_end = end;
        if max_extra_guest_pages > 0 {
            let neighbor_state = if require_quiet_neighbors {
                PageProtectionState::Quiet
            } else {
                first_state
            };
            let host_page_matches = |ledger: &Self, hp_start: u64| -> bool {
                let hp_end = hp_start
                    .saturating_add(per_host_page)
                    .min(ledger.total_guest_pages);
                if hp_start >= hp_end {
                    return false;
                }
                (hp_start..hp_end).all(|p| {
                    ledger
                        .read_record_ref(PageIndex::new(p))
                        .is_some_and(|rec| rec.left_closed && rec.protection_state == neighbor_state)
                })
            };
            let back_budget = 8_u64.max(per_host_page).min(max_extra_guest_pages);
            let min_start = start.saturating_sub(back_budget);
            while run_start >= per_host_page {
                let prev = run_start.saturating_sub(per_host_page);
                if prev < min_start || !host_page_matches(self, prev) {
                    break;
                }
                run_start = prev;
            }
            let fwd_limit = end
                .saturating_add(max_extra_guest_pages)
                .min(self.total_guest_pages);
            while run_end < fwd_limit {
                if !host_page_matches(self, run_end) {
                    break;
                }
                run_end = run_end
                    .saturating_add(per_host_page)
                    .min(self.total_guest_pages);
            }
        }
        let mut opened = Vec::with_capacity(
            usize::try_from(run_end.saturating_sub(run_start)).unwrap_or(0),
        );
        for page in (run_start..run_end).map(PageIndex::new) {
            if self
                .read_record_ref(page)
                .is_some_and(|rec| rec.left_closed)
                && let Some(rec) = self.ensure_record_mut(page)
            {
                rec.left_closed = false;
                opened.push(page);
            }
        }
        if !opened.is_empty() {
            self.mark_stamp_mirror_dirty_range(run_start, run_end);
            let _ = self.recompute_host_page_range(
                PageIndex::new(run_start),
                PageIndex::new(run_end),
            );
        }
        opened
    }

    /// Returns `true` if any GPU producer owner other than `owner` holds an active extent
    /// intersecting `[paddr, paddr + len)` (`§7.3` Rule 4).
    pub fn has_foreign_producer_in_range(
        &self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<bool, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        let owners = self.collect_owners_in_page_range(start_page, end_page);
        for other in owners {
            if other == owner {
                continue;
            }
            if self.producer_extents.get(&other).is_some_and(|exts| {
                exts.iter()
                    .any(|ext| ext.paddr.get() < range_end && ext.end_paddr() > range_start)
            }) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Subtracts live GPU producer extents belonging to `owner` from `[paddr, paddr + len)` so
    /// callers re-upload only guest-owned byte sub-ranges instead of overwriting `owner`'s own
    /// unlanded GPU output (`§7.3` Rule 4).
    pub fn plan_unproduced_upload_ranges(
        &self,
        owner: ProducerOwner,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<Vec<(GuestPAddr, ByteLen)>, PageLedgerError> {
        let _ = self.validate_byte_range(paddr, len)?;
        let range_start = paddr.get();
        let range_end = range_start.saturating_add(len.get());
        let mut covered = Vec::new();
        if let Some(extents) = self.producer_extents.get(&owner) {
            for ext in extents {
                covered.push((
                    ext.paddr.get().max(range_start),
                    ext.end_paddr().min(range_end),
                ));
            }
        }
        // `merge_u64_intervals` drops any clipped pair where `start >= end`.
        merge_u64_intervals(&mut covered);

        let mut surviving = Vec::new();
        let mut cursor = range_start;
        for (ex_start, ex_end) in covered {
            if ex_start > cursor {
                surviving.push((
                    GuestPAddr::new(cursor),
                    ByteLen::new(ex_start.saturating_sub(cursor)),
                ));
            }
            cursor = cursor.max(ex_end);
        }
        if cursor < range_end {
            surviving.push((
                GuestPAddr::new(cursor),
                ByteLen::new(range_end.saturating_sub(cursor)),
            ));
        }
        Ok(surviving)
    }

    /// Single write path for all CPU/HLE/kernel/emulator writes into guest RAM (`§7.2`).
    ///
    /// Refuses non-landing writes onto `Producer`/`Landing` pages (`BlockedByProducer`) without
    /// modifying any page, bumps `ContentEpoch`, reports per-domain watch hits, and updates
    /// `Armed -> Quiet` (or `Volatile` in [`PageRewatchConfig::Learned`] mode).
    /// Records a guest RAM write on `[start_page, end_page)` after the caller has already verified
    /// under the same coherence gate that the range is in-bounds and contains no `Producer` or
    /// `Landing` pages (e.g. via [`Self::first_producer_or_landing_in_range`]).
    ///
    /// Avoids repeating range validation and producer scanning on hot GPU inline write batches.
    pub fn record_guest_ram_write_verified_non_producer(
        &mut self,
        start_page: PageIndex,
        end_page: PageIndex,
        kind: EmulatorWriteKind,
        frame_id: Option<FrameId>,
    ) -> Result<CpuWriteOutcome, PageLedgerError> {
        let next_epoch = self.content_epoch_clock.advance()?;
        Ok(self.apply_guest_ram_write_pages(start_page, end_page, kind, frame_id, next_epoch))
    }

    pub fn record_guest_ram_write(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: EmulatorWriteKind,
        frame_id: Option<FrameId>,
    ) -> Result<CpuWriteOutcome, PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;

        if kind != EmulatorWriteKind::ReadbackLanding
            && (!self.page_producers.is_empty() || !self.page_landings.is_empty())
            && let Some((page, snap)) =
                self.first_producer_or_landing_in_range(start_page, end_page)?
        {
            self.counters.producer_quiet_rejections =
                self.counters.producer_quiet_rejections.saturating_add(1);
            return Ok(CpuWriteOutcome::BlockedByProducer {
                page,
                fence_seq: snap.effective_wait_fence_seq().unwrap_or(GpuFenceSeq::ZERO),
                work_seq: snap.max_producer_work_seq().unwrap_or(WorkSeq::ZERO),
            });
        }
        let next_epoch = self.content_epoch_clock.advance()?;
        Ok(self.apply_guest_ram_write_pages(start_page, end_page, kind, frame_id, next_epoch))
    }

    /// Like [`Self::record_guest_ram_write`], but detects sequential streaming CPU writes across
    /// contiguous `Armed` (`ReadOnly`) host pages and adaptively disarms an exponentially growing
    /// run (1 -> 4 -> 8 -> 16 -> 32 -> 64 guest pages, stopping at any non-`Armed`, `left_closed`,
    /// producer-beside, or exclusively-reserved page) so large guest `memcpy`/`memset` uploads take
    /// O(log N + N/64) fastmem write faults and `VirtualProtect` syscalls instead of one per page.
    ///
    /// Random single-page writes disarm strictly `[start_page, end_page)` with zero neighbor
    /// overshoot. Returns `(outcome, disarmed_paddr, disarmed_len)`.
    pub fn record_guest_ram_write_coalesced(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        kind: EmulatorWriteKind,
        frame_id: Option<FrameId>,
        reserved_pages: &[PageIndex],
    ) -> Result<(CpuWriteOutcome, GuestPAddr, ByteLen), PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;

        if kind != EmulatorWriteKind::ReadbackLanding
            && (!self.page_producers.is_empty() || !self.page_landings.is_empty())
            && let Some((page, snap)) =
                self.first_producer_or_landing_in_range(start_page, end_page)?
        {
            self.counters.producer_quiet_rejections =
                self.counters.producer_quiet_rejections.saturating_add(1);
            return Ok((
                CpuWriteOutcome::BlockedByProducer {
                    page,
                    fence_seq: snap.effective_wait_fence_seq().unwrap_or(GpuFenceSeq::ZERO),
                    work_seq: snap.max_producer_work_seq().unwrap_or(WorkSeq::ZERO),
                },
                paddr,
                len,
            ));
        }

        let mut disarm_start = start_page.get();
        let mut disarm_end = end_page.get();
        let cur_epoch = self.content_epoch_clock.current().get();
        let cur_arm_seq = self.ro_arm_seq;
        let any_armed = (start_page.get()..end_page.get()).any(|idx| {
            self.read_record_ref(PageIndex::new(idx))
                .is_some_and(|rec| rec.protection_state == PageProtectionState::Armed)
        });
        if any_armed {
            let per_host_page = self.host_page_size.guest_pages_per_host_page().max(1);
            let h_start = self
                .host_page_size
                .host_page_of(start_page)
                .get()
                .saturating_mul(per_host_page);
            let h_end = end_page
                .get()
                .next_multiple_of(per_host_page)
                .min(self.total_guest_pages);
            let mut matched_fwd: Option<usize> = None;
            let mut matched_bwd: Option<usize> = None;
            for (idx, slot) in self.armed_write_streaks.iter().enumerate() {
                if slot.streak == 0
                    || slot.last_arm_seq != cur_arm_seq
                    || cur_epoch.saturating_sub(slot.last_epoch) > 8
                {
                    continue;
                }
                if slot.next_page == h_start {
                    matched_fwd = Some(idx);
                    break;
                }
                if matched_bwd.is_none() && slot.prev_start_page == h_end {
                    matched_bwd = Some(idx);
                }
            }
            let host_page_is_pure_armed = |ledger: &Self, hp_start: u64| -> bool {
                let hp_end = hp_start
                    .saturating_add(per_host_page)
                    .min(ledger.total_guest_pages);
                if hp_start >= hp_end {
                    return false;
                }
                (hp_start..hp_end).all(|p| {
                    let pg = PageIndex::new(p);
                    ledger.read_record_ref(pg).is_some_and(|rec| {
                        rec.protection_state == PageProtectionState::Armed && !rec.left_closed
                    }) && !reserved_pages.contains(&pg)
                        && !ledger.is_stamped_beside(pg)
                })
            };
            // Ramp: fault 1 -> 1 pg, fault 2 -> 1 pg (zero overshoot on 1-2 page writes),
            // fault 3 -> 2 pgs, fault 4 -> 4, fault 5 -> 8, fault 6 -> 16, fault 7 -> 32, fault 8+ -> 64.
            let extra_budget_for_streak = |next_streak: u8| -> u64 {
                if next_streak <= 2 {
                    0
                } else {
                    let shift = u32::from(next_streak.saturating_sub(2)).min(6);
                    ((1_u64 << shift).saturating_sub(1))
                        .saturating_mul(per_host_page)
                        .min(64)
                }
            };
            let next_epoch_est = cur_epoch.saturating_add(1);
            if let Some(slot_idx) = matched_fwd {
                let prev_streak = self
                    .armed_write_streaks
                    .get(slot_idx)
                    .map_or(1, |s| s.streak);
                let next_streak = prev_streak.saturating_add(1).min(8);
                let budget_guest_pages = extra_budget_for_streak(next_streak);
                let mut cur = h_end;
                while cur.saturating_sub(h_end) < budget_guest_pages && cur < self.total_guest_pages
                {
                    if !host_page_is_pure_armed(self, cur) {
                        break;
                    }
                    cur = cur.saturating_add(per_host_page).min(self.total_guest_pages);
                }
                disarm_end = cur.max(end_page.get());
                if let Some(slot) = self.armed_write_streaks.get_mut(slot_idx) {
                    slot.next_page = cur;
                    slot.prev_start_page = h_start;
                    slot.last_epoch = next_epoch_est;
                    slot.last_arm_seq = cur_arm_seq;
                    slot.streak = next_streak;
                }
            } else if let Some(slot_idx) = matched_bwd {
                let prev_streak = self
                    .armed_write_streaks
                    .get(slot_idx)
                    .map_or(1, |s| s.streak);
                let next_streak = prev_streak.saturating_add(1).min(8);
                let budget_guest_pages = extra_budget_for_streak(next_streak);
                let mut cur = h_start;
                while h_start.saturating_sub(cur) < budget_guest_pages && cur >= per_host_page {
                    let prev = cur.saturating_sub(per_host_page);
                    if !host_page_is_pure_armed(self, prev) {
                        break;
                    }
                    cur = prev;
                }
                disarm_start = cur.min(start_page.get());
                if let Some(slot) = self.armed_write_streaks.get_mut(slot_idx) {
                    slot.next_page = h_end;
                    slot.prev_start_page = cur;
                    slot.last_epoch = next_epoch_est;
                    slot.last_arm_seq = cur_arm_seq;
                    slot.streak = next_streak;
                }
            } else {
                let cur_idx = self.armed_write_streak_cursor & 3;
                if let Some(slot) = self.armed_write_streaks.get_mut(cur_idx) {
                    *slot = ArmedWriteStreak {
                        next_page: h_end,
                        prev_start_page: h_start,
                        last_epoch: next_epoch_est,
                        last_arm_seq: cur_arm_seq,
                        streak: 1,
                    };
                }
                self.armed_write_streak_cursor = cur_idx.wrapping_add(1) & 3;
            }
        }

        let next_epoch = self.content_epoch_clock.advance()?;
        let outcome = self.apply_guest_ram_write_pages_with_actual(
            PageIndex::new(disarm_start),
            PageIndex::new(disarm_end),
            start_page,
            end_page,
            kind,
            frame_id,
            next_epoch,
        );
        let (out_paddr, out_len) =
            if disarm_start == start_page.get() && disarm_end == end_page.get() {
                (paddr, len)
            } else {
                (
                    GuestPAddr::new(disarm_start.saturating_mul(GUEST_PAGE_SIZE)),
                    ByteLen::new(
                        disarm_end
                            .saturating_sub(disarm_start)
                            .saturating_mul(GUEST_PAGE_SIZE),
                    ),
                )
            };
        Ok((outcome, out_paddr, out_len))
    }

    fn apply_guest_ram_write_pages(
        &mut self,
        start_page: PageIndex,
        end_page: PageIndex,
        kind: EmulatorWriteKind,
        frame_id: Option<FrameId>,
        next_epoch: ContentEpoch,
    ) -> CpuWriteOutcome {
        self.apply_guest_ram_write_pages_with_actual(
            start_page,
            end_page,
            start_page,
            end_page,
            kind,
            frame_id,
            next_epoch,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal helper distinguishes actually written span from speculatively disarmed Armed neighbors"
    )]
    fn apply_guest_ram_write_pages_with_actual(
        &mut self,
        start_page: PageIndex,
        end_page: PageIndex,
        actual_start: PageIndex,
        actual_end: PageIndex,
        kind: EmulatorWriteKind,
        frame_id: Option<FrameId>,
        next_epoch: ContentEpoch,
    ) -> CpuWriteOutcome {
        let mut affected_buffers = false;
        let mut affected_images = false;
        let rewatch = self.rewatch;

        self.end_stamps_beside_producer(start_page, end_page);
        let mut invalidated_armed = false;
        let mut any_prot_changed = false;
        let mut last_armed_reg = usize::MAX;
        for idx in start_page.get()..end_page.get() {
            let page = PageIndex::new(idx);
            let mut promoted = false;
            let mut hit_armed = false;
            if let Some(rec) = self.ensure_record_mut(page) {
                let prev_state = rec.protection_state;
                if prev_state == PageProtectionState::Armed {
                    invalidated_armed = true;
                    hit_armed = true;
                }
                rec.content_epoch = next_epoch;
                affected_buffers |= rec.watch_buffers > 0;
                affected_images |= rec.watch_images > 0;

                if kind != EmulatorWriteKind::ReadbackLanding {
                    if idx >= actual_start.get() && idx < actual_end.get() {
                        promoted = rec.record_cpu_write(rewatch, frame_id);
                    } else if rec.protection_state == PageProtectionState::Armed {
                        rec.protection_state = PageProtectionState::Quiet;
                    }
                }
                if rec.protection_state != prev_state {
                    any_prot_changed = true;
                }
            }
            if hit_armed {
                if let Ok(sub) = usize::try_from(idx >> 4) {
                    self.bump_armed_subregion_only(sub);
                }
                if let Ok(reg) = usize::try_from(idx >> 9)
                    && reg != last_armed_reg
                {
                    last_armed_reg = reg;
                    self.bump_armed_region_only(reg);
                }
            }
            if promoted {
                let _ = self.volatile_pages.insert(page);
                self.counters.volatile_promotions =
                    self.counters.volatile_promotions.saturating_add(1);
            }
        }
        if invalidated_armed {
            self.armed_invalidation_epoch = self.armed_invalidation_epoch.wrapping_add(1);
        }
        self.mark_stamp_mirror_dirty_range(start_page.get(), end_page.get());

        let protection_batch = if any_prot_changed {
            self.recompute_host_page_range(start_page, end_page)
        } else {
            self.noop_protection_batch_for_range(start_page, end_page)
        };
        CpuWriteOutcome::Applied {
            affected_buffers,
            affected_images,
            latest_content_epoch: next_epoch,
            protection_batch,
        }
    }

    /// Records a CPU write overlay on a range that may contain active `Producer` pages
    /// (`producer_cpu_write=overlay`, `docs/architecture.md` §7.2 rule 2).
    ///
    /// Advances `ContentEpoch` and leaves `Producer`/`Landing` pages armed as `NoAccess`; any
    /// co-located non-producer `Armed` pages transition normally to `Quiet`.
    pub fn record_producer_overlay_write(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        frame_id: Option<FrameId>,
    ) -> Result<(ContentEpoch, ProtectionBatch), PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        let next_epoch = self.content_epoch_clock.advance()?;
        let rewatch = self.rewatch;
        self.end_stamps_beside_producer(start_page, end_page);
        let mut invalidated_armed = false;
        let mut any_prot_changed = false;
        let mut last_armed_reg = usize::MAX;
        for idx in start_page.get()..end_page.get() {
            let page = PageIndex::new(idx);
            let mut promoted = false;
            let mut hit_armed = false;
            if let Some(rec) = self.ensure_record_mut(page) {
                let prev_state = rec.protection_state;
                if prev_state == PageProtectionState::Armed {
                    invalidated_armed = true;
                    hit_armed = true;
                }
                rec.content_epoch = next_epoch;
                if !rec.protection_state.is_producer_or_landing() {
                    promoted = rec.record_cpu_write(rewatch, frame_id);
                }
                if rec.protection_state != prev_state {
                    any_prot_changed = true;
                }
            }
            if hit_armed {
                if let Ok(sub) = usize::try_from(idx >> 4) {
                    self.bump_armed_subregion_only(sub);
                }
                if let Ok(reg) = usize::try_from(idx >> 9)
                    && reg != last_armed_reg
                {
                    last_armed_reg = reg;
                    self.bump_armed_region_only(reg);
                }
            }
            if promoted {
                let _ = self.volatile_pages.insert(page);
                self.counters.volatile_promotions =
                    self.counters.volatile_promotions.saturating_add(1);
            }
        }
        if invalidated_armed {
            self.armed_invalidation_epoch = self.armed_invalidation_epoch.wrapping_add(1);
        }
        self.mark_stamp_mirror_dirty_range(start_page.get(), end_page.get());
        let protection_batch = if any_prot_changed {
            self.recompute_host_page_range(start_page, end_page)
        } else {
            self.noop_protection_batch_for_range(start_page, end_page)
        };
        Ok((next_epoch, protection_batch))
    }

    /// Stamps `new_epoch` across `[paddr, paddr + len)` monotonically when GMMU/SMMU mappings change.
    pub fn record_mapping_change(
        &mut self,
        paddr: GuestPAddr,
        len: ByteLen,
        new_epoch: MappingEpoch,
    ) -> Result<(), PageLedgerError> {
        let (start_page, end_page) = self.validate_byte_range(paddr, len)?;
        for idx in start_page.get()..end_page.get() {
            if let Some(rec) = self.ensure_record_mut(PageIndex::new(idx)) {
                rec.mapping_epoch = MappingEpoch::new(rec.mapping_epoch.get().max(new_epoch.get()));
            }
        }
        Ok(())
    }

    /// Syncs `Volatile` pages that received ungated GPU inline writes in `mirror` so frame aging
    /// sees their latest epoch and resets `volatile_clean_streak` before [`Self::advance_frame`].
    pub fn sync_volatile_pages_from_mirror(
        &mut self,
        mirror: &PageStampMirror,
        frame_id: FrameId,
    ) {
        if self.volatile_pages.is_empty()
            || !matches!(self.rewatch, PageRewatchConfig::Learned { .. })
        {
            return;
        }
        let tracked: Vec<PageIndex> = self.volatile_pages.iter().copied().collect();
        for page in tracked {
            let Some(stamp) = mirror.stamp(page.get()) else {
                continue;
            };
            let mirror_ep = stamp & PAGE_STAMP_EPOCH_MASK;
            if let Some(rec) = self.ensure_record_mut(page)
                && rec.protection_state == PageProtectionState::Volatile
                && mirror_ep > rec.content_epoch.get()
            {
                rec.content_epoch = ContentEpoch::new(mirror_ep);
                rec.last_written_frame = Some(frame_id);
                rec.volatile_clean_streak = 0;
            }
        }
    }

    /// Ages all tracked `Volatile` pages at the end of `frame_id`, demoting pages untouched for
    /// `demote_after_quiet_frames` frames and returning the demoted guest pages plus coalesced
    /// host protection transitions.
    pub fn advance_frame(&mut self, frame_id: FrameId) -> (Vec<PageIndex>, ProtectionBatch) {
        if self.volatile_pages.is_empty()
            || !matches!(self.rewatch, PageRewatchConfig::Learned { .. })
        {
            return (Vec::new(), ProtectionBatch::default());
        }
        let tracked: Vec<PageIndex> = self.volatile_pages.iter().copied().collect();
        let Ok(batch) = self.advance_volatile_frame(&tracked, frame_id) else {
            return (Vec::new(), ProtectionBatch::default());
        };
        let demoted = tracked
            .into_iter()
            .filter(|page| !self.volatile_pages.contains(page))
            .collect();
        (demoted, batch)
    }

    /// Ages `Volatile` pages at the end of `frame_id`, demoting pages untouched for `M` frames.
    /// The stamp of a page stays what it was: it is watched, and so as closed as before.
    pub fn advance_volatile_frame(
        &mut self,
        pages: &[PageIndex],
        frame_id: FrameId,
    ) -> Result<ProtectionBatch, PageLedgerError> {
        for &page in pages {
            self.validate_page(page)?;
        }

        let PageRewatchConfig::Learned {
            demote_after_quiet_frames,
            ..
        } = self.rewatch
        else {
            return Ok(ProtectionBatch::default());
        };

        let mut seen = BTreeSet::new();
        let mut demoted_pages = Vec::new();
        for &page in pages {
            if !seen.insert(page) {
                continue;
            }
            if self.read_record_or_default(page).protection_state != PageProtectionState::Volatile {
                continue;
            }
            let mut demoted = false;
            if let Some(rec) = self.ensure_record_mut(page) {
                if rec.last_written_frame == Some(frame_id) {
                    rec.volatile_clean_streak = 0;
                    continue;
                }
                rec.volatile_clean_streak = rec.volatile_clean_streak.saturating_add(1);
                if rec.volatile_clean_streak >= demote_after_quiet_frames {
                    rec.protection_state = rec.settled_non_producer_state();
                    rec.reset_volatile_streaks();
                    demoted = true;
                }
            }
            if demoted {
                let _ = self.volatile_pages.remove(&page);
                self.counters.volatile_demotions =
                    self.counters.volatile_demotions.saturating_add(1);
                self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
                demoted_pages.push(page);
            }
        }

        Ok(self.recompute_host_pages_slice(&demoted_pages))
    }

    fn validate_page(&self, page: PageIndex) -> Result<(), PageLedgerError> {
        if page.get() >= self.total_guest_pages {
            return Err(PageLedgerError::PageOutOfBounds {
                page,
                total_pages: self.total_guest_pages,
            });
        }
        Ok(())
    }

    fn validate_byte_range(
        &self,
        paddr: GuestPAddr,
        len: ByteLen,
    ) -> Result<(PageIndex, PageIndex), PageLedgerError> {
        if len.is_zero() {
            return Err(PageLedgerError::EmptyRange);
        }
        let Some(end_addr) = paddr.get().checked_add(len.get()) else {
            return Err(PageLedgerError::RangeOverflow { paddr, len });
        };
        let start_page = paddr.page_index();
        let end_page = PageIndex::new(end_addr.div_ceil(GUEST_PAGE_SIZE));
        let last_page = PageIndex::new(end_page.get().saturating_sub(1));
        self.validate_page(last_page)?;
        Ok((start_page, end_page))
    }

    fn chunk_coords(page: PageIndex) -> Option<(u64, usize, usize)> {
        let raw_chunk_idx = page.get() / CHUNK_PAGES_U64;
        let chunk_idx = usize::try_from(raw_chunk_idx).ok()?;
        let in_chunk = usize::try_from(page.get() % CHUNK_PAGES_U64).ok()?;
        Some((raw_chunk_idx, chunk_idx, in_chunk))
    }

    #[inline]
    fn read_record_ref(&self, page: PageIndex) -> Option<&PageRecord> {
        let (_, chunk_idx, in_chunk) = Self::chunk_coords(page)?;
        self.chunks
            .get(chunk_idx)
            .and_then(Option::as_deref)
            .and_then(|chunk| chunk.get(in_chunk))
    }

    fn read_record_or_default(&self, page: PageIndex) -> PageRecord {
        self.read_record_ref(page).copied().unwrap_or_default()
    }

    fn ensure_chunk_slice_mut(
        &mut self,
        start_page: u64,
        count: usize,
    ) -> Option<&mut [PageRecord]> {
        let (raw_chunk_idx, chunk_idx, in_chunk) = Self::chunk_coords(PageIndex::new(start_page))?;
        let chunk_len = self.chunk_len_for(raw_chunk_idx);
        let slot = self.chunks.get_mut(chunk_idx)?;
        let chunk = slot.get_or_insert_with(|| {
            self.allocated_chunks = self.allocated_chunks.saturating_add(1);
            self.high_water_allocated_chunks =
                self.high_water_allocated_chunks.max(self.allocated_chunks);
            (0..chunk_len)
                .map(|_| PageRecord::default())
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        chunk.get_mut(in_chunk..in_chunk.saturating_add(count))
    }

    fn ensure_record_mut(&mut self, page: PageIndex) -> Option<&mut PageRecord> {
        let (raw_chunk_idx, chunk_idx, in_chunk) = Self::chunk_coords(page)?;
        let chunk_len = self.chunk_len_for(raw_chunk_idx);
        let slot = self.chunks.get_mut(chunk_idx)?;
        let chunk = slot.get_or_insert_with(|| {
            self.allocated_chunks = self.allocated_chunks.saturating_add(1);
            self.high_water_allocated_chunks =
                self.high_water_allocated_chunks.max(self.allocated_chunks);
            (0..chunk_len)
                .map(|_| PageRecord::default())
                .collect::<Vec<_>>()
                .into_boxed_slice()
        });
        chunk.get_mut(in_chunk)
    }

    fn chunk_len_for(&self, chunk_idx: u64) -> usize {
        let start_page = chunk_idx.saturating_mul(CHUNK_PAGES_U64);
        let remaining = self.total_guest_pages.saturating_sub(start_page);
        usize::try_from(remaining.min(CHUNK_PAGES_U64)).unwrap_or(PAGE_LEDGER_CHUNK_PAGES)
    }

    fn noop_protection_batch_for_range(
        &mut self,
        start_page: PageIndex,
        end_page: PageIndex,
    ) -> ProtectionBatch {
        let first_hp = self.host_page_size.host_page_of(start_page).get();
        let last_hp = self
            .host_page_size
            .host_page_of(PageIndex::new(end_page.get().saturating_sub(1)))
            .get();
        let skipped = last_hp.saturating_sub(first_hp).saturating_add(1);
        self.counters.noop_protection_skips =
            self.counters.noop_protection_skips.saturating_add(skipped);
        ProtectionBatch {
            transitions: Vec::new(),
            skipped_noop_host_pages: skipped,
        }
    }

    /// For the pages `[start, end)` of a host whose pages are as large as those of the guest.
    fn recompute_guest_sized_pages(&mut self, start: u64, end: u64, batch: &mut ProtectionBatch) {
        let mut page = start;
        let end = end.min(self.total_guest_pages);
        let read_trap_mode = self.read_trap_mode;
        while page < end {
            let raw_chunk_idx = page / CHUNK_PAGES_U64;
            let chunk_base = raw_chunk_idx.saturating_mul(CHUNK_PAGES_U64);
            let chunk_end = chunk_base.saturating_add(CHUNK_PAGES_U64).min(end);
            let span_pages = chunk_end.saturating_sub(page);
            let chunk_opt = usize::try_from(raw_chunk_idx)
                .ok()
                .and_then(|idx| self.chunks.get_mut(idx))
                .and_then(Option::as_deref_mut);
            if let Some(chunk) = chunk_opt {
                let start_in = usize::try_from(page.saturating_sub(chunk_base)).unwrap_or(0);
                let end_in = usize::try_from(chunk_end.saturating_sub(chunk_base))
                    .unwrap_or(chunk.len())
                    .min(chunk.len());
                if let Some(slice) = chunk.get_mut(start_in..end_in) {
                    for (off, rec) in slice.iter_mut().enumerate() {
                        let required = rec.required_host_access_4k(read_trap_mode);
                        if required == rec.host_access {
                            batch.skipped_noop_host_pages =
                                batch.skipped_noop_host_pages.saturating_add(1);
                            self.counters.noop_protection_skips =
                                self.counters.noop_protection_skips.saturating_add(1);
                        } else {
                            rec.host_access = required;
                            let hp = HostPageIndex::new(
                                page.saturating_add(u64::try_from(off).unwrap_or(0)),
                            );
                            batch.push_host_page(hp, required);
                        }
                    }
                }
            } else {
                batch.skipped_noop_host_pages =
                    batch.skipped_noop_host_pages.saturating_add(span_pages);
                self.counters.noop_protection_skips = self
                    .counters
                    .noop_protection_skips
                    .saturating_add(span_pages);
            }
            page = chunk_end;
        }
    }

    fn recompute_host_page_range(
        &mut self,
        start_page: PageIndex,
        end_page: PageIndex,
    ) -> ProtectionBatch {
        if self.host_page_size.get() == GUEST_PAGE_SIZE {
            let mut batch = ProtectionBatch::default();
            self.recompute_guest_sized_pages(start_page.get(), end_page.get(), &mut batch);
            return batch;
        }
        let first_hp = self.host_page_size.host_page_of(start_page);
        let last_hp = self
            .host_page_size
            .host_page_of(PageIndex::new(end_page.get().saturating_sub(1)));
        let mut batch = ProtectionBatch::default();
        for hp_raw in first_hp.get()..=last_hp.get() {
            self.apply_host_page_access(HostPageIndex::new(hp_raw), &mut batch);
        }
        batch
    }

    fn recompute_host_page_ranges(&mut self, ranges: &[(PageIndex, PageIndex)]) -> ProtectionBatch {
        let mut stack_hp = [(0_u64, 0_u64); 8];
        let mut heap_hp: Vec<(u64, u64)> = Vec::new();
        let hp_intervals: &[(u64, u64)] = if ranges.len() <= stack_hp.len() {
            let mut count = 0usize;
            for &(start_page, end_page) in ranges {
                let first_hp = self.host_page_size.host_page_of(start_page).get();
                let last_hp = self
                    .host_page_size
                    .host_page_of(PageIndex::new(end_page.get().saturating_sub(1)))
                    .get();
                if let Some(slot) = stack_hp.get_mut(count) {
                    *slot = (first_hp, last_hp.saturating_add(1));
                    count = count.saturating_add(1);
                }
            }
            let used = stack_hp.get_mut(..count).unwrap_or(&mut []);
            let merged_len = merge_u64_intervals_in_place(used);
            stack_hp.get(..merged_len).unwrap_or(&[])
        } else {
            heap_hp.reserve(ranges.len());
            for &(start_page, end_page) in ranges {
                let first_hp = self.host_page_size.host_page_of(start_page).get();
                let last_hp = self
                    .host_page_size
                    .host_page_of(PageIndex::new(end_page.get().saturating_sub(1)))
                    .get();
                heap_hp.push((first_hp, last_hp.saturating_add(1)));
            }
            merge_u64_intervals(&mut heap_hp);
            heap_hp.as_slice()
        };
        let mut batch = ProtectionBatch::default();
        for &(hp_start, hp_end) in hp_intervals {
            if self.host_page_size.get() == GUEST_PAGE_SIZE {
                self.recompute_guest_sized_pages(hp_start, hp_end, &mut batch);
                continue;
            }
            for hp_raw in hp_start..hp_end {
                self.apply_host_page_access(HostPageIndex::new(hp_raw), &mut batch);
            }
        }
        batch
    }

    fn recompute_host_pages_slice(&mut self, pages: &[PageIndex]) -> ProtectionBatch {
        if pages.is_empty() {
            return ProtectionBatch::default();
        }
        let mut host_pages: Vec<HostPageIndex> = pages
            .iter()
            .map(|&p| self.host_page_size.host_page_of(p))
            .collect();
        host_pages.sort_unstable();
        host_pages.dedup();
        let mut batch = ProtectionBatch::default();
        for hp in host_pages {
            self.apply_host_page_access(hp, &mut batch);
        }
        batch
    }

    fn apply_host_page_access(&mut self, host_page: HostPageIndex, batch: &mut ProtectionBatch) {
        if self.host_page_size.get() == GUEST_PAGE_SIZE {
            let page = PageIndex::new(host_page.get());
            if page.get() < self.total_guest_pages
                && let Some((_, chunk_idx, in_chunk)) = Self::chunk_coords(page)
                && let Some(chunk) = self
                    .chunks
                    .get_mut(chunk_idx)
                    .and_then(Option::as_deref_mut)
                && let Some(rec) = chunk.get_mut(in_chunk)
            {
                let required = rec.required_host_access_4k(self.read_trap_mode);
                if required == rec.host_access {
                    batch.skipped_noop_host_pages = batch.skipped_noop_host_pages.saturating_add(1);
                    self.counters.noop_protection_skips =
                        self.counters.noop_protection_skips.saturating_add(1);
                    return;
                }
                rec.host_access = required;
                batch.push_host_page(host_page, required);
                return;
            }
            // Untouched chunk or out-of-range page defaults to ReadWrite == ReadWrite.
            batch.skipped_noop_host_pages = batch.skipped_noop_host_pages.saturating_add(1);
            self.counters.noop_protection_skips =
                self.counters.noop_protection_skips.saturating_add(1);
            return;
        }
        let required = self.compute_required_host_access(host_page);
        let current = self.host_page_access(host_page);
        if required == current {
            batch.skipped_noop_host_pages = batch.skipped_noop_host_pages.saturating_add(1);
            self.counters.noop_protection_skips =
                self.counters.noop_protection_skips.saturating_add(1);
            return;
        }
        if required == HostPageAccess::ReadWrite {
            let _ = self.host_access.remove(&host_page);
        } else {
            let _ = self.host_access.insert(host_page, required);
        }
        batch.push_host_page(host_page, required);
    }

    fn compute_required_host_access(&self, host_page: HostPageIndex) -> HostPageAccess {
        let Some((g_start, g_end)) = self.host_page_size.guest_page_range(host_page) else {
            return HostPageAccess::ReadWrite;
        };
        let end = g_end.get().min(self.total_guest_pages);
        let mut strictest = HostPageAccess::ReadWrite;
        for gp in g_start.get()..end {
            let rec = self.read_record_or_default(PageIndex::new(gp));
            let access = if self.read_trap_mode == ReadTrapMode::Verify
                && (rec.live_buffers > 0 || rec.live_images > 0)
            {
                HostPageAccess::NoAccess
            } else {
                rec.cpu_access()
            };
            strictest = strictest.strictest(access);
        }
        strictest
    }

    #[cfg(test)]
    pub(crate) fn set_content_epoch_for_test(&mut self, epoch: ContentEpoch) {
        self.content_epoch_clock.set_for_test(epoch);
    }

    #[cfg(test)]
    fn set_refcounts_for_test(
        &mut self,
        page: PageIndex,
        live_buffers: u32,
        live_images: u32,
        watch_buffers: u32,
        watch_images: u32,
    ) {
        if let Some(rec) = self.ensure_record_mut(page) {
            rec.live_buffers = live_buffers;
            rec.live_images = live_images;
            rec.watch_buffers = watch_buffers;
            rec.watch_images = watch_images;
        }
    }

    /// Applies a sole producer snapshot to `page`. Returns `true` when the page already had
    /// `HostPageAccess::NoAccess` and remains `Producer` (requiring no 4 KiB protection update).
    #[inline]
    fn apply_single_owner_producer_page(
        &mut self,
        page: PageIndex,
        domain: ProducerDomain,
        slot: ProducerSlotSnapshot,
        reset_volatile: bool,
    ) -> bool {
        let mut invalidated_armed = false;
        let mut left_volatile = false;
        let mut stayed_noaccess = false;
        if let Some(rec) = self.ensure_record_mut(page) {
            let was_armed = rec.protection_state == PageProtectionState::Armed;
            let was_volatile = rec.protection_state == PageProtectionState::Volatile;
            if was_armed && rec.rearmed_by_land {
                rec.land_write_streak = rec.land_write_streak.saturating_sub(1);
            }
            rec.rearmed_by_land = false;
            stayed_noaccess = rec.host_access == HostPageAccess::NoAccess;
            if reset_volatile {
                rec.reset_volatile_streaks();
            }
            rec.buffer_producer = ProducerSlotSnapshot::default();
            rec.image_producer = ProducerSlotSnapshot::default();
            rec.query_producer = ProducerSlotSnapshot::default();
            match domain {
                ProducerDomain::BufferProducer => rec.buffer_producer = slot,
                ProducerDomain::ImageProducer => rec.image_producer = slot,
                ProducerDomain::QueryProducer => rec.query_producer = slot,
            }
            rec.producers_in_ram = false;
            rec.left_closed = false;
            rec.protection_state = PageProtectionState::Producer;
            rec.visibility = VisibilityState::DeviceDirty;
            if was_armed {
                invalidated_armed = true;
            }
            if was_volatile {
                left_volatile = true;
            }
        }
        if left_volatile {
            let _ = self.volatile_pages.remove(&page);
        }
        self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
        if invalidated_armed {
            self.bump_armed_invalidation_for_page(page);
        }
        stayed_noaccess
    }

    /// Incremental fast path when adding a new single-extent owner onto a page that is already in
    /// `PageProtectionState::Producer` with no active landings (typical image hand-over). Returns
    /// `Some(stayed_noaccess)` on hit, or `None` when the page needs full `sync_page_after_opt`.
    #[inline]
    fn apply_added_owner_producer_page(
        &mut self,
        page: PageIndex,
        domain: ProducerDomain,
        added: ProducerSlotSnapshot,
    ) -> Option<bool> {
        let rec = self.ensure_record_mut(page)?;
        if rec.protection_state != PageProtectionState::Producer {
            return None;
        }
        let stayed_noaccess = rec.host_access == HostPageAccess::NoAccess;
        rec.reset_volatile_streaks();
        let slot = match domain {
            ProducerDomain::BufferProducer => &mut rec.buffer_producer,
            ProducerDomain::ImageProducer => &mut rec.image_producer,
            ProducerDomain::QueryProducer => &mut rec.query_producer,
        };
        slot.active_count = slot.active_count.saturating_add(1);
        slot.arm_gen = slot.arm_gen.max(added.arm_gen);
        slot.latest_work_seq = slot.latest_work_seq.max(added.latest_work_seq);
        slot.latest_fence_seq = slot.latest_fence_seq.max(added.latest_fence_seq);
        rec.producers_in_ram = false;
        rec.visibility = VisibilityState::DeviceDirty;
        Some(stayed_noaccess)
    }

    /// O(1) fast path when updating a page that already contains `owner` in
    /// `PageProtectionState::Producer` with no active landings. Safe when the new extent's
    /// `arm_gen`, `work_seq`, and `fence_seq` are at least the current page maxima, so overwriting
    /// any earlier extent of `owner` cannot lower the page's maxima and `active_count` is unchanged.
    #[inline]
    fn apply_existing_owner_producer_page(
        &mut self,
        page: PageIndex,
        domain: ProducerDomain,
        updated: ProducerSlotSnapshot,
    ) -> Option<bool> {
        let rec = self.ensure_record_mut(page)?;
        if rec.protection_state != PageProtectionState::Producer {
            return None;
        }
        let slot = match domain {
            ProducerDomain::BufferProducer => &mut rec.buffer_producer,
            ProducerDomain::ImageProducer => &mut rec.image_producer,
            ProducerDomain::QueryProducer => &mut rec.query_producer,
        };
        if slot.active_count == 0
            || updated.arm_gen < slot.arm_gen
            || updated.latest_work_seq < slot.latest_work_seq
            || updated.latest_fence_seq < slot.latest_fence_seq
        {
            return None;
        }
        let stayed_noaccess = rec.host_access == HostPageAccess::NoAccess;
        slot.arm_gen = updated.arm_gen;
        slot.latest_work_seq = updated.latest_work_seq;
        slot.latest_fence_seq = updated.latest_fence_seq;
        rec.reset_volatile_streaks();
        rec.producers_in_ram = false;
        rec.visibility = VisibilityState::DeviceDirty;
        Some(stayed_noaccess)
    }

    #[inline]
    fn clear_producer_state_on_empty_page(&mut self, page: PageIndex) {
        // Its stamps live on: the page settles as `Armed` under the watch they registered.
        self.remove_stamped_beside(page);
        let mut invalidated_armed = false;
        let mut left_volatile = false;
        let mut left_closed = false;
        if let Some(rec) = self.ensure_record_mut(page) {
            let was_armed = rec.protection_state == PageProtectionState::Armed;
            let was_volatile = rec.protection_state == PageProtectionState::Volatile;
            left_closed = rec.is_closed_by_producer();
            rec.left_closed |= left_closed;
            rec.buffer_producer = ProducerSlotSnapshot::default();
            rec.image_producer = ProducerSlotSnapshot::default();
            rec.query_producer = ProducerSlotSnapshot::default();
            rec.visibility = VisibilityState::GuestAuthoritative;
            rec.protection_state = rec.settled_non_producer_state();
            rec.rearmed_by_land = rec.protection_state == PageProtectionState::Armed;
            if was_armed && rec.protection_state != PageProtectionState::Armed {
                invalidated_armed = true;
            }
            if was_volatile && rec.protection_state != PageProtectionState::Volatile {
                left_volatile = true;
            }
        }
        self.counters.pages_left_closed =
            (self.counters.pages_left_closed).saturating_add(u64::from(left_closed));
        if left_volatile {
            let _ = self.volatile_pages.remove(&page);
        }
        self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
        if invalidated_armed {
            self.bump_armed_invalidation_for_page(page);
        }
    }

    fn collect_owners_in_page_range(
        &self,
        start_page: PageIndex,
        end_page: PageIndex,
    ) -> BTreeSet<ProducerOwner> {
        let mut owners = BTreeSet::new();
        let mut before: &[ProducerOwner] = &[];
        for on_page in self.page_producers.in_range(start_page, end_page) {
            // Most pages have those of the page before.
            if on_page != before {
                owners.extend(on_page);
                before = on_page;
            }
        }
        owners
    }

    fn clear_page_landing_for_owner(
        &mut self,
        page: PageIndex,
        owner: ProducerOwner,
        max_fence: Option<GpuFenceSeq>,
    ) -> bool {
        let (removed, should_remove_page) =
            if let Some(landings) = self.page_landings.get_mut(&page) {
                let should_remove_owner = match (landings.get(&owner), max_fence) {
                    (Some(_), None) => true,
                    (Some(&entry_fence), Some(limit)) => entry_fence.get() <= limit.get(),
                    (None, _) => false,
                };
                if should_remove_owner {
                    let _ = landings.remove(&owner);
                }
                (should_remove_owner, landings.is_empty())
            } else {
                (false, false)
            };
        if should_remove_page {
            let _ = self.page_landings.remove(&page);
        }
        removed
    }

    /// What the producers of `page` are, from their extents. `last` is what this gave for a page
    /// before that one, for as long as no extent changes: a target has thousands of pages alike.
    fn producer_slots<'s>(
        &self,
        page: PageIndex,
        last: &'s mut Option<ProducerSlots>,
    ) -> &'s ProducerSlots {
        let owners = self.page_producers.of(page);
        let still = last
            .take()
            .filter(|last| page < last.until && last.owners == owners);
        last.insert(still.unwrap_or_else(|| self.read_producer_slots(page, owners)))
    }

    fn read_producer_slots(&self, page: PageIndex, owners: &[ProducerOwner]) -> ProducerSlots {
        let (page_start, _) = page_byte_bounds(page);
        let mut slots = ProducerSlots {
            owners: owners.to_vec(),
            until: PageIndex::new(u64::MAX),
            buffer: ProducerSlotSnapshot::default(),
            image: ProducerSlotSnapshot::default(),
            query: ProducerSlotSnapshot::default(),
        };
        for owner in owners {
            let Some(extents) = self.producer_extents.get(owner) else {
                continue;
            };
            let slot = match owner.domain() {
                ProducerDomain::BufferProducer => &mut slots.buffer,
                ProducerDomain::ImageProducer => &mut slots.image,
                ProducerDomain::QueryProducer => &mut slots.query,
            };
            let mut touched = false;
            for ext in extents
                .get(first_ending_after(extents, page_start)..)
                .unwrap_or_default()
            {
                let start = ext.paddr.page_index();
                if page < start {
                    // Those after it start even later.
                    slots.until = slots.until.min(start);
                    break;
                }
                let end = PageIndex::new(ext.end_paddr().div_ceil(GUEST_PAGE_SIZE));
                slots.until = slots.until.min(end);
                touched = true;
                slot.arm_gen = slot.arm_gen.max(ext.arm_gen);
                slot.latest_work_seq = slot.latest_work_seq.max(ext.write_pos.work_seq);
                slot.latest_fence_seq = slot.latest_fence_seq.max(ext.fence_seq);
            }
            if touched {
                slot.active_count = slot.active_count.saturating_add(1);
            }
        }
        slots
    }

    fn sync_page_producer_state(&mut self, page: PageIndex) {
        self.sync_page_after(page, &mut None);
    }

    /// Like [`Self::sync_page_producer_state`] for one of many pages, see [`Self::producer_slots`].
    fn sync_page_after(&mut self, page: PageIndex, last: &mut Option<ProducerSlots>) {
        let check_landings = !self.page_landings.is_empty();
        let _ = self.sync_page_after_opt(page, last, check_landings, false);
    }

    /// Returns `true` when the page already had `HostPageAccess::NoAccess` and still has an active
    /// GPU producer (so its 4 KiB host protection stays `NoAccess` without recomputation).
    fn sync_page_after_opt(
        &mut self,
        page: PageIndex,
        last: &mut Option<ProducerSlots>,
        check_landings: bool,
        reset_volatile: bool,
    ) -> bool {
        let slots = self.producer_slots(page, last);
        let (buf, img, qry) = (slots.buffer, slots.image, slots.query);

        let landing_fence = (check_landings
            .then(|| self.page_landings.get(&page))
            .flatten())
        .and_then(|landings| landings.values().map(|f| f.get()).max())
        .map(GpuFenceSeq::new);
        let mut clear_landings = false;
        let mut invalidated_armed = false;
        let mut left_volatile = false;
        let mut left_closed = false;
        let mut stayed_noaccess = false;
        if let Some(rec) = self.ensure_record_mut(page) {
            if reset_volatile {
                rec.reset_volatile_streaks();
            }
            let was_armed = rec.protection_state == PageProtectionState::Armed;
            let was_volatile = rec.protection_state == PageProtectionState::Volatile;
            let was_noaccess = rec.host_access == HostPageAccess::NoAccess;
            let was_closed = rec.is_closed_by_producer();
            rec.buffer_producer = buf;
            rec.image_producer = img;
            rec.query_producer = qry;
            rec.producers_in_ram = false;
            if rec.has_any_producer() {
                if was_armed && rec.rearmed_by_land {
                    rec.land_write_streak = rec.land_write_streak.saturating_sub(1);
                }
                rec.rearmed_by_land = false;
                rec.left_closed = false;
                stayed_noaccess = was_noaccess;
                if let Some(fence_seq) = landing_fence {
                    rec.protection_state = PageProtectionState::Landing(fence_seq);
                    rec.visibility = VisibilityState::ReadbackInFlight(fence_seq);
                } else {
                    rec.protection_state = PageProtectionState::Producer;
                    rec.visibility = VisibilityState::DeviceDirty;
                }
            } else {
                clear_landings = true;
                left_closed = was_closed;
                rec.left_closed |= was_closed;
                rec.visibility = VisibilityState::GuestAuthoritative;
                rec.protection_state = rec.settled_non_producer_state();
                rec.rearmed_by_land = rec.protection_state == PageProtectionState::Armed;
            }
            if was_armed && rec.protection_state != PageProtectionState::Armed {
                invalidated_armed = true;
            }
            if was_volatile && rec.protection_state != PageProtectionState::Volatile {
                left_volatile = true;
            }
        }
        self.counters.pages_left_closed =
            (self.counters.pages_left_closed).saturating_add(u64::from(left_closed));
        if left_volatile {
            let _ = self.volatile_pages.remove(&page);
        }
        if invalidated_armed {
            self.bump_armed_invalidation_for_page(page);
        }
        if clear_landings {
            self.remove_stamped_beside(page);
            if check_landings {
                let _ = self.page_landings.remove(&page);
            }
        }
        self.mark_stamp_mirror_dirty_range(page.get(), page.get().saturating_add(1));
        stayed_noaccess
    }

    #[cfg(test)]
    fn set_next_arm_gen_for_test(&mut self, next_arm_gen: u64) {
        self.next_arm_gen = next_arm_gen;
    }

    #[cfg(test)]
    fn has_landing_entry_for_test(&self, page: PageIndex) -> bool {
        self.page_landings.contains_key(&page)
    }
}

const fn page_byte_bounds(page: PageIndex) -> (u64, u64) {
    let start = page.get().saturating_mul(GUEST_PAGE_SIZE);
    let end = start.saturating_add(GUEST_PAGE_SIZE);
    (start, end)
}

/// Where the first of `extents`, in ascending order and apart from each other, is that ends after
/// `start`. A page of small writes has hundreds of them, and one more must not look at them all.
fn first_ending_after(extents: &[ProducerExtent], start: u64) -> usize {
    extents.partition_point(|ext| ext.end_paddr() <= start)
}

/// Those of `extents` that have a byte of `[start, end)`.
fn extents_on(extents: &[ProducerExtent], start: u64, end: u64) -> &[ProducerExtent] {
    let first = first_ending_after(extents, start);
    let rest = extents.get(first..).unwrap_or_default();
    let count = rest.partition_point(|ext| ext.paddr.get() < end);
    rest.get(..count).unwrap_or_default()
}

/// Puts `new` in its place of `extents`. The others lose the bytes that it has.
fn put_extent(extents: &mut Vec<ProducerExtent>, new: ProducerExtent) {
    let (start, end) = (new.paddr.get(), new.end_paddr());
    let first = first_ending_after(extents, start);
    let under = extents_on(extents, start, end);
    let after_last = first.saturating_add(under.len());
    let left = under
        .first()
        .filter(|ext| ext.paddr.get() < start)
        .map(|ext| ProducerExtent {
            len: ByteLen::new(start.saturating_sub(ext.paddr.get())),
            ..*ext
        });
    let right = under
        .last()
        .filter(|ext| ext.end_paddr() > end)
        .map(|ext| ProducerExtent {
            paddr: GuestPAddr::new(end),
            len: ByteLen::new(ext.end_paddr().saturating_sub(end)),
            ..*ext
        });
    let parts = left.into_iter().chain([new]).chain(right);
    let _ = extents.splice(first..after_last, parts);
}

fn subtract_extent_range(
    extents: &mut Vec<ProducerExtent>,
    cut_start: u64,
    cut_end: u64,
    predicate: impl Fn(&ProducerExtent) -> bool,
) {
    if cut_start >= cut_end || extents.is_empty() {
        return;
    }
    let first = first_ending_after(extents, cut_start);
    let under_len = extents_on(extents, cut_start, cut_end).len();
    if under_len == 0 {
        return;
    }
    let after = first.saturating_add(under_len);
    let mut replacement: Vec<ProducerExtent> = Vec::with_capacity(under_len.saturating_add(1));
    let mut changed = false;
    for &ext in extents.get(first..after).unwrap_or_default() {
        let ext_start = ext.paddr.get();
        let ext_end = ext.end_paddr();
        if !predicate(&ext) {
            replacement.push(ext);
            continue;
        }
        changed = true;
        if ext_start < cut_start {
            let left_len = cut_start.saturating_sub(ext_start);
            replacement.push(ProducerExtent {
                len: ByteLen::new(left_len),
                ..ext
            });
        }
        if ext_end > cut_end {
            let right_len = ext_end.saturating_sub(cut_end);
            replacement.push(ProducerExtent {
                paddr: GuestPAddr::new(cut_end),
                len: ByteLen::new(right_len),
                ..ext
            });
        }
    }
    if changed {
        let _ = extents.splice(first..after, replacement);
    }
}

/// Subtracts sorted, disjoint `cuts` from sorted, disjoint `extents` in O(E + C), returning the
/// remaining extents, the coalesced guest 4 KiB page intervals where the owner no longer holds any
/// byte, and the total discarded byte count.
fn trim_extents_by_cuts(
    extents: &[ProducerExtent],
    cuts: &[(u64, u64)],
) -> (Vec<ProducerExtent>, Vec<(u64, u64)>, u64) {
    let mut updated: Vec<ProducerExtent> = Vec::with_capacity(extents.len());
    let mut candidate_pages: Vec<(u64, u64)> = Vec::new();
    let mut discarded_bytes = 0_u64;
    let mut ci = 0usize;

    for &ext in extents {
        let ext_start = ext.paddr.get();
        let ext_end = ext.end_paddr();
        while let Some(&(_, ce)) = cuts.get(ci) {
            if ce <= ext_start {
                ci = ci.saturating_add(1);
            } else {
                break;
            }
        }
        let mut cur = ext_start;
        while let Some(&(cs, ce)) = cuts.get(ci) {
            if cs >= ext_end {
                break;
            }
            if cur < cs {
                updated.push(ProducerExtent {
                    paddr: GuestPAddr::new(cur),
                    len: ByteLen::new(cs.saturating_sub(cur)),
                    ..ext
                });
            }
            let ov_start = cur.max(cs);
            let ov_end = ext_end.min(ce);
            let cut_len = ov_end.saturating_sub(ov_start);
            if cut_len != 0 {
                discarded_bytes = discarded_bytes.saturating_add(cut_len);
                let p_start = PageIndex::from_paddr(GuestPAddr::new(ov_start)).get();
                let p_end = ov_end.div_ceil(GUEST_PAGE_SIZE);
                candidate_pages.push((p_start, p_end));
            }
            cur = ov_end;
            if ce <= ext_end {
                ci = ci.saturating_add(1);
            } else {
                break;
            }
        }
        if cur < ext_end {
            updated.push(ProducerExtent {
                paddr: GuestPAddr::new(cur),
                len: ByteLen::new(ext_end.saturating_sub(cur)),
                ..ext
            });
        }
    }

    if discarded_bytes == 0 {
        return (updated, Vec::new(), 0);
    }

    merge_u64_intervals(&mut candidate_pages);
    let mut removed_page_intervals: Vec<(u64, u64)> = Vec::with_capacity(candidate_pages.len());
    let mut rem_idx = 0usize;
    let push_interval = |out: &mut Vec<(u64, u64)>, s: u64, e: u64| {
        if s >= e {
            return;
        }
        if let Some(last) = out.last_mut()
            && last.1 == s
        {
            last.1 = e;
        } else {
            out.push((s, e));
        }
    };
    for &(start, end) in &candidate_pages {
        let mut cur = start;
        while let Some(rem_ext) = updated.get(rem_idx) {
            if rem_ext.end_paddr().div_ceil(GUEST_PAGE_SIZE) <= cur {
                rem_idx = rem_idx.saturating_add(1);
            } else {
                break;
            }
        }
        while cur < end {
            let Some(rem_ext) = updated.get(rem_idx) else {
                push_interval(&mut removed_page_intervals, cur, end);
                break;
            };
            let rem_ps = PageIndex::from_paddr(rem_ext.paddr).get();
            if rem_ps >= end {
                push_interval(&mut removed_page_intervals, cur, end);
                break;
            }
            if cur < rem_ps {
                push_interval(&mut removed_page_intervals, cur, rem_ps);
                cur = rem_ps;
            }
            let rem_pe = rem_ext.end_paddr().div_ceil(GUEST_PAGE_SIZE);
            cur = cur.max(rem_pe);
            if rem_pe <= end {
                rem_idx = rem_idx.saturating_add(1);
            } else {
                break;
            }
        }
    }
    (updated, removed_page_intervals, discarded_bytes)
}

/// The watch that keeps a stamped page trapped after nothing else watches it.
fn stamp_watch_owner(page: PageIndex) -> Option<ResourceOwner> {
    let index = u32::try_from(page.get()).ok()?;
    ImageHandle::from_raw_parts(index, u32::MAX).map(ResourceOwner::Image)
}

/// `true` when `extents`, sorted by address, hold every byte of `[start, end)`.
fn extent_slice_covers_range(extents: &[ProducerExtent], start: u64, end: u64) -> bool {
    let mut held_to = start;
    let rest = extents.get(first_ending_after(extents, start)..);
    for ext in rest.unwrap_or_default() {
        if held_to >= end || ext.paddr.get() > held_to {
            break;
        }
        held_to = held_to.max(ext.end_paddr());
    }
    held_to >= end
}

fn extent_slice_intersects_range(extents: &[ProducerExtent], start: u64, end: u64) -> bool {
    !extents_on(extents, start, end).is_empty()
}

fn extent_matches_token(ext: &ProducerExtent, token: ProducerArmToken) -> bool {
    ext.owner == token.owner
        && ext.arm_gen == token.arm_gen
        && ext.write_pos == token.write_pos
        && ext.fence_seq == token.fence_seq
}

fn extent_disarmable_by_token(
    ext: &ProducerExtent,
    token: ProducerArmToken,
    confirmed_write_pos: WritePos,
    completed_fence_seq: GpuFenceSeq,
) -> bool {
    extent_matches_token(ext, token)
        && ext.write_pos <= confirmed_write_pos
        && completed_fence_seq.get() >= ext.fence_seq.get()
}

fn intervals_intersect_range(intervals: &[(u64, u64)], start: u64, end: u64) -> bool {
    intervals.iter().any(|&(s, e)| s < end && e > start)
}

fn summarize_owner_intervals_extents(
    extents: &[ProducerExtent],
    intervals: &[(u64, u64)],
    token: ProducerArmToken,
    confirmed_write_pos: WritePos,
    completed_fence_seq: GpuFenceSeq,
) -> (bool, bool, u64, WorkSeq) {
    let mut has_intersecting = false;
    let mut has_matching = false;
    let mut max_gen = 0_u64;
    let mut max_work = 0_u64;
    for &(start, end) in intervals {
        if start >= end {
            continue;
        }
        for ext in extents_on(extents, start, end) {
            has_intersecting = true;
            max_gen = max_gen.max(ext.arm_gen);
            max_work = max_work.max(ext.write_pos.work_seq.get());
            if extent_disarmable_by_token(ext, token, confirmed_write_pos, completed_fence_seq) {
                has_matching = true;
            }
        }
    }
    (
        has_intersecting,
        has_matching,
        max_gen,
        WorkSeq::new(max_work),
    )
}

fn build_coalesced_landed_pieces(
    points: &[u64],
    existing: &[(u64, u64, WritePos)],
    range_start: u64,
    range_end: u64,
    write_pos: WritePos,
) -> Vec<(u64, u64, WritePos)> {
    let mut pieces: Vec<(u64, u64, WritePos)> = Vec::new();
    for (a, b) in points.iter().copied().zip(points.iter().copied().skip(1)) {
        if a >= b {
            continue;
        }
        let mut chosen = WritePos::ZERO;
        if a >= range_start && b <= range_end {
            chosen = chosen.max(write_pos);
        }
        for &(ex_start, ex_end, ex_pos) in existing {
            if a >= ex_start && b <= ex_end {
                chosen = chosen.max(ex_pos);
            }
        }
        if chosen == WritePos::ZERO {
            continue;
        }
        // Every interval in `existing` touches or overlaps `[range_start, range_end]`, so `(a, b)`
        // pieces with `chosen > WritePos::ZERO` form a single contiguous range with `last.1 == a`.
        if let Some(last) = pieces.last_mut()
            && last.2 == chosen
        {
            last.1 = b;
        } else {
            pieces.push((a, b, chosen));
        }
    }
    pieces
}

fn merge_u64_intervals_in_place(intervals: &mut [(u64, u64)]) -> usize {
    intervals.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut write = 0usize;
    for read in 0..intervals.len() {
        let Some(&(start, end)) = intervals.get(read) else {
            break;
        };
        if start >= end {
            continue;
        }
        if let Some(prev_idx) = write.checked_sub(1)
            && let Some(last) = intervals.get_mut(prev_idx)
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            if write != read
                && let Some(dst) = intervals.get_mut(write)
            {
                *dst = (start, end);
            }
            write = write.saturating_add(1);
        }
    }
    write
}

fn merge_u64_intervals(intervals: &mut Vec<(u64, u64)>) {
    let len = merge_u64_intervals_in_place(intervals.as_mut_slice());
    intervals.truncate(len);
}

fn intervals_cover_range(sorted_merged: &[(u64, u64)], start: u64, end: u64) -> bool {
    sorted_merged
        .iter()
        .any(|&(ls, le)| ls <= start && end <= le)
}

const fn page_in_range(idx: u64, start: PageIndex, end: PageIndex) -> bool {
    idx >= start.get() && idx < end.get()
}

fn page_in_ranges(idx: u64, ranges: &[(PageIndex, PageIndex)]) -> bool {
    ranges
        .iter()
        .any(|&(start, end)| page_in_range(idx, start, end))
}

fn normalize_page_ranges(mut ranges: Vec<(PageIndex, PageIndex)>) -> Vec<(PageIndex, PageIndex)> {
    ranges.sort_unstable_by_key(|&(start, _)| start.get());
    let mut merged: Vec<(PageIndex, PageIndex)> = Vec::with_capacity(ranges.len());
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut()
            && start.get() <= last.1.get()
        {
            last.1 = PageIndex::new(last.1.get().max(end.get()));
        } else {
            merged.push((start, end));
        }
    }
    merged
}

#[cfg(test)]
impl PageLedger {
    /// Checks that the last producer of `page` left it closed, and that the CPU finds it as `access`.
    pub(crate) fn assert_opens_as(&mut self, page: PageIndex, access: HostPageAccess) {
        let host_page = HostPageIndex::new(page.get());
        assert!(self.page_snapshot(page).unwrap().left_closed);
        assert_eq!(self.host_page_access(host_page), HostPageAccess::NoAccess);
        let next = PageIndex::new(page.get().saturating_add(1));
        assert!(self.open_left_closed(page, next).contains(&page));
        assert_eq!(self.host_page_access(host_page), access);
        assert!(!self.page_snapshot(page).unwrap().left_closed);
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;

    use viberden_policy::ReadTrapMode;
    use viberden_types::{
        AddressSpaceHandle, BufferHandle, ByteLen, ContentEpoch, FrameId, GUEST_PAGE_SIZE,
        GpuFenceSeq, GpuVAddr, GuestPAddr, HostPageIndex, HostPageSize, ImageHandle, MappingEpoch,
        PageIndex, QueryHandle, VisibilityState, WorkSeq,
    };

    use crate::address_space::StaleSpanError;

    use super::{
        ArmRoPagesOutcome, ContentEpochClock, CpuWriteOutcome, DisarmOutcome, EmulatorWriteKind,
        HostMappingEligibility, HostPageAccess, Ordering, PAGE_LEDGER_CHUNK_PAGES, PageLedger,
        PageLedgerError, PageProtectionState, PageRewatchConfig, PageSnapshot, PageStampMirror,
        ProducerDiscardReason, ProducerDiscardRecord, ProducerExtent, ProducerOwner,
        ProducerSlotSnapshot, ProtectionBatch, ProtectionTransition, ResourceDomain, ResourceOwner,
        WritePos, extent_slice_covers_range, extents_on, put_extent,
    };

    const PAGE: u64 = GUEST_PAGE_SIZE;

    #[test]
    fn cpu_access_runs_coalesce_untouched_chunks_and_split_at_armed_pages() {
        let chunk = PAGE_LEDGER_CHUNK_PAGES as u64;
        let total = chunk * 4;
        let host_4k = HostPageSize::new(PAGE).unwrap();
        let mut ledger = PageLedger::new(total, host_4k, PageRewatchConfig::Always).unwrap();
        let untracked = HostPageAccess::ReadWrite;
        assert_eq!(
            ledger
                .cpu_access_runs(PageIndex::new(5), total - 5)
                .unwrap(),
            [(PageIndex::new(5), total - 5, untracked)]
        );
        let armed_page = chunk + 7;
        let _ = ledger
            .watch_write(
                test_buf_owner(1),
                GuestPAddr::new(armed_page * PAGE),
                ByteLen::new(PAGE),
            )
            .unwrap();
        let armed = HostPageAccess::ReadOnly;
        assert_eq!(
            ledger.cpu_access_runs(PageIndex::new(0), total).unwrap(),
            [
                (PageIndex::new(0), armed_page, untracked),
                (PageIndex::new(armed_page), 1, armed),
                (
                    PageIndex::new(armed_page + 1),
                    total - armed_page - 1,
                    untracked
                ),
            ]
        );
        assert!(
            ledger
                .cpu_access_runs(PageIndex::new(0), total + 1)
                .is_err()
        );
        assert_eq!(ledger.cpu_access_runs(PageIndex::new(3), 0).unwrap(), []);
    }

    #[test]
    fn a_page_is_readable_while_guest_ram_has_the_writes_of_its_producers() {
        for host_page in [PAGE, 4 * PAGE] {
            let host_page = HostPageSize::new(host_page).unwrap();
            let mut ledger = PageLedger::new(8, host_page, PageRewatchConfig::Always).unwrap();
            let mark = |ledger: &mut PageLedger, owner, at, len, seq| {
                let (at, len) = (GuestPAddr::new(at), ByteLen::new(len));
                let (seq, fence) = (WorkSeq::new(seq), GpuFenceSeq::new(seq));
                let _ = ledger
                    .mark_gpu_producer(owner, at, len, seq, fence)
                    .unwrap();
            };
            let (first, second) = (test_img_prod(2), test_img_prod(1));
            mark(&mut ledger, second, PAGE + 0x40, 0x20, 9);
            mark(&mut ledger, first, PAGE - 0x10, 2 * PAGE, 8);
            let writes = |ledger: &PageLedger, page| -> Vec<(ProducerOwner, u64, u64)> {
                ledger
                    .writes_on_page(PageIndex::new(page))
                    .unwrap()
                    .iter()
                    .map(|ext| (ext.owner, ext.paddr.get(), ext.len.get()))
                    .collect()
            };
            assert_eq!(writes(&ledger, 0), [(first, PAGE - 0x10, 0x10)]);
            assert_eq!(
                writes(&ledger, 1),
                [(first, PAGE, PAGE), (second, PAGE + 0x40, 0x20)]
            );
            assert_eq!(writes(&ledger, 2), [(first, 2 * PAGE, PAGE - 0x10)]);
            assert_eq!(writes(&ledger, 3), []);

            let access = |ledger: &PageLedger, page| {
                let page = PageIndex::new(page);
                let snap = ledger.page_snapshot(page).unwrap();
                let runs = ledger.cpu_access_runs(page, 1).unwrap();
                assert_eq!(runs, [(page, 1, snap.cpu_access())]);
                snap.cpu_access()
            };
            for page in [1, 3] {
                let _ = ledger.note_producers_in_ram(PageIndex::new(page)).unwrap();
            }
            assert_eq!(access(&ledger, 0), HostPageAccess::NoAccess);
            assert_eq!(access(&ledger, 1), HostPageAccess::ReadOnly);
            assert_eq!(access(&ledger, 2), HostPageAccess::NoAccess);
            assert_eq!(access(&ledger, 3), HostPageAccess::ReadWrite);
            let untouched = ledger.page_snapshot(PageIndex::new(3)).unwrap();
            assert!(!untouched.producers_in_ram);
            let one = host_page.get() == PAGE;
            let host_access =
                |ledger: &PageLedger| ledger.host_page_access(HostPageIndex::new(u64::from(one)));
            let strictest = |of_page| {
                if one {
                    of_page
                } else {
                    HostPageAccess::NoAccess
                }
            };
            assert_eq!(host_access(&ledger), strictest(HostPageAccess::ReadOnly));
            for page in [0, 2] {
                let _ = ledger.note_producers_in_ram(PageIndex::new(page)).unwrap();
            }
            assert_eq!(host_access(&ledger), HostPageAccess::ReadOnly);

            // A write of either one takes that back.
            mark(&mut ledger, second, PAGE + 0x40, 0x20, 10);
            assert_eq!(access(&ledger, 1), HostPageAccess::NoAccess);
            assert_eq!(access(&ledger, 2), HostPageAccess::ReadOnly);
            assert_eq!(host_access(&ledger), HostPageAccess::NoAccess);
            mark(&mut ledger, first, 0, 3 * PAGE, 11);
            assert_eq!(access(&ledger, 2), HostPageAccess::NoAccess);
            assert!(ledger.note_producers_in_ram(PageIndex::new(8)).is_err());
        }
        // The same for a page with a single owner, which has a way of its own.
        let host_page = HostPageSize::new(PAGE).unwrap();
        let mut ledger = PageLedger::new(2, host_page, PageRewatchConfig::Always).unwrap();
        for seq in 1..3 {
            let (owner, len) = (test_img_prod(1), ByteLen::new(PAGE));
            let (seq, fence) = (WorkSeq::new(seq), GpuFenceSeq::new(seq));
            let _ = ledger
                .mark_gpu_producer_batch_only(owner, GuestPAddr::ZERO, len, seq, fence)
                .unwrap();
            let page = HostPageIndex::new(0);
            assert_eq!(ledger.host_page_access(page), HostPageAccess::NoAccess);
            let _ = ledger.note_producers_in_ram(PageIndex::ZERO).unwrap();
            assert_eq!(ledger.host_page_access(page), HostPageAccess::ReadOnly);
        }
    }

    fn test_buf_owner(idx: u32) -> ResourceOwner {
        ResourceOwner::Buffer(BufferHandle::from_raw_parts(idx, 1).unwrap())
    }

    fn test_img_owner(idx: u32) -> ResourceOwner {
        ResourceOwner::Image(ImageHandle::from_raw_parts(idx, 1).unwrap())
    }

    fn test_buf_prod(idx: u32) -> ProducerOwner {
        ProducerOwner::Buffer(BufferHandle::from_raw_parts(idx, 1).unwrap())
    }

    fn test_img_prod(idx: u32) -> ProducerOwner {
        ProducerOwner::Image(ImageHandle::from_raw_parts(idx, 1).unwrap())
    }

    fn test_qry_prod(idx: u32) -> ProducerOwner {
        ProducerOwner::Query(QueryHandle::from_raw_parts(idx, 1).unwrap())
    }

    #[test]
    fn config_bounds_and_demand_chunk_allocation() {
        let host_4k = HostPageSize::new(4096).unwrap();
        assert_eq!(
            PageLedger::new(0, host_4k, PageRewatchConfig::Always).unwrap_err(),
            PageLedgerError::ZeroTotalPages
        );
        assert_eq!(
            PageRewatchConfig::learned(0, 1).unwrap_err(),
            PageLedgerError::InvalidRewatchThreshold
        );
        assert_eq!(
            PageRewatchConfig::learned(1, 0).unwrap_err(),
            PageLedgerError::InvalidRewatchThreshold
        );
        assert_eq!(
            PageLedger::new(
                64,
                host_4k,
                PageRewatchConfig::Learned {
                    promote_after_consecutive_frames: 0,
                    demote_after_quiet_frames: 1,
                }
            )
            .unwrap_err(),
            PageLedgerError::InvalidRewatchThreshold
        );

        let total_pages = (PAGE_LEDGER_CHUNK_PAGES as u64) + 128;
        let mut ledger = PageLedger::new(total_pages, host_4k, PageRewatchConfig::Always).unwrap();
        assert_eq!(ledger.host_page_size(), host_4k);
        assert_eq!(ledger.total_guest_pages(), total_pages);
        assert_eq!(ledger.rewatch_config(), PageRewatchConfig::Always);
        assert_eq!(ledger.allocated_chunks(), 0);
        assert_eq!(ledger.high_water_allocated_chunks(), 0);

        // Reading untouched pages must not allocate chunks.
        let untouched = ledger
            .page_snapshot(PageIndex::new(total_pages - 1))
            .unwrap();
        assert_eq!(untouched.protection_state, PageProtectionState::Untracked);
        assert_eq!(untouched.visibility, VisibilityState::GuestAuthoritative);
        assert_eq!(untouched.content_epoch, ContentEpoch::ZERO);
        assert!(!untouched.has_any_producer());
        assert!(!untouched.has_any_watch());
        assert!(!untouched.has_live_resources());
        assert!(!untouched.requires_reread());
        assert_eq!(ledger.allocated_chunks(), 0);

        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(total_pages))
                .unwrap_err(),
            PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(total_pages),
                total_pages,
            }
        );

        // Touching chunk 0 then chunk 1 grows allocated_chunks on demand.
        ledger
            .record_guest_ram_write(
                GuestPAddr::new(0),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert_eq!(ledger.allocated_chunks(), 1);
        assert_eq!(ledger.high_water_allocated_chunks(), 1);

        let chunk1_addr = GuestPAddr::new(((PAGE_LEDGER_CHUNK_PAGES as u64) + 5) * PAGE);
        ledger
            .record_guest_ram_write(
                chunk1_addr,
                ByteLen::new(64),
                EmulatorWriteKind::KernelZeroOnMap,
                None,
            )
            .unwrap();
        assert_eq!(ledger.allocated_chunks(), 2);
        assert_eq!(ledger.high_water_allocated_chunks(), 2);
    }

    fn verify_host_page_coalescing_and_tail(host_page_bytes: u64) {
        let host_size = HostPageSize::new(host_page_bytes).unwrap();
        let pages_per_host = host_size.guest_pages_per_host_page();
        let total_pages = pages_per_host.saturating_mul(4).saturating_add(2);
        let mut ledger =
            PageLedger::new(total_pages, host_size, PageRewatchConfig::Always).unwrap();

        assert_eq!(
            ledger.check_host_page_alignment(
                GuestPAddr::new(host_page_bytes),
                ByteLen::new(host_page_bytes)
            ),
            HostMappingEligibility::FastmemEligible
        );
        if host_page_bytes > PAGE {
            assert_eq!(
                ledger.check_host_page_alignment(GuestPAddr::new(PAGE), ByteLen::new(PAGE)),
                HostMappingEligibility::SoftwareMmuFallback {
                    host_page_size: host_size,
                }
            );
            assert_eq!(ledger.counters().software_mmu_alignment_fallbacks, 1);
        }

        let batch_all = ledger
            .watch_write(
                test_buf_owner(0),
                GuestPAddr::new(0),
                ByteLen::new(host_page_bytes.saturating_mul(3)),
            )
            .unwrap();
        assert!(!batch_all.is_empty());
        assert_eq!(
            batch_all.transitions(),
            &[ProtectionTransition {
                start_host_page: HostPageIndex::ZERO,
                host_page_count: 3,
                access: HostPageAccess::ReadOnly,
            }]
        );

        let batch_noop = ledger
            .watch_write(
                test_img_owner(0),
                GuestPAddr::new(0),
                ByteLen::new(host_page_bytes.saturating_mul(3)),
            )
            .unwrap();
        assert!(batch_noop.is_empty());
        assert_eq!(batch_noop.skipped_noop_host_pages(), 3);

        let _ = ledger.unwatch_write(test_buf_owner(0));
        let restored = ledger.unwatch_write(test_img_owner(0));
        assert_eq!(
            restored.transitions(),
            &[ProtectionTransition {
                start_host_page: HostPageIndex::ZERO,
                host_page_count: 3,
                access: HostPageAccess::ReadWrite,
            }]
        );

        let tail_paddr = GuestPAddr::new(pages_per_host.saturating_mul(4).saturating_mul(PAGE));
        let tail_arm = ledger
            .watch_write(test_buf_owner(1), tail_paddr, ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(
            tail_arm.transitions(),
            &[ProtectionTransition {
                start_host_page: HostPageIndex::new(4),
                host_page_count: 1,
                access: HostPageAccess::ReadOnly,
            }]
        );
    }

    fn verify_sub_host_page_false_sharing(host_page_bytes: u64) {
        let host_size = HostPageSize::new(host_page_bytes).unwrap();
        let mut ledger = PageLedger::new(
            host_size.guest_pages_per_host_page().saturating_mul(2),
            host_size,
            PageRewatchConfig::Always,
        )
        .unwrap();

        let b0 = ledger
            .watch_write(test_buf_owner(0), GuestPAddr::new(0), ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(b0.transitions().len(), 1);
        let b1 = ledger
            .watch_write(test_buf_owner(1), GuestPAddr::new(PAGE), ByteLen::new(PAGE))
            .unwrap();
        assert!(b1.is_empty());
        assert_eq!(b1.skipped_noop_host_pages(), 1);

        // Page 0 becomes Quiet, page 1 stays Armed -> host page stays ReadOnly.
        let w0 = ledger
            .record_guest_ram_write(
                GuestPAddr::new(0),
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert!(matches!(
            w0,
            CpuWriteOutcome::Applied { ref protection_batch, .. } if protection_batch.is_empty()
        ));
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadOnly
        );

        // Page 1 becomes Quiet -> host page relaxes to ReadWrite.
        let w1 = ledger
            .record_guest_ram_write(
                GuestPAddr::new(PAGE),
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert!(matches!(
            w1,
            CpuWriteOutcome::Applied { ref protection_batch, .. }
            if protection_batch.transitions()
                == [ProtectionTransition {
                    start_host_page: HostPageIndex::ZERO,
                    host_page_count: 1,
                    access: HostPageAccess::ReadWrite,
                }]
        ));

        // Re-arm page 0 (`ReadOnly`), then mark sibling page 3 `Producer` -> upgrades to `NoAccess`.
        let _ = ledger
            .rearm_write_watch(GuestPAddr::new(0), ByteLen::new(PAGE))
            .unwrap();
        let (_tokens, prod_batch) = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(3 * PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_eq!(
            prod_batch.transitions(),
            &[ProtectionTransition {
                start_host_page: HostPageIndex::ZERO,
                host_page_count: 1,
                access: HostPageAccess::NoAccess,
            }]
        );
    }

    #[test]
    fn host_page_protection_works_identically_on_4k_16k_and_64k_hosts() {
        for bytes in [4096_u64, 16_384_u64, 65_536_u64] {
            verify_host_page_coalescing_and_tail(bytes);
            if bytes > PAGE {
                verify_sub_host_page_false_sharing(bytes);
            }
        }

        let mut a = ProtectionBatch {
            transitions: vec![ProtectionTransition {
                start_host_page: HostPageIndex::ZERO,
                host_page_count: 2,
                access: HostPageAccess::NoAccess,
            }],
            skipped_noop_host_pages: 1,
        };
        let b = ProtectionBatch {
            transitions: vec![
                ProtectionTransition {
                    start_host_page: HostPageIndex::new(2),
                    host_page_count: 3,
                    access: HostPageAccess::NoAccess,
                },
                ProtectionTransition {
                    start_host_page: HostPageIndex::new(6),
                    host_page_count: 1,
                    access: HostPageAccess::ReadOnly,
                },
            ],
            skipped_noop_host_pages: 4,
        };
        a.merge_from(&b);
        assert_eq!(a.skipped_noop_host_pages(), 5);
        assert_eq!(
            a.transitions(),
            &[
                ProtectionTransition {
                    start_host_page: HostPageIndex::ZERO,
                    host_page_count: 5,
                    access: HostPageAccess::NoAccess,
                },
                ProtectionTransition {
                    start_host_page: HostPageIndex::new(6),
                    host_page_count: 1,
                    access: HostPageAccess::ReadOnly,
                },
            ]
        );
    }

    #[test]
    fn live_resource_refcounts_isolate_domains_and_guard_underflow() {
        let mut ledger = PageLedger::new(
            16,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        ledger
            .register_live_resource(
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                ResourceDomain::Buffer,
            )
            .unwrap();
        ledger
            .register_live_resource(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Buffer,
            )
            .unwrap();
        ledger
            .register_live_resource(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Image,
            )
            .unwrap();

        let snap_p1 = ledger.page_snapshot(PageIndex::new(1)).unwrap();
        assert_eq!(snap_p1.live_buffers, 2);
        assert_eq!(snap_p1.live_images, 1);
        assert!(snap_p1.has_live_resources());

        assert_eq!(
            ledger
                .unregister_live_resource(
                    GuestPAddr::new(0),
                    ByteLen::new(2 * PAGE),
                    ResourceDomain::Image,
                )
                .unwrap_err(),
            PageLedgerError::RefCountUnderflow {
                page: PageIndex::ZERO,
            }
        );
        assert_eq!(
            ledger.page_snapshot(PageIndex::new(1)).unwrap().live_images,
            1
        );

        ledger
            .unregister_live_resource(
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                ResourceDomain::Buffer,
            )
            .unwrap();
        ledger
            .unregister_live_resource(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Buffer,
            )
            .unwrap();
        ledger
            .unregister_live_resource(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Image,
            )
            .unwrap();
        assert!(
            !ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .has_live_resources()
        );
    }

    #[test]
    fn write_watch_reports_affected_domains_independently_and_checks_underflow() {
        let mut ledger = PageLedger::new(
            8,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        ledger
            .watch_write(test_buf_owner(0), GuestPAddr::new(0), ByteLen::new(PAGE))
            .unwrap();
        let buf_write = ledger
            .record_guest_ram_write(
                GuestPAddr::new(0),
                ByteLen::new(128),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert!(matches!(
            buf_write,
            CpuWriteOutcome::Applied {
                affected_buffers: true,
                affected_images: false,
                latest_content_epoch,
                ..
            } if latest_content_epoch == ContentEpoch::new(1)
        ));

        ledger
            .watch_write(
                test_img_owner(0),
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
            )
            .unwrap();
        let img_write = ledger
            .record_guest_ram_write(
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(64),
                EmulatorWriteKind::HleServiceWrite,
                None,
            )
            .unwrap();
        assert!(matches!(
            img_write,
            CpuWriteOutcome::Applied {
                affected_buffers: false,
                affected_images: true,
                ..
            }
        ));

        assert!(ledger.unwatch_write(test_buf_owner(99)).is_empty());
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .watch_images,
            1
        );
        assert_eq!(
            ledger
                .unregister_live_resource(
                    GuestPAddr::new(2 * PAGE),
                    ByteLen::new(PAGE),
                    ResourceDomain::Buffer,
                )
                .unwrap_err(),
            PageLedgerError::RefCountUnderflow {
                page: PageIndex::new(2),
            }
        );
    }

    #[test]
    fn producer_and_landing_pages_block_cpu_writes_under_rule2() {
        let mut ledger = PageLedger::new(
            8,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        let (tokens, prod_batch) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        assert_eq!(tokens.len(), 1);
        assert_eq!(prod_batch.transitions()[0].access, HostPageAccess::NoAccess);

        let blocked = ledger
            .record_guest_ram_write(
                GuestPAddr::new(PAGE),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert_eq!(
            blocked,
            CpuWriteOutcome::BlockedByProducer {
                page: PageIndex::new(1),
                fence_seq: GpuFenceSeq::new(3),
                work_seq: WorkSeq::new(10),
            }
        );
        assert_eq!(ledger.counters().producer_quiet_rejections, 1);

        let landing_batch = ledger
            .begin_landing(test_buf_prod(0), &[PageIndex::new(1)], GpuFenceSeq::new(3))
            .unwrap();
        assert!(landing_batch.is_empty());
        assert_eq!(landing_batch.skipped_noop_host_pages(), 1);
        let snap = ledger.page_snapshot(PageIndex::new(1)).unwrap();
        assert_eq!(
            snap.protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(3))
        );
        assert_eq!(
            snap.visibility,
            VisibilityState::ReadbackInFlight(GpuFenceSeq::new(3))
        );

        assert!(matches!(
            ledger
                .record_guest_ram_write(
                    GuestPAddr::new(PAGE),
                    ByteLen::new(32),
                    EmulatorWriteKind::CpuTrapWrite,
                    None,
                )
                .unwrap(),
            CpuWriteOutcome::BlockedByProducer { .. }
        ));
    }

    #[test]
    fn disarm_rejects_stale_arm_gen_and_superseded_work_seq() {
        let mut ledger = PageLedger::new(
            8,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        let (tokens_1, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        let (tokens_2, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(5),
            )
            .unwrap();

        assert_eq!(
            ledger
                .disarm_gpu_producer(tokens_1[0], WorkSeq::new(25), tokens_1[0].fence_seq)
                .unwrap(),
            DisarmOutcome::StaleSuperseded {
                current_arm_gen: 2,
                latest_work_seq: WorkSeq::new(20),
            }
        );
        assert_eq!(
            ledger
                .disarm_gpu_producer(tokens_2[0], WorkSeq::new(19), tokens_2[0].fence_seq)
                .unwrap(),
            DisarmOutcome::StaleSuperseded {
                current_arm_gen: 2,
                latest_work_seq: WorkSeq::new(20),
            }
        );
        assert_eq!(ledger.counters().stale_disarm_rejections, 2);
    }

    #[test]
    fn the_cpu_opens_all_that_was_left_closed_in_its_host_page_and_no_more() {
        let host_size = HostPageSize::new(0x4000).unwrap();
        let mut ledger = PageLedger::new(12, host_size, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(0);
        let mark = |ledger: &mut PageLedger, seq| {
            let (all, work, fence) = (
                ByteLen::new(12 * PAGE),
                WorkSeq::new(seq),
                GpuFenceSeq::new(seq),
            );
            let _ = ledger
                .mark_gpu_producer(owner, GuestPAddr::ZERO, all, work, fence)
                .unwrap();
        };
        let discard = |ledger: &mut PageLedger| {
            ledger
                .discard_producer_owner_for_recovery(owner, ProducerDiscardReason::SessionShutdown)
        };
        let closed = |ledger: &PageLedger| {
            (0..12)
                .filter(|&page| {
                    ledger
                        .page_snapshot(PageIndex::new(page))
                        .unwrap()
                        .left_closed
                })
                .collect::<Vec<u64>>()
        };
        mark(&mut ledger, 1);
        assert_eq!(closed(&ledger), []);
        assert!(discard(&mut ledger).protection_batch.is_empty());
        assert_eq!(closed(&ledger), (0..12).collect::<Vec<_>>());
        assert_eq!(ledger.counters().pages_left_closed, 12);

        let opened = ledger.open_left_closed(PageIndex::new(6), PageIndex::new(7));
        assert_eq!(opened, [4, 5, 6, 7].map(PageIndex::new));
        assert_eq!(closed(&ledger), [0, 1, 2, 3, 8, 9, 10, 11]);
        let access = |ledger: &PageLedger, page| ledger.host_page_access(HostPageIndex::new(page));
        assert_eq!(access(&ledger, 0), HostPageAccess::NoAccess);
        assert_eq!(access(&ledger, 1), HostPageAccess::ReadWrite);
        assert_eq!(access(&ledger, 2), HostPageAccess::NoAccess);
        assert_eq!(
            ledger.open_left_closed(PageIndex::new(4), PageIndex::new(8)),
            []
        );

        // A producer that comes back takes the page over: what it writes is not in RAM.
        mark(&mut ledger, 2);
        assert_eq!(closed(&ledger), []);
        assert_eq!(
            ledger.open_left_closed(PageIndex::ZERO, PageIndex::new(12)),
            []
        );
        assert_eq!(access(&ledger, 0), HostPageAccess::NoAccess);
        let _ = discard(&mut ledger);
        assert_eq!(ledger.counters().pages_left_closed, 24);

        // The CPU could read the first host page while the producer was there, and still can.
        mark(&mut ledger, 3);
        for page in 0..4 {
            let _ = ledger.note_producers_in_ram(PageIndex::new(page)).unwrap();
        }
        let _ = discard(&mut ledger);
        assert_eq!(closed(&ledger), (4..12).collect::<Vec<_>>());
        assert_eq!(access(&ledger, 0), HostPageAccess::ReadWrite);
    }

    #[test]
    fn disarm_keeps_protection_until_last_producer_domain_clears() {
        let mut ledger = PageLedger::new(
            8,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        ledger
            .watch_write(test_buf_owner(0), GuestPAddr::new(PAGE), ByteLen::new(PAGE))
            .unwrap();
        let (buf_tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let (img_tokens, _) = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(25),
                GpuFenceSeq::new(6),
            )
            .unwrap();

        let snap = ledger.page_snapshot(PageIndex::new(1)).unwrap();
        assert_eq!(snap.max_producer_work_seq(), Some(WorkSeq::new(25)));
        assert_eq!(snap.max_producer_fence_seq(), Some(GpuFenceSeq::new(6)));

        assert_eq!(
            ledger
                .disarm_gpu_producer(buf_tokens[0], WorkSeq::new(20), buf_tokens[0].fence_seq)
                .unwrap(),
            DisarmOutcome::Disarmed {
                page_still_producer: true,
                protection_batch: ProtectionBatch::default(),
            }
        );
        assert_eq!(
            ledger
                .disarm_gpu_producer(buf_tokens[0], WorkSeq::new(20), buf_tokens[0].fence_seq)
                .unwrap(),
            DisarmOutcome::NotActive
        );

        let final_disarm = ledger
            .disarm_gpu_producer(img_tokens[0], WorkSeq::new(25), img_tokens[0].fence_seq)
            .unwrap();
        assert_eq!(
            final_disarm,
            DisarmOutcome::Disarmed {
                page_still_producer: false,
                protection_batch: ProtectionBatch {
                    transitions: Vec::new(),
                    skipped_noop_host_pages: 1,
                },
            }
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Armed
        );
        ledger.assert_opens_as(PageIndex::new(1), HostPageAccess::ReadOnly);
    }

    #[test]
    fn unregister_producer_owner_fails_closed_while_recovery_discard_clears_matching_owner() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let qry_a = test_qry_prod(1);
        let qry_b = test_qry_prod(2);

        let _ = ledger
            .mark_gpu_producer(
                qry_a,
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                qry_b,
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        assert_eq!(
            ledger.unregister_producer_owner(qry_a),
            Err(PageLedgerError::UnlandedProducerBytes {
                owner: qry_a,
                remaining_bytes: ByteLen::new(PAGE),
            })
        );
        assert_eq!(ledger.counters().recovery_producer_discards, 0);
        assert_eq!(ledger.counters().recovery_discarded_bytes, 0);
        assert_eq!(ledger.recovery_discards(), []);

        let still = ledger.discard_producer_owner_for_recovery(
            qry_a,
            ProducerDiscardReason::PolicyEvictionRecovery,
        );
        assert_eq!(still.discarded_bytes, ByteLen::new(PAGE));
        assert!(still.protection_batch.is_empty());
        let snap_mid = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert!(snap_mid.has_any_producer());
        assert_eq!(snap_mid.query_producer.active_count, 1);

        let cleared = ledger
            .discard_producer_owner_for_recovery(qry_b, ProducerDiscardReason::SessionShutdown);
        assert_eq!(cleared.discarded_bytes, ByteLen::new(PAGE));
        assert!(cleared.protection_batch.is_empty());
        ledger.assert_opens_as(PageIndex::ZERO, HostPageAccess::ReadWrite);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(ledger.counters().recovery_producer_discards, 2);
        assert_eq!(ledger.counters().recovery_discarded_bytes, 2 * PAGE);
        assert_eq!(
            ledger.recovery_discards(),
            &[
                ProducerDiscardRecord {
                    owner: qry_a,
                    reason: ProducerDiscardReason::PolicyEvictionRecovery,
                    discarded_bytes: ByteLen::new(PAGE),
                },
                ProducerDiscardRecord {
                    owner: qry_b,
                    reason: ProducerDiscardReason::SessionShutdown,
                    discarded_bytes: ByteLen::new(PAGE),
                },
            ]
        );
        // Repeating recovery discard or exact unregister after clearing is an idempotent no-op.
        let repeat = ledger
            .discard_producer_owner_for_recovery(qry_b, ProducerDiscardReason::SessionShutdown);
        assert_eq!(repeat.discarded_bytes, ByteLen::ZERO);
        assert!(repeat.protection_batch.is_empty());
        assert_eq!(ledger.counters().recovery_producer_discards, 2);
        assert!(ledger.unregister_producer_owner(qry_b).unwrap().is_empty());
    }

    #[test]
    fn always_rewatch_never_promotes_and_learned_promotes_then_demotes() {
        let mut exact_ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let _ = exact_ledger
            .watch_write(test_buf_owner(0), GuestPAddr::new(0), ByteLen::new(PAGE))
            .unwrap();
        for frame in 1..=3 {
            exact_ledger
                .rearm_write_watch(GuestPAddr::new(0), ByteLen::new(PAGE))
                .unwrap();
            exact_ledger
                .record_guest_ram_write(
                    GuestPAddr::new(0),
                    ByteLen::new(32),
                    EmulatorWriteKind::CpuTrapWrite,
                    Some(FrameId::new(frame)),
                )
                .unwrap();
        }
        assert!(
            exact_ledger
                .advance_volatile_frame(&[PageIndex::ZERO], FrameId::new(4))
                .unwrap()
                .is_empty()
        );
        assert_eq!(exact_ledger.counters().volatile_promotions, 0);

        let cfg = PageRewatchConfig::learned(2, 2).unwrap();
        let mut ledger = PageLedger::new(4, HostPageSize::new(4096).unwrap(), cfg).unwrap();
        let _ = ledger
            .watch_write(test_buf_owner(0), GuestPAddr::new(0), ByteLen::new(PAGE))
            .unwrap();

        // Frame 1 then Frame 3 (gap) -> streak stays 1; Frame 4 (consecutive) -> promotes!
        for frame in [1_u64, 3, 4] {
            ledger
                .rearm_write_watch(GuestPAddr::new(0), ByteLen::new(PAGE))
                .unwrap();
            ledger
                .record_guest_ram_write(
                    GuestPAddr::new(0),
                    ByteLen::new(32),
                    EmulatorWriteKind::CpuTrapWrite,
                    Some(FrameId::new(frame)),
                )
                .unwrap();
        }
        let snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap.protection_state, PageProtectionState::Volatile);
        assert!(snap.requires_reread());
        assert_eq!(ledger.counters().volatile_promotions, 1);

        // Arming while Volatile keeps ReadWrite; writing frame 5 resets clean streak.
        assert!(
            ledger
                .rearm_write_watch(GuestPAddr::new(0), ByteLen::new(PAGE))
                .unwrap()
                .is_empty()
        );
        ledger
            .record_guest_ram_write(
                GuestPAddr::new(0),
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(5)),
            )
            .unwrap();
        assert!(
            ledger
                .advance_volatile_frame(&[PageIndex::ZERO], FrameId::new(5))
                .unwrap()
                .is_empty()
        );
        assert!(
            ledger
                .advance_volatile_frame(&[PageIndex::ZERO], FrameId::new(6))
                .unwrap()
                .is_empty()
        );
        let demoted = ledger
            .advance_volatile_frame(&[PageIndex::ZERO], FrameId::new(7))
            .unwrap();
        assert_eq!(demoted.transitions()[0].access, HostPageAccess::ReadOnly);
        assert_eq!(ledger.counters().volatile_demotions, 1);
    }

    #[test]
    fn gpu_producer_clears_volatile_immediately() {
        let cfg = PageRewatchConfig::learned(1, 2).unwrap();
        let mut ledger = PageLedger::new(4, HostPageSize::new(4096).unwrap(), cfg).unwrap();

        ledger
            .watch_write(test_buf_owner(0), GuestPAddr::new(0), ByteLen::new(PAGE))
            .unwrap();
        ledger
            .record_guest_ram_write(
                GuestPAddr::new(0),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(1)),
            )
            .unwrap();
        assert!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .requires_reread()
        );

        let (_tok, batch) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_eq!(batch.transitions()[0].access, HostPageAccess::NoAccess);
        assert!(
            !ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .requires_reread()
        );
    }

    #[test]
    fn all_write_kinds_and_mapping_changes_update_separated_epochs() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        let kinds = [
            EmulatorWriteKind::CpuTrapWrite,
            EmulatorWriteKind::HleServiceWrite,
            EmulatorWriteKind::QueryReport,
            EmulatorWriteKind::SemaphoreRelease,
            EmulatorWriteKind::DmaWrite,
            EmulatorWriteKind::InlineToMemory,
            EmulatorWriteKind::ReadbackLanding,
            EmulatorWriteKind::KernelZeroOnMap,
            EmulatorWriteKind::KernelFreeOrUnmap,
        ];
        for (idx, kind) in kinds.into_iter().enumerate() {
            ledger
                .record_guest_ram_write(GuestPAddr::new(0), ByteLen::new(8), kind, None)
                .unwrap();
            assert_eq!(
                ledger.page_snapshot(PageIndex::ZERO).unwrap().content_epoch,
                ContentEpoch::new((idx as u64) + 1)
            );
        }
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::new(9));

        // Writing a separate untouched page advances global epoch to 10 (not per-page 1).
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(8),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::new(10));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .content_epoch,
            ContentEpoch::new(10)
        );
        assert_eq!(
            ledger
                .max_content_epoch_in_range(GuestPAddr::ZERO, ByteLen::new(2 * PAGE))
                .unwrap(),
            ContentEpoch::new(9)
        );
        assert_eq!(
            ledger
                .max_content_epoch_in_range(GuestPAddr::new(PAGE), ByteLen::new(2 * PAGE))
                .unwrap(),
            ContentEpoch::new(10)
        );
        assert_eq!(
            ledger
                .max_content_epoch_in_range(GuestPAddr::ZERO, ByteLen::ZERO)
                .unwrap_err(),
            PageLedgerError::EmptyRange
        );

        ledger
            .record_mapping_change(
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                MappingEpoch::new(9),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .mapping_epoch,
            MappingEpoch::new(9)
        );
    }

    #[test]
    fn range_validation_and_refcount_overflow_guards_fail_atomically() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        assert_eq!(
            ledger
                .register_live_resource(GuestPAddr::new(0), ByteLen::ZERO, ResourceDomain::Buffer)
                .unwrap_err(),
            PageLedgerError::EmptyRange
        );
        assert_eq!(
            ledger
                .record_mapping_change(
                    GuestPAddr::new(u64::MAX - 8),
                    ByteLen::new(16),
                    MappingEpoch::new(1),
                )
                .unwrap_err(),
            PageLedgerError::RangeOverflow {
                paddr: GuestPAddr::new(u64::MAX - 8),
                len: ByteLen::new(16),
            }
        );
        assert_eq!(
            ledger
                .begin_landing(test_buf_prod(0), &[PageIndex::new(2)], GpuFenceSeq::new(1))
                .unwrap_err(),
            PageLedgerError::NotProducerPage {
                page: PageIndex::new(2),
            }
        );

        ledger.set_refcounts_for_test(PageIndex::new(2), u32::MAX, u32::MAX, u32::MAX, u32::MAX);
        assert_eq!(
            ledger
                .register_live_resource(
                    GuestPAddr::new(2 * PAGE),
                    ByteLen::new(PAGE),
                    ResourceDomain::Buffer,
                )
                .unwrap_err(),
            PageLedgerError::RefCountOverflow {
                page: PageIndex::new(2),
            }
        );
        assert_eq!(
            ledger
                .watch_write(
                    test_img_owner(0),
                    GuestPAddr::new(2 * PAGE),
                    ByteLen::new(PAGE),
                )
                .unwrap_err(),
            PageLedgerError::RefCountOverflow {
                page: PageIndex::new(2),
            }
        );
    }

    #[test]
    fn epoch_exhaustion_and_error_formatting_do_not_panic() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        ledger.set_content_epoch_for_test(ContentEpoch::new(u64::MAX));
        assert_eq!(
            ledger
                .record_guest_ram_write(
                    GuestPAddr::new(3 * PAGE),
                    ByteLen::new(4),
                    EmulatorWriteKind::CpuTrapWrite,
                    None,
                )
                .unwrap_err(),
            PageLedgerError::EpochExhausted
        );

        ledger.set_next_arm_gen_for_test(u64::MAX);
        assert_eq!(
            ledger
                .mark_gpu_producer(
                    test_buf_prod(0),
                    GuestPAddr::new(3 * PAGE),
                    ByteLen::new(PAGE),
                    WorkSeq::new(1),
                    GpuFenceSeq::new(1),
                )
                .unwrap_err(),
            PageLedgerError::EpochExhausted
        );

        let errors = [
            PageLedgerError::ZeroTotalPages,
            PageLedgerError::InvalidRewatchThreshold,
            PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(4),
                total_pages: 4,
            },
            PageLedgerError::RangeOverflow {
                paddr: GuestPAddr::new(u64::MAX),
                len: ByteLen::new(8),
            },
            PageLedgerError::EmptyRange,
            PageLedgerError::RefCountOverflow {
                page: PageIndex::ZERO,
            },
            PageLedgerError::RefCountUnderflow {
                page: PageIndex::ZERO,
            },
            PageLedgerError::EpochExhausted,
            PageLedgerError::NotProducerPage {
                page: PageIndex::ZERO,
            },
        ];
        for err in errors {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn snapshot_has_any_watch_and_has_live_resources_isolate_domains() {
        let host_16k = HostPageSize::new(16_384).unwrap();
        let mut ledger = PageLedger::new(8, host_16k, PageRewatchConfig::Always).unwrap();

        let p0 = PageIndex::ZERO;
        let p1 = PageIndex::new(1);
        assert!(!ledger.page_snapshot(p0).unwrap().has_any_watch());
        let _ = ledger
            .watch_write(test_buf_owner(0), GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let _ = ledger
            .watch_write(test_img_owner(0), GuestPAddr::new(PAGE), ByteLen::new(PAGE))
            .unwrap();
        assert!(ledger.page_snapshot(p0).unwrap().has_any_watch());
        assert!(ledger.page_snapshot(p1).unwrap().has_any_watch());
        let _ = ledger.unwatch_write(test_buf_owner(0));
        assert!(!ledger.page_snapshot(p0).unwrap().has_any_watch());

        assert!(!ledger.page_snapshot(p0).unwrap().has_live_resources());
        ledger
            .register_live_resource(GuestPAddr::ZERO, ByteLen::new(PAGE), ResourceDomain::Buffer)
            .unwrap();
        ledger
            .register_live_resource(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Image,
            )
            .unwrap();
        assert!(ledger.page_snapshot(p0).unwrap().has_live_resources());
        assert!(ledger.page_snapshot(p1).unwrap().has_live_resources());
        ledger
            .unregister_live_resource(GuestPAddr::ZERO, ByteLen::new(PAGE), ResourceDomain::Buffer)
            .unwrap();
        assert!(!ledger.page_snapshot(p0).unwrap().has_live_resources());
    }

    #[test]
    fn max_producer_ordering_and_host_alignment_handle_asymmetric_inputs() {
        let host_16k = HostPageSize::new(16_384).unwrap();
        let mut ledger = PageLedger::new(8, host_16k, PageRewatchConfig::Always).unwrap();

        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(50),
                GpuFenceSeq::new(20),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let prod_snap = ledger.page_snapshot(PageIndex::new(2)).unwrap();
        assert_eq!(prod_snap.max_producer_work_seq(), Some(WorkSeq::new(50)));
        assert_eq!(
            prod_snap.max_producer_fence_seq(),
            Some(GpuFenceSeq::new(20))
        );

        assert_eq!(
            ledger.check_host_page_alignment(GuestPAddr::new(16_384), ByteLen::new(PAGE)),
            HostMappingEligibility::SoftwareMmuFallback {
                host_page_size: host_16k,
            }
        );
        assert_eq!(
            ledger.check_host_page_alignment(GuestPAddr::new(PAGE), ByteLen::new(16_384)),
            HostMappingEligibility::SoftwareMmuFallback {
                host_page_size: host_16k,
            }
        );
    }

    #[test]
    fn volatile_streak_handles_gap_and_same_frame_rewrites() {
        let host_4k = HostPageSize::new(4096).unwrap();

        let mut gap_ledger =
            PageLedger::new(2, host_4k, PageRewatchConfig::learned(2, 2).unwrap()).unwrap();
        let _ = gap_ledger
            .watch_write(test_buf_owner(0), GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        for frame in [1_u64, 3] {
            let _ = gap_ledger
                .rearm_write_watch(GuestPAddr::ZERO, ByteLen::new(PAGE))
                .unwrap();
            let _ = gap_ledger
                .record_guest_ram_write(
                    GuestPAddr::ZERO,
                    ByteLen::new(16),
                    EmulatorWriteKind::CpuTrapWrite,
                    Some(FrameId::new(frame)),
                )
                .unwrap();
        }
        assert_eq!(
            gap_ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Quiet
        );
        assert_eq!(gap_ledger.counters().volatile_promotions, 0);

        let mut same_frame_ledger =
            PageLedger::new(2, host_4k, PageRewatchConfig::learned(3, 2).unwrap()).unwrap();
        let _ = same_frame_ledger
            .watch_write(test_buf_owner(0), GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        for frame in [1_u64, 2, 2] {
            let _ = same_frame_ledger
                .rearm_write_watch(GuestPAddr::ZERO, ByteLen::new(PAGE))
                .unwrap();
            let _ = same_frame_ledger
                .record_guest_ram_write(
                    GuestPAddr::ZERO,
                    ByteLen::new(16),
                    EmulatorWriteKind::CpuTrapWrite,
                    Some(FrameId::new(frame)),
                )
                .unwrap();
        }
        assert_eq!(
            same_frame_ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Quiet
        );
        assert_eq!(same_frame_ledger.counters().volatile_promotions, 0);
        let _ = same_frame_ledger
            .rearm_write_watch(GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let _ = same_frame_ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(3)),
            )
            .unwrap();
        assert_eq!(
            same_frame_ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Volatile
        );
        assert_eq!(same_frame_ledger.counters().volatile_promotions, 1);
    }

    #[test]
    fn volatile_post_demotion_resets_streaks_on_rearm() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut reset_ledger =
            PageLedger::new(2, host_4k, PageRewatchConfig::learned(2, 1).unwrap()).unwrap();
        let _ = reset_ledger
            .watch_write(test_buf_owner(0), GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        for frame in [1_u64, 2] {
            let _ = reset_ledger
                .rearm_write_watch(GuestPAddr::ZERO, ByteLen::new(PAGE))
                .unwrap();
            let _ = reset_ledger
                .record_guest_ram_write(
                    GuestPAddr::ZERO,
                    ByteLen::new(16),
                    EmulatorWriteKind::CpuTrapWrite,
                    Some(FrameId::new(frame)),
                )
                .unwrap();
        }
        assert_eq!(reset_ledger.counters().volatile_promotions, 1);

        let demoted = reset_ledger
            .advance_volatile_frame(&[PageIndex::ZERO], FrameId::new(3))
            .unwrap();
        assert_eq!(demoted.transitions()[0].access, HostPageAccess::ReadOnly);
        assert_eq!(reset_ledger.counters().volatile_demotions, 1);

        let _ = reset_ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(3)),
            )
            .unwrap();
        assert_eq!(
            reset_ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Quiet
        );
        assert_eq!(reset_ledger.counters().volatile_promotions, 1);
    }

    #[test]
    fn disarm_and_unregister_restore_producer_state_when_sibling_remains_after_landing() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();

        let buf_owner = test_buf_prod(0);
        let img_owner = test_img_prod(0);
        let (buf_tokens, _) = ledger
            .mark_gpu_producer(
                buf_owner,
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                img_owner,
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(11),
                GpuFenceSeq::new(3),
            )
            .unwrap();

        let _ = ledger
            .begin_landing(
                buf_owner,
                &[PageIndex::ZERO, PageIndex::new(1)],
                GpuFenceSeq::new(2),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(2))
        );

        let disarm_p0 = ledger
            .disarm_gpu_producer(buf_tokens[0], WorkSeq::new(10), buf_tokens[0].fence_seq)
            .unwrap();
        assert!(matches!(
            disarm_p0,
            DisarmOutcome::Disarmed {
                page_still_producer: true,
                ..
            }
        ));
        let snap0 = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap0.protection_state, PageProtectionState::Producer);
        assert_eq!(snap0.visibility, VisibilityState::DeviceDirty);

        let _ = ledger.discard_producer_owner_for_recovery(
            buf_owner,
            ProducerDiscardReason::PolicyEvictionRecovery,
        );
        let snap1 = ledger.page_snapshot(PageIndex::new(1)).unwrap();
        assert_eq!(snap1.protection_state, PageProtectionState::Producer);
        assert_eq!(snap1.visibility, VisibilityState::DeviceDirty);
    }

    #[test]
    fn mapping_epoch_stays_monotonic_and_volatile_frame_deduplicates_pages() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger =
            PageLedger::new(2, host_4k, PageRewatchConfig::learned(1, 2).unwrap()).unwrap();

        ledger
            .record_mapping_change(GuestPAddr::ZERO, ByteLen::new(PAGE), MappingEpoch::new(9))
            .unwrap();
        ledger
            .record_mapping_change(GuestPAddr::ZERO, ByteLen::new(PAGE), MappingEpoch::new(4))
            .unwrap();
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().mapping_epoch,
            MappingEpoch::new(9)
        );

        let _ = ledger
            .watch_write(test_buf_owner(0), GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(32),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(1)),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Volatile
        );

        // Passing the same page twice in one frame must count only 1 quiet frame (< Q=2).
        let first_dup = ledger
            .advance_volatile_frame(&[PageIndex::ZERO, PageIndex::ZERO], FrameId::new(2))
            .unwrap();
        assert!(first_dup.is_empty());
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Volatile
        );
        assert_eq!(ledger.counters().volatile_demotions, 0);

        let second = ledger
            .advance_volatile_frame(&[PageIndex::ZERO], FrameId::new(3))
            .unwrap();
        assert_eq!(second.transitions()[0].access, HostPageAccess::ReadOnly);
        assert_eq!(ledger.counters().volatile_demotions, 1);
    }

    #[test]
    fn watch_write_is_idempotent_and_rearm_does_not_leak_watch_counts() {
        let mut ledger = PageLedger::new(
            8,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_owner(7);

        // Re-arming an unwatched page must not allocate chunks or arm protection.
        let unwatched_rearm = ledger
            .rearm_write_watch(GuestPAddr::new(5 * PAGE), ByteLen::new(PAGE))
            .unwrap();
        assert!(unwatched_rearm.is_empty());
        assert_eq!(ledger.allocated_chunks(), 0);
        assert_eq!(
            ledger.host_page_access(HostPageIndex::new(5)),
            HostPageAccess::ReadWrite
        );

        let first_watch = ledger
            .watch_write(owner, GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(first_watch.transitions().len(), 1);
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            1
        );

        // 3 CPU write + rearm cycles plus redundant watch_write calls must never leak refcounts.
        for _ in 0..3 {
            let _ = ledger
                .record_guest_ram_write(
                    GuestPAddr::ZERO,
                    ByteLen::new(16),
                    EmulatorWriteKind::CpuTrapWrite,
                    None,
                )
                .unwrap();
            assert_eq!(
                ledger.host_page_access(HostPageIndex::ZERO),
                HostPageAccess::ReadWrite
            );
            let rearmed = ledger
                .rearm_write_watch(GuestPAddr::ZERO, ByteLen::new(PAGE))
                .unwrap();
            assert_eq!(rearmed.transitions()[0].access, HostPageAccess::ReadOnly);
            let dup = ledger
                .watch_write(owner, GuestPAddr::ZERO, ByteLen::new(PAGE))
                .unwrap();
            assert!(dup.is_empty());
        }
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            1
        );

        // Resizing/moving the same owner drops vacated pages and updates new pages cleanly.
        let moved = ledger
            .watch_write(owner, GuestPAddr::new(PAGE), ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            0
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .watch_buffers,
            1
        );
        assert_eq!(moved.transitions().len(), 2);

        // Single unwatch clears watch count and restores Untracked/ReadWrite; 2nd is a no-op.
        let cleared = ledger.unwatch_write(owner);
        assert_eq!(cleared.transitions()[0].access, HostPageAccess::ReadWrite);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .watch_buffers,
            0
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::new(1)),
            HostPageAccess::ReadWrite
        );
        assert!(ledger.unwatch_write(owner).is_empty());
    }

    #[test]
    fn same_domain_different_owners_disarm_keeps_sibling_producer_and_unregisters_cleanly() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let buf_a = test_buf_prod(1);
        let buf_b = test_buf_prod(2);

        let _ = ledger
            .mark_gpu_producer(
                buf_a,
                GuestPAddr::ZERO,
                ByteLen::new(0x800),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (b_tokens, _) = ledger
            .mark_gpu_producer(
                buf_b,
                GuestPAddr::new(0x800),
                ByteLen::new(0x800),
                WorkSeq::new(7),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let snap_both = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap_both.buffer_producer.active_count, 2);
        assert_eq!(snap_both.max_producer_work_seq(), Some(WorkSeq::new(7)));

        let b_disarm = ledger
            .disarm_gpu_producer(b_tokens[0], WorkSeq::new(7), b_tokens[0].fence_seq)
            .unwrap();
        assert_eq!(
            b_disarm,
            DisarmOutcome::Disarmed {
                page_still_producer: true,
                protection_batch: ProtectionBatch::default(),
            }
        );
        let snap_after_b = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap_after_b.protection_state, PageProtectionState::Producer);
        assert_eq!(snap_after_b.buffer_producer.active_count, 1);
        assert_eq!(snap_after_b.max_producer_work_seq(), Some(WorkSeq::new(5)));
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::NoAccess
        );
        assert_eq!(
            ledger
                .owner_extents_on_page(PageIndex::ZERO, buf_a)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            ledger
                .owner_extents_on_page(PageIndex::ZERO, buf_b)
                .unwrap(),
            Vec::new()
        );

        assert_eq!(
            ledger.unregister_producer_owner(buf_a),
            Err(PageLedgerError::UnlandedProducerBytes {
                owner: buf_a,
                remaining_bytes: ByteLen::new(0x800),
            })
        );
        let cleared = ledger
            .discard_producer_owner_for_recovery(buf_a, ProducerDiscardReason::DeviceLostRecovery);
        assert_eq!(cleared.discarded_bytes, ByteLen::new(0x800));
        assert!(cleared.protection_batch.is_empty());
        ledger.assert_opens_as(PageIndex::ZERO, HostPageAccess::ReadWrite);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert!(ledger.unregister_producer_owner(buf_a).unwrap().is_empty());
    }

    #[test]
    fn same_owner_partial_overwrite_splits_extent_and_disarms_only_matching_gen() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(3);

        let (gen1_tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (gen2_tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x800),
                ByteLen::new(0x800),
                WorkSeq::new(7),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        assert_eq!(
            ledger
                .owner_extents_on_page(PageIndex::ZERO, owner)
                .unwrap(),
            vec![
                ProducerExtent {
                    owner,
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(0x800),
                    write_pos: WritePos::new(WorkSeq::new(5), 0),
                    fence_seq: GpuFenceSeq::new(1),
                    arm_gen: 1,
                },
                ProducerExtent {
                    owner,
                    paddr: GuestPAddr::new(0x800),
                    len: ByteLen::new(0x800),
                    write_pos: WritePos::new(WorkSeq::new(7), 0),
                    fence_seq: GpuFenceSeq::new(2),
                    arm_gen: 2,
                },
            ]
        );

        assert_eq!(
            ledger
                .disarm_gpu_producer(gen1_tokens[0], WorkSeq::new(5), gen1_tokens[0].fence_seq)
                .unwrap(),
            DisarmOutcome::Disarmed {
                page_still_producer: true,
                protection_batch: ProtectionBatch::default(),
            }
        );
        assert_eq!(
            ledger
                .owner_extents_on_page(PageIndex::ZERO, owner)
                .unwrap()
                .len(),
            1
        );
        assert_eq!(
            ledger
                .disarm_gpu_producer(gen1_tokens[0], WorkSeq::new(10), gen1_tokens[0].fence_seq)
                .unwrap(),
            DisarmOutcome::StaleSuperseded {
                current_arm_gen: 2,
                latest_work_seq: WorkSeq::new(7),
            }
        );
        let done = ledger
            .disarm_gpu_producer(gen2_tokens[0], WorkSeq::new(7), gen2_tokens[0].fence_seq)
            .unwrap();
        assert!(matches!(
            done,
            DisarmOutcome::Disarmed {
                page_still_producer: false,
                ..
            }
        ));
    }

    #[test]
    fn same_owner_middle_overwrite_splits_into_three_extents() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(4);

        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE.saturating_mul(3)),
                WorkSeq::new(10),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(4),
            )
            .unwrap();

        let p0 = ledger
            .owner_extents_on_page(PageIndex::ZERO, owner)
            .unwrap();
        assert_eq!(p0.len(), 1);
        assert_eq!(p0[0].paddr, GuestPAddr::ZERO);
        assert_eq!(p0[0].len, ByteLen::new(PAGE));
        assert_eq!(p0[0].work_seq(), WorkSeq::new(10));

        let p1 = ledger
            .owner_extents_on_page(PageIndex::new(1), owner)
            .unwrap();
        assert_eq!(p1.len(), 1);
        assert_eq!(p1[0].paddr, GuestPAddr::new(PAGE));
        assert_eq!(p1[0].len, ByteLen::new(PAGE));
        assert_eq!(p1[0].work_seq(), WorkSeq::new(20));

        let p2 = ledger
            .owner_extents_on_page(PageIndex::new(2), owner)
            .unwrap();
        assert_eq!(p2.len(), 1);
        assert_eq!(p2[0].paddr, GuestPAddr::new(PAGE.saturating_mul(2)));
        assert_eq!(p2[0].len, ByteLen::new(PAGE));
        assert_eq!(p2[0].work_seq(), WorkSeq::new(10));
    }

    #[test]
    fn landed_work_seq_and_unproduced_upload_ranges_track_byte_granularity() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        ledger
            .record_landed_work_seq(GuestPAddr::new(0x100), ByteLen::new(0x300), WorkSeq::new(5))
            .unwrap();
        ledger
            .record_landed_work_seq(GuestPAddr::new(0x600), ByteLen::new(0x200), WorkSeq::new(8))
            .unwrap();
        ledger
            .record_landed_work_seq(GuestPAddr::new(0x200), ByteLen::new(0x500), WorkSeq::new(7))
            .unwrap();
        // Lower seq inside already-higher slice must never downgrade the water mark.
        ledger
            .record_landed_work_seq(GuestPAddr::new(0x400), ByteLen::new(0x200), WorkSeq::new(3))
            .unwrap();

        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    WorkSeq::new(5),
                )
                .unwrap(),
            vec![(0x200, 0x800)]
        );
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    WorkSeq::new(7),
                )
                .unwrap(),
            vec![(0x600, 0x800)]
        );

        let buf_a = test_buf_prod(10);
        let img_b = test_img_prod(11);
        let _ = ledger
            .mark_gpu_producer(
                buf_a,
                GuestPAddr::new(0x100),
                ByteLen::new(0x200),
                WorkSeq::new(9),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                img_b,
                GuestPAddr::new(0x500),
                ByteLen::new(0x100),
                WorkSeq::new(11),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        assert_eq!(
            ledger
                .live_producer_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(0x800),
                    WorkSeq::new(9),
                )
                .unwrap(),
            vec![(0x500, 0x600)]
        );
        assert_eq!(
            ledger
                .plan_unproduced_upload_ranges(buf_a, GuestPAddr::ZERO, ByteLen::new(0x800))
                .unwrap(),
            vec![
                (GuestPAddr::ZERO, ByteLen::new(0x100)),
                (GuestPAddr::new(0x300), ByteLen::new(0x500)),
            ]
        );
        assert!(
            ledger
                .has_foreign_producer_in_range(buf_a, GuestPAddr::ZERO, ByteLen::new(0x800))
                .unwrap()
        );
    }

    #[test]
    fn a_new_extent_takes_only_the_bytes_that_it_has_from_the_others() {
        const LEN: u64 = 48;
        let extent = |paddr, len, work_seq| ProducerExtent {
            owner: test_buf_prod(3),
            paddr: GuestPAddr::new(paddr),
            len: ByteLen::new(len),
            write_pos: WritePos::new(WorkSeq::new(work_seq), 0),
            fence_seq: GpuFenceSeq::new(work_seq),
            arm_gen: work_seq,
        };
        // Any numbers do, as long as they are the same each time.
        let mut state = 7_u64;
        let mut roll = |below: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) % below
        };
        let mut extents = Vec::new();
        let mut by_byte = [0_u64; 48];
        for work_seq in 1..4_000 {
            if roll(40) == 0 {
                extents.clear();
                by_byte.fill(0);
            }
            let start = roll(LEN);
            let len = 1 + roll((LEN - start).min(9));
            put_extent(&mut extents, extent(start, len, work_seq));
            for byte in start..start + len {
                by_byte[usize::try_from(byte).unwrap()] = work_seq;
            }
            assert!(extents.is_sorted_by(|a, b| a.end_paddr() <= b.paddr.get()));
            assert!(extents.iter().all(|ext| ext.len.get() > 0));
            let mut there = [0_u64; 48];
            for ext in &extents {
                for byte in ext.paddr.get()..ext.end_paddr() {
                    there[usize::try_from(byte).unwrap()] = ext.arm_gen;
                }
            }
            assert_eq!(there, by_byte);

            let from = roll(LEN);
            let to = from + 1 + roll(LEN - from);
            let asked = &by_byte[usize::try_from(from).unwrap()..usize::try_from(to).unwrap()];
            let mut found: Vec<u64> = (asked.iter().copied()).filter(|&seq| seq > 0).collect();
            found.dedup();
            let on: Vec<u64> = (extents_on(&extents, from, to).iter())
                .map(|ext| ext.arm_gen)
                .collect();
            assert_eq!(on, found);
            assert_eq!(
                extent_slice_covers_range(&extents, from, to),
                asked.iter().all(|&seq| seq > 0)
            );
        }
    }

    #[test]
    fn subtract_extent_range_preserves_gapped_and_exact_edge_extents() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let owner1 = test_buf_prod(21);
        let _ = ledger
            .mark_gpu_producer(
                owner1,
                GuestPAddr::ZERO,
                ByteLen::new(0x400),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner1,
                GuestPAddr::new(0xC00),
                ByteLen::new(0x400),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner1,
                GuestPAddr::new(0x600),
                ByteLen::new(0x200),
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let exts1 = ledger
            .owner_extents_on_page(PageIndex::ZERO, owner1)
            .unwrap();
        assert_eq!(exts1.len(), 3);
        assert_eq!(
            (exts1[0].paddr, exts1[0].len, exts1[0].work_seq()),
            (GuestPAddr::ZERO, ByteLen::new(0x400), WorkSeq::new(10))
        );
        assert_eq!(
            (exts1[1].paddr, exts1[1].len, exts1[1].work_seq()),
            (
                GuestPAddr::new(0x600),
                ByteLen::new(0x200),
                WorkSeq::new(20)
            )
        );
        assert_eq!(
            (exts1[2].paddr, exts1[2].len, exts1[2].work_seq()),
            (
                GuestPAddr::new(0xC00),
                ByteLen::new(0x400),
                WorkSeq::new(10)
            )
        );
    }

    #[test]
    fn subtract_extent_range_exact_left_and_right_edges() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let owner2 = test_buf_prod(22);
        let _ = ledger
            .mark_gpu_producer(
                owner2,
                GuestPAddr::new(0x400),
                ByteLen::new(0x800),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner2,
                GuestPAddr::new(0x400),
                ByteLen::new(0x400),
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let exts2 = ledger
            .owner_extents_on_page(PageIndex::ZERO, owner2)
            .unwrap();
        assert_eq!(exts2.len(), 2);
        assert_eq!(
            (exts2[0].paddr, exts2[0].len),
            (GuestPAddr::new(0x400), ByteLen::new(0x400))
        );
        assert_eq!(
            (exts2[1].paddr, exts2[1].len),
            (GuestPAddr::new(0x800), ByteLen::new(0x400))
        );

        let owner3 = test_buf_prod(23);
        let _ = ledger
            .mark_gpu_producer(
                owner3,
                GuestPAddr::new(0x400),
                ByteLen::new(0x800),
                WorkSeq::new(30),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner3,
                GuestPAddr::new(0x800),
                ByteLen::new(0x400),
                WorkSeq::new(40),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let exts3 = ledger
            .owner_extents_on_page(PageIndex::ZERO, owner3)
            .unwrap();
        assert_eq!(exts3.len(), 2);
        assert_eq!(
            (exts3[0].paddr, exts3[0].len),
            (GuestPAddr::new(0x400), ByteLen::new(0x400))
        );
        assert_eq!(
            (exts3[1].paddr, exts3[1].len),
            (GuestPAddr::new(0x800), ByteLen::new(0x400))
        );
    }

    #[test]
    fn same_owner_disarm_only_removes_matching_arm_gen_on_page() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(24);
        let (t1, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(0x800),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x800),
                ByteLen::new(0x800),
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let outcome = ledger
            .disarm_gpu_producer(t1[0], WorkSeq::new(10), t1[0].fence_seq)
            .unwrap();
        assert!(matches!(
            outcome,
            DisarmOutcome::Disarmed {
                page_still_producer: true,
                ..
            }
        ));
        let remaining = ledger
            .owner_extents_on_page(PageIndex::ZERO, owner)
            .unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].paddr, GuestPAddr::new(0x800));
        assert_eq!(remaining[0].len, ByteLen::new(0x800));
        assert_eq!(remaining[0].work_seq(), WorkSeq::new(10));
    }

    #[test]
    fn same_owner_adjacent_pages_do_not_bleed_across_page_boundaries() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(25);
        // Arm the middle neighbor page first so `sync_page_producer_state` runs on Page 0 and
        // Page 2 while the higher-WorkSeq Page 1 extent is already live in `producer_extents`.
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(30),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        let (t2, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(PAGE.saturating_mul(2)),
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (t0, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .buffer_producer
                .latest_work_seq,
            WorkSeq::new(20)
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .buffer_producer
                .latest_work_seq,
            WorkSeq::new(10)
        );
        let p0 = ledger
            .owner_extents_on_page(PageIndex::ZERO, owner)
            .unwrap();
        assert_eq!(p0.len(), 1);
        assert_eq!(p0[0].paddr, GuestPAddr::ZERO);

        assert!(matches!(
            ledger.disarm_gpu_producer(t2[0], WorkSeq::new(10), t2[0].fence_seq),
            Ok(DisarmOutcome::Disarmed {
                page_still_producer: false,
                ..
            })
        ));
        assert_eq!(
            ledger.disarm_gpu_producer(t2[0], WorkSeq::new(10), t2[0].fence_seq),
            Ok(DisarmOutcome::NotActive)
        );
        assert!(matches!(
            ledger.disarm_gpu_producer(t0[0], WorkSeq::new(20), t0[0].fence_seq),
            Ok(DisarmOutcome::Disarmed {
                page_still_producer: false,
                ..
            })
        ));
        assert_eq!(
            ledger.disarm_gpu_producer(t0[0], WorkSeq::new(20), t0[0].fence_seq),
            Ok(DisarmOutcome::NotActive)
        );
    }

    #[test]
    fn landed_and_live_interval_queries_respect_exact_boundaries() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        ledger
            .record_landed_work_seq(GuestPAddr::new(0x600), ByteLen::new(0x200), WorkSeq::new(8))
            .unwrap();
        ledger
            .record_landed_work_seq(GuestPAddr::new(0x600), ByteLen::new(0x100), WorkSeq::new(3))
            .unwrap();
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    WorkSeq::new(7),
                )
                .unwrap(),
            vec![(0x600, 0x800)]
        );
        ledger
            .record_landed_work_seq(GuestPAddr::ZERO, ByteLen::new(0x200), WorkSeq::new(9))
            .unwrap();
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::new(0x200),
                    ByteLen::new(0x200),
                    WorkSeq::new(5),
                )
                .unwrap(),
            Vec::<(u64, u64)>::new()
        );

        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(30),
                GuestPAddr::ZERO,
                ByteLen::new(0x200),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(31),
                GuestPAddr::new(0x400),
                ByteLen::new(0x200),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(32),
                GuestPAddr::new(0x200),
                ByteLen::new(0x100),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(33),
                GuestPAddr::new(0x300),
                ByteLen::new(0x100),
                WorkSeq::new(3),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_eq!(
            ledger
                .live_producer_intervals_above(
                    GuestPAddr::new(0x200),
                    ByteLen::new(0x200),
                    WorkSeq::new(5),
                )
                .unwrap(),
            Vec::<(u64, u64)>::new()
        );
        assert_eq!(
            ledger
                .live_producer_intervals_above(
                    GuestPAddr::new(0x200),
                    ByteLen::new(0x200),
                    WorkSeq::new(4),
                )
                .unwrap(),
            vec![(0x200, 0x300)]
        );
    }

    #[test]
    fn plan_unproduced_upload_ranges_handles_flush_and_disjoint_edges() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut plan_ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(34);
        let foreign = test_buf_prod(35);
        let _ = plan_ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x100),
                ByteLen::new(0x200),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = plan_ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x500),
                ByteLen::new(0x100),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_eq!(
            plan_ledger
                .plan_unproduced_upload_ranges(owner, GuestPAddr::new(0x100), ByteLen::new(0x500))
                .unwrap(),
            vec![(GuestPAddr::new(0x300), ByteLen::new(0x200))]
        );
        assert_eq!(
            plan_ledger
                .plan_unproduced_upload_ranges(owner, GuestPAddr::new(0x300), ByteLen::new(0x100))
                .unwrap(),
            vec![(GuestPAddr::new(0x300), ByteLen::new(0x100))]
        );
        assert!(
            !plan_ledger
                .has_foreign_producer_in_range(owner, GuestPAddr::ZERO, ByteLen::new(PAGE))
                .unwrap()
        );
        assert_eq!(
            plan_ledger
                .plan_unproduced_upload_ranges(foreign, GuestPAddr::new(0x100), ByteLen::new(0x500))
                .unwrap(),
            vec![(GuestPAddr::new(0x100), ByteLen::new(0x500))]
        );
        assert!(
            plan_ledger
                .has_foreign_producer_in_range(foreign, GuestPAddr::new(0x200), ByteLen::new(0x100))
                .unwrap()
        );
        assert!(
            !plan_ledger
                .has_foreign_producer_in_range(foreign, GuestPAddr::new(0x300), ByteLen::new(0x200))
                .unwrap()
        );
        assert!(
            !plan_ledger
                .has_foreign_producer_in_range(foreign, GuestPAddr::ZERO, ByteLen::new(0x100))
                .unwrap()
        );
        assert!(
            !plan_ledger
                .has_foreign_producer_in_range(foreign, GuestPAddr::new(0x600), ByteLen::new(0x200))
                .unwrap()
        );
    }

    #[test]
    fn watch_write_recompute_pair_covers_overlap_equal_and_gapped_host_pages() {
        let host_16k = HostPageSize::new(16_384).unwrap();
        let mut ledger_16k = PageLedger::new(8, host_16k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_owner(40);
        let _ = ledger_16k
            .watch_write(owner, GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let same_host = ledger_16k
            .watch_write(owner, GuestPAddr::new(PAGE), ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(same_host.transitions(), []);
        assert_eq!(same_host.skipped_noop_host_pages(), 1);

        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger_4k = PageLedger::new(6, host_4k, PageRewatchConfig::Always).unwrap();
        let _ = ledger_4k
            .watch_write(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE.saturating_mul(3)),
            )
            .unwrap();
        let overlapping = ledger_4k
            .watch_write(
                owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE.saturating_mul(3)),
            )
            .unwrap();
        assert_eq!(overlapping.skipped_noop_host_pages(), 2);
        assert_eq!(overlapping.transitions().len(), 2);

        let mut gapped_ledger = PageLedger::new(6, host_4k, PageRewatchConfig::Always).unwrap();
        let _ = gapped_ledger
            .watch_write(owner, GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let gapped = gapped_ledger
            .watch_write(
                owner,
                GuestPAddr::new(PAGE.saturating_mul(3)),
                ByteLen::new(PAGE),
            )
            .unwrap();
        assert_eq!(gapped.skipped_noop_host_pages(), 0);
        assert_eq!(gapped.transitions().len(), 2);
    }

    #[test]
    fn shared_content_epoch_clock_orders_external_writers_and_exhausts_at_max() {
        let clock = ContentEpochClock::default();
        assert_eq!(clock.current(), ContentEpoch::ZERO);
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::with_content_epoch_clock(
            4,
            host_4k,
            PageRewatchConfig::Always,
            clock.clone(),
        )
        .unwrap();

        let ext_epoch = clock.advance().unwrap();
        assert_eq!(ext_epoch, ContentEpoch::new(1));
        assert_eq!(ledger.content_epoch_clock().current(), ContentEpoch::new(1));
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::new(1));

        let outcome = ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert!(matches!(
            outcome,
            CpuWriteOutcome::Applied {
                latest_content_epoch,
                ..
            } if latest_content_epoch == ContentEpoch::new(2)
        ));
        assert_eq!(clock.current(), ContentEpoch::new(2));

        clock.set_for_test(ContentEpoch::new(u64::MAX));
        assert_eq!(
            clock.advance().unwrap_err(),
            PageLedgerError::EpochExhausted
        );
        assert_eq!(
            ledger
                .record_guest_ram_write(
                    GuestPAddr::ZERO,
                    ByteLen::new(16),
                    EmulatorWriteKind::CpuTrapWrite,
                    None,
                )
                .unwrap_err(),
            PageLedgerError::EpochExhausted
        );
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::new(u64::MAX));
    }

    #[test]
    fn watch_write_ranges_handles_multirange_overlap_and_resize() {
        let host_16k = HostPageSize::new(16_384).unwrap();
        let mut ledger = PageLedger::new(8, host_16k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_owner(91);

        assert_eq!(
            ledger.watch_write_ranges(owner, &[]).unwrap_err(),
            PageLedgerError::EmptyRange
        );

        let initial = ledger
            .watch_write_ranges(
                owner,
                &[
                    (GuestPAddr::new(2 * PAGE), ByteLen::new(PAGE)),
                    (GuestPAddr::ZERO, ByteLen::new(PAGE)),
                    (GuestPAddr::new(PAGE / 2), ByteLen::new(PAGE)),
                ],
            )
            .unwrap();
        assert_eq!(initial.transitions().len(), 1);
        assert_eq!(initial.transitions()[0].access, HostPageAccess::ReadOnly);
        for p in 0..3 {
            assert_eq!(
                ledger
                    .page_snapshot(PageIndex::new(p))
                    .unwrap()
                    .watch_buffers,
                1
            );
        }

        let shifted = ledger
            .watch_write_ranges(
                owner,
                &[
                    (GuestPAddr::ZERO, ByteLen::new(PAGE)),
                    (GuestPAddr::new(4 * PAGE), ByteLen::new(PAGE)),
                ],
            )
            .unwrap();
        assert_eq!(shifted.skipped_noop_host_pages(), 1);
        assert_eq!(
            shifted.transitions(),
            &[ProtectionTransition {
                start_host_page: HostPageIndex::new(1),
                host_page_count: 1,
                access: HostPageAccess::ReadOnly,
            }]
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .watch_buffers,
            0
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(4))
                .unwrap()
                .watch_buffers,
            1
        );

        let moved_off_hp0 = ledger
            .watch_write_ranges(owner, &[(GuestPAddr::new(4 * PAGE), ByteLen::new(PAGE))])
            .unwrap();
        assert_eq!(
            moved_off_hp0.transitions(),
            &[ProtectionTransition {
                start_host_page: HostPageIndex::ZERO,
                host_page_count: 1,
                access: HostPageAccess::ReadWrite,
            }]
        );
    }

    #[test]
    fn watch_write_ranges_enforces_overflow_and_unwatch() {
        let host_16k = HostPageSize::new(16_384).unwrap();
        let mut ledger = PageLedger::new(8, host_16k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_owner(91);
        let _ = ledger
            .watch_write_ranges(owner, &[(GuestPAddr::new(4 * PAGE), ByteLen::new(PAGE))])
            .unwrap();

        ledger.set_refcounts_for_test(PageIndex::new(5), 0, 0, u32::MAX, 0);
        assert_eq!(
            ledger
                .watch_write_ranges(
                    test_buf_owner(92),
                    &[
                        (GuestPAddr::ZERO, ByteLen::new(PAGE)),
                        (GuestPAddr::new(5 * PAGE), ByteLen::new(PAGE)),
                    ],
                )
                .unwrap_err(),
            PageLedgerError::RefCountOverflow {
                page: PageIndex::new(5),
            }
        );
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            0
        );

        let cleared = ledger.unwatch_write(owner);
        assert_eq!(
            cleared.transitions(),
            &[ProtectionTransition {
                start_host_page: HostPageIndex::new(1),
                host_page_count: 1,
                access: HostPageAccess::ReadWrite,
            }]
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(4))
                .unwrap()
                .watch_buffers,
            0
        );
        assert!(ledger.unwatch_write(owner).is_empty());
    }

    #[test]
    fn watch_write_span_arms_mapped_segments_and_rejects_unmapped_only_span() {
        use crate::address_space::{GmmuAddressSpace, MappingEpochClock};

        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(8, host_4k, PageRewatchConfig::Always).unwrap();
        let mut gmmu = GmmuAddressSpace::new(
            AddressSpaceHandle::from_raw_parts(0, 1).unwrap(),
            MappingEpochClock::new(),
        );
        gmmu.map(GpuVAddr::new(0x1000), GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        gmmu.map(
            GpuVAddr::new(0x4000),
            GuestPAddr::new(3 * PAGE),
            ByteLen::new(PAGE),
        )
        .unwrap();

        let sparse_span = gmmu
            .validate_span(GpuVAddr::new(0x1000), ByteLen::new(4 * PAGE))
            .unwrap();
        let batch = ledger
            .watch_write_span(test_img_owner(93), &gmmu, &sparse_span)
            .unwrap();
        assert_eq!(batch.transitions().len(), 2);
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_images,
            1
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .watch_images,
            0
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(3))
                .unwrap()
                .watch_images,
            1
        );

        let unmapped_span = gmmu
            .validate_span(GpuVAddr::new(0x8000), ByteLen::new(PAGE))
            .unwrap();
        assert_eq!(
            ledger
                .watch_write_span(test_img_owner(94), &gmmu, &unmapped_span)
                .unwrap_err(),
            PageLedgerError::EmptyRange
        );
    }

    #[test]
    fn concurrent_owner_landings_track_max_fence_and_clear_per_owner() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner_a = test_buf_prod(100);
        let owner_b = test_img_prod(100);

        let (tok_a, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let (tok_b, _) = ledger
            .mark_gpu_producer(
                owner_b,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(15),
                GpuFenceSeq::new(5),
            )
            .unwrap();

        assert_eq!(
            ledger
                .begin_landing(test_qry_prod(0), &[PageIndex::ZERO], GpuFenceSeq::new(9))
                .unwrap_err(),
            PageLedgerError::NotProducerPage {
                page: PageIndex::ZERO,
            }
        );
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));

        let _ = ledger
            .begin_landing(owner_a, &[PageIndex::ZERO], GpuFenceSeq::new(2))
            .unwrap();
        assert_eq!(
            ledger
                .record_guest_ram_write(
                    GuestPAddr::ZERO,
                    ByteLen::new(8),
                    EmulatorWriteKind::CpuTrapWrite,
                    None,
                )
                .unwrap(),
            CpuWriteOutcome::BlockedByProducer {
                page: PageIndex::ZERO,
                fence_seq: GpuFenceSeq::new(5),
                work_seq: WorkSeq::new(15),
            }
        );

        let _ = ledger
            .begin_landing(owner_a, &[PageIndex::ZERO], GpuFenceSeq::new(4))
            .unwrap();
        let _ = ledger
            .begin_landing(owner_b, &[PageIndex::ZERO], GpuFenceSeq::new(8))
            .unwrap();
        let _ = ledger
            .disarm_gpu_producer(tok_a[0], WorkSeq::new(10), tok_a[0].fence_seq)
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(8))
        );
        let _ = ledger
            .disarm_gpu_producer(tok_b[0], WorkSeq::new(15), tok_b[0].fence_seq)
            .unwrap();
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
    }

    #[test]
    fn owner_landing_fence_cleanup_and_effective_wait_fence_are_exact() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .effective_wait_fence_seq(),
            None
        );

        let owner = test_img_prod(102);
        let (tok_5, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(0x400),
                WorkSeq::new(11),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let (tok_8, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x400),
                ByteLen::new(0x400),
                WorkSeq::new(12),
                GpuFenceSeq::new(8),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x800),
                ByteLen::new(0x800),
                WorkSeq::new(15),
                GpuFenceSeq::new(12),
            )
            .unwrap();

        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .effective_wait_fence_seq(),
            Some(GpuFenceSeq::new(12))
        );

        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(8))
            .unwrap();
        let _ = ledger
            .disarm_gpu_producer(tok_5[0], WorkSeq::new(11), tok_5[0].fence_seq)
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(8))
        );

        let _ = ledger
            .disarm_gpu_producer(tok_8[0], WorkSeq::new(12), tok_8[0].fence_seq)
            .unwrap();
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        let synthetic = PageSnapshot {
            protection_state: PageProtectionState::Landing(GpuFenceSeq::new(7)),
            visibility: VisibilityState::ReadbackInFlight(GpuFenceSeq::new(7)),
            content_epoch: ContentEpoch::ZERO,
            mapping_epoch: MappingEpoch::ZERO,
            live_buffers: 0,
            live_images: 0,
            watch_buffers: 0,
            watch_images: 0,
            buffer_producer: ProducerSlotSnapshot::default(),
            image_producer: ProducerSlotSnapshot::default(),
            query_producer: ProducerSlotSnapshot::default(),
            producers_in_ram: false,
            left_closed: false,
        };
        assert_eq!(
            synthetic.effective_wait_fence_seq(),
            Some(GpuFenceSeq::new(7))
        );
    }

    #[test]
    fn read_trap_mode_verify_enforces_no_access_across_live_resources_and_chunks() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2048, host_4k, PageRewatchConfig::Always).unwrap();
        assert_eq!(ledger.read_trap_mode(), ReadTrapMode::Owner);

        let owner_reg = ledger
            .register_live_resource(GuestPAddr::ZERO, ByteLen::new(PAGE), ResourceDomain::Buffer)
            .unwrap();
        assert!(owner_reg.is_empty());
        assert_eq!(owner_reg.skipped_noop_host_pages(), 0);
        let _ = ledger
            .register_live_resource(
                GuestPAddr::new(1024 * PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Image,
            )
            .unwrap();
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );

        let to_verify = ledger.set_read_trap_mode(ReadTrapMode::Verify);
        assert_eq!(ledger.read_trap_mode(), ReadTrapMode::Verify);
        assert_eq!(
            to_verify.transitions(),
            &[
                ProtectionTransition {
                    start_host_page: HostPageIndex::ZERO,
                    host_page_count: 1,
                    access: HostPageAccess::NoAccess,
                },
                ProtectionTransition {
                    start_host_page: HostPageIndex::new(1024),
                    host_page_count: 1,
                    access: HostPageAccess::NoAccess,
                },
            ]
        );
        let dup_verify = ledger.set_read_trap_mode(ReadTrapMode::Verify);
        assert!(dup_verify.is_empty());
        assert_eq!(dup_verify.skipped_noop_host_pages(), 0);

        let verify_reg = ledger
            .register_live_resource(
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Image,
            )
            .unwrap();
        assert_eq!(verify_reg.transitions().len(), 1);
        assert_eq!(verify_reg.transitions()[0].access, HostPageAccess::NoAccess);
        let verify_unreg = ledger
            .unregister_live_resource(
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
                ResourceDomain::Image,
            )
            .unwrap();
        assert_eq!(
            verify_unreg.transitions()[0].access,
            HostPageAccess::ReadWrite
        );

        let to_owner = ledger.set_read_trap_mode(ReadTrapMode::Owner);
        assert_eq!(to_owner.transitions().len(), 2);
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );
        let owner_unreg = ledger
            .unregister_live_resource(GuestPAddr::ZERO, ByteLen::new(PAGE), ResourceDomain::Buffer)
            .unwrap();
        assert!(owner_unreg.is_empty());
        assert_eq!(owner_unreg.skipped_noop_host_pages(), 0);
    }

    #[test]
    fn landed_work_seq_reverse_scan_and_aligned_overflow_are_exact() {
        let host_16k = HostPageSize::new(16_384).unwrap();
        let mut ledger = PageLedger::new(8, host_16k, PageRewatchConfig::Always).unwrap();
        ledger
            .record_landed_work_seq(GuestPAddr::ZERO, ByteLen::new(0x400), WorkSeq::new(10))
            .unwrap();
        ledger
            .record_landed_work_seq(
                GuestPAddr::new(0x400),
                ByteLen::new(0x400),
                WorkSeq::new(12),
            )
            .unwrap();
        ledger
            .record_landed_work_seq(
                GuestPAddr::new(0x800),
                ByteLen::new(0x400),
                WorkSeq::new(15),
            )
            .unwrap();

        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::new(0x400),
                    ByteLen::new(0x400),
                    WorkSeq::new(5),
                )
                .unwrap(),
            vec![(0x400, 0x800)]
        );
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::new(0x200),
                    ByteLen::new(0x800),
                    WorkSeq::new(10),
                )
                .unwrap(),
            vec![(0x400, 0xA00)]
        );
        assert!(!ledger.is_host_page_aligned(
            GuestPAddr::new(u64::MAX - 16_384 + 1),
            ByteLen::new(32_768),
        ));
        assert!(ledger.is_host_page_aligned(GuestPAddr::new(16_384), ByteLen::new(16_384)));
    }

    #[test]
    fn disarm_gpu_producer_ranges_and_landing_queries_enforce_byte_bounds() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(120);
        let (tok, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x600),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        assert_eq!(
            ledger
                .disarm_gpu_producer_ranges(tok[0], &[], WorkSeq::new(5), GpuFenceSeq::new(1))
                .unwrap(),
            DisarmOutcome::NotActive
        );
        assert_eq!(
            ledger
                .disarm_gpu_producer_ranges(
                    tok[0],
                    &[(GuestPAddr::new(PAGE), ByteLen::new(0x200))],
                    WorkSeq::new(5),
                    GpuFenceSeq::new(1),
                )
                .unwrap(),
            DisarmOutcome::NotActive
        );
        assert_eq!(
            ledger
                .disarm_gpu_producer_ranges(
                    tok[0],
                    &[(GuestPAddr::new(0x800), ByteLen::new(0x200))],
                    WorkSeq::new(5),
                    GpuFenceSeq::new(1),
                )
                .unwrap(),
            DisarmOutcome::NotActive
        );
        assert_eq!(
            ledger
                .disarm_gpu_producer_ranges(
                    tok[0],
                    &[(GuestPAddr::new(0x200), ByteLen::new(0x200))],
                    WorkSeq::new(4),
                    GpuFenceSeq::new(1),
                )
                .unwrap(),
            DisarmOutcome::StaleSuperseded {
                current_arm_gen: tok[0].arm_gen,
                latest_work_seq: WorkSeq::new(5),
            }
        );
    }

    #[test]
    fn partial_and_superseded_readback_clears_completed_landing_but_preserves_newer_landing() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(122);

        // Producer armed across the whole page with arm fence 5.
        let (tok, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(5),
            )
            .unwrap();

        // Partial readback of [0..0x40) issues a newer readback fence 10 (> arm fence 5).
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(10))
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(10))
        );

        // Completing partial readback at fence 10 must clear Landing(10) back to Producer /
        // DeviceDirty for the untouched [0x40..PAGE) remainder.
        let outcome = ledger
            .disarm_gpu_producer_ranges(
                tok[0],
                &[(GuestPAddr::new(0), ByteLen::new(0x40))],
                WorkSeq::new(10),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        assert!(matches!(
            outcome,
            DisarmOutcome::Disarmed {
                page_still_producer: true,
                ..
            }
        ));
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));
        let snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap.protection_state, PageProtectionState::Producer);
        assert_eq!(snap.visibility, VisibilityState::DeviceDirty);

        // A newer in-flight landing (fence 15) must survive when an older readback fence (12) completes.
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(15))
            .unwrap();
        let _ = ledger
            .disarm_gpu_producer_ranges(
                tok[0],
                &[(GuestPAddr::new(0x40), ByteLen::new(0x40))],
                WorkSeq::new(10),
                GpuFenceSeq::new(12),
            )
            .unwrap();
        assert!(ledger.has_landing_entry_for_test(PageIndex::ZERO));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(15))
        );

        // Superseded readback completing at fence 15 also retires Landing(15) back to Producer.
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x80),
                ByteLen::new(0x80),
                WorkSeq::new(20),
                GpuFenceSeq::new(18),
            )
            .unwrap();
        let stale = ledger
            .disarm_gpu_producer_ranges(
                tok[0],
                &[(GuestPAddr::new(0x80), ByteLen::new(0x80))],
                WorkSeq::new(10),
                GpuFenceSeq::new(15),
            )
            .unwrap();
        assert!(matches!(stale, DisarmOutcome::StaleSuperseded { .. }));
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
    }

    #[test]
    fn not_active_overlapping_readback_clears_completed_landing_without_allocating_untouched_pages()
    {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2048, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(123);

        // 1. Overlapping R1 [0..0x800) (fence 10) and R2 [0..0x400) (fence 12) on page 0.
        let (tok, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(10))
            .unwrap();
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(12))
            .unwrap();

        // R1 completes first: disarms [0..0x800), keeps [0x800..PAGE) armed and Landing(12).
        let _ = ledger
            .disarm_gpu_producer_ranges(
                tok[0],
                &[(GuestPAddr::ZERO, ByteLen::new(0x800))],
                WorkSeq::new(10),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(12))
        );

        // R2 completes next on [0..0x400) (now disjoint from [0x800..PAGE) -> NotActive), yet must
        // retire Landing(12) back to Producer / DeviceDirty with wait fence 5.
        let r2 = ledger
            .disarm_gpu_producer_ranges(
                tok[0],
                &[(GuestPAddr::ZERO, ByteLen::new(0x400))],
                WorkSeq::new(10),
                GpuFenceSeq::new(12),
            )
            .unwrap();
        assert_eq!(r2, DisarmOutcome::NotActive);
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));
        let snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap.protection_state, PageProtectionState::Producer);
        assert_eq!(snap.visibility, VisibilityState::DeviceDirty);
        assert_eq!(snap.effective_wait_fence_seq(), Some(GpuFenceSeq::new(5)));

        // A newer in-flight landing (fence 15) survives an older NotActive completion (fence 12).
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(15))
            .unwrap();
        let _ = ledger
            .disarm_gpu_producer_ranges(
                tok[0],
                &[(GuestPAddr::ZERO, ByteLen::new(0x400))],
                WorkSeq::new(10),
                GpuFenceSeq::new(12),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(15))
        );

        // 2. Calling NotActive on an untouched page in a distant chunk must not allocate chunks.
        let chunks_before = ledger.allocated_chunks();
        let mut untouched_tok = tok[0];
        untouched_tok.page = PageIndex::new(1500);
        let untouched = ledger
            .disarm_gpu_producer_ranges(
                untouched_tok,
                &[(GuestPAddr::new(1500 * PAGE), ByteLen::new(0x400))],
                WorkSeq::new(10),
                GpuFenceSeq::new(15),
            )
            .unwrap();
        assert_eq!(untouched, DisarmOutcome::NotActive);
        assert_eq!(ledger.allocated_chunks(), chunks_before);
    }

    #[test]
    fn disarm_gpu_producer_uses_completed_fence_seq_for_superseded_and_partial_gen_pages() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(124);

        // Case A: Full-page extent superseded by newer write, readback completes at fence 10 > arm 5.
        let (tok_old, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(10))
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(18),
            )
            .unwrap();
        let stale = ledger
            .disarm_gpu_producer(tok_old[0], WorkSeq::new(10), GpuFenceSeq::new(10))
            .unwrap();
        assert!(matches!(stale, DisarmOutcome::StaleSuperseded { .. }));
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        // Case B: Page 1 holds two arm_gens; disarming old gen with readback fence 10 > arm 5
        // clears Landing(10) while keeping the newer arm_gen extent in Producer.
        let (tok_a, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(0x800),
                WorkSeq::new(10),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(PAGE + 0x800),
                ByteLen::new(0x800),
                WorkSeq::new(15),
                GpuFenceSeq::new(12),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner, &[PageIndex::new(1)], GpuFenceSeq::new(10))
            .unwrap();
        let partial = ledger
            .disarm_gpu_producer(tok_a[0], WorkSeq::new(10), GpuFenceSeq::new(10))
            .unwrap();
        assert!(matches!(
            partial,
            DisarmOutcome::Disarmed {
                page_still_producer: true,
                ..
            }
        ));
        assert!(!ledger.has_landing_entry_for_test(PageIndex::new(1)));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
    }

    #[test]
    fn direct_disarm_enforces_write_pos_ordinal_token_identity_and_completed_fence() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(121);
        let (tok_7_2, _) = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x400),
                WritePos::new(WorkSeq::new(7), 2),
                GpuFenceSeq::new(5),
            )
            .unwrap();

        // WorkSeq(7) alone (ordinal 0) and explicit (7, 1) cutoff must reject (7, 2).
        assert!(matches!(
            ledger
                .disarm_gpu_producer(tok_7_2[0], WorkSeq::new(7), GpuFenceSeq::new(5))
                .unwrap(),
            DisarmOutcome::StaleSuperseded { .. }
        ));
        assert!(matches!(
            ledger
                .disarm_gpu_producer_at(
                    tok_7_2[0],
                    WritePos::new(WorkSeq::new(7), 1),
                    GpuFenceSeq::new(5),
                )
                .unwrap(),
            DisarmOutcome::StaleSuperseded { .. }
        ));
        // Incomplete fence (< ext.fence_seq) must fail closed even when WritePos matches.
        assert!(matches!(
            ledger
                .disarm_gpu_producer_at(
                    tok_7_2[0],
                    WritePos::new(WorkSeq::new(7), 2),
                    GpuFenceSeq::new(4),
                )
                .unwrap(),
            DisarmOutcome::StaleSuperseded { .. }
        ));
        // Forged token with mismatched write_pos or fence_seq must also fail closed.
        let mut forged = tok_7_2[0];
        forged.fence_seq = GpuFenceSeq::new(4);
        assert!(matches!(
            ledger
                .disarm_gpu_producer_at(
                    forged,
                    WritePos::new(WorkSeq::new(7), 2),
                    GpuFenceSeq::new(5),
                )
                .unwrap(),
            DisarmOutcome::StaleSuperseded { .. }
        ));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        // Exact token + (7, 2) cutoff + completed fence 5 disarms cleanly.
        assert!(matches!(
            ledger
                .disarm_gpu_producer_at(
                    tok_7_2[0],
                    WritePos::new(WorkSeq::new(7), 2),
                    GpuFenceSeq::new(5),
                )
                .unwrap(),
            DisarmOutcome::Disarmed {
                page_still_producer: false,
                ..
            }
        ));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
    }

    #[test]
    fn mark_gpu_producer_rejects_write_pos_zero_and_recovery_discards_are_capped() {
        use super::MAX_RECOVERY_DISCARD_RECORDS;

        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(122);

        let err = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                WritePos::ZERO,
                GpuFenceSeq::new(1),
            )
            .unwrap_err();
        assert_eq!(err, PageLedgerError::InvalidWritePos);
        assert!(err.to_string().contains("WritePos::ZERO"));
        assert!(std::error::Error::source(&err).is_none());
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );

        // Exceed MAX_RECOVERY_DISCARD_RECORDS: audit Vec stays capped, counters stay exact.
        let total_discards = MAX_RECOVERY_DISCARD_RECORDS.saturating_add(5);
        for step in 1..=total_discards {
            let ws = u64::try_from(step).unwrap();
            let _ = ledger
                .mark_gpu_producer(
                    owner,
                    GuestPAddr::ZERO,
                    ByteLen::new(64),
                    WorkSeq::new(ws),
                    GpuFenceSeq::new(ws),
                )
                .unwrap();
            let out = ledger.discard_producer_owner_for_recovery(
                owner,
                ProducerDiscardReason::PolicyEvictionRecovery,
            );
            assert_eq!(out.discarded_bytes, ByteLen::new(64));
        }
        assert_eq!(
            ledger.recovery_discards().len(),
            MAX_RECOVERY_DISCARD_RECORDS
        );
        assert_eq!(
            ledger.counters().recovery_producer_discards,
            u64::try_from(total_discards).unwrap()
        );
        assert_eq!(
            ledger.counters().recovery_discarded_bytes,
            u64::try_from(total_discards).unwrap().saturating_mul(64)
        );
    }

    #[test]
    fn watch_write_ranges_preserves_kept_pages_without_churn() {
        let cfg = PageRewatchConfig::learned(1, 2).unwrap();
        let mut ledger = PageLedger::new(8, HostPageSize::new(4096).unwrap(), cfg).unwrap();
        let owner = test_buf_owner(93);
        let _ = ledger
            .watch_write_ranges(owner, &[(GuestPAddr::ZERO, ByteLen::new(PAGE))])
            .unwrap();
        ledger
            .rearm_write_watch(GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(32),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(1)),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Volatile
        );

        let _ = ledger
            .watch_write_ranges(
                owner,
                &[
                    (GuestPAddr::ZERO, ByteLen::new(PAGE)),
                    (GuestPAddr::new(PAGE), ByteLen::new(PAGE)),
                ],
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Volatile
        );
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            1
        );

        ledger.set_refcounts_for_test(PageIndex::new(1), 0, 0, u32::MAX, 0);
        let _ = ledger
            .watch_write_ranges(
                owner,
                &[
                    (GuestPAddr::new(PAGE), ByteLen::new(PAGE)),
                    (GuestPAddr::new(2 * PAGE), ByteLen::new(PAGE)),
                ],
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .watch_buffers,
            u32::MAX
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .watch_buffers,
            1
        );
    }

    #[test]
    fn owner_extents_in_range_and_exact_identity_checks() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(140);
        let sibling = test_img_prod(141);

        let (tok_a, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x100),
                ByteLen::new(0x300),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x800),
                ByteLen::new(0x400),
                WorkSeq::new(7),
                GpuFenceSeq::new(11),
            )
            .unwrap();

        let clipped_5 = ledger
            .owner_extents_in_range(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x900),
                WorkSeq::new(5),
            )
            .unwrap();
        assert_eq!(clipped_5.len(), 1);
        assert_eq!(clipped_5[0].paddr, GuestPAddr::new(0x200));
        assert_eq!(clipped_5[0].len, ByteLen::new(0x200));
        let clipped_7 = ledger
            .owner_extents_in_range(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x900),
                WorkSeq::new(7),
            )
            .unwrap();
        assert_eq!(clipped_7.len(), 2);
        assert_eq!(clipped_7[1].paddr, GuestPAddr::new(0x800));
        assert_eq!(clipped_7[1].len, ByteLen::new(0x300));
        assert_eq!(
            ledger
                .owner_extents_in_range(
                    owner,
                    GuestPAddr::new(0x400),
                    ByteLen::new(0x400),
                    WorkSeq::new(7),
                )
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            ledger
                .owner_extents_in_range(
                    sibling,
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    WorkSeq::new(10),
                )
                .unwrap(),
            Vec::new()
        );

        assert_eq!(
            ledger
                .owner_exact_extent_intervals(owner, GuestPAddr::ZERO, ByteLen::new(PAGE), tok_a[0])
                .unwrap(),
            vec![(0x100, 0x400)]
        );
        let mut wrong_ws = tok_a[0];
        wrong_ws.write_pos = WritePos::new(WorkSeq::new(6), 0);
        assert_eq!(
            ledger
                .owner_exact_extent_intervals(owner, GuestPAddr::ZERO, ByteLen::new(PAGE), wrong_ws)
                .unwrap(),
            Vec::new()
        );
        let mut wrong_fence = tok_a[0];
        wrong_fence.fence_seq = GpuFenceSeq::new(9);
        assert_eq!(
            ledger
                .owner_exact_extent_intervals(
                    owner,
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    wrong_fence,
                )
                .unwrap(),
            Vec::new()
        );
    }

    #[test]
    fn page_producer_disposition_after_tokens_evaluates_all_generations_together() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(143);
        let (tok_a, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x100),
                ByteLen::new(0x300),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let (tok_b, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x800),
                ByteLen::new(0x400),
                WorkSeq::new(7),
                GpuFenceSeq::new(11),
            )
            .unwrap();

        assert_eq!(
            ledger
                .page_producer_disposition_after_tokens(
                    PageIndex::ZERO,
                    owner,
                    &[
                        (tok_a[0], vec![(0x100, 0x400)]),
                        (tok_b[0], vec![(0x800, 0xC00)]),
                    ],
                )
                .unwrap(),
            (true, false)
        );
        assert_eq!(
            ledger
                .page_producer_disposition_after_tokens(
                    PageIndex::ZERO,
                    owner,
                    &[
                        (tok_a[0], vec![(0x100, 0x300)]),
                        (tok_b[0], vec![(0x800, 0xC00)]),
                    ],
                )
                .unwrap(),
            (true, true)
        );
        // Touching but non-overlapping intervals on both left (`e == start`) and right (`s == end`)
        // edges must NOT count as disarmable intersections.
        assert_eq!(
            ledger
                .page_producer_disposition_after_tokens(
                    PageIndex::ZERO,
                    owner,
                    &[(tok_a[0], vec![(0x000, 0x100)])],
                )
                .unwrap(),
            (false, true)
        );
        assert_eq!(
            ledger
                .page_producer_disposition_after_tokens(
                    PageIndex::ZERO,
                    owner,
                    &[(tok_a[0], vec![(0x400, 0x500)])],
                )
                .unwrap(),
            (false, true)
        );
        assert_eq!(
            ledger
                .page_producer_disposition_after_tokens(
                    PageIndex::new(1),
                    owner,
                    &[(tok_a[0], vec![(0x100, 0x400)])],
                )
                .unwrap(),
            (false, false)
        );
    }

    #[test]
    fn batch_disarm_validates_bounds_and_transitions_host_page_once() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(142);
        let (tok_a, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x100),
                ByteLen::new(0x300),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let (tok_b, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x800),
                ByteLen::new(0x400),
                WorkSeq::new(7),
                GpuFenceSeq::new(11),
            )
            .unwrap();

        let mut oob_tok = tok_a[0];
        oob_tok.page = PageIndex::new(4);
        assert_eq!(
            ledger
                .disarm_ticket_tokens_batch(
                    owner,
                    &[(oob_tok, vec![(0, 64)])],
                    GpuFenceSeq::new(12)
                )
                .unwrap_err(),
            PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(4),
                total_pages: 4,
            }
        );

        let (d0, s0, b0) = ledger
            .disarm_ticket_tokens_batch(
                owner,
                &[(tok_a[0], vec![(0x500, 0x600)])],
                GpuFenceSeq::new(12),
            )
            .unwrap();
        assert_eq!((d0, s0), (0, 0));
        assert!(b0.is_empty());

        let (d1, s1, b1) = ledger
            .disarm_ticket_tokens_batch(
                owner,
                &[
                    (tok_a[0], vec![(0x100, 0x400)]),
                    (tok_b[0], vec![(0x800, 0xC00)]),
                ],
                GpuFenceSeq::new(12),
            )
            .unwrap();
        assert_eq!((d1, s1), (2, 0));
        assert!(b1.is_empty());
        assert_eq!(b1.skipped_noop_host_pages, 1);
        ledger.assert_opens_as(PageIndex::ZERO, HostPageAccess::ReadWrite);
    }

    #[test]
    fn public_token_helpers_enforce_owner_and_page_bounds() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let owner_a = test_buf_prod(143);
        let owner_b = test_buf_prod(144);
        let (toks_a, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE.saturating_mul(2)),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let tok_p0 = toks_a[0];
        let mut wrong_owner = tok_p0;
        wrong_owner.owner = owner_b;
        let mut oob_page = tok_p0;
        oob_page.page = PageIndex::new(4);

        // Wrong owner fails closed in both helpers.
        assert_eq!(
            ledger
                .owner_exact_extent_intervals(
                    owner_a,
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    wrong_owner
                )
                .unwrap(),
            Vec::<(u64, u64)>::new()
        );
        assert_eq!(
            ledger
                .page_producer_disposition_after_tokens(
                    PageIndex::ZERO,
                    owner_a,
                    &[(wrong_owner, vec![(0, PAGE)])],
                )
                .unwrap(),
            (false, true)
        );

        // Page-0 token cannot match Page-1 slice of the same 2-page extent.
        assert_eq!(
            ledger
                .owner_exact_extent_intervals(
                    owner_a,
                    GuestPAddr::new(PAGE),
                    ByteLen::new(PAGE),
                    tok_p0
                )
                .unwrap(),
            Vec::<(u64, u64)>::new()
        );
        assert_eq!(
            ledger
                .page_producer_disposition_after_tokens(
                    PageIndex::new(1),
                    owner_a,
                    &[(tok_p0, vec![(PAGE, PAGE.saturating_mul(2))])],
                )
                .unwrap(),
            (false, true)
        );
        assert_eq!(
            ledger
                .owner_exact_extent_intervals(
                    owner_a,
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    oob_page
                )
                .unwrap_err(),
            PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(4),
                total_pages: 4,
            }
        );
    }

    #[test]
    fn batch_disarm_skips_untouched_pages_and_clears_superseded_landing() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2048, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(145);
        let untouched_page = PageIndex::new(1500);
        let synthetic_tok = super::ProducerArmToken {
            page: untouched_page,
            owner,
            write_pos: WritePos::new(WorkSeq::new(1), 0),
            fence_seq: GpuFenceSeq::new(1),
            arm_gen: 1,
        };
        let chunks_before = ledger.allocated_chunks();
        let (d0, s0, b0) = ledger
            .disarm_ticket_tokens_batch(
                owner,
                &[(
                    synthetic_tok,
                    vec![(
                        untouched_page.get().saturating_mul(PAGE),
                        untouched_page.get().saturating_mul(PAGE).saturating_add(64),
                    )],
                )],
                GpuFenceSeq::new(2),
            )
            .unwrap();
        assert_eq!((d0, s0), (0, 0));
        assert!(b0.is_empty());
        assert_eq!(ledger.allocated_chunks(), chunks_before);
        assert_eq!(ledger.counters().noop_protection_skips, 0);

        // Superseded token with an active Landing on page 0 must still clear Landing -> Producer.
        let (tok1, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(10))
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                WorkSeq::new(7),
                GpuFenceSeq::new(20),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(10))
        );
        let (d1, s1, _b1) = ledger
            .disarm_ticket_tokens_batch(owner, &[(tok1[0], vec![(0, 64)])], GpuFenceSeq::new(10))
            .unwrap();
        assert_eq!((d1, s1), (0, 1));
        assert!(!ledger.has_landing_entry_for_test(PageIndex::ZERO));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
    }

    #[test]
    fn mark_gpu_producer_at_rejects_ambiguous_live_ties_without_mutating_ledger() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let buf_a = test_buf_prod(201);
        let img_b = test_img_prod(202);
        let pos_7_1 = WritePos::new(WorkSeq::new(7), 1);

        let (tok_a, _) = ledger
            .mark_gpu_producer_at(
                buf_a,
                GuestPAddr::ZERO,
                ByteLen::new(128),
                pos_7_1,
                GpuFenceSeq::new(10),
            )
            .unwrap();
        assert_eq!(tok_a[0].write_pos, pos_7_1);
        assert_eq!(tok_a[0].work_seq(), WorkSeq::new(7));

        let snap_before = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        let chunks_before = ledger.allocated_chunks();
        let err = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::new(32),
                ByteLen::new(96),
                pos_7_1,
                GpuFenceSeq::new(11),
            )
            .unwrap_err();
        assert_eq!(
            err,
            PageLedgerError::AmbiguousWriteOrder {
                owner: img_b,
                conflicting_owner: Some(buf_a),
                write_pos: pos_7_1,
                paddr: GuestPAddr::new(32),
            }
        );
        assert!(err.to_string().contains("(7, 1)"));
        assert_eq!(ledger.page_snapshot(PageIndex::ZERO).unwrap(), snap_before);
        assert_eq!(ledger.allocated_chunks(), chunks_before);
        assert_eq!(
            ledger
                .owner_extents_on_page(PageIndex::ZERO, img_b)
                .unwrap(),
            Vec::new()
        );

        let same_owner_err = ledger
            .mark_gpu_producer_at(
                buf_a,
                GuestPAddr::new(64),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(12),
            )
            .unwrap_err();
        assert_eq!(
            same_owner_err,
            PageLedgerError::AmbiguousWriteOrder {
                owner: buf_a,
                conflicting_owner: Some(buf_a),
                write_pos: pos_7_1,
                paddr: GuestPAddr::new(64),
            }
        );

        let (tok_b, _) = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::new(128),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(11),
            )
            .unwrap();
        assert_eq!(tok_b[0].arm_gen, tok_a[0].arm_gen.saturating_add(1));
    }

    #[test]
    fn mark_gpu_producer_at_rejects_same_owner_write_pos_regression_atomically() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let prod_a = test_buf_prod(210);
        let prod_b = test_img_prod(211);
        let pos_7_2 = WritePos::new(WorkSeq::new(7), 2);
        let pos_7_1 = WritePos::new(WorkSeq::new(7), 1);

        let (tok_a, _) = ledger
            .mark_gpu_producer_at(
                prod_a,
                GuestPAddr::ZERO,
                ByteLen::new(128),
                pos_7_2,
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let exts_before = ledger
            .owner_extents_on_page(PageIndex::ZERO, prod_a)
            .unwrap();

        // Same owner attempting an older WritePos on overlapping bytes fails closed without mutating ledger or arm_gen.
        let err = ledger
            .mark_gpu_producer_at(
                prod_a,
                GuestPAddr::new(32),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(9),
            )
            .unwrap_err();
        assert_eq!(
            err,
            PageLedgerError::RegressedWritePos {
                owner: prod_a,
                existing_pos: pos_7_2,
                attempted_pos: pos_7_1,
                paddr: GuestPAddr::new(32),
            }
        );
        assert!(err.to_string().contains("(7, 1)"));
        assert!(err.to_string().contains("(7, 2)"));
        assert!(err.source().is_none());
        assert_eq!(
            ledger
                .owner_extents_on_page(PageIndex::ZERO, prod_a)
                .unwrap(),
            exts_before
        );

        // Non-overlapping bytes of the same owner and overlapping bytes of a different owner remain allowed;
        // arm_gen advances by only +1 proving the rejected call did not consume an arm_gen.
        let (tok_adj, _) = ledger
            .mark_gpu_producer_at(
                prod_a,
                GuestPAddr::new(128),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(9),
            )
            .unwrap();
        assert_eq!(tok_adj[0].arm_gen, tok_a[0].arm_gen.saturating_add(1));

        let (tok_other, _) = ledger
            .mark_gpu_producer_at(
                prod_b,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(9),
            )
            .unwrap();
        assert_eq!(tok_other[0].arm_gen, tok_adj[0].arm_gen.saturating_add(1));
    }

    #[test]
    fn mark_gpu_producer_at_rejects_landed_ties_and_allows_touching_edges() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let buf_a = test_buf_prod(201);
        let img_b = test_img_prod(202);
        let pos_7_1 = WritePos::new(WorkSeq::new(7), 1);

        ledger
            .record_landed_write_pos(GuestPAddr::new(256), ByteLen::new(64), pos_7_1)
            .unwrap();
        let landed_err = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::new(288),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(12),
            )
            .unwrap_err();
        assert_eq!(
            landed_err,
            PageLedgerError::AmbiguousWriteOrder {
                owner: img_b,
                conflicting_owner: None,
                write_pos: pos_7_1,
                paddr: GuestPAddr::new(288),
            }
        );

        // Touching landed interval at [320, 384) does not overlap and succeeds.
        let (tok_c, _) = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::new(320),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(12),
            )
            .unwrap();
        assert_eq!(tok_c[0].arm_gen, 1);

        // Left-touching live extent (range_end == existing.paddr) at the same WritePos succeeds.
        let _ = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::new(512),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(12),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_at(
                buf_a,
                GuestPAddr::new(448),
                ByteLen::new(64),
                pos_7_1,
                GpuFenceSeq::new(12),
            )
            .unwrap();
    }

    #[test]
    fn write_pos_intervals_distinguish_same_submit_ordinals_and_coalesce_exact_matches() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let pos_7_1 = WritePos::new(WorkSeq::new(7), 1);
        let pos_7_2 = WritePos::new(WorkSeq::new(7), 2);
        let pos_0_1 = WritePos::new(WorkSeq::ZERO, 1);

        ledger
            .record_landed_write_pos(GuestPAddr::ZERO, ByteLen::new(64), WritePos::ZERO)
            .unwrap();
        assert_eq!(
            ledger
                .landed_write_pos_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(64),
                    WritePos::ZERO
                )
                .unwrap(),
            Vec::new()
        );
        ledger
            .record_landed_write_pos(GuestPAddr::ZERO, ByteLen::new(64), pos_0_1)
            .unwrap();
        assert_eq!(
            ledger
                .landed_write_pos_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(64),
                    WritePos::ZERO
                )
                .unwrap(),
            vec![(0, 64)]
        );

        ledger
            .record_landed_write_pos(GuestPAddr::ZERO, ByteLen::new(128), pos_7_1)
            .unwrap();
        ledger
            .record_landed_write_pos(GuestPAddr::ZERO, ByteLen::new(64), pos_7_2)
            .unwrap();
        ledger
            .record_landed_write_pos(GuestPAddr::ZERO, ByteLen::new(64), pos_7_1)
            .unwrap();

        assert_eq!(
            ledger
                .landed_write_pos_intervals_above(GuestPAddr::ZERO, ByteLen::new(128), pos_7_1)
                .unwrap(),
            vec![(0, 64)]
        );
        assert_eq!(
            ledger
                .landed_write_pos_intervals_above(GuestPAddr::ZERO, ByteLen::new(128), pos_7_2)
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(128),
                    WorkSeq::new(7)
                )
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(128),
                    WorkSeq::new(6)
                )
                .unwrap(),
            vec![(0, 128)]
        );
    }

    #[test]
    fn live_producer_intervals_above_pos_distinguish_same_submit_ordinals() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let pos_7_1 = WritePos::new(WorkSeq::new(7), 1);
        let pos_7_2 = WritePos::new(WorkSeq::new(7), 2);
        let buf_a = test_buf_prod(205);
        let img_b = test_img_prod(206);
        let _ = ledger
            .mark_gpu_producer_at(
                buf_a,
                GuestPAddr::new(0x100),
                ByteLen::new(128),
                pos_7_1,
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::new(0x100),
                ByteLen::new(64),
                pos_7_2,
                GpuFenceSeq::new(10),
            )
            .unwrap();
        assert_eq!(
            ledger
                .live_producer_intervals_above_pos(
                    GuestPAddr::new(0x100),
                    ByteLen::new(128),
                    pos_7_1
                )
                .unwrap(),
            vec![(0x100, 0x140)]
        );
        assert_eq!(
            ledger
                .live_producer_intervals_above_pos(
                    GuestPAddr::new(0x100),
                    ByteLen::new(128),
                    pos_7_2
                )
                .unwrap(),
            Vec::new()
        );
    }

    #[test]
    fn watch_write_span_rejects_stale_mapping_and_wrong_address_space_without_mutation() {
        use crate::address_space::{GmmuAddressSpace, MappingEpochClock};

        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(8, host_4k, PageRewatchConfig::Always).unwrap();
        let clock = MappingEpochClock::new();
        let primary_space_id = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let foreign_space_id = AddressSpaceHandle::from_raw_parts(1, 1).unwrap();
        let mut primary_space = GmmuAddressSpace::new(primary_space_id, clock.clone());
        let foreign_space = GmmuAddressSpace::new(foreign_space_id, clock);

        primary_space
            .map(GpuVAddr::new(0x1000), GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let span = primary_space
            .validate_span(GpuVAddr::new(0x1000), ByteLen::new(PAGE))
            .unwrap();
        let owner = test_buf_owner(210);

        // Wrong address space must fail closed before mutating the ledger.
        let wrong_err = ledger
            .watch_write_span(owner, &foreign_space, &span)
            .unwrap_err();
        assert!(matches!(
            wrong_err,
            PageLedgerError::StaleSpan(StaleSpanError::AddressSpaceMismatch {
                expected,
                actual,
            }) if expected == primary_space_id && actual == foreign_space_id
        ));
        assert!(wrong_err.source().is_some());
        assert!(wrong_err.to_string().contains("stale validated span"));
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            0
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );

        // Initial valid watch succeeds, then remapping primary_space invalidates `span`.
        let armed = ledger
            .watch_write_span(owner, &primary_space, &span)
            .unwrap();
        assert_eq!(armed.transitions().len(), 1);
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            1
        );

        let _ = primary_space
            .map(
                GpuVAddr::new(0x1000),
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
            )
            .unwrap();
        let stale_err = ledger
            .watch_write_span(test_buf_owner(211), &primary_space, &span)
            .unwrap_err();
        assert!(matches!(
            stale_err,
            PageLedgerError::StaleSpan(StaleSpanError::EpochMismatch { .. })
        ));
        assert!(stale_err.source().is_some());
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().watch_buffers,
            1
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .watch_buffers,
            0
        );
    }

    #[test]
    fn unregister_producer_owner_rejects_multi_extent_live_bytes_and_allows_post_disarm() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(8, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(215);

        let (tok_a, _) = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(256),
                WritePos::new(WorkSeq::new(3), 1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (tok_b, _) = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(512),
                WritePos::new(WorkSeq::new(3), 2),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let err = ledger.unregister_producer_owner(owner).unwrap_err();
        assert_eq!(
            err,
            PageLedgerError::UnlandedProducerBytes {
                owner,
                remaining_bytes: ByteLen::new(768),
            }
        );
        assert!(err.source().is_none());
        assert!(err.to_string().contains("768 B"));
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::NoAccess
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::new(1)),
            HostPageAccess::NoAccess
        );

        let _ = ledger
            .disarm_gpu_producer_at(
                tok_a[0],
                WritePos::new(WorkSeq::new(3), 1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_eq!(
            ledger.unregister_producer_owner(owner).unwrap_err(),
            PageLedgerError::UnlandedProducerBytes {
                owner,
                remaining_bytes: ByteLen::new(512),
            }
        );

        let _ = ledger
            .disarm_gpu_producer_at(
                tok_b[0],
                WritePos::new(WorkSeq::new(3), 2),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert!(ledger.unregister_producer_owner(owner).unwrap().is_empty());
        assert_eq!(ledger.counters().recovery_producer_discards, 0);
        assert_eq!(ledger.recovery_discards(), []);
    }

    #[test]
    fn prune_landed_write_pos_up_to_prunes_settled_idle_entries_and_retains_active_or_newer() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(8, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_img_prod(220);

        ledger
            .record_landed_write_pos(
                GuestPAddr::ZERO,
                ByteLen::new(128),
                WritePos::new(WorkSeq::new(5), 1),
            )
            .unwrap();
        ledger
            .record_landed_write_pos(
                GuestPAddr::new(PAGE),
                ByteLen::new(128),
                WritePos::new(WorkSeq::new(5), 2),
            )
            .unwrap();
        ledger
            .record_landed_write_pos(
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(2 * PAGE),
                WritePos::new(WorkSeq::new(4), 0),
            )
            .unwrap();
        let (tok_p3, _) = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::new(3 * PAGE),
                ByteLen::new(64),
                WritePos::new(WorkSeq::new(6), 0),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        assert_eq!(ledger.landed_write_pos_entry_count(), 3);

        assert_eq!(
            ledger.prune_landed_write_pos_up_to(WritePos::new(WorkSeq::new(5), 1)),
            1
        );
        assert_eq!(ledger.landed_write_pos_entry_count(), 2);
        assert_eq!(
            ledger
                .landed_write_pos_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(128),
                    WritePos::ZERO
                )
                .unwrap(),
            Vec::new()
        );
        assert_eq!(
            ledger
                .landed_write_pos_intervals_above(
                    GuestPAddr::new(PAGE),
                    ByteLen::new(128),
                    WritePos::new(WorkSeq::new(5), 1),
                )
                .unwrap(),
            vec![(PAGE, PAGE + 128)]
        );
        assert_eq!(
            ledger
                .landed_write_pos_intervals_above(
                    GuestPAddr::new(2 * PAGE),
                    ByteLen::new(2 * PAGE),
                    WritePos::ZERO,
                )
                .unwrap(),
            vec![(2 * PAGE, 4 * PAGE)]
        );

        let _ = ledger
            .disarm_gpu_producer(tok_p3[0], WorkSeq::new(6), GpuFenceSeq::new(2))
            .unwrap();
        assert_eq!(
            ledger.prune_landed_write_pos_up_to(WritePos::new(WorkSeq::new(5), 2)),
            2
        );
        assert_eq!(ledger.landed_write_pos_entry_count(), 0);
        assert_eq!(
            ledger.prune_landed_write_pos_up_to(WritePos::new(WorkSeq::new(9), 0)),
            0
        );
    }

    #[test]
    fn prune_landed_write_pos_up_to_ignores_producers_on_other_pages() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(8, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_img_prod(221);
        let _ = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                WritePos::new(WorkSeq::new(7), 0),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        ledger
            .record_landed_write_pos(
                GuestPAddr::new(5 * PAGE),
                ByteLen::new(64),
                WritePos::new(WorkSeq::new(7), 1),
            )
            .unwrap();
        assert_eq!(
            ledger.prune_landed_write_pos_up_to(WritePos::new(WorkSeq::new(7), 1)),
            1
        );
        assert_eq!(ledger.landed_write_pos_entry_count(), 0);
    }

    #[test]
    fn region_armed_invalidation_epoch_isolates_regions_and_ignores_unarmed_writes() {
        let host_4k = HostPageSize::new(4096).unwrap();
        // 1024 pages = 2 regions (region 0: pages 0..512, region 1: pages 512..1024).
        let mut ledger = PageLedger::new(1024, host_4k, PageRewatchConfig::Always).unwrap();
        let armed_p0 = PageIndex::new(1);
        let unarmed_p0 = PageIndex::new(2);
        let armed_p1 = PageIndex::new(513);

        let _ = ledger
            .arm_ro_and_snapshot_pages(
                &[armed_p0, armed_p1],
                &[
                    (GuestPAddr::new(armed_p0.get() * PAGE), ByteLen::new(PAGE)),
                    (GuestPAddr::new(armed_p1.get() * PAGE), ByteLen::new(PAGE)),
                ],
            )
            .unwrap();
        assert_eq!(ledger.region_armed_invalidation_epoch(0), Some(0));
        assert_eq!(ledger.region_armed_invalidation_epoch(1), Some(0));

        // Writing an UNARMED page in region 0 must NOT bump region 0's armed epoch!
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new(unarmed_p0.get() * PAGE),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert_eq!(ledger.region_armed_invalidation_epoch(0), Some(0));
        assert_eq!(ledger.region_armed_invalidation_epoch(1), Some(0));
        assert!(ledger.drain_dirty_armed_regions().next().is_none());

        // Writing the ARMED page in region 1 bumps ONLY region 1 (region 0 stays untouched!).
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new(armed_p1.get() * PAGE),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert_eq!(ledger.region_armed_invalidation_epoch(0), Some(0));
        assert_eq!(ledger.region_armed_invalidation_epoch(1), Some(1));
        let drained: Vec<_> = ledger.drain_dirty_armed_regions().collect();
        assert_eq!(drained, vec![(1, 1)]);

        // Writing the now-disarmed (Quiet) page in region 1 again does NOT bump armed epoch!
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new(armed_p1.get() * PAGE),
                ByteLen::new(64),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert_eq!(ledger.region_armed_invalidation_epoch(1), Some(1));

        // Claiming the armed page in region 0 as a GPU producer bumps region 0.
        let owner = test_img_prod(222);
        let _ = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::new(armed_p0.get() * PAGE),
                ByteLen::new(PAGE),
                WritePos::new(WorkSeq::new(1), 0),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_eq!(ledger.region_armed_invalidation_epoch(0), Some(1));
        let drained2: Vec<_> = ledger.drain_dirty_armed_regions().collect();
        assert_eq!(drained2, vec![(0, 1)]);
    }

    /// Page 1 with `owner` holding bytes 0..512 of it.
    fn ledger_with_a_shared_page(owner: ProducerOwner) -> PageLedger {
        let mut ledger = PageLedger::new(
            64,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        mark_bytes(&mut ledger, owner, 0, 512, 1);
        ledger
    }

    fn mark_bytes(
        ledger: &mut PageLedger,
        owner: ProducerOwner,
        offset: u64,
        len: u64,
        work_seq: u64,
    ) {
        ledger
            .mark_gpu_producer_batch_only(
                owner,
                GuestPAddr::new(PAGE.strict_add(offset)),
                ByteLen::new(len),
                WorkSeq::new(work_seq),
                GpuFenceSeq::new(work_seq),
            )
            .unwrap();
    }

    fn stamp_bytes(ledger: &mut PageLedger, offset: u64, len: u64) -> ArmRoPagesOutcome {
        ledger
            .arm_ro_and_snapshot_pages(
                &[PageIndex::new(1)],
                &[(GuestPAddr::new(PAGE.strict_add(offset)), ByteLen::new(len))],
            )
            .unwrap()
    }

    fn stamps_of(outcome: ArmRoPagesOutcome) -> Vec<(PageIndex, ContentEpoch)> {
        match outcome {
            ArmRoPagesOutcome::Armed { stamps, .. } => stamps,
            other => panic!("not stamped: {other:?}"),
        }
    }

    #[test]
    fn a_page_is_stamped_beside_a_producer_of_other_bytes() {
        let neighbour = test_img_prod(7);
        let mut ledger = ledger_with_a_shared_page(neighbour);

        assert_eq!(
            stamp_bytes(&mut ledger, 256, 1024),
            ArmRoPagesOutcome::ProducerBlocked
        );
        let ArmRoPagesOutcome::Armed {
            changed_pages,
            stamps,
        } = stamp_bytes(&mut ledger, 512, 1024)
        else {
            panic!("the producer holds none of these bytes");
        };
        assert_eq!(changed_pages, []);
        assert!(ledger.all_page_epochs_clean(&stamps));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        // The neighbour draws again over the bytes it already held.
        let armed_epoch = ledger.armed_invalidation_epoch();
        mark_bytes(&mut ledger, neighbour, 0, 512, 2);
        assert!(ledger.all_page_epochs_clean(&stamps));
        assert_eq!(ledger.armed_invalidation_epoch(), armed_epoch);
        let mut dirty = Vec::new();
        ledger.collect_dirty_page_epochs(&stamps, &mut dirty);
        assert_eq!(dirty, []);
    }

    #[test]
    fn a_stamp_beside_a_producer_ends_when_its_bytes_may_have_changed() {
        let neighbour = test_img_prod(7);
        let ends = |change: &dyn Fn(&mut PageLedger)| {
            let mut ledger = ledger_with_a_shared_page(neighbour);
            let stamps = stamps_of(stamp_bytes(&mut ledger, 512, 1024));
            let armed_epoch = ledger.armed_invalidation_epoch();
            change(&mut ledger);
            let mut dirty = Vec::new();
            ledger.collect_dirty_page_epochs(&stamps, &mut dirty);
            assert_eq!(dirty.is_empty(), ledger.all_page_epochs_clean(&stamps));
            (
                !ledger.all_page_epochs_clean(&stamps),
                ledger.armed_invalidation_epoch() != armed_epoch,
            )
        };
        let write = |ledger: &mut PageLedger, kind| {
            ledger
                .record_guest_ram_write(GuestPAddr::new(PAGE), ByteLen::new(512), kind, None)
                .unwrap()
        };

        // The same producer grows over them, or another one draws there.
        assert_eq!(ends(&|l| mark_bytes(l, neighbour, 0, 513, 2)), (true, true));
        assert_eq!(
            ends(&|l| mark_bytes(l, test_img_prod(8), 1024, 64, 2)),
            (true, true)
        );
        // The neighbour lands, which writes the page.
        assert_eq!(
            ends(&|l| drop(write(l, EmulatorWriteKind::ReadbackLanding))),
            (true, true)
        );
        assert_eq!(
            ends(&|l| drop(l.record_producer_overlay_write(
                GuestPAddr::new(PAGE),
                ByteLen::new(512),
                None
            ))),
            (true, true)
        );
        // The neighbour is thrown away: the page is watched for the stamp, so it still notices.
        let discard = |l: &mut PageLedger| {
            let _ = l.discard_producer_owner_for_recovery(
                neighbour,
                ProducerDiscardReason::PolicyEvictionRecovery,
            );
        };
        assert_eq!(ends(&discard), (false, false));
        assert_eq!(
            ends(&|l| {
                discard(l);
                drop(write(l, EmulatorWriteKind::CpuTrapWrite));
            }),
            (true, true)
        );
    }

    #[test]
    fn an_older_stamp_stays_ended_when_another_range_of_its_page_is_stamped() {
        let mut ledger = PageLedger::new(
            64,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let mut whole = stamps_of(stamp_bytes(&mut ledger, 0, PAGE));
        mark_bytes(&mut ledger, test_img_prod(7), 0, 512, 1);
        assert!(!ledger.all_page_epochs_clean(&whole));

        let beside = stamps_of(stamp_bytes(&mut ledger, 512, 1024));
        assert!(ledger.all_page_epochs_clean(&beside));
        assert!(!ledger.all_page_epochs_clean(&whole));

        // Refreshing it must not hand it the epoch that was proven for the other range.
        let mut dirty = Vec::new();
        ledger.refresh_dirty_page_epochs(&mut whole, &mut dirty);
        assert_eq!(dirty, [0]);
        assert!(!ledger.all_page_epochs_clean(&whole));
        dirty.clear();
        let mut beside_again = beside.clone();
        ledger.refresh_dirty_page_epochs(&mut beside_again, &mut dirty);
        assert_eq!((dirty.as_slice(), &beside_again), (&[][..], &beside));
    }

    #[test]
    fn a_producer_of_bytes_is_found_past_pages_it_only_shares() {
        let mut ledger = ledger_with_a_shared_page(test_img_prod(7));
        let at = |page: u64, offset: u64, len: u64| {
            (GuestPAddr::new(page * PAGE + offset), ByteLen::new(len))
        };
        assert_eq!(
            ledger.first_producer_of_bytes(&[at(0, 0, PAGE), at(1, 512, 3 * PAGE)]),
            Ok(None)
        );
        ledger
            .mark_gpu_producer_batch_only(
                test_img_prod(8),
                at(3, 0, 0).0,
                ByteLen::new(1),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let found = ledger
            .first_producer_of_bytes(&[at(0, 0, PAGE), at(1, 512, 3 * PAGE)])
            .unwrap();
        assert_eq!(found.map(|(page, _)| page), Some(PageIndex::new(3)));
        assert_eq!(
            ledger
                .first_producer_of_bytes(&[at(1, 511, 1)])
                .unwrap()
                .map(|(page, _)| page),
            Some(PageIndex::new(1))
        );
    }

    #[test]
    fn pages_marked_in_one_go_say_what_each_of_them_says_alone() {
        const PAGES: u64 = 24;
        let host_4k = HostPageSize::new(PAGE).unwrap();
        let mut ledger = PageLedger::new(PAGES, host_4k, PageRewatchConfig::Always).unwrap();
        let mut random = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = |below: u64| {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            random % below
        };
        // The access of the host's pages as the batches told it.
        let index = |page: u64| usize::try_from(page).unwrap();
        let mut access = vec![HostPageAccess::ReadWrite; index(PAGES)];
        let mut shared = 0;
        for work in 1..2000 {
            let owner = test_img_prod(u32::try_from(next(4)).unwrap());
            let batch = if next(4) == 0 {
                ledger
                    .discard_producer_owner_for_recovery(
                        owner,
                        ProducerDiscardReason::SessionShutdown,
                    )
                    .protection_batch
            } else {
                let start = next(PAGES * 8 - 1);
                let len = next(PAGES * 8 - start) + 1;
                let (at, len) = (GuestPAddr::new(start * 512), ByteLen::new(len * 512));
                let (work, fence) = (WorkSeq::new(work), GpuFenceSeq::new(work));
                if next(2) == 0 {
                    ledger
                        .mark_gpu_producer(owner, at, len, work, fence)
                        .unwrap()
                        .1
                } else {
                    ledger
                        .mark_gpu_producer_batch_only(owner, at, len, work, fence)
                        .unwrap()
                }
            };
            for change in batch.transitions() {
                let first = index(change.start_host_page.get());
                access[first..][..index(change.host_page_count)].fill(change.access);
            }
            for page in (0..PAGES).map(PageIndex::new) {
                let owners = ledger.page_producers.of(page);
                shared += u32::from(owners.len() > 1);
                let alone = ledger.read_producer_slots(page, owners);
                let record = ledger.read_record_or_default(page);
                assert_eq!(record.image_producer, alone.image, "{work} {page:?}");
                assert_eq!(
                    record.has_any_producer(),
                    !owners.is_empty(),
                    "{work} {page:?}"
                );
                let owners_there = (0..4).map(test_img_prod).filter(|&owner| {
                    !ledger
                        .owner_extents_on_page(page, owner)
                        .unwrap()
                        .is_empty()
                });
                assert_eq!(owners, owners_there.collect::<Vec<_>>(), "{work} {page:?}");
                let expected = access[index(page.get())];
                assert_eq!(record.cpu_access(), expected, "{work} {page:?}");
            }
        }
        assert!(shared > 1000, "{shared}");
    }

    #[test]
    fn a_write_in_the_order_of_another_is_found_whatever_page_that_one_is_on() {
        let host_4k = HostPageSize::new(PAGE).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let mut mark = |owner, first_page: u64, pages: u64, work| {
            ledger.mark_gpu_producer_batch_only(
                test_img_prod(owner),
                GuestPAddr::new(first_page * PAGE),
                ByteLen::new(pages * PAGE),
                WorkSeq::new(work),
                GpuFenceSeq::new(work),
            )
        };
        for (page, work) in [(0, 1), (1, 1), (2, 2), (3, 3)] {
            let _ = mark(u32::try_from(page).unwrap(), page, 1, work).unwrap();
        }
        for (work, page) in [(2, 2), (3, 3)] {
            let expected = PageLedgerError::AmbiguousWriteOrder {
                owner: test_img_prod(9),
                conflicting_owner: Some(test_img_prod(u32::try_from(page).unwrap())),
                write_pos: WritePos::new(WorkSeq::new(work), 0),
                paddr: GuestPAddr::new(page * PAGE),
            };
            assert_eq!(mark(9, 0, 4, work), Err(expected));
        }
        assert!(mark(9, 0, 4, 4).is_ok());
    }

    #[test]
    fn existing_owner_producer_page_fast_path_matches_full_scan_and_falls_back() {
        let host_4k = HostPageSize::new(PAGE).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let page = PageIndex::new(0);
        let owner_a = test_img_prod(1);
        let owner_b = test_img_prod(2);

        // Two distinct owners share page 0 so `sole_owner` is false and `added_new` is false.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                GuestPAddr::new(0),
                ByteLen::new(16),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_b,
                GuestPAddr::new(0x800),
                ByteLen::new(16),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        // 64 distinct 16-byte extents on the same page with advancing work_seq/fence_seq.
        for i in 0_u64..64 {
            let work = 3 + i;
            let _ = ledger
                .mark_gpu_producer_batch_only(
                    owner_a,
                    GuestPAddr::new(i * 16),
                    ByteLen::new(16),
                    WorkSeq::new(work),
                    GpuFenceSeq::new(work),
                )
                .unwrap();
            let owners = ledger.page_producers.of(page);
            let full = ledger.read_producer_slots(page, owners);
            let rec = ledger.read_record_or_default(page);
            assert_eq!(rec.image_producer, full.image, "extent {i}");
            assert_eq!(rec.image_producer.active_count, 2);
            assert_eq!(rec.image_producer.latest_work_seq, WorkSeq::new(work));
            assert_eq!(rec.image_producer.latest_fence_seq, GpuFenceSeq::new(work));
        }

        // Non-monotonic work_seq/fence_seq on a disjoint range of the same page must fall back to
        // `sync_page_after_opt` and keep the page's existing maxima (`66`).
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                GuestPAddr::new(0x400),
                ByteLen::new(16),
                WorkSeq::new(10),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let owners = ledger.page_producers.of(page);
        let full = ledger.read_producer_slots(page, owners);
        let rec = ledger.read_record_or_default(page);
        assert_eq!(rec.image_producer, full.image);
        assert_eq!(rec.image_producer.active_count, 2);
        assert_eq!(rec.image_producer.latest_work_seq, WorkSeq::new(66));
        assert_eq!(rec.image_producer.latest_fence_seq, GpuFenceSeq::new(66));
    }

    #[test]
    fn whole_page_report_narrows_for_sibling_watch_and_respects_existing_watch() {
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(8, hp, PageRewatchConfig::Always).unwrap();
        let page_pa = GuestPAddr::new(GUEST_PAGE_SIZE);
        let page = PageIndex::new(1);
        let report_owner = ProducerOwner::Image(ImageHandle::from_raw_parts(100, 1).unwrap());

        // Unwatched page promotes to whole-page extent.
        let (whole, _) = ledger
            .mark_gpu_producer_whole_page_if_unwatched(
                report_owner,
                page_pa,
                GuestPAddr::new(GUEST_PAGE_SIZE + 0x10),
                ByteLen::new(0x10),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert!(whole);
        assert_eq!(
            ledger
                .first_producer_of_bytes(&[(
                    GuestPAddr::new(GUEST_PAGE_SIZE + 0x200),
                    ByteLen::new(0x10)
                )])
                .unwrap()
                .map(|(p, _)| p),
            Some(page)
        );

        // Narrowing frees sibling bytes while keeping exact report bytes blocked.
        assert!(
            ledger
                .narrow_gpu_producer_page_extents(
                    report_owner,
                    page_pa,
                    &[(GuestPAddr::new(GUEST_PAGE_SIZE + 0x10), ByteLen::new(0x10))],
                )
                .unwrap()
        );
        assert!(
            ledger
                .first_producer_of_bytes(&[(
                    GuestPAddr::new(GUEST_PAGE_SIZE + 0x200),
                    ByteLen::new(0x10)
                )])
                .unwrap()
                .is_none()
        );
        assert_eq!(
            ledger
                .first_producer_of_bytes(&[(
                    GuestPAddr::new(GUEST_PAGE_SIZE + 0x10),
                    ByteLen::new(0x10)
                )])
                .unwrap()
                .map(|(p, _)| p),
            Some(page)
        );
        assert!(matches!(
            ledger
                .arm_ro_and_snapshot_pages(
                    &[page],
                    &[(GuestPAddr::new(GUEST_PAGE_SIZE + 0x200), ByteLen::new(0x10))],
                )
                .unwrap(),
            ArmRoPagesOutcome::Armed { .. }
        ));

        // Second page that is already watched must NOT promote to whole-page.
        let watched_pa = GuestPAddr::new(2 * GUEST_PAGE_SIZE);
        let watched_page = PageIndex::new(2);
        let _ = ledger
            .arm_ro_and_snapshot_pages(
                &[watched_page],
                &[(
                    GuestPAddr::new(2 * GUEST_PAGE_SIZE + 0x200),
                    ByteLen::new(0x10),
                )],
            )
            .unwrap();
        let (whole2, _) = ledger
            .mark_gpu_producer_whole_page_if_unwatched(
                report_owner,
                watched_pa,
                GuestPAddr::new(2 * GUEST_PAGE_SIZE + 0x10),
                ByteLen::new(0x10),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        assert!(!whole2);
        assert!(
            ledger
                .first_producer_of_bytes(&[(
                    GuestPAddr::new(2 * GUEST_PAGE_SIZE + 0x200),
                    ByteLen::new(0x10)
                )])
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn packed_page_stamp_and_beside_producer_bounds_track_all_transitions() {
        use super::PAGE_STAMP_GPU_DIRTY_BIT;

        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(8, hp, PageRewatchConfig::Always).unwrap();
        let owner = ProducerOwner::Image(ImageHandle::from_raw_parts(11, 1).unwrap());
        let p2 = PageIndex::new(2);
        let p4 = PageIndex::new(4);

        // Initially zero, empty beside-producer bounds.
        assert_eq!(ledger.packed_page_stamp(p2), 0);
        assert_eq!(ledger.stamped_beside_min, u64::MAX);
        assert_eq!(ledger.stamped_beside_max, 0);

        // Epoch clock refuses colliding with PAGE_STAMP_GPU_DIRTY_BIT.
        ledger
            .content_epoch_clock()
            .set_for_test(ContentEpoch::new(super::PAGE_STAMP_EPOCH_MASK));
        assert!(matches!(
            ledger.content_epoch_clock().advance(),
            Err(PageLedgerError::EpochExhausted)
        ));
        ledger
            .content_epoch_clock()
            .set_for_test(ContentEpoch::new(1));

        // Partial producer on page 2 sets GPU-dirty bit.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner,
                GuestPAddr::new(2 * GUEST_PAGE_SIZE),
                ByteLen::new(0x100),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_ne!(ledger.packed_page_stamp(p2) & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        assert!(ledger.has_dirty_stamp_ranges());
        let mirror = PageStampMirror::new(8);
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        assert_eq!(
            mirror[2].load(Ordering::Relaxed),
            ledger.packed_page_stamp(p2)
        );

        // Arming beside producer on page 2 and page 4 clears dirty bit for stamped-beside pages
        // and maintains exact min/max bounds.
        let _ = ledger
            .arm_ro_and_snapshot_pages(
                &[p2],
                &[(
                    GuestPAddr::new(2 * GUEST_PAGE_SIZE + 0x200),
                    ByteLen::new(0x10),
                )],
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner,
                GuestPAddr::new(4 * GUEST_PAGE_SIZE),
                ByteLen::new(0x100),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger
            .arm_ro_and_snapshot_pages(
                &[p4],
                &[(
                    GuestPAddr::new(4 * GUEST_PAGE_SIZE + 0x200),
                    ByteLen::new(0x10),
                )],
            )
            .unwrap();
        assert_eq!(ledger.packed_page_stamp(p2) & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        assert_eq!(ledger.stamped_beside_min, 2);
        assert_eq!(ledger.stamped_beside_max, 4);

        // Removing min (page 2) via end_stamps_beside_producer updates min to 4 and restores bit 63.
        ledger.end_stamps_beside_producer(p2, PageIndex::new(3));
        assert_eq!(ledger.stamped_beside_min, 4);
        assert_eq!(ledger.stamped_beside_max, 4);
        assert_ne!(ledger.packed_page_stamp(p2) & PAGE_STAMP_GPU_DIRTY_BIT, 0);

        // Removing max (page 4) resets bounds to empty.
        ledger.end_stamps_beside_producer(p4, PageIndex::new(5));
        assert_eq!(ledger.stamped_beside_min, u64::MAX);
        assert_eq!(ledger.stamped_beside_max, 0);
        assert_ne!(ledger.packed_page_stamp(p4) & PAGE_STAMP_GPU_DIRTY_BIT, 0);

        // Guest write advances epoch and dirties stamp mirror ranges.
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new(0),
                ByteLen::new(GUEST_PAGE_SIZE),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert_eq!(ledger.dirty_stamp_ranges, vec![(0, 1)]);
        assert!(ledger.packed_page_stamp(PageIndex::new(0)) > 0);
    }

    #[test]
    fn producer_fast_paths_skip_redundant_stamp_mirror_dirty_marks() {
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(16, hp, PageRewatchConfig::Always).unwrap();
        let p = PageIndex::new(3);
        let pa = GuestPAddr::new(3 * GUEST_PAGE_SIZE);
        let owner_a = ProducerOwner::Image(ImageHandle::from_raw_parts(1, 1).unwrap());
        let owner_b = ProducerOwner::Image(ImageHandle::from_raw_parts(2, 1).unwrap());

        // Non-Producer -> Producer MUST dirty the stamp mirror range.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                pa,
                ByteLen::new(GUEST_PAGE_SIZE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert!(ledger.has_dirty_stamp_ranges());
        let stamp_before = ledger.packed_page_stamp(p);
        ledger.flush_dirty_page_stamps_into_mirror(&PageStampMirror::new(16));
        assert!(!ledger.has_dirty_stamp_ranges());

        // Adding owner_b onto an already-Producer page takes `apply_added_owner_producer_page`.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_b,
                pa,
                ByteLen::new(GUEST_PAGE_SIZE),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        assert_eq!(ledger.packed_page_stamp(p), stamp_before);
        assert!(!ledger.has_dirty_stamp_ranges());

        // Updating owner_a on an already-Producer page takes `apply_existing_owner_producer_page`.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                pa,
                ByteLen::new(GUEST_PAGE_SIZE),
                WorkSeq::new(3),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        assert_eq!(ledger.packed_page_stamp(p), stamp_before);
        assert!(!ledger.has_dirty_stamp_ranges());
    }

    #[test]
    fn flush_dirty_page_stamps_into_mirror_matches_packed_page_stamp_across_chunks() {
        use super::{CHUNK_PAGES_U64, PAGE_STAMP_GPU_DIRTY_BIT};
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let total_pages = CHUNK_PAGES_U64 * 3 + 16;
        let mut ledger = PageLedger::new(total_pages, hp, PageRewatchConfig::Always).unwrap();
        let mirror = PageStampMirror::new(usize::try_from(total_pages).unwrap());
        let stamp_of = |page: u64| {
            let at = usize::try_from(page).unwrap();
            mirror[at].load(Ordering::Relaxed)
        };
        let owner_img = ProducerOwner::Image(ImageHandle::from_raw_parts(7, 1).unwrap());

        // Mark a multi-chunk range dirty (crossing chunk 0 -> 1, leaving chunk 2 unallocated).
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::new((CHUNK_PAGES_U64 - 2) * GUEST_PAGE_SIZE),
                ByteLen::new(6 * GUEST_PAGE_SIZE),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_img,
                GuestPAddr::new((CHUNK_PAGES_U64 + 1) * GUEST_PAGE_SIZE),
                ByteLen::new(2 * GUEST_PAGE_SIZE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        // Exempt one producer page via `stamped_beside_producer`.
        ledger.insert_stamped_beside(PageIndex::new(CHUNK_PAGES_U64 + 1));

        ledger.dirty_stamp_ranges.clear();
        ledger.mark_stamp_mirror_dirty_range(CHUNK_PAGES_U64 - 2, CHUNK_PAGES_U64 + 4);
        ledger.mark_stamp_mirror_dirty_range(CHUNK_PAGES_U64 * 2 - 2, CHUNK_PAGES_U64 * 2 + 4);
        ledger.flush_dirty_page_stamps_into_mirror(&mirror);
        assert!(!ledger.has_dirty_stamp_ranges());

        for pg in (CHUNK_PAGES_U64 - 2)..(CHUNK_PAGES_U64 + 4) {
            let expected = ledger.packed_page_stamp(PageIndex::new(pg));
            assert_eq!(stamp_of(pg), expected, "mirror mismatch at page {pg}");
        }
        // Exempted page must NOT carry the GPU-dirty bit; non-exempted sibling MUST.
        assert_eq!(stamp_of(CHUNK_PAGES_U64 + 1) & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        assert_ne!(stamp_of(CHUNK_PAGES_U64 + 2) & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        for pg in (CHUNK_PAGES_U64 * 2 - 2)..(CHUNK_PAGES_U64 * 2 + 4) {
            let expected = ledger.packed_page_stamp(PageIndex::new(pg));
            assert_eq!(stamp_of(pg), expected, "mirror mismatch at page {pg}");
        }
    }

    #[test]
    fn trim_producer_owner_ranges_keeps_shared_boundary_page_and_releases_cut_pages() {
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(16, hp, PageRewatchConfig::Always).unwrap();
        let owner_a = ProducerOwner::Image(ImageHandle::from_raw_parts(1, 1).unwrap());
        let owner_b = ProducerOwner::Image(ImageHandle::from_raw_parts(2, 1).unwrap());
        let half_page = GUEST_PAGE_SIZE.wrapping_shr(1);
        let one_and_half = GUEST_PAGE_SIZE.saturating_add(half_page);

        // Owner A covers pages 0..3 ([0, 12 KiB)).
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                GuestPAddr::new(0),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(3)),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        // Owner B overwrites [0, 6 KiB) (all of page 0 + first half of page 1).
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_b,
                GuestPAddr::new(0),
                ByteLen::new(one_and_half),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        // Trim [0, 6 KiB) from owner A.
        let outcome = ledger.trim_producer_owner_ranges(
            owner_a,
            &[(GuestPAddr::new(0), ByteLen::new(one_and_half))],
        );
        assert_eq!(outcome.discarded_bytes, ByteLen::new(one_and_half));
        // Page 0 still has owner_b, so no host protection transition occurs.
        assert_eq!(outcome.protection_batch.transitions(), []);

        // Owner A remains only on [6 KiB, 12 KiB).
        let a_exts = ledger.producer_extents.get(&owner_a).unwrap();
        assert_eq!(a_exts.len(), 1);
        assert_eq!(a_exts[0].paddr, GuestPAddr::new(one_and_half));
        assert_eq!(a_exts[0].len, ByteLen::new(one_and_half));
        assert_eq!(a_exts[0].write_pos, WritePos::new(WorkSeq::new(1), 0));

        // Page 0 has only owner_b; page 1 still has both owner_a and owner_b; page 2 has only owner_a.
        assert!(
            !ledger
                .page_producers
                .of(PageIndex::new(0))
                .contains(&owner_a)
        );
        assert!(
            ledger
                .page_producers
                .of(PageIndex::new(0))
                .contains(&owner_b)
        );
        assert!(
            ledger
                .page_producers
                .of(PageIndex::new(1))
                .contains(&owner_a)
        );
        assert!(
            ledger
                .page_producers
                .of(PageIndex::new(1))
                .contains(&owner_b)
        );
        assert!(
            ledger
                .page_producers
                .of(PageIndex::new(2))
                .contains(&owner_a)
        );

        // Trimming page 2 (which has no other producer) releases page 2 back to Untracked.
        let release_outcome = ledger.trim_producer_owner_ranges(
            owner_a,
            &[(
                GuestPAddr::new(GUEST_PAGE_SIZE.saturating_mul(2)),
                ByteLen::new(GUEST_PAGE_SIZE),
            )],
        );
        assert_eq!(
            release_outcome.discarded_bytes,
            ByteLen::new(GUEST_PAGE_SIZE)
        );
        assert_eq!(release_outcome.protection_batch.transitions(), []);
        assert!(
            !ledger
                .page_producers
                .of(PageIndex::new(2))
                .contains(&owner_a)
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
        ledger.assert_opens_as(PageIndex::new(2), HostPageAccess::ReadWrite);
    }

    #[test]
    fn trim_producer_owner_ranges_to_empty_removes_owner_cleanly() {
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(8, hp, PageRewatchConfig::Always).unwrap();
        let owner_a = ProducerOwner::Image(ImageHandle::from_raw_parts(3, 1).unwrap());

        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                GuestPAddr::new(GUEST_PAGE_SIZE),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let outcome = ledger.trim_producer_owner_ranges(
            owner_a,
            &[(
                GuestPAddr::new(0),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(4)),
            )],
        );
        assert_eq!(
            outcome.discarded_bytes,
            ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2))
        );
        assert!(!ledger.producer_extents.contains_key(&owner_a));
        assert!(
            !ledger
                .page_producers
                .of(PageIndex::new(1))
                .contains(&owner_a)
        );
        assert!(
            !ledger
                .page_producers
                .of(PageIndex::new(2))
                .contains(&owner_a)
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
    }

    #[test]
    fn trim_producer_owner_ranges_edges_middle_split_and_two_sole_owners() {
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(8, hp, PageRewatchConfig::Always).unwrap();
        let owner_a = ProducerOwner::Image(ImageHandle::from_raw_parts(10, 1).unwrap());
        let owner_b = ProducerOwner::Image(ImageHandle::from_raw_parts(11, 1).unwrap());
        let owner_c = ProducerOwner::Image(ImageHandle::from_raw_parts(12, 1).unwrap());
        let absent = ProducerOwner::Image(ImageHandle::from_raw_parts(99, 1).unwrap());
        let p = |n: u64| GuestPAddr::new(GUEST_PAGE_SIZE.saturating_mul(n));
        let len_p = |n: u64| ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(n));

        // Mark owner_a on [0, 12 KiB) and [16 KiB, 20 KiB).
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                p(0),
                len_p(3),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                p(4),
                len_p(1),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        // Empty cut, absent owner, saturated overflow span, and disjoint cut all no-op cleanly.
        assert_eq!(
            ledger
                .trim_producer_owner_ranges(owner_a, &[])
                .discarded_bytes,
            ByteLen::ZERO
        );
        assert_eq!(
            ledger
                .trim_producer_owner_ranges(absent, &[(p(0), len_p(1))])
                .discarded_bytes,
            ByteLen::ZERO
        );
        assert_eq!(
            ledger
                .trim_producer_owner_ranges(
                    owner_a,
                    &[(GuestPAddr::new(u64::MAX), ByteLen::new(1))]
                )
                .discarded_bytes,
            ByteLen::ZERO
        );
        assert_eq!(
            ledger
                .trim_producer_owner_ranges(owner_a, &[(p(3), len_p(1))])
                .discarded_bytes,
            ByteLen::ZERO
        );
        assert!(ledger.producer_extents.contains_key(&owner_a));

        // Middle split of [0, 12 KiB) by [4 KiB, 8 KiB) produces [0, 4 KiB), [8, 12 KiB), [16, 20 KiB).
        let mid_cut = ledger.trim_producer_owner_ranges(owner_a, &[(p(1), len_p(1))]);
        assert_eq!(mid_cut.discarded_bytes, len_p(1));
        let exts = ledger.producer_extents.get(&owner_a).unwrap();
        assert_eq!(exts.len(), 3);
        assert_eq!((exts[0].paddr, exts[0].len), (p(0), len_p(1)));
        assert_eq!((exts[1].paddr, exts[1].len), (p(2), len_p(1)));
        assert_eq!((exts[2].paddr, exts[2].len), (p(4), len_p(1)));
        // Adjacent non-overlapping cuts before/after remaining extent [8 KiB, 12 KiB) leave it intact.
        let adj = ledger.trim_producer_owner_ranges(owner_a, &[(p(1), len_p(1)), (p(3), len_p(1))]);
        assert_eq!(adj.discarded_bytes, ByteLen::ZERO);
        assert_eq!(ledger.producer_extents.get(&owner_a).unwrap().len(), 3);

        // Two distinct sole remaining owners across two trimmed pages verify last_sole cache key.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_b,
                p(0),
                len_p(1),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_c,
                p(2),
                len_p(1),
                WorkSeq::new(3),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        let _ = ledger.trim_producer_owner_ranges(owner_a, &[(p(0), len_p(1)), (p(2), len_p(1))]);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(0))
                .unwrap()
                .image_producer
                .latest_work_seq,
            WorkSeq::new(2)
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(2))
                .unwrap()
                .image_producer
                .latest_work_seq,
            WorkSeq::new(3)
        );

        // Left-aligned cut of [5, 7) by [5, 6) leaves only [6, 7) with no zero-length prefix.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                p(5),
                len_p(2),
                WorkSeq::new(4),
                GpuFenceSeq::new(4),
            )
            .unwrap();
        let left_cut = ledger.trim_producer_owner_ranges(owner_a, &[(p(5), len_p(1))]);
        assert_eq!(left_cut.discarded_bytes, len_p(1));
        let rem_exts = ledger.producer_extents.get(&owner_a).unwrap();
        assert_eq!(rem_exts.len(), 2);
        assert_eq!((rem_exts[1].paddr, rem_exts[1].len), (p(6), len_p(1)));
    }

    #[test]
    fn trim_producer_owner_ranges_handles_active_landings() {
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(24, hp, PageRewatchConfig::Always).unwrap();
        let owner_a = ProducerOwner::Image(ImageHandle::from_raw_parts(10, 1).unwrap());
        let owner_b = ProducerOwner::Image(ImageHandle::from_raw_parts(11, 1).unwrap());
        let p = |n: u64| GuestPAddr::new(GUEST_PAGE_SIZE.saturating_mul(n));
        let len_p = |n: u64| ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(n));

        // Active landing on owner_a is cleared when owner_a is trimmed on that page.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                p(4),
                len_p(1),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner_a, &[PageIndex::new(4)], GpuFenceSeq::new(1))
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(4))
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(1))
        );
        let land_trim = ledger.trim_producer_owner_ranges(owner_a, &[(p(4), len_p(1))]);
        assert_eq!(land_trim.discarded_bytes, len_p(1));
        assert!(!ledger.page_landings.contains_key(&PageIndex::new(4)));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(4))
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );

        // Active landing with another remaining owner transitions Landing -> Producer cleanly.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_b,
                p(0),
                len_p(1),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                p(0),
                len_p(1),
                WorkSeq::new(4),
                GpuFenceSeq::new(4),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner_a, &[PageIndex::new(0)], GpuFenceSeq::new(4))
            .unwrap();
        let _ = ledger.trim_producer_owner_ranges(
            owner_a,
            &[(GuestPAddr::new(0), ByteLen::new(GUEST_PAGE_SIZE))],
        );
        assert!(!ledger.page_landings.contains_key(&PageIndex::new(0)));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(0))
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        // Trimming owner_a when sibling owner_b has an active landing preserves owner_b's Landing.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                p(1),
                len_p(1),
                WorkSeq::new(5),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_b,
                p(1),
                len_p(1),
                WorkSeq::new(6),
                GpuFenceSeq::new(6),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner_b, &[PageIndex::new(1)], GpuFenceSeq::new(6))
            .unwrap();
        let _ = ledger.trim_producer_owner_ranges(owner_a, &[(p(1), len_p(1))]);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(6))
        );
    }

    #[test]
    fn trim_producer_owner_ranges_heap_fallback_and_16k_host_pages() {
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(24, hp, PageRewatchConfig::Always).unwrap();
        let owner_a = ProducerOwner::Image(ImageHandle::from_raw_parts(10, 1).unwrap());
        let owner_b = ProducerOwner::Image(ImageHandle::from_raw_parts(11, 1).unwrap());

        // Heap-ranges fallback (> 8 disjoint intervals): trim 9 even pages out of 18.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                GuestPAddr::new(GUEST_PAGE_SIZE.saturating_mul(5)),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(18)),
                WorkSeq::new(5),
                GpuFenceSeq::new(5),
            )
            .unwrap();
        let nine_cuts: Vec<(GuestPAddr, ByteLen)> = (0_u64..9)
            .map(|i| {
                let p = 5_u64.saturating_add(i.saturating_mul(2));
                (
                    GuestPAddr::new(GUEST_PAGE_SIZE.saturating_mul(p)),
                    ByteLen::new(GUEST_PAGE_SIZE),
                )
            })
            .collect();
        let heap_out = ledger.trim_producer_owner_ranges(owner_a, &nine_cuts);
        assert_eq!(heap_out.protection_batch.transitions(), []);
        for i in 0_u64..9 {
            let even = 5_u64.saturating_add(i.saturating_mul(2));
            let odd = even.saturating_add(1);
            assert_eq!(
                ledger
                    .page_snapshot(PageIndex::new(even))
                    .unwrap()
                    .protection_state,
                PageProtectionState::Untracked
            );
            assert_eq!(
                ledger
                    .page_snapshot(PageIndex::new(odd))
                    .unwrap()
                    .protection_state,
                PageProtectionState::Producer
            );
            ledger.assert_opens_as(PageIndex::new(even), HostPageAccess::ReadWrite);
        }

        // Larger host page size (16 KiB) always recomputes host page ranges even when another owner
        // remains on the trimmed guest pages: 2 guest pages in 1 host page yield 1 skipped host
        // page (not `total_pages == 2` from the 4 KiB-only noop shortcut).
        let big_hp = HostPageSize::new(GUEST_PAGE_SIZE.saturating_mul(4)).unwrap();
        let mut big_ledger = PageLedger::new(8, big_hp, PageRewatchConfig::Always).unwrap();
        let _ = big_ledger
            .mark_gpu_producer_batch_only(
                owner_a,
                GuestPAddr::new(0),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = big_ledger
            .mark_gpu_producer_batch_only(
                owner_b,
                GuestPAddr::new(0),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let big_out = big_ledger.trim_producer_owner_ranges(
            owner_a,
            &[(
                GuestPAddr::new(0),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)),
            )],
        );
        assert_eq!(big_out.protection_batch.skipped_noop_host_pages(), 1);
    }

    #[test]
    fn arm_ro_partial_arms_quiet_pages_and_skips_volatile_atomically() {
        use super::ArmRoPartialOutcome;
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(
            8,
            hp,
            PageRewatchConfig::Learned {
                promote_after_consecutive_frames: 1,
                demote_after_quiet_frames: 10,
            },
        )
        .unwrap();
        // Promote page 1 to Volatile.
        let p0 = PageIndex::new(0);
        let p1 = PageIndex::new(1);
        let p2 = PageIndex::new(2);
        let p3 = PageIndex::new(3);
        let r1 = (GuestPAddr::new(GUEST_PAGE_SIZE), ByteLen::new(GUEST_PAGE_SIZE));
        let _ = ledger.watch_write(test_buf_owner(1), r1.0, r1.1).unwrap();
        let _ = ledger
            .record_guest_ram_write(
                r1.0,
                r1.1,
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(1)),
            )
            .unwrap();
        let _ = ledger.watch_write(test_buf_owner(1), r1.0, r1.1).unwrap();
        let _ = ledger
            .record_guest_ram_write(
                r1.0,
                r1.1,
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(2)),
            )
            .unwrap();
        assert_eq!(
            ledger.page_snapshot(p1).unwrap().protection_state,
            PageProtectionState::Volatile
        );

        let all_pages = [p0, p1, p2];
        let all_range = [(GuestPAddr::new(0), ByteLen::new(GUEST_PAGE_SIZE * 3))];
        // max_volatile == 0 refuses atomically without mutating p0 or p2.
        assert_eq!(
            ledger
                .arm_ro_and_snapshot_pages_partial(&all_pages, &all_range, 0, |_| false)
                .unwrap(),
            ArmRoPartialOutcome::TooManyVolatile {
                volatile_pages: 1,
                total_pages: 3,
            }
        );
        assert_eq!(
            ledger.page_snapshot(p0).unwrap().protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger.page_snapshot(p2).unwrap().protection_state,
            PageProtectionState::Untracked
        );

        // Producer on p3 blocks atomically without mutating p0 or p2.
        let _ = ledger
            .mark_gpu_producer_batch_only(
                test_img_prod(7),
                GuestPAddr::new(GUEST_PAGE_SIZE * 3),
                ByteLen::new(GUEST_PAGE_SIZE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let prod_range = [(GuestPAddr::new(0), ByteLen::new(GUEST_PAGE_SIZE * 4))];
        assert_eq!(
            ledger
                .arm_ro_and_snapshot_pages_partial(&[p0, p1, p2, p3], &prod_range, 4, |_| false)
                .unwrap(),
            ArmRoPartialOutcome::ProducerBlocked
        );
        assert_eq!(
            ledger.page_snapshot(p0).unwrap().protection_state,
            PageProtectionState::Untracked
        );

        // With max_volatile >= 1 and no blocking producer, arms p0 and p2 while skipping p1.
        let outcome = ledger
            .arm_ro_and_snapshot_pages_partial(&all_pages, &all_range, 1, |_| false)
            .unwrap();
        match outcome {
            ArmRoPartialOutcome::Armed {
                changed_pages,
                stamps,
                unarmed_volatile,
                producer_pages,
            } => {
                assert_eq!(changed_pages, vec![p0, p2]);
                assert_eq!(stamps.len(), 2);
                assert_eq!(stamps[0].0, p0);
                assert_eq!(stamps[1].0, p2);
                assert_eq!(unarmed_volatile, vec![p1]);
                assert!(producer_pages.is_empty());
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
        assert_eq!(
            ledger.page_snapshot(p0).unwrap().protection_state,
            PageProtectionState::Armed
        );
        assert_eq!(
            ledger.page_snapshot(p1).unwrap().protection_state,
            PageProtectionState::Volatile
        );
        assert_eq!(
            ledger.page_snapshot(p2).unwrap().protection_state,
            PageProtectionState::Armed
        );
    }

    #[test]
    fn arm_ro_partial_allows_filtered_producer_without_clearing_gpu_dirty_bit() {
        use super::{ArmRoPartialOutcome, PAGE_STAMP_GPU_DIRTY_BIT};
        let hp = HostPageSize::new(GUEST_PAGE_SIZE).unwrap();
        let mut ledger = PageLedger::new(8, hp, PageRewatchConfig::Always).unwrap();
        let p0 = PageIndex::new(0);
        let p1 = PageIndex::new(1);
        let allowed_owner = test_img_prod(42);
        let denied_owner = test_img_prod(99);
        let _ = ledger
            .mark_gpu_producer_batch_only(
                allowed_owner,
                GuestPAddr::new(GUEST_PAGE_SIZE),
                ByteLen::new(GUEST_PAGE_SIZE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let range = [(GuestPAddr::new(0), ByteLen::new(GUEST_PAGE_SIZE * 2))];

        // Non-matching owner is rejected atomically.
        assert_eq!(
            ledger
                .arm_ro_and_snapshot_pages_partial(&[p0, p1], &range, 0, |o| o == denied_owner)
                .unwrap(),
            ArmRoPartialOutcome::ProducerBlocked
        );
        assert_eq!(
            ledger.page_snapshot(p0).unwrap().protection_state,
            PageProtectionState::Untracked
        );

        // Matching owner keeps Producer state & PAGE_STAMP_GPU_DIRTY_BIT while arming p0.
        let outcome = ledger
            .arm_ro_and_snapshot_pages_partial(&[p0, p1], &range, 0, |o| o == allowed_owner)
            .unwrap();
        match outcome {
            ArmRoPartialOutcome::Armed {
                changed_pages,
                stamps,
                unarmed_volatile,
                producer_pages,
            } => {
                assert_eq!(changed_pages, vec![p0]);
                assert_eq!(stamps.len(), 1);
                assert_eq!(stamps[0].0, p0);
                assert!(unarmed_volatile.is_empty());
                assert_eq!(producer_pages, vec![p1]);
            }
            other => panic!("unexpected outcome: {other:?}"),
        }
        assert!(!ledger.is_stamped_beside(p1));
        assert_ne!(ledger.packed_page_stamp(p1) & PAGE_STAMP_GPU_DIRTY_BIT, 0);
        assert!(ledger.page_snapshot(p1).unwrap().has_any_watch());

        // Disarming the producer settles p1 straight into Armed because watch_images was set.
        let _ = ledger
            .disarm_gpu_producer_extent_at(
                allowed_owner,
                GuestPAddr::new(GUEST_PAGE_SIZE),
                ByteLen::new(GUEST_PAGE_SIZE),
                ledger.page_snapshot(p1).unwrap().image_producer.arm_gen,
                WritePos::new(WorkSeq::new(1), 0),
                GpuFenceSeq::new(1),
                WritePos::new(WorkSeq::new(1), 0),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        assert_eq!(
            ledger.page_snapshot(p1).unwrap().protection_state,
            PageProtectionState::Armed
        );
        assert_eq!(ledger.packed_page_stamp(p1) & PAGE_STAMP_GPU_DIRTY_BIT, 0);
    }
}
