//! Safe GPU → host readback capture, planning, and landing (`docs/architecture.md` §7.2–§7.3).
//!
//! Eliminates `SB2-B2` and `D1-B1` readback landing races by enforcing Rules 1–4 at capture and
//! landing time:
//! 1. **Rule 1 (`WorkSeq` per extent/byte guard):** each captured slice carries its exact
//!    [`ProducerArmToken`] (`arm_gen`, `work_seq`, `fence_seq`). Landing compares both live GPU
//!    producers and `landed_work_seq` against the **extent's** `work_seq` (never a single ticket
//!    ceiling) and records that extent's `work_seq` per landed [`LandingCopy`].
//! 2. **Rule 2 (`ContentEpoch` sub-range guard):** only land bytes on sub-ranges not written by the
//!    CPU since `guest_content_epoch`.
//! 3. **Rule 3 (Ticket/token binding):** validate non-overlapping slices, exact token references,
//!    ceiling `source_work_seq`, producer→copy fence dependency, and copy fence completion before
//!    any copy or ledger mutation.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use viberden_types::{
    ByteLen, ContentEpoch, FrameId, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr, PageIndex, WorkSeq,
};

use crate::page_ledger::{
    EmulatorWriteKind, PageLedger, PageLedgerError, ProducerArmToken, ProducerDomain,
    ProducerOwner, ProtectionBatch, WritePos,
};

/// One requested slice in a multi-range GPU → host readback capture (`&[ReadbackRange]`, §7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReadbackRange {
    /// Target guest physical address where GPU data belongs.
    pub paddr: GuestPAddr,
    /// Byte length of this slice.
    pub len: ByteLen,
    /// Byte offset within the host readback staging buffer.
    pub staging_offset: ByteLen,
}

/// One captured single-page slice bound to a specific [`ProducerArmToken`] inside [`ReadbackTicket`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReadbackSlice {
    /// Target guest physical address within the referenced token's 4 KiB page.
    pub paddr: GuestPAddr,
    /// Non-zero byte length of this slice (must remain within the referenced token's page).
    pub len: ByteLen,
    /// Byte offset within the host readback staging buffer.
    pub staging_offset: ByteLen,
    /// Index into [`ReadbackTicket::page_tokens`] identifying `(page, owner, arm_gen, write_pos, fence_seq)`.
    pub token_index: usize,
}

/// Captured snapshot carried by an in-flight GPU → host readback (`§7.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadbackTicket {
    /// Specific GPU producer owner covered by this readback.
    pub owner: ProducerOwner,
    /// Ceiling GPU write position `(WorkSeq, op_ordinal)` captured when the readback was issued
    /// (`token.write_pos <= source_pos`).
    pub source_pos: WritePos,
    /// Host GPU timeline fence whose completion guarantees the readback copy is ready
    /// (`fence_seq >= token.fence_seq` for every captured producer token).
    pub fence_seq: GpuFenceSeq,
    /// Guest RAM content epoch observed when the readback was issued.
    pub guest_content_epoch: ContentEpoch,
    /// Captured per-`(page, arm_gen)` producer arm tokens (multiple generations per page allowed).
    pub page_tokens: Vec<ProducerArmToken>,
    /// Captured non-overlapping single-page slices referencing `page_tokens`.
    pub slices: Vec<ReadbackSlice>,
}

impl ReadbackTicket {
    /// Returns the submission-level ceiling [`WorkSeq`] of this ticket.
    #[must_use]
    pub const fn source_work_seq(&self) -> WorkSeq {
        self.source_pos.work_seq
    }
}

/// CPU/HLE sub-range write recorded after readback emission to guard safe landing (`§7.3` Rule 2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CpuSubrangeWrite {
    /// Starting guest physical address written by CPU/HLE.
    pub paddr: GuestPAddr,
    /// Byte length written.
    pub len: ByteLen,
    /// Resulting [`ContentEpoch`] of that write.
    pub epoch: ContentEpoch,
}

/// One validated byte copy from staging memory into guest RAM after subtracting superseded/CPU runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LandingCopy {
    /// Destination guest physical address.
    pub paddr: GuestPAddr,
    /// Byte length to copy.
    pub len: ByteLen,
    /// Source offset inside the host readback staging buffer.
    pub staging_offset: ByteLen,
    /// Extent-level GPU write position `(WorkSeq, op_ordinal)` that produced these bytes (§7.3 Rule 1).
    pub write_pos: WritePos,
}

impl LandingCopy {
    /// Returns the submission-level [`WorkSeq`] of this copy.
    #[must_use]
    pub const fn work_seq(self) -> WorkSeq {
        self.write_pos.work_seq
    }
}

/// Pure safe-landing plan produced by [`plan_safe_landing`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LandingPlan {
    /// Coalesced byte copies safe to write into guest RAM (never coalesced across `write_pos` or `arm_gen`).
    pub copies: Vec<LandingCopy>,
    /// Pages with no remaining sibling/newer producer after this work settles.
    pub pages_to_disarm: Vec<PageIndex>,
    /// Pages that still retain a sibling owner or newer GPU extent after this work settles.
    pub pages_kept_producer: Vec<PageIndex>,
    /// Total bytes scheduled for landing into guest RAM.
    pub landed_bytes: ByteLen,
    /// Bytes skipped because newer live GPU work (`write_pos > extent.write_pos`) covered them.
    pub skipped_newer_gpu_write_bytes: ByteLen,
    /// Bytes skipped because an already-landed newer GPU write (`landed_write_pos > extent.write_pos`) won.
    pub skipped_newer_landing_bytes: ByteLen,
    /// Bytes skipped because `ticket.owner` no longer held an active extent with matching identity.
    pub skipped_inactive_owner_bytes: ByteLen,
    /// Bytes skipped because newer CPU writes (`epoch > guest_content_epoch`) won.
    pub skipped_cpu_overwritten_bytes: ByteLen,
}

impl LandingPlan {
    /// Total bytes skipped due to newer GPU work (either still live or already landed).
    #[must_use]
    pub const fn skipped_superseded_bytes(&self) -> ByteLen {
        ByteLen::new(
            self.skipped_newer_gpu_write_bytes
                .get()
                .saturating_add(self.skipped_newer_landing_bytes.get()),
        )
    }
}

/// Result of executing a full readback landing against a [`PageLedger`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReadbackLandingResult {
    /// Computed safe-landing copy & page disposition plan.
    pub plan: LandingPlan,
    /// Number of captured `(page, arm_gen)` tokens whose matching producer extents disarmed cleanly.
    pub disarmed_tokens: usize,
    /// Number of captured `(page, arm_gen)` tokens superseded because a newer extent replaced them.
    pub superseded_disarms: usize,
    /// Whether any landed copy touched a buffer-watched page.
    pub affected_buffers: bool,
    /// Whether any landed copy touched an image-watched page.
    pub affected_images: bool,
    /// Session-global [`ContentEpoch`] stamped by the final landed copy, if any bytes landed.
    pub latest_content_epoch: Option<ContentEpoch>,
    /// Merged host-page protection transitions after updating the ledger.
    pub protection_batch: ProtectionBatch,
}

/// Per-readback latency and eager-readback counters (`docs/architecture.md` §7.3 rule (c)).
///
/// Tracks queue wait (CPU waiting for GPU submission point) separately from host GPU wait.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReadbackWaitStats {
    /// Total CPU reads that had to wait for a `Producer` landing.
    pub wait_count: u64,
    /// Accumulated queue-wait microseconds before the GPU submission boundary.
    pub total_queue_wait_us: u64,
    /// Accumulated host-GPU execution wait microseconds.
    pub total_gpu_wait_us: u64,
    /// Peak queue-wait microseconds observed on a single synchronous readback.
    pub max_queue_wait_us: u64,
    /// Peak host-GPU wait microseconds observed on a single synchronous readback.
    pub max_gpu_wait_us: u64,
    /// Number of history-triggered eager readbacks issued (`readback_eager=history`).
    pub eager_readbacks_issued: u64,
}

impl ReadbackWaitStats {
    /// Records one synchronous readback wait with separated queue and host-GPU durations.
    pub fn record_wait(&mut self, queue_wait_us: u64, gpu_wait_us: u64) {
        self.wait_count = self.wait_count.saturating_add(1);
        self.total_queue_wait_us = self.total_queue_wait_us.saturating_add(queue_wait_us);
        self.total_gpu_wait_us = self.total_gpu_wait_us.saturating_add(gpu_wait_us);
        self.max_queue_wait_us = self.max_queue_wait_us.max(queue_wait_us);
        self.max_gpu_wait_us = self.max_gpu_wait_us.max(gpu_wait_us);
    }

    /// Records one eager readback scheduled alongside producing GPU work.
    pub const fn record_eager_readback(&mut self) {
        self.eager_readbacks_issued = self.eager_readbacks_issued.saturating_add(1);
    }
}

/// Errors returned while capturing, planning, or applying a readback landing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadbackError {
    /// Physical or staging `[base, base + len)` arithmetic overflowed `u64`.
    RangeOverflow {
        /// Base address or offset that overflowed.
        base: u64,
        /// Byte length that caused overflow.
        len: ByteLen,
    },
    /// A [`ReadbackSlice`] in a ticket had zero length.
    EmptySlice {
        /// Physical address of the empty slice.
        paddr: GuestPAddr,
    },
    /// Two requested ranges or captured slices overlapped physically.
    OverlappingRanges {
        /// Starting physical address of the earlier range/slice.
        first_paddr: GuestPAddr,
        /// Starting physical address of the overlapping range/slice.
        second_paddr: GuestPAddr,
    },
    /// Requested capture coverage contained a gap without a live producer extent `<= source_work_seq`.
    UncoveredRequestedRange {
        /// Starting physical address of the first uncovered gap.
        paddr: GuestPAddr,
        /// Byte length of the uncovered gap.
        len: ByteLen,
    },
    /// A [`LandingCopy`] exceeded the provided staging buffer slice.
    StagingOutOfBounds {
        /// Staging offset of the copy.
        offset: ByteLen,
        /// Byte length of the copy.
        len: ByteLen,
        /// Actual staging buffer byte length.
        staging_len: usize,
    },
    /// A [`LandingCopy`] exceeded the provided guest RAM slice.
    GuestRamOutOfBounds {
        /// Destination guest physical address.
        paddr: GuestPAddr,
        /// Byte length of the copy.
        len: ByteLen,
        /// Actual guest RAM byte length.
        guest_ram_len: usize,
    },
    /// A [`ProducerArmToken`] inside [`ReadbackTicket`] belonged to a different [`ProducerDomain`].
    DomainMismatch {
        /// Domain declared by the [`ReadbackTicket`].
        expected: ProducerDomain,
        /// Mismatched domain carried by a page token.
        actual: ProducerDomain,
    },
    /// A [`ProducerArmToken`] inside [`ReadbackTicket`] belonged to a different [`ProducerOwner`].
    OwnerMismatch {
        /// Owner declared by the [`ReadbackTicket`].
        expected: ProducerOwner,
        /// Mismatched owner carried by a page token.
        actual: ProducerOwner,
    },
    /// A [`ReadbackSlice`] referenced a `token_index` outside `ticket.page_tokens`.
    InvalidTokenIndex {
        /// Zero-based index of the offending slice.
        slice_index: usize,
        /// Invalid token index carried by the slice.
        token_index: usize,
        /// Actual length of `ticket.page_tokens`.
        token_count: usize,
    },
    /// A [`ReadbackSlice`] extended outside its referenced [`ProducerArmToken`]'s 4 KiB page.
    SliceOutsideTokenPage {
        /// Slice physical start address.
        paddr: GuestPAddr,
        /// Slice byte length.
        len: ByteLen,
        /// Page owned by the referenced token.
        token_page: PageIndex,
    },
    /// Two [`ProducerArmToken`]s in [`ReadbackTicket`] had the same `(page, arm_gen)` identity.
    DuplicatePageGenToken {
        /// Duplicated page index.
        page: PageIndex,
        /// Duplicated generation on `page`.
        arm_gen: u64,
    },
    /// A [`ProducerArmToken`] in `ticket.page_tokens` was not referenced by any slice.
    UnusedPageToken {
        /// Page index of the unreferenced token.
        page: PageIndex,
        /// Generation of the unreferenced token.
        arm_gen: u64,
    },
    /// A [`ProducerArmToken`] carried a [`WritePos`] strictly above `ticket.source_pos`.
    TokenWritePosExceedsCeiling {
        /// Page index of the offending token.
        page: PageIndex,
        /// Generation of the offending token.
        arm_gen: u64,
        /// Token's extent `WritePos`.
        token_write_pos: WritePos,
        /// Ticket's capture ceiling `WritePos`.
        source_pos: WritePos,
    },
    /// The readback copy fence preceded a captured producer extent's fence (`copy < producer`).
    CopyFenceBeforeProducer {
        /// Host fence assigned to the readback copy.
        copy_fence: GpuFenceSeq,
        /// Host fence of the captured producer extent.
        producer_fence: GpuFenceSeq,
    },
    /// Landing was attempted before the readback copy fence completed (`completed < required`).
    CopyFenceNotCompleted {
        /// Required host copy fence from `ticket.fence_seq`.
        required: GpuFenceSeq,
        /// Host timeline fence observed as completed.
        completed: GpuFenceSeq,
    },
    /// Underlying [`PageLedger`] rejected a page lookup or update.
    Ledger(PageLedgerError),
}

impl From<PageLedgerError> for ReadbackError {
    fn from(err: PageLedgerError) -> Self {
        Self::Ledger(err)
    }
}

type TokenSlices = (ProducerArmToken, Vec<(u64, u64)>);

impl ReadbackError {
    fn fmt_token_or_fence(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidTokenIndex {
                slice_index,
                token_index,
                token_count,
            } => write!(
                f,
                "readback slice {slice_index} token index {token_index} >= {token_count}"
            ),
            Self::SliceOutsideTokenPage {
                paddr,
                len,
                token_page,
            } => write!(
                f,
                "readback slice ({paddr}, {len}) outside token page {}",
                token_page.get()
            ),
            Self::DuplicatePageGenToken { page, arm_gen } => write!(
                f,
                "duplicate arm token (page={}, arm_gen={arm_gen})",
                page.get()
            ),
            Self::UnusedPageToken { page, arm_gen } => write!(
                f,
                "unused arm token (page={}, arm_gen={arm_gen})",
                page.get()
            ),
            Self::TokenWritePosExceedsCeiling {
                page,
                arm_gen,
                token_write_pos,
                source_pos,
            } => write!(
                f,
                "token (page={}, arm_gen={arm_gen}) write_pos {token_write_pos} > ceiling {source_pos}",
                page.get(),
            ),
            Self::CopyFenceBeforeProducer {
                copy_fence,
                producer_fence,
            } => write!(
                f,
                "readback copy fence {} < producer fence {}",
                copy_fence.get(),
                producer_fence.get(),
            ),
            Self::CopyFenceNotCompleted {
                required,
                completed,
            } => write!(
                f,
                "readback copy fence {} not completed (observed {})",
                required.get(),
                completed.get(),
            ),
            _ => Ok(()),
        }
    }
}

impl fmt::Display for ReadbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::RangeOverflow { base, len } => {
                write!(
                    f,
                    "readback range (0x{base:x}, {len}) overflows 64-bit space"
                )
            }
            Self::EmptySlice { paddr } => write!(f, "readback ticket has empty slice at {paddr}"),
            Self::OverlappingRanges {
                first_paddr,
                second_paddr,
            } => write!(
                f,
                "readback physical ranges overlap ({first_paddr} vs {second_paddr})"
            ),
            Self::UncoveredRequestedRange { paddr, len } => {
                write!(f, "readback range ({paddr}, {len}) uncovered up to ceiling")
            }
            Self::StagingOutOfBounds {
                offset,
                len,
                staging_len,
            } => write!(
                f,
                "readback staging ({offset} + {len}) exceeds {staging_len} B"
            ),
            Self::GuestRamOutOfBounds {
                paddr,
                len,
                guest_ram_len,
            } => write!(
                f,
                "readback guest ({paddr} + {len}) exceeds {guest_ram_len} B"
            ),
            Self::DomainMismatch { expected, actual } => write!(
                f,
                "readback domain mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::OwnerMismatch { expected, actual } => write!(
                f,
                "readback owner mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::Ledger(err) => write!(f, "readback ledger error: {err}"),
            Self::InvalidTokenIndex { .. }
            | Self::SliceOutsideTokenPage { .. }
            | Self::DuplicatePageGenToken { .. }
            | Self::UnusedPageToken { .. }
            | Self::TokenWritePosExceedsCeiling { .. }
            | Self::CopyFenceBeforeProducer { .. }
            | Self::CopyFenceNotCompleted { .. } => self.fmt_token_or_fence(f),
        }
    }
}

impl Error for ReadbackError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ledger(err) => Some(err),
            Self::RangeOverflow { .. }
            | Self::EmptySlice { .. }
            | Self::OverlappingRanges { .. }
            | Self::UncoveredRequestedRange { .. }
            | Self::StagingOutOfBounds { .. }
            | Self::GuestRamOutOfBounds { .. }
            | Self::DomainMismatch { .. }
            | Self::OwnerMismatch { .. }
            | Self::InvalidTokenIndex { .. }
            | Self::SliceOutsideTokenPage { .. }
            | Self::DuplicatePageGenToken { .. }
            | Self::UnusedPageToken { .. }
            | Self::TokenWritePosExceedsCeiling { .. }
            | Self::CopyFenceBeforeProducer { .. }
            | Self::CopyFenceNotCompleted { .. } => None,
        }
    }
}

/// Splits raw requested `ranges` (which may contain unproduced holes) into the sub-ranges actively
/// produced by `owner` at or below `source_pos`, preserving exact `staging_offset` mappings.
pub fn split_produced_ranges_at(
    ledger: &PageLedger,
    owner: ProducerOwner,
    ranges: &[ReadbackRange],
    source_pos: WritePos,
) -> Result<Vec<ReadbackRange>, ReadbackError> {
    let sorted = validate_requested_ranges(ranges, ledger)?;
    let mut produced = Vec::new();
    for range in sorted {
        let extents =
            ledger.owner_extents_in_range_at(owner, range.paddr, range.len, source_pos)?;
        for ext in extents {
            let offset_in_range = ext.paddr.get().saturating_sub(range.paddr.get());
            let staging_offset = range.staging_offset.get().saturating_add(offset_in_range);
            produced.push(ReadbackRange {
                paddr: ext.paddr,
                len: ext.len,
                staging_offset: ByteLen::new(staging_offset),
            });
        }
    }
    Ok(produced)
}

/// Splits raw requested `ranges` into the sub-ranges actively produced by `owner` up to the end of
/// submission `source_work_seq`, preserving exact `staging_offset` mappings.
pub fn split_produced_ranges(
    ledger: &PageLedger,
    owner: ProducerOwner,
    ranges: &[ReadbackRange],
    source_work_seq: WorkSeq,
) -> Result<Vec<ReadbackRange>, ReadbackError> {
    split_produced_ranges_at(ledger, owner, ranges, WritePos::submit_end(source_work_seq))
}

/// Builds a validated [`ReadbackTicket`] at a specific `(WorkSeq, op_ordinal)` capture cutoff
/// without mutating `ledger`, splitting each requested range by live extent generation and 4 KiB
/// page boundary while failing closed on any gap or invalid copy→producer fence ordering (`§7.3`).
pub fn build_readback_ticket_at(
    ledger: &PageLedger,
    owner: ProducerOwner,
    ranges: &[ReadbackRange],
    source_pos: WritePos,
    copy_fence_seq: GpuFenceSeq,
    guest_content_epoch: ContentEpoch,
) -> Result<ReadbackTicket, ReadbackError> {
    let sorted = validate_requested_ranges(ranges, ledger)?;
    let mut page_tokens: Vec<ProducerArmToken> = Vec::new();
    let mut token_index_map: BTreeMap<(PageIndex, u64), usize> = BTreeMap::new();
    let mut slices: Vec<ReadbackSlice> = Vec::new();

    for range in sorted {
        let range_start = range.paddr.get();
        let range_end = range_start.saturating_add(range.len.get());
        let extents =
            ledger.owner_extents_in_range_at(owner, range.paddr, range.len, source_pos)?;

        let mut cursor = range_start;
        for ext in extents {
            let ext_start = ext.paddr.get();
            let ext_end = ext.end_paddr();
            if ext_start > cursor {
                return Err(ReadbackError::UncoveredRequestedRange {
                    paddr: GuestPAddr::new(cursor),
                    len: ByteLen::new(ext_start.saturating_sub(cursor)),
                });
            }
            if copy_fence_seq.get() < ext.fence_seq.get() {
                return Err(ReadbackError::CopyFenceBeforeProducer {
                    copy_fence: copy_fence_seq,
                    producer_fence: ext.fence_seq,
                });
            }
            let start_page = PageIndex::from_paddr(ext.paddr).get();
            let end_page = ext_end.div_ceil(GUEST_PAGE_SIZE);
            for page_raw in start_page..end_page {
                let page = PageIndex::new(page_raw);
                let page_start = page_raw.saturating_mul(GUEST_PAGE_SIZE);
                let page_end = page_raw.saturating_add(1).saturating_mul(GUEST_PAGE_SIZE);
                let slice_start = ext_start.max(page_start);
                let slice_end = ext_end.min(page_end);
                let token_index =
                    *token_index_map
                        .entry((page, ext.arm_gen))
                        .or_insert_with(|| {
                            let idx = page_tokens.len();
                            page_tokens.push(ProducerArmToken {
                                page,
                                owner,
                                arm_gen: ext.arm_gen,
                                write_pos: ext.write_pos,
                                fence_seq: ext.fence_seq,
                            });
                            idx
                        });
                let slice_staging = range
                    .staging_offset
                    .get()
                    .saturating_add(slice_start.saturating_sub(range_start));
                slices.push(ReadbackSlice {
                    paddr: GuestPAddr::new(slice_start),
                    len: ByteLen::new(slice_end.saturating_sub(slice_start)),
                    staging_offset: ByteLen::new(slice_staging),
                    token_index,
                });
            }
            cursor = ext_end;
        }
        if cursor < range_end {
            return Err(ReadbackError::UncoveredRequestedRange {
                paddr: GuestPAddr::new(cursor),
                len: ByteLen::new(range_end.saturating_sub(cursor)),
            });
        }
    }

    Ok(ReadbackTicket {
        owner,
        source_pos,
        fence_seq: copy_fence_seq,
        guest_content_epoch,
        page_tokens,
        slices,
    })
}

/// Builds a validated [`ReadbackTicket`] covering up to the end of `source_work_seq` without
/// mutating `ledger` (`§7.3`).
pub fn build_readback_ticket(
    ledger: &PageLedger,
    owner: ProducerOwner,
    ranges: &[ReadbackRange],
    source_work_seq: WorkSeq,
    copy_fence_seq: GpuFenceSeq,
    guest_content_epoch: ContentEpoch,
) -> Result<ReadbackTicket, ReadbackError> {
    build_readback_ticket_at(
        ledger,
        owner,
        ranges,
        WritePos::submit_end(source_work_seq),
        copy_fence_seq,
        guest_content_epoch,
    )
}

/// Validates requested readback coverage up to `source_pos` against `ledger`, transitions covered
/// pages into `Landing(copy_fence_seq)` only after full validation succeeds, and returns the
/// captured ticket.
pub fn issue_readback_ticket_at(
    ledger: &mut PageLedger,
    owner: ProducerOwner,
    ranges: &[ReadbackRange],
    source_pos: WritePos,
    copy_fence_seq: GpuFenceSeq,
    guest_content_epoch: ContentEpoch,
) -> Result<(ReadbackTicket, ProtectionBatch), ReadbackError> {
    let ticket = build_readback_ticket_at(
        ledger,
        owner,
        ranges,
        source_pos,
        copy_fence_seq,
        guest_content_epoch,
    )?;
    let pages: Vec<PageIndex> = ticket
        .page_tokens
        .iter()
        .map(|tok| tok.page)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let batch = if pages.is_empty() {
        ProtectionBatch::default()
    } else {
        ledger.begin_landing(owner, &pages, copy_fence_seq)?
    };
    Ok((ticket, batch))
}

/// Validates requested readback coverage up to the end of `source_work_seq` against `ledger`,
/// transitions covered pages into `Landing(copy_fence_seq)` only after full validation succeeds,
/// and returns the captured ticket.
pub fn issue_readback_ticket(
    ledger: &mut PageLedger,
    owner: ProducerOwner,
    ranges: &[ReadbackRange],
    source_work_seq: WorkSeq,
    copy_fence_seq: GpuFenceSeq,
    guest_content_epoch: ContentEpoch,
) -> Result<(ReadbackTicket, ProtectionBatch), ReadbackError> {
    issue_readback_ticket_at(
        ledger,
        owner,
        ranges,
        WritePos::submit_end(source_work_seq),
        copy_fence_seq,
        guest_content_epoch,
    )
}

#[derive(Default)]
struct LandingByteAccum {
    landed: u64,
    skipped_newer_gpu: u64,
    skipped_newer_landing: u64,
    skipped_inactive_owner: u64,
    skipped_cpu: u64,
    last_copy_arm_gen: Option<u64>,
}

fn plan_captured_slice(
    owner: ProducerOwner,
    token: ProducerArmToken,
    slice: (u64, u64, u64),
    merged_cpu_writes: &[(u64, u64)],
    ledger: &PageLedger,
    plan_copies: &mut Vec<LandingCopy>,
    accum: &mut LandingByteAccum,
) -> Result<(), ReadbackError> {
    let (slice_start, slice_end, slice_staging) = slice;
    let slice_paddr = GuestPAddr::new(slice_start);
    let slice_len = ByteLen::new(slice_end.saturating_sub(slice_start));

    let active_exact = ledger.owner_exact_extent_intervals(owner, slice_paddr, slice_len, token)?;
    let live_newer =
        ledger.live_producer_intervals_above_pos(slice_paddr, slice_len, token.write_pos)?;
    let landed_newer =
        ledger.landed_write_pos_intervals_above(slice_paddr, slice_len, token.write_pos)?;

    let initial_span = [(slice_start, slice_end, slice_staging)];
    let (after_owner, dropped_inactive) = intersect_intervals(&initial_span, &active_exact);
    let (after_gpu, newer_gpu_bytes) = subtract_intervals(&after_owner, &live_newer);
    let (after_landing, dropped_landing) = subtract_intervals(&after_gpu, &landed_newer);
    let (surviving, cpu_overwritten_bytes) = subtract_intervals(&after_landing, merged_cpu_writes);

    accum.skipped_inactive_owner = accum
        .skipped_inactive_owner
        .saturating_add(dropped_inactive);
    accum.skipped_newer_gpu = accum.skipped_newer_gpu.saturating_add(newer_gpu_bytes);
    accum.skipped_newer_landing = accum.skipped_newer_landing.saturating_add(dropped_landing);
    accum.skipped_cpu = accum.skipped_cpu.saturating_add(cpu_overwritten_bytes);
    for (start, end, staging_offset) in surviving {
        let copy_len = end.saturating_sub(start);
        push_coalesced_copy(
            plan_copies,
            &mut accum.last_copy_arm_gen,
            start,
            copy_len,
            staging_offset,
            token.write_pos,
            token.arm_gen,
        );
        accum.landed = accum.landed.saturating_add(copy_len);
    }
    Ok(())
}

/// Computes a safe readback landing plan enforcing §7.3 Rule 1 (`WritePos` per extent/byte), Rule 2
/// (`ContentEpoch` per sub-range), and Rule 3 (exact token identity and coverage validation).
pub fn plan_safe_landing(
    ticket: &ReadbackTicket,
    cpu_writes: &[CpuSubrangeWrite],
    ledger: &PageLedger,
) -> Result<LandingPlan, ReadbackError> {
    let sorted_indices = validate_ticket(ticket, ledger)?;
    let merged_cpu_writes = merge_cpu_writes_after(cpu_writes, ticket.guest_content_epoch)?;
    let mut plan = LandingPlan::default();
    let mut disarm_pages = BTreeSet::new();
    let mut kept_pages = BTreeSet::new();
    let mut slices_by_token: Vec<Vec<(u64, u64)>> = vec![Vec::new(); ticket.page_tokens.len()];
    let mut accum = LandingByteAccum::default();

    for idx in sorted_indices {
        let Some(&slice) = ticket.slices.get(idx) else {
            continue;
        };
        let Some(&token) = ticket.page_tokens.get(slice.token_index) else {
            continue;
        };
        let slice_start = slice.paddr.get();
        let slice_end = slice_start.saturating_add(slice.len.get());
        if let Some(bucket) = slices_by_token.get_mut(slice.token_index) {
            bucket.push((slice_start, slice_end));
        }
        plan_captured_slice(
            ticket.owner,
            token,
            (slice_start, slice_end, slice.staging_offset.get()),
            &merged_cpu_writes,
            ledger,
            &mut plan.copies,
            &mut accum,
        )?;
    }

    let mut by_page: BTreeMap<PageIndex, Vec<TokenSlices>> = BTreeMap::new();
    for (&token, slices) in ticket.page_tokens.iter().zip(slices_by_token) {
        by_page.entry(token.page).or_default().push((token, slices));
    }

    for (page, page_token_slices) in &by_page {
        let (has_disarmable, keeps) = ledger.page_producer_disposition_after_tokens(
            *page,
            ticket.owner,
            page_token_slices,
        )?;
        if keeps {
            let _ = kept_pages.insert(*page);
        } else if has_disarmable {
            let _ = disarm_pages.insert(*page);
        }
    }

    plan.pages_to_disarm = disarm_pages.into_iter().collect();
    plan.pages_kept_producer = kept_pages.into_iter().collect();
    plan.landed_bytes = ByteLen::new(accum.landed);
    plan.skipped_newer_gpu_write_bytes = ByteLen::new(accum.skipped_newer_gpu);
    plan.skipped_newer_landing_bytes = ByteLen::new(accum.skipped_newer_landing);
    plan.skipped_inactive_owner_bytes = ByteLen::new(accum.skipped_inactive_owner);
    plan.skipped_cpu_overwritten_bytes = ByteLen::new(accum.skipped_cpu);
    Ok(plan)
}

/// Copies the surviving [`LandingCopy`] spans from `staging` into `guest_ram` atomically.
///
/// Pre-validates every slice bound before modifying `guest_ram` and uses zero unchecked indexing.
pub fn apply_landing_to_buffer(
    plan: &LandingPlan,
    staging: &[u8],
    guest_ram: &mut [u8],
) -> Result<ByteLen, ReadbackError> {
    let mut validated_bounds = Vec::with_capacity(plan.copies.len());
    for &copy in &plan.copies {
        let (src_start, src_end) = checked_slice_bounds(
            copy.staging_offset.get(),
            copy.len.get(),
            staging.len(),
            |base, len| ReadbackError::RangeOverflow { base, len },
            |staging_len| ReadbackError::StagingOutOfBounds {
                offset: copy.staging_offset,
                len: copy.len,
                staging_len,
            },
        )?;
        let (dst_start, dst_end) = checked_slice_bounds(
            copy.paddr.get(),
            copy.len.get(),
            guest_ram.len(),
            |base, len| ReadbackError::RangeOverflow { base, len },
            |guest_ram_len| ReadbackError::GuestRamOutOfBounds {
                paddr: copy.paddr,
                len: copy.len,
                guest_ram_len,
            },
        )?;
        validated_bounds.push((src_start..src_end, dst_start..dst_end, copy.len.get()));
    }

    let mut copied_total = 0_u64;
    for (src_range, dst_range, byte_len) in validated_bounds {
        if let (Some(src), Some(dst)) = (staging.get(src_range), guest_ram.get_mut(dst_range)) {
            dst.copy_from_slice(src);
            copied_total = copied_total.saturating_add(byte_len);
        }
    }

    Ok(ByteLen::new(copied_total))
}

/// Plans, validates copy fence completion, runs `apply_plan(&plan)` to copy bytes into guest
/// memory, and commits per-extent `landed_write_pos` + atomic batch token disarms against `ledger`.
///
/// Accepting a closure avoids requiring a global contiguous `&mut [u8]` slice (which would cause
/// aliasing UB in multi-threaded `viberden-host-mem` or block sparse RAM containers such as
/// `GuestSparseRam`). If validation or `apply_plan` returns `Err`, `ledger` remains untouched so
/// callers can retry safely.
pub fn complete_readback_landing_with<F>(
    ticket: &ReadbackTicket,
    completed_fence_seq: GpuFenceSeq,
    cpu_writes: &[CpuSubrangeWrite],
    ledger: &mut PageLedger,
    frame_id: Option<FrameId>,
    apply_plan: F,
) -> Result<ReadbackLandingResult, ReadbackError>
where
    F: FnOnce(&LandingPlan) -> Result<(), ReadbackError>,
{
    if completed_fence_seq.get() < ticket.fence_seq.get() {
        return Err(ReadbackError::CopyFenceNotCompleted {
            required: ticket.fence_seq,
            completed: completed_fence_seq,
        });
    }

    let plan = plan_safe_landing(ticket, cpu_writes, ledger)?;

    let copy_writes = u64::try_from(plan.copies.len())
        .map_err(|_| ReadbackError::Ledger(PageLedgerError::EpochExhausted))?;
    if ledger
        .current_content_epoch()
        .get()
        .checked_add(copy_writes)
        .is_none()
    {
        return Err(ReadbackError::Ledger(PageLedgerError::EpochExhausted));
    }

    // Group captured slices per token before copying so disarming cannot fail after the copy.
    let mut slices_by_token: Vec<Vec<(u64, u64)>> = vec![Vec::new(); ticket.page_tokens.len()];
    for &slice in &ticket.slices {
        if let Some(bucket) = slices_by_token.get_mut(slice.token_index) {
            let start = slice.paddr.get();
            let end = start.saturating_add(slice.len.get());
            bucket.push((start, end));
        }
    }
    let token_slices: Vec<(ProducerArmToken, Vec<(u64, u64)>)> = ticket
        .page_tokens
        .iter()
        .copied()
        .zip(slices_by_token)
        .collect();

    // Validate and perform the host -> guest copy BEFORE mutating the ledger so any copy failure
    // leaves producer/landing state intact for a clean retry.
    apply_plan(&plan)?;

    let mut protection_batch = ProtectionBatch::default();
    let mut affected_buffers = false;
    let mut affected_images = false;
    let mut latest_content_epoch: Option<ContentEpoch> = None;

    for &copy in &plan.copies {
        if copy.len.is_zero() {
            continue;
        }
        let outcome = ledger.record_guest_ram_write(
            copy.paddr,
            copy.len,
            EmulatorWriteKind::ReadbackLanding,
            frame_id,
        )?;
        ledger.record_landed_write_pos(copy.paddr, copy.len, copy.write_pos)?;
        if let crate::page_ledger::CpuWriteOutcome::Applied {
            affected_buffers: copy_buffers,
            affected_images: copy_images,
            latest_content_epoch: copy_epoch,
            protection_batch: write_batch,
        } = outcome
        {
            affected_buffers |= copy_buffers;
            affected_images |= copy_images;
            latest_content_epoch = Some(copy_epoch);
            protection_batch.merge_from(&write_batch);
        }
    }

    let (disarmed_tokens, superseded_disarms, disarm_batch) =
        ledger.disarm_ticket_tokens_batch(ticket.owner, &token_slices, ticket.fence_seq)?;
    protection_batch.merge_from(&disarm_batch);

    Ok(ReadbackLandingResult {
        plan,
        disarmed_tokens,
        superseded_disarms,
        affected_buffers,
        affected_images,
        latest_content_epoch,
        protection_batch,
    })
}

/// Convenience wrapper around [`complete_readback_landing_with`] for callers backed by a
/// contiguous guest RAM buffer slice (`staging -> guest_ram` via [`apply_landing_to_buffer`]).
pub fn complete_readback_landing(
    ticket: &ReadbackTicket,
    completed_fence_seq: GpuFenceSeq,
    cpu_writes: &[CpuSubrangeWrite],
    staging: &[u8],
    guest_ram: &mut [u8],
    ledger: &mut PageLedger,
    frame_id: Option<FrameId>,
) -> Result<ReadbackLandingResult, ReadbackError> {
    complete_readback_landing_with(
        ticket,
        completed_fence_seq,
        cpu_writes,
        ledger,
        frame_id,
        |plan| apply_landing_to_buffer(plan, staging, guest_ram).map(|_| ()),
    )
}

fn validate_requested_ranges(
    ranges: &[ReadbackRange],
    ledger: &PageLedger,
) -> Result<Vec<ReadbackRange>, ReadbackError> {
    let total_pages = ledger.total_guest_pages();
    let mut non_empty = Vec::with_capacity(ranges.len());
    for &range in ranges {
        if range.paddr.checked_add(range.len).is_none() {
            return Err(ReadbackError::RangeOverflow {
                base: range.paddr.get(),
                len: range.len,
            });
        }
        if range.staging_offset.checked_add(range.len).is_none() {
            return Err(ReadbackError::RangeOverflow {
                base: range.staging_offset.get(),
                len: range.len,
            });
        }
        if range.len.is_zero() {
            continue;
        }
        let range_end = range.paddr.get().saturating_add(range.len.get());
        let last_page = PageIndex::new(range_end.div_ceil(GUEST_PAGE_SIZE).saturating_sub(1));
        if last_page.get() >= total_pages {
            return Err(ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: last_page,
                total_pages,
            }));
        }
        non_empty.push(range);
    }

    non_empty.sort_unstable_by_key(|r| r.paddr.get());
    for pair in non_empty.windows(2) {
        let (Some(&first), Some(&second)) = (pair.first(), pair.get(1)) else {
            continue;
        };
        let first_end = first.paddr.get().saturating_add(first.len.get());
        if first_end > second.paddr.get() {
            return Err(ReadbackError::OverlappingRanges {
                first_paddr: first.paddr,
                second_paddr: second.paddr,
            });
        }
    }
    Ok(non_empty)
}

fn validate_ticket(
    ticket: &ReadbackTicket,
    ledger: &PageLedger,
) -> Result<Vec<usize>, ReadbackError> {
    validate_ticket_tokens(ticket, ledger.total_guest_pages())?;
    validate_ticket_slices(ticket)
}

fn validate_ticket_tokens(ticket: &ReadbackTicket, total_pages: u64) -> Result<(), ReadbackError> {
    let mut seen_tokens = BTreeSet::new();
    for &token in &ticket.page_tokens {
        if token.domain() != ticket.owner.domain() {
            return Err(ReadbackError::DomainMismatch {
                expected: ticket.owner.domain(),
                actual: token.domain(),
            });
        }
        if token.owner != ticket.owner {
            return Err(ReadbackError::OwnerMismatch {
                expected: ticket.owner,
                actual: token.owner,
            });
        }
        if token.page.get() >= total_pages {
            return Err(ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: token.page,
                total_pages,
            }));
        }
        if token.write_pos > ticket.source_pos {
            return Err(ReadbackError::TokenWritePosExceedsCeiling {
                page: token.page,
                arm_gen: token.arm_gen,
                token_write_pos: token.write_pos,
                source_pos: ticket.source_pos,
            });
        }
        if ticket.fence_seq.get() < token.fence_seq.get() {
            return Err(ReadbackError::CopyFenceBeforeProducer {
                copy_fence: ticket.fence_seq,
                producer_fence: token.fence_seq,
            });
        }
        if !seen_tokens.insert((token.page, token.arm_gen)) {
            return Err(ReadbackError::DuplicatePageGenToken {
                page: token.page,
                arm_gen: token.arm_gen,
            });
        }
    }
    Ok(())
}

fn validate_ticket_slices(ticket: &ReadbackTicket) -> Result<Vec<usize>, ReadbackError> {
    let mut used_tokens = vec![false; ticket.page_tokens.len()];
    let mut sorted_indices: Vec<usize> = Vec::with_capacity(ticket.slices.len());

    for (slice_index, &slice) in ticket.slices.iter().enumerate() {
        if slice.len.is_zero() {
            return Err(ReadbackError::EmptySlice { paddr: slice.paddr });
        }
        let Some(slice_end) = slice.paddr.get().checked_add(slice.len.get()) else {
            return Err(ReadbackError::RangeOverflow {
                base: slice.paddr.get(),
                len: slice.len,
            });
        };
        if slice.staging_offset.checked_add(slice.len).is_none() {
            return Err(ReadbackError::RangeOverflow {
                base: slice.staging_offset.get(),
                len: slice.len,
            });
        }
        let Some(&token) = ticket.page_tokens.get(slice.token_index) else {
            return Err(ReadbackError::InvalidTokenIndex {
                slice_index,
                token_index: slice.token_index,
                token_count: ticket.page_tokens.len(),
            });
        };
        let page_start = token.page.get().saturating_mul(GUEST_PAGE_SIZE);
        let page_end = token
            .page
            .get()
            .saturating_add(1)
            .saturating_mul(GUEST_PAGE_SIZE);
        if slice.paddr.get() < page_start || slice_end > page_end {
            return Err(ReadbackError::SliceOutsideTokenPage {
                paddr: slice.paddr,
                len: slice.len,
                token_page: token.page,
            });
        }
        if let Some(flag) = used_tokens.get_mut(slice.token_index) {
            *flag = true;
        }
        sorted_indices.push(slice_index);
    }

    for (&token, used) in ticket.page_tokens.iter().zip(used_tokens) {
        if !used {
            return Err(ReadbackError::UnusedPageToken {
                page: token.page,
                arm_gen: token.arm_gen,
            });
        }
    }

    sorted_indices
        .sort_unstable_by_key(|&idx| ticket.slices.get(idx).map_or(0, |slice| slice.paddr.get()));
    for pair in sorted_indices.windows(2) {
        let (Some(&i0), Some(&i1)) = (pair.first(), pair.get(1)) else {
            continue;
        };
        let (Some(&s0), Some(&s1)) = (ticket.slices.get(i0), ticket.slices.get(i1)) else {
            continue;
        };
        let s0_end = s0.paddr.get().saturating_add(s0.len.get());
        if s0_end > s1.paddr.get() {
            return Err(ReadbackError::OverlappingRanges {
                first_paddr: s0.paddr,
                second_paddr: s1.paddr,
            });
        }
    }

    Ok(sorted_indices)
}

fn merge_cpu_writes_after(
    cpu_writes: &[CpuSubrangeWrite],
    guest_content_epoch: ContentEpoch,
) -> Result<Vec<(u64, u64)>, ReadbackError> {
    let mut intervals = Vec::new();
    for &write in cpu_writes {
        let Some(end) = write.paddr.get().checked_add(write.len.get()) else {
            return Err(ReadbackError::RangeOverflow {
                base: write.paddr.get(),
                len: write.len,
            });
        };
        if write.epoch.get() > guest_content_epoch.get() && !write.len.is_zero() {
            intervals.push((write.paddr.get(), end));
        }
    }
    intervals.sort_unstable();

    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    Ok(merged)
}

fn subtract_intervals(
    spans: &[(u64, u64, u64)],
    exclusions: &[(u64, u64)],
) -> (Vec<(u64, u64, u64)>, u64) {
    let mut out = Vec::with_capacity(spans.len());
    let mut skipped_total = 0_u64;

    for &(slice_start, slice_end, slice_staging) in spans {
        let mut cursor = slice_start;
        for &(ex_start, ex_end) in exclusions {
            if ex_end <= cursor {
                continue;
            }
            if ex_start >= slice_end {
                break;
            }
            if ex_start > cursor {
                let emit_staging = slice_staging.saturating_add(cursor.saturating_sub(slice_start));
                out.push((cursor, ex_start, emit_staging));
            }
            let ov_start = cursor.max(ex_start);
            let ov_end = slice_end.min(ex_end);
            skipped_total = skipped_total.saturating_add(ov_end.saturating_sub(ov_start));
            cursor = ov_end;
            if cursor >= slice_end {
                break;
            }
        }
        if cursor < slice_end {
            let emit_staging = slice_staging.saturating_add(cursor.saturating_sub(slice_start));
            out.push((cursor, slice_end, emit_staging));
        }
    }

    (out, skipped_total)
}

fn intersect_intervals(
    spans: &[(u64, u64, u64)],
    allowed: &[(u64, u64)],
) -> (Vec<(u64, u64, u64)>, u64) {
    let mut out = Vec::with_capacity(spans.len());
    let mut skipped_total = 0_u64;

    for &(slice_start, slice_end, slice_staging) in spans {
        let mut cursor = slice_start;
        for &(al_start, al_end) in allowed {
            if al_end <= cursor {
                continue;
            }
            if al_start >= slice_end {
                break;
            }
            skipped_total = skipped_total.saturating_add(al_start.saturating_sub(cursor));
            let ov_start = cursor.max(al_start);
            let ov_end = slice_end.min(al_end);
            let emit_staging = slice_staging.saturating_add(ov_start.saturating_sub(slice_start));
            out.push((ov_start, ov_end, emit_staging));
            cursor = ov_end;
        }
        skipped_total = skipped_total.saturating_add(slice_end.saturating_sub(cursor));
    }

    (out, skipped_total)
}

fn push_coalesced_copy(
    copies: &mut Vec<LandingCopy>,
    last_arm_gen: &mut Option<u64>,
    paddr_raw: u64,
    len_raw: u64,
    staging_raw: u64,
    write_pos: WritePos,
    arm_gen: u64,
) {
    if let Some(last) = copies.last_mut()
        && *last_arm_gen == Some(arm_gen)
        && last.write_pos == write_pos
        && last.paddr.get().saturating_add(last.len.get()) == paddr_raw
        && last.staging_offset.get().saturating_add(last.len.get()) == staging_raw
    {
        last.len = ByteLen::new(last.len.get().saturating_add(len_raw));
        return;
    }
    copies.push(LandingCopy {
        paddr: GuestPAddr::new(paddr_raw),
        len: ByteLen::new(len_raw),
        staging_offset: ByteLen::new(staging_raw),
        write_pos,
    });
    *last_arm_gen = Some(arm_gen);
}

fn checked_slice_bounds(
    base: u64,
    len: u64,
    slice_len: usize,
    on_overflow: impl FnOnce(u64, ByteLen) -> ReadbackError,
    on_oob: impl FnOnce(usize) -> ReadbackError,
) -> Result<(usize, usize), ReadbackError> {
    if base.checked_add(len).is_none() {
        return Err(on_overflow(base, ByteLen::new(len)));
    }
    let Ok(start) = usize::try_from(base) else {
        return Err(on_oob(slice_len));
    };
    let Ok(len_usize) = usize::try_from(len) else {
        return Err(on_oob(slice_len));
    };
    let Some(end) = start.checked_add(len_usize) else {
        return Err(on_oob(slice_len));
    };
    if end > slice_len {
        return Err(on_oob(slice_len));
    }
    Ok((start, end))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::error::Error;

    use viberden_types::{
        BufferHandle, ByteLen, ContentEpoch, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr,
        HostPageIndex, HostPageSize, ImageHandle, PageIndex, VisibilityState, WorkSeq, WriterId,
    };

    use super::{
        CpuSubrangeWrite, LandingCopy, LandingPlan, ReadbackError, ReadbackRange, ReadbackSlice,
        ReadbackTicket, ReadbackWaitStats, apply_landing_to_buffer, build_readback_ticket,
        build_readback_ticket_at, complete_readback_landing, complete_readback_landing_with,
        issue_readback_ticket, issue_readback_ticket_at, merge_cpu_writes_after, plan_safe_landing,
        split_produced_ranges, split_produced_ranges_at,
    };
    use crate::decision::{CpuReadAction, CpuReadDecisionInput, ReadTrapMode, decide_cpu_read};
    use crate::page_ledger::{
        EmulatorWriteKind, HostPageAccess, PageLedger, PageLedgerError, PageProtectionState,
        PageRewatchConfig, ProducerArmToken, ProducerDiscardReason, ProducerDomain, ProducerOwner,
        WritePos,
    };
    use crate::write_log::{CpuWriteLogBank, extract_cpu_writes_since};

    const PAGE: u64 = GUEST_PAGE_SIZE;

    fn test_buf_prod(idx: u32) -> ProducerOwner {
        ProducerOwner::Buffer(BufferHandle::from_raw_parts(idx, 1).unwrap())
    }

    fn test_img_prod(idx: u32) -> ProducerOwner {
        ProducerOwner::Image(ImageHandle::from_raw_parts(idx, 1).unwrap())
    }

    /// Helper building a single-generation ticket across `ranges` using `page_tokens` indexed by page.
    fn manual_ticket_from_tokens(
        owner: ProducerOwner,
        source_work_seq: WorkSeq,
        fence_seq: GpuFenceSeq,
        guest_content_epoch: ContentEpoch,
        page_tokens: Vec<ProducerArmToken>,
        ranges: &[ReadbackRange],
    ) -> ReadbackTicket {
        let mut slices = Vec::new();
        for &range in ranges {
            if range.len.is_zero() {
                continue;
            }
            let r_start = range.paddr.get();
            let r_end = r_start.saturating_add(range.len.get());
            let start_p = PageIndex::from_paddr(range.paddr).get();
            let end_p = r_end.div_ceil(PAGE);
            for p_raw in start_p..end_p {
                let page = PageIndex::new(p_raw);
                let token_index = page_tokens
                    .iter()
                    .position(|t| t.page == page)
                    .expect("test helper requires matching token per page");
                let s_start = r_start.max(p_raw.saturating_mul(PAGE));
                let s_end = r_end.min(p_raw.saturating_add(1).saturating_mul(PAGE));
                let s_staging = range
                    .staging_offset
                    .get()
                    .saturating_add(s_start.saturating_sub(r_start));
                slices.push(ReadbackSlice {
                    paddr: GuestPAddr::new(s_start),
                    len: ByteLen::new(s_end.saturating_sub(s_start)),
                    staging_offset: ByteLen::new(s_staging),
                    token_index,
                });
            }
        }
        ReadbackTicket {
            owner,
            source_pos: WritePos::submit_end(source_work_seq),
            fence_seq,
            guest_content_epoch,
            page_tokens,
            slices,
        }
    }

    fn setup_b1_aliased_pair() -> (PageLedger, ReadbackTicket, ReadbackTicket) {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (buf_a, img_b) = (test_buf_prod(1), test_img_prod(2));
        let _ = ledger
            .mark_gpu_producer(
                buf_a,
                GuestPAddr::ZERO,
                ByteLen::new(128),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                img_b,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                WorkSeq::new(7),
                GpuFenceSeq::new(11),
            )
            .unwrap();
        let (ticket_a, _) = issue_readback_ticket(
            &mut ledger,
            buf_a,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(128),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(7),
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let (ticket_b, _) = issue_readback_ticket(
            &mut ledger,
            img_b,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(7),
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();
        (ledger, ticket_a, ticket_b)
    }

    fn assert_b1_final_state(ledger: &PageLedger, guest_ram: &[u8]) {
        assert!(guest_ram[..64].iter().all(|&b| b == 0xBB));
        assert!(guest_ram[64..128].iter().all(|&b| b == 0xAA));
        assert!(guest_ram[128..].iter().all(|&b| b == 0x00));
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(128),
                    WorkSeq::new(5)
                )
                .unwrap(),
            vec![(0, 64)]
        );
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(128),
                    WorkSeq::new(4)
                )
                .unwrap(),
            vec![(0, 128)]
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );
    }

    #[test]
    fn b1_aliased_owners_same_ceiling_b_first_then_a_preserves_newer_bytes() {
        let (mut ledger, ticket_a, ticket_b) = setup_b1_aliased_pair();
        let mut guest_ram = [0x00_u8; 256];
        let res_b = complete_readback_landing(
            &ticket_b,
            GpuFenceSeq::new(12),
            &[],
            &[0xBB_u8; 64],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res_b.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(res_b.plan.copies[0].work_seq(), WorkSeq::new(7));
        assert_eq!(res_b.plan.pages_kept_producer, vec![PageIndex::ZERO]);
        assert_eq!(res_b.disarmed_tokens, 1);

        let res_a = complete_readback_landing(
            &ticket_a,
            GpuFenceSeq::new(12),
            &[],
            &[0xAA_u8; 128],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res_a.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(res_a.plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(res_a.plan.skipped_newer_landing_bytes, ByteLen::new(64));
        assert_eq!(res_a.plan.skipped_superseded_bytes(), ByteLen::new(64));
        assert_eq!(res_a.plan.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(res_a.disarmed_tokens, 1);
        assert_eq!(
            res_a.plan.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(64),
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(64),
                write_pos: WritePos::new(WorkSeq::new(5), 0),
            }]
        );
        assert_b1_final_state(&ledger, &guest_ram);
    }

    #[test]
    fn b1_aliased_owners_same_ceiling_a_first_then_b_preserves_newer_bytes() {
        let (mut ledger, ticket_a, ticket_b) = setup_b1_aliased_pair();
        let mut guest_ram = [0x00_u8; 256];
        let res_a = complete_readback_landing(
            &ticket_a,
            GpuFenceSeq::new(12),
            &[],
            &[0xAA_u8; 128],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res_a.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(res_a.plan.skipped_newer_gpu_write_bytes, ByteLen::new(64));
        assert_eq!(res_a.plan.skipped_newer_landing_bytes, ByteLen::ZERO);
        assert_eq!(res_a.plan.pages_kept_producer, vec![PageIndex::ZERO]);
        assert_eq!(res_a.disarmed_tokens, 1);
        assert_eq!(
            res_a.plan.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(64),
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(64),
                write_pos: WritePos::new(WorkSeq::new(5), 0),
            }]
        );

        let res_b = complete_readback_landing(
            &ticket_b,
            GpuFenceSeq::new(12),
            &[],
            &[0xBB_u8; 64],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res_b.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(res_b.plan.copies[0].work_seq(), WorkSeq::new(7));
        assert_eq!(res_b.plan.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(res_b.disarmed_tokens, 1);
        assert_b1_final_state(&ledger, &guest_ram);
    }

    #[test]
    fn split_produced_ranges_isolates_holes_and_ceiling_without_mutating_ledger() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(40);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x400),
                ByteLen::new(0x400),
                WorkSeq::new(7),
                GpuFenceSeq::new(11),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(0x200),
                WorkSeq::new(20),
                GpuFenceSeq::new(30),
            )
            .unwrap();

        let raw_with_holes = [ReadbackRange {
            paddr: GuestPAddr::ZERO,
            len: ByteLen::new(2 * PAGE + 0x200),
            staging_offset: ByteLen::new(0x10),
        }];
        assert_eq!(
            issue_readback_ticket(
                &mut ledger,
                owner,
                &raw_with_holes,
                WorkSeq::new(7),
                GpuFenceSeq::new(12),
                ContentEpoch::ZERO,
            )
            .unwrap_err(),
            ReadbackError::UncoveredRequestedRange {
                paddr: GuestPAddr::new(PAGE),
                len: ByteLen::new(PAGE + 0x200)
            }
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        let produced =
            split_produced_ranges(&ledger, owner, &raw_with_holes, WorkSeq::new(7)).unwrap();
        assert_eq!(
            produced,
            vec![
                ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(0x400),
                    staging_offset: ByteLen::new(0x10)
                },
                ReadbackRange {
                    paddr: GuestPAddr::new(0x400),
                    len: ByteLen::new(0x400),
                    staging_offset: ByteLen::new(0x410)
                },
                ReadbackRange {
                    paddr: GuestPAddr::new(0x800),
                    len: ByteLen::new(0x800),
                    staging_offset: ByteLen::new(0x810)
                },
            ]
        );
    }

    fn cpu_read_action_on_page(ledger: &PageLedger, page: PageIndex) -> CpuReadAction {
        let snap = ledger.page_snapshot(page).unwrap();
        decide_cpu_read(CpuReadDecisionInput {
            protection_state: snap.protection_state,
            producer_fence_seq: snap.max_producer_fence_seq(),
            producer_work_seq: snap.max_producer_work_seq(),
            has_live_resources: false,
            read_trap_mode: ReadTrapMode::Owner,
        })
        .unwrap()
        .action
    }

    #[test]
    fn multi_generation_same_page_split_extent_lands_and_clears_read_trap() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(40);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x400),
                ByteLen::new(0x400),
                WorkSeq::new(7),
                GpuFenceSeq::new(11),
            )
            .unwrap();

        let (ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::new(0x10),
            }],
            WorkSeq::new(7),
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();
        assert_eq!(ticket.page_tokens.len(), 2);
        assert_eq!(ticket.slices.len(), 3);
        assert_eq!(ticket.slices[0].token_index, ticket.slices[2].token_index);
        assert_ne!(ticket.slices[0].token_index, ticket.slices[1].token_index);
        assert_eq!(
            cpu_read_action_on_page(&ledger, PageIndex::ZERO),
            CpuReadAction::WaitAndLandProducer {
                fence_seq: GpuFenceSeq::new(12),
                work_seq: WorkSeq::new(7),
            }
        );

        let mut staging = vec![0x00_u8; usize::try_from(PAGE + 0x10).unwrap()];
        staging[0x10..0x410].fill(0x11);
        staging[0x410..0x810].fill(0x22);
        staging[0x810..usize::try_from(PAGE + 0x10).unwrap()].fill(0x33);
        let mut guest_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];

        let res = complete_readback_landing(
            &ticket,
            GpuFenceSeq::new(12),
            &[],
            &staging,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        let copy = |p, l, s, w| LandingCopy {
            paddr: GuestPAddr::new(p),
            len: ByteLen::new(l),
            staging_offset: ByteLen::new(s),
            write_pos: WritePos::new(WorkSeq::new(w), 0),
        };
        assert_eq!(
            res.plan.copies,
            vec![
                copy(0, 0x400, 0x10, 5),
                copy(0x400, 0x400, 0x410, 7),
                copy(0x800, 0x800, 0x810, 5),
            ]
        );
        assert_eq!(res.plan.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(res.disarmed_tokens, 2);
        assert_eq!(res.protection_batch.transitions.len(), 1);
        assert!(guest_ram[..0x400].iter().all(|&b| b == 0x11));
        assert!(guest_ram[0x400..0x800].iter().all(|&b| b == 0x22));
        assert!(guest_ram[0x800..].iter().all(|&b| b == 0x33));
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );
        assert_eq!(
            cpu_read_action_on_page(&ledger, PageIndex::ZERO),
            CpuReadAction::ReadGuestDirect
        );
    }

    #[test]
    fn coalescing_keeps_distinct_arm_gen_separate_even_with_equal_work_seq() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(41);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(0x200),
                WorkSeq::new(9),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x200),
                WorkSeq::new(9),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let ticket = build_readback_ticket(
            &ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x400),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(9),
            GpuFenceSeq::new(2),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let plan = plan_safe_landing(&ticket, &[], &ledger).unwrap();
        assert_eq!(plan.copies.len(), 2);
        assert_eq!(plan.copies[0].paddr, GuestPAddr::ZERO);
        assert_eq!(plan.copies[1].paddr, GuestPAddr::new(0x200));
    }

    #[test]
    fn rearm_between_emission_and_landing_counts_inactive_and_keeps_new_fence_trapped() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_img_prod(42);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(0x800),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x800),
                ByteLen::new(0x800),
                WorkSeq::new(6),
                GpuFenceSeq::new(10),
            )
            .unwrap();

        let (ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(6),
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();

        // Owner re-arms lower half [0..0x800) with a newer generation before landing completes.
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(0x800),
                WorkSeq::new(15),
                GpuFenceSeq::new(20),
            )
            .unwrap();

        let staging = vec![0x5E_u8; usize::try_from(PAGE).unwrap()];
        let mut guest_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        let res = complete_readback_landing(
            &ticket,
            GpuFenceSeq::new(12),
            &[],
            &staging,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::new(0x800));
        assert_eq!(res.plan.skipped_inactive_owner_bytes, ByteLen::new(0x800));
        assert_eq!(res.plan.pages_to_disarm, Vec::<PageIndex>::new());
        assert_eq!(res.plan.pages_kept_producer, vec![PageIndex::ZERO]);
        assert_eq!(res.disarmed_tokens, 1);
        assert_eq!(res.superseded_disarms, 1);
        assert!(guest_ram[..0x800].iter().all(|&b| b == 0x00));
        assert!(guest_ram[0x800..].iter().all(|&b| b == 0x5E));

        // Page stays Producer with the new fence (20) so a subsequent CPU read waits on fence 20.
        let snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap.protection_state, PageProtectionState::Producer);
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::NoAccess
        );
        let next_read = decide_cpu_read(CpuReadDecisionInput {
            protection_state: snap.protection_state,
            producer_fence_seq: snap.max_producer_fence_seq(),
            producer_work_seq: snap.max_producer_work_seq(),
            has_live_resources: false,
            read_trap_mode: ReadTrapMode::Owner,
        })
        .unwrap();
        assert_eq!(
            next_read.action,
            CpuReadAction::WaitAndLandProducer {
                fence_seq: GpuFenceSeq::new(20),
                work_seq: WorkSeq::new(15),
            }
        );
    }

    #[test]
    fn rule1_keeps_page_producer_when_newer_work_seq_supersedes_readback() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_img_prod(0);
        let (tokens_10, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        // Page 1 receives newer GPU write at WorkSeq 11, while page 0 stays at WorkSeq 10.
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(11),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let ranges = [ReadbackRange {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(2 * PAGE),
            staging_offset: ByteLen::ZERO,
        }];

        // Ticket captured at WorkSeq(10): page 0 lands; page 1's gen was replaced -> inactive owner.
        let ticket_10 = manual_ticket_from_tokens(
            owner,
            WorkSeq::new(10),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
            tokens_10,
            &ranges,
        );
        let plan_10 = plan_safe_landing(&ticket_10, &[], &ledger).unwrap();
        assert_eq!(plan_10.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(plan_10.pages_kept_producer, vec![PageIndex::new(1)]);
        assert_eq!(plan_10.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(plan_10.skipped_inactive_owner_bytes, ByteLen::new(PAGE));
        assert_eq!(plan_10.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(plan_10.skipped_newer_landing_bytes, ByteLen::ZERO);
        assert_eq!(plan_10.skipped_cpu_overwritten_bytes, ByteLen::ZERO);
        assert_eq!(
            plan_10.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
                write_pos: WritePos::new(WorkSeq::new(10), 0),
            }]
        );

        // Fresh capture at ceiling WorkSeq(11) captures both pages with their distinct extent WorkSeqs
        // (10 on page 0, 11 on page 1), so copies stay separate instead of coalescing across WorkSeq.
        let ticket_11 = build_readback_ticket(
            &ledger,
            owner,
            &ranges,
            WorkSeq::new(11),
            GpuFenceSeq::new(2),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let plan_11 = plan_safe_landing(&ticket_11, &[], &ledger).unwrap();
        assert_eq!(
            plan_11.pages_to_disarm,
            vec![PageIndex::ZERO, PageIndex::new(1)]
        );
        assert_eq!(plan_11.pages_kept_producer, Vec::<PageIndex>::new());
        assert_eq!(plan_11.landed_bytes, ByteLen::new(2 * PAGE));
        assert_eq!(
            plan_11.copies,
            vec![
                LandingCopy {
                    paddr: GuestPAddr::new(0),
                    len: ByteLen::new(PAGE),
                    staging_offset: ByteLen::ZERO,
                    write_pos: WritePos::new(WorkSeq::new(10), 0),
                },
                LandingCopy {
                    paddr: GuestPAddr::new(PAGE),
                    len: ByteLen::new(PAGE),
                    staging_offset: ByteLen::new(PAGE),
                    write_pos: WritePos::new(WorkSeq::new(11), 0),
                },
            ]
        );
    }

    #[test]
    fn rule2_subtracts_only_newer_cpu_writes_and_preserves_staging_offsets() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(0);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let ranges = [
            ReadbackRange {
                paddr: GuestPAddr::new(0x100),
                len: ByteLen::ZERO,
                staging_offset: ByteLen::ZERO,
            },
            ReadbackRange {
                paddr: GuestPAddr::new(0x100),
                len: ByteLen::new(0x400),
                staging_offset: ByteLen::new(0x40),
            },
        ];

        let cpu_writes = [
            // Epoch <= guest_content_epoch(10): must be IGNORED!
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x100),
                len: ByteLen::new(0x80),
                epoch: ContentEpoch::new(10),
            },
            // Overlapping unsorted newer writes (> 10) carving an interior hole [0x200..0x380).
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x280),
                len: ByteLen::new(0x100),
                epoch: ContentEpoch::new(12),
            },
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x200),
                len: ByteLen::new(0x100),
                epoch: ContentEpoch::new(11),
            },
        ];

        let ticket = build_readback_ticket(
            &ledger,
            owner,
            &ranges,
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::new(10),
        )
        .unwrap();
        let plan = plan_safe_landing(&ticket, &cpu_writes, &ledger).unwrap();

        // Range [0x100..0x500) minus [0x200..0x380) leaves [0x100..0x200) and [0x380..0x500).
        assert_eq!(plan.landed_bytes, ByteLen::new(0x280));
        assert_eq!(plan.skipped_cpu_overwritten_bytes, ByteLen::new(0x180));
        assert_eq!(
            plan.copies,
            vec![
                LandingCopy {
                    paddr: GuestPAddr::new(0x100),
                    len: ByteLen::new(0x100),
                    staging_offset: ByteLen::new(0x40),
                    write_pos: WritePos::new(WorkSeq::new(5), 0),
                },
                LandingCopy {
                    paddr: GuestPAddr::new(0x380),
                    len: ByteLen::new(0x180),
                    staging_offset: ByteLen::new(0x2c0),
                    write_pos: WritePos::new(WorkSeq::new(5), 0),
                },
            ]
        );

        let mut staging = vec![0xAA_u8; 0x500];
        staging[0x40..0x140].fill(0x11);
        staging[0x2c0..0x440].fill(0x22);
        let mut guest_ram = vec![0xCC_u8; 0x1000];

        let copied = apply_landing_to_buffer(&plan, &staging, &mut guest_ram).unwrap();
        assert_eq!(copied, ByteLen::new(0x280));
        assert!(guest_ram[0x100..0x200].iter().all(|&b| b == 0x11));
        assert!(guest_ram[0x200..0x380].iter().all(|&b| b == 0xCC));
        assert!(guest_ram[0x380..0x500].iter().all(|&b| b == 0x22));
    }

    #[test]
    fn complete_readback_landing_updates_ledger_and_respects_sibling_producers() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();

        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(4),
            )
            .unwrap();
        // Page 1 also has an active ImageProducer; page 0 only has BufferProducer.
        let _ = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(21),
                GpuFenceSeq::new(5),
            )
            .unwrap();

        let (ticket, _) = issue_readback_ticket(
            &mut ledger,
            test_buf_prod(0),
            &[ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(20),
            GpuFenceSeq::new(4),
            ContentEpoch::ZERO,
        )
        .unwrap();

        let staging = vec![0x22_u8; usize::try_from(2 * PAGE).unwrap()];
        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        let result = complete_readback_landing(
            &ticket,
            GpuFenceSeq::new(4),
            &[],
            &staging,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert!(
            guest_ram[..usize::try_from(PAGE).unwrap()]
                .iter()
                .all(|&b| b == 0x22)
        );
        assert!(
            guest_ram[usize::try_from(PAGE).unwrap()..]
                .iter()
                .all(|&b| b == 0x00)
        );
        assert_eq!(result.plan.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(
            result.plan.skipped_newer_gpu_write_bytes,
            ByteLen::new(PAGE)
        );
        assert_eq!(result.disarmed_tokens, 2);
        assert_eq!(result.superseded_disarms, 0);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().visibility,
            VisibilityState::GuestAuthoritative
        );
        assert_eq!(
            ledger.page_snapshot(PageIndex::ZERO).unwrap().content_epoch,
            ContentEpoch::new(1)
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::new(1)),
            HostPageAccess::NoAccess
        );
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
    }

    #[test]
    fn complete_readback_landing_keeps_superseded_and_disarms_overwritten_pages() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_img_prod(0);

        let (tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        // Supersede page 1 with a newer GPU write of the same owner.
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(12),
                GpuFenceSeq::new(3),
            )
            .unwrap();

        let ticket = manual_ticket_from_tokens(
            owner,
            WorkSeq::new(10),
            GpuFenceSeq::new(2),
            ContentEpoch::new(1),
            tokens,
            &[ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        );
        // Full CPU overwrite on page 0 -> 0 bytes landed, yet page 0 still disarms while page 1 stays Producer.
        let cpu_writes = [CpuSubrangeWrite {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(PAGE),
            epoch: ContentEpoch::new(2),
        }];

        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        let res = complete_readback_landing(
            &ticket,
            GpuFenceSeq::new(2),
            &cpu_writes,
            &[],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(res.plan.skipped_cpu_overwritten_bytes, ByteLen::new(PAGE));
        assert_eq!(res.plan.skipped_inactive_owner_bytes, ByteLen::new(PAGE));
        assert_eq!(res.plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(res.plan.skipped_newer_landing_bytes, ByteLen::ZERO);
        assert_eq!(res.disarmed_tokens, 1);
        assert_eq!(res.superseded_disarms, 1);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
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
    }

    #[test]
    fn wait_stats_and_overflow_guards_behave_cleanly() {
        let mut stats = ReadbackWaitStats::default();
        stats.record_wait(900, 2000);
        stats.record_wait(300, 3500);
        stats.record_eager_readback();
        assert_eq!(stats.wait_count, 2);
        assert_eq!(stats.total_queue_wait_us, 1200);
        assert_eq!(stats.total_gpu_wait_us, 5500);
        assert_eq!(stats.max_queue_wait_us, 900);
        assert_eq!(stats.max_gpu_wait_us, 3500);
        assert_eq!(stats.eager_readbacks_issued, 1);

        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (tok, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let err_paddr_ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_pos: WritePos::submit_end(WorkSeq::new(1)),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tok.clone(),
            slices: vec![ReadbackSlice {
                paddr: GuestPAddr::new(u64::MAX - 4),
                len: ByteLen::new(16),
                staging_offset: ByteLen::ZERO,
                token_index: 0,
            }],
        };
        let err_paddr = plan_safe_landing(&err_paddr_ticket, &[], &ledger).unwrap_err();
        assert!(matches!(err_paddr, ReadbackError::RangeOverflow { .. }));

        let err_staging_ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_pos: WritePos::submit_end(WorkSeq::new(1)),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tok,
            slices: vec![ReadbackSlice {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(16),
                staging_offset: ByteLen::new(u64::MAX - 4),
                token_index: 0,
            }],
        };
        let err_staging = plan_safe_landing(&err_staging_ticket, &[], &ledger).unwrap_err();
        assert!(matches!(err_staging, ReadbackError::RangeOverflow { .. }));
        assert!(err_paddr.source().is_none());
        assert_ne!(err_paddr.to_string(), "");

        // Overflow on capture/split request ranges is also rejected.
        assert!(matches!(
            split_produced_ranges(
                &ledger,
                test_buf_prod(0),
                &[ReadbackRange {
                    paddr: GuestPAddr::new(u64::MAX - 4),
                    len: ByteLen::new(16),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(1),
            )
            .unwrap_err(),
            ReadbackError::RangeOverflow { .. }
        ));
        assert!(matches!(
            split_produced_ranges(
                &ledger,
                test_buf_prod(0),
                &[ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(16),
                    staging_offset: ByteLen::new(u64::MAX - 4),
                }],
                WorkSeq::new(1),
            )
            .unwrap_err(),
            ReadbackError::RangeOverflow { .. }
        ));
    }

    #[test]
    fn apply_landing_rejects_oob_atomically() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(0);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let valid_ticket = build_readback_ticket(
            &ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(16),
            }],
            WorkSeq::new(1),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let valid_plan = plan_safe_landing(&valid_ticket, &[], &ledger).unwrap();

        let mut guest_ram = [0xEE_u8; 128];
        assert_eq!(
            apply_landing_to_buffer(&valid_plan, &[0_u8; 32], &mut guest_ram).unwrap_err(),
            ReadbackError::StagingOutOfBounds {
                offset: ByteLen::new(16),
                len: ByteLen::new(64),
                staging_len: 32
            }
        );
        let mut small_ram = [0xEE_u8; 32];
        assert_eq!(
            apply_landing_to_buffer(&valid_plan, &[0x12_u8; 128], &mut small_ram).unwrap_err(),
            ReadbackError::GuestRamOutOfBounds {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                guest_ram_len: 32
            }
        );
        assert!(small_ram.iter().all(|&b| b == 0xEE));
    }

    #[test]
    fn readback_error_display_and_source_cover_all_variants() {
        let ledger_err = ReadbackError::from(PageLedgerError::EmptyRange);
        assert!(ledger_err.source().is_some());
        assert_ne!(ledger_err.to_string(), "");

        let non_ledger_errors = [
            ReadbackError::RangeOverflow {
                base: 1,
                len: ByteLen::new(2),
            },
            ReadbackError::EmptySlice {
                paddr: GuestPAddr::ZERO,
            },
            ReadbackError::OverlappingRanges {
                first_paddr: GuestPAddr::ZERO,
                second_paddr: GuestPAddr::new(4),
            },
            ReadbackError::UncoveredRequestedRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(8),
            },
            ReadbackError::StagingOutOfBounds {
                offset: ByteLen::ZERO,
                len: ByteLen::new(4),
                staging_len: 2,
            },
            ReadbackError::GuestRamOutOfBounds {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(4),
                guest_ram_len: 2,
            },
            ReadbackError::DomainMismatch {
                expected: ProducerDomain::BufferProducer,
                actual: ProducerDomain::ImageProducer,
            },
            ReadbackError::OwnerMismatch {
                expected: test_buf_prod(1),
                actual: test_buf_prod(2),
            },
            ReadbackError::InvalidTokenIndex {
                slice_index: 0,
                token_index: 1,
                token_count: 1,
            },
            ReadbackError::SliceOutsideTokenPage {
                paddr: GuestPAddr::new(PAGE),
                len: ByteLen::new(4),
                token_page: PageIndex::ZERO,
            },
            ReadbackError::DuplicatePageGenToken {
                page: PageIndex::ZERO,
                arm_gen: 1,
            },
            ReadbackError::UnusedPageToken {
                page: PageIndex::ZERO,
                arm_gen: 1,
            },
            ReadbackError::TokenWritePosExceedsCeiling {
                page: PageIndex::ZERO,
                arm_gen: 1,
                token_write_pos: WritePos::new(WorkSeq::new(8), 2),
                source_pos: WritePos::new(WorkSeq::new(5), 1),
            },
            ReadbackError::CopyFenceBeforeProducer {
                copy_fence: GpuFenceSeq::new(1),
                producer_fence: GpuFenceSeq::new(2),
            },
            ReadbackError::CopyFenceNotCompleted {
                required: GpuFenceSeq::new(5),
                completed: GpuFenceSeq::new(4),
            },
        ];
        for err in non_ledger_errors {
            assert!(err.source().is_none());
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn ticket_validation_rejects_domain_owner_and_oob_page_atomically() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (owner_a, owner_b, owner_img) = (test_buf_prod(1), test_buf_prod(2), test_img_prod(3));
        let (a_tokens, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let (b_tokens, _) = ledger
            .mark_gpu_producer(
                owner_b,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(6),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let (img_tokens, _) = ledger
            .mark_gpu_producer_at(
                owner_img,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WritePos::new(WorkSeq::new(5), 1),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let one_slice = |tok: ProducerArmToken, paddr: u64| ReadbackTicket {
            owner: owner_a,
            source_pos: WritePos::submit_end(WorkSeq::new(5)),
            fence_seq: GpuFenceSeq::new(10),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![tok],
            slices: vec![ReadbackSlice {
                paddr: GuestPAddr::new(paddr),
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
                token_index: 0,
            }],
        };

        let mut guest_ram = vec![0_u8; usize::try_from(PAGE).unwrap()];
        assert_eq!(
            complete_readback_landing(
                &one_slice(img_tokens[0], 0),
                GpuFenceSeq::new(10),
                &[],
                &[],
                &mut guest_ram,
                &mut ledger,
                None,
            )
            .unwrap_err(),
            ReadbackError::DomainMismatch {
                expected: ProducerDomain::BufferProducer,
                actual: ProducerDomain::ImageProducer,
            }
        );
        assert_eq!(
            plan_safe_landing(&one_slice(b_tokens[0], 0), &[], &ledger).unwrap_err(),
            ReadbackError::OwnerMismatch {
                expected: owner_a,
                actual: owner_b,
            }
        );
        let mut oob_tok = a_tokens[0];
        oob_tok.page = PageIndex::new(4);
        assert_eq!(
            plan_safe_landing(&one_slice(oob_tok, 4 * PAGE), &[], &ledger).unwrap_err(),
            ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(4),
                total_pages: 4,
            })
        );
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::ZERO);
    }

    #[test]
    fn ticket_and_capture_reject_ceiling_and_fence_order_violations_atomically() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner_a = test_buf_prod(1);
        let (a_tokens, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let one_slice = |ceil: u64, fence: u64| ReadbackTicket {
            owner: owner_a,
            source_pos: WritePos::submit_end(WorkSeq::new(ceil)),
            fence_seq: GpuFenceSeq::new(fence),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![a_tokens[0]],
            slices: vec![ReadbackSlice {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
                token_index: 0,
            }],
        };

        assert_eq!(
            plan_safe_landing(&one_slice(4, 10), &[], &ledger).unwrap_err(),
            ReadbackError::TokenWritePosExceedsCeiling {
                page: PageIndex::ZERO,
                arm_gen: a_tokens[0].arm_gen,
                token_write_pos: WritePos::new(WorkSeq::new(5), 0),
                source_pos: WritePos::submit_end(WorkSeq::new(4)),
            }
        );
        assert_eq!(
            build_readback_ticket(
                &ledger,
                owner_a,
                &[ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(5),
                GpuFenceSeq::new(9),
                ContentEpoch::ZERO,
            )
            .unwrap_err(),
            ReadbackError::CopyFenceBeforeProducer {
                copy_fence: GpuFenceSeq::new(9),
                producer_fence: GpuFenceSeq::new(10),
            }
        );
        assert_eq!(
            plan_safe_landing(&one_slice(5, 9), &[], &ledger).unwrap_err(),
            ReadbackError::CopyFenceBeforeProducer {
                copy_fence: GpuFenceSeq::new(9),
                producer_fence: GpuFenceSeq::new(10),
            }
        );
        let mut guest_ram = vec![0_u8; 64];
        assert_eq!(
            complete_readback_landing(
                &one_slice(5, 12),
                GpuFenceSeq::new(11),
                &[],
                &[0x11; 64],
                &mut guest_ram,
                &mut ledger,
                None,
            )
            .unwrap_err(),
            ReadbackError::CopyFenceNotCompleted {
                required: GpuFenceSeq::new(12),
                completed: GpuFenceSeq::new(11),
            }
        );
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::ZERO);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
    }

    #[test]
    fn ticket_validation_rejects_dup_unused_empty_oob_and_bad_index_slices() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner_a = test_buf_prod(1);
        let (a_tokens, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let mk = |toks: Vec<ProducerArmToken>, slices: Vec<ReadbackSlice>| ReadbackTicket {
            owner: owner_a,
            source_pos: WritePos::submit_end(WorkSeq::new(5)),
            fence_seq: GpuFenceSeq::new(10),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: toks,
            slices,
        };
        let sl = |paddr, len, token_index| ReadbackSlice {
            paddr: GuestPAddr::new(paddr),
            len: ByteLen::new(len),
            staging_offset: ByteLen::ZERO,
            token_index,
        };

        assert_eq!(
            plan_safe_landing(
                &mk(vec![a_tokens[0], a_tokens[0]], vec![sl(0, 64, 0)]),
                &[],
                &ledger
            )
            .unwrap_err(),
            ReadbackError::DuplicatePageGenToken {
                page: PageIndex::ZERO,
                arm_gen: a_tokens[0].arm_gen
            }
        );
        assert_eq!(
            plan_safe_landing(&mk(a_tokens.clone(), vec![sl(0, 64, 0)]), &[], &ledger).unwrap_err(),
            ReadbackError::UnusedPageToken {
                page: PageIndex::new(1),
                arm_gen: a_tokens[1].arm_gen
            }
        );
        assert_eq!(
            plan_safe_landing(&mk(vec![a_tokens[0]], vec![sl(0, 0, 0)]), &[], &ledger).unwrap_err(),
            ReadbackError::EmptySlice {
                paddr: GuestPAddr::ZERO
            }
        );
        assert_eq!(
            plan_safe_landing(&mk(vec![a_tokens[0]], vec![sl(0, 64, 1)]), &[], &ledger)
                .unwrap_err(),
            ReadbackError::InvalidTokenIndex {
                slice_index: 0,
                token_index: 1,
                token_count: 1
            }
        );
        assert_eq!(
            plan_safe_landing(
                &mk(vec![a_tokens[0]], vec![sl(PAGE - 32, 64, 0)]),
                &[],
                &ledger
            )
            .unwrap_err(),
            ReadbackError::SliceOutsideTokenPage {
                paddr: GuestPAddr::new(PAGE - 32),
                len: ByteLen::new(64),
                token_page: PageIndex::ZERO
            }
        );
        assert_eq!(
            plan_safe_landing(
                &mk(vec![a_tokens[1]], vec![sl(PAGE - 32, 32, 0)]),
                &[],
                &ledger
            )
            .unwrap_err(),
            ReadbackError::SliceOutsideTokenPage {
                paddr: GuestPAddr::new(PAGE - 32),
                len: ByteLen::new(32),
                token_page: PageIndex::new(1)
            }
        );
    }

    #[test]
    fn build_readback_ticket_accepts_adjacent_non_overlapping_ranges() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(19);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let adjacent = build_readback_ticket(
            &ledger,
            owner,
            &[
                ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                },
                ReadbackRange {
                    paddr: GuestPAddr::new(64),
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::new(64),
                },
            ],
            WorkSeq::new(5),
            GpuFenceSeq::new(10),
            ContentEpoch::ZERO,
        )
        .unwrap();
        assert_eq!(adjacent.slices.len(), 2);
    }

    #[test]
    fn ticket_and_capture_reject_overlaps_and_leading_gaps() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner_a = test_buf_prod(1);
        let (a_tokens, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();

        assert_eq!(
            build_readback_ticket(
                &ledger,
                owner_a,
                &[
                    ReadbackRange {
                        paddr: GuestPAddr::ZERO,
                        len: ByteLen::new(128),
                        staging_offset: ByteLen::ZERO,
                    },
                    ReadbackRange {
                        paddr: GuestPAddr::new(64),
                        len: ByteLen::new(128),
                        staging_offset: ByteLen::new(128),
                    },
                ],
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
                ContentEpoch::ZERO,
            )
            .unwrap_err(),
            ReadbackError::OverlappingRanges {
                first_paddr: GuestPAddr::ZERO,
                second_paddr: GuestPAddr::new(64),
            }
        );

        let overlap_slices = ReadbackTicket {
            owner: owner_a,
            source_pos: WritePos::submit_end(WorkSeq::new(5)),
            fence_seq: GpuFenceSeq::new(10),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![a_tokens[0]],
            slices: vec![
                ReadbackSlice {
                    paddr: GuestPAddr::new(64),
                    len: ByteLen::new(128),
                    staging_offset: ByteLen::new(128),
                    token_index: 0,
                },
                ReadbackSlice {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(128),
                    staging_offset: ByteLen::ZERO,
                    token_index: 0,
                },
            ],
        };
        assert_eq!(
            plan_safe_landing(&overlap_slices, &[], &ledger).unwrap_err(),
            ReadbackError::OverlappingRanges {
                first_paddr: GuestPAddr::ZERO,
                second_paddr: GuestPAddr::new(64),
            }
        );

        let owner_gap = test_buf_prod(9);
        let _ = ledger
            .mark_gpu_producer_at(
                owner_gap,
                GuestPAddr::new(0x100),
                ByteLen::new(0x100),
                WritePos::new(WorkSeq::new(5), 1),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        assert_eq!(
            build_readback_ticket(
                &ledger,
                owner_gap,
                &[ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(0x200),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
                ContentEpoch::ZERO,
            )
            .unwrap_err(),
            ReadbackError::UncoveredRequestedRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x100),
            }
        );
    }

    #[test]
    fn tampered_token_work_seq_or_fence_seq_counts_as_inactive_owner() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner_a = test_buf_prod(1);
        let (a_tokens, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();

        let mut tampered_ws = a_tokens[0];
        tampered_ws.write_pos = WritePos::new(WorkSeq::new(4), 0);
        let mut tampered_ord = a_tokens[0];
        tampered_ord.write_pos = WritePos::new(WorkSeq::new(5), 1);
        let mut tampered_fence = a_tokens[0];
        tampered_fence.fence_seq = GpuFenceSeq::new(9);
        for tok in [tampered_ws, tampered_ord, tampered_fence] {
            let t = ReadbackTicket {
                owner: owner_a,
                source_pos: WritePos::submit_end(WorkSeq::new(5)),
                fence_seq: GpuFenceSeq::new(10),
                guest_content_epoch: ContentEpoch::ZERO,
                page_tokens: vec![tok],
                slices: vec![ReadbackSlice {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                    token_index: 0,
                }],
            };
            let plan = plan_safe_landing(&t, &[], &ledger).unwrap();
            assert_eq!(plan.landed_bytes, ByteLen::ZERO);
            assert_eq!(plan.skipped_inactive_owner_bytes, ByteLen::new(64));
        }
    }

    #[test]
    fn merge_cpu_writes_after_merges_adjacent_and_plan_allows_disarmed_high_work_seq() {
        let writes = [
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x100),
                len: ByteLen::new(0x100),
                epoch: ContentEpoch::new(3),
            },
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x200),
                len: ByteLen::new(0x100),
                epoch: ContentEpoch::new(3),
            },
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x400),
                len: ByteLen::new(0x100),
                epoch: ContentEpoch::new(3),
            },
        ];
        assert_eq!(
            merge_cpu_writes_after(&writes, ContentEpoch::new(2)).unwrap(),
            vec![(0x100, 0x300), (0x400, 0x500)]
        );

        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner0 = test_buf_prod(0);
        let _ = ledger
            .mark_gpu_producer(
                owner0,
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(1),
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger.discard_producer_owner_for_recovery(
            test_buf_prod(1),
            ProducerDiscardReason::PolicyEvictionRecovery,
        );

        let ticket = build_readback_ticket(
            &ledger,
            owner0,
            &[ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(10),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let plan = plan_safe_landing(&ticket, &[], &ledger).unwrap();
        assert_eq!(plan.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(plan.skipped_inactive_owner_bytes, ByteLen::ZERO);
        assert_eq!(plan.pages_kept_producer, Vec::new());
        assert_eq!(plan.pages_to_disarm, vec![PageIndex::ZERO]);

        let _ = ledger.discard_producer_owner_for_recovery(
            owner0,
            ProducerDiscardReason::PolicyEvictionRecovery,
        );
        let inactive_plan = plan_safe_landing(&ticket, &[], &ledger).unwrap();
        assert_eq!(inactive_plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(
            inactive_plan.skipped_inactive_owner_bytes,
            ByteLen::new(PAGE)
        );
        assert_eq!(inactive_plan.pages_kept_producer, Vec::new());
        assert_eq!(inactive_plan.pages_to_disarm, Vec::new());
    }

    #[test]
    fn rule2_boundary_writes_and_exact_fit_landing_buffers_preserve_exact_slices() {
        let mut ledger = PageLedger::new(
            1,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(0);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let ranges = [ReadbackRange {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(0x600),
            staging_offset: ByteLen::ZERO,
        }];
        let cpu_writes = [
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x0000),
                len: ByteLen::new(0x0100),
                epoch: ContentEpoch::new(2),
            },
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x0200),
                len: ByteLen::new(0x0100),
                epoch: ContentEpoch::new(2),
            },
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x0500),
                len: ByteLen::new(0x0100),
                epoch: ContentEpoch::new(2),
            },
        ];

        let ticket = build_readback_ticket(
            &ledger,
            owner,
            &ranges,
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::new(1),
        )
        .unwrap();
        let plan = plan_safe_landing(&ticket, &cpu_writes, &ledger).unwrap();
        assert_eq!(plan.landed_bytes, ByteLen::new(0x300));
        assert_eq!(plan.skipped_cpu_overwritten_bytes, ByteLen::new(0x300));
        assert_eq!(
            plan.copies,
            vec![
                LandingCopy {
                    paddr: GuestPAddr::new(0x100),
                    len: ByteLen::new(0x100),
                    staging_offset: ByteLen::new(0x100),
                    write_pos: WritePos::new(WorkSeq::new(5), 0),
                },
                LandingCopy {
                    paddr: GuestPAddr::new(0x300),
                    len: ByteLen::new(0x200),
                    staging_offset: ByteLen::new(0x300),
                    write_pos: WritePos::new(WorkSeq::new(5), 0),
                },
            ]
        );

        let exact_plan = LandingPlan {
            copies: vec![LandingCopy {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(16),
                write_pos: WritePos::new(WorkSeq::new(5), 0),
            }],
            landed_bytes: ByteLen::new(64),
            ..LandingPlan::default()
        };
        let staging = [0x5A_u8; 80];
        let mut guest_ram = [0_u8; 64];
        let applied = apply_landing_to_buffer(&exact_plan, &staging, &mut guest_ram).unwrap();
        assert_eq!(applied, ByteLen::new(64));
        assert_eq!(guest_ram, [0x5A_u8; 64]);
    }

    fn push_trapped_cpu_write(
        ledger: &mut PageLedger,
        write_log: &mut CpuWriteLogBank,
        paddr: GuestPAddr,
        len: u64,
    ) -> ContentEpoch {
        let outcome = ledger
            .record_guest_ram_write(
                paddr,
                ByteLen::new(len),
                EmulatorWriteKind::CpuTrapWrite,
                None,
            )
            .unwrap();
        assert!(matches!(
            outcome,
            crate::page_ledger::CpuWriteOutcome::Applied { .. }
        ));
        let crate::page_ledger::CpuWriteOutcome::Applied {
            latest_content_epoch,
            ..
        } = outcome
        else {
            return ContentEpoch::ZERO;
        };
        write_log
            .push(
                WriterId::CpuCore(0),
                paddr,
                ByteLen::new(len),
                latest_content_epoch,
            )
            .unwrap();
        latest_content_epoch
    }

    #[test]
    fn multipage_global_content_epoch_preserves_cpu_write_on_previously_untouched_page() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let mut write_log = CpuWriteLogBank::new(2, 16).unwrap();
        write_log.register_writer(WriterId::CpuCore(0)).unwrap();

        for _ in 0..5_u64 {
            let _ = push_trapped_cpu_write(&mut ledger, &mut write_log, GuestPAddr::new(0x200), 32);
        }
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::new(5));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .content_epoch,
            ContentEpoch::ZERO
        );

        let ticket_epoch = ledger.current_content_epoch();
        let p1_write_addr = GuestPAddr::new(PAGE + 0x100);
        let p1_epoch = push_trapped_cpu_write(&mut ledger, &mut write_log, p1_write_addr, 0x80);
        assert_eq!(p1_epoch, ContentEpoch::new(6));

        let owner = test_buf_prod(0);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let mut drained = Vec::new();
        let _ = write_log.drain_all_in_order(|entry| {
            drained.push(entry);
            std::ops::ControlFlow::Continue(())
        });
        let newer_writes = extract_cpu_writes_since(&drained, ticket_epoch);
        assert_eq!(
            newer_writes,
            vec![CpuSubrangeWrite {
                paddr: p1_write_addr,
                len: ByteLen::new(0x80),
                epoch: ContentEpoch::new(6),
            }]
        );

        let (ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(10),
            GpuFenceSeq::new(2),
            ticket_epoch,
        )
        .unwrap();

        let page_len = usize::try_from(PAGE).unwrap();
        let staging = vec![0x11_u8; 2 * page_len];
        let mut guest_ram = vec![0x00_u8; 2 * page_len];
        guest_ram[(page_len + 0x100)..(page_len + 0x180)].fill(0xEE);

        let result = complete_readback_landing(
            &ticket,
            GpuFenceSeq::new(2),
            &newer_writes,
            &staging,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(result.plan.landed_bytes, ByteLen::new(2 * PAGE - 0x80));
        assert_eq!(
            result.plan.skipped_cpu_overwritten_bytes,
            ByteLen::new(0x80)
        );
        assert!(guest_ram[..page_len].iter().all(|&b| b == 0x11));
        assert!(
            guest_ram[page_len..(page_len + 0x100)]
                .iter()
                .all(|&b| b == 0x11)
        );
        assert!(
            guest_ram[(page_len + 0x100)..(page_len + 0x180)]
                .iter()
                .all(|&b| b == 0xEE)
        );
        assert!(guest_ram[(page_len + 0x180)..].iter().all(|&b| b == 0x11));
    }

    #[test]
    fn landing_result_reports_no_watch_hits_on_empty_landing_and_empty_ticket() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut empty_ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(0);

        // Empty range list builds an empty ticket cleanly without touching the ledger.
        let (noop_ticket, noop_batch) = issue_readback_ticket(
            &mut empty_ledger,
            owner,
            &[],
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        assert_eq!(noop_ticket.slices, Vec::new());
        assert!(noop_batch.is_empty());

        let _ = empty_ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (empty_ticket, _) = issue_readback_ticket(
            &mut empty_ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let full_cpu_overwrite = [CpuSubrangeWrite {
            paddr: GuestPAddr::ZERO,
            len: ByteLen::new(PAGE),
            epoch: ContentEpoch::new(1),
        }];
        let mut empty_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        let empty_res = complete_readback_landing(
            &empty_ticket,
            GpuFenceSeq::new(1),
            &full_cpu_overwrite,
            &[],
            &mut empty_ram,
            &mut empty_ledger,
            None,
        )
        .unwrap();
        assert!(!empty_res.affected_buffers);
        assert!(!empty_res.affected_images);
        assert_eq!(empty_res.latest_content_epoch, None);
    }

    #[test]
    fn landing_result_aggregates_watch_hits_and_content_epoch() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let _ = ledger
            .watch_write(
                crate::page_ledger::ResourceOwner::Buffer(
                    viberden_types::BufferHandle::from_raw_parts(0, 1).unwrap(),
                ),
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
            )
            .unwrap();
        let _ = ledger
            .watch_write(
                crate::page_ledger::ResourceOwner::Image(
                    viberden_types::ImageHandle::from_raw_parts(0, 1).unwrap(),
                ),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
            )
            .unwrap();
        let owner = test_buf_prod(0);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &[
                ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(0x600),
                    staging_offset: ByteLen::ZERO,
                },
                ReadbackRange {
                    paddr: GuestPAddr::new(PAGE),
                    len: ByteLen::new(0x600),
                    staging_offset: ByteLen::new(0x600),
                },
            ],
            WorkSeq::new(10),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let holes = [
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(0x200),
                len: ByteLen::new(0x200),
                epoch: ContentEpoch::new(2),
            },
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(PAGE + 0x200),
                len: ByteLen::new(0x200),
                epoch: ContentEpoch::new(2),
            },
        ];
        let staging = vec![0x33_u8; 0xC00];
        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        let res = complete_readback_landing(
            &ticket,
            GpuFenceSeq::new(1),
            &holes,
            &staging,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res.plan.copies.len(), 4);
        assert!(res.affected_buffers);
        assert!(res.affected_images);
        assert_eq!(res.latest_content_epoch, Some(ContentEpoch::new(4)));
    }

    #[test]
    fn plan_safe_landing_sorts_out_of_order_slices_and_coalesces_contiguous_same_gen() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(0);
        let (tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(3 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        // Out-of-order non-overlapping slices: page 0 + page 1 are contiguous in paddr & staging
        // and share arm_gen -> coalesce into one 2*PAGE copy; page 2 is superseded -> kept producer.
        let ticket = ReadbackTicket {
            owner,
            source_pos: WritePos::submit_end(WorkSeq::new(10)),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens,
            slices: vec![
                ReadbackSlice {
                    paddr: GuestPAddr::new(2 * PAGE + 0x200),
                    len: ByteLen::new(0x100),
                    staging_offset: ByteLen::new(0x2100),
                    token_index: 2,
                },
                ReadbackSlice {
                    paddr: GuestPAddr::new(PAGE),
                    len: ByteLen::new(PAGE),
                    staging_offset: ByteLen::new(PAGE),
                    token_index: 1,
                },
                ReadbackSlice {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(PAGE),
                    staging_offset: ByteLen::ZERO,
                    token_index: 0,
                },
                ReadbackSlice {
                    paddr: GuestPAddr::new(2 * PAGE),
                    len: ByteLen::new(0x100),
                    staging_offset: ByteLen::new(0x2000),
                    token_index: 2,
                },
            ],
        };
        let plan = plan_safe_landing(&ticket, &[], &ledger).unwrap();
        assert_eq!(
            plan.pages_to_disarm,
            vec![PageIndex::ZERO, PageIndex::new(1)]
        );
        assert_eq!(plan.pages_kept_producer, vec![PageIndex::new(2)]);
        assert_eq!(
            plan.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
                write_pos: WritePos::new(WorkSeq::new(10), 0),
            }]
        );
    }

    #[test]
    fn disjoint_owners_on_same_page_both_land_all_bytes_without_loss() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let buf_a = test_buf_prod(10);
        let buf_b = test_buf_prod(11);
        let r = |addr| {
            [ReadbackRange {
                paddr: GuestPAddr::new(addr),
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::ZERO,
            }]
        };
        let _ = ledger
            .mark_gpu_producer(
                buf_a,
                GuestPAddr::ZERO,
                ByteLen::new(0x100),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                buf_b,
                GuestPAddr::new(0x800),
                ByteLen::new(0x100),
                WorkSeq::new(7),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let mut guest_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        let (ticket_a, _) = issue_readback_ticket(
            &mut ledger,
            buf_a,
            &r(0),
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let res_a = complete_readback_landing(
            &ticket_a,
            GpuFenceSeq::new(1),
            &[],
            &[0xAA_u8; 0x100],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res_a.plan.landed_bytes, ByteLen::new(0x100));
        assert_eq!(res_a.plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(res_a.plan.skipped_superseded_bytes(), ByteLen::ZERO);
        assert_eq!(res_a.plan.pages_kept_producer, vec![PageIndex::ZERO]);
        assert_eq!(res_a.disarmed_tokens, 1);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        let (ticket_b, _) = issue_readback_ticket(
            &mut ledger,
            buf_b,
            &r(0x800),
            WorkSeq::new(7),
            GpuFenceSeq::new(2),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let res_b = complete_readback_landing(
            &ticket_b,
            GpuFenceSeq::new(2),
            &[],
            &[0xBB_u8; 0x100],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res_b.plan.landed_bytes, ByteLen::new(0x100));
        assert_eq!(res_b.plan.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );
        assert!(guest_ram[..0x100].iter().all(|&b| b == 0xAA));
        assert!(guest_ram[0x100..0x800].iter().all(|&b| b == 0x00));
        assert!(guest_ram[0x800..0x900].iter().all(|&b| b == 0xBB));
    }

    #[test]
    fn out_of_order_landing_blocks_older_readback_of_same_owner_when_replaced() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_img_prod(20);
        let (r1_tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (r2_tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(7),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let page_len = usize::try_from(PAGE).unwrap();
        let staging_r1 = vec![0x55_u8; page_len];
        let staging_r2 = vec![0x77_u8; page_len];
        let mut guest_ram = vec![0x00_u8; page_len];

        let r2 = manual_ticket_from_tokens(
            owner,
            WorkSeq::new(7),
            GpuFenceSeq::new(2),
            ContentEpoch::ZERO,
            r2_tokens,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        );
        let res2 = complete_readback_landing(
            &r2,
            GpuFenceSeq::new(2),
            &[],
            &staging_r2,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res2.plan.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );

        let r1 = manual_ticket_from_tokens(
            owner,
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
            r1_tokens,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        );
        let res1 = complete_readback_landing(
            &r1,
            GpuFenceSeq::new(1),
            &[],
            &staging_r1,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res1.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(res1.plan.skipped_inactive_owner_bytes, ByteLen::new(PAGE));
        assert_eq!(res1.plan.copies, Vec::new());
        assert!(guest_ram.iter().all(|&b| b == 0x77));
    }

    #[test]
    fn complete_readback_landing_rejects_epoch_exhaustion_atomically() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(99);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(0x400),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        ledger.set_content_epoch_for_test(ContentEpoch::new(u64::MAX));

        let ticket = build_readback_ticket(
            &ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x400),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::new(u64::MAX),
        )
        .unwrap();

        let staging = vec![0x99_u8; 0x400];
        let mut guest_ram = vec![0xAA_u8; usize::try_from(PAGE).unwrap()];
        assert_eq!(
            complete_readback_landing(
                &ticket,
                GpuFenceSeq::new(1),
                &[],
                &staging,
                &mut guest_ram,
                &mut ledger,
                None,
            )
            .unwrap_err(),
            ReadbackError::Ledger(PageLedgerError::EpochExhausted)
        );
        assert!(guest_ram.iter().all(|&b| b == 0xAA));
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::new(u64::MAX));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
        assert_eq!(
            ledger
                .landed_work_seq_intervals_above(
                    GuestPAddr::ZERO,
                    ByteLen::new(PAGE),
                    WorkSeq::ZERO,
                )
                .unwrap(),
            Vec::<(u64, u64)>::new()
        );
    }

    #[test]
    fn subpage_partial_landing_disarms_only_landed_subrange_and_preserves_rest() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(110);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let (first_ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x400),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let staging1 = vec![0x41_u8; 0x400];
        let mut guest_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        let res1 = complete_readback_landing(
            &first_ticket,
            GpuFenceSeq::new(1),
            &[],
            &staging1,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res1.plan.landed_bytes, ByteLen::new(0x400));
        assert_eq!(res1.plan.pages_to_disarm, Vec::<PageIndex>::new());
        assert_eq!(res1.plan.pages_kept_producer, vec![PageIndex::ZERO]);
        let rem = ledger
            .owner_extents_on_page(PageIndex::ZERO, owner)
            .unwrap();
        assert_eq!(rem.len(), 1);
        assert_eq!(rem[0].paddr, GuestPAddr::new(0x400));
        assert_eq!(rem[0].len, ByteLen::new(0xC00));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        let (second_ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::new(0x400),
                len: ByteLen::new(0xC00),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(5),
            GpuFenceSeq::new(2),
            ContentEpoch::new(1),
        )
        .unwrap();
        let staging2 = vec![0x42_u8; 0xC00];
        let res2 = complete_readback_landing(
            &second_ticket,
            GpuFenceSeq::new(2),
            &[],
            &staging2,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert!(guest_ram[..0x400].iter().all(|&b| b == 0x41));
        assert!(guest_ram[0x400..].iter().all(|&b| b == 0x42));
        assert_eq!(res2.plan.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(res2.plan.pages_kept_producer, Vec::<PageIndex>::new());
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
    }

    #[test]
    fn unregistered_owner_landing_copies_zero_bytes_and_leaves_ledger_untouched() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_img_prod(111);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let ticket = build_readback_ticket(
            &ledger,
            owner,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let _ = ledger
            .discard_producer_owner_for_recovery(owner, ProducerDiscardReason::DeviceLostRecovery);

        let page_len = usize::try_from(PAGE).unwrap();
        let staging = vec![0x99_u8; page_len];
        let mut guest_ram = vec![0xAA_u8; page_len];
        let res = complete_readback_landing(
            &ticket,
            GpuFenceSeq::new(1),
            &[],
            &staging,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(res.plan.skipped_inactive_owner_bytes, ByteLen::new(PAGE));
        assert_eq!(res.plan.pages_to_disarm, Vec::<PageIndex>::new());
        assert_eq!(res.plan.pages_kept_producer, Vec::<PageIndex>::new());
        assert_eq!(res.disarmed_tokens, 0);
        assert_eq!(res.superseded_disarms, 0);
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::ZERO);
        assert!(guest_ram.iter().all(|&b| b == 0xAA));
    }

    #[test]
    fn same_work_seq_newer_arm_gen_blocks_stale_ticket_and_tracks_gapped_extents() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_buf_prod(112);
        let (stale_tokens, _) = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WritePos::new(WorkSeq::new(5), 0),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        // Same WorkSeq(5), newer op_ordinal & arm_gen splits interior [0x200, 0x400) and tail [0x700, 0x800).
        let _ = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x200),
                WritePos::new(WorkSeq::new(5), 1),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_at(
                owner,
                GuestPAddr::new(0x700),
                ByteLen::new(0x100),
                WritePos::new(WorkSeq::new(5), 2),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        // Sibling producer at higher WorkSeq covers [0x000, 0x200) + [0x600, 0x700).
        let sibling = test_img_prod(112);
        let _ = ledger
            .mark_gpu_producer(
                sibling,
                GuestPAddr::ZERO,
                ByteLen::new(0x200),
                WorkSeq::new(10),
                GpuFenceSeq::new(4),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                sibling,
                GuestPAddr::new(0x600),
                ByteLen::new(0x100),
                WorkSeq::new(10),
                GpuFenceSeq::new(5),
            )
            .unwrap();

        let partial_ticket = manual_ticket_from_tokens(
            owner,
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
            stale_tokens,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x700),
                staging_offset: ByteLen::new(0x10),
            }],
        );
        let plan = plan_safe_landing(&partial_ticket, &[], &ledger).unwrap();
        assert_eq!(plan.skipped_inactive_owner_bytes, ByteLen::new(0x200));
        assert_eq!(plan.skipped_newer_gpu_write_bytes, ByteLen::new(0x300));
        assert_eq!(plan.landed_bytes, ByteLen::new(0x200));
        assert_eq!(
            plan.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(0x400),
                len: ByteLen::new(0x200),
                staging_offset: ByteLen::new(0x410),
                write_pos: WritePos::new(WorkSeq::new(5), 0),
            }]
        );
    }

    #[test]
    fn same_work_seq_newer_arm_gen_blocks_full_page_stale_ticket() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let full_overwrite_owner = test_buf_prod(113);
        let (old_tok, _) = ledger
            .mark_gpu_producer_at(
                full_overwrite_owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WritePos::new(WorkSeq::new(5), 0),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_at(
                full_overwrite_owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WritePos::new(WorkSeq::new(5), 1),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let stale_ticket = manual_ticket_from_tokens(
            full_overwrite_owner,
            WorkSeq::new(5),
            GpuFenceSeq::new(1),
            ContentEpoch::ZERO,
            old_tok,
            &[ReadbackRange {
                paddr: GuestPAddr::new(PAGE),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        );
        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        let stale_res = complete_readback_landing(
            &stale_ticket,
            GpuFenceSeq::new(1),
            &[],
            &[],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(stale_res.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(
            stale_res.plan.skipped_inactive_owner_bytes,
            ByteLen::new(PAGE)
        );
        assert_eq!(stale_res.plan.pages_to_disarm, Vec::<PageIndex>::new());
        assert_eq!(stale_res.plan.pages_kept_producer, vec![PageIndex::new(1)]);
        assert_eq!(stale_res.superseded_disarms, 1);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::new(1))
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );
    }

    #[test]
    fn huge_oob_range_rejects_in_o1_without_allocating() {
        let ledger = PageLedger::new(
            8,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_img_prod(114);

        assert_eq!(
            build_readback_ticket(
                &ledger,
                owner,
                &[ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(1_u64 << 40),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
                ContentEpoch::ZERO,
            )
            .unwrap_err(),
            ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: PageIndex::new((1_u64 << 28) - 1),
                total_pages: 8,
            })
        );

        assert_eq!(
            build_readback_ticket(
                &ledger,
                owner,
                &[ReadbackRange {
                    paddr: GuestPAddr::new(8 * PAGE),
                    len: ByteLen::new(PAGE),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
                ContentEpoch::ZERO,
            )
            .unwrap_err(),
            ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(8),
                total_pages: 8,
            })
        );
    }

    #[test]
    fn complete_readback_landing_preserves_producer_for_retry_when_copy_fails() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(130);
        let mk_range = |addr, len| {
            [ReadbackRange {
                paddr: GuestPAddr::new(addr),
                len: ByteLen::new(len),
                staging_offset: ByteLen::ZERO,
            }]
        };
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(128),
                WorkSeq::new(5),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        let (ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &mk_range(0, 64),
            WorkSeq::new(5),
            GpuFenceSeq::new(10),
            ContentEpoch::ZERO,
        )
        .unwrap();

        let mut guest_ram = vec![0x11_u8; 128];
        let mut short_ram = vec![0x22_u8; 32];
        let run = |t: &ReadbackTicket, f: u64, st: &[u8], ram: &mut [u8], l: &mut PageLedger| {
            complete_readback_landing(t, GpuFenceSeq::new(f), &[], st, ram, l, None)
        };
        assert_eq!(
            run(&ticket, 10, &[0x5A; 63], &mut guest_ram, &mut ledger).unwrap_err(),
            ReadbackError::StagingOutOfBounds {
                offset: ByteLen::ZERO,
                len: ByteLen::new(64),
                staging_len: 63,
            }
        );
        assert_eq!(
            run(&ticket, 10, &[0x5A; 64], &mut short_ram, &mut ledger).unwrap_err(),
            ReadbackError::GuestRamOutOfBounds {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                guest_ram_len: 32,
            }
        );
        assert!(guest_ram.iter().all(|&b| b == 0x11) && short_ram.iter().all(|&b| b == 0x22));
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::ZERO);
        let fail_snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(
            fail_snap.protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(10))
        );
        assert_eq!(
            fail_snap.visibility,
            VisibilityState::ReadbackInFlight(GpuFenceSeq::new(10))
        );

        let res = run(&ticket, 10, &[0x5A; 64], &mut guest_ram, &mut ledger).unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::new(64));
        assert!(guest_ram[..64].iter().all(|&b| b == 0x5A));
        assert!(guest_ram[64..].iter().all(|&b| b == 0x11));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        let (rest_ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &mk_range(64, 64),
            WorkSeq::new(5),
            GpuFenceSeq::new(11),
            ContentEpoch::new(1),
        )
        .unwrap();
        let rest_res = run(&rest_ticket, 11, &[0xA5; 64], &mut guest_ram, &mut ledger).unwrap();
        assert_eq!(rest_res.plan.landed_bytes, ByteLen::new(64));
        assert!(guest_ram[64..].iter().all(|&b| b == 0xA5));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );
    }

    #[test]
    fn complete_readback_landing_with_supports_sparse_destination_and_retries_atomically() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(1024, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(131);
        // High guest physical page without allocating a contiguous 0..paddr buffer.
        let high_page = PageIndex::new(500);
        let high_paddr = GuestPAddr::new(high_page.get() * PAGE);
        let _ = ledger
            .mark_gpu_producer(
                owner,
                high_paddr,
                ByteLen::new(64),
                WorkSeq::new(7),
                GpuFenceSeq::new(4),
            )
            .unwrap();
        let (ticket, _) = issue_readback_ticket(
            &mut ledger,
            owner,
            &[ReadbackRange {
                paddr: high_paddr,
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
            }],
            WorkSeq::new(7),
            GpuFenceSeq::new(9),
            ContentEpoch::ZERO,
        )
        .unwrap();

        // 1. Failing apply_plan leaves sparse RAM and ledger completely untouched.
        let mut sparse_ram: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let fail = complete_readback_landing_with(
            &ticket,
            GpuFenceSeq::new(9),
            &[],
            &mut ledger,
            None,
            |_| {
                Err(ReadbackError::StagingOutOfBounds {
                    offset: ByteLen::ZERO,
                    len: ByteLen::new(64),
                    staging_len: 32,
                })
            },
        );
        assert!(matches!(
            fail,
            Err(ReadbackError::StagingOutOfBounds { .. })
        ));
        assert!(sparse_ram.is_empty());
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::ZERO);
        assert_eq!(
            ledger.page_snapshot(high_page).unwrap().protection_state,
            PageProtectionState::Landing(GpuFenceSeq::new(9))
        );

        // 2. Retry via sparse per-slice writer commits and disarms cleanly.
        let staging = [0xC3_u8; 64];
        let res = complete_readback_landing_with(
            &ticket,
            GpuFenceSeq::new(9),
            &[],
            &mut ledger,
            None,
            |plan| {
                for copy in &plan.copies {
                    let off = usize::try_from(copy.staging_offset.get()).unwrap();
                    let len = usize::try_from(copy.len.get()).unwrap();
                    sparse_ram.insert(copy.paddr.get(), staging[off..off + len].to_vec());
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(sparse_ram.get(&high_paddr.get()), Some(&vec![0xC3_u8; 64]));
        assert_eq!(
            ledger.page_snapshot(high_page).unwrap().protection_state,
            PageProtectionState::Untracked
        );
    }

    fn seed_watched_overwritten_tickets(
        ledger: &mut PageLedger,
        id: u32,
    ) -> (ReadbackTicket, ReadbackTicket) {
        use crate::page_ledger::ResourceOwner;

        let owner = test_buf_prod(id);
        let watch = ResourceOwner::Buffer(BufferHandle::from_raw_parts(id, 1).unwrap());
        let r0 = [ReadbackRange {
            paddr: GuestPAddr::ZERO,
            len: ByteLen::new(PAGE),
            staging_offset: ByteLen::ZERO,
        }];
        let _ = ledger
            .watch_write(watch, GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(10),
            )
            .unwrap();
        let (t1, _) = issue_readback_ticket(
            ledger,
            owner,
            &r0,
            WorkSeq::new(5),
            GpuFenceSeq::new(10),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(7),
                GpuFenceSeq::new(12),
            )
            .unwrap();
        let (t2, _) = issue_readback_ticket(
            ledger,
            owner,
            &r0,
            WorkSeq::new(7),
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();
        (t1, t2)
    }

    #[test]
    fn stale_out_of_order_ticket_landing_preserves_quiet_page() {
        use viberden_types::FrameId;

        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, PageRewatchConfig::Always).unwrap();
        let (t1, t2) = seed_watched_overwritten_tickets(&mut ledger, 901);

        let mut ram = vec![0_u8; usize::try_from(PAGE).unwrap()];
        let stg_new = vec![0xBB_u8; usize::try_from(PAGE).unwrap()];
        let stg_old = vec![0xAA_u8; usize::try_from(PAGE).unwrap()];
        let _ = complete_readback_landing(
            &t2,
            GpuFenceSeq::new(12),
            &[],
            &stg_new,
            &mut ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Armed
        );
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(1)),
            )
            .unwrap();
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Quiet
        );
        let skips_before = ledger.counters().noop_protection_skips;
        let stale = complete_readback_landing(
            &t1,
            GpuFenceSeq::new(12),
            &[],
            &stg_old,
            &mut ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(stale.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(stale.plan.skipped_inactive_owner_bytes, ByteLen::new(PAGE));
        assert!(stale.protection_batch.is_empty());
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Quiet
        );
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );
        assert_eq!(ledger.counters().noop_protection_skips, skips_before);
        assert_eq!(ram[0], 0xBB);
    }

    #[test]
    fn stale_out_of_order_ticket_landing_preserves_volatile_page() {
        use viberden_types::FrameId;

        let host_4k = HostPageSize::new(4096).unwrap();
        let learned = PageRewatchConfig::learned(2, 4).unwrap();
        let mut ledger = PageLedger::new(4, host_4k, learned).unwrap();
        let (t1, t2) = seed_watched_overwritten_tickets(&mut ledger, 902);
        let mut ram = vec![0_u8; usize::try_from(PAGE).unwrap()];
        let stg_new = vec![0xBB_u8; usize::try_from(PAGE).unwrap()];
        let stg_old = vec![0xAA_u8; usize::try_from(PAGE).unwrap()];
        let _ = complete_readback_landing(
            &t2,
            GpuFenceSeq::new(12),
            &[],
            &stg_new,
            &mut ram,
            &mut ledger,
            None,
        )
        .unwrap();
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(1)),
            )
            .unwrap();
        let _ = ledger
            .rearm_write_watch(GuestPAddr::ZERO, ByteLen::new(PAGE))
            .unwrap();
        let _ = ledger
            .record_guest_ram_write(
                GuestPAddr::ZERO,
                ByteLen::new(16),
                EmulatorWriteKind::CpuTrapWrite,
                Some(FrameId::new(2)),
            )
            .unwrap();
        let snap_before = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap_before.protection_state, PageProtectionState::Volatile);
        assert!(snap_before.requires_reread());
        assert_eq!(ledger.counters().volatile_promotions, 1);
        assert_eq!(ledger.counters().volatile_demotions, 0);

        let stale = complete_readback_landing(
            &t1,
            GpuFenceSeq::new(12),
            &[],
            &stg_old,
            &mut ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert!(stale.protection_batch.is_empty());
        let snap_after = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap_after.protection_state, PageProtectionState::Volatile);
        assert!(snap_after.requires_reread());
        assert_eq!(
            ledger.host_page_access(HostPageIndex::ZERO),
            HostPageAccess::ReadWrite
        );
        assert_eq!(ledger.counters().volatile_demotions, 0);
    }

    fn setup_b1_same_submit_pair() -> (PageLedger, ReadbackTicket, ReadbackTicket) {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (buf_a, img_b) = (test_buf_prod(210), test_img_prod(211));
        let pos_a = WritePos::new(WorkSeq::new(7), 1);
        let pos_b = WritePos::new(WorkSeq::new(7), 2);
        let _ = ledger
            .mark_gpu_producer_at(
                buf_a,
                GuestPAddr::ZERO,
                ByteLen::new(128),
                pos_a,
                GpuFenceSeq::new(12),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                pos_b,
                GpuFenceSeq::new(12),
            )
            .unwrap();
        let (ticket_a, _) = issue_readback_ticket_at(
            &mut ledger,
            buf_a,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(128),
                staging_offset: ByteLen::ZERO,
            }],
            pos_b,
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();
        let (ticket_b, _) = issue_readback_ticket_at(
            &mut ledger,
            img_b,
            &[ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
            }],
            pos_b,
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();
        assert_eq!(ticket_a.source_work_seq(), WorkSeq::new(7));
        assert_eq!(ticket_b.source_pos, pos_b);
        (ledger, ticket_a, ticket_b)
    }

    #[test]
    fn b1_same_submit_distinct_ordinals_preserve_newer_bytes_in_both_landing_orders() {
        let pos_a = WritePos::new(WorkSeq::new(7), 1);
        let pos_b = WritePos::new(WorkSeq::new(7), 2);

        // Order 1 (reviewer reproduction): Image B (7, 2) lands first, then Buffer A (7, 1).
        let (mut ledger_ba, buf_ticket_ba, img_ticket_ba) = setup_b1_same_submit_pair();
        let mut ram_ba = [0x00_u8; 256];
        let img_res_ba = complete_readback_landing(
            &img_ticket_ba,
            GpuFenceSeq::new(12),
            &[],
            &[0xBB_u8; 64],
            &mut ram_ba,
            &mut ledger_ba,
            None,
        )
        .unwrap();
        assert_eq!(img_res_ba.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(img_res_ba.plan.copies[0].write_pos, pos_b);
        let buf_res_ba = complete_readback_landing(
            &buf_ticket_ba,
            GpuFenceSeq::new(12),
            &[],
            &[0xAA_u8; 128],
            &mut ram_ba,
            &mut ledger_ba,
            None,
        )
        .unwrap();
        assert_eq!(buf_res_ba.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(
            buf_res_ba.plan.skipped_newer_landing_bytes,
            ByteLen::new(64)
        );
        assert_eq!(buf_res_ba.plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(
            buf_res_ba.plan.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(64),
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(64),
                write_pos: pos_a,
            }]
        );
        assert!(ram_ba[..64].iter().all(|&b| b == 0xBB));
        assert!(ram_ba[64..128].iter().all(|&b| b == 0xAA));
        assert!(ram_ba[128..].iter().all(|&b| b == 0x00));
        assert_eq!(
            ledger_ba
                .landed_write_pos_intervals_above(GuestPAddr::ZERO, ByteLen::new(128), pos_a)
                .unwrap(),
            vec![(0, 64)]
        );

        // Order 2: Buffer A (7, 1) lands first while Image B (7, 2) is live, then Image B lands.
        let (mut ledger_ab, buf_ticket_ab, img_ticket_ab) = setup_b1_same_submit_pair();
        let mut ram_ab = [0x00_u8; 256];
        let buf_res_ab = complete_readback_landing(
            &buf_ticket_ab,
            GpuFenceSeq::new(12),
            &[],
            &[0xAA_u8; 128],
            &mut ram_ab,
            &mut ledger_ab,
            None,
        )
        .unwrap();
        assert_eq!(buf_res_ab.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(
            buf_res_ab.plan.skipped_newer_gpu_write_bytes,
            ByteLen::new(64)
        );
        assert_eq!(buf_res_ab.plan.skipped_newer_landing_bytes, ByteLen::ZERO);
        let img_res_ab = complete_readback_landing(
            &img_ticket_ab,
            GpuFenceSeq::new(12),
            &[],
            &[0xBB_u8; 64],
            &mut ram_ab,
            &mut ledger_ab,
            None,
        )
        .unwrap();
        assert_eq!(img_res_ab.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(ram_ab, ram_ba);
    }

    #[test]
    fn mid_submit_cutoff_captures_only_earlier_ordinal_and_rejects_later_ordinal() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (buf_a, img_b) = (test_buf_prod(220), test_img_prod(221));
        let pos_7_1 = WritePos::new(WorkSeq::new(7), 1);
        let pos_7_2 = WritePos::new(WorkSeq::new(7), 2);
        let _ = ledger
            .mark_gpu_producer_at(
                buf_a,
                GuestPAddr::ZERO,
                ByteLen::new(128),
                pos_7_1,
                GpuFenceSeq::new(12),
            )
            .unwrap();
        let (tok_b, _) = ledger
            .mark_gpu_producer_at(
                img_b,
                GuestPAddr::ZERO,
                ByteLen::new(64),
                pos_7_2,
                GpuFenceSeq::new(12),
            )
            .unwrap();

        let range_b = [ReadbackRange {
            paddr: GuestPAddr::ZERO,
            len: ByteLen::new(64),
            staging_offset: ByteLen::ZERO,
        }];
        let range_a = [ReadbackRange {
            paddr: GuestPAddr::ZERO,
            len: ByteLen::new(128),
            staging_offset: ByteLen::ZERO,
        }];

        // Cutoff at (7, 1) captures A (7, 1) and excludes B (7, 2).
        assert_eq!(
            split_produced_ranges_at(&ledger, buf_a, &range_a, pos_7_1).unwrap(),
            range_a.to_vec()
        );
        assert_eq!(
            split_produced_ranges_at(&ledger, img_b, &range_b, pos_7_1).unwrap(),
            Vec::new()
        );
        assert_eq!(
            build_readback_ticket_at(
                &ledger,
                img_b,
                &range_b,
                pos_7_1,
                GpuFenceSeq::new(12),
                ContentEpoch::ZERO,
            )
            .unwrap_err(),
            ReadbackError::UncoveredRequestedRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
            }
        );

        // Manually crafted ticket with B's (7, 2) token against cutoff (7, 1) is rejected.
        let forged = ReadbackTicket {
            owner: img_b,
            source_pos: pos_7_1,
            fence_seq: GpuFenceSeq::new(12),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![tok_b[0]],
            slices: vec![ReadbackSlice {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
                token_index: 0,
            }],
        };
        assert_eq!(
            plan_safe_landing(&forged, &[], &ledger).unwrap_err(),
            ReadbackError::TokenWritePosExceedsCeiling {
                page: PageIndex::ZERO,
                arm_gen: tok_b[0].arm_gen,
                token_write_pos: pos_7_2,
                source_pos: pos_7_1,
            }
        );

        // Cutoff at (7, 1) for A succeeds and builds a valid ticket with source_pos == (7, 1).
        let ticket_a = build_readback_ticket_at(
            &ledger,
            buf_a,
            &range_a,
            pos_7_1,
            GpuFenceSeq::new(12),
            ContentEpoch::ZERO,
        )
        .unwrap();
        assert_eq!(ticket_a.source_pos, pos_7_1);
        assert_eq!(ticket_a.page_tokens[0].write_pos, pos_7_1);
    }
}
