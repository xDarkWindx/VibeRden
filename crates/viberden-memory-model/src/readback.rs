//! Safe GPU → host readback planning and landing (`docs/architecture.md` §7.3).
//!
//! Eliminates `SB2-B2` and `D1-B1` readback landing races by enforcing Rules 1–4 at landing time:
//! 1. **Rule 1 (`WorkSeq` per-byte guard):** subtract both live GPU producer extents with
//!    `WorkSeq > source_work_seq` and already-landed `landed_work_seq > source_work_seq` per byte.
//! 2. **Rule 2 (`ContentEpoch` sub-range guard):** only land bytes on sub-ranges not written by the
//!    CPU since `guest_content_epoch`.
//! 3. **Rule 3 (Ticket/token binding):** validate domain, owner, coverage, and uniqueness of all
//!    [`ProducerArmToken`]s against `ticket.ranges` before any ledger mutation.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::fmt;

use viberden_types::{
    ByteLen, ContentEpoch, FrameId, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr, PageIndex, WorkSeq,
};

use crate::page_ledger::{
    EmulatorWriteKind, PageLedger, PageLedgerError, ProducerArmToken, ProducerDomain,
    ProducerOwner, ProtectionBatch,
};

/// One slice in a multi-range GPU → host readback request (`&[ReadbackRange]`, §7.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ReadbackRange {
    /// Target guest physical address where GPU data belongs.
    pub paddr: GuestPAddr,
    /// Byte length of this slice.
    pub len: ByteLen,
    /// Byte offset within the host readback staging buffer.
    pub staging_offset: ByteLen,
}

/// Captured snapshot carried by an in-flight GPU → host readback (`§7.3`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadbackTicket {
    /// Specific GPU producer owner covered by this readback.
    pub owner: ProducerOwner,
    /// Guest GPU command order captured when the readback was issued.
    pub source_work_seq: WorkSeq,
    /// Host GPU timeline fence whose completion guarantees staging bytes are ready.
    pub fence_seq: GpuFenceSeq,
    /// Guest RAM content epoch observed when the readback was issued.
    pub guest_content_epoch: ContentEpoch,
    /// Per-page producer arm tokens issued when the pages were marked `Producer`.
    pub page_tokens: Vec<ProducerArmToken>,
    /// Guest physical slices covered by this readback.
    pub ranges: Vec<ReadbackRange>,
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
}

/// Pure safe-landing plan produced by [`plan_safe_landing`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct LandingPlan {
    /// Coalesced byte copies safe to write into guest RAM.
    pub copies: Vec<LandingCopy>,
    /// Pages with no remaining sibling/newer producer after this work settles.
    pub pages_to_disarm: Vec<PageIndex>,
    /// Pages that still retain a sibling owner or newer GPU extent after this work settles.
    pub pages_kept_producer: Vec<PageIndex>,
    /// Total bytes scheduled for landing into guest RAM.
    pub landed_bytes: ByteLen,
    /// Bytes skipped because newer live GPU work (`WorkSeq > source_work_seq`) covered them.
    pub skipped_newer_gpu_write_bytes: ByteLen,
    /// Bytes skipped because an already-landed newer GPU write (`landed_work_seq > source_work_seq`) won.
    pub skipped_newer_landing_bytes: ByteLen,
    /// Bytes skipped because `ticket.owner` no longer held an active matching `(arm_gen, <= source_work_seq)` extent.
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
    /// Number of page tokens whose matching producer extents disarmed cleanly.
    pub disarmed_pages: usize,
    /// Number of page tokens kept superseded because a newer extent of the same owner replaced them.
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

/// Errors returned while planning or applying a readback landing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadbackError {
    /// Physical or staging `[base, base + len)` arithmetic overflowed `u64`.
    RangeOverflow {
        /// Base address or offset that overflowed.
        base: u64,
        /// Byte length that caused overflow.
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
    /// A [`ProducerArmToken`] referred to a page not covered by `ticket.ranges` (§7.3 Rule 3).
    TokenOutsideTicketRanges {
        /// Offending token page outside all non-empty ticket ranges.
        page: PageIndex,
    },
    /// A page covered by `ticket.ranges` lacked a corresponding [`ProducerArmToken`] (§7.3 Rule 3).
    RangeMissingArmToken {
        /// Covered page missing from `ticket.page_tokens`.
        page: PageIndex,
    },
    /// Two or more [`ProducerArmToken`]s in [`ReadbackTicket`] referenced the same page (§7.3 Rule 3).
    DuplicatePageToken {
        /// Duplicated page index in `ticket.page_tokens`.
        page: PageIndex,
    },
    /// Underlying [`PageLedger`] rejected a page lookup or update.
    Ledger(PageLedgerError),
}

impl From<PageLedgerError> for ReadbackError {
    fn from(err: PageLedgerError) -> Self {
        Self::Ledger(err)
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
            Self::StagingOutOfBounds {
                offset,
                len,
                staging_len,
            } => write!(
                f,
                "readback staging slice ({offset} + {len}) exceeds staging buffer ({staging_len} B)"
            ),
            Self::GuestRamOutOfBounds {
                paddr,
                len,
                guest_ram_len,
            } => write!(
                f,
                "readback guest range ({paddr} + {len}) exceeds guest RAM ({guest_ram_len} B)"
            ),
            Self::DomainMismatch { expected, actual } => write!(
                f,
                "readback ticket domain mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::OwnerMismatch { expected, actual } => write!(
                f,
                "readback ticket owner mismatch: expected {expected:?}, got {actual:?}"
            ),
            Self::TokenOutsideTicketRanges { page } => write!(
                f,
                "readback page token {} lies outside ticket ranges",
                page.get()
            ),
            Self::RangeMissingArmToken { page } => write!(
                f,
                "readback range page {} missing arm token in ticket",
                page.get()
            ),
            Self::DuplicatePageToken { page } => write!(
                f,
                "readback ticket contains duplicate arm token for page {}",
                page.get()
            ),
            Self::Ledger(err) => write!(f, "readback ledger error: {err}"),
        }
    }
}

impl Error for ReadbackError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Ledger(err) => Some(err),
            Self::RangeOverflow { .. }
            | Self::StagingOutOfBounds { .. }
            | Self::GuestRamOutOfBounds { .. }
            | Self::DomainMismatch { .. }
            | Self::OwnerMismatch { .. }
            | Self::TokenOutsideTicketRanges { .. }
            | Self::RangeMissingArmToken { .. }
            | Self::DuplicatePageToken { .. } => None,
        }
    }
}

#[derive(Default)]
struct LandingByteAccum {
    landed: u64,
    skipped_newer_gpu: u64,
    skipped_newer_landing: u64,
    skipped_inactive_owner: u64,
    skipped_cpu: u64,
}

fn plan_page_slice(
    ticket: &ReadbackTicket,
    arm_gen: u64,
    slice: (u64, u64, u64),
    merged_cpu_writes: &[(u64, u64)],
    ledger: &PageLedger,
    plan_copies: &mut Vec<LandingCopy>,
    accum: &mut LandingByteAccum,
) -> Result<(), ReadbackError> {
    let (slice_start, slice_end, slice_staging) = slice;
    let slice_paddr = GuestPAddr::new(slice_start);
    let slice_len = ByteLen::new(slice_end.saturating_sub(slice_start));
    let live_newer =
        ledger.live_producer_intervals_above(slice_paddr, slice_len, ticket.source_work_seq)?;
    let landed_newer =
        ledger.landed_work_seq_intervals_above(slice_paddr, slice_len, ticket.source_work_seq)?;
    let active_disarmable = ledger.owner_active_disarmable_intervals(
        ticket.owner,
        slice_paddr,
        slice_len,
        arm_gen,
        ticket.source_work_seq,
    )?;

    let initial_span = [(slice_start, slice_end, slice_staging)];
    let (after_gpu, newer_gpu_bytes) = subtract_intervals(&initial_span, &live_newer);
    let (after_landing, dropped_landing) = subtract_intervals(&after_gpu, &landed_newer);
    let (after_owner, dropped_inactive) = intersect_intervals(&after_landing, &active_disarmable);
    let (surviving, cpu_overwritten_bytes) = subtract_intervals(&after_owner, merged_cpu_writes);

    accum.skipped_newer_gpu = accum.skipped_newer_gpu.saturating_add(newer_gpu_bytes);
    accum.skipped_newer_landing = accum.skipped_newer_landing.saturating_add(dropped_landing);
    accum.skipped_inactive_owner = accum
        .skipped_inactive_owner
        .saturating_add(dropped_inactive);
    accum.skipped_cpu = accum.skipped_cpu.saturating_add(cpu_overwritten_bytes);
    for (start, end, staging_offset) in surviving {
        let copy_len = end.saturating_sub(start);
        push_coalesced_copy(plan_copies, start, copy_len, staging_offset);
        accum.landed = accum.landed.saturating_add(copy_len);
    }
    Ok(())
}

/// Computes a safe readback landing plan enforcing §7.3 Rule 1 (`WorkSeq` per byte), Rule 2
/// (`ContentEpoch` per sub-range), and Rule 3 (active owner + `arm_gen` token validation).
pub fn plan_safe_landing(
    ticket: &ReadbackTicket,
    cpu_writes: &[CpuSubrangeWrite],
    ledger: &PageLedger,
) -> Result<LandingPlan, ReadbackError> {
    let tokens_by_page = validate_ticket_tokens(ticket, ledger)?;
    let merged_cpu_writes = merge_cpu_writes_after(cpu_writes, ticket.guest_content_epoch)?;
    let mut plan = LandingPlan::default();
    let mut disarm_pages = BTreeSet::new();
    let mut kept_pages = BTreeSet::new();
    let mut page_landed_slices: BTreeMap<PageIndex, Vec<(u64, u64)>> = BTreeMap::new();
    let mut accum = LandingByteAccum::default();

    for &range in &ticket.ranges {
        if range.len.is_zero() {
            continue;
        }
        let range_start = range.paddr.get();
        let range_end = range_start.saturating_add(range.len.get());
        let start_page = PageIndex::from_paddr(range.paddr).get();
        let end_page = range_end.div_ceil(GUEST_PAGE_SIZE);
        for (&page, &token) in
            tokens_by_page.range(PageIndex::new(start_page)..PageIndex::new(end_page))
        {
            let page_raw = page.get();
            let slice_start = range_start.max(page_raw.saturating_mul(GUEST_PAGE_SIZE));
            let slice_end =
                range_end.min(page_raw.saturating_add(1).saturating_mul(GUEST_PAGE_SIZE));
            page_landed_slices
                .entry(page)
                .or_default()
                .push((slice_start, slice_end));
            let slice_staging = range
                .staging_offset
                .get()
                .saturating_add(slice_start.saturating_sub(range_start));
            plan_page_slice(
                ticket,
                token.arm_gen,
                (slice_start, slice_end, slice_staging),
                &merged_cpu_writes,
                ledger,
                &mut plan.copies,
                &mut accum,
            )?;
        }
    }

    for (&page, &token) in &tokens_by_page {
        let clipped = page_landed_slices.get(&page).map_or(&[][..], Vec::as_slice);
        let (has_disarmable, keeps) = ledger.page_would_keep_producer_after_landing(
            page,
            ticket.owner,
            token.arm_gen,
            ticket.source_work_seq,
            clipped,
        )?;
        if keeps {
            let _ = kept_pages.insert(page);
        } else if has_disarmable {
            let _ = disarm_pages.insert(page);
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

/// Plans, validates, runs `apply_plan(&plan)` to copy bytes into guest memory, and commits
/// readback metadata updates against `ledger` atomically.
///
/// Accepting a closure avoids requiring a global contiguous `&mut [u8]` slice (which would cause
/// aliasing UB in multi-threaded `viberden-host-mem` or block sparse RAM containers such as
/// `GuestSparseRam`). If `apply_plan` returns `Err`, `ledger` remains untouched so callers can
/// retry safely.
pub fn complete_readback_landing_with<F>(
    ticket: &ReadbackTicket,
    cpu_writes: &[CpuSubrangeWrite],
    ledger: &mut PageLedger,
    frame_id: Option<FrameId>,
    apply_plan: F,
) -> Result<ReadbackLandingResult, ReadbackError>
where
    F: FnOnce(&LandingPlan) -> Result<(), ReadbackError>,
{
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
        ledger.record_landed_work_seq(copy.paddr, copy.len, ticket.source_work_seq)?;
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

    let mut disarmed_pages = 0usize;
    let mut superseded_disarms = 0usize;
    let disarm_ranges: Vec<(GuestPAddr, ByteLen)> = ticket
        .ranges
        .iter()
        .filter(|r| !r.len.is_zero())
        .map(|r| (r.paddr, r.len))
        .collect();

    for &token in &ticket.page_tokens {
        match ledger.disarm_gpu_producer_ranges(
            token,
            &disarm_ranges,
            ticket.source_work_seq,
            ticket.fence_seq,
        )? {
            crate::page_ledger::DisarmOutcome::Disarmed {
                protection_batch: disarm_batch,
                ..
            } => {
                disarmed_pages = disarmed_pages.saturating_add(1);
                protection_batch.merge_from(&disarm_batch);
            }
            crate::page_ledger::DisarmOutcome::StaleSuperseded { .. } => {
                superseded_disarms = superseded_disarms.saturating_add(1);
            }
            crate::page_ledger::DisarmOutcome::NotActive => {}
        }
    }

    Ok(ReadbackLandingResult {
        plan,
        disarmed_pages,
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
    cpu_writes: &[CpuSubrangeWrite],
    staging: &[u8],
    guest_ram: &mut [u8],
    ledger: &mut PageLedger,
    frame_id: Option<FrameId>,
) -> Result<ReadbackLandingResult, ReadbackError> {
    complete_readback_landing_with(ticket, cpu_writes, ledger, frame_id, |plan| {
        apply_landing_to_buffer(plan, staging, guest_ram).map(|_| ())
    })
}

fn validate_ranges_overflow(ranges: &[ReadbackRange]) -> Result<(), ReadbackError> {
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
    }
    Ok(())
}

fn validate_ticket_tokens(
    ticket: &ReadbackTicket,
    ledger: &PageLedger,
) -> Result<BTreeMap<PageIndex, ProducerArmToken>, ReadbackError> {
    validate_ranges_overflow(&ticket.ranges)?;

    let mut page_intervals = Vec::with_capacity(ticket.ranges.len());
    let total_pages = ledger.total_guest_pages();
    for &range in &ticket.ranges {
        if range.len.is_zero() {
            continue;
        }
        let range_end = range.paddr.get().saturating_add(range.len.get());
        let start_page = PageIndex::from_paddr(range.paddr).get();
        let end_page = range_end.div_ceil(GUEST_PAGE_SIZE);
        let last_page = PageIndex::new(end_page.saturating_sub(1));
        if last_page.get() >= total_pages {
            return Err(ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: last_page,
                total_pages,
            }));
        }
        page_intervals.push((start_page, end_page));
    }
    merge_u64_page_intervals(&mut page_intervals);
    let expected_page_count = page_intervals.iter().fold(0_u64, |acc, &(s, e)| {
        acc.saturating_add(e.saturating_sub(s))
    });

    let mut tokens_by_page = BTreeMap::new();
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
        if !page_covered_by_intervals(&page_intervals, token.page.get()) {
            return Err(ReadbackError::TokenOutsideTicketRanges { page: token.page });
        }
        if tokens_by_page.insert(token.page, token).is_some() {
            return Err(ReadbackError::DuplicatePageToken { page: token.page });
        }
    }

    if u64::try_from(tokens_by_page.len()) != Ok(expected_page_count) {
        for &(start, end) in &page_intervals {
            for p in start..end {
                let page = PageIndex::new(p);
                if !tokens_by_page.contains_key(&page) {
                    return Err(ReadbackError::RangeMissingArmToken { page });
                }
            }
        }
    }
    Ok(tokens_by_page)
}

fn merge_u64_page_intervals(intervals: &mut Vec<(u64, u64)>) {
    intervals.sort_unstable_by_key(|&(start, _)| start);
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals.drain(..) {
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    *intervals = merged;
}

fn page_covered_by_intervals(intervals: &[(u64, u64)], page: u64) -> bool {
    let idx = intervals.partition_point(|&(s, _)| s <= page);
    idx > 0
        && intervals
            .get(idx.saturating_sub(1))
            .is_some_and(|&(_, e)| page < e)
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
    paddr_raw: u64,
    len_raw: u64,
    staging_raw: u64,
) {
    if let Some(last) = copies.last_mut()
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
    });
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
        CpuSubrangeWrite, LandingCopy, LandingPlan, ReadbackError, ReadbackRange, ReadbackTicket,
        ReadbackWaitStats, apply_landing_to_buffer, complete_readback_landing,
        complete_readback_landing_with, merge_cpu_writes_after, plan_safe_landing,
    };
    use crate::page_ledger::{
        EmulatorWriteKind, HostPageAccess, PageLedger, PageLedgerError, PageProtectionState,
        PageRewatchConfig, ProducerDomain, ProducerOwner,
    };
    use crate::write_log::{CpuWriteLogBank, extract_cpu_writes_since};

    const PAGE: u64 = GUEST_PAGE_SIZE;

    fn test_buf_prod(idx: u32) -> ProducerOwner {
        ProducerOwner::Buffer(BufferHandle::from_raw_parts(idx, 1).unwrap())
    }

    fn test_img_prod(idx: u32) -> ProducerOwner {
        ProducerOwner::Image(ImageHandle::from_raw_parts(idx, 1).unwrap())
    }

    #[test]
    fn rule1_keeps_page_producer_when_newer_work_seq_supersedes_readback() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (tokens_10, _) = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        // Page 1 receives newer GPU write at WorkSeq 11, while page 0 stays at WorkSeq 10.
        let (tokens_11, _) = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(11),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let ranges = vec![ReadbackRange {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(2 * PAGE),
            staging_offset: ByteLen::ZERO,
        }];

        // Exact boundary source_work_seq == 10: page 0 (10 <= 10) disarms & lands; page 1 (11 > 10) stays Producer.
        let ticket_10 = ReadbackTicket {
            owner: test_img_prod(0),
            source_work_seq: WorkSeq::new(10),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens_10.clone(),
            ranges: ranges.clone(),
        };
        let plan_10 = plan_safe_landing(&ticket_10, &[], &ledger).unwrap();
        assert_eq!(plan_10.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(plan_10.pages_kept_producer, vec![PageIndex::new(1)]);
        assert_eq!(plan_10.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(plan_10.skipped_newer_gpu_write_bytes, ByteLen::new(PAGE));
        assert_eq!(plan_10.skipped_newer_landing_bytes, ByteLen::ZERO);
        assert_eq!(plan_10.skipped_superseded_bytes(), ByteLen::new(PAGE));
        assert_eq!(plan_10.skipped_cpu_overwritten_bytes, ByteLen::ZERO);
        assert_eq!(
            plan_10.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }]
        );

        // At source_work_seq == 11, both pages match <= 11 and coalesce into one LandingCopy.
        let ticket_11 = ReadbackTicket {
            owner: test_img_prod(0),
            source_work_seq: WorkSeq::new(11),
            fence_seq: GpuFenceSeq::new(2),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![tokens_10[0], tokens_11[0]],
            ranges,
        };
        let plan_11 = plan_safe_landing(&ticket_11, &[], &ledger).unwrap();
        assert_eq!(
            plan_11.pages_to_disarm,
            vec![PageIndex::ZERO, PageIndex::new(1)]
        );
        assert_eq!(plan_11.pages_kept_producer, Vec::<PageIndex>::new());
        assert_eq!(plan_11.landed_bytes, ByteLen::new(2 * PAGE));
        assert_eq!(
            plan_11.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }]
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let ranges = vec![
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

        let ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::new(10),
            page_tokens: tokens,
            ranges,
        };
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
                },
                LandingCopy {
                    paddr: GuestPAddr::new(0x380),
                    len: ByteLen::new(0x180),
                    staging_offset: ByteLen::new(0x2c0),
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

        let (buf_tokens, _) = ledger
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

        let ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(20),
            fence_seq: GpuFenceSeq::new(4),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: buf_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };

        let staging = vec![0x22_u8; usize::try_from(2 * PAGE).unwrap()];
        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        let result =
            complete_readback_landing(&ticket, &[], &staging, &mut guest_ram, &mut ledger, None)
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
        assert_eq!(result.disarmed_pages, 2);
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

        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        // Supersede page 1 with a newer GPU write.
        let _ = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(12),
                GpuFenceSeq::new(3),
            )
            .unwrap();

        let ticket = ReadbackTicket {
            owner: test_img_prod(0),
            source_work_seq: WorkSeq::new(10),
            fence_seq: GpuFenceSeq::new(2),
            guest_content_epoch: ContentEpoch::new(1),
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        // Full CPU overwrite on page 0 -> 0 bytes landed, yet page 0 still disarms while page 1 stays Producer.
        let cpu_writes = [CpuSubrangeWrite {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(PAGE),
            epoch: ContentEpoch::new(2),
        }];

        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        let res =
            complete_readback_landing(&ticket, &cpu_writes, &[], &mut guest_ram, &mut ledger, None)
                .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(res.plan.skipped_cpu_overwritten_bytes, ByteLen::new(PAGE));
        assert_eq!(res.plan.skipped_newer_gpu_write_bytes, ByteLen::new(PAGE));
        assert_eq!(res.plan.skipped_newer_landing_bytes, ByteLen::ZERO);
        assert_eq!(res.plan.skipped_superseded_bytes(), ByteLen::new(PAGE));
        assert_eq!(res.disarmed_pages, 1);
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
        let _ = ledger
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
            source_work_seq: WorkSeq::new(1),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: Vec::new(),
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(u64::MAX - 4),
                len: ByteLen::new(16),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let err_paddr = plan_safe_landing(&err_paddr_ticket, &[], &ledger).unwrap_err();
        assert!(matches!(err_paddr, ReadbackError::RangeOverflow { .. }));

        let err_staging_ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(1),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: Vec::new(),
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(16),
                staging_offset: ByteLen::new(u64::MAX - 4),
            }],
        };
        let err_staging = plan_safe_landing(&err_staging_ticket, &[], &ledger).unwrap_err();
        assert!(matches!(err_staging, ReadbackError::RangeOverflow { .. }));
        assert!(err_paddr.source().is_none());
        assert_ne!(err_paddr.to_string(), "");
    }

    #[test]
    fn apply_landing_rejects_oob_atomically_and_formats_errors() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let valid_ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(1),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(16),
            }],
        };
        let valid_plan = plan_safe_landing(&valid_ticket, &[], &ledger).unwrap();

        let small_staging = [0_u8; 32];
        let mut guest_ram = [0xEE_u8; 128];
        assert_eq!(
            apply_landing_to_buffer(&valid_plan, &small_staging, &mut guest_ram).unwrap_err(),
            ReadbackError::StagingOutOfBounds {
                offset: ByteLen::new(16),
                len: ByteLen::new(64),
                staging_len: 32,
            }
        );

        let good_staging = [0x12_u8; 128];
        let mut small_ram = [0xEE_u8; 32];
        assert_eq!(
            apply_landing_to_buffer(&valid_plan, &good_staging, &mut small_ram).unwrap_err(),
            ReadbackError::GuestRamOutOfBounds {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                guest_ram_len: 32,
            }
        );
        assert!(small_ram.iter().all(|&b| b == 0xEE));

        let ledger_err = ReadbackError::from(PageLedgerError::EmptyRange);
        assert!(ledger_err.source().is_some());
        assert_ne!(ledger_err.to_string(), "");
        let domain_err = ReadbackError::DomainMismatch {
            expected: ProducerDomain::BufferProducer,
            actual: ProducerDomain::ImageProducer,
        };
        assert!(domain_err.source().is_none());
        assert_ne!(domain_err.to_string(), "");
        assert_ne!(
            ReadbackError::StagingOutOfBounds {
                offset: ByteLen::ZERO,
                len: ByteLen::new(4),
                staging_len: 2,
            }
            .to_string(),
            ""
        );
        assert_ne!(
            ReadbackError::GuestRamOutOfBounds {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(4),
                guest_ram_len: 2,
            }
            .to_string(),
            ""
        );
    }

    #[test]
    fn complete_readback_landing_rejects_mismatched_token_domain_atomically() {
        let mut ledger = PageLedger::new(
            2,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (img_tokens, _) = ledger
            .mark_gpu_producer(
                test_img_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let bad_ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: img_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };

        let mut guest_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        assert_eq!(
            complete_readback_landing(&bad_ticket, &[], &[], &mut guest_ram, &mut ledger, None)
                .unwrap_err(),
            ReadbackError::DomainMismatch {
                expected: ProducerDomain::BufferProducer,
                actual: ProducerDomain::ImageProducer,
            }
        );
        // Ledger must remain completely unmutated (ContentEpoch == 0, still Producer).
        let snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(snap.content_epoch, ContentEpoch::ZERO);
        assert_eq!(snap.protection_state, PageProtectionState::Producer);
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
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
        let _ = ledger.unregister_producer_owner(test_buf_prod(1));

        let ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(10),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let plan = plan_safe_landing(&ticket, &[], &ledger).unwrap();
        assert_eq!(plan.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(plan.skipped_inactive_owner_bytes, ByteLen::ZERO);
        assert_eq!(plan.pages_kept_producer, Vec::new());
        assert_eq!(plan.pages_to_disarm, vec![PageIndex::ZERO]);

        let _ = ledger.unregister_producer_owner(test_buf_prod(0));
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let ranges = vec![ReadbackRange {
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

        let ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::new(1),
            page_tokens: tokens,
            ranges,
        };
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
                },
                LandingCopy {
                    paddr: GuestPAddr::new(0x300),
                    len: ByteLen::new(0x200),
                    staging_offset: ByteLen::new(0x300),
                },
            ]
        );

        let exact_plan = LandingPlan {
            copies: vec![LandingCopy {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(16),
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

        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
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

        let ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(10),
            fence_seq: GpuFenceSeq::new(2),
            guest_content_epoch: ticket_epoch,
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };

        let page_len = usize::try_from(PAGE).unwrap();
        let staging = vec![0x11_u8; 2 * page_len];
        let mut guest_ram = vec![0x00_u8; 2 * page_len];
        guest_ram[(page_len + 0x100)..(page_len + 0x180)].fill(0xEE);

        let result = complete_readback_landing(
            &ticket,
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
    fn landing_result_reports_no_watch_hits_on_empty_landing() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut empty_ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let (empty_tokens, _) = empty_ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let empty_ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: empty_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let full_cpu_overwrite = [CpuSubrangeWrite {
            paddr: GuestPAddr::ZERO,
            len: ByteLen::new(PAGE),
            epoch: ContentEpoch::new(1),
        }];
        let mut empty_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        let empty_res = complete_readback_landing(
            &empty_ticket,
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(10),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens,
            ranges: vec![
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
        };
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
        let res =
            complete_readback_landing(&ticket, &holes, &staging, &mut guest_ram, &mut ledger, None)
                .unwrap();
        assert_eq!(res.plan.copies.len(), 4);
        assert!(res.affected_buffers);
        assert!(res.affected_images);
        assert_eq!(res.latest_content_epoch, Some(ContentEpoch::new(4)));
    }

    #[test]
    fn plan_safe_landing_deduplicates_and_sorts_out_of_order_ranges() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let (tokens, _) = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::ZERO,
                ByteLen::new(3 * PAGE),
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                test_buf_prod(0),
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let ranges = vec![
            ReadbackRange {
                paddr: GuestPAddr::new(2 * PAGE),
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::ZERO,
            },
            ReadbackRange {
                paddr: GuestPAddr::new(PAGE),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::new(0x100),
            },
            ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::new(0x1100),
            },
            ReadbackRange {
                paddr: GuestPAddr::new(2 * PAGE + 0x200),
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::new(0x2100),
            },
            ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::new(0x2200),
            },
        ];
        let ticket = ReadbackTicket {
            owner: test_buf_prod(0),
            source_work_seq: WorkSeq::new(10),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens,
            ranges,
        };
        let plan = plan_safe_landing(&ticket, &[], &ledger).unwrap();
        assert_eq!(
            plan.pages_to_disarm,
            vec![PageIndex::ZERO, PageIndex::new(1)]
        );
        assert_eq!(plan.pages_kept_producer, vec![PageIndex::new(2)]);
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

        let (a_tokens, _) = ledger
            .mark_gpu_producer(
                buf_a,
                GuestPAddr::ZERO,
                ByteLen::new(0x100),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (b_tokens, _) = ledger
            .mark_gpu_producer(
                buf_b,
                GuestPAddr::new(0x800),
                ByteLen::new(0x100),
                WorkSeq::new(7),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let mut guest_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        let staging_a = [0xAA_u8; 0x100];
        let staging_b = [0xBB_u8; 0x100];

        let ticket_a = ReadbackTicket {
            owner: buf_a,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: a_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let res_a = complete_readback_landing(
            &ticket_a,
            &[],
            &staging_a,
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(res_a.plan.landed_bytes, ByteLen::new(0x100));
        assert_eq!(res_a.plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(res_a.plan.skipped_superseded_bytes(), ByteLen::ZERO);
        assert_eq!(res_a.plan.pages_kept_producer, vec![PageIndex::ZERO]);
        assert_eq!(res_a.disarmed_pages, 1);
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Producer
        );

        let ticket_b = ReadbackTicket {
            owner: buf_b,
            source_work_seq: WorkSeq::new(7),
            fence_seq: GpuFenceSeq::new(2),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: b_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0x800),
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let res_b = complete_readback_landing(
            &ticket_b,
            &[],
            &staging_b,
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
    fn out_of_order_landing_blocks_older_readback_via_landed_work_seq() {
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

        let r2 = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(7),
            fence_seq: GpuFenceSeq::new(2),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: r2_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let res2 =
            complete_readback_landing(&r2, &[], &staging_r2, &mut guest_ram, &mut ledger, None)
                .unwrap();
        assert_eq!(res2.plan.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(
            ledger
                .page_snapshot(PageIndex::ZERO)
                .unwrap()
                .protection_state,
            PageProtectionState::Untracked
        );

        let r1 = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: r1_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let res1 =
            complete_readback_landing(&r1, &[], &staging_r1, &mut guest_ram, &mut ledger, None)
                .unwrap();
        assert_eq!(res1.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(res1.plan.skipped_newer_gpu_write_bytes, ByteLen::ZERO);
        assert_eq!(res1.plan.skipped_newer_landing_bytes, ByteLen::new(PAGE));
        assert_eq!(res1.plan.skipped_superseded_bytes(), ByteLen::new(PAGE));
        assert_eq!(res1.plan.copies, Vec::new());
        assert!(guest_ram.iter().all(|&b| b == 0x77));
    }

    #[test]
    fn complete_readback_landing_rejects_invalid_tokens_and_owners_atomically() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner_a = test_buf_prod(1);
        let owner_b = test_buf_prod(2);

        let (a_tokens, _) = ledger
            .mark_gpu_producer(
                owner_a,
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (b_tokens, _) = ledger
            .mark_gpu_producer(
                owner_b,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(6),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let owner_mismatch = ReadbackTicket {
            owner: owner_a,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: b_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        assert_eq!(
            complete_readback_landing(&owner_mismatch, &[], &[], &mut guest_ram, &mut ledger, None)
                .unwrap_err(),
            ReadbackError::OwnerMismatch {
                expected: owner_a,
                actual: owner_b,
            }
        );

        let out_of_range = ReadbackTicket {
            owner: owner_a,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: a_tokens.clone(),
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        assert_eq!(
            complete_readback_landing(&out_of_range, &[], &[], &mut guest_ram, &mut ledger, None)
                .unwrap_err(),
            ReadbackError::TokenOutsideTicketRanges {
                page: PageIndex::new(1),
            }
        );
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::ZERO);
        for err in [
            ReadbackError::OwnerMismatch {
                expected: owner_a,
                actual: owner_b,
            },
            ReadbackError::TokenOutsideTicketRanges {
                page: PageIndex::ZERO,
            },
        ] {
            assert!(err.source().is_none());
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn complete_readback_landing_rejects_missing_and_duplicate_tokens_atomically() {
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
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let missing_token = ReadbackTicket {
            owner: owner_a,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![a_tokens[0]],
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(2 * PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        assert_eq!(
            complete_readback_landing(&missing_token, &[], &[], &mut guest_ram, &mut ledger, None)
                .unwrap_err(),
            ReadbackError::RangeMissingArmToken {
                page: PageIndex::new(1),
            }
        );

        let dup_token = ReadbackTicket {
            owner: owner_a,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![a_tokens[0], a_tokens[0]],
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        assert_eq!(
            complete_readback_landing(&dup_token, &[], &[], &mut guest_ram, &mut ledger, None)
                .unwrap_err(),
            ReadbackError::DuplicatePageToken {
                page: PageIndex::ZERO,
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
        for err in [
            ReadbackError::RangeMissingArmToken {
                page: PageIndex::ZERO,
            },
            ReadbackError::DuplicatePageToken {
                page: PageIndex::ZERO,
            },
        ] {
            assert!(err.source().is_none());
            assert_ne!(err.to_string(), "");
        }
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(0x400),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        ledger.set_content_epoch_for_test(ContentEpoch::new(u64::MAX));

        let ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::new(u64::MAX),
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x400),
                staging_offset: ByteLen::ZERO,
            }],
        };

        let staging = vec![0x99_u8; 0x400];
        let mut guest_ram = vec![0xAA_u8; usize::try_from(PAGE).unwrap()];
        assert_eq!(
            complete_readback_landing(&ticket, &[], &staging, &mut guest_ram, &mut ledger, None)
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
                    WorkSeq::ZERO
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let first_ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens.clone(),
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x400),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let staging1 = vec![0x41_u8; 0x400];
        let mut guest_ram = vec![0x00_u8; usize::try_from(PAGE).unwrap()];
        let res1 = complete_readback_landing(
            &first_ticket,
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

        let second_ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::new(1),
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(0x400),
                len: ByteLen::new(0xC00),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let staging2 = vec![0x42_u8; 0xC00];
        let res2 = complete_readback_landing(
            &second_ticket,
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger.unregister_producer_owner(owner);

        let ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let page_len = usize::try_from(PAGE).unwrap();
        let staging = vec![0x99_u8; page_len];
        let mut guest_ram = vec![0xAA_u8; page_len];
        let res =
            complete_readback_landing(&ticket, &[], &staging, &mut guest_ram, &mut ledger, None)
                .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(res.plan.skipped_inactive_owner_bytes, ByteLen::new(PAGE));
        assert_eq!(res.plan.pages_to_disarm, Vec::<PageIndex>::new());
        assert_eq!(res.plan.pages_kept_producer, Vec::<PageIndex>::new());
        assert_eq!(res.disarmed_pages, 0);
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
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        // Same WorkSeq(5), newer arm_gen splits interior [0x200, 0x400) and tail [0x700, 0x800).
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x200),
                ByteLen::new(0x200),
                WorkSeq::new(5),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(0x700),
                ByteLen::new(0x100),
                WorkSeq::new(5),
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

        let partial_ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: stale_tokens,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x700),
                staging_offset: ByteLen::new(0x10),
            }],
        };
        let plan = plan_safe_landing(&partial_ticket, &[], &ledger).unwrap();
        assert_eq!(plan.skipped_newer_gpu_write_bytes, ByteLen::new(0x300));
        assert_eq!(plan.skipped_inactive_owner_bytes, ByteLen::new(0x200));
        assert_eq!(plan.landed_bytes, ByteLen::new(0x200));
        assert_eq!(
            plan.copies,
            vec![LandingCopy {
                paddr: GuestPAddr::new(0x400),
                len: ByteLen::new(0x200),
                staging_offset: ByteLen::new(0x410),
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
            .mark_gpu_producer(
                full_overwrite_owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                full_overwrite_owner,
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let stale_ticket = ReadbackTicket {
            owner: full_overwrite_owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: old_tok,
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(PAGE),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let mut guest_ram = vec![0x00_u8; usize::try_from(2 * PAGE).unwrap()];
        let stale_res =
            complete_readback_landing(&stale_ticket, &[], &[], &mut guest_ram, &mut ledger, None)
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

        let huge_ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: Vec::new(),
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(1_u64 << 40),
                staging_offset: ByteLen::ZERO,
            }],
        };
        assert_eq!(
            plan_safe_landing(&huge_ticket, &[], &ledger).unwrap_err(),
            ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: PageIndex::new((1_u64 << 28) - 1),
                total_pages: 8,
            })
        );

        let exact_oob_ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: Vec::new(),
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(8 * PAGE),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        assert_eq!(
            plan_safe_landing(&exact_oob_ticket, &[], &ledger).unwrap_err(),
            ReadbackError::Ledger(PageLedgerError::PageOutOfBounds {
                page: PageIndex::new(8),
                total_pages: 8,
            })
        );
    }

    #[test]
    fn validate_ticket_tokens_checks_sorted_interval_gap_bounds() {
        let mut ledger = PageLedger::new(
            8,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let owner = test_img_prod(115);
        let (tok_0, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let (tok_3, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::new(3 * PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let before_first = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![tok_0[0], tok_3[0]],
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(3 * PAGE),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            }],
        };
        assert_eq!(
            plan_safe_landing(&before_first, &[], &ledger).unwrap_err(),
            ReadbackError::TokenOutsideTicketRanges {
                page: PageIndex::ZERO,
            }
        );

        let mut gap_tok = tok_0[0];
        gap_tok.page = PageIndex::new(1);
        let between_intervals = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(1),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: vec![tok_0[0], gap_tok],
            ranges: vec![
                ReadbackRange {
                    paddr: GuestPAddr::ZERO,
                    len: ByteLen::new(PAGE),
                    staging_offset: ByteLen::ZERO,
                },
                ReadbackRange {
                    paddr: GuestPAddr::new(3 * PAGE),
                    len: ByteLen::new(PAGE),
                    staging_offset: ByteLen::ZERO,
                },
            ],
        };
        assert_eq!(
            plan_safe_landing(&between_intervals, &[], &ledger).unwrap_err(),
            ReadbackError::TokenOutsideTicketRanges {
                page: PageIndex::new(1),
            }
        );
    }

    #[test]
    fn complete_readback_landing_preserves_producer_for_retry_when_copy_fails() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(130);
        let (tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                GuestPAddr::ZERO,
                ByteLen::new(128),
                WorkSeq::new(5),
                GpuFenceSeq::new(3),
            )
            .unwrap();
        // Partial readback of first 64 bytes uses a newer readback fence 10 (> arm fence 3).
        let _ = ledger
            .begin_landing(owner, &[PageIndex::ZERO], GpuFenceSeq::new(10))
            .unwrap();
        let make_ticket = |addr: u64, fence: u64, epoch: u64| ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(5),
            fence_seq: GpuFenceSeq::new(fence),
            guest_content_epoch: ContentEpoch::new(epoch),
            page_tokens: tokens.clone(),
            ranges: vec![ReadbackRange {
                paddr: GuestPAddr::new(addr),
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
            }],
        };
        let ticket = make_ticket(0, 10, 0);

        // 1. Truncated staging (63 bytes for 64-byte landing) fails atomically.
        let mut guest_ram = vec![0x11_u8; 128];
        assert_eq!(
            complete_readback_landing(&ticket, &[], &[0x5A; 63], &mut guest_ram, &mut ledger, None)
                .unwrap_err(),
            ReadbackError::StagingOutOfBounds {
                offset: ByteLen::ZERO,
                len: ByteLen::new(64),
                staging_len: 63,
            }
        );
        assert!(guest_ram.iter().all(|&b| b == 0x11));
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

        // 2. Short guest RAM also fails atomically without disarming producer.
        let mut short_ram = vec![0x22_u8; 32];
        assert_eq!(
            complete_readback_landing(&ticket, &[], &[0x5A; 64], &mut short_ram, &mut ledger, None)
                .unwrap_err(),
            ReadbackError::GuestRamOutOfBounds {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(64),
                guest_ram_len: 32,
            }
        );
        assert!(short_ram.iter().all(|&b| b == 0x22));
        assert_eq!(ledger.current_content_epoch(), ContentEpoch::ZERO);

        // 3. Retry with valid 64-byte staging lands all 64 bytes and clears Landing(10) -> Producer.
        let res =
            complete_readback_landing(&ticket, &[], &[0x5A; 64], &mut guest_ram, &mut ledger, None)
                .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::new(64));
        assert!(guest_ram[..64].iter().all(|&b| b == 0x5A));
        assert!(guest_ram[64..].iter().all(|&b| b == 0x11));
        let mid_snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(mid_snap.protection_state, PageProtectionState::Producer);
        assert_eq!(mid_snap.visibility, VisibilityState::DeviceDirty);

        // 4. Completing [64..128) disarms cleanly to GuestAuthoritative.
        let rest_res = complete_readback_landing(
            &make_ticket(64, 11, 1),
            &[],
            &[0xA5; 64],
            &mut guest_ram,
            &mut ledger,
            None,
        )
        .unwrap();
        assert_eq!(rest_res.plan.landed_bytes, ByteLen::new(64));
        assert!(guest_ram[64..].iter().all(|&b| b == 0xA5));
        let done_snap = ledger.page_snapshot(PageIndex::ZERO).unwrap();
        assert_eq!(done_snap.protection_state, PageProtectionState::Untracked);
        assert_eq!(done_snap.visibility, VisibilityState::GuestAuthoritative);
    }

    #[test]
    fn complete_readback_landing_with_supports_sparse_destination_and_retries_atomically() {
        let host_4k = HostPageSize::new(4096).unwrap();
        let mut ledger = PageLedger::new(1024, host_4k, PageRewatchConfig::Always).unwrap();
        let owner = test_buf_prod(131);
        // High guest physical page without allocating a contiguous 0..paddr buffer.
        let high_page = PageIndex::new(500);
        let high_paddr = GuestPAddr::new(high_page.get() * PAGE);
        let (tokens, _) = ledger
            .mark_gpu_producer(
                owner,
                high_paddr,
                ByteLen::new(64),
                WorkSeq::new(7),
                GpuFenceSeq::new(4),
            )
            .unwrap();
        let _ = ledger
            .begin_landing(owner, &[high_page], GpuFenceSeq::new(9))
            .unwrap();
        let ticket = ReadbackTicket {
            owner,
            source_work_seq: WorkSeq::new(7),
            fence_seq: GpuFenceSeq::new(9),
            guest_content_epoch: ContentEpoch::ZERO,
            page_tokens: tokens,
            ranges: vec![ReadbackRange {
                paddr: high_paddr,
                len: ByteLen::new(64),
                staging_offset: ByteLen::ZERO,
            }],
        };

        // 1. Failing apply_plan leaves sparse RAM and ledger completely untouched.
        let mut sparse_ram: BTreeMap<u64, Vec<u8>> = BTreeMap::new();
        let fail = complete_readback_landing_with(&ticket, &[], &mut ledger, None, |_| {
            Err(ReadbackError::StagingOutOfBounds {
                offset: ByteLen::ZERO,
                len: ByteLen::new(64),
                staging_len: 32,
            })
        });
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
        let res = complete_readback_landing_with(&ticket, &[], &mut ledger, None, |plan| {
            for copy in &plan.copies {
                let off = usize::try_from(copy.staging_offset.get()).unwrap();
                let len = usize::try_from(copy.len.get()).unwrap();
                sparse_ram.insert(copy.paddr.get(), staging[off..off + len].to_vec());
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::new(64));
        assert_eq!(sparse_ram.get(&high_paddr.get()), Some(&vec![0xC3_u8; 64]));
        assert_eq!(
            ledger.page_snapshot(high_page).unwrap().protection_state,
            PageProtectionState::Untracked
        );
    }
}
