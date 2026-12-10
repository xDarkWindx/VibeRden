//! Safe GPU → host readback planning and landing (`docs/architecture.md` §7.3).
//!
//! Eliminates `SB2-B2` and `D1-B1` readback landing races by enforcing two rules at landing time:
//! 1. **Rule 1 (`WorkSeq` guard):** never disarm `gpu_producer` or overwrite bytes on a page whose
//!    current producer [`WorkSeq`] exceeds the readback's `source_work_seq`.
//! 2. **Rule 2 (`ContentEpoch` sub-range guard):** only land bytes on sub-ranges not written by the
//!    CPU since `guest_content_epoch`.

use std::collections::BTreeSet;
use std::error::Error;
use std::fmt;

use viberden_types::{
    ByteLen, ContentEpoch, FrameId, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr, PageIndex, WorkSeq,
};

use crate::page_ledger::{
    EmulatorWriteKind, PageLedger, PageLedgerError, ProducerArmToken, ProducerDomain,
    ProtectionBatch,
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
    /// Producer domain covered by this readback.
    pub domain: ProducerDomain,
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
    /// Pages not superseded by newer GPU work that are eligible for [`PageLedger::disarm_gpu_producer`].
    pub pages_to_disarm: Vec<PageIndex>,
    /// Pages where newer GPU writes (`WorkSeq > source_work_seq`) superseded this readback.
    pub pages_kept_producer: Vec<PageIndex>,
    /// Total bytes scheduled for landing into guest RAM.
    pub landed_bytes: ByteLen,
    /// Bytes skipped because newer CPU writes (`epoch > guest_content_epoch`) won.
    pub skipped_cpu_overwritten_bytes: ByteLen,
    /// Bytes skipped because newer GPU work (`WorkSeq > source_work_seq`) superseded the page.
    pub skipped_superseded_bytes: ByteLen,
}

/// Result of executing a full readback landing against a [`PageLedger`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ReadbackLandingResult {
    /// Computed safe-landing copy & page disposition plan.
    pub plan: LandingPlan,
    /// Number of pages whose producer token disarmed cleanly.
    pub disarmed_pages: usize,
    /// Number of pages kept `Producer` because newer GPU work superseded the readback.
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
            | Self::DomainMismatch { .. } => None,
        }
    }
}

/// Computes a safe readback landing plan enforcing §7.3 Rule 1 (`WorkSeq`) and Rule 2 (`ContentEpoch`).
pub fn plan_safe_landing(
    ranges: &[ReadbackRange],
    domain: ProducerDomain,
    source_work_seq: WorkSeq,
    guest_content_epoch: ContentEpoch,
    cpu_writes: &[CpuSubrangeWrite],
    ledger: &PageLedger,
) -> Result<LandingPlan, ReadbackError> {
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

    let merged_cpu_writes = merge_cpu_writes_after(cpu_writes, guest_content_epoch)?;
    let mut plan = LandingPlan::default();
    let mut disarm_pages = BTreeSet::new();
    let mut kept_pages = BTreeSet::new();
    let mut landed_total = 0_u64;
    let mut skipped_cpu_total = 0_u64;
    let mut skipped_superseded_total = 0_u64;

    for &range in ranges {
        if range.len.is_zero() {
            continue;
        }
        let range_end = range.paddr.get().saturating_add(range.len.get());
        let start_page = PageIndex::from_paddr(range.paddr);
        let end_page = PageIndex::new(range_end.div_ceil(GUEST_PAGE_SIZE));
        let mut cur_addr = range.paddr.get();
        let mut cur_staging = range.staging_offset.get();

        for page_raw in start_page.get()..end_page.get() {
            let page = PageIndex::new(page_raw);
            let page_end = page_raw.saturating_add(1).saturating_mul(GUEST_PAGE_SIZE);
            let slice_end = page_end.min(range_end);
            let slice_len = slice_end.saturating_sub(cur_addr);

            let snap = ledger.page_snapshot(page)?;
            let slot = snap.producer_slot(domain);
            if slot.active_count > 0 && slot.latest_work_seq.get() > source_work_seq.get() {
                let _ = kept_pages.insert(page);
                skipped_superseded_total = skipped_superseded_total.saturating_add(slice_len);
            } else {
                let _ = disarm_pages.insert(page);
                subtract_cpu_writes(
                    cur_addr,
                    slice_end,
                    cur_staging,
                    &merged_cpu_writes,
                    &mut plan.copies,
                    &mut landed_total,
                    &mut skipped_cpu_total,
                );
            }

            cur_addr = slice_end;
            cur_staging = cur_staging.saturating_add(slice_len);
        }
    }

    plan.pages_to_disarm = disarm_pages.into_iter().collect();
    plan.pages_kept_producer = kept_pages.into_iter().collect();
    plan.landed_bytes = ByteLen::new(landed_total);
    plan.skipped_cpu_overwritten_bytes = ByteLen::new(skipped_cpu_total);
    plan.skipped_superseded_bytes = ByteLen::new(skipped_superseded_total);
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

/// Plans and applies readback metadata updates against `ledger`, bumping `ContentEpoch` via the
/// single write path and disarming only non-superseded producer pages.
pub fn complete_readback_landing(
    ticket: &ReadbackTicket,
    cpu_writes: &[CpuSubrangeWrite],
    ledger: &mut PageLedger,
    frame_id: Option<FrameId>,
) -> Result<ReadbackLandingResult, ReadbackError> {
    for &token in &ticket.page_tokens {
        if token.domain != ticket.domain {
            return Err(ReadbackError::DomainMismatch {
                expected: ticket.domain,
                actual: token.domain,
            });
        }
    }

    let plan = plan_safe_landing(
        &ticket.ranges,
        ticket.domain,
        ticket.source_work_seq,
        ticket.guest_content_epoch,
        cpu_writes,
        ledger,
    )?;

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

    for &token in &ticket.page_tokens {
        if plan.pages_kept_producer.binary_search(&token.page).is_ok() {
            superseded_disarms = superseded_disarms.saturating_add(1);
            continue;
        }
        if plan.pages_to_disarm.binary_search(&token.page).is_err() {
            continue;
        }
        match ledger.disarm_gpu_producer(token, ticket.source_work_seq)? {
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

fn subtract_cpu_writes(
    slice_start: u64,
    slice_end: u64,
    slice_staging: u64,
    merged_cpu_writes: &[(u64, u64)],
    copies: &mut Vec<LandingCopy>,
    landed_total: &mut u64,
    skipped_cpu_total: &mut u64,
) {
    let mut cursor = slice_start;
    for &(w_start, w_end) in merged_cpu_writes {
        if w_end <= cursor {
            continue;
        }
        if w_start >= slice_end {
            break;
        }
        if w_start > cursor {
            let emit_len = w_start.saturating_sub(cursor);
            let staging_offset = slice_staging.saturating_add(cursor.saturating_sub(slice_start));
            push_coalesced_copy(copies, cursor, emit_len, staging_offset);
            *landed_total = landed_total.saturating_add(emit_len);
        }
        let ov_start = cursor.max(w_start);
        let ov_end = slice_end.min(w_end);
        *skipped_cpu_total = skipped_cpu_total.saturating_add(ov_end.saturating_sub(ov_start));
        cursor = ov_end;
        if cursor >= slice_end {
            break;
        }
    }

    if cursor < slice_end {
        let emit_len = slice_end.saturating_sub(cursor);
        let staging_offset = slice_staging.saturating_add(cursor.saturating_sub(slice_start));
        push_coalesced_copy(copies, cursor, emit_len, staging_offset);
        *landed_total = landed_total.saturating_add(emit_len);
    }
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
    use std::error::Error;

    use viberden_types::{
        ByteLen, ContentEpoch, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr, HostPageIndex,
        HostPageSize, PageIndex, VisibilityState, WorkSeq, WriterId,
    };

    use super::{
        CpuSubrangeWrite, LandingCopy, LandingPlan, ReadbackError, ReadbackRange, ReadbackTicket,
        ReadbackWaitStats, apply_landing_to_buffer, complete_readback_landing,
        merge_cpu_writes_after, plan_safe_landing,
    };
    use crate::page_ledger::{
        EmulatorWriteKind, HostPageAccess, PageLedger, PageLedgerError, PageProtectionState,
        PageRewatchConfig, ProducerDomain,
    };
    use crate::write_log::{CpuWriteLogBank, extract_cpu_writes_since};

    const PAGE: u64 = GUEST_PAGE_SIZE;

    #[test]
    fn rule1_keeps_page_producer_when_newer_work_seq_supersedes_readback() {
        let mut ledger = PageLedger::new(
            4,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        ledger
            .mark_gpu_producer(
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                ProducerDomain::ImageProducer,
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        // Page 1 receives newer GPU write at WorkSeq 11, while page 0 stays at WorkSeq 10.
        ledger
            .mark_gpu_producer(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ProducerDomain::ImageProducer,
                WorkSeq::new(11),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let ranges = [ReadbackRange {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(2 * PAGE),
            staging_offset: ByteLen::ZERO,
        }];

        // Exact boundary source_work_seq == 10: page 0 (10 <= 10) disarms & lands; page 1 (11 > 10) stays Producer.
        let plan_10 = plan_safe_landing(
            &ranges,
            ProducerDomain::ImageProducer,
            WorkSeq::new(10),
            ContentEpoch::ZERO,
            &[],
            &ledger,
        )
        .unwrap();
        assert_eq!(plan_10.pages_to_disarm, vec![PageIndex::ZERO]);
        assert_eq!(plan_10.pages_kept_producer, vec![PageIndex::new(1)]);
        assert_eq!(plan_10.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(plan_10.skipped_superseded_bytes, ByteLen::new(PAGE));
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
        let plan_11 = plan_safe_landing(
            &ranges,
            ProducerDomain::ImageProducer,
            WorkSeq::new(11),
            ContentEpoch::ZERO,
            &[],
            &ledger,
        )
        .unwrap();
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
        ledger
            .mark_gpu_producer(
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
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

        let plan = plan_safe_landing(
            &ranges,
            ProducerDomain::BufferProducer,
            WorkSeq::new(5),
            ContentEpoch::new(10),
            &cpu_writes,
            &ledger,
        )
        .unwrap();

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
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(20),
                GpuFenceSeq::new(4),
            )
            .unwrap();
        // Page 1 also has an active ImageProducer; page 0 only has BufferProducer.
        let _ = ledger
            .mark_gpu_producer(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ProducerDomain::ImageProducer,
                WorkSeq::new(21),
                GpuFenceSeq::new(5),
            )
            .unwrap();

        let ticket = ReadbackTicket {
            domain: ProducerDomain::BufferProducer,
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

        let result = complete_readback_landing(&ticket, &[], &mut ledger, None).unwrap();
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
                GuestPAddr::new(0),
                ByteLen::new(2 * PAGE),
                ProducerDomain::ImageProducer,
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        // Supersede page 1 with a newer GPU write.
        let _ = ledger
            .mark_gpu_producer(
                GuestPAddr::new(PAGE),
                ByteLen::new(PAGE),
                ProducerDomain::ImageProducer,
                WorkSeq::new(12),
                GpuFenceSeq::new(3),
            )
            .unwrap();

        let ticket = ReadbackTicket {
            domain: ProducerDomain::ImageProducer,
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

        let res = complete_readback_landing(&ticket, &cpu_writes, &mut ledger, None).unwrap();
        assert_eq!(res.plan.landed_bytes, ByteLen::ZERO);
        assert_eq!(res.plan.skipped_cpu_overwritten_bytes, ByteLen::new(PAGE));
        assert_eq!(res.plan.skipped_superseded_bytes, ByteLen::new(PAGE));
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
        ledger
            .mark_gpu_producer(
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let err_paddr = plan_safe_landing(
            &[ReadbackRange {
                paddr: GuestPAddr::new(u64::MAX - 4),
                len: ByteLen::new(16),
                staging_offset: ByteLen::ZERO,
            }],
            ProducerDomain::BufferProducer,
            WorkSeq::new(1),
            ContentEpoch::ZERO,
            &[],
            &ledger,
        )
        .unwrap_err();
        assert!(matches!(err_paddr, ReadbackError::RangeOverflow { .. }));

        let err_staging = plan_safe_landing(
            &[ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(16),
                staging_offset: ByteLen::new(u64::MAX - 4),
            }],
            ProducerDomain::BufferProducer,
            WorkSeq::new(1),
            ContentEpoch::ZERO,
            &[],
            &ledger,
        )
        .unwrap_err();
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
        ledger
            .mark_gpu_producer(
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let valid_plan = plan_safe_landing(
            &[ReadbackRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(64),
                staging_offset: ByteLen::new(16),
            }],
            ProducerDomain::BufferProducer,
            WorkSeq::new(1),
            ContentEpoch::ZERO,
            &[],
            &ledger,
        )
        .unwrap();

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
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                ProducerDomain::ImageProducer,
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();

        let bad_ticket = ReadbackTicket {
            domain: ProducerDomain::BufferProducer,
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

        assert_eq!(
            complete_readback_landing(&bad_ticket, &[], &mut ledger, None).unwrap_err(),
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
        let _ = ledger
            .mark_gpu_producer(
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();
        let _ = ledger
            .unregister_producer_owner(
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
            )
            .unwrap();

        let ranges = [ReadbackRange {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(PAGE),
            staging_offset: ByteLen::ZERO,
        }];
        let plan = plan_safe_landing(
            &ranges,
            ProducerDomain::BufferProducer,
            WorkSeq::new(10),
            ContentEpoch::ZERO,
            &[],
            &ledger,
        )
        .unwrap();
        assert_eq!(plan.landed_bytes, ByteLen::new(PAGE));
        assert_eq!(plan.pages_kept_producer, Vec::new());
        assert_eq!(plan.pages_to_disarm, vec![PageIndex::ZERO]);
    }

    #[test]
    fn rule2_boundary_writes_and_exact_fit_landing_buffers_preserve_exact_slices() {
        let mut ledger = PageLedger::new(
            1,
            HostPageSize::new(4096).unwrap(),
            PageRewatchConfig::Always,
        )
        .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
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

        let plan = plan_safe_landing(
            &ranges,
            ProducerDomain::BufferProducer,
            WorkSeq::new(5),
            ContentEpoch::new(1),
            &cpu_writes,
            &ledger,
        )
        .unwrap();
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
        let (tokens, _) = ledger
            .mark_gpu_producer(
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(10),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let p1_write_addr = GuestPAddr::new(PAGE + 0x100);
        let p1_epoch = push_trapped_cpu_write(&mut ledger, &mut write_log, p1_write_addr, 0x80);
        assert_eq!(p1_epoch, ContentEpoch::new(6));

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
            domain: ProducerDomain::BufferProducer,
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

        let result = complete_readback_landing(&ticket, &newer_writes, &mut ledger, None).unwrap();
        assert_eq!(result.plan.landed_bytes, ByteLen::new(2 * PAGE - 0x80));
        assert_eq!(
            result.plan.skipped_cpu_overwritten_bytes,
            ByteLen::new(0x80)
        );
        let _ = apply_landing_to_buffer(&result.plan, &staging, &mut guest_ram).unwrap();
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
    fn landing_result_aggregates_watch_hits_and_content_epoch() {
        let host_4k = HostPageSize::new(4096).unwrap();

        let mut empty_ledger = PageLedger::new(2, host_4k, PageRewatchConfig::Always).unwrap();
        let (empty_tokens, _) = empty_ledger
            .mark_gpu_producer(
                GuestPAddr::ZERO,
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(5),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let empty_ticket = ReadbackTicket {
            domain: ProducerDomain::BufferProducer,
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
        let empty_res =
            complete_readback_landing(&empty_ticket, &full_cpu_overwrite, &mut empty_ledger, None)
                .unwrap();
        assert!(!empty_res.affected_buffers);
        assert!(!empty_res.affected_images);
        assert_eq!(empty_res.latest_content_epoch, None);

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
                GuestPAddr::ZERO,
                ByteLen::new(2 * PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let ticket = ReadbackTicket {
            domain: ProducerDomain::BufferProducer,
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
                epoch: ContentEpoch::new(1),
            },
            CpuSubrangeWrite {
                paddr: GuestPAddr::new(PAGE + 0x200),
                len: ByteLen::new(0x200),
                epoch: ContentEpoch::new(2),
            },
        ];
        let res = complete_readback_landing(&ticket, &holes, &mut ledger, None).unwrap();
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
        let _ = ledger
            .mark_gpu_producer(
                GuestPAddr::ZERO,
                ByteLen::new(3 * PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(10),
                GpuFenceSeq::new(1),
            )
            .unwrap();
        let _ = ledger
            .mark_gpu_producer(
                GuestPAddr::new(2 * PAGE),
                ByteLen::new(PAGE),
                ProducerDomain::BufferProducer,
                WorkSeq::new(20),
                GpuFenceSeq::new(2),
            )
            .unwrap();

        let ranges = [
            ReadbackRange {
                paddr: GuestPAddr::new(2 * PAGE),
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::ZERO,
            },
            ReadbackRange {
                paddr: GuestPAddr::new(PAGE),
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::new(0x100),
            },
            ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::new(0x200),
            },
            ReadbackRange {
                paddr: GuestPAddr::new(2 * PAGE + 0x200),
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::new(0x300),
            },
            ReadbackRange {
                paddr: GuestPAddr::ZERO,
                len: ByteLen::new(0x100),
                staging_offset: ByteLen::new(0x400),
            },
        ];
        let plan = plan_safe_landing(
            &ranges,
            ProducerDomain::BufferProducer,
            WorkSeq::new(10),
            ContentEpoch::ZERO,
            &[],
            &ledger,
        )
        .unwrap();
        assert_eq!(
            plan.pages_to_disarm,
            vec![PageIndex::ZERO, PageIndex::new(1)]
        );
        assert_eq!(plan.pages_kept_producer, vec![PageIndex::new(2)]);
    }
}
