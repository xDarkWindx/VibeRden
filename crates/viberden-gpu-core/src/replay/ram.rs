//! Bounded 4 KiB sparse guest RAM and [`ReplayLimits`] for pure `.vrtrace` replay.

use std::collections::{BTreeMap, BTreeSet};

use viberden_memory_model::GmmuAddressSpace;
use viberden_types::{ByteLen, GUEST_PAGE_MASK, GpuVAddr, GuestPAddr, PageIndex, SpanSegment};

use crate::pipeline::{PipelineError as E, RenderPacket};
use crate::vrtrace::{VrTraceRecord, VrTraceWriter, Xxh3Hash128};

const LAST_GUEST_PAGE: u64 = u64::MAX - GUEST_PAGE_MASK;
const PAGE_USIZE: usize = 4096;

/// Fail-closed anti-OOM caps enforced during pure `.vrtrace` replay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayLimits {
    pub max_guest_ram_bytes: usize,
    pub max_address_spaces: u32,
    pub max_channels: u32,
    pub max_buffers: u32,
    pub max_images: u32,
    pub max_pipelines: u32,
    pub max_packets_per_frame: usize,
    pub max_total_packets: usize,
    pub max_total_materialized_bytes: usize,
}

impl Default for ReplayLimits {
    fn default() -> Self {
        Self {
            max_guest_ram_bytes: 16 * 1024 * 1024,
            max_address_spaces: 64,
            max_channels: 64,
            max_buffers: 4_096,
            max_images: 1_024,
            max_pipelines: 256,
            max_packets_per_frame: 65_536,
            max_total_packets: 262_144,
            max_total_materialized_bytes: 64 * 1024 * 1024,
        }
    }
}

impl ReplayLimits {
    /// Rejects any zero limit field.
    pub fn validate(&self) -> Result<(), E> {
        let l = self;
        let checks = [
            (l.max_guest_ram_bytes == 0, "max_guest_ram_bytes is zero"),
            (l.max_address_spaces == 0, "max_address_spaces is zero"),
            (l.max_channels == 0, "max_channels is zero"),
            (l.max_buffers == 0, "max_buffers is zero"),
            (l.max_images == 0, "max_images is zero"),
            (l.max_pipelines == 0, "max_pipelines is zero"),
            (
                l.max_packets_per_frame == 0,
                "max_packets_per_frame is zero",
            ),
            (l.max_total_packets == 0, "max_total_packets is zero"),
            (
                l.max_total_materialized_bytes == 0,
                "max_total_materialized_bytes is zero",
            ),
        ];
        for (zero, msg) in checks {
            if zero {
                return Err(E::ResourceError(msg));
            }
        }
        Ok(())
    }
}

/// Checked-arithmetic total packet and materialized-byte budget enforced before allocating/cloning.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct MaterializationBudget {
    total_packets: u64,
    total_bytes: u64,
    max_total_packets: u64,
    max_total_bytes: u64,
}

impl MaterializationBudget {
    pub(super) fn new(max_total_packets: usize, max_total_bytes: usize) -> Self {
        Self {
            total_packets: 0,
            total_bytes: 0,
            max_total_packets: to_u64(max_total_packets),
            max_total_bytes: to_u64(max_total_bytes),
        }
    }

    pub(super) const fn total_packets(&self) -> u64 {
        self.total_packets
    }

    pub(super) const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub(super) fn check_additional_bytes(
        &self,
        add_bytes: u64,
        frame_ordinal: u64,
    ) -> Result<u64, E> {
        let Some(next) = self.total_bytes.checked_add(add_bytes) else {
            return Err(E::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: u64::MAX,
                limit: self.max_total_bytes,
                frame_ordinal,
            });
        };
        if next > self.max_total_bytes {
            return Err(E::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: next,
                limit: self.max_total_bytes,
                frame_ordinal,
            });
        }
        Ok(next)
    }

    pub(super) fn charge_bytes(&mut self, add_bytes: u64, frame_ordinal: u64) -> Result<(), E> {
        let next = self.check_additional_bytes(add_bytes, frame_ordinal)?;
        self.total_bytes = next;
        Ok(())
    }

    pub(super) fn charge_packet(
        &mut self,
        payload_bytes: u64,
        frame_ordinal: u64,
    ) -> Result<(), E> {
        let Some(next_pkts) = self.total_packets.checked_add(1) else {
            return Err(E::MaterializationLimitExceeded {
                field: "max_total_packets",
                requested: u64::MAX,
                limit: self.max_total_packets,
                frame_ordinal,
            });
        };
        if next_pkts > self.max_total_packets {
            return Err(E::MaterializationLimitExceeded {
                field: "max_total_packets",
                requested: next_pkts,
                limit: self.max_total_packets,
                frame_ordinal,
            });
        }
        let Some(pkt_bytes) = to_u64(size_of::<RenderPacket>()).checked_add(payload_bytes) else {
            return Err(E::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: u64::MAX,
                limit: self.max_total_bytes,
                frame_ordinal,
            });
        };
        let next_bytes = self.check_additional_bytes(pkt_bytes, frame_ordinal)?;
        self.total_packets = next_pkts;
        self.total_bytes = next_bytes;
        Ok(())
    }
}

pub(super) fn to_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

fn page_base_of(idx: PageIndex) -> u64 {
    idx.base_paddr().map_or(0, GuestPAddr::get)
}

fn page_parts(addr: GuestPAddr) -> (u64, usize) {
    let off = usize::try_from(addr.page_offset()).unwrap_or(0);
    (page_base_of(addr.page_index()), off)
}

/// Bounded 4 KiB page-granular sparse guest physical RAM used by [`super::TraceReplaySession`].
#[derive(Debug)]
pub(super) struct GuestSparseRam {
    pages: BTreeMap<u64, Box<[u8; PAGE_USIZE]>>,
    max_bytes: usize,
}

impl GuestSparseRam {
    pub(super) const fn new(max_bytes: usize) -> Self {
        Self {
            pages: BTreeMap::new(),
            max_bytes,
        }
    }

    /// Writes `bytes` at `paddr`, validating capacity atomically before allocating new pages and
    /// rejecting writes touching the last 64-bit page (`0xFFFF_FFFF_FFFF_F000`).
    pub(super) fn write(&mut self, paddr: GuestPAddr, bytes: &[u8]) -> Result<(), E> {
        use E::ResourceError as Res;
        if bytes.is_empty() {
            return Ok(());
        }
        let end = paddr
            .get()
            .checked_add(to_u64(bytes.len()))
            .ok_or(Res("write wrap"))?;
        if end > LAST_GUEST_PAGE {
            return Err(Res("guest write reaches last 64-bit page"));
        }
        let first_idx = paddr.page_index().get();
        let last_idx = GuestPAddr::new(end.saturating_sub(1)).page_index().get();
        let missing = (first_idx..=last_idx)
            .filter(|&i| !self.pages.contains_key(&page_base_of(PageIndex::new(i))))
            .count();
        let next = self
            .pages
            .len()
            .saturating_add(missing)
            .saturating_mul(PAGE_USIZE);
        if next > self.max_bytes {
            let (act, lim) = (to_u64(next), to_u64(self.max_bytes));
            return Err(E::ReplayLimitExceeded("max_guest_ram_bytes", act, lim));
        }

        let (mut cur, mut rest) = (paddr, bytes);
        while !rest.is_empty() {
            let (base, off) = page_parts(cur);
            let step = PAGE_USIZE.saturating_sub(off).min(rest.len());
            let Some((chunk, tail)) = rest.split_at_checked(step) else {
                break;
            };
            let page = self
                .pages
                .entry(base)
                .or_insert_with(|| Box::new([0_u8; PAGE_USIZE]));
            if let Some(dst) = page.get_mut(off..off.saturating_add(step)) {
                dst.copy_from_slice(chunk);
            }
            cur = GuestPAddr::new(cur.get().saturating_add(to_u64(step)));
            rest = tail;
        }
        Ok(())
    }

    /// Compares contiguous bytes across already-translated `(paddr, len)` backing segments against
    /// `expected` without allocating (missing physical pages compare as zero).
    pub(super) fn backing_segments_equal(
        &self,
        segments: &[(GuestPAddr, ByteLen)],
        expected: &[u8],
    ) -> Result<bool, E> {
        use E::ResourceError as Res;
        let mut exp_off = 0_usize;
        for &(paddr, slen) in segments {
            let seg_len = usize::try_from(slen.get()).map_err(|_| Res("seg size"))?;
            let Some(exp_end) = exp_off.checked_add(seg_len) else {
                return Ok(false);
            };
            let Some(mut exp_rem) = expected.get(exp_off..exp_end) else {
                return Ok(false);
            };
            let mut cur = paddr;
            while !exp_rem.is_empty() {
                let (base, off) = page_parts(cur);
                let step = PAGE_USIZE.saturating_sub(off).min(exp_rem.len());
                let Some((exp_chunk, tail)) = exp_rem.split_at_checked(step) else {
                    break;
                };
                let matches = match self
                    .pages
                    .get(&base)
                    .and_then(|p| p.get(off..off.saturating_add(step)))
                {
                    Some(src) => src == exp_chunk,
                    None => exp_chunk.iter().all(|&b| b == 0),
                };
                if !matches {
                    return Ok(false);
                }
                cur = GuestPAddr::new(cur.get().saturating_add(to_u64(step)));
                exp_rem = tail;
            }
            exp_off = exp_end;
        }
        Ok(exp_off == expected.len())
    }

    /// Reads contiguous bytes from already-translated `(paddr, len)` backing segments (missing
    /// physical pages read as zero).
    pub(super) fn read_backing_segments(
        &self,
        segments: &[(GuestPAddr, ByteLen)],
        total_len: ByteLen,
    ) -> Result<Vec<u8>, E> {
        use E::ResourceError as Res;
        let total = usize::try_from(total_len.get()).map_err(|_| Res("span size"))?;
        let (mut out, mut dst_off) = (vec![0_u8; total], 0_usize);
        for &(paddr, slen) in segments {
            let seg_len = usize::try_from(slen.get()).map_err(|_| Res("seg size"))?;
            let dst_end = dst_off.saturating_add(seg_len);
            let mut dst_rem = out.get_mut(dst_off..dst_end).ok_or(Res("span bounds"))?;
            let mut cur = paddr;
            while !dst_rem.is_empty() {
                let (base, off) = page_parts(cur);
                let step = PAGE_USIZE.saturating_sub(off).min(dst_rem.len());
                let Some((dst, tail)) = dst_rem.split_at_mut_checked(step) else {
                    break;
                };
                if let Some(src) = self
                    .pages
                    .get(&base)
                    .and_then(|p| p.get(off..off.saturating_add(step)))
                {
                    dst.copy_from_slice(src);
                }
                cur = GuestPAddr::new(cur.get().saturating_add(to_u64(step)));
                dst_rem = tail;
            }
            dst_off = dst_end;
        }
        Ok(out)
    }

    /// Reads contiguous bytes across `AddressSpace::translate_span` segments (missing physical
    /// pages read as zero; any `Unmapped` segment fails closed with [`E::UnmappedSpan`]).
    #[cfg(test)]
    pub(super) fn read_span(
        &self,
        space: &GmmuAddressSpace,
        ctx: &'static str,
        va: GpuVAddr,
        len: ByteLen,
    ) -> Result<Vec<u8>, E> {
        let segments = resolve_mapped_backing(space, ctx, va, len)?;
        self.read_backing_segments(&segments, len)
    }

    /// Exports all allocated 4 KiB pages into a fresh `.vrtrace` snapshot, charging each
    /// deduplicated blob and range-ref record against `budget` before allocating in `writer`.
    pub(super) fn export_to_writer(
        &self,
        writer: &mut VrTraceWriter,
        budget: &mut MaterializationBudget,
        frame_ordinal: u64,
    ) -> Result<(), E> {
        let rec_bytes = to_u64(size_of::<VrTraceRecord>());
        let mut seen_blobs = BTreeSet::new();
        for (&page_base, page) in &self.pages {
            if !page.iter().all(|&b| b == 0) {
                let hash = Xxh3Hash128::of(page.as_slice());
                let blob_charge = if seen_blobs.insert(hash) {
                    rec_bytes.checked_add(to_u64(PAGE_USIZE))
                } else {
                    Some(0)
                };
                let add = blob_charge
                    .and_then(|b| b.checked_add(rec_bytes))
                    .unwrap_or(u64::MAX);
                budget.charge_bytes(add, frame_ordinal)?;
            }
            writer.push_snapshot_memory(GuestPAddr::new(page_base), page.as_slice())?;
        }
        Ok(())
    }
}

fn push_coalesced(out: &mut Vec<(GuestPAddr, ByteLen)>, paddr: GuestPAddr, len: ByteLen) {
    if let Some((prev_pa, prev_len)) = out.last_mut()
        && prev_pa.get().checked_add(prev_len.get()) == Some(paddr.get())
    {
        *prev_len = ByteLen::new(prev_len.get().saturating_add(len.get()));
        return;
    }
    out.push((paddr, len));
}

/// Resolves `[va, va + len)` into coalesced physically contiguous `(paddr, len)` segments,
/// failing closed with [`E::UnmappedSpan`] if any byte is unmapped or out of range.
pub(super) fn resolve_mapped_backing(
    space: &GmmuAddressSpace,
    ctx: &'static str,
    va: GpuVAddr,
    len: ByteLen,
) -> Result<Vec<(GuestPAddr, ByteLen)>, E> {
    let iter = space
        .translate_span(va, len)
        .map_err(|_| E::UnmappedSpan(ctx, va, len))?;
    let mut out = Vec::new();
    for seg in iter {
        let SpanSegment::Mapped {
            paddr, len: slen, ..
        } = seg
        else {
            return Err(E::UnmappedSpan(ctx, va, len));
        };
        push_coalesced(&mut out, paddr, slen);
    }
    Ok(out)
}

/// Returns `true` iff any physical segment `[paddr, paddr + len)` in `a` overlaps any segment in
/// `b` (touching boundaries `a_end == b_start` and empty segments do not overlap), counting each
/// non-empty pair compared into `compared`.
pub(super) fn backings_overlap_counted(
    a: &[(GuestPAddr, ByteLen)],
    b: &[(GuestPAddr, ByteLen)],
    compared: &mut u64,
) -> bool {
    for &(a_pa, a_len) in a {
        let a0 = a_pa.get();
        let a1 = a0.saturating_add(a_len.get());
        if a0 >= a1 {
            continue;
        }
        for &(b_pa, b_len) in b {
            *compared = compared.saturating_add(1);
            let b0 = b_pa.get();
            let b1 = b0.saturating_add(b_len.get());
            if b0 < b1 && a0 < b1 && b0 < a1 {
                return true;
            }
        }
    }
    false
}

/// Returns `true` iff any physical segment `[paddr, paddr + len)` in `a` overlaps any segment in
/// `b` (touching boundaries `a_end == b_start` and empty segments do not overlap).
pub(super) fn backings_overlap(a: &[(GuestPAddr, ByteLen)], b: &[(GuestPAddr, ByteLen)]) -> bool {
    let mut compared = 0_u64;
    backings_overlap_counted(a, b, &mut compared)
}

/// Returns `true` iff any two non-empty physical segments within `segments` intersect.
///
/// Sorts a local copy of `(start, end)` intervals so the caller's virtual segment order is never
/// mutated; touching boundaries (`prev_end == cur_start`) and empty segments do not overlap.
pub(super) fn backing_has_internal_overlap(segments: &[(GuestPAddr, ByteLen)]) -> bool {
    match segments {
        [] => false,
        &[(pa, len)] => pa.get().checked_add(len.get()).is_none(),
        many => {
            let mut intervals: Vec<(u64, u64)> = Vec::with_capacity(many.len());
            for &(pa, len) in many {
                let start = pa.get();
                let Some(end) = start.checked_add(len.get()) else {
                    return true;
                };
                if start < end {
                    intervals.push((start, end));
                }
            }
            intervals.sort_unstable();
            intervals.windows(2).any(
                |pair| matches!(pair, [(_, prev_end), (cur_start, _)] if *prev_end > *cur_start),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_memory_model::{DEFAULT_MAX_MAPPINGS, GmmuAddressSpace, MappingEpochClock};
    use viberden_types::{AddressSpaceHandle, ByteLen, GUEST_PAGE_SIZE, GpuVAddr, GuestPAddr};

    use super::{
        GuestSparseRam, LAST_GUEST_PAGE, ReplayLimits, backing_has_internal_overlap,
        backings_overlap, push_coalesced, resolve_mapped_backing,
    };
    use crate::pipeline::PipelineError;

    #[test]
    fn replay_limits_validate_rejects_every_zero_field() {
        let def = ReplayLimits::default();
        assert_eq!(def.validate(), Ok(()));

        let cases = [
            (
                ReplayLimits {
                    max_guest_ram_bytes: 0,
                    ..def
                },
                "max_guest_ram_bytes is zero",
            ),
            (
                ReplayLimits {
                    max_address_spaces: 0,
                    ..def
                },
                "max_address_spaces is zero",
            ),
            (
                ReplayLimits {
                    max_channels: 0,
                    ..def
                },
                "max_channels is zero",
            ),
            (
                ReplayLimits {
                    max_buffers: 0,
                    ..def
                },
                "max_buffers is zero",
            ),
            (
                ReplayLimits {
                    max_images: 0,
                    ..def
                },
                "max_images is zero",
            ),
            (
                ReplayLimits {
                    max_pipelines: 0,
                    ..def
                },
                "max_pipelines is zero",
            ),
            (
                ReplayLimits {
                    max_packets_per_frame: 0,
                    ..def
                },
                "max_packets_per_frame is zero",
            ),
            (
                ReplayLimits {
                    max_total_packets: 0,
                    ..def
                },
                "max_total_packets is zero",
            ),
            (
                ReplayLimits {
                    max_total_materialized_bytes: 0,
                    ..def
                },
                "max_total_materialized_bytes is zero",
            ),
        ];
        for (limits, msg) in cases {
            assert_eq!(limits.validate(), Err(PipelineError::ResourceError(msg)));
        }
    }

    #[test]
    fn materialization_budget_enforces_exact_caps_overflow_and_atomicity() {
        use super::MaterializationBudget;
        use crate::pipeline::RenderPacket;

        let pkt_sz = u64::try_from(size_of::<RenderPacket>()).unwrap();
        let mut b = MaterializationBudget::new(2, usize::try_from(pkt_sz * 2 + 16).unwrap());
        assert_eq!((b.total_packets(), b.total_bytes()), (0, 0));

        assert_eq!(b.charge_packet(16, 1), Ok(()));
        assert_eq!((b.total_packets(), b.total_bytes()), (1, pkt_sz + 16));

        // Exceeding byte cap during charge_packet leaves packet and byte counts untouched.
        assert_eq!(
            b.charge_packet(1, 2),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: pkt_sz * 2 + 17,
                limit: pkt_sz * 2 + 16,
                frame_ordinal: 2,
            })
        );
        assert_eq!((b.total_packets(), b.total_bytes()), (1, pkt_sz + 16));

        // Exact byte and packet fit succeeds.
        assert_eq!(b.charge_packet(0, 2), Ok(()));
        assert_eq!((b.total_packets(), b.total_bytes()), (2, pkt_sz * 2 + 16));

        // Exceeding packet cap reports max_total_packets with frame ordinal and keeps state intact.
        assert_eq!(
            b.charge_packet(0, 3),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_packets",
                requested: 3,
                limit: 2,
                frame_ordinal: 3,
            })
        );
        assert_eq!((b.total_packets(), b.total_bytes()), (2, pkt_sz * 2 + 16));

        // Checked-add overflow fails closed on both bytes and payload+packet size.
        let mut big = MaterializationBudget::new(4, usize::MAX);
        assert_eq!(big.charge_bytes(10, 1), Ok(()));
        assert_eq!(
            big.charge_bytes(u64::MAX, 4),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: u64::MAX,
                limit: u64::try_from(usize::MAX).unwrap(),
                frame_ordinal: 4,
            })
        );
        assert_eq!(
            big.charge_packet(u64::MAX, 5),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: u64::MAX,
                limit: u64::try_from(usize::MAX).unwrap(),
                frame_ordinal: 5,
            })
        );
        assert_eq!((big.total_packets(), big.total_bytes()), (0, 10));
    }

    #[test]
    fn sparse_ram_export_to_writer_budgets_nonzero_dedup_and_skips_zero_pages() {
        use super::{MaterializationBudget, PAGE_USIZE, to_u64};
        use crate::vrtrace::{VrTraceLimits, VrTraceMetadata, VrTraceRecord, VrTraceWriter};
        use viberden_types::{Platform, TitleId};

        let meta = || VrTraceMetadata {
            platform: Platform::Switch1,
            title_id: TitleId::new(1),
            trace_revision: 1,
            producer_build: String::from("test"),
            memory_layout: String::from("4gb"),
            effective_policies: String::new(),
            surface_width: 8,
            surface_height: 8,
        };
        let rec_sz = to_u64(size_of::<VrTraceRecord>());
        let page_sz = to_u64(PAGE_USIZE);

        // 1. All-zero page emits no blob/ref and charges 0 bytes.
        let mut zero_ram = GuestSparseRam::new(16 * PAGE_USIZE);
        zero_ram
            .write(GuestPAddr::new(0x1000), &[0_u8; PAGE_USIZE])
            .unwrap();
        let mut w0 = VrTraceWriter::new(meta(), VrTraceLimits::default()).unwrap();
        let mut b0 = MaterializationBudget::new(16, 1024);
        zero_ram.export_to_writer(&mut w0, &mut b0, 1).unwrap();
        assert_eq!(b0.total_bytes(), 0);

        // 2. All-non-zero page + duplicate page + mixed page charge exact blob + ref bytes.
        let mut ram = GuestSparseRam::new(16 * PAGE_USIZE);
        ram.write(GuestPAddr::new(0x1000), &[0_u8; PAGE_USIZE])
            .unwrap();
        ram.write(GuestPAddr::new(0x2000), &[0xAB_u8; PAGE_USIZE])
            .unwrap();
        ram.write(GuestPAddr::new(0x3000), &[0xAB_u8; PAGE_USIZE])
            .unwrap();
        ram.write(GuestPAddr::new(0x4000), &[1_u8]).unwrap();
        let expected = (rec_sz * 2 + page_sz) + rec_sz + (rec_sz * 2 + page_sz);
        let mut w1 = VrTraceWriter::new(meta(), VrTraceLimits::default()).unwrap();
        let mut b1 = MaterializationBudget::new(16, usize::try_from(expected).unwrap());
        ram.export_to_writer(&mut w1, &mut b1, 2).unwrap();
        assert_eq!(b1.total_bytes(), expected);

        let mut w2 = VrTraceWriter::new(meta(), VrTraceLimits::default()).unwrap();
        let mut b2 = MaterializationBudget::new(16, usize::try_from(expected - 1).unwrap());
        assert_eq!(
            ram.export_to_writer(&mut w2, &mut b2, 2),
            Err(PipelineError::MaterializationLimitExceeded {
                field: "max_total_materialized_bytes",
                requested: expected,
                limit: expected - 1,
                frame_ordinal: 2,
            })
        );
    }

    #[test]
    fn sparse_ram_enforces_last_page_boundary_and_atomic_cap() {
        let mut ram = GuestSparseRam::new(4096);
        assert_eq!(ram.write(GuestPAddr::new(0x1000), &[]), Ok(()));
        assert_eq!(ram.pages.len(), 0);

        assert_eq!(
            ram.write(GuestPAddr::new(LAST_GUEST_PAGE), &[1]),
            Err(PipelineError::ResourceError(
                "guest write reaches last 64-bit page"
            ))
        );
        assert_eq!(
            ram.write(GuestPAddr::new(LAST_GUEST_PAGE - 1), &[1, 2]),
            Err(PipelineError::ResourceError(
                "guest write reaches last 64-bit page"
            ))
        );
        assert_eq!(
            ram.write(GuestPAddr::new(LAST_GUEST_PAGE - 4096), &[0xAB; 4096]),
            Ok(())
        );
        assert_eq!(ram.pages.len(), 1);

        assert_eq!(
            ram.write(GuestPAddr::new(0x1FF0), &[0xCC; 32]),
            Err(PipelineError::ReplayLimitExceeded(
                "max_guest_ram_bytes",
                12_288,
                4096
            ))
        );
        assert_eq!(ram.pages.len(), 1);

        let mut empty_ram = GuestSparseRam::new(4096);
        assert_eq!(
            empty_ram.write(GuestPAddr::new(0x1FF0), &[0xAA; 32]),
            Err(PipelineError::ReplayLimitExceeded(
                "max_guest_ram_bytes",
                8192,
                4096
            ))
        );
        assert_eq!(empty_ram.pages.len(), 0);
        assert_eq!(
            empty_ram.write(GuestPAddr::new(0x1000), &[0x11; 16]),
            Ok(())
        );
        assert_eq!(
            empty_ram.write(GuestPAddr::new(0x1010), &[0x22; 16]),
            Ok(())
        );
        assert_eq!(empty_ram.pages.len(), 1);
    }

    #[test]
    fn sparse_ram_reads_discontinuous_segments_zero_pages_and_rejects_unmapped() {
        let mut ram = GuestSparseRam::new(16 * 4096);
        ram.write(
            GuestPAddr::new(0x8FF0),
            &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        )
        .unwrap();
        ram.write(GuestPAddr::new(0x2000), &[21, 22, 23, 24])
            .unwrap();

        let h = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let mut space =
            GmmuAddressSpace::with_config(h, MappingEpochClock::new(), 40, DEFAULT_MAX_MAPPINGS)
                .unwrap();
        for (va, pa) in [
            (0x10_0000_u64, 0x8000_u64),
            (0x10_1000, 0x2000),
            (0x10_2000, 0x9000),
        ] {
            space
                .map(
                    GpuVAddr::new(va),
                    GuestPAddr::new(pa),
                    ByteLen::new(GUEST_PAGE_SIZE),
                )
                .unwrap();
        }

        let span = ram
            .read_span(
                &space,
                "test_vb",
                GpuVAddr::new(0x10_0FF0),
                ByteLen::new(20),
            )
            .unwrap();
        assert_eq!(
            span,
            vec![
                1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 21, 22, 23, 24
            ]
        );
        let zeros = ram
            .read_span(&space, "zero_pg", GpuVAddr::new(0x10_2000), ByteLen::new(8))
            .unwrap();
        assert_eq!(zeros, vec![0_u8; 8]);
        assert_eq!(
            resolve_mapped_backing(&space, "ok", GpuVAddr::new(0x10_0FF0), ByteLen::new(20)),
            Ok(vec![
                (GuestPAddr::new(0x8FF0), ByteLen::new(16)),
                (GuestPAddr::new(0x2000), ByteLen::new(4)),
            ])
        );
        assert_eq!(
            resolve_mapped_backing(&space, "gap", GpuVAddr::new(0x10_2FF0), ByteLen::new(32)),
            Err(PipelineError::UnmappedSpan(
                "gap",
                GpuVAddr::new(0x10_2FF0),
                ByteLen::new(32)
            ))
        );
        assert_eq!(
            ram.read_span(&space, "gap", GpuVAddr::new(0x10_2FF0), ByteLen::new(32)),
            Err(PipelineError::UnmappedSpan(
                "gap",
                GpuVAddr::new(0x10_2FF0),
                ByteLen::new(32)
            ))
        );
        // Huge unmapped span fails closed BEFORE allocating `vec![0_u8; 16 GiB]`.
        let huge = ByteLen::new(16 * 1024 * 1024 * 1024);
        assert_eq!(
            ram.read_span(&space, "huge_unmapped", GpuVAddr::new(0x40_0000), huge),
            Err(PipelineError::UnmappedSpan(
                "huge_unmapped",
                GpuVAddr::new(0x40_0000),
                huge
            ))
        );
    }

    #[test]
    fn resolve_mapped_backing_coalesces_contiguous_segments_and_matches_single_map() {
        let mut coalesced = Vec::new();
        push_coalesced(
            &mut coalesced,
            GuestPAddr::new(0x4000),
            ByteLen::new(0x1000),
        );
        push_coalesced(
            &mut coalesced,
            GuestPAddr::new(0x5000),
            ByteLen::new(0x1000),
        );
        push_coalesced(
            &mut coalesced,
            GuestPAddr::new(0x9000),
            ByteLen::new(0x1000),
        );
        assert_eq!(
            coalesced,
            vec![
                (GuestPAddr::new(0x4000), ByteLen::new(0x2000)),
                (GuestPAddr::new(0x9000), ByteLen::new(0x1000)),
            ]
        );

        let mut wrap_guard = Vec::new();
        push_coalesced(
            &mut wrap_guard,
            GuestPAddr::new(u64::MAX - 7),
            ByteLen::new(8),
        );
        push_coalesced(&mut wrap_guard, GuestPAddr::new(0), ByteLen::new(8));
        assert_eq!(wrap_guard.len(), 2);

        let h = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let mut space =
            GmmuAddressSpace::with_config(h, MappingEpochClock::new(), 40, DEFAULT_MAX_MAPPINGS)
                .unwrap();
        space
            .map(
                GpuVAddr::new(0x10_0000),
                GuestPAddr::new(0x4000),
                ByteLen::new(GUEST_PAGE_SIZE),
            )
            .unwrap();
        space
            .map(
                GpuVAddr::new(0x10_1000),
                GuestPAddr::new(0x5000),
                ByteLen::new(GUEST_PAGE_SIZE),
            )
            .unwrap();
        space
            .map(
                GpuVAddr::new(0x20_0000),
                GuestPAddr::new(0x4000),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)),
            )
            .unwrap();

        let split = resolve_mapped_backing(
            &space,
            "split",
            GpuVAddr::new(0x10_0000),
            ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)),
        )
        .unwrap();
        let single = resolve_mapped_backing(
            &space,
            "single",
            GpuVAddr::new(0x20_0000),
            ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2)),
        )
        .unwrap();
        assert_eq!(
            split,
            vec![(
                GuestPAddr::new(0x4000),
                ByteLen::new(GUEST_PAGE_SIZE.saturating_mul(2))
            )]
        );
        assert_eq!(split, single);

        let oob_va = GpuVAddr::new(1_u64 << 40);
        assert_eq!(
            resolve_mapped_backing(&space, "oob", oob_va, ByteLen::new(64)),
            Err(PipelineError::UnmappedSpan("oob", oob_va, ByteLen::new(64)))
        );
    }

    #[test]
    fn backings_overlap_handles_disjoint_adjacent_partial_contained_and_empty() {
        let seg = |pa: u64, len: u64| (GuestPAddr::new(pa), ByteLen::new(len));

        // Disjoint (both orders).
        assert!(!backings_overlap(
            &[seg(0x1000, 0x1000)],
            &[seg(0x5000, 0x1000)]
        ));
        assert!(!backings_overlap(
            &[seg(0x5000, 0x1000)],
            &[seg(0x1000, 0x1000)]
        ));

        // Adjacent touching at boundary end == start (both orders).
        assert!(!backings_overlap(
            &[seg(0x1000, 0x1000)],
            &[seg(0x2000, 0x1000)]
        ));
        assert!(!backings_overlap(
            &[seg(0x2000, 0x1000)],
            &[seg(0x1000, 0x1000)]
        ));

        // Partial overlap (both orders).
        assert!(backings_overlap(
            &[seg(0x1000, 0x1000)],
            &[seg(0x1800, 0x1000)]
        ));
        assert!(backings_overlap(
            &[seg(0x1800, 0x1000)],
            &[seg(0x1000, 0x1000)]
        ));

        // Contained and identical.
        assert!(backings_overlap(
            &[seg(0x1000, 0x4000)],
            &[seg(0x2000, 0x1000)]
        ));
        assert!(backings_overlap(
            &[seg(0x2000, 0x1000)],
            &[seg(0x1000, 0x4000)]
        ));
        assert!(backings_overlap(
            &[seg(0x1000, 0x1000)],
            &[seg(0x1000, 0x1000)]
        ));

        // Empty segments inside non-empty ranges never overlap.
        assert!(!backings_overlap(&[seg(0x1500, 0)], &[seg(0x1000, 0x1000)]));
        assert!(!backings_overlap(&[seg(0x1000, 0x1000)], &[seg(0x1500, 0)]));

        // Multi-segment overlap and disjointness.
        let multi_a = [seg(0x1000, 0x1000), seg(0x8000, 0x2000)];
        let multi_b = [seg(0x3000, 0x1000), seg(0x9000, 0x1000)];
        let multi_c = [seg(0x3000, 0x1000), seg(0xA000, 0x1000)];
        assert!(backings_overlap(&multi_a, &multi_b));
        assert!(!backings_overlap(&multi_a, &multi_c));

        // Near u64::MAX without overflow.
        assert!(backings_overlap(
            &[seg(u64::MAX - 16, 16)],
            &[seg(u64::MAX - 8, 8)]
        ));
        assert!(!backings_overlap(
            &[seg(u64::MAX - 16, 8)],
            &[seg(u64::MAX - 8, 8)]
        ));
    }

    #[test]
    fn backing_has_internal_overlap_detects_repeats_partials_overflow_and_preserves_order() {
        let seg = |pa: u64, len: u64| (GuestPAddr::new(pa), ByteLen::new(len));

        // Empty and single segment never self-overlap.
        assert!(!backing_has_internal_overlap(&[]));
        assert!(!backing_has_internal_overlap(&[seg(0x10000, 0x1000)]));

        // Adjacent touching and disjoint segments in ascending AND descending virtual order.
        let desc_disjoint = [seg(0x12000, 0x1000), seg(0x10000, 0x1000)];
        assert!(!backing_has_internal_overlap(&desc_disjoint));
        // Input slice order is unchanged.
        assert_eq!(desc_disjoint[0].0, GuestPAddr::new(0x12000));
        assert!(!backing_has_internal_overlap(&[
            seg(0x10000, 0x1000),
            seg(0x11000, 0x1000),
        ]));
        assert!(!backing_has_internal_overlap(&[
            seg(0x11000, 0x1000),
            seg(0x10000, 0x1000),
        ]));

        // Empty segment embedded inside a non-empty range does not count as overlap.
        assert!(!backing_has_internal_overlap(&[
            seg(0x10000, 0x2000),
            seg(0x10800, 0),
        ]));

        // Exact repeated page (B4 audit repro: two 4 KiB pages pointing to 0x10000).
        assert!(backing_has_internal_overlap(&[
            seg(0x10000, 0x1000),
            seg(0x10000, 0x1000),
        ]));

        // Partial and non-adjacent unsorted overlap.
        assert!(backing_has_internal_overlap(&[
            seg(0x30000, 0x1000),
            seg(0x10000, 0x1000),
            seg(0x30800, 0x1000),
        ]));

        // Arithmetic overflow in start + len fails closed as overlap (single and multi-segment).
        assert!(backing_has_internal_overlap(&[seg(u64::MAX, 1)]));
        assert!(backing_has_internal_overlap(&[
            seg(0x1000, 0x100),
            seg(u64::MAX, 1),
        ]));
    }

    #[test]
    fn backing_segments_equal_compares_mapped_and_unmapped_zero_pages_without_allocation() {
        let mut ram = GuestSparseRam::new(16 * 4096);
        ram.write(GuestPAddr::new(0x1000 + 4094), &[0xAA, 0xBB, 0xCC, 0xDD])
            .unwrap();
        let segs = [
            (GuestPAddr::new(0x1000 + 4094), ByteLen::new(4)),
            // Unmapped physical page reads/compares as zeros.
            (GuestPAddr::new(0x9000), ByteLen::new(3)),
        ];
        assert!(
            ram.backing_segments_equal(&segs, &[0xAA, 0xBB, 0xCC, 0xDD, 0, 0, 0])
                .unwrap()
        );
        // Mismatch in mapped bytes.
        assert!(
            !ram.backing_segments_equal(&segs, &[0xAA, 0xBB, 0xCC, 0xEE, 0, 0, 0])
                .unwrap()
        );
        // Mismatch in unmapped (zero) bytes.
        assert!(
            !ram.backing_segments_equal(&segs, &[0xAA, 0xBB, 0xCC, 0xDD, 0, 1, 0])
                .unwrap()
        );
        // Expected slice shorter or longer than segment total fails cleanly as false.
        assert!(
            !ram.backing_segments_equal(&segs, &[0xAA, 0xBB, 0xCC, 0xDD, 0, 0])
                .unwrap()
        );
        assert!(
            !ram.backing_segments_equal(&segs, &[0xAA, 0xBB, 0xCC, 0xDD, 0, 0, 0, 0])
                .unwrap()
        );
        // Overflowing accumulated segment length fails cleanly as false.
        assert!(
            !ram.backing_segments_equal(
                &[
                    (GuestPAddr::new(0x1000), ByteLen::new(u64::MAX)),
                    (GuestPAddr::new(0x2000), ByteLen::new(1)),
                ],
                &[0]
            )
            .unwrap()
        );
    }
}
