//! `.vrtrace` v1 domain model, validator, writer, and snapshot materialization.

mod json;
mod records;
mod types;
mod validator;
mod wire;

use std::collections::{BTreeMap, BTreeSet};

use viberden_types::{ByteLen, GUEST_PAGE_SIZE, GuestPAddr};

pub use types::{
    AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MAX_SUBCHANNEL, MAX_TRACE_ADDRESS_BITS,
    MIN_TRACE_ADDRESS_BITS, MacroPosition, PixelFormat, PresentLayer, PresentTransform, RegWrite,
    SurfaceBacking, SurfaceMemoryLayout, SurfaceRect, SyncpointState, VRTRACE_FORMAT_VERSION,
    VRTRACE_MAGIC, VrTraceCodec, VrTraceError, VrTraceLimits, VrTraceMetadata, VrTraceRecord,
    Xxh3Hash128,
};

pub use wire::{decode_trace, encode_trace};

use VrTraceError as E;
use VrTraceRecord as R;
use validator::VrTraceValidator;

/// Validated `.vrtrace` v1 document (born only from [`VrTraceWriter::finish`] or wire decoding).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VrTraceDocument {
    metadata: VrTraceMetadata,
    records: Vec<R>,
    snapshot_len: usize,
}

impl VrTraceDocument {
    pub(crate) const fn from_validated(
        metadata: VrTraceMetadata,
        records: Vec<R>,
        snapshot_len: usize,
    ) -> Self {
        Self {
            metadata,
            records,
            snapshot_len,
        }
    }

    /// Returns the validated header metadata.
    #[must_use]
    pub const fn metadata(&self) -> &VrTraceMetadata {
        &self.metadata
    }

    /// Returns all trace records in emission order.
    #[must_use]
    pub fn records(&self) -> &[R] {
        &self.records
    }

    /// Returns snapshot-phase records up to and including [`VrTraceRecord::SnapshotEnd`].
    #[must_use]
    pub fn snapshot_records(&self) -> &[R] {
        self.records.get(..self.snapshot_len).unwrap_or(&[])
    }

    /// Returns stream-phase records after [`VrTraceRecord::SnapshotEnd`] through [`VrTraceRecord::End`].
    #[must_use]
    pub fn stream_records(&self) -> &[R] {
        self.records.get(self.snapshot_len..).unwrap_or(&[])
    }

    /// Materializes `[base_paddr, base_paddr + len)` from snapshot memory blobs/refs into a zero-filled buffer.
    pub fn materialize_snapshot_memory(
        &self,
        base_paddr: GuestPAddr,
        len: ByteLen,
        max_bytes: usize,
    ) -> Result<Vec<u8>, E> {
        let win_start = base_paddr.get();
        let oob = E::AddressOutOfRange("materialize_snapshot_memory");
        let win_end = win_start.checked_add(len.get()).ok_or(oob)?;
        let max_u64 = u64::try_from(max_bytes).unwrap_or(u64::MAX);
        if len.get() > max_u64 {
            return Err(E::LimitExceeded {
                field: "max_materialize_bytes",
                actual: len.get(),
                limit: max_u64,
            });
        }
        let mut out = vec![0_u8; usize::try_from(len.get()).unwrap_or(0)];
        let mut blobs: BTreeMap<Xxh3Hash128, &[u8]> = BTreeMap::new();
        for rec in self.snapshot_records() {
            match rec {
                R::MemoryBlob { hash, data } => {
                    blobs.insert(*hash, data.as_slice());
                }
                R::MemoryRangeRef {
                    paddr,
                    len: rlen,
                    blob_hash,
                    blob_offset,
                } => {
                    let ref_start = paddr.get();
                    let ov_start = win_start.max(ref_start);
                    let ov_end = win_end.min(ref_start.saturating_add(rlen.get()));
                    if let Some(n_u64) = ov_end.checked_sub(ov_start) {
                        let n = usize::try_from(n_u64).unwrap_or(0);
                        let dst_off =
                            usize::try_from(ov_start.saturating_sub(win_start)).unwrap_or(0);
                        let delta = ov_start.saturating_sub(ref_start);
                        let src_off =
                            usize::try_from(u64::from(*blob_offset).saturating_add(delta))
                                .unwrap_or(0);
                        let dst = out.get_mut(dst_off..dst_off.saturating_add(n));
                        let src = blobs
                            .get(blob_hash)
                            .and_then(|b| b.get(src_off..src_off.saturating_add(n)));
                        if let (Some(d), Some(s)) = (dst, src) {
                            d.copy_from_slice(s);
                        }
                    }
                }
                _ => {}
            }
        }
        Ok(out)
    }
}

/// Fail-closed builder enforcing `.vrtrace` v1 invariants on every appended record.
#[derive(Debug, Clone)]
pub struct VrTraceWriter {
    metadata: VrTraceMetadata,
    validator: VrTraceValidator,
    records: Vec<R>,
    snapshot_len: usize,
}

impl VrTraceWriter {
    /// Creates a new writer after validating `limits` and `metadata`.
    pub fn new(metadata: VrTraceMetadata, limits: VrTraceLimits) -> Result<Self, E> {
        limits.validate()?;
        metadata.validate()?;
        Ok(Self {
            metadata,
            validator: VrTraceValidator::new(limits),
            records: Vec::new(),
            snapshot_len: 0,
        })
    }

    /// Validates and appends one [`VrTraceRecord`] without mutating state on error.
    pub fn push_record(&mut self, record: R) -> Result<(), E> {
        self.validator.validate_record(&record)?;
        let is_snap_end = matches!(record, R::SnapshotEnd);
        self.records.push(record);
        if is_snap_end {
            self.snapshot_len = self.records.len();
        }
        Ok(())
    }

    /// Appends snapshot physical memory split on 4 KiB boundaries, omitting zero blocks,
    /// deduplicating non-zero blocks by `XXH3-128`, and rejecting any overlap with prior ranges.
    pub fn push_snapshot_memory(&mut self, base_paddr: GuestPAddr, bytes: &[u8]) -> Result<(), E> {
        if bytes.is_empty() {
            return Err(E::EmptyRange("push_snapshot_memory"));
        }
        let total = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        self.validator
            .check_snapshot_memory_range(base_paddr, total)?;
        let max_blob = u64::from(self.validator.max_blob_bytes());
        let (mut chunks, mut new_blobs, mut extra_recs) = (Vec::new(), BTreeSet::new(), 0_usize);
        let (mut cur, mut rest) = (base_paddr.get(), bytes);
        while !rest.is_empty() {
            let page_off = u64::from(GuestPAddr::new(cur).page_offset());
            let to_page = GUEST_PAGE_SIZE.saturating_sub(page_off);
            let step_u64 = to_page.min(u64::try_from(rest.len()).unwrap_or(u64::MAX));
            let step = usize::try_from(step_u64).unwrap_or(rest.len());
            let Some((chunk, tail)) = rest.split_at_checked(step) else {
                break;
            };
            let hash = if chunk.iter().all(|&b| b == 0) {
                None
            } else {
                if step_u64 > max_blob {
                    return Err(E::LimitExceeded {
                        field: "max_blob_bytes",
                        actual: step_u64,
                        limit: max_blob,
                    });
                }
                let h = Xxh3Hash128::of(chunk);
                if !self.validator.has_blob(h) && new_blobs.insert(h) {
                    extra_recs = extra_recs.saturating_add(1);
                }
                extra_recs = extra_recs.saturating_add(1);
                Some(h)
            };
            chunks.push((cur, chunk, hash));
            cur = cur.saturating_add(step_u64);
            rest = tail;
        }
        self.validator
            .check_snapshot_memory_caps(new_blobs.len(), extra_recs)?;
        for (paddr, chunk, hash) in chunks {
            let step_u64 = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
            if let Some(h) = hash {
                if !self.validator.has_blob(h) {
                    self.push_record(R::MemoryBlob {
                        hash: h,
                        data: chunk.to_vec(),
                    })?;
                }
                self.push_record(R::MemoryRangeRef {
                    paddr: GuestPAddr::new(paddr),
                    len: ByteLen::new(step_u64),
                    blob_hash: h,
                    blob_offset: 0,
                })?;
            } else {
                self.validator
                    .reserve_zero_snapshot_range(paddr, paddr.saturating_add(step_u64));
            }
        }
        Ok(())
    }

    /// Convenience helper equivalent to `push_record(VrTraceRecord::SnapshotEnd)`.
    pub fn end_snapshot(&mut self) -> Result<(), E> {
        self.push_record(R::SnapshotEnd)
    }

    /// Finalizes into a [`VrTraceDocument`]; fails if [`VrTraceRecord::End`] has not been appended.
    pub fn finish(self) -> Result<VrTraceDocument, E> {
        self.validator.finish()?;
        Ok(VrTraceDocument::from_validated(
            self.metadata,
            self.records,
            self.snapshot_len,
        ))
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::{ByteLen, GUEST_PAGE_SIZE, GuestPAddr, Platform, TitleId};

    use super::{
        VrTraceDocument, VrTraceError, VrTraceLimits, VrTraceMetadata, VrTraceRecord,
        VrTraceWriter, Xxh3Hash128,
    };

    fn sample_meta() -> VrTraceMetadata {
        VrTraceMetadata {
            platform: Platform::Switch2,
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            trace_revision: 1,
            producer_build: String::from("0.1.0+15adf19"),
            memory_layout: String::from("12gb"),
            effective_policies: String::from("memory_layout=12gb,read_trap=exact"),
            surface_width: 1280,
            surface_height: 720,
        }
    }

    fn finish_with_end(mut writer: VrTraceWriter) -> VrTraceDocument {
        writer.end_snapshot().unwrap();
        writer.push_record(VrTraceRecord::End).unwrap();
        writer.finish().unwrap()
    }

    #[test]
    fn push_snapshot_memory_chunks_4k_omits_zeros_and_deduplicates_blobs() {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();

        // Build unaligned input starting at 0x1800:
        // - [0x1800, 0x2000): 2048 B pattern A
        // - [0x2000, 0x3000): 4096 B all zeros (omitted, still tracked!)
        // - [0x3000, 0x4000): 4096 B pattern B
        // - [0x4000, 0x5000): 4096 B pattern B (deduplicates with previous page!)
        // - [0x5000, 0x5200): 512 B pattern C
        let mut payload = Vec::new();
        payload.extend_from_slice(&[0xAA_u8; 2048]);
        payload.extend_from_slice(&[0x00_u8; 4096]);
        payload.extend_from_slice(&[0xBB_u8; 4096]);
        payload.extend_from_slice(&[0xBB_u8; 4096]);
        payload.extend_from_slice(&[0xCC_u8; 512]);
        w.push_snapshot_memory(GuestPAddr::new(0x1800), &payload)
            .unwrap();

        // Second call with another copy of pattern B deduplicates against the first call.
        w.push_snapshot_memory(GuestPAddr::new(0x6000), &[0xBB_u8; 4096])
            .unwrap();

        let doc = finish_with_end(w);
        let blob_count = doc
            .snapshot_records()
            .iter()
            .filter(|r| matches!(r, VrTraceRecord::MemoryBlob { .. }))
            .count();
        assert_eq!(blob_count, 3);

        let refs: Vec<(u64, u64, u32)> = doc
            .snapshot_records()
            .iter()
            .filter_map(|r| match *r {
                VrTraceRecord::MemoryRangeRef {
                    paddr,
                    len,
                    blob_offset,
                    ..
                } => Some((paddr.get(), len.get(), blob_offset)),
                _ => None,
            })
            .collect();
        assert_eq!(
            refs,
            vec![
                (0x1800, 0x800, 0),
                (0x3000, GUEST_PAGE_SIZE, 0),
                (0x4000, GUEST_PAGE_SIZE, 0),
                (0x5000, 0x200, 0),
                (0x6000, GUEST_PAGE_SIZE, 0),
            ]
        );

        let roundtrip = doc
            .materialize_snapshot_memory(
                GuestPAddr::new(0x1800),
                ByteLen::new(u64::try_from(payload.len()).unwrap()),
                64 * 1024,
            )
            .unwrap();
        assert_eq!(roundtrip, payload);
    }

    #[test]
    fn unified_d1_range_table_blocks_overlaps_across_zero_and_manual_refs() {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();

        // 1. All-zero range [0x1000, 0x3000) via push_snapshot_memory emits 0 records but tracks range.
        w.push_snapshot_memory(GuestPAddr::new(0x1000), &[0_u8; 8192])
            .unwrap();
        // Overlapping push_snapshot_memory rejected.
        assert_eq!(
            w.push_snapshot_memory(GuestPAddr::new(0x2000), &[1_u8; 16]),
            Err(VrTraceError::OverlappingSnapshotRange(
                GuestPAddr::new(0x2000),
                ByteLen::new(16),
            ))
        );
        // Overlapping manual MemoryRangeRef rejected ([D1] unification!).
        let manual = vec![0x77_u8; 64];
        let manual_hash = Xxh3Hash128::of(&manual);
        w.push_record(VrTraceRecord::MemoryBlob {
            hash: manual_hash,
            data: manual,
        })
        .unwrap();
        assert_eq!(
            w.push_record(VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(0x1800),
                len: ByteLen::new(64),
                blob_hash: manual_hash,
                blob_offset: 0,
            }),
            Err(VrTraceError::OverlappingSnapshotRange(
                GuestPAddr::new(0x1800),
                ByteLen::new(64),
            ))
        );

        // 2. Place manual MemoryRangeRef at [0x3000, 0x3040) (adjacent to zero range -> OK!).
        w.push_record(VrTraceRecord::MemoryRangeRef {
            paddr: GuestPAddr::new(0x3000),
            len: ByteLen::new(64),
            blob_hash: manual_hash,
            blob_offset: 0,
        })
        .unwrap();
        // push_snapshot_memory overlapping manual MemoryRangeRef rejected.
        assert_eq!(
            w.push_snapshot_memory(GuestPAddr::new(0x3020), &[2_u8; 64]),
            Err(VrTraceError::OverlappingSnapshotRange(
                GuestPAddr::new(0x3020),
                ByteLen::new(64),
            ))
        );
        // push_snapshot_memory deduplicating against the manual MemoryBlob at [0x3040, 0x3080) succeeds!
        w.push_snapshot_memory(GuestPAddr::new(0x3040), &[0x77_u8; 64])
            .unwrap();
        let doc = finish_with_end(w);
        let blob_count = doc
            .snapshot_records()
            .iter()
            .filter(|r| matches!(r, VrTraceRecord::MemoryBlob { .. }))
            .count();
        assert_eq!(blob_count, 1);
    }

    #[test]
    fn push_snapshot_memory_enforces_phase_empty_overflow_and_atomic_caps() {
        // Empty, overflow, and Stream-phase rejection.
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        assert_eq!(
            w.push_snapshot_memory(GuestPAddr::new(0x1000), &[]),
            Err(VrTraceError::EmptyRange("push_snapshot_memory"))
        );
        assert_eq!(
            w.push_snapshot_memory(GuestPAddr::new(u64::MAX - 2), &[1, 2, 3]),
            Err(VrTraceError::AddressOutOfRange("push_snapshot_memory"))
        );
        // Exact u64::MAX end (u64::MAX - 2 + 2 == u64::MAX) succeeds.
        w.push_snapshot_memory(GuestPAddr::new(u64::MAX - 2), &[1, 2])
            .unwrap();
        w.end_snapshot().unwrap();
        assert_eq!(
            w.push_snapshot_memory(GuestPAddr::new(0x1000), &[1]),
            Err(VrTraceError::InvalidPhase(
                "push_snapshot_memory",
                "Snapshot"
            ))
        );

        // max_blob_bytes failure on 2nd chunk leaves 0 records/ranges committed.
        let mut w_blob = VrTraceWriter::new(
            sample_meta(),
            VrTraceLimits {
                max_blob_bytes: 512,
                ..VrTraceLimits::default()
            },
        )
        .unwrap();
        let mut unaligned = vec![0x11_u8; 256];
        unaligned.extend_from_slice(&[0x22_u8; 1024]);
        assert_eq!(
            w_blob.push_snapshot_memory(GuestPAddr::new(0xF00), &unaligned),
            Err(VrTraceError::LimitExceeded {
                field: "max_blob_bytes",
                actual: 1024,
                limit: 512,
            })
        );
        // Exact max_blob_bytes (512) succeeds after atomic rejection of 1024-byte 2nd chunk.
        w_blob
            .push_snapshot_memory(GuestPAddr::new(0xE00), &[0x11_u8; 512])
            .unwrap();

        // Intra-call dedup counts 1 new blob + 2 range refs = 3 records (fails at max_records=2, succeeds at 5).
        let two_identical_pages = vec![0x33_u8; 8192];
        let mut w_tight = VrTraceWriter::new(
            sample_meta(),
            VrTraceLimits {
                max_records: 2,
                max_memory_blobs: 1,
                ..VrTraceLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            w_tight.push_snapshot_memory(GuestPAddr::new(0x1000), &two_identical_pages),
            Err(VrTraceError::LimitExceeded {
                field: "max_records",
                actual: 3,
                limit: 2,
            })
        );
        // All-zero push emits 0 records, leaving room for SnapshotEnd + End under max_records=2.
        w_tight
            .push_snapshot_memory(GuestPAddr::new(0x1000), &[0_u8; 4096])
            .unwrap();
        let _ = finish_with_end(w_tight);

        let mut w_exact = VrTraceWriter::new(
            sample_meta(),
            VrTraceLimits {
                max_records: 5,
                max_memory_blobs: 1,
                ..VrTraceLimits::default()
            },
        )
        .unwrap();
        // Distinct 2 pages fail max_memory_blobs=1 atomically.
        let mut two_distinct = vec![0x44_u8; 4096];
        two_distinct.extend_from_slice(&[0x55_u8; 4096]);
        assert_eq!(
            w_exact.push_snapshot_memory(GuestPAddr::new(0x1000), &two_distinct),
            Err(VrTraceError::LimitExceeded {
                field: "max_memory_blobs",
                actual: 2,
                limit: 1,
            })
        );
        // 2 identical pages fit exact max_memory_blobs=1 and max_records=5 (1 blob + 2 refs + SnapshotEnd + End).
        w_exact
            .push_snapshot_memory(GuestPAddr::new(0x1000), &two_identical_pages)
            .unwrap();
        let doc = finish_with_end(w_exact);
        assert_eq!(doc.records().len(), 5);
    }

    #[test]
    fn materialize_snapshot_memory_handles_edges_caps_and_all_intersections() {
        let mut w = VrTraceWriter::new(sample_meta(), VrTraceLimits::default()).unwrap();
        // Blob with distinct bytes [10, 11, ..., 25].
        let blob: Vec<u8> = (10_u8..26).collect();
        let hash = Xxh3Hash128::of(&blob);
        w.push_record(VrTraceRecord::MemoryBlob { hash, data: blob })
            .unwrap();
        // Range A at [0x1000, 0x1004) -> [12, 13, 14, 15] (blob_offset = 2)
        w.push_record(VrTraceRecord::MemoryRangeRef {
            paddr: GuestPAddr::new(0x1000),
            len: ByteLen::new(4),
            blob_hash: hash,
            blob_offset: 2,
        })
        .unwrap();
        // Range B at [0x1006, 0x100C) -> [20, 21, 22, 23, 24, 25] (blob_offset = 10)
        w.push_record(VrTraceRecord::MemoryRangeRef {
            paddr: GuestPAddr::new(0x1006),
            len: ByteLen::new(6),
            blob_hash: hash,
            blob_offset: 10,
        })
        .unwrap();
        // Range C at [0x2000, 0x2002) -> [10, 11] (completely after tested windows)
        w.push_record(VrTraceRecord::MemoryRangeRef {
            paddr: GuestPAddr::new(0x2000),
            len: ByteLen::new(2),
            blob_hash: hash,
            blob_offset: 0,
        })
        .unwrap();
        let doc = finish_with_end(w);

        // Zero length returns empty Vec even with max_bytes=0 and base=u64::MAX.
        assert_eq!(
            doc.materialize_snapshot_memory(GuestPAddr::new(u64::MAX), ByteLen::ZERO, 0),
            Ok(Vec::new())
        );
        // Overflow rejected before allocation.
        assert_eq!(
            doc.materialize_snapshot_memory(GuestPAddr::new(u64::MAX - 2), ByteLen::new(4), 64),
            Err(VrTraceError::AddressOutOfRange(
                "materialize_snapshot_memory"
            ))
        );
        // Cap boundary: exact len == max_bytes succeeds, len == max_bytes + 1 fails.
        assert_eq!(
            doc.materialize_snapshot_memory(GuestPAddr::new(0x1000), ByteLen::new(5), 4),
            Err(VrTraceError::LimitExceeded {
                field: "max_materialize_bytes",
                actual: 5,
                limit: 4,
            })
        );

        // Window [0x1002, 0x100A) (8 bytes):
        // - overlaps suffix of Range A [0x1002, 0x1004) -> [14, 15]
        // - zero gap [0x1004, 0x1006) -> [0, 0]
        // - overlaps prefix of Range B [0x1006, 0x100A) -> [20, 21, 22, 23]
        // - completely excludes Range C
        let mixed = doc
            .materialize_snapshot_memory(GuestPAddr::new(0x1002), ByteLen::new(8), 8)
            .unwrap();
        assert_eq!(mixed, vec![14, 15, 0, 0, 20, 21, 22, 23]);

        // Window strictly inside Range B: [0x1008, 0x100A) -> [22, 23].
        let inner = doc
            .materialize_snapshot_memory(GuestPAddr::new(0x1008), ByteLen::new(2), 16)
            .unwrap();
        assert_eq!(inner, vec![22, 23]);

        // Window strictly between Range B and Range C: [0x100C, 0x1010) -> all zeros.
        let hole = doc
            .materialize_snapshot_memory(GuestPAddr::new(0x100C), ByteLen::new(4), 16)
            .unwrap();
        assert_eq!(hole, vec![0, 0, 0, 0]);
    }
}
