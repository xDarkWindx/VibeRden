//! Fail-closed `NSO0` parser (`0x100` header) and pure-Rust LZ4 block decompressor.
//!
//! Binary layout verified against `Vibeden/src/core/loader/nso.{h,cpp}`.

use crate::loader::{LoaderError, check_bounds, read_array, read_u32_le, slice_at};

/// Size of the `NSO0` binary header (`0x100` bytes).
pub const NSO_HEADER_SIZE: usize = 0x100;

const NSO0_MAGIC: [u8; 4] = *b"NSO0";
const FLAG_ZBIC_COMPRESSED: u32 = 1 << 7;

/// Segment selector inside an `NSO0` module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NsoSegmentKind {
    /// Executable `.text` segment (index 0).
    Text,
    /// Read-only `.rodata` segment (index 1).
    Ro,
    /// Initialized read-write `.data` segment (index 2).
    Data,
}

impl NsoSegmentKind {
    const fn index(self) -> usize {
        match self {
            Self::Text => 0,
            Self::Ro => 1,
            Self::Data => 2,
        }
    }

    const fn compressed_flag_mask(self) -> u32 {
        match self {
            Self::Text => 1,
            Self::Ro => 1 << 1,
            Self::Data => 1 << 2,
        }
    }

    const fn hash_flag_mask(self) -> u32 {
        match self {
            Self::Text => 1 << 3,
            Self::Ro => 1 << 4,
            Self::Data => 1 << 5,
        }
    }
}

/// Segment descriptor inside [`NsoHeader`] (`0x10` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NsoSegmentHeader {
    /// Byte offset in the NSO file.
    pub file_offset: u32,
    /// Virtual offset relative to the module load base.
    pub memory_offset: u32,
    /// Decompressed byte length of the segment.
    pub decompressed_size: u32,
    /// Alignment (`.text`/`.ro`) or `.bss` size in bytes (`.data`).
    pub align_or_bss: u32,
}

/// `.rodata`-relative `(offset, size)` extent inside [`NsoHeader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NsoExtent {
    /// Relative offset inside `.rodata`.
    pub offset: u32,
    /// Byte length.
    pub size: u32,
}

/// Parsed `NSO0` header (`0x100` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NsoHeader {
    /// Format version (`0x04`).
    pub version: u32,
    /// Compression and SHA-256 hash flags (`0x0C`).
    pub flags: u32,
    /// Executable `.text` segment header (`0x10..0x20`).
    pub text: NsoSegmentHeader,
    /// Read-only `.rodata` segment header (`0x20..0x30`).
    pub ro: NsoSegmentHeader,
    /// Initialized `.data` segment header (`0x30..0x40`, with `align_or_bss` = `bss_size`).
    pub data: NsoSegmentHeader,
    /// 32-byte module build ID (`0x40..0x60`).
    pub module_id: [u8; 32],
    /// Stored (compressed) byte sizes for `[.text, .ro, .data]` (`0x60..0x6C`).
    pub compressed_sizes: [u32; 3],
    /// Embedded API info extent (`0x88..0x90`).
    pub api_info: NsoExtent,
    /// `.dynstr` extent (`0x90..0x98`).
    pub dynstr: NsoExtent,
    /// `.dynsym` extent (`0x98..0xA0`).
    pub dynsym: NsoExtent,
    /// SHA-256 segment hashes for `[.text, .ro, .data]` (`0xA0..0x100`).
    pub segment_hashes: [[u8; 32]; 3],
}

impl NsoHeader {
    /// Returns `true` when `segment` is flagged as compressed in `self.flags`.
    #[must_use]
    pub const fn is_segment_compressed(&self, segment: NsoSegmentKind) -> bool {
        (self.flags & segment.compressed_flag_mask()) != 0
    }

    /// Returns `true` when `segment` has a SHA-256 hash check flag set in `self.flags`.
    #[must_use]
    pub const fn has_segment_hash(&self, segment: NsoSegmentKind) -> bool {
        (self.flags & segment.hash_flag_mask()) != 0
    }

    /// Returns `true` when the Switch 2 ZBIC compression flag (bit 7) is set.
    #[must_use]
    pub const fn is_zbic_compressed(&self) -> bool {
        (self.flags & FLAG_ZBIC_COMPRESSED) != 0
    }

    /// Returns the `.bss` byte size stored in the `.data` segment descriptor.
    #[must_use]
    pub const fn bss_size(&self) -> u32 {
        self.data.align_or_bss
    }

    /// Returns the [`NsoSegmentHeader`] for `segment`.
    #[must_use]
    pub const fn segment(&self, segment: NsoSegmentKind) -> NsoSegmentHeader {
        match segment {
            NsoSegmentKind::Text => self.text,
            NsoSegmentKind::Ro => self.ro,
            NsoSegmentKind::Data => self.data,
        }
    }

    /// Returns the stored file payload length for `segment` (compressed size if compressed,
    /// otherwise decompressed size).
    #[must_use]
    pub const fn stored_size(&self, segment: NsoSegmentKind) -> u32 {
        if self.is_segment_compressed(segment) {
            match segment {
                NsoSegmentKind::Text => self.compressed_sizes[0],
                NsoSegmentKind::Ro => self.compressed_sizes[1],
                NsoSegmentKind::Data => self.compressed_sizes[2],
            }
        } else {
            self.segment(segment).decompressed_size
        }
    }
}

/// Validated `NSO0` module descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NsoImage {
    /// Validated `NSO0` header.
    pub header: NsoHeader,
}

impl NsoImage {
    /// Parses and validates an `NSO0` binary header and segment bounds fail-closed.
    pub fn parse(data: &[u8]) -> Result<Self, LoaderError> {
        if data.len() < NSO_HEADER_SIZE {
            return Err(LoaderError::Truncated {
                needed: NSO_HEADER_SIZE,
                actual: data.len(),
            });
        }

        let magic = read_array::<4>(data, 0x00)?;
        if magic != NSO0_MAGIC {
            return Err(LoaderError::InvalidMagic {
                expected: NSO0_MAGIC,
                found: magic,
            });
        }

        let version = read_u32_le(data, 0x04)?;
        let flags = read_u32_le(data, 0x0C)?;
        let text = parse_segment_header(data, 0x10)?;
        let ro = parse_segment_header(data, 0x20)?;
        let data_seg = parse_segment_header(data, 0x30)?;
        let module_id = read_array::<32>(data, 0x40)?;
        let compressed_sizes = [
            read_u32_le(data, 0x60)?,
            read_u32_le(data, 0x64)?,
            read_u32_le(data, 0x68)?,
        ];
        let api_info = NsoExtent {
            offset: read_u32_le(data, 0x88)?,
            size: read_u32_le(data, 0x8C)?,
        };
        let dynstr = NsoExtent {
            offset: read_u32_le(data, 0x90)?,
            size: read_u32_le(data, 0x94)?,
        };
        let dynsym = NsoExtent {
            offset: read_u32_le(data, 0x98)?,
            size: read_u32_le(data, 0x9C)?,
        };
        let segment_hashes = [
            read_array::<32>(data, 0xA0)?,
            read_array::<32>(data, 0xC0)?,
            read_array::<32>(data, 0xE0)?,
        ];

        let header = NsoHeader {
            version,
            flags,
            text,
            ro,
            data: data_seg,
            module_id,
            compressed_sizes,
            api_info,
            dynstr,
            dynsym,
            segment_hashes,
        };

        let file_limit = u64::try_from(data.len()).map_err(|_| LoaderError::Overflow)?;
        let kinds = [
            NsoSegmentKind::Text,
            NsoSegmentKind::Ro,
            NsoSegmentKind::Data,
        ];
        let mut mem_ranges: [(u64, u64); 3] = [(0, 0); 3];

        for kind in kinds {
            let seg = header.segment(kind);
            let stored = header.stored_size(kind);
            if stored > 0 {
                let _ = check_bounds(u64::from(seg.file_offset), u64::from(stored), file_limit)?;
            }
            let mem_len = match kind {
                NsoSegmentKind::Data => u64::from(seg.decompressed_size)
                    .checked_add(u64::from(header.bss_size()))
                    .ok_or(LoaderError::Overflow)?,
                NsoSegmentKind::Text | NsoSegmentKind::Ro => u64::from(seg.decompressed_size),
            };
            let mem_start = u64::from(seg.memory_offset);
            let mem_end = mem_start
                .checked_add(mem_len)
                .ok_or(LoaderError::Overflow)?;
            if let Some(slot) = mem_ranges.get_mut(kind.index()) {
                *slot = (mem_start, mem_end);
            }
        }

        // Verify non-empty virtual memory segments do not overlap.
        for (i, &(a_start, a_end)) in mem_ranges.iter().enumerate() {
            if a_start == a_end {
                continue;
            }
            for &(b_start, b_end) in mem_ranges.get(i.saturating_add(1)..).unwrap_or(&[]) {
                if b_start == b_end {
                    continue;
                }
                if a_start < b_end && b_start < a_end {
                    return Err(LoaderError::OverlappingSegments);
                }
            }
        }

        Ok(Self { header })
    }

    /// Extracts (and LZ4-decompresses if flagged) the requested segment payload from `data`.
    pub fn decompress_segment(
        &self,
        data: &[u8],
        segment: NsoSegmentKind,
    ) -> Result<Vec<u8>, LoaderError> {
        let seg = self.header.segment(segment);
        let stored_len =
            usize::try_from(self.header.stored_size(segment)).map_err(|_| LoaderError::Overflow)?;
        let expected_len =
            usize::try_from(seg.decompressed_size).map_err(|_| LoaderError::Overflow)?;
        let file_off = usize::try_from(seg.file_offset).map_err(|_| LoaderError::Overflow)?;
        let raw = slice_at(data, file_off, stored_len)?;

        if self.header.is_segment_compressed(segment) {
            if self.header.is_zbic_compressed() {
                return decompress_zbic_segment(raw, expected_len);
            }
            decompress_lz4_block(raw, expected_len)
        } else {
            Ok(raw.to_vec())
        }
    }
}

/// Decompresses a ZBIC segment (Switch firmware 22.0.0+ zstd variant) that must produce exactly
/// `expected_len` bytes.
pub fn decompress_zbic_segment(src: &[u8], expected_len: usize) -> Result<Vec<u8>, LoaderError> {
    let mut out = vec![0_u8; expected_len];
    let mut decoder = ruzstd_zbic::decoding::FrameDecoder::new();
    let written = decoder
        .decode_all(src, &mut out)
        .map_err(|_| LoaderError::ZbicCorrupt)?;
    if written != expected_len {
        return Err(LoaderError::ZbicCorrupt);
    }
    Ok(out)
}

/// Pure-Rust LZ4 raw block decompressor with strict output bounds and overflow checks.
///
/// Rejects truncated streams, zero or out-of-range match offsets, output exceeding `expected_len`,
/// and decoded outputs whose final length does not match `expected_len`.
pub fn decompress_lz4_block(src: &[u8], expected_len: usize) -> Result<Vec<u8>, LoaderError> {
    if expected_len == 0 {
        return if src.is_empty() {
            Ok(Vec::new())
        } else {
            Err(LoaderError::Lz4Corrupt)
        };
    }

    // Grow incrementally with fallible reservations so an untrusted guest `expected_len`
    // (e.g. `u32::MAX` / `usize::MAX`) can never trigger panic/OOM upfront.
    let mut out = Vec::new();
    let mut pos: usize = 0;

    while pos < src.len() {
        let token = *src.get(pos).ok_or(LoaderError::Lz4Corrupt)?;
        pos = pos.checked_add(1).ok_or(LoaderError::Overflow)?;

        let mut literal_len = usize::from(token >> 4);
        if literal_len == 15 {
            loop {
                let extra = *src.get(pos).ok_or(LoaderError::Lz4Corrupt)?;
                pos = pos.checked_add(1).ok_or(LoaderError::Overflow)?;
                literal_len = literal_len
                    .checked_add(usize::from(extra))
                    .ok_or(LoaderError::Overflow)?;
                let projected = out
                    .len()
                    .checked_add(literal_len)
                    .ok_or(LoaderError::Overflow)?;
                if projected > expected_len {
                    return Err(LoaderError::Lz4Corrupt);
                }
                if extra != 255 {
                    break;
                }
            }
        }

        let lit_end = pos.checked_add(literal_len).ok_or(LoaderError::Overflow)?;
        let literals = src.get(pos..lit_end).ok_or(LoaderError::Lz4Corrupt)?;
        let after_lit = out
            .len()
            .checked_add(literal_len)
            .ok_or(LoaderError::Overflow)?;
        if after_lit > expected_len {
            return Err(LoaderError::Lz4Corrupt);
        }
        out.try_reserve(literal_len)
            .map_err(|_| LoaderError::AllocationFailed)?;
        out.extend_from_slice(literals);
        pos = lit_end;

        if pos == src.len() {
            break;
        }

        let lo = *src.get(pos).ok_or(LoaderError::Lz4Corrupt)?;
        let hi_idx = pos.checked_add(1).ok_or(LoaderError::Overflow)?;
        let hi = *src.get(hi_idx).ok_or(LoaderError::Lz4Corrupt)?;
        pos = pos.checked_add(2).ok_or(LoaderError::Overflow)?;

        // Match offset bounds (1..=out.len()) are enforced fail-closed by `checked_sub` + `get`
        // in the copy loop below (which always runs >= 4 iterations).
        let offset = usize::from(u16::from_le_bytes([lo, hi]));

        let mut match_len = usize::from(token & 0x0F)
            .checked_add(4)
            .ok_or(LoaderError::Overflow)?;
        if (token & 0x0F) == 15 {
            loop {
                let extra = *src.get(pos).ok_or(LoaderError::Lz4Corrupt)?;
                pos = pos.checked_add(1).ok_or(LoaderError::Overflow)?;
                match_len = match_len
                    .checked_add(usize::from(extra))
                    .ok_or(LoaderError::Overflow)?;
                let projected = out
                    .len()
                    .checked_add(match_len)
                    .ok_or(LoaderError::Overflow)?;
                if projected > expected_len {
                    return Err(LoaderError::Lz4Corrupt);
                }
                if extra != 255 {
                    break;
                }
            }
        }

        let after_match = out
            .len()
            .checked_add(match_len)
            .ok_or(LoaderError::Overflow)?;
        if after_match > expected_len {
            return Err(LoaderError::Lz4Corrupt);
        }
        out.try_reserve(match_len)
            .map_err(|_| LoaderError::AllocationFailed)?;

        // Byte-wise copy handles overlapping RLE matches (e.g. offset == 1) safely.
        for _ in 0..match_len {
            let src_idx = out
                .len()
                .checked_sub(offset)
                .ok_or(LoaderError::Lz4Corrupt)?;
            let byte = *out.get(src_idx).ok_or(LoaderError::Lz4Corrupt)?;
            out.push(byte);
        }
    }

    if out.len() != expected_len {
        return Err(LoaderError::Lz4OutputSizeMismatch {
            expected: expected_len,
            actual: out.len(),
        });
    }
    Ok(out)
}

fn parse_segment_header(data: &[u8], offset: usize) -> Result<NsoSegmentHeader, LoaderError> {
    Ok(NsoSegmentHeader {
        file_offset: read_u32_le(data, offset)?,
        memory_offset: read_u32_le(data, offset.checked_add(0x04).ok_or(LoaderError::Overflow)?)?,
        decompressed_size: read_u32_le(
            data,
            offset.checked_add(0x08).ok_or(LoaderError::Overflow)?,
        )?,
        align_or_bss: read_u32_le(data, offset.checked_add(0x0C).ok_or(LoaderError::Overflow)?)?,
    })
}

#[cfg(test)]
mod tests {
    use super::{NSO_HEADER_SIZE, NsoImage, NsoSegmentKind, decompress_lz4_block};
    use crate::loader::LoaderError;

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off.saturating_add(4)].copy_from_slice(&val.to_le_bytes());
    }

    fn build_synthetic_nso(flags: u32, segs: [(&[u8], u32); 3], bss_size: u32) -> Vec<u8> {
        let (text_stored, text_decomp) = segs[0];
        let (ro_stored, ro_decomp) = segs[1];
        let (data_stored, data_decomp) = segs[2];

        let text_off = NSO_HEADER_SIZE;
        let ro_off = text_off.saturating_add(text_stored.len());
        let data_off = ro_off.saturating_add(ro_stored.len());
        let total = data_off.saturating_add(data_stored.len());

        let mut buf = vec![0u8; total];
        buf[0x00..0x04].copy_from_slice(b"NSO0");
        write_u32(&mut buf, 0x04, 0);
        write_u32(&mut buf, 0x0C, flags);

        write_u32(&mut buf, 0x10, u32::try_from(text_off).unwrap());
        write_u32(&mut buf, 0x14, 0x0000);
        write_u32(&mut buf, 0x18, text_decomp);
        write_u32(&mut buf, 0x1C, 0x1000);
        write_u32(&mut buf, 0x20, u32::try_from(ro_off).unwrap());
        write_u32(&mut buf, 0x24, 0x2000);
        write_u32(&mut buf, 0x28, ro_decomp);
        write_u32(&mut buf, 0x2C, 0x1000);
        write_u32(&mut buf, 0x30, u32::try_from(data_off).unwrap());
        write_u32(&mut buf, 0x34, 0x4000);
        write_u32(&mut buf, 0x38, data_decomp);
        write_u32(&mut buf, 0x3C, bss_size);

        for (i, b) in buf[0x40..0x60].iter_mut().enumerate() {
            *b = u8::try_from(0x50usize.saturating_add(i)).unwrap();
        }
        write_u32(&mut buf, 0x60, u32::try_from(text_stored.len()).unwrap());
        write_u32(&mut buf, 0x64, u32::try_from(ro_stored.len()).unwrap());
        write_u32(&mut buf, 0x68, u32::try_from(data_stored.len()).unwrap());

        buf[text_off..text_off.saturating_add(text_stored.len())].copy_from_slice(text_stored);
        buf[ro_off..ro_off.saturating_add(ro_stored.len())].copy_from_slice(ro_stored);
        buf[data_off..data_off.saturating_add(data_stored.len())].copy_from_slice(data_stored);
        buf
    }

    #[test]
    fn parse_and_extract_uncompressed_nso0() {
        let text = b"TEXT_SEGMENT_PAYLOAD";
        let ro = b"RO_PAYLOAD";
        let data = b"DATA_INIT";
        let raw = build_synthetic_nso(
            (1 << 3) | (1 << 4) | (1 << 5),
            [
                (text, u32::try_from(text.len()).unwrap()),
                (ro, u32::try_from(ro.len()).unwrap()),
                (data, u32::try_from(data.len()).unwrap()),
            ],
            0x3000,
        );

        let img = NsoImage::parse(&raw).unwrap();
        assert!(!img.header.is_segment_compressed(NsoSegmentKind::Text));
        assert!(!img.header.is_segment_compressed(NsoSegmentKind::Ro));
        assert!(!img.header.is_segment_compressed(NsoSegmentKind::Data));
        assert!(img.header.has_segment_hash(NsoSegmentKind::Text));
        assert!(img.header.has_segment_hash(NsoSegmentKind::Ro));
        assert!(img.header.has_segment_hash(NsoSegmentKind::Data));
        assert!(!img.header.is_zbic_compressed());
        assert_eq!(img.header.bss_size(), 0x3000);
        assert_eq!(img.header.module_id[0], 0x50);
        assert_eq!(img.header.module_id[31], 0x6F);

        assert_eq!(
            img.decompress_segment(&raw, NsoSegmentKind::Text).unwrap(),
            text
        );
        assert_eq!(
            img.decompress_segment(&raw, NsoSegmentKind::Ro).unwrap(),
            ro
        );
        assert_eq!(
            img.decompress_segment(&raw, NsoSegmentKind::Data).unwrap(),
            data
        );
    }

    #[test]
    fn parse_and_decompress_lz4_nso0_including_rle_and_extended_lengths() {
        let text_lz4: &[u8] = &[0x44, b'A', b'B', b'C', b'D', 0x04, 0x00, 0x10, b'Z'];
        let text_expected = b"ABCDABCDABCDZ";

        let ro_lz4: &[u8] = &[0x1F, b'X', 0x01, 0x00, 0x05];
        let ro_expected = vec![b'X'; 25];

        let mut data_lz4 = vec![0xF0, 0x05];
        let data_expected: Vec<u8> = (0..20u8).map(|i| b'a'.saturating_add(i)).collect();
        data_lz4.extend_from_slice(&data_expected);

        let raw = build_synthetic_nso(
            0x07,
            [
                (text_lz4, u32::try_from(text_expected.len()).unwrap()),
                (ro_lz4, u32::try_from(ro_expected.len()).unwrap()),
                (&data_lz4, u32::try_from(data_expected.len()).unwrap()),
            ],
            0x1000,
        );

        let img = NsoImage::parse(&raw).unwrap();
        assert!(img.header.is_segment_compressed(NsoSegmentKind::Text));
        assert!(img.header.is_segment_compressed(NsoSegmentKind::Ro));
        assert!(img.header.is_segment_compressed(NsoSegmentKind::Data));
        assert_eq!(
            img.decompress_segment(&raw, NsoSegmentKind::Text).unwrap(),
            text_expected
        );
        assert_eq!(
            img.decompress_segment(&raw, NsoSegmentKind::Ro).unwrap(),
            ro_expected
        );
        assert_eq!(
            img.decompress_segment(&raw, NsoSegmentKind::Data).unwrap(),
            data_expected
        );

        // Single-segment compression flag (only .ro compressed) verifies distinct flag masks.
        let ro_only = build_synthetic_nso(
            1 << 1,
            [
                (b"RAW!", 4),
                (ro_lz4, u32::try_from(ro_expected.len()).unwrap()),
                (b"DAT!", 4),
            ],
            0,
        );
        let ro_only_img = NsoImage::parse(&ro_only).unwrap();
        assert!(
            !ro_only_img
                .header
                .is_segment_compressed(NsoSegmentKind::Text)
        );
        assert!(ro_only_img.header.is_segment_compressed(NsoSegmentKind::Ro));
        assert!(!ro_only_img.header.has_segment_hash(NsoSegmentKind::Text));
        assert!(!ro_only_img.header.has_segment_hash(NsoSegmentKind::Ro));
        assert!(!ro_only_img.header.has_segment_hash(NsoSegmentKind::Data));
        assert!(
            !ro_only_img
                .header
                .is_segment_compressed(NsoSegmentKind::Data)
        );

        // Extended literal followed by match (projected < expected_len during literal loop),
        // offset < out.len(), and extended match followed by trailing literal (projected < expected_len
        // during match loop).
        let mut ext_stream = vec![0xFF, 0x01]; // 16 literals, then match len >= 19
        let lit16: Vec<u8> = (0..16u8).map(|i| b'A'.saturating_add(i)).collect();
        ext_stream.extend_from_slice(&lit16);
        ext_stream.extend_from_slice(&[0x02, 0x00, 0x01]); // offset=2 (< out.len()=16), match_len=20
        ext_stream.extend_from_slice(&[0x10, b'!']); // 1 trailing literal '!'
        let decoded = decompress_lz4_block(&ext_stream, 37).unwrap();
        assert_eq!(&decoded[..16], lit16.as_slice());
        assert_eq!(&decoded[16..36], b"OPOPOPOPOPOPOPOPOPOP");
        assert_eq!(decoded[36], b'!');

        // Exact NSO_HEADER_SIZE (0x100) with empty segments, out-of-range offset on empty segment,
        // and exact memory abutment in both forward and reverse order are valid.
        let mut empty_nso = vec![0u8; NSO_HEADER_SIZE];
        empty_nso[0..4].copy_from_slice(b"NSO0");
        write_u32(&mut empty_nso, 0x10, 0x9000); // file_offset past EOF for size-0 segment
        assert!(NsoImage::parse(&empty_nso).is_ok());

        let mut abut_fwd = build_synthetic_nso(0, [(b"AAAA", 4), (b"BBBB", 4), (b"", 0)], 0);
        write_u32(&mut abut_fwd, 0x14, 0x0000);
        write_u32(&mut abut_fwd, 0x24, 0x0004); // exact forward abutment
        assert!(NsoImage::parse(&abut_fwd).is_ok());

        let mut abut_rev = build_synthetic_nso(0, [(b"AAAA", 4), (b"BBBB", 4), (b"", 0)], 0);
        write_u32(&mut abut_rev, 0x14, 0x0004);
        write_u32(&mut abut_rev, 0x24, 0x0000); // exact reverse abutment
        assert!(NsoImage::parse(&abut_rev).is_ok());
    }

    #[test]
    fn nso_and_lz4_reject_malformed_headers_zbic_and_corrupt_streams() {
        assert_eq!(
            NsoImage::parse(&[0u8; NSO_HEADER_SIZE.saturating_sub(1)]),
            Err(LoaderError::Truncated {
                needed: NSO_HEADER_SIZE,
                actual: NSO_HEADER_SIZE.saturating_sub(1),
            })
        );

        let mut bad_magic = build_synthetic_nso(0, [(b"A", 1), (b"B", 1), (b"C", 1)], 0);
        bad_magic[0..4].copy_from_slice(b"BAD0");
        assert_eq!(
            NsoImage::parse(&bad_magic),
            Err(LoaderError::InvalidMagic {
                expected: *b"NSO0",
                found: *b"BAD0",
            })
        );

        let mut oob = build_synthetic_nso(0, [(b"AAAA", 4), (b"", 0), (b"", 0)], 0);
        write_u32(&mut oob, 0x18, 0x1000);
        assert!(matches!(
            NsoImage::parse(&oob),
            Err(LoaderError::OutOfBounds { .. })
        ));

        let mut overlap =
            build_synthetic_nso(0x01, [(&[0x10, b'A'], 0x3000), (b"BBBB", 4), (b"", 0)], 0);
        write_u32(&mut overlap, 0x18, 0x3000);
        assert_eq!(
            NsoImage::parse(&overlap),
            Err(LoaderError::OverlappingSegments)
        );

        let zbic =
            build_synthetic_nso(0x01 | (1 << 7), [(&[0x10, b'A'], 1), (b"", 0), (b"", 0)], 0);
        let zbic_img = NsoImage::parse(&zbic).unwrap();
        assert!(zbic_img.header.is_zbic_compressed());
        assert_eq!(
            zbic_img.decompress_segment(&zbic, NsoSegmentKind::Text),
            Err(LoaderError::UnsupportedCompression)
        );

        assert_eq!(decompress_lz4_block(&[], 0), Ok(Vec::new()));
        assert_eq!(
            decompress_lz4_block(&[0x00], 0),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x40, b'A', b'B'], 4),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x40, b'A', b'B', b'C', b'D'], 3),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x10, b'A', 0x00, 0x00], 5),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x10, b'A', 0x05, 0x00], 5),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x10, b'A', 0x01, 0x00], 4),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0xF0], 20),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x1F, b'A', 0x01, 0x00], 20),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x10, b'A', 0x01], 5),
            Err(LoaderError::Lz4Corrupt)
        );
        assert_eq!(
            decompress_lz4_block(&[0x20, b'A', b'B'], 4),
            Err(LoaderError::Lz4OutputSizeMismatch {
                expected: 4,
                actual: 2,
            })
        );

        // Untrusted huge expected_len must fail closed without panic or OOM.
        assert_eq!(
            decompress_lz4_block(&[0x10, b'A'], usize::MAX),
            Err(LoaderError::Lz4OutputSizeMismatch {
                expected: usize::MAX,
                actual: 1,
            })
        );

        // Malformed tiny NSO declaring decompressed_size = u32::MAX fails closed without panic/OOM.
        let huge_nso =
            build_synthetic_nso(0x01, [(&[0x10, b'A'], u32::MAX), (b"", 0), (b"", 0)], 0);
        let huge_img = NsoImage::parse(&huge_nso).unwrap();
        assert_eq!(
            huge_img.decompress_segment(&huge_nso, NsoSegmentKind::Text),
            Err(LoaderError::Lz4OutputSizeMismatch {
                expected: usize::try_from(u32::MAX).unwrap(),
                actual: 1,
            })
        );
    }
}
