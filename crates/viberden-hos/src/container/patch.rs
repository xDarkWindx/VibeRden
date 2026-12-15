//! Pure Layer 1 binary patch parser and applier for Switch NSO/ExeFS mods
//! (`#![forbid(unsafe_code)]`).
//!
//! Supports three standard Horizon OS / Atmosphère mod patch formats:
//! - **IPS** (`PATCH`..`EOF`, 24-bit offsets, raw and RLE records)
//! - **IPS32** (`IPS32`..`EEOF`, 32-bit offsets, raw and RLE records)
//! - **PCHTXT** (Atmosphère `.pchtxt`: `@nsobid-`, `@enabled`, `@disabled`,
//!   `@flag offset_shift`, `@stop`, `<hex_offset> <hex_bytes>`)
//!
//! All parsers fail closed on malformed headers, truncated payloads, invalid hex,
//! or out-of-bounds target offsets without partially mutating the target buffer.

use std::error::Error;
use std::fmt;

/// 5-byte ASCII header for standard 24-bit IPS patches.
pub const IPS_MAGIC: [u8; 5] = *b"PATCH";
/// 3-byte ASCII end-of-patch marker for standard IPS patches.
pub const IPS_EOF: [u8; 3] = *b"EOF";
/// 5-byte ASCII header for 32-bit IPS32 patches.
pub const IPS32_MAGIC: [u8; 5] = *b"IPS32";
/// 4-byte ASCII end-of-patch marker for 32-bit IPS32 patches.
pub const IPS32_EOF: [u8; 4] = *b"EEOF";
/// Defensive upper bound on total decoded patch payload bytes across one patch file (64 MiB).
pub const MAX_PATCH_OUTPUT_BYTES: usize = 0x0400_0000;

/// Binary patch format discriminant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PatchFormat {
    /// Standard 24-bit IPS (`PATCH`..`EOF`).
    Ips,
    /// Extended 32-bit IPS32 (`IPS32`..`EEOF`).
    Ips32,
    /// Atmosphère text patch (`.pchtxt`).
    Pchtxt,
}

/// One contiguous byte replacement inside a decoded patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PatchChunk {
    /// Byte offset from the start of the target image/segment.
    pub offset: usize,
    /// Replacement payload bytes.
    pub data: Vec<u8>,
}

/// Validated patch ready to apply atomically to a target byte buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedPatch {
    /// Source patch format.
    pub format: PatchFormat,
    /// Optional uppercase hex NSO build ID declared via `@nsobid-<HEX>` in `.pchtxt`.
    pub nso_build_id: Option<String>,
    /// Ordered list of patch write chunks.
    pub chunks: Vec<PatchChunk>,
}

/// Fail-closed error returned by IPS, IPS32, and PCHTXT parsers and appliers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchError {
    /// Patch header magic is missing or unrecognized.
    InvalidHeader,
    /// Patch payload ended unexpectedly before its terminator or record payload.
    Truncated,
    /// Checked integer arithmetic overflowed.
    Overflow,
    /// Total decoded patch bytes exceeded [`MAX_PATCH_OUTPUT_BYTES`].
    LimitExceeded {
        /// Bounded resource name.
        what: &'static str,
        /// Maximum allowed value.
        limit: usize,
        /// Observed value.
        actual: usize,
    },
    /// Patch chunk writes past the end of the target buffer.
    OutOfBounds {
        /// Chunk start offset.
        offset: usize,
        /// Chunk byte length.
        len: usize,
        /// Target buffer byte length.
        target_len: usize,
    },
    /// Syntax error on a `.pchtxt` line (1-based line number).
    InvalidSyntax {
        /// 1-based line number.
        line: usize,
        /// Short static diagnostic reason.
        reason: &'static str,
    },
}

impl fmt::Display for PatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHeader => f.write_str("invalid patch header"),
            Self::Truncated => f.write_str("truncated patch data"),
            Self::Overflow => f.write_str("patch offset or size overflow"),
            Self::LimitExceeded {
                what,
                limit,
                actual,
            } => write!(f, "patch {what} exceeds limit ({actual} > {limit})"),
            Self::OutOfBounds {
                offset,
                len,
                target_len,
            } => write!(
                f,
                "patch chunk [{offset}..+{len}) out of bounds for target size {target_len}"
            ),
            Self::InvalidSyntax { line, reason } => {
                write!(f, "pchtxt syntax error at line {line}: {reason}")
            }
        }
    }
}

impl Error for PatchError {}

/// Parses either a standard 24-bit IPS (`PATCH`) or 32-bit IPS32 (`IPS32`) binary patch.
pub fn parse_ips_or_ips32(bytes: &[u8]) -> Result<ParsedPatch, PatchError> {
    let magic = bytes.get(0..5).ok_or(PatchError::InvalidHeader)?;
    if magic == IPS_MAGIC {
        parse_ips(bytes)
    } else if magic == IPS32_MAGIC {
        parse_ips32(bytes)
    } else {
        Err(PatchError::InvalidHeader)
    }
}

/// Parses a standard 24-bit IPS binary patch (`PATCH`..`EOF`, including RLE records).
pub fn parse_ips(bytes: &[u8]) -> Result<ParsedPatch, PatchError> {
    if bytes.get(0..5) != Some(&IPS_MAGIC[..]) {
        return Err(PatchError::InvalidHeader);
    }
    parse_ips_body(bytes, 5, false)
}

/// Parses a 32-bit IPS32 binary patch (`IPS32`..`EEOF`, including RLE records).
pub fn parse_ips32(bytes: &[u8]) -> Result<ParsedPatch, PatchError> {
    if bytes.get(0..5) != Some(&IPS32_MAGIC[..]) {
        return Err(PatchError::InvalidHeader);
    }
    parse_ips_body(bytes, 5, true)
}

fn parse_ips_body(bytes: &[u8], start: usize, is_ips32: bool) -> Result<ParsedPatch, PatchError> {
    let mut pos = start;
    let mut total_bytes: usize = 0;
    let mut chunks = Vec::new();
    let offset_width: usize = if is_ips32 { 4 } else { 3 };

    loop {
        let off_bytes = bytes
            .get(pos..pos.checked_add(offset_width).ok_or(PatchError::Overflow)?)
            .ok_or(PatchError::Truncated)?;
        pos = pos.checked_add(offset_width).ok_or(PatchError::Overflow)?;

        if (!is_ips32 && off_bytes == IPS_EOF) || (is_ips32 && off_bytes == IPS32_EOF) {
            if pos != bytes.len() {
                return Err(PatchError::Truncated);
            }
            return Ok(ParsedPatch {
                format: if is_ips32 {
                    PatchFormat::Ips32
                } else {
                    PatchFormat::Ips
                },
                nso_build_id: None,
                chunks,
            });
        }

        let offset = if is_ips32 {
            let b0 = *off_bytes.first().ok_or(PatchError::Truncated)?;
            let b1 = *off_bytes.get(1).ok_or(PatchError::Truncated)?;
            let b2 = *off_bytes.get(2).ok_or(PatchError::Truncated)?;
            let b3 = *off_bytes.get(3).ok_or(PatchError::Truncated)?;
            usize::try_from(u32::from_be_bytes([b0, b1, b2, b3]))
                .map_err(|_| PatchError::Overflow)?
        } else {
            let b0 = *off_bytes.first().ok_or(PatchError::Truncated)?;
            let b1 = *off_bytes.get(1).ok_or(PatchError::Truncated)?;
            let b2 = *off_bytes.get(2).ok_or(PatchError::Truncated)?;
            usize::try_from(u32::from_be_bytes([0, b0, b1, b2]))
                .map_err(|_| PatchError::Overflow)?
        };

        let size_bytes = bytes
            .get(pos..pos.checked_add(2).ok_or(PatchError::Overflow)?)
            .ok_or(PatchError::Truncated)?;
        pos = pos.checked_add(2).ok_or(PatchError::Overflow)?;
        let size = usize::from(u16::from_be_bytes([
            *size_bytes.first().ok_or(PatchError::Truncated)?,
            *size_bytes.get(1).ok_or(PatchError::Truncated)?,
        ]));

        let data = if size == 0 {
            let rle_hdr = bytes
                .get(pos..pos.checked_add(3).ok_or(PatchError::Overflow)?)
                .ok_or(PatchError::Truncated)?;
            pos = pos.checked_add(3).ok_or(PatchError::Overflow)?;
            let rle_len = usize::from(u16::from_be_bytes([
                *rle_hdr.first().ok_or(PatchError::Truncated)?,
                *rle_hdr.get(1).ok_or(PatchError::Truncated)?,
            ]));
            if rle_len == 0 {
                return Err(PatchError::InvalidHeader);
            }
            let fill = *rle_hdr.get(2).ok_or(PatchError::Truncated)?;
            total_bytes = check_total_budget(total_bytes, rle_len)?;
            vec![fill; rle_len]
        } else {
            let end = pos.checked_add(size).ok_or(PatchError::Overflow)?;
            let payload = bytes.get(pos..end).ok_or(PatchError::Truncated)?;
            pos = end;
            total_bytes = check_total_budget(total_bytes, size)?;
            payload.to_vec()
        };

        chunks.push(PatchChunk { offset, data });
    }
}

/// Parses an Atmosphère `.pchtxt` patch text file.
///
/// Supports `@nsobid-<HEX>`, `@enabled`, `@disabled`, `@flag offset_shift <signed_hex>`, `@stop`,
/// `//` comments, and `<hex_offset> <hex_bytes>` data lines.
pub fn parse_pchtxt(text: &str) -> Result<ParsedPatch, PatchError> {
    let clean = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut nso_build_id: Option<String> = None;
    let mut enabled = false;
    let mut offset_shift: i64 = 0;
    let mut total_bytes: usize = 0;
    let mut chunks = Vec::new();

    for (idx, raw_line) in clean.lines().enumerate() {
        let line_no = idx.saturating_add(1);
        let without_comment = match raw_line.split_once("//") {
            Some((prefix, _)) => prefix,
            None => raw_line,
        };
        let line = without_comment.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(directive) = line.strip_prefix('@') {
            let dir_lower = directive.to_ascii_lowercase();
            if let Some(bid) = dir_lower.strip_prefix("nsobid-") {
                let trimmed = bid.trim();
                if trimmed.is_empty()
                    || trimmed.len() > 64
                    || !trimmed.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(PatchError::InvalidSyntax {
                        line: line_no,
                        reason: "invalid @nsobid hex",
                    });
                }
                if nso_build_id.is_some() {
                    return Err(PatchError::InvalidSyntax {
                        line: line_no,
                        reason: "duplicate @nsobid directive",
                    });
                }
                nso_build_id = Some(trimmed.to_ascii_uppercase());
            } else if dir_lower == "enabled" {
                enabled = true;
            } else if dir_lower == "disabled" {
                enabled = false;
            } else if dir_lower == "stop" {
                break;
            } else if let Some(flag_rest) = dir_lower.strip_prefix("flag ") {
                offset_shift = parse_pchtxt_flag(flag_rest.trim(), offset_shift, line_no)?;
            } else if dir_lower == "little-endian" || dir_lower == "big-endian" {
                // Recognized Atmosphère endianness markers (byte sequences are already raw hex).
            } else {
                return Err(PatchError::InvalidSyntax {
                    line: line_no,
                    reason: "unsupported @ directive",
                });
            }
            continue;
        }

        if !enabled {
            continue;
        }

        let mut parts = line.split_whitespace();
        let off_tok = parts.next().ok_or(PatchError::InvalidSyntax {
            line: line_no,
            reason: "missing offset",
        })?;
        let raw_off = parse_hex_u64(off_tok, line_no)?;
        let raw_off_i64 = i64::try_from(raw_off).map_err(|_| PatchError::Overflow)?;
        let shifted = raw_off_i64
            .checked_add(offset_shift)
            .ok_or(PatchError::Overflow)?;
        let offset = usize::try_from(shifted).map_err(|_| PatchError::InvalidSyntax {
            line: line_no,
            reason: "negative shifted offset",
        })?;

        let mut hex_joined = String::new();
        for tok in parts {
            hex_joined.push_str(tok);
        }
        let data = decode_hex_bytes(&hex_joined, line_no)?;
        total_bytes = check_total_budget(total_bytes, data.len())?;
        chunks.push(PatchChunk { offset, data });
    }

    Ok(ParsedPatch {
        format: PatchFormat::Pchtxt,
        nso_build_id,
        chunks,
    })
}

/// Validates and applies every chunk in `patch` to `target` atomically.
///
/// If any chunk extends past `target.len()`, returns [`PatchError::OutOfBounds`] without
/// modifying `target`. On success, returns the number of patch chunks applied.
pub fn apply_patch(target: &mut [u8], patch: &ParsedPatch) -> Result<usize, PatchError> {
    for chunk in &patch.chunks {
        let end = chunk
            .offset
            .checked_add(chunk.data.len())
            .ok_or(PatchError::Overflow)?;
        if end > target.len() {
            return Err(PatchError::OutOfBounds {
                offset: chunk.offset,
                len: chunk.data.len(),
                target_len: target.len(),
            });
        }
    }
    for chunk in &patch.chunks {
        let end = chunk
            .offset
            .checked_add(chunk.data.len())
            .ok_or(PatchError::Overflow)?;
        if let Some(dst) = target.get_mut(chunk.offset..end) {
            dst.copy_from_slice(&chunk.data);
        }
    }
    Ok(patch.chunks.len())
}

fn check_total_budget(current: usize, add: usize) -> Result<usize, PatchError> {
    let next = current.checked_add(add).ok_or(PatchError::Overflow)?;
    if next > MAX_PATCH_OUTPUT_BYTES {
        return Err(PatchError::LimitExceeded {
            what: "decoded patch bytes",
            limit: MAX_PATCH_OUTPUT_BYTES,
            actual: next,
        });
    }
    Ok(next)
}

fn parse_pchtxt_flag(rest: &str, current_shift: i64, line_no: usize) -> Result<i64, PatchError> {
    if rest == "print_values" {
        return Ok(current_shift);
    }
    let Some(val_str) = rest.strip_prefix("offset_shift ") else {
        return Err(PatchError::InvalidSyntax {
            line: line_no,
            reason: "unsupported @flag",
        });
    };
    parse_signed_hex_i64(val_str.trim(), line_no)
}

fn parse_hex_u64(token: &str, line_no: usize) -> Result<u64, PatchError> {
    let stripped = token
        .strip_prefix("0x")
        .or_else(|| token.strip_prefix("0X"))
        .unwrap_or(token);
    if stripped.is_empty() {
        return Err(PatchError::InvalidSyntax {
            line: line_no,
            reason: "empty hex offset",
        });
    }
    u64::from_str_radix(stripped, 16).map_err(|_| PatchError::InvalidSyntax {
        line: line_no,
        reason: "invalid hex offset",
    })
}

fn parse_signed_hex_i64(token: &str, line_no: usize) -> Result<i64, PatchError> {
    let (negative, unsigned_part) = if let Some(rest) = token.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = token.strip_prefix('+') {
        (false, rest)
    } else {
        (false, token)
    };
    let mag = parse_hex_u64(unsigned_part, line_no)?;
    let mag_i64 = i64::try_from(mag).map_err(|_| PatchError::Overflow)?;
    if negative {
        mag_i64.checked_neg().ok_or(PatchError::Overflow)
    } else {
        Ok(mag_i64)
    }
}

fn decode_hex_bytes(hex: &str, line_no: usize) -> Result<Vec<u8>, PatchError> {
    if hex.is_empty() || !hex.len().is_multiple_of(2) || !hex.is_ascii() {
        return Err(PatchError::InvalidSyntax {
            line: line_no,
            reason: "hex payload must be non-empty ASCII with even digit count",
        });
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let mut i = 0usize;
    while i < hex.len() {
        let pair = hex
            .get(i..i.saturating_add(2))
            .ok_or(PatchError::Truncated)?;
        let byte = u8::from_str_radix(pair, 16).map_err(|_| PatchError::InvalidSyntax {
            line: line_no,
            reason: "invalid hex digit",
        })?;
        out.push(byte);
        i = i.saturating_add(2);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{
        IPS_EOF, IPS_MAGIC, IPS32_EOF, IPS32_MAGIC, PatchError, PatchFormat, apply_patch,
        parse_ips, parse_ips_or_ips32, parse_ips32, parse_pchtxt,
    };

    #[test]
    fn ips_and_ips32_roundtrip_raw_and_rle_records() {
        // IPS: write [0xAA, 0xBB] at 0x000004 and RLE 4x 0xCC at 0x000008.
        let mut ips = Vec::new();
        ips.extend_from_slice(&IPS_MAGIC);
        ips.extend_from_slice(&[0x00, 0x00, 0x04, 0x00, 0x02, 0xAA, 0xBB]);
        ips.extend_from_slice(&[0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x04, 0xCC]);
        ips.extend_from_slice(&IPS_EOF);

        let parsed = parse_ips_or_ips32(&ips).expect("parse ips");
        assert_eq!(parsed.format, PatchFormat::Ips);
        assert_eq!(parsed.chunks.len(), 2);
        let mut target = vec![0u8; 16];
        assert_eq!(apply_patch(&mut target, &parsed).expect("apply"), 2);
        assert_eq!(&target[4..6], &[0xAA, 0xBB]);
        assert_eq!(&target[8..12], &[0xCC; 4]);

        // IPS32: write [0x11, 0x22, 0x33] at 0x00000002 and RLE 3x 0x77 at 0x0000000A.
        let mut ips32 = Vec::new();
        ips32.extend_from_slice(&IPS32_MAGIC);
        ips32.extend_from_slice(&[0x00, 0x00, 0x00, 0x02, 0x00, 0x03, 0x11, 0x22, 0x33]);
        ips32.extend_from_slice(&[0x00, 0x00, 0x00, 0x0A, 0x00, 0x00, 0x00, 0x03, 0x77]);
        ips32.extend_from_slice(&IPS32_EOF);

        let parsed32 = parse_ips_or_ips32(&ips32).expect("parse ips32");
        assert_eq!(parsed32.format, PatchFormat::Ips32);
        let mut target32 = vec![0u8; 16];
        assert_eq!(apply_patch(&mut target32, &parsed32).expect("apply32"), 2);
        assert_eq!(&target32[2..5], &[0x11, 0x22, 0x33]);
        assert_eq!(&target32[10..13], &[0x77; 3]);
    }

    #[test]
    fn pchtxt_parses_nsobid_enabled_disabled_offset_shift_and_stop() {
        let text = "\u{feff}\
            @NSOBID-deadbeef01234567\n\
            // disabled before @enabled\n\
            00000000 FFFFFFFF\n\
            @LITTLE-ENDIAN\n\
            @big-endian\n\
            @ENABLED\n\
            @FLAG OFFSET_SHIFT 0x04\n\
            00000004 1f2003d5 // inline comment\n\
            @DISABLED\n\
            00000008 DEADBEEF\n\
            @enabled\n\
            @flag offset_shift -0x02\n\
            00000004 AA BB\n\
            @STOP\n\
            00000000 00000000\n";

        let parsed = parse_pchtxt(text).expect("parse pchtxt");
        assert_eq!(parsed.format, PatchFormat::Pchtxt);
        assert_eq!(parsed.nso_build_id.as_deref(), Some("DEADBEEF01234567"));
        assert_eq!(parsed.chunks.len(), 2);
        assert_eq!(parsed.chunks[0].offset, 8);
        assert_eq!(parsed.chunks[0].data, vec![0x1F, 0x20, 0x03, 0xD5]);
        assert_eq!(parsed.chunks[1].offset, 2);
        assert_eq!(parsed.chunks[1].data, vec![0xAA, 0xBB]);

        let mut target = vec![0u8; 16];
        assert_eq!(apply_patch(&mut target, &parsed).expect("apply"), 2);
        assert_eq!(&target[2..4], &[0xAA, 0xBB]);
        assert_eq!(&target[8..12], &[0x1F, 0x20, 0x03, 0xD5]);
    }

    #[test]
    fn patches_fail_closed_on_invalid_headers_truncation_syntax_and_oob() {
        assert_eq!(parse_ips(b"NOPE"), Err(PatchError::InvalidHeader));
        assert_eq!(parse_ips32(b"PATCHEOF"), Err(PatchError::InvalidHeader));
        assert_eq!(parse_ips_or_ips32(b"XXXX"), Err(PatchError::InvalidHeader));
        // Missing EOF
        assert_eq!(parse_ips(b"PATCH\x00\x00\x01"), Err(PatchError::Truncated));
        // Trailing bytes after EOF
        assert_eq!(parse_ips(b"PATCHEOF\x00"), Err(PatchError::Truncated));
        // Zero-length RLE
        assert_eq!(
            parse_ips(b"PATCH\x00\x00\x00\x00\x00\x00\x00\x55EOF"),
            Err(PatchError::InvalidHeader)
        );
        // Invalid pchtxt syntax
        assert!(matches!(
            parse_pchtxt("@nsobid-not_hex\n"),
            Err(PatchError::InvalidSyntax { line: 1, .. })
        ));
        assert!(matches!(
            parse_pchtxt("@enabled\n00000000 ABC\n"),
            Err(PatchError::InvalidSyntax { line: 2, .. })
        ));
        assert!(matches!(
            parse_pchtxt("@unknown\n"),
            Err(PatchError::InvalidSyntax { line: 1, .. })
        ));

        // OOB apply_patch does NOT partially mutate target!
        let parsed = parse_pchtxt("@enabled\n00000000 AA\n0000000E BBCCDD\n").expect("parsed");
        let mut target = vec![0x11u8; 16];
        assert_eq!(
            apply_patch(&mut target, &parsed),
            Err(PatchError::OutOfBounds {
                offset: 0x0E,
                len: 3,
                target_len: 16
            })
        );
        assert!(target.iter().all(|&b| b == 0x11));

        // Exact end-of-buffer write succeeds (kills > vs >=).
        let exact = parse_pchtxt("@enabled\n0000000E BBCC\n").expect("exact");
        assert_eq!(apply_patch(&mut target, &exact).expect("exact ok"), 1);
        assert_eq!(&target[14..16], &[0xBB, 0xCC]);

        // Budget boundary checks + Display coverage.
        assert_eq!(
            super::check_total_budget(super::MAX_PATCH_OUTPUT_BYTES, 0),
            Ok(super::MAX_PATCH_OUTPUT_BYTES)
        );
        assert!(matches!(
            super::check_total_budget(super::MAX_PATCH_OUTPUT_BYTES, 1),
            Err(PatchError::LimitExceeded { .. })
        ));
        for err in [
            PatchError::InvalidHeader,
            PatchError::Truncated,
            PatchError::Overflow,
            PatchError::LimitExceeded {
                what: "x",
                limit: 1,
                actual: 2,
            },
            PatchError::OutOfBounds {
                offset: 1,
                len: 2,
                target_len: 2,
            },
            PatchError::InvalidSyntax {
                line: 1,
                reason: "bad",
            },
        ] {
            assert_ne!(format!("{err}"), "");
        }

        // #312 [B3]: duplicate @nsobid directive in the same PCHTXT fails closed.
        assert_eq!(
            parse_pchtxt("@nsobid-DEADBEEF\n@nsobid-CAFEBABE\n@enabled\n00000000 AA\n"),
            Err(PatchError::InvalidSyntax {
                line: 2,
                reason: "duplicate @nsobid directive",
            })
        );

        // #312 [D2]: `#` and `//` comment lines inside `@enabled` blocks are ignored cleanly.
        let with_comments = parse_pchtxt(
            "@nsobid-DEADBEEF\n@enabled\n# hash comment inside enabled block\n// slash comment\n00000004 AABB // trailing comment\n",
        )
        .expect("comments inside @enabled");
        assert_eq!(with_comments.nso_build_id.as_deref(), Some("DEADBEEF"));
        assert_eq!(with_comments.chunks.len(), 1);
        assert_eq!(with_comments.chunks[0].offset, 4);
        assert_eq!(with_comments.chunks[0].data, vec![0xAA, 0xBB]);

        // #315 [B4]: 64-hex @nsobid succeeds, while 65-hex @nsobid fails closed.
        let bid_64 = format!("DEADBEEF{}", "00".repeat(28));
        assert_eq!(bid_64.len(), 64);
        let ok_64 = parse_pchtxt(&format!("@nsobid-{bid_64}\n@enabled\n00000000 AA\n"))
            .expect("64-hex @nsobid must succeed");
        assert_eq!(ok_64.nso_build_id.as_deref(), Some(bid_64.as_str()));

        let bid_65 = format!("{bid_64}0");
        assert_eq!(bid_65.len(), 65);
        assert_eq!(
            parse_pchtxt(&format!("@nsobid-{bid_65}\n@enabled\n00000000 AA\n")),
            Err(PatchError::InvalidSyntax {
                line: 1,
                reason: "invalid @nsobid hex",
            })
        );
    }
}
