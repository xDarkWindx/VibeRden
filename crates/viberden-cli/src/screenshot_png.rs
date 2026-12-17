//! Pure, zero-dependency RGBA8-to-PNG and RFC 4648 Base64 encoder for on-demand control-server
//! screenshots (`WireCommand::Screenshot`).
//!
//! Uses uncompressed stored DEFLATE blocks inside a standard zlib stream (`CMF=0x78`, `FLG=0x01`,
//! Adler-32 trailer) so screenshots require no extra crate dependencies and never invoke `unsafe`.

/// Standard 8-byte PNG file signature.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Maximum payload length of a single uncompressed stored DEFLATE block (`2^16 - 1`).
const MAX_DEFLATE_STORED_BLOCK: usize = 65_535;

/// Adler-32 prime modulus (`65521`).
const ADLER32_MOD: u32 = 65_521;

/// Standard RFC 4648 Base64 alphabet.
const BASE64_ALPHABET: &[u8; 64] =
    b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Computes IEEE 802.3 CRC-32 over a PNG chunk type concatenated with its payload bytes.
fn crc32_ieee(chunk_type: [u8; 4], data: &[u8]) -> u32 {
    let table: [u32; 256] = core::array::from_fn(|n| {
        let mut c = u32::try_from(n).unwrap_or(0);
        for _ in 0..8 {
            c = if (c & 1) != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        c
    });
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        let idx = usize::try_from((crc ^ u32::from(byte)) & 0xFF).unwrap_or(0);
        let entry = table.get(idx).copied().unwrap_or(0);
        crc = entry ^ (crc >> 8);
    }
    !crc
}

/// Computes the RFC 1950 Adler-32 checksum without division or overflow.
fn adler32(bytes: &[u8]) -> u32 {
    let mut s1 = 1_u32;
    let mut s2 = 0_u32;
    for &byte in bytes {
        // `s1 < 65521` and `byte <= 255`, so `s1 + byte < 2 * 65521` and one subtraction suffices.
        s1 = s1.wrapping_add(u32::from(byte));
        if s1 >= ADLER32_MOD {
            s1 = s1.wrapping_sub(ADLER32_MOD);
        }
        // `s2 < 65521` and `s1 < 65521`, so `s2 + s1 < 2 * 65521` and one subtraction suffices.
        s2 = s2.wrapping_add(s1);
        if s2 >= ADLER32_MOD {
            s2 = s2.wrapping_sub(ADLER32_MOD);
        }
    }
    (s2 << 16) | s1
}

/// Appends one PNG chunk (`length || type || data || crc32`) to `out`.
fn write_png_chunk(out: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) -> Result<(), String> {
    let len = u32::try_from(data.len())
        .map_err(|_| String::from("PNG chunk payload exceeds 32-bit length limit"))?;
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(&chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(chunk_type, data);
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(())
}

/// Wraps `raw_scanlines` in a valid RFC 1950 zlib stream using stored (uncompressed) DEFLATE blocks.
fn encode_zlib_stored(raw_scanlines: &[u8]) -> Result<Vec<u8>, String> {
    let block_count = raw_scanlines
        .len()
        .div_ceil(MAX_DEFLATE_STORED_BLOCK)
        .max(1);
    let overhead = block_count.saturating_mul(5).saturating_add(6);
    let total_cap = raw_scanlines
        .len()
        .checked_add(overhead)
        .ok_or_else(|| String::from("PNG zlib stream size overflow"))?;
    let mut zlib = Vec::with_capacity(total_cap);
    // CMF = 0x78 (DEFLATE, 32 KiB window), FLG = 0x01 (no preset dict, FCHECK satisfies % 31 == 0).
    zlib.push(0x78);
    zlib.push(0x01);

    let mut chunks = raw_scanlines.chunks(MAX_DEFLATE_STORED_BLOCK).peekable();
    while let Some(chunk) = chunks.next() {
        let is_final = chunks.peek().is_none();
        zlib.push(u8::from(is_final));
        let len_u16 = u16::try_from(chunk.len())
            .map_err(|_| String::from("DEFLATE stored block exceeded u16::MAX"))?;
        let nlen_u16 = !len_u16;
        zlib.extend_from_slice(&len_u16.to_le_bytes());
        zlib.extend_from_slice(&nlen_u16.to_le_bytes());
        zlib.extend_from_slice(chunk);
    }

    let checksum = adler32(raw_scanlines);
    zlib.extend_from_slice(&checksum.to_be_bytes());
    Ok(zlib)
}

/// Encodes a tightly packed 8-bit `RGBA8` framebuffer into a valid standard PNG byte vector.
pub(crate) fn encode_rgba8_to_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err(String::from("screenshot dimensions must be non-zero"));
    }
    let width_usize = usize::try_from(width)
        .map_err(|_| String::from("screenshot width overflows host address size"))?;
    let height_usize = usize::try_from(height)
        .map_err(|_| String::from("screenshot height overflows host address size"))?;
    let row_bytes = width_usize
        .checked_mul(4)
        .ok_or_else(|| String::from("screenshot row byte size overflow"))?;
    let expected_len = row_bytes
        .checked_mul(height_usize)
        .ok_or_else(|| String::from("screenshot RGBA8 byte size overflow"))?;
    if rgba.len() != expected_len {
        return Err(format!(
            "screenshot RGBA8 buffer length mismatch: expected {expected_len}, got {}",
            rgba.len()
        ));
    }

    let scanline_bytes = row_bytes
        .checked_add(1)
        .ok_or_else(|| String::from("screenshot scanline size overflow"))?;
    let raw_len = scanline_bytes
        .checked_mul(height_usize)
        .ok_or_else(|| String::from("screenshot filtered buffer size overflow"))?;
    let mut raw_scanlines = Vec::with_capacity(raw_len);
    for row in rgba.chunks_exact(row_bytes) {
        // Filter type 0 (None) prefixes each scanline.
        raw_scanlines.push(0);
        raw_scanlines.extend_from_slice(row);
    }

    let idat = encode_zlib_stored(&raw_scanlines)?;
    let mut ihdr = [0_u8; 13];
    if let Some(w_slot) = ihdr.get_mut(0..4) {
        w_slot.copy_from_slice(&width.to_be_bytes());
    }
    if let Some(h_slot) = ihdr.get_mut(4..8) {
        h_slot.copy_from_slice(&height.to_be_bytes());
    }
    // Bit depth = 8, color type = 6 (RGBA), compression = 0, filter = 0, interlace = 0.
    if let Some(rest) = ihdr.get_mut(8..13) {
        rest.copy_from_slice(&[8, 6, 0, 0, 0]);
    }

    let png_cap = PNG_SIGNATURE
        .len()
        .saturating_add(25)
        .saturating_add(12)
        .saturating_add(idat.len())
        .saturating_add(12);
    let mut png = Vec::with_capacity(png_cap);
    png.extend_from_slice(&PNG_SIGNATURE);
    write_png_chunk(&mut png, *b"IHDR", &ihdr)?;
    write_png_chunk(&mut png, *b"IDAT", &idat)?;
    write_png_chunk(&mut png, *b"IEND", &[])?;
    Ok(png)
}

/// Encodes arbitrary bytes into a standard RFC 4648 Base64 string with `=` padding.
#[must_use]
pub(crate) fn base64_encode(input: &[u8]) -> String {
    let encoded_len = input.len().div_ceil(3).saturating_mul(4);
    let mut out = String::with_capacity(encoded_len);
    let mut push_sym = |idx: u8| {
        let ch = BASE64_ALPHABET
            .get(usize::from(idx))
            .copied()
            .unwrap_or(b'A');
        out.push(char::from(ch));
    };

    let (chunks, remainder) = input.as_chunks::<3>();
    for &[b0, b1, b2] in chunks {
        push_sym(b0 >> 2);
        push_sym(((b0 & 0x03) << 4) | (b1 >> 4));
        push_sym(((b1 & 0x0F) << 2) | (b2 >> 6));
        push_sym(b2 & 0x3F);
    }

    match remainder {
        [b0] => {
            push_sym(b0 >> 2);
            push_sym((b0 & 0x03) << 4);
            out.push('=');
            out.push('=');
        }
        [b0, b1] => {
            push_sym(b0 >> 2);
            push_sym(((b0 & 0x03) << 4) | (b1 >> 4));
            push_sym((b1 & 0x0F) << 2);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Encodes a tightly packed 8-bit `RGBA8` framebuffer into a Base64-encoded PNG string.
pub(crate) fn encode_rgba8_to_png_base64(
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<String, String> {
    let png = encode_rgba8_to_png(width, height, rgba)?;
    Ok(base64_encode(&png))
}

#[cfg(test)]
mod tests {
    use super::{
        PNG_SIGNATURE, adler32, base64_encode, crc32_ieee, encode_rgba8_to_png,
        encode_rgba8_to_png_base64,
    };

    fn base64_decode_test(encoded: &str) -> Result<Vec<u8>, String> {
        let bytes = encoded.as_bytes();
        if !bytes.len().is_multiple_of(4) {
            return Err(String::from("invalid base64 length"));
        }
        let val = |b: u8| -> Option<u8> {
            match b {
                b'A'..=b'Z' => Some(b.saturating_sub(b'A')),
                b'a'..=b'z' => Some(b.saturating_sub(b'a').saturating_add(26)),
                b'0'..=b'9' => Some(b.saturating_sub(b'0').saturating_add(52)),
                b'+' => Some(62),
                b'/' => Some(63),
                _ => None,
            }
        };
        let mut out = Vec::new();
        for &quad in bytes.as_chunks::<4>().0 {
            let v0 = val(quad[0]).ok_or_else(|| String::from("bad char 0"))?;
            let v1 = val(quad[1]).ok_or_else(|| String::from("bad char 1"))?;
            out.push((v0 << 2) | (v1 >> 4));
            if quad[2] != b'=' {
                let v2 = val(quad[2]).ok_or_else(|| String::from("bad char 2"))?;
                out.push((v1 << 4) | (v2 >> 2));
                if quad[3] != b'=' {
                    let v3 = val(quad[3]).ok_or_else(|| String::from("bad char 3"))?;
                    out.push((v2 << 6) | v3);
                }
            }
        }
        Ok(out)
    }

    #[test]
    fn encode_png_and_base64_roundtrip_verifies_chunks_crc_and_zlib() {
        // 2x2 distinct RGBA pixels.
        let rgba = [
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 10, 20, 30, 128,
        ];
        let png = encode_rgba8_to_png(2, 2, &rgba).unwrap();
        assert_eq!(&png[0..8], &PNG_SIGNATURE);

        // Walk every chunk, verifying CRC-32 and required order: IHDR -> IDAT -> IEND.
        let mut cursor = 8_usize;
        let mut chunk_names = Vec::new();
        let mut ihdr_data = Vec::new();
        let mut idat_data = Vec::new();
        while cursor < png.len() {
            let len = usize::try_from(u32::from_be_bytes(
                png[cursor..cursor + 4].try_into().unwrap(),
            ))
            .unwrap();
            let ctype: [u8; 4] = png[cursor + 4..cursor + 8].try_into().unwrap();
            let data = &png[cursor + 8..cursor + 8 + len];
            let stored_crc =
                u32::from_be_bytes(png[cursor + 8 + len..cursor + 12 + len].try_into().unwrap());
            assert_eq!(stored_crc, crc32_ieee(ctype, data));
            chunk_names.push(ctype);
            if ctype == *b"IHDR" {
                ihdr_data.extend_from_slice(data);
            } else if ctype == *b"IDAT" {
                idat_data.extend_from_slice(data);
            }
            cursor += 12 + len;
        }
        assert_eq!(cursor, png.len());
        assert_eq!(chunk_names, vec![*b"IHDR", *b"IDAT", *b"IEND"]);

        // IHDR: width=2, height=2, 8-bit RGBA (color type 6).
        assert_eq!(ihdr_data.len(), 13);
        assert_eq!(u32::from_be_bytes(ihdr_data[0..4].try_into().unwrap()), 2);
        assert_eq!(u32::from_be_bytes(ihdr_data[4..8].try_into().unwrap()), 2);
        assert_eq!(&ihdr_data[8..13], &[8, 6, 0, 0, 0]);

        // IDAT zlib header + stored block + Adler-32.
        assert_eq!(&idat_data[0..2], &[0x78, 0x01]);
        assert_eq!(idat_data[2], 0x01); // BFINAL=1, BTYPE=00 (stored)
        let block_len = u16::from_le_bytes(idat_data[3..5].try_into().unwrap());
        let complement_len = u16::from_le_bytes(idat_data[5..7].try_into().unwrap());
        assert_eq!(block_len, !complement_len);
        assert_eq!(usize::from(block_len), (2 * 4 + 1) * 2);
        let raw_payload = &idat_data[7..7 + usize::from(block_len)];
        let stored_adler = u32::from_be_bytes(
            idat_data[7 + usize::from(block_len)..11 + usize::from(block_len)]
                .try_into()
                .unwrap(),
        );
        assert_eq!(stored_adler, adler32(raw_payload));

        // Base64 round-trip matches exact PNG bytes.
        let b64 = encode_rgba8_to_png_base64(2, 2, &rgba).unwrap();
        assert_eq!(base64_decode_test(&b64).unwrap(), png);
    }

    #[test]
    fn encode_png_multi_block_zlib_and_base64_vectors() {
        // RFC 4648 test vectors.
        assert_eq!(base64_encode(b""), "");
        assert_eq!(base64_encode(b"f"), "Zg==");
        assert_eq!(base64_encode(b"fo"), "Zm8=");
        assert_eq!(base64_encode(b"foo"), "Zm9v");
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");

        // 200x100 RGBA => (800+1)*100 = 80_100 bytes > 65_535 (spans 2 stored DEFLATE blocks).
        let rgba = vec![0x5A_u8; 200 * 100 * 4];
        let png = encode_rgba8_to_png(200, 100, &rgba).unwrap();
        assert_eq!(&png[0..8], &PNG_SIGNATURE);
        let idat_offset = 8 + (12 + 13);
        let idat_len = usize::try_from(u32::from_be_bytes(
            png[idat_offset..idat_offset + 4].try_into().unwrap(),
        ))
        .unwrap();
        let idat = &png[idat_offset + 8..idat_offset + 8 + idat_len];
        // First stored block must have BFINAL=0 and length=65535; second has BFINAL=1 and length=14565.
        assert_eq!(idat[2], 0x00);
        assert_eq!(u16::from_le_bytes(idat[3..5].try_into().unwrap()), 65_535);
        let second_off = 2 + 5 + 65_535;
        assert_eq!(idat[second_off], 0x01);
        assert_eq!(
            u16::from_le_bytes(idat[second_off + 1..second_off + 3].try_into().unwrap()),
            14_565
        );
    }

    #[test]
    fn encode_png_fails_closed_on_zero_dims_or_length_mismatch() {
        assert!(encode_rgba8_to_png_base64(0, 4, &[]).is_err());
        assert!(encode_rgba8_to_png_base64(4, 0, &[]).is_err());
        assert!(encode_rgba8_to_png_base64(2, 2, &[0_u8; 15]).is_err());
        assert!(encode_rgba8_to_png_base64(2, 2, &[0_u8; 17]).is_err());
    }
}
