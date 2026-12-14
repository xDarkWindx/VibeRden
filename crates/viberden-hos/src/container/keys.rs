//! Redacted `prod.keys` parser and Nintendo Switch key-derivation table.
//!
//! Security invariant: [`KeySet`] implements a custom [`fmt::Debug`] that never
//! reveals raw key bytes, and [`KeyParseError`] never echoes key material.

use std::error::Error;
use std::fmt;

use crate::container::crypto::Aes128;

/// Maximum number of Horizon OS key generations supported (`0x00..=0x1F`).
pub const MAX_KEY_GENERATIONS: usize = 32;

/// Error returned while parsing a `prod.keys` text document.
///
/// Key values are intentionally excluded from all variants to prevent leaking
/// secret material into logs or error reports.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyParseError {
    /// Non-empty, non-comment line is missing an `'='` separator.
    InvalidLine {
        /// 1-based line number.
        line: usize,
    },
    /// Recognized key has non-hexadecimal or odd-length value text.
    InvalidHex {
        /// 1-based line number.
        line: usize,
        /// Name of the key entry.
        key_name: String,
    },
    /// Recognized key decoded to an unexpected byte length.
    WrongKeyLength {
        /// 1-based line number.
        line: usize,
        /// Name of the key entry.
        key_name: String,
        /// Required byte length (`16` or `32`).
        expected_bytes: usize,
        /// Observed decoded byte length.
        actual_bytes: usize,
    },
    /// Indexed key suffix (`_XX`) is not a valid hex generation in `00..=1f`.
    InvalidGenerationIndex {
        /// 1-based line number.
        line: usize,
        /// Name of the key entry.
        key_name: String,
    },
}

impl fmt::Display for KeyParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLine { line } => {
                write!(f, "prod.keys line {line}: expected 'key_name = <hex>'")
            }
            Self::InvalidHex { line, key_name } => {
                write!(
                    f,
                    "prod.keys line {line}: invalid hex value for '{key_name}'"
                )
            }
            Self::WrongKeyLength {
                line,
                key_name,
                expected_bytes,
                actual_bytes,
            } => write!(
                f,
                "prod.keys line {line}: key '{key_name}' requires {expected_bytes} bytes, got {actual_bytes}"
            ),
            Self::InvalidGenerationIndex { line, key_name } => write!(
                f,
                "prod.keys line {line}: invalid generation index in '{key_name}'"
            ),
        }
    }
}

impl Error for KeyParseError {}

/// Derives a 128-bit Nintendo Switch key-encryption key (KEK) using the standard
/// 3-step AES-128-ECB decryption chain:
///
/// 1. `kek = AES128_ECB_decrypt(master_key, kek_source)`
/// 2. `src_kek = AES128_ECB_decrypt(kek, kak_source)`
/// 3. If `key_source != [0; 16]`, `AES128_ECB_decrypt(src_kek, key_source)`, else `src_kek`.
#[must_use]
pub fn generate_kek(
    master_key: &[u8; 16],
    kek_gen_source: &[u8; 16],
    aes_key_gen_source: &[u8; 16],
    area_key_source: &[u8; 16],
) -> [u8; 16] {
    let step1 = Aes128::new(master_key).decrypt_block(kek_gen_source);
    let step2 = Aes128::new(&step1).decrypt_block(area_key_source);
    if *aes_key_gen_source == [0u8; 16] {
        step2
    } else {
        Aes128::new(&step2).decrypt_block(aes_key_gen_source)
    }
}

/// Redacted Horizon OS key set parsed from `prod.keys` or populated for tests.
///
/// [`fmt::Debug`] redacts all secret bytes and prints only slot occupancy counts.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct KeySet {
    /// 256-bit NCA header XTS key (`header_key`).
    pub header_key: Option<[u8; 32]>,
    /// Application key-area keys (`key_area_key_application_00..1f`).
    pub key_area_key_application: [Option<[u8; 16]>; MAX_KEY_GENERATIONS],
    /// Titlekey-encryption keys (`titlekek_00..1f`).
    pub titlekek: [Option<[u8; 16]>; MAX_KEY_GENERATIONS],
    /// Master keys (`master_key_00..1f`).
    pub master_key: [Option<[u8; 16]>; MAX_KEY_GENERATIONS],
    /// `aes_kek_generation_source` used for 3-step KEK derivation.
    pub aes_kek_generation_source: Option<[u8; 16]>,
    /// `aes_key_generation_source` used for 3-step KEK derivation.
    pub aes_key_generation_source: Option<[u8; 16]>,
    /// `key_area_key_application_source` used for 3-step KEK derivation.
    pub key_area_key_application_source: Option<[u8; 16]>,
    /// `titlekek_source` used to derive `titlekek[gen]` from `master_key[gen]`.
    pub titlekek_source: Option<[u8; 16]>,
}

fn populated_slots(slots: &[Option<[u8; 16]>; MAX_KEY_GENERATIONS]) -> Vec<usize> {
    slots
        .iter()
        .enumerate()
        .filter_map(|(idx, slot)| slot.map(|_| idx))
        .collect()
}

fn redacted_flag<T>(opt: Option<&T>) -> &'static str {
    if opt.is_some() {
        "<redacted>"
    } else {
        "<unset>"
    }
}

impl fmt::Debug for KeySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KeySet")
            .field("header_key", &redacted_flag(self.header_key.as_ref()))
            .field(
                "key_area_key_application_slots",
                &populated_slots(&self.key_area_key_application),
            )
            .field("titlekek_slots", &populated_slots(&self.titlekek))
            .field("master_key_slots", &populated_slots(&self.master_key))
            .field(
                "aes_kek_generation_source",
                &redacted_flag(self.aes_kek_generation_source.as_ref()),
            )
            .field(
                "aes_key_generation_source",
                &redacted_flag(self.aes_key_generation_source.as_ref()),
            )
            .field(
                "key_area_key_application_source",
                &redacted_flag(self.key_area_key_application_source.as_ref()),
            )
            .field(
                "titlekek_source",
                &redacted_flag(self.titlekek_source.as_ref()),
            )
            .finish()
    }
}

impl KeySet {
    /// Parses standard `prod.keys` text (`key_name = <hex>`).
    ///
    /// Blank lines and `#` comments are ignored. Unrecognized key names are skipped
    /// so full `prod.keys` files load cleanly; recognized keys are strictly validated.
    pub fn parse_prod_keys(text: &str) -> Result<Self, KeyParseError> {
        let mut keys = Self::default();
        let text = text.strip_prefix('\u{FEFF}').unwrap_or(text);

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx.saturating_add(1);
            let stripped = raw_line.split('#').next().unwrap_or("").trim();
            if stripped.is_empty() {
                continue;
            }

            let (raw_name, raw_val) = stripped
                .split_once('=')
                .ok_or(KeyParseError::InvalidLine { line: line_no })?;
            let name = raw_name.trim();
            let val = raw_val.trim();

            if name == "header_key" {
                keys.header_key = Some(decode_hex_fixed::<32>(line_no, name, val)?);
            } else if name == "aes_kek_generation_source" {
                keys.aes_kek_generation_source = Some(decode_hex_fixed::<16>(line_no, name, val)?);
            } else if name == "aes_key_generation_source" {
                keys.aes_key_generation_source = Some(decode_hex_fixed::<16>(line_no, name, val)?);
            } else if name == "key_area_key_application_source" {
                keys.key_area_key_application_source =
                    Some(decode_hex_fixed::<16>(line_no, name, val)?);
            } else if name == "titlekek_source" {
                keys.titlekek_source = Some(decode_hex_fixed::<16>(line_no, name, val)?);
            } else if let Some(suffix) = name.strip_prefix("key_area_key_application_") {
                let gen_idx = parse_generation_suffix(line_no, name, suffix)?;
                let decoded = decode_hex_fixed::<16>(line_no, name, val)?;
                if let Some(slot) = keys.key_area_key_application.get_mut(gen_idx) {
                    *slot = Some(decoded);
                }
            } else if let Some(suffix) = name.strip_prefix("titlekek_") {
                let gen_idx = parse_generation_suffix(line_no, name, suffix)?;
                let decoded = decode_hex_fixed::<16>(line_no, name, val)?;
                if let Some(slot) = keys.titlekek.get_mut(gen_idx) {
                    *slot = Some(decoded);
                }
            } else if name == "master_key_source" {
                // Standard non-indexed keyblob derivation source present in real prod.keys;
                // ignored without triggering the `master_key_XX` generation parser below.
            } else if let Some(suffix) = name.strip_prefix("master_key_") {
                let gen_idx = parse_generation_suffix(line_no, name, suffix)?;
                let decoded = decode_hex_fixed::<16>(line_no, name, val)?;
                if let Some(slot) = keys.master_key.get_mut(gen_idx) {
                    *slot = Some(decoded);
                }
            }
        }

        Ok(keys)
    }

    /// Resolves `key_area_key_application[generation]`, either directly from the
    /// loaded table or derived from `master_key[generation]` via [`generate_kek`].
    #[must_use]
    pub fn resolve_key_area_key_application(&self, generation: usize) -> Option<[u8; 16]> {
        if let Some(Some(direct)) = self.key_area_key_application.get(generation) {
            return Some(*direct);
        }
        let master = (*self.master_key.get(generation)?)?;
        let kek_gen = self.aes_kek_generation_source?;
        let aes_key_gen = self.aes_key_generation_source?;
        let area_source = self.key_area_key_application_source?;
        Some(generate_kek(&master, &kek_gen, &aes_key_gen, &area_source))
    }

    /// Resolves `titlekek[generation]`, either directly from the loaded table or
    /// derived as `AES128_ECB_decrypt(master_key[generation], titlekek_source)`.
    #[must_use]
    pub fn resolve_titlekek(&self, generation: usize) -> Option<[u8; 16]> {
        if let Some(Some(direct)) = self.titlekek.get(generation) {
            return Some(*direct);
        }
        let master = (*self.master_key.get(generation)?)?;
        let titlekek_src = self.titlekek_source?;
        Some(Aes128::new(&master).decrypt_block(&titlekek_src))
    }
}

fn parse_generation_suffix(
    line: usize,
    key_name: &str,
    suffix: &str,
) -> Result<usize, KeyParseError> {
    if suffix.len() != 2 {
        return Err(KeyParseError::InvalidGenerationIndex {
            line,
            key_name: key_name.to_owned(),
        });
    }
    let gen_idx =
        usize::from_str_radix(suffix, 16).map_err(|_| KeyParseError::InvalidGenerationIndex {
            line,
            key_name: key_name.to_owned(),
        })?;
    if gen_idx >= MAX_KEY_GENERATIONS {
        return Err(KeyParseError::InvalidGenerationIndex {
            line,
            key_name: key_name.to_owned(),
        });
    }
    Ok(gen_idx)
}

fn decode_hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte.wrapping_sub(b'0')),
        b'a'..=b'f' => Some(byte.wrapping_sub(b'a').wrapping_add(10)),
        b'A'..=b'F' => Some(byte.wrapping_sub(b'A').wrapping_add(10)),
        _ => None,
    }
}

fn decode_hex_fixed<const N: usize>(
    line: usize,
    key_name: &str,
    hex: &str,
) -> Result<[u8; N], KeyParseError> {
    let bytes = hex.as_bytes();
    let (pairs, rem) = bytes.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(KeyParseError::InvalidHex {
            line,
            key_name: key_name.to_owned(),
        });
    }

    let decoded_len = pairs.len();
    let mut decoded = Vec::with_capacity(decoded_len);
    for &[hi_ch, lo_ch] in pairs {
        let hi = decode_hex_nibble(hi_ch).ok_or_else(|| KeyParseError::InvalidHex {
            line,
            key_name: key_name.to_owned(),
        })?;
        let lo = decode_hex_nibble(lo_ch).ok_or_else(|| KeyParseError::InvalidHex {
            line,
            key_name: key_name.to_owned(),
        })?;
        decoded.push((hi << 4).wrapping_add(lo));
    }

    let arr: [u8; N] = decoded
        .try_into()
        .map_err(|_| KeyParseError::WrongKeyLength {
            line,
            key_name: key_name.to_owned(),
            expected_bytes: N,
            actual_bytes: decoded_len,
        })?;
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::{KeyParseError, KeySet, generate_kek};
    use crate::container::crypto::Aes128;

    #[test]
    fn parse_prod_keys_loads_recognized_keys_and_ignores_comments_and_unknowns() {
        let sample = "\
# synthetic test prod.keys
header_key = 00112233445566778899AABBCCDDEEFF102132435465768798A9BACBDCEDFE0F

master_key_00 = 11111111111111111111111111111111 # inline comment
master_key_0a = 22222222222222222222222222222222
key_area_key_application_00 = 33333333333333333333333333333333
titlekek_00 = 44444444444444444444444444444444
aes_kek_generation_source = 55555555555555555555555555555555
aes_key_generation_source = 66666666666666666666666666666666
key_area_key_application_source = 77777777777777777777777777777777
titlekek_source = 88888888888888888888888888888888
unknown_future_key = deadbeef
";
        let keys = match KeySet::parse_prod_keys(sample) {
            Ok(k) => k,
            Err(e) => {
                assert_eq!(e.to_string(), "");
                return;
            }
        };

        assert_eq!(
            keys.header_key,
            Some([
                0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa, 0xbb, 0xcc, 0xdd,
                0xee, 0xff, 0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb,
                0xdc, 0xed, 0xfe, 0x0f,
            ])
        );
        assert_eq!(keys.master_key[0], Some([0x11; 16]));
        assert_eq!(keys.master_key[0x0a], Some([0x22; 16]));
        assert_eq!(keys.key_area_key_application[0], Some([0x33; 16]));
        assert_eq!(keys.titlekek[0], Some([0x44; 16]));
        assert_eq!(keys.aes_kek_generation_source, Some([0x55; 16]));
        assert_eq!(keys.aes_key_generation_source, Some([0x66; 16]));
        assert_eq!(keys.key_area_key_application_source, Some([0x77; 16]));
        assert_eq!(keys.titlekek_source, Some([0x88; 16]));

        // Direct lookup returns stored key_area_key_application_00 and titlekek_00.
        assert_eq!(keys.resolve_key_area_key_application(0), Some([0x33; 16]));
        assert_eq!(keys.resolve_titlekek(0), Some([0x44; 16]));

        // Generation 0x0a is not directly listed, so it derives from master_key_0a.
        let expected_kak_0a = generate_kek(&[0x22; 16], &[0x55; 16], &[0x66; 16], &[0x77; 16]);
        assert_eq!(
            keys.resolve_key_area_key_application(0x0a),
            Some(expected_kak_0a)
        );
        let expected_tk_0a = Aes128::new(&[0x22; 16]).decrypt_block(&[0x88; 16]);
        assert_eq!(keys.resolve_titlekek(0x0a), Some(expected_tk_0a));

        // Missing generation returns None.
        assert_eq!(keys.resolve_key_area_key_application(0x0b), None);
        assert_eq!(keys.resolve_titlekek(0x0b), None);
    }

    #[test]
    fn generate_kek_matches_three_step_and_zero_key_source_two_step() {
        let master = [0x12; 16];
        let kek_gen = [0x34; 16];
        let aes_key_gen = [0x56; 16];
        let area_source = [0x78; 16];

        let s1 = Aes128::new(&master).decrypt_block(&kek_gen);
        let s2 = Aes128::new(&s1).decrypt_block(&area_source);
        let s3 = Aes128::new(&s2).decrypt_block(&aes_key_gen);

        assert_eq!(
            generate_kek(&master, &kek_gen, &aes_key_gen, &area_source),
            s3
        );
        assert_eq!(
            generate_kek(&master, &kek_gen, &[0u8; 16], &area_source),
            s2
        );
    }

    #[test]
    fn keyset_debug_redacts_all_secret_bytes() {
        let sample = "\
header_key = a1b2c3d4e5f60718293a4b5c6d7e8f90f1e2d3c4b5a69788796a5b4c3d2e1f00
master_key_01 = cafebabedeadbeef0123456789abcdef
titlekek_02 = fedcba98765432101122334455667788
";
        let keys = KeySet::parse_prod_keys(sample).unwrap_or_default();
        assert!(keys.header_key.is_some());
        let dbg = format!("{keys:?}");
        assert!(dbg.contains("<redacted>"));
        assert!(dbg.contains("<unset>"));
        assert!(dbg.contains("master_key_slots: [1]"));
        assert!(dbg.contains("titlekek_slots: [2]"));
        for forbidden in ["a1b2", "cafe", "babe", "dead", "beef", "fedc", "161", "202"] {
            assert!(
                !dbg.to_lowercase().contains(forbidden),
                "KeySet Debug output leaked secret fragment '{forbidden}': {dbg}"
            );
        }
    }

    #[test]
    fn parse_prod_keys_rejects_malformed_lines_hex_length_and_generation() {
        assert_eq!(
            KeySet::parse_prod_keys("not_a_key_value_line"),
            Err(KeyParseError::InvalidLine { line: 1 })
        );

        // Odd hex length
        assert_eq!(
            KeySet::parse_prod_keys("master_key_00 = 123"),
            Err(KeyParseError::InvalidHex {
                line: 1,
                key_name: "master_key_00".to_owned(),
            })
        );

        // Non-hex character in high or low nibble
        assert_eq!(
            KeySet::parse_prod_keys("titlekek_00 = zz112233445566778899aabbccddeeff"),
            Err(KeyParseError::InvalidHex {
                line: 1,
                key_name: "titlekek_00".to_owned(),
            })
        );
        assert_eq!(
            KeySet::parse_prod_keys("titlekek_00 = 0z112233445566778899aabbccddeeff"),
            Err(KeyParseError::InvalidHex {
                line: 1,
                key_name: "titlekek_00".to_owned(),
            })
        );

        // Wrong byte length (16 bytes for 32-byte header_key)
        assert_eq!(
            KeySet::parse_prod_keys("header_key = 00112233445566778899aabbccddeeff"),
            Err(KeyParseError::WrongKeyLength {
                line: 1,
                key_name: "header_key".to_owned(),
                expected_bytes: 32,
                actual_bytes: 16,
            })
        );

        // Generation suffix wrong length, non-hex, or >= 32 (0x20)
        assert_eq!(
            KeySet::parse_prod_keys("master_key_0 = 00112233445566778899aabbccddeeff"),
            Err(KeyParseError::InvalidGenerationIndex {
                line: 1,
                key_name: "master_key_0".to_owned(),
            })
        );
        assert_eq!(
            KeySet::parse_prod_keys("master_key_zz = 00112233445566778899aabbccddeeff"),
            Err(KeyParseError::InvalidGenerationIndex {
                line: 1,
                key_name: "master_key_zz".to_owned(),
            })
        );
        assert_eq!(
            KeySet::parse_prod_keys("master_key_20 = 00112233445566778899aabbccddeeff"),
            Err(KeyParseError::InvalidGenerationIndex {
                line: 1,
                key_name: "master_key_20".to_owned(),
            })
        );

        // Display strings cover all variants and never leak hex.
        let err_msgs = [
            KeyParseError::InvalidLine { line: 2 }.to_string(),
            KeyParseError::InvalidHex {
                line: 3,
                key_name: "header_key".to_owned(),
            }
            .to_string(),
            KeyParseError::WrongKeyLength {
                line: 4,
                key_name: "header_key".to_owned(),
                expected_bytes: 32,
                actual_bytes: 16,
            }
            .to_string(),
            KeyParseError::InvalidGenerationIndex {
                line: 5,
                key_name: "master_key_20".to_owned(),
            }
            .to_string(),
        ];
        assert!(err_msgs[0].contains("line 2"));
        assert!(err_msgs[1].contains("invalid hex"));
        assert!(err_msgs[2].contains("requires 32 bytes, got 16"));
        assert!(err_msgs[3].contains("invalid generation index"));
    }

    #[test]
    fn skips_master_key_source_and_leading_utf8_bom() {
        let sample = "\u{FEFF}header_key = 00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff\n\
                      master_key_source = 112233445566778899aabbccddeeff00\n\
                      master_key_00 = aabbccddeeff00112233445566778899\n";
        let keys = KeySet::parse_prod_keys(sample);
        assert!(keys.is_ok());
        if let Ok(parsed) = keys {
            assert!(parsed.header_key.is_some());
            assert_eq!(
                parsed.master_key[0],
                Some([
                    0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66,
                    0x77, 0x88, 0x99
                ])
            );
        }
    }
}
