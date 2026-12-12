//! Fail-closed `NPDM` (`META`, `ACI0`, `ACID`) metadata parser supporting both Switch 1
//! (`0x200` ACID body offset) and Switch 2 (`0x300` extended ACID body offset).
//!
//! Binary layouts verified against `Vibeden/src/core/file_sys/program_metadata.{h,cpp}` and
//! `Vibeden/src/core/hle/kernel/k_capabilities.h`.

use crate::handle_table::MAX_HANDLE_TABLE_SIZE;
use crate::loader::{LoaderError, check_bounds, read_array, read_u32_le, read_u64_le, slice_at};
use crate::memory_types::AddressSpaceKind;

/// Size of the `META` NPDM header (`0x80` bytes).
pub const NPDM_HEADER_SIZE: usize = 0x80;
/// Size of the `ACI0` header (`0x40` bytes).
pub const ACI0_HEADER_SIZE: usize = 0x40;
/// Size of the `ACID` body header (`0x40` bytes).
pub const ACID_HEADER_SIZE: usize = 0x40;
/// Byte offset from `acid_offset` to the `ACID` magic on Switch 1 (`0x200`).
pub const ACID_BODY_OFFSET_SWITCH1: usize = 0x200;
/// Byte offset from `acid_offset` to the `ACID` magic on Switch 2 (`0x300`).
pub const ACID_BODY_OFFSET_SWITCH2: usize = 0x300;

const META_MAGIC: [u8; 4] = *b"META";
const ACI0_MAGIC: [u8; 4] = *b"ACI0";
const ACID_MAGIC: [u8; 4] = *b"ACID";
const KAC_HANDLE_TABLE_MASK: u32 = 0xFFFF;
const KAC_HANDLE_TABLE_ID: u32 = 0x7FFF;

/// Discriminant for Switch 1 (`0x200`) vs Switch 2 (`0x300`) `ACID` header layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AcidLayout {
    /// Switch 1 `ACID` (`0x200`-byte signature/key prefix before `ACID` magic).
    Switch1,
    /// Switch 2 extended `ACID` (`0x300`-byte signature/key prefix before `ACID` magic).
    Switch2Extended,
}

/// Parsed `META` header (`0x80` bytes).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NpdmHeader {
    /// Raw process flags byte (`0x0C`).
    pub flags: u8,
    /// Whether the process uses AArch64 (64-bit) instructions (`flags & 1 != 0`).
    pub is_64_bit: bool,
    /// Decoded address space kind (`(flags >> 1) & 0x7`).
    pub address_space_kind: AddressSpaceKind,
    /// Main thread priority (`0x0E`).
    pub main_thread_priority: u8,
    /// Default main thread core ID (`0x0F`).
    pub main_thread_core_number: u8,
    /// System resource memory size in bytes (`0x14`).
    pub system_resource_size: u32,
    /// Process category (`0x18`).
    pub process_category: u32,
    /// Main thread stack size in bytes (`0x1C`).
    pub main_thread_stack_size: u32,
    /// NUL-terminated UTF-8 title/application name (`0x20..0x30`).
    pub title_name: String,
    /// Byte offset to `ACI0` section (`0x70`).
    pub aci_offset: u32,
    /// Byte length of `ACI0` section (`0x74`).
    pub aci_size: u32,
    /// Byte offset to `ACID` section (`0x78`).
    pub acid_offset: u32,
    /// Byte length of `ACID` section (`0x7C`).
    pub acid_size: u32,
}

/// Single Service Access Control (`SAC`) entry from `ACI0`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SacEntry {
    /// `true` if the entry grants server/host registration, `false` for client access.
    pub is_server: bool,
    /// Service name (`1..=8` UTF-8 bytes, e.g. `"sm:"`, `"fsp-srv"`).
    pub name: String,
}

/// Parsed `ACI0` header (`0x40` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AciHeader {
    /// 64-bit program / title ID (`0x10`).
    pub title_id: u64,
    /// Relative offset to File Access Header (`0x20`).
    pub fah_offset: u32,
    /// Byte size of File Access Header (`0x24`).
    pub fah_size: u32,
    /// Relative offset to Service Access Control (`0x28`).
    pub sac_offset: u32,
    /// Byte size of Service Access Control (`0x2C`).
    pub sac_size: u32,
    /// Relative offset to Kernel Access Control (`0x30`).
    pub kac_offset: u32,
    /// Byte size of Kernel Access Control (`0x34`).
    pub kac_size: u32,
}

/// Parsed `ACID` body header (`0x40` bytes at `+0x200` or `+0x300`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AcidHeader {
    /// Detected Switch 1 (`0x200`) or Switch 2 (`0x300`) ACID prefix layout.
    pub layout: AcidLayout,
    /// Declared ACID signed body size (`+0x04`).
    pub size: u32,
    /// ACID flags (`+0x0C`).
    pub flags: u32,
    /// Minimum allowed program / title ID (`+0x10`).
    pub title_id_min: u64,
    /// Maximum allowed program / title ID (`+0x18`).
    pub title_id_max: u64,
    /// Relative offset to File Access Control (`+0x20`).
    pub fac_offset: u32,
    /// Byte size of File Access Control (`+0x24`).
    pub fac_size: u32,
    /// Relative offset to Service Access Control (`+0x28`).
    pub sac_offset: u32,
    /// Byte size of Service Access Control (`+0x2C`).
    pub sac_size: u32,
    /// Relative offset to Kernel Access Control (`+0x30`).
    pub kac_offset: u32,
    /// Byte size of Kernel Access Control (`+0x34`).
    pub kac_size: u32,
}

/// Fully parsed and validated `NPDM` metadata.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct NpdmMetadata {
    /// `META` header.
    pub header: NpdmHeader,
    /// `ACI0` header.
    pub aci: AciHeader,
    /// `ACID` header (Switch 1 `0x200` or Switch 2 `0x300`).
    pub acid: AcidHeader,
    /// Decoded `ACI0` SAC service access entries.
    pub sac_entries: Vec<SacEntry>,
    /// Raw `ACI0` KAC capability descriptors (`u32`).
    pub kac_descriptors: Vec<u32>,
    /// Effective handle table size (`1..=1024`), normalizing `0` or absent to `1024` (`[D8]`).
    pub handle_table_size: u16,
}

impl NpdmMetadata {
    /// Parses and validates an `NPDM` binary (`META`, `ACI0`, `SAC`, `KAC`, `ACID`) fail-closed.
    pub fn parse(data: &[u8]) -> Result<Self, LoaderError> {
        if data.len() < NPDM_HEADER_SIZE {
            return Err(LoaderError::Truncated {
                needed: NPDM_HEADER_SIZE,
                actual: data.len(),
            });
        }

        let magic = read_array::<4>(data, 0x00)?;
        if magic != META_MAGIC {
            return Err(LoaderError::InvalidMagic {
                expected: META_MAGIC,
                found: magic,
            });
        }

        let flags = *data.get(0x0C).ok_or(LoaderError::Truncated {
            needed: NPDM_HEADER_SIZE,
            actual: data.len(),
        })?;
        let is_64_bit = (flags & 1) != 0;
        let address_space_kind = AddressSpaceKind::from_create_process_flags(u32::from(flags))
            .ok_or(LoaderError::InvalidField("META address space flags"))?;
        let main_thread_priority = *data.get(0x0E).ok_or(LoaderError::Truncated {
            needed: NPDM_HEADER_SIZE,
            actual: data.len(),
        })?;
        let main_thread_core_number = *data.get(0x0F).ok_or(LoaderError::Truncated {
            needed: NPDM_HEADER_SIZE,
            actual: data.len(),
        })?;
        let system_resource_size = read_u32_le(data, 0x14)?;
        let process_category = read_u32_le(data, 0x18)?;
        let main_thread_stack_size = read_u32_le(data, 0x1C)?;
        let raw_name = read_array::<0x10>(data, 0x20)?;
        let nul_pos = raw_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_name.len());
        let title_name = std::str::from_utf8(raw_name.get(..nul_pos).unwrap_or(&[]))
            .map_err(|_| LoaderError::InvalidField("META title_name invalid UTF-8"))?
            .to_owned();

        let aci_offset = read_u32_le(data, 0x70)?;
        let aci_len = read_u32_le(data, 0x74)?;
        let acid_offset = read_u32_le(data, 0x78)?;
        let signed_len = read_u32_le(data, 0x7C)?;

        let total_len = u64::try_from(data.len()).map_err(|_| LoaderError::Overflow)?;
        let header_size_u64 = u64::try_from(NPDM_HEADER_SIZE).map_err(|_| LoaderError::Overflow)?;
        let aci_header_u64 = u64::try_from(ACI0_HEADER_SIZE).map_err(|_| LoaderError::Overflow)?;
        if u64::from(aci_offset) < header_size_u64 {
            return Err(LoaderError::InvalidField("ACI0 overlaps META header"));
        }
        let _ = check_bounds(u64::from(aci_offset), u64::from(aci_len), total_len)?;
        if u64::from(aci_len) < aci_header_u64 {
            return Err(LoaderError::Truncated {
                needed: ACI0_HEADER_SIZE,
                actual: usize::try_from(aci_len).unwrap_or(0),
            });
        }

        if u64::from(acid_offset) < header_size_u64 {
            return Err(LoaderError::InvalidField("ACID overlaps META header"));
        }
        let _ = check_bounds(u64::from(acid_offset), u64::from(signed_len), total_len)?;

        let aci_start = usize::try_from(aci_offset).map_err(|_| LoaderError::Overflow)?;
        let aci_bytes = slice_at(
            data,
            aci_start,
            usize::try_from(aci_len).map_err(|_| LoaderError::Overflow)?,
        )?;
        let (aci, sac_entries, kac_descriptors, handle_table_size) = parse_aci0(aci_bytes)?;

        let signed_start = usize::try_from(acid_offset).map_err(|_| LoaderError::Overflow)?;
        let signed_bytes = slice_at(
            data,
            signed_start,
            usize::try_from(signed_len).map_err(|_| LoaderError::Overflow)?,
        )?;
        let acid = parse_acid(signed_bytes)?;

        Ok(Self {
            header: NpdmHeader {
                flags,
                is_64_bit,
                address_space_kind,
                main_thread_priority,
                main_thread_core_number,
                system_resource_size,
                process_category,
                main_thread_stack_size,
                title_name,
                aci_offset,
                aci_size: aci_len,
                acid_offset,
                acid_size: signed_len,
            },
            aci,
            acid,
            sac_entries,
            kac_descriptors,
            handle_table_size,
        })
    }
}

fn parse_aci0(aci_slice: &[u8]) -> Result<(AciHeader, Vec<SacEntry>, Vec<u32>, u16), LoaderError> {
    let magic = read_array::<4>(aci_slice, 0x00)?;
    if magic != ACI0_MAGIC {
        return Err(LoaderError::InvalidMagic {
            expected: ACI0_MAGIC,
            found: magic,
        });
    }

    let title_id = read_u64_le(aci_slice, 0x10)?;
    let fah_offset = read_u32_le(aci_slice, 0x20)?;
    let fah_size = read_u32_le(aci_slice, 0x24)?;
    let sac_offset = read_u32_le(aci_slice, 0x28)?;
    let sac_size = read_u32_le(aci_slice, 0x2C)?;
    let kac_offset = read_u32_le(aci_slice, 0x30)?;
    let kac_size = read_u32_le(aci_slice, 0x34)?;

    let aci_limit = u64::try_from(aci_slice.len()).map_err(|_| LoaderError::Overflow)?;
    let _ = check_bounds(u64::from(fah_offset), u64::from(fah_size), aci_limit)?;
    let _ = check_bounds(u64::from(sac_offset), u64::from(sac_size), aci_limit)?;
    let _ = check_bounds(u64::from(kac_offset), u64::from(kac_size), aci_limit)?;

    if (kac_size & 0x3) != 0 {
        return Err(LoaderError::Misaligned {
            value: u64::from(kac_size),
            align: 4,
        });
    }

    let sac_off = usize::try_from(sac_offset).map_err(|_| LoaderError::Overflow)?;
    let sac_len = usize::try_from(sac_size).map_err(|_| LoaderError::Overflow)?;
    let sac_entries = parse_sac(slice_at(aci_slice, sac_off, sac_len)?)?;

    let kac_off = usize::try_from(kac_offset).map_err(|_| LoaderError::Overflow)?;
    let kac_len = usize::try_from(kac_size).map_err(|_| LoaderError::Overflow)?;
    let kac_bytes = slice_at(aci_slice, kac_off, kac_len)?;
    let (kac_descriptors, handle_table_size) = parse_kac(kac_bytes)?;

    Ok((
        AciHeader {
            title_id,
            fah_offset,
            fah_size,
            sac_offset,
            sac_size,
            kac_offset,
            kac_size,
        },
        sac_entries,
        kac_descriptors,
        handle_table_size,
    ))
}

fn parse_sac(sac_bytes: &[u8]) -> Result<Vec<SacEntry>, LoaderError> {
    let mut entries = Vec::new();
    let mut cursor: usize = 0;
    while cursor < sac_bytes.len() {
        let ctrl = *sac_bytes.get(cursor).ok_or(LoaderError::Truncated {
            needed: cursor.saturating_add(1),
            actual: sac_bytes.len(),
        })?;
        if (ctrl & 0x78) != 0 {
            return Err(LoaderError::InvalidField("SAC reserved control bits set"));
        }
        let is_server = (ctrl & 0x80) != 0;
        let name_len = usize::from(ctrl & 0x07).saturating_add(1);
        let name_start = cursor.checked_add(1).ok_or(LoaderError::Overflow)?;
        let name_slice = slice_at(sac_bytes, name_start, name_len)?;
        let name = std::str::from_utf8(name_slice)
            .map_err(|_| LoaderError::InvalidField("SAC service name invalid UTF-8"))?
            .to_owned();
        entries.push(SacEntry { is_server, name });
        cursor = name_start
            .checked_add(name_len)
            .ok_or(LoaderError::Overflow)?;
    }
    Ok(entries)
}

fn parse_kac(kac_bytes: &[u8]) -> Result<(Vec<u32>, u16), LoaderError> {
    let mut descriptors = Vec::new();
    let mut handle_table_size: Option<u16> = None;

    for &chunk in kac_bytes.as_chunks::<4>().0 {
        let desc = u32::from_le_bytes(chunk);
        descriptors.push(desc);

        if (desc & KAC_HANDLE_TABLE_MASK) == KAC_HANDLE_TABLE_ID {
            if (desc >> 26) != 0 {
                return Err(LoaderError::InvalidField(
                    "KAC HandleTable reserved bits set",
                ));
            }
            if handle_table_size.is_some() {
                return Err(LoaderError::InvalidField(
                    "duplicate KAC HandleTable descriptor",
                ));
            }
            let raw_size =
                u16::try_from((desc >> 16) & 0x3FF).map_err(|_| LoaderError::Overflow)?;
            let normalized = if raw_size == 0 {
                MAX_HANDLE_TABLE_SIZE
            } else {
                raw_size
            };
            handle_table_size = Some(normalized);
        }
    }

    // Per Horizon kernel ABI / Wave 1 [D8]: absent or 0 normalizes to 1024.
    Ok((
        descriptors,
        handle_table_size.unwrap_or(MAX_HANDLE_TABLE_SIZE),
    ))
}

fn parse_acid(acid_slice: &[u8]) -> Result<AcidHeader, LoaderError> {
    let acid_limit = u64::try_from(acid_slice.len()).map_err(|_| LoaderError::Overflow)?;
    let sw1_end = ACID_BODY_OFFSET_SWITCH1.saturating_add(ACID_HEADER_SIZE);
    let sw2_end = ACID_BODY_OFFSET_SWITCH2.saturating_add(ACID_HEADER_SIZE);

    let (layout, body_off) = if acid_slice.len() >= sw1_end
        && read_array::<4>(acid_slice, ACID_BODY_OFFSET_SWITCH1)? == ACID_MAGIC
    {
        (AcidLayout::Switch1, ACID_BODY_OFFSET_SWITCH1)
    } else if acid_slice.len() >= sw2_end
        && read_array::<4>(acid_slice, ACID_BODY_OFFSET_SWITCH2)? == ACID_MAGIC
    {
        (AcidLayout::Switch2Extended, ACID_BODY_OFFSET_SWITCH2)
    } else if acid_slice.len() < sw1_end {
        return Err(LoaderError::Truncated {
            needed: sw1_end,
            actual: acid_slice.len(),
        });
    } else {
        let found = read_array::<4>(acid_slice, ACID_BODY_OFFSET_SWITCH1)?;
        return Err(LoaderError::InvalidMagic {
            expected: ACID_MAGIC,
            found,
        });
    };

    let body = slice_at(acid_slice, body_off, ACID_HEADER_SIZE)?;
    let size = read_u32_le(body, 0x04)?;
    let flags = read_u32_le(body, 0x0C)?;
    let title_id_min = read_u64_le(body, 0x10)?;
    let title_id_max = read_u64_le(body, 0x18)?;
    if title_id_min > title_id_max {
        return Err(LoaderError::InvalidField(
            "ACID title_id_min > title_id_max",
        ));
    }
    let fac_offset = read_u32_le(body, 0x20)?;
    let fac_size = read_u32_le(body, 0x24)?;
    let sac_offset = read_u32_le(body, 0x28)?;
    let sac_size = read_u32_le(body, 0x2C)?;
    let kac_offset = read_u32_le(body, 0x30)?;
    let kac_size = read_u32_le(body, 0x34)?;

    let _ = check_bounds(u64::from(fac_offset), u64::from(fac_size), acid_limit)?;
    let _ = check_bounds(u64::from(sac_offset), u64::from(sac_size), acid_limit)?;
    let _ = check_bounds(u64::from(kac_offset), u64::from(kac_size), acid_limit)?;

    Ok(AcidHeader {
        layout,
        size,
        flags,
        title_id_min,
        title_id_max,
        fac_offset,
        fac_size,
        sac_offset,
        sac_size,
        kac_offset,
        kac_size,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ACI0_HEADER_SIZE, ACID_BODY_OFFSET_SWITCH1, ACID_BODY_OFFSET_SWITCH2, ACID_HEADER_SIZE,
        AcidLayout, NPDM_HEADER_SIZE, NpdmMetadata, SacEntry,
    };
    use crate::handle_table::MAX_HANDLE_TABLE_SIZE;
    use crate::loader::LoaderError;
    use crate::memory_types::AddressSpaceKind;

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off.saturating_add(4)].copy_from_slice(&val.to_le_bytes());
    }

    fn write_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off.saturating_add(8)].copy_from_slice(&val.to_le_bytes());
    }

    fn encode_sac(entries: &[(bool, &str)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(is_server, name) in entries {
            let len_m1 = u8::try_from(name.len().saturating_sub(1)).unwrap();
            let ctrl = (if is_server { 0x80 } else { 0 }) | len_m1;
            out.push(ctrl);
            out.extend_from_slice(name.as_bytes());
        }
        out
    }

    fn encode_kac_handle_table(size: u32) -> u32 {
        0x7FFF | ((size & 0x3FF) << 16)
    }

    fn build_synthetic_npdm(
        acid_body_offset: usize,
        kac_descs: &[u32],
        sac_entries: &[(bool, &str)],
        flags: u8,
        title_name: &str,
        title_id: u64,
    ) -> Vec<u8> {
        let sac_bytes = encode_sac(sac_entries);
        let mut kac_bytes = Vec::new();
        for &d in kac_descs {
            kac_bytes.extend_from_slice(&d.to_le_bytes());
        }

        let aci_offset = NPDM_HEADER_SIZE;
        let fah_offset = ACI0_HEADER_SIZE;
        let fah_size = 0x10;
        let sac_offset = fah_offset.saturating_add(fah_size);
        let kac_offset = sac_offset.saturating_add(sac_bytes.len()).saturating_add(3) & !3;
        let aci_len = kac_offset.saturating_add(kac_bytes.len());

        let acid_offset = aci_offset.saturating_add(aci_len).saturating_add(0xF) & !0xF;
        let signed_len = acid_body_offset
            .saturating_add(ACID_HEADER_SIZE)
            .saturating_add(0x20);
        let total = acid_offset.saturating_add(signed_len);

        let mut buf = vec![0u8; total];
        buf[0x00..0x04].copy_from_slice(b"META");
        buf[0x0C] = flags;
        buf[0x0E] = 44;
        buf[0x0F] = 0;
        write_u32(&mut buf, 0x14, 0x20_0000);
        write_u32(&mut buf, 0x18, 0);
        write_u32(&mut buf, 0x1C, 0x10_0000);
        let name_bytes = title_name.as_bytes();
        buf[0x20..0x20usize.saturating_add(name_bytes.len())].copy_from_slice(name_bytes);
        write_u32(&mut buf, 0x70, u32::try_from(aci_offset).unwrap());
        write_u32(&mut buf, 0x74, u32::try_from(aci_len).unwrap());
        write_u32(&mut buf, 0x78, u32::try_from(acid_offset).unwrap());
        write_u32(&mut buf, 0x7C, u32::try_from(signed_len).unwrap());

        buf[aci_offset..aci_offset.saturating_add(4)].copy_from_slice(b"ACI0");
        write_u64(&mut buf, aci_offset.saturating_add(0x10), title_id);
        write_u32(
            &mut buf,
            aci_offset.saturating_add(0x20),
            u32::try_from(fah_offset).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset.saturating_add(0x24),
            u32::try_from(fah_size).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset.saturating_add(0x28),
            u32::try_from(sac_offset).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset.saturating_add(0x2C),
            u32::try_from(sac_bytes.len()).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset.saturating_add(0x30),
            u32::try_from(kac_offset).unwrap(),
        );
        write_u32(
            &mut buf,
            aci_offset.saturating_add(0x34),
            u32::try_from(kac_bytes.len()).unwrap(),
        );
        let sac_abs = aci_offset.saturating_add(sac_offset);
        buf[sac_abs..sac_abs.saturating_add(sac_bytes.len())].copy_from_slice(&sac_bytes);
        let kac_abs = aci_offset.saturating_add(kac_offset);
        buf[kac_abs..kac_abs.saturating_add(kac_bytes.len())].copy_from_slice(&kac_bytes);

        let b = acid_offset.saturating_add(acid_body_offset);
        buf[b..b.saturating_add(4)].copy_from_slice(b"ACID");
        write_u32(
            &mut buf,
            b.saturating_add(0x04),
            u32::try_from(signed_len.saturating_sub(0x100)).unwrap(),
        );
        write_u32(&mut buf, b.saturating_add(0x0C), 0x1);
        write_u64(&mut buf, b.saturating_add(0x10), title_id & !0xFFFF);
        write_u64(&mut buf, b.saturating_add(0x18), title_id | 0xFFFF);
        let sec_base = acid_body_offset.saturating_add(ACID_HEADER_SIZE);
        write_u32(
            &mut buf,
            b.saturating_add(0x20),
            u32::try_from(sec_base).unwrap(),
        );
        write_u32(&mut buf, b.saturating_add(0x24), 0x10);
        write_u32(
            &mut buf,
            b.saturating_add(0x28),
            u32::try_from(sec_base.saturating_add(0x10)).unwrap(),
        );
        write_u32(&mut buf, b.saturating_add(0x2C), 0x08);
        write_u32(
            &mut buf,
            b.saturating_add(0x30),
            u32::try_from(sec_base.saturating_add(0x18)).unwrap(),
        );
        write_u32(&mut buf, b.saturating_add(0x34), 0x08);
        buf
    }

    #[test]
    fn parse_switch1_npdm_normalizes_zero_handle_table_size_to_1024_and_parses_sac() {
        // flags = bit0 (64-bit) | (3 << 1) (Bit64 39-bit) = 0x07
        let kac = [0x0300_43F7_u32, encode_kac_handle_table(0)];
        let sac = [(false, "sm:"), (false, "fsp-srv"), (true, "vi:u")];
        let raw = build_synthetic_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &kac,
            &sac,
            0x07,
            "nxdiag",
            0x0100_0000_0001_0000,
        );

        let meta = NpdmMetadata::parse(&raw).unwrap();
        assert!(meta.header.is_64_bit);
        assert_eq!(meta.header.address_space_kind, AddressSpaceKind::Bit64);
        assert_eq!(meta.header.main_thread_priority, 44);
        assert_eq!(meta.header.main_thread_core_number, 0);
        assert_eq!(meta.header.main_thread_stack_size, 0x10_0000);
        assert_eq!(meta.header.system_resource_size, 0x20_0000);
        assert_eq!(meta.header.title_name, "nxdiag");
        assert_eq!(meta.aci.title_id, 0x0100_0000_0001_0000);
        assert_eq!(meta.acid.layout, AcidLayout::Switch1);
        assert_eq!(meta.acid.flags, 1);
        assert_eq!(meta.handle_table_size, MAX_HANDLE_TABLE_SIZE); // 0 -> 1024 [D8]
        assert_eq!(meta.kac_descriptors, kac);
        assert_eq!(
            meta.sac_entries,
            vec![
                SacEntry {
                    is_server: false,
                    name: "sm:".to_owned(),
                },
                SacEntry {
                    is_server: false,
                    name: "fsp-srv".to_owned(),
                },
                SacEntry {
                    is_server: true,
                    name: "vi:u".to_owned(),
                },
            ]
        );
    }

    #[test]
    fn parse_switch2_extended_acid_300_and_explicit_or_absent_handle_table_size() {
        let kac_explicit = [encode_kac_handle_table(256)];
        let raw_sw2 = build_synthetic_npdm(
            ACID_BODY_OFFSET_SWITCH2,
            &kac_explicit,
            &[(false, "nvdrv")],
            0x07,
            "nx2app",
            0x0400_A3A0_1EE4_C000,
        );
        let meta_sw2 = NpdmMetadata::parse(&raw_sw2).unwrap();
        assert_eq!(meta_sw2.acid.layout, AcidLayout::Switch2Extended);
        assert_eq!(meta_sw2.aci.title_id, 0x0400_A3A0_1EE4_C000);
        assert_eq!(meta_sw2.handle_table_size, 256);

        // Absent HandleTable KAC descriptor also defaults to 1024.
        let raw_absent = build_synthetic_npdm(
            ACID_BODY_OFFSET_SWITCH2,
            &[0x0300_43F7_u32],
            &[],
            0x07,
            "noht",
            0x0400_0000_0000_1000,
        );
        let meta_absent = NpdmMetadata::parse(&raw_absent).unwrap();
        assert_eq!(meta_absent.handle_table_size, MAX_HANDLE_TABLE_SIZE);
        assert_eq!(meta_absent.sac_entries, Vec::new());
    }

    #[test]
    fn npdm_parser_rejects_malformed_meta_and_aci0() {
        assert_eq!(
            NpdmMetadata::parse(&[0u8; NPDM_HEADER_SIZE.saturating_sub(1)]),
            Err(LoaderError::Truncated {
                needed: NPDM_HEADER_SIZE,
                actual: NPDM_HEADER_SIZE.saturating_sub(1),
            })
        );

        let mut bad_meta = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        bad_meta[0..4].copy_from_slice(b"XXXX");
        assert_eq!(
            NpdmMetadata::parse(&bad_meta),
            Err(LoaderError::InvalidMagic {
                expected: *b"META",
                found: *b"XXXX",
            })
        );

        let bad_flags = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x09, "t", 1);
        assert!(matches!(
            NpdmMetadata::parse(&bad_flags),
            Err(LoaderError::InvalidField(_))
        ));

        let mut bad_utf8 = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        bad_utf8[0x20] = 0xFF;
        assert!(matches!(
            NpdmMetadata::parse(&bad_utf8),
            Err(LoaderError::InvalidField(_))
        ));

        let mut aci_overlap =
            build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        write_u32(&mut aci_overlap, 0x70, 0x40);
        assert!(matches!(
            NpdmMetadata::parse(&aci_overlap),
            Err(LoaderError::InvalidField(_))
        ));

        let mut aci_small = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        write_u32(&mut aci_small, 0x74, 0x20);
        assert_eq!(
            NpdmMetadata::parse(&aci_small),
            Err(LoaderError::Truncated {
                needed: ACI0_HEADER_SIZE,
                actual: 0x20,
            })
        );

        let mut bad_aci = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        bad_aci[NPDM_HEADER_SIZE..NPDM_HEADER_SIZE.saturating_add(4)].copy_from_slice(b"BAD!");
        assert_eq!(
            NpdmMetadata::parse(&bad_aci),
            Err(LoaderError::InvalidMagic {
                expected: *b"ACI0",
                found: *b"BAD!",
            })
        );

        // Exact META-only length (0x80) reaches ACI0 size check (not META truncation).
        let mut exact_meta = vec![0u8; NPDM_HEADER_SIZE];
        exact_meta[0..4].copy_from_slice(b"META");
        exact_meta[0x0C] = 0x00; // 32-bit flags (is_64_bit == false)
        write_u32(
            &mut exact_meta,
            0x70,
            u32::try_from(NPDM_HEADER_SIZE).unwrap(),
        );
        write_u32(&mut exact_meta, 0x74, 0);
        assert_eq!(
            NpdmMetadata::parse(&exact_meta),
            Err(LoaderError::Truncated {
                needed: ACI0_HEADER_SIZE,
                actual: 0,
            })
        );

        // ACID overlapping META header (< 0x80) is rejected.
        let mut signed_overlap =
            build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        write_u32(&mut signed_overlap, 0x78, 0x40);
        assert!(matches!(
            NpdmMetadata::parse(&signed_overlap),
            Err(LoaderError::InvalidField(_))
        ));
    }

    #[test]
    fn parse_npdm_exact_boundaries_32bit_flags_acid_at_meta_end_and_equal_title_range() {
        // Build an NPDM with ACID placed immediately at 0x80, ACI0 of exact 0x40 bytes after ACID,
        // 32-bit flags (bit 0 == 0), and title_id_min == title_id_max.
        let acid_offset = NPDM_HEADER_SIZE;
        let signed_len = ACID_BODY_OFFSET_SWITCH1.saturating_add(ACID_HEADER_SIZE);
        let aci_offset = acid_offset.saturating_add(signed_len);
        let aci_len = ACI0_HEADER_SIZE;
        let mut buf = vec![0u8; aci_offset.saturating_add(aci_len)];

        buf[0x00..0x04].copy_from_slice(b"META");
        buf[0x0C] = 0x00; // is_64_bit == false, Bit32
        write_u32(&mut buf, 0x70, u32::try_from(aci_offset).unwrap());
        write_u32(&mut buf, 0x74, u32::try_from(aci_len).unwrap());
        write_u32(&mut buf, 0x78, u32::try_from(acid_offset).unwrap());
        write_u32(&mut buf, 0x7C, u32::try_from(signed_len).unwrap());

        buf[aci_offset..aci_offset.saturating_add(4)].copy_from_slice(b"ACI0");
        write_u64(&mut buf, aci_offset.saturating_add(0x10), 0x1234);

        let body = acid_offset.saturating_add(ACID_BODY_OFFSET_SWITCH1);
        buf[body..body.saturating_add(4)].copy_from_slice(b"ACID");
        write_u64(&mut buf, body.saturating_add(0x10), 0x1234);
        write_u64(&mut buf, body.saturating_add(0x18), 0x1234);

        let meta = NpdmMetadata::parse(&buf).unwrap();
        assert!(!meta.header.is_64_bit);
        assert_eq!(meta.header.address_space_kind, AddressSpaceKind::Bit32);
        assert_eq!(meta.acid.layout, AcidLayout::Switch1);
        assert_eq!(meta.acid.title_id_min, 0x1234);
        assert_eq!(meta.acid.title_id_max, 0x1234);

        // Exact Switch 1 ACID length (0x240) with bad magic returns InvalidMagic (not Truncated).
        buf[body..body.saturating_add(4)].copy_from_slice(b"NOPE");
        assert_eq!(
            NpdmMetadata::parse(&buf),
            Err(LoaderError::InvalidMagic {
                expected: *b"ACID",
                found: *b"NOPE",
            })
        );
    }

    #[test]
    fn npdm_parser_rejects_malformed_sac_kac_and_acid() {
        let mut bad_kac_align =
            build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[0xFFFF_FFFF], &[], 0x07, "t", 1);
        write_u32(&mut bad_kac_align, NPDM_HEADER_SIZE.saturating_add(0x34), 3);
        assert_eq!(
            NpdmMetadata::parse(&bad_kac_align),
            Err(LoaderError::Misaligned { value: 3, align: 4 })
        );

        let bad_kac_res = build_synthetic_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &[encode_kac_handle_table(16) | (1 << 26)],
            &[],
            0x07,
            "t",
            1,
        );
        assert!(matches!(
            NpdmMetadata::parse(&bad_kac_res),
            Err(LoaderError::InvalidField(_))
        ));
        let dup_kac = build_synthetic_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &[encode_kac_handle_table(16), encode_kac_handle_table(32)],
            &[],
            0x07,
            "t",
            1,
        );
        assert!(matches!(
            NpdmMetadata::parse(&dup_kac),
            Err(LoaderError::InvalidField(_))
        ));

        let mut bad_sac = build_synthetic_npdm(
            ACID_BODY_OFFSET_SWITCH1,
            &[],
            &[(false, "sm:")],
            0x07,
            "t",
            1,
        );
        let sac_off = u32::from_le_bytes(
            bad_sac[NPDM_HEADER_SIZE.saturating_add(0x28)..NPDM_HEADER_SIZE.saturating_add(0x2C)]
                .try_into()
                .unwrap(),
        ) as usize;
        bad_sac[NPDM_HEADER_SIZE.saturating_add(sac_off)] |= 0x10;
        assert!(matches!(
            NpdmMetadata::parse(&bad_sac),
            Err(LoaderError::InvalidField(_))
        ));

        let mut bad_acid = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH2, &[], &[], 0x07, "t", 1);
        let acid_off = u32::from_le_bytes(bad_acid[0x78..0x7C].try_into().unwrap()) as usize;
        let bad_pos = acid_off.saturating_add(ACID_BODY_OFFSET_SWITCH2);
        bad_acid[bad_pos..bad_pos.saturating_add(4)].copy_from_slice(b"NOPE");
        assert!(matches!(
            NpdmMetadata::parse(&bad_acid),
            Err(LoaderError::InvalidMagic {
                expected: [b'A', b'C', b'I', b'D'],
                ..
            })
        ));

        let mut trunc_acid = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        write_u32(&mut trunc_acid, 0x7C, 0x100);
        assert_eq!(
            NpdmMetadata::parse(&trunc_acid),
            Err(LoaderError::Truncated {
                needed: ACID_BODY_OFFSET_SWITCH1.saturating_add(ACID_HEADER_SIZE),
                actual: 0x100,
            })
        );

        let mut bad_range = build_synthetic_npdm(ACID_BODY_OFFSET_SWITCH1, &[], &[], 0x07, "t", 1);
        let a_off = u32::from_le_bytes(bad_range[0x78..0x7C].try_into().unwrap()) as usize;
        let body = a_off.saturating_add(ACID_BODY_OFFSET_SWITCH1);
        write_u64(&mut bad_range, body.saturating_add(0x10), 0x200);
        write_u64(&mut bad_range, body.saturating_add(0x18), 0x100);
        assert!(matches!(
            NpdmMetadata::parse(&bad_range),
            Err(LoaderError::InvalidField(_))
        ));
    }
}
