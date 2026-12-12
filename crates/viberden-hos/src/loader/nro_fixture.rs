//! Pure Layer 1 synthetic `NRO0` + `MOD0` binary builder and AArch64 instruction encoder helpers.
//!
//! Gated behind `#[cfg(any(test, feature = "test-fixtures"))]` so integration tests across
//! `viberden-hos`, `viberden-cli`, and `viberden-cpu-dynarmic` share one deterministic builder
//! without polluting release binaries (`docs/tasks/fase1-r2-catalog-fixtures.md` §3).

use viberden_types::{GUEST_PAGE_MASK, GUEST_PAGE_SIZE};

use crate::loader::{LoaderError, MOD0_HEADER_SIZE, NRO_HEADER_SIZE};

/// Byte offset where the optional `MOD0` header is placed (`0x80`).
pub const SYNTHETIC_MOD0_OFFSET: u32 = 0x80;

/// Entry code offset when `MOD0` is included (`0x80 + 0x1C = 0x9C`).
pub const SYNTHETIC_ENTRY_OFFSET_WITH_MOD0: u32 = 0x9C;

/// Entry code offset when `MOD0` is omitted (`0x80`).
pub const SYNTHETIC_ENTRY_OFFSET_WITHOUT_MOD0: u32 = 0x80;

/// Specification for constructing a deterministic synthetic `NRO0` binary image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyntheticNroSpec<'a> {
    /// AArch64 instruction words placed starting at `entry_offset` inside `.text`.
    pub text_insns: &'a [u32],
    /// Optional read-only data bytes placed in `.rodata` (page-aligned when non-empty).
    pub rodata: &'a [u8],
    /// Optional initialized read-write data bytes placed in `.data` (page-aligned when non-empty).
    pub data: &'a [u8],
    /// Trailing zero-initialized `.bss` size in bytes (must be aligned to `GUEST_PAGE_SIZE`).
    pub bss_size: u32,
    /// When `true`, emits a valid `MOD0` header at `0x80` and starts `.text` code at `0x9C`.
    pub include_mod0: bool,
    /// Deterministic 32-byte module build identifier written at `0x40..0x60`.
    pub build_id: [u8; 32],
}

/// Computed segment offsets and sizes for a synthetic `NRO0` image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SyntheticNroLayout {
    /// Byte offset of the first instruction in `text_insns` (`0x9C` with `MOD0`, `0x80` without).
    pub entry_offset: u32,
    /// Page-aligned `.text` segment byte length.
    pub text_size: u32,
    /// File and virtual offset of `.rodata`.
    pub rodata_offset: u32,
    /// File and virtual offset of `.data`.
    pub data_offset: u32,
    /// Virtual offset of `.bss` (immediately after `.data`, or at `total_file_size` if `.data` is empty).
    pub bss_offset: u32,
    /// Total page-aligned byte length of the serialized `NRO0` image.
    pub total_file_size: u32,
}

/// Computes and validates the [`SyntheticNroLayout`] for `spec` without allocating.
pub fn compute_synthetic_nro_layout(
    spec: &SyntheticNroSpec<'_>,
) -> Result<SyntheticNroLayout, LoaderError> {
    if spec.text_insns.is_empty() {
        return Err(LoaderError::EmptySegment);
    }
    if (u64::from(spec.bss_size) & GUEST_PAGE_MASK) != 0 {
        return Err(LoaderError::Misaligned {
            value: u64::from(spec.bss_size),
            align: GUEST_PAGE_SIZE,
        });
    }

    let entry_offset = if spec.include_mod0 {
        SYNTHETIC_ENTRY_OFFSET_WITH_MOD0
    } else {
        SYNTHETIC_ENTRY_OFFSET_WITHOUT_MOD0
    };
    debug_assert_eq!(
        usize::try_from(SYNTHETIC_ENTRY_OFFSET_WITHOUT_MOD0),
        Ok(NRO_HEADER_SIZE)
    );
    debug_assert_eq!(
        usize::try_from(SYNTHETIC_ENTRY_OFFSET_WITH_MOD0),
        Ok(NRO_HEADER_SIZE.saturating_add(MOD0_HEADER_SIZE))
    );

    let insns_bytes_usize = spec
        .text_insns
        .len()
        .checked_mul(4)
        .ok_or(LoaderError::Overflow)?;
    let insns_bytes = u32::try_from(insns_bytes_usize).map_err(|_| LoaderError::Overflow)?;
    let text_raw_end = entry_offset
        .checked_add(insns_bytes)
        .ok_or(LoaderError::Overflow)?;
    let text_size = align_up_page_u32(text_raw_end)?;

    let rodata_offset = text_size;
    let rodata_size = if spec.rodata.is_empty() {
        0
    } else {
        let len_u32 = u32::try_from(spec.rodata.len()).map_err(|_| LoaderError::Overflow)?;
        align_up_page_u32(len_u32)?
    };

    let data_offset = rodata_offset
        .checked_add(rodata_size)
        .ok_or(LoaderError::Overflow)?;
    let data_size = if spec.data.is_empty() {
        0
    } else {
        let len_u32 = u32::try_from(spec.data.len()).map_err(|_| LoaderError::Overflow)?;
        align_up_page_u32(len_u32)?
    };

    let total_file_size = data_offset
        .checked_add(data_size)
        .ok_or(LoaderError::Overflow)?;
    let bss_offset = total_file_size;

    // Ensure virtual image span (`bss_offset + bss_size`) and `MOD0` relative offsets fit in `u32`.
    let _virtual_end = bss_offset
        .checked_add(spec.bss_size)
        .ok_or(LoaderError::Overflow)?;

    Ok(SyntheticNroLayout {
        entry_offset,
        text_size,
        rodata_offset,
        data_offset,
        bss_offset,
        total_file_size,
    })
}

/// Builds a valid, page-aligned `NRO0` (plus optional `MOD0`) binary image from `spec`.
pub fn build_synthetic_nro(
    spec: &SyntheticNroSpec<'_>,
) -> Result<(Vec<u8>, SyntheticNroLayout), LoaderError> {
    let layout = compute_synthetic_nro_layout(spec)?;
    let total_usize = usize::try_from(layout.total_file_size).map_err(|_| LoaderError::Overflow)?;
    let mut buf = vec![0_u8; total_usize];

    // 0x00..0x04: A64 branch to entry_offset (`B +0x9C` or `B +0x80`).
    let entry_words = i32::try_from(layout.entry_offset >> 2).map_err(|_| LoaderError::Overflow)?;
    write_u32_le(&mut buf, 0x00, enc_b(entry_words))?;

    // 0x04..0x08: MOD0 offset (0x80 when included, 0 when omitted).
    let mod_offset = if spec.include_mod0 {
        SYNTHETIC_MOD0_OFFSET
    } else {
        0
    };
    write_u32_le(&mut buf, 0x04, mod_offset)?;

    // 0x10..0x80: NRO0 header.
    write_bytes(&mut buf, 0x10, b"NRO0")?;
    write_u32_le(&mut buf, 0x18, layout.total_file_size)?;
    // .text (offset = 0, size = text_size)
    write_u32_le(&mut buf, 0x20, 0)?;
    write_u32_le(&mut buf, 0x24, layout.text_size)?;
    // .rodata
    let rodata_size = layout
        .data_offset
        .checked_sub(layout.rodata_offset)
        .ok_or(LoaderError::Overflow)?;
    write_u32_le(&mut buf, 0x28, layout.rodata_offset)?;
    write_u32_le(&mut buf, 0x2C, rodata_size)?;
    // .data
    let data_size = layout
        .total_file_size
        .checked_sub(layout.data_offset)
        .ok_or(LoaderError::Overflow)?;
    write_u32_le(&mut buf, 0x30, layout.data_offset)?;
    write_u32_le(&mut buf, 0x34, data_size)?;
    // .bss size
    write_u32_le(&mut buf, 0x38, spec.bss_size)?;
    // 32-byte build_id at 0x40..0x60
    write_bytes(&mut buf, 0x40, &spec.build_id)?;

    // Optional MOD0 header at 0x80..0x9C.
    if spec.include_mod0 {
        let mod_off_usize = usize::try_from(mod_offset).map_err(|_| LoaderError::Overflow)?;
        let bss_start_rel = layout
            .bss_offset
            .checked_sub(mod_offset)
            .ok_or(LoaderError::Overflow)?;
        let bss_end_rel = bss_start_rel
            .checked_add(spec.bss_size)
            .ok_or(LoaderError::Overflow)?;
        write_bytes(&mut buf, mod_off_usize, b"MOD0")?;
        write_u32_le(&mut buf, mod_off_usize.saturating_add(0x04), 0)?;
        write_u32_le(&mut buf, mod_off_usize.saturating_add(0x08), bss_start_rel)?;
        write_u32_le(&mut buf, mod_off_usize.saturating_add(0x0C), bss_end_rel)?;
        write_u32_le(&mut buf, mod_off_usize.saturating_add(0x10), 0)?;
        write_u32_le(&mut buf, mod_off_usize.saturating_add(0x14), 0)?;
        write_u32_le(&mut buf, mod_off_usize.saturating_add(0x18), bss_start_rel)?;
    }

    // Write A64 instructions starting at `entry_offset`.
    let mut cursor = usize::try_from(layout.entry_offset).map_err(|_| LoaderError::Overflow)?;
    for &insn in spec.text_insns {
        write_u32_le(&mut buf, cursor, insn)?;
        cursor = cursor.checked_add(4).ok_or(LoaderError::Overflow)?;
    }

    // Write optional .rodata and .data payloads (empty slices are no-ops).
    let ro_off = usize::try_from(layout.rodata_offset).map_err(|_| LoaderError::Overflow)?;
    write_bytes(&mut buf, ro_off, spec.rodata)?;
    let data_off = usize::try_from(layout.data_offset).map_err(|_| LoaderError::Overflow)?;
    write_bytes(&mut buf, data_off, spec.data)?;

    Ok((buf, layout))
}

/// Encodes 64-bit `MOVZ Xd, #imm16, LSL #(shift_hw * 16)`.
#[must_use]
pub const fn enc_movz(rd: u8, imm16: u16, shift_hw: u8) -> u32 {
    0xD280_0000 | (((shift_hw & 0x3) as u32) << 21) | ((imm16 as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `MOVK Xd, #imm16, LSL #(shift_hw * 16)`.
#[must_use]
pub const fn enc_movk(rd: u8, imm16: u16, shift_hw: u8) -> u32 {
    0xF280_0000 | (((shift_hw & 0x3) as u32) << 21) | ((imm16 as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes `ADR Xd, #imm21_bytes` (PC-relative byte offset).
#[must_use]
pub const fn enc_adr(rd: u8, imm21_bytes: i32) -> u32 {
    let imm = imm21_bytes.cast_unsigned() & 0x001F_FFFF;
    let immlo = imm & 0x3;
    let immhi = (imm >> 2) & 0x0007_FFFF;
    0x1000_0000 | (immlo << 29) | (immhi << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `ADD Xd, Xn, #imm12` (`sh = 0`).
#[must_use]
pub const fn enc_add_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0x9100_0000
        | (((imm12 & 0x0FFF) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `SUB Xd, Xn, #imm12` (`sh = 0`).
#[must_use]
pub const fn enc_sub_imm(rd: u8, rn: u8, imm12: u16) -> u32 {
    0xD100_0000
        | (((imm12 & 0x0FFF) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rd & 0x1F) as u32)
}

/// Encodes `SVC #imm16`.
#[must_use]
pub const fn enc_svc(imm16: u16) -> u32 {
    0xD400_0001 | ((imm16 as u32) << 5)
}

/// Encodes `BRK #imm16`.
#[must_use]
pub const fn enc_brk(imm16: u16) -> u32 {
    0xD420_0000 | ((imm16 as u32) << 5)
}

/// Encodes `NOP`.
#[must_use]
pub const fn enc_nop() -> u32 {
    0xD503_201F
}

/// Encodes `B #imm26_words` (PC-relative offset in 4-byte instruction words).
#[must_use]
pub const fn enc_b(imm26_words: i32) -> u32 {
    0x1400_0000 | (imm26_words.cast_unsigned() & 0x03FF_FFFF)
}

/// Encodes `BL #imm26_words` (PC-relative offset in 4-byte instruction words).
#[must_use]
pub const fn enc_bl(imm26_words: i32) -> u32 {
    0x9400_0000 | (imm26_words.cast_unsigned() & 0x03FF_FFFF)
}

/// Encodes `BLR Xn`.
#[must_use]
pub const fn enc_blr(rn: u8) -> u32 {
    0xD63F_0000 | (((rn & 0x1F) as u32) << 5)
}

/// Encodes `RET Xn` (use `rn = 30` for standard `RET`).
#[must_use]
pub const fn enc_ret(rn: u8) -> u32 {
    0xD65F_0000 | (((rn & 0x1F) as u32) << 5)
}

/// Encodes `LDR Xt, [Xn, #(imm12_scaled8 * 8)]` (unsigned offset).
#[must_use]
pub const fn enc_ldr_u64(rt: u8, rn: u8, imm12_scaled8: u16) -> u32 {
    0xF940_0000
        | (((imm12_scaled8 & 0x0FFF) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rt & 0x1F) as u32)
}

/// Encodes `STR Xt, [Xn, #(imm12_scaled8 * 8)]` (unsigned offset).
#[must_use]
pub const fn enc_str_u64(rt: u8, rn: u8, imm12_scaled8: u16) -> u32 {
    0xF900_0000
        | (((imm12_scaled8 & 0x0FFF) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rt & 0x1F) as u32)
}

/// Encodes `LDR Wt, [Xn, #(imm12_scaled4 * 4)]` (unsigned offset).
#[must_use]
pub const fn enc_ldr_u32(rt: u8, rn: u8, imm12_scaled4: u16) -> u32 {
    0xB940_0000
        | (((imm12_scaled4 & 0x0FFF) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rt & 0x1F) as u32)
}

/// Encodes `STR Wt, [Xn, #(imm12_scaled4 * 4)]` (unsigned offset).
#[must_use]
pub const fn enc_str_u32(rt: u8, rn: u8, imm12_scaled4: u16) -> u32 {
    0xB900_0000
        | (((imm12_scaled4 & 0x0FFF) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rt & 0x1F) as u32)
}

/// Encodes `LDAXR Wt, [Xn]` (32-bit load-acquire exclusive).
#[must_use]
pub const fn enc_ldaxr_u32(rt: u8, rn: u8) -> u32 {
    0x885F_FC00 | (((rn & 0x1F) as u32) << 5) | ((rt & 0x1F) as u32)
}

/// Encodes `STLXR Ws, Wt, [Xn]` (32-bit store-release exclusive).
#[must_use]
pub const fn enc_stlxr_u32(rs: u8, rt: u8, rn: u8) -> u32 {
    0x8800_FC00 | (((rs & 0x1F) as u32) << 16) | (((rn & 0x1F) as u32) << 5) | ((rt & 0x1F) as u32)
}

/// Encodes `CBZ Xt/Wt, #imm19_words` (PC-relative offset in 4-byte instruction words).
#[must_use]
pub const fn enc_cbz(rt: u8, imm19_words: i32, is_64bit: bool) -> u32 {
    let base: u32 = if is_64bit { 0xB400_0000 } else { 0x3400_0000 };
    base | ((imm19_words.cast_unsigned() & 0x0007_FFFF) << 5) | ((rt & 0x1F) as u32)
}

/// Encodes `CBNZ Xt/Wt, #imm19_words` (PC-relative offset in 4-byte instruction words).
#[must_use]
pub const fn enc_cbnz(rt: u8, imm19_words: i32, is_64bit: bool) -> u32 {
    let base: u32 = if is_64bit { 0xB500_0000 } else { 0x3500_0000 };
    base | ((imm19_words.cast_unsigned() & 0x0007_FFFF) << 5) | ((rt & 0x1F) as u32)
}

/// Encodes `MRS Xt, TPIDRRO_EL0`.
#[must_use]
pub const fn enc_mrs_tpidrro(rt: u8) -> u32 {
    0xD53B_D060 | ((rt & 0x1F) as u32)
}

/// Encodes `MRS Xt, CNTPCT_EL0`.
#[must_use]
pub const fn enc_mrs_cntpct(rt: u8) -> u32 {
    0xD53B_E020 | ((rt & 0x1F) as u32)
}

fn align_up_page_u32(value: u32) -> Result<u32, LoaderError> {
    let mask = u32::try_from(GUEST_PAGE_MASK).map_err(|_| LoaderError::Overflow)?;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(LoaderError::Overflow)
}

fn write_u32_le(buf: &mut [u8], offset: usize, value: u32) -> Result<(), LoaderError> {
    write_bytes(buf, offset, &value.to_le_bytes())
}

fn write_bytes(buf: &mut [u8], offset: usize, src: &[u8]) -> Result<(), LoaderError> {
    let end = offset.checked_add(src.len()).ok_or(LoaderError::Overflow)?;
    let dst = buf.get_mut(offset..end).ok_or(LoaderError::Overflow)?;
    dst.copy_from_slice(src);
    Ok(())
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{KernelZeroKind, MappingEpochClock};
    use viberden_types::{ByteLen, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr};

    use super::{
        SYNTHETIC_ENTRY_OFFSET_WITH_MOD0, SYNTHETIC_ENTRY_OFFSET_WITHOUT_MOD0,
        SYNTHETIC_MOD0_OFFSET, SyntheticNroSpec, build_synthetic_nro, compute_synthetic_nro_layout,
        enc_add_imm, enc_adr, enc_b, enc_bl, enc_blr, enc_brk, enc_cbnz, enc_cbz, enc_ldaxr_u32,
        enc_ldr_u32, enc_ldr_u64, enc_movk, enc_movz, enc_mrs_cntpct, enc_mrs_tpidrro, enc_nop,
        enc_ret, enc_stlxr_u32, enc_str_u32, enc_str_u64, enc_sub_imm, enc_svc,
    };
    use crate::loader::{LoaderError, NroImage, load_nro_into_page_table};
    use crate::memory_types::{AddressSpaceKind, MemoryPermission, MemoryState, RegionBounds};
    use crate::page_table::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_39, KPageTable, PageTableConfig,
        ZeroedPhysicalReceipt,
    };
    use crate::published_table::PublishedPageTable;

    fn make_page_table(code_start: u64, code_size: u64) -> (KPageTable, PublishedPageTable) {
        let clock = MappingEpochClock::new();
        let cfg = PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform: PlatformFacts::SWITCH1,
            dram_layout: DramLayout::Gb4,
            code_range: RegionBounds::new(GuestVAddr::new(code_start), ByteLen::new(code_size)),
            max_regions: DEFAULT_MAX_VM_REGIONS,
        };
        let pt = KPageTable::new(cfg, clock).unwrap();
        let published = PublishedPageTable::new(pt.epoch());
        (pt, published)
    }

    #[test]
    fn build_and_load_synthetic_nro_with_mod0_and_all_segments() {
        let insns = [enc_movz(0, 0x1234, 0), enc_svc(0x07), enc_brk(0)];
        let build_id = [0x5A_u8; 32];
        let spec = SyntheticNroSpec {
            text_insns: &insns,
            rodata: b"hello-rodata\0",
            data: &[0xDE, 0xAD, 0xBE, 0xEF],
            bss_size: 0x2000,
            include_mod0: true,
            build_id,
        };

        let (raw, layout) = build_synthetic_nro(&spec).unwrap();
        assert_eq!(layout.entry_offset, SYNTHETIC_ENTRY_OFFSET_WITH_MOD0);
        assert_eq!(layout.text_size, 0x1000);
        assert_eq!(layout.rodata_offset, 0x1000);
        assert_eq!(layout.data_offset, 0x2000);
        assert_eq!(layout.bss_offset, 0x3000);
        assert_eq!(layout.total_file_size, 0x3000);
        assert_eq!(raw.len(), 0x3000);

        // Verify branch at 0x00 is `B +0x9C` (0x1400_0027) and segment payloads are populated.
        assert_eq!(&raw[0x00..0x04], &0x1400_0027_u32.to_le_bytes());
        assert_eq!(&raw[0x1000..0x1000 + 13], b"hello-rodata\0");
        assert_eq!(&raw[0x2000..0x2004], &[0xDE, 0xAD, 0xBE, 0xEF]);

        let img = NroImage::parse(&raw).unwrap();
        assert_eq!(img.header.mod_offset, SYNTHETIC_MOD0_OFFSET);
        assert_eq!(img.header.build_id, build_id);
        let mod0 = img.mod0.unwrap();
        assert_eq!(mod0.bss_start_offset, 0x3000 - SYNTHETIC_MOD0_OFFSET);
        assert_eq!(
            mod0.bss_end_offset,
            (0x3000 - SYNTHETIC_MOD0_OFFSET) + 0x2000
        );

        let base_va = GuestVAddr::new(HOS_ASLR_START_39);
        let (mut pt, mut published) = make_page_table(base_va.get(), 0x1_0000);
        let mut phys_ram = vec![0xAA_u8; 0x1_0000];
        let mut next_pa: u64 = 0x1000;

        let res = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |len| {
                let pa = next_pa;
                next_pa = next_pa.saturating_add(len.get());
                Some(GuestPAddr::new(pa))
            },
            |paddr, len, zero_kind, file_slice, _bss_len| {
                assert_eq!(zero_kind, KernelZeroKind::ProcessImageBssZero);
                let start = usize::try_from(paddr.get()).unwrap();
                let end = start.saturating_add(usize::try_from(len.get()).unwrap());
                phys_ram[start..end].fill(0);
                phys_ram[start..start.saturating_add(file_slice.len())].copy_from_slice(file_slice);
                Ok(ZeroedPhysicalReceipt {
                    paddr,
                    len,
                    kind: zero_kind,
                })
            },
        )
        .unwrap();

        assert_eq!(res.plan.total_size, ByteLen::new(0x5000));
        assert_eq!(res.plan.segments.len(), 3);
        let (text_info, _) = pt.query_memory(base_va);
        assert_eq!(text_info.state(), Some(MemoryState::Code));
        assert_eq!(text_info.permission, MemoryPermission::READ_EXECUTE);
        let (ro_info, _) = pt.query_memory(GuestVAddr::new(base_va.get() + 0x1000));
        assert_eq!(ro_info.state(), Some(MemoryState::Code));
        assert_eq!(ro_info.permission, MemoryPermission::READ);
        let (data_info, _) = pt.query_memory(GuestVAddr::new(base_va.get() + 0x2000));
        assert_eq!(data_info.state(), Some(MemoryState::CodeData));
        assert_eq!(data_info.permission, MemoryPermission::READ_WRITE);
        assert_eq!(data_info.size, ByteLen::new(0x3000));
    }

    #[test]
    fn build_and_load_synthetic_nro_without_mod0_and_bss_without_data() {
        let insns = [enc_nop(), enc_svc(0x07)];
        let spec = SyntheticNroSpec {
            text_insns: &insns,
            rodata: &[],
            data: &[],
            bss_size: 0x1000,
            include_mod0: false,
            build_id: [0x11_u8; 32],
        };

        let (raw, layout) = build_synthetic_nro(&spec).unwrap();
        assert_eq!(layout.entry_offset, SYNTHETIC_ENTRY_OFFSET_WITHOUT_MOD0);
        assert_eq!(layout.text_size, 0x1000);
        assert_eq!(layout.rodata_offset, 0x1000);
        assert_eq!(layout.data_offset, 0x1000);
        assert_eq!(layout.bss_offset, 0x1000);
        assert_eq!(layout.total_file_size, 0x1000);

        // Verify branch at 0x00 is `B +0x80` (0x1400_0020).
        assert_eq!(&raw[0x00..0x04], &0x1400_0020_u32.to_le_bytes());

        let img = NroImage::parse(&raw).unwrap();
        assert_eq!(img.mod0, None);
        assert_eq!(img.header.ro.size, 0);
        assert_eq!(img.header.data.size, 0);
        assert_eq!(img.header.bss_size, 0x1000);

        let base_va = GuestVAddr::new(HOS_ASLR_START_39);
        let (mut pt, mut published) = make_page_table(base_va.get(), 0x1_0000);
        let mut next_pa: u64 = 0x1000;
        let res = load_nro_into_page_table(
            &mut pt,
            &mut published,
            &img,
            &raw,
            base_va,
            |len| {
                let pa = next_pa;
                next_pa = next_pa.saturating_add(len.get());
                Some(GuestPAddr::new(pa))
            },
            |paddr, len, zero_kind, file_slice, bss_len| {
                if bss_len.get() > 0 {
                    assert_eq!(file_slice, &[] as &[u8]);
                    assert_eq!(bss_len, ByteLen::new(0x1000));
                }
                Ok(ZeroedPhysicalReceipt {
                    paddr,
                    len,
                    kind: zero_kind,
                })
            },
        )
        .unwrap();

        assert_eq!(res.plan.segments.len(), 2);
        assert_eq!(res.plan.total_size, ByteLen::new(0x2000));
        let (bss_info, _) = pt.query_memory(GuestVAddr::new(base_va.get() + 0x1000));
        assert_eq!(bss_info.state(), Some(MemoryState::CodeData));
        assert_eq!(bss_info.permission, MemoryPermission::READ_WRITE);
        assert_eq!(bss_info.size, ByteLen::new(0x1000));
    }

    #[test]
    fn negative_guards_reject_empty_text_misaligned_bss_and_overflow() {
        let empty = SyntheticNroSpec {
            text_insns: &[],
            rodata: &[],
            data: &[],
            bss_size: 0,
            include_mod0: true,
            build_id: [0; 32],
        };
        assert_eq!(
            compute_synthetic_nro_layout(&empty),
            Err(LoaderError::EmptySegment)
        );
        assert_eq!(build_synthetic_nro(&empty), Err(LoaderError::EmptySegment));

        let insns = [enc_svc(0x07)];
        let misaligned = SyntheticNroSpec {
            text_insns: &insns,
            rodata: &[],
            data: &[],
            bss_size: 0x123,
            include_mod0: true,
            build_id: [0; 32],
        };
        assert_eq!(
            compute_synthetic_nro_layout(&misaligned),
            Err(LoaderError::Misaligned {
                value: 0x123,
                align: GUEST_PAGE_SIZE,
            })
        );

        let overflowing_bss = SyntheticNroSpec {
            text_insns: &insns,
            rodata: &[],
            data: &[],
            bss_size: 0xFFFF_F000,
            include_mod0: true,
            build_id: [0; 32],
        };
        assert_eq!(
            compute_synthetic_nro_layout(&overflowing_bss),
            Err(LoaderError::Overflow)
        );
    }

    #[test]
    fn a64_instruction_encoders_match_architectural_bit_patterns() {
        assert_eq!(enc_movz(1, 0x1234, 0), 0xD282_4681);
        assert_eq!(enc_movz(1, 0x1234, 1), 0xD2A2_4681);
        assert_eq!(enc_movk(1, 0xABCD, 1), 0xF2B5_79A1);
        assert_eq!(enc_adr(0, 0x10), 0x1000_0080);
        assert_eq!(enc_adr(0, 5), 0x3000_0020);
        assert_eq!(enc_adr(0, -4), 0x10FF_FFE0);
        assert_eq!(enc_add_imm(2, 3, 0x10), 0x9100_4062);
        assert_eq!(enc_sub_imm(2, 3, 0x10), 0xD100_4062);
        assert_eq!(enc_svc(0x07), 0xD400_00E1);
        assert_eq!(enc_brk(0), 0xD420_0000);
        assert_eq!(enc_brk(0x1234), 0xD422_4680);
        assert_eq!(enc_nop(), 0xD503_201F);
        assert_eq!(enc_b(0x27), 0x1400_0027);
        assert_eq!(enc_b(-1), 0x17FF_FFFF);
        assert_eq!(enc_bl(4), 0x9400_0004);
        assert_eq!(enc_blr(8), 0xD63F_0100);
        assert_eq!(enc_ret(30), 0xD65F_03C0);
        assert_eq!(enc_ldr_u64(0, 1, 2), 0xF940_0820);
        assert_eq!(enc_str_u64(0, 1, 2), 0xF900_0820);
        assert_eq!(enc_ldr_u32(4, 5, 3), 0xB940_0CA4);
        assert_eq!(enc_str_u32(4, 5, 3), 0xB900_0CA4);
        assert_eq!(enc_ldaxr_u32(0, 1), 0x885F_FC20);
        assert_eq!(enc_stlxr_u32(2, 0, 1), 0x8802_FC20);
        assert_eq!(enc_cbz(0, 2, true), 0xB400_0040);
        assert_eq!(enc_cbz(0, 2, false), 0x3400_0040);
        assert_eq!(enc_cbnz(3, -1, true), 0xB5FF_FFE3);
        assert_eq!(enc_cbnz(3, -1, false), 0x35FF_FFE3);
        assert_eq!(enc_mrs_tpidrro(0), 0xD53B_D060);
        assert_eq!(enc_mrs_cntpct(1), 0xD53B_E021);
    }
}
