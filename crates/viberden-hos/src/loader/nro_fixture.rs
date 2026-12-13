//! Pure Layer 1 synthetic `NRO0` + `MOD0` binary builder and AArch64 instruction encoder helpers.
//!
//! Gated behind `#[cfg(any(test, feature = "test-fixtures"))]` so integration tests across
//! `viberden-hos`, `viberden-cli`, and `viberden-cpu-dynarmic` share one deterministic builder
//! without polluting release binaries (`docs/tasks/fase1-r2-catalog-fixtures.md` §3).

use viberden_types::{GUEST_PAGE_MASK, GUEST_PAGE_SIZE};

use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
use crate::ipc::wire::{BufferCFlags, CMIF_IN_MAGIC, CommandHeader, CommandType};
use crate::loader::{LoaderError, MOD0_HEADER_SIZE, NRO_HEADER_SIZE};
use crate::services::sd_fs::{FS_MAX_PATH, SdOpenMode};
use crate::svc::{InfoType, SvcId};

/// Byte offset where the optional `MOD0` header is placed (`0x80`).
pub const SYNTHETIC_MOD0_OFFSET: u32 = 0x80;

/// Entry code offset when `MOD0` is included (`0x80 + 0x1C = 0x9C`).
pub const SYNTHETIC_ENTRY_OFFSET_WITH_MOD0: u32 = 0x9C;

/// Entry code offset when `MOD0` is omitted (`0x80`).
pub const SYNTHETIC_ENTRY_OFFSET_WITHOUT_MOD0: u32 = 0x80;

/// Deterministic debug string emitted by [`micro_nro_sysinfo_debug`].
pub const MICRO_NRO_SYSINFO_DEBUG_MSG: &str = "ok";

/// Deterministic SD card path written by [`micro_nro_nxdiag_sd_export`].
pub const MICRO_NRO_NXDIAG_REPORT_PATH: &str = "/nxdiag/report.json";

/// Deterministic parent directory created by [`micro_nro_nxdiag_sd_export`] on an empty SD card.
pub const MICRO_NRO_NXDIAG_REPORT_DIR: &str = "/nxdiag";

/// Exact byte payload written to [`MICRO_NRO_NXDIAG_REPORT_PATH`] by [`micro_nro_nxdiag_sd_export`].
pub const MICRO_NRO_NXDIAG_REPORT_BYTES: &[u8] =
    b"{\"fixture\":\"micro_nro_nxdiag_sd_export\",\"status\":\"ok\"}\n";

/// Number of mutex-protected increments performed by each thread in [`micro_nro_multithread_mutex`].
pub const MICRO_NRO_MUTEX_ITERATIONS: u32 = 16;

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

/// Encodes 64-bit `MOV Xd, Xm` (`ORR Xd, XZR, Xm`).
#[must_use]
pub const fn enc_mov_reg(rd: u8, rm: u8) -> u32 {
    0xAA00_03E0 | (((rm & 0x1F) as u32) << 16) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `MOVN Xd, #imm16, LSL #(shift_hw * 16)`.
#[must_use]
pub const fn enc_movn(rd: u8, imm16: u16, shift_hw: u8) -> u32 {
    0x9280_0000 | (((shift_hw & 0x3) as u32) << 21) | ((imm16 as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `ORR Xd, Xn, Xm, LSL #lsl`.
#[must_use]
pub const fn enc_orr_x_lsl(rd: u8, rn: u8, rm: u8, lsl: u8) -> u32 {
    0xAA00_0000
        | (((rm & 0x1F) as u32) << 16)
        | (((lsl & 0x3F) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `UBFM Xd, Xn, #rotate, #mask_end` (used for `UBFX`/`LSR`).
#[must_use]
pub const fn enc_ubfm_x(rd: u8, rn: u8, rotate: u8, mask_end: u8) -> u32 {
    0xD340_0000
        | (((rotate & 0x3F) as u32) << 16)
        | (((mask_end & 0x3F) as u32) << 10)
        | (((rn & 0x1F) as u32) << 5)
        | ((rd & 0x1F) as u32)
}

/// Encodes 32-bit `EOR Wd, Wn, Wm`.
#[must_use]
pub const fn enc_eor_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x4A00_0000 | (((rm & 0x1F) as u32) << 16) | (((rn & 0x1F) as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 32-bit `BIC Wd, Wn, Wm`.
#[must_use]
pub const fn enc_bic_w(rd: u8, rn: u8, rm: u8) -> u32 {
    0x0A20_0000 | (((rm & 0x1F) as u32) << 16) | (((rn & 0x1F) as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `ADD Xd, Xn, Xm` (shifted register, shift=0).
#[must_use]
pub const fn enc_add_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8B00_0000 | (((rm & 0x1F) as u32) << 16) | (((rn & 0x1F) as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `SUB Xd, Xn, Xm` (shifted register, shift=0).
#[must_use]
pub const fn enc_sub_reg(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCB00_0000 | (((rm & 0x1F) as u32) << 16) | (((rn & 0x1F) as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `BIC Xd, Xn, Xm` (`Xd = Xn & !Xm`).
#[must_use]
pub const fn enc_bic_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0x8A20_0000 | (((rm & 0x1F) as u32) << 16) | (((rn & 0x1F) as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Encodes 64-bit `EOR Xd, Xn, Xm`.
#[must_use]
pub const fn enc_eor_x(rd: u8, rn: u8, rm: u8) -> u32 {
    0xCA00_0000 | (((rm & 0x1F) as u32) << 16) | (((rn & 0x1F) as u32) << 5) | ((rd & 0x1F) as u32)
}

/// Builds a deterministic E2E micro-NRO that exercises `svcGetInfo`, `svcQueryMemory`,
/// `svcGetSystemTick`, and `svcOutputDebugString("ok")` before returning cleanly via `RET`
/// into the `hbloader` exit trampoline (`svcExitProcess`).
///
/// `.bss` layout (offset `0x3000`):
/// - `+0x00`: `TotalMemorySize` (`u64`)
/// - `+0x08`: `svcGetSystemTick` (`u64`)
/// - `+0x10..+0x38`: `MemoryInfo` (`40` bytes) for `.text` base VA
pub fn micro_nro_sysinfo_debug() -> Result<Vec<u8>, LoaderError> {
    const RODATA_OFFSET: u32 = 0x1000;
    const BSS_OFFSET: u32 = 0x3000;
    const DATA_SENTINEL: [u8; 8] = [0x56, 0x42, 0x44, 0x4E, 0x01, 0x00, 0x00, 0x00];

    let mut rodata = Vec::with_capacity(MICRO_NRO_SYSINFO_DEBUG_MSG.len().saturating_add(1));
    rodata.extend_from_slice(MICRO_NRO_SYSINFO_DEBUG_MSG.as_bytes());
    rodata.push(0);

    let entry = SYNTHETIC_ENTRY_OFFSET_WITH_MOD0;
    let mut insns = Vec::with_capacity(32);

    // X19 = .bss base VA, X20 = .text base VA (0x0000).
    emit_adr_to_offset(&mut insns, entry, 19, BSS_OFFSET)?;
    emit_adr_to_offset(&mut insns, entry, 20, 0)?;

    // svcGetInfo(TotalMemorySize = 6, CURRENT_PROCESS = 0xFFFF_8001, sub_id = 0)
    insns.push(enc_movz(1, u16::from(InfoType::TotalMemorySize as u8), 0));
    emit_mov_u32(&mut insns, 2, PSEUDO_HANDLE_CURRENT_PROCESS);
    insns.push(enc_movz(3, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::GetInfo as u8)));
    emit_check_w0_zero(&mut insns, 1);
    insns.push(enc_str_u64(1, 19, 0));

    // svcQueryMemory(out_info_ptr = bss + 0x10, page_info = unused, addr = .text base)
    insns.push(enc_add_imm(0, 19, 0x10));
    insns.push(enc_mov_reg(2, 20));
    insns.push(enc_svc(u16::from(SvcId::QueryMemory as u8)));
    emit_check_w0_zero(&mut insns, 2);

    // svcGetSystemTick() -> X0, stored at [bss + 0x08]
    insns.push(enc_svc(u16::from(SvcId::GetSystemTick as u8)));
    insns.push(enc_str_u64(0, 19, 1));

    // svcOutputDebugString("ok", 2)
    emit_adr_to_offset(&mut insns, entry, 0, RODATA_OFFSET)?;
    let msg_len =
        u16::try_from(MICRO_NRO_SYSINFO_DEBUG_MSG.len()).map_err(|_| LoaderError::Overflow)?;
    insns.push(enc_movz(1, msg_len, 0));
    insns.push(enc_svc(u16::from(SvcId::OutputDebugString as u8)));
    emit_check_w0_zero(&mut insns, 3);

    // Return via hbloader exit trampoline (X30 was preserved).
    insns.push(enc_ret(30));

    let spec = SyntheticNroSpec {
        text_insns: &insns,
        rodata: &rodata,
        data: &DATA_SENTINEL,
        bss_size: 0x1000,
        include_mod0: true,
        build_id: [0xA1_u8; 32],
    };
    let (raw, layout) = build_synthetic_nro(&spec)?;
    if layout.rodata_offset != RODATA_OFFSET || layout.bss_offset != BSS_OFFSET {
        return Err(LoaderError::InvalidField(
            "micro_nro_sysinfo_debug layout mismatch",
        ));
    }
    Ok(raw)
}

/// Builds a deterministic E2E micro-NRO modeling the `nxdiag export` SD card pipeline starting
/// from a 100% empty SD card:
/// `svcConnectToNamedPort("sm:")` → `sm::Initialize` → `sm::GetService("fsp-srv")` →
/// `fsp-srv::SetCurrentProcess` → `OpenSdCardFileSystem` → `IFileSystem::CreateDirectory("/nxdiag")`
/// → `CreateFile("/nxdiag/report.json", len)` → `OpenFile(..., Write | AllowAppend)` →
/// `IFile::Write(0, payload, flush = true)` → `IFile::Flush` → `svcCloseHandle` on all 4 handles
/// → `RET` (`svcExitProcess`).
pub fn micro_nro_nxdiag_sd_export() -> Result<Vec<u8>, LoaderError> {
    const RODATA_OFFSET: u32 = 0x1000;
    const BSS_OFFSET: u32 = 0x3000;
    const OFF_SM_PORT: u16 = 0x000;
    const OFF_DIR_PATH: u16 = 0x010;
    const OFF_FILE_PATH: u16 = 0x320;
    const OFF_PAYLOAD: u16 = 0x630;
    const DATA_SENTINEL: [u8; 8] = [0x56, 0x42, 0x44, 0x4E, 0x02, 0x00, 0x00, 0x00];

    let payload_len_u32 =
        u32::try_from(MICRO_NRO_NXDIAG_REPORT_BYTES.len()).map_err(|_| LoaderError::Overflow)?;
    let rodata_len = usize::from(OFF_PAYLOAD)
        .checked_add(MICRO_NRO_NXDIAG_REPORT_BYTES.len())
        .ok_or(LoaderError::Overflow)?;
    let mut rodata = vec![0_u8; rodata_len];
    write_bytes(&mut rodata, usize::from(OFF_SM_PORT), b"sm:\0")?;
    write_bytes(
        &mut rodata,
        usize::from(OFF_DIR_PATH),
        MICRO_NRO_NXDIAG_REPORT_DIR.as_bytes(),
    )?;
    write_bytes(
        &mut rodata,
        usize::from(OFF_FILE_PATH),
        MICRO_NRO_NXDIAG_REPORT_PATH.as_bytes(),
    )?;
    write_bytes(
        &mut rodata,
        usize::from(OFF_PAYLOAD),
        MICRO_NRO_NXDIAG_REPORT_BYTES,
    )?;

    let fs_path_size = u16::try_from(FS_MAX_PATH).map_err(|_| LoaderError::Overflow)?;
    let entry = SYNTHETIC_ENTRY_OFFSET_WITH_MOD0;
    let mut insns = Vec::with_capacity(220);

    // X19 = TLS IPC buffer VA, X24 = .rodata base VA.
    insns.push(enc_mrs_tpidrro(19));
    emit_adr_to_offset(&mut insns, entry, 24, RODATA_OFFSET)?;

    emit_nxdiag_open_sd_fs(&mut insns);
    emit_nxdiag_write_and_close(
        &mut insns,
        OFF_DIR_PATH,
        OFF_FILE_PATH,
        OFF_PAYLOAD,
        fs_path_size,
        payload_len_u32,
    );
    insns.push(enc_ret(30));

    let spec = SyntheticNroSpec {
        text_insns: &insns,
        rodata: &rodata,
        data: &DATA_SENTINEL,
        bss_size: 0x1000,
        include_mod0: true,
        build_id: [0xB2_u8; 32],
    };
    let (raw, layout) = build_synthetic_nro(&spec)?;
    if layout.rodata_offset != RODATA_OFFSET || layout.bss_offset != BSS_OFFSET {
        return Err(LoaderError::InvalidField(
            "micro_nro_nxdiag_sd_export layout mismatch",
        ));
    }
    Ok(raw)
}

fn emit_nxdiag_open_sd_fs(insns: &mut Vec<u32>) {
    // 1. svcConnectToNamedPort("sm:") -> X20 = sm_handle
    insns.push(enc_mov_reg(1, 24));
    insns.push(enc_svc(u16::from(SvcId::ConnectToNamedPort as u8)));
    emit_check_w0_zero(insns, 1);
    insns.push(enc_mov_reg(20, 1));
    emit_check_reg_nonzero(insns, 20, 2);

    // 2. sm::Initialize (cmd 0, send_pid = true): handle desc at words 2..5, SFCI at words 8..12.
    emit_cmif_hdr(insns, 19, 0, 0, 10, true, 0);
    emit_store_u32_imm(insns, 19, 2, 1, 0);
    emit_store_u32_imm(insns, 19, 3, 0, 0);
    emit_store_u32_imm(insns, 19, 4, 0, 0);
    emit_cmif_in_header(insns, 19, 8, 0, 0);
    emit_store_u32_imm(insns, 19, 12, 0, 0);
    emit_store_u32_imm(insns, 19, 13, 0, 0);
    emit_send_sync_and_check(insns, 19, 20, 3, 4);

    // 3. sm::GetService("fsp-srv") (cmd 1) -> X21 = fsp_handle (move_handles[0] at word 3 / 0x0C).
    emit_cmif_hdr(insns, 19, 0, 0, 10, false, 0);
    emit_cmif_in_header(insns, 19, 4, 1, 0);
    emit_store_u32_imm(insns, 19, 8, u32::from_le_bytes(*b"fsp-"), 0);
    emit_store_u32_imm(insns, 19, 9, u32::from_le_bytes(*b"srv\0"), 0);
    emit_send_sync_and_check(insns, 19, 20, 5, 6);
    insns.push(enc_ldr_u32(21, 19, 3));
    emit_check_reg_nonzero(insns, 21, 7);

    // 4. fsp-srv::SetCurrentProcess (cmd 1, send_pid = true).
    emit_cmif_hdr(insns, 19, 0, 0, 10, true, 0);
    emit_store_u32_imm(insns, 19, 2, 1, 0);
    emit_store_u32_imm(insns, 19, 3, 0, 0);
    emit_store_u32_imm(insns, 19, 4, 0, 0);
    emit_cmif_in_header(insns, 19, 8, 1, 0);
    emit_store_u32_imm(insns, 19, 12, 0, 0);
    emit_store_u32_imm(insns, 19, 13, 0, 0);
    emit_send_sync_and_check(insns, 19, 21, 8, 9);

    // 5. fsp-srv::OpenSdCardFileSystem (cmd 18) -> X22 = fs_handle (move_handles[0] at word 3).
    emit_cmif_hdr(insns, 19, 0, 0, 8, false, 0);
    emit_cmif_in_header(insns, 19, 4, 18, 0);
    emit_send_sync_and_check(insns, 19, 21, 10, 11);
    insns.push(enc_ldr_u32(22, 19, 3));
    emit_check_reg_nonzero(insns, 22, 12);
}

fn emit_nxdiag_write_and_close(
    insns: &mut Vec<u32>,
    off_dir_path: u16,
    off_file_path: u16,
    off_payload: u16,
    fs_path_size: u16,
    payload_len_u32: u32,
) {
    // 6. IFileSystem::CreateDirectory("/nxdiag") (cmd 2, 1 Buffer X).
    emit_cmif_hdr(insns, 19, 1, 0, 8, false, 0);
    insns.push(enc_add_imm(0, 24, off_dir_path));
    emit_write_buf_x(insns, 19, 2, 0, fs_path_size, 1, 2);
    emit_cmif_in_header(insns, 19, 4, 2, 0);
    emit_send_sync_and_check(insns, 19, 22, 13, 14);

    // 7. IFileSystem::CreateFile("/nxdiag/report.json", payload.len()) (cmd 0, 1 Buffer X).
    // Raw payload: [option: u32 = 0, pad: u32 = 0, size: i64 = payload.len()].
    emit_cmif_hdr(insns, 19, 1, 0, 12, false, 0);
    insns.push(enc_add_imm(0, 24, off_file_path));
    emit_write_buf_x(insns, 19, 2, 0, fs_path_size, 1, 2);
    emit_cmif_in_header(insns, 19, 4, 0, 0);
    emit_store_u32_imm(insns, 19, 8, 0, 0);
    emit_store_u32_imm(insns, 19, 9, 0, 0);
    emit_store_u32_imm(insns, 19, 10, payload_len_u32, 0);
    emit_store_u32_imm(insns, 19, 11, 0, 0);
    emit_send_sync_and_check(insns, 19, 22, 15, 16);

    // 8. IFileSystem::OpenFile("/nxdiag/report.json", Write | AllowAppend) (cmd 8, 1 Buffer X) -> X23.
    emit_cmif_hdr(insns, 19, 1, 0, 9, false, 0);
    insns.push(enc_add_imm(0, 24, off_file_path));
    emit_write_buf_x(insns, 19, 2, 0, fs_path_size, 1, 2);
    emit_cmif_in_header(insns, 19, 4, 8, 0);
    emit_store_u32_imm(
        insns,
        19,
        8,
        SdOpenMode::WRITE | SdOpenMode::ALLOW_APPEND,
        0,
    );
    emit_send_sync_and_check(insns, 19, 22, 17, 18);
    insns.push(enc_ldr_u32(23, 19, 3));
    emit_check_reg_nonzero(insns, 23, 19);

    // 9. IFile::Write(offset = 0, payload, flush = true) (cmd 1, 1 Buffer A).
    // Buffer A occupies words 2..5, so aligned SFCI starts at word 8 (0x20), raw_in at words 12..18.
    emit_cmif_hdr(insns, 19, 0, 1, 14, false, 0);
    insns.push(enc_add_imm(0, 24, off_payload));
    emit_write_buf_a(insns, 19, 2, 0, payload_len_u32, 1, 2);
    emit_cmif_in_header(insns, 19, 8, 1, 0);
    emit_store_u32_imm(insns, 19, 12, 1, 0);
    emit_store_u32_imm(insns, 19, 13, 0, 0);
    emit_store_u32_imm(insns, 19, 14, 0, 0);
    emit_store_u32_imm(insns, 19, 15, 0, 0);
    emit_store_u32_imm(insns, 19, 16, payload_len_u32, 0);
    emit_store_u32_imm(insns, 19, 17, 0, 0);
    emit_send_sync_and_check(insns, 19, 23, 20, 21);

    // 10. IFile::Flush (cmd 2).
    emit_cmif_hdr(insns, 19, 0, 0, 8, false, 0);
    emit_cmif_in_header(insns, 19, 4, 2, 0);
    emit_send_sync_and_check(insns, 19, 23, 22, 23);

    // 11. Close all opened handles in reverse order so open_files == 0 at process exit.
    for (handle_reg, brk_code) in [(23_u8, 24_u16), (22, 25), (21, 26), (20, 27)] {
        insns.push(enc_mov_reg(0, handle_reg));
        insns.push(enc_svc(u16::from(SvcId::CloseHandle as u8)));
        emit_check_w0_zero(insns, brk_code);
    }
}

/// Builds a deterministic E2E micro-NRO that spawns a worker thread (`svcCreateThread` +
/// `svcStartThread`), contends on a user-space mutex in `.bss` using `LDAXR`/`STLXR` +
/// `svcArbitrateLock`/`svcArbitrateUnlock` for [`MICRO_NRO_MUTEX_ITERATIONS`] increments per
/// thread, joins the worker via `svcWaitSynchronization`, verifies `counter == 2 * N`, closes
/// the worker handle, and returns cleanly via `RET` (`svcExitProcess`).
pub fn micro_nro_multithread_mutex() -> Result<Vec<u8>, LoaderError> {
    const RODATA_OFFSET: u32 = 0x1000;
    const BSS_OFFSET: u32 = 0x3000;
    const WORKER_STACK_TOP_OFFSET: u32 = BSS_OFFSET + 0x2000;
    const WORKER_PRIORITY: u16 = 44;
    const DATA_SENTINEL: [u8; 8] = [0x56, 0x42, 0x44, 0x4E, 0x03, 0x00, 0x00, 0x00];

    let expected_sum = u16::try_from(
        MICRO_NRO_MUTEX_ITERATIONS
            .checked_mul(2)
            .ok_or(LoaderError::Overflow)?,
    )
    .map_err(|_| LoaderError::Overflow)?;
    let iters_u16 = u16::try_from(MICRO_NRO_MUTEX_ITERATIONS).map_err(|_| LoaderError::Overflow)?;
    let entry = SYNTHETIC_ENTRY_OFFSET_WITH_MOD0;
    let mut insns = Vec::with_capacity(96);

    // Main thread: save exit trampoline LR in X28; X25 = .bss base VA.
    insns.push(enc_mov_reg(28, 30));
    emit_adr_to_offset(&mut insns, entry, 25, BSS_OFFSET)?;

    // svcCreateThread(worker_entry, arg = bss_base, stack_top = bss + 0x2000, prio = 44, core = 0).
    let adr_worker_idx = insns.len();
    insns.push(0); // patched with `ADR X1, worker_entry`
    insns.push(enc_mov_reg(2, 25));
    emit_adr_to_offset(&mut insns, entry, 3, WORKER_STACK_TOP_OFFSET)?;
    insns.push(enc_movz(4, WORKER_PRIORITY, 0));
    insns.push(enc_movz(5, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::CreateThread as u8)));
    emit_check_w0_zero(&mut insns, 1);
    insns.push(enc_mov_reg(26, 1));
    emit_check_reg_nonzero(&mut insns, 26, 2);

    // Store worker handle at [bss + 0x08] for svcWaitSynchronization and start worker.
    insns.push(enc_str_u32(26, 25, 2));
    insns.push(enc_mov_reg(0, 26));
    insns.push(enc_svc(u16::from(SvcId::StartThread as u8)));
    emit_check_w0_zero(&mut insns, 3);

    // Main thread participates in the mutex-protected increment loop.
    insns.push(enc_mov_reg(0, 25));
    let main_bl_idx = insns.len();
    insns.push(0); // patched with `BL inc_loop`

    // svcWaitSynchronization(&[bss + 0x08], count = 1, timeout = -1).
    insns.push(enc_add_imm(1, 25, 8));
    insns.push(enc_movz(2, 1, 0));
    insns.push(enc_movn(3, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::WaitSynchronization as u8)));
    emit_check_w0_zero(&mut insns, 4);
    insns.push(enc_cbz(1, 2, false));
    insns.push(enc_brk(5));

    // Verify shared_counter == 2 * MICRO_NRO_MUTEX_ITERATIONS.
    insns.push(enc_ldr_u32(0, 25, 1));
    insns.push(enc_movz(1, expected_sum, 0));
    insns.push(enc_eor_w(0, 0, 1));
    emit_check_w0_zero(&mut insns, 6);

    // Close worker handle and return to hbloader exit trampoline.
    insns.push(enc_mov_reg(0, 26));
    insns.push(enc_svc(u16::from(SvcId::CloseHandle as u8)));
    emit_check_w0_zero(&mut insns, 7);
    insns.push(enc_ret(28));

    // Worker entry: X0 = bss_base -> call inc_loop -> svcExitThread.
    let worker_entry_idx = insns.len();
    let worker_bl_idx = insns.len();
    insns.push(0); // patched with `BL inc_loop`
    insns.push(enc_svc(u16::from(SvcId::ExitThread as u8)));
    insns.push(enc_brk(8));

    // Shared subroutine `inc_loop(X0 = bss_base)` using X19..X22 (disjoint from X25, X26, X28).
    let inc_loop_idx = emit_mutex_inc_loop(&mut insns, iters_u16)?;

    // Patch main/worker calls and PC-relative worker entry address.
    let worker_delta_bytes = branch_delta_words(adr_worker_idx, worker_entry_idx)?
        .checked_mul(4)
        .ok_or(LoaderError::Overflow)?;
    patch_insn(&mut insns, adr_worker_idx, enc_adr(1, worker_delta_bytes))?;
    patch_insn(
        &mut insns,
        main_bl_idx,
        enc_bl(branch_delta_words(main_bl_idx, inc_loop_idx)?),
    )?;
    patch_insn(
        &mut insns,
        worker_bl_idx,
        enc_bl(branch_delta_words(worker_bl_idx, inc_loop_idx)?),
    )?;

    let spec = SyntheticNroSpec {
        text_insns: &insns,
        rodata: b"mutex-ok\0",
        data: &DATA_SENTINEL,
        bss_size: 0x2000,
        include_mod0: true,
        build_id: [0xC3_u8; 32],
    };
    let (raw, layout) = build_synthetic_nro(&spec)?;
    if layout.rodata_offset != RODATA_OFFSET || layout.bss_offset != BSS_OFFSET {
        return Err(LoaderError::InvalidField(
            "micro_nro_multithread_mutex layout mismatch",
        ));
    }
    Ok(raw)
}

fn emit_mutex_inc_loop(insns: &mut Vec<u32>, iters_u16: u16) -> Result<usize, LoaderError> {
    let inc_loop_idx = insns.len();
    insns.push(enc_mov_reg(19, 0));
    insns.push(enc_mrs_tpidrro(20));
    // Horizon TLS stores the thread's own 32-bit guest handle at offset 0x110 (word 0x44).
    insns.push(enc_ldr_u32(20, 20, 0x44));
    emit_check_reg_nonzero(insns, 20, 9);
    insns.push(enc_movz(21, iters_u16, 0));
    insns.push(enc_movz(22, 0x4000, 1)); // HANDLE_WAIT_MASK = 0x4000_0000

    let iter_loop_idx = insns.len();
    let iter_done_patch = insns.len();
    insns.push(0); // patched with `CBZ W21, iter_done`

    let lock_loop_idx = insns.len();
    insns.push(enc_ldaxr_u32(0, 19));
    let lock_contended_patch = insns.len();
    insns.push(0); // patched with `CBNZ W0, lock_contended`
    insns.push(enc_stlxr_u32(1, 20, 19));
    insns.push(enc_cbnz(
        1,
        branch_delta_words(insns.len(), lock_loop_idx)?,
        false,
    ));
    let lock_acquired_patch = insns.len();
    insns.push(0); // patched with `B lock_acquired`

    let lock_contended_idx = insns.len();
    insns.push(enc_mov_reg(1, 19));
    insns.push(enc_mov_reg(2, 20));
    insns.push(enc_svc(u16::from(SvcId::ArbitrateLock as u8)));
    emit_check_w0_zero(insns, 10);
    insns.push(enc_ldr_u32(0, 19, 0));
    insns.push(enc_bic_w(0, 0, 22));
    insns.push(enc_eor_w(0, 0, 20));
    insns.push(enc_cbnz(
        0,
        branch_delta_words(insns.len(), lock_loop_idx)?,
        false,
    ));

    let lock_acquired_idx = insns.len();
    // Yield once while holding the mutex to exercise real contention and arbitration.
    insns.push(enc_movz(0, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::SleepThread as u8)));
    insns.push(enc_ldr_u32(0, 19, 1));
    insns.push(enc_add_imm(0, 0, 1));
    insns.push(enc_str_u32(0, 19, 1));

    let unlock_loop_idx = insns.len();
    insns.push(enc_ldaxr_u32(0, 19));
    insns.push(enc_eor_w(1, 0, 20));
    let unlock_contended_patch = insns.len();
    insns.push(0); // patched with `CBNZ W1, unlock_contended`
    insns.push(enc_stlxr_u32(1, 31, 19)); // Rt = 31 (WZR)
    insns.push(enc_cbnz(
        1,
        branch_delta_words(insns.len(), unlock_loop_idx)?,
        false,
    ));
    let unlock_done_patch = insns.len();
    insns.push(0); // patched with `B unlock_done`

    let unlock_contended_idx = insns.len();
    insns.push(enc_mov_reg(0, 19));
    insns.push(enc_svc(u16::from(SvcId::ArbitrateUnlock as u8)));
    emit_check_w0_zero(insns, 11);

    let unlock_done_idx = insns.len();
    insns.push(enc_sub_imm(21, 21, 1));
    insns.push(enc_b(branch_delta_words(insns.len(), iter_loop_idx)?));

    let iter_done_idx = insns.len();
    insns.push(enc_ret(30));

    patch_insn(
        insns,
        iter_done_patch,
        enc_cbz(
            21,
            branch_delta_words(iter_done_patch, iter_done_idx)?,
            false,
        ),
    )?;
    patch_branch_cbnz(insns, lock_contended_patch, 0, lock_contended_idx)?;
    patch_branch_b(insns, lock_acquired_patch, lock_acquired_idx)?;
    patch_branch_cbnz(insns, unlock_contended_patch, 1, unlock_contended_idx)?;
    patch_branch_b(insns, unlock_done_patch, unlock_done_idx)?;
    Ok(inc_loop_idx)
}

fn patch_branch_b(insns: &mut [u32], from: usize, to: usize) -> Result<(), LoaderError> {
    patch_insn(insns, from, enc_b(branch_delta_words(from, to)?))
}

fn patch_branch_cbnz(insns: &mut [u32], from: usize, rt: u8, to: usize) -> Result<(), LoaderError> {
    patch_insn(
        insns,
        from,
        enc_cbnz(rt, branch_delta_words(from, to)?, false),
    )
}

fn emit_mov_u32(insns: &mut Vec<u32>, rd: u8, value: u32) {
    let lo = (value & 0xFFFF) as u16;
    let hi = (value >> 16) as u16;
    insns.push(enc_movz(rd, lo, 0));
    if hi != 0 {
        insns.push(enc_movk(rd, hi, 1));
    }
}

fn emit_adr_to_offset(
    insns: &mut Vec<u32>,
    entry_offset: u32,
    rd: u8,
    target_offset: u32,
) -> Result<(), LoaderError> {
    let pc_bytes = insns
        .len()
        .checked_mul(4)
        .and_then(|n| u32::try_from(n).ok())
        .and_then(|n| entry_offset.checked_add(n))
        .ok_or(LoaderError::Overflow)?;
    let delta = i64::from(target_offset)
        .checked_sub(i64::from(pc_bytes))
        .and_then(|d| i32::try_from(d).ok())
        .ok_or(LoaderError::Overflow)?;
    insns.push(enc_adr(rd, delta));
    Ok(())
}

fn emit_store_u32_imm(insns: &mut Vec<u32>, base_reg: u8, word_offset: u16, value: u32, tmp: u8) {
    emit_mov_u32(insns, tmp, value);
    insns.push(enc_str_u32(tmp, base_reg, word_offset));
}

fn emit_cmif_hdr(
    insns: &mut Vec<u32>,
    tls_reg: u8,
    num_buf_x: u8,
    num_buf_a: u8,
    data_words: u16,
    enable_handle_descriptor: bool,
    tmp: u8,
) {
    let [w0, w1] = CommandHeader {
        command_type: CommandType::Request,
        num_buf_x,
        num_buf_a,
        num_buf_b: 0,
        num_buf_w: 0,
        data_words,
        c_descriptor_flags: BufferCFlags::Disabled,
        enable_handle_descriptor,
    }
    .encode();
    emit_store_u32_imm(insns, tls_reg, 0, w0, tmp);
    emit_store_u32_imm(insns, tls_reg, 1, w1, tmp);
}

fn emit_cmif_in_header(insns: &mut Vec<u32>, tls_reg: u8, word_offset: u16, cmd_id: u32, tmp: u8) {
    emit_store_u32_imm(insns, tls_reg, word_offset, CMIF_IN_MAGIC, tmp);
    emit_store_u32_imm(insns, tls_reg, word_offset.saturating_add(1), 0, tmp);
    emit_store_u32_imm(insns, tls_reg, word_offset.saturating_add(2), cmd_id, tmp);
    emit_store_u32_imm(insns, tls_reg, word_offset.saturating_add(3), 0, tmp);
}

fn emit_write_buf_x(
    insns: &mut Vec<u32>,
    tls_reg: u8,
    word_offset: u16,
    addr_reg: u8,
    size: u16,
    tmp1: u8,
    tmp2: u8,
) {
    insns.push(enc_movz(tmp1, size, 1));
    insns.push(enc_ubfm_x(tmp2, addr_reg, 32, 35));
    insns.push(enc_orr_x_lsl(tmp1, tmp1, tmp2, 12));
    insns.push(enc_ubfm_x(tmp2, addr_reg, 36, 38));
    insns.push(enc_orr_x_lsl(tmp1, tmp1, tmp2, 6));
    insns.push(enc_str_u32(tmp1, tls_reg, word_offset));
    insns.push(enc_str_u32(
        addr_reg,
        tls_reg,
        word_offset.saturating_add(1),
    ));
}

fn emit_write_buf_a(
    insns: &mut Vec<u32>,
    tls_reg: u8,
    word_offset: u16,
    addr_reg: u8,
    size: u32,
    tmp1: u8,
    tmp2: u8,
) {
    emit_mov_u32(insns, tmp1, size);
    insns.push(enc_str_u32(tmp1, tls_reg, word_offset));
    insns.push(enc_str_u32(
        addr_reg,
        tls_reg,
        word_offset.saturating_add(1),
    ));
    insns.push(enc_ubfm_x(tmp1, addr_reg, 36, 38));
    insns.push(enc_orr_x_lsl(tmp1, 31, tmp1, 2));
    insns.push(enc_ubfm_x(tmp2, addr_reg, 32, 35));
    insns.push(enc_orr_x_lsl(tmp1, tmp1, tmp2, 28));
    insns.push(enc_str_u32(tmp1, tls_reg, word_offset.saturating_add(2)));
}

fn emit_send_sync_and_check(
    insns: &mut Vec<u32>,
    tls_reg: u8,
    handle_reg: u8,
    brk_svc: u16,
    brk_cmif: u16,
) {
    insns.push(enc_mov_reg(0, handle_reg));
    insns.push(enc_svc(u16::from(SvcId::SendSyncRequest as u8)));
    emit_check_w0_zero(insns, brk_svc);
    // Plain CMIF responses align CmifOutHeader to byte offset 0x10 (result at word 6 / 0x18).
    insns.push(enc_ldr_u32(0, tls_reg, 6));
    emit_check_w0_zero(insns, brk_cmif);
}

fn emit_check_w0_zero(insns: &mut Vec<u32>, brk_code: u16) {
    insns.push(enc_cbz(0, 2, false));
    insns.push(enc_brk(brk_code));
}

fn emit_check_reg_nonzero(insns: &mut Vec<u32>, reg: u8, brk_code: u16) {
    insns.push(enc_cbnz(reg, 2, false));
    insns.push(enc_brk(brk_code));
}

fn branch_delta_words(from_idx: usize, to_idx: usize) -> Result<i32, LoaderError> {
    let from_i64 = i64::try_from(from_idx).map_err(|_| LoaderError::Overflow)?;
    let to_i64 = i64::try_from(to_idx).map_err(|_| LoaderError::Overflow)?;
    let delta = to_i64.checked_sub(from_i64).ok_or(LoaderError::Overflow)?;
    i32::try_from(delta).map_err(|_| LoaderError::Overflow)
}

fn patch_insn(insns: &mut [u32], idx: usize, insn: u32) -> Result<(), LoaderError> {
    let slot = insns.get_mut(idx).ok_or(LoaderError::Overflow)?;
    *slot = insn;
    Ok(())
}

/// Reproduces `libnx`'s `__libnx_initheap` sequence:
/// - Queries `TotalMemorySize` (`6`) and `UsedMemorySize` (`7`) via `svcGetInfo`.
/// - Computes `size = (total - used - 0x20_0000) & !0x1F_FFFF`.
/// - Calls `svcSetHeapSize(size)` (on non-zero `W0`, stores `W0` on the stack and invokes
///   `svcBreak(0, sp, 4)` just like `libnx::diagAbortWithResult`).
/// - Writes and reads back the 64-bit sentinel `0x1122_3344_5566_7788` at `heap_base` and
///   `heap_base + size - 8` (invoking `svcBreak` on mismatch), then returns cleanly via `RET`.
pub fn micro_nro_libnx_initheap() -> Result<Vec<u8>, LoaderError> {
    let mut insns = Vec::with_capacity(64);

    // 1. svcGetInfo(TotalMemorySize = 6, CURRENT_PROCESS, 0) -> X19 = total
    insns.push(enc_movz(1, InfoType::TotalMemorySize as u16, 0));
    emit_mov_u32(&mut insns, 2, PSEUDO_HANDLE_CURRENT_PROCESS);
    insns.push(enc_movz(3, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::GetInfo as u8)));
    let br_getinfo_total_err = insns.len();
    insns.push(enc_nop()); // patched: CBNZ W0, abort_with_result
    insns.push(enc_mov_reg(19, 1));

    // 2. svcGetInfo(UsedMemorySize = 7, CURRENT_PROCESS, 0) -> X20 = used
    insns.push(enc_movz(1, InfoType::UsedMemorySize as u16, 0));
    emit_mov_u32(&mut insns, 2, PSEUDO_HANDLE_CURRENT_PROCESS);
    insns.push(enc_movz(3, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::GetInfo as u8)));
    let br_getinfo_used_err = insns.len();
    insns.push(enc_nop()); // patched: CBNZ W0, abort_with_result
    insns.push(enc_mov_reg(20, 1));

    // 3. X21 = (total - used - 0x20_0000) & !0x1F_FFFF
    insns.push(enc_sub_reg(21, 19, 20));
    insns.push(enc_movz(9, 0x0020, 1)); // 0x20_0000 (2 MiB)
    insns.push(enc_sub_reg(21, 21, 9));
    insns.push(enc_movz(10, 0xFFFF, 0));
    insns.push(enc_movk(10, 0x001F, 1)); // 0x1F_FFFF
    insns.push(enc_bic_x(21, 21, 10));

    // 4. svcSetHeapSize(X1 = size) -> X22 = heap_base
    insns.push(enc_mov_reg(1, 21));
    insns.push(enc_svc(u16::from(SvcId::SetHeapSize as u8)));
    let br_setheap_err = insns.len();
    insns.push(enc_nop()); // patched: CBNZ W0, abort_with_result
    insns.push(enc_mov_reg(22, 1));

    // 5. X23 = 0x1122_3344_5566_7788
    insns.push(enc_movz(23, 0x7788, 0));
    insns.push(enc_movk(23, 0x5566, 1));
    insns.push(enc_movk(23, 0x3344, 2));
    insns.push(enc_movk(23, 0x1122, 3));

    // 6. Write and read back sentinel at heap_base
    insns.push(enc_str_u64(23, 22, 0));
    insns.push(enc_ldr_u64(9, 22, 0));
    insns.push(enc_eor_x(10, 9, 23));
    let br_first_mismatch = insns.len();
    insns.push(enc_nop()); // patched: CBNZ X10, mismatch_break

    // 7. Write and read back sentinel at heap_base + size - 8
    insns.push(enc_add_reg(24, 22, 21));
    insns.push(enc_sub_imm(24, 24, 8));
    insns.push(enc_str_u64(23, 24, 0));
    insns.push(enc_ldr_u64(9, 24, 0));
    insns.push(enc_eor_x(10, 9, 23));
    let br_last_mismatch = insns.len();
    insns.push(enc_nop()); // patched: CBNZ X10, mismatch_break

    // 8. Clean return via hbloader exit trampoline.
    insns.push(enc_ret(30));

    // abort_with_result: store W0 on 16-byte aligned stack slot and call svcBreak(0, sp, 4)
    let abort_with_result_idx = insns.len();
    insns.push(enc_sub_imm(31, 31, 16));
    insns.push(enc_str_u32(0, 31, 0));
    insns.push(enc_movz(0, 0, 0));
    insns.push(enc_add_imm(1, 31, 0));
    insns.push(enc_movz(2, 4, 0));
    insns.push(enc_svc(u16::from(SvcId::Break as u8)));
    insns.push(enc_brk(0x00B1));

    // mismatch_break: call svcBreak(1, 0, 0)
    let mismatch_break_idx = insns.len();
    insns.push(enc_movz(0, 1, 0));
    insns.push(enc_movz(1, 0, 0));
    insns.push(enc_movz(2, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::Break as u8)));
    insns.push(enc_brk(0x00B2));

    for br_idx in [br_getinfo_total_err, br_getinfo_used_err, br_setheap_err] {
        patch_insn(
            &mut insns,
            br_idx,
            enc_cbnz(0, branch_delta_words(br_idx, abort_with_result_idx)?, false),
        )?;
    }
    for br_idx in [br_first_mismatch, br_last_mismatch] {
        patch_insn(
            &mut insns,
            br_idx,
            enc_cbnz(10, branch_delta_words(br_idx, mismatch_break_idx)?, true),
        )?;
    }

    let (raw, _layout) = build_synthetic_nro(&SyntheticNroSpec {
        text_insns: &insns,
        rodata: &[],
        data: &[],
        bss_size: 0,
        include_mod0: true,
        build_id: [0xB1; 32],
    })?;
    Ok(raw)
}

/// Exercises heap physical reclamation and re-zeroing across 4 grow/dirty/shrink cycles plus a
/// final grow/verify cycle (`[B2]`):
/// - Each cycle: `svcSetHeapSize(32 MiB)` -> checks `W0 == 0` -> verifies first & last 64-bit
///   words are `0` (`BRK` on stale data) -> stores `0xDEAD_BEEF_CAFE_BABE` to both ->
///   `svcSetHeapSize(0)` -> checks `W0 == 0`.
/// - Final cycle: `svcSetHeapSize(32 MiB)` -> checks `W0 == 0` -> verifies first & last words
///   are `0` -> returns cleanly via `RET`.
pub fn micro_nro_heap_shrink_reuse() -> Result<Vec<u8>, LoaderError> {
    let mut insns = Vec::with_capacity(48);

    // X19 = 32 MiB (0x0200_0000)
    insns.push(enc_movz(19, 0x0200, 1));
    // X20 = 0xDEAD_BEEF_CAFE_BABE
    insns.push(enc_movz(20, 0xBABE, 0));
    insns.push(enc_movk(20, 0xCAFE, 1));
    insns.push(enc_movk(20, 0xBEEF, 2));
    insns.push(enc_movk(20, 0xDEAD, 3));
    // X21 = 4 loop cycles
    insns.push(enc_movz(21, 4, 0));

    let loop_head_idx = insns.len();
    // Grow heap to 32 MiB.
    insns.push(enc_mov_reg(1, 19));
    insns.push(enc_svc(u16::from(SvcId::SetHeapSize as u8)));
    let br_grow_err = insns.len();
    insns.push(enc_nop()); // patched: CBNZ W0, fail_svc
    insns.push(enc_mov_reg(22, 1));

    // Verify first and last 64-bit words are zero.
    insns.push(enc_ldr_u64(9, 22, 0));
    let br_loop_first_stale = insns.len();
    insns.push(enc_nop()); // patched: CBNZ X9, fail_stale
    insns.push(enc_add_reg(23, 22, 19));
    insns.push(enc_sub_imm(23, 23, 8));
    insns.push(enc_ldr_u64(9, 23, 0));
    let br_loop_last_stale = insns.len();
    insns.push(enc_nop()); // patched: CBNZ X9, fail_stale

    // Dirty first and last 64-bit words with sentinel.
    insns.push(enc_str_u64(20, 22, 0));
    insns.push(enc_str_u64(20, 23, 0));

    // Shrink heap back to 0.
    insns.push(enc_movz(1, 0, 0));
    insns.push(enc_svc(u16::from(SvcId::SetHeapSize as u8)));
    let br_shrink_err = insns.len();
    insns.push(enc_nop()); // patched: CBNZ W0, fail_svc

    // Decrement loop counter and branch back if non-zero.
    insns.push(enc_sub_imm(21, 21, 1));
    let br_loop_back = insns.len();
    insns.push(enc_cbnz(
        21,
        branch_delta_words(br_loop_back, loop_head_idx)?,
        true,
    ));

    // Final grow to 32 MiB and verify both ends are zero.
    insns.push(enc_mov_reg(1, 19));
    insns.push(enc_svc(u16::from(SvcId::SetHeapSize as u8)));
    let br_final_grow_err = insns.len();
    insns.push(enc_nop()); // patched: CBNZ W0, fail_svc
    insns.push(enc_mov_reg(22, 1));

    insns.push(enc_ldr_u64(9, 22, 0));
    let br_final_first_stale = insns.len();
    insns.push(enc_nop()); // patched: CBNZ X9, fail_stale
    insns.push(enc_add_reg(23, 22, 19));
    insns.push(enc_sub_imm(23, 23, 8));
    insns.push(enc_ldr_u64(9, 23, 0));
    let br_final_last_stale = insns.len();
    insns.push(enc_nop()); // patched: CBNZ X9, fail_stale

    insns.push(enc_ret(30));

    let fail_svc_idx = insns.len();
    insns.push(enc_brk(0x0001));
    let fail_stale_idx = insns.len();
    insns.push(enc_brk(0x0002));

    for br_idx in [br_grow_err, br_shrink_err, br_final_grow_err] {
        patch_insn(
            &mut insns,
            br_idx,
            enc_cbnz(0, branch_delta_words(br_idx, fail_svc_idx)?, false),
        )?;
    }
    for br_idx in [
        br_loop_first_stale,
        br_loop_last_stale,
        br_final_first_stale,
        br_final_last_stale,
    ] {
        patch_insn(
            &mut insns,
            br_idx,
            enc_cbnz(9, branch_delta_words(br_idx, fail_stale_idx)?, true),
        )?;
    }

    let (raw, _layout) = build_synthetic_nro(&SyntheticNroSpec {
        text_insns: &insns,
        rodata: &[],
        data: &[],
        bss_size: 0,
        include_mod0: true,
        build_id: [0xB2; 32],
    })?;
    Ok(raw)
}

/// Builds a minimal NRO with entry branch (from `build_synthetic_nro`) followed by
/// `NOP; NOP; NOP; svc #0x07` (`codex #68 [B3]` `max_steps` block-tail overshoot reproducer).
pub fn micro_nro_max_steps_block_tail() -> Result<Vec<u8>, LoaderError> {
    let insns = [
        enc_nop(),
        enc_nop(),
        enc_nop(),
        enc_svc(u16::from(SvcId::ExitProcess as u8)),
    ];
    let (raw, _layout) = build_synthetic_nro(&SyntheticNroSpec {
        text_insns: &insns,
        rodata: &[],
        data: &[],
        bss_size: 0,
        include_mod0: true,
        build_id: [0xB3; 32],
    })?;
    Ok(raw)
}

/// Builds a minimal NRO with `nop_count` consecutive `NOP` instructions followed by `svc #0x07`
/// for testing straight-line basic blocks longer than the overshoot guard window (`> 64` insns).
pub fn micro_nro_long_block_then_exit(nop_count: usize) -> Result<Vec<u8>, LoaderError> {
    let total_insns = nop_count.checked_add(1).ok_or(LoaderError::Overflow)?;
    let mut insns = Vec::with_capacity(total_insns);
    insns.resize(nop_count, enc_nop());
    insns.push(enc_svc(u16::from(SvcId::ExitProcess as u8)));
    let (raw, _layout) = build_synthetic_nro(&SyntheticNroSpec {
        text_insns: &insns,
        rodata: &[],
        data: &[],
        bss_size: 0,
        include_mod0: true,
        build_id: [0xB4; 32],
    })?;
    Ok(raw)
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
        enc_add_imm, enc_add_reg, enc_adr, enc_b, enc_bic_w, enc_bic_x, enc_bl, enc_blr, enc_brk,
        enc_cbnz, enc_cbz, enc_eor_w, enc_eor_x, enc_ldaxr_u32, enc_ldr_u32, enc_ldr_u64,
        enc_mov_reg, enc_movk, enc_movn, enc_movz, enc_mrs_cntpct, enc_mrs_tpidrro, enc_nop,
        enc_orr_x_lsl, enc_ret, enc_stlxr_u32, enc_str_u32, enc_str_u64, enc_sub_imm, enc_sub_reg,
        enc_svc, enc_ubfm_x,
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
            application_memory_cap: None,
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
        assert_eq!(enc_mov_reg(0, 1), 0xAA01_03E0);
        assert_eq!(enc_movn(3, 0, 0), 0x9280_0003);
        assert_eq!(enc_orr_x_lsl(0, 1, 2, 12), 0xAA02_3020);
        assert_eq!(enc_ubfm_x(0, 1, 32, 35), 0xD360_8C20);
        assert_eq!(enc_ubfm_x(0, 1, 36, 38), 0xD364_9820);
        assert_eq!(enc_eor_w(0, 1, 2), 0x4A02_0020);
        assert_eq!(enc_bic_w(0, 1, 2), 0x0A22_0020);
        assert_eq!(enc_add_reg(0, 1, 2), 0x8B02_0020);
        assert_eq!(enc_sub_reg(0, 1, 2), 0xCB02_0020);
        assert_eq!(enc_bic_x(0, 1, 2), 0x8A22_0020);
        assert_eq!(enc_eor_x(0, 1, 2), 0xCA02_0020);
    }

    fn text_words_of(raw: &[u8], img: &NroImage) -> Vec<u32> {
        let start = usize::try_from(SYNTHETIC_ENTRY_OFFSET_WITH_MOD0).unwrap();
        let end = usize::try_from(img.header.text.size).unwrap();
        raw[start..end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    fn verify_micro_nro_boots(raw: &[u8]) -> NroImage {
        use crate::handle_table::GuestHandle;
        use crate::homebrew::{
            HomebrewBootConfig, compute_required_code_region_size, plan_homebrew_boot,
        };

        let img = NroImage::parse(raw).unwrap();
        assert!(img.mod0.is_some());
        assert!(img.header.text.size > 0);
        assert!(img.header.ro.size > 0);
        assert!(img.header.data.size > 0);
        assert!(img.header.bss_size > 0);

        let cfg = HomebrewBootConfig::default();
        let code_size = compute_required_code_region_size(&img, &cfg).unwrap();
        let (pt, _) = make_page_table(cfg.code_base_va.get(), code_size.get());
        let plan = plan_homebrew_boot(&img, &pt, GuestHandle::from_raw(0x0001_0001), &cfg).unwrap();
        assert_eq!(plan.entry_va, cfg.code_base_va);
        assert_eq!(plan.initial_context.pc, cfg.code_base_va);
        img
    }

    #[test]
    fn micro_nro_sysinfo_debug_parses_plans_and_contains_expected_svcs() {
        let raw = super::micro_nro_sysinfo_debug().unwrap();
        assert_eq!(raw, super::micro_nro_sysinfo_debug().unwrap());

        let img = verify_micro_nro_boots(&raw);
        let words = text_words_of(&raw, &img);
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::GetInfo as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::QueryMemory as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::GetSystemTick as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::OutputDebugString as u8))));
        assert!(words.contains(&enc_ret(30)));

        let ro_start = usize::try_from(img.header.ro.file_offset).unwrap();
        assert_eq!(
            &raw[ro_start..=(ro_start + super::MICRO_NRO_SYSINFO_DEBUG_MSG.len())],
            b"ok\0"
        );
    }

    #[test]
    fn micro_nro_nxdiag_sd_export_parses_plans_and_embeds_paths_and_payload() {
        let raw = super::micro_nro_nxdiag_sd_export().unwrap();
        assert_eq!(raw, super::micro_nro_nxdiag_sd_export().unwrap());

        let img = verify_micro_nro_boots(&raw);
        let words = text_words_of(&raw, &img);
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::ConnectToNamedPort as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::SendSyncRequest as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::CloseHandle as u8))));
        assert!(words.contains(&enc_ret(30)));

        let ro_start = usize::try_from(img.header.ro.file_offset).unwrap();
        assert_eq!(&raw[ro_start..ro_start + 4], b"sm:\0");
        assert_eq!(
            &raw[(ro_start + 0x010)
                ..=(ro_start + 0x010 + super::MICRO_NRO_NXDIAG_REPORT_DIR.len())],
            b"/nxdiag\0"
        );
        assert_eq!(
            &raw[(ro_start + 0x320)
                ..=(ro_start + 0x320 + super::MICRO_NRO_NXDIAG_REPORT_PATH.len())],
            b"/nxdiag/report.json\0"
        );
        assert_eq!(
            &raw[ro_start + 0x630..ro_start + 0x630 + super::MICRO_NRO_NXDIAG_REPORT_BYTES.len()],
            super::MICRO_NRO_NXDIAG_REPORT_BYTES
        );
    }

    fn write_ipc_words(buf: &mut [u8; crate::ipc::wire::IPC_BUFFER_SIZE], pairs: &[(usize, u32)]) {
        buf.fill(0);
        for &(i, w) in pairs {
            let off = i.saturating_mul(4);
            buf[off..off.saturating_add(4)].copy_from_slice(&w.to_le_bytes());
        }
    }

    #[test]
    fn micro_nro_nxdiag_sd_export_cmif_frames_and_39bit_descriptors_roundtrip() {
        use crate::ipc::wire::{
            BufferCFlags, BufferDescriptorABW, BufferDescriptorX, CMIF_IN_MAGIC, CommandHeader,
            CommandType, IPC_BUFFER_SIZE, ParsedPayload, WireCounters, parse_request,
        };

        let va: u64 = 0x0000_0071_0000_1320;
        let x_w0: u32 = ((0x0301_u32) << 16)
            | ((((va >> 32) & 0xF) as u32) << 12)
            | ((((va >> 36) & 0x7) as u32) << 6);
        let x_w1: u32 = (va & 0xFFFF_FFFF) as u32;
        let dx = BufferDescriptorX::decode(x_w0, x_w1);
        assert_eq!((dx.address, dx.size, dx.counter), (va, 0x0301, 0));

        let payload_len = u32::try_from(super::MICRO_NRO_NXDIAG_REPORT_BYTES.len()).unwrap();
        let a_w0: u32 = payload_len;
        let a_w1: u32 = (va & 0xFFFF_FFFF) as u32;
        let a_w2: u32 = ((((va >> 36) & 0x7) as u32) << 2) | ((((va >> 32) & 0xF) as u32) << 28);
        let da = BufferDescriptorABW::decode(a_w0, a_w1, a_w2);
        assert_eq!(
            (da.address, da.size, da.flags),
            (va, u64::from(payload_len), 0)
        );

        let mut buf = [0_u8; IPC_BUFFER_SIZE];
        let mut counters = WireCounters::default();
        let [hw0, hw1] = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 1,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 12,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_ipc_words(
            &mut buf,
            &[
                (0, hw0),
                (1, hw1),
                (2, x_w0),
                (3, x_w1),
                (4, CMIF_IN_MAGIC),
                (6, 0),
                (10, payload_len),
            ],
        );
        let msg = parse_request(&buf, false, None, &mut counters).unwrap();
        assert_eq!(msg.descriptors.buffers_x, vec![dx]);
        let ParsedPayload::CmifRequest { header, raw_in } = msg.payload else {
            panic!("expected CmifRequest for CreateFile");
        };
        assert_eq!(header.cmd_id, 0);
        assert_eq!(u32::from_le_bytes(raw_in[0..4].try_into().unwrap()), 0);
        assert_eq!(
            i64::from_le_bytes(raw_in[8..16].try_into().unwrap()),
            i64::from(payload_len)
        );

        let [ww0, ww1] = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 1,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 14,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_ipc_words(
            &mut buf,
            &[
                (0, ww0),
                (1, ww1),
                (2, a_w0),
                (3, a_w1),
                (4, a_w2),
                (8, CMIF_IN_MAGIC),
                (10, 1),
                (12, 1),
                (16, payload_len),
            ],
        );
        let msg_w = parse_request(&buf, false, None, &mut counters).unwrap();
        assert_eq!(msg_w.descriptors.buffers_a, vec![da]);
        let ParsedPayload::CmifRequest { header, raw_in } = msg_w.payload else {
            panic!("expected CmifRequest for Write");
        };
        assert_eq!(header.cmd_id, 1);
        assert_eq!(u32::from_le_bytes(raw_in[0..4].try_into().unwrap()), 1);
        assert_eq!(i64::from_le_bytes(raw_in[8..16].try_into().unwrap()), 0);
        assert_eq!(
            i64::from_le_bytes(raw_in[16..24].try_into().unwrap()),
            i64::from(payload_len)
        );
    }

    #[test]
    fn micro_nro_multithread_mutex_parses_plans_and_contains_expected_svcs() {
        let raw = super::micro_nro_multithread_mutex().unwrap();
        assert_eq!(raw, super::micro_nro_multithread_mutex().unwrap());

        let img = verify_micro_nro_boots(&raw);
        assert_eq!(img.header.bss_size, 0x2000);
        let words = text_words_of(&raw, &img);
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::CreateThread as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::StartThread as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::ExitThread as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::SleepThread as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::ArbitrateLock as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::ArbitrateUnlock as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::WaitSynchronization as u8))));
        assert!(words.contains(&enc_svc(u16::from(super::SvcId::CloseHandle as u8))));
        assert!(words.contains(&enc_ldaxr_u32(0, 19)));
        assert!(words.contains(&enc_stlxr_u32(1, 20, 19)));
        assert!(words.contains(&enc_stlxr_u32(1, 31, 19)));
        assert!(words.contains(&enc_ret(28)));
        assert!(words.contains(&enc_ret(30)));
    }

    #[test]
    fn wave3_delta_micro_nros_parse_cleanly_and_encode_expected_svcs() {
        let initheap = super::micro_nro_libnx_initheap().unwrap();
        let img_initheap = NroImage::parse(&initheap).unwrap();
        let words_initheap = text_words_of(&initheap, &img_initheap);
        assert!(words_initheap.contains(&enc_svc(u16::from(super::SvcId::GetInfo as u8))));
        assert!(words_initheap.contains(&enc_svc(u16::from(super::SvcId::SetHeapSize as u8))));
        assert!(words_initheap.contains(&enc_svc(u16::from(super::SvcId::Break as u8))));
        assert!(words_initheap.contains(&enc_ret(30)));

        let reuse = super::micro_nro_heap_shrink_reuse().unwrap();
        let img_reuse = NroImage::parse(&reuse).unwrap();
        let words_reuse = text_words_of(&reuse, &img_reuse);
        assert!(words_reuse.contains(&enc_svc(u16::from(super::SvcId::SetHeapSize as u8))));
        assert!(words_reuse.contains(&enc_brk(0x0001)));
        assert!(words_reuse.contains(&enc_brk(0x0002)));
        assert!(words_reuse.contains(&enc_ret(30)));

        let tail = super::micro_nro_max_steps_block_tail().unwrap();
        let img_tail = NroImage::parse(&tail).unwrap();
        let words_tail = text_words_of(&tail, &img_tail);
        assert_eq!(
            &words_tail[0..4],
            &[
                enc_nop(),
                enc_nop(),
                enc_nop(),
                enc_svc(u16::from(super::SvcId::ExitProcess as u8)),
            ]
        );

        let long = super::micro_nro_long_block_then_exit(80).unwrap();
        let img_long = NroImage::parse(&long).unwrap();
        let words_long = text_words_of(&long, &img_long);
        assert!(words_long[0..80].iter().all(|&w| w == enc_nop()));
        assert_eq!(
            words_long[80],
            enc_svc(u16::from(super::SvcId::ExitProcess as u8))
        );
    }
}
