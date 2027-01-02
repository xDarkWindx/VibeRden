//! Bytecode-hashed HLE fast paths for standard NVN2 Turing/Ampere MME64 macros.
//!
//! Matched strictly by the 64-bit FNV-1a hash of the uploaded 96-bit MME64 bytecode from
//! `start_pc` through the end-bit instruction and its delay slot (`PRINCIPLES.md`: identity match
//! only as an equivalent substitute with fallback to the general interpreter). Every handler checks
//! all bounds, parameter counts, and emitted-method limits before mutating Data RAM or `out`,
//! returning `None` so the general Turing MME64 interpreter executes any edge case identically.
//!
//! Verified against `Vibeden/src/video_core/native_macro_hle.{h,cpp}`.

use viberden_types::GpuVAddr;

use super::mme_turing::TURING_MME_DRAM_WORDS;
use super::{GpuMemoryReader, MmeEmittedMethod, MmeRegisterFile};

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const MAX_HASH_INSTRUCTIONS: u32 = 1024;
const FIRST_MACRO_METHOD: u64 = 0x0E00;
const MAX_HLE_INSTANCES: u32 = 0x1_0000;

/// Identified standard NVN2 Turing/Ampere MME64 macro matched solely by bytecode hash.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum NativeMacroHleId {
    #[default]
    None,
    BindConstBuffer,
    IndexedDraw,
    StageProgram,
    StateCache3,
    SelectCachedConstBuffer,
    BlendMaskBits,
    ScissorPairs,
    ViewportGuard,
    RenderEnableMode,
    ConditionalRender,
    SelectConstBufferOffset,
    StageDisable,
    RasterStateBits,
    InstancedIndexedDraw,
    DepthBoundsPack,
    DataRamWrite,
    NoOp1,
    TriggerFlag,
    VertexAttribFormats,
    VertexStreams,
    InstancedIndexedDrawCb,
    FlagLatch,
    BitMaskSelect,
    ViewportGuardV2,
    ModeSwitchNoOpGuard,
    ModeSwitchFull,
    ComputeI2mUpload,
    ComputeLoadInlineQmd,
    ComputeDispatchQmd,
    ClearSurfaceBankLoop,
    ClearSurfaceRegLoop,
    ClearSurfaceCountLoop,
    ClearReportFlagged,
    ArraysDrawZeroTopo,
    ArraysDraw,
    InstancedArraysDraw,
    InstancedArraysDrawCb,
    TriggerFlagOr,
    ClipMsaaMask7,
    RtBlendMaskEnable,
}

const MACRO_TABLE: &[(u64, NativeMacroHleId)] = &[
    (0x2ee8_ad56_4657_47bf, NativeMacroHleId::BindConstBuffer),
    (0x46c0_5410_2001_e459, NativeMacroHleId::IndexedDraw),
    (0x999c_63d6_24da_37a4, NativeMacroHleId::StageProgram),
    (0xe25b_dd1f_82c8_6e49, NativeMacroHleId::StateCache3),
    (
        0xbe42_b5cb_8669_4207,
        NativeMacroHleId::SelectCachedConstBuffer,
    ),
    (0xd3f6_3d16_fa69_462d, NativeMacroHleId::BlendMaskBits),
    (0x4bdb_e220_3796_23d9, NativeMacroHleId::ScissorPairs),
    (0xa5fc_8a3a_55ec_5a41, NativeMacroHleId::ViewportGuard),
    (0xd44b_d740_3b22_0b38, NativeMacroHleId::RenderEnableMode),
    (0x3b26_ab7e_b3fc_9863, NativeMacroHleId::ConditionalRender),
    (
        0xcecd_a2c3_86f4_41e1,
        NativeMacroHleId::SelectConstBufferOffset,
    ),
    (0x7653_928e_ec33_15a8, NativeMacroHleId::StageDisable),
    (0x053e_08f9_52ce_26ee, NativeMacroHleId::RasterStateBits),
    (
        0xd701_1b3e_d690_7773,
        NativeMacroHleId::InstancedIndexedDraw,
    ),
    (0x4f3c_a32a_4d22_aaf0, NativeMacroHleId::DepthBoundsPack),
    (0xdaba_5f70_4439_0cd4, NativeMacroHleId::DataRamWrite),
    (0x0fc2_0101_c0d7_9a0a, NativeMacroHleId::NoOp1),
    (0x57f1_ff45_827c_7b87, NativeMacroHleId::TriggerFlag),
    (0x9d3c_85c8_f0be_a13a, NativeMacroHleId::VertexAttribFormats),
    (0x0d3e_f03c_b86f_f29b, NativeMacroHleId::VertexStreams),
    (
        0x38b7_4147_2529_8d00,
        NativeMacroHleId::InstancedIndexedDrawCb,
    ),
    (0xa53f_e0ab_08ba_d81f, NativeMacroHleId::FlagLatch),
    (0x2e38_ecca_e827_f4f1, NativeMacroHleId::BitMaskSelect),
    (0xd5af_a936_2c2c_f09e, NativeMacroHleId::ViewportGuardV2),
    (0xa525_5355_4ad2_8d1f, NativeMacroHleId::ModeSwitchNoOpGuard),
    (0xb5e7_cfc1_34c6_4633, NativeMacroHleId::ModeSwitchFull),
    (0x0aa6_fdf3_f9ba_1875, NativeMacroHleId::ComputeI2mUpload),
    (0x81f0_0e28_7fba_a120, NativeMacroHleId::ComputeLoadInlineQmd),
    (0x8548_10ac_c07b_156f, NativeMacroHleId::ComputeDispatchQmd),
    (
        0x36e0_ae59_ed7e_a4c4,
        NativeMacroHleId::ClearSurfaceBankLoop,
    ),
    (0x42bc_389a_25e7_163e, NativeMacroHleId::ClearSurfaceRegLoop),
    (
        0xb846_526f_d434_d3d0,
        NativeMacroHleId::ClearSurfaceCountLoop,
    ),
    (0x8d59_91e2_643a_d432, NativeMacroHleId::ClearReportFlagged),
    (0x1a30_aa38_819a_4f4f, NativeMacroHleId::ArraysDrawZeroTopo),
    (0x50e5_aeda_5829_6e17, NativeMacroHleId::ArraysDraw),
    (0x34f5_aeba_bf76_d9c8, NativeMacroHleId::InstancedArraysDraw),
    (
        0x4441_ee6c_e2c3_38c8,
        NativeMacroHleId::InstancedArraysDrawCb,
    ),
    (0x442c_e003_8d9f_7546, NativeMacroHleId::TriggerFlagOr),
    (0xf8e2_e610_9d38_2982, NativeMacroHleId::ClipMsaaMask7),
    (0xeb38_48ab_be35_9a6a, NativeMacroHleId::RtBlendMaskEnable),
];

#[inline]
fn fnv_mix_u32(mut hash: u64, word: u32) -> u64 {
    for byte in word.to_le_bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

/// Computes the 64-bit FNV-1a hash of the Turing MME64 bytecode starting at `start_pc`.
#[must_use]
pub(crate) fn hash_turing_macro(code_ram: &[u32], start_pc: u32) -> u64 {
    let mut hash = FNV_OFFSET_BASIS;
    let mut count: u32 = 0;
    let mut end_next = false;
    let mut pc = start_pc;
    while count < MAX_HASH_INSTRUCTIONS {
        let base = (pc as usize).saturating_mul(3);
        let (Some(&w0), Some(&w1), Some(&w2)) = (
            code_ram.get(base),
            code_ram.get(base.saturating_add(1)),
            code_ram.get(base.saturating_add(2)),
        ) else {
            break;
        };
        hash = fnv_mix_u32(hash, w0);
        hash = fnv_mix_u32(hash, w1);
        hash = fnv_mix_u32(hash, w2);
        count = count.saturating_add(1);
        if end_next {
            break;
        }
        end_next = (w2 & 1) != 0;
        pc = pc.wrapping_add(1);
    }
    fnv_mix_u32(hash, count)
}

/// Looks up a precomputed Turing MME64 bytecode hash in [`MACRO_TABLE`].
#[must_use]
pub(crate) fn match_turing_macro_hash(hash: u64) -> NativeMacroHleId {
    for &(entry_hash, id) in MACRO_TABLE {
        if entry_hash == hash {
            return id;
        }
    }
    NativeMacroHleId::None
}

/// Computes the 64-bit FNV-1a hash of the Turing MME64 bytecode starting at `start_pc` and
/// returns the matching [`NativeMacroHleId`], or [`NativeMacroHleId::None`] if unmatched.
#[cfg(test)]
#[must_use]
pub(crate) fn match_turing_macro(code_ram: &[u32], start_pc: u32) -> NativeMacroHleId {
    match_turing_macro_hash(hash_turing_macro(code_ram, start_pc))
}

/// Summary of one completed HLE execution.
#[derive(Debug, Clone, Copy)]
pub(crate) struct HleRunOutcome {
    pub(crate) methods_emitted: usize,
    pub(crate) consumed_params: usize,
    pub(crate) fifo_dma_reads: u64,
}

#[inline]
fn methods_fit(first: u32, writes: u64, stride: u32) -> bool {
    if writes == 0 {
        return true;
    }
    let Some(span) = writes.saturating_sub(1).checked_mul(u64::from(stride)) else {
        return false;
    };
    u64::from(first)
        .checked_add(span)
        .is_some_and(|last| last < FIRST_MACRO_METHOD)
}

#[inline]
fn u32_to_u16_method(m: u32) -> Option<u16> {
    u16::try_from(m).ok()
}

#[inline]
fn dram_get(dram: &[u32], idx: usize) -> Option<u32> {
    dram.get(idx).copied()
}

#[inline]
fn dram_set(dram: &mut [u32], idx: usize, val: u32) -> bool {
    if let Some(slot) = dram.get_mut(idx) {
        *slot = val;
        true
    } else {
        false
    }
}

#[inline]
fn emit_one(out: &mut Vec<MmeEmittedMethod>, method: u16, arg: u32) {
    out.push(MmeEmittedMethod { method, arg });
}

fn emit_draw_loop(out: &mut Vec<MmeEmittedMethod>, begin: u32, count: u32, instances: u32) {
    emit_one(out, 0x0586, begin);
    emit_one(out, 0x05F8, count);
    emit_one(out, 0x0585, 0);
    if instances > 1 {
        let subsequent = (begin & !(3_u32 << 26)) | (1_u32 << 26);
        let extra = instances.saturating_sub(1);
        for _ in 0..extra {
            emit_one(out, 0x0586, subsequent);
            emit_one(out, 0x05F8, count);
            emit_one(out, 0x0585, 0);
        }
    }
}

fn emit_arrays_draw_loop(
    out: &mut Vec<MmeEmittedMethod>,
    begin: u32,
    count: u32,
    instances: u32,
) {
    emit_one(out, 0x0586, begin);
    emit_one(out, 0x035E, count);
    emit_one(out, 0x0585, 0);
    if instances > 1 {
        let subsequent = (begin & !(3_u32 << 26)) | (1_u32 << 26);
        let extra = instances.saturating_sub(1);
        for _ in 0..extra {
            emit_one(out, 0x0586, subsequent);
            emit_one(out, 0x035E, count);
            emit_one(out, 0x0585, 0);
        }
    }
}

fn emit_mode_switch_stage_count(dram: &[u32], base: usize) -> Option<usize> {
    Some(if dram_get(dram, base)? == 0 { 1 } else { 9 })
}

fn emit_mode_switch_stage(
    dram: &[u32],
    base: usize,
    disable_method: u16,
    disable_arg: u32,
    out: &mut Vec<MmeEmittedMethod>,
) -> Option<()> {
    if dram_get(dram, base)? == 0 {
        emit_one(out, disable_method, disable_arg);
        return Some(());
    }
    let r5 = dram_get(dram, base.saturating_add(1))?;
    let r4 = dram_get(dram, base.saturating_add(2))?;
    let r2 = dram_get(dram, base.saturating_add(3))?;
    let stage_hi = ((r2.wrapping_shr(24)) & 7).wrapping_shl(4);
    let m_805 = u32_to_u16_method(0x0805_u32 | stage_hi)?;
    let m_806 = u32_to_u16_method(0x0806_u32 | stage_hi)?;
    let m_807 = u32_to_u16_method(0x0807_u32 | stage_hi)?;
    let m_904 = u32_to_u16_method(0x0904_u32 | (((r2.wrapping_shr(28)) & 7).wrapping_shl(3)))?;
    let m_803 = u32_to_u16_method(0x0803_u32 | stage_hi)?;
    let m_800 = u32_to_u16_method(0x0800_u32 | stage_hi)?;
    emit_one(out, m_805, r5.wrapping_shr(24));
    emit_one(out, m_806, (r5 & 0x00FF_FFFF).wrapping_shl(8));
    emit_one(out, m_807, (r2.wrapping_shr(9)) & 0x7F);
    emit_one(out, 0x08E0, 0x1_0000);
    emit_one(out, 0x08E1, r4.wrapping_shr(24));
    emit_one(out, 0x08E2, (r4 & 0x00FF_FFFF).wrapping_shl(8));
    emit_one(out, m_904, 0x11);
    emit_one(out, m_803, r2 & 0x1FF);
    emit_one(out, m_800, 1_u32 | stage_hi);
    Some(())
}

fn emit_mode_switch_cbufs_count(dram: &[u32], bank_off: usize) -> Option<usize> {
    let mut n = 4_usize;
    let mut r5 = 0x481_usize.saturating_add(bank_off);
    for _ in 0..14_usize {
        let r2 = dram_get(dram, r5)?;
        r5 = r5.saturating_add(2);
        let size = (r2.wrapping_shr(12)) & 0x000F_FFFF;
        n = n.saturating_add(if size != 0 { 4 } else { 1 });
    }
    Some(n)
}

fn emit_mode_switch_cbufs(
    dram: &[u32],
    size_word: u32,
    cache_addr: u32,
    bank_off: usize,
    bind_method: u16,
    out: &mut Vec<MmeEmittedMethod>,
) -> Option<()> {
    emit_one(out, 0x08E0, size_word);
    emit_one(out, 0x08E1, cache_addr.wrapping_shr(24));
    emit_one(out, 0x08E2, (cache_addr & 0x00FF_FFFF).wrapping_shl(8));
    emit_one(out, bind_method, 0x21);
    let mut r5 = 0x481_usize.saturating_add(bank_off);
    let mut r6 = 0x480_usize.saturating_add(bank_off);
    let mut r0 = 0x30_u32;
    for _ in 0..14_usize {
        let r2 = dram_get(dram, r5)?;
        let r3 = dram_get(dram, r6)?;
        r5 = r5.saturating_add(2);
        r6 = r6.saturating_add(2);
        r0 &= !0xF_u32;
        let size = (r2.wrapping_shr(12)) & 0x000F_FFFF;
        if size != 0 {
            r0 |= 1;
            emit_one(out, 0x08E0, size);
            emit_one(out, 0x08E1, r2 & 0xFF);
            emit_one(out, 0x08E2, r3);
        }
        emit_one(out, bind_method, r0);
        r0 = r0.wrapping_add(0x10);
    }
    Some(())
}

/// Runs bytecode-matched HLE replacement `id`. Returns `None` without side effects if any
/// precondition or limit check requires fallback to the Turing MME64 interpreter.
#[expect(
    clippy::too_many_lines,
    reason = "self-contained dispatch across verified NVN2 Turing MME bytecode hashes"
)]
pub(crate) fn try_run_native_macro_hle<R: MmeRegisterFile>(
    id: NativeMacroHleId,
    params: &[u32],
    dram: &mut [u32],
    regs: &mut R,
    bus: Option<&mut (dyn GpuMemoryReader + '_)>,
    max_emitted_methods: usize,
    out: &mut Vec<MmeEmittedMethod>,
) -> Option<HleRunOutcome> {
    if dram.len() < TURING_MME_DRAM_WORDS {
        return None;
    }
    let start_out = out.len();
    let mut dma_reads: u64 = 0;
    let consumed: usize;

    match id {
        NativeMacroHleId::None => return None,

        NativeMacroHleId::BindConstBuffer => {
            let (&p0, &p1, &p2, &p3) = (
                params.first()?,
                params.get(1)?,
                params.get(2)?,
                params.get(3)?,
            );
            let mut stage = p0;
            let mut cache_write: Option<(usize, u32, u32)> = None;
            if p0.cast_signed() >= 8 {
                let index = 0x520_u32.checked_add(p0)? as usize;
                stage = dram_get(dram, index)?;
                let cache =
                    (0x480_u32 | ((p0 & 3).wrapping_shl(5)) | ((p1 & 15).wrapping_shl(1))) as usize;
                if cache.saturating_add(1) >= TURING_MME_DRAM_WORDS {
                    return None;
                }
                cache_write = Some((cache, p2, p3));
            }
            let will_emit = stage.cast_signed() < 15;
            if will_emit && max_emitted_methods < 4 {
                return None;
            }
            if let Some((cache, v0, v1)) = cache_write {
                let _ = dram_set(dram, cache, v0);
                let _ = dram_set(dram, cache.saturating_add(1), v1);
            }
            if will_emit {
                let bind_method = u32_to_u16_method(0x0904_u32 | ((stage & 7).wrapping_shl(3)))?;
                emit_one(out, 0x08E0, p3.wrapping_shr(12) & 0x000F_FFFF);
                emit_one(out, 0x08E1, p3 & 0xFF);
                emit_one(out, 0x08E2, p2);
                emit_one(
                    out,
                    bind_method,
                    1_u32 | (p1.wrapping_add(3).wrapping_shl(4)),
                );
            }
            consumed = 4;
        }

        NativeMacroHleId::IndexedDraw => {
            if params.len() < 5 || max_emitted_methods < 7 {
                return None;
            }
            let (&p0, &p1, &p2, &p3, &p4) = (
                params.first()?,
                params.get(1)?,
                params.get(2)?,
                params.get(3)?,
                params.get(4)?,
            );
            emit_one(out, 0x0586, p0);
            emit_one(out, 0x05F2, p1);
            emit_one(out, 0x05F3, p2);
            emit_one(out, 0x05F6, p3);
            emit_one(out, 0x05F7, 0);
            emit_one(out, 0x05F8, p4);
            emit_one(out, 0x0585, 0);
            consumed = 5;
        }

        NativeMacroHleId::StageProgram => {
            let (&p0, &p1) = (params.first()?, params.get(1)?);
            let base = 0x500_u32.checked_add(p0.checked_mul(4)?)? as usize;
            let cached = dram_get(dram, base)?;
            if p1 == cached {
                consumed = 2;
            } else {
                let (&p2, &p3, &p4) = (params.get(2)?, params.get(3)?, params.get(4)?);
                if base.saturating_add(3) >= TURING_MME_DRAM_WORDS {
                    return None;
                }
                let enabled = dram_get(dram, 0x52C)? & (1_u32 << (p0 & 31));
                if enabled != 0 && max_emitted_methods < 9 {
                    return None;
                }
                let _ = dram_set(dram, base, p1);
                let _ = dram_set(dram, base.saturating_add(1), p2);
                let _ = dram_set(dram, base.saturating_add(2), p3);
                let _ = dram_set(dram, base.saturating_add(3), p4);
                if enabled != 0 {
                    let stage = ((p4.wrapping_shr(24)) & 7).wrapping_shl(4);
                    let m_805 = u32_to_u16_method(0x0805_u32 | stage)?;
                    let m_806 = u32_to_u16_method(0x0806_u32 | stage)?;
                    let m_807 = u32_to_u16_method(0x0807_u32 | stage)?;
                    let m_904 = u32_to_u16_method(
                        0x0904_u32 | (((p4.wrapping_shr(28)) & 7).wrapping_shl(3)),
                    )?;
                    let m_803 = u32_to_u16_method(0x0803_u32 | stage)?;
                    let m_800 = u32_to_u16_method(0x0800_u32 | stage)?;
                    emit_one(out, m_805, p2.wrapping_shr(24));
                    emit_one(out, m_806, (p2 & 0x00FF_FFFF).wrapping_shl(8));
                    emit_one(out, m_807, (p4.wrapping_shr(9)) & 0x7F);
                    emit_one(out, 0x08E0, 0x1_0000);
                    emit_one(out, 0x08E1, p3.wrapping_shr(24));
                    emit_one(out, 0x08E2, (p3 & 0x00FF_FFFF).wrapping_shl(8));
                    emit_one(out, m_904, 0x11);
                    emit_one(out, m_803, p4 & 0x1FF);
                    emit_one(out, m_800, 1_u32 | stage);
                }
                consumed = 5;
            }
        }

        NativeMacroHleId::StateCache3 => {
            let (&p0, &p1, &p2) = (params.first()?, params.get(1)?, params.get(2)?);
            let d0 = dram_get(dram, 0x548)?;
            let d1 = dram_get(dram, 0x549)?;
            let d2 = dram_get(dram, 0x54A)?;
            if ((d0 ^ p0) | (d1 ^ p1) | (d2 ^ p2)) != 0 {
                if max_emitted_methods < 1 {
                    return None;
                }
                let _ = dram_set(dram, 0x548, p0);
                let _ = dram_set(dram, 0x549, p1);
                let _ = dram_set(dram, 0x54A, p2);
                emit_one(out, 0x04B2, 0x19);
            }
            consumed = 3;
        }

        NativeMacroHleId::SelectCachedConstBuffer => {
            if max_emitted_methods < 3 {
                return None;
            }
            let &p0 = params.first()?;
            let index = 0x53C_u32.checked_add(p0)? as usize;
            let address = dram_get(dram, index)?;
            let size = dram_get(dram, 0x543)?;
            emit_one(out, 0x08E0, size);
            emit_one(out, 0x08E1, address.wrapping_shr(24));
            emit_one(out, 0x08E2, (address & 0x00FF_FFFF).wrapping_shl(8));
            consumed = 1;
        }

        NativeMacroHleId::BlendMaskBits => {
            if max_emitted_methods < 9 {
                return None;
            }
            let &p0 = params.first()?;
            emit_one(out, 0x0671, 0);
            for i in 0..8_u16 {
                let shift = u32::from(i).saturating_add(8);
                emit_one(
                    out,
                    0x04D8_u16.saturating_add(i),
                    p0.wrapping_shr(shift) & 1,
                );
            }
            consumed = 1;
        }

        NativeMacroHleId::ScissorPairs => {
            if params.len() < 4 || max_emitted_methods < 8 {
                return None;
            }
            for i in 0..4_u16 {
                let &p = params.get(usize::from(i))?;
                let base = 0x0680_u16.saturating_add(i.saturating_mul(2));
                emit_one(out, base, p & 0x1FFF);
                emit_one(out, base.saturating_add(1), p.wrapping_shr(16) & 0x1FFF);
            }
            consumed = 4;
        }

        NativeMacroHleId::ViewportGuard => {
            let &p0 = params.first()?;
            let flag = p0 & 1;
            if flag != 0 && params.len() < 9 {
                return None;
            }
            let skip = dram_get(dram, 0x52D)?;
            let needed = if skip == 0 {
                if flag != 0 { 9 } else { 1 }
            } else {
                0
            };
            if max_emitted_methods < needed {
                return None;
            }
            let _ = dram_set(dram, 0x52E, p0);
            if flag != 0 {
                for i in 0..8_usize {
                    let v = *params.get(i.saturating_add(1))?;
                    let _ = dram_set(dram, 0x52F_usize.saturating_add(i), v);
                }
                if skip == 0 {
                    for i in 0..8_u16 {
                        let v = *params.get(usize::from(i).saturating_add(1))?;
                        emit_one(out, 0x0490_u16.saturating_add(i), v);
                    }
                }
            }
            if skip == 0 {
                emit_one(out, 0x0082, flag);
            }
            consumed = if flag != 0 { 9 } else { 1 };
        }

        NativeMacroHleId::RenderEnableMode => {
            if max_emitted_methods < 1 {
                return None;
            }
            let &p0 = params.first()?;
            emit_one(out, 0x0556, p0);
            consumed = 1;
        }

        NativeMacroHleId::ConditionalRender => {
            if max_emitted_methods < 1 {
                return None;
            }
            let (&p0, &p1, &p2) = (params.first()?, params.get(1)?, params.get(2)?);
            let bus = bus?;
            let addr = GpuVAddr::new(u64::from(p1 & 0xFF).wrapping_shl(32) | u64::from(p2));
            let mut raw = [0_u8; 24];
            if bus.read_gpu(addr, &mut raw).is_err() {
                return None;
            }
            let w0 = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            let w1 = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
            let w4 = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]);
            let w5 = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
            let differ = (w0 ^ w4) | (w1 ^ w5);
            emit_one(out, 0x0556, if differ != 0 { p0 ^ 1 } else { p0 });
            dma_reads = 1;
            consumed = 3;
        }

        NativeMacroHleId::SelectConstBufferOffset => {
            if max_emitted_methods < 4 {
                return None;
            }
            let &p0 = params.first()?;
            let address = dram_get(dram, 0x537)?;
            emit_one(out, 0x08E0, 0x0900);
            emit_one(out, 0x08E1, address.wrapping_shr(24));
            emit_one(out, 0x08E2, (address & 0x00FF_FFFF).wrapping_shl(8));
            emit_one(out, 0x08E3, p0.wrapping_shl(2));
            consumed = 1;
        }

        NativeMacroHleId::StageDisable => {
            let &p0 = params.first()?;
            let stage = p0 & 15;
            let enabled = dram_get(dram, 0x52C)? & (1_u32 << stage);
            if enabled != 0 && max_emitted_methods < 1 {
                return None;
            }
            let base = 0x500_usize.saturating_add((stage as usize).saturating_mul(4));
            let _ = dram_set(dram, base, 0);
            if enabled != 0 {
                let bits = ((p0.wrapping_shr(4)) & 7).wrapping_shl(4);
                let m = u32_to_u16_method(0x0800_u32 | bits)?;
                emit_one(out, m, bits);
            }
            consumed = 1;
        }

        NativeMacroHleId::RasterStateBits => {
            if max_emitted_methods < 1 {
                return None;
            }
            let mode = dram_get(dram, 0x52D)?;
            let word = if mode == 0 {
                let mut w = dram_get(dram, 0x507)?;
                if dram_get(dram, 0x508)? != 0 {
                    w = dram_get(dram, 0x50B)?;
                }
                if dram_get(dram, 0x50C)? != 0 {
                    w = dram_get(dram, 0x50F)?;
                }
                if dram_get(dram, 0x510)? != 0 {
                    w = dram_get(dram, 0x513)?;
                }
                w
            } else if mode == 2 {
                dram_get(dram, 0x523)?
            } else {
                dram_get(dram, 0x51F)?
            };
            let bit =
                |from: u32, to: u32| -> u32 { (word.wrapping_shr(from) & 1).wrapping_shl(to) };
            let mut value = bit(16, 0) | bit(17, 4);
            if (word.wrapping_shr(20) & 15) != 0 {
                value |= bit(20, 16) | bit(21, 20) | bit(22, 24) | bit(23, 28);
            }
            value |= bit(18, 8) | bit(19, 12);
            emit_one(out, 0x0650, value);
            consumed = 0;
        }

        NativeMacroHleId::InstancedIndexedDraw => {
            if params.len() < 6 {
                return None;
            }
            let (&p0, &p1, &instances, &p3, &p4, &p5) = (
                params.first()?,
                params.get(1)?,
                params.get(2)?,
                params.get(3)?,
                params.get(4)?,
                params.get(5)?,
            );
            if instances > MAX_HLE_INSTANCES {
                return None;
            }
            let expected = 7_usize.saturating_add((instances as usize).saturating_mul(3));
            if expected > max_emitted_methods {
                return None;
            }
            out.reserve(expected);
            emit_one(out, 0x05F7, p3);
            emit_one(out, 0x0446, p4);
            emit_one(out, 0x050D, p4);
            emit_one(out, 0x050E, p5);
            if instances != 0 {
                emit_draw_loop(out, p0, p1, instances);
            }
            emit_one(out, 0x0446, 0);
            emit_one(out, 0x050D, 0);
            emit_one(out, 0x050E, 0);
            consumed = 6;
        }

        NativeMacroHleId::DepthBoundsPack => {
            if max_emitted_methods < 2 {
                return None;
            }
            let (&p0, &p1) = (params.first()?, params.get(1)?);
            let limit = dram_get(dram, 0x53A)?;
            let top = p1.wrapping_shr(8) & 0x1FF;
            let _ = dram_set(dram, 0x538, p0);
            let _ = dram_set(dram, 0x539, top);
            let mut value = p0;
            if (limit.wrapping_shr(8) & 1) != 0 {
                let high = if limit.cast_signed() <= top.cast_signed() {
                    limit
                } else {
                    top
                };
                value = (p0 & 0x00FF_FFFF) | ((high & 0xFF).wrapping_shl(24));
            }
            emit_one(out, 0x00D8, value);
            emit_one(out, 0x00D9, p1 & 0xFF);
            consumed = 2;
        }

        NativeMacroHleId::DataRamWrite => {
            let (&p0, &p1) = (params.first()?, params.get(1)?);
            if (p0 as usize) >= TURING_MME_DRAM_WORDS {
                return None;
            }
            let _ = dram_set(dram, p0 as usize, p1);
            consumed = 2;
        }

        NativeMacroHleId::NoOp1 => {
            if params.is_empty() {
                return None;
            }
            consumed = 1;
        }

        NativeMacroHleId::TriggerFlag => {
            let &p0 = params.first()?;
            let any = dram_get(dram, 0x54B)? | p0;
            if any != 0 && max_emitted_methods < 1 {
                return None;
            }
            let _ = dram_set(dram, 0x54B, p0);
            if any != 0 {
                emit_one(out, 0x047D, 0);
            }
            consumed = 1;
        }

        NativeMacroHleId::VertexAttribFormats => {
            let &pairs = params.first()?;
            let prev = dram_get(dram, 0x54C)?;
            let pad = prev.wrapping_sub(pairs);
            let pad_pairs: u64 = if pad.cast_signed() > 0 {
                u64::from(pad)
            } else {
                0
            };
            let param_words = u64::from(pairs).checked_mul(2)?;
            let needed_params = param_words.checked_add(1)?;
            if needed_params > params.len() as u64 {
                return None;
            }
            let total_writes = u64::from(pairs).checked_add(pad_pairs)?.checked_mul(2)?;
            if !methods_fit(0x0458, total_writes, 1) {
                return None;
            }
            let total_usize = usize::try_from(total_writes).ok()?;
            if total_usize > max_emitted_methods {
                return None;
            }
            let param_words_usize = usize::try_from(param_words).ok()?;
            let pad_words_usize = usize::try_from(pad_pairs.checked_mul(2)?).ok()?;
            out.reserve(total_usize);
            let mut method: u16 = 0x0458;
            for i in 0..param_words_usize {
                let &v = params.get(i.saturating_add(1))?;
                emit_one(out, method, v);
                method = method.saturating_add(1);
            }
            let _ = dram_set(dram, 0x54C, pairs);
            for _ in 0..pad_words_usize {
                emit_one(out, method, 0x3A40_0040);
                method = method.saturating_add(1);
            }
            consumed = usize::try_from(needed_params).ok()?;
        }

        NativeMacroHleId::VertexStreams => {
            let &n0 = params.first()?;
            let n0_words = u64::from(n0).checked_mul(2)?;
            let header_len = n0_words.checked_add(3)?;
            if header_len > params.len() as u64 {
                return None;
            }
            let n1_idx = usize::try_from(n0_words.checked_add(1)?).ok()?;
            let bits_idx = usize::try_from(n0_words.checked_add(2)?).ok()?;
            let n1 = *params.get(n1_idx)?;
            let bits = *params.get(bits_idx)?;
            let n1_words = u64::from(n1).checked_mul(2)?;
            let total_params = header_len.checked_add(n1_words)?;
            if total_params > params.len() as u64 {
                return None;
            }
            let pad0 = dram_get(dram, 0x54D)?.wrapping_sub(n0);
            let pad0_pairs: u64 = if pad0.cast_signed() > 0 {
                u64::from(pad0)
            } else {
                0
            };
            let pad1 = dram_get(dram, 0x54E)?.wrapping_sub(n1);
            let pad1_pairs: u64 = if pad1.cast_signed() > 0 {
                u64::from(pad1)
            } else {
                0
            };
            let w0 = u64::from(n0).checked_add(pad0_pairs)?.checked_mul(2)?;
            let w1_703 = n1_words;
            let w1_620 = u64::from(n1).checked_add(pad1_pairs)?.checked_mul(2)?;
            if !methods_fit(0x0700, w0, 4)
                || !methods_fit(0x0703, w1_703, 4)
                || !methods_fit(0x0620, w1_620, 1)
            {
                return None;
            }
            let total_writes = w0.checked_add(w1_703)?.checked_add(w1_620)?;
            let total_usize = usize::try_from(total_writes).ok()?;
            if total_usize > max_emitted_methods {
                return None;
            }
            let n0_words_usize = usize::try_from(n0_words).ok()?;
            let pad0_words_usize = usize::try_from(pad0_pairs.checked_mul(2)?).ok()?;
            let n1_words_usize = usize::try_from(n1_words).ok()?;
            let pad1_words_usize = usize::try_from(pad1_pairs.checked_mul(2)?).ok()?;
            let base = usize::try_from(header_len).ok()?;

            out.reserve(total_usize);
            let mut method: u16 = 0x0700;
            for i in 0..n0_words_usize {
                let &v = params.get(i.saturating_add(1))?;
                emit_one(out, method, v);
                method = method.saturating_add(4);
            }
            let _ = dram_set(dram, 0x54D, n0);
            for _ in 0..pad0_words_usize {
                emit_one(out, method, 0);
                method = method.saturating_add(4);
            }
            method = 0x0703;
            for i in 0..n1_words_usize {
                let &v = params.get(base.saturating_add(i))?;
                emit_one(out, method, v);
                method = method.saturating_add(4);
            }
            method = 0x0620;
            let mut rest = bits;
            for _ in 0..n1 {
                emit_one(out, method, rest & 1);
                method = method.saturating_add(1);
                emit_one(out, method, rest.wrapping_shr(1) & 1);
                method = method.saturating_add(1);
                rest = rest.wrapping_shr(2);
            }
            let _ = dram_set(dram, 0x54E, n1);
            for _ in 0..pad1_words_usize {
                emit_one(out, method, 0);
                method = method.saturating_add(1);
            }
            consumed = usize::try_from(total_params).ok()?;
        }

        NativeMacroHleId::InstancedIndexedDrawCb => {
            if params.len() < 6 {
                return None;
            }
            let (&p0, &p1, &instances, &p3, &base_vertex, &base_instance) = (
                params.first()?,
                params.get(1)?,
                params.get(2)?,
                params.get(3)?,
                params.get(4)?,
                params.get(5)?,
            );
            if instances > MAX_HLE_INSTANCES {
                return None;
            }
            let expected = 13_usize.saturating_add((instances as usize).saturating_mul(3));
            if expected > max_emitted_methods {
                return None;
            }
            out.reserve(expected);
            emit_one(out, 0x05F7, p3);
            emit_one(out, 0x0446, base_vertex);
            emit_one(out, 0x050D, base_vertex);
            emit_one(out, 0x050E, base_instance);
            emit_one(out, 0x08E3, 0x0640);
            emit_one(out, 0x08E4, base_vertex);
            emit_one(out, 0x08E5, base_instance);
            if instances != 0 {
                emit_draw_loop(out, p0, p1, instances);
            }
            emit_one(out, 0x0446, 0);
            emit_one(out, 0x050D, 0);
            emit_one(out, 0x050E, 0);
            emit_one(out, 0x08E3, 0x0640);
            emit_one(out, 0x08E4, 0);
            emit_one(out, 0x08E5, 0);
            consumed = 6;
        }

        NativeMacroHleId::FlagLatch => {
            if max_emitted_methods < 1 {
                return None;
            }
            let &p0 = params.first()?;
            let old = dram_get(dram, 0x54F)?;
            let value = if old.wrapping_shl(16) != 0 { 1 } else { p0 & 1 };
            let _ = dram_set(dram, 0x54F, (old & 0xFFFF) | p0.wrapping_shl(16));
            emit_one(out, 0x054D, value);
            consumed = 1;
        }

        NativeMacroHleId::BitMaskSelect => {
            if max_emitted_methods < 1 {
                return None;
            }
            let &p0 = params.first()?;
            let mask = p0.wrapping_shr(16);
            let state = (dram_get(dram, 0x545)? & !mask) | (p0 & mask);
            let value = if dram_get(dram, 0x52D)? == 0 {
                let mut v = state & 1;
                if (state.wrapping_shr(5) & 1) != 0 {
                    v = state.wrapping_shr(4) & 1;
                }
                if (state.wrapping_shr(7) & 1) != 0 {
                    v = state.wrapping_shr(6) & 1;
                }
                v
            } else {
                state.wrapping_shr(8) & 1
            };
            let _ = dram_set(dram, 0x545, state);
            emit_one(out, 0x047C, value);
            consumed = 1;
        }

        NativeMacroHleId::ViewportGuardV2 => {
            let &p0 = params.first()?;
            let flag = p0 & 1;
            if flag != 0 && params.len() < 9 {
                return None;
            }
            let skip = dram_get(dram, 0x52D)?;
            let needed = if skip == 0 {
                if flag != 0 { 10 } else { 2 }
            } else {
                0
            };
            if max_emitted_methods < needed {
                return None;
            }
            let _ = dram_set(dram, 0x52E, p0);
            if flag != 0 {
                for i in 0..8_usize {
                    let v = *params.get(i.saturating_add(1))?;
                    let _ = dram_set(dram, 0x52F_usize.saturating_add(i), v);
                }
                if skip == 0 {
                    for i in 0..8_u16 {
                        let v = *params.get(usize::from(i).saturating_add(1))?;
                        emit_one(out, 0x0490_u16.saturating_add(i), v);
                    }
                }
            }
            if skip == 0 {
                emit_one(out, 0x0082, flag);
                emit_one(out, 0x047C, p0.wrapping_shr(4) & 1);
            }
            consumed = if flag != 0 { 9 } else { 1 };
        }

        NativeMacroHleId::ModeSwitchNoOpGuard => {
            let &p0 = params.first()?;
            if p0 != dram_get(dram, 0x52D)? {
                return None;
            }
            consumed = 1;
        }

        NativeMacroHleId::ModeSwitchFull => {
            let &p0 = params.first()?;
            if p0 == dram_get(dram, 0x52D)? {
                consumed = 1;
            } else {
                let r7 = dram_get(dram, 0x543)?;
                let (r2_base, r0_base, r1_base, r6_off, r8_off, r11_addr, r9_addr, vp_on, need) =
                    if p0 == 0 {
                        let vp_on = (dram_get(dram, 0x52E)? & 1) != 0;
                        let r11 = dram_get(dram, 0x53C)?;
                        let r9 = dram_get(dram, 0x53E)?;
                        let n = 1_usize
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x500)?)
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x508)?)
                            .saturating_add(if vp_on { 9 } else { 1 })
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x504)?)
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x510)?)
                            .saturating_add(emit_mode_switch_cbufs_count(dram, 0x00)?)
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x50C)?)
                            .saturating_add(emit_mode_switch_cbufs_count(dram, 0x40)?);
                        (0x504, 0x510, 0x50C, 0x00, 0x40, r11, r9, vp_on, n)
                    } else if p0 == 2 {
                        let r11 = dram_get(dram, 0x542)?;
                        let n = 13_usize
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x520)?)
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x524)?)
                            .saturating_add(emit_mode_switch_cbufs_count(dram, 0x60)?);
                        (0x520, 0x524, 0, 0x60, 0, r11, 0, false, n)
                    } else {
                        let r11 = dram_get(dram, 0x541)?;
                        let r9 = dram_get(dram, 0x542)?;
                        let n = 12_usize
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x518)?)
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x524)?)
                            .saturating_add(emit_mode_switch_cbufs_count(dram, 0x20)?)
                            .saturating_add(emit_mode_switch_stage_count(dram, 0x51C)?)
                            .saturating_add(emit_mode_switch_cbufs_count(dram, 0x60)?);
                        (0x518, 0x524, 0x51C, 0x20, 0x60, r11, r9, false, n)
                    };
                if need > max_emitted_methods {
                    return None;
                }
                out.reserve(need);
                let _ = dram_set(dram, 0x52D, p0);
                if p0 == 0 {
                    emit_one(out, 0x0453, 0);
                    let _ = dram_set(dram, 0x52C, 0x3F);
                    let _ = dram_set(dram, 0x528, 0);
                    let _ = dram_set(dram, 0x52A, 2);
                    let _ = dram_set(dram, 0x529, 0xF);
                    let _ = dram_set(dram, 0x52B, 0xF);
                    emit_mode_switch_stage(dram, 0x500, 0x0800, 0x00, out)?;
                    emit_mode_switch_stage(dram, 0x508, 0x0820, 0x20, out)?;
                    if vp_on {
                        emit_one(out, 0x0082, 1);
                        for i in 0..8_u16 {
                            let v = dram_get(dram, 0x52F_usize.saturating_add(usize::from(i)))?;
                            emit_one(out, 0x0490_u16.saturating_add(i), v);
                        }
                    } else {
                        emit_one(out, 0x0082, 0);
                    }
                } else if p0 == 2 {
                    emit_one(out, 0x0453, 1);
                    let _ = dram_set(dram, 0x52C, 0x320);
                    let _ = dram_set(dram, 0x528, 0xF);
                    let _ = dram_set(dram, 0x52A, 0xF);
                    let _ = dram_set(dram, 0x529, 0xF);
                    let _ = dram_set(dram, 0x52B, 0);
                    emit_one(out, 0x0830, 0x30);
                    emit_one(out, 0x0800, 0);
                    emit_one(out, 0x0820, 0x20);
                    emit_one(out, 0x0082, 1);
                    for i in 0..8_u16 {
                        emit_one(out, 0x0490_u16.saturating_add(i), 0);
                    }
                } else {
                    emit_one(out, 0x0453, 1);
                    let _ = dram_set(dram, 0x52C, 0x2E0);
                    let _ = dram_set(dram, 0x528, 0xF);
                    let _ = dram_set(dram, 0x52A, 0xF);
                    let _ = dram_set(dram, 0x529, 0);
                    let _ = dram_set(dram, 0x52B, 2);
                    emit_one(out, 0x0800, 0);
                    emit_one(out, 0x0820, 0x20);
                    emit_one(out, 0x0082, 1);
                    for i in 0..8_u16 {
                        emit_one(out, 0x0490_u16.saturating_add(i), 0);
                    }
                }
                emit_mode_switch_stage(dram, r2_base, 0x0810, 0x10, out)?;
                emit_mode_switch_stage(dram, r0_base, 0x0840, 0x40, out)?;
                emit_mode_switch_cbufs(dram, r7, r11_addr, r6_off, 0x0904, out)?;
                if p0 != 2 {
                    emit_mode_switch_stage(dram, r1_base, 0x0830, 0x30, out)?;
                    emit_mode_switch_cbufs(dram, r7, r9_addr, r8_off, 0x0914, out)?;
                }
                consumed = 1;
            }
        }

        NativeMacroHleId::ComputeI2mUpload => {
            let (&p0, &p1, &p2) = (params.first()?, params.get(1)?, params.get(2)?);
            let pair_count = usize::try_from(p0.wrapping_shr(3) & 0x1FFF).ok()?;
            let tail_words = pair_count.checked_mul(2)?;
            let needed_params = 3_usize.checked_add(tail_words)?;
            if params.len() < needed_params {
                return None;
            }
            let needed_emits = 9_usize.checked_add(tail_words)?;
            if needed_emits > max_emitted_methods {
                return None;
            }
            let d20 = dram_get(dram, 0x20)?;
            let d21 = dram_get(dram, 0x21)?;
            let d22 = dram_get(dram, 0x22)?;
            let line_len = (p0.wrapping_shr(3) & 0x1FFF)
                .wrapping_add(2)
                .wrapping_shl(3);
            out.reserve(needed_emits);
            emit_one(out, 0x0060, line_len);
            emit_one(out, 0x0061, 1);
            emit_one(out, 0x0062, p1);
            emit_one(out, 0x0063, p2);
            emit_one(out, 0x006C, 0x41);
            emit_one(out, 0x006D, p0.wrapping_shr(16) & 0xFFFF);
            emit_one(out, 0x006D, d20);
            emit_one(out, 0x006D, d21);
            emit_one(out, 0x006D, d22);
            if let Some(tail) = params.get(3..needed_params) {
                for &w in tail {
                    emit_one(out, 0x006D, w);
                }
            }
            consumed = needed_params;
        }

        NativeMacroHleId::ComputeLoadInlineQmd => {
            if params.len() < 53 || max_emitted_methods < 65 {
                return None;
            }
            let r3 = dram_get(dram, 0x2C)?;
            // Instruction `0x3f` uses predicate `TTUU` on `r3`: ALU0 (`r2 = 0`) executes when
            // `r3 == 0` (`mask_false`) and is suppressed when `r3 != 0` (`mask_true`).
            let r2 = if r3 == 0 { 0 } else { dram_get(dram, 0x20)? };
            let r1 = dram_get(dram, 0x21)?;
            let r0 = dram_get(dram, 0x22)?;
            let d23 = dram_get(dram, 0x23)?;
            let d24 = dram_get(dram, 0x24)?;
            let d25 = dram_get(dram, 0x25)?;
            let d26 = dram_get(dram, 0x26)?;
            out.reserve(65);
            let mut m: u16 = 0x00C7;
            for &w in params.get(0..13)? {
                emit_one(out, m, w);
                m = m.saturating_add(1);
            }
            emit_one(out, 0x00D4, r2);
            emit_one(out, 0x00D5, r1);
            emit_one(out, 0x00D6, r0);
            emit_one(out, 0x00D7, *params.get(13)?);
            m = 0x00D8;
            for &w in params.get(14..26)? {
                emit_one(out, m, w);
                m = m.saturating_add(1);
            }
            emit_one(out, 0x00E4, d23);
            emit_one(out, 0x00E5, d24);
            emit_one(out, 0x00E6, d25);
            emit_one(out, 0x00E7, d26);
            m = 0x00E8;
            for &w in params.get(26..50)? {
                emit_one(out, m, w);
                m = m.saturating_add(1);
            }
            emit_one(out, 0x0100, *params.get(50)?);
            emit_one(out, 0x0101, 0);
            emit_one(out, 0x0102, 0);
            emit_one(out, 0x0103, 0);
            emit_one(out, 0x0104, 0);
            emit_one(out, 0x0105, 0);
            emit_one(out, 0x0106, *params.get(51)?);
            emit_one(out, 0x0107, *params.get(52)?);
            consumed = 53;
        }

        NativeMacroHleId::ComputeDispatchQmd => {
            if params.len() < 4 || max_emitted_methods < 18 {
                return None;
            }
            let (&p0, &p1, &p2, &p3) = (
                params.first()?,
                params.get(1)?,
                params.get(2)?,
                params.get(3)?,
            );
            let r5 = dram_get(dram, 0x27)?;
            let r1 = (p2 & 0xFF)
                | ((p2.wrapping_shr(24) & 0x7F).wrapping_shl(20))
                | ((p2.wrapping_shr(31) & 1).wrapping_shl(30));
            let r4 = (p2.wrapping_shr(8) & 0xFF).wrapping_add(r5);
            let r3 = (p2.wrapping_shr(16) & 0xFF).wrapping_add(r5);
            let r4_hi = r4.wrapping_shr(24);
            let r4_lo_shifted = (r4 & 0x00FF_FFFF).wrapping_shl(8);
            out.reserve(18);
            emit_one(out, 0x0060, 4);
            emit_one(out, 0x0061, 1);
            emit_one(out, 0x0062, r4_hi);
            emit_one(out, 0x0063, 0x68 | r4_lo_shifted);
            emit_one(out, 0x006C, 0x1041);
            emit_one(out, 0x006D, p0);
            emit_one(out, 0x0060, 0xC);
            emit_one(out, 0x0061, 1);
            emit_one(out, 0x0062, r4_hi);
            emit_one(out, 0x0063, 0xD0 | r4_lo_shifted);
            emit_one(out, 0x006C, 0x1041);
            emit_one(out, 0x006D, p1);
            emit_one(out, 0x006D, r1);
            emit_one(out, 0x006D, p3);
            emit_one(out, 0x00AD, r3);
            emit_one(out, 0x00B0, 3);
            emit_one(out, 0x00AD, r4);
            let _ = dram_set(dram, 0x390, r3);
            emit_one(out, 0x00B0, 7);
            consumed = 4;
        }

        NativeMacroHleId::ClearSurfaceBankLoop => {
            let &p0 = params.first()?;
            let bank = u16::try_from(p0.wrapping_shr(6) & 0xF).ok()?;
            let reg = 0x0206_u16.wrapping_add(bank.wrapping_shl(4));
            if !regs.is_known(reg) {
                return None;
            }
            let count = regs.read_reg(reg);
            let count_usize = usize::try_from(count).ok()?;
            if count_usize > max_emitted_methods {
                return None;
            }
            out.reserve(count_usize);
            for i in 0..count {
                emit_one(out, 0x0674, p0.wrapping_add(i.wrapping_mul(0x0400)));
            }
            consumed = 1;
        }

        NativeMacroHleId::ClearSurfaceRegLoop => {
            let &p0 = params.first()?;
            if !regs.is_known(0x048C) {
                return None;
            }
            let count = regs.read_reg(0x048C);
            let count_usize = usize::try_from(count).ok()?;
            if count_usize > max_emitted_methods {
                return None;
            }
            out.reserve(count_usize);
            for i in 0..count {
                emit_one(out, 0x0674, p0.wrapping_add(i.wrapping_mul(0x0400)));
            }
            consumed = 1;
        }

        NativeMacroHleId::ClearSurfaceCountLoop => {
            let (&p0, &count) = (params.first()?, params.get(1)?);
            if count == 0 {
                return None;
            }
            let count_usize = usize::try_from(count).ok()?;
            if count_usize > max_emitted_methods {
                return None;
            }
            out.reserve(count_usize);
            for i in 0..count {
                emit_one(out, 0x0674, p0.wrapping_add(i.wrapping_mul(0x0400)));
            }
            consumed = 2;
        }

        NativeMacroHleId::ClearReportFlagged => {
            if dram_get(dram, 0x544)? == 1 {
                if max_emitted_methods < 4 {
                    return None;
                }
                emit_one(out, 0x00BF, 1);
                emit_one(out, 0x00DB, 1);
                emit_one(out, 0x054C, 2);
                emit_one(out, 0x00DB, 0);
            }
            consumed = 0;
        }

        NativeMacroHleId::ArraysDrawZeroTopo => {
            if max_emitted_methods < 4 {
                return None;
            }
            let (&count, &first) = (params.first()?, params.get(1)?);
            emit_one(out, 0x0586, 0);
            emit_one(out, 0x035D, first);
            emit_one(out, 0x035E, count);
            emit_one(out, 0x0585, 0);
            consumed = 2;
        }

        NativeMacroHleId::ArraysDraw => {
            if max_emitted_methods < 4 {
                return None;
            }
            let (&topo, &first, &count) = (params.first()?, params.get(1)?, params.get(2)?);
            emit_one(out, 0x0586, topo);
            emit_one(out, 0x035D, first);
            emit_one(out, 0x035E, count);
            emit_one(out, 0x0585, 0);
            consumed = 3;
        }

        NativeMacroHleId::InstancedArraysDraw => {
            let (&topo, &count, &instances, &first, &base_instance) = (
                params.first()?,
                params.get(1)?,
                params.get(2)?,
                params.get(3)?,
                params.get(4)?,
            );
            if instances > MAX_HLE_INSTANCES {
                return None;
            }
            let expected = 3_usize.saturating_add((instances as usize).saturating_mul(3));
            if expected > max_emitted_methods {
                return None;
            }
            out.reserve(expected);
            emit_one(out, 0x035D, first);
            emit_one(out, 0x050E, base_instance);
            if instances != 0 {
                emit_arrays_draw_loop(out, topo, count, instances);
            }
            emit_one(out, 0x050E, 0);
            consumed = 5;
        }

        NativeMacroHleId::InstancedArraysDrawCb => {
            let (&topo, &count, &instances, &first, &base_instance) = (
                params.first()?,
                params.get(1)?,
                params.get(2)?,
                params.get(3)?,
                params.get(4)?,
            );
            if instances > MAX_HLE_INSTANCES {
                return None;
            }
            let expected = 7_usize.saturating_add((instances as usize).saturating_mul(3));
            if expected > max_emitted_methods {
                return None;
            }
            out.reserve(expected);
            emit_one(out, 0x035D, first);
            emit_one(out, 0x050E, base_instance);
            emit_one(out, 0x08E3, 0x0644);
            emit_one(out, 0x08E4, base_instance);
            if instances != 0 {
                emit_arrays_draw_loop(out, topo, count, instances);
            }
            emit_one(out, 0x050E, 0);
            emit_one(out, 0x08E3, 0x0644);
            emit_one(out, 0x08E4, 0);
            consumed = 5;
        }

        NativeMacroHleId::TriggerFlagOr => {
            let &p0 = params.first()?;
            if (dram_get(dram, 0x54B)? | p0) != 0 {
                if max_emitted_methods < 1 {
                    return None;
                }
                emit_one(out, 0x047D, 0);
            }
            consumed = 1;
        }

        NativeMacroHleId::ClipMsaaMask7 => {
            if max_emitted_methods < 7 {
                return None;
            }
            let (&p0, &p1, &p2) = (params.first()?, params.get(1)?, params.get(2)?);
            emit_one(out, 0x03FD, p0);
            emit_one(out, 0x03FE, p1);
            emit_one(out, 0x0574, p2);
            emit_one(out, 0x0487, 0x0FAC_6881);
            emit_one(out, 0x0380, 0);
            emit_one(out, 0x0651, 1);
            emit_one(out, 0x0680, 0x1111);
            consumed = 3;
        }

        NativeMacroHleId::RtBlendMaskEnable => {
            if max_emitted_methods < 4 {
                return None;
            }
            let (&p0, &p1, &p2) = (params.first()?, params.get(1)?, params.get(2)?);
            let en = p0 & 1;
            let rt = (p0.wrapping_shr(4)) & 0xF;
            let base = u32_to_u16_method(0x0A80_u32 | (rt.wrapping_shl(2)))?;
            let old = dram_get(dram, 0x54F)?;
            let next = (old & !(1_u32 << rt)) | (en << rt);
            let _ = dram_set(dram, 0x54F, next);
            emit_one(out, base, en);
            emit_one(out, base.wrapping_add(1), p1);
            emit_one(out, base.wrapping_add(2), p2);
            emit_one(out, 0x054D, u32::from((next & 0x1_FFFF) != 0));
            consumed = 3;
        }
    }

    Some(HleRunOutcome {
        methods_emitted: out.len().saturating_sub(start_out),
        consumed_params: consumed,
        fifo_dma_reads: dma_reads,
    })
}
