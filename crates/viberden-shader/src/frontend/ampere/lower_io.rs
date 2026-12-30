//! Ampere `SM_86`/`SM_87` move, select, uniform/special registers, warp ops, and attribute I/O
//! lowering (`MOV`/`MOV32I`, `UMOV`, `SEL`/`FSEL`/`USEL`, `S2R`/`S2UR`, `R2UR`, `CS2R`, `P2R`/`R2P`,
//! `UP2UR`/`UR2UP`, `B2R`/`R2B`, `VOTE`/`VOTEU`, `SHFL`, `REDUX`, `MATCH`, `ALD`, `IPA`, `AST`,
//! `OUT`, `ISBERD`, `ISBEWR`, and fragment `EXIT` outputs).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_move,ops_attr,ops_misc,ops_memory}.cpp`.

use crate::contract::{ShaderError, ShaderStage, VertexInputType};
use crate::frontend::ampere::decode::{
    AmpereGuard, AmpereInsn, OperandKind, PRED_PT, REG_RZ, UREG_URZ, extract_source,
    extract_wide_slot,
};
use crate::frontend::ampere::lower::AmpereLowerCtx;
use crate::frontend::ampere::passthrough::VIEWPORT_MASK_OFFSET;
use crate::header::PixelImap;
use crate::ir::{AttrId, CmpOp, Inst, IrType, ShuffleMode, SysVal, ValueId, VoteOp};

/// Index into the shading-rate table of the primitive (`VprsTableIndex`). It only chooses how
/// coarsely fragments are shaded; shading every pixel is the finest rate the guest could ask for.
const SHADING_RATE_TABLE_INDEX: u32 = 0x5C;

pub(super) fn attr_from_byte_offset(byte_offset: u32, insn_offset: u32) -> Result<AttrId, ShaderError> {
    if !byte_offset.is_multiple_of(4) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "Ampere unaligned attribute byte offset",
        });
    }
    if byte_offset == 0x60 {
        return Ok(AttrId::PrimitiveId);
    }
    if byte_offset == 0x64 {
        return Ok(AttrId::Layer);
    }
    if byte_offset == 0x68 {
        return Ok(AttrId::ViewportIndex);
    }
    if byte_offset == 0x6C {
        return Ok(AttrId::PointSize);
    }
    if (0x70..=0x7C).contains(&byte_offset) {
        let comp = u8::try_from(byte_offset.saturating_sub(0x70) / 4).unwrap_or(0);
        return Ok(AttrId::Position(comp));
    }
    if (0x80..=0x27C).contains(&byte_offset) {
        let rel = byte_offset.saturating_sub(0x80) / 4;
        let loc = u8::try_from(rel / 4).unwrap_or(0);
        let comp = u8::try_from(rel % 4).unwrap_or(0);
        return Ok(AttrId::Generic(loc, comp));
    }
    if (0x2C0..=0x2DC).contains(&byte_offset) {
        let idx = u8::try_from(byte_offset.saturating_sub(0x2C0) / 4).unwrap_or(0);
        return Ok(AttrId::ClipDistance(idx));
    }
    if byte_offset == 0x2E0 {
        return Ok(AttrId::PointCoord(0));
    }
    if byte_offset == 0x2E4 {
        return Ok(AttrId::PointCoord(1));
    }
    if byte_offset == 0x2F0 {
        return Ok(AttrId::TessCoord(0));
    }
    if byte_offset == 0x2F4 {
        return Ok(AttrId::TessCoord(1));
    }
    Err(ShaderError::UnsupportedFeature {
        offset: insn_offset,
        detail: "Ampere unsupported attribute byte offset",
    })
}

fn patch_from_byte_offset(byte_offset: u32, insn_offset: u32) -> Result<AttrId, ShaderError> {
    if !byte_offset.is_multiple_of(4) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "Ampere unaligned patch attribute byte offset",
        });
    }
    if (0x00..=0x0C).contains(&byte_offset) {
        let idx = u8::try_from(byte_offset / 4).unwrap_or(0);
        return Ok(AttrId::TessLevelOuter(idx));
    }
    if (0x10..=0x14).contains(&byte_offset) {
        let idx = u8::try_from(byte_offset.saturating_sub(0x10) / 4).unwrap_or(0);
        return Ok(AttrId::TessLevelInner(idx));
    }
    if (0x18..=0x1F4).contains(&byte_offset) {
        let rel = byte_offset.saturating_sub(0x18) / 4;
        let slot = u8::try_from(rel / 4).unwrap_or(0);
        let comp = u8::try_from(rel % 4).unwrap_or(0);
        return Ok(AttrId::PatchGeneric(slot, comp));
    }
    Err(ShaderError::UnsupportedFeature {
        offset: insn_offset,
        detail: "Ampere unsupported patch attribute byte offset",
    })
}

impl AmpereLowerCtx<'_> {
    pub(super) fn emit_fragment_outputs(&mut self) {
        if self.header.stage != ShaderStage::Fragment {
            return;
        }
        let mut reg_idx = 0u8;
        for rt in 0u8..8u8 {
            let mask = self.header.ps_render_target_mask(rt);
            if mask == 0 {
                continue;
            }
            for comp in 0u8..4u8 {
                if ((mask >> comp) & 1) != 0 {
                    let val = self.read_f32(reg_idx);
                    self.emit(
                        None,
                        Inst::StoreAttr {
                            attr: AttrId::ColorTarget(rt, comp),
                            value: val,
                        },
                    );
                }
                reg_idx = reg_idx.saturating_add(1);
            }
        }
        if self.header.ps_omap_sample_mask {
            let val = self.read_u32(reg_idx);
            self.emit(
                None,
                Inst::StoreAttr {
                    attr: AttrId::SampleMask,
                    value: val,
                },
            );
        }
        if self.header.ps_omap_depth {
            let val = self.read_f32(reg_idx.saturating_add(1));
            self.emit(
                None,
                Inst::StoreAttr {
                    attr: AttrId::FragDepth,
                    value: val,
                },
            );
        }
    }

    pub(super) fn lower_mov(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src = if insn.form() == 1 {
            crate::frontend::ampere::decode::Operand {
                kind: OperandKind::Reg(u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ)),
                abs: false,
                negate: false,
            }
        } else {
            extract_wide_slot(insn, false)?
        };
        let orig = self.operand_origin(src);
        let val = self.eval_operand_u32(src, insn.offset)?;
        self.write_u32_with_origin(dst, val, guard, orig);
        Ok(())
    }

    pub(super) fn lower_umov(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let dst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
        if insn.op12() == 0x882 {
            let imm = self.const_u32(insn.words[1]);
            self.write_ur(dst, imm, guard);
        } else {
            let src = u8::try_from(insn.bits(32, 6)).unwrap_or(UREG_URZ);
            let orig = self.ureg_origin(src);
            let val = self.read_ur(src);
            self.write_ur_with_origin(dst, val, guard, orig);
        }
    }

    pub(super) fn lower_sel(
        &mut self,
        insn: &AmpereInsn,
        floating: bool,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(REG_RZ);
        let a = extract_source(insn, 0, uniform, floating)?;
        let b = extract_source(insn, 1, uniform, floating)?;
        let pred_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let pred_neg = insn.bits(90, 1) != 0;
        let (op_a, op_b) = if floating {
            let fa = self.eval_operand_f32(a, true, insn.offset)?;
            let fb = self.eval_operand_f32(b, true, insn.offset)?;
            (
                self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(fa)),
                self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(fb)),
            )
        } else {
            (
                self.eval_operand_u32(a, insn.offset)?,
                self.eval_operand_u32(b, insn.offset)?,
            )
        };
        let cond = self.read_pred_dp(pred_idx, pred_neg, uniform);
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond,
                if_true: op_a,
                if_false: op_b,
                ty: IrType::U32,
            },
        );
        let orig = match (self.operand_origin(a), self.operand_origin(b)) {
            (Some(oa), Some(ob)) if oa == ob => Some(oa),
            _ => None,
        };
        self.write_dst_with_origin(dst, res, uniform, guard, orig);
        Ok(())
    }

    pub(super) fn lower_cs2r(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let wide = insn.bits(80, 1) != 0;
        let zero = self.const_u32(0);
        self.write_u32(dst, zero, guard);
        if wide && dst < 254 {
            self.write_u32(dst.saturating_add(1), zero, guard);
        }
    }

    /// Returns `raw_lane & !31` on Wave64+ hosts so 32-lane guest warp shuffles stay inside their
    /// active 32-lane partition; returns `None` on Wave32 hosts.
    pub(super) fn warp_partition_base(&mut self) -> Option<ValueId> {
        if self.config.device_caps.subgroup_size > 32 {
            let raw = self.emit(
                Some(IrType::U32),
                Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
            );
            let mask = self.const_u32(!31u32);
            Some(self.emit(Some(IrType::U32), Inst::BitAnd(raw, mask)))
        } else {
            None
        }
    }

    /// Returns the 0..31 guest warp lane ID (`raw_lane & 31` on Wave64+ hosts).
    pub(super) fn guest_lane_id(&mut self) -> ValueId {
        if self.is_mesh_pipeline_stage() {
            // One warp runs the whole workgroup, so the lane is the thread.
            return self.emit(
                Some(IrType::U32),
                Inst::LoadSysVal(SysVal::LocalInvocationId(0)),
            );
        }
        let raw = self.emit(
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        if self.config.device_caps.subgroup_size > 32 {
            let c31 = self.const_u32(31);
            self.emit(Some(IrType::U32), Inst::BitAnd(raw, c31))
        } else {
            raw
        }
    }

    /// Emits `SubgroupShuffle(Idx)` for a 0..31 guest lane, offsetting into the active 32-lane
    /// partition on Wave64+ hosts when `part_base` is `Some`.
    pub(super) fn shuffle_idx_in_warp(
        &mut self,
        value: ValueId,
        guest_lane: ValueId,
        part_base: Option<ValueId>,
    ) -> ValueId {
        let host_lane = match part_base {
            Some(base) => self.emit(Some(IrType::U32), Inst::IAdd(guest_lane, base)),
            None => guest_lane,
        };
        self.emit(
            Some(IrType::U32),
            Inst::SubgroupShuffle {
                mode: ShuffleMode::Idx,
                value,
                lane_or_delta: host_lane,
            },
        )
    }

    pub(super) fn lower_s2r(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(REG_RZ);
        let special = insn.bits(72, 8);
        let val = match special {
            0 => self.guest_lane_id(),
            17 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::InvocationId)),
            18 => {
                let bits = if self.config.y_negate {
                    (-1.0f32).to_bits()
                } else {
                    1.0f32.to_bits()
                };
                self.const_u32(bits)
            }
            19 => self.emit(
                Some(IrType::U32),
                Inst::LoadSysVal(SysVal::HelperInvocation),
            ),
            28 => self.const_u32(0),
            29 => match self.header.stage {
                ShaderStage::Geometry => {
                    let verts = self
                        .program
                        .geometry
                        .map_or(3, |g| g.input_topology.vertex_count());
                    self.const_u32(verts << 16)
                }
                ShaderStage::TessControl | ShaderStage::TessEval => {
                    let pv = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::PatchVertices));
                    let c16 = self.const_u32(16);
                    self.emit(Some(IrType::U32), Inst::Shl(pv, c16))
                }
                _ => self.const_u32(0x00FF_0000),
            },
            30 | 31 => self.const_u32(1.0f32.to_bits()),
            32 => {
                let tx = self.emit(
                    Some(IrType::U32),
                    Inst::LoadSysVal(SysVal::LocalInvocationId(0)),
                );
                let ty = self.emit(
                    Some(IrType::U32),
                    Inst::LoadSysVal(SysVal::LocalInvocationId(1)),
                );
                let tz = self.emit(
                    Some(IrType::U32),
                    Inst::LoadSysVal(SysVal::LocalInvocationId(2)),
                );
                let c16 = self.const_u32(16);
                let c26 = self.const_u32(26);
                let shifted_y = self.emit(Some(IrType::U32), Inst::Shl(ty, c16));
                let shifted_z = self.emit(Some(IrType::U32), Inst::Shl(tz, c26));
                let xy = self.emit(Some(IrType::U32), Inst::BitOr(tx, shifted_y));
                self.emit(Some(IrType::U32), Inst::BitOr(xy, shifted_z))
            }
            33 => self.emit(
                Some(IrType::U32),
                Inst::LoadSysVal(SysVal::LocalInvocationId(0)),
            ),
            34 => self.emit(
                Some(IrType::U32),
                Inst::LoadSysVal(SysVal::LocalInvocationId(1)),
            ),
            35 => self.emit(
                Some(IrType::U32),
                Inst::LoadSysVal(SysVal::LocalInvocationId(2)),
            ),
            37 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::WorkgroupId(0))),
            38 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::WorkgroupId(1))),
            39 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::WorkgroupId(2))),
            56 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::SubgroupEqMask)),
            57 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::SubgroupLtMask)),
            58 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::SubgroupLeMask)),
            59 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::SubgroupGtMask)),
            60 => self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::SubgroupGeMask)),
            // Shading rate: every fragment is 1x1 (width in byte 1, height in byte 2) without
            // variable-rate shading.
            132 => self.const_u32(0x0001_0100),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere unsupported S2R/S2UR special register",
                });
            }
        };
        self.write_dst(dst, val, uniform, guard);
        Ok(())
    }

    pub(super) fn lower_r2ur(&mut self, insn: &AmpereInsn, raw_guard: AmpereGuard) {
        let dst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
        let src = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let guard_val = self.read_pred(raw_guard.index, raw_guard.negated);
        let ballot = self.emit(Some(IrType::U32), Inst::SubgroupBallot { pred: guard_val });
        let zero = self.const_u32(0);
        let neg_ballot = self.emit(Some(IrType::U32), Inst::ISub(zero, ballot));
        let lowest = self.emit(Some(IrType::U32), Inst::BitAnd(ballot, neg_ballot));
        let lane = self.emit(Some(IrType::U32), Inst::FindUMsb(lowest));
        let src_val = self.read_u32(src);
        let part_base = self.warp_partition_base();
        let val = self.shuffle_idx_in_warp(src_val, lane, part_base);
        let orig = self.reg_origin(src);
        // Without a lane to read from, the instruction does not run.
        let any_lane = (!raw_guard.is_always_true()).then(|| {
            self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: ballot,
                    rhs: zero,
                },
            )
        });
        self.write_ur_with_origin(dst, val, any_lane, orig);
    }

    pub(super) fn lower_p2r(&mut self, insn: &AmpereInsn, uniform: bool, guard: Option<ValueId>) {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(REG_RZ);
        let src = u8::try_from(insn.bits(24, if uniform { 6 } else { 8 })).unwrap_or(REG_RZ);
        let mask = insn.bits(32, 7);
        let byte_idx = insn.bits(76, 2);
        let shift_base = byte_idx.saturating_mul(8);
        let mut insert = self.const_u32(0);
        let zero = self.const_u32(0);
        for bit_idx in 0..7u8 {
            if ((mask >> bit_idx) & 1) == 0 {
                continue;
            }
            let p = self.read_pred_dp(bit_idx, false, uniform);
            let one_bit = self.const_u32(1u32 << (shift_base.saturating_add(u32::from(bit_idx))));
            let chosen = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: p,
                    if_true: one_bit,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            insert = self.emit(Some(IrType::U32), Inst::BitOr(insert, chosen));
        }
        let shifted_mask = mask << shift_base;
        let keep_mask = self.const_u32(!shifted_mask);
        let old = if uniform {
            self.read_ur(src)
        } else {
            self.read_u32(src)
        };
        let kept = self.emit(Some(IrType::U32), Inst::BitAnd(old, keep_mask));
        let res = self.emit(Some(IrType::U32), Inst::BitOr(kept, insert));
        self.write_dst(dst, res, uniform, guard);
    }

    pub(super) fn lower_r2p(&mut self, insn: &AmpereInsn, uniform: bool, guard: Option<ValueId>) {
        let src = u8::try_from(insn.bits(24, if uniform { 6 } else { 8 })).unwrap_or(REG_RZ);
        let mask = insn.bits(32, 7);
        let byte_idx = insn.bits(76, 2);
        let val = if uniform {
            self.read_ur(src)
        } else {
            self.read_u32(src)
        };
        let zero = self.const_u32(0);
        let cnt1 = self.const_u32(1);
        for bit_idx in 0..7u8 {
            if ((mask >> bit_idx) & 1) == 0 {
                continue;
            }
            let bit_off = self.const_u32(
                byte_idx
                    .saturating_mul(8)
                    .saturating_add(u32::from(bit_idx)),
            );
            let extracted = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: val,
                    offset: bit_off,
                    count: cnt1,
                    signed: false,
                },
            );
            let is_set = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: extracted,
                    rhs: zero,
                },
            );
            self.write_pred_dp(bit_idx, is_set, uniform, guard);
        }
    }

    /// `B2R` / `R2B` / `BMOV` / `BCLEAR` (`0x355`, `0x356`, `0x91C`, `0x91F`): barrier state moves.
    pub(super) fn lower_bmov(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        if matches!(insn.op12(), 0x355 | 0x91C) {
            let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
            let zero = self.const_u32(0);
            self.write_u32(dst, zero, guard);
        }
    }

    pub(super) fn lower_vote(
        &mut self,
        insn: &AmpereInsn,
        uniform: bool,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, if uniform { 6 } else { 8 })).unwrap_or(REG_RZ);
        let vote_mode = insn.bits(72, 2);
        let pred_dst = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let pred_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let pred_neg = insn.bits(90, 1) != 0;
        let op = match vote_mode {
            0 => VoteOp::All,
            1 => VoteOp::Any,
            2 => VoteOp::Eq,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere unsupported VOTE mode",
                });
            }
        };
        let src_p = self.read_pred(pred_idx, pred_neg);
        let zero_reg = if uniform { UREG_URZ } else { REG_RZ };
        if dst != zero_reg {
            let ballot = self.emit(Some(IrType::U32), Inst::SubgroupBallot { pred: src_p });
            self.write_dst(dst, ballot, uniform, guard);
        }
        if pred_dst != PRED_PT {
            let v = self.emit(Some(IrType::U1), Inst::SubgroupVote { op, pred: src_p });
            self.write_pred_dp(pred_dst, v, uniform, guard);
        }
        Ok(())
    }

    pub(super) fn lower_shfl(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let reg_lane = matches!(insn.op12(), 0x389 | 0x589);
        let reg_mask = matches!(insn.op12(), 0x389 | 0x989);
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);

        let lane_val = if reg_lane {
            let r = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
            self.read_u32(r)
        } else {
            self.const_u32(insn.bits(53, 5))
        };
        let mode = match insn.bits(58, 2) {
            0 => ShuffleMode::Idx,
            1 => ShuffleMode::Up,
            2 => ShuffleMode::Down,
            _ => ShuffleMode::Bfly,
        };
        let pred_dst = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let val = self.read_u32(src);

        let c31 = self.const_u32(31);
        // The mask holds the clamp in bits 0..=4 and the segment in bits 8..=12.
        let (seg_mask, not_seg_mask, clamp_masked) = if reg_mask {
            let r = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
            let mask = self.read_u32(r);
            let c8 = self.const_u32(8);
            let clamp = self.emit(Some(IrType::U32), Inst::BitAnd(mask, c31));
            let shifted = self.emit(Some(IrType::U32), Inst::ShrU(mask, c8));
            let seg = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, c31));
            let ones = self.const_u32(u32::MAX);
            let not_seg = self.emit(Some(IrType::U32), Inst::BitXor(seg, ones));
            let clamp_masked = self.emit(Some(IrType::U32), Inst::BitAnd(clamp, not_seg));
            (seg, not_seg, clamp_masked)
        } else {
            let mask = insn.bits(40, 13);
            let seg = (mask >> 8) & 0x1F;
            (
                self.const_u32(seg),
                self.const_u32(!seg),
                self.const_u32((mask & 0x1F) & !seg),
            )
        };
        let raw_lane_id = self.emit(
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let guest_lane = if self.config.device_caps.subgroup_size > 32 {
            self.emit(Some(IrType::U32), Inst::BitAnd(raw_lane_id, c31))
        } else {
            raw_lane_id
        };
        let min_tid = self.emit(Some(IrType::U32), Inst::BitAnd(guest_lane, seg_mask));
        let max_tid = self.emit(Some(IrType::U32), Inst::BitOr(min_tid, clamp_masked));
        let lane_arg = self.emit(Some(IrType::U32), Inst::BitAnd(lane_val, c31));

        let (in_range, shuffle_arg) = match mode {
            ShuffleMode::Idx => {
                let lhs = self.emit(Some(IrType::U32), Inst::BitAnd(lane_arg, not_seg_mask));
                let src_tid = self.emit(Some(IrType::U32), Inst::BitOr(lhs, min_tid));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Le,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                // On Wave64+ hosts, offset guest lane into the active 32-lane partition.
                let host_tid = if self.config.device_caps.subgroup_size > 32 {
                    let c_part_mask = self.const_u32(!31u32);
                    let part_base =
                        self.emit(Some(IrType::U32), Inst::BitAnd(raw_lane_id, c_part_mask));
                    self.emit(Some(IrType::U32), Inst::IAdd(src_tid, part_base))
                } else {
                    src_tid
                };
                (ok, host_tid)
            }
            ShuffleMode::Up => {
                let src_tid = self.emit(Some(IrType::U32), Inst::ISub(guest_lane, lane_arg));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ge,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                (ok, lane_arg)
            }
            ShuffleMode::Down => {
                let src_tid = self.emit(Some(IrType::U32), Inst::IAdd(guest_lane, lane_arg));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Le,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                (ok, lane_arg)
            }
            ShuffleMode::Bfly => {
                let src_tid = self.emit(Some(IrType::U32), Inst::BitXor(guest_lane, lane_arg));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Le,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                (ok, lane_arg)
            }
        };

        let shuffled = self.emit(
            Some(IrType::U32),
            Inst::SubgroupShuffle {
                mode,
                value: val,
                lane_or_delta: shuffle_arg,
            },
        );
        let res = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: in_range,
                if_true: shuffled,
                if_false: val,
                ty: IrType::U32,
            },
        );
        self.write_u32(dst, res, guard);
        if pred_dst != PRED_PT {
            self.write_pred(pred_dst, in_range, guard);
        }
    }

    pub(super) fn lower_redux(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let udst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
        let src = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let signed = insn.bits(73, 1) != 0;
        let op = insn.bits(78, 3);
        if op > 5 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere unsupported REDUX operation",
            });
        }
        let val = self.read_u32(src);
        let t_true = self.const_bool(true);
        let active = self.emit(Some(IrType::U32), Inst::SubgroupBallot { pred: t_true });
        let init_val = match op {
            0 | 4 if op == 0 || !signed => u32::MAX,
            4 => i32::MAX.cast_unsigned(),
            5 if signed => i32::MIN.cast_unsigned(),
            _ => 0,
        };
        let mut acc = self.const_u32(init_val);
        let c1 = self.const_u32(1);
        let c0 = self.const_u32(0);
        let part_base = self.warp_partition_base();
        for lane in 0..32u32 {
            let l_const = self.const_u32(lane);
            let shifted = self.emit(Some(IrType::U32), Inst::ShrU(active, l_const));
            let bit = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, c1));
            let present = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: bit,
                    rhs: c0,
                },
            );
            let other = self.shuffle_idx_in_warp(val, l_const, part_base);
            let combined = match op {
                0 => self.emit(Some(IrType::U32), Inst::BitAnd(acc, other)),
                1 => self.emit(Some(IrType::U32), Inst::BitOr(acc, other)),
                2 => self.emit(Some(IrType::U32), Inst::BitXor(acc, other)),
                3 => self.emit(Some(IrType::U32), Inst::IAdd(acc, other)),
                4 => {
                    if signed {
                        self.emit(Some(IrType::U32), Inst::SMin(acc, other))
                    } else {
                        self.emit(Some(IrType::U32), Inst::UMin(acc, other))
                    }
                }
                _ => {
                    if signed {
                        self.emit(Some(IrType::U32), Inst::SMax(acc, other))
                    } else {
                        self.emit(Some(IrType::U32), Inst::UMax(acc, other))
                    }
                }
            };
            acc = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: present,
                    if_true: combined,
                    if_false: acc,
                    ty: IrType::U32,
                },
            );
        }
        self.write_ur(udst, acc, guard);
        Ok(())
    }

    pub(super) fn lower_match(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let src = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let wide = insn.bits(73, 1) != 0;
        let pred_dst = u8::try_from(insn.bits(81, 3)).unwrap_or(PRED_PT);
        let t_true = self.const_bool(true);
        let active = self.emit(Some(IrType::U32), Inst::SubgroupBallot { pred: t_true });
        let zero = self.const_u32(0);
        let neg_act = self.emit(Some(IrType::U32), Inst::ISub(zero, active));
        let lowest = self.emit(Some(IrType::U32), Inst::BitAnd(active, neg_act));
        let first_lane = self.emit(Some(IrType::U32), Inst::FindUMsb(lowest));
        let part_base = self.warp_partition_base();
        let v0 = self.read_u32(src);
        let ref0 = self.shuffle_idx_in_warp(v0, first_lane, part_base);
        let mut eq = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: v0,
                rhs: ref0,
            },
        );
        if wide && src < 254 {
            let v1 = self.read_u32(src.saturating_add(1));
            let ref1 = self.shuffle_idx_in_warp(v1, first_lane, part_base);
            let eq1 = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Eq,
                    signed: false,
                    lhs: v1,
                    rhs: ref1,
                },
            );
            eq = self.emit(Some(IrType::U1), Inst::LogicalAnd(eq, eq1));
        }
        let all_eq = self.emit(
            Some(IrType::U1),
            Inst::SubgroupVote {
                op: VoteOp::All,
                pred: eq,
            },
        );
        self.write_pred(pred_dst, all_eq, guard);
    }

    // ---- Attribute I/O: ALD, IPA, AST, OUT, ISBERD, ISBEWR ----

    pub(super) fn lower_ald(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let idx_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let vtx_reg = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let address = insn.bits(40, 10);
        let components = u8::try_from(insn.bits(74, 2).saturating_add(1)).unwrap_or(1);
        let is_patch = insn.bits(76, 1) != 0;

        if idx_reg != REG_RZ {
            let base_idx = self.read_u32(idx_reg);
            let vertex = if vtx_reg == REG_RZ {
                None
            } else {
                Some(self.read_u32(vtx_reg))
            };
            let active_slot_mask = self.header.active_generic_inputs_mask();
            for c in 0..components {
                let off_c = address.saturating_add(u32::from(c).saturating_mul(4));
                let byte_offset = if off_c == 0 {
                    base_idx
                } else {
                    let k = self.const_u32(off_c);
                    self.emit(Some(IrType::U32), Inst::IAdd(base_idx, k))
                };
                let val = self.emit(
                    Some(IrType::F32),
                    Inst::LoadAttrIndexed {
                        byte_offset,
                        vertex,
                        active_slot_mask,
                    },
                );
                if dst < REG_RZ && dst.saturating_add(c) < REG_RZ {
                    self.write_f32(dst.saturating_add(c), val, guard);
                }
            }
            return Ok(());
        }

        let vertex_val = if vtx_reg == REG_RZ {
            None
        } else {
            Some(self.read_u32(vtx_reg))
        };

        for c in 0..components {
            let byte_off = address.saturating_add(u32::from(c).saturating_mul(4));
            let target_reg = dst.saturating_add(c);
            if dst == REG_RZ || target_reg == REG_RZ {
                continue;
            }
            if !is_patch && byte_off == 0x2FC {
                let v = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::VertexIndex));
                self.write_u32(target_reg, v, guard);
                continue;
            }
            if !is_patch && byte_off == 0x2F8 {
                let v = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::InstanceIndex));
                self.write_u32(target_reg, v, guard);
                continue;
            }
            if !is_patch && byte_off == 0x3FC {
                let v = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::FrontFacing));
                self.write_u32(target_reg, v, guard);
                continue;
            }
            let attr = if is_patch {
                patch_from_byte_offset(byte_off, insn.offset)?
            } else {
                attr_from_byte_offset(byte_off, insn.offset)?
            };
            if self.header.stage == ShaderStage::Vertex
                && let AttrId::Generic(slot, comp) = attr
                && self.config.vertex_input_types.get(usize::from(slot))
                    == Some(&VertexInputType::Constant)
            {
                let bits = if comp == 3 {
                    1.0f32.to_bits()
                } else {
                    0.0f32.to_bits()
                };
                let v = self.const_u32(bits);
                self.write_u32(target_reg, v, guard);
                continue;
            }
            let val = if let Some(vtx) = vertex_val {
                self.emit(
                    Some(IrType::F32),
                    Inst::LoadAttrVertex { attr, vertex: vtx },
                )
            } else {
                self.emit(Some(IrType::F32), Inst::LoadAttr { attr })
            };
            self.write_f32(target_reg, val, guard);
        }
        Ok(())
    }

    pub(super) fn lower_ipa(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let offset_reg = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let attr_idx = insn.bits(64, 8);
        let byte_offset = attr_idx.saturating_mul(4);

        // 0x526 takes the byte offset into the attributes from a uniform register.
        let dyn_off = if insn.op12() == 0x526 {
            let index = u8::try_from(insn.bits(24, 6)).unwrap_or(UREG_URZ);
            Some(self.read_ur(index))
        } else {
            (offset_reg != REG_RZ).then(|| self.read_u32(offset_reg))
        };
        if let Some(dyn_off) = dyn_off {
            let eff_off = if byte_offset == 0 {
                dyn_off
            } else {
                let k = self.const_u32(byte_offset);
                self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, k))
            };
            let active_slot_mask = self.header.active_generic_inputs_mask();
            let mut val = self.emit(
                Some(IrType::F32),
                Inst::LoadAttrIndexed {
                    byte_offset: eff_off,
                    vertex: None,
                    active_slot_mask,
                },
            );
            if let Ok(AttrId::Generic(slot, _)) = attr_from_byte_offset(byte_offset, insn.offset)
                && self.generic_is_perspective(slot)
            {
                val = self.premultiply_by_inverse_w(val);
            }
            self.write_f32(dst, val, guard);
            return Ok(());
        }

        if byte_offset == 0x3FC {
            let v = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::FrontFacing));
            self.write_u32(dst, v, guard);
            return Ok(());
        }
        let attr = attr_from_byte_offset(byte_offset, insn.offset)?;
        if let AttrId::Generic(slot, comp) = attr {
            let modes = self.header.ps_generic_imap(slot);
            let mode = modes
                .get(usize::from(comp))
                .copied()
                .unwrap_or(PixelImap::Unused);
            let eff_mode = if mode == PixelImap::Unused {
                PixelImap::Perspective
            } else {
                mode
            };
            self.program
                .resources
                .input_generic_imap
                .entry(slot)
                .or_insert(eff_mode);
        }
        let mut val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
        if let AttrId::Generic(slot, _) = attr
            && self.program.resources.input_generic_imap.get(&slot) == Some(&PixelImap::Perspective)
        {
            val = self.premultiply_by_inverse_w(val);
        }
        self.write_f32(dst, val, guard);
        Ok(())
    }

    /// Whether the SPH interpolates generic `slot` with perspective (an unused slot counts as
    /// perspective, as for a direct `IPA`).
    fn generic_is_perspective(&self, slot: u8) -> bool {
        let effective = self
            .header
            .ps_generic_imap(slot)
            .iter()
            .copied()
            .find(|&m| m != PixelImap::Unused)
            .unwrap_or(PixelImap::Unused);
        matches!(effective, PixelImap::Perspective | PixelImap::Unused)
    }

    /// `IPA.PASS` of a perspective varying returns the attribute plane value `attr / w`; the
    /// compiler recovers `attr` by multiplying with `rcp(IPA a[0x7c])`. The host input is already
    /// perspective-correct, so the hardware value is `attr * gl_FragCoord.w` (`1 / w`).
    fn premultiply_by_inverse_w(&mut self, val: ValueId) -> ValueId {
        let inverse_w = self.emit(
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Position(3),
            },
        );
        self.emit(Some(IrType::F32), Inst::FMul(val, inverse_w))
    }

    pub(super) fn lower_ast(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let idx_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        if idx_reg != REG_RZ {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere indexed AST not supported",
            });
        }
        let data_reg = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let address = insn.bits(40, 10);
        let vtx_reg = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let components = u8::try_from(insn.bits(74, 2).saturating_add(1)).unwrap_or(1);
        let is_patch = insn.bits(76, 1) != 0;

        if !is_patch && components == 1 && address == VIEWPORT_MASK_OFFSET {
            let mask = self.read_u32(data_reg);
            return self.store_viewport_mask(mask, guard, insn.offset);
        }

        let mut stores: Vec<(AttrId, ValueId)> = Vec::with_capacity(usize::from(components));
        for c in 0..components {
            let byte_off = address.saturating_add(u32::from(c).saturating_mul(4));
            if !is_patch && byte_off == SHADING_RATE_TABLE_INDEX {
                self.program.resources.ignores_shading_rate = true;
                continue;
            }
            let attr = if is_patch {
                patch_from_byte_offset(byte_off, insn.offset)?
            } else {
                attr_from_byte_offset(byte_off, insn.offset)?
            };
            if self.header.stage == ShaderStage::Vertex {
                if attr == AttrId::PointSize && self.config.fixed_state_point_size.is_some() {
                    continue;
                }
                if let AttrId::ClipDistance(plane) = attr
                    && (self.config.user_clip_enable & (1u8 << plane)) == 0
                {
                    continue;
                }
            }
            let src_reg = if data_reg == REG_RZ {
                REG_RZ
            } else {
                data_reg.saturating_add(c)
            };
            let val = self.read_f32(src_reg);
            stores.push((attr, val));
        }

        let vertex = if vtx_reg == REG_RZ {
            None
        } else {
            Some(self.read_u32(vtx_reg))
        };

        self.emit_predicated_side_effect(guard, |c| {
            for &(attr, value) in &stores {
                if let Some(vtx) = vertex {
                    c.emit(
                        None,
                        Inst::StoreAttrVertex {
                            attr,
                            vertex: vtx,
                            value,
                        },
                    );
                } else {
                    c.emit(None, Inst::StoreAttr { attr, value });
                }
            }
        });
        Ok(())
    }

    pub(super) fn lower_out(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src_a = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let emit_vtx = insn.bits(78, 1) != 0;
        let cut_prim = insn.bits(79, 1) != 0;
        let handle = self.read_u32(src_a);
        self.write_u32(dst, handle, guard);
        if emit_vtx || cut_prim {
            self.emit_predicated_side_effect(guard, |c| {
                if emit_vtx {
                    c.emit(None, Inst::EmitVertex);
                }
                if cut_prim {
                    c.emit(None, Inst::EndPrimitive);
                }
            });
        }
    }

    fn is_mesh_pipeline_stage(&self) -> bool {
        matches!(self.header.stage, ShaderStage::Task | ShaderStage::Mesh)
    }

    /// Byte address of a stage buffer access: `Ra + offset`.
    ///
    /// Bits `64..75` must be zero, `75` is `.32`, `76..78` the region (`3` attributes, `0` map),
    /// `78` `.SKEW` (the programs compute the full address themselves) and `79` the output buffer
    /// (`Vibeden lowering/attribute.h:128`).
    fn isbe_address(&mut self, insn: &AmpereInsn) -> Result<ValueId, ShaderError> {
        if insn.bits(64, 11) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "unknown stage buffer access mode",
            });
        }
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let offset = self.const_u32(insn.bits(40, 24));
        if reg == REG_RZ {
            return Ok(offset);
        }
        let base = self.read_u32(reg);
        Ok(self.emit(Some(IrType::U32), Inst::IAdd(base, offset)))
    }

    fn lower_mesh_isberd(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        if insn.bits(75, 3) != 0b111 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "stage buffer read that is not a 32-bit attribute",
            });
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let byte_address = self.isbe_address(insn)?;
        let load = if insn.bits(79, 1) != 0 {
            Inst::LoadIsbeOutput { byte_address }
        } else {
            Inst::LoadIsbeInput { byte_address }
        };
        let value = self.emit(Some(IrType::U32), load);
        self.write_u32(dst, value, guard);
        Ok(())
    }

    pub(super) fn lower_isberd(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        if self.is_mesh_pipeline_stage() {
            return self.lower_mesh_isberd(insn, guard);
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let offset_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let imm = insn.bits(40, 16);
        let access = insn.bits(76, 2);
        let skew = insn.bits(78, 1) != 0;
        let mut entry = self.const_u32(imm);
        if offset_reg != REG_RZ {
            let r = self.read_u32(offset_reg);
            entry = self.emit(Some(IrType::U32), Inst::IAdd(r, entry));
        }
        if access == 3 {
            if skew {
                let lane = self.guest_lane_id();
                let c2 = self.const_u32(2);
                let scaled = self.emit(Some(IrType::U32), Inst::Shl(lane, c2));
                entry = self.emit(Some(IrType::U32), Inst::IAdd(entry, scaled));
            }
            let active_slot_mask = self.header.active_generic_inputs_mask();
            let f = self.emit(
                Some(IrType::F32),
                Inst::LoadAttrIndexed {
                    byte_offset: entry,
                    vertex: None,
                    active_slot_mask,
                },
            );
            self.write_f32(dst, f, guard);
            return Ok(());
        }
        let base = self.read_u32(offset_reg);
        let val = if skew {
            let lane = self.guest_lane_id();
            self.emit(Some(IrType::U32), Inst::IAdd(base, lane))
        } else {
            base
        };
        self.write_u32(dst, val, guard);
        Ok(())
    }

    pub(super) fn lower_isbewr(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        if !self.is_mesh_pipeline_stage() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "ISBEWR outside a task or mesh program",
            });
        }
        let (word, region, output) = (
            insn.bits(75, 1) != 0,
            insn.bits(76, 2),
            insn.bits(79, 1) != 0,
        );
        if !output || !matches!((region, word), (0, _) | (3, true)) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "stage buffer write that is not to the output attributes or map",
            });
        }
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let byte_address = self.isbe_address(insn)?;
        let value = self.read_u32(data);
        self.emit_predicated_side_effect(guard, |c| {
            c.emit(
                None,
                if region == 3 {
                    Inst::StoreIsbeAttr {
                        byte_address,
                        value,
                    }
                } else {
                    Inst::StoreIsbeMap {
                        byte_address,
                        value,
                        word,
                    }
                },
            );
        });
        Ok(())
    }
}
