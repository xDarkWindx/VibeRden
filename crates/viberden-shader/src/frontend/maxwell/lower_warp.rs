//! Maxwell `SM_53` subgroup/warp lowering (`VOTE`, `SHFL`).
//!
//! Bitfields and clamp/segmask semantics verified against
//! `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/vote.cpp`,
//! `warp_shuffle.cpp`, and `backend/spirv/emit_spirv_warp.cpp`.

use crate::contract::ShaderError;
use crate::ir::{CmpOp, Inst, IrType, ShuffleMode, SysVal, ValueId, VoteOp};

use super::lower::{LowerCtx, reg_field};

fn decode_vote_op(raw: u64, offset: u32) -> Result<VoteOp, ShaderError> {
    match (raw >> 48) & 3 {
        0 => Ok(VoteOp::All),
        1 => Ok(VoteOp::Any),
        2 => Ok(VoteOp::Eq),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "unsupported VOTE op",
        }),
    }
}

fn decode_shuffle_mode(raw: u64) -> ShuffleMode {
    match (raw >> 30) & 3 {
        0 => ShuffleMode::Idx,
        1 => ShuffleMode::Up,
        2 => ShuffleMode::Down,
        _ => ShuffleMode::Bfly,
    }
}

impl LowerCtx<'_> {
    pub(super) fn lower_vote(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let vote_op = decode_vote_op(raw, offset)?;
        let dest_reg = reg_field(raw, 0);
        let pred_a = u8::try_from((raw >> 39) & 7).unwrap_or(7);
        let neg_pred_a = ((raw >> 42) & 1) != 0;
        let pred_b = u8::try_from((raw >> 45) & 7).unwrap_or(7);

        let vote_pred = self.read_pred(pred_a, neg_pred_a);
        let reduced = self.emit(
            Some(IrType::U1),
            Inst::SubgroupVote {
                op: vote_op,
                pred: vote_pred,
            },
        );
        let ballot = self.emit(Some(IrType::U32), Inst::SubgroupBallot { pred: vote_pred });
        self.write_pred(pred_b, reduced, guard);
        self.write_u32(dest_reg, ballot, guard);
        Ok(())
    }

    pub(super) fn lower_shfl(&mut self, raw: u64, guard: Option<ValueId>) {
        let dest_reg = reg_field(raw, 0);
        let src_val = self.read_u32(reg_field(raw, 8));
        let mode = decode_shuffle_mode(raw);
        let dest_pred = u8::try_from((raw >> 48) & 7).unwrap_or(7);

        let index_is_imm = ((raw >> 28) & 1) != 0;
        let mask_is_imm = ((raw >> 29) & 1) != 0;
        let index = if index_is_imm {
            self.const_u32(u32::try_from((raw >> 20) & 0x1F).unwrap_or(0))
        } else {
            self.read_u32(reg_field(raw, 20))
        };
        let mask = if mask_is_imm {
            self.const_u32(u32::try_from((raw >> 34) & 0x1FFF).unwrap_or(0))
        } else {
            self.read_u32(reg_field(raw, 39))
        };

        let c31 = self.const_u32(31);
        let c8 = self.const_u32(8);
        let clamp = self.emit(Some(IrType::U32), Inst::BitAnd(mask, c31));
        let mask_hi = self.emit(Some(IrType::U32), Inst::ShrU(mask, c8));
        let seg_mask = self.emit(Some(IrType::U32), Inst::BitAnd(mask_hi, c31));
        let not_seg_mask = self.emit(Some(IrType::U32), Inst::BitNot(seg_mask));

        let raw_lane_id = self.emit(
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let guest_lane = self.emit(Some(IrType::U32), Inst::BitAnd(raw_lane_id, c31));
        let min_tid = self.emit(Some(IrType::U32), Inst::BitAnd(guest_lane, seg_mask));
        let clamp_masked = self.emit(Some(IrType::U32), Inst::BitAnd(clamp, not_seg_mask));
        let max_tid = self.emit(Some(IrType::U32), Inst::BitOr(min_tid, clamp_masked));
        let lane_arg = self.emit(Some(IrType::U32), Inst::BitAnd(index, c31));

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
                let host_tid = if self.device_caps.subgroup_size > 32 {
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
                value: src_val,
                lane_or_delta: shuffle_arg,
            },
        );
        let result = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: in_range,
                if_true: shuffled,
                if_false: src_val,
                ty: IrType::U32,
            },
        );
        self.write_pred(dest_pred, in_range, guard);
        self.write_u32(dest_reg, result, guard);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MaxwellHeader;
    use crate::contract::{DeviceCaps, ShaderError, TranslateConfig};
    use crate::frontend::maxwell::lower::lower_maxwell;
    use crate::translate_maxwell_to_spirv;

    const PRED_PT: u64 = 7u64 << 16;

    fn build_fs(insns: &[u64]) -> Vec<u8> {
        let mut out = MaxwellHeader::synthetic_fragment(&[], 0xF, false).to_vec();
        for chunk in insns.chunks(3) {
            out.extend_from_slice(&0u64.to_le_bytes());
            for j in 0..3 {
                let w = chunk.get(j).copied().unwrap_or(0x50B0_0000_0000_0000);
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    fn enc_exit() -> u64 {
        (0xE300u64 << 48) | PRED_PT
    }

    fn enc_mov32i(dst: u64, imm: u32) -> u64 {
        (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0xFu64 << 12) | dst
    }

    fn enc_s2r(dst: u64, sr: u64) -> u64 {
        (0xF0C8u64 << 48) | (sr << 20) | PRED_PT | dst
    }

    fn enc_vote(dst: u64, pred_b: u64, pred_a: u64, neg_a: bool, op: u64) -> u64 {
        (0x50D8u64 << 48)
            | (op << 48)
            | (pred_b << 45)
            | (u64::from(neg_a) << 42)
            | (pred_a << 39)
            | PRED_PT
            | dst
    }

    fn enc_shfl(
        dst: u64,
        src: u64,
        mode: u64,
        pred: u64,
        idx: (u64, bool),
        mask: (u64, bool),
    ) -> u64 {
        let idx_bits = if idx.1 {
            (1u64 << 28) | ((idx.0 & 0x1F) << 20)
        } else {
            (idx.0 & 0xFF) << 20
        };
        let mask_bits = if mask.1 {
            (1u64 << 29) | ((mask.0 & 0x1FFF) << 34)
        } else {
            (mask.0 & 0xFF) << 39
        };
        (0xEF10u64 << 48)
            | (pred << 48)
            | (mode << 30)
            | mask_bits
            | idx_bits
            | PRED_PT
            | (src << 8)
            | dst
    }

    #[test]
    fn warp_s2r_masks_vote_and_shfl_ir_and_fail_closed() {
        let cfg32 = TranslateConfig::default();
        let cfg64 = TranslateConfig {
            device_caps: DeviceCaps {
                subgroup_size: 64,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };

        // S2R SR_EQMASK..SR_GEMASK (56..=60).
        let s2r_stream = build_fs(&[
            enc_s2r(0, 56),
            enc_s2r(1, 57),
            enc_s2r(2, 58),
            enc_s2r(3, 59),
            enc_s2r(4, 60),
            enc_exit(),
        ]);
        let hdr = MaxwellHeader::parse(&s2r_stream).unwrap();
        let ir = lower_maxwell(&hdr, &s2r_stream[80..], &cfg32)
            .unwrap()
            .program;
        let sysvals: Vec<SysVal> = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::LoadSysVal(sv) => Some(sv),
                _ => None,
            })
            .collect();
        assert_eq!(
            sysvals,
            vec![
                SysVal::SubgroupEqMask,
                SysVal::SubgroupLtMask,
                SysVal::SubgroupLeMask,
                SysVal::SubgroupGtMask,
                SysVal::SubgroupGeMask,
            ]
        );
        assert!(translate_maxwell_to_spirv(&s2r_stream, &cfg32).is_ok());
        assert!(translate_maxwell_to_spirv(&s2r_stream, &cfg64).is_ok());

        // VOTE ALL/ANY/EQ + neg_pred_a + fail-closed on op=3 and VOTE_vtg.
        let vote_stream = build_fs(&[
            enc_vote(0, 0, 7, false, 0),
            enc_vote(1, 1, 0, true, 1),
            enc_vote(2, 2, 1, false, 2),
            enc_exit(),
        ]);
        let hdr_v = MaxwellHeader::parse(&vote_stream).unwrap();
        let ir_v = lower_maxwell(&hdr_v, &vote_stream[80..], &cfg32)
            .unwrap()
            .program;
        let vote_ops: Vec<VoteOp> = ir_v
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::SubgroupVote { op, .. } => Some(op),
                _ => None,
            })
            .collect();
        assert_eq!(vote_ops, vec![VoteOp::All, VoteOp::Any, VoteOp::Eq]);
        assert!(
            ir_v.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::LogicalNot(_)))
        );
        assert!(translate_maxwell_to_spirv(&vote_stream, &cfg32).is_ok());
        assert!(translate_maxwell_to_spirv(&vote_stream, &cfg64).is_ok());

        let bad_vote_op = build_fs(&[enc_vote(0, 0, 7, false, 3), enc_exit()]);
        assert!(matches!(
            translate_maxwell_to_spirv(&bad_vote_op, &cfg32),
            Err(ShaderError::UnsupportedFeature {
                detail: "unsupported VOTE op",
                ..
            })
        ));
        let vote_vtg = build_fs(&[(0x50E0u64 << 48) | PRED_PT, enc_exit()]);
        assert!(matches!(
            translate_maxwell_to_spirv(&vote_vtg, &cfg32),
            Err(ShaderError::UnsupportedFeature {
                detail: "VOTE (vtg) not supported",
                ..
            })
        ));

        // SHFL IDX/UP/DOWN/BFLY (imm + reg) on Wave32 and Wave64.
        let shfl_stream = build_fs(&[
            enc_mov32i(4, 1),
            enc_mov32i(5, 0x1F),
            enc_shfl(0, 4, 0, 0, (2, true), (0x1F, true)),
            enc_shfl(1, 4, 1, 1, (4, false), (5, false)),
            enc_shfl(2, 4, 2, 2, (1, true), (0x1F, true)),
            enc_shfl(3, 4, 3, 3, (1, true), (0x1F, true)),
            enc_exit(),
        ]);
        let hdr_s = MaxwellHeader::parse(&shfl_stream).unwrap();
        let ir_s = lower_maxwell(&hdr_s, &shfl_stream[80..], &cfg32)
            .unwrap()
            .program;
        let modes: Vec<ShuffleMode> = ir_s
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::SubgroupShuffle { mode, .. } => Some(mode),
                _ => None,
            })
            .collect();
        assert_eq!(
            modes,
            vec![
                ShuffleMode::Idx,
                ShuffleMode::Up,
                ShuffleMode::Down,
                ShuffleMode::Bfly
            ]
        );
        assert!(translate_maxwell_to_spirv(&shfl_stream, &cfg32).is_ok());
        assert!(translate_maxwell_to_spirv(&shfl_stream, &cfg64).is_ok());
    }
}
