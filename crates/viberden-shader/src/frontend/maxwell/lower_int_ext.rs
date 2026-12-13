//! Maxwell `SM_53` extended integer/bit/permute lowering (`FLO`, `POPC`, `PRMT`, `P2R`, `R2P`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, reg_field};
use crate::ir::{CmpOp, Inst, IrType, ValueId};

impl LowerCtx<'_> {
    pub(super) fn lower_int_ext_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::FloReg => {
                let src = self.read_u32(reg_field(raw, 20));
                self.lower_flo(raw, src, guard, off)?;
            }
            MaxwellOpcode::FloCbuf => {
                let src = self.read_cbuf_u32(raw, off)?;
                self.lower_flo(raw, src, guard, off)?;
            }
            MaxwellOpcode::FloImm => {
                let src = self.read_imm20_u32(raw);
                self.lower_flo(raw, src, guard, off)?;
            }
            MaxwellOpcode::PopcReg => {
                let src = self.read_u32(reg_field(raw, 20));
                self.lower_popc(raw, src, guard);
            }
            MaxwellOpcode::PopcCbuf => {
                let src = self.read_cbuf_u32(raw, off)?;
                self.lower_popc(raw, src, guard);
            }
            MaxwellOpcode::PopcImm => {
                let src = self.read_imm20_u32(raw);
                self.lower_popc(raw, src, guard);
            }
            MaxwellOpcode::PrmtReg => {
                let selector = self.read_u32(reg_field(raw, 20));
                let src_c = self.read_u32(reg_field(raw, 39));
                self.lower_prmt(raw, selector, src_c, guard, off)?;
            }
            MaxwellOpcode::PrmtRc => {
                let selector = self.read_u32(reg_field(raw, 39));
                let src_c = self.read_cbuf_u32(raw, off)?;
                self.lower_prmt(raw, selector, src_c, guard, off)?;
            }
            MaxwellOpcode::PrmtCr => {
                let selector = self.read_cbuf_u32(raw, off)?;
                let src_c = self.read_u32(reg_field(raw, 39));
                self.lower_prmt(raw, selector, src_c, guard, off)?;
            }
            MaxwellOpcode::PrmtImm => {
                let selector = self.read_imm20_u32(raw);
                let src_c = self.read_u32(reg_field(raw, 39));
                self.lower_prmt(raw, selector, src_c, guard, off)?;
            }
            MaxwellOpcode::P2rImm => self.lower_p2r_imm(raw, guard, off)?,
            MaxwellOpcode::R2pReg => {
                let mask = self.read_u32(reg_field(raw, 20));
                self.lower_r2p(raw, mask, guard, off)?;
            }
            MaxwellOpcode::R2pCbuf => {
                let mask = self.read_cbuf_u32(raw, off)?;
                self.lower_r2p(raw, mask, guard, off)?;
            }
            MaxwellOpcode::R2pImm => {
                let mask = self.read_imm20_u32(raw);
                self.lower_r2p(raw, mask, guard, off)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn lower_flo(
        &mut self,
        raw: u64,
        mut src: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FLO CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        if ((raw >> 40) & 1) != 0 {
            src = self.emit(Some(IrType::U32), Inst::BitNot(src));
        }
        let mut res = if ((raw >> 48) & 1) != 0 {
            self.emit(Some(IrType::U32), Inst::FindSMsb(src))
        } else {
            self.emit(Some(IrType::U32), Inst::FindUMsb(src))
        };
        if ((raw >> 41) & 1) != 0 {
            let all_ones = self.const_u32(u32::MAX);
            let is_none = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Eq,
                    signed: false,
                    lhs: res,
                    rhs: all_ones,
                },
            );
            let c31 = self.const_u32(31);
            let flipped = self.emit(Some(IrType::U32), Inst::BitXor(res, c31));
            res = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: is_none,
                    if_true: res,
                    if_false: flipped,
                    ty: IrType::U32,
                },
            );
        }
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn lower_popc(&mut self, raw: u64, mut src: ValueId, guard: Option<ValueId>) {
        let dest = reg_field(raw, 0);
        if ((raw >> 40) & 1) != 0 {
            src = self.emit(Some(IrType::U32), Inst::BitNot(src));
        }
        let res = self.emit(Some(IrType::U32), Inst::BitCount(src));
        self.write_u32(dest, res, guard);
    }

    fn lower_prmt(
        &mut self,
        raw: u64,
        selector: ValueId,
        src_c: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 48) & 7) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "PRMT non-default mode not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_u32(reg_field(raw, 8));
        let c0 = self.const_u32(0);
        let c1 = self.const_u32(1);
        let c3 = self.const_u32(3);
        let c4 = self.const_u32(4);
        let c7 = self.const_u32(7);
        let c8 = self.const_u32(8);
        let mut result = c0;
        for byte in 0u32..4u32 {
            let nib_off = self.const_u32(byte.saturating_mul(4));
            let nibble = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: selector,
                    offset: nib_off,
                    count: c4,
                    signed: false,
                },
            );
            let index = self.emit(Some(IrType::U32), Inst::BitAnd(nibble, c7));
            let from_a = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed: false,
                    lhs: index,
                    rhs: c4,
                },
            );
            let source = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: from_a,
                    if_true: src_a,
                    if_false: src_c,
                    ty: IrType::U32,
                },
            );
            let lane = self.emit(Some(IrType::U32), Inst::BitAnd(index, c3));
            let byte_off = self.emit(Some(IrType::U32), Inst::Shl(lane, c3));
            let val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: source,
                    offset: byte_off,
                    count: c8,
                    signed: false,
                },
            );
            let sign_off = self.emit(Some(IrType::U32), Inst::IAdd(byte_off, c7));
            let sign = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: source,
                    offset: sign_off,
                    count: c1,
                    signed: true,
                },
            );
            let sign_bit = self.emit(Some(IrType::U32), Inst::BitAnd(nibble, c8));
            let use_sign = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: sign_bit,
                    rhs: c0,
                },
            );
            let picked = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond: use_sign,
                    if_true: sign,
                    if_false: val,
                    ty: IrType::U32,
                },
            );
            let dst_off = self.const_u32(byte.saturating_mul(8));
            result = self.emit(
                Some(IrType::U32),
                Inst::BitFieldInsert {
                    base: result,
                    insert: picked,
                    offset: dst_off,
                    count: c8,
                },
            );
        }
        self.write_u32(dest, result, guard);
        Ok(())
    }

    fn lower_p2r_imm(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 40) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "P2R CC mode not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src = self.read_u32(reg_field(raw, 8));
        let byte_sel = u32::try_from((raw >> 41) & 3).unwrap_or(0);
        let bit_base = byte_sel.saturating_mul(8);
        let low19 = u32::try_from((raw >> 20) & 0x7_FFFF).unwrap_or(0);
        let mask = if ((raw >> 56) & 1) != 0 {
            low19.wrapping_add(0xFFF8_0000)
        } else {
            low19
        };
        let zero = self.const_u32(0);
        let mut insert = zero;
        for index in 0u8..7u8 {
            if ((mask >> u32::from(index)) & 1) == 0 {
                continue;
            }
            let cond = self.read_pred(index, false);
            let bit_pos = u32::from(index).saturating_add(bit_base);
            let one_bit = self.const_u32(1u32.wrapping_shl(bit_pos));
            let bit = self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond,
                    if_true: one_bit,
                    if_false: zero,
                    ty: IrType::U32,
                },
            );
            insert = self.emit(Some(IrType::U32), Inst::BitOr(insert, bit));
        }
        let clear_mask = self.const_u32(!(mask.wrapping_shl(bit_base)));
        let masked_out = self.emit(Some(IrType::U32), Inst::BitAnd(src, clear_mask));
        let res = self.emit(Some(IrType::U32), Inst::BitOr(masked_out, insert));
        self.write_u32(dest, res, guard);
        Ok(())
    }

    fn lower_r2p(
        &mut self,
        raw: u64,
        mask: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 40) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "R2P CC mode not supported",
            });
        }
        let src = self.read_u32(reg_field(raw, 8));
        let byte_sel = u32::try_from((raw >> 41) & 3).unwrap_or(0);
        let offset_base = byte_sel.saturating_mul(8);
        let zero = self.const_u32(0);
        let one = self.const_u32(1);
        for index in 0u8..7u8 {
            let src_off = self.const_u32(offset_base.saturating_add(u32::from(index)));
            let src_bfe = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: src,
                    offset: src_off,
                    count: one,
                    signed: false,
                },
            );
            let src_bit = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: src_bfe,
                    rhs: zero,
                },
            );
            let idx_c = self.const_u32(u32::from(index));
            let mask_bfe = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: mask,
                    offset: idx_c,
                    count: one,
                    signed: false,
                },
            );
            let mask_set = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed: false,
                    lhs: mask_bfe,
                    rhs: zero,
                },
            );
            let old_p = self.read_pred(index, false);
            let new_p = self.emit(
                Some(IrType::U1),
                Inst::Select {
                    cond: mask_set,
                    if_true: src_bit,
                    if_false: old_p,
                    ty: IrType::U1,
                },
            );
            self.write_pred(index, new_p, guard);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::MaxwellHeader;
    use crate::ir::{CmpOp, Inst, IrType, ValueId};

    const PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;

    fn lower_fs(insns: &[u64]) -> Result<Vec<(ValueId, Inst)>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
            .unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| (n.id, n.inst)))
            .collect())
    }

    #[test]
    fn flo_and_popc_variants_flags_and_fail_closed() {
        // FLO_reg unsigned, no tilde, no shift.
        let flo_u = (0x5C30u64 << 48) | (2u64 << 20) | PT | 1;
        let fu = lower_fs(&[flo_u, EXIT]).unwrap();
        assert!(!fu.iter().any(|(_, i)| matches!(i, Inst::BitNot(_))));
        assert!(fu.iter().any(|(_, i)| matches!(i, Inst::FindUMsb(_))));
        assert!(!fu.iter().any(|(_, i)| matches!(i, Inst::BitXor(_, _))));

        // FLO_cbuf signed + tilde + shift.
        let flo_s =
            (0x4C30u64 << 48) | (1u64 << 48) | (1u64 << 41) | (1u64 << 40) | (3u64 << 20) | PT | 1;
        let fs = lower_fs(&[flo_s, EXIT]).unwrap();
        assert!(fs.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 12
            }
        )));
        assert!(fs.iter().any(|(_, i)| matches!(i, Inst::BitNot(_))));
        assert!(fs.iter().any(|(_, i)| matches!(i, Inst::FindSMsb(_))));
        assert!(
            fs.iter()
                .any(|(_, i)| matches!(i, Inst::ConstU32(u32::MAX)))
        );
        assert!(fs.iter().any(|(_, i)| matches!(i, Inst::ConstU32(31))));
        assert!(fs.iter().any(|(_, i)| matches!(i, Inst::BitXor(_, _))));
        assert!(fs.iter().any(|(_, i)| matches!(
            i,
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                ..
            }
        )));
        assert!(fs.iter().any(|(_, i)| matches!(
            i,
            Inst::Select {
                ty: IrType::U32,
                ..
            }
        )));

        // FLO_imm + CC fail-closed.
        let flo_i = (0x3830u64 << 48) | (0x123u64 << 20) | PT | 1;
        let fi = lower_fs(&[flo_i, EXIT]).unwrap();
        assert!(fi.iter().any(|(_, i)| matches!(i, Inst::ConstU32(0x123))));
        assert!(fi.iter().any(|(_, i)| matches!(i, Inst::FindUMsb(_))));
        assert!(matches!(
            lower_fs(&[flo_u | (1u64 << 47), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // POPC reg (no tilde), cbuf (tilde), imm.
        let popc_r = (0x5C08u64 << 48) | (2u64 << 20) | PT | 1;
        let pr = lower_fs(&[popc_r, EXIT]).unwrap();
        assert!(!pr.iter().any(|(_, i)| matches!(i, Inst::BitNot(_))));
        assert!(pr.iter().any(|(_, i)| matches!(i, Inst::BitCount(_))));

        let popc_c = (0x4C08u64 << 48) | (1u64 << 40) | (2u64 << 20) | PT | 1;
        let pc = lower_fs(&[popc_c, EXIT]).unwrap();
        assert!(pc.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 8
            }
        )));
        assert!(pc.iter().any(|(_, i)| matches!(i, Inst::BitNot(_))));
        assert!(pc.iter().any(|(_, i)| matches!(i, Inst::BitCount(_))));

        let popc_i = (0x3808u64 << 48) | (0xAAu64 << 20) | PT | 1;
        let pi = lower_fs(&[popc_i, EXIT]).unwrap();
        assert!(pi.iter().any(|(_, i)| matches!(i, Inst::ConstU32(0xAA))));
        assert!(pi.iter().any(|(_, i)| matches!(i, Inst::BitCount(_))));
    }

    #[test]
    fn prmt_all_four_forms_and_fail_closed() {
        let mov32i = |dst: u64, imm: u32| {
            (0x0100u64 << 48) | (u64::from(imm) << 20) | PT | (0xFu64 << 12) | dst
        };
        let prmt_reg = (0x5BC0u64 << 48) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let r = lower_fs(&[
            mov32i(1, 0x11),
            mov32i(2, 0x9832),
            mov32i(3, 0x33),
            prmt_reg,
            EXIT,
        ])
        .unwrap();
        assert_eq!(
            r.iter()
                .filter(|(_, i)| matches!(i, Inst::BitFieldInsert { .. }))
                .count(),
            4
        );
        assert_eq!(
            r.iter()
                .filter(|(_, i)| matches!(i, Inst::BitFieldExtract { signed: true, .. }))
                .count(),
            4
        );
        // Verify nibble offsets 0, 4, 8, 12 and dst offsets 0, 8, 16, 24 are emitted.
        for c in [0u32, 4, 8, 12, 16, 24] {
            assert!(
                r.iter().any(|(_, i)| *i == Inst::ConstU32(c)),
                "missing const {c}"
            );
        }

        // PRMT_rc (selector=reg39, src_c=cbuf), PRMT_cr (selector=cbuf, src_c=reg39), PRMT_imm.
        let prmt_rc = (0x53C0u64 << 48) | (3u64 << 39) | (1u64 << 20) | PT | (1u64 << 8);
        let rc = lower_fs(&[prmt_rc, EXIT]).unwrap();
        assert!(rc.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 4
            }
        )));

        let prmt_cr = (0x4BC0u64 << 48) | (3u64 << 39) | (2u64 << 20) | PT | (1u64 << 8);
        let cr = lower_fs(&[prmt_cr, EXIT]).unwrap();
        assert!(cr.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 8
            }
        )));

        let prmt_imm = (0x36C0u64 << 48) | (3u64 << 39) | (0x7654u64 << 20) | PT | (1u64 << 8);
        let im = lower_fs(&[prmt_imm, EXIT]).unwrap();
        assert!(im.iter().any(|(_, i)| *i == Inst::ConstU32(0x7654)));

        // Non-zero PRMT mode fails closed.
        assert!(matches!(
            lower_fs(&[prmt_reg | (1u64 << 48), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn p2r_and_r2p_variants_masks_byte_sel_and_fail_closed() {
        // P2R_imm: byte_sel = 1 (offset 8), mask = 0b0101 (P0 -> bit 8, P2 -> bit 10), clear_mask = !(0x5 << 8).
        let p2r = (0x38E8u64 << 48) | (1u64 << 41) | (0b0101u64 << 20) | PT | (1u64 << 8);
        let p = lower_fs(&[p2r, EXIT]).unwrap();
        assert!(p.iter().any(|(_, i)| *i == Inst::ConstU32(1u32 << 8)));
        assert!(p.iter().any(|(_, i)| *i == Inst::ConstU32(1u32 << 10)));
        assert!(!p.iter().any(|(_, i)| *i == Inst::ConstU32(1u32 << 9)));
        assert!(
            p.iter()
                .any(|(_, i)| *i == Inst::ConstU32(!(0b0101u32 << 8)))
        );

        // Negative imm20 sign bit (bit 56 = 1): mask = 0xFFFF_FFFF, byte_sel = 0 -> clear_mask = 0x0000_0000.
        let p2r_neg = (0x38E8u64 << 48) | (1u64 << 56) | (0x7_FFFFu64 << 20) | PT | (1u64 << 8);
        let pn = lower_fs(&[p2r_neg, EXIT]).unwrap();
        assert!(!pn.iter().any(|(_, i)| *i == Inst::ConstU32(0xFFF8_0000)));
        assert!(pn.iter().any(|(_, i)| *i == Inst::ConstU32(1u32 << 6))); // index 6 + offset 0

        // P2R CC mode (bit 40 = 1) fails closed.
        assert!(matches!(
            lower_fs(&[p2r | (1u64 << 40), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // R2P reg/cbuf/imm with byte_sel = 2 (offset_base = 16 -> bit offsets 16..=22).
        let r2p_reg = (0x5CF0u64 << 48) | (2u64 << 41) | (2u64 << 20) | PT | (1u64 << 8);
        let rr = lower_fs(&[r2p_reg, EXIT]).unwrap();
        assert_eq!(
            rr.iter()
                .filter(|(_, i)| matches!(i, Inst::Select { ty: IrType::U1, .. }))
                .count(),
            7
        );
        for off in 16u32..23u32 {
            assert!(
                rr.iter().any(|(_, i)| *i == Inst::ConstU32(off)),
                "missing R2P bit offset {off}"
            );
        }

        let r2p_cbuf = (0x4CF0u64 << 48) | (1u64 << 41) | (4u64 << 20) | PT | (1u64 << 8);
        let rc = lower_fs(&[r2p_cbuf, EXIT]).unwrap();
        assert!(rc.iter().any(|(_, i)| matches!(
            i,
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 16
            }
        )));

        let r2p_imm = (0x38F0u64 << 48) | (0x7Fu64 << 20) | PT | (1u64 << 8);
        let ri = lower_fs(&[r2p_imm, EXIT]).unwrap();
        assert!(ri.iter().any(|(_, i)| *i == Inst::ConstU32(0x7F)));

        // R2P CC mode (bit 40 = 1) fails closed.
        assert!(matches!(
            lower_fs(&[r2p_reg | (1u64 << 40), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }
}
