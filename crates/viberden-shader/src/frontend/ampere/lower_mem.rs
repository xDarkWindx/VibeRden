//! Ampere `SM_86`/`SM_87` constant buffer (`LDC`, `ULDC`), global (`LDG`, `STG`, `ATOMG`, `RED`),
//! local (`LDL`, `STL`), shared (`LDS`, `STS`, `ATOMS`), and barrier (`BAR`, `MEMBAR`) lowering.
//!
//! Supports constant buffer banks `0..32` (including Ampere `NativeRootTables` banks `24..31`)
//! and `UR`-indexed dynamic constant buffer loads (`ULDC` `0xABB`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_memory,ops_misc}.cpp`.

use crate::contract::{MAX_UBOS_PER_STAGE, ShaderError};
use crate::frontend::ampere::decode::{AmpereGuard, AmpereInsn, PRED_PT, REG_RZ, UREG_URZ};
use crate::frontend::ampere::lower::{AmpereLowerCtx, CbufOrigin};
use crate::ir::{AtomicOp, BarrierScope, CmpOp, Inst, IrType, ShuffleMode, SysVal, ValueId};

fn sign_extend_24(raw: u32) -> i32 {
    ((raw << 8).cast_signed()) >> 8
}

fn decode_atomic_op(code: u32, signed: bool, offset: u32) -> Result<AtomicOp, ShaderError> {
    match code {
        0 => Ok(AtomicOp::IAdd),
        1 => Ok(if signed {
            AtomicOp::SMin
        } else {
            AtomicOp::UMin
        }),
        2 => Ok(if signed {
            AtomicOp::SMax
        } else {
            AtomicOp::UMax
        }),
        3 => Ok(AtomicOp::Inc),
        4 => Ok(AtomicOp::Dec),
        5 => Ok(AtomicOp::And),
        6 => Ok(AtomicOp::Or),
        7 => Ok(AtomicOp::Xor),
        8 => Ok(AtomicOp::Exchange),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "Ampere unsupported atomic operation",
        }),
    }
}

impl AmpereLowerCtx<'_> {
    fn extract_subword(&mut self, word: ValueId, byte_off: ValueId, width_code: u32) -> ValueId {
        let (bits, signed, mask) = match width_code {
            0 => (8u32, false, 24u32),
            1 => (8u32, true, 24u32),
            2 => (16u32, false, 16u32),
            _ => (16u32, true, 16u32),
        };
        let c3 = self.const_u32(3);
        let shifted = self.emit(Some(IrType::U32), Inst::Shl(byte_off, c3));
        let cmask = self.const_u32(mask);
        let bit_off = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, cmask));
        let cnt = self.const_u32(bits);
        self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: word,
                offset: bit_off,
                count: cnt,
                signed,
            },
        )
    }

    /// `LDC` (`0xB82`): constant buffer load into `R` registers (banks `0..32`, static or dynamic `R` index).
    pub(super) fn lower_ldc(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let offset_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let imm_off = i32::from(u16::try_from(insn.bits(38, 16)).unwrap_or(0).cast_signed());
        let bank = insn.bits(54, 5);
        let width = insn.bits(73, 3);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDC constant buffer bank >= 32",
            });
        }
        if width > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDC unsupported width",
            });
        }
        let dyn_idx = if offset_reg == REG_RZ {
            None
        } else {
            Some(self.read_u32(offset_reg))
        };
        self.lower_cbuf_load_common(dst, dyn_idx, imm_off, bank, width, false, guard, insn.offset)
    }

    /// `ULDC` (`0xAB9` static / `0xABB` `UR`-indexed): constant buffer load into `UR` registers
    /// (banks `0..32`, including Ampere `NativeRootTables` banks `24..31`).
    pub(super) fn lower_uldc(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 6)).unwrap_or(UREG_URZ);
        let indexed = insn.op12() == 0xABB;
        let idx_reg = if indexed {
            u8::try_from(insn.bits(24, 6)).unwrap_or(UREG_URZ)
        } else {
            UREG_URZ
        };
        let imm_off = i32::from(u16::try_from(insn.bits(38, 16)).unwrap_or(0).cast_signed());
        let bank = insn.bits(54, 5);
        let width = insn.bits(73, 3);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ULDC constant buffer bank >= 32",
            });
        }
        if width > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ULDC unsupported width",
            });
        }
        let dyn_idx = if indexed && idx_reg != UREG_URZ {
            Some(self.read_ur(idx_reg))
        } else {
            None
        };
        self.lower_cbuf_load_common(dst, dyn_idx, imm_off, bank, width, true, guard, insn.offset)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared static/dynamic cbuf load helper for LDC and ULDC"
    )]
    fn lower_cbuf_load_common(
        &mut self,
        dst: u8,
        dyn_idx: Option<ValueId>,
        imm_off: i32,
        bank: u32,
        width: u32,
        uniform: bool,
        guard: Option<ValueId>,
        insn_offset: u32,
    ) -> Result<(), ShaderError> {
        let zero_reg = if uniform { UREG_URZ } else { REG_RZ };
        let word_count: u8 = match width {
            0..=4 => 1,
            5 => 2,
            _ => 4,
        };
        if dst != zero_reg
            && word_count > 1
            && (!dst.is_multiple_of(word_count)
                || dst.saturating_add(word_count) > zero_reg)
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn_offset,
                detail: "Ampere LDC/ULDC unaligned multi-word destination",
            });
        }

        if let Some(idx_val) = dyn_idx {
            let base_off = if imm_off == 0 {
                idx_val
            } else {
                let k = self.const_u32(imm_off.cast_unsigned());
                self.emit(Some(IrType::U32), Inst::IAdd(idx_val, k))
            };
            if width < 4 {
                let mask = self.const_u32(!3u32);
                let aligned = self.emit(Some(IrType::U32), Inst::BitAnd(base_off, mask));
                let word = self.emit(
                    Some(IrType::U32),
                    Inst::LoadCbufDynamic {
                        binding: bank,
                        byte_offset: aligned,
                    },
                );
                let extracted = self.extract_subword(word, base_off, width);
                self.write_dst(dst, extracted, uniform, guard);
            } else {
                for k in 0..word_count {
                    let off_k = if k == 0 {
                        base_off
                    } else {
                        let d = self.const_u32(u32::from(k).saturating_mul(4));
                        self.emit(Some(IrType::U32), Inst::IAdd(base_off, d))
                    };
                    let val = self.emit(
                        Some(IrType::U32),
                        Inst::LoadCbufDynamic {
                            binding: bank,
                            byte_offset: off_k,
                        },
                    );
                    if dst != zero_reg {
                        self.write_dst(dst.saturating_add(k), val, uniform, guard);
                    }
                }
            }
            return Ok(());
        }

        // Static constant buffer offset
        let base_u32 = u32::try_from(imm_off).map_err(|_| ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "Ampere negative static constant buffer offset",
        })?;
        if width < 4 {
            let aligned = base_u32 & !3u32;
            let word = self.read_cbuf_u32(bank, aligned, insn_offset)?;
            let off_val = self.const_u32(base_u32);
            let extracted = self.extract_subword(word, off_val, width);
            self.write_dst(dst, extracted, uniform, guard);
        } else {
            for k in 0..word_count {
                let off_k = base_u32.saturating_add(u32::from(k).saturating_mul(4));
                let val = self.read_cbuf_u32(bank, off_k, insn_offset)?;
                let orig = if off_k.is_multiple_of(4) {
                    Some(CbufOrigin::Exact {
                        bank,
                        byte_offset: off_k,
                    })
                } else {
                    None
                };
                if dst != zero_reg {
                    self.write_dst_with_origin(dst.saturating_add(k), val, uniform, guard, orig);
                }
            }
        }
        Ok(())
    }

    /// Resolves an Ampere 64-bit global address `(reg, uniform, signed_offset24)` into Model `(a)`
    /// `(cbuf_binding, cbuf_byte_offset, dynamic_byte_offset)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Ampere global address encodes GPR + UREG + signed 24-bit displacement"
    )]
    fn resolve_global_ssbo_addr(
        &mut self,
        reg: u8,
        reg_pair: bool,
        use_uniform: bool,
        uniform_reg: u8,
        uniform_pair: bool,
        offset24: u32,
        insn_offset: u32,
    ) -> Result<(u32, u32, ValueId), ShaderError> {
        let signed_off = sign_extend_24(offset24).cast_unsigned();
        let add_delta = |ctx: &mut Self, base: ValueId, delta: u32| -> ValueId {
            if delta == 0 {
                base
            } else {
                let d = ctx.const_u32(delta);
                ctx.emit(Some(IrType::U32), Inst::IAdd(base, d))
            }
        };

        // 1. General-purpose register base (e.g. `LDG.E Rd, [R2 + imm]` or `[R2 + UR0 + imm]`).
        // The per-thread register is tried before the uniform operand: SM80+ code loads the
        // global memory descriptor `c[0][0x118]` into that UR for every LDG/STG, so a UR that
        // came from the constant buffer is not by itself the buffer's base. The UR value is still
        // added to the offset, which keeps the address exact whichever operand holds the base.
        if reg < REG_RZ {
            let r_orig = self.reg_origins.get(&reg).copied();
            let r_lo = self.read_u32(reg);
            if let Some(orig) = r_orig {
                let (bank, byte_offset) = orig.base();
                let mut dyn_off = match orig {
                    CbufOrigin::Exact { .. } => self.const_u32(0),
                    CbufOrigin::Based { .. } | CbufOrigin::Pair { .. } => {
                        let base_lo = self.read_cbuf_u32(bank, byte_offset, insn_offset)?;
                        self.emit(Some(IrType::U32), Inst::ISub(r_lo, base_lo))
                    }
                };
                if use_uniform && uniform_reg < UREG_URZ {
                    let u_val = self.read_ur(uniform_reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, u_val));
                }
                let _ = reg_pair;
                return Ok((bank, byte_offset, add_delta(self, dyn_off, signed_off)));
            }
        }

        // 2. Uniform register base (e.g. `LDG.E Rd, [UR4 + R2 + imm]` where UR4:UR5 came from ULDC.64)
        if use_uniform && uniform_reg < UREG_URZ {
            let u_orig = self.ureg_origins.get(&uniform_reg).copied();
            if let Some(orig) = u_orig {
                let (bank, byte_offset) = orig.base();
                let u_lo = self.read_ur(uniform_reg);
                let mut dyn_off = match orig {
                    CbufOrigin::Exact { .. } => self.const_u32(0),
                    CbufOrigin::Based { .. } | CbufOrigin::Pair { .. } => {
                        let base_lo = self.read_cbuf_u32(bank, byte_offset, insn_offset)?;
                        self.emit(Some(IrType::U32), Inst::ISub(u_lo, base_lo))
                    }
                };
                if reg != REG_RZ {
                    let r_val = self.read_u32(reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, r_val));
                }
                let _ = uniform_pair;
                return Ok((bank, byte_offset, add_delta(self, dyn_off, signed_off)));
            }
        }

        if reg < REG_RZ {
            let r_lo = self.read_u32(reg);
            // Fallback: SSA trace on r_lo (or IAdd arm of r_lo)
            if let Ok((bank, byte_offset)) = self.resolve_cbuf_handle(r_lo, None, insn_offset) {
                let mut dyn_off = self.const_u32(0);
                if use_uniform && uniform_reg < UREG_URZ {
                    let u_val = self.read_ur(uniform_reg);
                    dyn_off = self.emit(Some(IrType::U32), Inst::IAdd(dyn_off, u_val));
                }
                return Ok((bank, byte_offset, add_delta(self, dyn_off, signed_off)));
            }
        }

        // 3. Fallback SSA trace on uniform_reg
        if use_uniform && uniform_reg < UREG_URZ {
            let u_lo = self.read_ur(uniform_reg);
            if let Ok((bank, byte_offset)) = self.resolve_cbuf_handle(u_lo, None, insn_offset) {
                let dyn_off = if reg == REG_RZ {
                    self.const_u32(0)
                } else {
                    self.read_u32(reg)
                };
                return Ok((bank, byte_offset, add_delta(self, dyn_off, signed_off)));
            }
        }

        self.origin_missing = true;
        if self.probing_origins {
            return Ok((0, 0, self.const_u32(0)));
        }
        Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "Ampere global memory address not resolvable to cbuf SSBO (Model a)",
        })
    }

    pub(super) fn lower_ldg(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let uniform_form = insn.op12() == 0x981;
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let (use_uniform, uniform_reg, uniform_pair, reg_pair, pred_field, pred_neg) =
            if uniform_form {
                (
                    insn.bits(91, 1) != 0,
                    u8::try_from(insn.bits(32, 6)).unwrap_or(UREG_URZ),
                    insn.bits(72, 1) != 0,
                    insn.bits(90, 1) != 0,
                    u8::try_from(insn.bits(64, 3)).unwrap_or(0),
                    insn.bits(67, 1) != 0,
                )
            } else {
                (false, UREG_URZ, false, insn.bits(72, 1) != 0, 0u8, false)
            };
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDG unsupported memory type",
            });
        }
        let (cbuf_binding, cbuf_byte_offset, byte_offset) = self.resolve_global_ssbo_addr(
            reg,
            reg_pair,
            use_uniform,
            uniform_reg,
            uniform_pair,
            offset24,
            insn.offset,
        )?;

        let zero_pred = if pred_field != 0 || pred_neg {
            Some(self.read_pred(7u8.saturating_sub(pred_field), pred_neg))
        } else {
            None
        };
        let apply_zero = |ctx: &mut Self, v: ValueId| -> ValueId {
            if let Some(en) = zero_pred {
                let z = ctx.const_u32(0);
                ctx.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond: en,
                        if_true: v,
                        if_false: z,
                        ty: IrType::U32,
                    },
                )
            } else {
                v
            }
        };

        match mem_type {
            0..=3 => {
                let access_bytes = if mem_type < 2 { 1u8 } else { 2u8 };
                let word = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        access_bytes,
                    },
                );
                let base_lo = self.read_cbuf_u32(cbuf_binding, cbuf_byte_offset, insn.offset)?;
                let eff_byte = self.emit(Some(IrType::U32), Inst::IAdd(byte_offset, base_lo));
                let extracted = self.extract_subword(word, eff_byte, mem_type);
                let final_v = apply_zero(self, extracted);
                self.write_u32(dst, final_v, guard);
            }
            4 => {
                let val = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        access_bytes: 4,
                    },
                );
                let final_v = apply_zero(self, val);
                self.write_u32(dst, final_v, guard);
            }
            5 | 6 => {
                let count: u8 = if mem_type == 5 { 2 } else { 4 };
                if dst != REG_RZ
                    && (!dst.is_multiple_of(count)
                        || dst.checked_add(count).is_none())
                {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere LDG unaligned multi-word destination",
                    });
                }
                let in_bounds = self.emit(
                    Some(IrType::U1),
                    Inst::SsboInBounds {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        width_bytes: u32::from(count).saturating_mul(4),
                    },
                );
                let zero = self.const_u32(0);
                for k in 0..count {
                    let off_k = if k == 0 {
                        byte_offset
                    } else {
                        let d = self.const_u32(u32::from(k).saturating_mul(4));
                        self.emit(Some(IrType::U32), Inst::IAdd(byte_offset, d))
                    };
                    let raw = self.emit(
                        Some(IrType::U32),
                        Inst::LoadGlobalU32 {
                            cbuf_binding,
                            cbuf_byte_offset,
                            byte_offset: off_k,
                            access_bytes: 4,
                        },
                    );
                    let bounded = self.emit(
                        Some(IrType::U32),
                        Inst::Select {
                            cond: in_bounds,
                            if_true: raw,
                            if_false: zero,
                            ty: IrType::U32,
                        },
                    );
                    let final_v = apply_zero(self, bounded);
                    if dst != REG_RZ {
                        self.write_u32(dst.saturating_add(k), final_v, guard);
                    }
                }
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere LDG unsupported memory type",
                });
            }
        }
        Ok(())
    }

    pub(super) fn lower_stg(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let uniform_form = insn.op12() == 0x986;
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let (use_uniform, uniform_reg, uniform_pair, reg_pair) = if uniform_form {
            (
                insn.bits(91, 1) != 0,
                u8::try_from(insn.bits(64, 6)).unwrap_or(UREG_URZ),
                insn.bits(72, 1) != 0,
                insn.bits(90, 1) != 0,
            )
        } else {
            (false, UREG_URZ, false, insn.bits(72, 1) != 0)
        };
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere STG unsupported memory type",
            });
        }
        let (cbuf_binding, cbuf_byte_offset, byte_offset) = self.resolve_global_ssbo_addr(
            reg,
            reg_pair,
            use_uniform,
            uniform_reg,
            uniform_pair,
            offset24,
            insn.offset,
        )?;

        match mem_type {
            0..=3 => {
                let (width_bits, mask) = if mem_type < 2 {
                    (8u32, 24u32)
                } else {
                    (16u32, 16u32)
                };
                let src_val = self.read_u32(data);
                let base_lo = self.read_cbuf_u32(cbuf_binding, cbuf_byte_offset, insn.offset)?;
                self.emit_predicated_side_effect(guard, |c| {
                    let old_word = c.emit(
                        Some(IrType::U32),
                        Inst::LoadGlobalU32 {
                            cbuf_binding,
                            cbuf_byte_offset,
                            byte_offset,
                            access_bytes: 4,
                        },
                    );
                    let eff_byte = c.emit(Some(IrType::U32), Inst::IAdd(byte_offset, base_lo));
                    let c3 = c.const_u32(3);
                    let sh = c.emit(Some(IrType::U32), Inst::Shl(eff_byte, c3));
                    let cmask = c.const_u32(mask);
                    let bit_off = c.emit(Some(IrType::U32), Inst::BitAnd(sh, cmask));
                    let cnt = c.const_u32(width_bits);
                    let merged = c.emit(
                        Some(IrType::U32),
                        Inst::BitFieldInsert {
                            base: old_word,
                            insert: src_val,
                            offset: bit_off,
                            count: cnt,
                        },
                    );
                    c.emit(
                        None,
                        Inst::StoreGlobalU32 {
                            cbuf_binding,
                            cbuf_byte_offset,
                            byte_offset,
                            value: merged,
                        },
                    );
                });
            }
            4..=6 => {
                let count: u8 = match mem_type {
                    4 => 1,
                    5 => 2,
                    _ => 4,
                };
                if data != REG_RZ
                    && count > 1
                    && (!data.is_multiple_of(count)
                        || data.checked_add(count).is_none())
                {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere STG unaligned multi-word source",
                    });
                }
                let mut vals = Vec::with_capacity(usize::from(count));
                for k in 0..count {
                    let r = if data == REG_RZ {
                        REG_RZ
                    } else {
                        data.saturating_add(k)
                    };
                    vals.push(self.read_u32(r));
                }
                self.emit_predicated_side_effect(guard, |c| {
                    for (k, &v) in vals.iter().enumerate() {
                        let off_k = if k == 0 {
                            byte_offset
                        } else {
                            let d = c.const_u32(u32::try_from(k).unwrap_or(0).saturating_mul(4));
                            c.emit(Some(IrType::U32), Inst::IAdd(byte_offset, d))
                        };
                        c.emit(
                            None,
                            Inst::StoreGlobalU32 {
                                cbuf_binding,
                                cbuf_byte_offset,
                                byte_offset: off_k,
                                value: v,
                            },
                        );
                    }
                });
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere STG unsupported memory type",
                });
            }
        }
        Ok(())
    }

    pub(super) fn lower_atomg(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let reduction = insn.op12() == 0x98E;
        let uniform_form = insn.op12() == 0x9A8;
        let dst = if reduction {
            REG_RZ
        } else {
            u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ)
        };
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let (use_uniform, uniform_reg, uniform_pair, reg_pair) = if uniform_form {
            (
                insn.bits(91, 1) != 0,
                u8::try_from(insn.bits(64, 6)).unwrap_or(UREG_URZ),
                insn.bits(72, 1) != 0,
                insn.bits(70, 1) != 0,
            )
        } else {
            (false, UREG_URZ, false, insn.bits(72, 1) != 0)
        };
        let mem_type = insn.bits(73, 3);
        let atom_code = if reduction {
            insn.bits(87, 3)
        } else {
            insn.bits(87, 4)
        };
        let op = if mem_type == 5 && atom_code == 0 {
            AtomicOp::F32Add
        } else if mem_type <= 1 {
            decode_atomic_op(atom_code, mem_type == 1, insn.offset)?
        } else {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ATOMG/RED unsupported type",
            });
        };
        let (cbuf_binding, cbuf_byte_offset, byte_offset) = self.resolve_global_ssbo_addr(
            reg,
            reg_pair,
            use_uniform,
            uniform_reg,
            uniform_pair,
            offset24,
            insn.offset,
        )?;
        let val = self.read_u32(data);
        if guard.is_some() {
            let res_local = if dst == REG_RZ {
                None
            } else {
                let loc = self.program.new_local(IrType::U32);
                let old_dst = self.read_u32(dst);
                self.emit(
                    None,
                    Inst::StoreLocal {
                        local: loc,
                        value: old_dst,
                    },
                );
                Some(loc)
            };
            self.emit_predicated_side_effect(guard, |c| {
                let old = c.emit(
                    Some(IrType::U32),
                    Inst::AtomicGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        op,
                        value: val,
                    },
                );
                if let Some(loc) = res_local {
                    c.emit(
                        None,
                        Inst::StoreLocal {
                            local: loc,
                            value: old,
                        },
                    );
                }
            });
            if let Some(loc) = res_local {
                let loaded = self.emit(Some(IrType::U32), Inst::LoadLocal(loc));
                self.write_u32(dst, loaded, None);
            }
        } else {
            let old = self.emit(
                Some(IrType::U32),
                Inst::AtomicGlobalU32 {
                    cbuf_binding,
                    cbuf_byte_offset,
                    byte_offset,
                    op,
                    value: val,
                },
            );
            if dst != REG_RZ {
                self.write_u32(dst, old, None);
            }
        }
        Ok(())
    }

    fn compute_shared_offset(&mut self, reg: u8, stride: u32, offset24: u32) -> ValueId {
        if reg == REG_RZ {
            return self.const_u32(offset24);
        }
        let mut base = self.read_u32(reg);
        if stride != 0 {
            let s = self.const_u32(stride.saturating_add(1));
            base = self.emit(Some(IrType::U32), Inst::Shl(base, s));
        }
        let rel = sign_extend_24(offset24);
        if rel == 0 {
            base
        } else {
            let d = self.const_u32(rel.cast_unsigned());
            self.emit(Some(IrType::U32), Inst::IAdd(base, d))
        }
    }

    pub(super) fn lower_ldl(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDL unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, 0, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            let word = self.emit(
                Some(IrType::U32),
                Inst::LoadLocalMemU32 {
                    word_index: word_idx,
                },
            );
            let extracted = self.extract_subword(word, byte_off, mem_type);
            self.write_u32(dst, extracted, guard);
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            for k in 0..count {
                let idx_k = if k == 0 {
                    word_idx
                } else {
                    let d = self.const_u32(u32::from(k));
                    self.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                };
                let v = self.emit(
                    Some(IrType::U32),
                    Inst::LoadLocalMemU32 { word_index: idx_k },
                );
                if dst != REG_RZ && dst.saturating_add(k) < REG_RZ {
                    self.write_u32(dst.saturating_add(k), v, guard);
                }
            }
        }
        Ok(())
    }

    pub(super) fn lower_stl(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere STL unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, 0, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            let (bits, mask) = if mem_type < 2 {
                (8u32, 24u32)
            } else {
                (16u32, 16u32)
            };
            let val = self.read_u32(data);
            self.emit_predicated_side_effect(guard, |c| {
                let old = c.emit(
                    Some(IrType::U32),
                    Inst::LoadLocalMemU32 {
                        word_index: word_idx,
                    },
                );
                let c3 = c.const_u32(3);
                let sh = c.emit(Some(IrType::U32), Inst::Shl(byte_off, c3));
                let cmask = c.const_u32(mask);
                let bit_off = c.emit(Some(IrType::U32), Inst::BitAnd(sh, cmask));
                let cnt = c.const_u32(bits);
                let merged = c.emit(
                    Some(IrType::U32),
                    Inst::BitFieldInsert {
                        base: old,
                        insert: val,
                        offset: bit_off,
                        count: cnt,
                    },
                );
                c.emit(
                    None,
                    Inst::StoreLocalMemU32 {
                        word_index: word_idx,
                        value: merged,
                    },
                );
            });
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            let mut vals = Vec::with_capacity(usize::from(count));
            for k in 0..count {
                let r = if data == REG_RZ {
                    REG_RZ
                } else {
                    data.saturating_add(k)
                };
                vals.push(self.read_u32(r));
            }
            self.emit_predicated_side_effect(guard, |c| {
                for (k, &v) in vals.iter().enumerate() {
                    let idx_k = if k == 0 {
                        word_idx
                    } else {
                        let d = c.const_u32(u32::try_from(k).unwrap_or(0));
                        c.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                    };
                    c.emit(
                        None,
                        Inst::StoreLocalMemU32 {
                            word_index: idx_k,
                            value: v,
                        },
                    );
                }
            });
        }
        Ok(())
    }

    pub(super) fn lower_lds(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        let stride = insn.bits(78, 2);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDS unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, stride, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            let word = self.emit(
                Some(IrType::U32),
                Inst::LoadSharedU32 {
                    word_index: word_idx,
                },
            );
            let extracted = self.extract_subword(word, byte_off, mem_type);
            self.write_u32(dst, extracted, guard);
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            for k in 0..count {
                let idx_k = if k == 0 {
                    word_idx
                } else {
                    let d = self.const_u32(u32::from(k));
                    self.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                };
                let v = self.emit(Some(IrType::U32), Inst::LoadSharedU32 { word_index: idx_k });
                if dst != REG_RZ && dst.saturating_add(k) < REG_RZ {
                    self.write_u32(dst.saturating_add(k), v, guard);
                }
            }
        }
        Ok(())
    }

    pub(super) fn lower_sts(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        let stride = insn.bits(78, 2);
        if mem_type > 6 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere STS unsupported width",
            });
        }
        let byte_off = self.compute_shared_offset(reg, stride, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        if mem_type < 4 {
            let (bits, mask) = if mem_type < 2 {
                (8u32, 24u32)
            } else {
                (16u32, 16u32)
            };
            let val = self.read_u32(data);
            self.emit_predicated_side_effect(guard, |c| {
                let old = c.emit(
                    Some(IrType::U32),
                    Inst::LoadSharedU32 {
                        word_index: word_idx,
                    },
                );
                let c3 = c.const_u32(3);
                let sh = c.emit(Some(IrType::U32), Inst::Shl(byte_off, c3));
                let cmask = c.const_u32(mask);
                let bit_off = c.emit(Some(IrType::U32), Inst::BitAnd(sh, cmask));
                let cnt = c.const_u32(bits);
                let merged = c.emit(
                    Some(IrType::U32),
                    Inst::BitFieldInsert {
                        base: old,
                        insert: val,
                        offset: bit_off,
                        count: cnt,
                    },
                );
                c.emit(
                    None,
                    Inst::StoreSharedU32 {
                        word_index: word_idx,
                        value: merged,
                    },
                );
            });
        } else {
            let count: u8 = match mem_type {
                4 => 1,
                5 => 2,
                _ => 4,
            };
            let mut vals = Vec::with_capacity(usize::from(count));
            for k in 0..count {
                let r = if data == REG_RZ {
                    REG_RZ
                } else {
                    data.saturating_add(k)
                };
                vals.push(self.read_u32(r));
            }
            self.emit_predicated_side_effect(guard, |c| {
                for (k, &v) in vals.iter().enumerate() {
                    let idx_k = if k == 0 {
                        word_idx
                    } else {
                        let d = c.const_u32(u32::try_from(k).unwrap_or(0));
                        c.emit(Some(IrType::U32), Inst::IAdd(word_idx, d))
                    };
                    c.emit(
                        None,
                        Inst::StoreSharedU32 {
                            word_index: idx_k,
                            value: v,
                        },
                    );
                }
            });
        }
        Ok(())
    }

    pub(super) fn lower_atoms(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let offset24 = insn.bits(40, 24);
        let mem_type = insn.bits(73, 3);
        let stride = insn.bits(78, 2);
        let atom_code = insn.bits(87, 4);
        if mem_type > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere ATOMS unsupported type",
            });
        }
        let op = decode_atomic_op(atom_code, mem_type == 1, insn.offset)?;
        let byte_off = self.compute_shared_offset(reg, stride, offset24);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        let val = self.read_u32(data);
        if guard.is_some() {
            let res_local = if dst == REG_RZ {
                None
            } else {
                let loc = self.program.new_local(IrType::U32);
                let old_dst = self.read_u32(dst);
                self.emit(
                    None,
                    Inst::StoreLocal {
                        local: loc,
                        value: old_dst,
                    },
                );
                Some(loc)
            };
            self.emit_predicated_side_effect(guard, |c| {
                let old = c.emit(
                    Some(IrType::U32),
                    Inst::AtomicSharedU32 {
                        word_index: word_idx,
                        op,
                        value: val,
                    },
                );
                if let Some(loc) = res_local {
                    c.emit(
                        None,
                        Inst::StoreLocal {
                            local: loc,
                            value: old,
                        },
                    );
                }
            });
            if let Some(loc) = res_local {
                let loaded = self.emit(Some(IrType::U32), Inst::LoadLocal(loc));
                self.write_u32(dst, loaded, None);
            }
        } else {
            let old = self.emit(
                Some(IrType::U32),
                Inst::AtomicSharedU32 {
                    word_index: word_idx,
                    op,
                    value: val,
                },
            );
            if dst != REG_RZ {
                self.write_u32(dst, old, None);
            }
        }
        Ok(())
    }

    pub(super) fn lower_atoms_popc(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let stride = insn.bits(78, 2);
        let byte_off = self.compute_shared_offset(reg, stride, 0);
        let c2 = self.const_u32(2);
        let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
        let one = self.const_u32(1);
        self.emit_predicated_side_effect(guard, |c| {
            let _ = c.emit(
                Some(IrType::U32),
                Inst::AtomicSharedU32 {
                    word_index: word_idx,
                    op: AtomicOp::IAdd,
                    value: one,
                },
            );
        });
        let _ = CmpOp::Eq;
    }

    pub(super) fn lower_bar(
        &mut self,
        insn: &AmpereInsn,
        raw_guard: AmpereGuard,
    ) -> Result<(), ShaderError> {
        if !raw_guard.is_always_true() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere predicated BAR.SYNC not supported",
            });
        }
        self.emit(None, Inst::ControlBarrier);
        Ok(())
    }

    pub(super) fn lower_membar(&mut self, insn: &AmpereInsn, guard: Option<ValueId>) {
        let scope = if insn.bits(76, 3) == 0 {
            BarrierScope::Workgroup
        } else {
            BarrierScope::Device
        };
        self.emit_predicated_side_effect(guard, |c| {
            c.emit(None, Inst::MemoryBarrier(scope));
        });
    }

    /// Transposes an 8x8 b16 register matrix across the 32-lane warp (`MOVM.16.MT88` & `LDSM.*.T`).
    ///
    /// Matches `Vibeden/src/shader_recompiler/frontend/ampere/ops_half.cpp` `TransposeB16`:
    /// lane `l` (`r = l / 4`, `q = l % 4`) gathers elements `(2q, r)` and `(2q + 1, r)`.
    fn transpose_b16(&mut self, value: ValueId) -> ValueId {
        let lane = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId));
        let c3 = self.const_u32(3);
        let c4 = self.const_u32(4);
        let c2 = self.const_u32(2);
        let c16 = self.const_u32(16);
        let mask16 = self.const_u32(0xFFFF);

        let lane_mod4 = self.emit(Some(IrType::U32), Inst::BitAnd(lane, c3));
        let lane_hi = self.emit(Some(IrType::U32), Inst::Shl(lane_mod4, c3));
        let lane_div8 = self.emit(Some(IrType::U32), Inst::ShrU(lane, c3));
        let low_lane = self.emit(Some(IrType::U32), Inst::IAdd(lane_hi, lane_div8));
        let high_lane = self.emit(Some(IrType::U32), Inst::IAdd(low_lane, c4));

        let lane_bit2 = self.emit(Some(IrType::U32), Inst::BitAnd(lane, c4));
        let shift = self.emit(Some(IrType::U32), Inst::Shl(lane_bit2, c2));

        let shuf0 = self.emit(
            Some(IrType::U32),
            Inst::SubgroupShuffle {
                mode: ShuffleMode::Idx,
                value,
                lane_or_delta: low_lane,
            },
        );
        let first_shifted = self.emit(Some(IrType::U32), Inst::ShrU(shuf0, shift));
        let first = self.emit(Some(IrType::U32), Inst::BitAnd(first_shifted, mask16));

        let shuf1 = self.emit(
            Some(IrType::U32),
            Inst::SubgroupShuffle {
                mode: ShuffleMode::Idx,
                value,
                lane_or_delta: high_lane,
            },
        );
        let second_shifted = self.emit(Some(IrType::U32), Inst::ShrU(shuf1, shift));
        let second = self.emit(Some(IrType::U32), Inst::BitAnd(second_shifted, mask16));
        let second_hi = self.emit(Some(IrType::U32), Inst::Shl(second, c16));
        self.emit(Some(IrType::U32), Inst::BitOr(first, second_hi))
    }

    /// `MOVM.16.MT88` (`0x23A`): warp-wide 8x8 b16 register matrix transpose.
    pub(super) fn lower_movm(
        &mut self,
        insn: &AmpereInsn,
        raw_guard: AmpereGuard,
    ) -> Result<(), ShaderError> {
        if !raw_guard.is_always_true() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere predicated MOVM not supported",
            });
        }
        if insn.bits(78, 2) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere MOVM unsupported layout mode",
            });
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let val = self.read_u32(src);
        let transposed = self.transpose_b16(val);
        self.write_u32(dst, transposed, None);
        Ok(())
    }

    /// `LDSM` (`0x83B`): warp-wide shared-memory matrix load (`LDSM.16.M88.1/.2/.4`, optional `.T`).
    ///
    /// Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/ops_half.cpp:273`.
    pub(super) fn lower_ldsm(
        &mut self,
        insn: &AmpereInsn,
        raw_guard: AmpereGuard,
    ) -> Result<(), ShaderError> {
        if !raw_guard.is_always_true() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere predicated LDSM not supported",
            });
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let addr_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let uniform_reg = u8::try_from(insn.bits(32, 6)).unwrap_or(UREG_URZ);
        let offset24 = sign_extend_24(insn.bits(40, 24)).cast_unsigned();
        let count_select = insn.bits(72, 2);
        let layout_select = insn.bits(78, 2);
        let uniform_addr = insn.bits(91, 1) != 0;

        let matrices: u8 = match count_select {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere LDSM unsupported matrix count",
                });
            }
        };
        if layout_select > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDSM unsupported matrix layout",
            });
        }
        if dst != REG_RZ
            && (!dst.is_multiple_of(matrices)
                || usize::from(dst).saturating_add(usize::from(matrices)) > usize::from(REG_RZ))
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDSM unaligned destination register range",
            });
        }

        let mut address = self.read_u32(addr_reg);
        if uniform_addr && uniform_reg < UREG_URZ {
            let u_val = self.read_ur(uniform_reg);
            address = self.emit(Some(IrType::U32), Inst::IAdd(address, u_val));
        }

        let lane = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId));
        let c2 = self.const_u32(2);
        let c3 = self.const_u32(3);
        let row = self.emit(Some(IrType::U32), Inst::ShrU(lane, c2));
        let col_idx = self.emit(Some(IrType::U32), Inst::BitAnd(lane, c3));
        let col_bytes = self.emit(Some(IrType::U32), Inst::Shl(col_idx, c2));

        let mut loaded = Vec::with_capacity(usize::from(matrices));
        for matrix in 0..matrices {
            let src_lane = if matrix == 0 {
                row
            } else {
                let d = self.const_u32(u32::from(matrix).saturating_mul(8));
                self.emit(Some(IrType::U32), Inst::IAdd(row, d))
            };
            let row_addr = self.emit(
                Some(IrType::U32),
                Inst::SubgroupShuffle {
                    mode: ShuffleMode::Idx,
                    value: address,
                    lane_or_delta: src_lane,
                },
            );
            let with_col = self.emit(Some(IrType::U32), Inst::IAdd(row_addr, col_bytes));
            let byte_addr = if offset24 == 0 {
                with_col
            } else {
                let off_v = self.const_u32(offset24);
                self.emit(Some(IrType::U32), Inst::IAdd(with_col, off_v))
            };
            let word_idx = self.emit(Some(IrType::U32), Inst::ShrU(byte_addr, c2));
            let mut val = self.emit(
                Some(IrType::U32),
                Inst::LoadSharedU32 {
                    word_index: word_idx,
                },
            );
            if layout_select == 1 {
                val = self.transpose_b16(val);
            }
            loaded.push(val);
        }

        if dst != REG_RZ {
            for (matrix, val) in loaded.into_iter().enumerate() {
                let target = dst.saturating_add(u8::try_from(matrix).unwrap_or(0));
                self.write_u32(target, val, None);
            }
        }
        Ok(())
    }

    /// `LDGSTS` (`0xFAE`): synchronous global-to-shared memory copy (32/64/128-bit, descriptor & promoted forms).
    ///
    /// Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_memory.cpp:484,lowering/memory.h:331}`.
    pub(super) fn lower_ldgsts(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let shared_reg = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let global_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        if global_reg >= REG_RZ.saturating_sub(1) || !global_reg.is_multiple_of(2) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDGSTS global address must be an aligned register pair",
            });
        }
        if insn.bits(44, 4) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere LDGSTS unsupported offset flags",
            });
        }
        let width_code = insn.bits(73, 3);
        let words: u32 = match width_code {
            4 => 1,
            5 => 2,
            6 => 4,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere LDGSTS unsupported copy width",
                });
            }
        };

        let global_imm12 = insn.bits(32, 12);
        let global_offset = ((global_imm12 << 20).cast_signed()) >> 20;
        let shared_offset =
            i32::from(u16::try_from(insn.bits(48, 16)).unwrap_or(0).cast_signed())
                .saturating_mul(16);

        // Promoted form sets bit 72 + bit 66 and stores enable negate at bit 90;
        // descriptor form clears bit 72 and stores enable negate at bit 70.
        let promoted_copy = insn.bits(72, 1) != 0 && insn.bits(66, 1) != 0;
        let enable_idx = u8::try_from(insn.bits(87, 3)).unwrap_or(PRED_PT);
        let enable_neg = if promoted_copy {
            insn.bits(90, 1) != 0
        } else {
            insn.bits(70, 1) != 0
        };
        let always_disabled = enable_idx == PRED_PT && enable_neg;
        let always_enabled = enable_idx == PRED_PT && !enable_neg;

        let shared_base = self.read_u32(shared_reg);
        let enabled_val = if always_enabled || always_disabled {
            None
        } else {
            Some(self.read_pred(enable_idx, enable_neg))
        };

        let resolved_global = if always_disabled {
            None
        } else {
            let off24 = global_offset.cast_unsigned() & 0x00FF_FFFF;
            Some(self.resolve_global_ssbo_addr(
                global_reg,
                true,
                false,
                UREG_URZ,
                false,
                off24,
                insn.offset,
            )?)
        };

        self.emit_predicated_side_effect(guard, |c| {
            let zero = c.const_u32(0);
            let c2 = c.const_u32(2);
            for k in 0..words {
                let delta = k.saturating_mul(4);
                let val = if let Some((cbuf_binding, cbuf_byte_offset, base_byte_off)) =
                    resolved_global
                {
                    let g_off = if delta == 0 {
                        base_byte_off
                    } else {
                        let d = c.const_u32(delta);
                        c.emit(Some(IrType::U32), Inst::IAdd(base_byte_off, d))
                    };
                    let loaded = c.emit(
                        Some(IrType::U32),
                        Inst::LoadGlobalU32 {
                            cbuf_binding,
                            cbuf_byte_offset,
                            byte_offset: g_off,
                            access_bytes: 4,
                        },
                    );
                    if let Some(en) = enabled_val {
                        c.emit(
                            Some(IrType::U32),
                            Inst::Select {
                                cond: en,
                                if_true: loaded,
                                if_false: zero,
                                ty: IrType::U32,
                            },
                        )
                    } else {
                        loaded
                    }
                } else {
                    zero
                };

                let s_delta = shared_offset.wrapping_add(delta.cast_signed()).cast_unsigned();
                let s_byte = if s_delta == 0 {
                    shared_base
                } else {
                    let d = c.const_u32(s_delta);
                    c.emit(Some(IrType::U32), Inst::IAdd(shared_base, d))
                };
                let word_idx = c.emit(Some(IrType::U32), Inst::ShrU(s_byte, c2));
                c.emit(
                    None,
                    Inst::StoreSharedU32 {
                        word_index: word_idx,
                        value: val,
                    },
                );
            }
            c.emit(None, Inst::MemoryBarrier(BarrierScope::Workgroup));
        });
        Ok(())
    }

    /// `HMMA` (`0x23C`): warp-wide Tensor Core matrix multiply-accumulate (`16x8x8` & `16x8x16`,
    /// FP16 inputs A/B with FP16 or FP32 accumulator/destination), lowered to pure Vulkan 1.3
    /// subgroup shuffles + FP32/FP16 arithmetic (no cooperative-matrix extension required).
    ///
    /// Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_half.cpp:315,ampere_isa_table.h:54}`.
    #[expect(
        clippy::too_many_lines,
        reason = "single warp-wide HMMA.1688/.16816 FP16/FP32 matrix multiply-accumulate lowering"
    )]
    pub(super) fn lower_hmma(
        &mut self,
        insn: &AmpereInsn,
        raw_guard: AmpereGuard,
    ) -> Result<(), ShaderError> {
        if !raw_guard.is_always_true() {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere predicated HMMA not supported",
            });
        }
        if insn.bits(82, 2) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere HMMA non-FP16 input type (BF16/TF32) not supported",
            });
        }
        let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let reg_a = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let reg_b = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let reg_c = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let deep = insn.bits(75, 1) != 0;
        let dst_f32 = insn.bits(76, 1) != 0;
        let src_c_f32 = insn.bits(78, 1) != 0;

        let depth: usize = if deep { 16 } else { 8 };
        let a_count: u8 = if deep { 4 } else { 2 };
        let b_count: u8 = if deep { 2 } else { 1 };
        let dst_count: u8 = if dst_f32 { 4 } else { 2 };
        let c_count: u8 = if src_c_f32 { 4 } else { 2 };

        if (dst != REG_RZ
            && (!dst.is_multiple_of(2)
                || usize::from(dst).saturating_add(usize::from(dst_count)) > usize::from(REG_RZ)))
            || (!reg_a.is_multiple_of(a_count)
                || usize::from(reg_a).saturating_add(usize::from(a_count)) > usize::from(REG_RZ))
            || (!reg_b.is_multiple_of(b_count)
                || usize::from(reg_b).saturating_add(usize::from(b_count)) > usize::from(REG_RZ))
            || (reg_c != REG_RZ
                && (!reg_c.is_multiple_of(2)
                    || usize::from(reg_c).saturating_add(usize::from(c_count))
                        > usize::from(REG_RZ)))
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere HMMA unaligned or out-of-range register operands",
            });
        }

        // Snapshot all source registers before writing destination (D frequently aliases C).
        let zero_f = self.const_f32(0.0f32.to_bits());
        let mut acc = [zero_f; 4];
        if reg_c != REG_RZ {
            if src_c_f32 {
                for (i, slot) in acc.iter_mut().enumerate() {
                    let r = reg_c.saturating_add(u8::try_from(i).unwrap_or(0));
                    *slot = self.read_f32(r);
                }
            } else {
                let c0 = self.read_u32(reg_c);
                let c1 = self.read_u32(reg_c.saturating_add(1));
                acc[0] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: c0,
                        high: false,
                    },
                );
                acc[1] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: c0,
                        high: true,
                    },
                );
                acc[2] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: c1,
                        high: false,
                    },
                );
                acc[3] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: c1,
                        high: true,
                    },
                );
            }
        }

        let mut a_vals = [zero_f; 4];
        for (i, slot) in a_vals.iter_mut().take(usize::from(a_count)).enumerate() {
            let r = reg_a.saturating_add(u8::try_from(i).unwrap_or(0));
            *slot = self.read_u32(r);
        }
        let mut b_vals = [zero_f; 2];
        for (i, slot) in b_vals.iter_mut().take(usize::from(b_count)).enumerate() {
            let r = reg_b.saturating_add(u8::try_from(i).unwrap_or(0));
            *slot = self.read_u32(r);
        }

        // Precompute the 4 shared A/B source lane indices once per HMMA to keep IR compact.
        let lane = self.emit(
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let mask_row = self.const_u32(0x1C);
        let mask_col = self.const_u32(3);
        let row_base = self.emit(Some(IrType::U32), Inst::BitAnd(lane, mask_row));
        let col_part = self.emit(Some(IrType::U32), Inst::BitAnd(lane, mask_col));
        let col_base = self.emit(Some(IrType::U32), Inst::Shl(col_part, mask_col));

        let mut row_lanes = [row_base; 4];
        let mut col0_lanes = [col_base; 4];
        let mut col1_lanes = [col_base; 4];
        for step in 0u32..4 {
            let idx = usize::try_from(step).unwrap_or(0);
            let a_l = if step == 0 {
                row_base
            } else {
                let s = self.const_u32(step);
                self.emit(Some(IrType::U32), Inst::IAdd(row_base, s))
            };
            let b_l0 = if step == 0 {
                col_base
            } else {
                let s = self.const_u32(step);
                self.emit(Some(IrType::U32), Inst::IAdd(col_base, s))
            };
            let s4 = self.const_u32(step.saturating_add(4));
            let b_l1 = self.emit(Some(IrType::U32), Inst::IAdd(col_base, s4));
            if let Some(slot) = row_lanes.get_mut(idx) {
                *slot = a_l;
            }
            if let Some(slot) = col0_lanes.get_mut(idx) {
                *slot = b_l0;
            }
            if let Some(slot) = col1_lanes.get_mut(idx) {
                *slot = b_l1;
            }
        }

        let f16_acc = !dst_f32 && !src_c_f32;
        let pair_count = depth / 2;
        for pair in 0..pair_count {
            let step = pair & 3;
            let a_lane = row_lanes.get(step).copied().unwrap_or(row_base);
            let b_lane0 = col0_lanes.get(step).copied().unwrap_or(col_base);
            let b_lane1 = col1_lanes.get(step).copied().unwrap_or(col_base);
            let a_base_idx = if pair >= 4 { 2 } else { 0 };
            let b_idx = pair / 4;

            let a_src0 = a_vals.get(a_base_idx).copied().unwrap_or(zero_f);
            let a_src1 = a_vals
                .get(a_base_idx.saturating_add(1))
                .copied()
                .unwrap_or(zero_f);
            let b_src = b_vals.get(b_idx).copied().unwrap_or(zero_f);

            let a_row0 = self.emit(
                Some(IrType::U32),
                Inst::SubgroupShuffle {
                    mode: ShuffleMode::Idx,
                    value: a_src0,
                    lane_or_delta: a_lane,
                },
            );
            let a_row1 = self.emit(
                Some(IrType::U32),
                Inst::SubgroupShuffle {
                    mode: ShuffleMode::Idx,
                    value: a_src1,
                    lane_or_delta: a_lane,
                },
            );
            let b_col0 = self.emit(
                Some(IrType::U32),
                Inst::SubgroupShuffle {
                    mode: ShuffleMode::Idx,
                    value: b_src,
                    lane_or_delta: b_lane0,
                },
            );
            let b_col1 = self.emit(
                Some(IrType::U32),
                Inst::SubgroupShuffle {
                    mode: ShuffleMode::Idx,
                    value: b_src,
                    lane_or_delta: b_lane1,
                },
            );

            for high in [false, true] {
                let b0 = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: b_col0,
                        high,
                    },
                );
                let b1 = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: b_col1,
                        high,
                    },
                );
                let a0 = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: a_row0,
                        high,
                    },
                );
                let a1 = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: a_row1,
                        high,
                    },
                );
                acc[0] = self.emit(Some(IrType::F32), Inst::FFma(a0, b0, acc[0]));
                acc[1] = self.emit(Some(IrType::F32), Inst::FFma(a0, b1, acc[1]));
                acc[2] = self.emit(Some(IrType::F32), Inst::FFma(a1, b0, acc[2]));
                acc[3] = self.emit(Some(IrType::F32), Inst::FFma(a1, b1, acc[3]));
            }

            // For FP16 accumulation, round intermediate sums to FP16 after each 8-product step.
            if f16_acc && step == 3 && pair.saturating_add(1) < pair_count {
                let p0 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(acc[0], acc[1]));
                let p1 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(acc[2], acc[3]));
                acc[0] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: p0,
                        high: false,
                    },
                );
                acc[1] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: p0,
                        high: true,
                    },
                );
                acc[2] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: p1,
                        high: false,
                    },
                );
                acc[3] = self.emit(
                    Some(IrType::F32),
                    Inst::UnpackHalf2x16 {
                        packed: p1,
                        high: true,
                    },
                );
            }
        }

        if dst != REG_RZ {
            if dst_f32 {
                for (i, &v) in acc.iter().enumerate() {
                    let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(v));
                    self.write_u32(dst.saturating_add(u8::try_from(i).unwrap_or(0)), bits, None);
                }
            } else {
                let d0 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(acc[0], acc[1]));
                let d1 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(acc[2], acc[3]));
                self.write_u32(dst, d0, None);
                self.write_u32(dst.saturating_add(1), d1, None);
            }
        }
        Ok(())
    }
}
