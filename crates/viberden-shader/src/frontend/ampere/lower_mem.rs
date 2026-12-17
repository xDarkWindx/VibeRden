//! Ampere `SM_86`/`SM_87` constant buffer (`LDC`, `ULDC`), global (`LDG`, `STG`, `ATOMG`, `RED`),
//! local (`LDL`, `STL`), shared (`LDS`, `STS`, `ATOMS`), and barrier (`BAR`, `MEMBAR`) lowering.
//!
//! Supports constant buffer banks `0..32` (including Ampere `NativeRootTables` banks `24..31`)
//! and `UR`-indexed dynamic constant buffer loads (`ULDC` `0xABB`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/{ops_memory,ops_misc}.cpp`.

use crate::contract::{MAX_UBOS_PER_STAGE, ShaderError};
use crate::frontend::ampere::decode::{AmpereGuard, AmpereInsn, REG_RZ, UREG_URZ};
use crate::frontend::ampere::lower::{AmpereLowerCtx, CbufOrigin};
use crate::ir::{AtomicOp, BarrierScope, CmpOp, Inst, IrType, ValueId};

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

        // 1. Uniform register base (e.g. `LDG.E Rd, [UR4 + R2 + imm]` where UR4:UR5 came from ULDC.64)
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

        // 2. General-purpose register base (e.g. `LDG.E Rd, [R2 + imm]` or `[R2 + UR0 + imm]`)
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
}
