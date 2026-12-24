//! Maxwell `SM_53` global/local/shared memory, atomics, and barrier lowering
//! (`LDG`, `STG`, `ATOM`, `ATOM.CAS`, `RED`, `LDL`, `STL`, `LDS`, `STS`, `ATOMS`, `BAR`, `MEMBAR`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::{ShaderError, ShaderStage};
use crate::frontend::maxwell::decode::{
    GlobalAtomOp, GlobalAtomSize, GlobalMemAddr, GlobalMemSize, MaxwellOpcode, decode_global_atom,
    decode_ldg, decode_stg,
};
use crate::frontend::maxwell::lower::{LowerCtx, REG_RZ, reg_field};
use crate::frontend::maxwell::reg_origin::CbufWord;
use crate::ir::{AtomicOp, BarrierScope, CmpOp, Inst, IrType, PointerTable, ValueId};

impl LowerCtx<'_> {
    /// Strips the carry of a 64-bit addition from its high half: `IADD.CC lo; IADD.X hi` leaves
    /// `hi + (lo < operand ? 1 : 0)`, with `lo` the low half this access goes through.
    pub(super) fn strip_carry_of(
        &self,
        hi_val: ValueId,
        lo_val: ValueId,
        guard: Option<ValueId>,
    ) -> ValueId {
        let inst_of = |val| {
            let val = self.resolve_u32_under_guard(val, guard);
            self.program.get_inst(val).map(|n| &n.inst)
        };
        if let Some(&Inst::IAdd(high, carry)) = inst_of(hi_val)
            && let Some(&Inst::Select {
                cond,
                if_true,
                if_false,
                ..
            }) = inst_of(carry)
            && matches!(inst_of(if_true), Some(Inst::ConstU32(1)))
            && matches!(inst_of(if_false), Some(Inst::ConstU32(0)))
            && let Some(&Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs,
                ..
            }) = inst_of(cond)
            && lhs == lo_val
        {
            return high;
        }
        hi_val
    }

    fn ssbo_hi_reg_matches(
        &mut self,
        (hi_val, lo_val): (ValueId, ValueId),
        (expected_binding, expected_off): (u32, u32),
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<bool, ShaderError> {
        let hi_val = self.strip_carry_of(hi_val, lo_val, guard);
        match self.resolve_bindless_cbuf(hi_val, offset) {
            Ok((b, o)) if b == expected_binding && o == expected_off => return Ok(true),
            Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
            _ => {}
        }
        if let Some(Inst::IAdd(lhs, rhs)) = self.program.get_inst(hi_val).map(|n| n.inst.clone()) {
            for (cand, other) in [(lhs, rhs), (rhs, lhs)] {
                if !matches!(
                    self.program.get_inst(other).map(|n| &n.inst),
                    Some(Inst::ConstU32(0))
                ) {
                    continue;
                }
                match self.resolve_bindless_cbuf(cand, offset) {
                    Ok((b, o)) if b == expected_binding && o == expected_off => return Ok(true),
                    Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
                    _ => {}
                }
            }
        }
        Ok(false)
    }

    /// Constant buffer descriptor behind the address of an access that runs under `guard`, and the
    /// byte offset from it. The registers are read as the access sees them: a pointer loaded under
    /// the same predicate is that pointer, whatever the registers held before.
    fn resolve_ssbo_addr(
        &mut self,
        (addr, access_bytes): (GlobalMemAddr, u32),
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(u32, u32, ValueId), ShaderError> {
        if !addr.extended_64 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "32-bit global memory address (.E == 0) not supported in Model (a)",
            });
        }
        if usize::from(addr.addr_reg) == REG_RZ {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "global memory RZ absolute address not resolvable to cbuf SSBO",
            });
        }
        if !addr.addr_reg.is_multiple_of(2) || addr.addr_reg >= 254 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "unaligned 64-bit global address register pair",
            });
        }
        let base_val = self.read_u32(addr.addr_reg);
        let base_val = self.resolve_u32_under_guard(base_val, guard);
        let hi_val = self.read_u32(addr.addr_reg.saturating_add(1));
        let hi_val = self.resolve_u32_under_guard(hi_val, guard);
        let imm_off = i32::try_from(addr.offset)
            .map_err(|_| ShaderError::UnsupportedFeature {
                offset,
                detail: "global memory immediate offset out of i32 range",
            })?
            .cast_unsigned();

        let mut hi_mismatch = false;
        match self.resolve_bindless_cbuf(base_val, offset) {
            Ok((cbuf_binding, cbuf_byte_offset)) => {
                if self.ssbo_hi_reg_matches(
                    (hi_val, base_val),
                    (cbuf_binding, cbuf_byte_offset.saturating_add(4)),
                    guard,
                    offset,
                )? {
                    let dyn_off = self.const_u32(imm_off);
                    return Ok((cbuf_binding, cbuf_byte_offset, dyn_off));
                }
                hi_mismatch = true;
            }
            Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
            Err(_) => {}
        }

        if let Some(Inst::IAdd(lhs, rhs)) = self.program.get_inst(base_val).map(|n| n.inst.clone())
        {
            match self.resolve_bindless_cbuf(lhs, offset) {
                Ok((cbuf_binding, cbuf_byte_offset)) => {
                    if self.ssbo_hi_reg_matches(
                        (hi_val, base_val),
                        (cbuf_binding, cbuf_byte_offset.saturating_add(4)),
                        guard,
                        offset,
                    )? {
                        let dyn_off = self.add_byte_delta(rhs, imm_off);
                        return Ok((cbuf_binding, cbuf_byte_offset, dyn_off));
                    }
                    hi_mismatch = true;
                }
                Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
                Err(_) => {}
            }
            match self.resolve_bindless_cbuf(rhs, offset) {
                Ok((cbuf_binding, cbuf_byte_offset)) => {
                    if self.ssbo_hi_reg_matches(
                        (hi_val, base_val),
                        (cbuf_binding, cbuf_byte_offset.saturating_add(4)),
                        guard,
                        offset,
                    )? {
                        let dyn_off = self.add_byte_delta(lhs, imm_off);
                        return Ok((cbuf_binding, cbuf_byte_offset, dyn_off));
                    }
                    hi_mismatch = true;
                }
                Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
                Err(_) => {}
            }
        }

        // The pointer went through several additions or another block: what it is based on is still
        // known, and the run-time part is the distance from there. The high register must remain
        // exact (modulo carry from IADD.CC/IADD.X) so non-zero high-word additions still fail closed.
        if !hi_mismatch
            && let Some(lo) = self.base_word_of(base_val, guard)
            && self.exact_word_of(hi_val, guard)
                == Some(CbufWord {
                    binding: lo.binding,
                    byte_offset: lo.byte_offset.saturating_add(4),
                })
        {
            let descriptor_lo = self.emit(
                Some(IrType::U32),
                Inst::LoadCbuf {
                    binding: lo.binding,
                    byte_offset: lo.byte_offset,
                },
            );
            let distance = self.emit(Some(IrType::U32), Inst::ISub(base_val, descriptor_lo));
            let dyn_off = self.add_byte_delta(distance, imm_off);
            return Ok((lo.binding, lo.byte_offset, dyn_off));
        }

        if !hi_mismatch
            && let Some(target) =
                self.table_address((base_val, hi_val), (imm_off, access_bytes), guard)
        {
            return Ok(target);
        }

        self.origin_missing = true;
        if self.probing_origins {
            return Ok((0, 0, self.const_u32(0)));
        }
        Err(ShaderError::UnsupportedFeature {
            offset,
            detail: if hi_mismatch {
                "global 64-bit address high register does not match cbuf_offset + 4"
            } else {
                "global memory address not resolvable to cbuf SSBO (Model a)"
            },
        })
    }

    pub(super) fn emit_predicated_side_effect<F>(
        &mut self,
        guard: Option<ValueId>,
        mut emit_body: F,
    ) where
        F: FnMut(&mut Self),
    {
        if let Some(cond) = guard {
            let then_blk = self.program.new_block();
            let merge_blk = self.program.reserve_block_id();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: then_blk,
                    false_block: merge_blk,
                    merge_block: merge_blk,
                },
            );
            self.cur_block = then_blk;
            emit_body(self);
            self.emit(None, Inst::Branch(merge_blk));
            self.program.push_block(merge_blk);
            self.cur_block = merge_blk;
        } else {
            emit_body(self);
        }
    }

    /// A word with the low bits of the address that the byte offsets into a buffer count from.
    fn low_bits_of_start(&mut self, binding: u32, location: u32) -> ValueId {
        if PointerTable::unpack(location).is_some() {
            // They count from where the buffer is bound.
            return self.const_u32(0);
        }
        self.emit(
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding,
                byte_offset: location,
            },
        )
    }

    pub(super) fn add_byte_delta(&mut self, base_off: ValueId, delta: u32) -> ValueId {
        if delta == 0 {
            return base_off;
        }
        let c = self.const_u32(delta);
        self.emit(Some(IrType::U32), Inst::IAdd(base_off, c))
    }

    pub(super) fn lower_ldg(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let desc = decode_ldg(raw);
        let (cbuf_binding, cbuf_byte_offset, byte_offset) =
            self.resolve_ssbo_addr((desc.addr, desc.size.bytes()), guard, offset)?;
        match desc.size {
            GlobalMemSize::B32 => {
                let val = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        access_bytes: 4,
                    },
                );
                self.write_u32(desc.dest_reg, val, guard);
            }
            GlobalMemSize::U8 | GlobalMemSize::S8 | GlobalMemSize::U16 | GlobalMemSize::S16 => {
                let (access_bytes, width, signed, mask) = match desc.size {
                    GlobalMemSize::U8 => (1u8, 8u32, false, 24u32),
                    GlobalMemSize::S8 => (1u8, 8u32, true, 24u32),
                    GlobalMemSize::U16 => (2u8, 16u32, false, 16u32),
                    _ => (2u8, 16u32, true, 16u32),
                };
                let word = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        access_bytes,
                    },
                );
                let addr_lo = self.low_bits_of_start(cbuf_binding, cbuf_byte_offset);
                let eff_byte = self.emit(Some(IrType::U32), Inst::IAdd(byte_offset, addr_lo));
                let c3 = self.const_u32(3);
                let shifted = self.emit(Some(IrType::U32), Inst::Shl(eff_byte, c3));
                let cmask = self.const_u32(mask);
                let bit_off = self.emit(Some(IrType::U32), Inst::BitAnd(shifted, cmask));
                let cnt = self.const_u32(width);
                let val = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: word,
                        offset: bit_off,
                        count: cnt,
                        signed,
                    },
                );
                self.write_u32(desc.dest_reg, val, guard);
            }
            GlobalMemSize::B64 | GlobalMemSize::B128 | GlobalMemSize::U128 => {
                let words: u8 = if desc.size == GlobalMemSize::B64 {
                    2
                } else {
                    4
                };
                if usize::from(desc.dest_reg) != REG_RZ && !desc.dest_reg.is_multiple_of(words) {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unaligned LDG multi-word destination register",
                    });
                }
                // Full-width SSBO bounds check before any lane (#249 [B1], #253):
                // prevents lane wrap at -4 and partial upper-bound reads at +4 on size=8.
                let total_bytes = u32::from(words).saturating_mul(4);
                let multi_ok = self.emit(
                    Some(IrType::U1),
                    Inst::SsboInBounds {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        width_bytes: total_bytes,
                    },
                );
                let zero = self.const_u32(0);
                for lane in 0..words {
                    let lane_off =
                        self.add_byte_delta(byte_offset, u32::from(lane).saturating_mul(4));
                    let raw_val = self.emit(
                        Some(IrType::U32),
                        Inst::LoadGlobalU32 {
                            cbuf_binding,
                            cbuf_byte_offset,
                            byte_offset: lane_off,
                            access_bytes: 4,
                        },
                    );
                    let val = self.emit(
                        Some(IrType::U32),
                        Inst::Select {
                            ty: IrType::U32,
                            cond: multi_ok,
                            if_true: raw_val,
                            if_false: zero,
                        },
                    );
                    self.write_u32(desc.dest_reg.saturating_add(lane), val, guard);
                }
            }
        }
        Ok(())
    }

    pub(super) fn lower_stg(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let desc = decode_stg(raw, offset)?;
        let (cbuf_binding, cbuf_byte_offset, byte_offset) =
            self.resolve_ssbo_addr((desc.addr, desc.size.bytes()), guard, offset)?;
        if matches!(
            desc.size,
            GlobalMemSize::U8 | GlobalMemSize::S8 | GlobalMemSize::U16 | GlobalMemSize::S16
        ) {
            let bit_cnt = if matches!(desc.size, GlobalMemSize::U8 | GlobalMemSize::S8) {
                8u32
            } else {
                16u32
            };
            let mask_imm = if bit_cnt == 8 { 0xFFu32 } else { 0xFFFFu32 };
            let val = self.read_u32(desc.data_reg);
            let addr_lo = self.low_bits_of_start(cbuf_binding, cbuf_byte_offset);
            let eff_byte = self.emit(Some(IrType::U32), Inst::IAdd(byte_offset, addr_lo));
            let c3 = self.const_u32(3);
            let byte_lane = self.emit(Some(IrType::U32), Inst::BitAnd(eff_byte, c3));
            let bit_off = self.emit(Some(IrType::U32), Inst::Shl(byte_lane, c3));
            let mask_v = self.const_u32(mask_imm);
            let val_masked = self.emit(Some(IrType::U32), Inst::BitAnd(val, mask_v));
            let set_bits = self.emit(Some(IrType::U32), Inst::Shl(val_masked, bit_off));
            let shifted_mask = self.emit(Some(IrType::U32), Inst::Shl(mask_v, bit_off));
            let clear_mask = self.emit(Some(IrType::U32), Inst::BitNot(shifted_mask));
            let in_bounds = self.emit(
                Some(IrType::U1),
                Inst::SsboInBounds {
                    cbuf_binding,
                    cbuf_byte_offset,
                    byte_offset,
                    width_bytes: bit_cnt / 8,
                },
            );
            let effective_guard = match guard {
                Some(g) => Some(self.emit(Some(IrType::U1), Inst::LogicalAnd(g, in_bounds))),
                None => Some(in_bounds),
            };
            self.emit_predicated_side_effect(effective_guard, |ctx| {
                ctx.emit(
                    Some(IrType::U32),
                    Inst::AtomicGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        op: AtomicOp::And,
                        value: clear_mask,
                    },
                );
                ctx.emit(
                    Some(IrType::U32),
                    Inst::AtomicGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        op: AtomicOp::Or,
                        value: set_bits,
                    },
                );
            });
            return Ok(());
        }
        let words: u8 = match desc.size {
            GlobalMemSize::B32 => 1,
            GlobalMemSize::B64 => 2,
            GlobalMemSize::B128 => 4,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported STG width",
                });
            }
        };
        // `RZ` is every register of a tuple: compilers clear 16 bytes with one store of it.
        if usize::from(desc.data_reg) != REG_RZ && !desc.data_reg.is_multiple_of(words) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "unaligned STG multi-word data register",
            });
        }
        let mut vals = [ValueId(0); 4];
        for lane in 0..words {
            if let Some(slot) = vals.get_mut(usize::from(lane)) {
                *slot = self.read_u32(desc.data_reg.saturating_add(lane));
            }
        }
        let effective_guard = if words > 1 {
            // Full-width SSBO bounds check before any lane (#249 [B1], #253):
            // skips ALL lanes of STG.64/STG.128 on prefix wrap or upper-bound straddle.
            let total_bytes = u32::from(words).saturating_mul(4);
            let multi_ok = self.emit(
                Some(IrType::U1),
                Inst::SsboInBounds {
                    cbuf_binding,
                    cbuf_byte_offset,
                    byte_offset,
                    width_bytes: total_bytes,
                },
            );
            match guard {
                Some(g) => Some(self.emit(Some(IrType::U1), Inst::LogicalAnd(g, multi_ok))),
                None => Some(multi_ok),
            }
        } else {
            guard
        };
        self.emit_predicated_side_effect(effective_guard, |ctx| {
            for lane in 0..words {
                let lane_off = ctx.add_byte_delta(byte_offset, u32::from(lane).saturating_mul(4));
                let value = vals.get(usize::from(lane)).copied().unwrap_or(ValueId(0));
                ctx.emit(
                    None,
                    Inst::StoreGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset: lane_off,
                        value,
                    },
                );
            }
        });
        Ok(())
    }

    pub(super) fn lower_global_atom(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let desc = decode_global_atom(opcode, raw, offset)?;
        // Enforce DeviceCaps gates before lowering (fail-closed, no silent CAS loop, §8.3.1).
        match desc.size {
            GlobalAtomSize::F32 => {
                if desc.op != GlobalAtomOp::Add {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unsupported F32 global atomic operation",
                    });
                }
                if !self.device_caps.supports_buffer_f32_atomic_add {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "F32 global atomic add requires shaderBufferFloat32AtomicAdd",
                    });
                }
            }
            GlobalAtomSize::U64 | GlobalAtomSize::S64 => {
                if !self.device_caps.supports_buffer_i64_atomics {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "64-bit global atomic requires shaderBufferInt64Atomics",
                    });
                }
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "64-bit global atomic lowering not yet implemented",
                });
            }
            GlobalAtomSize::F16x2 => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "F16x2 global atomic not supported",
                });
            }
            GlobalAtomSize::U32 | GlobalAtomSize::S32 => {}
        }

        let (cbuf_binding, cbuf_byte_offset, byte_offset) =
            self.resolve_ssbo_addr((desc.addr, 4), guard, offset)?;

        if desc.op == GlobalAtomOp::Cas {
            if !desc.operand_reg.is_multiple_of(2) {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unaligned ATOM.CAS operand register pair",
                });
            }
            let cmp = self.read_u32(desc.operand_reg);
            let swap = self.read_u32(desc.operand_reg.saturating_add(1));
            self.emit_global_atom_with_guard(desc.writes_dest, desc.dest_reg, guard, |ctx| {
                ctx.emit(
                    Some(IrType::U32),
                    Inst::AtomicGlobalCasU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                        cmp,
                        swap,
                    },
                )
            });
            return Ok(());
        }

        let is_signed = desc.size == GlobalAtomSize::S32;
        let ir_op = match (desc.size, desc.op) {
            (GlobalAtomSize::F32, GlobalAtomOp::Add) => AtomicOp::F32Add,
            (_, GlobalAtomOp::Add) => AtomicOp::IAdd,
            (_, GlobalAtomOp::Min) => {
                if is_signed {
                    AtomicOp::SMin
                } else {
                    AtomicOp::UMin
                }
            }
            (_, GlobalAtomOp::Max) => {
                if is_signed {
                    AtomicOp::SMax
                } else {
                    AtomicOp::UMax
                }
            }
            (_, GlobalAtomOp::And) => AtomicOp::And,
            (_, GlobalAtomOp::Or) => AtomicOp::Or,
            (_, GlobalAtomOp::Xor) => AtomicOp::Xor,
            (_, GlobalAtomOp::Exch) => AtomicOp::Exchange,
            (_, GlobalAtomOp::Inc) => AtomicOp::Inc,
            (_, GlobalAtomOp::Dec) => AtomicOp::Dec,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported global atomic operation (SAFEADD)",
                });
            }
        };

        let value = self.read_u32(desc.operand_reg);
        self.emit_global_atom_with_guard(desc.writes_dest, desc.dest_reg, guard, |ctx| {
            ctx.emit(
                Some(IrType::U32),
                Inst::AtomicGlobalU32 {
                    cbuf_binding,
                    cbuf_byte_offset,
                    byte_offset,
                    op: ir_op,
                    value,
                },
            )
        });
        Ok(())
    }

    fn emit_global_atom_with_guard<F>(
        &mut self,
        writes_dest: bool,
        dest_reg: u8,
        guard: Option<ValueId>,
        mut emit_op: F,
    ) where
        F: FnMut(&mut Self) -> ValueId,
    {
        if !writes_dest || usize::from(dest_reg) == REG_RZ {
            // RED (or ATOM with RZ dest): always emit side-effecting atomic, never dead-code-eliminated.
            self.emit_predicated_side_effect(guard, |ctx| {
                let _ = emit_op(ctx);
            });
            return;
        }
        if let Some(cond) = guard {
            let pre_blk = self.cur_block;
            let old_val = self.read_u32(dest_reg);
            let then_blk = self.program.new_block();
            let merge_blk = self.program.reserve_block_id();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: then_blk,
                    false_block: merge_blk,
                    merge_block: merge_blk,
                },
            );
            self.cur_block = then_blk;
            let u32_res = emit_op(self);
            self.emit(None, Inst::Branch(merge_blk));
            self.program.push_block(merge_blk);
            self.cur_block = merge_blk;
            let merged = self.emit(
                Some(IrType::U32),
                Inst::Phi {
                    ty: IrType::U32,
                    incoming: vec![(pre_blk, old_val), (then_blk, u32_res)],
                },
            );
            self.write_u32(dest_reg, merged, None);
        } else {
            let res = emit_op(self);
            self.write_u32(dest_reg, res, None);
        }
    }

    fn local_or_shared_byte_offset(&mut self, raw: u64) -> ValueId {
        let off_reg = reg_field(raw, 8);
        let raw_off = u32::try_from((raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
        if usize::from(off_reg) == REG_RZ {
            return self.const_u32(raw_off);
        }
        let rel = (raw_off << 8).cast_signed() >> 8;
        let base = self.read_u32(off_reg);
        let imm = self.const_u32(rel.cast_unsigned());
        self.emit(Some(IrType::U32), Inst::IAdd(base, imm))
    }

    fn local_or_shared_word_offset(&mut self, raw: u64) -> ValueId {
        let off_reg = reg_field(raw, 8);
        let raw_off = u32::try_from((raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
        if usize::from(off_reg) == REG_RZ {
            return self.const_u32(raw_off >> 2);
        }
        let rel = (raw_off << 8).cast_signed() >> 8;
        let base = self.read_u32(off_reg);
        let imm = self.const_u32(rel.cast_unsigned());
        let byte_off = self.emit(Some(IrType::U32), Inst::IAdd(base, imm));
        let c2 = self.const_u32(2);
        self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2))
    }

    pub(super) fn lower_ldl_or_lds(
        &mut self,
        raw: u64,
        is_shared: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if is_shared && self.header.stage != ShaderStage::Compute {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LDS shared memory load only valid in compute stage",
            });
        }
        let size = (raw >> 48) & 7;
        let dest = reg_field(raw, 0);
        if size <= 3 {
            let byte_off = self.local_or_shared_byte_offset(raw);
            let c2 = self.const_u32(2);
            let word_index = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
            let inst = if is_shared {
                Inst::LoadSharedU32 { word_index }
            } else {
                Inst::LoadLocalMemU32 { word_index }
            };
            let word = self.emit(Some(IrType::U32), inst);
            let c3 = self.const_u32(3);
            let byte_lane = self.emit(Some(IrType::U32), Inst::BitAnd(byte_off, c3));
            let bit_off = self.emit(Some(IrType::U32), Inst::Shl(byte_lane, c3));
            let bit_cnt = self.const_u32(if size < 2 { 8 } else { 16 });
            let signed = (size & 1) != 0;
            let val = self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: word,
                    offset: bit_off,
                    count: bit_cnt,
                    signed,
                },
            );
            self.write_u32(dest, val, guard);
            return Ok(());
        }
        let words: u8 = match size {
            4 => 1, // B32
            5 => 2, // B64
            6 => 4, // B128
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "invalid LDL/LDS width not supported",
                });
            }
        };
        if !dest.is_multiple_of(words) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "unaligned LDL/LDS destination register",
            });
        }
        let base_word = self.local_or_shared_word_offset(raw);
        for lane in 0..words {
            let word_index = self.add_byte_delta(base_word, u32::from(lane));
            let inst = if is_shared {
                Inst::LoadSharedU32 { word_index }
            } else {
                Inst::LoadLocalMemU32 { word_index }
            };
            let val = self.emit(Some(IrType::U32), inst);
            self.write_u32(dest.saturating_add(lane), val, guard);
        }
        Ok(())
    }

    pub(super) fn lower_stl_or_sts(
        &mut self,
        raw: u64,
        is_shared: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if is_shared && self.header.stage != ShaderStage::Compute {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "STS shared memory store only valid in compute stage",
            });
        }
        let size = (raw >> 48) & 7;
        let src = reg_field(raw, 0);
        if size <= 3 {
            let bit_cnt = if size < 2 { 8u32 } else { 16u32 };
            let mask_imm = if bit_cnt == 8 { 0xFFu32 } else { 0xFFFFu32 };
            let val = self.read_u32(src);
            let byte_off = self.local_or_shared_byte_offset(raw);
            let c2 = self.const_u32(2);
            let word_index = self.emit(Some(IrType::U32), Inst::ShrU(byte_off, c2));
            let c3 = self.const_u32(3);
            let byte_lane = self.emit(Some(IrType::U32), Inst::BitAnd(byte_off, c3));
            let bit_off = self.emit(Some(IrType::U32), Inst::Shl(byte_lane, c3));
            if is_shared {
                let mask_v = self.const_u32(mask_imm);
                let val_masked = self.emit(Some(IrType::U32), Inst::BitAnd(val, mask_v));
                let set_bits = self.emit(Some(IrType::U32), Inst::Shl(val_masked, bit_off));
                let shifted_mask = self.emit(Some(IrType::U32), Inst::Shl(mask_v, bit_off));
                let clear_mask = self.emit(Some(IrType::U32), Inst::BitNot(shifted_mask));
                self.emit_predicated_side_effect(guard, |ctx| {
                    ctx.emit(
                        Some(IrType::U32),
                        Inst::AtomicSharedU32 {
                            word_index,
                            op: AtomicOp::And,
                            value: clear_mask,
                        },
                    );
                    ctx.emit(
                        Some(IrType::U32),
                        Inst::AtomicSharedU32 {
                            word_index,
                            op: AtomicOp::Or,
                            value: set_bits,
                        },
                    );
                });
            } else {
                let cnt_v = self.const_u32(bit_cnt);
                self.emit_predicated_side_effect(guard, |ctx| {
                    let word = ctx.emit(Some(IrType::U32), Inst::LoadLocalMemU32 { word_index });
                    let updated = ctx.emit(
                        Some(IrType::U32),
                        Inst::BitFieldInsert {
                            base: word,
                            insert: val,
                            offset: bit_off,
                            count: cnt_v,
                        },
                    );
                    ctx.emit(
                        None,
                        Inst::StoreLocalMemU32 {
                            word_index,
                            value: updated,
                        },
                    );
                });
            }
            return Ok(());
        }
        let words: u8 = match size {
            4 => 1, // B32
            5 => 2, // B64
            6 => 4, // B128
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "invalid STL/STS width not supported",
                });
            }
        };
        if usize::from(src) != REG_RZ && !src.is_multiple_of(words) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "unaligned STL/STS source register",
            });
        }
        let base_word = self.local_or_shared_word_offset(raw);
        let mut vals = [ValueId(0); 4];
        for lane in 0..words {
            if let Some(slot) = vals.get_mut(usize::from(lane)) {
                *slot = self.read_u32(src.saturating_add(lane));
            }
        }
        self.emit_predicated_side_effect(guard, |ctx| {
            for lane in 0..words {
                let word_index = ctx.add_byte_delta(base_word, u32::from(lane));
                let value = vals.get(usize::from(lane)).copied().unwrap_or(ValueId(0));
                let inst = if is_shared {
                    Inst::StoreSharedU32 { word_index, value }
                } else {
                    Inst::StoreLocalMemU32 { word_index, value }
                };
                ctx.emit(None, inst);
            }
        });
        Ok(())
    }

    pub(super) fn lower_atoms(
        &mut self,
        is_cas: bool,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if is_cas {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ATOMS.CAS encoding not yet verified against SM_53 hardware reference",
            });
        }
        if self.header.stage != ShaderStage::Compute {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ATOMS shared memory atomic only valid in compute stage",
            });
        }
        let dest_reg = reg_field(raw, 0);
        let addr_reg = reg_field(raw, 8);
        let src_reg_b = reg_field(raw, 20);
        let size_bits = (raw >> 28) & 3;
        if size_bits > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "64-bit ATOMS shared atomic not supported",
            });
        }
        let is_signed = size_bits == 1;
        let raw_off = u32::try_from((raw >> 30) & 0x003F_FFFF).unwrap_or(0);
        let word_index = if usize::from(addr_reg) == REG_RZ {
            self.const_u32(raw_off)
        } else {
            let rel_bytes = ((raw_off << 10).cast_signed() >> 10).wrapping_shl(2);
            let base = self.read_u32(addr_reg);
            let imm = self.const_u32(rel_bytes.cast_unsigned());
            let sum = self.emit(Some(IrType::U32), Inst::IAdd(base, imm));
            let c2 = self.const_u32(2);
            self.emit(Some(IrType::U32), Inst::ShrU(sum, c2))
        };

        let op = match (raw >> 52) & 0x0F {
            0 => AtomicOp::IAdd,
            1 => {
                if is_signed {
                    AtomicOp::SMin
                } else {
                    AtomicOp::UMin
                }
            }
            2 => {
                if is_signed {
                    AtomicOp::SMax
                } else {
                    AtomicOp::UMax
                }
            }
            3 => AtomicOp::Inc,
            4 => AtomicOp::Dec,
            5 => AtomicOp::And,
            6 => AtomicOp::Or,
            7 => AtomicOp::Xor,
            8 => AtomicOp::Exchange,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported ATOMS operation",
                });
            }
        };
        let value = self.read_u32(src_reg_b);
        self.emit_global_atom_with_guard(true, dest_reg, guard, |ctx| {
            ctx.emit(
                Some(IrType::U32),
                Inst::AtomicSharedU32 {
                    word_index,
                    op,
                    value,
                },
            )
        });
        Ok(())
    }

    pub(super) fn lower_bar(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if !matches!(
            self.header.stage,
            ShaderStage::Compute | ShaderStage::TessControl
        ) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "BAR control barrier only valid in compute or tessellation control stage",
            });
        }
        // Per Vibeden barrier_operations.cpp:58-93: Mode::Sync (0x0000_0080_0000_0000), imm_a=0, imm_b=0.
        if (raw & 0x0000_009B_0000_0000) != 0x0000_0080_0000_0000 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "BAR non-SYNC mode not supported",
            });
        }
        let bar_id_is_imm = ((raw >> 43) & 1) != 0;
        let thread_cnt_is_imm = ((raw >> 44) & 1) != 0;
        let imm_a = (raw >> 8) & 0xFF;
        let imm_b = (raw >> 20) & 0xFFF;
        if !bar_id_is_imm || !thread_cnt_is_imm || imm_a != 0 || imm_b != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "BAR non-zero barrier ID or thread count not supported",
            });
        }
        // The barrier waits for every thread of the group, so a shader that ends on the console
        // gives them all the same predicate.
        self.emit_predicated_side_effect(guard, |ctx| {
            ctx.emit(None, Inst::ControlBarrier);
        });
        Ok(())
    }

    pub(super) fn lower_membar(&mut self, raw: u64, guard: Option<ValueId>) {
        let scope = if (raw >> 8).trailing_zeros() >= 2 {
            BarrierScope::Workgroup
        } else {
            BarrierScope::Device
        };
        self.emit_predicated_side_effect(guard, |ctx| {
            ctx.emit(None, Inst::MemoryBarrier(scope));
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{ShaderStage, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::MaxwellHeader;
    use crate::ir::IrProgram;

    const PRED_PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PRED_PT | 0x0F;

    fn mov32i(dst: u64, imm: u32) -> u64 {
        (0x0100u64 << 48) | PRED_PT | (0xFu64 << 12) | (u64::from(imm) << 20) | dst
    }

    fn lower_frag(words: &[u64], cfg: &TranslateConfig) -> Result<IrProgram, ShaderError> {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let code = pack_bundles(words);
        lower_maxwell(&hdr, &code, cfg).map(|l| l.program)
    }

    fn lower_comp(words: &[u64], cfg: &TranslateConfig) -> Result<IrProgram, ShaderError> {
        let hdr = MaxwellHeader {
            stage: ShaderStage::Compute,
            ..MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0, &[])).unwrap()
        };
        let code = pack_bundles(words);
        lower_maxwell(&hdr, &code, cfg).map(|l| l.program)
    }

    fn collect_insts(prog: &IrProgram) -> Vec<Inst> {
        prog.blocks
            .iter()
            .flat_map(|b| b.insts.iter().map(|n| n.inst.clone()))
            .collect()
    }

    #[test]
    fn lower_mem_global_ldg_stg_widths_dynamic_addr_and_alignment_guards() {
        let cfg = TranslateConfig::default();
        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        // IADD R2, R0, R4 (lhs base) and IADD R6, R4, R0 (rhs base), plus MOV R3, R1 / MOV R7, R1
        // so the 64-bit pointer high register tracks to cbuf_offset + 4 ([B6]).
        let mov_reg =
            |dst: u64, src: u64| (0x5C98u64 << 48) | PRED_PT | (0xFu64 << 39) | (src << 20) | dst;
        let iadd_r2_r0_r4 = (0x5C10u64 << 48) | PRED_PT | (4u64 << 20) | 2;
        let iadd_r6_r4_r0 = (0x5C10u64 << 48) | PRED_PT | (4u64 << 8) | 6;
        let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEED0u64 << 48)
                | (sz << 48)
                | (1u64 << 45) // .E (64-bit address)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | dst
        };
        let stg_sz = |sz: u64, data: u64, addr: u64, off: u64| {
            (0xEED8u64 << 48)
                | (sz << 48)
                | (1u64 << 45) // .E (64-bit address)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | data
        };

        let prog = lower_frag(
            &[
                ldc64_r0,
                mov32i(4, 16),
                iadd_r2_r0_r4,
                mov_reg(3, 1),
                iadd_r6_r4_r0,
                mov_reg(7, 1),
                ldg_sz(0, 8, 2, 0),   // U8, imm_off=0 (lhs base)
                ldg_sz(1, 8, 2, 4),   // S8, imm_off=4 (lhs base)
                ldg_sz(2, 8, 6, 0),   // U16, imm_off=0 (rhs base)
                ldg_sz(3, 8, 6, 4),   // S16, imm_off=4 (rhs base)
                ldg_sz(4, 255, 0, 0), // B32 -> RZ
                ldg_sz(5, 8, 0, 0),   // B64 -> R8:R9
                ldg_sz(6, 12, 0, 0),  // B128 -> R12..R15
                stg_sz(4, 4, 0, 0),   // B32
                stg_sz(5, 8, 0, 8),   // B64
                stg_sz(6, 12, 0, 16), // B128
                EXIT,
            ],
            &cfg,
        )
        .unwrap();
        let insts = collect_insts(&prog);
        let ldg_cnt = insts
            .iter()
            .filter(|i| matches!(i, Inst::LoadGlobalU32 { .. }))
            .count();
        let stg_cnt = insts
            .iter()
            .filter(|i| matches!(i, Inst::StoreGlobalU32 { .. }))
            .count();
        assert_eq!(ldg_cnt, 1 + 1 + 1 + 1 + 1 + 2 + 4);
        assert_eq!(stg_cnt, 1 + 2 + 4);
        let mut u8_ext = 0usize;
        let mut s8_ext = 0usize;
        let mut u16_ext = 0usize;
        let mut s16_ext = 0usize;
        for inst in &insts {
            if let Inst::BitFieldExtract { signed, count, .. } = *inst {
                match (signed, prog.get_inst(count).map(|n| &n.inst)) {
                    (false, Some(Inst::ConstU32(8))) => u8_ext += 1,
                    (true, Some(Inst::ConstU32(8))) => s8_ext += 1,
                    (false, Some(Inst::ConstU32(16))) => u16_ext += 1,
                    (true, Some(Inst::ConstU32(16))) => s16_ext += 1,
                    _ => {}
                }
            }
        }
        assert_eq!((u8_ext, s8_ext, u16_ext, s16_ext), (1, 1, 1, 1));

        let iadd_count = |words: &[u64]| -> usize {
            collect_insts(&lower_frag(words, &cfg).unwrap())
                .iter()
                .filter(|i| matches!(i, Inst::IAdd(..)))
                .count()
        };
        assert_eq!(
            iadd_count(&[
                ldc64_r0,
                mov32i(4, 16),
                iadd_r2_r0_r4,
                mov_reg(3, 1),
                ldg_sz(4, 8, 2, 0),
                EXIT
            ]),
            1
        );
        assert_eq!(
            iadd_count(&[
                ldc64_r0,
                mov32i(4, 16),
                iadd_r2_r0_r4,
                mov_reg(3, 1),
                ldg_sz(4, 8, 2, 4),
                EXIT
            ]),
            2
        );
        assert_eq!(
            iadd_count(&[
                ldc64_r0,
                mov32i(4, 16),
                iadd_r6_r4_r0,
                mov_reg(7, 1),
                ldg_sz(4, 8, 6, 0),
                EXIT
            ]),
            1
        );
        assert_eq!(
            iadd_count(&[
                ldc64_r0,
                mov32i(4, 16),
                iadd_r6_r4_r0,
                mov_reg(7, 1),
                ldg_sz(4, 8, 6, 4),
                EXIT
            ]),
            2
        );
        assert_eq!(iadd_count(&[ldc64_r0, ldg_sz(5, 8, 0, 0), EXIT]), 1);
        let discard_dest_prog = lower_frag(&[ldc64_r0, ldg_sz(4, 255, 0, 0), EXIT], &cfg).unwrap();
        let write_r0_prog = lower_frag(&[ldc64_r0, ldg_sz(4, 0, 0, 0), EXIT], &cfg).unwrap();
        let r0_is_ldg = |p: &IrProgram| -> bool {
            collect_insts(p).iter().any(|i| {
                if let Inst::StoreAttr {
                    attr: crate::ir::AttrId::ColorTarget(0, 0),
                    value,
                } = *i
                {
                    matches!(
                        p.get_inst(value).map(|n| &n.inst),
                        Some(Inst::BitcastU32ToF32(src))
                            if matches!(
                                p.get_inst(*src).map(|n| &n.inst),
                                Some(Inst::LoadGlobalU32 { .. })
                            )
                    )
                } else {
                    false
                }
            })
        };
        assert!(!r0_is_ldg(&discard_dest_prog));
        assert!(r0_is_ldg(&write_r0_prog));
    }

    #[test]
    fn lower_mem_b3_subword_bit_off_and_b6_hi_reg_validation() {
        let cfg = TranslateConfig::default();
        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEED0u64 << 48)
                | (sz << 48)
                | (1u64 << 45)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | dst
        };
        let stg_sz = |sz: u64, data: u64, addr: u64, off: u64| {
            (0xEED8u64 << 48)
                | (sz << 48)
                | (1u64 << 45)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | data
        };
        // Unaligned B64/B128 LDG/STG destination/data registers must fail closed.
        for bad in [ldg_sz(5, 3, 0, 0), stg_sz(5, 3, 0, 0), stg_sz(6, 2, 0, 0)] {
            assert!(lower_frag(&[ldc64_r0, bad, EXIT], &cfg).is_err());
        }
        // Predicated STG.64 combines guard with SsboInBounds via LogicalAnd (#249/#253),
        // and B64/B128 emit SsboInBounds with width_bytes = 8 and 16.
        let isetp_ne_p0 =
            (0x5B60u64 << 48) | (5u64 << 49) | PRED_PT | (255u64 << 20) | (4u64 << 8) | (7u64 << 3);
        let pred_stg64 = stg_sz(5, 8, 0, 8) & !(0xFu64 << 16);
        let p_pred_stg64 = lower_frag(
            &[
                ldc64_r0,
                mov32i(4, 1),
                isetp_ne_p0,
                ldg_sz(5, 8, 0, 0),
                ldg_sz(6, 12, 0, 0),
                pred_stg64,
                stg_sz(6, 12, 0, 16),
                EXIT,
            ],
            &cfg,
        )
        .unwrap();
        let mw_insts = collect_insts(&p_pred_stg64);
        assert!(mw_insts.iter().any(|i| matches!(i, Inst::LogicalAnd(..))));
        let bounds_widths: Vec<u32> = mw_insts
            .iter()
            .filter_map(|i| match *i {
                Inst::SsboInBounds { width_bytes, .. } => Some(width_bytes),
                _ => None,
            })
            .collect();
        assert_eq!(bounds_widths, vec![8, 16, 8, 16]);

        // [B3] Verify LDG.U8 bit_off includes LoadCbuf(cbuf_binding, cbuf_byte_offset) + IAdd.
        let p_u8 = lower_frag(&[ldc64_r0, ldg_sz(0, 8, 0, 0), EXIT], &cfg).unwrap();
        let u8_insts = collect_insts(&p_u8);
        assert!(u8_insts.iter().any(|i| matches!(
            i,
            Inst::BitFieldExtract {
                offset,
                signed: false,
                ..
            } if matches!(
                p_u8.get_inst(*offset).map(|n| &n.inst),
                Some(Inst::BitAnd(shl_id, _))
                    if matches!(
                        p_u8.get_inst(*shl_id).map(|n| &n.inst),
                        Some(Inst::Shl(eff_id, _))
                            if matches!(
                                p_u8.get_inst(*eff_id).map(|n| &n.inst),
                                Some(Inst::IAdd(_, lo_id))
                                    if matches!(
                                        p_u8.get_inst(*lo_id).map(|n| &n.inst),
                                        Some(Inst::LoadCbuf {
                                            binding: 0,
                                            byte_offset: 0x10,
                                        })
                                    )
                            )
                    )
            )
        )));
    }

    #[test]
    fn lower_mem_b6_hi_reg_validation_and_cbuf_reservation() {
        let cfg = TranslateConfig::default();
        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        let iadd_lo = (0x5C10u64 << 48) | PRED_PT | (4u64 << 20) | 2;
        let iadd_hi = (0x5C10u64 << 48) | PRED_PT | (255u64 << 20) | (1u64 << 8) | 3;
        let ldg_sz = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEED0u64 << 48)
                | (sz << 48)
                | (1u64 << 45)
                | PRED_PT
                | (off << 20)
                | (addr << 8)
                | dst
        };

        // [B6] Reject 32-bit (.E == 0), odd addr_reg, addr_reg == 254, and mismatched high register
        // (wrong cbuf binding, wrong cbuf offset, both direct and via IAdd, plus PassBudgetExceeded).
        let ldg_no_e = (0xEED0u64 << 48) | (4u64 << 48) | PRED_PT | 8;
        assert!(matches!(
            lower_frag(&[ldc64_r0, ldg_no_e, EXIT], &cfg),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains(".E == 0")
        ));
        assert!(matches!(
            lower_frag(&[ldc64_r0, ldg_sz(4, 8, 1, 0), EXIT], &cfg),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("unaligned 64-bit")
        ));
        assert!(matches!(
            lower_frag(&[ldc64_r0, ldg_sz(4, 8, 254, 0), EXIT], &cfg),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("unaligned 64-bit")
        ));
        assert!(matches!(
            lower_frag(&[ldc64_r0, mov32i(1, 0), ldg_sz(4, 8, 0, 0), EXIT], &cfg),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
        // Wrong cbuf binding in R1 (same offset 0x14, cbuf 1 instead of 0) and wrong offset (0x18).
        let ldc32_r1_c1_14 = (0xEF90u64 << 48)
            | (4u64 << 48)
            | PRED_PT
            | (1u64 << 36)
            | (0x14u64 << 20)
            | (255u64 << 8)
            | 1;
        let ldc32_r1_c0_18 =
            (0xEF90u64 << 48) | (4u64 << 48) | PRED_PT | (0x18u64 << 20) | (255u64 << 8) | 1;
        assert!(lower_frag(&[ldc64_r0, ldc32_r1_c1_14, ldg_sz(4, 8, 0, 0), EXIT], &cfg).is_err());
        assert!(lower_frag(&[ldc64_r0, ldc32_r1_c0_18, ldg_sz(4, 8, 0, 0), EXIT], &cfg).is_err());
        // Same mismatch through IADD R3, R1, RZ.
        assert!(
            lower_frag(
                &[
                    ldc64_r0,
                    ldc32_r1_c1_14,
                    mov32i(4, 16),
                    iadd_lo,
                    iadd_hi,
                    ldg_sz(4, 8, 2, 0),
                    EXIT,
                ],
                &cfg,
            )
            .is_err()
        );
        assert!(
            lower_frag(
                &[
                    ldc64_r0,
                    ldc32_r1_c0_18,
                    mov32i(4, 16),
                    iadd_lo,
                    iadd_hi,
                    ldg_sz(4, 8, 2, 0),
                    EXIT,
                ],
                &cfg,
            )
            .is_err()
        );
        // Tight ir_visit_budget propagates PassBudgetExceeded in verify_ssbo_hi_reg (direct + IAdd).
        let tight1 = TranslateConfig {
            ir_visit_budget: 1,
            ..TranslateConfig::default()
        };
        let tight3 = TranslateConfig {
            ir_visit_budget: 3,
            ..TranslateConfig::default()
        };
        assert!(matches!(
            lower_frag(&[ldc64_r0, ldg_sz(4, 8, 0, 0), EXIT], &tight1),
            Err(ShaderError::PassBudgetExceeded { .. })
        ));
        assert!(matches!(
            lower_frag(
                &[
                    ldc64_r0,
                    mov32i(4, 16),
                    iadd_lo,
                    iadd_hi,
                    ldg_sz(4, 8, 2, 0),
                    EXIT
                ],
                &tight3,
            ),
            Err(ShaderError::PassBudgetExceeded { .. })
        ));
        // High register derived via IADD R3, R1, RZ (carry-add pattern) must be accepted.
        assert!(
            lower_frag(
                &[
                    ldc64_r0,
                    mov32i(4, 16),
                    iadd_lo,
                    iadd_hi,
                    ldg_sz(4, 8, 2, 0),
                    EXIT,
                ],
                &cfg,
            )
            .is_ok()
        );
        // [B6] Verify 8-byte pointer at cbuf_byte_offset = 0x0C reserves cbuf max_byte_offset >= 16.
        let ldc64_r0_0c =
            (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x0Cu64 << 20) | (255u64 << 8);
        let mut p_0c = lower_frag(&[ldc64_r0_0c, ldg_sz(4, 8, 0, 0), EXIT], &cfg).unwrap();
        let mut budget = crate::ir::IrPassBudget::new(4096);
        crate::ir::collect_resources(&mut p_0c, &mut budget).unwrap();
        assert!(
            p_0c.resources
                .cbufs
                .iter()
                .any(|c| c.binding == 0 && c.max_byte_offset >= 16),
            "8-byte pointer at 0x0C must reserve high word at 0x10 (max_byte_offset >= 16 -> 20+ bytes)"
        );
    }

    #[test]
    fn lower_mem_global_atomics_predication_and_cap_gates() {
        let cfg = TranslateConfig::default();
        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | PRED_PT | (0x10u64 << 20) | (255u64 << 8);
        let isetp_ne_p0 =
            (0x5B60u64 << 48) | (5u64 << 49) | PRED_PT | (255u64 << 20) | (4u64 << 8) | (7u64 << 3);
        let pred_atom = (0xED00u64 << 48) | (1u64 << 48) | (4u64 << 20) | 6;
        let atom_to_r0 = (0xED00u64 << 48) | (1u64 << 48) | PRED_PT | (4u64 << 20);
        let atom_discard = (0xED00u64 << 48) | (1u64 << 48) | PRED_PT | (4u64 << 20) | 255;
        let pred_cas = (0xEEF0u64 << 48) | (1u64 << 48) | (4u64 << 20) | 8;
        let cas_to_r0 = (0xEEF0u64 << 48) | (1u64 << 48) | PRED_PT | (4u64 << 20);
        let cas_discard = (0xEEF0u64 << 48) | (1u64 << 48) | PRED_PT | (4u64 << 20) | 255;
        let pred_red = 0xEBF9_0000_0007_0002u64 & !(0xFu64 << 16);
        let unpred_red = 0xEBF9_0000_0007_0002u64;

        let has_phi = |p: &IrProgram| {
            collect_insts(p)
                .iter()
                .any(|i| matches!(i, Inst::Phi { .. }))
        };
        let p_atom_p0 = lower_frag(
            &[ldc64_r0, mov32i(4, 1), isetp_ne_p0, pred_atom, EXIT],
            &cfg,
        )
        .unwrap();
        assert!(has_phi(&p_atom_p0));
        let p_cas_p0 =
            lower_frag(&[ldc64_r0, mov32i(4, 1), isetp_ne_p0, pred_cas, EXIT], &cfg).unwrap();
        assert!(has_phi(&p_cas_p0));
        let p_red_p0 =
            lower_frag(&[ldc64_r0, mov32i(4, 1), isetp_ne_p0, pred_red, EXIT], &cfg).unwrap();
        assert!(!has_phi(&p_red_p0));
        let p_atom_p0_rz = lower_frag(
            &[
                ldc64_r0,
                mov32i(4, 1),
                isetp_ne_p0,
                (pred_atom & !0xFF) | 255,
                EXIT,
            ],
            &cfg,
        )
        .unwrap();
        assert!(!has_phi(&p_atom_p0_rz));
        let writes_r0_atomic = |p: &IrProgram| -> bool {
            collect_insts(p).iter().any(|i| {
                if let Inst::StoreAttr {
                    attr: crate::ir::AttrId::ColorTarget(0, 0),
                    value,
                } = *i
                {
                    matches!(
                        p.get_inst(value).map(|n| &n.inst),
                        Some(Inst::BitcastU32ToF32(src))
                            if matches!(
                                p.get_inst(*src).map(|n| &n.inst),
                                Some(Inst::AtomicGlobalU32 { .. } | Inst::AtomicGlobalCasU32 { .. })
                            )
                    )
                } else {
                    false
                }
            })
        };
        assert!(writes_r0_atomic(
            &lower_frag(&[ldc64_r0, mov32i(4, 1), atom_to_r0, EXIT], &cfg).unwrap()
        ));
        assert!(!writes_r0_atomic(
            &lower_frag(&[ldc64_r0, mov32i(4, 1), atom_discard, EXIT], &cfg).unwrap()
        ));
        assert!(writes_r0_atomic(
            &lower_frag(&[ldc64_r0, mov32i(4, 1), cas_to_r0, EXIT], &cfg).unwrap()
        ));
        assert!(!writes_r0_atomic(
            &lower_frag(&[ldc64_r0, mov32i(4, 1), cas_discard, EXIT], &cfg).unwrap()
        ));
        assert!(!writes_r0_atomic(
            &lower_frag(&[ldc64_r0, mov32i(2, 1), unpred_red, EXIT], &cfg).unwrap()
        ));

        let atom_u64 = (0xED00u64 << 48) | (1u64 << 48) | (2u64 << 49) | PRED_PT | (4u64 << 20) | 6;
        let err_no_cap = lower_frag(&[ldc64_r0, atom_u64, EXIT], &cfg).unwrap_err();
        assert!(matches!(
            err_no_cap,
            ShaderError::UnsupportedFeature { detail, .. } if detail.contains("shaderBufferInt64Atomics")
        ));
        let mut cfg_i64 = cfg.clone();
        cfg_i64.device_caps.supports_buffer_i64_atomics = true;
        let err_with_cap = lower_frag(&[ldc64_r0, atom_u64, EXIT], &cfg_i64).unwrap_err();
        assert!(matches!(
            err_with_cap,
            ShaderError::UnsupportedFeature { detail, .. } if !detail.contains("shaderBufferInt64Atomics")
        ));

        // Verify all global ATOM ops (UMin/SMin/UMax/SMax/And/Or/Xor/Exchange/F32Add).
        let atom_enc = |op_code: u64, sz_code: u64| {
            (0xED00u64 << 48)
                | (1u64 << 48)
                | (op_code << 52)
                | (sz_code << 49)
                | PRED_PT
                | (4u64 << 20)
                | 6
        };
        let mut f32_cfg = cfg;
        f32_cfg.device_caps.supports_buffer_f32_atomic_add = true;
        let p_all_ops = lower_frag(
            &[
                ldc64_r0,
                mov32i(4, 1),
                atom_enc(1, 0), // UMin
                atom_enc(1, 1), // SMin
                atom_enc(2, 0), // UMax
                atom_enc(2, 1), // SMax
                atom_enc(5, 0), // And
                atom_enc(6, 0), // Or
                atom_enc(7, 0), // Xor
                atom_enc(8, 0), // Exchange
                atom_enc(0, 3), // F32Add
                EXIT,
            ],
            &f32_cfg,
        )
        .unwrap();
        let g_ops: Vec<AtomicOp> = collect_insts(&p_all_ops)
            .iter()
            .filter_map(|i| match *i {
                Inst::AtomicGlobalU32 { op, .. } => Some(op),
                _ => None,
            })
            .collect();
        assert_eq!(
            g_ops,
            vec![
                AtomicOp::UMin,
                AtomicOp::SMin,
                AtomicOp::UMax,
                AtomicOp::SMax,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
                AtomicOp::Exchange,
                AtomicOp::F32Add,
            ]
        );
    }

    #[test]
    fn lower_mem_local_shared_atoms_bar_and_membar_variants() {
        let cfg = TranslateConfig::default();
        let local_ld = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEF40u64 << 48) | (sz << 48) | PRED_PT | (off << 20) | (addr << 8) | dst
        };
        let local_st = |sz: u64, data: u64, addr: u64, off: u64| {
            (0xEF50u64 << 48) | (sz << 48) | PRED_PT | (off << 20) | (addr << 8) | data
        };
        let shared_ld = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEF48u64 << 48) | (sz << 48) | PRED_PT | (off << 20) | (addr << 8) | dst
        };
        let shared_st = |sz: u64, data: u64, addr: u64, off: u64| {
            (0xEF58u64 << 48) | (sz << 48) | PRED_PT | (off << 20) | (addr << 8) | data
        };
        let atoms_op = |op_code: u64, sz: u64, dst: u64, addr: u64, word_off: u64| {
            (0xEC00u64 << 48)
                | (op_code << 52)
                | (sz << 28)
                | PRED_PT
                | (word_off << 30)
                | (2u64 << 20)
                | (addr << 8)
                | dst
        };
        let bar_sync = (0xF0A8u64 << 48) | (0x80u64 << 32) | (1u64 << 43) | (1u64 << 44) | PRED_PT;
        let membar_cta = (0xEF98u64 << 48) | PRED_PT;
        let membar_gl = (0xEF98u64 << 48) | PRED_PT | (1u64 << 8);

        let prog = lower_comp(
            &[
                mov32i(2, 8),
                mov32i(4, 16),
                local_st(4, 2, 4, 4),        // B32 with non-RZ base + offset
                local_st(5, 8, 255, 0),      // B64 with RZ base
                local_st(6, 12, 255, 0),     // B128
                local_ld(4, 6, 4, 4),        // B32 with non-RZ base
                local_ld(5, 8, 255, 0),      // B64
                local_ld(6, 12, 255, 0),     // B128
                shared_st(5, 8, 255, 0),     // shared B64
                shared_ld(5, 8, 255, 0),     // shared B64
                atoms_op(0, 0, 6, 4, 2),     // IAdd with non-RZ base + word_off=2
                atoms_op(1, 0, 6, 255, 1),   // UMin
                atoms_op(1, 1, 6, 255, 1),   // SMin
                atoms_op(2, 0, 6, 255, 1),   // UMax
                atoms_op(2, 1, 6, 255, 1),   // SMax
                atoms_op(5, 0, 6, 255, 1),   // And
                atoms_op(6, 0, 6, 255, 1),   // Or
                atoms_op(7, 0, 6, 255, 1),   // Xor
                atoms_op(8, 0, 255, 255, 1), // Exchange -> RZ
                bar_sync,
                membar_cta,
                membar_gl,
                EXIT,
            ],
            &cfg,
        )
        .unwrap();
        let insts = collect_insts(&prog);
        assert!(insts.iter().any(|i| matches!(i, Inst::ControlBarrier)));
        let membars: Vec<BarrierScope> = insts
            .iter()
            .filter_map(|i| match *i {
                Inst::MemoryBarrier(s) => Some(s),
                _ => None,
            })
            .collect();
        assert_eq!(membars, vec![BarrierScope::Workgroup, BarrierScope::Device]);
        let neg4_24 = 0xFF_FFFCu64;
        let p_ldl_neg =
            lower_comp(&[mov32i(4, 16), local_ld(4, 6, 4, neg4_24), EXIT], &cfg).unwrap();
        assert!(collect_insts(&p_ldl_neg).contains(&Inst::ConstU32(0xFFFF_FFFC)));
        let p_ldl_rz = lower_comp(&[local_ld(4, 6, 255, 16), EXIT], &cfg).unwrap();
        assert!(collect_insts(&p_ldl_rz).contains(&Inst::ConstU32(4)));
        assert!(
            !collect_insts(&p_ldl_rz)
                .iter()
                .any(|i| matches!(i, Inst::IAdd(..)))
        );
        let neg1_22 = 0x3F_FFFFu64;
        let p_atoms_neg =
            lower_comp(&[mov32i(4, 16), atoms_op(0, 0, 6, 4, neg1_22), EXIT], &cfg).unwrap();
        assert!(collect_insts(&p_atoms_neg).contains(&Inst::ConstU32(0xFFFF_FFFC)));
        let p_atoms_rz = lower_comp(&[atoms_op(0, 0, 6, 255, 3), EXIT], &cfg).unwrap();
        assert!(collect_insts(&p_atoms_rz).contains(&Inst::ConstU32(3)));
        assert!(
            !collect_insts(&p_atoms_rz)
                .iter()
                .any(|i| matches!(i, Inst::IAdd(..)))
        );
        let shared_ops: Vec<AtomicOp> = insts
            .iter()
            .filter_map(|i| match *i {
                Inst::AtomicSharedU32 { op, .. } => Some(op),
                _ => None,
            })
            .collect();
        assert_eq!(
            shared_ops,
            vec![
                AtomicOp::IAdd,
                AtomicOp::UMin,
                AtomicOp::SMin,
                AtomicOp::UMax,
                AtomicOp::SMax,
                AtomicOp::And,
                AtomicOp::Or,
                AtomicOp::Xor,
                AtomicOp::Exchange,
            ]
        );

        // Unaligned LDL/STL/LDS/STS and invalid ATOMS/BAR encodings must fail closed.
        for bad in [
            local_ld(5, 3, 255, 0),
            local_st(5, 3, 255, 0),
            local_st(6, 2, 255, 0),
            atoms_op(0, 2, 6, 255, 0),
            bar_sync & !(1u64 << 43),
            bar_sync & !(1u64 << 44),
            bar_sync | (1u64 << 8),
            bar_sync | (1u64 << 20),
        ] {
            assert!(lower_comp(&[bad, EXIT], &cfg).is_err());
        }
        assert!(lower_frag(&[bar_sync, EXIT], &cfg).is_err()); // BAR outside compute
        // `@P0 BAR` waits only on the path where P0 holds.
        let under_p0 = lower_comp(&[bar_sync & !PRED_PT, EXIT], &cfg).unwrap();
        let insts = collect_insts(&under_p0);
        let branch = insts
            .iter()
            .position(|i| matches!(i, Inst::CondBranch { .. }));
        let barrier = insts.iter().position(|i| matches!(i, Inst::ControlBarrier));
        assert!(branch.is_some() && branch < barrier);
    }

    #[test]
    fn lower_mem_b2_atoms_cas_and_b5_local_mem_header_caps() {
        let cfg = TranslateConfig::default();
        let local_ld = |sz: u64, dst: u64, addr: u64, off: u64| {
            (0xEF40u64 << 48) | (sz << 48) | PRED_PT | (off << 20) | (addr << 8) | dst
        };
        let local_st = |sz: u64, data: u64, addr: u64, off: u64| {
            (0xEF50u64 << 48) | (sz << 48) | PRED_PT | (off << 20) | (addr << 8) | data
        };
        let hdr_comp = MaxwellHeader {
            stage: ShaderStage::Compute,
            ..MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0, &[])).unwrap()
        };
        let mut ctx_cas = LowerCtx::new_for_cfg(&hdr_comp, 1024, cfg.device_caps);
        assert!(matches!(
            ctx_cas.lower_atoms(true, (0xEE00u64 << 48) | PRED_PT, None, 0x08),
            Err(ShaderError::UnsupportedFeature { offset: 0x08, detail }) if detail.contains("ATOMS.CAS")
        ));

        let hdr_2k = MaxwellHeader {
            local_memory_size: 2048,
            ..MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap()
        };
        let mut p_2k = lower_maxwell(
            &hdr_2k,
            &pack_bundles(&[local_st(4, 2, 255, 1600), local_ld(4, 6, 255, 1600), EXIT]),
            &cfg,
        )
        .unwrap()
        .program;
        let mut budget = crate::ir::IrPassBudget::new(4096);
        crate::ir::collect_resources(&mut p_2k, &mut budget).unwrap();
        assert_eq!(p_2k.resources.local_mem_words, 512);

        let hdr_exact_cap = MaxwellHeader {
            local_memory_size: u64::from(crate::ir::MAX_LOCAL_MEM_WORDS) * 4,
            ..hdr_2k.clone()
        };
        assert!(lower_maxwell(&hdr_exact_cap, &pack_bundles(&[EXIT]), &cfg).is_ok());

        let ctx_cfg_2k = LowerCtx::new_for_cfg(&hdr_2k, 1024, cfg.device_caps);
        assert_eq!(ctx_cfg_2k.program.resources.local_mem_words, 512);
        let ctx_cfg_0 = LowerCtx::new_for_cfg(&hdr_comp, 1024, cfg.device_caps);
        assert_eq!(ctx_cfg_0.program.resources.local_mem_words, 0);

        let hdr_huge = MaxwellHeader {
            local_memory_size: u64::from(crate::ir::MAX_LOCAL_MEM_WORDS) * 4 + 4,
            ..hdr_2k
        };
        assert!(matches!(
            lower_maxwell(&hdr_huge, &pack_bundles(&[EXIT]), &cfg),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("MAX_LOCAL_MEM_WORDS")
        ));
    }

    #[test]
    fn verify_ssbo_hi_reg_iadd_requires_proven_zero_other_operand() {
        let cfg = TranslateConfig::default();
        // LDC.U32 (sz=4) R2, c[0x0][0x0] (lo) and R3, c[0x0][0x4] (hi); LDG.E.U32 R6, [R2].
        let ldc_u32 = |dst: u64, bank: u64, off: u64| {
            (0xEF90u64 << 48)
                | (4u64 << 48)
                | PRED_PT
                | (bank << 36)
                | (off << 20)
                | (255u64 << 8)
                | dst
        };
        let ldc_lo = ldc_u32(2, 0, 0);
        let ldc_hi = ldc_u32(3, 0, 4);
        let ldc_wrong_off = ldc_u32(3, 0, 8);
        let ldc_wrong_bank = ldc_u32(3, 1, 4);
        let ldc_dyn = ldc_u32(5, 0, 16);
        let ldg_r2 = (0xEED4u64 << 48) | (1u64 << 45) | PRED_PT | (2u64 << 8) | 6;
        let iadd_reg =
            |dst: u64, ra: u64, rb: u64| (0x5C10u64 << 48) | PRED_PT | (rb << 20) | (ra << 8) | dst;

        // 1) IADD(hi, 0) -> accepted.
        assert!(lower_frag(&[ldc_lo, ldc_hi, iadd_reg(3, 3, 255), ldg_r2, EXIT], &cfg).is_ok());
        // 2) IADD(0, hi) -> accepted.
        assert!(lower_frag(&[ldc_lo, ldc_hi, iadd_reg(3, 255, 3), ldg_r2, EXIT], &cfg).is_ok());
        // 3) IADD(hi, +1) -> rejected fail-closed (#256 [B2]).
        assert!(matches!(
            lower_frag(
                &[ldc_lo, ldc_hi, mov32i(4, 1), iadd_reg(3, 3, 4), ldg_r2, EXIT],
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
        // 4) IADD(+1, hi) -> rejected fail-closed (#256 [B2]).
        assert!(matches!(
            lower_frag(
                &[ldc_lo, ldc_hi, mov32i(4, 1), iadd_reg(3, 4, 3), ldg_r2, EXIT],
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
        // 5) IADD(hi, dynamic_reg) -> rejected fail-closed (#256 [B2]).
        assert!(matches!(
            lower_frag(
                &[ldc_lo, ldc_hi, ldc_dyn, iadd_reg(3, 3, 5), ldg_r2, EXIT],
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
        // 6) IADD(wrong_off, 0) and IADD(wrong_bank, 0) -> rejected fail-closed.
        assert!(matches!(
            lower_frag(
                &[ldc_lo, ldc_wrong_off, iadd_reg(3, 3, 255), ldg_r2, EXIT],
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
        assert!(matches!(
            lower_frag(
                &[ldc_lo, ldc_wrong_bank, iadd_reg(3, 3, 255), ldg_r2, EXIT],
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
    }

    #[test]
    fn verify_ssbo_hi_reg_multi_block_iadd_and_carry() {
        let cfg = TranslateConfig::default();
        let ldc_u32 = |dst: u64, bank: u64, off: u64| {
            (0xEF90u64 << 48)
                | (4u64 << 48)
                | PRED_PT
                | (bank << 36)
                | (off << 20)
                | (255u64 << 8)
                | dst
        };
        let ldc_lo = ldc_u32(2, 0, 0);
        let ldc_hi = ldc_u32(3, 0, 4);
        let ldc_wrong_off = ldc_u32(3, 0, 8);
        let ldg_r2 = (0xEED4u64 << 48) | (1u64 << 45) | PRED_PT | (2u64 << 8) | 6;
        let iadd_cc = |dst: u64, ra: u64, rb: u64| {
            (0x5C10u64 << 48) | (1u64 << 47) | PRED_PT | (rb << 20) | (ra << 8) | dst
        };
        let iadd_x = |dst: u64, ra: u64, rb: u64| {
            (0x5C10u64 << 48) | (1u64 << 43) | PRED_PT | (rb << 20) | (ra << 8) | dst
        };
        let iadd_reg =
            |dst: u64, ra: u64, rb: u64| (0x5C10u64 << 48) | PRED_PT | (rb << 20) | (ra << 8) | dst;
        // @P0 BRA +8 (skips one instruction, creating a multi-block diamond).
        let bra_p0_8 = (0xE240u64 << 48) | (8u64 << 20);

        // Multi-block IADD.CC + IADD.X(hi, 0) -> accepted.
        assert!(
            lower_frag(
                &[
                    ldc_lo,
                    ldc_hi,
                    mov32i(4, 16),
                    iadd_cc(2, 2, 4),
                    iadd_x(3, 3, 255),
                    bra_p0_8,
                    mov32i(8, 0),
                    ldg_r2,
                    EXIT,
                ],
                &cfg
            )
            .is_ok()
        );
        // Multi-block IADD(hi, +1) -> rejected fail-closed.
        assert!(matches!(
            lower_frag(
                &[
                    ldc_lo,
                    ldc_hi,
                    mov32i(4, 1),
                    iadd_reg(3, 3, 4),
                    bra_p0_8,
                    mov32i(8, 0),
                    ldg_r2,
                    EXIT,
                ],
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
        // Multi-block wrong_off -> rejected fail-closed.
        assert!(matches!(
            lower_frag(
                &[
                    ldc_lo,
                    ldc_wrong_off,
                    iadd_reg(3, 3, 255),
                    bra_p0_8,
                    mov32i(8, 0),
                    ldg_r2,
                    EXIT,
                ],
                &cfg
            ),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("high register")
        ));
    }

    #[test]
    fn sub32_stg_ldl_stl_lds_sts_and_inc_dec_atomics() {
        let cfg = TranslateConfig::default();
        // LDL.U8 / STL.U8 / LDS.U16 / STS.U16 / ATOMS.INC
        let ldl_u8 = (0xEF40u64 << 48) | (1u64 << 20) | PRED_PT | (255u64 << 8) | 1;
        let stl_u8 = (0xEF50u64 << 48) | (1u64 << 20) | PRED_PT | (255u64 << 8) | 1;
        let lds_u16 = (0xEF48u64 << 48) | (2u64 << 48) | (2u64 << 20) | PRED_PT | (255u64 << 8) | 2;
        let sts_u16 = (0xEF58u64 << 48) | (2u64 << 48) | (2u64 << 20) | PRED_PT | (255u64 << 8) | 2;
        let atoms_inc = (0xEC00u64 << 48) | (3u64 << 52) | PRED_PT | (255u64 << 8) | 3;
        let mut prog =
            lower_comp(&[ldl_u8, stl_u8, lds_u16, sts_u16, atoms_inc, EXIT], &cfg).unwrap();
        let mut budget = crate::ir::IrPassBudget::new(4096);
        crate::ir::collect_resources(&mut prog, &mut budget).unwrap();
        let spv = crate::emit_spirv_with_config(&prog, &cfg.device_caps, &cfg).unwrap();
        crate::validate_spirv_structure(&spv).unwrap();
    }
}
