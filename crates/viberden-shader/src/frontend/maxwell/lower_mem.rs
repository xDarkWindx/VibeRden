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
use crate::ir::{AtomicOp, BarrierScope, Inst, IrType, ValueId};

impl LowerCtx<'_> {
    fn resolve_ssbo_addr(
        &mut self,
        addr: GlobalMemAddr,
        offset: u32,
    ) -> Result<(u32, u32, ValueId), ShaderError> {
        if usize::from(addr.addr_reg) == REG_RZ {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "global memory RZ absolute address not resolvable to cbuf SSBO",
            });
        }
        if addr.extended_64 && !addr.addr_reg.is_multiple_of(2) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "unaligned 64-bit global address register pair",
            });
        }
        let base_val = self.read_u32(addr.addr_reg);
        let imm_off = i32::try_from(addr.offset)
            .map_err(|_| ShaderError::UnsupportedFeature {
                offset,
                detail: "global memory immediate offset out of i32 range",
            })?
            .cast_unsigned();

        match self.resolve_bindless_cbuf(base_val, offset) {
            Ok((cbuf_binding, cbuf_byte_offset)) => {
                let dyn_off = self.const_u32(imm_off);
                return Ok((cbuf_binding, cbuf_byte_offset, dyn_off));
            }
            Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
            Err(_) => {}
        }

        if let Some(Inst::IAdd(lhs, rhs)) = self.program.get_inst(base_val).map(|n| n.inst.clone())
        {
            match self.resolve_bindless_cbuf(lhs, offset) {
                Ok((cbuf_binding, cbuf_byte_offset)) => {
                    let dyn_off = if imm_off == 0 {
                        rhs
                    } else {
                        let c = self.const_u32(imm_off);
                        self.emit(Some(IrType::U32), Inst::IAdd(rhs, c))
                    };
                    return Ok((cbuf_binding, cbuf_byte_offset, dyn_off));
                }
                Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
                Err(_) => {}
            }
            match self.resolve_bindless_cbuf(rhs, offset) {
                Ok((cbuf_binding, cbuf_byte_offset)) => {
                    let dyn_off = if imm_off == 0 {
                        lhs
                    } else {
                        let c = self.const_u32(imm_off);
                        self.emit(Some(IrType::U32), Inst::IAdd(lhs, c))
                    };
                    return Ok((cbuf_binding, cbuf_byte_offset, dyn_off));
                }
                Err(err @ ShaderError::PassBudgetExceeded { .. }) => return Err(err),
                Err(_) => {}
            }
        }

        Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "global memory address not resolvable to cbuf SSBO (Model a)",
        })
    }

    fn emit_predicated_side_effect<F>(&mut self, guard: Option<ValueId>, mut emit_body: F)
    where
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

    fn add_byte_delta(&mut self, base_off: ValueId, delta: u32) -> ValueId {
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
            self.resolve_ssbo_addr(desc.addr, offset)?;
        match desc.size {
            GlobalMemSize::B32 => {
                let val = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                    },
                );
                self.write_u32(desc.dest_reg, val, guard);
            }
            GlobalMemSize::U8 | GlobalMemSize::S8 | GlobalMemSize::U16 | GlobalMemSize::S16 => {
                let word = self.emit(
                    Some(IrType::U32),
                    Inst::LoadGlobalU32 {
                        cbuf_binding,
                        cbuf_byte_offset,
                        byte_offset,
                    },
                );
                let (width, signed, mask) = match desc.size {
                    GlobalMemSize::U8 => (8u32, false, 24u32),
                    GlobalMemSize::S8 => (8u32, true, 24u32),
                    GlobalMemSize::U16 => (16u32, false, 16u32),
                    _ => (16u32, true, 16u32),
                };
                let c3 = self.const_u32(3);
                let shifted = self.emit(Some(IrType::U32), Inst::Shl(byte_offset, c3));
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
                if !desc.dest_reg.is_multiple_of(words) {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unaligned LDG multi-word destination register",
                    });
                }
                for lane in 0..words {
                    let lane_off =
                        self.add_byte_delta(byte_offset, u32::from(lane).saturating_mul(4));
                    let val = self.emit(
                        Some(IrType::U32),
                        Inst::LoadGlobalU32 {
                            cbuf_binding,
                            cbuf_byte_offset,
                            byte_offset: lane_off,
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
            self.resolve_ssbo_addr(desc.addr, offset)?;
        let words: u8 = match desc.size {
            GlobalMemSize::B32 => 1,
            GlobalMemSize::B64 => 2,
            GlobalMemSize::B128 => 4,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "sub-32-bit STG store not supported",
                });
            }
        };
        if words > 1 && !desc.data_reg.is_multiple_of(words) {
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
        self.emit_predicated_side_effect(guard, |ctx| {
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
            self.resolve_ssbo_addr(desc.addr, offset)?;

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
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported global atomic operation (INC/DEC/SAFEADD)",
                });
            }
        };

        let value = if desc.size == GlobalAtomSize::F32 {
            self.read_f32(desc.operand_reg)
        } else {
            self.read_u32(desc.operand_reg)
        };
        let res_ty = if desc.size == GlobalAtomSize::F32 {
            IrType::F32
        } else {
            IrType::U32
        };
        self.emit_global_atom_with_guard(desc.writes_dest, desc.dest_reg, guard, |ctx| {
            ctx.emit(
                Some(res_ty),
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
            let raw_res = emit_op(self);
            let u32_res = if self.program.get_inst(raw_res).and_then(|n| n.ty) == Some(IrType::F32)
            {
                self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(raw_res))
            } else {
                raw_res
            };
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
            if self.program.get_inst(res).and_then(|n| n.ty) == Some(IrType::F32) {
                self.write_f32(dest_reg, res, None);
            } else {
                self.write_u32(dest_reg, res, None);
            }
        }
    }

    fn local_or_shared_word_offset(&mut self, raw: u64) -> ValueId {
        let off_reg = reg_field(raw, 8);
        let raw_off = u32::try_from((raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
        let byte_off = if usize::from(off_reg) == REG_RZ {
            self.const_u32(raw_off)
        } else {
            let rel = (raw_off << 8).cast_signed() >> 8;
            let base = self.read_u32(off_reg);
            let imm = self.const_u32(rel.cast_unsigned());
            self.emit(Some(IrType::U32), Inst::IAdd(base, imm))
        };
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
        let words: u8 = match (raw >> 48) & 7 {
            4 => 1, // B32
            5 => 2, // B64
            6 => 4, // B128
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "sub-32-bit or invalid LDL/LDS width not supported",
                });
            }
        };
        let dest = reg_field(raw, 0);
        if words > 1 && !dest.is_multiple_of(words) {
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
        let words: u8 = match (raw >> 48) & 7 {
            4 => 1, // B32
            5 => 2, // B64
            6 => 4, // B128
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "sub-32-bit or invalid STL/STS width not supported",
                });
            }
        };
        let src = reg_field(raw, 0);
        if words > 1 && !src.is_multiple_of(words) {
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

        if is_cas {
            if !src_reg_b.is_multiple_of(2) {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unaligned ATOMS.CAS operand register pair",
                });
            }
            let cmp = self.read_u32(src_reg_b);
            let swap = self.read_u32(src_reg_b.saturating_add(1));
            self.emit_global_atom_with_guard(true, dest_reg, guard, |ctx| {
                ctx.emit(
                    Some(IrType::U32),
                    Inst::AtomicSharedCasU32 {
                        word_index,
                        cmp,
                        swap,
                    },
                )
            });
            return Ok(());
        }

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
        if guard.is_some() {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "predicated BAR control barrier not supported",
            });
        }
        self.emit(None, Inst::ControlBarrier);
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
