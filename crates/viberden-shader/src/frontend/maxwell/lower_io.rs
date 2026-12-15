//! Maxwell `SM_53` I/O, attribute, constant-load, and exit/kill lowering (`MOV`, `LDC`, `ALD`, `AST`, `IPA`, `EXIT`, `KIL`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::{ShaderError, ShaderStage};
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, REG_RZ, check_flow_test, reg_field};
use crate::header::PixelImap;
use crate::ir::{AttrId, Inst, IrType, SysVal, ValueId};

fn attr_from_byte_offset(byte_offset: u32, insn_offset: u32) -> Result<AttrId, ShaderError> {
    if !byte_offset.is_multiple_of(4) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "unaligned attribute byte offset",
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
        detail: "unsupported attribute offset",
    })
}

fn patch_from_byte_offset(byte_offset: u32, insn_offset: u32) -> Result<AttrId, ShaderError> {
    if !byte_offset.is_multiple_of(4) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "unaligned patch attribute byte offset",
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
        detail: "unsupported patch attribute offset",
    })
}

impl LowerCtx<'_> {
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
        // Maxwell fragment exit register assignment (per hardware / Vibeden exit_program.cpp):
        // sample_mask occupies `reg_idx` (u32), and depth always occupies `reg_idx + 1` (f32),
        // reserving the sample_mask slot even when `ps_omap_sample_mask` is disabled.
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

    fn record_fragment_generic_imap(
        &mut self,
        slot: u8,
        comp: u8,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let modes = self.header.ps_generic_imap(slot);
        let mode = modes
            .get(usize::from(comp))
            .copied()
            .unwrap_or(PixelImap::Unused);
        if mode == PixelImap::Unused {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "fragment generic input marked Unused in SPH",
            });
        }
        if let Some(&prev) = self.program.resources.input_generic_imap.get(&slot) {
            if prev != mode {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "mixed interpolation modes within a single generic slot",
                });
            }
        } else {
            self.program.resources.input_generic_imap.insert(slot, mode);
        }
        Ok(())
    }

    pub(super) fn lower_exit(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if !check_flow_test(raw, offset, "EXIT non-T/F flow_test not supported")? {
            return Ok(());
        }
        if let Some(cond) = guard {
            let exit_blk = self.program.new_block();
            let cont_blk = self.program.reserve_block_id();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: exit_blk,
                    false_block: cont_blk,
                    merge_block: cont_blk,
                },
            );
            self.cur_block = exit_blk;
            self.emit_fragment_outputs();
            self.emit(None, Inst::Return);
            self.program.push_block(cont_blk);
            self.cur_block = cont_blk;
        } else {
            self.emit_fragment_outputs();
            self.emit(None, Inst::Return);
        }
        Ok(())
    }

    pub(super) fn lower_kil(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if self.header.stage != ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "KIL outside fragment stage",
            });
        }
        if !check_flow_test(raw, offset, "KIL non-T/F flow_test not supported")? {
            return Ok(());
        }
        if let Some(cond) = guard {
            let kill_blk = self.program.new_block();
            let cont_blk = self.program.new_block();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: kill_blk,
                    false_block: cont_blk,
                    merge_block: cont_blk,
                },
            );
            self.program.emit(kill_blk, None, Inst::Discard);
            self.cur_block = cont_blk;
        } else {
            self.emit(None, Inst::Discard);
        }
        Ok(())
    }

    pub(super) fn lower_mov_or_ldc(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::MovReg | MaxwellOpcode::MovCbuf | MaxwellOpcode::MovImm => {
                let mask = (raw >> 39) & 0x0F;
                if mask != 0x0F && mask != 0x01 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "unsupported MOV lane mask",
                    });
                }
                let src = match opcode {
                    MaxwellOpcode::MovReg => self.read_u32(reg_field(raw, 20)),
                    MaxwellOpcode::MovCbuf => self.read_cbuf_u32(raw, off)?,
                    _ => self.read_imm20_u32(raw),
                };
                self.write_u32(reg_field(raw, 0), src, guard);
            }
            MaxwellOpcode::Mov32i => {
                let mask = (raw >> 12) & 0x0F;
                if mask != 0x0F && mask != 0x01 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "unsupported MOV32I lane mask",
                    });
                }
                let src = self.read_imm32_u32(raw);
                self.write_u32(reg_field(raw, 0), src, guard);
            }
            MaxwellOpcode::Ldc => {
                let src_reg = reg_field(raw, 8);
                let mode = (raw >> 44) & 3;
                let size = (raw >> 48) & 7;
                if mode != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LDC non-default addressing mode not supported",
                    });
                }
                let binding = u32::try_from((raw >> 36) & 0x1F).unwrap_or(0);
                if binding >= 18 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LDC out-of-range binding or unaligned offset",
                    });
                }
                let dest = reg_field(raw, 0);
                if usize::from(src_reg) == REG_RZ {
                    let byte_offset = u32::try_from((raw >> 20) & 0xFFFF).unwrap_or(0);
                    if !byte_offset.is_multiple_of(4) {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: off,
                            detail: "LDC out-of-range binding or unaligned offset",
                        });
                    }
                    match size {
                        4 => {
                            let v = self.emit(
                                Some(IrType::U32),
                                Inst::LoadCbuf {
                                    binding,
                                    byte_offset,
                                },
                            );
                            self.write_u32(dest, v, guard);
                        }
                        5 => {
                            let v0 = self.emit(
                                Some(IrType::U32),
                                Inst::LoadCbuf {
                                    binding,
                                    byte_offset,
                                },
                            );
                            let v1 = self.emit(
                                Some(IrType::U32),
                                Inst::LoadCbuf {
                                    binding,
                                    byte_offset: byte_offset.saturating_add(4),
                                },
                            );
                            self.write_u32(dest, v0, guard);
                            self.write_u32(dest.saturating_add(1), v1, guard);
                        }
                        _ => {
                            return Err(ShaderError::UnsupportedFeature {
                                offset: off,
                                detail: "LDC sub-32-bit size",
                            });
                        }
                    }
                } else {
                    let imm16 = u16::try_from((raw >> 20) & 0xFFFF).unwrap_or(0);
                    let imm_sext = i32::from(imm16.cast_signed()).cast_unsigned();
                    let base = self.read_u32(src_reg);
                    let addr = if imm_sext == 0 {
                        base
                    } else {
                        let imm_v = self.const_u32(imm_sext);
                        self.emit(Some(IrType::U32), Inst::IAdd(base, imm_v))
                    };
                    match size {
                        4 => {
                            let v = self.emit(
                                Some(IrType::U32),
                                Inst::LoadCbufDynamic {
                                    binding,
                                    byte_offset: addr,
                                },
                            );
                            self.write_u32(dest, v, guard);
                        }
                        5 => {
                            if !dest.is_multiple_of(2) {
                                return Err(ShaderError::UnsupportedFeature {
                                    offset: off,
                                    detail: "unaligned LDC B64 destination register",
                                });
                            }
                            let v0 = self.emit(
                                Some(IrType::U32),
                                Inst::LoadCbufDynamic {
                                    binding,
                                    byte_offset: addr,
                                },
                            );
                            let c4 = self.const_u32(4);
                            let addr4 = self.emit(Some(IrType::U32), Inst::IAdd(addr, c4));
                            let v1 = self.emit(
                                Some(IrType::U32),
                                Inst::LoadCbufDynamic {
                                    binding,
                                    byte_offset: addr4,
                                },
                            );
                            self.write_u32(dest, v0, guard);
                            self.write_u32(dest.saturating_add(1), v1, guard);
                        }
                        _ => {
                            return Err(ShaderError::UnsupportedFeature {
                                offset: off,
                                detail: "LDC sub-32-bit size",
                            });
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn lower_attr_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::Ald => self.lower_ald(raw, guard, off)?,
            MaxwellOpcode::Ast => self.lower_ast(raw, guard, off)?,
            MaxwellOpcode::Isberd => self.lower_isberd(raw, guard, off)?,
            MaxwellOpcode::Ipa => self.lower_ipa(raw, guard, off)?,
            MaxwellOpcode::OutReg | MaxwellOpcode::OutCbuf | MaxwellOpcode::OutImm => {
                self.lower_out(opcode, raw, guard, off)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn validate_ald_attr(&mut self, attr: AttrId, off: u32) -> Result<(), ShaderError> {
        match (self.header.stage, attr) {
            (ShaderStage::Vertex, AttrId::Position(_)) => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "ALD Position not valid in vertex stage",
                });
            }
            (
                ShaderStage::Vertex
                | ShaderStage::Geometry
                | ShaderStage::TessControl
                | ShaderStage::TessEval,
                AttrId::PointCoord(_),
            ) => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "ALD PointCoord only valid in fragment stage",
                });
            }
            (stage, AttrId::TessCoord(_)) if stage != ShaderStage::TessEval => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "ALD TessCoord only valid in tessellation evaluation stage",
                });
            }
            (
                ShaderStage::Vertex,
                AttrId::ClipDistance(_)
                | AttrId::Layer
                | AttrId::ViewportIndex
                | AttrId::PrimitiveId,
            )
            | (
                ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEval,
                AttrId::Layer | AttrId::ViewportIndex,
            ) => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "ALD ClipDistance/Layer/ViewportIndex/PrimitiveId not valid in stage",
                });
            }
            (ShaderStage::Vertex | ShaderStage::Fragment, AttrId::PointSize) => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "ALD PointSize not valid as shader input",
                });
            }
            (ShaderStage::Fragment, AttrId::Generic(slot, comp)) => {
                self.record_fragment_generic_imap(slot, comp, off)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn lower_ald(&mut self, raw: u64, guard: Option<ValueId>, off: u32) -> Result<(), ShaderError> {
        let index_reg = reg_field(raw, 8);
        let vertex_reg = reg_field(raw, 39);
        let patch = ((raw >> 31) & 1) != 0;
        let output_read = ((raw >> 32) & 1) != 0;
        if usize::from(index_reg) != REG_RZ
            || (patch && self.header.stage != ShaderStage::TessEval)
            || output_read
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "ALD indexed, patch, or output-read (.O) load",
            });
        }
        let base_off = u32::try_from((raw >> 20) & 0x3FF).unwrap_or(0);
        let elems = u32::try_from(((raw >> 47) & 3).saturating_add(1)).unwrap_or(1);
        let dest = reg_field(raw, 0);
        for e in 0..elems {
            let byte_off = base_off.saturating_add(e.saturating_mul(4));
            let reg = dest.saturating_add(u8::try_from(e).unwrap_or(0));
            if patch {
                let attr = patch_from_byte_offset(byte_off, off)?;
                let val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
                self.write_f32(reg, val, guard);
                continue;
            }
            match byte_off {
                0x2F8 => {
                    if self.header.stage != ShaderStage::Vertex {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: off,
                            detail: "ALD InstanceId only valid in vertex stage",
                        });
                    }
                    let val = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::InstanceIndex));
                    self.write_u32(reg, val, guard);
                }
                0x2FC => {
                    if self.header.stage != ShaderStage::Vertex {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: off,
                            detail: "ALD VertexId only valid in vertex stage",
                        });
                    }
                    let val = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::VertexIndex));
                    self.write_u32(reg, val, guard);
                }
                _ => {
                    let attr = attr_from_byte_offset(byte_off, off)?;
                    self.validate_ald_attr(attr, off)?;
                    if matches!(
                        attr,
                        AttrId::Layer | AttrId::ViewportIndex | AttrId::PrimitiveId
                    ) {
                        let val = self.emit(Some(IrType::U32), Inst::LoadAttr { attr });
                        self.write_u32(reg, val, guard);
                    } else if matches!(attr, AttrId::TessCoord(_)) {
                        let val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
                        self.write_f32(reg, val, guard);
                    } else if matches!(
                        self.header.stage,
                        ShaderStage::Geometry | ShaderStage::TessControl | ShaderStage::TessEval
                    ) {
                        let vertex = if usize::from(vertex_reg) == REG_RZ {
                            self.const_u32(0)
                        } else {
                            self.read_u32(vertex_reg)
                        };
                        let val =
                            self.emit(Some(IrType::F32), Inst::LoadAttrVertex { attr, vertex });
                        self.write_f32(reg, val, guard);
                    } else {
                        let val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
                        self.write_f32(reg, val, guard);
                    }
                }
            }
        }
        Ok(())
    }

    /// Lowers Maxwell `ISBERD` (`0xEFD0`, `Vibeden internal_stage_buffer_entry_read.cpp`).
    ///
    /// Default mode (`o == 0, mode == 0`) copies the vertex/stage-buffer handle (`Rd = Ra`),
    /// or with `.SKEW` (`bit 31`) adds the warp lane ID (`Rd = Ra + LaneId`). Global (`.O`)
    /// and non-default modes (`Patch`/`Prim`/`Attr`) fail closed.
    fn lower_isberd(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        let skew = ((raw >> 31) & 1) != 0;
        let o_global = ((raw >> 32) & 1) != 0;
        let mode = (raw >> 33) & 3;
        if o_global || mode != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "ISBERD non-default mode or .O global load not supported",
            });
        }
        let dst = reg_field(raw, 0);
        let src_val = self.read_u32(reg_field(raw, 8));
        let out = if skew {
            let raw_lane = self.emit(
                Some(IrType::U32),
                Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
            );
            let lane = if self.device_caps.subgroup_size > 32 {
                let mask = self.const_u32(31);
                self.emit(Some(IrType::U32), Inst::BitAnd(raw_lane, mask))
            } else {
                raw_lane
            };
            self.emit(Some(IrType::U32), Inst::IAdd(src_val, lane))
        } else {
            src_val
        };
        self.write_u32(dst, out, guard);
        Ok(())
    }

    fn lower_out(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        if self.header.stage != ShaderStage::Geometry {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "OUT only valid in geometry stage",
            });
        }
        match opcode {
            MaxwellOpcode::OutImm => {
                if ((raw >> 20) & 3) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "OUT non-zero stream not supported",
                    });
                }
            }
            MaxwellOpcode::OutReg => {
                if usize::from(reg_field(raw, 20)) != REG_RZ {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "OUT non-zero or dynamic stream not supported",
                    });
                }
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "OUT cbuf stream not supported",
                });
            }
        }
        let emit = ((raw >> 39) & 1) != 0;
        let cut = ((raw >> 40) & 1) != 0;
        if emit || cut {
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
                if emit {
                    self.emit(None, Inst::EmitVertex);
                }
                if cut {
                    self.emit(None, Inst::EndPrimitive);
                }
                self.emit(None, Inst::Branch(merge_blk));
                self.program.push_block(merge_blk);
                self.cur_block = merge_blk;
            } else {
                if emit {
                    self.emit(None, Inst::EmitVertex);
                }
                if cut {
                    self.emit(None, Inst::EndPrimitive);
                }
            }
        }
        let zero = self.const_u32(0);
        self.write_u32(reg_field(raw, 0), zero, guard);
        Ok(())
    }

    fn lower_ast(&mut self, raw: u64, guard: Option<ValueId>, off: u32) -> Result<(), ShaderError> {
        if !matches!(
            self.header.stage,
            ShaderStage::Vertex
                | ShaderStage::Geometry
                | ShaderStage::TessControl
                | ShaderStage::TessEval
        ) {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "AST only valid in vertex, tessellation, or geometry stage",
            });
        }
        let index_reg = reg_field(raw, 8);
        let vertex_reg = reg_field(raw, 39);
        let patch = ((raw >> 31) & 1) != 0;
        if usize::from(index_reg) != REG_RZ
            || (patch && self.header.stage != ShaderStage::TessControl)
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "AST indexed or patch store",
            });
        }
        let base_off = u32::try_from((raw >> 20) & 0x3FF).unwrap_or(0);
        let elems = u32::try_from(((raw >> 47) & 3).saturating_add(1)).unwrap_or(1);
        let src = reg_field(raw, 0);
        let tcs_vertex = if self.header.stage == ShaderStage::TessControl && !patch {
            Some(if usize::from(vertex_reg) == REG_RZ {
                self.const_u32(0)
            } else {
                self.read_u32(vertex_reg)
            })
        } else {
            None
        };
        let mut stores = Vec::with_capacity(usize::try_from(elems).unwrap_or(1));
        for e in 0..elems {
            let byte_off = base_off.saturating_add(e.saturating_mul(4));
            let attr = if patch {
                patch_from_byte_offset(byte_off, off)?
            } else {
                attr_from_byte_offset(byte_off, off)?
            };
            if matches!(attr, AttrId::PointCoord(_) | AttrId::TessCoord(_)) {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "AST PointCoord/TessCoord not valid as shader output",
                });
            }
            if attr == AttrId::PrimitiveId && self.header.stage != ShaderStage::Geometry {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "AST PrimitiveId only valid in geometry stage",
                });
            }
            if matches!(attr, AttrId::Layer | AttrId::ViewportIndex) {
                if self.header.stage == ShaderStage::TessControl {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "AST Layer/ViewportIndex not valid in tessellation control stage",
                    });
                }
                if matches!(
                    self.header.stage,
                    ShaderStage::Vertex | ShaderStage::TessEval
                ) && !self.device_caps.supports_shader_viewport_index_layer
                {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "AST Layer/ViewportIndex requires DeviceCaps::supports_shader_viewport_index_layer",
                    });
                }
            }
            if let AttrId::ClipDistance(idx) = attr
                && self.header.stage == ShaderStage::Vertex
                && (self.user_clip_enable & (1u8 << idx)) == 0
            {
                // Plane disabled by USER_CLIP_ENABLE: discard write without emitting ClipDistance.
                continue;
            }
            let reg = src.saturating_add(u8::try_from(e).unwrap_or(0));
            let val = if matches!(
                attr,
                AttrId::Layer | AttrId::ViewportIndex | AttrId::PrimitiveId
            ) {
                self.read_u32(reg)
            } else {
                self.read_f32(reg)
            };
            stores.push((attr, val));
        }
        if stores.is_empty() {
            return Ok(());
        }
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
            for (attr, val) in stores {
                let inst = match tcs_vertex {
                    Some(vertex) => Inst::StoreAttrVertex {
                        attr,
                        vertex,
                        value: val,
                    },
                    None => Inst::StoreAttr { attr, value: val },
                };
                self.emit(None, inst);
            }
            self.emit(None, Inst::Branch(merge_blk));
            self.program.push_block(merge_blk);
            self.cur_block = merge_blk;
        } else {
            for (attr, val) in stores {
                let inst = match tcs_vertex {
                    Some(vertex) => Inst::StoreAttrVertex {
                        attr,
                        vertex,
                        value: val,
                    },
                    None => Inst::StoreAttr { attr, value: val },
                };
                self.emit(None, inst);
            }
        }
        Ok(())
    }

    fn lower_ipa(&mut self, raw: u64, guard: Option<ValueId>, off: u32) -> Result<(), ShaderError> {
        if self.header.stage != ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "IPA only valid in fragment stage",
            });
        }
        let idx_flag = ((raw >> 38) & 1) != 0;
        let index_reg = reg_field(raw, 8);
        if idx_flag && usize::from(index_reg) != REG_RZ {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "IPA indexed varying",
            });
        }
        let sample_mode = (raw >> 52) & 3;
        if sample_mode != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "IPA non-default sample_mode not supported",
            });
        }
        let interp_mode = (raw >> 54) & 3;
        if interp_mode == 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "IPA SC interpolation_mode not supported",
            });
        }
        let attr_word = u32::try_from((raw >> 30) & 0xFF).unwrap_or(0);
        let attr = attr_from_byte_offset(attr_word.saturating_mul(4), off)?;
        if matches!(
            attr,
            AttrId::PointSize | AttrId::Layer | AttrId::ViewportIndex | AttrId::PrimitiveId
        ) {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "IPA PointSize/Layer/ViewportIndex/PrimitiveId not valid in fragment stage",
            });
        }
        let mut val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
        if let AttrId::Generic(slot, comp) = attr {
            self.record_fragment_generic_imap(slot, comp, off)?;
            if self.program.resources.input_generic_imap.get(&slot) == Some(&PixelImap::Perspective)
            {
                let pos_w = self.emit(
                    Some(IrType::F32),
                    Inst::LoadAttr {
                        attr: AttrId::Position(3),
                    },
                );
                val = self.emit(Some(IrType::F32), Inst::FMul(val, pos_w));
            }
        }
        if interp_mode == 1 {
            let mult = self.read_f32(reg_field(raw, 20));
            val = self.emit(Some(IrType::F32), Inst::FMul(val, mult));
        }
        if ((raw >> 51) & 1) != 0 {
            val = self.apply_fp_sat(val);
        }
        self.write_f32(reg_field(raw, 0), val, guard);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::patch_from_byte_offset;
    use crate::contract::{DeviceCaps, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::MaxwellHeader;
    use crate::ir::{AttrId, Inst};

    const PRED_PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PRED_PT | 0x0F;

    #[test]
    fn w25b_patch_offsets_and_tess_lowering_boundaries() {
        assert_eq!(
            patch_from_byte_offset(0x04, 0).unwrap(),
            AttrId::TessLevelOuter(1)
        );
        assert_eq!(
            patch_from_byte_offset(0x0C, 0).unwrap(),
            AttrId::TessLevelOuter(3)
        );
        assert_eq!(
            patch_from_byte_offset(0x14, 0).unwrap(),
            AttrId::TessLevelInner(1)
        );
        assert_eq!(
            patch_from_byte_offset(0x2C, 0).unwrap(),
            AttrId::PatchGeneric(1, 1)
        );
        assert_eq!(
            patch_from_byte_offset(0x38, 0).unwrap(),
            AttrId::PatchGeneric(2, 0)
        );

        let cfg = TranslateConfig {
            device_caps: DeviceCaps {
                supports_tessellation_shader: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };

        // output_vertices == 32 is the inclusive upper bound and must succeed.
        let tcs32_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_tess_control(32)).unwrap();
        let tcs32_code = pack_bundles(&[EXIT]);
        let lowered32 = lower_maxwell(&tcs32_hdr, &tcs32_code, &cfg).unwrap();
        assert_eq!(lowered32.program.tess_control.unwrap().output_vertices, 32);

        // ALD TessCoord (0x2F0) in Vertex stage must fail closed.
        let vs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0xF, &[])).unwrap();
        let ald_tess_coord = (0xEFD8u64 << 48) | (0x2F0u64 << 20) | PRED_PT | (255u64 << 8);
        let vs_bad = pack_bundles(&[ald_tess_coord, EXIT]);
        assert!(lower_maxwell(&vs_hdr, &vs_bad, &cfg).is_err());

        // Vertex AST emits StoreAttr (NOT StoreAttrVertex), while TCS non-patch AST emits
        // StoreAttrVertex using vertex_reg when != REG_RZ and ConstU32(0) when == REG_RZ.
        let mov_r1_2 = (0x0100u64 << 48) | PRED_PT | (0xFu64 << 12) | (2u64 << 20) | 1;
        let ast_pos_v1 =
            (0xEFF0u64 << 48) | (1u64 << 39) | (0x70u64 << 20) | PRED_PT | (255u64 << 8);
        let vs_ast = pack_bundles(&[mov_r1_2, ast_pos_v1, EXIT]);
        let vs_prog = lower_maxwell(&vs_hdr, &vs_ast, &cfg).unwrap().program;
        assert!(vs_prog.blocks.iter().any(|b| {
            b.insts.iter().any(|n| {
                matches!(
                    n.inst,
                    Inst::StoreAttr {
                        attr: AttrId::Position(0),
                        ..
                    }
                )
            })
        }));
        assert!(!vs_prog.blocks.iter().any(|b| {
            b.insts
                .iter()
                .any(|n| matches!(n.inst, Inst::StoreAttrVertex { .. }))
        }));
        let tcs_prog = lower_maxwell(&tcs32_hdr, &vs_ast, &cfg).unwrap().program;
        let mut saw_v2 = false;
        for b in &tcs_prog.blocks {
            for n in &b.insts {
                if let Inst::StoreAttrVertex {
                    attr: AttrId::Position(0),
                    vertex,
                    ..
                } = n.inst
                {
                    assert_eq!(
                        tcs_prog.get_inst(vertex).map(|v| &v.inst),
                        Some(&Inst::ConstU32(2))
                    );
                    saw_v2 = true;
                }
            }
        }
        assert!(saw_v2);
    }
}
