//! Maxwell `SM_53` storage image lowering (`SULD`, `SUST`, `SUATOM`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/surface_load_store.cpp`
//! and `surface_atomic_operations.cpp`.

use crate::contract::ShaderError;
use crate::frontend::maxwell::decode::MaxwellOpcode;
use crate::frontend::maxwell::lower::{LowerCtx, reg_field};
use crate::ir::{
    AtomicOp, Inst, IrType, StorageImageDim, StorageImageFormat, StorageImageHandle, ValueId,
};

const fn decode_surface_dim(bits: u64, offset: u32) -> Result<StorageImageDim, ShaderError> {
    match bits & 7 {
        0 => Ok(StorageImageDim::Dim1D),
        1 => Ok(StorageImageDim::Buffer1D),
        2 => Ok(StorageImageDim::Array1D),
        3 => Ok(StorageImageDim::Dim2D),
        4 => Ok(StorageImageDim::Array2D),
        5 => Ok(StorageImageDim::Dim3D),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "unsupported storage image dimensionality",
        }),
    }
}

const fn decode_typed_size(
    bits: u64,
    offset: u32,
) -> Result<(StorageImageFormat, u8), ShaderError> {
    match bits & 7 {
        0 => Ok((StorageImageFormat::R8ui, 1)),
        1 => Ok((StorageImageFormat::R8i, 1)),
        2 => Ok((StorageImageFormat::R16ui, 1)),
        3 => Ok((StorageImageFormat::R16i, 1)),
        4 => Ok((StorageImageFormat::R32ui, 1)),
        5 => Ok((StorageImageFormat::Rg32ui, 2)),
        6 => Ok((StorageImageFormat::Rgba32ui, 4)),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "unsupported SULD/SUST.D size encoding",
        }),
    }
}

const fn decode_suatom_op(
    bits: u64,
    is_signed: bool,
    offset: u32,
) -> Result<AtomicOp, ShaderError> {
    match bits & 0xF {
        0 => Ok(AtomicOp::IAdd),
        1 => Ok(if is_signed {
            AtomicOp::SMin
        } else {
            AtomicOp::UMin
        }),
        2 => Ok(if is_signed {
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
            detail: "unsupported SUATOM operation",
        }),
    }
}

impl LowerCtx<'_> {
    fn resolve_surface_handle(
        &mut self,
        raw: u64,
        is_bound: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<StorageImageHandle, ShaderError> {
        if is_bound {
            let bound_off = u32::try_from((raw >> 36) & 0x1FFF).unwrap_or(0);
            Ok(StorageImageHandle {
                cbuf_binding: None,
                cbuf_byte_offset: bound_off.saturating_mul(4),
            })
        } else {
            let handle_val = self.read_u32(reg_field(raw, 39));
            let (cbuf_binding, cbuf_byte_offset) =
                self.resolve_handle_cbuf(handle_val, guard, offset)?;
            Ok(StorageImageHandle {
                cbuf_binding: Some(cbuf_binding),
                cbuf_byte_offset,
            })
        }
    }

    fn read_surface_coords(&mut self, coord_reg: u8, dim: StorageImageDim) -> [ValueId; 3] {
        let zero = self.const_u32(0);
        let c16 = self.const_u32(16);
        let x = self.read_u32(coord_reg);
        match dim {
            StorageImageDim::Dim1D | StorageImageDim::Buffer1D => [x, zero, zero],
            StorageImageDim::Array1D => {
                let raw_layer = self.read_u32(coord_reg.saturating_add(1));
                let layer = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: raw_layer,
                        offset: zero,
                        count: c16,
                        signed: false,
                    },
                );
                [x, layer, zero]
            }
            StorageImageDim::Dim2D => {
                let y = self.read_u32(coord_reg.saturating_add(1));
                [x, y, zero]
            }
            StorageImageDim::Array2D => {
                let y = self.read_u32(coord_reg.saturating_add(1));
                let raw_layer = self.read_u32(coord_reg.saturating_add(2));
                let layer = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldExtract {
                        base: raw_layer,
                        offset: zero,
                        count: c16,
                        signed: false,
                    },
                );
                [x, y, layer]
            }
            StorageImageDim::Dim3D => {
                let y = self.read_u32(coord_reg.saturating_add(1));
                let z = self.read_u32(coord_reg.saturating_add(2));
                [x, y, z]
            }
        }
    }

    fn lower_suld(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 49) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SULD non-IGN clamp mode not supported",
            });
        }
        let cache = (raw >> 24) & 3;
        if cache > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SULD unsupported cache mode",
            });
        }
        let is_bound = ((raw >> 51) & 1) != 0;
        let is_typed = ((raw >> 52) & 1) != 0;
        if is_typed && ((raw >> 23) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SULD.D.BA byte-addressed mode not supported",
            });
        }
        if !is_typed && !self.device_caps.supports_storage_image_read_without_format {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SULD.P requires DeviceCaps::supports_storage_image_read_without_format",
            });
        }
        let dim = decode_surface_dim(raw >> 33, offset)?;
        let (format, typed_regs) = if is_typed {
            decode_typed_size(raw >> 20, offset)?
        } else {
            (StorageImageFormat::Unknown, 0)
        };
        let swizzle_mask = u8::try_from((raw >> 20) & 0xF).unwrap_or(0);
        let dest_reg = reg_field(raw, 0);
        if !is_typed {
            if swizzle_mask == 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "SULD.P empty swizzle mask",
                });
            }
            let bits = swizzle_mask.count_ones();
            let align = if bits == 3 { 4 } else { bits };
            if (u32::from(dest_reg) & align.saturating_sub(1)) != 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "SULD.P unaligned destination register",
                });
            }
        }
        let handle = self.resolve_surface_handle(raw, is_bound, guard, offset)?;
        let coords = self.read_surface_coords(reg_field(raw, 8), dim);
        let vec4 = self.emit(
            Some(IrType::Vec4F32),
            Inst::ImageRead {
                handle,
                dim,
                format,
                coords,
            },
        );
        if is_typed {
            for comp in 0..typed_regs {
                let f = self.emit(
                    Some(IrType::F32),
                    Inst::Vec4ExtractF32 {
                        vec: vec4,
                        component: comp,
                    },
                );
                let u = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(f));
                self.write_u32(dest_reg.saturating_add(comp), u, guard);
            }
        } else {
            let mut dst = dest_reg;
            for comp in 0u8..4u8 {
                if ((swizzle_mask >> comp) & 1) == 0 {
                    continue;
                }
                let f = self.emit(
                    Some(IrType::F32),
                    Inst::Vec4ExtractF32 {
                        vec: vec4,
                        component: comp,
                    },
                );
                let u = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(f));
                self.write_u32(dst, u, guard);
                dst = dst.saturating_add(1);
            }
        }
        Ok(())
    }

    fn lower_sust(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 49) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SUST non-IGN clamp mode not supported",
            });
        }
        let cache = (raw >> 24) & 3;
        if cache > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SUST unsupported cache mode",
            });
        }
        let is_bound = ((raw >> 51) & 1) != 0;
        let is_typed = ((raw >> 52) & 1) != 0;
        let byte_address = is_typed && ((raw >> 23) & 1) != 0;
        if byte_address {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SUST.D.BA byte-addressed mode not supported",
            });
        }
        let dim = decode_surface_dim(raw >> 33, offset)?;
        if !is_typed && !self.device_caps.supports_storage_image_write_without_format {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SUST.P requires DeviceCaps::supports_storage_image_write_without_format",
            });
        }
        let data_reg = reg_field(raw, 0);
        let zero = self.const_u32(0);
        let (format, data) = if is_typed {
            let (fmt, num_regs) = decode_typed_size(raw >> 20, offset)?;
            let mut lanes = [zero; 4];
            for (i, slot) in lanes.iter_mut().enumerate().take(usize::from(num_regs)) {
                *slot = self.read_u32(data_reg.saturating_add(u8::try_from(i).unwrap_or(0)));
            }
            (fmt, lanes)
        } else {
            let mask = u8::try_from((raw >> 20) & 0xF).unwrap_or(0);
            if mask == 0 {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "SUST.P empty swizzle mask",
                });
            }
            let mut lanes = [zero; 4];
            let mut next = 0u8;
            for (comp, slot) in lanes.iter_mut().enumerate() {
                if ((mask >> comp) & 1) != 0 {
                    *slot = self.read_u32(data_reg.saturating_add(next));
                    next = next.saturating_add(1);
                }
            }
            (StorageImageFormat::Unknown, lanes)
        };
        let handle = self.resolve_surface_handle(raw, is_bound, guard, offset)?;
        let coords = self.read_surface_coords(reg_field(raw, 8), dim);
        let write_inst = Inst::ImageWrite {
            handle,
            dim,
            format,
            coords,
            data,
        };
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
            self.emit(None, write_inst);
            self.emit(None, Inst::Branch(merge_blk));
            self.program.push_block(merge_blk);
            self.cur_block = merge_blk;
        } else {
            self.emit(None, write_inst);
        }
        Ok(())
    }

    fn lower_suatom(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 49) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SUATOM non-IGN clamp mode not supported",
            });
        }
        let size = (raw >> 51) & 7;
        let is_signed = match size {
            // 6 leaves the type to the descriptor (`SD32`): bindless images are declared this way, and
            // the 32 bits are the same.
            0 | 6 => false,
            1 => true,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "SUATOM only supports 32-bit atomics",
                });
            }
        };
        let op = decode_suatom_op(raw >> 29, is_signed, offset)?;
        let dim = decode_surface_dim(raw >> 33, offset)?;
        let is_bindless = ((raw >> 54) & 1) != 0;
        let handle = self.resolve_surface_handle(raw, !is_bindless, guard, offset)?;
        let coords = self.read_surface_coords(reg_field(raw, 8), dim);
        let value = self.read_u32(reg_field(raw, 20));
        let format = if is_signed {
            StorageImageFormat::R32i
        } else {
            StorageImageFormat::R32ui
        };
        let dest = reg_field(raw, 0);
        let atom_inst = Inst::ImageAtomicU32 {
            handle,
            dim,
            format,
            coords,
            op,
            value,
        };
        if let Some(cond) = guard {
            let old = self.read_u32(dest);
            let pre_blk = self.cur_block;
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
            let res = self.emit(Some(IrType::U32), atom_inst);
            self.emit(None, Inst::Branch(merge_blk));
            self.program.push_block(merge_blk);
            self.cur_block = merge_blk;
            let merged = self.emit(
                Some(IrType::U32),
                Inst::Phi {
                    ty: IrType::U32,
                    incoming: vec![(pre_blk, old), (then_blk, res)],
                },
            );
            self.write_u32(dest, merged, None);
        } else {
            let res = self.emit(Some(IrType::U32), atom_inst);
            self.write_u32(dest, res, None);
        }
        Ok(())
    }

    fn lower_sured(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 49) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "SURED non-IGN clamp mode not supported",
            });
        }
        let size = (raw >> 20) & 7;
        let is_signed = match size {
            0 => false,
            1 => true,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "SURED only supports 32-bit U32/S32 atomics",
                });
            }
        };
        let op = decode_suatom_op((raw >> 24) & 7, is_signed, offset)?;
        let dim = decode_surface_dim(raw >> 33, offset)?;
        let is_bound = ((raw >> 51) & 1) != 0;
        let handle = self.resolve_surface_handle(raw, is_bound, guard, offset)?;
        let coords = self.read_surface_coords(reg_field(raw, 8), dim);
        let value = self.read_u32(reg_field(raw, 0));
        let format = if is_signed {
            StorageImageFormat::R32i
        } else {
            StorageImageFormat::R32ui
        };
        let atom_inst = Inst::ImageAtomicU32 {
            handle,
            dim,
            format,
            coords,
            op,
            value,
        };
        self.emit_predicated_side_effect(guard, |ctx| {
            ctx.emit(Some(IrType::U32), atom_inst.clone());
        });
        Ok(())
    }

    pub(super) fn lower_surface_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::Suld => self.lower_suld(raw, guard, off),
            MaxwellOpcode::Sust => self.lower_sust(raw, guard, off),
            MaxwellOpcode::Sured => self.lower_sured(raw, guard, off),
            MaxwellOpcode::Suatom => self.lower_suatom(raw, guard, off),
            MaxwellOpcode::SuatomCas => Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "SUATOM.CAS not supported",
            }),
            _ => Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "unexpected opcode in surface lowering",
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MaxwellHeader;
    use crate::backend::spirv::emit_spirv_with_config;
    use crate::contract::{DeviceCaps, ShaderStage, TranslateConfig};
    use crate::ir::pass::{IrPassBudget, collect_resources};
    use crate::ir::{BlockId, IrProgram};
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

    fn enc_isetp_p0_ne_rz(src: u64) -> u64 {
        // ISETP.NE.AND P0, PT, Rsrc, RZ, PT
        (0x5B60u64 << 48)
            | (5u64 << 49) // NE
            | (7u64 << 39) // PT
            | (255u64 << 20) // RZ
            | PRED_PT
            | (src << 8)
            | 7u64 // pred_b = PT
    }

    #[test]
    fn surface_dim_format_and_atomic_op_helpers_cover_all_variants() {
        assert_eq!(decode_surface_dim(0, 0).unwrap(), StorageImageDim::Dim1D);
        assert_eq!(decode_surface_dim(1, 0).unwrap(), StorageImageDim::Buffer1D);
        assert_eq!(decode_surface_dim(2, 0).unwrap(), StorageImageDim::Array1D);
        assert_eq!(decode_surface_dim(3, 0).unwrap(), StorageImageDim::Dim2D);
        assert_eq!(decode_surface_dim(4, 0).unwrap(), StorageImageDim::Array2D);
        assert_eq!(decode_surface_dim(5, 0).unwrap(), StorageImageDim::Dim3D);
        assert!(decode_surface_dim(6, 0).is_err());
        assert!(decode_surface_dim(7, 0).is_err());

        for (raw, expected, regs) in [
            (0, StorageImageFormat::R8ui, 1),
            (1, StorageImageFormat::R8i, 1),
            (2, StorageImageFormat::R16ui, 1),
            (3, StorageImageFormat::R16i, 1),
            (4, StorageImageFormat::R32ui, 1),
            (5, StorageImageFormat::Rg32ui, 2),
            (6, StorageImageFormat::Rgba32ui, 4),
        ] {
            assert_eq!(decode_typed_size(raw, 0).unwrap(), (expected, regs));
        }
        assert!(decode_typed_size(7, 0).is_err());

        for (op, signed, exp) in [
            (0, false, AtomicOp::IAdd),
            (1, false, AtomicOp::UMin),
            (1, true, AtomicOp::SMin),
            (2, false, AtomicOp::UMax),
            (2, true, AtomicOp::SMax),
            (3, false, AtomicOp::Inc),
            (4, false, AtomicOp::Dec),
            (5, false, AtomicOp::And),
            (6, false, AtomicOp::Or),
            (7, false, AtomicOp::Xor),
            (8, false, AtomicOp::Exchange),
        ] {
            assert_eq!(decode_suatom_op(op, signed, 0).unwrap(), exp);
        }
        assert!(decode_suatom_op(9, false, 0).is_err());

        assert_eq!(StorageImageFormat::Rgba32f.spirv_format(), 1);
        assert_eq!(StorageImageFormat::Rgba16f.spirv_format(), 2);
        assert_eq!(StorageImageFormat::R32f.spirv_format(), 3);
        assert_eq!(StorageImageFormat::Rgba8.spirv_format(), 4);
        assert!(StorageImageFormat::Rgba32f.is_float());
        assert!(StorageImageFormat::R32f.is_float());
        assert!(!StorageImageFormat::R32ui.is_float());
        assert!(StorageImageFormat::R8i.is_signed_int());
        assert!(StorageImageFormat::R16i.is_signed_int());
        assert!(StorageImageFormat::R32i.is_signed_int());
        assert!(!StorageImageFormat::R32ui.is_signed_int());
        assert!(StorageImageFormat::R8ui.needs_extended_formats());
        assert!(StorageImageFormat::R16ui.needs_extended_formats());
        assert!(StorageImageFormat::Rg32ui.needs_extended_formats());
        assert!(!StorageImageFormat::R32ui.needs_extended_formats());
    }

    #[test]
    fn surface_predicated_sust_and_suatom_and_fail_closed_guards() {
        let mut cfg = TranslateConfig::default();
        cfg.device_caps.supports_storage_image_read_without_format = true;
        cfg.device_caps.supports_storage_image_write_without_format = true;

        // Predicated SUST.D (R16ui, size=2) + predicated SUATOM (EXCH/AND/OR/XOR/MAX) under P0.
        let pred_p0 = 0u64 << 16;
        let sust_d_p0 = (0xEB20u64 << 48)
            | (1u64 << 52)
            | (1u64 << 51)
            | (1u64 << 36)
            | (3u64 << 33)
            | (2u64 << 20) // R16ui
            | pred_p0
            | (4u64 << 8);
        let suatom_p0_xor = (0xEA00u64 << 48)
            | (2u64 << 36)
            | (3u64 << 33)
            | (7u64 << 29) // XOR
            | (10u64 << 20)
            | pred_p0
            | (4u64 << 8)
            | 1;
        let stream = build_fs(&[
            enc_mov32i(4, 1),
            enc_mov32i(5, 2),
            enc_mov32i(10, 3),
            enc_isetp_p0_ne_rz(4),
            sust_d_p0,
            suatom_p0_xor,
            enc_exit(),
        ]);
        let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        assert_eq!(res.resources.storage_images.len(), 2);

        // Fail-closed: SULD.P unaligned dest (swizzle=0x7 => 3 bits => align=4, dest=R1),
        // cache mode > 1, SUST.P empty swizzle, SUST.D BA mode, SUATOM bad size, SUATOM non-IGN clamp,
        // unresolved bindless handle.
        let suld_p_unaligned = (0xEB00u64 << 48)
            | (1u64 << 51)
            | (3u64 << 33)
            | (0x7u64 << 20)
            | PRED_PT
            | (4u64 << 8)
            | 1;
        let suld_bad_cache =
            (0xEB00u64 << 48) | (1u64 << 52) | (1u64 << 51) | (3u64 << 33) | (2u64 << 24) | PRED_PT;
        let sust_p_empty = (0xEB20u64 << 48) | (1u64 << 51) | (3u64 << 33) | PRED_PT;
        let sust_d_ba_bad =
            (0xEB20u64 << 48) | (1u64 << 52) | (1u64 << 51) | (1u64 << 23) | (3u64 << 33) | PRED_PT;
        let suatom_bad_sz = (0xEA00u64 << 48) | (2u64 << 51) | (3u64 << 33) | PRED_PT;
        let suatom_bad_clamp = (0xEA00u64 << 48) | (1u64 << 49) | (3u64 << 33) | PRED_PT;
        let suld_unresolved_bindless =
            (0xEB00u64 << 48) | (1u64 << 52) | (8u64 << 39) | (3u64 << 33) | PRED_PT;
        for bad in [
            suld_p_unaligned,
            suld_bad_cache,
            sust_p_empty,
            sust_d_ba_bad,
            suatom_bad_sz,
            suatom_bad_clamp,
            suld_unresolved_bindless,
        ] {
            assert!(translate_maxwell_to_spirv(&build_fs(&[bad, enc_exit()]), &cfg).is_err());
        }

        // Two formats on the same bound handle (R32ui and R8ui on slot 1) are two views of it.
        let suld_r32 = (0xEB00u64 << 48)
            | (1u64 << 52)
            | (1u64 << 51)
            | (1u64 << 36)
            | (3u64 << 33)
            | (4u64 << 20)
            | PRED_PT;
        let suld_r8 =
            (0xEB00u64 << 48) | (1u64 << 52) | (1u64 << 51) | (1u64 << 36) | (3u64 << 33) | PRED_PT;
        let shows_both = |first, second| {
            let stream = build_fs(&[first, second, enc_exit()]);
            let translated = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
            let views = translated.resources.storage_images.len();
            (views, has_decorate(&translated.spirv, 20))
        };
        assert_eq!(shows_both(suld_r32, suld_r8), (2, true));
        assert_eq!(shows_both(suld_r32, suld_r32), (1, false));
    }

    #[test]
    fn storage_image_collect_resources_cap_and_emit_guards() {
        // Exceeding MAX_STORAGE_IMAGES_PER_STAGE (32) fails closed in collect_resources.
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        prog.push_block(BlockId(0));
        let z = prog.emit(BlockId(0), Some(IrType::U32), Inst::ConstU32(0));
        for slot in 0u32..33u32 {
            prog.emit(
                BlockId(0),
                Some(IrType::Vec4F32),
                Inst::ImageRead {
                    handle: StorageImageHandle {
                        cbuf_binding: None,
                        cbuf_byte_offset: slot * 4,
                    },
                    dim: StorageImageDim::Dim2D,
                    format: StorageImageFormat::R32ui,
                    coords: [z, z, z],
                },
            );
        }
        prog.emit(BlockId(0), None, Inst::Return);
        assert!(collect_resources(&mut prog, &mut IrPassBudget::new(1024)).is_err());

        // Emit-time without-format read/write gating and F32Add rejection.
        let mut p_unknown_read = IrProgram::new(ShaderStage::Fragment);
        p_unknown_read.push_block(BlockId(0));
        let z = p_unknown_read.emit(BlockId(0), Some(IrType::U32), Inst::ConstU32(0));
        p_unknown_read.emit(
            BlockId(0),
            Some(IrType::Vec4F32),
            Inst::ImageRead {
                handle: StorageImageHandle {
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                },
                dim: StorageImageDim::Dim2D,
                format: StorageImageFormat::Unknown,
                coords: [z, z, z],
            },
        );
        p_unknown_read.emit(BlockId(0), None, Inst::Return);
        collect_resources(&mut p_unknown_read, &mut IrPassBudget::new(1024)).unwrap();
        let cfg_write_only = TranslateConfig {
            device_caps: DeviceCaps {
                supports_storage_image_write_without_format: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        assert!(
            emit_spirv_with_config(
                &p_unknown_read,
                &cfg_write_only.device_caps,
                &cfg_write_only
            )
            .is_err()
        );

        let mut p_f32_atom = IrProgram::new(ShaderStage::Fragment);
        p_f32_atom.push_block(BlockId(0));
        let z = p_f32_atom.emit(BlockId(0), Some(IrType::U32), Inst::ConstU32(0));
        p_f32_atom.emit(
            BlockId(0),
            Some(IrType::U32),
            Inst::ImageAtomicU32 {
                handle: StorageImageHandle {
                    cbuf_binding: None,
                    cbuf_byte_offset: 0,
                },
                dim: StorageImageDim::Dim2D,
                format: StorageImageFormat::R32ui,
                coords: [z, z, z],
                op: AtomicOp::F32Add,
                value: z,
            },
        );
        p_f32_atom.emit(BlockId(0), None, Inst::Return);
        collect_resources(&mut p_f32_atom, &mut IrPassBudget::new(1024)).unwrap();
        assert!(
            emit_spirv_with_config(
                &p_f32_atom,
                &DeviceCaps::default(),
                &TranslateConfig::default()
            )
            .is_err()
        );
    }

    fn has_decorate(words: &[u32], dec: u32) -> bool {
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            let op = (words[pos] & 0xFFFF) as u16;
            if op == 71 && wc >= 3 && words[pos.saturating_add(2)] == dec {
                return true;
            }
            pos = pos.saturating_add(wc.max(1));
        }
        false
    }

    fn has_opcode(words: &[u32], target_op: u16) -> bool {
        let mut pos = 5usize;
        while pos < words.len() {
            let wc = (words[pos] >> 16) as usize;
            if (words[pos] & 0xFFFF) as u16 == target_op {
                return true;
            }
            pos = pos.saturating_add(wc.max(1));
        }
        false
    }

    fn lower_stream(stream: &[u8], cfg: &TranslateConfig) -> Result<IrProgram, ShaderError> {
        use crate::frontend::maxwell::lower::lower_maxwell;
        let hdr = MaxwellHeader::parse(stream)?;
        let out = lower_maxwell(&hdr, &stream[80..], cfg)?;
        Ok(out.program)
    }

    #[test]
    fn w23b_suld_sust_suatom_exact_ir_and_spirv_decorations() {
        let mut read_only_cfg = TranslateConfig::default();
        read_only_cfg
            .device_caps
            .supports_storage_image_read_without_format = true;
        let mut write_only_cfg = TranslateConfig::default();
        write_only_cfg
            .device_caps
            .supports_storage_image_write_without_format = true;

        // SULD.D read-only: DEC_NON_WRITABLE(24) present, DEC_NON_READABLE(25) absent; cache=1 accepted.
        let suld_cache1 = (0xEB00u64 << 48)
            | (1u64 << 52)
            | (1u64 << 51)
            | (1u64 << 36)
            | (3u64 << 33)
            | (1u64 << 24)
            | (4u64 << 20)
            | PRED_PT;
        let read_only_res = translate_maxwell_to_spirv(
            &build_fs(&[suld_cache1, enc_exit()]),
            &TranslateConfig::default(),
        )
        .unwrap();
        assert!(has_decorate(&read_only_res.spirv, 24));
        assert!(!has_decorate(&read_only_res.spirv, 25));

        // SUST.D write-only: DEC_NON_READABLE(25) present, DEC_NON_WRITABLE(24) absent, OP_IMAGE_WRITE(99) emitted;
        // works with default caps (without_format=false); cache=1 accepted, cache=2 rejected, clamp!=0 rejected.
        let sust_cache1 = (0xEB20u64 << 48)
            | (1u64 << 52)
            | (1u64 << 51)
            | (1u64 << 36)
            | (3u64 << 33)
            | (1u64 << 24)
            | (4u64 << 20)
            | PRED_PT;
        let write_only_res = translate_maxwell_to_spirv(
            &build_fs(&[sust_cache1, enc_exit()]),
            &TranslateConfig::default(),
        )
        .unwrap();
        assert!(has_decorate(&write_only_res.spirv, 25));
        assert!(!has_decorate(&write_only_res.spirv, 24));
        assert!(has_opcode(&write_only_res.spirv, 99));
        let sust_cache2 = (sust_cache1 & !(3u64 << 24)) | (2u64 << 24);
        assert!(
            translate_maxwell_to_spirv(&build_fs(&[sust_cache2, enc_exit()]), &write_only_cfg)
                .is_err()
        );
        assert!(
            translate_maxwell_to_spirv(
                &build_fs(&[sust_cache1 | (1u64 << 49), enc_exit()]),
                &write_only_cfg
            )
            .is_err()
        );

        // SULD.P requires read_without_format (fails with write-only cap, succeeds with read-only cap),
        // and swizzle_mask=0x5 extracts ONLY components 0 and 2.
        let suld_p_05 = (0xEB00u64 << 48)
            | (1u64 << 51)
            | (1u64 << 36)
            | (3u64 << 33)
            | (0x5u64 << 20)
            | PRED_PT;
        assert!(
            translate_maxwell_to_spirv(&build_fs(&[suld_p_05, enc_exit()]), &write_only_cfg)
                .is_err()
        );
        let ir_suld_p = lower_stream(&build_fs(&[suld_p_05, enc_exit()]), &read_only_cfg).unwrap();
        let extracted: Vec<u8> = ir_suld_p
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::Vec4ExtractF32 { component, .. } => Some(component),
                _ => None,
            })
            .collect();
        assert_eq!(extracted, vec![0, 2]);

        // SUST.P requires write_without_format (fails with read-only cap, succeeds with write-only cap),
        // and swizzle_mask=0x5 populates lanes 0 and 2 from R0/R1 while lanes 1 and 3 stay ConstU32(0).
        let sust_p_05 = (0xEB20u64 << 48)
            | (1u64 << 51)
            | (1u64 << 36)
            | (3u64 << 33)
            | (0x5u64 << 20)
            | PRED_PT;
        assert!(
            translate_maxwell_to_spirv(&build_fs(&[sust_p_05, enc_exit()]), &read_only_cfg)
                .is_err()
        );
        let ir_sust_p = lower_stream(
            &build_fs(&[enc_mov32i(0, 11), enc_mov32i(1, 22), sust_p_05, enc_exit()]),
            &write_only_cfg,
        )
        .unwrap();
        let write_data = ir_sust_p
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.inst {
                Inst::ImageWrite { data, .. } => Some(data),
                _ => None,
            })
            .expect("ImageWrite");
        assert_ne!(write_data[0], write_data[1]);
        assert_ne!(write_data[2], write_data[1]);
        assert_eq!(write_data[1], write_data[3]);
    }

    #[test]
    fn w23b_suatom_ir_cas_detail_and_signed_bitcast() {
        // SUATOM exact IR: bound XOR on 2D + bindless on 2D.
        let suatom_xor_2d = (0xEA00u64 << 48)
            | (1u64 << 36)
            | (3u64 << 33)
            | (7u64 << 29)
            | (10u64 << 20)
            | PRED_PT;
        let default_cfg = TranslateConfig::default();
        let ir_atom = lower_stream(
            &build_fs(&[enc_mov32i(10, 5), suatom_xor_2d, enc_exit()]),
            &default_cfg,
        )
        .unwrap();
        let (op, dim, cbuf) = ir_atom
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.inst {
                Inst::ImageAtomicU32 {
                    op, dim, handle, ..
                } => Some((op, dim, handle.cbuf_binding)),
                _ => None,
            })
            .expect("ImageAtomicU32");
        assert_eq!(op, AtomicOp::Xor);
        assert_eq!(dim, StorageImageDim::Dim2D);
        assert_eq!(cbuf, None);

        let ldc_r8 =
            (0xEF90u64 << 48) | (4u64 << 48) | (0x20u64 << 20) | PRED_PT | (255u64 << 8) | 8;
        let suatom_bindless = (0xEA00u64 << 48)
            | (1u64 << 54)
            | (8u64 << 39)
            | (3u64 << 33)
            | (10u64 << 20)
            | PRED_PT;
        let ir_atom_bl = lower_stream(
            &build_fs(&[ldc_r8, enc_mov32i(10, 5), suatom_bindless, enc_exit()]),
            &default_cfg,
        )
        .unwrap();
        let bl_cbuf = ir_atom_bl
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.inst {
                Inst::ImageAtomicU32 { handle, .. } => Some(handle.cbuf_binding),
                _ => None,
            })
            .expect("bindless ImageAtomicU32");
        assert_eq!(bl_cbuf, Some(0));

        // SUATOM.CAS reports its specific UnsupportedFeature detail, and SUATOM.U32 vs SUATOM.S32
        // only bitcasts the atomic result back to u32 for S32 (kills emit_mem.rs:1294).
        let suatom_cas_err = lower_stream(
            &build_fs(&[(0xEA80u64 << 48) | PRED_PT, enc_exit()]),
            &default_cfg,
        )
        .unwrap_err();
        assert_eq!(
            suatom_cas_err,
            ShaderError::UnsupportedFeature {
                offset: 8,
                detail: "SUATOM.CAS not supported",
            }
        );
        let unsigned_atom =
            (0xEA00u64 << 48) | (1u64 << 36) | (3u64 << 33) | (10u64 << 20) | PRED_PT;
        let signed_atom = unsigned_atom | (1u64 << 51);
        let unsigned_spv = translate_maxwell_to_spirv(
            &build_fs(&[enc_mov32i(10, 5), unsigned_atom, enc_exit()]),
            &default_cfg,
        )
        .unwrap()
        .spirv;
        let signed_spv = translate_maxwell_to_spirv(
            &build_fs(&[enc_mov32i(10, 5), signed_atom, enc_exit()]),
            &default_cfg,
        )
        .unwrap()
        .spirv;
        let count_op = |words: &[u32], op_code: u16| -> usize {
            let mut n = 0usize;
            let mut pos = 5usize;
            while pos < words.len() {
                let wc = (words[pos] >> 16) as usize;
                if (words[pos] & 0xFFFF) as u16 == op_code {
                    n = n.saturating_add(1);
                }
                pos = pos.saturating_add(wc.max(1));
            }
            n
        };
        assert_eq!(
            count_op(&signed_spv, 124),
            count_op(&unsigned_spv, 124).saturating_add(2)
        );
    }

    #[test]
    fn w23b_clip_distance_index_and_ast_patch_lower_guards() {
        use crate::ir::AttrId;

        fn build_vs(insns: &[u64]) -> Vec<u8> {
            let mut out = MaxwellHeader::synthetic_vertex(&[], 0xF, &[]).to_vec();
            for chunk in insns.chunks(3) {
                out.extend_from_slice(&0u64.to_le_bytes());
                for j in 0..3 {
                    let w = chunk.get(j).copied().unwrap_or(0x50B0_0000_0000_0000);
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            out
        }

        let default_cfg = TranslateConfig::default();
        let clip_cfg = TranslateConfig {
            user_clip_enable: 0xFF,
            ..TranslateConfig::default()
        };
        // ClipDistance(1) at 0x2C4 verifies `(byte_offset - 0x2C0) / 4` (kills `/` -> `%`).
        let ast_clip1 = (0xEFF0u64 << 48) | (0x2C4u64 << 20) | PRED_PT | (255u64 << 8);
        let ir_vs = lower_stream(&build_vs(&[ast_clip1, enc_exit()]), &clip_cfg).unwrap();
        assert!(ir_vs.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
            matches!(
                i.inst,
                Inst::StoreAttr {
                    attr: AttrId::ClipDistance(1),
                    ..
                }
            )
        }));

        // VS ALD of ClipDistance(0)/Layer/ViewportIndex must fail directly in lower_maxwell.
        for attr_off in [0x2C0u64, 0x064u64, 0x068u64] {
            let ald_vs = (0xEFD8u64 << 48) | (attr_off << 20) | PRED_PT | (255u64 << 8);
            assert!(lower_stream(&build_vs(&[ald_vs, enc_exit()]), &default_cfg).is_err());
        }
        // PrimitiveId (0x060) is not yet modeled and must fail closed with UnsupportedFeature.
        let ast_prim_id = (0xEFF0u64 << 48) | (0x060u64 << 20) | PRED_PT | (255u64 << 8);
        assert!(matches!(
            lower_stream(&build_vs(&[ast_prim_id, enc_exit()]), &default_cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // AST patch=1 (bit 31, index_reg=RZ) AND AST indexed (index_reg=R1, patch=0) must fail.
        let ast_patch = ast_clip1 | (1u64 << 31);
        let ast_indexed = (0xEFF0u64 << 48) | (0x2C0u64 << 20) | PRED_PT | (1u64 << 8);
        assert!(lower_stream(&build_vs(&[ast_patch, enc_exit()]), &default_cfg).is_err());
        assert!(lower_stream(&build_vs(&[ast_indexed, enc_exit()]), &default_cfg).is_err());
    }

    #[test]
    fn sured_add_with_bit27_set_produces_iadd() {
        // SURED.D.2D.U32.IGN with op=0 (ADD) at bits [26:24] and bit 27 set.
        // Bound surface (bit 51 = 1), handle word at bits [50:36] = 0, dim=2D (1 << 33).
        let sured_add_bit27 =
            (0xEB40u64 << 48) | (1u64 << 51) | (1u64 << 33) | (1u64 << 27) | PRED_PT | (1u64 << 8);
        let ir = lower_stream(
            &build_fs(&[sured_add_bit27, enc_exit()]),
            &TranslateConfig::default(),
        )
        .unwrap();
        assert!(ir.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
            matches!(
                i.inst,
                Inst::ImageAtomicU32 {
                    op: AtomicOp::IAdd,
                    ..
                }
            )
        }));

        // SURED with op=7 (XOR) at bits [26:24] must decode as AtomicOp::Xor (kills >> -> <<).
        let sured_xor = sured_add_bit27 | (7u64 << 24);
        let ir_xor = lower_stream(
            &build_fs(&[sured_xor, enc_exit()]),
            &TranslateConfig::default(),
        )
        .unwrap();
        assert!(ir_xor.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
            matches!(
                i.inst,
                Inst::ImageAtomicU32 {
                    op: AtomicOp::Xor,
                    ..
                }
            )
        }));
    }
}
