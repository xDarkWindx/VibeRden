//! Ampere `SM_86`/`SM_87` texture (`TEX`, `TLD`, `TLD4`, `TXD`, `TXQ`, `TMML`) and storage image
//! (`SULD`, `SUST`, `SUATOM`) lowering, including `UR`-sourced bindless handles and banks `0..32`.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/ampere/ops_texture.cpp`.

use crate::contract::{MAX_UBOS_PER_STAGE, ShaderError};
use crate::frontend::ampere::decode::{AmpereInsn, REG_RZ, UREG_URZ};
use crate::frontend::ampere::lower::AmpereLowerCtx;
use crate::ir::{
    AtomicOp, Inst, IrType, StorageImageDim, StorageImageFormat, StorageImageHandle, TexLodMode,
    TexTarget, ValueId,
};

fn decode_tex_dim(code: u32, offset: u32) -> Result<(TexTarget, usize), ShaderError> {
    match code {
        0 => Ok((TexTarget::Color1D, 1)),
        1 => Ok((TexTarget::Color2D, 2)),
        2 => Ok((TexTarget::Color3D, 3)),
        3 => Ok((TexTarget::ColorCube, 3)),
        4 => Ok((TexTarget::ColorArray1D, 2)),
        5 => Ok((TexTarget::ColorArray2D, 3)),
        7 => Ok((TexTarget::ColorArrayCube, 4)),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "Ampere unsupported texture dimensionality",
        }),
    }
}

fn decode_surface_dim(code: u32, offset: u32) -> Result<(StorageImageDim, usize), ShaderError> {
    match code {
        0 => Ok((StorageImageDim::Dim1D, 1)),
        1 => Ok((StorageImageDim::Buffer1D, 1)),
        2 => Ok((StorageImageDim::Array1D, 2)),
        3 => Ok((StorageImageDim::Dim2D, 2)),
        4 => Ok((StorageImageDim::Array2D, 3)),
        5 => Ok((StorageImageDim::Dim3D, 3)),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "Ampere unsupported surface dimensionality",
        }),
    }
}

fn decode_surface_atomic_op(code: u32, signed: bool, offset: u32) -> Result<AtomicOp, ShaderError> {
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
            detail: "Ampere unsupported SUATOM operation",
        }),
    }
}

impl AmpereLowerCtx<'_> {
    fn read_array_layer_f32(&mut self, reg: u8) -> ValueId {
        let raw = self.read_u32(reg);
        let zero = self.const_u32(0);
        let c16 = self.const_u32(16);
        let layer_u = self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: raw,
                offset: zero,
                count: c16,
                signed: false,
            },
        );
        self.emit(Some(IrType::F32), Inst::ConvertUToF(layer_u))
    }

    fn read_array_layer_u32(&mut self, reg: u8) -> ValueId {
        let raw = self.read_u32(reg);
        let zero = self.const_u32(0);
        let c16 = self.const_u32(16);
        self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: raw,
                offset: zero,
                count: c16,
                signed: false,
            },
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared texture channel unpacker across TEX/TLD/TLD4/TXD"
    )]
    fn write_tex_results(
        &mut self,
        dest: u8,
        dest_b: u8,
        mask: u32,
        half: bool,
        depth_compare: bool,
        sample: ValueId,
        guard: Option<ValueId>,
    ) {
        let mut values = [None; 4];
        for (value, comp) in values.iter_mut().zip(0..4u8) {
            if (mask >> comp) & 1 == 0 {
                continue;
            }
            *value = Some(if depth_compare {
                if comp < 3 {
                    sample
                } else {
                    self.const_f32(1.0f32.to_bits())
                }
            } else {
                self.emit(
                    Some(IrType::F32),
                    Inst::Vec4ExtractF32 {
                        vec: sample,
                        component: comp,
                    },
                )
            });
        }
        self.write_tex_values(dest, dest_b, half, values, guard);
    }

    /// Writes the components that the mask kept (`None` for the others) without gaps: one per
    /// register, in `(dest, dest+1)` and `(dest_b, dest_b+1)`, or as `.F16` (`half`) two per
    /// register, in `dest` and `dest_b`. `RZ` discards what would go there.
    fn write_tex_values(
        &mut self,
        dest: u8,
        dest_b: u8,
        half: bool,
        values: [Option<ValueId>; 4],
        guard: Option<ValueId>,
    ) {
        let mut kept = values.into_iter().flatten();
        for register in [dest, dest_b] {
            let Some(first) = kept.next() else {
                return;
            };
            let second = kept.next();
            if register == REG_RZ {
                continue;
            }
            if half {
                let second = second.unwrap_or_else(|| self.const_f32(0.0f32.to_bits()));
                let packed = self.emit(Some(IrType::U32), Inst::PackHalf2x16(first, second));
                self.write_u32(register, packed, guard);
                continue;
            }
            self.write_f32(register, first, guard);
            if let Some(second) = second {
                self.write_f32(register.saturating_add(1), second, guard);
            }
        }
    }

    /// Unpacks the signed 4-bit texel offsets of `TEX`/`TLD`, one per spatial axis: x in `[3:0]`,
    /// y in `[7:4]`, z in `[11:8]`.
    fn packed_texel_offset(
        &mut self,
        reg: u8,
        target: TexTarget,
        insn_offset: u32,
    ) -> Result<[Option<ValueId>; 3], ShaderError> {
        if matches!(target, TexTarget::ColorCube | TexTarget::ColorArrayCube) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn_offset,
                detail: "Ampere texel offset is illegal on cube textures",
            });
        }
        let packed = self.read_u32(reg);
        let count = self.const_u32(4);
        let mut out = [None; 3];
        let axes = usize::from(target.spatial_dims());
        for (slot, first_bit) in out.iter_mut().zip([0, 4, 8]).take(axes) {
            let first_bit = self.const_u32(first_bit);
            *slot = Some(self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: packed,
                    offset: first_bit,
                    count,
                    signed: true,
                },
            ));
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "TEX decodes bound/bindless-UR/bindless-GPR handles, all 7 targets, LOD modes, dref, and aoffi"
    )]
    pub(super) fn lower_tex(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let bindless_ur = insn.op12() == 0xF60;
        let bindless_gpr = insn.op12() == 0x361;
        let dest = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src_a = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let src_b = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let scalar = insn.bits(60, 1) != 0;
        let (target, coord_count) = decode_tex_dim(insn.bits(61, 3), insn.offset)?;
        let dest_b = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let mask = insn.bits(72, 4);
        let texel_offset = insn.bits(76, 1) != 0;
        let depth_compare = insn.bits(78, 1) != 0;
        let half = insn.bits(79, 1) != 0;
        let lod_mode_code = insn.bits(87, 3);
        if mask == 0 || lod_mode_code > 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere TEX invalid channel mask or LOD mode",
            });
        }

        let has_lod_reg = matches!(lod_mode_code, 2 | 3);
        let count = coord_count
            .saturating_add(usize::from(has_lod_reg))
            .saturating_add(usize::from(depth_compare));
        let mut regs = [REG_RZ; 8];

        // One operand list for every form: the coordinates (array index first), the GPR handle, the
        // LOD or bias, the texel offset and the depth reference. Scalar packs up to four of them as
        // halves of A and B (1+1, 2+1, 2+2); otherwise the coordinates are consecutive from A and
        // the rest from B (Vibeden `LowerBindlessSampleGeneral`, general 0xb60 path). FE
        // fs_846d8b433d35323d @0xc7d0 (scalar cube): x,y = R34,R35, z = R32, handle R33; @0xc7e0
        // (vector, LOD): coordinates R28..R30, handle R36 = B, LOD R37; @0x9b20 (scalar 2D,
        // offset): x,y = R28,R29, handle R30 = B, offset R31.
        let total = count
            .saturating_add(usize::from(bindless_gpr))
            .saturating_add(usize::from(texel_offset));
        let mut list = [REG_RZ; 10];
        for (k, slot) in list.iter_mut().take(total).enumerate() {
            let k_u8 = u8::try_from(k).unwrap_or(u8::MAX);
            *slot = if scalar && total <= 4 {
                match (total, k) {
                    (_, 0) => src_a,
                    (3 | 4, 1) => src_a.saturating_add(1),
                    (2, _) => src_b,
                    _ => src_b.saturating_add(k_u8.saturating_sub(2)),
                }
            } else if k < coord_count {
                src_a.saturating_add(k_u8)
            } else {
                let coord_u8 = u8::try_from(coord_count).unwrap_or(u8::MAX);
                src_b.saturating_add(k_u8.saturating_sub(coord_u8))
            };
        }
        let at = |i: usize| list.get(i).copied().unwrap_or(REG_RZ);
        for (k, slot) in regs.iter_mut().take(coord_count).enumerate() {
            *slot = at(k);
        }
        let mut pos = coord_count;
        let gpr_handle = if bindless_gpr { at(pos) } else { REG_RZ };
        pos = pos.saturating_add(usize::from(bindless_gpr));
        let mut next_reg = coord_count;
        if has_lod_reg {
            if let Some(slot) = regs.get_mut(next_reg) {
                *slot = at(pos);
            }
            next_reg = next_reg.saturating_add(1);
            pos = pos.saturating_add(1);
        }
        let offset_reg = at(pos);
        pos = pos.saturating_add(usize::from(texel_offset));
        if depth_compare && let Some(slot) = regs.get_mut(next_reg) {
            *slot = at(pos);
        }

        let mut heap_handle = None;
        let (cbuf_binding, cbuf_byte_offset) = if bindless_ur {
            let ur = u8::try_from(insn.bits(40, 6)).unwrap_or(UREG_URZ);
            let orig = self.ureg_origin(ur);
            let val = self.read_ur(ur);
            let (bank, off, heap) = self.resolve_tex_handle(val, orig, insn.offset)?;
            heap_handle = heap;
            (Some(bank), off)
        } else if bindless_gpr {
            let orig = self.reg_origin(gpr_handle);
            let val = self.read_u32(gpr_handle);
            let (bank, off, heap) = self.resolve_tex_handle(val, orig, insn.offset)?;
            heap_handle = heap;
            (Some(bank), off)
        } else {
            let off = insn.bits(40, 14).saturating_mul(4);
            let bank = insn.bits(54, 5);
            if bank >= MAX_UBOS_PER_STAGE {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TEX descriptor bank >= 32",
                });
            }
            (Some(bank), off)
        };

        let reg_at = |i: usize| regs.get(i).copied().unwrap_or(REG_RZ);
        let mut next = 0usize;
        let coords: [Option<ValueId>; 4] = match target {
            TexTarget::Color1D => {
                let x = self.read_f32(reg_at(next));
                next = next.saturating_add(1);
                [Some(x), None, None, None]
            }
            TexTarget::ColorArray1D => {
                let layer = self.read_array_layer_f32(reg_at(next));
                let x = self.read_f32(reg_at(next.saturating_add(1)));
                next = next.saturating_add(2);
                [Some(x), Some(layer), None, None]
            }
            TexTarget::Color2D => {
                let x = self.read_f32(reg_at(next));
                let y = self.read_f32(reg_at(next.saturating_add(1)));
                next = next.saturating_add(2);
                [Some(x), Some(y), None, None]
            }
            TexTarget::ColorArray2D => {
                let layer = self.read_array_layer_f32(reg_at(next));
                let x = self.read_f32(reg_at(next.saturating_add(1)));
                let y = self.read_f32(reg_at(next.saturating_add(2)));
                next = next.saturating_add(3);
                [Some(x), Some(y), Some(layer), None]
            }
            TexTarget::Color3D | TexTarget::ColorCube => {
                let x = self.read_f32(reg_at(next));
                let y = self.read_f32(reg_at(next.saturating_add(1)));
                let z = self.read_f32(reg_at(next.saturating_add(2)));
                next = next.saturating_add(3);
                [Some(x), Some(y), Some(z), None]
            }
            TexTarget::ColorArrayCube => {
                let layer = self.read_array_layer_f32(reg_at(next));
                let x = self.read_f32(reg_at(next.saturating_add(1)));
                let y = self.read_f32(reg_at(next.saturating_add(2)));
                let z = self.read_f32(reg_at(next.saturating_add(3)));
                next = next.saturating_add(4);
                [Some(x), Some(y), Some(z), Some(layer)]
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TEX unsupported target",
                });
            }
        };

        let lod = match lod_mode_code {
            0 => TexLodMode::Implicit,
            1 => TexLodMode::ExplicitLod(self.const_f32(0.0f32.to_bits())),
            2 => {
                let v = self.read_f32(reg_at(next));
                next = next.saturating_add(1);
                TexLodMode::Bias(v)
            }
            _ => {
                let v = self.read_f32(reg_at(next));
                next = next.saturating_add(1);
                TexLodMode::ExplicitLod(v)
            }
        };
        let dref = if depth_compare {
            Some(self.read_f32(reg_at(next)))
        } else {
            None
        };
        let offset = if texel_offset {
            self.packed_texel_offset(offset_reg, target, insn.offset)?
        } else {
            [None, None, None]
        };

        let res_ty = if depth_compare {
            IrType::F32
        } else {
            IrType::Vec4F32
        };
        let sample = self.emit(
            Some(res_ty),
            Inst::SampleTex {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                lod,
                dref,
                offset,
            },
        );
        self.write_tex_results(dest, dest_b, mask, half, depth_compare, sample, guard);
        Ok(())
    }

    pub(super) fn lower_tld(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let bindless = insn.op12() == 0xF66;
        let dest = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src_a = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let src_b = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let (target, coord_count) = decode_tex_dim(insn.bits(61, 3), insn.offset)?;
        let dest_b = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let mask = insn.bits(72, 4);
        let texel_offset = insn.bits(76, 1) != 0;
        let half = insn.bits(79, 1) != 0;
        let lod_mode = insn.bits(87, 3);
        if mask == 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere TLD empty channel mask",
            });
        }
        if texel_offset && target != TexTarget::Color2D {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere TLD.AOFFI only supported on 2D textures",
            });
        }
        let mut heap_handle = None;
        let (cbuf_binding, cbuf_byte_offset) = if bindless {
            let ur = u8::try_from(insn.bits(40, 6)).unwrap_or(UREG_URZ);
            let orig = self.ureg_origin(ur);
            let val = self.read_ur(ur);
            let (bank, off, heap) = self.resolve_tex_handle(val, orig, insn.offset)?;
            heap_handle = heap;
            (Some(bank), off)
        } else {
            let off = insn.bits(40, 14).saturating_mul(4);
            let bank = insn.bits(54, 5);
            if bank >= MAX_UBOS_PER_STAGE {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TLD descriptor bank >= 32",
                });
            }
            (Some(bank), off)
        };

        let has_lod = lod_mode == 3;
        let count = coord_count.saturating_add(usize::from(has_lod));
        let mut regs = [REG_RZ; 8];
        let mut offset_reg = src_b;
        if texel_offset {
            // 2D AOFFI layout (`Vibeden/lowering/texture_fetch.h:216-231`): coordinates in
            // `src_a..src_a+1`, optional level in `src_b`, packed 4-bit signed offset next.
            regs[0] = src_a;
            regs[1] = src_a.saturating_add(1);
            if has_lod {
                regs[2] = src_b;
                offset_reg = src_b.saturating_add(1);
            }
        } else {
            for (k, slot) in regs.iter_mut().take(count).enumerate() {
                let k_u8 = u8::try_from(k).unwrap_or(0);
                *slot = if count <= 2 {
                    if k == 0 { src_a } else { src_b }
                } else if k < 2 {
                    src_a.saturating_add(k_u8)
                } else {
                    src_b.saturating_add(k_u8.saturating_sub(2))
                };
            }
        }
        let reg_at = |i: usize| regs.get(i).copied().unwrap_or(REG_RZ);
        let mut next = 0usize;
        let coords: [Option<ValueId>; 4] = match target {
            TexTarget::Color1D => {
                let x = self.read_u32(reg_at(next));
                next = next.saturating_add(1);
                [Some(x), None, None, None]
            }
            TexTarget::ColorArray1D => {
                let layer = self.read_array_layer_u32(reg_at(next));
                let x = self.read_u32(reg_at(next.saturating_add(1)));
                next = next.saturating_add(2);
                [Some(x), Some(layer), None, None]
            }
            TexTarget::Color2D => {
                let x = self.read_u32(reg_at(next));
                let y = self.read_u32(reg_at(next.saturating_add(1)));
                next = next.saturating_add(2);
                [Some(x), Some(y), None, None]
            }
            TexTarget::ColorArray2D => {
                let layer = self.read_array_layer_u32(reg_at(next));
                let x = self.read_u32(reg_at(next.saturating_add(1)));
                let y = self.read_u32(reg_at(next.saturating_add(2)));
                next = next.saturating_add(3);
                [Some(x), Some(y), Some(layer), None]
            }
            TexTarget::Color3D => {
                let x = self.read_u32(reg_at(next));
                let y = self.read_u32(reg_at(next.saturating_add(1)));
                let z = self.read_u32(reg_at(next.saturating_add(2)));
                next = next.saturating_add(3);
                [Some(x), Some(y), Some(z), None]
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TLD unsupported target",
                });
            }
        };
        let lod = if has_lod {
            self.read_u32(reg_at(next))
        } else {
            self.const_u32(0)
        };
        let offset = if texel_offset {
            self.packed_texel_offset(offset_reg, target, insn.offset)?
        } else {
            [None, None, None]
        };
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                lod,
                sample_index: None,
                offset,
            },
        );
        self.write_tex_results(dest, dest_b, mask, half, false, sample, guard);
        Ok(())
    }

    /// Signed 6-bit x and y texel offsets of a gather, in bytes `first_byte` and `first_byte + 1`.
    fn gather_offset(&mut self, packed: ValueId, first_byte: u32) -> [Option<ValueId>; 3] {
        let count = self.const_u32(6);
        let mut axis = |byte: u32| {
            let offset = self.const_u32(byte.saturating_mul(8));
            Some(self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: packed,
                    offset,
                    count,
                    signed: true,
                },
            ))
        };
        [axis(first_byte), axis(first_byte.saturating_add(1)), None]
    }

    /// The four texel offsets of `TLD4.PTP`: signed 6-bit x and y in the bytes of two registers.
    /// `None` when they are only known at run time.
    fn constant_ptp_offsets(
        &mut self,
        words: [u8; 2],
        target: TexTarget,
        insn_offset: u32,
    ) -> Result<Option<[[i32; 2]; 4]>, ShaderError> {
        if matches!(target, TexTarget::ColorCube | TexTarget::ColorArrayCube) {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn_offset,
                detail: "Ampere texel offset is illegal on cube textures",
            });
        }
        let mut offsets = [[0i32; 2]; 4];
        for (pair, reg) in offsets.chunks_mut(2).zip(words) {
            let value = self.read_u32(reg);
            let Some(Inst::ConstU32(packed)) = self.program.get_inst(value).map(|n| &n.inst) else {
                return Ok(None);
            };
            let bytes = packed
                .to_le_bytes()
                .map(|b| i32::from(b.cast_signed() << 2 >> 2));
            for (texel, xy) in pair.iter_mut().zip(bytes.as_chunks::<2>().0) {
                texel.copy_from_slice(xy);
            }
        }
        Ok(Some(offsets))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "decodes the operands of every TLD4 form in register order"
    )]
    pub(super) fn lower_tld4(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let bindless = insn.op12() == 0xF63;
        let dest = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let src_a = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let src_b = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let (target, coord_count) = decode_tex_dim(insn.bits(61, 3), insn.offset)?;
        let dest_b = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let mask = insn.bits(72, 4);
        let offset_mode = insn.bits(76, 2);
        let depth_compare = insn.bits(78, 1) != 0;
        let half = insn.bits(79, 1) != 0;
        let component = u8::try_from(insn.bits(87, 2)).unwrap_or(0);
        if mask == 0 || offset_mode > 2 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere TLD4 unsupported mask or offset mode",
            });
        }
        let mut heap_handle = None;
        let (cbuf_binding, cbuf_byte_offset) = if bindless {
            let ur = u8::try_from(insn.bits(40, 6)).unwrap_or(UREG_URZ);
            let orig = self.ureg_origin(ur);
            let val = self.read_ur(ur);
            let (bank, off, heap) = self.resolve_tex_handle(val, orig, insn.offset)?;
            heap_handle = heap;
            (Some(bank), off)
        } else {
            let off = insn.bits(40, 14).saturating_mul(4);
            let bank = insn.bits(54, 5);
            if bank >= MAX_UBOS_PER_STAGE {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TLD4 descriptor bank >= 32",
                });
            }
            (Some(bank), off)
        };

        let count = coord_count
            // One register for a shared offset, two for one offset per gathered texel (PTP).
            .saturating_add(usize::try_from(offset_mode).unwrap_or(0))
            .saturating_add(usize::from(depth_compare));
        let mut regs = [REG_RZ; 8];
        for (k, slot) in regs.iter_mut().take(count).enumerate() {
            let k_u8 = u8::try_from(k).unwrap_or(0);
            *slot = if count <= 2 {
                if k == 0 { src_a } else { src_b }
            } else if k < 2 {
                src_a.saturating_add(k_u8)
            } else {
                src_b.saturating_add(k_u8.saturating_sub(2))
            };
        }
        let reg_at = |i: usize| regs.get(i).copied().unwrap_or(REG_RZ);
        let mut next = 0usize;
        let coords: [Option<ValueId>; 4] = match target {
            TexTarget::Color2D => {
                let x = self.read_f32(reg_at(next));
                let y = self.read_f32(reg_at(next.saturating_add(1)));
                next = next.saturating_add(2);
                [Some(x), Some(y), None, None]
            }
            TexTarget::ColorArray2D => {
                let layer = self.read_array_layer_f32(reg_at(next));
                let x = self.read_f32(reg_at(next.saturating_add(1)));
                let y = self.read_f32(reg_at(next.saturating_add(2)));
                next = next.saturating_add(3);
                [Some(x), Some(y), Some(layer), None]
            }
            TexTarget::ColorCube => {
                let x = self.read_f32(reg_at(next));
                let y = self.read_f32(reg_at(next.saturating_add(1)));
                let z = self.read_f32(reg_at(next.saturating_add(2)));
                next = next.saturating_add(3);
                [Some(x), Some(y), Some(z), None]
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TLD4 unsupported target",
                });
            }
        };
        let mut runtime_offsets = None;
        let texel_offsets = if offset_mode == 2 {
            let words = [reg_at(next), reg_at(next.saturating_add(1))];
            next = next.saturating_add(2);
            let constant = self.constant_ptp_offsets(words, target, insn.offset)?;
            if constant.is_none() {
                runtime_offsets = Some(words);
            }
            constant
        } else {
            None
        };
        let offset = if offset_mode == 1 {
            let packed = self.read_u32(reg_at(next));
            next = next.saturating_add(1);
            self.gather_offset(packed, 0)
        } else {
            [None, None, None]
        };
        let dref = if depth_compare {
            Some(self.read_f32(reg_at(next)))
        } else {
            None
        };
        if let Some(words) = runtime_offsets {
            // `ConstOffsets` needs constants. Each of its four results is the (i0, j0) texel, the
            // last component, of a gather with that one offset.
            let mut texels = [None; 4];
            for (texel, component_index) in texels.iter_mut().zip(0u8..) {
                if mask >> component_index & 1 == 0 {
                    continue;
                }
                let [low, high] = words;
                let word = if component_index < 2 { low } else { high };
                let packed = self.read_u32(word);
                let offset = self.gather_offset(packed, u32::from(component_index % 2) * 2);
                let sample = self.emit(
                    Some(IrType::Vec4F32),
                    Inst::GatherTex {
                        cbuf_binding,
                        cbuf_byte_offset,
                        heap_handle,
                        target,
                        coords,
                        component,
                        dref,
                        offset,
                    },
                );
                *texel = Some(self.emit(
                    Some(IrType::F32),
                    Inst::Vec4ExtractF32 {
                        vec: sample,
                        component: 3,
                    },
                ));
            }
            self.write_tex_values(dest, dest_b, half, texels, guard);
            return Ok(());
        }
        let gather = if let Some(ptp_offsets) = texel_offsets {
            Inst::GatherTexPtp {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                component,
                dref,
                ptp_offsets,
            }
        } else {
            Inst::GatherTex {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                component,
                dref,
                offset,
            }
        };
        let sample = self.emit(Some(IrType::Vec4F32), gather);
        self.write_tex_results(dest, dest_b, mask, half, false, sample, guard);
        Ok(())
    }

    pub(super) fn lower_txd(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dest = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let coord_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let deriv_reg = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let cbuf_byte_offset = insn.bits(40, 14).saturating_mul(4);
        let bank = insn.bits(54, 5);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere TXD descriptor bank >= 32",
            });
        }
        let (target, _) = decode_tex_dim(insn.bits(61, 3), insn.offset)?;
        let dest_b = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let mask = insn.bits(72, 4);
        let half = insn.bits(79, 1) != 0;
        let coords = match target {
            TexTarget::Color2D => [
                Some(self.read_f32(coord_reg)),
                Some(self.read_f32(coord_reg.saturating_add(1))),
                None,
                None,
            ],
            TexTarget::ColorArray2D => [
                Some(self.read_f32(coord_reg)),
                Some(self.read_f32(coord_reg.saturating_add(1))),
                Some(self.read_array_layer_f32(coord_reg.saturating_add(2))),
                None,
            ],
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TXD unsupported target",
                });
            }
        };
        let ddx = [
            Some(self.read_f32(deriv_reg)),
            Some(self.read_f32(deriv_reg.saturating_add(1))),
            None,
        ];
        let ddy = [
            Some(self.read_f32(deriv_reg.saturating_add(2))),
            Some(self.read_f32(deriv_reg.saturating_add(3))),
            None,
        ];
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::SampleTexGrad {
                cbuf_binding: Some(bank),
                cbuf_byte_offset,
                heap_handle: None,
                target,
                coords,
                ddx,
                ddy,
                offset: [None, None, None],
            },
        );
        self.write_tex_results(dest, dest_b, mask, half, false, sample, guard);
        Ok(())
    }

    pub(super) fn lower_txq(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let bindless = insn.op12() == 0x370;
        let dest = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let dest_b = u8::try_from(insn.bits(64, 8)).unwrap_or(REG_RZ);
        let src_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);

        let mut heap_handle = None;
        let (bank, cbuf_byte_offset, lod_reg) = if bindless {
            let handle = self.read_u32(src_reg);
            let origin = self.reg_origin(src_reg);
            let (b, off, heap) = self.resolve_tex_handle(handle, origin, insn.offset)?;
            heap_handle = heap;
            (b, off, src_reg.saturating_add(1))
        } else {
            let off = insn.bits(40, 14).saturating_mul(4);
            let b = insn.bits(54, 5);
            if b >= MAX_UBOS_PER_STAGE {
                return Err(ShaderError::UnsupportedFeature {
                    offset: insn.offset,
                    detail: "Ampere TXQ descriptor bank >= 32",
                });
            }
            (b, off, src_reg)
        };

        let mask = insn.bits(72, 4);
        let lod = self.read_u32(lod_reg);
        let mut stored = 0u8;
        for elem in 0..4u8 {
            if ((mask >> elem) & 1) == 0 {
                continue;
            }
            let val = if elem == 3 {
                self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dLevels {
                        cbuf_binding: Some(bank),
                        cbuf_byte_offset,
                        heap_handle,
                    },
                )
            } else {
                self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dSize {
                        cbuf_binding: Some(bank),
                        cbuf_byte_offset,
                        heap_handle,
                        lod,
                        component: elem,
                    },
                )
            };
            let target_reg = if dest_b != REG_RZ && stored >= 2 {
                dest_b.saturating_add(stored.saturating_sub(2))
            } else {
                dest.saturating_add(stored)
            };
            if target_reg < REG_RZ {
                self.write_u32(target_reg, val, guard);
            }
            stored = stored.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_tmml(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dest = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let coord_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let cbuf_byte_offset = insn.bits(40, 14).saturating_mul(4);
        let bank = insn.bits(54, 5);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere TMML descriptor bank >= 32",
            });
        }
        let (target, _) = decode_tex_dim(insn.bits(61, 3), insn.offset)?;
        let mask = insn.bits(72, 4);
        let coords = match target {
            TexTarget::Color1D => [Some(self.read_f32(coord_reg)), None, None, None],
            TexTarget::ColorArray1D => [
                Some(self.read_f32(coord_reg.saturating_add(1))),
                None,
                None,
                None,
            ],
            TexTarget::Color2D => [
                Some(self.read_f32(coord_reg)),
                Some(self.read_f32(coord_reg.saturating_add(1))),
                None,
                None,
            ],
            TexTarget::ColorArray2D => [
                Some(self.read_f32(coord_reg.saturating_add(1))),
                Some(self.read_f32(coord_reg.saturating_add(2))),
                None,
                None,
            ],
            TexTarget::Color3D | TexTarget::ColorCube => [
                Some(self.read_f32(coord_reg)),
                Some(self.read_f32(coord_reg.saturating_add(1))),
                Some(self.read_f32(coord_reg.saturating_add(2))),
                None,
            ],
            _ => [
                Some(self.read_f32(coord_reg.saturating_add(1))),
                Some(self.read_f32(coord_reg.saturating_add(2))),
                Some(self.read_f32(coord_reg.saturating_add(3))),
                None,
            ],
        };
        let lod_vec = self.emit(
            Some(IrType::Vec4F32),
            Inst::QueryTexLod {
                cbuf_binding: Some(bank),
                cbuf_byte_offset,
                heap_handle: None,
                target,
                coords,
            },
        );
        let scale256 = self.const_f32(256.0f32.to_bits());
        let m16 = self.const_u32(0xFFFF);
        let mut stored = 0u8;
        for elem in 0..2u8 {
            if ((mask >> elem) & 1) == 0 {
                continue;
            }
            let level = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: lod_vec,
                    component: elem ^ 1,
                },
            );
            let scaled = self.emit(Some(IrType::F32), Inst::FMul(level, scale256));
            let fixed = if elem == 0 {
                self.emit(Some(IrType::U32), Inst::ConvertFToS(scaled))
            } else {
                self.emit(Some(IrType::U32), Inst::ConvertFToU(scaled))
            };
            let masked = self.emit(Some(IrType::U32), Inst::BitAnd(fixed, m16));
            let target_reg = dest.saturating_add(stored);
            if target_reg < REG_RZ {
                self.write_u32(target_reg, masked, guard);
            }
            stored = stored.saturating_add(1);
        }
        Ok(())
    }

    fn read_surface_coords(&mut self, dim: StorageImageDim, coord_reg: u8) -> [ValueId; 3] {
        let zero = self.const_u32(0);
        match dim {
            StorageImageDim::Dim1D | StorageImageDim::Buffer1D => {
                [self.read_u32(coord_reg), zero, zero]
            }
            StorageImageDim::Array1D => [
                self.read_u32(coord_reg),
                self.read_array_layer_u32(coord_reg.saturating_add(1)),
                zero,
            ],
            StorageImageDim::Dim2D => [
                self.read_u32(coord_reg),
                self.read_u32(coord_reg.saturating_add(1)),
                zero,
            ],
            StorageImageDim::Array2D => [
                self.read_u32(coord_reg),
                self.read_u32(coord_reg.saturating_add(1)),
                self.read_array_layer_u32(coord_reg.saturating_add(2)),
            ],
            StorageImageDim::Dim3D => [
                self.read_u32(coord_reg),
                self.read_u32(coord_reg.saturating_add(1)),
                self.read_u32(coord_reg.saturating_add(2)),
            ],
        }
    }

    pub(super) fn lower_suld(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let dest = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
        let coord_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let cbuf_byte_offset = insn.bits(40, 14).saturating_mul(4);
        let bank = insn.bits(54, 5);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere SULD descriptor bank >= 32",
            });
        }
        let (dim, _) = decode_surface_dim(insn.bits(61, 3), insn.offset)?;
        let mask = insn.bits(72, 4);
        let coords = self.read_surface_coords(dim, coord_reg);
        let format = if self
            .config
            .device_caps
            .supports_storage_image_read_without_format
        {
            StorageImageFormat::Unknown
        } else {
            StorageImageFormat::Rgba32f
        };
        let vec = self.emit(
            Some(IrType::Vec4F32),
            Inst::ImageRead {
                handle: StorageImageHandle {
                    cbuf_binding: Some(bank),
                    cbuf_byte_offset,
                },
                dim,
                format,
                coords,
            },
        );
        let mut stored = 0u8;
        for comp in 0..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let f = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec,
                    component: comp,
                },
            );
            let target_reg = dest.saturating_add(stored);
            if target_reg < REG_RZ {
                self.write_f32(target_reg, f, guard);
            }
            stored = stored.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_sust(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        let coord_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data_reg = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let cbuf_byte_offset = insn.bits(40, 14).saturating_mul(4);
        let bank = insn.bits(54, 5);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere SUST descriptor bank >= 32",
            });
        }
        let (dim, _) = decode_surface_dim(insn.bits(61, 3), insn.offset)?;
        let mask = insn.bits(72, 4);
        let count = mask.count_ones();
        let coords = self.read_surface_coords(dim, coord_reg);
        let zero = self.const_u32(0);
        let mut data = [zero; 4];
        for (k, slot) in data.iter_mut().enumerate() {
            if u32::try_from(k).unwrap_or(4) < count {
                let r = data_reg.saturating_add(u8::try_from(k).unwrap_or(0));
                *slot = self.read_u32(r);
            }
        }
        let format = if self
            .config
            .device_caps
            .supports_storage_image_write_without_format
        {
            StorageImageFormat::Unknown
        } else {
            StorageImageFormat::Rgba32f
        };
        let handle = StorageImageHandle {
            cbuf_binding: Some(bank),
            cbuf_byte_offset,
        };
        self.emit_predicated_side_effect(guard, |c| {
            c.emit(
                None,
                Inst::ImageWrite {
                    handle,
                    dim,
                    format,
                    coords,
                    data,
                },
            );
        });
        Ok(())
    }

    pub(super) fn lower_suatom(
        &mut self,
        insn: &AmpereInsn,
        guard: Option<ValueId>,
    ) -> Result<(), ShaderError> {
        // `SURED` is the form that returns nothing: no destination and a shorter operation field.
        let reduction = insn.op12() == 0x59F;
        let dest = if reduction {
            REG_RZ
        } else {
            u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ)
        };
        let coord_reg = u8::try_from(insn.bits(24, 8)).unwrap_or(REG_RZ);
        let data_reg = u8::try_from(insn.bits(32, 8)).unwrap_or(REG_RZ);
        let cbuf_byte_offset = insn.bits(40, 14).saturating_mul(4);
        let bank = insn.bits(54, 5);
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere SUATOM descriptor bank >= 32",
            });
        }
        let (dim, _) = decode_surface_dim(insn.bits(61, 3), insn.offset)?;
        let ty_bits = insn.bits(73, 3);
        let atom_code = insn.bits(87, if reduction { 3 } else { 4 });
        if ty_bits > 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn.offset,
                detail: "Ampere SUATOM unsupported type",
            });
        }
        let op = decode_surface_atomic_op(atom_code, ty_bits == 1, insn.offset)?;
        let coords = self.read_surface_coords(dim, coord_reg);
        let value = self.read_u32(data_reg);
        let format = if ty_bits == 1 {
            StorageImageFormat::R32i
        } else {
            StorageImageFormat::R32ui
        };
        let handle = StorageImageHandle {
            cbuf_binding: Some(bank),
            cbuf_byte_offset,
        };
        if guard.is_some() {
            let res_local = if dest == REG_RZ {
                None
            } else {
                let loc = self.program.new_local(IrType::U32);
                let old_dst = self.read_u32(dest);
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
                    Inst::ImageAtomicU32 {
                        handle,
                        dim,
                        format,
                        coords,
                        op,
                        value,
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
                self.write_u32(dest, loaded, None);
            }
        } else {
            let old = self.emit(
                Some(IrType::U32),
                Inst::ImageAtomicU32 {
                    handle,
                    dim,
                    format,
                    coords,
                    op,
                    value,
                },
            );
            if dest != REG_RZ {
                self.write_u32(dest, old, None);
            }
        }
        Ok(())
    }
}
