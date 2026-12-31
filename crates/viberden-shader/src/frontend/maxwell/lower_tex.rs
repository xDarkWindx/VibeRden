//! Maxwell `SM_53` special register (`S2R`) and texture lowering (`TEXS`, `TLDS`, `TLD4S`, `TXD`, `TXQ`, `TEX`, `TLD`, `TLD4`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::{ShaderError, ShaderStage};
use crate::frontend::maxwell::decode::{
    TEXS_RG_LUT, TEXS_RGBA_LUT, TexsLodMode, TexsPrecision, TexsTarget, decode_texs,
};
use crate::frontend::maxwell::lower::{LowerCtx, reg_field};
use crate::ir::{Inst, IrType, SysVal, TexLodMode, TexTarget, ValueId};

type TxdCoordsAndDerivs = (
    [Option<ValueId>; 4],
    u8,
    [Option<ValueId>; 3],
    [Option<ValueId>; 3],
);

fn decode_tex_target(raw_type: u64, offset: u32) -> Result<TexTarget, ShaderError> {
    match raw_type {
        0 => Ok(TexTarget::Color1D),
        1 => Ok(TexTarget::ColorArray1D),
        2 => Ok(TexTarget::Color2D),
        3 => Ok(TexTarget::ColorArray2D),
        4 => Ok(TexTarget::Color3D),
        6 => Ok(TexTarget::ColorCube),
        7 => Ok(TexTarget::ColorArrayCube),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "unsupported Maxwell texture type (3D array)",
        }),
    }
}

fn check_align2(reg: u8, offset: u32, detail: &'static str) -> Result<(), ShaderError> {
    if !reg.is_multiple_of(2) {
        return Err(ShaderError::UnsupportedFeature { offset, detail });
    }
    Ok(())
}

impl LowerCtx<'_> {
    #[expect(
        clippy::too_many_lines,
        reason = "single-level dispatch over Maxwell special registers (SR_*)"
    )]
    pub(super) fn lower_s2r(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        match (raw >> 20) & 0xFF {
            18 => {
                let bits = if self.y_negate {
                    (-1.0f32).to_bits()
                } else {
                    1.0f32.to_bits()
                };
                let val = self.const_u32(bits);
                self.write_u32(dest, val, guard);
                return Ok(());
            }
            30 | 31 => {
                // SR_WSCALEFACTOR_{XY,Z}: constant without rescaling (`Vibeden`
                // `emit_spirv_context_get_set.cpp` `EmitSR_WScaleFactorXY`).
                let val = self.const_u32(0x00FF_0000);
                self.write_u32(dest, val, guard);
                return Ok(());
            }
            28 => {
                // SR_AFFINITY reads as zero on hardware (`Vibeden` `move_special_register.cpp`).
                let val = self.const_u32(0);
                self.write_u32(dest, val, guard);
                return Ok(());
            }
            29 => {
                let val = match self.header.stage {
                    ShaderStage::Geometry => {
                        let verts = self
                            .program
                            .geometry
                            .map_or(3, |g| g.input_topology.vertex_count());
                        self.const_u32(verts << 16)
                    }
                    ShaderStage::TessControl | ShaderStage::TessEval => {
                        let pv =
                            self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::PatchVertices));
                        let c16 = self.const_u32(16);
                        self.emit(Some(IrType::U32), Inst::Shl(pv, c16))
                    }
                    _ => {
                        self.unknown_mitigated = self.unknown_mitigated.saturating_add(1);
                        self.const_u32(0x00FF_0000)
                    }
                };
                self.write_u32(dest, val, guard);
                return Ok(());
            }
            32 => {
                if self.header.stage != ShaderStage::Compute {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "S2R TID/CTAID only valid in compute stage",
                    });
                }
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
                // Intentional divergence from Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/move_special_register.cpp:125:
                // SR_TID.y uses a 10-bit width (bits [25:16]) instead of 8-bit so `ty >= 256` is preserved.
                let c16 = self.const_u32(16);
                let c10 = self.const_u32(10);
                let c26 = self.const_u32(26);
                let c6 = self.const_u32(6);
                let xy = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldInsert {
                        base: tx,
                        insert: ty,
                        offset: c16,
                        count: c10,
                    },
                );
                let xyz = self.emit(
                    Some(IrType::U32),
                    Inst::BitFieldInsert {
                        base: xy,
                        insert: tz,
                        offset: c26,
                        count: c6,
                    },
                );
                self.write_u32(dest, xyz, guard);
                return Ok(());
            }
            _ => {}
        }
        let sv = match (raw >> 20) & 0xFF {
            0 => SysVal::SubgroupLocalInvocationId,
            17 => {
                if !matches!(
                    self.header.stage,
                    ShaderStage::TessControl | ShaderStage::Geometry
                ) {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "S2R SR_INVOCATION_ID only valid in tessellation control or geometry stage",
                    });
                }
                SysVal::InvocationId
            }
            19 => {
                if self.header.stage != ShaderStage::Fragment {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "S2R SR_THREAD_KILL only valid in fragment stage",
                    });
                }
                SysVal::HelperInvocation
            }
            56 => SysVal::SubgroupEqMask,
            57 => SysVal::SubgroupLtMask,
            58 => SysVal::SubgroupLeMask,
            59 => SysVal::SubgroupGtMask,
            60 => SysVal::SubgroupGeMask,
            sr @ (33..=35 | 37..=39) => {
                if self.header.stage != ShaderStage::Compute {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "S2R TID/CTAID only valid in compute stage",
                    });
                }
                match sr {
                    33 => SysVal::LocalInvocationId(0),
                    34 => SysVal::LocalInvocationId(1),
                    35 => SysVal::LocalInvocationId(2),
                    37 => SysVal::WorkgroupId(0),
                    38 => SysVal::WorkgroupId(1),
                    _ => SysVal::WorkgroupId(2),
                }
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "unsupported S2R special register",
                });
            }
        };
        if let Some(val) = self.lone_lane_register(sv) {
            self.write_u32(dest, val, guard);
            return Ok(());
        }
        let raw_val = self.emit(Some(IrType::U32), Inst::LoadSysVal(sv));
        let val = if sv == SysVal::SubgroupLocalInvocationId && self.device_caps.subgroup_size > 32
        {
            // 580152dd [D1]: mask Maxwell SR_LANEID to 0..31 on Wave64+ hosts while keeping
            // IR SysVal::SubgroupLocalInvocationId raw for SHFL partition math (`raw & !31`).
            let mask31 = self.const_u32(31);
            self.emit(Some(IrType::U32), Inst::BitAnd(raw_val, mask31))
        } else {
            raw_val
        };
        self.write_u32(dest, val, guard);
        Ok(())
    }

    fn extract_tex_component(&mut self, sample: ValueId, is_shadow: bool, comp: u8) -> ValueId {
        if is_shadow {
            if comp == 3 {
                self.const_f32(1.0)
            } else {
                sample
            }
        } else {
            self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            )
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "swizzled store helper shares F32/F16/shadow logic across TEXS, TLDS, and TLD4S"
    )]
    fn store_swizzled_result(
        &mut self,
        sample: ValueId,
        is_shadow: bool,
        is_f16: bool,
        dest_a: u8,
        dest_b: u8,
        mask: u8,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let mut extracted = [None; 4];
        let mut count = 0usize;
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            if let Some(slot) = extracted.get_mut(count) {
                *slot = Some(self.extract_tex_component(sample, is_shadow, comp));
            }
            count = count.saturating_add(1);
        }
        if is_f16 {
            let zero = self.const_f32(0.0);
            if count == 1
                && let Some(c0) = extracted[0]
            {
                let p0 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(c0, zero));
                self.write_u32(dest_a, p0, guard);
            } else if count >= 2
                && let (Some(c0), Some(c1)) = (extracted[0], extracted[1])
            {
                let p0 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(c0, c1));
                self.write_u32(dest_a, p0, guard);
                if count == 3
                    && let Some(c2) = extracted[2]
                {
                    let p1 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(c2, zero));
                    self.write_u32(dest_b, p1, guard);
                } else if count == 4
                    && let (Some(c2), Some(c3)) = (extracted[2], extracted[3])
                {
                    let p1 = self.emit(Some(IrType::U32), Inst::PackHalf2x16(c2, c3));
                    self.write_u32(dest_b, p1, guard);
                }
            }
            return Ok(());
        }
        for (idx, val) in extracted.into_iter().take(count).enumerate() {
            let Some(v) = val else {
                continue;
            };
            let target_reg = match idx {
                0 => dest_a,
                1 => {
                    check_align2(dest_a, offset, "unaligned TEXS/TLDS/TLD4S dest_reg_a")?;
                    dest_a.saturating_add(1)
                }
                2 => dest_b,
                _ => {
                    check_align2(dest_b, offset, "unaligned TEXS/TLDS/TLD4S dest_reg_b")?;
                    dest_b.saturating_add(1)
                }
            };
            self.write_f32(target_reg, v, guard);
        }
        Ok(())
    }

    fn store_masked_result(
        &mut self,
        sample: ValueId,
        is_shadow: bool,
        dest_start: u8,
        mask: u64,
        guard: Option<ValueId>,
    ) {
        let mut dest = dest_start;
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let val = self.extract_tex_component(sample, is_shadow, comp);
            self.write_f32(dest, val, guard);
            dest = dest.saturating_add(1);
        }
    }

    fn read_array_layer_u32(&mut self, reg: u8) -> ValueId {
        let raw_u = self.read_u32(reg);
        let c0 = self.const_u32(0);
        let c16 = self.const_u32(16);
        self.emit(
            Some(IrType::U32),
            Inst::BitFieldExtract {
                base: raw_u,
                offset: c0,
                count: c16,
                signed: false,
            },
        )
    }

    fn read_array_layer_f32(&mut self, reg: u8) -> ValueId {
        let layer_u = self.read_array_layer_u32(reg);
        self.emit(Some(IrType::F32), Inst::ConvertUToF(layer_u))
    }

    fn read_float_tex_coords(&mut self, reg: u8, target: TexTarget) -> [Option<ValueId>; 4] {
        match target {
            TexTarget::Color1D => [Some(self.read_f32(reg)), None, None, None],
            TexTarget::ColorArray1D => [
                Some(self.read_f32(reg.saturating_add(1))),
                Some(self.read_array_layer_f32(reg)),
                None,
                None,
            ],
            TexTarget::Color2D | TexTarget::Color2DMs => [
                Some(self.read_f32(reg)),
                Some(self.read_f32(reg.saturating_add(1))),
                None,
                None,
            ],
            TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => [
                Some(self.read_f32(reg.saturating_add(1))),
                Some(self.read_f32(reg.saturating_add(2))),
                Some(self.read_array_layer_f32(reg)),
                None,
            ],
            TexTarget::Color3D | TexTarget::ColorCube => [
                Some(self.read_f32(reg)),
                Some(self.read_f32(reg.saturating_add(1))),
                Some(self.read_f32(reg.saturating_add(2))),
                None,
            ],
            TexTarget::ColorArrayCube => [
                Some(self.read_f32(reg.saturating_add(1))),
                Some(self.read_f32(reg.saturating_add(2))),
                Some(self.read_f32(reg.saturating_add(3))),
                Some(self.read_array_layer_f32(reg)),
            ],
        }
    }

    fn read_int_tex_coords(&mut self, reg: u8, target: TexTarget) -> [Option<ValueId>; 4] {
        match target {
            TexTarget::Color1D => [Some(self.read_u32(reg)), None, None, None],
            TexTarget::ColorArray1D => [
                Some(self.read_u32(reg.saturating_add(1))),
                Some(self.read_array_layer_u32(reg)),
                None,
                None,
            ],
            TexTarget::Color2D | TexTarget::Color2DMs => [
                Some(self.read_u32(reg)),
                Some(self.read_u32(reg.saturating_add(1))),
                None,
                None,
            ],
            TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => [
                Some(self.read_u32(reg.saturating_add(1))),
                Some(self.read_u32(reg.saturating_add(2))),
                Some(self.read_array_layer_u32(reg)),
                None,
            ],
            TexTarget::Color3D | TexTarget::ColorCube => [
                Some(self.read_u32(reg)),
                Some(self.read_u32(reg.saturating_add(1))),
                Some(self.read_u32(reg.saturating_add(2))),
                None,
            ],
            TexTarget::ColorArrayCube => [
                Some(self.read_u32(reg.saturating_add(1))),
                Some(self.read_u32(reg.saturating_add(2))),
                Some(self.read_u32(reg.saturating_add(3))),
                Some(self.read_array_layer_u32(reg)),
            ],
        }
    }

    /// Extracts signed packed AOFFI texel offsets:
    /// - `stride = 4, bits = 4` for `TEX`/`TLD`/`TLDS`/`TXD` (4-bit signed at `[3:0],[7:4],[11:8]`)
    /// - `stride = 8, bits = 6` for `TLD4`/`TLD4S` (6-bit signed at `[5:0],[13:8],[21:16]`)
    #[expect(
        clippy::too_many_arguments,
        reason = "unpacks AOFFI texel offsets under active predicate guard across TEX/TLD/TLDS/TXD/TLD4"
    )]
    fn extract_aoffi(
        &mut self,
        packed_val: ValueId,
        target: TexTarget,
        base_bit: u32,
        stride: u32,
        bits: u32,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<[Option<ValueId>; 3], ShaderError> {
        if matches!(target, TexTarget::ColorCube | TexTarget::ColorArrayCube) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "AOFFI offset is illegal on Cube/CubeArray texture",
            });
        }
        let packed_val = self.resolve_u32_under_guard(packed_val, guard);
        let dims = usize::from(target.spatial_dims());
        let mut out = [None; 3];
        let cnt = self.const_u32(bits);
        for (i, slot) in out.iter_mut().enumerate().take(dims) {
            let bit_off = self.const_u32(
                base_bit.saturating_add(u32::try_from(i).unwrap_or(0).saturating_mul(stride)),
            );
            *slot = Some(self.emit(
                Some(IrType::U32),
                Inst::BitFieldExtract {
                    base: packed_val,
                    offset: bit_off,
                    count: cnt,
                    signed: true,
                },
            ));
        }
        Ok(out)
    }

    /// Outside fragment shaders there are no derivatives: Maxwell samples level 0 there
    /// (`Vibeden` `emit_spirv_image.cpp:715`).
    fn lod_for_stage(&mut self, lod: TexLodMode) -> TexLodMode {
        match lod {
            TexLodMode::Implicit | TexLodMode::Bias(_)
                if self.header.stage != ShaderStage::Fragment =>
            {
                TexLodMode::ExplicitLod(self.const_f32(0.0))
            }
            _ => lod,
        }
    }

    pub(super) fn lower_texs(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let desc = decode_texs(raw, offset)?;
        let is_f16 = desc.precision == TexsPrecision::F16;
        // Fast path for plain 2D F32 implicit-LOD (preserves existing IR shape).
        if !is_f16
            && desc.target == TexsTarget::Color2D
            && desc.lod_mode == TexsLodMode::Implicit
            && self.header.stage == ShaderStage::Fragment
            && !desc.depth_compare
        {
            let coord_u = self.read_f32(desc.src_reg_a);
            let coord_v = self.read_f32(desc.src_reg_b);
            let sample = self.emit(
                Some(IrType::Vec4F32),
                Inst::SampleTex2d {
                    cbuf_binding: None,
                    cbuf_byte_offset: desc.cbuf_byte_offset,
                    heap_handle: None,
                    coord_u,
                    coord_v,
                },
            );
            return self.store_swizzled_result(
                sample,
                false,
                false,
                desc.dest_reg_a,
                desc.dest_reg_b,
                desc.component_mask,
                guard,
                offset,
            );
        }
        let (target, coords, lod, dref) = self.lower_texs_extended_args(
            (raw >> 53) & 0x0F,
            desc.src_reg_a,
            desc.src_reg_b,
            offset,
        )?;
        let lod = self.lod_for_stage(lod);
        let ret_ty = if dref.is_some() {
            IrType::F32
        } else {
            IrType::Vec4F32
        };
        let sample = self.emit(
            Some(ret_ty),
            Inst::SampleTex {
                cbuf_binding: None,
                cbuf_byte_offset: desc.cbuf_byte_offset,
                heap_handle: None,
                target,
                coords,
                lod,
                dref,
                offset: [None; 3],
            },
        );
        self.store_swizzled_result(
            sample,
            dref.is_some(),
            is_f16,
            desc.dest_reg_a,
            desc.dest_reg_b,
            desc.component_mask,
            guard,
            offset,
        )
    }

    #[expect(clippy::type_complexity, reason = "internal TEXS arg tuple")]
    fn lower_texs_extended_args(
        &mut self,
        enc: u64,
        a: u8,
        b: u8,
        offset: u32,
    ) -> Result<(TexTarget, [Option<ValueId>; 4], TexLodMode, Option<ValueId>), ShaderError> {
        let zero = self.const_f32(0.0);
        match enc {
            0 => Ok((
                TexTarget::Color1D,
                [Some(self.read_f32(a)), None, None, None],
                TexLodMode::ExplicitLod(zero),
                None,
            )),
            1 | 2 => Ok((
                TexTarget::Color2D,
                [Some(self.read_f32(a)), Some(self.read_f32(b)), None, None],
                if enc == 1 {
                    TexLodMode::Implicit
                } else {
                    TexLodMode::ExplicitLod(zero)
                },
                None,
            )),
            3 => {
                check_align2(a, offset, "unaligned TEXS src_reg_a")?;
                Ok((
                    TexTarget::Color2D,
                    [
                        Some(self.read_f32(a)),
                        Some(self.read_f32(a.saturating_add(1))),
                        None,
                        None,
                    ],
                    TexLodMode::ExplicitLod(self.read_f32(b)),
                    None,
                ))
            }
            4..=6 => {
                // TRAP (Vibeden texture_fetch_swizzled.cpp:99-105): enc 5 has b = LOD, b+1 = dref.
                check_align2(a, offset, "unaligned TEXS src_reg_a")?;
                let (lod, dref) = if enc == 4 {
                    (TexLodMode::Implicit, self.read_f32(b))
                } else if enc == 5 {
                    check_align2(b, offset, "unaligned TEXS src_reg_b")?;
                    (
                        TexLodMode::ExplicitLod(self.read_f32(b)),
                        self.read_f32(b.saturating_add(1)),
                    )
                } else {
                    (TexLodMode::ExplicitLod(zero), self.read_f32(b))
                };
                Ok((
                    TexTarget::Color2D,
                    [
                        Some(self.read_f32(a)),
                        Some(self.read_f32(a.saturating_add(1))),
                        None,
                        None,
                    ],
                    lod,
                    Some(dref),
                ))
            }
            7..=9 => {
                // TRAP (Vibeden texture_fetch_swizzled.cpp:112-131): align(a,2), a[15:0]=layer,
                // coord = (F(a+1), F(b), UToF(layer)).
                check_align2(a, offset, "unaligned TEXS src_reg_a")?;
                let layer = self.read_array_layer_f32(a);
                let coords = [
                    Some(self.read_f32(a.saturating_add(1))),
                    Some(self.read_f32(b)),
                    Some(layer),
                    None,
                ];
                let lod = if enc == 7 {
                    TexLodMode::Implicit
                } else {
                    TexLodMode::ExplicitLod(zero)
                };
                let dref = if enc == 9 {
                    check_align2(b, offset, "unaligned TEXS src_reg_b")?;
                    Some(self.read_f32(b.saturating_add(1)))
                } else {
                    None
                };
                Ok((TexTarget::ColorArray2D, coords, lod, dref))
            }
            10..=13 => {
                check_align2(a, offset, "unaligned TEXS src_reg_a")?;
                let target = if enc <= 11 {
                    TexTarget::Color3D
                } else {
                    TexTarget::ColorCube
                };
                let lod = match enc {
                    10 | 12 => TexLodMode::Implicit,
                    11 => TexLodMode::ExplicitLod(zero),
                    _ => {
                        check_align2(b, offset, "unaligned TEXS src_reg_b")?;
                        TexLodMode::ExplicitLod(self.read_f32(b.saturating_add(1)))
                    }
                };
                Ok((
                    target,
                    [
                        Some(self.read_f32(a)),
                        Some(self.read_f32(a.saturating_add(1))),
                        Some(self.read_f32(b)),
                        None,
                    ],
                    lod,
                    None,
                ))
            }
            _ => Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "invalid TEXS target/LOD encoding",
            }),
        }
    }

    #[expect(clippy::type_complexity, reason = "internal TLDS arg tuple")]
    fn lower_tlds_extended_args(
        &mut self,
        encoding: u64,
        src_a: u8,
        src_b: u8,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<
        (
            TexTarget,
            [Option<ValueId>; 4],
            ValueId,
            Option<ValueId>,
            [Option<ValueId>; 3],
        ),
        ShaderError,
    > {
        let zero_u = self.const_u32(0);
        match encoding {
            0 | 1 => Ok((
                TexTarget::Color1D,
                [Some(self.read_u32(src_a)), None, None, None],
                if encoding == 1 {
                    self.read_u32(src_b)
                } else {
                    zero_u
                },
                None,
                [None; 3],
            )),
            2 => Ok((
                TexTarget::Color2D,
                [
                    Some(self.read_u32(src_a)),
                    Some(self.read_u32(src_b)),
                    None,
                    None,
                ],
                zero_u,
                None,
                [None; 3],
            )),
            4 | 5 | 6 | 12 => {
                check_align2(src_a, offset, "unaligned TLDS src_reg_a")?;
                let coords = [
                    Some(self.read_u32(src_a)),
                    Some(self.read_u32(src_a.saturating_add(1))),
                    None,
                    None,
                ];
                let (target, lod, samp, tex_off) = match encoding {
                    4 => {
                        let packed = self.read_u32(src_b);
                        let off =
                            self.extract_aoffi(packed, TexTarget::Color2D, 0, 4, 4, guard, offset)?;
                        (TexTarget::Color2D, zero_u, None, off)
                    }
                    5 => (TexTarget::Color2D, self.read_u32(src_b), None, [None; 3]),
                    6 => (
                        TexTarget::Color2DMs,
                        zero_u,
                        Some(self.read_u32(src_b)),
                        [None; 3],
                    ),
                    _ => {
                        check_align2(src_b, offset, "unaligned TLDS src_reg_b")?;
                        let packed = self.read_u32(src_b.saturating_add(1));
                        let off =
                            self.extract_aoffi(packed, TexTarget::Color2D, 0, 4, 4, guard, offset)?;
                        (TexTarget::Color2D, self.read_u32(src_b), None, off)
                    }
                };
                Ok((target, coords, lod, samp, tex_off))
            }
            7 => {
                check_align2(src_a, offset, "unaligned TLDS src_reg_a")?;
                Ok((
                    TexTarget::Color3D,
                    [
                        Some(self.read_u32(src_a)),
                        Some(self.read_u32(src_a.saturating_add(1))),
                        Some(self.read_u32(src_b)),
                        None,
                    ],
                    zero_u,
                    None,
                    [None; 3],
                ))
            }
            8 => {
                // TRAP (Vibeden texture_load_swizzled.cpp:117-123): inverted vs TEXS!
                // align(b, 2); a[15:0] = array layer; b, b+1 = (x, y).
                check_align2(src_b, offset, "unaligned TLDS src_reg_b")?;
                let layer = self.read_array_layer_u32(src_a);
                Ok((
                    TexTarget::ColorArray2D,
                    [
                        Some(self.read_u32(src_b)),
                        Some(self.read_u32(src_b.saturating_add(1))),
                        Some(layer),
                        None,
                    ],
                    zero_u,
                    None,
                    [None; 3],
                ))
            }
            _ => Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "invalid TLDS target/LOD encoding",
            }),
        }
    }

    pub(super) fn lower_tlds(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let is_f16 = ((raw >> 59) & 1) == 0;
        let encoding = (raw >> 53) & 0x0F;
        let src_a = reg_field(raw, 8);
        let src_b = reg_field(raw, 20);
        let dest_a = reg_field(raw, 0);
        let dest_b = reg_field(raw, 28);
        let swizzle = usize::try_from((raw >> 50) & 7).unwrap_or(0);
        let mask = if dest_b == 255 {
            TEXS_RG_LUT.get(swizzle).copied()
        } else {
            TEXS_RGBA_LUT.get(swizzle).copied()
        }
        .ok_or(ShaderError::UnsupportedFeature {
            offset,
            detail: "invalid TLDS swizzle encoding",
        })?;
        let cbuf_byte_offset = u32::try_from((raw >> 36) & 0x1FFF)
            .unwrap_or(0)
            .saturating_mul(4);

        // Fast path for F32 2D encodings 2 and 5 (preserves existing IR shape).
        if !is_f16 && (encoding == 2 || encoding == 5) {
            let (coord_x, coord_y, lod) = if encoding == 2 {
                (
                    self.read_u32(src_a),
                    self.read_u32(src_b),
                    self.const_u32(0),
                )
            } else {
                check_align2(src_a, offset, "unaligned TLDS src_reg_a")?;
                (
                    self.read_u32(src_a),
                    self.read_u32(src_a.saturating_add(1)),
                    self.read_u32(src_b),
                )
            };
            let sample = self.emit(
                Some(IrType::Vec4F32),
                Inst::FetchTex2d {
                    cbuf_binding: None,
                    cbuf_byte_offset,
                    heap_handle: None,
                    coord_x,
                    coord_y,
                    lod,
                },
            );
            return self
                .store_swizzled_result(sample, false, false, dest_a, dest_b, mask, guard, offset);
        }

        let (target, coords, lod, sample_index, tex_offset) =
            self.lower_tlds_extended_args(encoding, src_a, src_b, guard, offset)?;
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding: None,
                cbuf_byte_offset,
                heap_handle: None,
                target,
                coords,
                lod,
                sample_index,
                offset: tex_offset,
            },
        );
        self.store_swizzled_result(sample, false, is_f16, dest_a, dest_b, mask, guard, offset)
    }

    fn read_txd_coords_and_derivs(
        &mut self,
        target: TexTarget,
        base_reg: u8,
        deriv_reg: u8,
    ) -> TxdCoordsAndDerivs {
        match target {
            TexTarget::Color1D => (
                [Some(self.read_f32(base_reg)), None, None, None],
                base_reg.saturating_add(1),
                [Some(self.read_f32(deriv_reg)), None, None],
                [Some(self.read_f32(deriv_reg.saturating_add(1))), None, None],
            ),
            TexTarget::ColorArray1D => {
                let last = base_reg.saturating_add(1);
                let layer = self.read_array_layer_f32(last);
                (
                    [Some(self.read_f32(base_reg)), Some(layer), None, None],
                    last,
                    [Some(self.read_f32(deriv_reg)), None, None],
                    [Some(self.read_f32(deriv_reg.saturating_add(1))), None, None],
                )
            }
            TexTarget::Color2D | TexTarget::Color2DMs => (
                [
                    Some(self.read_f32(base_reg)),
                    Some(self.read_f32(base_reg.saturating_add(1))),
                    None,
                    None,
                ],
                base_reg.saturating_add(2),
                [
                    Some(self.read_f32(deriv_reg)),
                    Some(self.read_f32(deriv_reg.saturating_add(2))),
                    None,
                ],
                [
                    Some(self.read_f32(deriv_reg.saturating_add(1))),
                    Some(self.read_f32(deriv_reg.saturating_add(3))),
                    None,
                ],
            ),
            TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => {
                let last = base_reg.saturating_add(2);
                let layer = self.read_array_layer_f32(last);
                (
                    [
                        Some(self.read_f32(base_reg)),
                        Some(self.read_f32(base_reg.saturating_add(1))),
                        Some(layer),
                        None,
                    ],
                    last,
                    [
                        Some(self.read_f32(deriv_reg)),
                        Some(self.read_f32(deriv_reg.saturating_add(2))),
                        None,
                    ],
                    [
                        Some(self.read_f32(deriv_reg.saturating_add(1))),
                        Some(self.read_f32(deriv_reg.saturating_add(3))),
                        None,
                    ],
                )
            }
            TexTarget::Color3D | TexTarget::ColorCube => (
                [
                    Some(self.read_f32(base_reg)),
                    Some(self.read_f32(base_reg.saturating_add(1))),
                    Some(self.read_f32(base_reg.saturating_add(2))),
                    None,
                ],
                base_reg.saturating_add(3),
                [
                    Some(self.read_f32(deriv_reg)),
                    Some(self.read_f32(deriv_reg.saturating_add(2))),
                    Some(self.read_f32(deriv_reg.saturating_add(4))),
                ],
                [
                    Some(self.read_f32(deriv_reg.saturating_add(1))),
                    Some(self.read_f32(deriv_reg.saturating_add(3))),
                    Some(self.read_f32(deriv_reg.saturating_add(5))),
                ],
            ),
            TexTarget::ColorArrayCube => {
                let last = base_reg.saturating_add(3);
                let layer = self.read_array_layer_f32(last);
                (
                    [
                        Some(self.read_f32(base_reg)),
                        Some(self.read_f32(base_reg.saturating_add(1))),
                        Some(self.read_f32(base_reg.saturating_add(2))),
                        Some(layer),
                    ],
                    last,
                    [
                        Some(self.read_f32(deriv_reg)),
                        Some(self.read_f32(deriv_reg.saturating_add(2))),
                        Some(self.read_f32(deriv_reg.saturating_add(4))),
                    ],
                    [
                        Some(self.read_f32(deriv_reg.saturating_add(1))),
                        Some(self.read_f32(deriv_reg.saturating_add(3))),
                        Some(self.read_f32(deriv_reg.saturating_add(5))),
                    ],
                )
            }
        }
    }

    pub(super) fn lower_txd(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let tex_type = (raw >> 28) & 7;
        let aoffi = ((raw >> 35) & 1) != 0;
        let lc = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        if lc || sparse_pred != 7 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TXD does not support lod_clamp or sparse predicate",
            });
        }
        let target = match tex_type {
            0 => TexTarget::Color1D,
            1 => TexTarget::ColorArray1D,
            2 => TexTarget::Color2D,
            3 => TexTarget::ColorArray2D,
            4 => TexTarget::Color3D,
            6 => TexTarget::ColorCube,
            7 => TexTarget::ColorArrayCube,
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "TXD does not support Array3D target",
                });
            }
        };
        let mut base_reg = reg_field(raw, 8);
        let (cbuf_binding, cbuf_byte_offset, heap_handle) = if is_bindless {
            let handle = self.read_u32(base_reg);
            base_reg = base_reg.saturating_add(1);
            let (binding, byte_off, heap) = self.resolve_tex_handle(handle, guard, offset)?;
            (Some(binding), byte_off, heap)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
                None,
            )
        };
        let deriv_reg = reg_field(raw, 20);
        // Fast path for plain 2D non-offset TXD (preserves existing IR shape).
        if target == TexTarget::Color2D && !aoffi {
            let grad = Inst::SampleTex2dGrad {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                coord_u: self.read_f32(base_reg),
                coord_v: self.read_f32(base_reg.saturating_add(1)),
                ddx_x: self.read_f32(deriv_reg),
                ddx_y: self.read_f32(deriv_reg.saturating_add(2)),
                ddy_x: self.read_f32(deriv_reg.saturating_add(1)),
                ddy_y: self.read_f32(deriv_reg.saturating_add(3)),
            };
            let sample = self.emit(Some(IrType::Vec4F32), grad);
            self.store_masked_result(sample, false, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
            return Ok(());
        }
        let (coords, last_reg, ddx, ddy) =
            self.read_txd_coords_and_derivs(target, base_reg, deriv_reg);
        let tex_offset = if aoffi {
            // Vibeden texture_gradient.cpp:45-51: without lc, 4-bit signed offsets start at bit 16.
            let packed = self.read_u32(last_reg);
            self.extract_aoffi(packed, target, 16, 4, 4, guard, offset)?
        } else {
            [None; 3]
        };
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::SampleTexGrad {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                ddx,
                ddy,
                offset: tex_offset,
            },
        );
        self.store_masked_result(sample, false, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
        Ok(())
    }

    pub(super) fn lower_tmml(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if self.header.stage != crate::contract::ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TMML only valid in fragment stage",
            });
        }
        let mask = (raw >> 31) & 0x0F;
        if (mask & 0b1100) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TMML BA results not supported",
            });
        }
        let target = decode_tex_target((raw >> 28) & 7, offset)?;
        if target.is_ms() {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TMML not valid on multisampled textures",
            });
        }
        let meta_reg = reg_field(raw, 20);
        let (cbuf_binding, cbuf_byte_offset, heap_handle) = if is_bindless {
            let handle = self.read_u32(meta_reg);
            let (binding, byte_off, heap) = self.resolve_tex_handle(handle, guard, offset)?;
            (Some(binding), byte_off, heap)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
                None,
            )
        };
        let coord_reg = reg_field(raw, 8);
        let coords = match target {
            TexTarget::Color1D => [Some(self.read_f32(coord_reg)), None, None, None],
            TexTarget::ColorArray1D => [
                Some(self.read_f32(coord_reg.saturating_add(1))),
                None,
                None,
                None,
            ],
            TexTarget::Color2D | TexTarget::Color2DMs => [
                Some(self.read_f32(coord_reg)),
                Some(self.read_f32(coord_reg.saturating_add(1))),
                None,
                None,
            ],
            TexTarget::ColorArray2D | TexTarget::ColorArray2DMs => [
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
            TexTarget::ColorArrayCube => [
                Some(self.read_f32(coord_reg.saturating_add(1))),
                Some(self.read_f32(coord_reg.saturating_add(2))),
                Some(self.read_f32(coord_reg.saturating_add(3))),
                None,
            ],
        };
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::QueryTexLod {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
            },
        );
        let scale256 = self.const_f32(256.0);
        let mask16 = self.const_u32(0xFFFF);
        let mut dest = reg_field(raw, 0);
        for element in 0u8..2u8 {
            if ((mask >> element) & 1) == 0 {
                continue;
            }
            let val = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: element ^ 1,
                },
            );
            let scaled = self.emit(Some(IrType::F32), Inst::FMul(val, scale256));
            let fixed = if element == 0 {
                let lo = self.const_f32(-32768.0);
                let hi = self.const_f32(32767.0);
                let cl = self.emit(Some(IrType::F32), Inst::FMax(scaled, lo));
                let ch = self.emit(Some(IrType::F32), Inst::FMin(cl, hi));
                self.emit(Some(IrType::U32), Inst::ConvertFToS(ch))
            } else {
                let lo = self.const_f32(0.0);
                let hi = self.const_f32(65535.0);
                let cl = self.emit(Some(IrType::F32), Inst::FMax(scaled, lo));
                let ch = self.emit(Some(IrType::F32), Inst::FMin(cl, hi));
                self.emit(Some(IrType::U32), Inst::ConvertFToU(ch))
            };
            let packed = self.emit(Some(IrType::U32), Inst::BitAnd(fixed, mask16));
            self.write_u32(dest, packed, guard);
            dest = dest.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_txq(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let mode = (raw >> 22) & 7;
        if mode != 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TXQ only supports Dimension mode",
            });
        }
        let mut src_reg = reg_field(raw, 8);
        let (cbuf_binding, cbuf_byte_offset, heap_handle) = if is_bindless {
            let handle = self.read_u32(src_reg);
            src_reg = src_reg.saturating_add(1);
            let (binding, byte_off, heap) = self.resolve_tex_handle(handle, guard, offset)?;
            (Some(binding), byte_off, heap)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
                None,
            )
        };
        let lod = self.read_u32(src_reg);
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let val = match comp {
                0..=2 => self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dSize {
                        cbuf_binding,
                        cbuf_byte_offset,
                        heap_handle,
                        lod,
                        component: comp,
                    },
                ),
                _ => self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dLevels {
                        cbuf_binding,
                        cbuf_byte_offset,
                        heap_handle,
                    },
                ),
            };
            self.write_u32(dest, val, guard);
            dest = dest.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_tex(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let target = decode_tex_target((raw >> 28) & 7, offset)?;
        let dc = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        let (aoffi, blod, lc) = if is_bindless {
            (
                ((raw >> 36) & 1) != 0,
                (raw >> 37) & 7,
                ((raw >> 40) & 1) != 0,
            )
        } else {
            (
                ((raw >> 54) & 1) != 0,
                (raw >> 55) & 7,
                ((raw >> 58) & 1) != 0,
            )
        };
        if lc || sparse_pred != 7 || blod == 4 || blod == 5 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TEX does not support lod_clamp, sparse predicate, or invalid blod",
            });
        }
        let mut meta_reg = reg_field(raw, 20);
        let (cbuf_binding, cbuf_byte_offset, heap_handle) = if is_bindless {
            let handle = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            let (binding, byte_off, heap) = self.resolve_tex_handle(handle, guard, offset)?;
            (Some(binding), byte_off, heap)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
                None,
            )
        };
        // Fast path for plain 2D implicit non-shadow non-offset TEX (preserves existing IR shape).
        if target == TexTarget::Color2D
            && !dc
            && !aoffi
            && blod == 0
            && self.header.stage == ShaderStage::Fragment
        {
            let coord_reg = reg_field(raw, 8);
            let coord_u = self.read_f32(coord_reg);
            let coord_v = self.read_f32(coord_reg.saturating_add(1));
            let sample = self.emit(
                Some(IrType::Vec4F32),
                Inst::SampleTex2d {
                    cbuf_binding,
                    cbuf_byte_offset,
                    heap_handle,
                    coord_u,
                    coord_v,
                },
            );
            self.store_masked_result(sample, false, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
            return Ok(());
        }
        // Vibeden texture_fetch.cpp:153-169: meta_reg order = [handle] -> [lod/bias] -> [aoffi] -> [dref].
        let lod = match blod {
            0 => TexLodMode::Implicit,
            1 => TexLodMode::ExplicitLod(self.const_f32(0.0)),
            2 | 6 => {
                let v = self.read_f32(meta_reg);
                meta_reg = meta_reg.saturating_add(1);
                TexLodMode::Bias(v)
            }
            _ => {
                let v = self.read_f32(meta_reg);
                meta_reg = meta_reg.saturating_add(1);
                TexLodMode::ExplicitLod(v)
            }
        };
        let lod = self.lod_for_stage(lod);
        let tex_offset = if aoffi {
            let packed = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            self.extract_aoffi(packed, target, 0, 4, 4, guard, offset)?
        } else {
            [None; 3]
        };
        let dref = if dc {
            Some(self.read_f32(meta_reg))
        } else {
            None
        };
        let coords = self.read_float_tex_coords(reg_field(raw, 8), target);
        let ret_ty = if dc { IrType::F32 } else { IrType::Vec4F32 };
        let sample = self.emit(
            Some(ret_ty),
            Inst::SampleTex {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                lod,
                dref,
                offset: tex_offset,
            },
        );
        self.store_masked_result(sample, dc, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
        Ok(())
    }

    pub(super) fn lower_tld(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let base_target = decode_tex_target((raw >> 28) & 7, offset)?;
        let aoffi = ((raw >> 35) & 1) != 0;
        let multisample = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        let clamp = ((raw >> 54) & 1) != 0;
        let has_lod = ((raw >> 55) & 1) != 0;
        if sparse_pred != 7 || clamp {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TLD does not support clamp or sparse predicate",
            });
        }
        let target = if multisample {
            if has_lod {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "TLD.MS does not support explicit LOD",
                });
            }
            match base_target {
                TexTarget::Color2D => TexTarget::Color2DMs,
                TexTarget::ColorArray2D => TexTarget::ColorArray2DMs,
                _ => {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "TLD.MS only supports 2D/Array2D multisample target",
                    });
                }
            }
        } else {
            if matches!(
                base_target,
                TexTarget::ColorCube | TexTarget::ColorArrayCube
            ) {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "TLD does not support cube texture targets",
                });
            }
            base_target
        };
        let mut meta_reg = reg_field(raw, 20);
        let (cbuf_binding, cbuf_byte_offset, heap_handle) = if is_bindless {
            let handle = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            let (binding, byte_off, heap) = self.resolve_tex_handle(handle, guard, offset)?;
            (Some(binding), byte_off, heap)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
                None,
            )
        };
        let lod = if has_lod {
            let v = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            v
        } else {
            self.const_u32(0)
        };
        // Fast path for plain 2D non-offset non-MS TLD (preserves existing IR shape).
        if target == TexTarget::Color2D && !aoffi {
            let coord_reg = reg_field(raw, 8);
            let coord_x = self.read_u32(coord_reg);
            let coord_y = self.read_u32(coord_reg.saturating_add(1));
            let sample = self.emit(
                Some(IrType::Vec4F32),
                Inst::FetchTex2d {
                    cbuf_binding,
                    cbuf_byte_offset,
                    heap_handle,
                    coord_x,
                    coord_y,
                    lod,
                },
            );
            self.store_masked_result(sample, false, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
            return Ok(());
        }
        let tex_offset = if aoffi {
            let packed = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            self.extract_aoffi(packed, target, 0, 4, 4, guard, offset)?
        } else {
            [None; 3]
        };
        let sample_index = if multisample {
            Some(self.read_u32(meta_reg))
        } else {
            None
        };
        let coords = self.read_int_tex_coords(reg_field(raw, 8), target);
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                lod,
                sample_index,
                offset: tex_offset,
            },
        );
        self.store_masked_result(sample, false, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
        Ok(())
    }

    pub(super) fn lower_tld4(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let target = decode_tex_target((raw >> 28) & 7, offset)?;
        let dc = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        let (component, offset_type) = if is_bindless {
            (u8::try_from((raw >> 38) & 3).unwrap_or(0), (raw >> 36) & 3)
        } else {
            (u8::try_from((raw >> 56) & 3).unwrap_or(0), (raw >> 54) & 3)
        };
        if sparse_pred != 7 || offset_type == 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TLD4 does not support sparse predicate or invalid offset_type",
            });
        }
        if matches!(
            target,
            TexTarget::Color1D | TexTarget::ColorArray1D | TexTarget::Color3D
        ) {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TLD4 gather only valid on 2D/Array2D/Cube/ArrayCube targets",
            });
        }
        let mut meta_reg = reg_field(raw, 20);
        let (cbuf_binding, cbuf_byte_offset, heap_handle) = if is_bindless {
            let handle = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            let (binding, byte_off, heap) = self.resolve_tex_handle(handle, guard, offset)?;
            (Some(binding), byte_off, heap)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
                None,
            )
        };
        if offset_type == 2 {
            if matches!(target, TexTarget::ColorCube | TexTarget::ColorArrayCube) {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "TLD4.PTP ConstOffsets not valid for Cube/CubeArray targets",
                });
            }
            // TLD4.PTP: 4x2 6-bit signed offsets packed in two consecutive registers.
            let packed1 = self.read_u32(meta_reg);
            let packed2 = self.read_u32(meta_reg.saturating_add(1));
            meta_reg = meta_reg.saturating_add(2);
            let dref = if dc {
                Some(self.read_f32(meta_reg))
            } else {
                None
            };
            let coords = self.read_float_tex_coords(reg_field(raw, 8), target);
            let sext6 = |w: u32, shift: u32| -> i32 {
                let v = i32::try_from((w >> shift) & 0x3F).unwrap_or(0);
                (v << 26) >> 26
            };
            let r1 = self.resolve_u32_under_guard(packed1, guard);
            let r2 = self.resolve_u32_under_guard(packed2, guard);
            let c1_opt = match self.program.get_inst(r1).map(|n| &n.inst) {
                Some(Inst::ConstU32(c)) => Some(*c),
                _ => None,
            };
            let c2_opt = match self.program.get_inst(r2).map(|n| &n.inst) {
                Some(Inst::ConstU32(c)) => Some(*c),
                _ => None,
            };
            let (Some(c1), Some(c2)) = (c1_opt, c2_opt) else {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "TLD4.PTP requires compile-time constant offsets",
                });
            };
            let inst = Inst::GatherTexPtp {
                cbuf_binding,
                cbuf_byte_offset,
                heap_handle,
                target,
                coords,
                component,
                dref,
                ptp_offsets: [
                    [sext6(c1, 0), sext6(c1, 8)],
                    [sext6(c1, 16), sext6(c1, 24)],
                    [sext6(c2, 0), sext6(c2, 8)],
                    [sext6(c2, 16), sext6(c2, 24)],
                ],
            };
            let sample = self.emit(Some(IrType::Vec4F32), inst);
            self.store_masked_result(sample, false, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
            return Ok(());
        }
        // TRAP (Vibeden texture_gather.cpp:82-104): gather AOFFI is 6-bit signed at byte lanes [5:0], [13:8].
        let tex_offset = if offset_type == 1 {
            let packed = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            self.extract_aoffi(packed, target, 0, 8, 6, guard, offset)?
        } else {
            [None; 3]
        };
        let dref = if dc {
            Some(self.read_f32(meta_reg))
        } else {
            None
        };
        let coords = self.read_float_tex_coords(reg_field(raw, 8), target);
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
                offset: tex_offset,
            },
        );
        self.store_masked_result(sample, false, reg_field(raw, 0), (raw >> 31) & 0x0F, guard);
        Ok(())
    }

    pub(super) fn lower_tld4s(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        // TRAP (Vibeden texture_gather_swizzled.cpp:11-26): bit 55 has INVERTED polarity (0=F32, 1=F16)!
        let is_f16 = ((raw >> 55) & 1) != 0;
        let component = u8::try_from((raw >> 52) & 3).unwrap_or(0);
        let aoffi = ((raw >> 51) & 1) != 0;
        let dc = ((raw >> 50) & 1) != 0;
        let dest_a = reg_field(raw, 0);
        let dest_b = reg_field(raw, 28);
        let src_a = reg_field(raw, 8);
        let src_b = reg_field(raw, 20);
        let cbuf_byte_offset = u32::try_from((raw >> 36) & 0x1FFF)
            .unwrap_or(0)
            .saturating_mul(4);

        let (coords, tex_offset, dref) = if aoffi {
            check_align2(src_a, offset, "unaligned TLD4S src_reg_a")?;
            let packed = self.read_u32(src_b);
            let off = self.extract_aoffi(packed, TexTarget::Color2D, 0, 8, 6, guard, offset)?;
            let dref = if dc {
                check_align2(src_b, offset, "unaligned TLD4S src_reg_b")?;
                Some(self.read_f32(src_b.saturating_add(1)))
            } else {
                None
            };
            (
                [
                    Some(self.read_f32(src_a)),
                    Some(self.read_f32(src_a.saturating_add(1))),
                    None,
                    None,
                ],
                off,
                dref,
            )
        } else if dc {
            check_align2(src_a, offset, "unaligned TLD4S src_reg_a")?;
            (
                [
                    Some(self.read_f32(src_a)),
                    Some(self.read_f32(src_a.saturating_add(1))),
                    None,
                    None,
                ],
                [None; 3],
                Some(self.read_f32(src_b)),
            )
        } else {
            (
                [
                    Some(self.read_f32(src_a)),
                    Some(self.read_f32(src_b)),
                    None,
                    None,
                ],
                [None; 3],
                None,
            )
        };
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::GatherTex {
                cbuf_binding: None,
                cbuf_byte_offset,
                heap_handle: None,
                target: TexTarget::Color2D,
                coords,
                component,
                dref,
                offset: tex_offset,
            },
        );
        self.store_swizzled_result(sample, false, is_f16, dest_a, dest_b, 0x0F, guard, offset)
    }
}

#[cfg(test)]
mod tests {
    use crate::contract::{ShaderError, TranslateConfig};
    use crate::frontend::maxwell::{lower_maxwell, pack_bundles};
    use crate::header::{MaxwellHeader, PixelImap};
    use crate::ir::{AttrId, Inst, SysVal};

    const PT: u64 = 7 << 16;
    const EXIT: u64 = (0xE300u64 << 48) | PT | 0x0F;

    fn lower_fs_nodes(insns: &[u64]) -> Vec<(crate::ir::ValueId, Inst)> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Perspective; 4])],
            0x0000_000F,
            false,
        ))
        .unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default()).unwrap();
        out.program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| (n.id, n.inst)))
            .collect()
    }

    fn lower_fs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[
                (0, [PixelImap::Perspective; 4]),
                (1, [PixelImap::ScreenLinear; 4]),
            ],
            0x0000_000F,
            false,
        ))
        .unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect())
    }

    fn lower_vs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0xF, &[])).unwrap();
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect())
    }

    fn lower_cs(insns: &[u64]) -> Result<Vec<Inst>, ShaderError> {
        let mut hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0x0, &[])).unwrap();
        hdr.stage = crate::contract::ShaderStage::Compute;
        let out = lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())?;
        Ok(out
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect())
    }

    #[test]
    fn stage2_sysvals_ipa_and_textures_lower_accurately() {
        let s2r_fs = lower_fs(&[(0xF0C8u64 << 48) | PT, EXIT]).unwrap();
        assert!(s2r_fs.contains(&Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId)));

        let compute_s2r = lower_cs(&[
            (0xF0C8u64 << 48) | PT,
            (0xF0C8u64 << 48) | (33u64 << 20) | PT,
            (0xF0C8u64 << 48) | (34u64 << 20) | PT,
            (0xF0C8u64 << 48) | (35u64 << 20) | PT,
            (0xF0C8u64 << 48) | (37u64 << 20) | PT,
            (0xF0C8u64 << 48) | (38u64 << 20) | PT,
            (0xF0C8u64 << 48) | (39u64 << 20) | PT,
            EXIT,
        ])
        .unwrap();
        for sv in [
            SysVal::SubgroupLocalInvocationId,
            SysVal::LocalInvocationId(0),
            SysVal::LocalInvocationId(1),
            SysVal::LocalInvocationId(2),
            SysVal::WorkgroupId(0),
            SysVal::WorkgroupId(1),
            SysVal::WorkgroupId(2),
        ] {
            assert!(compute_s2r.contains(&Inst::LoadSysVal(sv)));
        }
        let ald = lower_vs(&[
            (0xEFD8u64 << 48) | (0x2FCu64 << 20) | PT | (255u64 << 8),
            (0xEFD8u64 << 48) | (0x2F8u64 << 20) | PT | (255u64 << 8) | 1,
            EXIT,
        ])
        .unwrap();
        assert!(ald.contains(&Inst::LoadSysVal(SysVal::VertexIndex)));
        assert!(ald.contains(&Inst::LoadSysVal(SysVal::InstanceIndex)));

        let ipa_p =
            lower_fs(&[(0xE000u64 << 48) | (32u64 << 30) | PT | (255u64 << 8), EXIT]).unwrap();
        assert!(ipa_p.contains(&Inst::LoadAttr {
            attr: AttrId::Position(3)
        }));
        let ipa_l =
            lower_fs(&[(0xE000u64 << 48) | (36u64 << 30) | PT | (255u64 << 8), EXIT]).unwrap();
        assert!(!ipa_l.contains(&Inst::LoadAttr {
            attr: AttrId::Position(3)
        }));
        assert!(!ipa_l.iter().any(|i| matches!(i, Inst::FMul(_, _))));
        let ipa_m = lower_fs(&[
            (0xE000u64 << 48) | (1u64 << 54) | (36u64 << 30) | PT | (255u64 << 8),
            EXIT,
        ])
        .unwrap();
        assert!(ipa_m.iter().any(|i| matches!(i, Inst::FMul(_, _))));

        // S2R SR_TID (sysreg 32) packs tid.y into bits [25:16] with width 10 (supports ty >= 256).
        let tid_ir = lower_cs(&[(0xF0C8u64 << 48) | (32u64 << 20) | PT, EXIT]).unwrap();
        assert!(tid_ir.contains(&Inst::ConstU32(10)));
        assert!(!tid_ir.contains(&Inst::ConstU32(8)));
    }

    #[test]
    fn stage2_textures_2d_masks_offsets_and_lod() {
        let texs_rg = lower_fs(&[
            (0xD000u64 << 48)
                | (1u64 << 59)
                | (1u64 << 53)
                | (1u64 << 50)
                | (8u64 << 36)
                | (255u64 << 28)
                | PT,
            EXIT,
        ])
        .unwrap();
        assert!(texs_rg.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_byte_offset: 32,
                ..
            }
        )));
        assert!(
            texs_rg
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 1, .. }))
        );
        assert!(
            !texs_rg
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 0, .. }))
        );
        let texs_rgba = lower_fs(&[
            (0xD000u64 << 48)
                | (1u64 << 59)
                | (1u64 << 53)
                | (4u64 << 50)
                | (8u64 << 36)
                | (2u64 << 28)
                | PT,
            EXIT,
        ])
        .unwrap();
        assert_eq!(
            texs_rgba
                .iter()
                .filter(|i| *i == &Inst::ConstU32(0))
                .count(),
            3
        );

        let tex_mask = lower_fs(&[
            (0xC000u64 << 48) | (7u64 << 51) | (12u64 << 36) | (0x5u64 << 31) | (2u64 << 28) | PT,
            EXIT,
        ])
        .unwrap();
        assert!(tex_mask.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_byte_offset: 48,
                ..
            }
        )));
        assert!(
            tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 0, .. }))
        );
        assert!(
            !tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 1, .. }))
        );
        assert!(
            tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 2, .. }))
        );
        assert!(
            !tex_mask
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 3, .. }))
        );

        let tld_lod0 = lower_fs(&[
            (0x0100u64 << 48) | (3u64 << 20) | PT | (0xFu64 << 12) | 5,
            (0xDC00u64 << 48)
                | (7u64 << 51)
                | (16u64 << 36)
                | (0xAu64 << 31)
                | (2u64 << 28)
                | (5u64 << 20)
                | PT,
            EXIT,
        ])
        .unwrap();
        assert!(tld_lod0.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 64,
                ..
            }
        )));
        assert!(
            !tld_lod0
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 0, .. }))
        );
        assert!(
            tld_lod0
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 1, .. }))
        );
        assert!(
            tld_lod0
                .iter()
                .any(|i| matches!(i, Inst::Vec4ExtractF32 { component: 3, .. }))
        );
        let lod0_zeros = tld_lod0.iter().filter(|i| *i == &Inst::ConstU32(0)).count();
        let tld_lod1 = lower_fs(&[
            (0x0100u64 << 48) | (3u64 << 20) | PT | (0xFu64 << 12) | 5,
            (0xDC00u64 << 48)
                | (1u64 << 55)
                | (7u64 << 51)
                | (16u64 << 36)
                | (0xAu64 << 31)
                | (2u64 << 28)
                | (5u64 << 20)
                | PT,
            EXIT,
        ])
        .unwrap();
        let lod1_zeros = tld_lod1.iter().filter(|i| *i == &Inst::ConstU32(0)).count();
        assert!(lod1_zeros < lod0_zeros);
    }

    #[test]
    fn stage2_tlds_variants_and_fail_closed() {
        // TLDS encoding 2 (coord=(src_a, src_b), lod=0, RG_LUT with dest_b=255, swizzle=4 -> R|G).
        let tlds_enc2_rg = (0xD200u64 << 48)
            | (1u64 << 59) // F32
            | (2u64 << 53) // encoding 2
            | (4u64 << 50) // RG_LUT[4] = R|G
            | (6u64 << 36) // cbuf_offset = 24
            | (255u64 << 28) // dest_b = RZ -> RG_LUT
            | (2u64 << 20)
            | PT
            | (1u64 << 8);
        let t2 = lower_fs(&[tlds_enc2_rg, EXIT]).unwrap();
        assert!(t2.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 24,
                ..
            }
        )));
        assert_eq!(
            t2.iter()
                .filter(|i| matches!(i, Inst::Vec4ExtractF32 { .. }))
                .count(),
            2
        );

        // Real amberlith TLDS encoding 2 words (RGBA_LUT, cbuf_offset 0x1A4*4=1680 and 4*4=16)
        // plus TLDS encoding 5 (aligned even src_a=2, lod=src_b).
        let amb1 = lower_fs(&[0xda50_1a40_2017_0000u64, EXIT]).unwrap();
        assert!(amb1.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 1680,
                ..
            }
        )));
        assert_eq!(
            amb1.iter()
                .filter(|i| matches!(i, Inst::Vec4ExtractF32 { .. }))
                .count(),
            4
        );
        let amb2 = lower_fs(&[0xda50_0040_0087_0802u64, EXIT]).unwrap();
        assert!(amb2.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 16,
                ..
            }
        )));
        let tlds_enc5 = (0xD200u64 << 48)
            | (1u64 << 59)
            | (5u64 << 53)
            | (4u64 << 50)
            | (3u64 << 36)
            | (2u64 << 28)
            | (5u64 << 20)
            | PT
            | (2u64 << 8);
        let t5 = lower_fs(&[tlds_enc5, EXIT]).unwrap();
        assert!(t5.iter().any(|i| matches!(
            i,
            Inst::FetchTex2d {
                cbuf_byte_offset: 12,
                ..
            }
        )));

        // TLDS fail-closed: unaligned src_a in enc 5, invalid encoding (3), bad RGBA swizzle (6).
        for bad in [
            (tlds_enc5 & !(0xFFu64 << 8)) | (1u64 << 8), // enc 5 odd src_a=1
            (0xD200u64 << 48) | (1u64 << 59) | (3u64 << 53) | PT, // invalid enc 3
            (0xD200u64 << 48) | (1u64 << 59) | (2u64 << 53) | (6u64 << 50) | PT, // bad RGBA swizzle
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn stage2_txd_txq_variants_and_fail_closed() {
        // TXD 2D with mask=0xB (R, G, A -> 3 extracts), cbuf_offset=5 -> byte_offset=20.
        // Load 4 distinct f32 constants into R4..R7 (ds/dx=1.0, ds/dy=2.0, dt/dx=3.0, dt/dy=4.0)
        // and verify Maxwell SM_53 interleaved Jacobian mapping: dPdx=(R4,R6), dPdy=(R5,R7).
        let mov32i = |dst: u64, bits: u32| {
            (0x0100u64 << 48) | (u64::from(bits) << 20) | PT | (0xFu64 << 12) | dst
        };
        let txd_2d = (0xDE00u64 << 48)
            | (7u64 << 51) // sparse_pred = PT
            | (5u64 << 36) // cbuf_offset = 20
            | (0xBu64 << 31)
            | (2u64 << 28) // 2D
            | (4u64 << 20)
            | PT
            | (2u64 << 8);
        let nodes = lower_fs_nodes(&[
            mov32i(4, 1.0f32.to_bits()),
            mov32i(5, 2.0f32.to_bits()),
            mov32i(6, 3.0f32.to_bits()),
            mov32i(7, 4.0f32.to_bits()),
            txd_2d,
            EXIT,
        ]);
        let resolve_f32_bits = |id: crate::ir::ValueId| -> u32 {
            let mut cur = id;
            loop {
                let (_, inst) = nodes.iter().find(|(nid, _)| *nid == cur).unwrap();
                match inst {
                    Inst::ConstF32(bits) | Inst::ConstU32(bits) => return *bits,
                    Inst::BitcastU32ToF32(src) | Inst::BitcastF32ToU32(src) => cur = *src,
                    other => panic!("unexpected gradient source inst: {other:?}"),
                }
            }
        };
        let grad_ids = nodes
            .iter()
            .find_map(|(_, i)| match *i {
                Inst::SampleTex2dGrad {
                    cbuf_byte_offset: 20,
                    ddx_x,
                    ddx_y,
                    ddy_x,
                    ddy_y,
                    ..
                } => Some([ddx_x, ddx_y, ddy_x, ddy_y]),
                _ => None,
            })
            .expect("expected SampleTex2dGrad at cbuf_byte_offset 20");
        assert_eq!(
            grad_ids.map(resolve_f32_bits),
            [
                1.0f32.to_bits(),
                3.0f32.to_bits(),
                2.0f32.to_bits(),
                4.0f32.to_bits(),
            ]
        );
        assert_eq!(
            nodes
                .iter()
                .filter(|(_, i)| matches!(i, Inst::Vec4ExtractF32 { .. }))
                .count(),
            3
        );
        // TXD 3D (4) now succeeds.
        assert!(lower_fs(&[(txd_2d & !(7u64 << 28)) | (4u64 << 28), EXIT]).is_ok());
        for bad in [
            txd_2d | (1u64 << 50),                   // lc
            (txd_2d & !(7u64 << 28)) | (5u64 << 28), // Array3D
            txd_2d & !(7u64 << 51),                  // sparse_pred != 7
        ] {
            assert!(matches!(
                lower_fs(&[bad, EXIT]),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }

        // TXQ Dimension mode (mode=1, mask=0xF: width, height, depth=0, levels), cbuf_offset=7 -> byte_offset=28.
        let txq_dim =
            (0xDF48u64 << 48) | (7u64 << 36) | (0xFu64 << 31) | (1u64 << 22) | PT | (1u64 << 8);
        let tq = lower_fs(&[txq_dim, EXIT]).unwrap();
        assert!(tq.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize {
                cbuf_byte_offset: 28,
                component: 0,
                ..
            }
        )));
        assert!(tq.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize {
                cbuf_byte_offset: 28,
                component: 1,
                ..
            }
        )));
        assert_eq!(
            tq.iter()
                .filter(|i| matches!(
                    i,
                    Inst::QueryTex2dLevels {
                        cbuf_binding: None,
                        cbuf_byte_offset: 28,
                        heap_handle: _,
                    }
                ))
                .count(),
            1
        );
        // TXQ partial mask (0x1 = width only) must NOT emit height or levels queries.
        let txq_w = (txq_dim & !(0xFu64 << 31)) | (1u64 << 31);
        let tqw = lower_fs(&[txq_w, EXIT]).unwrap();
        assert!(tqw.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize {
                cbuf_byte_offset: 28,
                component: 0,
                ..
            }
        )));
        assert!(!tqw.iter().any(|i| matches!(
            i,
            Inst::QueryTex2dSize { component: 1, .. } | Inst::QueryTex2dLevels { .. }
        )));
        // TXQ non-Dimension mode (mode=2 TextureType) fails closed.
        assert!(matches!(
            lower_fs(&[(txq_dim & !(7u64 << 22)) | (2u64 << 22), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn stage2_bindless_textures_2d_and_fail_closed() {
        // LDC.32 Rd, c[0x0][byte_off] (base = RZ = 255, size = 4 = 32-bit).
        let ldc_u32 = |rd: u64, byte_off: u64| -> u64 {
            (0xEF90u64 << 48) | (4u64 << 48) | ((byte_off & 0xFFFF) << 20) | PT | (255u64 << 8) | rd
        };
        // MOV32I Rd, imm32 (lane mask 0xF in bits [15:12]).
        let mov32i = |rd: u64, imm: u32| -> u64 {
            (0x0100u64 << 48) | (u64::from(imm) << 20) | PT | (0xFu64 << 12) | rd
        };

        // 1. TEX_b: handle in R4 (loaded via LDC c[0][0x20] = 32), coords in R2..R3, dest R0..R3.
        let tex_b = (0xDE80u64 << 48)
            | (7u64 << 51) // sparse_pred = PT
            | (0xFu64 << 31) // RGBA mask
            | (2u64 << 28) // 2D
            | (4u64 << 20) // meta_reg = R4 (handle)
            | PT
            | (2u64 << 8); // coord_reg = R2
        let tb = lower_fs(&[ldc_u32(4, 0x20), tex_b, EXIT]).unwrap();
        assert!(tb.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_byte_offset: 0x20,
                ..
            }
        )));
        // TEX_b fail-closed: invalid blod (4), lc (bit 40), untraceable handle.
        assert!(matches!(
            lower_fs(&[ldc_u32(4, 0x20), tex_b | (4u64 << 37), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[ldc_u32(4, 0x20), tex_b | (1u64 << 40), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[mov32i(4, 0x1234), tex_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        let lower_fs_prog = |insns: &[u64]| {
            let hdr =
                MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
                    .unwrap();
            lower_maxwell(&hdr, &pack_bundles(insns), &TranslateConfig::default())
                .unwrap()
                .program
        };

        // 2. TLD_b with has_lod=1: handle in R4 (cbuf 0x28), lod in R5 (const 3), coords in R2..R3.
        let fetch_b = (0xDD00u64 << 48)
            | (1u64 << 55) // has_lod
            | (7u64 << 51) // sparse_pred = PT
            | (0xFu64 << 31)
            | (2u64 << 28) // 2D
            | (4u64 << 20) // meta_reg = R4 (handle), R5 (lod)
            | PT
            | (2u64 << 8); // coord_reg = R2
        let lb_prog = lower_fs_prog(&[ldc_u32(4, 0x28), mov32i(5, 3), fetch_b, EXIT]);
        let fetch = lb_prog.blocks[0]
            .insts
            .iter()
            .find_map(|n| match n.inst {
                Inst::FetchTex2d {
                    cbuf_byte_offset,
                    lod,
                    ..
                } => Some((cbuf_byte_offset, lod)),
                _ => None,
            })
            .unwrap();
        assert_eq!(fetch.0, 0x28);
        assert_eq!(lb_prog.get_inst(fetch.1).unwrap().inst, Inst::ConstU32(3));
        // TLD_b untraceable handle fails closed.
        assert!(matches!(
            lower_fs(&[mov32i(4, 0x99), fetch_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // 3. TXD_b: handle in R2 (cbuf 0x30), coords in R3..R4, derivs in R8..R11.
        let grad_b = (0xDE40u64 << 48)
            | (7u64 << 51) // sparse_pred = PT
            | (0xFu64 << 31)
            | (2u64 << 28) // 2D
            | (8u64 << 20) // deriv_reg = R8
            | PT
            | (2u64 << 8); // base_reg = R2 (handle), R3..R4 (coords)
        let db_prog = lower_fs_prog(&[
            ldc_u32(2, 0x30),
            mov32i(3, 0.25f32.to_bits()),
            mov32i(4, 0.75f32.to_bits()),
            grad_b,
            EXIT,
        ]);
        let grad = db_prog.blocks[0]
            .insts
            .iter()
            .find_map(|n| match n.inst {
                Inst::SampleTex2dGrad {
                    cbuf_byte_offset,
                    coord_u,
                    coord_v,
                    ..
                } => Some((cbuf_byte_offset, coord_u, coord_v)),
                _ => None,
            })
            .unwrap();
        assert_eq!(grad.0, 0x30);
        // coord_u comes from R3 (0.25), coord_v comes from R4 (0.75), NOT R2 (handle).
        let bitcast_src = |id| match db_prog.get_inst(id).unwrap().inst {
            Inst::BitcastU32ToF32(src) => db_prog.get_inst(src).unwrap().inst.clone(),
            ref other => other.clone(),
        };
        assert_eq!(bitcast_src(grad.1), Inst::ConstU32(0.25f32.to_bits()));
        assert_eq!(bitcast_src(grad.2), Inst::ConstU32(0.75f32.to_bits()));
        // TXD_b untraceable handle fails closed.
        assert!(matches!(
            lower_fs(&[mov32i(2, 0x55), grad_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // 4. TXQ_b: handle in R2 (cbuf 0x38), lod in R3 (const 2), Dimension mode, mask 0b1011.
        let query_b = (0xDF50u64 << 48)
            | (0b1011u64 << 31)
            | (1u64 << 22) // Dimension
            | PT
            | (2u64 << 8); // src_reg = R2 (handle), R3 (lod)
        let qb_prog = lower_fs_prog(&[ldc_u32(2, 0x38), mov32i(3, 2), query_b, EXIT]);
        let q_size = qb_prog.blocks[0]
            .insts
            .iter()
            .find_map(|n| match n.inst {
                Inst::QueryTex2dSize {
                    cbuf_binding: Some(0),
                    cbuf_byte_offset,
                    heap_handle: _,
                    lod,
                    component: 0,
                } => Some((cbuf_byte_offset, lod)),
                _ => None,
            })
            .unwrap();
        assert_eq!(q_size.0, 0x38);
        assert_eq!(qb_prog.get_inst(q_size.1).unwrap().inst, Inst::ConstU32(2));
        assert!(qb_prog.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::QueryTex2dLevels {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0x38,
                heap_handle: _,
            }
        )));
        // TXQ_b untraceable handle fails closed.
        assert!(matches!(
            lower_fs(&[mov32i(2, 0x77), query_b, EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn stage2_bindless_strict_origin_and_cbuf_bank_disambiguation() {
        use crate::ir::pass::{IrPassBudget, collect_resources};
        // LDC.32 Rd, c[bank][byte_off] (base = RZ = 255, size = 4 = 32-bit, bank = bits [40:36]).
        let ldc_bank = |rd: u64, bank: u64, byte_off: u64| -> u64 {
            (0xEF90u64 << 48)
                | (4u64 << 48)
                | ((bank & 0x1F) << 36)
                | ((byte_off & 0xFFFF) << 20)
                | PT
                | (255u64 << 8)
                | rd
        };
        // SEL Rd, Ra, Rb, P0 (opcode 0x5CA0, pred P0 in [41:39]).
        let sel_reg = |rd: u64, ra: u64, rb: u64| -> u64 {
            (0x5CA0u64 << 48) | (rb << 20) | PT | (ra << 8) | rd
        };
        let tex_b_r4 = (0xDE80u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | (4u64 << 20)
            | PT
            | (2u64 << 8);

        // Divergent Select offsets (c[0][0x10] vs c[0][0x20]) -> fail closed.
        assert!(matches!(
            lower_fs(&[
                ldc_bank(5, 0, 0x10),
                ldc_bank(6, 0, 0x20),
                sel_reg(4, 5, 6),
                tex_b_r4,
                EXIT,
            ]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        // Divergent Select banks (c[0][0x10] vs c[2][0x10]) -> fail closed.
        assert!(matches!(
            lower_fs(&[
                ldc_bank(5, 0, 0x10),
                ldc_bank(6, 2, 0x10),
                sel_reg(4, 5, 6),
                tex_b_r4,
                EXIT,
            ]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        // Identical Select (c[2][0x10] vs c[2][0x10]) -> succeeds with cbuf_binding: Some(2)!
        let ok_ir = lower_fs(&[
            ldc_bank(5, 2, 0x10),
            ldc_bank(6, 2, 0x10),
            sel_reg(4, 5, 6),
            tex_b_r4,
            EXIT,
        ])
        .unwrap();
        assert!(ok_ir.iter().any(|i| matches!(
            i,
            Inst::SampleTex2d {
                cbuf_binding: Some(2),
                cbuf_byte_offset: 0x10,
                ..
            }
        )));

        // Bound TEX at 0x10 (cbuf_offset word = 4) alongside bindless TEX_b from c[2][0x10] ->
        // collect_resources emits TWO distinct Texture2dBindings: None and Some(2)!
        let bound_tex = (0xC000u64 << 48)
            | (7u64 << 51)
            | (4u64 << 36)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | PT
            | (2u64 << 8);
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x000F, false)).unwrap();
        let mut prog = lower_maxwell(
            &hdr,
            &pack_bundles(&[ldc_bank(4, 2, 0x10), bound_tex, tex_b_r4, EXIT]),
            &TranslateConfig::default(),
        )
        .unwrap()
        .program;
        collect_resources(&mut prog, &mut IrPassBudget::new(256)).unwrap();
        assert_eq!(prog.resources.textures_2d.len(), 2);
        assert_eq!(prog.resources.textures_2d[0].cbuf_binding, None);
        assert_eq!(prog.resources.textures_2d[0].cbuf_byte_offset, 0x10);
        assert_eq!(prog.resources.textures_2d[1].cbuf_binding, Some(2));
        assert_eq!(prog.resources.textures_2d[1].cbuf_byte_offset, 0x10);
        assert_ne!(
            prog.resources.textures_2d[0].binding,
            prog.resources.textures_2d[1].binding
        );
    }

    fn lower_fs_ir(insns: &[u64]) -> crate::ir::IrProgram {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x000F, false)).unwrap();
        let mut all = insns.to_vec();
        all.push(EXIT);
        lower_maxwell(&hdr, &pack_bundles(&all), &TranslateConfig::default())
            .unwrap()
            .program
    }

    #[test]
    fn w22c_lower_texs_and_tlds_exact_ir() {
        use crate::ir::{TexLodMode, TexTarget};
        const PT: u64 = 7u64 << 16;

        let lod_kind = |m: TexLodMode| -> u8 {
            match m {
                TexLodMode::Implicit => 0,
                TexLodMode::Bias(_) => 1,
                TexLodMode::ExplicitLod(_) => 2,
            }
        };

        // 1. TEXS: all 14 modes with cbuf_off=4 (byte 0x10), F32, RGBA (mask_idx=4, dst_a=0, dst_b=2).
        let texs_cases: [(u64, TexTarget, u8, bool); 14] = [
            (0, TexTarget::Color1D, 2, false),
            (1, TexTarget::Color2D, 0, false),
            (2, TexTarget::Color2D, 2, false),
            (3, TexTarget::Color2D, 2, false),
            (4, TexTarget::Color2D, 0, true),
            (5, TexTarget::Color2D, 2, true),
            (6, TexTarget::Color2D, 2, true),
            (7, TexTarget::ColorArray2D, 0, false),
            (8, TexTarget::ColorArray2D, 2, false),
            (9, TexTarget::ColorArray2D, 2, true),
            (10, TexTarget::Color3D, 0, false),
            (11, TexTarget::Color3D, 2, false),
            (12, TexTarget::ColorCube, 0, false),
            (13, TexTarget::ColorCube, 2, false),
        ];
        let mov_r6_1f =
            (0x0100u64 << 48) | (u64::from(1.0_f32.to_bits()) << 20) | PT | (0xFu64 << 12) | 6;
        for (mode, exp_target, exp_lod, exp_dc) in texs_cases {
            let insn = (0xD000u64 << 48)
                | (1u64 << 59)
                | (mode << 53)
                | (4u64 << 50)
                | (4u64 << 36)
                | (2u64 << 28)
                | (6u64 << 20)
                | PT
                | (4u64 << 8);
            let prog = lower_fs_ir(&[mov_r6_1f, insn]);
            let insts = &prog.blocks[0].insts;
            let found = insts.iter().any(|n| match n.inst {
                Inst::SampleTex {
                    cbuf_byte_offset,
                    target,
                    lod,
                    dref,
                    ..
                } => {
                    cbuf_byte_offset == 0x10
                        && target == exp_target
                        && lod_kind(lod) == exp_lod
                        && dref.is_some() == exp_dc
                        && (mode != 5
                            || matches!(
                                lod,
                                TexLodMode::ExplicitLod(lv)
                                    if prog.get_inst(lv).is_none_or(|v| v.inst != Inst::ConstF32(0))
                            ))
                        && (mode != 6
                            || matches!(
                                lod,
                                TexLodMode::ExplicitLod(lv)
                                    if prog.get_inst(lv).is_some_and(|v| v.inst == Inst::ConstF32(0))
                            ))
                }
                Inst::SampleTex2d {
                    cbuf_byte_offset, ..
                } => cbuf_byte_offset == 0x10 && exp_target == TexTarget::Color2D && !exp_dc,
                _ => false,
            });
            assert!(found, "TEXS mode={mode} missing expected sample inst");
            if exp_dc {
                // Shadow DC emits ConstF32(1.0) ONLY once (for comp 3; mutating == to != emits 3 times!).
                let one_count = insts
                    .iter()
                    .filter(|n| n.inst == Inst::ConstF32(1.0_f32.to_bits()))
                    .count();
                assert_eq!(
                    one_count, 1,
                    "TEXS mode={mode} DC should emit exactly 1 ConstF32(1.0)"
                );
            }
            if mode == 7 {
                assert!(insts.iter().any(|n| matches!(
                    n.inst,
                    Inst::SampleTex {
                        lod: TexLodMode::Implicit,
                        ..
                    }
                )));
            }
            if mode == 11 {
                assert!(insts.iter().any(|n| matches!(
                    n.inst,
                    Inst::SampleTex {
                        target: TexTarget::Color3D,
                        lod: TexLodMode::ExplicitLod(lv),
                        ..
                    } if prog.get_inst(lv).is_some_and(|v| v.inst == Inst::ConstF32(0))
                )));
            }
        }
        // TEXS F16 (bit 59 = 0) across 1-, 2-, 3-, and 4-component masks emits 1 or 2 PackHalf2x16 ops.
        for (mask_idx, dest_b, exp_packs) in
            [(0u64, 255u64, 1usize), (4, 255, 1), (0, 2, 2), (4, 2, 2)]
        {
            let insn = (0xD000u64 << 48)
                | (3u64 << 53)
                | (mask_idx << 50)
                | (dest_b << 28)
                | (6u64 << 20)
                | PT
                | (4u64 << 8);
            let prog_f16 = lower_fs_ir(&[insn]);
            let pack_count = prog_f16.blocks[0]
                .insts
                .iter()
                .filter(|n| matches!(n.inst, Inst::PackHalf2x16(..)))
                .count();
            assert_eq!(
                pack_count, exp_packs,
                "F16 mask_idx={mask_idx} dest_b={dest_b}"
            );
        }
    }

    #[test]
    fn w22c_lower_tlds_exact_ir() {
        use crate::ir::TexTarget;
        const PT: u64 = 7u64 << 16;

        // 2. TLDS: all 9 encodings with cbuf_off=4 (byte 0x10).
        let tlds_cases: [(u64, TexTarget, bool, bool, bool); 9] = [
            (0, TexTarget::Color1D, false, false, false),
            (1, TexTarget::Color1D, true, false, false),
            (2, TexTarget::Color2D, false, false, false),
            (4, TexTarget::Color2D, false, true, false),
            (5, TexTarget::Color2D, true, false, false),
            (6, TexTarget::Color2DMs, false, false, true),
            (7, TexTarget::Color3D, false, false, false),
            (8, TexTarget::ColorArray2D, false, false, false),
            (12, TexTarget::Color2D, true, true, false),
        ];
        let mov32i_r6_2 = (0x0100u64 << 48) | (2u64 << 20) | PT | (0xFu64 << 12) | 6;
        let mov32i_r7_2 = (0x0100u64 << 48) | (2u64 << 20) | PT | (0xFu64 << 12) | 7;
        for (enc, exp_target, exp_lod, exp_aoffi, exp_ms) in tlds_cases {
            let insn = (0xD200u64 << 48)
                | (1u64 << 59)
                | (enc << 53)
                | (4u64 << 50)
                | (4u64 << 36)
                | (2u64 << 28)
                | (6u64 << 20)
                | PT
                | (4u64 << 8);
            let prog = lower_fs_ir(&[mov32i_r6_2, mov32i_r7_2, insn]);
            let insts = &prog.blocks[0].insts;
            let matched = insts.iter().any(|n| match n.inst {
                Inst::FetchTex {
                    cbuf_byte_offset: 0x10,
                    target,
                    lod,
                    sample_index,
                    offset,
                    ..
                } => {
                    let lod_is_zero = prog
                        .get_inst(lod)
                        .is_some_and(|v| v.inst == Inst::ConstU32(0));
                    target == exp_target
                        && lod_is_zero != exp_lod
                        && sample_index.is_some() == exp_ms
                        && offset[0].is_some() == exp_aoffi
                }
                Inst::FetchTex2d {
                    cbuf_byte_offset: 0x10,
                    ..
                } => exp_target == TexTarget::Color2D && !exp_aoffi && !exp_ms,
                _ => false,
            });
            assert!(matched, "TLDS enc={enc} mismatch");
        }
        // TLDS F16 (bit 59 = 0) with enc=5 (2D.LL, bypasses F32 FetchTex2d fast path) emits PackHalf2x16 + no AOFFI.
        let tlds_f16_enc5 = (0xD200u64 << 48)
            | (5u64 << 53)
            | (4u64 << 50)
            | (2u64 << 28)
            | (6u64 << 20)
            | PT
            | (4u64 << 8);
        let prog_tf16 = lower_fs_ir(&[mov32i_r6_2, tlds_f16_enc5]);
        assert!(
            prog_tf16.blocks[0]
                .insts
                .iter()
                .any(|n| matches!(n.inst, Inst::PackHalf2x16(..)))
        );
        assert!(prog_tf16.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::FetchTex {
                target: TexTarget::Color2D,
                offset: [None, None, None],
                ..
            }
        )));
    }

    #[test]
    fn w22c_lower_tex_tld_txd_exact_ir() {
        use crate::ir::{TexLodMode, TexTarget};
        const PT: u64 = 7u64 << 16;

        let lod_kind = |m: TexLodMode| -> u8 {
            match m {
                TexLodMode::Implicit => 0,
                TexLodMode::Bias(_) => 1,
                TexLodMode::ExplicitLod(_) => 2,
            }
        };

        // 1. TEX: blod 0..7 with write_mask = 0x3 (2 outputs, kills mask bit mutants) + DC-only (no aoffi).
        for (blod, exp_mode) in [(0u64, 0u8), (1, 2), (2, 1), (3, 2), (6, 1), (7, 2)] {
            let insn = (0xC000u64 << 48)
                | (blod << 55)
                | (1u64 << 54) // aoffi
                | (7u64 << 51)
                | (1u64 << 50) // dc
                | (4u64 << 36) // cbuf_off = 4 -> 0x10
                | (0x3u64 << 31) // write_mask = RG (2 components)
                | (2u64 << 28) // 2D
                | (6u64 << 20)
                | PT
                | (4u64 << 8);
            let prog = lower_fs_ir(&[insn]);
            assert!(
                prog.blocks[0].insts.iter().any(|n| matches!(
                    n.inst,
                    Inst::SampleTex {
                        cbuf_byte_offset: 0x10,
                        target: TexTarget::Color2D,
                        lod,
                        dref: Some(_),
                        offset: [Some(_), Some(_), None],
                        ..
                    } if lod_kind(lod) == exp_mode
                        && (blod != 1
                            || matches!(
                                lod,
                                TexLodMode::ExplicitLod(lv)
                                    if prog.get_inst(lv).is_some_and(|v| v.inst == Inst::ConstF32(0))
                            ))
                )),
                "TEX blod={blod} mismatch"
            );
            let ext_cnt = prog.blocks[0]
                .insts
                .iter()
                .filter(|n| matches!(n.inst, Inst::Vec4ExtractF32 { .. }))
                .count();
            assert_eq!(ext_cnt, 0, "DC TEX should not ExtractVec4");
        }
        // TEX 2D with dc=false, aoffi=true, blod=0, write_mask=0x1 (1 component -> kills & -> ^).
        let tex_aoffi_only = (0xC000u64 << 48)
            | (1u64 << 54)
            | (7u64 << 51)
            | (0x1u64 << 31)
            | (2u64 << 28)
            | (6u64 << 20)
            | PT
            | (4u64 << 8);
        let prog_ao = lower_fs_ir(&[tex_aoffi_only]);
        assert!(prog_ao.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::SampleTex {
                offset: [Some(_), Some(_), None],
                ..
            }
        )));
        assert_eq!(
            prog_ao.blocks[0]
                .insts
                .iter()
                .filter(|n| matches!(n.inst, Inst::Vec4ExtractF32 { .. }))
                .count(),
            1
        );

        // 2. TLD: 2D with AOFFI + write_mask=0x1 + cbuf_off=4 -> FetchTex with non-None coords & 1 Vec4ExtractF32.
        let tld_2d_aoffi = (0xDC00u64 << 48)
            | (7u64 << 51) // sparse_pred = PT
            | (4u64 << 36)
            | (1u64 << 35) // aoffi
            | (0x1u64 << 31)
            | (2u64 << 28)
            | (6u64 << 20)
            | PT
            | (4u64 << 8);
        let prog_tld = lower_fs_ir(&[tld_2d_aoffi]);
        assert!(prog_tld.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::FetchTex {
                cbuf_byte_offset: 0x10,
                target: TexTarget::Color2D,
                coords: [Some(_), Some(_), None, None],
                offset: [Some(_), Some(_), None],
                ..
            }
        )));
        assert_eq!(
            prog_tld.blocks[0]
                .insts
                .iter()
                .filter(|n| matches!(n.inst, Inst::Vec4ExtractF32 { .. }))
                .count(),
            1
        );

        // 3. TXD: 1D (0), Array1D (1), 2D (2), Array2D (3) + AOFFI + write_mask=0x1 + cbuf_off=4.
        for (dim, exp_target, exp_coords, exp_grads) in [
            (0u64, TexTarget::Color1D, 1usize, 1usize),
            (1, TexTarget::ColorArray1D, 2, 1),
            (2, TexTarget::Color2D, 2, 2),
            (3, TexTarget::ColorArray2D, 3, 2),
        ] {
            let insn = (0xDE00u64 << 48)
                | (7u64 << 51)
                | (4u64 << 36)
                | (1u64 << 35) // aoffi
                | (0x1u64 << 31)
                | (dim << 28)
                | (8u64 << 20)
                | PT
                | (4u64 << 8);
            let prog = lower_fs_ir(&[insn]);
            assert!(
                prog.blocks[0].insts.iter().any(|n| matches!(
                    n.inst,
                    Inst::SampleTexGrad {
                        cbuf_byte_offset: 0x10,
                        target,
                        coords,
                        ddx,
                        offset,
                        ..
                    } if target == exp_target
                        && coords.iter().filter(|c| c.is_some()).count() == exp_coords
                        && ddx.iter().filter(|g| g.is_some()).count() == exp_grads
                        && offset[0].is_some()
                )),
                "TXD dim={dim} mismatch"
            );
            assert_eq!(
                prog.blocks[0]
                    .insts
                    .iter()
                    .filter(|n| matches!(n.inst, Inst::Vec4ExtractF32 { .. }))
                    .count(),
                1
            );
        }
    }

    #[test]
    fn w22c_lower_tld4_and_tld4s_exact_ir() {
        use crate::ir::TexTarget;
        const PT: u64 = 7u64 << 16;

        // 1. TLD4: component 0..=3, aoffi, dc, cbuf_off=4, write_mask=0x3, target 2D (2) & Array2D (3).
        for (comp, aoffi, dc, dim, exp_target) in [
            (0u64, false, false, 2u64, TexTarget::Color2D),
            (1, true, false, 2, TexTarget::Color2D),
            (2, false, true, 3, TexTarget::ColorArray2D),
            (3, true, true, 2, TexTarget::Color2D),
        ] {
            let insn = (0xC800u64 << 48)
                | (comp << 56)
                | (u64::from(aoffi) << 54)
                | (7u64 << 51)
                | (u64::from(dc) << 50)
                | (4u64 << 36)
                | (0x1u64 << 31)
                | (dim << 28)
                | (8u64 << 20)
                | PT
                | (4u64 << 8);
            let prog = lower_fs_ir(&[insn]);
            assert!(
                prog.blocks[0].insts.iter().any(|n| matches!(
                    n.inst,
                    Inst::GatherTex {
                        cbuf_byte_offset: 0x10,
                        target,
                        component,
                        dref,
                        offset,
                        ..
                    } if target == exp_target
                        && u64::from(component) == comp
                        && dref.is_some() == dc
                        && offset[0].is_some() == aoffi
                )),
                "TLD4 comp={comp} aoffi={aoffi} dc={dc} mismatch"
            );
            assert_eq!(
                prog.blocks[0]
                    .insts
                    .iter()
                    .filter(|n| matches!(n.inst, Inst::Vec4ExtractF32 { .. }))
                    .count(),
                1
            );
        }
        // TLD4_b (bindless): component=2 at bits 39:38, offset_type=1 (aoffi) at bits 37:36, handle from c[1][0x08].
        let ldc_r8 =
            (0xEF90u64 << 48) | (4u64 << 48) | (1u64 << 36) | (8u64 << 20) | PT | (255u64 << 8) | 8;
        let tld4_b = (0xDEC0u64 << 48)
            | (7u64 << 51)
            | (2u64 << 38) // component = 2
            | (1u64 << 36) // offset_type = 1 (aoffi)
            | (0x3u64 << 31)
            | (2u64 << 28)
            | (8u64 << 20)
            | PT
            | (4u64 << 8);
        let prog_b = lower_fs_ir(&[ldc_r8, tld4_b]);
        assert!(prog_b.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::GatherTex {
                cbuf_binding: Some(1),
                cbuf_byte_offset: 8,
                component: 2,
                offset: [Some(_), Some(_), None],
                ..
            }
        )));

        // 2. TLD4S: inverted bit 55 (0=F32, 1=F16), component 0..=3, aoffi, dc, cbuf_off=4.
        for (is_f16, comp, aoffi, dc) in [
            (false, 0u64, false, false),
            (false, 1, true, false),
            (false, 2, false, true),
            (true, 3, true, true),
        ] {
            let insn = (0xDF00u64 << 48)
                | (u64::from(is_f16) << 55)
                | (comp << 52)
                | (u64::from(aoffi) << 51)
                | (u64::from(dc) << 50)
                | (4u64 << 36)
                | (2u64 << 28)
                | (6u64 << 20)
                | PT
                | (4u64 << 8);
            let prog = lower_fs_ir(&[insn]);
            let insts = &prog.blocks[0].insts;
            assert!(
                insts.iter().any(|n| matches!(
                    n.inst,
                    Inst::GatherTex {
                        cbuf_byte_offset: 0x10,
                        target: TexTarget::Color2D,
                        component,
                        dref,
                        offset,
                        ..
                    } if u64::from(component) == comp
                        && dref.is_some() == dc
                        && offset[0].is_some() == aoffi
                )),
                "TLD4S f16={is_f16} comp={comp} aoffi={aoffi} dc={dc} mismatch"
            );
            assert_eq!(
                insts
                    .iter()
                    .any(|n| matches!(n.inst, Inst::PackHalf2x16 { .. })),
                is_f16
            );
        }

        // [B1] TLD rejects Cube/ArrayCube targets and TLD.MS with explicit LOD.
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x000F, false)).unwrap();
        let tld_cube = (0xDC00u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (6u64 << 28) // Cube
            | (6u64 << 20)
            | PT
            | (4u64 << 8);
        let tld_cube_arr = (0xDC00u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (7u64 << 28) // ArrayCube
            | (6u64 << 20)
            | PT
            | (4u64 << 8);
        let tld_ms_lod = (0xDC00u64 << 48)
            | (1u64 << 55) // has_lod
            | (7u64 << 51)
            | (1u64 << 50) // multisample
            | (0xFu64 << 31)
            | (2u64 << 28) // 2D
            | (6u64 << 20)
            | PT
            | (4u64 << 8);
        for bad in [tld_cube, tld_cube_arr, tld_ms_lod] {
            assert!(matches!(
                lower_maxwell(
                    &hdr,
                    &pack_bundles(&[bad, EXIT]),
                    &TranslateConfig::default()
                ),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn w25b_s2r_laneid_masked_only_on_wave64() {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x000F, false)).unwrap();
        let s2r_laneid = (0xF0C8u64 << 48) | PT; // S2R R0, SR_LANEID (sysreg 0)
        let s2r_eqmask = (0xF0C8u64 << 48) | (56u64 << 20) | PT; // S2R R0, SR_EQMASK
        let code_lane = pack_bundles(&[s2r_laneid, EXIT]);
        let code_mask = pack_bundles(&[s2r_eqmask, EXIT]);

        let cfg32 = TranslateConfig {
            device_caps: crate::contract::DeviceCaps {
                subgroup_size: 32,
                ..crate::contract::DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let cfg64 = TranslateConfig {
            device_caps: crate::contract::DeviceCaps {
                subgroup_size: 64,
                ..crate::contract::DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };

        let insts_32: Vec<Inst> = lower_maxwell(&hdr, &code_lane, &cfg32)
            .unwrap()
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect();
        let insts_64: Vec<Inst> = lower_maxwell(&hdr, &code_lane, &cfg64)
            .unwrap()
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect();
        let insts_eq64: Vec<Inst> = lower_maxwell(&hdr, &code_mask, &cfg64)
            .unwrap()
            .program
            .blocks
            .into_iter()
            .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
            .collect();

        assert!(
            !insts_32.iter().any(|i| matches!(i, Inst::BitAnd(_, _))),
            "Wave32 SR_LANEID must not emit extra & 31 mask"
        );
        assert!(
            insts_64.contains(&Inst::ConstU32(31))
                && insts_64.iter().any(|i| matches!(i, Inst::BitAnd(_, _))),
            "Wave64 SR_LANEID must mask with & 31"
        );
        assert!(
            !insts_eq64.iter().any(|i| matches!(i, Inst::BitAnd(_, _))),
            "non-SR_LANEID S2R must not emit & 31 mask on Wave64"
        );
    }
}
