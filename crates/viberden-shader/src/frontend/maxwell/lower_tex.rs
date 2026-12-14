//! Maxwell `SM_53` special register (`S2R`) and texture lowering (`TEXS`, `TLDS`, `TXD`, `TXQ`, `TEX`, `TLD`).
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use crate::contract::{ShaderError, ShaderStage};
use crate::frontend::maxwell::decode::{
    TEXS_RG_LUT, TEXS_RGBA_LUT, TexsLodMode, TexsPrecision, TexsTarget, decode_texs,
};
use crate::frontend::maxwell::lower::{LowerCtx, reg_field};
use crate::ir::{Inst, IrType, SysVal, ValueId};

impl LowerCtx<'_> {
    pub(super) fn lower_s2r(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest = reg_field(raw, 0);
        let sv = match (raw >> 20) & 0xFF {
            0 => SysVal::SubgroupLocalInvocationId,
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
        let val = self.emit(Some(IrType::U32), Inst::LoadSysVal(sv));
        self.write_u32(dest, val, guard);
        Ok(())
    }

    fn store_swizzled_vec4(
        &mut self,
        sample: ValueId,
        dest_a: u8,
        dest_b: u8,
        mask: u8,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let mut store_idx = 0u8;
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let target_reg = match store_idx {
                0 => dest_a,
                1 => {
                    if !dest_a.is_multiple_of(2) {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "unaligned TEXS/TLDS dest_reg_a",
                        });
                    }
                    dest_a.saturating_add(1)
                }
                2 => dest_b,
                _ => {
                    if !dest_b.is_multiple_of(2) {
                        return Err(ShaderError::UnsupportedFeature {
                            offset,
                            detail: "unaligned TEXS/TLDS dest_reg_b",
                        });
                    }
                    dest_b.saturating_add(1)
                }
            };
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(target_reg, extracted, guard);
            store_idx = store_idx.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_texs(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let desc = decode_texs(raw, offset)?;
        if desc.lod_mode == TexsLodMode::Implicit && self.header.stage != ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "implicit-LOD TEXS only valid in fragment stage",
            });
        }
        if desc.precision != TexsPrecision::F32
            || desc.target != TexsTarget::Color2D
            || desc.lod_mode != TexsLodMode::Implicit
            || desc.depth_compare
        {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TEXS only supports 2D F32 implicit-LOD sampling",
            });
        }
        let coord_u = self.read_f32(desc.src_reg_a);
        let coord_v = self.read_f32(desc.src_reg_b);
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
                cbuf_binding: None,
                cbuf_byte_offset: desc.cbuf_byte_offset,
                coord_u,
                coord_v,
            },
        );
        self.store_swizzled_vec4(
            sample,
            desc.dest_reg_a,
            desc.dest_reg_b,
            desc.component_mask,
            guard,
            offset,
        )
    }

    pub(super) fn lower_tlds(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let precision_f32 = ((raw >> 59) & 1) != 0;
        if !precision_f32 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TLDS F16 precision not supported",
            });
        }
        let encoding = (raw >> 53) & 0x0F;
        let src_a = reg_field(raw, 8);
        let src_b = reg_field(raw, 20);
        let (coord_x, coord_y, lod) = match encoding {
            2 => (
                self.read_u32(src_a),
                self.read_u32(src_b),
                self.const_u32(0),
            ),
            5 => {
                if !src_a.is_multiple_of(2) {
                    return Err(ShaderError::UnsupportedFeature {
                        offset,
                        detail: "unaligned TLDS src_reg_a",
                    });
                }
                (
                    self.read_u32(src_a),
                    self.read_u32(src_a.saturating_add(1)),
                    self.read_u32(src_b),
                )
            }
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "TLDS only supports 2D non-offset non-MS encodings 2 and 5",
                });
            }
        };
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
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex2d {
                cbuf_binding: None,
                cbuf_byte_offset,
                coord_x,
                coord_y,
                lod,
            },
        );
        self.store_swizzled_vec4(sample, dest_a, dest_b, mask, guard, offset)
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
        if tex_type != 2 || aoffi || lc || sparse_pred != 7 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TXD only supports 2D without offset/clamp/sparse",
            });
        }
        let mut base_reg = reg_field(raw, 8);
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(base_reg);
            base_reg = base_reg.saturating_add(1);
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
            )
        };
        let deriv_reg = reg_field(raw, 20);
        let coord_u = self.read_f32(base_reg);
        let coord_v = self.read_f32(base_reg.saturating_add(1));
        // Maxwell SM_53 TXD packs 2D derivatives interleaved per coordinate axis:
        // r+0 = ds/dx, r+1 = ds/dy, r+2 = dt/dx, r+3 = dt/dy -> dPdx=(r+0, r+2), dPdy=(r+1, r+3).
        let grad = Inst::SampleTex2dGrad {
            cbuf_binding,
            cbuf_byte_offset,
            coord_u,
            coord_v,
            ddx_x: self.read_f32(deriv_reg),
            ddx_y: self.read_f32(deriv_reg.saturating_add(2)),
            ddy_x: self.read_f32(deriv_reg.saturating_add(1)),
            ddy_y: self.read_f32(deriv_reg.saturating_add(3)),
        };
        let sample = self.emit(Some(IrType::Vec4F32), grad);
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(dest, extracted, guard);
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
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(src_reg);
            src_reg = src_reg.saturating_add(1);
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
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
                0 | 1 => self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dSize {
                        cbuf_binding,
                        cbuf_byte_offset,
                        lod,
                        component: comp,
                    },
                ),
                2 => self.const_u32(0),
                _ => self.emit(
                    Some(IrType::U32),
                    Inst::QueryTex2dLevels {
                        cbuf_binding,
                        cbuf_byte_offset,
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
        if self.header.stage != ShaderStage::Fragment {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "implicit-LOD TEX only valid in fragment stage",
            });
        }
        let tex_type = (raw >> 28) & 7;
        let ndv = ((raw >> 35) & 1) != 0;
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
        if tex_type != 2 || ndv || dc || sparse_pred != 7 || aoffi || blod != 0 || lc {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TEX only supports 2D non-shadow implicit-LOD without ndv/offset/clamp/sparse",
            });
        }
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(reg_field(raw, 20));
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
            )
        };
        let coord_reg = reg_field(raw, 8);
        let coord_u = self.read_f32(coord_reg);
        let coord_v = self.read_f32(coord_reg.saturating_add(1));
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::SampleTex2d {
                cbuf_binding,
                cbuf_byte_offset,
                coord_u,
                coord_v,
            },
        );
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(dest, extracted, guard);
            dest = dest.saturating_add(1);
        }
        Ok(())
    }

    pub(super) fn lower_tld(
        &mut self,
        raw: u64,
        is_bindless: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let tex_type = (raw >> 28) & 7;
        let aoffi = ((raw >> 35) & 1) != 0;
        let multisample = ((raw >> 50) & 1) != 0;
        let sparse_pred = (raw >> 51) & 7;
        let clamp = ((raw >> 54) & 1) != 0;
        let has_lod = ((raw >> 55) & 1) != 0;
        if tex_type != 2 || aoffi || multisample || sparse_pred != 7 || clamp {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "TLD only supports 2D non-MS fetch without offset/clamp/sparse",
            });
        }
        let mut meta_reg = reg_field(raw, 20);
        let (cbuf_binding, cbuf_byte_offset) = if is_bindless {
            let handle = self.read_u32(meta_reg);
            meta_reg = meta_reg.saturating_add(1);
            let (binding, byte_off) = self.resolve_bindless_cbuf(handle, offset)?;
            (Some(binding), byte_off)
        } else {
            (
                None,
                u32::try_from((raw >> 36) & 0x1FFF)
                    .unwrap_or(0)
                    .saturating_mul(4),
            )
        };
        let coord_reg = reg_field(raw, 8);
        let coord_x = self.read_u32(coord_reg);
        let coord_y = self.read_u32(coord_reg.saturating_add(1));
        let lod = if has_lod {
            self.read_u32(meta_reg)
        } else {
            self.const_u32(0)
        };
        let sample = self.emit(
            Some(IrType::Vec4F32),
            Inst::FetchTex2d {
                cbuf_binding,
                cbuf_byte_offset,
                coord_x,
                coord_y,
                lod,
            },
        );
        let mask = (raw >> 31) & 0x0F;
        let mut dest = reg_field(raw, 0);
        for comp in 0u8..4u8 {
            if ((mask >> comp) & 1) == 0 {
                continue;
            }
            let extracted = self.emit(
                Some(IrType::F32),
                Inst::Vec4ExtractF32 {
                    vec: sample,
                    component: comp,
                },
            );
            self.write_f32(dest, extracted, guard);
            dest = dest.saturating_add(1);
        }
        Ok(())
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

        // TLDS fail-closed: F16 (bit 59=0), unaligned src_a in enc 5, bad encoding (4=aoffi), bad RGBA swizzle (6).
        for bad in [
            tlds_enc2_rg & !(1u64 << 59),                         // F16
            (tlds_enc5 & !(0xFFu64 << 8)) | (1u64 << 8),          // enc 5 odd src_a=1
            (0xD200u64 << 48) | (1u64 << 59) | (4u64 << 53) | PT, // enc 4 (aoffi)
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
        for bad in [
            txd_2d | (1u64 << 50),                   // lc
            txd_2d | (1u64 << 35),                   // aoffi
            (txd_2d & !(7u64 << 28)) | (4u64 << 28), // 3D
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
        // TEX_b fail-closed: aoffi (bit 36), blod (bits 39:37), lc (bit 40), untraceable handle.
        assert!(matches!(
            lower_fs(&[ldc_u32(4, 0x20), tex_b | (1u64 << 36), EXIT]),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_fs(&[ldc_u32(4, 0x20), tex_b | (1u64 << 37), EXIT]),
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
}
