//! Maxwell `SM_53` subgroup/warp lowering (`VOTE`, `SHFL`).
//!
//! Bitfields and clamp/segmask semantics verified against
//! `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/vote.cpp`,
//! `warp_shuffle.cpp`, and `backend/spirv/emit_spirv_warp.cpp`.

use crate::contract::ShaderError;
use crate::ir::{CmpOp, Inst, IrType, ShuffleMode, ValueId, VoteOp};

use super::lower::{LowerCtx, reg_field};

fn decode_vote_op(raw: u64, offset: u32) -> Result<VoteOp, ShaderError> {
    match (raw >> 48) & 3 {
        0 => Ok(VoteOp::All),
        1 => Ok(VoteOp::Any),
        2 => Ok(VoteOp::Eq),
        _ => Err(ShaderError::UnsupportedFeature {
            offset,
            detail: "unsupported VOTE op",
        }),
    }
}

fn decode_shuffle_mode(raw: u64) -> ShuffleMode {
    match (raw >> 30) & 3 {
        0 => ShuffleMode::Idx,
        1 => ShuffleMode::Up,
        2 => ShuffleMode::Down,
        _ => ShuffleMode::Bfly,
    }
}

impl LowerCtx<'_> {
    pub(super) fn lower_vote(
        &mut self,
        raw: u64,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let vote_op = decode_vote_op(raw, offset)?;
        let dest_reg = reg_field(raw, 0);
        let pred_a = u8::try_from((raw >> 39) & 7).unwrap_or(7);
        let neg_pred_a = ((raw >> 42) & 1) != 0;
        let pred_b = u8::try_from((raw >> 45) & 7).unwrap_or(7);

        let vote_pred = self.read_pred(pred_a, neg_pred_a);
        if let Some((outcome, ballot)) = self.lone_vote(vote_op, vote_pred) {
            self.write_pred(pred_b, outcome, guard);
            self.write_u32(dest_reg, ballot, guard);
            return Ok(());
        }
        let reduced = self.emit(
            Some(IrType::U1),
            Inst::SubgroupVote {
                op: vote_op,
                pred: vote_pred,
            },
        );
        let ballot = self.emit(Some(IrType::U32), Inst::SubgroupBallot { pred: vote_pred });
        self.write_pred(pred_b, reduced, guard);
        self.write_u32(dest_reg, ballot, guard);
        Ok(())
    }

    pub(super) fn lower_shfl(&mut self, raw: u64, guard: Option<ValueId>) {
        let mode = decode_shuffle_mode(raw);
        if self.lower_quad_shfl(raw, mode, guard) {
            return;
        }
        let dest_reg = reg_field(raw, 0);
        let src_val = self.read_u32(reg_field(raw, 8));
        let dest_pred = u8::try_from((raw >> 48) & 7).unwrap_or(7);

        let index_is_imm = ((raw >> 28) & 1) != 0;
        let mask_is_imm = ((raw >> 29) & 1) != 0;
        let index = if index_is_imm {
            self.const_u32(u32::try_from((raw >> 20) & 0x1F).unwrap_or(0))
        } else {
            self.read_u32(reg_field(raw, 20))
        };
        let mask = if mask_is_imm {
            self.const_u32(u32::try_from((raw >> 34) & 0x1FFF).unwrap_or(0))
        } else {
            self.read_u32(reg_field(raw, 39))
        };

        let c31 = self.const_u32(31);
        let c8 = self.const_u32(8);
        let clamp = self.emit(Some(IrType::U32), Inst::BitAnd(mask, c31));
        let mask_hi = self.emit(Some(IrType::U32), Inst::ShrU(mask, c8));
        let seg_mask = self.emit(Some(IrType::U32), Inst::BitAnd(mask_hi, c31));
        let not_seg_mask = self.emit(Some(IrType::U32), Inst::BitNot(seg_mask));

        let raw_lane_id = self.host_lane();
        let guest_lane = self.emit(Some(IrType::U32), Inst::BitAnd(raw_lane_id, c31));
        let min_tid = self.emit(Some(IrType::U32), Inst::BitAnd(guest_lane, seg_mask));
        let clamp_masked = self.emit(Some(IrType::U32), Inst::BitAnd(clamp, not_seg_mask));
        let max_tid = self.emit(Some(IrType::U32), Inst::BitOr(min_tid, clamp_masked));
        let lane_arg = self.emit(Some(IrType::U32), Inst::BitAnd(index, c31));

        let (in_range, shuffle_arg) = match mode {
            ShuffleMode::Idx => {
                let lhs = self.emit(Some(IrType::U32), Inst::BitAnd(lane_arg, not_seg_mask));
                let src_tid = self.emit(Some(IrType::U32), Inst::BitOr(lhs, min_tid));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Le,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                // On Wave64+ hosts, offset guest lane into the active 32-lane partition.
                let host_tid = if self.device_caps.subgroup_size > 32 {
                    let c_part_mask = self.const_u32(!31u32);
                    let part_base =
                        self.emit(Some(IrType::U32), Inst::BitAnd(raw_lane_id, c_part_mask));
                    self.emit(Some(IrType::U32), Inst::IAdd(src_tid, part_base))
                } else {
                    src_tid
                };
                (ok, host_tid)
            }
            ShuffleMode::Up => {
                let src_tid = self.emit(Some(IrType::U32), Inst::ISub(guest_lane, lane_arg));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Ge,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                (ok, lane_arg)
            }
            ShuffleMode::Down => {
                let src_tid = self.emit(Some(IrType::U32), Inst::IAdd(guest_lane, lane_arg));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Le,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                (ok, lane_arg)
            }
            ShuffleMode::Bfly => {
                let src_tid = self.emit(Some(IrType::U32), Inst::BitXor(guest_lane, lane_arg));
                let ok = self.emit(
                    Some(IrType::U1),
                    Inst::CmpU32 {
                        op: CmpOp::Le,
                        signed: true,
                        lhs: src_tid,
                        rhs: max_tid,
                    },
                );
                (ok, lane_arg)
            }
        };

        if self.reads_lone_group(raw) {
            // What a lane that is not active holds is up to the console.
            self.write_pred(dest_pred, in_range, guard);
            self.write_u32(dest_reg, src_val, guard);
            return;
        }
        let shuffled = self.emit(
            Some(IrType::U32),
            Inst::SubgroupShuffle {
                mode,
                value: src_val,
                lane_or_delta: shuffle_arg,
            },
        );
        let result = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: in_range,
                if_true: shuffled,
                if_false: src_val,
                ty: IrType::U32,
            },
        );
        self.write_pred(dest_pred, in_range, guard);
        self.write_u32(dest_reg, result, guard);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MaxwellHeader;
    use crate::contract::{DeviceCaps, ShaderError, TranslateConfig};
    use crate::frontend::maxwell::lower::lower_maxwell;
    use crate::ir::SysVal;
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

    fn enc_s2r(dst: u64, sr: u64) -> u64 {
        (0xF0C8u64 << 48) | (sr << 20) | PRED_PT | dst
    }

    fn enc_vote(dst: u64, pred_b: u64, pred_a: u64, neg_a: bool, op: u64) -> u64 {
        (0x50D8u64 << 48)
            | (op << 48)
            | (pred_b << 45)
            | (u64::from(neg_a) << 42)
            | (pred_a << 39)
            | PRED_PT
            | dst
    }

    fn enc_shfl(
        dst: u64,
        src: u64,
        mode: u64,
        pred: u64,
        idx: (u64, bool),
        mask: (u64, bool),
    ) -> u64 {
        let idx_bits = if idx.1 {
            (1u64 << 28) | ((idx.0 & 0x1F) << 20)
        } else {
            (idx.0 & 0xFF) << 20
        };
        let mask_bits = if mask.1 {
            (1u64 << 29) | ((mask.0 & 0x1FFF) << 34)
        } else {
            (mask.0 & 0xFF) << 39
        };
        (0xEF10u64 << 48)
            | (pred << 48)
            | (mode << 30)
            | mask_bits
            | idx_bits
            | PRED_PT
            | (src << 8)
            | dst
    }

    #[test]
    fn warp_s2r_masks_vote_and_shfl_ir_and_fail_closed() {
        let cfg32 = TranslateConfig {
            device_caps: DeviceCaps {
                supports_geometry_shader: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let cfg64 = TranslateConfig {
            device_caps: DeviceCaps {
                subgroup_size: 64,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };

        // S2R SR_EQMASK..SR_GEMASK (56..=60).
        let s2r_stream = build_fs(&[
            enc_s2r(0, 56),
            enc_s2r(1, 57),
            enc_s2r(2, 58),
            enc_s2r(3, 59),
            enc_s2r(4, 60),
            enc_exit(),
        ]);
        let hdr = MaxwellHeader::parse(&s2r_stream).unwrap();
        let ir = lower_maxwell(&hdr, &s2r_stream[80..], &cfg32)
            .unwrap()
            .program;
        let sysvals: Vec<SysVal> = ir
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::LoadSysVal(sv) => Some(sv),
                _ => None,
            })
            .collect();
        assert_eq!(
            sysvals,
            vec![
                SysVal::SubgroupEqMask,
                SysVal::SubgroupLtMask,
                SysVal::SubgroupLeMask,
                SysVal::SubgroupGtMask,
                SysVal::SubgroupGeMask,
            ]
        );
        assert!(translate_maxwell_to_spirv(&s2r_stream, &cfg32).is_ok());
        assert!(translate_maxwell_to_spirv(&s2r_stream, &cfg64).is_ok());

        // VOTE ALL/ANY/EQ + neg_pred_a + fail-closed on op=3 and VOTE_vtg.
        let vote_stream = build_fs(&[
            enc_vote(0, 0, 7, false, 0),
            enc_vote(1, 1, 0, true, 1),
            enc_vote(2, 2, 1, false, 2),
            enc_exit(),
        ]);
        let hdr_v = MaxwellHeader::parse(&vote_stream).unwrap();
        let ir_v = lower_maxwell(&hdr_v, &vote_stream[80..], &cfg32)
            .unwrap()
            .program;
        let vote_ops: Vec<VoteOp> = ir_v
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::SubgroupVote { op, .. } => Some(op),
                _ => None,
            })
            .collect();
        assert_eq!(vote_ops, vec![VoteOp::All, VoteOp::Any, VoteOp::Eq]);
        assert!(
            ir_v.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::LogicalNot(_)))
        );
        assert!(translate_maxwell_to_spirv(&vote_stream, &cfg32).is_ok());
        assert!(translate_maxwell_to_spirv(&vote_stream, &cfg64).is_ok());

        let bad_vote_op = build_fs(&[enc_vote(0, 0, 7, false, 3), enc_exit()]);
        assert!(matches!(
            translate_maxwell_to_spirv(&bad_vote_op, &cfg32),
            Err(ShaderError::UnsupportedFeature {
                detail: "unsupported VOTE op",
                ..
            })
        ));
        let vote_vtg = build_fs(&[(0x50E0u64 << 48) | PRED_PT, enc_exit()]);
        let vote_vtg_res = translate_maxwell_to_spirv(&vote_vtg, &cfg32).unwrap();
        assert_eq!(vote_vtg_res.stats.unknown_opcodes_mitigated, 1);

        // SHFL IDX/UP/DOWN/BFLY (imm + reg) on Wave32 and Wave64.
        let shfl_stream = build_fs(&[
            enc_mov32i(4, 1),
            enc_mov32i(5, 0x1F),
            enc_shfl(0, 4, 0, 0, (2, true), (0x1F, true)),
            enc_shfl(1, 4, 1, 1, (4, false), (5, false)),
            enc_shfl(2, 4, 2, 2, (1, true), (0x1F, true)),
            enc_shfl(3, 4, 3, 3, (1, true), (0x1F, true)),
            enc_exit(),
        ]);
        let hdr_s = MaxwellHeader::parse(&shfl_stream).unwrap();
        let ir_s = lower_maxwell(&hdr_s, &shfl_stream[80..], &cfg32)
            .unwrap()
            .program;
        let modes: Vec<ShuffleMode> = ir_s
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::SubgroupShuffle { mode, .. } => Some(mode),
                _ => None,
            })
            .collect();
        assert_eq!(
            modes,
            vec![
                ShuffleMode::Idx,
                ShuffleMode::Up,
                ShuffleMode::Down,
                ShuffleMode::Bfly
            ]
        );
        assert!(translate_maxwell_to_spirv(&shfl_stream, &cfg32).is_ok());
        assert!(translate_maxwell_to_spirv(&shfl_stream, &cfg64).is_ok());
    }

    #[test]
    fn w24b_geometry_shader_header_out_and_cache_key_edges() {
        use crate::backend::spirv::emit_spirv_with_config;
        use crate::contract::{
            GeometryInputTopology, GeometryOutputTopology, ShaderCacheKey, ShaderStage,
        };
        use crate::ir::{AttrId, BlockId, IrProgram};

        let enc_out_imm = |emit: bool, cut: bool, stream: u64, pred: u64| -> u64 {
            (0xF6E0u64 << 48)
                | (u64::from(cut) << 40)
                | (u64::from(emit) << 39)
                | ((stream & 0xF_FFFF) << 20)
                | (pred << 16)
                | (255u64 << 8)
                | 255
        };
        let build_gs = |hdr: [u8; 80], insns: &[u64]| -> Vec<u8> {
            let mut out = hdr.to_vec();
            for chunk in insns.chunks(3) {
                out.extend_from_slice(&0u64.to_le_bytes());
                for j in 0..3 {
                    let w = chunk.get(j).copied().unwrap_or(0x50B0_0000_0000_0000);
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            out
        };

        // Header invocations: 0 -> 1, 3 -> 3; max_output_vertices 1024 ok, 1025 err.
        let hdr0 = MaxwellHeader::synthetic_geometry(GeometryOutputTopology::Points, 1024, 0, 0xF);
        assert_eq!(MaxwellHeader::parse(&hdr0).unwrap().gs_invocations(), 1);
        let hdr3 = MaxwellHeader::synthetic_geometry(GeometryOutputTopology::Points, 1025, 3, 0xF);
        assert_eq!(MaxwellHeader::parse(&hdr3).unwrap().gs_invocations(), 3);
        let cfg = TranslateConfig {
            device_caps: DeviceCaps {
                supports_geometry_shader: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        assert!(
            translate_maxwell_to_spirv(&build_gs(hdr0, &[enc_exit()]), &TranslateConfig::default())
                .is_err()
        );
        assert!(translate_maxwell_to_spirv(&build_gs(hdr0, &[enc_exit()]), &cfg).is_ok());
        assert!(translate_maxwell_to_spirv(&build_gs(hdr3, &[enc_exit()]), &cfg).is_err());

        // ShaderCacheKey distinguishes all 5 GeometryInputTopology variants on Geometry stage.
        let keys: Vec<ShaderCacheKey> = [
            GeometryInputTopology::Points,
            GeometryInputTopology::Lines,
            GeometryInputTopology::LinesAdjacency,
            GeometryInputTopology::Triangles,
            GeometryInputTopology::TrianglesAdjacency,
        ]
        .into_iter()
        .map(|topo| {
            let c = TranslateConfig {
                geometry_input_topology: topo,
                ..TranslateConfig::default()
            };
            ShaderCacheKey::compute_for_config(&[0u8; 32], ShaderStage::Geometry, &hdr0, &c)
        })
        .collect();
        for i in 0..keys.len() {
            for j in i.saturating_add(1)..keys.len() {
                assert_ne!(keys[i], keys[j]);
            }
        }

        // OUT.REG (RZ ok, R1 err), OUT.CBUF (err), predicated OUT.IMM (emit+cut), cut-only, nop-out.
        let out_reg_rz = (0xFBE0u64 << 48) | (1u64 << 39) | (255u64 << 20) | PRED_PT | 255;
        let out_reg_nonzero = (0xFBE0u64 << 48) | (1u64 << 39) | (1u64 << 20) | PRED_PT | 255;
        let out_cbuf = (0xEBE0u64 << 48) | (1u64 << 39) | PRED_PT | 255;
        let isetp_p0 = (0x5B60u64 << 48)
            | (5u64 << 49)
            | (7u64 << 39)
            | (255u64 << 20)
            | PRED_PT
            | (255u64 << 8)
            | 7u64;
        let gs_pred_out = build_gs(
            hdr0,
            &[
                isetp_p0,
                out_reg_rz,
                enc_out_imm(true, true, 0, 0),
                enc_out_imm(false, true, 0, 7),
                enc_out_imm(false, false, 0, 7),
                enc_exit(),
            ],
        );
        assert!(translate_maxwell_to_spirv(&gs_pred_out, &cfg).is_ok());
        assert!(
            translate_maxwell_to_spirv(&build_gs(hdr0, &[out_reg_nonzero, enc_exit()]), &cfg)
                .is_err()
        );
        assert!(
            translate_maxwell_to_spirv(&build_gs(hdr0, &[out_cbuf, enc_exit()]), &cfg).is_err()
        );

        // GS ALD fail-closed: PointCoord (0x2E0), Layer (0x64), ViewportIndex (0x68);
        // FS IPA of PrimitiveId (0x60) translates; GS AST of PointCoord fails closed.
        for bad_off in [0x2E0u64, 0x64u64, 0x68u64] {
            let ald = (0xEFD8u64 << 48) | (bad_off << 20) | PRED_PT | (255u64 << 8);
            assert!(translate_maxwell_to_spirv(&build_gs(hdr0, &[ald, enc_exit()]), &cfg).is_err());
        }
        let gs_ast_pc = (0xEFF0u64 << 48) | (0x2E0u64 << 20) | PRED_PT | (255u64 << 8);
        assert!(
            translate_maxwell_to_spirv(&build_gs(hdr0, &[gs_ast_pc, enc_exit()]), &cfg).is_err()
        );
        let fs_ipa_prim = (0xE000u64 << 48) | ((0x60u64 / 4) << 30) | PRED_PT;
        assert!(translate_maxwell_to_spirv(&build_fs(&[fs_ipa_prim, enc_exit()]), &cfg).is_ok());

        // Direct emit_spirv_with_config guards: Geometry missing GeometryInfo & LoadAttrVertex in VS.
        let mut gs_no_info = IrProgram::new(ShaderStage::Geometry);
        gs_no_info.push_block(BlockId(0));
        gs_no_info.emit(BlockId(0), None, Inst::Return);
        assert!(emit_spirv_with_config(&gs_no_info, &cfg.device_caps, &cfg).is_err());

        let mut vs_bad_v = IrProgram::new(ShaderStage::Vertex);
        vs_bad_v.push_block(BlockId(0));
        let z = vs_bad_v.emit(BlockId(0), Some(IrType::U32), Inst::ConstU32(0));
        vs_bad_v.emit(
            BlockId(0),
            Some(IrType::F32),
            Inst::LoadAttrVertex {
                attr: AttrId::Position(0),
                vertex: z,
            },
        );
        vs_bad_v.emit(BlockId(0), None, Inst::Return);
        assert!(emit_spirv_with_config(&vs_bad_v, &cfg.device_caps, &cfg).is_err());
    }

    #[test]
    fn w24b_exact_bitfields_topology_out_and_warp_ir() {
        use crate::contract::{GeometryInputTopology, GeometryOutputTopology, ShaderStage};

        // Contract & header helpers (kills contract.rs:575,620 + header.rs:373,375,392).
        assert_eq!(GeometryInputTopology::Points.vertex_count(), 1);
        assert_eq!(GeometryInputTopology::Lines.vertex_count(), 2);
        assert_eq!(GeometryInputTopology::LinesAdjacency.vertex_count(), 4);
        assert_eq!(GeometryInputTopology::Triangles.vertex_count(), 3);
        assert_eq!(GeometryInputTopology::TrianglesAdjacency.vertex_count(), 6);
        for (topo, raw) in [
            (GeometryOutputTopology::Points, 1u8),
            (GeometryOutputTopology::LineStrip, 6u8),
            (GeometryOutputTopology::TriangleStrip, 7u8),
        ] {
            assert_eq!(topo.to_sph_raw(), raw);
            assert_eq!(GeometryOutputTopology::from_sph_raw(raw), Some(topo));
        }
        let gs_raw =
            MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 5, 2, 0xF);
        let gs_hdr = MaxwellHeader::parse(&gs_raw).unwrap();
        assert_eq!(gs_hdr.stage, ShaderStage::Geometry);
        assert_eq!(gs_hdr.version, 3);
        assert_eq!(gs_hdr.sass_version, 1);
        assert_eq!(
            gs_hdr.gs_output_topology(),
            Some(GeometryOutputTopology::TriangleStrip)
        );
        assert_eq!(gs_hdr.gs_invocations(), 2);
        assert_eq!(gs_hdr.gs_max_output_vertices, 5);
        assert_eq!(gs_hdr.omap_position_mask, 0xF);

        let build_gs = |insns: &[u64]| -> Vec<u8> {
            let mut out = gs_raw.to_vec();
            for chunk in insns.chunks(3) {
                out.extend_from_slice(&0u64.to_le_bytes());
                for j in 0..3 {
                    let w = chunk.get(j).copied().unwrap_or(0x50B0_0000_0000_0000);
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            out
        };
        let cfg32 = TranslateConfig {
            device_caps: DeviceCaps {
                supports_geometry_shader: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };

        // GS ALD vertex index RZ vs R10 (kills lower_io.rs:466) + OUT emit/cut exact IR (kills lower_io.rs:521-523).
        let enc_out = |emit: bool, cut: bool| -> u64 {
            (0xF6E0u64 << 48)
                | (u64::from(cut) << 40)
                | (u64::from(emit) << 39)
                | PRED_PT
                | (255u64 << 8)
                | 255
        };
        // GS ALD vertex index uses vertex_reg (bit 39..46), NOT index_reg (bit 8..15) (#304 [D1]).
        let ald_r10 = (0xEFD8u64 << 48) | (10u64 << 39) | (0x70u64 << 20) | PRED_PT | (255u64 << 8);
        let ald_rz =
            (0xEFD8u64 << 48) | (255u64 << 39) | (0x70u64 << 20) | PRED_PT | (255u64 << 8) | 1;
        let ald_indexed_gs =
            (0xEFD8u64 << 48) | (255u64 << 39) | (0x70u64 << 20) | PRED_PT | (10u64 << 8);
        let gs_indexed = build_gs(&[enc_mov32i(10, 0x70), ald_indexed_gs, enc_exit()]);
        let ir_indexed = lower_maxwell(&gs_hdr, &gs_indexed[80..], &cfg32)
            .unwrap()
            .program;
        assert!(ir_indexed.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.inst,
                Inst::LoadAttrIndexed {
                    vertex: Some(_),
                    ..
                }
            )
        }));
        let gs_s = build_gs(&[
            enc_mov32i(10, 2),
            ald_r10,
            ald_rz,
            enc_out(true, false),
            enc_exit(),
        ]);
        let ir_gs = lower_maxwell(&gs_hdr, &gs_s[80..], &cfg32).unwrap().program;
        let verts: Vec<Option<u32>> = ir_gs
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::LoadAttrVertex { vertex, .. } => match ir_gs.get_inst(vertex)?.inst {
                    Inst::ConstU32(v) => Some(Some(v)),
                    _ => Some(None),
                },
                _ => None,
            })
            .collect();
        assert_eq!(verts, vec![Some(2), Some(0)]);
        assert!(
            ir_gs
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| i.inst == Inst::EmitVertex)
        );
        assert!(
            !ir_gs
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| i.inst == Inst::EndPrimitive)
        );

        let gs_cut = build_gs(&[enc_out(false, true), enc_exit()]);
        let ir_cut = lower_maxwell(&gs_hdr, &gs_cut[80..], &cfg32)
            .unwrap()
            .program;
        assert!(
            !ir_cut
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| i.inst == Inst::EmitVertex)
        );
        assert!(
            ir_cut
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| i.inst == Inst::EndPrimitive)
        );

        let gs_nop = build_gs(&[enc_out(false, false), enc_exit()]);
        let ir_nop = lower_maxwell(&gs_hdr, &gs_nop[80..], &cfg32)
            .unwrap()
            .program;
        assert!(
            !ir_nop
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::EmitVertex | Inst::EndPrimitive))
        );
    }

    #[test]
    fn w24b_exact_vote_and_shfl_bitfields_and_wave64() {
        let cfg32 = TranslateConfig {
            device_caps: DeviceCaps {
                supports_geometry_shader: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let cfg64 = TranslateConfig {
            device_caps: DeviceCaps {
                subgroup_size: 64,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };

        // VOTE pred_a, neg_pred_a, pred_b exact IR (kills lower_warp.rs:42-44).
        let isetp_p1 = (0x5B60u64 << 48)
            | (5u64 << 49)
            | (7u64 << 39)
            | (255u64 << 20)
            | PRED_PT
            | (4u64 << 8)
            | (1u64 << 3)
            | 7u64;
        let mov_p2 = (0x0100u64 << 48) | (42u64 << 20) | (2u64 << 16) | (0xFu64 << 12) | 3;
        let vote_neg_s = build_fs(&[
            enc_mov32i(4, 1),
            isetp_p1,
            enc_vote(0, 2, 1, true, 0),
            mov_p2,
            enc_exit(),
        ]);
        let fs_hdr = MaxwellHeader::parse(&vote_neg_s).unwrap();
        let ir_vn = lower_maxwell(&fs_hdr, &vote_neg_s[80..], &cfg32)
            .unwrap()
            .program;
        let (vote_id, vote_pred_id) = ir_vn
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.inst {
                Inst::SubgroupVote { pred, .. } => Some((i.id, pred)),
                _ => None,
            })
            .unwrap();
        assert!(matches!(
            ir_vn.get_inst(vote_pred_id).unwrap().inst,
            Inst::LogicalNot(_)
        ));
        assert!(
            ir_vn
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::Select { cond, .. } if cond == vote_id))
        );

        let vote_pos_s = build_fs(&[
            enc_mov32i(4, 1),
            isetp_p1,
            enc_vote(0, 2, 1, false, 0),
            enc_exit(),
        ]);
        let ir_vote_pos = lower_maxwell(&fs_hdr, &vote_pos_s[80..], &cfg32)
            .unwrap()
            .program;
        let pos_pred = ir_vote_pos
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.inst {
                Inst::SubgroupVote { pred, .. } => Some(pred),
                _ => None,
            })
            .unwrap();
        assert!(matches!(
            ir_vote_pos.get_inst(pos_pred).unwrap().inst,
            Inst::LogicalAnd(..)
        ));

        // SHFL dest_pred, idx_imm/reg, mask_imm/reg, Wave32 vs Wave64 (kills lower_warp.rs:64-111).
        let shfl_imm = build_fs(&[
            enc_mov32i(4, 9),
            enc_mov32i(5, 0x1C03),
            enc_shfl(0, 4, 0, 2, (7, true), (0x1A0F, true)),
            mov_p2,
            enc_exit(),
        ]);
        let ir_si32 = lower_maxwell(&fs_hdr, &shfl_imm[80..], &cfg32)
            .unwrap()
            .program;
        let ir_si64 = lower_maxwell(&fs_hdr, &shfl_imm[80..], &cfg64)
            .unwrap()
            .program;
        let has_const = |p: &crate::ir::IrProgram, val: u32| {
            p.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| i.inst == Inst::ConstU32(val))
        };
        assert!(has_const(&ir_si32, 7));
        assert!(has_const(&ir_si32, 0x1A0F));
        assert!(!has_const(&ir_si32, !31u32));
        assert!(has_const(&ir_si64, !31u32));
        let in_range_id = ir_si32
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .find_map(|i| match i.inst {
                Inst::CmpU32 { .. } => Some(i.id),
                _ => None,
            })
            .unwrap();
        let sel_count = ir_si32
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i.inst, Inst::Select { cond, .. } if cond == in_range_id))
            .count();
        assert_eq!(sel_count, 2);

        let shfl_reg = build_fs(&[
            enc_mov32i(4, 9),
            enc_mov32i(5, 0x1C03),
            enc_shfl(0, 4, 0, 2, (4, false), (5, false)),
            enc_exit(),
        ]);
        let ir_sr = lower_maxwell(&fs_hdr, &shfl_reg[80..], &cfg32)
            .unwrap()
            .program;
        let used_as_bitand_lhs = |p: &crate::ir::IrProgram, target: u32| {
            p.blocks.iter().flat_map(|b| b.insts.iter()).any(|i| {
                matches!(i.inst, Inst::BitAnd(lhs, _) if p.get_inst(lhs).is_some_and(|n| n.inst == Inst::ConstU32(target)))
            })
        };
        assert!(used_as_bitand_lhs(&ir_sr, 9));
        assert!(used_as_bitand_lhs(&ir_sr, 0x1C03));
        assert!(!used_as_bitand_lhs(&ir_sr, 4));
        assert!(!used_as_bitand_lhs(&ir_sr, 5));
    }

    #[test]
    fn w26d_isberd_passthrough_skew_and_fail_closed() {
        use crate::contract::{DeviceCaps, GeometryOutputTopology};

        const PRED_PT: u64 = 7u64 << 16;
        let enc_mov32i = |dst: u64, imm: u32| -> u64 {
            (0x0100u64 << 48) | (u64::from(imm) << 20) | PRED_PT | (0xFu64 << 12) | dst
        };
        let enc_exit = || -> u64 { (0xE300u64 << 48) | PRED_PT | 0xF };
        let enc_isberd = |dst: u64, src: u64, skew: bool, o_glob: bool, mode: u64| -> u64 {
            (0xEFD0u64 << 48)
                | ((mode & 3) << 33)
                | (u64::from(o_glob) << 32)
                | (u64::from(skew) << 31)
                | PRED_PT
                | (src << 8)
                | dst
        };
        let gs_hdr_bytes =
            MaxwellHeader::synthetic_geometry(GeometryOutputTopology::TriangleStrip, 3, 1, 0xF);
        let gs_hdr = MaxwellHeader::parse(&gs_hdr_bytes).unwrap();
        let build_gs = |insns: &[u64]| -> Vec<u8> {
            let mut out = Vec::new();
            for chunk in insns.chunks(3) {
                out.extend_from_slice(&0u64.to_le_bytes());
                for i in 0..3 {
                    let w = chunk.get(i).copied().unwrap_or(0x50B0_0000_0007_0000);
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            out
        };
        let cfg32 = TranslateConfig {
            device_caps: DeviceCaps {
                supports_geometry_shader: true,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        };
        let ald_r10 = (0xEFD8u64 << 48) | (10u64 << 39) | (0x70u64 << 20) | PRED_PT | (255u64 << 8);

        // 1. Default ISBERD pass-through (`Rd = Ra`) feeds GS ALD vertex_reg.
        let gs_copy = build_gs(&[
            enc_mov32i(4, 2),
            enc_isberd(10, 4, false, false, 0),
            ald_r10,
            enc_exit(),
        ]);
        let ir_copy = lower_maxwell(&gs_hdr, &gs_copy, &cfg32).unwrap().program;
        let verts: Vec<Option<u32>> = ir_copy
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter_map(|i| match i.inst {
                Inst::LoadAttrVertex { vertex, .. } => match ir_copy.get_inst(vertex)?.inst {
                    Inst::ConstU32(v) => Some(Some(v)),
                    _ => Some(None),
                },
                _ => None,
            })
            .collect();
        assert_eq!(verts, vec![Some(2)]);

        // 2. ISBERD.SKEW adds LaneId (unmasked on Wave32, `& 31` on Wave64).
        let gs_skew = build_gs(&[
            enc_mov32i(4, 1),
            enc_isberd(10, 4, true, false, 0),
            ald_r10,
            enc_exit(),
        ]);
        let ir_skew32 = lower_maxwell(&gs_hdr, &gs_skew, &cfg32).unwrap().program;
        assert!(
            ir_skew32
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId)))
        );
        assert!(
            ir_skew32
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::IAdd(_, _)))
        );
        assert!(
            !ir_skew32
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::BitAnd(_, _)))
        );
        let mut cfg64 = cfg32.clone();
        cfg64.device_caps.subgroup_size = 64;
        let ir_skew64 = lower_maxwell(&gs_hdr, &gs_skew, &cfg64).unwrap().program;
        assert!(
            ir_skew64
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .any(|i| matches!(i.inst, Inst::BitAnd(_, _)))
        );

        // 3. Fail-closed on .O global load (bit 32) and non-default modes (bits 33..=34 != 0).
        for bad in [
            enc_isberd(10, 4, false, true, 0),
            enc_isberd(10, 4, false, false, 1),
            enc_isberd(10, 4, false, false, 2),
            enc_isberd(10, 4, false, false, 3),
        ] {
            let gs_bad = build_gs(&[enc_mov32i(4, 0), bad, enc_exit()]);
            assert!(matches!(
                lower_maxwell(&gs_hdr, &gs_bad, &cfg32),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }
}
