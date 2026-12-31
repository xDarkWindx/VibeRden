//! What the pixels of a group tell each other (`SHFL`, `VOTE` and the lane registers) on a host
//! without subgroup operations in fragment shaders, such as an Adreno 6xx.
//!
//! A pixel finds itself in a group whose other lanes are not active, which happens on the console
//! too, after a branch that no other pixel took: a shader that works on whole groups asks `VOTE`
//! which lanes it may read. The four pixels of a quad it reads without asking (`SHFL` + `FSWZADD`
//! is how the console takes derivatives), so those reads go through the derivatives of the host.
//!
//! The derivatives of the host are the difference between two pixels of a quad, so a pixel finds the
//! value of its neighbor from its own. Halves of a word keep that exact: a float holds each half and
//! each difference as it is, whatever the word means.

use crate::contract::ShaderStage;
use crate::ir::{CmpOp, Inst, IrType, ShuffleMode, SysVal, ValueId, VoteOp};

use super::lower::{LowerCtx, reg_field};

/// `SHFL` mask of a read inside the quad: clamp 3, segment 0x1C.
const QUAD_MASK: u64 = 0x1C03;
/// `SHFL` mask of a read anywhere in the group: clamp 31, segment 0.
const GROUP_MASK: u64 = 0x1F;
/// The bits of the segment that keep a read inside the quad.
const QUAD_SEGMENT: u64 = 0x1C00;

/// The lane bit that tells left from right.
const COLUMN: u32 = 1;
/// The lane bit that tells top from bottom.
const ROW: u32 = 2;
/// The last of the four pixels.
const LAST_LANE: u32 = 3;

impl LowerCtx<'_> {
    /// Whether the pixels have to do without subgroup operations.
    fn lacks_subgroups(&self) -> bool {
        self.header.stage == ShaderStage::Fragment && !self.device_caps.supports_fragment_subgroups
    }

    /// The lane as the host counts it, which may have more than 32 to a group.
    pub(super) fn host_lane(&mut self) -> ValueId {
        let lane = if self.lacks_subgroups() {
            SysVal::QuadLane
        } else {
            SysVal::SubgroupLocalInvocationId
        };
        self.emit(Some(IrType::U32), Inst::LoadSysVal(lane))
    }

    /// The register of the lane or one of its masks. `None`, and nothing is emitted, for others and
    /// where the host has them.
    pub(super) fn lone_lane_register(&mut self, register: SysVal) -> Option<ValueId> {
        let is_of_lane = matches!(
            register,
            SysVal::SubgroupLocalInvocationId
                | SysVal::SubgroupEqMask
                | SysVal::SubgroupLtMask
                | SysVal::SubgroupLeMask
                | SysVal::SubgroupGtMask
                | SysVal::SubgroupGeMask
        );
        if !is_of_lane || !self.lacks_subgroups() {
            return None;
        }
        if register == SysVal::SubgroupLocalInvocationId {
            return Some(self.host_lane());
        }
        let own = self.own_lane_bit();
        let one = self.const_u32(1);
        let below = self.emit(Some(IrType::U32), Inst::ISub(own, one));
        Some(match register {
            SysVal::SubgroupEqMask => own,
            SysVal::SubgroupLtMask => below,
            SysVal::SubgroupGeMask => self.emit(Some(IrType::U32), Inst::BitNot(below)),
            _ => {
                let up_to_own = self.emit(Some(IrType::U32), Inst::BitOr(below, own));
                if register == SysVal::SubgroupLeMask {
                    up_to_own
                } else {
                    self.emit(Some(IrType::U32), Inst::BitNot(up_to_own))
                }
            }
        })
    }

    fn own_lane_bit(&mut self) -> ValueId {
        let (one, lane) = (self.const_u32(1), self.host_lane());
        self.emit(Some(IrType::U32), Inst::Shl(one, lane))
    }

    /// The outcome of a `VOTE` and the lanes that said yes. `None`, and nothing is emitted, where the
    /// host can ask the others.
    pub(super) fn lone_vote(&mut self, op: VoteOp, vote: ValueId) -> Option<(ValueId, ValueId)> {
        if !self.lacks_subgroups() {
            return None;
        }
        let outcome = match op {
            VoteOp::All | VoteOp::Any => vote,
            VoteOp::Eq => self.const_bool(true),
        };
        let (own, none) = (self.own_lane_bit(), self.const_u32(0));
        let ballot = self.emit(
            Some(IrType::U32),
            Inst::Select {
                cond: vote,
                if_true: own,
                if_false: none,
                ty: IrType::U32,
            },
        );
        Some((outcome, ballot))
    }

    /// Whether a `SHFL` that [`Self::lower_quad_shfl`] left reads lanes that are not active here: the
    /// others of a group, by its mask. One that stays in the quad needs the real value.
    pub(super) fn reads_lone_group(&self, raw: u64) -> bool {
        let has_mask = (raw >> 29) & 1 != 0;
        self.lacks_subgroups() && has_mask && (raw >> 34) & QUAD_SEGMENT != QUAD_SEGMENT
    }

    /// Lowers a `SHFL` with constants that stays inside the quad. `false`, and nothing is emitted,
    /// for any other.
    pub(super) fn lower_quad_shfl(
        &mut self,
        raw: u64,
        mode: ShuffleMode,
        guard: Option<ValueId>,
    ) -> bool {
        let (has_index, has_mask) = ((raw >> 28) & 1 != 0, (raw >> 29) & 1 != 0);
        let index = u32::try_from((raw >> 20) & 0x1F).unwrap_or(u32::MAX);
        if !self.lacks_subgroups()
            || !has_index
            || !has_mask
            || !matches!((raw >> 34) & 0x1FFF, QUAD_MASK | GROUP_MASK)
            || index > LAST_LANE
            || !matches!(mode, ShuffleMode::Idx | ShuffleMode::Bfly)
        {
            return false;
        }
        let own = self.read_u32(reg_field(raw, 8));
        let lane = self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::QuadLane));
        let index = self.const_u32(index);
        // The bits in which this pixel and the one it reads differ.
        let across = match mode {
            ShuffleMode::Idx => self.emit(Some(IrType::U32), Inst::BitXor(lane, index)),
            _ => index,
        };
        let beside = self.quad_neighbor(own, lane, across, COLUMN);
        // All four pixels hold the value of the right column by now.
        let result = self.quad_neighbor(beside, lane, across, ROW);
        let in_range = self.const_bool(true);
        self.write_pred(u8::try_from((raw >> 48) & 7).unwrap_or(7), in_range, guard);
        self.write_u32(reg_field(raw, 0), result, guard);
        true
    }

    /// `own` of the pixel on the other side of the quad where `across` has `side`, else of this one.
    fn quad_neighbor(
        &mut self,
        own: ValueId,
        lane: ValueId,
        across: ValueId,
        side: u32,
    ) -> ValueId {
        let u32_ty = Some(IrType::U32);
        let (zero, side_bit) = (self.const_u32(0), self.const_u32(side));
        let (sixteen, low_half) = (self.const_u32(16), self.const_u32(0xFFFF));
        let own_side = self.emit(u32_ty, Inst::BitAnd(lane, side_bit));
        let is_first = self.quad_is_zero(own_side, zero);
        let halves = [
            self.emit(u32_ty, Inst::BitAnd(own, low_half)),
            self.emit(u32_ty, Inst::ShrU(own, sixteen)),
        ];
        let [low, high] = halves.map(|half| {
            let float = self.emit(Some(IrType::F32), Inst::ConvertUToF(half));
            let slope = self.emit(
                Some(IrType::F32),
                if side == COLUMN {
                    Inst::FDdxFine(float)
                } else {
                    Inst::FDdyFine(float)
                },
            );
            // Second pixel minus first, in both.
            let step = self.emit(u32_ty, Inst::ConvertFToS(slope));
            let after = self.emit(u32_ty, Inst::IAdd(half, step));
            let before = self.emit(u32_ty, Inst::ISub(half, step));
            self.emit(
                u32_ty,
                Inst::Select {
                    cond: is_first,
                    if_true: after,
                    if_false: before,
                    ty: IrType::U32,
                },
            )
        });
        let high = self.emit(u32_ty, Inst::Shl(high, sixteen));
        let neighbor = self.emit(u32_ty, Inst::BitOr(low, high));
        let crosses = self.emit(u32_ty, Inst::BitAnd(across, side_bit));
        let stays = self.quad_is_zero(crosses, zero);
        self.emit(
            u32_ty,
            Inst::Select {
                cond: stays,
                if_true: own,
                if_false: neighbor,
                ty: IrType::U32,
            },
        )
    }

    fn quad_is_zero(&mut self, value: ValueId, zero: ValueId) -> ValueId {
        self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                signed: false,
                lhs: value,
                rhs: zero,
            },
        )
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "the test runs the conversions of the shader on values it chose"
)]
mod tests {
    use std::collections::BTreeMap;

    use super::super::lower::lower_maxwell;
    use crate::contract::{DeviceCaps, TranslateConfig};
    use crate::ir::{AttrId, CmpOp, Inst, IrProgram, SysVal, ValueId};
    use crate::{MaxwellHeader, translate_maxwell_to_spirv};

    const PER_PIXEL: u32 = 0xDEAD_BEEF;
    const MOV_R4_PER_PIXEL: u64 = 0x0100_0000_0007_F004 | (PER_PIXEL as u64) << 20;
    const EXIT: u64 = 0xE300_0000_0007_000F;
    // `ddx`/`ddy` of R0 as in Ori and the Blind Forest.
    const SHFL_ROW: u64 = 0xEF17_700C_F027_0003;
    const FSWZADD_ROW: u64 = 0x50F8_000A_5007_031C;
    const SHFL_COLUMN: u64 = 0xEF17_700C_F017_000A;
    const FSWZADD_COLUMN: u64 = 0x50F8_0009_9007_0A0A;

    const OP_CAPABILITY: u32 = 17;
    const OP_DPDX_FINE: u32 = 210;
    const OP_DPDY_FINE: u32 = 211;
    const CAP_DERIVATIVE_CONTROL: u32 = 51;

    fn fragment(instructions: &[u64]) -> Vec<u8> {
        let mut code = MaxwellHeader::synthetic_fragment(&[], 0xF, false).to_vec();
        for bundle in instructions.chunks(3) {
            code.extend_from_slice(&0_u64.to_le_bytes());
            for at in 0..3 {
                let word = bundle.get(at).copied().unwrap_or(0x50B0_0000_0000_0000);
                code.extend_from_slice(&word.to_le_bytes());
            }
        }
        code
    }

    fn config(supports_fragment_subgroups: bool) -> TranslateConfig {
        TranslateConfig {
            device_caps: DeviceCaps {
                supports_fragment_subgroups,
                subgroup_size: 128,
                ..DeviceCaps::default()
            },
            ..TranslateConfig::default()
        }
    }

    fn translate(instructions: &[u64], supports_fragment_subgroups: bool) -> Vec<(u32, u32)> {
        let code = fragment(instructions);
        let config = config(supports_fragment_subgroups);
        let words = translate_maxwell_to_spirv(&code, &config).unwrap().spirv;
        let mut found = Vec::new();
        let mut at = 5;
        while let Some(&head) = words.get(at) {
            found.push((head & 0xFFFF, words.get(at + 1).copied().unwrap_or(0)));
            at += usize::try_from(head >> 16).unwrap();
        }
        found
    }

    fn uses_subgroups(found: &[(u32, u32)]) -> bool {
        found
            .iter()
            .any(|&(op, word)| op == OP_CAPABILITY && (61..=68).contains(&word))
    }

    #[test]
    fn derivatives_of_a_game_need_no_subgroups_where_the_host_has_none() {
        let game = [SHFL_ROW, FSWZADD_ROW, SHFL_COLUMN, FSWZADD_COLUMN, EXIT];
        let without = translate(&game, false);
        assert!(!uses_subgroups(&without));
        assert!(without.contains(&(OP_CAPABILITY, CAP_DERIVATIVE_CONTROL)));
        for op in [OP_DPDX_FINE, OP_DPDY_FINE] {
            assert!(without.iter().any(|&(found, _)| found == op));
        }

        let with = translate(&game, true);
        assert!(uses_subgroups(&with));
        assert!(!with.iter().any(|&(op, _)| op == OP_DPDX_FINE));
    }

    #[test]
    fn a_shuffle_in_the_quad_that_no_derivative_gives_still_asks_for_subgroups() {
        // Butterfly with 4, an index and a mask from a register, and the shifts, which stop at the end
        // of the quad and say so in the predicate.
        let past_index = (SHFL_ROW & !(0x1F << 20)) | (4 << 20);
        let index_register = SHFL_ROW & !(1 << 28);
        let mask_register = SHFL_ROW & !(1 << 29 | 0x1FFF << 34) | 5 << 39;
        let [up, down] = [1, 2].map(|mode| (SHFL_ROW & !(3 << 30)) | (mode << 30));
        for shuffle in [past_index, index_register, mask_register, up, down] {
            assert!(uses_subgroups(&translate(&[shuffle, EXIT], false)));
        }
    }

    /// What the program writes to the red output in each pixel of a quad, with `quad` in the place of
    /// the constant [`PER_PIXEL`].
    fn run_quad(program: &IrProgram, quad: [u32; 4]) -> [u32; 4] {
        let mut values: BTreeMap<ValueId, [u32; 4]> = BTreeMap::new();
        for node in program.blocks.iter().flat_map(|block| &block.insts) {
            let of = |id: ValueId| values[&id];
            let each = |a: ValueId, b: ValueId, f: fn(u32, u32) -> u32| {
                let (a, b) = (of(a), of(b));
                std::array::from_fn(|pixel| f(a[pixel], b[pixel]))
            };
            // As a host has them: the same difference in both pixels of the pair.
            let slope = |a: ValueId, side: usize| {
                let a = of(a).map(f32::from_bits);
                std::array::from_fn(|pixel| (a[pixel | side] - a[pixel & !side]).to_bits())
            };
            let value = match node.inst {
                Inst::ConstU32(PER_PIXEL) => quad,
                Inst::ConstU32(bits) | Inst::ConstF32(bits) => [bits; 4],
                Inst::ConstBool(flag) => [u32::from(flag); 4],
                Inst::LoadSysVal(SysVal::QuadLane) => [0, 1, 2, 3],
                Inst::BitcastU32ToF32(a) | Inst::BitcastF32ToU32(a) => of(a),
                Inst::BitNot(a) => of(a).map(|a| !a),
                Inst::BitAnd(a, b) | Inst::LogicalAnd(a, b) => each(a, b, |a, b| a & b),
                Inst::LogicalNot(a) => of(a).map(|a| a ^ 1),
                Inst::BitOr(a, b) | Inst::LogicalOr(a, b) => each(a, b, |a, b| a | b),
                Inst::BitXor(a, b) => each(a, b, |a, b| a ^ b),
                Inst::Shl(a, b) => each(a, b, |a, b| a << b),
                Inst::ShrU(a, b) => each(a, b, |a, b| a >> b),
                Inst::IAdd(a, b) => each(a, b, u32::wrapping_add),
                Inst::ISub(a, b) => each(a, b, u32::wrapping_sub),
                Inst::ConvertUToF(a) => of(a).map(|a| (a as f32).to_bits()),
                Inst::ConvertFToS(a) => of(a).map(|a| (f32::from_bits(a) as i32).cast_unsigned()),
                Inst::FDdxFine(a) => slope(a, 1),
                Inst::FDdyFine(a) => slope(a, 2),
                Inst::CmpU32 {
                    op: CmpOp::Eq,
                    lhs,
                    rhs,
                    ..
                } => each(lhs, rhs, |a, b| u32::from(a == b)),
                Inst::CmpU32 {
                    op: CmpOp::Le,
                    signed: true,
                    lhs,
                    rhs,
                } => each(lhs, rhs, |a, b| {
                    u32::from(a.cast_signed() <= b.cast_signed())
                }),
                Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ..
                } => {
                    let (cond, yes, no) = (of(cond), of(if_true), of(if_false));
                    std::array::from_fn(|pixel| {
                        if cond[pixel] != 0 {
                            yes[pixel]
                        } else {
                            no[pixel]
                        }
                    })
                }
                Inst::StoreAttr {
                    attr: AttrId::ColorTarget(0, 0),
                    value,
                } => return of(value),
                Inst::StoreAttr { .. } => continue,
                ref other => panic!("the test does not run {other:?}"),
            };
            values.insert(node.id, value);
        }
        panic!("no color written");
    }

    /// Runs the instructions on a host without subgroups.
    fn red_of(instructions: &[u64], quad: [u32; 4]) -> [u32; 4] {
        let code = fragment(instructions);
        let header = MaxwellHeader::parse(&code).unwrap();
        let program = lower_maxwell(&header, &code[80..], &config(false))
            .unwrap()
            .program;
        run_quad(&program, quad)
    }

    #[test]
    fn a_pixel_is_the_one_active_lane_of_its_group() {
        const S2R_R0: u64 = 0xF0C8_0000_0007_0000;
        // SR_LANEID and SR_EQMASK, SR_LTMASK, SR_LEMASK, SR_GTMASK, SR_GEMASK.
        for (register, of_lane) in [
            (0, [0, 1, 2, 3]),
            (56, [1, 2, 4, 8]),
            (57, [0, 1, 3, 7]),
            (58, [1, 3, 7, 15]),
            (59, [!1, !3, !7, !15]),
            (60, [!0, !1, !3, !7]),
        ] {
            let read = S2R_R0 | register << 20;
            assert_eq!(
                red_of(&[read, EXIT], [0; 4]),
                of_lane,
                "register {register}"
            );
        }
    }

    #[test]
    fn a_vote_hears_only_the_pixel_itself() {
        // VOTE.<op> P1, R0, P0, where P0 says whether R4 is zero, then @P1 MOV32I R0, 0x51.
        const ISETP_P0_R4_IS_ZERO: u64 = 0x5B65_0380_0FF7_0407;
        const VOTE: u64 = 0x50D8_2000_0007_0000;
        const IF_P1_MOV_R0: u64 = 0x0100_0000_0511_F000;
        let yes = [0, 7, 0, 9];
        for op in 0..3_u64 {
            let ask = [MOV_R4_PER_PIXEL, ISETP_P0_R4_IS_ZERO, VOTE | op << 48];
            let ballot = red_of(&[ask[0], ask[1], ask[2], EXIT], yes);
            assert_eq!(ballot, [1, 0, 4, 0], "ballot of {op}");
            let outcome = red_of(&[ask[0], ask[1], ask[2], IF_P1_MOV_R0, EXIT], yes);
            // All lanes of a group of one say the same.
            let no = if op == 2 { 0x51 } else { 0 };
            assert_eq!(outcome, [0x51, no, 0x51, no], "outcome of {op}");
        }
    }

    #[test]
    fn a_read_anywhere_in_the_group_finds_the_pixel_itself() {
        // As in The Legend of Zelda: Echoes of Wisdom: SHFL.IDX P1, R0, R4, <R5>, 0x1E or 0x1F.
        const MOV_R5: u64 = 0x0100_0000_0007_F005;
        const IF_P1_MOV_R0: u64 = 0x0100_0000_0511_F000;
        let words = [11, 22, 33, 44];
        for (clamp, index, is_in_range) in [
            (0x1F_u64, 31_u64, true),
            (0x1E, 31, false),
            (0x1E, 30, true),
            (0x1E, 2, true),
        ] {
            let shuffle = 0xEF11_0000_2057_0400 | clamp << 34;
            let read = [MOV_R4_PER_PIXEL, MOV_R5 | index << 20, shuffle];
            let found = red_of(&[read[0], read[1], read[2], EXIT], words);
            assert_eq!(found, words, "clamp {clamp}, index {index}");
            let found = red_of(&[read[0], read[1], read[2], IF_P1_MOV_R0, EXIT], words);
            let expected = if is_in_range { [0x51; 4] } else { words };
            assert_eq!(found, expected, "clamp {clamp}, index {index}");
        }
        // Butterflies with 1 and 2 stay in the quad, whose pixels are there, whatever the mask.
        let butterfly = |index: u64| 0xEF17_007C_F007_0400 | index << 20;
        for (index, expected) in [
            (1, [22, 11, 44, 33]),
            (2, [33, 44, 11, 22]),
            (4, words),
            (16, words),
        ] {
            let found = red_of(&[MOV_R4_PER_PIXEL, butterfly(index), EXIT], words);
            assert_eq!(found, expected, "butterfly {index}");
        }
    }

    #[test]
    fn a_shader_that_works_on_whole_groups_needs_no_subgroups_where_the_host_has_none() {
        let game = [
            0x50D9_E380_0007_0011, // VOTE.ANY R17, PT
            0xF0C8_0000_0397_0002, // S2R R2, SR_LTMASK
            0xF0C8_0000_0007_0003, // S2R R3, SR_LANEID
            0xEF17_0078_2137_131B, // SHFL.IDX R27, R19, R19, 0x1E
            0xEF17_007C_F107_211B, // SHFL.BFLY R27, R33, 16, 0x1F
            EXIT,
        ];
        assert!(!uses_subgroups(&translate(&game, false)));
        assert!(uses_subgroups(&translate(&game, true)));
    }

    #[test]
    fn a_read_inside_the_quad_sets_its_predicate() {
        // SHFL P1, R0, R4, then @P1 MOV32I R0, 0x51.
        let shuffle = SHFL_ROW & !(7 << 48 | 0xFFFF) | 1 << 48 | 4 << 8;
        let code = [MOV_R4_PER_PIXEL, shuffle, 0x0100_0000_0511_F000, EXIT];
        assert_eq!(red_of(&code, [1, 2, 3, 4]), [0x51; 4]);
    }

    #[test]
    fn a_pixel_reads_the_exact_word_of_every_other_one_in_its_quad() {
        let quads = [
            [0x3F80_0000, 0xBF80_0001, 0x7FC0_0000, 0xFF80_0000],
            [0, u32::MAX, 0x8000_0000, 1],
            [0xFFFF, 0x1_0000, 0x1234_5678, 0x8765_4321],
        ];
        for index in 0..4_u32 {
            for is_butterfly in [false, true] {
                // SHFL R0, R4 with this index.
                let shuffle = (SHFL_ROW & !(0x1F << 20 | 3 << 30 | 0xFFFF))
                    | u64::from(index) << 20
                    | if is_butterfly { 3 << 30 } else { 0 }
                    | 4 << 8;
                for quad in quads {
                    let expected: [u32; 4] = std::array::from_fn(|pixel| {
                        let read = usize::try_from(index).unwrap();
                        quad[if is_butterfly { pixel ^ read } else { read }]
                    });
                    assert_eq!(
                        red_of(&[MOV_R4_PER_PIXEL, shuffle, EXIT], quad),
                        expected,
                        "index {index}, butterfly {is_butterfly}"
                    );
                }
            }
        }
    }
}
