//! Maxwell `SM_53` SASS -> Ampere-superset SSA IR lowering.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use std::collections::BTreeMap;

use crate::contract::{ShaderError, ShaderStage, ShaderUnknownOpcodePolicy, TranslateConfig};
use crate::frontend::maxwell::bundle::{DecodedWord, decode_bundles};
use crate::frontend::maxwell::cfg;
use crate::frontend::maxwell::decode::{
    MaxwellOpcode, MaxwellPredicate, decode_global_atom, decode_instruction, decode_ldg, decode_stg,
};
use crate::header::{MaxwellHeader, PixelImap};
use crate::ir::pass::{IrPassBudget, MemoCache, trace_unique_cbuf_origin};
use crate::ir::{
    AttrId, BlockId, CbufBinding, CmpOp, Inst, IrProgram, IrType, LocalId, SysVal, ValueId,
};

/// Result of lowering Maxwell SASS bytecode into an [`IrProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaxwellLowerOutput {
    pub program: IrProgram,
    pub instructions_decoded: u32,
    pub unknown_opcodes_mitigated: u32,
    pub bindless_trace_visits: u32,
}

const REG_RZ: usize = 255;
pub(super) const PRED_PT: u8 = 7;

struct PendingJoin {
    branch_blk: BlockId,
    saved_regs: [Option<ValueId>; 256],
    saved_preds: [Option<ValueId>; 8],
}

pub(super) struct LowerCtx<'a> {
    pub(super) header: &'a MaxwellHeader,
    program: IrProgram,
    cur_block: BlockId,
    zero_u32: ValueId,
    false_u1: ValueId,
    regs: [Option<ValueId>; 256],
    preds: [Option<ValueId>; 8],
    pending_joins: BTreeMap<u32, PendingJoin>,
    unknown_mitigated: u32,
    use_locals: bool,
    reg_locals: [Option<LocalId>; 256],
    pred_locals: [Option<LocalId>; 8],
    dirty_regs: [bool; 256],
    dirty_preds: [bool; 8],
    bindless_budget: IrPassBudget,
    bindless_memo: MemoCache<CbufBinding>,
}

impl<'a> LowerCtx<'a> {
    fn new(header: &'a MaxwellHeader, ir_visit_budget: u32) -> Self {
        let mut program = IrProgram::new(header.stage);
        let entry = program.new_block();
        let zero_u32 = program.emit(entry, Some(IrType::U32), Inst::ConstU32(0));
        let false_u1 = program.emit(entry, Some(IrType::U1), Inst::ConstBool(false));
        Self {
            header,
            program,
            cur_block: entry,
            zero_u32,
            false_u1,
            regs: [None; 256],
            preds: [None; 8],
            pending_joins: BTreeMap::new(),
            unknown_mitigated: 0,
            use_locals: false,
            reg_locals: [None; 256],
            pred_locals: [None; 8],
            dirty_regs: [false; 256],
            dirty_preds: [false; 8],
            bindless_budget: IrPassBudget::new(ir_visit_budget),
            bindless_memo: MemoCache::default(),
        }
    }

    pub(super) fn new_for_cfg(header: &'a MaxwellHeader, ir_visit_budget: u32) -> Self {
        let mut program = IrProgram::new(header.stage);
        let entry = program.new_block();
        Self {
            header,
            program,
            cur_block: entry,
            zero_u32: ValueId(0),
            false_u1: ValueId(0),
            regs: [None; 256],
            preds: [None; 8],
            pending_joins: BTreeMap::new(),
            unknown_mitigated: 0,
            use_locals: true,
            reg_locals: [None; 256],
            pred_locals: [None; 8],
            dirty_regs: [false; 256],
            dirty_preds: [false; 8],
            bindless_budget: IrPassBudget::new(ir_visit_budget),
            bindless_memo: MemoCache::default(),
        }
    }

    pub(super) fn resolve_bindless_cbuf(
        &mut self,
        handle: ValueId,
        offset: u32,
    ) -> Result<(u32, u32), ShaderError> {
        trace_unique_cbuf_origin(
            &self.program,
            handle,
            &mut self.bindless_budget,
            &mut self.bindless_memo,
        )?
        .map(|cb| (cb.binding, cb.max_byte_offset))
        .ok_or(ShaderError::UnsupportedFeature {
            offset,
            detail: "bindless texture handle cannot be traced to unique static cbuf offset",
        })
    }

    pub(super) const fn bindless_trace_visits(&self) -> u32 {
        self.bindless_budget.visited()
    }

    pub(super) const fn cur_block(&self) -> BlockId {
        self.cur_block
    }

    pub(super) fn set_cur_block(&mut self, block: BlockId) {
        self.cur_block = block;
    }

    pub(super) fn new_block(&mut self) -> BlockId {
        self.program.new_block()
    }

    pub(super) fn reserve_block_id(&mut self) -> BlockId {
        self.program.reserve_block_id()
    }

    pub(super) fn push_block(&mut self, id: BlockId) {
        self.program.push_block(id);
    }

    pub(super) fn new_local(&mut self, ty: IrType) -> LocalId {
        self.program.new_local(ty)
    }

    pub(super) fn into_program(self) -> IrProgram {
        self.program
    }

    fn ensure_reg_local(&mut self, idx: usize) -> LocalId {
        if let Some(loc) = self.reg_locals.get(idx).copied().flatten() {
            return loc;
        }
        let loc = self.program.new_local(IrType::U32);
        if let Some(slot) = self.reg_locals.get_mut(idx) {
            *slot = Some(loc);
        }
        loc
    }

    fn ensure_pred_local(&mut self, idx: usize) -> LocalId {
        if let Some(loc) = self.pred_locals.get(idx).copied().flatten() {
            return loc;
        }
        let loc = self.program.new_local(IrType::U1);
        if let Some(slot) = self.pred_locals.get_mut(idx) {
            *slot = Some(loc);
        }
        loc
    }

    pub(super) fn reset_block_cache(&mut self) {
        self.regs = [None; 256];
        self.preds = [None; 8];
        self.dirty_regs = [false; 256];
        self.dirty_preds = [false; 8];
    }

    pub(super) fn flush_dirty_locals(&mut self) {
        for r in 0..REG_RZ {
            if self.dirty_regs.get(r).copied().unwrap_or(false)
                && let Some(val) = self.regs.get(r).copied().flatten()
            {
                let loc = self.ensure_reg_local(r);
                self.emit(
                    None,
                    Inst::StoreLocal {
                        local: loc,
                        value: val,
                    },
                );
            }
        }
        for p in 0..usize::from(PRED_PT) {
            if self.dirty_preds.get(p).copied().unwrap_or(false)
                && let Some(val) = self.preds.get(p).copied().flatten()
            {
                let loc = self.ensure_pred_local(p);
                self.emit(
                    None,
                    Inst::StoreLocal {
                        local: loc,
                        value: val,
                    },
                );
            }
        }
        self.dirty_regs = [false; 256];
        self.dirty_preds = [false; 8];
    }

    pub(super) fn init_cfg_entry_locals(&mut self, pc_local: LocalId, loop_header: BlockId) {
        let zero = self.const_u32(0);
        let f_val = self.const_bool(false);
        self.emit(
            None,
            Inst::StoreLocal {
                local: pc_local,
                value: zero,
            },
        );
        for loc in self.reg_locals.into_iter().flatten() {
            self.emit(
                None,
                Inst::StoreLocal {
                    local: loc,
                    value: zero,
                },
            );
        }
        for loc in self.pred_locals.into_iter().flatten() {
            self.emit(
                None,
                Inst::StoreLocal {
                    local: loc,
                    value: f_val,
                },
            );
        }
        self.emit(None, Inst::Branch(loop_header));
    }

    fn enter_merge_block(&mut self, offset: u32, target_blk: BlockId) {
        let fall_blk = self.cur_block;
        let fall_terminated = self.program.is_block_terminated(fall_blk);
        if !fall_terminated {
            self.emit(None, Inst::Branch(target_blk));
        }
        self.program.push_block(target_blk);
        self.cur_block = target_blk;

        if let Some(join) = self.pending_joins.remove(&offset) {
            if fall_terminated {
                self.regs = join.saved_regs;
                self.preds = join.saved_preds;
            } else {
                for r in 0..256 {
                    let v_br = join.saved_regs.get(r).copied().flatten();
                    let v_fl = self.regs.get(r).copied().flatten();
                    if v_br != v_fl {
                        let phi = self.emit(
                            Some(IrType::U32),
                            Inst::Phi {
                                ty: IrType::U32,
                                incoming: vec![
                                    (join.branch_blk, v_br.unwrap_or(self.zero_u32)),
                                    (fall_blk, v_fl.unwrap_or(self.zero_u32)),
                                ],
                            },
                        );
                        if let Some(slot) = self.regs.get_mut(r) {
                            *slot = Some(phi);
                        }
                    }
                }
                for p in 0..8 {
                    let p_br = join.saved_preds.get(p).copied().flatten();
                    let p_fl = self.preds.get(p).copied().flatten();
                    if p_br != p_fl {
                        let phi = self.emit(
                            Some(IrType::U1),
                            Inst::Phi {
                                ty: IrType::U1,
                                incoming: vec![
                                    (join.branch_blk, p_br.unwrap_or(self.false_u1)),
                                    (fall_blk, p_fl.unwrap_or(self.false_u1)),
                                ],
                            },
                        );
                        if let Some(slot) = self.preds.get_mut(p) {
                            *slot = Some(phi);
                        }
                    }
                }
            }
        }
    }

    pub(super) fn emit(&mut self, ty: Option<IrType>, inst: Inst) -> ValueId {
        self.program.emit(self.cur_block, ty, inst)
    }

    pub(super) fn const_u32(&mut self, val: u32) -> ValueId {
        self.emit(Some(IrType::U32), Inst::ConstU32(val))
    }

    pub(super) fn const_f32(&mut self, val: f32) -> ValueId {
        self.emit(Some(IrType::F32), Inst::ConstF32(val.to_bits()))
    }

    pub(super) fn const_bool(&mut self, val: bool) -> ValueId {
        self.emit(Some(IrType::U1), Inst::ConstBool(val))
    }

    pub(super) fn read_u32(&mut self, reg: u8) -> ValueId {
        let idx = usize::from(reg);
        if idx == REG_RZ {
            return self.const_u32(0);
        }
        if let Some(v) = self.regs.get(idx).copied().flatten() {
            return v;
        }
        if self.use_locals {
            let loc = self.ensure_reg_local(idx);
            let v = self.emit(Some(IrType::U32), Inst::LoadLocal(loc));
            if let Some(slot) = self.regs.get_mut(idx) {
                *slot = Some(v);
            }
            return v;
        }
        self.const_u32(0)
    }

    pub(super) fn read_f32(&mut self, reg: u8) -> ValueId {
        let idx = usize::from(reg);
        if idx == REG_RZ {
            return self.const_f32(0.0);
        }
        let u = self.read_u32(reg);
        self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(u))
    }

    pub(super) fn read_pred(&mut self, index: u8, negated: bool) -> ValueId {
        if index >= PRED_PT {
            return self.const_bool(!negated);
        }
        let idx = usize::from(index);
        let raw = if let Some(v) = self.preds.get(idx).copied().flatten() {
            v
        } else if self.use_locals {
            let loc = self.ensure_pred_local(idx);
            let v = self.emit(Some(IrType::U1), Inst::LoadLocal(loc));
            if let Some(slot) = self.preds.get_mut(idx) {
                *slot = Some(v);
            }
            v
        } else {
            self.const_bool(false)
        };
        if negated {
            self.emit(Some(IrType::U1), Inst::LogicalNot(raw))
        } else {
            raw
        }
    }

    pub(super) fn guard_value(&mut self, pred: MaxwellPredicate) -> Option<ValueId> {
        if pred.is_always_true() {
            None
        } else {
            Some(self.read_pred(pred.index, pred.negated))
        }
    }

    pub(super) fn write_u32(&mut self, reg: u8, val: ValueId, guard: Option<ValueId>) {
        let idx = usize::from(reg);
        if idx == REG_RZ {
            return;
        }
        let final_val = if let Some(cond) = guard {
            let old = self.read_u32(reg);
            self.emit(
                Some(IrType::U32),
                Inst::Select {
                    cond,
                    if_true: val,
                    if_false: old,
                    ty: IrType::U32,
                },
            )
        } else {
            val
        };
        if let Some(slot) = self.regs.get_mut(idx) {
            *slot = Some(final_val);
        }
        if self.use_locals
            && let Some(dirty) = self.dirty_regs.get_mut(idx)
        {
            *dirty = true;
        }
    }

    pub(super) fn write_f32(&mut self, reg: u8, val: ValueId, guard: Option<ValueId>) {
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        self.write_u32(reg, bits, guard);
    }

    pub(super) fn write_pred(&mut self, index: u8, val: ValueId, guard: Option<ValueId>) {
        if index >= PRED_PT {
            return;
        }
        let idx = usize::from(index);
        let final_val = if let Some(cond) = guard {
            let old = self.read_pred(index, false);
            self.emit(
                Some(IrType::U1),
                Inst::Select {
                    cond,
                    if_true: val,
                    if_false: old,
                    ty: IrType::U1,
                },
            )
        } else {
            val
        };
        if let Some(slot) = self.preds.get_mut(idx) {
            *slot = Some(final_val);
        }
        if self.use_locals
            && let Some(dirty) = self.dirty_preds.get_mut(idx)
        {
            *dirty = true;
        }
    }

    pub(super) fn apply_fp_mods(&mut self, mut val: ValueId, abs: bool, neg: bool) -> ValueId {
        if abs {
            val = self.emit(Some(IrType::F32), Inst::FAbs(val));
        }
        if neg {
            val = self.emit(Some(IrType::F32), Inst::FNeg(val));
        }
        val
    }

    pub(super) fn apply_fp_sat(&mut self, val: ValueId) -> ValueId {
        let zero = self.const_f32(0.0);
        let one = self.const_f32(1.0);
        let lt_zero = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Lt,
                ordered: true,
                lhs: val,
                rhs: zero,
            },
        );
        let clamped_lo = self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: lt_zero,
                if_true: zero,
                if_false: val,
                ty: IrType::F32,
            },
        );
        let gt_one = self.emit(
            Some(IrType::U1),
            Inst::CmpF32 {
                op: CmpOp::Gt,
                ordered: true,
                lhs: clamped_lo,
                rhs: one,
            },
        );
        self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: gt_one,
                if_true: one,
                if_false: clamped_lo,
                ty: IrType::F32,
            },
        )
    }

    pub(super) fn read_cbuf_u32(&mut self, raw: u64, offset: u32) -> Result<ValueId, ShaderError> {
        let word_off = u32::try_from((raw >> 20) & 0x3FFF).unwrap_or(0);
        let binding = u32::try_from((raw >> 34) & 0x1F).unwrap_or(0);
        if binding >= 18 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "constant buffer binding >= 18",
            });
        }
        let byte_offset = word_off.saturating_mul(4);
        Ok(self.emit(
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding,
                byte_offset,
            },
        ))
    }

    pub(super) fn read_cbuf_f32(&mut self, raw: u64, offset: u32) -> Result<ValueId, ShaderError> {
        let u = self.read_cbuf_u32(raw, offset)?;
        Ok(self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(u)))
    }

    pub(super) fn read_imm20_u32(&mut self, raw: u64) -> ValueId {
        let low19 = u32::try_from((raw >> 20) & 0x7_FFFF).unwrap_or(0);
        let neg = ((raw >> 56) & 1) != 0;
        let val = if neg {
            low19.wrapping_add(0xFFF8_0000)
        } else {
            low19
        };
        self.const_u32(val)
    }

    pub(super) fn read_imm20_f32(&mut self, raw: u64) -> ValueId {
        let low19 = u32::try_from((raw >> 20) & 0x7_FFFF).unwrap_or(0);
        let sign = if ((raw >> 56) & 1) != 0 {
            1u32 << 31
        } else {
            0
        };
        let bits = sign.wrapping_add(low19 << 12);
        self.emit(Some(IrType::F32), Inst::ConstF32(bits))
    }

    pub(super) fn read_imm32_u32(&mut self, raw: u64) -> ValueId {
        let imm = u32::try_from((raw >> 20) & 0xFFFF_FFFF).unwrap_or(0);
        self.const_u32(imm)
    }

    pub(super) fn read_imm32_f32(&mut self, raw: u64) -> ValueId {
        let bits = u32::try_from((raw >> 20) & 0xFFFF_FFFF).unwrap_or(0);
        self.emit(Some(IrType::F32), Inst::ConstF32(bits))
    }

    pub(super) fn flush_subnormal_f32(&mut self, val: ValueId) -> ValueId {
        let raw_bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        let abs_mask = self.const_u32(0x7FFF_FFFF);
        let abs_bits = self.emit(Some(IrType::U32), Inst::BitAnd(raw_bits, abs_mask));
        let min_normal = self.const_u32(0x0080_0000);
        let is_subnormal = self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Lt,
                signed: false,
                lhs: abs_bits,
                rhs: min_normal,
            },
        );
        let zero_f = self.const_f32(0.0f32);
        self.emit(
            Some(IrType::F32),
            Inst::Select {
                cond: is_subnormal,
                if_true: zero_f,
                if_false: val,
                ty: IrType::F32,
            },
        )
    }

    pub(super) fn combine_pred(
        &mut self,
        a: ValueId,
        b: ValueId,
        bop: u64,
        offset: u32,
    ) -> Result<ValueId, ShaderError> {
        match bop {
            0 => Ok(self.emit(Some(IrType::U1), Inst::LogicalAnd(a, b))),
            1 => Ok(self.emit(Some(IrType::U1), Inst::LogicalOr(a, b))),
            2 => Ok(self.emit(Some(IrType::U1), Inst::LogicalXor(a, b))),
            _ => Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "invalid predicate boolean op",
            }),
        }
    }

    fn bit_mux(&mut self, sel: ValueId, hi: ValueId, lo: ValueId) -> ValueId {
        if hi == lo {
            return hi;
        }
        let not_sel = self.emit(Some(IrType::U32), Inst::BitNot(sel));
        let lhs = self.emit(Some(IrType::U32), Inst::BitAnd(sel, hi));
        let rhs = self.emit(Some(IrType::U32), Inst::BitAnd(not_sel, lo));
        self.emit(Some(IrType::U32), Inst::BitOr(lhs, rhs))
    }

    fn eval_lop3(&mut self, a: ValueId, b: ValueId, c: ValueId, lut: u8) -> ValueId {
        let zero = self.const_u32(0);
        let ones = self.const_u32(u32::MAX);
        let mut leaves = [zero; 8];
        for (bit, slot) in leaves.iter_mut().enumerate() {
            if ((lut >> bit) & 1) != 0 {
                *slot = ones;
            }
        }
        // Shannon expansion: bit index = (a << 2) | (b << 1) | c (matches A=0xF0, B=0xCC, C=0xAA).
        let c0 = self.bit_mux(c, leaves[1], leaves[0]);
        let c1 = self.bit_mux(c, leaves[3], leaves[2]);
        let c2 = self.bit_mux(c, leaves[5], leaves[4]);
        let c3 = self.bit_mux(c, leaves[7], leaves[6]);
        let b0 = self.bit_mux(b, c1, c0);
        let b1 = self.bit_mux(b, c3, c2);
        self.bit_mux(a, b1, b0)
    }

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

    fn lower_exit(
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

    fn lower_kil(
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

    pub(super) fn lower_fadd_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        ftz: bool,
        sat: bool,
        guard: Option<ValueId>,
    ) {
        if ftz {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
        }
        let mut res = self.emit(Some(IrType::F32), Inst::FAdd(op_a, op_b));
        if ftz {
            res = self.flush_subnormal_f32(res);
        }
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
    }

    fn lower_fadd(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 39) & 3) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FADD non-default rounding or CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let src_a = self.read_f32(reg_field(raw, 8));
        let op_a = self.apply_fp_mods(src_a, ((raw >> 46) & 1) != 0, ((raw >> 48) & 1) != 0);
        let op_b = self.apply_fp_mods(src_b, ((raw >> 49) & 1) != 0, ((raw >> 45) & 1) != 0);
        let ftz = ((raw >> 44) & 1) != 0;
        let sat = ((raw >> 50) & 1) != 0;
        self.lower_fadd_core(dest, (op_a, op_b), ftz, sat, guard);
        Ok(())
    }

    pub(super) fn lower_fmul_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        (fmz, scale, sat): (u64, u64, bool),
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if fmz == 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL invalid FMZ mode",
            });
        }
        let scale_factor = match scale {
            0 => None,
            1 => Some(0.5f32),
            2 => Some(0.25f32),
            3 => Some(0.125f32),
            4 => Some(8.0f32),
            5 => Some(4.0f32),
            6 => Some(2.0f32),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "FMUL invalid scale",
                });
            }
        };
        if scale != 0 && fmz != 1 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL scale requires FTZ mode",
            });
        }
        if fmz != 0 {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
        }
        if let Some(factor) = scale_factor {
            // Maxwell applies FMUL scale to operand A before multiplying by B (scale != 0 requires FTZ).
            let factor_val = self.const_f32(factor);
            op_a = self.emit(Some(IrType::F32), Inst::FMul(op_a, factor_val));
            op_a = self.flush_subnormal_f32(op_a);
        }
        let mut res = self.emit(Some(IrType::F32), Inst::FMul(op_a, op_b));
        if fmz == 2 && !sat {
            let zero = self.const_f32(0.0f32);
            let a_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_a,
                    rhs: zero,
                },
            );
            let b_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_b,
                    rhs: zero,
                },
            );
            let any_zero = self.emit(Some(IrType::U1), Inst::LogicalOr(a_zero, b_zero));
            res = self.emit(
                Some(IrType::F32),
                Inst::Select {
                    cond: any_zero,
                    if_true: zero,
                    if_false: res,
                    ty: IrType::F32,
                },
            );
        }
        if fmz != 0 {
            res = self.flush_subnormal_f32(res);
        }
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
        Ok(())
    }

    fn lower_fmul(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 39) & 3) != 0 || ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FMUL non-default rounding or CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_f32(reg_field(raw, 8));
        let op_b = self.apply_fp_mods(src_b, false, ((raw >> 48) & 1) != 0);
        let scale = (raw >> 41) & 7;
        let fmz = (raw >> 44) & 3;
        let sat = ((raw >> 50) & 1) != 0;
        self.lower_fmul_core(dest, (op_a, op_b), (fmz, scale, sat), guard, offset)
    }

    pub(super) fn lower_ffma_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b, mut op_c): (ValueId, ValueId, ValueId),
        fmz: u64,
        sat: bool,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if fmz == 3 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FFMA invalid FMZ mode",
            });
        }
        if fmz != 0 {
            op_a = self.flush_subnormal_f32(op_a);
            op_b = self.flush_subnormal_f32(op_b);
            op_c = self.flush_subnormal_f32(op_c);
        }
        let mut res = self.emit(Some(IrType::F32), Inst::FFma(op_a, op_b, op_c));
        if fmz == 2 && !sat {
            let zero = self.const_f32(0.0f32);
            let a_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_a,
                    rhs: zero,
                },
            );
            let b_zero = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: op_b,
                    rhs: zero,
                },
            );
            let any_zero = self.emit(Some(IrType::U1), Inst::LogicalOr(a_zero, b_zero));
            res = self.emit(
                Some(IrType::F32),
                Inst::Select {
                    cond: any_zero,
                    if_true: op_c,
                    if_false: res,
                    ty: IrType::F32,
                },
            );
        }
        if fmz != 0 {
            res = self.flush_subnormal_f32(res);
        }
        if sat {
            res = self.apply_fp_sat(res);
        }
        self.write_f32(dest, res, guard);
        Ok(())
    }

    fn lower_ffma(
        &mut self,
        raw: u64,
        src_b: ValueId,
        src_c: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 || ((raw >> 51) & 3) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "FFMA non-default rounding or CC not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_f32(reg_field(raw, 8));
        let op_b = self.apply_fp_mods(src_b, false, ((raw >> 48) & 1) != 0);
        let op_c = self.apply_fp_mods(src_c, false, ((raw >> 49) & 1) != 0);
        let fmz = (raw >> 53) & 3;
        let sat = ((raw >> 50) & 1) != 0;
        self.lower_ffma_core(dest, (op_a, op_b, op_c), fmz, sat, guard, offset)
    }

    pub(super) fn lower_iadd_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        neg_a: bool,
        neg_b: bool,
        po: bool,
        guard: Option<ValueId>,
    ) {
        let zero = self.const_u32(0);
        if !po && neg_b {
            op_b = self.emit(Some(IrType::U32), Inst::ISub(zero, op_b));
        }
        if !po && neg_a {
            op_a = self.emit(Some(IrType::U32), Inst::ISub(zero, op_a));
        }
        let mut res = self.emit(Some(IrType::U32), Inst::IAdd(op_a, op_b));
        if po {
            let one = self.const_u32(1);
            res = self.emit(Some(IrType::U32), Inst::IAdd(res, one));
        }
        self.write_u32(dest, res, guard);
    }

    fn lower_iadd(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 || ((raw >> 50) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IADD X/CC/SAT not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let neg_b = ((raw >> 48) & 1) != 0;
        let neg_a = ((raw >> 49) & 1) != 0;
        let po = neg_a && neg_b;
        self.lower_iadd_core(dest, (op_a, op_b), neg_a, neg_b, po, guard);
        Ok(())
    }

    fn lower_iadd3(
        &mut self,
        raw: u64,
        mut op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 || ((raw >> 48) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "IADD3 CC/X not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let mut op_a = self.read_u32(reg_field(raw, 8));
        let mut op_c = self.read_u32(reg_field(raw, 39));
        let zero = self.const_u32(0);
        if ((raw >> 51) & 1) != 0 {
            op_a = self.emit(Some(IrType::U32), Inst::ISub(zero, op_a));
        }
        if ((raw >> 50) & 1) != 0 {
            op_b = self.emit(Some(IrType::U32), Inst::ISub(zero, op_b));
        }
        if ((raw >> 49) & 1) != 0 {
            op_c = self.emit(Some(IrType::U32), Inst::ISub(zero, op_c));
        }
        let ab = self.emit(Some(IrType::U32), Inst::IAdd(op_a, op_b));
        let abc = self.emit(Some(IrType::U32), Inst::IAdd(ab, op_c));
        self.write_u32(dest, abc, guard);
        Ok(())
    }

    pub(super) fn lower_lop_core(
        &mut self,
        dest: u8,
        (mut op_a, mut op_b): (ValueId, ValueId),
        inv_a: bool,
        inv_b: bool,
        bit_op: u64,
        guard: Option<ValueId>,
    ) {
        if inv_a {
            op_a = self.emit(Some(IrType::U32), Inst::BitNot(op_a));
        }
        if inv_b {
            op_b = self.emit(Some(IrType::U32), Inst::BitNot(op_b));
        }
        let res = match bit_op {
            0 => self.emit(Some(IrType::U32), Inst::BitAnd(op_a, op_b)),
            1 => self.emit(Some(IrType::U32), Inst::BitOr(op_a, op_b)),
            2 => self.emit(Some(IrType::U32), Inst::BitXor(op_a, op_b)),
            _ => op_b,
        };
        self.write_u32(dest, res, guard);
    }

    fn lower_lop(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 || ((raw >> 47) & 1) != 0 || ((raw >> 48) & 7) != 7 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "LOP X/CC/dest_pred not supported",
            });
        }
        let dest = reg_field(raw, 0);
        let op_a = self.read_u32(reg_field(raw, 8));
        let inv_a = ((raw >> 39) & 1) != 0;
        let inv_b = ((raw >> 40) & 1) != 0;
        let bit_op = (raw >> 41) & 3;
        self.lower_lop_core(dest, (op_a, op_b), inv_a, inv_b, bit_op, guard);
        Ok(())
    }

    pub(super) fn eval_fp_cmp(
        &mut self,
        op_a: ValueId,
        op_b: ValueId,
        cmp_raw: u64,
        offset: u32,
    ) -> Result<ValueId, ShaderError> {
        let ordered = (cmp_raw & 8) == 0;
        let cmp_val = match cmp_raw {
            0 => self.const_bool(false),
            1 | 9 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Lt,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            2 | 10 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            3 | 11 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Le,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            4 | 12 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Gt,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            5 | 13 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ne,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            6 | 14 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            15 => self.const_bool(true),
            _ => {
                return Err(ShaderError::UnsupportedFeature {
                    offset,
                    detail: "FP NaN/NUM compare op not supported",
                });
            }
        };
        Ok(cmp_val)
    }

    fn lower_fsetp(
        &mut self,
        raw: u64,
        src_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        let src_a = self.read_f32(reg_field(raw, 8));
        let op_a = self.apply_fp_mods(src_a, ((raw >> 7) & 1) != 0, ((raw >> 43) & 1) != 0);
        let op_b = self.apply_fp_mods(src_b, ((raw >> 44) & 1) != 0, ((raw >> 6) & 1) != 0);
        let cmp_val = self.eval_fp_cmp(op_a, op_b, (raw >> 48) & 0x0F, offset)?;

        let bop_pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
        let bop_pred_neg = ((raw >> 42) & 1) != 0;
        let bop = (raw >> 45) & 3;
        let bop_pred = self.read_pred(bop_pred_idx, bop_pred_neg);
        let res_a = self.combine_pred(cmp_val, bop_pred, bop, offset)?;
        let not_cmp = self.emit(Some(IrType::U1), Inst::LogicalNot(cmp_val));
        let res_b = self.combine_pred(not_cmp, bop_pred, bop, offset)?;
        self.write_pred(dest_a, res_a, guard);
        self.write_pred(dest_b, res_b, guard);
        Ok(())
    }

    pub(super) fn eval_int_cmp(
        &mut self,
        op_a: ValueId,
        op_b: ValueId,
        compare_op: u64,
        signed: bool,
    ) -> ValueId {
        match compare_op {
            0 => self.const_bool(false),
            1 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Lt,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            2 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Eq,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            3 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Le,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            4 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Gt,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            5 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ne,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            6 => self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op: CmpOp::Ge,
                    signed,
                    lhs: op_a,
                    rhs: op_b,
                },
            ),
            _ => self.const_bool(true),
        }
    }

    fn lower_isetp(
        &mut self,
        raw: u64,
        op_b: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 43) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset,
                detail: "ISETP extended carry not supported",
            });
        }
        let dest_b = u8::try_from(raw & 7).unwrap_or(PRED_PT);
        let dest_a = u8::try_from((raw >> 3) & 7).unwrap_or(PRED_PT);
        let op_a = self.read_u32(reg_field(raw, 8));
        let signed = ((raw >> 48) & 1) != 0;
        let cmp_val = self.eval_int_cmp(op_a, op_b, (raw >> 49) & 7, signed);

        let bop_pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
        let bop_pred_neg = ((raw >> 42) & 1) != 0;
        let bop = (raw >> 45) & 3;
        let bop_pred = self.read_pred(bop_pred_idx, bop_pred_neg);
        let res_a = self.combine_pred(cmp_val, bop_pred, bop, offset)?;
        let not_cmp = self.emit(Some(IrType::U1), Inst::LogicalNot(cmp_val));
        let res_b = self.combine_pred(not_cmp, bop_pred, bop, offset)?;
        self.write_pred(dest_a, res_a, guard);
        self.write_pred(dest_b, res_b, guard);
        Ok(())
    }
}

pub(super) fn check_flow_test(
    raw: u64,
    offset: u32,
    detail: &'static str,
) -> Result<bool, ShaderError> {
    match raw & 0x1F {
        0x00 => Ok(false),
        0x0F => Ok(true),
        _ => Err(ShaderError::UnsupportedFeature { offset, detail }),
    }
}

pub(super) fn reg_field(raw: u64, shift: u32) -> u8 {
    u8::try_from((raw >> shift) & 0xFF).unwrap_or(255)
}

fn attr_from_byte_offset(byte_offset: u32, insn_offset: u32) -> Result<AttrId, ShaderError> {
    if !byte_offset.is_multiple_of(4) {
        return Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "unaligned attribute byte offset",
        });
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
    if byte_offset == 0x2E0 {
        return Ok(AttrId::PointCoord(0));
    }
    if byte_offset == 0x2E4 {
        return Ok(AttrId::PointCoord(1));
    }
    Err(ShaderError::UnsupportedFeature {
        offset: insn_offset,
        detail: "unsupported attribute offset",
    })
}

fn bra_target_offset(word: DecodedWord) -> Result<u32, ShaderError> {
    // Reject indirect cbuf BRA (bit 5) and non-unconditional CC flow_test ([4:0] != 0x0F = T).
    if ((word.raw >> 5) & 1) != 0 || (word.raw & 0x1F) != 0x0F {
        return Err(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "BRA cbuf or non-T flow_test not supported",
        });
    }
    let raw_off = u32::try_from((word.raw >> 20) & 0x00FF_FFFF).unwrap_or(0);
    // 24-bit signed offset relative to next instruction slot (word.offset + 8).
    let signed_off = if (raw_off & 0x0080_0000) != 0 {
        i64::from(raw_off).saturating_sub(0x0100_0000)
    } else {
        i64::from(raw_off)
    };
    let next_pc = i64::from(word.offset).saturating_add(8);
    let target = next_pc.saturating_add(signed_off);
    if target <= i64::from(word.offset) {
        return Err(ShaderError::UnsupportedFeature {
            offset: word.offset,
            detail: "backward BRA loop not supported in Stage 1",
        });
    }
    u32::try_from(target).map_err(|_| ShaderError::UnsupportedFeature {
        offset: word.offset,
        detail: "BRA target out of range",
    })
}

impl LowerCtx<'_> {
    fn lower_mov_or_ldc(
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

    fn lower_attr_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::Ald => {
                let index_reg = reg_field(raw, 8);
                let patch = ((raw >> 31) & 1) != 0;
                let output_read = ((raw >> 32) & 1) != 0;
                if usize::from(index_reg) != REG_RZ || patch || output_read {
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
                    match byte_off {
                        0x2F8 => {
                            if self.header.stage != ShaderStage::Vertex {
                                return Err(ShaderError::UnsupportedFeature {
                                    offset: off,
                                    detail: "ALD InstanceId only valid in vertex stage",
                                });
                            }
                            let val = self
                                .emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::InstanceIndex));
                            self.write_u32(reg, val, guard);
                        }
                        0x2FC => {
                            if self.header.stage != ShaderStage::Vertex {
                                return Err(ShaderError::UnsupportedFeature {
                                    offset: off,
                                    detail: "ALD VertexId only valid in vertex stage",
                                });
                            }
                            let val =
                                self.emit(Some(IrType::U32), Inst::LoadSysVal(SysVal::VertexIndex));
                            self.write_u32(reg, val, guard);
                        }
                        _ => {
                            let attr = attr_from_byte_offset(byte_off, off)?;
                            match (self.header.stage, attr) {
                                (ShaderStage::Vertex, AttrId::Position(_)) => {
                                    return Err(ShaderError::UnsupportedFeature {
                                        offset: off,
                                        detail: "ALD Position not valid in vertex stage",
                                    });
                                }
                                (ShaderStage::Vertex, AttrId::PointCoord(_)) => {
                                    return Err(ShaderError::UnsupportedFeature {
                                        offset: off,
                                        detail: "ALD PointCoord not valid in vertex stage",
                                    });
                                }
                                (_, AttrId::PointSize) => {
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
                            let val = self.emit(Some(IrType::F32), Inst::LoadAttr { attr });
                            self.write_f32(reg, val, guard);
                        }
                    }
                }
            }
            MaxwellOpcode::Ast => {
                if self.header.stage != ShaderStage::Vertex {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "AST only valid in vertex stage",
                    });
                }
                let index_reg = reg_field(raw, 8);
                let patch = ((raw >> 31) & 1) != 0;
                if usize::from(index_reg) != REG_RZ || patch {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "AST indexed or patch store",
                    });
                }
                let base_off = u32::try_from((raw >> 20) & 0x3FF).unwrap_or(0);
                let elems = u32::try_from(((raw >> 47) & 3).saturating_add(1)).unwrap_or(1);
                let src = reg_field(raw, 0);
                let mut stores = Vec::with_capacity(usize::try_from(elems).unwrap_or(1));
                for e in 0..elems {
                    let attr =
                        attr_from_byte_offset(base_off.saturating_add(e.saturating_mul(4)), off)?;
                    if matches!(attr, AttrId::PointCoord(_)) {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: off,
                            detail: "AST PointCoord not valid as vertex output",
                        });
                    }
                    let reg = src.saturating_add(u8::try_from(e).unwrap_or(0));
                    let val = self.read_f32(reg);
                    stores.push((attr, val));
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
                        self.emit(None, Inst::StoreAttr { attr, value: val });
                    }
                    self.emit(None, Inst::Branch(merge_blk));
                    self.program.push_block(merge_blk);
                    self.cur_block = merge_blk;
                } else {
                    for (attr, val) in stores {
                        self.emit(None, Inst::StoreAttr { attr, value: val });
                    }
                }
            }
            MaxwellOpcode::Ipa => self.lower_ipa(raw, guard, off)?,
            _ => {}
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
        if matches!(attr, AttrId::PointSize) {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "IPA PointSize not valid in fragment stage",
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

    fn lower_fp_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::FaddReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::FaddCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::FaddImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmulReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fmul(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmulCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fmul(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmulImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fmul(raw, b, guard, off)?;
            }
            MaxwellOpcode::FfmaReg => {
                let b = self.read_f32(reg_field(raw, 20));
                let c = self.read_f32(reg_field(raw, 39));
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FfmaCr => {
                let b = self.read_cbuf_f32(raw, off)?;
                let c = self.read_f32(reg_field(raw, 39));
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FfmaRc => {
                let b = self.read_f32(reg_field(raw, 39));
                let c = self.read_cbuf_f32(raw, off)?;
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FfmaImm => {
                let b = self.read_imm20_f32(raw);
                let c = self.read_f32(reg_field(raw, 39));
                self.lower_ffma(raw, b, c, guard, off)?;
            }
            MaxwellOpcode::FsetpReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fsetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::FsetpCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fsetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::FsetpImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fsetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::Mufu => self.lower_mufu(raw, guard, off)?,
            MaxwellOpcode::FmnmxReg => {
                let b = self.read_f32(reg_field(raw, 20));
                self.lower_fmnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmnmxCbuf => {
                let b = self.read_cbuf_f32(raw, off)?;
                self.lower_fmnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::FmnmxImm => {
                let b = self.read_imm20_f32(raw);
                self.lower_fmnmx(raw, b, guard, off)?;
            }
            MaxwellOpcode::I2fReg => {
                let src = self.read_u32(reg_field(raw, 20));
                self.lower_i2f(raw, src, guard, off)?;
            }
            MaxwellOpcode::I2fCbuf => {
                let src = self.read_cbuf_u32(raw, off)?;
                self.lower_i2f(raw, src, guard, off)?;
            }
            MaxwellOpcode::I2fImm => {
                let src = self.read_imm20_u32(raw);
                self.lower_i2f(raw, src, guard, off)?;
            }
            MaxwellOpcode::F2iReg => {
                let src = self.read_f32(reg_field(raw, 20));
                self.lower_f2i(raw, src, guard, off)?;
            }
            MaxwellOpcode::F2iCbuf => {
                let src = self.read_cbuf_f32(raw, off)?;
                self.lower_f2i(raw, src, guard, off)?;
            }
            MaxwellOpcode::F2iImm => {
                return Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "F2I immediate form not supported",
                });
            }
            MaxwellOpcode::F2fReg | MaxwellOpcode::F2fCbuf | MaxwellOpcode::F2fImm => {
                self.lower_f2f(opcode, raw, guard, off)?;
            }
            other => self.lower_fp_ext_op(other, raw, guard, off)?,
        }
        Ok(())
    }

    fn lower_int_op(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        match opcode {
            MaxwellOpcode::IaddReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_iadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::IaddCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_iadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::IaddImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_iadd(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iadd3Reg => {
                if ((raw >> 31) & 0xFF) != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "IADD3_reg shift or half-operand modifiers not supported",
                    });
                }
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_iadd3(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iadd3Cbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_iadd3(raw, b, guard, off)?;
            }
            MaxwellOpcode::Iadd3Imm => {
                let b = self.read_imm20_u32(raw);
                self.lower_iadd3(raw, b, guard, off)?;
            }
            MaxwellOpcode::LopReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_lop(raw, b, guard, off)?;
            }
            MaxwellOpcode::LopCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_lop(raw, b, guard, off)?;
            }
            MaxwellOpcode::LopImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_lop(raw, b, guard, off)?;
            }
            MaxwellOpcode::Lop3Reg | MaxwellOpcode::Lop3Cbuf | MaxwellOpcode::Lop3Imm => {
                self.lower_lop3(opcode, raw, guard, off)?;
            }
            MaxwellOpcode::SelReg | MaxwellOpcode::SelCbuf | MaxwellOpcode::SelImm => {
                let op_a = self.read_u32(reg_field(raw, 8));
                let op_b = match opcode {
                    MaxwellOpcode::SelReg => self.read_u32(reg_field(raw, 20)),
                    MaxwellOpcode::SelCbuf => self.read_cbuf_u32(raw, off)?,
                    _ => self.read_imm20_u32(raw),
                };
                let pred_idx = u8::try_from((raw >> 39) & 7).unwrap_or(PRED_PT);
                let neg_pred = ((raw >> 42) & 1) != 0;
                let cond = self.read_pred(pred_idx, neg_pred);
                let res = self.emit(
                    Some(IrType::U32),
                    Inst::Select {
                        cond,
                        if_true: op_a,
                        if_false: op_b,
                        ty: IrType::U32,
                    },
                );
                self.write_u32(reg_field(raw, 0), res, guard);
            }
            MaxwellOpcode::IsetpReg => {
                let b = self.read_u32(reg_field(raw, 20));
                self.lower_isetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::IsetpCbuf => {
                let b = self.read_cbuf_u32(raw, off)?;
                self.lower_isetp(raw, b, guard, off)?;
            }
            MaxwellOpcode::IsetpImm => {
                let b = self.read_imm20_u32(raw);
                self.lower_isetp(raw, b, guard, off)?;
            }
            other => self.lower_stage2_int_op(other, raw, guard, off)?,
        }
        Ok(())
    }

    fn lower_bra(
        &mut self,
        word: DecodedWord,
        guard: Option<ValueId>,
        branch_targets: &BTreeMap<u32, BlockId>,
    ) -> Result<(), ShaderError> {
        let target_off = bra_target_offset(word)?;
        let target_blk =
            branch_targets
                .get(&target_off)
                .copied()
                .ok_or(ShaderError::UnsupportedFeature {
                    offset: word.offset,
                    detail: "missing BRA target block",
                })?;
        self.pending_joins.insert(
            target_off,
            PendingJoin {
                branch_blk: self.cur_block,
                saved_regs: self.regs,
                saved_preds: self.preds,
            },
        );
        if let Some(cond) = guard {
            let fallthrough = self.program.new_block();
            self.emit(
                None,
                Inst::CondBranch {
                    cond,
                    true_block: target_blk,
                    false_block: fallthrough,
                    merge_block: target_blk,
                },
            );
            self.cur_block = fallthrough;
        } else {
            self.emit(None, Inst::Branch(target_blk));
        }
        Ok(())
    }

    pub(super) fn dispatch_insn(
        &mut self,
        word: DecodedWord,
        opcode: MaxwellOpcode,
        guard: Option<ValueId>,
        branch_targets: &BTreeMap<u32, BlockId>,
    ) -> Result<(), ShaderError> {
        let (raw, off) = (word.raw, word.offset);
        match opcode {
            MaxwellOpcode::Nop => Ok(()),
            MaxwellOpcode::Exit => self.lower_exit(raw, guard, off),
            MaxwellOpcode::Kil => self.lower_kil(raw, guard, off),
            MaxwellOpcode::Bra => self.lower_bra(word, guard, branch_targets),
            MaxwellOpcode::MovReg
            | MaxwellOpcode::MovCbuf
            | MaxwellOpcode::MovImm
            | MaxwellOpcode::Mov32i
            | MaxwellOpcode::Ldc => self.lower_mov_or_ldc(opcode, raw, guard, off),
            MaxwellOpcode::Ald | MaxwellOpcode::Ast | MaxwellOpcode::Ipa => {
                self.lower_attr_op(opcode, raw, guard, off)
            }
            MaxwellOpcode::S2r => self.lower_s2r(raw, guard, off),
            MaxwellOpcode::Texs => self.lower_texs(raw, guard, off),
            MaxwellOpcode::Tex => self.lower_tex(raw, false, guard, off),
            MaxwellOpcode::TexB => self.lower_tex(raw, true, guard, off),
            MaxwellOpcode::Tld => self.lower_tld(raw, false, guard, off),
            MaxwellOpcode::TldB => self.lower_tld(raw, true, guard, off),
            MaxwellOpcode::Tlds => self.lower_tlds(raw, guard, off),
            MaxwellOpcode::Txd => self.lower_txd(raw, false, guard, off),
            MaxwellOpcode::TxdB => self.lower_txd(raw, true, guard, off),
            MaxwellOpcode::Txq => self.lower_txq(raw, false, guard, off),
            MaxwellOpcode::TxqB => self.lower_txq(raw, true, guard, off),
            MaxwellOpcode::Ldg => {
                let _ = decode_ldg(raw);
                Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "LDG global memory load not supported yet",
                })
            }
            MaxwellOpcode::Stg => {
                let _ = decode_stg(raw, off)?;
                Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "STG global memory store not supported yet",
                })
            }
            MaxwellOpcode::Atom | MaxwellOpcode::AtomCas | MaxwellOpcode::Red => {
                let _ = decode_global_atom(opcode, raw, off)?;
                Err(ShaderError::UnsupportedFeature {
                    offset: off,
                    detail: "global atomic (ATOM/RED) not supported yet",
                })
            }
            MaxwellOpcode::FaddReg
            | MaxwellOpcode::FaddCbuf
            | MaxwellOpcode::FaddImm
            | MaxwellOpcode::Fadd32i
            | MaxwellOpcode::FmulReg
            | MaxwellOpcode::FmulCbuf
            | MaxwellOpcode::FmulImm
            | MaxwellOpcode::Fmul32i
            | MaxwellOpcode::FfmaReg
            | MaxwellOpcode::FfmaCr
            | MaxwellOpcode::FfmaRc
            | MaxwellOpcode::FfmaImm
            | MaxwellOpcode::Ffma32i
            | MaxwellOpcode::RroReg
            | MaxwellOpcode::RroCbuf
            | MaxwellOpcode::FsetpReg
            | MaxwellOpcode::FsetpCbuf
            | MaxwellOpcode::FsetpImm
            | MaxwellOpcode::FsetReg
            | MaxwellOpcode::FsetCbuf
            | MaxwellOpcode::FsetImm
            | MaxwellOpcode::FcmpReg
            | MaxwellOpcode::FcmpRc
            | MaxwellOpcode::FcmpCr
            | MaxwellOpcode::FcmpImm
            | MaxwellOpcode::Mufu
            | MaxwellOpcode::FmnmxReg
            | MaxwellOpcode::FmnmxCbuf
            | MaxwellOpcode::FmnmxImm
            | MaxwellOpcode::I2fReg
            | MaxwellOpcode::I2fCbuf
            | MaxwellOpcode::I2fImm
            | MaxwellOpcode::F2iReg
            | MaxwellOpcode::F2iCbuf
            | MaxwellOpcode::F2iImm
            | MaxwellOpcode::F2fReg
            | MaxwellOpcode::F2fCbuf
            | MaxwellOpcode::F2fImm => self.lower_fp_op(opcode, raw, guard, off),
            other => self.lower_int_op(other, raw, guard, off),
        }
    }

    fn lower_lop3(
        &mut self,
        opcode: MaxwellOpcode,
        raw: u64,
        guard: Option<ValueId>,
        off: u32,
    ) -> Result<(), ShaderError> {
        if ((raw >> 47) & 1) != 0 {
            return Err(ShaderError::UnsupportedFeature {
                offset: off,
                detail: "LOP3 CC not supported",
            });
        }
        let a = self.read_u32(reg_field(raw, 8));
        let c = self.read_u32(reg_field(raw, 39));
        let (b, lut) = match opcode {
            MaxwellOpcode::Lop3Reg => {
                if ((raw >> 38) & 1) != 0 || ((raw >> 48) & 7) != 7 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: off,
                        detail: "LOP3 X or dest_pred not supported",
                    });
                }
                let lut = u8::try_from((raw >> 28) & 0xFF).unwrap_or(0);
                (self.read_u32(reg_field(raw, 20)), lut)
            }
            MaxwellOpcode::Lop3Cbuf => {
                let lut = u8::try_from((raw >> 48) & 0xFF).unwrap_or(0);
                (self.read_cbuf_u32(raw, off)?, lut)
            }
            _ => {
                let lut = u8::try_from((raw >> 48) & 0xFF).unwrap_or(0);
                (self.read_imm20_u32(raw), lut)
            }
        };
        let res = self.eval_lop3(a, b, c, lut);
        self.write_u32(reg_field(raw, 0), res, guard);
        Ok(())
    }
}

/// Lowers Maxwell `SM_53` bytecode + parsed SPH [`MaxwellHeader`] into an [`IrProgram`].
pub fn lower_maxwell(
    header: &MaxwellHeader,
    code: &[u8],
    config: &TranslateConfig,
) -> Result<MaxwellLowerOutput, ShaderError> {
    if !matches!(
        header.stage,
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute
    ) {
        return Err(ShaderError::UnsupportedStage(header.stage));
    }

    let words = decode_bundles(code)?;
    if cfg::needs_general_cfg(&words) {
        return cfg::lower_maxwell_general_cfg(header, &words, config);
    }
    let mut ctx = LowerCtx::new(header, config.ir_visit_budget);

    // Pre-scan forward BRA targets; fail closed on duplicate or overlapping structured merges.
    // For forward BRAs in ascending offset order, `word.offset < end && end <= target_off`
    // rejects both duplicate merge targets (`end == target_off`) and crossed spans (`end < target_off`)
    // while permitting sequential (`end <= word.offset`) and properly nested (`target_off < end`) BRAs.
    let mut branch_targets: BTreeMap<u32, BlockId> = BTreeMap::new();
    let mut open_ends: Vec<u32> = Vec::new();
    let mut reachable = true;
    for &word in &words {
        if branch_targets.contains_key(&word.offset) {
            reachable = true;
        }
        if !reachable {
            continue;
        }
        if let Ok(decoded) = decode_instruction(word.offset, word.raw)
            && !decoded.pred.is_always_false()
        {
            if decoded.opcode == MaxwellOpcode::Bra {
                let target_off = bra_target_offset(word)?;
                if open_ends
                    .iter()
                    .any(|&end| word.offset < end && end <= target_off)
                {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: word.offset,
                        detail: "duplicate or overlapping BRA merge target not supported",
                    });
                }
                open_ends.push(target_off);
                branch_targets.insert(target_off, ctx.program.reserve_block_id());
                if decoded.pred.is_always_true() {
                    reachable = false;
                }
            } else if matches!(decoded.opcode, MaxwellOpcode::Exit | MaxwellOpcode::Kil)
                && decoded.pred.is_always_true()
                && (word.raw & 0x1F) == 0x0F
            {
                reachable = false;
            }
        }
    }

    let mut placed_targets: BTreeMap<u32, bool> =
        branch_targets.keys().map(|&off| (off, false)).collect();

    let mut decoded_count = 0u32;
    for word in words {
        if let Some(&target_blk) = branch_targets.get(&word.offset) {
            ctx.enter_merge_block(word.offset, target_blk);
            placed_targets.insert(word.offset, true);
        }
        if ctx.program.is_block_terminated(ctx.cur_block) {
            continue;
        }

        let insn = match decode_instruction(word.offset, word.raw) {
            Ok(i) => i,
            Err(ShaderError::UnknownOpcode { offset, word: raw }) => {
                match config.unknown_opcode_policy {
                    ShaderUnknownOpcodePolicy::Exact => {
                        return Err(ShaderError::UnknownOpcode { offset, word: raw });
                    }
                    ShaderUnknownOpcodePolicy::ZeroNop => {
                        ctx.unknown_mitigated = ctx.unknown_mitigated.saturating_add(1);
                        continue;
                    }
                }
            }
            Err(other) => return Err(other),
        };

        decoded_count = decoded_count.saturating_add(1);
        if insn.pred.is_always_false() {
            continue;
        }
        let guard = ctx.guard_value(insn.pred);
        ctx.dispatch_insn(word, insn.opcode, guard, &branch_targets)?;
    }

    for (&target_off, &placed) in &placed_targets {
        if !placed {
            return Err(ShaderError::UnsupportedFeature {
                offset: target_off,
                detail: "BRA target offset did not match any instruction",
            });
        }
    }

    // Ensure every block ends with a valid terminator.
    let block_ids: Vec<BlockId> = ctx.program.blocks.iter().map(|b| b.id).collect();
    for bid in block_ids {
        if !ctx.program.is_block_terminated(bid) {
            ctx.program.emit(bid, None, Inst::Return);
        }
    }

    let bindless_trace_visits = ctx.bindless_trace_visits();
    Ok(MaxwellLowerOutput {
        program: ctx.program,
        instructions_decoded: decoded_count,
        unknown_opcodes_mitigated: ctx.unknown_mitigated,
        bindless_trace_visits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::maxwell::pack_bundles;

    const PT: u64 = 7 << 16;

    fn pred(word: u64, idx: u8, neg: bool) -> u64 {
        let f = u64::from(idx & 7) | (u64::from(neg) << 3);
        (word & !(0x0Fu64 << 16)) | (f << 16)
    }

    fn bra_t(rel: i32, idx: u8) -> u64 {
        let off = u64::from(rel.cast_unsigned() & 0x00FF_FFFF);
        pred((0xE240u64 << 48) | (off << 20) | 0x0F, idx, false)
    }

    fn mov32i(dst: u8, imm: u32) -> u64 {
        (0x0100u64 << 48) | (u64::from(imm) << 20) | PT | (0x0Fu64 << 12) | u64::from(dst)
    }

    fn exit_pt() -> u64 {
        (0xE300u64 << 48) | PT | 0x0F
    }

    #[test]
    fn bra_emits_phi_for_modified_regs_and_preds_and_rejects_dup_or_overlap() {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let cfg = TranslateConfig::default();

        // @P0 BRA +16 (offset 16 -> target 40): fallthrough at 24 modifies R0 and P1.
        let code = pack_bundles(&[
            mov32i(0, 1.0f32.to_bits()), // 8
            bra_t(16, 0),                // 16 -> 40
            mov32i(0, 2.0f32.to_bits()), // 24
            (0x3660u64 << 48) | (2u64 << 49) | (7u64 << 39) | PT | (1u64 << 3) | 7, // 40 (target)
            exit_pt(),                   // 48
        ]);
        let out = lower_maxwell(&hdr, &code, &cfg).unwrap();
        assert!(matches!(
            out.program.blocks[1].insts.last().map(|n| &n.inst),
            Some(Inst::Branch(_))
        ));
        let merge_blk = out.program.blocks.last().unwrap();
        let phi_count = merge_blk
            .insts
            .iter()
            .filter(|n| {
                matches!(
                    n.inst,
                    Inst::Phi {
                        ty: IrType::U32,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(phi_count, 1);

        // Predicated BRA where fallthrough writes P1 (and R0) before merge at offset 40.
        let code_p = pack_bundles(&[
            bra_t(24, 0),                                                           // 8 -> 40
            (0x3660u64 << 48) | (2u64 << 49) | (7u64 << 39) | PT | (1u64 << 3) | 7, // 16 (sets P1)
            mov32i(0, 1),                                                           // 24
            exit_pt(),                                                              // 40 (target)
        ]);
        let out_p = lower_maxwell(&hdr, &code_p, &cfg).unwrap();
        let m_p = out_p.program.blocks.last().unwrap();
        let pred_phi_count = m_p
            .insts
            .iter()
            .filter(|n| matches!(n.inst, Inst::Phi { ty: IrType::U1, .. }))
            .count();
        assert_eq!(pred_phi_count, 1);

        // Sequential non-overlapping BRAs (8->16, 16->40) and nested BRAs (8->48, 16->40) stay on fast path.
        let seq_bra = pack_bundles(&[bra_t(0, 0), bra_t(16, 1), mov32i(0, 1), exit_pt()]);
        assert_eq!(
            lower_maxwell(&hdr, &seq_bra, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );
        let nested_bra = pack_bundles(&[
            bra_t(32, 0), // 8 -> 48
            bra_t(16, 1), // 16 -> 40
            mov32i(0, 1), // 24
            mov32i(1, 2), // 40
            exit_pt(),    // 48
        ]);
        assert_eq!(
            lower_maxwell(&hdr, &nested_bra, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // Fallthrough terminated by EXIT -> restores branch state without Phi.
        // Bundle 0: 8 (BRA +24 -> 40), 16 (EXIT), 24 (NOP); Bundle 1: 40 (EXIT).
        let code_term = pack_bundles(&[bra_t(24, 0), exit_pt(), mov32i(1, 5), exit_pt()]);
        let out_t = lower_maxwell(&hdr, &code_term, &cfg).unwrap();
        assert!(
            !out_t
                .program
                .blocks
                .iter()
                .any(|b| { b.insts.iter().any(|n| matches!(n.inst, Inst::Phi { .. })) })
        );

        // Duplicate BRA merge target and overlapping/crossed BRA spans now lower via general CFG.
        let dup_bra = pack_bundles(&[bra_t(24, 0), bra_t(16, 1), mov32i(0, 1), exit_pt()]);
        let dup_out = lower_maxwell(&hdr, &dup_bra, &cfg).unwrap();
        assert_ne!(dup_out.program.locals.len(), 0);

        let overlap_bra = pack_bundles(&[
            bra_t(24, 0), // 8 -> 40
            bra_t(24, 1), // 16 -> 48
            mov32i(0, 1), // 24
            mov32i(1, 2), // 40
            exit_pt(),    // 48
        ]);
        let overlap_out = lower_maxwell(&hdr, &overlap_bra, &cfg).unwrap();
        assert_ne!(overlap_out.program.locals.len(), 0);
    }

    #[test]
    fn predicated_ast_and_exit_guard_stores_inside_branch() {
        let cfg = TranslateConfig::default();

        // Predicated @P0 AST in vertex shader wraps StoreAttr in CondBranch.
        let vs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0xF, &[])).unwrap();
        let ast = pred(
            (0xEFF0u64 << 48) | (0x70u64 << 20) | (255u64 << 8),
            0,
            false,
        );
        let vs_out = lower_maxwell(&vs_hdr, &pack_bundles(&[ast, exit_pt()]), &cfg).unwrap();
        assert_eq!(vs_out.program.blocks.len(), 3);
        assert!(
            !vs_out.program.blocks[0]
                .insts
                .iter()
                .any(|n| matches!(n.inst, Inst::StoreAttr { .. }))
        );
        assert!(
            vs_out.program.blocks[1]
                .insts
                .iter()
                .any(|n| matches!(n.inst, Inst::StoreAttr { .. }))
        );

        // Predicated @P0 EXIT in fragment shader places ColorTarget stores inside exit_blk.
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let p_exit = pred((0xE300u64 << 48) | 0x0F, 0, false);
        let fs_out = lower_maxwell(&fs_hdr, &pack_bundles(&[p_exit, exit_pt()]), &cfg).unwrap();
        assert_eq!(fs_out.program.blocks.len(), 3);
        assert!(
            !fs_out.program.blocks[0]
                .insts
                .iter()
                .any(|n| matches!(n.inst, Inst::StoreAttr { .. }))
        );
        assert!(
            fs_out.program.blocks[1]
                .insts
                .iter()
                .any(|n| matches!(n.inst, Inst::StoreAttr { .. }))
        );
        // Partial fragment output mask (0x5 = R and B only) emits ColorTarget(0, 0) and (0, 2).
        let partial_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x5, false)).unwrap();
        let partial_out = lower_maxwell(&partial_hdr, &pack_bundles(&[exit_pt()]), &cfg).unwrap();
        let stored: Vec<AttrId> = partial_out.program.blocks[0]
            .insts
            .iter()
            .filter_map(|n| match n.inst {
                Inst::StoreAttr { attr, .. } => Some(attr),
                _ => None,
            })
            .collect();
        assert_eq!(
            stored,
            vec![AttrId::ColorTarget(0, 0), AttrId::ColorTarget(0, 2)]
        );
    }

    #[test]
    fn unmodeled_bits_fail_closed_and_fsetp_preserves_ordered_vs_unordered() {
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let cfg = TranslateConfig::default();

        // Valid baseline instructions (FMUL, IADD3_reg, LOP, LOP3_reg) must succeed.
        let valid_words = [
            (0x5C68u64 << 48) | PT,                // valid FMUL_reg (scale=0, cc=0)
            (0x5CC0u64 << 48) | PT,                // valid IADD3_reg (shift/half=0)
            (0x5C40u64 << 48) | (7u64 << 48) | PT, // valid LOP_reg (dest_pred=PT)
            (0x5BE0u64 << 48) | (7u64 << 48) | PT, // valid LOP3_reg (dest_pred=PT)
            exit_pt(),
        ];
        assert!(lower_maxwell(&fs_hdr, &pack_bundles(&valid_words), &cfg).is_ok());

        // Use rel=0 (offset 8 -> next 16 + 0 = 16 = exit_pt) on BRA so only flag checks reject it.
        let bad_words: &[u64] = &[
            (0xE240u64 << 48) | PT | (1u64 << 5) | 0x0F, // BRA is_cbuf
            (0xE240u64 << 48) | PT | 0x05,               // BRA flow_test != 0x0F
            (0x5C68u64 << 48) | (1u64 << 47) | PT,       // FMUL CC
            (0x5C68u64 << 48) | (1u64 << 41) | PT,       // FMUL scale != 0
            (0x5CC0u64 << 48) | (1u64 << 37) | PT,       // IADD3_reg shift != 0
            (0x5CC0u64 << 48) | (1u64 << 31) | PT,       // IADD3_reg half_c != 0
            (0x5C40u64 << 48) | (7u64 << 48) | (1u64 << 43) | PT, // LOP X
            (0x5C40u64 << 48) | (7u64 << 48) | (1u64 << 47) | PT, // LOP CC
            (0x5C40u64 << 48) | (2u64 << 48) | PT,       // LOP dest_pred != 7
            (0x5BE0u64 << 48) | (7u64 << 48) | (1u64 << 38) | PT, // LOP3_reg X
            (0x5BE0u64 << 48) | (2u64 << 48) | PT,       // LOP3_reg dest_pred != 7
        ];
        for &w in bad_words {
            assert!(
                matches!(
                    lower_maxwell(&fs_hdr, &pack_bundles(&[w, exit_pt()]), &cfg),
                    Err(ShaderError::UnsupportedFeature { .. })
                ),
                "expected fail-closed for 0x{w:016x}"
            );
        }

        // All 6 ordered (1..=6) and 6 unordered (9..=14) FSETP compare ops.
        let mut fsetp_insns: Vec<u64> = [1u64, 2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14]
            .into_iter()
            .map(|c| (0x5BB0u64 << 48) | (c << 48) | (7u64 << 39) | PT | 0x07)
            .collect();
        fsetp_insns.push(exit_pt());
        let out = lower_maxwell(&fs_hdr, &pack_bundles(&fsetp_insns), &cfg).unwrap();
        let cmps: Vec<(CmpOp, bool)> = out.program.blocks[0]
            .insts
            .iter()
            .filter_map(|n| match n.inst {
                Inst::CmpF32 { op, ordered, .. } => Some((op, ordered)),
                _ => None,
            })
            .collect();
        assert_eq!(
            cmps,
            vec![
                (CmpOp::Lt, true),
                (CmpOp::Eq, true),
                (CmpOp::Le, true),
                (CmpOp::Gt, true),
                (CmpOp::Ne, true),
                (CmpOp::Ge, true),
                (CmpOp::Lt, false),
                (CmpOp::Eq, false),
                (CmpOp::Le, false),
                (CmpOp::Gt, false),
                (CmpOp::Ne, false),
                (CmpOp::Ge, false),
            ]
        );
    }

    #[test]
    fn exit_and_kil_flow_test_semantics() {
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, true)).unwrap();
        let cfg = TranslateConfig::default();

        // EXIT.F (flow_test = 0x00) is a no-op; subsequent MOV32I R0, 1.0 + EXIT.T executes.
        let one_bits = 1.0f32.to_bits();
        let exit_f = (0xE300u64 << 48) | PT;
        let out_ef = lower_maxwell(
            &fs_hdr,
            &pack_bundles(&[exit_f, mov32i(0, one_bits), exit_pt()]),
            &cfg,
        )
        .unwrap();
        assert!(
            out_ef.program.blocks[0]
                .insts
                .iter()
                .any(|n| n.inst == Inst::ConstU32(one_bits))
        );
        assert!(out_ef.program.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                ..
            }
        )));

        // KIL.F (flow_test = 0x00) is a no-op and emits NO Discard.
        let kil_f = (0xE330u64 << 48) | PT;
        let kil_false_out =
            lower_maxwell(&fs_hdr, &pack_bundles(&[kil_f, exit_pt()]), &cfg).unwrap();
        assert!(
            !kil_false_out
                .program
                .blocks
                .iter()
                .any(|b| b.insts.iter().any(|n| n.inst == Inst::Discard))
        );

        // KIL.T (flow_test = 0x0F) emits Discard.
        let kil_t = (0xE330u64 << 48) | PT | 0x0F;
        let kil_true_out =
            lower_maxwell(&fs_hdr, &pack_bundles(&[kil_t, exit_pt()]), &cfg).unwrap();
        assert!(
            kil_true_out
                .program
                .blocks
                .iter()
                .any(|b| b.insts.iter().any(|n| n.inst == Inst::Discard))
        );

        // Unsupported flow_test values on EXIT and KIL fail closed.
        for ft in [0x01u64, 0x0E, 0x10, 0x1F] {
            let bad_exit = (0xE300u64 << 48) | PT | ft;
            assert!(matches!(
                lower_maxwell(&fs_hdr, &pack_bundles(&[bad_exit]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
            let bad_kil = (0xE330u64 << 48) | PT | ft;
            assert!(matches!(
                lower_maxwell(&fs_hdr, &pack_bundles(&[bad_kil, exit_pt()]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn ald_ast_ipa_stage_direction_and_output_read_validation() {
        let cfg = TranslateConfig::default();
        let vs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(
            &[(0, 0xF)],
            0xF,
            &[(0, 0xF)],
        ))
        .unwrap();
        let fs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Perspective; 4])],
            0xF,
            false,
        ))
        .unwrap();

        let ald_pos = (0xEFD8u64 << 48) | (0x70u64 << 20) | PT | (255u64 << 8);
        let ald_gen0 = (0xEFD8u64 << 48) | (0x80u64 << 20) | PT | (255u64 << 8);
        let ald_indexed = (0xEFD8u64 << 48) | (0x80u64 << 20) | PT;
        let ald_patch = ald_gen0 | (1u64 << 31);
        let ald_o = ald_gen0 | (1u64 << 32);
        let ast_pos = (0xEFF0u64 << 48) | (0x70u64 << 20) | PT | (255u64 << 8);
        let ast_gen0 = (0xEFF0u64 << 48) | (0x80u64 << 20) | PT | (255u64 << 8);
        let ipa_gen0 = (0xE000u64 << 48) | (32u64 << 30) | PT | (255u64 << 8);

        // Valid combinations succeed.
        assert!(
            lower_maxwell(
                &vs_hdr,
                &pack_bundles(&[ald_gen0, ast_pos, ast_gen0, exit_pt()]),
                &cfg
            )
            .is_ok()
        );
        assert!(
            lower_maxwell(
                &fs_hdr,
                &pack_bundles(&[ald_pos, ald_gen0, ipa_gen0, exit_pt()]),
                &cfg
            )
            .is_ok()
        );

        // Invalid combinations fail closed.
        for &(hdr, insn) in &[
            (&vs_hdr, ald_pos),     // VS ALD Position (VUID-Position-Position-04319)
            (&vs_hdr, ald_indexed), // VS ALD indexed (index_reg != RZ)
            (&vs_hdr, ald_patch),   // VS ALD patch (bit 31)
            (&vs_hdr, ald_o),       // VS ALD.O (bit 32)
            (&vs_hdr, ipa_gen0),    // VS IPA
            (&fs_hdr, ald_o),       // FS ALD.O (bit 32)
            (&fs_hdr, ast_pos),     // FS AST Position (VUID-Position-Position-04318)
            (&fs_hdr, ast_gen0),    // FS AST Generic
        ] {
            assert!(
                matches!(
                    lower_maxwell(hdr, &pack_bundles(&[insn, exit_pt()]), &cfg),
                    Err(ShaderError::UnsupportedFeature { .. })
                ),
                "expected fail-closed for stage={:?} insn=0x{insn:016x}",
                hdr.stage
            );
        }
    }

    #[test]
    fn fragment_omap_sample_mask_and_depth_emit_expected_attrs() {
        let cfg = TranslateConfig::default();
        // With RT0 mask 0xF (R0..R3), sample_mask reads R4 and depth reads R5.
        let code = pack_bundles(&[
            mov32i(4, 0x0000_0001),
            mov32i(5, 0.25_f32.to_bits()),
            exit_pt(),
        ]);
        for (bits, expect_mask, expect_depth) in [
            (0x01u32, true, false),
            (0x02u32, false, true),
            (0x03u32, true, true),
        ] {
            let mut raw = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
            raw[76..80].copy_from_slice(&bits.to_le_bytes());
            let hdr = MaxwellHeader::parse(&raw).unwrap();
            let out = lower_maxwell(&hdr, &code, &cfg).unwrap();
            let mut mask_val = None;
            let mut depth_val = None;
            for node in &out.program.blocks[0].insts {
                match node.inst {
                    Inst::StoreAttr {
                        attr: AttrId::SampleMask,
                        value,
                    } => mask_val = Some(value),
                    Inst::StoreAttr {
                        attr: AttrId::FragDepth,
                        value,
                    } => depth_val = Some(value),
                    _ => {}
                }
            }
            assert_eq!(mask_val.is_some(), expect_mask);
            assert_eq!(depth_val.is_some(), expect_depth);
            if let Some(v) = mask_val {
                assert_eq!(
                    out.program.get_inst(v).map(|n| &n.inst),
                    Some(&Inst::ConstU32(1))
                );
            }
            if let Some(v) = depth_val {
                let Some(Inst::BitcastU32ToF32(inner)) = out.program.get_inst(v).map(|n| &n.inst)
                else {
                    panic!("expected BitcastU32ToF32 for FragDepth");
                };
                assert_eq!(
                    out.program.get_inst(*inner).map(|n| &n.inst),
                    Some(&Inst::ConstU32(0.25_f32.to_bits()))
                );
            }
        }
        // With no active color targets (RT0 mask = 0), sample_mask reads R0 and depth reads R1.
        let no_rt_code = pack_bundles(&[
            mov32i(0, 0x0000_0003),
            mov32i(1, 0.75_f32.to_bits()),
            exit_pt(),
        ]);
        let mut raw_no_rt = MaxwellHeader::synthetic_fragment(&[], 0x0, false);
        raw_no_rt[76..80].copy_from_slice(&0x03u32.to_le_bytes());
        let hdr_no_rt = MaxwellHeader::parse(&raw_no_rt).unwrap();
        let out_no_rt = lower_maxwell(&hdr_no_rt, &no_rt_code, &cfg).unwrap();
        let mut saw_mask = false;
        let mut saw_depth = false;
        for node in &out_no_rt.program.blocks[0].insts {
            if let Inst::StoreAttr {
                attr: AttrId::SampleMask,
                value,
            } = node.inst
            {
                assert_eq!(
                    out_no_rt.program.get_inst(value).map(|n| &n.inst),
                    Some(&Inst::ConstU32(3))
                );
                saw_mask = true;
            }
            if let Inst::StoreAttr {
                attr: AttrId::FragDepth,
                value,
            } = node.inst
            {
                let Some(Inst::BitcastU32ToF32(inner)) =
                    out_no_rt.program.get_inst(value).map(|n| &n.inst)
                else {
                    panic!("expected BitcastU32ToF32 for FragDepth");
                };
                assert_eq!(
                    out_no_rt.program.get_inst(*inner).map(|n| &n.inst),
                    Some(&Inst::ConstU32(0.75_f32.to_bits()))
                );
                saw_depth = true;
            }
        }
        assert!(saw_mask && saw_depth);
    }

    #[test]
    fn fragment_generic_imap_propagation_and_unused_rejection() {
        let cfg = TranslateConfig::default();
        let fs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[
                (0, [PixelImap::Constant; 4]),
                (1, [PixelImap::ScreenLinear; 4]),
                (2, [PixelImap::Perspective; 4]),
                (
                    3,
                    [
                        PixelImap::Constant,
                        PixelImap::Perspective,
                        PixelImap::Unused,
                        PixelImap::Unused,
                    ],
                ),
            ],
            0xF,
            false,
        ))
        .unwrap();

        let ipa = |dst: u8, word: u8| {
            (0xE000u64 << 48) | (u64::from(word) << 30) | PT | (255u64 << 8) | u64::from(dst)
        };
        let ald = |dst: u8, off: u16| {
            (0xEFD8u64 << 48) | (u64::from(off) << 20) | PT | (255u64 << 8) | u64::from(dst)
        };

        // Valid mixed modes across distinct slots (0=Constant, 1=ScreenLinear, 2=Perspective) + same mode on 2 comps of slot 0.
        let out = lower_maxwell(
            &fs_hdr,
            &pack_bundles(&[
                ipa(0, 32),   // Generic(0, 0) Constant
                ipa(1, 33),   // Generic(0, 1) Constant (matches)
                ipa(2, 36),   // Generic(1, 0) ScreenLinear
                ald(3, 0xA0), // Generic(2, 0) Perspective via ALD
                exit_pt(),
            ]),
            &cfg,
        )
        .unwrap();
        assert_eq!(
            out.program.resources.input_generic_imap.get(&0),
            Some(&PixelImap::Constant)
        );
        assert_eq!(
            out.program.resources.input_generic_imap.get(&1),
            Some(&PixelImap::ScreenLinear)
        );
        assert_eq!(
            out.program.resources.input_generic_imap.get(&2),
            Some(&PixelImap::Perspective)
        );

        // Reading Unused slot (slot 4) via IPA or ALD fails closed.
        assert!(matches!(
            lower_maxwell(&fs_hdr, &pack_bundles(&[ipa(0, 48), exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_maxwell(&fs_hdr, &pack_bundles(&[ald(0, 0xC0), exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // Mixed modes within the same generic slot (slot 3: comp 0 Constant, comp 1 Perspective) fails closed.
        assert!(matches!(
            lower_maxwell(
                &fs_hdr,
                &pack_bundles(&[ipa(0, 44), ipa(1, 45), exit_pt()]),
                &cfg,
            ),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn fp_rounding_ftz_fmz_cc_fail_closed() {
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let cfg = TranslateConfig::default();

        // Valid baselines (all rounding/ftz/fmz/scale/cc bits 0).
        let fadd_base = (0x5C58u64 << 48) | PT;
        let fmul_base = (0x5C68u64 << 48) | PT;
        let ffma_base = (0x5980u64 << 48) | PT;
        assert!(
            lower_maxwell(
                &fs_hdr,
                &pack_bundles(&[fadd_base, fmul_base, ffma_base, exit_pt()]),
                &cfg,
            )
            .is_ok()
        );

        let bad_fp_words: &[u64] = &[
            fadd_base | (1u64 << 39),                // FADD fp_rounding = 1
            fadd_base | (2u64 << 39),                // FADD fp_rounding = 2
            fadd_base | (1u64 << 47),                // FADD cc = 1
            fmul_base | (1u64 << 39),                // FMUL fp_rounding = 1
            fmul_base | (2u64 << 39),                // FMUL fp_rounding = 2
            fmul_base | (1u64 << 41),                // FMUL scale = 1 without FTZ
            fmul_base | (7u64 << 41) | (1u64 << 44), // FMUL invalid scale = 7
            fmul_base | (3u64 << 44),                // FMUL invalid fmz = 3
            fmul_base | (1u64 << 47),                // FMUL cc = 1
            ffma_base | (1u64 << 47),                // FFMA cc = 1
            ffma_base | (1u64 << 51),                // FFMA fp_rounding = 1
            ffma_base | (2u64 << 51),                // FFMA fp_rounding = 2
            ffma_base | (3u64 << 53),                // FFMA invalid fmz_mode = 3
        ];
        for &w in bad_fp_words {
            assert!(
                matches!(
                    lower_maxwell(&fs_hdr, &pack_bundles(&[w, exit_pt()]), &cfg),
                    Err(ShaderError::UnsupportedFeature { .. })
                ),
                "expected fail-closed for FP modifier word 0x{w:016x}"
            );
        }
    }

    #[test]
    fn ipa_idx_flag_and_sat_semantics() {
        let fs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(
            &[(0, [PixelImap::Constant; 4])],
            0xF,
            false,
        ))
        .unwrap();
        let cfg = TranslateConfig::default();
        // IPA R0, a[0x80], R1 (idx_flag = 0, index_reg = R1) -> Ok, no saturate.
        let ipa_base = (0xE040u64 << 48) | (32u64 << 30) | PT;
        let p_no_idx = lower_maxwell(
            &fs_hdr,
            &pack_bundles(&[ipa_base | (1u64 << 8), exit_pt()]),
            &cfg,
        )
        .unwrap();
        assert!(
            !p_no_idx
                .program
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.inst, Inst::Select { .. }))
        );
        // IPA with idx_flag = 1 and index_reg = RZ -> Ok.
        assert!(
            lower_maxwell(
                &fs_hdr,
                &pack_bundles(&[ipa_base | (1u64 << 38) | (255u64 << 8), exit_pt()]),
                &cfg,
            )
            .is_ok()
        );
        // IPA with idx_flag = 1 and index_reg = R1 -> Err(UnsupportedFeature).
        assert!(matches!(
            lower_maxwell(
                &fs_hdr,
                &pack_bundles(&[ipa_base | (1u64 << 38) | (1u64 << 8), exit_pt()]),
                &cfg,
            ),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        // IPA with sat (bit 51 = 1) -> emits apply_fp_sat Select clamp.
        let p_sat = lower_maxwell(
            &fs_hdr,
            &pack_bundles(&[ipa_base | (1u64 << 51), exit_pt()]),
            &cfg,
        )
        .unwrap();
        assert!(
            p_sat
                .program
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.inst, Inst::Select { .. }))
        );
    }

    #[test]
    fn unreachable_dead_bra_pad_after_terminators_is_ignored_while_reachable_fails_closed() {
        let vs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0xF, &[])).unwrap();
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let cfg = TranslateConfig::default();

        let enc_bra = |rel_bytes: i32, p_idx: u8, neg: bool| -> u64 {
            let off24 = u64::from(rel_bytes.cast_unsigned() & 0x00FF_FFFF);
            pred((0xE240u64 << 48) | (off24 << 20) | 0x0F, p_idx, neg)
        };
        let bra_self = enc_bra(-8, 7, false); // BRA . (offset = -8)
        let kil_pt = (0xE330u64 << 48) | PT | 0x0F;
        let exit_p0 = pred((0xE300u64 << 48) | 0x0F, 0, false);
        let exit_non_t = (0xE300u64 << 48) | PT | 0x01; // flow_test != 0x0F (T)
        let nop = (0x50B0u64 << 48) | PT;

        // 1. Unconditional EXIT followed by unreachable BRA . in same bundle and next bundle -> fast path.
        let same_bundle = pack_bundles(&[nop, exit_pt(), bra_self]);
        assert_eq!(
            lower_maxwell(&vs_hdr, &same_bundle, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );
        let next_bundle = pack_bundles(&[nop, nop, exit_pt(), bra_self, nop, nop]);
        assert_eq!(
            lower_maxwell(&vs_hdr, &next_bundle, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 2. Forward @P0 BRA target (0x08 -> 0x28: rel = +24), EXIT, dead BRA . pad, target: EXIT -> fast path.
        let cond_bra_with_pad = pack_bundles(&[
            enc_bra(24, 0, false), // 0x08 -> 0x28
            exit_pt(),             // 0x10
            bra_self,              // 0x18 (unreachable pad)
            exit_pt(),             // 0x28 (target)
        ]);
        assert_eq!(
            lower_maxwell(&vs_hdr, &cond_bra_with_pad, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 2b. Unconditional BRA target (0x08 -> 0x28), dead BRA . pad, target: EXIT -> fast path.
        let uncond_bra_with_pad = pack_bundles(&[
            enc_bra(24, 7, false), // 0x08 -> 0x28 (unconditional)
            bra_self,              // 0x10 (unreachable pad)
            nop,                   // 0x18
            exit_pt(),             // 0x28 (target)
        ]);
        assert_eq!(
            lower_maxwell(&vs_hdr, &uncond_bra_with_pad, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 3a. Reachable backward BRA . before EXIT -> lowers via general CFG path (non-empty locals).
        let reachable_loop = pack_bundles(&[nop, bra_self, exit_pt()]);
        assert_ne!(
            lower_maxwell(&vs_hdr, &reachable_loop, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 3b. Reachable backward BRA . at a forward BRA target after unconditional EXIT -> general CFG.
        let reachable_at_target = pack_bundles(&[
            enc_bra(24, 0, false), // 0x08 -> 0x28
            exit_pt(),             // 0x10
            bra_self,              // 0x18 (unreachable pad)
            bra_self,              // 0x28 (reachable target!)
        ]);
        assert_ne!(
            lower_maxwell(&vs_hdr, &reachable_at_target, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 3c. Conditional @P0 BRA does NOT terminate fallthrough: backward BRA . -> general CFG.
        let cond_bra_fallthrough_loop = pack_bundles(&[
            enc_bra(24, 0, false), // 0x08 -> 0x28 (conditional)
            bra_self,              // 0x10 (reachable fallthrough!)
            nop,                   // 0x18
            exit_pt(),             // 0x28
        ]);
        assert_ne!(
            lower_maxwell(&vs_hdr, &cond_bra_fallthrough_loop, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 4. Predicated @P0 EXIT does NOT terminate fallthrough: following BRA . -> general CFG.
        let pred_exit_then_bra = pack_bundles(&[exit_p0, bra_self, exit_pt()]);
        assert_ne!(
            lower_maxwell(&vs_hdr, &pred_exit_then_bra, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 5a. Unconditional KIL (Fragment stage) followed by unreachable BRA . -> fast path.
        let kil_then_pad = pack_bundles(&[kil_pt, bra_self, nop]);
        assert_eq!(
            lower_maxwell(&fs_hdr, &kil_then_pad, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );

        // 5b. Non-T flow_test EXIT followed by BRA . -> Err (fails closed on non-T EXIT).
        let non_t_exit_then_bra = pack_bundles(&[exit_non_t, bra_self, exit_pt()]);
        assert!(matches!(
            lower_maxwell(&vs_hdr, &non_t_exit_then_bra, &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn b1_shared_bindless_memo_and_budget_is_linear_and_rejects_divergent_select() {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let ldc_r4_c0_10 =
            (0xEF90u64 << 48) | (4u64 << 48) | (0x10u64 << 20) | PT | (255u64 << 8) | 4;
        let ldc_r5_c0_14 =
            (0xEF90u64 << 48) | (4u64 << 48) | (0x14u64 << 20) | PT | (255u64 << 8) | 5;
        let sel_r4_r4_r4 = (0x5CA0u64 << 48) | (4u64 << 20) | PT | (4u64 << 8) | 4;
        let sel_r4_r4_r5 = (0x5CA0u64 << 48) | (5u64 << 20) | PT | (4u64 << 8) | 4;
        let tex_b_r0_r2_r4 = (0xDE80u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | (4u64 << 20)
            | PT
            | (2u64 << 8);

        let n = 1024usize;
        let mut insns = Vec::with_capacity(2 * n + 2);
        insns.push(ldc_r4_c0_10);
        insns.extend(std::iter::repeat_n(sel_r4_r4_r4, n));
        insns.extend(std::iter::repeat_n(tex_b_r0_r2_r4, n));
        insns.push(exit_pt());
        let code = pack_bundles(&insns);

        let cfg = TranslateConfig::default();
        let lowered = lower_maxwell(&hdr, &code, &cfg).unwrap();
        // Shared memo visits each Select + LDC at most once (1025 total, well below 8 * N).
        assert!(
            lowered.bindless_trace_visits <= 8 * 1024,
            "expected O(N) visits, got {}",
            lowered.bindless_trace_visits
        );
        assert!(lowered.bindless_trace_visits > 1000);

        let translated = crate::translate_maxwell_parts(&hdr, &code, &cfg).unwrap();
        assert_eq!(translated.stats.watchdog_alerts.len(), 0);

        // Divergent Select origins (c[0][0x10] vs c[0][0x14]) MUST still fail closed.
        let bad_code = pack_bundles(&[
            ldc_r4_c0_10,
            ldc_r5_c0_14,
            sel_r4_r4_r5,
            tex_b_r0_r2_r4,
            exit_pt(),
        ]);
        assert!(matches!(
            lower_maxwell(&hdr, &bad_code, &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn b1_release_timing_probe_n1024_and_n1536() {
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let ldc_r4_c0_10 =
            (0xEF90u64 << 48) | (4u64 << 48) | (0x10u64 << 20) | PT | (255u64 << 8) | 4;
        let sel_r4_r4_r4 = (0x5CA0u64 << 48) | (4u64 << 20) | PT | (4u64 << 8) | 4;
        let tex_b_r0_r2_r4 = (0xDE80u64 << 48)
            | (7u64 << 51)
            | (0xFu64 << 31)
            | (2u64 << 28)
            | (4u64 << 20)
            | PT
            | (2u64 << 8);
        let cfg = TranslateConfig::default();
        for n in [1024usize, 1536usize] {
            let mut insns = Vec::with_capacity(2 * n + 2);
            insns.push(ldc_r4_c0_10);
            insns.extend(std::iter::repeat_n(sel_r4_r4_r4, n));
            insns.extend(std::iter::repeat_n(tex_b_r0_r2_r4, n));
            insns.push(exit_pt());
            let code = pack_bundles(&insns);
            let t0 = std::time::Instant::now();
            let res = crate::translate_maxwell_parts(&hdr, &code, &cfg).unwrap();
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let lowered = lower_maxwell(&hdr, &code, &cfg).unwrap();
            eprintln!(
                "[B1_BENCH] N={n} elapsed_ms={elapsed_ms:.3} ir_nodes={} visits={} watchdogs={}",
                lowered.program.node_count(),
                lowered.bindless_trace_visits,
                res.stats.watchdog_alerts.len(),
            );
            assert_eq!(res.stats.watchdog_alerts.len(), 0);
        }
    }

    #[test]
    fn dynamic_ldc_b32_b64_sign_extension_and_fail_closed() {
        use crate::ir::DYNAMIC_CBUF_MAX_BYTE_OFFSET;
        use crate::ir::pass::collect_resources;
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x000F, false)).unwrap();
        let cfg = TranslateConfig::default();

        // LDC.32 R4, c[2][R4 + 0x10] (exact amberlith pattern with bank=2, imm=0x10).
        let ldc_b32 = (0xEF90u64 << 48)
            | (4u64 << 48)
            | (2u64 << 36)
            | (0x10u64 << 20)
            | (7u64 << 16)
            | (4u64 << 8)
            | 4;
        let mut p1 = lower_maxwell(&fs_hdr, &pack_bundles(&[ldc_b32, exit_pt()]), &cfg)
            .unwrap()
            .program;
        collect_resources(&mut p1, &mut IrPassBudget::new(256)).unwrap();
        assert_eq!(p1.resources.dynamic_cbuf_mask, 1u32 << 2);
        assert_eq!(
            p1.resources.cbufs[0].max_byte_offset,
            DYNAMIC_CBUF_MAX_BYTE_OFFSET
        );
        assert!(
            p1.blocks[0]
                .insts
                .iter()
                .any(|n| matches!(n.inst, Inst::LoadCbufDynamic { binding: 2, .. }))
        );
        assert!(
            p1.blocks[0]
                .insts
                .iter()
                .any(|n| n.inst == Inst::ConstU32(0x10))
        );

        // LDC.32 R4, c[0][R4 + 0] (imm=0 skips IAdd) and negative imm 0xFFF0 (-16) sign-extends to 0xFFFF_FFF0.
        let ldc_zero = (0xEF90u64 << 48) | (4u64 << 48) | (7u64 << 16) | (4u64 << 8) | 4;
        let p0 = lower_maxwell(&fs_hdr, &pack_bundles(&[ldc_zero, exit_pt()]), &cfg)
            .unwrap()
            .program;
        assert!(
            !p0.blocks[0]
                .insts
                .iter()
                .any(|n| matches!(n.inst, Inst::IAdd(_, _)))
        );

        let ldc_neg =
            (0xEF90u64 << 48) | (4u64 << 48) | (0xFFF0u64 << 20) | (7u64 << 16) | (4u64 << 8) | 4;
        let pn = lower_maxwell(&fs_hdr, &pack_bundles(&[ldc_neg, exit_pt()]), &cfg)
            .unwrap()
            .program;
        assert!(
            pn.blocks[0]
                .insts
                .iter()
                .any(|n| n.inst == Inst::ConstU32(0xFFFF_FFF0))
        );

        // LDC.64 R2, c[0][R4 + 0x10] emits two LoadCbufDynamic (addr and addr + 4).
        let ldc_b64 =
            (0xEF90u64 << 48) | (5u64 << 48) | (0x10u64 << 20) | (7u64 << 16) | (4u64 << 8) | 2;
        let p64 = lower_maxwell(&fs_hdr, &pack_bundles(&[ldc_b64, exit_pt()]), &cfg)
            .unwrap()
            .program;
        assert_eq!(
            p64.blocks[0]
                .insts
                .iter()
                .filter(|n| matches!(n.inst, Inst::LoadCbufDynamic { binding: 0, .. }))
                .count(),
            2
        );
        assert!(
            p64.blocks[0]
                .insts
                .iter()
                .any(|n| n.inst == Inst::ConstU32(4))
        );

        // Fail-closed: non-default mode (IS=1), unaligned B64 dest (R1), sub-32-bit size (2), OOB bank (18).
        for bad in [
            ldc_b32 | (1u64 << 44),
            (ldc_b64 & !0xFF) | 1,
            (ldc_b32 & !(7u64 << 48)) | (2u64 << 48),
            (ldc_b32 & !(0x1Fu64 << 36)) | (18u64 << 36),
        ] {
            assert!(matches!(
                lower_maxwell(&fs_hdr, &pack_bundles(&[bad, exit_pt()]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }

    #[test]
    fn lowers_point_size_and_point_coord_and_rejects_invalid_stages() {
        let vs_hdr = MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0xF, &[])).unwrap();
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();
        let cfg = TranslateConfig::default();

        // AST.32 [0x6C], R0 in Vertex -> StoreAttr(PointSize)
        let ast_point_size = (0xEFF0u64 << 48) | (0x6Cu64 << 20) | PT | (255u64 << 8);
        let vs_out = lower_maxwell(
            &vs_hdr,
            &pack_bundles(&[mov32i(0, 4.0_f32.to_bits()), ast_point_size, exit_pt()]),
            &cfg,
        )
        .unwrap();
        assert!(vs_out.program.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::StoreAttr {
                attr: AttrId::PointSize,
                ..
            }
        )));

        // IPA.32 R0, a[0x2E0] (word 0xB8) and a[0x2E4] (word 0xB9) in Fragment -> PointCoord(0/1)
        let ipa_coord_s = (0xE000u64 << 48) | (0xB8u64 << 30) | PT | (255u64 << 8);
        let ipa_coord_t = (0xE000u64 << 48) | (0xB9u64 << 30) | PT | (255u64 << 8) | 1;
        let fs_out = lower_maxwell(
            &fs_hdr,
            &pack_bundles(&[ipa_coord_s, ipa_coord_t, exit_pt()]),
            &cfg,
        )
        .unwrap();
        assert!(fs_out.program.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::LoadAttr {
                attr: AttrId::PointCoord(0)
            }
        )));
        assert!(fs_out.program.blocks[0].insts.iter().any(|n| matches!(
            n.inst,
            Inst::LoadAttr {
                attr: AttrId::PointCoord(1)
            }
        )));

        // Stage-direction rejections: ALD PointSize, ALD PointCoord in VS, AST PointCoord in VS, IPA PointSize in FS.
        let ald_point_size = (0xEFD8u64 << 48) | (0x6Cu64 << 20) | PT | (255u64 << 8);
        let ald_point_coord = (0xEFD8u64 << 48) | (0x2E0u64 << 20) | PT | (255u64 << 8);
        let ast_point_coord = (0xEFF0u64 << 48) | (0x2E0u64 << 20) | PT | (255u64 << 8);
        let ipa_point_size = (0xE000u64 << 48) | (0x1Bu64 << 30) | PT | (255u64 << 8);
        assert!(matches!(
            lower_maxwell(&vs_hdr, &pack_bundles(&[ald_point_size, exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_maxwell(&fs_hdr, &pack_bundles(&[ald_point_size, exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_maxwell(&vs_hdr, &pack_bundles(&[ald_point_coord, exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_maxwell(&vs_hdr, &pack_bundles(&[ast_point_coord, exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        assert!(matches!(
            lower_maxwell(&fs_hdr, &pack_bundles(&[ipa_point_size, exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn lower_global_mem_atomics_and_extended_texs_fail_closed() {
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
                .unwrap();
        let cfg = TranslateConfig::default();

        // LDG, STG (valid + invalid size 7), ATOM, ATOM.CAS, and exact amberlith stencil RED opcodes fail closed.
        let ldg = (0xEED4u64 << 48) | PT | (2u64 << 8) | 1;
        let stg_ok = (0xEEDCu64 << 48) | PT | (2u64 << 8) | 1;
        let stg_bad_sz = (0xEEDFu64 << 48) | PT | (2u64 << 8) | 1;
        let atom = (0xED00u64 << 48) | PT | (2u64 << 8) | 1;
        let atom_cas = (0xEEF0u64 << 48) | PT | (2u64 << 8) | 1;
        let red_stencil_0 = 0xebf9_0000_0007_0002u64;
        let red_stencil_4 = 0xebf9_0000_4007_0002u64;

        for word in [ldg, stg_ok, atom, atom_cas, red_stencil_0, red_stencil_4] {
            assert!(
                matches!(
                    lower_maxwell(&fs_hdr, &pack_bundles(&[word, exit_pt()]), &cfg),
                    Err(ShaderError::UnsupportedFeature { .. })
                ),
                "word 0x{word:016x} must fail closed with UnsupportedFeature"
            );
        }
        assert!(matches!(
            lower_maxwell(&fs_hdr, &pack_bundles(&[stg_bad_sz, exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature {
                detail: "invalid STG store size encoding",
                ..
            })
        ));

        // Extended TEXS modes (2D.LZ, 2D.DC, 3D, CUBE, F16) fail closed with UnsupportedFeature.
        for bad_texs in [
            (0xD800u64 << 48) | (2u64 << 53) | (255u64 << 28) | PT, // 2D.LZ
            (0xD800u64 << 48) | (4u64 << 53) | (255u64 << 28) | PT, // 2D.DC
            (0xD800u64 << 48) | (10u64 << 53) | (255u64 << 28) | PT, // 3D
            (0xD800u64 << 48) | (12u64 << 53) | (255u64 << 28) | PT, // CUBE
            (0xD000u64 << 48) | (1u64 << 53) | (255u64 << 28) | PT, // F16 2D
        ] {
            assert!(matches!(
                lower_maxwell(&fs_hdr, &pack_bundles(&[bad_texs, exit_pt()]), &cfg),
                Err(ShaderError::UnsupportedFeature { .. })
            ));
        }
    }
}
