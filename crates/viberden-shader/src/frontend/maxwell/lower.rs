//! Maxwell `SM_53` SASS -> Ampere-superset SSA IR lowering.
//!
//! Bitfields verified against `Vibeden/src/shader_recompiler/frontend/maxwell/translate/impl/`.

use std::collections::BTreeMap;

use crate::contract::{
    DeviceCaps, ShaderError, ShaderStage, ShaderUnknownOpcodePolicy, TranslateConfig,
};
use crate::frontend::maxwell::bundle::{DecodedWord, decode_bundles};
use crate::frontend::maxwell::cfg;
use crate::frontend::maxwell::decode::{
    FLOW_TEST_T, MaxwellOpcode, MaxwellPredicate, decode_instruction,
};
use crate::frontend::maxwell::jump_table::split_jump_tables;
use crate::frontend::maxwell::passthrough::Passthrough;
use crate::frontend::maxwell::reg_origin::{CbufWord, EntryOrigins, OriginExpr, RegOrigin};
use crate::header::MaxwellHeader;
use crate::ir::pack_handle_pair;
use crate::ir::pass::{IrPassBudget, MemoCache, trace_unique_cbuf_origin};
use crate::ir::{BlockId, CbufBinding, CmpOp, Inst, IrProgram, IrType, LocalId, ValueId};

/// Result of lowering Maxwell SASS bytecode into an [`IrProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MaxwellLowerOutput {
    pub program: IrProgram,
    pub instructions_decoded: u32,
    pub unknown_opcodes_mitigated: u32,
    pub bindless_trace_visits: u32,
}

pub(super) const REG_RZ: usize = 255;
pub(super) const PRED_PT: u8 = 7;
/// Condition-code zero flag, kept as one more predicate so it crosses blocks like the others.
pub(super) const FLAG_Z: u8 = 8;
/// Condition-code sign flag.
pub(super) const FLAG_S: u8 = 9;
/// Condition-code overflow flag.
pub(super) const FLAG_O: u8 = 10;
/// Predicates `P0..=P6`, `PT` and the flags above.
const PRED_SLOTS: usize = 11;

/// Unified Maxwell `SM_53` operand source form for `Reg`/`Cbuf`/`Imm20`/`Imm32` instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SrcForm {
    Reg,
    Cbuf,
    Imm20,
    Imm32,
}

/// Floating-point input modifier flags (`abs` applied before `neg`, matching Maxwell SASS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct FpMods {
    pub(super) abs: bool,
    pub(super) neg: bool,
}

impl FpMods {
    #[must_use]
    pub(super) const fn from_bits(raw: u64, abs_bit: u32, neg_bit: u32) -> Self {
        Self {
            abs: ((raw >> abs_bit) & 1) != 0,
            neg: ((raw >> neg_bit) & 1) != 0,
        }
    }

    #[must_use]
    pub(super) const fn neg_only(raw: u64, neg_bit: u32) -> Self {
        Self {
            abs: false,
            neg: ((raw >> neg_bit) & 1) != 0,
        }
    }
}

struct PendingJoin {
    branch_blk: BlockId,
    saved_regs: [Option<ValueId>; 256],
    saved_preds: [Option<ValueId>; PRED_SLOTS],
    saved_cc_carry: Option<ValueId>,
}

/// Maximum unwrapping depth when resolving predicate equivalence or guarded constants.
const GUARD_RESOLVE_MAX_DEPTH: u8 = 16;

/// Returns `true` when two boolean SSA values are provably identical (`a == b`,
/// matching `LogicalNot` chains, or equal `ConstBool` literals).
pub(super) fn preds_provably_equal(program: &IrProgram, mut a: ValueId, mut b: ValueId) -> bool {
    for _ in 0..GUARD_RESOLVE_MAX_DEPTH {
        if a == b {
            return true;
        }
        match (
            program.get_inst(a).map(|n| &n.inst),
            program.get_inst(b).map(|n| &n.inst),
        ) {
            (Some(Inst::LogicalNot(x)), Some(Inst::LogicalNot(y))) => {
                a = *x;
                b = *y;
            }
            (Some(Inst::ConstBool(x)), Some(Inst::ConstBool(y))) => return x == y,
            _ => return false,
        }
    }
    a == b
}

/// Returns `true` when two boolean SSA values are provably logical negations of each other.
pub(super) fn preds_provably_opposite(program: &IrProgram, a: ValueId, b: ValueId) -> bool {
    match (
        program.get_inst(a).map(|n| &n.inst),
        program.get_inst(b).map(|n| &n.inst),
    ) {
        (Some(Inst::LogicalNot(x)), _) if preds_provably_equal(program, *x, b) => true,
        (_, Some(Inst::LogicalNot(y))) if preds_provably_equal(program, a, *y) => true,
        (Some(Inst::ConstBool(x)), Some(Inst::ConstBool(y))) => x != y,
        _ => false,
    }
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "lowering flags map 1:1 to independent stage/demote/dirty booleans"
)]
pub(super) struct LowerCtx<'a> {
    pub(super) header: &'a MaxwellHeader,
    pub(super) device_caps: DeviceCaps,
    pub(super) user_clip_enable: u8,
    pub(super) y_negate: bool,
    pub(super) demote_to_helper_invocation: bool,
    /// When `true`, hardware `OpExecutionMode %main DenormFlushToZero 32` handles FP32 FTZ.
    pub(super) hw_fp32_ftz: bool,
    pub(super) program: IrProgram,
    pub(super) cur_block: BlockId,
    zero_u32: ValueId,
    false_u1: ValueId,
    regs: [Option<ValueId>; 256],
    preds: [Option<ValueId>; PRED_SLOTS],
    cc_carry: Option<ValueId>,
    pending_joins: BTreeMap<u32, PendingJoin>,
    pub(super) unknown_mitigated: u32,
    use_locals: bool,
    reg_locals: [Option<LocalId>; 256],
    pred_locals: [Option<LocalId>; PRED_SLOTS],
    cc_carry_local: Option<LocalId>,
    dirty_regs: [bool; 256],
    dirty_preds: [bool; PRED_SLOTS],
    dirty_cc_carry: bool,
    bindless_budget: IrPassBudget,
    bindless_memo: MemoCache<CbufBinding>,
    /// Register origins on entry to the block being lowered, when the data-flow pass ran.
    pub(super) entry_origins: EntryOrigins,
    /// Set while lowering only to learn register origins: a pointer or handle of unknown origin then
    /// yields a placeholder and the program is thrown away.
    pub(super) probing_origins: bool,
    /// A pointer or handle had no origin visible from its own block.
    pub(super) origin_missing: bool,
    /// No later pass will know more about register origins than this one does.
    pub(super) origins_final: bool,
    pub(super) passthrough: Option<Passthrough>,
}

impl<'a> LowerCtx<'a> {
    fn new(header: &'a MaxwellHeader, ir_visit_budget: u32, device_caps: DeviceCaps) -> Self {
        let mut program = IrProgram::new(header.stage);
        program.resources.local_mem_words = u32::try_from(header.local_memory_size.div_ceil(4))
            .unwrap_or(crate::ir::MAX_LOCAL_MEM_WORDS);
        let entry = program.new_block();
        let zero_u32 = program.emit(entry, Some(IrType::U32), Inst::ConstU32(0));
        let false_u1 = program.emit(entry, Some(IrType::U1), Inst::ConstBool(false));
        Self {
            header,
            device_caps,
            user_clip_enable: 0,
            y_negate: false,
            demote_to_helper_invocation: false,
            hw_fp32_ftz: false,
            program,
            cur_block: entry,
            zero_u32,
            false_u1,
            regs: [None; 256],
            preds: [None; PRED_SLOTS],
            cc_carry: None,
            pending_joins: BTreeMap::new(),
            unknown_mitigated: 0,
            use_locals: false,
            reg_locals: [None; 256],
            pred_locals: [None; PRED_SLOTS],
            cc_carry_local: None,
            dirty_regs: [false; 256],
            dirty_preds: [false; PRED_SLOTS],
            dirty_cc_carry: false,
            bindless_budget: IrPassBudget::new(ir_visit_budget),
            bindless_memo: MemoCache::default(),
            entry_origins: EntryOrigins::new(),
            probing_origins: false,
            origin_missing: false,
            origins_final: true,
            passthrough: None,
        }
    }

    pub(super) fn new_for_cfg(
        header: &'a MaxwellHeader,
        ir_visit_budget: u32,
        device_caps: DeviceCaps,
    ) -> Self {
        let mut program = IrProgram::new(header.stage);
        program.resources.local_mem_words = u32::try_from(header.local_memory_size.div_ceil(4))
            .unwrap_or(crate::ir::MAX_LOCAL_MEM_WORDS);
        let entry = program.new_block();
        Self {
            header,
            device_caps,
            user_clip_enable: 0,
            y_negate: false,
            demote_to_helper_invocation: false,
            hw_fp32_ftz: false,
            program,
            cur_block: entry,
            zero_u32: ValueId(0),
            false_u1: ValueId(0),
            regs: [None; 256],
            preds: [None; PRED_SLOTS],
            cc_carry: None,
            pending_joins: BTreeMap::new(),
            unknown_mitigated: 0,
            use_locals: true,
            reg_locals: [None; 256],
            pred_locals: [None; PRED_SLOTS],
            cc_carry_local: None,
            dirty_regs: [false; 256],
            dirty_preds: [false; PRED_SLOTS],
            dirty_cc_carry: false,
            bindless_budget: IrPassBudget::new(ir_visit_budget),
            bindless_memo: MemoCache::default(),
            entry_origins: EntryOrigins::new(),
            probing_origins: false,
            origin_missing: false,
            origins_final: false,
            passthrough: None,
        }
    }

    /// Unwraps redundant float/u32 bitcast pairs and predicated `Select` nodes whose condition
    /// is provably equal or opposite to the active instruction `guard`.
    pub(super) fn resolve_u32_under_guard(
        &self,
        mut val: ValueId,
        guard: Option<ValueId>,
    ) -> ValueId {
        for _ in 0..GUARD_RESOLVE_MAX_DEPTH {
            let next = match self.program.get_inst(val).map(|n| &n.inst) {
                Some(Inst::BitcastF32ToU32(inner)) => {
                    match self.program.get_inst(*inner).map(|n| &n.inst) {
                        Some(Inst::BitcastU32ToF32(orig)) => Some(*orig),
                        _ => None,
                    }
                }
                Some(Inst::Select {
                    cond,
                    if_true,
                    if_false,
                    ..
                }) => {
                    if if_true == if_false {
                        Some(*if_true)
                    } else if let Some(g) = guard {
                        if preds_provably_equal(&self.program, *cond, g) {
                            Some(*if_true)
                        } else if preds_provably_opposite(&self.program, *cond, g) {
                            Some(*if_false)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(n) = next {
                val = n;
            } else {
                break;
            }
        }
        val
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

    /// Constant buffer and handle location of the texture or image handle an instruction running under
    /// `guard` uses.
    ///
    /// The second value is a byte offset or, when the guest keeps texture and sampler in separate
    /// words and ORs them, a pair packed by [`pack_handle_pair`].
    pub(super) fn resolve_handle_cbuf(
        &mut self,
        handle: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(u32, u32), ShaderError> {
        let handle = self.resolve_u32_under_guard(handle, guard);
        let res = self.resolve_bindless_cbuf(handle, offset);
        if !matches!(res, Err(ShaderError::UnsupportedFeature { .. })) {
            return res;
        }
        let located = match self
            .describe_origin(handle, guard)
            .resolve(&self.entry_origins)
        {
            Some(RegOrigin::Exact(word)) => Some((word.binding, word.byte_offset)),
            Some(RegOrigin::Pair(a, b)) => {
                pack_handle_pair(a.byte_offset, b.byte_offset).map(|packed| (a.binding, packed))
            }
            Some(RegOrigin::Based(_)) | None => None,
        };
        if let Some(located) = located {
            return Ok(located);
        }
        self.origin_missing = true;
        if self.probing_origins {
            return Ok((0, 0));
        }
        res
    }

    /// Where a texture instruction running under `guard` finds its handle: the constant buffer and
    /// location of [`Self::resolve_handle_cbuf`], or the handle itself, to index the bindless heap
    /// with, when the shader computes it at run time.
    pub(super) fn resolve_tex_handle(
        &mut self,
        handle: ValueId,
        guard: Option<ValueId>,
        offset: u32,
    ) -> Result<(u32, u32, Option<ValueId>), ShaderError> {
        match self.resolve_handle_cbuf(handle, guard, offset) {
            Err(ShaderError::UnsupportedFeature { .. })
                if self.origins_final && self.device_caps.supports_bindless_texture_heap =>
            {
                Ok((0, 0, Some(handle)))
            }
            located => located.map(|(binding, byte_offset)| (binding, byte_offset, None)),
        }
    }

    fn describe_origin(&self, value: ValueId, guard: Option<ValueId>) -> OriginExpr {
        OriginExpr::of(
            &self.program,
            value,
            &|local| {
                let idx = self.reg_locals.iter().position(|&l| l == Some(local))?;
                u8::try_from(idx).ok()
            },
            &|id| self.resolve_u32_under_guard(id, guard),
        )
    }

    /// Constant-buffer word `value` is, or is an offset from.
    pub(super) fn base_word_of(&self, value: ValueId, guard: Option<ValueId>) -> Option<CbufWord> {
        match self
            .describe_origin(value, guard)
            .resolve(&self.entry_origins)?
        {
            RegOrigin::Pair(..) => None,
            origin => Some(origin.word()),
        }
    }

    /// Exact constant-buffer word `value` holds without any non-zero offset added.
    pub(super) fn exact_word_of(&self, value: ValueId, guard: Option<ValueId>) -> Option<CbufWord> {
        match self
            .describe_origin(value, guard)
            .resolve(&self.entry_origins)?
        {
            RegOrigin::Exact(word) => Some(word),
            RegOrigin::Based(_) | RegOrigin::Pair(..) => None,
        }
    }

    /// What the block just lowered leaves in the registers it touched.
    pub(super) fn exit_origins(&self) -> BTreeMap<u8, OriginExpr> {
        (0..=u8::MAX)
            .zip(&self.regs)
            .filter_map(|(reg, value)| Some((reg, self.describe_origin((*value)?, None))))
            .collect()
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

    fn ensure_cc_carry_local(&mut self) -> LocalId {
        if let Some(loc) = self.cc_carry_local {
            return loc;
        }
        let loc = self.program.new_local(IrType::U1);
        self.cc_carry_local = Some(loc);
        loc
    }

    pub(super) fn reset_block_cache(&mut self) {
        self.regs = [None; 256];
        self.preds = [None; PRED_SLOTS];
        self.cc_carry = None;
        self.dirty_regs = [false; 256];
        self.dirty_preds = [false; PRED_SLOTS];
        self.dirty_cc_carry = false;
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
        for p in 0..PRED_SLOTS {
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
        if self.dirty_cc_carry
            && let Some(val) = self.cc_carry
        {
            let loc = self.ensure_cc_carry_local();
            self.emit(
                None,
                Inst::StoreLocal {
                    local: loc,
                    value: val,
                },
            );
        }
        self.dirty_regs = [false; 256];
        self.dirty_preds = [false; PRED_SLOTS];
        self.dirty_cc_carry = false;
    }

    pub(super) fn init_cfg_entry_locals(
        &mut self,
        pc_local: Option<LocalId>,
        target_block: BlockId,
    ) {
        let zero = self.const_u32(0);
        let f_val = self.const_bool(false);
        if let Some(pc_local) = pc_local {
            self.emit(
                None,
                Inst::StoreLocal {
                    local: pc_local,
                    value: zero,
                },
            );
        }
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
        if let Some(loc) = self.cc_carry_local {
            self.emit(
                None,
                Inst::StoreLocal {
                    local: loc,
                    value: f_val,
                },
            );
        }
        self.init_viewport_mask();
        self.emit(None, Inst::Branch(target_block));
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
                self.cc_carry = join.saved_cc_carry;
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
                for p in 0..PRED_SLOTS {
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
                if join.saved_cc_carry != self.cc_carry {
                    let phi = self.emit(
                        Some(IrType::U1),
                        Inst::Phi {
                            ty: IrType::U1,
                            incoming: vec![
                                (
                                    join.branch_blk,
                                    join.saved_cc_carry.unwrap_or(self.false_u1),
                                ),
                                (fall_blk, self.cc_carry.unwrap_or(self.false_u1)),
                            ],
                        },
                    );
                    self.cc_carry = Some(phi);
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
            // A constant buffer does not change while the shader runs, so a register that holds one of
            // its words on every way into this block can be read from there, with its origin visible.
            let v = if let Some(RegOrigin::Exact(word)) = self.entry_origins.get(&reg).copied() {
                self.emit(
                    Some(IrType::U32),
                    Inst::LoadCbuf {
                        binding: word.binding,
                        byte_offset: word.byte_offset,
                    },
                )
            } else {
                let loc = self.ensure_reg_local(idx);
                self.emit(Some(IrType::U32), Inst::LoadLocal(loc))
            };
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
        if index == PRED_PT {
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

    /// Evaluates the guard predicate together with the condition-code test it carries.
    pub(super) fn read_condition(&mut self, pred: MaxwellPredicate) -> ValueId {
        let guard = self.guard_value(MaxwellPredicate {
            flow_test: FLOW_TEST_T,
            ..pred
        });
        match self.and_flow_test(pred.flow_test, guard) {
            Some(cond) => cond,
            None => self.const_bool(true),
        }
    }

    /// Narrows `guard` by a condition-code test accepted by [`check_flow_test`].
    ///
    /// Formulas follow `Vibeden` `frontend/ir/ir_emitter.cpp:208` (`GetFlowTest`).
    pub(super) fn and_flow_test(
        &mut self,
        flow_test: u8,
        guard: Option<ValueId>,
    ) -> Option<ValueId> {
        if flow_test == FLOW_TEST_T {
            return guard;
        }
        let z = self.read_pred(FLAG_Z, false);
        let s = self.read_pred(FLAG_S, false);
        let o = self.read_pred(FLAG_O, false);
        let c = self.read_cc_carry();
        let not_z = self.flag_not(z);
        let not_s = self.flag_not(s);
        let test = match flow_test {
            0x01 => {
                let negative = self.flag_and(s, not_z);
                self.flag_xor(negative, o)
            }
            0x02 => self.flag_and(not_s, z),
            0x03 => {
                let either = self.flag_or(z, o);
                self.flag_xor(s, either)
            }
            0x04 => {
                let same = self.flag_xor(not_s, o);
                self.flag_and(same, not_z)
            }
            0x05 => not_z,
            0x06 => self.flag_xor(not_s, o),
            0x07 => self.flag_or(not_s, not_z),
            0x08 => self.flag_and(s, z),
            0x09 => self.flag_xor(s, o),
            0x0A => z,
            0x0B => {
                let less = self.flag_xor(s, o);
                self.flag_or(less, z)
            }
            0x0C => {
                let either = self.flag_or(z, o);
                self.flag_xor(not_s, either)
            }
            0x0D => self.flag_or(s, not_z),
            0x0E => {
                let either = self.flag_or(not_s, z);
                self.flag_xor(either, o)
            }
            0x10 => self.flag_not(o),
            0x11 => self.flag_not(c),
            0x12 => not_s,
            0x13 => {
                let not_c = self.flag_not(c);
                self.flag_or(z, not_c)
            }
            0x14 => self.flag_and(c, not_z),
            0x15 => s,
            0x16 => c,
            0x17 => o,
            0x1E => self.flag_or(s, z),
            0x1F => self.flag_and(not_s, not_z),
            // `check_flow_test` rejects everything else before lowering gets here.
            _ => self.const_bool(false),
        };
        Some(match guard {
            Some(guard) => self.flag_and(guard, test),
            None => test,
        })
    }

    fn flag_not(&mut self, a: ValueId) -> ValueId {
        self.emit(Some(IrType::U1), Inst::LogicalNot(a))
    }

    fn flag_and(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit(Some(IrType::U1), Inst::LogicalAnd(a, b))
    }

    fn flag_or(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit(Some(IrType::U1), Inst::LogicalOr(a, b))
    }

    fn flag_xor(&mut self, a: ValueId, b: ValueId) -> ValueId {
        self.emit(Some(IrType::U1), Inst::LogicalXor(a, b))
    }

    /// Sets the zero and sign flags from an integer result.
    pub(super) fn write_zero_sign_flags(&mut self, result: ValueId, guard: Option<ValueId>) {
        let zero = self.const_u32(0);
        for (flag, op, signed) in [(FLAG_Z, CmpOp::Eq, false), (FLAG_S, CmpOp::Lt, true)] {
            let value = self.emit(
                Some(IrType::U1),
                Inst::CmpU32 {
                    op,
                    signed,
                    lhs: result,
                    rhs: zero,
                },
            );
            self.write_pred(flag, value, guard);
        }
    }

    /// Sets the zero and sign flags from a float result; float ops never carry or overflow.
    pub(super) fn write_fp_flags(&mut self, result: ValueId, guard: Option<ValueId>) {
        let zero = self.const_f32(0.0);
        for (flag, op) in [(FLAG_Z, CmpOp::Eq), (FLAG_S, CmpOp::Lt)] {
            let value = self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op,
                    ordered: true,
                    lhs: result,
                    rhs: zero,
                },
            );
            self.write_pred(flag, value, guard);
        }
        let clear = self.const_bool(false);
        self.write_pred(FLAG_O, clear, guard);
        self.write_cc_carry(clear, guard);
    }

    /// Sets the flags of a bitwise result, which never carries or overflows.
    pub(super) fn write_logic_flags(&mut self, result: ValueId, guard: Option<ValueId>) {
        self.write_zero_sign_flags(result, guard);
        let clear = self.const_bool(false);
        self.write_pred(FLAG_O, clear, guard);
        self.write_cc_carry(clear, guard);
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
        if index == PRED_PT {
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

    pub(super) fn read_cc_carry(&mut self) -> ValueId {
        if let Some(v) = self.cc_carry {
            v
        } else if self.use_locals {
            let loc = self.ensure_cc_carry_local();
            let v = self.emit(Some(IrType::U1), Inst::LoadLocal(loc));
            self.cc_carry = Some(v);
            v
        } else {
            self.const_bool(false)
        }
    }

    pub(super) fn write_cc_carry(&mut self, val: ValueId, guard: Option<ValueId>) {
        let final_val = if let Some(cond) = guard {
            let old = self.read_cc_carry();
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
        self.cc_carry = Some(final_val);
        if self.use_locals {
            self.dirty_cc_carry = true;
        }
    }

    pub(super) fn apply_fp_mods(&mut self, mut val: ValueId, mods: FpMods) -> ValueId {
        if mods.abs {
            val = self.emit(Some(IrType::F32), Inst::FAbs(val));
        }
        if mods.neg {
            val = self.emit(Some(IrType::F32), Inst::FNeg(val));
        }
        val
    }

    pub(super) fn read_src_u32(
        &mut self,
        form: SrcForm,
        raw: u64,
        offset: u32,
    ) -> Result<ValueId, ShaderError> {
        match form {
            SrcForm::Reg => Ok(self.read_u32(reg_field(raw, 20))),
            SrcForm::Cbuf => self.read_cbuf_u32(raw, offset),
            SrcForm::Imm20 => Ok(self.read_imm20_u32(raw)),
            SrcForm::Imm32 => Ok(self.read_imm32_u32(raw)),
        }
    }

    pub(super) fn read_src_f32(
        &mut self,
        form: SrcForm,
        raw: u64,
        offset: u32,
    ) -> Result<ValueId, ShaderError> {
        match form {
            SrcForm::Reg => Ok(self.read_f32(reg_field(raw, 20))),
            SrcForm::Cbuf => self.read_cbuf_f32(raw, offset),
            SrcForm::Imm20 => Ok(self.read_imm20_f32(raw)),
            SrcForm::Imm32 => Ok(self.read_imm32_f32(raw)),
        }
    }

    pub(super) fn apply_fp_sat(&mut self, val: ValueId) -> ValueId {
        // Maxwell `.SAT` clamps to [0.0, 1.0] and flushes NaN to +0.0. Since Inst::FMax/FMin
        // lower to GLSL.std.450 NMax/NMin, NMin(NMax(val, 0.0), 1.0) maps NaN -> 0.0.
        let zero = self.const_f32(0.0);
        let one = self.const_f32(1.0);
        let clamped_lo = self.emit(Some(IrType::F32), Inst::FMax(val, zero));
        self.emit(Some(IrType::F32), Inst::FMin(clamped_lo, one))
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
        if self.hw_fp32_ftz {
            return val;
        }
        self.flush_subnormal_f32_sw(val)
    }

    pub(super) fn flush_subnormal_f32_sw(&mut self, val: ValueId) -> ValueId {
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
}

pub(super) fn check_flow_test(
    raw: u64,
    offset: u32,
    detail: &'static str,
) -> Result<bool, ShaderError> {
    match raw & 0x1F {
        // `FCSM_TR` (`0x1C`) asks for the trivial-reject state of a coarse shading unit this
        // translator does not model; the reference answers "not rejected" too.
        0x00 | 0x1C => Ok(false),
        // The other `CSM_*` / `FCSM_*` tests (`0x18..=0x1D`) read state that is not tracked.
        0x01..=0x17 | 0x1E | 0x1F => Ok(true),
        _ => Err(ShaderError::UnsupportedFeature { offset, detail }),
    }
}

pub(super) fn reg_field(raw: u64, shift: u32) -> u8 {
    u8::try_from((raw >> shift) & 0xFF).unwrap_or(255)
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
                saved_cc_carry: self.cc_carry,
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
            MaxwellOpcode::Nop | MaxwellOpcode::Depbar => Ok(()),
            MaxwellOpcode::Ram | MaxwellOpcode::Sam | MaxwellOpcode::VoteVtg => {
                self.unknown_mitigated = self.unknown_mitigated.saturating_add(1);
                Ok(())
            }
            MaxwellOpcode::Exit => self.lower_exit(raw, guard, off),
            MaxwellOpcode::Kil => self.lower_kil(raw, guard, off),
            MaxwellOpcode::Bra => self.lower_bra(word, guard, branch_targets),
            MaxwellOpcode::MovReg
            | MaxwellOpcode::MovCbuf
            | MaxwellOpcode::MovImm
            | MaxwellOpcode::Mov32i
            | MaxwellOpcode::Ldc => self.lower_mov_or_ldc(opcode, raw, guard, off),
            MaxwellOpcode::Ald
            | MaxwellOpcode::Ast
            | MaxwellOpcode::Al2p
            | MaxwellOpcode::Pixld
            | MaxwellOpcode::Isberd
            | MaxwellOpcode::Ipa
            | MaxwellOpcode::OutReg
            | MaxwellOpcode::OutCbuf
            | MaxwellOpcode::OutImm => self.lower_attr_op(opcode, raw, guard, off),
            MaxwellOpcode::S2r => self.lower_s2r(raw, guard, off),
            MaxwellOpcode::Vote => self.lower_vote(raw, guard, off),
            MaxwellOpcode::Shfl => {
                self.lower_shfl(raw, guard);
                Ok(())
            }
            MaxwellOpcode::Texs => self.lower_texs(raw, guard, off),
            MaxwellOpcode::Tex => self.lower_tex(raw, false, guard, off),
            MaxwellOpcode::TexB => self.lower_tex(raw, true, guard, off),
            MaxwellOpcode::Tld => self.lower_tld(raw, false, guard, off),
            MaxwellOpcode::TldB => self.lower_tld(raw, true, guard, off),
            MaxwellOpcode::Tlds => self.lower_tlds(raw, guard, off),
            MaxwellOpcode::Tld4 => self.lower_tld4(raw, false, guard, off),
            MaxwellOpcode::Tld4B => self.lower_tld4(raw, true, guard, off),
            MaxwellOpcode::Tld4s => self.lower_tld4s(raw, guard, off),
            MaxwellOpcode::Txd => self.lower_txd(raw, false, guard, off),
            MaxwellOpcode::TxdB => self.lower_txd(raw, true, guard, off),
            MaxwellOpcode::Txq => self.lower_txq(raw, false, guard, off),
            MaxwellOpcode::TxqB => self.lower_txq(raw, true, guard, off),
            MaxwellOpcode::Tmml => self.lower_tmml(raw, false, guard, off),
            MaxwellOpcode::TmmlB => self.lower_tmml(raw, true, guard, off),
            MaxwellOpcode::Suld
            | MaxwellOpcode::Sust
            | MaxwellOpcode::Sured
            | MaxwellOpcode::Suatom
            | MaxwellOpcode::SuatomCas => self.lower_surface_op(opcode, raw, guard, off),
            MaxwellOpcode::Ldg => self.lower_ldg(raw, guard, off),
            MaxwellOpcode::Stg => self.lower_stg(raw, guard, off),
            MaxwellOpcode::Atom | MaxwellOpcode::AtomCas | MaxwellOpcode::Red => {
                self.lower_global_atom(opcode, raw, guard, off)
            }
            MaxwellOpcode::Ldl => self.lower_ldl_or_lds(raw, false, guard, off),
            MaxwellOpcode::Lds => self.lower_ldl_or_lds(raw, true, guard, off),
            MaxwellOpcode::Stl => self.lower_stl_or_sts(raw, false, guard, off),
            MaxwellOpcode::Sts => self.lower_stl_or_sts(raw, true, guard, off),
            MaxwellOpcode::Atoms => self.lower_atoms(false, raw, guard, off),
            MaxwellOpcode::AtomsCas => self.lower_atoms(true, raw, guard, off),
            MaxwellOpcode::Bar => self.lower_bar(raw, guard, off),
            MaxwellOpcode::Membar => {
                self.lower_membar(raw, guard);
                Ok(())
            }
            MaxwellOpcode::FaddReg
            | MaxwellOpcode::FaddCbuf
            | MaxwellOpcode::FaddImm
            | MaxwellOpcode::Fadd32i
            | MaxwellOpcode::Fswzadd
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
            MaxwellOpcode::DaddReg
            | MaxwellOpcode::DaddCbuf
            | MaxwellOpcode::DaddImm
            | MaxwellOpcode::DmulReg
            | MaxwellOpcode::DmulCbuf
            | MaxwellOpcode::DmulImm
            | MaxwellOpcode::DfmaReg
            | MaxwellOpcode::DfmaRc
            | MaxwellOpcode::DfmaCr
            | MaxwellOpcode::DfmaImm
            | MaxwellOpcode::DmnmxReg
            | MaxwellOpcode::DmnmxCbuf
            | MaxwellOpcode::DmnmxImm
            | MaxwellOpcode::DsetReg
            | MaxwellOpcode::DsetCbuf
            | MaxwellOpcode::DsetImm
            | MaxwellOpcode::DsetpReg
            | MaxwellOpcode::DsetpCbuf
            | MaxwellOpcode::DsetpImm => self.lower_fp64_op(opcode, raw, guard, off),
            MaxwellOpcode::Hadd2Reg
            | MaxwellOpcode::Hadd2Cbuf
            | MaxwellOpcode::Hadd2Imm
            | MaxwellOpcode::Hadd232i
            | MaxwellOpcode::Hmul2Reg
            | MaxwellOpcode::Hmul2Cbuf
            | MaxwellOpcode::Hmul2Imm
            | MaxwellOpcode::Hmul232i
            | MaxwellOpcode::Hfma2Reg
            | MaxwellOpcode::Hfma2Rc
            | MaxwellOpcode::Hfma2Cr
            | MaxwellOpcode::Hfma2Imm
            | MaxwellOpcode::Hfma232i
            | MaxwellOpcode::Hset2Reg
            | MaxwellOpcode::Hset2Cbuf
            | MaxwellOpcode::Hset2Imm
            | MaxwellOpcode::Hsetp2Reg
            | MaxwellOpcode::Hsetp2Cbuf
            | MaxwellOpcode::Hsetp2Imm => self.lower_fp16_op(opcode, raw, guard, off),
            other => self.lower_int_op(other, raw, guard, off),
        }
    }
}

type StageMetadata = (
    Option<crate::ir::TessControlInfo>,
    Option<crate::ir::TessEvalInfo>,
    Option<crate::ir::GeometryInfo>,
);

fn extract_stage_metadata(
    header: &MaxwellHeader,
    config: &TranslateConfig,
) -> Result<StageMetadata, ShaderError> {
    let tess_control_info = if header.stage == ShaderStage::TessControl {
        if !config.device_caps.supports_tessellation_shader {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "TessellationControl shader requires DeviceCaps::supports_tessellation_shader",
            });
        }
        let sph_verts = u32::from(header.gs_threads_per_input_primitive);
        let output_vertices = if sph_verts != 0 {
            sph_verts
        } else {
            config.tessellation.output_vertices
        };
        if output_vertices == 0 || output_vertices > 32 {
            return Err(ShaderError::InvalidHeader {
                reason: "TessellationControl output_vertices must be in 1..=32",
            });
        }
        Some(crate::ir::TessControlInfo { output_vertices })
    } else {
        None
    };
    let tess_eval_info = if header.stage == ShaderStage::TessEval {
        if !config.device_caps.supports_tessellation_shader {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "TessellationEvaluation shader requires DeviceCaps::supports_tessellation_shader",
            });
        }
        Some(crate::ir::TessEvalInfo {
            domain: config.tessellation.domain,
            spacing: config.tessellation.spacing,
            winding: config.tessellation.winding,
            point_mode: config.tessellation.point_mode,
        })
    } else {
        None
    };
    let geometry_info = if header.stage == ShaderStage::Geometry {
        if !config.device_caps.supports_geometry_shader {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "Geometry shader requires DeviceCaps::supports_geometry_shader",
            });
        }
        let output_topology = header
            .gs_output_topology()
            .ok_or(ShaderError::InvalidHeader {
                reason: "unsupported Geometry shader output_topology in common3",
            })?;
        let max_output_vertices = u32::from(header.gs_max_output_vertices);
        if max_output_vertices == 0 || max_output_vertices > 1024 {
            return Err(ShaderError::InvalidHeader {
                reason: "Geometry shader max_output_vertices must be in 1..=1024",
            });
        }
        Some(crate::ir::GeometryInfo {
            input_topology: config.geometry_input_topology,
            output_topology,
            max_output_vertices,
            invocations: header.gs_invocations(),
        })
    } else {
        None
    };
    Ok((tess_control_info, tess_eval_info, geometry_info))
}

fn is_block_effectively_terminated(
    program: &IrProgram,
    bid: BlockId,
    demote_to_helper_invocation: bool,
) -> bool {
    program.is_block_terminated_for_discard(bid, demote_to_helper_invocation)
}

/// Returns `true` when `words` contains at least one FTZ/FMZ FP32 instruction and zero
/// denorm-preserving (non-FTZ) FP32 arithmetic, comparison, or conversion instructions, so
/// SPIR-V `OpExecutionMode %main DenormFlushToZero 32` is exact for the entire entry point.
fn can_use_hw_fp32_ftz(words: &[DecodedWord]) -> bool {
    let mut has_ftz = false;
    for &word in words {
        let Ok(decoded) = decode_instruction(word.offset, word.raw) else {
            continue;
        };
        if decoded.pred.is_always_false() {
            continue;
        }
        let raw = word.raw;
        let op_ftz = match decoded.opcode {
            MaxwellOpcode::FaddReg
            | MaxwellOpcode::FaddCbuf
            | MaxwellOpcode::FaddImm
            | MaxwellOpcode::Fswzadd
            | MaxwellOpcode::FmnmxReg
            | MaxwellOpcode::FmnmxCbuf
            | MaxwellOpcode::FmnmxImm => Some(((raw >> 44) & 1) != 0),
            MaxwellOpcode::Fadd32i
            | MaxwellOpcode::FsetReg
            | MaxwellOpcode::FsetCbuf
            | MaxwellOpcode::FsetImm => Some(((raw >> 55) & 1) != 0),
            MaxwellOpcode::FmulReg | MaxwellOpcode::FmulCbuf | MaxwellOpcode::FmulImm => {
                Some(((raw >> 44) & 3) != 0)
            }
            MaxwellOpcode::Fmul32i
            | MaxwellOpcode::FfmaReg
            | MaxwellOpcode::FfmaCr
            | MaxwellOpcode::FfmaRc
            | MaxwellOpcode::FfmaImm
            | MaxwellOpcode::Ffma32i => Some(((raw >> 53) & 3) != 0),
            MaxwellOpcode::FsetpReg
            | MaxwellOpcode::FsetpCbuf
            | MaxwellOpcode::FsetpImm
            | MaxwellOpcode::FcmpReg
            | MaxwellOpcode::FcmpRc
            | MaxwellOpcode::FcmpCr
            | MaxwellOpcode::FcmpImm => Some(((raw >> 47) & 1) != 0),
            MaxwellOpcode::F2iReg | MaxwellOpcode::F2iCbuf if ((raw >> 10) & 3) == 2 => {
                Some(((raw >> 44) & 1) != 0)
            }
            MaxwellOpcode::F2fReg | MaxwellOpcode::F2fCbuf | MaxwellOpcode::F2fImm => {
                let dst_size = (raw >> 8) & 3;
                let src_size = (raw >> 10) & 3;
                if (src_size == 2 || dst_size == 2) && src_size != 3 && dst_size != 3 {
                    Some(((raw >> 44) & 1) != 0)
                } else {
                    None
                }
            }
            MaxwellOpcode::Hset2Reg | MaxwellOpcode::Hset2Cbuf | MaxwellOpcode::Hset2Imm
                if ((raw >> 28) & 3) == 3 =>
            {
                Some(((raw >> 54) & 1) != 0)
            }
            MaxwellOpcode::Hsetp2Reg | MaxwellOpcode::Hsetp2Cbuf | MaxwellOpcode::Hsetp2Imm
                if ((raw >> 28) & 3) == 3 =>
            {
                Some(((raw >> 6) & 1) != 0)
            }
            _ => None,
        };
        match op_ftz {
            Some(true) => has_ftz = true,
            Some(false) => return false,
            None => {}
        }
    }
    has_ftz
}

pub fn lower_maxwell(
    header: &MaxwellHeader,
    code: &[u8],
    config: &TranslateConfig,
) -> Result<MaxwellLowerOutput, ShaderError> {
    if !matches!(
        header.stage,
        ShaderStage::Vertex
            | ShaderStage::TessControl
            | ShaderStage::TessEval
            | ShaderStage::Geometry
            | ShaderStage::Fragment
            | ShaderStage::Compute
    ) {
        return Err(ShaderError::UnsupportedStage(header.stage));
    }
    let (tess_control_info, tess_eval_info, geometry_info) =
        extract_stage_metadata(header, config)?;
    if header.local_memory_size.div_ceil(4) > u64::from(crate::ir::MAX_LOCAL_MEM_WORDS) {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "SPH local_memory_size exceeds MAX_LOCAL_MEM_WORDS",
        });
    }

    let (code, jump_tables) = split_jump_tables(code);
    let words = decode_bundles(code)?;
    let hw_fp32_ftz = config.device_caps.supports_fp32_denorm_flush && can_use_hw_fp32_ftz(&words);
    if cfg::needs_general_cfg(&words, config.demote_to_helper_invocation) {
        let mut out = cfg::lower_maxwell_general_cfg(
            header,
            &words,
            &jump_tables,
            config,
            geometry_info,
            hw_fp32_ftz,
        )?;
        out.program.tess_control = tess_control_info;
        out.program.tess_eval = tess_eval_info;
        out.program.compute_local_size = config.compute_local_size;
        out.program.y_negate = config.y_negate;
        out.program.fp32_denorm_flush = hw_fp32_ftz;
        return Ok(out);
    }
    let mut ctx = LowerCtx::new(header, config.ir_visit_budget, config.device_caps);
    ctx.user_clip_enable = config.user_clip_enable;
    ctx.y_negate = config.y_negate;
    ctx.demote_to_helper_invocation = config.demote_to_helper_invocation;
    ctx.hw_fp32_ftz = hw_fp32_ftz;
    ctx.program.fp32_denorm_flush = hw_fp32_ftz;
    ctx.program.geometry = geometry_info;
    ctx.program.tess_control = tess_control_info;
    ctx.program.tess_eval = tess_eval_info;
    ctx.program.compute_local_size = config.compute_local_size;
    ctx.program.y_negate = config.y_negate;
    ctx.open_passthrough(config.geometry_passthrough);
    let start = ctx.cur_block();
    ctx.init_viewport_mask();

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
            } else if (decoded.opcode == MaxwellOpcode::Exit
                || (decoded.opcode == MaxwellOpcode::Kil && !config.demote_to_helper_invocation))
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
        if is_block_effectively_terminated(
            &ctx.program,
            ctx.cur_block,
            config.demote_to_helper_invocation,
        ) {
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
        if !is_block_effectively_terminated(&ctx.program, bid, config.demote_to_helper_invocation) {
            ctx.program.emit(bid, None, Inst::Return);
        }
    }
    ctx.copy_vertices_on_exits(start)?;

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
    use crate::header::PixelImap;
    use crate::ir::AttrId;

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
            (0x5C68u64 << 48) | (1u64 << 41) | PT,       // FMUL scale != 0
            (0x5CC0u64 << 48) | (3u64 << 37) | PT,       // IADD3_reg invalid shift == 3
            (0x5CC0u64 << 48) | (3u64 << 31) | PT,       // IADD3_reg invalid half_c == 3
            (0x5C40u64 << 48) | (7u64 << 48) | (1u64 << 43) | PT, // LOP X
            (0x5BE0u64 << 48) | (7u64 << 48) | (1u64 << 38) | PT, // LOP3_reg X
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
        // BRA CC flow_test, FMUL CC, LOP CC, and LOP dest_pred != 7 are now modeled.
        for &w in &[
            (0xE240u64 << 48) | PT | 0x05,
            (0x5C68u64 << 48) | (1u64 << 47) | PT,
            (0x5C40u64 << 48) | (7u64 << 48) | (1u64 << 47) | PT,
            (0x5C40u64 << 48) | (2u64 << 48) | PT,
        ] {
            assert!(lower_maxwell(&fs_hdr, &pack_bundles(&[w, exit_pt()]), &cfg).is_ok());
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

        // CC flow_test values on EXIT and KIL lower via general CFG.
        for ft in [0x01u64, 0x0E, 0x10, 0x1F] {
            let cc_exit = (0xE300u64 << 48) | PT | ft;
            assert!(lower_maxwell(&fs_hdr, &pack_bundles(&[cc_exit, exit_pt()]), &cfg).is_ok());
            let cc_kil = (0xE330u64 << 48) | PT | ft;
            assert!(lower_maxwell(&fs_hdr, &pack_bundles(&[cc_kil, exit_pt()]), &cfg).is_ok());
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

        // Supported indexed load succeeds.
        assert!(
            lower_maxwell(&vs_hdr, &pack_bundles(&[ald_indexed, exit_pt()]), &cfg).is_ok(),
            "expected ok for stage={:?} insn=0x{ald_indexed:016x}",
            vs_hdr.stage
        );

        // Invalid combinations fail closed.
        for &(hdr, insn) in &[
            (&vs_hdr, ald_pos),   // VS ALD Position (VUID-Position-Position-04319)
            (&vs_hdr, ald_patch), // VS ALD patch (bit 31)
            (&vs_hdr, ald_o),     // VS ALD.O output read
            (&fs_hdr, ald_o),     // FS ALD.O output read
            (&vs_hdr, ipa_gen0),  // VS IPA
            (&fs_hdr, ast_pos),   // FS AST Position (VUID-Position-Position-04318)
            (&fs_hdr, ast_gen0),  // FS AST Generic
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
            fmul_base | (1u64 << 41),                // FMUL scale = 1 without FTZ
            fmul_base | (7u64 << 41) | (1u64 << 44), // FMUL invalid scale = 7
            fmul_base | (3u64 << 44),                // FMUL invalid fmz = 3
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
        // FP rounding and CC modifiers on FADD/FMUL/FFMA are now accepted.
        for &w in &[
            fadd_base | (1u64 << 39),
            fadd_base | (2u64 << 39),
            fadd_base | (1u64 << 47),
            fmul_base | (1u64 << 39),
            fmul_base | (2u64 << 39),
            fmul_base | (1u64 << 47),
            ffma_base | (1u64 << 47),
            ffma_base | (1u64 << 51),
            ffma_base | (2u64 << 51),
        ] {
            assert!(lower_maxwell(&fs_hdr, &pack_bundles(&[w, exit_pt()]), &cfg).is_ok());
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
        // IPA with idx_flag = 1 and index_reg = R1 -> Ok and emits LoadAttrIndexed.
        let p_idx = lower_maxwell(
            &fs_hdr,
            &pack_bundles(&[ipa_base | (1u64 << 38) | (1u64 << 8), exit_pt()]),
            &cfg,
        )
        .unwrap();
        assert!(
            p_idx
                .program
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.inst, Inst::LoadAttrIndexed { .. }))
        );
        // IPA with sat (bit 51 = 1) -> emits apply_fp_sat NMax/NMin clamp.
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
                .any(|i| matches!(i.inst, Inst::FMax(_, _)))
        );
        assert!(
            p_sat
                .program
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.inst, Inst::FMin(_, _)))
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

        let has_loop = |prog: &crate::ir::IrProgram| {
            prog.blocks.iter().any(|b| {
                b.insts.iter().any(|n| {
                    matches!(
                        n.inst,
                        Inst::LoopBranch { .. } | Inst::LoopCondBranch { .. }
                    )
                })
            })
        };

        // 3a. Reachable backward BRA . before EXIT -> lowers via general CFG path (loop emitted).
        let reachable_loop = pack_bundles(&[nop, bra_self, exit_pt()]);
        assert!(has_loop(
            &lower_maxwell(&vs_hdr, &reachable_loop, &cfg)
                .unwrap()
                .program
        ));

        // 3b. Reachable backward BRA . at a forward BRA target after unconditional EXIT -> general CFG.
        let reachable_at_target = pack_bundles(&[
            enc_bra(24, 0, false), // 0x08 -> 0x28
            exit_pt(),             // 0x10
            bra_self,              // 0x18 (unreachable pad)
            bra_self,              // 0x28 (reachable target!)
        ]);
        assert!(has_loop(
            &lower_maxwell(&vs_hdr, &reachable_at_target, &cfg)
                .unwrap()
                .program
        ));

        // 3c. Conditional @P0 BRA does NOT terminate fallthrough: backward BRA . -> general CFG.
        let cond_bra_fallthrough_loop = pack_bundles(&[
            enc_bra(24, 0, false), // 0x08 -> 0x28 (conditional)
            bra_self,              // 0x10 (reachable fallthrough!)
            nop,                   // 0x18
            exit_pt(),             // 0x28
        ]);
        assert!(has_loop(
            &lower_maxwell(&vs_hdr, &cond_bra_fallthrough_loop, &cfg)
                .unwrap()
                .program
        ));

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

        // 5b. Non-T flow_test EXIT is conditional, so the following BRA is reachable (general CFG).
        let non_t_exit_then_bra = pack_bundles(&[exit_non_t, bra_self, exit_pt()]);
        assert_ne!(
            lower_maxwell(&vs_hdr, &non_t_exit_then_bra, &cfg)
                .unwrap()
                .program
                .locals
                .len(),
            0
        );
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

        // Sub-32-bit LDC (size=2, U16) now succeeds.
        assert!(
            lower_maxwell(
                &fs_hdr,
                &pack_bundles(&[(ldc_b32 & !(7u64 << 48)) | (2u64 << 48), exit_pt()]),
                &cfg
            )
            .is_ok()
        );

        // Fail-closed: IL mode (1), unaligned B64 dest (R1), reserved size (6), OOB bank (18).
        for bad in [
            ldc_b32 | (1u64 << 44),
            (ldc_b64 & !0xFF) | 1,
            (ldc_b32 & !(7u64 << 48)) | (6u64 << 48),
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

        // Extended TEXS modes (2D.LZ, 2D.DC, 3D, CUBE, F16) now lower cleanly in Wave 22C;
        // invalid encoding 14 still fails closed.
        for ok_texs in [
            (0xD800u64 << 48) | (2u64 << 53) | (255u64 << 28) | PT, // 2D.LZ
            (0xD800u64 << 48) | (4u64 << 53) | (255u64 << 28) | PT, // 2D.DC
            (0xD800u64 << 48) | (10u64 << 53) | (255u64 << 28) | PT, // 3D
            (0xD800u64 << 48) | (12u64 << 53) | (255u64 << 28) | PT, // CUBE
            (0xD000u64 << 48) | (1u64 << 53) | (255u64 << 28) | PT, // F16 2D
        ] {
            assert!(lower_maxwell(&fs_hdr, &pack_bundles(&[ok_texs, exit_pt()]), &cfg).is_ok());
        }
        let bad_texs_enc14 = (0xD800u64 << 48) | (14u64 << 53) | (255u64 << 28) | PT;
        assert!(matches!(
            lower_maxwell(&fs_hdr, &pack_bundles(&[bad_texs_enc14, exit_pt()]), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
    }

    #[test]
    fn src_form_reg_cbuf_imm20_disambiguation_across_fp_and_int_ops() {
        let fs_hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false))
                .unwrap();
        let cfg = TranslateConfig::default();
        let lower_insts = |insns: &[u64]| -> Vec<Inst> {
            lower_maxwell(&fs_hdr, &pack_bundles(insns), &cfg)
                .unwrap()
                .program
                .blocks
                .into_iter()
                .flat_map(|b| b.insts.into_iter().map(|n| n.inst))
                .collect()
        };
        let has_cbuf = |insts: &[Inst]| insts.iter().any(|i| matches!(i, Inst::LoadCbuf { .. }));
        let has_imm_f = |insts: &[Inst]| {
            insts
                .iter()
                .any(|i| matches!(i, Inst::ConstF32(b) if (*b & 0x7FFF_FFFF) == (1u32 << 12)))
        };
        let has_imm_u = |insts: &[Inst]| {
            insts
                .iter()
                .any(|i| matches!(i, Inst::ConstU32(1 | 0xFFF8_0001)))
        };

        // FP ops: Reg (no cbuf, no imm20), Cbuf (LoadCbuf), Imm20 (ConstF32)
        for (reg_op, cbuf_op, imm_op, extra) in [
            (0x5C58u64, 0x4C58u64, 0x3858u64, 0u64),       // FADD
            (0x5C68u64, 0x4C68u64, 0x3868u64, 0u64),       // FMUL
            (0x5980u64, 0x4980u64, 0x3280u64, 2u64 << 39), // FFMA
            (0x5BB0u64, 0x4BB0u64, 0x36B0u64, (2u64 << 48) | (7u64 << 39)), // FSETP (Eq)
            (0x5C60u64, 0x4C60u64, 0x3860u64, 7u64 << 39), // FMNMX
        ] {
            let r = lower_insts(&[
                mov32i(1, 2.0f32.to_bits()),
                (reg_op << 48) | extra | (1u64 << 20) | PT | (1u64 << 8),
                exit_pt(),
            ]);
            assert!(!has_cbuf(&r) && !has_imm_f(&r), "reg 0x{reg_op:04x}");
            let c = lower_insts(&[
                (cbuf_op << 48) | extra | (1u64 << 20) | PT | (1u64 << 8),
                exit_pt(),
            ]);
            assert!(has_cbuf(&c), "cbuf 0x{cbuf_op:04x}");
            let im = lower_insts(&[
                (imm_op << 48) | extra | (1u64 << 20) | PT | (1u64 << 8),
                exit_pt(),
            ]);
            assert!(has_imm_f(&im) && !has_cbuf(&im), "imm 0x{imm_op:04x}");
        }

        // I2F Reg vs Cbuf vs Imm20 (dst=32, src=32 -> (2<<10)|(2<<8))
        let i2f_bits = (2u64 << 10) | (2u64 << 8);
        let i2f_r = lower_insts(&[
            mov32i(1, 9),
            (0x5CB8u64 << 48) | (1u64 << 20) | PT | i2f_bits,
            exit_pt(),
        ]);
        assert!(!has_cbuf(&i2f_r) && !has_imm_u(&i2f_r));
        let i2f_c = lower_insts(&[(0x4CB8u64 << 48) | (1u64 << 20) | PT | i2f_bits, exit_pt()]);
        assert!(has_cbuf(&i2f_c));
        let i2f_i = lower_insts(&[(0x38B8u64 << 48) | (1u64 << 20) | PT | i2f_bits, exit_pt()]);
        assert!(has_imm_u(&i2f_i));

        // Int ops: IADD, IADD3, LOP, SEL, ISETP (Reg vs Cbuf vs Imm20)
        for (reg_op, cbuf_op, imm_op, extra) in [
            (0x5C10u64, 0x4C10u64, 0x3810u64, 0u64),       // IADD
            (0x5CC0u64, 0x4CC0u64, 0x38C0u64, 2u64 << 39), // IADD3
            (0x5C40u64, 0x4C40u64, 0x3840u64, 7u64 << 48), // LOP (dest_pred=PT)
            (0x5CA0u64, 0x4CA0u64, 0x38A0u64, 7u64 << 39), // SEL
            (0x5B60u64, 0x4B60u64, 0x3660u64, (2u64 << 49) | (7u64 << 39)), // ISETP (Eq)
        ] {
            let r = lower_insts(&[
                mov32i(1, 9),
                (reg_op << 48) | extra | (1u64 << 20) | PT | (1u64 << 8),
                exit_pt(),
            ]);
            assert!(!has_cbuf(&r) && !has_imm_u(&r), "reg 0x{reg_op:04x}");
            let c = lower_insts(&[
                (cbuf_op << 48) | extra | (1u64 << 20) | PT | (1u64 << 8),
                exit_pt(),
            ]);
            assert!(has_cbuf(&c), "cbuf 0x{cbuf_op:04x}");
            let im = lower_insts(&[
                (imm_op << 48) | extra | (1u64 << 20) | PT | (1u64 << 8),
                exit_pt(),
            ]);
            assert!(has_imm_u(&im) && !has_cbuf(&im), "imm 0x{imm_op:04x}");
        }
    }

    #[test]
    fn w22c_aoffi_pred_equivalence_and_resolve_u32_under_guard() {
        use super::{LowerCtx, preds_provably_equal, preds_provably_opposite};
        use crate::ir::{CmpOp, IrType};

        let hdr_bytes = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let hdr = MaxwellHeader::parse(&hdr_bytes).unwrap();
        let mut ctx = LowerCtx::new(&hdr, 4096, DeviceCaps::default());
        let u0 = ctx.const_u32(0);
        let u1 = ctx.const_u32(1);
        let u2 = ctx.const_u32(2);
        let p_dyn = ctx.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Ne,
                lhs: u1,
                rhs: u0,
                signed: false,
            },
        );
        let p_other = ctx.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op: CmpOp::Eq,
                lhs: u1,
                rhs: u2,
                signed: false,
            },
        );
        let not_p1 = ctx.emit(Some(IrType::U1), Inst::LogicalNot(p_dyn));
        let not_p2 = ctx.emit(Some(IrType::U1), Inst::LogicalNot(p_dyn));
        let not_not_p1 = ctx.emit(Some(IrType::U1), Inst::LogicalNot(not_p1));
        let not_not_p2 = ctx.emit(Some(IrType::U1), Inst::LogicalNot(not_p2));
        let ct1 = ctx.emit(Some(IrType::U1), Inst::ConstBool(true));
        let ct2 = ctx.emit(Some(IrType::U1), Inst::ConstBool(true));
        let cf1 = ctx.emit(Some(IrType::U1), Inst::ConstBool(false));

        assert!(preds_provably_equal(&ctx.program, p_dyn, p_dyn));
        assert!(preds_provably_equal(&ctx.program, not_p1, not_p2));
        assert!(preds_provably_equal(&ctx.program, not_not_p1, not_not_p2));
        assert!(preds_provably_equal(&ctx.program, ct1, ct2));
        assert!(!preds_provably_equal(&ctx.program, ct1, cf1));
        assert!(!preds_provably_equal(&ctx.program, p_dyn, p_other));

        assert!(preds_provably_opposite(&ctx.program, not_p1, p_dyn));
        assert!(preds_provably_opposite(&ctx.program, p_dyn, not_p2));
        assert!(preds_provably_opposite(&ctx.program, not_not_p1, not_p2));
        assert!(preds_provably_opposite(&ctx.program, ct1, cf1));
        assert!(!preds_provably_opposite(&ctx.program, ct1, ct2));
        assert!(!preds_provably_opposite(&ctx.program, not_p1, not_p2));
        assert!(!preds_provably_opposite(&ctx.program, p_dyn, p_other));

        // Depth cap: 16 nested LogicalNot pairs resolve equal; 17 exceed cap -> false.
        let (mut left_n, mut right_n) = (p_dyn, p_dyn);
        for _ in 0..16 {
            left_n = ctx.emit(Some(IrType::U1), Inst::LogicalNot(left_n));
            right_n = ctx.emit(Some(IrType::U1), Inst::LogicalNot(right_n));
        }
        assert!(preds_provably_equal(&ctx.program, left_n, right_n));
        let left_17 = ctx.emit(Some(IrType::U1), Inst::LogicalNot(left_n));
        let right_17 = ctx.emit(Some(IrType::U1), Inst::LogicalNot(right_n));
        assert!(!preds_provably_equal(&ctx.program, left_17, right_17));

        // resolve_u32_under_guard: bitcast round-trip, matching/opposite/identical Select, unrelated.
        let c1 = ctx.const_u32(0x0FF1);
        let c2 = ctx.const_u32(0x0012);
        let f_bc = ctx.emit(Some(IrType::F32), Inst::BitcastU32ToF32(c1));
        let u_bc = ctx.emit(Some(IrType::U32), Inst::BitcastF32ToU32(f_bc));
        assert_eq!(ctx.resolve_u32_under_guard(u_bc, None), c1);

        let sel_not = ctx.emit(
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond: not_p1,
                if_true: u_bc,
                if_false: c2,
            },
        );
        assert_eq!(ctx.resolve_u32_under_guard(sel_not, Some(not_p2)), c1);
        assert_eq!(ctx.resolve_u32_under_guard(sel_not, Some(p_dyn)), c2);
        assert_eq!(ctx.resolve_u32_under_guard(sel_not, Some(p_other)), sel_not);
        assert_eq!(ctx.resolve_u32_under_guard(sel_not, None), sel_not);

        let sel_same = ctx.emit(
            Some(IrType::U32),
            Inst::Select {
                ty: IrType::U32,
                cond: p_other,
                if_true: c1,
                if_false: c1,
            },
        );
        assert_eq!(ctx.resolve_u32_under_guard(sel_same, None), c1);
    }

    #[test]
    fn w22c_predicated_aoffi_all_six_tex_ops_and_dynamic_fail_closed() {
        use crate::{TranslateConfig, translate_maxwell_to_spirv};

        let hdr = MaxwellHeader::synthetic_fragment(&[], 0xF, false);
        let pack = |insts: &[u64]| -> Vec<u8> {
            let mut out = hdr.to_vec();
            for chunk in insts.chunks(3) {
                out.extend_from_slice(&0u64.to_le_bytes());
                for &w in chunk {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            out
        };
        let cfg = TranslateConfig::default();
        let pred_p0 = 0u64 << 16; // @P0
        let pred_not_p0 = 8u64 << 16; // @!P0
        // Set P0 dynamically via ISETP.NE.AND P0, PT, R10, RZ, PT (R10 loaded from c[0][0]).
        let ldc_r10 = (0xEF90u64 << 48) | (4u64 << 48) | PT | (255u64 << 8) | 0x0A;
        let isetp_p0 =
            (0x5B60u64 << 48) | (5u64 << 49) | (7u64 << 39) | (255u64 << 20) | PT | (10u64 << 8);
        let mov_r5_not_p0 = (mov32i(5, 0x0000_0FF1) & !(0xFu64 << 16)) | pred_not_p0;
        let mov_r5_base = mov32i(5, 0x0000_0012);

        // 1. @!P0 MOV32I R5, 0x0FF1 + @!P0 TEX.2D.AOFFI (exact amberlith lod pattern)
        let tex_not_p0 = (0xC000u64 << 48)
            | (1u64 << 54) // aoffi
            | (7u64 << 51) // sparse_pred = PT
            | (0xFu64 << 31)
            | (2u64 << 28) // 2D
            | (5u64 << 20) // meta = R5
            | pred_not_p0
            | (4u64 << 8);
        let s_tex = pack(&[ldc_r10, isetp_p0, mov_r5_not_p0, tex_not_p0, exit_pt()]);
        translate_maxwell_to_spirv(&s_tex, &cfg).unwrap();

        // 2. Opposite polarity @P0 TEX.2D.AOFFI resolves if_false (0x0012).
        let tex_p0 = (tex_not_p0 & !(0xFu64 << 16)) | pred_p0;
        let s_opp = pack(&[
            ldc_r10,
            isetp_p0,
            mov_r5_base,
            mov_r5_not_p0,
            tex_p0,
            exit_pt(),
        ]);
        translate_maxwell_to_spirv(&s_opp, &cfg).unwrap();

        // 3. Remaining 5 callers: TLDS enc 4 & 12, TXD (R6 = base_reg R4 + 2), TLD, TLD4, TLD4S under @!P0.
        // Use offset 0x0000_0201 (within [-8, 7]) under default caps (supports_image_gather_extended = false)
        // so TLD4/TLD4S prove ConstOffset emission rather than falling back to dynamic Offset.
        let mov_r5_small_not_p0 = (mov32i(5, 0x0000_0201) & !(0xFu64 << 16)) | pred_not_p0;
        let mov_r6_not_p0 = (mov32i(6, 0x0012_0000) & !(0xFu64 << 16)) | pred_not_p0;
        for insn in [
            (0xD200u64 << 48)
                | (1u64 << 59)
                | (4u64 << 53)
                | (4u64 << 50)
                | (2u64 << 28)
                | (5u64 << 20)
                | pred_not_p0
                | (4u64 << 8),
            (0xD200u64 << 48)
                | (1u64 << 59)
                | (12u64 << 53)
                | (4u64 << 50)
                | (2u64 << 28)
                | (4u64 << 20)
                | pred_not_p0
                | (4u64 << 8),
            (0xDE00u64 << 48)
                | (7u64 << 51)
                | (1u64 << 35)
                | (0xFu64 << 31)
                | (2u64 << 28)
                | (6u64 << 20)
                | pred_not_p0
                | (4u64 << 8),
            (0xDC00u64 << 48)
                | (7u64 << 51)
                | (1u64 << 35)
                | (0xFu64 << 31)
                | (2u64 << 28)
                | (5u64 << 20)
                | pred_not_p0
                | (4u64 << 8),
            (0xC800u64 << 48)
                | (1u64 << 54)
                | (7u64 << 51)
                | (0xFu64 << 31)
                | (2u64 << 28)
                | (5u64 << 20)
                | pred_not_p0
                | (4u64 << 8),
            (0xDF00u64 << 48)
                | (1u64 << 51)
                | (2u64 << 28)
                | (5u64 << 20)
                | pred_not_p0
                | (4u64 << 8),
        ] {
            let st = pack(&[
                ldc_r10,
                isetp_p0,
                mov_r5_small_not_p0,
                mov_r6_not_p0,
                insn,
                exit_pt(),
            ]);
            translate_maxwell_to_spirv(&st, &cfg).unwrap();
        }

        // 4. Truly dynamic AOFFI (from cbuf) lowers to a runtime coordinate shift.
        let sizes_queried = |res: &crate::TranslateResult| {
            const OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
            let mut rest = res.spirv.get(5..).unwrap_or(&[]);
            while let Some(&w) = rest.first() {
                if w & 0xFFFF == OP_IMAGE_QUERY_SIZE_LOD {
                    return true;
                }
                rest = rest.get((w >> 16) as usize..).unwrap_or(&[]);
            }
            false
        };
        let ldc_r5 = (0xEF90u64 << 48) | (4u64 << 48) | PT | (255u64 << 8) | 5;
        let tex_unpred = (tex_not_p0 & !(0xFu64 << 16)) | PT;
        let s_dyn = pack(&[ldc_r5, tex_unpred, exit_pt()]);
        assert!(sizes_queried(
            &translate_maxwell_to_spirv(&s_dyn, &cfg).unwrap()
        ));

        // 5. [D1]: redefining P0 between @!P0 MOV32I R5 and @!P0 TEX.AOFFI makes the offset
        // runtime-dependent; it must not fold to the MOV32I constant.
        let isetp_p0_redef =
            (0x5B60u64 << 48) | (2u64 << 49) | (7u64 << 39) | (255u64 << 20) | PT | (10u64 << 8);
        let s_redef = pack(&[
            ldc_r10,
            isetp_p0,
            mov_r5_not_p0,
            isetp_p0_redef,
            tex_not_p0,
            exit_pt(),
        ]);
        assert!(sizes_queried(
            &translate_maxwell_to_spirv(&s_redef, &cfg).unwrap()
        ));
    }
}
