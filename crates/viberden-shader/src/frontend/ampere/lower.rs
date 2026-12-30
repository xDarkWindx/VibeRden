//! Core Ampere `SM_86`/`SM_87` -> Ampere-superset SSA IR lowering context and opcode dispatch.
//!
//! Tracks `R0..254`, `P0..6`, `UR0..62`, and `UP0..6` directly as SSA values (or function-scope
//! [`LocalVar`]s in general CFG mode), with constant-buffer origin propagation across both vector
//! and uniform registers for banks `0..32` (including Ampere `NativeRootTables` banks `24..31`).

use std::collections::{BTreeMap, BTreeSet};

use crate::contract::{
    MAX_UBOS_PER_STAGE, ShaderError, ShaderStage, ShaderUnknownOpcodePolicy, TranslateConfig,
};
use crate::frontend::ampere::cfg;
use crate::frontend::ampere::decode::{
    AmpereGuard, AmpereInsn, AmpereOpKind, Operand, OperandKind, PRED_PT, REG_RZ, UREG_URZ,
    classify, decode_instructions,
};
use crate::frontend::ampere::jump_table;
use crate::frontend::ampere::lower_ptr_array::{ElementPointer, array_index};
use crate::frontend::ampere::lower_ptr_select::GuardedPointer;
use crate::frontend::ampere::passthrough::Passthrough;
use crate::header::MaxwellHeader;
use crate::ir::pass::{IrPassBudget, MemoCache, trace_unique_cbuf_origin};
use crate::ir::{
    BlockId, CbufBinding, CmpOp, GeometryInfo, Inst, IrProgram, IrType, LocalId, PointerArray,
    TessControlInfo, TessEvalInfo, ValueId,
};

/// Result of lowering Ampere `SM_86`/`SM_87` 128-bit SASS bytecode into an [`IrProgram`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmpereLowerOutput {
    pub program: IrProgram,
    pub instructions_decoded: u32,
    pub unknown_opcodes_mitigated: u32,
}

/// Tracked constant-buffer provenance of a GPR or Uniform Register value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CbufOrigin {
    /// Exact 32-bit word `c[bank][byte_offset]`.
    Exact { bank: u32, byte_offset: u32 },
    /// Base word `c[bank][byte_offset]` plus a runtime byte offset.
    Based { bank: u32, byte_offset: u32 },
    /// Bitwise OR of two words from the same constant buffer bank (bindless texture handle pair).
    Pair { bank: u32, first: u32, second: u32 },
}

impl CbufOrigin {
    /// Bank of the values that are not from a constant buffer: offsets into one, and [`Self::ONE`].
    const INDEX_BANK: u32 = u32::MAX;

    /// The constant 1. Multiplying by it keeps a pointer, and the register that holds it is often
    /// written in another block. Not the packed form of any [`PointerArray`], which is odd.
    pub(super) const ONE: Self = Self::Exact {
        bank: Self::INDEX_BANK,
        byte_offset: 0,
    };

    /// Bank where the shader compiler puts the constants it takes out of the program. The offsets
    /// it adds to pointers are there, and no pointer is.
    const COMPILER_BANK: u32 = 1;

    /// Origin of an offset into `array`. Kept with the origins because it has to follow the
    /// register through the control flow the same way.
    fn index(array: PointerArray) -> Option<Self> {
        Some(Self::Exact {
            bank: Self::INDEX_BANK,
            byte_offset: array.pack()?,
        })
    }

    /// The value is, or was computed from, a pointer of an array.
    pub(super) fn is_pointer_array(self) -> bool {
        !self.is_index() && PointerArray::unpack(self.base().1).is_some()
    }

    pub(super) const fn is_index(self) -> bool {
        self.base().0 == Self::INDEX_BANK
    }

    fn as_index(self) -> Option<PointerArray> {
        let (bank, array) = self.base();
        (bank == Self::INDEX_BANK)
            .then(|| PointerArray::unpack(array))
            .flatten()
    }

    /// The value comes from a table in memory, not from the constant buffer itself.
    #[must_use]
    pub(super) const fn is_table_entry(self) -> bool {
        crate::ir::split_table_entry(self.base().1).1.is_some()
    }

    /// Whether the compiler put the value in the program's constants.
    pub(super) const fn is_compiler_constant(self) -> bool {
        self.base().0 == Self::COMPILER_BANK
    }

    #[must_use]
    pub(super) const fn base(self) -> (u32, u32) {
        match self {
            Self::Exact { bank, byte_offset } | Self::Based { bank, byte_offset } => {
                (bank, byte_offset)
            }
            Self::Pair { bank, first, .. } => (bank, first),
        }
    }
}

/// Per-block register/uniform-register origin gen/kill summary for inter-block dataflow.
#[derive(Default)]
pub(super) struct BlockOriginSummary {
    pub(super) gen_regs: BTreeMap<u8, CbufOrigin>,
    pub(super) gen_uregs: BTreeMap<u8, CbufOrigin>,
    pub(super) gen_guarded_regs: BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
    pub(super) gen_guarded_uregs: BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
    pub(super) gen_sole_guarded: BTreeMap<(bool, u8), CbufOrigin>,
    pub(super) killed_regs: BTreeSet<u8>,
    pub(super) killed_uregs: BTreeSet<u8>,
    pub(super) killed_preds: BTreeSet<u8>,
    pub(super) killed_upreds: BTreeSet<u8>,
}

/// Lowers Ampere `SM_86`/`SM_87` 128-bit instruction bytes into an [`IrProgram`].
pub fn lower_ampere(
    header: &MaxwellHeader,
    code: &[u8],
    config: &TranslateConfig,
) -> Result<AmpereLowerOutput, ShaderError> {
    let (raw_code, jump_entries) = jump_table::split_jump_tables(code);
    let insns = decode_instructions(raw_code)?;
    let indirect_branches = jump_table::indirect_branches(&insns, &jump_entries)?;

    if cfg::needs_general_cfg(&insns, config.demote_to_helper_invocation) {
        return cfg::lower_general_cfg(header, &insns, &indirect_branches, config);
    }

    let mut ctx = AmpereLowerCtx::new(header, config);
    ctx.open_passthrough(config.geometry_passthrough);
    let start = ctx.cur_block;
    ctx.init_viewport_mask();
    let mut decoded_count = 0u32;
    let mut terminated = false;

    for insn in &insns {
        decoded_count = decoded_count.saturating_add(1);
        let guard = insn.guard();
        if guard.is_always_false() {
            continue;
        }
        let info = classify(insn.op12());
        match info.kind {
            AmpereOpKind::Nop | AmpereOpKind::Break => {}
            AmpereOpKind::Exit => {
                ctx.emit_fragment_outputs();
                ctx.emit(None, Inst::Return);
                terminated = true;
                break;
            }
            AmpereOpKind::Kill => {
                if header.stage != ShaderStage::Fragment {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere KILL only valid in Fragment stage",
                    });
                }
                if config.demote_to_helper_invocation {
                    let g = ctx.eval_combined_guard(guard, insn.second_pred(), false);
                    ctx.emit_predicated_side_effect(g, |c| {
                        c.emit(None, Inst::Discard);
                    });
                } else {
                    ctx.emit(None, Inst::Discard);
                    terminated = true;
                    break;
                }
            }
            AmpereOpKind::Plain => match ctx.lower_instruction(insn) {
                // A later access may tell where this address points, and only the general path takes
                // more than one pass over the program.
                Err(_) if ctx.origin_missing => {
                    return cfg::lower_general_cfg(header, &insns, &indirect_branches, config);
                }
                lowered => lowered?,
            },
            _ => {
                // Control-flow ops should have taken general CFG path.
                return cfg::lower_general_cfg(header, &insns, &indirect_branches, config);
            }
        }
    }

    if !terminated
        && !ctx
            .program
            .is_block_terminated_for_discard(ctx.cur_block, config.demote_to_helper_invocation)
    {
        ctx.emit_fragment_outputs();
        ctx.emit(None, Inst::Return);
    }

    ctx.copy_vertices_on_exits(start)?;
    let unknown_opcodes_mitigated = ctx.unknown_mitigated;
    Ok(AmpereLowerOutput {
        program: ctx.into_program(),
        instructions_decoded: decoded_count,
        unknown_opcodes_mitigated,
    })
}

#[expect(
    clippy::struct_excessive_bools,
    reason = "independent facts gathered while lowering, not one state"
)]
pub(super) struct AmpereLowerCtx<'a> {
    pub(super) header: &'a MaxwellHeader,
    pub(super) config: &'a TranslateConfig,
    pub(super) program: IrProgram,
    pub(super) cur_block: BlockId,
    pub(super) unknown_mitigated: u32,
    pub(super) use_locals: bool,
    regs: [Option<ValueId>; 255],
    preds: [Option<ValueId>; 7],
    uregs: [Option<ValueId>; 63],
    upreds: [Option<ValueId>; 7],
    reg_locals: [Option<LocalId>; 255],
    pred_locals: [Option<LocalId>; 7],
    ureg_locals: [Option<LocalId>; 63],
    upred_locals: [Option<LocalId>; 7],
    dirty_regs: [bool; 255],
    dirty_preds: [bool; 7],
    dirty_uregs: [bool; 63],
    dirty_upreds: [bool; 7],
    pub(super) reg_origins: BTreeMap<u8, CbufOrigin>,
    pub(super) ureg_origins: BTreeMap<u8, CbufOrigin>,
    guarded_reg_origins: BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
    guarded_ureg_origins: BTreeMap<u8, (AmpereGuard, CbufOrigin)>,
    /// Registers, by `(is uniform, register)`, that have no unconditional origin and were only
    /// written under a guard with a single pointer base (not invalidated by predicate
    /// spills/restores like `P2R` -> `LOP3`).
    pub(super) sole_guarded_origins: BTreeMap<(bool, u8), CbufOrigin>,
    pub(super) cur_guard: AmpereGuard,
    cur_guard_uniform: bool,
    /// Value of the guard, unless the instruction always runs.
    pub(super) cur_condition: Option<ValueId>,
    /// Pointers that registers, by `(is uniform, register)`, hold under a condition of the current
    /// block (`lower_ptr_select`).
    pub(super) guarded_pointers: BTreeMap<(bool, u8), Vec<GuardedPointer>>,
    pub(super) block_written_regs: BTreeSet<u8>,
    pub(super) block_written_uregs: BTreeSet<u8>,
    block_written_preds: BTreeSet<u8>,
    block_written_upreds: BTreeSet<u8>,
    pub(super) probing_origins: bool,
    pub(super) suppress_live_in_cbuf: bool,
    pub(super) origin_missing: bool,
    pub(super) known_ssbos: BTreeSet<(u32, u32)>,
    /// Array element that a value of the current block points into (`lower_ptr_array`).
    pub(super) element_pointers: BTreeMap<ValueId, ElementPointer>,
    /// Locals with the element of each register, by `(is uniform, register)`.
    pub(super) element_locals: BTreeMap<(bool, u8), [LocalId; 2]>,
    bindless_budget: IrPassBudget,
    bindless_memo: MemoCache<CbufBinding>,
    pub(super) passthrough: Option<Passthrough>,
}

fn init_program_metadata(
    program: &mut IrProgram,
    header: &MaxwellHeader,
    config: &TranslateConfig,
) {
    program.compute_local_size = config.compute_local_size;
    program.y_negate = config.y_negate;
    program.resources.local_mem_words = u32::try_from(header.local_memory_size.div_ceil(4))
        .unwrap_or(crate::ir::MAX_LOCAL_MEM_WORDS);
    match header.stage {
        ShaderStage::Geometry => {
            if let Some(output_topology) = header.gs_output_topology() {
                program.geometry = Some(GeometryInfo {
                    input_topology: config.geometry_input_topology,
                    output_topology,
                    max_output_vertices: u32::from(header.gs_max_output_vertices).max(1),
                    invocations: header.gs_invocations(),
                });
            }
        }
        ShaderStage::TessControl => {
            let verts = if header.gs_threads_per_input_primitive != 0 {
                u32::from(header.gs_threads_per_input_primitive)
            } else {
                config.tessellation.output_vertices.max(1)
            };
            program.tess_control = Some(TessControlInfo {
                output_vertices: verts,
            });
        }
        ShaderStage::TessEval => {
            program.tess_eval = Some(TessEvalInfo {
                domain: config.tessellation.domain,
                spacing: config.tessellation.spacing,
                winding: config.tessellation.winding,
                point_mode: config.tessellation.point_mode,
            });
        }
        _ => {}
    }
}

impl<'a> AmpereLowerCtx<'a> {
    pub(super) fn new(header: &'a MaxwellHeader, config: &'a TranslateConfig) -> Self {
        let mut program = IrProgram::new(header.stage);
        init_program_metadata(&mut program, header, config);
        let entry = program.new_block();
        Self {
            header,
            config,
            program,
            cur_block: entry,
            unknown_mitigated: 0,
            use_locals: false,
            regs: [None; 255],
            preds: [None; 7],
            uregs: [None; 63],
            upreds: [None; 7],
            reg_locals: [None; 255],
            pred_locals: [None; 7],
            ureg_locals: [None; 63],
            upred_locals: [None; 7],
            dirty_regs: [false; 255],
            dirty_preds: [false; 7],
            dirty_uregs: [false; 63],
            dirty_upreds: [false; 7],
            reg_origins: BTreeMap::new(),
            ureg_origins: BTreeMap::new(),
            guarded_reg_origins: BTreeMap::new(),
            guarded_ureg_origins: BTreeMap::new(),
            sole_guarded_origins: BTreeMap::new(),
            cur_guard: AmpereGuard::ALWAYS,
            cur_guard_uniform: false,
            cur_condition: None,
            guarded_pointers: BTreeMap::new(),
            block_written_regs: BTreeSet::new(),
            block_written_uregs: BTreeSet::new(),
            block_written_preds: BTreeSet::new(),
            block_written_upreds: BTreeSet::new(),
            probing_origins: false,
            suppress_live_in_cbuf: false,
            origin_missing: false,
            known_ssbos: BTreeSet::new(),
            element_pointers: BTreeMap::new(),
            element_locals: BTreeMap::new(),
            bindless_budget: IrPassBudget::new(config.ir_visit_budget),
            bindless_memo: MemoCache::default(),
            passthrough: None,
        }
    }

    pub(super) fn new_for_cfg(header: &'a MaxwellHeader, config: &'a TranslateConfig) -> Self {
        let mut ctx = Self::new(header, config);
        ctx.use_locals = true;
        ctx
    }

    pub(super) fn into_program(self) -> IrProgram {
        self.program
    }

    pub(super) fn emit(&mut self, ty: Option<IrType>, inst: Inst) -> ValueId {
        self.program.emit(self.cur_block, ty, inst)
    }

    pub(super) fn const_u32(&mut self, v: u32) -> ValueId {
        self.emit(Some(IrType::U32), Inst::ConstU32(v))
    }

    pub(super) fn const_f32(&mut self, bits: u32) -> ValueId {
        self.emit(Some(IrType::F32), Inst::ConstF32(bits))
    }

    pub(super) fn const_bool(&mut self, v: bool) -> ValueId {
        self.emit(Some(IrType::U1), Inst::ConstBool(v))
    }

    pub(super) fn begin_cfg_block(&mut self, entry: cfg::BlockOriginSnapshot) {
        self.regs = [None; 255];
        self.preds = [None; 7];
        self.uregs = [None; 63];
        self.upreds = [None; 7];
        self.dirty_regs = [false; 255];
        self.dirty_preds = [false; 7];
        self.dirty_uregs = [false; 63];
        self.dirty_upreds = [false; 7];
        let guarded = entry.guarded_regs.iter().map(|(r, (_, o))| (r, o));
        let sole = entry.sole_guarded.iter().map(|(&key, o)| (key, o));
        let holders = (entry.regs.iter().chain(guarded)).map(|(&r, o)| ((false, r), o));
        let guarded = entry.guarded_uregs.iter().map(|(r, (_, o))| (r, o));
        let uniform_holders = (entry.uregs.iter().chain(guarded)).map(|(&r, o)| ((true, r), o));
        for (key, _) in holders
            .chain(uniform_holders)
            .chain(sole)
            .filter(|(_, origin)| origin.is_pointer_array())
        {
            self.element_locals(key);
        }
        self.element_pointers.clear();
        self.reg_origins = entry.regs;
        self.ureg_origins = entry.uregs;
        self.guarded_reg_origins = entry.guarded_regs;
        self.guarded_ureg_origins = entry.guarded_uregs;
        self.sole_guarded_origins = entry.sole_guarded;
        self.cur_guard = AmpereGuard::ALWAYS;
        self.cur_guard_uniform = false;
        self.cur_condition = None;
        self.guarded_pointers.clear();
        self.block_written_regs.clear();
        self.block_written_uregs.clear();
        self.block_written_preds.clear();
        self.block_written_upreds.clear();
    }

    pub(super) fn take_block_origin_summary(&self) -> BlockOriginSummary {
        let mut gpr_origins = BTreeMap::new();
        let mut gpr_guarded = BTreeMap::new();
        for &r in &self.block_written_regs {
            if let Some(&o) = self.reg_origins.get(&r) {
                gpr_origins.insert(r, o);
            } else if let Some(&go) = self.guarded_reg_origins.get(&r) {
                gpr_guarded.insert(r, go);
            }
        }
        let mut uniform_origins = BTreeMap::new();
        let mut uniform_guarded = BTreeMap::new();
        for &u in &self.block_written_uregs {
            if let Some(&o) = self.ureg_origins.get(&u) {
                uniform_origins.insert(u, o);
            } else if let Some(&go) = self.guarded_ureg_origins.get(&u) {
                uniform_guarded.insert(u, go);
            }
        }
        BlockOriginSummary {
            gen_regs: gpr_origins,
            gen_uregs: uniform_origins,
            gen_guarded_regs: gpr_guarded,
            gen_guarded_uregs: uniform_guarded,
            gen_sole_guarded: (self.sole_guarded_origins.iter())
                .filter(|((uniform, r), _)| {
                    let written = if *uniform {
                        &self.block_written_uregs
                    } else {
                        &self.block_written_regs
                    };
                    written.contains(r)
                })
                .map(|(&key, &origin)| (key, origin))
                .collect(),
            killed_regs: self.block_written_regs.clone(),
            killed_uregs: self.block_written_uregs.clone(),
            killed_preds: self.block_written_preds.clone(),
            killed_upreds: self.block_written_upreds.clone(),
        }
    }

    pub(super) fn flush_dirty_locals(&mut self) {
        if !self.use_locals {
            return;
        }
        for i in 0..255 {
            if self.dirty_regs.get(i).copied().unwrap_or(false)
                && let Some(val) = self.regs.get(i).copied().flatten()
            {
                let local = self.ensure_reg_local(i);
                self.emit(None, Inst::StoreLocal { local, value: val });
                if let Some(slot) = self.dirty_regs.get_mut(i) {
                    *slot = false;
                }
            }
        }
        for i in 0..7 {
            if self.dirty_preds.get(i).copied().unwrap_or(false)
                && let Some(val) = self.preds.get(i).copied().flatten()
            {
                let local = self.ensure_pred_local(i);
                self.emit(None, Inst::StoreLocal { local, value: val });
                if let Some(slot) = self.dirty_preds.get_mut(i) {
                    *slot = false;
                }
            }
        }
        for i in 0..63 {
            if self.dirty_uregs.get(i).copied().unwrap_or(false)
                && let Some(val) = self.uregs.get(i).copied().flatten()
            {
                let local = self.ensure_ureg_local(i);
                self.emit(None, Inst::StoreLocal { local, value: val });
                if let Some(slot) = self.dirty_uregs.get_mut(i) {
                    *slot = false;
                }
            }
        }
        for i in 0..7 {
            if self.dirty_upreds.get(i).copied().unwrap_or(false)
                && let Some(val) = self.upreds.get(i).copied().flatten()
            {
                let local = self.ensure_upred_local(i);
                self.emit(None, Inst::StoreLocal { local, value: val });
                if let Some(slot) = self.dirty_upreds.get_mut(i) {
                    *slot = false;
                }
            }
        }
    }

    pub(super) fn init_cfg_entry_locals(
        &mut self,
        pc_local: Option<LocalId>,
        first_block: BlockId,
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
        for local in self.reg_locals.into_iter().flatten() {
            self.emit(None, Inst::StoreLocal { local, value: zero });
        }
        for local in self.ureg_locals.into_iter().flatten() {
            self.emit(None, Inst::StoreLocal { local, value: zero });
        }
        for local in self.pred_locals.into_iter().flatten() {
            self.emit(
                None,
                Inst::StoreLocal {
                    local,
                    value: f_val,
                },
            );
        }
        for local in self.upred_locals.into_iter().flatten() {
            self.emit(
                None,
                Inst::StoreLocal {
                    local,
                    value: f_val,
                },
            );
        }
        self.init_viewport_mask();
        self.emit(None, Inst::Branch(first_block));
    }

    fn ensure_reg_local(&mut self, idx: usize) -> LocalId {
        if let Some(id) = self.reg_locals.get(idx).copied().flatten() {
            id
        } else {
            let id = self.program.new_local(IrType::U32);
            if let Some(slot) = self.reg_locals.get_mut(idx) {
                *slot = Some(id);
            }
            id
        }
    }

    fn ensure_pred_local(&mut self, idx: usize) -> LocalId {
        if let Some(id) = self.pred_locals.get(idx).copied().flatten() {
            id
        } else {
            let id = self.program.new_local(IrType::U1);
            if let Some(slot) = self.pred_locals.get_mut(idx) {
                *slot = Some(id);
            }
            id
        }
    }

    fn ensure_ureg_local(&mut self, idx: usize) -> LocalId {
        if let Some(id) = self.ureg_locals.get(idx).copied().flatten() {
            id
        } else {
            let id = self.program.new_local(IrType::U32);
            if let Some(slot) = self.ureg_locals.get_mut(idx) {
                *slot = Some(id);
            }
            id
        }
    }

    fn ensure_upred_local(&mut self, idx: usize) -> LocalId {
        if let Some(id) = self.upred_locals.get(idx).copied().flatten() {
            id
        } else {
            let id = self.program.new_local(IrType::U1);
            if let Some(slot) = self.upred_locals.get_mut(idx) {
                *slot = Some(id);
            }
            id
        }
    }

    // ---- General-purpose registers R0..254 (RZ=255 -> 0) ----

    pub(super) fn read_u32(&mut self, reg: u8) -> ValueId {
        if reg == REG_RZ {
            return self.const_u32(0);
        }
        let idx = usize::from(reg);
        if let Some(v) = self.regs.get(idx).copied().flatten() {
            return v;
        }
        let v = if self.use_locals {
            let local = self.ensure_reg_local(idx);
            self.emit(Some(IrType::U32), Inst::LoadLocal(local))
        } else {
            self.const_u32(0)
        };
        if let Some(slot) = self.regs.get_mut(idx) {
            *slot = Some(v);
        }
        self.load_element((false, reg), v);
        v
    }

    pub(super) fn read_f32(&mut self, reg: u8) -> ValueId {
        let u = self.read_u32(reg);
        self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(u))
    }

    pub(super) fn write_u32(&mut self, reg: u8, val: ValueId, guard: Option<ValueId>) {
        self.write_u32_with_origin(reg, val, guard, None);
    }

    pub(super) fn write_u32_with_origin(
        &mut self,
        reg: u8,
        val: ValueId,
        guard: Option<ValueId>,
        origin: Option<CbufOrigin>,
    ) {
        if reg == REG_RZ {
            return;
        }
        let origin = origin.or_else(|| self.index_origin(val));
        let idx = usize::from(reg);
        let mut kept = None;
        let final_val = if let Some(cond) = guard {
            let old = self.read_u32(reg);
            kept = Some((cond, old));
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
        self.follow_element((false, reg), origin, val, kept, final_val);
        if let Some(slot) = self.regs.get_mut(idx) {
            *slot = Some(final_val);
        }
        if self.use_locals
            && let Some(slot) = self.dirty_regs.get_mut(idx)
        {
            *slot = true;
        }
        self.block_written_regs.insert(reg);
        if let Some(joined) = self.join_guarded_pointer((false, reg), origin, val, kept, final_val)
        {
            self.guarded_reg_origins.remove(&reg);
            self.sole_guarded_origins.remove(&(false, reg));
            self.reg_origins.insert(reg, joined);
            return;
        }
        if guard.is_none() {
            self.guarded_reg_origins.remove(&reg);
            self.sole_guarded_origins.remove(&(false, reg));
            if let Some(orig) = origin {
                self.reg_origins.insert(reg, orig);
            } else {
                self.reg_origins.remove(&reg);
            }
        } else {
            let prev_uncond = self.reg_origins.get(&reg).copied();
            match (prev_uncond, origin) {
                (Some(prev), Some(new_o)) if prev.base() == new_o.base() => {
                    self.guarded_reg_origins.remove(&reg);
                    self.sole_guarded_origins.remove(&(false, reg));
                    if prev != new_o {
                        let (bank, byte_offset) = prev.base();
                        self.reg_origins
                            .insert(reg, CbufOrigin::Based { bank, byte_offset });
                    }
                }
                _ => {
                    self.reg_origins.remove(&reg);
                    if !self.cur_guard_uniform
                        && !self.cur_guard.is_always_true()
                        && let Some(orig) = origin
                    {
                        self.guarded_reg_origins.insert(reg, (self.cur_guard, orig));
                    } else {
                        self.guarded_reg_origins.remove(&reg);
                    }
                    let pointer = origin.filter(|_| !self.cur_guard_uniform);
                    self.track_sole_pointer((false, reg), prev_uncond, pointer);
                }
            }
        }
    }

    pub(super) fn write_f32(&mut self, reg: u8, val: ValueId, guard: Option<ValueId>) {
        if reg == REG_RZ {
            return;
        }
        let bits = self.emit(Some(IrType::U32), Inst::BitcastF32ToU32(val));
        self.write_u32(reg, bits, guard);
    }

    // ---- Uniform registers UR0..62 (URZ=63 -> 0) ----

    pub(super) fn read_ur(&mut self, ureg: u8) -> ValueId {
        if ureg >= UREG_URZ {
            return self.const_u32(0);
        }
        let idx = usize::from(ureg);
        if let Some(v) = self.uregs.get(idx).copied().flatten() {
            return v;
        }
        let v = if self.use_locals {
            let local = self.ensure_ureg_local(idx);
            self.emit(Some(IrType::U32), Inst::LoadLocal(local))
        } else {
            self.const_u32(0)
        };
        if let Some(slot) = self.uregs.get_mut(idx) {
            *slot = Some(v);
        }
        self.load_element((true, ureg), v);
        v
    }

    pub(super) fn write_ur(&mut self, ureg: u8, val: ValueId, guard: Option<ValueId>) {
        self.write_ur_with_origin(ureg, val, guard, None);
    }

    pub(super) fn write_ur_with_origin(
        &mut self,
        ureg: u8,
        val: ValueId,
        guard: Option<ValueId>,
        origin: Option<CbufOrigin>,
    ) {
        if ureg >= UREG_URZ {
            return;
        }
        let origin = origin.or_else(|| self.index_origin(val));
        let idx = usize::from(ureg);
        let mut kept = None;
        let final_val = if let Some(cond) = guard {
            let old = self.read_ur(ureg);
            kept = Some((cond, old));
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
        self.follow_element((true, ureg), origin, val, kept, final_val);
        if let Some(slot) = self.uregs.get_mut(idx) {
            *slot = Some(final_val);
        }
        if self.use_locals
            && let Some(slot) = self.dirty_uregs.get_mut(idx)
        {
            *slot = true;
        }
        self.block_written_uregs.insert(ureg);
        if let Some(joined) = self.join_guarded_pointer((true, ureg), origin, val, kept, final_val)
        {
            self.guarded_ureg_origins.remove(&ureg);
            self.sole_guarded_origins.remove(&(true, ureg));
            self.ureg_origins.insert(ureg, joined);
            return;
        }
        if guard.is_none() {
            self.guarded_ureg_origins.remove(&ureg);
            self.sole_guarded_origins.remove(&(true, ureg));
            if let Some(orig) = origin {
                self.ureg_origins.insert(ureg, orig);
            } else {
                self.ureg_origins.remove(&ureg);
            }
        } else {
            let prev_uncond = self.ureg_origins.get(&ureg).copied();
            match (prev_uncond, origin) {
                (Some(prev), Some(new_o)) if prev.base() == new_o.base() => {
                    self.guarded_ureg_origins.remove(&ureg);
                    self.sole_guarded_origins.remove(&(true, ureg));
                    if prev != new_o {
                        let (bank, byte_offset) = prev.base();
                        self.ureg_origins
                            .insert(ureg, CbufOrigin::Based { bank, byte_offset });
                    }
                }
                _ => {
                    self.ureg_origins.remove(&ureg);
                    if self.cur_guard_uniform
                        && !self.cur_guard.is_always_true()
                        && let Some(orig) = origin
                    {
                        self.guarded_ureg_origins
                            .insert(ureg, (self.cur_guard, orig));
                    } else {
                        self.guarded_ureg_origins.remove(&ureg);
                    }
                    self.track_sole_pointer((true, ureg), prev_uncond, origin);
                }
            }
        }
    }

    // ---- Predicates P0..6 (PT=7 -> true) & Uniform Predicates UP0..6 (UPT=7 -> true) ----

    pub(super) fn read_pred(&mut self, idx: u8, negated: bool) -> ValueId {
        if idx >= PRED_PT {
            return self.const_bool(!negated);
        }
        let slot = usize::from(idx);
        let base = if let Some(v) = self.preds.get(slot).copied().flatten() {
            v
        } else {
            let v = if self.use_locals {
                let local = self.ensure_pred_local(slot);
                self.emit(Some(IrType::U1), Inst::LoadLocal(local))
            } else {
                self.const_bool(false)
            };
            if let Some(entry) = self.preds.get_mut(slot) {
                *entry = Some(v);
            }
            v
        };
        if negated {
            self.emit(Some(IrType::U1), Inst::LogicalNot(base))
        } else {
            base
        }
    }

    pub(super) fn write_pred(&mut self, idx: u8, val: ValueId, guard: Option<ValueId>) {
        if idx >= PRED_PT {
            return;
        }
        let slot = usize::from(idx);
        let final_val = if let Some(cond) = guard {
            let old = self.read_pred(idx, false);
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
        if let Some(entry) = self.preds.get_mut(slot) {
            *entry = Some(final_val);
        }
        if self.use_locals
            && let Some(entry) = self.dirty_preds.get_mut(slot)
        {
            *entry = true;
        }
        self.block_written_preds.insert(idx);
        self.guarded_reg_origins.retain(|_, (g, _)| g.index != idx);
    }

    pub(super) fn read_upred(&mut self, idx: u8, negated: bool) -> ValueId {
        if idx >= PRED_PT {
            return self.const_bool(!negated);
        }
        let slot = usize::from(idx);
        let base = if let Some(v) = self.upreds.get(slot).copied().flatten() {
            v
        } else {
            let v = if self.use_locals {
                let local = self.ensure_upred_local(slot);
                self.emit(Some(IrType::U1), Inst::LoadLocal(local))
            } else {
                self.const_bool(false)
            };
            if let Some(entry) = self.upreds.get_mut(slot) {
                *entry = Some(v);
            }
            v
        };
        if negated {
            self.emit(Some(IrType::U1), Inst::LogicalNot(base))
        } else {
            base
        }
    }

    pub(super) fn write_upred(&mut self, idx: u8, val: ValueId, guard: Option<ValueId>) {
        if idx >= PRED_PT {
            return;
        }
        let slot = usize::from(idx);
        let final_val = if let Some(cond) = guard {
            let old = self.read_upred(idx, false);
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
        if let Some(entry) = self.upreds.get_mut(slot) {
            *entry = Some(final_val);
        }
        if self.use_locals
            && let Some(entry) = self.dirty_upreds.get_mut(slot)
        {
            *entry = true;
        }
        self.block_written_upreds.insert(idx);
        self.guarded_ureg_origins.retain(|_, (g, _)| g.index != idx);
    }

    // ---- Datapath-polymorphic helpers ----

    pub(super) fn write_dst(
        &mut self,
        dst: u8,
        val: ValueId,
        uniform: bool,
        guard: Option<ValueId>,
    ) {
        self.write_dst_with_origin(dst, val, uniform, guard, None);
    }

    pub(super) fn write_dst_with_origin(
        &mut self,
        dst: u8,
        val: ValueId,
        uniform: bool,
        guard: Option<ValueId>,
        origin: Option<CbufOrigin>,
    ) {
        if uniform {
            self.write_ur_with_origin(dst, val, guard, origin);
        } else {
            self.write_u32_with_origin(dst, val, guard, origin);
        }
    }

    pub(super) fn read_pred_dp(&mut self, idx: u8, negated: bool, uniform: bool) -> ValueId {
        if uniform {
            self.read_upred(idx, negated)
        } else {
            self.read_pred(idx, negated)
        }
    }

    pub(super) fn write_pred_dp(
        &mut self,
        idx: u8,
        val: ValueId,
        uniform: bool,
        guard: Option<ValueId>,
    ) {
        if uniform {
            self.write_upred(idx, val, guard);
        } else {
            self.write_pred(idx, val, guard);
        }
    }

    pub(super) fn eval_guard(&mut self, guard: AmpereGuard, uniform: bool) -> Option<ValueId> {
        if guard.is_always_true() {
            None
        } else {
            Some(self.read_pred_dp(guard.index, guard.negated, uniform))
        }
    }

    pub(super) fn eval_combined_pred(&mut self, a: AmpereGuard, b: AmpereGuard) -> ValueId {
        if a.is_always_true() {
            return self.read_pred(b.index, b.negated);
        }
        if b.is_always_true() {
            return self.read_pred(a.index, a.negated);
        }
        let pa = self.read_pred(a.index, a.negated);
        let pb = self.read_pred(b.index, b.negated);
        self.emit(Some(IrType::U1), Inst::LogicalAnd(pa, pb))
    }

    pub(super) fn eval_combined_guard(
        &mut self,
        a: AmpereGuard,
        b: AmpereGuard,
        uniform: bool,
    ) -> Option<ValueId> {
        if a.is_always_true() && b.is_always_true() {
            return None;
        }
        if a.is_always_true() {
            return Some(self.read_pred_dp(b.index, b.negated, uniform));
        }
        if b.is_always_true() {
            return Some(self.read_pred_dp(a.index, a.negated, uniform));
        }
        let pa = self.read_pred_dp(a.index, a.negated, uniform);
        let pb = self.read_pred_dp(b.index, b.negated, uniform);
        Some(self.emit(Some(IrType::U1), Inst::LogicalAnd(pa, pb)))
    }

    pub(super) fn emit_predicated_side_effect<F>(&mut self, guard: Option<ValueId>, mut body: F)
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
            body(self);
            // A demoted KILL leaves the then-block running, so it still branches to the merge.
            if !self.program.is_block_terminated_for_discard(
                self.cur_block,
                self.config.demote_to_helper_invocation,
            ) {
                self.emit(None, Inst::Branch(merge_blk));
            }
            self.program.push_block(merge_blk);
            self.cur_block = merge_blk;
        } else {
            body(self);
        }
    }

    // ---- Constant buffer reads (banks 0..32, incl. Ampere NativeRootTables 24..31) ----

    pub(super) fn read_cbuf_u32(
        &mut self,
        bank: u32,
        byte_offset: u32,
        insn_offset: u32,
    ) -> Result<ValueId, ShaderError> {
        if bank >= MAX_UBOS_PER_STAGE {
            return Err(ShaderError::UnsupportedFeature {
                offset: insn_offset,
                detail: "Ampere constant buffer bank >= 32",
            });
        }
        let skew = byte_offset % 4;
        if skew == 0 {
            return Ok(self.emit(
                Some(IrType::U32),
                Inst::LoadCbuf {
                    binding: bank,
                    byte_offset,
                },
            ));
        }
        let base_off = byte_offset.saturating_sub(skew);
        let lo = self.emit(
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: bank,
                byte_offset: base_off,
            },
        );
        let hi = self.emit(
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: bank,
                byte_offset: base_off.saturating_add(4),
            },
        );
        let sh_r = self.const_u32(skew.saturating_mul(8));
        let sh_l = self.const_u32(32u32.saturating_sub(skew.saturating_mul(8)));
        let lo_part = self.emit(Some(IrType::U32), Inst::ShrU(lo, sh_r));
        let hi_part = self.emit(Some(IrType::U32), Inst::Shl(hi, sh_l));
        Ok(self.emit(Some(IrType::U32), Inst::BitOr(lo_part, hi_part)))
    }

    pub(super) fn eval_operand_u32(
        &mut self,
        op: Operand,
        insn_offset: u32,
    ) -> Result<ValueId, ShaderError> {
        match op.kind {
            OperandKind::Reg(r) => Ok(self.read_u32(r)),
            OperandKind::Ureg(ur) => Ok(self.read_ur(ur)),
            OperandKind::Imm(imm) => Ok(self.const_u32(imm)),
            OperandKind::Cbuf { bank, byte_offset } => {
                self.read_cbuf_u32(bank, byte_offset, insn_offset)
            }
        }
    }

    /// Origin of a value that is not from a constant buffer.
    fn index_origin(&self, value: ValueId) -> Option<CbufOrigin> {
        if let Some(Inst::ConstU32(1)) = self.program.get_inst(value).map(|n| &n.inst) {
            return Some(CbufOrigin::ONE);
        }
        CbufOrigin::index(array_index(&self.program, value)?)
    }

    pub(super) fn is_one(&self, op: Operand) -> bool {
        let origin = match op.kind {
            OperandKind::Imm(imm) => return imm == 1,
            OperandKind::Reg(r) => self.tracked_reg_origin(r),
            OperandKind::Ureg(ur) => self.tracked_ureg_origin(ur),
            OperandKind::Cbuf { .. } => None,
        };
        origin == Some(CbufOrigin::ONE)
    }

    /// Pointer array that `reg` (or uniform register) is an offset into.
    pub(super) fn array_index_in(&self, reg: u8, uniform: bool) -> Option<PointerArray> {
        let origin = if uniform {
            self.tracked_ureg_origin(reg)
        } else {
            self.tracked_reg_origin(reg)
        };
        origin?.as_index()
    }

    /// Returns the cbuf provenance of vector register `reg` under the active instruction guard.
    pub(super) fn reg_origin(&self, reg: u8) -> Option<CbufOrigin> {
        self.tracked_reg_origin(reg).filter(|o| !o.is_index())
    }

    fn tracked_reg_origin(&self, reg: u8) -> Option<CbufOrigin> {
        // Under its condition, the one pointer says more than the two that the register can hold.
        if let Some(origin) = self.guarded_pointer_origin((false, reg)) {
            return Some(origin);
        }
        if let Some(&orig) = self.reg_origins.get(&reg) {
            return Some(orig);
        }
        if !self.cur_guard_uniform
            && !self.cur_guard.is_always_true()
            && let Some(&(g, orig)) = self.guarded_reg_origins.get(&reg)
            && g == self.cur_guard
        {
            return Some(orig);
        }
        self.sole_pointer_origin((false, reg))
    }

    fn sole_pointer_origin(&self, key: (bool, u8)) -> Option<CbufOrigin> {
        if self.cur_guard.is_always_true() {
            return None;
        }
        self.sole_guarded_origins.get(&key).copied()
    }

    /// Returns the cbuf provenance of uniform register `ureg` under the active instruction guard.
    pub(super) fn ureg_origin(&self, ureg: u8) -> Option<CbufOrigin> {
        self.tracked_ureg_origin(ureg).filter(|o| !o.is_index())
    }

    fn tracked_ureg_origin(&self, ureg: u8) -> Option<CbufOrigin> {
        if let Some(origin) = self.guarded_pointer_origin((true, ureg)) {
            return Some(origin);
        }
        if let Some(&orig) = self.ureg_origins.get(&ureg) {
            return Some(orig);
        }
        if self.cur_guard_uniform
            && !self.cur_guard.is_always_true()
            && let Some(&(g, orig)) = self.guarded_ureg_origins.get(&ureg)
            && g == self.cur_guard
        {
            return Some(orig);
        }
        self.sole_pointer_origin((true, ureg))
    }

    pub(super) fn operand_origin(&self, op: Operand) -> Option<CbufOrigin> {
        match op.kind {
            OperandKind::Reg(r) => self.reg_origin(r),
            OperandKind::Ureg(ur) => self.ureg_origin(ur),
            OperandKind::Cbuf { bank, byte_offset } if byte_offset.is_multiple_of(4) => {
                Some(CbufOrigin::Exact { bank, byte_offset })
            }
            _ => None,
        }
    }

    pub(super) fn eval_operand_f32(
        &mut self,
        op: Operand,
        apply_mods: bool,
        insn_offset: u32,
    ) -> Result<ValueId, ShaderError> {
        let raw = self.eval_operand_u32(op, insn_offset)?;
        let mut f = self.emit(Some(IrType::F32), Inst::BitcastU32ToF32(raw));
        if apply_mods {
            if op.abs {
                f = self.emit(Some(IrType::F32), Inst::FAbs(f));
            }
            if op.negate {
                f = self.emit(Some(IrType::F32), Inst::FNeg(f));
            }
        }
        Ok(f)
    }

    /// Resolves a texture handle: `(bank, byte_offset, None)` when it is one constant buffer word,
    /// or `(0, 0, Some(handle))` when it is not and the host binds the bindless texture heap, which
    /// reads the raw `tic | tsc << 20` handle at run time as the hardware does.
    pub(super) fn resolve_tex_handle(
        &mut self,
        val: ValueId,
        tracked: Option<CbufOrigin>,
        insn_offset: u32,
    ) -> Result<(u32, u32, Option<ValueId>), ShaderError> {
        // A handle in a table is not a constant buffer word.
        let tracked = tracked.filter(|origin| !origin.is_table_entry());
        if tracked.is_none()
            && self.config.device_caps.supports_bindless_texture_heap
            && trace_unique_cbuf_origin(
                &self.program,
                val,
                &mut self.bindless_budget,
                &mut self.bindless_memo,
            )?
            .is_none()
        {
            return Ok((0, 0, Some(val)));
        }
        let (bank, off) = self.resolve_cbuf_handle(val, tracked, insn_offset)?;
        Ok((bank, off, None))
    }

    /// Resolves a register or uniform register SSA value to a unique `(cbuf_bank, byte_offset)`.
    pub(super) fn resolve_cbuf_handle(
        &mut self,
        val: ValueId,
        tracked: Option<CbufOrigin>,
        insn_offset: u32,
    ) -> Result<(u32, u32), ShaderError> {
        if let Some(orig) = tracked {
            return match orig {
                CbufOrigin::Exact { bank, byte_offset }
                | CbufOrigin::Based { bank, byte_offset } => Ok((bank, byte_offset)),
                CbufOrigin::Pair {
                    bank,
                    first,
                    second,
                } => {
                    let packed = crate::ir::pack_handle_pair(first, second).ok_or(
                        ShaderError::UnsupportedFeature {
                            offset: insn_offset,
                            detail: "Ampere paired bindless handle offset out of range",
                        },
                    )?;
                    Ok((bank, packed))
                }
            };
        }
        if let Some(cb) = trace_unique_cbuf_origin(
            &self.program,
            val,
            &mut self.bindless_budget,
            &mut self.bindless_memo,
        )? {
            return Ok((cb.binding, cb.max_byte_offset));
        }
        self.origin_missing = true;
        if self.probing_origins {
            return Ok((0, 0));
        }
        Err(ShaderError::UnsupportedFeature {
            offset: insn_offset,
            detail: "Ampere bindless handle or SSBO pointer not resolvable to constant buffer",
        })
    }

    pub(super) fn combine_predicates(
        &mut self,
        cmp: ValueId,
        accum: ValueId,
        bop: u32,
        insn_offset: u32,
    ) -> Result<ValueId, ShaderError> {
        match bop {
            0 => Ok(self.emit(Some(IrType::U1), Inst::LogicalAnd(cmp, accum))),
            1 => Ok(self.emit(Some(IrType::U1), Inst::LogicalOr(cmp, accum))),
            2 => Ok(self.emit(Some(IrType::U1), Inst::LogicalXor(cmp, accum))),
            _ => Err(ShaderError::UnsupportedFeature {
                offset: insn_offset,
                detail: "Ampere unsupported predicate combine op",
            }),
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "16-way IEEE-754 Maxwell/Ampere FP comparison code dispatch"
    )]
    pub(super) fn emit_fp_compare(&mut self, a: ValueId, b: ValueId, code: u32) -> ValueId {
        match code & 0xF {
            0 => self.const_bool(false),
            1 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Lt,
                    ordered: true,
                    lhs: a,
                    rhs: b,
                },
            ),
            2 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: true,
                    lhs: a,
                    rhs: b,
                },
            ),
            3 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Le,
                    ordered: true,
                    lhs: a,
                    rhs: b,
                },
            ),
            4 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Gt,
                    ordered: true,
                    lhs: a,
                    rhs: b,
                },
            ),
            5 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ne,
                    ordered: true,
                    lhs: a,
                    rhs: b,
                },
            ),
            6 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: true,
                    lhs: a,
                    rhs: b,
                },
            ),
            7 => {
                // NUM: both operands are ordered (not NaN)
                let a_ord = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Eq,
                        ordered: true,
                        lhs: a,
                        rhs: a,
                    },
                );
                let b_ord = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Eq,
                        ordered: true,
                        lhs: b,
                        rhs: b,
                    },
                );
                self.emit(Some(IrType::U1), Inst::LogicalAnd(a_ord, b_ord))
            }
            8 => {
                // NAN: either operand is NaN
                let a_nan = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Ne,
                        ordered: false,
                        lhs: a,
                        rhs: a,
                    },
                );
                let b_nan = self.emit(
                    Some(IrType::U1),
                    Inst::CmpF32 {
                        op: CmpOp::Ne,
                        ordered: false,
                        lhs: b,
                        rhs: b,
                    },
                );
                self.emit(Some(IrType::U1), Inst::LogicalOr(a_nan, b_nan))
            }
            9 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Lt,
                    ordered: false,
                    lhs: a,
                    rhs: b,
                },
            ),
            10 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Eq,
                    ordered: false,
                    lhs: a,
                    rhs: b,
                },
            ),
            11 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Le,
                    ordered: false,
                    lhs: a,
                    rhs: b,
                },
            ),
            12 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Gt,
                    ordered: false,
                    lhs: a,
                    rhs: b,
                },
            ),
            13 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ne,
                    ordered: false,
                    lhs: a,
                    rhs: b,
                },
            ),
            14 => self.emit(
                Some(IrType::U1),
                Inst::CmpF32 {
                    op: CmpOp::Ge,
                    ordered: false,
                    lhs: a,
                    rhs: b,
                },
            ),
            _ => self.const_bool(true),
        }
    }

    pub(super) fn emit_int_compare(
        &mut self,
        a: ValueId,
        b: ValueId,
        code: u32,
        signed: bool,
    ) -> ValueId {
        let op = match code & 0x7 {
            0 => return self.const_bool(false),
            1 => CmpOp::Lt,
            2 => CmpOp::Eq,
            3 => CmpOp::Le,
            4 => CmpOp::Gt,
            5 => CmpOp::Ne,
            6 => CmpOp::Ge,
            _ => return self.const_bool(true),
        };
        self.emit(
            Some(IrType::U1),
            Inst::CmpU32 {
                op,
                signed,
                lhs: a,
                rhs: b,
            },
        )
    }

    // ---- Main instruction dispatch ----

    #[expect(
        clippy::too_many_lines,
        reason = "single-level dispatch over Ampere SM86 12-bit opcodes and 9-bit ALU base ops"
    )]
    pub(super) fn lower_instruction(&mut self, insn: &AmpereInsn) -> Result<(), ShaderError> {
        let raw_guard = insn.guard();
        if raw_guard.is_always_false() {
            return Ok(());
        }
        let op = insn.op12();
        let info = classify(op);
        self.cur_guard = raw_guard;
        self.cur_guard_uniform = info.uniform;
        let guard = self.eval_guard(raw_guard, info.uniform);
        self.cur_condition = guard;

        // Exact opcodes checked before ALU base-op dispatch.
        match op {
            // Moves & Uniform Moves
            0x202 | 0x802 | 0xA02 | 0xC02 => return self.lower_mov(insn, guard),
            0x882 | 0xC82 => {
                self.lower_umov(insn, guard);
                return Ok(());
            }
            // Constant buffer loads (vector & uniform, banks 0..32)
            0xB82 => return self.lower_ldc(insn, guard),
            0xAB9 | 0xABB => return self.lower_uldc(insn, guard),
            // Special registers & cross-file moves
            0x919 => return self.lower_s2r(insn, false, guard),
            0x9C3 => return self.lower_s2r(insn, true, guard),
            0x805 => {
                self.lower_cs2r(insn, guard);
                return Ok(());
            }
            0x3C2 => {
                self.lower_r2ur(insn, raw_guard);
                return Ok(());
            }
            0x803 => {
                self.lower_p2r(insn, false, guard);
                return Ok(());
            }
            0x804 => {
                self.lower_r2p(insn, false, guard);
                return Ok(());
            }
            0x883 => {
                self.lower_p2r(insn, true, guard);
                return Ok(());
            }
            0x884 => {
                self.lower_r2p(insn, true, guard);
                return Ok(());
            }
            0x355 | 0x356 | 0x91C | 0x91F => {
                self.lower_bmov(insn, guard);
                return Ok(());
            }
            // Geometry program counter load (`LEPC`) and native exit stub setup/finish
            0x34E => {
                if self.header.stage != ShaderStage::Geometry {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere LEPC only valid in Geometry stage",
                    });
                }
                let dst = u8::try_from(insn.bits(16, 8)).unwrap_or(REG_RZ);
                if insn.bits(24, 8) != 0 || insn.words[1] != 0 || insn.words[2] != 0 || dst == 254
                {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere LEPC unsupported encoding",
                    });
                }
                if dst != REG_RZ {
                    let lo = self.const_u32(insn.offset);
                    let hi = self.const_u32(0);
                    self.write_u32(dst, lo, guard);
                    self.write_u32(dst.saturating_add(1), hi, guard);
                }
                return Ok(());
            }
            0x357 | 0x957 => {
                if self.header.stage != ShaderStage::Geometry {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere geometry exit stub only valid in Geometry stage",
                    });
                }
                if insn.bits(16, 8) != 0 || insn.words[1] != 0 || insn.words[2] != 0 {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere geometry exit stub unsupported encoding",
                    });
                }
                return Ok(());
            }
            // Predicate logic
            0x81C => {
                self.lower_plop3(insn, false, guard);
                return Ok(());
            }
            0x89C => {
                self.lower_plop3(insn, true, guard);
                return Ok(());
            }
            // Warp / Subgroup
            0x806 => return self.lower_vote(insn, false, guard),
            0x886 => return self.lower_vote(insn, true, guard),
            0x389 | 0x589 | 0x989 | 0xF89 => {
                self.lower_shfl(insn, guard);
                return Ok(());
            }
            0x3C4 => return self.lower_redux(insn, guard),
            0x3A1 => {
                self.lower_match(insn, guard);
                return Ok(());
            }
            // Float special exact forms
            0x822 => {
                self.lower_fswzadd(insn, guard);
                return Ok(());
            }
            // Packed float to byte exact form
            0x243 => return self.lower_f2ip_u8(insn, guard),
            // Bit reverse exact form
            0x301 => return self.lower_brev(insn, false, guard),
            // Attributes / Geometry / I/O
            0x321 => return self.lower_ald(insn, guard),
            0x322 => return self.lower_ast(insn, guard),
            0x326 | 0x526 => return self.lower_ipa(insn, guard),
            0x324 | 0x524 | 0x724 | 0x924 | 0xB24 | 0xD24 | 0xF24 => {
                self.lower_out(insn, guard);
                return Ok(());
            }
            0x923 => return self.lower_isberd(insn, guard),
            0x927 => return self.lower_isbewr(insn, guard),
            // Global / Local / Shared Memory & Atomics
            0x381 | 0x981 => return self.lower_ldg(insn, guard),
            0x386 | 0x986 => return self.lower_stg(insn, guard),
            0x3A8 | 0x9A8 | 0x98E => return self.lower_atomg(insn, guard),
            0x983 => return self.lower_ldl(insn, guard),
            0x387 => return self.lower_stl(insn, guard),
            0x984 => return self.lower_lds(insn, guard),
            0x388 => return self.lower_sts(insn, guard),
            0x83B => return self.lower_ldsm(insn, raw_guard),
            0x23A => return self.lower_movm(insn, raw_guard),
            0x23C => return self.lower_hmma(insn, raw_guard),
            0xFAE => return self.lower_ldgsts(insn, guard),
            0x38C => return self.lower_atoms(insn, guard),
            0xF8C => {
                self.lower_atoms_popc(insn, guard);
                return Ok(());
            }
            // Barriers & No-ops
            0x31D | 0xB1D => {
                self.lower_bar(guard);
                return Ok(());
            }
            0x992 => {
                self.lower_membar(insn, guard);
                return Ok(());
            }
            0x9AB => {
                self.emit_predicated_side_effect(guard, |c| {
                    c.emit(None, Inst::MemoryBarrier(crate::ir::BarrierScope::Device));
                });
                return Ok(());
            }
            0x9AF => {
                self.emit_predicated_side_effect(guard, |c| {
                    c.emit(
                        None,
                        Inst::MemoryBarrier(crate::ir::BarrierScope::Workgroup),
                    );
                });
                return Ok(());
            }
            0x918 | 0x91A | 0x348 | 0x748 | 0x948 | 0x942 => return Ok(()),
            // Fragment demote KILL (when demote_to_helper_invocation is active inside CFG)
            0x95B => {
                if self.header.stage != ShaderStage::Fragment {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: insn.offset,
                        detail: "Ampere KILL only valid in Fragment stage",
                    });
                }
                let g = self.eval_combined_guard(raw_guard, insn.second_pred(), false);
                self.emit_predicated_side_effect(g, |c| {
                    c.emit(None, Inst::Discard);
                });
                return Ok(());
            }
            // Textures & Surfaces
            0xB60 | 0xF60 | 0x361 => return self.lower_tex(insn, guard),
            0xB66 | 0xF66 => return self.lower_tld(insn, guard),
            0xB63 | 0xF63 => return self.lower_tld4(insn, guard),
            0xB6C => return self.lower_txd(insn, guard),
            0x370 | 0xB6F => return self.lower_txq(insn, guard),
            0xB69 => return self.lower_tmml(insn, guard),
            0xB97 => return self.lower_suld(insn, guard),
            0xB9B | 0xB9D => return self.lower_sust(insn, guard),
            0x593 | 0x59F => return self.lower_suatom(insn, guard),
            // Packed integer dot product
            0x226 | 0x826 => {
                self.lower_idp(insn, guard);
                return Ok(());
            }
            _ => {}
        }

        // ALU-style 9-bit base-op dispatch (forms 1..=7)
        let form = insn.form();
        if (1..=7).contains(&form) {
            let base = insn.base_op();
            match base {
                // Float ALU (vector + uniform)
                0x020 | 0x056 => return self.lower_fmul(insn, info.uniform, guard),
                0x021 | 0x054 => return self.lower_fadd(insn, info.uniform, guard),
                0x023 | 0x055 => return self.lower_ffma(insn, info.uniform, guard),
                0x009 | 0x050 => return self.lower_fmnmx(insn, info.uniform, guard),
                0x00B | 0x053 => return self.lower_fsetp(insn, info.uniform, guard),
                0x00A | 0x052 => return self.lower_fset(insn, info.uniform, guard),
                0x008 => return self.lower_sel(insn, true, false, guard),
                0x108 => return self.lower_mufu(insn, guard),
                0x10B => {
                    self.lower_fchk(insn, guard);
                    return Ok(());
                }
                // Half-precision FP16x2 ALU
                0x030 => return self.lower_hadd2(insn, guard),
                0x031 => return self.lower_hfma2(insn, guard),
                0x032 => return self.lower_hmul2(insn, guard),
                0x033 => return self.lower_hset2(insn, guard),
                0x034 => return self.lower_hsetp2(insn, guard),
                0x040 => return self.lower_hmnmx2(insn, guard),
                // Integer & Uniform Integer ALU
                0x007 | 0x087 => return self.lower_sel(insn, false, info.uniform, guard),
                0x00C | 0x08C => return self.lower_isetp(insn, info.uniform, guard),
                0x010 | 0x090 => return self.lower_iadd3(insn, info.uniform, guard),
                0x011 | 0x091 => return self.lower_lea(insn, info.uniform, guard),
                0x012 | 0x092 => return self.lower_lop3(insn, info.uniform, guard),
                0x013 | 0x04D => return self.lower_iabs(insn, info.uniform, guard),
                0x016 | 0x096 => return self.lower_prmt(insn, info.uniform, guard),
                0x017 | 0x085 => return self.lower_imnmx(insn, info.uniform, guard),
                0x019 | 0x099 => return self.lower_shf(insn, info.uniform, guard),
                0x01A | 0x09A => return self.lower_sgxt(insn, info.uniform, guard),
                0x01B | 0x09B => return self.lower_bmsk(insn, info.uniform, guard),
                0x024 | 0x0A4 => return self.lower_imad(insn, info.uniform, guard),
                0x025 | 0x0A5 => return self.lower_imad_wide(insn, info.uniform, guard),
                0x027 => return self.lower_imad_hi(insn, guard),
                0x100 | 0x0BD => return self.lower_flo(insn, info.uniform, guard),
                0x101 | 0x0BE => return self.lower_brev(insn, info.uniform, guard),
                0x109 | 0x0BF => return self.lower_popc(insn, info.uniform, guard),
                // Conversions
                0x104 | 0x110 | 0x05B => return self.lower_f2f(insn, info.uniform, guard),
                0x105 | 0x111 | 0x05C => return self.lower_f2i(insn, info.uniform, guard),
                0x106 | 0x112 | 0x045 | 0x05A => return self.lower_i2f(insn, info.uniform, guard),
                0x107 | 0x113 | 0x05D => return self.lower_frnd(insn, info.uniform, guard),
                0x03E | 0x0BA => return self.lower_f2fp(insn, info.uniform, guard),
                0x10A => return self.lower_i2i(insn, guard),
                _ => {}
            }
        }

        // Unknown opcode: enforce ShaderUnknownOpcodePolicy (fail-closed in Exact mode).
        match self.config.unknown_opcode_policy {
            ShaderUnknownOpcodePolicy::Exact => Err(ShaderError::UnknownOpcode {
                offset: insn.offset,
                word: insn.low_u64(),
            }),
            ShaderUnknownOpcodePolicy::ZeroNop => {
                self.unknown_mitigated = self.unknown_mitigated.saturating_add(1);
                Ok(())
            }
        }
    }
}
