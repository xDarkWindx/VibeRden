//! Ampere-superset pure SSA IR (`docs/architecture.md` §8.3).

pub mod pass;

pub use pass::{
    IrPassBudget, IrPassWatchdog, MemoCache, WatchdogReport, collect_resources, trace_cbuf_origin,
};

use std::collections::BTreeMap;

use crate::contract::ShaderStage;
use crate::header::PixelImap;

/// Value types in the Ampere-superset SSA IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrType {
    U1,
    U32,
    F32,
    U64,
    Vec4F32,
}

/// Dense SSA value identifier within an [`IrProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

/// Dense basic-block identifier within an [`IrProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

/// Logical shader attribute slot and scalar component (`0..4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AttrId {
    /// Built-in clip-space position (`gl_Position` / `gl_FragCoord`), component `0..4`.
    Position(u8),
    /// Generic vertex/varying attribute `(location: 0..32, component: 0..4)`.
    Generic(u8, u8),
    /// Fragment color attachment `(render_target: 0..8, component: 0..4)`.
    ColorTarget(u8, u8),
}

/// Comparison predicate for `CmpF32` and `CmpU32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Pure SSA IR instruction (Ampere superset).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Inst {
    ConstU32(u32),
    /// IEEE-754 `f32` bit pattern stored as `u32` for deterministic `Eq`/`Hash`.
    ConstF32(u32),
    ConstBool(bool),
    LoadAttr {
        attr: AttrId,
    },
    StoreAttr {
        attr: AttrId,
        value: ValueId,
    },
    LoadCbuf {
        binding: u32,
        byte_offset: u32,
    },
    FAdd(ValueId, ValueId),
    FMul(ValueId, ValueId),
    FFma(ValueId, ValueId, ValueId),
    FNeg(ValueId),
    FAbs(ValueId),
    IAdd(ValueId, ValueId),
    ISub(ValueId, ValueId),
    IMul(ValueId, ValueId),
    BitAnd(ValueId, ValueId),
    BitOr(ValueId, ValueId),
    BitXor(ValueId, ValueId),
    BitNot(ValueId),
    LogicalNot(ValueId),
    LogicalAnd(ValueId, ValueId),
    LogicalOr(ValueId, ValueId),
    LogicalXor(ValueId, ValueId),
    Select {
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
        ty: IrType,
    },
    CmpF32 {
        op: CmpOp,
        ordered: bool,
        lhs: ValueId,
        rhs: ValueId,
    },
    CmpU32 {
        op: CmpOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
    },
    BitcastU32ToF32(ValueId),
    BitcastF32ToU32(ValueId),
    /// SSA join node merging predecessor values at a CFG merge block (`OpPhi`).
    Phi {
        ty: IrType,
        incoming: Vec<(BlockId, ValueId)>,
    },
    /// Fragment discard (`KIL` -> SPIR-V `OpKill`; block terminator).
    Discard,
    /// Unconditional branch to `BlockId` (block terminator).
    Branch(BlockId),
    /// Structured conditional branch with explicit SPIR-V merge target (block terminator).
    CondBranch {
        cond: ValueId,
        true_block: BlockId,
        false_block: BlockId,
        merge_block: BlockId,
    },
    /// Function return (block terminator).
    Return,
}

impl Inst {
    /// Returns true if this instruction terminates a basic block.
    #[must_use]
    pub const fn is_terminator(&self) -> bool {
        matches!(
            self,
            Self::Discard | Self::Branch(_) | Self::CondBranch { .. } | Self::Return
        )
    }
}

/// One SSA instruction node with its assigned [`ValueId`] and optional result [`IrType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstNode {
    pub id: ValueId,
    pub ty: Option<IrType>,
    pub inst: Inst,
}

/// Basic block containing a linear list of SSA [`InstNode`]s ending in a terminator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub id: BlockId,
    pub insts: Vec<InstNode>,
}

/// Constant buffer binding usage summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CbufBinding {
    pub binding: u32,
    pub max_byte_offset: u32,
}

/// Reserved metadata for Ampere/Switch 2 bindless, storage, and BDA pointer tracking (§8.3).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BindlessMeta {
    pub uses_buffer_device_address: bool,
    pub uses_descriptor_indexing: bool,
    pub storage_buffers: Vec<u32>,
    pub dynamic_pointer_tables: u32,
}

/// Summary of all shader I/O and descriptor resources used by an [`IrProgram`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResourceInfo {
    pub cbufs: Vec<CbufBinding>,
    pub input_attrs: Vec<AttrId>,
    pub output_attrs: Vec<AttrId>,
    /// Per-generic-slot interpolation mode for fragment shader inputs (`Location -> PixelImap`).
    pub input_generic_imap: BTreeMap<u8, PixelImap>,
    pub uses_discard: bool,
    pub bindless: BindlessMeta,
}

/// Complete SSA IR program for a single shader entry point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrProgram {
    pub stage: ShaderStage,
    pub blocks: Vec<Block>,
    pub resources: ResourceInfo,
    next_value_id: u32,
    next_block_id: u32,
}

impl IrProgram {
    /// Creates an empty IR program for `stage` with no blocks.
    #[must_use]
    pub fn new(stage: ShaderStage) -> Self {
        Self {
            stage,
            blocks: Vec::new(),
            resources: ResourceInfo::default(),
            next_value_id: 0,
            next_block_id: 0,
        }
    }

    /// Reserves a fresh [`BlockId`] without appending the block to `blocks` yet.
    pub fn reserve_block_id(&mut self) -> BlockId {
        let id = BlockId(self.next_block_id);
        self.next_block_id = self.next_block_id.saturating_add(1);
        id
    }

    /// Appends a previously reserved [`BlockId`] to `blocks` in topological emission order.
    pub fn push_block(&mut self, id: BlockId) {
        self.blocks.push(Block {
            id,
            insts: Vec::new(),
        });
    }

    /// Appends a new empty basic block and returns its [`BlockId`].
    pub fn new_block(&mut self) -> BlockId {
        let id = self.reserve_block_id();
        self.push_block(id);
        id
    }

    /// Appends an SSA instruction to `block_id` and returns its [`ValueId`].
    pub fn emit(&mut self, block_id: BlockId, ty: Option<IrType>, inst: Inst) -> ValueId {
        let id = ValueId(self.next_value_id);
        self.next_value_id = self.next_value_id.saturating_add(1);
        if let Some(block) = self.blocks.iter_mut().find(|b| b.id == block_id) {
            block.insts.push(InstNode { id, ty, inst });
        }
        id
    }

    /// Total number of SSA instruction nodes across all basic blocks.
    #[must_use]
    pub fn node_count(&self) -> u32 {
        let total: usize = self.blocks.iter().map(|b| b.insts.len()).sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    /// Looks up an [`InstNode`] by its [`ValueId`].
    #[must_use]
    pub fn get_inst(&self, value: ValueId) -> Option<&InstNode> {
        for block in &self.blocks {
            for node in &block.insts {
                if node.id == value {
                    return Some(node);
                }
            }
        }
        None
    }

    /// Returns whether `block_id` already ends in a terminator instruction.
    #[must_use]
    pub fn is_block_terminated(&self, block_id: BlockId) -> bool {
        self.blocks
            .iter()
            .find(|b| b.id == block_id)
            .and_then(|b| b.insts.last())
            .is_some_and(|n| n.inst.is_terminator())
    }
}
