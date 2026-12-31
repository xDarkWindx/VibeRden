//! Direct Ampere `SM_86`/`SM_87` 128-bit SASS frontend (decoder, structured CFG builder, and SSA IR lowering).

mod barriers;
mod cfg;
pub mod decode;
mod driver_bank;
pub mod jump_table;
pub mod lower;
mod lower_conv;
mod lower_fp;
mod lower_int;
mod lower_io;
mod lower_mem;
mod lower_ptr_array;
mod lower_ptr_select;
mod lower_ptr_table;
mod lower_tex;
mod passthrough;
mod structurize;

pub use decode::{
    AMPERE_INSN_BYTES, AmpereGuard, AmpereInsn, AmpereOpInfo, AmpereOpKind, HalfOperand, Operand,
    OperandKind, PRED_PT, REG_RZ, UREG_URZ, classify, decode_instructions, extract_half_source,
    extract_source, extract_wide_slot, pack_instructions,
};
pub(crate) use driver_bank::mark_sized_buffers;
pub use jump_table::{AmpereJumpTable, attach_jump_tables, discover_jump_tables};
pub use lower::{AmpereLowerOutput, lower_ampere};
