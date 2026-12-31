//! Maxwell `SM_53` SASS frontend (bundle reader, decoder, and SSA IR lowering).

pub mod bundle;
mod cfg;
pub mod decode;
pub mod jump_table;
pub mod lower;
mod lower_bitfield;
mod lower_conv;
mod lower_fp;
mod lower_fp16;
mod lower_fp_ext;
mod lower_int;
mod lower_int_ext;
mod lower_io;
mod lower_mem;
mod lower_ptr_table;
mod lower_quad;
mod lower_stage2;
mod lower_surface;
mod lower_tex;
mod lower_warp;
mod passthrough;
mod reg_origin;

pub use bundle::{DecodedWord, decode_bundles, pack_bundles};
pub use decode::{
    GlobalAtomDesc, GlobalAtomOp, GlobalAtomSize, GlobalLoadCache, GlobalMemAddr, GlobalMemSize,
    GlobalStoreCache, LdgDesc, MaxwellInsn, MaxwellOpcode, MaxwellPredicate, StgDesc, TexsDesc,
    TexsLodMode, TexsPrecision, TexsTarget, decode_global_atom, decode_instruction, decode_ldg,
    decode_stg, decode_texs,
};
pub use jump_table::{JumpTable, attach_jump_tables};
pub use lower::{MaxwellLowerOutput, lower_maxwell};
pub(crate) use reg_origin::mark_sized_buffers;
