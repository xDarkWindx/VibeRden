//! Maxwell `SM_53` SASS frontend (bundle reader, decoder, and SSA IR lowering).

pub mod bundle;
mod cfg;
pub mod decode;
pub mod lower;
mod lower_fp_ext;
mod lower_int_ext;
mod lower_stage2;

pub use bundle::{DecodedWord, decode_bundles, pack_bundles};
pub use decode::{MaxwellInsn, MaxwellOpcode, MaxwellPredicate, decode_instruction};
pub use lower::{MaxwellLowerOutput, lower_maxwell};
