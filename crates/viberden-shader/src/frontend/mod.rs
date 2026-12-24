//! Guest shader frontends lowering architecture-specific bytecode into the Ampere-superset IR.

pub mod ampere;
pub mod maxwell;
mod scaled_index;
pub(crate) mod structurize;
