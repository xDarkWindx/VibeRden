//! Guest shader frontends lowering architecture-specific bytecode into the Ampere-superset IR.

pub mod ampere;
pub mod maxwell;
pub(crate) mod structurize;
