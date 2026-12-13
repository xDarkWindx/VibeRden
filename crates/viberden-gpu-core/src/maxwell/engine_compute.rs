//! Fail-closed Maxwell Compute (`0xB1C0`) register bank.
//!
//! Register word offsets verified against `Vibeden/src/video_core/engines/kepler_compute.h:90,
//! 409-416`. Accepts setup register writes (such as `deko3d`'s `dkQueueCreate` pool and
//! bindless-CB initialization on subchannel 1) while failing closed on compute launches, inline
//! I2M uploads, and out-of-range methods.

use super::{EngineMethodDispatch, GpuExecError, RegisterBank};

/// Number of 32-bit register words in Maxwell Compute (`0xB1C0`).
pub const MAXWELL_COMPUTE_REG_COUNT: usize = 0x0CF8;

/// Number of 64-bit dirty-bitmap words covering [`MAXWELL_COMPUTE_REG_COUNT`] (`3320.div_ceil(64)`).
pub const MAXWELL_COMPUTE_DIRTY_WORDS: usize = 52;

/// Maxwell Compute (`0xB1C0`) register word offsets (`byte_offset / 4`).
pub mod maxwell_compute_reg {
    /// `exec_upload` (`0x01B0 / 4`).
    pub const I2M_LAUNCH_EXEC: u16 = 0x006C;
    /// `data_upload` (`0x01B4 / 4`).
    pub const I2M_LOAD_INLINE_DATA: u16 = 0x006D;
    /// `launch_desc_loc` (`0x02B4 / 4`).
    pub const LAUNCH_DESC_ADDRESS: u16 = 0x00AD;
    /// `launch` (`0x02BC / 4`).
    pub const LAUNCH: u16 = 0x00AF;
    /// `tsc` (texture sampler pool) base (`0x155C / 4`).
    pub const TEX_SAMPLER_BASE: u16 = 0x0557;
    /// `tic` (texture header pool) base (`0x1574 / 4`).
    pub const TEX_HEADER_BASE: u16 = 0x055D;
    /// `code_loc` (program region) base (`0x1608 / 4`).
    pub const PROGRAM_REGION_BASE: u16 = 0x0582;
    /// `tex_cb_index` (`0x2608 / 4`).
    pub const BINDLESS_TEXTURE_CONST_BUFFER_SLOT: u16 = 0x0982;
}

/// Pure fail-closed Maxwell Compute (`0xB1C0`) engine owning its `0x0CF8`-word [`RegisterBank`].
#[derive(Debug, Clone, Default)]
pub struct MaxwellComputeEngine {
    regs: RegisterBank<MAXWELL_COMPUTE_REG_COUNT, MAXWELL_COMPUTE_DIRTY_WORDS>,
}

impl MaxwellComputeEngine {
    /// Creates a clean Maxwell Compute register bank with all registers zeroed.
    #[must_use]
    pub fn new() -> Self {
        Self {
            regs: RegisterBank::new(),
        }
    }

    /// Processes a forwarded [`EngineMethodDispatch`] for class `0xB1C0`.
    ///
    /// Persists in-range setup register writes and fails closed on compute launches (`LAUNCH`),
    /// inline I2M uploads (`I2M_LAUNCH_EXEC` / `I2M_LOAD_INLINE_DATA`), and out-of-range methods.
    pub fn call_method(&mut self, dispatch: EngineMethodDispatch) -> Result<(), GpuExecError> {
        if usize::from(dispatch.method) >= MAXWELL_COMPUTE_REG_COUNT {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_reg_oob",
            });
        }
        let _ = self.regs.write(dispatch.method, dispatch.argument)?;
        if dispatch.method == maxwell_compute_reg::LAUNCH {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_launch",
            });
        }
        if dispatch.method == maxwell_compute_reg::I2M_LAUNCH_EXEC
            || dispatch.method == maxwell_compute_reg::I2M_LOAD_INLINE_DATA
        {
            return Err(GpuExecError::UnsupportedOp {
                op: "maxwell_compute_i2m",
            });
        }
        Ok(())
    }

    /// Reads a 32-bit register word, returning `None` if `method >= MAXWELL_COMPUTE_REG_COUNT`.
    #[must_use]
    pub fn read_reg(&self, method: u16) -> Option<u32> {
        if usize::from(method) >= MAXWELL_COMPUTE_REG_COUNT {
            return None;
        }
        Some(self.regs.read(method))
    }
}
