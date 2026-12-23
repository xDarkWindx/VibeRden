//! Single declarative Horizon OS SVC register ABI table shared by A64 and A32 (`#245 [B1]`).
//!
//! Both A64 (`CpuContext`, `X0..X7`) and A32 (`CpuContextA32`, `r0..r7` matching `*64From32`
//! wrappers in Horizon OS) derive all input reading and output writing directly from
//! [`SVC_ABI_TABLE`] via [`SvcRegFile`]. Zero ad-hoc per-SVC A32 switches exist outside this table.

use viberden_types::{CpuContext, CpuContextA32, GuestArch};

use crate::result::ResultCode;
use crate::runner::PendingSvcWriteback;
use crate::svc::SvcId;

/// Logical scalar kind for an SVC input argument or output value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SvcValueKind {
    /// 32-bit unsigned integer (1 register on A64 and A32).
    U32,
    /// 32-bit signed integer (1 register on A64 and A32).
    I32,
    /// Pointer or byte length (`u64` on A64, zero-extended `u32` on A32).
    Usize,
    /// 64-bit unsigned integer (`X[r]` on A64, `(r[lo], r[hi])` on A32).
    U64,
    /// 64-bit signed integer (`X[r]` on A64, `(r[lo], r[hi])` on A32).
    I64,
}

/// Declarative mapping of one logical SVC parameter or return value to A64 and A32 registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SvcRegSlot {
    /// Logical scalar kind.
    pub kind: SvcValueKind,
    /// A64 register index (`0..=7`).
    pub a64_reg: u8,
    /// A32 low (or sole) register index (`0..=7`).
    pub a32_lo: u8,
    /// A32 high register index for 64-bit values (`U64`/`I64`); `None` for 32-bit/`Usize`.
    pub a32_hi: Option<u8>,
}

impl SvcRegSlot {
    /// Helper for a 1-register slot where A64 and A32 use the same register index.
    #[must_use]
    pub const fn same(kind: SvcValueKind, reg: u8) -> Self {
        Self {
            kind,
            a64_reg: reg,
            a32_lo: reg,
            a32_hi: None,
        }
    }

    /// Helper for a 1-register slot where A64 and A32 use different register indices.
    #[must_use]
    pub const fn split_reg(kind: SvcValueKind, a64_reg: u8, a32_reg: u8) -> Self {
        Self {
            kind,
            a64_reg,
            a32_lo: a32_reg,
            a32_hi: None,
        }
    }

    /// Helper for a 64-bit value (`X[a64_reg]` on A64, `(r[a32_lo], r[a32_hi])` on A32).
    #[must_use]
    pub const fn wide(kind: SvcValueKind, a64_reg: u8, a32_lo: u8, a32_hi: u8) -> Self {
        Self {
            kind,
            a64_reg,
            a32_lo,
            a32_hi: Some(a32_hi),
        }
    }
}

/// Complete declarative ABI specification for one Horizon OS [`SvcId`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SvcAbiSpec {
    /// Horizon OS SVC number.
    pub id: SvcId,
    /// Whether this SVC has an A32 (`*64From32`) entry.
    pub a32_supported: bool,
    /// Ordered logical input slots.
    pub inputs: &'static [SvcRegSlot],
    /// Ordered logical output slots.
    pub outputs: &'static [SvcRegSlot],
}

const K_U32: SvcValueKind = SvcValueKind::U32;
const K_I32: SvcValueKind = SvcValueKind::I32;
const K_USIZE: SvcValueKind = SvcValueKind::Usize;
const K_U64: SvcValueKind = SvcValueKind::U64;
const K_I64: SvcValueKind = SvcValueKind::I64;

const OUT_RES: &[SvcRegSlot] = &[SvcRegSlot::same(K_U32, 0)];
const OUT_RES_U32: &[SvcRegSlot] = &[SvcRegSlot::same(K_U32, 0), SvcRegSlot::same(K_U32, 1)];
const OUT_RES_USIZE: &[SvcRegSlot] = &[SvcRegSlot::same(K_U32, 0), SvcRegSlot::same(K_USIZE, 1)];
const OUT_RES_U64: &[SvcRegSlot] = &[SvcRegSlot::same(K_U32, 0), SvcRegSlot::wide(K_U64, 1, 1, 2)];
const OUT_RES_U32_U32: &[SvcRegSlot] = &[
    SvcRegSlot::same(K_U32, 0),
    SvcRegSlot::same(K_U32, 1),
    SvcRegSlot::same(K_U32, 2),
];

/// Single declarative SVC ABI table for all 53 Horizon OS [`SvcId`]s (A64 + A32 `*64From32`).
pub const SVC_ABI_TABLE: &[SvcAbiSpec] = &[
    SvcAbiSpec {
        id: SvcId::SetHeapSize,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 1)],
        outputs: OUT_RES_USIZE,
    },
    SvcAbiSpec {
        id: SvcId::SetMemoryPermission,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_U32, 2),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::SetMemoryAttribute,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_U32, 2),
            SvcRegSlot::same(K_U32, 3),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::MapMemory,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::UnmapMemory,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::QueryMemory,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0), SvcRegSlot::same(K_USIZE, 2)],
        outputs: OUT_RES_U32,
    },
    SvcAbiSpec {
        id: SvcId::ExitProcess,
        a32_supported: true,
        inputs: &[],
        outputs: &[],
    },
    SvcAbiSpec {
        id: SvcId::CreateThread,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
            SvcRegSlot::same(K_USIZE, 3),
            SvcRegSlot::split_reg(K_I32, 4, 0),
            SvcRegSlot::split_reg(K_I32, 5, 4),
        ],
        outputs: OUT_RES_U32,
    },
    SvcAbiSpec {
        id: SvcId::StartThread,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::ExitThread,
        a32_supported: true,
        inputs: &[],
        outputs: &[],
    },
    SvcAbiSpec {
        id: SvcId::SleepThread,
        a32_supported: true,
        inputs: &[SvcRegSlot::wide(K_I64, 0, 0, 1)],
        outputs: &[],
    },
    SvcAbiSpec {
        id: SvcId::GetThreadPriority,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 1)],
        outputs: OUT_RES_U32,
    },
    SvcAbiSpec {
        id: SvcId::SetThreadPriority,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0), SvcRegSlot::same(K_I32, 1)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::GetThreadCoreMask,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 2)],
        outputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_I32, 1),
            SvcRegSlot::wide(K_U64, 2, 2, 3),
        ],
    },
    SvcAbiSpec {
        id: SvcId::SetThreadCoreMask,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_I32, 1),
            SvcRegSlot::wide(K_U64, 2, 2, 3),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::GetCurrentProcessorNumber,
        a32_supported: true,
        inputs: &[],
        outputs: &[SvcRegSlot::same(K_U32, 0)],
    },
    SvcAbiSpec {
        id: SvcId::SignalEvent,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::ClearEvent,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::MapSharedMemory,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
            SvcRegSlot::same(K_U32, 3),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::UnmapSharedMemory,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::CreateTransferMemory,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
            SvcRegSlot::same(K_U32, 3),
        ],
        outputs: OUT_RES_U32,
    },
    SvcAbiSpec {
        id: SvcId::CloseHandle,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::ResetSignal,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::WaitSynchronization,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_I32, 2),
            SvcRegSlot::wide(K_I64, 3, 0, 3),
        ],
        outputs: OUT_RES_U32,
    },
    SvcAbiSpec {
        id: SvcId::CancelSynchronization,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::ArbitrateLock,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_U32, 2),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::ArbitrateUnlock,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::WaitProcessWideKeyAtomic,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_U32, 2),
            SvcRegSlot::wide(K_I64, 3, 3, 4),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::SignalProcessWideKey,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0), SvcRegSlot::same(K_I32, 1)],
        outputs: &[],
    },
    SvcAbiSpec {
        id: SvcId::GetSystemTick,
        a32_supported: true,
        inputs: &[],
        outputs: &[SvcRegSlot::wide(K_U64, 0, 0, 1)],
    },
    SvcAbiSpec {
        id: SvcId::ConnectToNamedPort,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 1)],
        outputs: OUT_RES_U32,
    },
    SvcAbiSpec {
        id: SvcId::SendSyncRequest,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::GetProcessId,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 1)],
        outputs: OUT_RES_U64,
    },
    SvcAbiSpec {
        id: SvcId::GetThreadId,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 1)],
        outputs: OUT_RES_U64,
    },
    SvcAbiSpec {
        id: SvcId::Break,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
        ],
        outputs: &[],
    },
    SvcAbiSpec {
        id: SvcId::OutputDebugString,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0), SvcRegSlot::same(K_USIZE, 1)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::GetInfo,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 1),
            SvcRegSlot::same(K_U32, 2),
            SvcRegSlot::wide(K_U64, 3, 0, 3),
        ],
        outputs: OUT_RES_U64,
    },
    SvcAbiSpec {
        id: SvcId::CreateEvent,
        a32_supported: true,
        inputs: &[],
        outputs: OUT_RES_U32_U32,
    },
    SvcAbiSpec {
        id: SvcId::SendSyncRequestWithUserBuffer,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_U32, 2),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::FlushEntireDataCache,
        a32_supported: true,
        inputs: &[],
        outputs: &[],
    },
    SvcAbiSpec {
        id: SvcId::FlushDataCache,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0), SvcRegSlot::same(K_USIZE, 1)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::MapPhysicalMemory,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0), SvcRegSlot::same(K_USIZE, 1)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::UnmapPhysicalMemory,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0), SvcRegSlot::same(K_USIZE, 1)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::GetResourceLimitLimitValue,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 1), SvcRegSlot::same(K_U32, 2)],
        outputs: OUT_RES_U64,
    },
    SvcAbiSpec {
        id: SvcId::GetResourceLimitCurrentValue,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 1), SvcRegSlot::same(K_U32, 2)],
        outputs: OUT_RES_U64,
    },
    SvcAbiSpec {
        id: SvcId::SetThreadActivity,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_U32, 0), SvcRegSlot::same(K_U32, 1)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::GetThreadContext3,
        a32_supported: true,
        inputs: &[SvcRegSlot::same(K_USIZE, 0), SvcRegSlot::same(K_U32, 1)],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::WaitForAddress,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_U32, 1),
            SvcRegSlot::wide(K_I64, 2, 2, 3),
            SvcRegSlot::wide(K_I64, 3, 4, 5),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::SignalToAddress,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_U32, 1),
            SvcRegSlot::same(K_I32, 2),
            SvcRegSlot::same(K_I32, 3),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::SynchronizePreemptionState,
        a32_supported: true,
        inputs: &[],
        outputs: &[],
    },
    SvcAbiSpec {
        id: SvcId::MapTransferMemory,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
            SvcRegSlot::same(K_U32, 3),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::UnmapTransferMemory,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_USIZE, 2),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::FlushProcessDataCache,
        a32_supported: true,
        inputs: &[
            SvcRegSlot::same(K_U32, 0),
            SvcRegSlot::wide(K_U64, 1, 2, 3),
            SvcRegSlot::wide(K_U64, 2, 1, 4),
        ],
        outputs: OUT_RES,
    },
    SvcAbiSpec {
        id: SvcId::SetGpuMemoryAttribute,
        a32_supported: false,
        inputs: &[
            SvcRegSlot::same(K_USIZE, 0),
            SvcRegSlot::same(K_USIZE, 1),
            SvcRegSlot::same(K_U32, 2),
            SvcRegSlot::same(K_U32, 3),
        ],
        outputs: OUT_RES,
    },
];

#[expect(
    clippy::indexing_slicing,
    reason = "const LUT initialization bounded by SVC_ABI_TABLE.len() and u8 index in 0..256"
)]
const SVC_ABI_LUT: [Option<usize>; 256] = {
    let mut lut = [None; 256];
    let mut i = 0;
    while i < SVC_ABI_TABLE.len() {
        lut[SVC_ABI_TABLE[i].id.as_u8() as usize] = Some(i);
        i += 1;
    }
    lut
};

/// Looks up the declarative [`SvcAbiSpec`] for `id` in [`SVC_ABI_TABLE`] in O(1) time.
#[must_use]
pub fn svc_abi_spec(id: SvcId) -> Option<&'static SvcAbiSpec> {
    SVC_ABI_LUT
        .get(usize::from(id.as_u8()))
        .copied()
        .flatten()
        .and_then(|idx| SVC_ABI_TABLE.get(idx))
}

/// Zero-cost register-file abstraction shared by [`CpuContext`] (A64) and [`CpuContextA32`] (A32).
pub trait SvcRegFile {
    /// Guest execution architecture.
    fn guest_arch(&self) -> GuestArch;

    /// Reads one logical SVC slot according to this architecture's ABI rules.
    fn read_slot(&self, slot: SvcRegSlot) -> u64;

    /// Writes one logical SVC slot according to this architecture's ABI rules.
    fn write_slot(&mut self, slot: SvcRegSlot, value: u64);

    /// Writes a Horizon [`ResultCode`] into the primary result register (`W0` / `r0`).
    fn set_result_code(&mut self, rc: ResultCode);
}

impl SvcRegFile for CpuContext {
    fn guest_arch(&self) -> GuestArch {
        GuestArch::A64
    }

    fn read_slot(&self, slot: SvcRegSlot) -> u64 {
        let raw = self.gpr(slot.a64_reg).unwrap_or(0);
        match slot.kind {
            SvcValueKind::U32 | SvcValueKind::I32 => {
                let [b0, b1, b2, b3, ..] = raw.to_le_bytes();
                u64::from(u32::from_le_bytes([b0, b1, b2, b3]))
            }
            SvcValueKind::Usize | SvcValueKind::U64 | SvcValueKind::I64 => raw,
        }
    }

    fn write_slot(&mut self, slot: SvcRegSlot, value: u64) {
        let encoded = match slot.kind {
            SvcValueKind::U32 | SvcValueKind::I32 => {
                let [b0, b1, b2, b3, ..] = value.to_le_bytes();
                u64::from(u32::from_le_bytes([b0, b1, b2, b3]))
            }
            SvcValueKind::Usize | SvcValueKind::U64 | SvcValueKind::I64 => value,
        };
        let _ = self.set_gpr(slot.a64_reg, encoded);
    }

    fn set_result_code(&mut self, rc: ResultCode) {
        let _ = self.set_gpr(0, u64::from(rc.raw()));
    }
}

impl SvcRegFile for CpuContextA32 {
    fn guest_arch(&self) -> GuestArch {
        GuestArch::A32
    }

    fn read_slot(&self, slot: SvcRegSlot) -> u64 {
        let lo = u64::from(self.r.get(usize::from(slot.a32_lo)).copied().unwrap_or(0));
        match (slot.kind, slot.a32_hi) {
            (SvcValueKind::U64 | SvcValueKind::I64, Some(hi_reg)) => {
                let hi = u64::from(self.r.get(usize::from(hi_reg)).copied().unwrap_or(0));
                lo.wrapping_add(hi << 32)
            }
            _ => lo,
        }
    }

    fn write_slot(&mut self, slot: SvcRegSlot, value: u64) {
        let bytes = value.to_le_bytes();
        let lo = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if let Some(dst) = self.r.get_mut(usize::from(slot.a32_lo)) {
            *dst = lo;
        }
        if matches!(slot.kind, SvcValueKind::U64 | SvcValueKind::I64)
            && let Some(hi_reg) = slot.a32_hi
        {
            let hi = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            if let Some(dst) = self.r.get_mut(usize::from(hi_reg)) {
                *dst = hi;
            }
        }
    }

    fn set_result_code(&mut self, rc: ResultCode) {
        self.r[0] = rc.raw();
    }
}

/// Reads all declared input slots of `spec` from `regs` into a fixed `[u64; 6]` buffer.
#[must_use]
pub fn read_svc_inputs<R: SvcRegFile>(spec: &SvcAbiSpec, regs: &R) -> [u64; 6] {
    let mut out = [0_u64; 6];
    for (slot, dst) in spec.inputs.iter().zip(out.iter_mut()) {
        *dst = regs.read_slot(*slot);
    }
    out
}

/// Writes declared output values of `spec` into `regs`.
pub fn write_svc_outputs<R: SvcRegFile>(spec: &SvcAbiSpec, regs: &mut R, values: &[u64]) {
    for (slot, &val) in spec.outputs.iter().zip(values.iter()) {
        regs.write_slot(*slot, val);
    }
}

/// Applies a deferred [`PendingSvcWriteback`] to an A32 thread context upon wakeup.
///
/// - `WaitSync`: writes `r[0] = wait_result` and `r[1] = wait_index.unwrap_or(u32::MAX)`.
/// - `ResultOnly`: writes only `r[0] = wait_result`, preserving `r[1]` intact.
/// - `None`: no-op.
/// - `ThreadContext`: no-op, only the runner has the registers of the other thread.
pub fn apply_pending_writeback_a32(
    ctx: &mut CpuContextA32,
    wb: PendingSvcWriteback,
    wait_result: ResultCode,
    wait_index: Option<u32>,
) {
    match wb {
        PendingSvcWriteback::None | PendingSvcWriteback::ThreadContext { .. } => {}
        PendingSvcWriteback::WaitSync => {
            ctx.r[0] = wait_result.raw();
            ctx.r[1] = wait_index.unwrap_or(u32::MAX);
        }
        PendingSvcWriteback::ResultOnly => {
            ctx.r[0] = wait_result.raw();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-Rust data fixture transcribed from `Vibeden/src/core/hle/kernel/svc.cpp`
    /// `SvcWrap_*64From32` wrappers (`#245 [B1]`).
    struct Wrapper64From32Fixture {
        id: SvcId,
        in_regs: &'static [(u8, Option<u8>)],
        out_regs: &'static [(u8, Option<u8>)],
    }

    const VIBEDEN_64FROM32_FIXTURE: &[Wrapper64From32Fixture] = &[
        Wrapper64From32Fixture {
            id: SvcId::SetHeapSize,
            in_regs: &[(1, None)],
            out_regs: &[(0, None), (1, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SetMemoryPermission,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SetMemoryAttribute,
            in_regs: &[(0, None), (1, None), (2, None), (3, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::MapMemory,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::UnmapMemory,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::QueryMemory,
            in_regs: &[(0, None), (2, None)],
            out_regs: &[(0, None), (1, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::ExitProcess,
            in_regs: &[],
            out_regs: &[],
        },
        Wrapper64From32Fixture {
            id: SvcId::CreateThread,
            in_regs: &[(1, None), (2, None), (3, None), (0, None), (4, None)],
            out_regs: &[(0, None), (1, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::StartThread,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::ExitThread,
            in_regs: &[],
            out_regs: &[],
        },
        Wrapper64From32Fixture {
            id: SvcId::SleepThread,
            in_regs: &[(0, Some(1))],
            out_regs: &[],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetThreadPriority,
            in_regs: &[(1, None)],
            out_regs: &[(0, None), (1, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SetThreadPriority,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetThreadCoreMask,
            in_regs: &[(2, None)],
            out_regs: &[(0, None), (1, None), (2, Some(3))],
        },
        Wrapper64From32Fixture {
            id: SvcId::SetThreadCoreMask,
            in_regs: &[(0, None), (1, None), (2, Some(3))],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetCurrentProcessorNumber,
            in_regs: &[],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SignalEvent,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::ClearEvent,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::MapSharedMemory,
            in_regs: &[(0, None), (1, None), (2, None), (3, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::UnmapSharedMemory,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::CreateTransferMemory,
            in_regs: &[(1, None), (2, None), (3, None)],
            out_regs: &[(0, None), (1, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::CloseHandle,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::ResetSignal,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::WaitSynchronization,
            in_regs: &[(1, None), (2, None), (0, Some(3))],
            out_regs: &[(0, None), (1, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::CancelSynchronization,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::ArbitrateLock,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::ArbitrateUnlock,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::WaitProcessWideKeyAtomic,
            in_regs: &[(0, None), (1, None), (2, None), (3, Some(4))],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SignalProcessWideKey,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetSystemTick,
            in_regs: &[],
            out_regs: &[(0, Some(1))],
        },
        Wrapper64From32Fixture {
            id: SvcId::ConnectToNamedPort,
            in_regs: &[(1, None)],
            out_regs: &[(0, None), (1, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SendSyncRequest,
            in_regs: &[(0, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetProcessId,
            in_regs: &[(1, None)],
            out_regs: &[(0, None), (1, Some(2))],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetThreadId,
            in_regs: &[(1, None)],
            out_regs: &[(0, None), (1, Some(2))],
        },
        Wrapper64From32Fixture {
            id: SvcId::Break,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[],
        },
        Wrapper64From32Fixture {
            id: SvcId::OutputDebugString,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetInfo,
            in_regs: &[(1, None), (2, None), (0, Some(3))],
            out_regs: &[(0, None), (1, Some(2))],
        },
        Wrapper64From32Fixture {
            id: SvcId::CreateEvent,
            in_regs: &[],
            out_regs: &[(0, None), (1, None), (2, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SendSyncRequestWithUserBuffer,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::FlushEntireDataCache,
            in_regs: &[],
            out_regs: &[],
        },
        Wrapper64From32Fixture {
            id: SvcId::FlushDataCache,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::MapPhysicalMemory,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::UnmapPhysicalMemory,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetResourceLimitLimitValue,
            in_regs: &[(1, None), (2, None)],
            out_regs: &[(0, None), (1, Some(2))],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetResourceLimitCurrentValue,
            in_regs: &[(1, None), (2, None)],
            out_regs: &[(0, None), (1, Some(2))],
        },
        Wrapper64From32Fixture {
            id: SvcId::SetThreadActivity,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::GetThreadContext3,
            in_regs: &[(0, None), (1, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::WaitForAddress,
            in_regs: &[(0, None), (1, None), (2, Some(3)), (4, Some(5))],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SignalToAddress,
            in_regs: &[(0, None), (1, None), (2, None), (3, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::SynchronizePreemptionState,
            in_regs: &[],
            out_regs: &[],
        },
        Wrapper64From32Fixture {
            id: SvcId::MapTransferMemory,
            in_regs: &[(0, None), (1, None), (2, None), (3, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::UnmapTransferMemory,
            in_regs: &[(0, None), (1, None), (2, None)],
            out_regs: &[(0, None)],
        },
        Wrapper64From32Fixture {
            id: SvcId::FlushProcessDataCache,
            in_regs: &[(0, None), (2, Some(3)), (1, Some(4))],
            out_regs: &[(0, None)],
        },
    ];

    #[test]
    fn declarative_table_matches_vibeden_64from32_wrapper_fixture() {
        assert_eq!(SVC_ABI_TABLE.len(), 54);
        let a32_count = SVC_ABI_TABLE.iter().filter(|s| s.a32_supported).count();
        assert_eq!(VIBEDEN_64FROM32_FIXTURE.len(), a32_count);

        for expected in VIBEDEN_64FROM32_FIXTURE {
            let spec = svc_abi_spec(expected.id).expect("every SvcId must be in SVC_ABI_TABLE");
            assert!(spec.a32_supported);
            let actual_in: Vec<(u8, Option<u8>)> =
                spec.inputs.iter().map(|s| (s.a32_lo, s.a32_hi)).collect();
            let actual_out: Vec<(u8, Option<u8>)> =
                spec.outputs.iter().map(|s| (s.a32_lo, s.a32_hi)).collect();
            assert_eq!(
                actual_in, expected.in_regs,
                "input mismatch for {:?}",
                expected.id
            );
            assert_eq!(
                actual_out, expected.out_regs,
                "output mismatch for {:?}",
                expected.id
            );
        }
    }

    #[test]
    fn reg_file_marshals_split_64bit_and_pending_writeback_a32() {
        // WaitSynchronization: handles=r1, count=r2, timeout=(r0, r3).
        let wait_spec = svc_abi_spec(SvcId::WaitSynchronization).unwrap();
        let mut a32 = CpuContextA32::default();
        a32.r[0] = 0x5566_7788;
        a32.r[1] = 0x0020_1000;
        a32.r[2] = 3;
        a32.r[3] = 0x1122_3344;
        let ins = read_svc_inputs(wait_spec, &a32);
        assert_eq!(ins[0], 0x0020_1000);
        assert_eq!(ins[1], 3);
        assert_eq!(ins[2], 0x1122_3344_5566_7788);

        // GetInfo output: result=r0, value=(r1, r2).
        let info_spec = svc_abi_spec(SvcId::GetInfo).unwrap();
        write_svc_outputs(info_spec, &mut a32, &[0, 0xDEAD_BEEF_CAFE_BABE]);
        assert_eq!(a32.r[0], 0);
        assert_eq!(a32.r[1], 0xCAFE_BABE);
        assert_eq!(a32.r[2], 0xDEAD_BEEF);

        // PendingSvcWriteback: WaitSync writes (r0, r1); ResultOnly writes ONLY r0.
        a32.r[1] = 0x1234_5678;
        apply_pending_writeback_a32(
            &mut a32,
            PendingSvcWriteback::None,
            ResultCode::KERNEL_TIMED_OUT,
            Some(2),
        );
        assert_eq!(a32.r[0], 0);
        assert_eq!(a32.r[1], 0x1234_5678);
        apply_pending_writeback_a32(
            &mut a32,
            PendingSvcWriteback::ResultOnly,
            ResultCode::KERNEL_TIMED_OUT,
            Some(2),
        );
        assert_eq!(a32.r[0], ResultCode::KERNEL_TIMED_OUT.raw());
        assert_eq!(a32.r[1], 0x1234_5678);
        apply_pending_writeback_a32(
            &mut a32,
            PendingSvcWriteback::WaitSync,
            ResultCode::SUCCESS,
            Some(2),
        );
        assert_eq!(a32.r[0], ResultCode::SUCCESS.raw());
        assert_eq!(a32.r[1], 2);
        apply_pending_writeback_a32(
            &mut a32,
            PendingSvcWriteback::WaitSync,
            ResultCode::KERNEL_TIMED_OUT,
            None,
        );
        assert_eq!(a32.r[0], ResultCode::KERNEL_TIMED_OUT.raw());
        assert_eq!(a32.r[1], u32::MAX);
    }
}
