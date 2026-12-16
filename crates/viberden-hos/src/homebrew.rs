//! Horizon OS `hbloader` `ConfigEntry` ABI and initial homebrew NRO process layout.
//!
//! Pure Layer 1 module (`#![forbid(unsafe_code)]`) implementing `docs/tasks/fase1-r2-runner-cli.md`
//! §2:
//! - Exact 24-byte little-endian [`ConfigEntry`] serialization ([`GuestPod`]) and verified
//!   [`ConfigEntryKey`] discriminants (`#48 [B1]`).
//! - Exit trampoline encoding (`svc #0x07` = `svcExitProcess` followed by `brk #0`).
//! - Initial TLS slot layout (`0x000..0x100` IPC buffer, `0x110` main thread handle, `0x1F8`
//!   `ThreadVars` pointer).
//! - Initial [`CpuContext`] setup (`pc`, 16-byte aligned `sp`, `x[0]`, `x[1] = u64::MAX`,
//!   `x[30] = exit_trampoline_va`, `tpidrro_el0 = tls_va`).
//! - Strict `KPageTable::can_contain` validation for NRO segments, exit trampoline, config/argv,
//!   main stack, and TLS page.

use std::error::Error;
use std::fmt;

use viberden_memory_model::{GuestAccessError, GuestPod};
use viberden_types::{ByteLen, CpuContext, GUEST_PAGE_MASK, GUEST_PAGE_SIZE, GuestVAddr};

use crate::handle_table::{
    GuestHandle, INVALID_GUEST_HANDLE, PSEUDO_HANDLE_CURRENT_PROCESS, PSEUDO_HANDLE_CURRENT_THREAD,
};
use crate::loader::{LoaderError, NroImage, NroLoadPlan, plan_nro_load};
use crate::memory_types::MemoryState;
use crate::page_table::{HOS_ASLR_START_39, KPageTable};
use crate::svc::SvcId;

/// Serialized byte size of a single `hbloader` [`ConfigEntry`] (`0x18` bytes).
pub const CONFIG_ENTRY_SIZE: usize = 24;

/// Flag bit marking a [`ConfigEntry`] as mandatory (`EntryFlag_IsMandatory`).
pub const ENTRY_FLAG_IS_MANDATORY: u32 = 1;

/// Default `AppletType` value (`Application = 0`).
pub const APPLET_TYPE_APPLICATION: u64 = 0;

/// Default HOS version `(major, minor, micro)` advertised in [`ConfigEntryKey::HosVersion`].
pub const DEFAULT_HOS_VERSION: (u8, u8, u8) = (18, 0, 0);

/// Default deterministic 128-bit seed advertised in [`ConfigEntryKey::RandomSeed`].
pub const DEFAULT_RANDOM_SEED: [u64; 2] = [0x5649_4245_5244_454E, 0x484F_535F_5345_4544];

/// Default `argv` string when none is supplied.
pub const DEFAULT_ARGV: &str = "homebrew";

/// Maximum `argv` byte length including trailing NUL terminator.
pub const MAX_ARGV_BYTES: usize = 4096;

/// Default main thread stack size (`1 MiB`).
pub const DEFAULT_MAIN_STACK_SIZE: u64 = 0x10_0000;

/// Value placed in `X1` on normal `libnx` homebrew boot (`-1` / `u64::MAX`).
///
/// Required by `libnx`'s `switch_crt0.s` to distinguish normal boot from an exception entry.
pub const LIBNX_NORMAL_BOOT_X1: u64 = u64::MAX;

/// AArch64 `SVC #0x07` (`svcExitProcess`) instruction word.
pub const EXIT_TRAMPOLINE_SVC_EXIT_PROCESS: u32 = 0xD400_00E1;

/// AArch64 `BRK #0` fail-closed guard instruction word following `SVC #0x07`.
pub const EXIT_TRAMPOLINE_BRK_GUARD: u32 = 0xD420_0000;

/// Two-instruction exit trampoline (`svc #0x07; brk #0`).
pub const EXIT_TRAMPOLINE_INSNS: [u32; 2] =
    [EXIT_TRAMPOLINE_SVC_EXIT_PROCESS, EXIT_TRAMPOLINE_BRK_GUARD];

/// Size of the exit trampoline page (`4 KiB`).
pub const EXIT_TRAMPOLINE_PAGE_SIZE: u64 = GUEST_PAGE_SIZE;

/// Size of a single Horizon TLS slot (`0x200` bytes; 8 slots per `4 KiB` page).
pub const TLS_SLOT_SIZE: usize = 0x200;

/// Offset of the 256-byte IPC command buffer within a TLS slot (`0x000..0x100`).
pub const TLS_IPC_BUFFER_OFFSET: usize = 0x000;

/// Byte length of the IPC command buffer within a TLS slot (`0x100`).
pub const TLS_IPC_BUFFER_SIZE: usize = 0x100;

/// Offset of the `u32` main thread guest handle inside a TLS slot (`0x110`).
pub const TLS_MAIN_THREAD_HANDLE_OFFSET: usize = 0x110;

/// Offset of the `u64` `libnx` `ThreadVars` pointer inside a TLS slot (`0x1F8`).
pub const TLS_THREAD_PTR_OFFSET: usize = 0x1F8;

/// Verified `hbloader` `ConfigEntry` key discriminants (`libnx/nx/include/switch/runtime/env.h`
/// and `Vibeden/src/core/loader/nro.cpp`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConfigEntryKey {
    /// Sentinel terminating the `ConfigEntry` array (`0`).
    EndOfList = 0,
    /// Guest handle of the process main thread (`1`).
    MainThreadHandle = 1,
    /// Optional path + argv pointers for chained NRO loading (`2`).
    NextLoadPath = 2,
    /// Optional heap base + size override (`3`).
    OverrideHeap = 3,
    /// Optional service handle override (`4`).
    OverrideService = 4,
    /// Pointer to NUL-terminated `argv` string in `value[1]` (`5`).
    Argv = 5,
    /// Bitmask of available SVCs `0x00..=0x3F` (`value[0]`) and `0x40..=0x7F` (`value[1]`) (`6`).
    SyscallAvailableHint = 6,
    /// Horizon applet type (`0` = Application) (`7`).
    AppletType = 7,
    /// Legacy applet workaround flag (`8`).
    AppletWorkaround = 8,
    /// Result code of previous homebrew load (`11`).
    LastLoadResult = 11,
    /// 128-bit random seed (`value[0]`, `value[1]`) (`14`).
    RandomSeed = 14,
    /// Pointer to preselected account `Uid` storage (`15`).
    UserIdStorage = 15,
    /// Packed HOS version in `value[0]` and `0` in `value[1]` (non-Atmosphere) (`16`).
    HosVersion = 16,
    /// Bitmask of available SVCs `0x80..=0xBF` (`value[0]`) (`17`).
    SyscallAvailableHint2 = 17,
}

impl ConfigEntryKey {
    /// Returns the raw `u32` ABI discriminant.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self as u32
    }

    /// Decodes a raw `u32` discriminant, returning `None` for unknown keys.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::EndOfList),
            1 => Some(Self::MainThreadHandle),
            2 => Some(Self::NextLoadPath),
            3 => Some(Self::OverrideHeap),
            4 => Some(Self::OverrideService),
            5 => Some(Self::Argv),
            6 => Some(Self::SyscallAvailableHint),
            7 => Some(Self::AppletType),
            8 => Some(Self::AppletWorkaround),
            11 => Some(Self::LastLoadResult),
            14 => Some(Self::RandomSeed),
            15 => Some(Self::UserIdStorage),
            16 => Some(Self::HosVersion),
            17 => Some(Self::SyscallAvailableHint2),
            _ => None,
        }
    }
}

/// Single 24-byte little-endian `hbloader` `ConfigEntry`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConfigEntry {
    /// Raw [`ConfigEntryKey`] discriminant.
    pub key: u32,
    /// Entry flags (e.g. `0` or [`ENTRY_FLAG_IS_MANDATORY`]).
    pub flags: u32,
    /// Two 64-bit entry payload words.
    pub value: [u64; 2],
}

impl ConfigEntry {
    /// Constructs a [`ConfigEntry`] from a typed [`ConfigEntryKey`], flags, and payload words.
    #[must_use]
    pub const fn new(key: ConfigEntryKey, flags: u32, value0: u64, value1: u64) -> Self {
        Self {
            key: key.raw(),
            flags,
            value: [value0, value1],
        }
    }

    /// Constructs the `EndOfList` sentinel entry (`key = 0, flags = 0, value = [0, 0]`).
    #[must_use]
    pub const fn end_of_list() -> Self {
        Self::new(ConfigEntryKey::EndOfList, 0, 0, 0)
    }

    /// Constructs a `HosVersion` entry with `value[1]` fixed to `0` (disabling Atmosphere bit 31).
    #[must_use]
    pub const fn hos_version(major: u8, minor: u8, micro: u8) -> Self {
        Self::new(
            ConfigEntryKey::HosVersion,
            0,
            make_hos_version(major, minor, micro),
            0,
        )
    }

    /// Encodes this entry into its exact 24-byte little-endian guest representation.
    #[must_use]
    pub const fn to_le_bytes(self) -> [u8; CONFIG_ENTRY_SIZE] {
        let [v0, v1] = self.value;
        let [k0, k1, k2, k3] = self.key.to_le_bytes();
        let [f0, f1, f2, f3] = self.flags.to_le_bytes();
        let [a0, a1, a2, a3, a4, a5, a6, a7] = v0.to_le_bytes();
        let [b0, b1, b2, b3, b4, b5, b6, b7] = v1.to_le_bytes();
        [
            k0, k1, k2, k3, f0, f1, f2, f3, a0, a1, a2, a3, a4, a5, a6, a7, b0, b1, b2, b3, b4, b5,
            b6, b7,
        ]
    }

    /// Decodes a [`ConfigEntry`] from its exact 24-byte little-endian guest representation.
    #[must_use]
    pub const fn from_le_bytes(bytes: [u8; CONFIG_ENTRY_SIZE]) -> Self {
        let [
            k0,
            k1,
            k2,
            k3,
            f0,
            f1,
            f2,
            f3,
            a0,
            a1,
            a2,
            a3,
            a4,
            a5,
            a6,
            a7,
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
        ] = bytes;
        Self {
            key: u32::from_le_bytes([k0, k1, k2, k3]),
            flags: u32::from_le_bytes([f0, f1, f2, f3]),
            value: [
                u64::from_le_bytes([a0, a1, a2, a3, a4, a5, a6, a7]),
                u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]),
            ],
        }
    }
}

impl GuestPod for ConfigEntry {
    const SIZE: usize = CONFIG_ENTRY_SIZE;
    const ALIGN: usize = 8;

    fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
        let actual = bytes.len();
        let arr: [u8; Self::SIZE] =
            bytes
                .try_into()
                .map_err(|_| GuestAccessError::BufferLengthMismatch {
                    expected: Self::SIZE,
                    actual,
                })?;
        Ok(Self::from_le_bytes(arr))
    }

    fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        let actual = dst.len();
        let out: &mut [u8; Self::SIZE] =
            dst.try_into()
                .map_err(|_| GuestAccessError::BufferLengthMismatch {
                    expected: Self::SIZE,
                    actual,
                })?;
        *out = self.to_le_bytes();
        Ok(())
    }
}

/// Packs `(major, minor, micro)` into the `libnx` `MAKEHOSVERSION` integer format.
#[must_use]
pub const fn make_hos_version(major: u8, minor: u8, micro: u8) -> u64 {
    ((major as u64) << 16) | ((minor as u64) << 8) | (micro as u64)
}

/// Encodes [`EXIT_TRAMPOLINE_INSNS`] (`svc #0x07; brk #0`) as 8 little-endian bytes.
#[must_use]
pub const fn exit_trampoline_bytes() -> [u8; 8] {
    let [a0, a1, a2, a3] = EXIT_TRAMPOLINE_SVC_EXIT_PROCESS.to_le_bytes();
    let [b0, b1, b2, b3] = EXIT_TRAMPOLINE_BRK_GUARD.to_le_bytes();
    [a0, a1, a2, a3, b0, b1, b2, b3]
}

const IMPLEMENTED_SVCS_LO: &[SvcId] = &[
    SvcId::SetHeapSize,
    SvcId::SetMemoryPermission,
    SvcId::SetMemoryAttribute,
    SvcId::MapMemory,
    SvcId::UnmapMemory,
    SvcId::QueryMemory,
    SvcId::ExitProcess,
    SvcId::CreateThread,
    SvcId::StartThread,
    SvcId::ExitThread,
    SvcId::SleepThread,
    SvcId::GetThreadPriority,
    SvcId::SetThreadPriority,
    SvcId::GetThreadCoreMask,
    SvcId::SetThreadCoreMask,
    SvcId::GetCurrentProcessorNumber,
    SvcId::SignalEvent,
    SvcId::ClearEvent,
    SvcId::MapSharedMemory,
    SvcId::UnmapSharedMemory,
    SvcId::CreateTransferMemory,
    SvcId::CloseHandle,
    SvcId::ResetSignal,
    SvcId::WaitSynchronization,
    SvcId::CancelSynchronization,
    SvcId::ArbitrateLock,
    SvcId::ArbitrateUnlock,
    SvcId::WaitProcessWideKeyAtomic,
    SvcId::SignalProcessWideKey,
    SvcId::GetSystemTick,
    SvcId::ConnectToNamedPort,
    SvcId::SendSyncRequest,
    SvcId::SendSyncRequestWithUserBuffer,
    SvcId::GetProcessId,
    SvcId::GetThreadId,
    SvcId::Break,
    SvcId::OutputDebugString,
    SvcId::GetInfo,
    SvcId::FlushEntireDataCache,
    SvcId::FlushDataCache,
    SvcId::MapPhysicalMemory,
    SvcId::UnmapPhysicalMemory,
    SvcId::GetResourceLimitLimitValue,
    SvcId::GetResourceLimitCurrentValue,
    SvcId::SetThreadActivity,
    SvcId::GetThreadContext3,
    SvcId::WaitForAddress,
    SvcId::SignalToAddress,
    SvcId::SynchronizePreemptionState,
];

const IMPLEMENTED_SVCS_HI: &[SvcId] = &[
    SvcId::CreateEvent,
    SvcId::MapTransferMemory,
    SvcId::UnmapTransferMemory,
    SvcId::FlushProcessDataCache,
];

const fn svc_bitmask(mut ids: &[SvcId], base: u8) -> u64 {
    let mut mask = 0_u64;
    while let Some((&id, rest)) = ids.split_first() {
        mask = mask.wrapping_add(1_u64 << ((id as u8).saturating_sub(base)));
        ids = rest;
    }
    mask
}

/// Computes `(mask_0x00_0x3f, mask_0x40_0x7f, mask_0x80_0xbf)` for all SVCs implemented by
/// `viberden-hos`.
#[must_use]
pub const fn syscall_available_hints() -> (u64, u64, u64) {
    (
        svc_bitmask(IMPLEMENTED_SVCS_LO, 0),
        svc_bitmask(IMPLEMENTED_SVCS_HI, 64),
        0,
    )
}

/// Encodes the initial 512-byte TLS slot for the main thread:
/// - `0x000..0x100`: zeroed 256-byte IPC buffer;
/// - `0x110..0x114`: `main_thread_handle` (`u32` little-endian);
/// - `0x1F8..0x200`: `ThreadVars` pointer initialized to `0` (populated by `libnx` crt0).
#[must_use]
pub fn encode_tls_slot(main_thread_handle: GuestHandle) -> [u8; TLS_SLOT_SIZE] {
    let mut slot = [0_u8; TLS_SLOT_SIZE];
    if let Some(dst) =
        slot.get_mut(TLS_MAIN_THREAD_HANDLE_OFFSET..TLS_MAIN_THREAD_HANDLE_OFFSET.saturating_add(4))
    {
        dst.copy_from_slice(&main_thread_handle.raw().to_le_bytes());
    }
    slot
}

/// Builds the initial AArch64 [`CpuContext`] for a homebrew NRO main thread.
///
/// Verified against `Vibeden/src/core/hle/kernel/k_process.cpp:991-1007`:
/// - `pc = entry_va`
/// - `sp = stack_top_va` (16-byte aligned)
/// - `x[0] = config_entries_va`
/// - `x[1] = u64::MAX` ([`LIBNX_NORMAL_BOOT_X1`])
/// - `x[30] = exit_trampoline_va` (`LR`)
/// - `tpidrro_el0 = tls_va`
#[must_use]
pub fn build_initial_cpu_context(
    entry_va: GuestVAddr,
    stack_top_va: GuestVAddr,
    config_entries_va: GuestVAddr,
    exit_trampoline_va: GuestVAddr,
    tls_va: GuestVAddr,
) -> CpuContext {
    let mut ctx = CpuContext {
        pc: entry_va,
        sp: stack_top_va.get(),
        tpidrro_el0: tls_va.get(),
        ..CpuContext::default()
    };
    let _ = ctx.set_gpr(0, config_entries_va.get());
    let _ = ctx.set_gpr(1, LIBNX_NORMAL_BOOT_X1);
    let _ = ctx.set_gpr(30, exit_trampoline_va.get());
    ctx
}

/// Configuration for planning an initial homebrew NRO process layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HomebrewBootConfig {
    /// Base virtual address for the NRO image inside `code_region` (must be page-aligned).
    pub code_base_va: GuestVAddr,
    /// Main thread stack size in bytes (must be non-zero and page-aligned).
    pub main_stack_size: ByteLen,
    /// Guest `argv` command line string (must not contain NUL bytes; `< MAX_ARGV_BYTES`).
    pub argv: String,
    /// `AppletType` value (`0` = Application).
    pub applet_type: u64,
    /// Deterministic 128-bit random seed for `ConfigEntryKey::RandomSeed`.
    pub random_seed: [u64; 2],
    /// `(major, minor, micro)` firmware version for `ConfigEntryKey::HosVersion`.
    pub hos_version: (u8, u8, u8),
    /// Optional `(heap_base_va, heap_size)` emitted as `ConfigEntryKey::OverrideHeap`.
    pub override_heap: Option<(GuestVAddr, ByteLen)>,
    /// Optional `Uid` storage address emitted as `ConfigEntryKey::UserIdStorage`.
    pub user_id_storage_va: Option<GuestVAddr>,
    /// Optional previous result emitted as `ConfigEntryKey::LastLoadResult`.
    pub last_load_result: Option<u32>,
}

impl Default for HomebrewBootConfig {
    fn default() -> Self {
        Self {
            code_base_va: GuestVAddr::new(HOS_ASLR_START_39),
            main_stack_size: ByteLen::new(DEFAULT_MAIN_STACK_SIZE),
            argv: DEFAULT_ARGV.to_owned(),
            applet_type: APPLET_TYPE_APPLICATION,
            random_seed: DEFAULT_RANDOM_SEED,
            hos_version: DEFAULT_HOS_VERSION,
            override_heap: None,
            user_id_storage_va: None,
            last_load_result: None,
        }
    }
}

/// Fail-closed error returned while planning a homebrew NRO boot layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HomebrewBootError {
    /// Address or size failed required alignment.
    Misaligned {
        /// Offending value.
        value: u64,
        /// Required alignment in bytes.
        align: u64,
    },
    /// Main thread handle was invalid or a pseudo-handle (`0xFFFF_8000` / `0xFFFF_8001`).
    InvalidMainThreadHandle(GuestHandle),
    /// Configured main stack size was zero.
    EmptyStack,
    /// Configured `argv` string (including NUL terminator) exceeded [`MAX_ARGV_BYTES`].
    ArgvTooLong {
        /// Observed length including NUL.
        len: usize,
        /// Maximum allowed length.
        max: usize,
    },
    /// Configured `argv` string contained an interior NUL byte.
    ArgvContainsNul,
    /// Integer arithmetic overflowed while computing virtual layout.
    Overflow,
    /// Planned virtual range does not fit inside the required [`KPageTable`] sub-region.
    RegionContainmentFailed {
        /// Target [`MemoryState`] governing sub-region selection.
        state: MemoryState,
        /// Planned range start.
        addr: GuestVAddr,
        /// Planned range length.
        len: ByteLen,
    },
    /// Underlying NRO load planning failed.
    Loader(LoaderError),
}

impl From<LoaderError> for HomebrewBootError {
    fn from(err: LoaderError) -> Self {
        Self::Loader(err)
    }
}

impl fmt::Display for HomebrewBootError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Misaligned { value, align } => {
                write!(f, "value 0x{value:x} is not aligned to 0x{align:x}")
            }
            Self::InvalidMainThreadHandle(handle) => {
                write!(
                    f,
                    "invalid main thread handle 0x{:08x} (must be a real handle)",
                    handle.raw()
                )
            }
            Self::EmptyStack => f.write_str("main stack size must be non-zero"),
            Self::ArgvTooLong { len, max } => {
                write!(f, "argv byte length {len} exceeds maximum {max}")
            }
            Self::ArgvContainsNul => f.write_str("argv string must not contain interior NUL bytes"),
            Self::Overflow => f.write_str("integer overflow while planning homebrew boot layout"),
            Self::RegionContainmentFailed { state, addr, len } => write!(
                f,
                "range [0x{:x}..+0x{:x}) for {:?} does not fit in KPageTable sub-region",
                addr.get(),
                len.get(),
                state
            ),
            Self::Loader(err) => write!(f, "NRO loader error: {err}"),
        }
    }
}

impl Error for HomebrewBootError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Loader(err) => Some(err),
            _ => None,
        }
    }
}

/// Complete, pre-validated initial memory and CPU layout for booting a homebrew NRO.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HomebrewBootPlan {
    /// Validated NRO segment load plan.
    pub nro_plan: NroLoadPlan,
    /// Entry point virtual address (start of `.text`).
    pub entry_va: GuestVAddr,
    /// Virtual address of the 4 KiB `READ_EXECUTE` exit trampoline page.
    pub exit_trampoline_va: GuestVAddr,
    /// Size of the exit trampoline mapping (`4 KiB`).
    pub exit_trampoline_size: ByteLen,
    /// Virtual address of the `ConfigEntry` table + `argv` (`READ_WRITE`, `CodeData`).
    pub config_va: GuestVAddr,
    /// Page-aligned size of the `ConfigEntry` + `argv` mapping.
    pub config_size: ByteLen,
    /// Virtual address of the NUL-terminated `argv` string inside the config mapping.
    pub argv_va: GuestVAddr,
    /// Ordered `ConfigEntry` records serialized at `config_va`.
    pub config_entries: Vec<ConfigEntry>,
    /// Page-aligned byte image to copy into `config_va`.
    pub config_image: Vec<u8>,
    /// Total `code_region` byte length required from `code_base_va`.
    pub code_region_size: ByteLen,
    /// Base virtual address of the main thread stack in `stack_region`.
    pub stack_base_va: GuestVAddr,
    /// Size of the main thread stack.
    pub stack_size: ByteLen,
    /// Initial 16-byte aligned stack pointer (`stack_base_va + stack_size`).
    pub stack_top_va: GuestVAddr,
    /// Virtual address of the main thread TLS page in `kernel_map_region`.
    pub tls_va: GuestVAddr,
    /// Size of the initial TLS page (`4 KiB`).
    pub tls_page_size: ByteLen,
    /// Initialized 512-byte TLS slot image for the main thread.
    pub tls_slot_image: [u8; TLS_SLOT_SIZE],
    /// Initial AArch64 [`CpuContext`] for the main thread.
    pub initial_context: CpuContext,
}

/// Computes the minimum page-aligned `code_region` byte size required to hold `image`, the 4 KiB
/// exit trampoline, and the `ConfigEntry` + `argv` pages configured by `config`.
pub fn compute_required_code_region_size(
    image: &NroImage,
    config: &HomebrewBootConfig,
) -> Result<ByteLen, HomebrewBootError> {
    validate_argv(&config.argv)?;
    let nro_plan = plan_nro_load(image, config.code_base_va)?;
    let nro_span = align_up_page_u64(nro_plan.total_size.get())?;
    let entry_count = count_config_entries(config);
    let config_size = compute_config_area_size(entry_count, config.argv.len())?;
    let total = nro_span
        .checked_add(EXIT_TRAMPOLINE_PAGE_SIZE)
        .and_then(|v| v.checked_add(config_size))
        .ok_or(HomebrewBootError::Overflow)?;
    Ok(ByteLen::new(total))
}

/// Plans and validates the complete initial homebrew process layout against `page_table`.
///
/// Checks `KPageTable::can_contain` for every NRO segment, the exit trampoline, the `ConfigEntry`
/// + `argv` mapping, the main thread stack, and the initial TLS page.
pub fn plan_homebrew_boot(
    image: &NroImage,
    page_table: &KPageTable,
    main_thread_handle: GuestHandle,
    config: &HomebrewBootConfig,
) -> Result<HomebrewBootPlan, HomebrewBootError> {
    validate_main_thread_handle(main_thread_handle)?;
    validate_argv(&config.argv)?;

    if config.main_stack_size.is_zero() {
        return Err(HomebrewBootError::EmptyStack);
    }
    require_page_aligned(config.main_stack_size.get())?;

    let nro_plan = plan_nro_load(image, config.code_base_va)?;
    let entry_va = nro_plan
        .segments
        .first()
        .ok_or(HomebrewBootError::Loader(LoaderError::EmptySegment))?
        .va;

    let nro_span = align_up_page_u64(nro_plan.total_size.get())?;
    let exit_trampoline_va = config
        .code_base_va
        .checked_add(ByteLen::new(nro_span))
        .ok_or(HomebrewBootError::Overflow)?;
    let exit_trampoline_size = ByteLen::new(EXIT_TRAMPOLINE_PAGE_SIZE);

    let config_va = exit_trampoline_va
        .checked_add(exit_trampoline_size)
        .ok_or(HomebrewBootError::Overflow)?;

    let entry_count = count_config_entries(config);
    let entries_bytes_usize = entry_count
        .checked_mul(CONFIG_ENTRY_SIZE)
        .ok_or(HomebrewBootError::Overflow)?;
    let entries_bytes_u64 =
        u64::try_from(entries_bytes_usize).map_err(|_| HomebrewBootError::Overflow)?;
    let argv_va = config_va
        .checked_add(ByteLen::new(entries_bytes_u64))
        .ok_or(HomebrewBootError::Overflow)?;

    let config_size_u64 = compute_config_area_size(entry_count, config.argv.len())?;
    let config_size = ByteLen::new(config_size_u64);
    let code_region_size = ByteLen::new(
        nro_span
            .checked_add(EXIT_TRAMPOLINE_PAGE_SIZE)
            .and_then(|v| v.checked_add(config_size_u64))
            .ok_or(HomebrewBootError::Overflow)?,
    );

    let config_entries = build_config_entries(main_thread_handle, argv_va, config);
    let config_image = serialize_config_area(&config_entries, &config.argv, config_size_u64)?;

    let stack_base_va = page_table.stack_region().start;
    let stack_size = config.main_stack_size;
    let stack_top_va = stack_base_va
        .checked_add(stack_size)
        .ok_or(HomebrewBootError::Overflow)?;
    if (stack_top_va.get() & 0xF) != 0 {
        return Err(HomebrewBootError::Misaligned {
            value: stack_top_va.get(),
            align: 16,
        });
    }

    let tls_va = page_table.kernel_map_region().start;
    let tls_page_size = ByteLen::new(GUEST_PAGE_SIZE);

    // Validate containment in KPageTable for every planned mapping.
    for seg in &nro_plan.segments {
        check_can_contain(page_table, seg.va, seg.mem_size, seg.state)?;
    }
    check_can_contain(
        page_table,
        exit_trampoline_va,
        exit_trampoline_size,
        MemoryState::Code,
    )?;
    check_can_contain(page_table, config_va, config_size, MemoryState::CodeData)?;
    check_can_contain(page_table, stack_base_va, stack_size, MemoryState::Stack)?;
    check_can_contain(page_table, tls_va, tls_page_size, MemoryState::ThreadLocal)?;

    let tls_slot_image = encode_tls_slot(main_thread_handle);
    let initial_context = build_initial_cpu_context(
        entry_va,
        stack_top_va,
        config_va,
        exit_trampoline_va,
        tls_va,
    );

    Ok(HomebrewBootPlan {
        nro_plan,
        entry_va,
        exit_trampoline_va,
        exit_trampoline_size,
        config_va,
        config_size,
        argv_va,
        config_entries,
        config_image,
        code_region_size,
        stack_base_va,
        stack_size,
        stack_top_va,
        tls_va,
        tls_page_size,
        tls_slot_image,
        initial_context,
    })
}

fn validate_main_thread_handle(handle: GuestHandle) -> Result<(), HomebrewBootError> {
    let raw = handle.raw();
    if raw == INVALID_GUEST_HANDLE
        || raw == PSEUDO_HANDLE_CURRENT_PROCESS
        || raw == PSEUDO_HANDLE_CURRENT_THREAD
    {
        return Err(HomebrewBootError::InvalidMainThreadHandle(handle));
    }
    Ok(())
}

fn validate_argv(argv: &str) -> Result<(), HomebrewBootError> {
    if argv.as_bytes().contains(&0) {
        return Err(HomebrewBootError::ArgvContainsNul);
    }
    let len_with_nul = argv
        .len()
        .checked_add(1)
        .ok_or(HomebrewBootError::Overflow)?;
    if len_with_nul > MAX_ARGV_BYTES {
        return Err(HomebrewBootError::ArgvTooLong {
            len: len_with_nul,
            max: MAX_ARGV_BYTES,
        });
    }
    Ok(())
}

fn count_config_entries(config: &HomebrewBootConfig) -> usize {
    // Mandatory/standard entries:
    // MainThreadHandle, AppletType, Argv, SyscallAvailableHint, SyscallAvailableHint2,
    // RandomSeed, HosVersion, EndOfList = 8 entries.
    let mut count: usize = 8;
    if config.override_heap.is_some() {
        count = count.saturating_add(1);
    }
    if config.user_id_storage_va.is_some() {
        count = count.saturating_add(1);
    }
    if config.last_load_result.is_some() {
        count = count.saturating_add(1);
    }
    count
}

fn build_config_entries(
    main_thread_handle: GuestHandle,
    argv_va: GuestVAddr,
    config: &HomebrewBootConfig,
) -> Vec<ConfigEntry> {
    let (hint0, hint1, hint2) = syscall_available_hints();
    let (major, minor, micro) = config.hos_version;

    let mut entries = Vec::with_capacity(count_config_entries(config));
    entries.push(ConfigEntry::new(
        ConfigEntryKey::MainThreadHandle,
        0,
        u64::from(main_thread_handle.raw()),
        0,
    ));
    entries.push(ConfigEntry::new(
        ConfigEntryKey::AppletType,
        0,
        config.applet_type,
        0,
    ));
    entries.push(ConfigEntry::new(ConfigEntryKey::Argv, 0, 0, argv_va.get()));
    entries.push(ConfigEntry::new(
        ConfigEntryKey::SyscallAvailableHint,
        0,
        hint0,
        hint1,
    ));
    entries.push(ConfigEntry::new(
        ConfigEntryKey::SyscallAvailableHint2,
        0,
        hint2,
        0,
    ));
    let [seed0, seed1] = config.random_seed;
    entries.push(ConfigEntry::new(
        ConfigEntryKey::RandomSeed,
        0,
        seed0,
        seed1,
    ));
    entries.push(ConfigEntry::hos_version(major, minor, micro));

    if let Some((heap_base, heap_size)) = config.override_heap {
        entries.push(ConfigEntry::new(
            ConfigEntryKey::OverrideHeap,
            0,
            heap_base.get(),
            heap_size.get(),
        ));
    }
    if let Some(uid_va) = config.user_id_storage_va {
        entries.push(ConfigEntry::new(
            ConfigEntryKey::UserIdStorage,
            0,
            uid_va.get(),
            0,
        ));
    }
    if let Some(last_result) = config.last_load_result {
        entries.push(ConfigEntry::new(
            ConfigEntryKey::LastLoadResult,
            0,
            u64::from(last_result),
            0,
        ));
    }

    entries.push(ConfigEntry::end_of_list());
    entries
}

fn compute_config_area_size(entry_count: usize, argv_len: usize) -> Result<u64, HomebrewBootError> {
    let entries_bytes = entry_count
        .checked_mul(CONFIG_ENTRY_SIZE)
        .ok_or(HomebrewBootError::Overflow)?;
    let argv_bytes = argv_len.checked_add(1).ok_or(HomebrewBootError::Overflow)?;
    let raw_bytes = entries_bytes
        .checked_add(argv_bytes)
        .ok_or(HomebrewBootError::Overflow)?;
    let raw_u64 = u64::try_from(raw_bytes).map_err(|_| HomebrewBootError::Overflow)?;
    align_up_page_u64(raw_u64)
}

fn serialize_config_area(
    entries: &[ConfigEntry],
    argv: &str,
    padded_size: u64,
) -> Result<Vec<u8>, HomebrewBootError> {
    let total_len = usize::try_from(padded_size).map_err(|_| HomebrewBootError::Overflow)?;
    let mut buf = vec![0_u8; total_len];
    let mut cursor: usize = 0;

    for &entry in entries {
        let end = cursor
            .checked_add(CONFIG_ENTRY_SIZE)
            .ok_or(HomebrewBootError::Overflow)?;
        let dst = buf
            .get_mut(cursor..end)
            .ok_or(HomebrewBootError::Overflow)?;
        dst.copy_from_slice(&entry.to_le_bytes());
        cursor = end;
    }

    let argv_bytes = argv.as_bytes();
    let argv_end = cursor
        .checked_add(argv_bytes.len())
        .ok_or(HomebrewBootError::Overflow)?;
    let argv_dst = buf
        .get_mut(cursor..argv_end)
        .ok_or(HomebrewBootError::Overflow)?;
    argv_dst.copy_from_slice(argv_bytes);
    // Trailing NUL byte is already zeroed in `buf`; verify it is in bounds.
    let nul_slot = buf.get(argv_end).ok_or(HomebrewBootError::Overflow)?;
    debug_assert_eq!(*nul_slot, 0);

    Ok(buf)
}

fn check_can_contain(
    page_table: &KPageTable,
    addr: GuestVAddr,
    len: ByteLen,
    state: MemoryState,
) -> Result<(), HomebrewBootError> {
    if !page_table.can_contain(addr, len, state) {
        return Err(HomebrewBootError::RegionContainmentFailed { state, addr, len });
    }
    Ok(())
}

fn require_page_aligned(value: u64) -> Result<(), HomebrewBootError> {
    if (value & GUEST_PAGE_MASK) != 0 {
        return Err(HomebrewBootError::Misaligned {
            value,
            align: GUEST_PAGE_SIZE,
        });
    }
    Ok(())
}

fn align_up_page_u64(value: u64) -> Result<u64, HomebrewBootError> {
    value
        .checked_add(GUEST_PAGE_MASK)
        .map(|v| v & !GUEST_PAGE_MASK)
        .ok_or(HomebrewBootError::Overflow)
}

#[cfg(test)]
mod tests {
    use std::error::Error as _;

    use viberden_hw_spec::{DramLayout, PlatformFacts};
    use viberden_memory_model::{GuestAccessError, GuestPod, MappingEpochClock};
    use viberden_types::{ByteLen, GUEST_PAGE_SIZE, GuestVAddr};

    use super::{
        APPLET_TYPE_APPLICATION, CONFIG_ENTRY_SIZE, ConfigEntry, ConfigEntryKey, DEFAULT_ARGV,
        DEFAULT_MAIN_STACK_SIZE, DEFAULT_RANDOM_SEED, ENTRY_FLAG_IS_MANDATORY,
        EXIT_TRAMPOLINE_BRK_GUARD, EXIT_TRAMPOLINE_INSNS, EXIT_TRAMPOLINE_SVC_EXIT_PROCESS,
        HomebrewBootConfig, HomebrewBootError, LIBNX_NORMAL_BOOT_X1, MAX_ARGV_BYTES,
        TLS_IPC_BUFFER_OFFSET, TLS_IPC_BUFFER_SIZE, TLS_MAIN_THREAD_HANDLE_OFFSET,
        TLS_THREAD_PTR_OFFSET, build_initial_cpu_context, compute_required_code_region_size,
        encode_tls_slot, exit_trampoline_bytes, make_hos_version, plan_homebrew_boot,
        syscall_available_hints,
    };
    use crate::handle_table::{
        GuestHandle, INVALID_GUEST_HANDLE, PSEUDO_HANDLE_CURRENT_PROCESS,
        PSEUDO_HANDLE_CURRENT_THREAD,
    };
    use crate::loader::{LoaderError, NroImage};
    use crate::memory_types::{AddressSpaceKind, MemoryState, RegionBounds};
    use crate::page_table::{
        DEFAULT_MAX_VM_REGIONS, HOS_ASLR_START_39, KPageTable, PageTableConfig,
    };
    use crate::svc::SvcId;

    fn make_minimal_nro() -> NroImage {
        let mut buf = vec![0_u8; 0x2000];
        // B +0x80
        buf[0x00..0x04].copy_from_slice(&0x1400_0020_u32.to_le_bytes());
        buf[0x10..0x14].copy_from_slice(b"NRO0");
        buf[0x18..0x1C].copy_from_slice(&0x2000_u32.to_le_bytes());
        // .text [0x0000..0x1000)
        buf[0x20..0x24].copy_from_slice(&0x0000_u32.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&0x1000_u32.to_le_bytes());
        // .ro [0x1000..0x2000)
        buf[0x28..0x2C].copy_from_slice(&0x1000_u32.to_le_bytes());
        buf[0x2C..0x30].copy_from_slice(&0x1000_u32.to_le_bytes());
        // .bss = 0x1000
        buf[0x38..0x3C].copy_from_slice(&0x1000_u32.to_le_bytes());
        NroImage::parse(&buf).unwrap()
    }

    fn make_page_table(code_start: u64, code_size: u64) -> KPageTable {
        let clock = MappingEpochClock::new();
        let cfg = PageTableConfig {
            address_space_kind: AddressSpaceKind::Bit64,
            platform: PlatformFacts::SWITCH1,
            dram_layout: DramLayout::Gb4,
            code_range: RegionBounds::new(GuestVAddr::new(code_start), ByteLen::new(code_size)),
            max_regions: DEFAULT_MAX_VM_REGIONS,
            application_memory_cap: None,
        };
        KPageTable::new(cfg, clock).unwrap()
    }

    #[test]
    fn config_entry_key_discriminants_match_verified_abi() {
        let expected: &[(ConfigEntryKey, u32)] = &[
            (ConfigEntryKey::EndOfList, 0),
            (ConfigEntryKey::MainThreadHandle, 1),
            (ConfigEntryKey::NextLoadPath, 2),
            (ConfigEntryKey::OverrideHeap, 3),
            (ConfigEntryKey::OverrideService, 4),
            (ConfigEntryKey::Argv, 5),
            (ConfigEntryKey::SyscallAvailableHint, 6),
            (ConfigEntryKey::AppletType, 7),
            (ConfigEntryKey::AppletWorkaround, 8),
            (ConfigEntryKey::LastLoadResult, 11),
            (ConfigEntryKey::RandomSeed, 14),
            (ConfigEntryKey::UserIdStorage, 15),
            (ConfigEntryKey::HosVersion, 16),
            (ConfigEntryKey::SyscallAvailableHint2, 17),
        ];

        for &(key, raw) in expected {
            assert_eq!(key.raw(), raw);
            assert_eq!(ConfigEntryKey::from_raw(raw), Some(key));
        }

        // Unknown / gap discriminants fail closed.
        for unknown in [9_u32, 10, 12, 13, 18, 99, u32::MAX] {
            assert_eq!(ConfigEntryKey::from_raw(unknown), None);
        }
    }

    #[test]
    fn config_entry_24_byte_little_endian_and_guest_pod_round_trip() {
        assert_eq!(ConfigEntry::SIZE, 24);
        assert_eq!(ConfigEntry::ALIGN, 8);
        assert_eq!(ENTRY_FLAG_IS_MANDATORY, 1);

        let entry = ConfigEntry::new(
            ConfigEntryKey::RandomSeed,
            ENTRY_FLAG_IS_MANDATORY,
            0x0123_4567_89AB_CDEF,
            0xFEDC_BA98_7654_3210,
        );
        let bytes = entry.to_le_bytes();
        assert_eq!(bytes.len(), CONFIG_ENTRY_SIZE);
        assert_eq!(&bytes[0..4], &14_u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &1_u32.to_le_bytes());
        assert_eq!(&bytes[8..16], &0x0123_4567_89AB_CDEF_u64.to_le_bytes());
        assert_eq!(&bytes[16..24], &0xFEDC_BA98_7654_3210_u64.to_le_bytes());
        assert_eq!(ConfigEntry::from_le_bytes(bytes), entry);

        let mut pod_buf = [0_u8; CONFIG_ENTRY_SIZE];
        entry.write_le_bytes(&mut pod_buf).unwrap();
        assert_eq!(pod_buf, bytes);
        assert_eq!(
            <ConfigEntry as GuestPod>::from_le_bytes(&pod_buf).unwrap(),
            entry
        );

        // Wrong buffer lengths fail closed.
        let mut short = [0_u8; 23];
        assert_eq!(
            entry.write_le_bytes(&mut short),
            Err(GuestAccessError::BufferLengthMismatch {
                expected: 24,
                actual: 23,
            })
        );
        assert_eq!(
            <ConfigEntry as GuestPod>::from_le_bytes(&short),
            Err(GuestAccessError::BufferLengthMismatch {
                expected: 24,
                actual: 23,
            })
        );
    }

    #[test]
    fn hos_version_packing_and_value1_fixed_zero() {
        assert_eq!(make_hos_version(18, 1, 2), 0x0012_0102);
        let entry = ConfigEntry::hos_version(18, 1, 2);
        assert_eq!(entry.key, 16);
        assert_eq!(entry.flags, 0);
        assert_eq!(entry.value[0], 0x0012_0102);
        assert_eq!(entry.value[1], 0);
    }

    #[test]
    fn exit_trampoline_and_tls_slot_layout_are_exact() {
        assert_eq!(
            EXIT_TRAMPOLINE_INSNS,
            [EXIT_TRAMPOLINE_SVC_EXIT_PROCESS, EXIT_TRAMPOLINE_BRK_GUARD]
        );
        let bytes = exit_trampoline_bytes();
        assert_eq!(&bytes[0..4], &0xD400_00E1_u32.to_le_bytes());
        assert_eq!(&bytes[4..8], &0xD420_0000_u32.to_le_bytes());

        let handle = GuestHandle::from_raw(0x0001_0005);
        let tls = encode_tls_slot(handle);
        assert!(
            tls[TLS_IPC_BUFFER_OFFSET..TLS_IPC_BUFFER_OFFSET + TLS_IPC_BUFFER_SIZE]
                .iter()
                .all(|&b| b == 0)
        );
        assert_eq!(
            &tls[TLS_MAIN_THREAD_HANDLE_OFFSET..TLS_MAIN_THREAD_HANDLE_OFFSET + 4],
            &0x0001_0005_u32.to_le_bytes()
        );
        assert_eq!(
            &tls[TLS_THREAD_PTR_OFFSET..TLS_THREAD_PTR_OFFSET + 8],
            &0_u64.to_le_bytes()
        );
    }

    #[test]
    fn syscall_available_hints_cover_implemented_svcs() {
        let (h0, h1, h2) = syscall_available_hints();
        // Spot-check key implemented SVCs and unimplemented gaps.
        assert_ne!(h0 & (1_u64 << (SvcId::SetHeapSize as u8)), 0);
        assert_ne!(h0 & (1_u64 << (SvcId::ExitProcess as u8)), 0);
        assert_ne!(h0 & (1_u64 << (SvcId::ConnectToNamedPort as u8)), 0);
        assert_ne!(h0 & (1_u64 << (SvcId::SendSyncRequest as u8)), 0);
        assert_ne!(h0 & (1_u64 << (SvcId::GetInfo as u8)), 0);
        assert_eq!(h0 & 1_u64, 0); // 0x00 is not an SVC
        assert_eq!(h0 & (1_u64 << 0x20), 0); // 0x20 not implemented
        assert_eq!(h0 & (1_u64 << 0x28), 0); // 0x28 not implemented
        assert_eq!(h0.count_ones(), 49);
        assert_ne!(h1 & (1_u64 << (SvcId::CreateEvent as u8 - 64)), 0);
        assert_ne!(h1 & (1_u64 << (SvcId::MapTransferMemory as u8 - 64)), 0);
        assert_ne!(h1 & (1_u64 << (SvcId::UnmapTransferMemory as u8 - 64)), 0);
        assert_ne!(h1 & (1_u64 << (SvcId::FlushProcessDataCache as u8 - 64)), 0);
        assert_eq!(h1.count_ones(), 4);
        assert_eq!(h2, 0);
    }

    #[test]
    fn plan_homebrew_boot_serializes_all_required_keys_and_validates_kpage_table_containment() {
        let img = make_minimal_nro();
        let cfg = HomebrewBootConfig {
            argv: "nxdiag.nro --verbose".to_owned(),
            hos_version: (19, 0, 1),
            ..HomebrewBootConfig::default()
        };

        let req_code_size = compute_required_code_region_size(&img, &cfg).unwrap();
        // NRO total_size = 0x3000 (.text 0x1000 + .ro 0x1000 + .bss 0x1000),
        // + trampoline 0x1000 + config 0x1000 = 0x5000.
        assert_eq!(req_code_size, ByteLen::new(0x5000));

        let pt = make_page_table(HOS_ASLR_START_39, req_code_size.get());
        let main_handle = GuestHandle::from_raw(0x0002_0001);
        let plan = plan_homebrew_boot(&img, &pt, main_handle, &cfg).unwrap();

        assert_eq!(plan.entry_va, GuestVAddr::new(HOS_ASLR_START_39));
        assert_eq!(
            plan.exit_trampoline_va,
            GuestVAddr::new(HOS_ASLR_START_39 + 0x3000)
        );
        assert_eq!(plan.exit_trampoline_size, ByteLen::new(GUEST_PAGE_SIZE));
        assert_eq!(plan.config_va, GuestVAddr::new(HOS_ASLR_START_39 + 0x4000));
        assert_eq!(plan.config_size, ByteLen::new(GUEST_PAGE_SIZE));
        assert_eq!(plan.code_region_size, req_code_size);
        assert_eq!(plan.stack_size, ByteLen::new(DEFAULT_MAIN_STACK_SIZE));
        assert_eq!(
            plan.stack_top_va.get(),
            plan.stack_base_va.get() + DEFAULT_MAIN_STACK_SIZE
        );
        assert_eq!(plan.stack_top_va.get() & 0xF, 0);
        assert_eq!(plan.tls_va, pt.kernel_map_region().start);
        assert_eq!(plan.tls_page_size, ByteLen::new(GUEST_PAGE_SIZE));

        // Verify KPageTable::can_contain for every planned region.
        for seg in &plan.nro_plan.segments {
            assert!(pt.can_contain(seg.va, seg.mem_size, seg.state));
        }
        assert!(pt.can_contain(
            plan.exit_trampoline_va,
            plan.exit_trampoline_size,
            MemoryState::Code
        ));
        assert!(pt.can_contain(plan.config_va, plan.config_size, MemoryState::CodeData));
        assert!(pt.can_contain(plan.stack_base_va, plan.stack_size, MemoryState::Stack));
        assert!(pt.can_contain(plan.tls_va, plan.tls_page_size, MemoryState::ThreadLocal));

        // Verify initial CpuContext registers.
        let ctx = &plan.initial_context;
        assert_eq!(ctx.pc, plan.entry_va);
        assert_eq!(ctx.sp, plan.stack_top_va.get());
        assert_eq!(ctx.gpr(0), Some(plan.config_va.get()));
        assert_eq!(ctx.gpr(1), Some(LIBNX_NORMAL_BOOT_X1));
        assert_eq!(LIBNX_NORMAL_BOOT_X1, u64::MAX);
        assert_eq!(ctx.gpr(30), Some(plan.exit_trampoline_va.get()));
        assert_eq!(ctx.tpidrro_el0, plan.tls_va.get());

        // Verify standalone helper matches plan.
        assert_eq!(
            build_initial_cpu_context(
                plan.entry_va,
                plan.stack_top_va,
                plan.config_va,
                plan.exit_trampoline_va,
                plan.tls_va
            ),
            plan.initial_context
        );

        // Verify TLS slot contains main_thread_handle at 0x110.
        assert_eq!(
            &plan.tls_slot_image[TLS_MAIN_THREAD_HANDLE_OFFSET..TLS_MAIN_THREAD_HANDLE_OFFSET + 4],
            &main_handle.raw().to_le_bytes()
        );
    }

    #[test]
    fn plan_homebrew_boot_serializes_config_entries_byte_for_byte() {
        let img = make_minimal_nro();
        let cfg = HomebrewBootConfig {
            argv: "nxdiag.nro --verbose".to_owned(),
            hos_version: (19, 0, 1),
            ..HomebrewBootConfig::default()
        };
        let req_code_size = compute_required_code_region_size(&img, &cfg).unwrap();
        let pt = make_page_table(HOS_ASLR_START_39, req_code_size.get());
        let main_handle = GuestHandle::from_raw(0x0002_0001);
        let plan = plan_homebrew_boot(&img, &pt, main_handle, &cfg).unwrap();

        // Verify serialized ConfigEntry table byte-for-byte for every emitted key (0,1,5,6,7,14,16,17).
        assert_eq!(plan.config_entries.len(), 8);
        assert_eq!(
            plan.config_image.len(),
            usize::try_from(GUEST_PAGE_SIZE).unwrap()
        );
        let (h0, h1, h2) = syscall_available_hints();
        let expected_entries = [
            ConfigEntry::new(
                ConfigEntryKey::MainThreadHandle,
                0,
                u64::from(main_handle.raw()),
                0,
            ),
            ConfigEntry::new(ConfigEntryKey::AppletType, 0, APPLET_TYPE_APPLICATION, 0),
            ConfigEntry::new(ConfigEntryKey::Argv, 0, 0, plan.argv_va.get()),
            ConfigEntry::new(ConfigEntryKey::SyscallAvailableHint, 0, h0, h1),
            ConfigEntry::new(ConfigEntryKey::SyscallAvailableHint2, 0, h2, 0),
            ConfigEntry::new(
                ConfigEntryKey::RandomSeed,
                0,
                DEFAULT_RANDOM_SEED[0],
                DEFAULT_RANDOM_SEED[1],
            ),
            ConfigEntry::new(ConfigEntryKey::HosVersion, 0, make_hos_version(19, 0, 1), 0),
            ConfigEntry::end_of_list(),
        ];

        let expected_keys: [u32; 8] = [1, 7, 5, 6, 17, 14, 16, 0];
        for (idx, (&exp, &exp_key)) in expected_entries
            .iter()
            .zip(expected_keys.iter())
            .enumerate()
        {
            assert_eq!(plan.config_entries[idx], exp);
            assert_eq!(exp.key, exp_key);
            let off = idx * CONFIG_ENTRY_SIZE;
            let raw_slice = &plan.config_image[off..off + CONFIG_ENTRY_SIZE];
            assert_eq!(raw_slice, &exp.to_le_bytes());
            let decoded = <ConfigEntry as GuestPod>::from_le_bytes(raw_slice).unwrap();
            assert_eq!(decoded, exp);
            if decoded.key == ConfigEntryKey::HosVersion.raw() {
                assert_eq!(decoded.value[1], 0);
            }
        }

        // Verify NUL-terminated argv string immediately follows the ConfigEntry table.
        let argv_offset = usize::try_from(plan.argv_va.get() - plan.config_va.get()).unwrap();
        assert_eq!(argv_offset, 8 * CONFIG_ENTRY_SIZE);
        let argv_bytes = b"nxdiag.nro --verbose\0";
        assert_eq!(
            &plan.config_image[argv_offset..argv_offset + argv_bytes.len()],
            argv_bytes
        );
    }

    #[test]
    fn plan_homebrew_boot_emits_optional_entries_when_configured() {
        let img = make_minimal_nro();
        let cfg = HomebrewBootConfig {
            override_heap: Some((GuestVAddr::new(0x1_0000_0000), ByteLen::new(0x200_0000))),
            user_id_storage_va: Some(GuestVAddr::new(0x2_0000_0000)),
            last_load_result: Some(0x0000_0E01),
            ..HomebrewBootConfig::default()
        };
        assert_eq!(cfg.argv, DEFAULT_ARGV);
        let req = compute_required_code_region_size(&img, &cfg).unwrap();
        let pt = make_page_table(HOS_ASLR_START_39, req.get());
        let plan = plan_homebrew_boot(&img, &pt, GuestHandle::from_raw(0x10), &cfg).unwrap();

        assert_eq!(plan.config_entries.len(), 11);
        assert!(
            plan.config_entries
                .iter()
                .any(|e| e.key == ConfigEntryKey::OverrideHeap.raw()
                    && e.value == [0x1_0000_0000, 0x200_0000])
        );
        assert!(
            plan.config_entries
                .iter()
                .any(|e| e.key == ConfigEntryKey::UserIdStorage.raw()
                    && e.value == [0x2_0000_0000, 0])
        );
        assert!(
            plan.config_entries
                .iter()
                .any(|e| e.key == ConfigEntryKey::LastLoadResult.raw()
                    && e.value == [0x0000_0E01, 0])
        );
        assert_eq!(
            plan.config_entries.last(),
            Some(&ConfigEntry::end_of_list())
        );
    }

    #[test]
    fn plan_homebrew_boot_rejects_invalid_inputs_fail_closed() {
        let img = make_minimal_nro();
        let cfg = HomebrewBootConfig::default();
        let req = compute_required_code_region_size(&img, &cfg).unwrap();
        let pt = make_page_table(HOS_ASLR_START_39, req.get());

        // Reject invalid / pseudo handles.
        for bad_raw in [
            INVALID_GUEST_HANDLE,
            PSEUDO_HANDLE_CURRENT_PROCESS,
            PSEUDO_HANDLE_CURRENT_THREAD,
        ] {
            let bad = GuestHandle::from_raw(bad_raw);
            assert_eq!(
                plan_homebrew_boot(&img, &pt, bad, &cfg),
                Err(HomebrewBootError::InvalidMainThreadHandle(bad))
            );
        }

        // Reject empty or misaligned stack.
        let mut bad_stack = cfg.clone();
        bad_stack.main_stack_size = ByteLen::ZERO;
        assert_eq!(
            plan_homebrew_boot(&img, &pt, GuestHandle::from_raw(1), &bad_stack),
            Err(HomebrewBootError::EmptyStack)
        );
        bad_stack.main_stack_size = ByteLen::new(0x1234);
        assert_eq!(
            plan_homebrew_boot(&img, &pt, GuestHandle::from_raw(1), &bad_stack),
            Err(HomebrewBootError::Misaligned {
                value: 0x1234,
                align: GUEST_PAGE_SIZE,
            })
        );

        // Reject NUL in argv and overlong argv.
        let mut bad_argv = cfg.clone();
        bad_argv.argv = "a\0b".to_owned();
        assert_eq!(
            plan_homebrew_boot(&img, &pt, GuestHandle::from_raw(1), &bad_argv),
            Err(HomebrewBootError::ArgvContainsNul)
        );
        bad_argv.argv = "x".repeat(MAX_ARGV_BYTES);
        assert_eq!(
            plan_homebrew_boot(&img, &pt, GuestHandle::from_raw(1), &bad_argv),
            Err(HomebrewBootError::ArgvTooLong {
                len: MAX_ARGV_BYTES + 1,
                max: MAX_ARGV_BYTES,
            })
        );

        // Exact boundary: `MAX_ARGV_BYTES - 1` chars + 1 NUL == `MAX_ARGV_BYTES` is accepted.
        let max_valid_cfg = HomebrewBootConfig {
            argv: "x".repeat(MAX_ARGV_BYTES - 1),
            ..HomebrewBootConfig::default()
        };
        let max_req = compute_required_code_region_size(&img, &max_valid_cfg).unwrap();
        let max_pt = make_page_table(HOS_ASLR_START_39, max_req.get());
        let max_plan =
            plan_homebrew_boot(&img, &max_pt, GuestHandle::from_raw(1), &max_valid_cfg).unwrap();
        assert_eq!(max_plan.config_size, ByteLen::new(2 * GUEST_PAGE_SIZE));

        // Reject too-small code_region in KPageTable.
        let small_pt = make_page_table(HOS_ASLR_START_39, 0x4000);
        assert!(matches!(
            plan_homebrew_boot(&img, &small_pt, GuestHandle::from_raw(1), &cfg),
            Err(HomebrewBootError::RegionContainmentFailed {
                state: MemoryState::CodeData,
                ..
            })
        ));
    }

    #[test]
    fn homebrew_boot_error_display_and_source_cover_all_variants() {
        let cases: &[(HomebrewBootError, &str, bool)] = &[
            (
                HomebrewBootError::Misaligned {
                    value: 0x10,
                    align: 0x1000,
                },
                "not aligned",
                false,
            ),
            (
                HomebrewBootError::InvalidMainThreadHandle(GuestHandle::from_raw(
                    PSEUDO_HANDLE_CURRENT_THREAD,
                )),
                "invalid main thread handle",
                false,
            ),
            (HomebrewBootError::EmptyStack, "non-zero", false),
            (
                HomebrewBootError::ArgvTooLong {
                    len: 5000,
                    max: 4096,
                },
                "exceeds maximum",
                false,
            ),
            (HomebrewBootError::ArgvContainsNul, "NUL", false),
            (HomebrewBootError::Overflow, "overflow", false),
            (
                HomebrewBootError::RegionContainmentFailed {
                    state: MemoryState::Code,
                    addr: GuestVAddr::new(0x1000),
                    len: ByteLen::new(0x1000),
                },
                "does not fit",
                false,
            ),
            (
                HomebrewBootError::from(LoaderError::EmptySegment),
                "NRO loader error",
                true,
            ),
        ];

        for &(err, needle, has_source) in cases {
            let msg = err.to_string();
            assert!(
                msg.contains(needle),
                "expected '{needle}' in Display output '{msg}'"
            );
            assert_eq!(err.source().is_some(), has_source);
        }
    }
}
