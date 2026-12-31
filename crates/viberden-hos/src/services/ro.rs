//! Horizon OS `ro` (`ldr:ro`, `ro:1`, `ro:dmnt`) pure Layer 1 services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/ro/ro.cpp`, `ro_nro_utils.cpp`, `ro_results.h`, `ro_types.h`.
//! Implements:
//! - [`RoService`] (`IRoInterface` for `ldr:ro` and `ro:1`):
//!   `0:LoadModule`, `1:UnloadModule`, `2:LoadNrr`, `3:UnloadNrr`, `4:Initialize`, `10:LoadNrrEx`.
//! - [`RoDebugMonitorService`] (`ro:dmnt::IDebugMonitorInterface`):
//!   `0:GetProcessModuleInfo` (fail-closed unimplemented).

use std::sync::{Arc, Mutex};

use viberden_memory_model::GuestMemoryAccess;
use viberden_types::{ByteLen, GuestVAddr};

use crate::container::crypto::sha256;
use crate::handle_table::ResolvedHandle;
use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;
use crate::svc::KernelState;

/// Horizon OS `ErrorModule::RO` (`22`).
const RO_ERROR_MODULE: u16 = 22;
/// Page alignment required by `ro` for NRR/NRO/BSS addresses and sizes (`4 KiB`).
pub const RO_PAGE_SIZE: u64 = 0x1000;
/// Maximum simultaneously registered NRR regions per session (`0x100`, matching Vibeden).
pub const MAX_NRR_INFOS: usize = 0x100;
/// Maximum simultaneously loaded NRO modules per session (`0x100`, matching Vibeden).
pub const MAX_NRO_INFOS: usize = 0x100;
/// Explicit anti-OOM cap for a single NRR image read from guest RAM (`16 MiB`).
const MAX_NRR_IMAGE_BYTES: u64 = 16 * 1024 * 1024;
/// Explicit anti-OOM cap for a single NRO image read from guest RAM (`256 MiB`).
const MAX_NRO_IMAGE_BYTES: u64 = 256 * 1024 * 1024;
/// Fixed size of the `NRO0` binary header (`0x80` bytes).
const NRO_HEADER_BYTES: usize = 0x80;
/// 4-byte NRO header magic (`"NRO0"` at offset `0x10`).
const NRO_MAGIC: [u8; 4] = *b"NRO0";

const fn ro_result(description: u16) -> ResultCode {
    ResultCode::from_raw((RO_ERROR_MODULE as u32) | ((description as u32) << 9))
}

/// RO: out of address space (`module = 22, desc = 2`).
pub const RO_RESULT_OUT_OF_ADDRESS_SPACE: ResultCode = ro_result(2);
/// RO: module already loaded (`module = 22, desc = 3`).
pub const RO_RESULT_ALREADY_LOADED: ResultCode = ro_result(3);
/// RO: invalid NRO image header or segment layout (`module = 22, desc = 4`).
pub const RO_RESULT_INVALID_NRO: ResultCode = ro_result(4);
/// RO: invalid NRR header or hash table (`module = 22, desc = 6`).
pub const RO_RESULT_INVALID_NRR: ResultCode = ro_result(6);
/// RO: too many NRO modules (`module = 22, desc = 7`).
pub const RO_RESULT_TOO_MANY_NRO: ResultCode = ro_result(7);
/// RO: too many NRR regions (`module = 22, desc = 8`).
pub const RO_RESULT_TOO_MANY_NRR: ResultCode = ro_result(8);
/// RO: NRO SHA-256 hash not authorized by any registered NRR (`module = 22, desc = 9`).
pub const RO_RESULT_NOT_AUTHORIZED: ResultCode = ro_result(9);
/// RO: invalid address (`module = 22, desc = 1025`).
pub const RO_RESULT_INVALID_ADDRESS: ResultCode = ro_result(1025);
/// RO: invalid size (`module = 22, desc = 1026`).
pub const RO_RESULT_INVALID_SIZE: ResultCode = ro_result(1026);
/// RO: NRO not loaded (`module = 22, desc = 1028`).
pub const RO_RESULT_NOT_LOADED: ResultCode = ro_result(1028);
/// RO: NRR not registered (`module = 22, desc = 1029`).
pub const RO_RESULT_NOT_REGISTERED: ResultCode = ro_result(1029);
/// RO: invalid session (`module = 22, desc = 1030`).
pub const RO_RESULT_INVALID_SESSION: ResultCode = ro_result(1030);
/// RO: invalid process (`module = 22, desc = 1031`).
pub const RO_RESULT_INVALID_PROCESS: ResultCode = ro_result(1031);

/// 4-byte NRR header magic (`"NRR0"`).
pub const NRR_MAGIC: [u8; 4] = *b"NRR0";
/// SHA-256 hash entry size in bytes inside an NRR hash table.
pub const NRR_SHA256_HASH_SIZE: usize = 32;
/// Body offset for standard Switch 1 NRR headers (`0x330`, `sizeof(NrrHeader) == 0x350`).
pub const NRR_STANDARD_BODY_OFFSET: usize = 0x330;
/// Body offset for Switch 2 extended NRR headers (`layout[6] == 1`, `0x4B0`).
pub const NRR_LONG_BODY_OFFSET: usize = 0x4B0;
/// Size of the fixed NRR metadata body following the signature region (`0x20` bytes).
pub const NRR_BODY_SIZE: usize = 0x20;
/// Byte offset of `hashes_offset` relative to the NRR metadata body (`+0x10`).
const NRR_BODY_HASHES_OFFSET_REL: usize = 0x10;
/// Byte offset of `num_hashes` relative to the NRR metadata body (`+0x14`).
const NRR_BODY_NUM_HASHES_REL: usize = 0x14;

/// Discriminant for standard (Switch 1) vs. extended (Switch 2) NRR header layouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NrrLayoutKind {
    /// Switch 1 standard NRR (`header[6] == 0`, metadata body at `0x330`).
    Standard,
    /// Switch 2 extended NRR (`header[6] == 1`, metadata body at `0x4B0`).
    Switch2Extended,
}

/// Validated metadata parsed from an NRR binary header (standard or Switch 2 extended).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedNrrHeader {
    /// Detected header layout variant.
    pub layout: NrrLayoutKind,
    /// Program ID recorded at `body_offset + 0x00`.
    pub program_id: u64,
    /// Declared NRR image size at `body_offset + 0x08`.
    pub declared_size: u32,
    /// Raw NRR kind byte at `body_offset + 0x0C`.
    pub nrr_kind: u8,
    /// Byte offset of the SHA-256 hash array (`body_offset + 0x10`).
    pub hashes_offset: u32,
    /// Number of 32-byte SHA-256 hashes (`body_offset + 0x14`).
    pub num_hashes: u32,
}

/// Parses and validates a standard Switch 1 (`header[6] == 0`) or Switch 2 extended
/// (`header[6] == 1`) NRR header against `nrr_size`, checking bounds for the SHA-256 hash list.
///
/// Reference: `Vibeden/src/core/hle/service/ro/ro.cpp:379-397`.
pub fn parse_nrr_header(bytes: &[u8], nrr_size: u64) -> Result<ParsedNrrHeader, ResultCode> {
    if bytes.get(0..4) != Some(NRR_MAGIC.as_slice()) {
        return Err(RO_RESULT_INVALID_NRR);
    }
    let layout_flag = bytes.get(6).copied().ok_or(RO_RESULT_INVALID_NRR)?;
    let (layout, body_offset) = match layout_flag {
        0 => (NrrLayoutKind::Standard, NRR_STANDARD_BODY_OFFSET),
        1 => (NrrLayoutKind::Switch2Extended, NRR_LONG_BODY_OFFSET),
        _ => return Err(RO_RESULT_INVALID_NRR),
    };
    let min_header_len = body_offset
        .checked_add(NRR_BODY_SIZE)
        .ok_or(RO_RESULT_INVALID_NRR)?;
    let min_header_u64 = u64::try_from(min_header_len).map_err(|_| RO_RESULT_INVALID_NRR)?;
    if nrr_size < min_header_u64 || bytes.len() < min_header_len {
        return Err(RO_RESULT_INVALID_NRR);
    }
    let program_id = read_u64_le(bytes, body_offset).ok_or(RO_RESULT_INVALID_NRR)?;
    let declared_size =
        read_u32_le(bytes, body_offset.saturating_add(8)).ok_or(RO_RESULT_INVALID_NRR)?;
    let nrr_kind = bytes
        .get(body_offset.saturating_add(12))
        .copied()
        .ok_or(RO_RESULT_INVALID_NRR)?;
    let hashes_offset = read_u32_le(
        bytes,
        body_offset.saturating_add(NRR_BODY_HASHES_OFFSET_REL),
    )
    .ok_or(RO_RESULT_INVALID_NRR)?;
    let num_hashes = read_u32_le(bytes, body_offset.saturating_add(NRR_BODY_NUM_HASHES_REL))
        .ok_or(RO_RESULT_INVALID_NRR)?;

    let hashes_offset_u64 = u64::from(hashes_offset);
    if hashes_offset_u64 > nrr_size {
        return Err(RO_RESULT_INVALID_NRR);
    }
    let remaining = nrr_size.saturating_sub(hashes_offset_u64);
    let max_hashes = remaining
        .checked_div(NRR_SHA256_HASH_SIZE as u64)
        .unwrap_or(0);
    if u64::from(num_hashes) > max_hashes {
        return Err(RO_RESULT_INVALID_NRR);
    }

    Ok(ParsedNrrHeader {
        layout,
        program_id,
        declared_size,
        nrr_kind,
        hashes_offset,
        num_hashes,
    })
}

/// Extracts all validated 32-byte SHA-256 NRO hashes from a complete NRR image buffer (supporting
/// both Switch 1 standard and Switch 2 extended `header[6] == 1` layouts).
pub fn parse_nrr_hashes(
    bytes: &[u8],
) -> Result<(ParsedNrrHeader, Vec<[u8; NRR_SHA256_HASH_SIZE]>), ResultCode> {
    let nrr_size = u64::try_from(bytes.len()).map_err(|_| RO_RESULT_INVALID_NRR)?;
    let header = parse_nrr_header(bytes, nrr_size)?;
    let start = usize::try_from(header.hashes_offset).map_err(|_| RO_RESULT_INVALID_NRR)?;
    let count = usize::try_from(header.num_hashes).map_err(|_| RO_RESULT_INVALID_NRR)?;
    let total_bytes = count
        .checked_mul(NRR_SHA256_HASH_SIZE)
        .ok_or(RO_RESULT_INVALID_NRR)?;
    let end = start
        .checked_add(total_bytes)
        .ok_or(RO_RESULT_INVALID_NRR)?;
    let hash_slice = bytes.get(start..end).ok_or(RO_RESULT_INVALID_NRR)?;
    let mut hashes = Vec::with_capacity(count);
    for &chunk in hash_slice.as_chunks::<NRR_SHA256_HASH_SIZE>().0 {
        hashes.push(chunk);
    }
    Ok((header, hashes))
}

/// NRR kind distinguishing user-mode `ldr:ro` from JIT plugin `ro:1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub enum NrrKind {
    /// Standard userland NRR (`ldr:ro`).
    User = 0,
    /// JIT plugin NRR (`ro:1`).
    JitPlugin = 1,
}

/// Static command table for `IRoInterface` (`ldr:ro`, `ro:1`).
pub const RO_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "LoadModule",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "UnloadModule",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "LoadNrr",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "UnloadNrr",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "LoadNrrEx",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `ro:dmnt::IDebugMonitorInterface`.
pub const RO_DMNT_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GetProcessModuleInfo",
    status: ServiceCmdStatus::Unimplemented,
}];

/// Registered NRR entry tracked in [`RoState`].
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct NrrEntry {
    /// Guest NRR heap address (page-aligned).
    pub nrr_address: u64,
    /// Guest NRR heap size (non-zero, page-aligned).
    pub nrr_size: u64,
    /// NRR kind (`User` or `JitPlugin`).
    pub kind: NrrKind,
    /// Validated 32-byte SHA-256 NRO hashes parsed from this NRR image.
    pub hashes: Vec<[u8; NRR_SHA256_HASH_SIZE]>,
}

/// Loaded NRO module entry tracked in [`RoState`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct NroEntry {
    /// Mapped base address returned to the guest.
    pub base_address: u64,
    /// Guest NRO heap source address.
    pub nro_address: u64,
    /// Guest NRO heap size.
    pub nro_size: u64,
    /// Guest BSS heap address.
    pub bss_address: u64,
    /// Guest BSS heap size.
    pub bss_size: u64,
    /// 32-byte module build ID (`NRO0` header offset `0x40..0x60`).
    pub module_id: [u8; 32],
}

/// Per-session bounded NRR/NRO registry state shared across `ldr:ro` and `ro:1`.
#[derive(Debug, Clone, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct RoState {
    /// Registered NRR entries (bounded by [`MAX_NRR_INFOS`]).
    pub nrr_entries: Vec<NrrEntry>,
    /// Loaded NRO entries (bounded by [`MAX_NRO_INFOS`]).
    pub nro_entries: Vec<NroEntry>,
}

impl RoState {
    /// Creates an empty [`RoState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nrr_entries: Vec::new(),
            nro_entries: Vec::new(),
        }
    }

    /// Registers an NRR region without hashes (unit-test / validation helper).
    pub fn load_nrr(
        &mut self,
        nrr_address: u64,
        nrr_size: u64,
        kind: NrrKind,
    ) -> Result<(), ResultCode> {
        self.load_nrr_with_hashes(nrr_address, nrr_size, kind, Vec::new())
    }

    /// Registers an NRR region along with its parsed SHA-256 hash list.
    pub fn load_nrr_with_hashes(
        &mut self,
        nrr_address: u64,
        nrr_size: u64,
        kind: NrrKind,
        hashes: Vec<[u8; NRR_SHA256_HASH_SIZE]>,
    ) -> Result<(), ResultCode> {
        validate_address_and_non_zero_size(nrr_address, nrr_size)?;
        if self
            .nrr_entries
            .iter()
            .any(|e| e.nrr_address == nrr_address)
        {
            return Err(RO_RESULT_INVALID_ADDRESS);
        }
        if self.nrr_entries.len() >= MAX_NRR_INFOS {
            return Err(RO_RESULT_TOO_MANY_NRR);
        }
        self.nrr_entries.push(NrrEntry {
            nrr_address,
            nrr_size,
            kind,
            hashes,
        });
        Ok(())
    }

    /// Returns `true` iff any currently registered NRR authorizes `nro_sha256`.
    #[must_use]
    pub fn has_authorized_hash(&self, nro_sha256: &[u8; NRR_SHA256_HASH_SIZE]) -> bool {
        self.nrr_entries
            .iter()
            .any(|entry| entry.hashes.iter().any(|h| h == nro_sha256))
    }

    /// Returns `true` iff a module with `module_id` is already loaded.
    #[must_use]
    pub fn has_module_id(&self, module_id: &[u8; 32]) -> bool {
        self.nro_entries
            .iter()
            .any(|entry| &entry.module_id == module_id)
    }

    /// Unregisters a previously registered NRR region by address.
    pub fn unload_nrr(&mut self, nrr_address: u64) -> Result<(), ResultCode> {
        if !is_page_aligned(nrr_address) {
            return Err(RO_RESULT_INVALID_ADDRESS);
        }
        let Some(pos) = self
            .nrr_entries
            .iter()
            .position(|e| e.nrr_address == nrr_address)
        else {
            return Err(RO_RESULT_NOT_REGISTERED);
        };
        self.nrr_entries.remove(pos);
        Ok(())
    }

    /// Registers a loaded NRO module after validating sizes, alignment, overflow, and capacity.
    pub fn load_module(
        &mut self,
        nro_address: u64,
        nro_size: u64,
        bss_address: u64,
        bss_size: u64,
    ) -> Result<u64, ResultCode> {
        self.register_mapped_module(
            nro_address,
            nro_address,
            nro_size,
            bss_address,
            bss_size,
            [0; 32],
        )?;
        Ok(nro_address)
    }

    /// Records a mapped NRO module at `base_address` with its validated `module_id`.
    pub fn register_mapped_module(
        &mut self,
        base_address: u64,
        nro_address: u64,
        nro_size: u64,
        bss_address: u64,
        bss_size: u64,
        module_id: [u8; 32],
    ) -> Result<(), ResultCode> {
        validate_address_and_non_zero_size(nro_address, nro_size)?;
        validate_address_and_size(bss_address, bss_size)?;
        if !is_page_aligned(base_address) {
            return Err(RO_RESULT_INVALID_ADDRESS);
        }
        if nro_size.checked_add(bss_size).is_none() {
            return Err(RO_RESULT_INVALID_SIZE);
        }
        if self.nro_entries.iter().any(|e| {
            e.nro_address == nro_address
                || e.base_address == base_address
                || (module_id != [0; 32] && e.module_id == module_id)
        }) {
            return Err(RO_RESULT_ALREADY_LOADED);
        }
        if self.nro_entries.len() >= MAX_NRO_INFOS {
            return Err(RO_RESULT_TOO_MANY_NRO);
        }
        self.nro_entries.push(NroEntry {
            base_address,
            nro_address,
            nro_size,
            bss_address,
            bss_size,
            module_id,
        });
        Ok(())
    }

    /// Removes and returns a previously loaded NRO module by its mapped base address.
    pub fn take_loaded_module(&mut self, base_address: u64) -> Result<NroEntry, ResultCode> {
        if !is_page_aligned(base_address) {
            return Err(RO_RESULT_INVALID_ADDRESS);
        }
        let Some(pos) = self
            .nro_entries
            .iter()
            .position(|e| e.base_address == base_address)
        else {
            return Err(RO_RESULT_NOT_LOADED);
        };
        Ok(self.nro_entries.remove(pos))
    }

    /// Unloads a previously loaded NRO module by its mapped base address.
    pub fn unload_module(&mut self, base_address: u64) -> Result<(), ResultCode> {
        let _ = self.take_loaded_module(base_address)?;
        Ok(())
    }
}

/// Validated `NRO0` header fields extracted during `ldr:ro::LoadModule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ValidatedNroLayout {
    rx_size: u64,
    ro_size: u64,
    rw_size: u64,
    module_id: [u8; 32],
}

/// Validates an `NRO0` binary header against expected `nro_size` and `bss_size`
/// (`Vibeden/src/core/hle/service/ro/ro.cpp:232-284`).
#[expect(
    clippy::similar_names,
    reason = "rx, ro and rw are the NRO segment names"
)]
fn validate_nro_header(
    bytes: &[u8],
    expected_nro_size: u64,
    expected_bss_size: u64,
) -> Result<ValidatedNroLayout, ResultCode> {
    if bytes.len() < NRO_HEADER_BYTES || bytes.get(0x10..0x14) != Some(NRO_MAGIC.as_slice()) {
        return Err(RO_RESULT_INVALID_NRO);
    }
    let nro_size = u64::from(read_u32_le(bytes, 0x18).ok_or(RO_RESULT_INVALID_NRO)?);
    let text_ofs = u64::from(read_u32_le(bytes, 0x20).ok_or(RO_RESULT_INVALID_NRO)?);
    let text_size = u64::from(read_u32_le(bytes, 0x24).ok_or(RO_RESULT_INVALID_NRO)?);
    let ro_ofs = u64::from(read_u32_le(bytes, 0x28).ok_or(RO_RESULT_INVALID_NRO)?);
    let ro_size = u64::from(read_u32_le(bytes, 0x2C).ok_or(RO_RESULT_INVALID_NRO)?);
    let rw_ofs = u64::from(read_u32_le(bytes, 0x30).ok_or(RO_RESULT_INVALID_NRO)?);
    let rw_size = u64::from(read_u32_le(bytes, 0x34).ok_or(RO_RESULT_INVALID_NRO)?);
    let bss_size = u64::from(read_u32_le(bytes, 0x38).ok_or(RO_RESULT_INVALID_NRO)?);

    if nro_size != expected_nro_size || bss_size != expected_bss_size {
        return Err(RO_RESULT_INVALID_NRO);
    }
    if !is_page_aligned(text_size)
        || !is_page_aligned(ro_size)
        || !is_page_aligned(rw_size)
        || !is_page_aligned(bss_size)
    {
        return Err(RO_RESULT_INVALID_NRO);
    }
    if text_ofs != 0
        || text_ofs.checked_add(text_size) != Some(ro_ofs)
        || ro_ofs.checked_add(ro_size) != Some(rw_ofs)
        || rw_ofs.checked_add(rw_size) != Some(nro_size)
    {
        return Err(RO_RESULT_INVALID_NRO);
    }
    let id_slice = bytes.get(0x40..0x60).ok_or(RO_RESULT_INVALID_NRO)?;
    let module_id: [u8; 32] = id_slice.try_into().map_err(|_| RO_RESULT_INVALID_NRO)?;
    Ok(ValidatedNroLayout {
        rx_size: text_size,
        ro_size,
        rw_size,
        module_id,
    })
}

/// Deferred Step 3 `ldr:ro` operation executed outside `KernelLock` with guest RAM access.
#[derive(Debug, Clone)]
pub(crate) enum PendingRoOp {
    /// Reads and validates an NRR image from guest memory, storing its SHA-256 hash list.
    LoadNrr {
        nrr_address: u64,
        nrr_size: u64,
        kind: NrrKind,
        state: Arc<Mutex<RoState>>,
        session_nrrs: Arc<Mutex<Vec<u64>>>,
        is_domain: bool,
    },
    /// Reads, validates, SHA-256 authorizes, and maps an NRO + optional BSS into `AliasCode`.
    LoadModule {
        nro_address: u64,
        nro_size: u64,
        bss_address: u64,
        bss_size: u64,
        state: Arc<Mutex<RoState>>,
        is_domain: bool,
    },
}

impl PendingRoOp {
    /// Returns whether the originating IPC session is a CMIF domain.
    #[must_use]
    pub(crate) const fn is_domain(&self) -> bool {
        match *self {
            Self::LoadNrr { is_domain, .. } | Self::LoadModule { is_domain, .. } => is_domain,
        }
    }

    /// Executes the deferred guest-memory read and kernel mapping update, returning the final
    /// Horizon [`ResultCode`] and CMIF raw output payload bytes.
    pub(crate) fn execute(
        &self,
        kernel: &mut KernelState,
        hle_mem: &mut dyn GuestMemoryAccess,
    ) -> (ResultCode, Vec<u8>) {
        match self {
            Self::LoadNrr {
                nrr_address,
                nrr_size,
                kind,
                state,
                session_nrrs,
                ..
            } => {
                let rc =
                    execute_load_nrr(*nrr_address, *nrr_size, *kind, state, session_nrrs, hle_mem);
                (rc, Vec::new())
            }
            Self::LoadModule {
                nro_address,
                nro_size,
                bss_address,
                bss_size,
                state,
                ..
            } => match execute_load_module(
                *nro_address,
                *nro_size,
                *bss_address,
                *bss_size,
                state,
                kernel,
                hle_mem,
            ) {
                Ok(base_va) => (ResultCode::SUCCESS, base_va.to_le_bytes().to_vec()),
                Err(rc) => (rc, Vec::new()),
            },
        }
    }
}

fn execute_load_nrr(
    nrr_address: u64,
    nrr_size: u64,
    kind: NrrKind,
    state: &Arc<Mutex<RoState>>,
    session_nrrs: &Arc<Mutex<Vec<u64>>>,
    hle_mem: &mut dyn GuestMemoryAccess,
) -> ResultCode {
    if nrr_size > MAX_NRR_IMAGE_BYTES {
        return RO_RESULT_INVALID_SIZE;
    }
    let Ok(nrr_len) = usize::try_from(nrr_size) else {
        return RO_RESULT_INVALID_SIZE;
    };
    let mut nrr_bytes = vec![0_u8; nrr_len];
    if hle_mem
        .read_bytes(GuestVAddr::new(nrr_address), &mut nrr_bytes)
        .is_err()
    {
        return RO_RESULT_INVALID_ADDRESS;
    }
    let (_hdr, hashes) = match parse_nrr_hashes(&nrr_bytes) {
        Ok(parsed) => parsed,
        Err(rc) => return rc,
    };
    let Ok(mut guard) = state.lock() else {
        return ResultCode::KERNEL_INVALID_STATE;
    };
    if let Err(rc) = guard.load_nrr_with_hashes(nrr_address, nrr_size, kind, hashes) {
        return rc;
    }
    if let Ok(mut s_guard) = session_nrrs.lock() {
        s_guard.push(nrr_address);
    }
    ResultCode::SUCCESS
}

fn execute_load_module(
    nro_address: u64,
    nro_size: u64,
    bss_address: u64,
    bss_size: u64,
    state: &Arc<Mutex<RoState>>,
    kernel: &mut KernelState,
    hle_mem: &mut dyn GuestMemoryAccess,
) -> Result<u64, ResultCode> {
    validate_address_and_non_zero_size(nro_address, nro_size)?;
    validate_address_and_size(bss_address, bss_size)?;
    let total_size = nro_size
        .checked_add(bss_size)
        .ok_or(RO_RESULT_INVALID_SIZE)?;
    if nro_size > MAX_NRO_IMAGE_BYTES {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    let nro_len = usize::try_from(nro_size).map_err(|_| RO_RESULT_INVALID_SIZE)?;
    let mut nro_bytes = vec![0_u8; nro_len];
    hle_mem
        .read_bytes(GuestVAddr::new(nro_address), &mut nro_bytes)
        .map_err(|_| RO_RESULT_INVALID_ADDRESS)?;

    let layout = validate_nro_header(&nro_bytes, nro_size, bss_size)?;
    let nro_hash = sha256(&nro_bytes);

    {
        let guard = state.lock().map_err(|_| ResultCode::KERNEL_INVALID_STATE)?;
        if !guard.has_authorized_hash(&nro_hash) {
            return Err(RO_RESULT_NOT_AUTHORIZED);
        }
        if guard.has_module_id(&layout.module_id) {
            return Err(RO_RESULT_ALREADY_LOADED);
        }
        if guard.nro_entries.len() >= MAX_NRO_INFOS {
            return Err(RO_RESULT_TOO_MANY_NRO);
        }
    }

    let base_va = kernel
        .page_table()
        .find_free_alias_code_range(ByteLen::new(total_size))
        .ok_or(RO_RESULT_OUT_OF_ADDRESS_SPACE)?;

    kernel.map_alias_code_nro(
        base_va,
        GuestVAddr::new(nro_address),
        ByteLen::new(nro_size),
        GuestVAddr::new(bss_address),
        ByteLen::new(bss_size),
        ByteLen::new(layout.rx_size),
        ByteLen::new(layout.ro_size),
        ByteLen::new(layout.rw_size),
    )?;

    let mut guard = state.lock().map_err(|_| ResultCode::KERNEL_INVALID_STATE)?;
    if let Err(rc) = guard.register_mapped_module(
        base_va.get(),
        nro_address,
        nro_size,
        bss_address,
        bss_size,
        layout.module_id,
    ) {
        let _ = kernel.unmap_alias_code_nro(
            base_va,
            GuestVAddr::new(nro_address),
            ByteLen::new(nro_size),
            GuestVAddr::new(bss_address),
            ByteLen::new(bss_size),
        );
        return Err(rc);
    }
    Ok(base_va.get())
}

const fn is_page_aligned(value: u64) -> bool {
    value & (RO_PAGE_SIZE - 1) == 0
}

fn validate_address_and_non_zero_size(address: u64, size: u64) -> Result<(), ResultCode> {
    if !is_page_aligned(address) {
        return Err(RO_RESULT_INVALID_ADDRESS);
    }
    if size == 0 || !is_page_aligned(size) {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    if address.checked_add(size).is_none() {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    Ok(())
}

fn validate_address_and_size(address: u64, size: u64) -> Result<(), ResultCode> {
    if !is_page_aligned(address) {
        return Err(RO_RESULT_INVALID_ADDRESS);
    }
    if !is_page_aligned(size) {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    if size != 0 && address.checked_add(size).is_none() {
        return Err(RO_RESULT_INVALID_SIZE);
    }
    Ok(())
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(buf: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

/// Horizon OS `IRoInterface` handler (`ldr:ro` or `ro:1`).
#[derive(Debug, viberden_state::SaveState)]
pub struct RoService {
    service_name: &'static str,
    nrr_kind: NrrKind,
    registered_pid: Option<u64>,
    session_nrrs: Arc<Mutex<Vec<u64>>>,
    state: Arc<Mutex<RoState>>,
}

impl RoService {
    /// Creates an `IRoInterface` handler for `service_name` (`"ldr:ro"` or `"ro:1"`) with fresh
    /// [`RoState`].
    #[must_use]
    pub fn new(service_name: &'static str, nrr_kind: NrrKind) -> Self {
        Self::with_state(service_name, nrr_kind, Arc::new(Mutex::new(RoState::new())))
    }

    /// Creates an `IRoInterface` handler sharing `state` across the session.
    #[must_use]
    pub fn with_state(
        service_name: &'static str,
        nrr_kind: NrrKind,
        state: Arc<Mutex<RoState>>,
    ) -> Self {
        Self {
            service_name,
            nrr_kind,
            registered_pid: None,
            session_nrrs: Arc::new(Mutex::new(Vec::new())),
            state,
        }
    }

    fn resolve_and_validate_pid(&self, req: &IpcRequest<'_>) -> Result<u64, ResultCode> {
        let raw_pid = read_u64_le(req.raw_in, 0).ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
        let pid = req.caller_pid.unwrap_or(raw_pid);
        match self.registered_pid {
            Some(registered) if registered == pid => Ok(pid),
            _ => Err(RO_RESULT_INVALID_PROCESS),
        }
    }
}

impl ServiceHandler for RoService {
    crate::ipc::saved_service!(RoService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "ro::IRoInterface"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        RO_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // LoadModule (MapManualLoadModuleMemory)
            0 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let (Some(nro_addr), Some(nro_size), Some(bss_addr), Some(bss_size)) = (
                    read_u64_le(req.raw_in, 8),
                    read_u64_le(req.raw_in, 16),
                    read_u64_le(req.raw_in, 24),
                    read_u64_le(req.raw_in, 32),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = validate_address_and_non_zero_size(nro_addr, nro_size) {
                    return IpcResponse::err(rc);
                }
                if let Err(rc) = validate_address_and_size(bss_addr, bss_size) {
                    return IpcResponse::err(rc);
                }
                if nro_size.checked_add(bss_size).is_none() {
                    return IpcResponse::err(RO_RESULT_INVALID_SIZE);
                }
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.nro_entries.len() >= MAX_NRO_INFOS {
                    return IpcResponse::err(RO_RESULT_TOO_MANY_NRO);
                }
                drop(guard);
                ctx.defer_ro_op(PendingRoOp::LoadModule {
                    nro_address: nro_addr,
                    nro_size,
                    bss_address: bss_addr,
                    bss_size,
                    state: Arc::clone(&self.state),
                    is_domain: ctx.is_domain(),
                });
                IpcResponse::ok_raw(0_u64.to_le_bytes().to_vec())
            }
            // UnloadModule (UnmapManualLoadModuleMemory)
            1 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let Some(base_addr) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let entry = match guard.take_loaded_module(base_addr) {
                    Ok(entry) => entry,
                    Err(rc) => return IpcResponse::err(rc),
                };
                drop(guard);
                match ctx.unmap_alias_code_nro(
                    GuestVAddr::new(entry.base_address),
                    GuestVAddr::new(entry.nro_address),
                    ByteLen::new(entry.nro_size),
                    GuestVAddr::new(entry.bss_address),
                    ByteLen::new(entry.bss_size),
                ) {
                    Ok(()) => IpcResponse::ok(),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // LoadNrr / LoadNrrEx
            2 | 10 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let (Some(nrr_addr), Some(nrr_size)) =
                    (read_u64_le(req.raw_in, 8), read_u64_le(req.raw_in, 16))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if let Err(rc) = validate_address_and_non_zero_size(nrr_addr, nrr_size) {
                    return IpcResponse::err(rc);
                }
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.nrr_entries.iter().any(|e| e.nrr_address == nrr_addr) {
                    return IpcResponse::err(RO_RESULT_INVALID_ADDRESS);
                }
                if guard.nrr_entries.len() >= MAX_NRR_INFOS {
                    return IpcResponse::err(RO_RESULT_TOO_MANY_NRR);
                }
                drop(guard);
                ctx.defer_ro_op(PendingRoOp::LoadNrr {
                    nrr_address: nrr_addr,
                    nrr_size,
                    kind: self.nrr_kind,
                    state: Arc::clone(&self.state),
                    session_nrrs: Arc::clone(&self.session_nrrs),
                    is_domain: ctx.is_domain(),
                });
                IpcResponse::ok()
            }
            // UnloadNrr
            3 => {
                if let Err(rc) = self.resolve_and_validate_pid(req) {
                    return IpcResponse::err(rc);
                }
                let Some(nrr_addr) = read_u64_le(req.raw_in, 8) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.unload_nrr(nrr_addr) {
                    Ok(()) => {
                        if let Ok(mut s_guard) = self.session_nrrs.lock() {
                            s_guard.retain(|&addr| addr != nrr_addr);
                        }
                        IpcResponse::ok()
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // Initialize
            4 => {
                let Some(raw_pid) = read_u64_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                match req.copy_handles.first() {
                    Some(ResolvedHandle::CurrentProcess | ResolvedHandle::Object(_)) => {}
                    _ => return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE),
                }
                if self.registered_pid.is_some() {
                    return IpcResponse::err(RO_RESULT_INVALID_SESSION);
                }
                let pid = req.caller_pid.unwrap_or(raw_pid);
                self.registered_pid = Some(pid);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
        if let (Ok(mut guard), Ok(mut s_guard)) = (self.state.lock(), self.session_nrrs.lock()) {
            for addr in s_guard.drain(..) {
                let _ = guard.unload_nrr(addr);
            }
        }
    }
}

/// Horizon OS `ro:dmnt::IDebugMonitorInterface` handler (fail-closed on unimplemented commands).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct RoDebugMonitorService;

impl RoDebugMonitorService {
    /// Creates an `ro:dmnt` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for RoDebugMonitorService {
    crate::ipc::saved_service!(RoDebugMonitorService);

    fn service_name(&self) -> &'static str {
        "ro:dmnt"
    }

    fn interface_name(&self) -> &'static str {
        "ro:dmnt::IDebugMonitorInterface"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        RO_DMNT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    fn pack_u64s(words: &[u64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len().saturating_mul(8));
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn build_valid_nrr(hashes: &[[u8; 32]]) -> Vec<u8> {
        let hashes_offset = 0x350_usize;
        let total = hashes_offset
            .saturating_add(hashes.len().saturating_mul(32))
            .next_multiple_of(0x1000);
        let mut buf = vec![0u8; total];
        buf[0..4].copy_from_slice(&NRR_MAGIC);
        buf[0x330..0x338].copy_from_slice(&0x0100_1234_5678_0000_u64.to_le_bytes());
        buf[0x338..0x33C].copy_from_slice(&u32::try_from(total).unwrap_or(0).to_le_bytes());
        buf[0x340..0x344].copy_from_slice(&u32::try_from(hashes_offset).unwrap_or(0).to_le_bytes());
        buf[0x344..0x348].copy_from_slice(&u32::try_from(hashes.len()).unwrap_or(0).to_le_bytes());
        for (idx, h) in hashes.iter().enumerate() {
            let off = hashes_offset.saturating_add(idx.saturating_mul(32));
            buf[off..off.saturating_add(32)].copy_from_slice(h);
        }
        buf
    }

    #[expect(
        clippy::similar_names,
        reason = "rx, ro and rw are the NRO segment names"
    )]
    fn build_valid_nro(
        rx_size: u32,
        ro_size: u32,
        rw_size: u32,
        bss_size: u32,
        module_id: [u8; 32],
    ) -> Vec<u8> {
        let total = rx_size.saturating_add(ro_size).saturating_add(rw_size);
        let mut buf = vec![0u8; usize::try_from(total).unwrap_or(0)];
        buf[0x10..0x14].copy_from_slice(&NRO_MAGIC);
        buf[0x18..0x1C].copy_from_slice(&total.to_le_bytes());
        buf[0x20..0x24].copy_from_slice(&0_u32.to_le_bytes());
        buf[0x24..0x28].copy_from_slice(&rx_size.to_le_bytes());
        buf[0x28..0x2C].copy_from_slice(&rx_size.to_le_bytes());
        buf[0x2C..0x30].copy_from_slice(&ro_size.to_le_bytes());
        buf[0x30..0x34].copy_from_slice(&rx_size.saturating_add(ro_size).to_le_bytes());
        buf[0x34..0x38].copy_from_slice(&rw_size.to_le_bytes());
        buf[0x38..0x3C].copy_from_slice(&bss_size.to_le_bytes());
        buf[0x40..0x60].copy_from_slice(&module_id);
        buf
    }

    #[test]
    fn ro_initialize_and_nrr_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(RoState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("ldr:ro", move || {
                Box::new(RoService::with_state(
                    "ldr:ro",
                    NrrKind::User,
                    Arc::clone(&s),
                ))
            })
            .expect("register ldr:ro");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "ldr:ro");
        let mut mem = MockGuestMem::new();
        let nrr1 = build_valid_nrr(&[[0x11; 32]]);
        let nrr2 = build_valid_nrr(&[[0x22; 32], [0x33; 32]]);
        mem.write_raw(0x20000, &nrr1);
        mem.write_raw(0x30000, &nrr2);

        // Calling LoadNrr before Initialize fails with RO_RESULT_INVALID_PROCESS.
        let r_uninit = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[],
                &[],
                2,
                &pack_u64s(&[0, 0x10000, 0x1000]),
            ),
        );
        assert_eq!(r_uninit.result, RO_RESULT_INVALID_PROCESS);

        // Initialize with CurrentProcess copy handle.
        let r_init = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                4,
                &pack_u64s(&[0]),
            ),
        );
        assert_eq!(r_init.result, ResultCode::SUCCESS);

        // Double Initialize fails with RO_RESULT_INVALID_SESSION.
        let r_init2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                4,
                &pack_u64s(&[0]),
            ),
        );
        assert_eq!(r_init2.result, RO_RESULT_INVALID_SESSION);

        // LoadNrr (cmd 2), LoadNrrEx (cmd 10), and UnloadNrr (cmd 3).
        let r_nrr = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[],
                &[],
                &[],
                &[],
                &[],
                2,
                &pack_u64s(&[0, 0x20000, u64::try_from(nrr1.len()).unwrap_or(0)]),
            ),
        );
        assert_eq!(r_nrr.result, ResultCode::SUCCESS);

        let r_nrr_ex = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[],
                &[],
                &[],
                &[],
                &[],
                10,
                &pack_u64s(&[0, 0x30000, u64::try_from(nrr2.len()).unwrap_or(0)]),
            ),
        );
        assert_eq!(r_nrr_ex.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().expect("lock").nrr_entries.len(), 2);

        let unload_nrr_reply = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 3, &pack_u64s(&[0, 0x20000])),
        );
        assert_eq!(unload_nrr_reply.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().expect("lock").nrr_entries.len(), 1);

        // Closing the session cleans up remaining session NRR registrations.
        router.reclaim_session(&mut kernel, sess);
        assert_eq!(state.lock().expect("lock").nrr_entries.len(), 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        clippy::similar_names,
        reason = "one load and unload checked segment by segment, rx, ro and rw are their names"
    )]
    fn ro_load_and_unload_module_maps_rx_ro_rw_bss_and_verifies_hash() {
        use viberden_types::GuestPAddr;

        use crate::memory_types::{MemoryAttribute, MemoryPermission, MemoryState};
        use crate::page_table::ZeroedPhysicalReceipt;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        // Grow heap by 2 MiB so NRO + BSS live in valid Normal READ_WRITE heap pages.
        let heap_size = ByteLen::new(0x20_0000);
        let resv = kernel
            .page_table_mut()
            .begin_heap_growth(heap_size, |_| Some(GuestPAddr::new(0x1000_0000)))
            .expect("reserve heap");
        let receipt = ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: resv.inner.zero_kind,
        };
        let (_, heap_batch) = kernel
            .page_table_mut()
            .commit_heap_growth(resv, receipt)
            .expect("commit heap");
        kernel
            .published_page_table_mut()
            .apply_batch(&heap_batch)
            .expect("publish heap");

        let heap_base = kernel.page_table().heap_region().start.get();
        let nrr_va = heap_base;
        let nro_va = heap_base + 0x1_0000;
        let bss_va = heap_base + 0x2_0000;

        let nro = build_valid_nro(0x1000, 0x1000, 0x1000, 0x2000, [0xAB; 32]);
        let nro_hash = sha256(&nro);
        let nrr = build_valid_nrr(&[nro_hash]);

        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(RoState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("ldr:ro", move || {
                Box::new(RoService::with_state(
                    "ldr:ro",
                    NrrKind::User,
                    Arc::clone(&s),
                ))
            })
            .expect("register ldr:ro");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "ldr:ro");
        let mut mem = MockGuestMem::new();
        mem.write_raw(nrr_va, &nrr);
        mem.write_raw(nro_va, &nro);
        mem.write_raw(bss_va, &[0u8; 0x2000]);

        let r_init = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[PSEUDO_HANDLE_CURRENT_PROCESS],
                &[],
                &[],
                &[],
                &[],
                4,
                &pack_u64s(&[0]),
            ),
        );
        assert_eq!(r_init.result, ResultCode::SUCCESS);

        // Unauthorized NRO before LoadNrr must fail with RO_RESULT_NOT_AUTHORIZED.
        let r_unauth = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[],
                &[],
                &[],
                &[],
                &[],
                0,
                &pack_u64s(&[0, nro_va, 0x3000, bss_va, 0x2000]),
            ),
        );
        assert_eq!(r_unauth.result, RO_RESULT_NOT_AUTHORIZED);

        // Register NRR authorizing the NRO hash.
        let r_nrr = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[],
                &[],
                &[],
                &[],
                &[],
                2,
                &pack_u64s(&[0, nrr_va, u64::try_from(nrr.len()).unwrap_or(0)]),
            ),
        );
        assert_eq!(r_nrr.result, ResultCode::SUCCESS);

        // LoadModule succeeds and returns mapped alias-code base address with RX/R/RW+BSS perms.
        kernel.published_page_table_mut().watch_code();
        let r_mod = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[],
                &[],
                &[],
                &[],
                &[],
                0,
                &pack_u64s(&[0, nro_va, 0x3000, bss_va, 0x2000]),
            ),
        );
        assert_eq!(r_mod.result, ResultCode::SUCCESS);
        let base_va = read_u64_le(&r_mod.raw_out, 0).expect("base_va");
        assert_ne!(base_va, 0);
        assert_eq!(state.lock().expect("lock").nro_entries.len(), 1);
        assert_eq!(kernel.take_pending_reclaim_batches().len(), 1);
        assert_eq!(
            kernel.published_page_table_mut().take_code_changes(),
            vec![(GuestVAddr::new(base_va), ByteLen::new(0x1000))]
        );

        let (rx_info, _) = kernel.page_table().query_memory(GuestVAddr::new(base_va));
        assert_eq!(rx_info.state(), Some(MemoryState::AliasCode));
        assert_eq!(rx_info.permission, MemoryPermission::READ_EXECUTE);
        let (ro_info, _) = kernel
            .page_table()
            .query_memory(GuestVAddr::new(base_va + 0x1000));
        assert_eq!(ro_info.state(), Some(MemoryState::AliasCode));
        assert_eq!(ro_info.permission, MemoryPermission::READ);
        let (rw_info, _) = kernel
            .page_table()
            .query_memory(GuestVAddr::new(base_va + 0x2000));
        assert_eq!(rw_info.state(), Some(MemoryState::AliasCodeData));
        assert_eq!(rw_info.permission, MemoryPermission::READ_WRITE);
        assert_eq!(rw_info.size, ByteLen::new(0x3000));
        let (src_info, _) = kernel.page_table().query_memory(GuestVAddr::new(nro_va));
        assert_eq!(src_info.permission, MemoryPermission::NONE);
        assert!(src_info.attribute.contains(MemoryAttribute::LOCKED));

        // UnloadModule unmaps alias code and restores source heap permissions.
        let unload_mod_reply = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(true, &[], &[], &[], &[], &[], 1, &pack_u64s(&[0, base_va])),
        );
        assert_eq!(unload_mod_reply.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().expect("lock").nro_entries.len(), 0);
        assert_eq!(kernel.take_pending_reclaim_batches().len(), 1);
        assert_eq!(
            kernel.published_page_table_mut().take_code_changes(),
            vec![(GuestVAddr::new(base_va), ByteLen::new(0x1000))]
        );
        let (post_src, _) = kernel.page_table().query_memory(GuestVAddr::new(nro_va));
        assert_eq!(post_src.permission, MemoryPermission::READ_WRITE);
        assert_eq!(post_src.attribute, MemoryAttribute::NONE);
        assert_eq!(router.gaps().len(), 0);
    }

    #[test]
    fn ro_validates_alignment_overflow_and_capacity() {
        let mut st = RoState::new();
        assert_eq!(
            st.load_nrr(0x1001, 0x1000, NrrKind::User),
            Err(RO_RESULT_INVALID_ADDRESS)
        );
        assert_eq!(
            st.load_nrr(0x1000, 0, NrrKind::User),
            Err(RO_RESULT_INVALID_SIZE)
        );
        assert_eq!(
            st.load_nrr(u64::MAX - 0xFFF, 0x2000, NrrKind::User),
            Err(RO_RESULT_INVALID_SIZE)
        );
        assert_eq!(
            st.load_module(0x1000, 0x1000, 0, u64::MAX - 0xFFF),
            Err(RO_RESULT_INVALID_SIZE)
        );

        for i in 0..MAX_NRR_INFOS {
            let idx = u64::try_from(i).unwrap_or(0);
            let addr = idx.saturating_add(1).saturating_mul(0x1_0000);
            assert_eq!(st.load_nrr(addr, 0x1000, NrrKind::User), Ok(()));
        }
        assert_eq!(
            st.load_nrr(0x2000_0000, 0x1000, NrrKind::User),
            Err(RO_RESULT_TOO_MANY_NRR)
        );

        for i in 0..MAX_NRO_INFOS {
            let idx = u64::try_from(i).unwrap_or(0);
            let addr = idx.saturating_add(1).saturating_mul(0x1_0000);
            assert!(st.load_module(addr, 0x1000, 0, 0).is_ok());
        }
        assert_eq!(
            st.load_module(0x3000_0000, 0x1000, 0, 0),
            Err(RO_RESULT_TOO_MANY_NRO)
        );
    }

    #[test]
    fn ro_parse_nrr_standard_and_switch2_extended_layout() {
        // Standard Switch 1 NRR (layout[6] == 0, body at 0x330).
        let mut std_nrr = vec![0u8; 0x1000];
        std_nrr[0..4].copy_from_slice(&NRR_MAGIC);
        std_nrr[0x330..0x338].copy_from_slice(&0x0100_1234_5678_0000_u64.to_le_bytes());
        std_nrr[0x338..0x33C].copy_from_slice(&0x1000_u32.to_le_bytes());
        std_nrr[0x33C] = 0;
        std_nrr[0x340..0x344].copy_from_slice(&0x350_u32.to_le_bytes());
        std_nrr[0x344..0x348].copy_from_slice(&1_u32.to_le_bytes());
        std_nrr[0x350..0x370].fill(0xA5);

        let (std_hdr, std_hashes) = parse_nrr_hashes(&std_nrr).expect("standard NRR");
        assert_eq!(std_hdr.layout, NrrLayoutKind::Standard);
        assert_eq!(std_hdr.program_id, 0x0100_1234_5678_0000);
        assert_eq!(std_hdr.hashes_offset, 0x350);
        assert_eq!(std_hdr.num_hashes, 1);
        assert_eq!(std_hashes, vec![[0xA5; 32]]);

        // Switch 2 extended NRR (layout[5] == 1, layout[6] == 1, body at 0x4B0).
        let mut nx2_nrr = vec![0u8; 0x1000];
        nx2_nrr[0..4].copy_from_slice(&NRR_MAGIC);
        nx2_nrr[5] = 1;
        nx2_nrr[6] = 1;
        nx2_nrr[0x4B0..0x4B8].copy_from_slice(&0x0400_7EF0_1F8A_E000_u64.to_le_bytes());
        nx2_nrr[0x4B8..0x4BC].copy_from_slice(&0x1000_u32.to_le_bytes());
        nx2_nrr[0x4BC] = 0;
        nx2_nrr[0x4C0..0x4C4].copy_from_slice(&0x4D0_u32.to_le_bytes());
        nx2_nrr[0x4C4..0x4C8].copy_from_slice(&2_u32.to_le_bytes());
        nx2_nrr[0x4D0..0x4F0].fill(0x11);
        nx2_nrr[0x4F0..0x510].fill(0x22);

        let (nx2_hdr, nx2_hashes) = parse_nrr_hashes(&nx2_nrr).expect("Switch 2 extended NRR");
        assert_eq!(nx2_hdr.layout, NrrLayoutKind::Switch2Extended);
        assert_eq!(nx2_hdr.program_id, 0x0400_7EF0_1F8A_E000);
        assert_eq!(nx2_hdr.hashes_offset, 0x4D0);
        assert_eq!(nx2_hdr.num_hashes, 2);
        assert_eq!(nx2_hashes, vec![[0x11; 32], [0x22; 32]]);

        // Reject truncated extended NRR (< 0x4B0 + 0x20) and OOB hash list fail-closed.
        assert_eq!(
            parse_nrr_header(&nx2_nrr[..0x4C0], 0x4C0),
            Err(RO_RESULT_INVALID_NRR)
        );
        let mut bad_count = nx2_nrr.clone();
        bad_count[0x4C4..0x4C8].copy_from_slice(&200_u32.to_le_bytes());
        assert_eq!(parse_nrr_hashes(&bad_count), Err(RO_RESULT_INVALID_NRR));
    }
}
