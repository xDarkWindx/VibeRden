//! Horizon OS `pl:u` (`pl::ISharedFontManager`) shared font service (`#![forbid(unsafe_code)]`).
//!
//! Pure Layer 1 deterministic implementation of Horizon OS shared font management:
//! - `RequestLoad` (cmd 0)
//! - `GetLoadState` (cmd 1 -> `Loaded` = 1)
//! - `GetSize` (cmd 2)
//! - `GetSharedMemoryAddressOffset` (cmd 3)
//! - `GetSharedMemoryNativeHandle` (cmd 4 -> service-owned `KSharedMemory` copy handle)
//! - `GetSharedFontInOrderOfPriority` (cmd 5) / `GetSharedFontInOrderOfPriorityForSystem` (cmd 6)
//!
//! Reference: `Vibeden/src/core/hle/service/ns/platform_service_manager.cpp`.

use std::sync::{Arc, Mutex};

use viberden_types::{ByteLen, GuestPAddr, KernelObjectHandle};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::kernel_objects::KSharedMemory;
use crate::memory_types::MemoryPermission;
use crate::result::ResultCode;
use crate::services::firmware_gaps::FirmwareGaps;

/// Horizon OS shared font backing memory size (`0x0110_0000` = 17 MiB).
pub const PL_SHARED_MEMORY_SIZE: usize = 0x0110_0000;

/// Page alignment mask (`4 KiB - 1`) required for shared font physical memory backing.
const PL_SHARED_MEMORY_PAGE_MASK: u64 = 0xFFF;

/// Number of built-in Horizon OS shared font types (`0..6`).
pub const PL_SHARED_FONT_COUNT: usize = 6;

/// `nn::pl::LoadState::NotLoaded` (`0`).
pub const PL_LOAD_STATE_NOT_LOADED: u32 = 0;

/// `nn::pl::LoadState::Loaded` (`1`).
pub const PL_LOAD_STATE_LOADED: u32 = 1;

/// Default per-font stride in synthetic shared font memory (`4 KiB`).
const DEFAULT_FONT_SLOT_STRIDE: u32 = 0x1000;
/// BFTTF header size preceding decrypted font payload (`8` bytes).
const DEFAULT_FONT_HEADER_BYTES: u32 = 8;

/// Decrypted BFTTF 4-byte magic (`0x7F9A_0218` big-endian; matches
/// `Vibeden/src/core/hle/service/ns/platform_service_manager.cpp:39`).
pub const PL_BFTTF_MAGIC: [u8; 4] = 0x7F9A_0218_u32.to_be_bytes();

/// Byte size of the populated synthetic prefix covering all 6 default shared font slots
/// (`6 * 4 KiB = 24 KiB`); the remainder of `PL_SHARED_MEMORY_SIZE` stays zero-filled.
pub const PL_SYNTHETIC_PREFIX_SIZE: usize =
    PL_SHARED_FONT_COUNT * (DEFAULT_FONT_SLOT_STRIDE as usize);

/// Canonical `.bfttf` filenames for the 6 Switch shared fonts when loading from `--shared-font-dir`.
pub const PL_SHARED_FONT_FILENAMES: [&str; PL_SHARED_FONT_COUNT] = [
    "FontStandard.bfttf",
    "FontChineseSimplified.bfttf",
    "FontExtendedChineseSimplified.bfttf",
    "FontChineseTraditional.bfttf",
    "FontKorean.bfttf",
    "FontNintendoExtended.bfttf",
];

/// Builds a deterministic `PL_SYNTHETIC_PREFIX_SIZE`-byte prefix containing valid minimal 8-byte
/// BFTTF headers (`PL_BFTTF_MAGIC` + big-endian payload length) immediately before each slot in
/// [`default_shared_font_regions`].
#[must_use]
pub fn build_synthetic_shared_font_prefix() -> Vec<u8> {
    let mut buf = vec![0_u8; PL_SYNTHETIC_PREFIX_SIZE];
    for region in default_shared_font_regions() {
        let header_off = region.offset.saturating_sub(DEFAULT_FONT_HEADER_BYTES) as usize;
        if let Some(dst) = buf.get_mut(header_off..header_off.saturating_add(4)) {
            dst.copy_from_slice(&PL_BFTTF_MAGIC);
        }
        if let Some(dst) = buf.get_mut(header_off.saturating_add(4)..header_off.saturating_add(8)) {
            dst.copy_from_slice(&region.size.to_be_bytes());
        }
    }
    buf
}

/// Horizon OS `nn::pl::SharedFontType` (`0..6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SharedFontType {
    /// Standard (Japan/US/Europe).
    Standard = 0,
    /// Chinese Simplified.
    ChineseSimplified = 1,
    /// Extended Chinese Simplified.
    ExtendedChineseSimplified = 2,
    /// Chinese Traditional.
    ChineseTraditional = 3,
    /// Korean.
    Korean = 4,
    /// Nintendo Extended (button glyphs / symbols).
    NintendoExtended = 5,
}

impl SharedFontType {
    /// Parses a raw `u32` into a valid [`SharedFontType`], returning `None` for out-of-range
    /// values (`>= 6`).
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Standard),
            1 => Some(Self::ChineseSimplified),
            2 => Some(Self::ExtendedChineseSimplified),
            3 => Some(Self::ChineseTraditional),
            4 => Some(Self::Korean),
            5 => Some(Self::NintendoExtended),
            _ => None,
        }
    }

    /// Returns the zero-based table index (`0..6`) for this font type.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Byte span of a single shared font inside the `pl:u` shared memory region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct FontRegion {
    /// Byte offset inside the `PL_SHARED_MEMORY_SIZE` shared memory object.
    pub offset: u32,
    /// Byte length of the font payload.
    pub size: u32,
}

/// Static command table for `pl::ISharedFontManager` (`pl:u`), matching `hos_catalog`.
pub const PL_SHARED_FONT_MANAGER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "RequestLoad",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetLoadState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GetSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetSharedMemoryAddressOffset",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetSharedMemoryNativeHandle",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetSharedFontInOrderOfPriority",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "GetSharedFontInOrderOfPriorityForSystem",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2000,
        name: "GetBuiltInFontSharedMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2010,
        name: "GetBuiltInFontData",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Returns deterministic non-overlapping default [`FontRegion`] descriptors for all 6 shared fonts.
#[must_use]
pub const fn default_shared_font_regions() -> [FontRegion; PL_SHARED_FONT_COUNT] {
    let payload_size = DEFAULT_FONT_SLOT_STRIDE.saturating_sub(DEFAULT_FONT_HEADER_BYTES);
    [
        FontRegion {
            offset: DEFAULT_FONT_HEADER_BYTES,
            size: payload_size,
        },
        FontRegion {
            offset: DEFAULT_FONT_SLOT_STRIDE.saturating_add(DEFAULT_FONT_HEADER_BYTES),
            size: payload_size,
        },
        FontRegion {
            offset: DEFAULT_FONT_SLOT_STRIDE
                .saturating_mul(2)
                .saturating_add(DEFAULT_FONT_HEADER_BYTES),
            size: payload_size,
        },
        FontRegion {
            offset: DEFAULT_FONT_SLOT_STRIDE
                .saturating_mul(3)
                .saturating_add(DEFAULT_FONT_HEADER_BYTES),
            size: payload_size,
        },
        FontRegion {
            offset: DEFAULT_FONT_SLOT_STRIDE
                .saturating_mul(4)
                .saturating_add(DEFAULT_FONT_HEADER_BYTES),
            size: payload_size,
        },
        FontRegion {
            offset: DEFAULT_FONT_SLOT_STRIDE
                .saturating_mul(5)
                .saturating_add(DEFAULT_FONT_HEADER_BYTES),
            size: payload_size,
        },
    ]
}

/// Shared per-session state for `pl:u` (`pl::ISharedFontManager`).
#[derive(Debug, Clone, viberden_state::SaveState)]
#[state(in_place)]
pub struct PlState {
    regions: [FontRegion; PL_SHARED_FONT_COUNT],
    shared_memory_paddr: Option<GuestPAddr>,
    load_requests: [u64; PL_SHARED_FONT_COUNT],
    unprovisioned_rejects: u64,
    /// Told when a title takes the fonts, if one of them is not the console's.
    #[state(skip, reason = "for the log of this session")]
    stand_in: Option<Arc<FirmwareGaps>>,
}

impl Default for PlState {
    fn default() -> Self {
        Self::new()
    }
}

impl PlState {
    /// Creates a deterministic default [`PlState`] with all 6 shared fonts pre-loaded and no
    /// host-backed physical shared memory address configured yet (`None`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            regions: default_shared_font_regions(),
            shared_memory_paddr: None,
            load_requests: [0; PL_SHARED_FONT_COUNT],
            unprovisioned_rejects: 0,
            stand_in: None,
        }
    }

    /// Declares that some font is not the console's: `gaps` is told when a title takes the fonts.
    pub fn set_stand_in(&mut self, gaps: Arc<FirmwareGaps>) {
        self.stand_in = Some(gaps);
    }

    /// Configures the guest physical address backing the shared font `KSharedMemory` object.
    ///
    /// Fails closed with [`ResultCode::KERNEL_INVALID_ADDRESS`] if `paddr` is not 4 KiB-aligned
    /// or if `paddr + PL_SHARED_MEMORY_SIZE` overflows `u64`.
    pub const fn set_shared_memory_paddr(&mut self, paddr: GuestPAddr) -> Result<(), ResultCode> {
        if (paddr.get() & PL_SHARED_MEMORY_PAGE_MASK) != 0 {
            return Err(ResultCode::KERNEL_INVALID_ADDRESS);
        }
        if paddr
            .get()
            .checked_add(PL_SHARED_MEMORY_SIZE as u64)
            .is_none()
        {
            return Err(ResultCode::KERNEL_INVALID_ADDRESS);
        }
        self.shared_memory_paddr = Some(paddr);
        Ok(())
    }

    /// Replaces the 6 shared-font [`FontRegion`] descriptors (e.g. when host `.bfttf` files are
    /// loaded from `--shared-font-dir`), validating that every region leaves room for its 8-byte
    /// BFTTF header and fits strictly inside `PL_SHARED_MEMORY_SIZE`.
    pub fn set_regions(
        &mut self,
        regions: [FontRegion; PL_SHARED_FONT_COUNT],
    ) -> Result<(), ResultCode> {
        let limit = u32::try_from(PL_SHARED_MEMORY_SIZE).unwrap_or(u32::MAX);
        for r in regions {
            if r.offset < DEFAULT_FONT_HEADER_BYTES {
                return Err(ResultCode::KERNEL_INVALID_SIZE);
            }
            let Some(end) = r.offset.checked_add(r.size) else {
                return Err(ResultCode::KERNEL_INVALID_SIZE);
            };
            if end > limit {
                return Err(ResultCode::KERNEL_INVALID_SIZE);
            }
        }
        self.regions = regions;
        Ok(())
    }

    /// Returns the guest physical address backing the shared font `KSharedMemory` object, if
    /// configured.
    #[must_use]
    pub const fn shared_memory_paddr(&self) -> Option<GuestPAddr> {
        self.shared_memory_paddr
    }

    /// Returns the [`FontRegion`] descriptor for `font_type`.
    #[must_use]
    pub fn region(&self, font_type: SharedFontType) -> FontRegion {
        self.regions
            .get(font_type.index())
            .copied()
            .unwrap_or(FontRegion { offset: 0, size: 0 })
    }

    /// Returns the number of `RequestLoad` calls recorded for `font_type`.
    #[must_use]
    pub fn load_requests(&self, font_type: SharedFontType) -> u64 {
        self.load_requests
            .get(font_type.index())
            .copied()
            .unwrap_or(0)
    }

    /// Returns the number of `pl:u` commands rejected fail-closed because no shared-font backing
    /// physical memory address was provisioned (`shared_memory_paddr == None`).
    #[must_use]
    pub const fn unprovisioned_rejects(&self) -> u64 {
        self.unprovisioned_rejects
    }

    const fn record_unprovisioned_reject(&mut self) {
        self.unprovisioned_rejects = self.unprovisioned_rejects.saturating_add(1);
    }
}

/// Horizon OS `pl:u` (`pl::ISharedFontManager`) service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct SharedFontManager {
    state: Arc<Mutex<PlState>>,
    shm_handle: Option<KernelObjectHandle>,
}

impl Default for SharedFontManager {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedFontManager {
    /// Creates a standalone `pl:u` service with fresh [`PlState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(PlState::new())))
    }

    /// Creates a `pl:u` service sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<PlState>>) -> Self {
        Self {
            state,
            shm_handle: None,
        }
    }

    fn parse_font_type(raw_in: &[u8]) -> Result<SharedFontType, ResultCode> {
        let raw = read_u32_le(raw_in, 0).ok_or(ResultCode::CMIF_INVALID_IN_RAW_SIZE)?;
        SharedFontType::from_u32(raw).ok_or(ResultCode::KERNEL_INVALID_ENUM_VALUE)
    }

    fn handle_request_load(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let font_type = match Self::parse_font_type(req.raw_in) {
            Ok(ft) => ft,
            Err(rc) => return IpcResponse::err(rc),
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let idx = font_type.index();
        if let Some(slot) = guard.load_requests.get_mut(idx) {
            *slot = slot.saturating_add(1);
        }
        IpcResponse::ok()
    }

    fn handle_get_load_state(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if let Err(rc) = Self::parse_font_type(req.raw_in) {
            return IpcResponse::err(rc);
        }
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let state = if guard.shared_memory_paddr().is_some() {
            PL_LOAD_STATE_LOADED
        } else {
            PL_LOAD_STATE_NOT_LOADED
        };
        IpcResponse::ok_raw(state.to_le_bytes().to_vec())
    }

    fn handle_get_size(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let font_type = match Self::parse_font_type(req.raw_in) {
            Ok(ft) => ft,
            Err(rc) => return IpcResponse::err(rc),
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.shared_memory_paddr().is_none() {
            guard.record_unprovisioned_reject();
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        IpcResponse::ok_raw(guard.region(font_type).size.to_le_bytes().to_vec())
    }

    fn handle_get_shared_memory_offset(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let font_type = match Self::parse_font_type(req.raw_in) {
            Ok(ft) => ft,
            Err(rc) => return IpcResponse::err(rc),
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.shared_memory_paddr().is_none() {
            guard.record_unprovisioned_reject();
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        IpcResponse::ok_raw(guard.region(font_type).offset.to_le_bytes().to_vec())
    }

    fn handle_get_shared_memory_handle(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let obj_h = if let Some(existing) = self.shm_handle {
            existing
        } else {
            let paddr = {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(paddr) = guard.shared_memory_paddr() else {
                    guard.record_unprovisioned_reject();
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if let Some(gaps) = &guard.stand_in {
                    gaps.record(FirmwareGaps::FONTS);
                }
                paddr
            };
            let shm = KSharedMemory {
                paddr,
                size: ByteLen::new(PL_SHARED_MEMORY_SIZE as u64),
                owner_permission: MemoryPermission::READ_WRITE,
                user_permission: MemoryPermission::READ,
            };
            match ctx.create_owned_shared_memory(shm) {
                Ok(h) => {
                    self.shm_handle = Some(h);
                    h
                }
                Err(rc) => return IpcResponse::err(rc),
            }
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::CopyHandle(obj_h)],
            always_move_handles: false,
        }
    }

    fn handle_get_shared_font_in_order_of_priority(&self, req: &IpcRequest<'_>) -> IpcResponse {
        // Input: u64 language_code.
        if req.raw_in.len() < 8 {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let (Some(&types_cap), Some(&offsets_cap), Some(&sizes_cap)) = (
            req.buffer_b_lens.first(),
            req.buffer_b_lens.get(1),
            req.buffer_b_lens.get(2),
        ) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.shared_memory_paddr().is_none() {
            guard.record_unprovisioned_reject();
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        let max_count = PL_SHARED_FONT_COUNT
            .min(types_cap / 4)
            .min(offsets_cap / 4)
            .min(sizes_cap / 4);
        let mut out_types = Vec::with_capacity(max_count.saturating_mul(4));
        let mut out_offsets = Vec::with_capacity(max_count.saturating_mul(4));
        let mut out_sizes = Vec::with_capacity(max_count.saturating_mul(4));
        for (idx, region) in guard.regions.iter().take(max_count).enumerate() {
            let code = u32::try_from(idx).unwrap_or(0);
            out_types.extend_from_slice(&code.to_le_bytes());
            out_offsets.extend_from_slice(&region.offset.to_le_bytes());
            out_sizes.extend_from_slice(&region.size.to_le_bytes());
        }
        // Output raw: Out<bool> fonts_are_loaded (aligned to 4 bytes) + Out<u32> font_count.
        let mut raw_out = Vec::with_capacity(8);
        raw_out.extend_from_slice(&[1_u8, 0, 0, 0]);
        let count_u32 = u32::try_from(max_count).unwrap_or(0);
        raw_out.extend_from_slice(&count_u32.to_le_bytes());
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: vec![(0, out_types), (1, out_offsets), (2, out_sizes)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_get_built_in_font_shared_memory(&mut self, ctx: &mut IpcContext<'_>) -> IpcResponse {
        let mut resp = self.handle_get_shared_memory_handle(ctx);
        if resp.result != ResultCode::SUCCESS {
            return resp;
        }
        let size_u32 = u32::try_from(PL_SHARED_MEMORY_SIZE).unwrap_or(u32::MAX);
        resp.raw_out = size_u32.to_le_bytes().to_vec();
        resp
    }

    fn handle_get_built_in_font_data(&self, req: &IpcRequest<'_>) -> IpcResponse {
        // Input: u8 type, bool option (2 bytes).
        if req.raw_in.len() < 2 {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(&font_type_raw) = req.raw_in.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.shared_memory_paddr().is_none() {
            guard.record_unprovisioned_reject();
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }

        let region = SharedFontType::from_u32(u32::from(font_type_raw))
            .map_or(FontRegion { offset: 0, size: 0 }, |ft| guard.region(ft));
        let available = region.size > 0
            && (region.offset as usize)
                .checked_add(region.size as usize)
                .is_some_and(|end| end <= PL_SHARED_MEMORY_SIZE);

        // Output: Out<bool> available (padded to 4-byte alignment) + Out<BuiltInFontDescriptor> (12B).
        let mut raw_out = Vec::with_capacity(16);
        raw_out.extend_from_slice(&[u8::from(available), 0, 0, 0]);
        if available {
            raw_out.extend_from_slice(&[font_type_raw, 0, 0, 0]);
            raw_out.extend_from_slice(&region.offset.to_le_bytes());
            raw_out.extend_from_slice(&region.size.to_le_bytes());
        } else {
            raw_out.extend_from_slice(&[0_u8; 12]);
        }
        IpcResponse::ok_raw(raw_out)
    }
}

impl ServiceHandler for SharedFontManager {
    crate::ipc::saved_service!(SharedFontManager);

    fn service_name(&self) -> &'static str {
        "pl:u"
    }

    fn interface_name(&self) -> &'static str {
        "pl::ISharedFontManager"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PL_SHARED_FONT_MANAGER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => self.handle_request_load(req),
            1 => self.handle_get_load_state(req),
            2 => self.handle_get_size(req),
            3 => self.handle_get_shared_memory_offset(req),
            4 => self.handle_get_shared_memory_handle(ctx),
            5 | 6 => self.handle_get_shared_font_in_order_of_priority(req),
            2000 => self.handle_get_built_in_font_shared_memory(ctx),
            2010 => self.handle_get_built_in_font_data(req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(obj_h) = self.shm_handle.take() {
            let _ = ctx.release_service_ref(obj_h);
        }
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::handle_table::ResolvedHandle;
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::kernel_objects::KObject;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    fn b_desc(address: u64, size: u64) -> BufferDescriptorABW {
        BufferDescriptorABW {
            address,
            size,
            flags: 0,
        }
    }

    fn read_u32(bytes: &[u8], offset: usize) -> u32 {
        read_u32_le(bytes, offset).expect("u32")
    }

    #[test]
    fn pl_shared_font_manager_all_six_commands_and_handle_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(PlState::new()));
        state
            .lock()
            .expect("lock")
            .set_shared_memory_paddr(GuestPAddr::new(0x0200_0000))
            .expect("valid aligned paddr");
        let st_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("pl:u", move || {
                Box::new(SharedFontManager::with_state(Arc::clone(&st_clone)))
            })
            .expect("register pl:u");
        let (_gh, pl_sess) = open_direct_session(&mut kernel, &mut router, "pl:u");
        let mut mem = MockGuestMem::new();

        // Commands 0..=3 across all 6 valid font types.
        let expected_regions = default_shared_font_regions();
        for (idx, expected) in expected_regions.iter().enumerate() {
            let ft = u32::try_from(idx).expect("idx");
            let ft_bytes = ft.to_le_bytes();
            let font_enum = SharedFontType::from_u32(ft).expect("valid font");
            assert_eq!(state.lock().expect("lock").load_requests(font_enum), 0);

            // cmd 0: RequestLoad (twice so load_requests increments past 1).
            let req0 = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &ft_bytes);
            assert_eq!(
                send_cmif(&mut router, &mut kernel, caller, pl_sess, &mut mem, &req0).result,
                ResultCode::SUCCESS
            );
            assert_eq!(state.lock().expect("lock").load_requests(font_enum), 1);
            assert_eq!(
                send_cmif(&mut router, &mut kernel, caller, pl_sess, &mut mem, &req0).result,
                ResultCode::SUCCESS
            );
            assert_eq!(state.lock().expect("lock").load_requests(font_enum), 2);

            // cmd 1: GetLoadState -> Loaded (1)
            let r1 = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pl_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &ft_bytes),
            );
            assert_eq!(r1.result, ResultCode::SUCCESS);
            assert_eq!(read_u32(&r1.raw_out, 0), PL_LOAD_STATE_LOADED);

            // cmd 2 & 3: GetSize & GetSharedMemoryAddressOffset
            let r2 = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pl_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &ft_bytes),
            );
            assert_eq!(r2.result, ResultCode::SUCCESS);
            assert_eq!(read_u32(&r2.raw_out, 0), expected.size);
            let r3 = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pl_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &ft_bytes),
            );
            assert_eq!(r3.result, ResultCode::SUCCESS);
            assert_eq!(read_u32(&r3.raw_out, 0), expected.offset);
            assert!(expected.size > 0);
            assert!(
                usize::try_from(expected.offset)
                    .expect("off")
                    .saturating_add(usize::try_from(expected.size).expect("sz"))
                    <= PL_SHARED_MEMORY_SIZE
            );
        }

        // cmd 4: GetSharedMemoryNativeHandle returns a cached KSharedMemory handle.
        let r4a = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(r4a.result, ResultCode::SUCCESS);
        assert_eq!(r4a.copy_handles.len(), 1);
        let ResolvedHandle::Object(obj_a) = kernel
            .handle_table()
            .resolve(r4a.copy_handles[0])
            .expect("resolve shm a")
        else {
            panic!("expected kernel object handle");
        };
        let Some(&KObject::SharedMemory(shm)) = kernel.objects().get(obj_a).ok() else {
            panic!("expected KSharedMemory");
        };
        assert_eq!(shm.paddr, GuestPAddr::new(0x0200_0000));
        assert_eq!(shm.size, ByteLen::new(PL_SHARED_MEMORY_SIZE as u64));
        assert_eq!(shm.user_permission, MemoryPermission::READ);

        // Second call reuses the same underlying KSharedMemory kernel object.
        let r4b = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(r4b.result, ResultCode::SUCCESS);
        let ResolvedHandle::Object(obj_b) = kernel
            .handle_table()
            .resolve(r4b.copy_handles[0])
            .expect("resolve shm b")
        else {
            panic!("expected kernel object handle");
        };
        assert_eq!(obj_a, obj_b);
        assert_eq!(kernel.service_ref_count(obj_a), 1);

        // cmd 5 & 6: GetSharedFontInOrderOfPriority populates all 6 fonts into 3 B-buffers.
        let lang = crate::services::LANG_EN_US.to_le_bytes();
        let (addr_t, addr_o, addr_s) = (0x0010_0000_u64, 0x0010_1000_u64, 0x0010_2000_u64);
        for cmd in [5_u32, 6_u32] {
            let r5 = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pl_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[b_desc(addr_t, 24), b_desc(addr_o, 24), b_desc(addr_s, 24)],
                    &[],
                    cmd,
                    &lang,
                ),
            );
            assert_eq!(r5.result, ResultCode::SUCCESS);
            assert_eq!(r5.raw_out[0], 1);
            assert_eq!(read_u32(&r5.raw_out, 4), 6);
            let types_buf = mem.read_raw(addr_t, 24);
            let offsets_buf = mem.read_raw(addr_o, 24);
            let sizes_buf = mem.read_raw(addr_s, 24);
            for (idx, expected) in expected_regions.iter().enumerate() {
                let off = idx.saturating_mul(4);
                assert_eq!(read_u32(&types_buf, off), u32::try_from(idx).expect("idx"));
                assert_eq!(read_u32(&offsets_buf, off), expected.offset);
                assert_eq!(read_u32(&sizes_buf, off), expected.size);
            }
        }

        // Closing the session releases the service ref on the cached shared memory object.
        router.reclaim_session(&mut kernel, pl_sess);
        assert_eq!(kernel.service_ref_count(obj_a), 0);
    }

    #[test]
    fn pl_shared_font_manager_rejects_invalid_font_type_and_truncated_buffers() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(PlState::new()));
        state
            .lock()
            .expect("lock")
            .set_shared_memory_paddr(GuestPAddr::new(0x0200_0000))
            .expect("valid aligned paddr");
        let st_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("pl:u", move || {
                Box::new(SharedFontManager::with_state(Arc::clone(&st_clone)))
            })
            .expect("register pl:u");
        let (_gh, pl_sess) = open_direct_session(&mut kernel, &mut router, "pl:u");
        let mut mem = MockGuestMem::new();

        // Invalid font_type (6 and u32::MAX) rejected fail-closed on cmds 0..=3.
        for cmd in 0..=3 {
            for bad in [6_u32, u32::MAX] {
                let resp = send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    pl_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &bad.to_le_bytes()),
                );
                assert_eq!(resp.result, ResultCode::KERNEL_INVALID_ENUM_VALUE);
            }
            // Truncated raw_in (< 4 bytes) rejected with CMIF_INVALID_IN_RAW_SIZE.
            assert_eq!(
                SharedFontManager::parse_font_type(&[0_u8; 2]),
                Err(ResultCode::CMIF_INVALID_IN_RAW_SIZE)
            );
        }

        // cmd 5 with truncated raw_in (< 8 bytes) rejected.
        let mgr_direct = SharedFontManager::with_state(Arc::clone(&state));
        let short_req = IpcRequest {
            is_tipc: false,
            cmd_id: 5,
            caller_pid: None,
            raw_in: &[0_u8; 4],
            buffers_x: &[],
            buffers_a: &[],
            buffer_b_lens: &[24, 24, 24],
            buffer_c_lens: &[],
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
        };
        assert_eq!(
            mgr_direct
                .handle_get_shared_font_in_order_of_priority(&short_req)
                .result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        // Exact 8-byte raw_in succeeds (kills < vs <= mutant).
        let exact_req = IpcRequest {
            raw_in: &[0_u8; 8],
            ..short_req
        };
        assert_eq!(
            mgr_direct
                .handle_get_shared_font_in_order_of_priority(&exact_req)
                .result,
            ResultCode::SUCCESS
        );

        // cmd 5 with fewer than 3 output B-buffers rejected with KERNEL_INVALID_SIZE.
        let missing_buf = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[b_desc(0x0010_0000, 24), b_desc(0x0010_1000, 24)],
                &[],
                5,
                &[0_u8; 8],
            ),
        );
        assert_eq!(missing_buf.result, ResultCode::KERNEL_INVALID_SIZE);

        // cmd 5 with truncated/asymmetric output buffers clamps safely to min(cap/4) without panic.
        let (a_t, a_o, a_s) = (0x0020_0000_u64, 0x0020_1000_u64, 0x0020_2000_u64);
        let trunc5 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(
                false,
                &[],
                &[],
                &[],
                &[b_desc(a_t, 12), b_desc(a_o, 10), b_desc(a_s, 24)],
                &[],
                5,
                &[0_u8; 8],
            ),
        );
        assert_eq!(trunc5.result, ResultCode::SUCCESS);
        assert_eq!(trunc5.raw_out[0], 1);
        assert_eq!(read_u32(&trunc5.raw_out, 4), 2);
        let types_buf = mem.read_raw(a_t, 8);
        assert_eq!(read_u32(&types_buf, 0), 0);
        assert_eq!(read_u32(&types_buf, 4), 1);

        // Also clamp when types_cap or sizes_cap is the smallest buffer (kills / -> * mutants).
        for caps in [[4_u64, 24, 24], [24, 24, 4]] {
            let r_clamp = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pl_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[
                        b_desc(a_t, caps[0]),
                        b_desc(a_o, caps[1]),
                        b_desc(a_s, caps[2]),
                    ],
                    &[],
                    5,
                    &[0_u8; 8],
                ),
            );
            assert_eq!(r_clamp.result, ResultCode::SUCCESS);
            assert_eq!(read_u32(&r_clamp.raw_out, 4), 1);
        }

        // Unknown command fails closed and records gap.
        let unk = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 9999, &[]),
        );
        assert_eq!(unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        assert!(!router.gaps().is_empty());
    }

    #[test]
    fn pl_shared_memory_paddr_validation_and_unconfigured_fail_closed() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(PlState::new()));
        let st_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("pl:u", move || {
                Box::new(SharedFontManager::with_state(Arc::clone(&st_clone)))
            })
            .expect("register pl:u");
        let (_gh, pl_sess) = open_direct_session(&mut kernel, &mut router, "pl:u");
        let mut mem = MockGuestMem::new();

        // cmd 1 returns NotLoaded (0) when no backing paddr is provisioned (does not increment rejects).
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &0_u32.to_le_bytes()),
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        assert_eq!(read_u32(&r1.raw_out, 0), PL_LOAD_STATE_NOT_LOADED);
        assert_eq!(state.lock().expect("lock").unprovisioned_rejects(), 0);

        // cmds 2, 3, 4, 5, 6 fail closed with KERNEL_INVALID_STATE and increment unprovisioned_rejects.
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &0_u32.to_le_bytes()),
        );
        assert_eq!(r2.result, ResultCode::KERNEL_INVALID_STATE);
        assert_eq!(state.lock().expect("lock").unprovisioned_rejects(), 1);

        let r3 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &0_u32.to_le_bytes()),
        );
        assert_eq!(r3.result, ResultCode::KERNEL_INVALID_STATE);
        assert_eq!(state.lock().expect("lock").unprovisioned_rejects(), 2);

        let r4 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pl_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]),
        );
        assert_eq!(r4.result, ResultCode::KERNEL_INVALID_STATE);
        assert_eq!(state.lock().expect("lock").unprovisioned_rejects(), 3);

        for (cmd, expected_rejects) in [(5_u32, 4_u64), (6, 5)] {
            let r5 = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                pl_sess,
                &mut mem,
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[
                        b_desc(0x0010_0000, 24),
                        b_desc(0x0010_1000, 24),
                        b_desc(0x0010_2000, 24),
                    ],
                    &[],
                    cmd,
                    &[0_u8; 8],
                ),
            );
            assert_eq!(r5.result, ResultCode::KERNEL_INVALID_STATE);
            assert_eq!(
                state.lock().expect("lock").unprovisioned_rejects(),
                expected_rejects
            );
        }

        // set_shared_memory_paddr rejects unaligned and overflowing addresses fail-closed.
        let mut pl_st = PlState::default();
        assert_eq!(pl_st.shared_memory_paddr(), None);
        assert_eq!(
            pl_st.set_shared_memory_paddr(GuestPAddr::new(0x0100_0001)),
            Err(ResultCode::KERNEL_INVALID_ADDRESS)
        );
        assert_eq!(
            pl_st.set_shared_memory_paddr(GuestPAddr::new(0x0100_0FFF)),
            Err(ResultCode::KERNEL_INVALID_ADDRESS)
        );
        let overflow_paddr = u64::MAX
            .saturating_sub(PL_SHARED_MEMORY_SIZE as u64)
            .saturating_add(0x1000)
            & !0xFFF;
        assert_eq!(
            pl_st.set_shared_memory_paddr(GuestPAddr::new(overflow_paddr)),
            Err(ResultCode::KERNEL_INVALID_ADDRESS)
        );
        assert_eq!(pl_st.shared_memory_paddr(), None);

        let standalone = SharedFontManager::default();
        assert_eq!(standalone.service_name(), "pl:u");
        assert_eq!(standalone.interface_name(), "pl::ISharedFontManager");
        assert_eq!(standalone.command_table(), PL_SHARED_FONT_MANAGER_COMMANDS);
    }

    #[test]
    fn synthetic_shared_font_prefix_and_set_regions_validation() {
        let prefix = build_synthetic_shared_font_prefix();
        assert_eq!(prefix.len(), PL_SYNTHETIC_PREFIX_SIZE);
        for region in default_shared_font_regions() {
            let hdr = (region.offset - 8) as usize;
            assert_eq!(&prefix[hdr..hdr + 4], &PL_BFTTF_MAGIC);
            assert_eq!(&prefix[hdr + 4..hdr + 8], &region.size.to_be_bytes());
            assert!(
                prefix[region.offset as usize..region.offset as usize + 16]
                    .iter()
                    .all(|&b| b == 0)
            );
        }

        let mut st = PlState::new();
        let limit = u32::try_from(PL_SHARED_MEMORY_SIZE).unwrap();
        let mut custom = default_shared_font_regions();
        custom[0] = FontRegion {
            offset: 8,
            size: limit - 8,
        };
        assert_eq!(st.set_regions(custom), Ok(()));
        assert_eq!(st.region(SharedFontType::Standard), custom[0]);

        // Reject offset < 8, end > PL_SHARED_MEMORY_SIZE, and u32 overflow.
        let mut bad_off = custom;
        bad_off[1].offset = 7;
        assert_eq!(
            st.set_regions(bad_off),
            Err(ResultCode::KERNEL_INVALID_SIZE)
        );

        let mut bad_end = custom;
        bad_end[2] = FontRegion {
            offset: limit - 4,
            size: 5,
        };
        assert_eq!(
            st.set_regions(bad_end),
            Err(ResultCode::KERNEL_INVALID_SIZE)
        );

        let mut overflow_regions = custom;
        overflow_regions[3] = FontRegion {
            offset: u32::MAX,
            size: 1,
        };
        assert_eq!(
            st.set_regions(overflow_regions),
            Err(ResultCode::KERNEL_INVALID_SIZE)
        );
    }

    #[test]
    fn built_in_font_commands_2000_and_2010() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(PlState::new()));
        let st_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("pl:u", move || {
                Box::new(SharedFontManager::with_state(Arc::clone(&st_clone)))
            })
            .expect("register pl:u");
        let (_gh, session) = open_direct_session(&mut kernel, &mut router, "pl:u");
        let mut mem = MockGuestMem::new();

        // Unprovisioned fails closed for both 2000 and 2010.
        let r2000_unprov = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            session,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2000, &[]),
        );
        assert_eq!(r2000_unprov.result, ResultCode::KERNEL_INVALID_STATE);
        let r2010_unprov = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            session,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2010, &[4, 1]),
        );
        assert_eq!(r2010_unprov.result, ResultCode::KERNEL_INVALID_STATE);

        // Provision shared memory.
        state
            .lock()
            .expect("lock")
            .set_shared_memory_paddr(GuestPAddr::new(0x0200_0000))
            .expect("paddr");

        // 2000: GetBuiltInFontSharedMemory returns copy handle + PL_SHARED_MEMORY_SIZE.
        let r2000 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            session,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2000, &[]),
        );
        assert_eq!(r2000.result, ResultCode::SUCCESS);
        assert_eq!(r2000.copy_handles.len(), 1);
        assert_eq!(
            u32::from_le_bytes(r2000.raw_out[0..4].try_into().expect("size")),
            u32::try_from(PL_SHARED_MEMORY_SIZE).expect("pl shm size")
        );

        // 2010: short raw_in fails with CMIF_INVALID_IN_RAW_SIZE (tested directly without CMIF padding).
        let direct_mgr = SharedFontManager::with_state(Arc::clone(&state));
        let short_req = IpcRequest {
            is_tipc: false,
            cmd_id: 2010,
            caller_pid: None,
            raw_in: &[0],
            buffers_x: &[],
            buffers_a: &[],
            buffer_b_lens: &[],
            buffer_c_lens: &[],
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
        };
        assert_eq!(
            direct_mgr.handle_get_built_in_font_data(&short_req).result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );

        // 2010: valid font type 4 (Korean) with option=true returns available=true + descriptor.
        let r2010 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            session,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2010, &[4, 1]),
        );
        assert_eq!(r2010.result, ResultCode::SUCCESS);
        assert!(r2010.raw_out.len() >= 16);
        assert_eq!(r2010.raw_out[0], 1);
        assert_eq!(r2010.raw_out[4], 4);
        let expected_region = default_shared_font_regions()[4];
        assert_eq!(
            u32::from_le_bytes(r2010.raw_out[8..12].try_into().expect("offset")),
            expected_region.offset
        );
        assert_eq!(
            u32::from_le_bytes(r2010.raw_out[12..16].try_into().expect("size")),
            expected_region.size
        );

        // 2010: out-of-range font type returns available=false and zeroed descriptor.
        let r2010_oob = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            session,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2010, &[6, 0]),
        );
        assert_eq!(r2010_oob.result, ResultCode::SUCCESS);
        assert_eq!(&r2010_oob.raw_out[..16], &[0_u8; 16]);
    }
}
