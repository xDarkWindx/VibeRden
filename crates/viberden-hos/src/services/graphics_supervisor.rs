//! Horizon OS Switch 2 (`NX2`) TIPC `am::IGraphicsSupervisor` and sub-interfaces (`#![forbid(unsafe_code)]`).
//!
//! Implements the Switch 2 graphics supervisor protocol (`ISelfController::GetGraphicsSupervisor`):
//! - [`GraphicsSupervisor`] (`am::IGraphicsSupervisor`): bootstrap (`4`, `11`, `101`, `126`),
//!   native memory/image pool lifecycle (`111`, `112`, `114`, `115`, `314`, `315`, `423`, `426`-`430`,
//!   `434`, `435`, `1211`, `1291`, `1501`, `1502`, `1510`), syncpoint context (`201`, `202`, `204`),
//!   display context (`301`, `303`, `305`), GPU control context (`401`, `402`, `497`), video
//!   decoder/encoder contexts (`901`-`903`, `905`, `906`, `911`, `912`, `961`, `991`, `1001`-`1003`),
//!   camera (`601`, `602`), frame/event contexts (`1101`, `1102`, `1111`, `1121`, `1201`-`1203`),
//!   and native NVIDIA driver session (`1402` -> `nvdrv:gsv`).
//! - [`SyncpointSupervisor`] (`am::ISyncpointSupervisor`, cmds `1`, `21`, `22`, `103`, `201`, `202`).
//! - [`Vi2Session`] (`am::IVi2Session`, cmds `1`, `3`, `5`, `11`, `13`, `21`, `31`, `32`, `51`, `53`,
//!   `101`-`107`, `111`, `112`, `201`, `202`, `212`, `228`, `229`, `251`, `252`, `261`-`272`, `301`,
//!   `351`, `352`, `354`), bridging presentations directly into [`ViState::present_native_frame`] and
//!   `VSync` monitors into [`ViState::register_vsync_event`].
//! - [`GpuSession`] (`am::IGpuSession`, cmds `11`, `12`, `21`, `22`, `33`, `41`, `42`, `202`, `203`)
//!   and [`GpuWorker`] (`am::IGpuWorker`, cmds `101`, `102`, `211`-`216`).
//! - [`EventSupervisor`] (`am::IEventSupervisor`, cmds `1`, `11`, `103`, `121`).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use viberden_types::{GuestVAddr, KernelObjectHandle};

use crate::KernelState;
use crate::handle_table::ResolvedHandle;
use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::{ErrorModule, ResultCode};
use crate::services::applet::{AppletState, OperationMode};
use crate::services::nvdrv::{
    MAX_NATIVE_REMAP_ENTRIES, NativeSparseRemapEntry, NvDrvService, NvDrvState, NvResult,
    decode_native_sparse_remap, select_native_memory_kind,
};
use crate::services::vi::{PresentedFrameInfo, VSYNC_INTERVAL_TICKS, ViPeriodicHook, ViState};

/// Android/HOS `PixelFormat::Rgba8888` (`1`).
const PIXEL_FORMAT_RGBA8888: u32 = 1;
/// Android/HOS `PixelFormat::Rgba1010102` (`43`).
const PIXEL_FORMAT_RGBA1010102: u32 = 43;
/// Default display 8-byte ASCII name (`"default\0"` in little-endian).
const DEFAULT_DISPLAY_NAME_U64: u64 = 0x0074_6C75_6166_6564;
/// Maximum outstanding presentations offered by `IVi2Session::ReportedAvailability`.
const VI2_MAX_OUTSTANDING_PRESENTS: u32 = 2;
/// Maximum `IGraphicsSupervisor` native memory allocations per session.
const MAX_NATIVE_MEMORIES: usize = 16_384;
/// Maximum `NativeImageRegistry` entries.
const MAX_NATIVE_IMAGES: usize = 16_384;
/// Maximum `ISyncpointSupervisor` / `IEventSupervisor` event slots.
const MAX_SUPERVISOR_EVENTS: usize = 63;
/// Maximum `IGpuSession` notification events.
const MAX_GPU_NOTIFICATION_EVENTS: usize = 64;
/// Maximum `IGpuSession` address spaces.
const MAX_GPU_ADDRESS_SPACES: usize = 64;
/// Maximum `IGpuSession` graphics devices.
const MAX_GPU_DEVICES: usize = 256;
/// Maximum `IVi2Session` request groups.
const MAX_VI2_REQUEST_GROUPS: usize = 8;
/// Maximum `IVi2Session` client states.
const MAX_VI2_CLIENT_STATES: usize = 16;
/// Maximum `IVi2Session` buffer slots per client.
const MAX_VI2_BUFFER_SLOTS: usize = 15;
/// Syncpoint cache RO memory header word values (`GraphicsSyncpointCache::Header`).
const SYNCPOINT_CACHE_HEADER: [u32; 8] = [1, 0, 191, 0x40, 0, 0x640, 8, 0x648];
/// Number of 64-bit syncpoint counters in the syncpoint cache (`192`).
const SYNCPOINT_CACHE_COUNTER_COUNT: usize = 192;
/// Byte offset of counter array inside the syncpoint cache RO page (`0x40`).
const SYNCPOINT_CACHE_VALUES_OFFSET: usize = 0x40;
/// Size of `GpuSparseMapRequest` wire entry (`40` bytes).
const GPU_SPARSE_MAP_REQUEST_SIZE: usize = 40;
/// SDR panel peak luminance reported by `IVi2Session::GetHdrStatus` (nits).
const SDR_PEAK_LUMINANCE_NITS: u32 = 400;
/// BT.2408 reference paper white reported by `IVi2Session::GetDisplayState105` (nits).
const HDR_PAPER_WHITE_NITS: u32 = 203;
/// GSV error module (`0xF3` = `243`).
const GSV_ERROR_MODULE: u16 = 0xF3;

const VI_ERR_INVALID_ARG: ResultCode = match ResultCode::from_parts(ErrorModule::Vi.as_u16(), 4) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
const VI_ERR_INVALID_STATE: ResultCode = match ResultCode::from_parts(ErrorModule::Vi.as_u16(), 5) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_STATE,
};
const VI_ERR_NOT_FOUND: ResultCode = match ResultCode::from_parts(ErrorModule::Vi.as_u16(), 7) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_NOT_FOUND,
};
const GSV_ERR_INVALID_SIZE: ResultCode = match ResultCode::from_parts(GSV_ERROR_MODULE, 0x80) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_SIZE,
};
const GSV_ERR_NOT_FOUND: ResultCode = match ResultCode::from_parts(GSV_ERROR_MODULE, 0x140) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_NOT_FOUND,
};

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset.checked_add(8)?)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset.checked_add(2)?)?;
    let arr: [u8; 2] = slice.try_into().ok()?;
    Some(u16::from_le_bytes(arr))
}

fn read_f32_le(bytes: &[u8], offset: usize) -> Option<f32> {
    read_u32_le(bytes, offset).map(f32::from_bits)
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

const fn tipc_err_with_raw(result: ResultCode, raw_out: Vec<u8>) -> IpcResponse {
    IpcResponse {
        result,
        raw_out,
        out_buffers_b: Vec::new(),
        out_buffers_c: Vec::new(),
        out_objects: Vec::new(),
        always_move_handles: false,
    }
}

fn tipc_result_with_move_handle(
    result: ResultCode,
    handle: Option<KernelObjectHandle>,
) -> IpcResponse {
    IpcResponse {
        result,
        raw_out: Vec::new(),
        out_buffers_b: Vec::new(),
        out_buffers_c: Vec::new(),
        out_objects: vec![OutObject::MoveHandle(handle)],
        always_move_handles: true,
    }
}

fn tipc_result_with_interface(
    result: ResultCode,
    iface: Option<Box<dyn ServiceHandler>>,
) -> IpcResponse {
    let obj = match iface {
        Some(h) if result.is_success() => OutObject::Interface(h),
        _ => OutObject::MoveHandle(None),
    };
    IpcResponse {
        result,
        raw_out: Vec::new(),
        out_buffers_b: Vec::new(),
        out_buffers_c: Vec::new(),
        out_objects: vec![obj],
        always_move_handles: true,
    }
}

/// Computes the Switch 2 native GPU SM profile (`0x807` / `0x808`) for a bootstrap flags word.
#[must_use]
pub const fn native_gpu_profile_for_bootstrap(flags: u64) -> Option<u32> {
    match flags {
        0x8000_0000_0000_0005 => Some(0x807),
        0x8000_0000_0000_0006 | 0x8000_0000_0000_0007 => Some(0x808),
        _ => None,
    }
}

/// Size and alignment computed for a Switch 2 native block-linear image pool (`cmds 435 / 1510`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeImageRequirements {
    /// Total byte size across `count` images.
    pub size: u64,
    /// Required byte alignment (always `4096`).
    pub alignment: u64,
}

/// Computes Switch 2 native image requirements matching `IGraphicsSupervisor` commands `435` / `1510`.
#[must_use]
pub fn calculate_native_image_requirements(
    preference: &[u32; 16],
    count: u32,
) -> Option<NativeImageRequirements> {
    if count == 0
        || preference[0] != 0
        || (preference[1] != 1 && preference[1] != 2)
        || preference[3] != 0
        || (preference[6] != 1 && preference[6] != 4)
        || preference[7] != 1
        || preference[4] < 3
        || preference[4] > 8
    {
        return None;
    }
    if preference.get(8..16)?.iter().any(|&w| w != 0) {
        return None;
    }
    let width = u64::from(preference[2] & 0xFFFF).checked_add(1)?;
    let height = u64::from(preference[2] >> 16).checked_add(1)?;
    let pitch_gobs = u64::from(preference[5]);
    let min_pitch = width.checked_mul(4)?.checked_add(63)?.checked_div(64)?;
    if pitch_gobs < min_pitch || pitch_gobs > 4096 {
        return None;
    }
    let block_height = 1u64.checked_shl(preference[4])?;
    let mask = block_height.checked_sub(1)?;
    let aligned_height = height.checked_add(mask)? & !mask;
    let image_size = pitch_gobs.checked_mul(64)?.checked_mul(aligned_height)?;
    let max_per_image = (1u64 << 48).checked_div(u64::from(count))?;
    if image_size > max_per_image {
        return None;
    }
    Some(NativeImageRequirements {
        size: image_size.checked_mul(u64::from(count))?,
        alignment: 4096,
    })
}

/// Checks whether a syncpoint counter satisfies a 32-bit modular or 64-bit wide wait threshold.
#[must_use]
pub const fn is_syncpoint_wait_satisfied(current: u32, threshold: u64, wide: bool) -> bool {
    if wide {
        (current as u64) >= threshold
    } else {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "32-bit modular syncpoint comparison intentionally compares low 32 bits"
        )]
        let diff = current.wrapping_sub(threshold as u32);
        (diff & 0x8000_0000) == 0
    }
}

fn is_known_vi2_display_name(name: u64) -> bool {
    let bytes = name.to_le_bytes();
    let len = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    let Ok(view) = std::str::from_utf8(bytes.get(..len).unwrap_or(&[])) else {
        return false;
    };
    matches!(
        view,
        "default"
            | "cpyrght"
            | "full"
            | "overlay"
            | "overlay0"
            | "overlay1"
            | "overlay2"
            | "test"
            | "adraw:s0"
            | "adraw:s1"
            | "adraw:s2"
            | "adraw:c0"
            | "adraw:c1"
            | "adraw:i0"
            | "player1"
            | "player2"
            | "player3"
            | "chat0"
            | "chat1"
            | "chat2"
            | "chat3"
            | "chat4"
            | "chat5"
            | "chat6"
            | "chat7"
            | "chat8"
            | "chat9"
            | "chat10"
            | "chat11"
            | "chat12"
            | "chat13"
            | "chat14"
            | "chat15"
            | "chvcam"
            | "null"
            | "#ld"
            | "#ld0"
            | "#ld1"
            | "#ovl0"
            | "#ld01"
            | "#ldv"
            | "#ovl1"
    )
}

const fn player_display_index(name: u64) -> Option<usize> {
    if (name & 0xFFFF_FFFF_FFFF) != 0x7265_7961_6C70 || (name >> 56) != 0 {
        return None;
    }
    let ch = ((name >> 48) & 0xFF) as u8;
    if ch >= b'1' && ch <= b'3' {
        Some(ch.saturating_sub(b'1') as usize)
    } else {
        None
    }
}

/// Decodes a 40-byte `GpuSparseMapRequest` into a `NativeSparseRemapEntry`.
fn decode_gpu_sparse_map_request(bytes: &[u8]) -> Option<NativeSparseRemapEntry> {
    if bytes.len() < GPU_SPARSE_MAP_REQUEST_SIZE {
        return None;
    }
    let address = read_u64_le(bytes, 0)?;
    let size = read_u64_le(bytes, 8)?;
    let read_only = *bytes.get(16)?;
    let cache = *bytes.get(17)?;
    let reserved0 = *bytes.get(18)?;
    let kind = *bytes.get(19)?;
    let fallback_kind = *bytes.get(20)?;
    let comptag_mode = *bytes.get(21)?;
    let reserved1 = read_u16_le(bytes, 22)?;
    let memory = read_u32_le(bytes, 24)?;
    let reserved2 = read_u32_le(bytes, 28)?;
    let source_offset = read_u64_le(bytes, 32)?;

    if size == 0
        || ((address | size | source_offset) & 0xFFF) != 0
        || cache > 1
        || read_only != 0
        || comptag_mode != 0
        || reserved0 != 0
        || reserved1 != 0
        || reserved2 != 0
    {
        return None;
    }
    let entry = NativeSparseRemapEntry {
        flags: 0x1000 | if cache != 0 { 4 } else { 0 },
        kind: u16::from(kind),
        fallback_kind: u16::from(fallback_kind),
        reserved: 0,
        handle: memory,
        source_pages: source_offset >> 12,
        destination_pages: address >> 12,
        pages: size >> 12,
    };
    decode_native_sparse_remap(entry)?;
    Some(entry)
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct NativeImageEntry {
    id: u32,
    memory_id: u32,
    preference: [u32; 16],
    size: u64,
    window_pool: bool,
    video_pool_id: Option<u32>,
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct NativeImageBacking {
    memory_id: u32,
    parent_id: u32,
    offset: u64,
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct NativeGpuImageMapping {
    as_id: u32,
    image_id: u32,
    address: u64,
    size: u64,
    references: u32,
}

#[derive(Debug, Default, viberden_state::SaveState)]
struct NativeImageRegistry {
    images: Vec<NativeImageEntry>,
    backings: Vec<NativeImageBacking>,
    gpu_mappings: Vec<NativeGpuImageMapping>,
}

fn build_native_gpu_image_descriptor(
    img: &NativeImageEntry,
) -> Result<(u64, u64, [u64; 16]), ResultCode> {
    let mut descriptor = [0u64; 16];
    if let Some(pool_id) = img.video_pool_id {
        let index = img
            .id
            .checked_sub(pool_id)
            .ok_or(ResultCode::KERNEL_INVALID_SIZE)?;
        let count = index
            .checked_add(1)
            .ok_or(ResultCode::KERNEL_INVALID_SIZE)?;
        if let Some(layout) = ImageLayout::from_preference(&img.preference, count) {
            let offset = layout.image_offset(index);
            if offset > u64::from(u32::MAX) {
                return Err(ResultCode::KERNEL_INVALID_SIZE);
            }
            let image_bytes = u64::from(layout.image_bytes);
            descriptor[0] = 1;
            descriptor[1] = u64::from(img.preference[2]);
            descriptor[4] = 0x1_0100_0001;
            descriptor[5] = offset | (image_bytes << 32);
            return Ok((offset, image_bytes, descriptor));
        }
    }
    let map_size = (img.size.saturating_add(0xFFF)) & !0xFFF;
    descriptor[0] = 1;
    descriptor[1] = u64::from(img.preference[2]);
    descriptor[4] = 0x1_0100_0001;
    descriptor[5] = map_size << 32;
    Ok((0, map_size, descriptor))
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct GpuDeviceEntry {
    _name: u64,
    _debug_label: u64,
}

#[derive(Debug, viberden_state::SaveState)]
struct GpuDeviceRegistry {
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    events: [Option<KernelObjectHandle>; MAX_GPU_NOTIFICATION_EVENTS],
    address_spaces: [Option<i32>; MAX_GPU_ADDRESS_SPACES],
    address_space_registered: [bool; MAX_GPU_ADDRESS_SPACES],
    devices: Vec<Option<GpuDeviceEntry>>,
}

impl GpuDeviceRegistry {
    fn new(nvdrv_state: Arc<Mutex<NvDrvState>>) -> Self {
        Self {
            nvdrv_state,
            events: [None; MAX_GPU_NOTIFICATION_EVENTS],
            address_spaces: [None; MAX_GPU_ADDRESS_SPACES],
            address_space_registered: [false; MAX_GPU_ADDRESS_SPACES],
            devices: vec![None; MAX_GPU_DEVICES],
        }
    }

    fn owns_registered_as(&self, as_id: u32) -> bool {
        let Ok(target) = i32::try_from(as_id) else {
            return false;
        };
        self.address_spaces
            .iter()
            .zip(self.address_space_registered.iter())
            .any(|(&fd, &reg)| reg && fd == Some(target))
    }

    fn register_as(&mut self, as_id: u32) -> ResultCode {
        let Ok(target) = i32::try_from(as_id) else {
            return ResultCode::KERNEL_NOT_FOUND;
        };
        for (fd, reg) in self
            .address_spaces
            .iter()
            .zip(self.address_space_registered.iter_mut())
        {
            if *fd == Some(target) {
                *reg = true;
                return ResultCode::SUCCESS;
            }
        }
        ResultCode::KERNEL_NOT_FOUND
    }
}

/// Static command table for `am::IGraphicsSupervisor`.
pub const GRAPHICS_SUPERVISOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 4,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "BindProcess",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "CompleteBootstrap",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 111,
        name: "CreateNativeMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 112,
        name: "DestroyNativeMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 114,
        name: "BindNativeMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 115,
        name: "ConfigureNativeMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 126,
        name: "QueryMemoryMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "InitializeSyncpointContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "GetSyncpointSession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 204,
        name: "BindSyncpointMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 301,
        name: "InitializeDisplayContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 303,
        name: "FinalizeDisplayContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 305,
        name: "OpenDisplaySession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 314,
        name: "DestroyNativeWindowAliasImagePool",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 315,
        name: "CreateNativeWindowAliasImagePool",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 401,
        name: "InitializeGpuContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 402,
        name: "ActivateGpuContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 423,
        name: "BindNativeGpuMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 426,
        name: "MapNativeGpuImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 427,
        name: "UnmapNativeGpuImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 428,
        name: "QueryNativeGpuImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 429,
        name: "CreateNativeImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 430,
        name: "DestroyNativeImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 434,
        name: "RegisterGpuAddressSpace",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 435,
        name: "CalculateNativeImageSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 497,
        name: "OpenGpuSession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 601,
        name: "CreateCameraContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 602,
        name: "OpenCameraSession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 901,
        name: "InitializeVideoDecoder",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 902,
        name: "OpenVideoDecoderContext902",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 903,
        name: "FinalizeVideoDecoder",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 905,
        name: "OpenVideoDecoderContext905",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 906,
        name: "OpenVideoDecoderContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 911,
        name: "CreateVideoImagePool",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 912,
        name: "DestroyVideoImagePool",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 961,
        name: "QueryVideoImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 991,
        name: "CalculateVideoImageRequirements",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1001,
        name: "InitializeVideoEncoder",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1002,
        name: "OpenVideoEncoderContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1003,
        name: "FinalizeVideoEncoder",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1101,
        name: "InitializeFrameContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1102,
        name: "ActivateFrameContext",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1111,
        name: "SetGraphicsClass1111",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1121,
        name: "GetNativeEvent1121",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1201,
        name: "SequenceCommand1201",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1202,
        name: "SequenceCommand1202",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1203,
        name: "SequenceCommand1203",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1211,
        name: "CreateChatImagePool",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1291,
        name: "CalculateRequiredBufferMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1402,
        name: "GetNvidiaDriver",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1501,
        name: "InitializeImageContext1501",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1502,
        name: "InitializeImageContext1502",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1510,
        name: "CalculateImageRequirements",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::ISyncpointSupervisor`.
pub const SYNCPOINT_SUPERVISOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetMaximumEventCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "SetEventCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "GetEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "QueryCounter",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "ArmWait",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "CancelWait",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IVi2Session`.
pub const VI2_SESSION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetNotificationLimit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetSessionLimit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetRequestGroupLimit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetNotificationEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "ReleaseNotificationEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "GetNotifications",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "CreateRequestGroupEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 32,
        name: "DuplicateRequestGroupEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "ConfigureRequestGroups",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 53,
        name: "GetRecordedTimestamps",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "OpenDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "CloseDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "QueryDisplayRefreshRate",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 104,
        name: "GetHdrStatus",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 105,
        name: "GetDisplayState105",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 106,
        name: "GetBufferMaxResolution",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 107,
        name: "GetDisplayState107",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 111,
        name: "OpenEndpoint",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 112,
        name: "CloseEndpoint",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "RegisterClientState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "UnregisterClientState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 212,
        name: "GetClientAvailability",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 228,
        name: "CancelClientBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 229,
        name: "PresentClientBuffer",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 251,
        name: "BindClientDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 252,
        name: "UnbindClientDisplay",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 261,
        name: "RegisterDisplayEventMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 262,
        name: "UnregisterDisplayEventMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 263,
        name: "RegisterDisplayMonitor263",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 264,
        name: "UnregisterDisplayMonitor264",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 265,
        name: "RegisterHdrStatusMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 266,
        name: "UnregisterHdrStatusMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 267,
        name: "RegisterDisplayMonitor267",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 268,
        name: "UnregisterDisplayMonitor268",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 269,
        name: "RegisterBufferMaxResolutionMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 270,
        name: "UnregisterBufferMaxResolutionMonitor",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 271,
        name: "RegisterDisplayMonitor271",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 272,
        name: "UnregisterDisplayMonitor272",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 301,
        name: "SetDisplayParameter301",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 351,
        name: "SetClientOutputEncoding",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 352,
        name: "SetClientOutputLevels",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 354,
        name: "GetDisplayState354",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IGpuSession`.
pub const GPU_SESSION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetNotificationRange",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GetNotificationEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "RequestWorker",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "AcquireWorker",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 33,
        name: "CreateAddressSpace",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 41,
        name: "CreateGraphicsDevice",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 42,
        name: "DestroyGraphicsDevice",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 202,
        name: "GetGsvPartition",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 203,
        name: "GetUserPartition",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IGpuWorker`.
pub const GPU_WORKER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 101,
        name: "CreateGpuAccessibleMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "DestroyGpuAccessibleMemory",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 211,
        name: "NormalMapGpuMemory4K",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 212,
        name: "NormalModifyGpuMemory4K",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 213,
        name: "NormalUnmapGpuMemory4K",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 214,
        name: "CreateSparseRegion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 215,
        name: "DestroySparseRegion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 216,
        name: "ExecuteSparseMapRequests",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `am::IEventSupervisor`.
pub const EVENT_SUPERVISOR_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetMaximumEventCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "CreateEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 103,
        name: "BindEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 121,
        name: "CreateMetadataPool",
        status: ServiceCmdStatus::Implemented,
    },
];

const NATIVE_SESSION_1121_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Echo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "Command11",
        status: ServiceCmdStatus::Implemented,
    },
];

const CAMERA_CONTEXT_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 3,
        name: "OpenDevice",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "Command21",
        status: ServiceCmdStatus::Implemented,
    },
];

const VIDEO_CONTEXT_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 1,
    name: "CreateDecoder",
    status: ServiceCmdStatus::Implemented,
}];

const VIDEO_CODEC_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetSubmissionEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "Start",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "Flush",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 109,
        name: "Submit",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 115,
        name: "Finalize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 207,
        name: "Stop",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 212,
        name: "UnregisterImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 213,
        name: "GetOutputProperties",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 314,
        name: "ReleaseImage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "Configure",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 200,
        name: "Initialize200",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 201,
        name: "Initialize201",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 311,
        name: "RegisterImage",
        status: ServiceCmdStatus::Implemented,
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
enum BootstrapPhase {
    Created,
    Initialized,
    ProcessBound,
    Ready,
}

/// Switch 2 TIPC `am::IGraphicsSupervisor` session returned by `ISelfController::GetGraphicsSupervisor`.
#[derive(Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "tracks independent Switch 2 graphics supervisor subsystem readiness gates"
)]
#[derive(viberden_state::SaveState)]
pub struct GraphicsSupervisor {
    aruid: u64,
    applet_state: Arc<Mutex<AppletState>>,
    vi_state: Arc<Mutex<ViState>>,
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    phase: BootstrapPhase,
    native_gpu_profile: Option<u32>,
    image_context_initialized: bool,
    image_formats_initialized: bool,
    syncpoint_context_initialized: bool,
    display_context_initialized: bool,
    gpu_context_initialized: bool,
    gpu_context_ready: bool,
    frame_context_initialized: bool,
    frame_context_ready: bool,
    video_decoder_initialized: bool,
    video_encoder_initialized: bool,
    sequence_started: bool,
    sequence_session_returned: bool,
    sequence_finished: bool,
    nv_driver_opened: bool,
    syncpoint_bound: bool,
    syncpoint_request_event: Option<KernelObjectHandle>,
    syncpoint_completed_event: Option<KernelObjectHandle>,
    native_memories: Vec<u32>,
    next_native_image_id: u32,
    images: Arc<Mutex<NativeImageRegistry>>,
    gpu_sessions: Vec<Weak<Mutex<GpuDeviceRegistry>>>,
}

impl GraphicsSupervisor {
    /// Creates a new `am::IGraphicsSupervisor` session wired to shared `AppletState`, `ViState`,
    /// and `NvDrvState`.
    #[must_use]
    pub fn new(
        aruid: u64,
        applet_state: Arc<Mutex<AppletState>>,
        vi_state: Arc<Mutex<ViState>>,
        nvdrv_state: Arc<Mutex<NvDrvState>>,
    ) -> Self {
        Self {
            aruid,
            applet_state,
            vi_state,
            nvdrv_state,
            phase: BootstrapPhase::Created,
            native_gpu_profile: None,
            image_context_initialized: false,
            image_formats_initialized: false,
            syncpoint_context_initialized: false,
            display_context_initialized: false,
            gpu_context_initialized: false,
            gpu_context_ready: false,
            frame_context_initialized: false,
            frame_context_ready: false,
            video_decoder_initialized: false,
            video_encoder_initialized: false,
            sequence_started: false,
            sequence_session_returned: false,
            sequence_finished: false,
            nv_driver_opened: false,
            syncpoint_bound: false,
            syncpoint_request_event: None,
            syncpoint_completed_event: None,
            native_memories: Vec::new(),
            next_native_image_id: 1,
            images: Arc::new(Mutex::new(NativeImageRegistry::default())),
            gpu_sessions: Vec::new(),
        }
    }

    /// Returns the negotiated Switch 2 native GPU SM profile (`Some(0x807)` or `Some(0x808)`).
    #[must_use]
    pub const fn native_gpu_profile(&self) -> Option<u32> {
        self.native_gpu_profile
    }

    fn handle_initialize(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.copy_handles.len() != 1 || req.raw_in.len() != 48 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        if !matches!(
            req.copy_handles.first(),
            Some(ResolvedHandle::CurrentProcess)
        ) {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        if self.phase != BootstrapPhase::Created {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        let (Some(aruid), Some(flags)) = (read_u64_le(req.raw_in, 0), read_u64_le(req.raw_in, 8))
        else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        };
        if aruid != self.aruid {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
        }
        let all_params_zero = (0usize..4).all(|i| {
            let off = 16usize.saturating_add(i.saturating_mul(8));
            read_u64_le(req.raw_in, off) == Some(0)
        });
        let Some(profile) = native_gpu_profile_for_bootstrap(flags) else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        };
        if !all_params_zero {
            return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        }
        self.phase = BootstrapPhase::Initialized;
        self.native_gpu_profile = Some(profile);
        IpcResponse::ok()
    }

    fn handle_bind_process(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.copy_handles.len() != 1 || !req.raw_in.is_empty() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        if !matches!(
            req.copy_handles.first(),
            Some(ResolvedHandle::CurrentProcess)
        ) {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_HANDLE);
        }
        if self.phase != BootstrapPhase::Initialized {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        self.phase = BootstrapPhase::ProcessBound;
        IpcResponse::ok()
    }

    fn handle_complete_bootstrap(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if !req.raw_in.is_empty() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        if self.phase != BootstrapPhase::ProcessBound {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        self.phase = BootstrapPhase::Ready;
        IpcResponse::ok()
    }

    fn handle_query_memory_mode(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let rc = if !req.raw_in.is_empty() {
            ResultCode::KERNEL_INVALID_COMBINATION
        } else if self.phase == BootstrapPhase::Ready {
            ResultCode::SUCCESS
        } else {
            ResultCode::KERNEL_INVALID_STATE
        };
        tipc_err_with_raw(rc, 0u32.to_le_bytes().to_vec())
    }

    fn handle_configure_native_memory(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let rc = match (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4)) {
            (Some(mode), Some(0)) if req.raw_in.len() == 8 && (mode == 0 || mode == 2) => {
                if self.phase == BootstrapPhase::Ready {
                    ResultCode::SUCCESS
                } else {
                    ResultCode::KERNEL_INVALID_STATE
                }
            }
            _ => ResultCode::KERNEL_INVALID_COMBINATION,
        };
        tipc_err_with_raw(rc, 0u64.to_le_bytes().to_vec())
    }

    fn handle_create_native_memory(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let mut id = 0u32;
        let rc = if req.raw_in.len() == 12 {
            let flags = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX) & 0xFF;
            let size = read_u64_le(req.raw_in, 4).unwrap_or(0);
            if flags > 3 {
                ResultCode::KERNEL_INVALID_COMBINATION
            } else if self.phase != BootstrapPhase::Ready
                || !self.image_formats_initialized
                || !self.nv_driver_opened
            {
                ResultCode::KERNEL_INVALID_STATE
            } else if size == 0 || size > (1u64 << 48) {
                GSV_ERR_INVALID_SIZE
            } else if self.native_memories.len() >= MAX_NATIVE_MEMORIES {
                ResultCode::KERNEL_OUT_OF_RESOURCE
            } else if let Ok(mut nv) = self.nvdrv_state.lock() {
                match nv.nvmap_mut().create_handle_u64(size) {
                    Ok(h) => {
                        id = h;
                        self.native_memories.push(h);
                        ResultCode::SUCCESS
                    }
                    Err(_) => ResultCode::KERNEL_OUT_OF_RESOURCE,
                }
            } else {
                ResultCode::KERNEL_INVALID_STATE
            }
        } else {
            ResultCode::KERNEL_INVALID_COMBINATION
        };
        tipc_err_with_raw(rc, id.to_le_bytes().to_vec())
    }

    fn bind_native_memory_backing(
        &self,
        ctx: &IpcContext<'_>,
        id: u32,
        address: u64,
        size: u64,
        flags: u64,
        offset: u64,
    ) -> ResultCode {
        if !self.nv_driver_opened || !self.native_memories.contains(&id) {
            return ResultCode::KERNEL_NOT_FOUND;
        }
        if (flags != 0 && flags != 2) || offset != 0 {
            return ResultCode::KERNEL_NOT_IMPLEMENTED;
        }
        if size == 0 || address == 0 || address.checked_add(size).is_none() {
            return ResultCode::KERNEL_INVALID_SIZE;
        }
        if (address & 0xFFF) != 0 {
            return ResultCode::KERNEL_INVALID_ADDRESS;
        }
        if flags == 2 {
            if let Err(rc) = ctx.validate_gpu_accessible_range(GuestVAddr::new(address), size) {
                return rc;
            }
        } else if !ctx.is_range_mapped(GuestVAddr::new(address), size) {
            return ResultCode::KERNEL_INVALID_CURRENT_MEMORY;
        }
        let Ok(mut nv) = self.nvdrv_state.lock() else {
            return ResultCode::KERNEL_INVALID_STATE;
        };
        let Some(handle) = nv.nvmap().get(id) else {
            return ResultCode::KERNEL_NOT_FOUND;
        };
        if handle.allocated {
            return ResultCode::KERNEL_INVALID_STATE;
        }
        if handle.size != size {
            return ResultCode::KERNEL_INVALID_SIZE;
        }
        match nv.nvmap_mut().alloc_native(id, address) {
            NvResult::Success => ResultCode::SUCCESS,
            NvResult::AlreadyAllocated => ResultCode::KERNEL_INVALID_STATE,
            _ => ResultCode::KERNEL_OUT_OF_RESOURCE,
        }
    }

    fn handle_bind_native_memory(
        &mut self,
        ctx: &IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if req.raw_in.len() != 36 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let (Some(id), Some(address), Some(size), Some(flags), Some(offset)) = (
            read_u32_le(req.raw_in, 0),
            read_u64_le(req.raw_in, 4),
            read_u64_le(req.raw_in, 12),
            read_u64_le(req.raw_in, 20),
            read_u64_le(req.raw_in, 28),
        ) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        };
        IpcResponse::err(self.bind_native_memory_backing(ctx, id, address, size, flags, offset))
    }

    fn release_native_memory(&mut self, id: u32) -> ResultCode {
        let Some(pos) = self.native_memories.iter().position(|&m| m == id) else {
            return ResultCode::KERNEL_NOT_FOUND;
        };
        if !self.nv_driver_opened {
            return ResultCode::KERNEL_NOT_FOUND;
        }
        let Ok(mut nv) = self.nvdrv_state.lock() else {
            return ResultCode::KERNEL_INVALID_STATE;
        };
        let Some(handle) = nv.nvmap().get(id) else {
            return ResultCode::KERNEL_NOT_FOUND;
        };
        if handle.dups > 1 {
            return ResultCode::KERNEL_BUSY;
        }
        let _ = nv.nvmap_mut().free_handle(id);
        self.native_memories.remove(pos);
        if let Ok(mut reg) = self.images.lock()
            && let Some(bpos) = reg.backings.iter().position(|b| b.memory_id == id)
        {
            let backing = reg.backings.remove(bpos);
            let _ = nv.nvmap_mut().free_handle(backing.parent_id);
        }
        ResultCode::SUCCESS
    }

    fn handle_destroy_native_memory(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let rc = if req.raw_in.len() == 4 {
            let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
            self.release_native_memory(id)
        } else {
            ResultCode::KERNEL_INVALID_COMBINATION
        };
        IpcResponse::err(rc)
    }

    fn handle_bind_native_gpu_memory(
        &mut self,
        ctx: &IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if req.raw_in.len() != 48 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let (
            Some(id),
            Some(address),
            Some(size),
            Some(parent_id),
            Some(offset),
            Some(pad0),
            Some(pad1),
        ) = (
            read_u32_le(req.raw_in, 0),
            read_u64_le(req.raw_in, 4),
            read_u64_le(req.raw_in, 12),
            read_u32_le(req.raw_in, 20),
            read_u64_le(req.raw_in, 24),
            read_u64_le(req.raw_in, 32),
            read_u64_le(req.raw_in, 40),
        )
        else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        };
        if pad0 != 0 || pad1 != 0 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        if !self.nv_driver_opened {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        }
        let parent_ok = if let Ok(mut nv) = self.nvdrv_state.lock() {
            match nv.nvmap().get(parent_id) {
                Some(parent) if parent.allocated => {
                    let expected_addr = parent.guest_va.checked_add(offset);
                    if offset <= parent.size
                        && size <= parent.size.saturating_sub(offset)
                        && expected_addr == Some(address)
                    {
                        nv.nvmap_mut().dup_handle(parent_id) == NvResult::Success
                    } else {
                        false
                    }
                }
                _ => false,
            }
        } else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if !parent_ok {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        }
        let rc = self.bind_native_memory_backing(ctx, id, address, size, 2, 0);
        if rc.is_success() {
            if let Ok(mut reg) = self.images.lock() {
                reg.backings.push(NativeImageBacking {
                    memory_id: id,
                    parent_id,
                    offset,
                });
            }
        } else if let Ok(mut nv) = self.nvdrv_state.lock() {
            let _ = nv.nvmap_mut().free_handle(parent_id);
        }
        IpcResponse::err(rc)
    }

    fn handle_calculate_image_requirements(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let gpu_image = req.cmd_id == 435;
        let mut out_size = 0u64;
        let mut out_align = 0u64;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 68 {
            let mut pref = [0u32; 16];
            for (i, slot) in pref.iter_mut().enumerate() {
                *slot = read_u32_le(req.raw_in, i.saturating_mul(4)).unwrap_or(0);
            }
            let count = read_u32_le(req.raw_in, 64).unwrap_or(0);
            let expected_kind = if gpu_image { 1u32 } else { 2u32 };
            if pref[1] == expected_kind {
                if self.phase != BootstrapPhase::Ready || !self.image_formats_initialized {
                    rc = ResultCode::KERNEL_INVALID_STATE;
                } else if let Some(reqs) = calculate_native_image_requirements(&pref, count) {
                    out_size = reqs.size;
                    out_align = reqs.alignment;
                    rc = ResultCode::SUCCESS;
                } else if count == 0 && calculate_native_image_requirements(&pref, 1).is_some() {
                    rc = GSV_ERR_INVALID_SIZE;
                } else {
                    rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
                }
            }
        }
        let mut raw = Vec::with_capacity(if gpu_image { 8 } else { 16 });
        push_u64(&mut raw, out_size);
        if !gpu_image {
            push_u64(&mut raw, out_align);
        }
        tipc_err_with_raw(rc, raw)
    }

    fn handle_create_native_image(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let mut out_id = 0u32;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 72 {
            let mut pref = [0u32; 16];
            for (i, slot) in pref.iter_mut().enumerate() {
                *slot = read_u32_le(req.raw_in, i.saturating_mul(4)).unwrap_or(0);
            }
            let count = read_u32_le(req.raw_in, 64).unwrap_or(0);
            let memory_id = read_u32_le(req.raw_in, 68).unwrap_or(0);
            if pref[1] == 1 {
                if self.phase != BootstrapPhase::Ready
                    || !self.gpu_context_ready
                    || !self.image_formats_initialized
                    || !self.nv_driver_opened
                {
                    rc = ResultCode::KERNEL_INVALID_STATE;
                } else if let Some(reqs) = calculate_native_image_requirements(&pref, count) {
                    rc = ResultCode::KERNEL_NOT_FOUND;
                    if self.native_memories.contains(&memory_id)
                        && let Ok(mut nv) = self.nvdrv_state.lock()
                        && let Some(mem) = nv.nvmap().get(memory_id)
                        && mem.allocated
                    {
                        if mem.size < reqs.size {
                            rc = ResultCode::KERNEL_INVALID_SIZE;
                        } else if let Ok(mut reg) = self.images.lock() {
                            if reg.images.len() < MAX_NATIVE_IMAGES
                                && self.next_native_image_id != 0
                                && nv.nvmap_mut().dup_handle(memory_id) == NvResult::Success
                            {
                                let id = self.next_native_image_id;
                                self.next_native_image_id =
                                    self.next_native_image_id.wrapping_add(1);
                                reg.images.push(NativeImageEntry {
                                    id,
                                    memory_id,
                                    preference: pref,
                                    size: reqs.size,
                                    window_pool: false,
                                    video_pool_id: None,
                                });
                                out_id = id;
                                rc = ResultCode::SUCCESS;
                            } else {
                                rc = ResultCode::KERNEL_OUT_OF_RESOURCE;
                            }
                        } else {
                            rc = ResultCode::KERNEL_INVALID_STATE;
                        }
                    }
                } else {
                    rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
                }
            }
        }
        tipc_err_with_raw(rc, out_id.to_le_bytes().to_vec())
    }

    fn handle_destroy_native_image(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() != 4 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
        if !self.nv_driver_opened {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        }
        let Ok(mut reg) = self.images.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(pos) = reg.images.iter().position(|img| img.id == id) else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        if reg.images.get(pos).is_some_and(|img| img.window_pool) {
            return IpcResponse::err(ResultCode::KERNEL_BUSY);
        }
        let removed = reg.images.remove(pos);
        if let Ok(mut nv) = self.nvdrv_state.lock() {
            let _ = nv.nvmap_mut().free_handle(removed.memory_id);
        }
        IpcResponse::ok()
    }

    fn handle_configure_window_image_pool(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let create = req.cmd_id == 315;
        let expected_len = if create { 8 } else { 4 };
        if req.raw_in.len() != expected_len {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
        let Ok(mut reg) = self.images.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(img) = reg.images.iter_mut().find(|img| img.id == id) else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        if create && read_u32_le(req.raw_in, 4) != Some(1) {
            return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        }
        if img.window_pool == create {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        img.window_pool = create;
        IpcResponse::ok()
    }

    fn handle_query_native_gpu_image(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let mut descriptor = [0u64; 16];
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 4 {
            let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
            if let Ok(reg) = self.images.lock() {
                if let Some(img) = reg.images.iter().find(|i| i.id == id) {
                    match build_native_gpu_image_descriptor(img) {
                        Ok((_, _, desc)) => {
                            descriptor = desc;
                            rc = ResultCode::SUCCESS;
                        }
                        Err(err) => rc = err,
                    }
                } else {
                    rc = ResultCode::KERNEL_NOT_FOUND;
                }
            } else {
                rc = ResultCode::KERNEL_INVALID_STATE;
            }
        }
        let mut raw = Vec::with_capacity(148);
        push_u64(&mut raw, 0);
        push_u64(&mut raw, 0);
        for word in descriptor {
            push_u64(&mut raw, word);
        }
        push_u32(&mut raw, 0);
        tipc_err_with_raw(rc, raw)
    }

    fn handle_map_native_gpu_image(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let mut address = 0u64;
        let mut size = 0u64;
        let mut descriptor = [0u64; 16];
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 16 {
            let image_id = read_u32_le(req.raw_in, 0).unwrap_or(0);
            let mode = read_u32_le(req.raw_in, 4).unwrap_or(0);
            let as_id = read_u32_le(req.raw_in, 8).unwrap_or(0);
            let access = read_u32_le(req.raw_in, 12).unwrap_or(0) & 0xFF;
            if mode == 1 && (access == 1 || access == 3) {
                let owns_as = self.gpu_sessions.iter().any(|w| {
                    w.upgrade()
                        .and_then(|g| g.lock().ok().map(|s| s.owns_registered_as(as_id)))
                        .unwrap_or(false)
                });
                if !owns_as {
                    rc = ResultCode::KERNEL_NOT_FOUND;
                } else if let Ok(mut reg) = self.images.lock() {
                    if let Some(img) = reg.images.iter().find(|i| i.id == image_id).cloned() {
                        match build_native_gpu_image_descriptor(&img) {
                            Ok((offset, image_bytes, mut desc)) => {
                                if let Some(existing) = reg
                                    .gpu_mappings
                                    .iter_mut()
                                    .find(|m| m.as_id == as_id && m.image_id == image_id)
                                {
                                    if let Some(next_ref) = existing.references.checked_add(1) {
                                        existing.references = next_ref;
                                        address = existing.address;
                                        size = existing.size;
                                        desc[5] &= 0xFFFF_FFFF_0000_0000;
                                        descriptor = desc;
                                        rc = ResultCode::SUCCESS;
                                    } else {
                                        rc = ResultCode::KERNEL_OUT_OF_RESOURCE;
                                    }
                                } else if let (Ok(as_fd), Ok(mut nv)) =
                                    (i32::try_from(as_id), self.nvdrv_state.lock())
                                {
                                    let map_size = (image_bytes.saturating_add(0xFFF)) & !0xFFF;
                                    match nv.as_map_native_image_4k(
                                        as_fd,
                                        img.memory_id,
                                        offset,
                                        map_size,
                                        0,
                                    ) {
                                        Ok(mapped_va) => {
                                            reg.gpu_mappings.push(NativeGpuImageMapping {
                                                as_id,
                                                image_id,
                                                address: mapped_va,
                                                size: map_size,
                                                references: 1,
                                            });
                                            address = mapped_va;
                                            size = map_size;
                                            desc[5] &= 0xFFFF_FFFF_0000_0000;
                                            descriptor = desc;
                                            rc = ResultCode::SUCCESS;
                                        }
                                        Err(_) => rc = ResultCode::KERNEL_OUT_OF_RESOURCE,
                                    }
                                } else {
                                    rc = ResultCode::KERNEL_NOT_FOUND;
                                }
                            }
                            Err(err) => rc = err,
                        }
                    } else {
                        rc = ResultCode::KERNEL_NOT_FOUND;
                    }
                } else {
                    rc = ResultCode::KERNEL_INVALID_STATE;
                }
            }
        }
        let mut raw = Vec::with_capacity(148);
        push_u64(&mut raw, address);
        push_u64(
            &mut raw,
            if size != 0 {
                address.saturating_add(size).saturating_sub(1)
            } else {
                0
            },
        );
        for word in descriptor {
            push_u64(&mut raw, word);
        }
        push_u32(&mut raw, 0);
        tipc_err_with_raw(rc, raw)
    }

    fn handle_unmap_native_gpu_image(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() != 24 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let image_id = read_u32_le(req.raw_in, 0).unwrap_or(0);
        let as_id = read_u32_le(req.raw_in, 4).unwrap_or(0);
        let addr = read_u64_le(req.raw_in, 8).unwrap_or(0);
        let end = read_u64_le(req.raw_in, 16).unwrap_or(0);
        if end < addr || end == u64::MAX {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let owns_as = self.gpu_sessions.iter().any(|w| {
            w.upgrade()
                .and_then(|g| g.lock().ok().map(|s| s.owns_registered_as(as_id)))
                .unwrap_or(false)
        });
        if !owns_as {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        }
        let Ok(target_fd) = i32::try_from(as_id) else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        let Some(size) = end.checked_sub(addr).and_then(|d| d.checked_add(1)) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if let Ok(mut reg) = self.images.lock()
            && let Some(pos) = reg.gpu_mappings.iter().position(|m| {
                m.as_id == as_id && m.image_id == image_id && m.address == addr && m.size == size
            })
        {
            if let Some(m) = reg.gpu_mappings.get_mut(pos)
                && m.references > 1
            {
                m.references = m.references.saturating_sub(1);
                return IpcResponse::ok();
            }
            reg.gpu_mappings.swap_remove(pos);
            drop(reg);
            crate::services::nvdrv::drain_gpu_backend(&self.nvdrv_state);
            if let Ok(mut nv) = self.nvdrv_state.lock()
                && nv.as_unmap_native_4k(target_fd, addr, size) == NvResult::Success
            {
                return IpcResponse::ok();
            }
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        }
        crate::services::nvdrv::drain_gpu_backend(&self.nvdrv_state);
        if let Ok(mut nv) = self.nvdrv_state.lock()
            && nv.as_unmap_native_4k(target_fd, addr, size) == NvResult::Success
        {
            return IpcResponse::ok();
        }
        IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
    }

    fn handle_bind_syncpoint_memory(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let fail = |rc: ResultCode| IpcResponse {
            result: rc,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::MoveHandle(None), OutObject::MoveHandle(None)],
            always_move_handles: true,
        };
        if req.copy_handles.len() != 2 || req.raw_in.len() != 24 {
            return fail(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let (Some(w0), Some(w1), Some(write_page_sz), Some(read_page_sz)) = (
            read_u32_le(req.raw_in, 0),
            read_u32_le(req.raw_in, 4),
            read_u64_le(req.raw_in, 8),
            read_u64_le(req.raw_in, 16),
        ) else {
            return fail(ResultCode::KERNEL_INVALID_COMBINATION);
        };
        if w0 != 1 || w1 != 0x1FF || write_page_sz != 0x1000 || read_page_sz != 0x2000 {
            return fail(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        if !self.syncpoint_context_initialized || !self.nv_driver_opened || self.syncpoint_bound {
            return fail(ResultCode::KERNEL_INVALID_STATE);
        }
        let (Some(ResolvedHandle::Object(write_obj)), Some(ResolvedHandle::Object(read_obj))) =
            (req.copy_handles.first(), req.copy_handles.get(1))
        else {
            return fail(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if write_obj == read_obj {
            return fail(ResultCode::KERNEL_INVALID_HANDLE);
        }
        let (Some(write_tm), Some(read_tm)) = (
            ctx.transfer_memory_info(*write_obj),
            ctx.transfer_memory_info(*read_obj),
        ) else {
            return fail(ResultCode::KERNEL_INVALID_HANDLE);
        };
        if write_tm.size.get() != 0x1000 || read_tm.size.get() != 0x2000 {
            return fail(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Ok(req_ev) = ctx.create_owned_event(false) else {
            return fail(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        let Ok(done_ev) = ctx.create_owned_event(false) else {
            let _ = ctx.release_service_ref(req_ev);
            return fail(ResultCode::KERNEL_OUT_OF_RESOURCE);
        };
        // Initialize RW page to zeros and RO page with header + 192 Unallocated counters.
        ctx.defer_guest_write(write_tm.address, vec![0u8; 0x1000]);
        let mut ro_bytes = vec![0u8; 0x2000];
        for (i, &word) in SYNCPOINT_CACHE_HEADER.iter().enumerate() {
            let off = i.saturating_mul(4);
            if let Some(dst) = ro_bytes.get_mut(off..off.saturating_add(4)) {
                dst.copy_from_slice(&word.to_le_bytes());
            }
        }
        for id in 0..SYNCPOINT_CACHE_COUNTER_COUNT {
            let off = SYNCPOINT_CACHE_VALUES_OFFSET.saturating_add(id.saturating_mul(8));
            if let Some(dst) = ro_bytes.get_mut(off..off.saturating_add(8)) {
                dst.copy_from_slice(&u64::MAX.to_le_bytes());
            }
        }
        ctx.defer_guest_write(read_tm.address, ro_bytes);
        if let Ok(mut nv) = self.nvdrv_state.lock() {
            nv.syncpoint_cache = Some(SyncpointCacheBinding::new(
                write_tm.address,
                read_tm.address,
                req_ev,
                done_ev,
            ));
        }
        self.syncpoint_bound = true;
        self.syncpoint_request_event = Some(req_ev);
        self.syncpoint_completed_event = Some(done_ev);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![
                OutObject::MoveHandle(Some(req_ev)),
                OutObject::MoveHandle(Some(done_ev)),
            ],
            always_move_handles: true,
        }
    }

    fn handle_open_display_session(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() != 8 {
            return tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None);
        }
        let flags = read_u64_le(req.raw_in, 0).unwrap_or(0);
        if !matches!(
            flags,
            0x0003_0002_0000 | 0x0003_0003_0000 | 0x0003_0004_0000
        ) {
            return tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None);
        }
        if !self.display_context_initialized {
            return tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None);
        }
        let session = Vi2Session::new(
            self.aruid,
            Arc::clone(&self.applet_state),
            Arc::clone(&self.vi_state),
            Arc::clone(&self.nvdrv_state),
            Arc::clone(&self.images),
        );
        tipc_result_with_interface(ResultCode::SUCCESS, Some(Box::new(session)))
    }

    fn handle_open_gpu_session(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() != 8 || read_u64_le(req.raw_in, 0) != Some(4) {
            return tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None);
        }
        if self.phase != BootstrapPhase::Ready || !self.nv_driver_opened {
            return tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None);
        }
        let registry = Arc::new(Mutex::new(GpuDeviceRegistry::new(Arc::clone(
            &self.nvdrv_state,
        ))));
        self.gpu_sessions.retain(|w| w.strong_count() > 0);
        self.gpu_sessions.push(Arc::downgrade(&registry));
        let session = GpuSession::new(registry);
        tipc_result_with_interface(ResultCode::SUCCESS, Some(Box::new(session)))
    }

    fn handle_register_gpu_as(&self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() != 4 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        if !self.gpu_context_ready {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
        for weak in &self.gpu_sessions {
            if let Some(reg_arc) = weak.upgrade()
                && let Ok(mut reg) = reg_arc.lock()
            {
                let rc = reg.register_as(id);
                if rc.is_success() {
                    return IpcResponse::ok();
                }
            }
        }
        IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
    }

    fn handle_get_nvidia_driver(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if !req.raw_in.is_empty() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        if self.phase != BootstrapPhase::Ready || !self.image_formats_initialized {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        }
        self.nv_driver_opened = true;
        let svc = NvDrvService::new_gsv(
            Arc::clone(&self.nvdrv_state),
            self.aruid,
            self.native_gpu_profile.unwrap_or(0x807),
        );
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: Vec::new(),
            out_objects: vec![OutObject::Interface(Box::new(svc))],
            always_move_handles: true,
        }
    }

    fn handle_open_video_decoder_context(&self, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            902 => {
                if !req.raw_in.is_empty() {
                    return tipc_result_with_interface(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                if !self.video_decoder_initialized {
                    return tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None);
                }
                tipc_result_with_interface(
                    ResultCode::SUCCESS,
                    Some(Box::new(VideoContext {
                        images: self.images.clone(),
                        nv: self.nvdrv_state.clone(),
                        encoder: req.cmd_id == 1002,
                    })),
                )
            }
            905 => {
                if req.raw_in.len() != 4 || read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX) > 1 {
                    return tipc_result_with_interface(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                if !self.video_decoder_initialized {
                    return tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None);
                }
                tipc_result_with_interface(
                    ResultCode::SUCCESS,
                    Some(Box::new(VideoContext {
                        images: self.images.clone(),
                        nv: self.nvdrv_state.clone(),
                        encoder: req.cmd_id == 1002,
                    })),
                )
            }
            906 => {
                if req.raw_in.len() != 12 {
                    return tipc_result_with_interface(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                let remote = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                let library_version = read_u64_le(req.raw_in, 4).unwrap_or(0);
                if remote > 1 {
                    return tipc_result_with_interface(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                if !self.video_decoder_initialized {
                    return tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None);
                }
                if library_version == 0 {
                    return tipc_result_with_interface(ResultCode::KERNEL_INVALID_ARGUMENT, None);
                }
                tipc_result_with_interface(
                    ResultCode::SUCCESS,
                    Some(Box::new(VideoContext {
                        images: self.images.clone(),
                        nv: self.nvdrv_state.clone(),
                        encoder: req.cmd_id == 1002,
                    })),
                )
            }
            _ => tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None),
        }
    }

    fn handle_video_image_requirements(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let mut size = 0u64;
        let mut alignment = 0u64;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 68 {
            if self.video_decoder_initialized {
                let mut pref = [0; 16];
                for (i, w) in pref.iter_mut().enumerate() {
                    *w = read_u32_le(req.raw_in, i.saturating_mul(4)).unwrap_or_default();
                }
                if let Some(layout) = ImageLayout::from_preference(
                    &pref,
                    read_u32_le(req.raw_in, 64).unwrap_or_default(),
                ) {
                    size = layout.pool_bytes;
                    alignment = 4096;
                    rc = ResultCode::SUCCESS;
                } else {
                    rc = GSV_ERR_INVALID_SIZE;
                }
            } else {
                rc = ResultCode::KERNEL_INVALID_STATE;
            }
        }
        let mut raw = Vec::with_capacity(16);
        push_u64(&mut raw, size);
        push_u64(&mut raw, alignment);
        tipc_err_with_raw(rc, raw)
    }

    fn handle_create_video_or_chat_pool(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let is_chat = req.cmd_id == 1211;
        let mut first_id = 0u32;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 72 {
            let mut pref = [0u32; 16];
            for (i, slot) in pref.iter_mut().enumerate() {
                *slot = read_u32_le(req.raw_in, i.saturating_mul(4)).unwrap_or(0);
            }
            let count = read_u32_le(req.raw_in, 64).unwrap_or(0);
            let memory_id = read_u32_le(req.raw_in, 68).unwrap_or(0);
            let ready = if is_chat {
                self.phase == BootstrapPhase::Ready && self.image_formats_initialized
            } else {
                self.video_decoder_initialized
            };
            if !ready {
                rc = ResultCode::KERNEL_INVALID_STATE;
            } else if is_chat && (pref[0] != 0 || pref[1] != 1 || pref[3] != 0) {
                rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
            } else if count == 0 {
                rc = GSV_ERR_INVALID_SIZE;
            } else if !self.native_memories.contains(&memory_id) {
                rc = if is_chat {
                    GSV_ERR_NOT_FOUND
                } else {
                    ResultCode::KERNEL_NOT_FOUND
                };
            } else if let Ok(mut reg) = self.images.lock() {
                if self.next_native_image_id != 0
                    && reg.images.len().saturating_add(count as usize) <= MAX_NATIVE_IMAGES
                {
                    let pool_id = self.next_native_image_id;
                    let img_size = if is_chat {
                        let width = u64::from((pref[2] & 0xfff0).saturating_add(16));
                        let height = u64::from(((pref[2] >> 16) & 0xff80).saturating_add(128));
                        width.saturating_mul(height).saturating_mul(4).max(4096)
                    } else if let Some(layout) = ImageLayout::from_preference(&pref, count) {
                        u64::from(layout.image_bytes)
                    } else {
                        return tipc_err_with_raw(GSV_ERR_INVALID_SIZE, vec![0; 4]);
                    };
                    for i in 0..count {
                        let id = pool_id.wrapping_add(i);
                        reg.images.push(NativeImageEntry {
                            id,
                            memory_id,
                            preference: pref,
                            size: img_size,
                            window_pool: false,
                            video_pool_id: Some(pool_id),
                        });
                    }
                    self.next_native_image_id = pool_id.wrapping_add(count);
                    first_id = pool_id;
                    rc = ResultCode::SUCCESS;
                } else {
                    rc = ResultCode::KERNEL_OUT_OF_RESOURCE;
                }
            } else {
                rc = ResultCode::KERNEL_INVALID_STATE;
            }
        }
        tipc_err_with_raw(rc, first_id.to_le_bytes().to_vec())
    }

    fn handle_required_buffer_memory(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let mut total = 0u64;
        let mut alignment = 0u64;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 68 {
            if self.phase != BootstrapPhase::Ready || !self.image_formats_initialized {
                rc = ResultCode::KERNEL_INVALID_STATE;
            } else {
                let w0 = read_u32_le(req.raw_in, 0).unwrap_or(0);
                let w1 = read_u32_le(req.raw_in, 4).unwrap_or(0);
                let dims = read_u32_le(req.raw_in, 8).unwrap_or(0);
                let w3 = read_u32_le(req.raw_in, 12).unwrap_or(0);
                let count = read_u32_le(req.raw_in, 64).unwrap_or(0);
                if w0 == 0 && w1 == 1 && w3 == 0 {
                    let width = u64::from((dims & 0xFFF0).saturating_add(0x10));
                    let height = u64::from(((dims >> 16) & 0xFF80).saturating_add(0x80));
                    let pixels = width.saturating_mul(height);
                    if count == 0 || pixels >= (1u64 << 30) {
                        rc = GSV_ERR_INVALID_SIZE;
                    } else {
                        let image = pixels.saturating_mul(4).max(0x1000);
                        let stride = image.saturating_add(0x1FFF) & !0x1FFF;
                        total = u64::from(count.saturating_sub(1))
                            .saturating_mul(stride)
                            .saturating_add(image);
                        alignment = 0x1000;
                        rc = ResultCode::SUCCESS;
                    }
                } else {
                    rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
                }
            }
        }
        let mut raw = Vec::with_capacity(16);
        push_u64(&mut raw, total);
        push_u64(&mut raw, alignment);
        tipc_err_with_raw(rc, raw)
    }
}

impl ServiceHandler for GraphicsSupervisor {
    crate::ipc::saved_service!(GraphicsSupervisor);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::IGraphicsSupervisor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        GRAPHICS_SUPERVISOR_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches the cohesive Switch 2 IGraphicsSupervisor TIPC command surface"
    )]
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            4 => self.handle_initialize(req),
            11 => self.handle_bind_process(req),
            101 => self.handle_complete_bootstrap(req),
            111 => self.handle_create_native_memory(req),
            112 => self.handle_destroy_native_memory(req),
            114 => self.handle_bind_native_memory(ctx, req),
            115 => self.handle_configure_native_memory(req),
            126 => self.handle_query_memory_mode(req),
            201 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase != BootstrapPhase::Ready {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else {
                    self.syncpoint_context_initialized = true;
                    IpcResponse::ok()
                }
            }
            202 => {
                if !req.raw_in.is_empty()
                    || !self.syncpoint_context_initialized
                    || !self.nv_driver_opened
                {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else {
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: Vec::new(),
                        out_objects: vec![OutObject::Interface(Box::new(
                            SyncpointSupervisor::new(Arc::clone(&self.nvdrv_state)),
                        ))],
                        always_move_handles: true,
                    }
                }
            }
            204 => self.handle_bind_syncpoint_memory(ctx, req),
            301 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase != BootstrapPhase::Ready {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else {
                    self.display_context_initialized = true;
                    IpcResponse::ok()
                }
            }
            303 => {
                if req.raw_in.is_empty() {
                    self.display_context_initialized = false;
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                }
            }
            305 => self.handle_open_display_session(req),
            314 | 315 => self.handle_configure_window_image_pool(req),
            401 | 402 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase != BootstrapPhase::Ready {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else if req.cmd_id == 401 {
                    self.gpu_context_initialized = true;
                    IpcResponse::ok()
                } else if self.gpu_context_initialized {
                    self.gpu_context_ready = true;
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            423 => self.handle_bind_native_gpu_memory(ctx, req),
            426 => self.handle_map_native_gpu_image(req),
            427 => self.handle_unmap_native_gpu_image(req),
            428 => self.handle_query_native_gpu_image(req),
            429 => self.handle_create_native_image(req),
            430 => self.handle_destroy_native_image(req),
            434 => self.handle_register_gpu_as(req),
            435 | 1510 => self.handle_calculate_image_requirements(req),
            497 => self.handle_open_gpu_session(req),
            601 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase == BootstrapPhase::Ready {
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            602 => {
                if req.raw_in.len() != 8 {
                    tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None)
                } else if read_u64_le(req.raw_in, 0).unwrap_or(u64::MAX) > 1 {
                    tipc_result_with_interface(GSV_ERR_NOT_FOUND, None)
                } else if self.phase != BootstrapPhase::Ready {
                    tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None)
                } else {
                    tipc_result_with_interface(
                        ResultCode::SUCCESS,
                        Some(Box::new(CameraContext::new())),
                    )
                }
            }
            901 | 1001 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase != BootstrapPhase::Ready || !self.nv_driver_opened {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else {
                    if req.cmd_id == 901 {
                        self.video_decoder_initialized = true;
                    } else {
                        self.video_encoder_initialized = true;
                    }
                    IpcResponse::ok()
                }
            }
            902 | 905 | 906 => self.handle_open_video_decoder_context(req),
            903 | 1003 => {
                if req.raw_in.is_empty() {
                    let slot = if req.cmd_id == 903 {
                        &mut self.video_decoder_initialized
                    } else {
                        &mut self.video_encoder_initialized
                    };
                    if *slot {
                        *slot = false;
                        IpcResponse::ok()
                    } else {
                        IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                    }
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                }
            }
            911 | 1211 => self.handle_create_video_or_chat_pool(req),
            912 => {
                if req.raw_in.len() == 4 {
                    let pool_id = read_u32_le(req.raw_in, 0).unwrap_or(0);
                    if let Ok(mut reg) = self.images.lock() {
                        let before = reg.images.len();
                        reg.images.retain(|img| img.video_pool_id != Some(pool_id));
                        if reg.images.len() == before {
                            IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
                        } else {
                            IpcResponse::ok()
                        }
                    } else {
                        IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                    }
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                }
            }
            961 => {
                let mut desc = [0u64; 16];
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 4 {
                    let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
                    if !self.video_decoder_initialized {
                        rc = ResultCode::KERNEL_INVALID_STATE;
                    } else if let Ok(reg) = self.images.lock()
                        && let Some(img) = reg.images.iter().find(|i| i.id == id)
                    {
                        if let Some(pool_id) = img.video_pool_id
                            && let Some(index) = img.id.checked_sub(pool_id)
                            && let Some(count) = index.checked_add(1)
                            && let Some(layout) =
                                ImageLayout::from_preference(&img.preference, count)
                        {
                            let offset = layout.image_offset(index);
                            if u32::try_from(offset.saturating_add(u64::from(layout.image_bytes)))
                                .is_ok()
                            {
                                match layout.format {
                                    viberden_video_core::layout::ImageFormat::Rgba8BlockLinear => {
                                        desc[0] = (u64::from(img.preference[2]) << 32) | 0x9;
                                        desc[1] = (u64::from(layout.image_bytes) << 32) | offset;
                                        desc[2] = u64::from(layout.row_bytes);
                                    }
                                    viberden_video_core::layout::ImageFormat::Nv12 {
                                        chroma_offset,
                                        luma_bytes,
                                        chroma_bytes,
                                    } => {
                                        desc[0] = (u64::from(img.preference[2]) << 32) | 0xa;
                                        desc[1] = (u64::from(luma_bytes) << 32) | offset;
                                        desc[2] = u64::from(layout.row_bytes);
                                        desc[3] = (u64::from(chroma_bytes) << 32)
                                            | offset.saturating_add(u64::from(chroma_offset));
                                        desc[4] = u64::from(layout.row_bytes);
                                    }
                                }
                                rc = ResultCode::SUCCESS;
                            } else {
                                rc = ResultCode::KERNEL_INVALID_SIZE;
                            }
                        } else {
                            desc[0] = (u64::from(img.preference[2]) << 32) | 0x9;
                            desc[1] = img.size << 32;
                            rc = ResultCode::SUCCESS;
                        }
                    } else {
                        rc = ResultCode::KERNEL_NOT_FOUND;
                    }
                }
                let mut raw = Vec::with_capacity(128);
                for word in desc {
                    push_u64(&mut raw, word);
                }
                tipc_err_with_raw(rc, raw)
            }
            991 => self.handle_video_image_requirements(req),
            1002 => {
                if !req.raw_in.is_empty() {
                    tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None)
                } else if !self.video_encoder_initialized {
                    tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None)
                } else {
                    tipc_result_with_interface(
                        ResultCode::SUCCESS,
                        Some(Box::new(VideoContext {
                            images: self.images.clone(),
                            nv: self.nvdrv_state.clone(),
                            encoder: req.cmd_id == 1002,
                        })),
                    )
                }
            }
            1101 | 1102 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase != BootstrapPhase::Ready {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else if req.cmd_id == 1101 {
                    self.frame_context_initialized = true;
                    IpcResponse::ok()
                } else if self.frame_context_initialized {
                    self.frame_context_ready = true;
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            1111 => {
                if req.raw_in.len() != 4
                    || !matches!(read_u32_le(req.raw_in, 0), Some(0 | 0x11E | 0x13C | 0x178))
                {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase == BootstrapPhase::Ready {
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            1121 => {
                if req.raw_in.is_empty() {
                    tipc_result_with_interface(
                        ResultCode::SUCCESS,
                        Some(Box::new(NativeSession1121)),
                    )
                } else {
                    tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None)
                }
            }
            1201..=1203 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase != BootstrapPhase::Ready {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else if req.cmd_id == 1201 {
                    self.sequence_started = true;
                    IpcResponse::ok()
                } else if req.cmd_id == 1202 && self.sequence_started {
                    self.sequence_session_returned = true;
                    IpcResponse {
                        result: ResultCode::SUCCESS,
                        raw_out: Vec::new(),
                        out_buffers_b: Vec::new(),
                        out_buffers_c: Vec::new(),
                        out_objects: vec![OutObject::Interface(Box::new(EventSupervisor::new()))],
                        always_move_handles: true,
                    }
                } else if req.cmd_id == 1203 && self.sequence_session_returned {
                    self.sequence_finished = true;
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            1291 => self.handle_required_buffer_memory(req),
            1402 => self.handle_get_nvidia_driver(req),
            1501 | 1502 => {
                if !req.raw_in.is_empty() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.phase != BootstrapPhase::Ready {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else if req.cmd_id == 1501 {
                    self.image_context_initialized = true;
                    IpcResponse::ok()
                } else if self.image_context_initialized {
                    self.image_formats_initialized = true;
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if self.syncpoint_bound
            && let Ok(mut nv) = self.nvdrv_state.lock()
        {
            nv.syncpoint_cache = None;
        }
        if let Some(ev) = self.syncpoint_request_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        if let Some(ev) = self.syncpoint_completed_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
        if self.nv_driver_opened
            && let Ok(mut nv) = self.nvdrv_state.lock()
        {
            for id in self.native_memories.drain(..) {
                let _ = nv.nvmap_mut().free_handle(id);
            }
        }
    }
}

pub(crate) fn ready_native_waits(nv: &mut NvDrvState) -> Vec<KernelObjectHandle> {
    let mut ready = Vec::new();
    let mut waits = std::mem::take(&mut nv.native_waits);
    waits.retain(|&(ev, id, value, wide)| {
        if nv
            .syncpoints()
            .read_allocated(id)
            .is_none_or(|current| is_syncpoint_wait_satisfied(current, value, wide))
        {
            ready.push(ev);
            false
        } else {
            true
        }
    });
    nv.native_waits = waits;
    nv.sync_native_waits_count();
    ready
}
/// Switch 2 TIPC `am::ISyncpointSupervisor` backed by `NvDrvState::syncpoints`.
#[derive(Debug, viberden_state::SaveState)]
pub struct SyncpointSupervisor {
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    event_count: u32,
    events: [Option<KernelObjectHandle>; MAX_SUPERVISOR_EVENTS],
}

impl SyncpointSupervisor {
    fn new(nvdrv_state: Arc<Mutex<NvDrvState>>) -> Self {
        Self {
            nvdrv_state,
            event_count: 0,
            events: [None; MAX_SUPERVISOR_EVENTS],
        }
    }

    fn cancel(&self, event: KernelObjectHandle) {
        if let Ok(mut nv) = self.nvdrv_state.lock() {
            nv.native_waits.retain(|w| w.0 != event);
            nv.sync_native_waits_count();
        }
    }
}
impl ServiceHandler for SyncpointSupervisor {
    crate::ipc::saved_service!(SyncpointSupervisor);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::ISyncpointSupervisor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SYNCPOINT_SUPERVISOR_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches the cohesive Switch 2 ISyncpointSupervisor TIPC command surface"
    )]
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if let Ok(mut nv) = self.nvdrv_state.lock() {
            let ready = ready_native_waits(&mut nv);
            drop(nv);
            for ev in ready {
                let _ = ctx.signal_event(ev);
            }
        }
        match req.cmd_id {
            1 => {
                let rc = if req.raw_in.is_empty() {
                    ResultCode::SUCCESS
                } else {
                    ResultCode::KERNEL_INVALID_COMBINATION
                };
                let max_ev = u32::try_from(MAX_SUPERVISOR_EVENTS).unwrap_or(63);
                tipc_err_with_raw(rc, max_ev.to_le_bytes().to_vec())
            }
            21 => {
                let Some(count) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                };
                let max_ev = u32::try_from(MAX_SUPERVISOR_EVENTS).unwrap_or(63);
                if req.raw_in.len() != 4 || count > max_ev {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let start = usize::try_from(count).unwrap_or(MAX_SUPERVISOR_EVENTS);
                for slot in start..MAX_SUPERVISOR_EVENTS {
                    if let Some(ev) = self.events.get(slot).copied().flatten() {
                        self.cancel(ev);
                    }
                    if let Some(ev) = self.events.get(slot).copied().flatten() {
                        let _ = ctx.clear_event(ev);
                    }
                }
                self.event_count = count;
                IpcResponse::ok()
            }
            22 => {
                if req.raw_in.len() != 4 {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                let slot = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                if slot >= self.event_count {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_INVALID_ARGUMENT, None);
                }
                let Ok(idx) = usize::try_from(slot) else {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_INVALID_ARGUMENT, None);
                };
                let Some(ev_slot) = self.events.get_mut(idx) else {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_INVALID_ARGUMENT, None);
                };
                let ev = if let Some(existing) = *ev_slot {
                    existing
                } else {
                    match ctx.create_owned_event(false) {
                        Ok(h) => {
                            *ev_slot = Some(h);
                            h
                        }
                        Err(_) => {
                            return tipc_result_with_move_handle(
                                ResultCode::KERNEL_OUT_OF_RESOURCE,
                                None,
                            );
                        }
                    }
                };
                tipc_result_with_move_handle(ResultCode::SUCCESS, Some(ev))
            }
            103 => {
                let mut value = 0u64;
                let rc = if req.raw_in.len() == 4 {
                    let id = !read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                    if let Ok(nv) = self.nvdrv_state.lock() {
                        if let Some(cur) = nv.syncpoints().read_allocated(id) {
                            value = u64::from(cur);
                            ResultCode::SUCCESS
                        } else {
                            ResultCode::KERNEL_NOT_FOUND
                        }
                    } else {
                        ResultCode::KERNEL_INVALID_STATE
                    }
                } else {
                    ResultCode::KERNEL_INVALID_COMBINATION
                };
                let mut raw = Vec::with_capacity(12);
                push_u64(&mut raw, value);
                push_u32(&mut raw, 0);
                tipc_err_with_raw(rc, raw)
            }
            201 => {
                if req.raw_in.len() != 20 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let (Some(slot), Some(inv_id), Some(threshold), Some(wide_raw)) = (
                    read_u32_le(req.raw_in, 0),
                    read_u32_le(req.raw_in, 4),
                    read_u64_le(req.raw_in, 8),
                    read_u32_le(req.raw_in, 16),
                ) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                };
                if (wide_raw & 0xFF) > 1 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let wide = (wide_raw & 0xFF) != 0;
                if slot >= self.event_count {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                let id = !inv_id;
                let current = self
                    .nvdrv_state
                    .lock()
                    .ok()
                    .and_then(|nv| nv.syncpoints().read_allocated(id));
                let Some(cur) = current else {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                };
                if wide && threshold > u64::from(u32::MAX) {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
                }
                let Ok(idx) = usize::try_from(slot) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                };
                let Some(ev_slot) = self.events.get_mut(idx) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                };
                let ev = if let Some(existing) = *ev_slot {
                    existing
                } else {
                    match ctx.create_owned_event(false) {
                        Ok(h) => {
                            *ev_slot = Some(h);
                            h
                        }
                        Err(_) => return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE),
                    }
                };
                self.cancel(ev);
                if let Err(rc) = ctx.clear_event(ev) {
                    return IpcResponse::err(rc);
                }
                if is_syncpoint_wait_satisfied(cur, threshold, wide) {
                    return IpcResponse::err(
                        ctx.signal_event(ev).err().unwrap_or(ResultCode::SUCCESS),
                    );
                }
                let Ok(mut nv) = self.nvdrv_state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                nv.native_waits.push((ev, id, threshold, wide));
                nv.sync_native_waits_count();
                IpcResponse::ok()
            }
            202 => {
                if req.raw_in.len() != 4 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let slot = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                if slot >= self.event_count {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
                }
                if let Ok(idx) = usize::try_from(slot) {
                    if let Some(ev) = self.events.get(idx).copied().flatten() {
                        self.cancel(ev);
                    }
                    if let Some(ev) = self.events.get(idx).copied().flatten() {
                        let _ = ctx.signal_event(ev);
                    }
                }
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        for ev in self.events.iter().flatten() {
            self.cancel(*ev);
        }
        for slot in &mut self.events {
            if let Some(ev) = slot.take() {
                let _ = ctx.release_service_ref(ev);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct QueuedVi2Slot {
    fence: Option<(u32, u32)>,
    /// Earliest guest tick at which this buffer leaves the display (after its `swap_interval`
    /// completes) and may be retired back to the client.
    release_tick: u64,
    /// Global [`ViState`] frame number that must complete host presentation before this slot is
    /// returned to the guest (`docs/architecture.md` §5.2 `PresentQueue` backpressure).
    frame_number: u64,
}

#[derive(Debug, Clone, viberden_state::SaveState)]
struct Vi2ClientState {
    token: u64,
    slots_mask: u32,
    display: Option<u64>,
    layer: Option<u64>,
    available: u64,
    retire_notification: u32,
    available_notification: u32,
    output_encoding: u64,
    output_levels: [f32; 3],
    output_levels_set: bool,
    queued: [Option<QueuedVi2Slot>; MAX_VI2_BUFFER_SLOTS],
    next_display_tick: u64,
    player_display: Option<usize>,
}

impl Default for Vi2ClientState {
    fn default() -> Self {
        Self {
            token: 0,
            slots_mask: 0,
            display: None,
            layer: None,
            available: 0x7FFF,
            retire_notification: 0,
            available_notification: 0,
            output_encoding: 0x14,
            output_levels: [0.0; 3],
            output_levels_set: false,
            queued: [None; MAX_VI2_BUFFER_SLOTS],
            next_display_tick: 0,
            player_display: None,
        }
    }
}

impl Vi2ClientState {
    fn outstanding_presents(&self) -> u32 {
        let count = self.queued.iter().filter(|q| q.is_some()).count();
        u32::try_from(count).unwrap_or(u32::MAX)
    }

    fn reported_availability(&self) -> u64 {
        let outstanding = self.outstanding_presents();
        let mut mask = self.available;
        let mut reported = 0u64;
        let mut i = outstanding;
        while i < VI2_MAX_OUTSTANDING_PRESENTS && mask != 0 {
            let lowest = 1u64 << mask.trailing_zeros();
            reported |= lowest;
            mask &= mask.wrapping_sub(1);
            i = i.saturating_add(1);
        }
        reported
    }
}

#[derive(Debug, viberden_state::SaveState)]
struct Vi2SharedState {
    client_states: Vec<Vi2ClientState>,
    notifications: [u32; 32],
    notification_event: Option<KernelObjectHandle>,
    async_present_active: Arc<AtomicBool>,
    present_completed_frame: Arc<AtomicU64>,
    slot_diag: Arc<super::vi::Vi2SlotDiagAtomics>,
}

impl Vi2SharedState {
    fn new(
        async_present_active: Arc<AtomicBool>,
        present_completed_frame: Arc<AtomicU64>,
        slot_diag: Arc<super::vi::Vi2SlotDiagAtomics>,
    ) -> Self {
        Self {
            client_states: vec![Vi2ClientState::default(); MAX_VI2_CLIENT_STATES],
            notifications: [0; 32],
            notification_event: None,
            async_present_active,
            present_completed_frame,
            slot_diag,
        }
    }

    fn is_frame_present_complete(&self, frame_number: u64) -> bool {
        frame_number == 0
            || !self.async_present_active.load(Ordering::Acquire)
            || self.present_completed_frame.load(Ordering::Acquire) >= frame_number
    }

    fn set_notification_bit_raw(&mut self, bit: u32) -> Option<KernelObjectHandle> {
        let word_idx = usize::try_from(bit / 32).unwrap_or(usize::MAX);
        let shift = bit % 32;
        if let Some(word) = self.notifications.get_mut(word_idx) {
            *word |= 1u32 << shift;
            return self.notification_event;
        }
        None
    }

    fn next_release_tick(&self, now_tick: u64) -> Option<u64> {
        let mut earliest: Option<u64> = None;
        for state in &self.client_states {
            if state.token == 0 {
                continue;
            }
            for queued in state.queued.iter().flatten() {
                if queued.release_tick > now_tick {
                    earliest = Some(
                        earliest.map_or(queued.release_tick, |cur| cur.min(queued.release_tick)),
                    );
                }
            }
        }
        earliest
    }

    fn next_ready_waited_release_tick(
        &self,
        now_tick: u64,
        kernel: &KernelState,
        nvdrv_state: &Arc<Mutex<NvDrvState>>,
    ) -> Option<u64> {
        let ev = self.notification_event?;
        if !kernel.event_has_waiter(ev) {
            return None;
        }
        let nv_guard = nvdrv_state.lock().ok();
        let mut earliest: Option<u64> = None;
        for state in &self.client_states {
            if state.token == 0 {
                continue;
            }
            for queued in state.queued.iter().flatten() {
                if queued.release_tick <= now_tick {
                    continue;
                }
                let complete = match queued.fence {
                    None => true,
                    Some((sp_id, sp_val)) => nv_guard
                        .as_ref()
                        .and_then(|nv| nv.syncpoints().read_allocated(sp_id))
                        .is_some_and(|cur| {
                            is_syncpoint_wait_satisfied(cur, u64::from(sp_val), false)
                        }),
                };
                if complete && self.is_frame_present_complete(queued.frame_number) {
                    earliest = Some(
                        earliest.map_or(queued.release_tick, |cur| cur.min(queued.release_tick)),
                    );
                }
            }
        }
        earliest
    }

    /// Retires queued slots whose `release_tick <= now_tick` and GPU fence is satisfied, setting
    /// the client's `available_notification` bit and returning the notification event handle to
    /// signal if any slot retired.
    fn refresh_released_buffers_at(
        &mut self,
        now_tick: u64,
        nvdrv_state: &Arc<Mutex<NvDrvState>>,
        waiter_sleeping: bool,
    ) -> Option<KernelObjectHandle> {
        let async_present_active = self.async_present_active.load(Ordering::Acquire);
        let present_completed_frame = if async_present_active {
            self.present_completed_frame.load(Ordering::Acquire)
        } else {
            u64::MAX
        };
        let mut notify_bits = Vec::new();
        for state in &mut self.client_states {
            if state.token == 0 {
                continue;
            }
            let mut queued_before = 0usize;
            let mut latest_frame = 0u64;
            for q in state.queued.iter().flatten() {
                queued_before = queued_before.saturating_add(1);
                latest_frame = latest_frame.max(q.frame_number);
            }
            let mut changed = false;
            for (slot, entry) in state.queued.iter_mut().enumerate() {
                let Some(queued) = *entry else {
                    continue;
                };
                if now_tick < queued.release_tick {
                    continue;
                }
                let complete = match queued.fence {
                    None => true,
                    Some((sp_id, sp_val)) => nvdrv_state
                        .lock()
                        .ok()
                        .and_then(|nv| nv.syncpoints().read_allocated(sp_id))
                        .is_some_and(|cur| {
                            is_syncpoint_wait_satisfied(cur, u64::from(sp_val), false)
                        }),
                };
                if !complete
                    || (async_present_active
                        && queued.frame_number > 0
                        && present_completed_frame < queued.frame_number)
                {
                    continue;
                }
                let lag = latest_frame.saturating_sub(queued.frame_number);
                self.slot_diag
                    .record_release(queued_before, lag, waiter_sleeping);
                *entry = None;
                state.available |= 1u64 << slot;
                changed = true;
            }
            if changed {
                notify_bits.push(state.available_notification);
            }
        }
        let mut signal_ev = None;
        for bit in notify_bits {
            if let Some(ev) = self.set_notification_bit_raw(bit) {
                signal_ev = Some(ev);
            }
        }
        signal_ev
    }
}

struct Vi2PeriodicReleaseHook {
    shared: Weak<Mutex<Vi2SharedState>>,
    nvdrv_state: Arc<Mutex<NvDrvState>>,
}

impl ViPeriodicHook for Vi2PeriodicReleaseHook {
    fn next_release_tick(&self, now_tick: u64) -> Option<u64> {
        let shared = self.shared.upgrade()?;
        let guard = shared.lock().ok()?;
        guard.next_release_tick(now_tick)
    }

    fn next_ready_waited_release_tick(&self, now_tick: u64, kernel: &KernelState) -> Option<u64> {
        let shared = self.shared.upgrade()?;
        let guard = shared.lock().ok()?;
        guard.next_ready_waited_release_tick(now_tick, kernel, &self.nvdrv_state)
    }

    fn advance_releases(&self, now_tick: u64, kernel: &mut KernelState) -> bool {
        let Some(shared) = self.shared.upgrade() else {
            return false;
        };
        let signal_ev = shared.lock().ok().and_then(|mut g| {
            let waiter_sleeping = g
                .notification_event
                .is_some_and(|ev| kernel.event_has_waiter(ev));
            g.refresh_released_buffers_at(now_tick, &self.nvdrv_state, waiter_sleeping)
        });
        if let Some(ev) = signal_ev {
            let _ = kernel.signal_event_object(ev);
        }
        true
    }
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct Vi2DisplayMonitor {
    display: u64,
    kind: u32,
}

/// Switch 2 TIPC `am::IVi2Session` bridging Switch 2 native display/present/VSync into [`ViState`].
#[derive(Debug, viberden_state::SaveState)]
pub struct Vi2Session {
    aruid: u64,
    applet_state: Arc<Mutex<AppletState>>,
    vi_state: Arc<Mutex<ViState>>,
    nvdrv_state: Arc<Mutex<NvDrvState>>,
    images: Arc<Mutex<NativeImageRegistry>>,
    shared: Arc<Mutex<Vi2SharedState>>,
    client_slots: u32,
    default_display: Option<u64>,
    display_references: u32,
    display_notification: u32,
    player_display_references: [u32; 3],
    player_display_notifications: [u32; 3],
    request_group_events: [Option<KernelObjectHandle>; MAX_VI2_REQUEST_GROUPS],
    request_group_monitors: [Option<Vi2DisplayMonitor>; MAX_VI2_REQUEST_GROUPS],
    request_groups_initialized: bool,
    request_group_limit: u32,
    default_endpoint: Option<u64>,
    recorded_ticks: [Option<u64>; 15],
}

impl Vi2Session {
    fn new(
        aruid: u64,
        applet_state: Arc<Mutex<AppletState>>,
        vi_state: Arc<Mutex<ViState>>,
        nvdrv_state: Arc<Mutex<NvDrvState>>,
        images: Arc<Mutex<NativeImageRegistry>>,
    ) -> Self {
        let (async_present_active, present_completed_frame, slot_diag) =
            vi_state.lock().map_or_else(
                |_| {
                    (
                        Arc::new(AtomicBool::new(false)),
                        Arc::new(AtomicU64::new(0)),
                        Arc::new(super::vi::Vi2SlotDiagAtomics::default()),
                    )
                },
                |vi| {
                    let (active, completed) = vi.present_completion_handles();
                    (active, completed, vi.vi2_slot_diag_handle())
                },
            );
        let shared = Arc::new(Mutex::new(Vi2SharedState::new(
            async_present_active,
            present_completed_frame,
            slot_diag,
        )));
        let session = Self {
            aruid,
            applet_state,
            vi_state,
            nvdrv_state,
            images,
            shared,
            client_slots: 0,
            default_display: None,
            display_references: 0,
            display_notification: 0,
            player_display_references: [0; 3],
            player_display_notifications: [0; 3],
            request_group_events: [None; MAX_VI2_REQUEST_GROUPS],
            request_group_monitors: [None; MAX_VI2_REQUEST_GROUPS],
            request_groups_initialized: false,
            request_group_limit: 0,
            default_endpoint: None,
            recorded_ticks: [None; 15],
        };
        session.release_with_the_display();
        session
    }

    /// Lets the display give the buffers of this session back as it leaves them.
    fn release_with_the_display(&self) {
        if let Ok(mut vi) = self.vi_state.lock() {
            vi.register_periodic_hook(Arc::new(Vi2PeriodicReleaseHook {
                shared: Arc::downgrade(&self.shared),
                nvdrv_state: Arc::clone(&self.nvdrv_state),
            }));
        }
    }

    fn set_notification_bit(&mut self, ctx: &mut IpcContext<'_>, bit: u32) {
        let ev = self
            .shared
            .lock()
            .ok()
            .and_then(|mut s| s.set_notification_bit_raw(bit));
        if let Some(ev) = ev {
            let _ = ctx.signal_event(ev);
        }
    }

    fn refresh_released_buffers(&mut self, ctx: &mut IpcContext<'_>) {
        let now_tick = ctx.system_tick();
        let ev =
            self.shared.lock().ok().and_then(|mut s| {
                s.refresh_released_buffers_at(now_tick, &self.nvdrv_state, false)
            });
        if let Some(ev) = ev {
            let _ = ctx.signal_event(ev);
        }
    }

    fn handle_open_display(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        if req.raw_in.len() != 12 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
        let flags = read_u32_le(req.raw_in, 8).unwrap_or(0);
        if let Some(player) = player_display_index(name) {
            let max_bits = 32u32.saturating_mul(32);
            if flags >= max_bits {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
            }
            if self
                .player_display_references
                .get(player)
                .copied()
                .unwrap_or(u32::MAX)
                >= 1024
            {
                return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
            }
            if let Some(n) = self.player_display_notifications.get_mut(player) {
                *n = flags;
            }
            if let Some(r) = self.player_display_references.get_mut(player) {
                *r = r.saturating_add(1);
            }
            return IpcResponse::ok();
        }
        if name != DEFAULT_DISPLAY_NAME_U64 {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        }
        if flags != 1 {
            return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        }
        if self.display_references >= 1024 {
            return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }
        if self.default_display.is_none() {
            let Ok(mut vi) = self.vi_state.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            match vi.open_display("Default") {
                Ok(id) => self.default_display = Some(id),
                Err(rc) => return IpcResponse::err(rc),
            }
        }
        self.display_notification = flags;
        self.display_references = self.display_references.saturating_add(1);
        IpcResponse::ok()
    }

    fn handle_close_display(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if req.raw_in.len() != 8 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
        if let Some(player) = player_display_index(name) {
            let refs = self
                .player_display_references
                .get(player)
                .copied()
                .unwrap_or(0);
            if refs == 0 {
                return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
            }
            if let Some(r) = self.player_display_references.get_mut(player) {
                *r = r.saturating_sub(1);
            }
            if refs == 1 {
                let notif = self
                    .player_display_notifications
                    .get(player)
                    .copied()
                    .unwrap_or(0);
                self.set_notification_bit(ctx, notif);
            }
            return IpcResponse::ok();
        }
        if name != DEFAULT_DISPLAY_NAME_U64 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let Some(disp_id) = self.default_display else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        if self.display_references == 0 {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        }
        if self.display_references == 1 {
            if let Ok(mut vi) = self.vi_state.lock()
                && let Err(rc) = vi.close_display(disp_id)
            {
                return IpcResponse::err(rc);
            }
            self.default_display = None;
        }
        self.display_references = self.display_references.saturating_sub(1);
        if self.display_references == 0 {
            let notif = self.display_notification;
            self.set_notification_bit(ctx, notif);
        }
        IpcResponse::ok()
    }

    fn handle_get_recorded_timestamps(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(recorder) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        };
        let checkpoints = read_u64_le(req.raw_in, 4).unwrap_or(0) & 0x1F;
        let max_count = read_u64_le(req.raw_in, 12).unwrap_or(0);
        let tick = usize::try_from(recorder)
            .ok()
            .and_then(|i| self.recorded_ticks.get(i).copied().flatten());
        let Some(recorded_tick) = tick else {
            let mut raw = Vec::with_capacity(12);
            push_u32(&mut raw, 0);
            push_u32(&mut raw, 0);
            push_u32(&mut raw, 1);
            return IpcResponse::ok_raw(raw);
        };
        let count_u64 = u64::from(checkpoints.count_ones()).min(max_count);
        let max_buf = req.buffer_b_lens.first().copied().unwrap_or(0);
        let byte_count = usize::try_from(count_u64)
            .unwrap_or(0)
            .saturating_mul(8)
            .min(max_buf);
        let mut buf = Vec::with_capacity(byte_count);
        let full_entries = byte_count / 8;
        for _ in 0..full_entries {
            buf.extend_from_slice(&recorded_tick.to_le_bytes());
        }
        let rem = byte_count % 8;
        if rem > 0 {
            let bytes = recorded_tick.to_le_bytes();
            buf.extend_from_slice(bytes.get(..rem).unwrap_or(&[]));
        }
        let mut raw = Vec::with_capacity(12);
        push_u32(&mut raw, u32::try_from(byte_count).unwrap_or(u32::MAX));
        push_u32(&mut raw, 0);
        push_u32(&mut raw, 0);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: raw,
            out_buffers_b: if buf.is_empty() {
                Vec::new()
            } else {
                vec![(0, buf)]
            },
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_present_client_buffer(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        self.refresh_released_buffers(ctx);
        let mut available = 0u64;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 96 {
            let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
            let slot = usize::from(*req.raw_in.get(8).unwrap_or(&255));
            let image_id = read_u32_le(req.raw_in, 12).unwrap_or(0);
            let offset = read_u32_le(req.raw_in, 16).unwrap_or(0);
            let dims = read_u32_le(req.raw_in, 20).unwrap_or(0);
            let layout = read_u32_le(req.raw_in, 24).unwrap_or(0);
            // Word 12 of the TIPC packet (`raw_in[40..44]`) is `(swap_interval << 16) | refresh_rate`
            // (e.g. `0x1003c` for 60 Hz, `0x2003c` for 30 Hz).
            let word12 = read_u32_le(req.raw_in, 40).unwrap_or(0);
            let swap_interval = u64::from((word12 >> 16).clamp(1, 4));
            let raw_hz = word12 & 0xFFFF;
            let refresh_hz = u64::from(if raw_hz == 0 {
                60
            } else {
                raw_hz.clamp(30, 120)
            });
            let recorder = read_u32_le(req.raw_in, 64).unwrap_or(0) & 0xF;
            let inv_fence_id = read_u32_le(req.raw_in, 80).unwrap_or(0);
            let fence_hi_zero = read_u32_le(req.raw_in, 84).unwrap_or(0);
            let fence_value = read_u32_le(req.raw_in, 88).unwrap_or(0);
            let fence_tail_zero = read_u32_le(req.raw_in, 92).unwrap_or(0);
            let fence_id = !inv_fence_id;

            let state_idx = if token != 0 {
                self.shared
                    .lock()
                    .ok()
                    .and_then(|s| s.client_states.iter().position(|st| st.token == token))
            } else {
                None
            };
            if let Some(idx) = state_idx {
                rc = self.queue_native_image(
                    ctx,
                    idx,
                    slot,
                    image_id,
                    offset,
                    dims,
                    layout,
                    swap_interval,
                    refresh_hz,
                    recorder,
                    fence_id,
                    fence_hi_zero,
                    fence_value,
                    fence_tail_zero,
                );
                available = self
                    .shared
                    .lock()
                    .ok()
                    .and_then(|s| {
                        s.client_states
                            .get(idx)
                            .map(Vi2ClientState::reported_availability)
                    })
                    .unwrap_or(0);
            } else {
                rc = ResultCode::KERNEL_NOT_FOUND;
            }
        }
        let mut raw = Vec::with_capacity(24);
        push_u64(&mut raw, available);
        for _ in 0..4 {
            push_u32(&mut raw, 0);
        }
        tipc_err_with_raw(rc, raw)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "unpacks validated IVi2Session::PresentClientBuffer packet fields"
    )]
    fn queue_native_image(
        &mut self,
        ctx: &IpcContext<'_>,
        state_idx: usize,
        slot: usize,
        image_id: u32,
        offset: u32,
        dims: u32,
        layout: u32,
        swap_interval: u64,
        refresh_hz: u64,
        recorder: u32,
        fence_id: u32,
        fence_hi_zero: u32,
        fence_value: u32,
        fence_tail_zero: u32,
    ) -> ResultCode {
        let output_encoding = {
            let Ok(shared) = self.shared.lock() else {
                return ResultCode::KERNEL_INVALID_STATE;
            };
            let Some(state) = shared.client_states.get(state_idx) else {
                return ResultCode::KERNEL_NOT_FOUND;
            };
            if state.player_display.is_some() {
                return ResultCode::KERNEL_NOT_IMPLEMENTED;
            }
            if state.layer.is_none()
                || state.display.is_none()
                || slot >= MAX_VI2_BUFFER_SLOTS
                || state.queued.get(slot).is_none_or(Option::is_some)
            {
                return ResultCode::KERNEL_INVALID_STATE;
            }
            state.output_encoding
        };
        let (img_pref, img_mem_id, backing_opt) = {
            let Ok(reg) = self.images.lock() else {
                return ResultCode::KERNEL_INVALID_STATE;
            };
            let Some(img) = reg
                .images
                .iter()
                .find(|i| i.id == image_id && i.window_pool)
            else {
                return ResultCode::KERNEL_NOT_FOUND;
            };
            let backing = reg
                .backings
                .iter()
                .find(|b| b.memory_id == img.memory_id)
                .copied();
            (img.preference, img.memory_id, backing)
        };

        let present_width = (dims & 0xFFFF).saturating_add(1);
        let present_height = (dims >> 16).saturating_add(1);
        let image_width = (img_pref[2] & 0xFFFF).saturating_add(1);
        let image_height = (img_pref[2] >> 16).saturating_add(1);
        if offset != 0
            || present_width > image_width
            || present_height > image_height
            || layout != 3
            || img_pref[4] != 7
            || (img_pref[6] != 1 && img_pref[6] != 4)
            || output_encoding != 0x14
        {
            return ResultCode::KERNEL_NOT_IMPLEMENTED;
        }
        let fence_valid = if fence_id == u32::MAX {
            true
        } else {
            self.nvdrv_state
                .lock()
                .is_ok_and(|nv| nv.syncpoints().read_allocated(fence_id).is_some())
        };
        if fence_hi_zero != 0 || fence_tail_zero != 0 || !fence_valid {
            return ResultCode::KERNEL_INVALID_COMBINATION;
        }
        let (buffer_handle, buffer_offset) = match backing_opt {
            Some(b) => {
                let Ok(off32) = u32::try_from(b.offset) else {
                    return ResultCode::KERNEL_INVALID_SIZE;
                };
                (b.parent_id, off32)
            }
            None => (img_mem_id, 0),
        };
        let pixel_format = if img_pref[6] == 4 {
            PIXEL_FORMAT_RGBA1010102
        } else {
            PIXEL_FORMAT_RGBA8888
        };
        let fence_opt = (fence_id != u32::MAX).then_some((fence_id, fence_value));
        let info = PresentedFrameInfo {
            frame_number: 0,
            width: image_width,
            height: image_height,
            stride: img_pref[5].saturating_mul(16),
            format: pixel_format,
            external_format: pixel_format,
            buffer_handle,
            offset: buffer_offset,
            transform: 0,
            crop: [
                0,
                0,
                i32::try_from(present_width).unwrap_or(i32::MAX),
                i32::try_from(present_height).unwrap_or(i32::MAX),
            ],
            fences: [fence_opt, None, None, None],
            swap_interval: u32::try_from(swap_interval).unwrap_or(1),
            refresh_hz: u32::try_from(refresh_hz).unwrap_or(60),
        };
        let frame_number = if let Ok(mut vi) = self.vi_state.lock() {
            vi.present_native_frame(info)
        } else {
            0
        };
        let now_tick = ctx.system_tick();
        let vsync_ticks = u64::from(ctx.cntfrq_hz())
            .checked_div(refresh_hz)
            .unwrap_or(VSYNC_INTERVAL_TICKS)
            .max(1);
        if let Ok(mut shared) = self.shared.lock()
            && let Some(state_mut) = shared.client_states.get_mut(state_idx)
        {
            // Pace buffer retirement on display refresh boundaries (using platform CNTFRQ_EL0:
            // 31.25 MHz on Switch 2 -> 520,833 ticks/60Hz) scaled by `swap_interval`.
            let display_tick = now_tick
                .next_multiple_of(vsync_ticks)
                .max(state_mut.next_display_tick);
            let release_tick =
                display_tick.saturating_add(swap_interval.saturating_mul(vsync_ticks));
            state_mut.next_display_tick = release_tick;
            if let Some(qslot) = state_mut.queued.get_mut(slot) {
                *qslot = Some(QueuedVi2Slot {
                    fence: fence_opt,
                    release_tick,
                    frame_number,
                });
            }
            state_mut.available &= !(1u64 << slot);
            let queued_count = state_mut
                .queued
                .iter()
                .filter(|entry| entry.is_some())
                .count() as u64;
            shared.slot_diag.record_slot(slot);
            shared.slot_diag.record_queued_count(queued_count);
        }
        if recorder != 0
            && let Some(rec_idx) = usize::try_from(recorder.saturating_sub(1)).ok()
            && let Some(rec_slot) = self.recorded_ticks.get_mut(rec_idx)
        {
            *rec_slot = Some(ctx.system_tick());
        }
        ResultCode::SUCCESS
    }
}

impl ServiceHandler for Vi2Session {
    crate::ipc::saved_service!(Vi2Session);

    fn state_loaded(&mut self) {
        self.release_with_the_display();
    }

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::IVi2Session"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        VI2_SESSION_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches the cohesive Switch 2 IVi2Session TIPC command surface"
    )]
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 | 3 | 5 => {
                let rc = if req.raw_in.is_empty() {
                    ResultCode::SUCCESS
                } else {
                    ResultCode::KERNEL_INVALID_COMBINATION
                };
                let limit = if req.cmd_id == 5 { 7u32 } else { 0u32 };
                tipc_err_with_raw(rc, limit.to_le_bytes().to_vec())
            }
            11 => {
                if req.raw_in.len() != 4 || read_u32_le(req.raw_in, 0) != Some(0) {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                let Ok(mut shared) = self.shared.lock() else {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_INVALID_STATE, None);
                };
                let signaled = shared.notifications.iter().any(|&w| w != 0);
                let ev = if let Some(existing) = shared.notification_event {
                    existing
                } else {
                    match ctx.create_owned_event(signaled) {
                        Ok(h) => {
                            shared.notification_event = Some(h);
                            h
                        }
                        Err(_) => {
                            return tipc_result_with_move_handle(
                                ResultCode::KERNEL_OUT_OF_RESOURCE,
                                None,
                            );
                        }
                    }
                };
                drop(shared);
                if signaled {
                    let _ = ctx.signal_event(ev);
                }
                tipc_result_with_move_handle(ResultCode::SUCCESS, Some(ev))
            }
            13 => {
                if req.raw_in.len() == 4 && read_u32_le(req.raw_in, 0) == Some(0) {
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                }
            }
            21 => {
                self.refresh_released_buffers(ctx);
                let Ok(mut shared) = self.shared.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if shared.client_states.iter().any(|s| {
                    s.token != 0 && s.available == 0 && s.queued.iter().any(Option::is_some)
                }) {
                    shared.slot_diag.record_poll_zero_avail();
                }
                let needed = shared.notifications.len().saturating_mul(4);
                let out_cap = req.buffer_b_lens.first().copied().unwrap_or(0);
                if out_cap < needed {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
                }
                let mut bytes = Vec::with_capacity(needed);
                for &w in &shared.notifications {
                    bytes.extend_from_slice(&w.to_le_bytes());
                }
                shared.notifications.fill(0);
                let ev = shared.notification_event;
                drop(shared);
                if let Some(ev) = ev {
                    let _ = ctx.clear_event(ev);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: vec![(0, bytes)],
                    out_buffers_c: Vec::new(),
                    out_objects: Vec::new(),
                    always_move_handles: false,
                }
            }
            31 => {
                if req.raw_in.len() != 4 {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                let group = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                let Ok(idx) = usize::try_from(group) else {
                    return tipc_result_with_move_handle(VI_ERR_INVALID_ARG, None);
                };
                let Some(slot) = self.request_group_events.get_mut(idx) else {
                    return tipc_result_with_move_handle(VI_ERR_INVALID_ARG, None);
                };
                if slot.is_some() {
                    return tipc_result_with_move_handle(VI_ERR_INVALID_STATE, None);
                }
                match ctx.create_owned_event(false) {
                    Ok(h) => {
                        *slot = Some(h);
                        tipc_result_with_move_handle(ResultCode::SUCCESS, Some(h))
                    }
                    Err(_) => {
                        tipc_result_with_move_handle(ResultCode::KERNEL_OUT_OF_RESOURCE, None)
                    }
                }
            }
            32 => {
                if req.copy_handles.len() != 1 || req.raw_in.len() != 4 {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                let group = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                let Some(ResolvedHandle::Object(copied_obj)) = req.copy_handles.first().copied()
                else {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_INVALID_HANDLE, None);
                };
                let Ok(idx) = usize::try_from(group) else {
                    return tipc_result_with_move_handle(VI_ERR_INVALID_ARG, None);
                };
                let Some(slot) = self.request_group_events.get(idx).copied() else {
                    return tipc_result_with_move_handle(VI_ERR_INVALID_ARG, None);
                };
                let Some(ev) = slot else {
                    return tipc_result_with_move_handle(VI_ERR_NOT_FOUND, None);
                };
                if copied_obj != ev {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_INVALID_HANDLE, None);
                }
                tipc_result_with_move_handle(ResultCode::SUCCESS, Some(ev))
            }
            51 => {
                if req.raw_in.len() != 4 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let limit = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                if limit >= u32::try_from(MAX_VI2_REQUEST_GROUPS).unwrap_or(8) {
                    IpcResponse::err(VI_ERR_INVALID_ARG)
                } else if self.request_groups_initialized {
                    IpcResponse::err(VI_ERR_INVALID_STATE)
                } else {
                    self.request_group_limit = limit;
                    self.request_groups_initialized = true;
                    IpcResponse::ok()
                }
            }
            53 => self.handle_get_recorded_timestamps(req),
            101 => self.handle_open_display(req),
            102 => self.handle_close_display(ctx, req),
            103 => {
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 8 {
                    let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    rc = if name == 0 {
                        VI_ERR_INVALID_ARG
                    } else if is_known_vi2_display_name(name) {
                        ResultCode::SUCCESS
                    } else {
                        VI_ERR_NOT_FOUND
                    };
                }
                let mut raw = Vec::with_capacity(8);
                push_u32(&mut raw, if rc.is_success() { 60 } else { 0 });
                push_u32(&mut raw, 0);
                tipc_err_with_raw(rc, raw)
            }
            104 => {
                let mut format = 0u64;
                let mut peak = 0u32;
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 8 {
                    let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    if name == DEFAULT_DISPLAY_NAME_U64 && self.default_display.is_some() {
                        format = 1;
                        peak = SDR_PEAK_LUMINANCE_NITS;
                        rc = ResultCode::SUCCESS;
                    } else {
                        rc = VI_ERR_NOT_FOUND;
                    }
                }
                let mut raw = Vec::with_capacity(12);
                push_u64(&mut raw, format);
                push_u32(&mut raw, peak);
                tipc_err_with_raw(rc, raw)
            }
            105 | 354 => {
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 8 {
                    let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    rc = if name == 0 {
                        VI_ERR_INVALID_ARG
                    } else if is_known_vi2_display_name(name) {
                        ResultCode::SUCCESS
                    } else {
                        VI_ERR_NOT_FOUND
                    };
                }
                if req.cmd_id == 105 {
                    tipc_err_with_raw(rc, HDR_PAPER_WHITE_NITS.to_le_bytes().to_vec())
                } else {
                    tipc_err_with_raw(rc, 1u64.to_le_bytes().to_vec())
                }
            }
            106 => {
                let mut resolution = 0u64;
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 8 {
                    let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    if name == DEFAULT_DISPLAY_NAME_U64 && self.default_display.is_some() {
                        let is_docked = self
                            .applet_state
                            .lock()
                            .is_ok_and(|a| a.operation_mode == OperationMode::Docked);
                        // Switch 2 mode 4 = 2560x1440 (docked), mode 2 = 1920x1080 (handheld).
                        resolution = if is_docked { 4 } else { 2 };
                        rc = ResultCode::SUCCESS;
                    } else {
                        rc = VI_ERR_NOT_FOUND;
                    }
                }
                tipc_err_with_raw(rc, resolution.to_le_bytes().to_vec())
            }
            107 => {
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 8 {
                    let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    rc = if name == 0 {
                        VI_ERR_INVALID_ARG
                    } else if is_known_vi2_display_name(name) {
                        ResultCode::SUCCESS
                    } else {
                        VI_ERR_NOT_FOUND
                    };
                }
                let ok_val = u64::from(rc.is_success());
                let mut raw = Vec::with_capacity(24);
                push_u64(&mut raw, ok_val);
                push_u64(&mut raw, ok_val);
                push_u64(&mut raw, 0);
                tipc_err_with_raw(rc, raw)
            }
            111 => {
                if req.raw_in.len() != 24 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let display_name = read_u64_le(req.raw_in, 8).unwrap_or(0);
                let token = read_u64_le(req.raw_in, 16).unwrap_or(0);
                let matched = token != 0
                    && name == DEFAULT_DISPLAY_NAME_U64
                    && display_name == name
                    && self.shared.lock().is_ok_and(|shared| {
                        shared.client_states.iter().any(|s| {
                            s.token == token
                                && s.display.is_some()
                                && s.display == self.default_display
                        })
                    });
                if !matched {
                    IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
                } else if self.default_endpoint.is_some() {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                } else {
                    self.default_endpoint = Some(token);
                    IpcResponse::ok()
                }
            }
            112 => {
                if req.raw_in.len() != 16 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let display_name = read_u64_le(req.raw_in, 8).unwrap_or(0);
                if name != DEFAULT_DISPLAY_NAME_U64 || display_name != name {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                } else if self.default_endpoint.take().is_some() {
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
                }
            }
            201 => {
                if req.raw_in.len() != 16 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let first = read_u32_le(req.raw_in, 8).unwrap_or(u32::MAX);
                let second = read_u32_le(req.raw_in, 12).unwrap_or(u32::MAX);
                if token == 0 || first >= 32 || second >= 32 || first == second {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let slots_mask = (1u32 << first) | (1u32 << second);
                let Ok(mut shared) = self.shared.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if shared.client_states.iter().any(|s| s.token == token)
                    || (self.client_slots & slots_mask) != 0
                {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                }
                let Some(free) = shared.client_states.iter_mut().find(|s| s.token == 0) else {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_RESOURCE);
                };
                *free = Vi2ClientState {
                    token,
                    slots_mask,
                    retire_notification: first,
                    available_notification: second,
                    ..Vi2ClientState::default()
                };
                drop(shared);
                self.client_slots |= slots_mask;
                IpcResponse::ok()
            }
            202 => {
                if req.raw_in.len() != 8 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                if token == 0 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let (layer, retire_notif, slots_mask) = {
                    let Ok(mut shared) = self.shared.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    let Some(pos) = shared.client_states.iter().position(|s| s.token == token)
                    else {
                        return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                    };
                    match shared.client_states.get_mut(pos) {
                        Some(st) => {
                            let out = (st.layer, st.retire_notification, st.slots_mask);
                            *st = Vi2ClientState::default();
                            out
                        }
                        None => return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND),
                    }
                };
                if self.default_endpoint == Some(token) {
                    self.default_endpoint = None;
                }
                if let Some(layer_id) = layer
                    && let Ok(mut vi) = self.vi_state.lock()
                {
                    let _ = vi.destroy_managed_layer(layer_id);
                }
                self.client_slots &= !slots_mask;
                self.set_notification_bit(ctx, retire_notif);
                IpcResponse::ok()
            }
            212 => {
                self.refresh_released_buffers(ctx);
                let mut available = 0u64;
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 8 {
                    let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    if token != 0 {
                        rc = ResultCode::KERNEL_NOT_FOUND;
                        if let Some(disp_id) = self.default_display {
                            let needs_layer = self.shared.lock().ok().and_then(|shared| {
                                shared
                                    .client_states
                                    .iter()
                                    .enumerate()
                                    .find(|(_, st)| st.token == token)
                                    .map(|(idx, st)| {
                                        (idx, st.player_display.is_none() && st.layer.is_none())
                                    })
                            });
                            if let Some((idx, create_layer)) = needs_layer {
                                let new_layer = if create_layer {
                                    if let Ok(mut vi) = self.vi_state.lock() {
                                        match vi.create_managed_layer(disp_id, self.aruid) {
                                            Ok(lid) => {
                                                rc = ResultCode::SUCCESS;
                                                Some(lid)
                                            }
                                            Err(err) => {
                                                rc = err;
                                                None
                                            }
                                        }
                                    } else {
                                        rc = ResultCode::KERNEL_INVALID_STATE;
                                        None
                                    }
                                } else {
                                    rc = ResultCode::SUCCESS;
                                    None
                                };
                                if rc.is_success()
                                    && let Ok(mut shared) = self.shared.lock()
                                    && let Some(st) = shared.client_states.get_mut(idx)
                                {
                                    if let Some(lid) = new_layer {
                                        st.layer = Some(lid);
                                    }
                                    available = st.reported_availability();
                                }
                            }
                        }
                    }
                }
                tipc_err_with_raw(rc, available.to_le_bytes().to_vec())
            }
            228 => {
                let mut available = 0u64;
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 76 {
                    let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    let slot = usize::from(*req.raw_in.get(8).unwrap_or(&255));
                    if slot < MAX_VI2_BUFFER_SLOTS {
                        if token != 0
                            && let Ok(mut shared) = self.shared.lock()
                            && let Some(st) =
                                shared.client_states.iter_mut().find(|s| s.token == token)
                        {
                            if let Some(q) = st.queued.get_mut(slot) {
                                *q = None;
                            }
                            st.available |= 1u64 << slot;
                            available = st.reported_availability();
                            shared.slot_diag.record_slot(slot);
                            rc = ResultCode::SUCCESS;
                        } else {
                            rc = ResultCode::KERNEL_NOT_FOUND;
                        }
                    }
                }
                let mut raw = Vec::with_capacity(24);
                push_u64(&mut raw, available);
                for _ in 0..4 {
                    push_u32(&mut raw, 0);
                }
                tipc_err_with_raw(rc, raw)
            }
            229 => self.handle_present_client_buffer(ctx, req),
            251 => {
                if req.raw_in.len() != 16 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let name = read_u64_le(req.raw_in, 8).unwrap_or(0);
                let mut layer_to_destroy = None;
                let resp = {
                    let Ok(mut shared) = self.shared.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    let Some(st) = shared
                        .client_states
                        .iter_mut()
                        .find(|s| token != 0 && s.token == token)
                    else {
                        return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                    };
                    if let Some(player) = player_display_index(name) {
                        if self
                            .player_display_references
                            .get(player)
                            .copied()
                            .unwrap_or(0)
                            == 0
                            || st.display.is_some()
                        {
                            IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                        } else {
                            layer_to_destroy = st.layer.take();
                            st.display = Some(name);
                            st.player_display = Some(player);
                            IpcResponse::ok()
                        }
                    } else if name == DEFAULT_DISPLAY_NAME_U64
                        && self.default_display.is_some()
                        && self.display_references > 0
                    {
                        if st.display.is_some() {
                            IpcResponse::err(ResultCode::KERNEL_INVALID_STATE)
                        } else {
                            st.display = self.default_display;
                            IpcResponse::ok()
                        }
                    } else {
                        IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
                    }
                };
                if let Some(lid) = layer_to_destroy
                    && let Ok(mut vi) = self.vi_state.lock()
                {
                    let _ = vi.destroy_managed_layer(lid);
                }
                resp
            }
            252 => {
                if req.raw_in.len() != 8 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let Ok(mut shared) = self.shared.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(st) = shared
                    .client_states
                    .iter_mut()
                    .find(|s| token != 0 && s.token == token && s.display.is_some())
                else {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                };
                st.display = None;
                st.player_display = None;
                IpcResponse::ok()
            }
            261 | 263 | 265 | 267 | 269 | 271 => {
                if req.raw_in.len() != 12 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let group = read_u32_le(req.raw_in, 8).unwrap_or(u32::MAX);
                let kind = req.cmd_id.saturating_sub(261) / 2;
                let Ok(idx) = usize::try_from(group) else {
                    return IpcResponse::err(VI_ERR_INVALID_ARG);
                };
                if idx >= MAX_VI2_REQUEST_GROUPS || name == 0 {
                    return IpcResponse::err(VI_ERR_INVALID_ARG);
                }
                let Some(ev) = self.request_group_events.get(idx).copied().flatten() else {
                    return IpcResponse::err(VI_ERR_NOT_FOUND);
                };
                if !is_known_vi2_display_name(name) {
                    return IpcResponse::err(VI_ERR_NOT_FOUND);
                }
                if self
                    .request_group_monitors
                    .get(idx)
                    .is_some_and(Option::is_some)
                {
                    return IpcResponse::err(VI_ERR_INVALID_STATE);
                }
                if let Some(m) = self.request_group_monitors.get_mut(idx) {
                    *m = Some(Vi2DisplayMonitor {
                        display: name,
                        kind,
                    });
                }
                if kind == 0 {
                    let now = ctx.system_tick();
                    let cntfrq = ctx.cntfrq_hz();
                    if let Ok(mut vi) = self.vi_state.lock() {
                        vi.register_vsync_event_with_cntfrq(ev, now, cntfrq);
                    }
                } else {
                    let _ = ctx.signal_event(ev);
                }
                IpcResponse::ok()
            }
            262 | 264 | 266 | 268 | 270 | 272 => {
                if req.raw_in.len() != 12 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let group = read_u32_le(req.raw_in, 8).unwrap_or(u32::MAX);
                let kind = req.cmd_id.saturating_sub(262) / 2;
                if let Ok(idx) = usize::try_from(group)
                    && name != 0
                    && let Some(mon) = self.request_group_monitors.get(idx).copied().flatten()
                    && mon.display == name
                    && mon.kind == kind
                {
                    if let Some(m) = self.request_group_monitors.get_mut(idx) {
                        *m = None;
                    }
                    if let Some(ev) = self.request_group_events.get(idx).copied().flatten() {
                        if kind == 0
                            && let Ok(mut vi) = self.vi_state.lock()
                        {
                            vi.unregister_vsync_event(ev);
                        }
                        let _ = ctx.signal_event(ev);
                    }
                }
                IpcResponse::ok()
            }
            301 => {
                if req.raw_in.len() != 24 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let value = read_u64_le(req.raw_in, 8).unwrap_or(0);
                let mask = read_u64_le(req.raw_in, 16).unwrap_or(0);
                let bit63 = 1u64 << 63;
                if name == DEFAULT_DISPLAY_NAME_U64
                    && mask == bit63
                    && (value == 0 || value == bit63)
                {
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                }
            }
            351 => {
                if req.raw_in.len() != 16 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let encoding = read_u64_le(req.raw_in, 8).unwrap_or(0);
                let Ok(mut shared) = self.shared.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(st) = shared
                    .client_states
                    .iter_mut()
                    .find(|s| token != 0 && s.token == token)
                else {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                };
                if encoding == 0x14 {
                    st.output_encoding = encoding;
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
                }
            }
            352 => {
                if req.raw_in.len() != 20 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let token = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let (Some(l0), Some(l1), Some(l2)) = (
                    read_f32_le(req.raw_in, 8),
                    read_f32_le(req.raw_in, 12),
                    read_f32_le(req.raw_in, 16),
                ) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                };
                let Ok(mut shared) = self.shared.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let Some(st) = shared
                    .client_states
                    .iter_mut()
                    .find(|s| token != 0 && s.token == token)
                else {
                    return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
                };
                if (0.0..=1.0).contains(&l0) && (0.0..=1.0).contains(&l1) && l2 >= 0.0 {
                    st.output_levels = [l0, l1, l2];
                    st.output_levels_set = true;
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION)
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        let (layers, notif_ev) = self.shared.lock().ok().map_or((Vec::new(), None), |mut s| {
            let mut layers = Vec::new();
            for st in &mut s.client_states {
                if let Some(lid) = st.layer.take() {
                    layers.push(lid);
                }
            }
            (layers, s.notification_event.take())
        });
        if let Ok(mut vi) = self.vi_state.lock() {
            for lid in layers {
                let _ = vi.destroy_managed_layer(lid);
            }
            if let Some(disp_id) = self.default_display.take() {
                let _ = vi.close_display(disp_id);
            }
            for ev in self.request_group_events.iter().flatten() {
                vi.unregister_vsync_event(*ev);
            }
        }
        if let Some(ev) = notif_ev {
            let _ = ctx.release_service_ref(ev);
        }
        for slot in &mut self.request_group_events {
            if let Some(ev) = slot.take() {
                let _ = ctx.release_service_ref(ev);
            }
        }
    }
}

/// Switch 2 TIPC `am::IGpuSession` (`IGraphicsSupervisor::OpenGpuSession`).
#[derive(Debug, viberden_state::SaveState)]
pub struct GpuSession {
    registry: Arc<Mutex<GpuDeviceRegistry>>,
    worker_requested: bool,
}

impl GpuSession {
    const fn new(registry: Arc<Mutex<GpuDeviceRegistry>>) -> Self {
        Self {
            registry,
            worker_requested: false,
        }
    }
}

impl ServiceHandler for GpuSession {
    crate::ipc::saved_service!(GpuSession);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::IGpuSession"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        GPU_SESSION_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    #[expect(
        clippy::too_many_lines,
        reason = "dispatches the cohesive Switch 2 IGpuSession TIPC command surface"
    )]
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            11 => {
                let rc = if req.raw_in.is_empty() {
                    ResultCode::SUCCESS
                } else {
                    ResultCode::KERNEL_INVALID_COMBINATION
                };
                let max_idx =
                    u32::try_from(MAX_GPU_NOTIFICATION_EVENTS.saturating_sub(1)).unwrap_or(63);
                let mut raw = Vec::with_capacity(8);
                push_u32(&mut raw, 0);
                push_u32(&mut raw, max_idx);
                tipc_err_with_raw(rc, raw)
            }
            12 => {
                if req.raw_in.len() != 4 {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                let index = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                let Ok(idx) = usize::try_from(index) else {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                };
                let Ok(mut reg) = self.registry.lock() else {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_INVALID_STATE, None);
                };
                let Some(slot) = reg.events.get_mut(idx) else {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                };
                let ev = if let Some(existing) = *slot {
                    existing
                } else {
                    match ctx.create_owned_event(false) {
                        Ok(h) => {
                            *slot = Some(h);
                            h
                        }
                        Err(_) => {
                            return tipc_result_with_move_handle(
                                ResultCode::KERNEL_OUT_OF_RESOURCE,
                                None,
                            );
                        }
                    }
                };
                tipc_result_with_move_handle(ResultCode::SUCCESS, Some(ev))
            }
            21 => {
                if req.raw_in.len() != 4 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let index = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                let Ok(idx) = usize::try_from(index) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                };
                let ev = match self.registry.lock() {
                    Ok(reg) => match reg.events.get(idx).copied() {
                        Some(Some(h)) => h,
                        Some(None) => return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
                        None => return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION),
                    },
                    Err(_) => return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
                };
                self.worker_requested = true;
                let _ = ctx.signal_event(ev);
                IpcResponse::ok()
            }
            22 => {
                if !req.raw_in.is_empty() {
                    tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None)
                } else if !self.worker_requested {
                    tipc_result_with_interface(ResultCode::KERNEL_INVALID_STATE, None)
                } else {
                    tipc_result_with_interface(
                        ResultCode::SUCCESS,
                        Some(Box::new(GpuWorker::new(Arc::clone(&self.registry)))),
                    )
                }
            }
            33 => {
                let mut out_id = 0u32;
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 4 && read_u32_le(req.raw_in, 0) == Some(0) {
                    if let Ok(mut reg) = self.registry.lock() {
                        rc = ResultCode::KERNEL_OUT_OF_RESOURCE;
                        let free_pos = reg.address_spaces.iter().position(Option::is_none);
                        if let Some(pos) = free_pos {
                            let nv_arc = Arc::clone(&reg.nvdrv_state);
                            if let Ok(mut nv) = nv_arc.lock() {
                                match nv.open_device_with_abi("/dev/nvhost-as-gpu", true) {
                                    Ok(fd) => {
                                        if nv.as_init_native(fd) == NvResult::Success {
                                            if let Some(s) = reg.address_spaces.get_mut(pos) {
                                                *s = Some(fd);
                                            }
                                            out_id = u32::try_from(fd).unwrap_or(0);
                                            rc = ResultCode::SUCCESS;
                                        } else {
                                            let _ = nv.close_fd(fd);
                                            rc = ResultCode::KERNEL_INVALID_STATE;
                                        }
                                    }
                                    Err(_) => rc = ResultCode::KERNEL_OUT_OF_RESOURCE,
                                }
                            }
                        }
                    } else {
                        rc = ResultCode::KERNEL_INVALID_STATE;
                    }
                }
                tipc_err_with_raw(rc, out_id.to_le_bytes().to_vec())
            }
            41 => {
                let mut out_id = 0u32;
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 24 {
                    let name = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    let flags = read_u64_le(req.raw_in, 8).unwrap_or(0);
                    let debug_label = read_u64_le(req.raw_in, 16).unwrap_or(0);
                    if flags != 0 {
                        rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
                    } else if let Ok(mut reg) = self.registry.lock() {
                        rc = ResultCode::KERNEL_OUT_OF_RESOURCE;
                        for cand in 1..MAX_GPU_DEVICES {
                            if reg.devices.get(cand).is_some_and(Option::is_none) {
                                if let Some(slot) = reg.devices.get_mut(cand) {
                                    *slot = Some(GpuDeviceEntry {
                                        _name: name,
                                        _debug_label: debug_label,
                                    });
                                }
                                out_id = u32::try_from(cand).unwrap_or(0);
                                rc = ResultCode::SUCCESS;
                                break;
                            }
                        }
                    } else {
                        rc = ResultCode::KERNEL_INVALID_STATE;
                    }
                }
                tipc_err_with_raw(rc, out_id.to_le_bytes().to_vec())
            }
            42 => {
                if req.raw_in.len() != 4 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let id = usize::from(*req.raw_in.first().unwrap_or(&0));
                if let Ok(mut reg) = self.registry.lock()
                    && let Some(slot) = reg.devices.get_mut(id)
                    && slot.take().is_some()
                {
                    return IpcResponse::ok();
                }
                IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
            }
            202 | 203 => {
                let user = req.cmd_id == 203;
                let mut values = [0u64; 9];
                if !user {
                    values[0] = u64::MAX;
                }
                let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
                if req.raw_in.len() == 4 {
                    let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
                    if let (Ok(target), Ok(reg)) = (i32::try_from(id), self.registry.lock()) {
                        let exists = reg.address_spaces.contains(&Some(target));
                        if !exists {
                            rc = ResultCode::KERNEL_NOT_FOUND;
                        } else if !user {
                            rc = ResultCode::SUCCESS;
                        } else if let Ok(nv) = reg.nvdrv_state.lock()
                            && let Some((start, end_inclusive)) = nv.as_va_bounds(target)
                        {
                            values[0] = 1;
                            values[1] = start;
                            values[2] = end_inclusive;
                            rc = ResultCode::SUCCESS;
                        } else {
                            rc = ResultCode::KERNEL_INVALID_STATE;
                        }
                    } else {
                        rc = ResultCode::KERNEL_NOT_FOUND;
                    }
                }
                let count: usize = if user { 9 } else { 2 };
                let mut raw = Vec::with_capacity(count.saturating_mul(8));
                for &v in values.get(..count).unwrap_or(&[]) {
                    push_u64(&mut raw, v);
                }
                tipc_err_with_raw(rc, raw)
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Ok(mut reg) = self.registry.lock() {
            let fds: Vec<i32> = reg
                .address_spaces
                .iter_mut()
                .filter_map(Option::take)
                .collect();
            if let Ok(mut nv) = reg.nvdrv_state.lock() {
                for fd in fds {
                    let _ = nv.close_fd(fd);
                }
            }
            for ev_slot in &mut reg.events {
                if let Some(ev) = ev_slot.take() {
                    let _ = ctx.release_service_ref(ev);
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct GpuWorkerMapping {
    as_id: u32,
    address: u64,
    size: u64,
}

/// Switch 2 TIPC `am::IGpuWorker` (`IGpuSession::AcquireWorker`).
#[derive(Debug, viberden_state::SaveState)]
pub struct GpuWorker {
    registry: Arc<Mutex<GpuDeviceRegistry>>,
    memory: Vec<u32>,
    mappings: Vec<GpuWorkerMapping>,
}

impl GpuWorker {
    const fn new(registry: Arc<Mutex<GpuDeviceRegistry>>) -> Self {
        Self {
            registry,
            memory: Vec::new(),
            mappings: Vec::new(),
        }
    }

    fn signal_notification(&self, ctx: &mut IpcContext<'_>, index: u32) -> bool {
        let Ok(idx) = usize::try_from(index) else {
            return false;
        };
        let ev = self
            .registry
            .lock()
            .ok()
            .and_then(|reg| reg.events.get(idx).copied().flatten());
        if let Some(h) = ev {
            let _ = ctx.signal_event(h);
            true
        } else {
            false
        }
    }

    fn handle_create_gpu_memory(
        &mut self,
        ctx: &IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let mut out_id = 0u32;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 24 {
            let begin = read_u64_le(req.raw_in, 0).unwrap_or(0);
            let end = read_u64_le(req.raw_in, 8).unwrap_or(0);
            let flags = *req.raw_in.get(16).unwrap_or(&0);
            let device = usize::from(*req.raw_in.get(20).unwrap_or(&0));
            if flags != 0 {
                rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
            } else {
                let device_exists = self
                    .registry
                    .lock()
                    .is_ok_and(|r| r.devices.get(device).is_some_and(Option::is_some));
                if !device_exists {
                    rc = ResultCode::KERNEL_NOT_FOUND;
                } else if end < begin || end == u64::MAX {
                    rc = ResultCode::KERNEL_INVALID_SIZE;
                } else {
                    let size = end.wrapping_sub(begin).wrapping_add(1);
                    if (begin & 0xFFF) != 0 {
                        rc = ResultCode::KERNEL_INVALID_ADDRESS;
                    } else if (size & 0xFFF) != 0 {
                        rc = ResultCode::KERNEL_INVALID_SIZE;
                    } else if let Err(err) =
                        ctx.validate_gpu_accessible_range(GuestVAddr::new(begin), size)
                    {
                        rc = err;
                    } else if let Ok(reg) = self.registry.lock()
                        && let Ok(mut nv) = reg.nvdrv_state.lock()
                    {
                        match nv.nvmap_mut().create_handle_u64(size) {
                            Ok(id) => {
                                if nv.nvmap_mut().alloc_native(id, begin) == NvResult::Success {
                                    self.memory.push(id);
                                    out_id = id;
                                    rc = ResultCode::SUCCESS;
                                } else {
                                    let _ = nv.nvmap_mut().free_handle(id);
                                    rc = ResultCode::KERNEL_OUT_OF_RESOURCE;
                                }
                            }
                            Err(_) => rc = ResultCode::KERNEL_OUT_OF_RESOURCE,
                        }
                    } else {
                        rc = ResultCode::KERNEL_INVALID_STATE;
                    }
                }
            }
        }
        tipc_err_with_raw(rc, out_id.to_le_bytes().to_vec())
    }

    fn handle_destroy_gpu_memory(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        if req.raw_in.len() != 8 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        }
        let id = read_u32_le(req.raw_in, 0).unwrap_or(0);
        let notif = read_u32_le(req.raw_in, 4).unwrap_or(u32::MAX);
        let Ok(idx) = usize::try_from(notif) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        };
        let ev_opt = self
            .registry
            .lock()
            .ok()
            .and_then(|r| r.events.get(idx).copied().flatten());
        let Some(ev) = ev_opt else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
        };
        let Some(pos) = self.memory.iter().position(|&m| m == id) else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        if let Ok(reg) = self.registry.lock()
            && let Ok(mut nv) = reg.nvdrv_state.lock()
        {
            if nv.nvmap().get(id).is_some_and(|h| h.dups > 1) {
                return IpcResponse::err(ResultCode::KERNEL_BUSY);
            }
            let _ = nv.nvmap_mut().free_handle(id);
        }
        self.memory.remove(pos);
        let _ = ctx.signal_event(ev);
        IpcResponse::ok()
    }

    fn handle_normal_map_4k(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let mut selected_kind = 0u32;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 64 {
            let as_id = read_u32_le(req.raw_in, 0).unwrap_or(0);
            let begin = read_u64_le(req.raw_in, 4).unwrap_or(0);
            let end = read_u64_le(req.raw_in, 12).unwrap_or(0);
            let mem_id = read_u32_le(req.raw_in, 20).unwrap_or(0);
            let mem_offset = read_u64_le(req.raw_in, 24).unwrap_or(0);
            let perm = *req.raw_in.get(32).unwrap_or(&0);
            let cache = *req.raw_in.get(36).unwrap_or(&0);
            let req_kind = *req.raw_in.get(40).unwrap_or(&0);
            let fallback_kind = *req.raw_in.get(44).unwrap_or(&0);
            let mode = *req.raw_in.get(48).unwrap_or(&0);
            let device = usize::from(*req.raw_in.get(52).unwrap_or(&0));
            let sync = *req.raw_in.get(56).unwrap_or(&0);
            let notif = read_u32_le(req.raw_in, 60).unwrap_or(u32::MAX);

            let has_notif = usize::try_from(notif)
                .ok()
                .and_then(|i| {
                    self.registry
                        .lock()
                        .ok()
                        .and_then(|r| r.events.get(i).copied().flatten())
                })
                .is_some();
            if has_notif {
                let (owns_as, has_dev) = self.registry.lock().map_or((false, false), |r| {
                    (
                        r.owns_registered_as(as_id),
                        r.devices.get(device).is_some_and(Option::is_some),
                    )
                });
                if !owns_as || !self.memory.contains(&mem_id) || !has_dev {
                    rc = ResultCode::KERNEL_NOT_FOUND;
                } else if perm != 0 || cache > 1 || mode != 0 || sync > 1 {
                    rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
                } else if let Some(kind) = select_native_memory_kind(req_kind, fallback_kind) {
                    if end < begin || end == u64::MAX {
                        rc = ResultCode::KERNEL_INVALID_SIZE;
                    } else {
                        let size = end.wrapping_sub(begin).wrapping_add(1);
                        if let (Ok(as_fd), Ok(reg)) = (i32::try_from(as_id), self.registry.lock())
                            && let Ok(mut nv) = reg.nvdrv_state.lock()
                        {
                            if nv.as_map_native_4k(
                                as_fd,
                                mem_id,
                                begin,
                                mem_offset,
                                size,
                                kind.backend,
                            ) == NvResult::Success
                            {
                                self.mappings.push(GpuWorkerMapping {
                                    as_id,
                                    address: begin,
                                    size,
                                });
                                selected_kind = u32::from(kind.selected);
                                rc = ResultCode::SUCCESS;
                            } else {
                                rc = ResultCode::KERNEL_INVALID_CURRENT_MEMORY;
                            }
                        } else {
                            rc = ResultCode::KERNEL_NOT_FOUND;
                        }
                    }
                } else {
                    rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
                }
                let _ = self.signal_notification(ctx, notif);
            }
        }
        tipc_err_with_raw(rc, selected_kind.to_le_bytes().to_vec())
    }

    fn handle_normal_modify_4k(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let mut selected = 0u32;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 36 {
            let as_id = read_u32_le(req.raw_in, 0).unwrap_or(0);
            let begin = read_u64_le(req.raw_in, 4).unwrap_or(0);
            let end = read_u64_le(req.raw_in, 12).unwrap_or(0);
            let requested = *req.raw_in.get(20).unwrap_or(&0);
            let fallback = *req.raw_in.get(24).unwrap_or(&0);
            let sync = *req.raw_in.get(28).unwrap_or(&255);
            let notif = read_u32_le(req.raw_in, 32).unwrap_or(u32::MAX);
            if sync <= 1 && self.signal_notification(ctx, notif) {
                rc = ResultCode::KERNEL_NOT_FOUND;
                let owner = self.mappings.iter().any(|m| {
                    m.as_id == as_id
                        && begin >= m.address
                        && begin.saturating_sub(m.address) < m.size
                        && end >= begin
                        && end.saturating_sub(m.address) < m.size
                });
                if owner
                    && let Some(kind) = select_native_memory_kind(requested, fallback)
                    && let (Ok(as_fd), Ok(reg)) = (i32::try_from(as_id), self.registry.lock())
                    && reg.owns_registered_as(as_id)
                    && let Ok(mut nv) = reg.nvdrv_state.lock()
                {
                    let size = end.wrapping_sub(begin).wrapping_add(1);
                    if let Ok(sel) =
                        nv.as_modify_native_kind(as_fd, begin, size, requested, fallback)
                    {
                        selected = u32::from(sel);
                        let _ = kind;
                        rc = ResultCode::SUCCESS;
                    }
                }
            }
        }
        tipc_err_with_raw(rc, selected.to_le_bytes().to_vec())
    }

    fn handle_normal_unmap_or_destroy_sparse(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
        return_size: bool,
    ) -> IpcResponse {
        let mut unmapped = 0u64;
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 28 {
            let as_id = read_u32_le(req.raw_in, 0).unwrap_or(0);
            let begin = read_u64_le(req.raw_in, 4).unwrap_or(0);
            let end = read_u64_le(req.raw_in, 12).unwrap_or(0);
            let sync = *req.raw_in.get(20).unwrap_or(&255);
            let notif = read_u32_le(req.raw_in, 24).unwrap_or(u32::MAX);
            if sync <= 1 && self.signal_notification(ctx, notif) {
                let pos = self.mappings.iter().position(|m| {
                    m.as_id == as_id
                        && m.address == begin
                        && end >= begin
                        && end.wrapping_sub(begin).wrapping_add(1) == m.size
                });
                rc = ResultCode::KERNEL_NOT_FOUND;
                if let Some(i) = pos
                    && let Some(mapping) = self.mappings.get(i).copied()
                    && let Ok(as_fd) = i32::try_from(mapping.as_id)
                    && let Some(nv_arc) = self
                        .registry
                        .lock()
                        .ok()
                        .map(|reg| Arc::clone(&reg.nvdrv_state))
                {
                    crate::services::nvdrv::drain_gpu_backend(&nv_arc);
                    if let Ok(mut nv) = nv_arc.lock() {
                        if nv.as_unmap_native_4k(as_fd, mapping.address, mapping.size)
                            == NvResult::Success
                        {
                            unmapped = mapping.size;
                            self.mappings.remove(i);
                            rc = ResultCode::SUCCESS;
                        } else {
                            rc = ResultCode::KERNEL_INVALID_STATE;
                        }
                    }
                }
            }
        }
        if return_size {
            tipc_err_with_raw(rc, unmapped.to_le_bytes().to_vec())
        } else {
            IpcResponse::err(rc)
        }
    }

    fn handle_create_sparse_region(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let mut rc = ResultCode::KERNEL_INVALID_COMBINATION;
        if req.raw_in.len() == 40 {
            let as_id = read_u32_le(req.raw_in, 0).unwrap_or(0);
            let begin = read_u64_le(req.raw_in, 4).unwrap_or(0);
            let end = read_u64_le(req.raw_in, 12).unwrap_or(0);
            let page_shift = *req.raw_in.get(20).unwrap_or(&0);
            let alloc_mode = *req.raw_in.get(24).unwrap_or(&0);
            let device = usize::from(*req.raw_in.get(28).unwrap_or(&0));
            let sync = *req.raw_in.get(32).unwrap_or(&0);
            let notif = read_u32_le(req.raw_in, 36).unwrap_or(u32::MAX);
            if self.signal_notification(ctx, notif) {
                let (owns_as, has_dev) = self.registry.lock().map_or((false, false), |r| {
                    (
                        r.owns_registered_as(as_id),
                        r.devices.get(device).is_some_and(Option::is_some),
                    )
                });
                if !owns_as || !has_dev {
                    rc = ResultCode::KERNEL_NOT_FOUND;
                } else if (page_shift != 12 && page_shift != 16) || end < begin || end == u64::MAX {
                    rc = ResultCode::KERNEL_INVALID_SIZE;
                } else {
                    let mask = (1u64 << page_shift).wrapping_sub(1);
                    if (begin & mask) != 0 || (end.wrapping_add(1) & mask) != 0 {
                        rc = ResultCode::KERNEL_INVALID_SIZE;
                    } else if page_shift != 12 || alloc_mode > 1 || sync > 1 {
                        rc = ResultCode::KERNEL_NOT_IMPLEMENTED;
                    } else {
                        let size = end.wrapping_sub(begin).wrapping_add(1);
                        if let (Ok(as_fd), Ok(reg)) = (i32::try_from(as_id), self.registry.lock())
                            && let Ok(mut nv) = reg.nvdrv_state.lock()
                        {
                            if nv.as_reserve_native_sparse_4k(as_fd, begin, size)
                                == NvResult::Success
                            {
                                self.mappings.push(GpuWorkerMapping {
                                    as_id,
                                    address: begin,
                                    size,
                                });
                                rc = ResultCode::SUCCESS;
                            } else {
                                rc = ResultCode::KERNEL_INVALID_CURRENT_MEMORY;
                            }
                        } else {
                            rc = ResultCode::KERNEL_NOT_FOUND;
                        }
                    }
                }
            }
        }
        IpcResponse::err(rc)
    }

    fn handle_execute_sparse_map_requests(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> IpcResponse {
        let mut processed = 0u64;
        let mut selected_out = Vec::new();
        let notif = read_u32_le(req.raw_in, 24).unwrap_or(u32::MAX);
        let rc = (|| -> ResultCode {
            if req.raw_in.len() != 28 {
                return ResultCode::KERNEL_INVALID_COMBINATION;
            }
            let as_id = read_u32_le(req.raw_in, 8).unwrap_or(0);
            let entry_size = read_u64_le(req.raw_in, 12).unwrap_or(0);
            let sync = *req.raw_in.get(20).unwrap_or(&255);
            if entry_size != u64::try_from(GPU_SPARSE_MAP_REQUEST_SIZE).unwrap_or(40) {
                return ResultCode::KERNEL_INVALID_SIZE;
            }
            if sync > 1 {
                return ResultCode::KERNEL_NOT_IMPLEMENTED;
            }
            let (owns_as, has_ev) = self.registry.lock().map_or((false, false), |r| {
                let ev_ok = usize::try_from(notif)
                    .ok()
                    .and_then(|i| r.events.get(i).copied().flatten())
                    .is_some();
                (r.owns_registered_as(as_id), ev_ok)
            });
            if !owns_as || !has_ev {
                return ResultCode::KERNEL_NOT_FOUND;
            }
            let input = req.buffers_a.first().map_or(&[][..], Vec::as_slice);
            if !input.len().is_multiple_of(GPU_SPARSE_MAP_REQUEST_SIZE) {
                return ResultCode::KERNEL_INVALID_SIZE;
            }
            let count = input.len() / GPU_SPARSE_MAP_REQUEST_SIZE;
            let write_size = req.buffer_b_lens.first().copied().unwrap_or(0);
            if count > MAX_NATIVE_REMAP_ENTRIES || (write_size != 0 && write_size < count) {
                return ResultCode::KERNEL_INVALID_SIZE;
            }
            if count == 0 {
                return ResultCode::SUCCESS;
            }
            let mut entries = Vec::with_capacity(count);
            for i in 0..count {
                let start = i.saturating_mul(GPU_SPARSE_MAP_REQUEST_SIZE);
                let end = start.saturating_add(GPU_SPARSE_MAP_REQUEST_SIZE);
                let Some(slice) = input.get(start..end) else {
                    return ResultCode::KERNEL_INVALID_SIZE;
                };
                let Some(entry) = decode_gpu_sparse_map_request(slice) else {
                    return ResultCode::KERNEL_NOT_IMPLEMENTED;
                };
                if entry.handle != 0 && !self.memory.contains(&entry.handle) {
                    return ResultCode::KERNEL_NOT_FOUND;
                }
                entries.push(entry);
            }
            let Ok(target_fd) = i32::try_from(as_id) else {
                return ResultCode::KERNEL_NOT_FOUND;
            };
            let Ok(reg) = self.registry.lock() else {
                return ResultCode::KERNEL_INVALID_STATE;
            };
            let Ok(mut nv) = reg.nvdrv_state.lock() else {
                return ResultCode::KERNEL_INVALID_STATE;
            };
            if nv.as_remap_native_sparse(target_fd, &mut entries) != NvResult::Success {
                return ResultCode::KERNEL_INVALID_CURRENT_MEMORY;
            }
            if write_size >= count {
                selected_out.reserve(count);
                for entry in &entries {
                    selected_out.push((entry.fallback_kind & 0xFF) as u8);
                }
            }
            processed = u64::try_from(count).unwrap_or(u64::MAX);
            ResultCode::SUCCESS
        })();
        let _ = self.signal_notification(ctx, notif);
        IpcResponse {
            result: rc,
            raw_out: processed.to_le_bytes().to_vec(),
            out_buffers_b: if selected_out.is_empty() {
                Vec::new()
            } else {
                vec![(0, selected_out)]
            },
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for GpuWorker {
    crate::ipc::saved_service!(GpuWorker);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::IGpuWorker"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        GPU_WORKER_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            101 => self.handle_create_gpu_memory(ctx, req),
            102 => self.handle_destroy_gpu_memory(ctx, req),
            211 => self.handle_normal_map_4k(ctx, req),
            212 => self.handle_normal_modify_4k(ctx, req),
            213 => self.handle_normal_unmap_or_destroy_sparse(ctx, req, true),
            214 => self.handle_create_sparse_region(ctx, req),
            215 => self.handle_normal_unmap_or_destroy_sparse(ctx, req, false),
            216 => self.handle_execute_sparse_map_requests(ctx, req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, _ctx: &mut IpcContext<'_>) {
        if let Some(nv_arc) = self
            .registry
            .lock()
            .ok()
            .map(|reg| Arc::clone(&reg.nvdrv_state))
        {
            crate::services::nvdrv::drain_gpu_backend(&nv_arc);
            if let Ok(mut nv) = nv_arc.lock() {
                for m in self.mappings.drain(..) {
                    if let Ok(as_fd) = i32::try_from(m.as_id) {
                        let _ = nv.as_unmap_native_4k(as_fd, m.address, m.size);
                    }
                }
                for id in self.memory.drain(..) {
                    let _ = nv.nvmap_mut().free_handle(id);
                }
            }
        }
    }
}

/// Switch 2 TIPC `am::IEventSupervisor` (`IGraphicsSupervisor` command `1202`).
#[derive(Debug, viberden_state::SaveState)]
pub struct EventSupervisor {
    events: Vec<KernelObjectHandle>,
    metadata_pools: BTreeMap<u32, (u64, u64)>,
}

impl EventSupervisor {
    const fn new() -> Self {
        Self {
            events: Vec::new(),
            metadata_pools: BTreeMap::new(),
        }
    }
}

impl ServiceHandler for EventSupervisor {
    crate::ipc::saved_service!(EventSupervisor);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::IEventSupervisor"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        EVENT_SUPERVISOR_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            1 => {
                let rc = if req.raw_in.is_empty() {
                    ResultCode::SUCCESS
                } else {
                    ResultCode::KERNEL_INVALID_COMBINATION
                };
                let max_ev = u32::try_from(MAX_SUPERVISOR_EVENTS).unwrap_or(63);
                tipc_err_with_raw(rc, max_ev.to_le_bytes().to_vec())
            }
            11 => {
                if req.raw_in.len() != 4 {
                    return tipc_result_with_move_handle(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        None,
                    );
                }
                let count = read_u32_le(req.raw_in, 0).unwrap_or(u32::MAX);
                if count > u32::try_from(MAX_SUPERVISOR_EVENTS).unwrap_or(63) {
                    return tipc_result_with_move_handle(ResultCode::KERNEL_OUT_OF_RANGE, None);
                }
                match ctx.create_owned_event(false) {
                    Ok(ev) => {
                        self.events.push(ev);
                        tipc_result_with_move_handle(ResultCode::SUCCESS, Some(ev))
                    }
                    Err(_) => {
                        tipc_result_with_move_handle(ResultCode::KERNEL_OUT_OF_RESOURCE, None)
                    }
                }
            }
            103 => {
                if req.raw_in.len() != 12 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let slot = read_u32_le(req.raw_in, 8).unwrap_or(u32::MAX);
                if slot < u32::try_from(MAX_SUPERVISOR_EVENTS).unwrap_or(63) {
                    IpcResponse::ok()
                } else {
                    IpcResponse::err(ResultCode::KERNEL_OUT_OF_RANGE)
                }
            }
            121 => {
                if req.raw_in.len() != 20 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let pool = read_u64_le(req.raw_in, 0).unwrap_or(0);
                let size = read_u64_le(req.raw_in, 8).unwrap_or(0);
                let index = read_u32_le(req.raw_in, 16).unwrap_or(0);
                self.metadata_pools.insert(index, (pool, size));
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        for ev in self.events.drain(..) {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

#[derive(Debug, viberden_state::SaveState)]
pub(crate) struct NativeSession1121;

impl ServiceHandler for NativeSession1121 {
    crate::ipc::saved_service!(NativeSession1121);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::INativeSession1121"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        NATIVE_SESSION_1121_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                if req.raw_in.len() == 8 {
                    let v = read_u64_le(req.raw_in, 0).unwrap_or(0);
                    IpcResponse::ok_raw(v.to_le_bytes().to_vec())
                } else {
                    tipc_err_with_raw(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        0u64.to_le_bytes().to_vec(),
                    )
                }
            }
            11 => {
                if req.raw_in.len() == 16 {
                    IpcResponse::ok_raw(0u64.to_le_bytes().to_vec())
                } else {
                    tipc_err_with_raw(
                        ResultCode::KERNEL_INVALID_COMBINATION,
                        0u64.to_le_bytes().to_vec(),
                    )
                }
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[derive(Debug, viberden_state::SaveState)]
pub(crate) struct CameraContext;

impl CameraContext {
    const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for CameraContext {
    crate::ipc::saved_service!(CameraContext);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::ICameraContext"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CAMERA_CONTEXT_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            3 => {
                if req.raw_in.len() < 16 {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_COMBINATION);
                }
                let raw = req.raw_in.get(..16).unwrap_or(&[]);
                let len = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
                let name = std::str::from_utf8(raw.get(..len).unwrap_or(&[])).unwrap_or("");
                if name == "Default" || name == "External" {
                    IpcResponse::ok_raw(0x0000_0002_0000_0002u64.to_le_bytes().to_vec())
                } else {
                    IpcResponse::err(ResultCode::KERNEL_NOT_FOUND)
                }
            }
            21 => IpcResponse::ok_raw(0u32.to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Native video decoder/encoder context opened by `IGraphicsSupervisor` (`902`/`905`/`906`/`1002`).
///
/// Its only command creates the codec session that carries the stream commands, as on HOS
/// (Vibeden `INativeVideoContext::CreateDecoder`, TIPC header `0x11`/`0`).
#[derive(Debug, viberden_state::SaveState)]
pub(crate) struct VideoContext {
    images: Arc<Mutex<NativeImageRegistry>>,
    nv: Arc<Mutex<NvDrvState>>,
    encoder: bool,
}
impl ServiceHandler for VideoContext {
    crate::ipc::saved_service!(VideoContext);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }

    fn interface_name(&self) -> &'static str {
        "am::IVideoContext"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        VIDEO_CONTEXT_COMMANDS
    }

    fn supports_tipc(&self) -> bool {
        true
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id == 1 {
            if !req.raw_in.is_empty() || !req.copy_handles.is_empty() {
                tipc_result_with_interface(ResultCode::KERNEL_INVALID_COMBINATION, None)
            } else {
                tipc_result_with_interface(
                    ResultCode::SUCCESS,
                    Some(Box::new(VideoCodec::new(self))),
                )
            }
        } else {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

mod syncpoint_cache;
#[cfg(test)]
mod tests_video;
mod video;
mod video_ahead;
pub(crate) use syncpoint_cache::SyncpointCacheBinding;
use viberden_video_core::layout::ImageLayout;
pub(crate) use video::{PendingVideo, VideoCodec, VideoWait};
pub use video_ahead::VideoFrameSink;
#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_hw_spec::PlatformFacts;
    use viberden_types::{ByteLen, GuestVAddr, KernelObjectHandle};

    use super::*;
    use crate::handle_table::PSEUDO_HANDLE_CURRENT_PROCESS as CURRENT_PROCESS_HANDLE;
    use crate::ipc::wire::{
        BufferCFlags, BufferDescriptorABW, CommandHeader, CommandType, IPC_BUFFER_SIZE,
    };
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::memory_types::{MemoryAttribute, MemoryPermission};
    use crate::services::ServiceSet;
    use crate::services::test_harness::{
        BUF_A0_VA, BUF_B0_VA, MockGuestMem, TLS_VA, build_cmif_req, make_kernel,
        open_direct_session, resolve_move_session, send_cmif,
    };
    use crate::svc::{KernelState, SvcPayload, SvcRequest};

    pub(super) struct DecodedTipcResp {
        cmd_id: u32,
        pub(super) result: ResultCode,
        pub(super) raw_out: Vec<u8>,
        move_handles: Vec<u32>,
    }

    pub(super) fn build_tipc_req(
        cmd_id: u32,
        copy_handles: &[u32],
        buffers_a: &[BufferDescriptorABW],
        buffers_b: &[BufferDescriptorABW],
        raw_in: &[u8],
    ) -> [u8; IPC_BUFFER_SIZE] {
        let mut words = Vec::<u32>::new();
        let has_hd = !copy_handles.is_empty();
        words.push(0);
        words.push(0);
        if has_hd {
            let copy_n = u32::try_from(copy_handles.len()).expect("copy_n");
            words.push(copy_n << 1);
            words.extend_from_slice(copy_handles);
        }
        for a in buffers_a {
            words.extend_from_slice(&a.encode());
        }
        for b in buffers_b {
            words.extend_from_slice(&b.encode());
        }
        let mut padded = raw_in.to_vec();
        while !padded.len().is_multiple_of(4) {
            padded.push(0);
        }
        let (chunks, _) = padded.as_chunks::<4>();
        for chunk in chunks {
            words.push(u32::from_le_bytes(*chunk));
        }
        let data_words = u16::try_from(padded.len() / 4).expect("data_words");
        let header = CommandHeader {
            command_type: CommandType::Tipc(u16::try_from(cmd_id).expect("cmd_id")),
            num_buf_x: 0,
            num_buf_a: u8::try_from(buffers_a.len()).expect("a"),
            num_buf_b: u8::try_from(buffers_b.len()).expect("b"),
            num_buf_w: 0,
            data_words,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: has_hd,
        };
        let [w0, w1] = header.encode();
        words[0] = w0;
        words[1] = w1;
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        for (i, &w) in words.iter().enumerate() {
            let off = i.saturating_mul(4);
            buf[off..off.saturating_add(4)].copy_from_slice(&w.to_le_bytes());
        }
        buf
    }

    pub(super) fn send_tipc(
        router: &mut IpcRouter,
        kernel: &mut KernelState,
        caller: KernelObjectHandle,
        session: KernelObjectHandle,
        mem: &mut MockGuestMem,
        frame: &[u8; IPC_BUFFER_SIZE],
    ) -> DecodedTipcResp {
        mem.write_raw(TLS_VA.get(), frame);
        let rc = router.execute_sync_request(kernel, caller, TLS_VA, session, mem);
        assert_eq!(rc, ResultCode::SUCCESS);
        let tls = mem.read_raw(TLS_VA.get(), IPC_BUFFER_SIZE);
        let read_word = |idx: usize| -> u32 {
            let off = idx.saturating_mul(4);
            u32::from_le_bytes(tls[off..off.saturating_add(4)].try_into().unwrap())
        };
        let w0 = read_word(0);
        let w1 = read_word(1);
        let raw_type = w0 & 0xFFFF;
        let cmd_id = raw_type.saturating_sub(16);
        let has_hd = (w1 >> 31) != 0;
        let data_words = usize::try_from(w1 & 0x3FF).unwrap_or(0);
        let mut word_idx = 2usize;
        let mut move_handles = Vec::new();
        if has_hd {
            let hd = read_word(word_idx);
            word_idx = word_idx.saturating_add(1);
            let copy_count = usize::try_from((hd >> 1) & 0xF).unwrap_or(0);
            let move_count = usize::try_from((hd >> 5) & 0xF).unwrap_or(0);
            word_idx = word_idx.saturating_add(copy_count);
            for _ in 0..move_count {
                move_handles.push(read_word(word_idx));
                word_idx = word_idx.saturating_add(1);
            }
        }
        let result = ResultCode::from_raw(read_word(word_idx));
        let raw_start = word_idx.saturating_add(1).saturating_mul(4);
        let raw_end = word_idx.saturating_add(data_words).saturating_mul(4);
        let raw_out = if raw_start <= raw_end && raw_end <= tls.len() {
            tls[raw_start..raw_end].to_vec()
        } else {
            Vec::new()
        };
        DecodedTipcResp {
            cmd_id,
            result,
            raw_out,
            move_handles,
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end Switch 2 applet proxy, IGraphicsSupervisor, IVi2Session, and IGpuSession test"
    )]
    fn switch2_applet_proxy_and_full_graphics_supervisor_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH2);
        let mut router = IpcRouter::new().unwrap();
        let service_set = ServiceSet::new();
        service_set.register_into(router.registry_mut()).unwrap();
        let mut mem = MockGuestMem::new();

        // Hook ViState frame callback to confirm IVi2Session::PresentClientBuffer bridges into ViState.
        let presented_frames = Arc::new(AtomicU64::new(0));
        let presented_frames_cb = Arc::clone(&presented_frames);
        service_set
            .vi_state()
            .lock()
            .unwrap()
            .set_frame_present_callback(Some(Arc::new(move |n| {
                presented_frames_cb.store(n, Ordering::Relaxed);
            })));

        // Open appletOE -> IApplicationProxy.
        let (_, oe_sess) = open_direct_session(&mut kernel, &mut router, "appletOE");
        let proxy_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            oe_sess,
            &mut mem,
            &build_cmif_req(
                true,
                &[CURRENT_PROCESS_HANDLE],
                &[],
                &[],
                &[],
                &[],
                0,
                &0u64.to_le_bytes(),
            ),
        );
        assert_eq!(proxy_resp.result, ResultCode::SUCCESS);
        let proxy_sess = resolve_move_session(&kernel, proxy_resp.move_handles[0]);

        // IApplicationProxy cmd 10 (ProcessWindingController), 40 (PerformanceFunctions), 60 (GraphicsScalingParametersFunctions).
        let pwc_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
        );
        assert_eq!(pwc_resp.result, ResultCode::SUCCESS);
        let pwc_sess = resolve_move_session(&kernel, pwc_resp.move_handles[0]);
        let launch = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            pwc_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(launch.result, ResultCode::SUCCESS);
        assert_eq!(&launch.raw_out[0..4], &0u32.to_le_bytes());

        let perf_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 40, &[]),
        );
        let perf_sess = resolve_move_session(&kernel, perf_resp.move_handles[0]);
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                perf_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .raw_out[0],
            0
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                perf_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                perf_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .raw_out[0],
            1
        );

        let scale_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 60, &[]),
        );
        let scale_sess = resolve_move_session(&kernel, scale_resp.move_handles[0]);
        let params = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            scale_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
        );
        assert_eq!(params.result, ResultCode::SUCCESS);
        assert_eq!(&params.raw_out[0..4], &10u32.to_le_bytes());
        assert_eq!(&params.raw_out[4..8], &1u32.to_le_bytes());
        assert_eq!(&params.raw_out[8..12], &1u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                scale_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1050, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(
            service_set
                .applet_state()
                .lock()
                .unwrap()
                .graphics_scale_changed_notification_enabled
        );

        // ISelfController cmds 230, 240, 2400, 2000 (GetGraphicsSupervisor returns a COPY handle).
        let self_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            proxy_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        let self_sess = resolve_move_session(&kernel, self_resp.move_handles[0]);
        let r230 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            self_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 230, &7u32.to_le_bytes()),
        );
        assert_eq!(r230.result, ResultCode::SUCCESS);
        assert_eq!(&r230.raw_out[0..2], &0u16.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                self_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 240, &1u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                self_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2400, &[1]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let gsv_resp = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            self_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2000, &[]),
        );
        assert_eq!(gsv_resp.result, ResultCode::SUCCESS);
        assert_eq!(gsv_resp.copy_handles.len(), 1);
        assert_eq!(gsv_resp.move_handles, [] as [u32; 0]);
        let gsv_sess = resolve_move_session(&kernel, gsv_resp.copy_handles[0]);

        // TIPC bootstrap: 4 (Initialize, flags = 0x8000000000000006 -> profile 0x808) -> 11 -> 101 -> 126.
        let mut init_in = [0u8; 48];
        init_in[0..8].copy_from_slice(&1u64.to_le_bytes()); // DEFAULT_SESSION_ARUID
        init_in[8..16].copy_from_slice(&0x8000_0000_0000_0006u64.to_le_bytes());
        let r4 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(4, &[CURRENT_PROCESS_HANDLE], &[], &[], &init_in),
        );
        assert_eq!(r4.cmd_id, 4);
        assert_eq!(r4.result, ResultCode::SUCCESS);
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(11, &[CURRENT_PROCESS_HANDLE], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(101, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r126 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(126, &[], &[], &[], &[]),
        );
        assert_eq!(r126.result, ResultCode::SUCCESS);
        assert_eq!(&r126.raw_out[0..4], &0u32.to_le_bytes());

        // 1501 -> 1502 -> 1402 (GetNvidiaDriver -> pre-initialized nvdrv:gsv).
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(1501, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(1502, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r1402 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(1402, &[], &[], &[], &[]),
        );
        assert_eq!(r1402.result, ResultCode::SUCCESS);
        assert_eq!(r1402.move_handles.len(), 1);

        // Video decoder: 901 -> 905 -> 906 (non-zero version ok, zero rejected).
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(901, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(905, &[], &[], &[], &0u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut in906 = [0u8; 12];
        in906[4..12].copy_from_slice(&0x1_0000_0001u64.to_le_bytes());
        let r906 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(906, &[], &[], &[], &in906),
        );
        assert_eq!(r906.result, ResultCode::SUCCESS);
        // The context's CreateDecoder (1) hands out the codec session; raw words are refused.
        let video_ctx = resolve_move_session(&kernel, r906.move_handles[0]);
        let bad_create = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            video_ctx,
            &mut mem,
            &build_tipc_req(1, &[], &[], &[], &0u32.to_le_bytes()),
        );
        assert_eq!(bad_create.result, ResultCode::KERNEL_INVALID_COMBINATION);
        let create = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            video_ctx,
            &mut mem,
            &build_tipc_req(1, &[], &[], &[], &[]),
        );
        assert_eq!(create.result, ResultCode::SUCCESS);
        assert_eq!(create.move_handles.len(), 1);
        let codec = resolve_move_session(&kernel, create.move_handles[0]);
        let mut reg = [0u8; 16];
        reg[0..4].copy_from_slice(&7u32.to_le_bytes());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                codec,
                &mut mem,
                &build_tipc_req(311, &[], &[], &[], &reg),
            )
            .result,
            ResultCode::KERNEL_INVALID_STATE
        );
        in906[4..12].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(906, &[], &[], &[], &in906),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );

        // Allocate heap + mark GPU_ACCESSIBLE via SVC 0x80 for native image & syncpoint cache.
        let heap_va = kernel.page_table().heap_region().start;
        let resv = kernel
            .page_table_mut()
            .begin_heap_growth(ByteLen::new(0x100_0000), |_| {
                Some(viberden_types::GuestPAddr::new(0x8000_0000))
            })
            .unwrap();
        let receipt = crate::page_table::ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: viberden_memory_model::KernelZeroKind::HeapGrowthZero,
        };
        kernel
            .page_table_mut()
            .commit_heap_growth(resv, receipt)
            .unwrap();
        assert_eq!(
            kernel
                .dispatch_svc(
                    caller,
                    SvcRequest::SetGpuMemoryAttribute {
                        addr: heap_va,
                        size: ByteLen::new(0xF0_0000),
                        mask: MemoryAttribute::GPU_ACCESSIBLE,
                        value: MemoryAttribute::GPU_ACCESSIBLE,
                    },
                    None,
                )
                .result,
            ResultCode::SUCCESS
        );

        // Syncpoints: 201 -> 202 (ISyncpointSupervisor) -> 204 (BindSyncpointMemory).
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(201, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let sp_sess_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(202, &[], &[], &[], &[]),
        );
        assert_eq!(sp_sess_resp.result, ResultCode::SUCCESS);
        let sp_sess = resolve_move_session(&kernel, sp_sess_resp.move_handles[0]);
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                sp_sess,
                &mut mem,
                &build_tipc_req(1, &[], &[], &[], &[]),
            )
            .raw_out[0..4],
            63u32.to_le_bytes()
        );
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                sp_sess,
                &mut mem,
                &build_tipc_req(21, &[], &[], &[], &4u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let sp_id = service_set
            .nvdrv_state()
            .lock()
            .unwrap()
            .syncpoints_mut()
            .allocate_syncpoint()
            .unwrap();
        service_set
            .nvdrv_state()
            .lock()
            .unwrap()
            .syncpoints_mut()
            .increment_sync(sp_id, 5);
        let sp_q = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            sp_sess,
            &mut mem,
            &build_tipc_req(103, &[], &[], &[], &(!sp_id).to_le_bytes()),
        );
        assert_eq!(sp_q.result, ResultCode::SUCCESS);
        assert_eq!(&sp_q.raw_out[0..8], &5u64.to_le_bytes());

        // BindSyncpointMemory (204) with two KTransferMemory handles (0x1000 and 0x2000).
        let write_tm_h = match kernel
            .dispatch_svc(
                caller,
                SvcRequest::CreateTransferMemory {
                    addr: GuestVAddr::new(heap_va.get() + 0xF0_0000),
                    size: ByteLen::new(0x1000),
                    permission: MemoryPermission::READ_WRITE,
                },
                None,
            )
            .payload
        {
            SvcPayload::Handle(h) => h.raw(),
            _ => panic!("tm rw"),
        };
        let read_tm_h = match kernel
            .dispatch_svc(
                caller,
                SvcRequest::CreateTransferMemory {
                    addr: GuestVAddr::new(heap_va.get() + 0xF1_0000),
                    size: ByteLen::new(0x2000),
                    permission: MemoryPermission::READ,
                },
                None,
            )
            .payload
        {
            SvcPayload::Handle(h) => h.raw(),
            _ => panic!("tm ro"),
        };
        let mut bind_sp_in = [0u8; 24];
        bind_sp_in[0..4].copy_from_slice(&1u32.to_le_bytes());
        bind_sp_in[4..8].copy_from_slice(&0x1FFu32.to_le_bytes());
        bind_sp_in[8..16].copy_from_slice(&0x1000u64.to_le_bytes());
        bind_sp_in[16..24].copy_from_slice(&0x2000u64.to_le_bytes());
        let r204 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(204, &[write_tm_h, read_tm_h], &[], &[], &bind_sp_in),
        );
        assert_eq!(r204.result, ResultCode::SUCCESS);
        assert_eq!(r204.move_handles.len(), 2);
        let ro_hdr = mem.read_raw(heap_va.get() + 0xF1_0000, 0x48);
        assert_eq!(&ro_hdr[0..4], &1u32.to_le_bytes());
        assert_eq!(&ro_hdr[8..12], &191u32.to_le_bytes());
        assert_eq!(&ro_hdr[0x40..0x48], &u64::MAX.to_le_bytes());

        // GPU context + native image + window alias pool + IVi2Session presentation!
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(401, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(402, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // 1920x1080 RGBA8888 block_height_log2=7 (128px), pitch=120 GOBs (1920px).
        let mut img_pref = [0u32; 16];
        img_pref[1] = 1;
        img_pref[2] = (1920 - 1) | ((1080 - 1) << 16);
        img_pref[4] = 7;
        img_pref[5] = 120;
        img_pref[6] = 1;
        img_pref[7] = 1;
        let reqs = calculate_native_image_requirements(&img_pref, 1).expect("reqs");
        assert_eq!(reqs.alignment, 4096);
        assert!(reqs.size <= 0xE0_0000);

        let mut create_mem_in = [0u8; 12];
        create_mem_in[0..4].copy_from_slice(&0u32.to_le_bytes());
        create_mem_in[4..12].copy_from_slice(&reqs.size.to_le_bytes());
        let mem_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(111, &[], &[], &[], &create_mem_in),
        );
        assert_eq!(mem_resp.result, ResultCode::SUCCESS);
        let native_mem_id = u32::from_le_bytes(mem_resp.raw_out[0..4].try_into().unwrap());

        let mut bind_mem_in = [0u8; 36];
        bind_mem_in[0..4].copy_from_slice(&native_mem_id.to_le_bytes());
        bind_mem_in[4..12].copy_from_slice(&heap_va.get().to_le_bytes());
        bind_mem_in[12..20].copy_from_slice(&reqs.size.to_le_bytes());
        bind_mem_in[20..28].copy_from_slice(&2u64.to_le_bytes()); // GPU_ACCESSIBLE check
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(114, &[], &[], &[], &bind_mem_in),
            )
            .result,
            ResultCode::SUCCESS
        );

        let mut create_img_in = Vec::with_capacity(72);
        for w in img_pref {
            create_img_in.extend_from_slice(&w.to_le_bytes());
        }
        create_img_in.extend_from_slice(&1u32.to_le_bytes());
        create_img_in.extend_from_slice(&native_mem_id.to_le_bytes());
        let img_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(429, &[], &[], &[], &create_img_in),
        );
        assert_eq!(img_resp.result, ResultCode::SUCCESS);
        let img_id = u32::from_le_bytes(img_resp.raw_out[0..4].try_into().unwrap());

        let mut pool_in = [0u8; 8];
        pool_in[0..4].copy_from_slice(&img_id.to_le_bytes());
        pool_in[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(315, &[], &[], &[], &pool_in),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Open IVi2Session (301 -> 305) and test cmds 101, 103, 106 (handheld/docked), 201, 251, 212, 229, 53.
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(301, &[], &[], &[], &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let vi2_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(305, &[], &[], &[], &0x0003_0002_0000u64.to_le_bytes()),
        );
        assert_eq!(vi2_resp.result, ResultCode::SUCCESS);
        let vi2_sess = resolve_move_session(&kernel, vi2_resp.move_handles[0]);

        let mut open_disp_in = [0u8; 12];
        open_disp_in[0..8].copy_from_slice(&DEFAULT_DISPLAY_NAME_U64.to_le_bytes());
        open_disp_in[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                vi2_sess,
                &mut mem,
                &build_tipc_req(101, &[], &[], &[], &open_disp_in),
            )
            .result,
            ResultCode::SUCCESS
        );

        // Cmd 103 (QueryDisplayRefreshRate) -> 60 Hz.
        let r103 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            vi2_sess,
            &mut mem,
            &build_tipc_req(103, &[], &[], &[], &DEFAULT_DISPLAY_NAME_U64.to_le_bytes()),
        );
        assert_eq!(r103.result, ResultCode::SUCCESS);
        assert_eq!(&r103.raw_out[0..4], &60u32.to_le_bytes());

        // Cmd 106 (GetBufferMaxResolution): 2 in handheld, 4 in docked.
        let r106_hh = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            vi2_sess,
            &mut mem,
            &build_tipc_req(106, &[], &[], &[], &DEFAULT_DISPLAY_NAME_U64.to_le_bytes()),
        );
        assert_eq!(&r106_hh.raw_out[0..8], &2u64.to_le_bytes());
        service_set.set_operation_mode(OperationMode::Docked);
        let r106_dock = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            vi2_sess,
            &mut mem,
            &build_tipc_req(106, &[], &[], &[], &DEFAULT_DISPLAY_NAME_U64.to_le_bytes()),
        );
        assert_eq!(&r106_dock.raw_out[0..8], &4u64.to_le_bytes());

        // Register client state, bind display, query availability (capped at 2 bits!).
        let token = 0x1234_5678u64;
        let mut reg_in = [0u8; 16];
        reg_in[0..8].copy_from_slice(&token.to_le_bytes());
        reg_in[8..12].copy_from_slice(&2u32.to_le_bytes());
        reg_in[12..16].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                vi2_sess,
                &mut mem,
                &build_tipc_req(201, &[], &[], &[], &reg_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        let mut bind_disp_in = [0u8; 16];
        bind_disp_in[0..8].copy_from_slice(&token.to_le_bytes());
        bind_disp_in[8..16].copy_from_slice(&DEFAULT_DISPLAY_NAME_U64.to_le_bytes());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                vi2_sess,
                &mut mem,
                &build_tipc_req(251, &[], &[], &[], &bind_disp_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        let avail0 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            vi2_sess,
            &mut mem,
            &build_tipc_req(212, &[], &[], &[], &token.to_le_bytes()),
        );
        assert_eq!(avail0.result, ResultCode::SUCCESS);
        // Capped at 2 slots (0b11 = 3).
        assert_eq!(&avail0.raw_out[0..8], &0b11u64.to_le_bytes());

        // Present 2 frames with an unsatisfied future syncpoint threshold (100 > 5) -> cap hits 0!
        kernel.advance_ticks(123_456);
        let mut present_in = [0u8; 96];
        present_in[0..8].copy_from_slice(&token.to_le_bytes());
        present_in[8] = 0; // slot 0
        present_in[12..16].copy_from_slice(&img_id.to_le_bytes());
        present_in[20..24].copy_from_slice(&img_pref[2].to_le_bytes());
        present_in[24..28].copy_from_slice(&3u32.to_le_bytes()); // layout = 3
        present_in[64..68].copy_from_slice(&1u32.to_le_bytes()); // recorder 1 -> index 0
        present_in[80..84].copy_from_slice(&(!sp_id).to_le_bytes());
        present_in[88..92].copy_from_slice(&100u32.to_le_bytes()); // unsatisfied
        let p0 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            vi2_sess,
            &mut mem,
            &build_tipc_req(229, &[], &[], &[], &present_in),
        );
        assert_eq!(p0.result, ResultCode::SUCCESS);
        assert_eq!(&p0.raw_out[0..8], &0b10u64.to_le_bytes()); // 1 slot left
        assert_eq!(presented_frames.load(Ordering::Relaxed), 1);

        present_in[8] = 1; // slot 1
        let p1 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            vi2_sess,
            &mut mem,
            &build_tipc_req(229, &[], &[], &[], &present_in),
        );
        assert_eq!(p1.result, ResultCode::SUCCESS);
        assert_eq!(&p1.raw_out[0..8], &0u64.to_le_bytes()); // 2 outstanding -> cap reached!
        assert_eq!(presented_frames.load(Ordering::Relaxed), 2);

        // Cmd 53 (GetRecordedTimestamps) returns the tick recorded on slot 0.
        let mut ts_in = [0u8; 20];
        ts_in[0..4].copy_from_slice(&0u32.to_le_bytes());
        ts_in[4..12].copy_from_slice(&0b11u64.to_le_bytes());
        ts_in[12..20].copy_from_slice(&4u64.to_le_bytes());
        let b_ts = [BufferDescriptorABW {
            size: 32,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let r53 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            vi2_sess,
            &mut mem,
            &build_tipc_req(53, &[], &[], &b_ts, &ts_in),
        );
        assert_eq!(r53.result, ResultCode::SUCCESS);
        assert_eq!(&r53.raw_out[0..4], &16u32.to_le_bytes());
        let ts_bytes = mem.read_raw(BUF_B0_VA, 16);
        assert_eq!(&ts_bytes[0..8], &123_456u64.to_le_bytes());
        assert_eq!(&ts_bytes[8..16], &123_456u64.to_le_bytes());

        // IGpuSession + IGpuWorker batched sparse remap (cmds 497, 33, 434, 41, 12, 21, 22, 101, 214, 216).
        let gpu_sess_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gsv_sess,
            &mut mem,
            &build_tipc_req(497, &[], &[], &[], &4u64.to_le_bytes()),
        );
        assert_eq!(gpu_sess_resp.result, ResultCode::SUCCESS);
        let gpu_sess = resolve_move_session(&kernel, gpu_sess_resp.move_handles[0]);
        let as_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gpu_sess,
            &mut mem,
            &build_tipc_req(33, &[], &[], &[], &0u32.to_le_bytes()),
        );
        assert_eq!(as_resp.result, ResultCode::SUCCESS);
        let as_id = u32::from_le_bytes(as_resp.raw_out[0..4].try_into().unwrap());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gsv_sess,
                &mut mem,
                &build_tipc_req(434, &[], &[], &[], &as_id.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let part_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gpu_sess,
            &mut mem,
            &build_tipc_req(203, &[], &[], &[], &as_id.to_le_bytes()),
        );
        assert_eq!(part_resp.result, ResultCode::SUCCESS);
        let user_va_begin = u64::from_le_bytes(part_resp.raw_out[8..16].try_into().unwrap());
        let dev_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gpu_sess,
            &mut mem,
            &build_tipc_req(41, &[], &[], &[], &[0u8; 24]),
        );
        let dev_id = u32::from_le_bytes(dev_resp.raw_out[0..4].try_into().unwrap());
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gpu_sess,
                &mut mem,
                &build_tipc_req(12, &[], &[], &[], &0u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                gpu_sess,
                &mut mem,
                &build_tipc_req(21, &[], &[], &[], &0u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let worker_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            gpu_sess,
            &mut mem,
            &build_tipc_req(22, &[], &[], &[], &[]),
        );
        let worker_sess = resolve_move_session(&kernel, worker_resp.move_handles[0]);

        let mut reg_mem = [0u8; 24];
        reg_mem[0..8].copy_from_slice(&heap_va.get().to_le_bytes());
        reg_mem[8..16].copy_from_slice(&(heap_va.get() + 0x2_0000 - 1).to_le_bytes());
        reg_mem[20] = u8::try_from(dev_id).unwrap();
        let wmem_resp = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            worker_sess,
            &mut mem,
            &build_tipc_req(101, &[], &[], &[], &reg_mem),
        );
        assert_eq!(wmem_resp.result, ResultCode::SUCCESS);
        let wmem_id = u32::from_le_bytes(wmem_resp.raw_out[0..4].try_into().unwrap());

        let sparse_va = (user_va_begin + 0x20_0000) & !0xFFFF;
        let mut sp_reg = [0u8; 40];
        sp_reg[0..4].copy_from_slice(&as_id.to_le_bytes());
        sp_reg[4..12].copy_from_slice(&sparse_va.to_le_bytes());
        sp_reg[12..20].copy_from_slice(&(sparse_va + 0x2_0000 - 1).to_le_bytes());
        sp_reg[20] = 12; // 4K page shift
        sp_reg[28] = u8::try_from(dev_id).unwrap();
        assert_eq!(
            send_tipc(
                &mut router,
                &mut kernel,
                caller,
                worker_sess,
                &mut mem,
                &build_tipc_req(214, &[], &[], &[], &sp_reg),
            )
            .result,
            ResultCode::SUCCESS
        );

        // ExecuteSparseMapRequests (cmd 216) with 2 batched entries.
        let mut batch = vec![0u8; 80];
        for i in 0..2u64 {
            let off = usize::try_from(i * 40).unwrap();
            batch[off..off + 8].copy_from_slice(&(sparse_va + i * 0x1_0000).to_le_bytes());
            batch[off + 8..off + 16].copy_from_slice(&0x1_0000u64.to_le_bytes());
            batch[off + 17] = 1; // cacheable
            batch[off + 19] = 0x06; // kind
            batch[off + 20] = 0x06; // fallback_kind
            batch[off + 24..off + 28].copy_from_slice(&wmem_id.to_le_bytes());
            batch[off + 32..off + 40].copy_from_slice(&(i * 0x1_0000).to_le_bytes());
        }
        mem.write_raw(BUF_A0_VA, &batch);
        let a_sp = [BufferDescriptorABW {
            size: 80,
            address: BUF_A0_VA,
            flags: 0,
        }];
        let b_sp = [BufferDescriptorABW {
            size: 2,
            address: BUF_B0_VA,
            flags: 0,
        }];
        let mut exec_in = [0u8; 28];
        exec_in[0..8].copy_from_slice(&2u64.to_le_bytes());
        exec_in[8..12].copy_from_slice(&as_id.to_le_bytes());
        exec_in[12..20].copy_from_slice(&40u64.to_le_bytes());
        let r216 = send_tipc(
            &mut router,
            &mut kernel,
            caller,
            worker_sess,
            &mut mem,
            &build_tipc_req(216, &[], &a_sp, &b_sp, &exec_in),
        );
        assert_eq!(r216.result, ResultCode::SUCCESS);
        assert_eq!(&r216.raw_out[0..8], &2u64.to_le_bytes());
        assert_eq!(mem.read_raw(BUF_B0_VA, 2), vec![0x06, 0x06]);
    }

    #[test]
    fn vi2_slot_diag_tracks_slots_queued_lag_waiter_and_empty_polls() {
        let diag = Arc::new(crate::services::vi::Vi2SlotDiagAtomics::default());
        let active = Arc::new(AtomicBool::new(false));
        let completed = Arc::new(AtomicU64::new(0));
        let nvdrv = Arc::new(Mutex::new(NvDrvState::new()));
        let mut shared = Vi2SharedState::new(active, completed, Arc::clone(&diag));
        let slot_a = 0usize;
        let slot_b = 1usize;
        shared.client_states[0].token = 1;
        shared.client_states[0].available_notification = 3;
        shared.client_states[0].queued[slot_a] = Some(QueuedVi2Slot {
            fence: None,
            release_tick: 100,
            frame_number: 10,
        });
        shared.client_states[0].queued[slot_b] = Some(QueuedVi2Slot {
            fence: None,
            release_tick: 200,
            frame_number: 11,
        });
        diag.record_slot(slot_a);
        diag.record_slot(slot_b);
        diag.record_queued_count(2);
        diag.record_poll_zero_avail();

        let _ = shared.refresh_released_buffers_at(150, &nvdrv, true);
        let snap = diag.snapshot();
        assert_eq!(snap.slots_registered, 2);
        assert_eq!(snap.max_queued, 2);
        assert_eq!(snap.releases_total, 1);
        assert_eq!(snap.releases_with_waiter, 1);
        assert_eq!(snap.releases_by_queued, [0, 1, 0, 0]);
        assert_eq!(snap.releases_by_lag, [0, 1, 0, 0]);
        assert_eq!(snap.polls_zero_avail, 1);
    }
}
