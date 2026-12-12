//! Horizon OS `set:sys` and `set` pure Layer 1 services (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - [`SystemSettingsServer`] (`set:sys::ISystemSettingsServer`): `GetFirmwareVersion` (3),
//!   `GetFirmwareVersion2` (4), `GetColorSetId` (23), `GetSerialNumber` (68).
//! - [`SettingsServer`] (`set::ISettingsServer`): `GetLanguageCode` (0),
//!   `GetAvailableLanguageCodes` (1), `GetRegionCode` (4).

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Exact wire byte size of `SetSysFirmwareVersion` (`0x100` bytes).
pub const FIRMWARE_VERSION_SIZE: usize = 0x100;
/// Exact wire byte size of `SerialNumber` (`0x18` bytes).
pub const SERIAL_NUMBER_SIZE: usize = 0x18;
/// Horizon OS pre-4.0 maximum number of language codes returned by `GetAvailableLanguageCodes` (15).
pub const PRE_4_0_MAX_LANGUAGE_CODES: usize = 15;
/// Canonical `"en-US"` 8-byte Horizon OS language code (`0x0000_0053_552D_6E65`).
pub const LANG_EN_US: u64 = 0x0000_0053_552D_6E65;

/// Canonical Horizon OS available language codes (first 15 match pre-4.0 `GetAvailableLanguageCodes`).
pub const AVAILABLE_LANGUAGE_CODES: &[u64; 17] = &[
    encode_lang_code(*b"ja\0\0\0\0\0\0"),
    encode_lang_code(*b"en-US\0\0\0"),
    encode_lang_code(*b"fr\0\0\0\0\0\0"),
    encode_lang_code(*b"de\0\0\0\0\0\0"),
    encode_lang_code(*b"it\0\0\0\0\0\0"),
    encode_lang_code(*b"es\0\0\0\0\0\0"),
    encode_lang_code(*b"zh-CN\0\0\0"),
    encode_lang_code(*b"ko\0\0\0\0\0\0"),
    encode_lang_code(*b"nl\0\0\0\0\0\0"),
    encode_lang_code(*b"pt\0\0\0\0\0\0"),
    encode_lang_code(*b"ru\0\0\0\0\0\0"),
    encode_lang_code(*b"zh-TW\0\0\0"),
    encode_lang_code(*b"en-GB\0\0\0"),
    encode_lang_code(*b"fr-CA\0\0\0"),
    encode_lang_code(*b"es-419\0\0"),
    encode_lang_code(*b"zh-Hans\0"),
    encode_lang_code(*b"zh-Hant\0"),
];

const fn encode_lang_code(bytes: [u8; 8]) -> u64 {
    u64::from_le_bytes(bytes)
}

/// Horizon OS UI color theme (`set:sys::GetColorSetId`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorSetId {
    /// Light theme (`0`).
    BasicWhite = 0,
    /// Dark theme (`1`).
    BasicBlack = 1,
}

/// Horizon OS system region code (`set::GetRegionCode`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SystemRegionCode {
    /// Japan (`0`).
    Japan = 0,
    /// Americas / USA (`1`).
    Usa = 1,
    /// Europe (`2`).
    Europe = 2,
    /// Australia (`3`).
    Australia = 3,
    /// Hong Kong / Taiwan / Korea (`4`).
    HongKongTaiwanKorea = 4,
    /// China (`5`).
    China = 5,
}

/// Deterministic firmware version metadata returned by `GetFirmwareVersion` / `GetFirmwareVersion2`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FirmwareVersion {
    /// Major version (e.g. `19`).
    pub major: u8,
    /// Minor version (e.g. `0`).
    pub minor: u8,
    /// Micro version (e.g. `1`).
    pub micro: u8,
    /// Revision major (e.g. `1`).
    pub revision_major: u8,
    /// Revision minor (zeroed by `GetFirmwareVersion` cmd 3, preserved by `GetFirmwareVersion2` cmd 4).
    pub revision_minor: u8,
    /// Platform tag (`"NX"`).
    pub platform: &'static str,
    /// Deterministic ASCII hex version hash.
    pub version_hash: &'static str,
    /// Display version string (e.g. `"19.0.1"`).
    pub display_version: &'static str,
    /// Display title string (e.g. `"NintendoSDK Firmware for NX 19.0.1-1.0"`).
    pub display_title: &'static str,
}

impl Default for FirmwareVersion {
    fn default() -> Self {
        Self {
            major: 19,
            minor: 0,
            micro: 1,
            revision_major: 1,
            revision_minor: 0,
            platform: "NX",
            version_hash: "00000000000000000000000000000000",
            display_version: "19.0.1",
            display_title: "NintendoSDK Firmware for NX 19.0.1-1.0",
        }
    }
}

impl FirmwareVersion {
    /// Encodes this firmware version into its exact `0x100`-byte Horizon OS wire format.
    #[must_use]
    pub fn encode(&self, zero_revision_minor: bool) -> [u8; FIRMWARE_VERSION_SIZE] {
        let mut out = [0u8; FIRMWARE_VERSION_SIZE];
        out[0x00] = self.major;
        out[0x01] = self.minor;
        out[0x02] = self.micro;
        out[0x03] = 0;
        out[0x04] = self.revision_major;
        out[0x05] = if zero_revision_minor {
            0
        } else {
            self.revision_minor
        };
        write_padded_ascii(&mut out, 0x08, 0x20, self.platform);
        write_padded_ascii(&mut out, 0x28, 0x40, self.version_hash);
        write_padded_ascii(&mut out, 0x68, 0x18, self.display_version);
        write_padded_ascii(&mut out, 0x80, 0x80, self.display_title);
        out
    }
}

fn write_padded_ascii(dst: &mut [u8], offset: usize, max_len: usize, text: &str) {
    let bytes = text.as_bytes();
    let copy_len = bytes.len().min(max_len);
    if let (Some(src), Some(target)) = (
        bytes.get(..copy_len),
        dst.get_mut(offset..offset.saturating_add(copy_len)),
    ) {
        target.copy_from_slice(src);
    }
}

/// Static command table for `set:sys::ISystemSettingsServer`.
pub const SET_SYS_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetFirmwareVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetFirmwareVersion2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "GetColorSetId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 68,
        name: "GetSerialNumber",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `set::ISettingsServer`.
pub const SET_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetLanguageCode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetAvailableLanguageCodes",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetRegionCode",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `set:sys::ISystemSettingsServer` service handler.
#[derive(Debug, Clone)]
pub struct SystemSettingsServer {
    firmware: FirmwareVersion,
    color_set: ColorSetId,
    serial_number: [u8; SERIAL_NUMBER_SIZE],
}

impl Default for SystemSettingsServer {
    fn default() -> Self {
        Self::new()
    }
}

impl SystemSettingsServer {
    /// Creates a `set:sys` server with deterministic default firmware, dark theme, and serial.
    #[must_use]
    pub fn new() -> Self {
        Self::with_config(
            FirmwareVersion::default(),
            ColorSetId::BasicBlack,
            "XAW10000000000",
        )
    }

    /// Creates a `set:sys` server with explicit firmware version, color set, and serial string.
    #[must_use]
    pub fn with_config(firmware: FirmwareVersion, color_set: ColorSetId, serial: &str) -> Self {
        let mut serial_number = [0u8; SERIAL_NUMBER_SIZE];
        write_padded_ascii(&mut serial_number, 0, SERIAL_NUMBER_SIZE, serial);
        Self {
            firmware,
            color_set,
            serial_number,
        }
    }

    fn handle_get_firmware_version(
        &self,
        req: &IpcRequest<'_>,
        zero_revision_minor: bool,
    ) -> IpcResponse {
        let Some(&cap) = req.buffer_c_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if cap < FIRMWARE_VERSION_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let encoded = self.firmware.encode(zero_revision_minor);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: Vec::new(),
            out_buffers_c: vec![(0, encoded.to_vec())],
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for SystemSettingsServer {
    fn service_name(&self) -> &'static str {
        "set:sys"
    }

    fn interface_name(&self) -> &'static str {
        "set:sys::ISystemSettingsServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SET_SYS_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            3 => self.handle_get_firmware_version(req, true),
            4 => self.handle_get_firmware_version(req, false),
            23 => IpcResponse::ok_raw((self.color_set as u32).to_le_bytes().to_vec()),
            68 => IpcResponse::ok_raw(self.serial_number.to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `set::ISettingsServer` service handler.
#[derive(Debug, Clone)]
pub struct SettingsServer {
    language_code: u64,
    region_code: SystemRegionCode,
}

impl Default for SettingsServer {
    fn default() -> Self {
        Self::new()
    }
}

impl SettingsServer {
    /// Creates a `set` server defaulting to `en-US` and `SystemRegionCode::Usa`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            language_code: LANG_EN_US,
            region_code: SystemRegionCode::Usa,
        }
    }

    /// Creates a `set` server with explicit language and region codes.
    #[must_use]
    pub const fn with_config(language_code: u64, region_code: SystemRegionCode) -> Self {
        Self {
            language_code,
            region_code,
        }
    }

    fn handle_get_available_language_codes(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_c_lens.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let max_slots = cap / 8;
        let count = max_slots.min(PRE_4_0_MAX_LANGUAGE_CODES);
        let Some(byte_len) = count.checked_mul(8) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let mut out_buf = Vec::with_capacity(byte_len);
        if let Some(codes) = AVAILABLE_LANGUAGE_CODES.get(..count) {
            for &code in codes {
                out_buf.extend_from_slice(&code.to_le_bytes());
            }
        }
        let Ok(count_i32) = i32::try_from(count) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: count_i32.to_le_bytes().to_vec(),
            out_buffers_b: Vec::new(),
            out_buffers_c: vec![(0, out_buf)],
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for SettingsServer {
    fn service_name(&self) -> &'static str {
        "set"
    }

    fn interface_name(&self) -> &'static str {
        "set::ISettingsServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        SET_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok_raw(self.language_code.to_le_bytes().to_vec()),
            1 => Self::handle_get_available_language_codes(req),
            4 => IpcResponse::ok_raw((self.region_code as u32).to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::IpcRouter;
    use crate::ipc::wire::BufferDescriptorC;
    use crate::services::test_harness::{
        BUF_C0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    fn set_sys_firmware_version_and_revision_minor_semantics() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let custom_fw = FirmwareVersion {
            revision_minor: 7,
            ..FirmwareVersion::default()
        };
        router
            .registry_mut()
            .register("set:sys", move || {
                Box::new(SystemSettingsServer::with_config(
                    custom_fw.clone(),
                    ColorSetId::BasicBlack,
                    "XAW10000000000",
                ))
            })
            .expect("register set:sys");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "set:sys");
        let mut mem = MockGuestMem::new();

        // Short buffer C (< 0x100) rejected with KERNEL_INVALID_SIZE.
        let short_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 0x80,
        };
        let req = build_cmif_req(false, &[], &[], &[], &[], &[short_c], 3, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::KERNEL_INVALID_SIZE);

        // Cmd 3 GetFirmwareVersion zeroes revision_minor (byte 0x05 == 0).
        let ok_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: u16::try_from(FIRMWARE_VERSION_SIZE).expect("fits u16"),
        };
        let req = build_cmif_req(false, &[], &[], &[], &[], &[ok_c], 3, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let fw1 = mem.read_raw(BUF_C0_VA, FIRMWARE_VERSION_SIZE);
        assert_eq!(fw1[0x00], 19);
        assert_eq!(fw1[0x01], 0);
        assert_eq!(fw1[0x02], 1);
        assert_eq!(fw1[0x04], 1);
        assert_eq!(fw1[0x05], 0);
        assert_eq!(&fw1[0x08..0x0B], b"NX\0");
        assert_eq!(fw1[0x48], 0);
        assert_eq!(&fw1[0x68..0x6F], b"19.0.1\0");

        // Cmd 4 GetFirmwareVersion2 preserves revision_minor (byte 0x05 == 7).
        let req = build_cmif_req(false, &[], &[], &[], &[], &[ok_c], 4, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let fw2 = mem.read_raw(BUF_C0_VA, FIRMWARE_VERSION_SIZE);
        assert_eq!(fw2[0x05], 7);

        // Cmd 23 GetColorSetId -> BasicBlack (1).
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 23, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(resp.raw_out[..4].try_into().expect("u32")),
            ColorSetId::BasicBlack as u32
        );

        // Cmd 68 GetSerialNumber -> 0x18 bytes starting with "XAW10000000000\0".
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 68, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(&resp.raw_out[..15], b"XAW10000000000\0");
    }

    #[test]
    fn set_language_available_codes_and_region() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("set", || Box::new(SettingsServer::new()))
            .expect("register set");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "set");
        let mut mem = MockGuestMem::new();

        // Cmd 0 GetLanguageCode -> LANG_EN_US.
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(resp.raw_out[..8].try_into().expect("u64")),
            LANG_EN_US
        );

        // Cmd 1 GetAvailableLanguageCodes with room for 20 codes -> capped at 15.
        let big_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 20 * 8,
        };
        let req = build_cmif_req(false, &[], &[], &[], &[], &[big_c], 1, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[..4].try_into().expect("i32")),
            15
        );
        let raw_codes = mem.read_raw(BUF_C0_VA, 15 * 8);
        let second_code = u64::from_le_bytes(raw_codes[8..16].try_into().expect("u64"));
        assert_eq!(second_code, LANG_EN_US);

        // Cmd 1 with partial buffer (3 slots = 24 bytes) -> returns 3.
        let small_c = BufferDescriptorC {
            address: BUF_C0_VA,
            size: 24,
        };
        let req = build_cmif_req(false, &[], &[], &[], &[], &[small_c], 1, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(resp.raw_out[..4].try_into().expect("i32")),
            3
        );

        // Cmd 4 GetRegionCode -> Usa (1).
        let req = build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[]);
        let resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &req);
        assert_eq!(resp.result, ResultCode::SUCCESS);
        assert_eq!(
            u32::from_le_bytes(resp.raw_out[..4].try_into().expect("u32")),
            SystemRegionCode::Usa as u32
        );
    }
}
