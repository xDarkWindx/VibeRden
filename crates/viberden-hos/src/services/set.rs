//! Horizon OS `set:sys` and `set` pure Layer 1 services (`#![forbid(unsafe_code)]`).
//!
//! Implements:
//! - [`SystemSettingsServer`] (`set:sys::ISystemSettingsServer`): `GetFirmwareVersion` (3),
//!   `GetFirmwareVersion2` (4), `GetColorSetId` (23), `GetSerialNumber` (68).
//! - [`SettingsServer`] (`set::ISettingsServer`): `GetLanguageCode` (0),
//!   `GetAvailableLanguageCodes` (1), `GetRegionCode` (4).

use std::sync::{Arc, Mutex};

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
/// Canonical `"pt-BR"` 8-byte Horizon OS language code (`BrazilianPortuguese`, 18th HOS language).
pub const LANG_PT_BR: u64 = encode_lang_code(*b"pt-BR\0\0\0");
/// Settings module `ResultInvalidLanguage` (`module = 105, desc = 625`).
pub const SET_INVALID_LANGUAGE: ResultCode = match ResultCode::from_parts(105, 625) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};
/// Default keyboard layout (`EnglishUs = 1`).
pub const DEFAULT_KEYBOARD_LAYOUT: u32 = 1;
/// Maximum valid `KeyboardLayout` discriminant (`ChineseTraditional = 14`).
const MAX_KEYBOARD_LAYOUT: u32 = 14;
/// Exact wire byte size of `nn::kpr::KeyCodeMap` (`0x1000` bytes).
pub const KEY_CODE_MAP_SIZE: usize = 0x1000;
/// Exact wire byte size of `DeviceNickName` (`0x80` bytes).
pub const DEVICE_NICKNAME_SIZE: usize = 0x80;
/// Exact wire byte size of `EulaVersion` (`0x30` bytes).
pub const EULA_VERSION_SIZE: usize = 0x30;
/// Exact wire byte size of `TvSettings` (`0x20` bytes).
pub const TV_SETTINGS_SIZE: usize = 0x20;
/// Exact wire byte size of `BatteryLot` (`0x18` bytes).
pub const BATTERY_LOT_SIZE: usize = 0x18;
/// Exact wire byte size of `RebootlessSystemUpdateVersion` (`0x40` bytes).
pub const REBOOTLESS_UPDATE_VERSION_SIZE: usize = 0x40;
/// Exact wire byte size of `TimeZone::LocationName` (`0x24` bytes).
pub const TIMEZONE_LOCATION_NAME_SIZE: usize = 0x24;
/// Settings module `ResultNullPointer` (`module = 105, desc = 1261`).
pub const SET_NULL_POINTER: ResultCode = match ResultCode::from_parts(105, 1261) {
    Some(rc) => rc,
    None => ResultCode::KERNEL_INVALID_ARGUMENT,
};

/// Canonical Horizon OS available language codes (18 languages; first 15 match pre-4.0
/// `GetAvailableLanguageCodes`).
pub const AVAILABLE_LANGUAGE_CODES: &[u64; 18] = &[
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
    LANG_PT_BR,
];

/// Resolves a BCP-47 language tag (e.g. `"en-US"`, `"pt-BR"`, `"ja"`, `"zh-Hans"`) to its
/// 8-byte Horizon OS language code from [`AVAILABLE_LANGUAGE_CODES`].
#[must_use]
pub fn language_code_from_bcp47(tag: &str) -> Option<u64> {
    let idx = match tag {
        "ja" => 0,
        "en-US" => 1,
        "fr" => 2,
        "de" => 3,
        "it" => 4,
        "es" => 5,
        "zh-CN" => 6,
        "ko" => 7,
        "nl" => 8,
        "pt" => 9,
        "ru" => 10,
        "zh-TW" => 11,
        "en-GB" => 12,
        "fr-CA" => 13,
        "es-419" => 14,
        "zh-Hans" => 15,
        "zh-Hant" => 16,
        "pt-BR" => 17,
        _ => return None,
    };
    AVAILABLE_LANGUAGE_CODES.get(idx).copied()
}

const fn encode_lang_code(bytes: [u8; 8]) -> u64 {
    u64::from_le_bytes(bytes)
}

/// Horizon OS UI color theme (`set:sys::GetColorSetId` / `SetColorSetId`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum ColorSetId {
    /// Light theme (`0`).
    BasicWhite = 0,
    /// Dark theme (`1`).
    BasicBlack = 1,
}

impl ColorSetId {
    /// Decodes a raw `u32` wire value into [`ColorSetId`].
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::BasicWhite),
            1 => Some(Self::BasicBlack),
            _ => None,
        }
    }
}

/// Horizon OS system region code (`set::GetRegionCode`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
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

impl SystemRegionCode {
    /// Maps a canonical session region tag (including `"korea"` and `"taiwan"` ->
    /// [`Self::HongKongTaiwanKorea`]) to its Horizon OS [`SystemRegionCode`].
    #[must_use]
    pub fn from_locale_name(name: &str) -> Option<Self> {
        match name {
            "japan" => Some(Self::Japan),
            "usa" => Some(Self::Usa),
            "europe" => Some(Self::Europe),
            "australia" => Some(Self::Australia),
            "china" => Some(Self::China),
            "korea" | "taiwan" | "hong-kong-taiwan-korea" => Some(Self::HongKongTaiwanKorea),
            _ => None,
        }
    }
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
        cmd_id: 0,
        name: "SetLanguageCode",
        status: ServiceCmdStatus::Implemented,
    },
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
        cmd_id: 7,
        name: "GetLockScreenFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "SetLockScreenFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "GetEulaVersions",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "SetEulaVersions",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "GetColorSetId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "SetColorSetId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 35,
        name: "GetVibrationMasterVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 36,
        name: "SetVibrationMasterVolume",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 37,
        name: "GetSettingsItemValueSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 38,
        name: "GetSettingsItemValue",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 39,
        name: "GetTvSettings",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 40,
        name: "SetTvSettings",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 43,
        name: "GetAudioOutputMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 44,
        name: "SetAudioOutputMode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 45,
        name: "GetSpeakerAutoMuteFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 46,
        name: "SetSpeakerAutoMuteFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 47,
        name: "GetQuestFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 48,
        name: "SetQuestFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 53,
        name: "GetDeviceTimeZoneLocationName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 54,
        name: "SetDeviceTimeZoneLocationName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 62,
        name: "GetDebugModeFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 63,
        name: "GetPrimaryAlbumStorage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 64,
        name: "SetPrimaryAlbumStorage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 67,
        name: "GetBatteryLot",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 68,
        name: "GetSerialNumber",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 77,
        name: "GetDeviceNickName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 79,
        name: "GetProductModel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 90,
        name: "GetMiiAuthorId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 99,
        name: "GetBatteryPercentageFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "SetBatteryPercentageFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 136,
        name: "GetKeyboardLayout",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 137,
        name: "SetKeyboardLayout",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 149,
        name: "GetRebootlessSystemUpdateVersion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 183,
        name: "GetPlatformRegion",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 187,
        name: "GetTouchScreenMode",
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
        cmd_id: 2,
        name: "MakeLanguageCode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetAvailableLanguageCodeCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetRegionCode",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetAvailableLanguageCodes2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "GetAvailableLanguageCodeCount2",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GetKeyCodeMap",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "GetQuestFlag",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "GetKeyCodeMap2",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "GetDeviceNickName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GetKeyCodeMapByPort",
        status: ServiceCmdStatus::StubOk,
    },
];

/// Mutable per-session `set:sys` settings state shared across `set:sys` client sessions.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct SystemSettingsState {
    /// Active UI color theme (`BasicBlack` by default).
    pub color_set: ColorSetId,
    /// Lock screen enabled flag.
    pub lock_screen_flag: bool,
    /// Master vibration volume (`0.0..=1.0`, default `1.0`).
    pub vibration_master_volume: f32,
    /// Speaker auto-mute on headphone removal flag.
    pub speaker_auto_mute_flag: bool,
    /// Retail (`0`) vs kiosk (`1`) quest flag.
    pub quest_flag: u8,
    /// Show battery percentage flag.
    pub battery_percentage_flag: bool,
    /// Active keyboard layout discriminant (`DEFAULT_KEYBOARD_LAYOUT = 1`).
    pub keyboard_layout: u32,
    /// Active system language code (`LANG_EN_US` by default).
    pub language_code: u64,
    /// Stored EULA version records (`0x30` bytes each).
    pub eula_versions: Vec<[u8; EULA_VERSION_SIZE]>,
    /// TV settings struct (`0x20` bytes).
    pub tv_settings: [u8; TV_SETTINGS_SIZE],
    /// Audio output modes indexed by `AudioOutputModeTarget` (`0..=5`).
    pub audio_output_modes: [u32; 6],
    /// Device timezone location name (`0x24` bytes, `"UTC"` by default).
    pub device_time_zone_location_name: [u8; TIMEZONE_LOCATION_NAME_SIZE],
    /// Primary album storage (`0` = `Nand`, `1` = `SdCard`).
    pub primary_album_storage: u32,
    /// Device nickname (`0x80` bytes, `"VibeRden"` by default).
    pub device_nickname: [u8; DEVICE_NICKNAME_SIZE],
    /// Touch screen mode (`1` = Standard).
    pub touch_screen_mode: u32,
}

impl Default for SystemSettingsState {
    fn default() -> Self {
        Self::new(ColorSetId::BasicBlack)
    }
}

impl SystemSettingsState {
    /// Creates a deterministic default [`SystemSettingsState`] with the given initial `color_set`.
    #[must_use]
    pub const fn new(color_set: ColorSetId) -> Self {
        let mut tz = [0u8; TIMEZONE_LOCATION_NAME_SIZE];
        tz[0] = b'U';
        tz[1] = b'T';
        tz[2] = b'C';
        let mut nick = [0u8; DEVICE_NICKNAME_SIZE];
        nick[0] = b'V';
        nick[1] = b'i';
        nick[2] = b'b';
        nick[3] = b'e';
        nick[4] = b'R';
        nick[5] = b'd';
        nick[6] = b'e';
        nick[7] = b'n';
        Self {
            color_set,
            lock_screen_flag: false,
            vibration_master_volume: 1.0,
            speaker_auto_mute_flag: false,
            quest_flag: 0,
            battery_percentage_flag: true,
            keyboard_layout: DEFAULT_KEYBOARD_LAYOUT,
            language_code: LANG_EN_US,
            eula_versions: Vec::new(),
            tv_settings: [0u8; TV_SETTINGS_SIZE],
            audio_output_modes: [0; 6],
            device_time_zone_location_name: tz,
            primary_album_storage: 1,
            device_nickname: nick,
            touch_screen_mode: 1,
        }
    }
}

/// Horizon OS `set:sys::ISystemSettingsServer` service handler.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct SystemSettingsServer {
    #[state(host, reason = "a setting of the session")]
    firmware: FirmwareVersion,
    state: Arc<Mutex<SystemSettingsState>>,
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
        Self::with_shared_state(
            firmware,
            Arc::new(Mutex::new(SystemSettingsState::new(color_set))),
            serial,
        )
    }

    /// Creates a `set:sys` server sharing mutable `state` across sessions.
    #[must_use]
    pub fn with_shared_state(
        firmware: FirmwareVersion,
        state: Arc<Mutex<SystemSettingsState>>,
        serial: &str,
    ) -> Self {
        let mut serial_number = [0u8; SERIAL_NUMBER_SIZE];
        write_padded_ascii(&mut serial_number, 0, SERIAL_NUMBER_SIZE, serial);
        Self {
            firmware,
            state,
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
    fn handle_get_flag(&self, get: impl FnOnce(&SystemSettingsState) -> u8) -> IpcResponse {
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        IpcResponse::ok_raw(vec![get(&guard)])
    }

    fn handle_set_bool_flag(
        &self,
        req: &IpcRequest<'_>,
        set: impl FnOnce(&mut SystemSettingsState, bool),
    ) -> IpcResponse {
        let Some(&flag) = req.raw_in.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        set(&mut guard, flag != 0);
        IpcResponse::ok()
    }

    fn handle_set_color_set_id(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(raw) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(color_set) = ColorSetId::from_raw(raw) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.color_set = color_set;
        IpcResponse::ok()
    }

    fn handle_set_vibration_volume(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(bits) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let volume = f32::from_bits(bits);
        if !volume.is_finite() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ARGUMENT);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.vibration_master_volume = volume;
        IpcResponse::ok()
    }

    fn handle_set_quest_flag(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&flag) = req.raw_in.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if flag > 1 {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.quest_flag = flag;
        IpcResponse::ok()
    }

    fn handle_set_keyboard_layout(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(layout) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if layout > MAX_KEYBOARD_LAYOUT {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        guard.keyboard_layout = layout;
        IpcResponse::ok()
    }

    fn handle_set_language_code(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(code) = read_u64_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        g.language_code = code;
        IpcResponse::ok()
    }

    fn handle_get_eula_versions(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let Ok(g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let max_entries = cap / EULA_VERSION_SIZE;
        let count = g.eula_versions.len().min(max_entries);
        let mut out_buf = Vec::with_capacity(count.saturating_mul(EULA_VERSION_SIZE));
        for entry in g.eula_versions.iter().take(count) {
            out_buf.extend_from_slice(entry);
        }
        let count_i32 = i32::try_from(count).unwrap_or(0);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: count_i32.to_le_bytes().to_vec(),
            out_buffers_b: vec![(0, out_buf)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_set_eula_versions(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(buf) = req.buffers_a.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let (chunks, rem) = buf.as_chunks::<EULA_VERSION_SIZE>();
        if !rem.is_empty() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Ok(mut g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        g.eula_versions = chunks.to_vec();
        IpcResponse::ok()
    }

    fn handle_get_settings_item_value_size(req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(cat_buf), Some(name_buf)) = (req.buffers_x.first(), req.buffers_x.get(1)) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(val) = lookup_settings_item(decode_cstr(cat_buf), decode_cstr(name_buf)) else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        let size_u64 = u64::try_from(val.len()).unwrap_or(0);
        IpcResponse::ok_raw(size_u64.to_le_bytes().to_vec())
    }

    fn handle_get_settings_item_value(req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(cat_buf), Some(name_buf)) = (req.buffers_x.first(), req.buffers_x.get(1)) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        let Some(val) = lookup_settings_item(decode_cstr(cat_buf), decode_cstr(name_buf)) else {
            return IpcResponse::err(ResultCode::KERNEL_NOT_FOUND);
        };
        if cap < val.len() {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let size_u64 = u64::try_from(val.len()).unwrap_or(0);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: size_u64.to_le_bytes().to_vec(),
            out_buffers_b: vec![(0, val.to_vec())],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_set_tv_settings(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(slice) = req.raw_in.get(..TV_SETTINGS_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(arr) = <[u8; TV_SETTINGS_SIZE]>::try_from(slice) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        g.tv_settings = arr;
        IpcResponse::ok()
    }

    fn handle_get_audio_output_mode(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(target) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(idx) = usize::try_from(target) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        let Ok(g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(&mode) = g.audio_output_modes.get(idx) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        IpcResponse::ok_raw(mode.to_le_bytes().to_vec())
    }

    fn handle_set_audio_output_mode(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(target), Some(mode)) = (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
        else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(idx) = usize::try_from(target) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        let Ok(mut g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(slot) = g.audio_output_modes.get_mut(idx) else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
        };
        *slot = mode;
        IpcResponse::ok()
    }

    fn handle_set_device_time_zone_location_name(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(slice) = req.raw_in.get(..TIMEZONE_LOCATION_NAME_SIZE) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(arr) = <[u8; TIMEZONE_LOCATION_NAME_SIZE]>::try_from(slice) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        g.device_time_zone_location_name = arr;
        IpcResponse::ok()
    }

    fn handle_get_device_nickname(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if cap < DEVICE_NICKNAME_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let Ok(g) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: vec![(0, g.device_nickname.to_vec())],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for SystemSettingsServer {
    crate::ipc::saved_service!(SystemSettingsServer);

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
            0 => self.handle_set_language_code(req),
            3 => self.handle_get_firmware_version(req, true),
            4 => self.handle_get_firmware_version(req, false),
            7 => self.handle_get_flag(|s| u8::from(s.lock_screen_flag)),
            8 => self.handle_set_bool_flag(req, |s, v| s.lock_screen_flag = v),
            21 => self.handle_get_eula_versions(req),
            22 => self.handle_set_eula_versions(req),
            23 => match self.state.lock() {
                Ok(g) => IpcResponse::ok_raw((g.color_set as u32).to_le_bytes().to_vec()),
                Err(_) => IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
            },
            24 => self.handle_set_color_set_id(req),
            35 => match self.state.lock() {
                Ok(g) => IpcResponse::ok_raw(g.vibration_master_volume.to_le_bytes().to_vec()),
                Err(_) => IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
            },
            36 => self.handle_set_vibration_volume(req),
            37 => Self::handle_get_settings_item_value_size(req),
            38 => Self::handle_get_settings_item_value(req),
            39 => match self.state.lock() {
                Ok(g) => IpcResponse::ok_raw(g.tv_settings.to_vec()),
                Err(_) => IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
            },
            40 => self.handle_set_tv_settings(req),
            43 => self.handle_get_audio_output_mode(req),
            44 => self.handle_set_audio_output_mode(req),
            45 => self.handle_get_flag(|s| u8::from(s.speaker_auto_mute_flag)),
            46 => self.handle_set_bool_flag(req, |s, v| s.speaker_auto_mute_flag = v),
            47 => self.handle_get_flag(|s| s.quest_flag),
            48 => self.handle_set_quest_flag(req),
            53 => match self.state.lock() {
                Ok(g) => IpcResponse::ok_raw(g.device_time_zone_location_name.to_vec()),
                Err(_) => IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
            },
            54 => self.handle_set_device_time_zone_location_name(req),
            62 => IpcResponse::ok_raw(vec![0_u8]),
            63 => match self.state.lock() {
                Ok(g) => IpcResponse::ok_raw(g.primary_album_storage.to_le_bytes().to_vec()),
                Err(_) => IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
            },
            64 => {
                let Some(val) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut g) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                g.primary_album_storage = val;
                IpcResponse::ok()
            }
            67 => {
                let mut lot = [0u8; BATTERY_LOT_SIZE];
                write_padded_ascii(&mut lot, 0, BATTERY_LOT_SIZE, "BHACHZ0000000000");
                IpcResponse::ok_raw(lot.to_vec())
            }
            68 => IpcResponse::ok_raw(self.serial_number.to_vec()),
            77 => self.handle_get_device_nickname(req),
            79 => IpcResponse::ok_raw(1_u32.to_le_bytes().to_vec()),
            90 => {
                let mii_author_id: [u8; 16] = [
                    0x56, 0x69, 0x62, 0x65, 0x52, 0x64, 0x65, 0x6E, 0x4D, 0x69, 0x69, 0x41, 0x75,
                    0x74, 0x68, 0x01,
                ];
                IpcResponse::ok_raw(mii_author_id.to_vec())
            }
            99 => self.handle_get_flag(|s| u8::from(s.battery_percentage_flag)),
            100 => self.handle_set_bool_flag(req, |s, v| s.battery_percentage_flag = v),
            136 => match self.state.lock() {
                Ok(g) => IpcResponse::ok_raw(g.keyboard_layout.to_le_bytes().to_vec()),
                Err(_) => IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
            },
            137 => self.handle_set_keyboard_layout(req),
            149 => {
                let mut ver = [0u8; REBOOTLESS_UPDATE_VERSION_SIZE];
                write_padded_ascii(&mut ver, 0x20, 0x20, "0.0.0");
                IpcResponse::ok_raw(ver.to_vec())
            }
            183 => IpcResponse::ok_raw(1_i32.to_le_bytes().to_vec()),
            187 => match self.state.lock() {
                Ok(g) => IpcResponse::ok_raw(g.touch_screen_mode.to_le_bytes().to_vec()),
                Err(_) => IpcResponse::err(ResultCode::KERNEL_INVALID_STATE),
            },
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `set::ISettingsServer` service handler.
#[derive(Debug, Clone, viberden_state::SaveState)]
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

    fn handle_make_language_code(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(raw_lang) = read_u32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(idx) = usize::try_from(raw_lang) else {
            return IpcResponse::err(SET_INVALID_LANGUAGE);
        };
        let Some(&code) = AVAILABLE_LANGUAGE_CODES.get(idx) else {
            return IpcResponse::err(SET_INVALID_LANGUAGE);
        };
        IpcResponse::ok_raw(code.to_le_bytes().to_vec())
    }

    fn handle_get_available_language_codes2(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let max_slots = cap / 8;
        let count = max_slots.min(AVAILABLE_LANGUAGE_CODES.len());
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
            out_buffers_b: vec![(0, out_buf)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_get_key_code_map(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(SET_NULL_POINTER);
        };
        if cap < KEY_CODE_MAP_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: vec![(0, vec![0_u8; KEY_CODE_MAP_SIZE])],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }

    fn handle_get_device_nickname(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(&cap) = req.buffer_b_lens.first() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        };
        if cap < DEVICE_NICKNAME_SIZE {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_SIZE);
        }
        let mut nick = [0u8; DEVICE_NICKNAME_SIZE];
        write_padded_ascii(&mut nick, 0, DEVICE_NICKNAME_SIZE, "VibeRden");
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: vec![(0, nick.to_vec())],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        }
    }
}

impl ServiceHandler for SettingsServer {
    crate::ipc::saved_service!(SettingsServer);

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
            2 => Self::handle_make_language_code(req),
            3 => {
                let count = i32::try_from(PRE_4_0_MAX_LANGUAGE_CODES).unwrap_or(15);
                IpcResponse::ok_raw(count.to_le_bytes().to_vec())
            }
            4 => IpcResponse::ok_raw((self.region_code as u32).to_le_bytes().to_vec()),
            5 => Self::handle_get_available_language_codes2(req),
            6 => {
                let count = i32::try_from(AVAILABLE_LANGUAGE_CODES.len()).unwrap_or(18);
                IpcResponse::ok_raw(count.to_le_bytes().to_vec())
            }
            7 | 9 => {
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                Self::handle_get_key_code_map(req)
            }
            8 => IpcResponse::ok_raw(vec![0_u8]),
            11 => Self::handle_get_device_nickname(req),
            12 => {
                if read_u32_le(req.raw_in, 0).is_none() {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                Self::handle_get_key_code_map(req)
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let end = offset.checked_add(8)?;
    let slice = bytes.get(offset..end)?;
    let arr: [u8; 8] = slice.try_into().ok()?;
    Some(u64::from_le_bytes(arr))
}

fn decode_cstr(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    bytes
        .get(..end)
        .and_then(|s| std::str::from_utf8(s).ok())
        .unwrap_or("")
}

fn lookup_settings_item(category: &str, name: &str) -> Option<&'static [u8]> {
    match (category, name) {
        ("hbloader", "applet_heap_size") => Some(&[0, 0, 0, 0, 0, 0, 0, 0]),
        ("hbloader", "applet_heap_reservation_size") => Some(&[0, 0, 0x60, 0x08, 0, 0, 0, 0]),
        ("time", "notify_time_to_fs_interval_seconds") => Some(&[0x58, 0x02, 0x00, 0x00]),
        ("time", "standard_network_clock_sufficient_accuracy_minutes") => {
            Some(&[0xC0, 0xA8, 0x00, 0x00])
        }
        ("time", "standard_steady_clock_rtc_update_interval_minutes") => Some(&[5, 0, 0, 0]),
        ("time", "standard_steady_clock_test_offset_minutes")
        | ("hid_debug", "failure_firmware_update") => Some(&[0, 0, 0, 0]),
        ("time", "standard_user_clock_initial_year") => Some(&[0xE9, 0x07, 0x00, 0x00]),
        ("hid", "has_rail_interface" | "has_sio_mcu")
        | (
            "hid_debug",
            "enables_debugpad"
            | "manages_devices"
            | "manages_touch_ic_i2c"
            | "enables_rail"
            | "force_handheld",
        ) => Some(&[1]),
        (
            "hid_debug",
            "emulate_future_device"
            | "emulate_mcu_hardware_error"
            | "emulate_firmware_update_failure"
            | "ble_disabled"
            | "dscale_disabled"
            | "touch_firmware_auto_update_disabled",
        )
        | ("mii", "is_db_test_mode_enabled")
        | ("settings_debug", "is_debug_mode_enabled")
        | ("err", "applet_auto_close") => Some(&[0]),
        ("hid_debug", "disabled_features_per_id") => Some(&[0_u8; 0xA8]),
        _ => None,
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

        // Cmd 2 MakeLanguageCode (1 -> en-US, out-of-range -> SET_INVALID_LANGUAGE).
        let mk_ok = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &1_u32.to_le_bytes()),
        );
        assert_eq!(mk_ok.result, ResultCode::SUCCESS);
        assert_eq!(
            u64::from_le_bytes(mk_ok.raw_out[..8].try_into().expect("u64")),
            LANG_EN_US
        );
        let mk_bad = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &99_u32.to_le_bytes()),
        );
        assert_eq!(mk_bad.result, SET_INVALID_LANGUAGE);

        // Cmd 3 GetAvailableLanguageCodeCount -> 15; Cmd 6 GetAvailableLanguageCodeCount2 -> 18.
        let cnt1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
        );
        assert_eq!(cnt1.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(cnt1.raw_out[..4].try_into().expect("i32")),
            15
        );
        let cnt2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 6, &[]),
        );
        assert_eq!(cnt2.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(cnt2.raw_out[..4].try_into().expect("i32")),
            18
        );

        // Cmd 5 GetAvailableLanguageCodes2 uses Buffer B and returns all 18 codes (incl. pt-BR).
        let b_desc = crate::ipc::wire::BufferDescriptorABW {
            address: crate::services::test_harness::BUF_B0_VA,
            size: 20 * 8,
            flags: 0,
        };
        let codes2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[b_desc], &[], 5, &[]),
        );
        assert_eq!(codes2.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(codes2.raw_out[..4].try_into().expect("i32")),
            18
        );
        let raw_codes2 = mem.read_raw(crate::services::test_harness::BUF_B0_VA, 18 * 8);
        assert_eq!(
            u64::from_le_bytes(raw_codes2[8..16].try_into().expect("u64")),
            LANG_EN_US
        );
        assert_eq!(
            u64::from_le_bytes(raw_codes2[17 * 8..18 * 8].try_into().expect("u64")),
            super::LANG_PT_BR
        );

        // Partial Buffer B (24 bytes = 3 slots) caps count at 3.
        let small_b = crate::ipc::wire::BufferDescriptorABW {
            address: crate::services::test_harness::BUF_B0_VA,
            size: 24,
            flags: 0,
        };
        let codes2_small = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[small_b], &[], 5, &[]),
        );
        assert_eq!(codes2_small.result, ResultCode::SUCCESS);
        assert_eq!(
            i32::from_le_bytes(codes2_small.raw_out[..4].try_into().expect("i32")),
            3
        );
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "covers all set:sys mutable settings roundtrips and validation"
    )]
    fn set_sys_mutable_settings_roundtrip_and_validation() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let shared = Arc::new(Mutex::new(SystemSettingsState::default()));
        let s = Arc::clone(&shared);
        router
            .registry_mut()
            .register("set:sys", move || {
                Box::new(SystemSettingsServer::with_shared_state(
                    FirmwareVersion::default(),
                    Arc::clone(&s),
                    "XAW10000000000",
                ))
            })
            .expect("register set:sys");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "set:sys");
        let mut mem = MockGuestMem::new();

        // SetColorSetId (24) -> BasicWhite (0), back to BasicBlack (1), invalid (2) rejected.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 24, &0_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let c = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 23, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(c.raw_out[..4].try_into().expect("u32")),
            0
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 24, &1_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let c1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 23, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(c1.raw_out[..4].try_into().expect("u32")),
            1
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 24, &2_u32.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );

        // KeyboardLayout (136/137), VibrationMasterVolume (35/36), LockScreen (7/8),
        // AutoMute (45/46), QuestFlag (47/48), BatteryPercentage (99/100).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 137, &4_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let kb = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 136, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(kb.raw_out[..4].try_into().expect("u32")),
            4
        );
        // Boundary MAX_KEYBOARD_LAYOUT (14) succeeds, 15 rejected.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 137, &14_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 137, &15_u32.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );

        let half: f32 = 0.5;
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 36, &half.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        let vib = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 35, &[]),
        );
        assert_eq!(
            u32::from_le_bytes(vib.raw_out[..4].try_into().expect("u32")),
            half.to_bits()
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 36, &f32::NAN.to_le_bytes()),
            )
            .result,
            ResultCode::KERNEL_INVALID_ARGUMENT
        );

        for (get_cmd, set_cmd, val) in
            [(7_u32, 8_u32, 1_u8), (45, 46, 1), (47, 48, 1), (99, 100, 0)]
        {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], set_cmd, &[val]),
                )
                .result,
                ResultCode::SUCCESS
            );
            let got = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], get_cmd, &[]),
            );
            assert_eq!(got.result, ResultCode::SUCCESS);
            assert_eq!(got.raw_out[0], val);
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 48, &[2_u8]),
            )
            .result,
            ResultCode::KERNEL_INVALID_ENUM_VALUE
        );
    }

    #[test]
    fn set_expanded_commands_7_8_9_11_12() {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::BUF_B0_VA;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("set", || Box::new(SettingsServer::new()))
            .expect("register set");

        let (_gh_set, set_sess) = open_direct_session(&mut kernel, &mut router, "set");
        let mut mem = MockGuestMem::new();

        // set: 7/9/12 GetKeyCodeMap*, 8 GetQuestFlag, 11 GetDeviceNickName.
        let b_map = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: KEY_CODE_MAP_SIZE as u64,
            flags: 0,
        }];
        for cmd in [7_u32, 9] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    set_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &b_map, &[], cmd, &[]),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                set_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &b_map, &[], 12, &0_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                set_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 8, &[]),
            )
            .raw_out[0],
            0
        );
        let b_nick = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: DEVICE_NICKNAME_SIZE as u64,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                set_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &b_nick, &[], 11, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(mem.read_raw(BUF_B0_VA, 8).starts_with(b"VibeRden"));
    }

    #[test]
    fn set_sys_expanded_eula_settings_item_tv_audio() {
        use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorX};
        use crate::services::test_harness::{BUF_A0_VA, BUF_B0_VA, BUF_X0_VA, BUF_X1_VA};

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(SystemSettingsState::default()));
        let st_clone = Arc::clone(&state);
        router
            .registry_mut()
            .register("set:sys", move || {
                Box::new(SystemSettingsServer::with_shared_state(
                    FirmwareVersion::default(),
                    Arc::clone(&st_clone),
                    "XAW10000000000",
                ))
            })
            .expect("register set:sys");

        let (_gh_sys, sys_sess) = open_direct_session(&mut kernel, &mut router, "set:sys");
        let mut mem = MockGuestMem::new();

        // 0: SetLanguageCode.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &LANG_PT_BR.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().expect("lock").language_code, LANG_PT_BR);

        // 21/22: EulaVersions.
        let eula = [0xAA_u8; EULA_VERSION_SIZE];
        mem.write_raw(BUF_A0_VA, &eula);
        let a_eula = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: EULA_VERSION_SIZE as u64,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &a_eula, &[], &[], 22, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        let b_eula = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: EULA_VERSION_SIZE as u64,
            flags: 0,
        }];
        let r21 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b_eula, &[], 21, &[]),
        );
        assert_eq!(r21.result, ResultCode::SUCCESS);
        assert_eq!(&r21.raw_out[..4], &1_i32.to_le_bytes());

        // 37/38: GetSettingsItemValueSize / GetSettingsItemValue.
        mem.write_raw(BUF_X0_VA, b"settings_debug\0");
        mem.write_raw(BUF_X1_VA, b"is_debug_mode_enabled\0");
        let x_descs = [
            BufferDescriptorX {
                address: BUF_X0_VA,
                size: 15,
                counter: 0,
            },
            BufferDescriptorX {
                address: BUF_X1_VA,
                size: 22,
                counter: 0,
            },
        ];
        let r37 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &x_descs, &[], &[], &[], 37, &[]),
        );
        assert_eq!(r37.result, ResultCode::SUCCESS);
        assert_eq!(&r37.raw_out[..8], &1_u64.to_le_bytes());
        let b_item = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 1,
            flags: 0,
        }];
        let r38 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &x_descs, &[], &b_item, &[], 38, &[]),
        );
        assert_eq!(r38.result, ResultCode::SUCCESS);
        assert_eq!(mem.read_raw(BUF_B0_VA, 1), vec![0]);
    }

    #[test]
    fn set_sys_expanded_tv_and_audio_output_mode() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("set:sys", || Box::new(SystemSettingsServer::new()))
            .expect("register set:sys");
        let (_gh_sys, sys_sess) = open_direct_session(&mut kernel, &mut router, "set:sys");
        let mut mem = MockGuestMem::new();

        // 39/40 TvSettings, 43/44 AudioOutputMode (including target 5).
        let tv = [0x33_u8; TV_SETTINGS_SIZE];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 40, &tv),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 39, &[]),
            )
            .raw_out[..TV_SETTINGS_SIZE],
            &tv
        );

        let mut aom_in = [0u8; 8];
        aom_in[0..4].copy_from_slice(&5_u32.to_le_bytes());
        aom_in[4..8].copy_from_slice(&2_u32.to_le_bytes());
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 44, &aom_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 43, &5_u32.to_le_bytes()),
            )
            .raw_out[..4],
            &2_u32.to_le_bytes()
        );
    }

    #[test]
    fn set_sys_expanded_tz_album_battery_nick_model_mii_region_touch() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("set:sys", || Box::new(SystemSettingsServer::new()))
            .expect("register set:sys");
        let (_gh_sys, sys_sess) = open_direct_session(&mut kernel, &mut router, "set:sys");
        let mut mem = MockGuestMem::new();

        let mut tz_in = [0u8; TIMEZONE_LOCATION_NAME_SIZE];
        tz_in[..10].copy_from_slice(b"Asia/Tokyo");
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 54, &tz_in),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 53, &[]),
            )
            .raw_out[..TIMEZONE_LOCATION_NAME_SIZE],
            &tz_in
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 62, &[]),
            )
            .raw_out[0],
            0
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 64, &0_u32.to_le_bytes()),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 63, &[]),
            )
            .raw_out[..4],
            &0_u32.to_le_bytes()
        );
        assert!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 67, &[]),
            )
            .raw_out
            .len()
                >= BATTERY_LOT_SIZE
        );
    }

    #[test]
    fn set_sys_expanded_nick_model_mii_region_and_touch() {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::BUF_B0_VA;

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("set:sys", || Box::new(SystemSettingsServer::new()))
            .expect("register set:sys");
        let (_gh_sys, sys_sess) = open_direct_session(&mut kernel, &mut router, "set:sys");
        let mut mem = MockGuestMem::new();

        let b_nick = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: DEVICE_NICKNAME_SIZE as u64,
            flags: 0,
        }];
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &b_nick, &[], 77, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 79, &[]),
            )
            .raw_out[..4],
            &1_u32.to_le_bytes()
        );
        assert!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 90, &[]),
            )
            .raw_out
            .len()
                >= 16
        );
        let r149 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sys_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 149, &[]),
        );
        assert!(r149.raw_out.len() >= REBOOTLESS_UPDATE_VERSION_SIZE);
        assert_eq!(&r149.raw_out[0x20..0x25], b"0.0.0");
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 183, &[]),
            )
            .raw_out[..4],
            &1_i32.to_le_bytes()
        );
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sys_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 187, &[]),
            )
            .raw_out[..4],
            &1_u32.to_le_bytes()
        );
    }
}
