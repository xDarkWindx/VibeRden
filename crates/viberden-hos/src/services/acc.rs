//! Pure Horizon OS `acc:u0` / `acc:u1` (`IAccountServiceForApplication` /
//! `IAccountServiceForSystemService`) and `IProfile` implementations (`#![forbid(unsafe_code)]`).
//!
//! Command IDs, binary payload layouts (`ProfileBase` = `0x38` bytes, `UserData` = `0x80` bytes,
//! `UserIDArray` = `8 * 16` bytes), and result codes verified against
//! `Vibeden/src/core/hle/service/acc/{acc.cpp,profile_manager.h,errors.h}`.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, MAX_BUFFER_COPY_BYTES_PER_DESC, OutObject, ServiceCmdMeta,
    ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Maximum user slots in Horizon `UserIDArray` (`8`).
pub const MAX_USERS: usize = 8;
/// Byte size of a single 128-bit Horizon `nn::account::Uid` (`0x10`).
pub const USER_ID_SIZE: usize = 0x10;
/// Byte size of Horizon `UserIDArray` (`8 * 0x10 = 0x80`).
pub const USER_ID_ARRAY_SIZE: usize = 0x80;
/// Byte size of Horizon `ProfileBase` (`0x10` UUID + `0x08` timestamp + `0x20` username = `0x38`).
pub const PROFILE_BASE_SIZE: usize = 0x38;
/// Byte size of Horizon `UserData` (`0x80`).
pub const USER_DATA_SIZE: usize = 0x80;
/// Byte size of `ProfileUsername` (`0x20`, NUL-padded UTF-8).
pub const PROFILE_USERNAME_SIZE: usize = 0x20;
/// Deterministic default 128-bit `nn::account::Uid` (`"VIBERDEN"` prefix + `1`).
pub const DEFAULT_USER_ID: [u8; USER_ID_SIZE] = [
    0x56, 0x49, 0x42, 0x45, 0x52, 0x44, 0x45, 0x4E, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01,
];
/// Magic of the preselected-user launch parameter (`Vibeden` `am/applet_manager.cpp`).
const PRESELECTED_USER_MAGIC: u32 = 0xC794_97CA;
/// Byte size of the preselected-user launch parameter.
const PRESELECTED_USER_PARAM_SIZE: usize = 0x88;
/// Deterministic default profile display name (`"VibeRden"`).
pub const DEFAULT_PROFILE_NAME: &str = "VibeRden";
/// Expected byte size of `StoreSaveDataThumbnail` input buffer (`0x24000`).
pub const SAVE_DATA_THUMBNAIL_SIZE: usize = 0x24000;

/// Picture of the default user (`IProfile::{GetImageSize, LoadImage}`): a 256x256 baseline JPEG of
/// one flat colour, the size and kind the console keeps for every user. Its Huffman tables have one
/// bit for "same colour as before" and one for "nothing else in this block", so all the picture
/// past the first 16x16 pixels is zeros.
fn default_profile_image() -> Vec<u8> {
    // SOI, JFIF header and one quantization table, all 8.
    let mut jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0, 16];
    jpeg.extend_from_slice(b"JFIF\0\x01\x01\0\0\x01\0\x01\0\0");
    jpeg.extend_from_slice(&[0xFF, 0xDB, 0, 67, 0]);
    jpeg.extend_from_slice(&[8; 64]);
    // Frame: 8 bits, 256x256, Y sampled 2x2 and Cb, Cr 1x1, all with table 0.
    jpeg.extend_from_slice(&[
        0xFF, 0xC0, 0, 17, 8, 1, 0, 1, 0, 3, 1, 0x22, 0, 2, 0x11, 0, 3, 0x11, 0,
    ]);
    // DC codes: `0` = no change, `10` = 5 bits of change, `110` = 6 bits.
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0, 22, 0x00]);
    jpeg.extend_from_slice(&[1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 6]);
    // AC codes: `0` = end of block.
    jpeg.extend_from_slice(&[0xFF, 0xC4, 0, 20, 0x10]);
    jpeg.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    jpeg.extend_from_slice(&[0xFF, 0xDA, 0, 12, 3, 1, 0, 2, 0, 3, 0, 0, 63, 0]);
    // First 16x16 pixels: Y -16, Cb +27, Cr -35 from the middle. The other 255 change nothing.
    jpeg.extend_from_slice(&[0x9E, 0x02, 0xDB, 0x38]);
    jpeg.extend_from_slice(&[0; 382]);
    jpeg.extend_from_slice(&[0x0F, 0xFF, 0xD9]);
    jpeg
}

/// Static command table for `acc:u0` (`IAccountServiceForApplication`).
pub const ACC_U0_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetUserCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetUserExistence",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "ListAllUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "ListOpenUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetLastOpenedUser",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetProfile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "IsUserRegistrationRequestPermitted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "TrySelectUserWithoutInteractionDeprecated",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 52,
        name: "TrySelectUserWithoutInteraction",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "ListOpenContextStoredUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 100,
        name: "InitializeApplicationInfo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 101,
        name: "GetBaasAccountManagerForApplication",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 110,
        name: "StoreSaveDataThumbnail",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 131,
        name: "ListOpenContextStoredUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 140,
        name: "InitializeApplicationInfoRestricted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 141,
        name: "ListQualifiedUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 150,
        name: "IsUserAccountSwitchLocked",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 160,
        name: "InitializeApplicationInfoV2",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `acc:u1` (`IAccountServiceForSystemService`).
pub const ACC_U1_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetUserCount",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetUserExistence",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "ListAllUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "ListOpenUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GetLastOpenedUser",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "GetProfile",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 50,
        name: "IsUserRegistrationRequestPermitted",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 51,
        name: "TrySelectUserWithoutInteractionDeprecated",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 52,
        name: "TrySelectUserWithoutInteraction",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 60,
        name: "ListOpenContextStoredUsers",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 102,
        name: "GetBaasAccountManagerForSystemService",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 110,
        name: "StoreSaveDataThumbnail",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 140,
        name: "ListQualifiedUsers",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `acc::IProfile`.
pub const PROFILE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "Get",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetBase",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetImageSize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "LoadImage",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `acc::IManagerForApplication`.
pub const MANAGER_FOR_APPLICATION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CheckAvailability",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetAccountId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "EnsureIdTokenCacheAsync",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "LoadIdTokenCacheDeprecated",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "LoadIdTokenCache",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 130,
        name: "GetNintendoAccountUserResourceCacheForApplication",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 136,
        name: "GetNintendoAccountUserResourceCache",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 160,
        name: "StoreOpenContext",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `acc::IManagerForSystemService`.
pub const MANAGER_FOR_SYSTEM_SERVICE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "CheckAvailability",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetAccountId",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "LoadIdTokenCacheDeprecated",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "LoadIdTokenCache",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 143,
        name: "GetNetworkServiceLicenseCacheEx",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Per-session account state shared across `acc:u0`, `acc:u1`, and `IProfile` sessions.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct AccountState {
    /// Active deterministic 128-bit `nn::account::Uid`.
    pub user_id: [u8; USER_ID_SIZE],
    /// NUL-padded 32-byte UTF-8 profile username.
    pub username: [u8; PROFILE_USERNAME_SIZE],
    /// Profile last-edit POSIX timestamp.
    pub timestamp: u64,
    /// Whether `InitializeApplicationInfo*` has already been called for this session.
    pub app_info_initialized: bool,
    /// Whether `StoreOpenContext` kept the open user for the next launch.
    pub open_context_stored: bool,
}

impl Default for AccountState {
    fn default() -> Self {
        Self::new()
    }
}

impl AccountState {
    /// Creates deterministic default account state with 1 open user (`"VibeRden"`).
    #[must_use]
    pub fn new() -> Self {
        let mut username = [0u8; PROFILE_USERNAME_SIZE];
        let name_bytes = DEFAULT_PROFILE_NAME.as_bytes();
        let copy_len = name_bytes
            .len()
            .min(PROFILE_USERNAME_SIZE.saturating_sub(1));
        if let (Some(dst), Some(src)) = (username.get_mut(..copy_len), name_bytes.get(..copy_len)) {
            dst.copy_from_slice(src);
        }
        Self {
            user_id: DEFAULT_USER_ID,
            username,
            timestamp: 1_700_000_000,
            app_info_initialized: false,
            open_context_stored: false,
        }
    }

    /// Replaces the NUL-padded nickname, truncating on a UTF-8 boundary so one byte stays NUL.
    pub fn set_username(&mut self, name: &str) {
        let mut end = name.len().min(PROFILE_USERNAME_SIZE.saturating_sub(1));
        while end > 0 && !name.is_char_boundary(end) {
            end = end.saturating_sub(1);
        }
        self.username = [0u8; PROFILE_USERNAME_SIZE];
        if let (Some(dst), Some(src)) = (self.username.get_mut(..end), name.as_bytes().get(..end)) {
            dst.copy_from_slice(src);
        }
    }

    /// Encodes the launch parameter naming the user chosen before the title started
    /// (`nn::account::detail::LaunchParameter`): magic, "is selected" flag, then the user id.
    #[must_use]
    pub fn encode_preselected_user(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(PRESELECTED_USER_PARAM_SIZE);
        out.extend_from_slice(&PRESELECTED_USER_MAGIC.to_le_bytes());
        out.extend_from_slice(&1_u32.to_le_bytes());
        out.extend_from_slice(&self.user_id);
        out.resize(PRESELECTED_USER_PARAM_SIZE, 0);
        out
    }

    /// Encodes Horizon `ProfileBase` (`0x38` bytes).
    #[must_use]
    pub fn encode_profile_base(&self) -> [u8; PROFILE_BASE_SIZE] {
        let mut out = [0u8; PROFILE_BASE_SIZE];
        if let Some(slot) = out.get_mut(0x00..0x10) {
            slot.copy_from_slice(&self.user_id);
        }
        if let Some(slot) = out.get_mut(0x10..0x18) {
            slot.copy_from_slice(&self.timestamp.to_le_bytes());
        }
        if let Some(slot) = out.get_mut(0x18..0x38) {
            slot.copy_from_slice(&self.username);
        }
        out
    }

    /// Encodes Horizon `UserIDArray` (`8 * 16 = 0x80` bytes) with slot 0 = `user_id`.
    #[must_use]
    pub fn encode_user_id_array(&self) -> [u8; USER_ID_ARRAY_SIZE] {
        let mut out = [0u8; USER_ID_ARRAY_SIZE];
        if let Some(slot) = out.get_mut(0x00..USER_ID_SIZE) {
            slot.copy_from_slice(&self.user_id);
        }
        out
    }
}

fn read_user_id(raw_in: &[u8]) -> Option<[u8; USER_ID_SIZE]> {
    let slice = raw_in.get(..USER_ID_SIZE)?;
    let mut uid = [0u8; USER_ID_SIZE];
    uid.copy_from_slice(slice);
    Some(uid)
}

fn write_out_buffer_response(
    req: &IpcRequest<'_>,
    payload: &[u8],
    min_required: usize,
    raw_out: Vec<u8>,
) -> IpcResponse {
    if let Some(&cap) = req.buffer_c_lens.first() {
        if cap < min_required {
            return IpcResponse::err(ResultCode::ACC_INVALID_ARRAY_LENGTH);
        }
        let copy_len = cap.min(payload.len());
        let data = payload.get(..copy_len).unwrap_or(&[]).to_vec();
        return IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: Vec::new(),
            out_buffers_c: vec![(0, data)],
            out_objects: Vec::new(),
            always_move_handles: false,
        };
    }
    if let Some(&cap) = req.buffer_b_lens.first() {
        if cap < min_required {
            return IpcResponse::err(ResultCode::ACC_INVALID_ARRAY_LENGTH);
        }
        let copy_len = cap.min(payload.len());
        let data = payload.get(..copy_len).unwrap_or(&[]).to_vec();
        return IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out,
            out_buffers_b: vec![(0, data)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
        };
    }
    IpcResponse::err(ResultCode::ACC_INVALID_ARRAY_LENGTH)
}

/// Horizon OS `acc:u0` / `acc:u1` service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct AccountService {
    service: &'static str,
    is_u1: bool,
    state: Arc<Mutex<AccountState>>,
}

impl AccountService {
    /// Creates an `acc:u0` (`IAccountServiceForApplication`) handler sharing `state`.
    #[must_use]
    pub const fn new_u0(state: Arc<Mutex<AccountState>>) -> Self {
        Self {
            service: "acc:u0",
            is_u1: false,
            state,
        }
    }

    /// Creates an `acc:u1` (`IAccountServiceForSystemService`) handler sharing `state`.
    #[must_use]
    pub const fn new_u1(state: Arc<Mutex<AccountState>>) -> Self {
        Self {
            service: "acc:u1",
            is_u1: true,
            state,
        }
    }

    fn handle_list_users(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let array = guard.encode_user_id_array();
        write_out_buffer_response(req, &array, USER_ID_SIZE, Vec::new())
    }

    /// `ListOpenContextStoredUsers`: the users a previous launch left open. Listing one that nobody
    /// stored makes the application load a context that does not exist.
    fn handle_list_stored_users(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let array = if guard.open_context_stored {
            guard.encode_user_id_array()
        } else {
            [0u8; USER_ID_ARRAY_SIZE]
        };
        write_out_buffer_response(req, &array, USER_ID_SIZE, Vec::new())
    }

    fn handle_initialize_application_info(&self) -> IpcResponse {
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        if guard.app_info_initialized {
            return IpcResponse::err(ResultCode::ACC_APPLICATION_INFO_ALREADY_INITIALIZED);
        }
        guard.app_info_initialized = true;
        IpcResponse::ok()
    }

    fn handle_store_save_data_thumbnail(req: &IpcRequest<'_>) -> IpcResponse {
        let Some(uid) = read_user_id(req.raw_in) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if uid == [0u8; USER_ID_SIZE] {
            return IpcResponse::err(ResultCode::ACC_INVALID_USER_ID);
        }
        let buf_len = req
            .buffers_a
            .first()
            .or_else(|| req.buffers_x.first())
            .map_or(0, Vec::len);
        if buf_len != SAVE_DATA_THUMBNAIL_SIZE {
            return IpcResponse::err(ResultCode::ACC_INVALID_ARRAY_LENGTH);
        }
        IpcResponse::ok()
    }
}

impl ServiceHandler for AccountService {
    crate::ipc::saved_service!(AccountService);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        if self.is_u1 {
            "acc::IAccountServiceForSystemService"
        } else {
            "acc::IAccountServiceForApplication"
        }
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        if self.is_u1 {
            ACC_U1_COMMANDS
        } else {
            ACC_U0_COMMANDS
        }
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok_raw(1_u32.to_le_bytes().to_vec()),
            1 => {
                let Some(uid) = read_user_id(req.raw_in) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if uid == [0u8; USER_ID_SIZE] {
                    return IpcResponse::err(ResultCode::ACC_INVALID_USER_ID);
                }
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(uid == guard.user_id)])
            }
            4 | 51 | 52 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.user_id.to_vec())
            }
            5 => {
                let Some(uid) = read_user_id(req.raw_in) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if uid != guard.user_id {
                    return IpcResponse::err(ResultCode::ACC_INVALID_USER_ID);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(ProfileService::new(
                        self.service,
                        Arc::clone(&self.state),
                    )))],
                    always_move_handles: false,
                }
            }
            50 => IpcResponse::ok_raw(vec![0_u8]),
            100 | 140 | 160 if !self.is_u1 => self.handle_initialize_application_info(),
            101 if !self.is_u1 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(ManagerForApplication::new(
                    self.service,
                    Arc::clone(&self.state),
                )))],
                always_move_handles: false,
            },
            102 if self.is_u1 => {
                let Some(uid) = read_user_id(req.raw_in) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                if uid == [0u8; USER_ID_SIZE] {
                    return IpcResponse::err(ResultCode::ACC_INVALID_USER_ID);
                }
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(
                        ManagerForSystemService::new(self.service, uid),
                    ))],
                    always_move_handles: false,
                }
            }
            110 => Self::handle_store_save_data_thumbnail(req),
            2 | 3 | 140 => self.handle_list_users(req),
            141 if !self.is_u1 => self.handle_list_users(req),
            60 => self.handle_list_stored_users(req),
            131 if !self.is_u1 => self.handle_list_stored_users(req),
            150 if !self.is_u1 => IpcResponse::ok_raw(vec![0_u8]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `acc::IProfile` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct ProfileService {
    service: &'static str,
    state: Arc<Mutex<AccountState>>,
}

impl ProfileService {
    /// Creates an `acc::IProfile` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AccountState>>) -> Self {
        Self { service, state }
    }
}

impl ServiceHandler for ProfileService {
    crate::ipc::saved_service!(ProfileService);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "acc::IProfile"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PROFILE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let base = guard.encode_profile_base().to_vec();
                let user_data = [0u8; USER_DATA_SIZE];
                write_out_buffer_response(req, &user_data, USER_DATA_SIZE, base)
            }
            1 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.encode_profile_base().to_vec())
            }
            10 => {
                let sz = u32::try_from(default_profile_image().len()).unwrap_or(0);
                IpcResponse::ok_raw(sz.to_le_bytes().to_vec())
            }
            11 => {
                let image = default_profile_image();
                let sz = u32::try_from(image.len()).unwrap_or(0);
                write_out_buffer_response(req, &image, image.len(), sz.to_le_bytes().to_vec())
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `acc::IManagerForApplication` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct ManagerForApplication {
    service: &'static str,
    state: Arc<Mutex<AccountState>>,
}

impl ManagerForApplication {
    /// Creates an `acc::IManagerForApplication` bound to `state`.
    #[must_use]
    pub const fn new(service: &'static str, state: Arc<Mutex<AccountState>>) -> Self {
        Self { service, state }
    }

    fn account_id(&self) -> Result<u64, ResultCode> {
        let Ok(guard) = self.state.lock() else {
            return Err(ResultCode::KERNEL_INVALID_STATE);
        };
        let bytes: [u8; 8] = guard.user_id[..8].try_into().unwrap_or([0; 8]);
        Ok(u64::from_le_bytes(bytes))
    }
}

impl ServiceHandler for ManagerForApplication {
    crate::ipc::saved_service!(ManagerForApplication);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "acc::IManagerForApplication"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        MANAGER_FOR_APPLICATION_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => IpcResponse::ok(),
            160 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.open_context_stored = true;
                IpcResponse::ok()
            }
            1 => match self.account_id() {
                Ok(id) => IpcResponse::ok_raw(id.to_le_bytes().to_vec()),
                Err(rc) => IpcResponse::err(rc),
            },
            2 => IpcResponse {
                result: ResultCode::SUCCESS,
                raw_out: Vec::new(),
                out_buffers_b: Vec::new(),
                out_buffers_c: Vec::new(),
                out_objects: vec![OutObject::Interface(Box::new(AccAsyncContext::new(
                    self.service,
                )))],
                always_move_handles: false,
            },
            3 => {
                if req.buffer_b_lens.is_empty() && req.buffer_c_lens.is_empty() {
                    return IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec());
                }
                let token = [0u8; 0x100];
                let sz = u32::try_from(token.len()).unwrap_or(0);
                write_out_buffer_response(req, &token, token.len(), sz.to_le_bytes().to_vec())
            }
            4 => {
                let token = [0u8; 0x100];
                let sz = u32::try_from(token.len()).unwrap_or(0);
                write_out_buffer_response(req, &token, token.len(), sz.to_le_bytes().to_vec())
            }
            130 | 136 => {
                let id = match self.account_id() {
                    Ok(id) => id,
                    Err(rc) => return IpcResponse::err(rc),
                };
                let nas_base = [0u8; 0x68];
                let mut resp =
                    write_out_buffer_response(req, &nas_base, 0x68, id.to_le_bytes().to_vec());
                if resp.result == ResultCode::SUCCESS
                    && let Some(&cap1) = req.buffer_b_lens.get(1)
                {
                    if cap1 > MAX_BUFFER_COPY_BYTES_PER_DESC {
                        return IpcResponse::err(ResultCode::ACC_INVALID_ARRAY_LENGTH);
                    }
                    resp.out_buffers_b.push((1, vec![0u8; cap1]));
                }
                resp
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `acc::IManagerForSystemService` sub-interface.
#[derive(Debug, viberden_state::SaveState)]
pub struct ManagerForSystemService {
    service: &'static str,
    user_id: [u8; USER_ID_SIZE],
}

impl ManagerForSystemService {
    /// Creates an `acc::IManagerForSystemService` bound to `user_id`.
    #[must_use]
    pub const fn new(service: &'static str, user_id: [u8; USER_ID_SIZE]) -> Self {
        Self { service, user_id }
    }
}

impl ServiceHandler for ManagerForSystemService {
    crate::ipc::saved_service!(ManagerForSystemService);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "acc::IManagerForSystemService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        MANAGER_FOR_SYSTEM_SERVICE_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 3 | 4 => IpcResponse::ok(),
            1 => {
                let bytes: [u8; 8] = self.user_id[..8].try_into().unwrap_or([0; 8]);
                IpcResponse::ok_raw(u64::from_le_bytes(bytes).to_le_bytes().to_vec())
            }
            143 => IpcResponse::ok_raw(vec![0u8; 16]),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

const ACC_ASYNC_CONTEXT_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetSystemEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "Cancel",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "HasDone",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetResult",
        status: ServiceCmdStatus::Implemented,
    },
];

#[derive(Debug, viberden_state::SaveState)]
pub(crate) struct AccAsyncContext {
    service: &'static str,
    event: Option<viberden_types::KernelObjectHandle>,
}

impl AccAsyncContext {
    const fn new(service: &'static str) -> Self {
        Self {
            service,
            event: None,
        }
    }
}

impl ServiceHandler for AccAsyncContext {
    crate::ipc::saved_service!(AccAsyncContext);

    fn service_name(&self) -> &'static str {
        self.service
    }

    fn interface_name(&self) -> &'static str {
        "acc::IAsyncContext"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        ACC_ASYNC_CONTEXT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 => {
                let ev = if let Some(existing) = self.event {
                    existing
                } else {
                    match ctx.create_owned_event(true) {
                        Ok(h) => {
                            self.event = Some(h);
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
                    out_objects: vec![OutObject::CopyHandle(ev)],
                    always_move_handles: false,
                }
            }
            1 => IpcResponse::ok(),
            2 => IpcResponse::ok_raw(vec![1_u8]),
            3 => IpcResponse::ok_raw(ResultCode::SUCCESS.raw().to_le_bytes().to_vec()),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::KernelObjectHandle;

    use crate::ipc::wire::{BufferDescriptorABW, BufferDescriptorC};
    use crate::ipc::{IpcRouter, ServiceRegistry};
    use crate::result::ResultCode;
    use crate::services::register_default_services;
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };
    use crate::svc::KernelState;

    use super::{
        DEFAULT_PROFILE_NAME, DEFAULT_USER_ID, PROFILE_BASE_SIZE, USER_DATA_SIZE,
        USER_ID_ARRAY_SIZE, USER_ID_SIZE,
    };

    const TEST_BUF_VA: u64 = 0x2000_0000;

    fn setup_acc_env() -> (KernelState, IpcRouter, KernelObjectHandle, MockGuestMem) {
        let (kernel, caller) = make_kernel(viberden_hw_spec::PlatformFacts::SWITCH1);
        let mut reg = ServiceRegistry::new();
        let _set = register_default_services(&mut reg).unwrap();
        let router = IpcRouter::with_registry_and_sd(
            reg,
            Box::new(crate::services::sd_fs::MemorySdFs::new()),
        )
        .unwrap();
        (kernel, router, caller, MockGuestMem::new())
    }

    #[test]
    fn acc_u0_and_profile_commands_and_fail_closed_validation() {
        let (mut kernel, mut router, caller, mut mem) = setup_acc_env();
        let (_gh, acc) = open_direct_session(&mut kernel, &mut router, "acc:u0");

        // Cmd 0: GetUserCount -> 1.
        let r_cnt = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r_cnt.result, ResultCode::SUCCESS);
        assert_eq!(&r_cnt.raw_out[..4], &1_u32.to_le_bytes());

        // Cmd 1: GetUserExistence (valid, unknown, zero, truncated).
        let r_ex_ok = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &DEFAULT_USER_ID),
        );
        assert_eq!(r_ex_ok.result, ResultCode::SUCCESS);
        assert_eq!(r_ex_ok.raw_out[0], 1);

        let other_uid = [0xAAu8; USER_ID_SIZE];
        let r_ex_no = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &other_uid),
        );
        assert_eq!(r_ex_no.result, ResultCode::SUCCESS);
        assert_eq!(r_ex_no.raw_out[0], 0);

        let r_ex_zero = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[0u8; USER_ID_SIZE]),
        );
        assert_eq!(r_ex_zero.result, ResultCode::ACC_INVALID_USER_ID);

        // Cmd 2 (ListAllUsers via Type-C), Cmd 3 (ListOpenUsers via Type-B), Cmd 141 (ListQualifiedUsers).
        let c_desc = BufferDescriptorC {
            address: TEST_BUF_VA,
            size: u16::try_from(USER_ID_ARRAY_SIZE).unwrap(),
        };
        let r_all = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[c_desc], 2, &[]),
        );
        assert_eq!(r_all.result, ResultCode::SUCCESS);
        let out_arr = mem.read_raw(TEST_BUF_VA, USER_ID_ARRAY_SIZE);
        assert_eq!(&out_arr[..USER_ID_SIZE], &DEFAULT_USER_ID);
        assert_eq!(
            &out_arr[USER_ID_SIZE..],
            &[0u8; USER_ID_ARRAY_SIZE - USER_ID_SIZE]
        );

        let b_desc = BufferDescriptorABW {
            address: TEST_BUF_VA + 0x200,
            size: USER_ID_ARRAY_SIZE as u64,
            flags: 0,
        };
        for cmd in [3_u32, 141] {
            let r_list = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[b_desc], &[], cmd, &[]),
            );
            assert_eq!(r_list.result, ResultCode::SUCCESS);
            let got = mem.read_raw(TEST_BUF_VA + 0x200, USER_ID_SIZE);
            assert_eq!(got.as_slice(), &DEFAULT_USER_ID);
        }

        // Missing or undersized output buffer fails closed with ACC_INVALID_ARRAY_LENGTH.
        let r_nobuf = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
        );
        assert_eq!(r_nobuf.result, ResultCode::ACC_INVALID_ARRAY_LENGTH);
        let short_c = BufferDescriptorC {
            address: TEST_BUF_VA,
            size: 8,
        };
        let r_short_c = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[short_c], 2, &[]),
        );
        assert_eq!(r_short_c.result, ResultCode::ACC_INVALID_ARRAY_LENGTH);

        // Cmd 4 (GetLastOpenedUser) + 51/52 (TrySelectUserWithoutInteraction*).
        for cmd in [4_u32, 51, 52] {
            let r_uid = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(r_uid.result, ResultCode::SUCCESS);
            assert_eq!(&r_uid.raw_out[..USER_ID_SIZE], &DEFAULT_USER_ID);
        }

        // Cmd 100/140/160: InitializeApplicationInfo succeeds once, then rejects duplicates.
        let r_init = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 100, &[]),
        );
        assert_eq!(r_init.result, ResultCode::SUCCESS);
        for dup_cmd in [100_u32, 140, 160] {
            let r_dup = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], dup_cmd, &[]),
            );
            assert_eq!(
                r_dup.result,
                ResultCode::ACC_APPLICATION_INFO_ALREADY_INITIALIZED
            );
        }
    }

    #[test]
    fn acc_profile_get_and_get_base_and_fail_closed_validation() {
        let (mut kernel, mut router, caller, mut mem) = setup_acc_env();
        let (_gh, acc) = open_direct_session(&mut kernel, &mut router, "acc:u0");
        let other_uid = [0xAAu8; USER_ID_SIZE];

        // Truncated raw_in (< 16 bytes) fails closed on GetUserExistence (1) and GetProfile (5).
        for cmd_id in [1_u32, 5] {
            let mut short_frame = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, &[1u8; 8]);
            let w1 = u32::from_le_bytes([
                short_frame[4],
                short_frame[5],
                short_frame[6],
                short_frame[7],
            ]);
            let trimmed_w1 = (w1 & !0x3FF) | 8;
            short_frame[4..8].copy_from_slice(&trimmed_w1.to_le_bytes());
            let r_short = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc,
                &mut mem,
                &short_frame,
            );
            assert_eq!(r_short.result, ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }

        // Cmd 5: GetProfile rejects unknown/truncated UID and returns IProfile for DEFAULT_USER_ID.
        let r_prof_bad = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &other_uid),
        );
        assert_eq!(r_prof_bad.result, ResultCode::ACC_INVALID_USER_ID);

        let r_prof = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &DEFAULT_USER_ID),
        );
        assert_eq!(r_prof.result, ResultCode::SUCCESS);
        let profile = resolve_move_session(&kernel, r_prof.move_handles[0]);

        // IProfile::GetBase (1) returns 0x38-byte ProfileBase with DEFAULT_USER_ID + "VibeRden".
        let r_base = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            profile,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(r_base.result, ResultCode::SUCCESS);
        assert!(r_base.raw_out.len() >= PROFILE_BASE_SIZE);
        assert_eq!(&r_base.raw_out[0..0x10], &DEFAULT_USER_ID);
        assert_eq!(
            &r_base.raw_out[0x18..0x18 + DEFAULT_PROFILE_NAME.len()],
            DEFAULT_PROFILE_NAME.as_bytes()
        );

        // IProfile::Get (0) writes 0x80-byte UserData and returns 0x38-byte ProfileBase.
        let ud_desc = BufferDescriptorC {
            address: TEST_BUF_VA + 0x400,
            size: u16::try_from(USER_DATA_SIZE).unwrap(),
        };
        let r_get = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            profile,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[ud_desc], 0, &[]),
        );
        assert_eq!(r_get.result, ResultCode::SUCCESS);
        assert_eq!(
            &r_get.raw_out[..PROFILE_BASE_SIZE],
            &r_base.raw_out[..PROFILE_BASE_SIZE]
        );

        let short_ud = BufferDescriptorABW {
            address: TEST_BUF_VA + 0x400,
            size: 16,
            flags: 0,
        };
        let r_get_bad = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            profile,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[short_ud], &[], 0, &[]),
        );
        assert_eq!(r_get_bad.result, ResultCode::ACC_INVALID_ARRAY_LENGTH);

        // Unimplemented IProfile command fails closed.
        let r_unimpl = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            profile,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 999, &[]),
        );
        assert_eq!(r_unimpl.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }

    #[test]
    fn acc_u1_exposes_list_qualified_users_at_140_and_rejects_u0_init_cmds() {
        let (mut kernel, mut router, caller, mut mem) = setup_acc_env();
        let (_gh, acc_u1) = open_direct_session(&mut kernel, &mut router, "acc:u1");

        let b_desc = BufferDescriptorABW {
            address: TEST_BUF_VA,
            size: USER_ID_ARRAY_SIZE as u64,
            flags: 0,
        };
        let r_qual = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_u1,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[b_desc], &[], 140, &[]),
        );
        assert_eq!(r_qual.result, ResultCode::SUCCESS);
        let got = mem.read_raw(TEST_BUF_VA, USER_ID_SIZE);
        assert_eq!(got.as_slice(), &DEFAULT_USER_ID);

        // acc:u0-only cmd 100/141/160 are not implemented on acc:u1.
        for cmd in [100_u32, 141, 160] {
            let r = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_u1,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[]),
            );
            assert_eq!(r.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
        }

        // Exact `min_required` (16-byte) Type-B buffer succeeds for ListOpenUsers (3).
        let exact_b = BufferDescriptorABW {
            address: TEST_BUF_VA + 0x100,
            size: USER_ID_SIZE as u64,
            flags: 0,
        };
        let r_exact_b = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_u1,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[exact_b], &[], 3, &[]),
        );
        assert_eq!(r_exact_b.result, ResultCode::SUCCESS);
        assert_eq!(
            mem.read_raw(TEST_BUF_VA + 0x100, USER_ID_SIZE).as_slice(),
            &DEFAULT_USER_ID
        );

        // Verify metadata methods on AccountService (u0/u1) and ProfileService.
        let shared = std::sync::Arc::new(std::sync::Mutex::new(super::AccountState::new()));
        let u0_h = super::AccountService::new_u0(std::sync::Arc::clone(&shared));
        let u1_h = super::AccountService::new_u1(std::sync::Arc::clone(&shared));
        let prof_h = super::ProfileService::new("acc:u0", shared);
        assert_eq!(
            crate::ipc::ServiceHandler::interface_name(&u0_h),
            "acc::IAccountServiceForApplication"
        );
        assert_eq!(
            crate::ipc::ServiceHandler::command_table(&u0_h),
            super::ACC_U0_COMMANDS
        );
        assert_eq!(
            crate::ipc::ServiceHandler::interface_name(&u1_h),
            "acc::IAccountServiceForSystemService"
        );
        assert_eq!(
            crate::ipc::ServiceHandler::command_table(&u1_h),
            super::ACC_U1_COMMANDS
        );
        assert_eq!(crate::ipc::ServiceHandler::service_name(&prof_h), "acc:u0");
        assert_eq!(
            crate::ipc::ServiceHandler::interface_name(&prof_h),
            "acc::IProfile"
        );
        assert_eq!(
            crate::ipc::ServiceHandler::command_table(&prof_h),
            super::PROFILE_COMMANDS
        );
    }

    #[test]
    fn acc_registration_stored_users_thumbnail_and_switch_lock() {
        use std::sync::{Arc, Mutex};
        use viberden_hw_spec::PlatformFacts;

        use super::{
            AccountService, AccountState, DEFAULT_USER_ID, SAVE_DATA_THUMBNAIL_SIZE,
            USER_ID_ARRAY_SIZE,
        };

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(AccountState::new()));
        let s0 = Arc::clone(&state);
        router
            .registry_mut()
            .register("acc:u0", move || {
                Box::new(AccountService::new_u0(Arc::clone(&s0)))
            })
            .expect("register acc:u0");
        let s1 = Arc::clone(&state);
        router
            .registry_mut()
            .register("acc:u1", move || {
                Box::new(AccountService::new_u1(Arc::clone(&s1)))
            })
            .expect("register acc:u1");

        let (_gh0, acc_u0) = open_direct_session(&mut kernel, &mut router, "acc:u0");
        let (_gh1, acc_u1) = open_direct_session(&mut kernel, &mut router, "acc:u1");
        let mut mem = MockGuestMem::new();

        // 50: IsUserRegistrationRequestPermitted, 150: IsUserAccountSwitchLocked.
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_u0,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 50, &[]),
            )
            .raw_out[0],
            0
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_u0,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 150, &[]),
            )
            .raw_out[0],
            0
        );

        // 60 / 131: ListOpenContextStoredUsers is empty until StoreOpenContext (160) of the
        // application manager keeps the open user.
        let b_users = [BufferDescriptorABW {
            address: TEST_BUF_VA,
            size: USER_ID_ARRAY_SIZE as u64,
            flags: 0,
        }];
        for stored in [false, true] {
            if stored {
                let manager = send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_u0,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
                );
                let manager = resolve_move_session(&kernel, manager.move_handles[0]);
                let store = send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    manager,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &[], &[], 160, &[]),
                );
                assert_eq!(store.result, ResultCode::SUCCESS);
            }
            let mut expected = [0_u8; USER_ID_ARRAY_SIZE];
            if stored {
                expected[..DEFAULT_USER_ID.len()].copy_from_slice(&DEFAULT_USER_ID);
            }
            for cmd in [60_u32, 131] {
                mem.write_raw(TEST_BUF_VA, &[0xAA; USER_ID_ARRAY_SIZE]);
                let listed = send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    acc_u0,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &b_users, &[], cmd, &[]),
                );
                assert_eq!(listed.result, ResultCode::SUCCESS);
                assert_eq!(mem.read_raw(TEST_BUF_VA, USER_ID_ARRAY_SIZE), expected);
            }
        }

        // 110: StoreSaveDataThumbnail on acc:u0 and acc:u1 (16-byte uid + SAVE_DATA_THUMBNAIL_SIZE).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                acc_u0,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 110, &DEFAULT_USER_ID),
            )
            .result,
            ResultCode::ACC_INVALID_ARRAY_LENGTH
        );
        let a_thumb = [BufferDescriptorABW {
            address: TEST_BUF_VA,
            size: SAVE_DATA_THUMBNAIL_SIZE as u64,
            flags: 0,
        }];
        for sess in [acc_u0, acc_u1] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &a_thumb, &[], &[], 110, &DEFAULT_USER_ID),
                )
                .result,
                ResultCode::SUCCESS
            );
        }
    }

    #[test]
    fn acc_baas_managers() {
        use std::sync::{Arc, Mutex};
        use viberden_hw_spec::PlatformFacts;

        use super::{AccountService, AccountState, DEFAULT_USER_ID};

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(AccountState::new()));
        let s0 = Arc::clone(&state);
        router
            .registry_mut()
            .register("acc:u0", move || {
                Box::new(AccountService::new_u0(Arc::clone(&s0)))
            })
            .expect("register acc:u0");
        let s1 = Arc::clone(&state);
        router
            .registry_mut()
            .register("acc:u1", move || {
                Box::new(AccountService::new_u1(Arc::clone(&s1)))
            })
            .expect("register acc:u1");

        let (_gh0, acc_u0) = open_direct_session(&mut kernel, &mut router, "acc:u0");
        let (_gh1, acc_u1) = open_direct_session(&mut kernel, &mut router, "acc:u1");
        let mut mem = MockGuestMem::new();

        // 101: GetBaasAccountManagerForApplication + cmds 0,1,2,3 (no-buffer & buffered),4,130,136,160.
        let r101 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_u0,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 101, &[]),
        );
        assert_eq!(r101.result, ResultCode::SUCCESS);
        let mgr_sess = resolve_move_session(&kernel, r101.move_handles[0]);

        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
            )
            .raw_out
            .len()
                >= 8
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );
        // Cmd 3 without buffer returns 0 cleanly.
        assert_eq!(
            &send_cmif(
                &mut router,
                &mut kernel,
                caller,
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &[]),
            )
            .raw_out[..4],
            &0_u32.to_le_bytes()
        );
        let b_tok = [BufferDescriptorABW {
            address: TEST_BUF_VA,
            size: 0x100,
            flags: 0,
        }];
        for cmd in [3_u32, 4, 130, 136] {
            assert_eq!(
                send_cmif(
                    &mut router,
                    &mut kernel,
                    caller,
                    mgr_sess,
                    &mut mem,
                    &build_cmif_req(false, &[], &[], &[], &b_tok, &[], cmd, &[]),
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
                mgr_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 160, &[]),
            )
            .result,
            ResultCode::SUCCESS
        );

        // 102: GetBaasAccountManagerForSystemService on acc:u1.
        let r102 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_u1,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 102, &DEFAULT_USER_ID),
        );
        assert_eq!(r102.result, ResultCode::SUCCESS);
    }

    #[test]
    fn acc_profile_image() {
        use std::sync::{Arc, Mutex};
        use viberden_hw_spec::PlatformFacts;

        use super::{AccountService, AccountState, DEFAULT_USER_ID};

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(AccountState::new()));
        router
            .registry_mut()
            .register("acc:u0", move || {
                Box::new(AccountService::new_u0(Arc::clone(&state)))
            })
            .expect("register acc:u0");
        let (_gh0, acc_u0) = open_direct_session(&mut kernel, &mut router, "acc:u0");
        let mut mem = MockGuestMem::new();

        // IProfile::{10: GetImageSize, 11: LoadImage}.
        let r_prof = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            acc_u0,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &DEFAULT_USER_ID),
        );
        let prof_sess = resolve_move_session(&kernel, r_prof.move_handles[0]);
        let r_sz = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prof_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 10, &[]),
        );
        assert_eq!(r_sz.result, ResultCode::SUCCESS);
        let img_sz = u32::from_le_bytes(r_sz.raw_out[..4].try_into().expect("u32")) as usize;
        let b_img = [BufferDescriptorABW {
            address: TEST_BUF_VA,
            size: img_sz as u64,
            flags: 0,
        }];
        let r_img = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            prof_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &b_img, &[], 11, &[]),
        );
        assert_eq!(r_img.result, ResultCode::SUCCESS);
        let image = mem.read_raw(TEST_BUF_VA, img_sz);
        // Walks the segments as a decoder does: a 256x256 frame in three components, then the scan.
        assert_eq!(image[..2], [0xFF, 0xD8]);
        let mut at = 2;
        let mut frame = None;
        while image[at + 1] != 0xDA {
            assert_eq!(image[at], 0xFF, "segment at {at}");
            if image[at + 1] == 0xC0 {
                frame = Some(&image[at + 5..at + 10]);
            }
            at += 2 + usize::from(u16::from_be_bytes([image[at + 2], image[at + 3]]));
        }
        assert_eq!(frame, Some(&[1, 0, 1, 0, 3][..]));
        // Six blocks of two bits for each of the 255 squares after the first, which takes 32 bits.
        let scan = &image[at + 14..];
        assert_eq!(scan.len(), 4 + 382 + 1 + 2);
        assert_eq!(scan[scan.len() - 2..], [0xFF, 0xD9]);
    }
}
