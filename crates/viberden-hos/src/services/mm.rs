//! Horizon OS `mm:u` multimedia/clock-rate request service (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/mm/mm_u.cpp`.
//! Implements all 8 `mm:u` commands:
//! `0:InitializeOld`, `1:FinalizeOld`, `2:SetAndWaitOld`, `3:GetOld`,
//! `4:Initialize`, `5:Finalize`, `6:SetAndWait`, `7:Get`.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Maximum concurrent `mm:u` tracking sessions per `MmState`.
pub const MAX_MM_SESSIONS: usize = 256;

/// Static command table for `mm:u`.
pub const MM_USER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "InitializeOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "FinalizeOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "SetAndWaitOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "GetOld",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "Initialize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "Finalize",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "SetAndWait",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "Get",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Horizon OS `mm:u` hardware module identifier.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub enum MmModule {
    /// CPU (`0`).
    Cpu = 0,
    /// GPU (`1`).
    Gpu = 1,
    /// EMC (`2`).
    Emc = 2,
    /// `SYS_BUS` (`3`).
    SysBus = 3,
    /// `M_SELECT` (`4`).
    MSelect = 4,
    /// NVDEC (`5`).
    Nvdec = 5,
    /// NVENC (`6`).
    Nvenc = 6,
    /// NVJPG (`7`).
    Nvjpg = 7,
    /// TEST (`8`).
    Test = 8,
}

impl MmModule {
    /// Decodes a raw `u32` into [`MmModule`], rejecting unknown values.
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Cpu),
            1 => Some(Self::Gpu),
            2 => Some(Self::Emc),
            3 => Some(Self::SysBus),
            4 => Some(Self::MSelect),
            5 => Some(Self::Nvdec),
            6 => Some(Self::Nvenc),
            7 => Some(Self::Nvjpg),
            8 => Some(Self::Test),
            _ => None,
        }
    }
}

/// Active `mm:u` clock-rate session entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct MmSession {
    /// Target hardware module.
    pub module: MmModule,
    /// Assigned 1-based request identifier.
    pub request_id: u32,
    /// Minimum requested clock rate / level.
    pub min: u32,
    /// Maximum requested clock rate / level (`-1` for unbounded).
    pub max: i32,
    /// Whether the event uses auto-clear mode (`event_clear_mode == 1`).
    pub is_auto_clear_event: bool,
}

/// Per-session state for `mm:u`.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct MmState {
    /// Active `mm:u` sessions (bounded by [`MAX_MM_SESSIONS`]).
    pub sessions: Vec<MmSession>,
    /// Next 1-based request identifier.
    pub next_request_id: u32,
}

impl Default for MmState {
    fn default() -> Self {
        Self::new()
    }
}

impl MmState {
    /// Creates an empty [`MmState`] with `next_request_id = 1`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            sessions: Vec::new(),
            next_request_id: 1,
        }
    }

    /// Creates a new `mm:u` session for `module` and returns its assigned `request_id`.
    pub fn initialize(
        &mut self,
        module: MmModule,
        is_auto_clear_event: bool,
    ) -> Result<u32, ResultCode> {
        if self.sessions.len() >= MAX_MM_SESSIONS {
            return Err(ResultCode::KERNEL_OUT_OF_SESSIONS);
        }
        let id = self.next_request_id;
        self.next_request_id = self.next_request_id.wrapping_add(1).max(1);
        self.sessions.push(MmSession {
            module,
            request_id: id,
            min: 0,
            max: -1,
            is_auto_clear_event,
        });
        Ok(id)
    }

    /// Removes the first session matching `module`.
    pub fn finalize_old(&mut self, module: MmModule) {
        if let Some(pos) = self.sessions.iter().position(|s| s.module == module) {
            self.sessions.remove(pos);
        }
    }

    /// Updates `(min, max)` on the first session matching `module`.
    pub fn set_and_wait_old(&mut self, module: MmModule, min: u32, max: i32) {
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.module == module) {
            sess.min = min;
            sess.max = max;
        }
    }

    /// Returns `min` for the first session matching `module`, or `0` if none exists.
    #[must_use]
    pub fn get_old(&self, module: MmModule) -> u32 {
        self.sessions
            .iter()
            .find(|s| s.module == module)
            .map_or(0, |s| s.min)
    }

    /// Removes the session matching `request_id`.
    pub fn finalize(&mut self, request_id: u32) {
        if let Some(pos) = self
            .sessions
            .iter()
            .position(|s| s.request_id == request_id)
        {
            self.sessions.remove(pos);
        }
    }

    /// Updates `(min, max)` on the session matching `request_id`.
    pub fn set_and_wait(&mut self, request_id: u32, min: u32, max: i32) {
        if let Some(sess) = self
            .sessions
            .iter_mut()
            .find(|s| s.request_id == request_id)
        {
            sess.min = min;
            sess.max = max;
        }
    }

    /// Returns `min` for the session matching `request_id`, or `0` if none exists.
    #[must_use]
    pub fn get(&self, request_id: u32) -> u32 {
        self.sessions
            .iter()
            .find(|s| s.request_id == request_id)
            .map_or(0, |s| s.min)
    }
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_i32_le(buf: &[u8], offset: usize) -> Option<i32> {
    read_u32_le(buf, offset).map(u32::cast_signed)
}

/// Horizon OS `mm:u` service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct MmUser {
    state: Arc<Mutex<MmState>>,
}

impl Default for MmUser {
    fn default() -> Self {
        Self::new()
    }
}

impl MmUser {
    /// Creates an `mm:u` handler with fresh [`MmState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(MmState::new())))
    }

    /// Creates an `mm:u` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<MmState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for MmUser {
    crate::ipc::saved_service!(MmUser);

    fn service_name(&self) -> &'static str {
        "mm:u"
    }

    fn interface_name(&self) -> &'static str {
        "mm:u"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        MM_USER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // InitializeOld / Initialize
            0 | 4 => {
                let (Some(raw_mod), Some(_prio), Some(clear_mode)) = (
                    read_u32_le(req.raw_in, 0),
                    read_u32_le(req.raw_in, 4),
                    read_u32_le(req.raw_in, 8),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(module) = MmModule::from_u32(raw_mod) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.initialize(module, clear_mode == 1) {
                    Ok(id) => {
                        if req.cmd_id == 4 {
                            IpcResponse::ok_raw(id.to_le_bytes().to_vec())
                        } else {
                            IpcResponse::ok()
                        }
                    }
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // FinalizeOld
            1 => {
                let Some(raw_mod) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(module) = MmModule::from_u32(raw_mod) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.finalize_old(module);
                IpcResponse::ok()
            }
            // SetAndWaitOld
            2 => {
                let (Some(raw_mod), Some(min), Some(max)) = (
                    read_u32_le(req.raw_in, 0),
                    read_u32_le(req.raw_in, 4),
                    read_i32_le(req.raw_in, 8),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(module) = MmModule::from_u32(raw_mod) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.set_and_wait_old(module, min, max);
                IpcResponse::ok()
            }
            // GetOld
            3 => {
                let Some(raw_mod) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(module) = MmModule::from_u32(raw_mod) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.get_old(module).to_le_bytes().to_vec())
            }
            // Finalize
            5 => {
                let Some(id) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.finalize(id);
                IpcResponse::ok()
            }
            // SetAndWait
            6 => {
                let (Some(id), Some(min), Some(max)) = (
                    read_u32_le(req.raw_in, 0),
                    read_u32_le(req.raw_in, 4),
                    read_i32_le(req.raw_in, 8),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.set_and_wait(id, min, max);
                IpcResponse::ok()
            }
            // Get
            7 => {
                let Some(id) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.get(id).to_le_bytes().to_vec())
            }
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
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    fn pack_u32s(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len().saturating_mul(4));
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn build_exact_raw_cmif(cmd_id: u32, raw_in: &[u8]) -> [u8; 256] {
        let mut frame = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, raw_in);
        let raw_words = raw_in.len().div_ceil(4);
        let data_words = u32::try_from(6usize.saturating_add(raw_words)).expect("words");
        let w1 = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
        frame[4..8].copy_from_slice(&((w1 & !0x3FF) | data_words).to_le_bytes());
        frame
    }

    #[test]
    fn mm_user_old_and_new_session_lifecycle() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(MmState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("mm:u", move || Box::new(MmUser::with_state(Arc::clone(&s))))
            .expect("register mm:u");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "mm:u");
        let mut mem = MockGuestMem::new();

        // Initialize (4) -> returns request_id = 1.
        let r_init = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &pack_u32s(&[1, 0, 1])),
        );
        assert_eq!(r_init.result, ResultCode::SUCCESS);
        assert_eq!(
            r_init.raw_out.get(..4),
            Some(1_u32.to_le_bytes().as_slice())
        );

        // SetAndWait (6) and Get (7).
        let r_set = send_cmif(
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
                6,
                &pack_u32s(&[1, 768_000_000, (-1_i32).cast_unsigned()]),
            ),
        );
        assert_eq!(r_set.result, ResultCode::SUCCESS);

        let r_get = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &pack_u32s(&[1])),
        );
        assert_eq!(r_get.result, ResultCode::SUCCESS);
        assert_eq!(
            r_get.raw_out.get(..4),
            Some(768_000_000_u32.to_le_bytes().as_slice())
        );

        // Finalize (5) -> Get returns 0.
        let r_fin = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 5, &pack_u32s(&[1])),
        );
        assert_eq!(r_fin.result, ResultCode::SUCCESS);
        let r_get2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &pack_u32s(&[1])),
        );
        assert_eq!(
            r_get2.raw_out.get(..4),
            Some(0_u32.to_le_bytes().as_slice())
        );

        // InitializeOld (0), SetAndWaitOld (2), GetOld (3), FinalizeOld (1).
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &pack_u32s(&[0, 0, 0])),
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
                &build_cmif_req(
                    false,
                    &[],
                    &[],
                    &[],
                    &[],
                    &[],
                    2,
                    &pack_u32s(&[0, 1020, 1785])
                ),
            )
            .result,
            ResultCode::SUCCESS
        );
        let r_get_old = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 3, &pack_u32s(&[0])),
        );
        assert_eq!(
            r_get_old.raw_out.get(..4),
            Some(1020_u32.to_le_bytes().as_slice())
        );
        assert_eq!(
            send_cmif(
                &mut router,
                &mut kernel,
                caller,
                sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &pack_u32s(&[0])),
            )
            .result,
            ResultCode::SUCCESS
        );
        assert_eq!(state.lock().expect("lock").sessions.len(), 0);
    }

    #[test]
    fn mm_user_validates_inputs_and_session_capacity() {
        let mut st = MmState::new();
        for _ in 0..MAX_MM_SESSIONS {
            assert!(st.initialize(MmModule::Cpu, false).is_ok());
        }
        assert_eq!(
            st.initialize(MmModule::Cpu, false),
            Err(ResultCode::KERNEL_OUT_OF_SESSIONS)
        );

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("mm:u", || Box::new(MmUser::new()))
            .expect("register mm:u");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "mm:u");
        let mut mem = MockGuestMem::new();

        // Short raw_in fails with CMIF_INVALID_IN_RAW_SIZE.
        let r_short = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_exact_raw_cmif(4, &[0; 8]),
        );
        assert_eq!(r_short.result, ResultCode::CMIF_INVALID_IN_RAW_SIZE);

        // Invalid MmModule enum fails with KERNEL_INVALID_ENUM_VALUE.
        let r_bad_mod = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &pack_u32s(&[99, 0, 0])),
        );
        assert_eq!(r_bad_mod.result, ResultCode::KERNEL_INVALID_ENUM_VALUE);

        // Unknown command fails with KERNEL_NOT_IMPLEMENTED.
        let r_unk = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 99, &[]),
        );
        assert_eq!(r_unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }
}
