//! Horizon OS `psm` / `psm:manu` power-state services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/ptm/psm.cpp`, `psm.h`.
//! Implements:
//! - [`PsmServer`] (`psm::IPsmServer` for `psm`):
//!   `0:GetBatteryChargePercentage`, `1:GetChargerType`, `7:OpenSession`,
//!   `12:GetBatteryVoltageState`, `15:GetBatteryAgePercentage`, `17:GetBatteryChargeInfoFields`.
//! - [`PsmSession`] (`psm::IPsmSession`):
//!   `0:BindStateChangeEvent`, `1:UnbindStateChangeEvent`,
//!   `2:SetChargerTypeChangeEventEnabled`, `3:SetPowerSupplyChangeEventEnabled`,
//!   `4:SetBatteryVoltageStateChangeEventEnabled`.
//! - [`PsmManuService`] (`psm:manu::IPsmServer`, fail-closed on unimplemented commands):
//!   `0:EnableVdd50StateControl`, `1:DisableVdd50StateControl`, `2:SetVdd50State`.

use std::sync::{Arc, Mutex};

use viberden_types::KernelObjectHandle;

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, OutObject, ServiceCmdMeta, ServiceCmdStatus,
    ServiceHandler,
};
use crate::result::ResultCode;

/// Default battery charge percentage reported on docked/AC retail Switch 1 (`100%`).
pub const DEFAULT_BATTERY_CHARGE_PERCENTAGE: u32 = 100;
/// Size of `BatteryChargeInfoFields` raw output struct (`0x54` bytes, SDK 17.0.0+).
pub const BATTERY_CHARGE_INFO_FIELDS_SIZE: usize = 0x54;

/// Horizon OS `psm` charger type enumeration.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub enum ChargerType {
    /// Unplugged (`0`).
    Unplugged = 0,
    /// Regular AC/dock charger (`1`).
    RegularCharger = 1,
    /// Low-power USB charger (`2`).
    LowPowerCharger = 2,
    /// Unknown charger (`3`).
    Unknown = 3,
}

/// Static command table for `psm::IPsmServer` (`psm`).
pub const PSM_SERVER_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetBatteryChargePercentage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "GetChargerType",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "EnableBatteryCharging",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "DisableBatteryCharging",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "IsBatteryChargingEnabled",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "AcquireControllerPowerSupply",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "ReleaseControllerPowerSupply",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "OpenSession",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "EnableEnoughPowerChargeEmulation",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "DisableEnoughPowerChargeEmulation",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "EnableFastBatteryCharging",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "DisableFastBatteryCharging",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GetBatteryVoltageState",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "GetRawBatteryChargePercentage",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "IsEnoughPowerSupplied",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "GetBatteryAgePercentage",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "GetBatteryChargeInfoEvent",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "GetBatteryChargeInfoFields",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "GetBatteryChargeCalibratedEvent",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `psm::IPsmSession`.
pub const PSM_SESSION_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "BindStateChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "UnbindStateChangeEvent",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "SetChargerTypeChangeEventEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SetPowerSupplyChangeEventEnabled",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "SetBatteryVoltageStateChangeEventEnabled",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Per-session deterministic power-state shared across `psm` and `IPsmSession`.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct PsmState {
    /// Reported battery charge percentage (`0..=100`).
    pub battery_charge_percentage: u32,
    /// Reported charger type (`1` = `RegularCharger`).
    pub charger_type: ChargerType,
    /// Number of `IPsmSession` instances opened.
    pub sessions_opened: u64,
}

impl Default for PsmState {
    fn default() -> Self {
        Self::new()
    }
}

impl PsmState {
    /// Creates a deterministic default [`PsmState`] (100% charged, regular charger connected).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            battery_charge_percentage: DEFAULT_BATTERY_CHARGE_PERCENTAGE,
            charger_type: ChargerType::RegularCharger,
            sessions_opened: 0,
        }
    }
}

/// Static command table for `psm:manu::IPsmServer`.
pub const PSM_MANU_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "EnableVdd50StateControl",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "DisableVdd50StateControl",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "SetVdd50State",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Horizon OS `psm::IPsmServer` service handler (`psm`).
#[derive(Debug, viberden_state::SaveState)]
pub struct PsmServer {
    state: Arc<Mutex<PsmState>>,
}

impl Default for PsmServer {
    fn default() -> Self {
        Self::new()
    }
}

impl PsmServer {
    /// Creates a `psm` handler with fresh [`PsmState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(PsmState::new())))
    }

    /// Creates a `psm` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<PsmState>>) -> Self {
        Self { state }
    }
}

fn write_u32_le(buf: &mut [u8], offset: usize, val: u32) {
    if let Some(end) = offset.checked_add(4)
        && let Some(dst) = buf.get_mut(offset..end)
    {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

fn write_u8(buf: &mut [u8], offset: usize, val: u8) {
    if let Some(dst) = buf.get_mut(offset) {
        *dst = val;
    }
}

impl ServiceHandler for PsmServer {
    crate::ipc::saved_service!(PsmServer);

    fn service_name(&self) -> &'static str {
        "psm"
    }

    fn interface_name(&self) -> &'static str {
        "psm::IPsmServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PSM_SERVER_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // GetBatteryChargePercentage
            0 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(guard.battery_charge_percentage.to_le_bytes().to_vec())
            }
            // GetChargerType
            1 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw((guard.charger_type as u32).to_le_bytes().to_vec())
            }
            // OpenSession
            7 => {
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.sessions_opened = guard.sessions_opened.saturating_add(1);
                drop(guard);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::Interface(Box::new(PsmSession::new(
                        "psm",
                        Arc::clone(&self.state),
                    )))],
                    always_move_handles: false,
                }
            }
            // GetBatteryVoltageState
            12 => IpcResponse::ok_raw(0_u32.to_le_bytes().to_vec()),
            // GetBatteryAgePercentage
            15 => IpcResponse::ok_raw(1.0_f64.to_le_bytes().to_vec()),
            // GetBatteryChargeInfoFields
            17 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let pct = f32::from(
                    u16::try_from(guard.battery_charge_percentage.min(100)).unwrap_or(100),
                );
                let charger = guard.charger_type as u32;
                let charging = u8::from(guard.charger_type != ChargerType::Unplugged);
                drop(guard);

                let mut buf = [0u8; BATTERY_CHARGE_INFO_FIELDS_SIZE];
                // input_current_limit (0x00), boost_mode_current_limit (0x04),
                // fast_charge_current_limit (0x08)
                write_u32_le(&mut buf, 0x00, 100);
                write_u32_le(&mut buf, 0x04, 100);
                write_u32_le(&mut buf, 0x08, 100);
                // charger_type (0x10), battery_charging (0x15)
                write_u32_le(&mut buf, 0x10, charger);
                write_u8(&mut buf, 0x15, charging);
                // battery_charge_percentage (0x20), battery_age_percentage (0x28)
                write_u32_le(&mut buf, 0x20, pct.to_bits());
                write_u32_le(&mut buf, 0x28, pct.to_bits());
                // charger_input_voltage_limit (0x34)
                write_u32_le(&mut buf, 0x34, 100);
                IpcResponse::ok_raw(buf.to_vec())
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `psm:manu::IPsmServer` handler (fail-closed on unimplemented commands).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct PsmManuService;

impl PsmManuService {
    /// Creates a `psm:manu` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for PsmManuService {
    crate::ipc::saved_service!(PsmManuService);

    fn service_name(&self) -> &'static str {
        "psm:manu"
    }

    fn interface_name(&self) -> &'static str {
        "psm:manu::IPsmServer"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PSM_MANU_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
        IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
    }
}

const PSM_SIGNAL_STATE_CHANGE: u8 = 1 << 0;
const PSM_SIGNAL_CHARGER_TYPE: u8 = 1 << 1;
const PSM_SIGNAL_POWER_SUPPLY: u8 = 1 << 2;
const PSM_SIGNAL_BATTERY_VOLTAGE: u8 = 1 << 3;

/// Horizon OS `psm::IPsmSession` sub-interface returned by `IPsmServer::OpenSession`.
#[derive(Debug, viberden_state::SaveState)]
pub struct PsmSession {
    service_name: &'static str,
    _state: Arc<Mutex<PsmState>>,
    state_change_event: Option<KernelObjectHandle>,
    signal_mask: u8,
}

impl PsmSession {
    /// Creates an `IPsmSession` bound to `service_name` and `state`.
    #[must_use]
    pub const fn new(service_name: &'static str, state: Arc<Mutex<PsmState>>) -> Self {
        Self {
            service_name,
            _state: state,
            state_change_event: None,
            signal_mask: 0,
        }
    }

    fn set_signal_flag(&mut self, bit: u8, enabled: bool) {
        if enabled {
            self.signal_mask |= bit;
        } else {
            self.signal_mask &= !bit;
        }
    }

    fn ensure_state_change_event(
        &mut self,
        ctx: &mut IpcContext<'_>,
    ) -> Result<KernelObjectHandle, ResultCode> {
        if let Some(ev) = self.state_change_event {
            return Ok(ev);
        }
        let ev = ctx.create_owned_event(false)?;
        self.state_change_event = Some(ev);
        Ok(ev)
    }
}

impl ServiceHandler for PsmSession {
    crate::ipc::saved_service!(PsmSession);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "psm::IPsmSession"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        PSM_SESSION_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // BindStateChangeEvent
            0 => {
                let ev = match self.ensure_state_change_event(ctx) {
                    Ok(h) => h,
                    Err(rc) => return IpcResponse::err(rc),
                };
                self.set_signal_flag(PSM_SIGNAL_STATE_CHANGE, true);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: Vec::new(),
                    out_buffers_c: Vec::new(),
                    out_objects: vec![OutObject::CopyHandle(ev)],
                    always_move_handles: false,
                }
            }
            // UnbindStateChangeEvent
            1 => {
                self.set_signal_flag(PSM_SIGNAL_STATE_CHANGE, false);
                IpcResponse::ok()
            }
            // SetChargerTypeChangeEventEnabled
            2 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.set_signal_flag(PSM_SIGNAL_CHARGER_TYPE, flag != 0);
                IpcResponse::ok()
            }
            // SetPowerSupplyChangeEventEnabled
            3 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.set_signal_flag(PSM_SIGNAL_POWER_SUPPLY, flag != 0);
                IpcResponse::ok()
            }
            // SetBatteryVoltageStateChangeEventEnabled
            4 => {
                let Some(&flag) = req.raw_in.first() else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                self.set_signal_flag(PSM_SIGNAL_BATTERY_VOLTAGE, flag != 0);
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }

    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        if let Some(ev) = self.state_change_event.take() {
            let _ = ctx.release_service_ref(ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::ipc::{IpcBridge, IpcRouter};
    use crate::services::test_harness::{
        MockGuestMem, build_cmif_req, make_kernel, open_direct_session, resolve_move_session,
        send_cmif,
    };

    fn build_exact_raw_cmif(cmd_id: u32, raw_in: &[u8]) -> [u8; 256] {
        let mut frame = build_cmif_req(false, &[], &[], &[], &[], &[], cmd_id, raw_in);
        let raw_words = raw_in.len().div_ceil(4);
        let data_words = u32::try_from(6usize.saturating_add(raw_words)).expect("words");
        let w1 = u32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]);
        frame[4..8].copy_from_slice(&((w1 & !0x3FF) | data_words).to_le_bytes());
        frame
    }

    #[test]
    fn psm_reports_battery_charger_and_session_events() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(PsmState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("psm", move || {
                Box::new(PsmServer::with_state(Arc::clone(&s)))
            })
            .expect("register psm");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "psm");
        let mut mem = MockGuestMem::new();

        // GetBatteryChargePercentage (0) -> 100.
        let r0 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r0.result, ResultCode::SUCCESS);
        assert_eq!(r0.raw_out.get(..4), Some(100_u32.to_le_bytes().as_slice()));

        // GetChargerType (1) -> 1 (RegularCharger).
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        assert_eq!(r1.raw_out.get(..4), Some(1_u32.to_le_bytes().as_slice()));

        // GetBatteryVoltageState (12) -> 0, GetBatteryAgePercentage (15) -> 1.0_f64.
        let r12 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 12, &[]),
        );
        assert_eq!(r12.result, ResultCode::SUCCESS);
        assert_eq!(r12.raw_out.get(..4), Some(0_u32.to_le_bytes().as_slice()));

        let r15 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 15, &[]),
        );
        assert_eq!(r15.result, ResultCode::SUCCESS);
        assert_eq!(r15.raw_out.get(..8), Some(1.0_f64.to_le_bytes().as_slice()));

        // GetBatteryChargeInfoFields (17) -> >= 0x54 bytes.
        let r17 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 17, &[]),
        );
        assert_eq!(r17.result, ResultCode::SUCCESS);
        assert!(r17.raw_out.len() >= BATTERY_CHARGE_INFO_FIELDS_SIZE);

        // OpenSession (7) -> IPsmSession.
        let r7 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(r7.result, ResultCode::SUCCESS);
        assert_eq!(state.lock().expect("lock").sessions_opened, 1);
        assert_ne!(r7.move_handles.len(), 0);
        let psm_sess = resolve_move_session(&kernel, r7.move_handles[0]);

        // BindStateChangeEvent (0) -> 1 copy handle.
        let rb = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            psm_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(rb.result, ResultCode::SUCCESS);
        assert_eq!(rb.copy_handles.len(), 1);

        // SetChargerTypeChangeEventEnabled (2), SetPowerSupplyChangeEventEnabled (3),
        // SetBatteryVoltageStateChangeEventEnabled (4), UnbindStateChangeEvent (1).
        for cmd in [2_u32, 3, 4] {
            let re = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                psm_sess,
                &mut mem,
                &build_cmif_req(false, &[], &[], &[], &[], &[], cmd, &[1]),
            );
            assert_eq!(re.result, ResultCode::SUCCESS);
            let r_short = send_cmif(
                &mut router,
                &mut kernel,
                caller,
                psm_sess,
                &mut mem,
                &build_exact_raw_cmif(cmd, &[]),
            );
            assert_eq!(r_short.result, ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let ru = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            psm_sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(ru.result, ResultCode::SUCCESS);
        router.reclaim_session(&mut kernel, psm_sess);
    }

    #[test]
    fn psm_manu_fails_closed() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("psm:manu", || Box::new(PsmManuService::new()))
            .expect("register psm:manu");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "psm:manu");
        let mut mem = MockGuestMem::new();
        let r = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }
}
