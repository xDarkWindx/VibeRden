//! Horizon OS `fatal:u` / `fatal:p` fatal-error reporting services (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/fatal/fatal.cpp`, `fatal_u.cpp`, `fatal_p.cpp`.
//! Implements:
//! - [`FatalService`] (`fatal:u` / `fatal::IService`): records structured fatal diagnostics in
//!   per-session [`FatalState`] and returns cleanly without panicking.
//! - [`FatalPrivateService`] (`fatal:p` / `fatal::IService`): fail-closed on unimplemented
//!   commands (`0:GetFatalEvent`, `10:GetFatalContext`).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
    SessionStopRequest,
};
use crate::result::ResultCode;

/// Exact byte size of Horizon OS `FatalInfo` CPU context (`0x250` bytes).
pub const FATAL_INFO_SIZE: usize = 0x250;
/// Maximum structured fatal reports retained in [`FatalState`].
pub const MAX_FATAL_REPORTS: usize = 64;

/// Static command table for `fatal:u` (`fatal::IService`).
pub const FATAL_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "ThrowFatal",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "ThrowFatalWithPolicy",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "ThrowFatalWithCpuContext",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `fatal:p` (`fatal::IService`).
pub const FATAL_PRIVATE_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetFatalEvent",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "GetFatalContext",
        status: ServiceCmdStatus::Unimplemented,
    },
];
/// Horizon OS fatal error policy (`FatalType`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FatalPolicy {
    /// Generate error report and display error screen (`0`).
    ErrorReportAndScreen = 0,
    /// Generate error report only (`1`).
    ErrorReport = 1,
    /// Display error screen only (`2`).
    ErrorScreen = 2,
}

impl FatalPolicy {
    /// Decodes a raw `u32` into [`FatalPolicy`].
    #[must_use]
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::ErrorReportAndScreen),
            1 => Some(Self::ErrorReport),
            2 => Some(Self::ErrorScreen),
            _ => None,
        }
    }

    /// Returns the raw byte representation of [`FatalPolicy`].
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        match self {
            Self::ErrorReportAndScreen => 0,
            Self::ErrorReport => 1,
            Self::ErrorScreen => 2,
        }
    }
}

/// CPU architecture recorded in `FatalInfo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FatalArch {
    /// AArch64 (`0`).
    AArch64,
    /// `AArch32` (`1`).
    AArch32,
    /// Unrecognized architecture tag.
    Unknown(u32),
}

/// Parsed CPU context from a `ThrowFatalWithCpuContext` Type-0x05 (`Buffer A`) payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FatalCpuContext {
    /// Stack pointer (`SP`).
    pub sp: u64,
    /// Program counter (`PC`).
    pub pc: u64,
    /// Processor state (`PSTATE`).
    pub pstate: u64,
    /// Exception syndrome register (`ESR`).
    pub esr: u64,
    /// Fault address register (`FAR`).
    pub far: u64,
    /// Program entry point.
    pub program_entry_point: u64,
    /// Bitmask of populated registers.
    pub set_flags: u64,
    /// Number of valid backtrace entries (clamped to `32`).
    pub backtrace_size: u32,
    /// CPU architecture.
    pub arch: FatalArch,
    /// First `min(backtrace_size, 32)` backtrace addresses.
    pub backtrace: Vec<u64>,
}

/// Structured fatal diagnostic entry recorded in [`FatalState`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FatalReport {
    /// Service name that received the fatal call (`"fatal:u"` or `"fatal:p"`).
    pub service_name: &'static str,
    /// Raw 32-bit Horizon OS [`ResultCode`] supplied by the guest.
    pub error_code: ResultCode,
    /// Requested [`FatalPolicy`].
    pub policy: FatalPolicy,
    /// Optional parsed CPU context when `ThrowFatalWithCpuContext` was called with a valid buffer.
    pub cpu_context: Option<FatalCpuContext>,
}

/// Per-session bounded fatal diagnostic log.
#[derive(Debug, Clone, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct FatalState {
    /// Most recent fatal reports (bounded by [`MAX_FATAL_REPORTS`]).
    #[state(skip, reason = "for the log of this session")]
    pub reports: VecDeque<FatalReport>,
    /// Total fatal calls observed in this session (including evicted entries).
    #[state(skip, reason = "for the log of this session")]
    pub total_fatal_count: u64,
}

impl FatalState {
    /// Creates an empty [`FatalState`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            reports: VecDeque::new(),
            total_fatal_count: 0,
        }
    }

    /// Records `report`, evicting the oldest entry if [`MAX_FATAL_REPORTS`] is reached.
    pub fn record(&mut self, report: FatalReport) {
        self.total_fatal_count = self.total_fatal_count.saturating_add(1);
        if self.reports.len() >= MAX_FATAL_REPORTS {
            self.reports.pop_front();
        }
        self.reports.push_back(report);
    }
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

fn parse_cpu_context(buf: &[u8]) -> Option<FatalCpuContext> {
    if buf.len() < FATAL_INFO_SIZE {
        return None;
    }
    let sp = read_u64_le(buf, 0xF8)?;
    let pc = read_u64_le(buf, 0x100)?;
    let pstate = read_u64_le(buf, 0x108)?;
    let esr = read_u64_le(buf, 0x120)?;
    let far = read_u64_le(buf, 0x128)?;
    let program_entry_point = read_u64_le(buf, 0x230)?;
    let set_flags = read_u64_le(buf, 0x238)?;
    let backtrace_size = read_u32_le(buf, 0x240)?.min(32);
    let arch = match read_u32_le(buf, 0x244)? {
        0 => FatalArch::AArch64,
        1 => FatalArch::AArch32,
        other => FatalArch::Unknown(other),
    };
    let bt_len = usize::try_from(backtrace_size).unwrap_or(0);
    let mut backtrace = Vec::with_capacity(bt_len);
    for i in 0..bt_len {
        let offset = 0x130_usize.saturating_add(i.saturating_mul(8));
        if let Some(addr) = read_u64_le(buf, offset) {
            backtrace.push(addr);
        }
    }
    Some(FatalCpuContext {
        sp,
        pc,
        pstate,
        esr,
        far,
        program_entry_point,
        set_flags,
        backtrace_size,
        arch,
        backtrace,
    })
}

/// Horizon OS `fatal:u` service handler.
#[derive(Debug, viberden_state::SaveState)]
pub struct FatalService {
    state: Arc<Mutex<FatalState>>,
}

impl Default for FatalService {
    fn default() -> Self {
        Self::new()
    }
}

impl FatalService {
    /// Creates a `fatal:u` handler with fresh [`FatalState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(FatalState::new())))
    }

    /// Creates a `fatal:u` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<FatalState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for FatalService {
    crate::ipc::saved_service!(FatalService);

    fn service_name(&self) -> &'static str {
        "fatal:u"
    }

    fn interface_name(&self) -> &'static str {
        "fatal::IService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FATAL_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            // ThrowFatal
            0 => {
                let Some(raw_err) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.record(FatalReport {
                    service_name: "fatal:u",
                    error_code: ResultCode::from_raw(raw_err),
                    policy: FatalPolicy::ErrorScreen,
                    cpu_context: None,
                });
                ctx.request_stop(SessionStopRequest::Fatal {
                    error_code: raw_err,
                    policy: FatalPolicy::ErrorScreen.as_u8(),
                    pc: 0,
                });
                IpcResponse::ok()
            }
            // ThrowFatalWithPolicy
            1 => {
                let (Some(raw_err), Some(raw_policy)) =
                    (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(policy) = FatalPolicy::from_u32(raw_policy) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.record(FatalReport {
                    service_name: "fatal:u",
                    error_code: ResultCode::from_raw(raw_err),
                    policy,
                    cpu_context: None,
                });
                if policy != FatalPolicy::ErrorReport {
                    ctx.request_stop(SessionStopRequest::Fatal {
                        error_code: raw_err,
                        policy: policy.as_u8(),
                        pc: 0,
                    });
                }
                IpcResponse::ok()
            }
            // ThrowFatalWithCpuContext
            2 => {
                let (Some(raw_err), Some(raw_policy)) =
                    (read_u32_le(req.raw_in, 0), read_u32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Some(policy) = FatalPolicy::from_u32(raw_policy) else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_ENUM_VALUE);
                };
                let cpu_context = req.buffers_a.first().and_then(|b| parse_cpu_context(b));
                let pc = cpu_context.as_ref().map_or(0, |c| c.pc);
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                guard.record(FatalReport {
                    service_name: "fatal:u",
                    error_code: ResultCode::from_raw(raw_err),
                    policy,
                    cpu_context,
                });
                if policy != FatalPolicy::ErrorReport {
                    ctx.request_stop(SessionStopRequest::Fatal {
                        error_code: raw_err,
                        policy: policy.as_u8(),
                        pc,
                    });
                }
                IpcResponse::ok()
            }
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

/// Horizon OS `fatal:p` service handler (fail-closed on unimplemented commands).
#[derive(Debug, Default, viberden_state::SaveState)]
pub struct FatalPrivateService;

impl FatalPrivateService {
    /// Creates a `fatal:p` service handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl ServiceHandler for FatalPrivateService {
    crate::ipc::saved_service!(FatalPrivateService);

    fn service_name(&self) -> &'static str {
        "fatal:p"
    }

    fn interface_name(&self) -> &'static str {
        "fatal::IPrivateService"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        FATAL_PRIVATE_COMMANDS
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
    use crate::ipc::IpcRouter;
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::services::test_harness::{
        BUF_A0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    fn fatal_records_structured_reports_without_panicking() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(FatalState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("fatal:u", move || {
                Box::new(FatalService::with_state(Arc::clone(&s)))
            })
            .expect("register fatal:u");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "fatal:u");
        let mut mem = MockGuestMem::new();

        // ThrowFatal (0) -> ErrorScreen stops execution.
        let r0 = send_cmif(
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
                0,
                &0x0001_0203_u32.to_le_bytes(),
            ),
        );
        assert_eq!(r0.result, ResultCode::SUCCESS);
        assert_eq!(
            router.take_stop_request(),
            Some(SessionStopRequest::Fatal {
                error_code: 0x0001_0203,
                policy: FatalPolicy::ErrorScreen.as_u8(),
                pc: 0,
            })
        );

        // ThrowFatalWithPolicy (1) with ErrorReport -> continues without stop request.
        let mut raw1 = Vec::new();
        raw1.extend_from_slice(&0x0002_0405_u32.to_le_bytes());
        raw1.extend_from_slice(&1_u32.to_le_bytes());
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &raw1),
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        assert_eq!(router.take_stop_request(), None);

        // ThrowFatalWithCpuContext (2) with ErrorReportAndScreen -> stops with GuestFatal + PC.
        let mut info = vec![0u8; FATAL_INFO_SIZE];
        info[0xF8..0x100].copy_from_slice(&0x8000_1000_u64.to_le_bytes());
        info[0x100..0x108].copy_from_slice(&0x7100_0040_u64.to_le_bytes());
        info[0x130..0x138].copy_from_slice(&0x7100_0000_u64.to_le_bytes());
        info[0x240..0x244].copy_from_slice(&1_u32.to_le_bytes());
        info[0x244..0x248].copy_from_slice(&0_u32.to_le_bytes());
        mem.write_raw(BUF_A0_VA, &info);
        let desc_a = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: FATAL_INFO_SIZE as u64,
            flags: 0,
        }];
        let mut raw2 = Vec::new();
        raw2.extend_from_slice(&0x0003_0607_u32.to_le_bytes());
        raw2.extend_from_slice(&0_u32.to_le_bytes());
        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &desc_a, &[], &[], 2, &raw2),
        );
        assert_eq!(r2.result, ResultCode::SUCCESS);
        assert_eq!(
            router.take_stop_request(),
            Some(SessionStopRequest::Fatal {
                error_code: 0x0003_0607,
                policy: FatalPolicy::ErrorReportAndScreen.as_u8(),
                pc: 0x7100_0040,
            })
        );

        let guard = state.lock().expect("lock");
        assert_eq!(guard.total_fatal_count, 3);
        assert_eq!(guard.reports.len(), 3);
        let ctx_report = guard.reports.back().expect("last");
        assert_eq!(ctx_report.policy, FatalPolicy::ErrorReportAndScreen);
        let cpu = ctx_report.cpu_context.as_ref().expect("cpu_context");
        assert_eq!(cpu.sp, 0x8000_1000);
        assert_eq!(cpu.pc, 0x7100_0040);
        assert_eq!(cpu.arch, FatalArch::AArch64);
        assert_eq!(cpu.backtrace, vec![0x7100_0000]);
    }

    #[test]
    fn fatal_handles_eviction_invalid_policy_truncated_info_and_fatal_p() {
        let mut st = FatalState::new();
        for i in 0..=MAX_FATAL_REPORTS {
            let code = u32::try_from(i).unwrap_or(0);
            st.record(FatalReport {
                service_name: "fatal:u",
                error_code: ResultCode::from_raw(code),
                policy: FatalPolicy::ErrorReport,
                cpu_context: None,
            });
        }
        assert_eq!(st.reports.len(), MAX_FATAL_REPORTS);
        assert_eq!(
            st.total_fatal_count,
            u64::try_from(MAX_FATAL_REPORTS)
                .unwrap_or(0)
                .saturating_add(1)
        );
        assert_eq!(
            st.reports.front().expect("front").error_code,
            ResultCode::from_raw(1)
        );

        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("fatal:u", || Box::new(FatalService::new()))
            .expect("register fatal:u");
        router
            .registry_mut()
            .register("fatal:p", || Box::new(FatalPrivateService::new()))
            .expect("register fatal:p");
        let (_gh_u, sess_u) = open_direct_session(&mut kernel, &mut router, "fatal:u");
        let (_gh_p, sess_p) = open_direct_session(&mut kernel, &mut router, "fatal:p");
        let mut mem = MockGuestMem::new();

        // Invalid FatalPolicy (99) fails with KERNEL_INVALID_ENUM_VALUE.
        let mut raw_bad = Vec::new();
        raw_bad.extend_from_slice(&1_u32.to_le_bytes());
        raw_bad.extend_from_slice(&99_u32.to_le_bytes());
        let r_bad = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &raw_bad),
        );
        assert_eq!(r_bad.result, ResultCode::KERNEL_INVALID_ENUM_VALUE);

        // Truncated FatalInfo (< 0x250) in ThrowFatalWithCpuContext still succeeds cleanly.
        mem.write_raw(BUF_A0_VA, &[0u8; 16]);
        let desc_short = [BufferDescriptorABW {
            address: BUF_A0_VA,
            size: 16,
            flags: 0,
        }];
        let mut raw_ok = Vec::new();
        raw_ok.extend_from_slice(&1_u32.to_le_bytes());
        raw_ok.extend_from_slice(&1_u32.to_le_bytes());
        let r_trunc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_u,
            &mut mem,
            &build_cmif_req(false, &[], &[], &desc_short, &[], &[], 2, &raw_ok),
        );
        assert_eq!(r_trunc.result, ResultCode::SUCCESS);

        // fatal:p fails closed on unimplemented commands.
        let r_p = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_p,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r_p.result, ResultCode::KERNEL_NOT_IMPLEMENTED);
    }
}
