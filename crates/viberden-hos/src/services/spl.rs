//! Horizon OS `spl:` / `spl:es` / `spl:fs` / `spl:manu` / `spl:mig` / `spl:ssl` services
//! (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/spl/spl.cpp`, `spl_module.cpp`, `spl_results.h`,
//! `spl_types.h`.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, MAX_BUFFER_COPY_BYTES_PER_DESC, ServiceCmdMeta,
    ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;
use crate::services::csrng::CsrngState;

/// Horizon OS `ErrorModule::SPL` (`26`).
const SPL_ERROR_MODULE: u16 = 26;
/// Deterministic retail Switch 1 device ID reported by `ConfigItem::DeviceId`.
pub const DEFAULT_DEVICE_ID: u64 = 0x0000_5649_4245_0001;
/// Retail Switch 1 fuse version reported by `ConfigItem::FuseVersion`.
pub const DEFAULT_FUSE_VERSION: u64 = 16;

const fn spl_result(description: u16) -> ResultCode {
    ResultCode::from_raw((SPL_ERROR_MODULE as u32) | ((description as u32) << 9))
}

/// SPL: secure monitor not implemented (`module = 26, desc = 1`).
pub const SPL_RESULT_SECURE_MONITOR_NOT_IMPLEMENTED: ResultCode = spl_result(1);
/// SPL: secure monitor invalid argument (`module = 26, desc = 2`).
pub const SPL_RESULT_SECURE_MONITOR_INVALID_ARGUMENT: ResultCode = spl_result(2);
/// SPL: secure monitor not initialized (`module = 26, desc = 7`).
pub const SPL_RESULT_SECURE_MONITOR_NOT_INITIALIZED: ResultCode = spl_result(7);
/// SPL: boot reason already set (`module = 26, desc = 106`).
pub const SPL_RESULT_BOOT_REASON_ALREADY_SET: ResultCode = spl_result(106);
/// SPL: boot reason not set (`module = 26, desc = 107`).
pub const SPL_RESULT_BOOT_REASON_NOT_SET: ResultCode = spl_result(107);

/// Static command table for `spl:` (`spl::IGeneralInterface`).
pub const SPL_GENERAL_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetConfig",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "ModularExponentiate",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "SetConfig",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GenerateRandomBytes",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "IsDevelopment",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "SetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "GetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Static command table for `spl:mig` / `spl:ssl` / `spl:manu` (`spl::ICryptoInterface`).
pub const SPL_CRYPTO_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetConfig",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "ModularExponentiate",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GenerateAesKek",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "LoadAesKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GenerateAesKey",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "SetConfig",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GenerateRandomBytes",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "IsDevelopment",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "DecryptDeviceUniqueData",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "DecryptAesKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "CryptAesCtr",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "ComputeCmac",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "AllocateAesKeyslot",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "DeallocateAesKeySlot",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "GetAesKeyslotAvailableEvent",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "SetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "GetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 30,
        name: "ReencryptDeviceUniqueData",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `spl:fs` (`spl::IFsInterface`).
pub const SPL_FS_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetConfig",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "ModularExponentiate",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GenerateAesKek",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "LoadAesKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GenerateAesKey",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "SetConfig",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GenerateRandomBytes",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "ImportLotusKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "DecryptLotusMessage",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "IsDevelopment",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "GenerateSpecificAesKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "DecryptAesKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "CryptAesCtr",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "ComputeCmac",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 19,
        name: "LoadTitleKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "AllocateAesKeyslot",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "DeallocateAesKeySlot",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 23,
        name: "GetAesKeyslotAvailableEvent",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "SetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "GetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "GetPackage2Hash",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Static command table for `spl:es` (`spl::IEsInterface`).
pub const SPL_ES_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "GetConfig",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "ModularExponentiate",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "GenerateAesKek",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "LoadAesKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 4,
        name: "GenerateAesKey",
        status: ServiceCmdStatus::StubOk,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "SetConfig",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 7,
        name: "GenerateRandomBytes",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "IsDevelopment",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "ImportEsKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "UnwrapTitleKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "PrepareEsCommonKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "SetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "GetBootReason",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 28,
        name: "DecryptAndStoreDrmDeviceCertKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 29,
        name: "ModularExponentiateWithDrmDeviceCertKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "PrepareEsArchiveKey",
        status: ServiceCmdStatus::Unimplemented,
    },
    ServiceCmdMeta {
        cmd_id: 32,
        name: "LoadPreparedAesKey",
        status: ServiceCmdStatus::Unimplemented,
    },
];

/// Per-session state shared across `spl:*` services.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplState {
    /// Deterministic PRNG backing `GenerateRandomBytes` (`cmd 7`).
    pub rng: CsrngState,
    /// Boot reason set via `SetBootReason` (`cmd 24`), if any.
    pub boot_reason: Option<u32>,
    /// Whether this unit reports development hardware (`false` = retail).
    pub is_development: bool,
}

impl Default for SplState {
    fn default() -> Self {
        Self::new()
    }
}

impl SplState {
    /// Creates a retail Switch 1 [`SplState`] with deterministic PRNG.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rng: CsrngState::new(),
            boot_reason: None,
            is_development: false,
        }
    }

    /// Evaluates `ConfigItem` for retail Switch 1.
    pub fn get_config(&self, config_item: u32) -> Result<u64, ResultCode> {
        match config_item {
            // DisableProgramVerification
            1 => Ok(0),
            // DramId (0 = Erista 4GiB)
            2 => Ok(0),
            // SecurityEngineInterruptNumber
            3 => Ok(0),
            // FuseVersion
            4 => Ok(DEFAULT_FUSE_VERSION),
            // HardwareType (0 = Icosa)
            5 => Ok(0),
            // HardwareState (1 = Production)
            6 => Ok(u64::from(!self.is_development)),
            // IsRecoveryBoot
            7 => Ok(0),
            // DeviceId
            8 => Ok(DEFAULT_DEVICE_ID),
            // BootReason (1 = AcOk)
            9 => Ok(u64::from(self.boot_reason.unwrap_or(1))),
            // MemoryMode (0 = Standard)
            10 => Ok(0),
            // IsDevelopmentFunctionEnabled
            11 => Ok(u64::from(self.is_development)),
            // KernelConfiguration
            12 => Ok(0),
            // IsChargerHiZModeEnabled
            13 => Ok(0),
            // QuestState
            14 => Ok(0),
            // RegulatorType
            15 => Ok(0),
            // DeviceUniqueKeyGeneration
            16 => Ok(0),
            // Package2Hash
            17 => Ok(0),
            // ExosphereApiVersion
            65000 => Ok((1_u64 << 56) | (7_u64 << 48)),
            // ExosphereNeedsReboot .. ExosphereEmummcType, LogConfiguration, ForceEnableUsb30
            65001..=65007 | 65009 | 65010 => Ok(0),
            // ExospherePayloadAddress
            65008 => Err(SPL_RESULT_SECURE_MONITOR_NOT_INITIALIZED),
            _ => Err(SPL_RESULT_SECURE_MONITOR_INVALID_ARGUMENT),
        }
    }
}

fn read_u32_le(buf: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let slice = buf.get(offset..end)?;
    let arr: [u8; 4] = slice.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

/// Horizon OS `spl:*` (`spl:`, `spl:es`, `spl:fs`, `spl:manu`, `spl:mig`, `spl:ssl`) handler.
#[derive(Debug)]
pub struct SplService {
    service_name: &'static str,
    state: Arc<Mutex<SplState>>,
}

impl SplService {
    /// Creates an `spl` handler for `service_name` with fresh [`SplState`].
    #[must_use]
    pub fn new(service_name: &'static str) -> Self {
        Self::with_state(service_name, Arc::new(Mutex::new(SplState::new())))
    }

    /// Creates an `spl` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(service_name: &'static str, state: Arc<Mutex<SplState>>) -> Self {
        Self {
            service_name,
            state,
        }
    }
}

impl ServiceHandler for SplService {
    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        match self.service_name {
            "spl:" => "spl::IGeneralInterface",
            "spl:fs" => "spl::IFsInterface",
            "spl:es" => "spl::IEsInterface",
            _ => "spl::ICryptoInterface",
        }
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        match self.service_name {
            "spl:" => SPL_GENERAL_COMMANDS,
            "spl:fs" => SPL_FS_COMMANDS,
            "spl:es" => SPL_ES_COMMANDS,
            _ => SPL_CRYPTO_COMMANDS,
        }
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let supports_crypto = self.service_name != "spl:";
        match req.cmd_id {
            // GetConfig
            0 => {
                let Some(config_item) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.get_config(config_item) {
                    Ok(val) => IpcResponse::ok_raw(val.to_le_bytes().to_vec()),
                    Err(rc) => IpcResponse::err(rc),
                }
            }
            // GenerateAesKek (16-byte KeySource + u32 generation + u32 option = 24 bytes)
            2 if supports_crypto => {
                if req.raw_in.len() < 24 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok_raw(vec![0u8; 16])
            }
            // GenerateAesKey (16-byte AccessKey + 16-byte KeySource = 32 bytes)
            4 if supports_crypto => {
                if req.raw_in.len() < 32 {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                }
                ctx.record_stub_ok(self.interface_name(), req.cmd_id);
                IpcResponse::ok_raw(vec![0u8; 16])
            }
            // GenerateRandomBytes
            7 => {
                let Some(&out_len) = req.buffer_b_lens.first() else {
                    return IpcResponse::err(ResultCode::HIPC_INVALID_MESSAGE);
                };
                if out_len > MAX_BUFFER_COPY_BYTES_PER_DESC {
                    return IpcResponse::err(ResultCode::KERNEL_OUT_OF_MEMORY);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let mut out = vec![0u8; out_len];
                guard.rng.fill_bytes(&mut out);
                IpcResponse {
                    result: ResultCode::SUCCESS,
                    raw_out: Vec::new(),
                    out_buffers_b: vec![(0, out)],
                    out_buffers_c: Vec::new(),
                    out_objects: Vec::new(),
                    always_move_handles: false,
                }
            }
            // IsDevelopment
            11 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                IpcResponse::ok_raw(vec![u8::from(guard.is_development)])
            }
            // SetBootReason
            24 => {
                let Some(reason) = read_u32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if guard.boot_reason.is_some() {
                    return IpcResponse::err(SPL_RESULT_BOOT_REASON_ALREADY_SET);
                }
                guard.boot_reason = Some(reason);
                IpcResponse::ok()
            }
            // GetBootReason
            25 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.boot_reason {
                    Some(reason) => IpcResponse::ok_raw(reason.to_le_bytes().to_vec()),
                    None => IpcResponse::err(SPL_RESULT_BOOT_REASON_NOT_SET),
                }
            }
            // Unimplemented SMC / keyslot commands fail closed.
            1 | 3 | 5 | 9 | 10 | 12 | 14..=16 | 19 | 21..=23 | 31 => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(SPL_RESULT_SECURE_MONITOR_NOT_IMPLEMENTED)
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
    use crate::ipc::wire::BufferDescriptorABW;
    use crate::services::test_harness::{
        BUF_B0_VA, MockGuestMem, build_cmif_req, make_kernel, open_direct_session, send_cmif,
    };

    #[test]
    fn spl_config_rng_is_development_and_boot_reason() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let state = Arc::new(Mutex::new(SplState::new()));
        let s = Arc::clone(&state);
        router
            .registry_mut()
            .register("spl:", move || {
                Box::new(SplService::with_state("spl:", Arc::clone(&s)))
            })
            .expect("register spl:");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "spl:");
        let mut mem = MockGuestMem::new();

        // GetConfig(HardwareState = 6) -> 1 (Production).
        let r_cfg = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &6_u32.to_le_bytes()),
        );
        assert_eq!(r_cfg.result, ResultCode::SUCCESS);
        assert_eq!(r_cfg.raw_out.get(..8), Some(1_u64.to_le_bytes().as_slice()));

        // GetConfig(invalid) -> SPL_RESULT_SECURE_MONITOR_INVALID_ARGUMENT.
        let r_bad_cfg = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &999_u32.to_le_bytes()),
        );
        assert_eq!(r_bad_cfg.result, SPL_RESULT_SECURE_MONITOR_INVALID_ARGUMENT);

        // IsDevelopment (11) -> false (0).
        let r_dev = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 11, &[]),
        );
        assert_eq!(r_dev.result, ResultCode::SUCCESS);
        assert_eq!(r_dev.raw_out.first().copied(), Some(0u8));

        // GetBootReason (25) before SetBootReason -> SPL_RESULT_BOOT_REASON_NOT_SET.
        let r_br_unset = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 25, &[]),
        );
        assert_eq!(r_br_unset.result, SPL_RESULT_BOOT_REASON_NOT_SET);

        // SetBootReason (24) -> GetBootReason (25) -> double Set fails.
        let r_br_set = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 24, &2_u32.to_le_bytes()),
        );
        assert_eq!(r_br_set.result, ResultCode::SUCCESS);
        let r_br_get = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 25, &[]),
        );
        assert_eq!(r_br_get.result, ResultCode::SUCCESS);
        assert_eq!(
            r_br_get.raw_out.get(..4),
            Some(2_u32.to_le_bytes().as_slice())
        );

        let r_br_dup = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 24, &3_u32.to_le_bytes()),
        );
        assert_eq!(r_br_dup.result, SPL_RESULT_BOOT_REASON_ALREADY_SET);

        // GenerateRandomBytes (7) -> deterministic non-zero output.
        let desc = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 16,
            flags: 0,
        }];
        let r_rng = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc, &[], 7, &[]),
        );
        assert_eq!(r_rng.result, ResultCode::SUCCESS);
        assert!(mem.read_raw(BUF_B0_VA, 16).iter().any(|&b| b != 0));
    }

    #[test]
    fn spl_validates_buffers_and_crypto_variants() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        router
            .registry_mut()
            .register("spl:", || Box::new(SplService::new("spl:")))
            .expect("register spl:");
        router
            .registry_mut()
            .register("spl:mig", || Box::new(SplService::new("spl:mig")))
            .expect("register spl:mig");
        let (_gh1, sess_gen) = open_direct_session(&mut kernel, &mut router, "spl:");
        let (_gh2, sess_mig) = open_direct_session(&mut kernel, &mut router, "spl:mig");
        let mut mem = MockGuestMem::new();

        // GenerateRandomBytes without Buffer B fails with HIPC_INVALID_MESSAGE.
        let r_nobuf = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_gen,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 7, &[]),
        );
        assert_eq!(r_nobuf.result, ResultCode::HIPC_INVALID_MESSAGE);

        // GenerateRandomBytes with oversized Buffer B fails with KERNEL_OUT_OF_MEMORY.
        let desc_oob = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC)
                .unwrap_or(0)
                .saturating_add(1),
            flags: 0,
        }];
        let r_oob = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_gen,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc_oob, &[], 7, &[]),
        );
        assert_eq!(r_oob.result, ResultCode::KERNEL_OUT_OF_MEMORY);

        // Unimplemented SMC on spl: (ModularExponentiate = 1, GenerateAesKek = 2).
        let r_smc = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_gen,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 1, &[]),
        );
        assert_eq!(r_smc.result, SPL_RESULT_SECURE_MONITOR_NOT_IMPLEMENTED);

        let r_gen_kek = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_gen,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[0u8; 24]),
        );
        assert_eq!(r_gen_kek.result, ResultCode::KERNEL_NOT_IMPLEMENTED);

        // spl:mig accepts GenerateAesKek (2) and GenerateAesKey (4).
        let r_mig_kek = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_mig,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 2, &[0u8; 24]),
        );
        assert_eq!(r_mig_kek.result, ResultCode::SUCCESS);
        let r_mig_key = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess_mig,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 4, &[0u8; 32]),
        );
        assert_eq!(r_mig_key.result, ResultCode::SUCCESS);
    }
}
