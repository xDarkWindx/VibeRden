//! Horizon OS `csrng` (`spl::IRandomInterface`) pure Layer 1 service (`#![forbid(unsafe_code)]`).
//!
//! Implements `GenerateRandomBytes` (cmd 0), filling a guest Type-0x06 (`HipcMapAlias`, Buffer B)
//! output buffer from a deterministic per-session `SplitMix64` PRNG so repeated calls produce
//! distinct, non-zero byte streams while keeping headless replay 100% deterministic.

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, MAX_BUFFER_COPY_BYTES_PER_DESC, ServiceCmdMeta,
    ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Deterministic non-zero initial `SplitMix64` seed for per-session `csrng` state.
pub const DEFAULT_CSRNG_SEED: u64 = 0x5649_4245_5244_454E;

/// Static command table for `spl::IRandomInterface` (`csrng`).
pub const CSRNG_COMMANDS: &[ServiceCmdMeta] = &[ServiceCmdMeta {
    cmd_id: 0,
    name: "GenerateRandomBytes",
    status: ServiceCmdStatus::Implemented,
}];

/// Per-session deterministic PRNG state shared across `csrng` client sessions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsrngState {
    state: u64,
}

impl Default for CsrngState {
    fn default() -> Self {
        Self::new()
    }
}

impl CsrngState {
    /// Creates a deterministic [`CsrngState`] initialized with [`DEFAULT_CSRNG_SEED`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            state: DEFAULT_CSRNG_SEED,
        }
    }

    /// Generates the next 64-bit `SplitMix64` word and advances the internal state.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Fills `dst` with deterministic pseudo-random bytes, advancing state on every call.
    pub fn fill_bytes(&mut self, dst: &mut [u8]) {
        let (chunks, rem) = dst.as_chunks_mut::<8>();
        for chunk in chunks {
            *chunk = self.next_u64().to_le_bytes();
        }
        if !rem.is_empty() {
            let tail = self.next_u64().to_le_bytes();
            if let Some(src) = tail.get(..rem.len()) {
                rem.copy_from_slice(src);
            }
        }
    }
}

/// Horizon OS `csrng` (`spl::IRandomInterface`) service handler.
#[derive(Debug)]
pub struct CsrngService {
    state: Arc<Mutex<CsrngState>>,
}

impl Default for CsrngService {
    fn default() -> Self {
        Self::new()
    }
}

impl CsrngService {
    /// Creates a `csrng` handler with fresh per-session [`CsrngState`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_state(Arc::new(Mutex::new(CsrngState::new())))
    }

    /// Creates a `csrng` handler sharing `state` across the session.
    #[must_use]
    pub const fn with_state(state: Arc<Mutex<CsrngState>>) -> Self {
        Self { state }
    }
}

impl ServiceHandler for CsrngService {
    fn service_name(&self) -> &'static str {
        "csrng"
    }

    fn interface_name(&self) -> &'static str {
        "spl::IRandomInterface"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        CSRNG_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if req.cmd_id != 0 {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        }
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
        guard.fill_bytes(&mut out);
        IpcResponse {
            result: ResultCode::SUCCESS,
            raw_out: Vec::new(),
            out_buffers_b: vec![(0, out)],
            out_buffers_c: Vec::new(),
            out_objects: Vec::new(),
            always_move_handles: false,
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
    #[expect(
        clippy::too_many_lines,
        reason = "covers distinct streams, tail bytes, zero/max/oversized Buffer B, and golden PRNG"
    )]
    fn csrng_generates_distinct_non_zero_bytes_and_handles_tail_and_empty_buffers() {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = IpcRouter::new().expect("router");
        let shared = Arc::new(Mutex::new(CsrngState::new()));
        let s = Arc::clone(&shared);
        router
            .registry_mut()
            .register("csrng", move || {
                Box::new(CsrngService::with_state(Arc::clone(&s)))
            })
            .expect("register csrng");
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "csrng");
        let mut mem = MockGuestMem::new();

        // 1. Two 32-byte calls produce distinct, non-zero byte streams.
        let desc32 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 32,
            flags: 0,
        }];
        let r1 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc32, &[], 0, &[]),
        );
        assert_eq!(r1.result, ResultCode::SUCCESS);
        let first = mem.read_raw(BUF_B0_VA, 32);
        assert!(first.iter().any(|&b| b != 0));

        let r2 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc32, &[], 0, &[]),
        );
        assert_eq!(r2.result, ResultCode::SUCCESS);
        let second = mem.read_raw(BUF_B0_VA, 32);
        assert!(second.iter().any(|&b| b != 0));
        assert_ne!(first, second);

        // 2. Non-multiple-of-8 tail (13 bytes) fills every byte deterministically.
        let desc13 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 13,
            flags: 0,
        }];
        mem.write_raw(BUF_B0_VA, &[0u8; 16]);
        let r3 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc13, &[], 0, &[]),
        );
        assert_eq!(r3.result, ResultCode::SUCCESS);
        let tail = mem.read_raw(BUF_B0_VA, 13);
        assert!(tail.iter().any(|&b| b != 0));
        assert!(tail[8..13].iter().any(|&b| b != 0));

        // 3. Zero-length Buffer B succeeds without error.
        let desc0 = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: 0,
            flags: 0,
        }];
        let r4 = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc0, &[], 0, &[]),
        );
        assert_eq!(r4.result, ResultCode::SUCCESS);

        // 4. Oversized Buffer B (> MAX_BUFFER_COPY_BYTES_PER_DESC) fails closed without allocating,
        //    while exact cap (MAX_BUFFER_COPY_BYTES_PER_DESC) is accepted.
        let desc_oob = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC)
                .expect("u64")
                .saturating_add(1),
            flags: 0,
        }];
        let r_oob = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc_oob, &[], 0, &[]),
        );
        assert_eq!(r_oob.result, ResultCode::KERNEL_OUT_OF_MEMORY);

        let desc_max = [BufferDescriptorABW {
            address: BUF_B0_VA,
            size: u64::try_from(MAX_BUFFER_COPY_BYTES_PER_DESC).expect("u64"),
            flags: 0,
        }];
        let r_max = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc_max, &[], 0, &[]),
        );
        assert_eq!(r_max.result, ResultCode::SUCCESS);

        // 5. Missing Buffer B fails closed with HIPC_INVALID_MESSAGE.
        let r_missing = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &[], &[], 0, &[]),
        );
        assert_eq!(r_missing.result, ResultCode::HIPC_INVALID_MESSAGE);

        // 5. Unknown command records gap and returns KERNEL_NOT_IMPLEMENTED.
        let r_unk = send_cmif(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            &build_cmif_req(false, &[], &[], &[], &desc32, &[], 99, &[]),
        );
        assert_eq!(r_unk.result, ResultCode::KERNEL_NOT_IMPLEMENTED);

        // 6. Verify deterministic PRNG matches pinned SplitMix64 golden vector and metadata.
        let mut expected = CsrngState::default();
        assert_eq!(expected.next_u64(), 16_457_237_437_092_599_647_u64);
        let mut expected_first = [0u8; 32];
        CsrngState::default().fill_bytes(&mut expected_first);
        assert_eq!(first.as_slice(), expected_first.as_slice());

        let svc = CsrngService::default();
        assert_eq!(svc.service_name(), "csrng");
        assert_eq!(svc.interface_name(), "spl::IRandomInterface");
        assert_eq!(svc.command_table(), CSRNG_COMMANDS);
    }
}
