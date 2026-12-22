//! Video codec session tests over a synthetic decoder.

use super::tests::{build_tipc_req, send_tipc};
use super::*;
use crate::ipc::{IpcBridge, IpcRouter, wire::BufferDescriptorABW};
use crate::services::{
    ServiceSet,
    test_harness::{BUF_A0_VA, MockGuestMem, make_kernel, open_direct_session},
};
use crate::svc::{KernelState, SvcPayload, SvcRequest};
use viberden_hw_spec::PlatformFacts;
use viberden_types::ByteLen;
use viberden_video_core::{
    backend::{BackendError, Picture, PicturePlanes, StreamDecoder, VideoBackend},
    codec::Codec,
};

#[derive(Debug)]
struct Synthetic;
impl VideoBackend for Synthetic {
    fn name(&self) -> String {
        "fixture".into()
    }
    fn open(&self, c: Codec, _: &[u8]) -> Result<Box<dyn StreamDecoder>, BackendError> {
        assert_eq!(c, Codec::Av1);
        Ok(Box::new(Self))
    }
}
impl StreamDecoder for Synthetic {
    fn decode(&mut self, data: &[u8], id: u64, out: &mut Vec<Picture>) -> Result<(), BackendError> {
        assert_eq!(data, &[42]);
        out.push(Picture {
            width: 2,
            height: 2,
            full_range: false,
            submission_id: id,
            planes: PicturePlanes::Nv12 {
                y: vec![42; 4],
                uv: vec![126, 129],
            },
        });
        Ok(())
    }
    fn drain(&mut self, _: &mut Vec<Picture>) -> Result<(), BackendError> {
        Ok(())
    }
    fn flush(&mut self) {}
}

const BAD: ResultCode = ResultCode::KERNEL_INVALID_COMBINATION;

/// A 2x2 NV12 pool preference.
fn small_preference() -> [u32; 16] {
    let mut preference = [0; 16];
    preference[1] = 1;
    preference[2] = 0x10001;
    preference
}

/// A guest with one transfer memory, nvmap memories backing video images, and a router whose
/// `vtest` port opens a fresh [`VideoCodec`] per session.
struct Fx {
    k: KernelState,
    caller: KernelObjectHandle,
    router: IpcRouter,
    mem: MockGuestMem,
    nv: Arc<Mutex<NvDrvState>>,
    images: Arc<Mutex<NativeImageRegistry>>,
    tm: u32,
    sess: KernelObjectHandle,
    _set: ServiceSet,
}

impl Fx {
    /// `pools`: `(image id, preference, nvmap size)`, each backed at its own 4 KiB-aligned VA.
    fn with_pools(pools: &[(u32, [u32; 16], u64)]) -> Self {
        let (mut k, caller) = make_kernel(PlatformFacts::SWITCH2);
        let mut router = IpcRouter::new().unwrap();
        let set = ServiceSet::new();
        router.attach_service_set(&set);
        let nv = set.nvdrv_state();
        let heap = k.page_table().heap_region().start;
        let resv = k
            .page_table_mut()
            .begin_heap_growth(ByteLen::new(0x20_0000), |_| {
                Some(viberden_types::GuestPAddr::new(0x8000_0000))
            })
            .unwrap();
        let receipt = crate::page_table::ZeroedPhysicalReceipt {
            paddr: resv.inner.paddr,
            len: resv.inner.len,
            kind: viberden_memory_model::KernelZeroKind::HeapGrowthZero,
        };
        k.page_table_mut()
            .commit_heap_growth(resv, receipt)
            .unwrap();
        let SvcPayload::Handle(tm) = k
            .dispatch_svc(
                caller,
                SvcRequest::CreateTransferMemory {
                    addr: heap,
                    size: ByteLen::new(4096),
                    permission: crate::memory_types::MemoryPermission::READ_WRITE,
                },
                None,
            )
            .payload
        else {
            panic!("transfer memory")
        };
        let mut entries = Vec::new();
        {
            let mut n = nv.lock().unwrap();
            n.set_video_backend(Arc::new(Synthetic));
            for (slot, &(id, preference, size)) in pools.iter().enumerate() {
                let memory_id = n.nvmap_mut().create_handle_u64(size).unwrap();
                let va = heap.get().saturating_add(
                    0x10000_u64.saturating_mul(u64::try_from(slot).unwrap().saturating_add(1)),
                );
                assert_eq!(n.nvmap_mut().alloc_native(memory_id, va), NvResult::Success);
                entries.push(NativeImageEntry {
                    id,
                    memory_id,
                    preference,
                    size: 4096,
                    window_pool: false,
                    video_pool_id: Some(id),
                });
            }
        }
        let images = Arc::new(Mutex::new(NativeImageRegistry {
            images: entries,
            backings: vec![],
            gpu_mappings: vec![],
        }));
        let c = VideoContext {
            images: Arc::clone(&images),
            nv: nv.clone(),
            encoder: false,
        };
        router
            .registry_mut()
            .register("vtest", move || Box::new(VideoCodec::new(&c)))
            .unwrap();
        let (_, sess) = open_direct_session(&mut k, &mut router, "vtest");
        Self {
            k,
            caller,
            router,
            mem: MockGuestMem::new(),
            nv,
            images,
            tm: tm.raw(),
            sess,
            _set: set,
        }
    }

    fn new() -> Self {
        Self::with_pools(&[(7, small_preference(), 4096)])
    }

    fn open_session(&mut self) -> KernelObjectHandle {
        open_direct_session(&mut self.k, &mut self.router, "vtest").1
    }

    fn call_on(
        &mut self,
        sess: KernelObjectHandle,
        cmd: u32,
        words: &[u32],
        handles: &[u32],
        input: &[u8],
    ) -> (ResultCode, Vec<u8>) {
        let raw = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        self.mem.write_raw(BUF_A0_VA, input);
        let desc = if input.is_empty() {
            vec![]
        } else {
            vec![BufferDescriptorABW {
                address: BUF_A0_VA,
                size: input.len() as u64,
                flags: 0,
            }]
        };
        let r = send_tipc(
            &mut self.router,
            &mut self.k,
            self.caller,
            sess,
            &mut self.mem,
            &build_tipc_req(cmd, handles, &desc, &[], &raw),
        );
        (r.result, r.raw_out)
    }

    fn call(
        &mut self,
        cmd: u32,
        words: &[u32],
        handles: &[u32],
        input: &[u8],
    ) -> (ResultCode, Vec<u8>) {
        self.call_on(self.sess, cmd, words, handles, input)
    }

    fn ok(&mut self, cmd: u32, words: &[u32], input: &[u8]) -> Vec<u8> {
        let (rc, raw) = self.call(cmd, words, &[], input);
        assert_eq!(rc, ResultCode::SUCCESS, "cmd {cmd}");
        raw
    }

    fn rc(&mut self, cmd: u32, words: &[u32], input: &[u8]) -> ResultCode {
        self.call(cmd, words, &[], input).0
    }

    /// Initialize (201) and Configure (101) on `sess`.
    fn configure_on(&mut self, sess: KernelObjectHandle) {
        let tm = self.tm;
        assert_eq!(
            self.call_on(sess, 201, &[4096, 0, 1, 3, 2, 1], &[tm], &[])
                .0,
            ResultCode::SUCCESS
        );
        assert_eq!(
            self.call_on(sess, 101, &[2, 2, 30, 1024, 0, 0, 0, 0], &[], b"video/av1")
                .0,
            ResultCode::SUCCESS
        );
    }

    /// Configure, register image `id` and start on `sess`; returns the operation syncpoint.
    fn running_on(&mut self, sess: KernelObjectHandle, id: u32) -> u32 {
        self.configure_on(sess);
        let (rc, fence) = self.call_on(sess, 311, &[id, 0, 0, 0], &[], &[]);
        assert_eq!(rc, ResultCode::SUCCESS);
        assert_eq!(self.call_on(sess, 6, &[], &[], &[]).0, ResultCode::SUCCESS);
        !read_u32_le(&fence, 0).unwrap()
    }

    fn running(&mut self) -> u32 {
        self.running_on(self.sess, 7)
    }

    fn syncpoint(&self, id: u32) -> Option<u32> {
        self.nv.lock().unwrap().syncpoints().read_allocated(id)
    }

    fn client_syncpoint(&self) -> u32 {
        self.nv
            .lock()
            .unwrap()
            .syncpoints_mut()
            .allocate_syncpoint()
            .unwrap()
    }

    fn advance(&self, id: u32, by: u32) {
        self.nv
            .lock()
            .unwrap()
            .syncpoints_mut()
            .increment_sync(id, by)
            .unwrap();
    }

    fn gap_recorded(&self, cmd: u32) -> bool {
        self.router
            .gaps()
            .ranked_entries()
            .iter()
            .any(|e| e.key.cmd_id == cmd)
    }
}

#[test]
fn native_video_tipc_writes_before_acquire_and_wakes_the_waiter() {
    let mut fx = Fx::new();
    let va = fx
        .nv
        .lock()
        .unwrap()
        .nvmap()
        .get(fx.images.lock().unwrap().images[0].memory_id)
        .unwrap()
        .guest_va;
    let ev = fx.k.create_owned_event_object(false).unwrap();
    fx.configure_on(fx.sess);
    let f = fx.ok(311, &[7, 0, 0, 0], &[]);
    let id = !read_u32_le(&f, 0).unwrap();
    assert_eq!(read_u64_le(&f, 8), Some(1));
    fx.nv.lock().unwrap().native_waits.push((ev, id, 1, false));
    fx.ok(6, &[], &[]);
    assert_eq!(fx.ok(109, &[25, 0, 0], &[42]), 1u64.to_le_bytes());
    assert_eq!(
        fx.nv.lock().unwrap().native_waits,
        [] as [(
            viberden_types::Handle<viberden_types::KernelObjectDomain>,
            u32,
            u64,
            bool
        ); 0]
    );
    assert_eq!(fx.syncpoint(id), Some(1));
    let props = fx.ok(213, &[], &[]);
    assert_eq!(read_u32_le(&props, 0), Some(7));
    assert_eq!(read_u64_le(&props, 24), Some(25000));
    let client = fx.client_syncpoint();
    let released = fx.ok(314, &[7, 0, !client, 0, 1, 0, 0, 0], &[]);
    assert_eq!(read_u64_le(&released, 8), Some(2));
    fx.ok(109, &[30, 0, 0], &[42]);
    assert_eq!(fx.syncpoint(id), Some(1));
    fx.advance(client, 1);
    // This command does not pump the codec. Step 3 must notice the release.
    fx.ok(3, &[], &[]);
    assert_eq!(fx.syncpoint(id), Some(2));
    let next = fx.ok(213, &[], &[]);
    assert_eq!(read_u64_le(&next, 24), Some(30000));
    fx.ok(8, &[], &[]);
    fx.ok(6, &[], &[]);
    fx.ok(207, &[], &[]);
    assert_eq!(fx.syncpoint(id), Some(2));
    fx.ok(212, &[7, 0, 0, 0, 0, 0, 0, 0], &[]);
    fx.ok(115, &[], &[]);
    assert_eq!(fx.syncpoint(id), None);
    assert_eq!(fx.mem.read_raw(va, 2), [42, 42]);
    assert_eq!(fx.mem.read_raw(va + 1024, 2), [126, 129]);
    assert_eq!(fx.k.objects().get(ev).unwrap().is_signaled(), Some(true));
}

#[test]
fn initialization_and_configuration_packets_are_checked() {
    // Command 201 carries 24 raw bytes and 200 carries 20: swapped sizes are malformed.
    let mut fx = Fx::new();
    let tm = fx.tm;
    assert_eq!(fx.call(201, &[4096, 0, 1, 3, 2], &[tm], &[]).0, BAD);
    assert_eq!(fx.call(200, &[4096, 0, 1, 3, 2, 1], &[tm], &[]).0, BAD);
    assert_eq!(
        fx.call(200, &[4096, 0, 1, 3, 2], &[tm], &[]).0,
        ResultCode::SUCCESS
    );
    // Configure: 32 raw bytes, each field in range, trailing words zero.
    let good = [2, 2, 30, 1024, 0, 0, 0, 0];
    assert_eq!(fx.rc(101, &good[..7], b"video/av1"), BAD);
    for (index, value) in [(0, 0), (1, 0), (2, 61), (3, 0), (7, 1)] {
        let mut words = good;
        words[index] = value;
        assert_eq!(
            fx.rc(101, &words, b"video/av1"),
            BAD,
            "word {index} = {value}"
        );
    }
    assert_eq!(fx.rc(101, &good, b"video/av1"), ResultCode::SUCCESS);
    // The submission event: no raw data.
    assert_eq!(fx.rc(3, &[0], &[]), BAD);
    assert_eq!(fx.rc(3, &[], &[]), ResultCode::SUCCESS);
}

#[test]
fn image_registration_packets_are_checked() {
    let mut fx = Fx::new();
    fx.configure_on(fx.sess);
    assert_eq!(fx.rc(311, &[7, 0, 0], &[]), BAD);
    assert_eq!(fx.rc(311, &[7, 0, 0, 0, 0], &[]), BAD);
    assert_eq!(fx.rc(311, &[0, 0, 0, 0], &[]), BAD);
    for words in [
        [7, 1, 0, 0],
        [7, 0, 1, 0],
        [7, 0, 0, 1],
        [7, 1, 1, 0],
        [7, 0, 1, 1],
    ] {
        assert_eq!(fx.rc(311, &words, &[]), BAD, "{words:?}");
    }
    assert_eq!(fx.rc(311, &[7, 0, 0, 0], &[]), ResultCode::SUCCESS);
    // Unregister: 32 raw bytes, all but the id zero.
    assert_eq!(fx.rc(212, &[7, 0, 0, 0, 0, 0, 0, 1], &[]), BAD);
    assert_eq!(
        fx.rc(212, &[7, 0, 0, 0, 0, 0, 0, 0], &[]),
        ResultCode::SUCCESS
    );
}

#[test]
fn a_pool_smaller_than_its_layout_is_refused() {
    // 64x64 NV12 needs 24 KiB; the memory has 4 KiB.
    let mut preference = [0; 16];
    preference[1] = 1;
    preference[2] = 63 | (63 << 16);
    let mut fx = Fx::with_pools(&[(7, preference, 4096)]);
    fx.configure_on(fx.sess);
    assert_eq!(
        fx.rc(311, &[7, 0, 0, 0], &[]),
        ResultCode::KERNEL_INVALID_SIZE
    );
}

#[test]
fn stream_command_packets_are_checked() {
    for (cmd, words) in [(6, vec![0]), (8, vec![0]), (207, vec![0]), (213, vec![0])] {
        let mut fx = Fx::new();
        fx.running();
        fx.ok(109, &[1, 0, 0], &[42]);
        assert_eq!(fx.rc(cmd, &words, &[]), BAD, "cmd {cmd}");
    }
    let mut fx = Fx::new();
    fx.running();
    // Submit: 12 raw bytes, one input buffer, an EOS byte of 0 or 1.
    assert_eq!(fx.rc(109, &[1, 0, 0, 0], &[42]), BAD);
    assert_eq!(fx.rc(109, &[1, 0, 2], &[42]), BAD);
    assert_eq!(fx.rc(109, &[1, 0, 0], &[]), BAD);
    assert_eq!(fx.rc(109, &[1, 0, 0], &[42]), ResultCode::SUCCESS);
    fx.ok(213, &[], &[]);
    // Release: 32 raw bytes, words 1, 6 and 7 zero.
    for (a, b, c) in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1)] {
        let words = [7, a, 0, 0, 0, 0, b, c];
        assert_eq!(fx.rc(314, &words, &[]), BAD, "{words:?}");
    }
    assert_eq!(fx.rc(314, &[7, 0, 0, 0, 0, 0, 0], &[]), BAD);
    assert_eq!(
        fx.rc(314, &[7, 0, 0, 0, 0, 0, 0, 0], &[]),
        ResultCode::SUCCESS
    );
}

#[test]
fn release_fence_words_are_read_one_by_one() {
    let not_implemented = ResultCode::KERNEL_NOT_IMPLEMENTED;
    // (syncpoint word, mode, value low, value high) -> result.
    let cases = [
        ([5, 0, 0, 0], ResultCode::KERNEL_NOT_FOUND),
        ([0, 1, 0, 0], not_implemented),
        ([0, 0, 1, 0], ResultCode::KERNEL_NOT_FOUND),
        ([0, 0, 0, 1], not_implemented),
        // Pairs of equal words: a fence is present whenever any word is set.
        ([1, 1, 0, 0], not_implemented),
        ([0, 1, 1, 0], not_implemented),
        ([0, 0, 1, 1], not_implemented),
    ];
    for (fence, expected) in cases {
        let mut fx = Fx::new();
        fx.running();
        fx.ok(109, &[1, 0, 0], &[42]);
        fx.ok(213, &[], &[]);
        let words = [7, 0, fence[0], fence[1], fence[2], fence[3], 0, 0];
        assert_eq!(fx.rc(314, &words, &[]), expected, "{fence:?}");
        // Only an unimplemented fence form is recorded as a service gap.
        assert_eq!(
            fx.gap_recorded(314),
            expected == not_implemented,
            "{fence:?}"
        );
    }
}

#[test]
fn codec_errors_reach_the_guest_with_their_hos_codes() {
    let mut fx = Fx::new();
    assert_eq!(fx.rc(6, &[], &[]), ResultCode::KERNEL_INVALID_STATE);
    assert_eq!(fx.rc(213, &[], &[]), ResultCode::KERNEL_INVALID_STATE);
    fx.running();
    assert_eq!(fx.rc(213, &[], &[]), ResultCode::from_raw(0x1C_286F));
    assert_eq!(
        fx.rc(314, &[9, 0, 0, 0, 0, 0, 0, 0], &[]),
        ResultCode::KERNEL_NOT_FOUND
    );
    assert_eq!(
        fx.rc(109, &[1, 0, 0], &[0; 1025]),
        ResultCode::KERNEL_INVALID_SIZE
    );
}

#[test]
fn unknown_commands_and_metadata() {
    let mut fx = Fx::new();
    assert_eq!(fx.rc(999, &[], &[]), ResultCode::KERNEL_NOT_IMPLEMENTED);
    assert!(fx.gap_recorded(999));
    assert!(!fx.gap_recorded(6));
    let codec = VideoCodec::new(&VideoContext {
        images: Arc::clone(&fx.images),
        nv: fx.nv.clone(),
        encoder: false,
    });
    assert_eq!(codec.service_name(), "appletOE");
    assert_eq!(codec.interface_name(), "am::IVideoCodec");
    for cmd in [3, 6, 8, 101, 109, 115, 200, 201, 207, 212, 213, 311, 314] {
        assert!(
            codec.command_table().iter().any(|m| m.cmd_id == cmd),
            "cmd {cmd}"
        );
    }
}

#[test]
fn closing_the_session_finalizes_and_frees_the_syncpoint() {
    let mut fx = Fx::new();
    let id = fx.running();
    assert!(fx.syncpoint(id).is_some());
    let sess = fx.sess;
    fx.router.reclaim_session(&mut fx.k, sess);
    assert_eq!(fx.syncpoint(id), None);
}

#[test]
fn another_decoder_does_not_cancel_a_pending_wait() {
    let mut fx = Fx::with_pools(&[(7, small_preference(), 4096), (9, small_preference(), 4096)]);
    let a = fx.running_on(fx.sess, 7);
    let other = fx.open_session();
    fx.running_on(other, 9);
    fx.ok(109, &[1, 0, 0], &[42]);
    fx.ok(213, &[], &[]);
    let client = fx.client_syncpoint();
    fx.ok(314, &[7, 0, !client, 0, 1, 0, 0, 0], &[]);
    fx.ok(109, &[2, 0, 0], &[42]);
    assert_eq!(fx.syncpoint(a), Some(1));
    // The other decoder runs a command that pumps it.
    assert_eq!(
        fx.call_on(other, 109, &[3, 0, 0], &[], &[42]).0,
        ResultCode::SUCCESS
    );
    fx.advance(client, 1);
    fx.ok(3, &[], &[]);
    assert_eq!(
        fx.syncpoint(a),
        Some(2),
        "the first decoder's wait survived"
    );
}

#[test]
fn a_wait_moves_on_to_the_next_unreached_fence() {
    let mut fx = Fx::with_pools(&[(7, small_preference(), 4096), (8, small_preference(), 4096)]);
    fx.configure_on(fx.sess);
    let id = !read_u32_le(&fx.ok(311, &[7, 0, 0, 0], &[]), 0).unwrap();
    fx.ok(311, &[8, 0, 0, 0], &[]);
    fx.ok(6, &[], &[]);
    fx.ok(109, &[1, 0, 0], &[42]);
    fx.ok(109, &[2, 0, 0], &[42]);
    fx.ok(213, &[], &[]);
    fx.ok(213, &[], &[]);
    assert_eq!(fx.syncpoint(id), Some(2));
    // Both images come back behind client fences 1 and 2; two pictures wait for them.
    let client = fx.client_syncpoint();
    fx.ok(314, &[7, 0, !client, 0, 1, 0, 0, 0], &[]);
    fx.ok(314, &[8, 0, !client, 0, 2, 0, 0, 0], &[]);
    fx.ok(109, &[3, 0, 0], &[42]);
    fx.ok(109, &[4, 0, 0], &[42]);
    assert_eq!(fx.syncpoint(id), Some(2));
    fx.advance(client, 1);
    fx.ok(3, &[], &[]);
    assert_eq!(fx.syncpoint(id), Some(3));
    fx.advance(client, 1);
    fx.ok(3, &[], &[]);
    assert_eq!(fx.syncpoint(id), Some(4));
}

#[test]
fn a_wait_whose_image_left_the_registry_is_dropped_and_counted() {
    let mut fx = Fx::new();
    let id = fx.running();
    fx.ok(109, &[1, 0, 0], &[42]);
    fx.ok(213, &[], &[]);
    let client = fx.client_syncpoint();
    fx.ok(314, &[7, 0, !client, 0, 1, 0, 0, 0], &[]);
    fx.ok(109, &[2, 0, 0], &[42]);
    // The pool is destroyed while the decoder waits for the client's fence.
    fx.images.lock().unwrap().images[0].memory_id = 0;
    fx.advance(client, 1);
    // The unrelated call still succeeds; the decoder's wait is dropped and counted.
    assert_eq!(fx.rc(3, &[], &[]), ResultCode::SUCCESS);
    assert_eq!(fx.router.ipc_diag_stats().video_resume_failures, 1);
    assert_eq!(fx.syncpoint(id), Some(1));
    // A stream command now sees the missing image.
    assert_eq!(fx.rc(213, &[], &[]), ResultCode::KERNEL_NOT_FOUND);
}
