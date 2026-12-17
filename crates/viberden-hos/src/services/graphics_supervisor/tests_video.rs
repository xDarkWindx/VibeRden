use super::tests::{build_tipc_req, send_tipc};
use super::*;
use crate::ipc::{IpcRouter, wire::BufferDescriptorABW};
use crate::services::{
    ServiceSet,
    test_harness::{BUF_A0_VA, MockGuestMem, make_kernel, open_direct_session},
};
use crate::svc::{SvcPayload, SvcRequest};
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
#[test]
fn native_video_tipc_writes_before_acquire_and_wakes_the_waiter() {
    let (mut k, caller) = make_kernel(PlatformFacts::SWITCH2);
    let mut router = IpcRouter::new().unwrap();
    let set = ServiceSet::new();
    router.attach_service_set(&set);
    let nv = set.nvdrv_state();
    let mut mem = MockGuestMem::new();
    let heap = k.page_table().heap_region().start;
    let resv = k
        .page_table_mut()
        .begin_heap_growth(ByteLen::new(0x200000), |_| {
            Some(viberden_types::GuestPAddr::new(0x80000000))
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
    let va = heap.get() + 4096;
    let memory_id = {
        let mut n = nv.lock().unwrap();
        n.set_video_backend(Arc::new(Synthetic));
        let id = n.nvmap_mut().create_handle_u64(4096).unwrap();
        assert_eq!(n.nvmap_mut().alloc_native(id, va), NvResult::Success);
        id
    };
    let mut preference = [0; 16];
    preference[1] = 1;
    preference[2] = 0x10001;
    let c = VideoContext {
        images: Arc::new(Mutex::new(NativeImageRegistry {
            images: vec![NativeImageEntry {
                id: 7,
                memory_id,
                preference,
                size: 4096,
                window_pool: false,
                video_pool_id: Some(7),
            }],
            backings: vec![],
        })),
        nv: nv.clone(),
        encoder: false,
    };
    router
        .registry_mut()
        .register("vtest", move || Box::new(VideoCodec::new(&c)))
        .unwrap();
    let (_, sess) = open_direct_session(&mut k, &mut router, "vtest");
    let ev = k.create_owned_event_object(false).unwrap();
    let mut call = |cmd, words: &[u32], handles: &[u32], input: &[u8]| {
        let raw = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        mem.write_raw(BUF_A0_VA, input);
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
            &mut router,
            &mut k,
            caller,
            sess,
            &mut mem,
            &build_tipc_req(cmd, handles, &desc, &[], &raw),
        );
        assert_eq!(r.result, ResultCode::SUCCESS, "cmd {cmd}");
        r.raw_out
    };
    call(201, &[4096, 0, 1, 3, 2, 1], &[tm.raw()], &[]);
    call(101, &[2, 2, 30, 1024, 0, 0, 0, 0], &[], b"video/av1");
    let f = call(311, &[7, 0, 0, 0], &[], &[]);
    let id = !read_u32_le(&f, 0).unwrap();
    assert_eq!(read_u64_le(&f, 8), Some(1));
    nv.lock().unwrap().native_waits.push((ev, id, 1, false));
    call(6, &[], &[], &[]);
    assert_eq!(call(109, &[25, 0, 0], &[], &[42]), 1u64.to_le_bytes());
    assert!(nv.lock().unwrap().native_waits.is_empty());
    assert_eq!(nv.lock().unwrap().syncpoints().read_allocated(id), Some(1));
    let props = call(213, &[], &[], &[]);
    assert_eq!(read_u32_le(&props, 0), Some(7));
    assert_eq!(read_u64_le(&props, 24), Some(25000));
    let client = nv
        .lock()
        .unwrap()
        .syncpoints_mut()
        .allocate_syncpoint()
        .unwrap();
    let released = call(314, &[7, 0, !client, 0, 1, 0, 0, 0], &[], &[]);
    assert_eq!(read_u64_le(&released, 8), Some(2));
    call(109, &[30, 0, 0], &[], &[42]);
    assert_eq!(nv.lock().unwrap().syncpoints().read_allocated(id), Some(1));
    nv.lock()
        .unwrap()
        .syncpoints_mut()
        .increment_sync(client, 1);
    // This command does not pump the codec. Step 3 must notice the release.
    call(3, &[], &[], &[]);
    assert_eq!(nv.lock().unwrap().syncpoints().read_allocated(id), Some(2));
    let next = call(213, &[], &[], &[]);
    assert_eq!(read_u64_le(&next, 24), Some(30000));
    call(8, &[], &[], &[]);
    call(6, &[], &[], &[]);
    call(207, &[], &[], &[]);
    assert_eq!(nv.lock().unwrap().syncpoints().read_allocated(id), Some(2));
    call(212, &[7, 0, 0, 0, 0, 0, 0, 0], &[], &[]);
    call(115, &[], &[], &[]);
    assert_eq!(nv.lock().unwrap().syncpoints().read_allocated(id), None);
    assert_eq!(mem.read_raw(va, 2), [42, 42]);
    assert_eq!(mem.read_raw(va + 1024, 2), [126, 129]);
    assert_eq!(k.objects().get(ev).unwrap().is_signaled(), Some(true));
}
