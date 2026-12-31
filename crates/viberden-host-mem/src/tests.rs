//! Host memory tests: admission, coherence, exclusives, landings and fastmem.

use std::ops::ControlFlow;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex, mpsc};
use std::thread;
use std::time::Duration;

use viberden_hw_spec::{DramLayout, PlatformFacts};
use viberden_memory_model::{
    CoherenceFaultKind, CpuSubrangeWrite, GuestAccessError, GuestMemoryAccess, GuestPod, GuestPtr,
    KernelZeroKind, PAGE_STAMP_EPOCH_MASK, PageLedger, PageLedgerError, PageProtectionState,
    PageRewatchConfig, ProducerOwner, ReadTrapMode, ReadbackRange, ResourceDomain, ResourceOwner,
    WriteLogEntry, build_readback_ticket,
};
use viberden_types::cpu::{
    CpuEnv, CpuMemoryFault, DataCacheOp, InstructionCacheOp, MemoryAccessKind, MemoryFaultKind,
};
use viberden_types::{
    BufferHandle, ByteLen, ContentEpoch, FrameId, GUEST_PAGE_SIZE, GpuFenceSeq, GuestPAddr,
    GuestVAddr, HostPageIndex, HostPageSize, ImageHandle, MappingEpoch, PageIndex, Platform,
    WorkSeq, WriterId,
};

use crate::coherence::has_mapping_epoch_headroom;
use crate::fastmem::record_arena_release_failure_for_test;
use crate::host_memory::{has_content_epoch_headroom, prevalidate_ledger_range};
use crate::os_vm::to_usize;
use crate::{
    AdmissionState, DeviceMemory, EXCLUSIVE_GRANULE_BYTES, ExclusiveCommitHook,
    ExclusiveReservation, FastmemArena, FastmemBackingMode, FlatGuestMap, GuestAddressTranslator,
    GuestPagePerms, HostCpuMemoryAdapter, HostMemory, HostMemoryConfig, HostMemoryError,
    HostPageProtectionTable, HostPageTransition, ICACHE_OP_QUEUE_CAP, LandOutcome, LandRequest,
    MAX_ADDRESS_SPACE_BITS, MIN_ADDRESS_SPACE_BITS, NoopProducerLander, OsVmError, PendingIcacheOp,
    PhysicalExclusiveMonitor, PreparedFlatMap, PreparedFlatUnmap, ProducerLander,
    ProducerScratchPool, VaBackingUpdate, VaProtectionUpdate, VmProtect, arena_release_failures,
    probe_allocation_granularity, probe_host_page_size, validate_address_space_bits,
    validate_aligned_range, validate_allocation_granularity, validate_byte_range,
    validate_probed_page_size,
};

const PAGE: u64 = GUEST_PAGE_SIZE;
const PAGE_LEN: usize = 0x1000;

type HookHostSlot = Arc<Mutex<Option<Arc<HostMemory<FlatGuestMap, HookLander>>>>>;

fn host_page_4k() -> HostPageSize {
    HostPageSize::new(PAGE).unwrap()
}

fn small_config(pages: u64, max_writers: usize, cap: usize, retries: u32) -> HostMemoryConfig {
    HostMemoryConfig {
        dram_bytes: ByteLen::new(pages.saturating_mul(PAGE)),
        host_page_size: host_page_4k(),
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::default(),
        write_log_max_writers: max_writers,
        write_log_capacity_per_writer: cap,
        max_land_revalidation_retries: retries,
    }
}

fn make_buffer_handle(index: u32) -> BufferHandle {
    BufferHandle::from_raw_parts(index, 1).unwrap()
}

fn make_image_handle(index: u32) -> ImageHandle {
    ImageHandle::from_raw_parts(index, 1).unwrap()
}

fn read_phys_vec(mem: &DeviceMemory, paddr: GuestPAddr, len: usize) -> Vec<u8> {
    let mut buf = vec![0_u8; len];
    mem.read_physical(paddr, &mut buf).unwrap();
    buf
}

fn drain_entries<T, L>(host: &HostMemory<T, L>) -> Vec<WriteLogEntry> {
    let mut out = Vec::new();
    host.drain_write_log(|entry| {
        out.push(entry);
        ControlFlow::Continue(())
    })
    .unwrap();
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OversizedPod {
    words: [u64; 16], // 128 bytes (> 64 B inline threshold)
}

impl GuestPod for OversizedPod {
    const SIZE: usize = 128;
    const ALIGN: usize = 8;

    fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
        if bytes.len() != Self::SIZE {
            return Err(GuestAccessError::BufferLengthMismatch {
                expected: Self::SIZE,
                actual: bytes.len(),
            });
        }
        let mut words = [0_u64; 16];
        for (idx, word) in words.iter_mut().enumerate() {
            let start = idx.saturating_mul(8);
            let chunk = bytes.get(start..start.saturating_add(8)).unwrap();
            *word = u64::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(Self { words })
    }

    fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        let dst_len = dst.len();
        if dst_len != Self::SIZE {
            return Err(GuestAccessError::BufferLengthMismatch {
                expected: Self::SIZE,
                actual: dst_len,
            });
        }
        for (idx, word) in self.words.iter().enumerate() {
            let start = idx.saturating_mul(8);
            let slot = dst.get_mut(start..start.saturating_add(8)).unwrap();
            slot.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }
}

type LandCallback = Box<dyn FnMut(LandRequest) -> Result<LandOutcome, CoherenceFaultKind> + Send>;

struct HookLander {
    on_land: Mutex<LandCallback>,
}

impl std::fmt::Debug for HookLander {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HookLander").finish_non_exhaustive()
    }
}

impl HookLander {
    fn new<F>(f: F) -> Self
    where
        F: FnMut(LandRequest) -> Result<LandOutcome, CoherenceFaultKind> + Send + 'static,
    {
        Self {
            on_land: Mutex::new(Box::new(f)),
        }
    }
}

impl ProducerLander for HookLander {
    fn wait_and_land(&self, req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind> {
        self.on_land.lock().unwrap()(req)
    }
}

fn cfg_for_platform(
    facts: PlatformFacts,
    layout: DramLayout,
) -> Result<HostMemoryConfig, HostMemoryError> {
    HostMemoryConfig::for_platform(
        facts,
        layout,
        host_page_4k(),
        PageRewatchConfig::Always,
        ReadTrapMode::default(),
        8,
        16,
        8,
    )
}

/// 1. `device_memory_zeroed_aligned_and_bounds_checked`
#[test]
fn device_memory_zeroed_aligned_and_bounds_checked() {
    let ok_s1 = cfg_for_platform(PlatformFacts::SWITCH1, DramLayout::Gb4).unwrap();
    assert_eq!(ok_s1.dram_bytes, DramLayout::Gb4.total_bytes());
    assert!(cfg_for_platform(PlatformFacts::SWITCH2, DramLayout::Gb12).is_ok());
    assert_eq!(
        cfg_for_platform(PlatformFacts::SWITCH1, DramLayout::Gb12),
        Err(HostMemoryError::UnsupportedPlatformLayout {
            platform: Platform::Switch1,
            layout: DramLayout::Gb12,
        })
    );
    assert_eq!(
        cfg_for_platform(PlatformFacts::SWITCH2, DramLayout::Gb4),
        Err(HostMemoryError::UnsupportedPlatformLayout {
            platform: Platform::Switch2,
            layout: DramLayout::Gb4,
        })
    );

    assert_eq!(
        DeviceMemory::new_aligned(ByteLen::ZERO, host_page_4k()).unwrap_err(),
        HostMemoryError::InvalidDramSize {
            bytes: ByteLen::ZERO
        }
    );
    assert_eq!(
        DeviceMemory::new_aligned(ByteLen::new(PAGE.saturating_add(1)), host_page_4k())
            .unwrap_err(),
        HostMemoryError::InvalidDramSize {
            bytes: ByteLen::new(PAGE.saturating_add(1))
        }
    );

    let mem =
        DeviceMemory::new_aligned(ByteLen::new(PAGE.saturating_mul(4)), host_page_4k()).unwrap();
    assert_eq!(mem.len(), ByteLen::new(PAGE.saturating_mul(4)));
    assert_eq!(mem.total_guest_pages(), 4);
    assert_eq!(mem.align(), usize::try_from(PAGE).unwrap());
    assert!(format!("{mem:?}").contains("DeviceMemory"));
    assert_ne!(HostMemoryError::SessionClosing.to_string(), "");
    assert!(
        read_phys_vec(&mem, GuestPAddr::new(0), 64)
            .iter()
            .all(|&b| b == 0)
    );

    let end_paddr = GuestPAddr::new(PAGE.saturating_mul(4).saturating_sub(4));
    assert_eq!(mem.write_physical(end_paddr, &[1, 2, 3, 4]), Ok(()));
    assert_eq!(read_phys_vec(&mem, end_paddr, 4), vec![1, 2, 3, 4]);
    assert_eq!(mem.zero_physical(end_paddr, ByteLen::new(4)), Ok(()));
    assert_eq!(read_phys_vec(&mem, end_paddr, 4), vec![0, 0, 0, 0]);
    assert_eq!(
        mem.validate_physical_range(end_paddr, ByteLen::new(5)),
        Err(HostMemoryError::PhysicalRangeOutOfBounds {
            paddr: end_paddr,
            len: ByteLen::new(5),
            dram_bytes: mem.len(),
        })
    );
    assert_eq!(
        mem.validate_physical_range(GuestPAddr::new(u64::MAX), ByteLen::new(1)),
        Err(HostMemoryError::PhysicalRangeOverflow {
            paddr: GuestPAddr::new(u64::MAX),
            len: ByteLen::new(1),
        })
    );
    let drops_before = DeviceMemory::dropped_allocations_for_test();
    drop(mem);
    assert!(DeviceMemory::dropped_allocations_for_test() > drops_before);

    // FlatGuestMap coalesces contiguous pages with matching perms and splits differing perms.
    let map = FlatGuestMap::new();
    let base_v = GuestVAddr::new(0x1000);
    map.map_pages(base_v, GuestPAddr::new(0), 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    map.map_pages(
        GuestVAddr::new(0x2000),
        GuestPAddr::new(PAGE),
        1,
        GuestPagePerms::READ_ONLY,
    )
    .unwrap();
    let mut segs = Vec::new();
    map.translate_range(base_v, ByteLen::new(PAGE.saturating_mul(2)), &mut segs)
        .unwrap();
    assert_eq!(segs.len(), 2);
    map.map_pages(
        GuestVAddr::new(0x2000),
        GuestPAddr::new(PAGE),
        1,
        GuestPagePerms::READ_WRITE,
    )
    .unwrap();
    map.translate_range(base_v, ByteLen::new(PAGE.saturating_mul(2)), &mut segs)
        .unwrap();
    assert_eq!(segs.len(), 1);

    let mut pool = ProducerScratchPool::new(2);
    assert_eq!(pool.max_writers(), 2);
    assert_eq!(pool.register(WriterId::CpuCore(0)), Ok(()));
    assert_eq!(pool.register(WriterId::HleService(42)), Ok(()));
    assert_eq!(pool.high_water_writers(), 2);
    assert_eq!(
        pool.register(WriterId::HleService(99)),
        Err(HostMemoryError::ProducerScratchFull { limit: 2 })
    );
    assert_eq!(pool.unregister(WriterId::CpuCore(0)), Ok(()));
    assert_eq!(
        pool.unregister(WriterId::CpuCore(0)),
        Err(HostMemoryError::WriterNotRegistered(WriterId::CpuCore(0)))
    );
}

/// 2. `b4_two_phase_write_atomicity_all_failure_modes`
#[test]
fn b4_two_phase_write_atomicity_all_failure_modes() {
    let last = PAGE_STAMP_EPOCH_MASK;
    assert!(has_content_epoch_headroom(ContentEpoch::new(last - 2), 2));
    assert!(!has_content_epoch_headroom(ContentEpoch::new(last - 1), 2));
    assert!(!has_content_epoch_headroom(ContentEpoch::new(last), 1));

    let host = HostMemory::new(
        small_config(8, 4, 2, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();

    let v0 = GuestVAddr::new(0x10_0000);
    let v1 = GuestVAddr::new(0x10_1000);
    let p0 = GuestPAddr::new(PAGE);
    let p1 = GuestPAddr::new(PAGE.saturating_mul(5));
    let p0_tail = GuestPAddr::new(p0.get().saturating_add(0xFFC));
    let cross = GuestVAddr::new(0x10_0FFC);
    let payload = [0xAB_u8; 8];

    host.device_memory()
        .write_physical(p0_tail, &[0x11; 4])
        .unwrap();
    let initial_epoch = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();

    // (a) 2nd segment unmapped.
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    assert_eq!(
        host.open_producer_view(writer)
            .unwrap()
            .write_bytes(cross, writer, &payload),
        Err(GuestAccessError::Unmapped {
            addr: cross,
            len: ByteLen::new(8),
        })
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), p0_tail, 4),
        vec![0x11; 4]
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        initial_epoch
    );
    assert_eq!(drain_entries(&host).len(), 0);

    // (b) 2nd segment ReadOnly -> PermissionDenied.
    host.translator()
        .map_pages(v1, p1, 1, GuestPagePerms::READ_ONLY)
        .unwrap();
    assert_eq!(
        host.open_producer_view(writer)
            .unwrap()
            .write_bytes(cross, writer, &payload),
        Err(GuestAccessError::PermissionDenied {
            addr: cross,
            len: ByteLen::new(8),
        })
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), p0_tail, 4),
        vec![0x11; 4]
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        initial_epoch
    );

    // (c) Unknown WriterId.
    host.translator()
        .map_pages(v1, p1, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    assert_eq!(
        host.open_producer_view(writer).unwrap().write_bytes(
            cross,
            WriterId::HleService(77),
            &payload
        ),
        Err(GuestAccessError::CoherenceFault {
            addr: cross,
            len: ByteLen::new(8),
            kind: CoherenceFaultKind::UnknownWriter,
        })
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), p0_tail, 4),
        vec![0x11; 4]
    );

    // (d) WriteLog has capacity 2; consume 1 slot so only K - 1 = 1 slot remains.
    let mut guard = host.open_producer_view(writer).unwrap();
    guard.write_bytes(v0, writer, &[0x22; 4]).unwrap();
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    assert_eq!(
        guard.write_bytes(cross, writer, &payload),
        Err(GuestAccessError::CoherenceFault {
            addr: cross,
            len: ByteLen::new(8),
            kind: CoherenceFaultKind::WriteLogFull,
        })
    );
    drop(guard);
    assert_eq!(
        read_phys_vec(host.device_memory(), p0_tail, 4),
        vec![0x11; 4]
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(host.counters().write_log_full_rejections, 1);
    assert_eq!(drain_entries(&host).len(), 1);

    // Exact K = 2 free slots succeeds atomically across both segments.
    host.open_producer_view(writer)
        .unwrap()
        .write_bytes(cross, writer, &payload)
        .unwrap();
    assert_eq!(drain_entries(&host).len(), 2);
}

/// 3. `b4_land_first_releases_gate_and_revalidates_mid_wait_remap`
#[test]
fn b4_land_first_releases_gate_and_revalidates_mid_wait_remap() {
    let v0 = GuestVAddr::new(0x20_0000);
    let v1 = GuestVAddr::new(0x20_1000);
    let cross = GuestVAddr::new(0x20_0FFC);
    let p0 = GuestPAddr::new(PAGE);
    let p1 = GuestPAddr::new(PAGE.saturating_mul(3));
    let p2 = GuestPAddr::new(PAGE.saturating_mul(5));
    let p3 = GuestPAddr::new(PAGE.saturating_mul(6));
    let owner1 = ProducerOwner::Buffer(make_buffer_handle(1));
    let owner2 = ProducerOwner::Buffer(make_buffer_handle(2));
    let writer = WriterId::CpuCore(0);

    let gate_was_free = Arc::new(AtomicBool::new(false));
    let gate_free_cb = Arc::clone(&gate_was_free);
    let host_slot: HookHostSlot = Arc::new(Mutex::new(None));
    let host_slot_cb = Arc::clone(&host_slot);

    let lander = HookLander::new(move |_req| {
        let host = host_slot_cb.lock().unwrap().clone().unwrap();
        gate_free_cb.store(host.try_lock_gate_free(), Ordering::SeqCst);
        let _ = host
            .translator()
            .map_pages(v1, p2, 1, GuestPagePerms::READ_WRITE);
        Ok(LandOutcome::Landed)
    });

    let host =
        Arc::new(HostMemory::new(small_config(8, 4, 16, 4), FlatGuestMap::new(), lander).unwrap());
    *host_slot.lock().unwrap() = Some(Arc::clone(&host));
    host.register_writer(writer).unwrap();
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.translator()
        .map_pages(v1, p1, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.with_ledger_mut(|l| {
        l.mark_gpu_producer(
            owner1,
            p1,
            ByteLen::new(PAGE),
            WorkSeq::new(1),
            GpuFenceSeq::new(1),
        )
    })
    .unwrap()
    .unwrap();

    host.open_producer_view(writer)
        .unwrap()
        .write_bytes(cross, writer, &[0x55; 8])
        .unwrap();
    assert!(gate_was_free.load(Ordering::SeqCst));
    assert_eq!(host.counters().land_first_retries, 1);
    assert_eq!(read_phys_vec(host.device_memory(), p1, 4), vec![0_u8; 4]);
    assert_eq!(read_phys_vec(host.device_memory(), p2, 4), vec![0x55; 4]);

    // Mid-wait permission downgrade to RO rejects write with 0 bytes mutated in p0.
    host.translator()
        .map_pages(v1, p1, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    {
        let host_cb = Arc::clone(&host);
        *host.lander().on_land.lock().unwrap() = Box::new(move |_req| {
            let _ = host_cb
                .translator()
                .map_pages(v1, p1, 1, GuestPagePerms::READ_ONLY);
            Ok(LandOutcome::Landed)
        });
    }
    assert_eq!(
        host.open_producer_view(writer)
            .unwrap()
            .write_bytes(cross, writer, &[0x99; 8]),
        Err(GuestAccessError::PermissionDenied {
            addr: cross,
            len: ByteLen::new(8),
        })
    );
    assert_eq!(
        read_phys_vec(
            host.device_memory(),
            GuestPAddr::new(p0.get().saturating_add(0xFFC)),
            4
        ),
        vec![0x55; 4]
    );

    // Late readback landing preserves newer CPU write (f9d2d0c9).
    let ticket = host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner2,
                p3,
                ByteLen::new(64),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
            let epoch = l.current_content_epoch();
            build_readback_ticket(
                l,
                owner2,
                &[ReadbackRange {
                    paddr: p3,
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
                epoch,
            )
        })
        .unwrap()
        .unwrap();
    let cpu_newer_epoch = ContentEpoch::new(ticket.guest_content_epoch.get().saturating_add(1));
    let p3_mid = GuestPAddr::new(p3.get().saturating_add(16));
    host.device_memory()
        .write_physical(p3_mid, &[0xCC; 16])
        .unwrap();
    let staging = [0xAA_u8; 64];
    let cpu_writes = [CpuSubrangeWrite {
        paddr: p3_mid,
        len: ByteLen::new(16),
        epoch: cpu_newer_epoch,
    }];
    host.commit_readback_landing(&ticket, GpuFenceSeq::new(2), &cpu_writes, &staging)
        .unwrap();
    let final_p3 = read_phys_vec(host.device_memory(), p3, 64);
    assert_eq!(final_p3.get(0..16), Some(&[0xAA_u8; 16][..]));
    assert_eq!(final_p3.get(16..32), Some(&[0xCC_u8; 16][..]));
    assert_eq!(final_p3.get(32..64), Some(&[0xAA_u8; 32][..]));
}

/// 4. `b9_kernel_zero_range_vs_pure_map_unmap`
#[test]
fn b9_kernel_zero_range_vs_pure_map_unmap() {
    let host = HostMemory::new(
        small_config(4, 4, 16, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let writer = WriterId::HleService(1);
    host.register_writer(writer).unwrap();

    let v0 = GuestVAddr::new(0x30_0000);
    let v1 = GuestVAddr::new(0x30_1000);
    let p0 = GuestPAddr::new(0);
    let p1 = GuestPAddr::new(PAGE);
    host.device_memory()
        .write_physical(p0, &[0xDD; 32])
        .unwrap();
    host.device_memory()
        .write_physical(p1, &[0xEE; 32])
        .unwrap();

    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    let e0 = host.translator().current_mapping_epoch();
    let e1 = host
        .translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_ONLY)
        .unwrap();
    let e2 = host
        .translator()
        .map_pages(v1, p1, 1, GuestPagePerms::NONE)
        .unwrap();
    assert!(e1.get() > e0.get());
    assert!(e2.get() > e1.get());
    assert_eq!(read_phys_vec(host.device_memory(), p0, 32), vec![0xDD; 32]);
    assert_eq!(read_phys_vec(host.device_memory(), p1, 32), vec![0xEE; 32]);
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);

    let mut guard = host.open_producer_view(writer).unwrap();
    guard
        .kernel_zero_range(
            v0,
            ByteLen::new(32),
            writer,
            KernelZeroKind::FreshAllocationZero,
        )
        .unwrap();
    guard
        .kernel_zero_range(
            v1,
            ByteLen::new(32),
            writer,
            KernelZeroKind::ProcessImageBssZero,
        )
        .unwrap();
    drop(guard);
    assert_eq!(read_phys_vec(host.device_memory(), p0, 32), vec![0_u8; 32]);
    assert_eq!(read_phys_vec(host.device_memory(), p1, 32), vec![0_u8; 32]);
    assert_eq!(drain_entries(&host).len(), 2);

    let e3 = host.translator().unmap_pages(v1, 1).unwrap();
    assert!(e3.get() > e2.get());
    assert_eq!(drain_entries(&host).len(), 0);
    let mut probe = [0_u8; 4];
    assert_eq!(
        host.open_producer_view(writer)
            .unwrap()
            .read_bytes(v1, &mut probe),
        Err(GuestAccessError::Unmapped {
            addr: v1,
            len: ByteLen::new(4),
        })
    );
    assert!(
        host.translator()
            .map_pages(
                GuestVAddr::new(0x30_0001),
                p0,
                1,
                GuestPagePerms::READ_WRITE
            )
            .is_err()
    );
    assert!(
        host.translator()
            .map_pages(v1, GuestPAddr::new(1), 1, GuestPagePerms::READ_WRITE)
            .is_err()
    );
}

/// 5. `concurrent_hle_service_and_last_cpu_core_scratch_and_queues`
#[test]
fn concurrent_hle_service_and_last_cpu_core_scratch_and_queues() {
    let host = Arc::new(
        HostMemory::new(
            small_config(8, 8, 32, 4),
            FlatGuestMap::new(),
            NoopProducerLander,
        )
        .unwrap(),
    );
    let writers = [
        WriterId::CpuCore(3),
        WriterId::CpuCore(5),
        WriterId::HleService(0),
        WriterId::HleService(42),
    ];
    for (idx, &writer) in writers.iter().enumerate() {
        host.register_writer(writer).unwrap();
        let off = u64::try_from(idx).unwrap().saturating_mul(PAGE);
        host.translator()
            .map_pages(
                GuestVAddr::new(0x40_0000_u64.saturating_add(off)),
                GuestPAddr::new(off),
                1,
                GuestPagePerms::READ_WRITE,
            )
            .unwrap();
    }

    let barrier = Arc::new(Barrier::new(writers.len()));
    let mut handles = Vec::new();
    for (idx, &writer) in writers.iter().enumerate() {
        let h = Arc::clone(&host);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            let mut guard = h.open_producer_view(writer).unwrap();
            let off = u64::try_from(idx).unwrap().saturating_mul(PAGE);
            let ptr =
                GuestPtr::<OversizedPod>::new(GuestVAddr::new(0x40_0000_u64.saturating_add(off)))
                    .unwrap();
            b.wait();
            for iter in 0_u64..8 {
                let tag = u64::try_from(idx)
                    .unwrap()
                    .saturating_mul(1000)
                    .saturating_add(iter);
                let pod = OversizedPod { words: [tag; 16] };
                guard.write_pod(ptr, pod).unwrap();
                assert_eq!(guard.read_pod(ptr).unwrap(), pod);
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    assert_eq!(host.counters().oversized_pod_heap_allocs, 0);
    assert_eq!(drain_entries(&host).len(), 32);
}

/// 6. `shutdown_admission_gate_rejects_new_ops_and_drains_inflight`
#[test]
fn shutdown_admission_gate_rejects_new_ops_and_drains_inflight() {
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let release_rx = Mutex::new(release_rx);
    let entered_tx = Mutex::new(Some(entered_tx));
    let lander = HookLander::new(move |_req| {
        if let Some(tx) = entered_tx.lock().unwrap().take() {
            let _ = tx.send(());
        }
        let _ = release_rx
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(2));
        Ok(LandOutcome::SessionClosing)
    });

    let host =
        Arc::new(HostMemory::new(small_config(4, 4, 16, 4), FlatGuestMap::new(), lander).unwrap());
    let (w0, w1) = (WriterId::CpuCore(0), WriterId::CpuCore(1));
    host.register_writer(w0).unwrap();
    host.register_writer(w1).unwrap();
    let v0 = GuestVAddr::new(0x50_0000);
    let p0 = GuestPAddr::new(0);
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.with_ledger_mut(|l| {
        l.mark_gpu_producer(
            ProducerOwner::Buffer(make_buffer_handle(10)),
            p0,
            ByteLen::new(PAGE),
            WorkSeq::new(1),
            GpuFenceSeq::new(1),
        )
    })
    .unwrap()
    .unwrap();

    assert!(host.is_accepting_ops());
    assert_eq!(host.admission_state(), AdmissionState::Open);
    let dbg_open = format!("{host:?}");
    assert!(dbg_open.contains("state: Open"));
    assert!(dbg_open.contains("in_flight: 0"));
    assert!(dbg_open.contains("SessionCoherenceGate"));

    let host_inflight = Arc::clone(&host);
    let inflight = thread::spawn(move || {
        let mut guard = host_inflight.open_producer_view(w0).unwrap();
        let mut buf = [0_u8; 4];
        assert!(guard.read_bytes(v0, &mut buf).is_err());
    });
    entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    host.begin_shutdown();
    assert!(!host.is_accepting_ops());
    assert_eq!(host.admission_state(), AdmissionState::Closing);

    let mut guard1 = host.open_producer_view(w1).unwrap();
    assert!(guard1.write_bytes(v0, w1, &[1, 2, 3, 4]).is_err());
    let mut dst = [0_u8; 4];
    assert!(guard1.read_bytes(v0, &mut dst).is_err());
    drop(guard1);
    assert_eq!(
        host.kernel_zero_physical_range(p0, ByteLen::new(PAGE), w1, KernelZeroKind::HeapGrowthZero),
        Err(HostMemoryError::SessionClosing)
    );
    assert_eq!(
        host.apply_mapping_change(
            &[(p0, ByteLen::new(PAGE))],
            MappingEpoch::new(2),
            |_| Ok(()),
            |_, ()| {}
        ),
        Err(HostMemoryError::SessionClosing)
    );
    assert!(host.counters().shutdown_rejected_ops >= 4);

    let (drained_tx, drained_rx) = mpsc::channel();
    let host_drain = Arc::clone(&host);
    let drainer = thread::spawn(move || {
        host_drain.drain_and_close();
        let _ = drained_tx.send(());
    });
    assert!(drained_rx.recv_timeout(Duration::from_millis(30)).is_err());

    release_tx.send(()).unwrap();
    drained_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    inflight.join().unwrap();
    drainer.join().unwrap();
    assert_eq!(host.admission_state(), AdmissionState::Drained);
}

/// 7. `empty_range_and_u64_overflow_contracts`
#[test]
fn empty_range_and_u64_overflow_contracts() {
    let host = HostMemory::new(
        small_config(2, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let w = WriterId::CpuCore(0);
    host.register_writer(w).unwrap();
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();

    let mut guard = host.open_producer_view(w).unwrap();
    let unmapped = GuestVAddr::new(0xDEAD_0000);
    assert_eq!(guard.read_bytes(unmapped, &mut []), Ok(()));
    assert_eq!(guard.write_bytes(unmapped, w, &[]), Ok(()));
    assert_eq!(guard.zero_range(unmapped, ByteLen::ZERO, w), Ok(()));
    assert_eq!(
        guard.kernel_zero_range(unmapped, ByteLen::ZERO, w, KernelZeroKind::HeapGrowthZero),
        Ok(())
    );

    let max_v = GuestVAddr::new(u64::MAX);
    let mut one = [0_u8; 1];
    assert_eq!(
        guard.read_bytes(max_v, &mut one),
        Err(GuestAccessError::AddressOverflow {
            addr: max_v,
            len: ByteLen::new(1),
        })
    );
    assert_eq!(
        guard.write_bytes(max_v, w, &[1]),
        Err(GuestAccessError::AddressOverflow {
            addr: max_v,
            len: ByteLen::new(1),
        })
    );
    assert_eq!(
        guard.zero_range(max_v, ByteLen::new(1), w),
        Err(GuestAccessError::AddressOverflow {
            addr: max_v,
            len: ByteLen::new(1),
        })
    );
    drop(guard);
    assert_eq!(
        host.kernel_zero_physical_range(
            GuestPAddr::new(0),
            ByteLen::ZERO,
            w,
            KernelZeroKind::FreshAllocationZero
        ),
        Ok(())
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);
}

struct VerifyLander {
    host_ref: Mutex<Option<Arc<HostMemory<FlatGuestMap, Self>>>>,
    calls: Mutex<Vec<(GuestPAddr, Vec<u8>, bool)>>,
}

impl ProducerLander for VerifyLander {
    fn wait_and_land(&self, _req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind> {
        Err(CoherenceFaultKind::ReadbackFailed)
    }

    fn verify_shadow_read(
        &self,
        paddr: GuestPAddr,
        guest_bytes: &[u8],
    ) -> Result<(), CoherenceFaultKind> {
        let free = self
            .host_ref
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|h| h.try_lock_gate_free());
        self.calls
            .lock()
            .unwrap()
            .push((paddr, guest_bytes.to_vec(), free));
        Ok(())
    }
}

/// 8. `land_first_retry_exhaustion_noop_lander_and_verify_shadow`
#[expect(
    clippy::too_many_lines,
    reason = "Combined test covering sub-cases (a)-(d) from design §6.1 item 8."
)]
#[test]
fn land_first_retry_exhaustion_noop_lander_and_verify_shadow() {
    let (v0, v1) = (GuestVAddr::new(0x60_0000), GuestVAddr::new(0x60_1000));
    let (p0, p1) = (GuestPAddr::new(0), GuestPAddr::new(PAGE.saturating_mul(2)));
    let w = WriterId::CpuCore(0);
    let owner = ProducerOwner::Buffer(make_buffer_handle(20));

    // (a) NoopProducerLander fails closed.
    let noop_host = HostMemory::new(
        small_config(4, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    noop_host.register_writer(w).unwrap();
    noop_host
        .translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    noop_host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner,
                p0,
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
        })
        .unwrap()
        .unwrap();
    let mut buf = [0_u8; 4];
    assert_eq!(
        noop_host
            .open_producer_view(w)
            .unwrap()
            .read_bytes(v0, &mut buf),
        Err(GuestAccessError::CoherenceFault {
            addr: v0,
            len: ByteLen::new(4),
            kind: CoherenceFaultKind::ReadbackFailed,
        })
    );

    // (b) Exhausting max_land_revalidation_retries increments counter without mutating RAM.
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let retry_host = HostMemory::new(
        small_config(4, 2, 8, 2),
        FlatGuestMap::new(),
        HookLander::new(move |_req| {
            calls_cb.fetch_add(1, Ordering::SeqCst);
            Ok(LandOutcome::Landed)
        }),
    )
    .unwrap();
    retry_host.register_writer(w).unwrap();
    retry_host
        .translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    retry_host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner,
                p0,
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        retry_host
            .open_producer_view(w)
            .unwrap()
            .write_bytes(v0, w, &[0x77; 4]),
        Err(GuestAccessError::CoherenceFault {
            addr: v0,
            len: ByteLen::new(4),
            kind: CoherenceFaultKind::ReadbackFailed,
        })
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    assert_eq!(retry_host.counters().max_revalidation_retries_exceeded, 1);
    assert_eq!(
        read_phys_vec(retry_host.device_memory(), p0, 4),
        vec![0_u8; 4]
    );

    // (c) LandOutcome::SessionClosing increments shutdown_rejected_ops.
    let closing_host = HostMemory::new(
        small_config(4, 2, 8, 2),
        FlatGuestMap::new(),
        HookLander::new(|_req| Ok(LandOutcome::SessionClosing)),
    )
    .unwrap();
    closing_host.register_writer(w).unwrap();
    closing_host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner,
                p0,
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        closing_host.kernel_zero_physical_range(
            p0,
            ByteLen::new(PAGE),
            w,
            KernelZeroKind::HeapGrowthZero
        ),
        Err(HostMemoryError::SessionClosing)
    );
    assert_eq!(closing_host.counters().shutdown_rejected_ops, 1);

    // (d) ReadTrapMode::Verify invokes verify_shadow_read per mapped physical segment OUTSIDE gate.
    let mut verify_cfg = small_config(4, 2, 8, 2);
    verify_cfg.read_trap_mode = ReadTrapMode::Verify;
    let verify_host = Arc::new(
        HostMemory::new(
            verify_cfg,
            FlatGuestMap::new(),
            VerifyLander {
                host_ref: Mutex::new(None),
                calls: Mutex::new(Vec::new()),
            },
        )
        .unwrap(),
    );
    *verify_host.lander().host_ref.lock().unwrap() = Some(Arc::clone(&verify_host));
    verify_host.register_writer(w).unwrap();
    verify_host
        .translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    verify_host
        .translator()
        .map_pages(v1, p1, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    verify_host
        .device_memory()
        .write_physical(GuestPAddr::new(0xFFC), &[1, 2, 3, 4])
        .unwrap();
    verify_host
        .device_memory()
        .write_physical(p1, &[5, 6, 7, 8])
        .unwrap();
    verify_host
        .with_ledger_mut(|l| {
            l.register_live_resource(p0, ByteLen::new(PAGE), ResourceDomain::Buffer)
        })
        .unwrap()
        .unwrap();
    let mut out = [0_u8; 8];
    verify_host
        .open_producer_view(w)
        .unwrap()
        .read_bytes(GuestVAddr::new(0x60_0FFC), &mut out)
        .unwrap();
    assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
    let log = verify_host.lander().calls.lock().unwrap();
    assert_eq!(log.len(), 2);
    assert_eq!(
        log.first(),
        Some(&(GuestPAddr::new(0xFFC), vec![1, 2, 3, 4], true))
    );
    assert_eq!(log.get(1), Some(&(p1, vec![5, 6, 7, 8], true)));
}

/// 9. `open_producer_view_enforces_spsc_and_oversized_pod_counter`
#[test]
fn open_producer_view_enforces_spsc_and_oversized_pod_counter() {
    let host = HostMemory::new(
        small_config(2, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let w = WriterId::HleService(7);
    host.register_writer(w).unwrap();
    let v0 = GuestVAddr::new(0x70_0000);
    host.translator()
        .map_pages(v0, GuestPAddr::new(0), 1, GuestPagePerms::READ_WRITE)
        .unwrap();

    let mut guard1 = host.open_producer_view(w).unwrap();
    assert_eq!(guard1.writer(), w);
    assert!(format!("{guard1:?}").contains("HostMemoryAccessGuard"));
    assert_eq!(
        host.open_producer_view(WriterId::HleService(999))
            .unwrap_err(),
        HostMemoryError::WriterNotRegistered(WriterId::HleService(999))
    );
    assert_eq!(
        host.open_producer_view(w).unwrap_err(),
        HostMemoryError::ProducerAlreadyOpen(w)
    );
    assert_eq!(
        host.unregister_writer(w),
        Err(HostMemoryError::ProducerAlreadyOpen(w))
    );

    let ptr = GuestPtr::<OversizedPod>::new(v0).unwrap();
    assert!(ptr.read(&mut guard1).is_ok());
    assert!(guard1.segment_scratch_capacity() > 0);
    assert_eq!(host.counters().oversized_pod_heap_allocs, 1);
    drop(guard1);

    assert!(host.open_producer_view(w).is_ok());
}

/// 10. `b2_kernel_zero_physical_range_reused_gpu_producer_page`
#[test]
fn b2_kernel_zero_physical_range_reused_gpu_producer_page() {
    let p0 = GuestPAddr::new(PAGE);
    let w = WriterId::HleService(3);
    let owner = ProducerOwner::Buffer(make_buffer_handle(40));
    let gate_was_free = Arc::new(AtomicBool::new(false));
    let gate_free_cb = Arc::clone(&gate_was_free);
    let host_slot: HookHostSlot = Arc::new(Mutex::new(None));
    let host_slot_cb = Arc::clone(&host_slot);

    let lander = HookLander::new(move |req| {
        let host = host_slot_cb.lock().unwrap().clone().unwrap();
        gate_free_cb.store(host.try_lock_gate_free(), Ordering::SeqCst);
        let ticket = host
            .with_ledger_mut(|l| {
                let epoch = l.current_content_epoch();
                build_readback_ticket(
                    l,
                    owner,
                    &[ReadbackRange {
                        paddr: GuestPAddr::new(req.page.get().saturating_mul(PAGE)),
                        len: ByteLen::new(PAGE),
                        staging_offset: ByteLen::ZERO,
                    }],
                    req.work_seq,
                    req.fence_seq,
                    epoch,
                )
            })
            .unwrap()
            .unwrap();
        let staging = vec![0xFE_u8; usize::try_from(PAGE).unwrap()];
        host.commit_readback_landing(&ticket, req.fence_seq, &[], &staging)
            .unwrap();
        Ok(LandOutcome::Landed)
    });

    let mut cfg = small_config(4, 4, 1, 4);
    cfg.rewatch = PageRewatchConfig::learned(1, 1).unwrap();
    let host = Arc::new(HostMemory::new(cfg, FlatGuestMap::new(), lander).unwrap());
    *host_slot.lock().unwrap() = Some(Arc::clone(&host));
    host.register_writer(w).unwrap();
    host.set_current_frame_id(Some(FrameId::new(1))).unwrap();

    assert_eq!(
        host.kernel_zero_physical_range(
            GuestPAddr::new(PAGE.saturating_add(1)),
            ByteLen::new(PAGE),
            w,
            KernelZeroKind::HeapGrowthZero
        ),
        Err(HostMemoryError::MisalignedPhysicalRange {
            paddr: GuestPAddr::new(PAGE.saturating_add(1)),
            len: ByteLen::new(PAGE),
        })
    );
    assert_eq!(
        host.kernel_zero_physical_range(
            p0,
            ByteLen::new(PAGE.saturating_add(1)),
            w,
            KernelZeroKind::HeapGrowthZero
        ),
        Err(HostMemoryError::MisalignedPhysicalRange {
            paddr: p0,
            len: ByteLen::new(PAGE.saturating_add(1)),
        })
    );

    host.with_ledger_mut(|l| {
        l.mark_gpu_producer(
            owner,
            p0,
            ByteLen::new(PAGE),
            WorkSeq::new(5),
            GpuFenceSeq::new(5),
        )
    })
    .unwrap()
    .unwrap();

    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    host.kernel_zero_physical_range(p0, ByteLen::new(PAGE), w, KernelZeroKind::HeapGrowthZero)
        .unwrap();
    assert!(gate_was_free.load(Ordering::SeqCst));
    assert_eq!(host.counters().land_first_retries, 1);
    assert!(
        read_phys_vec(host.device_memory(), p0, 64)
            .iter()
            .all(|&b| b == 0)
    );
    let epoch_after = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    assert!(epoch_after.get() > epoch_before.get());
    let entries = drain_entries(&host);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries.first().map(|e| e.paddr), Some(p0));

    // Learned rewatch + set_current_frame_id promotes Armed page to Volatile on kernel_zero_physical_range,
    // and exact capacity=1 rejects a second write when queue is full.
    host.with_ledger_mut(|l| {
        l.watch_write_ranges(
            ResourceOwner::Buffer(make_buffer_handle(41)),
            &[(p0, ByteLen::new(PAGE))],
        )
    })
    .unwrap()
    .unwrap();
    host.kernel_zero_physical_range(p0, ByteLen::new(PAGE), w, KernelZeroKind::HeapGrowthZero)
        .unwrap();
    let snap = host
        .with_ledger_mut(|l| l.page_snapshot(PageIndex::new(1)).unwrap())
        .unwrap();
    assert_eq!(snap.protection_state, PageProtectionState::Volatile);
    assert_eq!(
        host.kernel_zero_physical_range(p0, ByteLen::new(PAGE), w, KernelZeroKind::HeapGrowthZero),
        Err(HostMemoryError::WriteLogFull { writer: w })
    );
}

/// 11. `b3_apply_mapping_change_atomic_shutdown_and_concurrent_readers`
#[test]
fn b3_apply_mapping_change_atomic_shutdown_and_concurrent_readers() {
    let host = Arc::new(
        HostMemory::new(
            small_config(4, 4, 16, 4),
            FlatGuestMap::new(),
            NoopProducerLander,
        )
        .unwrap(),
    );
    let v0 = GuestVAddr::new(0x80_0000);
    let (p0, p1) = (GuestPAddr::new(0), GuestPAddr::new(PAGE));
    let reader_w = WriterId::CpuCore(0);
    host.register_writer(reader_w).unwrap();
    host.device_memory()
        .write_physical(p0, &[0x33; 16])
        .unwrap();
    host.device_memory()
        .write_physical(p1, &[0x44; 16])
        .unwrap();

    assert_eq!(
        host.apply_mapping_change(
            &[(p0, ByteLen::ZERO)],
            MappingEpoch::new(1),
            |_| Ok(()),
            |_, ()| {}
        ),
        Err(HostMemoryError::EmptyPhysicalRange)
    );
    assert_eq!(
        host.apply_mapping_change(
            &[(GuestPAddr::new(PAGE.saturating_mul(10)), ByteLen::new(PAGE))],
            MappingEpoch::new(1),
            |_| Ok(()),
            |_, ()| {}
        ),
        Err(HostMemoryError::PhysicalRangeOutOfBounds {
            paddr: GuestPAddr::new(PAGE.saturating_mul(10)),
            len: ByteLen::new(PAGE),
            dram_bytes: host.device_memory().len(),
        })
    );

    host.apply_mapping_change(
        &[(p0, ByteLen::new(PAGE))],
        MappingEpoch::new(7),
        |t| t.prepare_map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE),
        |_, prepared| {
            let _ = prepared.commit();
        },
    )
    .unwrap();
    let snap = host
        .with_ledger_mut(|l| {
            assert!(!host.try_lock_gate_free());
            l.page_snapshot(PageIndex::new(0)).unwrap()
        })
        .unwrap();
    assert!(host.try_lock_gate_free());
    assert_eq!(snap.mapping_epoch, MappingEpoch::new(7));

    let done = Arc::new(AtomicBool::new(false));
    let done_r = Arc::clone(&done);
    let host_r = Arc::clone(&host);
    let reader = thread::spawn(move || {
        let mut guard = host_r.open_producer_view(reader_w).unwrap();
        let mut buf = [0_u8; 16];
        while !done_r.load(Ordering::Acquire) {
            guard.read_bytes(v0, &mut buf).unwrap();
            assert!(buf == [0x33; 16] || buf == [0x44; 16]);
        }
    });

    for iter in 0_u64..32 {
        let target = if iter.is_multiple_of(2) { p1 } else { p0 };
        let new_epoch = MappingEpoch::new(10_u64.saturating_add(iter));
        host.apply_mapping_change(
            &[(target, ByteLen::new(PAGE))],
            new_epoch,
            |t| t.prepare_map_pages(v0, target, 1, GuestPagePerms::READ_WRITE),
            |_, prepared| {
                let _ = prepared.commit();
            },
        )
        .unwrap();
    }
    done.store(true, Ordering::Release);
    reader.join().unwrap();

    host.begin_shutdown();
    assert_eq!(
        host.apply_mapping_change(
            &[(p0, ByteLen::new(PAGE))],
            MappingEpoch::new(99),
            |_| Ok(()),
            |_, ()| {}
        ),
        Err(HostMemoryError::SessionClosing)
    );
    assert_eq!(host.counters().shutdown_rejected_ops, 1);
}

#[test]
fn spsc_writer_mismatch_rejected_before_phase1() {
    let host = HostMemory::new(
        small_config(2, 4, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let cpu0 = WriterId::CpuCore(0);
    let hle0 = WriterId::HleService(0);
    host.register_writer(cpu0).unwrap();
    host.register_writer(hle0).unwrap();

    let v0 = GuestVAddr::new(0x90_0000);
    let p0 = GuestPAddr::new(0);
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.device_memory().write_physical(p0, &[0x5A; 8]).unwrap();
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();

    let mut guard = host.open_producer_view(cpu0).unwrap();
    assert_eq!(
        guard.write_bytes(v0, hle0, &[0xFF; 8]),
        Err(GuestAccessError::CoherenceFault {
            addr: v0,
            len: ByteLen::new(8),
            kind: CoherenceFaultKind::UnknownWriter,
        })
    );
    assert_eq!(
        guard.zero_range(v0, ByteLen::new(8), hle0),
        Err(GuestAccessError::CoherenceFault {
            addr: v0,
            len: ByteLen::new(8),
            kind: CoherenceFaultKind::UnknownWriter,
        })
    );
    assert_eq!(
        guard.kernel_zero_range(v0, ByteLen::new(8), hle0, KernelZeroKind::HeapGrowthZero),
        Err(GuestAccessError::CoherenceFault {
            addr: v0,
            len: ByteLen::new(8),
            kind: CoherenceFaultKind::UnknownWriter,
        })
    );
    drop(guard);

    assert_eq!(read_phys_vec(host.device_memory(), p0, 8), vec![0x5A; 8]);
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);
}

#[test]
fn scratch_pool_enforces_max_writers_and_rejects_unregister_while_borrowed() {
    let mut pool = ProducerScratchPool::new(2);
    let cpu0 = WriterId::CpuCore(0);
    let hle1 = WriterId::HleService(1);
    let hle2 = WriterId::HleService(2);

    assert_eq!(pool.register(cpu0), Ok(()));
    assert_eq!(pool.register(hle1), Ok(()));
    let borrowed = pool.take_slot(cpu0).unwrap();

    assert_eq!(pool.register(cpu0), Ok(()));
    assert_eq!(
        pool.register(hle2),
        Err(HostMemoryError::ProducerScratchFull { limit: 2 })
    );
    assert_eq!(
        pool.take_slot(cpu0).unwrap_err(),
        HostMemoryError::ProducerAlreadyOpen(cpu0)
    );
    assert_eq!(
        pool.unregister(cpu0),
        Err(HostMemoryError::ProducerAlreadyOpen(cpu0))
    );

    pool.return_slot(cpu0, borrowed);
    assert_eq!(pool.unregister(cpu0), Ok(()));
    assert_eq!(pool.register(hle2), Ok(()));

    pool.return_slot(cpu0, crate::ProducerScratchSlot::default());
    assert_eq!(
        pool.take_slot(cpu0).unwrap_err(),
        HostMemoryError::WriterNotRegistered(cpu0)
    );
}

#[test]
fn landing_admission_accepts_closing_and_rejects_drained_plus_lock_free_counters() {
    let host = HostMemory::new(
        small_config(2, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let p0 = GuestPAddr::new(0);
    let owner = ProducerOwner::Buffer(make_buffer_handle(50));

    // Counters snapshot must never acquire SessionCoherenceGate (no deadlock under with_ledger_mut).
    let snap = host.with_ledger_mut(|_| host.counters()).unwrap();
    assert_eq!(snap.shutdown_rejected_ops, 0);

    let ticket = host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner,
                p0,
                ByteLen::new(64),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
            let epoch = l.current_content_epoch();
            build_readback_ticket(
                l,
                owner,
                &[ReadbackRange {
                    paddr: p0,
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
                epoch,
            )
        })
        .unwrap()
        .unwrap();

    host.begin_shutdown();
    assert_eq!(host.admission_state(), AdmissionState::Closing);
    let staging = [0xAB_u8; 64];
    host.commit_readback_landing(&ticket, GpuFenceSeq::new(1), &[], &staging)
        .unwrap();
    assert_eq!(read_phys_vec(host.device_memory(), p0, 64), vec![0xAB; 64]);

    host.drain_and_close();
    assert_eq!(host.admission_state(), AdmissionState::Drained);
    assert_eq!(
        host.commit_readback_landing(&ticket, GpuFenceSeq::new(1), &[], &staging),
        Err(HostMemoryError::SessionClosing)
    );
    assert_eq!(host.counters().shutdown_rejected_ops, 1);
}

#[test]
fn prevalidate_ledger_range_and_flat_guest_map_overflow_atomicity() {
    let ledger = PageLedger::new(2, host_page_4k(), PageRewatchConfig::Always).unwrap();
    assert_eq!(
        prevalidate_ledger_range(&ledger, GuestPAddr::new(0), ByteLen::new(PAGE)),
        Ok(())
    );
    assert_eq!(
        prevalidate_ledger_range(&ledger, GuestPAddr::new(0), ByteLen::ZERO),
        Err(PageLedgerError::EmptyRange)
    );
    assert_eq!(
        prevalidate_ledger_range(&ledger, GuestPAddr::new(u64::MAX), ByteLen::new(1)),
        Err(PageLedgerError::RangeOverflow {
            paddr: GuestPAddr::new(u64::MAX),
            len: ByteLen::new(1),
        })
    );
    assert!(matches!(
        prevalidate_ledger_range(
            &ledger,
            GuestPAddr::new(PAGE.saturating_mul(2)),
            ByteLen::new(1)
        ),
        Err(PageLedgerError::PageOutOfBounds { .. })
    ));

    let map = FlatGuestMap::new();
    let e0 = map.current_mapping_epoch();
    let high_v = GuestVAddr::new(u64::MAX.saturating_sub(0xFFF));
    let high_p = GuestPAddr::new(u64::MAX.saturating_sub(0xFFF));
    assert!(matches!(
        map.map_pages(
            GuestVAddr::new(0x1000),
            high_p,
            2,
            GuestPagePerms::READ_WRITE
        ),
        Err(HostMemoryError::PhysicalRangeOverflow { .. })
    ));
    assert!(matches!(
        map.map_pages(high_v, GuestPAddr::new(0), 2, GuestPagePerms::READ_WRITE),
        Err(HostMemoryError::PhysicalRangeOverflow { .. })
    ));
    assert!(matches!(
        map.map_pages(
            GuestVAddr::new(0x1000),
            GuestPAddr::new(0),
            u64::MAX,
            GuestPagePerms::READ_WRITE
        ),
        Err(HostMemoryError::PhysicalRangeOverflow { .. })
    ));
    assert_eq!(map.current_mapping_epoch(), e0);
    let mut segs = Vec::new();
    assert!(
        map.translate_range(GuestVAddr::new(0x1000), ByteLen::new(4), &mut segs)
            .is_err()
    );
    assert!(
        map.translate_range(high_v, ByteLen::new(4), &mut segs)
            .is_err()
    );
}

/// A page is protected for a reservation only while somebody here looks at it.
#[test]
fn an_exclusive_read_makes_no_reservation_when_the_generated_code_holds_them() {
    let host = HostMemory::new(
        small_config(4, 6, 32, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    host.register_writer(WriterId::CpuCore(0)).unwrap();
    let va = GuestVAddr::new(0xA0_0000);
    host.translator()
        .map_pages(va, GuestPAddr::new(0), 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    let mut cpu = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();
    cpu.write_u64(va, 5).unwrap();
    for (inline, reserved) in [(false, true), (true, false)] {
        host.set_fastmem_inline_exclusives(inline);
        assert_eq!(cpu.read_exclusive_u64(va), Ok(5));
        assert_eq!(
            host.exclusive_monitor().reservation_of(0).is_some(),
            reserved,
            "inline: {inline}"
        );
        cpu.clear_exclusive();
    }
}

/// 1.3.1b test 1: `exclusive_64b_granule_invalidation_across_all_writers`
#[expect(
    clippy::too_many_lines,
    reason = "Tests PhysicalExclusiveMonitor unit surface plus all 6 invalidating writer paths."
)]
#[test]
fn exclusive_64b_granule_invalidation_across_all_writers() {
    assert_eq!(EXCLUSIVE_GRANULE_BYTES, 64);
    let res = ExclusiveReservation::from_paddr(GuestPAddr::new(0x137));
    assert_eq!(res.granule(), 4);
    assert_eq!(res.base_paddr(), GuestPAddr::new(0x100));

    let mon = PhysicalExclusiveMonitor::new(2);
    assert_eq!(mon.processor_count(), 2);
    assert!(mon.try_lock_is_free());
    assert!(format!("{mon:?}").contains("PhysicalExclusiveMonitor"));
    assert!(!mon.mark_granule(2, GuestPAddr::new(0)));
    assert_eq!(mon.reservation_of(2), None);
    assert!(mon.mark_granule(0, GuestPAddr::new(0x80)));
    assert!(mon.mark_granule(1, GuestPAddr::new(0x88)));
    assert_eq!(
        mon.reservation_of(0),
        Some(ExclusiveReservation::from_paddr(GuestPAddr::new(0x80)))
    );
    assert!(mon.check_and_clear_on_commit(0, GuestPAddr::new(0x80), ByteLen::new(8)));
    assert_eq!(mon.reservation_of(0), None);
    assert_eq!(mon.reservation_of(1), None);
    assert!(!mon.check_and_clear_on_commit(0, GuestPAddr::new(0x80), ByteLen::new(8)));

    assert!(mon.mark_granule(0, GuestPAddr::new(0x40)));
    assert!(mon.mark_granule(1, GuestPAddr::new(0x40)));
    mon.clear_processor(0);
    assert_eq!(mon.reservation_of(0), None);
    assert!(mon.reservation_of(1).is_some());
    mon.clear_all();
    assert_eq!(mon.reservation_of(1), None);
    assert!(mon.mark_granule(0, GuestPAddr::new(0xC0)));
    assert!(mon.mark_granule(1, GuestPAddr::new(0x100)));
    mon.on_physical_write(GuestPAddr::new(0xC0), ByteLen::ZERO);
    assert!(mon.reservation_of(0).is_some());
    mon.on_physical_write(GuestPAddr::new(0xC0), ByteLen::new(1));
    assert_eq!(mon.reservation_of(0), None);
    assert!(mon.reservation_of(1).is_some());
    let probe_seg = [crate::GuestMappedSegment {
        paddr: GuestPAddr::new(0x100),
        len: ByteLen::new(4),
        perms: GuestPagePerms::READ_WRITE,
    }];
    let _: Result<(bool, Vec<PageIndex>), ()> =
        mon.commit_segments_with_lock(1, &probe_seg, || {
            assert!(!mon.try_lock_is_free());
            Ok(false)
        });
    assert!(mon.try_lock_is_free());

    let host = HostMemory::new(
        small_config(4, 6, 32, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let (w0, w1, hle) = (
        WriterId::CpuCore(0),
        WriterId::CpuCore(1),
        WriterId::HleService(0),
    );
    host.register_writer(w0).unwrap();
    host.register_writer(w1).unwrap();
    host.register_writer(hle).unwrap();

    let v0 = GuestVAddr::new(0xA0_0000);
    let v_alias = GuestVAddr::new(0xB0_0000);
    let p0 = GuestPAddr::new(0);
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.translator()
        .map_pages(v_alias, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();

    let mut cpu0 = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();
    let mut cpu1 = HostCpuMemoryAdapter::new(&host, 1, 1000, 19_200_000).unwrap();
    assert_eq!(cpu1.core_id(), 1);
    let mut hle_guard = host.open_producer_view(hle).unwrap();

    // Prove try_lock_exclusive_free() observes false while rank 3b lock is held.
    assert!(host.exclusive_monitor().mark_granule(0, p0));
    let host_probe_seg = [crate::GuestMappedSegment {
        paddr: p0,
        len: ByteLen::new(4),
        perms: GuestPagePerms::READ_WRITE,
    }];
    let _: Result<(bool, Vec<PageIndex>), ()> =
        host.exclusive_monitor()
            .commit_segments_with_lock(0, &host_probe_seg, || {
                assert!(!host.try_lock_exclusive_free());
                Ok(false)
            });
    assert!(host.try_lock_exclusive_free());

    let target = GuestVAddr::new(v0.get().saturating_add(8));
    let other_granule = GuestVAddr::new(v0.get().saturating_add(64));

    // Write in a different 64 B granule preserves Core 0's reservation.
    let val = cpu0.read_exclusive_u32(target).unwrap();
    assert_eq!(val, 0);
    cpu1.write_u32(other_granule, 0xDEAD_BEEF).unwrap();
    assert!(host.exclusive_monitor().reservation_of(0).is_some());

    // (a) Normal CPU write within same 64 B granule invalidates Core 0.
    cpu1.write_u8(GuestVAddr::new(v0.get().saturating_add(63)), 0x11)
        .unwrap();
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);
    assert_eq!(cpu0.write_exclusive_u32(target, 1, 0), Ok(false));

    // (b) HLE service write within same 64 B granule invalidates Core 0.
    let _ = cpu0.read_exclusive_u32(target).unwrap();
    hle_guard
        .write_bytes(
            GuestVAddr::new(v0.get().saturating_add(32)),
            hle,
            &[0x22; 4],
        )
        .unwrap();
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);

    // (c) kernel_zero_range and kernel_zero_physical_range invalidate Core 0.
    let _ = cpu0.read_exclusive_u32(target).unwrap();
    hle_guard
        .kernel_zero_range(
            GuestVAddr::new(v0.get().saturating_add(16)),
            ByteLen::new(16),
            hle,
            KernelZeroKind::HeapGrowthZero,
        )
        .unwrap();
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);

    let _ = cpu0.read_exclusive_u32(target).unwrap();
    host.kernel_zero_physical_range(p0, ByteLen::new(PAGE), hle, KernelZeroKind::HeapGrowthZero)
        .unwrap();
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);

    // (d) Physical alias write within same 64 B granule invalidates Core 0.
    let _ = cpu0.read_exclusive_u32(target).unwrap();
    cpu1.write_u32(GuestVAddr::new(v_alias.get().saturating_add(16)), 0x33)
        .unwrap();
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);

    // (e) commit_readback_landing invalidates overlapping granule and preserves non-overlapping.
    let owner = ProducerOwner::Buffer(make_buffer_handle(60));
    let _ = cpu0.read_exclusive_u32(target).unwrap();
    let ticket_other = host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner,
                GuestPAddr::new(64),
                ByteLen::new(64),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
            .unwrap();
            let epoch = l.current_content_epoch();
            build_readback_ticket(
                l,
                owner,
                &[ReadbackRange {
                    paddr: GuestPAddr::new(64),
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
                epoch,
            )
        })
        .unwrap()
        .unwrap();
    host.commit_readback_landing(&ticket_other, GpuFenceSeq::new(1), &[], &[0xAA; 64])
        .unwrap();
    assert!(host.exclusive_monitor().reservation_of(0).is_some());

    let ticket_same = host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner,
                p0,
                ByteLen::new(64),
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
            )
            .unwrap();
            let epoch = l.current_content_epoch();
            build_readback_ticket(
                l,
                owner,
                &[ReadbackRange {
                    paddr: p0,
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                }],
                WorkSeq::new(2),
                GpuFenceSeq::new(2),
                epoch,
            )
        })
        .unwrap()
        .unwrap();
    host.commit_readback_landing(&ticket_same, GpuFenceSeq::new(2), &[], &[0x00; 64])
        .unwrap();
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);

    // (f) STXR from Core 1 invalidates Core 0 in the same granule.
    let v_c0 = cpu0.read_exclusive_u64(target).unwrap();
    let v_c1 = cpu1.read_exclusive_u64(target).unwrap();
    assert_eq!(v_c0, 0);
    assert_eq!(v_c1, 0);
    assert_eq!(
        cpu1.write_exclusive_u64(target, 0xCAFE_BABE_1234_5678, 0),
        Ok(true)
    );
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);
    assert_eq!(cpu0.write_exclusive_u64(target, 99, 0), Ok(false));
    assert_eq!(cpu0.read_u64(target), Ok(0xCAFE_BABE_1234_5678));
}

/// 1.3.1b test 2: `stxr_failure_and_fault_mutate_zero_state`
#[expect(
    clippy::too_many_lines,
    reason = "Tests all u8..u128 read/write/exclusive widths, failed STXR zero-mutation, and faults."
)]
#[test]
fn stxr_failure_and_fault_mutate_zero_state() {
    let host = HostMemory::new(
        small_config(4, 4, 32, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let w0 = WriterId::CpuCore(0);
    host.register_writer(w0).unwrap();

    let writable_addr = GuestVAddr::new(0xC0_0000);
    let readonly_addr = GuestVAddr::new(0xC0_1000);
    let writable_phys = GuestPAddr::new(0);
    let readonly_phys = GuestPAddr::new(PAGE);
    host.translator()
        .map_pages(writable_addr, writable_phys, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.translator()
        .map_pages(readonly_addr, readonly_phys, 1, GuestPagePerms::READ_ONLY)
        .unwrap();

    let mut cpu = HostCpuMemoryAdapter::new(&host, 0, 500, 31_250_000).unwrap();
    assert_eq!(cpu.core_id(), 0);
    assert_eq!(cpu.guard().writer(), w0);
    assert_eq!(cpu.guard_mut().writer(), w0);
    assert!(format!("{cpu:?}").contains("HostCpuMemoryAdapter"));
    assert_eq!(cpu.ticks_remaining(), 500);
    cpu.add_ticks(120);
    assert_eq!(cpu.ticks_remaining(), 380);
    cpu.set_ticks_remaining(900);
    assert_eq!(cpu.ticks_remaining(), 900);
    assert_eq!(cpu.cntpct_el0(), 0);
    cpu.set_cntpct_el0(42_000);
    assert_eq!(cpu.cntpct_el0(), 42_000);
    assert_eq!(cpu.cntfrq_el0(), 31_250_000);
    assert_eq!(cpu.icache_invalidations(), 0);
    cpu.instruction_cache_op(InstructionCacheOp::InvalidateAllToPoU, writable_addr);
    assert_eq!(cpu.icache_invalidations(), 1);
    cpu.instruction_cache_op(InstructionCacheOp::InvalidateByVaToPoU, writable_addr);
    assert_eq!(cpu.icache_invalidations(), 2);

    // Invalid slice lengths/mismatches in write_exclusive_with_scratch fail closed.
    let mut scratch_segs = Vec::new();
    assert!(
        host.write_exclusive_with_scratch(0, w0, writable_addr, &[], &[], &mut scratch_segs)
            .is_err()
    );
    assert!(
        host.write_exclusive_with_scratch(
            0,
            w0,
            writable_addr,
            &[0_u8; 17],
            &[0_u8; 17],
            &mut scratch_segs
        )
        .is_err()
    );
    assert!(
        host.write_exclusive_with_scratch(
            0,
            w0,
            writable_addr,
            &[0_u8; 4],
            &[0_u8; 8],
            &mut scratch_segs
        )
        .is_err()
    );

    // Regular u8..u128 round-trips.
    cpu.write_u8(writable_addr, 0x12).unwrap();
    assert_eq!(cpu.read_u8(writable_addr), Ok(0x12));
    cpu.write_u16(writable_addr, 0x3456).unwrap();
    assert_eq!(cpu.read_u16(writable_addr), Ok(0x3456));
    cpu.write_u32(writable_addr, 0x789A_BCDE).unwrap();
    assert_eq!(cpu.read_u32(writable_addr), Ok(0x789A_BCDE));
    cpu.write_u64(writable_addr, 0x0123_4567_89AB_CDEF).unwrap();
    assert_eq!(cpu.read_u64(writable_addr), Ok(0x0123_4567_89AB_CDEF));
    let wide = 0x0102_0304_0506_0708_1112_1314_1516_1718_u128;
    cpu.write_u128(writable_addr, wide).unwrap();
    assert_eq!(cpu.read_u128(writable_addr), Ok(wide));

    // Exclusive u8..u128 success round-trips.
    assert_eq!(cpu.read_exclusive_u8(writable_addr), Ok(0x18));
    assert_eq!(cpu.write_exclusive_u8(writable_addr, 0xA5, 0x18), Ok(true));
    assert_eq!(cpu.read_u8(writable_addr), Ok(0xA5));

    let cur16 = cpu.read_exclusive_u16(writable_addr).unwrap();
    assert_eq!(
        cpu.write_exclusive_u16(writable_addr, 0xBEEF, cur16),
        Ok(true)
    );
    assert_eq!(cpu.read_u16(writable_addr), Ok(0xBEEF));

    let cur32 = cpu.read_exclusive_u32(writable_addr).unwrap();
    assert_eq!(
        cpu.write_exclusive_u32(writable_addr, 0x1122_3344, cur32),
        Ok(true)
    );
    assert_eq!(cpu.read_u32(writable_addr), Ok(0x1122_3344));

    let cur64 = cpu.read_exclusive_u64(writable_addr).unwrap();
    assert_eq!(
        cpu.write_exclusive_u64(writable_addr, 0x5566_7788_99AA_BBCC, cur64),
        Ok(true)
    );
    assert_eq!(cpu.read_u64(writable_addr), Ok(0x5566_7788_99AA_BBCC));

    let cur128 = cpu.read_exclusive_u128(writable_addr).unwrap();
    let next128 = 0xDEAD_BEEF_CAFE_BABE_1234_5678_9ABC_DEF0_u128;
    assert_eq!(
        cpu.write_exclusive_u128(writable_addr, next128, cur128),
        Ok(true)
    );
    assert_eq!(cpu.read_u128(writable_addr), Ok(next128));
    let _ = drain_entries(&host);

    // Divergent expected -> Ok(false) with 0 RAM, 0 ContentEpoch, 0 WriteLogEntry.
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    let ram_before = read_phys_vec(host.device_memory(), writable_phys, 16);
    assert_eq!(
        cpu.read_exclusive_u64(writable_addr),
        Ok(0x1234_5678_9ABC_DEF0)
    );
    assert_eq!(cpu.write_exclusive_u64(writable_addr, 0, 0xFFFF), Ok(false));
    assert_eq!(
        read_phys_vec(host.device_memory(), writable_phys, 16),
        ram_before
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);
    // Failed STXR also cleared local reservation.
    assert_eq!(
        cpu.write_exclusive_u64(writable_addr, 0, 0x1234_5678_9ABC_DEF0),
        Ok(false)
    );

    // Lost reservation via clear_exclusive -> Ok(false) with 0 mutations.
    let _ = cpu.read_exclusive_u32(writable_addr).unwrap();
    cpu.clear_exclusive();
    assert_eq!(
        cpu.write_exclusive_u32(writable_addr, 0, 0x9ABC_DEF0),
        Ok(false)
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), writable_phys, 16),
        ram_before
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);

    // Faulting STXR on RO and unmapped -> Err(CpuMemoryFault) with 0 mutations.
    assert_eq!(
        cpu.write_exclusive_u32(readonly_addr, 1, 0),
        Err(CpuMemoryFault {
            addr: readonly_addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    );
    let unmapped = GuestVAddr::new(0xDEAD_0000);
    assert_eq!(
        cpu.write_exclusive_u32(unmapped, 1, 0),
        Err(CpuMemoryFault {
            addr: unmapped,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::Unmapped,
        })
    );
    assert_eq!(
        cpu.write_exclusive_u32(GuestVAddr::new(u64::MAX - 3), 1, 0),
        Err(CpuMemoryFault {
            addr: GuestVAddr::new(u64::MAX - 3),
            size: ByteLen::new(4),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::Unmapped,
        })
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);
}

/// 1.3.1b test 3: `b3_exclusive_land_first_no_deadlock`
#[test]
fn b3_exclusive_land_first_no_deadlock() {
    let v0 = GuestVAddr::new(0xD0_0000);
    let p0 = GuestPAddr::new(0);
    let p1 = GuestPAddr::new(PAGE);
    let owner = ProducerOwner::Buffer(make_buffer_handle(70));
    let w0 = WriterId::CpuCore(0);

    let gate_free = Arc::new(AtomicBool::new(false));
    let mon_free = Arc::new(AtomicBool::new(false));
    let host_slot: HookHostSlot = Arc::new(Mutex::new(None));

    let gate_free_cb = Arc::clone(&gate_free);
    let mon_free_cb = Arc::clone(&mon_free);
    let host_slot_cb = Arc::clone(&host_slot);
    let lander = HookLander::new(move |req| {
        let host = host_slot_cb.lock().unwrap().clone().unwrap();
        gate_free_cb.store(host.try_lock_gate_free(), Ordering::SeqCst);
        mon_free_cb.store(host.try_lock_exclusive_free(), Ordering::SeqCst);

        // Concurrent thread calls clear_exclusive + commit_readback_landing while LDXR waits.
        let host_bg = Arc::clone(&host);
        thread::spawn(move || {
            host_bg.exclusive_monitor().clear_processor(1);
            let ticket = host_bg
                .with_ledger_mut(|l| {
                    let epoch = l.current_content_epoch();
                    build_readback_ticket(
                        l,
                        owner,
                        &[ReadbackRange {
                            paddr: GuestPAddr::new(req.page.get().saturating_mul(PAGE)),
                            len: ByteLen::new(64),
                            staging_offset: ByteLen::ZERO,
                        }],
                        req.work_seq,
                        req.fence_seq,
                        epoch,
                    )
                })
                .unwrap()
                .unwrap();
            let staging = [0x77_u8; 64];
            host_bg
                .commit_readback_landing(&ticket, req.fence_seq, &[], &staging)
                .unwrap();
        })
        .join()
        .unwrap();
        Ok(LandOutcome::Landed)
    });

    let host =
        Arc::new(HostMemory::new(small_config(4, 4, 16, 4), FlatGuestMap::new(), lander).unwrap());
    *host_slot.lock().unwrap() = Some(Arc::clone(&host));
    host.register_writer(w0).unwrap();
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();

    // (a) LDXR on GPU-produced page resolves land-first outside both locks without deadlock.
    host.with_ledger_mut(|l| {
        l.mark_gpu_producer(
            owner,
            p0,
            ByteLen::new(64),
            WorkSeq::new(1),
            GpuFenceSeq::new(1),
        )
    })
    .unwrap()
    .unwrap();
    let mut cpu0 = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();
    let loaded = cpu0.read_exclusive_u64(v0).unwrap();
    assert_eq!(loaded, 0x7777_7777_7777_7777);
    assert!(gate_free.load(Ordering::SeqCst));
    assert!(mon_free.load(Ordering::SeqCst));
    assert!(host.exclusive_monitor().reservation_of(0).is_some());

    // (b) STXR on GPU-produced page: readback landing during wait invalidates reservation -> Ok(false).
    host.with_ledger_mut(|l| {
        l.mark_gpu_producer(
            owner,
            p0,
            ByteLen::new(64),
            WorkSeq::new(2),
            GpuFenceSeq::new(2),
        )
    })
    .unwrap()
    .unwrap();
    gate_free.store(false, Ordering::SeqCst);
    mon_free.store(false, Ordering::SeqCst);
    assert_eq!(cpu0.write_exclusive_u64(v0, 0x9999, loaded), Ok(false));
    assert!(gate_free.load(Ordering::SeqCst));
    assert!(mon_free.load(Ordering::SeqCst));
    assert_eq!(read_phys_vec(host.device_memory(), p0, 8), vec![0x77; 8]);

    // (c) Mid-wait remap to p1 invalidates STXR on re-entry -> Ok(false), 0 bytes written to p1.
    let loaded2 = cpu0.read_exclusive_u64(v0).unwrap();
    host.with_ledger_mut(|l| {
        l.mark_gpu_producer(
            owner,
            p0,
            ByteLen::new(64),
            WorkSeq::new(3),
            GpuFenceSeq::new(3),
        )
    })
    .unwrap()
    .unwrap();
    {
        let host_cb = Arc::clone(&host);
        *host.lander().on_land.lock().unwrap() = Box::new(move |_req| {
            let _ = host_cb
                .translator()
                .map_pages(v0, p1, 1, GuestPagePerms::READ_WRITE);
            Ok(LandOutcome::Landed)
        });
    }
    assert_eq!(cpu0.write_exclusive_u64(v0, 0x1234, loaded2), Ok(false));
    assert_eq!(read_phys_vec(host.device_memory(), p1, 8), vec![0_u8; 8]);
}

/// 1.3.1b test 4: `cpu_adapter_dc_zva_and_read_code`
#[test]
fn cpu_adapter_dc_zva_and_read_code() {
    let host = HostMemory::new(
        small_config(4, 4, 16, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let (w0, w1) = (WriterId::CpuCore(0), WriterId::CpuCore(1));
    host.register_writer(w0).unwrap();
    host.register_writer(w1).unwrap();

    let data_addr = GuestVAddr::new(0xE0_0000);
    let readonly_addr = GuestVAddr::new(0xE0_1000);
    let code_addr = GuestVAddr::new(0xE0_2000);
    let (data_phys, readonly_phys, code_phys) = (
        GuestPAddr::new(0),
        GuestPAddr::new(PAGE),
        GuestPAddr::new(PAGE.saturating_mul(2)),
    );
    host.translator()
        .map_pages(data_addr, data_phys, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.translator()
        .map_pages(readonly_addr, readonly_phys, 1, GuestPagePerms::READ_ONLY)
        .unwrap();
    host.translator()
        .map_pages(code_addr, code_phys, 1, GuestPagePerms::READ_EXECUTE)
        .unwrap();

    host.device_memory()
        .write_physical(data_phys, &[0xCC; 128])
        .unwrap();
    host.device_memory()
        .write_physical(readonly_phys, &[0xDD; 64])
        .unwrap();
    host.device_memory()
        .write_physical(code_phys, &0xD503_201F_u32.to_le_bytes())
        .unwrap();

    let mut cpu0 = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();
    let mut cpu1 = HostCpuMemoryAdapter::new(&host, 1, 1000, 19_200_000).unwrap();

    // Non-ZVA data cache op is a safe no-op.
    assert_eq!(
        cpu0.data_cache_op(DataCacheOp::CleanByVaToPoC, data_addr),
        Ok(())
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), data_phys, 64),
        vec![0xCC; 64]
    );

    // DC ZVA aligns down to 64 B (`addr & !63`), zeroes 64 B, preserves next 64 B, and invalidates reservations.
    let _ = cpu1.read_exclusive_u32(data_addr).unwrap();
    assert!(host.exclusive_monitor().reservation_of(1).is_some());
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    assert_eq!(
        cpu0.data_cache_op(
            DataCacheOp::ZeroByVa,
            GuestVAddr::new(data_addr.get().saturating_add(37))
        ),
        Ok(())
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), data_phys, 64),
        vec![0_u8; 64]
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), GuestPAddr::new(64), 64),
        vec![0xCC; 64]
    );
    assert_eq!(host.exclusive_monitor().reservation_of(1), None);
    assert!(
        host.with_ledger_mut(|l| l.current_content_epoch())
            .unwrap()
            .get()
            > epoch_before.get()
    );
    assert_eq!(drain_entries(&host).len(), 1);

    // DC ZVA on RO page fails closed without mutating RAM.
    let epoch_ro = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    assert_eq!(
        cpu0.data_cache_op(
            DataCacheOp::ZeroByVa,
            GuestVAddr::new(readonly_addr.get().saturating_add(19))
        ),
        Err(CpuMemoryFault {
            addr: readonly_addr,
            size: ByteLen::new(64),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::PermissionDenied,
        })
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), readonly_phys, 64),
        vec![0xDD; 64]
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_ro
    );
    assert_eq!(drain_entries(&host).len(), 0);

    // read_code requires Execute permission.
    assert_eq!(cpu0.read_code(code_addr), Ok(0xD503_201F));
    assert_eq!(
        cpu0.read_code(data_addr),
        Err(CpuMemoryFault {
            addr: data_addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Execute,
            kind: MemoryFaultKind::PermissionDenied,
        })
    );
    assert_eq!(
        cpu0.read_code(readonly_addr),
        Err(CpuMemoryFault {
            addr: readonly_addr,
            size: ByteLen::new(4),
            access: MemoryAccessKind::Execute,
            kind: MemoryFaultKind::PermissionDenied,
        })
    );
    assert_eq!(
        cpu0.read_code(GuestVAddr::new(0xF0_0000)),
        Err(CpuMemoryFault {
            addr: GuestVAddr::new(0xF0_0000),
            size: ByteLen::new(4),
            access: MemoryAccessKind::Execute,
            kind: MemoryFaultKind::Unmapped,
        })
    );
}

/// `[B2]` Exclusive ops across sixteen bytes fault with `Alignment` without mutating state or
/// reservations, while ordinary accesses there remain valid and invalidate both crossed granules.
#[expect(
    clippy::too_many_lines,
    reason = "Covers all exclusive widths, invalid widths, reservation preservation, and ordinary cross-granule invalidation."
)]
#[test]
fn b2_exclusive_across_sixteen_bytes_faults_and_ordinary_preserved() {
    let host = HostMemory::new(
        small_config(4, 4, 32, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let (w0, w1) = (WriterId::CpuCore(0), WriterId::CpuCore(1));
    host.register_writer(w0).unwrap();
    host.register_writer(w1).unwrap();

    let v_base = GuestVAddr::new(0x1000);
    let p_base = GuestPAddr::new(0x1000);
    host.translator()
        .map_pages(v_base, p_base, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    host.device_memory()
        .write_physical(p_base, &[0xA5_u8; 128])
        .unwrap();

    let mut cpu0 = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();
    let mut cpu1 = HostCpuMemoryAdapter::new(&host, 1, 1000, 19_200_000).unwrap();

    // Invalid exclusive widths fail closed with CoherenceFaultKind::Other before admission/monitor.
    let mut scratch_segs = Vec::new();
    let mut buf0 = [0_u8; 0];
    let mut buf3 = [0_u8; 3];
    let mut buf17 = [0_u8; 17];
    assert_eq!(
        host.read_exclusive_with_scratch(0, v_base, &mut buf0, &mut scratch_segs),
        Err(GuestAccessError::CoherenceFault {
            addr: v_base,
            len: ByteLen::ZERO,
            kind: CoherenceFaultKind::Other,
        })
    );
    assert_eq!(
        host.read_exclusive_with_scratch(0, v_base, &mut buf3, &mut scratch_segs),
        Err(GuestAccessError::CoherenceFault {
            addr: v_base,
            len: ByteLen::new(3),
            kind: CoherenceFaultKind::Other,
        })
    );
    assert_eq!(
        host.read_exclusive_with_scratch(0, v_base, &mut buf17, &mut scratch_segs),
        Err(GuestAccessError::CoherenceFault {
            addr: v_base,
            len: ByteLen::new(17),
            kind: CoherenceFaultKind::Other,
        })
    );
    assert_eq!(
        host.write_exclusive_with_scratch(0, w0, v_base, &[0_u8; 3], &[0_u8; 3], &mut scratch_segs),
        Err(GuestAccessError::CoherenceFault {
            addr: v_base,
            len: ByteLen::new(3),
            kind: CoherenceFaultKind::Other,
        })
    );

    // read_exclusive_u16/u32/u64/u128 across 16 bytes (0x103C also crosses a 64B granule)
    // fault with Alignment and never arm a reservation.
    let cross_64 = GuestVAddr::new(0x103C);
    assert_eq!(
        cpu0.read_exclusive_u16(GuestVAddr::new(0x100F)),
        Err(CpuMemoryFault {
            addr: GuestVAddr::new(0x100F),
            size: ByteLen::new(2),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(
        cpu0.read_exclusive_u16(GuestVAddr::new(0x103F)),
        Err(CpuMemoryFault {
            addr: GuestVAddr::new(0x103F),
            size: ByteLen::new(2),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(
        cpu0.read_exclusive_u32(GuestVAddr::new(0x100E)),
        Err(CpuMemoryFault {
            addr: GuestVAddr::new(0x100E),
            size: ByteLen::new(4),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(
        cpu0.read_exclusive_u64(cross_64),
        Err(CpuMemoryFault {
            addr: cross_64,
            size: ByteLen::new(8),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(
        cpu0.read_exclusive_u128(cross_64),
        Err(CpuMemoryFault {
            addr: cross_64,
            size: ByteLen::new(16),
            access: MemoryAccessKind::Read,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);

    // 1-byte exclusive on odd address remains valid.
    assert_eq!(cpu0.read_exclusive_u8(GuestVAddr::new(0x103D)), Ok(0xA5));
    assert_eq!(
        cpu0.write_exclusive_u8(GuestVAddr::new(0x103D), 0x5A, 0xA5),
        Ok(true)
    );
    let _ = drain_entries(&host);

    // Arm a valid reservation on CPU0 at 0x1000, then issue write_exclusive_u16/u32/u64/u128 across 16 bytes.
    let expected_0 = cpu0.read_exclusive_u64(v_base).unwrap();
    let expected_res = Some(ExclusiveReservation::from_paddr(p_base));
    assert_eq!(host.exclusive_monitor().reservation_of(0), expected_res);
    let ram_before = read_phys_vec(host.device_memory(), p_base, 128);
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();

    assert_eq!(
        cpu0.write_exclusive_u16(GuestVAddr::new(0x100F), 0x1234, 0xA5A5),
        Err(CpuMemoryFault {
            addr: GuestVAddr::new(0x100F),
            size: ByteLen::new(2),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(
        cpu0.write_exclusive_u32(GuestVAddr::new(0x100E), 0x1234_5678, 0xA5A5_A5A5),
        Err(CpuMemoryFault {
            addr: GuestVAddr::new(0x100E),
            size: ByteLen::new(4),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(
        cpu0.write_exclusive_u64(cross_64, 0xDEAD_BEEF_CAFE_BABE, 0),
        Err(CpuMemoryFault {
            addr: cross_64,
            size: ByteLen::new(8),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::Alignment,
        })
    );
    assert_eq!(
        cpu0.write_exclusive_u128(cross_64, 0x1234, 0),
        Err(CpuMemoryFault {
            addr: cross_64,
            size: ByteLen::new(16),
            access: MemoryAccessKind::Write,
            kind: MemoryFaultKind::Alignment,
        })
    );

    // Zero RAM, WriteLog, ContentEpoch, or prior valid reservation mutation.
    assert_eq!(read_phys_vec(host.device_memory(), p_base, 128), ram_before);
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);
    assert_eq!(host.exclusive_monitor().reservation_of(0), expected_res);
    // The preserved reservation still succeeds on a subsequent aligned STXR.
    assert_eq!(
        cpu0.write_exclusive_u64(v_base, 0x1111_2222_3333_4444, expected_0),
        Ok(true)
    );
    let _ = drain_entries(&host);

    // Ordinary unaligned read_u64/write_u64 at 0x103C still works and invalidates both 0x1000 and 0x1040 granules.
    let v_next_granule = GuestVAddr::new(0x1040);
    let _ = cpu0.read_exclusive_u64(v_base).unwrap();
    let _ = cpu1.read_exclusive_u64(v_next_granule).unwrap();
    assert_eq!(
        host.exclusive_monitor().reservation_of(0),
        Some(ExclusiveReservation::from_paddr(GuestPAddr::new(0x1000)))
    );
    assert_eq!(
        host.exclusive_monitor().reservation_of(1),
        Some(ExclusiveReservation::from_paddr(GuestPAddr::new(0x1040)))
    );

    let cross_val = 0x0123_4567_89AB_CDEF_u64;
    assert_eq!(cpu0.write_u64(cross_64, cross_val), Ok(()));
    assert_eq!(cpu0.read_u64(cross_64), Ok(cross_val));
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);
    assert_eq!(host.exclusive_monitor().reservation_of(1), None);

    // Other ordinary unaligned widths remain preserved as well.
    assert_eq!(cpu0.write_u16(GuestVAddr::new(0x103F), 0xBEEF), Ok(()));
    assert_eq!(cpu0.read_u16(GuestVAddr::new(0x103F)), Ok(0xBEEF));
    assert_eq!(cpu0.write_u32(GuestVAddr::new(0x103E), 0xCAFE_BABE), Ok(()));
    assert_eq!(cpu0.read_u32(GuestVAddr::new(0x103E)), Ok(0xCAFE_BABE));
    let wide = 0x0102_0304_0506_0708_090A_0B0C_0D0E_0F10_u128;
    assert_eq!(cpu0.write_u128(cross_64, wide), Ok(()));
    assert_eq!(cpu0.read_u128(cross_64), Ok(wide));
}

/// Atomics of the guest work wherever their bytes are in one aligned block of 16, for all cores at
/// once and without touching what is around them.
#[test]
fn exclusives_need_no_alignment_within_sixteen_bytes() {
    const EACH: u16 = 20_000;
    let host = HostMemory::new(
        small_config(4, 4, 32, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let base = 0x1000_u64;
    let paddr = GuestPAddr::new(base);
    host.translator()
        .map_pages(GuestVAddr::new(base), paddr, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    for core in [0, 1] {
        host.register_writer(WriterId::CpuCore(core)).unwrap();
    }
    host.set_write_log_discard(true);
    for inline in [false, true] {
        host.set_fastmem_inline_exclusives(inline);
        host.device_memory()
            .write_physical(paddr, &[0; 32])
            .unwrap();
        // u16 at 1, u32 at 5 and u64 at 23, which every core counts up.
        std::thread::scope(|scope| {
            for core in [0_u8, 1] {
                let host = &host;
                scope.spawn(move || {
                    let mut cpu = HostCpuMemoryAdapter::new(host, core, 1000, 19_200_000).unwrap();
                    let at = |offset: u64| GuestVAddr::new(base + offset);
                    for _ in 0..EACH {
                        loop {
                            let old = cpu.read_exclusive_u16(at(1)).unwrap();
                            if (cpu.write_exclusive_u16(at(1), old.wrapping_add(1), old)).unwrap() {
                                break;
                            }
                        }
                        loop {
                            let old = cpu.read_exclusive_u32(at(5)).unwrap();
                            if (cpu.write_exclusive_u32(at(5), old + 0x1_0001, old)).unwrap() {
                                break;
                            }
                        }
                        loop {
                            let old = cpu.read_exclusive_u64(at(23)).unwrap();
                            if (cpu.write_exclusive_u64(at(23), old + 0x1_0000_0001, old)).unwrap()
                            {
                                break;
                            }
                        }
                    }
                });
            }
        });
        let count = 2 * EACH;
        let mut expected = [0_u8; 32];
        expected[1..3].copy_from_slice(&count.to_le_bytes());
        expected[5..9].copy_from_slice(&(u32::from(count) * 0x1_0001).to_le_bytes());
        expected[23..31].copy_from_slice(&(u64::from(count) * 0x1_0000_0001).to_le_bytes());
        assert_eq!(
            read_phys_vec(host.device_memory(), paddr, 32),
            expected,
            "inline {inline}"
        );
    }
}

/// `[D6]` `PhysicalExclusiveMonitor::poison_errors()` starts at 0 and increments on every poisoned lock.
#[test]
fn d6_exclusive_monitor_poison_errors_counter() {
    let monitor = PhysicalExclusiveMonitor::new(4);
    assert_eq!(monitor.poison_errors(), 0);

    let paddr = GuestPAddr::new(0x1000);
    assert!(monitor.mark_granule(0, paddr));
    let seg = crate::GuestMappedSegment {
        paddr,
        len: ByteLen::new(8),
        perms: GuestPagePerms::READ_WRITE,
    };

    let poisoned = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = monitor.commit_segments_with_lock(0, &[seg], || -> Result<bool, ()> {
            panic!("intentional poison for [D6] test");
        });
    }));
    assert!(poisoned.is_err());
    assert_eq!(monitor.poison_errors(), 0);

    assert_eq!(monitor.reservation_of(0), None);
    assert_eq!(monitor.poison_errors(), 1);

    assert!(!monitor.mark_granule(0, paddr));
    assert_eq!(monitor.poison_errors(), 2);

    assert!(!monitor.check_and_clear_on_commit(0, paddr, ByteLen::new(8)));
    assert_eq!(monitor.poison_errors(), 3);

    assert_eq!(
        monitor.commit_segments_with_lock(0, &[seg], || Ok::<bool, ()>(true)),
        Ok((false, Vec::new()))
    );
    assert_eq!(monitor.poison_errors(), 4);

    monitor.clear_processor(0);
    assert_eq!(monitor.poison_errors(), 5);

    monitor.clear_all();
    assert_eq!(monitor.poison_errors(), 6);

    monitor.invalidate_physical_range(paddr, ByteLen::new(8));
    assert_eq!(monitor.poison_errors(), 7);

    assert!(!monitor.try_lock_is_free());
    assert_eq!(monitor.poison_errors(), 8);
}

/// `[B5]` `read_code` rejects misaligned instruction addresses with `MemoryFaultKind::Alignment`.
#[test]
fn b5_read_code_rejects_misaligned_address() {
    let host = HostMemory::new(
        small_config(2, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let w0 = WriterId::CpuCore(0);
    host.register_writer(w0).unwrap();

    let code_v = GuestVAddr::new(0x1000);
    let code_p = GuestPAddr::new(0);
    host.translator()
        .map_pages(code_v, code_p, 1, GuestPagePerms::READ_EXECUTE)
        .unwrap();
    host.device_memory()
        .write_physical(GuestPAddr::new(0x10), &0xD503_201F_u32.to_le_bytes())
        .unwrap();

    let mut cpu = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();
    assert_eq!(cpu.read_code(GuestVAddr::new(0x1010)), Ok(0xD503_201F));

    for unaligned in [0x1011_u64, 0x1012, 0x1013] {
        let addr = GuestVAddr::new(unaligned);
        assert_eq!(
            cpu.read_code(addr),
            Err(CpuMemoryFault {
                addr,
                size: ByteLen::new(4),
                access: MemoryAccessKind::Execute,
                kind: MemoryFaultKind::Alignment,
            })
        );
    }

    let mut raw_buf = [0_u8; 4];
    let mut segs = Vec::new();
    assert_eq!(
        host.read_code_with_scratch(GuestVAddr::new(0x1011), &mut raw_buf, &mut segs),
        Err(GuestAccessError::Alignment {
            addr: GuestVAddr::new(0x1011),
            required_align: 4,
        })
    );
}

/// `[B7]` `unregister_writer` never drops pending `CpuWriteLog` entries; succeeds only after drain.
#[test]
fn b7_unregister_writer_rejects_pending_write_log_until_drained() {
    let host = HostMemory::new(
        small_config(2, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let cpu0 = WriterId::CpuCore(0);
    host.register_writer(cpu0).unwrap();

    let v0 = GuestVAddr::new(0x2000);
    let p0 = GuestPAddr::new(0);
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();

    {
        let mut view = host.open_producer_view(cpu0).unwrap();
        view.write_bytes(v0, cpu0, &[1, 2, 3, 4]).unwrap();
    }

    let err = host.unregister_writer(cpu0).unwrap_err();
    assert_eq!(
        err,
        HostMemoryError::WriterHasPendingWrites {
            writer: cpu0,
            pending_entries: 1,
        }
    );
    assert!(err.to_string().contains("pending"));

    // Writer remains registered and scratch remains reusable while pending entries exist.
    {
        let mut view = host.open_producer_view(cpu0).unwrap();
        let mut buf = [0_u8; 4];
        view.read_bytes(v0, &mut buf).unwrap();
        assert_eq!(buf, [1, 2, 3, 4]);
    }

    let drained_first = drain_entries(&host);
    assert_eq!(drained_first.len(), 1);
    assert_eq!(drained_first.first().map(|e| e.writer), Some(cpu0));
    assert_eq!(drain_entries(&host).len(), 0);

    assert_eq!(host.unregister_writer(cpu0), Ok(()));
    assert_eq!(
        host.open_producer_view(cpu0).unwrap_err(),
        HostMemoryError::WriterNotRegistered(cpu0)
    );
}

/// `[B8]` `apply_mapping_change` two-phase prepare/commit leaves zero partial mutations on error
/// and commits `PageLedger` + translator coherently on success.
#[test]
fn b8_apply_mapping_change_two_phase_atomic_prepare_commit() {
    assert!(has_mapping_epoch_headroom(MappingEpoch::new(
        u64::MAX.saturating_sub(1)
    )));
    assert!(!has_mapping_epoch_headroom(MappingEpoch::new(u64::MAX)));

    let host = HostMemory::new(
        small_config(4, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let p0 = GuestPAddr::new(0);
    let p1 = GuestPAddr::new(PAGE);
    let v0 = GuestVAddr::new(0x1000);
    let v1 = GuestVAddr::new(0x2000);

    let epoch_before = host.translator().current_mapping_epoch();
    let fail_res = host.apply_mapping_change(
        &[(p0, ByteLen::new(PAGE))],
        MappingEpoch::new(2),
        |t| -> Result<PreparedFlatMap<'_>, HostMemoryError> {
            t.prepare_map_pages(GuestVAddr::new(0x1001), p0, 1, GuestPagePerms::READ_WRITE)
        },
        |_, prepared| {
            let _ = prepared.commit();
        },
    );
    assert_eq!(
        fail_res,
        Err(HostMemoryError::MisalignedPhysicalRange {
            paddr: p0,
            len: ByteLen::new(PAGE),
        })
    );
    assert_eq!(host.translator().current_mapping_epoch(), epoch_before);
    let snap_after_fail = host
        .with_ledger_mut(|l| l.page_snapshot(PageIndex::new(0)).unwrap())
        .unwrap();
    assert_eq!(snap_after_fail.mapping_epoch, MappingEpoch::ZERO);
    let mut segs = Vec::new();
    assert!(
        host.translator()
            .translate_range(v0, ByteLen::new(4), &mut segs)
            .is_err()
    );

    // Valid two-phase map of 2 contiguous pages commits both PageLedger and FlatGuestMap with
    // matching MappingEpoch (0 -> 1, #14).
    let map_epoch = MappingEpoch::new(1);
    host.apply_mapping_change(
        &[(p0, ByteLen::new(PAGE.saturating_mul(2)))],
        map_epoch,
        |t| t.prepare_map_pages(v0, p0, 2, GuestPagePerms::READ_WRITE),
        |_, prepared| assert_eq!(prepared.commit(), map_epoch),
    )
    .unwrap();
    let (e0, e1) = host
        .with_ledger_mut(|l| {
            (
                l.page_snapshot(PageIndex::new(0)).unwrap().mapping_epoch,
                l.page_snapshot(PageIndex::new(1)).unwrap().mapping_epoch,
            )
        })
        .unwrap();
    assert_eq!((e0, e1), (map_epoch, map_epoch));
    assert_eq!(host.translator().current_mapping_epoch(), map_epoch);
    let tr_epoch = host
        .translator()
        .translate_range(v0, ByteLen::new(PAGE.saturating_mul(2)), &mut segs)
        .unwrap();
    assert_eq!(tr_epoch, map_epoch);
    assert_eq!(segs.len(), 1);
    assert_eq!(segs.first().map(|s| s.paddr), Some(p0));
    host.translator()
        .translate_range(v1, ByteLen::new(4), &mut segs)
        .unwrap();
    assert_eq!(segs.first().map(|s| s.paddr), Some(p1));

    // Valid two-phase unmap commits both PageLedger and FlatGuestMap coherently (1 -> 2, #14).
    let unmap_epoch = MappingEpoch::new(2);
    host.apply_mapping_change(
        &[(p0, ByteLen::new(PAGE.saturating_mul(2)))],
        unmap_epoch,
        |t| -> Result<PreparedFlatUnmap<'_>, HostMemoryError> { t.prepare_unmap_pages(v0, 2) },
        |_, prepared| assert_eq!(prepared.commit(), unmap_epoch),
    )
    .unwrap();
    let (u0, u1) = host
        .with_ledger_mut(|l| {
            (
                l.page_snapshot(PageIndex::new(0)).unwrap().mapping_epoch,
                l.page_snapshot(PageIndex::new(1)).unwrap().mapping_epoch,
            )
        })
        .unwrap();
    assert_eq!((u0, u1), (unmap_epoch, unmap_epoch));
    assert_eq!(host.translator().current_mapping_epoch(), unmap_epoch);
    assert!(
        host.translator()
            .translate_range(v0, ByteLen::new(4), &mut segs)
            .is_err()
    );
    assert!(
        host.translator()
            .translate_range(v1, ByteLen::new(4), &mut segs)
            .is_err()
    );
}

/// `[D]` `FlatGuestMap::unmap_pages` rejects overflow before mutating the map or epoch.
#[test]
fn d_flat_guest_map_unmap_pages_overflow_is_atomic() {
    let map = FlatGuestMap::new();
    let high_v = GuestVAddr::new(u64::MAX.saturating_sub(4095));
    let p0 = GuestPAddr::new(0);
    map.map_pages(high_v, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    let epoch_before = map.current_mapping_epoch();

    assert_eq!(
        map.map_pages(GuestVAddr::new(0x1000), p0, 0, GuestPagePerms::READ_WRITE),
        Err(HostMemoryError::EmptyPhysicalRange)
    );
    assert_eq!(
        map.unmap_pages(high_v, 0),
        Err(HostMemoryError::EmptyPhysicalRange)
    );
    assert_eq!(
        map.unmap_pages(GuestVAddr::new(0x1001), 1),
        Err(HostMemoryError::MisalignedPhysicalRange {
            paddr: GuestPAddr::new(0x1001),
            len: ByteLen::new(PAGE),
        })
    );
    assert!(matches!(
        map.unmap_pages(GuestVAddr::new(0x1000), u64::MAX),
        Err(HostMemoryError::PhysicalRangeOverflow { .. })
    ));
    assert!(matches!(
        map.unmap_pages(high_v, 2),
        Err(HostMemoryError::PhysicalRangeOverflow { .. })
    ));

    // Initial high_v mapping and MappingEpoch are completely untouched.
    assert_eq!(map.current_mapping_epoch(), epoch_before);
    let mut segs = Vec::new();
    map.translate_range(high_v, ByteLen::new(4), &mut segs)
        .unwrap();
    assert_eq!(segs.len(), 1);
    assert_eq!(segs.first().map(|s| s.paddr), Some(p0));
}

fn assert_send_sync_debug_static<T: Send + Sync + std::fmt::Debug + 'static>() {}

/// `1.3.1c`: OS page size and allocation granularity probing + pure `os_vm` validators.
#[test]
fn os_vm_probing_and_pure_validators() {
    let page_size = probe_host_page_size().unwrap();
    assert!(page_size.get() >= GUEST_PAGE_SIZE);
    assert!(page_size.get().is_power_of_two());

    let gran = probe_allocation_granularity().unwrap();
    assert!(gran >= page_size.get());
    assert!(gran.is_power_of_two());

    // VmProtect predicates and lattice.
    assert!(!VmProtect::NoAccess.is_readable());
    assert!(!VmProtect::NoAccess.is_writable());
    assert!(VmProtect::ReadOnly.is_readable());
    assert!(!VmProtect::ReadOnly.is_writable());
    assert!(VmProtect::ReadWrite.is_readable());
    assert!(VmProtect::ReadWrite.is_writable());

    assert_eq!(
        VmProtect::NoAccess.most_restrictive(VmProtect::ReadWrite),
        VmProtect::NoAccess
    );
    assert_eq!(
        VmProtect::ReadWrite.most_restrictive(VmProtect::NoAccess),
        VmProtect::NoAccess
    );
    assert_eq!(
        VmProtect::ReadOnly.most_restrictive(VmProtect::ReadWrite),
        VmProtect::ReadOnly
    );
    assert_eq!(
        VmProtect::ReadWrite.most_restrictive(VmProtect::ReadOnly),
        VmProtect::ReadOnly
    );
    assert_eq!(
        VmProtect::ReadWrite.most_restrictive(VmProtect::ReadWrite),
        VmProtect::ReadWrite
    );

    assert_eq!(
        VmProtect::from_guest_perms(GuestPagePerms::NONE),
        VmProtect::NoAccess
    );
    assert_eq!(
        VmProtect::from_guest_perms(GuestPagePerms {
            read: false,
            write: true,
            execute: false,
        }),
        VmProtect::NoAccess
    );
    assert_eq!(
        VmProtect::from_guest_perms(GuestPagePerms::READ_ONLY),
        VmProtect::ReadOnly
    );
    assert_eq!(
        VmProtect::from_guest_perms(GuestPagePerms::READ_EXECUTE),
        VmProtect::ReadOnly
    );
    assert_eq!(
        VmProtect::from_guest_perms(GuestPagePerms::READ_WRITE),
        VmProtect::ReadWrite
    );

    // Address space bit width validation.
}

/// `1.3.1c`: pure `os_vm` bit-width, page-size, and allocation granularity validators.
#[test]
fn os_vm_bit_width_and_page_validators() {
    assert_eq!(
        validate_address_space_bits(MIN_ADDRESS_SPACE_BITS.saturating_sub(1)),
        Err(OsVmError::InvalidAddressSpaceBits { bits: 11 })
    );
    assert_eq!(
        validate_address_space_bits(MIN_ADDRESS_SPACE_BITS),
        Ok(4096)
    );
    assert_eq!(validate_address_space_bits(16), Ok(65_536));
    assert_eq!(
        validate_address_space_bits(MAX_ADDRESS_SPACE_BITS),
        Ok(1_u64 << 48)
    );
    assert_eq!(
        validate_address_space_bits(MAX_ADDRESS_SPACE_BITS.saturating_add(1)),
        Err(OsVmError::InvalidAddressSpaceBits { bits: 49 })
    );

    // Page size and allocation granularity validators.
    assert_eq!(
        validate_probed_page_size(0),
        Err(OsVmError::InvalidPageSize { reported_bytes: 0 })
    );
    assert_eq!(
        validate_probed_page_size(2048),
        Err(OsVmError::InvalidPageSize {
            reported_bytes: 2048
        })
    );
    assert_eq!(
        validate_probed_page_size(6144),
        Err(OsVmError::InvalidPageSize {
            reported_bytes: 6144
        })
    );
    let ps_4k = validate_probed_page_size(4096).unwrap();
    assert_eq!(ps_4k.get(), 4096);
    assert_eq!(validate_probed_page_size(16_384).unwrap().get(), 16_384);
    assert_eq!(validate_probed_page_size(65_536).unwrap().get(), 65_536);

    assert_eq!(
        validate_allocation_granularity(2048, ps_4k),
        Err(OsVmError::InvalidAllocationGranularity {
            reported_bytes: 2048,
            host_page_size: 4096,
        })
    );
    assert_eq!(
        validate_allocation_granularity(12_288, ps_4k),
        Err(OsVmError::InvalidAllocationGranularity {
            reported_bytes: 12_288,
            host_page_size: 4096,
        })
    );
    assert_eq!(validate_allocation_granularity(4096, ps_4k), Ok(4096));
    assert_eq!(validate_allocation_granularity(65_536, ps_4k), Ok(65_536));
}

/// `1.3.1c`: `validate_aligned_range`, `validate_byte_range`, `to_usize`, and `OsVmError` Display.
#[test]
fn os_vm_aligned_byte_ranges_and_error_display() {
    // Aligned range validation.
    assert_eq!(
        validate_aligned_range(0, 0, 4096, 65_536),
        Err(OsVmError::ZeroLength)
    );
    assert_eq!(
        validate_aligned_range(0, 4096, 0, 65_536),
        Err(OsVmError::MisalignedRange {
            offset: 0,
            len: 4096,
            align: 0,
        })
    );
    assert_eq!(
        validate_aligned_range(0, 4096, 6144, 65_536),
        Err(OsVmError::MisalignedRange {
            offset: 0,
            len: 4096,
            align: 6144,
        })
    );
    assert_eq!(
        validate_aligned_range(1, 4096, 4096, 65_536),
        Err(OsVmError::MisalignedRange {
            offset: 1,
            len: 4096,
            align: 4096,
        })
    );
    assert_eq!(
        validate_aligned_range(4096, 1024, 4096, 65_536),
        Err(OsVmError::MisalignedRange {
            offset: 4096,
            len: 1024,
            align: 4096,
        })
    );
    assert_eq!(
        validate_aligned_range(u64::MAX.saturating_sub(4095), 4096, 4096, u64::MAX),
        Err(OsVmError::RangeOverflow {
            offset: u64::MAX.saturating_sub(4095),
            len: 4096,
        })
    );
    assert_eq!(
        validate_aligned_range(65_536, 4096, 4096, 65_536),
        Err(OsVmError::OutOfBounds {
            offset: 65_536,
            len: 4096,
            arena_size: 65_536,
        })
    );
    assert_eq!(validate_aligned_range(0, 65_536, 4096, 65_536), Ok(65_536));
    assert_eq!(validate_aligned_range(4096, 8192, 4096, 65_536), Ok(12_288));

    // Byte range validation and usize conversion.
    assert_eq!(validate_byte_range(65_536, 0, 65_536), Ok(65_536));
    assert_eq!(
        validate_byte_range(65_537, 0, 65_536),
        Err(OsVmError::OutOfBounds {
            offset: 65_537,
            len: 0,
            arena_size: 65_536,
        })
    );
    assert_eq!(
        validate_byte_range(u64::MAX, 1, u64::MAX),
        Err(OsVmError::RangeOverflow {
            offset: u64::MAX,
            len: 1,
        })
    );
    assert_eq!(validate_byte_range(10, 20, 30), Ok(30));
    assert_eq!(to_usize(4096), Ok(4096));
}

/// `1.3.1c`: `OsVmError` `Display` produces non-empty diagnostics for every variant.
#[test]
fn os_vm_error_display_messages() {
    let samples = [
        OsVmError::InvalidAddressSpaceBits { bits: 8 },
        OsVmError::InvalidPageSize { reported_bytes: 0 },
        OsVmError::InvalidAllocationGranularity {
            reported_bytes: 1,
            host_page_size: 4096,
        },
        OsVmError::ZeroLength,
        OsVmError::MisalignedRange {
            offset: 1,
            len: 4,
            align: 4096,
        },
        OsVmError::RangeOverflow {
            offset: u64::MAX,
            len: 1,
        },
        OsVmError::OutOfBounds {
            offset: 4096,
            len: 4096,
            arena_size: 4096,
        },
        OsVmError::SizeExceedsAddressSpace { size: u64::MAX },
        OsVmError::UncommittedRange {
            offset: 0,
            len: 4096,
        },
        OsVmError::ProtectionViolation {
            offset: 0,
            len: 4096,
        },
        OsVmError::LockPoisoned,
        OsVmError::OsCallFailed {
            op: "test",
            code: 5,
        },
    ];
    for err in samples {
        assert_ne!(err.to_string(), "");
    }
}

/// `1.3.1c`: `FastmemArena` rejects out-of-range bit widths and tracks release failure counts.
#[test]
fn fastmem_arena_invalid_bits_and_failure_counter() {
    assert_send_sync_debug_static::<FastmemArena>();
    assert_eq!(
        FastmemArena::new(11).unwrap_err(),
        OsVmError::InvalidAddressSpaceBits { bits: 11 }
    );
    assert_eq!(
        FastmemArena::new(49).unwrap_err(),
        OsVmError::InvalidAddressSpaceBits { bits: 49 }
    );
    let failures_before = arena_release_failures();
    record_arena_release_failure_for_test();
    assert_eq!(arena_release_failures(), failures_before.saturating_add(1));
}

/// `1.3.1c`: `FastmemArena` reserve, commit, RW->RO->NoAccess->RW protect, checked read/write,
/// uncommit, bounds/alignment rejections, and clean drop without VEH/`sigaction`.
#[test]
fn fastmem_arena_os_protect_and_no_veh_sigaction() {
    let host_page = probe_host_page_size().unwrap();
    let hp = host_page.get();
    // 256 KiB reservation: at least 4 host pages even on 64 KiB hosts.
    let arena = FastmemArena::new(18).unwrap();
    assert_ne!(arena.reservation_base_addr(), 0);
    assert_eq!(
        u64::try_from(arena.reservation_base_addr()).unwrap() % hp,
        0
    );
    assert_eq!(
        arena.active_fastmem_ptr(),
        Err(OsVmError::SharedPhysicalBackingRequired)
    );
    assert_ne!(OsVmError::SharedPhysicalBackingRequired.to_string(), "");
    assert_eq!(arena.address_space_bits(), 18);
    assert_eq!(arena.arena_size(), 1_u64 << 18);
    assert_eq!(arena.host_page_size(), host_page);
    assert!(format!("{arena:?}").contains("FastmemArena"));

    // Uncommitted subrange rejects read, write, and protect.
    let mut buf = [0_u8; 8];
    assert_eq!(
        arena.read_committed(0, &mut buf),
        Err(OsVmError::UncommittedRange { offset: 0, len: 8 })
    );
    assert_eq!(
        arena.write_committed(0, &[1, 2, 3, 4]),
        Err(OsVmError::UncommittedRange { offset: 0, len: 4 })
    );
    assert_eq!(
        arena.protect_range(0, hp, VmProtect::ReadOnly),
        Err(OsVmError::UncommittedRange { offset: 0, len: hp })
    );

    // Alignment and bounds checks.
    assert_eq!(
        arena.commit_range(1, hp, VmProtect::ReadWrite),
        Err(OsVmError::MisalignedRange {
            offset: 1,
            len: hp,
            align: hp,
        })
    );
    assert_eq!(
        arena.commit_range(0, 0, VmProtect::ReadWrite),
        Err(OsVmError::ZeroLength)
    );
    assert_eq!(
        arena.commit_range(arena.arena_size(), hp, VmProtect::ReadWrite),
        Err(OsVmError::OutOfBounds {
            offset: arena.arena_size(),
            len: hp,
            arena_size: arena.arena_size(),
        })
    );

    // Commit two contiguous host pages as ReadWrite and test cross-page read/write.
    let two_pages = hp.saturating_mul(2);
    arena
        .commit_range(0, two_pages, VmProtect::ReadWrite)
        .unwrap();

    // Empty read/write are no-ops within bounds.
    arena.read_committed(0, &mut []).unwrap();
    arena.write_committed(0, &[]).unwrap();

    let cross_off = hp.saturating_sub(4);
    let payload = [0x11_u8, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
    arena.write_committed(cross_off, &payload).unwrap();
    arena.read_committed(cross_off, &mut buf).unwrap();
    assert_eq!(buf, payload);

    // Protect first page ReadOnly: cross-page read succeeds, cross-page write fails cleanly.
    arena.protect_range(0, hp, VmProtect::ReadOnly).unwrap();
    let mut ro_buf = [0_u8; 8];
    arena.read_committed(cross_off, &mut ro_buf).unwrap();
    assert_eq!(ro_buf, payload);
    assert_eq!(
        arena.write_committed(cross_off, &[0xAA; 8]),
        Err(OsVmError::ProtectionViolation {
            offset: cross_off,
            len: 8,
        })
    );

    // Protect first page NoAccess: read and write both fail cleanly.
    arena.protect_range(0, hp, VmProtect::NoAccess).unwrap();
    assert_eq!(
        arena.read_committed(0, &mut buf),
        Err(OsVmError::ProtectionViolation { offset: 0, len: 8 })
    );
    assert_eq!(
        arena.write_committed(0, &payload),
        Err(OsVmError::ProtectionViolation { offset: 0, len: 8 })
    );

    // Restore ReadWrite: data is preserved and writable again.
    arena.protect_range(0, hp, VmProtect::ReadWrite).unwrap();
    let mut restored = [0_u8; 8];
    arena.read_committed(cross_off, &mut restored).unwrap();
    assert_eq!(restored, payload);
    let updated = [0x99_u8; 8];
    arena.write_committed(cross_off, &updated).unwrap();
    arena.read_committed(cross_off, &mut restored).unwrap();
    assert_eq!(restored, updated);

    // Uncommit first page: first page becomes uncommitted while second page remains readable.
    arena.uncommit_range(0, hp).unwrap();
    assert_eq!(
        arena.read_committed(0, &mut buf),
        Err(OsVmError::UncommittedRange { offset: 0, len: 8 })
    );
    let mut page1_head = [0_u8; 4];
    arena.read_committed(hp, &mut page1_head).unwrap();
    assert_eq!(page1_head, [0x99_u8; 4]);
}

fn assert_large_host_page_unmap_middle(bytes: u64) {
    let host_ps = HostPageSize::new(bytes).unwrap();
    let mut tbl = HostPageProtectionTable::new(host_ps);
    let hp0 = HostPageIndex::new(0);
    let hp1 = HostPageIndex::new(1);
    let subpages_per_host = host_ps.guest_pages_per_host_page();

    // Populate tail subpages [3..subpages_per_host) as ReadWrite first: hp0 stays NoAccess
    // while subpages 0..3 remain unmapped.
    for idx in 3..subpages_per_host {
        assert_eq!(
            tbl.set_subpage_protection(PageIndex::new(idx), VmProtect::ReadWrite),
            None
        );
        assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);
    }

    // Map subpage 0 as ReadOnly and subpage 1 as ReadWrite -> still NoAccess (subpage 2 unmapped).
    assert_eq!(
        tbl.set_subpage_protection(PageIndex::new(0), VmProtect::ReadOnly),
        None
    );
    assert_eq!(
        tbl.set_subpage_protection(PageIndex::new(1), VmProtect::ReadWrite),
        None
    );
    assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);

    // Map final missing subpage (2) as ReadWrite -> all subpages mapped, most restrictive is
    // subpage 0 (ReadOnly) -> NoAccess -> ReadOnly.
    assert_eq!(
        tbl.set_subpage_protection(PageIndex::new(2), VmProtect::ReadWrite),
        Some(HostPageTransition {
            host_page_index: hp0,
            old_protect: VmProtect::NoAccess,
            new_protect: VmProtect::ReadOnly,
        })
    );
    assert_eq!(tbl.effective_protection(hp0), VmProtect::ReadOnly);

    // Restrict subpage 2 to NoAccess -> ReadOnly -> NoAccess.
    assert_eq!(
        tbl.set_subpage_protection(PageIndex::new(2), VmProtect::NoAccess),
        Some(HostPageTransition {
            host_page_index: hp0,
            old_protect: VmProtect::ReadOnly,
            new_protect: VmProtect::NoAccess,
        })
    );
    assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);

    // Independent host page 1 transitions cleanly to ReadWrite once all its subpages are mapped.
    for off in 0..subpages_per_host.saturating_sub(1) {
        let guest_page = PageIndex::new(subpages_per_host.saturating_add(off));
        assert_eq!(
            tbl.set_subpage_protection(guest_page, VmProtect::ReadWrite),
            None
        );
        assert_eq!(tbl.effective_protection(hp1), VmProtect::NoAccess);
    }
    let hp1_last_guest =
        PageIndex::new(subpages_per_host.saturating_add(subpages_per_host.saturating_sub(1)));
    assert_eq!(
        tbl.set_subpage_protection(hp1_last_guest, VmProtect::ReadWrite),
        Some(HostPageTransition {
            host_page_index: hp1,
            old_protect: VmProtect::NoAccess,
            new_protect: VmProtect::ReadWrite,
        })
    );
    assert_eq!(tbl.tracked_host_pages(), 2);

    // Unmap middle subpage (1): remaining subpages are incomplete -> stays NoAccess.
    assert_eq!(tbl.unmap_subpage(PageIndex::new(1)), None);
    assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);

    // Restore subpage 2 to ReadWrite while subpage 1 is still unmapped -> stays NoAccess!
    assert_eq!(
        tbl.set_subpage_protection(PageIndex::new(2), VmProtect::ReadWrite),
        None
    );
    assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);

    // Remap middle subpage (1) as ReadWrite -> all subpages mapped again, subpage 0 is
    // ReadOnly -> NoAccess -> ReadOnly (never prematurely ReadWrite!).
    assert_eq!(
        tbl.set_subpage_protection(PageIndex::new(1), VmProtect::ReadWrite),
        Some(HostPageTransition {
            host_page_index: hp0,
            old_protect: VmProtect::NoAccess,
            new_protect: VmProtect::ReadOnly,
        })
    );
    assert_eq!(tbl.effective_protection(hp0), VmProtect::ReadOnly);

    // Unmap subpage 0 -> any unmapped subpage immediately drops hp0 back to NoAccess.
    assert_eq!(
        tbl.unmap_subpage(PageIndex::new(0)),
        Some(HostPageTransition {
            host_page_index: hp0,
            old_protect: VmProtect::ReadOnly,
            new_protect: VmProtect::NoAccess,
        })
    );
    assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);

    // Unmap remaining subpages of hp0 -> hp0 evicted, hp1 untouched.
    for idx in 1..subpages_per_host {
        assert_eq!(tbl.unmap_subpage(PageIndex::new(idx)), None);
    }
    assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);
    assert_eq!(tbl.effective_protection(hp1), VmProtect::ReadWrite);
    assert_eq!(tbl.tracked_host_pages(), 1);
}

/// `1.3.1c`: `HostPageProtectionTable` subpage aggregation at 4 KiB, 16 KiB, and 64 KiB
/// (`f48984e9`, `D20`): most-restrictive subpage wins, unmapped subpages count as `NoAccess`,
/// and no-op transitions are suppressed.
#[test]
fn host_page_subpage_aggregation_unmap_middle_of_three() {
    // 4 KiB host pages: 1:1 with guest pages.
    let ps_4k = HostPageSize::new(4096).unwrap();
    let mut tbl_4k = HostPageProtectionTable::new(ps_4k);
    assert_eq!(tbl_4k.host_page_size(), ps_4k);
    assert_eq!(tbl_4k.tracked_host_pages(), 0);
    assert_eq!(
        tbl_4k.effective_protection(HostPageIndex::new(0)),
        VmProtect::NoAccess
    );
    assert_eq!(
        tbl_4k.set_subpage_perms(PageIndex::new(0), GuestPagePerms::READ_WRITE),
        Some(HostPageTransition {
            host_page_index: HostPageIndex::new(0),
            old_protect: VmProtect::NoAccess,
            new_protect: VmProtect::ReadWrite,
        })
    );
    // Repeated same protection emits no transition.
    assert_eq!(
        tbl_4k.set_subpage_protection(PageIndex::new(0), VmProtect::ReadWrite),
        None
    );
    assert_eq!(tbl_4k.tracked_host_pages(), 1);
    // Unmapping an unmapped page is a no-op.
    assert_eq!(tbl_4k.unmap_subpage(PageIndex::new(1)), None);
    assert_eq!(
        tbl_4k.unmap_subpage(PageIndex::new(0)),
        Some(HostPageTransition {
            host_page_index: HostPageIndex::new(0),
            old_protect: VmProtect::ReadWrite,
            new_protect: VmProtect::NoAccess,
        })
    );
    assert_eq!(tbl_4k.tracked_host_pages(), 0);

    // 16 KiB and 64 KiB host pages: f48984e9 + D20 full-page aggregation and unmap-middle-of-three
    // regression scenario.
    for bytes in [16_384_u64, 65_536_u64] {
        assert_large_host_page_unmap_middle(bytes);
    }
}

/// `D20`: Any unmapped 4 KiB subpage within a host page larger than 4 KiB forces `NoAccess`
/// across `HostPageSize` of 4 KiB, 16 KiB, and 64 KiB.
#[test]
fn d20_partial_host_page_with_unmapped_subpage_forces_no_access() {
    for bytes in [4096_u64, 16_384_u64, 65_536_u64] {
        let host_ps = HostPageSize::new(bytes).unwrap();
        let mut tbl = HostPageProtectionTable::new(host_ps);
        let hp0 = HostPageIndex::new(0);
        let subpages = host_ps.guest_pages_per_host_page();

        // Map all subpages except the last one as ReadWrite.
        // For 4 KiB (`subpages == 1`), this loop runs 0 times.
        // For 16 KiB / 64 KiB, every partial state must stay `NoAccess`.
        for idx in 0..subpages.saturating_sub(1) {
            assert_eq!(
                tbl.set_subpage_protection(PageIndex::new(idx), VmProtect::ReadWrite),
                None,
                "partial host page ({bytes} B) with subpage {idx}/{subpages} must remain NoAccess"
            );
            assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);
        }

        // Mapping the final subpage completes the host page -> transitions NoAccess -> ReadWrite.
        let last = PageIndex::new(subpages.saturating_sub(1));
        assert_eq!(
            tbl.set_subpage_protection(last, VmProtect::ReadWrite),
            Some(HostPageTransition {
                host_page_index: hp0,
                old_protect: VmProtect::NoAccess,
                new_protect: VmProtect::ReadWrite,
            })
        );
        assert_eq!(tbl.effective_protection(hp0), VmProtect::ReadWrite);

        // Unmapping any single subpage immediately transitions ReadWrite -> NoAccess.
        assert_eq!(
            tbl.unmap_subpage(PageIndex::new(0)),
            Some(HostPageTransition {
                host_page_index: hp0,
                old_protect: VmProtect::ReadWrite,
                new_protect: VmProtect::NoAccess,
            })
        );
        assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);

        // Remapping subpage 0 as ReadOnly transitions NoAccess -> ReadOnly.
        assert_eq!(
            tbl.set_subpage_protection(PageIndex::new(0), VmProtect::ReadOnly),
            Some(HostPageTransition {
                host_page_index: hp0,
                old_protect: VmProtect::NoAccess,
                new_protect: VmProtect::ReadOnly,
            })
        );
        assert_eq!(tbl.effective_protection(hp0), VmProtect::ReadOnly);

        // Unmapping the last subpage transitions ReadOnly -> NoAccess.
        assert_eq!(
            tbl.unmap_subpage(last),
            Some(HostPageTransition {
                host_page_index: hp0,
                old_protect: VmProtect::ReadOnly,
                new_protect: VmProtect::NoAccess,
            })
        );
        assert_eq!(tbl.effective_protection(hp0), VmProtect::NoAccess);
    }
}

/// `[D3]`: `HostCpuMemoryAdapter::instruction_cache_op` queues 64-byte-aligned ranges up to
/// `ICACHE_OP_QUEUE_CAP` (64), promotes overflow or `IC IALLU*` to `needs_full_clear = true`
/// without silent drops, and `drain_icache_ops` drains and resets pending state.
#[test]
fn d3_cpu_adapter_drain_icache_ops_alignment_all_and_overflow() {
    let host = HostMemory::new(
        small_config(2, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    host.register_writer(WriterId::CpuCore(0)).unwrap();
    let mut cpu = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();

    // Empty drain returns false and empty vec.
    let mut drained = vec![PendingIcacheOp::InvalidateAll];
    assert!(!cpu.drain_icache_ops(&mut drained));
    assert_eq!(drained, Vec::new());

    // IC IVAU aligns down to 64-byte cache line with len = 64.
    cpu.instruction_cache_op(
        InstructionCacheOp::InvalidateByVaToPoU,
        GuestVAddr::new(0x1234),
    );
    cpu.instruction_cache_op(
        InstructionCacheOp::InvalidateByVaToPoU,
        GuestVAddr::new(0x203F),
    );
    assert_eq!(cpu.icache_invalidations(), 2);
    assert!(!cpu.drain_icache_ops(&mut drained));
    assert_eq!(
        drained,
        vec![
            PendingIcacheOp::Range {
                start: GuestVAddr::new(0x1200),
                len: ByteLen::new(EXCLUSIVE_GRANULE_BYTES),
            },
            PendingIcacheOp::Range {
                start: GuestVAddr::new(0x2000),
                len: ByteLen::new(EXCLUSIVE_GRANULE_BYTES),
            },
        ]
    );
    // Second drain is empty and clears stale entries from `drained`.
    assert!(!cpu.drain_icache_ops(&mut drained));
    assert_eq!(drained, Vec::new());

    // IC IALLU promotes to full clear and subsequent IVAU before drain does not duplicate.
    cpu.instruction_cache_op(
        InstructionCacheOp::InvalidateByVaToPoU,
        GuestVAddr::new(0x3004),
    );
    cpu.instruction_cache_op(InstructionCacheOp::InvalidateAllToPoU, GuestVAddr::new(0));
    cpu.instruction_cache_op(
        InstructionCacheOp::InvalidateByVaToPoU,
        GuestVAddr::new(0x3080),
    );
    assert!(cpu.drain_icache_ops(&mut drained));
    assert_eq!(drained, vec![PendingIcacheOp::InvalidateAll]);
    assert!(!cpu.drain_icache_ops(&mut drained));
    assert_eq!(drained, Vec::new());

    // IC IALLUIS also promotes to full clear.
    cpu.instruction_cache_op(
        InstructionCacheOp::InvalidateAllToPoUInnerShareable,
        GuestVAddr::new(0),
    );
    assert!(cpu.drain_icache_ops(&mut drained));
    assert_eq!(drained, vec![PendingIcacheOp::InvalidateAll]);

    // Exactly ICACHE_OP_QUEUE_CAP (64) range ops stay queued without promotion.
    for i in 0..ICACHE_OP_QUEUE_CAP {
        let addr = u64::try_from(i)
            .unwrap()
            .saturating_mul(EXCLUSIVE_GRANULE_BYTES)
            .saturating_add(7);
        cpu.instruction_cache_op(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(addr),
        );
    }
    assert!(!cpu.drain_icache_ops(&mut drained));
    assert_eq!(drained.len(), ICACHE_OP_QUEUE_CAP);

    // Pushing 65 range ops overflows the bounded queue and promotes to needs_full_clear = true.
    for i in 0..=ICACHE_OP_QUEUE_CAP {
        let addr = u64::try_from(i)
            .unwrap()
            .saturating_mul(EXCLUSIVE_GRANULE_BYTES);
        cpu.instruction_cache_op(
            InstructionCacheOp::InvalidateByVaToPoU,
            GuestVAddr::new(addr),
        );
    }
    assert!(cpu.drain_icache_ops(&mut drained));
    assert_eq!(drained, vec![PendingIcacheOp::InvalidateAll]);

    // After draining an overflowed queue, subsequent single range ops work normally again.
    cpu.instruction_cache_op(
        InstructionCacheOp::InvalidateByVaToPoU,
        GuestVAddr::new(0x4010),
    );
    assert!(!cpu.drain_icache_ops(&mut drained));
    assert_eq!(
        drained,
        vec![PendingIcacheOp::Range {
            start: GuestVAddr::new(0x4000),
            len: ByteLen::new(EXCLUSIVE_GRANULE_BYTES),
        }]
    );
    assert_eq!(
        cpu.icache_invalidations(),
        2_u64
            .saturating_add(3)
            .saturating_add(1)
            .saturating_add(u64::try_from(ICACHE_OP_QUEUE_CAP).unwrap())
            .saturating_add(u64::try_from(ICACHE_OP_QUEUE_CAP).unwrap())
            .saturating_add(1)
            .saturating_add(1)
    );
}

fn fastmem_test_config(dram_pages: u64, host_page_size: HostPageSize) -> HostMemoryConfig {
    HostMemoryConfig {
        dram_bytes: ByteLen::new(dram_pages.saturating_mul(PAGE)),
        host_page_size,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::default(),
        write_log_max_writers: 2,
        write_log_capacity_per_writer: 8,
        max_land_revalidation_retries: 2,
    }
}

/// `D21`: `HostMemory::new` stays `fastmem: None` and `HostMemory::with_fastmem` fails closed
/// when `arena.host_page_size()` differs from `config.host_page_size`.
#[test]
fn d21_with_fastmem_rejects_mismatched_host_page_size() {
    let plain = HostMemory::new(
        small_config(4, 2, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    assert!(plain.fastmem_arena().is_none());
    assert_eq!(plain.counters().fastmem_protection_updates, 0);

    let arena = Arc::new(FastmemArena::new(18).unwrap());
    let hp = arena.host_page_size();
    let dram_pages = hp.guest_pages_per_host_page().saturating_mul(4);
    let mismatched_ps = if hp.get() == PAGE {
        HostPageSize::new(16_384).unwrap()
    } else {
        HostPageSize::new(PAGE).unwrap()
    };
    let bad_cfg = fastmem_test_config(dram_pages, mismatched_ps);
    let bad_dram = DeviceMemory::new_aligned(bad_cfg.dram_bytes, bad_cfg.host_page_size).unwrap();
    let err = HostMemory::with_protection_mirror(
        bad_cfg,
        bad_dram,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap_err();
    assert_eq!(err, HostMemoryError::InvalidAlignment { align: hp });
}

/// `[B6]` + `[D30]`: `HostMemory::with_fastmem` fails closed for standalone anonymous arenas,
/// `arena.active_fastmem_ptr()` fails closed, and `HostMemory::with_protection_mirror` keeps
/// `fastmem_arena()` as `None` while software reads/writes via `open_producer_view` succeed.
#[test]
fn b6_standalone_fastmem_rejected_and_protection_mirror_uses_software_ram() {
    let arena = Arc::new(FastmemArena::new(18).unwrap());
    assert_eq!(
        arena.backing_mode(),
        FastmemBackingMode::ProtectionMirrorOnly
    );
    assert!(!arena.shares_physical_backing());
    assert_eq!(
        arena.active_fastmem_ptr(),
        Err(OsVmError::SharedPhysicalBackingRequired)
    );
    assert_ne!(
        HostMemoryError::FastmemSharedBackingUnsupported.to_string(),
        ""
    );

    let hp = arena.host_page_size();
    let dram_pages = hp.guest_pages_per_host_page().saturating_mul(2);
    let cfg = fastmem_test_config(dram_pages, hp);
    let dram = DeviceMemory::new_aligned(cfg.dram_bytes, cfg.host_page_size).unwrap();
    let err = HostMemory::with_fastmem(
        cfg,
        dram,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap_err();
    assert_eq!(err, HostMemoryError::FastmemSharedBackingUnsupported);

    let dram2 = DeviceMemory::new_aligned(cfg.dram_bytes, cfg.host_page_size).unwrap();
    let host = HostMemory::with_protection_mirror(
        cfg,
        dram2,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    assert!(host.fastmem_arena().is_none());
    assert!(Arc::ptr_eq(host.protection_mirror().unwrap(), &arena));
    assert_eq!(
        host.active_fastmem_arena_ptr(),
        Err(HostMemoryError::FastmemSharedBackingUnsupported)
    );

    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();
    let pages_1hp = hp.guest_pages_per_host_page();
    let hp_bytes = hp.get();
    host.apply_va_mapping_change(
        &[(GuestPAddr::new(0), ByteLen::new(hp_bytes))],
        &[va_update(0, hp_bytes, Some(GuestPagePerms::READ_WRITE))],
        MappingEpoch::new(1),
        |t| {
            t.prepare_map_pages(
                GuestVAddr::new(0),
                GuestPAddr::new(0),
                pages_1hp,
                GuestPagePerms::READ_WRITE,
            )
        },
        |_t, p| {
            let _ = p.commit();
        },
    )
    .unwrap();

    let payload = [0xDE_u8, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44];
    let mut guard = host.open_producer_view(writer).unwrap();
    guard
        .write_bytes(GuestVAddr::new(0), writer, &payload)
        .unwrap();
    let mut readback = [0_u8; 8];
    guard.read_bytes(GuestVAddr::new(0), &mut readback).unwrap();
    assert_eq!(readback, payload);
    assert_eq!(
        read_phys_vec(host.device_memory(), GuestPAddr::new(0), 8),
        payload
    );
}

fn va_update(va: u64, len: u64, perms: Option<GuestPagePerms>) -> VaProtectionUpdate {
    VaProtectionUpdate {
        va_start: GuestVAddr::new(va),
        len: ByteLen::new(len),
        perms,
    }
}

fn make_fastmem_host(
    bits: u32,
    host_pages_dram: u64,
) -> (
    HostMemory<FlatGuestMap, NoopProducerLander>,
    Arc<FastmemArena>,
    u64,
) {
    let arena = Arc::new(FastmemArena::new(bits).unwrap());
    let hp = arena.host_page_size();
    let dram_pages = hp
        .guest_pages_per_host_page()
        .saturating_mul(host_pages_dram);
    let cfg = fastmem_test_config(dram_pages, hp);
    let dram = DeviceMemory::new_aligned(cfg.dram_bytes, cfg.host_page_size).unwrap();
    let host = HostMemory::with_protection_mirror(
        cfg,
        dram,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    (host, arena, hp.get())
}

fn apply_va_only_update(
    host: &HostMemory<FlatGuestMap, NoopProducerLander>,
    update: VaProtectionUpdate,
    epoch: u64,
) {
    host.apply_va_mapping_change(
        &[],
        &[update],
        MappingEpoch::new(epoch),
        |_t| Ok(()),
        |_t, ()| {},
    )
    .unwrap();
}

/// `D21`: `HostMemory::with_fastmem` + `apply_va_mapping_change` synchronizes
/// RW -> RO -> RW -> unmap and `drain_and_close` disarms all remaining active pages.
#[test]
fn d21_host_memory_with_fastmem_lifecycle_and_drain_disarm() {
    let (host, arena, hp_bytes) = make_fastmem_host(18, 4);
    assert!(host.fastmem_arena().is_none());
    assert!(Arc::ptr_eq(host.protection_mirror().unwrap(), &arena));

    let last_va = arena.arena_size().saturating_sub(hp_bytes);
    let pages_2hp = arena
        .host_page_size()
        .guest_pages_per_host_page()
        .saturating_mul(2);
    let rw = Some(GuestPagePerms::READ_WRITE);
    host.apply_va_mapping_change(
        &[(GuestPAddr::new(0), ByteLen::new(hp_bytes.saturating_mul(2)))],
        &[
            va_update(0, hp_bytes.saturating_mul(2), rw),
            va_update(last_va, hp_bytes, rw),
        ],
        MappingEpoch::new(1),
        |t| {
            t.prepare_map_pages(
                GuestVAddr::new(0),
                GuestPAddr::new(0),
                pages_2hp,
                GuestPagePerms::READ_WRITE,
            )
        },
        |_t, p| {
            let _ = p.commit();
        },
    )
    .unwrap();
    // One OS call for the two-page run, one for the boundary page.
    assert_eq!(host.counters().fastmem_protection_updates, 2);

    let pattern = [0x5A_u8; 8];
    arena.write_committed(0, &pattern).unwrap();
    arena.write_committed(hp_bytes, &pattern).unwrap();
    arena.write_committed(last_va, &pattern).unwrap();

    // RW -> RO: readable, not writable.
    apply_va_only_update(
        &host,
        va_update(0, hp_bytes, Some(GuestPagePerms::READ_ONLY)),
        2,
    );
    assert_eq!(host.counters().fastmem_protection_updates, 3);
    let mut readback = [0_u8; 8];
    arena.read_committed(0, &mut readback).unwrap();
    assert_eq!(readback, pattern);
    assert_eq!(
        arena.write_committed(0, &pattern),
        Err(OsVmError::ProtectionViolation { offset: 0, len: 8 })
    );

    // RO -> RW, then unmap page 0.
    apply_va_only_update(&host, va_update(0, hp_bytes, rw), 3);
    assert_eq!(host.counters().fastmem_protection_updates, 4);
    arena.write_committed(0, &[0xA5_u8; 8]).unwrap();

    apply_va_only_update(&host, va_update(0, hp_bytes, None), 4);
    assert_eq!(host.counters().fastmem_protection_updates, 5);
    assert_eq!(
        arena.read_committed(0, &mut readback),
        Err(OsVmError::UncommittedRange { offset: 0, len: 8 })
    );
    arena.read_committed(hp_bytes, &mut readback).unwrap();
    assert_eq!(readback, pattern);

    // drain_and_close disarms all remaining active pages (hp1 and boundary page).
    host.begin_shutdown();
    host.drain_and_close();
    assert_eq!(host.admission_state(), AdmissionState::Drained);
    assert_eq!(host.counters().fastmem_protection_updates, 7);
    for off in [hp_bytes, last_va] {
        assert_eq!(
            arena.read_committed(off, &mut readback),
            Err(OsVmError::UncommittedRange {
                offset: off,
                len: 8
            })
        );
    }
    host.drain_and_close();
    assert_eq!(host.counters().fastmem_protection_updates, 7);
}

/// `D21`: `apply_va_mapping_change` pre-validates all `va_updates` before mutating ledger,
/// translator, or arena (zero length, misaligned start/len, u64 overflow, out-of-bounds).
#[test]
fn d21_apply_va_mapping_change_prevalidates_atomically() {
    let (host, arena, hp_bytes) = make_fastmem_host(16, 2);
    let arena_size = arena.arena_size();
    let rw = Some(GuestPagePerms::READ_WRITE);
    let valid_first = va_update(0, hp_bytes, rw);
    let max_aligned = u64::MAX - (PAGE - 1);
    let invalid_cases = [
        (
            va_update(hp_bytes, 0, rw),
            HostMemoryError::EmptyPhysicalRange,
        ),
        (
            va_update(0x100, PAGE, rw),
            HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(0x100),
                len: ByteLen::new(PAGE),
            },
        ),
        (
            va_update(hp_bytes, 0x100, rw),
            HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(hp_bytes),
                len: ByteLen::new(0x100),
            },
        ),
        (
            va_update(max_aligned, PAGE, rw),
            HostMemoryError::PhysicalRangeOverflow {
                paddr: GuestPAddr::new(max_aligned),
                len: ByteLen::new(PAGE),
            },
        ),
        (
            va_update(arena_size, PAGE, rw),
            HostMemoryError::PhysicalRangeOutOfBounds {
                paddr: GuestPAddr::new(arena_size),
                len: ByteLen::new(PAGE),
                dram_bytes: ByteLen::new(arena_size),
            },
        ),
    ];

    for (bad_update, expected_err) in invalid_cases {
        let res = host.apply_va_mapping_change(
            &[(GuestPAddr::new(0), ByteLen::new(PAGE))],
            &[valid_first, bad_update],
            MappingEpoch::new(9),
            |t| {
                t.prepare_map_pages(
                    GuestVAddr::new(0),
                    GuestPAddr::new(0),
                    1,
                    GuestPagePerms::READ_WRITE,
                )
            },
            |_t, p| {
                let _ = p.commit();
            },
        );
        assert_eq!(res, Err(expected_err));
        assert_eq!(
            host.translator().current_mapping_epoch(),
            MappingEpoch::new(0)
        );
        let snap = host
            .with_ledger_mut(|l| l.page_snapshot(PageIndex::new(0)).unwrap())
            .unwrap();
        assert_eq!(snap.mapping_epoch, MappingEpoch::new(0));
        assert_eq!(host.counters().fastmem_protection_updates, 0);
        let mut buf = [0_u8; 4];
        assert_eq!(
            arena.read_committed(0, &mut buf),
            Err(OsVmError::UncommittedRange { offset: 0, len: 4 })
        );
    }

    let mut tbl = HostPageProtectionTable::new(HostPageSize::new(PAGE).unwrap());
    let _ = tbl.set_subpage_protection(PageIndex::new(0), VmProtect::NoAccess);
    let _ = tbl.set_subpage_protection(PageIndex::new(1), VmProtect::ReadOnly);
    let _ = tbl.set_subpage_protection(PageIndex::new(2), VmProtect::ReadWrite);
    assert_eq!(
        tbl.clear_and_drain_active_pages(),
        vec![HostPageIndex::new(1), HostPageIndex::new(2)]
    );
    assert_eq!(tbl.tracked_host_pages(), 0);
}

/// `[B2]` exact repro: when `apply_va_mapping_change` hits an OS VM error on the protection
/// mirror, `commit_translator` is NOT called, ledger epoch stays unchanged, `prot_table` stays
/// unchanged so retrying RO STILL fails, and `fastmem_vm_failures` increments.
#[test]
fn b2_apply_va_mapping_change_vm_failure_aborts_before_ledger_and_translator_commit() {
    let (host, arena, hp_bytes) = make_fastmem_host(18, 4);
    let pages_1hp = arena.host_page_size().guest_pages_per_host_page();
    let rw = Some(GuestPagePerms::READ_WRITE);
    let ro = Some(GuestPagePerms::READ_ONLY);

    // Map VA 0 RW via protection mirror.
    host.apply_va_mapping_change(
        &[(GuestPAddr::new(0), ByteLen::new(hp_bytes))],
        &[va_update(0, hp_bytes, rw)],
        MappingEpoch::new(1),
        |t| {
            t.prepare_map_pages(
                GuestVAddr::new(0),
                GuestPAddr::new(0),
                pages_1hp,
                GuestPagePerms::READ_WRITE,
            )
        },
        |_t, p| {
            let _ = p.commit();
        },
    )
    .unwrap();
    assert_eq!(host.counters().fastmem_protection_updates, 1);
    assert_eq!(host.counters().fastmem_vm_failures, 0);

    // Externally uncommit VA 0 so the next RW -> RO protect_range fails.
    arena.uncommit_range(0, hp_bytes).unwrap();

    for expected_failures in [1_u64, 2_u64] {
        let commit_called = AtomicBool::new(false);
        let res = host.apply_va_mapping_change(
            &[(GuestPAddr::new(0), ByteLen::new(hp_bytes))],
            &[va_update(0, hp_bytes, ro)],
            MappingEpoch::new(2),
            |t| {
                t.prepare_map_pages(
                    GuestVAddr::new(0),
                    GuestPAddr::new(0),
                    pages_1hp,
                    GuestPagePerms::READ_ONLY,
                )
            },
            |_t, p| {
                commit_called.store(true, Ordering::SeqCst);
                let _ = p.commit();
            },
        );
        assert_eq!(
            res,
            Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other))
        );
        assert!(!commit_called.load(Ordering::SeqCst));
        assert_eq!(
            host.translator().current_mapping_epoch(),
            MappingEpoch::new(1)
        );
        let snap = host
            .with_ledger_mut(|l| l.page_snapshot(PageIndex::new(0)).unwrap())
            .unwrap();
        assert_eq!(snap.mapping_epoch, MappingEpoch::new(1));
        assert_eq!(host.counters().fastmem_vm_failures, expected_failures);
        assert_eq!(host.counters().fastmem_protection_updates, 1);
    }
}

/// `[B2]` + `[D29]` multi-item batch failure: page 0 succeeds while page 1 fails -> page 0 is
/// rolled back across all transition kinds (`NoAccess->RW`, `RW->RO`, `RW->NoAccess`),
/// `commit_translator` is NOT called, `prot_table` stays unchanged, and faulted mirror fails
/// closed with `FastmemMirrorFaulted`.
#[test]
fn b2_apply_va_mapping_change_multi_item_failure_rolls_back_prior_pages() {
    let (host, arena, hp_bytes) = make_fastmem_host(18, 4);
    let pages_1hp = arena.host_page_size().guest_pages_per_host_page();
    let rw = Some(GuestPagePerms::READ_WRITE);
    let ro = Some(GuestPagePerms::READ_ONLY);

    // Pre-map page 1 as RW, then externally uncommit page 1 so page 1 RW -> RO always fails.
    apply_va_only_update(&host, va_update(hp_bytes, hp_bytes, rw), 1);
    arena.uncommit_range(hp_bytes, hp_bytes).unwrap();
    let updates_before = host.counters().fastmem_protection_updates;

    // 1. Page 0 (NoAccess -> RW) succeeds, page 1 (RW -> RO) fails -> page 0 rolled back to uncommitted.
    let commit_called = AtomicBool::new(false);
    let res = host.apply_va_mapping_change(
        &[(GuestPAddr::new(0), ByteLen::new(hp_bytes))],
        &[
            va_update(0, hp_bytes, rw),
            va_update(hp_bytes, hp_bytes, ro),
        ],
        MappingEpoch::new(2),
        |t| {
            t.prepare_map_pages(
                GuestVAddr::new(0),
                GuestPAddr::new(0),
                pages_1hp,
                GuestPagePerms::READ_WRITE,
            )
        },
        |_t, p| {
            commit_called.store(true, Ordering::SeqCst);
            let _ = p.commit();
        },
    );
    assert_eq!(
        res,
        Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other))
    );
    assert!(!commit_called.load(Ordering::SeqCst));
    let mut buf = [0_u8; 4];
    assert_eq!(
        arena.read_committed(0, &mut buf),
        Err(OsVmError::UncommittedRange { offset: 0, len: 4 })
    );
    assert_eq!(host.counters().fastmem_protection_updates, updates_before);
    assert_eq!(host.counters().fastmem_vm_failures, 1);

    // Commit page 0 alone as RW (proves prot_table stayed NoAccess on page 0).
    apply_va_only_update(&host, va_update(0, hp_bytes, rw), 3);
    arena.write_committed(0, &[0x11; 4]).unwrap();

    // 2. Page 0 (RW -> RO) succeeds, page 1 fails -> page 0 rolled back to RW (writable).
    assert_eq!(
        host.apply_va_mapping_change(
            &[],
            &[
                va_update(0, hp_bytes, ro),
                va_update(hp_bytes, hp_bytes, ro)
            ],
            MappingEpoch::new(4),
            |_| Ok(()),
            |_, ()| {},
        ),
        Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other))
    );
    arena.write_committed(0, &[0x22; 4]).unwrap();

    // 3. Page 0 (RW -> NoAccess) succeeds, page 1 fails -> page 0 recommitted as RW (writable).
    assert_eq!(
        host.apply_va_mapping_change(
            &[],
            &[
                va_update(0, hp_bytes, None),
                va_update(hp_bytes, hp_bytes, ro),
            ],
            MappingEpoch::new(5),
            |_| Ok(()),
            |_, ()| {},
        ),
        Err(HostMemoryError::CoherenceFault(CoherenceFaultKind::Other))
    );
    arena.write_committed(0, &[0x33; 4]).unwrap();
    assert_eq!(host.counters().fastmem_vm_failures, 3);
    assert_eq!(host.counters().fastmem_rollback_failures, 0);
    assert_eq!(host.counters().fastmem_drain_failures, 0);
    assert!(!host.is_fastmem_mirror_faulted());

    // 4. Faulted protection mirror fails closed with FastmemMirrorFaulted.
    host.mark_fastmem_mirror_faulted_for_test();
    assert!(host.is_fastmem_mirror_faulted());
    assert_ne!(HostMemoryError::FastmemMirrorFaulted.to_string(), "");
    assert_eq!(
        host.apply_va_mapping_change(
            &[],
            &[va_update(0, hp_bytes, ro)],
            MappingEpoch::new(6),
            |_| Ok(()),
            |_, ()| {},
        ),
        Err(HostMemoryError::FastmemMirrorFaulted)
    );
}

/// `[B2]` + `[B4]` `write_physical_bytes` and `read_physical_bytes` round-trip (including a
/// `0x1000`-byte `time` shared memory page, unaligned sub-page offsets, and cross-page writes),
/// write-log attribution to `WriterId::HleService(0)`, ledger epoch advancement, and exclusive
/// reservation invalidation.
#[test]
fn write_and_read_physical_bytes_round_trip_and_unaligned() {
    let host = HostMemory::new(
        small_config(4, 4, 8, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let hle = WriterId::HleService(0);
    host.register_writer(hle).unwrap();
    host.set_current_frame_id(Some(FrameId::new(7))).unwrap();

    // 1. Full 0x1000-byte `time` shared memory page written before any virtual mapping exists.
    let time_paddr = GuestPAddr::new(PAGE.saturating_mul(2));
    let mut time_img = vec![0_u8; usize::try_from(PAGE).unwrap()];
    for (idx, byte) in time_img.iter_mut().enumerate() {
        *byte = u8::try_from(idx % 251).unwrap();
    }
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    host.write_physical_bytes(time_paddr, &time_img, hle)
        .unwrap();
    let mut read_back = vec![0_u8; usize::try_from(PAGE).unwrap()];
    host.read_physical_bytes(time_paddr, &mut read_back)
        .unwrap();
    assert_eq!(read_back, time_img);
    let epoch_after_time = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    assert!(epoch_after_time.get() > epoch_before.get());

    // 2. Unaligned sub-page write + exclusive reservation invalidation.
    let sub_paddr = GuestPAddr::new(0x123);
    let sub_data = [0xDE, 0xAD, 0xBE, 0xEF, 0xCA, 0xFE, 0xBA, 0xBE, 0x42];
    assert!(host.exclusive_monitor().mark_granule(0, sub_paddr));
    assert!(host.exclusive_monitor().reservation_of(0).is_some());
    host.write_physical_bytes(sub_paddr, &sub_data, hle)
        .unwrap();
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);
    let mut sub_out = [0_u8; 9];
    host.read_physical_bytes(sub_paddr, &mut sub_out).unwrap();
    assert_eq!(sub_out, sub_data);

    // 3. Cross-page unaligned write spanning page 0 -> page 1.
    let cross_paddr = GuestPAddr::new(PAGE.saturating_sub(3));
    let cross_data = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77];
    host.write_physical_bytes(cross_paddr, &cross_data, hle)
        .unwrap();
    let mut cross_out = [0_u8; 7];
    host.read_physical_bytes(cross_paddr, &mut cross_out)
        .unwrap();
    assert_eq!(cross_out, cross_data);

    // 4. `drain_write_log` confirms exact `(writer, paddr, len)` attribution and epochs.
    let entries = drain_entries(&host);
    assert_eq!(entries.len(), 3);
    let expected = [
        (time_paddr, ByteLen::new(PAGE)),
        (sub_paddr, ByteLen::new(9)),
        (cross_paddr, ByteLen::new(7)),
    ];
    let mut prev_epoch = epoch_before.get();
    for (entry, (exp_paddr, exp_len)) in entries.iter().zip(expected.iter()) {
        assert_eq!(entry.writer, hle);
        assert_eq!(entry.paddr, *exp_paddr);
        assert_eq!(entry.len, *exp_len);
        assert!(entry.content_epoch.get() > prev_epoch);
        prev_epoch = entry.content_epoch.get();
    }
}

/// `[B2]` + `[B4]` fail-closed edge cases for `write_physical_bytes` and `read_physical_bytes`:
/// empty slices, OOB, `u64` overflow, unregistered writer, `WriteLogFull`, and `Drained` shutdown.
#[test]
fn write_and_read_physical_bytes_fail_closed_edges() {
    let dram_bytes = ByteLen::new(PAGE.saturating_mul(2));
    let host = HostMemory::new(
        small_config(2, 4, 1, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let hle = WriterId::HleService(0);
    let unregistered = WriterId::HleService(9);
    host.register_writer(hle).unwrap();

    // Empty slice with registered writer succeeds without touching ledger or write_log.
    let epoch_before = host.with_ledger_mut(|l| l.current_content_epoch()).unwrap();
    assert_eq!(
        host.write_physical_bytes(GuestPAddr::new(0), &[], hle),
        Ok(())
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.current_content_epoch()).unwrap(),
        epoch_before
    );
    assert_eq!(drain_entries(&host).len(), 0);

    // Empty slice with unregistered writer fails closed.
    assert_eq!(
        host.write_physical_bytes(GuestPAddr::new(0), &[], unregistered),
        Err(HostMemoryError::WriterNotRegistered(unregistered))
    );
    // Non-empty slice with unregistered writer fails closed without modifying RAM.
    assert_eq!(
        host.write_physical_bytes(GuestPAddr::new(0), &[0xAA], unregistered),
        Err(HostMemoryError::WriterNotRegistered(unregistered))
    );
    let mut check = [0xFF_u8; 1];
    host.read_physical_bytes(GuestPAddr::new(0), &mut check)
        .unwrap();
    assert_eq!(check, [0]);

    // Empty read succeeds in bounds, fails OOB past dram_bytes.
    assert_eq!(
        host.read_physical_bytes(GuestPAddr::new(0), &mut []),
        Ok(())
    );
    assert_eq!(
        host.read_physical_bytes(GuestPAddr::new(dram_bytes.get()), &mut []),
        Ok(())
    );
    let past_end = GuestPAddr::new(dram_bytes.get().saturating_add(1));
    assert_eq!(
        host.read_physical_bytes(past_end, &mut []),
        Err(HostMemoryError::PhysicalRangeOutOfBounds {
            paddr: past_end,
            len: ByteLen::ZERO,
            dram_bytes,
        })
    );

    // Non-empty OOB and u64::MAX overflow fail closed on both write and read.
    let near_end = GuestPAddr::new(dram_bytes.get().saturating_sub(2));
    assert_eq!(
        host.write_physical_bytes(near_end, &[1, 2, 3], hle),
        Err(HostMemoryError::PhysicalRangeOutOfBounds {
            paddr: near_end,
            len: ByteLen::new(3),
            dram_bytes,
        })
    );
    let mut oob_buf = [0_u8; 3];
    assert_eq!(
        host.read_physical_bytes(near_end, &mut oob_buf),
        Err(HostMemoryError::PhysicalRangeOutOfBounds {
            paddr: near_end,
            len: ByteLen::new(3),
            dram_bytes,
        })
    );
    assert_eq!(
        host.write_physical_bytes(GuestPAddr::new(u64::MAX), &[1], hle),
        Err(HostMemoryError::PhysicalRangeOverflow {
            paddr: GuestPAddr::new(u64::MAX),
            len: ByteLen::new(1),
        })
    );
    let mut ovf_buf = [0_u8; 1];
    assert_eq!(
        host.read_physical_bytes(GuestPAddr::new(u64::MAX), &mut ovf_buf),
        Err(HostMemoryError::PhysicalRangeOverflow {
            paddr: GuestPAddr::new(u64::MAX),
            len: ByteLen::new(1),
        })
    );
}

/// `[B2]` `write_physical_bytes` fails closed on `WriteLogFull` before mutating RAM, and both
/// `write_physical_bytes` and `read_physical_bytes` fail closed with `SessionClosing` when drained.
#[test]
fn write_and_read_physical_bytes_write_log_full_and_drained_fail_closed() {
    let host = HostMemory::new(
        small_config(2, 4, 1, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let hle = WriterId::HleService(0);
    host.register_writer(hle).unwrap();

    // WriteLogFull rejects second write before mutating RAM and increments counter.
    host.write_physical_bytes(GuestPAddr::new(0), &[0x11], hle)
        .unwrap();
    assert_eq!(
        host.write_physical_bytes(GuestPAddr::new(1), &[0x22], hle),
        Err(HostMemoryError::WriteLogFull { writer: hle })
    );
    assert_eq!(host.counters().write_log_full_rejections, 1);
    let mut verify = [0_u8; 2];
    host.read_physical_bytes(GuestPAddr::new(0), &mut verify)
        .unwrap();
    assert_eq!(verify, [0x11, 0x00]);
    let _ = drain_entries(&host);

    // Drained session fails closed for both empty and non-empty reads and writes.
    host.begin_shutdown();
    host.drain_and_close();
    assert_eq!(host.admission_state(), AdmissionState::Drained);
    assert_eq!(
        host.write_physical_bytes(GuestPAddr::new(0), &[], hle),
        Err(HostMemoryError::SessionClosing)
    );
    assert_eq!(
        host.write_physical_bytes(GuestPAddr::new(0), &[0x33], hle),
        Err(HostMemoryError::SessionClosing)
    );
    assert_eq!(
        host.read_physical_bytes(GuestPAddr::new(0), &mut []),
        Err(HostMemoryError::SessionClosing)
    );
    let mut drained_buf = [0_u8; 1];
    assert_eq!(
        host.read_physical_bytes(GuestPAddr::new(0), &mut drained_buf),
        Err(HostMemoryError::SessionClosing)
    );
    assert_eq!(host.counters().shutdown_rejected_ops, 4);
}

/// The memory of a save state arrives from several threads, zeros write over what the start of the
/// session left, and pages that nothing was written to stay untouched both ways.
#[test]
fn memory_of_a_save_state_comes_back_from_several_threads() {
    let host = HostMemory::new(
        small_config(64, 4, 8, 2),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let hle = WriterId::HleService(0);
    host.register_writer(hle).unwrap();
    let at = |page: u64| GuestPAddr::new(page * PAGE);
    let page = usize::try_from(PAGE).unwrap();
    host.write_physical_bytes(at(5), &[9; 100], hle).unwrap();
    host.drain_write_log(|_| std::ops::ControlFlow::Continue(()))
        .unwrap();
    std::thread::scope(|scope| {
        for first in 0..4_u8 {
            let host = &host;
            scope.spawn(move || {
                for n in (first..32).step_by(4) {
                    // Every third one is zero, and so is the page from before.
                    let bytes = vec![n; page];
                    let src = (n % 3 != 2).then_some(&bytes[..]);
                    host.restore_physical_bytes(at(n.into()), ByteLen::new(PAGE), src)
                        .unwrap();
                }
            });
        }
    });
    let mut all = vec![1; page * 64];
    assert!(host.read_physical_written(at(0), &mut all).unwrap());
    let mut exact = vec![2; page * 64];
    host.read_physical_bytes(at(0), &mut exact).unwrap();
    assert!(all == exact);
    for (n, got) in all.chunks(page).enumerate() {
        let expected = if n < 32 && n % 3 != 2 { n } else { 0 };
        assert!(got.iter().all(|&byte| usize::from(byte) == expected), "{n}");
    }
    // Across the border between written pages and others, and not from the start of a page.
    let mut some = vec![1; page * 2];
    assert!(
        host.read_physical_written(GuestPAddr::new(30 * PAGE + 8), &mut some)
            .unwrap()
    );
    assert!(some == all[30 * page + 8..32 * page + 8]);
    assert!(!host.read_physical_written(at(40), &mut some).unwrap());
    assert!(some.iter().all(|&byte| byte == 0));
    // A page of zeros that nobody wrote is still one that nobody wrote.
    assert!(
        !host
            .read_physical_written(at(2), &mut some[..page])
            .unwrap()
    );
    let beyond = at(63);
    assert!(host.read_physical_written(beyond, &mut some).is_err());
    assert!(
        host.restore_physical_bytes(beyond, ByteLen::new(2 * PAGE), None)
            .is_err()
    );
    assert!(
        host.restore_physical_bytes(at(1), ByteLen::new(PAGE), Some(&[1]))
            .is_err()
    );
}

/// `[B2]` `write_physical_bytes` triggers GPU producer land-first outside `SessionCoherenceGate`
/// when writing across an overlapping physical page, and fails closed on retry exhaustion.
#[test]
fn write_physical_bytes_triggers_gpu_producer_land_first_outside_gate() {
    let p1 = GuestPAddr::new(PAGE);
    let hle = WriterId::HleService(0);
    let owner = ProducerOwner::Buffer(make_buffer_handle(77));
    let gate_was_free = Arc::new(AtomicBool::new(false));
    let gate_free_cb = Arc::clone(&gate_was_free);
    let host_slot: HookHostSlot = Arc::new(Mutex::new(None));
    let host_slot_cb = Arc::clone(&host_slot);

    let lander = HookLander::new(move |req| {
        let host = host_slot_cb.lock().unwrap().clone().unwrap();
        gate_free_cb.store(host.try_lock_gate_free(), Ordering::SeqCst);
        let ticket = host
            .with_ledger_mut(|l| {
                let epoch = l.current_content_epoch();
                build_readback_ticket(
                    l,
                    owner,
                    &[ReadbackRange {
                        paddr: GuestPAddr::new(req.page.get().saturating_mul(PAGE)),
                        len: ByteLen::new(PAGE),
                        staging_offset: ByteLen::ZERO,
                    }],
                    req.work_seq,
                    req.fence_seq,
                    epoch,
                )
            })
            .unwrap()
            .unwrap();
        let staging = vec![0xAB_u8; usize::try_from(PAGE).unwrap()];
        host.commit_readback_landing(&ticket, req.fence_seq, &[], &staging)
            .unwrap();
        Ok(LandOutcome::Landed)
    });

    let host =
        Arc::new(HostMemory::new(small_config(4, 4, 8, 2), FlatGuestMap::new(), lander).unwrap());
    *host_slot.lock().unwrap() = Some(Arc::clone(&host));
    host.register_writer(hle).unwrap();

    host.with_ledger_mut(|l| {
        l.mark_gpu_producer(
            owner,
            p1,
            ByteLen::new(PAGE),
            WorkSeq::new(9),
            GpuFenceSeq::new(9),
        )
    })
    .unwrap()
    .unwrap();

    // Cross-page unaligned write overlapping page 0 tail and page 1 head triggers land-first.
    let write_paddr = GuestPAddr::new(PAGE.saturating_sub(2));
    let payload = [0x51, 0x52, 0x53, 0x54, 0x55, 0x56];
    host.write_physical_bytes(write_paddr, &payload, hle)
        .unwrap();
    assert!(gate_was_free.load(Ordering::SeqCst));
    assert_eq!(host.counters().land_first_retries, 1);

    // Verify landed bytes on untouched part of page 1 (0xAB) and overwritten subrange (payload).
    let mut out = [0_u8; 6];
    host.read_physical_bytes(write_paddr, &mut out).unwrap();
    assert_eq!(out, payload);
    let mut tail = [0_u8; 4];
    host.read_physical_bytes(GuestPAddr::new(PAGE.saturating_add(4)), &mut tail)
        .unwrap();
    assert_eq!(tail, [0xAB; 4]);

    let entries = drain_entries(&host);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries.first().map(|e| e.writer), Some(hle));
    assert_eq!(entries.first().map(|e| e.paddr), Some(write_paddr));
    assert_eq!(entries.first().map(|e| e.len), Some(ByteLen::new(6)));

    // A range with more producers than the limit lands them all: each one landed is progress.
    host.with_ledger_mut(|l| {
        for page in 0..4 {
            let seq = 10 + page;
            l.mark_gpu_producer(
                owner,
                GuestPAddr::new(page * PAGE),
                ByteLen::new(PAGE),
                WorkSeq::new(seq),
                GpuFenceSeq::new(seq),
            )
            .unwrap();
        }
    })
    .unwrap();
    let whole = ByteLen::new(4 * PAGE);
    host.kernel_zero_physical_range(
        GuestPAddr::new(0),
        whole,
        hle,
        KernelZeroKind::FreshAllocationZero,
    )
    .unwrap();
    assert_eq!(host.counters().land_first_retries, 5);
    assert_eq!(host.counters().max_revalidation_retries_exceeded, 0);

    // Retry exhaustion when GPU producer is never cleared fails closed with ReadbackFailed.
    let stuck_host = HostMemory::new(
        small_config(2, 4, 8, 2),
        FlatGuestMap::new(),
        HookLander::new(|_| Ok(LandOutcome::Landed)),
    )
    .unwrap();
    stuck_host.register_writer(hle).unwrap();
    stuck_host
        .with_ledger_mut(|l| {
            l.mark_gpu_producer(
                owner,
                GuestPAddr::new(0),
                ByteLen::new(PAGE),
                WorkSeq::new(1),
                GpuFenceSeq::new(1),
            )
        })
        .unwrap()
        .unwrap();
    assert_eq!(
        stuck_host.write_physical_bytes(GuestPAddr::new(0), &[0x99], hle),
        Err(HostMemoryError::CoherenceFault(
            CoherenceFaultKind::ReadbackFailed
        ))
    );
    assert_eq!(stuck_host.counters().max_revalidation_retries_exceeded, 1);
}

/// Lands a page and takes it again at once, as the commands of a busy GPU do while nobody keeps
/// them away.
#[derive(Default)]
struct BusyGpu {
    host: Mutex<Option<Arc<HostMemory<FlatGuestMap, Self>>>>,
    away: Arc<AtomicUsize>,
}

impl BusyGpu {
    fn take_page(host: &HostMemory<FlatGuestMap, Self>, page: PageIndex, seq: u64) {
        host.with_ledger_mut(|l| {
            l.mark_gpu_producer(
                ProducerOwner::Buffer(make_buffer_handle(77)),
                page.base_paddr().unwrap(),
                ByteLen::new(PAGE),
                WorkSeq::new(seq),
                GpuFenceSeq::new(seq),
            )
        })
        .unwrap()
        .unwrap();
    }
}

impl ProducerLander for BusyGpu {
    fn wait_and_land(&self, req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind> {
        let host = self.host.lock().unwrap().clone().unwrap();
        let ticket = host.with_ledger_mut(|l| {
            let epoch = l.current_content_epoch();
            let range = ReadbackRange {
                paddr: req.page.base_paddr().unwrap(),
                len: ByteLen::new(PAGE),
                staging_offset: ByteLen::ZERO,
            };
            let owner = ProducerOwner::Buffer(make_buffer_handle(77));
            build_readback_ticket(l, owner, &[range], req.work_seq, req.fence_seq, epoch)
        });
        let written = u8::try_from(req.work_seq.get()).unwrap();
        let staging = vec![written; usize::try_from(PAGE).unwrap()];
        host.commit_readback_landing(&ticket.unwrap().unwrap(), req.fence_seq, &[], &staging)
            .unwrap();
        if self.away.load(Ordering::SeqCst) == 0 {
            Self::take_page(&host, req.page, req.work_seq.get().saturating_add(1));
        }
        Ok(LandOutcome::Landed)
    }

    fn keep_producers_away(&self) -> Option<Box<dyn Send>> {
        struct Guard(Arc<AtomicUsize>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        self.away.fetch_add(1, Ordering::SeqCst);
        Some(Box::new(Guard(Arc::clone(&self.away))))
    }
}

#[test]
fn an_access_gets_through_while_the_gpu_takes_its_page_again_and_again() {
    let (va, w) = (GuestVAddr::new(0x60_0000), WriterId::CpuCore(0));
    let gpu = BusyGpu::default();
    let away = Arc::clone(&gpu.away);
    let host = HostMemory::new(small_config(4, 4, 8, 2), FlatGuestMap::new(), gpu);
    let host = Arc::new(host.unwrap());
    *host.lander().host.lock().unwrap() = Some(Arc::clone(&host));
    host.register_writer(w).unwrap();
    host.translator()
        .map_pages(va, GuestPAddr::new(0), 2, GuestPagePerms::READ_WRITE)
        .unwrap();
    let (first, second) = (PageIndex::new(0), PageIndex::new(1));
    BusyGpu::take_page(&host, first, 1);

    let mut got = [0_u8; 4];
    let mut view = host.open_producer_view(w).unwrap();
    view.read_bytes(va, &mut got).unwrap();
    assert_eq!(got, [2; 4], "what the last commands before the read wrote");
    let counters = host.counters();
    assert_eq!(counters.producers_kept_away, 1);
    assert_eq!(counters.land_first_retries, 2);
    assert_eq!(away.load(Ordering::SeqCst), 0, "only for that read");

    // Landing another page is progress, but landing the first one once more is not.
    BusyGpu::take_page(&host, first, 3);
    BusyGpu::take_page(&host, second, 3);
    let mut across = [0_u8; 8];
    view.read_bytes(GuestVAddr::new(va.get() + PAGE - 4), &mut across)
        .unwrap();
    assert_eq!(host.counters().producers_kept_away, 2);
    assert_eq!(away.load(Ordering::SeqCst), 0);
    drop(view);
    *host.lander().host.lock().unwrap() = None;
}

/// `#47 [B4]` concurrent registration of `WriterId::CpuCore(0)` and `WriterId::HleService(0)` with
/// two distinct `HostMemoryAccessGuard`s writing CPU data, TLS, IPC B-buffer, user mutex, and
/// `READ_ONLY` `time` shared memory cleanly with zero `WriterMismatch`/`UnknownWriter`.
#[test]
fn concurrent_cpu_core_and_hle_service_guards_write_without_mismatch() {
    let host = HostMemory::new(
        small_config(6, 4, 16, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let cpu = WriterId::CpuCore(0);
    let hle = WriterId::HleService(0);
    host.register_writer(cpu).unwrap();
    host.register_writer(hle).unwrap();

    let cpu_va = GuestVAddr::new(0x0010_0000);
    let tls_va = GuestVAddr::new(0x0020_0000);
    let bbuf_va = GuestVAddr::new(0x0030_0000);
    let mutex_va = GuestVAddr::new(0x0040_0000);
    let time_va = GuestVAddr::new(0x0050_0000);

    let cpu_paddr = GuestPAddr::new(0);
    let tls_paddr = GuestPAddr::new(PAGE);
    let bbuf_paddr = GuestPAddr::new(PAGE.saturating_mul(2));
    let mutex_paddr = GuestPAddr::new(PAGE.saturating_mul(3));
    let time_paddr = GuestPAddr::new(PAGE.saturating_mul(4));

    for (va, paddr, perms) in [
        (cpu_va, cpu_paddr, GuestPagePerms::READ_WRITE),
        (tls_va, tls_paddr, GuestPagePerms::READ_WRITE),
        (bbuf_va, bbuf_paddr, GuestPagePerms::READ_WRITE),
        (mutex_va, mutex_paddr, GuestPagePerms::READ_WRITE),
        (time_va, time_paddr, GuestPagePerms::READ_ONLY),
    ] {
        host.translator().map_pages(va, paddr, 1, perms).unwrap();
    }

    // Open both SPSC guards simultaneously — distinct writers never conflict.
    let mut cpu_guard = host.open_producer_view(cpu).unwrap();
    let mut hle_guard = host.open_producer_view(hle).unwrap();

    // Initialize `time` shmem page via `write_physical_bytes` despite guest `READ_ONLY` mapping.
    let time_page = vec![0x5A_u8; usize::try_from(PAGE).unwrap()];
    host.write_physical_bytes(time_paddr, &time_page, hle)
        .unwrap();

    // CPU writes guest data under `CpuCore(0)`.
    cpu_guard
        .write_bytes(cpu_va, cpu, &[0x10, 0x20, 0x30, 0x40])
        .unwrap();

    // HLE writes TLS, IPC B-buffer, and user-mutex word under `HleService(0)`.
    hle_guard
        .write_bytes(tls_va, hle, &[0xA1, 0xA2, 0xA3, 0xA4])
        .unwrap();
    hle_guard
        .write_bytes(bbuf_va, hle, &[0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6])
        .unwrap();
    hle_guard
        .write_bytes(mutex_va, hle, &0x4000_0001_u32.to_le_bytes())
        .unwrap();

    // Negative check: mismatched writer on `hle_guard` still fails closed.
    assert_eq!(
        hle_guard.write_bytes(tls_va, cpu, &[0xFF]),
        Err(GuestAccessError::CoherenceFault {
            addr: tls_va,
            len: ByteLen::new(1),
            kind: CoherenceFaultKind::UnknownWriter,
        })
    );

    // Guest can read `time` shmem page via `cpu_guard` and sees exact initialized bytes.
    let mut guest_time_head = [0_u8; 8];
    cpu_guard.read_bytes(time_va, &mut guest_time_head).unwrap();
    assert_eq!(guest_time_head, [0x5A; 8]);

    // `read_physical_bytes` matches every written region byte-for-byte.
    let mut check_cpu = [0_u8; 4];
    let mut check_tls = [0_u8; 4];
    let mut check_bbuf = [0_u8; 6];
    let mut check_mutex = [0_u8; 4];
    host.read_physical_bytes(cpu_paddr, &mut check_cpu).unwrap();
    host.read_physical_bytes(tls_paddr, &mut check_tls).unwrap();
    host.read_physical_bytes(bbuf_paddr, &mut check_bbuf)
        .unwrap();
    host.read_physical_bytes(mutex_paddr, &mut check_mutex)
        .unwrap();
    assert_eq!(check_cpu, [0x10, 0x20, 0x30, 0x40]);
    assert_eq!(check_tls, [0xA1, 0xA2, 0xA3, 0xA4]);
    assert_eq!(check_bbuf, [0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6]);
    assert_eq!(check_mutex, 0x4000_0001_u32.to_le_bytes());

    // `drain_write_log` confirms deterministic attribution per writer.
    let entries = drain_entries(&host);
    assert_eq!(entries.len(), 5);
    assert_eq!(
        entries
            .iter()
            .filter(|e| e.writer == cpu)
            .map(|e| (e.paddr, e.len))
            .collect::<Vec<_>>(),
        vec![(cpu_paddr, ByteLen::new(4))]
    );
    assert_eq!(
        entries
            .iter()
            .filter(|e| e.writer == hle)
            .map(|e| (e.paddr, e.len))
            .collect::<Vec<_>>(),
        vec![
            (time_paddr, ByteLen::new(PAGE)),
            (tls_paddr, ByteLen::new(4)),
            (bbuf_paddr, ByteLen::new(6)),
            (mutex_paddr, ByteLen::new(4)),
        ]
    );

    // Clean drop + unregister of both writers at session shutdown.
    drop(cpu_guard);
    drop(hle_guard);
    host.unregister_writer(cpu).unwrap();
    host.unregister_writer(hle).unwrap();
}

#[test]
fn w5b_shared_fastmem_physical_aliasing_and_dual_va_aliases() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(4));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    assert_eq!(
        arena.backing_mode(),
        FastmemBackingMode::SharedPhysicalBacking
    );
    assert!(arena.shares_physical_backing());
    assert!(!arena.active_fastmem_ptr().unwrap().is_null());

    // Map two distinct VAs (`va_a`, `va_b`) aliasing the same physical granule `paddr = gran`.
    let va_a = gran;
    let va_b = gran.saturating_mul(3);
    let paddr = gran;
    arena
        .map_physical_range(va_a, paddr, gran, VmProtect::ReadWrite)
        .unwrap();
    arena
        .map_physical_range(va_b, paddr, gran, VmProtect::ReadWrite)
        .unwrap();

    // Write via `DeviceMemory`, read via both fastmem VA aliases.
    let pattern_a = [0xDE, 0xAD, 0xBE, 0xEF, 0x11, 0x22, 0x33, 0x44];
    dev_mem
        .write_physical(GuestPAddr::new(paddr + 64), &pattern_a)
        .unwrap();
    let mut read_a = [0_u8; 8];
    let mut read_b = [0_u8; 8];
    arena.read_committed(va_a + 64, &mut read_a).unwrap();
    arena.read_committed(va_b + 64, &mut read_b).unwrap();
    assert_eq!(read_a, pattern_a);
    assert_eq!(read_b, pattern_a);

    // Write via `FastmemArena` at `va_b`, read back via `DeviceMemory` AND `va_a`.
    let pattern_b = [0xCA, 0xFE, 0xBA, 0xBE, 0x55, 0x66, 0x77, 0x88];
    arena.write_committed(va_b + 128, &pattern_b).unwrap();
    let mut read_phys = [0_u8; 8];
    dev_mem
        .read_physical(GuestPAddr::new(paddr + 128), &mut read_phys)
        .unwrap();
    assert_eq!(read_phys, pattern_b);
    arena.read_committed(va_a + 128, &mut read_a).unwrap();
    assert_eq!(read_a, pattern_b);

    let failures_before = arena_release_failures();
    drop(arena);
    drop(dev_mem);
    assert_eq!(arena_release_failures(), failures_before);
}

#[test]
fn w5b_shared_fastmem_partial_unmap_split_preserves_readonly_protection() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(4));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();

    // Map 3 contiguous granules `[gran, 4 * gran)` -> `[0, 3 * gran)` RW.
    let base_va = gran;
    let total_len = gran.saturating_mul(3);
    arena
        .map_physical_range(base_va, 0, total_len, VmProtect::ReadWrite)
        .unwrap();
    dev_mem
        .write_physical(GuestPAddr::new(0), &[0x11; 8])
        .unwrap();
    dev_mem
        .write_physical(GuestPAddr::new(gran.saturating_mul(2)), &[0x33; 8])
        .unwrap();

    // Set left and right kept sub-ranges to `ReadOnly` before splitting out the middle granule.
    arena
        .protect_range(base_va, hp.get(), VmProtect::ReadOnly)
        .unwrap();
    let right_va = base_va.saturating_add(gran.saturating_mul(2));
    arena
        .protect_range(right_va, hp.get(), VmProtect::ReadOnly)
        .unwrap();

    // Partial unmap of the middle granule splits the 3-granule view into left + right kept views.
    let mid_va = base_va.saturating_add(gran);
    arena.unmap_physical_range(mid_va, gran).unwrap();

    // Middle granule is now unmapped (`UncommittedRange`).
    let mut mid_buf = [0_u8; 4];
    assert!(matches!(
        arena.read_committed(mid_va, &mut mid_buf),
        Err(OsVmError::UncommittedRange { .. })
    ));

    // Left and right kept sub-ranges remain readable with exact bytes AND retain `ReadOnly`!
    let mut left_buf = [0_u8; 8];
    let mut right_buf = [0_u8; 8];
    arena.read_committed(base_va, &mut left_buf).unwrap();
    arena.read_committed(right_va, &mut right_buf).unwrap();
    assert_eq!(left_buf, [0x11; 8]);
    assert_eq!(right_buf, [0x33; 8]);

    assert!(matches!(
        arena.write_committed(base_va, &[0x99; 4]),
        Err(OsVmError::ProtectionViolation { .. })
    ));
    assert!(matches!(
        arena.write_committed(right_va, &[0x99; 4]),
        Err(OsVmError::ProtectionViolation { .. })
    ));

    // Upgrading kept right sub-range back to `ReadWrite` still succeeds (Windows `PAGE_READWRITE`
    // view maximum protection invariant).
    arena
        .protect_range(right_va, hp.get(), VmProtect::ReadWrite)
        .unwrap();
    arena.write_committed(right_va, &[0x77; 4]).unwrap();
    let mut verify_phys = [0_u8; 4];
    dev_mem
        .read_physical(GuestPAddr::new(gran.saturating_mul(2)), &mut verify_phys)
        .unwrap();
    assert_eq!(verify_phys, [0x77; 4]);

    let failures_before = arena_release_failures();
    drop(arena);
    drop(dev_mem);
    assert_eq!(arena_release_failures(), failures_before);
}

#[test]
fn w5b_shared_fastmem_unaligned_and_subgranularity_stay_no_access_cleanly() {
    let hp = probe_host_page_size().unwrap();
    let alloc_gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(4));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let gran = arena.view_granularity();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    assert!(host.fastmem_arena().is_some());
    assert!(!host.active_fastmem_arena_ptr().unwrap().is_null());

    // Map a misaligned / sub-granularity 4 KiB page (when gran > 4 KiB) or non-contiguous pair.
    let va_aligned = GuestVAddr::new(gran);
    let pa_aligned = GuestPAddr::new(gran);
    let va_partial = GuestVAddr::new(gran.saturating_mul(2));
    let pa_partial = GuestPAddr::new(gran.saturating_mul(2));
    let updates = [
        VaBackingUpdate {
            va_start: va_aligned,
            len: ByteLen::new(gran),
            mapping: Some((pa_aligned, GuestPagePerms::READ_WRITE)),
        },
        VaBackingUpdate {
            va_start: va_partial,
            len: ByteLen::new(GUEST_PAGE_SIZE),
            mapping: Some((pa_partial, GuestPagePerms::READ_WRITE)),
        },
    ];
    host.apply_va_backing_change(
        &[
            (pa_aligned, ByteLen::new(gran)),
            (pa_partial, ByteLen::new(GUEST_PAGE_SIZE)),
        ],
        &updates,
        MappingEpoch::new(1),
        |tr| {
            tr.prepare_map_pages(
                va_aligned,
                pa_aligned,
                gran / GUEST_PAGE_SIZE,
                GuestPagePerms::READ_WRITE,
            )
        },
        |_tr, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    // Aligned full granule is mapped and readable/writable in fastmem.
    arena.write_committed(va_aligned.get(), &[0xAB; 4]).unwrap();
    let mut check = [0_u8; 4];
    host.read_physical_bytes(pa_aligned, &mut check).unwrap();
    assert_eq!(check, [0xAB; 4]);

    // On platforms where `gran > 4 KiB`, the 4 KiB partial granule stays cleanly unmapped
    // (`UncommittedRange`); an unmapped granule also stays `UncommittedRange` cleanly.
    let mut partial_buf = [0_u8; 4];
    if gran > GUEST_PAGE_SIZE {
        assert!(matches!(
            arena.read_committed(va_partial.get(), &mut partial_buf),
            Err(OsVmError::UncommittedRange { .. })
        ));
    }
    assert!(matches!(
        arena.read_committed(gran.saturating_mul(3), &mut partial_buf),
        Err(OsVmError::UncommittedRange { .. })
    ));

    host.begin_shutdown();
    host.drain_and_close();
    assert_eq!(host.counters().fastmem_drain_failures, 0);
}

#[test]
fn w5b_shared_fastmem_ledger_armed_caps_readonly_and_cpu_trap_disarms_to_rw() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let cpu = WriterId::CpuCore(0);
    host.register_writer(cpu).unwrap();

    let va = GuestVAddr::new(gran);
    let pa = GuestPAddr::new(0);
    // Arm a GPU buffer write-watch on physical page 0 BEFORE mapping it into fastmem.
    host.with_ledger_mut(|ledger| {
        ledger.watch_write_ranges(
            ResourceOwner::Buffer(make_buffer_handle(51)),
            &[(pa, ByteLen::new(GUEST_PAGE_SIZE))],
        )
    })
    .unwrap()
    .unwrap();

    host.apply_va_backing_change(
        &[(pa, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va,
            len: ByteLen::new(gran),
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, GuestPagePerms::READ_WRITE),
        |_tr, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    // First host page is capped at `ReadOnly` because `PageLedger` page 0 is `Armed`!
    assert!(matches!(
        arena.write_committed(va.get(), &[0x42; 4]),
        Err(OsVmError::ProtectionViolation { .. })
    ));

    // CPU trap write transitions `Armed -> Quiet` and upgrades fastmem back to `ReadWrite`.
    {
        let mut guard = host.open_producer_view(cpu).unwrap();
        guard
            .write_bytes(va, cpu, &[0x42, 0x43, 0x44, 0x45])
            .unwrap();
    }
    arena
        .write_committed(va.get(), &[0x55, 0x66, 0x77, 0x88])
        .unwrap();
    let mut phys_check = [0_u8; 4];
    host.read_physical_bytes(pa, &mut phys_check).unwrap();
    assert_eq!(phys_check, [0x55, 0x66, 0x77, 0x88]);

    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    host.unregister_writer(cpu).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn w5b_shared_fastmem_drop_order_independence() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let failures_before = arena_release_failures();

    // Order 1: drop `DeviceMemory` before `FastmemArena`.
    {
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        arena
            .map_physical_range(gran, 0, gran, VmProtect::ReadWrite)
            .unwrap();
        dev_mem
            .write_physical(GuestPAddr::new(0), &[0xAA, 0xBB, 0xCC, 0xDD])
            .unwrap();
        drop(dev_mem);
        // Arena must still validly read/write the shared section after `DeviceMemory` dropped.
        let mut buf = [0_u8; 4];
        arena.read_committed(gran, &mut buf).unwrap();
        assert_eq!(buf, [0xAA, 0xBB, 0xCC, 0xDD]);
        arena
            .write_committed(gran, &[0x12, 0x34, 0x56, 0x78])
            .unwrap();
        arena.read_committed(gran, &mut buf).unwrap();
        assert_eq!(buf, [0x12, 0x34, 0x56, 0x78]);
        drop(arena);
    }

    // Order 2: drop `FastmemArena` before `DeviceMemory`.
    {
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
        arena
            .map_physical_range(gran, 0, gran, VmProtect::ReadWrite)
            .unwrap();
        arena
            .write_committed(gran, &[0x99, 0x88, 0x77, 0x66])
            .unwrap();
        drop(arena);
        // `DeviceMemory` must still validly read/write after `FastmemArena` dropped.
        let mut buf = [0_u8; 4];
        dev_mem.read_physical(GuestPAddr::new(0), &mut buf).unwrap();
        assert_eq!(buf, [0x99, 0x88, 0x77, 0x66]);
        drop(dev_mem);
    }

    assert_eq!(arena_release_failures(), failures_before);
}

#[test]
fn w5b_shared_fastmem_backing_vm_failure_latches_faulted() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();

    let va = GuestVAddr::new(gran);
    let pa = GuestPAddr::new(0);
    arena.set_inject_vm_failure_for_test(true);
    let err = host
        .apply_va_backing_change(
            &[(pa, ByteLen::new(gran))],
            &[VaBackingUpdate {
                va_start: va,
                len: ByteLen::new(gran),
                mapping: Some((pa, GuestPagePerms::READ_WRITE)),
            }],
            MappingEpoch::new(1),
            |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, GuestPagePerms::READ_WRITE),
            |_tr, prep| {
                let _ = prep.commit();
            },
        )
        .unwrap_err();
    assert_eq!(
        err,
        HostMemoryError::CoherenceFault(CoherenceFaultKind::Other)
    );
    assert!(host.is_fastmem_mirror_faulted());
    assert_eq!(host.counters().fastmem_vm_failures, 1);

    // Even after clearing fault injection, the mirror stays latched faulted.
    arena.set_inject_vm_failure_for_test(false);
    let err2 = host
        .apply_va_backing_change(
            &[(pa, ByteLen::new(gran))],
            &[VaBackingUpdate {
                va_start: va,
                len: ByteLen::new(gran),
                mapping: Some((pa, GuestPagePerms::READ_WRITE)),
            }],
            MappingEpoch::new(2),
            |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, GuestPagePerms::READ_WRITE),
            |_tr, prep| {
                let _ = prep.commit();
            },
        )
        .unwrap_err();
    assert_eq!(err2, HostMemoryError::FastmemMirrorFaulted);
}

#[test]
fn w5b_shared_fastmem_cpu_trap_vm_failure_latches_faulted() {
    let hp = probe_host_page_size().unwrap();
    // The test writes to two guest pages of one granule; Linux allocates in 4 KiB pages.
    let gran = probe_allocation_granularity()
        .unwrap()
        .max(GUEST_PAGE_SIZE * 2);
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let cpu = WriterId::CpuCore(0);
    host.register_writer(cpu).unwrap();

    let va = GuestVAddr::new(gran);
    let pa = GuestPAddr::new(0);
    host.with_ledger_mut(|ledger| {
        ledger.watch_write_ranges(
            ResourceOwner::Buffer(make_buffer_handle(52)),
            &[(pa, ByteLen::new(GUEST_PAGE_SIZE * 2))],
        )
    })
    .unwrap()
    .unwrap();
    host.apply_va_backing_change(
        &[(pa, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va,
            len: ByteLen::new(gran),
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, GuestPagePerms::READ_WRITE),
        |_tr, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();
    assert!(!host.is_fastmem_mirror_faulted());

    arena.set_inject_vm_failure_for_test(true);
    {
        let mut guard = host.open_producer_view(cpu).unwrap();
        guard
            .write_bytes(va, cpu, &[0x11, 0x22, 0x33, 0x44])
            .unwrap();
    }
    assert!(host.is_fastmem_mirror_faulted());
    assert_eq!(host.counters().fastmem_vm_failures, 1);

    arena.set_inject_vm_failure_for_test(false);
    // Page 1 was already Armed (`ReadOnly` in `prot_table`); while faulted, a CPU write to page 1
    // must NOT apply fastmem protection updates (`sync_shared_fastmem_for_physical_range` must
    // early-return when `faulted == true`).
    let updates_before = host.counters().fastmem_protection_updates;
    {
        let mut guard = host.open_producer_view(cpu).unwrap();
        guard
            .write_bytes(
                GuestVAddr::new(gran.saturating_add(GUEST_PAGE_SIZE)),
                cpu,
                &[0x55, 0x66, 0x77, 0x88],
            )
            .unwrap();
    }
    assert_eq!(host.counters().fastmem_protection_updates, updates_before);

    let err = host
        .apply_va_backing_change(
            &[(pa, ByteLen::new(gran))],
            &[VaBackingUpdate {
                va_start: va,
                len: ByteLen::new(gran),
                mapping: None,
            }],
            MappingEpoch::new(2),
            |tr| tr.prepare_unmap_pages(va, gran / GUEST_PAGE_SIZE),
            |_tr, prep| {
                let _ = prep.commit();
            },
        )
        .unwrap_err();
    assert_eq!(err, HostMemoryError::FastmemMirrorFaulted);

    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    host.unregister_writer(cpu).unwrap();
}

#[test]
fn w5b_shared_fastmem_constructor_validation_and_drop_paths() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let gran_bits = gran.trailing_zeros();

    // Zero length and unaligned non-zero length must both be rejected.
    assert!(matches!(
        DeviceMemory::new_shared_with_fastmem(ByteLen::new(0), hp, 20),
        Err(HostMemoryError::InvalidDramSize { .. })
    ));
    assert!(matches!(
        DeviceMemory::new_shared_with_fastmem(ByteLen::new(GUEST_PAGE_SIZE + 1), hp, 20),
        Err(HostMemoryError::InvalidDramSize { .. })
    ));

    // Arena smaller than allocation granularity must fail (e.g. 4 KiB arena on 64 KiB Windows).
    if gran_bits > 12 {
        assert!(matches!(
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(gran), hp, gran_bits - 1),
            Err(HostMemoryError::AllocationFailed { .. })
        ));
    }

    let failures_before = arena_release_failures();

    // 1. Exact `arena_size == gran` with single full view `[0, gran)` (must not coalesce on Drop).
    {
        let (dev_mem, arena) =
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(gran), hp, gran_bits).unwrap();
        assert_eq!(arena.arena_size(), gran);
        arena
            .map_physical_range(0, 0, gran, VmProtect::ReadWrite)
            .unwrap();
        assert_eq!(arena.mapped_paddr_for_granule(0), Some(0));
        drop(arena);
        drop(dev_mem);
    }

    // 2. Empty shared arena (0 mapped views on Drop).
    {
        let (dev_mem, arena) =
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(gran), hp, gran_bits + 2).unwrap();
        assert_eq!(arena.mapped_paddr_for_granule(0), None);
        drop(arena);
        drop(dev_mem);
    }

    // 3. Partial-view shared arena (1 view `[0, gran)` inside `4 * gran` arena -> coalesces on Drop).
    {
        let (dev_mem, arena) =
            DeviceMemory::new_shared_with_fastmem(ByteLen::new(gran), hp, gran_bits + 2).unwrap();
        arena
            .map_physical_range(0, 0, gran, VmProtect::ReadWrite)
            .unwrap();
        drop(arena);
        drop(dev_mem);
    }

    assert_eq!(arena_release_failures(), failures_before);
}

#[test]
fn w5b_shared_fastmem_os_protects_mixed_subpages_splits_and_adjacent_views() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let pages_per_gran = usize::try_from(gran / hp.get()).unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(4));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 20).unwrap();

    // Map `[0, gran)` with mixed per-4KiB protections if multiple host pages fit in a granule.
    let mut mixed = vec![VmProtect::ReadWrite; pages_per_gran];
    if pages_per_gran >= 4 {
        mixed[0] = VmProtect::ReadOnly;
        mixed[1] = VmProtect::ReadWrite;
        mixed[2] = VmProtect::NoAccess;
        mixed[3] = VmProtect::ReadOnly;
    } else {
        mixed[0] = VmProtect::ReadOnly;
    }
    arena
        .map_physical_range_with_protects(0, 0, gran, &mixed)
        .unwrap();
    if let Some(p0) = arena.query_os_protect_for_test(0) {
        assert_eq!(p0, VmProtect::ReadOnly);
        if pages_per_gran >= 4 {
            assert_eq!(
                arena.query_os_protect_for_test(hp.get()),
                Some(VmProtect::ReadWrite)
            );
            assert_eq!(
                arena.query_os_protect_for_test(hp.get() * 2),
                Some(VmProtect::NoAccess)
            );
            assert_eq!(
                arena.query_os_protect_for_test(hp.get() * 3),
                Some(VmProtect::ReadOnly)
            );
        }
    }

    // Map adjacent view `[gran, 2 * gran)` -> `paddr = gran` and protect across the view boundary.
    arena
        .map_physical_range(gran, gran, gran, VmProtect::ReadWrite)
        .unwrap();
    assert_eq!(arena.mapped_paddr_for_granule(0), Some(0));
    assert_eq!(arena.mapped_paddr_for_granule(gran), Some(gran));
    arena
        .protect_range(0, gran.saturating_mul(2), VmProtect::ReadOnly)
        .unwrap();
    if let Some(p_adj) = arena.query_os_protect_for_test(gran) {
        assert_eq!(p_adj, VmProtect::ReadOnly);
    }

    // Unmapping `[0, gran)` must leave adjacent `[gran, 2 * gran)` mapped and readable.
    arena.unmap_physical_range(0, gran).unwrap();
    assert_eq!(arena.mapped_paddr_for_granule(0), None);
    assert_eq!(arena.mapped_paddr_for_granule(gran), Some(gran));
    arena.unmap_physical_range(gran, gran).unwrap();

    // Test left-only split, right-only split, and middle split with OS protection verification.
    arena
        .map_physical_range(gran, 0, gran.saturating_mul(3), VmProtect::ReadWrite)
        .unwrap();
    arena
        .protect_range(gran, hp.get(), VmProtect::ReadOnly)
        .unwrap();
    arena
        .protect_range(gran.saturating_mul(3), hp.get(), VmProtect::ReadOnly)
        .unwrap();
    // Middle split: unmap `[2*gran, 3*gran)`.
    arena
        .unmap_physical_range(gran.saturating_mul(2), gran)
        .unwrap();
    if let Some(p_left) = arena.query_os_protect_for_test(gran) {
        assert_eq!(p_left, VmProtect::ReadOnly);
    }
    if let Some(p_right) = arena.query_os_protect_for_test(gran.saturating_mul(3)) {
        assert_eq!(p_right, VmProtect::ReadOnly);
    }
    // Left-only split and right-only split on a fresh 2-granule view.
    arena
        .map_physical_range(
            gran.saturating_mul(4),
            0,
            gran.saturating_mul(2),
            VmProtect::ReadOnly,
        )
        .unwrap();
    arena
        .unmap_physical_range(gran.saturating_mul(4), gran)
        .unwrap();
    assert_eq!(arena.mapped_paddr_for_granule(gran.saturating_mul(4)), None);
    assert_eq!(
        arena.mapped_paddr_for_granule(gran.saturating_mul(5)),
        Some(gran)
    );
    if let Some(p_kept) = arena.query_os_protect_for_test(gran.saturating_mul(5)) {
        assert_eq!(p_kept, VmProtect::ReadOnly);
    }

    // Unmap `[0, gran)` when `[gran, 2*gran)` is ALREADY free (`coalesce_start == cut_start`,
    // `coalesce_end > cut_end`), then map `[0, 2*gran)` which requires right-coalescing!
    arena.unmap_physical_range(gran, gran).unwrap();
    arena
        .map_physical_range(0, 0, gran, VmProtect::ReadWrite)
        .unwrap();
    arena.unmap_physical_range(0, gran).unwrap();
    arena
        .map_physical_range(0, 0, gran.saturating_mul(2), VmProtect::ReadWrite)
        .unwrap();
    assert_eq!(arena.mapped_paddr_for_granule(0), Some(0));
    assert_eq!(arena.mapped_paddr_for_granule(gran), Some(gran));
    arena
        .unmap_physical_range(0, gran.saturating_mul(2))
        .unwrap();

    drop(arena);
    drop(dev_mem);
}

#[test]
fn w5b_shared_fastmem_prevalidation_edges() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let arena_bits = gran.trailing_zeros() + 2;
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) =
        DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, arena_bits).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();

    let bad_cases = [
        (
            VaBackingUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(0),
                mapping: None,
            },
            HostMemoryError::EmptyPhysicalRange,
        ),
        (
            VaBackingUpdate {
                va_start: GuestVAddr::new(1),
                len: ByteLen::new(GUEST_PAGE_SIZE),
                mapping: None,
            },
            HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(1),
                len: ByteLen::new(GUEST_PAGE_SIZE),
            },
        ),
        (
            VaBackingUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(GUEST_PAGE_SIZE + 1),
                mapping: None,
            },
            HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(0),
                len: ByteLen::new(GUEST_PAGE_SIZE + 1),
            },
        ),
        (
            VaBackingUpdate {
                va_start: GuestVAddr::new(arena.arena_size()),
                len: ByteLen::new(GUEST_PAGE_SIZE),
                mapping: None,
            },
            HostMemoryError::PhysicalRangeOutOfBounds {
                paddr: GuestPAddr::new(arena.arena_size()),
                len: ByteLen::new(GUEST_PAGE_SIZE),
                dram_bytes: ByteLen::new(arena.arena_size()),
            },
        ),
        (
            VaBackingUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(GUEST_PAGE_SIZE),
                mapping: Some((GuestPAddr::new(1), GuestPagePerms::READ_WRITE)),
            },
            HostMemoryError::MisalignedPhysicalRange {
                paddr: GuestPAddr::new(1),
                len: ByteLen::new(GUEST_PAGE_SIZE),
            },
        ),
        (
            VaBackingUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(GUEST_PAGE_SIZE),
                mapping: Some((
                    GuestPAddr::new(dram_bytes.get()),
                    GuestPagePerms::READ_WRITE,
                )),
            },
            HostMemoryError::PhysicalRangeOutOfBounds {
                paddr: GuestPAddr::new(dram_bytes.get()),
                len: ByteLen::new(GUEST_PAGE_SIZE),
                dram_bytes,
            },
        ),
    ];
    for (bad, expected) in bad_cases {
        let res =
            host.apply_va_backing_change(&[], &[bad], MappingEpoch::new(1), |_| Ok(()), |_, ()| {});
        assert_eq!(res, Err(expected));
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "Exercises boundary remap, reprotect, Armed->Quiet STXR disarm, and misaligned PA eligibility in one shared fastmem fixture."
)]
#[test]
fn w5b_shared_fastmem_remap_eligibility_and_exclusive_disarm() {
    let hp = probe_host_page_size().unwrap();
    let alloc_gran = probe_allocation_granularity().unwrap();
    let arena_bits = alloc_gran.trailing_zeros() + 2;
    let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(2));
    let (dev_mem, arena) =
        DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, arena_bits).unwrap();
    let gran = arena.view_granularity();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let cpu = WriterId::CpuCore(0);
    host.register_writer(cpu).unwrap();

    // Exact boundary VA (`arena_size - gran`) -> `dram_bytes - gran` succeeds, and remapping
    // same VA to `paddr = 0` switches the aliased physical page.
    let va_end_gran = GuestVAddr::new(arena.arena_size() - gran);
    let pa0 = GuestPAddr::new(0);
    let pa1 = GuestPAddr::new(gran);
    host.write_physical_bytes(pa0, &[0x11; 4], cpu).unwrap();
    host.write_physical_bytes(pa1, &[0x22; 4], cpu).unwrap();

    host.apply_va_backing_change(
        &[(pa1, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va_end_gran,
            len: ByteLen::new(gran),
            mapping: Some((pa1, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| {
            tr.prepare_map_pages(
                va_end_gran,
                pa1,
                gran / GUEST_PAGE_SIZE,
                GuestPagePerms::READ_WRITE,
            )
        },
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();
    let mut buf = [0_u8; 4];
    arena.read_committed(va_end_gran.get(), &mut buf).unwrap();
    assert_eq!(buf, [0x22; 4]);

    // Remap same VA to `pa0` with `READ_ONLY`, then re-protect same `pa0` to `READ_WRITE`.
    host.apply_va_backing_change(
        &[(pa0, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va_end_gran,
            len: ByteLen::new(gran),
            mapping: Some((pa0, GuestPagePerms::READ_ONLY)),
        }],
        MappingEpoch::new(2),
        |tr| {
            tr.prepare_map_pages(
                va_end_gran,
                pa0,
                gran / GUEST_PAGE_SIZE,
                GuestPagePerms::READ_ONLY,
            )
        },
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();
    arena.read_committed(va_end_gran.get(), &mut buf).unwrap();
    assert_eq!(buf, [0x11; 4]);
    if let Some(p) = arena.query_os_protect_for_test(va_end_gran.get()) {
        assert_eq!(p, VmProtect::ReadOnly);
    }

    // Arm write-watch on `pa0`, re-protect to `READ_WRITE` (capped at `ReadOnly` while Armed),
    // then run an exclusive write (`STXR`) to verify `Armed -> Quiet` upgrades fastmem to RW!
    host.with_ledger_mut(|l| {
        l.watch_write_ranges(
            ResourceOwner::Buffer(make_buffer_handle(53)),
            &[(pa0, ByteLen::new(GUEST_PAGE_SIZE))],
        )
    })
    .unwrap()
    .unwrap();
    host.apply_va_backing_change(
        &[(pa0, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va_end_gran,
            len: ByteLen::new(gran),
            mapping: Some((pa0, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(3),
        |tr| {
            tr.prepare_map_pages(
                va_end_gran,
                pa0,
                gran / GUEST_PAGE_SIZE,
                GuestPagePerms::READ_WRITE,
            )
        },
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();
    if let Some(p) = arena.query_os_protect_for_test(va_end_gran.get()) {
        assert_eq!(p, VmProtect::ReadOnly);
    }
    {
        let mut adapter = HostCpuMemoryAdapter::new(&host, 0, 100, 19_200_000).unwrap();
        let old = adapter.read_exclusive_u32(va_end_gran).unwrap();
        assert!(
            adapter
                .write_exclusive_u32(va_end_gran, 0x3333_3333, old)
                .unwrap()
        );
    }
    if let Some(p) = arena.query_os_protect_for_test(va_end_gran.get()) {
        assert_eq!(p, VmProtect::ReadWrite);
    }

    // Non-granule-aligned `paddr` (`GUEST_PAGE_SIZE`) stays cleanly unmapped when `gran > 4 KiB`.
    if gran > GUEST_PAGE_SIZE {
        let va_mis = GuestVAddr::new(0);
        let pa_mis = GuestPAddr::new(GUEST_PAGE_SIZE);
        host.apply_va_backing_change(
            &[(pa_mis, ByteLen::new(gran))],
            &[VaBackingUpdate {
                va_start: va_mis,
                len: ByteLen::new(gran),
                mapping: Some((pa_mis, GuestPagePerms::READ_WRITE)),
            }],
            MappingEpoch::new(4),
            |_| Ok(()),
            |_, ()| {},
        )
        .unwrap();
        assert_eq!(arena.mapped_paddr_for_granule(0), None);
    }

    // Batch with non-adjacent VA maps (`0 -> pa0`, `2*gran -> pa1`) AND adjacent VA maps with
    // non-contiguous PAs (`0 -> pa1`, `gran -> pa0`) AND non-adjacent unmaps (`0`, `2*gran`
    // while `gran` stays mapped) verifies coalescing conditions do not over-merge.
    host.apply_va_backing_change(
        &[],
        &[
            VaBackingUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(gran),
                mapping: Some((pa0, GuestPagePerms::READ_WRITE)),
            },
            VaBackingUpdate {
                va_start: GuestVAddr::new(gran.saturating_mul(2)),
                len: ByteLen::new(gran),
                mapping: Some((pa1, GuestPagePerms::READ_WRITE)),
            },
        ],
        MappingEpoch::new(5),
        |_| Ok(()),
        |_, ()| {},
    )
    .unwrap();
    assert_eq!(arena.mapped_paddr_for_granule(0), Some(pa0.get()));
    assert_eq!(arena.mapped_paddr_for_granule(gran), None);
    assert_eq!(
        arena.mapped_paddr_for_granule(gran.saturating_mul(2)),
        Some(pa1.get())
    );

    host.apply_va_backing_change(
        &[],
        &[
            VaBackingUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(gran),
                mapping: Some((pa1, GuestPagePerms::READ_WRITE)),
            },
            VaBackingUpdate {
                va_start: GuestVAddr::new(gran),
                len: ByteLen::new(gran),
                mapping: Some((pa0, GuestPagePerms::READ_WRITE)),
            },
        ],
        MappingEpoch::new(6),
        |_| Ok(()),
        |_, ()| {},
    )
    .unwrap();
    assert_eq!(arena.mapped_paddr_for_granule(0), Some(pa1.get()));
    assert_eq!(arena.mapped_paddr_for_granule(gran), Some(pa0.get()));

    host.apply_va_backing_change(
        &[],
        &[
            VaBackingUpdate {
                va_start: GuestVAddr::new(0),
                len: ByteLen::new(gran),
                mapping: None,
            },
            VaBackingUpdate {
                va_start: GuestVAddr::new(gran.saturating_mul(2)),
                len: ByteLen::new(gran),
                mapping: None,
            },
        ],
        MappingEpoch::new(7),
        |_| Ok(()),
        |_, ()| {},
    )
    .unwrap();
    assert_eq!(arena.mapped_paddr_for_granule(0), None);
    assert_eq!(arena.mapped_paddr_for_granule(gran), Some(pa0.get()));
    assert_eq!(arena.mapped_paddr_for_granule(gran.saturating_mul(2)), None);

    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    host.unregister_writer(cpu).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

/// `#84 [B1]`: `PhysicalExclusiveMonitor` lock-free `active_count`, `granule_to_guest_page`,
/// returning-prev/cleared helpers, deduplication, and `snapshot_reserved_pages`.
#[test]
fn w5d_exclusive_monitor_active_count_granule_pages_and_returning_helpers() {
    let mon = PhysicalExclusiveMonitor::new(4);
    assert!(!mon.has_active_reservations());
    assert_eq!(mon.active_count(), 0);
    assert_eq!(mon.snapshot_reserved_pages(), Vec::new());
    assert_eq!(mon.clear_core_returning_prev(0), None);
    assert_eq!(
        mon.invalidate_physical_range_returning_cleared(GuestPAddr::new(0x1000), ByteLen::new(64)),
        Vec::new()
    );
    mon.clear_all();
    assert_eq!(mon.active_count(), 0);

    // `granule_to_guest_page` maps 64-byte granule indices to 4 KiB physical pages.
    assert_eq!(
        PhysicalExclusiveMonitor::granule_to_guest_page(0),
        PageIndex::new(0)
    );
    assert_eq!(
        PhysicalExclusiveMonitor::granule_to_guest_page(63),
        PageIndex::new(0)
    );
    assert_eq!(
        PhysicalExclusiveMonitor::granule_to_guest_page(64),
        PageIndex::new(1)
    );
    assert_eq!(
        PhysicalExclusiveMonitor::granule_to_guest_page(
            PhysicalExclusiveMonitor::granule_for_paddr(GuestPAddr::new(0x2040))
        ),
        PageIndex::new(2)
    );

    // Marking core 0 transitions active_count 0 -> 1; replacing on core 0 keeps active_count == 1
    // and returns the previous 4 KiB page.
    assert_eq!(
        mon.mark_granule_returning_prev(0, GuestPAddr::new(0x1000)),
        Some(None)
    );
    assert!(mon.has_active_reservations());
    assert_eq!(mon.active_count(), 1);
    assert_eq!(
        mon.mark_granule_returning_prev(0, GuestPAddr::new(0x2080)),
        Some(Some(PageIndex::new(1)))
    );
    assert_eq!(mon.active_count(), 1);
    assert_eq!(
        mon.mark_granule_returning_prev(99, GuestPAddr::new(0)),
        None
    );
    assert_eq!(mon.active_count(), 1);

    // Core 1 reserves another granule on the SAME page (page 2): active_count == 2, snapshot dedups.
    assert_eq!(
        mon.mark_granule_returning_prev(1, GuestPAddr::new(0x20C0)),
        Some(None)
    );
    assert_eq!(mon.active_count(), 2);
    assert_eq!(mon.snapshot_reserved_pages(), vec![PageIndex::new(2)]);

    // Invalidating both granules on page 2 returns deduplicated `[PageIndex::new(2)]` and drops
    // `active_count` back to 0.
    assert_eq!(
        mon.invalidate_physical_range_returning_cleared(GuestPAddr::new(0x2080), ByteLen::new(128)),
        vec![PageIndex::new(2)]
    );
    assert!(!mon.has_active_reservations());
    assert_eq!(mon.active_count(), 0);
    assert_eq!(mon.snapshot_reserved_pages(), Vec::new());

    // `check_and_clear_on_commit` updates `active_count` on both mismatch fail and valid commit.
    assert!(mon.mark_granule(0, GuestPAddr::new(0x1000)));
    assert!(mon.mark_granule(1, GuestPAddr::new(0x1000)));
    assert_eq!(mon.active_count(), 2);
    assert!(!mon.check_and_clear_on_commit(0, GuestPAddr::new(0x2000), ByteLen::new(4)));
    assert_eq!(mon.active_count(), 1);
    assert!(mon.mark_granule(0, GuestPAddr::new(0x1000)));
    assert_eq!(mon.active_count(), 2);
    assert!(mon.check_and_clear_on_commit(0, GuestPAddr::new(0x1000), ByteLen::new(4)));
    assert_eq!(mon.active_count(), 0);

    // `commit_segments_with_lock`: mismatch fail clears local core's old page; commit clears local
    // + overlapping remote core's page.
    assert!(mon.mark_granule(0, GuestPAddr::new(0x1000)));
    assert!(mon.mark_granule(1, GuestPAddr::new(0x3000)));
    let seg_page3 = [crate::GuestMappedSegment {
        paddr: GuestPAddr::new(0x3000),
        len: ByteLen::new(4),
        perms: GuestPagePerms::READ_WRITE,
    }];
    let res: Result<(bool, Vec<PageIndex>), ()> =
        mon.commit_segments_with_lock(0, &seg_page3, || Ok(true));
    assert_eq!(res, Ok((false, vec![PageIndex::new(1)])));
    assert_eq!(mon.active_count(), 1);

    assert!(mon.mark_granule(0, GuestPAddr::new(0x3000)));
    assert_eq!(mon.active_count(), 2);
    let res_commit: Result<(bool, Vec<PageIndex>), ()> =
        mon.commit_segments_with_lock(0, &seg_page3, || Ok(true));
    assert_eq!(res_commit, Ok((true, vec![PageIndex::new(3)])));
    assert_eq!(mon.active_count(), 0);

    // `clear_core_returning_prev` and `clear_all` maintain `active_count`.
    assert!(mon.mark_granule(0, GuestPAddr::new(0x1000)));
    assert!(mon.mark_granule(1, GuestPAddr::new(0x2000)));
    assert_eq!(mon.active_count(), 2);
    assert_eq!(mon.clear_core_returning_prev(0), Some(PageIndex::new(1)));
    assert_eq!(mon.active_count(), 1);
    assert_eq!(mon.clear_core_returning_prev(0), None);
    assert_eq!(mon.active_count(), 1);
    mon.clear_all();
    assert_eq!(mon.active_count(), 0);
}

/// A page that the GPU is done with, seen by a core, with host pages of `host_page` bytes.
struct LeftClosed {
    host: HostMemory<FlatGuestMap, NoopProducerLander>,
    arena: Arc<FastmemArena>,
    at: u64,
    host_page: u64,
    seq: std::cell::Cell<u64>,
}

impl LeftClosed {
    fn new(host_page: u64) -> Self {
        // The system under the test keeps its own pages, which shows each one that is passed over.
        let hp = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap();
        let dram_bytes = ByteLen::new(gran.saturating_mul(2));
        let bits = gran.trailing_zeros().saturating_add(3);
        let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, bits).unwrap();
        let cfg = HostMemoryConfig {
            dram_bytes,
            host_page_size: HostPageSize::new(host_page).unwrap(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 4,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        };
        let (map, lander) = (FlatGuestMap::new(), NoopProducerLander);
        let host = HostMemory::mirrored(cfg, dev_mem, map, lander, Arc::clone(&arena)).unwrap();
        for writer in [0, 1]
            .map(WriterId::CpuCore)
            .into_iter()
            .chain([WriterId::HleService(0)])
        {
            host.register_writer(writer).unwrap();
        }
        let (va, pa) = (GuestVAddr::new(gran), GuestPAddr::new(gran));
        let perms = GuestPagePerms::READ_WRITE;
        host.apply_va_backing_change(
            &[(pa, ByteLen::new(gran))],
            &[VaBackingUpdate {
                va_start: va,
                len: ByteLen::new(gran),
                mapping: Some((pa, perms)),
            }],
            MappingEpoch::new(1),
            |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, perms),
            |_, prep| {
                let _ = prep.commit();
            },
        )
        .unwrap();
        Self {
            host,
            arena,
            at: gran,
            host_page,
            seq: std::cell::Cell::new(0),
        }
    }

    /// The card writes sevens to a whole host page, and brings them to memory.
    fn close(&self) {
        let seq = self.seq.get().saturating_add(1);
        self.seq.set(seq);
        let (work, fence) = (WorkSeq::new(seq), GpuFenceSeq::new(seq));
        let image = make_image_handle(85);
        let (pa, len) = (GuestPAddr::new(self.at), ByteLen::new(0x4000));
        (self.host)
            .mark_image_producer_physical_ranges(image, &[(pa, len)], fence, work)
            .unwrap();
        let ticket = (self.host)
            .with_ledger_mut(|ledger| {
                let range = ReadbackRange {
                    paddr: pa,
                    len,
                    staging_offset: ByteLen::ZERO,
                };
                let epoch = ledger.current_content_epoch();
                let owner = ProducerOwner::Image(image);
                build_readback_ticket(ledger, owner, &[range], work, fence, epoch).unwrap()
            })
            .unwrap();
        (self.host)
            .commit_readback_landing(&ticket, fence, &[], &[7; 0x4000])
            .unwrap();
        assert!(!self.is_open());
    }

    /// Whether native code gets to all of the host page.
    fn is_open(&self) -> bool {
        let pages = (self.at..self.at.saturating_add(self.host_page)).step_by(PAGE_LEN);
        let open = Some(VmProtect::ReadWrite);
        pages
            .map(|page| self.arena.query_os_protect_for_test(page))
            .all(|protect| protect == open)
    }
}

#[test]
fn whatever_the_guest_does_opens_the_whole_host_page_that_was_left_closed() {
    const SEVENS: u32 = 0x0707_0707;
    for host_page in [0x1000, 0x4000] {
        let page = LeftClosed::new(host_page);
        let writer = WriterId::CpuCore(1);
        let mut core = HostCpuMemoryAdapter::new(&page.host, 0, 1000, 19_200_000).unwrap();
        let mut kernel = page.host.open_producer_view(writer).unwrap();
        let word = GuestVAddr::new(page.at);
        // In the last part of a host page of four.
        let last = GuestVAddr::new(page.at + host_page - 4);
        let opens = |access: &mut dyn FnMut()| {
            page.close();
            access();
            assert!(page.is_open());
        };
        opens(&mut || assert_eq!(core.read_u32(last), Ok(SEVENS)));
        opens(&mut || assert_eq!(core.write_u32(last, 1), Ok(())));
        opens(&mut || assert_eq!(kernel.atomic_load_u32(word), Ok(SEVENS)));
        let sevens = u64::from_le_bytes([7; 8]);
        opens(&mut || assert_eq!(kernel.atomic_load_u64(word), Ok(sevens)));
        for (expected, swapped) in [(1, Err(SEVENS)), (SEVENS, Ok(SEVENS))] {
            opens(&mut || {
                let got = kernel.atomic_compare_exchange_u32(word, writer, expected, 2);
                assert_eq!(got, Ok(swapped));
            });
        }
        // Nobody has reserved the word.
        opens(&mut || assert_eq!(core.write_exclusive_u32(word, 2, SEVENS), Ok(false)));
    }
}

#[test]
fn what_no_guest_address_asks_for_leaves_the_page_closed_and_the_next_read_right() {
    let page = LeftClosed::new(0x1000);
    page.close();
    let (pa, service) = (GuestPAddr::new(page.at), WriterId::HleService(0));
    (page.host)
        .write_physical_bytes(pa, &[9; 4], service)
        .unwrap();
    assert!(!page.is_open());
    let mut core = HostCpuMemoryAdapter::new(&page.host, 0, 1000, 19_200_000).unwrap();
    assert_eq!(core.read_u32(GuestVAddr::new(page.at)), Ok(0x0909_0909));
    assert!(page.is_open());
}

/// Native code finds a page that it may write as open as the ledger says. One that stays closed
/// costs a trip to the host for each access, for the rest of the session.
#[test]
fn a_write_by_physical_address_opens_the_watched_page_for_native_code() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) =
        DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, gran.trailing_zeros() + 3).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let service = WriterId::HleService(0);
    host.register_writer(service).unwrap();
    let (va, pa, perms) = (
        GuestVAddr::new(gran),
        GuestPAddr::new(gran),
        GuestPagePerms::READ_WRITE,
    );
    host.apply_va_backing_change(
        &[(pa, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va,
            len: ByteLen::new(gran),
            mapping: Some((pa, perms)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, perms),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();
    let is_open = || {
        arena
            .query_os_protect_for_test(va.get())
            .is_none_or(|protect| protect == VmProtect::ReadWrite)
    };
    let is_open_after = |write: &dyn Fn()| {
        let _ = host
            .arm_ro_and_snapshot_physical_pages(&[(pa, ByteLen::new(16))])
            .unwrap();
        assert!(!is_open());
        write();
        is_open()
    };
    assert!(is_open_after(&|| {
        host.write_physical_bytes(pa, &[7; 16], service).unwrap();
    }));
    assert!(is_open_after(&|| {
        let (page, kind) = (
            ByteLen::new(GUEST_PAGE_SIZE),
            KernelZeroKind::HeapGrowthZero,
        );
        host.kernel_zero_physical_range(pa, page, service, kind)
            .unwrap();
    }));
}

/// `#84 [B1]`: Exclusive reservation fastmem write-watch arms `ReadOnly` across primary and alias
/// VAs, caps newly mapped aliases and reprotects while reserved, preserves `ReadOnly` across
/// `Armed -> Quiet` while reserved, and restores `ReadWrite` on commit, fail, `clear_exclusive`,
/// page switch, and all physical invalidation paths.
#[expect(
    clippy::too_many_lines,
    reason = "Exercises the full shared-fastmem exclusive write-watch lifecycle across aliases, reprotects, Armed->Quiet, and every invalidation path."
)]
#[test]
fn w5d_shared_fastmem_exclusive_write_watch_aliases_reprotect_armed_and_restoration() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let arena_bits = gran.trailing_zeros() + 3;
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) =
        DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, arena_bits).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let w0 = WriterId::CpuCore(0);
    let w1 = WriterId::CpuCore(1);
    let hle = WriterId::HleService(0);
    host.register_writer(w0).unwrap();
    host.register_writer(w1).unwrap();
    host.register_writer(hle).unwrap();

    let pa0 = GuestPAddr::new(0);
    let pa1 = GuestPAddr::new(gran);
    let va_primary = GuestVAddr::new(gran);
    let va_alias1 = GuestVAddr::new(gran.saturating_mul(2));
    let va_alias2 = GuestVAddr::new(gran.saturating_mul(3));
    let va_other = GuestVAddr::new(gran.saturating_mul(4));

    let map_gran = |va: GuestVAddr, pa: GuestPAddr, perms: GuestPagePerms, epoch: u64| {
        host.apply_va_backing_change(
            &[(pa, ByteLen::new(gran))],
            &[VaBackingUpdate {
                va_start: va,
                len: ByteLen::new(gran),
                mapping: Some((pa, perms)),
            }],
            MappingEpoch::new(epoch),
            |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, perms),
            |_, prep| {
                let _ = prep.commit();
            },
        )
        .unwrap();
    };

    map_gran(va_primary, pa0, GuestPagePerms::READ_WRITE, 1);
    map_gran(va_alias1, pa0, GuestPagePerms::READ_WRITE, 2);
    map_gran(va_other, pa1, GuestPagePerms::READ_WRITE, 3);

    let assert_prot = |va: GuestVAddr, expected: VmProtect| {
        if let Some(actual) = arena.query_os_protect_for_test(va.get()) {
            assert_eq!(actual, expected, "unexpected OS protect at {va:?}");
        }
    };

    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);
    assert_prot(va_other, VmProtect::ReadWrite);

    let mut cpu0 = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();
    let mut cpu1 = HostCpuMemoryAdapter::new(&host, 1, 1000, 19_200_000).unwrap();

    // 1. Zero-reservation fast-path on `clear_exclusive`: zero protection updates.
    let updates_before = host.counters().fastmem_protection_updates;
    cpu0.clear_exclusive();
    assert_eq!(host.counters().fastmem_protection_updates, updates_before);

    // 2. `read_exclusive` arms `ReadOnly` on BOTH primary VA and alias VA, leaving `va_other` RW.
    let v = cpu0.read_exclusive_u32(va_primary).unwrap();
    assert_eq!(v, 0);
    assert_prot(va_primary, VmProtect::ReadOnly);
    assert_prot(va_alias1, VmProtect::ReadOnly);
    assert_prot(va_other, VmProtect::ReadWrite);

    // 3. Mapping a NEW alias (`va_alias2 -> pa0`) while reserved MUST cap it to `ReadOnly`!
    map_gran(va_alias2, pa0, GuestPagePerms::READ_WRITE, 4);
    assert_prot(va_alias2, VmProtect::ReadOnly);

    // 4. Reprotecting `va_primary` to `READ_WRITE` while reserved MUST stay capped at `ReadOnly`!
    map_gran(va_primary, pa0, GuestPagePerms::READ_WRITE, 5);
    assert_prot(va_primary, VmProtect::ReadOnly);

    // 5. `clear_exclusive` restores `ReadWrite` on primary + both aliases.
    cpu0.clear_exclusive();
    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);
    assert_prot(va_alias2, VmProtect::ReadWrite);

    // 6. `write_exclusive` commit (`Ok(true)`) restores `ReadWrite` on primary + aliases.
    let v = cpu0.read_exclusive_u32(va_primary).unwrap();
    assert_prot(va_primary, VmProtect::ReadOnly);
    assert_prot(va_alias1, VmProtect::ReadOnly);
    assert!(cpu0.write_exclusive_u32(va_primary, 42, v).unwrap());
    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);

    // 7. `write_exclusive` fail (`Ok(false)` via expected mismatch) restores `ReadWrite`!
    let _ = cpu0.read_exclusive_u32(va_primary).unwrap();
    assert_prot(va_primary, VmProtect::ReadOnly);
    assert!(!cpu0.write_exclusive_u32(va_primary, 99, 0xDEAD).unwrap());
    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);

    // 8. Switching core 0's reservation to `va_other` restores `va_primary` to RW and arms `va_other`.
    let _ = cpu0.read_exclusive_u32(va_primary).unwrap();
    assert_prot(va_primary, VmProtect::ReadOnly);
    assert_prot(va_other, VmProtect::ReadWrite);
    let _ = cpu0.read_exclusive_u32(va_other).unwrap();
    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);
    assert_prot(va_other, VmProtect::ReadOnly);
    cpu0.clear_exclusive();
    assert_prot(va_other, VmProtect::ReadWrite);

    // 9. Multi-core reservations on different 64B granules of the SAME 4 KiB page + `Armed -> Quiet`:
    //    Arm ledger on `pa0`, reserve granule 0 on core 0 and granule 1 on core 1.
    //    Write to granule 2 (`+128`) triggers `Armed -> Quiet`, but page MUST remain `ReadOnly`
    //    while core 0 and core 1 still hold reservations!
    host.with_ledger_mut(|l| {
        l.watch_write_ranges(
            ResourceOwner::Buffer(make_buffer_handle(84)),
            &[(pa0, ByteLen::new(GUEST_PAGE_SIZE))],
        )
    })
    .unwrap()
    .unwrap();
    let _ = cpu0.read_exclusive_u32(va_primary).unwrap();
    let _ = cpu1
        .read_exclusive_u32(GuestVAddr::new(va_primary.get() + 64))
        .unwrap();
    assert_prot(va_primary, VmProtect::ReadOnly);
    cpu1.write_u32(GuestVAddr::new(va_primary.get() + 128), 7)
        .unwrap();
    // Ledger is now Quiet, but both reservations are still active -> stays ReadOnly!
    assert_prot(va_primary, VmProtect::ReadOnly);
    assert_prot(va_alias1, VmProtect::ReadOnly);
    // Clear core 0 -> core 1 still holds a reservation on pa0 -> stays ReadOnly!
    cpu0.clear_exclusive();
    assert_prot(va_primary, VmProtect::ReadOnly);
    // Invalidating write via `write_u32` on granule 1 clears core 1 -> restores ReadWrite!
    cpu0.write_u32(GuestVAddr::new(va_primary.get() + 64), 8)
        .unwrap();
    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);

    // 10. `write_physical_bytes` invalidation restores `ReadWrite`.
    let _ = cpu0.read_exclusive_u32(va_primary).unwrap();
    assert_prot(va_primary, VmProtect::ReadOnly);
    host.write_physical_bytes(pa0, &[1, 2, 3, 4], hle).unwrap();
    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);

    // 11. `kernel_zero_physical_range` invalidation restores `ReadWrite`.
    let _ = cpu0.read_exclusive_u32(va_primary).unwrap();
    assert_prot(va_primary, VmProtect::ReadOnly);
    host.kernel_zero_physical_range(
        pa0,
        ByteLen::new(GUEST_PAGE_SIZE),
        hle,
        KernelZeroKind::FreshAllocationZero,
    )
    .unwrap();
    assert_prot(va_primary, VmProtect::ReadWrite);
    assert_prot(va_alias1, VmProtect::ReadWrite);

    // 12. `commit_readback_landing` ends the reservation. The page of the producer that has gone
    //     stays closed until the CPU wants it.
    let _ = cpu0.read_exclusive_u32(va_other).unwrap();
    assert_prot(va_other, VmProtect::ReadOnly);
    let image = make_image_handle(85);
    let owner = ProducerOwner::Image(image);
    let land = |seq: u64, byte: u8| {
        let (work, fence) = (WorkSeq::new(seq), GpuFenceSeq::new(seq));
        host.mark_image_producer_physical_ranges(image, &[(pa1, ByteLen::new(64))], fence, work)
            .unwrap();
        let ticket = host
            .with_ledger_mut(|l| {
                let epoch = l.current_content_epoch();
                let range = ReadbackRange {
                    paddr: pa1,
                    len: ByteLen::new(64),
                    staging_offset: ByteLen::ZERO,
                };
                build_readback_ticket(l, owner, &[range], work, fence, epoch).unwrap()
            })
            .unwrap();
        host.commit_readback_landing(&ticket, fence, &[], &[byte; 64])
            .unwrap();
    };
    land(1, 0x5A);
    assert_eq!(host.exclusive_monitor().active_count(), 0);
    assert_prot(va_other, VmProtect::NoAccess);
    let count = || {
        let counters = host.counters();
        (counters.pages_left_closed, counters.pages_opened_for_cpu)
    };
    assert_eq!(count(), (1, 0));

    // 13. A producer that comes back before the CPU looks changes no protection at all.
    let updates_before = host.counters().fastmem_protection_updates;
    land(2, 0x6B);
    assert_prot(va_other, VmProtect::NoAccess);
    assert_eq!(host.counters().fastmem_protection_updates, updates_before);
    assert_eq!(count(), (2, 0));

    // 14. A read opens the page, and so does a write.
    assert_eq!(cpu0.read_u32(va_other).unwrap(), 0x6B6B_6B6B);
    assert_prot(va_other, VmProtect::ReadWrite);
    assert_eq!(count(), (2, 1));
    land(3, 0x7C);
    assert_prot(va_other, VmProtect::NoAccess);
    cpu0.write_u32(va_other, 9).unwrap();
    assert_prot(va_other, VmProtect::ReadWrite);
    assert_eq!(cpu0.read_u32(va_other).unwrap(), 9);
    let after = GuestVAddr::new(va_other.get() + 4);
    assert_eq!(cpu0.read_u32(after).unwrap(), 0x7C7C_7C7C);

    drop(cpu0);
    drop(cpu1);
    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    host.unregister_writer(w0).unwrap();
    host.unregister_writer(w1).unwrap();
    host.unregister_writer(hle).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

/// `#84 [B1]`: Fail closed when arming the fastmem write-watch fails during `read_exclusive`:
/// `exclusive_monitor` MUST NOT retain an unguarded reservation on a writable fastmem page.
#[test]
fn w5d_shared_fastmem_exclusive_write_watch_fail_closed_on_vm_failure() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let arena_bits = gran.trailing_zeros() + 2;
    let dram_bytes = ByteLen::new(gran);
    let (dev_mem, arena) =
        DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, arena_bits).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 2,
        write_log_capacity_per_writer: 32,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let w0 = WriterId::CpuCore(0);
    host.register_writer(w0).unwrap();

    let pa0 = GuestPAddr::new(0);
    let va0 = GuestVAddr::new(gran);
    host.apply_va_backing_change(
        &[(pa0, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va0,
            len: ByteLen::new(gran),
            mapping: Some((pa0, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va0, pa0, gran / GUEST_PAGE_SIZE, GuestPagePerms::READ_WRITE),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    let mut cpu0 = HostCpuMemoryAdapter::new(&host, 0, 1000, 19_200_000).unwrap();

    // Inject OS VM failure during `read_exclusive_u32`: MUST fail closed with HostArenaFault,
    // latch `is_fastmem_mirror_faulted()`, increment `fastmem_vm_failures`, AND clear core 0's
    // reservation so no unguarded reservation remains!
    arena.set_inject_vm_failure_for_test(true);
    let err = cpu0.read_exclusive_u32(va0).unwrap_err();
    assert_eq!(err.kind, MemoryFaultKind::HostArenaFault);
    assert!(host.is_fastmem_mirror_faulted());
    assert_eq!(host.counters().fastmem_vm_failures, 1);
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);
    assert_eq!(host.exclusive_monitor().active_count(), 0);

    // Subsequent `read_exclusive_u32` after faulted latch MUST also fail closed with no reservation.
    arena.set_inject_vm_failure_for_test(false);
    let err2 = cpu0.read_exclusive_u32(va0).unwrap_err();
    assert_eq!(err2.kind, MemoryFaultKind::HostArenaFault);
    assert_eq!(host.exclusive_monitor().reservation_of(0), None);
    assert_eq!(host.exclusive_monitor().active_count(), 0);

    drop(cpu0);
    host.unregister_writer(w0).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn access_guard_translate_guest_range_returns_physical_segments_and_rejects_unmapped() {
    let tr = FlatGuestMap::new();
    let host = HostMemory::new(small_config(4, 2, 16, 1), tr, NoopProducerLander).unwrap();
    let w = WriterId::HleService(0);
    host.register_writer(w).unwrap();

    let va0 = GuestVAddr::new(0x10_0000);
    let pa0 = GuestPAddr::new(PAGE);
    let pa1 = GuestPAddr::new(3 * PAGE);
    let _ = host
        .translator()
        .prepare_map_pages(va0, pa0, 1, GuestPagePerms::READ_WRITE)
        .unwrap()
        .commit();
    let _ = host
        .translator()
        .prepare_map_pages(
            GuestVAddr::new(va0.get() + PAGE),
            pa1,
            1,
            GuestPagePerms::READ_WRITE,
        )
        .unwrap()
        .commit();

    let guard = host.open_producer_view(w).unwrap();
    let mut segs = Vec::new();
    let epoch = guard
        .translate_guest_range(
            GuestVAddr::new(va0.get() + 0x100),
            ByteLen::new(PAGE),
            &mut segs,
        )
        .unwrap();
    assert!(epoch.get() >= 1);
    assert_eq!(segs.len(), 2);
    assert_eq!(segs[0].paddr, GuestPAddr::new(pa0.get() + 0x100));
    assert_eq!(segs[0].len, ByteLen::new(PAGE - 0x100));
    assert_eq!(segs[1].paddr, pa1);
    assert_eq!(segs[1].len, ByteLen::new(0x100));

    // Unmapped range fails closed without panicking.
    let err = guard
        .translate_guest_range(GuestVAddr::new(0x50_0000), ByteLen::new(64), &mut segs)
        .unwrap_err();
    assert!(matches!(err, GuestAccessError::Unmapped { .. }));

    drop(guard);
    host.unregister_writer(w).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn w30_fastmem_callback_cause_counters_and_split_count() {
    let hp = probe_host_page_size().unwrap();
    let alloc_gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(4));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let gran = arena.view_granularity();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let cpu = WriterId::CpuCore(0);
    host.register_writer(cpu).unwrap();

    // Arm write-watch on page 2 (PA = 2*gran) before mapping so it is ReadOnly in FastmemArena.
    let va_armed = GuestVAddr::new(gran.saturating_mul(2));
    let pa_armed = GuestPAddr::new(gran.saturating_mul(2));
    host.with_ledger_mut(|l| {
        l.watch_write_ranges(
            ResourceOwner::Buffer(make_buffer_handle(91)),
            &[(pa_armed, ByteLen::new(GUEST_PAGE_SIZE))],
        )
    })
    .unwrap()
    .unwrap();

    // Map 3 contiguous 4 KiB granules [0, 3*gran) in both FlatGuestMap and FastmemArena,
    // plus a 4th granule [3*gran, 4*gran) ONLY in FlatGuestMap (unmapped in FastmemArena).
    let va_base = GuestVAddr::new(0);
    let pa_base = GuestPAddr::new(0);
    let pages_per_gran = gran / GUEST_PAGE_SIZE;
    host.apply_va_backing_change(
        &[],
        &[VaBackingUpdate {
            va_start: va_base,
            len: ByteLen::new(gran.saturating_mul(3)),
            mapping: Some((pa_base, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| {
            tr.prepare_map_pages(
                va_base,
                pa_base,
                pages_per_gran.saturating_mul(4),
                GuestPagePerms::READ_WRITE,
            )
        },
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    // Unmap the middle granule [gran, 2*gran) to force a placeholder split on Windows.
    host.apply_va_backing_change(
        &[],
        &[VaBackingUpdate {
            va_start: GuestVAddr::new(gran),
            len: ByteLen::new(gran),
            mapping: None,
        }],
        MappingEpoch::new(2),
        |_| Ok(()),
        |_, ()| {},
    )
    .unwrap();
    #[cfg(windows)]
    assert_eq!(host.counters().fastmem_splits, 1);

    {
        let mut adapter = HostCpuMemoryAdapter::new(&host, 0, 100, 19_200_000).unwrap();
        // 1. Unmapped in FastmemArena (VA = 3*gran):
        let va_unmapped = GuestVAddr::new(gran.saturating_mul(3));
        adapter.write_u32(va_unmapped, 0x1122_3344).unwrap();
        assert_eq!(adapter.read_u32(va_unmapped).unwrap(), 0x1122_3344);

        // 2. Protected in FastmemArena (VA = 2*gran, Armed -> ReadOnly):
        adapter.write_u32(va_armed, 0x5566_7788).unwrap();

        // 3. Marked/permitting in FastmemArena (VA = 0, ReadWrite):
        adapter.write_u32(va_base, 0x99AA_BBCC).unwrap();
        assert_eq!(adapter.read_u32(va_base).unwrap(), 0x99AA_BBCC);

        // 4. Cross-page access straddling ReadWrite page 0 and Unmapped fastmem view 1 (`gran - 2`, 4 B):
        let va_cross_unmapped = GuestVAddr::new(gran.saturating_sub(2));
        let _ = adapter.read_u32(va_cross_unmapped).unwrap();
        assert_eq!(
            host.classify_fastmem_callback(va_cross_unmapped, ByteLen::new(4), false),
            Some(crate::fastmem::FastmemAccessCause::Unmapped)
        );
    }

    let c = host.counters();
    // The reads of pages that nobody watches or holds need no gate, and are not counted here.
    assert_eq!(c.fastmem_cb_unmapped, 2);
    assert_eq!(c.fastmem_cb_protected, 1);
    assert_eq!(c.fastmem_cb_marked, 1);

    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    host.unregister_writer(cpu).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn w30_shared_fastmem_direct_write_is_marked_dirty_on_map_and_zeroed_by_kernel_zero() {
    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let hle = WriterId::HleService(0);
    host.register_writer(hle).unwrap();

    let va = GuestVAddr::new(gran);
    let pa = GuestPAddr::new(0);
    host.apply_va_backing_change(
        &[(pa, ByteLen::new(gran))],
        &[VaBackingUpdate {
            va_start: va,
            len: ByteLen::new(gran),
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, gran / GUEST_PAGE_SIZE, GuestPagePerms::READ_WRITE),
        |_tr, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    // Direct fastmem write bypasses `DeviceMemory::write_physical`; mapping must have marked `pa` dirty.
    arena.write_committed(va.get(), &[0xCD; 64]).unwrap();
    let mut check = [0_u8; 64];
    host.read_physical_bytes(pa, &mut check).unwrap();
    assert_eq!(check, [0xCD; 64]);

    // Subsequent `kernel_zero_physical_range` (`zero_physical`) must zero the fastmem-written pages.
    host.kernel_zero_physical_range(pa, ByteLen::new(gran), hle, KernelZeroKind::HeapGrowthZero)
        .unwrap();
    host.read_physical_bytes(pa, &mut check).unwrap();
    assert_eq!(check, [0_u8; 64]);

    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    host.unregister_writer(hle).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn w30_zero_physical_keeps_rw_fastmem_page_dirty_for_subsequent_zero() {
    let hp = probe_host_page_size().unwrap();
    let dram_bytes = ByteLen::new(
        probe_allocation_granularity()
            .unwrap()
            .max(hp.get())
            .saturating_mul(2),
    );
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let hle = WriterId::HleService(0);
    host.register_writer(hle).unwrap();

    let va = GuestVAddr::new(0);
    let pa = GuestPAddr::new(0);
    let page_len = ByteLen::new(GUEST_PAGE_SIZE);
    host.apply_va_backing_change(
        &[(pa, page_len)],
        &[VaBackingUpdate {
            va_start: va,
            len: page_len,
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, 1, GuestPagePerms::READ_WRITE),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    // First zero on active RW fastmem page must keep the page dirty.
    host.kernel_zero_physical_range(pa, page_len, hle, KernelZeroKind::HeapGrowthZero)
        .unwrap();
    // Simulate a direct JIT fastmem store after the first zero.
    arena
        .write_committed(va.get(), &[0xDE, 0xAD, 0xBE, 0xEF])
        .unwrap();
    // Second zero must NOT skip the page and must zero the JIT-written bytes back to 0.
    host.kernel_zero_physical_range(pa, page_len, hle, KernelZeroKind::HeapGrowthZero)
        .unwrap();

    let mut check = [0xFFu8; 4];
    host.read_physical_bytes(pa, &mut check).unwrap();
    assert_eq!(check, [0_u8; 4]);

    let _ = host.drain_write_log(|_| ControlFlow::Continue(()));
    host.unregister_writer(hle).unwrap();
    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn apply_va_mapping_change_rejects_shared_physical_fastmem() {
    let hp = probe_host_page_size().unwrap();
    let dram_bytes = ByteLen::new(
        probe_allocation_granularity()
            .unwrap()
            .max(hp.get())
            .saturating_mul(2),
    );
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();

    let va = GuestVAddr::new(0);
    let pa = GuestPAddr::new(0);
    let page_len = ByteLen::new(GUEST_PAGE_SIZE);
    let err = host
        .apply_va_mapping_change(
            &[(pa, page_len)],
            &[VaProtectionUpdate {
                va_start: va,
                len: page_len,
                perms: Some(GuestPagePerms::READ_WRITE),
            }],
            MappingEpoch::new(1),
            |tr| tr.prepare_map_pages(va, pa, 1, GuestPagePerms::READ_WRITE),
            |_, prep| {
                let _ = prep.commit();
            },
        )
        .unwrap_err();
    assert_eq!(err, HostMemoryError::FastmemSharedBackingUnsupported);

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn lote3b_arm_ro_and_snapshot_arms_fastmem_readonly_and_records_epochs() {
    let hp = probe_host_page_size().unwrap();
    let alloc_gran = probe_allocation_granularity().unwrap().max(GUEST_PAGE_SIZE);
    let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();

    let va = GuestVAddr::new(arena.view_granularity());
    let pa = GuestPAddr::new(arena.view_granularity());
    let page_len = ByteLen::new(GUEST_PAGE_SIZE);
    host.apply_va_backing_change(
        &[(pa, page_len)],
        &[VaBackingUpdate {
            va_start: va,
            len: page_len,
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, 1, GuestPagePerms::READ_WRITE),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();
    assert_eq!(
        arena.classify_access(va.get(), 4, true),
        crate::fastmem::FastmemAccessCause::Marked
    );

    let stamps = host
        .arm_ro_and_snapshot_physical_pages(&[(pa, page_len)])
        .unwrap();
    let expected_page = PageIndex::new(pa.get() / GUEST_PAGE_SIZE);
    assert_eq!(stamps.len(), 1);
    assert_eq!(stamps[0].0, expected_page);
    assert_eq!(
        arena.classify_access(va.get(), 4, true),
        crate::fastmem::FastmemAccessCause::Protected
    );
    let ledger_state = host
        .with_ledger_mut(|l| l.page_snapshot(expected_page).unwrap().protection_state)
        .unwrap();
    assert_eq!(ledger_state, PageProtectionState::Armed);
    assert!(host.validate_physical_page_epochs(&stamps));

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn lote3b_validate_physical_page_epochs_detects_cpu_write_and_rearms() {
    let hp = probe_host_page_size().unwrap();
    let alloc_gran = probe_allocation_granularity().unwrap().max(GUEST_PAGE_SIZE);
    let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 24).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();

    let va = GuestVAddr::new(arena.view_granularity());
    let pa = GuestPAddr::new(arena.view_granularity());
    let page_len = ByteLen::new(GUEST_PAGE_SIZE);
    host.apply_va_backing_change(
        &[(pa, page_len)],
        &[VaBackingUpdate {
            va_start: va,
            len: page_len,
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, 1, GuestPagePerms::READ_WRITE),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    let stamps = host
        .arm_ro_and_snapshot_physical_pages(&[(pa, page_len)])
        .unwrap();
    let epoch0 = host.global_write_epoch();
    assert!(host.validate_physical_page_epochs(&stamps));

    {
        let mut guard = host.open_producer_view(writer).unwrap();
        guard
            .write_bytes(va, writer, &[0xAA, 0xBB, 0xCC, 0xDD])
            .unwrap();
    }
    assert!(host.global_write_epoch() > epoch0);
    assert!(!host.validate_physical_page_epochs(&stamps));

    let expected_page = PageIndex::new(pa.get() / GUEST_PAGE_SIZE);
    let ledger_state = host
        .with_ledger_mut(|l| l.page_snapshot(expected_page).unwrap().protection_state)
        .unwrap();
    assert_eq!(ledger_state, PageProtectionState::Quiet);

    let stamps2 = host
        .arm_ro_and_snapshot_physical_pages(&[(pa, page_len)])
        .unwrap();
    assert_ne!(stamps2[0].1, stamps[0].1);
    assert!(host.validate_physical_page_epochs(&stamps2));

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn an_image_may_have_written_ranges_that_overlap() {
    let host = HostMemory::new(
        HostMemoryConfig {
            dram_bytes: ByteLen::new(64 * 1024),
            host_page_size: host_page_4k(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 4,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        },
        FlatGuestMap::new(),
        HookLander::new(|_| Err(CoherenceFaultKind::ReadbackFailed)),
    )
    .unwrap();
    let range = |page: u64, pages: u64| {
        let start = GuestPAddr::new(page * GUEST_PAGE_SIZE);
        (start, ByteLen::new(pages * GUEST_PAGE_SIZE))
    };
    // In no order, one of them within another, one that goes on where that ends, and one alone.
    host.mark_image_producer_physical_ranges(
        make_image_handle(3),
        &[
            range(10, 1),
            range(2, 1),
            range(4, 2),
            range(1, 4),
            range(3, 0),
        ],
        GpuFenceSeq::new(5),
        WorkSeq::new(1),
    )
    .unwrap();
    let state_of = |page| {
        host.with_ledger_mut(|l| {
            l.page_snapshot(PageIndex::new(page))
                .unwrap()
                .protection_state
        })
        .unwrap()
    };
    let written: Vec<u64> = (0..12)
        .filter(|&page| state_of(page) == PageProtectionState::Producer)
        .collect();
    assert_eq!(written, [1, 2, 3, 4, 5, 10]);
}

/// Rearming after a landing runs inside the lander callback: a sibling producer sharing a page must
/// defer the rearm (counted) instead of calling the lander again (self-deadlock in FE, page shared
/// by two dirty resident surfaces).
#[test]
fn try_arm_ro_defers_on_live_producer_without_landing() {
    let land_calls = Arc::new(AtomicUsize::new(0));
    let land_calls_cb = Arc::clone(&land_calls);
    let lander = HookLander::new(move |_| {
        land_calls_cb.fetch_add(1, Ordering::SeqCst);
        Err(CoherenceFaultKind::ReadbackFailed)
    });
    let host = HostMemory::new(
        HostMemoryConfig {
            dram_bytes: ByteLen::new(64 * 1024),
            host_page_size: host_page_4k(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 4,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        },
        FlatGuestMap::new(),
        lander,
    )
    .unwrap();
    let page_len = ByteLen::new(GUEST_PAGE_SIZE);
    let producer_pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let clean_pa = GuestPAddr::new(3 * GUEST_PAGE_SIZE);
    host.mark_image_producer_physical_ranges(
        make_image_handle(3),
        &[(producer_pa, ByteLen::new(64))],
        GpuFenceSeq::new(5),
        WorkSeq::new(1),
    )
    .unwrap();

    let deferred = host
        .try_arm_ro_and_snapshot_physical_pages(&[(clean_pa, page_len), (producer_pa, page_len)])
        .unwrap();
    assert_eq!(deferred, None);
    assert_eq!(land_calls.load(Ordering::SeqCst), 0);
    assert_eq!(host.counters().arm_ro_deferred_live_producer, 1);
    assert_eq!(
        host.with_ledger_mut(|l| l
            .page_snapshot(producer_pa.page_index())
            .unwrap()
            .protection_state)
            .unwrap(),
        PageProtectionState::Producer
    );

    let armed = host
        .try_arm_ro_and_snapshot_physical_pages(&[(clean_pa, page_len)])
        .unwrap()
        .unwrap();
    assert_eq!(armed.len(), 1);
    assert_eq!(armed[0].0, clean_pa.page_index());
    assert_eq!(host.counters().arm_ro_deferred_live_producer, 1);
    assert_eq!(
        host.with_ledger_mut(|l| l
            .page_snapshot(clean_pa.page_index())
            .unwrap()
            .protection_state)
            .unwrap(),
        PageProtectionState::Armed
    );
    assert_eq!(land_calls.load(Ordering::SeqCst), 0);
}

#[test]
fn small_images_of_one_page_do_not_land_each_other() {
    let land_calls = Arc::new(AtomicUsize::new(0));
    let land_calls_cb = Arc::clone(&land_calls);
    let host = HostMemory::new(
        HostMemoryConfig {
            dram_bytes: ByteLen::new(64 * 1024),
            host_page_size: host_page_4k(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 4,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        },
        FlatGuestMap::new(),
        HookLander::new(move |_| {
            land_calls_cb.fetch_add(1, Ordering::SeqCst);
            Err(CoherenceFaultKind::ReadbackFailed)
        }),
    )
    .unwrap();
    let level = |index: u64| {
        (
            GuestPAddr::new(GUEST_PAGE_SIZE + index * 512),
            ByteLen::new(512),
        )
    };
    let draw = |index: u32, seq: u64| {
        host.advance_image_producer_work_seq(
            make_image_handle(index + 1),
            &[level(u64::from(index))],
            GpuFenceSeq::new(seq),
            WorkSeq::new(seq),
        )
        .unwrap();
    };

    draw(0, 1);
    let stamps = host
        .arm_ro_and_snapshot_physical_pages(&[level(1)])
        .unwrap();
    assert_eq!(land_calls.load(Ordering::SeqCst), 0);
    assert!(host.validate_physical_page_epochs(&stamps));

    // The first level is drawn again, then a third one: only the bytes of the second matter to it,
    // but a producer that was not there before ends its stamp without the page changing protection.
    let epoch = host.region_write_epoch_for_ranges(&[level(1)]);
    draw(0, 2);
    assert!(host.validate_physical_page_epochs(&stamps));
    assert_eq!(host.region_write_epoch_for_ranges(&[level(1)]), epoch);
    draw(1, 3);
    assert!(!host.validate_physical_page_epochs(&stamps));
    assert_ne!(host.region_write_epoch_for_ranges(&[level(1)]), epoch);

    // Whoever asks for bytes that a producer holds still waits for them.
    assert!(
        host.arm_ro_and_snapshot_physical_pages(&[level(1)])
            .is_err()
    );
    assert_eq!(land_calls.load(Ordering::SeqCst), 1);
}

/// Whoever reads the number of a region and then how many writes began must not find a write in the
/// first that is not in the second: it would take that one for older than its own look at memory.
#[test]
fn a_region_never_counts_a_write_that_did_not_begin() {
    let host = HostMemory::new(
        HostMemoryConfig {
            dram_bytes: ByteLen::new(2 * 1024 * 1024),
            host_page_size: probe_host_page_size().unwrap(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 4,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        },
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();
    let page = GuestPAddr::new(0);
    let number = |epoch: Option<u64>| epoch.unwrap();
    let first = number(host.physical_region_write_epoch(0)) - host.begun_write_epoch();
    let since = [host.non_inline_write_epoch(), host.global_write_epoch()];
    let settled_first = host.settled_write_epoch();
    host.set_write_log_discard(true);
    std::thread::scope(|scope| {
        let guest = scope.spawn(|| {
            for round in 0..20_000_u32 {
                // Watched, so that the write moves the numbers of the watched pages, too.
                host.arm_ro_and_snapshot_physical_pages(&[(page, ByteLen::new(GUEST_PAGE_SIZE))])
                    .unwrap();
                host.write_physical_bytes(page, &round.to_le_bytes(), writer)
                    .unwrap();
            }
        });
        let mut last = 0;
        while !guest.is_finished() {
            let written = number(host.physical_region_write_epoch(0));
            assert!(written - first <= host.begun_write_epoch());
            let armed = number(host.physical_region_armed_invalidation_epoch(0));
            assert!(armed <= host.begun_armed_invalidation_epoch());
            // Each number that is read here moves after those that are read later.
            let settled = host.settled_write_epoch() - settled_first;
            let all = host.global_write_epoch() - since[1];
            let not_inline = host.non_inline_write_epoch() - since[0];
            let begun = host.begun_write_epoch() - settled_first;
            assert!(settled <= all && all <= not_inline && not_inline <= begun);
            assert!(armed >= last);
            last = armed;
        }
        assert!(last > 0);
        assert_eq!(host.settled_write_epoch(), host.begun_write_epoch());
    });
}

#[test]
fn o1_region_write_epoch_tracks_2mib_regions_independently() {
    let hp = probe_host_page_size().unwrap();
    let dram_bytes = ByteLen::new(6 * 1024 * 1024);
    let host = HostMemory::new(
        HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 4,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        },
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();

    // Empty, zero-length, and out-of-bounds ranges return 0 without panicking.
    assert_eq!(host.region_write_epoch_for_ranges(&[]), 0);
    assert_eq!(
        host.region_write_epoch_for_ranges(&[(GuestPAddr::new(0), ByteLen::new(0))]),
        0
    );
    assert_eq!(
        host.region_write_epoch_for_ranges(&[(
            GuestPAddr::new(64 * 1024 * 1024),
            ByteLen::new(4096)
        )]),
        0
    );

    let reg_a = [(GuestPAddr::new(0), ByteLen::new(4096))];
    let reg_b = [(GuestPAddr::new(2 * 1024 * 1024), ByteLen::new(4096))];
    let reg_c = [(GuestPAddr::new(4 * 1024 * 1024), ByteLen::new(4096))];

    // Distinct-region deduplication: two subranges in region A match one combined range in region A.
    assert_eq!(
        host.region_write_epoch_for_ranges(&[
            (GuestPAddr::new(0), ByteLen::new(4096)),
            (GuestPAddr::new(4096), ByteLen::new(4096)),
        ]),
        host.region_write_epoch_for_ranges(&[(GuestPAddr::new(0), ByteLen::new(8192))])
    );

    let a0 = host.region_write_epoch_for_ranges(&reg_a);
    let b0 = host.region_write_epoch_for_ranges(&reg_b);
    let c0 = host.region_write_epoch_for_ranges(&reg_c);
    assert_ne!(a0, 0);
    assert_ne!(a0, b0);

    // Write to region B must change region B's epoch, leaving region A and C unchanged.
    host.write_physical_bytes(GuestPAddr::new(2 * 1024 * 1024), &[1, 2, 3, 4], writer)
        .unwrap();
    assert_eq!(host.region_write_epoch_for_ranges(&reg_a), a0);
    let b1 = host.region_write_epoch_for_ranges(&reg_b);
    assert_ne!(b1, b0);
    assert_eq!(host.region_write_epoch_for_ranges(&reg_c), c0);

    // Kernel zero in region C must change region C's epoch, leaving region A and B unchanged.
    host.kernel_zero_physical_range(
        GuestPAddr::new(4 * 1024 * 1024),
        ByteLen::new(4096),
        writer,
        KernelZeroKind::HeapGrowthZero,
    )
    .unwrap();
    assert_eq!(host.region_write_epoch_for_ranges(&reg_a), a0);
    assert_eq!(host.region_write_epoch_for_ranges(&reg_b), b1);
    assert_ne!(host.region_write_epoch_for_ranges(&reg_c), c0);

    // Guest VA write mapped to region A must change region A's epoch, leaving region B unchanged.
    let va_a = GuestVAddr::new(0x1000_0000);
    let pa_a = GuestPAddr::new(0);
    let page_len = ByteLen::new(GUEST_PAGE_SIZE);
    host.apply_va_backing_change(
        &[(pa_a, page_len)],
        &[VaBackingUpdate {
            va_start: va_a,
            len: page_len,
            mapping: Some((pa_a, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va_a, pa_a, 1, GuestPagePerms::READ_WRITE),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();
    {
        let mut guard = host.open_producer_view(writer).unwrap();
        guard.write_bytes(va_a, writer, &[0xDE, 0xAD]).unwrap();
    }
    assert_ne!(host.region_write_epoch_for_ranges(&reg_a), a0);
    assert_eq!(host.region_write_epoch_for_ranges(&reg_b), b1);

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn o2_sync_shared_fastmem_coalesces_contiguous_4k_pages() {
    let hp = probe_host_page_size().unwrap();
    let alloc_gran = probe_allocation_granularity().unwrap().max(GUEST_PAGE_SIZE);
    let tex_bytes: u64 = 8 * 1024 * 1024;
    let dram_bytes = ByteLen::new(
        alloc_gran
            .saturating_add(tex_bytes)
            .div_ceil(alloc_gran)
            .saturating_mul(alloc_gran),
    );
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 26).unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::with_fastmem(
        cfg,
        dev_mem,
        FlatGuestMap::new(),
        NoopProducerLander,
        Arc::clone(&arena),
    )
    .unwrap();
    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();

    let va = GuestVAddr::new(arena.view_granularity());
    let pa = GuestPAddr::new(arena.view_granularity());
    let tex_len = ByteLen::new(tex_bytes);
    let page_count = usize::try_from(tex_bytes / GUEST_PAGE_SIZE).unwrap();
    host.apply_va_backing_change(
        &[(pa, tex_len)],
        &[VaBackingUpdate {
            va_start: va,
            len: tex_len,
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| {
            tr.prepare_map_pages(
                va,
                pa,
                u64::try_from(page_count).unwrap(),
                GuestPagePerms::READ_WRITE,
            )
        },
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    let before_arm = host.counters().fastmem_protection_updates;
    let stamps = host
        .arm_ro_and_snapshot_physical_pages(&[(pa, tex_len)])
        .unwrap();
    let after_arm = host.counters().fastmem_protection_updates;
    assert_eq!(stamps.len(), page_count);
    assert_eq!(
        after_arm - before_arm,
        1,
        "2048 contiguous 4 KiB pages should coalesce into a single ReadOnly protect_range call"
    );
    assert_eq!(
        arena.classify_access(va.get(), 4, true),
        crate::fastmem::FastmemAccessCause::Protected
    );
    assert_eq!(
        arena.classify_access(va.get() + tex_bytes / 2, 4, true),
        crate::fastmem::FastmemAccessCause::Protected
    );
    assert_eq!(
        arena.classify_access(va.get() + tex_bytes - GUEST_PAGE_SIZE, 4, true),
        crate::fastmem::FastmemAccessCause::Protected
    );

    let before_disarm = host.counters().fastmem_protection_updates;
    let payload = vec![0x5A_u8; usize::try_from(tex_bytes).unwrap()];
    {
        let mut guard = host.open_producer_view(writer).unwrap();
        guard.write_bytes(va, writer, &payload).unwrap();
    }
    let after_disarm = host.counters().fastmem_protection_updates;
    assert_eq!(
        after_disarm - before_disarm,
        1,
        "disarming 2048 contiguous 4 KiB pages should coalesce into a single ReadWrite protect_range call"
    );
    assert_eq!(
        arena.classify_access(va.get(), 4, true),
        crate::fastmem::FastmemAccessCause::Marked
    );
    assert_eq!(
        arena.classify_access(va.get() + tex_bytes / 2, 4, true),
        crate::fastmem::FastmemAccessCause::Marked
    );
    assert_eq!(
        arena.classify_access(va.get() + tex_bytes - GUEST_PAGE_SIZE, 4, true),
        crate::fastmem::FastmemAccessCause::Marked
    );

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn d1_d2_region_write_epoch_distinguishes_physical_ranges_in_same_region() {
    let hp = probe_host_page_size().unwrap();
    let dram_bytes = ByteLen::new(2 * 1024 * 1024);
    let host = HostMemory::new(
        HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::Owner,
            write_log_max_writers: 4,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 4,
        },
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();

    // Two distinct physical ranges inside the exact same 2 MiB region (region 0)
    // must produce distinct digests even when no writes have occurred yet.
    let range_a = [(GuestPAddr::new(0), ByteLen::new(4096))];
    let range_b = [(GuestPAddr::new(4096), ByteLen::new(4096))];
    let range_c = [(GuestPAddr::new(0), ByteLen::new(8192))];

    let digest_a = host.region_write_epoch_for_ranges(&range_a);
    let digest_b = host.region_write_epoch_for_ranges(&range_b);
    let digest_c = host.region_write_epoch_for_ranges(&range_c);

    assert_ne!(digest_a, 0);
    assert_ne!(digest_a, digest_b);
    assert_ne!(digest_a, digest_c);
    assert_ne!(digest_b, digest_c);

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn mark_image_producer_sets_no_access_and_triggers_wait_and_land_on_cpu_read_and_write() {
    let hp = probe_host_page_size().unwrap();
    let alloc_gran = probe_allocation_granularity().unwrap().max(GUEST_PAGE_SIZE);
    let dram_bytes = ByteLen::new(alloc_gran.saturating_mul(2));
    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 26).unwrap();

    let va = GuestVAddr::new(alloc_gran);
    let pa = GuestPAddr::new(alloc_gran);
    let range_len = ByteLen::new(GUEST_PAGE_SIZE);
    let img = make_image_handle(7);

    let land_calls = Arc::new(AtomicUsize::new(0));
    let land_calls_cb = Arc::clone(&land_calls);
    let host_slot: HookHostSlot = Arc::new(Mutex::new(None));
    let host_slot_cb = Arc::clone(&host_slot);

    let lander = HookLander::new(move |req| {
        let count = land_calls_cb.fetch_add(1, Ordering::SeqCst);
        let host = host_slot_cb.lock().unwrap().clone().unwrap();
        let fill = if count == 0 { 0xA5_u8 } else { 0x5A_u8 };
        let payload = vec![fill; usize::try_from(GUEST_PAGE_SIZE).unwrap()];
        let landed = host
            .commit_image_producer_landing_bytes(img, &[(pa, &payload)], req.fence_seq, || true)
            .unwrap();
        assert!(landed);
        Ok(LandOutcome::Landed)
    });

    let cfg = HostMemoryConfig {
        dram_bytes,
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = Arc::new(
        HostMemory::with_fastmem(
            cfg,
            dev_mem,
            FlatGuestMap::new(),
            lander,
            Arc::clone(&arena),
        )
        .unwrap(),
    );
    *host_slot.lock().unwrap() = Some(Arc::clone(&host));

    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();
    host.apply_va_backing_change(
        &[(pa, range_len)],
        &[VaBackingUpdate {
            va_start: va,
            len: range_len,
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, 1, GuestPagePerms::READ_WRITE),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    // 1. Mark image producer -> shared fastmem page becomes NoAccess (Protected for both R and W).
    host.mark_image_producer_physical_ranges(
        img,
        &[(pa, range_len)],
        GpuFenceSeq::new(10),
        WorkSeq::new(1),
    )
    .unwrap();
    assert_eq!(
        arena.classify_access(va.get(), 4, false),
        crate::fastmem::FastmemAccessCause::Protected
    );
    assert_eq!(
        arena.classify_access(va.get(), 4, true),
        crate::fastmem::FastmemAccessCause::Protected
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.page_snapshot(pa.page_index()).unwrap().protection_state)
            .unwrap(),
        PageProtectionState::Producer
    );

    // 2. CPU read triggers ProducerLander::wait_and_land -> lands 0xA5 and restores ReadWrite.
    let mut read_buf = [0_u8; 4];
    {
        let mut guard = host.open_producer_view(writer).unwrap();
        guard.read_bytes(va, &mut read_buf).unwrap();
    }
    assert_eq!(land_calls.load(Ordering::SeqCst), 1);
    assert_eq!(read_buf, [0xA5; 4]);
    assert_eq!(
        arena.classify_access(va.get(), 4, true),
        crate::fastmem::FastmemAccessCause::Marked
    );
    assert!(
        host.device_memory()
            .is_page_dirty_for_test(pa.page_index().get())
    );

    // 3. Re-mark image producer -> CPU write triggers ProducerLander::wait_and_land.
    host.mark_image_producer_physical_ranges(
        img,
        &[(pa, range_len)],
        GpuFenceSeq::new(11),
        WorkSeq::new(2),
    )
    .unwrap();
    assert_eq!(
        arena.classify_access(va.get(), 4, true),
        crate::fastmem::FastmemAccessCause::Protected
    );
    {
        let mut guard = host.open_producer_view(writer).unwrap();
        guard
            .write_bytes(va, writer, &[0x11, 0x22, 0x33, 0x44])
            .unwrap();
    }
    assert_eq!(land_calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        read_phys_vec(host.device_memory(), pa, 8),
        vec![0x11, 0x22, 0x33, 0x44, 0x5A, 0x5A, 0x5A, 0x5A]
    );

    *host_slot.lock().unwrap() = None;
    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn commit_image_producer_landing_bytes_stale_guard_preserves_producer_and_ram() {
    let hp = probe_host_page_size().unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let img = make_image_handle(9);
    let pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let len = ByteLen::new(GUEST_PAGE_SIZE);

    host.mark_image_producer_physical_ranges(
        img,
        &[(pa, len)],
        GpuFenceSeq::new(5),
        WorkSeq::new(1),
    )
    .unwrap();

    let epoch_before = host.global_write_epoch();
    let region_epoch_before = host.region_write_epoch_for_ranges(&[(pa, len)]);
    let payload = vec![0xCC_u8; usize::try_from(GUEST_PAGE_SIZE).unwrap()];

    let committed = host
        .commit_image_producer_landing_bytes(img, &[(pa, &payload)], GpuFenceSeq::new(5), || false)
        .unwrap();
    assert!(!committed);
    assert_eq!(host.global_write_epoch(), epoch_before);
    assert_eq!(
        host.region_write_epoch_for_ranges(&[(pa, len)]),
        region_epoch_before
    );
    assert_eq!(
        host.with_ledger_mut(|l| l.page_snapshot(pa.page_index()).unwrap().protection_state)
            .unwrap(),
        PageProtectionState::Producer
    );
    assert_eq!(read_phys_vec(host.device_memory(), pa, 4), vec![0, 0, 0, 0]);
    assert!(
        !host
            .device_memory()
            .is_page_dirty_for_test(pa.page_index().get())
    );

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn commit_image_producer_landing_bytes_disarms_producer_and_allows_cpu_access() {
    let hp = probe_host_page_size().unwrap();
    let land_calls = Arc::new(AtomicUsize::new(0));
    let land_calls_cb = Arc::clone(&land_calls);
    let lander = HookLander::new(move |_req| {
        land_calls_cb.fetch_add(1, Ordering::SeqCst);
        Err(CoherenceFaultKind::ReadbackFailed)
    });
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), lander).unwrap();
    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();

    let va = GuestVAddr::new(0x1000_0000);
    let pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let len = ByteLen::new(GUEST_PAGE_SIZE);
    host.apply_va_backing_change(
        &[(pa, len)],
        &[VaBackingUpdate {
            va_start: va,
            len,
            mapping: Some((pa, GuestPagePerms::READ_WRITE)),
        }],
        MappingEpoch::new(1),
        |tr| tr.prepare_map_pages(va, pa, 1, GuestPagePerms::READ_WRITE),
        |_, prep| {
            let _ = prep.commit();
        },
    )
    .unwrap();

    let img = make_image_handle(11);
    host.mark_image_producer_physical_ranges(
        img,
        &[(pa, len)],
        GpuFenceSeq::new(5),
        WorkSeq::new(5),
    )
    .unwrap();

    let payload = vec![0x7E_u8; usize::try_from(GUEST_PAGE_SIZE).unwrap()];
    let committed = host
        .commit_image_producer_landing_bytes(
            img,
            &[(pa, &payload)],
            GpuFenceSeq::new(u64::MAX),
            || true,
        )
        .unwrap();
    assert!(committed);

    let mut read_buf = [0_u8; 4];
    {
        let mut guard = host.open_producer_view(writer).unwrap();
        guard.read_bytes(va, &mut read_buf).unwrap();
        guard
            .write_bytes(va, writer, &[0x12, 0x34, 0x56, 0x78])
            .unwrap();
    }
    assert_eq!(read_buf, [0x7E; 4]);
    assert_eq!(land_calls.load(Ordering::SeqCst), 0);
    assert_eq!(
        read_phys_vec(host.device_memory(), pa, 4),
        vec![0x12, 0x34, 0x56, 0x78]
    );

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn commit_image_producer_landing_bytes_rejects_insufficient_fence_seq() {
    let hp = probe_host_page_size().unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let img = make_image_handle(12);
    let pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let len = ByteLen::new(GUEST_PAGE_SIZE);

    host.mark_image_producer_physical_ranges(
        img,
        &[(pa, len)],
        GpuFenceSeq::new(5),
        WorkSeq::new(5),
    )
    .unwrap();

    let payload = vec![0x33_u8; usize::try_from(GUEST_PAGE_SIZE).unwrap()];
    let err = host
        .commit_image_producer_landing_bytes(img, &[(pa, &payload)], GpuFenceSeq::new(0), || true)
        .unwrap_err();
    assert_eq!(
        err,
        HostMemoryError::CoherenceFault(CoherenceFaultKind::LedgerError)
    );

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn mark_image_producer_bumps_region_write_epoch_and_invalidates_ro_stamps() {
    let hp = probe_host_page_size().unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let len = ByteLen::new(GUEST_PAGE_SIZE);

    let stamps = host
        .arm_ro_and_snapshot_physical_pages(&[(pa, len)])
        .unwrap();
    assert!(host.validate_physical_page_epochs(&stamps));

    let global_epoch_before = host.global_write_epoch();
    let region_epoch_before = host.region_write_epoch_for_ranges(&[(pa, len)]);

    let img = make_image_handle(13);
    host.mark_image_producer_physical_ranges(
        img,
        &[(pa, len)],
        GpuFenceSeq::new(8),
        WorkSeq::new(3),
    )
    .unwrap();

    assert_ne!(host.global_write_epoch(), global_epoch_before);
    assert_ne!(
        host.region_write_epoch_for_ranges(&[(pa, len)]),
        region_epoch_before
    );
    assert!(!host.validate_physical_page_epochs(&stamps));

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn whole_page_report_producer_narrows_so_sibling_watch_succeeds_without_landing() {
    let hp = probe_host_page_size().unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let page_pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let exact_pa = GuestPAddr::new(GUEST_PAGE_SIZE + 0x10);
    let exact_len = ByteLen::new(0x10);
    let img = make_image_handle(17);

    let whole = host
        .try_mark_image_producer_whole_page_if_unwatched(
            img,
            page_pa,
            exact_pa,
            exact_len,
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
    assert!(whole);

    // Narrow before a sibling arms RO watch on disjoint bytes of the same 4 KiB page.
    assert!(
        host.narrow_image_producer_page_extents(img, page_pa, &[(exact_pa, exact_len)])
            .unwrap()
    );
    let sibling_pa = GuestPAddr::new(GUEST_PAGE_SIZE + 0x200);
    let sibling_stamps = host
        .try_arm_ro_and_snapshot_physical_pages(&[(sibling_pa, ByteLen::new(0x10))])
        .unwrap();
    assert!(sibling_stamps.is_some());
    assert!(
        host.try_arm_ro_and_snapshot_physical_pages(&[(exact_pa, exact_len)])
            .unwrap()
            .is_none()
    );

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn whole_page_report_narrows_for_sibling_gpu_producer_on_same_page() {
    let hp = probe_host_page_size().unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let page_pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let exact_pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let exact_len = ByteLen::new(16);
    let h1 = make_image_handle(19);
    let h2 = make_image_handle(20);

    let whole = host
        .try_mark_image_producer_whole_page_if_unwatched(
            h1,
            page_pa,
            exact_pa,
            exact_len,
            GpuFenceSeq::new(1),
            WorkSeq::new(1),
        )
        .unwrap();
    assert!(whole);

    // Narrow the whole-page report producer to its exact 16 bytes before a sibling GPU producer
    // marks a disjoint slice of the same 4 KiB page.
    assert!(
        host.narrow_image_producer_page_extents(h1, page_pa, &[(exact_pa, exact_len)])
            .unwrap()
    );
    let sibling_pa = GuestPAddr::new(GUEST_PAGE_SIZE + 256);
    let sibling_len = ByteLen::new(256);
    host.mark_image_producer_physical_ranges(
        h2,
        &[(sibling_pa, sibling_len)],
        GpuFenceSeq::new(2),
        WorkSeq::new(2),
    )
    .unwrap();

    // Neither producer's exact bytes can be armed RO, while disjoint bytes remain armable.
    assert!(
        host.try_arm_ro_and_snapshot_physical_pages(&[(exact_pa, exact_len)])
            .unwrap()
            .is_none()
    );
    assert!(
        host.try_arm_ro_and_snapshot_physical_pages(&[(sibling_pa, sibling_len)])
            .unwrap()
            .is_none()
    );
    assert!(
        host.try_arm_ro_and_snapshot_physical_pages(&[(
            GuestPAddr::new(GUEST_PAGE_SIZE + 1024),
            ByteLen::new(64)
        )])
        .unwrap()
        .is_some()
    );

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn mark_image_producer_bumps_armed_invalidation_epoch_on_ro_page() {
    let hp = probe_host_page_size().unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let pa = GuestPAddr::new(GUEST_PAGE_SIZE);
    let len = ByteLen::new(GUEST_PAGE_SIZE);

    let stamps = host
        .try_arm_ro_and_snapshot_physical_pages(&[(pa, len)])
        .unwrap()
        .expect("fresh page should arm read-only");
    assert!(host.validate_physical_page_epochs(&stamps));

    let armed_before = host.armed_invalidation_epoch();
    let img = make_image_handle(21);
    host.mark_image_producer_physical_ranges(
        img,
        &[(pa, len)],
        GpuFenceSeq::new(3),
        WorkSeq::new(1),
    )
    .unwrap();

    assert!(host.armed_invalidation_epoch() > armed_before);

    host.begin_shutdown();
    host.drain_and_close();
}

#[test]
fn all_region_armed_epochs_match_checks_all_pairs_and_oob() {
    let hp = probe_host_page_size().unwrap();
    let cfg = HostMemoryConfig {
        dram_bytes: ByteLen::new(4 * 1024 * 1024),
        host_page_size: hp,
        rewatch: PageRewatchConfig::Always,
        read_trap_mode: ReadTrapMode::Owner,
        write_log_max_writers: 4,
        write_log_capacity_per_writer: 64,
        max_land_revalidation_retries: 4,
    };
    let host = HostMemory::new(cfg, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let e0 = host.physical_region_armed_invalidation_epoch(0).unwrap();
    let e1 = host.physical_region_armed_invalidation_epoch(1).unwrap();
    assert!(host.all_region_armed_epochs_match(&[(0, e0), (1, e1)]));
    assert!(!host.all_region_armed_epochs_match(&[(0, e0), (1, e1.wrapping_add(1))]));
    assert!(!host.all_region_armed_epochs_match(&[(0, e0), (9999, 0)]));
    host.begin_shutdown();
    host.drain_and_close();
}

/// `Back` drains a full write log and retries once instead of failing the GPU write
/// (`write_bytes_draining_full_log`, FE NX2 QMD release stall).
#[test]
fn back_write_drains_full_write_log_and_retries_once() {
    let host = HostMemory::new(
        small_config(8, 4, 2, 4),
        FlatGuestMap::new(),
        NoopProducerLander,
    )
    .unwrap();
    let writer = WriterId::HleService(1);
    host.register_writer(writer).unwrap();
    let v0 = GuestVAddr::new(0x10_0000);
    let p0 = GuestPAddr::new(PAGE);
    host.translator()
        .map_pages(v0, p0, 1, GuestPagePerms::READ_WRITE)
        .unwrap();
    let mut guard = host.open_producer_view(writer).unwrap();
    guard.write_bytes(v0, writer, &[0x01; 4]).unwrap();
    guard
        .write_bytes(GuestVAddr::new(0x10_0010), writer, &[0x02; 4])
        .unwrap();
    // The plain write is refused once the per-writer FIFO (capacity 2) is full.
    let third = GuestVAddr::new(0x10_0020);
    assert!(matches!(
        guard.write_bytes(third, writer, &[0x03; 4]),
        Err(GuestAccessError::CoherenceFault {
            kind: CoherenceFaultKind::WriteLogFull,
            ..
        })
    ));
    assert_eq!(
        read_phys_vec(host.device_memory(), GuestPAddr::new(PAGE + 0x20), 4),
        vec![0; 4]
    );
    // The Back write drains the queued entries and lands exactly one new entry.
    guard
        .write_bytes_draining_full_log(third, &[0x03; 4])
        .unwrap();
    drop(guard);
    assert_eq!(
        read_phys_vec(host.device_memory(), GuestPAddr::new(PAGE + 0x20), 4),
        vec![0x03; 4]
    );
    let left = drain_entries(&host);
    assert_eq!(left.len(), 1);
    assert_eq!(left[0].paddr, GuestPAddr::new(PAGE + 0x20));
}

/// Has copies of what the GPU wrote, and refuses to bring anything back.
#[derive(Debug, Default)]
struct CopyLander {
    /// The write, where it starts and its bytes.
    copies: Mutex<Vec<(WorkSeq, u64, Vec<u8>)>>,
    /// Copies that are there after a wait.
    coming: Mutex<Vec<(WorkSeq, u64, Vec<u8>)>>,
    pieces_read: AtomicUsize,
    waits: AtomicUsize,
}

impl ProducerLander for Arc<CopyLander> {
    fn wait_and_land(&self, _req: LandRequest) -> Result<LandOutcome, CoherenceFaultKind> {
        Err(CoherenceFaultKind::Other)
    }

    fn has_copies(&self) -> bool {
        !self.copies.lock().unwrap().is_empty() || !self.coming.lock().unwrap().is_empty()
    }

    fn read_copy(
        &self,
        _owner: ProducerOwner,
        written: WorkSeq,
        paddr: GuestPAddr,
        dst: &mut [u8],
    ) -> bool {
        self.pieces_read.fetch_add(1, Ordering::Relaxed);
        self.copies
            .lock()
            .unwrap()
            .iter()
            .filter(|(of, ..)| *of == written)
            .find_map(|(_, start, bytes)| {
                let from = usize::try_from(paddr.get().checked_sub(*start)?).unwrap();
                bytes.get(from..)?.get(..dst.len())
            })
            .is_some_and(|bytes| {
                dst.copy_from_slice(bytes);
                true
            })
    }

    fn wait_for_copy(&self, _owner: ProducerOwner, written: WorkSeq) -> bool {
        self.waits.fetch_add(1, Ordering::Relaxed);
        let coming = std::mem::take(&mut *self.coming.lock().unwrap());
        let there = coming.iter().any(|(of, ..)| *of == written);
        self.copies.lock().unwrap().extend(coming);
        there
    }
}

/// Memory with `pages` pages at `PAGE`, and where the guest sees them.
struct CopyHost {
    host: Arc<HostMemory<FlatGuestMap, Arc<CopyLander>>>,
    lander: Arc<CopyLander>,
    arena: Arc<FastmemArena>,
    va: GuestVAddr,
    pa: GuestPAddr,
}

impl CopyHost {
    fn new(read_trap_mode: ReadTrapMode) -> Self {
        let hp = probe_host_page_size().unwrap();
        let gran = probe_allocation_granularity().unwrap().max(PAGE);
        let dram_bytes = ByteLen::new(gran.strict_mul(2));
        let bits = gran.trailing_zeros().strict_add(3);
        let (memory, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, bits).unwrap();
        let config = HostMemoryConfig {
            dram_bytes,
            host_page_size: hp,
            read_trap_mode,
            ..small_config(1, 4, 64, 4)
        };
        let lander = Arc::new(CopyLander::default());
        let host = HostMemory::with_fastmem(
            config,
            memory,
            FlatGuestMap::new(),
            Arc::clone(&lander),
            Arc::clone(&arena),
        )
        .unwrap();
        host.register_writer(WriterId::CpuCore(0)).unwrap();
        host.register_writer(WriterId::HleService(0)).unwrap();
        let (va, pa) = (GuestVAddr::new(gran), GuestPAddr::new(gran));
        let perms = GuestPagePerms::READ_WRITE;
        host.apply_va_backing_change(
            &[(pa, ByteLen::new(gran))],
            &[VaBackingUpdate {
                va_start: va,
                len: ByteLen::new(gran),
                mapping: Some((pa, perms)),
            }],
            MappingEpoch::new(1),
            |tr| tr.prepare_map_pages(va, pa, gran / PAGE, perms),
            |_, prep| {
                let _ = prep.commit();
            },
        )
        .unwrap();
        host.device_memory()
            .write_physical(pa, &[0x11; 2 * PAGE_LEN])
            .unwrap();
        Self {
            host: Arc::new(host),
            lander,
            arena,
            va,
            pa,
        }
    }

    /// The GPU writes `len` bytes at `at` with image `image`.
    fn draw(&self, image: u32, at: u64, len: u64, written: u64) {
        self.host
            .advance_image_producer_work_seq(
                make_image_handle(image),
                &[(
                    self.pa.checked_add(ByteLen::new(at)).unwrap(),
                    ByteLen::new(len),
                )],
                GpuFenceSeq::new(written),
                WorkSeq::new(written),
            )
            .unwrap();
    }

    fn copy(&self, at: u64, len: usize, written: u64, byte: u8) -> (WorkSeq, u64, Vec<u8>) {
        (
            WorkSeq::new(written),
            self.pa.get().strict_add(at),
            vec![byte; len],
        )
    }

    fn read(&self, at: u64, len: usize) -> Option<Vec<u8>> {
        let mut bytes = vec![0; len];
        self.host
            .open_producer_view(WriterId::HleService(0))
            .unwrap()
            .read_bytes(self.va.checked_add(ByteLen::new(at)).unwrap(), &mut bytes)
            .ok()?;
        Some(bytes)
    }

    /// Whether the guest reads and writes the page at `at` without a trap.
    fn direct(&self, at: u64) -> (bool, bool) {
        let direct = |write| {
            self.arena
                .classify_access(self.va.get().strict_add(at), 1, write)
                == crate::fastmem::FastmemAccessCause::Marked
        };
        (direct(false), direct(true))
    }

    fn pieces_read(&self) -> usize {
        self.lander.pieces_read.load(Ordering::Relaxed)
    }
}

#[test]
fn the_cpu_reads_what_the_gpu_wrote_from_copies_until_the_next_write() {
    let memory = CopyHost::new(ReadTrapMode::Owner);
    let epoch = memory.host.global_write_epoch();
    // The second image is on a part of the first, which goes on in the next page.
    memory.draw(1, 0x100, PAGE, 5);
    memory.draw(2, 0x140, 0x20, 6);
    assert!(memory.host.global_write_epoch() > epoch);
    assert_eq!(memory.direct(0), (false, false));
    assert_eq!(memory.read(0x110, 1), None, "there is no copy");
    assert_eq!(memory.lander.waits.load(Ordering::Relaxed), 0);

    let first = memory.copy(0x100, PAGE_LEN, 5, 0xA);
    memory.lander.copies.lock().unwrap().push(first);
    assert_eq!(memory.read(0x110, 1), None, "one of the two");
    let second = memory.copy(0x140, 0x20, 6, 0xB);
    memory.lander.copies.lock().unwrap().push(second);
    assert_eq!(memory.read(0x110, 1), Some(vec![0xA]));
    let read = memory.pieces_read();
    let mut page = vec![0x11; PAGE_LEN];
    page[0x100..].fill(0xA);
    page[0x140..0x160].fill(0xB);
    assert_eq!(memory.read(0, PAGE_LEN), Some(page));
    assert_eq!(memory.pieces_read(), read, "guest memory has the page now");
    // Writes still have to wait for the GPU, and so has the page that nobody read.
    assert_eq!(memory.direct(0), (true, false));
    assert_eq!(memory.direct(PAGE), (false, false));
    let write = |at: u64| {
        let writer = WriterId::CpuCore(0);
        let mut view = memory.host.open_producer_view(writer).unwrap();
        view.write_bytes(GuestVAddr::new(memory.va.get() + at), writer, &[1])
    };
    assert!(write(0x110).is_err());
    assert_eq!(memory.read(0x110, 1), Some(vec![0xA]));

    let across = memory.read(PAGE - 1, 0x102).unwrap();
    assert_eq!(across[..0x101], [0xA; 0x101]);
    assert_eq!(across[0x101], 0x11);
    assert_eq!(memory.direct(PAGE), (true, false));

    // The next write makes the bytes in guest memory old, also those of the other page.
    let epoch = memory.host.global_write_epoch();
    memory.draw(1, 0x100, PAGE, 7);
    assert!(memory.host.global_write_epoch() > epoch);
    assert_eq!(memory.direct(0), (false, false));
    assert_eq!(memory.direct(PAGE), (false, false));
    assert_eq!(memory.read(0x110, 1), None);
    let newer = memory.copy(0x100, PAGE_LEN, 7, 0xC);
    memory.lander.copies.lock().unwrap().push(newer);
    assert_eq!(
        memory.read(0x13F, 2),
        Some(vec![0xC, 0xC]),
        "the last write"
    );
}

#[test]
fn a_read_waits_once_for_a_copy_that_is_coming() {
    let memory = CopyHost::new(ReadTrapMode::Owner);
    memory.draw(1, 0, 0x100, 5);
    let waits = || memory.lander.waits.load(Ordering::Relaxed);
    let copy = memory.copy(0, 0x100, 5, 0xA);
    memory.lander.coming.lock().unwrap().push(copy);
    assert_eq!(memory.read(0x10, 1), Some(vec![0xA]));
    assert_eq!(waits(), 1);
    // The copy that comes has less than the image, so waiting again would not help.
    memory.draw(1, 0, 0x100, 6);
    let copy = memory.copy(0, 0x80, 6, 0xB);
    memory.lander.coming.lock().unwrap().push(copy);
    assert_eq!(memory.read(0x10, 1), None);
    assert_eq!(waits(), 2);
}

#[test]
fn bytes_from_a_copy_end_the_reservations_on_them() {
    let memory = CopyHost::new(ReadTrapMode::Owner);
    let mut cpu = HostCpuMemoryAdapter::new(memory.host.as_ref(), 0, 1000, 19_200_000).unwrap();
    assert_eq!(cpu.read_exclusive_u32(memory.va), Ok(0x1111_1111));
    memory.draw(1, 0, 0x100, 5);
    let copy = memory.copy(0, 0x100, 5, 0xA);
    memory.lander.copies.lock().unwrap().push(copy);
    assert_eq!(memory.read(0, 1), Some(vec![0xA]));
    memory
        .host
        .discard_image_producer_for_overwrite(make_image_handle(1))
        .unwrap();
    assert_eq!(
        cpu.write_exclusive_u32(memory.va, 7, 0x0A0A_0A0A),
        Ok(false)
    );
}

#[test]
fn the_mode_that_checks_every_read_uses_no_copies() {
    let memory = CopyHost::new(ReadTrapMode::Verify);
    memory.draw(1, 0, 0x100, 5);
    let copy = memory.copy(0, 0x100, 5, 0xA);
    memory.lander.copies.lock().unwrap().push(copy);
    assert_eq!(memory.read(0x10, 1), None);
    assert_eq!(memory.pieces_read(), 0);
}

#[test]
fn a_batch_of_more_constants_than_there_is_room_for_is_left_to_the_caller() {
    fn write<const MAX: usize>(count: usize) -> (Option<usize>, [usize; MAX], Vec<u8>) {
        let config = small_config(8, 4, 16, 2);
        let host = HostMemory::new(config, FlatGuestMap::new(), NoopProducerLander).unwrap();
        let writer = WriterId::HleService(1);
        host.register_writer(writer).unwrap();
        let batch = [(0, [1_u8; 4]), (8, [2; 4]), (16, [3; 4])];
        let batch = batch
            .each_ref()
            .map(|(at, src)| (GuestPAddr::new(PAGE + at), &src[..]));
        let mut dirty = [usize::MAX; MAX];
        let done = host.try_write_physical_gpu_inline_cbuf_batch(
            &batch[..count],
            writer,
            true,
            &mut dirty,
            || true,
        );
        let bytes = read_phys_vec(host.device_memory(), GuestPAddr::new(PAGE), 20);
        (done.unwrap(), dirty, bytes)
    }
    let untouched = vec![0; 20];
    assert_eq!(write::<0>(1), (None, [], untouched.clone()));
    assert_eq!(write::<1>(2), (None, [usize::MAX], untouched.clone()));
    assert_eq!(write::<2>(3), (None, [usize::MAX; 2], untouched));
    let (done, dirty, bytes) = write::<1>(1);
    assert_eq!((done, dirty, bytes[0]), (Some(1), [0], 1));
    let (done, dirty, bytes) = write::<3>(3);
    assert_eq!((done, dirty), (Some(3), [0, 1, 2]));
    assert_eq!((bytes[0], bytes[8], bytes[16]), (1, 2, 3));
}

#[test]
fn inline_batch_bumps_each_region_epoch_once_after_writes() {
    let config = small_config(8, 4, 16, 2);
    let host = HostMemory::new(config, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let writer = WriterId::HleService(1);
    host.register_writer(writer).unwrap();
    let before_reg0 = host.physical_region_write_epoch(0).unwrap();
    let before_begun = host.begun_write_epoch();
    let b1 = [0x11_u8; 4];
    let b2 = [0x22_u8; 4];
    let b3 = [0x33_u8; 4];
    let batch = [
        (GuestPAddr::new(PAGE), &b1[..]),
        (GuestPAddr::new(PAGE + 0x100), &b2[..]),
        (GuestPAddr::new(PAGE + 0x1000), &b3[..]),
    ];
    let mut dirty = [usize::MAX; 4];
    let done = host
        .try_write_physical_gpu_inline_cbuf_batch(&batch, writer, true, &mut dirty, || true)
        .unwrap();
    assert_eq!(done, Some(3));
    assert_eq!(&dirty[..3], &[0, 1, 2]);
    assert_eq!(
        host.physical_region_write_epoch(0).unwrap(),
        before_reg0 + 1
    );
    assert_eq!(host.begun_write_epoch(), before_begun + 1);
    assert_eq!(
        read_phys_vec(host.device_memory(), GuestPAddr::new(PAGE), 4),
        b1
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), GuestPAddr::new(PAGE + 0x100), 4),
        b2
    );
    assert_eq!(
        read_phys_vec(host.device_memory(), GuestPAddr::new(PAGE + 0x1000), 4),
        b3
    );
}

#[test]
fn region_write_epoch_distinguishes_inline_and_non_inline_writes() {
    let config = small_config(8, 4, 16, 2);
    let host = HostMemory::new(config, FlatGuestMap::new(), NoopProducerLander).unwrap();
    let writer = WriterId::HleService(1);
    host.register_writer(writer).unwrap();

    let reg0 = host.physical_region_write_epoch(0).unwrap();
    let ni0 = host.physical_region_non_inline_write_epoch(0).unwrap();
    let b1 = [0xAA_u8; 4];
    let b2 = [0xBB_u8; 4];

    // Pure inline cbuf write bumps region_write_epoch, NOT non_inline_region_write_epoch.
    let done = host
        .try_write_physical_gpu_inline_cbuf_batch(
            &[(GuestPAddr::new(PAGE), &b1[..])],
            writer,
            true,
            &mut [usize::MAX; 2],
            || true,
        )
        .unwrap();
    assert_eq!(done, Some(1));
    assert_eq!(host.physical_region_write_epoch(0).unwrap(), reg0 + 1);
    assert_eq!(host.physical_region_non_inline_write_epoch(0).unwrap(), ni0);

    // Non-inline batch write bumps BOTH.
    let done2 = host
        .try_write_physical_gpu_inline_batch(
            &[(GuestPAddr::new(PAGE + 0x100), &b2[..])],
            writer,
            true,
            || true,
        )
        .unwrap();
    assert!(done2);
    assert_eq!(host.physical_region_write_epoch(0).unwrap(), reg0 + 2);
    assert_eq!(
        host.physical_region_non_inline_write_epoch(0).unwrap(),
        ni0 + 1
    );

    // Normal CPU/HLE write bumps BOTH.
    let map = FlatGuestMap::new();
    let va = GuestVAddr::new(0x1000_0000);
    let _ = map
        .prepare_map_pages(va, GuestPAddr::new(PAGE), 1, GuestPagePerms::READ_WRITE)
        .unwrap()
        .commit();
    let host2 = HostMemory::new(config, map, NoopProducerLander).unwrap();
    host2.register_writer(writer).unwrap();
    let r2 = host2.physical_region_write_epoch(0).unwrap();
    let n2 = host2.physical_region_non_inline_write_epoch(0).unwrap();
    host2
        .open_producer_view(writer)
        .unwrap()
        .write_bytes(va, writer, &[0xCC; 4])
        .unwrap();
    assert_eq!(host2.physical_region_write_epoch(0).unwrap(), r2 + 1);
    assert_eq!(
        host2.physical_region_non_inline_write_epoch(0).unwrap(),
        n2 + 1
    );
}

#[test]
fn drain_write_log_skips_lock_when_empty_and_still_detects_poisoned_gate() {
    let config = small_config(8, 4, 16, 2);
    let host = std::sync::Arc::new(
        HostMemory::new(config, FlatGuestMap::new(), NoopProducerLander).unwrap(),
    );
    let writer = WriterId::CpuCore(0);
    host.register_writer(writer).unwrap();

    // Initially empty fast path.
    let empty = host.drain_write_log(|_| ControlFlow::Continue(())).unwrap();
    assert_eq!(empty.entries_drained, 0);

    // Push before discard=true still drains once, then returns to empty fast path.
    host.write_physical_bytes(GuestPAddr::new(PAGE), &[1, 2, 3, 4], writer)
        .unwrap();
    host.set_write_log_discard(true);
    let drained = host.drain_write_log(|_| ControlFlow::Continue(())).unwrap();
    assert_eq!(drained.entries_drained, 1);
    let empty2 = host.drain_write_log(|_| ControlFlow::Continue(())).unwrap();
    assert_eq!(empty2.entries_drained, 0);

    // Poisoning the gate while `write_log_non_empty == false` must still surface `GatePoisoned`.
    let host_clone = std::sync::Arc::clone(&host);
    let _ = std::thread::spawn(move || {
        let _guard = host_clone.lock_gate().unwrap();
        panic!("intentional poison test");
    })
    .join();
    assert!(matches!(
        host.drain_write_log(|_| ControlFlow::Continue(())),
        Err(HostMemoryError::GatePoisoned)
    ));
}

#[test]
fn fastmem_page_table_validation_backfill_protect_and_split_tracking() {
    let mirror = FastmemArena::new(20).unwrap();
    assert!(matches!(
        mirror.enable_page_table(),
        Err(OsVmError::SharedPhysicalBackingRequired)
    ));
    assert!(mirror.page_table_ptr().is_null());

    let hp = probe_host_page_size().unwrap();
    let gran = probe_allocation_granularity().unwrap();
    let dram_bytes = ByteLen::new(gran.saturating_mul(4));
    let (dev_mem_too_wide, arena_too_wide) =
        DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 40).unwrap();
    assert!(matches!(
        arena_too_wide.enable_page_table(),
        Err(OsVmError::InvalidAddressSpaceBits { bits: 40 })
    ));
    drop(arena_too_wide);
    drop(dev_mem_too_wide);

    let (dev_mem, arena) = DeviceMemory::new_shared_with_fastmem(dram_bytes, hp, 20).unwrap();
    let base_addr = arena.reservation_base_addr();
    // Map `[gran, 4 * gran)` -> `[0, 3 * gran)` RW, then flip `[2 * gran, 3 * gran)` to RO
    // BEFORE enabling the page table to verify backfill only marks `ReadWrite` pages.
    arena
        .map_physical_range(gran, 0, gran.saturating_mul(3), VmProtect::ReadWrite)
        .unwrap();
    arena
        .protect_range(gran.saturating_mul(2), gran, VmProtect::ReadOnly)
        .unwrap();

    let pt_ptr = arena.enable_page_table().unwrap();
    assert_eq!(pt_ptr, arena.page_table_ptr());
    assert!(!pt_ptr.is_null());
    let read_slot = |va: u64| -> usize {
        let idx = usize::try_from(va >> 12).unwrap();
        // SAFETY: `pt_ptr` points to `1 << (20 - 12)` committed `usize` slots owned by `arena`.
        let slot = unsafe { pt_ptr.add(idx) }.cast::<usize>();
        // SAFETY: as above, and `arena` outlives the read.
        unsafe { std::ptr::read_volatile(slot) }
    };

    // Unmapped `[0, gran)` -> 0; RW `[gran, 2*gran)` -> base_addr; RO `[2*gran, 3*gran)` -> 0;
    // RW `[3*gran, 4*gran)` -> base_addr.
    assert_eq!(read_slot(0), 0);
    assert_eq!(read_slot(gran), base_addr);
    assert_eq!(read_slot(gran.saturating_mul(2)), 0);
    assert_eq!(read_slot(gran.saturating_mul(3)), base_addr);

    // Protect transitions: RW -> NoAccess -> RW.
    arena
        .protect_range(gran, gran, VmProtect::NoAccess)
        .unwrap();
    assert_eq!(read_slot(gran), 0);
    arena
        .protect_range(gran, gran, VmProtect::ReadWrite)
        .unwrap();
    assert_eq!(read_slot(gran), base_addr);

    // Restore middle to RW and split it out via partial unmap: left/right neighbors keep `base_addr`,
    // cut middle becomes `0`.
    arena
        .protect_range(gran.saturating_mul(2), gran, VmProtect::ReadWrite)
        .unwrap();
    arena
        .protect_range(gran.saturating_mul(3), gran, VmProtect::ReadOnly)
        .unwrap();
    arena
        .unmap_physical_range(gran.saturating_mul(2), gran)
        .unwrap();
    assert_eq!(read_slot(gran), base_addr);
    assert_eq!(read_slot(gran.saturating_mul(2)), 0);
    assert_eq!(read_slot(gran.saturating_mul(3)), 0);

    // Map fresh RW page at `[0, gran)`.
    arena
        .map_physical_range(0, 0, gran, VmProtect::ReadWrite)
        .unwrap();
    assert_eq!(read_slot(0), base_addr);

    let failures_before = arena_release_failures();
    drop(arena);
    drop(dev_mem);
    assert_eq!(arena_release_failures(), failures_before);
}
