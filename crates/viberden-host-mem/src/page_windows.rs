//! The guest pages that one core read last, and where they are in guest RAM.
//!
//! The translator and the interpreter fetch guest code one instruction at a time. To look every
//! one of them up in the table that all cores and the GPU share costs more than the read itself.

use viberden_types::{GUEST_PAGE_SIZE, GuestPAddr, MappingEpoch};

use crate::coherence::{GuestMappedSegment, GuestPagePerms};

/// How many pages a core remembers, one per value of the low bits of the page number.
const WINDOWS: usize = 64;
const WINDOWS_MASK: usize = WINDOWS - 1;

/// Reads are told to the counters of the session in steps of this many, as all cores share those.
const TOLD_AT_ONCE: u64 = 4096;

/// Where a guest page was in the mapping `epoch`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PageWindow {
    pub(crate) paddr: GuestPAddr,
    pub(crate) perms: GuestPagePerms,
    pub(crate) epoch: MappingEpoch,
}

/// The windows of one core, which no other thread sees.
#[derive(Debug, Clone)]
pub(crate) struct PageWindows {
    slots: Box<[Option<(u64, PageWindow)>; WINDOWS]>,
    /// Reused by the translation of a page.
    pub(crate) segments: Vec<GuestMappedSegment>,
    open_reads: u64,
}

impl Default for PageWindows {
    fn default() -> Self {
        Self::new()
    }
}

impl PageWindows {
    pub(crate) fn new() -> Self {
        Self {
            slots: Box::new([None; WINDOWS]),
            segments: Vec::with_capacity(1),
            open_reads: 0,
        }
    }

    fn slot_of(page: u64) -> usize {
        usize::try_from(page).map_or(0, |page| page & WINDOWS_MASK)
    }

    /// Where `page` is, if it was looked up in the mapping `epoch`.
    #[inline]
    pub(crate) fn get(&self, page: u64, epoch: MappingEpoch) -> Option<PageWindow> {
        let (of, window) = (*self.slots.get(Self::slot_of(page))?)?;
        (of == page && window.epoch == epoch).then_some(window)
    }

    pub(crate) fn keep(&mut self, page: u64, window: PageWindow) {
        if let Some(slot) = self.slots.get_mut(Self::slot_of(page)) {
            *slot = Some((page, window));
        }
    }

    /// The one segment that covers the whole page that was just translated into `segments`.
    pub(crate) fn whole_page(&self) -> Option<GuestMappedSegment> {
        match self.segments.as_slice() {
            [segment] if segment.len.get() == GUEST_PAGE_SIZE => Some(*segment),
            _ => None,
        }
    }

    /// Counts a read, and returns how many of them the session is to be told of now.
    #[inline]
    pub(crate) const fn count_read(&mut self) -> Option<u64> {
        self.open_reads = self.open_reads.wrapping_add(1);
        if self.open_reads.is_multiple_of(TOLD_AT_ONCE) {
            Some(TOLD_AT_ONCE)
        } else {
            None
        }
    }

    pub(crate) const fn open_reads(&self) -> u64 {
        self.open_reads
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, OnceLock, Weak};

    use viberden_memory_model::{GuestAccessError, PageRewatchConfig, ProducerOwner, ReadTrapMode};
    use viberden_types::cpu::{CpuEnv, MemoryFaultKind};
    use viberden_types::{
        BufferHandle, ByteLen, GpuFenceSeq, GuestVAddr, HostPageSize, PageIndex, WorkSeq, WriterId,
    };

    use super::*;
    use crate::coherence::{
        GuestAddressTranslator, HostMemoryConfig, LandOutcome, LandRequest, ProducerLander,
    };
    use crate::{FlatGuestMap, HostCpuMemoryAdapter, HostMemory, NoopProducerLander};

    /// More pages than windows, so that two of them share one.
    const PAGES: u64 = 2 * WINDOWS as u64;
    const PAGE: ByteLen = ByteLen::new(GUEST_PAGE_SIZE);

    /// Says that the producer is home, without a byte of its own.
    struct Lander;

    impl ProducerLander for Lander {
        fn wait_and_land(
            &self,
            _: LandRequest,
        ) -> Result<LandOutcome, viberden_memory_model::CoherenceFaultKind> {
            Ok(LandOutcome::SessionClosing)
        }
    }

    fn host_of<T: GuestAddressTranslator, L: ProducerLander>(
        map: T,
        lander: L,
        read_trap_mode: ReadTrapMode,
    ) -> HostMemory<T, L> {
        let config = HostMemoryConfig {
            dram_bytes: ByteLen::new(PAGES.saturating_mul(GUEST_PAGE_SIZE)),
            host_page_size: HostPageSize::new(GUEST_PAGE_SIZE).unwrap(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode,
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 64,
            max_land_revalidation_retries: 2,
        };
        let host = HostMemory::new(config, map, lander).unwrap();
        host.register_writer(WriterId::CpuCore(0)).unwrap();
        // Every page begins with its own number, and ends with it.
        for page in 0..PAGES {
            let number = u32::try_from(page).unwrap().to_le_bytes();
            let memory = host.device_memory();
            memory.write_physical(at(page, 0), &number).unwrap();
            memory.write_physical(at(page, 0xFFC), &number).unwrap();
        }
        host
    }

    fn at(page: u64, offset: u64) -> GuestPAddr {
        GuestPAddr::new(page.saturating_mul(GUEST_PAGE_SIZE).saturating_add(offset))
    }

    fn va(page: u64, offset: u64) -> GuestVAddr {
        GuestVAddr::new(at(page, offset).get())
    }

    /// Every page of guest RAM at the address of the same number.
    fn flat(perms: GuestPagePerms) -> FlatGuestMap {
        let map = FlatGuestMap::new();
        let _ = map.map_pages(va(0, 0), at(0, 0), PAGES, perms).unwrap();
        map
    }

    fn core<T, L>(host: &HostMemory<T, L>) -> HostCpuMemoryAdapter<'_, T, L> {
        HostCpuMemoryAdapter::new(host, 0, 0, 19_200_000).unwrap()
    }

    #[test]
    fn code_and_data_are_read_without_the_gate_and_a_window_serves_one_page() {
        let perms = GuestPagePerms::READ_EXECUTE;
        let host = host_of(flat(perms), NoopProducerLander, ReadTrapMode::default());
        let mut cpu = core(&host);
        let far = WINDOWS as u64 + 3;
        for (reads, page) in (1_u64..).zip([3, 3, far, 3]) {
            assert_eq!(u64::from(cpu.read_code(va(page, 0)).unwrap()), page);
            assert_eq!(cpu.open_reads(), reads);
        }
        assert_eq!(u64::from(cpu.read_u32(va(far, 0xFFC)).unwrap()), far);
        assert_eq!(cpu.read_u8(va(5, 0)), Ok(5));
        assert_eq!(cpu.open_reads(), 6);
        assert_eq!(host.counters().gated_cpu_reads, 0);

        // Two pages, which need not be neighbours in guest RAM.
        assert_eq!(cpu.read_u64(va(5, 0xFFC)), Ok(5 | 6 << 32));
        assert_eq!(cpu.open_reads(), 6);
        assert_eq!(host.counters().gated_cpu_reads, 1);

        // What was written since is read, not what was there.
        let bytes = 0xD503_201F_u32.to_le_bytes();
        host.device_memory()
            .write_physical(at(3, 0), &bytes)
            .unwrap();
        assert_eq!(cpu.read_code(va(3, 0)), Ok(0xD503_201F));
    }

    #[test]
    fn the_session_is_told_of_the_reads_in_steps() {
        let perms = GuestPagePerms::READ_ONLY;
        let host = host_of(flat(perms), NoopProducerLander, ReadTrapMode::default());
        let mut cpu = core(&host);
        for _ in 1..TOLD_AT_ONCE {
            assert_eq!(cpu.read_u32(va(1, 0)), Ok(1));
        }
        assert_eq!(host.counters().open_cpu_reads, 0);
        assert_eq!(cpu.read_u32(va(1, 0)), Ok(1));
        assert_eq!(host.counters().open_cpu_reads, TOLD_AT_ONCE);
    }

    #[test]
    fn a_window_ends_with_its_mapping() {
        let perms = GuestPagePerms::READ_EXECUTE;
        let host = host_of(flat(perms), NoopProducerLander, ReadTrapMode::default());
        let mut cpu = core(&host);
        assert_eq!(cpu.read_code(va(1, 0)), Ok(1));
        let map = |page, perms| {
            let _ = host.translator().map_pages(va(1, 0), at(page, 0), 1, perms);
        };
        map(9, perms);
        assert_eq!(cpu.read_code(va(1, 0)), Ok(9));
        assert_eq!(cpu.open_reads(), 2);

        map(9, GuestPagePerms::READ_WRITE);
        let denied = cpu.read_code(va(1, 0)).unwrap_err();
        assert_eq!(denied.kind, MemoryFaultKind::PermissionDenied);
        assert_eq!(cpu.read_u32(va(1, 0)), Ok(9));
        let mut only_code = perms;
        only_code.read = false;
        map(9, only_code);
        let denied = cpu.read_u32(va(1, 0)).unwrap_err();
        assert_eq!(denied.kind, MemoryFaultKind::PermissionDenied);
        assert_eq!(cpu.read_code(va(1, 0)), Ok(9));

        let _ = host.translator().unmap_pages(va(1, 0), 1).unwrap();
        let gone = cpu.read_code(va(1, 0)).unwrap_err();
        assert_eq!(gone.kind, MemoryFaultKind::Unmapped);
        assert_eq!(cpu.open_reads(), 4);
    }

    #[test]
    fn the_gate_reads_what_a_producer_holds_and_what_a_cache_watches() {
        let host = host_of(
            flat(GuestPagePerms::READ_ONLY),
            Lander,
            ReadTrapMode::default(),
        );
        let mut cpu = core(&host);
        assert_eq!(cpu.read_u32(va(2, 0)), Ok(2));
        assert_eq!(cpu.read_u32(va(4, 0)), Ok(4));
        host.with_ledger_mut(|ledger| {
            let owner = ProducerOwner::Buffer(BufferHandle::from_raw_parts(7, 1).unwrap());
            let (work, fence) = (WorkSeq::new(1), GpuFenceSeq::new(1));
            ledger
                .mark_gpu_producer(owner, at(2, 0), PAGE, work, fence)
                .unwrap();
            let watched = [(at(4, 0), ByteLen::new(16))];
            let _ = ledger
                .arm_ro_and_snapshot_pages(&[PageIndex::new(4)], &watched)
                .unwrap();
        })
        .unwrap();
        assert!(cpu.read_u32(va(2, 0)).is_err());
        assert_eq!(cpu.read_u32(va(4, 0)), Ok(4));
        assert_eq!(cpu.open_reads(), 2);
        assert_eq!(host.counters().gated_cpu_reads, 2);
        assert_eq!(cpu.read_u32(va(3, 0)), Ok(3));
        assert_eq!(cpu.open_reads(), 3);
    }

    #[test]
    fn reads_that_are_compared_and_reads_of_a_closing_session_take_the_gate() {
        let perms = GuestPagePerms::READ_ONLY;
        let host = host_of(flat(perms), NoopProducerLander, ReadTrapMode::Verify);
        let mut cpu = core(&host);
        assert_eq!(cpu.read_u32(va(1, 0)), Ok(1));
        assert_eq!(cpu.open_reads(), 0);

        let host = host_of(flat(perms), NoopProducerLander, ReadTrapMode::default());
        let mut cpu = core(&host);
        assert_eq!(cpu.read_u32(va(1, 0)), Ok(1));
        host.begin_shutdown();
        assert!(cpu.read_u32(va(1, 0)).is_err());
        assert_eq!(host.counters().shutdown_rejected_ops, 1);
    }

    /// Maps address 0 to another page at the epoch read number `moves_at`.
    struct Moving {
        looks: AtomicU64,
        moves_at: u64,
    }

    impl GuestAddressTranslator for Moving {
        fn current_mapping_epoch(&self) -> MappingEpoch {
            let look = self.looks.fetch_add(1, Ordering::Relaxed);
            MappingEpoch::new(if look < self.moves_at { 1 } else { 2 })
        }

        fn translate_range(
            &self,
            addr: GuestVAddr,
            len: ByteLen,
            out: &mut Vec<GuestMappedSegment>,
        ) -> Result<MappingEpoch, GuestAccessError> {
            out.clear();
            let page = if self.looks.load(Ordering::Relaxed) <= self.moves_at {
                1
            } else {
                2
            };
            out.push(GuestMappedSegment {
                paddr: at(page, addr.get() & 0xFFF),
                len,
                perms: GuestPagePerms::READ_EXECUTE,
            });
            Ok(MappingEpoch::new(page))
        }
    }

    #[test]
    fn a_mapping_that_changes_under_the_read_is_seen() {
        for moves_at in [1, 3] {
            let looks = AtomicU64::new(0);
            let map = Moving { looks, moves_at };
            let host = host_of(map, NoopProducerLander, ReadTrapMode::default());
            let mut cpu = core(&host);
            // With one, the first read looks the page up and then finds it moved. With three, it
            // is the read that finds a window.
            if moves_at == 3 {
                assert_eq!(cpu.read_code(va(0, 0)), Ok(1));
            }
            assert_eq!(cpu.read_code(va(0, 0)), Ok(2));
            assert_eq!(cpu.read_code(va(0, 0)), Ok(2));
            assert_eq!(host.counters().gated_cpu_reads, 1);
        }
    }

    /// Has somebody else write page 1 when the mapping epoch is read for the second time, which is
    /// right after the bytes of the first read.
    struct Written {
        map: FlatGuestMap,
        looks: AtomicU64,
        host: OnceLock<Weak<HostMemory<Self, NoopProducerLander>>>,
    }

    impl GuestAddressTranslator for Written {
        fn current_mapping_epoch(&self) -> MappingEpoch {
            if self.looks.fetch_add(1, Ordering::Relaxed) == 1 {
                let host = self.host.get().and_then(Weak::upgrade).unwrap();
                host.write_physical_bytes(at(1, 0), &9_u32.to_le_bytes(), WriterId::CpuCore(0))
                    .unwrap();
            }
            self.map.current_mapping_epoch()
        }

        fn translate_range(
            &self,
            addr: GuestVAddr,
            len: ByteLen,
            out: &mut Vec<GuestMappedSegment>,
        ) -> Result<MappingEpoch, GuestAccessError> {
            self.map.translate_range(addr, len, out)
        }
    }

    #[test]
    fn a_page_that_is_closed_and_opened_under_the_read_is_read_again() {
        let map = Written {
            map: flat(GuestPagePerms::READ_ONLY),
            looks: AtomicU64::new(0),
            host: OnceLock::new(),
        };
        let host = Arc::new(host_of(map, NoopProducerLander, ReadTrapMode::default()));
        host.translator().host.set(Arc::downgrade(&host)).unwrap();
        let mut cpu = core(&host);
        assert_eq!(cpu.read_u32(va(1, 0)), Ok(9));
        assert_eq!(host.counters().gated_cpu_reads, 1);
        assert_eq!(cpu.read_u32(va(1, 0)), Ok(9));
        assert_eq!(host.counters().gated_cpu_reads, 1);
    }
}
