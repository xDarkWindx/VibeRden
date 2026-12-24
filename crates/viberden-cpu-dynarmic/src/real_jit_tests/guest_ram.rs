//! Guest memory that generated code reaches directly: one part with code and two with data.
#![expect(
    clippy::arithmetic_side_effects,
    reason = "three parts of a few pages each"
)]

use std::ops::ControlFlow;
use std::sync::Arc;

use viberden_host_mem::{
    DeviceMemory, FastmemArena, FlatGuestMap, GuestPagePerms, HostCpuMemoryAdapter, HostMemory,
    HostMemoryConfig, NoopProducerLander, VaBackingUpdate, probe_allocation_granularity,
    probe_host_page_size,
};
use viberden_types::addr::GuestPAddr;
use viberden_types::{GUEST_PAGE_SIZE, MappingEpoch, WriterId};

use super::*;

pub(super) type RamEnv<'a> = HostCpuMemoryAdapter<'a, FlatGuestMap, NoopProducerLander>;

pub(super) struct GuestRam {
    pub(super) host: HostMemory<FlatGuestMap, NoopProducerLander>,
    pub(super) arena: Arc<FastmemArena>,
    /// Length of each part, and address of the first one.
    pub(super) part: u64,
    cores: u8,
}

const LOADER: WriterId = WriterId::HleService(0);

impl GuestRam {
    pub(super) fn new(cores: u8) -> Self {
        let host_page_size = probe_host_page_size().unwrap();
        let part = probe_allocation_granularity().unwrap();
        let dram_bytes = ByteLen::new(part * 3);
        let (memory, arena) =
            DeviceMemory::new_shared_with_fastmem(dram_bytes, host_page_size, 36).unwrap();
        let host = HostMemory::with_fastmem(
            HostMemoryConfig {
                dram_bytes,
                host_page_size,
                rewatch: viberden_memory_model::PageRewatchConfig::Always,
                read_trap_mode: viberden_memory_model::ReadTrapMode::Owner,
                write_log_max_writers: 4,
                write_log_capacity_per_writer: 4096,
                max_land_revalidation_retries: 4,
            },
            memory,
            FlatGuestMap::new(),
            NoopProducerLander,
            Arc::clone(&arena),
        )
        .unwrap();
        host.register_writer(LOADER).unwrap();
        for core in 0..cores {
            host.register_writer(WriterId::CpuCore(core)).unwrap();
        }
        let ram = Self {
            host,
            arena,
            part,
            cores,
        };
        let parts = [
            (ram.code(), GuestPagePerms::READ_EXECUTE),
            (ram.data(), GuestPagePerms::READ_WRITE),
            (ram.more_data(), GuestPagePerms::READ_WRITE),
        ];
        for (epoch, (va, perms)) in (1..).zip(parts) {
            let (pa, va, len) = (ram.physical(va), GuestVAddr::new(va), ByteLen::new(part));
            ram.host
                .apply_va_backing_change(
                    &[(pa, len)],
                    &[VaBackingUpdate {
                        va_start: va,
                        len,
                        mapping: Some((pa, perms)),
                    }],
                    MappingEpoch::new(epoch),
                    |map| map.prepare_map_pages(va, pa, part / GUEST_PAGE_SIZE, perms),
                    |_, prepared| {
                        let _ = prepared.commit();
                    },
                )
                .unwrap();
        }
        ram
    }

    pub(super) const fn code(&self) -> u64 {
        self.part
    }

    pub(super) const fn data(&self) -> u64 {
        self.part * 2
    }

    pub(super) const fn more_data(&self) -> u64 {
        self.part * 3
    }

    const fn physical(&self, va: u64) -> GuestPAddr {
        GuestPAddr::new(va - self.part)
    }

    pub(super) fn write(&self, va: u64, bytes: &[u8]) {
        self.host
            .write_physical_bytes(self.physical(va), bytes, LOADER)
            .unwrap();
    }

    pub(super) fn write_code(&self, va: u64, code: &[u32]) {
        let bytes: Vec<u8> = code.iter().flat_map(|word| word.to_le_bytes()).collect();
        self.write(va, &bytes);
    }

    pub(super) fn read<const N: usize>(&self, va: u64) -> [u8; N] {
        let mut bytes = [0; N];
        self.host
            .read_physical_bytes(self.physical(va), &mut bytes)
            .unwrap();
        bytes
    }

    pub(super) fn env(&self, core: u8) -> RamEnv<'_> {
        HostCpuMemoryAdapter::new(&self.host, core, 1_000_000, CNTFRQ_DEFAULT).unwrap()
    }

    pub(super) fn core<'a>(
        &self,
        image: &LoadedDynarmicImage,
        monitor: &ExclusiveMonitor,
        config: &ViberdenCpuConfig,
        mode: CoreExecutionMode,
    ) -> DynarmicA64<RamEnv<'a>> {
        let arena = crate::fastmem_arena_owner(Arc::clone(&self.arena)).unwrap();
        DynarmicA64::new_with_fastmem(image.clone(), monitor, config, mode, arena).unwrap()
    }

    /// After the environments and the cores are gone.
    pub(super) fn close(self) {
        let _ = self.host.drain_write_log(|_| ControlFlow::Continue(()));
        for core in 0..self.cores {
            self.host
                .unregister_writer(WriterId::CpuCore(core))
                .unwrap();
        }
        self.host.unregister_writer(LOADER).unwrap();
        self.host.begin_shutdown();
        self.host.drain_and_close();
    }
}
