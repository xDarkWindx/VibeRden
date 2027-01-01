//! Data that the guest CPU reads from or writes to an address that the game never mapped.
//!
//! The console ends the game there, and so does a session by default. With a sink
//! (`unmapped_access=zero`) such a read gives zeros, such a write goes nowhere, and the sink hears
//! of each one.

use std::fmt;
use std::sync::OnceLock;

use viberden_types::cpu::{CpuMemoryFault, MemoryFaultKind};

/// Hears of every access that was let pass, on the thread of the guest core that made it.
pub type UnmappedAccessSink = Box<dyn Fn(&CpuMemoryFault) + Send + Sync>;

/// What a session does with them.
#[derive(Default)]
pub(crate) struct UnmappedAccesses {
    sink: OnceLock<UnmappedAccessSink>,
}

impl UnmappedAccesses {
    /// From now on they pass. The first sink of a session stays.
    pub(crate) fn pass_to(&self, sink: UnmappedAccessSink) {
        let _ = self.sink.set(sink);
    }

    /// What an access that failed gives the guest: `instead` if it may pass, or its fault.
    pub(crate) fn settle<V>(&self, fault: CpuMemoryFault, instead: V) -> Result<V, CpuMemoryFault> {
        match self.sink.get() {
            Some(sink) if fault.kind == MemoryFaultKind::Unmapped => {
                sink(&fault);
                Ok(instead)
            }
            _ => Err(fault),
        }
    }
}

impl fmt::Debug for UnmappedAccesses {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UnmappedAccesses")
            .field("pass", &self.sink.get().is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use viberden_memory_model::{PageRewatchConfig, ReadTrapMode};
    use viberden_types::cpu::{
        CpuEnv, CpuMemoryFault, DataCacheOp, MemoryAccessKind, MemoryFaultKind,
    };
    use viberden_types::{
        ByteLen, GUEST_PAGE_SIZE, GuestPAddr, GuestVAddr, HostPageSize, WriterId,
    };

    use crate::{
        FlatGuestMap, GuestPagePerms, HostCpuMemoryAdapter, HostMemory, HostMemoryConfig,
        NoopProducerLander,
    };

    /// Page 1 may be written and page 2 only read; nothing else is mapped.
    const OWN: u64 = GUEST_PAGE_SIZE;
    const READ_ONLY: u64 = 2 * GUEST_PAGE_SIZE;
    const NOWHERE: u64 = 8;

    fn host() -> HostMemory<FlatGuestMap, NoopProducerLander> {
        let map = FlatGuestMap::new();
        for (at, perms) in [
            (OWN, GuestPagePerms::READ_WRITE),
            (READ_ONLY, GuestPagePerms::READ_ONLY),
        ] {
            let _ = map
                .map_pages(GuestVAddr::new(at), GuestPAddr::new(at), 1, perms)
                .unwrap();
        }
        let config = HostMemoryConfig {
            dram_bytes: ByteLen::new(4 * GUEST_PAGE_SIZE),
            host_page_size: HostPageSize::new(GUEST_PAGE_SIZE).unwrap(),
            rewatch: PageRewatchConfig::Always,
            read_trap_mode: ReadTrapMode::default(),
            write_log_max_writers: 2,
            write_log_capacity_per_writer: 8,
            max_land_revalidation_retries: 2,
        };
        let host = HostMemory::new(config, map, NoopProducerLander).unwrap();
        host.register_writer(WriterId::CpuCore(0)).unwrap();
        host
    }

    fn fault(addr: u64, size: u64, access: MemoryAccessKind) -> CpuMemoryFault {
        CpuMemoryFault {
            addr: GuestVAddr::new(addr),
            size: ByteLen::new(size),
            access,
            kind: MemoryFaultKind::Unmapped,
        }
    }

    #[test]
    fn a_game_ends_at_memory_that_it_never_mapped() {
        let host = host();
        let mut cpu = HostCpuMemoryAdapter::new(&host, 0, 0, 19_200_000).unwrap();
        let at = GuestVAddr::new(NOWHERE);
        let read = fault(NOWHERE, 4, MemoryAccessKind::Read);
        let write = fault(NOWHERE, 4, MemoryAccessKind::Write);
        assert_eq!(cpu.read_u32(at), Err(read));
        assert_eq!(cpu.read_exclusive_u32(at), Err(read));
        assert_eq!(cpu.write_u32(at, 1), Err(write));
        assert_eq!(cpu.write_exclusive_u32(at, 1, 0), Err(write));
        assert_eq!(
            cpu.data_cache_op(DataCacheOp::ZeroByVa, at),
            Err(fault(0, 64, MemoryAccessKind::Write))
        );
    }

    #[test]
    fn with_a_sink_it_reads_zeros_there_and_goes_on() {
        let host = host();
        let heard = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&heard);
        host.pass_unmapped_accesses(Box::new(move |fault| sink.lock().unwrap().push(*fault)));
        let mut cpu = HostCpuMemoryAdapter::new(&host, 0, 0, 19_200_000).unwrap();
        let at = GuestVAddr::new(NOWHERE);
        assert_eq!(cpu.read_u32(at), Ok(0));
        assert_eq!(cpu.read_exclusive_u64(at), Ok(0));
        assert_eq!(cpu.write_u16(at, 7), Ok(()));
        // A loop around an exclusive pair ends only when the write says that it was done.
        assert_eq!(cpu.write_exclusive_u32(at, 7, 0), Ok(true));
        assert_eq!(cpu.data_cache_op(DataCacheOp::ZeroByVa, at), Ok(()));
        let all = [
            fault(NOWHERE, 4, MemoryAccessKind::Read),
            fault(NOWHERE, 8, MemoryAccessKind::Read),
            fault(NOWHERE, 2, MemoryAccessKind::Write),
            fault(NOWHERE, 4, MemoryAccessKind::Write),
            fault(0, 64, MemoryAccessKind::Write),
        ];
        assert_eq!(*heard.lock().unwrap(), all);

        // Half of it is the game's own: nothing of that half is read or changed.
        let edge = GuestVAddr::new(OWN - 4);
        assert_eq!(cpu.write_u32(GuestVAddr::new(OWN), 0x1234_5678), Ok(()));
        assert_eq!(cpu.read_u64(edge), Ok(0));
        assert_eq!(cpu.write_u64(edge, u64::MAX), Ok(()));
        assert_eq!(cpu.read_u32(GuestVAddr::new(OWN)), Ok(0x1234_5678));
        assert_eq!(heard.lock().unwrap().len(), all.len() + 2);
    }

    #[test]
    fn what_is_mapped_but_forbidden_ends_it_all_the_same() {
        let host = host();
        host.pass_unmapped_accesses(Box::new(|fault| panic!("{fault:?} passed")));
        let mut cpu = HostCpuMemoryAdapter::new(&host, 0, 0, 19_200_000).unwrap();
        let denied = cpu.write_u32(GuestVAddr::new(READ_ONLY), 1).unwrap_err();
        assert_eq!(denied.kind, MemoryFaultKind::PermissionDenied);
        // There is no code to go on with.
        let code = cpu.read_code(GuestVAddr::new(0)).unwrap_err();
        assert_eq!(code.kind, MemoryFaultKind::Unmapped);
    }
}
