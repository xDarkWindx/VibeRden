//! Addresses of storage buffers that a game keeps in tables (`gpu_pointer_read=known`): the last
//! one read stands for one that only the GPU has, so that no draw waits for it.
use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_types::{ByteLen, GpuVAddr};

use super::dirty_records::PIECE_BYTES;
use super::dirty_ssbo::DirtySsboIndex;
use crate::maxwell_3d::Vk3dPerfAtomics;
use crate::resident_surfaces::FxHashMap;

/// After so many uses in a row the next read waits, which bounds how old an address can get.
const MAX_USES: u32 = 64;
/// Beyond this the tables are forgotten and read again.
const MAX_KNOWN: usize = 4096;

/// An address as it was read last.
#[derive(Debug, Clone, Copy)]
struct Known {
    address: u64,
    /// How often it stood for one that only the GPU had since then.
    uses: u32,
}

/// The addresses read from tables, by the guest address of their entry.
pub(super) struct KnownPointers {
    entries: FxHashMap<u64, Known>,
    dirty_ssbos: Arc<DirtySsboIndex>,
    perf: Arc<Vk3dPerfAtomics>,
}

impl KnownPointers {
    pub(super) fn new(dirty_ssbos: Arc<DirtySsboIndex>, perf: Arc<Vk3dPerfAtomics>) -> Self {
        Self {
            entries: FxHashMap::default(),
            dirty_ssbos,
            perf,
        }
    }

    /// The address in the entry at `entry_va`, if only the GPU has it now and guest memory still has
    /// the one that was read last. The guest may have written another one there since.
    fn stand_in(&mut self, entry_va: u64, bus: &dyn GpuMemoryBus) -> Option<u64> {
        let known = self.entries.get_mut(&entry_va)?;
        if known.uses >= MAX_USES || !self.dirty_ssbos.overlaps_exact_va(entry_va, 8) {
            return None;
        }
        let mut at = Vec::with_capacity(1);
        bus.resolve_gpu_physical_ranges(GpuVAddr::new(entry_va), ByteLen::new(8), &mut at)
            .ok()?;
        let &[(phys, 8)] = at.as_slice() else {
            return None;
        };
        let mut memory = [0u8; 8];
        if !bus.read_marked_physical_bytes(phys, &mut memory)
            || u64::from_le_bytes(memory) != known.address
        {
            return None;
        }
        known.uses = known.uses.saturating_add(1);
        // The GPU copies it back as soon as it wrote it, so the next read finds it without a wait.
        self.dirty_ssbos.record_read_history(entry_va / PIECE_BYTES);
        self.perf.known_pointers.fetch_add(1, Ordering::Relaxed);
        Some(known.address)
    }

    fn note(&mut self, entry_va: u64, address: u64) {
        if address == 0 {
            // An empty entry is one that is still to be filled: a draw would go without its buffer.
            return;
        }
        if self.entries.len() >= MAX_KNOWN && !self.entries.contains_key(&entry_va) {
            self.entries.clear();
        }
        let known = Known { address, uses: 0 };
        if let Some(before) = self.entries.insert(entry_va, known)
            && before.uses != 0
            && before.address != address
        {
            self.perf
                .known_pointers_outdated
                .fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Reads the address in the entry of a table at `entry_va`. Without `known` it waits for the GPU
/// wherever that may have written the entry.
pub(super) fn read_pointer(
    entry_va: u64,
    known: Option<&mut KnownPointers>,
    bus: &mut dyn GpuMemoryBus,
) -> Result<u64, GpuExecError> {
    let mut raw = [0u8; 8];
    let Some(known) = known else {
        bus.read_gpu(GpuVAddr::new(entry_va), &mut raw)?;
        return Ok(u64::from_le_bytes(raw));
    };
    if let Some(address) = known.stand_in(entry_va, bus) {
        return Ok(address);
    }
    bus.read_gpu(GpuVAddr::new(entry_va), &mut raw)?;
    let address = u64::from_le_bytes(raw);
    known.note(entry_va, address);
    Ok(address)
}

#[cfg(test)]
mod tests {
    use super::*;
    use viberden_gpu_core::maxwell::GpuMemoryReader;

    const TABLE: u64 = 0x7_0000;

    /// One table whose entry the GPU may hold a newer value of. A read brings that to memory.
    #[derive(Default)]
    struct TableBus {
        memory: u64,
        on_gpu: Option<u64>,
        waits: u32,
        dirty: Arc<DirtySsboIndex>,
    }

    impl TableBus {
        fn gpu_writes(&mut self, address: u64) {
            let span = [(0, 0x40)];
            self.dirty
                .insert_dirty_spans(TABLE, 9, 1, &span, &span, &[(0, TABLE, 0x40)]);
            self.on_gpu = Some(address);
        }
    }

    impl GpuMemoryReader for TableBus {
        fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            assert_eq!(gpu_va.get(), TABLE + 8);
            if let Some(address) = self.on_gpu.take() {
                self.waits = self.waits.saturating_add(1);
                self.memory = address;
                let _ = self.dirty.take_all();
            }
            dst.copy_from_slice(&self.memory.to_le_bytes());
            Ok(())
        }
    }

    impl GpuMemoryBus for TableBus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }
        fn gpu_ticks(&self) -> u64 {
            0
        }
        fn resolve_gpu_physical_ranges(
            &self,
            gpu_va: GpuVAddr,
            len: ByteLen,
            out: &mut Vec<(u64, u64)>,
        ) -> Result<(), GpuExecError> {
            out.push((gpu_va.get(), len.get()));
            Ok(())
        }
        fn read_marked_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
            assert_eq!(phys, TABLE + 8);
            dst.copy_from_slice(&self.memory.to_le_bytes());
            true
        }
    }

    fn scene() -> (TableBus, KnownPointers, Arc<Vk3dPerfAtomics>) {
        let bus = TableBus {
            memory: 0x5000,
            ..TableBus::default()
        };
        let perf = Arc::new(Vk3dPerfAtomics::default());
        let known = KnownPointers::new(Arc::clone(&bus.dirty), Arc::clone(&perf));
        (bus, known, perf)
    }

    #[test]
    fn a_known_address_stands_for_the_one_on_the_gpu_and_the_exact_mode_waits() {
        let (mut bus, mut known, perf) = scene();
        assert_eq!(
            read_pointer(TABLE + 8, Some(&mut known), &mut bus),
            Ok(0x5000)
        );
        bus.gpu_writes(0x5000);
        assert_eq!(
            read_pointer(TABLE + 8, Some(&mut known), &mut bus),
            Ok(0x5000)
        );
        assert_eq!(
            (bus.waits, perf.known_pointers.load(Ordering::Relaxed)),
            (0, 1)
        );
        let mut asked = Vec::new();
        let _ = bus.dirty.snapshot_active_read_history(&mut asked);
        assert_eq!(asked, [(TABLE + 8) / PIECE_BYTES]);

        assert_eq!(read_pointer(TABLE + 8, None, &mut bus), Ok(0x5000));
        assert_eq!(bus.waits, 1);
    }

    #[test]
    fn the_first_read_and_one_after_the_guest_wrote_the_entry_wait() {
        let (mut bus, mut known, perf) = scene();
        bus.gpu_writes(0x6000);
        assert_eq!(
            read_pointer(TABLE + 8, Some(&mut known), &mut bus),
            Ok(0x6000)
        );
        assert_eq!(bus.waits, 1);
        bus.gpu_writes(0x7000);
        bus.memory = 0x6800;
        assert_eq!(
            read_pointer(TABLE + 8, Some(&mut known), &mut bus),
            Ok(0x7000)
        );
        assert_eq!(
            (bus.waits, perf.known_pointers.load(Ordering::Relaxed)),
            (2, 0)
        );
    }

    #[test]
    fn nothing_stands_for_an_entry_that_was_empty() {
        let (mut bus, mut known, perf) = scene();
        for (memory, on_gpu) in [(0, 0x6000), (0x5000, 0), (0, 0x7000)] {
            bus.memory = memory;
            let _ = read_pointer(TABLE + 8, Some(&mut known), &mut bus);
            if memory == 0 {
                bus.gpu_writes(on_gpu);
                assert_eq!(
                    read_pointer(TABLE + 8, Some(&mut known), &mut bus),
                    Ok(on_gpu)
                );
            }
        }
        assert_eq!(perf.known_pointers.load(Ordering::Relaxed), 0);
        assert_eq!(bus.waits, 2);
    }

    #[test]
    fn only_a_used_address_that_changed_counts_and_too_many_are_forgotten() {
        let (mut bus, mut known, perf) = scene();
        let outdated = || perf.known_pointers_outdated.load(Ordering::Relaxed);
        known.note(TABLE + 8, 0x4000);
        known.note(TABLE + 8, 0x5000);
        assert_eq!(outdated(), 0, "nobody used the first one");
        bus.gpu_writes(0x5000);
        let _ = read_pointer(TABLE + 8, Some(&mut known), &mut bus);
        assert_eq!(perf.known_pointers.load(Ordering::Relaxed), 1);
        known.note(TABLE + 8, 0x5000);
        assert_eq!(outdated(), 0, "it was right");

        let entries = u64::try_from(MAX_KNOWN).unwrap();
        for entry in 1..entries {
            known.note(entry * 8, 0x5000);
        }
        known.note(8, 0x6000);
        assert_eq!(known.entries.len(), MAX_KNOWN, "a known one takes no room");
        known.note(entries * 8, 0x5000);
        assert_eq!(known.entries.len(), 1);
    }

    #[test]
    fn an_address_that_the_gpu_changed_is_used_for_a_while_found_and_counted() {
        let (mut bus, mut known, perf) = scene();
        let _ = read_pointer(TABLE + 8, Some(&mut known), &mut bus);
        bus.gpu_writes(0x9000);
        for _ in 0..MAX_USES {
            assert_eq!(
                read_pointer(TABLE + 8, Some(&mut known), &mut bus),
                Ok(0x5000)
            );
        }
        assert_eq!(perf.known_pointers_outdated.load(Ordering::Relaxed), 0);
        assert_eq!(
            read_pointer(TABLE + 8, Some(&mut known), &mut bus),
            Ok(0x9000)
        );
        assert_eq!(
            (
                bus.waits,
                perf.known_pointers_outdated.load(Ordering::Relaxed)
            ),
            (1, 1)
        );
        // From here the new one is known, and nothing is owed.
        assert_eq!(
            read_pointer(TABLE + 8, Some(&mut known), &mut bus),
            Ok(0x9000)
        );
        assert_eq!(
            perf.known_pointers.load(Ordering::Relaxed),
            u64::from(MAX_USES)
        );
    }
}
