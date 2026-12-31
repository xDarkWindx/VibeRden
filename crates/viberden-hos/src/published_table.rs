//! Lock-free-readable published page table ([`PublishedPageTable`]) and atomic mapping batches
//! ([`MappingChangeBatch`]).
//!
//! Decouples guest memory translation (`GuestAddressTranslator` leaf read-lock) from `KernelLock`:
//! every live mutation of `KPageTable` produces a [`MappingChangeBatch`] that is applied to
//! [`PublishedPageTable`] under the strict lock order (`KernelLock -> SessionCoherenceGate ->
//! PublishedPageTable write-lock -> FastmemArena`). `PendingZero` reservations are never published.

use viberden_types::{ByteLen, GuestPAddr, GuestVAddr, MappingEpoch};

use crate::memory_types::MemoryPermission;
use crate::page_table::PageTableError;

/// Single virtual-address mapping transition emitted by `KPageTable` for publication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum VaMappingUpdate {
    /// Maps or replaces `[va_start, va_start + len)` to `[paddr, paddr + len)` with `perms`.
    Map {
        /// Starting guest virtual address.
        va_start: GuestVAddr,
        /// Mapping length in bytes.
        len: ByteLen,
        /// Starting guest physical address.
        paddr: GuestPAddr,
        /// Effective guest memory permissions.
        perms: MemoryPermission,
    },
    /// Unmaps `[va_start, va_start + len)`, splitting any partially overlapping runs.
    Unmap {
        /// Starting guest virtual address.
        va_start: GuestVAddr,
        /// Unmap length in bytes.
        len: ByteLen,
    },
}

/// Atomic batch of live virtual mapping updates and affected physical ranges at `new_epoch`.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct MappingChangeBatch {
    /// Monotonic session [`MappingEpoch`] stamped after the mutation committed.
    pub new_epoch: MappingEpoch,
    /// Ordered virtual-address mapping updates to apply to [`PublishedPageTable`].
    pub va_updates: Vec<VaMappingUpdate>,
    /// Physical ranges whose mappings changed (for coherence invalidation / fastmem updates).
    pub physical_stamps: Vec<(GuestPAddr, ByteLen)>,
    /// Physical ranges whose ownership was released back to the host allocator (populated only
    /// by `KPageTable::shrink_heap`; alias and shared-memory unmaps leave this empty).
    pub released_physical: Vec<(GuestPAddr, ByteLen)>,
}

/// Disjoint, coalesced virtual-to-physical run stored inside [`PublishedPageTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct PublishedVaRun {
    /// Starting guest virtual address.
    pub va_start: GuestVAddr,
    /// Run length in bytes (always non-zero).
    pub len: ByteLen,
    /// Starting guest physical address.
    pub paddr: GuestPAddr,
    /// Effective guest memory permissions.
    pub perms: MemoryPermission,
}

/// Contiguous translated physical segment returned by `PublishedPageTable::translate_range`
/// and `KPageTable::translate_va`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VaTranslation {
    /// Starting guest physical address for this segment.
    pub paddr: GuestPAddr,
    /// Contiguous physical byte length.
    pub len: ByteLen,
    /// Effective guest memory permissions.
    pub permission: MemoryPermission,
    /// Session [`MappingEpoch`] at which this translation was observed.
    pub epoch: MappingEpoch,
}

/// Sorted, disjoint, coalesced snapshot of live guest virtual mappings.
///
/// Designed to sit behind a leaf `RwLock<PublishedPageTable>` so memory translators read without
/// acquiring `KernelLock`.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct PublishedPageTable {
    runs: Vec<PublishedVaRun>,
    epoch: MappingEpoch,
    /// Where executable memory came, went or changed since [`Self::take_code_changes`], from
    /// [`Self::watch_code`] on.
    code_changes: Option<Vec<(GuestVAddr, ByteLen)>>,
}

impl PublishedPageTable {
    /// Creates an empty published table stamped with `initial_epoch`.
    #[must_use]
    pub const fn new(initial_epoch: MappingEpoch) -> Self {
        Self {
            runs: Vec::new(),
            epoch: initial_epoch,
            code_changes: None,
        }
    }

    /// Returns the currently published [`MappingEpoch`].
    #[must_use]
    pub const fn current_epoch(&self) -> MappingEpoch {
        self.epoch
    }

    /// The mappings are as they were, but the session counts from `epoch` on.
    pub(crate) const fn set_epoch(&mut self, epoch: MappingEpoch) {
        self.epoch = epoch;
    }

    /// Returns the sorted slice of currently published virtual runs.
    #[must_use]
    pub fn runs(&self) -> &[PublishedVaRun] {
        &self.runs
    }

    /// Returns the number of coalesced virtual runs currently published.
    #[must_use]
    pub fn len(&self) -> usize {
        self.runs.len()
    }

    /// Returns `true` when no virtual runs are published.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.runs.is_empty()
    }

    /// Atomically applies all updates in `batch`, splitting/replacing overlapping runs, coalescing
    /// adjacent runs with contiguous `paddr` and equal `perms`, and advancing `current_epoch`.
    ///
    /// Pre-validates epoch monotonicity and every update in `batch.va_updates` before mutating
    /// `self.runs` or `self.epoch`; fails closed with [`PageTableError::NonMonotonicEpoch`] or
    /// [`PageTableError::AddressOverflow`] while leaving the table completely unchanged on error.
    pub fn apply_batch(&mut self, batch: &MappingChangeBatch) -> Result<(), PageTableError> {
        if batch.new_epoch < self.epoch
            || (batch.new_epoch == self.epoch && !batch.va_updates.is_empty())
        {
            return Err(PageTableError::NonMonotonicEpoch {
                current: self.epoch,
                proposed: batch.new_epoch,
            });
        }

        for &update in &batch.va_updates {
            match update {
                VaMappingUpdate::Unmap { va_start, len } => {
                    if !len.is_zero() && va_start.get().checked_add(len.get()).is_none() {
                        return Err(PageTableError::AddressOverflow {
                            addr: va_start,
                            len,
                        });
                    }
                }
                VaMappingUpdate::Map {
                    va_start,
                    len,
                    paddr,
                    ..
                } => {
                    if !len.is_zero()
                        && (va_start.get().checked_add(len.get()).is_none()
                            || paddr.get().checked_add(len.get()).is_none())
                    {
                        return Err(PageTableError::AddressOverflow {
                            addr: va_start,
                            len,
                        });
                    }
                }
            }
        }

        for &update in &batch.va_updates {
            match update {
                VaMappingUpdate::Map {
                    va_start,
                    len,
                    paddr,
                    perms,
                } => {
                    if perms.contains(MemoryPermission::EXECUTE) {
                        if let Some(changes) = &mut self.code_changes
                            && !len.is_zero()
                        {
                            changes.push((va_start, len));
                        }
                    } else {
                        self.note_code(va_start, len);
                    }
                    self.apply_map(va_start, len, paddr, perms);
                }
                VaMappingUpdate::Unmap { va_start, len } => {
                    self.note_code(va_start, len);
                    self.apply_unmap(va_start, len);
                }
            }
        }
        self.epoch = batch.new_epoch;
        Ok(())
    }

    /// Translates `[addr, addr + len)` via binary search without acquiring `KernelLock`.
    ///
    /// Clears `out` before populating contiguous [`VaTranslation`] segments (reusing `out`'s
    /// capacity across calls) and returns the [`MappingEpoch`] at which the translation was read.
    /// Fails closed on `AddressOverflow` or any `Unmapped` gap, leaving `out` empty on error.
    pub fn translate_range(
        &self,
        addr: GuestVAddr,
        len: ByteLen,
        out: &mut Vec<VaTranslation>,
    ) -> Result<MappingEpoch, PageTableError> {
        out.clear();
        let Some(end) = addr.get().checked_add(len.get()) else {
            return Err(PageTableError::AddressOverflow { addr, len });
        };
        if len.is_zero() {
            return Ok(self.epoch);
        }

        let mut idx = self
            .runs
            .partition_point(|r| r.va_start.get().saturating_add(r.len.get()) <= addr.get());
        let mut cursor = addr.get();

        while cursor < end {
            let Some(run) = self.runs.get(idx) else {
                out.clear();
                return Err(PageTableError::Unmapped {
                    addr: GuestVAddr::new(cursor),
                });
            };
            if run.va_start.get() > cursor {
                out.clear();
                return Err(PageTableError::Unmapped {
                    addr: GuestVAddr::new(cursor),
                });
            }

            let run_end = run.va_start.get().saturating_add(run.len.get());
            let offset = cursor.saturating_sub(run.va_start.get());
            let seg_end = run_end.min(end);
            let seg_len = seg_end.saturating_sub(cursor);
            let Some(seg_paddr) = run.paddr.get().checked_add(offset) else {
                out.clear();
                return Err(PageTableError::AddressOverflow {
                    addr: GuestVAddr::new(cursor),
                    len: ByteLen::new(seg_len),
                });
            };

            out.push(VaTranslation {
                paddr: GuestPAddr::new(seg_paddr),
                len: ByteLen::new(seg_len),
                permission: run.perms,
                epoch: self.epoch,
            });
            cursor = seg_end;
            idx = idx.saturating_add(1);
        }

        Ok(self.epoch)
    }

    /// Notes changes of code from here on, for cores that begin to run. What the loader mapped is
    /// no change to them, and a table without cores has nobody to take the notes.
    pub fn watch_code(&mut self) {
        self.code_changes = Some(Vec::new());
    }

    /// Takes the addresses whose translated code the cores must forget. Games give memory back
    /// hundreds of times per second, and none of it ever held code.
    #[must_use]
    pub fn take_code_changes(&mut self) -> Vec<(GuestVAddr, ByteLen)> {
        self.code_changes.as_mut().map_or_default(core::mem::take)
    }

    /// Remembers the executable parts of `[va_start, va_start + len)`, about to change.
    fn note_code(&mut self, va_start: GuestVAddr, len: ByteLen) {
        let Some(changes) = &mut self.code_changes else {
            return;
        };
        let start = va_start.get();
        let end = start.saturating_add(len.get());
        let first = self
            .runs
            .partition_point(|r| r.va_start.get().saturating_add(r.len.get()) <= start);
        for run in self.runs.iter().skip(first) {
            let from = run.va_start.get().max(start);
            let to = run.va_start.get().saturating_add(run.len.get()).min(end);
            if from >= to {
                break;
            }
            if run.perms.contains(MemoryPermission::EXECUTE) {
                changes.push((GuestVAddr::new(from), ByteLen::new(to.saturating_sub(from))));
            }
        }
    }

    fn apply_unmap(&mut self, va_start: GuestVAddr, len: ByteLen) {
        if len.is_zero() {
            return;
        }
        let start = va_start.get();
        let Some(end) = start.checked_add(len.get()) else {
            return;
        };

        let first = self
            .runs
            .partition_point(|r| r.va_start.get().saturating_add(r.len.get()) <= start);
        let Some(tail) = self.runs.get(first..) else {
            return;
        };
        let overlap_count = tail.partition_point(|r| r.va_start.get() < end);
        if overlap_count == 0 {
            return;
        }
        let last = first.saturating_add(overlap_count);

        let mut left_remnant: Option<PublishedVaRun> = None;
        let mut right_remnant: Option<PublishedVaRun> = None;

        if let Some(&first_run) = self.runs.get(first) {
            let run_start = first_run.va_start.get();
            if run_start < start {
                left_remnant = Some(PublishedVaRun {
                    va_start: first_run.va_start,
                    len: ByteLen::new(start.saturating_sub(run_start)),
                    paddr: first_run.paddr,
                    perms: first_run.perms,
                });
            }
        }
        if let Some(last_idx) = last.checked_sub(1)
            && let Some(&last_run) = self.runs.get(last_idx)
        {
            let run_start = last_run.va_start.get();
            let run_end = run_start.saturating_add(last_run.len.get());
            if run_end > end {
                let right_offset = end.saturating_sub(run_start);
                right_remnant = Some(PublishedVaRun {
                    va_start: GuestVAddr::new(end),
                    len: ByteLen::new(run_end.saturating_sub(end)),
                    paddr: GuestPAddr::new(last_run.paddr.get().saturating_add(right_offset)),
                    perms: last_run.perms,
                });
            }
        }

        self.runs.splice(
            first..last,
            [left_remnant, right_remnant].into_iter().flatten(),
        );
    }

    fn apply_map(
        &mut self,
        va_start: GuestVAddr,
        len: ByteLen,
        paddr: GuestPAddr,
        perms: MemoryPermission,
    ) {
        if len.is_zero() {
            return;
        }
        let start = va_start.get();
        if start.checked_add(len.get()).is_none() || paddr.get().checked_add(len.get()).is_none() {
            return;
        }

        self.apply_unmap(va_start, len);

        let idx = match self.runs.binary_search_by_key(&start, |r| r.va_start.get()) {
            Ok(i) | Err(i) => i,
        };
        let mut replace_start = idx;
        let mut replace_end = idx;
        let mut merged = PublishedVaRun {
            va_start,
            len,
            paddr,
            perms,
        };

        if let Some(prev_idx) = idx.checked_sub(1)
            && let Some(&left) = self.runs.get(prev_idx)
            && Self::can_coalesce(left, merged)
        {
            merged = PublishedVaRun {
                va_start: left.va_start,
                len: ByteLen::new(left.len.get().saturating_add(merged.len.get())),
                paddr: left.paddr,
                perms: merged.perms,
            };
            replace_start = prev_idx;
        }

        if let Some(&right) = self.runs.get(idx)
            && Self::can_coalesce(merged, right)
        {
            merged = PublishedVaRun {
                va_start: merged.va_start,
                len: ByteLen::new(merged.len.get().saturating_add(right.len.get())),
                paddr: merged.paddr,
                perms: merged.perms,
            };
            replace_end = idx.saturating_add(1);
        }

        self.runs.splice(replace_start..replace_end, [merged]);
    }

    const fn can_coalesce(left: PublishedVaRun, right: PublishedVaRun) -> bool {
        if left.perms.raw() != right.perms.raw() {
            return false;
        }
        let Some(left_virt_end) = left.va_start.get().checked_add(left.len.get()) else {
            return false;
        };
        let Some(left_phys_end) = left.paddr.get().checked_add(left.len.get()) else {
            return false;
        };
        left_virt_end == right.va_start.get() && left_phys_end == right.paddr.get()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use viberden_types::{ByteLen, GuestPAddr, GuestVAddr, MappingEpoch};

    use super::{
        MappingChangeBatch, PublishedPageTable, PublishedVaRun, VaMappingUpdate, VaTranslation,
    };
    use crate::memory_types::MemoryPermission;
    use crate::page_table::PageTableError;
    use crate::result::ResultCode;

    fn batch(epoch: u64, va_updates: Vec<VaMappingUpdate>) -> MappingChangeBatch {
        MappingChangeBatch {
            new_epoch: MappingEpoch::new(epoch),
            va_updates,
            physical_stamps: Vec::new(),
            released_physical: Vec::new(),
        }
    }

    pub(crate) fn map_code(table: &mut PublishedPageTable) {
        let code = VaMappingUpdate::Map {
            va_start: GuestVAddr::new(0x7000_0000),
            len: ByteLen::new(0x1000),
            paddr: GuestPAddr::new(0x10_0000),
            perms: MemoryPermission::READ_EXECUTE,
        };
        let epoch = table.current_epoch().checked_next().unwrap();
        table.apply_batch(&batch(epoch.get(), vec![code])).unwrap();
    }

    #[test]
    fn only_addresses_that_held_or_get_code_are_code_changes() {
        let map = |va, len, perms| VaMappingUpdate::Map {
            va_start: GuestVAddr::new(va),
            len: ByteLen::new(len),
            paddr: GuestPAddr::new(va + 0x10_0000),
            perms,
        };
        let unmap = |va, len| VaMappingUpdate::Unmap {
            va_start: GuestVAddr::new(va),
            len: ByteLen::new(len),
        };
        let data = MemoryPermission::READ_WRITE;
        let code = MemoryPermission::READ_EXECUTE;
        let mut table = PublishedPageTable::new(MappingEpoch::ZERO);
        // The code of the program, before any core runs.
        let loaded = batch(1, vec![map(0x8000, 0x1000, code)]);
        table.apply_batch(&loaded).unwrap();
        assert_eq!(table.take_code_changes(), []);
        table.watch_code();
        assert_eq!(table.take_code_changes(), []);
        let mut epoch = 1;
        let mut changes = |updates| {
            epoch += 1;
            table.apply_batch(&batch(epoch, updates)).unwrap();
            table
                .take_code_changes()
                .into_iter()
                .map(|(va, len)| (va.get(), len.get()))
                .collect::<Vec<_>>()
        };
        // Data comes and goes, and code of no length.
        assert_eq!(changes(vec![map(0x1000, 0x3000, data)]), []);
        assert_eq!(
            changes(vec![unmap(0x2000, 0x1000), map(0x2000, 0, code)]),
            []
        );
        // Code comes, on memory that was there and on new memory.
        assert_eq!(changes(vec![map(0x3000, 0x3000, code)]), [(0x3000, 0x3000)]);
        // Memory beside it changes.
        assert_eq!(
            changes(vec![unmap(0x1000, 0x2000), map(0x6000, 0x1000, data)]),
            []
        );
        // It goes in parts: by its permission, then with the data on both sides.
        assert_eq!(changes(vec![map(0x4000, 0x1000, data)]), [(0x4000, 0x1000)]);
        assert_eq!(
            changes(vec![unmap(0x2000, 0x3800)]),
            [(0x3000, 0x1000), (0x5000, 0x800)]
        );
        assert_eq!(changes(vec![unmap(0x0, 0x8000)]), [(0x5800, 0x800)]);
        assert_eq!(changes(vec![unmap(0x0, 0x8000)]), []);
    }

    #[test]
    fn apply_batch_coalesces_adjacent_contiguous_runs_and_keeps_distinct_separate() {
        let mut table = PublishedPageTable::new(MappingEpoch::ZERO);
        assert_eq!(table.current_epoch(), MappingEpoch::ZERO);
        assert!(table.is_empty());
        assert_eq!(table.len(), 0);

        // Map [0x1000, 0x2000) -> PA 0x8000 RW and [0x3000, 0x4000) -> PA 0xA000 RW.
        assert_eq!(
            table.apply_batch(&batch(
                1,
                vec![
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0x8000),
                        perms: MemoryPermission::READ_WRITE,
                    },
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x3000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0xA000),
                        perms: MemoryPermission::READ_WRITE,
                    },
                ],
            )),
            Ok(())
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(1));
        assert_eq!(table.len(), 2);
        assert!(!table.is_empty());

        // Fill middle [0x2000, 0x3000) -> PA 0x9000 RW: coalesces with both neighbors into 1 run.
        assert_eq!(
            table.apply_batch(&batch(
                2,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x2000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0x9000),
                    perms: MemoryPermission::READ_WRITE,
                }],
            )),
            Ok(())
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(2));
        assert_eq!(
            table.runs(),
            &[PublishedVaRun {
                va_start: GuestVAddr::new(0x1000),
                len: ByteLen::new(0x3000),
                paddr: GuestPAddr::new(0x8000),
                perms: MemoryPermission::READ_WRITE,
            }]
        );

        // Adjacent run with different permissions must NOT coalesce.
        assert_eq!(
            table.apply_batch(&batch(
                3,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x4000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0xB000),
                    perms: MemoryPermission::READ,
                }],
            )),
            Ok(())
        );
        assert_eq!(table.len(), 2);

        // Adjacent run with discontinuous paddr must NOT coalesce.
        assert_eq!(
            table.apply_batch(&batch(
                4,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x5000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0xF000),
                    perms: MemoryPermission::READ,
                }],
            )),
            Ok(())
        );
        assert_eq!(table.len(), 3);
    }

    #[test]
    fn apply_batch_unmap_splits_middle_and_trims_edges() {
        let mut table = PublishedPageTable::new(MappingEpoch::ZERO);
        assert_eq!(
            table.apply_batch(&batch(
                1,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x5000),
                    paddr: GuestPAddr::new(0x20_0000),
                    perms: MemoryPermission::READ_WRITE,
                }],
            )),
            Ok(())
        );

        // Unmap middle [0x1_2000, 0x1_3000) -> splits into two runs.
        assert_eq!(
            table.apply_batch(&batch(
                2,
                vec![VaMappingUpdate::Unmap {
                    va_start: GuestVAddr::new(0x1_2000),
                    len: ByteLen::new(0x1000),
                }],
            )),
            Ok(())
        );
        assert_eq!(
            table.runs(),
            &[
                PublishedVaRun {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x2000),
                    paddr: GuestPAddr::new(0x20_0000),
                    perms: MemoryPermission::READ_WRITE,
                },
                PublishedVaRun {
                    va_start: GuestVAddr::new(0x1_3000),
                    len: ByteLen::new(0x2000),
                    paddr: GuestPAddr::new(0x20_3000),
                    perms: MemoryPermission::READ_WRITE,
                },
            ]
        );

        // Unmap spanning across both runs [0x1_1000, 0x1_4000) -> trims right of first, left of second.
        assert_eq!(
            table.apply_batch(&batch(
                3,
                vec![VaMappingUpdate::Unmap {
                    va_start: GuestVAddr::new(0x1_1000),
                    len: ByteLen::new(0x3000),
                }],
            )),
            Ok(())
        );
        assert_eq!(
            table.runs(),
            &[
                PublishedVaRun {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0x20_0000),
                    perms: MemoryPermission::READ_WRITE,
                },
                PublishedVaRun {
                    va_start: GuestVAddr::new(0x1_4000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0x20_4000),
                    perms: MemoryPermission::READ_WRITE,
                },
            ]
        );

        // Overwrite permissions on a sub-range splits and replaces cleanly.
        assert_eq!(
            table.apply_batch(&batch(
                4,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0x20_0000),
                    perms: MemoryPermission::NONE,
                }],
            )),
            Ok(())
        );
        assert_eq!(table.runs()[0].perms, MemoryPermission::NONE);
    }

    #[test]
    fn apply_batch_handles_noop_and_exact_boundary_unmap() {
        let mut table = PublishedPageTable::new(MappingEpoch::ZERO);
        assert_eq!(
            table.apply_batch(&batch(
                1,
                vec![
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1_0000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0x20_0000),
                        perms: MemoryPermission::NONE,
                    },
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1_4000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0x20_4000),
                        perms: MemoryPermission::READ_WRITE,
                    },
                ],
            )),
            Ok(())
        );

        // Zero-length map/unmap and non-overlapping unmap are no-ops on runs.
        let before = table.runs().to_vec();
        assert_eq!(
            table.apply_batch(&batch(
                5,
                vec![
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1_0000),
                        len: ByteLen::ZERO,
                        paddr: GuestPAddr::new(0x30_0000),
                        perms: MemoryPermission::READ,
                    },
                    VaMappingUpdate::Unmap {
                        va_start: GuestVAddr::new(0x1_0000),
                        len: ByteLen::ZERO,
                    },
                    VaMappingUpdate::Unmap {
                        va_start: GuestVAddr::new(0x9_0000),
                        len: ByteLen::new(0x1000),
                    },
                ],
            )),
            Ok(())
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(5));
        assert_eq!(table.runs(), before.as_slice());

        // Exact-boundary unmap removes the entire run without leaving zero-length entries.
        assert_eq!(
            table.apply_batch(&batch(
                6,
                vec![VaMappingUpdate::Unmap {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1000),
                }],
            )),
            Ok(())
        );
        assert_eq!(table.len(), 1);
        assert_eq!(table.runs()[0].va_start, GuestVAddr::new(0x1_4000));
    }

    #[test]
    fn apply_batch_rejects_overflow_atomically_without_mutating_runs_or_epoch() {
        let mut table = PublishedPageTable::new(MappingEpoch::ZERO);
        assert_eq!(
            table.apply_batch(&batch(
                1,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0x20_0000),
                    perms: MemoryPermission::READ_WRITE,
                }],
            )),
            Ok(())
        );
        let before = table.runs().to_vec();

        // Valid Map followed by Map with VA overflow fails closed without mutating runs or epoch.
        let va_ovf_addr = GuestVAddr::new(u64::MAX - 0xFFF);
        let va_ovf_len = ByteLen::new(0x2000);
        assert_eq!(
            table.apply_batch(&batch(
                2,
                vec![
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x2_0000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0x30_0000),
                        perms: MemoryPermission::READ,
                    },
                    VaMappingUpdate::Map {
                        va_start: va_ovf_addr,
                        len: va_ovf_len,
                        paddr: GuestPAddr::new(0x40_0000),
                        perms: MemoryPermission::READ,
                    },
                ],
            )),
            Err(PageTableError::AddressOverflow {
                addr: va_ovf_addr,
                len: va_ovf_len,
            })
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(1));
        assert_eq!(table.runs(), before.as_slice());

        // Valid Map followed by Map with paddr overflow fails closed without mutating runs or epoch.
        let pa_ovf_va = GuestVAddr::new(0x3_0000);
        let pa_ovf_len = ByteLen::new(0x2000);
        assert_eq!(
            table.apply_batch(&batch(
                3,
                vec![
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x2_0000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0x30_0000),
                        perms: MemoryPermission::READ,
                    },
                    VaMappingUpdate::Map {
                        va_start: pa_ovf_va,
                        len: pa_ovf_len,
                        paddr: GuestPAddr::new(u64::MAX - 0xFFF),
                        perms: MemoryPermission::READ,
                    },
                ],
            )),
            Err(PageTableError::AddressOverflow {
                addr: pa_ovf_va,
                len: pa_ovf_len,
            })
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(1));
        assert_eq!(table.runs(), before.as_slice());

        // Valid Unmap followed by Unmap with VA overflow fails closed without mutating runs or epoch.
        let unmap_ovf_addr = GuestVAddr::new(u64::MAX - 0xFFF);
        let unmap_ovf_len = ByteLen::new(0x2000);
        assert_eq!(
            table.apply_batch(&batch(
                4,
                vec![
                    VaMappingUpdate::Unmap {
                        va_start: GuestVAddr::new(0x1_0000),
                        len: ByteLen::new(0x1000),
                    },
                    VaMappingUpdate::Unmap {
                        va_start: unmap_ovf_addr,
                        len: unmap_ovf_len,
                    },
                ],
            )),
            Err(PageTableError::AddressOverflow {
                addr: unmap_ovf_addr,
                len: unmap_ovf_len,
            })
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(1));
        assert_eq!(table.runs(), before.as_slice());
    }

    #[test]
    fn translate_range_handles_multi_run_and_subpage() {
        let mut table = PublishedPageTable::new(MappingEpoch::new(10));
        assert_eq!(
            table.apply_batch(&batch(
                11,
                vec![
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1_0000),
                        len: ByteLen::new(0x2000),
                        paddr: GuestPAddr::new(0x40_0000),
                        perms: MemoryPermission::READ_WRITE,
                    },
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1_2000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0x90_0000),
                        perms: MemoryPermission::READ,
                    },
                ],
            )),
            Ok(())
        );

        let mut out = Vec::new();
        // Sub-page translation spanning across both runs.
        let ep = table
            .translate_range(GuestVAddr::new(0x1_1800), ByteLen::new(0x1000), &mut out)
            .unwrap();
        assert_eq!(ep, MappingEpoch::new(11));
        assert_eq!(
            out,
            vec![
                VaTranslation {
                    paddr: GuestPAddr::new(0x40_1800),
                    len: ByteLen::new(0x800),
                    permission: MemoryPermission::READ_WRITE,
                    epoch: MappingEpoch::new(11),
                },
                VaTranslation {
                    paddr: GuestPAddr::new(0x90_0000),
                    len: ByteLen::new(0x800),
                    permission: MemoryPermission::READ,
                    epoch: MappingEpoch::new(11),
                },
            ]
        );

        // Zero-length translation clears `out` and succeeds with current epoch.
        let ep_zero = table
            .translate_range(GuestVAddr::new(0x1_0000), ByteLen::ZERO, &mut out)
            .unwrap();
        assert_eq!(ep_zero, MappingEpoch::new(11));
        assert_eq!(out, Vec::new());
    }

    #[test]
    fn translate_range_rejects_unmapped_gaps_and_overflow() {
        let mut table = PublishedPageTable::new(MappingEpoch::new(10));
        assert_eq!(
            table.apply_batch(&batch(
                11,
                vec![
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1_0000),
                        len: ByteLen::new(0x2000),
                        paddr: GuestPAddr::new(0x40_0000),
                        perms: MemoryPermission::READ_WRITE,
                    },
                    VaMappingUpdate::Map {
                        va_start: GuestVAddr::new(0x1_2000),
                        len: ByteLen::new(0x1000),
                        paddr: GuestPAddr::new(0x90_0000),
                        perms: MemoryPermission::READ,
                    },
                ],
            )),
            Ok(())
        );

        let mut out = vec![VaTranslation {
            paddr: GuestPAddr::new(0),
            len: ByteLen::new(1),
            permission: MemoryPermission::NONE,
            epoch: MappingEpoch::ZERO,
        }];

        // Gap before first run -> Unmapped, `out` cleared.
        let err_before = table
            .translate_range(GuestVAddr::new(0x0_F000), ByteLen::new(0x2000), &mut out)
            .unwrap_err();
        assert_eq!(
            err_before,
            PageTableError::Unmapped {
                addr: GuestVAddr::new(0x0_F000)
            }
        );
        assert_eq!(
            err_before.to_result_code(),
            ResultCode::KERNEL_INVALID_CURRENT_MEMORY
        );
        assert!(err_before.to_string().contains("unmapped"));
        assert_eq!(out, Vec::new());

        // Range extending past end of last run -> Unmapped at first missing byte, `out` cleared.
        let err_tail = table
            .translate_range(GuestVAddr::new(0x1_2000), ByteLen::new(0x1001), &mut out)
            .unwrap_err();
        assert_eq!(
            err_tail,
            PageTableError::Unmapped {
                addr: GuestVAddr::new(0x1_3000)
            }
        );
        assert_eq!(out, Vec::new());

        // Unmap middle creating a gap and confirm translation fails at the gap start.
        assert_eq!(
            table.apply_batch(&batch(
                12,
                vec![VaMappingUpdate::Unmap {
                    va_start: GuestVAddr::new(0x1_1000),
                    len: ByteLen::new(0x1000),
                }],
            )),
            Ok(())
        );
        let err_gap = table
            .translate_range(GuestVAddr::new(0x1_0800), ByteLen::new(0x2000), &mut out)
            .unwrap_err();
        assert_eq!(
            err_gap,
            PageTableError::Unmapped {
                addr: GuestVAddr::new(0x1_1000)
            }
        );
        assert_eq!(out, Vec::new());

        // Overflow rejected fail-closed.
        let err_ovf = table
            .translate_range(GuestVAddr::new(u64::MAX - 7), ByteLen::new(16), &mut out)
            .unwrap_err();
        assert_eq!(
            err_ovf,
            PageTableError::AddressOverflow {
                addr: GuestVAddr::new(u64::MAX - 7),
                len: ByteLen::new(16),
            }
        );
        assert_eq!(err_ovf.to_result_code(), ResultCode::KERNEL_INVALID_ADDRESS);
        assert!(err_ovf.to_string().contains("overflows"));
        assert_eq!(out, Vec::new());
    }

    #[test]
    fn apply_batch_rejects_non_monotonic_epoch_without_mutating_runs_or_epoch() {
        let mut table = PublishedPageTable::new(MappingEpoch::new(5));
        assert_eq!(
            table.apply_batch(&batch(
                6,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0x20_0000),
                    perms: MemoryPermission::READ_WRITE,
                }],
            )),
            Ok(())
        );
        let before = table.runs().to_vec();

        // Regressing epoch with empty updates is rejected.
        let err_back_empty = table.apply_batch(&batch(5, Vec::new())).unwrap_err();
        assert_eq!(
            err_back_empty,
            PageTableError::NonMonotonicEpoch {
                current: MappingEpoch::new(6),
                proposed: MappingEpoch::new(5),
            }
        );
        assert_eq!(
            err_back_empty.to_result_code(),
            ResultCode::KERNEL_INVALID_STATE
        );
        assert!(err_back_empty.to_string().contains("non-monotonic"));
        assert_eq!(table.current_epoch(), MappingEpoch::new(6));
        assert_eq!(table.runs(), before.as_slice());

        // Regressing epoch with non-empty updates is rejected atomically.
        let err_back_nonempty = table
            .apply_batch(&batch(
                4,
                vec![VaMappingUpdate::Map {
                    va_start: GuestVAddr::new(0x2_0000),
                    len: ByteLen::new(0x1000),
                    paddr: GuestPAddr::new(0x30_0000),
                    perms: MemoryPermission::READ,
                }],
            ))
            .unwrap_err();
        assert_eq!(
            err_back_nonempty,
            PageTableError::NonMonotonicEpoch {
                current: MappingEpoch::new(6),
                proposed: MappingEpoch::new(4),
            }
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(6));
        assert_eq!(table.runs(), before.as_slice());

        // Same epoch with non-empty updates is rejected atomically.
        let err_same_nonempty = table
            .apply_batch(&batch(
                6,
                vec![VaMappingUpdate::Unmap {
                    va_start: GuestVAddr::new(0x1_0000),
                    len: ByteLen::new(0x1000),
                }],
            ))
            .unwrap_err();
        assert_eq!(
            err_same_nonempty,
            PageTableError::NonMonotonicEpoch {
                current: MappingEpoch::new(6),
                proposed: MappingEpoch::new(6),
            }
        );
        assert_eq!(table.current_epoch(), MappingEpoch::new(6));
        assert_eq!(table.runs(), before.as_slice());

        // Same epoch with empty updates is allowed as a no-op.
        assert_eq!(table.apply_batch(&batch(6, Vec::new())), Ok(()));
        assert_eq!(table.current_epoch(), MappingEpoch::new(6));
        assert_eq!(table.runs(), before.as_slice());

        // Strictly advancing epoch with empty updates advances current_epoch.
        assert_eq!(table.apply_batch(&batch(7, Vec::new())), Ok(()));
        assert_eq!(table.current_epoch(), MappingEpoch::new(7));
        assert_eq!(table.runs(), before.as_slice());
    }
}
