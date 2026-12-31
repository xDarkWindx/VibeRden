//! Switch 2 graphics syncpoint cache (`IGraphicsSupervisor::BindSyncpointMemory`).
//!
//! The guest reads syncpoint counters from a read-only page instead of calling
//! `ISyncpointSupervisor::QueryCounter`. It asks for counters by flipping request bits in its
//! read-write page (one group bit per 64 counters, then one bit per counter); the service writes
//! the counters, copies the request words into the acknowledgement words and signals the
//! completion event. Counters already published keep following the syncpoint (Vibeden mirrors
//! every host increment). Reference: Vibeden `graphics_supervisor.cpp` `RefreshSyncpointCache` and
//! `graphics_syncpoint_cache.h`.

use viberden_memory_model::GuestMemoryAccess;
use viberden_types::{GuestVAddr, KernelObjectHandle, WriterId};

use crate::services::nvdrv::SyncpointTable;

/// Counters in the cache (`192`).
pub(crate) const COUNTER_COUNT: usize = 192;
/// Request groups of 64 counters (`3`).
const GROUP_COUNT: usize = COUNTER_COUNT.div_ceil(64);
/// Counter array in the read-only page.
pub(crate) const VALUES_OFFSET: u64 = 0x40;
/// Group acknowledgement word in the read-only page.
const GROUP_ACK_OFFSET: u64 = 0x640;
/// Per-group slot acknowledgement words in the read-only page.
const SLOT_ACK_OFFSET: u64 = 0x648;
/// Group request word in the read-write page.
const GROUP_REQUEST_OFFSET: u64 = 0;
/// Per-group slot request words in the read-write page.
const SLOT_REQUEST_OFFSET: u64 = 8;
/// Value of a counter whose syncpoint is not allocated.
pub(crate) const UNALLOCATED: u64 = u64::MAX;

/// A bound cache: the guest pages, its events and the last value written per counter.
#[derive(Debug, viberden_state::SaveState)]
pub(crate) struct SyncpointCacheBinding {
    pub(crate) rw: GuestVAddr,
    pub(crate) ro: GuestVAddr,
    pub(crate) request_event: KernelObjectHandle,
    pub(crate) completed_event: KernelObjectHandle,
    published: Box<[u64; COUNTER_COUNT]>,
}

/// Events to update after a refresh that answered requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Answered {
    pub(crate) request_event: KernelObjectHandle,
    pub(crate) completed_event: KernelObjectHandle,
}

/// Extends a 32-bit syncpoint value to the 64-bit monotonic counter the guest reads.
fn extend(previous: u64, current: u32) -> u64 {
    if previous == UNALLOCATED {
        return u64::from(current);
    }
    let mut high = previous & 0xFFFF_FFFF_0000_0000;
    if u64::from(current) < previous & 0xFFFF_FFFF {
        high = high.wrapping_add(1 << 32);
    }
    high | u64::from(current)
}

impl SyncpointCacheBinding {
    pub(crate) fn new(
        rw: GuestVAddr,
        ro: GuestVAddr,
        request_event: KernelObjectHandle,
        completed_event: KernelObjectHandle,
    ) -> Self {
        Self {
            rw,
            ro,
            request_event,
            completed_event,
            published: Box::new([UNALLOCATED; COUNTER_COUNT]),
        }
    }

    /// Answers pending requests and moves published counters. Returns the events to clear and
    /// signal when a request was answered. A guest memory fault ends the refresh.
    pub(crate) fn refresh(
        &mut self,
        syncpoints: &SyncpointTable,
        mem: &mut dyn GuestMemoryAccess,
    ) -> Option<Answered> {
        let requests = read_u64(mem, self.rw, GROUP_REQUEST_OFFSET)?;
        let acks = read_u64(mem, self.ro, GROUP_ACK_OFFSET)?;
        let group_mask = (1_u64 << GROUP_COUNT).wrapping_sub(1);
        let pending = (requests ^ acks) & group_mask;
        for group in 0..GROUP_COUNT {
            let bit = 1_u64 << group;
            let group_off = (group as u64).saturating_mul(8);
            if pending & bit == 0 {
                continue;
            }
            let requested = read_u64(mem, self.rw, SLOT_REQUEST_OFFSET.saturating_add(group_off))?;
            let answered = read_u64(mem, self.ro, SLOT_ACK_OFFSET.saturating_add(group_off))?;
            let mut slots = requested ^ answered;
            while slots != 0 {
                let slot = slots.trailing_zeros();
                slots &= slots.wrapping_sub(1);
                let id = group.saturating_mul(64).saturating_add(slot as usize);
                if id < COUNTER_COUNT {
                    self.publish(id, syncpoints, mem)?;
                }
            }
            write_u64(
                mem,
                self.ro,
                SLOT_ACK_OFFSET.saturating_add(group_off),
                requested,
            )?;
        }
        // Counters the guest already reads follow the syncpoint without a new request.
        for id in 0..COUNTER_COUNT {
            if self.published.get(id).is_some_and(|&v| v != UNALLOCATED) {
                self.publish(id, syncpoints, mem)?;
            }
        }
        if pending == 0 {
            return None;
        }
        write_u64(mem, self.ro, GROUP_ACK_OFFSET, requests)?;
        Some(Answered {
            request_event: self.request_event,
            completed_event: self.completed_event,
        })
    }

    fn publish(
        &mut self,
        id: usize,
        syncpoints: &SyncpointTable,
        mem: &mut dyn GuestMemoryAccess,
    ) -> Option<()> {
        let slot = self.published.get_mut(id)?;
        let value = u32::try_from(id)
            .ok()
            .and_then(|id| syncpoints.read_allocated(id))
            .map_or(UNALLOCATED, |v| extend(*slot, v));
        let offset = VALUES_OFFSET.saturating_add((id as u64).saturating_mul(8));
        if value == *slot && value != UNALLOCATED {
            return Some(());
        }
        // A counter never moves backwards for the guest (the hardware counter wraps forward).
        if value != UNALLOCATED && *slot != UNALLOCATED && value < *slot {
            return Some(());
        }
        *slot = value;
        write_u64(mem, self.ro, offset, value)
    }
}

fn read_u64(mem: &mut dyn GuestMemoryAccess, base: GuestVAddr, offset: u64) -> Option<u64> {
    let mut bytes = [0_u8; 8];
    mem.read_bytes(GuestVAddr::new(base.get().checked_add(offset)?), &mut bytes)
        .ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn write_u64(
    mem: &mut dyn GuestMemoryAccess,
    base: GuestVAddr,
    offset: u64,
    value: u64,
) -> Option<()> {
    mem.write_bytes(
        GuestVAddr::new(base.get().checked_add(offset)?),
        WriterId::HleService(0),
        &value.to_le_bytes(),
    )
    .ok()
}

#[cfg(test)]
#[expect(clippy::arithmetic_side_effects, reason = "fixed test page offsets")]
mod tests {
    use super::*;
    use crate::services::test_harness::MockGuestMem;

    const RW: u64 = 0x10_0000;
    const RO: u64 = 0x20_0000;

    fn rig() -> (SyncpointCacheBinding, SyncpointTable, MockGuestMem) {
        let mut mem = MockGuestMem::new();
        mem.write_raw(RW, &[0; 0x1000]);
        let mut ro = vec![0_u8; 0x2000];
        for id in 0..COUNTER_COUNT {
            let at = 0x40 + id * 8;
            ro[at..at + 8].copy_from_slice(&UNALLOCATED.to_le_bytes());
        }
        mem.write_raw(RO, &ro);
        let binding = SyncpointCacheBinding::new(
            GuestVAddr::new(RW),
            GuestVAddr::new(RO),
            KernelObjectHandle::from_raw_parts(1, 1).unwrap(),
            KernelObjectHandle::from_raw_parts(2, 1).unwrap(),
        );
        (binding, SyncpointTable::new(), mem)
    }

    fn value(mem: &MockGuestMem, id: u64) -> u64 {
        u64::from_le_bytes(mem.read_raw(RO + 0x40 + id * 8, 8).try_into().unwrap())
    }

    fn request(mem: &mut MockGuestMem, ids: &[u64]) {
        let mut groups = u64::from_le_bytes(mem.read_raw(RW, 8).try_into().unwrap());
        for &id in ids {
            let (group, slot) = (id / 64, id % 64);
            groups ^= 1 << group;
            let at = RW + 8 + group * 8;
            let slots = u64::from_le_bytes(mem.read_raw(at, 8).try_into().unwrap()) ^ (1 << slot);
            mem.write_raw(at, &slots.to_le_bytes());
        }
        mem.write_raw(RW, &groups.to_le_bytes());
    }

    #[test]
    fn requested_counters_are_written_acknowledged_and_then_followed() {
        let (mut cache, mut table, mut mem) = rig();
        let a = table.allocate_syncpoint().unwrap();
        let _ = table.increment_sync(a, 5);
        assert_eq!(cache.refresh(&table, &mut mem), None, "nothing requested");

        // Counter `a` and an unallocated one (70, group 1) are requested.
        request(&mut mem, &[u64::from(a), 70]);
        let answered = cache.refresh(&table, &mut mem).expect("answered");
        assert_eq!(answered.completed_event, cache.completed_event);
        assert_eq!(value(&mem, u64::from(a)), 5);
        assert_eq!(value(&mem, 70), UNALLOCATED);
        assert_eq!(mem.read_raw(RO + 0x640, 8), mem.read_raw(RW, 8));
        assert_eq!(mem.read_raw(RO + 0x648, 8), mem.read_raw(RW + 8, 8));
        assert_eq!(mem.read_raw(RO + 0x650, 8), mem.read_raw(RW + 16, 8));
        assert_eq!(cache.refresh(&table, &mut mem), None, "already answered");

        // A published counter follows the syncpoint, across a 32-bit wrap.
        let _ = table.increment_sync(a, u32::MAX);
        assert_eq!(cache.refresh(&table, &mut mem), None);
        assert_eq!(value(&mem, u64::from(a)), (1 << 32) | 4);
        assert_eq!(
            value(&mem, 70),
            UNALLOCATED,
            "unrequested counters stay as they are"
        );
    }

    #[test]
    fn counters_extend_without_going_backwards() {
        assert_eq!(extend(UNALLOCATED, 7), 7);
        assert_eq!(extend(0x1_0000_0005, 9), 0x1_0000_0009);
        assert_eq!(extend(0x1_FFFF_FFFF, 2), 0x2_0000_0002);
    }
}
