//! Horizon OS CMIF domain virtual object table (`#![forbid(unsafe_code)]`).
//!
//! Each domain session owns a bounded 1-based [`DomainTable`] mapping [`DomainObjectId`] values
//! to refcounted [`HandlerId`] slots in `IpcRouter`.

use std::fmt;
use std::num::NonZeroU32;

use crate::ipc::HandlerId;
use crate::result::ResultCode;

/// Maximum live virtual domain objects permitted per CMIF domain session.
pub const MAX_DOMAIN_OBJECTS_PER_SESSION: usize = 4096;

/// 1-based non-zero CMIF virtual domain object identifier (`object_id = 1` is the root object).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, viberden_state::SaveState)]
pub struct DomainObjectId(NonZeroU32);

impl DomainObjectId {
    /// Root domain object identifier assigned by `ConvertCurrentObjectToDomain` (`1`).
    pub const ROOT: Self = Self(NonZeroU32::MIN);

    /// Wraps a raw 32-bit wire object ID, rejecting `0` fail-closed.
    #[must_use]
    pub const fn new(raw: u32) -> Option<Self> {
        match NonZeroU32::new(raw) {
            Some(nz) => Some(Self(nz)),
            None => None,
        }
    }

    /// Returns the raw 1-based 32-bit object identifier.
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0.get()
    }
}

impl fmt::Display for DomainObjectId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "DomainObjectId({})", self.0.get())
    }
}

/// Bounded 1-based virtual object table owned by a single CMIF domain.
///
/// Stores `Option<HandlerId>` slots up to [`MAX_DOMAIN_OBJECTS_PER_SESSION`]. Closed slots are
/// reused on subsequent allocations while enforcing the hard live-object cap.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct DomainTable {
    entries: Vec<Option<HandlerId>>,
    live_count: usize,
}

impl DomainTable {
    /// Creates a new domain table with `root_handler` installed at [`DomainObjectId::ROOT`] (`1`).
    #[must_use]
    pub fn new(root_handler: HandlerId) -> Self {
        Self {
            entries: vec![Some(root_handler)],
            live_count: 1,
        }
    }

    /// Allocates a 1-based [`DomainObjectId`] for `handler`, reusing a vacated slot if available.
    ///
    /// Fails closed with [`ResultCode::KERNEL_OUT_OF_RESOURCE`] once
    /// [`MAX_DOMAIN_OBJECTS_PER_SESSION`] objects are simultaneously live.
    pub fn allocate(&mut self, handler: HandlerId) -> Result<DomainObjectId, ResultCode> {
        for (idx, slot) in self.entries.iter_mut().enumerate() {
            if slot.is_none() {
                let id = slot_index_to_object_id(idx)?;
                *slot = Some(handler);
                self.live_count = self.live_count.saturating_add(1);
                return Ok(id);
            }
        }

        if self.entries.len() >= MAX_DOMAIN_OBJECTS_PER_SESSION {
            return Err(ResultCode::KERNEL_OUT_OF_RESOURCE);
        }

        let idx = self.entries.len();
        let id = slot_index_to_object_id(idx)?;
        self.entries.push(Some(handler));
        self.live_count = self.live_count.saturating_add(1);
        Ok(id)
    }

    /// Looks up the live [`HandlerId`] bound to `id`, returning `None` if vacant or out of bounds.
    #[must_use]
    pub fn get(&self, id: DomainObjectId) -> Option<HandlerId> {
        let idx = object_id_to_slot_index(id)?;
        self.entries.get(idx).copied().flatten()
    }

    /// Removes and returns the [`HandlerId`] bound to `id` (`CloseVirtualHandle` / rollback).
    ///
    /// Returns `None` if `id` is already closed or out of bounds.
    pub fn close_virtual_handle(&mut self, id: DomainObjectId) -> Option<HandlerId> {
        let idx = object_id_to_slot_index(id)?;
        let slot = self.entries.get_mut(idx)?;
        let removed = slot.take()?;
        self.live_count = self.live_count.saturating_sub(1);
        Some(removed)
    }

    /// Drains all live [`HandlerId`] entries for refcount reclamation when the domain closes.
    pub fn drain_live_handlers(&mut self) -> Vec<HandlerId> {
        let mut live = Vec::with_capacity(self.live_count);
        for slot in &mut self.entries {
            if let Some(hid) = slot.take() {
                live.push(hid);
            }
        }
        self.live_count = 0;
        live
    }

    /// Returns the number of currently live domain objects in this table.
    #[must_use]
    pub const fn live_count(&self) -> usize {
        self.live_count
    }

    /// Returns `true` when no live domain objects remain.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_count == 0
    }
}

fn slot_index_to_object_id(idx: usize) -> Result<DomainObjectId, ResultCode> {
    let one_based = idx
        .checked_add(1)
        .ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)?;
    let raw = u32::try_from(one_based).map_err(|_| ResultCode::KERNEL_OUT_OF_RESOURCE)?;
    DomainObjectId::new(raw).ok_or(ResultCode::KERNEL_OUT_OF_RESOURCE)
}

fn object_id_to_slot_index(id: DomainObjectId) -> Option<usize> {
    let zero_based = id.get().checked_sub(1)?;
    usize::try_from(zero_based).ok()
}

#[cfg(test)]
mod tests {
    use super::{DomainObjectId, DomainTable, MAX_DOMAIN_OBJECTS_PER_SESSION};
    use crate::ipc::HandlerId;
    use crate::result::ResultCode;

    fn fake_handler_id(index: u32) -> HandlerId {
        HandlerId::from_raw_parts(index, 1).expect("generation 1 is valid")
    }

    #[test]
    fn domain_object_id_rejects_zero_and_formats() {
        assert_eq!(DomainObjectId::new(0), None);
        assert_eq!(DomainObjectId::ROOT.get(), 1);
        let id = DomainObjectId::new(42).expect("42 is non-zero");
        assert_eq!(id.get(), 42);
        assert_eq!(id.to_string(), "DomainObjectId(42)");
    }

    #[test]
    fn allocate_lookup_close_and_reuse_slots() {
        let h0 = fake_handler_id(0);
        let h1 = fake_handler_id(1);
        let h2 = fake_handler_id(2);
        let h3 = fake_handler_id(3);

        let mut table = DomainTable::new(h0);
        assert_eq!(table.live_count(), 1);
        assert!(!table.is_empty());
        assert_eq!(table.get(DomainObjectId::ROOT), Some(h0));

        let id2 = table.allocate(h1).expect("slot 2");
        let id3 = table.allocate(h2).expect("slot 3");
        assert_eq!(id2.get(), 2);
        assert_eq!(id3.get(), 3);
        assert_eq!(table.live_count(), 3);
        assert_eq!(table.get(id2), Some(h1));
        assert_eq!(table.get(id3), Some(h2));

        // Closing virtual handle vacates slot 2; double close returns None.
        assert_eq!(table.close_virtual_handle(id2), Some(h1));
        assert_eq!(table.live_count(), 2);
        assert_eq!(table.get(id2), None);
        assert_eq!(table.close_virtual_handle(id2), None);

        // Next allocation reuses vacated slot 2.
        let reused = table.allocate(h3).expect("reuse slot 2");
        assert_eq!(reused, id2);
        assert_eq!(table.get(reused), Some(h3));
        assert_eq!(table.live_count(), 3);

        // Out-of-bounds lookup/close fail closed.
        let oob = DomainObjectId::new(99).expect("99 is non-zero");
        assert_eq!(table.get(oob), None);
        assert_eq!(table.close_virtual_handle(oob), None);

        // Drain returns all remaining live handlers and empties the table.
        let drained = table.drain_live_handlers();
        assert_eq!(drained, vec![h0, h3, h2]);
        assert_eq!(table.live_count(), 0);
        assert!(table.is_empty());
        assert_eq!(table.get(DomainObjectId::ROOT), None);
    }

    #[test]
    fn enforce_max_domain_objects_cap() {
        let mut table = DomainTable::new(fake_handler_id(0));
        for i in 1..MAX_DOMAIN_OBJECTS_PER_SESSION {
            let idx = u32::try_from(i).expect("fits u32");
            let id = table
                .allocate(fake_handler_id(idx))
                .expect("within MAX_DOMAIN_OBJECTS_PER_SESSION");
            assert_eq!(id.get(), idx + 1);
        }
        assert_eq!(table.live_count(), MAX_DOMAIN_OBJECTS_PER_SESSION);

        // 257th live object must fail closed with KERNEL_OUT_OF_RESOURCE.
        assert_eq!(
            table.allocate(fake_handler_id(999)),
            Err(ResultCode::KERNEL_OUT_OF_RESOURCE)
        );

        // Closing one frees capacity for exactly one more allocation.
        let victim = DomainObjectId::new(10).expect("10 is non-zero");
        assert!(table.close_virtual_handle(victim).is_some());
        let replacement = table
            .allocate(fake_handler_id(999))
            .expect("freed slot accepts replacement");
        assert_eq!(replacement, victim);
        assert_eq!(table.live_count(), MAX_DOMAIN_OBJECTS_PER_SESSION);
    }
}
