//! Per-producer reusable scratch buffers keyed by [`WriterId`] (`09563d63`, `7d9a21e3`).
//!
//! Never indexes a core vector by `WriterId::HleService(_)`.

use std::collections::{BTreeMap, BTreeSet};

use viberden_types::WriterId;

use crate::coherence::GuestMappedSegment;
use crate::error::HostMemoryError;
use crate::page_windows::PageWindows;

/// Reusable per-writer buffers for oversized `GuestPod` transfers and range translation.
#[derive(Debug, Default, Clone)]
pub struct ProducerScratchSlot {
    pub(crate) pod_scratch: Vec<u8>,
    pub(crate) segment_scratch: Vec<GuestMappedSegment>,
    pub(crate) windows: PageWindows,
}

/// Bounded map of isolated [`ProducerScratchSlot`] instances keyed by [`WriterId`].
#[derive(Debug)]
pub struct ProducerScratchPool {
    registered_writers: BTreeSet<WriterId>,
    slots: BTreeMap<WriterId, ProducerScratchSlot>,
    max_writers: usize,
    high_water_writers: usize,
}

impl ProducerScratchPool {
    /// Creates a bounded scratch pool for up to `max_writers` concurrent writers.
    #[must_use]
    pub const fn new(max_writers: usize) -> Self {
        Self {
            registered_writers: BTreeSet::new(),
            slots: BTreeMap::new(),
            max_writers,
            high_water_writers: 0,
        }
    }

    /// Registers a scratch slot for `writer` (`CpuCore` or `HleService`).
    pub fn register(&mut self, writer: WriterId) -> Result<(), HostMemoryError> {
        if self.registered_writers.contains(&writer) {
            return Ok(());
        }
        if self.registered_writers.len() >= self.max_writers {
            return Err(HostMemoryError::ProducerScratchFull {
                limit: self.max_writers,
            });
        }
        let _ = self.registered_writers.insert(writer);
        let _ = self.slots.insert(writer, ProducerScratchSlot::default());
        self.high_water_writers = self.high_water_writers.max(self.registered_writers.len());
        Ok(())
    }

    /// Unregisters `writer` and drops its scratch slot.
    pub fn unregister(&mut self, writer: WriterId) -> Result<(), HostMemoryError> {
        if !self.registered_writers.contains(&writer) {
            return Err(HostMemoryError::WriterNotRegistered(writer));
        }
        if !self.slots.contains_key(&writer) {
            return Err(HostMemoryError::ProducerAlreadyOpen(writer));
        }
        let _ = self.slots.remove(&writer);
        let _ = self.registered_writers.remove(&writer);
        Ok(())
    }

    /// Checks out the exclusive scratch slot for `writer`.
    pub(crate) fn take_slot(
        &mut self,
        writer: WriterId,
    ) -> Result<ProducerScratchSlot, HostMemoryError> {
        if !self.registered_writers.contains(&writer) {
            return Err(HostMemoryError::WriterNotRegistered(writer));
        }
        self.slots
            .remove(&writer)
            .ok_or(HostMemoryError::ProducerAlreadyOpen(writer))
    }

    /// Returns a checked-out scratch slot back to the pool, preserving buffer capacities.
    pub(crate) fn return_slot(&mut self, writer: WriterId, slot: ProducerScratchSlot) {
        if self.registered_writers.contains(&writer) {
            let _ = self.slots.insert(writer, slot);
        }
    }

    /// Returns the peak number of concurrently registered writers.
    #[must_use]
    pub const fn high_water_writers(&self) -> usize {
        self.high_water_writers
    }

    /// Returns the configured maximum number of writers.
    #[must_use]
    pub const fn max_writers(&self) -> usize {
        self.max_writers
    }
}
