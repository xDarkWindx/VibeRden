//! Generational typed handles ([`Handle<D>`]) and bounded contiguous arena ([`SlotMap<D, T>`]).
//!
//! Enforces `docs/architecture.md` §2 and §4.3:
//! - Cross-thread and cross-tick references are 8-byte `Copy` handles `(domain, index, generation)`.
//! - Stale or out-of-bounds lookups return structured [`HandleError`] and update counters.
//! - Slots whose generation reaches `u32::MAX` are permanently retired (counted) without silent wrap.
//! - Arenas enforce an explicit `max_slots` cap with high-water gauge and [`ControlFlow`] scans.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use viberden_state::{SaveState, StateError, StateReader, StateWriter};

/// Marker domain for GPU/host buffers.
#[derive(Debug)]
pub struct BufferDomain;
/// Marker domain for GPU images / textures.
#[derive(Debug)]
pub struct ImageDomain;
/// Marker domain for image views.
#[derive(Debug)]
pub struct ImageViewDomain;
/// Marker domain for samplers.
#[derive(Debug)]
pub struct SamplerDomain;
/// Marker domain for graphics/compute pipelines.
#[derive(Debug)]
pub struct PipelineDomain;
/// Marker domain for GPU queries.
#[derive(Debug)]
pub struct QueryDomain;
/// Marker domain for GPU command channels.
#[derive(Debug)]
pub struct ChannelDomain;
/// Marker domain for GPU/GMMU address spaces.
#[derive(Debug)]
pub struct AddressSpaceDomain;
/// Marker domain for HOS kernel objects.
#[derive(Debug)]
pub struct KernelObjectDomain;

/// 8-byte generational handle typed by static domain `D` (`docs/architecture.md` §4.3).
///
/// Valid generations always start at `1` (`NonZeroU32`), so `Option<Handle<D>>` uses the zero
/// niche and also occupies 8 bytes. Generation `0` is rejected by [`Handle::from_raw_parts`].
#[repr(C)]
pub struct Handle<D> {
    index: u32,
    generation: NonZeroU32,
    _domain: PhantomData<fn() -> D>,
}

const _: () = {
    assert!(std::mem::size_of::<Handle<BufferDomain>>() == 8);
    assert!(std::mem::size_of::<Option<Handle<BufferDomain>>>() == 8);
    assert!(std::mem::align_of::<Handle<BufferDomain>>() == 4);
};

/// Handle identifying a buffer resource.
pub type BufferHandle = Handle<BufferDomain>;
/// Handle identifying an image resource.
pub type ImageHandle = Handle<ImageDomain>;
/// Handle identifying an image view resource.
pub type ImageViewHandle = Handle<ImageViewDomain>;
/// Handle identifying a sampler resource.
pub type SamplerHandle = Handle<SamplerDomain>;
/// Handle identifying a pipeline resource.
pub type PipelineHandle = Handle<PipelineDomain>;
/// Handle identifying a query resource.
pub type QueryHandle = Handle<QueryDomain>;
/// Handle identifying a GPU command channel.
pub type ChannelHandle = Handle<ChannelDomain>;
/// Handle identifying a GPU address space.
pub type AddressSpaceHandle = Handle<AddressSpaceDomain>;
/// Handle identifying an HOS kernel object.
pub type KernelObjectHandle = Handle<KernelObjectDomain>;

impl<D> Handle<D> {
    const fn new_nonzero(index: u32, generation: NonZeroU32) -> Self {
        Self {
            index,
            generation,
            _domain: PhantomData,
        }
    }

    /// Reconstructs a handle from raw `(index, generation)` parts, rejecting `generation == 0`.
    #[must_use]
    pub const fn from_raw_parts(index: u32, generation: u32) -> Option<Self> {
        match NonZeroU32::new(generation) {
            Some(nonzero) => Some(Self::new_nonzero(index, nonzero)),
            None => None,
        }
    }

    /// Returns the arena slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Returns the non-zero slot generation.
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation.get()
    }
}

impl<D> Clone for Handle<D> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<D> Copy for Handle<D> {}

impl<D> PartialEq for Handle<D> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index && self.generation == other.generation
    }
}

impl<D> Eq for Handle<D> {}

impl<D> PartialOrd for Handle<D> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<D> Ord for Handle<D> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.index
            .cmp(&other.index)
            .then_with(|| self.generation.cmp(&other.generation))
    }
}

impl<D> Hash for Handle<D> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.index.hash(state);
        self.generation.hash(state);
    }
}

impl<D> fmt::Debug for Handle<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Handle({}:{})", self.index, self.generation)
    }
}

impl<D> fmt::Display for Handle<D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.index, self.generation)
    }
}

/// Failure returned when resolving or removing a [`Handle<D>`] in a [`SlotMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandleError {
    /// The handle's slot index exceeds the currently allocated slot range.
    OutOfBounds {
        /// Requested slot index.
        index: u32,
        /// Current number of allocated slots.
        slot_count: u32,
    },
    /// The slot exists, but its current generation differs from the handle's generation.
    StaleGeneration {
        /// Requested slot index.
        index: u32,
        /// Generation carried by the handle.
        requested_gen: u32,
        /// Current generation stored in the slot.
        current_gen: u32,
    },
    /// The slot exists and matches generation (e.g. a retired `u32::MAX` slot), but holds no value.
    Vacant {
        /// Requested slot index.
        index: u32,
        /// Generation carried by the handle.
        requested_gen: u32,
        /// Current generation stored in the slot.
        current_gen: u32,
    },
}

impl fmt::Display for HandleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::OutOfBounds { index, slot_count } => {
                write!(
                    f,
                    "handle index {index} out of bounds (allocated slots: {slot_count})"
                )
            }
            Self::StaleGeneration {
                index,
                requested_gen,
                current_gen,
            } => write!(
                f,
                "stale handle at index {index}: requested gen {requested_gen}, current gen {current_gen}"
            ),
            Self::Vacant {
                index,
                requested_gen,
                current_gen,
            } => write!(
                f,
                "vacant handle slot at index {index}: requested gen {requested_gen}, current gen {current_gen}"
            ),
        }
    }
}

impl Error for HandleError {}

/// Failure returned when [`SlotMap::insert`] cannot allocate a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SlotInsertError {
    /// Arena reached its configured `max_slots` cap with no reusable free slots remaining.
    CapacityExhausted {
        /// Configured slot cap.
        max_slots: u32,
        /// Number of slots permanently retired after reaching `u32::MAX`.
        retired_slots: u64,
    },
}

impl fmt::Display for SlotInsertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::CapacityExhausted {
                max_slots,
                retired_slots,
            } => write!(
                f,
                "slot map capacity exhausted (max_slots={max_slots}, retired_slots={retired_slots})"
            ),
        }
    }
}

impl Error for SlotInsertError {}

/// Live gauges and failure counters for a [`SlotMap`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SlotMapStats {
    /// Currently occupied live entries.
    pub live_count: u32,
    /// Peak `live_count` reached during the arena's lifetime.
    pub high_water_live: u32,
    /// Slots permanently retired upon reaching `u32::MAX` (never silently wrapped).
    pub retired_slots: u64,
    /// Rejected lookups/removals caused by stale generations or vacant/retired slots.
    pub stale_lookups: u64,
    /// Rejected lookups/removals caused by out-of-bounds indices.
    pub out_of_bounds_lookups: u64,
    /// Rejected insertions caused by hitting `max_slots`.
    pub capacity_rejections: u64,
}

/// Bounded contiguous arena indexed by [`Handle<D>`] with a parallel `generation` vector.
#[derive(Debug)]
pub struct SlotMap<D, T> {
    entries: Vec<Option<T>>,
    generations: Vec<NonZeroU32>,
    free_list: Vec<u32>,
    max_slots: u32,
    live_count: u32,
    high_water_live: u32,
    retired_slots: u64,
    capacity_rejections: u64,
    stale_lookups: AtomicU64,
    out_of_bounds_lookups: AtomicU64,
    _domain: PhantomData<fn() -> D>,
}

impl<D, T> SlotMap<D, T> {
    /// Creates an empty bounded arena. Returns `None` if `max_slots == 0`.
    #[must_use]
    pub fn with_max_slots(max_slots: u32) -> Option<Self> {
        NonZeroU32::new(max_slots).map(Self::new)
    }

    /// Creates an empty arena bounded to `max_slots`.
    #[must_use]
    pub fn new(max_slots: NonZeroU32) -> Self {
        Self {
            entries: Vec::new(),
            generations: Vec::new(),
            free_list: Vec::new(),
            max_slots: max_slots.get(),
            live_count: 0,
            high_water_live: 0,
            retired_slots: 0,
            capacity_rejections: 0,
            stale_lookups: AtomicU64::new(0),
            out_of_bounds_lookups: AtomicU64::new(0),
            _domain: PhantomData,
        }
    }

    /// Returns the configured maximum number of slots.
    #[must_use]
    pub const fn max_slots(&self) -> u32 {
        self.max_slots
    }

    /// Returns the number of currently live entries.
    #[must_use]
    pub const fn len(&self) -> u32 {
        self.live_count
    }

    /// Returns `true` when no live entries are stored.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Returns a snapshot of live gauges and counters.
    #[must_use]
    pub fn stats(&self) -> SlotMapStats {
        SlotMapStats {
            live_count: self.live_count,
            high_water_live: self.high_water_live,
            retired_slots: self.retired_slots,
            // Relaxed is safe: monotonic diagnostic counters serialized by `&self` at sample points.
            stale_lookups: self.stale_lookups.load(AtomicOrdering::Relaxed),
            out_of_bounds_lookups: self.out_of_bounds_lookups.load(AtomicOrdering::Relaxed),
            capacity_rejections: self.capacity_rejections,
        }
    }

    /// Inserts `value` and returns its generational [`Handle<D>`], or [`SlotInsertError`] when
    /// the arena has reached `max_slots` with no reusable free slots.
    pub fn insert(&mut self, value: T) -> Result<Handle<D>, SlotInsertError> {
        if let Some(reused_index) = self.free_list.pop() {
            let slot_idx =
                usize::try_from(reused_index)
                    .ok()
                    .ok_or(SlotInsertError::CapacityExhausted {
                        max_slots: self.max_slots,
                        retired_slots: self.retired_slots,
                    })?;
            let generation =
                *self
                    .generations
                    .get(slot_idx)
                    .ok_or(SlotInsertError::CapacityExhausted {
                        max_slots: self.max_slots,
                        retired_slots: self.retired_slots,
                    })?;
            let slot =
                self.entries
                    .get_mut(slot_idx)
                    .ok_or(SlotInsertError::CapacityExhausted {
                        max_slots: self.max_slots,
                        retired_slots: self.retired_slots,
                    })?;
            *slot = Some(value);
            self.record_live_insert();
            return Ok(Handle::new_nonzero(reused_index, generation));
        }

        let current_slots = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        if current_slots >= self.max_slots {
            self.capacity_rejections = self.capacity_rejections.saturating_add(1);
            return Err(SlotInsertError::CapacityExhausted {
                max_slots: self.max_slots,
                retired_slots: self.retired_slots,
            });
        }

        self.entries.push(Some(value));
        self.generations.push(NonZeroU32::MIN);
        self.record_live_insert();
        Ok(Handle::new_nonzero(current_slots, NonZeroU32::MIN))
    }

    /// Resolves `handle` immutably and counts any stale, vacant, or out-of-bounds lookup (`§4.3`).
    pub fn get(&self, handle: Handle<D>) -> Result<&T, HandleError> {
        match self.validate_slot(handle) {
            Ok(slot_idx) => self
                .entries
                .get(slot_idx)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    let err = HandleError::Vacant {
                        index: handle.index,
                        requested_gen: handle.generation(),
                        current_gen: self.generations.get(slot_idx).map_or(0, |g| g.get()),
                    };
                    self.record_lookup_error(err);
                    err
                }),
            Err(err) => {
                self.record_lookup_error(err);
                Err(err)
            }
        }
    }

    /// Resolves `handle` mutably and increments failure counters if the handle is invalid or stale.
    pub fn get_mut(&mut self, handle: Handle<D>) -> Result<&mut T, HandleError> {
        let slot_idx = match self.validate_slot(handle) {
            Ok(idx) => idx,
            Err(err) => {
                self.record_lookup_error(err);
                return Err(err);
            }
        };
        let current_gen = self.generations.get(slot_idx).map_or(0, |g| g.get());
        if let Some(value) = self.entries.get_mut(slot_idx).and_then(Option::as_mut) {
            return Ok(value);
        }
        let err = HandleError::Vacant {
            index: handle.index,
            requested_gen: handle.generation(),
            current_gen,
        };
        Self::record_lookup_error_counters(&self.out_of_bounds_lookups, &self.stale_lookups, err);
        Err(err)
    }

    /// Removes the entry identified by `handle`, advancing its generation or permanently retiring
    /// the slot when its generation reaches `u32::MAX`.
    pub fn remove(&mut self, handle: Handle<D>) -> Result<T, HandleError> {
        let slot_idx = match self.validate_slot(handle) {
            Ok(idx) => idx,
            Err(err) => {
                self.record_lookup_error(err);
                return Err(err);
            }
        };

        let Some(value) = self.entries.get_mut(slot_idx).and_then(Option::take) else {
            let err = HandleError::Vacant {
                index: handle.index,
                requested_gen: handle.generation(),
                current_gen: self.generations.get(slot_idx).map_or(0, |g| g.get()),
            };
            self.record_lookup_error(err);
            return Err(err);
        };

        self.live_count = self.live_count.saturating_sub(1);

        if let Some(gen_slot) = self.generations.get_mut(slot_idx) {
            if let Some(next_gen) = gen_slot.checked_add(1) {
                *gen_slot = next_gen;
                self.free_list.push(handle.index);
            } else {
                // Never wrap a u32::MAX generation back to 0/1: permanently retire the slot.
                self.retired_slots = self.retired_slots.saturating_add(1);
            }
        }

        Ok(value)
    }

    /// Visits every live `(Handle<D>, &T)` entry in slot order, stopping immediately on
    /// [`ControlFlow::Break`] (`docs/architecture.md` §2).
    pub fn try_for_each<B, F>(&self, mut f: F) -> ControlFlow<B>
    where
        F: FnMut(Handle<D>, &T) -> ControlFlow<B>,
    {
        for (raw_idx, (entry, &generation)) in
            self.entries.iter().zip(self.generations.iter()).enumerate()
        {
            if let Some(value) = entry
                && let Ok(index) = u32::try_from(raw_idx)
            {
                f(Handle::new_nonzero(index, generation), value)?;
            }
        }
        ControlFlow::Continue(())
    }

    fn record_live_insert(&mut self) {
        self.live_count = self.live_count.saturating_add(1);
        self.high_water_live = self.high_water_live.max(self.live_count);
    }

    fn record_lookup_error(&self, err: HandleError) {
        Self::record_lookup_error_counters(&self.out_of_bounds_lookups, &self.stale_lookups, err);
    }

    fn record_lookup_error_counters(
        out_of_bounds_lookups: &AtomicU64,
        stale_lookups: &AtomicU64,
        err: HandleError,
    ) {
        match err {
            HandleError::OutOfBounds { .. } => {
                // Relaxed is safe: monotonic per-arena diagnostic counter read after operations settle.
                out_of_bounds_lookups.fetch_add(1, AtomicOrdering::Relaxed);
            }
            HandleError::StaleGeneration { .. } | HandleError::Vacant { .. } => {
                stale_lookups.fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
    }

    fn validate_slot(&self, handle: Handle<D>) -> Result<usize, HandleError> {
        let slot_count = u32::try_from(self.entries.len()).unwrap_or(u32::MAX);
        let Some(slot_idx) = usize::try_from(handle.index).ok() else {
            return Err(HandleError::OutOfBounds {
                index: handle.index,
                slot_count,
            });
        };
        let Some(&current_gen) = self.generations.get(slot_idx) else {
            return Err(HandleError::OutOfBounds {
                index: handle.index,
                slot_count,
            });
        };
        if current_gen != handle.generation {
            return Err(HandleError::StaleGeneration {
                index: handle.index,
                requested_gen: handle.generation(),
                current_gen: current_gen.get(),
            });
        }
        Ok(slot_idx)
    }

    #[cfg(test)]
    fn set_slot_generation_for_test(&mut self, index: u32, generation: u32) {
        let slot_idx = usize::try_from(index).unwrap();
        self.generations[slot_idx] = NonZeroU32::new(generation).unwrap();
    }
}

impl<D> SaveState for Handle<D> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        w.put_u32(self.index);
        w.put_u32(self.generation.get());
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let (index, generation) = (r.get_u32()?, r.get_u32()?);
        Self::from_raw_parts(index, generation).ok_or(StateError::Value("handle"))
    }
}

/// Every slot keeps its place and its generation: the handles that the guest and the other parts of
/// the state have are numbers of this map.
impl<D, T: SaveState> SaveState for SlotMap<D, T> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.entries.save(w)?;
        self.generations.save(w)?;
        self.free_list.save(w)?;
        w.put_u64(self.retired_slots);
        Ok(())
    }
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let entries = Vec::<Option<T>>::load(r)?;
        let generations = Vec::<NonZeroU32>::load(r)?;
        let free_list = Vec::<u32>::load(r)?;
        let retired_slots = r.get_u64()?;
        let live = entries.iter().filter(|entry| entry.is_some()).count();
        let is_free =
            |&at: &u32| usize::try_from(at).is_ok_and(|at| matches!(entries.get(at), Some(None)));
        if entries.len() != generations.len() || !free_list.iter().all(is_free) {
            return Err(StateError::Value("slot map"));
        }
        let count = |len| u32::try_from(len).map_err(|_| StateError::Value("slot map"));
        let live_count = count(live)?;
        Ok(Self {
            max_slots: count(entries.len())?.max(1),
            entries,
            generations,
            free_list,
            live_count,
            high_water_live: live_count,
            retired_slots,
            capacity_rejections: 0,
            stale_lookups: AtomicU64::new(0),
            out_of_bounds_lookups: AtomicU64::new(0),
            _domain: PhantomData,
        })
    }
    /// The limit is a matter of the session, so the map that is there keeps its own.
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        let loaded = Self::load(r)?;
        if loaded.entries.len() > usize::try_from(self.max_slots).unwrap_or(usize::MAX) {
            return Err(StateError::Value("slot map"));
        }
        let max_slots = self.max_slots;
        *self = Self {
            max_slots,
            ..loaded
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::ops::ControlFlow;

    use super::{
        AddressSpaceHandle, BufferDomain, BufferHandle, ChannelHandle, Handle, HandleError,
        ImageDomain, ImageHandle, ImageViewHandle, KernelObjectHandle, PipelineDomain,
        PipelineHandle, QueryHandle, SamplerHandle, SlotInsertError, SlotMap,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn handle_layout_ordering_hash_and_zero_generation_guard() {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        fn hash_of<T: Hash>(value: &T) -> u64 {
            let mut hasher = DefaultHasher::new();
            value.hash(&mut hasher);
            hasher.finish()
        }

        assert_send_sync::<BufferHandle>();
        assert_send_sync::<ImageHandle>();
        assert_send_sync::<ImageViewHandle>();
        assert_send_sync::<SamplerHandle>();
        assert_send_sync::<PipelineHandle>();
        assert_send_sync::<QueryHandle>();
        assert_send_sync::<ChannelHandle>();
        assert_send_sync::<AddressSpaceHandle>();
        assert_send_sync::<KernelObjectHandle>();

        assert_eq!(Handle::<BufferDomain>::from_raw_parts(0, 0), None);
        let h1 = Handle::<BufferDomain>::from_raw_parts(2, 1).unwrap();
        let h1_dup = Handle::<BufferDomain>::from_raw_parts(2, 1).unwrap();
        let h2 = Handle::<BufferDomain>::from_raw_parts(2, 3).unwrap();
        let h3 = Handle::<BufferDomain>::from_raw_parts(5, 1).unwrap();
        assert_eq!(h1, h1_dup);
        assert_ne!(h1, h2);
        assert_ne!(h1, h3);
        assert_ne!(h2, h3);
        assert_eq!(hash_of(&h1), hash_of(&h1_dup));
        assert_ne!(hash_of(&h1), hash_of(&h2));
        assert_ne!(hash_of(&h1), hash_of(&h3));
        assert_eq!(h1.index(), 2);
        assert_eq!(h1.generation(), 1);
        assert_eq!(format!("{h1:?}"), "Handle(2:1)");
        assert_eq!(h1.to_string(), "2:1");
        assert!(h1 < h2);
        assert!(h2 < h3);

        let mut set = BTreeSet::new();
        set.insert(h3);
        set.insert(h1);
        set.insert(h2);
        assert_eq!(set.len(), 3);
    }

    #[test]
    fn slot_map_insert_get_remove_reuse_and_stale_tracking() {
        assert!(SlotMap::<BufferDomain, u32>::with_max_slots(0).is_none());

        let mut map = SlotMap::<BufferDomain, u32>::with_max_slots(2).unwrap();
        assert_eq!(map.max_slots(), 2);
        assert!(map.is_empty());
        assert_eq!(map.len(), 0);

        let h0 = map.insert(100).unwrap();
        let h1 = map.insert(200).unwrap();
        assert_eq!(h0.index(), 0);
        assert_eq!(h0.generation(), 1);
        assert_eq!(h1.index(), 1);
        assert_eq!(h1.generation(), 1);
        assert!(!map.is_empty());
        assert_eq!(map.len(), 2);
        assert_eq!(map.stats().high_water_live, 2);

        // Cap enforced and counted.
        let cap_err = map.insert(300).unwrap_err();
        assert_eq!(
            cap_err,
            SlotInsertError::CapacityExhausted {
                max_slots: 2,
                retired_slots: 0,
            }
        );
        assert!(cap_err.to_string().contains("max_slots=2"));
        assert_eq!(map.stats().capacity_rejections, 1);

        // Immutable and mutable lookups.
        assert_eq!(map.get(h0), Ok(&100));
        assert_eq!(map.get(h1), Ok(&200));
        *map.get_mut(h0).unwrap() = 111;
        assert_eq!(map.get(h0), Ok(&111));

        // Remove advances generation and recycles slot.
        assert_eq!(map.remove(h0), Ok(111));
        assert_eq!(map.len(), 1);
        assert_eq!(map.stats().high_water_live, 2);

        // Stale handle is rejected before reuse and counted on get(&self), get_mut, and remove calls.
        let stale_err = map.get(h0).unwrap_err();
        assert_eq!(
            stale_err,
            HandleError::StaleGeneration {
                index: 0,
                requested_gen: 1,
                current_gen: 2,
            }
        );
        assert!(stale_err.to_string().contains("stale handle"));
        assert_eq!(map.get_mut(h0), Err(stale_err));
        assert_eq!(map.remove(h0), Err(stale_err));
        assert_eq!(map.stats().stale_lookups, 3);

        // Re-inserting reuses index 0 with generation 2; immutable &SlotMap lookup still counts.
        let h0_v2 = map.insert(444).unwrap();
        assert_eq!(h0_v2.index(), 0);
        assert_eq!(h0_v2.generation(), 2);
        let readonly_map = &map;
        assert_eq!(readonly_map.get(h0_v2), Ok(&444));
        assert_eq!(readonly_map.get(h0), Err(stale_err));
        assert_eq!(readonly_map.stats().stale_lookups, 4);

        // Out-of-bounds lookup on &SlotMap is rejected and counted separately.
        let oob = Handle::<BufferDomain>::from_raw_parts(99, 1).unwrap();
        let oob_err = readonly_map.get(oob).unwrap_err();
        assert_eq!(
            oob_err,
            HandleError::OutOfBounds {
                index: 99,
                slot_count: 2,
            }
        );
        assert!(oob_err.to_string().contains("out of bounds"));
        assert_eq!(readonly_map.stats().out_of_bounds_lookups, 1);
    }

    #[test]
    fn slot_map_retires_slot_at_u32_max_without_wrapping() {
        let mut map = SlotMap::<ImageDomain, &str>::with_max_slots(1).unwrap();
        let _initial = map.insert("rt0").unwrap();
        map.set_slot_generation_for_test(0, u32::MAX);
        let at_max = ImageHandle::from_raw_parts(0, u32::MAX).unwrap();

        assert_eq!(map.get(at_max), Ok(&"rt0"));
        assert_eq!(map.remove(at_max), Ok("rt0"));
        assert!(map.is_empty());
        assert_eq!(map.stats().retired_slots, 1);

        // Retired slot cannot be reused and does not wrap generation.
        let cap_err = map.insert("rt1").unwrap_err();
        assert_eq!(
            cap_err,
            SlotInsertError::CapacityExhausted {
                max_slots: 1,
                retired_slots: 1,
            }
        );

        // Looking up the retired handle via get(&self), get_mut, and remove returns Vacant and counts as stale.
        let vacant_err = map.get(at_max).unwrap_err();
        assert_eq!(
            vacant_err,
            HandleError::Vacant {
                index: 0,
                requested_gen: u32::MAX,
                current_gen: u32::MAX,
            }
        );
        assert!(vacant_err.to_string().contains("vacant handle slot"));
        assert_eq!(map.get_mut(at_max), Err(vacant_err));
        assert_eq!(map.remove(at_max), Err(vacant_err));
        assert_eq!(map.stats().stale_lookups, 3);
    }

    #[test]
    fn slot_map_try_for_each_respects_control_flow_break() {
        let mut map = SlotMap::<PipelineDomain, u32>::with_max_slots(4).unwrap();
        let h0 = map.insert(10).unwrap();
        let h1 = map.insert(20).unwrap();
        let h2 = map.insert(30).unwrap();
        let _ = map.remove(h1).unwrap();

        // Full scan skips removed slot h1.
        let mut visited = Vec::new();
        let res = map.try_for_each(|h, &v| {
            visited.push((h, v));
            ControlFlow::<u32>::Continue(())
        });
        assert_eq!(res, ControlFlow::Continue(()));
        assert_eq!(visited, vec![(h0, 10), (h2, 30)]);

        // Early break stops immediately without visiting h2.
        let mut seen_before_break = 0u32;
        let stopped = map.try_for_each(|_h, &v| {
            seen_before_break += 1;
            if v == 10 {
                ControlFlow::Break(v)
            } else {
                ControlFlow::Continue(())
            }
        });
        assert_eq!(stopped, ControlFlow::Break(10));
        assert_eq!(seen_before_break, 1);
    }
}
