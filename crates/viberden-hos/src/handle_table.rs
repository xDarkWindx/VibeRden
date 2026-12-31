//! Horizon OS per-process generational handle table ([`KHandleTable`]).
//!
//! Maps 32-bit guest handles (`[0..15)` index, `[15..30)` 15-bit `linear_id`, `[30..32)` reserved
//! zero) to 64-bit generational [`KernelObjectHandle`] values from `viberden-types`.
//! Verified against `Vibeden/src/core/hle/kernel/k_handle_table.h`.

use std::error::Error;
use std::fmt;
use std::num::NonZeroU16;
use std::ops::ControlFlow;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use viberden_types::KernelObjectHandle;

use crate::result::ResultCode;

/// Maximum per-process handle table capacity defined by Horizon OS (`KHandleTable::MaxTableSize`).
pub const MAX_HANDLE_TABLE_SIZE: u16 = 1024;
/// Invalid / null guest handle value (`0x0000_0000`).
pub const INVALID_GUEST_HANDLE: u32 = 0x0000_0000;
/// Horizon pseudo-handle denoting the calling thread (`0xFFFF_8000`).
pub const PSEUDO_HANDLE_CURRENT_THREAD: u32 = 0xFFFF_8000;
/// Horizon pseudo-handle denoting the calling process (`0xFFFF_8001`).
pub const PSEUDO_HANDLE_CURRENT_PROCESS: u32 = 0xFFFF_8001;

const MIN_LINEAR_ID: u16 = 1;
const MAX_LINEAR_ID: u16 = 0x7FFF;
const INDEX_MASK: u32 = 0x7FFF;
const LINEAR_ID_SHIFT: u32 = 15;
const LINEAR_ID_MASK: u32 = 0x7FFF;
const RESERVED_SHIFT: u32 = 30;

/// 32-bit Horizon OS guest handle (`index` `[0..15)`, `linear_id` `[15..30)`, `reserved` `[30..32)`).
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GuestHandle(u32);

impl GuestHandle {
    /// Wraps a raw 32-bit guest handle value without validation.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Encodes `(index, linear_id)` into a valid non-pseudo [`GuestHandle`] with `reserved == 0`.
    /// Returns `None` if `index >= 0x8000` or `linear_id > 0x7FFF`.
    #[must_use]
    pub const fn encode(index: u16, linear_id: NonZeroU16) -> Option<Self> {
        if index > MAX_LINEAR_ID || linear_id.get() > MAX_LINEAR_ID {
            return None;
        }
        // Disjoint bitfields [0..15) and [15..30).
        Some(Self(
            ((linear_id.get() as u32) << LINEAR_ID_SHIFT).wrapping_add(index as u32),
        ))
    }

    /// Returns the raw 32-bit guest handle value.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Extracts the 15-bit slot index (`bits [0..15)`).
    #[must_use]
    pub const fn index(self) -> u16 {
        (self.0 & INDEX_MASK) as u16
    }

    /// Extracts the 15-bit linear generation ID (`bits [15..30)`).
    #[must_use]
    pub const fn linear_id(self) -> u16 {
        ((self.0 >> LINEAR_ID_SHIFT) & LINEAR_ID_MASK) as u16
    }

    /// Extracts the 2-bit reserved field (`bits [30..32)`).
    #[must_use]
    pub const fn reserved(self) -> u8 {
        (self.0 >> RESERVED_SHIFT) as u8
    }

    /// Returns `true` when this handle is [`PSEUDO_HANDLE_CURRENT_THREAD`].
    #[must_use]
    pub const fn is_pseudo_current_thread(self) -> bool {
        self.0 == PSEUDO_HANDLE_CURRENT_THREAD
    }

    /// Returns `true` when this handle is [`PSEUDO_HANDLE_CURRENT_PROCESS`].
    #[must_use]
    pub const fn is_pseudo_current_process(self) -> bool {
        self.0 == PSEUDO_HANDLE_CURRENT_PROCESS
    }
}

impl fmt::Display for GuestHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "0x{:08X}", self.0)
    }
}

/// Outcome of resolving a 32-bit guest handle via [`KHandleTable::resolve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResolvedHandle {
    /// Pseudo-handle `0xFFFF_8000` (calling thread).
    CurrentThread,
    /// Pseudo-handle `0xFFFF_8001` (calling process).
    CurrentProcess,
    /// Valid table entry mapping to a generational [`KernelObjectHandle`].
    Object(KernelObjectHandle),
}

/// Structured error returned by [`KHandleTable`] operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HandleTableError {
    /// Requested table size is `0` or exceeds [`MAX_HANDLE_TABLE_SIZE`].
    InvalidTableSize {
        /// Requested slot count.
        requested: u16,
    },
    /// All slots in the handle table are currently occupied.
    CapacityExhausted {
        /// Configured slot count.
        table_size: u16,
    },
    /// Pseudo-handle was passed to an operation that requires a real table entry.
    PseudoHandleNotAllowed {
        /// Raw 32-bit guest handle.
        raw: u32,
    },
    /// Raw handle is zero, has non-zero reserved bits `[30..32)`, or has `linear_id == 0`.
    InvalidFormat {
        /// Raw 32-bit guest handle.
        raw: u32,
    },
    /// Decoded slot index is `>= table_size`.
    OutOfBounds {
        /// Raw 32-bit guest handle.
        raw: u32,
        /// Decoded slot index.
        index: u16,
        /// Configured slot count.
        table_size: u16,
    },
    /// Target slot is vacant or holds a different `linear_id`.
    StaleOrVacant {
        /// Raw 32-bit guest handle.
        raw: u32,
        /// Decoded slot index.
        index: u16,
    },
}

impl HandleTableError {
    /// Translates this error into the exact Horizon kernel [`ResultCode`].
    #[must_use]
    pub const fn to_result_code(self) -> ResultCode {
        match self {
            Self::CapacityExhausted { .. } => ResultCode::KERNEL_OUT_OF_HANDLES,
            Self::InvalidTableSize { .. }
            | Self::PseudoHandleNotAllowed { .. }
            | Self::InvalidFormat { .. }
            | Self::OutOfBounds { .. }
            | Self::StaleOrVacant { .. } => ResultCode::KERNEL_INVALID_HANDLE,
        }
    }
}

impl fmt::Display for HandleTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidTableSize { requested } => {
                write!(
                    f,
                    "invalid handle table size {requested} (must be 1..={MAX_HANDLE_TABLE_SIZE})"
                )
            }
            Self::CapacityExhausted { table_size } => {
                write!(f, "handle table exhausted (table_size={table_size})")
            }
            Self::PseudoHandleNotAllowed { raw } => {
                write!(f, "pseudo-handle 0x{raw:08X} is not allowed here")
            }
            Self::InvalidFormat { raw } => {
                write!(f, "malformed guest handle 0x{raw:08X}")
            }
            Self::OutOfBounds {
                raw,
                index,
                table_size,
            } => {
                write!(
                    f,
                    "guest handle 0x{raw:08X} index {index} out of bounds (table_size={table_size})"
                )
            }
            Self::StaleOrVacant { raw, index } => {
                write!(
                    f,
                    "guest handle 0x{raw:08X} at slot {index} is stale or vacant"
                )
            }
        }
    }
}

impl Error for HandleTableError {}

/// Live gauges and monotonic failure counters for [`KHandleTable`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HandleTableStats {
    /// Fixed slot capacity (`1..=1024`).
    pub table_size: u16,
    /// Currently live entries.
    pub live_count: u16,
    /// Peak `live_count` observed during the table's lifetime.
    pub high_water_live: u16,
    /// Number of times the 15-bit `linear_id` counter wrapped from `0x7FFF` to `1`.
    pub linear_id_wraps: u64,
    /// Rejected insertions due to table exhaustion.
    pub capacity_rejections: u64,
    /// Rejected lookups/removals caused by zero, reserved bits, zero `linear_id`, or OOB index.
    pub invalid_handle_lookups: u64,
    /// Rejected lookups/removals caused by vacant slots or mismatched `linear_id`.
    pub stale_handle_lookups: u64,
    /// Rejected pseudo-handles in `resolve_without_pseudo` or `remove`.
    pub pseudo_handle_rejections: u64,
}

#[derive(Debug, Clone, Copy, viberden_state::SaveState)]
struct LiveHandleEntry {
    linear_id: NonZeroU16,
    object: KernelObjectHandle,
}

#[derive(Debug, Default, Clone, Copy, viberden_state::SaveState)]
struct HandleSlot {
    entry: Option<LiveHandleEntry>,
    last_linear_id: u16,
}

/// Fixed-capacity Horizon OS process handle table (`1..=1024` slots).
#[derive(Debug, viberden_state::SaveState)]
pub struct KHandleTable {
    slots: Vec<HandleSlot>,
    free_list: Vec<u16>,
    table_size: u16,
    next_linear_id: u16,
    live_count: u16,
    high_water_live: u16,
    linear_id_wraps: u64,
    capacity_rejections: u64,
    invalid_handle_lookups: AtomicU64,
    stale_handle_lookups: AtomicU64,
    pseudo_handle_rejections: AtomicU64,
}

impl KHandleTable {
    /// Creates an empty handle table with fixed capacity `table_size` (`1..=1024`).
    ///
    /// Note (`[D8]`): Horizon NPDM metadata uses `handle_table_size == 0` to mean "default to
    /// [`MAX_HANDLE_TABLE_SIZE`] (`1024`)"; that normalization belongs to the NPDM loader
    /// (`1.4.1b`), whereas [`KHandleTable::new`] intentionally fails closed on a raw zero size.
    pub fn new(table_size: u16) -> Result<Self, HandleTableError> {
        if table_size == 0 || table_size > MAX_HANDLE_TABLE_SIZE {
            return Err(HandleTableError::InvalidTableSize {
                requested: table_size,
            });
        }
        let count = usize::from(table_size);
        let free_list = (0..table_size).rev().collect();
        Ok(Self {
            slots: vec![HandleSlot::default(); count],
            free_list,
            table_size,
            next_linear_id: MIN_LINEAR_ID,
            live_count: 0,
            high_water_live: 0,
            linear_id_wraps: 0,
            capacity_rejections: 0,
            invalid_handle_lookups: AtomicU64::new(0),
            stale_handle_lookups: AtomicU64::new(0),
            pseudo_handle_rejections: AtomicU64::new(0),
        })
    }

    /// Returns the configured fixed slot capacity.
    #[must_use]
    pub const fn table_size(&self) -> u16 {
        self.table_size
    }

    /// Returns the number of currently live handles.
    #[must_use]
    pub const fn len(&self) -> u16 {
        self.live_count
    }

    /// Returns `true` when no handles are currently live.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    /// Returns a snapshot of live gauges and diagnostic failure counters.
    #[must_use]
    pub fn stats(&self) -> HandleTableStats {
        HandleTableStats {
            table_size: self.table_size,
            live_count: self.live_count,
            high_water_live: self.high_water_live,
            linear_id_wraps: self.linear_id_wraps,
            capacity_rejections: self.capacity_rejections,
            // Relaxed is safe: monotonic diagnostic counters serialized by `&self` at sample points.
            invalid_handle_lookups: self.invalid_handle_lookups.load(AtomicOrdering::Relaxed),
            stale_handle_lookups: self.stale_handle_lookups.load(AtomicOrdering::Relaxed),
            pseudo_handle_rejections: self.pseudo_handle_rejections.load(AtomicOrdering::Relaxed),
        }
    }

    /// Inserts `object` into a free slot and returns its newly encoded [`GuestHandle`].
    pub fn insert(&mut self, object: KernelObjectHandle) -> Result<GuestHandle, HandleTableError> {
        let Some(index) = self.free_list.pop() else {
            self.capacity_rejections = self.capacity_rejections.saturating_add(1);
            return Err(HandleTableError::CapacityExhausted {
                table_size: self.table_size,
            });
        };

        let slot_idx = usize::from(index);
        // Intentional anti-ABA hardening (`[D8]`): avoid reissuing the slot's previous
        // `linear_id` on close+reopen even across a 15-bit counter wrap.
        let avoid = self.slots.get(slot_idx).map_or(0, |s| s.last_linear_id);
        let linear_id = self.alloc_linear_id(avoid);
        let Some(handle) = GuestHandle::encode(index, linear_id) else {
            self.free_list.push(index);
            return Err(HandleTableError::CapacityExhausted {
                table_size: self.table_size,
            });
        };

        if let Some(slot) = self.slots.get_mut(slot_idx) {
            slot.entry = Some(LiveHandleEntry { linear_id, object });
            slot.last_linear_id = linear_id.get();
        }
        self.live_count = self.live_count.saturating_add(1);
        self.high_water_live = self.high_water_live.max(self.live_count);
        Ok(handle)
    }

    /// Resolves `raw`, recognizing pseudo-handles (`CurrentThread`, `CurrentProcess`) as well as
    /// live table entries.
    pub fn resolve(&self, raw: u32) -> Result<ResolvedHandle, HandleTableError> {
        match raw {
            PSEUDO_HANDLE_CURRENT_THREAD => Ok(ResolvedHandle::CurrentThread),
            PSEUDO_HANDLE_CURRENT_PROCESS => Ok(ResolvedHandle::CurrentProcess),
            _ => self.resolve_without_pseudo(raw).map(ResolvedHandle::Object),
        }
    }

    /// Resolves `raw` against the handle table, rejecting pseudo-handles and counting every
    /// failure in the table's interior atomic counters.
    pub fn resolve_without_pseudo(&self, raw: u32) -> Result<KernelObjectHandle, HandleTableError> {
        let (slot_idx, linear_id) = self.decode_and_check_slot(raw)?;
        let Some(entry) = self.slots.get(slot_idx).and_then(|s| s.entry) else {
            self.stale_handle_lookups
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::StaleOrVacant {
                raw,
                index: GuestHandle::from_raw(raw).index(),
            });
        };
        if entry.linear_id.get() != linear_id {
            self.stale_handle_lookups
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::StaleOrVacant {
                raw,
                index: GuestHandle::from_raw(raw).index(),
            });
        }
        Ok(entry.object)
    }

    /// Closes and removes a live table handle, returning the removed [`KernelObjectHandle`].
    /// Always rejects pseudo-handles.
    pub fn remove(&mut self, raw: u32) -> Result<KernelObjectHandle, HandleTableError> {
        let (slot_idx, linear_id) = self.decode_and_check_slot(raw)?;
        let index = GuestHandle::from_raw(raw).index();
        let Some(slot) = self.slots.get_mut(slot_idx) else {
            self.stale_handle_lookups
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::StaleOrVacant { raw, index });
        };
        let Some(entry) = slot.entry else {
            self.stale_handle_lookups
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::StaleOrVacant { raw, index });
        };
        if entry.linear_id.get() != linear_id {
            self.stale_handle_lookups
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::StaleOrVacant { raw, index });
        }

        slot.entry = None;
        self.free_list.push(index);
        self.live_count = self.live_count.saturating_sub(1);
        Ok(entry.object)
    }

    /// Deterministically visits live `(GuestHandle, KernelObjectHandle)` pairs in ascending slot
    /// index order, stopping immediately on [`ControlFlow::Break`].
    pub fn try_for_each<B, F>(&self, mut f: F) -> ControlFlow<B>
    where
        F: FnMut(GuestHandle, KernelObjectHandle) -> ControlFlow<B>,
    {
        for (raw_idx, slot) in self.slots.iter().enumerate() {
            if let Some(entry) = slot.entry
                && let Ok(index) = u16::try_from(raw_idx)
                && let Some(handle) = GuestHandle::encode(index, entry.linear_id)
            {
                f(handle, entry.object)?;
            }
        }
        ControlFlow::Continue(())
    }

    fn decode_and_check_slot(&self, raw: u32) -> Result<(usize, u16), HandleTableError> {
        let handle = GuestHandle::from_raw(raw);
        if handle.is_pseudo_current_thread() || handle.is_pseudo_current_process() {
            self.pseudo_handle_rejections
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::PseudoHandleNotAllowed { raw });
        }
        if raw == INVALID_GUEST_HANDLE || handle.reserved() != 0 || handle.linear_id() == 0 {
            self.invalid_handle_lookups
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::InvalidFormat { raw });
        }
        let index = handle.index();
        if index >= self.table_size {
            self.invalid_handle_lookups
                .fetch_add(1, AtomicOrdering::Relaxed);
            return Err(HandleTableError::OutOfBounds {
                raw,
                index,
                table_size: self.table_size,
            });
        }
        Ok((usize::from(index), handle.linear_id()))
    }

    fn advance_linear_id(&mut self) -> u16 {
        let id = self.next_linear_id;
        if id >= MAX_LINEAR_ID {
            self.next_linear_id = MIN_LINEAR_ID;
            self.linear_id_wraps = self.linear_id_wraps.saturating_add(1);
        } else {
            self.next_linear_id = id.saturating_add(1);
        }
        id
    }

    fn alloc_linear_id(&mut self, avoid: u16) -> NonZeroU16 {
        let mut candidate = self.advance_linear_id();
        if candidate == avoid {
            candidate = self.advance_linear_id();
        }
        NonZeroU16::new(candidate).unwrap_or(NonZeroU16::MIN)
    }

    #[cfg(test)]
    fn set_next_linear_id_for_test(&mut self, next: u16) {
        self.next_linear_id = next;
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU16;
    use std::ops::ControlFlow;

    use viberden_types::KernelObjectHandle;

    use super::{
        GuestHandle, HandleTableError, INVALID_GUEST_HANDLE, KHandleTable, MAX_HANDLE_TABLE_SIZE,
        MAX_LINEAR_ID, PSEUDO_HANDLE_CURRENT_PROCESS, PSEUDO_HANDLE_CURRENT_THREAD, ResolvedHandle,
    };
    use crate::result::ResultCode;

    fn obj(index: u32, gen_id: u32) -> KernelObjectHandle {
        KernelObjectHandle::from_raw_parts(index, gen_id).unwrap()
    }

    #[test]
    fn guest_handle_encoding_and_pseudo_predicates() {
        let h = GuestHandle::encode(0x7FFF, NonZeroU16::new(0x7FFF).unwrap()).unwrap();
        assert_eq!(h.index(), 0x7FFF);
        assert_eq!(h.linear_id(), 0x7FFF);
        assert_eq!(h.reserved(), 0);
        assert_eq!(h.raw(), 0x3FFF_FFFF);
        assert_eq!(h.to_string(), "0x3FFF_FFFF".replace('_', ""));

        assert_eq!(
            GuestHandle::encode(0x8000, NonZeroU16::new(1).unwrap()),
            None
        );
        assert_eq!(
            GuestHandle::encode(0, NonZeroU16::new(0x8000).unwrap()),
            None
        );

        let cur_thread = GuestHandle::from_raw(PSEUDO_HANDLE_CURRENT_THREAD);
        let cur_proc = GuestHandle::from_raw(PSEUDO_HANDLE_CURRENT_PROCESS);
        assert!(cur_thread.is_pseudo_current_thread());
        assert!(!cur_thread.is_pseudo_current_process());
        assert!(cur_proc.is_pseudo_current_process());
        assert!(!cur_proc.is_pseudo_current_thread());
        assert_eq!(cur_thread.reserved(), 0b11);
    }

    #[test]
    fn handle_table_capacity_validation_and_exhaustion() {
        let err_zero = KHandleTable::new(0).unwrap_err();
        assert_eq!(
            err_zero,
            HandleTableError::InvalidTableSize { requested: 0 }
        );
        assert_eq!(err_zero.to_result_code(), ResultCode::KERNEL_INVALID_HANDLE);
        assert!(err_zero.to_string().contains("invalid handle table size"));

        let err_big = KHandleTable::new(MAX_HANDLE_TABLE_SIZE + 1).unwrap_err();
        assert_eq!(
            err_big,
            HandleTableError::InvalidTableSize {
                requested: MAX_HANDLE_TABLE_SIZE + 1
            }
        );

        let mut max_tbl = KHandleTable::new(MAX_HANDLE_TABLE_SIZE).unwrap();
        assert_eq!(max_tbl.table_size(), MAX_HANDLE_TABLE_SIZE);
        assert!(max_tbl.is_empty());
        assert_eq!(max_tbl.len(), 0);

        let mut tbl = KHandleTable::new(2).unwrap();
        let h0 = tbl.insert(obj(10, 1)).unwrap();
        let h1 = tbl.insert(obj(20, 1)).unwrap();
        assert_eq!(h0.index(), 0);
        assert_eq!(h1.index(), 1);
        assert!(!tbl.is_empty());
        assert_eq!(tbl.len(), 2);
        assert_eq!(tbl.stats().high_water_live, 2);

        let cap_err = tbl.insert(obj(30, 1)).unwrap_err();
        assert_eq!(
            cap_err,
            HandleTableError::CapacityExhausted { table_size: 2 }
        );
        assert_eq!(cap_err.to_result_code(), ResultCode::KERNEL_OUT_OF_HANDLES);
        assert!(cap_err.to_string().contains("exhausted"));
        assert_eq!(tbl.stats().capacity_rejections, 1);

        // Max table insert sanity.
        let hm = max_tbl.insert(obj(1, 1)).unwrap();
        assert_eq!(
            max_tbl.resolve(hm.raw()),
            Ok(ResolvedHandle::Object(obj(1, 1)))
        );
    }

    #[test]
    fn pseudo_handles_and_malformed_lookups() {
        let mut tbl = KHandleTable::new(4).unwrap();
        let h0 = tbl.insert(obj(100, 1)).unwrap();

        // Pseudo-handles succeed in resolve(), fail in resolve_without_pseudo() and remove().
        assert_eq!(
            tbl.resolve(PSEUDO_HANDLE_CURRENT_THREAD),
            Ok(ResolvedHandle::CurrentThread)
        );
        assert_eq!(
            tbl.resolve(PSEUDO_HANDLE_CURRENT_PROCESS),
            Ok(ResolvedHandle::CurrentProcess)
        );

        let thread_pseudo_err = tbl
            .resolve_without_pseudo(PSEUDO_HANDLE_CURRENT_THREAD)
            .unwrap_err();
        assert_eq!(
            thread_pseudo_err,
            HandleTableError::PseudoHandleNotAllowed {
                raw: PSEUDO_HANDLE_CURRENT_THREAD
            }
        );
        assert_eq!(
            thread_pseudo_err.to_result_code(),
            ResultCode::KERNEL_INVALID_HANDLE
        );
        assert!(thread_pseudo_err.to_string().contains("pseudo-handle"));

        let process_pseudo_err = tbl.remove(PSEUDO_HANDLE_CURRENT_PROCESS).unwrap_err();
        assert_eq!(
            process_pseudo_err,
            HandleTableError::PseudoHandleNotAllowed {
                raw: PSEUDO_HANDLE_CURRENT_PROCESS
            }
        );
        assert_eq!(tbl.stats().pseudo_handle_rejections, 2);

        // Zero, reserved bits, zero linear_id, and OOB index are rejected and counted via &self.
        let readonly = &tbl;
        let zero_err = readonly.resolve(INVALID_GUEST_HANDLE).unwrap_err();
        assert_eq!(
            zero_err,
            HandleTableError::InvalidFormat {
                raw: INVALID_GUEST_HANDLE
            }
        );
        assert!(zero_err.to_string().contains("malformed"));

        let reserved_raw = h0.raw() | (1 << 30);
        assert_eq!(
            readonly.resolve(reserved_raw),
            Err(HandleTableError::InvalidFormat { raw: reserved_raw })
        );

        let zero_linear_raw = 0x0000_0001; // index 1, linear_id 0
        assert_eq!(
            readonly.resolve(zero_linear_raw),
            Err(HandleTableError::InvalidFormat {
                raw: zero_linear_raw
            })
        );

        let oob_raw = GuestHandle::encode(4, NonZeroU16::new(1).unwrap())
            .unwrap()
            .raw();
        let oob_err = readonly.resolve(oob_raw).unwrap_err();
        assert_eq!(
            oob_err,
            HandleTableError::OutOfBounds {
                raw: oob_raw,
                index: 4,
                table_size: 4
            }
        );
        assert!(oob_err.to_string().contains("out of bounds"));
        assert_eq!(readonly.stats().invalid_handle_lookups, 4);
    }

    #[test]
    fn stale_and_vacant_handle_lookups() {
        let mut tbl = KHandleTable::new(4).unwrap();
        let h0 = tbl.insert(obj(100, 1)).unwrap();

        // Vacant slot lookup is counted as stale.
        let vacant_raw = GuestHandle::encode(2, NonZeroU16::new(1).unwrap())
            .unwrap()
            .raw();
        let vacant_err = tbl.resolve(vacant_raw).unwrap_err();
        assert_eq!(
            vacant_err,
            HandleTableError::StaleOrVacant {
                raw: vacant_raw,
                index: 2
            }
        );
        assert!(vacant_err.to_string().contains("stale or vacant"));
        assert_eq!(tbl.stats().stale_handle_lookups, 1);

        // Remove and verify stale handle fails before and after slot reuse.
        assert_eq!(tbl.remove(h0.raw()), Ok(obj(100, 1)));
        assert_eq!(tbl.len(), 0);
        assert_eq!(
            tbl.remove(h0.raw()),
            Err(HandleTableError::StaleOrVacant {
                raw: h0.raw(),
                index: 0
            })
        );
        let h0_v2 = tbl.insert(obj(200, 2)).unwrap();
        assert_eq!(h0_v2.index(), 0);
        assert_ne!(h0_v2.linear_id(), h0.linear_id());
        assert_eq!(
            tbl.resolve(h0_v2.raw()),
            Ok(ResolvedHandle::Object(obj(200, 2)))
        );
        assert_eq!(
            tbl.resolve(h0.raw()),
            Err(HandleTableError::StaleOrVacant {
                raw: h0.raw(),
                index: 0
            })
        );
        assert_eq!(
            tbl.remove(h0.raw()),
            Err(HandleTableError::StaleOrVacant {
                raw: h0.raw(),
                index: 0
            })
        );
        assert_eq!(tbl.stats().stale_handle_lookups, 4);
    }

    #[test]
    fn linear_id_wrap_skips_zero_and_last_linear_id() {
        let mut tbl = KHandleTable::new(1).unwrap();
        tbl.set_next_linear_id_for_test(MAX_LINEAR_ID);

        let h_max = tbl.insert(obj(1, 1)).unwrap();
        assert_eq!(h_max.linear_id(), MAX_LINEAR_ID);
        assert_eq!(tbl.stats().linear_id_wraps, 1);

        // Close and reopen: next_linear_id wrapped to 1 (never 0).
        assert_eq!(tbl.remove(h_max.raw()), Ok(obj(1, 1)));
        let h_wrapped = tbl.insert(obj(2, 1)).unwrap();
        assert_eq!(h_wrapped.linear_id(), 1);
        assert_ne!(h_wrapped, h_max);

        // Force next_linear_id to collide with slot.last_linear_id (1) and verify it skips to 2.
        assert_eq!(tbl.remove(h_wrapped.raw()), Ok(obj(2, 1)));
        tbl.set_next_linear_id_for_test(1);
        let h_skipped = tbl.insert(obj(3, 1)).unwrap();
        assert_eq!(h_skipped.linear_id(), 2);
        assert_ne!(h_skipped, h_wrapped);

        // Force collision right at MAX_LINEAR_ID: skips MAX_LINEAR_ID, wraps to 1, counts wrap.
        assert_eq!(tbl.remove(h_skipped.raw()), Ok(obj(3, 1)));
        tbl.set_next_linear_id_for_test(MAX_LINEAR_ID);
        let h_at_max = tbl.insert(obj(4, 1)).unwrap();
        assert_eq!(h_at_max.linear_id(), MAX_LINEAR_ID);
        assert_eq!(tbl.remove(h_at_max.raw()), Ok(obj(4, 1)));
        tbl.set_next_linear_id_for_test(MAX_LINEAR_ID);
        let h_skip_wrap = tbl.insert(obj(5, 1)).unwrap();
        assert_eq!(h_skip_wrap.linear_id(), 1);
        assert_eq!(tbl.stats().linear_id_wraps, 3);
    }

    #[test]
    fn try_for_each_visits_in_slot_order_and_respects_break() {
        let mut tbl = KHandleTable::new(4).unwrap();
        let h0 = tbl.insert(obj(10, 1)).unwrap();
        let h1 = tbl.insert(obj(20, 1)).unwrap();
        let h2 = tbl.insert(obj(30, 1)).unwrap();
        assert_eq!(tbl.remove(h1.raw()), Ok(obj(20, 1)));

        let mut visited = Vec::new();
        let flow = tbl.try_for_each(|h, o| {
            visited.push((h, o));
            ControlFlow::<GuestHandle>::Continue(())
        });
        assert_eq!(flow, ControlFlow::Continue(()));
        assert_eq!(visited, vec![(h0, obj(10, 1)), (h2, obj(30, 1))]);

        let mut seen = 0_u32;
        let stopped = tbl.try_for_each(|h, _o| {
            seen += 1;
            if h == h0 {
                ControlFlow::Break(h)
            } else {
                ControlFlow::Continue(())
            }
        });
        assert_eq!(stopped, ControlFlow::Break(h0));
        assert_eq!(seen, 1);
    }
}
