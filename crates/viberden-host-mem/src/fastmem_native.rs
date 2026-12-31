//! What [`FastmemArena`] needs for a host that runs the code of the guest itself.
//!
//! The addresses of the guest are those of the host then, and the code that runs is a copy of the
//! guest's with some instructions replaced. The copy stands in front of the view of the page: guest
//! memory keeps its own bytes, and the page gets its view back as soon as anything about it changes.

use std::sync::Arc;

use super::{ArenaState, FastmemArena};
use crate::os_vm::{
    OsVmError, SharedMemorySection, to_usize, validate_address_space_bits, validate_aligned_range,
};
use crate::run_map::RunValue;

/// First guest address of an arena for native code. The runtime of an Android app keeps its heap in
/// the lowest 4 GiB, and `Vibeden` starts here as well.
pub const NATIVE_GUEST_START: u64 = 1 << 36;

const NATIVE_GUEST_BITS: u32 = 38;

/// End of the guest addresses of such an arena. Many phones give a process 39 bits, with the program
/// at two thirds of them and the libraries at the end.
pub const NATIVE_GUEST_END: u64 = 1 << NATIVE_GUEST_BITS;

/// A host page with a copy of its code in front.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Shown;

impl RunValue for Shown {
    fn advance(&self, _n: u64) -> Self {
        *self
    }
}

impl FastmemArena {
    pub(crate) fn new_shared_for_native_code(
        section: Arc<SharedMemorySection>,
    ) -> Result<Self, OsVmError> {
        let end = validate_address_space_bits(NATIVE_GUEST_BITS)?;
        let start = to_usize(NATIVE_GUEST_START)?;
        let size = to_usize(end.saturating_sub(NATIVE_GUEST_START))?;
        Self::new_shared_at(section, NATIVE_GUEST_BITS, NATIVE_GUEST_START, |ops| {
            ops.reserve_placeholder_range_at(start, size)
        })
    }

    /// Counts how often code was hidden or unmapped. Whoever prepares code asks before reading it.
    #[must_use]
    pub fn code_version(&self) -> u64 {
        (self.state.lock()).map_or(0, |state| state.code_version)
    }

    /// Has the host run `code` at `va`, which starts there and covers whole host pages. The pages
    /// have to be readable for the guest. `false`, and nothing changes, if it is no longer code of
    /// that `version`.
    pub fn show_code(&self, va: u64, code: &[u8], version: u64) -> Result<bool, OsVmError> {
        let len = u64::try_from(code.len())
            .map_err(|_| OsVmError::SizeExceedsAddressSpace { size: u64::MAX })?;
        let end = validate_aligned_range(va, len, self.host_page_size.get(), self.arena_size)?;
        let (ops, _) = self.shared_backing()?;
        let target = self.subrange_ptr(va)?;
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        if state.code_version != version {
            return Ok(false);
        }
        let (first, last) = self.host_page_indices(va, end);
        let count = last.saturating_sub(first).saturating_add(1);
        for (_, _, protect) in state.committed_pages.pieces(first, count) {
            match protect {
                None => return Err(OsVmError::UncommittedRange { offset: va, len }),
                Some(protect) if !protect.is_readable() => {
                    return Err(OsVmError::ProtectionViolation { offset: va, len });
                }
                Some(_) => {}
            }
        }
        // SAFETY: The range is page-aligned, inside the reservation of `self` and mapped, and
        // nobody holds Rust references into the arena.
        unsafe { ops.show_code(target, code) }?;
        let _ = state.shown_code.assign(first, count, Some(Shown));
        Ok(true)
    }

    /// Whether the host page at `va` has a copy of its code in front.
    #[must_use]
    pub fn shows_code(&self, va: u64) -> bool {
        let page = va.checked_div(self.host_page_size.get()).unwrap_or(0);
        (self.state.lock()).is_ok_and(|state| state.shown_code.get(page).is_some())
    }

    /// Takes the copies in `[va, va + len)` away: the guest runs what is in its memory by now. The
    /// range may reach past the arena.
    pub fn hide_code(&self, va: u64, len: u64) -> Result<(), OsVmError> {
        let end = va.saturating_add(len).min(self.arena_size);
        if va >= end {
            return Ok(());
        }
        let (first, last) = self.host_page_indices(va, end);
        let count = last.saturating_sub(first).saturating_add(1);
        let mut state = self.state.lock().map_err(|_| OsVmError::LockPoisoned)?;
        state.code_version = state.code_version.wrapping_add(1);
        self.hide_code_locked(&mut state, first, count)
    }

    pub(super) fn hide_code_locked(
        &self,
        state: &mut ArenaState,
        first: u64,
        count: u64,
    ) -> Result<(), OsVmError> {
        if state.shown_code.is_uniform(first, count, None) {
            return Ok(());
        }
        let (ops, section) = self.shared_backing()?;
        let page = self.host_page_size.get();
        for (start, pages, shown) in state.shown_code.pieces(first, count) {
            if shown.is_none() {
                continue;
            }
            for (start, pages, protect) in state.committed_pages.pieces(start, pages) {
                let Some(protect) = protect else { continue };
                let from = start.saturating_mul(page);
                let to = from.saturating_add(pages.saturating_mul(page));
                for (view_va, view) in super::views_overlapping(&state.mapped_views, from, to) {
                    let cut = from.max(view_va);
                    let cut_end = to.min(view_va.saturating_add(view.len));
                    let paddr = (view.paddr_start).saturating_add(cut.saturating_sub(view_va));
                    let target = self.subrange_ptr(cut)?;
                    let len = to_usize(cut_end.saturating_sub(cut))?;
                    // SAFETY: The range is a page-aligned part of a live view of `self`, and
                    // `paddr` is where that part of the view was mapped from.
                    unsafe { ops.map_section_view(section, target, paddr, len, protect) }?;
                }
            }
            let _ = state.shown_code.assign(start, pages, None);
        }
        Ok(())
    }
}
