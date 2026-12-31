//! A moment in which the whole guest stands still, for a save state (`docs/architecture.md` §9.2).
//!
//! The host leaves a [`CutRequest`] at the [`CutDesk`] of the session. The machine brings every core
//! to where no thread is in the middle of a call and all registers are put down, runs the request
//! with the state in its hands, and goes on. The clock of the guest does not count the time.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use viberden_state::{StateError, StateReader, StateWriter};
use viberden_types::{ByteLen, GuestPAddr};

/// The guest while it stands still.
pub trait GuestCut {
    /// Hands the threads what the GPU and the timers finished meanwhile.
    fn settle(&mut self);

    /// The physical memory that belongs to something, in order and without overlap.
    fn physical_in_use(&self) -> Vec<(GuestPAddr, ByteLen)>;

    /// Writes the process: kernel, threads and services. Not the memory, nor what the GPU has.
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError>;
}

/// A session that has not run yet, on its way to go on from a save state.
pub trait StateTarget {
    /// Replaces the process by the saved one. The memory comes separately, before the cores run.
    fn restore_state(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError>;

    /// Writes the process like [`GuestCut::save`], to see whether all of it arrived.
    fn save_state(&self, w: &mut StateWriter) -> Result<(), StateError>;
}

/// What the host does during a cut, or why there was none.
pub type CutRequest = Box<dyn FnOnce(Result<&mut dyn GuestCut, StateError>) + Send>;

/// Where the host asks for a cut.
#[derive(Default)]
pub struct CutDesk {
    /// Tells the machine without a lock that there is something.
    waiting: AtomicBool,
    request: Mutex<Option<CutRequest>>,
}

impl fmt::Debug for CutDesk {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CutDesk")
            .field("waiting", &self.waiting)
            .finish_non_exhaustive()
    }
}

impl CutDesk {
    /// Leaves `request` for the machine. Returns it when another one is still waiting.
    pub fn ask(&self, request: CutRequest) -> Result<(), CutRequest> {
        let mut slot = self.request.lock().unwrap_or_else(PoisonError::into_inner);
        if slot.is_some() {
            return Err(request);
        }
        *slot = Some(request);
        self.waiting.store(true, Ordering::Release);
        Ok(())
    }

    /// Takes the request that waits.
    #[must_use]
    pub fn take(&self) -> Option<CutRequest> {
        if !self.waiting.load(Ordering::Acquire) {
            return None;
        }
        let mut slot = self.request.lock().unwrap_or_else(PoisonError::into_inner);
        self.waiting.store(false, Ordering::Release);
        slot.take()
    }
}
