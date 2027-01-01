//! How many shown pictures may be on their way from the GPU when there is no window.
//!
//! The game gets its screen back as soon as the copy of the picture is in the queue of the GPU.
//! Without a limit it would run ahead of a slow GPU by as many frames as it likes.

use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

/// One picture that is being read, and one behind it.
const MAX_ON_THEIR_WAY: usize = 2;

#[derive(Default)]
struct Places {
    taken: Mutex<usize>,
    left: Condvar,
}

impl Places {
    fn taken(&self) -> MutexGuard<'_, usize> {
        self.taken.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The places for pictures on their way.
#[derive(Clone, Default)]
pub(crate) struct PresentPlaces(Arc<Places>);

impl PresentPlaces {
    /// Waits for a place, which is taken until the result is dropped.
    pub(crate) fn take(&self) -> PresentPlace {
        let mut taken = self.0.taken();
        while *taken >= MAX_ON_THEIR_WAY {
            taken = (self.0.left.wait(taken)).unwrap_or_else(PoisonError::into_inner);
        }
        *taken = taken.saturating_add(1);
        drop(taken);
        PresentPlace(Arc::clone(&self.0))
    }
}

/// The place of one picture.
pub(crate) struct PresentPlace(Arc<Places>);

impl Drop for PresentPlace {
    fn drop(&mut self) {
        let mut taken = self.0.taken();
        *taken = taken.saturating_sub(1);
        drop(taken);
        self.0.left.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use super::{MAX_ON_THEIR_WAY, PresentPlaces};

    #[test]
    fn the_game_waits_when_all_places_are_taken() {
        let places = PresentPlaces::default();
        let mut taken: Vec<_> = (0..MAX_ON_THEIR_WAY).map(|_| places.take()).collect();
        let (got_one, next) = mpsc::channel();
        let waiting = std::thread::spawn({
            let places = places.clone();
            move || {
                let place = places.take();
                let _ = got_one.send(());
                drop(place);
            }
        });
        assert!(next.recv_timeout(Duration::from_millis(50)).is_err());
        drop(taken.pop());
        assert!(next.recv_timeout(Duration::from_secs(5)).is_ok());
        assert!(waiting.join().is_ok());
        assert_eq!(*places.0.taken(), MAX_ON_THEIR_WAY - 1);
    }
}
