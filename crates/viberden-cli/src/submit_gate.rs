//! Keeps GPU commands and guest accesses that need GPU results apart.
//!
//! While commands run, the bytes of a page change owner in steps: the page names an image before
//! the thread that owns the images knows it, or an image that is already owned gets one more draw.
//! An access that brings results back between two steps finds a page that nobody can give, or takes
//! the bytes of before that draw and leaves the page open for good.
//!
//! So commands run while nobody brings results back. Accesses do that side by side, and before the
//! next commands. An access from the thread that runs the commands goes through: it is between two
//! steps by itself. No side waits for the other while it holds the gate.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
struct Inside {
    /// The thread that runs commands.
    commands: Option<ThreadId>,
    /// Accesses that bring results back or wait to.
    accesses: usize,
}

#[derive(Debug, Default)]
pub(crate) struct SubmitGate {
    inside: Mutex<Inside>,
    left: Condvar,
    /// Accesses that had to wait for commands, and for how long in nanoseconds.
    waits: AtomicU64,
    waited: AtomicU64,
}

/// Commands may run until this is dropped.
#[derive(Debug)]
#[must_use = "the gate opens as soon as this is dropped"]
pub(crate) struct CommandsRun<'a>(&'a SubmitGate);

/// Results may be brought back until this is dropped.
#[derive(Debug)]
#[must_use = "the gate opens as soon as this is dropped"]
pub(crate) struct ResultsAccess<'a>(Option<&'a SubmitGate>);

/// Like [`ResultsAccess`], for whoever cannot borrow the gate.
#[derive(Debug)]
#[must_use = "the gate opens as soon as this is dropped"]
pub(crate) struct CommandsAway(Option<Arc<SubmitGate>>);

impl SubmitGate {
    fn inside(&self) -> MutexGuard<'_, Inside> {
        self.inside.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for every access that is inside. One thread runs commands at a time.
    pub(crate) fn run_commands(&self) -> CommandsRun<'_> {
        let mut inside = self
            .left
            .wait_while(self.inside(), |inside| {
                inside.accesses != 0 || inside.commands.is_some()
            })
            .unwrap_or_else(PoisonError::into_inner);
        inside.commands = Some(thread::current().id());
        CommandsRun(self)
    }

    /// Waits for the commands that run now.
    pub(crate) fn access_results(&self) -> ResultsAccess<'_> {
        ResultsAccess(self.enter_access().then_some(self))
    }

    /// Waits for the commands that run now, and lets no others run until the guard is dropped.
    pub(crate) fn keep_commands_away(self: &Arc<Self>) -> CommandsAway {
        CommandsAway(self.enter_access().then(|| Arc::clone(self)))
    }

    /// Whether this is the thread that runs the commands.
    pub(crate) fn is_in_commands(&self) -> bool {
        self.inside().commands == Some(thread::current().id())
    }

    /// Returns `false` for the thread that runs the commands, which does not enter.
    fn enter_access(&self) -> bool {
        let mut inside = self.inside();
        if inside.commands == Some(thread::current().id()) {
            return false;
        }
        inside.accesses = inside.accesses.saturating_add(1);
        if inside.commands.is_some() {
            let start = Instant::now();
            drop(
                self.left
                    .wait_while(inside, |inside| inside.commands.is_some())
                    .unwrap_or_else(PoisonError::into_inner),
            );
            self.waits.fetch_add(1, Ordering::Relaxed);
            let waited = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.waited.fetch_add(waited, Ordering::Relaxed);
        }
        true
    }

    fn leave_access(&self) {
        let mut inside = self.inside();
        inside.accesses = inside.accesses.saturating_sub(1);
        drop(inside);
        self.left.notify_all();
    }

    /// How many accesses waited for commands, and for how long together.
    pub(crate) fn waits(&self) -> (u64, Duration) {
        (
            self.waits.load(Ordering::Relaxed),
            Duration::from_nanos(self.waited.load(Ordering::Relaxed)),
        )
    }
}

impl Drop for CommandsRun<'_> {
    fn drop(&mut self) {
        self.0.inside().commands = None;
        self.0.left.notify_all();
    }
}

impl Drop for ResultsAccess<'_> {
    fn drop(&mut self) {
        if let Some(gate) = self.0 {
            gate.leave_access();
        }
    }
}

impl Drop for CommandsAway {
    fn drop(&mut self) {
        if let Some(gate) = &self.0 {
            gate.leave_access();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    use super::SubmitGate;

    /// Long enough for a thread that nothing holds back.
    const SOON: Duration = Duration::from_secs(20);
    /// Long enough to see that a thread is held back.
    const A_WHILE: Duration = Duration::from_millis(30);

    #[test]
    fn an_access_waits_for_the_commands_and_the_next_ones_wait_for_it() {
        let gate = SubmitGate::default();
        let (inside, is_inside) = mpsc::channel();
        let (leave, may_leave) = mpsc::channel::<()>();
        std::thread::scope(|scope| {
            let commands = gate.run_commands();
            let gate = &gate;
            let in_access = inside.clone();
            scope.spawn(move || {
                let access = gate.access_results();
                in_access.send("access").unwrap();
                may_leave.recv().unwrap();
                // Sent before the gate opens, so that it cannot come after the commands.
                in_access.send("access left").unwrap();
                drop(access);
            });
            while gate.inside().accesses == 0 {
                std::thread::yield_now();
            }
            assert!(is_inside.recv_timeout(A_WHILE).is_err());
            // The access asked before the next commands, so it goes first.
            drop(commands);
            scope.spawn(|| {
                let commands = gate.run_commands();
                inside.send("commands").unwrap();
                drop(commands);
            });
            assert_eq!(is_inside.recv_timeout(SOON), Ok("access"));
            assert!(is_inside.recv_timeout(A_WHILE).is_err());
            leave.send(()).unwrap();
            assert_eq!(is_inside.recv_timeout(SOON), Ok("access left"));
            assert_eq!(is_inside.recv_timeout(SOON), Ok("commands"));
        });
        let (waits, waited) = gate.waits();
        assert_eq!(waits, 1);
        assert!(waited >= A_WHILE, "{waited:?}");
    }

    #[test]
    fn accesses_go_side_by_side_and_the_commands_go_through_to_their_own_results() {
        let gate = SubmitGate::default();
        let first = gate.access_results();
        std::thread::scope(|scope| {
            scope.spawn(|| drop(gate.access_results()));
        });
        drop(first);
        let commands = gate.run_commands();
        drop(gate.access_results());
        // The access of the thread itself must not open the gate for the others.
        assert!(gate.inside().commands.is_some());
        drop(commands);
        assert_eq!(gate.waits(), (0, Duration::ZERO));
        drop(gate.run_commands());
    }

    #[test]
    fn commands_stay_away_until_the_guard_is_gone() {
        let gate = Arc::new(SubmitGate::default());
        let (ran, has_run) = mpsc::channel();
        std::thread::scope(|scope| {
            let away = gate.keep_commands_away();
            // Bringing results back under the guard is the point of it.
            drop(gate.access_results());
            let commands = Arc::clone(&gate);
            scope.spawn(move || {
                drop(commands.run_commands());
                ran.send(()).unwrap();
            });
            assert!(has_run.recv_timeout(A_WHILE).is_err());
            drop(away);
            assert_eq!(has_run.recv_timeout(SOON), Ok(()));
        });
        // The thread of the commands waits for nobody and opens nothing.
        let commands = gate.run_commands();
        drop(gate.keep_commands_away());
        assert!(gate.inside().commands.is_some());
        drop(commands);
        assert_eq!(gate.inside().accesses, 0);
    }
}
