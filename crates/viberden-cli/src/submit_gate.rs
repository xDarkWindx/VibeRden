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

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

#[derive(Debug, Default)]
struct Inside {
    /// Threads currently executing Data-stage (or sequential Back) GPU commands.
    command_threads: Vec<ThreadId>,
    /// Threads currently executing Image-stage GPU commands (may drain while `producers_away`).
    image_threads: Vec<ThreadId>,
    /// Accesses that bring results back or wait to (block both Data and Image command slots).
    accesses: usize,
    /// Threads holding `keep_commands_away()` (pause Data/Back producers while allowing Image drain).
    producers_away_threads: Vec<ThreadId>,
}

#[derive(Debug, Default)]
pub(crate) struct SubmitGate {
    inside: Mutex<Inside>,
    left: Condvar,
    /// Number of guest result accesses currently waiting for or inside `access_results()`.
    waiting_accesses: AtomicUsize,
    /// Accesses that had to wait for commands, and for how long in nanoseconds.
    waits: AtomicU64,
    waited: AtomicU64,
}

/// Data/Back commands may run until this is dropped.
#[derive(Debug)]
#[must_use = "the gate opens as soon as this is dropped"]
pub(crate) struct CommandsRun<'a>(&'a SubmitGate);

/// Image-stage commands may run until this is dropped.
#[derive(Debug)]
#[must_use = "the gate opens as soon as this is dropped"]
pub(crate) struct ImageCommandsRun<'a>(&'a SubmitGate);

/// Results may be brought back until this is dropped.
#[derive(Debug)]
#[must_use = "the gate opens as soon as this is dropped"]
pub(crate) struct ResultsAccess<'a>(Option<&'a SubmitGate>);

/// Like [`ResultsAccess`], for whoever cannot borrow the gate.
#[derive(Debug)]
#[must_use = "the gate opens as soon as this is dropped"]
pub(crate) struct CommandsAway(Option<Arc<SubmitGate>>);

/// Temporarily leaves `run_commands` on the current thread so blocking waits cannot deadlock
/// guest result accesses; re-enters on drop after active accesses leave.
#[derive(Debug)]
#[must_use = "commands resume only after this guard is dropped"]
pub(crate) struct ReenterCommands<'a>(&'a SubmitGate);

impl SubmitGate {
    fn inside(&self) -> MutexGuard<'_, Inside> {
        self.inside.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Waits for every access and producer-pause guard to leave, then enters the Data/Back command
    /// slot. Multiple command-stage threads may coexist while blocking guest result accesses.
    pub(crate) fn run_commands(&self) -> CommandsRun<'_> {
        let mut inside = self
            .left
            .wait_while(self.inside(), |inside| {
                inside.accesses != 0 || !inside.producers_away_threads.is_empty()
            })
            .unwrap_or_else(PoisonError::into_inner);
        inside.command_threads.push(thread::current().id());
        CommandsRun(self)
    }

    /// Enters the Image-stage command slot. Blocked only by `access_results()`, NOT by
    /// `keep_commands_away()`, so queued ops can drain while a guest fault pauses `DataStage`.
    pub(crate) fn run_image_commands(&self) -> ImageCommandsRun<'_> {
        let mut inside = self
            .left
            .wait_while(self.inside(), |inside| inside.accesses != 0)
            .unwrap_or_else(PoisonError::into_inner);
        inside.image_threads.push(thread::current().id());
        ImageCommandsRun(self)
    }

    /// Waits for the commands that run now.
    pub(crate) fn access_results(&self) -> ResultsAccess<'_> {
        ResultsAccess(self.enter_access().then_some(self))
    }

    /// Waits for Data/Back producer commands to leave and keeps new ones away until dropped,
    /// while still allowing `ImageStage` (`run_image_commands`) to drain already-queued ops.
    pub(crate) fn keep_commands_away(self: &Arc<Self>) -> CommandsAway {
        CommandsAway(self.enter_producers_away().then(|| Arc::clone(self)))
    }

    /// Whether this thread is currently inside a `run_commands()` or `run_image_commands()` guard.
    pub(crate) fn is_in_commands(&self) -> bool {
        let me = thread::current().id();
        let inside = self.inside();
        inside.command_threads.contains(&me) || inside.image_threads.contains(&me)
    }

    /// Whether this thread currently holds a `keep_commands_away()` guard.
    pub(crate) fn is_keeping_producers_away(&self) -> bool {
        let me = thread::current().id();
        self.inside().producers_away_threads.contains(&me)
    }

    /// Temporarily releases this thread's command slot so a blocking wait cannot deadlock guest
    /// result accesses. Returns `None` if this thread is not currently inside `run_commands()`.
    pub(crate) fn temporarily_leave_commands(&self) -> Option<ReenterCommands<'_>> {
        let me = thread::current().id();
        let mut inside = self.inside();
        let pos = inside.command_threads.iter().position(|&id| id == me)?;
        let _ = inside.command_threads.swap_remove(pos);
        drop(inside);
        self.left.notify_all();
        Some(ReenterCommands(self))
    }

    /// Whether a guest result access is currently waiting on commands to leave.
    #[inline]
    pub(crate) fn has_waiting_access(&self) -> bool {
        self.waiting_accesses.load(Ordering::Acquire) != 0
    }

    /// Returns `false` for a thread already running commands, which does not enter.
    fn enter_access(&self) -> bool {
        let me = thread::current().id();
        let mut inside = self.inside();
        if inside.command_threads.contains(&me) || inside.image_threads.contains(&me) {
            return false;
        }
        inside.accesses = inside.accesses.saturating_add(1);
        if !inside.command_threads.is_empty() || !inside.image_threads.is_empty() {
            self.waiting_accesses.fetch_add(1, Ordering::Release);
            let start = Instant::now();
            drop(
                self.left
                    .wait_while(inside, |inside| {
                        !inside.command_threads.is_empty() || !inside.image_threads.is_empty()
                    })
                    .unwrap_or_else(PoisonError::into_inner),
            );
            self.waiting_accesses.fetch_sub(1, Ordering::Release);
            self.waits.fetch_add(1, Ordering::Relaxed);
            let waited = u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            self.waited.fetch_add(waited, Ordering::Relaxed);
        }
        true
    }

    /// Returns `false` for a thread already running commands, which does not enter.
    fn enter_producers_away(&self) -> bool {
        let me = thread::current().id();
        let mut inside = self.inside();
        if inside.command_threads.contains(&me) || inside.image_threads.contains(&me) {
            return false;
        }
        inside.producers_away_threads.push(me);
        if !inside.command_threads.is_empty() {
            let start = Instant::now();
            drop(
                self.left
                    .wait_while(inside, |inside| !inside.command_threads.is_empty())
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

    fn leave_producers_away(&self) {
        let me = thread::current().id();
        let mut inside = self.inside();
        if let Some(pos) = inside
            .producers_away_threads
            .iter()
            .position(|&id| id == me)
        {
            let _ = inside.producers_away_threads.swap_remove(pos);
        }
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

impl Drop for ReenterCommands<'_> {
    fn drop(&mut self) {
        let mut inside = self
            .0
            .left
            .wait_while(self.0.inside(), |inside| {
                inside.accesses != 0 || !inside.producers_away_threads.is_empty()
            })
            .unwrap_or_else(PoisonError::into_inner);
        inside.command_threads.push(thread::current().id());
    }
}

impl Drop for CommandsRun<'_> {
    fn drop(&mut self) {
        let me = thread::current().id();
        let mut inside = self.0.inside();
        if let Some(pos) = inside.command_threads.iter().position(|&id| id == me) {
            let _ = inside.command_threads.swap_remove(pos);
        }
        let should_notify = inside.accesses != 0 || !inside.producers_away_threads.is_empty();
        drop(inside);
        if should_notify {
            self.0.left.notify_all();
        }
    }
}

impl Drop for ImageCommandsRun<'_> {
    fn drop(&mut self) {
        let me = thread::current().id();
        let mut inside = self.0.inside();
        if let Some(pos) = inside.image_threads.iter().position(|&id| id == me) {
            let _ = inside.image_threads.swap_remove(pos);
        }
        let should_notify = inside.accesses != 0;
        drop(inside);
        if should_notify {
            self.0.left.notify_all();
        }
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
            gate.leave_producers_away();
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
        assert_ne!(
            gate.inside().command_threads,
            [] as [std::thread::ThreadId; 0]
        );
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
        assert_ne!(
            gate.inside().command_threads,
            [] as [std::thread::ThreadId; 0]
        );
        drop(commands);
        assert_eq!(gate.inside().accesses, 0);
    }

    #[test]
    fn two_command_threads_run_concurrently_and_block_access_until_both_leave() {
        let gate = SubmitGate::default();
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_one_tx, release_one_rx) = mpsc::channel::<()>();
        let (release_two_tx, release_two_rx) = mpsc::channel::<()>();
        let (acc_entered_tx, acc_entered_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let gate = &gate;
            let e1 = entered_tx.clone();
            scope.spawn(move || {
                let _c = gate.run_commands();
                e1.send("c1").unwrap();
                release_one_rx.recv().unwrap();
            });
            let e2 = entered_tx;
            scope.spawn(move || {
                let _c = gate.run_commands();
                e2.send("c2").unwrap();
                release_two_rx.recv().unwrap();
            });
            // Both command threads enter concurrently without blocking each other.
            let mut got = [
                entered_rx.recv_timeout(SOON).unwrap(),
                entered_rx.recv_timeout(SOON).unwrap(),
            ];
            got.sort_unstable();
            assert_eq!(got, ["c1", "c2"]);

            // Guest access waits until BOTH command threads have left.
            scope.spawn(move || {
                let _a = gate.access_results();
                acc_entered_tx.send(()).unwrap();
            });
            while gate.inside().accesses == 0 {
                std::thread::yield_now();
            }
            assert!(acc_entered_rx.recv_timeout(A_WHILE).is_err());

            release_one_tx.send(()).unwrap();
            assert!(acc_entered_rx.recv_timeout(A_WHILE).is_err());

            release_two_tx.send(()).unwrap();
            assert_eq!(acc_entered_rx.recv_timeout(SOON), Ok(()));
        });
    }

    #[test]
    fn temporarily_leave_commands_lets_access_proceed_then_reenters() {
        let gate = SubmitGate::default();
        let (done_tx, done_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let _commands = gate.run_commands();
            assert!(gate.is_in_commands());
            let reenter = gate.temporarily_leave_commands().expect("must be inside");
            assert!(!gate.is_in_commands());
            let gate_ref = &gate;
            scope.spawn(move || {
                let _access = gate_ref.access_results();
                done_tx.send("access_ok").unwrap();
            });
            assert_eq!(done_rx.recv_timeout(SOON).unwrap(), "access_ok");
            drop(reenter);
            assert!(gate.is_in_commands());
        });
        assert!(!gate.is_in_commands());
    }

    #[test]
    fn keep_commands_away_pauses_data_commands_while_allowing_image_commands_to_drain() {
        let gate = Arc::new(SubmitGate::default());
        let (data_ran_tx, data_ran_rx) = mpsc::channel();
        let (img_entered_tx, img_entered_rx) = mpsc::channel();
        let (img_release_tx, img_release_rx) = mpsc::channel::<()>();
        let (img_blocked_tx, img_blocked_rx) = mpsc::channel();
        let (acc_entered_tx, acc_entered_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let away = gate.keep_commands_away();
            assert!(gate.is_keeping_producers_away());

            // Data commands stay blocked while `keep_commands_away()` is held.
            let g_data = Arc::clone(&gate);
            scope.spawn(move || {
                drop(g_data.run_commands());
                data_ran_tx.send(()).unwrap();
            });
            assert!(data_ran_rx.recv_timeout(A_WHILE).is_err());

            // Image commands MUST still enter and drain while `keep_commands_away()` is held.
            let g_img = Arc::clone(&gate);
            scope.spawn(move || {
                let _img = g_img.run_image_commands();
                assert!(g_img.is_in_commands());
                img_entered_tx.send(()).unwrap();
                img_release_rx.recv().unwrap();
            });
            assert_eq!(img_entered_rx.recv_timeout(SOON), Ok(()));

            // `access_results()` waits for the active image command slot to leave, and blocks
            // subsequent image commands until `access_results()` drops.
            let g_acc = Arc::clone(&gate);
            scope.spawn(move || {
                let _acc = g_acc.access_results();
                acc_entered_tx.send(()).unwrap();
                std::thread::sleep(A_WHILE);
            });
            while gate.inside().accesses == 0 {
                std::thread::yield_now();
            }
            assert!(acc_entered_rx.recv_timeout(A_WHILE).is_err());

            img_release_tx.send(()).unwrap();
            assert_eq!(acc_entered_rx.recv_timeout(SOON), Ok(()));

            let g_img2 = Arc::clone(&gate);
            scope.spawn(move || {
                drop(g_img2.run_image_commands());
                img_blocked_tx.send(()).unwrap();
            });
            assert_eq!(img_blocked_rx.recv_timeout(SOON), Ok(()));

            // Dropping `keep_commands_away()` unblocks waiting Data commands.
            drop(away);
            assert!(!gate.is_keeping_producers_away());
            assert_eq!(data_ran_rx.recv_timeout(SOON), Ok(()));
        });
        assert_eq!(
            gate.inside().command_threads,
            [] as [std::thread::ThreadId; 0]
        );
        assert_eq!(
            gate.inside().image_threads,
            [] as [std::thread::ThreadId; 0]
        );
        assert_eq!(
            gate.inside().producers_away_threads,
            [] as [std::thread::ThreadId; 0]
        );
        assert_eq!(gate.inside().accesses, 0);
    }

    #[test]
    fn has_waiting_access_tracks_access_waiting_on_image_commands() {
        let gate = Arc::new(SubmitGate::default());
        assert!(!gate.has_waiting_access());
        let (entered_tx, entered_rx) = mpsc::channel();
        std::thread::scope(|scope| {
            let img = gate.run_image_commands();
            assert!(!gate.has_waiting_access());
            let g_acc = Arc::clone(&gate);
            scope.spawn(move || {
                let _acc = g_acc.access_results();
                entered_tx.send(()).unwrap();
            });
            while !gate.has_waiting_access() {
                std::thread::yield_now();
            }
            assert!(entered_rx.recv_timeout(A_WHILE).is_err());
            drop(img);
            assert_eq!(entered_rx.recv_timeout(SOON), Ok(()));
        });
        assert!(!gate.has_waiting_access());
    }
}
