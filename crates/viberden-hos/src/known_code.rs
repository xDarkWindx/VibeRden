//! The code of a game that earlier runs translated, which its cores translate again while they have
//! no thread to run.
//!
//! A core that meets code for the first time interprets it and then stops the game to translate it.
//! Where a scene begins that is all six cores for some ten seconds. A block that is translated
//! before the game gets there costs it nothing.
//!
//! A session that goes on from a save state begins in the middle of a scene, and that list is of all
//! scenes. So a save state brings the blocks that its session ran in the moments after it was made,
//! while the file was being written. They are what the loaded one needs, in the order in which it needs
//! them, and the cores translate them first.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use viberden_types::{CpuCore, CpuEnv};

/// How long a core without a thread translates before it looks for one again.
const SLICE: Duration = Duration::from_micros(100);
/// How long a game that goes on from a save state waits for its code at most. *Ocarina* needs twice
/// that for all of it, but begins at 10 to 20 frames per second and not at 2 to 5.
const HOLD_LIMIT: Duration = Duration::from_millis(1500);
/// How long a core may take to come out of the guest and say what it ran.
const HAND_IN_LIMIT: Duration = Duration::from_millis(500);

/// The blocks that one program ran, as [`CpuCore::translated_blocks`] names them.
#[derive(Debug, Default)]
pub struct KnownCode {
    /// Of the runs before this one.
    before: Vec<u64>,
    /// Of the session that a save state is of, by core.
    first: OnceLock<Vec<Vec<u64>>>,
    /// Of this one, by the cores that ended.
    now: Mutex<Vec<u64>>,
    /// Of this one since it last stood still.
    runs: Mutex<Runs>,
    /// Goes with `runs`, once no core watches any more.
    all_handed_in: Condvar,
    /// The cores that watch are to hand in what they saw.
    is_asked: AtomicBool,
    /// How many of `before` the cores translated, all together.
    ahead: AtomicU64,
}

/// What the cores see that they run, for a save state.
#[derive(Debug, Default)]
struct Runs {
    /// Cores that did not hand theirs in yet.
    watching: usize,
    /// By core, in the order of the first run.
    lists: Vec<Vec<u64>>,
}

impl KnownCode {
    #[must_use]
    pub fn new(before: Vec<u64>) -> Self {
        Self {
            before,
            ..Self::default()
        }
    }

    /// The blocks of earlier runs and of the cores that ended in this one, each once.
    #[must_use]
    pub fn all(&self) -> Vec<u64> {
        let mut all = self.before.clone();
        all.extend_from_slice(&self.now.lock().unwrap_or_else(PoisonError::into_inner));
        all.sort_unstable();
        all.dedup();
        all
    }

    /// Blocks of earlier runs, and how many translations the cores made of them ahead of the game.
    #[must_use]
    pub fn progress(&self) -> (usize, u64) {
        (self.before.len(), self.ahead.load(Ordering::Relaxed))
    }

    /// Has the cores that start from now on translate what [`Self::runs`] gave before all others. Only
    /// the first call counts.
    pub fn begin_with(&self, runs: Vec<Vec<u64>>) {
        let _ = self.first.set(runs);
    }

    pub(crate) fn has_first(&self) -> bool {
        let lists = self.first.get();
        lists.is_some_and(|lists| lists.iter().any(|list| !list.is_empty()))
    }

    /// What each core runs from the last time that it stood still to `until`, in the order of the
    /// first run. Waits until then, unless the session ends.
    #[must_use]
    pub fn runs(&self, until: Instant) -> Vec<Vec<u64>> {
        let wait = |runs, limit| {
            let left = |runs: &mut Runs| runs.watching != 0;
            let waited = self.all_handed_in.wait_timeout_while(runs, limit, left);
            waited.unwrap_or_else(PoisonError::into_inner).0
        };
        let runs = wait(
            self.lock_runs(),
            until.saturating_duration_since(Instant::now()),
        );
        // Relaxed is enough: a core that sees it late hands in later, and the lock orders the lists.
        self.is_asked.store(true, Ordering::Relaxed);
        let mut runs = wait(runs, HAND_IN_LIMIT);
        self.is_asked.store(false, Ordering::Relaxed);
        std::mem::take(&mut runs.lists)
    }

    fn lock_runs(&self) -> MutexGuard<'_, Runs> {
        self.runs.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Keeps blocks that this run translated.
    pub fn add(&self, blocks: &[u64]) {
        let mut now = self.now.lock().unwrap_or_else(PoisonError::into_inner);
        now.extend_from_slice(blocks);
    }

    /// Keeps those of a core that ended.
    fn keep<E: CpuEnv, C: CpuCore<E>>(&self, core: &C) {
        let mut blocks = Vec::new();
        core.translated_blocks(&mut blocks);
        self.add(&blocks);
    }
}

/// Where one core is in the blocks that others ran.
#[derive(Debug)]
pub(crate) struct AheadOfGame<'a> {
    known: &'a KnownCode,
    core: usize,
    /// Of this core in the save state, of the others there, whose threads may come to this one, and of
    /// earlier runs. The core passes over what it has by then.
    own: &'a [u64],
    of_others: Vec<&'a [u64]>,
    of_earlier_runs: &'a [u64],
    /// Whether the core notes what it runs, for a save state that is being written.
    is_watching: bool,
}

impl<'a> AheadOfGame<'a> {
    pub(crate) fn new(known: &'a KnownCode, core: usize) -> Self {
        let lists = known.first.get().map_or(&[][..], Vec::as_slice);
        let others = lists.iter().enumerate().filter(|&(index, _)| index != core);
        Self {
            known,
            core,
            own: lists.get(core).map_or(&[], Vec::as_slice),
            of_others: others.map(|(_, list)| list.as_slice()).collect(),
            of_earlier_runs: &known.before,
            is_watching: false,
        }
    }

    pub(crate) fn is_done(&self) -> bool {
        !self.is_of_this_scene() && self.of_earlier_runs.is_empty()
    }

    fn is_of_this_scene(&self) -> bool {
        !self.own.is_empty() || self.of_others.iter().any(|list| !list.is_empty())
    }

    /// Whether it is worth all the time that the core has. In a scene that a save state brought, what
    /// is left once its own code is there is of other scenes, and translating without a pause would
    /// take a fourth of its frames.
    pub(crate) fn is_urgent(&self) -> bool {
        self.is_of_this_scene() || (!self.known.has_first() && !self.of_earlier_runs.is_empty())
    }

    /// Notes from now on what `core` runs, which stands still for a save state.
    pub(crate) fn watch<E: CpuEnv, C: CpuCore<E>>(&mut self, core: &mut C) {
        core.watch_runs(true);
        if !self.is_watching {
            self.is_watching = true;
            let mut runs = self.known.lock_runs();
            runs.watching = runs.watching.saturating_add(1);
        }
    }

    /// Hands in what `core` ran since then, once the save state wants it.
    pub(crate) fn hand_in_if_asked<E: CpuEnv, C: CpuCore<E>>(&mut self, core: &mut C) {
        if self.is_watching && self.known.is_asked.load(Ordering::Relaxed) {
            self.hand_in(core);
        }
    }

    fn hand_in<E: CpuEnv, C: CpuCore<E>>(&mut self, core: &mut C) {
        let mut blocks = Vec::new();
        core.watched_blocks(&mut blocks);
        core.watch_runs(false);
        self.is_watching = false;
        let mut runs = self.known.lock_runs();
        if runs.lists.len() <= self.core {
            runs.lists.resize(self.core.saturating_add(1), Vec::new());
        }
        if let Some(list) = runs.lists.get_mut(self.core) {
            *list = blocks;
        }
        runs.watching = runs.watching.saturating_sub(1);
        if runs.watching == 0 {
            self.known.all_handed_in.notify_all();
        }
    }

    /// Keeps what `core` knows, which will not run again.
    pub(crate) fn end<E: CpuEnv, C: CpuCore<E>>(&mut self, core: &mut C) {
        if self.is_watching {
            self.hand_in(core);
        }
        self.known.keep(core);
    }

    /// Translates what this core ran in a save state, before the game goes on from it. The core with
    /// the thread that the others wait for has no time for that later.
    pub(crate) fn before_the_game<E: CpuEnv, C: CpuCore<E>>(&mut self, core: &mut C, env: &mut E) {
        let since = Instant::now();
        while !self.own.is_empty() && since.elapsed() < HOLD_LIMIT {
            self.go_on(core, env);
        }
    }

    /// Translates for a moment, on a core that has nothing else to do.
    pub(crate) fn go_on<E: CpuEnv, C: CpuCore<E>>(&mut self, core: &mut C, env: &mut E) {
        let lists = [&mut self.own].into_iter().chain(&mut self.of_others);
        let Some(list) = (lists.chain([&mut self.of_earlier_runs])).find(|list| !list.is_empty())
        else {
            return;
        };
        let before = core.code_stats().translations;
        let done = core.translate_ahead(env, list, SLICE);
        let translated = core.code_stats().translations.saturating_sub(before);
        self.known.ahead.fetch_add(translated, Ordering::Relaxed);
        *list = match list.get(done..) {
            Some(left) if done != 0 => left,
            _ => &[],
        };
    }
}
