//! The code of a game that earlier runs translated, which its cores translate again while they have
//! no thread to run.
//!
//! A core that meets code for the first time interprets it and then stops the game to translate it.
//! Where a scene begins that is all six cores for some ten seconds. A block that is translated
//! before the game gets there costs it nothing.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use viberden_types::{CpuCore, CpuEnv};

/// How long a core without a thread translates before it looks for one again.
const SLICE: Duration = Duration::from_micros(100);

/// The blocks that one program ran, as [`CpuCore::translated_blocks`] names them.
#[derive(Debug, Default)]
pub struct KnownCode {
    /// Of the runs before this one.
    before: Vec<u64>,
    /// Of this one, by the cores that ended.
    now: Mutex<Vec<u64>>,
    /// How many of `before` the cores translated, all together.
    ahead: AtomicU64,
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

    /// Keeps blocks that this run translated.
    pub fn add(&self, blocks: &[u64]) {
        let mut now = self.now.lock().unwrap_or_else(PoisonError::into_inner);
        now.extend_from_slice(blocks);
    }

    /// Keeps those of a core that ended.
    pub(crate) fn keep<E: CpuEnv, C: CpuCore<E>>(&self, core: &C) {
        let mut blocks = Vec::new();
        core.translated_blocks(&mut blocks);
        self.add(&blocks);
    }
}

/// Where one core is in the blocks of earlier runs.
#[derive(Debug)]
pub(crate) struct AheadOfGame<'a> {
    known: &'a KnownCode,
    left: &'a [u64],
}

impl<'a> AheadOfGame<'a> {
    pub(crate) fn new(known: &'a KnownCode) -> Self {
        Self {
            known,
            left: &known.before,
        }
    }

    pub(crate) const fn is_done(&self) -> bool {
        self.left.is_empty()
    }

    /// Translates for a moment, on a core that has nothing else to do.
    pub(crate) fn go_on<E: CpuEnv, C: CpuCore<E>>(&mut self, core: &mut C, env: &mut E) {
        let before = core.code_stats().translations;
        let done = core.translate_ahead(env, self.left, SLICE);
        let translated = core.code_stats().translations.saturating_sub(before);
        self.known.ahead.fetch_add(translated, Ordering::Relaxed);
        self.left = match self.left.get(done..) {
            Some(left) if done != 0 => left,
            _ => &[],
        };
    }
}
