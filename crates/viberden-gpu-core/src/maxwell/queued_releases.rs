//! Semaphore values that are still in the queue between the front and the back.
//!
//! The back runs the queue in order, whatever channel an operation came from. An acquire that a
//! release in the queue meets needs no wait then: all that its channel does next comes after that
//! release.
//!
//! The channel compares the word itself and does not wait for the draws, dispatches and copies that
//! it sent to the engines before. Whether one of them writes the word of an acquire first is open on
//! the console, too, so the front does not wait for them either.
//!
//! The release at the end of a dispatch is such a write of an engine. One that the front can read
//! is in this list because its value spares a wait, not because an acquire has to come after it.
//! Waiting for one that the front cannot read would be wrong: a word that meets the acquire now may
//! never do so again once the dispatch is over.

/// Address space of the GPU and address in it.
pub(super) type Word = (u64, u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Release {
    word: Word,
    /// Bytes from the word on that releases in the queue write: a long one has a time in the rest.
    len: u64,
    /// `None` after a write whose value is not known here.
    value: Option<u32>,
    /// Position in the queue of the last write.
    seq: u64,
}

/// What the queue does to a word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InQueue {
    /// Nothing: memory has the last value.
    Nothing,
    /// The last write leaves this value.
    Value(u32),
    /// It is written, but not known with what.
    Unknown,
}

/// The last write of each word that has a release in the queue.
#[derive(Debug, Default)]
pub(super) struct QueuedReleases {
    list: Vec<Release>,
    /// Up to this position there may be releases that are not in the list.
    left_out: u64,
}

impl QueuedReleases {
    /// More words than games wait on at a time.
    const MAX: usize = 256;

    /// Drops what the back has run up to `consumed`.
    fn forget(&mut self, consumed: u64) {
        self.list.retain(|release| release.seq > consumed);
    }

    /// Adds a release of `len` bytes, the value first, at position `seq`. `None` is a value that
    /// nobody knows yet.
    pub(super) fn release(
        &mut self,
        word: Word,
        len: u64,
        value: Option<u32>,
        seq: u64,
        consumed: u64,
    ) {
        self.write(word, len, seq);
        if let Some(release) = self.list.iter_mut().find(|release| release.word == word) {
            release.value = value;
            release.len = release.len.max(len);
            return;
        }
        if self.list.len() >= Self::MAX {
            self.forget(consumed);
        }
        if self.list.len() >= Self::MAX {
            self.left_out = seq;
            return;
        }
        self.list.push(Release {
            word,
            len,
            value,
            seq,
        });
    }

    /// Notes a write of `len` bytes that is no release of the words there.
    pub(super) fn write(&mut self, (space, start): Word, len: u64, seq: u64) {
        let end = start.saturating_add(len);
        for release in &mut self.list {
            let (its_space, at) = release.word;
            if its_space == space && at < end && start < at.saturating_add(4) {
                release.value = None;
                release.seq = seq;
            }
        }
    }

    /// Position of the last write of `word` that is in the list.
    pub(super) fn last_write(&self, word: Word) -> Option<u64> {
        let release = self.list.iter().find(|release| release.word == word)?;
        Some(release.seq)
    }

    /// What `word` holds when the queue is over, of which the back has run what is up to `consumed`.
    pub(super) fn at(&mut self, word: Word, consumed: u64) -> InQueue {
        self.forget(consumed);
        let mut is_unknown = self.left_out > consumed;
        for release in &self.list {
            if release.word == word {
                return release.value.map_or(InQueue::Unknown, InQueue::Value);
            }
            is_unknown |= release.word.0 == word.0
                && (release.word.1..release.word.1.saturating_add(release.len)).contains(&word.1);
        }
        if is_unknown {
            InQueue::Unknown
        } else {
            InQueue::Nothing
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORD: Word = (1, 0x100);

    #[test]
    fn a_word_has_the_value_of_its_last_release_until_the_back_ran_it() {
        let mut queue = QueuedReleases::default();
        assert_eq!(queue.at(WORD, 0), InQueue::Nothing);
        queue.release(WORD, 4, Some(5), 10, 0);
        queue.release((1, 0x104), 16, Some(7), 11, 0);
        assert_eq!(queue.at(WORD, 9), InQueue::Value(5));
        assert_eq!(queue.at((1, 0x104), 9), InQueue::Value(7));
        // The same address of another space, and one without a release.
        assert_eq!(queue.at((2, 0x100), 9), InQueue::Nothing);
        assert_eq!(queue.at((1, 0x114), 9), InQueue::Nothing);
        queue.release(WORD, 4, Some(6), 12, 9);
        assert_eq!(queue.at(WORD, 11), InQueue::Value(6));
        assert_eq!(queue.at((1, 0x104), 11), InQueue::Nothing);
        assert_eq!(queue.at(WORD, 12), InQueue::Nothing);
    }

    #[test]
    fn a_release_of_a_value_that_nobody_knows_leaves_the_word_unknown() {
        let mut queue = QueuedReleases::default();
        assert_eq!(queue.last_write(WORD), None);
        queue.release(WORD, 4, None, 10, 0);
        assert_eq!(queue.at(WORD, 9), InQueue::Unknown);
        assert_eq!(queue.last_write(WORD), Some(10));
        assert_eq!(queue.last_write((2, 0x100)), None);
        queue.release(WORD, 4, Some(5), 11, 9);
        assert_eq!(queue.at(WORD, 10), InQueue::Value(5));
        assert_eq!(queue.last_write(WORD), Some(11));
        queue.release(WORD, 4, None, 12, 10);
        assert_eq!(queue.at(WORD, 11), InQueue::Unknown);
        assert_eq!(queue.at(WORD, 12), InQueue::Nothing);
    }

    #[test]
    fn another_write_leaves_a_word_unknown_until_the_back_ran_it() {
        for (start, len, hits) in [
            (0xFC, 4, false),
            (0xFC, 5, true),
            (0x103, 1, true),
            (0x104, 4, false),
        ] {
            let mut queue = QueuedReleases::default();
            queue.release(WORD, 4, Some(5), 10, 0);
            queue.write((2, start), len, 20);
            assert_eq!(queue.at(WORD, 0), InQueue::Value(5));
            queue.write((1, start), len, 20);
            let expected = if hits {
                InQueue::Unknown
            } else {
                InQueue::Value(5)
            };
            assert_eq!(queue.at(WORD, 0), expected, "{start:#x} {len}");
            let expected = if hits {
                InQueue::Unknown
            } else {
                InQueue::Nothing
            };
            assert_eq!(queue.at(WORD, 19), expected, "{start:#x} {len}");
            assert_eq!(queue.at(WORD, 20), InQueue::Nothing);
        }
        // The rest of a long release holds a time, whatever a shorter one does after it.
        let mut queue = QueuedReleases::default();
        queue.release(WORD, 16, Some(6), 10, 0);
        queue.release(WORD, 4, Some(7), 11, 0);
        assert_eq!(queue.at(WORD, 0), InQueue::Value(7));
        for (word, expected) in [
            ((1, 0xFC), InQueue::Nothing),
            ((1, 0x104), InQueue::Unknown),
            ((1, 0x10C), InQueue::Unknown),
            ((1, 0x110), InQueue::Nothing),
            ((2, 0x108), InQueue::Nothing),
        ] {
            assert_eq!(queue.at(word, 0), expected, "{word:?}");
        }
        assert_eq!(queue.at((1, 0x108), 11), InQueue::Nothing);
        let mut queue = QueuedReleases::default();
        queue.release((1, 0x108), 4, Some(5), 10, 0);
        queue.release(WORD, 16, Some(6), 11, 0);
        assert_eq!(queue.at((1, 0x108), 0), InQueue::Unknown);
        queue.release((1, 0x108), 4, Some(7), 12, 0);
        assert_eq!(queue.at((1, 0x108), 0), InQueue::Value(7));
    }

    #[test]
    fn a_release_that_finds_no_room_is_waited_for() {
        let mut queue = QueuedReleases::default();
        let word = |i: u64| (1, 0x1000 + i * 16);
        let max = QueuedReleases::MAX as u64;
        for i in 0..max {
            queue.release(word(i), 4, Some(1), i + 1, 0);
        }
        queue.release(word(max), 4, Some(1), max + 1, 0);
        assert_eq!(queue.at(word(max), max), InQueue::Unknown);
        assert_eq!(queue.at(word(max), max + 1), InQueue::Nothing);
        // The back ran some of them meanwhile.
        for i in 0..max {
            queue.release(word(i), 4, Some(1), max + i + 2, max);
        }
        queue.release(word(max), 4, Some(9), 2 * max + 2, max + 2);
        assert_eq!(queue.at(word(max), max + 2), InQueue::Value(9));
        assert_eq!(queue.at(word(0), max + 2), InQueue::Nothing);
    }
}
