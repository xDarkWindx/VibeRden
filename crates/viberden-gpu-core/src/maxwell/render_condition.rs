//! What a pair of reports must say for the draws and clears after it to paint
//! (`RENDER_ENABLE_MODE` `2..=4`), and who knows the answer.
//!
//! The condition is a fact of the stream: it holds the reports as they are when the mode is
//! written. A front that runs ahead of `GPUBack` does not know them yet, and does not need to: the
//! registers move the same way whether a draw paints or not. It sends the condition in the order of
//! the stream, marks the draws under it, and `GPUBack` decides.

/// Size of what a condition reads: two reports of 16 bytes, without the last timestamp.
pub const RENDER_REPORT_BYTES: usize = 24;

/// Test of a pair of reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RenderTest {
    /// The first report counted something and has a sequence (mode `2`).
    Counted,
    /// Both reports hold the same value (mode `3`).
    Equal,
    /// The reports hold different values (mode `4`).
    Differ,
}

impl RenderTest {
    /// The test of a `RENDER_ENABLE_MODE`, or `None` for the modes without one.
    #[must_use]
    pub const fn of_mode(mode: u32) -> Option<Self> {
        match mode {
            2 => Some(Self::Counted),
            3 => Some(Self::Equal),
            4 => Some(Self::Differ),
            _ => None,
        }
    }

    /// The `RENDER_ENABLE_MODE` with this test.
    #[must_use]
    pub const fn mode(self) -> u32 {
        match self {
            Self::Counted => 2,
            Self::Equal => 3,
            Self::Differ => 4,
        }
    }

    /// How many bytes of the reports the test looks at.
    #[must_use]
    pub const fn byte_len(self) -> usize {
        match self {
            Self::Counted => 8,
            Self::Equal | Self::Differ => RENDER_REPORT_BYTES,
        }
    }

    /// Whether draws paint, given the bytes of the reports.
    #[must_use]
    pub fn paints(self, reports: &[u8; RENDER_REPORT_BYTES]) -> bool {
        let (words, _) = reports.as_chunks::<4>();
        let [a, b, _, _, c, d] = *words else {
            return true;
        };
        match self {
            Self::Counted => a != [0; 4] && b != [0; 4],
            Self::Equal => (a, b) == (c, d),
            Self::Differ => (a, b) != (c, d),
        }
    }
}

/// What the front knows about the condition of `RENDER_ENABLE_MODE` `2..=4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub(crate) enum RenderCondition {
    Known(bool),
    /// `GPUBack` decides when it gets there.
    OnBack,
}

/// Where the mode with the test of a condition stands in for the `0` or `1` that a macro wrote after
/// comparing two reports that only `GPUBack` knows. All of them stand in for the last condition that
/// was sent, until somebody reads the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct StandIns {
    /// In `RENDER_ENABLE_MODE`.
    pub register: bool,
    /// In its shadow.
    pub shadow: bool,
}

impl StandIns {
    pub(crate) const NONE: Self = Self {
        register: false,
        shadow: false,
    };

    pub(crate) const fn any(self) -> bool {
        self.register || self.shadow
    }
}

/// What becomes of a draw or clear.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Painting {
    Skipped,
    Done,
    /// It paints if the last condition sent to `GPUBack` holds.
    OnCondition,
}

#[cfg(test)]
mod tests {
    use super::RenderTest;

    fn reports(words: [u32; 6]) -> [u8; 24] {
        let mut out = [0; 24];
        for (dst, word) in out.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = word.to_le_bytes();
        }
        out
    }

    #[test]
    fn tests_compare_values_and_not_timestamps() {
        for (words, counted, equal) in [
            ([5, 6, 1, 1, 5, 6], true, true),
            ([5, 6, 1, 1, 4, 6], true, false),
            ([5, 6, 1, 1, 5, 7], true, false),
            ([0, 6, 1, 1, 0, 6], false, true),
            ([5, 0, 1, 1, 5, 0], false, true),
        ] {
            let reports = reports(words);
            assert_eq!(RenderTest::Counted.paints(&reports), counted, "{words:?}");
            assert_eq!(RenderTest::Equal.paints(&reports), equal, "{words:?}");
            assert_eq!(RenderTest::Differ.paints(&reports), !equal, "{words:?}");
        }
    }

    #[test]
    fn a_test_and_its_mode_are_the_same_thing() {
        for mode in 0..8 {
            let test = RenderTest::of_mode(mode);
            assert_eq!(test.is_some(), (2..=4).contains(&mode));
            assert_eq!(test.map_or(mode, RenderTest::mode), mode);
        }
    }
}
