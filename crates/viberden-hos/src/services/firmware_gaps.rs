//! What a title looked for in the console firmware and did not find there.

use std::sync::atomic::{AtomicU32, Ordering};

/// The kinds of firmware content a title asked for and got a stand-in or an error, as bits. One
/// per session, written by the services and read by the frontend, which tells the player.
#[derive(Debug, Default)]
pub struct FirmwareGaps(AtomicU32);

impl FirmwareGaps {
    /// The shared fonts.
    pub const FONTS: u32 = 1;
    /// The models and textures of the Mii faces.
    pub const MII: u32 = 2;
    /// The lists of forbidden words.
    pub const WORDS: u32 = 4;
    /// Any other data archive of the system.
    pub const OTHER: u32 = 8;

    /// Adds `kind` to what was missing. The bits only grow and guard nothing, so a reader may see
    /// them late (`Relaxed`).
    pub fn record(&self, kind: u32) {
        let _ = self.0.fetch_or(kind, Ordering::Relaxed);
    }

    /// Everything missing so far.
    #[must_use]
    pub fn recorded(&self) -> u32 {
        self.0.load(Ordering::Relaxed)
    }

    /// The recorded kinds by name, for the log.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        let recorded = self.recorded();
        [
            (Self::FONTS, "fonts"),
            (Self::MII, "mii"),
            (Self::WORDS, "words"),
            (Self::OTHER, "other"),
        ]
        .into_iter()
        .filter_map(|(kind, name)| (recorded & kind != 0).then_some(name))
        .collect()
    }
}
