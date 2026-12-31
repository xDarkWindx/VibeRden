//! How the state of a session goes into a save state and comes back (`docs/architecture.md` §9.2).
//!
//! Pure Layer 1. A type derives [`SaveState`] and is written field by field. Three things make it
//! hold for a whole session:
//!
//! - **Shared parts stay shared.** Services hold the same `Arc`. The first one that is written takes
//!   the contents along, the others only its number. [`SaveState::restore`] on an `Arc` that is
//!   there already fills that one, so whoever else holds it (a GPU thread, the window) sees the
//!   restored contents.
//! - **What belongs to the running program is not in the file.** A sink or a backend comes from what
//!   the reader was given ([`StateReader::give`]).
//! - **A file of another build is refused only where it matters.** The file has the layout of every
//!   type in it ([`StateWriter::note_type`]), and a type that changed since is named in the error.

#![forbid(unsafe_code)]

pub mod file;
mod impls;
mod stream;

pub use stream::{StateReader, StateWriter};
pub use viberden_state_derive::SaveState;

use std::error::Error;
use std::fmt;

/// Why a state could not be written or read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StateError {
    /// The data ends before the value does.
    Truncated,
    /// More elements than the rest of the data can hold.
    TooLong(u64),
    /// A number that no variant of the enum has.
    Variant {
        /// Name of the enum.
        of: &'static str,
        /// The number in the file.
        variant: u32,
    },
    /// A value that the type does not take, such as text that is not UTF-8.
    Value(&'static str),
    /// The type has another layout in this build.
    LayoutChanged(String),
    /// Two types share this name, or one has two layouts.
    AmbiguousType(&'static str),
    /// Nothing was given to the reader for what belongs to the running program.
    MissingHost(&'static str),
    /// A shared part that the file names before its contents, or as another type.
    Shared(u32),
    /// Something that is open right now and has no way into a file yet.
    Unsupported(String),
    /// Something outside of the file is not as it was.
    Changed(String),
}

impl fmt::Display for StateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Truncated => f.write_str("the save state ends too early"),
            Self::TooLong(len) => write!(f, "a list in the save state claims {len} elements"),
            Self::Variant { of, variant } => write!(f, "{of} has no variant {variant}"),
            Self::Value(what) => write!(f, "bad value in the save state: {what}"),
            Self::LayoutChanged(name) => {
                write!(
                    f,
                    "the save state is of another version: {name} changed since"
                )
            }
            Self::AmbiguousType(name) => write!(f, "two layouts are called {name}"),
            Self::MissingHost(what) => write!(f, "nothing in this session stands for {what}"),
            Self::Shared(id) => write!(f, "shared part {id} is not what the save state says"),
            Self::Unsupported(what) => write!(f, "{what} cannot be saved yet"),
            Self::Changed(what) => write!(f, "the save state does not fit any more: {what}"),
        }
    }
}

impl Error for StateError {}

/// A value that goes into a save state.
pub trait SaveState {
    /// Writes the value.
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError>;

    /// Reads a new value.
    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError>
    where
        Self: Sized;

    /// Reads into a value that is there already, which keeps what is not in the file.
    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError>
    where
        Self: Sized,
    {
        *self = Self::load(r)?;
        Ok(())
    }
}

/// A value behind an `Arc`, that changes through `&self`.
pub trait SaveShared {
    /// Writes the contents.
    fn save_shared(&self, w: &mut StateWriter) -> Result<(), StateError>;

    /// Fills the value with the contents in the file.
    fn restore_shared(&self, r: &mut StateReader<'_>) -> Result<(), StateError>;

    /// Reads a new value.
    fn load_shared(r: &mut StateReader<'_>) -> Result<Self, StateError>
    where
        Self: Sized;
}

/// Identifies the layout that `text` spells out (FNV-1a).
#[must_use]
pub const fn layout_hash(text: &str) -> u64 {
    let bytes = text.as_bytes();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    let mut rest = bytes;
    while let [first, tail @ ..] = rest {
        hash = (hash ^ (*first as u64)).wrapping_mul(0x0000_0100_0000_01b3);
        rest = tail;
    }
    hash
}
