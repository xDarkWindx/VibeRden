//! Programs of one application that start one another (`IApplicationFunctions::ExecuteProgram`).
//!
//! A collection keeps its games as programs of one title, numbered from zero, and starts at a menu
//! that is one more of them. Choosing a game ends the menu and starts the game's program, which finds
//! the launch parameters that the menu left. Each program is a session of its own.

use std::sync::{Arc, Mutex};

/// Where an application starts, and what the program before left there.
#[derive(Debug, Clone, Default, PartialEq, Eq, viberden_state::SaveState)]
pub struct ProgramStart {
    /// Number of the program inside its application.
    pub index: u8,
    /// Number of the program that asked for this one.
    pub previous: Option<u8>,
    /// Launch parameters left for it (`UnpopToUserChannel`), the last one on top.
    pub user_channel: Vec<Vec<u8>>,
}

/// The program a session runs and the one that is to follow it.
#[derive(Debug, Clone, Default, viberden_state::SaveState)]
pub struct ProgramSwitch {
    /// The one that runs.
    pub start: ProgramStart,
    /// Set by the program before it asks the session to stop.
    next: Arc<Mutex<Option<ProgramStart>>>,
}

impl ProgramSwitch {
    /// A session that runs `start`.
    #[must_use]
    pub fn new(start: ProgramStart) -> Self {
        Self {
            start,
            next: Arc::default(),
        }
    }

    /// Notes the program to go on with. The parameters go to it.
    pub(super) fn request(&self, index: u8, user_channel: Vec<Vec<u8>>) {
        if let Ok(mut next) = self.next.lock() {
            *next = Some(ProgramStart {
                index,
                previous: Some(self.start.index),
                user_channel,
            });
        }
    }

    /// The program to go on with, if the one of this session asked for it.
    #[must_use]
    pub fn take_next(&self) -> Option<ProgramStart> {
        self.next.lock().ok()?.take()
    }
}
