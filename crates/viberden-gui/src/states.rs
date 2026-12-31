//! The save states of a game: five places in its folder, and the one that is being written.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::SystemTime;

use eframe::egui;
use viberden_control::wire::{decode_response_line, save_state_request_line};

/// Places for each game.
pub(crate) const PLACES: usize = 5;

/// What the player asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateCommand {
    Save(usize),
    Load(usize),
}

/// The states of the running game.
#[derive(Debug, Default)]
pub(crate) struct GameStates {
    folder: Option<PathBuf>,
    made: [Option<SystemTime>; PLACES],
    last: usize,
    saving: Option<(usize, Receiver<Result<(), String>>)>,
    /// What the player wants to load once the file that is being written is complete.
    next: Option<usize>,
}

/// The folder name of a game: what is left of `key` when a path cannot hold all of it.
fn folder_name(key: &str) -> String {
    let name: String = key
        .chars()
        .map(|c| if c.is_alphanumeric() { c } else { '_' })
        .collect();
    let skip = name.chars().count().saturating_sub(80);
    name.chars().skip(skip).collect()
}

impl GameStates {
    /// The states of the game `key` below `root`.
    pub(crate) fn of(root: &Path, key: &str) -> Self {
        let mut states = Self {
            folder: Some(root.join(folder_name(key))),
            ..Self::default()
        };
        states.look();
        let newest = (0..PLACES).max_by_key(|&place| states.made(place));
        states.last = newest.unwrap_or_default();
        states
    }

    /// Reads from disk which places are taken.
    fn look(&mut self) {
        for place in 0..PLACES {
            let made = (self.path(place)).and_then(|path| fs::metadata(path).ok()?.modified().ok());
            if let Some(slot) = self.made.get_mut(place) {
                *slot = made;
            }
        }
    }

    fn path(&self, place: usize) -> Option<PathBuf> {
        let folder = self.folder.as_ref()?;
        Some(folder.join(format!("{}.vrstate", place.saturating_add(1))))
    }

    /// When the state in `place` was made.
    pub(crate) fn made(&self, place: usize) -> Option<SystemTime> {
        self.made.get(place).copied().flatten()
    }

    /// When the newest state was made.
    pub(crate) fn newest(&self) -> Option<SystemTime> {
        self.made.iter().copied().flatten().max()
    }

    /// The place that the keys use: the one used last.
    pub(crate) const fn last(&self) -> usize {
        self.last
    }

    pub(crate) const fn is_saving(&self) -> bool {
        self.saving.is_some()
    }

    /// The file to load from `place`, if there is one.
    pub(crate) fn load(&mut self, place: usize) -> Option<PathBuf> {
        let path = self.path(place).filter(|path| path.is_file())?;
        self.last = place;
        Some(path)
    }

    /// Whether `place` can be loaded now. While a state is being written that waits for its end:
    /// the game goes on before the file is complete, and what is there until then is the old one.
    pub(crate) fn can_load_now(&mut self, place: usize) -> bool {
        self.next = self.is_saving().then_some(place);
        !self.is_saving()
    }

    /// The place that waited for the end of a save, once.
    pub(crate) fn take_next(&mut self) -> Option<usize> {
        if self.is_saving() {
            return None;
        }
        self.next.take()
    }

    /// Asks the emulator behind `pipe` to write its session into `place`.
    pub(crate) fn save(&mut self, place: usize, pipe: String, ctx: &egui::Context) {
        let Some(path) = self.path(place).filter(|_| !self.is_saving()) else {
            return;
        };
        let (answer, saved) = mpsc::channel();
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = answer.send(ask_to_save(&pipe, &path));
            ctx.request_repaint();
        });
        (self.last, self.saving) = (place, Some((place, saved)));
    }

    /// What came of the state that was being written, once.
    pub(crate) fn poll(&mut self) -> Option<Result<usize, String>> {
        let (place, saved) = self.saving.as_ref()?;
        let outcome = match saved.try_recv() {
            Ok(outcome) => outcome.map(|()| *place),
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err(String::from("no answer")),
        };
        self.saving = None;
        self.look();
        Some(outcome)
    }
}

/// Writes the request into the control pipe and waits for the answer, which takes seconds.
fn ask_to_save(pipe: &str, path: &Path) -> Result<(), String> {
    let path = path
        .to_str()
        .ok_or("the folder has a name that is not text")?;
    let mut stream = (OpenOptions::new().read(true).write(true))
        .open(pipe)
        .map_err(|err| err.to_string())?;
    let request = save_state_request_line(1, path) + "\n";
    (stream.write_all(request.as_bytes()))
        .and_then(|()| stream.flush())
        .map_err(|err| err.to_string())?;
    let mut answer = String::new();
    (BufReader::new(stream).read_line(&mut answer)).map_err(|err| err.to_string())?;
    decode_response_line(answer.trim()).map_err(|_| String::from("no answer"))?
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_is_taken_when_its_file_is_there() {
        let root = std::env::temp_dir().join(format!("viberden-states-{}", std::process::id()));
        let folder = root.join("0400486024DEC000");
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("3.vrstate"), b"state").unwrap();
        let mut states = GameStates::of(&root, "0400486024DEC000");
        let taken: Vec<bool> = (0..PLACES).map(|p| states.made(p).is_some()).collect();
        // The keys go on with the newest one.
        let (last, newest) = (states.last(), states.newest());
        let (empty, there) = (states.load(0), states.load(2));
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(taken, [false, false, true, false, false]);
        assert!(newest.is_some());
        assert_eq!(newest, states.made(2));
        assert_eq!(GameStates::default().newest(), None);
        assert_eq!(last, 2);
        assert_eq!((empty, there), (None, Some(folder.join("3.vrstate"))));
        assert_eq!(states.load(2), None, "the file is gone");
    }

    #[test]
    fn a_game_without_an_id_gets_a_folder_from_its_path() {
        assert_eq!(folder_name("0400486024DEC000"), "0400486024DEC000");
        assert_eq!(folder_name(r"D:\jogos\a.nro"), "D__jogos_a_nro");
        let long = folder_name(&format!("{}fim", "x".repeat(200)));
        assert_eq!((long.len(), long.ends_with("fim")), (80, true));
    }

    #[test]
    fn loading_waits_for_the_file_that_is_being_written() {
        let mut states = GameStates::default();
        assert!(states.can_load_now(2));
        assert_eq!(states.take_next(), None);
        let (answer, saved) = mpsc::channel();
        states.saving = Some((1, saved));
        assert!(!states.can_load_now(1));
        assert_eq!(states.take_next(), None);
        answer.send(Ok(())).unwrap();
        assert_eq!(states.poll(), Some(Ok(1)));
        assert_eq!(states.take_next(), Some(1));
        assert_eq!(states.take_next(), None);
    }
}
