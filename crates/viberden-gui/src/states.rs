//! The save states of a game: the numbered places in its folder, the backup of the state that was
//! overwritten last, and the one that is being written.

use std::cmp::Reverse;
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use eframe::egui;
use viberden_control::wire::{decode_response_line, save_state_request_line};

/// Where a state of a game is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    /// One of those that the player saves into, from 1.
    Number(u8),
    /// What was in the place that was saved into last. It can only be loaded.
    Backup,
}

impl Place {
    fn file_name(self) -> String {
        match self {
            Self::Number(number) => format!("{number}.vrstate"),
            Self::Backup => String::from("backup.vrstate"),
        }
    }

    pub(crate) fn name(self) -> String {
        match self {
            Self::Number(number) => format!("Posição {number}"),
            Self::Backup => String::from("Backup"),
        }
    }
}

/// What the player asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateCommand {
    /// Into the place with this number.
    Save(u8),
    Load(Place),
}

/// How far the game is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GameNow {
    Gone,
    Ending,
    Starting,
    /// It has shown a picture.
    Shown,
}

/// What the emulator does with a state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateWork {
    Nothing,
    Saving,
    Loading,
}

/// How far it is with that, in blocks of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateStep {
    pub(crate) work: StateWork,
    pub(crate) done: u32,
    pub(crate) all: u32,
}

impl StateStep {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a share between 0 and 1, only to be drawn"
    )]
    fn share(self) -> f32 {
        if self.all == 0 {
            return 0.0;
        }
        (f64::from(self.done) / f64::from(self.all)).min(1.0) as f32
    }
}

/// What the player sees of a state on its way.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct StateProgress {
    is_loading: bool,
    /// From 0 to 1.
    pub(crate) share: f32,
}

impl StateProgress {
    pub(crate) const fn name(self) -> &'static str {
        if self.is_loading {
            "Carregando"
        } else {
            "Salvando"
        }
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a share between 0 and 1"
    )]
    pub(crate) fn percent(self) -> u8 {
        (self.share.clamp(0.0, 1.0) * 100.0) as u8
    }

    pub(crate) fn text(self) -> String {
        format!("{} {}%", self.name(), self.percent())
    }
}

/// A game on its way to the first picture from a state.
#[derive(Debug, Clone, Copy)]
struct Loading {
    since: Instant,
    /// Part of the bar until the file is open, and what that usually takes: a game that runs has to
    /// end first and give its memory back.
    opening: (f32, Duration),
    /// When its file was read.
    read: Option<Instant>,
}

/// As far as a bar goes before the work is over.
const ALMOST: f32 = 0.99;
const OPENING: (f32, Duration) = (0.12, Duration::from_secs(1));
const CLOSING_AND_OPENING: (f32, Duration) = (0.4, Duration::from_secs(3));
/// Part of the bar for the file, the only one that is counted.
const READING: f32 = 0.25;
const USUAL_FIRST_PICTURE: Duration = Duration::from_millis(3500);

/// Moves towards 1 without reaching it: most of the way in the `usual` time, slower after that.
fn towards_the_end(time: Duration, usual: Duration) -> f32 {
    1.0 - (-2.0 * time.as_secs_f32() / usual.as_secs_f32()).exp()
}

impl Loading {
    /// Only reading the file is counted. The start of the emulator before that and the first picture
    /// after it are an estimate from the time.
    fn progress(&mut self, step: Option<StateStep>, now: Instant) -> StateProgress {
        let (opened, usual_opening) = self.opening;
        let is_read = |step: StateStep| step.work == StateWork::Nothing || step.share() >= 1.0;
        if self.read.is_none() && step.is_some_and(is_read) {
            self.read = Some(now);
        }
        let share = if let Some(read) = self.read {
            let time = now.saturating_duration_since(read);
            let before = opened + READING;
            before + (1.0 - before) * towards_the_end(time, USUAL_FIRST_PICTURE)
        } else if let Some(step) = step {
            opened + READING * step.share()
        } else {
            opened * towards_the_end(now.saturating_duration_since(self.since), usual_opening)
        };
        StateProgress {
            is_loading: true,
            share: share.min(ALMOST),
        }
    }
}

/// The states of the running game.
#[derive(Debug)]
pub(crate) struct GameStates {
    folder: Option<PathBuf>,
    /// The places that are there, and when the state in each of them was made.
    made: Vec<(Place, Option<SystemTime>)>,
    last: u8,
    saving: Option<Receiver<Result<(), String>>>,
    /// What the player wants to load once the file that is being written is complete.
    next: Option<Place>,
    loading: Option<Loading>,
    progress: Option<StateProgress>,
}

impl Default for GameStates {
    fn default() -> Self {
        Self {
            folder: None,
            made: Vec::new(),
            last: 1,
            saving: None,
            next: None,
            loading: None,
            progress: None,
        }
    }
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
    /// The states of the game `key` below `root`, in places up to the number `places`.
    pub(crate) fn of(root: &Path, key: &str, places: u8) -> Self {
        let mut states = Self {
            folder: Some(root.join(folder_name(key))),
            ..Self::default()
        };
        states.set_places(places);
        let newest = (states.numbered()).max_by_key(|&(number, made)| (made, Reverse(number)));
        states.last = newest.map_or(1, |(number, _)| number);
        states
    }

    /// The player wants places up to the number `places`. What is in the others stays on the disk.
    pub(crate) fn set_places(&mut self, places: u8) {
        if self.numbered().count() == usize::from(places) {
            return;
        }
        let numbered = (1..=places).map(Place::Number);
        self.made = (numbered.chain([Place::Backup]))
            .map(|place| (place, None))
            .collect();
        self.last = self.last.min(places);
        self.look();
    }

    /// Reads from disk which places are taken.
    fn look(&mut self) {
        let Some(folder) = &self.folder else {
            return;
        };
        for (place, made) in &mut self.made {
            let file = fs::metadata(folder.join(place.file_name()));
            *made = file.and_then(|file| file.modified()).ok();
        }
    }

    fn path(&self, place: Place) -> Option<PathBuf> {
        Some(self.folder.as_ref()?.join(place.file_name()))
    }

    /// All places, and when the state in each of them was made.
    pub(crate) fn places(&self) -> impl Iterator<Item = (Place, Option<SystemTime>)> + '_ {
        self.made.iter().copied()
    }

    fn numbered(&self) -> impl Iterator<Item = (u8, Option<SystemTime>)> + '_ {
        self.places().filter_map(|(place, made)| match place {
            Place::Number(number) => Some((number, made)),
            Place::Backup => None,
        })
    }

    /// When the newest state was made.
    pub(crate) fn newest(&self) -> Option<SystemTime> {
        self.numbered().filter_map(|(_, made)| made).max()
    }

    /// The number of the place that the keys use: the one used last.
    pub(crate) const fn last(&self) -> u8 {
        self.last
    }

    pub(crate) const fn is_saving(&self) -> bool {
        self.saving.is_some()
    }

    /// A game starts from a state, once the one that `is_running` has ended.
    pub(crate) fn starts_from_one(&mut self, is_running: bool) {
        self.loading = Some(Loading {
            since: Instant::now(),
            opening: if is_running {
                CLOSING_AND_OPENING
            } else {
                OPENING
            },
            read: None,
        });
    }

    /// Takes in what the emulator tells: `step`, and how far the `game` is.
    pub(crate) fn follow(&mut self, step: Option<StateStep>, game: GameNow, now: Instant) {
        if matches!(game, GameNow::Gone | GameNow::Shown) {
            self.loading = None;
        }
        self.progress = if let Some(loading) = &mut self.loading {
            // The game that ends has nothing to say about the next one.
            Some(loading.progress(step.filter(|_| game == GameNow::Starting), now))
        } else {
            let saving =
                step.filter(|step| game != GameNow::Gone && step.work == StateWork::Saving);
            (saving.is_some() || self.is_saving()).then(|| StateProgress {
                is_loading: false,
                // The last block is written some time before the disk has all of them.
                share: saving.map_or(0.0, StateStep::share).min(ALMOST),
            })
        };
    }

    /// The state that is being written or read now.
    pub(crate) const fn progress(&self) -> Option<StateProgress> {
        self.progress
    }

    /// The file to load from `place`, if there is one.
    pub(crate) fn load(&mut self, place: Place) -> Option<PathBuf> {
        let path = self.path(place).filter(|path| path.is_file())?;
        if let Place::Number(number) = place {
            self.last = number;
        }
        Some(path)
    }

    /// Whether `place` can be loaded now. While a state is being written that waits for its end:
    /// the game goes on before the file is complete, and what is there until then is the old one.
    pub(crate) fn can_load_now(&mut self, place: Place) -> bool {
        self.next = self.is_saving().then_some(place);
        !self.is_saving()
    }

    /// The place that waited for the end of a save, once.
    pub(crate) fn take_next(&mut self) -> Option<Place> {
        if self.is_saving() {
            return None;
        }
        self.next.take()
    }

    /// Asks the emulator behind `pipe` to write its session into the place `number`. What is there
    /// becomes the backup.
    pub(crate) fn save(&mut self, number: u8, pipe: String, ctx: &egui::Context) {
        let files = (self.path(Place::Number(number))).zip(self.path(Place::Backup));
        let Some((path, backup)) = files.filter(|_| !self.is_saving()) else {
            return;
        };
        let (answer, saved) = mpsc::channel();
        let ctx = ctx.clone();
        thread::spawn(move || {
            let _ = answer.send(ask_to_save(&pipe, &path, &backup));
            ctx.request_repaint();
        });
        (self.last, self.saving) = (number, Some(saved));
    }

    /// What came of the state that was being written, once.
    pub(crate) fn poll(&mut self) -> Option<Result<(), String>> {
        let outcome = match self.saving.as_ref()?.try_recv() {
            Ok(outcome) => outcome,
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err(String::from("no answer")),
        };
        self.saving = None;
        self.look();
        Some(outcome)
    }
}

/// Writes the request into the control pipe and waits for the answer, which takes seconds.
fn ask_to_save(pipe: &str, path: &Path, backup: &Path) -> Result<(), String> {
    let (path, backup) = (path.to_str())
        .zip(backup.to_str())
        .ok_or("the folder has a name that is not text")?;
    let mut stream = (OpenOptions::new().read(true).write(true))
        .open(pipe)
        .map_err(|err| err.to_string())?;
    let request = save_state_request_line(1, path, Some(backup)) + "\n";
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
        let mut states = GameStates::of(&root, "0400486024DEC000", 3);
        let taken = |states: &GameStates| -> Vec<(Place, bool)> {
            (states.places().map(|(place, made)| (place, made.is_some()))).collect()
        };
        let [one, two, three] = [1, 2, 3].map(Place::Number);
        let only_three = [(one, false), (two, false), (three, true)];
        assert_eq!(taken(&states), [&only_three[..], &[(Place::Backup, false)]].concat());
        // The keys go on with the newest one.
        assert_eq!(states.last(), 3);
        assert!(states.newest().is_some());
        assert_eq!(GameStates::default().newest(), None);
        assert_eq!(states.load(one), None);
        assert_eq!(states.load(three), Some(folder.join("3.vrstate")));

        // With fewer places the keys take the last one, and the state comes back with the place.
        states.set_places(2);
        assert_eq!((states.last(), states.newest()), (2, None));
        states.set_places(3);
        assert!(taken(&states).contains(&(three, true)));

        // The backup is loaded, but the keys do not go on with it.
        fs::rename(folder.join("3.vrstate"), folder.join("backup.vrstate")).unwrap();
        let mut states = GameStates::of(&root, "0400486024DEC000", 3);
        assert_eq!((states.last(), states.newest()), (1, None));
        assert_eq!(taken(&states).last(), Some(&(Place::Backup, true)));
        assert_eq!(states.load(Place::Backup), Some(folder.join("backup.vrstate")));
        assert_eq!(states.last(), 1);
        fs::remove_dir_all(&root).unwrap();
        assert_eq!(states.load(Place::Backup), None, "the file is gone");
    }

    #[test]
    fn a_game_without_an_id_gets_a_folder_from_its_path() {
        assert_eq!(folder_name("0400486024DEC000"), "0400486024DEC000");
        assert_eq!(folder_name(r"D:\jogos\a.nro"), "D__jogos_a_nro");
        let long = folder_name(&format!("{}fim", "x".repeat(200)));
        assert_eq!((long.len(), long.ends_with("fim")), (80, true));
    }

    #[test]
    fn the_bar_goes_forward_until_the_first_picture() {
        let step = |work, done| Some(StateStep { work, done, all: 8 });
        let mut states = GameStates::default();
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        states.follow(None, GameNow::Shown, start);
        assert_eq!(states.progress(), None);

        states.starts_from_one(true);
        let mut last = -1.0;
        // The game before this one was loaded too, and ends.
        for ms in [100, 900] {
            states.follow(step(StateWork::Nothing, 0), GameNow::Ending, at(ms));
            let share = states.progress().unwrap().share;
            assert!(share > last && share < 0.4, "{ms} ms");
            last = share;
        }
        for (step, ms) in [
            (None, 950),
            (step(StateWork::Loading, 1), 1000),
            (step(StateWork::Loading, 7), 1500),
            (step(StateWork::Nothing, 0), 1600),
            (step(StateWork::Nothing, 0), 3000),
            (step(StateWork::Nothing, 0), 60_000),
        ] {
            states.follow(step, GameNow::Starting, at(ms));
            let progress = states.progress().unwrap();
            assert_eq!(progress.name(), "Carregando");
            assert!(progress.share > last && progress.percent() < 100, "{ms} ms");
            last = progress.share;
        }
        states.follow(step(StateWork::Nothing, 0), GameNow::Shown, at(60_100));
        assert_eq!(states.progress(), None);

        // A game that ends before its first picture leaves no bar behind.
        states.starts_from_one(false);
        states.follow(None, GameNow::Gone, at(61_000));
        assert_eq!(states.progress(), None);
    }

    #[test]
    fn the_bar_shows_the_blocks_that_are_written() {
        let step = |done| {
            Some(StateStep {
                work: StateWork::Saving,
                done,
                all: 8,
            })
        };
        let mut states = GameStates::default();
        let now = Instant::now();
        let (_answer, saved) = mpsc::channel();
        states.saving = Some(saved);
        let mut shown = |step| {
            states.follow(step, GameNow::Shown, now);
            states.progress().map(StateProgress::text)
        };
        assert_eq!(shown(None).as_deref(), Some("Salvando 0%"));
        assert_eq!(shown(step(2)).as_deref(), Some("Salvando 25%"));
        assert_eq!(shown(step(8)).as_deref(), Some("Salvando 99%"));
        states.saving = None;
        let over = StateStep {
            work: StateWork::Nothing,
            done: 0,
            all: 0,
        };
        states.follow(Some(over), GameNow::Shown, now);
        assert_eq!(states.progress(), None);
    }

    #[test]
    fn loading_waits_for_the_file_that_is_being_written() {
        let mut states = GameStates::default();
        assert!(states.can_load_now(Place::Number(2)));
        assert_eq!(states.take_next(), None);
        let (answer, saved) = mpsc::channel();
        states.saving = Some(saved);
        assert!(!states.can_load_now(Place::Backup));
        assert_eq!(states.take_next(), None);
        answer.send(Ok(())).unwrap();
        assert_eq!(states.poll(), Some(Ok(())));
        assert_eq!(states.take_next(), Some(Place::Backup));
        assert_eq!(states.take_next(), None);
    }
}
