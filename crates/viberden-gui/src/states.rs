//! The save states of a game: five places in its folder, and the one that is being written.

use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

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
#[derive(Debug, Default)]
pub(crate) struct GameStates {
    folder: Option<PathBuf>,
    made: [Option<SystemTime>; PLACES],
    last: usize,
    saving: Option<(usize, Receiver<Result<(), String>>)>,
    /// What the player wants to load once the file that is being written is complete.
    next: Option<usize>,
    loading: Option<Loading>,
    progress: Option<StateProgress>,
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
        states.saving = Some((1, saved));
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
