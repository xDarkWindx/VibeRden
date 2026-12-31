//! How long and when each game was last played (`<config>/playtime.cfg`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::library::GameEntry;

/// A session is saved this often, so a crash loses little.
const CHECKPOINT: Duration = Duration::from_secs(60);

/// Play record of one game.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Played {
    /// Total seconds.
    pub(crate) seconds: u64,
    /// Unix time of the end of the last session.
    pub(crate) last: u64,
}

/// Play records of every game, and the session in progress.
#[derive(Debug, Default)]
pub(crate) struct PlayTimes {
    path: PathBuf,
    games: BTreeMap<String, Played>,
    session: Option<(String, Instant)>,
}

/// Key a game's record is kept under; a title ID survives moving the file.
pub(crate) fn play_key(game: &GameEntry) -> String {
    game.title_id
        .clone()
        .unwrap_or_else(|| game.path.to_string_lossy().into_owned())
}

impl PlayTimes {
    /// Reads the records; the message says why an existing file could not be used.
    pub(crate) fn load(path: PathBuf) -> (Self, Option<String>) {
        let (games, problem) = match fs::read_to_string(&path) {
            Ok(text) => parse(&text),
            Err(err) if err.kind() == ErrorKind::NotFound => (BTreeMap::new(), None),
            Err(err) => (BTreeMap::new(), Some(err.to_string())),
        };
        let problem = problem.map(|p| format!("tempo de jogo `{}`: {p}", path.display()));
        let this = Self {
            path,
            games,
            session: None,
        };
        (this, problem)
    }

    /// Record of `game`.
    pub(crate) fn get(&self, game: &GameEntry) -> Played {
        self.games.get(&play_key(game)).copied().unwrap_or_default()
    }

    /// Follows the running game: `running` is its key while one runs. Saves when a session ends or
    /// changes, and once a minute.
    pub(crate) fn track(&mut self, running: Option<&str>, now: Instant) -> Result<(), String> {
        let same = match (&self.session, running) {
            (Some((key, _)), Some(run)) => key == run,
            (None, None) => return Ok(()),
            _ => false,
        };
        let due = self
            .session
            .as_ref()
            .is_some_and(|(_, since)| now.saturating_duration_since(*since) >= CHECKPOINT);
        if same && !due {
            return Ok(());
        }
        let ended = self.session.take();
        self.session = running.map(|key| (key.to_owned(), now));
        let Some((key, since)) = ended else {
            return Ok(());
        };
        let played = self.games.entry(key).or_default();
        let elapsed = now.saturating_duration_since(since);
        played.seconds = played.seconds.saturating_add(elapsed.as_secs());
        played.last = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(played.last, |d| d.as_secs());
        self.save()
    }

    fn save(&self) -> Result<(), String> {
        let mut out = String::new();
        for (key, p) in &self.games {
            let _ = writeln!(out, "{}\t{}\t{key}", p.seconds, p.last);
        }
        // Replaced in one step: a cut write must not lose the records of every game.
        let staged = self.path.with_extension("cfg.new");
        let folder = self.path.parent().map_or(Ok(()), fs::create_dir_all);
        folder
            .and_then(|()| fs::write(&staged, out))
            .and_then(|()| fs::rename(&staged, &self.path))
            .map_err(|err| format!("Falha ao salvar `{}`: {err}", self.path.display()))
    }
}

fn parse(text: &str) -> (BTreeMap<String, Played>, Option<String>) {
    let mut games = BTreeMap::new();
    let mut bad = 0usize;
    for line in text.lines() {
        let mut fields = line.splitn(3, '\t');
        let mut number = || fields.next()?.parse::<u64>().ok();
        let numbers = number().zip(number());
        match numbers.zip(fields.next().filter(|k| !k.is_empty())) {
            Some(((seconds, last), key)) => {
                games.insert(key.to_owned(), Played { seconds, last });
            }
            None => bad = bad.saturating_add(1),
        }
    }
    let problem = (bad > 0).then(|| format!("{bad} linha(s) ilegível(is) ignorada(s)"));
    (games, problem)
}

/// How long ago `then` was: `agora`, `há 45 min`, `há 3 h`, `há 2 dias`.
pub(crate) fn ago(then: SystemTime) -> String {
    let minutes = then.elapsed().map_or(0, |since| since.as_secs() / 60);
    match (minutes, minutes / 60, minutes / (24 * 60)) {
        (0, ..) => String::from("agora"),
        (_, 0, _) => format!("há {minutes} min"),
        (_, hours, 0) => format!("há {hours} h"),
        (.., 1) => String::from("há 1 dia"),
        (.., days) => format!("há {days} dias"),
    }
}

/// Play time as the launcher shows it: `45 min`, `3 h`, `3 h 20 min`.
pub(crate) fn format_play_time(seconds: u64) -> Option<String> {
    let (hours, minutes) = (seconds / 3600, seconds % 3600 / 60);
    match (hours, minutes) {
        (0, 0) => (seconds > 0).then(|| String::from("menos de 1 min")),
        (0, m) => Some(format!("{m} min")),
        (h, 0) => Some(format!("{h} h")),
        (h, m) => Some(format!("{h} h {m} min")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moment_is_told_by_its_largest_unit() {
        let text = |minutes: u64| ago(SystemTime::now() - Duration::from_secs(minutes * 60 + 5));
        let told = [0, 45, 60, 23 * 60, 24 * 60, 75 * 60].map(text);
        assert_eq!(
            told,
            [
                "agora",
                "há 45 min",
                "há 1 h",
                "há 23 h",
                "há 1 dia",
                "há 3 dias"
            ]
        );
    }

    #[test]
    fn sessions_add_up_and_survive_a_reload() {
        let dir = std::env::temp_dir().join(format!("viberden-play-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("playtime.cfg");
        let (mut times, problem) = PlayTimes::load(path.clone());
        assert_eq!(problem, None);
        let start = Instant::now();
        let at = |s| start + Duration::from_secs(s);

        times.track(None, start).unwrap();
        times.track(Some("A"), start).unwrap();
        times.track(Some("A"), at(59)).unwrap();
        assert!(!path.exists(), "nothing to save before a minute");
        times.track(Some("A"), at(60)).unwrap();
        assert_eq!(PlayTimes::load(path.clone()).0.games["A"].seconds, 60);
        times.track(Some("B"), at(70)).unwrap();
        times.track(None, at(75)).unwrap();
        times.track(None, at(500)).unwrap();

        let (read, problem) = PlayTimes::load(path.clone());
        assert_eq!(problem, None);
        assert_eq!(read.games, times.games);
        assert_eq!(read.games["A"].seconds, 70);
        assert_eq!(read.games["B"].seconds, 5);
        assert!(read.games["B"].last > 1_700_000_000);

        fs::write(&path, "5\t6\tE:\\a b.nro\nx\t1\tC\n7\t8\t\n").unwrap();
        let (read, problem) = PlayTimes::load(path);
        let only = Played {
            seconds: 5,
            last: 6,
        };
        assert_eq!(read.games, BTreeMap::from([("E:\\a b.nro".into(), only)]));
        assert!(problem.unwrap().contains("2 linha(s)"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn play_time_text() {
        for (seconds, text) in [
            (0, None),
            (59, Some("menos de 1 min")),
            (60, Some("1 min")),
            (3600, Some("1 h")),
            (12_000, Some("3 h 20 min")),
        ] {
            assert_eq!(format_play_time(seconds).as_deref(), text);
        }
    }

    #[test]
    fn an_unreadable_record_file_is_reported() {
        let (times, problem) = PlayTimes::load(std::env::current_dir().unwrap());
        assert!(times.games.is_empty());
        assert!(problem.is_some_and(|p| p.starts_with("tempo de jogo")));
    }
}
