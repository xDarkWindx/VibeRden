//! Save states: a session on its way into a file, and a fresh session that takes one over
//! (`docs/architecture.md` §9.2).
//!
//! Saving runs inside a cut ([`viberden_hos::cut`]), while no core is in the guest. First the GPU
//! finishes and everything that it wrote comes back to memory, then the process is written, then the
//! memory. What the GPU keeps for itself (images, pipelines) is not in the file: it is made from the
//! memory again, like at the first draw of a game.
//!
//! The game goes on as soon as the memory is packed: a thread of its own brings that to the disk.
//!
//! Loading starts the same game as usual and replaces the process before its first instruction.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime};

use viberden_hos::cut::{CutDesk, GuestCut, StateTarget};
use viberden_hos::known_code::KnownCode;
use viberden_hos::services::nvdrv::{NvDrvState, restore_gpu_channels, save_gpu_channels};
use viberden_hos::services::program_switch::ProgramStart;
use viberden_host_mem::probe_host_system_info;
use viberden_state::file::{
    BLOCK_BYTES, Block, BlockKind, FileError, StateFile, StateFileWriter, StateInfo,
};
use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::{ByteLen, GuestPAddr};

use crate::run::CliHostMemory;

/// How often the GPU may write something new while its memory comes back.
const LAND_ROUNDS: usize = 8;

/// Threads that pack memory. No core of the guest runs meanwhile.
const PACKERS: usize = 8;

/// How often the window hears how far a state is.
const TELL_EVERY: Duration = Duration::from_millis(50);

/// What is being done with a state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StateWork {
    Nothing,
    Saving,
    Loading,
}

/// How far that is, in blocks of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StateStep {
    pub(crate) work: StateWork,
    pub(crate) done: u32,
    pub(crate) all: u32,
}

/// Brings a step to the window.
pub(crate) type TellWindow = Arc<dyn Fn(StateStep) + Send + Sync>;

/// Blocks that are done, counted by the threads that do them. Only shown, so an old value does no
/// harm.
#[derive(Debug, Default)]
struct BlockCount {
    done: AtomicU32,
    all: AtomicU32,
    is_over: AtomicBool,
}

impl BlockCount {
    fn expect(&self, blocks: usize) {
        let blocks = u32::try_from(blocks).unwrap_or(u32::MAX);
        self.all.store(blocks, Ordering::Relaxed);
    }

    fn one_more(&self) {
        self.done.fetch_add(1, Ordering::Relaxed);
    }
}

/// Tells the window how far a state is until this is dropped. Whoever works on the state only counts:
/// the game stands still meanwhile, and nothing else would send anything.
struct Teller(Arc<BlockCount>);

impl Teller {
    fn new(work: StateWork, tell: Option<TellWindow>) -> Self {
        let count = Arc::new(BlockCount::default());
        if let Some(tell) = tell {
            let count = Arc::clone(&count);
            let told = thread::Builder::new()
                .name(String::from("viberden-state-progress"))
                .spawn(move || {
                    while !count.is_over.load(Ordering::Acquire) {
                        tell(StateStep {
                            work,
                            done: count.done.load(Ordering::Relaxed),
                            all: count.all.load(Ordering::Relaxed),
                        });
                        thread::sleep(TELL_EVERY);
                    }
                    tell(StateStep {
                        work: StateWork::Nothing,
                        done: 0,
                        all: 0,
                    });
                });
            // The state matters more than the bar.
            if let Err(err) = told {
                eprintln!("[SaveState] no progress for the window: {err}");
            }
        }
        Self(count)
    }
}

impl Drop for Teller {
    fn drop(&mut self) {
        self.0.is_over.store(true, Ordering::Release);
    }
}

/// Where a state goes.
#[derive(Debug, Clone)]
pub(crate) struct StatePlace {
    pub(crate) path: PathBuf,
    /// Where the state goes that is at `path` until then, if it is to be kept.
    pub(crate) backup: Option<PathBuf>,
}

impl StatePlace {
    /// Takes in the complete file `written`.
    fn take(&self, written: &Path) -> std::io::Result<()> {
        if let Some(backup) = self.backup.as_ref().filter(|_| self.path.exists()) {
            fs::rename(&self.path, backup)?;
        }
        fs::rename(written, &self.path)
    }
}

/// What was written, for the log.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SavedState {
    pub(crate) file_bytes: u64,
    pub(crate) memory_bytes: u64,
    pub(crate) state_bytes: usize,
    /// Of all cores together.
    pub(crate) code_blocks: usize,
    pub(crate) land_ms: u128,
    /// How long the game stood still.
    pub(crate) still_ms: u128,
    pub(crate) total_ms: u128,
}

/// What the thread that writes the file gets.
#[derive(Debug)]
enum Packed {
    Memory(Block),
    /// The memory is complete and the game goes on. Without this the file is not finished.
    All {
        still_ms: u128,
    },
}

impl std::fmt::Display for SavedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "file_mib={} memory_mib={} state_kib={} code_blocks={} land_ms={} still_ms={} total_ms={}",
            self.file_bytes >> 20,
            self.memory_bytes >> 20,
            self.state_bytes >> 10,
            self.code_blocks,
            self.land_ms,
            self.still_ms,
            self.total_ms
        )
    }
}

/// The running session, as far as a save state needs it.
#[derive(Clone)]
pub(crate) struct StateSession {
    host: Arc<CliHostMemory>,
    nvdrv: Arc<Mutex<NvDrvState>>,
    info: StateInfo,
    code: Arc<KnownCode>,
    cuts: Arc<CutDesk>,
    /// The window, if there is one that shows how far a state is.
    tell: Option<TellWindow>,
}

impl std::fmt::Debug for StateSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StateSession")
            .field("title", &self.info.title)
            .finish_non_exhaustive()
    }
}

impl StateSession {
    pub(crate) fn new(
        host: Arc<CliHostMemory>,
        nvdrv: Arc<Mutex<NvDrvState>>,
        info: StateInfo,
        code: Arc<KnownCode>,
        tell: Option<TellWindow>,
    ) -> Self {
        Self {
            host,
            nvdrv,
            info,
            code,
            cuts: Arc::default(),
            tell,
        }
    }

    /// Where the machine looks for what this session asks of it.
    pub(crate) fn cuts(&self) -> Arc<CutDesk> {
        Arc::clone(&self.cuts)
    }

    /// Asks for a save state in `place`. The answer comes when the file is complete, and the game goes
    /// on some time before that. The thread that writes the file is left in `writer`.
    fn request(
        &self,
        place: StatePlace,
        answer: SyncSender<Result<SavedState, String>>,
        writer: Arc<Mutex<Option<JoinHandle<()>>>>,
    ) -> Result<(), String> {
        let session = self.clone();
        self.cuts
            .ask(Box::new(move |cut| {
                let begun = (cut.map_err(FileError::from))
                    .and_then(|cut| session.write(cut, place, answer.clone()));
                match begun {
                    Ok(thread) => *lock(&writer) = Some(thread),
                    Err(err) => {
                        let _ = answer.send(Err(err.to_string()));
                    }
                }
            }))
            .map_err(|_| String::from(ANOTHER))
    }

    /// Finishes what the GPU has to do and brings what it wrote back to memory.
    fn land(&self) -> Result<(), FileError> {
        for _ in 0..LAND_ROUNDS {
            let left = (self.host.lander())
                .land_everything(&self.host)
                .map_err(|err| StateError::Unsupported(format!("memory of the GPU ({err})")))?;
            if !left {
                return Ok(());
            }
        }
        Err(StateError::Unsupported("a GPU that does not come to rest".to_owned()).into())
    }

    /// Packs the session while it stands still. What has to be written goes to the returned thread,
    /// which gives the answer. An error is for the caller to answer.
    fn write(
        &self,
        cut: &mut dyn GuestCut,
        place: StatePlace,
        answer: SyncSender<Result<SavedState, String>>,
    ) -> Result<JoinHandle<()>, FileError> {
        let started = Instant::now();
        let teller = Teller::new(StateWork::Saving, self.tell.clone());
        let gpu = save_gpu_channels(&self.nvdrv)?;
        self.land()?;
        // What the GPU finished until here is news for the threads that wait for it.
        cut.settle();
        self.land()?;
        let land_ms = started.elapsed().as_millis();
        let mut w = StateWriter::new();
        cut.save(&mut w)?;
        gpu.save(&mut w)?;
        let state = w.finish();
        let in_use = cut.physical_in_use();
        let info = StateInfo {
            saved_at: SystemTime::UNIX_EPOCH
                .elapsed()
                .map_or(0, |since| since.as_secs()),
            ..self.info.clone()
        };
        let memory_bytes = in_use.iter().map(|(_, len)| len.get()).sum();
        let state_bytes = state.len();
        let pieces = pieces(&in_use);
        teller.0.expect(pieces.len());
        let known_code = Arc::clone(&self.code);

        // With little memory to spare the game stands still until the disk took most of it.
        let spare = probe_host_system_info().ram_avail_bytes / 2;
        let room = usize::try_from(spare).unwrap_or(usize::MAX) / BLOCK_BYTES;
        let (tx, packed) = sync_channel(room.clamp(PACKERS * 4, 1 << 16));
        let writer = thread::Builder::new()
            .name(String::from("viberden-state-file"))
            .spawn(move || {
                let written = write_file(&place, &info, &state, &packed, &teller.0, |goes_on| {
                    known_code.runs(goes_on.checked_add(WATCHED).unwrap_or(goes_on))
                });
                // Whoever still packs learns from this that there is no use in it.
                drop(packed);
                let saved = written.map(|(file_bytes, code_blocks, still_ms)| SavedState {
                    file_bytes,
                    memory_bytes,
                    state_bytes,
                    code_blocks,
                    land_ms,
                    still_ms,
                    total_ms: started.elapsed().as_millis(),
                });
                let _ = answer.send(saved.map_err(|err| err.to_string()));
                drop(teller);
            })?;
        pack_memory(&self.host, &pieces, &tx);
        let still_ms = started.elapsed().as_millis();
        let _ = tx.send(Ok(Packed::All { still_ms }));
        Ok(writer)
    }
}

/// How long the game is watched after it goes on: what it runs in that time is what it runs first
/// when it goes on from the file.
const WATCHED: Duration = Duration::from_secs(2);

const ANOTHER: &str = "another save state is being made";

/// Writes the file from what comes in `packed` and returns its length, how many blocks of code
/// `code_since` the game went on it brings, and how long the game stood still. The state that is there stays until the new one is complete.
fn write_file(
    place: &StatePlace,
    info: &StateInfo,
    state: &[u8],
    packed: &Receiver<Result<Packed, FileError>>,
    count: &BlockCount,
    code_since: impl FnOnce(Instant) -> Vec<Vec<u64>>,
) -> Result<(u64, usize, u128), FileError> {
    if let Some(folder) = place.path.parent() {
        fs::create_dir_all(folder)?;
    }
    let unfinished = place.path.with_extension("part");
    let write = || -> Result<(u64, usize, u128), FileError> {
        let out = BufWriter::with_capacity(BLOCK_BYTES, File::create(&unfinished)?);
        let mut file = StateFileWriter::new(out, info)?;
        file.put_state(state)?;
        let mut stood_still = None;
        for part in packed {
            match part? {
                Packed::Memory(block) => {
                    file.put(&block)?;
                    count.one_more();
                }
                Packed::All { still_ms } => stood_still = Some((still_ms, Instant::now())),
            }
        }
        let (still_ms, goes_on) = stood_still.ok_or(FileError::Damaged("the memory is not complete"))?;
        let mut code = StateWriter::new();
        let runs = code_since(goes_on);
        runs.save(&mut code)?;
        file.put_code(&code.finish())?;
        let file = (file.finish()?.into_inner()).map_err(|err| FileError::Io(err.into()))?;
        file.sync_all()?;
        let file_bytes = file.metadata()?.len();
        drop(file);
        place.take(&unfinished)?;
        Ok((file_bytes, runs.iter().map(Vec::len).sum(), still_ms))
    };
    let written = write();
    if written.is_err() {
        let _ = fs::remove_file(&unfinished);
    }
    written
}

/// What a run has to do with save states.
#[derive(Debug, Default)]
pub(crate) struct SaveStates {
    to_load: Mutex<Option<StateToLoad>>,
    running: Mutex<Option<StateSession>>,
    /// Writes the last save state, or did.
    writer: Arc<Mutex<Option<JoinHandle<()>>>>,
}

/// Takes the session away from [`SaveStates`] when it ends.
#[derive(Debug)]
pub(crate) struct OpenForStates<'a>(&'a SaveStates);

impl Drop for OpenForStates<'_> {
    fn drop(&mut self) {
        *lock(&self.0.running) = None;
        // The program may end after this, and the file is not complete yet.
        let writer = lock(&self.0.writer).take();
        if let Some(writer) = writer {
            let _ = writer.join();
        }
    }
}

fn lock<T>(part: &Mutex<T>) -> MutexGuard<'_, T> {
    part.lock().unwrap_or_else(PoisonError::into_inner)
}

impl SaveStates {
    /// The next session goes on from the state in `path`.
    pub(crate) fn load_first(&self, path: &Path) -> Result<(), String> {
        *lock(&self.to_load) = Some(StateToLoad::open(path)?);
        Ok(())
    }

    pub(crate) fn has_one_to_load(&self) -> bool {
        lock(&self.to_load).is_some()
    }

    /// Fills `session`, which has not run yet, if there is a state for it. Returns a line for the
    /// log.
    pub(crate) fn restore(
        &self,
        session: &StateSession,
        machine: &mut dyn StateTarget,
    ) -> Result<Option<String>, String> {
        let Some(state) = lock(&self.to_load).take() else {
            return Ok(None);
        };
        let started = Instant::now();
        let (build, saved_at) = (state.file.info.build.clone(), state.file.info.saved_at);
        let loaded =
            (state.restore(session, machine)).map_err(|err| format!("save state: {err}"))?;
        let lost = if loaded.lost.is_empty() {
            String::from("none")
        } else {
            let lost = (loaded.lost.iter()).map(|(name, bytes)| format!("{name}:{bytes}"));
            lost.collect::<Vec<_>>().join(",")
        };
        Ok(Some(format!(
            "  [SaveState] loaded: ms={} process_ms={} memory_ms={} check_ms={} code_blocks={} not_the_same={lost} saved_at_unix={saved_at} made_by={build}",
            started.elapsed().as_millis(),
            loaded.process_ms,
            loaded.memory_ms,
            loaded.check_ms,
            loaded.code_blocks,
        )))
    }

    /// From now on `session` can be saved, until the returned value is dropped.
    pub(crate) fn open(&self, session: StateSession) -> OpenForStates<'_> {
        *lock(&self.running) = Some(session);
        OpenForStates(self)
    }

    /// Writes the running session into `place`, see [`StateSession::request`].
    pub(crate) fn save(
        &self,
        place: StatePlace,
        answer: SyncSender<Result<SavedState, String>>,
    ) -> Result<(), String> {
        if (lock(&self.writer).as_ref()).is_some_and(|writer| !writer.is_finished()) {
            return Err(String::from(ANOTHER));
        }
        let session = lock(&self.running).clone();
        session
            .ok_or("this session cannot be saved: it needs a 64-bit game with `cpu_threading=multicore`")?
            .request(place, answer, Arc::clone(&self.writer))
    }
}

/// The program of the application that ran when the state in `path` was made.
pub(crate) fn first_program(path: &Path) -> Result<ProgramStart, String> {
    Ok(ProgramStart {
        index: StateToLoad::open(path)?.file.info.program_index,
        ..ProgramStart::default()
    })
}

/// Splits what is in use into the pieces that become blocks.
fn pieces(in_use: &[(GuestPAddr, ByteLen)]) -> Vec<(GuestPAddr, usize)> {
    let mut pieces = Vec::new();
    for (start, len) in in_use {
        let (mut at, mut left) = (start.get(), len.get());
        while left > 0 {
            let piece = usize::try_from(left).map_or(BLOCK_BYTES, |left| left.min(BLOCK_BYTES));
            pieces.push((GuestPAddr::new(at), piece));
            let step = u64::try_from(piece).unwrap_or(left);
            at = at.saturating_add(step);
            left = left.saturating_sub(step);
        }
    }
    pieces
}

/// Packs the memory and hands it over in any order. An error goes the same way.
fn pack_memory(
    host: &CliHostMemory,
    pieces: &[(GuestPAddr, usize)],
    out: &SyncSender<Result<Packed, FileError>>,
) {
    let next = AtomicUsize::new(0);
    thread::scope(|scope| {
        for _ in 0..PACKERS {
            let next = &next;
            scope.spawn(move || {
                let mut bytes = vec![0; BLOCK_BYTES];
                while let Some(&(at, len)) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let piece = bytes.get_mut(..len).unwrap_or_default();
                    let block = (host.read_physical_written(at, piece))
                        .map_err(|err| {
                            StateError::Unsupported(format!("this memory ({err})")).into()
                        })
                        .and_then(|_| Block::pack(BlockKind::Memory, at.get(), piece));
                    if out.send(block.map(Packed::Memory)).is_err() {
                        break;
                    }
                }
            });
        }
    });
}

/// A save state that is about to be loaded.
#[derive(Debug)]
pub(crate) struct StateToLoad {
    path: PathBuf,
    file: StateFile,
}

/// What came of loading.
struct Loaded {
    /// Fields that are not the same as in the file, with the number of bytes.
    lost: Vec<(&'static str, usize)>,
    /// How long the process and the memory took, at the same time, and the comparison after them.
    process_ms: u128,
    memory_ms: u128,
    check_ms: u128,
    /// Blocks of code that the session ran.
    code_blocks: usize,
}

impl StateToLoad {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(FileError::from)
            .and_then(|input| StateFile::open(&mut BufReader::new(input)))
            .map_err(|err| format!("`{}`: {err}", path.display()))?;
        Ok(Self {
            path: path.to_owned(),
            file,
        })
    }

    /// Refuses the state of another game, version or console before anything is replaced.
    fn check(&self, here: &StateInfo) -> Result<(), String> {
        let of = &self.file.info;
        if (of.title, of.program_index) != (here.title, here.program_index) {
            return Err(format!(
                "it is of {:016x}, and this is {:016x}",
                of.title, here.title
            ));
        }
        if of.version != here.version {
            return Err(String::from("it is of another version of the game"));
        }
        if of.memory_bytes != here.memory_bytes {
            return Err(String::from("it is of a console with other memory"));
        }
        Ok(())
    }

    /// Replaces the process of a session that has not run yet: `machine` takes kernel, threads and
    /// services and maps the memory that this fills at the same time. Then it saves the session again,
    /// to see whether all fields are the same as in the file.
    fn restore(
        &self,
        session: &StateSession,
        machine: &mut dyn StateTarget,
    ) -> Result<Loaded, String> {
        self.check(&session.info)?;
        let mut load = || -> Result<_, FileError> {
            let started = Instant::now();
            let teller = Teller::new(StateWork::Loading, session.tell.clone());
            let (state, gpu, process_ms) = self.fill_memory(&session.host, &teller.0, || {
                let state = (self.file).read_all(BlockKind::State, &mut File::open(&self.path)?)?;
                let mut r = StateReader::new(&state)?;
                machine.restore_state(&mut r)?;
                let gpu = Vec::<Vec<u8>>::load(&mut r)?;
                r.finish()?;
                Ok((state, gpu, started.elapsed().as_millis()))
            })?;
            let memory_ms = started.elapsed().as_millis();
            let code_blocks = self.begin_with_code(&session.code)?;
            restore_gpu_channels(&session.nvdrv, gpu)?;
            let mut again = StateWriter::to_compare();
            machine.save_state(&mut again)?;
            again.at_field("the GPU channels");
            save_gpu_channels(&session.nvdrv)?.save(&mut again)?;
            Ok(Loaded {
                lost: again.differences(&state),
                process_ms,
                memory_ms,
                check_ms: (started.elapsed().as_millis()).saturating_sub(memory_ms),
                code_blocks,
            })
        };
        load().map_err(|err| err.to_string())
    }

    /// Has the cores begin with the code in the file, if it has any, and returns how many blocks that
    /// is.
    fn begin_with_code(&self, code: &KnownCode) -> Result<usize, FileError> {
        let bytes = (self.file).read_all(BlockKind::Code, &mut File::open(&self.path)?)?;
        if bytes.is_empty() {
            return Ok(0);
        }
        let mut r = StateReader::new(&bytes)?;
        let runs = Vec::<Vec<u64>>::load(&mut r)?;
        r.finish()?;
        let blocks = runs.iter().map(Vec::len).sum();
        code.begin_with(runs);
        Ok(blocks)
    }

    /// Puts the memory in its place and does `meanwhile` on this thread, which must not write there.
    /// Each of the other threads reads, unpacks and writes blocks of its own.
    ///
    /// The zeros come first. They cost nothing where nothing was written yet, and the process that
    /// comes back meanwhile maps its memory: from then on the guest can write there without a word,
    /// so all of it counts as written.
    fn fill_memory<T>(
        &self,
        host: &CliHostMemory,
        count: &BlockCount,
        meanwhile: impl FnOnce() -> Result<T, FileError>,
    ) -> Result<T, FileError> {
        let mut entries: Vec<_> = self.file.blocks(BlockKind::Memory).collect();
        entries.sort_by_key(|entry| !entry.is_zero());
        count.expect(entries.iter().filter(|entry| !entry.is_zero()).count());
        let next = AtomicUsize::new(0);
        let fill = || -> Result<(), FileError> {
            let mut input = File::open(&self.path)?;
            let (mut packed, mut bytes) = (Vec::new(), Vec::new());
            while let Some(entry) = entries.get(next.fetch_add(1, Ordering::Relaxed)) {
                let memory = if entry.is_zero() {
                    None
                } else {
                    StateFile::read(entry, &mut input, &mut packed, &mut bytes)?;
                    Some(&bytes[..])
                };
                let (at, len) = (GuestPAddr::new(entry.address), entry.len.into());
                (host.restore_physical_bytes(at, ByteLen::new(len), memory))
                    .map_err(|err| StateError::Changed(format!("the memory ({err})")))?;
                if memory.is_some() {
                    count.one_more();
                }
            }
            Ok(())
        };
        // Nobody goes on after an error of another.
        let stop = || next.store(entries.len(), Ordering::Relaxed);
        let readers = thread::available_parallelism().map_or(PACKERS, NonZeroUsize::get);
        thread::scope(|scope| {
            let threads: Vec<_> = (0..readers)
                .map(|_| scope.spawn(|| fill().inspect_err(|_| stop())))
                .collect();
            let done = meanwhile().inspect_err(|_| stop());
            for thread in threads {
                (thread.join()).map_err(|_| FileError::Damaged("nobody unpacks the memory"))??;
            }
            done
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use viberden_types::WriterId;

    const MEMORY: u64 = 24 << 20;

    fn info() -> StateInfo {
        StateInfo {
            title: 7,
            memory_bytes: MEMORY,
            ..StateInfo::default()
        }
    }

    fn write(host: &CliHostMemory, at: u64, bytes: &[u8]) {
        host.write_physical_bytes(GuestPAddr::new(at), bytes, WriterId::HleService(0))
            .unwrap();
        host.drain_write_log(|_| std::ops::ControlFlow::Continue(()))
            .unwrap();
    }

    fn all_of(host: &CliHostMemory) -> Vec<u8> {
        let mut bytes = vec![1; usize::try_from(MEMORY).unwrap()];
        host.read_physical_bytes(GuestPAddr::new(0), &mut bytes)
            .unwrap();
        bytes
    }

    /// The parts of a file as they come from a session, with or without the last one.
    fn file_of(path: &Path, host: &CliHostMemory, is_complete: bool) -> Result<u64, FileError> {
        let in_use = [
            (GuestPAddr::new(0x3000), ByteLen::new((9 << 20) + 0x5000)),
            (GuestPAddr::new(12 << 20), ByteLen::new(8 << 20)),
        ];
        let (tx, packed) = sync_channel(1 << 10);
        pack_memory(host, &pieces(&in_use), &tx);
        if is_complete {
            tx.send(Ok(Packed::All { still_ms: 3 })).unwrap();
        }
        drop(tx);
        let count = BlockCount::default();
        let place = StatePlace {
            path: path.to_owned(),
            backup: Some(path.with_file_name("backup.vrstate")),
        };
        let (bytes, code_blocks, still_ms) =
            write_file(&place, &info(), b"the state", &packed, &count, |_| vec![vec![1, u64::MAX]])?;
        assert_eq!((code_blocks, still_ms), (2, 3));
        assert_eq!(count.done.into_inner(), 18);
        let code = KnownCode::default();
        assert_eq!(StateToLoad::open(path).unwrap().begin_with_code(&code)?, 2);
        Ok(bytes)
    }

    #[test]
    fn the_memory_comes_back_as_it_was_and_only_where_it_was_in_use() {
        let folder = std::env::temp_dir().join(format!("vrstate-{}", std::process::id()));
        let path = folder.join("1.vrstate");
        let (before, after) = (
            crate::run::create_host_memory(MEMORY).unwrap(),
            crate::run::create_host_memory(MEMORY).unwrap(),
        );
        // Bytes that differ from page to page in some of the blocks, and nothing in the others.
        for (at, len) in [
            (0_u64, 0x9000_u64),
            (5 << 20, 3 << 20),
            (13 << 20, 100),
            (22 << 20, 64),
        ] {
            let bytes: Vec<u8> = (at..at + len).map(|n| (n ^ (n >> 11)) as u8 | 1).collect();
            write(&before, at, &bytes);
        }
        // What the start of the session left behind where the state has zeros.
        write(&after, 9 << 20, &[0xEE; 0x2000]);
        write(&after, 22 << 20, &[0xDD; 64]);

        assert!(file_of(&path, &before, false).is_err());
        assert!(!path.exists() && !path.with_extension("part").exists());
        let bytes = file_of(&path, &before, true).unwrap();
        assert_eq!(bytes, fs::metadata(&path).unwrap().len());

        // The state that was there becomes the backup, but only for one that is complete.
        let backup = folder.join("backup.vrstate");
        assert!(!backup.exists(), "nothing was there before the first one");
        let first = fs::read(&path).unwrap();
        assert!(file_of(&path, &after, false).is_err());
        assert!(!backup.exists() && fs::read(&path).unwrap() == first);
        file_of(&path, &after, true).unwrap();
        assert!(fs::read(&backup).unwrap() == first && fs::read(&path).unwrap() != first);
        fs::rename(&backup, &path).unwrap();

        let state = StateToLoad::open(&path).unwrap();
        assert_eq!(state.file.info.title, 7);
        let count = BlockCount::default();
        state.fill_memory(&after, &count, || Ok(())).unwrap();
        // The bar goes with what is read, not with the zeros: the 3 MiB lie in four of the blocks.
        let (done, all) = (count.done.into_inner(), count.all.into_inner());
        assert_eq!((done, all), (6, 6));
        let mut expected = all_of(&before);
        expected[..0x3000].fill(0);
        expected[22 << 20..(22 << 20) + 64].fill(0xDD);
        assert!(all_of(&after) == expected);

        // Whatever happens to the file, the session does not start from it.
        let mut damaged = fs::read(&path).unwrap();
        damaged[2000] ^= 1;
        fs::write(&path, damaged).unwrap();
        let broken = StateToLoad::open(&path).unwrap();
        assert!(
            broken
                .fill_memory(&after, &BlockCount::default(), || Ok(()))
                .is_err()
        );
        fs::remove_dir_all(&folder).unwrap();
    }
}
