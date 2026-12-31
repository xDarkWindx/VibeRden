//! Save states: a session on its way into a file, and a fresh session that takes one over
//! (`docs/architecture.md` §9.2).
//!
//! Saving runs inside a cut ([`viberden_hos::cut`]), while no core is in the guest. First the GPU
//! finishes and everything that it wrote comes back to memory, then the process is written, then the
//! memory. What the GPU keeps for itself (images, pipelines) is not in the file: it is made from the
//! memory again, like at the first draw of a game.
//!
//! Loading starts the same game as usual and replaces the process before its first instruction.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{SyncSender, sync_channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Instant, SystemTime};

use viberden_hos::cut::{CutDesk, GuestCut, StateTarget};
use viberden_hos::services::nvdrv::{NvDrvState, restore_gpu_channels, save_gpu_channels};
use viberden_hos::services::program_switch::ProgramStart;
use viberden_state::file::{
    BLOCK_BYTES, Block, BlockKind, FileError, StateFileReader, StateFileWriter, StateInfo,
};
use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::{ByteLen, GuestPAddr, WriterId};

use crate::run::CliHostMemory;

/// How often the GPU may write something new while its memory comes back.
const LAND_ROUNDS: usize = 8;

/// Threads that pack or unpack memory.
const PACKERS: usize = 6;

/// What was written, for the log.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SavedState {
    pub(crate) file_bytes: u64,
    pub(crate) memory_bytes: u64,
    pub(crate) state_bytes: usize,
    pub(crate) land_ms: u128,
    pub(crate) total_ms: u128,
}

impl std::fmt::Display for SavedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "file_mib={} memory_mib={} state_kib={} land_ms={} total_ms={}",
            self.file_bytes >> 20,
            self.memory_bytes >> 20,
            self.state_bytes >> 10,
            self.land_ms,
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
    cuts: Arc<CutDesk>,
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
    ) -> Self {
        Self {
            host,
            nvdrv,
            info,
            cuts: Arc::default(),
        }
    }

    /// Where the machine looks for what this session asks of it.
    pub(crate) fn cuts(&self) -> Arc<CutDesk> {
        Arc::clone(&self.cuts)
    }

    /// Asks for a save state in `path`. The answer comes when the file is complete; until then the
    /// game stands still.
    pub(crate) fn request(
        &self,
        path: PathBuf,
        answer: SyncSender<Result<SavedState, String>>,
    ) -> Result<(), String> {
        let session = self.clone();
        self.cuts
            .ask(Box::new(move |cut| {
                let saved = cut
                    .map_err(FileError::from)
                    .and_then(|cut| session.write(cut, &path));
                let _ = answer.send(saved.map_err(|err| err.to_string()));
            }))
            .map_err(|_| String::from("another save state is being made"))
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

    fn write(&self, cut: &mut dyn GuestCut, path: &Path) -> Result<SavedState, FileError> {
        let started = Instant::now();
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

        if let Some(folder) = path.parent() {
            fs::create_dir_all(folder)?;
        }
        // The state that is there stays until the new one is complete.
        let unfinished = path.with_extension("part");
        let info = StateInfo {
            saved_at: SystemTime::UNIX_EPOCH
                .elapsed()
                .map_or(0, |since| since.as_secs()),
            ..self.info.clone()
        };
        let write_file = || -> Result<u64, FileError> {
            let out = BufWriter::with_capacity(BLOCK_BYTES, File::create(&unfinished)?);
            let mut file = StateFileWriter::new(out, &info)?;
            file.put_state(&state)?;
            put_memory(&self.host, &in_use, &mut file)?;
            let file = (file.finish()?.into_inner()).map_err(|err| FileError::Io(err.into()))?;
            file.sync_all()?;
            let file_bytes = file.metadata()?.len();
            drop(file);
            fs::rename(&unfinished, path)?;
            Ok(file_bytes)
        };
        let written = write_file();
        if written.is_err() {
            let _ = fs::remove_file(&unfinished);
        }
        Ok(SavedState {
            file_bytes: written?,
            memory_bytes: in_use.iter().map(|(_, len)| len.get()).sum(),
            state_bytes: state.len(),
            land_ms,
            total_ms: started.elapsed().as_millis(),
        })
    }
}

/// What a run has to do with save states.
#[derive(Debug, Default)]
pub(crate) struct SaveStates {
    to_load: Mutex<Option<StateToLoad>>,
    running: Mutex<Option<StateSession>>,
}

/// Takes the session away from [`SaveStates`] when it ends.
#[derive(Debug)]
pub(crate) struct OpenForStates<'a>(&'a SaveStates);

impl Drop for OpenForStates<'_> {
    fn drop(&mut self) {
        *lock(&self.0.running) = None;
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
        let (build, saved_at) = (state.info.build.clone(), state.info.saved_at);
        let lost = (state.restore(session, machine)).map_err(|err| format!("save state: {err}"))?;
        let lost = if lost.is_empty() {
            String::from("none")
        } else {
            let lost = lost.iter().map(|(name, bytes)| format!("{name}:{bytes}"));
            lost.collect::<Vec<_>>().join(",")
        };
        Ok(Some(format!(
            "  [SaveState] loaded: ms={} not_the_same={lost} saved_at_unix={saved_at} made_by={build}",
            started.elapsed().as_millis()
        )))
    }

    /// From now on `session` can be saved, until the returned value is dropped.
    pub(crate) fn open(&self, session: StateSession) -> OpenForStates<'_> {
        *lock(&self.running) = Some(session);
        OpenForStates(self)
    }

    /// Writes the running session into `path`, see [`StateSession::request`].
    pub(crate) fn save(
        &self,
        path: PathBuf,
        answer: SyncSender<Result<SavedState, String>>,
    ) -> Result<(), String> {
        let session = lock(&self.running).clone();
        session
            .ok_or("this session cannot be saved: it needs a 64-bit game with `cpu_threading=multicore`")?
            .request(path, answer)
    }
}

/// The program of the application that ran when the state in `path` was made.
pub(crate) fn first_program(path: &Path) -> Result<ProgramStart, String> {
    Ok(ProgramStart {
        index: StateToLoad::open(path)?.info.program_index,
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

fn put_memory(
    host: &CliHostMemory,
    in_use: &[(GuestPAddr, ByteLen)],
    file: &mut StateFileWriter<impl Write>,
) -> Result<(), FileError> {
    let (pieces, next) = (pieces(in_use), AtomicUsize::new(0));
    let (tx, packed) = sync_channel::<Result<Block, FileError>>(PACKERS * 4);
    thread::scope(|scope| {
        for _ in 0..PACKERS {
            let (tx, pieces, next) = (tx.clone(), &pieces, &next);
            scope.spawn(move || {
                let mut bytes = vec![0; BLOCK_BYTES];
                while let Some(&(at, len)) = pieces.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let piece = bytes.get_mut(..len).unwrap_or_default();
                    let block = (host.read_physical_bytes(at, piece))
                        .map_err(|err| {
                            StateError::Unsupported(format!("this memory ({err})")).into()
                        })
                        .and_then(|()| Block::pack(BlockKind::Memory, at.get(), piece));
                    if tx.send(block).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for block in packed {
            file.put(&block?)?;
        }
        Ok(())
    })
}

/// A save state that is about to be loaded.
#[derive(Debug)]
pub(crate) struct StateToLoad {
    file: StateFileReader<BufReader<File>>,
    info: StateInfo,
}

impl StateToLoad {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let open = || {
            let input = BufReader::with_capacity(BLOCK_BYTES, File::open(path)?);
            StateFileReader::open(input)
        };
        let (file, info) = open().map_err(|err| format!("`{}`: {err}", path.display()))?;
        Ok(Self { file, info })
    }

    /// Refuses the state of another game, version or console before anything is replaced.
    fn check(&self, here: &StateInfo) -> Result<(), String> {
        let of = &self.info;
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
    /// services and maps the memory that this fills afterwards. Then it saves the session again and
    /// returns the fields that are not the same as in the file, with the number of bytes.
    fn restore(
        mut self,
        session: &StateSession,
        machine: &mut dyn StateTarget,
    ) -> Result<Vec<(&'static str, usize)>, String> {
        self.check(&session.info)?;
        let mut load = || -> Result<_, FileError> {
            let (mut state, mut piece) = (Vec::new(), Vec::new());
            let first_memory = loop {
                match self.file.next_block()? {
                    Some(block) if block.kind == BlockKind::State => {
                        block.unpack(&mut piece)?;
                        state.extend_from_slice(&piece);
                    }
                    other => break other,
                }
            };
            let mut r = StateReader::new(&state)?;
            machine.restore_state(&mut r)?;
            let gpu = Vec::<Vec<u8>>::load(&mut r)?;
            r.finish()?;
            fill_memory(&session.host, first_memory, &mut self.file)?;
            restore_gpu_channels(&session.nvdrv, gpu)?;
            let mut again = StateWriter::to_compare();
            machine.save_state(&mut again)?;
            again.at_field("the GPU channels");
            save_gpu_channels(&session.nvdrv)?.save(&mut again)?;
            Ok(again.differences(&state))
        };
        load().map_err(|err| err.to_string())
    }
}

/// Writes the memory in the rest of the file. Unpacking takes several threads; writing takes this
/// one, because each writer of the memory is one thread.
fn fill_memory(
    host: &CliHostMemory,
    first: Option<Block>,
    file: &mut StateFileReader<impl Read>,
) -> Result<(), FileError> {
    let (tx, blocks) = sync_channel::<Block>(PACKERS * 2);
    let blocks = Mutex::new(blocks);
    let (ready_tx, ready) = sync_channel::<Result<(u64, Vec<u8>), FileError>>(PACKERS * 2);
    thread::scope(|scope| {
        for _ in 0..PACKERS {
            let (blocks, ready_tx) = (&blocks, ready_tx.clone());
            scope.spawn(move || {
                loop {
                    let next = blocks.lock().ok().and_then(|blocks| blocks.recv().ok());
                    let Some(block) = next else { break };
                    let mut bytes = Vec::new();
                    let unpacked = block.unpack(&mut bytes).map(|()| (block.address, bytes));
                    if ready_tx.send(unpacked).is_err() {
                        break;
                    }
                }
            });
        }
        drop(ready_tx);
        // Taken by value: a file that ends early must not leave the threads waiting for blocks.
        let tx = tx;
        let write = |unpacked: Result<(u64, Vec<u8>), FileError>| -> Result<(), FileError> {
            let (at, bytes) = unpacked?;
            let refused = |err: String| StateError::Changed(format!("the memory ({err})"));
            host.write_physical_bytes(GuestPAddr::new(at), &bytes, WriterId::HleService(0))
                .map_err(|err| refused(err.to_string()))?;
            host.drain_write_log(|_| std::ops::ControlFlow::Continue(()))
                .map_err(|err| refused(err.to_string()))?;
            Ok(())
        };
        let mut next = first;
        while let Some(block) = next {
            if block.kind != BlockKind::Memory {
                return Err(FileError::Damaged("blocks in another order"));
            }
            let mut block = block;
            // Whoever unpacks waits for this thread to take the result, so it never waits for them
            // with a block in hand.
            while let Err(back) = tx.try_send(block) {
                block = match back {
                    std::sync::mpsc::TrySendError::Full(block) => block,
                    std::sync::mpsc::TrySendError::Disconnected(_) => {
                        return Err(FileError::Damaged("nobody unpacks the memory"));
                    }
                };
                match ready.recv() {
                    Ok(unpacked) => write(unpacked)?,
                    Err(_) => return Err(FileError::Damaged("nobody unpacks the memory")),
                }
            }
            next = file.next_block()?;
        }
        drop(tx);
        for unpacked in ready {
            write(unpacked)?;
        }
        Ok(())
    })
}
