//! The file of a save state.
//!
//! After [`MAGIC`] come blocks of up to [`BLOCK_BYTES`], packed with LZ4 or absent when all of it is
//! zero. A table at the end says of each what it has, where it lies and the hash of what is stored,
//! and the last bytes say where the table is. So a list of states reads only [`StateInfo`], a file
//! that was cut off is noticed at once, and several threads can read the memory at the same time
//! ([`StateFile::read`]): a disk is much faster with that than with one read after the other.
//!
//! Packing is apart from writing ([`Block::pack`]), because the memory of a game takes several
//! threads to pack in the time that a player waits for.
//!
//! Tried and left out, on states of 4.0 and 2.5 GB: storing equal pages once saves 3 to 5%, and Zstandard at
//! level 1 14 to 16% for half the speed. Most of it is textures, which are packed already.

use std::fmt;
use std::io::{self, Read, Seek, SeekFrom, Write};

use xxhash_rust::xxh3::xxh3_64;

use crate::{SaveState, StateError, StateReader, StateWriter};

/// How a save state begins. The last byte is the version of the blocks.
pub const MAGIC: [u8; 8] = *b"VRSTATE\x02";

/// Most bytes in one block before they are packed.
pub const BLOCK_BYTES: usize = 1 << 20;

/// Bytes of an entry in the table: kind, address, length, place, stored length and hash.
const ENTRY_BYTES: usize = 33;

/// The last bytes: place, length and hash of the table.
const END_BYTES: usize = 20;

/// Most blocks in a file. Bounds what a damaged length makes us allocate.
const MAX_BLOCKS: usize = 1 << 20;

/// Why a file is not taken.
#[derive(Debug)]
pub enum FileError {
    /// The file system refused.
    Io(io::Error),
    /// The file is something else, or of a version with other blocks.
    NotAState,
    /// The contents are not what was written.
    Damaged(&'static str),
    /// The contents do not fit this build or session.
    State(StateError),
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "{err}"),
            Self::NotAState => f.write_str("this is not a save state of this version"),
            Self::Damaged(what) => write!(f, "the save state is damaged: {what}"),
            Self::State(err) => write!(f, "{err}"),
        }
    }
}

impl std::error::Error for FileError {}

impl From<io::Error> for FileError {
    fn from(err: io::Error) -> Self {
        if err.kind() == io::ErrorKind::UnexpectedEof {
            Self::Damaged("it ends too early")
        } else {
            Self::Io(err)
        }
    }
}

impl From<StateError> for FileError {
    fn from(err: StateError) -> Self {
        Self::State(err)
    }
}

/// A picture of the game at that moment, 8 bits for each of R, G, B and A.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Picture {
    /// Pixels in a row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// The rows from the top.
    pub rgba: Vec<u8>,
}

/// What is known about a state without loading it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StateInfo {
    /// Title of the game.
    pub title: u64,
    /// Name of the game.
    pub name: String,
    /// Version of the game with its update.
    pub version: String,
    /// Which program of the title ran.
    pub program_index: u8,
    /// Commit of the emulator that wrote it.
    pub build: String,
    /// Memory of the console, in bytes.
    pub memory_bytes: u64,
    /// When it was made, in seconds since 1970.
    pub saved_at: u64,
    /// What the screen showed.
    pub picture: Option<Picture>,
}

impl SaveState for StateInfo {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.title.save(w)?;
        self.name.save(w)?;
        self.version.save(w)?;
        self.program_index.save(w)?;
        self.build.save(w)?;
        self.memory_bytes.save(w)?;
        self.saved_at.save(w)?;
        self.picture.is_some().save(w)?;
        if let Some(picture) = &self.picture {
            picture.width.save(w)?;
            picture.height.save(w)?;
            picture.rgba.save(w)?;
        }
        Ok(())
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        Ok(Self {
            title: SaveState::load(r)?,
            name: SaveState::load(r)?,
            version: SaveState::load(r)?,
            program_index: SaveState::load(r)?,
            build: SaveState::load(r)?,
            memory_bytes: SaveState::load(r)?,
            saved_at: SaveState::load(r)?,
            picture: if bool::load(r)? {
                Some(Picture {
                    width: SaveState::load(r)?,
                    height: SaveState::load(r)?,
                    rgba: SaveState::load(r)?,
                })
            } else {
                None
            },
        })
    }
}

/// What a block has.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlockKind {
    /// [`StateInfo`].
    Info,
    /// A piece of what [`StateWriter::finish`] made; the address is its place in it.
    State,
    /// Memory of the console from the address on.
    Memory,
    /// A piece of the list of code that was running; the address is its place in it. A file may be
    /// without one.
    Code,
}

impl BlockKind {
    const fn number(self) -> u8 {
        match self {
            Self::Info => 1,
            Self::State => 2,
            Self::Memory => 3,
            Self::Code => 4,
        }
    }

    const fn of(number: u8) -> Option<Self> {
        match number {
            1 => Some(Self::Info),
            2 => Some(Self::State),
            3 => Some(Self::Memory),
            4 => Some(Self::Code),
            _ => None,
        }
    }
}

/// A packed piece of a file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// What is in it.
    pub kind: BlockKind,
    /// Where that belongs.
    pub address: u64,
    /// Bytes once unpacked.
    len: u32,
    /// Empty if all of them are zero.
    packed: Vec<u8>,
}

impl Block {
    /// Packs up to [`BLOCK_BYTES`].
    pub fn pack(kind: BlockKind, address: u64, bytes: &[u8]) -> Result<Self, FileError> {
        let len = u32::try_from(bytes.len())
            .ok()
            .filter(|_| bytes.len() <= BLOCK_BYTES)
            .ok_or(FileError::Damaged("a block that is too large"))?;
        // Much of the memory of a console was never written.
        let packed = if bytes.iter().all(|&byte| byte == 0) {
            Vec::new()
        } else {
            lz4_flex::block::compress(bytes)
        };
        Ok(Self {
            kind,
            address,
            len,
            packed,
        })
    }

    /// Bytes that it takes in the file.
    #[must_use]
    pub const fn stored(&self) -> usize {
        self.packed.len()
    }
}

/// Where a block lies in a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    /// What is in the block.
    pub kind: BlockKind,
    /// Where that belongs.
    pub address: u64,
    /// Bytes once unpacked.
    pub len: u32,
    /// Place in the file.
    at: u64,
    /// Bytes in the file, none if all of the block is zero.
    stored: u32,
    hash: u64,
}

impl Entry {
    /// Whether the block has nothing but zeros. Then there is nothing to read.
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.stored == 0
    }

    fn write(&self, table: &mut Vec<u8>) {
        table.push(self.kind.number());
        table.extend_from_slice(&self.address.to_le_bytes());
        table.extend_from_slice(&self.len.to_le_bytes());
        table.extend_from_slice(&self.at.to_le_bytes());
        table.extend_from_slice(&self.stored.to_le_bytes());
        table.extend_from_slice(&self.hash.to_le_bytes());
    }

    fn read(mut table: &[u8]) -> Result<Self, FileError> {
        fn take<const N: usize>(table: &mut &[u8]) -> Result<[u8; N], FileError> {
            let mut bytes = [0; N];
            table.read_exact(&mut bytes)?;
            Ok(bytes)
        }
        let table = &mut table;
        let [kind] = take(table)?;
        let entry = Self {
            kind: BlockKind::of(kind).ok_or(FileError::Damaged("an unknown block"))?,
            address: u64::from_le_bytes(take(table)?),
            len: u32::from_le_bytes(take(table)?),
            at: u64::from_le_bytes(take(table)?),
            stored: u32::from_le_bytes(take(table)?),
            hash: u64::from_le_bytes(take(table)?),
        };
        if size(entry.len) > BLOCK_BYTES
            || size(entry.stored) > lz4_flex::block::get_maximum_output_size(BLOCK_BYTES)
        {
            return Err(FileError::Damaged("a block that is too large"));
        }
        Ok(entry)
    }
}

fn size(bytes: u32) -> usize {
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

/// Writes a file from the start to the end.
#[derive(Debug)]
pub struct StateFileWriter<W> {
    out: W,
    at: u64,
    table: Vec<u8>,
}

impl<W: Write> StateFileWriter<W> {
    /// Begins the file.
    pub fn new(mut out: W, info: &StateInfo) -> Result<Self, FileError> {
        out.write_all(&MAGIC)?;
        let mut file = Self {
            out,
            at: u64::try_from(MAGIC.len()).unwrap_or(u64::MAX),
            table: Vec::new(),
        };
        let mut w = StateWriter::new();
        info.save(&mut w)?;
        file.put_all(BlockKind::Info, &w.finish())?;
        Ok(file)
    }

    /// Adds a block.
    pub fn put(&mut self, block: &Block) -> Result<(), FileError> {
        let stored = u32::try_from(block.packed.len())
            .map_err(|_| FileError::Damaged("a block that is too large"))?;
        if self.table.len() / ENTRY_BYTES >= MAX_BLOCKS {
            return Err(FileError::Damaged("too many blocks"));
        }
        self.out.write_all(&block.packed)?;
        let entry = Entry {
            kind: block.kind,
            address: block.address,
            len: block.len,
            at: self.at,
            stored,
            hash: xxh3_64(&block.packed),
        };
        entry.write(&mut self.table);
        self.at = self.at.saturating_add(u64::from(stored));
        Ok(())
    }

    fn put_all(&mut self, kind: BlockKind, bytes: &[u8]) -> Result<(), FileError> {
        let mut address = 0_u64;
        for piece in bytes.chunks(BLOCK_BYTES) {
            self.put(&Block::pack(kind, address, piece)?)?;
            address = address.saturating_add(u64::try_from(piece.len()).unwrap_or(u64::MAX));
        }
        Ok(())
    }

    /// Adds what [`StateWriter::finish`] made.
    pub fn put_state(&mut self, bytes: &[u8]) -> Result<(), FileError> {
        self.put_all(BlockKind::State, bytes)
    }

    /// Adds the list of code that was running.
    pub fn put_code(&mut self, bytes: &[u8]) -> Result<(), FileError> {
        self.put_all(BlockKind::Code, bytes)
    }

    /// Ends the file.
    pub fn finish(mut self) -> Result<W, FileError> {
        let len =
            u32::try_from(self.table.len()).map_err(|_| FileError::Damaged("too many blocks"))?;
        self.out.write_all(&self.table)?;
        self.out.write_all(&self.at.to_le_bytes())?;
        self.out.write_all(&len.to_le_bytes())?;
        self.out.write_all(&xxh3_64(&self.table).to_le_bytes())?;
        self.out.flush()?;
        Ok(self.out)
    }
}

/// What is in a file. It does not keep the file: each thread that reads brings its own `input`,
/// because the reads of one handle wait for each other.
#[derive(Debug)]
pub struct StateFile {
    /// What the file says about itself.
    pub info: StateInfo,
    table: Vec<Entry>,
}

impl StateFile {
    /// Reads what the file says about itself and where its blocks are.
    pub fn open(input: &mut (impl Read + Seek)) -> Result<Self, FileError> {
        let mut magic = [0; MAGIC.len()];
        if input.read_exact(&mut magic).is_err() || magic != MAGIC {
            return Err(FileError::NotAState);
        }
        let cut_off = FileError::Damaged("it ends too early");
        let end = input.seek(SeekFrom::End(0))?;
        let end_bytes = u64::try_from(END_BYTES).unwrap_or(u64::MAX);
        let Some(table_end) = end.checked_sub(end_bytes) else {
            return Err(cut_off);
        };
        input.seek(SeekFrom::Start(table_end))?;
        let (mut at, mut len, mut hash) = ([0; 8], [0; 4], [0; 8]);
        input.read_exact(&mut at)?;
        input.read_exact(&mut len)?;
        input.read_exact(&mut hash)?;
        let (at, len) = (u64::from_le_bytes(at), u32::from_le_bytes(len));
        if at.checked_add(u64::from(len)) != Some(table_end) || size(len) / ENTRY_BYTES > MAX_BLOCKS
        {
            return Err(cut_off);
        }
        input.seek(SeekFrom::Start(at))?;
        let mut table = vec![0; size(len)];
        input.read_exact(&mut table)?;
        if xxh3_64(&table) != u64::from_le_bytes(hash) {
            return Err(FileError::Damaged("another table"));
        }
        let table = (table.chunks(ENTRY_BYTES).map(Entry::read)).collect::<Result<_, _>>()?;
        let mut file = Self {
            info: StateInfo::default(),
            table,
        };
        let info = file.read_all(BlockKind::Info, input)?;
        let mut r = StateReader::new(&info)?;
        file.info = StateInfo::load(&mut r)?;
        r.finish()?;
        Ok(file)
    }

    /// The blocks of a kind, in the order in which they were written.
    pub fn blocks(&self, kind: BlockKind) -> impl Iterator<Item = &Entry> {
        self.table.iter().filter(move |entry| entry.kind == kind)
    }

    /// Puts what is in a block into `out`, in the place of what is there. `packed` is room for what
    /// is stored.
    pub fn read(
        entry: &Entry,
        input: &mut (impl Read + Seek),
        packed: &mut Vec<u8>,
        out: &mut Vec<u8>,
    ) -> Result<(), FileError> {
        if entry.is_zero() {
            out.clear();
            out.resize(size(entry.len), 0);
            return Ok(());
        }
        // What was there is written over: not clearing it first takes time for nothing.
        packed.resize(size(entry.stored), 0);
        out.resize(size(entry.len), 0);
        input.seek(SeekFrom::Start(entry.at))?;
        input.read_exact(packed)?;
        if xxh3_64(packed) != entry.hash {
            return Err(FileError::Damaged("a block with another hash"));
        }
        match lz4_flex::block::decompress_into(packed, out) {
            Ok(written) if written == out.len() => Ok(()),
            _ => Err(FileError::Damaged("a block that does not unpack")),
        }
    }

    /// All blocks of a kind, one after the other.
    pub fn read_all(
        &self,
        kind: BlockKind,
        input: &mut (impl Read + Seek),
    ) -> Result<Vec<u8>, FileError> {
        let (mut all, mut packed, mut piece) = (Vec::new(), Vec::new(), Vec::new());
        for entry in self.blocks(kind) {
            if u64::try_from(all.len()) != Ok(entry.address) {
                return Err(FileError::Damaged("blocks in another order"));
            }
            Self::read(entry, input, &mut packed, &mut piece)?;
            all.extend_from_slice(&piece);
        }
        Ok(all)
    }
}
