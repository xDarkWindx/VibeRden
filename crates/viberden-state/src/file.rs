//! The file of a save state.
//!
//! After [`MAGIC`] come blocks. Each has its kind, an address, its two lengths, a hash of what is
//! stored and up to [`BLOCK_BYTES`] packed with LZ4. The first one is [`StateInfo`], so that a list
//! of states reads only that. The last one is empty: a file without it was cut off.
//!
//! Packing is apart from writing ([`Block::pack`]), because the memory of a game takes several
//! threads to pack in the time that a player waits for.

use std::fmt;
use std::io::{self, Read, Write};

use xxhash_rust::xxh3::xxh3_64;

use crate::{SaveState, StateError, StateReader, StateWriter};

/// How a save state begins. The last byte is the version of the blocks.
pub const MAGIC: [u8; 8] = *b"VRSTATE\x01";

/// Most bytes in one block before they are packed.
pub const BLOCK_BYTES: usize = 1 << 20;

const HEADER_BYTES: usize = 25;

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
    /// Nothing: the file is complete.
    End,
}

impl BlockKind {
    const fn number(self) -> u8 {
        match self {
            Self::Info => 1,
            Self::State => 2,
            Self::Memory => 3,
            Self::End => 4,
        }
    }

    const fn of(number: u8) -> Option<Self> {
        match number {
            1 => Some(Self::Info),
            2 => Some(Self::State),
            3 => Some(Self::Memory),
            4 => Some(Self::End),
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

    /// Puts what is in the block into `out`, in the place of what is there.
    pub fn unpack(&self, out: &mut Vec<u8>) -> Result<(), FileError> {
        let len = usize::try_from(self.len).unwrap_or(usize::MAX);
        out.clear();
        out.resize(len, 0);
        if self.packed.is_empty() {
            return Ok(());
        }
        match lz4_flex::block::decompress_into(&self.packed, out) {
            Ok(written) if written == len => Ok(()),
            _ => Err(FileError::Damaged("a block that does not unpack")),
        }
    }
}

/// Writes a file from the start to the end.
#[derive(Debug)]
pub struct StateFileWriter<W> {
    out: W,
}

impl<W: Write> StateFileWriter<W> {
    /// Begins the file.
    pub fn new(mut out: W, info: &StateInfo) -> Result<Self, FileError> {
        out.write_all(&MAGIC)?;
        let mut file = Self { out };
        let mut w = StateWriter::new();
        info.save(&mut w)?;
        file.put_all(BlockKind::Info, &w.finish())?;
        Ok(file)
    }

    /// Adds a block.
    pub fn put(&mut self, block: &Block) -> Result<(), FileError> {
        let packed = u32::try_from(block.packed.len())
            .map_err(|_| FileError::Damaged("a block that is too large"))?;
        self.out.write_all(&[block.kind.number()])?;
        self.out.write_all(&block.address.to_le_bytes())?;
        self.out.write_all(&block.len.to_le_bytes())?;
        self.out.write_all(&packed.to_le_bytes())?;
        self.out.write_all(&xxh3_64(&block.packed).to_le_bytes())?;
        Ok(self.out.write_all(&block.packed)?)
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

    /// Ends the file.
    pub fn finish(mut self) -> Result<W, FileError> {
        self.put(&Block::pack(BlockKind::End, 0, &[])?)?;
        self.out.flush()?;
        Ok(self.out)
    }
}

/// Reads a file from the start to the end.
#[derive(Debug)]
pub struct StateFileReader<R> {
    input: R,
    /// The first block after the info, which had to be read to know that the info is over.
    ahead: Option<Block>,
}

impl<R: Read> StateFileReader<R> {
    /// Opens the file and reads what it says about itself.
    pub fn open(mut input: R) -> Result<(Self, StateInfo), FileError> {
        let mut magic = [0; MAGIC.len()];
        if input.read_exact(&mut magic).is_err() || magic != MAGIC {
            return Err(FileError::NotAState);
        }
        let mut file = Self { input, ahead: None };
        let (mut info, mut piece) = (Vec::new(), Vec::new());
        loop {
            let block = file.read_block()?;
            if block.kind != BlockKind::Info {
                file.ahead = Some(block);
                break;
            }
            block.unpack(&mut piece)?;
            info.extend_from_slice(&piece);
        }
        let mut r = StateReader::new(&info)?;
        let info = StateInfo::load(&mut r)?;
        r.finish()?;
        Ok((file, info))
    }

    fn read_block(&mut self) -> Result<Block, FileError> {
        let mut header = [0; HEADER_BYTES];
        self.input.read_exact(&mut header)?;
        let mut r = &header[..];
        let mut take = |out: &mut [u8]| r.read_exact(out).map_err(FileError::from);
        let (mut kind, mut address, mut len) = ([0; 1], [0; 8], [0; 4]);
        let (mut stored, mut hash) = ([0; 4], [0; 8]);
        take(&mut kind)?;
        take(&mut address)?;
        take(&mut len)?;
        take(&mut stored)?;
        take(&mut hash)?;
        let kind = BlockKind::of(kind[0]).ok_or(FileError::Damaged("an unknown block"))?;
        let len = u32::from_le_bytes(len);
        let stored = usize::try_from(u32::from_le_bytes(stored)).unwrap_or(usize::MAX);
        // Bounds what a damaged length makes us allocate.
        if usize::try_from(len).unwrap_or(usize::MAX) > BLOCK_BYTES
            || stored > lz4_flex::block::get_maximum_output_size(BLOCK_BYTES)
        {
            return Err(FileError::Damaged("a block that is too large"));
        }
        let mut packed = vec![0; stored];
        self.input.read_exact(&mut packed)?;
        if xxh3_64(&packed) != u64::from_le_bytes(hash) {
            return Err(FileError::Damaged("a block with another hash"));
        }
        Ok(Block {
            kind,
            address: u64::from_le_bytes(address),
            len,
            packed,
        })
    }

    /// The next block, `None` at the end.
    pub fn next_block(&mut self) -> Result<Option<Block>, FileError> {
        let block = match self.ahead.take() {
            Some(block) => block,
            None => self.read_block()?,
        };
        Ok((block.kind != BlockKind::End).then_some(block))
    }
}
