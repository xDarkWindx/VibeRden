//! Compressed `RomFS` layer of an NCA (`NcaCompressionInfo`): the image is stored as blocks, plain,
//! all zeros or LZ4, found through a `BucketTree` at the end of the stored data.
//!
//! Layout verified against `Vibeden/src/core/file_sys/fssystem/`: `fssystem_compressed_storage.h`,
//! `fssystem_compression_common.h` and `fssystem_nca_file_system_driver.cpp`
//! (`CreateCompressedStorage`).

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex};

use crate::container::bktr::{
    BKTR_NODE_HEADER_SIZE, BKTR_NODE_SIZE, MAX_BKTR_TABLE_BYTES, parse_bktr_header,
    parse_leaf_node_header, query_node_and_entry_layout, read_non_negative_i64,
};
use crate::container::{ContainerError, NcaCompressionInfo, read_array};
use crate::loader::decompress_lz4_block;
use crate::result::ResultCode;
use crate::services::romfs::VirtualStorage;

/// Byte size of one `CompressedStorage::Entry`.
const ENTRY_SIZE: usize = 0x18;
/// Largest block the console decompresses (`block_size_max` of `CreateCompressedStorage`).
const MAX_BLOCK_BYTES: u64 = 0x1_0000;
/// Decompressed blocks kept: small reads that walk a file would decompress each block many times.
const CACHED_BLOCKS: usize = 32;

/// How the bytes of a block are stored (`CompressionType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Codec {
    Plain,
    Zeros,
    Lz4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Block {
    virt_offset: u64,
    phys_offset: u64,
    /// Stored bytes of a compressed block, zero for the others.
    phys_size: u64,
    codec: Codec,
}

/// [`VirtualStorage`] of the image a compressed section holds.
pub struct CompressedRomFsStorage {
    stored: Arc<dyn VirtualStorage>,
    size: u64,
    blocks: Vec<Block>,
    /// Block index and content of the blocks decompressed last, the newest at the back.
    recent: Mutex<VecDeque<(usize, Arc<[u8]>)>>,
}

impl fmt::Debug for CompressedRomFsStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CompressedRomFsStorage")
            .field("size", &self.size)
            .field("blocks", &self.blocks.len())
            .finish_non_exhaustive()
    }
}

fn table_entry(entry: &[u8]) -> Result<Block, ContainerError> {
    let codec = match *entry.get(16).ok_or(ContainerError::Overflow)? {
        0 => Codec::Plain,
        1 => Codec::Zeros,
        3 => Codec::Lz4,
        _ => return Err(ContainerError::InvalidField("compressed block type")),
    };
    // A plain run longer than 2 GiB overflows this field, and the console does not look at it there.
    let phys_size = if codec == Codec::Lz4 {
        u64::try_from(i32::from_le_bytes(read_array::<4>(entry, 20)?))
            .map_err(|_| ContainerError::InvalidField("compressed block negative size"))?
    } else {
        0
    };
    Ok(Block {
        virt_offset: read_non_negative_i64(entry, 0, "compressed block negative offset")?,
        phys_offset: read_non_negative_i64(entry, 8, "compressed block negative offset")?,
        phys_size,
        codec,
    })
}

/// Blocks of the table and the size of the image.
fn parse_table(header: &[u8; 16], table: &[u8]) -> Result<(Vec<Block>, u64), ContainerError> {
    let count = parse_bktr_header(header)?;
    if count == 0 {
        return Ok((Vec::new(), 0));
    }
    let (per_node, sets, nodes_len, _) = query_node_and_entry_layout(ENTRY_SIZE, count)?;
    let size = read_non_negative_i64(table, 8, "compressed image negative size")?;
    let mut blocks: Vec<Block> = Vec::with_capacity(count);
    let leaves = table
        .get(nodes_len..)
        .ok_or(ContainerError::Overflow)?
        .as_chunks::<BKTR_NODE_SIZE>()
        .0;
    for (index, leaf) in leaves.iter().take(sets).enumerate() {
        let (in_leaf, _) = parse_leaf_node_header(leaf, index, per_node)?;
        let entries = leaf
            .get(BKTR_NODE_HEADER_SIZE..)
            .ok_or(ContainerError::Overflow)?
            .as_chunks::<ENTRY_SIZE>()
            .0;
        for entry in entries.iter().take(in_leaf) {
            let block = table_entry(entry)?;
            let ordered = blocks.last().map_or(block.virt_offset == 0, |prev| {
                prev.virt_offset < block.virt_offset
            });
            if !ordered || block.virt_offset >= size {
                return Err(ContainerError::InvalidField("compressed block order"));
            }
            blocks.push(block);
        }
    }
    if blocks.len() != count {
        return Err(ContainerError::InvalidField("compressed block count"));
    }
    Ok((blocks, size))
}

impl CompressedRomFsStorage {
    /// Opens the image that `stored`, the data level of the section, holds compressed.
    pub fn open(
        stored: Arc<dyn VirtualStorage>,
        info: &NcaCompressionInfo,
    ) -> Result<Self, ContainerError> {
        let len = usize::try_from(info.table_size).map_err(|_| ContainerError::Overflow)?;
        if len > MAX_BKTR_TABLE_BYTES {
            return Err(ContainerError::LimitExceeded {
                what: "compressed block table size",
                limit: MAX_BKTR_TABLE_BYTES,
                actual: len,
            });
        }
        let mut table = vec![0_u8; len];
        stored
            .read_at(info.table_offset, &mut table)
            .map_err(|_| ContainerError::OutOfBounds {
                offset: info.table_offset,
                size: info.table_size,
                limit: stored.size(),
            })?;
        let (blocks, size) = parse_table(&info.table_header, &table)?;
        Ok(Self {
            stored,
            size,
            blocks,
            recent: Mutex::new(VecDeque::with_capacity(CACHED_BLOCKS)),
        })
    }

    fn decompressed(&self, index: usize, block: Block, len: u64) -> Result<Arc<[u8]>, ResultCode> {
        let mut recent = self
            .recent
            .lock()
            .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        if let Some(at) = recent.iter().position(|(cached, _)| *cached == index)
            && let Some(hit) = recent.remove(at)
        {
            let bytes = Arc::clone(&hit.1);
            recent.push_back(hit);
            return Ok(bytes);
        }
        if len > MAX_BLOCK_BYTES || block.phys_size > MAX_BLOCK_BYTES {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        let to_usize = |v| usize::try_from(v).map_err(|_| ResultCode::FS_OUT_OF_RANGE);
        let mut packed = vec![0_u8; to_usize(block.phys_size)?];
        self.stored.read_at(block.phys_offset, &mut packed)?;
        let bytes: Arc<[u8]> = decompress_lz4_block(&packed, to_usize(len)?)
            .map_err(|_| ResultCode::FS_OUT_OF_RANGE)?
            .into();
        if recent.len() >= CACHED_BLOCKS {
            recent.pop_front();
        }
        recent.push_back((index, Arc::clone(&bytes)));
        Ok(bytes)
    }

    /// Reads the start of `dst` from the block that covers `offset`, and says how much it read.
    fn read_block(&self, offset: u64, dst: &mut [u8]) -> Result<usize, ResultCode> {
        const OUT: ResultCode = ResultCode::FS_OUT_OF_RANGE;
        let index = self
            .blocks
            .partition_point(|block| block.virt_offset <= offset)
            .checked_sub(1)
            .ok_or(OUT)?;
        let block = *self.blocks.get(index).ok_or(OUT)?;
        let end = self
            .blocks
            .get(index.saturating_add(1))
            .map_or(self.size, |next| next.virt_offset);
        let from = offset.checked_sub(block.virt_offset).ok_or(OUT)?;
        let left = usize::try_from(end.checked_sub(offset).ok_or(OUT)?).unwrap_or(usize::MAX);
        let len = dst.len().min(left);
        let part = dst.get_mut(..len).ok_or(OUT)?;
        match block.codec {
            Codec::Zeros => part.fill(0),
            Codec::Plain => {
                let at = block.phys_offset.checked_add(from).ok_or(OUT)?;
                self.stored.read_at(at, part)?;
            }
            Codec::Lz4 => {
                let bytes =
                    self.decompressed(index, block, end.saturating_sub(block.virt_offset))?;
                let from = usize::try_from(from).map_err(|_| OUT)?;
                part.copy_from_slice(bytes.get(from..from.saturating_add(len)).ok_or(OUT)?);
            }
        }
        Ok(len)
    }
}

impl VirtualStorage for CompressedRomFsStorage {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), ResultCode> {
        let len = u64::try_from(dst.len()).map_err(|_| ResultCode::FS_OUT_OF_RANGE)?;
        if offset.checked_add(len).is_none_or(|end| end > self.size) {
            return Err(ResultCode::FS_OUT_OF_RANGE);
        }
        let mut rest = dst;
        let mut at = offset;
        while !rest.is_empty() {
            let read = self.read_block(at, rest)?;
            if read == 0 {
                return Err(ResultCode::FS_OUT_OF_RANGE);
            }
            at = at.saturating_add(u64::try_from(read).unwrap_or(u64::MAX));
            rest = rest.get_mut(read..).unwrap_or_default();
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
mod tests {
    use super::*;
    use crate::container::bktr::BKTR_VERSION;
    use crate::container::nca::BKTR_MAGIC;
    use crate::services::romfs::MemoryStorage;

    /// LZ4 block with one run: `lead` as a literal, then copies of it at distance `lead.len()`.
    fn lz4_repeat(lead: [u8; 4], total: usize) -> Vec<u8> {
        // Match of `total - 4 - 5` bytes, then five literals to end the block, as LZ4 asks.
        let copies = total - 4 - 5;
        let mut out = vec![0x4F];
        out.extend_from_slice(&lead);
        out.extend_from_slice(&4_u16.to_le_bytes());
        let mut extra = copies - 4 - 15;
        while extra >= 255 {
            out.push(255);
            extra -= 255;
        }
        out.push(u8::try_from(extra).unwrap());
        out.push(0x50);
        out.extend((0..5).map(|i| lead[(total - 5 + i) % 4]));
        out
    }

    struct Fixture {
        stored: Vec<u8>,
        info: NcaCompressionInfo,
        image: Vec<u8>,
    }

    /// Stored blocks of each kind: 0x40 plain, 0x100 zeros, 0x1000 LZ4, 0x20 plain.
    fn fixture() -> Fixture {
        let plain: Vec<u8> = (0..0x40_u8).collect();
        let packed = lz4_repeat(*b"abcd", 0x1000);
        let tail = [0xEE_u8; 0x20];
        let mut stored = plain.clone();
        stored.extend_from_slice(&packed);
        let tail_at = stored.len() as u64;
        stored.extend_from_slice(&tail);

        let mut image = plain;
        image.extend_from_slice(&[0; 0x100]);
        image.extend(b"abcd".iter().copied().cycle().take(0x1000));
        image.extend_from_slice(&tail);

        let rows: [(u64, u64, u8, usize); 4] = [
            (0, 0, 0, 0x40),
            (0x40, 0, 1, 0),
            (0x140, 0x40, 3, packed.len()),
            (0x1140, tail_at, 0, 0x20),
        ];
        let mut table = vec![0_u8; 2 * BKTR_NODE_SIZE];
        table[4..8].copy_from_slice(&1_i32.to_le_bytes());
        table[8..16].copy_from_slice(&(image.len() as u64).to_le_bytes());
        let leaf = BKTR_NODE_SIZE;
        table[leaf + 4..leaf + 8].copy_from_slice(&4_i32.to_le_bytes());
        for (i, (virt, phys, kind, size)) in rows.into_iter().enumerate() {
            let at = leaf + BKTR_NODE_HEADER_SIZE + i * ENTRY_SIZE;
            table[at..at + 8].copy_from_slice(&virt.to_le_bytes());
            table[at + 8..at + 16].copy_from_slice(&phys.to_le_bytes());
            table[at + 16] = kind;
            table[at + 20..at + 24].copy_from_slice(&u32::try_from(size).unwrap().to_le_bytes());
        }
        let mut table_header = [0_u8; 16];
        table_header[..4].copy_from_slice(&BKTR_MAGIC);
        table_header[4..8].copy_from_slice(&BKTR_VERSION.to_le_bytes());
        table_header[8..12].copy_from_slice(&4_u32.to_le_bytes());
        let info = NcaCompressionInfo {
            table_offset: stored.len() as u64,
            table_size: table.len() as u64,
            table_header,
        };
        stored.extend_from_slice(&table);
        Fixture {
            stored,
            info,
            image,
        }
    }

    fn open(fixture: &Fixture) -> Result<CompressedRomFsStorage, ContainerError> {
        CompressedRomFsStorage::open(
            Arc::new(MemoryStorage::new(fixture.stored.clone())),
            &fixture.info,
        )
    }

    #[test]
    fn reads_plain_zero_and_lz4_blocks_whole_and_across_their_edges() {
        let fixture = fixture();
        let storage = open(&fixture).unwrap();
        assert_eq!(storage.size(), fixture.image.len() as u64);
        for (offset, len) in [
            (0, fixture.image.len()),
            (0x3E, 4),
            (0x13E, 8),
            (0x123, 0x77),
            (0x113E, 0x22),
            (fixture.image.len(), 0),
        ] {
            let mut read = vec![0x55; len];
            storage.read_at(offset as u64, &mut read).unwrap();
            assert_eq!(read, fixture.image[offset..offset + len], "{offset:#x}");
        }
        let mut past = [0; 2];
        assert_eq!(
            storage.read_at(fixture.image.len() as u64 - 1, &mut past),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
    }

    #[test]
    fn a_block_read_again_is_not_decompressed_again() {
        let fixture = fixture();
        let storage = open(&fixture).unwrap();
        let mut byte = [0; 1];
        for offset in 0x140..0x160 {
            storage.read_at(offset, &mut byte).unwrap();
        }
        assert_eq!(storage.recent.lock().unwrap().len(), 1);
    }

    #[test]
    fn corrupt_tables_and_blocks_are_errors() {
        let entry = |fixture: &Fixture, index: usize, field: usize| {
            usize::try_from(fixture.info.table_offset).unwrap()
                + BKTR_NODE_SIZE
                + BKTR_NODE_HEADER_SIZE
                + index * ENTRY_SIZE
                + field
        };
        let mut unknown = fixture();
        let at = entry(&unknown, 0, 16);
        unknown.stored[at] = 2;
        assert_eq!(
            open(&unknown).err(),
            Some(ContainerError::InvalidField("compressed block type"))
        );
        let mut unordered = fixture();
        let at = entry(&unordered, 1, 0);
        unordered.stored[at..at + 8].copy_from_slice(&0_u64.to_le_bytes());
        assert_eq!(
            open(&unordered).err(),
            Some(ContainerError::InvalidField("compressed block order"))
        );
        let mut outside = fixture();
        outside.info.table_offset += 1;
        assert!(matches!(
            open(&outside).err(),
            Some(ContainerError::OutOfBounds { .. })
        ));
        // The size of a stored block means something for a compressed one only: a run copied as it is
        // can pass 2 GiB, and its field then reads as negative.
        for (index, compressed) in [(0, false), (1, false), (2, true)] {
            let mut negative = fixture();
            let at = entry(&negative, index, 20);
            negative.stored[at..at + 4].copy_from_slice(&i32::MIN.to_le_bytes());
            let opened = open(&negative);
            if compressed {
                assert_eq!(
                    opened.err(),
                    Some(ContainerError::InvalidField(
                        "compressed block negative size"
                    ))
                );
            } else {
                assert_eq!(opened.unwrap().read_at(0, &mut [0; 0x10]), Ok(()));
            }
        }
        // A damaged block fails its own read only.
        let mut damaged = fixture();
        damaged.stored[0x40 + 5] = 0;
        damaged.stored[0x40 + 6] = 0;
        let storage = open(&damaged).unwrap();
        let mut read = [0; 0x10];
        assert_eq!(
            storage.read_at(0x140, &mut read),
            Err(ResultCode::FS_OUT_OF_RANGE)
        );
        assert_eq!(storage.read_at(0, &mut read), Ok(()));
    }
}
