//! A save state file gives back what went in, and says so when it cannot.

use viberden_state::file::{
    BLOCK_BYTES, Block, BlockKind, FileError, MAGIC, Picture, StateFileReader, StateFileWriter,
    StateInfo,
};

fn info() -> StateInfo {
    StateInfo {
        title: 0x0100_0000_0000_1000,
        name: "A game".to_owned(),
        version: "1.2.3".to_owned(),
        program_index: 2,
        build: "abcdef".to_owned(),
        memory_bytes: 4 << 30,
        saved_at: 1_800_000_000,
        // Larger than a block, and not all the same.
        picture: Some(Picture {
            width: 1024,
            height: 512,
            rgba: (0..1024_u32 * 512)
                .flat_map(|n| n.wrapping_mul(2_654_435_761).to_le_bytes())
                .collect(),
        }),
    }
}

fn file(state: &[u8], memory: &[u8]) -> Vec<u8> {
    let mut w = StateFileWriter::new(Vec::new(), &info()).unwrap();
    w.put_state(state).unwrap();
    w.put(&Block::pack(BlockKind::Memory, 0x4000, &[0; 512]).unwrap())
        .unwrap();
    w.put(&Block::pack(BlockKind::Memory, 0x8000, memory).unwrap())
        .unwrap();
    w.finish().unwrap()
}

#[test]
fn everything_comes_back() {
    let state: Vec<u8> = (0..BLOCK_BYTES + 77).map(|n| (n % 251) as u8).collect();
    let bytes = file(&state, &[7; 4096]);
    let (mut r, read) = StateFileReader::open(&bytes[..]).unwrap();
    assert_eq!(read, info());
    let (mut got, mut piece, mut memory) = (Vec::new(), Vec::new(), Vec::new());
    while let Some(block) = r.next_block().unwrap() {
        block.unpack(&mut piece).unwrap();
        match block.kind {
            BlockKind::State => {
                assert_eq!(block.address, got.len() as u64);
                got.extend_from_slice(&piece);
            }
            BlockKind::Memory => memory.push((block.address, piece.clone())),
            other => panic!("{other:?}"),
        }
    }
    assert!(got == state);
    assert_eq!(memory, [(0x4000, vec![0; 512]), (0x8000, vec![7; 4096])]);
}

fn read_all(bytes: &[u8]) -> Result<(), FileError> {
    let (mut r, _) = StateFileReader::open(bytes)?;
    let mut piece = Vec::new();
    while let Some(block) = r.next_block()? {
        block.unpack(&mut piece)?;
    }
    Ok(())
}

#[test]
fn a_file_that_was_cut_off_is_refused() {
    let bytes = file(b"state", &[1; 64]);
    read_all(&bytes).unwrap();
    // Without the last block, and in the middle of one.
    for cut in [24, 25, 36] {
        let short = &bytes[..bytes.len() - cut];
        assert!(
            matches!(read_all(short), Err(FileError::Damaged(_))),
            "{cut}"
        );
    }
}

#[test]
fn a_changed_byte_is_noticed() {
    let bytes = file(b"state", &[1; 64]);
    // Inside the packed memory, right before the last block.
    let mut other = bytes.clone();
    let at = other.len() - 27;
    other[at] ^= 1;
    assert!(matches!(read_all(&other), Err(FileError::Damaged(_))));
}

#[test]
fn another_file_is_not_a_state() {
    assert!(matches!(
        read_all(b"PK\x03\x04 something else"),
        Err(FileError::NotAState)
    ));
    assert!(matches!(read_all(&MAGIC[..7]), Err(FileError::NotAState)));
}

#[test]
fn a_block_has_a_limit() {
    let bytes = vec![0; BLOCK_BYTES + 1];
    assert!(Block::pack(BlockKind::Memory, 0, &bytes).is_err());
}
