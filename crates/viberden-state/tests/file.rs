//! A save state file gives back what went in, and says so when it cannot.

use std::io::Cursor;

use viberden_state::file::{
    BLOCK_BYTES, Block, BlockKind, FileError, MAGIC, Picture, StateFile, StateFileWriter, StateInfo,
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
    let input = &mut Cursor::new(&bytes);
    let file = StateFile::open(input).unwrap();
    assert_eq!(file.info, info());
    assert!(file.read_all(BlockKind::State, input).unwrap() == state);
    let (mut packed, mut piece, mut memory) = (Vec::new(), Vec::new(), Vec::new());
    // From the back: every block can be read by itself, into what another one left behind.
    for entry in file
        .blocks(BlockKind::Memory)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
    {
        StateFile::read(entry, input, &mut packed, &mut piece).unwrap();
        memory.push((entry.address, entry.is_zero(), piece.clone()));
    }
    let expected = [(0x8000, false, vec![7; 4096]), (0x4000, true, vec![0; 512])];
    assert_eq!(memory, expected);
}

fn read_all(bytes: &[u8]) -> Result<(), FileError> {
    let input = &mut Cursor::new(bytes);
    let file = StateFile::open(input)?;
    let (mut packed, mut piece) = (Vec::new(), Vec::new());
    for kind in [BlockKind::Info, BlockKind::State, BlockKind::Memory] {
        for entry in file.blocks(kind) {
            StateFile::read(entry, input, &mut packed, &mut piece)?;
        }
    }
    Ok(())
}

#[test]
fn a_file_that_was_cut_off_is_refused() {
    let bytes = file(b"state", &[1; 64]);
    read_all(&bytes).unwrap();
    for cut in [1, 8, 20, 21, 60, 200, bytes.len() - 8] {
        let short = &bytes[..bytes.len() - cut];
        assert!(
            matches!(read_all(short), Err(FileError::Damaged(_))),
            "{cut}"
        );
    }
}

#[test]
fn a_changed_byte_is_noticed_wherever_it_is() {
    let bytes = file(b"state", &[1; 64]);
    // The last kilobyte has blocks, the table and the place of the table.
    for at in (8..40).chain(bytes.len() - 1024..bytes.len()) {
        let mut other = bytes.clone();
        other[at] ^= 1;
        assert!(
            matches!(read_all(&other), Err(FileError::Damaged(_))),
            "{at}"
        );
    }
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
