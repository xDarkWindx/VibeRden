//! What one thread frees serves the others. Here no other test asks for the same sizes.

use std::alloc::{GlobalAlloc, Layout};
use std::collections::BTreeSet;
use std::sync::mpsc;

use viberden_alloc::{ByThread, LARGEST, bytes_from_system};

fn take(layout: Layout) -> usize {
    // SAFETY: no layout here is empty.
    let block = unsafe { ByThread.alloc(layout) };
    assert!(!block.is_null());
    block as usize
}

/// # Safety
/// `block` must come from [`take`] with the same layout, once.
unsafe fn give_back(block: usize, layout: Layout) {
    // SAFETY: as the caller says.
    unsafe { ByThread.dealloc(block as *mut u8, layout) };
}

#[test]
fn the_blocks_of_a_thread_that_ended_go_to_another() {
    // Blocks of this size come in pairs.
    let layout = Layout::from_size_align(LARGEST, 16).unwrap();
    let count = 8;
    let of_other = std::thread::spawn(move || {
        let blocks: BTreeSet<usize> = (0..count).map(|_| take(layout)).collect();
        for &block in &blocks {
            // SAFETY: each block is in the set once.
            unsafe { give_back(block, layout) };
        }
        blocks
    });
    let of_other = of_other.join().unwrap();
    assert_eq!(of_other.len(), count);
    let before = bytes_from_system();
    let mine: BTreeSet<usize> = (0..count).map(|_| take(layout)).collect();
    assert_eq!(mine, of_other);
    assert!(before >= count * LARGEST);
}

#[test]
fn a_thread_that_only_drops_blocks_leaves_them_to_others() {
    let layout = Layout::from_size_align(LARGEST / 2, 16).unwrap();
    let sent: Vec<usize> = (0..4).map(|_| take(layout)).collect();
    // Too few for a thread to give any away while it runs. The second leaves its blocks where those
    // of the first already are.
    for blocks in sent.chunks(2) {
        let blocks = blocks.to_vec();
        let dropper = std::thread::spawn(move || {
            for block in blocks {
                // SAFETY: each block is sent once.
                unsafe { give_back(block, layout) };
            }
        });
        dropper.join().unwrap();
    }
    let sent = BTreeSet::from_iter(sent);
    let mine: BTreeSet<usize> = (0..32).map(|_| take(layout)).collect();
    assert!(mine.is_superset(&sent));
}

#[test]
fn blocks_that_one_thread_makes_and_another_drops_are_used_again() {
    let layout = Layout::from_size_align(LARGEST / 4, 16).unwrap();
    let (send, inbox) = mpsc::sync_channel::<usize>(4);
    let mut places = BTreeSet::new();
    std::thread::scope(|scope| {
        scope.spawn(move || {
            for block in inbox {
                // SAFETY: each block is sent once.
                unsafe { give_back(block, layout) };
            }
        });
        for _ in 0..2_000 {
            let block = take(layout);
            let _ = places.insert(block);
            send.send(block).unwrap();
        }
        drop(send);
    });
    // Those on the way, and a few batches in the lists of both threads and on the shelf.
    assert!(places.len() < 60, "{}", places.len());
}

#[test]
fn a_block_that_moved_to_another_size_leaves_its_place() {
    let small = Layout::from_size_align(LARGEST / 16, 16).unwrap();
    let first = take(small);
    // SAFETY: `first` came with this layout, and the new size is not zero.
    let moved = unsafe { ByThread.realloc(first as *mut u8, small, LARGEST / 8) };
    assert!(!moved.is_null());
    assert_ne!(moved as usize, first);
    // This thread gets back what it gave last.
    assert_eq!(take(small), first);
}
