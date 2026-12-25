//! Blocks that are in use at the same time never overlap, on whatever threads they are made and
//! dropped.

#![expect(clippy::cast_possible_truncation, reason = "tests with small numbers")]

use std::alloc::{GlobalAlloc, Layout};
use std::sync::mpsc;

use super::{ALIGN, ByThread, CLASSES, LARGEST, batch_of, class_of};

fn bytes(size: usize) -> Layout {
    Layout::from_size_align(size, 8).unwrap()
}

/// A block whose bytes all say what they are.
struct Marked {
    at: *mut u8,
    layout: Layout,
    mark: u8,
}

// SAFETY: the block belongs to this value.
unsafe impl Send for Marked {}

impl Marked {
    fn new(layout: Layout, mark: u8) -> Self {
        // SAFETY: the tests ask for no empty blocks.
        let at = unsafe { ByThread.alloc(layout) };
        assert!(!at.is_null());
        assert_eq!(at.align_offset(layout.align()), 0);
        // SAFETY: the block has that many bytes.
        unsafe { at.write_bytes(mark, layout.size()) };
        Self { at, layout, mark }
    }

    fn check(&self, len: usize) {
        // SAFETY: the block has that many bytes, all written.
        let held = unsafe { std::slice::from_raw_parts(self.at, len) };
        assert!(held.iter().all(|&byte| byte == self.mark));
    }

    fn resize(&mut self, size: usize) {
        // SAFETY: the block came from `alloc` with this layout.
        self.at = unsafe { ByThread.realloc(self.at, self.layout, size) };
        assert!(!self.at.is_null());
        self.check(size.min(self.layout.size()));
        self.layout = Layout::from_size_align(size, self.layout.align()).unwrap();
        // SAFETY: the block has that many bytes.
        unsafe { self.at.write_bytes(self.mark, size) };
    }
}

impl Drop for Marked {
    fn drop(&mut self) {
        self.check(self.layout.size());
        // SAFETY: the block came from `alloc` with this layout.
        unsafe { ByThread.dealloc(self.at, self.layout) };
    }
}

#[test]
fn every_size_has_a_list_whose_blocks_are_large_enough_and_not_much_larger() {
    let mut last = (0, ALIGN);
    for size in 1..=LARGEST {
        let (class, block) = class_of(bytes(size)).unwrap();
        assert!(block >= size && block % ALIGN == 0, "{size}: {block}");
        assert!(block - size < ALIGN.max(size / 4 + 1), "{size}: {block}");
        // The lists are in the order of their sizes, and each has one size.
        if class == last.0 {
            assert_eq!(block, last.1);
        } else {
            assert_eq!(class, last.0 + 1);
            assert!(block > last.1);
            assert_eq!(last.1, size - 1);
        }
        last = (class, block);
        assert!(batch_of(block) >= 2);
    }
    assert_eq!(last, (CLASSES - 1, LARGEST));
    assert_eq!(class_of(bytes(LARGEST + 1)), None);
    assert_eq!(
        class_of(Layout::from_size_align(64, 2 * ALIGN).unwrap()),
        None
    );
}

#[test]
fn blocks_that_go_from_thread_to_thread_keep_their_bytes() {
    const ROUNDS: u32 = if cfg!(miri) { 300 } else { 40_000 };
    let threads = 4_usize;
    let (send, receive): (Vec<_>, Vec<_>) = (0..threads).map(|_| mpsc::channel::<Marked>()).unzip();
    std::thread::scope(|scope| {
        for (me, inbox) in receive.into_iter().enumerate() {
            let send = send.clone();
            scope.spawn(move || {
                let mut dice = me as u32 + 1;
                let mut roll = |sides: u32| {
                    dice = dice.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (dice >> 8) % sides
                };
                let mut held = Vec::new();
                for _ in 0..ROUNDS {
                    let most = [64, 1024, 2 * LARGEST as u32][roll(3) as usize % 3];
                    let align = 1 << roll(7);
                    let layout = Layout::from_size_align(1 + roll(most) as usize, align).unwrap();
                    let block = Marked::new(layout, roll(256) as u8);
                    match roll(4) {
                        0 => held.push(block),
                        1 => drop(block),
                        _ => {
                            // The other thread may be done.
                            let to = send.get(roll(threads as u32) as usize).unwrap();
                            let _ = to.send(block);
                        }
                    }
                    held.extend(inbox.try_iter());
                    while held.len() > 200 {
                        let at = roll(held.len() as u32) as usize;
                        let mut block = held.swap_remove(at);
                        if roll(3) == 0 {
                            block.resize(1 + roll(most) as usize);
                        }
                    }
                }
            });
        }
        drop(send);
    });
}

#[test]
fn zeroed_blocks_are_zero_after_others_used_them() {
    for size in [1, 40, 1024, 5000, LARGEST, LARGEST + 1] {
        let layout = bytes(size);
        for _ in 0..3 {
            drop(Marked::new(layout, 0xFF));
            // SAFETY: the size is not zero.
            let at = unsafe { ByThread.alloc_zeroed(layout) };
            let block = Marked {
                at,
                layout,
                mark: 0,
            };
            block.check(size);
        }
    }
}
