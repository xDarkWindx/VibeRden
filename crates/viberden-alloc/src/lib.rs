//! Memory for small blocks, from lists that each thread has for itself.
//!
//! The emulator makes and drops tens of thousands of small blocks per frame, and drops many of them
//! on another thread than the one that made them. The heap of the system takes a lock and searches
//! each time. Here a thread takes a block from its own list, and puts one back there, without
//! asking anybody. Only whole batches of blocks go from thread to thread.
//!
//! A batch never goes back to the system: the lists hold as much of each size as was once in use at
//! the same time. Blocks above [`LARGEST`] bytes, or with a stricter alignment than [`ALIGN`], come
//! from the system and go back to it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The largest block that comes from a list.
pub const LARGEST: usize = 32 * 1024;
/// The smallest block size step in a list.
pub const ALIGN: usize = 16;
/// The strictest alignment that a block from a list has.
pub const MAX_ALIGN: usize = 64;

/// Up to here there is a list for each multiple of [`ALIGN`], and four lists per doubling above.
const FINE: usize = 1024;
const FINE_CLASSES: usize = FINE / ALIGN;
const CLASSES: usize = FINE_CLASSES + 4 * (LARGEST / FINE).ilog2() as usize;

/// What a free block has in its first bytes.
struct Free {
    next: *mut Free,
    /// In the first block of a batch on a shelf, the first block of the batch after it.
    next_batch: *mut Free,
}
const _: () = assert!(size_of::<Free>() <= ALIGN && align_of::<Free>() <= ALIGN);
const _: () = assert!(MAX_ALIGN >= ALIGN && MAX_ALIGN.is_power_of_two());

/// The list and the size of the blocks for `layout`, or `None` if the system has them.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "size is bounded to LARGEST and rounded up to align <= MAX_ALIGN; past FINE ilog2 >= 10"
)]
const fn class_of(layout: Layout) -> Option<(usize, usize)> {
    let align = layout.align();
    let raw_size = layout.size();
    if align > MAX_ALIGN || raw_size > LARGEST {
        return None;
    }
    let size = if align > ALIGN {
        let min_size = if raw_size == 0 { align } else { raw_size };
        let rounded = (min_size + align - 1) & !(align - 1);
        if rounded > LARGEST {
            return None;
        }
        rounded
    } else {
        raw_size
    };
    if size <= FINE {
        let class = size.saturating_sub(1) / ALIGN;
        return Some((class, (class + 1) * ALIGN));
    }
    let doubling = (size - 1).ilog2() as usize;
    let quarter = ((size - 1) >> (doubling - 2)) & 3;
    let class = FINE_CLASSES + (doubling - FINE.ilog2() as usize) * 4 + quarter;
    Some((class, (5 + quarter) << (doubling - 2)))
}

/// How many blocks of `size` bytes go from thread to thread at once.
const fn batch_of(size: usize) -> usize {
    match LARGEST.checked_div(size) {
        Some(0 | 1) | None => 2,
        Some(count) if count > 64 => 64,
        Some(count) => count,
    }
}

/// The free blocks of one size that a thread has.
///
/// Keeps an `active` list of `0..batch` blocks plus a `spare` exact full batch (`batch` blocks)
/// for O(1) hysteresis and O(1) shelf handoff without walking the linked list via `cut()`.
struct List {
    head: Cell<*mut Free>,
    count: Cell<usize>,
    spare: Cell<*mut Free>,
}

struct Own {
    lists: [List; CLASSES],
    /// Whether the lists go to the shelves when the thread ends, or are about to be told so.
    leaves: Cell<bool>,
}

/// Puts the lists of a thread that ends on the shelves.
struct Leaver;

thread_local! {
    // Without a destructor: it can be used at any time, by the destructors of other values too.
    static OWN: Own = const {
        Own {
            lists: [const {
                List {
                    head: Cell::new(null_mut()),
                    count: Cell::new(0),
                    spare: Cell::new(null_mut()),
                }
            }; CLASSES],
            leaves: Cell::new(false),
        }
    };
    static LEAVER: Leaver = const { Leaver };
}

/// The free blocks of one size that no thread has.
struct Shelf {
    /// Batches of [`batch_of`] blocks.
    batches: *mut Free,
    /// Blocks of threads that ended, in one list of any length.
    loose: *mut Free,
}

// SAFETY: free blocks belong to whoever holds them, on any thread.
unsafe impl Send for Shelf {}

/// Cache-line padded shelf mutex so adjacent size classes never false-share across threads.
#[repr(align(64))]
struct PaddedShelf(Mutex<Shelf>);

static SHELVES: [PaddedShelf; CLASSES] = [const {
    PaddedShelf(Mutex::new(Shelf {
        batches: null_mut(),
        loose: null_mut(),
    }))
}; CLASSES];

/// Bytes that the lists and shelves got from the system, with those in use now.
static FROM_SYSTEM: AtomicUsize = AtomicUsize::new(0);

/// Bytes that small blocks took from the system so far, which stay with the program.
#[must_use]
pub fn bytes_from_system() -> usize {
    FROM_SYSTEM.load(Ordering::Relaxed)
}

fn shelf(class: usize) -> Option<MutexGuard<'static, Shelf>> {
    let shelf = SHELVES.get(class)?;
    // Nothing that holds the lock can panic, but a thread that panics allocates.
    Some(shelf.0.lock().unwrap_or_else(PoisonError::into_inner))
}

/// Ends the list that starts at `head` after `count` blocks, or where it ends before that. Returns
/// how many blocks it has now, and the rest.
///
/// # Safety
/// `head` must be the start of a list of free blocks that belongs to the caller, or null.
unsafe fn cut(head: *mut Free, count: usize) -> (usize, *mut Free) {
    let mut last = null_mut::<Free>();
    let mut next = head;
    let mut len = 0_usize;
    while len < count && !next.is_null() {
        last = next;
        // SAFETY: `next` is a block of the list.
        next = unsafe { (*next).next };
        len = len.saturating_add(1);
    }
    if !last.is_null() {
        // SAFETY: `last` is a block of the list.
        unsafe { (*last).next = null_mut() };
    }
    (len, next)
}

impl Shelf {
    /// A list of blocks and its length.
    fn take(&mut self, batch: usize) -> Option<(*mut Free, usize)> {
        let head = self.batches;
        if !head.is_null() {
            // SAFETY: a batch on the shelf belongs to the shelf.
            self.batches = unsafe { (*head).next_batch };
            return Some((head, batch));
        }
        let head = self.loose;
        // SAFETY: the loose blocks belong to the shelf.
        let (count, rest) = unsafe { cut(head, batch) };
        self.loose = rest;
        (count > 0).then_some((head, count))
    }

    /// Takes `head`, the start of a batch.
    ///
    /// # Safety
    /// `head` must start a list of [`batch_of`] free blocks that nobody else has.
    unsafe fn put_batch(&mut self, head: *mut Free) {
        // SAFETY: as the caller says.
        unsafe { (*head).next_batch = self.batches };
        self.batches = head;
    }

    /// Takes the list that starts at `head`, of any length.
    ///
    /// # Safety
    /// `head` must be the start of a list of free blocks that nobody else has, or null.
    unsafe fn put_loose(&mut self, head: *mut Free) {
        let mut last = head;
        while !last.is_null() {
            // SAFETY: `last` is a block of the list.
            let next = unsafe { (*last).next };
            if next.is_null() {
                // SAFETY: as above.
                unsafe { (*last).next = self.loose };
                self.loose = head;
            }
            last = next;
        }
    }
}

/// A list of new blocks from the system, or `None` if it has no memory.
#[expect(
    clippy::cast_ptr_alignment,
    reason = "each block starts at a multiple of ALIGN"
)]
fn new_batch(size: usize) -> Option<(*mut Free, usize)> {
    let batch = batch_of(size);
    let bytes = size.checked_mul(batch)?;
    let layout = Layout::from_size_align(bytes, MAX_ALIGN).ok()?;
    // SAFETY: `batch_of` is at least 2 and `size` at least `ALIGN`.
    let chunk = unsafe { System.alloc(layout) };
    if chunk.is_null() {
        return None;
    }
    FROM_SYSTEM.fetch_add(bytes, Ordering::Relaxed);
    let mut next = null_mut::<Free>();
    for at in (0..bytes).step_by(size).rev() {
        // SAFETY: `at` is within the chunk.
        let block = unsafe { chunk.add(at) }.cast::<Free>();
        let free = Free {
            next,
            next_batch: null_mut(),
        };
        // SAFETY: a block has at least `ALIGN` bytes and that alignment, as a multiple of it.
        unsafe { block.write(free) };
        next = block;
    }
    Some((next, batch))
}

/// Has the lists of this thread go to the shelves when it ends. It may allocate, so it comes before
/// anything is done to a list.
#[cold]
fn leave_later(leaves: &Cell<bool>) {
    leaves.set(true);
    let _ = LEAVER.try_with(|_| ());
}

impl List {
    fn pop(&self) -> *mut Free {
        let head = self.head.get();
        if !head.is_null() {
            // SAFETY: the blocks of the list are free and belong to this thread.
            self.head.set(unsafe { (*head).next });
            self.count.set(self.count.get().wrapping_sub(1));
        }
        head
    }

    /// Adds `block`, and returns how many there are.
    ///
    /// # Safety
    /// `block` must be a block of the size of this list that nobody uses any more.
    unsafe fn push(&self, block: *mut Free) -> usize {
        // SAFETY: as the caller says, so its bytes can be written.
        unsafe { (*block).next = self.head.get() };
        self.head.set(block);
        let count = self.count.get().wrapping_add(1);
        self.count.set(count);
        count
    }

    /// Fills the empty list and takes a block from it, or returns null if there is no memory.
    #[cold]
    fn refill(&self, class: usize, size: usize, leaves: &Cell<bool>) -> *mut Free {
        let spare = self.spare.get();
        if !spare.is_null() {
            self.spare.set(null_mut());
            self.head.set(spare);
            self.count.set(batch_of(size));
            return self.pop();
        }
        if !leaves.get() {
            leave_later(leaves);
            // That may have filled the list.
            let head = self.pop();
            if !head.is_null() {
                return head;
            }
        }
        let on_shelf = shelf(class).and_then(|mut shelf| shelf.take(batch_of(size)));
        let Some((head, count)) = on_shelf.or_else(|| new_batch(size)) else {
            return null_mut();
        };
        self.head.set(head);
        self.count.set(count);
        self.pop()
    }

    /// Moves a full active batch into `spare` in O(1), or pushes it directly to the shelf in O(1)
    /// when `spare` is already full — eliminating the O(batch) `cut()` walk on every handoff.
    #[cold]
    fn give_batch(&self, class: usize) {
        let head = self.head.replace(null_mut());
        self.count.set(0);
        if self.spare.get().is_null() {
            self.spare.set(head);
            return;
        }
        if let Some(mut shelf) = shelf(class) {
            // SAFETY: `head` contains exactly `batch_of(size)` blocks and is no longer in this list.
            unsafe { shelf.put_batch(head) };
        }
    }
}

impl Drop for Leaver {
    fn drop(&mut self) {
        OWN.with(|own| {
            for (class, list) in own.lists.iter().enumerate() {
                list.count.set(0);
                let head = list.head.replace(null_mut());
                let spare = list.spare.replace(null_mut());
                if (!head.is_null() || !spare.is_null())
                    && let Some(mut shelf) = shelf(class)
                {
                    if !spare.is_null() {
                        // SAFETY: `spare` is an exact full batch no longer owned by this thread.
                        unsafe { shelf.put_batch(spare) };
                    }
                    if !head.is_null() {
                        // SAFETY: the blocks are free and no longer in the list.
                        unsafe { shelf.put_loose(head) };
                    }
                }
            }
            // What the thread frees from here on stays in its lists for good. It is little.
        });
    }
}

/// The allocator, to be made the global one of a program.
#[derive(Debug, Clone, Copy, Default)]
pub struct ByThread;

// SAFETY: a block of a list is handed out once until it comes back, has at least the size asked for
// and the alignment `ALIGN`, and `class_of` finds the same list for the same layout. Everything else
// is what the system does. Nothing here panics.
unsafe impl GlobalAlloc for ByThread {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let Some((class, size)) = class_of(layout) else {
            // SAFETY: as the caller says.
            return unsafe { System.alloc(layout) };
        };
        OWN.with(|own| {
            let Some(list) = own.lists.get(class) else {
                return null_mut();
            };
            let block = list.pop();
            if block.is_null() {
                return list.refill(class, size, &own.leaves).cast();
            }
            block.cast()
        })
    }

    #[inline]
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        let Some((class, size)) = class_of(layout) else {
            // SAFETY: as the caller says; `alloc` got it from the system.
            return unsafe { System.dealloc(block, layout) };
        };
        OWN.with(|own| {
            // A thread may only ever free what others made.
            if !own.leaves.get() {
                leave_later(&own.leaves);
            }
            if let Some(list) = own.lists.get(class) {
                // SAFETY: `alloc` got it from a list of this size, and the caller gives it back.
                let count = unsafe { list.push(block.cast()) };
                if count >= batch_of(size) {
                    list.give_batch(class);
                }
            }
        });
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if class_of(layout).is_none() {
            // SAFETY: as the caller says.
            return unsafe { System.alloc_zeroed(layout) };
        }
        // SAFETY: as the caller says.
        let block = unsafe { self.alloc(layout) };
        if !block.is_null() {
            // SAFETY: the block has at least `layout.size()` bytes.
            unsafe { block.write_bytes(0, layout.size()) };
        }
        block
    }

    #[inline]
    unsafe fn realloc(&self, block: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let Ok(new) = Layout::from_size_align(size, layout.align()) else {
            return null_mut();
        };
        match (class_of(layout), class_of(new)) {
            // SAFETY: as the caller says; `alloc` got it from the system.
            (None, None) => unsafe { System.realloc(block, layout, size) },
            (Some((old, _)), Some((new, _))) if old == new => block,
            _ => {
                // SAFETY: the caller says that `size` is not zero.
                let to = unsafe { self.alloc(new) };
                if !to.is_null() {
                    // SAFETY: both blocks have that many bytes, and `to` is a new one.
                    unsafe { block.copy_to_nonoverlapping(to, layout.size().min(size)) };
                    // SAFETY: as the caller says.
                    unsafe { self.dealloc(block, layout) };
                }
                to
            }
        }
    }
}

#[cfg(test)]
mod tests;
