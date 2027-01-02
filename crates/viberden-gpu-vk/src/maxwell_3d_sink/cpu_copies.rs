//! Copies of small images for the CPU, made as soon as the GPU has drawn them.
//!
//! Some games look at a pixel of a small image in every frame, like the one that tells which object
//! is under the cursor. Giving the memory back to the CPU stops everything that is queued. A copy
//! stops nothing: the image stays with the GPU, and the page ledger tells whether the copy is of
//! the last write.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_types::WorkSeq;

use super::image_stage::ImageStage;
use super::target_layers::PackedSurface;
use super::worker::{WorkerMsg, WorkerState};
use crate::maxwell_3d::{DirtySurfaceReadback, SurfaceList};
use crate::resident_surfaces::{FxHashMap, ResidentSurfaceKey};

/// Bytes of the largest image that is copied.
const MAX_BYTES: u64 = 0x1_0000;
/// Places of memory that are watched for images to copy.
const MAX_PLACES: usize = 16;
/// Copies in a row that nobody reads before they stop.
const MAX_UNREAD: u32 = 32;
/// Images with a copy before those that left the GPU are looked for.
pub(super) const MAX_COPIED: usize = 64;
/// How long the CPU waits for a copy before it asks for the memory itself.
const MAX_WAIT: Duration = Duration::from_millis(100);

/// Bytes of a copy and the physical address of each piece.
type Pieces = Vec<(u64, Vec<u8>)>;

/// A place where the CPU read an image that the GPU had drawn.
#[derive(Debug, Default)]
struct Place {
    unread: u32,
    last_use: u64,
}

#[derive(Debug)]
struct ImageCopy {
    /// Address of the place that it is of.
    place: u64,
    /// The last write that it has.
    written: WorkSeq,
    /// `None` while the GPU makes it.
    pieces: Option<Pieces>,
}

#[derive(Debug, Default)]
struct Table {
    places: FxHashMap<u64, Place>,
    copies: FxHashMap<u64, ImageCopy>,
    uses: u64,
}

/// What the CPU reads of images that stay on the GPU.
#[derive(Debug, Default)]
pub(super) struct CpuCopies {
    /// Whether there are any (`readback_eager`).
    enabled: bool,
    places: AtomicUsize,
    table: Mutex<Table>,
    arrived: Condvar,
    taken: AtomicU64,
    reads: AtomicU64,
}

impl CpuCopies {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }

    fn table(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn any(&self) -> bool {
        self.places.load(Ordering::Acquire) != 0
    }

    /// Copies made and reads that they answered.
    pub(super) fn counts(&self) -> (u64, u64) {
        (
            self.taken.load(Ordering::Relaxed),
            self.reads.load(Ordering::Relaxed),
        )
    }

    /// The CPU has read an image that the GPU had drawn at `key`.
    pub(super) fn want(&self, key: &ResidentSurfaceKey) {
        let bytes = key
            .phys_ranges
            .iter()
            .fold(0_u64, |sum, &(_, len)| sum.saturating_add(len));
        let Some(&(first, _)) = key.phys_ranges.first() else {
            return;
        };
        if !self.enabled || bytes > MAX_BYTES {
            return;
        }
        let mut table = self.table();
        table.uses = table.uses.saturating_add(1);
        let last_use = table.uses;
        let place = table.places.entry(first).or_default();
        place.unread = 0;
        place.last_use = last_use;
        if table.places.len() > MAX_PLACES
            && let Some(oldest) = table
                .places
                .iter()
                .min_by_key(|(_, place)| place.last_use)
                .map(|(&first, _)| first)
        {
            table.places.remove(&oldest);
            table.copies.retain(|_, copy| copy.place != oldest);
        }
        self.places.store(table.places.len(), Ordering::Release);
        drop(table);
        self.arrived.notify_all();
    }

    fn wants(&self, first: u64) -> bool {
        self.any() && self.table().places.contains_key(&first)
    }

    /// A copy of `image_id` as `written` left it is about to be made. `false` if nobody wants it.
    fn ask(&self, image_id: u64, first: u64, written: WorkSeq) -> bool {
        let mut table = self.table();
        table
            .copies
            .retain(|&id, copy| copy.place != first && id != image_id);
        let wanted = match table.places.get_mut(&first) {
            Some(place) => {
                place.unread = place.unread.saturating_add(1);
                place.unread <= MAX_UNREAD
            }
            None => false,
        };
        if wanted {
            table.copies.insert(
                image_id,
                ImageCopy {
                    place: first,
                    written,
                    pieces: None,
                },
            );
        } else {
            table.places.remove(&first);
            self.places.store(table.places.len(), Ordering::Release);
        }
        drop(table);
        self.arrived.notify_all();
        wanted
    }

    /// The copy that was asked for, or `None` if there will be none.
    fn put(&self, image_id: u64, written: WorkSeq, pieces: Option<Pieces>) {
        let mut table = self.table();
        if let Some(copy) = table.copies.get_mut(&image_id)
            && copy.written == written
        {
            if pieces.is_some() {
                copy.pieces = pieces;
                self.taken.fetch_add(1, Ordering::Relaxed);
            } else {
                table.copies.remove(&image_id);
            }
        }
        drop(table);
        self.arrived.notify_all();
    }

    /// Whether a copy that was asked for has neither come nor been given up.
    #[cfg(test)]
    pub(super) fn is_coming(&self, image_id: u64, written: WorkSeq) -> bool {
        self.table()
            .copies
            .get(&image_id)
            .is_some_and(|copy| copy.written == written && copy.pieces.is_none())
    }

    /// The images are gone, and with them the copies on their way.
    pub(super) fn drop_copies(&self) {
        self.table().copies.clear();
        self.arrived.notify_all();
    }

    /// Reads bytes of `image_id` as `written` left it.
    pub(super) fn read(&self, image_id: u64, written: WorkSeq, paddr: u64, dst: &mut [u8]) -> bool {
        let mut table = self.table();
        let Table { places, copies, .. } = &mut *table;
        let Some(copy) = copies.get(&image_id) else {
            return false;
        };
        let bytes = copy.pieces.iter().flatten().find_map(|(start, bytes)| {
            let from = usize::try_from(paddr.checked_sub(*start)?).ok()?;
            bytes.get(from..from.checked_add(dst.len())?)
        });
        let Some(bytes) = bytes.filter(|_| copy.written == written) else {
            return false;
        };
        if let Some(place) = places.get_mut(&copy.place) {
            place.unread = 0;
        }
        dst.copy_from_slice(bytes);
        self.reads.fetch_add(1, Ordering::Relaxed);
        true
    }

    /// Waits for the copy of `image_id` as `written` (or a newer write that superseded it in the
    /// page ledger) left it, if it is on its way, and tells whether it is there.
    pub(super) fn wait(&self, image_id: u64, written: WorkSeq) -> bool {
        let of_write = |table: &Table| {
            table
                .copies
                .get(&image_id)
                .filter(|copy| copy.written >= written)
                .map(|copy| copy.pieces.is_some())
        };
        let (table, _) = self
            .arrived
            .wait_timeout_while(self.table(), MAX_WAIT, |table| {
                of_write(table) == Some(false)
            })
            .unwrap_or_else(PoisonError::into_inner);
        of_write(&table) == Some(true)
    }
}

/// What the thread of the commands knows of the images that the CPU reads.
#[derive(Debug, Default)]
pub(super) struct DrawnForCpu {
    /// Images drawn since the last end of a submit: `(image, address, last write)`.
    drawn: Vec<(u64, u64, WorkSeq)>,
    /// Images with a copy. The next draw to one has to tell the ledger, although the GPU has the
    /// memory already, so that the copy stops being of the last write.
    pub(super) copied: Vec<u64>,
}

impl ImageStage {
    /// Tells the ledger that the GPU has written `image_id` at `key`.
    pub(super) fn mark_written(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        bus.mark_gpu_image_producer_ranges(image_id, phys_ranges, work_seq)?;
        if self.dirty_ssbos.count() > 0 && self.dirty_ssbos.overlaps_phys(phys_ranges) {
            if self.perf.timing_enabled() {
                self.perf
                    .d2i_img_on_dirty_ssbo_rt
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.dirty_ssbo_surface_overlap_gen
                .fetch_add(1, Ordering::Release);
        }
        self.note_written(image_id, phys_ranges, work_seq);
        Ok(())
    }

    /// Marks `marks` and discards `discards` atomically under one coherence gate lock when more
    /// than one ledger mutation is needed, preserving `mark_written` / `discard_written` side
    /// effects.
    pub(super) fn mark_and_discard_written_batch(
        &mut self,
        marks: &[(u64, std::sync::Arc<[(u64, u64)]>)],
        discards: &[u64],
        work_seqs: &mut super::data_stage::ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if marks.is_empty() && discards.is_empty() {
            return Ok(());
        }
        if discards.is_empty() && marks.len() == 1 {
            if let Some((img_id, phys)) = marks.first() {
                let work_seq = work_seqs.next()?;
                self.mark_written(*img_id, phys, work_seq, bus)?;
            }
            return Ok(());
        }
        if marks.is_empty() {
            let _ = bus.discard_gpu_image_producers_batch(discards);
            if !self.drawn_for_cpu.drawn.is_empty() {
                self.drawn_for_cpu
                    .drawn
                    .retain(|&(id, ..)| !discards.contains(&id));
            }
            return Ok(());
        }
        let work_seq = work_seqs.next()?;
        let mut stack_marks: [(u64, &[(u64, u64)], bool); 12] = [(0, &[], false); 12];
        let mut heap_marks: Vec<(u64, &[(u64, u64)], bool)> = Vec::new();
        let mark_slice: &[(u64, &[(u64, u64)], bool)] = if marks.len() <= stack_marks.len() {
            for (slot, (img_id, phys)) in stack_marks.iter_mut().zip(marks.iter()) {
                *slot = (*img_id, phys.as_ref(), false);
            }
            stack_marks.get(..marks.len()).unwrap_or(&[])
        } else {
            heap_marks.extend(
                marks
                    .iter()
                    .map(|(img_id, phys)| (*img_id, phys.as_ref(), false)),
            );
            heap_marks.as_slice()
        };
        bus.mark_and_trim_gpu_image_producers_batch(mark_slice, &[], discards, work_seq)?;
        let check_ssbos = self.dirty_ssbos.count() > 0;
        let mut overlapped_ssbo = false;
        for (img_id, phys) in marks {
            if check_ssbos && self.dirty_ssbos.overlaps_phys(phys) {
                if self.perf.timing_enabled() {
                    self.perf
                        .d2i_img_on_dirty_ssbo_rt
                        .fetch_add(1, Ordering::Relaxed);
                }
                overlapped_ssbo = true;
            }
            self.note_written(*img_id, phys, work_seq);
        }
        if overlapped_ssbo {
            self.dirty_ssbo_surface_overlap_gen
                .fetch_add(1, Ordering::Release);
        }
        if !discards.is_empty() && !self.drawn_for_cpu.drawn.is_empty() {
            self.drawn_for_cpu
                .drawn
                .retain(|&(id, ..)| !discards.contains(&id));
        }
        Ok(())
    }

    /// Remembers to copy `image_id` for the CPU, if it reads the images at this place.
    pub(super) fn note_written(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
    ) {
        self.drawn_for_cpu.copied.retain(|&id| id != image_id);
        if let Some(&(first, _)) = phys_ranges.first()
            && self.cpu_copies.wants(first)
        {
            self.drawn_for_cpu.drawn.retain(|&(id, ..)| id != image_id);
            self.drawn_for_cpu.drawn.push((image_id, first, work_seq));
        }
    }

    /// Takes back [`Self::mark_written`].
    pub(super) fn discard_written(&mut self, image_id: u64, bus: &mut dyn GpuMemoryBus) {
        // One that was not marked yet has nothing to discard.
        let _ = bus.discard_gpu_image_producer(image_id);
        self.drawn_for_cpu.drawn.retain(|&(id, ..)| id != image_id);
    }

    /// Advances `work_seq` on an already GPU-dirty resident surface without bumping write epochs
    /// when its pages are still `NoAccess`, keeping CPU-copy invalidation and dirty-SSBO overlap
    /// tracking intact.
    pub(super) fn advance_written(
        &mut self,
        image_id: u64,
        phys_ranges: &[(u64, u64)],
        work_seq: WorkSeq,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        bus.advance_gpu_image_producer_work_seq(image_id, phys_ranges, work_seq)?;
        if self.dirty_ssbos.count() > 0 && self.dirty_ssbos.overlaps_phys(phys_ranges) {
            if self.perf.timing_enabled() {
                self.perf
                    .d2i_img_on_dirty_ssbo_rt
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.dirty_ssbo_surface_overlap_gen
                .fetch_add(1, Ordering::Release);
        }
        self.note_written(image_id, phys_ranges, work_seq);
        Ok(())
    }

    /// Tells the ledger of a new write to those of `keys` that have a copy, among `surfaces`, which
    /// may be newer than the mirror.
    pub(super) fn mark_written_again<'k>(
        &mut self,
        keys: impl IntoIterator<Item = &'k ResidentSurfaceKey>,
        surfaces: &SurfaceList,
        work_seqs: &mut super::data_stage::ImageWorkSeqBudget,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if self.drawn_for_cpu.copied.is_empty() {
            return Ok(());
        }
        let mut stack: [Option<(u64, std::sync::Arc<[(u64, u64)]>)>; 10] =
            std::array::from_fn(|_| None);
        let mut stack_len = 0usize;
        let mut overflow: Vec<(u64, std::sync::Arc<[(u64, u64)]>)> = Vec::new();
        {
            let surfaces = self.mirror.surfaces(surfaces);
            for key in keys {
                if let Some(s) = surfaces.get(key)
                    && s.dirty_on_gpu
                    && self.drawn_for_cpu.copied.contains(&s.image_id)
                {
                    let entry = (s.image_id, s.key.rows());
                    if let Some(slot) = stack.get_mut(stack_len) {
                        *slot = Some(entry);
                        stack_len = stack_len.saturating_add(1);
                    } else {
                        overflow.push(entry);
                    }
                }
            }
        }
        for slot in stack.iter_mut().take(stack_len) {
            if let Some((image_id, phys_ranges)) = slot.take() {
                let work_seq = work_seqs.next()?;
                self.advance_written(image_id, &phys_ranges, work_seq, bus)?;
            }
        }
        for (image_id, phys_ranges) in overflow {
            let work_seq = work_seqs.next()?;
            self.advance_written(image_id, &phys_ranges, work_seq, bus)?;
        }
        Ok(())
    }

    /// Whether any watched CPU-read surface was drawn and has not yet had its async copy asked.
    #[inline]
    pub(super) fn has_drawn_for_cpu(&self) -> bool {
        !self.drawn_for_cpu.drawn.is_empty()
    }

    /// Asks for the copies of what this submit has drawn.
    pub(super) fn ask_for_cpu_copies(&mut self) -> Result<(), GpuExecError> {
        if self.drawn_for_cpu.drawn.is_empty() {
            return Ok(());
        }
        let drawn = std::mem::take(&mut self.drawn_for_cpu.drawn);
        let images: Vec<_> = drawn
            .into_iter()
            .filter(|&(id, first, written)| self.cpu_copies.ask(id, first, written))
            .map(|(id, _, written)| (id, written))
            .collect();
        if images.is_empty() {
            return Ok(());
        }
        self.sync_mirror_forgets();
        let is_mirror_current = self.cached_mirror_epoch != 0
            && self.cached_mirror_epoch == self.mirror_epoch.load(Ordering::Acquire);
        let copied = &mut self.drawn_for_cpu.copied;
        // An image that is missing from an old mirror may well be there.
        if copied.len() > MAX_COPIED && is_mirror_current {
            copied.retain(|&id| self.mirror.is_drawn(id));
        }
        copied.extend(images.iter().map(|&(id, _)| id));
        self.send_async_worker_msg(WorkerMsg::CopyForCpu(images))
    }
}

impl WorkerState {
    pub(super) fn copy_for_cpu(&mut self, images: &[(u64, WorkSeq)]) {
        let asked = self
            .session
            .as_mut()
            .map(|session| session.copy_surfaces_for_cpu(images));
        match asked {
            Some(Ok(missing)) => {
                for (image_id, written) in missing {
                    self.cpu_copies.put(image_id, written, None);
                }
            }
            failed => {
                for &(image_id, written) in images {
                    self.cpu_copies.put(image_id, written, None);
                }
                if let Some(Err(err)) = failed {
                    self.async_error.record(|| err.to_string());
                }
            }
        }
        self.sync_resident_batch_flushes();
    }

    pub(super) fn has_cpu_copies_coming(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(crate::maxwell_3d::Maxwell3dVkSession::has_cpu_copies_coming)
    }

    /// Hands the copies over that the GPU has made.
    pub(super) fn finish_cpu_copies(&mut self) {
        if !self.has_cpu_copies_coming() {
            return;
        }
        let Some(session) = self.session.as_mut() else {
            return;
        };
        let turing_gob_swap = self.config.turing_gob_swap;
        for (written, readback) in session.take_finished_cpu_copies() {
            let image_id = readback.image_id;
            let pieces = pieces_of(&readback, turing_gob_swap).ok();
            self.cpu_copies.put(image_id, written, pieces);
        }
    }
}

/// The bytes of a surface as guest memory has them, by physical address.
fn pieces_of(
    readback: &DirtySurfaceReadback,
    turing_gob_swap: bool,
) -> Result<Pieces, GpuExecError> {
    let packed = PackedSurface::new(readback, turing_gob_swap)?;
    Ok(joined(&packed.writes()))
}

/// Joins what follows without a gap: a page may hold the end of one layer and the start of the next.
fn joined(writes: &[(u64, &[u8])]) -> Pieces {
    let mut pieces = Pieces::new();
    for &(start, bytes) in writes {
        match pieces.last_mut() {
            Some((first, piece)) if first.saturating_add(piece.len() as u64) == start => {
                piece.extend_from_slice(bytes);
            }
            _ => pieces.push((start, bytes.to_vec())),
        }
    }
    pieces
}

#[cfg(test)]
mod tests {
    use super::super::surface_mirror::tests::surface;
    use super::*;

    const FIRST: WorkSeq = WorkSeq::new(5);
    const SECOND: WorkSeq = WorkSeq::new(6);

    fn wanted(places: impl IntoIterator<Item = u64>) -> CpuCopies {
        let copies = CpuCopies::new(true);
        for place in places {
            copies.want(&surface(1, &[(place, 8)], true).key);
        }
        copies
    }

    #[test]
    fn pieces_that_touch_are_one() {
        let writes: [(u64, &[u8]); 4] = [(16, &[1, 2]), (18, &[3]), (20, &[4]), (4, &[5])];
        let pieces = [(16, vec![1, 2, 3]), (20, vec![4]), (4, vec![5])];
        assert_eq!(joined(&writes), pieces);
    }

    #[test]
    fn a_copy_answers_only_for_the_write_and_the_bytes_that_it_has() {
        let copies = wanted([0x1000]);
        assert!(copies.ask(7, 0x1000, FIRST));
        let mut dst = [0; 2];
        assert!(!copies.read(7, FIRST, 0x1000, &mut dst), "not there yet");
        copies.put(7, SECOND, Some(vec![(0x1000, vec![9; 8])]));
        assert!(!copies.read(7, SECOND, 0x1000, &mut dst), "nobody asked");
        let pieces = vec![(0x1000, vec![1, 2, 3]), (0x3000, vec![4, 5])];
        copies.put(7, FIRST, Some(pieces));
        assert_eq!(copies.counts(), (1, 0));
        assert!(copies.wait(7, FIRST));
        assert!(!copies.wait(7, SECOND));
        for (at, there) in [(0x1001, Some([2, 3])), (0x3000, Some([4, 5]))]
            .into_iter()
            .chain([0xFFF, 0x1002, 0x2FFF, 0x3001].map(|at| (at, None)))
        {
            let read = copies.read(7, FIRST, at, &mut dst);
            assert_eq!(read.then_some(dst), there, "{at:#x}");
        }
        assert_eq!(copies.counts(), (1, 2));
        assert!(!copies.read(7, SECOND, 0x1000, &mut dst));
        assert!(!copies.read(8, FIRST, 0x1000, &mut dst));
    }

    #[test]
    fn who_waits_for_a_copy_hears_when_it_comes_and_when_it_does_not() {
        let copies = wanted([0x1000]);
        for (pieces, there) in [(Some(vec![(0x1000, vec![1; 8])]), true), (None, false)] {
            assert!(copies.ask(7, 0x1000, FIRST));
            std::thread::scope(|scope| {
                let waiter = scope.spawn(|| copies.wait(7, FIRST));
                copies.put(7, FIRST, pieces);
                assert_eq!(waiter.join().unwrap(), there);
            });
        }
        assert!(copies.ask(7, 0x1000, FIRST));
        assert!(!copies.wait(7, FIRST), "no longer than the limit");
        copies.drop_copies();
        assert_eq!(copies.table().copies.len(), 0);
    }

    #[test]
    fn copies_stop_when_nobody_reads_them() {
        let copies = wanted([0x1000]);
        let pieces = || Some(vec![(0x1000, vec![1; 8])]);
        for _ in 0..MAX_UNREAD {
            assert!(copies.ask(7, 0x1000, FIRST));
        }
        copies.put(7, FIRST, pieces());
        assert!(copies.read(7, FIRST, 0x1000, &mut [0; 8]));
        for _ in 0..MAX_UNREAD {
            assert!(copies.ask(7, 0x1000, FIRST));
        }
        assert!(copies.any() && copies.wants(0x1000));
        assert!(!copies.ask(7, 0x1000, FIRST));
        assert!(!copies.any() && !copies.wants(0x1000));
        assert!(copies.table().copies.is_empty());
    }

    #[test]
    fn only_the_places_read_last_and_of_small_images_are_watched() {
        let limit = u64::try_from(MAX_PLACES).unwrap();
        let copies = wanted(1..=limit);
        assert!(copies.ask(7, 2, FIRST));
        copies.want(&surface(1, &[(1, 8)], true).key);
        copies.want(&surface(1, &[(100, 8)], true).key);
        let watched = |place| copies.wants(place);
        assert!(watched(1) && watched(100) && !watched(2));
        assert_eq!(
            copies.table().copies.len(),
            0,
            "the copy goes with its place"
        );
        assert_eq!(copies.table().places.len(), MAX_PLACES);

        let copies = wanted([]);
        copies.want(&surface(1, &[(0, MAX_BYTES), (MAX_BYTES, 1)], true).key);
        copies.want(&surface(1, &[], true).key);
        assert!(!copies.any());
        copies.want(&surface(1, &[(0, MAX_BYTES)], true).key);
        assert!(copies.any());
        let off = CpuCopies::new(false);
        off.want(&surface(1, &[(0, 8)], true).key);
        assert!(!off.any());
    }
}
