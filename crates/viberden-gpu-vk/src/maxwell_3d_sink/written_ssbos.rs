//! Storage buffers that the commands of a draw or a dispatch write and that stay on the GPU.
//!
//! The bytes a command may write are registered before the command is sent: from then on whoever
//! reads that memory finds out that the GPU has it.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_policy::ReadbackEagerMode;
use viberden_types::{ByteLen, GpuVAddr, WorkSeq};

use super::VkMaxwell3dSink;
use super::dirty_records::PIECE_BYTES;
use super::dirty_ssbo::{EarlyLandWriteSeqStatus, ssbo_producer_id};
use crate::maxwell_3d::{EarlyCopy, SsboPart};
use crate::spans;

const PAGE_MASK: u64 = 0xFFF;

/// Bytes of a cached window that a command may write, counted from the base of the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WrittenRange {
    pub(super) entry_base: u64,
    pub(super) content_id: u64,
    pub(super) start: u64,
    pub(super) end: u64,
}

/// Adds `len` bytes at `offset` of a window, joined to a range of the same window that they touch.
pub(super) fn add_written_range(
    ranges: &mut Vec<WrittenRange>,
    entry_base: u64,
    content_id: u64,
    offset: u64,
    len: u64,
) {
    if len == 0 {
        return;
    }
    let end = offset.saturating_add(len.max(4));
    if let Some(known) = ranges
        .iter_mut()
        .find(|r| r.content_id == content_id && offset <= r.end && end >= r.start)
    {
        known.start = known.start.min(offset);
        known.end = known.end.max(end);
    } else {
        ranges.push(WrittenRange {
            entry_base,
            content_id,
            start: offset,
            end,
        });
    }
}

/// What the index does not hold yet of the bytes that a command writes.
#[derive(Debug, PartialEq, Eq)]
enum Unregistered {
    /// These parts of the pages, and any of the bytes.
    Pages(Vec<(u64, u64)>),
    /// Bytes that are here in memory. The index holds them by now, but memory does not know yet.
    Bytes(Arc<[(u64, u64)]>),
}

/// Those of the bytes at `all` that are not at `new`, both as places in memory with a length.
fn others(all: &[(u64, u64)], new: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let ends = |ranges: &[(u64, u64)]| -> Vec<(u64, u64)> {
        let end = |&(at, len): &(u64, u64)| (at, at.saturating_add(len));
        ranges.iter().map(end).collect()
    };
    let left = spans::without(&ends(all), &ends(new));
    (left.iter())
        .map(|&(at, end)| (at, end.saturating_sub(at)))
        .collect()
}

/// What the worker copies back early of the bytes that a command writes.
pub(super) struct EarlyPart<'a> {
    pub(super) copies: &'a mut Vec<EarlyCopy>,
    pub(super) spans: Vec<(u64, u64)>,
}

impl EarlyPart<'_> {
    /// Asks for it as of the write numbered `write_seq`.
    pub(super) fn ask(self, content_id: u64, write_seq: u64) {
        let mut known = self.copies.iter_mut();
        if let Some(known) = known.find(|copy| copy.part.content_id == content_id) {
            known.write_seq = known.write_seq.max(write_seq);
            spans::merge(&mut known.part.spans, &self.spans);
        } else {
            let spans = self.spans;
            let part = SsboPart { content_id, spans };
            self.copies.push(EarlyCopy { part, write_seq });
        }
    }
}

impl VkMaxwell3dSink {
    /// Registers `ranges` as bytes that only the GPU has. Lists in `early_copies` the pieces of them
    /// that are usually read, which the worker copies back without being asked.
    ///
    /// It runs before the command is sent, so a copy that the worker finishes early always meets
    /// the number of the last write.
    pub(super) fn register_written_ssbos(
        &mut self,
        ranges: &[WrittenRange],
        early_copies: &mut Vec<EarlyCopy>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        early_copies.clear();
        if ranges.is_empty() {
            return Ok(());
        }
        let copies_early = self.config.policies.readback_eager_mode() == ReadbackEagerMode::History;
        if copies_early && self.local_read_history_gen != self.dirty_ssbos.read_history_gen() {
            self.local_read_history_gen = self
                .dirty_ssbos
                .snapshot_active_read_history(&mut self.local_read_pieces);
        }
        for range in ranges {
            let spans = if copies_early {
                self.usually_read(range)
            } else {
                Vec::new()
            };
            let copies = &mut *early_copies;
            let early = (!spans.is_empty()).then_some(EarlyPart { copies, spans });
            self.register_written_range(*range, early, bus)?;
        }
        Ok(())
    }

    /// The pieces of `range` that were read while only the GPU had them, as spans of the window.
    pub(super) fn usually_read(&self, range: &WrittenRange) -> Vec<(u64, u64)> {
        let base = range.entry_base;
        let first = base.saturating_add(range.start) / PIECE_BYTES;
        let last = base.saturating_add(range.end.saturating_sub(1)) / PIECE_BYTES;
        let place = |piece: u64| piece.saturating_mul(PIECE_BYTES).saturating_sub(base);
        let read = &self.local_read_pieces;
        let mut found: Vec<u64> = if read.len() as u64 <= last.saturating_sub(first) {
            let within = |piece: &&u64| (first..=last).contains(*piece);
            read.iter().filter(within).copied().collect()
        } else {
            (first..=last)
                .filter(|piece| read.contains(piece))
                .collect()
        };
        found.sort_unstable();
        let mut spans = Vec::new();
        for piece in found {
            spans::merge(
                &mut spans,
                &[(place(piece), place(piece.saturating_add(1)))],
            );
        }
        spans
    }

    fn register_written_range(
        &mut self,
        range: WrittenRange,
        mut early: Option<EarlyPart<'_>>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let WrittenRange {
            entry_base,
            content_id,
            ..
        } = range;
        let Some(entry_len) = self.ssbo_content_cache.window_len(entry_base, content_id) else {
            return Ok(());
        };
        let exact = (range.start.min(entry_len), range.end.min(entry_len));
        if exact.0 >= exact.1 {
            return Ok(());
        }
        // Memory is watched by whole pages, inside the window.
        let first = entry_base.saturating_add(exact.0) & !PAGE_MASK;
        let last = entry_base.saturating_add(exact.1).saturating_add(PAGE_MASK) & !PAGE_MASK;
        let pages = (
            first.saturating_sub(entry_base),
            last.saturating_sub(entry_base).min(entry_len),
        );
        let missing = match self.unregistered(content_id, pages, exact) {
            Unregistered::Pages(missing) => missing,
            Unregistered::Bytes(phys) => {
                // A copy of an earlier write may come any time, also of a part that is not usually
                // read any more: without a number of its own this write would pass for that one.
                let copies_early =
                    self.config.policies.readback_eager_mode() == ReadbackEagerMode::History;
                if (phys.is_empty() && !copies_early)
                    || self.number_registered_write(content_id, pages, &phys, &mut early, bus)?
                {
                    (self.ssbo_content_cache).mark_entry_gpu_dirty(entry_base, content_id);
                    return Ok(());
                }
                vec![pages]
            }
        };
        let write_seq = self.next_work_seq();
        let mut segments: Vec<(u64, u64, u64)> = Vec::new();
        for &(start, end) in &missing {
            let Ok(phys) = self.phys_range_cache.resolve(
                GpuVAddr::new(entry_base.saturating_add(start)),
                ByteLen::new(end.saturating_sub(start)),
                bus,
            ) else {
                continue;
            };
            let mut at = start;
            for &(pa, len) in phys.iter() {
                segments.push((at, pa, len));
                at = at.saturating_add(len);
            }
        }
        if segments.is_empty() {
            return Ok(());
        }
        // The index knows the bytes before memory traps on them: an access that traps looks for
        // them there.
        let added = self.dirty_ssbos.insert_dirty_spans(
            entry_base,
            content_id,
            write_seq.get(),
            &missing,
            &[exact],
            &segments,
        );
        (self.ssbo_content_cache).mark_entry_gpu_dirty(entry_base, content_id);
        // Only these bytes: something else that is on the same page may be read and watched as if
        // the GPU had not written there.
        bus.mark_gpu_image_producer_ranges(
            ssbo_producer_id(content_id),
            &added.new_phys,
            write_seq,
        )?;
        if let Some(all) = &added.landing {
            // What was there before may be on its way to memory from before this write.
            bus.advance_gpu_image_producer_work_seq(
                ssbo_producer_id(content_id),
                &others(all, &added.new_phys),
                write_seq,
            )?;
        }
        self.follow_dirty_ssbo_gen(added.index_gens);
        self.local_dirty_ssbo_spans.insert(content_id, added.held);
        if let Some(early) = early {
            self.local_eager_submit_ws
                .insert(content_id, (self.submit_seq, write_seq.get()));
            early.ask(content_id, write_seq.get());
        }
        Ok(())
    }

    fn unregistered(
        &mut self,
        content_id: u64,
        pages: (u64, u64),
        exact: (u64, u64),
    ) -> Unregistered {
        if self.local_dirty_ssbo_gen != self.dirty_ssbos.mutation_gen() {
            self.forget_dirty_ssbo_copies(self.dirty_ssbos.mutation_gen());
        }
        let known = self.local_dirty_ssbo_spans.get(&content_id).is_some_and(
            |(known_pages, known_exact)| {
                spans::covers(known_pages, pages) && spans::covers(known_exact, exact)
            },
        );
        if known {
            return Unregistered::Bytes(Arc::from([]));
        }
        let (live, _) = self.dirty_ssbos.clone_dirty_and_exact_spans(content_id);
        let missing = spans::without(&[pages], &live);
        if !missing.is_empty() {
            return Unregistered::Pages(missing);
        }
        let Some(added) = self.dirty_ssbos.add_exact_dirty_span(content_id, exact) else {
            // It landed in between.
            return Unregistered::Pages(vec![pages]);
        };
        self.follow_dirty_ssbo_gen(added.index_gens);
        self.local_dirty_ssbo_spans.insert(content_id, added.held);
        Unregistered::Bytes(added.new_phys)
    }

    /// Numbers a write over bytes that are registered, so an early copy of the bytes before it is
    /// not taken for them. Memory does not know yet of those at `new`. Returns whether `pages`, which
    /// the write is on, are still registered.
    fn number_registered_write(
        &mut self,
        content_id: u64,
        pages: (u64, u64),
        new: &[(u64, u64)],
        early: &mut Option<EarlyPart<'_>>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        // Whoever read these bytes from their page must look again.
        let mark_new = |write_seq: WorkSeq, bus: &mut dyn GpuMemoryBus| {
            if new.is_empty() {
                return Ok(());
            }
            bus.mark_gpu_image_producer_ranges(ssbo_producer_id(content_id), new, write_seq)
        };
        let ask = |early: &mut Option<EarlyPart<'_>>, write_seq: WorkSeq| {
            if let Some(early) = early.take() {
                early.ask(content_id, write_seq.get());
            }
        };
        // Early copies land once every command of the submission was sent, so its writes can share
        // one number, unless a landing is under way.
        if !self.dirty_ssbos.early_landing_active()
            && let Some(&(submit_seq, write_seq)) = self.local_eager_submit_ws.get(&content_id)
            && submit_seq == self.submit_seq
        {
            let write_seq = WorkSeq::new(write_seq);
            mark_new(write_seq, bus)?;
            ask(early, write_seq);
            return Ok(true);
        }
        let write_seq = self.next_work_seq();
        let status =
            (self.dirty_ssbos).set_write_seq_if_early_landing(content_id, pages, write_seq.get());
        if status.is_some() {
            mark_new(write_seq, bus)?;
        }
        match status {
            None => return Ok(false),
            // Those at `new` have the number by now, and memory takes it once for a byte.
            Some(EarlyLandWriteSeqStatus::EarlyLandingActive(phys)) => {
                bus.advance_gpu_image_producer_work_seq(
                    ssbo_producer_id(content_id),
                    &others(&phys, new),
                    write_seq,
                )?;
            }
            Some(EarlyLandWriteSeqStatus::Updated) => {}
        }
        self.local_eager_submit_ws
            .insert(content_id, (self.submit_seq, write_seq.get()));
        ask(early, write_seq);
        Ok(true)
    }

    /// Takes note that a change from here took the index from generation `before` to `after`. If
    /// somebody else changed it as well, what is known of it here no longer counts.
    pub(super) fn follow_dirty_ssbo_gen(&mut self, (before, after): (u64, u64)) {
        if self.local_dirty_ssbo_gen == before {
            self.local_dirty_ssbo_gen = after;
        } else {
            self.forget_dirty_ssbo_copies(after);
        }
    }

    fn forget_dirty_ssbo_copies(&mut self, index_gen: u64) {
        self.local_dirty_ssbo_spans.clear();
        self.local_eager_submit_ws.clear();
        self.local_dirty_ssbo_gen = index_gen;
    }
}
