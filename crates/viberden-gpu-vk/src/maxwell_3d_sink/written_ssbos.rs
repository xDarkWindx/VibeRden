//! Storage buffers that the commands of a draw or a dispatch write and that stay on the GPU.
//!
//! The bytes a command may write are registered before the command is sent: from then on whoever
//! reads that memory finds out that the GPU has it.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_policy::ReadbackEagerMode;
use viberden_types::{ByteLen, GpuVAddr, WorkSeq};

use super::VkMaxwell3dSink;
use super::dirty_ssbo::{EarlyLandWriteSeqStatus, ssbo_producer_id, subtract_dirty_spans};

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

fn covers(spans: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    spans.iter().any(|&(s, e)| start >= s && end <= e)
}

/// Asks for an early copy of `content_id` as of the write numbered `write_seq`.
fn ask_early_copy(ids: &mut Vec<(u64, u64)>, content_id: u64, write_seq: u64) {
    if let Some(known) = ids.iter_mut().find(|(id, _)| *id == content_id) {
        known.1 = known.1.max(write_seq);
    } else {
        ids.push((content_id, write_seq));
    }
}

impl VkMaxwell3dSink {
    /// Registers `ranges` as bytes that only the GPU has. Lists in `early_copies` the buffers that
    /// the CPU usually reads, which the worker copies back without being asked.
    ///
    /// It runs before the command is sent, so a copy that the worker finishes early always meets
    /// the number of the last write.
    pub(super) fn register_written_ssbos(
        &mut self,
        ranges: &[WrittenRange],
        early_copies: &mut Vec<(u64, u64)>,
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
                .snapshot_active_read_history(&mut self.local_read_history_bases);
        }
        for range in ranges {
            let early = copies_early && self.local_read_history_bases.contains(&range.entry_base);
            self.register_written_range(*range, early.then_some(&mut *early_copies), bus)?;
        }
        Ok(())
    }

    fn register_written_range(
        &mut self,
        range: WrittenRange,
        mut early_copies: Option<&mut Vec<(u64, u64)>>,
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
                let copies = early_copies.as_deref_mut();
                if (phys.is_empty() && copies.is_none())
                    || self.number_registered_write(content_id, &phys, copies, bus)?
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
        self.follow_dirty_ssbo_gen(added.index_gen);
        self.local_dirty_ssbo_spans.insert(content_id, added.held);
        if let Some(copies) = early_copies {
            self.local_eager_submit_ws
                .insert(content_id, (self.submit_seq, write_seq.get()));
            ask_early_copy(copies, content_id, write_seq.get());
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
            |(known_pages, known_exact)| covers(known_pages, pages) && covers(known_exact, exact),
        );
        if known {
            return Unregistered::Bytes(Arc::from([]));
        }
        let (live, _) = self.dirty_ssbos.clone_dirty_and_exact_spans(content_id);
        let missing = subtract_dirty_spans(pages.0, pages.1, &live);
        if !missing.is_empty() {
            return Unregistered::Pages(missing);
        }
        let Some(added) = self.dirty_ssbos.add_exact_dirty_span(content_id, exact) else {
            // It landed in between.
            return Unregistered::Pages(vec![pages]);
        };
        self.follow_dirty_ssbo_gen(added.index_gen);
        self.local_dirty_ssbo_spans.insert(content_id, added.held);
        Unregistered::Bytes(added.new_phys)
    }

    /// Numbers a write over bytes that are registered, so an early copy of the bytes before it is
    /// not taken for them. Memory does not know yet of those at `new`. Returns whether the buffer is
    /// still registered.
    fn number_registered_write(
        &mut self,
        content_id: u64,
        new: &[(u64, u64)],
        early_copies: Option<&mut Vec<(u64, u64)>>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        // Whoever read these bytes from their page must look again.
        let mark_new = |write_seq: WorkSeq, bus: &mut dyn GpuMemoryBus| {
            if new.is_empty() {
                return Ok(());
            }
            bus.mark_gpu_image_producer_ranges(ssbo_producer_id(content_id), new, write_seq)
        };
        let ask = |write_seq: WorkSeq| {
            if let Some(copies) = early_copies {
                ask_early_copy(copies, content_id, write_seq.get());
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
            ask(write_seq);
            return Ok(true);
        }
        let write_seq = self.next_work_seq();
        let status = (self.dirty_ssbos).set_write_seq_if_early_landing(content_id, write_seq.get());
        if status.is_some() {
            mark_new(write_seq, bus)?;
        }
        match status {
            None => return Ok(false),
            // Every byte of the record, those at `new` too.
            Some(EarlyLandWriteSeqStatus::EarlyLandingActive(phys)) => {
                bus.advance_gpu_image_producer_work_seq(
                    ssbo_producer_id(content_id),
                    &phys,
                    write_seq,
                )?;
            }
            Some(EarlyLandWriteSeqStatus::Updated) => {}
        }
        self.local_eager_submit_ws
            .insert(content_id, (self.submit_seq, write_seq.get()));
        ask(write_seq);
        Ok(true)
    }

    /// Takes note that the index changed to `index_gen`. If somebody else changed it as well, what
    /// is known of it here no longer counts.
    fn follow_dirty_ssbo_gen(&mut self, index_gen: u64) {
        if self.local_dirty_ssbo_gen == index_gen
            || self.local_dirty_ssbo_gen.wrapping_add(1) == index_gen
        {
            self.local_dirty_ssbo_gen = index_gen;
        } else {
            self.forget_dirty_ssbo_copies(index_gen);
        }
    }

    fn forget_dirty_ssbo_copies(&mut self, index_gen: u64) {
        self.local_dirty_ssbo_spans.clear();
        self.local_eager_submit_ws.clear();
        self.local_dirty_ssbo_gen = index_gen;
    }
}
