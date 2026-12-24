//! Storage buffers that the commands of a draw or a dispatch write and that stay on the GPU.
//!
//! The bytes a command may write are registered before the command is sent: from then on whoever
//! reads that memory finds out that the GPU has it.

use std::sync::Arc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_policy::ReadbackEagerMode;
use viberden_types::{ByteLen, GpuVAddr};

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
        // What came back until now did so before this write, and must not count as this one.
        self.ssbo_content_cache.sync_landed_ssbos(bus);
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
        let Some(entry_len) = self
            .ssbo_content_cache
            .mark_entry_gpu_dirty(entry_base, content_id)
        else {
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
        let mut missing = self.unregistered_pages(content_id, pages, exact);
        if missing.is_empty() {
            let Some(copies) = early_copies.as_deref_mut() else {
                return Ok(());
            };
            if self.number_registered_write(content_id, copies, bus)? {
                return Ok(());
            }
            missing.push(pages);
        }
        let write_seq = self.next_work_seq();
        let mut segments: Vec<(u64, u64, u64)> = Vec::new();
        let mut owned: Vec<Arc<[(u64, u64)]>> = Vec::new();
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
            if !phys.is_empty() {
                owned.push(phys);
            }
        }
        if segments.is_empty() {
            return Ok(());
        }
        // The index knows the bytes before memory traps on them: an access that traps looks for
        // them there.
        let (spans, exact_spans, index_gen) = self.dirty_ssbos.insert_dirty_spans(
            entry_base,
            content_id,
            write_seq.get(),
            &missing,
            &[exact],
            &segments,
        );
        for phys in &owned {
            bus.mark_gpu_image_producer_ranges(ssbo_producer_id(content_id), phys, write_seq)?;
        }
        self.follow_dirty_ssbo_gen(index_gen);
        self.local_dirty_ssbo_spans
            .insert(content_id, (spans, exact_spans));
        if let Some(copies) = early_copies {
            self.local_eager_submit_ws
                .insert(content_id, (self.submit_seq, write_seq.get()));
            ask_early_copy(copies, content_id, write_seq.get());
        }
        Ok(())
    }

    /// Parts of `pages` that the index does not hold yet. With none missing, it holds `exact` too.
    fn unregistered_pages(
        &mut self,
        content_id: u64,
        pages: (u64, u64),
        exact: (u64, u64),
    ) -> Vec<(u64, u64)> {
        if self.local_dirty_ssbo_gen != self.dirty_ssbos.mutation_gen() {
            self.forget_dirty_ssbo_copies(self.dirty_ssbos.mutation_gen());
        }
        let known = self
            .local_dirty_ssbo_spans
            .get(&content_id)
            .filter(|(known_pages, _)| covers(known_pages, pages))
            .map(|(_, known_exact)| covers(known_exact, exact));
        if known == Some(true) {
            return Vec::new();
        }
        let (live, live_exact) = self.dirty_ssbos.clone_dirty_and_exact_spans(content_id);
        let missing = subtract_dirty_spans(pages.0, pages.1, &live);
        if !missing.is_empty() {
            return missing;
        }
        let live_exact = if covers(&live_exact, exact) {
            live_exact
        } else {
            let Some((updated, index_gen)) =
                self.dirty_ssbos.add_exact_dirty_span(content_id, exact)
            else {
                // It landed in between.
                return vec![pages];
            };
            self.follow_dirty_ssbo_gen(index_gen);
            updated
        };
        self.local_dirty_ssbo_spans
            .insert(content_id, (live, live_exact));
        Vec::new()
    }

    /// Numbers a write over bytes that are registered, so an early copy of the bytes before it is
    /// not taken for them. Returns whether the buffer still is registered.
    fn number_registered_write(
        &mut self,
        content_id: u64,
        early_copies: &mut Vec<(u64, u64)>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        // Early copies land once every command of the submission was sent, so its writes can share
        // one number, unless a landing is under way.
        if !self.dirty_ssbos.early_landing_active()
            && let Some(&(submit_seq, write_seq)) = self.local_eager_submit_ws.get(&content_id)
            && submit_seq == self.submit_seq
        {
            ask_early_copy(early_copies, content_id, write_seq);
            return Ok(true);
        }
        let write_seq = self.next_work_seq();
        match self
            .dirty_ssbos
            .set_write_seq_if_early_landing(content_id, write_seq.get())
        {
            None => return Ok(false),
            Some(EarlyLandWriteSeqStatus::EarlyLandingActive(phys)) => {
                bus.advance_gpu_image_producer_work_seq(
                    ssbo_producer_id(content_id),
                    &phys,
                    write_seq,
                )?;
            }
            Some(EarlyLandWriteSeqStatus::Updated) => {
                self.local_eager_submit_ws
                    .insert(content_id, (self.submit_seq, write_seq.get()));
            }
        }
        ask_early_copy(early_copies, content_id, write_seq.get());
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
