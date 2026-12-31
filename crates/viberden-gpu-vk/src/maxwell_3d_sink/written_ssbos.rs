//! Storage buffers that the commands of a draw or a dispatch write and that stay on the GPU.
//!
//! The bytes a command may write are registered before the command is sent: from then on whoever
//! reads that memory finds out that the GPU has it.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_policy::ReadbackEagerMode;
use viberden_types::{ByteLen, GpuVAddr, WorkSeq};

use super::data_stage::{DataStage, LocalDirtySsboState};
use super::dirty_records::PIECE_BYTES;
use super::dirty_ssbo::{EarlyLandWriteSeqStatus, ssbo_producer_id};
use crate::maxwell_3d::{EarlyCopy, SsboPart, Vk3dPerfAtomics};
use crate::spans;

const PAGE_MASK: u64 = 0xFFF;

/// Bytes of a cached window that a command may write, counted from the base of the window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WrittenRange {
    pub(super) entry_base: u64,
    pub(super) content_id: u64,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) write_bounded: bool,
}

/// Adds `len` bytes at `offset` of a window, joined to a range of the same window that they touch.
pub(super) fn add_written_range(
    ranges: &mut Vec<WrittenRange>,
    entry_base: u64,
    content_id: u64,
    offset: u64,
    len: u64,
) {
    add_written_range_bounded(ranges, entry_base, content_id, offset, len, true);
}

/// Like [`add_written_range`], recording whether the write extent was proven bounded.
pub(super) fn add_written_range_bounded(
    ranges: &mut Vec<WrittenRange>,
    entry_base: u64,
    content_id: u64,
    offset: u64,
    len: u64,
    write_bounded: bool,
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
        known.write_bounded &= write_bounded;
    } else {
        ranges.push(WrittenRange {
            entry_base,
            content_id,
            start: offset,
            end,
            write_bounded,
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
pub(super) fn others(all: &[(u64, u64)], new: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let ends = |ranges: &[(u64, u64)]| -> Vec<(u64, u64)> {
        let end = |&(at, len): &(u64, u64)| (at, at.saturating_add(len));
        ranges.iter().map(end).collect()
    };
    let left = spans::without(&ends(all), &ends(new));
    (left.iter())
        .map(|&(at, end)| (at, end.saturating_sub(at)))
        .collect()
}

/// What the worker copies back early of the bytes that a command writes, which may be nothing. It
/// must know of the write anyway: a copy that it makes from now on has it.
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

impl DataStage {
    /// Registers `ranges` as bytes that only the GPU has. Lists in `early_copies` the pieces of them
    /// that are usually read, which the worker copies back without being asked.
    ///
    /// It runs before the command is sent, so a copy that the worker finishes early always meets
    /// the number of the last write.
    pub(super) fn register_written_ssbos(
        &mut self,
        ranges: &[WrittenRange],
        early_copies: &mut Vec<EarlyCopy>,
        op_seq: u64,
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
            let early = copies_early.then(|| EarlyPart {
                spans: self.usually_read(range),
                copies: &mut *early_copies,
            });
            self.register_written_range(*range, early, op_seq, bus)?;
        }
        Ok(())
    }

    /// The pieces of `range` that were read while only the GPU had them, as spans of the window.
    pub(super) fn usually_read(&self, range: &WrittenRange) -> Vec<(u64, u64)> {
        let sorted = &self.local_read_pieces;
        if sorted.is_empty() {
            return Vec::new();
        }
        let base = range.entry_base;
        let first = base.saturating_add(range.start) / PIECE_BYTES;
        let last = base.saturating_add(range.end.saturating_sub(1)) / PIECE_BYTES;
        let lo = sorted.partition_point(|&piece| piece < first);
        let Some(&first_hit) = sorted.get(lo) else {
            return Vec::new();
        };
        if first_hit > last {
            return Vec::new();
        }
        let place = |piece: u64| piece.saturating_mul(PIECE_BYTES).saturating_sub(base);
        let mut spans: Vec<(u64, u64)> = Vec::new();
        for &piece in sorted.get(lo..).unwrap_or_default() {
            if piece > last {
                break;
            }
            let start = place(piece);
            let end = place(piece.saturating_add(1));
            if let Some(prev) = spans.last_mut()
                && start <= prev.1
            {
                prev.1 = prev.1.max(end);
            } else {
                spans.push((start, end));
            }
        }
        spans
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one sequence of steps over the same state, in the order that they happen"
    )]
    fn register_written_range(
        &mut self,
        range: WrittenRange,
        early: Option<EarlyPart<'_>>,
        op_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let WrittenRange {
            entry_base,
            content_id,
            ..
        } = range;
        if self.local_dirty_ssbo_spans.len() > 2048 {
            self.local_dirty_ssbo_spans.retain(|_, local| {
                local.record_gen.load(Ordering::Relaxed) == local.expected_record_gen
            });
        }
        let local_pub_rev = self
            .local_dirty_ssbo_spans
            .get(&content_id)
            .filter(|l| l.record_gen.load(Ordering::Acquire) == l.expected_record_gen)
            .map(|l| l.published_meta_rev);
        let Some((entry_len, exact, mut cached_meta)) =
            self.ssbo_content_cache.lookup_for_written_register(
                entry_base,
                content_id,
                range.start,
                range.end,
                local_pub_rev,
                local_pub_rev.is_some(),
            )
        else {
            return Ok(());
        };
        // Memory is watched by whole pages, inside the window.
        let first = entry_base.saturating_add(exact.0) & !PAGE_MASK;
        let last = entry_base.saturating_add(exact.1).saturating_add(PAGE_MASK) & !PAGE_MASK;
        let pages = (
            first.saturating_sub(entry_base),
            last.saturating_sub(entry_base).min(entry_len),
        );
        if let Some(local) = self.local_dirty_ssbo_spans.get_mut(&content_id)
            && local.record_gen.load(Ordering::Acquire) == local.expected_record_gen
            && spans::covers(&local.held.0, pages)
            && spans::covers(&local.held.1, exact)
        {
            if early.is_none() {
                if op_seq > local.last_op_seq.load(Ordering::Relaxed) {
                    local.last_op_seq.store(op_seq, Ordering::Release);
                }
                if let Some(meta) = cached_meta {
                    local.published_meta_rev = meta.meta_rev;
                    self.dirty_ssbos
                        .update_written_meta(content_id, meta, op_seq);
                }
                return Ok(());
            }
            let is_empty_early = early.as_ref().is_some_and(|e| e.spans.is_empty());
            // Dekker lock-free fast path whenever `local.held` already covers `pages` and `exact`
            // with no pending metadata update and no concurrent early land/overlay/eviction having
            // bumped `record_gen` (paired with `begin_early_land_batch`'s `bump_record_gen()` +
            // `write_seq_seqcst()` check). Works for both non-early and active `read_history`
            // buffers because `early.ask(content_id, write_seq)` forwards the new sequence directly.
            if cached_meta.is_none() {
                let write_seq = self.work_seq.get().wrapping_add(1).max(1);
                self.work_seq = WorkSeq::new(write_seq);
                local.write_seq.store(write_seq, Ordering::SeqCst);
                if local.record_gen.load(Ordering::SeqCst) == local.expected_record_gen {
                    if op_seq > local.last_op_seq.load(Ordering::Relaxed) {
                        local.last_op_seq.store(op_seq, Ordering::Release);
                    }
                    let cur_frame = self.dirty_ssbos.frame_seq();
                    if cur_frame != local.last_written_frame {
                        local.written_frame.store(cur_frame, Ordering::Relaxed);
                        local.last_written_frame = cur_frame;
                    }
                    if let Some(early) = early {
                        early.ask(content_id, write_seq);
                    }
                    return Ok(());
                }
            }
            let new_rev = cached_meta.as_ref().map(|m| m.meta_rev);
            let t_empty_early = if is_empty_early {
                self.perf
                    .written_ssbo_empty_early_calls
                    .fetch_add(1, Ordering::Relaxed);
                self.perf.start_timer()
            } else {
                None
            };
            // `local.held.1` already covers `exact` under the current `record_gen`, so
            // `dirty_span_ops` already covers `exact`; pass `(0, 0)` to skip re-scanning it.
            let number = self.number_registered_write(
                entry_base,
                content_id,
                pages,
                (0, 0),
                &[],
                op_seq,
                cached_meta,
                bus,
            )?;
            if let Some(number) = number {
                if let Some(rev) = new_rev
                    && let Some(local) = self.local_dirty_ssbo_spans.get_mut(&content_id)
                {
                    local.published_meta_rev = rev;
                }
                if let Some(early) = early {
                    early.ask(content_id, number.get());
                }
                if is_empty_early {
                    Vk3dPerfAtomics::add_ns_opt(
                        &self.perf.written_ssbo_empty_early_ns,
                        t_empty_early,
                    );
                }
                return Ok(());
            }
            if is_empty_early {
                Vk3dPerfAtomics::add_ns_opt(&self.perf.written_ssbo_empty_early_ns, t_empty_early);
            }
            cached_meta = self
                .ssbo_content_cache
                .written_buffer_meta(entry_base, content_id);
        }
        let written_meta = cached_meta.or_else(|| {
            self.ssbo_content_cache
                .written_buffer_meta(entry_base, content_id)
        });
        let published_meta_rev = written_meta.as_ref().map_or(0, |m| m.meta_rev);
        let missing = match self.unregistered_uncached(
            content_id,
            pages,
            exact,
            range.write_bounded,
            op_seq,
            written_meta.as_ref().map(Arc::clone),
        ) {
            Unregistered::Pages(missing) => missing,
            Unregistered::Bytes(phys) => {
                if phys.is_empty() && early.is_none() {
                    (self.ssbo_content_cache).mark_entry_gpu_dirty(entry_base, content_id);
                    return Ok(());
                }
                let is_empty_early =
                    phys.is_empty() && early.as_ref().is_some_and(|e| e.spans.is_empty());
                let t_empty_early = if is_empty_early {
                    self.perf
                        .written_ssbo_empty_early_calls
                        .fetch_add(1, Ordering::Relaxed);
                    self.perf.start_timer()
                } else {
                    None
                };
                let number = self.number_registered_write(
                    entry_base, content_id, pages, exact, &phys, op_seq, None, bus,
                )?;
                if let Some(number) = number {
                    if let Some(early) = early {
                        early.ask(content_id, number.get());
                    }
                    if is_empty_early {
                        Vk3dPerfAtomics::add_ns_opt(
                            &self.perf.written_ssbo_empty_early_ns,
                            t_empty_early,
                        );
                    }
                    (self.ssbo_content_cache).mark_entry_gpu_dirty(entry_base, content_id);
                    return Ok(());
                }
                if is_empty_early {
                    Vk3dPerfAtomics::add_ns_opt(
                        &self.perf.written_ssbo_empty_early_ns,
                        t_empty_early,
                    );
                }
                vec![pages]
            }
        };
        let write_seq = self.next_work_seq();
        let mut segments = std::mem::take(&mut self.scratch_written_segments);
        segments.clear();
        for &(start, end) in &missing {
            if let Ok(phys) = self.phys_range_cache.resolve_slice(
                GpuVAddr::new(entry_base.saturating_add(start)),
                ByteLen::new(end.saturating_sub(start)),
                bus,
            ) {
                let mut at = start;
                for &(pa, len) in phys {
                    segments.push((at, pa, len));
                    at = at.saturating_add(len);
                }
            } else {
                self.ssbo_content_cache.sparse_segments_for(
                    entry_base,
                    content_id,
                    start,
                    end,
                    &mut segments,
                );
            }
        }
        if segments.is_empty() {
            self.scratch_written_segments = segments;
            return Ok(());
        }
        // The index knows the bytes before memory traps on them: an access that traps looks for
        // them there.
        let added = self.dirty_ssbos.insert_dirty_spans_with_op(
            entry_base,
            content_id,
            write_seq.get(),
            &missing,
            &[exact],
            &segments,
            range.write_bounded,
            op_seq,
            written_meta,
        );
        self.scratch_written_segments = segments;
        (self.ssbo_content_cache).mark_entry_gpu_dirty(entry_base, content_id);
        // Only these bytes: something else that is on the same page may be read and watched as if
        // the GPU had not written there.
        self.ssbo_content_cache
            .sync_armed_epoch_from_regions_before_self_mark(entry_base, content_id, bus);
        let mut restamped_beside = std::mem::take(&mut self.scratch_restamped_beside);
        restamped_beside.clear();
        let mut reg_transitions = std::mem::take(&mut self.scratch_reg_transitions);
        reg_transitions.clear();
        let mut subreg_transitions = std::mem::take(&mut self.scratch_subreg_transitions);
        subreg_transitions.clear();
        let armed_res = bus.mark_gpu_image_producer_ranges_with_armed_epochs_and_beside(
            ssbo_producer_id(content_id),
            &added.new_phys,
            write_seq,
            &mut restamped_beside,
            &mut reg_transitions,
            &mut subreg_transitions,
        );
        let armed_triple = match armed_res {
            Ok(v) => v,
            Err(err) => {
                self.scratch_restamped_beside = restamped_beside;
                self.scratch_reg_transitions = reg_transitions;
                self.scratch_subreg_transitions = subreg_transitions;
                return Err(err);
            }
        };
        let mut final_meta_rev = published_meta_rev;
        if let Some((pre_armed, post_armed, partial_preserved)) = armed_triple
            && self.ssbo_content_cache.note_self_producer_marked_with_beside(
                entry_base,
                content_id,
                &added.new_phys,
                pre_armed,
                post_armed,
                partial_preserved,
                &restamped_beside,
                &reg_transitions,
                &subreg_transitions,
                bus,
            )
            && let Some(updated_meta) = self
                .ssbo_content_cache
                .written_buffer_meta(entry_base, content_id)
        {
            final_meta_rev = updated_meta.meta_rev;
            self.dirty_ssbos
                .update_written_meta(content_id, updated_meta, op_seq);
        }
        self.scratch_restamped_beside = restamped_beside;
        self.scratch_reg_transitions = reg_transitions;
        self.scratch_subreg_transitions = subreg_transitions;
        if let Some(all) = &added.landing {
            // What was there before may be on its way to memory from before this write.
            bus.advance_gpu_image_producer_work_seq(
                ssbo_producer_id(content_id),
                &others(all, &added.new_phys),
                write_seq,
            )?;
        }
        let cur_frame = self.dirty_ssbos.frame_seq();
        self.local_dirty_ssbo_spans.insert(
            content_id,
            LocalDirtySsboState {
                held: added.held,
                last_op_seq: added.last_op_seq,
                record_gen: added.record_gen,
                expected_record_gen: added.record_gen_val,
                write_seq: added.write_seq,
                written_frame: added.written_frame,
                last_written_frame: cur_frame,
                published_meta_rev: final_meta_rev,
            },
        );
        if let Some(early) = early {
            early.ask(content_id, write_seq.get());
        }
        Ok(())
    }

    fn unregistered_uncached(
        &mut self,
        content_id: u64,
        pages: (u64, u64),
        exact: (u64, u64),
        write_bounded: bool,
        op_seq: u64,
        written_meta: Option<Arc<super::dirty_records::WrittenBufferMeta>>,
    ) -> Unregistered {
        let published_meta_rev = written_meta.as_ref().map_or(0, |m| m.meta_rev);
        let added = match self.dirty_ssbos.try_add_covered_exact_dirty_span_with_op(
            content_id,
            pages,
            exact,
            write_bounded,
            op_seq,
            written_meta,
        ) {
            Ok(added) => added,
            Err(missing) => return Unregistered::Pages(missing),
        };
        let cur_frame = self.dirty_ssbos.frame_seq();
        self.local_dirty_ssbo_spans.insert(
            content_id,
            LocalDirtySsboState {
                held: added.held,
                last_op_seq: added.last_op_seq,
                record_gen: added.record_gen,
                expected_record_gen: added.record_gen_val,
                write_seq: added.write_seq,
                written_frame: added.written_frame,
                last_written_frame: cur_frame,
                published_meta_rev,
            },
        );
        Unregistered::Bytes(added.new_phys)
    }

    /// Numbers a write over bytes that are registered, so an early copy of the bytes before it is
    /// not taken for them. Memory does not know yet of those at `new`. Returns `None` when `pages`,
    /// which the write is on, are not registered any more.
    ///
    /// Every write has its own number, and the index has it before the command is sent: a copy may
    /// land at any moment, and memory takes a number once for a byte.
    #[expect(
        clippy::too_many_arguments,
        reason = "carries write span, op_seq, and read-only WrittenBuffers metadata"
    )]
    fn number_registered_write(
        &mut self,
        entry_base: u64,
        content_id: u64,
        pages: (u64, u64),
        exact: (u64, u64),
        new: &[(u64, u64)],
        op_seq: u64,
        written_meta: Option<Arc<super::dirty_records::WrittenBufferMeta>>,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<WorkSeq>, GpuExecError> {
        let write_seq = self.next_work_seq();
        let status = (self.dirty_ssbos).set_write_seq_if_early_landing_with_op(
            content_id,
            pages,
            exact,
            write_seq.get(),
            op_seq,
            written_meta,
        );
        let Some(status) = status else {
            return Ok(None);
        };
        let producer = ssbo_producer_id(content_id);
        if !new.is_empty() {
            // Whoever read these bytes from their page must look again; preserve self-beside
            // stamps and armed epochs so this window does not self-invalidate on next probe.
            self.ssbo_content_cache
                .sync_armed_epoch_from_regions_before_self_mark(entry_base, content_id, bus);
            let mut restamped_beside = std::mem::take(&mut self.scratch_restamped_beside);
            restamped_beside.clear();
            let mut reg_transitions = std::mem::take(&mut self.scratch_reg_transitions);
            reg_transitions.clear();
            let mut subreg_transitions = std::mem::take(&mut self.scratch_subreg_transitions);
            subreg_transitions.clear();
            let armed_res = bus.mark_gpu_image_producer_ranges_with_armed_epochs_and_beside(
                producer,
                new,
                write_seq,
                &mut restamped_beside,
                &mut reg_transitions,
                &mut subreg_transitions,
            );
            let armed_triple = match armed_res {
                Ok(v) => v,
                Err(err) => {
                    self.scratch_restamped_beside = restamped_beside;
                    self.scratch_reg_transitions = reg_transitions;
                    self.scratch_subreg_transitions = subreg_transitions;
                    return Err(err);
                }
            };
            if let Some((pre_armed, post_armed, partial_preserved)) = armed_triple
                && self.ssbo_content_cache.note_self_producer_marked_with_beside(
                    entry_base,
                    content_id,
                    new,
                    pre_armed,
                    post_armed,
                    partial_preserved,
                    &restamped_beside,
                    &reg_transitions,
                    &subreg_transitions,
                    bus,
                )
                && let Some(updated_meta) = self
                    .ssbo_content_cache
                    .written_buffer_meta(entry_base, content_id)
            {
                if let Some(local) = self.local_dirty_ssbo_spans.get_mut(&content_id) {
                    local.published_meta_rev = updated_meta.meta_rev;
                }
                self.dirty_ssbos
                    .update_written_meta(content_id, updated_meta, op_seq);
            }
            self.scratch_restamped_beside = restamped_beside;
            self.scratch_reg_transitions = reg_transitions;
            self.scratch_subreg_transitions = subreg_transitions;
        }
        if let EarlyLandWriteSeqStatus::EarlyLandingActive(all) = status {
            bus.advance_gpu_image_producer_work_seq(producer, &others(&all, new), write_seq)?;
        }
        Ok(Some(write_seq))
    }

    /// Takes note that a change from here took the index from generation `before` to `after`. If
    /// somebody else changed it as well, what is known of it here no longer counts.
    #[cfg(test)]
    pub(super) fn follow_dirty_ssbo_gen(&mut self, (before, after): (u64, u64)) {
        if self.local_dirty_ssbo_gen == before {
            self.local_dirty_ssbo_gen = after;
        } else {
            self.forget_dirty_ssbo_copies(after);
        }
    }

    #[cfg(test)]
    fn forget_dirty_ssbo_copies(&mut self, index_gen: u64) {
        self.local_dirty_ssbo_spans.clear();
        self.local_dirty_ssbo_gen = index_gen;
    }
}
