//! Reports of the 3D engine, from the guest stream to its memory.
//!
//! A count of samples that pass the depth test usually lands later: the page it goes to is
//! registered as written by the GPU, like a storage buffer, and whoever reads the page gets the
//! value then. A report whose value is already known is written at once, unless its page has
//! counts waiting: then it waits with them, so that it neither lands the page nor overtakes them.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, RENDER_REPORT_BYTES, RenderTest};
use viberden_gpu_core::{Maxwell3dReportValue, Maxwell3dReportWrite};
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, GpuVAddr, WorkSeq};

use super::VkMaxwell3dSink;
use super::dirty_ssbo::ssbo_producer_id;
use super::image_stage::ImageStage;
use super::worker::{WorkerMsg, ZPassMsg};
use super::written_ssbos::others;
use crate::maxwell_3d::{CondSlot, ZPassReportTarget, report_page_id};
use crate::resident_surfaces::FxHashMap;

pub(super) const PAGE_BYTES: u64 = 0x1000;
/// Pages with an id of their own. Reports on any further page are written at once.
const MAX_REPORT_PAGES: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedReportPage {
    frame: u64,
    page_id: u64,
    gmmu_gen: u64,
    host_epoch: u64,
    verified_no_dirty_surface_gen: u64,
}

/// Per-report-page Dekker lock-free cache for `whole_page_registered` `ZPass` report pages:
/// when a subsequent report lands on an already-covered 8-byte slot and neither early landing nor
/// overlays bumped `record_gen`, `ImageStage` advances `write_seq` and `last_op_seq` atomically
/// without acquiring `DirtySsboIndex::records`.
struct LocalWholeReportState {
    record_gen: Arc<AtomicU64>,
    expected_record_gen: u64,
    write_seq: Arc<AtomicU64>,
    last_op_seq: Arc<AtomicU64>,
    /// Last `dirty_ssbo_surface_overlap_gen` synced for this page (eliminates `page_overlap_gens`
    /// `FxHashMap` lookup on the `3.3M`-hit `sub_whole` fast path).
    last_overlap_gen: u64,
    /// 512-bit mask of 8-byte aligned slots within the 4 KiB page already registered in
    /// `DirtySsboRecord::exact_dirty_spans`.
    covered_slots8: [u64; 8],
}

impl LocalWholeReportState {
    #[inline]
    fn slot8_range(start: u64, end: u64) -> Option<(usize, usize)> {
        if start >= end || end > PAGE_BYTES || (start & 7) != 0 || (end & 7) != 0 {
            return None;
        }
        Some(((start >> 3) as usize, (end >> 3) as usize))
    }

    #[inline]
    fn covers(&self, start: u64, end: u64) -> bool {
        let Some((s, e)) = Self::slot8_range(start, end) else {
            return false;
        };
        for slot in s..e {
            let word = slot >> 6;
            let bit = 1_u64 << (slot & 63);
            if (self.covered_slots8.get(word).copied().unwrap_or(0) & bit) == 0 {
                return false;
            }
        }
        true
    }

    #[inline]
    fn mark_covered(&mut self, start: u64, end: u64) {
        let Some((s, e)) = Self::slot8_range(start, end) else {
            return;
        };
        for slot in s..e {
            let word = slot >> 6;
            let bit = 1_u64 << (slot & 63);
            if let Some(w) = self.covered_slots8.get_mut(word) {
                *w |= bit;
            }
        }
    }
}

/// Counter page IDs and mapping/overlap caches owned by `ImageStage`.
#[derive(Default)]
pub(super) struct ZPassReports {
    page_ids: FxHashMap<(u64, u64), u64>,
    page_overlap_gens: FxHashMap<u64, u64>,
    last_cached: Option<(u64, CachedReportPage)>,
    page_cache: FxHashMap<u64, CachedReportPage>,
    local_whole: FxHashMap<u64, LocalWholeReportState>,
    pending_sub_whole: u64,
}

impl ZPassReports {
    /// A new worker counts for nobody.
    pub(super) fn on_worker_reset(&mut self) {
        self.page_overlap_gens.clear();
        self.last_cached = None;
        self.page_cache.clear();
        self.local_whole.clear();
    }

    #[inline]
    pub(super) fn lookup_cached_page(
        &mut self,
        page_va: u64,
        gmmu_gen: Option<u64>,
        host_epoch: Option<u64>,
    ) -> Option<(u64, u64, u64)> {
        let (Some(gmmu_gen), Some(host_epoch)) = (gmmu_gen, host_epoch) else {
            return None;
        };
        if let Some((cached_va, entry)) = self.last_cached
            && cached_va == page_va
            && entry.gmmu_gen == gmmu_gen
            && entry.host_epoch == host_epoch
        {
            return Some((
                entry.frame,
                entry.page_id,
                entry.verified_no_dirty_surface_gen,
            ));
        }
        let &entry = self.page_cache.get(&page_va)?;
        if entry.gmmu_gen == gmmu_gen && entry.host_epoch == host_epoch {
            self.last_cached = Some((page_va, entry));
            return Some((
                entry.frame,
                entry.page_id,
                entry.verified_no_dirty_surface_gen,
            ));
        }
        None
    }

    #[inline]
    pub(super) fn mark_verified_no_dirty_surface(&mut self, page_va: u64, dirty_surface_gen: u64) {
        if let Some((cached_va, ref mut entry)) = self.last_cached
            && cached_va == page_va
        {
            entry.verified_no_dirty_surface_gen = dirty_surface_gen;
        }
        if let Some(entry) = self.page_cache.get_mut(&page_va) {
            entry.verified_no_dirty_surface_gen = dirty_surface_gen;
        }
    }

    #[inline]
    pub(super) fn store_cached_page(
        &mut self,
        page_va: u64,
        frame: u64,
        page_id: u64,
        gmmu_gen: Option<u64>,
        host_epoch: Option<u64>,
        verified_no_dirty_surface_gen: u64,
    ) {
        let (Some(gmmu_gen), Some(host_epoch)) = (gmmu_gen, host_epoch) else {
            return;
        };
        let entry = CachedReportPage {
            frame,
            page_id,
            gmmu_gen,
            host_epoch,
            verified_no_dirty_surface_gen,
        };
        if self.page_cache.len() >= 1024 && !self.page_cache.contains_key(&page_va) {
            self.page_cache.clear();
        }
        self.page_cache.insert(page_va, entry);
        self.last_cached = Some((page_va, entry));
    }

    pub(super) fn should_advance_work_seq(
        &mut self,
        page: u64,
        is_new_record: bool,
        has_landing: bool,
        surface_overlap_gen: u64,
    ) -> bool {
        if is_new_record {
            self.page_overlap_gens.insert(page, surface_overlap_gen);
            return false;
        }
        let last_gen = self.page_overlap_gens.get(&page).copied().unwrap_or(0);
        let overlap_changed = last_gen != surface_overlap_gen;
        if overlap_changed {
            self.page_overlap_gens.insert(page, surface_overlap_gen);
        }
        has_landing || overlap_changed
    }

    pub(super) fn known_page_id(&self, page: (u64, u64)) -> Option<u64> {
        self.page_ids.get(&page).copied()
    }

    pub(super) fn page_id(&mut self, page: (u64, u64)) -> Option<u64> {
        if let Some(id) = self.known_page_id(page) {
            return Some(id);
        }
        let index = self.page_ids.len();
        if index >= MAX_REPORT_PAGES {
            return None;
        }
        let id = report_page_id(u32::try_from(index).ok()?);
        self.page_ids.insert(page, id);
        Some(id)
    }
}

/// How a report gets to memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegisteredReport {
    /// Whoever reads its page gets it, once the worker has it.
    Later(Maxwell3dReportValue, ZPassReportTarget),
    /// Now, by the stage itself.
    AtOnce,
}

impl VkMaxwell3dSink {
    pub(super) fn write_report_in_order(
        &mut self,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        let work_seq = self.data.next_work_seq();
        let t_img_ph = self.image.perf.start_timer();
        let res = self.image.write_report(report, work_seq, 0, bus);
        crate::maxwell_3d::Vk3dPerfAtomics::add_ns_opt(&self.image.perf.image_phase_ns, t_img_ph);
        res
    }
}

impl ImageStage {
    /// Does a report at its place among the other commands: registers it and sends it to the
    /// worker, or writes it now.
    pub(super) fn write_report(
        &mut self,
        report: &Maxwell3dReportWrite,
        work_seq: WorkSeq,
        op_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if let RegisteredReport::Later(value, target) =
            self.register_report(report, work_seq, op_seq, bus)?
        {
            // The worker may bring it to memory at once, which must know by then whose bytes these
            // are. Whoever finds the page and asks for it waits until these commands are over.
            return self.send_async_zpass_report(value, target);
        }
        let counter = match report.value {
            Maxwell3dReportValue::Known(value) => return report.write(u64::from(value), bus),
            Maxwell3dReportValue::ZPass(counter) => counter,
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let msg = WorkerMsg::ZPass(ZPassMsg::Read(Box::new((counter, reply_tx))));
        if self.ensure_worker_flushed()?.send(msg).is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let value = self.finish_worker_reply(reply_rx.recv())?;
        report.write(value, bus)
    }

    /// Evaluates a deferred GPU render condition in stream order against active `ZPass` reports.
    ///
    /// Each value is either in memory at this place of the stream, and read here, or of a report
    /// that did not land yet, and then the worker has it: what lands before the worker gets to the
    /// condition stays known there.
    pub(super) fn set_gpu_render_condition(
        &mut self,
        cond_seq: u64,
        addr: GpuVAddr,
        pa: u64,
        test: RenderTest,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        crate::maxwell_3d::record_gpu_cond_deferred();
        let offset = u16::try_from(pa & 0xFFF).unwrap_or(0);
        let frame = pa & !0xFFF;
        let page_va = addr.get() & !0xFFF;
        let second = (test != RenderTest::Counted).then(|| offset.saturating_add(16));
        let offsets = [offset, second.unwrap_or(offset)];
        let waiting = (self.zpass_reports.known_page_id((page_va, frame))).and_then(|page| {
            let waiting = self.dirty_ssbos.report_slots_waiting(page, offsets)?;
            waiting.contains(&true).then_some((page, waiting))
        });
        if let Some((page, [first_waits, second_waits])) = waiting {
            let mut slot_at = |offset: u16, waits: bool| {
                if waits {
                    return Ok(CondSlot::Report(offset));
                }
                let mut value = [0_u8; 8];
                bus.read_gpu(GpuVAddr::new(page_va | u64::from(offset)), &mut value)?;
                Ok::<_, GpuExecError>(CondSlot::Value(u64::from_le_bytes(value)))
            };
            let first = slot_at(offset, first_waits)?;
            let second = second
                .map(|offset| slot_at(offset, second_waits))
                .transpose()?;
            return self.send_async_worker_msg(WorkerMsg::ZPass(ZPassMsg::SetRenderCondition(
                Box::new(super::worker::SetRenderConditionMsg {
                    cond_seq,
                    page,
                    slots: (first, second),
                    test,
                }),
            )));
        }
        // Every value is in memory: read exact bytes through `bus` (which applies UndoJournal for
        // any later DataStage writes).
        let mut fresh = [0_u8; RENDER_REPORT_BYTES];
        if let Some(dst) = fresh.get_mut(..test.byte_len()) {
            bus.read_gpu(addr, dst)?;
        }
        let paints = test.paints(&fresh);
        self.send_async_worker_msg(WorkerMsg::ZPass(ZPassMsg::SetRenderConditionImmediate(
            cond_seq, paints,
        )))
    }

    /// Registers a report as written by the GPU, for whoever reads its page.
    fn register_report(
        &mut self,
        report: &Maxwell3dReportWrite,
        work_seq: WorkSeq,
        op_seq: u64,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<RegisteredReport, GpuExecError> {
        if self.config.residency_mode != GpuResidencyMode::Resident {
            return Ok(RegisteredReport::AtOnce);
        }
        let addr = report.addr.get();
        let start = addr % PAGE_BYTES;
        let page_va = addr.saturating_sub(start);
        let end = start.saturating_add(u64::from(report.byte_len));
        if end > PAGE_BYTES {
            return Ok(RegisteredReport::AtOnce);
        }
        let ep = bus.bus_epoch_snapshot(false);
        let gmmu_gen = ep.gmmu_raw;
        let host_epoch = ep.host_raw;
        let cur_dirty_surf_gen = self.dirty_surfaces.generation();
        let (frame, page, verified_surf_gen) = if let Some((cached_frame, cached_page, surf_gen)) =
            self.zpass_reports
                .lookup_cached_page(page_va, gmmu_gen, host_epoch)
        {
            (cached_frame, cached_page, surf_gen)
        } else {
            let phys = self.phys_range_cache.resolve_slice(
                GpuVAddr::new(page_va),
                ByteLen::new(PAGE_BYTES),
                &*bus,
            )?;
            let &[(frame, PAGE_BYTES)] = phys else {
                return Ok(RegisteredReport::AtOnce);
            };
            let page = match report.value {
                Maxwell3dReportValue::ZPass(_) => self.zpass_reports.page_id((page_va, frame)),
                // Only waits when the page does: writing it at once would make this thread wait for
                // the draws that the reports beside it count.
                Maxwell3dReportValue::Known(_) => {
                    self.zpass_reports.known_page_id((page_va, frame))
                }
            };
            let Some(page) = page else {
                return Ok(RegisteredReport::AtOnce);
            };
            self.zpass_reports.store_cached_page(
                page_va,
                frame,
                page,
                gmmu_gen,
                host_epoch,
                u64::MAX,
            );
            (frame, page, u64::MAX)
        };
        let must_be_there = matches!(report.value, Maxwell3dReportValue::Known(_));
        // Bytes the GPU wrote there before the report must reach memory first.
        if verified_surf_gen != cur_dirty_surf_gen {
            if self.dirty_surfaces.overlaps(&[(frame, PAGE_BYTES)]) {
                if self.perf.timing_enabled() {
                    self.perf
                        .d2i_data_on_dirty_surf
                        .fetch_add(1, Ordering::Relaxed);
                    self.perf
                        .d2i_any_bus_on_dirty_surf
                        .fetch_add(1, Ordering::Relaxed);
                }
                return Ok(RegisteredReport::AtOnce);
            }
            self.zpass_reports
                .mark_verified_no_dirty_surface(page_va, cur_dirty_surf_gen);
        }
        let Ok(offset) = u16::try_from(start) else {
            return Ok(RegisteredReport::AtOnce);
        };
        let target = ZPassReportTarget {
            page,
            offset,
            byte_len: report.byte_len,
            write_seq: work_seq.get(),
            gpu_ticks: bus.gpu_ticks(),
        };
        // Dekker lock-free fast path for repeated sub-reports on already-covered 8-byte slots of
        // a `whole_page_registered` report page (paired with `begin_early_land_batch`'s
        // `bump_record_gen()` + `write_seq_seqcst()` check and `try_record_overlays`).
        if !self.dirty_ssbos.has_pending_overlays_for(page)
            && let Some(local) = self.zpass_reports.local_whole.get_mut(&page)
            && local.covers(start, end)
            && local.record_gen.load(Ordering::Acquire) == local.expected_record_gen
        {
            local.write_seq.store(work_seq.get(), Ordering::SeqCst);
            if local.record_gen.load(Ordering::SeqCst) == local.expected_record_gen {
                if op_seq > local.last_op_seq.load(Ordering::Relaxed) {
                    local.last_op_seq.store(op_seq, Ordering::Release);
                }
                let cur_overlap_gen = self.dirty_ssbo_surface_overlap_gen.load(Ordering::Acquire);
                let need_advance = local.last_overlap_gen != cur_overlap_gen;
                if need_advance {
                    local.last_overlap_gen = cur_overlap_gen;
                }
                self.zpass_reports.pending_sub_whole =
                    self.zpass_reports.pending_sub_whole.wrapping_add(1);
                if self.zpass_reports.pending_sub_whole >= 64 {
                    let delta = std::mem::take(&mut self.zpass_reports.pending_sub_whole);
                    self.perf.zpass_sub_whole.fetch_add(delta, Ordering::Relaxed);
                }
                if need_advance {
                    self.zpass_reports
                        .page_overlap_gens
                        .insert(page, cur_overlap_gen);
                    let producer = ssbo_producer_id(page);
                    let whole = [(frame, PAGE_BYTES)];
                    bus.advance_gpu_image_producer_work_seq(producer, &whole, work_seq)?;
                }
                return Ok(RegisteredReport::Later(report.value, target));
            }
        }
        let Some(added) = self.dirty_ssbos.try_insert_report_with_op(
            page,
            (page_va, frame),
            (start, end),
            work_seq.get(),
            must_be_there,
            op_seq,
        ) else {
            self.zpass_reports.local_whole.remove(&page);
            return Ok(RegisteredReport::AtOnce);
        };
        let producer = ssbo_producer_id(page);
        if added.is_new_record {
            self.zpass_reports.local_whole.remove(&page);
            let cur_overlap_gen = self.dirty_ssbo_surface_overlap_gen.load(Ordering::Acquire);
            if added.allow_whole_page {
                let exact = (frame.saturating_add(start), end.saturating_sub(start));
                let whole = bus.mark_report_page_or_exact(producer, frame, exact, work_seq)?;
                if whole {
                    self.dirty_ssbos.set_whole_page_report(page, true);
                    self.perf.zpass_whole_reg.fetch_add(1, Ordering::Relaxed);
                    if let Some((record_gen, expected_record_gen, write_seq, last_op_seq)) =
                        added.lockfree_handles
                    {
                        if self.zpass_reports.local_whole.len() >= 1024 {
                            self.zpass_reports.local_whole.clear();
                        }
                        let mut st = LocalWholeReportState {
                            record_gen,
                            expected_record_gen,
                            write_seq,
                            last_op_seq,
                            last_overlap_gen: cur_overlap_gen,
                            covered_slots8: [0; 8],
                        };
                        st.mark_covered(start, end);
                        self.zpass_reports.local_whole.insert(page, st);
                    }
                } else {
                    self.perf
                        .zpass_exact_watched
                        .fetch_add(1, Ordering::Relaxed);
                }
            } else {
                // Sibling reads/watches previously shared this 4 KiB page; keep bytes exact.
                bus.mark_gpu_image_producer_ranges(producer, added.new_phys.as_slice(), work_seq)?;
                self.perf.zpass_exact_banned.fetch_add(1, Ordering::Relaxed);
            }
            let _ = self.zpass_reports.should_advance_work_seq(
                page,
                true,
                false,
                cur_overlap_gen,
            );
        } else {
            let cur_overlap_gen = self.dirty_ssbo_surface_overlap_gen.load(Ordering::Acquire);
            if added.whole_page_registered {
                self.perf.zpass_sub_whole.fetch_add(1, Ordering::Relaxed);
                if let Some((record_gen, expected_record_gen, write_seq, last_op_seq)) =
                    added.lockfree_handles
                {
                    if let Some(st) = self.zpass_reports.local_whole.get_mut(&page)
                        && Arc::ptr_eq(&st.record_gen, &record_gen)
                        && st.expected_record_gen == expected_record_gen
                    {
                        st.mark_covered(start, end);
                        st.last_overlap_gen = cur_overlap_gen;
                    } else {
                        if self.zpass_reports.local_whole.len() >= 1024 {
                            self.zpass_reports.local_whole.clear();
                        }
                        let mut st = LocalWholeReportState {
                            record_gen,
                            expected_record_gen,
                            write_seq,
                            last_op_seq,
                            last_overlap_gen: cur_overlap_gen,
                            covered_slots8: [0; 8],
                        };
                        st.mark_covered(start, end);
                        self.zpass_reports.local_whole.insert(page, st);
                    }
                } else {
                    self.zpass_reports.local_whole.remove(&page);
                }
            } else {
                self.zpass_reports.local_whole.remove(&page);
                self.perf.zpass_sub_exact.fetch_add(1, Ordering::Relaxed);
            }
            if !added.whole_page_registered && !added.new_phys.is_empty() {
                // Newly written exact sub-report bytes must be marked as producer-owned so
                // HostMemory and sibling watches track them before work_seq advances.
                bus.mark_gpu_image_producer_ranges(producer, added.new_phys.as_slice(), work_seq)?;
            }
            if self.zpass_reports.should_advance_work_seq(
                page,
                false,
                added.early_landing,
                cur_overlap_gen,
            ) {
                if added.whole_page_registered {
                    let whole = [(frame, PAGE_BYTES)];
                    bus.advance_gpu_image_producer_work_seq(producer, &whole, work_seq)?;
                } else {
                    let owned;
                    let all: &[(u64, u64)] = if let Some(landing) = added.landing.as_deref() {
                        landing
                    } else {
                        owned = self.dirty_ssbos.exact_phys_ranges_of(page);
                        owned.as_deref().unwrap_or(&[])
                    };
                    let rest = others(all, added.new_phys.as_slice());
                    if !rest.is_empty() {
                        bus.advance_gpu_image_producer_work_seq(producer, &rest, work_seq)?;
                    }
                }
            }
        }
        Ok(RegisteredReport::Later(report.value, target))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use viberden_types::ChannelHandle;

    #[test]
    fn a_report_is_registered_unless_something_else_is_on_its_page() {
        use std::sync::Arc;
        use viberden_gpu_core::maxwell::GpuMemoryReader;

        struct PhysBus;

        impl GpuMemoryReader for PhysBus {
            fn read_gpu(&mut self, _addr: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
                dst.fill(0);
                Ok(())
            }
        }

        impl GpuMemoryBus for PhysBus {
            fn write_gpu(&mut self, _addr: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
                Ok(())
            }

            fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
                Ok(())
            }

            fn gpu_ticks(&self) -> u64 {
                0
            }

            fn resolve_gpu_physical_ranges(
                &self,
                addr: GpuVAddr,
                len: ByteLen,
                out: &mut Vec<(u64, u64)>,
            ) -> Result<(), GpuExecError> {
                out.push((addr.get(), len.get()));
                Ok(())
            }

            fn mark_report_page_or_exact(
                &mut self,
                _image_id: u64,
                _page_paddr: u64,
                _exact_range: (u64, u64),
                _work_seq: WorkSeq,
            ) -> Result<bool, GpuExecError> {
                Ok(true)
            }
        }

        let mut sink = VkMaxwell3dSink::new(super::super::VkMaxwell3dSinkConfig {
            residency_mode: GpuResidencyMode::Resident,
            ..Default::default()
        });
        let mut bus = PhysBus;
        let chan = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let zpass_report = Maxwell3dReportWrite {
            addr: GpuVAddr::new(0x2000),
            byte_len: 16,
            value: Maxwell3dReportValue::ZPass(chan),
        };

        let mut seq = 0;
        let mut register = |sink: &mut VkMaxwell3dSink, report: &Maxwell3dReportWrite| {
            seq += 1;
            (sink.image)
                .register_report(report, WorkSeq::new(seq), seq, &mut bus)
                .unwrap()
        };
        assert!(matches!(
            register(&mut sink, &zpass_report),
            RegisteredReport::Later(Maxwell3dReportValue::ZPass(c), t)
                if c == chan && t.offset == 0 && t.byte_len == 16 && t.write_seq == 1
        ));
        assert!(sink.image.worker.is_none());
        assert_eq!(sink.data.dirty_ssbos.count(), 1);

        // Nothing waits on this page, so a known value need not either.
        let known_other = Maxwell3dReportWrite {
            addr: GpuVAddr::new(0x5000),
            byte_len: 4,
            value: Maxwell3dReportValue::Known(42),
        };
        assert_eq!(register(&mut sink, &known_other), RegisteredReport::AtOnce);

        // What a surface owes there has to reach memory first.
        sink.data
            .dirty_surfaces
            .pre_mark(1, Arc::from([(0x8000, 0x1000)]));
        let zpass_dirty_surf = Maxwell3dReportWrite {
            addr: GpuVAddr::new(0x8000),
            byte_len: 16,
            value: Maxwell3dReportValue::ZPass(chan),
        };
        assert_eq!(
            register(&mut sink, &zpass_dirty_surf),
            RegisteredReport::AtOnce
        );
    }

    #[test]
    fn zpass_report_registers_once_and_advances_only_on_early_land_or_overlap() {
        let mut reports = ZPassReports::default();
        let page = reports.page_id((0x10_0000, 0x20_0000)).unwrap();

        // Initial registration records overlap gen and skips advance.
        assert!(!reports.should_advance_work_seq(page, true, false, 3));
        // Repeated sub-reports on the same page with no early landing and same overlap gen skip.
        assert!(!reports.should_advance_work_seq(page, false, false, 3));
        // Active early landing triggers advance even when overlap gen is unchanged.
        assert!(reports.should_advance_work_seq(page, false, true, 3));
        // Surface overlap gen bump triggers advance once, then resumes skipping.
        assert!(reports.should_advance_work_seq(page, false, false, 4));
        assert!(!reports.should_advance_work_seq(page, false, false, 4));
        // Worker reset clears tracked overlap gens.
        reports.on_worker_reset();
        assert!(reports.should_advance_work_seq(page, false, false, 4));
    }

    #[test]
    fn zpass_report_page_cache_validates_mapping_and_worker_reset() {
        let mut reports = ZPassReports::default();
        let va = 0x10_0000;
        let frame = 0x20_0000;
        let page = reports.page_id((va, frame)).unwrap();

        // Cache hit succeeds with matching mapping generations.
        reports.store_cached_page(va, frame, page, Some(10), Some(20), u64::MAX);
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20)),
            Some((frame, page, u64::MAX))
        );
        // Recording a clean dirty-surface generation updates both `last_cached` and `page_cache`.
        reports.mark_verified_no_dirty_surface(va, 7);
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20)),
            Some((frame, page, 7))
        );
        reports.last_cached = None;
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20)),
            Some((frame, page, 7))
        );
        // Unknown mapping epochs never hit cache.
        assert_eq!(reports.lookup_cached_page(va, None, Some(20)), None);
        assert_eq!(reports.lookup_cached_page(va, Some(10), None), None);
        // Remap (`gmmu_gen` or `host_epoch` bump) invalidates cache.
        assert_eq!(reports.lookup_cached_page(va, Some(11), Some(20)), None);
        assert_eq!(reports.lookup_cached_page(va, Some(10), Some(21)), None);
        // Worker reset clears cache completely.
        reports.on_worker_reset();
        assert_eq!(reports.lookup_cached_page(va, Some(10), Some(20)), None);
    }
}
