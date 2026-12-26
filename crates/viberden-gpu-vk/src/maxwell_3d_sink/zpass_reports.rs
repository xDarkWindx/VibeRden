//! Reports of the 3D engine, from the guest stream to its memory.
//!
//! A count of samples that pass the depth test usually lands later: the page it goes to is
//! registered as written by the GPU, like a storage buffer, and whoever reads the page gets the
//! value then. A report whose value is already known is written at once, unless its page has
//! counts waiting: then it waits with them, so that it neither lands the page nor overtakes them.

use std::sync::mpsc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_gpu_core::{Maxwell3dReportValue, Maxwell3dReportWrite};
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr};

use super::VkMaxwell3dSink;
use super::dirty_ssbo::ssbo_producer_id;
use super::worker::{WorkerMsg, ZPassMsg};
use super::written_ssbos::others;
use crate::maxwell_3d::{ZPassReportTarget, report_page_id};
use crate::resident_surfaces::FxHashMap;

const PAGE_BYTES: u64 = 0x1000;
/// Pages with an id of their own. Reports on any further page are written at once.
const MAX_REPORT_PAGES: usize = 1 << 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CachedReportPage {
    frame: u64,
    page_id: u64,
    gmmu_gen: u64,
    host_epoch: u64,
    report_gen: (u64, u64),
    verified_no_dirty_surface_gen: u64,
}

/// Counter the worker was told to add to, and the ids of the pages that got reports.
#[derive(Default)]
pub(super) struct ZPassReports {
    selected: Option<ChannelHandle>,
    page_ids: FxHashMap<(u64, u64), u64>,
    page_overlap_gens: FxHashMap<u64, u64>,
    last_cached: Option<(u64, CachedReportPage)>,
    page_cache: FxHashMap<u64, CachedReportPage>,
}

impl ZPassReports {
    /// A new worker counts for nobody.
    pub(super) fn on_worker_reset(&mut self) {
        self.selected = None;
        self.page_overlap_gens.clear();
        self.last_cached = None;
        self.page_cache.clear();
    }

    #[inline]
    fn lookup_cached_page(
        &mut self,
        page_va: u64,
        gmmu_gen: Option<u64>,
        host_epoch: Option<u64>,
        report_gen: (u64, u64),
    ) -> Option<(u64, u64, u64)> {
        let (Some(gmmu_gen), Some(host_epoch)) = (gmmu_gen, host_epoch) else {
            return None;
        };
        if let Some((cached_va, entry)) = self.last_cached
            && cached_va == page_va
            && entry.gmmu_gen == gmmu_gen
            && entry.host_epoch == host_epoch
            && entry.report_gen == report_gen
        {
            return Some((
                entry.frame,
                entry.page_id,
                entry.verified_no_dirty_surface_gen,
            ));
        }
        let &entry = self.page_cache.get(&page_va)?;
        if entry.gmmu_gen == gmmu_gen
            && entry.host_epoch == host_epoch
            && entry.report_gen == report_gen
        {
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
    fn mark_verified_no_dirty_surface(&mut self, page_va: u64, dirty_surface_gen: u64) {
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
    fn store_cached_page(
        &mut self,
        page_va: u64,
        frame: u64,
        page_id: u64,
        gmmu_gen: Option<u64>,
        host_epoch: Option<u64>,
        report_gen: (u64, u64),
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
            report_gen,
            verified_no_dirty_surface_gen,
        };
        if self.page_cache.len() >= 1024 && !self.page_cache.contains_key(&page_va) {
            self.page_cache.clear();
        }
        self.page_cache.insert(page_va, entry);
        self.last_cached = Some((page_va, entry));
    }

    fn should_advance_work_seq(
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

    fn known_page_id(&self, page: (u64, u64)) -> Option<u64> {
        self.page_ids.get(&page).copied()
    }

    fn page_id(&mut self, page: (u64, u64)) -> Option<u64> {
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

impl VkMaxwell3dSink {
    pub(super) const fn selected_zpass_counter(&self) -> Option<ChannelHandle> {
        self.zpass_reports.selected
    }

    pub(super) fn send_zpass_selection(
        &mut self,
        counter: Option<ChannelHandle>,
    ) -> Result<(), GpuExecError> {
        if self.zpass_reports.selected != counter {
            self.send_async_worker_msg(WorkerMsg::ZPass(ZPassMsg::Select(counter)))?;
            self.zpass_reports.selected = counter;
        }
        Ok(())
    }

    pub(super) fn write_report_in_order(
        &mut self,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if self.config.residency_mode == GpuResidencyMode::Resident
            && self.defer_report(report, bus)?
        {
            return Ok(());
        }
        let counter = match report.value {
            Maxwell3dReportValue::Known(value) => return report.write(u64::from(value), bus),
            Maxwell3dReportValue::ZPass(counter) => counter,
        };
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let msg = WorkerMsg::ZPass(ZPassMsg::Read(counter, reply_tx));
        if self.ensure_worker_flushed()?.send(msg).is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let value = self.finish_worker_reply(reply_rx.recv())?;
        report.write(value, bus)
    }

    /// Leaves the report to whoever reads its page. Returns `false` when it must be written now.
    fn defer_report(
        &mut self,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<bool, GpuExecError> {
        let addr = report.addr.get();
        let start = addr % PAGE_BYTES;
        let page_va = addr.saturating_sub(start);
        let end = start.saturating_add(u64::from(report.byte_len));
        if end > PAGE_BYTES {
            return Ok(false);
        }
        let ep = bus.bus_epoch_snapshot(false);
        let gmmu_gen = ep.gmmu_raw;
        let host_epoch = ep.host_raw;
        let report_gen = self.dirty_ssbos.report_state_gen();
        let cur_dirty_surf_gen = self.dirty_surfaces.generation();
        let (frame, page, verified_surf_gen) = if let Some((cached_frame, cached_page, surf_gen)) =
            self.zpass_reports
                .lookup_cached_page(page_va, gmmu_gen, host_epoch, report_gen)
        {
            (cached_frame, cached_page, surf_gen)
        } else {
            let phys = self.phys_range_cache.resolve_slice(
                GpuVAddr::new(page_va),
                ByteLen::new(PAGE_BYTES),
                &*bus,
            )?;
            let &[(frame, PAGE_BYTES)] = phys else {
                return Ok(false);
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
                return Ok(false);
            };
            self.zpass_reports.store_cached_page(
                page_va,
                frame,
                page,
                gmmu_gen,
                host_epoch,
                report_gen,
                u64::MAX,
            );
            (frame, page, u64::MAX)
        };
        let must_be_there = matches!(report.value, Maxwell3dReportValue::Known(_));
        // Bytes the GPU wrote there before the report must reach memory first.
        if verified_surf_gen != cur_dirty_surf_gen {
            if self.dirty_surfaces.overlaps(&[(frame, PAGE_BYTES)]) {
                return Ok(false);
            }
            self.zpass_reports
                .mark_verified_no_dirty_surface(page_va, cur_dirty_surf_gen);
        }
        let Ok(offset) = u16::try_from(start) else {
            return Ok(false);
        };
        let work_seq = self.next_work_seq();
        let target = ZPassReportTarget {
            page,
            offset,
            byte_len: report.byte_len,
            write_seq: work_seq.get(),
            gpu_ticks: bus.gpu_ticks(),
        };
        let Some(added) = self.dirty_ssbos.try_insert_report(
            page,
            (page_va, frame),
            (start, end),
            work_seq.get(),
            must_be_there,
        ) else {
            return Ok(false);
        };
        let producer = ssbo_producer_id(page);
        if added.is_new_record {
            if added.allow_whole_page {
                let exact = (frame.saturating_add(start), end.saturating_sub(start));
                let whole = bus.mark_report_page_or_exact(producer, frame, exact, work_seq)?;
                if whole {
                    self.dirty_ssbos.set_whole_page_report(page, true);
                    self.perf
                        .zpass_whole_reg
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                } else {
                    self.perf
                        .zpass_exact_watched
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            } else {
                // Sibling reads/watches previously shared this 4 KiB page; keep bytes exact.
                bus.mark_gpu_image_producer_ranges(producer, added.new_phys.as_slice(), work_seq)?;
                self.perf
                    .zpass_exact_banned
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            let _ = self.zpass_reports.should_advance_work_seq(
                page,
                true,
                false,
                self.dirty_ssbo_surface_overlap_gen,
            );
        } else {
            if added.whole_page_registered {
                self.perf
                    .zpass_sub_whole
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            } else {
                self.perf
                    .zpass_sub_exact
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if !added.whole_page_registered && !added.new_phys.is_empty() {
                // Newly written exact sub-report bytes must be marked as producer-owned so
                // HostMemory and sibling watches track them before work_seq advances.
                bus.mark_gpu_image_producer_ranges(producer, added.new_phys.as_slice(), work_seq)?;
            }
            if self.zpass_reports.should_advance_work_seq(
                page,
                false,
                added.landing.is_some(),
                self.dirty_ssbo_surface_overlap_gen,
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
        // The worker may bring it to memory at once, which must know by then whose bytes these are.
        // Whoever finds the page and asks for it waits until these commands are over.
        self.send_async_worker_msg(WorkerMsg::ZPass(ZPassMsg::Report(report.value, target)))?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn zpass_report_page_cache_validates_mapping_and_report_state_gens() {
        let mut reports = ZPassReports::default();
        let va = 0x10_0000;
        let frame = 0x20_0000;
        let page = reports.page_id((va, frame)).unwrap();
        let rgen = (1, 1);

        // Cache hit succeeds with matching mapping and report-state generations.
        reports.store_cached_page(va, frame, page, Some(10), Some(20), rgen, u64::MAX);
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20), rgen),
            Some((frame, page, u64::MAX))
        );
        // Recording a clean dirty-surface generation updates both `last_cached` and `page_cache`.
        reports.mark_verified_no_dirty_surface(va, 7);
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20), rgen),
            Some((frame, page, 7))
        );
        reports.last_cached = None;
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20), rgen),
            Some((frame, page, 7))
        );
        // Unknown mapping epochs never hit cache.
        assert_eq!(reports.lookup_cached_page(va, None, Some(20), rgen), None);
        assert_eq!(reports.lookup_cached_page(va, Some(10), None, rgen), None);
        // Remap (`gmmu_gen` or `host_epoch` bump) invalidates cache.
        assert_eq!(
            reports.lookup_cached_page(va, Some(11), Some(20), rgen),
            None
        );
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(21), rgen),
            None
        );
        // Landing/replacement (`inval_gen`) or narrowing (`report_narrow_gen`) invalidates cache.
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20), (2, 1)),
            None
        );
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20), (1, 2)),
            None
        );
        // Worker reset clears cache completely.
        reports.on_worker_reset();
        assert_eq!(
            reports.lookup_cached_page(va, Some(10), Some(20), rgen),
            None
        );
    }
}
