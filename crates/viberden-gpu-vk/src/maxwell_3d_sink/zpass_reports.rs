//! Reports of the 3D engine, from the guest stream to its memory.
//!
//! A count of samples that pass the depth test usually lands later: the page it goes to is
//! registered as written by the GPU, like a storage buffer, and whoever reads the page gets the
//! value then. A report whose value is already known is written at once, unless its page has
//! counts waiting: then it waits with them, so that it neither lands the page nor overtakes them.

use std::sync::mpsc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_gpu_core::{Maxwell3dReportValue, Maxwell3dReportWrite};
use viberden_types::ChannelHandle;

use super::VkMaxwell3dSink;
use super::data_stage::PreparedZPassReport;
use super::worker::{WorkerMsg, ZPassMsg};
use crate::maxwell_3d::report_page_id;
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
        let prepared = self.prepare_zpass_report(report, bus)?;
        self.finish_zpass_report(prepared, report, bus)
    }

    /// Runs the Image phase of a Maxwell 3D query/counter report: dispatches deferred reports to
    /// `VulkanWorker` or executes immediate synchronous writes without mutating `DirtySsboIndex`
    /// or `work_seq`.
    fn finish_zpass_report(
        &mut self,
        prepared: PreparedZPassReport,
        report: &Maxwell3dReportWrite,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if let PreparedZPassReport::Deferred(value, target) = prepared {
            // The worker may bring it to memory at once, which must know by then whose bytes these
            // are. Whoever finds the page and asks for it waits until these commands are over.
            return self.send_async_worker_msg(WorkerMsg::ZPass(ZPassMsg::Report(value, target)));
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_zpass_report_separates_deferred_and_immediate_without_worker() {
        use std::sync::Arc;
        use viberden_gpu_core::maxwell::GpuMemoryReader;
        use viberden_policy::GpuResidencyMode;
        use viberden_types::{ByteLen, GpuVAddr, WorkSeq};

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

        // First ZPass report registers in DirtySsboIndex and returns Deferred without spawning a worker.
        let prepared = sink.prepare_zpass_report(&zpass_report, &mut bus).unwrap();
        assert!(matches!(
            prepared,
            PreparedZPassReport::Deferred(Maxwell3dReportValue::ZPass(c), t)
                if c == chan && t.offset == 0 && t.byte_len == 16 && t.write_seq > 0
        ));
        assert!(sink.worker.is_none());
        assert_eq!(sink.dirty_ssbos.count(), 1);

        // A Known report on an untracked page falls back to Immediate.
        let known_other = Maxwell3dReportWrite {
            addr: GpuVAddr::new(0x5000),
            byte_len: 4,
            value: Maxwell3dReportValue::Known(42),
        };
        assert_eq!(
            sink.prepare_zpass_report(&known_other, &mut bus).unwrap(),
            PreparedZPassReport::Immediate
        );

        // Overlapping a dirty surface forces Immediate even on a new page.
        sink.dirty_surfaces.pre_mark(1, Arc::from([(0x8000, 0x1000)]));
        let zpass_dirty_surf = Maxwell3dReportWrite {
            addr: GpuVAddr::new(0x8000),
            byte_len: 16,
            value: Maxwell3dReportValue::ZPass(chan),
        };
        assert_eq!(
            sink.prepare_zpass_report(&zpass_dirty_surf, &mut bus)
                .unwrap(),
            PreparedZPassReport::Immediate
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
