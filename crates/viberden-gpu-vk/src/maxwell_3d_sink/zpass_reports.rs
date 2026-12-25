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
use super::dirty_ssbo::{ReportInsertStatus, ssbo_producer_id};
use super::worker::{WorkerMsg, ZPassMsg};
use crate::maxwell_3d::{ZPassReportTarget, report_page_id};
use crate::resident_surfaces::FxHashMap;

const PAGE_BYTES: u64 = 0x1000;
/// Pages with an id of their own. Reports on any further page are written at once.
const MAX_REPORT_PAGES: usize = 1 << 16;

/// Counter the worker was told to add to, and the ids of the pages that got reports.
#[derive(Default)]
pub(super) struct ZPassReports {
    selected: Option<ChannelHandle>,
    page_ids: FxHashMap<(u64, u64), u64>,
}

impl ZPassReports {
    /// A new worker counts for nobody.
    pub(super) fn on_worker_reset(&mut self) {
        self.selected = None;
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
        let phys = self.phys_range_cache.resolve(
            GpuVAddr::new(page_va),
            ByteLen::new(PAGE_BYTES),
            &*bus,
        )?;
        let &[(frame, PAGE_BYTES)] = &*phys else {
            return Ok(false);
        };
        let (page, require_existing) = match report.value {
            Maxwell3dReportValue::ZPass(_) => (self.zpass_reports.page_id((page_va, frame)), false),
            // Only waits when the page does: writing it at once would make this thread wait for the
            // draws that the reports beside it count.
            Maxwell3dReportValue::Known(_) => {
                (self.zpass_reports.known_page_id((page_va, frame)), true)
            }
        };
        let Some(page) = page else {
            return Ok(false);
        };
        // Bytes the GPU wrote there before the report must reach memory first.
        if self.dirty_surfaces.overlaps(&phys)
            || !self
                .dirty_ssbos
                .check_report_page(page, frame, require_existing)
        {
            return Ok(false);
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
        // The worker must know the report before anyone can find the page and ask for it.
        self.send_async_worker_msg(WorkerMsg::ZPass(ZPassMsg::Report(report.value, target)))?;
        let status =
            self.dirty_ssbos
                .insert_report_fast(page, (page_va, frame), (start, end), work_seq.get());
        let producer = ssbo_producer_id(page);
        let whole_page = [(frame, PAGE_BYTES)];
        match status {
            ReportInsertStatus::Created => {
                // Arm the whole 4 KiB physical page once when the first report lands on it;
                // subsequent reports on the same page inherit the page-level NoAccess guard.
                bus.mark_gpu_image_producer_ranges(producer, &whole_page, work_seq)?;
            }
            ReportInsertStatus::ExistingEarlyLanding => {
                // Advance work_seq so any concurrent early landing observes the newer report.
                bus.advance_gpu_image_producer_work_seq(producer, &whole_page, work_seq)?;
            }
            ReportInsertStatus::Existing => {}
        }
        Ok(true)
    }
}
