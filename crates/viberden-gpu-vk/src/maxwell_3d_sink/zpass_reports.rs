//! Reports of the counter of samples that pass the depth test, from the guest stream to its memory.
//!
//! A report usually lands later: the page it goes to is registered as written by the GPU, like a
//! storage buffer, and whoever reads the page gets the value then.

use std::sync::mpsc;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus};
use viberden_gpu_core::{Maxwell3dZPassReport, counter_report_bytes};
use viberden_policy::GpuResidencyMode;
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr};

use super::VkMaxwell3dSink;
use super::dirty_ssbo::ssbo_producer_id;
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

    fn page_id(&mut self, page: (u64, u64)) -> Option<u64> {
        if let Some(&id) = self.page_ids.get(&page) {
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

    pub(super) fn write_zpass_report(
        &mut self,
        report: &Maxwell3dZPassReport,
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<(), GpuExecError> {
        if self.config.residency_mode == GpuResidencyMode::Resident
            && self.defer_zpass_report(report, bus)?
        {
            return Ok(());
        }
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        let msg = WorkerMsg::ZPass(ZPassMsg::Read(report.channel, reply_tx));
        if self.ensure_worker_flushed()?.send(msg).is_err() {
            self.last_vk_error = Some(String::from("vk_worker_disconnected"));
            return Err(GpuExecError::InvalidSurface("vk_worker_disconnected"));
        }
        let value = self.finish_worker_reply(reply_rx.recv())?;
        let bytes = counter_report_bytes(value, bus.timestamp_ns());
        let wanted = bytes.get(..usize::from(report.byte_len));
        bus.write_gpu(report.addr, wanted.unwrap_or(&bytes))
    }

    /// Leaves the report to whoever reads its page. Returns `false` when it must be written now.
    fn defer_zpass_report(
        &mut self,
        report: &Maxwell3dZPassReport,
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
        let Some(page) = self.zpass_reports.page_id((page_va, frame)) else {
            return Ok(false);
        };
        // Bytes the GPU wrote there before the report must reach memory first.
        if self.dirty_surfaces.overlaps(&phys)
            || self.dirty_ssbos.page_has_other_record(page, frame)
        {
            return Ok(false);
        }
        let Ok(offset) = u16::try_from(start) else {
            return Ok(false);
        };
        let target = ZPassReportTarget {
            page,
            offset,
            byte_len: report.byte_len,
            timestamp_ns: bus.timestamp_ns(),
        };
        // The worker must know the report before anyone can find the page and ask for it.
        self.send_async_worker_msg(WorkerMsg::ZPass(ZPassMsg::Report(report.channel, target)))?;
        let work_seq = self.next_work_seq();
        if self
            .dirty_ssbos
            .insert_report(page, (page_va, frame), (start, end), work_seq.get())
        {
            bus.mark_gpu_image_producer_ranges(ssbo_producer_id(page), &phys, work_seq)?;
        }
        Ok(true)
    }
}
