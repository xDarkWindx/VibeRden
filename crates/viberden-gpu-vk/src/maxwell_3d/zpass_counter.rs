//! Counters of samples that pass the depth test, measured with Vulkan occlusion queries.
//!
//! The guest reads a counter that grows with every draw, while a Vulkan query measures one stretch
//! of draws inside a render pass. [`ZPassLedger`] keeps the stretches, clears and reports in the
//! order of the stream and adds them up once the GPU finished them.

use std::collections::VecDeque;
use std::time::Instant;

use ash::vk;
use viberden_gpu_core::maxwell::{Maxwell3dReportValue, counter_report_bytes};
use viberden_types::{ChannelHandle, GpuFenceSeq};

use super::perf::Vk3dPerfAtomics;
use super::ssbos::{NULL_SSBO_CONTENT_ID, SCRATCH_SSBO_CONTENT_ID};
use super::{Maxwell3dVkSession, Res, SsboReadback, finished_err};
use crate::VkBackendError as E;
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::resident_surfaces::FxHashMap;
use crate::resources::dev_handles;

const QUERIES_PER_POOL: u32 = 4096;
const PAGE_BYTES: usize = 0x1000;
const PAGE_MASK_WORDS: usize = PAGE_BYTES / 64;

/// First id of the guest pages that hold reports. They share the index of bytes the GPU wrote with
/// the storage buffers, whose ids count up from 1.
const FIRST_REPORT_PAGE_ID: u64 = 0x8000_0000;

/// Id of the `index`-th guest page that holds reports.
pub(crate) const fn report_page_id(index: u32) -> u64 {
    FIRST_REPORT_PAGE_ID | (index as u64 & (FIRST_REPORT_PAGE_ID - 1))
}

/// Whether an id of the index of bytes the GPU wrote is a page of reports.
pub(crate) const fn is_report_page_id(id: u64) -> bool {
    id >= FIRST_REPORT_PAGE_ID && id != NULL_SSBO_CONTENT_ID && id != SCRATCH_SSBO_CONTENT_ID
}

/// Occlusion query of one stretch of draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct QuerySlot {
    pool: vk::QueryPool,
    index: u32,
}

/// Where a report goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ZPassReportTarget {
    /// Page of the report, from [`report_page_id`].
    pub(crate) page: u64,
    /// Offset in the page. The report ends within it.
    pub(crate) offset: u16,
    /// `4` or `16`.
    pub(crate) byte_len: u8,
    /// Number of the write, for whoever brings the page to memory before it is asked for.
    pub(crate) write_seq: u64,
    pub(crate) gpu_ticks: u64,
}

/// Query of a draw that is submitted alone, and how precise it is.
pub(super) type LoneDrawQuery = (QuerySlot, vk::QueryControlFlags);

#[derive(Debug, Clone, Copy)]
enum CounterEvent {
    Samples(ChannelHandle, QuerySlot),
    Clear(ChannelHandle),
    Report(Maxwell3dReportValue, ZPassReportTarget),
}

/// Bytes of a page that reports wrote, from an offset in it.
pub(crate) type ReportRun = (usize, Vec<u8>);

/// Report bytes of one guest page that did not reach guest memory yet.
struct ReportPage {
    bytes: Box<[u8; PAGE_BYTES]>,
    written: [u64; PAGE_MASK_WORDS],
    /// Bitmask of which 64-byte words in `written` are non-zero.
    written_word_mask: u64,
    /// Reports whose value is not known yet.
    waiting: u32,
    /// Number of the last report.
    write_seq: u64,
    /// Whether the last value became known since somebody offered the page to memory.
    is_news: bool,
}

impl ReportPage {
    fn new() -> Self {
        Self {
            bytes: Box::new([0; PAGE_BYTES]),
            written: [0; PAGE_MASK_WORDS],
            written_word_mask: 0,
            waiting: 0,
            write_seq: 0,
            is_news: false,
        }
    }

    fn write(&mut self, offset: usize, report: &[u8]) {
        let end = offset.saturating_add(report.len());
        let Some(dst) = self.bytes.get_mut(offset..end) else {
            return;
        };
        dst.copy_from_slice(report);
        for byte in offset..end {
            let word_idx = byte / 64;
            if let Some(word) = self.written.get_mut(word_idx) {
                *word |= 1 << (byte % 64);
                self.written_word_mask |= 1_u64 << word_idx;
            }
        }
    }

    /// The written bytes as `(offset, bytes)` runs.
    fn written_runs(&self) -> Vec<(usize, Vec<u8>)> {
        let mut runs: Vec<(usize, Vec<u8>)> = Vec::new();
        let mut mask = self.written_word_mask;
        if mask == 0 {
            return runs;
        }
        let mut run_start: Option<usize> = None;
        let mut prev_word: usize = usize::MAX;
        while mask != 0 {
            let word_idx = mask.trailing_zeros() as usize;
            mask &= mask.wrapping_sub(1);
            if prev_word != usize::MAX
                && word_idx > prev_word.saturating_add(1)
                && let Some(start) = run_start.take()
            {
                let end = prev_word.saturating_add(1).saturating_mul(64);
                if let Some(slice) = self.bytes.get(start..end) {
                    runs.push((start, slice.to_vec()));
                }
            }
            prev_word = word_idx;
            let Some(&word_raw) = self.written.get(word_idx) else {
                break;
            };
            let base = word_idx.saturating_mul(64);
            if word_raw == u64::MAX {
                if run_start.is_none() {
                    run_start = Some(base);
                }
                continue;
            }
            let mut word = word_raw;
            let mut bit = 0usize;
            while bit < 64 {
                if let Some(start) = run_start {
                    let ones = (!word).trailing_zeros() as usize;
                    let take = ones.min(64usize.saturating_sub(bit));
                    bit = bit.saturating_add(take);
                    if bit < 64 {
                        let end = base.saturating_add(bit);
                        if let Some(slice) = self.bytes.get(start..end) {
                            runs.push((start, slice.to_vec()));
                        }
                        run_start = None;
                        word >>= take;
                    }
                } else {
                    let zeros = word.trailing_zeros() as usize;
                    let skip = zeros.min(64usize.saturating_sub(bit));
                    bit = bit.saturating_add(skip);
                    if bit < 64 {
                        run_start = Some(base.saturating_add(bit));
                        word >>= skip;
                    }
                }
            }
        }
        if let Some(start) = run_start
            && prev_word != usize::MAX
            && let Some(slice) = self
                .bytes
                .get(start..prev_word.saturating_add(1).saturating_mul(64).min(PAGE_BYTES))
        {
            runs.push((start, slice.to_vec()));
        }
        runs
    }

    fn take_written(&mut self) -> Vec<(usize, Vec<u8>)> {
        let runs = self.written_runs();
        let mut mask = self.written_word_mask;
        while mask != 0 {
            let word_idx = mask.trailing_zeros() as usize;
            mask &= mask.wrapping_sub(1);
            if let Some(slot) = self.written.get_mut(word_idx) {
                *slot = 0;
            }
        }
        self.written_word_mask = 0;
        runs
    }
}

/// Counters, and what happened to them that the GPU did not finish yet, in the order of the stream.
#[derive(Default)]
pub(crate) struct ZPassLedger {
    /// Counter the next draws add to.
    selected: Option<ChannelHandle>,
    /// Events of the command buffer being recorded.
    recording: Vec<CounterEvent>,
    /// Reusable cleared event buffer recycled from `settle()` to avoid per-submit allocations.
    recycled_events: Vec<CounterEvent>,
    /// Events of the submitted command buffers, oldest first.
    submitted: VecDeque<(u64, Vec<CounterEvent>)>,
    totals: FxHashMap<ChannelHandle, u64>,
    pages: FxHashMap<u64, ReportPage>,
    /// Page IDs whose `is_news` became `true` since the last `land_known_pages` call.
    news_pages: Vec<u64>,
    /// Reports of all pages whose value is not known yet.
    waiting: u64,
    /// Whether a page has news.
    has_news: bool,
}

impl ZPassLedger {
    pub(crate) fn select(&mut self, counter: Option<ChannelHandle>) {
        self.selected = counter;
    }

    pub(crate) fn clear(&mut self, counter: ChannelHandle) {
        self.recording.push(CounterEvent::Clear(counter));
    }

    pub(crate) fn report(&mut self, value: Maxwell3dReportValue, target: ZPassReportTarget) {
        let page = self
            .pages
            .entry(target.page)
            .or_insert_with(ReportPage::new);
        page.waiting = page.waiting.saturating_add(1);
        page.write_seq = target.write_seq;
        self.waiting = self.waiting.saturating_add(1);
        self.recording.push(CounterEvent::Report(value, target));
    }

    fn samples(&mut self, counter: ChannelHandle, query: QuerySlot) {
        self.recording.push(CounterEvent::Samples(counter, query));
    }

    /// Ties the events recorded so far to the submission that finishes them.
    pub(crate) fn seal(&mut self, fence: u64) {
        if !self.recording.is_empty() {
            let mut next_buf = std::mem::take(&mut self.recycled_events);
            next_buf.clear();
            let events = std::mem::replace(&mut self.recording, next_buf);
            self.submitted.push_back((fence, events));
        }
    }

    #[inline]
    fn has_submitted_up_to(&self, completed: u64) -> bool {
        self.submitted
            .front()
            .is_some_and(|&(fence, _)| fence <= completed)
    }

    /// The queries of everything finished at `completed`.
    fn finished_queries(&self, completed: u64) -> impl Iterator<Item = QuerySlot> {
        (self.submitted.iter())
            .take_while(move |&&(fence, _)| fence <= completed)
            .flat_map(|(_, events)| events)
            .filter_map(|event| match event {
                CounterEvent::Samples(_, query) => Some(*query),
                _ => None,
            })
    }

    /// Adds up everything finished at `completed`. `read` returns the samples of a finished query.
    pub(crate) fn settle(&mut self, completed: u64, mut read: impl FnMut(QuerySlot) -> u64) {
        while self
            .submitted
            .front()
            .is_some_and(|&(fence, _)| fence <= completed)
        {
            let Some((_, mut events)) = self.submitted.pop_front() else {
                break;
            };
            for event in events.drain(..) {
                match event {
                    CounterEvent::Samples(counter, query) => {
                        let total = self.totals.entry(counter).or_insert(0);
                        *total = total.wrapping_add(read(query));
                    }
                    CounterEvent::Clear(counter) => {
                        self.totals.insert(counter, 0);
                    }
                    CounterEvent::Report(value, target) => {
                        let value = match value {
                            Maxwell3dReportValue::ZPass(counter) => self.total(counter),
                            Maxwell3dReportValue::Known(value) => u64::from(value),
                        };
                        let report = counter_report_bytes(value, target.gpu_ticks);
                        self.waiting = self.waiting.saturating_sub(1);
                        if let Some(page) = self.pages.get_mut(&target.page) {
                            page.waiting = page.waiting.saturating_sub(1);
                            if page.waiting == 0 && !page.is_news {
                                page.is_news = true;
                                self.has_news = true;
                                self.news_pages.push(target.page);
                            }
                            let bytes = report
                                .get(..usize::from(target.byte_len))
                                .unwrap_or(&report);
                            page.write(usize::from(target.offset), bytes);
                        }
                    }
                }
            }
            if events.capacity() <= 16_384 && events.capacity() > self.recycled_events.capacity() {
                self.recycled_events = events;
            }
        }
    }

    /// Adds up everything recorded, when nothing was drawn since the last time.
    pub(crate) fn settle_without_draws(&mut self) {
        self.seal(0);
        self.settle(0, |_| 0);
    }

    pub(crate) fn total(&self, counter: ChannelHandle) -> u64 {
        self.totals.get(&counter).copied().unwrap_or(0)
    }

    /// Whether a report of these pages (all of them without `ids`) waits for the GPU.
    fn waits_for(&self, ids: Option<&[u64]>) -> bool {
        match ids {
            Some(ids) => ids
                .iter()
                .any(|id| self.pages.get(id).is_some_and(|page| page.waiting > 0)),
            None => self.pages.values().any(|page| page.waiting > 0),
        }
    }

    fn records_report_of(&self, ids: Option<&[u64]>) -> bool {
        self.recording.iter().any(|event| {
            matches!(event, CounterEvent::Report(_, target)
                if ids.is_none_or(|ids| ids.contains(&target.page)))
        })
    }

    /// Whether draws, submitted or not, are to make reports known.
    const fn has_reports_coming(&self) -> bool {
        self.waiting > 0
    }

    /// Offers each page whose reports are all known to `try_land`, once: its id, the number of its
    /// last report and its bytes. Forgets those that it takes.
    fn collect_known_pages(&mut self) -> Vec<(u64, u64, Vec<ReportRun>)> {
        if !std::mem::take(&mut self.has_news) {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut news = std::mem::take(&mut self.news_pages);
        for id in news.drain(..) {
            let mut empty_remove = false;
            if let Some(page) = self.pages.get_mut(&id)
                && std::mem::take(&mut page.is_news)
                && page.waiting == 0
            {
                let runs = page.written_runs();
                if runs.is_empty() {
                    empty_remove = true;
                } else {
                    out.push((id, page.write_seq, runs));
                }
            }
            if empty_remove {
                let _ = self.pages.remove(&id);
            }
        }
        self.news_pages = news;
        out
    }

    fn finalize_known_pages(&mut self, landed: &[(u64, bool)]) {
        for &(id, ok) in landed {
            if ok {
                let _ = self.pages.remove(&id);
            }
        }
    }

    #[cfg(test)]
    fn land_known_pages(&mut self, mut try_land: impl FnMut(u64, u64, &[ReportRun]) -> bool) {
        if !std::mem::take(&mut self.has_news) {
            return;
        }
        let mut news = std::mem::take(&mut self.news_pages);
        for id in news.drain(..) {
            let remove = if let Some(page) = self.pages.get_mut(&id) {
                if !std::mem::take(&mut page.is_news) || page.waiting > 0 {
                    false
                } else {
                    let runs = page.written_runs();
                    runs.is_empty() || try_land(id, page.write_seq, &runs)
                }
            } else {
                false
            };
            if remove {
                let _ = self.pages.remove(&id);
            }
        }
        self.news_pages = news;
    }

    /// Takes the known report bytes of these pages (all of them without `ids`).
    pub(crate) fn take_pages(&mut self, ids: Option<&[u64]>) -> Vec<SsboReadback> {
        let mut out = Vec::new();
        self.pages.retain(|&id, page| {
            if ids.is_some_and(|ids| !ids.contains(&id)) {
                return true;
            }
            let runs = page.take_written();
            if !runs.is_empty() {
                out.push((id, runs));
            }
            page.waiting > 0
        });
        out
    }
}

/// The stretches of queries that follow each other in one pool, from `slots` in their order.
fn stretches(slots: &[QuerySlot]) -> impl Iterator<Item = &[QuerySlot]> {
    slots.chunk_by(|a, b| a.pool == b.pool && a.index.checked_add(1) == Some(b.index))
}

/// The ledger of a session with the Vulkan queries that measure its stretches.
#[derive(Default)]
pub(super) struct ZPassCounters {
    pub(super) ledger: ZPassLedger,
    /// Query open in the active render pass.
    open: Option<(ChannelHandle, QuerySlot)>,
    pools: Vec<vk::QueryPool>,
    /// Queries that were reset and nobody uses.
    free: Vec<QuerySlot>,
}

impl ZPassCounters {
    fn take_query(&mut self, dev: &ash::Device) -> Res<QuerySlot> {
        if self.free.is_empty() {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::OCCLUSION)
                .query_count(QUERIES_PER_POOL);
            // SAFETY: `dev` is live and `info` describes a valid occlusion query pool.
            let pool = unsafe { dev.create_query_pool(&info, None) }
                .map_err(|e| vk_err("vkCreateQueryPool", e))?;
            self.pools.push(pool);
            // SAFETY: `hostQueryReset` is enabled and no command buffer uses the new pool.
            unsafe { dev.reset_query_pool(pool, 0, QUERIES_PER_POOL) };
            // The last one is taken first, so draws use consecutive queries.
            self.free.extend(
                (0..QUERIES_PER_POOL)
                    .rev()
                    .map(|index| QuerySlot { pool, index }),
            );
        }
        self.free
            .pop()
            .ok_or(E::RecorderStateViolation("zpass_query_pool_empty"))
    }

    /// Closes the open query, if any. `cb` must be in the render pass the query was opened in.
    pub(super) fn end_query(&mut self, dev: &ash::Device, cb: vk::CommandBuffer) {
        if let Some((_, slot)) = self.open.take() {
            // SAFETY: the query was opened in this command buffer and in the active render pass.
            unsafe { dev.cmd_end_query(cb, slot.pool, slot.index) };
        }
    }

    pub(super) fn settle(&mut self, dev: &ash::Device, completed: u64) -> Res<()> {
        if !self.ledger.has_submitted_up_to(completed) {
            return Ok(());
        }
        let mut slots: Vec<_> = self.ledger.finished_queries(completed).collect();
        if slots.is_empty() {
            self.ledger.settle(completed, |_| 0);
            return Ok(());
        }
        slots.sort_unstable();
        let mut samples = vec![[0_u64; 2]; slots.len()];
        let mut outcome = Ok(());
        let mut rest = samples.as_mut_slice();
        // The driver maps the memory of a pool for each call.
        for stretch in stretches(&slots) {
            let (Some(first), Some((results, others))) =
                (stretch.first(), rest.split_at_mut_checked(stretch.len()))
            else {
                break;
            };
            rest = others;
            let count = u32::try_from(stretch.len()).unwrap_or(0);
            let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
            // SAFETY: the submissions that used the queries finished, and `results` holds both
            // values for each of them.
            let read =
                unsafe { dev.get_query_pool_results(first.pool, first.index, results, flags) };
            // SAFETY: `hostQueryReset` is enabled and the GPU no longer uses the queries.
            unsafe { dev.reset_query_pool(first.pool, first.index, count) };
            outcome = outcome.and(were_read(read));
        }
        self.ledger.settle(completed, |slot| {
            let at = slots.binary_search(&slot);
            let samples = at.ok().and_then(|at| samples.get(at));
            samples.map_or(0, |&samples| counted_samples(samples))
        });
        // The last one is taken first, so draws use consecutive queries.
        self.free.extend(slots.into_iter().rev());
        outcome
    }

    /// Destroys the queries. The device must be idle.
    pub(super) fn destroy(&mut self, dev: &ash::Device) {
        self.free.clear();
        for pool in self.pools.drain(..) {
            // SAFETY: the caller waited for the device.
            unsafe { dev.destroy_query_pool(pool, None) };
        }
    }
}

/// The samples of a query and whether it has a result. One whose draw was never recorded has none
/// and counts nothing.
const fn counted_samples([samples, is_there]: [u64; 2]) -> u64 {
    if is_there == 0 { 0 } else { samples }
}

/// Whether queries were read once their submissions finished. Some may have no result.
fn were_read(read: Result<(), vk::Result>) -> Res<()> {
    match read {
        Ok(()) | Err(vk::Result::NOT_READY) => Ok(()),
        Err(e) => Err(vk_err("vkGetQueryPoolResults", e)),
    }
}

/// Records one draw inside its own query, for the paths that submit every draw alone.
pub(super) fn record_counted<T>(
    dev: &ash::Device,
    cb: vk::CommandBuffer,
    query: Option<LoneDrawQuery>,
    draw: impl FnOnce() -> T,
) -> T {
    if let Some((slot, flags)) = query {
        // SAFETY: `cb` is inside a render pass, and the query was reset and is not in use.
        unsafe { dev.cmd_begin_query(cb, slot.pool, slot.index, flags) };
    }
    let out = draw();
    if let Some((slot, _)) = query {
        // SAFETY: the query was opened above, in the same render pass.
        unsafe { dev.cmd_end_query(cb, slot.pool, slot.index) };
    }
    out
}

impl Maxwell3dVkSession {
    /// Without `occlusionQueryPrecise` a query only tells whether any sample passed, which is all
    /// that conditional rendering asks.
    fn zpass_query_flags(&self) -> vk::QueryControlFlags {
        if self
            .context
            .as_ref()
            .is_some_and(VkHeadlessContext::occlusion_query_precise_enabled)
        {
            vk::QueryControlFlags::PRECISE
        } else {
            vk::QueryControlFlags::empty()
        }
    }

    /// Counts the samples of the next draw of the active render pass, or stops counting.
    pub(super) fn count_zpass_of_next_draw(
        &mut self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
    ) -> Res<()> {
        let selected = self.zpass.ledger.selected;
        if self.zpass.open.map(|(counter, _)| counter) == selected {
            return Ok(());
        }
        self.zpass.end_query(dev, cb);
        if let Some(counter) = selected {
            let slot = self.zpass.take_query(dev)?;
            let flags = self.zpass_query_flags();
            // SAFETY: `cb` is inside a render pass, and the query was reset and is not in use.
            unsafe { dev.cmd_begin_query(cb, slot.pool, slot.index, flags) };
            self.zpass.open = Some((counter, slot));
            self.zpass.ledger.samples(counter, slot);
        }
        Ok(())
    }

    /// Query for a draw that is recorded and submitted alone.
    pub(super) fn zpass_query_of_lone_draw(&mut self) -> Res<Option<LoneDrawQuery>> {
        let Some(counter) = self.zpass.ledger.selected else {
            return Ok(None);
        };
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (_, dev) = dev_handles(ctx)?;
        let slot = self.zpass.take_query(dev)?;
        self.zpass.ledger.samples(counter, slot);
        Ok(Some((slot, self.zpass_query_flags())))
    }

    /// Ends the stretch being measured, so the next event comes after its draws.
    fn end_zpass_stretch(&mut self) -> Res<()> {
        if self.zpass.open.is_some() {
            let cb = self
                .pending_cb
                .ok_or(E::RecorderStateViolation("zpass_query_without_batch"))?;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            self.zpass.end_query(dev, cb);
        }
        Ok(())
    }

    /// Without a command buffer being recorded, the events depend only on submitted work.
    fn seal_zpass_without_batch(&mut self) {
        if self.pending_cb.is_none() {
            self.zpass.ledger.seal(self.fence_seq.get());
        }
    }

    pub(super) fn seal_zpass_of_submission(&mut self, cb: vk::CommandBuffer, fence: GpuFenceSeq) {
        // The events belong to the batch, which may still be recording when another one goes out.
        if self.pending_cb.is_none_or(|batch| batch == cb) {
            self.zpass.ledger.seal(fence.get());
        }
    }

    pub(crate) fn select_zpass_counter(&mut self, counter: Option<ChannelHandle>) {
        self.zpass.ledger.select(counter);
    }

    pub(crate) fn clear_zpass_counter(&mut self, counter: ChannelHandle) -> Res<()> {
        self.end_zpass_stretch()?;
        self.zpass.ledger.clear(counter);
        self.seal_zpass_without_batch();
        Ok(())
    }

    pub(crate) fn write_report(
        &mut self,
        value: Maxwell3dReportValue,
        target: ZPassReportTarget,
    ) -> Res<()> {
        if matches!(value, Maxwell3dReportValue::ZPass(_)) {
            self.end_zpass_stretch()?;
        }
        self.zpass.ledger.report(value, target);
        self.seal_zpass_without_batch();
        Ok(())
    }

    /// Value of a counter after every draw recorded so far.
    pub(crate) fn read_zpass_counter(&mut self, counter: ChannelHandle) -> Res<u64> {
        self.settle_zpass_counters()?;
        Ok(self.zpass.ledger.total(counter))
    }

    fn settle_zpass_counters(&mut self) -> Res<()> {
        self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::ZpassSync)?;
        self.seal_zpass_without_batch();
        while let Some(&(fence, _)) = self.zpass.ledger.submitted.front() {
            self.wait_and_settle_zpass(fence)?;
        }
        Ok(())
    }

    pub(crate) const fn has_zpass_reports_coming(&self) -> bool {
        self.zpass.ledger.has_reports_coming()
    }

    pub(crate) fn has_zpass_work_to_land(&self) -> bool {
        self.zpass.ledger.has_news || !self.zpass.ledger.submitted.is_empty()
    }

    /// Submits what a report still waits for, which nobody else may do before the guest looks.
    pub(crate) fn submit_recorded_reports(&mut self) -> Res<()> {
        if self.zpass.ledger.records_report_of(None) {
            self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::QuietRep)?;
            self.seal_zpass_without_batch();
        }
        Ok(())
    }

    /// Settles completed timeline fences and returns all known report pages ready to land.
    pub(crate) fn collect_known_reports(&mut self) -> Res<Vec<(u64, u64, Vec<ReportRun>)>> {
        if let Some(&(fence, _)) = self.zpass.ledger.submitted.front() {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, dev) = dev_handles(ctx)?;
            // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
            let completed = unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }
                .map_err(|e| vk_err("vkGetSemaphoreCounterValue", e))?;
            if fence <= completed {
                self.zpass.settle(dev, completed)?;
            }
        }
        Ok(self.zpass.ledger.collect_known_pages())
    }

    /// Removes report pages whose batched landing succeeded.
    pub(crate) fn finalize_known_reports(&mut self, landed: &[(u64, bool)]) {
        self.zpass.ledger.finalize_known_pages(landed);
    }

    fn wait_and_settle_zpass(&mut self, fence: u64) -> Res<()> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
        let completed = unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }
            .map_err(|e| vk_err("vkGetSemaphoreCounterValue", e))?;
        if completed < fence {
            let t0 = Instant::now();
            wait_timeline_semaphore_raw(dev, h.timeline_semaphore, GpuFenceSeq::new(fence))
                .map_err(|e| vk_err("vkWaitSemaphores", e))?;
            Vk3dPerfAtomics::add_ns(&self.perf.vk_submit_wait_ns, t0);
        }
        self.zpass.settle(dev, completed.max(fence))
    }

    /// Takes the report bytes of these pages (all of them without `ids`), waiting for the draws they
    /// count.
    pub(crate) fn take_zpass_report_pages(
        &mut self,
        ids: Option<&[u64]>,
    ) -> Res<Vec<SsboReadback>> {
        self.finish_zpass_reports(ids)?;
        Ok(self.zpass.ledger.take_pages(ids))
    }

    /// Waits for the draws that the reports of these pages count.
    pub(crate) fn finish_zpass_reports(&mut self, ids: Option<&[u64]>) -> Res<()> {
        if self.zpass.ledger.waits_for(ids) {
            if self.zpass.ledger.records_report_of(ids) {
                self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::ZpassSync)?;
                self.seal_zpass_without_batch();
            }
            while self.zpass.ledger.waits_for(ids) {
                let Some(&(fence, _)) = self.zpass.ledger.submitted.front() else {
                    return Err(E::RecorderStateViolation("zpass_report_never_submitted"));
                };
                self.wait_and_settle_zpass(fence)?;
            }
        }
        Ok(())
    }

    /// Takes the counters and the reports that did not land, for the session that replaces this one.
    pub(crate) fn take_zpass_ledger(&mut self) -> Res<ZPassLedger> {
        self.settle_zpass_counters()?;
        Ok(std::mem::take(&mut self.zpass.ledger))
    }

    pub(crate) fn restore_zpass_ledger(&mut self, ledger: ZPassLedger) {
        self.zpass.ledger = ledger;
    }
}

#[cfg(test)]
mod tests {
    use crate::by_address::tests::Dice;
    use ash::vk;
    use ash::vk::Handle;
    use viberden_gpu_core::{Maxwell3dReportValue, counter_report_bytes};
    use viberden_types::ChannelHandle;

    use super::{
        PAGE_BYTES, QuerySlot, ReportPage, ZPassLedger, ZPassReportTarget, counted_samples,
        is_report_page_id, report_page_id, stretches, were_read,
    };
    use crate::maxwell_3d::{NULL_SSBO_CONTENT_ID, SCRATCH_SSBO_CONTENT_ID};

    fn counter(index: u32) -> ChannelHandle {
        ChannelHandle::from_raw_parts(index, 1).unwrap()
    }

    /// A query whose draws let `samples` samples through.
    fn query(samples: u32) -> QuerySlot {
        QuerySlot {
            pool: vk::QueryPool::null(),
            index: samples,
        }
    }

    fn target(page: u32, offset: u16, byte_len: u8) -> ZPassReportTarget {
        ZPassReportTarget {
            page: report_page_id(page),
            offset,
            byte_len,
            write_seq: u64::from(offset),
            gpu_ticks: u64::from(offset),
        }
    }

    fn settle(ledger: &mut ZPassLedger, completed: u64) {
        ledger.settle(completed, |slot| u64::from(slot.index));
    }

    fn report(value: u64, offset: u16) -> Vec<u8> {
        counter_report_bytes(value, u64::from(offset)).to_vec()
    }

    #[test]
    fn the_runs_of_a_page_are_the_bytes_that_were_written() {
        let mut dice = Dice(7);
        // What a round takes is not there in the next one.
        let mut page = ReportPage::new();
        for round in 0..500 {
            let mut wanted = [None; PAGE_BYTES];
            // Full words of the mask, empty ones and halves, one beside the other.
            for _ in 0..dice.roll(60) {
                let len = [4, 16, 64, 128][usize::try_from(dice.roll(4)).unwrap()];
                let at = usize::try_from(dice.roll(256)).unwrap() * 16;
                let at = at.min(PAGE_BYTES - len);
                let value = u8::try_from(dice.roll(256)).unwrap();
                page.write(at, &vec![value; len]);
                wanted[at..at + len].fill(Some(value));
            }
            let mut found = [None; PAGE_BYTES];
            let mut last_end = None;
            for (at, bytes) in page.take_written() {
                assert!(last_end.is_none_or(|end| end < at), "round {round}");
                last_end = Some(at + bytes.len());
                for (slot, byte) in found[at..].iter_mut().zip(bytes) {
                    *slot = Some(byte);
                }
            }
            assert!(found == wanted, "round {round}");
            assert_eq!(page.take_written(), []);
        }
    }

    #[test]
    fn only_a_query_without_a_draw_counts_nothing() {
        assert_eq!([[7, 1], [7, 0]].map(counted_samples), [7, 0]);
        assert!(were_read(Ok(())).is_ok());
        assert!(were_read(Err(vk::Result::NOT_READY)).is_ok());
        assert!(were_read(Err(vk::Result::ERROR_DEVICE_LOST)).is_err());
    }

    #[test]
    fn queries_that_finished_are_read_in_stretches() {
        let of_pool = |pool: u64, index: u32| QuerySlot {
            pool: vk::QueryPool::from_raw(pool),
            index,
        };
        let mut ledger = ZPassLedger::default();
        let a = counter(1);
        for (fence, slots) in [
            (5, vec![of_pool(1, 7), of_pool(1, 6)]),
            (6, vec![of_pool(2, 10), of_pool(1, 9)]),
            (7, vec![of_pool(1, 8)]),
        ] {
            ledger.clear(a);
            for slot in slots {
                ledger.samples(a, slot);
            }
            ledger.seal(fence);
        }
        let mut finished: Vec<_> = ledger.finished_queries(6).collect();
        assert_eq!(
            finished,
            [of_pool(1, 7), of_pool(1, 6), of_pool(2, 10), of_pool(1, 9)]
        );
        finished.sort_unstable();
        let found: Vec<_> = stretches(&finished).collect();
        let first = [of_pool(1, 6), of_pool(1, 7)];
        assert_eq!(found, [&first[..], &[of_pool(1, 9)], &[of_pool(2, 10)]]);
        assert_eq!(stretches(&[]).count(), 0);
    }

    #[test]
    fn a_page_is_offered_to_memory_once_when_all_its_reports_are_known() {
        fn offers(ledger: &mut ZPassLedger, takes: bool) -> Vec<(u64, u64, usize)> {
            let mut offered = Vec::new();
            ledger.land_known_pages(|id, number, runs| {
                offered.push((id, number, runs.iter().map(|(_, bytes)| bytes.len()).sum()));
                takes
            });
            offered
        }
        let mut ledger = ZPassLedger::default();
        let (a, page) = (counter(1), report_page_id(0));
        ledger.samples(a, query(10));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 16, 16));
        assert!(ledger.has_reports_coming(), "also those not submitted yet");
        ledger.seal(1);
        ledger.samples(a, query(5));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 64, 16));
        ledger.seal(2);
        assert!(ledger.has_reports_coming());
        settle(&mut ledger, 1);
        assert_eq!(offers(&mut ledger, true), [], "one report is still to come");
        assert!(ledger.has_reports_coming());
        settle(&mut ledger, 2);
        assert!(!ledger.has_reports_coming());
        // Who does not take them now asks for them later, and is not offered them all the time.
        assert_eq!(offers(&mut ledger, false), [(page, 64, 32)]);
        assert_eq!(offers(&mut ledger, true), []);

        ledger.samples(a, query(1));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 128, 4));
        ledger.seal(3);
        settle(&mut ledger, 3);
        assert_eq!(offers(&mut ledger, true), [(page, 128, 36)]);
        assert!(ledger.take_pages(None).is_empty(), "memory has them");
    }

    #[test]
    fn reports_cover_what_came_before_them_and_wait_for_the_gpu() {
        let mut ledger = ZPassLedger::default();
        let (a, b) = (counter(1), counter(2));
        ledger.samples(a, query(10));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 0, 16));
        ledger.samples(b, query(7));
        ledger.samples(a, query(5));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 16, 16));
        ledger.report(Maxwell3dReportValue::ZPass(b), target(1, 0x40, 4));
        ledger.seal(1);
        ledger.clear(a);
        ledger.samples(a, query(3));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 64, 16));
        assert!(ledger.records_report_of(Some(&[report_page_id(0)])));
        assert!(!ledger.records_report_of(Some(&[report_page_id(1)])));
        ledger.seal(2);

        assert!(ledger.waits_for(None));
        settle(&mut ledger, 0);
        assert!(ledger.take_pages(None).is_empty(), "nothing finished");

        settle(&mut ledger, 1);
        assert_eq!((ledger.total(a), ledger.total(b)), (15, 7));
        assert!(!ledger.waits_for(Some(&[report_page_id(1)])));
        assert!(ledger.waits_for(Some(&[report_page_id(0)])));
        // The page of `b` is known already, and taking it leaves the other one.
        assert_eq!(
            ledger.take_pages(Some(&[report_page_id(1)])),
            [(report_page_id(1), vec![(0x40, vec![7, 0, 0, 0])])]
        );
        let first_two = [report(10, 0), report(15, 16)].concat();
        assert_eq!(
            ledger.take_pages(None),
            [(report_page_id(0), vec![(0, first_two)])]
        );

        settle(&mut ledger, 2);
        assert!(!ledger.waits_for(None));
        assert_eq!(
            ledger.take_pages(None),
            [(report_page_id(0), vec![(64, report(3, 64))])],
            "bytes that landed are not returned again"
        );
        assert!(ledger.pages.is_empty());
    }

    #[test]
    fn the_last_report_wins_and_a_counter_keeps_growing_without_draws() {
        let mut ledger = ZPassLedger::default();
        let a = counter(1);
        ledger.samples(a, query(4));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 0xFF0, 16));
        ledger.samples(a, query(1));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 0xFF0, 16));
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 0x20, 16));
        ledger.report(Maxwell3dReportValue::Known(77), target(0, 0x20, 16));
        ledger.seal(9);
        settle(&mut ledger, 9);
        ledger.report(Maxwell3dReportValue::ZPass(a), target(0, 0, 16));
        ledger.settle_without_draws();
        assert_eq!(
            ledger.take_pages(None),
            [(
                report_page_id(0),
                vec![
                    (0, report(5, 0)),
                    (0x20, report(77, 0x20)),
                    (0xFF0, report(5, 0xFF0))
                ]
            )]
        );
    }

    #[test]
    fn report_pages_have_ids_no_storage_buffer_has() {
        assert!(is_report_page_id(report_page_id(0)));
        assert!(is_report_page_id(report_page_id(0xFFFF)));
        assert_ne!(report_page_id(0), report_page_id(1));
        assert!(!is_report_page_id(1));
        assert!(!is_report_page_id(0x7FFF_FFFF));
        assert!(!is_report_page_id(NULL_SSBO_CONTENT_ID));
        assert!(!is_report_page_id(SCRATCH_SSBO_CONTENT_ID));
    }
}
