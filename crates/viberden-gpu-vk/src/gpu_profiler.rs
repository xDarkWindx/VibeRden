//! Optional GPU timestamp profiler covering a chosen window of submits.

use std::io::Write as _;

use ash::vk;
use viberden_policy::{GpuProfileConfig, GpuProfileMode};

use crate::VkBackendError;
use crate::context::VkHeadlessContext;
use crate::resources::dev_handles;

/// Two per span, and no query is used twice, so this bounds what one window can hold.
const QUERY_COUNT: u32 = 1 << 16;

/// First query of a begin/end timestamp pair.
#[derive(Clone, Copy)]
pub(crate) struct ProfileSpan(u32);

pub(crate) struct GpuProfiler {
    config: GpuProfileConfig,
    pool: vk::QueryPool,
    period_ns: f64,
    next: u32,
    /// Named spans, each with the submit that carries it.
    entries: Vec<(u64, ProfileSpan, String)>,
    /// Spans that found the pool full.
    dropped: u64,
    pub(crate) command_buffer_span: Option<ProfileSpan>,
    /// The open render pass, how many draws it holds and its size.
    pub(crate) pass_span: Option<(ProfileSpan, u32, vk::Extent2D)>,
    /// Fence of the last submit with spans; zero before the first.
    pub(crate) last_fence: u64,
}

impl GpuProfiler {
    pub(crate) fn new(config: GpuProfileConfig) -> Self {
        Self {
            config,
            pool: vk::QueryPool::null(),
            period_ns: 0.0,
            next: 0,
            entries: Vec::new(),
            dropped: 0,
            command_buffer_span: None,
            pass_span: None,
            last_fence: 0,
        }
    }

    /// Whether a GPU that reached `completed` has written every span so far.
    pub(crate) fn has_all_up_to(&self, completed: u64) -> bool {
        !self.entries.is_empty() && self.last_fence <= completed
    }

    /// One past the last profiled submit.
    const fn window_end(&self) -> u64 {
        self.config.window.0.saturating_add(self.config.window.1)
    }

    fn in_window(&self, submit: u64) -> bool {
        (self.config.window.0..self.window_end()).contains(&submit)
    }

    pub(crate) fn profiles_command_buffers(&self, submit: u64) -> bool {
        self.config.mode != GpuProfileMode::Off && self.in_window(submit)
    }

    /// Whether the dispatches, render passes and hand-overs of `submit` get spans of their own.
    pub(crate) fn profiles_operations(&self, submit: u64) -> bool {
        self.config.mode == GpuProfileMode::CommandBuffersAndDispatches && self.in_window(submit)
    }

    /// Writes the opening timestamp of a span; `None` when the pool is exhausted or unavailable.
    ///
    /// `cb` must be recording outside any render pass.
    pub(crate) fn begin(
        &mut self,
        ctx: &VkHeadlessContext,
        cb: vk::CommandBuffer,
    ) -> Result<Option<ProfileSpan>, VkBackendError> {
        let first = self.next;
        let Some(next) = first.checked_add(2).filter(|&n| n <= QUERY_COUNT) else {
            self.dropped = self.dropped.saturating_add(1);
            return Ok(None);
        };
        let (h, dev) = dev_handles(ctx)?;
        if self.pool == vk::QueryPool::null() {
            let info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(QUERY_COUNT);
            // SAFETY: `dev` is live.
            let Ok(pool) = (unsafe { dev.create_query_pool(&info, None) }) else {
                return Ok(None);
            };
            self.pool = pool;
            // SAFETY: `h.instance` and `h.physical_device` are live.
            let props = unsafe { h.instance.get_physical_device_properties(h.physical_device) };
            self.period_ns = f64::from(props.limits.timestamp_period);
        }
        self.next = next;
        // SAFETY: `cb` is recording outside any render pass and both queries are inside the pool.
        unsafe { dev.cmd_reset_query_pool(cb, self.pool, first, 2) };
        // SAFETY: `cb` is recording and the query was reset above.
        unsafe {
            dev.cmd_write_timestamp(cb, vk::PipelineStageFlags::TOP_OF_PIPE, self.pool, first);
        }
        Ok(Some(ProfileSpan(first)))
    }

    /// Writes the closing timestamp of `span` into `cb`, which must be the buffer that opened it.
    pub(crate) fn end(&self, dev: &ash::Device, cb: vk::CommandBuffer, span: ProfileSpan) {
        // SAFETY: `begin` created the pool and reset both queries of `span` in this recording `cb`.
        unsafe {
            dev.cmd_write_timestamp(
                cb,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.pool,
                span.0.saturating_add(1),
            );
        }
    }

    /// Names `span`, which `submit` carries to the GPU.
    pub(crate) fn label(&mut self, submit: u64, span: ProfileSpan, label: String) {
        self.entries.push((submit, span, label));
    }

    /// Appends the spans to the log once the GPU has finished the whole window. `submits` is how
    /// many submits the queue has taken, and the caller has waited for all of them.
    pub(crate) fn flush(&mut self, dev: &ash::Device, submits: u64) {
        if self.entries.is_empty()
            || self.pool == vk::QueryPool::null()
            || submits < self.window_end()
        {
            return;
        }
        let entries = std::mem::take(&mut self.entries);
        let path = self
            .config
            .log_path
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("viberden_gpu_profile.log"));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path);
        let Ok(mut file) = file else {
            return;
        };
        let (first, count) = self.config.window;
        let _ = writeln!(
            file,
            "window first={first} count={count} mode={:?} spans={} dropped={}",
            self.config.mode,
            entries.len(),
            self.dropped
        );
        let mut origin = None;
        for (submit, span, label) in entries {
            // A span that an error cut short has no end, and reads as not there.
            let (Some(start), Some(end)) = (
                self.tick(dev, span.0),
                self.tick(dev, span.0.saturating_add(1)),
            ) else {
                let _ = writeln!(file, "sub={submit} gpu=- {label}");
                continue;
            };
            let at = self.millis(start.saturating_sub(*origin.get_or_insert(start)));
            let ms = self.millis(end.saturating_sub(start));
            let _ = writeln!(file, "sub={submit} at={at:.3}ms gpu={ms:.3}ms {label}");
        }
    }

    /// The timestamp that `query` holds, if the GPU wrote it.
    fn tick(&self, dev: &ash::Device, query: u32) -> Option<u64> {
        let mut value_and_there = [[0_u64; 2]];
        let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
        // SAFETY: `query` is inside the pool, and one 64-bit value with its availability word is
        // what `value_and_there` has room for. A query that is not there yet leaves an error
        // and a zero availability word, which is what is looked at.
        let _ =
            unsafe { dev.get_query_pool_results(self.pool, query, &mut value_and_there, flags) };
        let [[value, there]] = value_and_there;
        (there != 0).then_some(value)
    }

    #[expect(
        clippy::cast_precision_loss,
        reason = "log output, exact far beyond any span length"
    )]
    fn millis(&self, ticks: u64) -> f64 {
        ticks as f64 * self.period_ns / 1_000_000.0
    }

    /// The caller has waited for the GPU to go idle.
    pub(crate) fn destroy(&mut self, dev: &ash::Device) {
        if self.pool != vk::QueryPool::null() {
            // SAFETY: no pending GPU work references the pool.
            unsafe { dev.destroy_query_pool(self.pool, None) };
            self.pool = vk::QueryPool::null();
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_policy::{GpuProfileConfig, GpuProfileMode};

    use super::GpuProfiler;

    fn profiler(mode: GpuProfileMode) -> GpuProfiler {
        GpuProfiler::new(GpuProfileConfig {
            mode,
            log_path: None,
            window: (100, 3),
        })
    }

    #[test]
    fn only_the_submits_of_the_window_are_profiled() {
        let all = profiler(GpuProfileMode::CommandBuffersAndDispatches);
        for (submit, inside) in [(99, false), (100, true), (102, true), (103, false)] {
            assert_eq!(all.profiles_command_buffers(submit), inside, "{submit}");
            assert_eq!(all.profiles_operations(submit), inside, "{submit}");
        }
        let buffers = profiler(GpuProfileMode::CommandBuffers);
        assert!(buffers.profiles_command_buffers(101));
        assert!(!buffers.profiles_operations(101));
        let off = profiler(GpuProfileMode::Off);
        assert!(!off.profiles_command_buffers(101));
        assert!(!off.profiles_operations(101));
    }

    #[test]
    fn ticks_become_milliseconds_by_the_period_of_the_device() {
        let mut two_ns_a_tick = profiler(GpuProfileMode::CommandBuffers);
        two_ns_a_tick.period_ns = 2.0;
        assert!((two_ns_a_tick.millis(1_500_000) - 3.0).abs() < 1e-9);
    }
}
