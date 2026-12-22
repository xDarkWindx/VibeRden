//! Optional GPU timestamp profiler covering a short window of submits.

use std::io::Write as _;

use ash::vk;
use viberden_policy::{GpuProfileConfig, GpuProfileMode};

use crate::VkBackendError;
use crate::context::VkHeadlessContext;
use crate::resources::dev_handles;

const QUERY_COUNT: u32 = 2048;
/// Submits profiled, late enough for a game to be past its loading screens.
const PROFILED_SUBMITS: std::ops::Range<u64> = 1080..1084;

/// First query of a begin/end timestamp pair.
#[derive(Clone, Copy)]
pub(crate) struct ProfileSpan(u32);

pub(crate) struct GpuProfiler {
    config: GpuProfileConfig,
    pool: vk::QueryPool,
    period_ns: f64,
    next: u32,
    entries: Vec<(ProfileSpan, String)>,
    pub(crate) command_buffer_span: Option<ProfileSpan>,
}

impl GpuProfiler {
    pub(crate) fn new(config: GpuProfileConfig) -> Self {
        Self {
            config,
            pool: vk::QueryPool::null(),
            period_ns: 0.0,
            next: 0,
            entries: Vec::new(),
            command_buffer_span: None,
        }
    }

    pub(crate) fn profiles_command_buffers(&self, submit: u64) -> bool {
        self.config.mode != GpuProfileMode::Off && PROFILED_SUBMITS.contains(&submit)
    }

    pub(crate) fn profiles_dispatches(&self, submit: u64) -> bool {
        self.config.mode == GpuProfileMode::CommandBuffersAndDispatches
            && PROFILED_SUBMITS.contains(&submit)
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

    pub(crate) fn label(&mut self, span: ProfileSpan, label: String) {
        self.entries.push((span, label));
    }

    /// Appends the finished spans to the log. The caller has waited for the GPU to go idle.
    pub(crate) fn flush(&mut self, dev: &ash::Device, submit: u64) {
        if self.entries.is_empty() || self.pool == vk::QueryPool::null() {
            return;
        }
        let entries = std::mem::take(&mut self.entries);
        let mut ticks = vec![0u64; usize::try_from(self.next).unwrap_or(0)];
        self.next = 0;
        // SAFETY: the GPU finished every span, and `ticks` holds no more than the pool's queries.
        let read = unsafe {
            dev.get_query_pool_results(
                self.pool,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        let path = self
            .config
            .log_path
            .clone()
            .unwrap_or_else(|| std::env::temp_dir().join("viberden_gpu_profile.log"));
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path);
        let (Ok(()), Ok(mut file)) = (read, file) else {
            return;
        };
        for (span, label) in entries {
            let Some(&[start, end]) = usize::try_from(span.0)
                .ok()
                .and_then(|i| ticks.get(i..)?.first_chunk::<2>())
            else {
                continue;
            };
            #[expect(
                clippy::cast_precision_loss,
                reason = "log output, exact far beyond any span length"
            )]
            let ms = end.saturating_sub(start) as f64 * self.period_ns / 1_000_000.0;
            let _ = writeln!(file, "sub={submit} gpu={ms:.3}ms {label}");
        }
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
