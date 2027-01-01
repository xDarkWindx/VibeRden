//! Counters of samples that pass the depth test, measured with Vulkan occlusion queries.
//!
//! The guest reads a counter that grows with every draw, while a Vulkan query measures one stretch
//! of draws inside a render pass. [`ZPassLedger`] keeps the stretches, clears and reports in the
//! order of the stream and adds them up once the GPU finished them.

use std::collections::VecDeque;
use std::ops::BitOr;
use std::sync::atomic::{AtomicU64, Ordering};

use ash::vk;
use viberden_gpu_core::maxwell::{
    Maxwell3dReportValue, RENDER_REPORT_BYTES, RenderTest, counter_report_bytes,
};
use viberden_types::{ChannelHandle, GpuFenceSeq};

use super::perf::Vk3dPerfAtomics;
use super::ssbos::{NULL_SSBO_CONTENT_ID, SCRATCH_SSBO_CONTENT_ID};
use super::{Maxwell3dVkSession, Res, SsboReadback, finished_err};
use crate::VkBackendError as E;
use crate::astc_gpu::create_compute_pipeline;
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::resident_surfaces::{FxHashMap, FxHashSet};
use crate::resources::{VkBufferEntry, dev_handles};

static GPU_COND_DEFERRED: AtomicU64 = AtomicU64::new(0);
static GPU_COND_PRED: AtomicU64 = AtomicU64::new(0);
static GPU_COND_CONST_T: AtomicU64 = AtomicU64::new(0);
static GPU_COND_CONST_F: AtomicU64 = AtomicU64::new(0);
static GPU_COND_DRAWS_COND: AtomicU64 = AtomicU64::new(0);
static GPU_COND_DRAWS_CULLED: AtomicU64 = AtomicU64::new(0);
static GPU_COND_CPU_FAST: AtomicU64 = AtomicU64::new(0);
static GPU_COND_CPU_FALLBACK: AtomicU64 = AtomicU64::new(0);
static GPU_COND_LANDED: AtomicU64 = AtomicU64::new(0);
static GPU_COND_LOST: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn record_gpu_cond_cpu_fast() {
    GPU_COND_CPU_FAST.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn record_gpu_cond_cpu_fast_n(count: u64) {
    if count != 0 {
        GPU_COND_CPU_FAST.fetch_add(count, Ordering::Relaxed);
    }
}

#[inline]
pub fn record_gpu_cond_cpu_fallback() {
    GPU_COND_CPU_FALLBACK.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_gpu_cond_deferred() {
    GPU_COND_DEFERRED.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn record_gpu_cond_draw_predicated() {
    GPU_COND_DRAWS_COND.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(super) fn record_gpu_cond_draw_const_culled() {
    GPU_COND_DRAWS_CULLED.fetch_add(1, Ordering::Relaxed);
}

/// Returns `[deferred, gpu_pred, const_t, const_f, draws_cond, draws_culled, cpu_fast, cpu_fallback,
/// landed, lost]`. `landed` counts the values that reached memory while their condition was on its
/// way to the worker, and `lost` the conditions that painted because nobody knew a value.
#[must_use]
pub fn global_gpu_cond_diag() -> [u64; 10] {
    [
        GPU_COND_DEFERRED.load(Ordering::Relaxed),
        GPU_COND_PRED.load(Ordering::Relaxed),
        GPU_COND_CONST_T.load(Ordering::Relaxed),
        GPU_COND_CONST_F.load(Ordering::Relaxed),
        GPU_COND_DRAWS_COND.load(Ordering::Relaxed),
        GPU_COND_DRAWS_CULLED.load(Ordering::Relaxed),
        GPU_COND_CPU_FAST.load(Ordering::Relaxed),
        GPU_COND_CPU_FALLBACK.load(Ordering::Relaxed),
        GPU_COND_LANDED.load(Ordering::Relaxed),
        GPU_COND_LOST.load(Ordering::Relaxed),
    ]
}

const ZPASS_COND_EVAL_SPV: &[u8] = include_bytes!("../../shaders/zpass_cond_eval.spv");
const QUERY_SCRATCH_U32: u32 = 0;
const PRED_BASE_U32: u32 = 17_408;
const OP_BASE_U32: u32 = 21_504;
const MAX_QUERY_SCRATCH: usize = 4096;
const MAX_GPU_CHANNELS: usize = 512;
const MAX_GPU_REPORT_SLOTS: usize = 4096;
const MAX_GPU_PREDS: usize = 4096;
const MAX_GPU_OPS_PER_DISPATCH: usize = 2048;
const STATE_BUF_BYTES: u64 =
    ((OP_BASE_U32 as u64) + (MAX_GPU_OPS_PER_DISPATCH as u64) * 4) * 4;

const OP_SET_CH: u32 = 1;
const OP_ADD_CH_QUERY: u32 = 3;
const OP_WRITE_REP_CH: u32 = 4;
const OP_WRITE_REP_IMM: u32 = 5;
const OP_LOAD_A_REP: u32 = 6;
const OP_LOAD_A_IMM: u32 = 7;
const OP_LOAD_B_REP: u32 = 8;
const OP_LOAD_B_IMM: u32 = 9;
const OP_EVAL_COND: u32 = 10;

/// Resolved conditional rendering predicate for a deferred `cond_seq` on `vk-worker`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GpuCondState {
    Constant(bool),
    GpuPredicate { buffer: vk::Buffer, offset: u64 },
}

/// A value that a render condition looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CondSlot {
    /// Memory had it when the stream got to the condition.
    Value(u64),
    /// The last report at this offset of the page, which had not landed then.
    Report(u16),
}

/// The value of a condition, and the other one of a pair.
pub(crate) type CondSlots = (CondSlot, Option<CondSlot>);

/// Lazily initialized Vulkan compute resources for GPU-side ZPass accumulation & condition eval.
struct ZPassGpuEvaluator {
    state_buf: VkBufferEntry,
    ds_layout: vk::DescriptorSetLayout,
    desc_pool: vk::DescriptorPool,
    desc_set: vk::DescriptorSet,
    pipe_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl ZPassGpuEvaluator {
    fn create(ctx: &VkHeadlessContext, dev: &ash::Device, cb: vk::CommandBuffer) -> Res<Self> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            .bitor(vk::BufferUsageFlags::TRANSFER_DST)
            .bitor(vk::BufferUsageFlags::TRANSFER_SRC)
            .bitor(vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT)
            .bitor(vk::BufferUsageFlags::INDIRECT_BUFFER);
        let state_buf = VkBufferEntry::create(
            ctx,
            STATE_BUF_BYTES,
            usage,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
            true,
        )?;
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE);
        let dsl_info =
            vk::DescriptorSetLayoutCreateInfo::default().bindings(std::slice::from_ref(&binding));
        // SAFETY: `dev` is live and `dsl_info` describes one compute SSBO binding.
        let ds_layout = match unsafe { dev.create_descriptor_set_layout(&dsl_info, None) } {
            Ok(l) => l,
            Err(r) => {
                state_buf.destroy(ctx);
                return Err(vk_err("vkCreateDescriptorSetLayout(zpass_cond)", r));
            }
        };
        let (pipe_layout, pipeline) = match create_compute_pipeline(
            dev,
            ZPASS_COND_EVAL_SPV,
            ds_layout,
            4,
        ) {
            Ok(pair) => pair,
            Err(err) => {
                // SAFETY: `ds_layout` was just created and is unused.
                unsafe { dev.destroy_descriptor_set_layout(ds_layout, None) };
                state_buf.destroy(ctx);
                return Err(err);
            }
        };
        let pool_size = vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1);
        let dp_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(std::slice::from_ref(&pool_size));
        // SAFETY: `dev` is live and `dp_info` requests 1 SSBO descriptor set.
        let desc_pool = match unsafe { dev.create_descriptor_pool(&dp_info, None) } {
            Ok(p) => p,
            Err(r) => {
                // SAFETY: Cleanup after pool creation failure.
                unsafe { dev.destroy_pipeline(pipeline, None) };
                unsafe { dev.destroy_pipeline_layout(pipe_layout, None) };
                unsafe { dev.destroy_descriptor_set_layout(ds_layout, None) };
                state_buf.destroy(ctx);
                return Err(vk_err("vkCreateDescriptorPool(zpass_cond)", r));
            }
        };
        let alloc_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(desc_pool)
            .set_layouts(std::slice::from_ref(&ds_layout));
        // SAFETY: `desc_pool` has capacity for 1 set matching `ds_layout`.
        let sets = match unsafe { dev.allocate_descriptor_sets(&alloc_info) } {
            Ok(s) => s,
            Err(r) => {
                // SAFETY: Cleanup after set allocation failure.
                unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
                unsafe { dev.destroy_pipeline(pipeline, None) };
                unsafe { dev.destroy_pipeline_layout(pipe_layout, None) };
                unsafe { dev.destroy_descriptor_set_layout(ds_layout, None) };
                state_buf.destroy(ctx);
                return Err(vk_err("vkAllocateDescriptorSets(zpass_cond)", r));
            }
        };
        let Some(&desc_set) = sets.first() else {
            // SAFETY: Cleanup on unexpected empty set vec.
            unsafe { dev.destroy_descriptor_pool(desc_pool, None) };
            unsafe { dev.destroy_pipeline(pipeline, None) };
            unsafe { dev.destroy_pipeline_layout(pipe_layout, None) };
            unsafe { dev.destroy_descriptor_set_layout(ds_layout, None) };
            state_buf.destroy(ctx);
            return Err(E::RecorderStateViolation("empty_zpass_cond_desc_set"));
        };
        let buf_info = vk::DescriptorBufferInfo::default()
            .buffer(state_buf.buffer)
            .offset(0)
            .range(STATE_BUF_BYTES);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(desc_set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(std::slice::from_ref(&buf_info));
        // SAFETY: `desc_set` and `state_buf.buffer` are live on `dev`.
        unsafe { dev.update_descriptor_sets(std::slice::from_ref(&write), &[]) };
        // Zero-fill state buffer once before first use.
        // SAFETY: `cb` is recording outside any render pass; `state_buf` is 4-byte aligned.
        unsafe { dev.cmd_fill_buffer(cb, state_buf.buffer, 0, STATE_BUF_BYTES, 0) };
        let init_barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    .bitor(vk::AccessFlags::SHADER_WRITE)
                    .bitor(vk::AccessFlags::TRANSFER_WRITE),
            )
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(state_buf.buffer)
            .offset(0)
            .size(STATE_BUF_BYTES);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER.bitor(vk::PipelineStageFlags::TRANSFER),
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&init_barrier),
                &[],
            );
        }
        Ok(Self {
            state_buf,
            ds_layout,
            desc_pool,
            desc_set,
            pipe_layout,
            pipeline,
        })
    }

    fn dispatch_chunk(
        &self,
        dev: &ash::Device,
        cb: vk::CommandBuffer,
        queries: &[QuerySlot],
        ops: &[[u32; 4]],
    ) {
        if ops.is_empty() {
            return;
        }
        let buf = self.state_buf.buffer;
        let pre_transfer = vk::BufferMemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_READ
                    .bitor(vk::AccessFlags::SHADER_WRITE)
                    .bitor(vk::AccessFlags::TRANSFER_WRITE),
            )
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buf)
            .offset(0)
            .size(STATE_BUF_BYTES);
        // SAFETY: `cb` is recording outside any render pass; `buf` is valid.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER.bitor(vk::PipelineStageFlags::TRANSFER),
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&pre_transfer),
                &[],
            );
        }
        let mut q_off_idx = 0usize;
        for stretch in stretches(queries) {
            if let Some(first) = stretch.first() {
                let count = u32::try_from(stretch.len()).unwrap_or(0);
                let dst_offset = (u64::from(QUERY_SCRATCH_U32) * 4)
                    .saturating_add((q_off_idx as u64).saturating_mul(8));
                let flags = vk::QueryResultFlags::TYPE_64.bitor(vk::QueryResultFlags::WAIT);
                // SAFETY: `cb` is outside any render pass; queries in `stretch` were ended before
                // this copy and stay pinned until this batch finishes.
                unsafe {
                    dev.cmd_copy_query_pool_results(
                        cb,
                        first.pool,
                        first.index,
                        count,
                        buf,
                        dst_offset,
                        8,
                        flags,
                    );
                }
            }
            q_off_idx = q_off_idx.saturating_add(stretch.len());
        }
        let mut op_bytes = Vec::with_capacity(ops.len().saturating_mul(16));
        for word_quad in ops {
            for w in word_quad {
                op_bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        // SAFETY: `cb` is outside any render pass; `OP_BASE_U32 * 4` and `op_bytes.len()` are
        // multiples of 4 and `op_bytes.len() <= 32768 <= 65536`.
        unsafe {
            dev.cmd_update_buffer(cb, buf, u64::from(OP_BASE_U32) * 4, &op_bytes);
        }
        let to_compute = vk::BufferMemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::TRANSFER_WRITE.bitor(vk::AccessFlags::SHADER_WRITE),
            )
            .dst_access_mask(vk::AccessFlags::SHADER_READ.bitor(vk::AccessFlags::SHADER_WRITE))
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buf)
            .offset(0)
            .size(STATE_BUF_BYTES);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER.bitor(vk::PipelineStageFlags::COMPUTE_SHADER),
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&to_compute),
                &[],
            );
        }
        // SAFETY: `self.pipeline` is a live compute pipeline on `dev`.
        unsafe { dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline) };
        // SAFETY: `self.desc_set` matches `self.pipe_layout` set 0.
        unsafe {
            dev.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                std::slice::from_ref(&self.desc_set),
                &[],
            );
        }
        let op_count = u32::try_from(ops.len()).unwrap_or(0);
        // SAFETY: Push constant range `[0..4)` is declared for `COMPUTE` in `self.pipe_layout`.
        unsafe {
            dev.cmd_push_constants(
                cb,
                self.pipe_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &op_count.to_le_bytes(),
            );
        }
        // SAFETY: Compute pipeline, descriptor set, and push constants are bound above.
        unsafe { dev.cmd_dispatch(cb, 1, 1, 1) };
        let to_cond = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT
                    .bitor(vk::AccessFlags::INDIRECT_COMMAND_READ)
                    .bitor(vk::AccessFlags::SHADER_READ)
                    .bitor(vk::AccessFlags::SHADER_WRITE),
            )
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(buf)
            .offset(0)
            .size(STATE_BUF_BYTES);
        // SAFETY: `cb` is recording outside any render pass; `VK_EXT_conditional_rendering` is enabled.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT
                    .bitor(vk::PipelineStageFlags::DRAW_INDIRECT)
                    .bitor(vk::PipelineStageFlags::COMPUTE_SHADER),
                vk::DependencyFlags::empty(),
                &[],
                std::slice::from_ref(&to_cond),
                &[],
            );
        }
    }

    fn destroy(self, ctx: &VkHeadlessContext, dev: &ash::Device) {
        // SAFETY: Caller waited for device idle.
        unsafe { dev.destroy_descriptor_pool(self.desc_pool, None) };
        unsafe { dev.destroy_pipeline(self.pipeline, None) };
        unsafe { dev.destroy_pipeline_layout(self.pipe_layout, None) };
        unsafe { dev.destroy_descriptor_set_layout(self.ds_layout, None) };
        self.state_buf.destroy(ctx);
    }
}

const QUERIES_PER_POOL: u32 = 4096;
const PAGE_BYTES: usize = 0x1000;
const PAGE_MASK_WORDS: usize = PAGE_BYTES / 64;
const MAX_RECYCLED_REPORT_PAGES: usize = 32;
/// How many other pages land before the values of one are forgotten. Ocarina lands 85 a frame, and
/// a condition is never more than a few frames behind.
const MAX_RECENT_LANDED_PAGES: usize = 1024;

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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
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
        Self::from_bytes(Box::new([0; PAGE_BYTES]))
    }

    fn from_bytes(bytes: Box<[u8; PAGE_BYTES]>) -> Self {
        Self {
            bytes,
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
        let mut mask = self.written_word_mask;
        if mask == 0 {
            return Vec::new();
        }
        // Fast path: 99% of report pages hold a single contiguous 4-16 byte report within one
        // 64-byte word (`mask.is_power_of_two()` and `shifted & (shifted + 1) == 0`).
        if mask.is_power_of_two() {
            let word_idx = mask.trailing_zeros() as usize;
            if let Some(&word_raw) = self.written.get(word_idx)
                && word_raw != 0
            {
                let tz = word_raw.trailing_zeros() as usize;
                let shifted = word_raw >> tz;
                if (shifted & shifted.wrapping_add(1)) == 0 {
                    let start = word_idx.saturating_mul(64).saturating_add(tz);
                    let len = shifted.trailing_ones() as usize;
                    if let Some(slice) = self.bytes.get(start..start.saturating_add(len)) {
                        let mut runs = Vec::with_capacity(1);
                        runs.push((start, slice.to_vec()));
                        return runs;
                    }
                }
            }
        }
        let mut runs: Vec<(usize, Vec<u8>)> = Vec::new();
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

    /// Copies the written bytes at `offset` over `bytes`, and returns which ones, a bit for each.
    fn read_over(&self, offset: usize, bytes: &mut [u8; 8]) -> u8 {
        let mut known = 0;
        for (i, dst) in bytes.iter_mut().enumerate() {
            let at = offset.saturating_add(i);
            if (self.written.get(at / 64)).is_some_and(|word| word & (1 << (at % 64)) != 0)
                && let Some(&byte) = self.bytes.get(at)
            {
                *dst = byte;
                known |= 1 << i;
            }
        }
        known
    }

    /// Writes what was written to `other`.
    fn absorb(&mut self, other: &Self) {
        let mut mask = other.written_word_mask;
        while mask != 0 {
            let at = mask.trailing_zeros() as usize;
            mask &= mask.wrapping_sub(1);
            let span = at.saturating_mul(64)..at.saturating_add(1).saturating_mul(64);
            let (Some(&bits), Some(written), Some(src), Some(dst)) = (
                other.written.get(at),
                self.written.get_mut(at),
                other.bytes.get(span.clone()),
                self.bytes.get_mut(span),
            ) else {
                continue;
            };
            for (i, (dst, &src)) in dst.iter_mut().zip(src).enumerate() {
                if bits & (1 << i) != 0 {
                    *dst = src;
                }
            }
            *written |= bits;
            self.written_word_mask |= 1 << at;
        }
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

/// What the last reports of each page wrote to memory.
///
/// A condition is sent to the worker while its report waits for the GPU, and the report may land
/// before the worker gets there. Memory is not the place to look then: later commands may have
/// written it again. Every report that lands went through the worker, so the last one known here is
/// the last one before the condition.
#[derive(Default)]
struct LandedReports {
    recent: FxHashMap<u64, ReportPage>,
    older: FxHashMap<u64, ReportPage>,
}

impl LandedReports {
    fn keep(&mut self, id: u64, page: &ReportPage) {
        if self.recent.len() >= MAX_RECENT_LANDED_PAGES && !self.recent.contains_key(&id) {
            self.older = std::mem::take(&mut self.recent);
        }
        self.recent
            .entry(id)
            .or_insert_with(ReportPage::new)
            .absorb(page);
    }

    fn read_over(&self, id: u64, offset: usize, bytes: &mut [u8; 8]) -> u8 {
        [&self.older, &self.recent]
            .into_iter()
            .filter_map(|pages| pages.get(&id))
            .fold(0, |known, page| known | page.read_over(offset, bytes))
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
    /// Reusable cleared 4 KiB report-page buffers recycled across landings.
    recycled_page_bytes: Vec<Box<[u8; PAGE_BYTES]>>,
    /// Reports of all pages whose value is not known yet.
    waiting: u64,
    /// Whether a page has news.
    has_news: bool,
    /// Settled `(cond_seq, paints)` preserved across session reconfigurations.
    preserved_conds: Vec<(u64, bool)>,
    landed: LandedReports,
    /// Highest Puller `write_seq` seen by [`Self::report`].
    pub(super) max_report_write_seq: u64,
}

impl ZPassLedger {
    pub(crate) fn select(&mut self, counter: Option<ChannelHandle>) {
        self.selected = counter;
    }

    pub(crate) fn clear(&mut self, counter: ChannelHandle) {
        self.recording.push(CounterEvent::Clear(counter));
    }

    fn recycle_page_bytes(&mut self, mut bytes: Box<[u8; PAGE_BYTES]>) {
        if self.recycled_page_bytes.len() < MAX_RECYCLED_REPORT_PAGES {
            bytes.fill(0);
            self.recycled_page_bytes.push(bytes);
        }
    }

    pub(crate) fn report(&mut self, value: Maxwell3dReportValue, target: ZPassReportTarget) {
        self.max_report_write_seq = self.max_report_write_seq.max(target.write_seq);
        let recycled = &mut self.recycled_page_bytes;
        let page = self.pages.entry(target.page).or_insert_with(|| {
            recycled
                .pop()
                .map_or_else(ReportPage::new, ReportPage::from_bytes)
        });
        page.waiting = page.waiting.saturating_add(1);
        page.write_seq = target.write_seq;
        page.is_news = false;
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

    pub(super) fn records_report_of(&self, ids: Option<&[u64]>) -> bool {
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
            if empty_remove && let Some(page) = self.pages.remove(&id) {
                self.recycle_page_bytes(page.bytes);
            }
        }
        self.news_pages = news;
        out
    }

    /// A value that a condition looks at, or `None` when nobody knows it. The reports it waits for
    /// are settled.
    fn value_of(&self, page: u64, slot: CondSlot) -> Option<u64> {
        let offset = match slot {
            CondSlot::Value(value) => return Some(value),
            CondSlot::Report(offset) => usize::from(offset),
        };
        let mut bytes = [0; 8];
        let here = (self.pages.get(&page)).map_or(0, |page| page.read_over(offset, &mut bytes));
        if here == u8::MAX {
            return Some(u64::from_le_bytes(bytes));
        }
        let mut known = self.landed.read_over(page, offset, &mut bytes);
        if let Some(page) = self.pages.get(&page) {
            known |= page.read_over(offset, &mut bytes);
        }
        GPU_COND_LANDED.fetch_add(1, Ordering::Relaxed);
        (known == u8::MAX).then(|| u64::from_le_bytes(bytes))
    }

    /// Whether a condition on settled reports paints. Without a value it does, like the draws that
    /// the guest hides because others cover them.
    pub(crate) fn decide(&self, page: u64, (first, second): CondSlots, test: RenderTest) -> bool {
        let first = self.value_of(page, first);
        let second = second.map_or(Some(0), |slot| self.value_of(page, slot));
        if let (Some(first), Some(second)) = (first, second) {
            return ZPassCounters::eval_test_u64(test, first, second);
        }
        GPU_COND_LOST.fetch_add(1, Ordering::Relaxed);
        true
    }

    pub(crate) fn set_cond_constant_without_session(&mut self, cond_seq: u64, paints: bool) {
        if self.preserved_conds.len() >= 256 {
            let _ = self.preserved_conds.remove(0);
        }
        self.preserved_conds.push((cond_seq, paints));
    }

    fn finalize_known_pages(&mut self, landed: &[(u64, bool)]) -> Vec<u64> {
        let mut removed = Vec::new();
        for &(id, ok) in landed {
            if ok && let Some(page) = self.pages.remove(&id) {
                self.landed.keep(id, &page);
                self.recycle_page_bytes(page.bytes);
                removed.push(id);
            }
        }
        removed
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
        self.take_pages_with_removed(ids).0
    }

    fn take_pages_with_removed(&mut self, ids: Option<&[u64]>) -> (Vec<SsboReadback>, Vec<u64>) {
        let mut out = Vec::new();
        let mut removed = Vec::new();
        let mut removed_bytes: Vec<Box<[u8; PAGE_BYTES]>> = Vec::new();
        let target_ids: Vec<u64> = self
            .pages
            .keys()
            .copied()
            .filter(|id| ids.is_none_or(|wanted| wanted.contains(id)))
            .collect();
        for id in target_ids {
            let remove_page = if let Some(page) = self.pages.get_mut(&id) {
                if page.written_word_mask != 0 {
                    self.landed.keep(id, page);
                }
                let runs = page.take_written();
                if !runs.is_empty() {
                    out.push((id, runs));
                }
                page.is_news = false;
                page.waiting == 0
            } else {
                false
            };
            if remove_page && let Some(page) = self.pages.remove(&id) {
                removed.push(id);
                removed_bytes.push(page.bytes);
            }
        }
        for bytes in removed_bytes {
            self.recycle_page_bytes(bytes);
        }
        if self.pages.is_empty() {
            self.news_pages.clear();
            self.has_news = false;
        }
        (out, removed)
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
    /// Lazily allocated GPU compute evaluator for `VK_EXT_conditional_rendering`.
    gpu_eval: Option<ZPassGpuEvaluator>,
    /// Events recorded in the current batch not yet flushed to `gpu_eval`.
    gpu_recording: Vec<CounterEvent>,
    recycled_gpu_events: Vec<CounterEvent>,
    /// Submitted batches' events not yet flushed to `gpu_eval`.
    gpu_submitted: VecDeque<(u64, Vec<CounterEvent>)>,
    /// Dense GPU channel indices `[0..512)` in `CH_BASE_U32`.
    gpu_channel_map: FxHashMap<ChannelHandle, u32>,
    /// Channels whose GPU accumulator matches all settled events prior to `gpu_submitted`.
    gpu_synced_channels: FxHashSet<ChannelHandle>,
    /// Dense GPU report slots `[0..4096)` in `REP_BASE_U32` for `(page_id, offset)`.
    gpu_report_slots: FxHashMap<(u64, u16), u32>,
    gpu_report_slots_by_page: FxHashMap<u64, Vec<u16>>,
    gpu_free_report_slots: Vec<u32>,
    gpu_next_report_slot: u32,
    /// Pages that received a sub-8-byte or misaligned report (must settle on CPU).
    gpu_report_pages_invalid: FxHashSet<u64>,
    /// Queries copied by `vkCmdCopyQueryPoolResults` in the current unsealed batch.
    pinned_recording: Vec<QuerySlot>,
    /// Submitted batches holding pins on copied queries until `copy_fence <= completed`.
    pinned_submitted: VecDeque<(u64, Vec<QuerySlot>)>,
    pinned_queries: FxHashMap<QuerySlot, u32>,
    /// Finished queries waiting for their `pinned_queries` count to reach 0 before host reset.
    deferred_reset_queries: Vec<QuerySlot>,
    /// Ring cursor and in-flight fences for predicate words in `PRED_BASE_U32`.
    next_pred_idx: usize,
    pred_used_in_recording: Vec<usize>,
    pred_in_flight_fence: Vec<u64>,
    /// Resolved states for recent `cond_seq` identifiers.
    cond_states: FxHashMap<u64, GpuCondState>,
    cond_order: VecDeque<u64>,
    /// Reusable scratch buffers for `settle()` (eliminates per-settle heap allocs on `vk-worker`).
    scratch_slots: Vec<QuerySlot>,
    scratch_samples: Vec<[u64; 2]>,
    scratch_unpinned: Vec<QuerySlot>,
}

impl ZPassCounters {
    fn record_samples(&mut self, counter: ChannelHandle, slot: QuerySlot) {
        self.ledger.samples(counter, slot);
        self.gpu_recording.push(CounterEvent::Samples(counter, slot));
    }

    fn record_clear(&mut self, counter: ChannelHandle) {
        self.ledger.clear(counter);
        self.gpu_recording.push(CounterEvent::Clear(counter));
    }

    fn record_report(&mut self, value: Maxwell3dReportValue, target: ZPassReportTarget) {
        if target.byte_len < 8 || (target.offset & 7) != 0 {
            self.gpu_report_pages_invalid.insert(target.page);
        }
        self.ledger.report(value, target);
        self.gpu_recording.push(CounterEvent::Report(value, target));
    }

    fn seal(&mut self, fence: u64) {
        self.ledger.seal(fence);
        if !self.gpu_recording.is_empty() {
            let mut next_buf = std::mem::take(&mut self.recycled_gpu_events);
            next_buf.clear();
            let events = std::mem::replace(&mut self.gpu_recording, next_buf);
            self.gpu_submitted.push_back((fence, events));
        }
        if !self.pinned_recording.is_empty() {
            let pinned = std::mem::take(&mut self.pinned_recording);
            self.pinned_submitted.push_back((fence, pinned));
        }
        if !self.pred_used_in_recording.is_empty() {
            if self.pred_in_flight_fence.len() < MAX_GPU_PREDS {
                self.pred_in_flight_fence.resize(MAX_GPU_PREDS, 0);
            }
            for idx in self.pred_used_in_recording.drain(..) {
                if let Some(slot) = self.pred_in_flight_fence.get_mut(idx) {
                    *slot = (*slot).max(fence);
                }
            }
        }
    }

    fn free_gpu_report_slot(&mut self, page: u64, offset: u16) {
        if let Some(rep_idx) = self.gpu_report_slots.remove(&(page, offset)) {
            self.gpu_free_report_slots.push(rep_idx);
        }
    }

    fn clear_gpu_report_page(&mut self, page: u64) {
        self.gpu_report_pages_invalid.remove(&page);
        if let Some(offsets) = self.gpu_report_slots_by_page.remove(&page) {
            for off in offsets {
                if let Some(rep_idx) = self.gpu_report_slots.remove(&(page, off)) {
                    self.gpu_free_report_slots.push(rep_idx);
                }
            }
        }
    }

    fn alloc_gpu_report_slot(&mut self, page: u64, offset: u16) -> Option<u32> {
        if let Some(&existing) = self.gpu_report_slots.get(&(page, offset)) {
            return Some(existing);
        }
        let idx = if let Some(reused) = self.gpu_free_report_slots.pop() {
            reused
        } else {
            let cur = self.gpu_next_report_slot;
            if usize::try_from(cur).unwrap_or(usize::MAX) >= MAX_GPU_REPORT_SLOTS {
                return None;
            }
            self.gpu_next_report_slot = cur.saturating_add(1);
            cur
        };
        self.gpu_report_slots.insert((page, offset), idx);
        self.gpu_report_slots_by_page
            .entry(page)
            .or_default()
            .push(offset);
        Some(idx)
    }

    fn set_cond_state(&mut self, cond_seq: u64, state: GpuCondState) {
        if !self.cond_states.contains_key(&cond_seq) {
            if self.cond_order.len() >= MAX_GPU_PREDS
                && let Some(old) = self.cond_order.pop_front()
            {
                let _ = self.cond_states.remove(&old);
            }
            self.cond_order.push_back(cond_seq);
        }
        self.cond_states.insert(cond_seq, state);
    }

    pub(super) fn cond_state(&self, cond_seq: u64) -> Option<GpuCondState> {
        self.cond_states.get(&cond_seq).copied()
    }

    /// Whether the GPU has to decide a condition on these slots: a report of them is not settled.
    fn needs_gpu_for_slots(&self, page: u64, (first, second): CondSlots) -> bool {
        let offset_of = |slot| match slot {
            CondSlot::Report(offset) => Some(offset),
            CondSlot::Value(_) => None,
        };
        let offsets = [offset_of(first), second.and_then(offset_of)];
        if offsets == [None; 2] {
            return false;
        }
        if (offsets.into_iter().flatten())
            .any(|offset| self.gpu_report_slots.contains_key(&(page, offset)))
        {
            return true;
        }
        let matches_target = |ev: &CounterEvent| {
            matches!(ev, CounterEvent::Report(_, t)
                if t.page == page && offsets.contains(&Some(t.offset)))
        };
        self.gpu_recording.iter().any(matches_target)
            || self
                .gpu_submitted
                .iter()
                .any(|(_, evs)| evs.iter().any(matches_target))
    }

    /// Operation that loads a value of a condition, from the GPU's copy of the report if it has one.
    fn load_op(&self, page: u64, slot: CondSlot, [of_report, known]: [u32; 2]) -> Option<[u32; 4]> {
        if let CondSlot::Report(offset) = slot
            && let Some(&at) = self.gpu_report_slots.get(&(page, offset))
        {
            return Some([of_report, at, 0, 0]);
        }
        let value = self.ledger.value_of(page, slot)?;
        Some([known, value as u32, (value >> 32) as u32, 0])
    }

    fn eval_test_u64(test: RenderTest, a: u64, b: u64) -> bool {
        let mut buf = [0_u8; RENDER_REPORT_BYTES];
        buf[..8].copy_from_slice(&a.to_le_bytes());
        buf[16..24].copy_from_slice(&b.to_le_bytes());
        test.paints(&buf)
    }

    fn pin_queries(&mut self, slots: &[QuerySlot]) {
        for &slot in slots {
            *self.pinned_queries.entry(slot).or_insert(0) += 1;
            self.pinned_recording.push(slot);
        }
    }

    fn unpin_completed_queries(&mut self, dev: &ash::Device, completed: u64) {
        let mut any_unpinned = false;
        while self
            .pinned_submitted
            .front()
            .is_some_and(|&(fence, _)| fence <= completed)
        {
            let Some((_, slots)) = self.pinned_submitted.pop_front() else {
                break;
            };
            for slot in slots {
                if let Some(cnt) = self.pinned_queries.get_mut(&slot) {
                    *cnt = cnt.saturating_sub(1);
                    if *cnt == 0 {
                        let _ = self.pinned_queries.remove(&slot);
                        any_unpinned = true;
                    }
                }
            }
        }
        if any_unpinned && !self.deferred_reset_queries.is_empty() {
            let mut ready = Vec::new();
            self.deferred_reset_queries.retain(|&slot| {
                if self.pinned_queries.contains_key(&slot) {
                    true
                } else {
                    ready.push(slot);
                    false
                }
            });
            if !ready.is_empty() {
                ready.sort_unstable();
                for stretch in stretches(&ready) {
                    if let Some(first) = stretch.first() {
                        let count = u32::try_from(stretch.len()).unwrap_or(0);
                        // SAFETY: `hostQueryReset` is enabled and no batch uses these queries anymore.
                        unsafe { dev.reset_query_pool(first.pool, first.index, count) };
                    }
                }
                self.free.extend(ready.into_iter().rev());
            }
        }
    }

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
        if !self.pinned_submitted.is_empty() {
            self.unpin_completed_queries(dev, completed);
        }
        while self
            .gpu_submitted
            .front()
            .is_some_and(|&(fence, _)| fence <= completed)
        {
            let Some((_, mut events)) = self.gpu_submitted.pop_front() else {
                break;
            };
            for ev in events.drain(..) {
                match ev {
                    CounterEvent::Samples(ch, _) | CounterEvent::Clear(ch) => {
                        self.gpu_synced_channels.remove(&ch);
                    }
                    CounterEvent::Report(_, target) => {
                        self.free_gpu_report_slot(target.page, target.offset);
                    }
                }
            }
            if events.capacity() <= 16_384 && events.capacity() > self.recycled_gpu_events.capacity()
            {
                self.recycled_gpu_events = events;
            }
        }
        if !self.ledger.has_submitted_up_to(completed) {
            return Ok(());
        }
        let mut slots = std::mem::take(&mut self.scratch_slots);
        slots.clear();
        slots.extend(self.ledger.finished_queries(completed));
        if slots.is_empty() {
            self.scratch_slots = slots;
            self.ledger.settle(completed, |_| 0);
            return Ok(());
        }
        if !slots.is_sorted() {
            slots.sort_unstable();
        }
        let mut samples = std::mem::take(&mut self.scratch_samples);
        samples.clear();
        samples.resize(slots.len(), [0_u64; 2]);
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
            let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
            // SAFETY: the submissions that used the queries finished, and `results` holds both
            // values for each of them.
            let read =
                unsafe { dev.get_query_pool_results(first.pool, first.index, results, flags) };
            outcome = outcome.and(were_read(read));
        }
        if self.pinned_queries.is_empty() {
            for stretch in stretches(&slots) {
                if let Some(first) = stretch.first() {
                    let count = u32::try_from(stretch.len()).unwrap_or(0);
                    // SAFETY: `hostQueryReset` is enabled and no batch uses these unpinned queries.
                    unsafe { dev.reset_query_pool(first.pool, first.index, count) };
                }
            }
            let mut hint = 0_usize;
            self.ledger.settle(completed, |slot| {
                let at = if slots.get(hint) == Some(&slot) {
                    let cur = hint;
                    hint = hint.saturating_add(1);
                    Ok(cur)
                } else {
                    match slots.binary_search(&slot) {
                        Ok(found) => {
                            hint = found.saturating_add(1);
                            Ok(found)
                        }
                        Err(e) => Err(e),
                    }
                };
                let s = at.ok().and_then(|at| samples.get(at));
                s.map_or(0, |&s| counted_samples(s))
            });
            // The last one is taken first, so draws use consecutive queries.
            self.free.extend(slots.iter().rev().copied());
        } else {
            let mut unpinned = std::mem::take(&mut self.scratch_unpinned);
            unpinned.clear();
            unpinned.reserve(slots.len());
            for &slot in &slots {
                if self.pinned_queries.contains_key(&slot) {
                    self.deferred_reset_queries.push(slot);
                } else {
                    unpinned.push(slot);
                }
            }
            for stretch in stretches(&unpinned) {
                if let Some(first) = stretch.first() {
                    let count = u32::try_from(stretch.len()).unwrap_or(0);
                    // SAFETY: `hostQueryReset` is enabled and no batch uses these unpinned queries.
                    unsafe { dev.reset_query_pool(first.pool, first.index, count) };
                }
            }
            let mut hint = 0_usize;
            self.ledger.settle(completed, |slot| {
                let at = if slots.get(hint) == Some(&slot) {
                    let cur = hint;
                    hint = hint.saturating_add(1);
                    Ok(cur)
                } else {
                    match slots.binary_search(&slot) {
                        Ok(found) => {
                            hint = found.saturating_add(1);
                            Ok(found)
                        }
                        Err(e) => Err(e),
                    }
                };
                let s = at.ok().and_then(|at| samples.get(at));
                s.map_or(0, |&s| counted_samples(s))
            });
            // The last one is taken first, so draws use consecutive queries.
            self.free.extend(unpinned.iter().rev().copied());
            self.scratch_unpinned = unpinned;
        }
        self.scratch_slots = slots;
        self.scratch_samples = samples;
        outcome
    }

    /// Destroys the queries and GPU evaluator. The device must be idle.
    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext, dev: &ash::Device) {
        if let Some(eval) = self.gpu_eval.take() {
            eval.destroy(ctx, dev);
        }
        self.free.clear();
        self.deferred_reset_queries.clear();
        self.pinned_queries.clear();
        self.pinned_recording.clear();
        self.pinned_submitted.clear();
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
            self.zpass.record_samples(counter, slot);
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
        self.zpass.record_samples(counter, slot);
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
    pub(super) fn seal_zpass_without_batch(&mut self) {
        if self.pending_cb.is_none() {
            self.zpass.seal(self.fence_seq.get());
        }
    }

    pub(super) fn seal_zpass_of_submission(&mut self, cb: vk::CommandBuffer, fence: GpuFenceSeq) {
        // The events belong to the batch, which may still be recording when another one goes out.
        if self.pending_cb.is_none_or(|batch| batch == cb) {
            self.zpass.seal(fence.get());
        }
    }

    pub(crate) fn select_zpass_counter(&mut self, counter: Option<ChannelHandle>) {
        self.zpass.ledger.select(counter);
    }

    pub(crate) fn clear_zpass_counter(&mut self, counter: ChannelHandle) -> Res<()> {
        self.end_zpass_stretch()?;
        self.zpass.record_clear(counter);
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
        self.zpass.record_report(value, target);
        self.seal_zpass_without_batch();
        Ok(())
    }

    /// Stores a render condition already resolved to a constant boolean on `ImageStage`.
    pub(crate) fn set_gpu_render_condition_immediate(&mut self, cond_seq: u64, paints: bool) {
        if paints {
            GPU_COND_CONST_T.fetch_add(1, Ordering::Relaxed);
        } else {
            GPU_COND_CONST_F.fetch_add(1, Ordering::Relaxed);
        }
        self.zpass
            .set_cond_state(cond_seq, GpuCondState::Constant(paints));
    }

    /// Evaluates a deferred render condition `cond_seq` in stream order using either already-settled
    /// CPU values (zero render-pass break) or the GPU compute evaluator + `VK_EXT_conditional_rendering`.
    #[expect(
        clippy::too_many_lines,
        reason = "single stream-ordered evaluator combining CPU fast-path and GPU compute fallback"
    )]
    pub(crate) fn set_gpu_render_condition(
        &mut self,
        cond_seq: u64,
        page: u64,
        slots: CondSlots,
        test: RenderTest,
    ) -> Res<()> {
        if self.zpass.gpu_report_pages_invalid.contains(&page)
            || !self.device_limits.conditional_rendering
        {
            self.finish_zpass_reports(Some(&[page]))?;
            let paints = self.zpass.ledger.decide(page, slots, test);
            self.set_gpu_render_condition_immediate(cond_seq, paints);
            return Ok(());
        }
        // Only query the Vulkan timeline semaphore and settle finished queries when these slots
        // actually have unsettled GPU work; already-settled slots resolve immediately on CPU.
        if self.zpass.needs_gpu_for_slots(page, slots)
            && (!self.zpass.ledger.submitted.is_empty() || !self.zpass.pinned_submitted.is_empty())
        {
            let completed = self.query_completed_timeline()?;
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            self.zpass.settle(dev, completed)?;
        }
        if !self.zpass.needs_gpu_for_slots(page, slots) {
            let paints = self.zpass.ledger.decide(page, slots, test);
            self.set_gpu_render_condition_immediate(cond_seq, paints);
            return Ok(());
        }
        // Capacity safety valve: if channel/report tables are full, settle synchronously and reset.
        if self.zpass.gpu_channel_map.len() >= MAX_GPU_CHANNELS.saturating_sub(8)
            || (self.zpass.gpu_free_report_slots.is_empty()
                && usize::try_from(self.zpass.gpu_next_report_slot).unwrap_or(usize::MAX)
                    >= MAX_GPU_REPORT_SLOTS.saturating_sub(64))
        {
            self.settle_zpass_counters()?;
            self.zpass.gpu_channel_map.clear();
            self.zpass.gpu_synced_channels.clear();
            self.zpass.gpu_report_slots.clear();
            self.zpass.gpu_report_slots_by_page.clear();
            self.zpass.gpu_free_report_slots.clear();
            self.zpass.gpu_next_report_slot = 0;
            let paints = self.zpass.ledger.decide(page, slots, test);
            self.set_gpu_render_condition_immediate(cond_seq, paints);
            return Ok(());
        }

        let cb = self.acquire_batched_command_buffer()?;
        let dev = {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            dev.clone()
        };
        // Vulkan forbids vkCmdCopyQueryPoolResults / vkCmdUpdateBuffer / vkCmdDispatch inside a
        // render pass; ending the pass also closes any open occlusion query cleanly.
        self.end_active_render_pass(&dev, cb);

        if self.zpass.gpu_eval.is_none() {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            self.zpass.gpu_eval = Some(ZPassGpuEvaluator::create(ctx, &dev, cb)?);
        }

        // Allocate predicate ring slot; wait ONLY if wrapped across > 4096 in-flight predicates.
        let pred_idx = self.zpass.next_pred_idx & (MAX_GPU_PREDS - 1);
        self.zpass.next_pred_idx = self.zpass.next_pred_idx.wrapping_add(1);
        let reuse_fence = self
            .zpass
            .pred_in_flight_fence
            .get(pred_idx)
            .copied()
            .unwrap_or(0);
        if reuse_fence > 0 {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (h, dev_ref) = dev_handles(ctx)?;
            // SAFETY: `h.timeline_semaphore` is live.
            let completed = unsafe { dev_ref.get_semaphore_counter_value(h.timeline_semaphore) }
                .map_err(|e| vk_err("vkGetSemaphoreCounterValue", e))?;
            if completed < reuse_fence {
                wait_timeline_semaphore_raw(
                    dev_ref,
                    h.timeline_semaphore,
                    GpuFenceSeq::new(reuse_fence),
                )
                .map_err(|e| vk_err("vkWaitSemaphores", e))?;
            }
        }
        self.zpass.pred_used_in_recording.push(pred_idx);

        // Drain all un-flushed events in stream order and encode GPU compute ops.
        let mut drained: Vec<CounterEvent> = Vec::new();
        while let Some((_, mut evs)) = self.zpass.gpu_submitted.pop_front() {
            drained.extend(evs.drain(..));
            if evs.capacity() <= 16_384 && evs.capacity() > self.zpass.recycled_gpu_events.capacity()
            {
                self.zpass.recycled_gpu_events = evs;
            }
        }
        drained.append(&mut self.zpass.gpu_recording);
        if self.zpass.gpu_eval.is_some() {
            self.reset_bound_compute_state();
        }

        let mut ops: Vec<[u32; 4]> = Vec::with_capacity(drained.len().saturating_add(8));
        let mut queries: Vec<QuerySlot> = Vec::new();
        let flush_chunk = |zpass: &mut ZPassCounters,
                               ops: &mut Vec<[u32; 4]>,
                               queries: &mut Vec<QuerySlot>| {
            if ops.is_empty() {
                return;
            }
            if let Some(ref eval) = zpass.gpu_eval {
                eval.dispatch_chunk(&dev, cb, queries, ops);
            }
            zpass.pin_queries(queries);
            ops.clear();
            queries.clear();
        };

        let ensure_channel = |zpass: &mut ZPassCounters,
                              ch: ChannelHandle,
                              seed_if_unsynced: bool,
                              ops: &mut Vec<[u32; 4]>|
         -> u32 {
            let idx = if let Some(&existing) = zpass.gpu_channel_map.get(&ch) {
                existing
            } else {
                let next = u32::try_from(zpass.gpu_channel_map.len()).unwrap_or(0);
                zpass.gpu_channel_map.insert(ch, next);
                next
            };
            if zpass.gpu_synced_channels.insert(ch) && seed_if_unsynced {
                let init = zpass.ledger.total(ch);
                ops.push([
                    OP_SET_CH,
                    idx,
                    init as u32,
                    (init >> 32) as u32,
                ]);
            }
            idx
        };

        for ev in drained {
            if ops.len() >= MAX_GPU_OPS_PER_DISPATCH - 8
                || queries.len() >= MAX_QUERY_SCRATCH - 1
            {
                flush_chunk(&mut self.zpass, &mut ops, &mut queries);
            }
            match ev {
                CounterEvent::Clear(ch) => {
                    let ch_idx = ensure_channel(&mut self.zpass, ch, false, &mut ops);
                    ops.push([OP_SET_CH, ch_idx, 0, 0]);
                }
                CounterEvent::Samples(ch, slot) => {
                    let ch_idx = ensure_channel(&mut self.zpass, ch, true, &mut ops);
                    let q_idx = u32::try_from(queries.len()).unwrap_or(0);
                    queries.push(slot);
                    ops.push([OP_ADD_CH_QUERY, ch_idx, q_idx, 0]);
                }
                CounterEvent::Report(val, target) => {
                    if let Some(rep_idx) =
                        self.zpass.alloc_gpu_report_slot(target.page, target.offset)
                    {
                        match val {
                            Maxwell3dReportValue::ZPass(ch) => {
                                let ch_idx = ensure_channel(&mut self.zpass, ch, true, &mut ops);
                                ops.push([OP_WRITE_REP_CH, rep_idx, ch_idx, 0]);
                            }
                            Maxwell3dReportValue::Known(v) => {
                                ops.push([OP_WRITE_REP_IMM, rep_idx, v, 0]);
                            }
                        }
                    }
                }
            }
        }

        if ops.len() >= MAX_GPU_OPS_PER_DISPATCH - 4 {
            flush_chunk(&mut self.zpass, &mut ops, &mut queries);
        }

        let (first, second) = slots;
        let loads = (
            (self.zpass).load_op(page, first, [OP_LOAD_A_REP, OP_LOAD_A_IMM]),
            second.map(|slot| (self.zpass).load_op(page, slot, [OP_LOAD_B_REP, OP_LOAD_B_IMM])),
        );
        let (Some(first), None | Some(Some(_))) = loads else {
            // The counters still have to take in what was drained.
            flush_chunk(&mut self.zpass, &mut ops, &mut queries);
            self.pending_ops = self.pending_ops.saturating_add(1);
            GPU_COND_LOST.fetch_add(1, Ordering::Relaxed);
            self.set_gpu_render_condition_immediate(cond_seq, true);
            return Ok(());
        };
        ops.push(first);
        ops.extend(loads.1.flatten());
        ops.push([
            OP_EVAL_COND,
            test.mode(),
            u32::try_from(pred_idx).unwrap_or(0),
            0,
        ]);
        flush_chunk(&mut self.zpass, &mut ops, &mut queries);
        self.pending_ops = self.pending_ops.saturating_add(1);

        let state_buf = self
            .zpass
            .gpu_eval
            .as_ref()
            .ok_or(E::RecorderStateViolation("missing_zpass_gpu_eval"))?
            .state_buf
            .buffer;
        let pred_offset =
            (u64::from(PRED_BASE_U32) * 4).saturating_add((pred_idx as u64).saturating_mul(4));
        self.zpass.set_cond_state(
            cond_seq,
            GpuCondState::GpuPredicate {
                buffer: state_buf,
                offset: pred_offset,
            },
        );
        GPU_COND_PRED.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Synchronously resolves a `cond_seq` to a CPU boolean (used only for rare `ExactDraw`
    /// fallback under a GPU-deferred condition).
    pub(crate) fn resolve_gpu_cond_sync(&mut self, cond_seq: u64) -> Res<bool> {
        if cond_seq == 0 {
            return Ok(true);
        }
        match self.zpass.cond_state(cond_seq) {
            None => Ok(true),
            Some(GpuCondState::Constant(paints)) => Ok(paints),
            Some(GpuCondState::GpuPredicate { buffer, offset }) => {
                self.flush_pending_batch()?;
                let staging = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (h, dev) = dev_handles(ctx)?;
                    let fence = self.fence_seq;
                    wait_timeline_semaphore_raw(dev, h.timeline_semaphore, fence)
                        .map_err(|e| vk_err("vkWaitSemaphores", e))?;
                    VkBufferEntry::create(
                        ctx,
                        4,
                        vk::BufferUsageFlags::TRANSFER_DST,
                        vk::MemoryPropertyFlags::HOST_VISIBLE
                            .bitor(vk::MemoryPropertyFlags::HOST_COHERENT),
                        false,
                    )?
                };
                let cb = self.acquire_batched_command_buffer()?;
                let dev_cl = {
                    let ctx = self.context.as_ref().ok_or_else(finished_err)?;
                    let (_, dev) = dev_handles(ctx)?;
                    dev.clone()
                };
                self.end_active_render_pass(&dev_cl, cb);
                let region = vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(0)
                    .size(4);
                // SAFETY: `cb` is recording outside any render pass; both buffers cover 4 bytes.
                unsafe { dev_cl.cmd_copy_buffer(cb, buffer, staging.buffer, &[region]) };
                self.pending_ops = self.pending_ops.saturating_add(1);
                self.flush_pending_batch()?;
                let ctx2 = self.context.as_ref().ok_or_else(finished_err)?;
                let (h2, dev2) = dev_handles(ctx2)?;
                wait_timeline_semaphore_raw(dev2, h2.timeline_semaphore, self.fence_seq)
                    .map_err(|e| vk_err("vkWaitSemaphores", e))?;
                let slice = staging.mapped_slice(4)?;
                let mut bytes = [0_u8; 4];
                bytes.copy_from_slice(slice);
                staging.destroy(ctx2);
                let paints = u32::from_le_bytes(bytes) != 0;
                self.zpass
                    .set_cond_state(cond_seq, GpuCondState::Constant(paints));
                Ok(paints)
            }
        }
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
        while let Some(&(fence, _)) = self.zpass.pinned_submitted.front() {
            self.wait_and_settle_zpass(fence)?;
        }
        Ok(())
    }

    pub(crate) const fn has_zpass_reports_coming(&self) -> bool {
        self.zpass.ledger.has_reports_coming()
    }

    pub(crate) fn has_zpass_work_to_land(&self) -> bool {
        self.zpass.ledger.has_news
            || !self.zpass.ledger.submitted.is_empty()
            || !self.zpass.pinned_submitted.is_empty()
    }

    /// Submits what a report still waits for, which nobody else may do before the guest looks.
    pub(crate) fn submit_recorded_reports(&mut self) -> Res<()> {
        if self.zpass.ledger.records_report_of(None) {
            self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::QuietRep)?;
            self.seal_zpass_without_batch();
        }
        Ok(())
    }

    pub(crate) const fn has_zpass_news(&self) -> bool {
        self.zpass.ledger.has_news
    }

    pub(crate) fn min_pending_zpass_fence(&self) -> Option<u64> {
        self.zpass
            .ledger
            .submitted
            .front()
            .map(|&(f, _)| f)
            .into_iter()
            .chain(self.zpass.pinned_submitted.front().map(|&(f, _)| f))
            .min()
    }

    /// Settles completed timeline fences and returns all known report pages ready to land.
    pub(crate) fn collect_known_reports(&mut self) -> Res<Vec<(u64, u64, Vec<ReportRun>)>> {
        let completed = if self.min_pending_zpass_fence().is_some() {
            self.query_completed_timeline()?
        } else {
            self.last_completed_timeline()
        };
        self.collect_known_reports_at(completed)
    }

    /// Settles completed timeline fences using an already-queried `completed` counter and returns
    /// all known report pages ready to land.
    pub(crate) fn collect_known_reports_at(
        &mut self,
        completed: u64,
    ) -> Res<Vec<(u64, u64, Vec<ReportRun>)>> {
        if self
            .min_pending_zpass_fence()
            .is_some_and(|fence| fence <= completed)
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            self.zpass.settle(dev, completed)?;
        }
        Ok(self.zpass.ledger.collect_known_pages())
    }

    /// Removes report pages whose batched landing succeeded.
    pub(crate) fn finalize_known_reports(&mut self, landed: &[(u64, bool)]) {
        let removed = self.zpass.ledger.finalize_known_pages(landed);
        for page in removed {
            self.zpass.clear_gpu_report_page(page);
        }
    }

    fn wait_and_settle_zpass(&mut self, fence: u64) -> Res<()> {
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        // SAFETY: `h.timeline_semaphore` is live for the lifetime of `ctx`.
        let completed = unsafe { dev.get_semaphore_counter_value(h.timeline_semaphore) }
            .map_err(|e| vk_err("vkGetSemaphoreCounterValue", e))?;
        if completed < fence {
            let t0 = self.perf.start_timer();
            wait_timeline_semaphore_raw(dev, h.timeline_semaphore, GpuFenceSeq::new(fence))
                .map_err(|e| vk_err("vkWaitSemaphores", e))?;
            Vk3dPerfAtomics::add_ns_opt(&self.perf.vk_submit_wait_ns, t0);
        }
        let settled = completed.max(fence);
        self.last_completed_timeline = self.last_completed_timeline.max(settled);
        self.zpass.settle(dev, settled)
    }

    /// Takes the report bytes of these pages (all of them without `ids`), waiting for the draws they
    /// count.
    pub(crate) fn take_zpass_report_pages(
        &mut self,
        ids: Option<&[u64]>,
    ) -> Res<Vec<SsboReadback>> {
        self.finish_zpass_reports(ids)?;
        let (out, removed) = self.zpass.ledger.take_pages_with_removed(ids);
        for page in removed {
            self.zpass.clear_gpu_report_page(page);
        }
        Ok(out)
    }

    /// Returns `true` if `pending_cb` currently holds an unsubmitted report for any page in `ids`.
    pub(super) fn has_recorded_zpass_reports(&self, ids: &[u64]) -> bool {
        !ids.is_empty() && self.zpass.ledger.records_report_of(Some(ids))
    }

    /// Settles completed `ZPass` fences up to `completed` and returns the latest submitted fence
    /// still awaited by any report page in `ids` (if `> completed`).
    pub(super) fn settle_and_find_zpass_report_fence(
        &mut self,
        ids: &[u64],
        completed: u64,
    ) -> Res<Option<u64>> {
        if self
            .min_pending_zpass_fence()
            .is_some_and(|fence| fence <= completed)
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            self.zpass.settle(dev, completed)?;
        }
        if ids.is_empty() || !self.zpass.ledger.waits_for(Some(ids)) {
            return Ok(None);
        }
        let Some(&(first_fence, _)) = self.zpass.ledger.submitted.front() else {
            return Err(E::RecorderStateViolation("zpass_report_never_submitted"));
        };
        let target_fence = self
            .zpass
            .ledger
            .submitted
            .iter()
            .rev()
            .find(|(_, events)| {
                events.iter().any(|ev| {
                    matches!(
                        ev,
                        CounterEvent::Report(_, t) if ids.contains(&t.page)
                    )
                })
            })
            .map_or(first_fence, |&(f, _)| f);
        if target_fence <= completed {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            self.zpass.settle(dev, completed)?;
            return Ok(None);
        }
        Ok(Some(target_fence))
    }

    /// Non-blocking counterpart of [`Self::finish_zpass_reports`]: submits any unsubmitted reports
    /// for `ids`, settles already-completed fences, and returns `Ok(Some(fence))` when the caller
    /// should wait on `fence` off-worker before landing.
    #[cfg_attr(
        not(test),
        expect(dead_code, reason = "superseded by fused prepare_urgent_early_land_nonblocking")
    )]
    pub(crate) fn prepare_zpass_reports_nonblocking(
        &mut self,
        ids: Option<&[u64]>,
    ) -> Res<Option<u64>> {
        if !self.zpass.ledger.waits_for(ids) {
            return Ok(None);
        }
        if self.zpass.ledger.records_report_of(ids) {
            self.submit_pending_batch_async_with_cause(super::perf::SubmitCause::ZpassSync)?;
            self.seal_zpass_without_batch();
        }
        let completed = self.query_completed_timeline()?;
        if self
            .min_pending_zpass_fence()
            .is_some_and(|fence| fence <= completed)
        {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            self.zpass.settle(dev, completed)?;
        }
        if !self.zpass.ledger.waits_for(ids) {
            return Ok(None);
        }
        let Some(&(first_fence, _)) = self.zpass.ledger.submitted.front() else {
            return Err(E::RecorderStateViolation("zpass_report_never_submitted"));
        };
        let target_fence = self
            .zpass
            .ledger
            .submitted
            .iter()
            .rev()
            .find(|(_, events)| {
                events.iter().any(|ev| {
                    matches!(
                        ev,
                        CounterEvent::Report(_, t)
                            if ids.is_none_or(|wanted| wanted.contains(&t.page))
                    )
                })
            })
            .map_or(first_fence, |&(f, _)| f);
        if target_fence <= completed {
            let ctx = self.context.as_ref().ok_or_else(finished_err)?;
            let (_, dev) = dev_handles(ctx)?;
            self.zpass.settle(dev, completed)?;
            return Ok(None);
        }
        Ok(Some(target_fence))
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
        let pending_seqs: Vec<u64> = self.zpass.cond_order.iter().copied().collect();
        let mut preserved = Vec::new();
        for seq in pending_seqs {
            if let Ok(paints) = self.resolve_gpu_cond_sync(seq) {
                preserved.push((seq, paints));
            }
        }
        let mut ledger = std::mem::take(&mut self.zpass.ledger);
        ledger.preserved_conds = preserved;
        Ok(ledger)
    }

    pub(crate) fn restore_zpass_ledger(&mut self, mut ledger: ZPassLedger) {
        let preserved = std::mem::take(&mut ledger.preserved_conds);
        self.zpass.ledger = ledger;
        for (seq, paints) in preserved {
            self.zpass
                .set_cond_state(seq, GpuCondState::Constant(paints));
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::by_address::tests::Dice;
    use ash::vk;
    use ash::vk::Handle;
    use viberden_gpu_core::maxwell::RenderTest;
    use viberden_gpu_core::{Maxwell3dReportValue, counter_report_bytes};
    use viberden_types::ChannelHandle;

    use super::{
        CondSlot, PAGE_BYTES, QuerySlot, ReportPage, ZPassLedger, ZPassReportTarget, counted_samples,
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

    /// Settles a report of `value` at `offset` of page 1.
    fn settled(ledger: &mut ZPassLedger, value: u32, offset: u16) {
        ledger.report(Maxwell3dReportValue::Known(value), target(1, offset, 16));
        ledger.settle_without_draws();
    }

    #[test]
    fn a_condition_sees_a_report_that_landed_before_the_worker_got_to_it() {
        let mut ledger = ZPassLedger::default();
        let page = report_page_id(1);
        let pair = (CondSlot::Report(0), Some(CondSlot::Report(16)));
        settled(&mut ledger, 7, 0);
        settled(&mut ledger, 7, 16);
        assert!(!ledger.decide(page, pair, RenderTest::Differ));
        // The page lands, and another report makes it wait again under another number.
        assert_eq!(ledger.take_pages(None).len(), 1);
        assert!(!ledger.decide(page, pair, RenderTest::Differ));
        settled(&mut ledger, 9, 32);
        assert!(!ledger.decide(page, pair, RenderTest::Differ));
        // One of the two is written again, and then lands without the other.
        settled(&mut ledger, 8, 16);
        assert!(ledger.decide(page, pair, RenderTest::Differ));
        // This time nobody asked for the page: the worker brought it to memory by itself.
        assert_eq!(ledger.collect_known_pages().len(), 1);
        assert_eq!(ledger.finalize_known_pages(&[(page, true)]), [page]);
        assert!(ledger.decide(page, pair, RenderTest::Differ));
        // What memory had at the condition wins over what landed there before.
        let known = (CondSlot::Report(0), Some(CondSlot::Value(7)));
        assert!(!ledger.decide(page, known, RenderTest::Differ));
    }

    #[test]
    fn landed_reports_outlive_many_other_pages_and_an_unknown_one_paints() {
        let mut ledger = ZPassLedger::default();
        settled(&mut ledger, 7, 0);
        let _ = ledger.take_pages(None);
        let equal = (CondSlot::Report(0), Some(CondSlot::Value(6)));
        for other in 2..1000 {
            ledger.report(Maxwell3dReportValue::Known(1), target(other, 0, 16));
            ledger.settle_without_draws();
            let _ = ledger.take_pages(None);
            assert!(!ledger.decide(report_page_id(1), equal, RenderTest::Equal));
        }
        assert!(ledger.decide(report_page_id(5000), equal, RenderTest::Equal));
    }

    #[test]
    fn a_value_is_put_together_from_halves_that_landed_apart() {
        let mut ledger = ZPassLedger::default();
        let page = report_page_id(1);
        for (value, offset) in [(3, 0), (4, 4)] {
            assert_eq!(ledger.value_of(page, CondSlot::Report(0)), None);
            ledger.report(Maxwell3dReportValue::Known(value), target(1, offset, 4));
            ledger.settle_without_draws();
            if offset == 0 {
                let _ = ledger.take_pages(None);
            }
        }
        assert_eq!(ledger.value_of(page, CondSlot::Report(0)), Some(3 | 4 << 32));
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
