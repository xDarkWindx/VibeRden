//! Dedicated graphics-family side queue for non-blocking SSBO readback copies.
//!
//! When the physical device exposes at least two queues in the graphics family, `SideCopyQueue`
//! executes `vkCmdCopyBuffer` readbacks for already-submitted SSBOs without closing the active
//! render pass or flushing the open main-queue command buffer:
//! - Each side submission waits on the main timeline semaphore at `max(writer_fence, last_main_fence)`
//!   (`VK_PIPELINE_STAGE_TRANSFER_BIT`) so the newest main-queue write is complete and visible.
//! - Every subsequent main-queue submission waits on this queue's timeline semaphore at the latest
//!   unwaited side value (`VK_PIPELINE_STAGE_ALL_COMMANDS_BIT`) so later main writes cannot
//!   clobber a source SSBO while a side copy is still reading it.
//! - Monotonic `last_main_fence` prevents an older writer wait from sitting behind a newer wait
//!   on the same side queue while an intermediate main submission waits on the side queue.

use std::sync::Arc;

use ash::vk;
use ash::vk::{AccessFlags as Acc, PipelineStageFlags as Stg};
use viberden_types::GpuFenceSeq;

use super::Res;
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context_probe::vk_err;

const SIDE_QUEUE_SLOTS: usize = 64;

pub(super) struct SideCopyQueue {
    queue: vk::Queue,
    pool: vk::CommandPool,
    slots: Vec<(vk::CommandBuffer, u64)>,
    next_slot: usize,
    semaphore: vk::Semaphore,
    next_value: u64,
    last_main_fence: u64,
    pending_main_wait_val: u64,
    last_main_waited_val: u64,
    known_completed: u64,
}

impl SideCopyQueue {
    pub(super) fn create(dev: &ash::Device, queue_family_index: u32, queue: vk::Queue) -> Res<Self> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(
                vk::CommandPoolCreateFlags::TRANSIENT
                    | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
            )
            .queue_family_index(queue_family_index);
        // SAFETY: `dev` is live and `queue_family_index` matches `queue`.
        let pool = unsafe { dev.create_command_pool(&pool_info, None) }
            .map_err(|e| vk_err("vkCreateCommandPool(side)", e))?;
        let alloc_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(SIDE_QUEUE_SLOTS as u32);
        // SAFETY: `dev` and `pool` are live.
        let cbs = match unsafe { dev.allocate_command_buffers(&alloc_info) } {
            Ok(cbs) => cbs,
            Err(e) => {
                // SAFETY: `pool` was just created and has no submitted work.
                unsafe { dev.destroy_command_pool(pool, None) };
                return Err(vk_err("vkAllocateCommandBuffers(side)", e));
            }
        };
        let mut sem_ty = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let sem_info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_ty);
        // SAFETY: Timeline semaphores are enabled on `dev` and `sem_ty` outlives the call.
        let semaphore = match unsafe { dev.create_semaphore(&sem_info, None) } {
            Ok(s) => s,
            Err(e) => {
                // SAFETY: `pool` has no submitted work.
                unsafe { dev.destroy_command_pool(pool, None) };
                return Err(vk_err("vkCreateSemaphore(side)", e));
            }
        };
        let slots = cbs.into_iter().map(|cb| (cb, 0_u64)).collect();
        Ok(Self {
            queue,
            pool,
            slots,
            next_slot: 0,
            semaphore,
            next_value: 1,
            last_main_fence: 0,
            pending_main_wait_val: 0,
            last_main_waited_val: 0,
            known_completed: 0,
        })
    }

    #[inline]
    pub(super) const fn last_completed(&self) -> u64 {
        self.known_completed
    }

    #[inline]
    pub(super) const fn is_idle_known(&self) -> bool {
        self.known_completed >= self.next_value.saturating_sub(1)
    }

    pub(super) fn query_completed(&mut self, dev: &ash::Device) -> Res<u64> {
        if self.next_value <= 1 {
            return Ok(0);
        }
        // SAFETY: `self.semaphore` belongs to `dev` and is live until `destroy`.
        let val = unsafe { dev.get_semaphore_counter_value(self.semaphore) }
            .map_err(|e| vk_err("vkGetSemaphoreCounterValue(side)", e))?;
        self.known_completed = self.known_completed.max(val);
        Ok(self.known_completed)
    }

    pub(super) fn wait_value(&mut self, dev: &ash::Device, value: u64) -> Res<()> {
        if value == 0 || self.known_completed >= value {
            return Ok(());
        }
        if self.query_completed(dev)? >= value {
            return Ok(());
        }
        wait_timeline_semaphore_raw(dev, self.semaphore, GpuFenceSeq::new(value))
            .map_err(|e| vk_err("vkWaitSemaphores(side)", e))?;
        self.known_completed = self.known_completed.max(value);
        Ok(())
    }

    pub(super) fn wait_idle(&mut self, dev: &ash::Device) -> Res<()> {
        let last = self.next_value.saturating_sub(1);
        self.wait_value(dev, last)
    }

    /// Returns `(side_semaphore, wait_val)` that the next main-queue `vkQueueSubmit` must wait on
    /// at `VK_PIPELINE_STAGE_ALL_COMMANDS_BIT`, if any new side copy was submitted since the last
    /// main-queue wait. Call [`Self::mark_main_waited`] once `vkQueueSubmit` succeeds.
    #[inline]
    pub(super) fn peek_main_wait(&self) -> Option<(vk::Semaphore, u64)> {
        (self.pending_main_wait_val > self.last_main_waited_val
            && self.pending_main_wait_val > self.known_completed)
            .then_some((self.semaphore, self.pending_main_wait_val))
    }

    #[inline]
    pub(super) fn mark_main_waited(&mut self, val: u64) {
        self.last_main_waited_val = self.last_main_waited_val.max(val);
    }

    /// Submits buffer copies on the dedicated side queue waiting on `main_semaphore` at
    /// `max(writer_fence, last_main_fence)`. Returns `Ok(None)` if `writer_fence` exceeds
    /// `submitted_main_fence` (caller must submit on the main queue instead).
    pub(super) fn submit_copies(
        &mut self,
        dev: &ash::Device,
        main_semaphore: vk::Semaphore,
        submitted_main_fence: u64,
        writer_fence: u64,
        copies: &[(vk::Buffer, vk::Buffer, &[vk::BufferCopy])],
    ) -> Res<Option<u64>> {
        if copies.is_empty() {
            return Ok(None);
        }
        let wait_main = writer_fence.max(self.last_main_fence);
        if wait_main > submitted_main_fence {
            return Ok(None);
        }
        let slot_idx = self.next_slot;
        let (cb, prev_val) = self.slots[slot_idx];
        if prev_val != 0 && self.known_completed < prev_val {
            self.wait_value(dev, prev_val)?;
        }
        // SAFETY: `cb` is no longer in flight (waited above).
        unsafe { dev.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| vk_err("vkResetCommandBuffer(side)", e))?;
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: `cb` was reset above and belongs to `dev`.
        unsafe { dev.begin_command_buffer(cb, &begin_info) }
            .map_err(|e| vk_err("vkBeginCommandBuffer(side)", e))?;
        for &(src, dst, regions) in copies {
            if !regions.is_empty() {
                // SAFETY: `src` and `dst` are live buffers and `regions` are bounds-checked.
                unsafe { dev.cmd_copy_buffer(cb, src, dst, regions) };
            }
        }
        let post_bar = vk::MemoryBarrier::default()
            .src_access_mask(Acc::TRANSFER_WRITE)
            .dst_access_mask(Acc::HOST_READ);
        // SAFETY: `cb` is recording outside any render pass.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                Stg::TRANSFER,
                Stg::HOST,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&post_bar),
                &[],
                &[],
            );
        }
        // SAFETY: `cb` is recording outside any render pass.
        unsafe { dev.end_command_buffer(cb) }
            .map_err(|e| vk_err("vkEndCommandBuffer(side)", e))?;

        let value = self.next_value;
        let wait_sems = [main_semaphore];
        let wait_vals = [wait_main];
        let wait_stages = [Stg::TRANSFER];
        let sig_sems = [self.semaphore];
        let sig_vals = [value];
        let cbs = [cb];
        let mut tl = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&sig_vals);
        let mut sub = vk::SubmitInfo::default()
            .command_buffers(&cbs)
            .signal_semaphores(&sig_sems);
        if wait_main > 0 {
            tl = tl.wait_semaphore_values(&wait_vals);
            sub = sub
                .wait_semaphores(&wait_sems)
                .wait_dst_stage_mask(&wait_stages);
        }
        sub = sub.push_next(&mut tl);
        // SAFETY: `cb` is executable and both semaphores belong to `dev`.
        unsafe { dev.queue_submit(self.queue, &[sub], vk::Fence::null()) }
            .map_err(|e| vk_err("vkQueueSubmit(side)", e))?;

        self.last_main_fence = wait_main;
        self.slots[slot_idx].1 = value;
        self.next_value = self.next_value.saturating_add(1);
        self.next_slot = (slot_idx + 1) % self.slots.len();
        self.pending_main_wait_val = value;
        Ok(Some(value))
    }

    pub(super) fn wait_handle(&self, dev: &Arc<ash::Device>) -> (Arc<ash::Device>, vk::Semaphore) {
        (Arc::clone(dev), self.semaphore)
    }

    pub(super) fn destroy(self, dev: &ash::Device) {
        // SAFETY: Caller waited for device/side queue idle before destroying session handles.
        unsafe {
            dev.destroy_semaphore(self.semaphore, None);
            dev.destroy_command_pool(self.pool, None);
        }
    }
}
