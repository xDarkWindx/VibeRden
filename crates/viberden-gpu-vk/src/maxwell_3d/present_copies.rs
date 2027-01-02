//! Copies of the shown image for a session without a window.
//!
//! The thread that records draws leaves the copy in its batch and goes on. The one that shows the
//! picture waits for the GPU and reads the pixels, so that neither the wait nor the bytes hold up
//! the draws of the next frame.

use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use ash::vk;
use viberden_types::GpuFenceSeq;

use super::barriers::{cmd_resident_surface_barrier_layers, make_readback_host_barrier};
use super::perf::SubmitCause;
use super::ssbos::EagerSkip;
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::cmd_ops::wait_timeline_semaphore_raw;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::resources::{VkBufferEntry, dev_handles};

/// Buffers kept for the next frames.
const MAX_FREE_BUFFERS: usize = 3;

/// What the session and the threads that read its copies tell each other.
#[derive(Default)]
struct Desk {
    state: Mutex<DeskState>,
    changed: Condvar,
}

#[derive(Default)]
struct DeskState {
    /// Copies that nobody will read any more.
    returned: Vec<u64>,
    /// Threads that wait for the GPU or read a buffer right now.
    busy: usize,
    /// The session is gone, and its device and buffers with it.
    closed: bool,
}

impl Desk {
    fn state(&self) -> MutexGuard<'_, DeskState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Runs `work`, which uses the device or a buffer, unless the session is gone.
    fn while_open<R>(&self, work: impl FnOnce() -> Res<R>) -> Res<R> {
        let mut state = self.state();
        if state.closed {
            return Err(finished_err());
        }
        state.busy = state.busy.saturating_add(1);
        drop(state);
        let _leave = Leave(self);
        work()
    }

    /// Lets nobody in any more and waits for those that are.
    fn close(&self) {
        let mut state = self.state();
        state.closed = true;
        while state.busy > 0 {
            state = (self.changed.wait(state)).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Ends the stay of one thread in [`Desk::while_open`].
struct Leave<'a>(&'a Desk);

impl Drop for Leave<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state();
        state.busy = state.busy.saturating_sub(1);
        drop(state);
        self.0.changed.notify_all();
    }
}

struct Lent {
    id: u64,
    buffer: VkBufferEntry,
    /// Value of the timeline that finishes the copy, read or not.
    fence: GpuFenceSeq,
}

/// The buffers of a session, and those of them that another thread reads.
#[derive(Default)]
pub(super) struct PresentCopies {
    free: Vec<VkBufferEntry>,
    lent: Vec<Lent>,
    next_id: u64,
    desk: Arc<Desk>,
}

impl PresentCopies {
    fn buffer(&mut self, ctx: &VkHeadlessContext, bytes: u64, done: u64) -> Res<VkBufferEntry> {
        let mut state = self.desk.state();
        state.returned.retain(|&id| {
            let back = (self.lent.iter()).position(|l| l.id == id && l.fence.get() <= done);
            let Some(at) = back else {
                return true;
            };
            let buffer = self.lent.swap_remove(at).buffer;
            if self.free.len() < MAX_FREE_BUFFERS {
                self.free.push(buffer);
            } else {
                buffer.destroy(ctx);
            }
            false
        });
        drop(state);
        match self.free.iter().position(|b| b.size_bytes >= bytes) {
            Some(at) => Ok(self.free.swap_remove(at)),
            None => VkBufferEntry::create_readback(ctx, bytes, vk::BufferUsageFlags::TRANSFER_DST),
        }
    }

    /// The GPU is idle. Waits for the threads that read a buffer right now; a copy that is read
    /// later is an error.
    pub(super) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        self.desk.close();
        let lent = self.lent.drain(..).map(|l| l.buffer);
        for buffer in lent.chain(self.free.drain(..)) {
            buffer.destroy(ctx);
        }
    }
}

/// How the bytes of the copy become the shown pixels.
#[derive(Debug, Clone, Copy)]
struct Picture {
    width: u32,
    height: u32,
    flip_v: bool,
    opaque: bool,
    format: vk::Format,
}

impl Picture {
    /// Appends `src`, rows of 4-byte pixels without gaps, as RGBA8 to `out`.
    fn append_rgba8(&self, src: &[u8], out: &mut Vec<u8>) {
        let row_bytes = (self.width as usize).saturating_mul(4).max(4);
        out.reserve(src.len());
        let mut append = |row: &[u8]| {
            let start = out.len();
            out.extend_from_slice(row);
            if let Some(row) = out.get_mut(start..) {
                row_to_rgba8(row, self.format, self.opaque);
            }
        };
        if self.flip_v {
            src.chunks_exact(row_bytes).rev().for_each(&mut append);
        } else {
            src.chunks_exact(row_bytes).for_each(&mut append);
        }
    }
}

const fn is_bgra8(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB
    )
}

const fn is_readable(format: vk::Format) -> bool {
    is_bgra8(format)
        || matches!(
            format,
            vk::Format::R8G8B8A8_UNORM
                | vk::Format::R8G8B8A8_SRGB
                | vk::Format::A2B10G10R10_UNORM_PACK32
        )
}

fn row_to_rgba8(row: &mut [u8], format: vk::Format, opaque: bool) {
    let (pixels, _) = row.as_chunks_mut::<4>();
    if format == vk::Format::A2B10G10R10_UNORM_PACK32 {
        for px in pixels {
            let word = u32::from_le_bytes(*px);
            let to_8 = |v: u32| ((v & 0x3FF).saturating_mul(255).saturating_add(511) / 1023) as u8;
            let alpha = ((word >> 30) as u8).saturating_mul(85);
            *px = [to_8(word), to_8(word >> 10), to_8(word >> 20), alpha];
            if opaque {
                px[3] = 0xFF;
            }
        }
        return;
    }
    if is_bgra8(format) {
        for px in &mut *pixels {
            px.swap(0, 2);
        }
    }
    if opaque {
        for px in pixels {
            px[3] = 0xFF;
        }
    }
}

/// A copy of the shown picture on its way from the GPU, for the thread that shows it.
pub struct PresentCopy {
    device: Arc<ash::Device>,
    timeline: vk::Semaphore,
    fence: GpuFenceSeq,
    bytes: NonNull<u8>,
    len: usize,
    picture: Picture,
    id: u64,
    desk: Arc<Desk>,
}

// SAFETY: `bytes` is a mapping that the session keeps until `id` is back at `desk`, which only the
// drop of this value does, or until `desk` closes, and it is read only while `desk` is open. No
// other CPU code reads or writes it in the meantime.
unsafe impl Send for PresentCopy {}

impl PresentCopy {
    fn wait_for_gpu(&self) -> Res<()> {
        wait_timeline_semaphore_raw(&self.device, self.timeline, self.fence)
            .map_err(|e| vk_err("vkWaitSemaphores(present)", e))
    }

    /// Waits until the GPU has drawn the picture, which nobody will look at.
    pub fn skip(self) {
        // A lost device or a session that is gone leave nothing to wait for.
        let _ = self.desk.while_open(|| self.wait_for_gpu());
    }

    /// Waits for the picture and gives its width, its height and its RGBA8 pixels, in the memory
    /// of `out`.
    ///
    /// # Errors
    ///
    /// The device is lost, or the session is gone.
    pub fn read(self, mut out: Vec<u8>) -> Result<(u32, u32, Vec<u8>), E> {
        self.desk.while_open(|| {
            self.wait_for_gpu()?;
            // SAFETY: the buffer has `len` mapped host-coherent bytes and lives while the desk is
            // open and `self` is not dropped, and the GPU has just finished the only write to it.
            let src = unsafe { std::slice::from_raw_parts(self.bytes.as_ptr(), self.len) };
            out.clear();
            self.picture.append_rgba8(src, &mut out);
            Ok(())
        })?;
        viberden_frame_trace::point(viberden_frame_trace::Kind::Present, 0);
        Ok((self.picture.width, self.picture.height, out))
    }
}

impl Drop for PresentCopy {
    fn drop(&mut self) {
        self.desk.state().returned.push(self.id);
    }
}

impl Maxwell3dVkSession {
    /// Sends a copy of the drawn image at `phys_ranges`, or of the part of it in `crop`, to memory
    /// that the CPU reads. The image stays with the GPU. `None` if no such image is there or its
    /// pixels are of another kind.
    pub(crate) fn copy_resident_for_present(
        &mut self,
        phys_ranges: &[(u64, u64)],
        (width, height): (u32, u32),
        crop: Option<[u32; 4]>,
        flip_v: bool,
        opaque: bool,
    ) -> Res<Option<PresentCopy>> {
        self.recycle_completed_in_flight_batches(false)?;
        if !self.pending_surface_clears.is_empty() {
            self.flush_all_pending_surface_clears()?;
        }
        let Some(key) =
            (self.resident_surfaces).find_presentable_color_key(phys_ranges, width, height)
        else {
            return Ok(None);
        };
        let waits_for_rest = !self.deferred_rests.is_empty()
            && (self.resident_surfaces.get(&key)).is_some_and(|e| e.deferred_leftover);
        if waits_for_rest {
            self.materialize_deferred_leftover(&key)?;
        }
        let [x, y, out_w, out_h] = crop.unwrap_or([0, 0, width, height]);
        let inside = out_w != 0
            && out_h != 0
            && x.checked_add(out_w).is_some_and(|end| end <= width)
            && y.checked_add(out_h).is_some_and(|end| end <= height);
        let Some((image, old_layout, format)) = (self.resident_surfaces.get(&key))
            .filter(|e| {
                inside
                    && e.key.bpp_bytes == 4
                    && e.key.depth.max(1) == 1
                    && e.key.array_layers.max(1) == 1
                    && e.key.width >= width
                    && e.key.height >= height
                    && is_readable(e.base_format)
            })
            .map(|e| (e.image, e.current_layout, e.base_format))
        else {
            return Ok(None);
        };
        let (Ok(image_x), Ok(image_y)) = (i32::try_from(x), i32::try_from(y)) else {
            return Ok(None);
        };
        let size = u64::from(out_w)
            .checked_mul(u64::from(out_h))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| E::ReadbackError(String::from("readback_size_overflow")))?;
        let len = usize::try_from(size)
            .map_err(|_| E::ReadbackError(String::from("readback_size_overflow")))?;

        let cb = self.acquire_batched_command_buffer()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let (h, dev) = dev_handles(ctx)?;
        let (timeline, dev) = (h.timeline_semaphore, Arc::clone(dev));
        self.end_active_render_pass(&dev, cb);
        self.flush_pending_cp_barriers_all(&dev, cb);
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let done = self.last_completed_timeline;
        let buffer = self.present_copies.buffer(ctx, size, done)?;
        let bytes = NonNull::from(buffer.mapped_slice(len)?).cast::<u8>();
        let read_layout = if self.use_general_resident_layout {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        let aspect = vk::ImageAspectFlags::COLOR;
        let barrier = |from| {
            cmd_resident_surface_barrier_layers(&dev, cb, image, aspect, 1, from, read_layout);
        };
        barrier(old_layout);
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: aspect,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_offset(vk::Offset3D {
                x: image_x,
                y: image_y,
                z: 0,
            })
            .image_extent(vk::Extent3D {
                width: out_w,
                height: out_h,
                depth: 1,
            });
        // SAFETY: `cb` records outside a render pass, `image` is in `read_layout` and holds the
        // copied part, and `buffer` has room for `size` bytes.
        unsafe { dev.cmd_copy_image_to_buffer(cb, image, read_layout, buffer.buffer, &[copy]) };
        if read_layout == vk::ImageLayout::GENERAL {
            // No change of layout makes the next write wait for this read.
            barrier(read_layout);
        }
        // SAFETY: `cb` records outside a render pass and `buffer` is live.
        unsafe {
            dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &[make_readback_host_barrier(buffer.buffer, size)],
                &[],
            );
        }
        if let Some(entry) = self.resident_surfaces.get_mut(&key) {
            entry.current_layout = read_layout;
        }
        let sent = self.submit_pending_batch_async_inner(EagerSkip::None, SubmitCause::SurfRb);
        let fence = match sent {
            Ok(Some(fence)) => fence,
            Ok(None) | Err(_) => {
                // The batch may still be submitted, and it writes to the buffer.
                self.pending_transient.owned_buffers.push(buffer);
                sent?;
                return Ok(None);
            }
        };
        let id = self.present_copies.next_id;
        self.present_copies.next_id = id.wrapping_add(1);
        self.present_copies.lent.push(Lent { id, buffer, fence });
        Ok(Some(PresentCopy {
            device: dev,
            timeline,
            fence,
            bytes,
            len,
            picture: Picture {
                width: out_w,
                height: out_h,
                flip_v,
                opaque,
                format,
            },
            id,
            desk: Arc::clone(&self.present_copies.desk),
        }))
    }
}

#[cfg(test)]
mod tests {
    use ash::vk::Format;

    use super::{Picture, is_readable, row_to_rgba8};

    fn picture(format: Format, flip_v: bool, opaque: bool) -> Picture {
        Picture {
            width: 2,
            height: 2,
            flip_v,
            opaque,
            format,
        }
    }

    #[test]
    fn rows_come_upside_down_only_when_asked() {
        let src: Vec<u8> = (0..16).collect();
        let mut out = Vec::new();
        picture(Format::R8G8B8A8_UNORM, false, false).append_rgba8(&src, &mut out);
        assert_eq!(out, src);
        out.clear();
        picture(Format::R8G8B8A8_UNORM, true, false).append_rgba8(&src, &mut out);
        assert_eq!(out, [&src[8..], &src[..8]].concat());
    }

    #[test]
    fn each_format_becomes_rgba8() {
        let read = |format, opaque, px: [u8; 4]| {
            let mut px = px;
            row_to_rgba8(&mut px, format, opaque);
            px
        };
        assert_eq!(read(Format::R8G8B8A8_SRGB, false, [1, 2, 3, 4]), [1, 2, 3, 4]);
        assert_eq!(read(Format::R8G8B8A8_UNORM, true, [1, 2, 3, 4]), [1, 2, 3, 255]);
        assert_eq!(read(Format::B8G8R8A8_UNORM, false, [1, 2, 3, 4]), [3, 2, 1, 4]);
        assert_eq!(read(Format::B8G8R8A8_SRGB, true, [1, 2, 3, 4]), [3, 2, 1, 255]);
        let packed = (0b10_u32 << 30 | 1023 << 20 | 512 << 10).to_le_bytes();
        let a2 = Format::A2B10G10R10_UNORM_PACK32;
        assert_eq!(read(a2, false, packed), [0, 128, 255, 170]);
        assert_eq!(read(a2, true, packed), [0, 128, 255, 255]);
        assert!(is_readable(a2) && !is_readable(Format::R5G6B5_UNORM_PACK16));
    }
}
