//! Video codec service: decode requests, their guest writeback and output fence waits.
//!
//! The reference path decodes within step 3 of the call. With a [`super::VideoFrameSink`] in
//! `nvdrv` the threads of [`super::video_ahead`] do, and step 3 only queues and answers.

use super::video_ahead::{AheadThreads, VideoCell};
use super::{
    Arc, BTreeMap, GuestVAddr, ImageLayout, IpcContext, IpcRequest, IpcResponse,
    KernelObjectHandle, Mutex, NativeImageRegistry, NvDrvState, OutObject, ResolvedHandle,
    ResultCode, ServiceCmdMeta, ServiceHandler, VIDEO_CODEC_COMMANDS, VideoContext, Weak,
    is_syncpoint_wait_satisfied, push_u32, push_u64, read_u32_le, read_u64_le, tipc_err_with_raw,
};
use crate::ipc::wire::{self, TipcResponseSpec};
use crate::svc::KernelState;
use viberden_memory_model::GuestMemoryAccess;
use viberden_types::WriterId;
use viberden_video_core::session::{
    Effects, Fence, ImageTarget, VideoConfig, VideoError, VideoInit, VideoSession,
};

const BAD: ResultCode = ResultCode::KERNEL_INVALID_COMBINATION;
const STATE: ResultCode = ResultCode::KERNEL_INVALID_STATE;
const SIZE: ResultCode = ResultCode::KERNEL_INVALID_SIZE;
const MISSING: ResultCode = ResultCode::KERNEL_NOT_FOUND;
fn result(e: VideoError) -> ResultCode {
    match e {
        VideoError::InvalidState => STATE,
        VideoError::InvalidSize => SIZE,
        VideoError::NotFound => MISSING,
        VideoError::NotImplemented => ResultCode::KERNEL_NOT_IMPLEMENTED,
        VideoError::InvalidArgument => ResultCode::KERNEL_INVALID_ARGUMENT,
        VideoError::OutOfResource => ResultCode::KERNEL_OUT_OF_RESOURCE,
        VideoError::Busy => ResultCode::from_raw(0x1C_266F),
        VideoError::NoOutput => ResultCode::from_raw(0x1C_286F),
    }
}
fn fence_bytes(f: Fence) -> Vec<u8> {
    let mut raw = Vec::with_capacity(32);
    push_u32(&mut raw, !f.syncpoint);
    push_u32(&mut raw, 0);
    push_u64(&mut raw, u64::from(f.value));
    raw.resize(32, 0);
    raw
}
/// Saved while it stands still ([`ServiceHandler::stand_still`]).
#[derive(Debug, viberden_state::SaveState)]
pub(crate) struct VideoCodec {
    images: Arc<Mutex<NativeImageRegistry>>,
    nv: Arc<Mutex<NvDrvState>>,
    encoder: bool,
    /// Before `session`: they end first.
    #[state(
        skip,
        reason = "threads of the host, which start again with the service"
    )]
    ahead: Option<AheadThreads>,
    session: Arc<VideoCell>,
    memory: Option<(KernelObjectHandle, u64)>,
    event: Option<KernelObjectHandle>,
    targets: BTreeMap<u32, (u32, u64, u64)>,
}
impl VideoCodec {
    /// Decodes beside the calls, where the host has room for that.
    fn work_ahead(&mut self) {
        let sink = self.nv.lock().ok().and_then(|nv| nv.video_frame_sink());
        self.ahead =
            sink.and_then(|sink| AheadThreads::start(&self.session, &self.nv, &self.images, &sink));
    }
    pub(super) fn new(c: &VideoContext) -> Self {
        Self {
            images: c.images.clone(),
            nv: c.nv.clone(),
            encoder: c.encoder,
            ahead: None,
            session: Arc::default(),
            memory: None,
            event: None,
            targets: BTreeMap::new(),
        }
    }
    fn finish(&mut self, ctx: &mut IpcContext<'_>) -> Result<(), ResultCode> {
        // Joined before the end of the session: a picture on its way still reaches its fence.
        self.ahead = None;
        let (effects, point) = self.session.lock().ok_or(STATE)?.finalize();
        if let Some(id) = point {
            let mut nv = self.nv.lock().map_err(|_| STATE)?;
            nv.syncpoints_mut()
                .increment_sync(id, effects.syncpoint_increments)
                .ok_or(STATE)?;
            nv.syncpoints_mut().free_syncpoint(id);
        }
        self.session = Arc::default();
        self.targets.clear();
        if let Some(ev) = self.event.take() {
            ctx.release_service_ref(ev)?;
        }
        if let Some((obj, _)) = self.memory.take() {
            ctx.release_service_ref(obj)?;
        }
        Ok(())
    }
    fn flush_or_stop(
        &self,
        ctx: &mut IpcContext<'_>,
        session: &mut VideoSession,
        stop: bool,
    ) -> Result<(), ResultCode> {
        if stop {
            let effects = session.stop().map_err(result)?;
            if let Some(id) = session.syncpoint() {
                self.nv
                    .lock()
                    .map_err(|_| STATE)?
                    .syncpoints_mut()
                    .increment_sync(id, effects.syncpoint_increments)
                    .ok_or(STATE)?;
            }
        } else {
            session.flush().map_err(result)?;
        }
        ctx.signal_event(self.event.ok_or(STATE)?)
    }
    #[expect(clippy::too_many_lines, reason = "one arm per IPC command")]
    fn request(
        &mut self,
        ctx: &mut IpcContext<'_>,
        req: &IpcRequest<'_>,
    ) -> Result<IpcResponse, ResultCode> {
        let raw = req.raw_in;
        let word = |offset| read_u32_le(raw, offset).ok_or(BAD);
        if self.encoder {
            return Err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        }
        if !matches!(req.cmd_id, 200 | 201) && !req.copy_handles.is_empty() {
            return Err(BAD);
        }
        if req.cmd_id == 115 && raw.is_empty() {
            self.finish(ctx)?;
            return Ok(IpcResponse::ok());
        }
        // These two drop what is queued, so they need the decoder back from its threads.
        if matches!(req.cmd_id, 8 | 207) && raw.is_empty() {
            let mut session = self.session.quiesce().ok_or(STATE)?;
            let done = self.flush_or_stop(ctx, &mut session, req.cmd_id == 207);
            self.session.resume(session);
            done?;
            return Ok(IpcResponse::ok());
        }
        let mut session = self.session.lock().ok_or(STATE)?;
        match req.cmd_id {
            200 | 201 if raw.len() == if req.cmd_id == 200 { 20 } else { 24 } => {
                let [ResolvedHandle::Object(obj)] = req.copy_handles else {
                    return Err(ResultCode::KERNEL_INVALID_HANDLE);
                };
                let size = ctx
                    .transfer_memory_info(*obj)
                    .ok_or(ResultCode::KERNEL_INVALID_HANDLE)?
                    .size
                    .get();
                let init = VideoInit {
                    memory_size: read_u64_le(raw, 0).ok_or(BAD)?,
                    codec: word(8)?,
                };
                ctx.acquire_service_ref(*obj)?;
                if let Err(e) = session.initialize(init, size) {
                    ctx.release_service_ref(*obj)?;
                    return Err(result(e));
                }
                self.memory = Some((*obj, size));
            }
            101 if raw.len() == 32 && req.buffers_a.len() <= 1 => {
                let config = VideoConfig {
                    width: word(0)?,
                    height: word(4)?,
                    frame_rate: word(8)?,
                    input_capacity: word(12)?,
                };
                if !(1..=65535).contains(&config.width)
                    || !(1..=65535).contains(&config.height)
                    || !(1..=60).contains(&config.frame_rate)
                    || config.input_capacity == 0
                    || raw.get(16..).is_none_or(|b| b.iter().any(|&x| x != 0))
                {
                    return Err(BAD);
                }
                let backend = self.nv.lock().map_err(|_| STATE)?.video_backend.clone();
                let ev = ctx.create_owned_event(true)?;
                if let Err(failure) = session.configure(
                    config,
                    req.buffers_a.first().map_or(&[], Vec::as_slice),
                    backend.as_ref(),
                ) {
                    ctx.release_service_ref(ev)?;
                    return Err(result(failure.error));
                }
                self.event = Some(ev);
                drop(session);
                self.work_ahead();
                return Ok(IpcResponse::ok_raw(vec![0; 8]));
            }
            3 if raw.is_empty() => {
                let mut r = IpcResponse::ok();
                r.out_objects
                    .push(OutObject::CopyHandle(self.event.ok_or(STATE)?));
                return Ok(r);
            }
            311 if raw.len() == 16 && word(0)? != 0 && word(4)? | word(8)? | word(12)? == 0 => {
                let id = word(0)?;
                if !session.configured() {
                    return Err(STATE);
                }
                let img = self
                    .images
                    .lock()
                    .map_err(|_| STATE)?
                    .images
                    .iter()
                    .find(|i| i.id == id)
                    .cloned()
                    .ok_or(MISSING)?;
                let index = id
                    .checked_sub(img.video_pool_id.ok_or(MISSING)?)
                    .ok_or(SIZE)?;
                let layout = ImageLayout::from_preference(
                    &img.preference,
                    index.checked_add(1).ok_or(SIZE)?,
                )
                .ok_or(SIZE)?;
                let mut nv = self.nv.lock().map_err(|_| STATE)?;
                let mem = nv
                    .nvmap()
                    .get(img.memory_id)
                    .filter(|m| m.allocated)
                    .ok_or(MISSING)?;
                if layout.pool_bytes > mem.size {
                    return Err(SIZE);
                }
                let address = mem
                    .guest_va
                    .checked_add(layout.image_offset(index))
                    .ok_or(SIZE)?;
                if !ctx.is_range_mapped(GuestVAddr::new(address), img.size) {
                    return Err(ResultCode::KERNEL_INVALID_CURRENT_MEMORY);
                }
                let f = session
                    .register_image(id, ImageTarget { layout, address }, &mut || {
                        let id = nv.syncpoints_mut().allocate_syncpoint()?;
                        Some((id, nv.syncpoints().read_allocated(id)?))
                    })
                    .map_err(result)?;
                self.targets.insert(id, (img.memory_id, address, img.size));
                return Ok(IpcResponse::ok_raw(fence_bytes(f)));
            }
            212 if raw.len() == 32 && raw.get(4..).is_some_and(|r| r.iter().all(|&b| b == 0)) => {
                session.unregister_image(word(0)?).map_err(result)?;
                self.targets.remove(&word(0)?);
            }
            6 if raw.is_empty() => {
                session.start().map_err(result)?;
                self.session.work_arrived();
            }
            109 | 213 | 314 => {
                let action = match req.cmd_id {
                    109 if raw.len() == 12 && req.buffers_a.len() == 1 && word(8)? & 255 <= 1 => {
                        Action::Submit(
                            req.buffers_a.first().ok_or(BAD)?.clone(),
                            read_u64_le(raw, 0).ok_or(BAD)?,
                            word(8)? & 255 != 0,
                        )
                    }
                    213 if raw.is_empty() => Action::Output,
                    314 if raw.len() == 32 && word(4)? | word(24)? | word(28)? == 0 => {
                        let fence = if word(8)? | word(12)? | word(16)? | word(20)? == 0 {
                            None
                        } else {
                            if word(12)? != 0 || word(20)? != 0 {
                                return Err(ResultCode::KERNEL_NOT_IMPLEMENTED);
                            }
                            let syncpoint = !word(8)?;
                            self.nv
                                .lock()
                                .map_err(|_| STATE)?
                                .syncpoints()
                                .read_allocated(syncpoint)
                                .ok_or(MISSING)?;
                            Some(Fence {
                                syncpoint,
                                value: word(16)?,
                            })
                        };
                        Action::Release(word(0)?, fence)
                    }
                    _ => return Err(BAD),
                };
                let images = self.images.lock().map_err(|_| STATE)?;
                for (&id, &(memory, address, size)) in &self.targets {
                    if !images
                        .images
                        .iter()
                        .any(|i| i.id == id && i.memory_id == memory)
                        || !ctx.is_range_mapped(GuestVAddr::new(address), size)
                    {
                        return Err(MISSING);
                    }
                }
                ctx.pending_video = Some(PendingVideo {
                    session: Arc::downgrade(&self.session),
                    images: Arc::downgrade(&self.images),
                    targets: self.targets.clone(),
                    nv: self.nv.clone(),
                    event: self.event.ok_or(STATE)?,
                    size: self.memory.ok_or(STATE)?.1,
                    action: Arc::new(Mutex::new(Some(action))),
                });
            }
            _ => return Err(BAD),
        }
        Ok(IpcResponse::ok())
    }
}
impl ServiceHandler for VideoCodec {
    crate::ipc::saved_service!(VideoCodec);

    fn service_name(&self) -> &'static str {
        "appletOE"
    }
    fn interface_name(&self) -> &'static str {
        "am::IVideoCodec"
    }
    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        VIDEO_CODEC_COMMANDS
    }
    fn supports_tipc(&self) -> bool {
        true
    }
    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        if !VIDEO_CODEC_COMMANDS.iter().any(|m| m.cmd_id == req.cmd_id) {
            ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            return IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED);
        }
        self.request(ctx, req).unwrap_or_else(|rc| {
            if rc == ResultCode::KERNEL_NOT_IMPLEMENTED {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
            }
            tipc_err_with_raw(
                rc,
                vec![
                    0;
                    match req.cmd_id {
                        101 | 109 => 8,
                        311 | 314 => 32,
                        213 => 64,
                        _ => 0,
                    }
                ],
            )
        })
    }
    fn stand_still(&self, still: bool) {
        // A session that a panic left behind is refused when it is saved.
        if let Some(session) = self.session.quiesce()
            && !still
        {
            self.session.resume(session);
        }
    }
    fn state_loaded(&mut self) {
        // It is held since it was saved. A session that worked beside the calls does that again,
        // and one that did not begins with it, where this program works like that.
        let is_open = self.session.lock().is_some_and(|s| s.configured());
        if is_open {
            self.work_ahead();
        }
    }
    fn on_close(&mut self, ctx: &mut IpcContext<'_>) {
        // Best effort, like every other service's close: the session dies with the handle.
        let _ = self.finish(ctx);
    }
}
#[derive(Debug)]
enum Action {
    Submit(Vec<u8>, u64, bool),
    Output,
    Release(u32, Option<Fence>),
}
/// Step 3 owns guest memory. A cloned writeback must never decode a packet twice.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub(crate) struct PendingVideo {
    session: Weak<VideoCell>,
    images: Weak<Mutex<NativeImageRegistry>>,
    targets: BTreeMap<u32, (u32, u64, u64)>,
    nv: Arc<Mutex<NvDrvState>>,
    event: KernelObjectHandle,
    size: u64,
    #[state(skip, reason = "taken by the call, which is over")]
    action: Arc<Mutex<Option<Action>>>,
}
impl PendingVideo {
    pub(crate) fn execute(
        &self,
        kernel: &mut KernelState,
        mem: &mut dyn GuestMemoryAccess,
        max: usize,
        waits: &mut Vec<VideoWait>,
    ) -> Result<Vec<u8>, ResultCode> {
        let action = self.action.lock().map_err(|_| STATE)?.take().ok_or(STATE)?;
        let active = self.session.upgrade().ok_or(STATE)?;
        let mut session = active.lock().ok_or(STATE)?;
        let blocked = std::cell::Cell::new(None);
        let reached = |f: Fence| {
            let done = self.nv.lock().is_ok_and(|nv| {
                nv.syncpoints()
                    .read_allocated(f.syncpoint)
                    .is_some_and(|v| is_syncpoint_wait_satisfied(v, u64::from(f.value), false))
            });
            if !done {
                blocked.set(Some(f));
            }
            done
        };
        let mut effects = Effects::default();
        let (cmd, size, res) = match action {
            Action::Submit(data, pts, eos) => (
                109,
                8,
                session
                    .submit(&data, pts, eos, self.size, &reached, &mut effects)
                    .map(|n| n.to_le_bytes().to_vec()),
            ),
            Action::Output => (
                213,
                64,
                session
                    .take_output(&reached, &mut effects)
                    .map(|words| words.into_iter().flat_map(u32::to_le_bytes).collect()),
            ),
            Action::Release(id, fence) => (
                314,
                32,
                session
                    .release_image(id, fence, &reached, &mut effects)
                    .map(fence_bytes),
            ),
        };
        self.publish(&mut session, effects, kernel, mem)?;
        if session.works_ahead() {
            active.work_arrived();
            if !waits.iter().any(|w| self.is_same_decoder(w)) {
                waits.push(VideoWait {
                    video: self.clone(),
                    fence: None,
                });
            }
        } else if res.is_ok() {
            waits.retain(|w| !self.is_same_decoder(w));
            if session.has_pending_work()
                && let Some(fence) = blocked.get()
            {
                waits.push(VideoWait {
                    video: self.clone(),
                    fence: Some(fence),
                });
            }
        }
        let (rc, raw) = match res {
            Ok(raw) => (ResultCode::SUCCESS, raw),
            Err(e) => (result(e), vec![0; size]),
        };
        wire::build_tipc_response_with_type_and_max_bytes(
            wire::CommandType::Tipc(cmd),
            &TipcResponseSpec {
                result: rc,
                raw_out: &raw,
                copy_handles: &[],
                move_handles: &[],
            },
            max,
        )
        .map_err(|_| SIZE)
    }
}

/// One wait per decoder, cancelled by dropping its session on close/finalize.
#[derive(Debug, viberden_state::SaveState)]
pub(crate) struct VideoWait {
    video: PendingVideo,
    /// What the reference path waits for; `None` where the decoder works beside the calls.
    fence: Option<Fence>,
}
impl VideoWait {
    /// Does under the lock of the kernel what a decoder that works beside the calls left to it.
    /// Returns whether it left something.
    pub(crate) fn poll_ahead(&self, kernel: &mut KernelState) -> bool {
        if self.fence.is_some() {
            return false;
        }
        let Some(active) = self.video.session.upgrade() else {
            return false;
        };
        if !active.take_progress() {
            return false;
        }
        // An event that is gone belongs to a decoder that ends.
        if let Some(session) = active.lock() {
            let _ = self.video.tell_input_room(&session, kernel);
        }
        true
    }

    pub(crate) fn resume(
        &mut self,
        kernel: &mut KernelState,
        mem: &mut dyn GuestMemoryAccess,
    ) -> Result<bool, ResultCode> {
        let Some(active) = self.video.session.upgrade() else {
            return Ok(false);
        };
        let Some(fence) = self.fence else {
            self.poll_ahead(kernel);
            return Ok(true);
        };
        let mut session = active.lock().ok_or(STATE)?;
        if !session.has_pending_work() {
            return Ok(false);
        }
        let nv = self.video.nv.lock().map_err(|_| STATE)?;
        let reached = |f: Fence| {
            nv.syncpoints()
                .read_allocated(f.syncpoint)
                .is_some_and(|v| is_syncpoint_wait_satisfied(v, u64::from(f.value), false))
        };
        if !reached(fence) {
            return Ok(true);
        }
        // Snapshot the release counters, then drop nvdrv before invoking a decoder.
        let points = nv.syncpoints().clone();
        drop(nv);
        let Some(images) = self.video.images.upgrade() else {
            return Ok(false);
        };
        let reg = images.lock().map_err(|_| STATE)?;
        for (&id, &(memory, address, size)) in &self.video.targets {
            if !reg
                .images
                .iter()
                .any(|i| i.id == id && i.memory_id == memory)
                || kernel
                    .page_table()
                    .translate_va(GuestVAddr::new(address), viberden_types::ByteLen::new(size))
                    .is_err()
            {
                return Err(MISSING);
            }
        }
        drop(reg);
        let next = std::cell::Cell::new(None);
        let mut effects = Effects::default();
        session
            .resume_after_release(
                &|f| {
                    let done = points
                        .read_allocated(f.syncpoint)
                        .is_some_and(|v| is_syncpoint_wait_satisfied(v, u64::from(f.value), false));
                    if !done {
                        next.set(Some(f));
                    }
                    done
                },
                &mut effects,
            )
            .map_err(result)?;
        self.video.publish(&mut session, effects, kernel, mem)?;
        if let Some(fence) = next.get() {
            self.fence = Some(fence);
            Ok(true)
        } else {
            Ok(false)
        }
    }
}
impl PendingVideo {
    fn is_same_decoder(&self, wait: &VideoWait) -> bool {
        Weak::ptr_eq(&wait.video.session, &self.session)
    }

    /// The submission event says whether a packet would be accepted.
    fn tell_input_room(
        &self,
        session: &VideoSession,
        kernel: &mut KernelState,
    ) -> Result<(), ResultCode> {
        if session.has_input_room(self.size) {
            kernel.signal_event_object(self.event)
        } else {
            kernel.clear_event_object(self.event)
        }
    }

    fn publish(
        &self,
        session: &mut VideoSession,
        effects: Effects,
        kernel: &mut KernelState,
        mem: &mut dyn GuestMemoryAccess,
    ) -> Result<(), ResultCode> {
        for write in effects.writes {
            let res = mem.write_bytes(
                GuestVAddr::new(write.address),
                WriterId::HleService(0),
                &write.bytes,
            );
            session.recycle_output_buffer(write.bytes);
            res.map_err(|_| ResultCode::KERNEL_INVALID_ADDRESS)?;
        }
        if effects.syncpoint_increments != 0 {
            self.nv
                .lock()
                .map_err(|_| STATE)?
                .syncpoints_mut()
                .increment_sync(
                    session.syncpoint().ok_or(STATE)?,
                    effects.syncpoint_increments,
                )
                .ok_or(STATE)?;
        }
        self.tell_input_room(session, kernel)
    }
}
