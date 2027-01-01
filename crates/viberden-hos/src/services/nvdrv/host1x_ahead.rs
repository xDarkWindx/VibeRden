//! The movie engines of the Switch 1 beside the guest (`video_decode=ahead`).
//!
//! `NVDEC` and `VIC` are units of their own on the console: a submit queues its commands and
//! returns, and its fences are reached once the picture is there. The reference path executes them
//! within the call instead, so the guest core stands still for the whole picture. Here one thread
//! executes the submits of every channel, in the order in which the guest made them.
//!
//! Locks: none during a wait for a syncpoint or for the GPU, the engine for each method, `nvdrv`
//! for the fences. The thread never takes the lock of the kernel.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, channel, sync_channel};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;

use viberden_frame_trace::{Kind, labelled, span};
use viberden_video_core::host1x::{Host1xMemory, Host1xVideoEngine, Host1xVideoError};

use super::{
    MultimediaDeviceKind, NvDrvState, SyncpointNotify, drain_gpu_backend, execute_host1x_ops,
    resume_parked_gpu_channels, translate_iova,
};
use crate::services::graphics_supervisor::VideoFrameSink;

/// A guest that hands in more submits than this without waiting for one waits for all of them.
const MAX_QUEUED: usize = 64;

/// One submit, checked and with its fences handed out.
#[derive(Debug)]
pub(super) struct Host1xJob {
    pub(super) fd: i32,
    pub(super) kind: MultimediaDeviceKind,
    /// The syncpoint of the channel, which goes with it.
    pub(super) channel_syncpoint: u32,
    /// The method that the channel had selected before.
    pub(super) method0: u32,
    pub(super) ops: Vec<(u32, u32, u32)>,
    pub(super) iova_map: BTreeMap<u32, (u32, u64)>,
    /// Syncpoints with the values that the guest waits for.
    pub(super) fences: Vec<(u32, u32)>,
}

enum Message {
    Run(Box<Host1xJob>),
    /// The guest closed this channel.
    Close(i32, MultimediaDeviceKind),
    /// Answers once everything before it is done.
    Finish(SyncSender<()>),
}

/// Takes submits for the thread.
#[derive(Debug, Clone)]
pub(super) struct Host1xQueue {
    messages: Sender<Message>,
    queued: Arc<AtomicUsize>,
    notify: Arc<SyncpointNotify>,
}

impl Host1xQueue {
    /// Waits until there is room for a submit. Without any lock.
    pub(super) fn wait_for_room(&self) {
        if self.queued.load(Ordering::Acquire) >= MAX_QUEUED {
            self.finish();
        }
    }

    /// Waits until everything that the guest submitted is done. Without any lock.
    pub(super) fn finish(&self) {
        let (reply, done) = sync_channel(1);
        if self.messages.send(Message::Finish(reply)).is_ok() {
            let _ = done.recv();
        }
    }

    /// `false` if the thread is gone, and then nothing was queued.
    pub(super) fn push(&self, job: Host1xJob) -> bool {
        self.queued.fetch_add(1, Ordering::AcqRel);
        self.notify.begin_in_flight();
        let is_queued = self.messages.send(Message::Run(Box::new(job))).is_ok();
        if !is_queued {
            self.notify.end_in_flight();
            self.queued.fetch_sub(1, Ordering::AcqRel);
        }
        is_queued
    }

    pub(super) fn close(&self, fd: i32, kind: MultimediaDeviceKind) {
        let _ = self.messages.send(Message::Close(fd, kind));
    }
}

/// The thread and its queue. Dropping it waits for the submit that is executed, which needs the
/// lock of `nvdrv`.
#[derive(Debug)]
pub struct Host1xAhead {
    /// Present until it is dropped.
    queue: Option<Host1xQueue>,
    thread: Option<JoinHandle<()>>,
}

impl Host1xAhead {
    /// `None` if the host gives no thread.
    pub(super) fn start(
        nvdrv: Weak<Mutex<NvDrvState>>,
        engine: Arc<Mutex<Host1xVideoEngine>>,
        memory: Arc<dyn VideoFrameSink>,
        notify: Arc<SyncpointNotify>,
    ) -> Option<Self> {
        let (messages, inbox) = channel();
        let queue = Host1xQueue {
            messages,
            queued: Arc::default(),
            notify: Arc::clone(&notify),
        };
        let worker = Worker {
            nvdrv,
            engine,
            memory,
            notify,
            queued: Arc::clone(&queue.queued),
        };
        let thread = std::thread::Builder::new()
            .name("viberden-video-host1x".to_owned())
            .spawn(move || worker.work(&inbox))
            .ok()?;
        Some(Self {
            queue: Some(queue),
            thread: Some(thread),
        })
    }

    pub(super) const fn queue(&self) -> Option<&Host1xQueue> {
        self.queue.as_ref()
    }
}

impl Drop for Host1xAhead {
    fn drop(&mut self) {
        self.queue = None;
        if let Some(thread) = self.thread.take()
            // The thread may be the last to hold the driver, and then ends by itself.
            && thread.thread().id() != std::thread::current().id()
        {
            let _ = thread.join();
        }
    }
}

struct Worker {
    nvdrv: Weak<Mutex<NvDrvState>>,
    engine: Arc<Mutex<Host1xVideoEngine>>,
    memory: Arc<dyn VideoFrameSink>,
    notify: Arc<SyncpointNotify>,
    queued: Arc<AtomicUsize>,
}

impl Worker {
    fn work(&self, inbox: &Receiver<Message>) {
        loop {
            let message = {
                let _idle = span(Kind::Idle, 0);
                inbox.recv()
            };
            match message {
                Ok(Message::Run(job)) => {
                    self.run(&job);
                    self.queued.fetch_sub(1, Ordering::AcqRel);
                    self.notify.end_in_flight();
                    self.notify.bump_and_notify();
                }
                Ok(Message::Close(fd, kind)) => {
                    if let Ok(mut engine) = self.engine.lock() {
                        if kind.is_nvdec() {
                            engine.close_nvdec(fd);
                        } else {
                            engine.close_vic(fd);
                        }
                    }
                }
                Ok(Message::Finish(reply)) => {
                    let _ = reply.send(());
                }
                Err(_) => return,
            }
        }
    }

    fn run(&self, job: &Host1xJob) {
        let Some(nvdrv) = self.nvdrv.upgrade() else {
            return;
        };
        // The guest gives the memory of a closed channel to others.
        let is_open = (nvdrv.lock()).is_ok_and(|nvdrv| nvdrv.open_fds.contains_key(&job.fd));
        let outcome = (is_open && !self.notify.is_closing()).then(|| {
            let _at_work = self.notify.gpu_at_work();
            let _span = labelled(
                Kind::Op,
                if job.kind.is_nvdec() {
                    "VideoDecode"
                } else {
                    "VideoImage"
                },
            );
            if !job.kind.is_nvdec() {
                drain_gpu_backend(&nvdrv);
            }
            let mut memory = SinkMemory {
                sink: self.memory.as_ref(),
                iova_map: &job.iova_map,
            };
            execute_host1x_ops(
                &nvdrv,
                &self.engine,
                (job.fd, job.kind, job.method0),
                &job.ops,
                &mut memory,
            )
        });
        if let Ok(mut nvdrv) = nvdrv.lock() {
            nvdrv.finish_multimedia(job, outcome.as_ref());
        }
        // A channel of the GPU may be parked at the fence of this picture. One that cannot resume
        // says so at the next submit.
        let _ = resume_parked_gpu_channels(&nvdrv);
    }
}

/// Guest memory by the addresses of Host1x.
struct SinkMemory<'a> {
    sink: &'a dyn VideoFrameSink,
    iova_map: &'a BTreeMap<u32, (u32, u64)>,
}

impl Host1xMemory for SinkMemory<'_> {
    fn read_bytes(&self, mut iova: u64, mut dst: &mut [u8]) -> Result<(), Host1xVideoError> {
        while !dst.is_empty() {
            let (address, len) = translate_iova(self.iova_map, iova, dst.len())
                .ok_or(Host1xVideoError::MemoryAccess)?;
            let (piece, rest) = dst.split_at_mut(len);
            if !self.sink.read(address, piece) {
                return Err(Host1xVideoError::MemoryAccess);
            }
            iova = iova.saturating_add(u64::try_from(len).unwrap_or(u64::MAX));
            dst = rest;
        }
        Ok(())
    }

    fn write_bytes(&mut self, mut iova: u64, mut src: &[u8]) -> Result<(), Host1xVideoError> {
        while !src.is_empty() {
            let (address, len) = translate_iova(self.iova_map, iova, src.len())
                .ok_or(Host1xVideoError::MemoryAccess)?;
            let (piece, rest) = src.split_at(len);
            if !self.sink.write_frame(address, piece) {
                return Err(Host1xVideoError::MemoryAccess);
            }
            iova = iova.saturating_add(u64::try_from(len).unwrap_or(u64::MAX));
            src = rest;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use viberden_types::GuestVAddr;
    use viberden_video_core::backend::{BackendError, Picture, StreamDecoder, VideoBackend};
    use viberden_video_core::codec::Codec;
    use viberden_video_core::host1x::nvdec::{codec_id, reg};

    use super::super::{
        CONTROL_METHOD_INC_SYNCPT, CONTROL_METHOD_LOAD_SYNCPT_PAYLOAD_32,
        CONTROL_METHOD_WAIT_SYNCPT, CONTROL_METHOD_WAIT_SYNCPT_32, HOST1X_CLASS_CONTROL,
        HOST1X_CLASS_NVDEC, Ioctl, NvDrvService, NvGpuChannelBackend, NvResult, OpenDevice,
        OwnedNvGpuAsView, PendingMultimediaSubmit, PublishedSyncpoints, SyncpointTable,
        THI_METHOD_INC_SYNCPT, THI_METHOD_SET_METHOD0, THI_METHOD_SET_METHOD1, get_u32_le,
        put_u32_le, put_u64_le,
    };
    use super::*;
    use crate::ipc::ServiceHandler;
    use crate::services::test_harness::MockGuestMem;

    const MEMORY: u64 = 0x8000_0000;
    const MEMORY_BYTES: u32 = 0x4000;
    const BITSTREAM: u32 = 0x1000;
    const SLICE: [u8; 5] = [0x00, 0x00, 0x01, 0x65, 0xAA];
    const FENCE_OFF: usize = 4;

    /// A channel and the value of the watched syncpoint.
    type Resumed = (i32, Option<u32>);

    /// The GPU on a thread of its own, with nothing to do. Notes which channels it is told to
    /// resume, and the value of the syncpoint by then.
    #[derive(Default)]
    struct IdleGpu {
        watched: Option<(Arc<PublishedSyncpoints>, u32)>,
        resumed: Arc<Mutex<Vec<Resumed>>>,
        /// How often somebody waited for it.
        drained: Arc<AtomicUsize>,
    }

    impl NvGpuChannelBackend for IdleGpu {
        fn is_async(&self) -> bool {
            true
        }

        fn drain_pending(&mut self) {
            self.drained.fetch_add(1, Ordering::Relaxed);
        }

        fn kick_resume_parked(&mut self, channels: Vec<(i32, OwnedNvGpuAsView, u64)>) -> bool {
            let value = (self.watched.as_ref()).and_then(|(values, id)| values.read(*id));
            let mut resumed = self.resumed.lock().unwrap();
            resumed.extend(channels.iter().map(|channel| (channel.0, value)));
            false
        }

        fn submit_gpfifo(
            &mut self,
            _: i32,
            _: &[u64],
            _: &OwnedNvGpuAsView,
            _: &mut SyncpointTable,
            _: u64,
        ) -> NvResult {
            NvResult::Success
        }
    }

    /// Decodes a packet each time the test lets it.
    #[derive(Debug)]
    struct Decoders {
        go: Mutex<Receiver<()>>,
        packets: Mutex<Vec<Vec<u8>>>,
    }

    #[derive(Debug)]
    struct Backend(Arc<Decoders>);

    impl VideoBackend for Backend {
        fn name(&self) -> String {
            "test".to_owned()
        }

        fn open(&self, _: Codec, _: &[u8]) -> Result<Box<dyn StreamDecoder>, BackendError> {
            Ok(Box::new(Decoder(Arc::clone(&self.0))))
        }
    }

    #[derive(Debug)]
    struct Decoder(Arc<Decoders>);

    impl StreamDecoder for Decoder {
        fn decode(
            &mut self,
            packet: &[u8],
            _: u64,
            _: &mut Vec<Picture>,
        ) -> Result<(), BackendError> {
            self.0.go.lock().unwrap().recv().unwrap();
            self.0.packets.lock().unwrap().push(packet.to_vec());
            Ok(())
        }

        fn drain(&mut self, _: &mut Vec<Picture>) -> Result<(), BackendError> {
            Ok(())
        }

        fn flush(&mut self) {}
    }

    #[derive(Debug)]
    struct Memory(Mutex<Vec<u8>>);

    impl Memory {
        fn range(address: GuestVAddr, len: usize) -> Option<std::ops::Range<usize>> {
            let start = usize::try_from(address.get().checked_sub(MEMORY)?).ok()?;
            Some(start..start.checked_add(len)?)
        }
    }

    impl VideoFrameSink for Memory {
        fn write_frame(&self, address: GuestVAddr, bytes: &[u8]) -> bool {
            let mut memory = self.0.lock().unwrap();
            Self::range(address, bytes.len())
                .and_then(|range| memory.get_mut(range))
                .map(|there| there.copy_from_slice(bytes))
                .is_some()
        }

        fn read(&self, address: GuestVAddr, bytes: &mut [u8]) -> bool {
            let memory = self.0.lock().unwrap();
            Self::range(address, bytes.len())
                .and_then(|range| memory.get(range))
                .map(|there| bytes.copy_from_slice(there))
                .is_some()
        }
    }

    /// A game with one open decoder and one buffer, which holds a picture of 64x16.
    struct Game {
        state: Arc<Mutex<NvDrvState>>,
        memory: Arc<Memory>,
        decoders: Arc<Decoders>,
        go: Sender<()>,
        fd: i32,
        syncpoint: u32,
        iova: u32,
    }

    impl Game {
        fn new(has_gpu_thread: bool) -> Self {
            let mut bytes = vec![0; MEMORY_BYTES as usize];
            let mut put = |at: usize, value: &[u8]| {
                bytes[at..at.saturating_add(value.len())].copy_from_slice(value);
            };
            put(0x48, &u32::try_from(SLICE.len()).unwrap().to_le_bytes());
            put(0x60, &1_u32.to_le_bytes()); // frame_mbs_only_flag
            put(0x64, &4_u32.to_le_bytes()); // pic_width_in_mbs
            put(0x68, &1_u32.to_le_bytes()); // frame_height_in_mbs
            put(0xB0, &(1_u64 << 12).to_le_bytes()); // chroma_format_idc
            put(BITSTREAM as usize, &SLICE);
            let memory = Arc::new(Memory(Mutex::new(bytes)));

            let (go, allowed) = channel();
            let decoders = Arc::new(Decoders {
                go: Mutex::new(allowed),
                packets: Mutex::default(),
            });
            let state = Arc::new(Mutex::new(NvDrvState::new()));
            let mut nv = state.lock().unwrap();
            nv.set_video_backend(Arc::new(Backend(Arc::clone(&decoders))));
            nv.set_video_frame_sink(Arc::clone(&memory) as Arc<dyn VideoFrameSink>);
            if has_gpu_thread {
                nv.attach_gpu_backend(Box::new(IdleGpu::default()));
            }
            let nvmap = nv.open_device("/dev/nvmap").unwrap();
            let fd = nv.open_device("/dev/nvhost-nvdec").unwrap();
            let mut call = |fd: i32, request: u32, input: &[u8]| {
                let mut out = vec![0; input.len()];
                let ioctl = Ioctl::decode(
                    request | (3 << 30) | (u32::try_from(input.len()).unwrap() << 16),
                );
                let result = nv.dispatch_ioctl1(&state, fd, ioctl, input, &mut out, 0);
                assert_eq!(result.0, NvResult::Success);
                out
            };
            let mut create = [0; 8];
            put_u32_le(&mut create, 0, MEMORY_BYTES);
            let handle = get_u32_le(&call(nvmap, 0x0101, &create), 4);
            let mut alloc = [0; 32];
            put_u32_le(&mut alloc, 0, handle);
            put_u32_le(&mut alloc, 4, 1);
            put_u32_le(&mut alloc, 12, 0x1000);
            put_u64_le(&mut alloc, 24, MEMORY);
            call(nvmap, 0x0104, &alloc);
            let mut map = [0; 20];
            put_u32_le(&mut map, 0, 1);
            put_u32_le(&mut map, 12, handle);
            let iova = get_u32_le(&call(fd, 0x0009, &map), 16);
            let syncpoint = get_u32_le(&call(fd, 0x0002, &[0; 8]), 4);
            drop(nv);
            Self {
                state,
                memory,
                decoders,
                go,
                fd,
                syncpoint,
                iova,
            }
        }

        fn methods(&self, picture: u32) -> [(u32, u32); 4] {
            let bitstream = self.iova.saturating_add(BITSTREAM);
            [
                (reg::SET_APPLICATION_ID, codec_id::H264),
                (reg::PICTURE_INFO_OFFSET, picture >> 8),
                (reg::FRAME_BITSTREAM_OFFSET, bitstream >> 8),
                (reg::EXECUTE, 0),
            ]
        }

        /// Another syncpoint than that of the channel.
        fn other_syncpoint(&self) -> u32 {
            let mut nv = self.state.lock().unwrap();
            nv.syncpoints_mut().allocate_syncpoint().unwrap()
        }

        /// Commands that decode a picture described at `picture` and count the syncpoint up once.
        fn decode_at(&self, picture: u32) -> Vec<u32> {
            let mut words = vec![command(0, 0, HOST1X_CLASS_NVDEC << 6)];
            for (method, arg) in self.methods(picture) {
                words.extend([command(1, THI_METHOD_SET_METHOD0, 2), method, arg]);
            }
            words.push(command(4, THI_METHOD_INC_SYNCPT, self.syncpoint));
            words
        }

        /// Submits `words`, which raise each of `syncpoints` by two, and returns the first fence.
        fn submit(&self, words: &[u32], syncpoints: &[u32]) -> u32 {
            let submit = PendingMultimediaSubmit {
                fd: self.fd,
                cmd_bufs: Vec::new(),
                inline_words: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
                syncpt_incrs: syncpoints.iter().map(|&id| (id, 2)).collect(),
                fence_off: FENCE_OFF,
                out_template: vec![0xFF; 16],
                ioctl_is_out: true,
                is_domain: false,
                nvdrv_state: Arc::clone(&self.state),
            };
            let (result, out) = submit.execute(&mut MockGuestMem::new());
            assert_eq!(result, NvResult::Success);
            assert_eq!(out[..FENCE_OFF], [0xFF; FENCE_OFF]);
            get_u32_le(&out, FENCE_OFF)
        }

        fn decode(&self) -> u32 {
            self.submit(&self.decode_at(self.iova), &[self.syncpoint])
        }

        fn reached(&self, syncpoint: u32) -> u32 {
            let nv = self.state.lock().unwrap();
            nv.syncpoints().slot(syncpoint).unwrap().min_val
        }

        fn queue(&self) -> Host1xQueue {
            let nv = self.state.lock().unwrap();
            nv.host1x_ahead.as_ref().unwrap().queue().unwrap().clone()
        }

        fn packets(&self) -> usize {
            self.decoders.packets.lock().unwrap().len()
        }
    }

    /// A command of Host1x: `0` selects a class, `1` writes the words that follow, `4` the value.
    const fn command(mode: u32, offset: u32, value: u32) -> u32 {
        (mode << 28) | (offset << 16) | value
    }

    #[track_caller]
    fn wait_until(what: impl Fn() -> bool) {
        let start = Instant::now();
        while !what() {
            assert!(start.elapsed() < Duration::from_secs(20), "it never came");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_submit_returns_before_its_picture_is_decoded() {
        let game = Game::new(true);
        let notify = game.state.lock().unwrap().syncpoint_notify();
        let fence = game.decode();
        assert_eq!(fence, 2);
        assert_eq!(game.reached(game.syncpoint), 0, "the decoder has not run");
        assert!(notify.has_in_flight());

        let seen = notify.generation();
        game.go.send(()).unwrap();
        game.queue().finish();
        assert_eq!(game.reached(game.syncpoint), fence);
        assert!(!notify.has_in_flight());
        assert_ne!(notify.generation(), seen, "whoever waits is told");
        assert!(game.decoders.packets.lock().unwrap()[0].ends_with(&SLICE));
        let nv = game.state.lock().unwrap();
        assert_eq!((nv.nvdec_submits(), nv.nvdec_errors()), (1, 0));
    }

    #[test]
    fn an_image_is_composed_after_what_the_gpu_draws() {
        let mut game = Game::new(true);
        let gpu = IdleGpu::default();
        let drained = Arc::clone(&gpu.drained);
        let compositor = {
            let mut nv = game.state.lock().unwrap();
            nv.attach_gpu_backend(Box::new(gpu));
            nv.open_device("/dev/nvhost-vic").unwrap()
        };
        game.submit(&[], &[]);
        game.queue().finish();
        assert_eq!(
            drained.load(Ordering::Relaxed),
            0,
            "a decoder reads no image"
        );
        game.fd = compositor;
        game.submit(&[], &[]);
        game.queue().finish();
        assert_eq!(drained.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_channel_of_the_gpu_that_waits_for_the_picture_goes_on() {
        let game = Game::new(true);
        let gpu = IdleGpu::default();
        let resumed = Arc::clone(&gpu.resumed);
        let parked = {
            let mut nv = game.state.lock().unwrap();
            let watched = Some((nv.published_syncpoints(), game.syncpoint));
            nv.attach_gpu_backend(Box::new(IdleGpu { watched, ..gpu }));
            nv.open_device("/dev/nvhost-gpu").unwrap();
            let fd = nv.open_device("/dev/nvhost-gpu").unwrap();
            let Some(OpenDevice::HostGpu(channel)) = nv.open_fds.get_mut(&fd) else {
                panic!("no channel");
            };
            channel.owed_fences.push_back(1);
            fd
        };
        let fence = game.decode();
        assert!(resumed.lock().unwrap().is_empty());
        game.go.send(()).unwrap();
        game.queue().finish();
        assert_eq!(*resumed.lock().unwrap(), [(parked, Some(fence))]);
    }

    #[test]
    fn without_a_thread_for_the_gpu_a_submit_decodes_within_the_call() {
        let game = Game::new(false);
        let submit = |words: &[u32]| {
            PendingMultimediaSubmit {
                fd: game.fd,
                cmd_bufs: Vec::new(),
                inline_words: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
                syncpt_incrs: vec![(game.syncpoint, 2)],
                fence_off: 0,
                out_template: vec![0; 4],
                ioctl_is_out: true,
                is_domain: false,
                nvdrv_state: Arc::clone(&game.state),
            }
            .execute(&mut MockGuestMem::new())
            .0
        };
        assert_eq!(submit(&game.decode_at(0x100)), NvResult::NotSupported);
        assert_eq!(game.reached(game.syncpoint), 0);
        let words = game.decode_at(game.iova);
        assert_eq!(submit(&words[..1]), NvResult::Success);
        assert_eq!(game.reached(game.syncpoint), 2);
        let nv = game.state.lock().unwrap();
        assert!(nv.host1x_ahead.is_none());
        assert_eq!((nv.nvdec_submits(), nv.nvdec_errors()), (1, 1));
    }

    #[test]
    fn each_submit_reaches_its_own_fence() {
        let game = Game::new(true);
        assert_eq!([game.decode(), game.decode()], [2, 4]);
        game.go.send(()).unwrap();
        wait_until(|| game.reached(game.syncpoint) != 0);
        assert_eq!(game.reached(game.syncpoint), 2, "not that of the other");
        game.go.send(()).unwrap();
        game.queue().finish();
        assert_eq!(game.reached(game.syncpoint), 4);
        assert_eq!(game.packets(), 2);
    }

    #[test]
    fn a_method_stays_selected_for_the_next_submit() {
        let game = Game::new(true);
        game.go.send(()).unwrap();
        let class = command(0, 0, HOST1X_CLASS_NVDEC << 6);
        for (method, arg) in game.methods(game.iova) {
            game.submit(&[class, command(4, THI_METHOD_SET_METHOD0, method)], &[]);
            game.submit(&[class, command(1, THI_METHOD_SET_METHOD1, 1), arg], &[]);
        }
        game.queue().finish();
        assert!(game.decoders.packets.lock().unwrap()[0].ends_with(&SLICE));
    }

    #[test]
    fn a_submit_counts_up_the_syncpoints_that_it_names() {
        let game = Game::new(true);
        let other = game.other_syncpoint();
        // The bits above the syncpoint say when to count.
        let when_done = 0x100 | other;
        for (class, method, value) in [
            (HOST1X_CLASS_CONTROL, CONTROL_METHOD_INC_SYNCPT, 1),
            (HOST1X_CLASS_NVDEC, THI_METHOD_INC_SYNCPT, 2),
        ] {
            let words = [command(0, 0, class << 6), command(4, method, when_done)];
            game.submit(&words, &[]);
            game.queue().finish();
            assert_eq!(game.reached(other), value);
        }
    }

    #[test]
    fn a_submit_waits_for_the_syncpoint_that_it_names() {
        let class = command(0, 0, HOST1X_CLASS_CONTROL << 6);
        let short = |id: u32, value: u32| {
            let wait = command(1, CONTROL_METHOD_WAIT_SYNCPT, 1);
            vec![class, wait, (id << 24) | value]
        };
        let long = |id: u32, value: u32| {
            let load = command(4, CONTROL_METHOD_LOAD_SYNCPT_PAYLOAD_32, value);
            vec![class, load, command(4, CONTROL_METHOD_WAIT_SYNCPT_32, id)]
        };
        let waits: [&dyn Fn(u32, u32) -> Vec<u32>; 2] = [&short, &long];
        for wait in waits {
            let game = Game::new(true);
            let other = game.other_syncpoint();
            // A wait gives up after 200 ms, so a slow machine gets more than one try.
            let went_on_in_time = (0..10).any(|_| {
                let before = game.packets();
                let mut words = wait(other, game.reached(other).saturating_add(3));
                words.extend(game.decode_at(game.iova));
                game.go.send(()).unwrap();
                let start = Instant::now();
                game.submit(&words, &[]);
                std::thread::sleep(Duration::from_millis(20));
                let waited = game.packets() == before;
                {
                    let mut nv = game.state.lock().unwrap();
                    nv.syncpoints_mut().complete(other, 3);
                    nv.syncpoint_notify().bump_and_notify();
                }
                game.queue().finish();
                waited && start.elapsed() < Duration::from_millis(150)
            });
            assert!(went_on_in_time);
        }
    }

    #[test]
    fn a_submit_that_fails_reaches_its_fence_and_is_counted() {
        let game = Game::new(true);
        let fence = game.submit(&game.decode_at(0x100), &[game.syncpoint]);
        game.queue().finish();
        assert_eq!(game.reached(game.syncpoint), fence);
        let nv = game.state.lock().unwrap();
        assert_eq!((nv.nvdec_submits(), nv.nvdec_errors()), (1, 1));
    }

    #[test]
    fn a_closed_channel_takes_its_submits_and_its_syncpoint_along() {
        let game = Game::new(true);
        let other = game.other_syncpoint();
        let words = game.decode_at(game.iova);
        for _ in 0..2 {
            game.submit(&words, &[game.syncpoint, other]);
        }
        // The first is being decoded, the second waits.
        wait_until(|| Arc::strong_count(&game.decoders) > 2);
        let reused = {
            let mut nv = game.state.lock().unwrap();
            assert_eq!(nv.close_fd(game.fd).0, NvResult::Success);
            nv.syncpoints_mut().allocate_syncpoint().unwrap()
        };
        assert_eq!(reused, game.syncpoint);
        game.go.send(()).unwrap();
        game.queue().finish();
        assert_eq!(game.packets(), 1);
        assert_eq!(game.reached(reused), 0, "it has another owner");
        assert_eq!(game.reached(other), 4, "somebody else may wait for it");
        assert_eq!(Arc::strong_count(&game.decoders), 2, "the decoder is gone");
    }

    #[test]
    fn a_game_that_never_waits_is_held_back() {
        let game = Game::new(true);
        game.decode();
        for _ in 1..MAX_QUEUED {
            game.submit(&[], &[game.syncpoint]);
        }
        std::thread::scope(|scope| {
            let next = scope.spawn(|| game.submit(&[], &[game.syncpoint]));
            std::thread::sleep(Duration::from_millis(50));
            assert!(!next.is_finished());
            game.go.send(()).unwrap();
            assert!(next.join().is_ok());
        });
    }

    #[test]
    fn nothing_is_left_to_decode_while_the_session_stands_still() {
        let game = Game::new(true);
        let fence = game.decode();
        let service = NvDrvService::new("nvdrv", Arc::clone(&game.state));
        service.stand_still(false);
        assert_eq!(game.reached(game.syncpoint), 0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                game.go.send(()).unwrap();
            });
            service.stand_still(true);
            assert_eq!(game.reached(game.syncpoint), fence);
        });
    }

    #[test]
    fn a_session_that_ends_decodes_nothing_more() {
        let game = Game::new(true);
        game.decode();
        game.decode();
        wait_until(|| Arc::strong_count(&game.decoders) > 2);
        let mut nv = game.state.lock().unwrap();
        nv.syncpoint_notify().close();
        let ahead = nv.take_host1x_ahead();
        drop(nv);
        game.go.send(()).unwrap();
        drop(ahead);
        assert_eq!(game.packets(), 1);
        assert_eq!(game.reached(game.syncpoint), 4);
    }

    #[test]
    fn the_thread_may_be_the_last_to_hold_the_driver() {
        let game = Game::new(true);
        game.decode();
        wait_until(|| Arc::strong_count(&game.decoders) > 2);
        let Game {
            state, memory, go, ..
        } = game;
        drop(state);
        go.send(()).unwrap();
        wait_until(|| Arc::strong_count(&memory) == 1);
    }

    #[test]
    fn an_access_across_two_buffers_goes_to_both() {
        let sink = Memory(Mutex::new((0..32).collect()));
        // The second buffer comes first in guest memory.
        let iova_map = BTreeMap::from([(0x1000, (4, MEMORY + 16)), (0x1004, (8, MEMORY))]);
        let mut memory = SinkMemory {
            sink: &sink,
            iova_map: &iova_map,
        };
        let mut there = [0; 6];
        assert_eq!(memory.read_bytes(0x1002, &mut there), Ok(()));
        assert_eq!(there, [18, 19, 0, 1, 2, 3]);
        assert_eq!(memory.write_bytes(0x1003, &[0xAA, 0xBB, 0xCC]), Ok(()));
        let bytes = sink.0.lock().unwrap().clone();
        assert_eq!((bytes[19], bytes[0], bytes[1]), (0xAA, 0xBB, 0xCC));
        assert_eq!((bytes[18], bytes[2]), (18, 2));

        let none = Err(Host1xVideoError::MemoryAccess);
        assert_eq!(memory.read_bytes(0x100A, &mut there), none, "past the end");
        assert_eq!(memory.write_bytes(0x0FFF, &[0]), none, "before the start");
    }
}
