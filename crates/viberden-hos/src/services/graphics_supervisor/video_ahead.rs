//! Video decoding beside the guest (`video_decode=ahead`).
//!
//! The decoder of the console is a unit of its own: `Submit` queues a packet and returns, and the
//! picture reaches its image, and the fence of that image, whenever it is ready. The reference path
//! decodes within the call instead, and the call has the lock of the kernel, so every guest thread
//! waits for every picture. Here one thread decodes and another turns pictures into the bytes of
//! an image and writes them to guest memory; neither ever takes the lock of the kernel. What needs
//! it (events) is left to [`VideoCell::take_progress`], which the router polls.
//!
//! Locks: kernel, then [`VideoCell`], then `nvdrv`. A job runs with none of them.

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use viberden_frame_trace::{Kind, labelled, span};
use viberden_types::GuestVAddr;
use viberden_video_core::convert::ConvertScratch;
use viberden_video_core::session::{Fence, FillStep, VideoError, VideoSession};

use super::{NativeImageRegistry, NvDrvState, is_syncpoint_wait_satisfied};
use crate::services::nvdrv::SyncpointNotify;

/// How long a wait for the guest's GPU sleeps before it looks at the session again (Stop and
/// Flush give up on the image).
const BLOCKED_LOOK: Duration = Duration::from_millis(2);

/// Guest memory for the threads here. The app implements it over its shared memory.
pub trait VideoFrameSink: Send + Sync + fmt::Debug {
    /// Writes the bytes of an image; `false` when the guest no longer maps all of it.
    fn write_frame(&self, address: GuestVAddr, bytes: &[u8]) -> bool;

    /// Reads what a decoder of the console fetches by itself; `false` when the guest does not map
    /// all of it.
    fn read(&self, address: GuestVAddr, bytes: &mut [u8]) -> bool;
}

/// A session with what its threads and the calls of the guest wait on.
#[derive(Debug, Default, viberden_state::SaveState)]
#[state(shared)]
pub(super) struct VideoCell {
    session: Mutex<VideoSession>,
    #[state(skip, reason = "threads of the host wait here")]
    changed: Condvar,
    #[state(skip, reason = "a service that ends is not saved")]
    closing: AtomicBool,
    /// The decoder did something that events or parked GPU channels wait for.
    progress: AtomicBool,
}

impl VideoCell {
    /// The session, `None` after a panic in a thread that had it.
    pub(super) fn lock(&self) -> Option<MutexGuard<'_, VideoSession>> {
        self.session.lock().ok()
    }

    /// The session with the decoder and every image back in it; nothing starts until
    /// [`Self::resume`]. Waits for one picture at most.
    pub(super) fn quiesce(&self) -> Option<MutexGuard<'_, VideoSession>> {
        let mut session = self.lock()?;
        session.hold(true);
        while session.has_jobs_out() {
            session = self.changed.wait(session).ok()?;
        }
        Some(session)
    }

    /// Ends [`Self::quiesce`].
    pub(super) fn resume(&self, mut session: MutexGuard<'_, VideoSession>) {
        session.hold(false);
        drop(session);
        self.work_arrived();
    }

    /// A call queued a packet or an image.
    pub(super) fn work_arrived(&self) {
        self.changed.notify_all();
    }

    /// Whether the decoder went on since the last look.
    pub(super) fn take_progress(&self) -> bool {
        self.progress.swap(false, Ordering::AcqRel)
    }

    fn made_progress(&self, notify: &SyncpointNotify) {
        self.progress.store(true, Ordering::Release);
        notify.bump_and_notify();
    }

    fn closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }
}

/// The threads of one decoder. Dropping it ends them.
#[derive(Debug)]
pub(super) struct AheadThreads {
    cell: Arc<VideoCell>,
    threads: Vec<JoinHandle<()>>,
}

impl AheadThreads {
    /// Starts decoding beside the calls, or `None` where the host has no thread to give; the
    /// session then stays on the reference path.
    pub(super) fn start(
        cell: &Arc<VideoCell>,
        nv: &Arc<Mutex<NvDrvState>>,
        images: &Arc<Mutex<NativeImageRegistry>>,
        sink: &Arc<dyn VideoFrameSink>,
    ) -> Option<Self> {
        let notify = nv.lock().ok()?.syncpoint_notify();
        let mut started = Self {
            cell: Arc::clone(cell),
            threads: Vec::with_capacity(2),
        };
        let decode = {
            let (cell, notify) = (Arc::clone(cell), Arc::clone(&notify));
            move || decode_loop(&cell, &notify)
        };
        let fill = {
            let (cell, nv) = (Arc::clone(cell), Arc::clone(nv));
            let (images, sink) = (Arc::clone(images), Arc::clone(sink));
            move || fill_loop(&cell, &nv, &images, sink.as_ref(), &notify)
        };
        let spawn = |name: &str, body: Box<dyn FnOnce() + Send>| {
            std::thread::Builder::new()
                .name(name.to_owned())
                .spawn(body)
                .ok()
        };
        started
            .threads
            .push(spawn("viberden-video-decode", Box::new(decode))?);
        started
            .threads
            .push(spawn("viberden-video-image", Box::new(fill))?);
        cell.lock()?.work_ahead();
        Some(started)
    }
}

impl Drop for AheadThreads {
    fn drop(&mut self) {
        {
            // With the session, so that no thread is between its look at the flag and its sleep.
            let _session = self.cell.session.lock();
            self.cell.closing.store(true, Ordering::Release);
            self.cell.changed.notify_all();
        }
        for thread in self.threads.drain(..) {
            // A thread that panicked poisoned the session, which the next call reports.
            let _ = thread.join();
        }
    }
}

/// Work of a decoder that is under way, which counts as work of the GPU: guest threads that all
/// wait for a picture are not in a deadlock.
struct InFlight<'a>(&'a SyncpointNotify);

impl<'a> InFlight<'a> {
    fn new(notify: &'a SyncpointNotify) -> Self {
        notify.begin_in_flight();
        Self(notify)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.end_in_flight();
    }
}

fn decode_loop(cell: &VideoCell, notify: &SyncpointNotify) {
    let Some(mut session) = cell.lock() else {
        return;
    };
    while !cell.closing() {
        let had_room = session.has_input_room_now();
        let Some(mut job) = session.begin_decode() else {
            let _idle = span(Kind::Idle, 0);
            let Ok(woken) = cell.changed.wait(session) else {
                return;
            };
            session = woken;
            continue;
        };
        let _in_flight = InFlight::new(notify);
        let has_room = session.has_input_room_now();
        drop(session);
        if has_room && !had_room {
            cell.made_progress(notify);
        }
        {
            let _span = labelled(Kind::Op, "VideoDecode");
            job.run();
        }
        let Some(back) = cell.lock() else {
            return;
        };
        session = back;
        session.finish_decode(job);
        cell.changed.notify_all();
    }
}

fn fill_loop(
    cell: &VideoCell,
    nv: &Mutex<NvDrvState>,
    images: &Mutex<NativeImageRegistry>,
    sink: &dyn VideoFrameSink,
    notify: &SyncpointNotify,
) {
    let mut scratch = ConvertScratch::default();
    let reached = |fence: Fence| {
        nv.lock().is_ok_and(|nv| {
            nv.syncpoints()
                .read_allocated(fence.syncpoint)
                .is_some_and(|v| is_syncpoint_wait_satisfied(v, u64::from(fence.value), false))
        })
    };
    let Some(mut session) = cell.lock() else {
        return;
    };
    while !cell.closing() {
        // Before the look at the fence: what comes in between ends the wait below at once.
        let seen = notify.generation();
        let job = match session.begin_fill(&reached) {
            FillStep::Job(job) => job,
            FillStep::Blocked(_) => {
                let _idle = span(Kind::Idle, 0);
                drop(session);
                let _ = notify.wait_for_change(seen, Some(BLOCKED_LOOK));
                let Some(back) = cell.lock() else {
                    return;
                };
                session = back;
                continue;
            }
            FillStep::Idle => {
                let _idle = span(Kind::Idle, 0);
                let Ok(woken) = cell.changed.wait(session) else {
                    return;
                };
                session = woken;
                continue;
            }
        };
        let _in_flight = InFlight::new(notify);
        drop(session);
        let result = {
            let _span = labelled(Kind::Op, "VideoImage");
            job.render(&mut scratch).and_then(|write| {
                let Some(write) = write else {
                    return Ok(());
                };
                // The guest may have destroyed the pool without a word to its decoder.
                let there = images
                    .lock()
                    .is_ok_and(|reg| reg.images.iter().any(|i| i.id == job.image()));
                let written =
                    there && sink.write_frame(GuestVAddr::new(write.address), &write.bytes);
                scratch.recycle_image_buffer(write.bytes);
                if written {
                    Ok(())
                } else {
                    Err(VideoError::NotFound)
                }
            })
        };
        let Some(back) = cell.lock() else {
            return;
        };
        session = back;
        let increments = session.finish_fill(&job, result);
        if increments != 0
            && let Some(id) = session.syncpoint()
            && let Ok(mut nv) = nv.lock()
        {
            // With the session, so that Stop cannot reach later fences first.
            let _ = nv.syncpoints_mut().increment_sync(id, increments);
        }
        cell.changed.notify_all();
        cell.made_progress(notify);
    }
}
