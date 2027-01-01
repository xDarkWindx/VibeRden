//! Replies to the guest that come later than the service was done: the calling thread sleeps, and the
//! kernel and the core are free for the others meanwhile, as on the console.

use super::KernelState;
use crate::services::FramesShown;
use viberden_types::KernelObjectHandle;

/// Longest wait for a frame, in seconds, in case the thread that shows them is gone.
const FRAME_WAIT_LIMIT_SECS: u64 = 5;

/// A thread that sleeps until the program is done with a frame.
#[derive(Debug, Clone)]
pub(super) struct FrameWait {
    thread: KernelObjectHandle,
    frame: u64,
    shown: FramesShown,
    /// The thread does not go on before this tick either.
    not_before: u64,
    /// It goes on at this tick without the frame.
    limit: u64,
}

/// What holds back the reply to one request.
#[derive(Debug, Default)]
pub(crate) struct ReplyDelay {
    tick: Option<u64>,
    frame: Option<(u64, FramesShown)>,
}

impl KernelState {
    /// Makes the caller of the IPC request being handled see its reply only at `tick`.
    pub const fn delay_reply_until(&mut self, tick: u64) {
        self.pending_reply_tick = Some(tick);
    }

    #[cfg(test)]
    pub(crate) const fn pending_reply_tick(&self) -> Option<u64> {
        self.pending_reply_tick
    }

    /// Makes the caller of the IPC request being handled see its reply only once the program is done
    /// with `frame`.
    pub(crate) fn delay_reply_until_shown(&mut self, frame: u64, shown: FramesShown) {
        self.pending_reply_frame = Some((frame, shown));
    }

    /// What the request just handled asked for. Whoever lets go of the kernel before the reply is
    /// out takes it along: the next request of another core would get it otherwise.
    pub(crate) const fn take_reply_delay(&mut self) -> ReplyDelay {
        ReplyDelay {
            tick: self.pending_reply_tick.take(),
            frame: self.pending_reply_frame.take(),
        }
    }

    /// Gives back what [`Self::take_reply_delay`] took.
    pub(crate) fn put_reply_delay(&mut self, delay: ReplyDelay) {
        self.pending_reply_tick = delay.tick;
        self.pending_reply_frame = delay.frame;
    }

    /// Puts `caller` to sleep if the request just handled asked for a later reply.
    pub(crate) fn apply_reply_delay(&mut self, caller: KernelObjectHandle) {
        let ReplyDelay { tick, frame } = self.take_reply_delay();
        let not_before = tick.unwrap_or(0);
        // The program may have finished the frame since the request was handled.
        let frame = frame.filter(|(frame, shown)| !shown.has(*frame));
        let limit = if frame.is_some() {
            let ticks = u64::from(self.platform.cntfrq_hz).saturating_mul(FRAME_WAIT_LIMIT_SECS);
            not_before.max(self.system_tick.saturating_add(ticks))
        } else {
            not_before
        };
        if limit <= self.system_tick {
            return;
        }
        if let Err(rc) = (self.scheduler).sleep_thread_until(&mut self.objects, caller, limit) {
            self.debug_log
                .push(format!("delayed IPC reply dropped: {rc:?}"));
        } else if let Some((frame, shown)) = frame {
            self.frame_waits.push(FrameWait {
                thread: caller,
                frame,
                shown,
                not_before,
                limit,
            });
        }
    }

    /// Has the threads go on that wait for a frame with which the program is done by now.
    pub(crate) fn release_shown_frames(&mut self) {
        if self.frame_waits.is_empty() {
            return;
        }
        for wait in core::mem::take(&mut self.frame_waits) {
            if wait.limit <= self.system_tick {
                // The clock has woken the thread, and it may sleep for another reason by now.
                self.debug_log.push(format!(
                    "frame {} was still not shown after {FRAME_WAIT_LIMIT_SECS} s",
                    wait.frame
                ));
            } else if wait.shown.has(wait.frame) {
                self.scheduler
                    .wake_sleeper_at(&mut self.objects, wait.thread, wait.not_before);
            } else {
                self.frame_waits.push(wait);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use viberden_hw_spec::PlatformFacts;

    use super::*;
    use crate::kernel_objects::{KObject, ThreadState};
    use crate::services::ViState;
    use crate::services::test_harness::{make_kernel, start_thread};

    const SECOND: u64 = PlatformFacts::SWITCH1.cntfrq_hz as u64;

    /// A kernel with a thread that runs.
    fn kernel() -> (KernelState, KernelObjectHandle) {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let thread = start_thread(&mut kernel, caller);
        (kernel, thread)
    }

    fn state_of(kernel: &KernelState, thread: KernelObjectHandle) -> ThreadState {
        let object = kernel.objects().get(thread).unwrap();
        KObject::as_thread(object).unwrap().state
    }

    /// Frames that a thread beside the guest shows, and the number of the last one it is done with.
    fn frames() -> (FramesShown, Arc<AtomicU64>) {
        let mut vi = ViState::new();
        let last = vi.set_async_present_mode(true);
        (vi.frames_shown(), last)
    }

    #[test]
    fn a_thread_sleeps_until_its_frame_is_shown() {
        let (mut kernel, thread) = kernel();
        let (shown, last) = frames();
        kernel.delay_reply_until_shown(3, shown);
        kernel.apply_reply_delay(thread);
        assert_eq!(state_of(&kernel, thread), ThreadState::Sleeping);
        last.store(2, Ordering::Release);
        kernel.release_shown_frames();
        assert_eq!(state_of(&kernel, thread), ThreadState::Sleeping);
        last.store(3, Ordering::Release);
        kernel.release_shown_frames();
        assert_eq!(state_of(&kernel, thread), ThreadState::Running);
        // The wait is over: the next sleep is the thread's own.
        kernel.delay_reply_until(SECOND);
        kernel.apply_reply_delay(thread);
        kernel.release_shown_frames();
        assert_eq!(state_of(&kernel, thread), ThreadState::Sleeping);
    }

    #[test]
    fn a_shown_frame_does_not_bring_the_reply_before_its_tick() {
        let (mut kernel, thread) = kernel();
        let (shown, last) = frames();
        kernel.delay_reply_until(SECOND);
        kernel.delay_reply_until_shown(1, shown);
        kernel.apply_reply_delay(thread);
        last.store(1, Ordering::Release);
        kernel.release_shown_frames();
        let _ = kernel.set_system_tick(SECOND - 1);
        assert_eq!(state_of(&kernel, thread), ThreadState::Sleeping);
        let _ = kernel.set_system_tick(SECOND);
        assert_eq!(state_of(&kernel, thread), ThreadState::Running);
    }

    #[test]
    fn a_frame_that_is_shown_by_now_holds_nobody_back() {
        let (mut kernel, thread) = kernel();
        let (shown, last) = frames();
        kernel.delay_reply_until_shown(1, shown);
        last.store(1, Ordering::Release);
        kernel.apply_reply_delay(thread);
        assert_eq!(state_of(&kernel, thread), ThreadState::Running);
        // Without a thread that shows the frames beside the guest they are done when they are queued.
        kernel.delay_reply_until_shown(7, FramesShown::default());
        kernel.apply_reply_delay(thread);
        assert_eq!(state_of(&kernel, thread), ThreadState::Running);
    }

    #[test]
    fn a_frame_that_never_comes_is_given_up_and_said_so() {
        let (mut kernel, thread) = kernel();
        let (shown, last) = frames();
        kernel.delay_reply_until_shown(1, shown);
        kernel.apply_reply_delay(thread);
        let _ = kernel.set_system_tick(5 * SECOND - 1);
        kernel.release_shown_frames();
        assert_eq!(state_of(&kernel, thread), ThreadState::Sleeping);
        let _ = kernel.set_system_tick(5 * SECOND);
        assert_eq!(state_of(&kernel, thread), ThreadState::Running);
        // The thread sleeps on its own by the time the frame comes after all.
        kernel.delay_reply_until(9 * SECOND);
        kernel.apply_reply_delay(thread);
        last.store(1, Ordering::Release);
        kernel.release_shown_frames();
        assert_eq!(state_of(&kernel, thread), ThreadState::Sleeping);
        assert_eq!(
            kernel.debug_log.last().map(String::as_str),
            Some("frame 1 was still not shown after 5 s")
        );
    }

    #[test]
    fn what_holds_a_reply_back_can_be_put_aside_for_the_request_of_another_core() {
        let (mut kernel, thread) = kernel();
        let (shown, _last) = frames();
        kernel.delay_reply_until(SECOND);
        kernel.delay_reply_until_shown(1, shown);
        let delay = kernel.take_reply_delay();
        kernel.apply_reply_delay(thread);
        assert_eq!(state_of(&kernel, thread), ThreadState::Running);
        kernel.put_reply_delay(delay);
        assert_eq!(kernel.pending_reply_tick(), Some(SECOND));
        kernel.apply_reply_delay(thread);
        let _ = kernel.set_system_tick(SECOND);
        assert_eq!(
            state_of(&kernel, thread),
            ThreadState::Sleeping,
            "the frame"
        );
    }
}
