//! Guest-frame `RenderDoc` capture request shared by the control server, the present hook and the
//! 3D sink (`capture_rdc`, `docs/architecture.md` §11.1).
//!
//! `RenderDoc` delimits its own captures by swapchain presents, which a headless session never
//! makes. Here the guest present is the boundary: the capture opens on the first 3D operation after
//! one present and closes on the first one after the next, so it holds one guest frame and is never
//! empty. Only the Vulkan owner thread calls `RenderDoc`; this module is the pure state behind it.

#![forbid(unsafe_code)]

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// Progress of the last requested capture.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum RdcCaptureState {
    /// No capture was requested in this session.
    #[default]
    Idle,
    /// Requested; waiting for the next guest present.
    Requested,
    /// The present arrived; waiting for a 3D operation with a live Vulkan session.
    Starting,
    /// `RenderDoc` is recording.
    Capturing,
    /// The guest frame ended; the capture closes on the next 3D operation.
    Ending,
    /// Finished; the `.rdc` file is at this path.
    Done(String),
    /// Not captured, and why.
    Failed(String),
}

impl RdcCaptureState {
    /// Stable lowercase name used on the control wire.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        match self {
            Self::Idle => "idle",
            Self::Requested => "requested",
            Self::Starting => "starting",
            Self::Capturing => "capturing",
            Self::Ending => "ending",
            Self::Done(_) => "done",
            Self::Failed(_) => "failed",
        }
    }

    /// Returns `true` from the request until the capture is done or failed.
    #[must_use]
    pub const fn is_pending(&self) -> bool {
        matches!(
            self,
            Self::Requested | Self::Starting | Self::Capturing | Self::Ending
        )
    }
}

/// What the Vulkan owner thread must do before the next 3D operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RdcCaptureStep {
    /// Start recording.
    Start,
    /// Stop recording and write the file.
    End,
}

/// Capture request of one session.
#[derive(Debug, Default)]
pub struct RdcCapture {
    /// Set while the state is `Starting` or `Ending`: the only thing a draw reads otherwise. A stale
    /// `false` only moves the capture boundary to the following operation.
    step_due: AtomicBool,
    state: Mutex<RdcCaptureState>,
}

impl RdcCapture {
    fn with_state<R>(&self, f: impl FnOnce(&mut RdcCaptureState) -> R) -> R {
        // Every transition is a single assignment, so a poisoned state is still a valid one.
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let out = f(&mut state);
        self.step_due.store(
            matches!(*state, RdcCaptureState::Starting | RdcCaptureState::Ending),
            Ordering::Release,
        );
        out
    }

    /// Requests a capture of the next whole guest frame. Returns `false` if one is still pending.
    pub fn request(&self) -> bool {
        self.with_state(|state| {
            let free = !state.is_pending();
            if free {
                *state = RdcCaptureState::Requested;
            }
            free
        })
    }

    /// Marks a guest frame boundary.
    pub fn on_guest_present(&self) {
        self.with_state(|state| match state {
            RdcCaptureState::Requested => *state = RdcCaptureState::Starting,
            RdcCaptureState::Capturing => *state = RdcCaptureState::Ending,
            _ => {}
        });
    }

    /// Returns the current state.
    #[must_use]
    pub fn state(&self) -> RdcCaptureState {
        self.with_state(|state| state.clone())
    }

    /// Returns the step due before the next 3D operation, if any.
    pub(crate) fn step_due(&self) -> Option<RdcCaptureStep> {
        if !self.step_due.load(Ordering::Acquire) {
            return None;
        }
        self.with_state(|state| match state {
            RdcCaptureState::Starting => Some(RdcCaptureStep::Start),
            RdcCaptureState::Ending => Some(RdcCaptureStep::End),
            _ => None,
        })
    }

    /// Returns `true` while `RenderDoc` is recording, so a session that ends still writes the file.
    pub(crate) fn is_recording(&self) -> bool {
        self.with_state(|state| {
            matches!(state, RdcCaptureState::Capturing | RdcCaptureState::Ending)
        })
    }

    pub(crate) fn started(&self) {
        self.with_state(|state| *state = RdcCaptureState::Capturing);
    }

    pub(crate) fn finished(&self, result: Result<String, String>) {
        self.with_state(|state| {
            *state = match result {
                Ok(path) => RdcCaptureState::Done(path),
                Err(reason) => RdcCaptureState::Failed(reason),
            };
        });
    }
}

#[cfg(test)]
mod tests {
    use super::{RdcCapture, RdcCaptureState, RdcCaptureStep};

    #[test]
    fn one_guest_frame_is_captured_between_two_presents() {
        let cap = RdcCapture::default();
        cap.on_guest_present();
        assert_eq!(cap.state(), RdcCaptureState::Idle);
        assert_eq!(cap.step_due(), None);

        assert!(cap.request());
        assert_eq!(cap.step_due(), None, "the current frame is already partial");
        cap.on_guest_present();
        assert_eq!(cap.step_due(), Some(RdcCaptureStep::Start));
        // Presents without any 3D work keep waiting instead of producing an empty capture.
        cap.on_guest_present();
        assert_eq!(cap.step_due(), Some(RdcCaptureStep::Start));

        cap.started();
        assert_eq!(cap.step_due(), None);
        assert!(cap.is_recording());
        cap.on_guest_present();
        assert_eq!(cap.step_due(), Some(RdcCaptureStep::End));
        assert!(cap.is_recording());

        cap.finished(Ok(String::from("frame.rdc")));
        assert_eq!(
            cap.state(),
            RdcCaptureState::Done(String::from("frame.rdc"))
        );
        assert_eq!(cap.step_due(), None);
        assert!(!cap.is_recording());
        cap.on_guest_present();
        assert_eq!(cap.state().name(), "done");
    }

    #[test]
    fn a_pending_capture_is_not_replaced_and_a_failed_one_can_be_retried() {
        let cap = RdcCapture::default();
        assert!(cap.request());
        assert!(!cap.request());
        cap.on_guest_present();
        assert!(!cap.request());
        cap.finished(Err(String::from("no RenderDoc")));
        assert_eq!(
            cap.state(),
            RdcCaptureState::Failed(String::from("no RenderDoc"))
        );
        assert_eq!(cap.step_due(), None);
        assert!(cap.request());
        assert_eq!(cap.state(), RdcCaptureState::Requested);
    }
}
