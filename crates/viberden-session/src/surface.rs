//! Presentation surface handles and reparent/resize/detach state machine (§8.4, §8.6.3, §11.1, §15).
//!
//! The core never assumes exclusive ownership of a host window (enabling Qt theme `gameSurface`
//! reparenting, separate windows, headless replay, and future Android JNI surface churn).

use std::error::Error;
use std::fmt;

/// Non-zero 2D surface extent in physical pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Extent2D {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

impl Extent2D {
    /// Constructs an [`Extent2D`].
    #[must_use]
    pub const fn new(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    /// Returns `true` iff both dimensions are non-zero.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.width > 0 && self.height > 0
    }
}

/// Platform-neutral opaque integer handles for host windows (`#![forbid(unsafe_code)]`, §11.1, §15).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NativeWindowHandle {
    /// Windows `HWND` + `HINSTANCE`.
    Win32 {
        /// Non-zero `HWND` handle value.
        hwnd: u64,
        /// `HINSTANCE` value (may be 0 when resolved by the host).
        hinstance: u64,
    },
    /// Linux X11 `Display*` + `Window`.
    Xlib {
        /// Non-zero X11 `Display*` address.
        display: u64,
        /// Non-zero X11 `Window` ID.
        window: u64,
    },
    /// Linux Wayland `wl_display*` + `wl_surface*`.
    Wayland {
        /// Non-zero `wl_display*` address.
        display: u64,
        /// Non-zero `wl_surface*` address.
        surface: u64,
    },
    /// Android `ANativeWindow*` (reserved seam for future port, §15).
    AndroidNativeWindow {
        /// Non-zero `ANativeWindow*` address.
        a_native_window: u64,
    },
}

impl NativeWindowHandle {
    /// Validates that required OS handle fields are non-zero before crossing into Layer 2 Vulkan.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        match self {
            Self::Win32 { hwnd, .. } => hwnd != 0,
            Self::Xlib { display, window } => display != 0 && window != 0,
            Self::Wayland { display, surface } => display != 0 && surface != 0,
            Self::AndroidNativeWindow { a_native_window } => a_native_window != 0,
        }
    }
}

/// Target specification attached to `PresentTarget` (§8.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentTargetSpec {
    /// Host window / theme slot swapchain target.
    WindowSurface {
        /// Host native window handle.
        handle: NativeWindowHandle,
        /// Surface extent in pixels.
        extent: Extent2D,
    },
    /// Deterministic headless target (`.vrtrace` replay / cloud tests).
    HeadlessTarget {
        /// Offscreen target extent in pixels.
        extent: Extent2D,
    },
}

impl PresentTargetSpec {
    /// Returns the configured extent of this target.
    #[must_use]
    pub const fn extent(self) -> Extent2D {
        match self {
            Self::WindowSurface { extent, .. } | Self::HeadlessTarget { extent } => extent,
        }
    }

    /// Validates both extent and (for window targets) the underlying handle.
    pub const fn validate(self) -> Result<(), SurfaceError> {
        match self {
            Self::WindowSurface { handle, extent } => {
                if !handle.is_valid() {
                    return Err(SurfaceError::InvalidHandle);
                }
                if !extent.is_valid() {
                    return Err(SurfaceError::ZeroExtent);
                }
                Ok(())
            }
            Self::HeadlessTarget { extent } => {
                if !extent.is_valid() {
                    return Err(SurfaceError::ZeroExtent);
                }
                Ok(())
            }
        }
    }
}

/// Ordered backend actions emitted by [`SurfaceController`] when presentation targets change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceAction {
    /// Mandatory `FrameGen` `suspend()` barrier before swapchain resize, reparent, or detach (§8.6.3).
    SuspendFrameGen,
    /// Tears down the previous swapchain before reparenting onto a new surface.
    DetachOldSurface,
    /// Creates/binds the swapchain or offscreen target for the given spec.
    AttachSurface(PresentTargetSpec),
    /// Recreates the active swapchain at the new pixel extent.
    RecreateSwapchain(Extent2D),
    /// Tears down the active presentation surface and enters detached mode.
    DetachSurface,
}

/// Closed error enum for invalid surface transitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceError {
    /// Window handle contained a required null/zero identifier.
    InvalidHandle,
    /// Width or height was zero.
    ZeroExtent,
    /// Attempted `resize` when no surface is attached.
    NotAttached,
    /// Attempted attach or resize after session shutdown started or completed.
    SessionNotActive,
    /// Prepared [`SurfacePlan`] no longer matches the controller's current surface revision or session.
    StalePlan {
        /// Surface revision recorded when the plan was prepared.
        expected_revision: u64,
        /// Current surface revision at commit/abort time.
        actual_revision: u64,
    },
}

impl fmt::Display for SurfaceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidHandle => f.write_str("native window handle contains a null identifier"),
            Self::ZeroExtent => f.write_str("surface width and height must both be non-zero"),
            Self::NotAttached => f.write_str("cannot resize surface when no surface is attached"),
            Self::SessionNotActive => {
                f.write_str("cannot attach or resize surface while session is stopping or stopped")
            }
            Self::StalePlan {
                expected_revision,
                actual_revision,
            } => write!(
                f,
                "surface plan is stale (prepared at revision {expected_revision}, current is {actual_revision})"
            ),
        }
    }
}

impl Error for SurfaceError {}

/// Pending two-phase presentation-surface transition prepared before backend execution (§8.6.3).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SurfacePlan {
    actions: Vec<SurfaceAction>,
    target: Option<PresentTargetSpec>,
    is_reparent: bool,
    base_revision: u64,
    session_id: Option<crate::lifecycle::SessionId>,
}

impl SurfacePlan {
    /// Ordered backend actions to perform for this transition.
    #[must_use]
    pub fn actions(&self) -> &[SurfaceAction] {
        &self.actions
    }

    /// Resulting active [`PresentTargetSpec`] if this plan commits.
    #[must_use]
    pub const fn target(&self) -> Option<PresentTargetSpec> {
        self.target
    }

    /// Returns `true` iff committing this plan replaces a previously attached surface.
    #[must_use]
    pub const fn is_reparent(&self) -> bool {
        self.is_reparent
    }

    /// Surface controller revision observed when this plan was prepared.
    #[must_use]
    pub const fn base_revision(&self) -> u64 {
        self.base_revision
    }

    pub(crate) const fn bind_session(&mut self, id: crate::lifecycle::SessionId) {
        self.session_id = Some(id);
    }

    pub(crate) const fn session_id(&self) -> Option<crate::lifecycle::SessionId> {
        self.session_id
    }
}

/// Pure presentation-surface state machine enforcing reparenting and `FrameGen` `suspend()` order (§8.6.3, §11.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceController {
    active: Option<PresentTargetSpec>,
    reparent_count: u64,
    detach_count: u64,
    revision: u64,
}

impl SurfaceController {
    /// Creates a detached [`SurfaceController`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: None,
            reparent_count: 0,
            detach_count: 0,
            revision: 0,
        }
    }

    /// Returns the currently attached [`PresentTargetSpec`], if any.
    #[must_use]
    pub const fn active(&self) -> Option<PresentTargetSpec> {
        self.active
    }

    /// Number of live reparent transitions (`attach` while another surface was already active).
    #[must_use]
    pub const fn reparent_count(&self) -> u64 {
        self.reparent_count
    }

    /// Number of detach transitions performed.
    #[must_use]
    pub const fn detach_count(&self) -> u64 {
        self.detach_count
    }

    /// Monotonic surface state revision advanced on every commit, abort, or active detach.
    #[must_use]
    pub const fn revision(&self) -> u64 {
        self.revision
    }

    const fn advance_revision(&mut self) {
        // wrapping_add: u64 surface revisions cannot wrap in practice over a session lifetime.
        self.revision = self.revision.wrapping_add(1);
    }

    const fn validate_plan_revision(&self, plan: &SurfacePlan) -> Result<(), SurfaceError> {
        if plan.base_revision != self.revision {
            return Err(SurfaceError::StalePlan {
                expected_revision: plan.base_revision,
                actual_revision: self.revision,
            });
        }
        Ok(())
    }

    /// Prepares an attach or reparent plan without mutating active surface state yet (§8.6.3).
    pub fn begin_attach(&self, target: PresentTargetSpec) -> Result<SurfacePlan, SurfaceError> {
        target.validate()?;
        let mut actions = Vec::new();
        let is_reparent = self.active.is_some();
        if is_reparent {
            actions.push(SurfaceAction::SuspendFrameGen);
            actions.push(SurfaceAction::DetachOldSurface);
        }
        actions.push(SurfaceAction::AttachSurface(target));
        Ok(SurfacePlan {
            actions,
            target: Some(target),
            is_reparent,
            base_revision: self.revision,
            session_id: None,
        })
    }

    /// Prepares a swapchain resize plan without mutating active surface state yet (§8.6.3).
    pub fn begin_resize(&self, new_extent: Extent2D) -> Result<SurfacePlan, SurfaceError> {
        if !new_extent.is_valid() {
            return Err(SurfaceError::ZeroExtent);
        }
        let Some(current) = self.active else {
            return Err(SurfaceError::NotAttached);
        };
        if current.extent() == new_extent {
            return Ok(SurfacePlan {
                actions: Vec::new(),
                target: Some(current),
                is_reparent: false,
                base_revision: self.revision,
                session_id: None,
            });
        }
        let updated = match current {
            PresentTargetSpec::WindowSurface { handle, .. } => PresentTargetSpec::WindowSurface {
                handle,
                extent: new_extent,
            },
            PresentTargetSpec::HeadlessTarget { .. } => {
                PresentTargetSpec::HeadlessTarget { extent: new_extent }
            }
        };
        Ok(SurfacePlan {
            actions: vec![
                SurfaceAction::SuspendFrameGen,
                SurfaceAction::RecreateSwapchain(new_extent),
            ],
            target: Some(updated),
            is_reparent: false,
            base_revision: self.revision,
            session_id: None,
        })
    }

    /// Commits a previously prepared [`SurfacePlan`] after host backend work succeeded, rejecting
    /// stale plans if another transition (e.g. `detach`, another `commit`, or `abort`) intervened.
    pub fn commit_plan(&mut self, plan: &SurfacePlan) -> Result<(), SurfaceError> {
        self.validate_plan_revision(plan)?;
        if plan.is_reparent {
            self.reparent_count = self.reparent_count.saturating_add(1);
        }
        self.active = plan.target;
        self.advance_revision();
        Ok(())
    }

    /// Reconciles controller state after a prepared [`SurfacePlan`] failed in the backend,
    /// rejecting stale aborts so a failed old plan cannot detach a newer surface.
    pub fn abort_after_failure(
        &mut self,
        plan: &SurfacePlan,
        detached_old_surface: bool,
    ) -> Result<(), SurfaceError> {
        self.validate_plan_revision(plan)?;
        if detached_old_surface && self.active.take().is_some() {
            self.detach_count = self.detach_count.saturating_add(1);
        }
        self.advance_revision();
        Ok(())
    }

    /// Attaches or reparents the presentation surface.
    ///
    /// When a surface is already attached, emits `SuspendFrameGen -> DetachOldSurface -> AttachSurface`
    /// in strict order so Streamline/FSR-FG hooks never see a dangling swapchain (§8.6.3).
    pub fn attach(
        &mut self,
        target: PresentTargetSpec,
    ) -> Result<Vec<SurfaceAction>, SurfaceError> {
        let plan = self.begin_attach(target)?;
        self.commit_plan(&plan)?;
        Ok(plan.actions)
    }

    /// Resizes the active presentation surface, suspending `FrameGen` first (§8.6.3).
    ///
    /// Idempotent when `new_extent` equals the current extent.
    pub fn resize(&mut self, new_extent: Extent2D) -> Result<Vec<SurfaceAction>, SurfaceError> {
        let plan = self.begin_resize(new_extent)?;
        self.commit_plan(&plan)?;
        Ok(plan.actions)
    }

    /// Detaches the active presentation surface, emitting `SuspendFrameGen -> DetachSurface` (§8.6.3).
    ///
    /// Idempotent when already detached, while always advancing [`Self::revision`] so any pending
    /// two-phase `begin_attach` or `begin_resize` plan prepared before `detach` fails closed.
    pub fn detach(&mut self) -> Vec<SurfaceAction> {
        self.advance_revision();
        if self.active.take().is_none() {
            return Vec::new();
        }
        self.detach_count = self.detach_count.saturating_add(1);
        vec![SurfaceAction::SuspendFrameGen, SurfaceAction::DetachSurface]
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Extent2D, NativeWindowHandle, PresentTargetSpec, SurfaceAction, SurfaceController,
        SurfaceError, SurfacePlan,
    };

    #[test]
    fn native_handles_and_extents_validate_all_platforms() {
        assert!(Extent2D::new(1280, 720).is_valid());
        assert!(!Extent2D::new(0, 720).is_valid());
        assert!(!Extent2D::new(1280, 0).is_valid());

        assert!(
            NativeWindowHandle::Win32 {
                hwnd: 0x100,
                hinstance: 0
            }
            .is_valid()
        );
        assert!(
            !NativeWindowHandle::Win32 {
                hwnd: 0,
                hinstance: 1
            }
            .is_valid()
        );
        assert!(
            NativeWindowHandle::Xlib {
                display: 1,
                window: 2
            }
            .is_valid()
        );
        assert!(
            !NativeWindowHandle::Xlib {
                display: 0,
                window: 2
            }
            .is_valid()
        );
        assert!(
            !NativeWindowHandle::Xlib {
                display: 1,
                window: 0
            }
            .is_valid()
        );
        assert!(
            NativeWindowHandle::Wayland {
                display: 1,
                surface: 2
            }
            .is_valid()
        );
        assert!(
            !NativeWindowHandle::Wayland {
                display: 0,
                surface: 2
            }
            .is_valid()
        );
        assert!(
            !NativeWindowHandle::Wayland {
                display: 1,
                surface: 0
            }
            .is_valid()
        );
        assert!(NativeWindowHandle::AndroidNativeWindow { a_native_window: 7 }.is_valid());
        assert!(!NativeWindowHandle::AndroidNativeWindow { a_native_window: 0 }.is_valid());

        assert_eq!(
            SurfaceError::InvalidHandle.to_string(),
            "native window handle contains a null identifier"
        );
        assert_eq!(
            SurfaceError::ZeroExtent.to_string(),
            "surface width and height must both be non-zero"
        );
        assert_eq!(
            SurfaceError::NotAttached.to_string(),
            "cannot resize surface when no surface is attached"
        );
    }

    #[test]
    fn surface_controller_enforces_reparent_resize_detach_and_framegen_suspend_order() {
        let mut ctrl = SurfaceController::default();
        assert_eq!(ctrl.active(), None);
        assert_eq!(ctrl.reparent_count(), 0);
        assert_eq!(ctrl.detach_count(), 0);
        assert_eq!(ctrl.detach(), Vec::new());
        assert_eq!(
            ctrl.resize(Extent2D::new(1280, 720)),
            Err(SurfaceError::NotAttached)
        );

        // Invalid handles and zero extents are rejected cleanly.
        assert_eq!(
            ctrl.attach(PresentTargetSpec::WindowSurface {
                handle: NativeWindowHandle::Win32 {
                    hwnd: 0,
                    hinstance: 0
                },
                extent: Extent2D::new(1280, 720),
            }),
            Err(SurfaceError::InvalidHandle)
        );
        assert_eq!(
            ctrl.attach(PresentTargetSpec::WindowSurface {
                handle: NativeWindowHandle::Win32 {
                    hwnd: 1,
                    hinstance: 0
                },
                extent: Extent2D::new(0, 720),
            }),
            Err(SurfaceError::ZeroExtent)
        );
        assert_eq!(
            ctrl.attach(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(1280, 0),
            }),
            Err(SurfaceError::ZeroExtent)
        );

        // Initial attach emits AttachSurface directly.
        let win = PresentTargetSpec::WindowSurface {
            handle: NativeWindowHandle::Win32 {
                hwnd: 0x1234,
                hinstance: 0x5678,
            },
            extent: Extent2D::new(1280, 720),
        };
        assert_eq!(
            ctrl.attach(win),
            Ok(vec![SurfaceAction::AttachSurface(win)])
        );
        assert_eq!(ctrl.active(), Some(win));
        assert_eq!(ctrl.reparent_count(), 0);

        // Idempotent same-size resize emits nothing; zero resize errors; real resize suspends FrameGen first.
        assert_eq!(ctrl.resize(Extent2D::new(1280, 720)), Ok(Vec::new()));
        assert_eq!(
            ctrl.resize(Extent2D::new(0, 720)),
            Err(SurfaceError::ZeroExtent)
        );
        assert_eq!(
            ctrl.resize(Extent2D::new(1920, 1080)),
            Ok(vec![
                SurfaceAction::SuspendFrameGen,
                SurfaceAction::RecreateSwapchain(Extent2D::new(1920, 1080)),
            ])
        );
        assert_eq!(ctrl.active().unwrap().extent(), Extent2D::new(1920, 1080));

        // Reparenting onto a headless target suspends FrameGen and detaches old surface first.
        let headless = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };
        assert_eq!(
            ctrl.attach(headless),
            Ok(vec![
                SurfaceAction::SuspendFrameGen,
                SurfaceAction::DetachOldSurface,
                SurfaceAction::AttachSurface(headless),
            ])
        );
        assert_eq!(ctrl.reparent_count(), 1);
        assert_eq!(
            ctrl.resize(Extent2D::new(640, 360)),
            Ok(vec![
                SurfaceAction::SuspendFrameGen,
                SurfaceAction::RecreateSwapchain(Extent2D::new(640, 360)),
            ])
        );
        assert_eq!(
            ctrl.active(),
            Some(PresentTargetSpec::HeadlessTarget {
                extent: Extent2D::new(640, 360)
            })
        );

        // Detach emits SuspendFrameGen -> DetachSurface once, then stays idempotent.
        assert_eq!(
            ctrl.detach(),
            vec![SurfaceAction::SuspendFrameGen, SurfaceAction::DetachSurface]
        );
        assert_eq!(ctrl.active(), None);
        assert_eq!(ctrl.detach_count(), 1);
        assert_eq!(ctrl.detach(), Vec::new());
        assert_eq!(ctrl.detach_count(), 1);
    }

    #[test]
    fn two_phase_surface_plan_commits_and_aborts_cleanly() {
        let mut ctrl = SurfaceController::new();
        let initial = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(800, 600),
        };
        let next = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };

        let init_plan: SurfacePlan = ctrl.begin_attach(initial).unwrap();
        assert!(!init_plan.is_reparent());
        assert_eq!(init_plan.base_revision(), 0);
        assert_eq!(init_plan.target(), Some(initial));
        assert_eq!(
            init_plan.actions(),
            &[SurfaceAction::AttachSurface(initial)]
        );
        assert_eq!(ctrl.active(), None);
        assert_eq!(ctrl.commit_plan(&init_plan), Ok(()));
        assert_eq!(ctrl.active(), Some(initial));
        assert_eq!(ctrl.revision(), 1);
        assert_eq!(ctrl.reparent_count(), 0);

        // Re-committing an already committed plan fails closed as StalePlan.
        assert_eq!(
            ctrl.commit_plan(&init_plan),
            Err(SurfaceError::StalePlan {
                expected_revision: 0,
                actual_revision: 1,
            })
        );

        // Failed reparent before detaching old surface keeps previous active target intact and
        // invalidates the aborted plan so it cannot be committed or aborted twice.
        let reparent_plan = ctrl.begin_attach(next).unwrap();
        assert!(reparent_plan.is_reparent());
        assert_eq!(reparent_plan.base_revision(), 1);
        assert_eq!(reparent_plan.target(), Some(next));
        assert_eq!(ctrl.active(), Some(initial));
        assert_eq!(ctrl.abort_after_failure(&reparent_plan, false), Ok(()));
        assert_eq!(ctrl.active(), Some(initial));
        assert_eq!(ctrl.detach_count(), 0);
        assert_eq!(ctrl.reparent_count(), 0);
        assert_eq!(ctrl.revision(), 2);
        assert_eq!(
            ctrl.commit_plan(&reparent_plan),
            Err(SurfaceError::StalePlan {
                expected_revision: 1,
                actual_revision: 2,
            })
        );
        assert_eq!(
            ctrl.abort_after_failure(&reparent_plan, true),
            Err(SurfaceError::StalePlan {
                expected_revision: 1,
                actual_revision: 2,
            })
        );
        assert_eq!(ctrl.active(), Some(initial));

        // Failed reparent after detaching old surface marks detached cleanly without reparent count.
        let reparent_plan2 = ctrl.begin_attach(next).unwrap();
        assert_eq!(ctrl.abort_after_failure(&reparent_plan2, true), Ok(()));
        assert_eq!(ctrl.active(), None);
        assert_eq!(ctrl.detach_count(), 1);
        assert_eq!(ctrl.reparent_count(), 0);

        // Second abort on the already-aborted plan is rejected as StalePlan.
        assert!(matches!(
            ctrl.abort_after_failure(&reparent_plan2, true),
            Err(SurfaceError::StalePlan { .. })
        ));
        assert_eq!(ctrl.detach_count(), 1);

        // Commit two-phase reparent and resize cleanly, and verify detach invalidates pending resize.
        assert_eq!(ctrl.attach(initial).unwrap().len(), 1);
        let commit_reparent = ctrl.begin_attach(next).unwrap();
        assert_eq!(ctrl.commit_plan(&commit_reparent), Ok(()));
        assert_eq!(ctrl.active(), Some(next));
        assert_eq!(ctrl.reparent_count(), 1);

        let stale_resize = ctrl.begin_resize(Extent2D::new(1920, 1080)).unwrap();
        assert!(!stale_resize.is_reparent());
        let _ = ctrl.detach();
        assert_eq!(ctrl.active(), None);
        assert!(matches!(
            ctrl.commit_plan(&stale_resize),
            Err(SurfaceError::StalePlan { .. })
        ));
        assert_eq!(ctrl.active(), None);

        // Fresh attach + resize commits cleanly; idempotent resize advances revision too.
        assert_eq!(ctrl.attach(next).unwrap().len(), 1);
        let same_resize = ctrl.begin_resize(Extent2D::new(1280, 720)).unwrap();
        assert_eq!(same_resize.actions(), []);
        assert_eq!(ctrl.commit_plan(&same_resize), Ok(()));
        assert!(matches!(
            ctrl.commit_plan(&same_resize),
            Err(SurfaceError::StalePlan { .. })
        ));

        for err in [
            SurfaceError::SessionNotActive,
            SurfaceError::StalePlan {
                expected_revision: 1,
                actual_revision: 2,
            },
        ] {
            let e: &dyn std::error::Error = &err;
            assert_ne!(e.to_string(), "");
        }
    }

    #[test]
    fn detach_while_detached_invalidates_pending_begin_attach_plan() {
        let mut ctrl = SurfaceController::new();
        let target = PresentTargetSpec::HeadlessTarget {
            extent: Extent2D::new(1280, 720),
        };
        let plan = ctrl.begin_attach(target).unwrap();
        assert_eq!(ctrl.active(), None);
        assert_eq!(plan.base_revision(), 0);

        // Detach while active is None returns no actions and preserves detach_count,
        // yet still advances revision so the pending attach plan fails closed.
        assert_eq!(ctrl.detach(), Vec::new());
        assert_eq!(ctrl.detach_count(), 0);
        assert_eq!(ctrl.revision(), 1);
        assert_eq!(
            ctrl.commit_plan(&plan),
            Err(SurfaceError::StalePlan {
                expected_revision: 0,
                actual_revision: 1,
            })
        );
        assert_eq!(
            ctrl.abort_after_failure(&plan, true),
            Err(SurfaceError::StalePlan {
                expected_revision: 0,
                actual_revision: 1,
            })
        );
        assert_eq!(ctrl.active(), None);
        assert_eq!(ctrl.detach_count(), 0);
    }
}
