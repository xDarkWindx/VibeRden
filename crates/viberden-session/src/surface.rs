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
}

/// Pure presentation-surface state machine enforcing reparenting and `FrameGen` `suspend()` order (§8.6.3, §11.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct SurfaceController {
    active: Option<PresentTargetSpec>,
    reparent_count: u64,
    detach_count: u64,
}

impl SurfaceController {
    /// Creates a detached [`SurfaceController`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: None,
            reparent_count: 0,
            detach_count: 0,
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
        })
    }

    /// Commits a previously prepared [`SurfacePlan`] after host backend work succeeded.
    pub fn commit_plan(&mut self, plan: &SurfacePlan) {
        if plan.is_reparent {
            self.reparent_count = self.reparent_count.saturating_add(1);
        }
        self.active = plan.target;
    }

    /// Reconciles controller state after a prepared [`SurfacePlan`] failed in the backend.
    pub fn abort_after_failure(&mut self, detached_old_surface: bool) {
        if detached_old_surface && self.active.take().is_some() {
            self.detach_count = self.detach_count.saturating_add(1);
        }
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
        self.commit_plan(&plan);
        Ok(plan.actions)
    }

    /// Resizes the active presentation surface, suspending `FrameGen` first (§8.6.3).
    ///
    /// Idempotent when `new_extent` equals the current extent.
    pub fn resize(&mut self, new_extent: Extent2D) -> Result<Vec<SurfaceAction>, SurfaceError> {
        let plan = self.begin_resize(new_extent)?;
        self.commit_plan(&plan);
        Ok(plan.actions)
    }

    /// Detaches the active presentation surface, emitting `SuspendFrameGen -> DetachSurface` (§8.6.3).
    ///
    /// Idempotent when already detached.
    pub fn detach(&mut self) -> Vec<SurfaceAction> {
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
        assert_eq!(init_plan.target(), Some(initial));
        assert_eq!(
            init_plan.actions(),
            &[SurfaceAction::AttachSurface(initial)]
        );
        assert_eq!(ctrl.active(), None);
        ctrl.commit_plan(&init_plan);
        assert_eq!(ctrl.active(), Some(initial));
        assert_eq!(ctrl.reparent_count(), 0);

        // Failed reparent before detaching old surface keeps previous active target intact.
        let reparent_plan = ctrl.begin_attach(next).unwrap();
        assert!(reparent_plan.is_reparent());
        assert_eq!(reparent_plan.target(), Some(next));
        assert_eq!(ctrl.active(), Some(initial));
        ctrl.abort_after_failure(false);
        assert_eq!(ctrl.active(), Some(initial));
        assert_eq!(ctrl.detach_count(), 0);
        assert_eq!(ctrl.reparent_count(), 0);

        // Failed reparent after detaching old surface marks detached cleanly without reparent count.
        ctrl.abort_after_failure(true);
        assert_eq!(ctrl.active(), None);
        assert_eq!(ctrl.detach_count(), 1);
        assert_eq!(ctrl.reparent_count(), 0);

        // Second abort when already detached does not double-count detach_count.
        ctrl.abort_after_failure(true);
        assert_eq!(ctrl.detach_count(), 1);

        // Commit two-phase reparent and resize cleanly.
        assert_eq!(ctrl.attach(initial).unwrap().len(), 1);
        let commit_reparent = ctrl.begin_attach(next).unwrap();
        ctrl.commit_plan(&commit_reparent);
        assert_eq!(ctrl.active(), Some(next));
        assert_eq!(ctrl.reparent_count(), 1);

        let resize_plan = ctrl.begin_resize(Extent2D::new(1920, 1080)).unwrap();
        assert!(!resize_plan.is_reparent());
        ctrl.commit_plan(&resize_plan);
        assert_eq!(ctrl.active().unwrap().extent(), Extent2D::new(1920, 1080));

        let err: &dyn std::error::Error = &SurfaceError::SessionNotActive;
        assert!(err.to_string().contains("stopping or stopped"));
    }
}
