//! Declarative display, present-chain, and system locale configuration contracts (Layer 1).
//!
//! Pure `#![forbid(unsafe_code)]` types and static metadata tables consumed by frontends, CLI,
//! and Vulkan present planners without dynamic dispatch or game-specific branches.

use std::cmp::Ordering;
use std::error::Error;
use std::fmt;
use std::str::FromStr;

use viberden_policy::PresentFilterMode;

use crate::surface::Extent2D;

/// Minimum allowed emulation speed percentage for [`SpeedLimiterConfig`].
pub const MIN_SPEED_PERCENT: u16 = 1;
/// Maximum allowed emulation speed percentage for [`SpeedLimiterConfig`].
pub const MAX_SPEED_PERCENT: u16 = 1000;
/// Default FSR 1.0 RCAS sharpness percentage.
pub const DEFAULT_FSR_SHARPNESS_PERCENT: u8 = 88;
/// Maximum allowed FSR 1.0 RCAS sharpness percentage.
pub const MAX_FSR_SHARPNESS_PERCENT: u8 = 100;
/// Maximum UTF-8 byte length for [`SystemLocaleConfig`] text fields (`time_zone`, `device_name`).
pub const MAX_LOCALE_TEXT_BYTES: usize = 64;

/// Closed error enum for declarative display, present-chain, and locale configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisplayConfigError {
    /// Failed to parse an enum token.
    InvalidToken {
        /// Logical setting name.
        kind: &'static str,
        /// Rejected token text.
        token: String,
    },
    /// Source surface extent had a zero dimension.
    InvalidSourceExtent(Extent2D),
    /// Destination surface extent had a zero dimension or exceeded coordinate bounds.
    InvalidDestinationExtent(Extent2D),
    /// Sharpness percentage exceeded [`MAX_FSR_SHARPNESS_PERCENT`].
    InvalidSharpnessPercent(u8),
    /// Speed percentage fell outside `[MIN_SPEED_PERCENT, MAX_SPEED_PERCENT]`.
    InvalidSpeedPercent {
        /// Field name (`limit_percent`, `slow_percent`, or `turbo_percent`).
        field: &'static str,
        /// Rejected percentage value.
        value: u16,
    },
    /// Locale text field (`time_zone` or `device_name`) was empty, padded, too long, or had control/separator characters.
    InvalidLocaleField(&'static str),
}

impl fmt::Display for DisplayConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidToken { kind, token } => write!(f, "invalid {kind} token `{token}`"),
            Self::InvalidSourceExtent(ext) => {
                write!(f, "invalid source extent {}x{}", ext.width, ext.height)
            }
            Self::InvalidDestinationExtent(ext) => {
                write!(f, "invalid destination extent {}x{}", ext.width, ext.height)
            }
            Self::InvalidSharpnessPercent(pct) => {
                write!(
                    f,
                    "sharpness percent {pct} exceeds maximum {MAX_FSR_SHARPNESS_PERCENT}"
                )
            }
            Self::InvalidSpeedPercent { field, value } => {
                write!(
                    f,
                    "speed limiter `{field}` value {value}% outside {MIN_SPEED_PERCENT}..={MAX_SPEED_PERCENT}"
                )
            }
            Self::InvalidLocaleField(field) => {
                write!(f, "invalid system locale field `{field}`")
            }
        }
    }
}

impl Error for DisplayConfigError {}

/// Post-process anti-aliasing pass applied before presentation scaling.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentAaMode {
    /// No post-process anti-aliasing pass.
    #[default]
    None,
    /// Fast Approximate Anti-Aliasing (1 pass).
    Fxaa,
    /// Subpixel Morphological Anti-Aliasing (single-pass `SmaaLuma`).
    Smaa,
}

/// Static declarative metadata describing a [`PresentAaMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentAaSpec {
    /// Mode described by this table entry.
    pub mode: PresentAaMode,
    /// Human-readable label for frontends and diagnostics.
    pub display_name: &'static str,
    /// Number of GPU passes required (`0` for `None`).
    pub pass_count: u8,
    /// Whether this pass requires linear texture filtering on its input.
    pub requires_linear_filtering: bool,
}

const PRESENT_AA_SPEC_NONE: PresentAaSpec = PresentAaSpec {
    mode: PresentAaMode::None,
    display_name: "None",
    pass_count: 0,
    requires_linear_filtering: false,
};
const PRESENT_AA_SPEC_FXAA: PresentAaSpec = PresentAaSpec {
    mode: PresentAaMode::Fxaa,
    display_name: "FXAA",
    pass_count: 1,
    requires_linear_filtering: true,
};
/// Single-pass luma edge-guided anti-aliasing (`SmaaLuma` in `present_passes.rs`).
const PRESENT_AA_SPEC_SMAA: PresentAaSpec = PresentAaSpec {
    mode: PresentAaMode::Smaa,
    display_name: "SMAA",
    pass_count: 1,
    requires_linear_filtering: true,
};

impl PresentAaMode {
    /// Every declared [`PresentAaMode`] in declaration order.
    pub const ALL: &'static [Self] = &[Self::None, Self::Fxaa, Self::Smaa];

    /// Static declarative specification table aligned 1:1 with [`Self::ALL`].
    pub const SPECS: &'static [PresentAaSpec] = &[
        PRESENT_AA_SPEC_NONE,
        PRESENT_AA_SPEC_FXAA,
        PRESENT_AA_SPEC_SMAA,
    ];

    /// Returns the static declarative [`PresentAaSpec`] for this mode.
    #[must_use]
    pub const fn spec(self) -> &'static PresentAaSpec {
        match self {
            Self::None => &PRESENT_AA_SPEC_NONE,
            Self::Fxaa => &PRESENT_AA_SPEC_FXAA,
            Self::Smaa => &PRESENT_AA_SPEC_SMAA,
        }
    }

    /// Canonical lowercase token for this anti-aliasing mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fxaa => "fxaa",
            Self::Smaa => "smaa",
        }
    }
}

impl fmt::Display for PresentAaMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for PresentAaMode {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "present_aa",
                token: String::from(s),
            })
    }
}

/// Internal 3D rendering resolution scale factor (`0.5x`..`4x`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResolutionScale {
    /// Half internal resolution (`0.5x`, 1/2).
    Half,
    /// Three-quarter internal resolution (`0.75x`, 3/4).
    ThreeQuarter,
    /// Native guest resolution (`1x`, 1/1).
    #[default]
    Native,
    /// One-and-a-half internal resolution (`1.5x`, 3/2).
    OneAndHalf,
    /// Double internal resolution (`2x`, 2/1).
    Double,
    /// Triple internal resolution (`3x`, 3/1).
    Triple,
    /// Quadruple internal resolution (`4x`, 4/1).
    Quadruple,
}

/// Static declarative metadata describing a [`ResolutionScale`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ResolutionScaleSpec {
    /// Scale described by this table entry.
    pub scale: ResolutionScale,
    /// Human-readable label for frontends and diagnostics.
    pub display_name: &'static str,
    /// Rational scale numerator (`>= 1`).
    pub numerator: u32,
    /// Rational scale denominator (`>= 1`).
    pub denominator: u32,
}

const RES_SCALE_SPEC_HALF: ResolutionScaleSpec = ResolutionScaleSpec {
    scale: ResolutionScale::Half,
    display_name: "0.5x",
    numerator: 1,
    denominator: 2,
};
const RES_SCALE_SPEC_THREE_QUARTER: ResolutionScaleSpec = ResolutionScaleSpec {
    scale: ResolutionScale::ThreeQuarter,
    display_name: "0.75x",
    numerator: 3,
    denominator: 4,
};
const RES_SCALE_SPEC_NATIVE: ResolutionScaleSpec = ResolutionScaleSpec {
    scale: ResolutionScale::Native,
    display_name: "1x",
    numerator: 1,
    denominator: 1,
};
const RES_SCALE_SPEC_ONE_AND_HALF: ResolutionScaleSpec = ResolutionScaleSpec {
    scale: ResolutionScale::OneAndHalf,
    display_name: "1.5x",
    numerator: 3,
    denominator: 2,
};
const RES_SCALE_SPEC_DOUBLE: ResolutionScaleSpec = ResolutionScaleSpec {
    scale: ResolutionScale::Double,
    display_name: "2x",
    numerator: 2,
    denominator: 1,
};
const RES_SCALE_SPEC_TRIPLE: ResolutionScaleSpec = ResolutionScaleSpec {
    scale: ResolutionScale::Triple,
    display_name: "3x",
    numerator: 3,
    denominator: 1,
};
const RES_SCALE_SPEC_QUADRUPLE: ResolutionScaleSpec = ResolutionScaleSpec {
    scale: ResolutionScale::Quadruple,
    display_name: "4x",
    numerator: 4,
    denominator: 1,
};

impl ResolutionScale {
    /// Every declared [`ResolutionScale`] in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Half,
        Self::ThreeQuarter,
        Self::Native,
        Self::OneAndHalf,
        Self::Double,
        Self::Triple,
        Self::Quadruple,
    ];

    /// Static declarative specification table aligned 1:1 with [`Self::ALL`].
    pub const SPECS: &'static [ResolutionScaleSpec] = &[
        RES_SCALE_SPEC_HALF,
        RES_SCALE_SPEC_THREE_QUARTER,
        RES_SCALE_SPEC_NATIVE,
        RES_SCALE_SPEC_ONE_AND_HALF,
        RES_SCALE_SPEC_DOUBLE,
        RES_SCALE_SPEC_TRIPLE,
        RES_SCALE_SPEC_QUADRUPLE,
    ];

    /// Returns the static declarative [`ResolutionScaleSpec`] for this scale.
    #[must_use]
    pub const fn spec(self) -> &'static ResolutionScaleSpec {
        match self {
            Self::Half => &RES_SCALE_SPEC_HALF,
            Self::ThreeQuarter => &RES_SCALE_SPEC_THREE_QUARTER,
            Self::Native => &RES_SCALE_SPEC_NATIVE,
            Self::OneAndHalf => &RES_SCALE_SPEC_ONE_AND_HALF,
            Self::Double => &RES_SCALE_SPEC_DOUBLE,
            Self::Triple => &RES_SCALE_SPEC_TRIPLE,
            Self::Quadruple => &RES_SCALE_SPEC_QUADRUPLE,
        }
    }

    /// Canonical lowercase token for this resolution scale.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.spec().display_name
    }

    /// Scales `native` using exact checked `u64` ceiling arithmetic (`>= 1`), failing closed on
    /// invalid zero dimensions, overflow, or any axis exceeding `max_dim`.
    pub fn scale_extent(
        self,
        native: Extent2D,
        max_dim: u32,
    ) -> Result<Extent2D, DisplayConfigError> {
        if !native.is_valid() {
            return Err(DisplayConfigError::InvalidSourceExtent(native));
        }
        if max_dim == 0 {
            return Err(DisplayConfigError::InvalidDestinationExtent(Extent2D::new(
                0, 0,
            )));
        }
        let spec = self.spec();
        let scale_axis = |dim: u32| -> Option<u32> {
            let scaled = u64::from(dim)
                .checked_mul(u64::from(spec.numerator))?
                .div_ceil(u64::from(spec.denominator));
            u32::try_from(scaled).ok()
        };
        let (Some(w), Some(h)) = (scale_axis(native.width), scale_axis(native.height)) else {
            return Err(DisplayConfigError::InvalidDestinationExtent(Extent2D::new(
                u32::MAX,
                u32::MAX,
            )));
        };
        let scaled = Extent2D::new(w, h);
        if w > max_dim || h > max_dim {
            return Err(DisplayConfigError::InvalidDestinationExtent(scaled));
        }
        Ok(scaled)
    }
}

impl fmt::Display for ResolutionScale {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ResolutionScale {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "resolution_scale",
                token: String::from(s),
            })
    }
}

/// Presentation vertical-sync mode mapped to Vulkan `VkPresentModeKHR`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VSyncMode {
    /// Standard tear-free FIFO vertical sync (`VK_PRESENT_MODE_FIFO_KHR`).
    #[default]
    Fifo,
    /// Adaptive FIFO that allows tearing on late frames (`VK_PRESENT_MODE_FIFO_RELAXED_KHR`).
    FifoRelaxed,
    /// Low-latency triple-buffered mailbox (`VK_PRESENT_MODE_MAILBOX_KHR`).
    Mailbox,
    /// Uncapped immediate presentation (`VK_PRESENT_MODE_IMMEDIATE_KHR`).
    Immediate,
}

impl VSyncMode {
    /// Every declared [`VSyncMode`] in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Fifo,
        Self::FifoRelaxed,
        Self::Mailbox,
        Self::Immediate,
    ];

    /// Canonical lowercase token for this `VSync` mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fifo => "fifo",
            Self::FifoRelaxed => "fifo_relaxed",
            Self::Mailbox => "mailbox",
            Self::Immediate => "immediate",
        }
    }
}

impl fmt::Display for VSyncMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for VSyncMode {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "vsync",
                token: String::from(s),
            })
    }
}

/// Centered integer presentation rectangle within the destination swapchain surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentRect {
    /// Horizontal offset in physical pixels from the left edge.
    pub x: i32,
    /// Vertical offset in physical pixels from the top edge.
    pub y: i32,
    /// Presented image width in physical pixels (`>= 1`).
    pub width: u32,
    /// Presented image height in physical pixels (`>= 1`).
    pub height: u32,
}

/// Aspect-ratio policy used to fit the guest framebuffer into the host swapchain surface.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AspectRatioMode {
    /// Native Switch 16:9 presentation with centered letterbox/pillarbox.
    #[default]
    Default16x9,
    /// Fill the entire destination surface without preserving aspect ratio.
    Stretch,
    /// Force 4:3 presentation with centered letterbox/pillarbox.
    Force4x3,
    /// Force 21:9 ultrawide presentation with centered letterbox/pillarbox.
    Force21x9,
    /// Force 16:10 presentation with centered letterbox/pillarbox.
    Force16x10,
}

impl AspectRatioMode {
    /// Every declared [`AspectRatioMode`] in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Default16x9,
        Self::Stretch,
        Self::Force4x3,
        Self::Force21x9,
        Self::Force16x10,
    ];

    /// Canonical lowercase token for this aspect-ratio mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Default16x9 => "default_16x9",
            Self::Stretch => "stretch",
            Self::Force4x3 => "force_4x3",
            Self::Force21x9 => "force_21x9",
            Self::Force16x10 => "force_16x10",
        }
    }

    /// Computes the centered integer [`PresentRect`] inside `dst` for a valid `src` extent.
    ///
    /// Uses exact `u128` cross-multiplication to avoid floating-point rounding drift and overflow.
    pub fn compute_present_rect(
        self,
        src: Extent2D,
        dst: Extent2D,
    ) -> Result<PresentRect, DisplayConfigError> {
        if !src.is_valid() {
            return Err(DisplayConfigError::InvalidSourceExtent(src));
        }
        if !dst.is_valid() {
            return Err(DisplayConfigError::InvalidDestinationExtent(dst));
        }

        let Some((num, den)) = self.ratio_num_den() else {
            return Ok(PresentRect {
                x: 0,
                y: 0,
                width: dst.width,
                height: dst.height,
            });
        };

        let dst_w = u128::from(dst.width);
        let dst_h = u128::from(dst.height);
        let err = || DisplayConfigError::InvalidDestinationExtent(dst);
        let lhs = dst_w.checked_mul(den).ok_or_else(err)?;
        let rhs = dst_h.checked_mul(num).ok_or_else(err)?;

        match lhs.cmp(&rhs) {
            Ordering::Greater => {
                let scaled_w = rhs.checked_div(den).ok_or_else(err)?.max(1);
                let width = u32::try_from(scaled_w).map_err(|_| err())?;
                let margin = dst.width.checked_sub(width).ok_or_else(err)?;
                let x = i32::try_from(margin / 2).map_err(|_| err())?;
                Ok(PresentRect {
                    x,
                    y: 0,
                    width,
                    height: dst.height,
                })
            }
            Ordering::Less => {
                let scaled_h = lhs.checked_div(num).ok_or_else(err)?.max(1);
                let height = u32::try_from(scaled_h).map_err(|_| err())?;
                let margin = dst.height.checked_sub(height).ok_or_else(err)?;
                let y = i32::try_from(margin / 2).map_err(|_| err())?;
                Ok(PresentRect {
                    x: 0,
                    y,
                    width: dst.width,
                    height,
                })
            }
            Ordering::Equal => Ok(PresentRect {
                x: 0,
                y: 0,
                width: dst.width,
                height: dst.height,
            }),
        }
    }

    const fn ratio_num_den(self) -> Option<(u128, u128)> {
        match self {
            Self::Default16x9 => Some((16, 9)),
            Self::Stretch => None,
            Self::Force4x3 => Some((4, 3)),
            Self::Force21x9 => Some((21, 9)),
            Self::Force16x10 => Some((16, 10)),
        }
    }
}

impl fmt::Display for AspectRatioMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AspectRatioMode {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "aspect_ratio",
                token: String::from(s),
            })
    }
}

/// Host window fullscreen presentation mode.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FullscreenMode {
    /// Standard resizable desktop window.
    #[default]
    Windowed,
    /// Borderless fullscreen window covering the monitor.
    BorderlessWindowed,
    /// Exclusive display-mode fullscreen.
    ExclusiveFullscreen,
}

impl FullscreenMode {
    /// Every declared [`FullscreenMode`] in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Windowed,
        Self::BorderlessWindowed,
        Self::ExclusiveFullscreen,
    ];

    /// Canonical lowercase token for this fullscreen mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Windowed => "windowed",
            Self::BorderlessWindowed => "borderless_windowed",
            Self::ExclusiveFullscreen => "exclusive_fullscreen",
        }
    }
}

impl fmt::Display for FullscreenMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for FullscreenMode {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "fullscreen",
                token: String::from(s),
            })
    }
}

/// Emulation frame-pacing speed limiter configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpeedLimiterConfig {
    /// Whether the speed limiter is active.
    pub enabled: bool,
    /// Normal target speed percentage (`1..=1000`, default `100`).
    pub limit_percent: u16,
    /// Slow-motion hotkey target speed percentage (`1..=1000`, default `50`).
    pub slow_percent: u16,
    /// Turbo hotkey target speed percentage (`1..=1000`, default `200`).
    pub turbo_percent: u16,
}

impl Default for SpeedLimiterConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            limit_percent: 100,
            slow_percent: 50,
            turbo_percent: 200,
        }
    }
}

impl SpeedLimiterConfig {
    /// Validates that all configured speed percentages fall within `[MIN_SPEED_PERCENT, MAX_SPEED_PERCENT]`.
    pub const fn validate(&self) -> Result<(), DisplayConfigError> {
        if self.limit_percent < MIN_SPEED_PERCENT || self.limit_percent > MAX_SPEED_PERCENT {
            return Err(DisplayConfigError::InvalidSpeedPercent {
                field: "limit_percent",
                value: self.limit_percent,
            });
        }
        if self.slow_percent < MIN_SPEED_PERCENT || self.slow_percent > MAX_SPEED_PERCENT {
            return Err(DisplayConfigError::InvalidSpeedPercent {
                field: "slow_percent",
                value: self.slow_percent,
            });
        }
        if self.turbo_percent < MIN_SPEED_PERCENT || self.turbo_percent > MAX_SPEED_PERCENT {
            return Err(DisplayConfigError::InvalidSpeedPercent {
                field: "turbo_percent",
                value: self.turbo_percent,
            });
        }
        Ok(())
    }
}

/// Unified declarative display and presentation configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DisplayConfig {
    /// Internal 3D rendering resolution scale (`0.5x`..`4x`).
    pub resolution_scale: ResolutionScale,
    /// Spatial presentation scaling filter.
    pub present_filter: PresentFilterMode,
    /// Sharpness percentage (`0..=100`) used when `present_filter.spec().supports_sharpness`.
    pub fsr_sharpness_percent: u8,
    /// Optional post-process anti-aliasing pass run before scaling.
    pub present_aa: PresentAaMode,
    /// Swapchain vertical sync mode.
    pub vsync: VSyncMode,
    /// Aspect-ratio fitting policy.
    pub aspect_ratio: AspectRatioMode,
    /// Host window fullscreen mode.
    pub fullscreen: FullscreenMode,
    /// Background clear color (`[R, G, B, A]`) for letterbox/pillarbox margins.
    pub background_rgba: [u8; 4],
    /// Frame-pacing speed limiter configuration.
    pub speed_limiter: SpeedLimiterConfig,
}

impl Default for DisplayConfig {
    fn default() -> Self {
        Self {
            resolution_scale: ResolutionScale::default(),
            present_filter: PresentFilterMode::default(),
            fsr_sharpness_percent: DEFAULT_FSR_SHARPNESS_PERCENT,
            present_aa: PresentAaMode::default(),
            vsync: VSyncMode::default(),
            aspect_ratio: AspectRatioMode::default(),
            fullscreen: FullscreenMode::default(),
            background_rgba: [0, 0, 0, 255],
            speed_limiter: SpeedLimiterConfig::default(),
        }
    }
}

impl DisplayConfig {
    /// Validates sharpness and speed-limiter bounds.
    pub const fn validate(&self) -> Result<(), DisplayConfigError> {
        if self.fsr_sharpness_percent > MAX_FSR_SHARPNESS_PERCENT {
            return Err(DisplayConfigError::InvalidSharpnessPercent(
                self.fsr_sharpness_percent,
            ));
        }
        self.speed_limiter.validate()
    }
}

/// One ordered GPU step in a planned presentation pass chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentPassStep {
    /// Post-process anti-aliasing pass (`PresentAaMode::Fxaa` or `PresentAaMode::Smaa`).
    PostAa(PresentAaMode),
    /// Spatial presentation scaling filter.
    ScaleFilter(PresentFilterMode),
    /// Spatial sharpening pass (e.g. FSR 1.0 RCAS) with `sharpness_percent` in `1..=100`.
    Sharpen {
        /// Sharpness strength percentage (`1..=100`).
        sharpness_percent: u8,
    },
}

/// Fixed-capacity inline presentation pass plan (zero heap allocations on the present hot path).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentPassChain {
    steps: [Option<PresentPassStep>; 4],
    len: u8,
    target_rect: PresentRect,
}

impl PresentPassChain {
    const fn empty(target_rect: PresentRect) -> Self {
        Self {
            steps: [None; 4],
            len: 0,
            target_rect,
        }
    }

    fn push(&mut self, step: PresentPassStep) {
        if let Some(slot) = self.steps.get_mut(usize::from(self.len)) {
            *slot = Some(step);
            self.len = self.len.saturating_add(1);
        }
    }

    /// Returns the active prefix of planned steps as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[Option<PresentPassStep>] {
        self.steps.get(..usize::from(self.len)).unwrap_or(&[])
    }

    /// Iterates over the planned [`PresentPassStep`] entries in execution order.
    pub fn iter(&self) -> impl Iterator<Item = PresentPassStep> + '_ {
        self.as_slice().iter().flatten().copied()
    }

    /// Number of planned steps (`1..=3`).
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    /// Returns `true` iff no steps are planned.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the centered destination rectangle computed for this presentation chain.
    #[must_use]
    pub const fn target_rect(&self) -> PresentRect {
        self.target_rect
    }

    /// Returns `true` if any step in this chain requires a compute pass.
    #[must_use]
    pub fn requires_compute(&self) -> bool {
        self.iter().any(|step| match step {
            PresentPassStep::PostAa(_) => false,
            PresentPassStep::ScaleFilter(mode) => mode.spec().requires_compute,
            PresentPassStep::Sharpen { .. } => true,
        })
    }

    /// Returns `true` if any step in this chain requires linear texture filtering.
    #[must_use]
    pub fn requires_linear_filtering(&self) -> bool {
        self.iter().any(|step| match step {
            PresentPassStep::PostAa(aa) => aa.spec().requires_linear_filtering,
            PresentPassStep::ScaleFilter(mode) => mode.spec().requires_linear_filtering,
            PresentPassStep::Sharpen { .. } => false,
        })
    }
}

/// Plans an ordered, allocation-free [`PresentPassChain`] from `src`, `dst`, and `config`.
pub fn plan_present_chain(
    src: Extent2D,
    dst: Extent2D,
    config: &DisplayConfig,
) -> Result<PresentPassChain, DisplayConfigError> {
    config.validate()?;
    let target_rect = config.aspect_ratio.compute_present_rect(src, dst)?;
    let mut chain = PresentPassChain::empty(target_rect);
    if config.present_aa != PresentAaMode::None {
        chain.push(PresentPassStep::PostAa(config.present_aa));
    }
    chain.push(PresentPassStep::ScaleFilter(config.present_filter));
    if config.present_filter.spec().supports_sharpness && config.fsr_sharpness_percent > 0 {
        chain.push(PresentPassStep::Sharpen {
            sharpness_percent: config.fsr_sharpness_percent,
        });
    }
    Ok(chain)
}

/// Official Switch HOS system language identifiers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SystemLanguage {
    /// Japanese (`ja`).
    Japanese,
    /// American English (`en-US`).
    #[default]
    AmericanEnglish,
    /// French (`fr`).
    French,
    /// German (`de`).
    German,
    /// Italian (`it`).
    Italian,
    /// Spanish (`es`).
    Spanish,
    /// Chinese (`zh-CN` legacy slot).
    Chinese,
    /// Korean (`ko`).
    Korean,
    /// Dutch (`nl`).
    Dutch,
    /// Portuguese (`pt`).
    Portuguese,
    /// Russian (`ru`).
    Russian,
    /// Taiwanese (`zh-TW` legacy slot).
    Taiwanese,
    /// British English (`en-GB`).
    BritishEnglish,
    /// Canadian French (`fr-CA`).
    CanadianFrench,
    /// Latin American Spanish (`es-419`).
    LatinAmericanSpanish,
    /// Simplified Chinese (`zh-Hans`).
    SimplifiedChinese,
    /// Traditional Chinese (`zh-Hant`).
    TraditionalChinese,
    /// Brazilian Portuguese (`pt-BR`).
    BrazilianPortuguese,
}

impl SystemLanguage {
    /// Every declared [`SystemLanguage`] in HOS `set:sys` index order.
    pub const ALL: &'static [Self] = &[
        Self::Japanese,
        Self::AmericanEnglish,
        Self::French,
        Self::German,
        Self::Italian,
        Self::Spanish,
        Self::Chinese,
        Self::Korean,
        Self::Dutch,
        Self::Portuguese,
        Self::Russian,
        Self::Taiwanese,
        Self::BritishEnglish,
        Self::CanadianFrench,
        Self::LatinAmericanSpanish,
        Self::SimplifiedChinese,
        Self::TraditionalChinese,
        Self::BrazilianPortuguese,
    ];

    /// Canonical lowercase token for this system language.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Japanese => "japanese",
            Self::AmericanEnglish => "american_english",
            Self::French => "french",
            Self::German => "german",
            Self::Italian => "italian",
            Self::Spanish => "spanish",
            Self::Chinese => "chinese",
            Self::Korean => "korean",
            Self::Dutch => "dutch",
            Self::Portuguese => "portuguese",
            Self::Russian => "russian",
            Self::Taiwanese => "taiwanese",
            Self::BritishEnglish => "british_english",
            Self::CanadianFrench => "canadian_french",
            Self::LatinAmericanSpanish => "latin_american_spanish",
            Self::SimplifiedChinese => "simplified_chinese",
            Self::TraditionalChinese => "traditional_chinese",
            Self::BrazilianPortuguese => "brazilian_portuguese",
        }
    }
}

impl fmt::Display for SystemLanguage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SystemLanguage {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "system_language",
                token: String::from(s),
            })
    }
}

/// Official Switch HOS console region identifiers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SystemRegion {
    /// Japan (`JPN`).
    Japan,
    /// United States / Americas (`USA`).
    #[default]
    Usa,
    /// Europe (`EUR`).
    Europe,
    /// Australia (`AUS`).
    Australia,
    /// China (`CHN`).
    China,
    /// Korea (`KOR`).
    Korea,
    /// Taiwan (`TWN`).
    Taiwan,
}

impl SystemRegion {
    /// Every declared [`SystemRegion`] in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Japan,
        Self::Usa,
        Self::Europe,
        Self::Australia,
        Self::China,
        Self::Korea,
        Self::Taiwan,
    ];

    /// Canonical lowercase token for this system region.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Japan => "japan",
            Self::Usa => "usa",
            Self::Europe => "europe",
            Self::Australia => "australia",
            Self::China => "china",
            Self::Korea => "korea",
            Self::Taiwan => "taiwan",
        }
    }
}

impl fmt::Display for SystemRegion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SystemRegion {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "system_region",
                token: String::from(s),
            })
    }
}

/// Console operation mode reported to HOS (`OperationMode`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DockedMode {
    /// Console docked (1080p TV mode).
    #[default]
    Docked,
    /// Handheld portable mode (720p).
    Handheld,
}

impl DockedMode {
    /// Every declared [`DockedMode`] in declaration order.
    pub const ALL: &'static [Self] = &[Self::Docked, Self::Handheld];

    /// Canonical lowercase token for this operation mode.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Docked => "docked",
            Self::Handheld => "handheld",
        }
    }
}

impl fmt::Display for DockedMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DockedMode {
    type Err = DisplayConfigError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .iter()
            .copied()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| DisplayConfigError::InvalidToken {
                kind: "docked_mode",
                token: String::from(s),
            })
    }
}

/// Declarative guest system locale, identity, and operation mode configuration.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SystemLocaleConfig {
    /// Guest HOS UI/title language.
    pub language: SystemLanguage,
    /// Guest HOS console region.
    pub region: SystemRegion,
    /// Time zone name (`"Auto"` or IANA identifier, `1..=64` bytes).
    pub time_zone: String,
    /// Guest console device nickname (`1..=64` bytes).
    pub device_name: String,
    /// Console operation mode (`Docked` or `Handheld`).
    pub docked_mode: DockedMode,
    /// Nickname of the emulated user account (`1..=32` UTF-8 bytes, the size of
    /// `nn::account::ProfileBase::nickname`).
    pub profile_name: String,
}

impl Default for SystemLocaleConfig {
    fn default() -> Self {
        Self {
            language: SystemLanguage::default(),
            region: SystemRegion::default(),
            time_zone: String::from("Auto"),
            device_name: String::from("VibeRden"),
            docked_mode: DockedMode::default(),
            profile_name: String::from(DEFAULT_PROFILE_NAME),
        }
    }
}

/// Default nickname of the emulated user account.
pub const DEFAULT_PROFILE_NAME: &str = "VibeRden";
/// Largest nickname in bytes (`nn::account::ProfileBase::nickname` is `0x20` bytes, NUL padded).
pub const MAX_PROFILE_NAME_BYTES: usize = 0x20;

fn is_valid_locale_text(text: &str) -> bool {
    !text.trim().is_empty()
        && text == text.trim()
        && text.len() <= MAX_LOCALE_TEXT_BYTES
        && !text
            .chars()
            .any(|ch| ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}'))
}

impl SystemLocaleConfig {
    /// Validates `time_zone` and `device_name` length, trimming, and character safety.
    pub fn validate(&self) -> Result<(), DisplayConfigError> {
        if !is_valid_locale_text(&self.time_zone) {
            return Err(DisplayConfigError::InvalidLocaleField("time_zone"));
        }
        if !is_valid_locale_text(&self.device_name) {
            return Err(DisplayConfigError::InvalidLocaleField("device_name"));
        }
        if !is_valid_locale_text(&self.profile_name)
            || self.profile_name.len() > MAX_PROFILE_NAME_BYTES
        {
            return Err(DisplayConfigError::InvalidLocaleField("profile_name"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use viberden_policy::PresentFilterMode;

    use super::{
        AspectRatioMode, DEFAULT_FSR_SHARPNESS_PERCENT, DisplayConfig, DisplayConfigError,
        DockedMode, FullscreenMode, MAX_FSR_SHARPNESS_PERCENT, MAX_LOCALE_TEXT_BYTES,
        MAX_SPEED_PERCENT, MIN_SPEED_PERCENT, PresentAaMode, PresentPassStep, PresentRect,
        ResolutionScale, SpeedLimiterConfig, SystemLanguage, SystemLocaleConfig, SystemRegion,
        VSyncMode, plan_present_chain,
    };
    use crate::surface::Extent2D;

    #[test]
    fn enum_tokens_specs_and_display_round_trip() {
        assert_eq!(PresentAaMode::default(), PresentAaMode::None);
        assert_eq!(PresentAaMode::SPECS.len(), PresentAaMode::ALL.len());
        for (idx, &mode) in PresentAaMode::ALL.iter().enumerate() {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(PresentAaMode::from_str(mode.as_str()), Ok(mode));
            let spec = mode.spec();
            assert_eq!(spec, &PresentAaMode::SPECS[idx]);
            assert_eq!(spec.mode, mode);
            assert_ne!(spec.display_name, "");
        }
        assert_eq!(PresentAaMode::None.spec().pass_count, 0);
        assert!(!PresentAaMode::None.spec().requires_linear_filtering);
        assert_eq!(PresentAaMode::Fxaa.spec().pass_count, 1);
        assert!(PresentAaMode::Fxaa.spec().requires_linear_filtering);
        assert_eq!(PresentAaMode::Smaa.spec().pass_count, 1);
        assert!(PresentAaMode::Smaa.spec().requires_linear_filtering);
        assert_eq!(
            PresentAaMode::from_str("bogus"),
            Err(DisplayConfigError::InvalidToken {
                kind: "present_aa",
                token: String::from("bogus"),
            })
        );

        assert_eq!(VSyncMode::default(), VSyncMode::Fifo);
        for &mode in VSyncMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(VSyncMode::from_str(mode.as_str()), Ok(mode));
        }
        assert!(matches!(
            VSyncMode::from_str("bogus"),
            Err(DisplayConfigError::InvalidToken { kind: "vsync", .. })
        ));

        assert_eq!(AspectRatioMode::default(), AspectRatioMode::Default16x9);
        for &mode in AspectRatioMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(AspectRatioMode::from_str(mode.as_str()), Ok(mode));
        }
        assert!(matches!(
            AspectRatioMode::from_str("bogus"),
            Err(DisplayConfigError::InvalidToken {
                kind: "aspect_ratio",
                ..
            })
        ));

        assert_eq!(FullscreenMode::default(), FullscreenMode::Windowed);
        for &mode in FullscreenMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(FullscreenMode::from_str(mode.as_str()), Ok(mode));
        }
        assert!(matches!(
            FullscreenMode::from_str("bogus"),
            Err(DisplayConfigError::InvalidToken {
                kind: "fullscreen",
                ..
            })
        ));
    }

    #[test]
    fn compute_present_rect_handles_letterbox_pillarbox_stretch_and_invalid_extents() {
        let src = Extent2D::new(1280, 720);

        // Exact 16:9 fit.
        assert_eq!(
            AspectRatioMode::Default16x9.compute_present_rect(src, Extent2D::new(1920, 1080)),
            Ok(PresentRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            })
        );

        // Pillarbox: 2560x1080 (ultrawide dst) with 16:9 target -> 1920x1080 centered at x=320.
        assert_eq!(
            AspectRatioMode::Default16x9.compute_present_rect(src, Extent2D::new(2560, 1080)),
            Ok(PresentRect {
                x: 320,
                y: 0,
                width: 1920,
                height: 1080,
            })
        );

        // Letterbox: 1280x960 (4:3 dst) with 16:9 target -> 1280x720 centered at y=120.
        assert_eq!(
            AspectRatioMode::Default16x9.compute_present_rect(src, Extent2D::new(1280, 960)),
            Ok(PresentRect {
                x: 0,
                y: 120,
                width: 1280,
                height: 720,
            })
        );

        // Stretch fills full destination regardless of aspect.
        assert_eq!(
            AspectRatioMode::Stretch.compute_present_rect(src, Extent2D::new(2560, 1080)),
            Ok(PresentRect {
                x: 0,
                y: 0,
                width: 2560,
                height: 1080,
            })
        );

        // Force4x3 inside 1920x1080 -> 1440x1080 centered at x=240.
        assert_eq!(
            AspectRatioMode::Force4x3.compute_present_rect(src, Extent2D::new(1920, 1080)),
            Ok(PresentRect {
                x: 240,
                y: 0,
                width: 1440,
                height: 1080,
            })
        );

        // Force21x9 inside 2100x1080 -> 2100x900 centered at y=90.
        assert_eq!(
            AspectRatioMode::Force21x9.compute_present_rect(src, Extent2D::new(2100, 1080)),
            Ok(PresentRect {
                x: 0,
                y: 90,
                width: 2100,
                height: 900,
            })
        );

        // Force16x10 inside 1920x1080 -> 1728x1080 centered at x=96.
        assert_eq!(
            AspectRatioMode::Force16x10.compute_present_rect(src, Extent2D::new(1920, 1080)),
            Ok(PresentRect {
                x: 96,
                y: 0,
                width: 1728,
                height: 1080,
            })
        );

        // Reject zero source or destination extents.
        assert_eq!(
            AspectRatioMode::Default16x9
                .compute_present_rect(Extent2D::new(0, 720), Extent2D::new(1920, 1080)),
            Err(DisplayConfigError::InvalidSourceExtent(Extent2D::new(
                0, 720
            )))
        );
        assert_eq!(
            AspectRatioMode::Default16x9.compute_present_rect(src, Extent2D::new(1920, 0)),
            Err(DisplayConfigError::InvalidDestinationExtent(Extent2D::new(
                1920, 0
            )))
        );
    }

    #[test]
    fn display_config_validation_and_present_pass_chain_planning() {
        let src = Extent2D::new(1280, 720);
        let dst = Extent2D::new(1920, 1080);

        let default_cfg = DisplayConfig::default();
        assert_eq!(default_cfg.resolution_scale, ResolutionScale::Native);
        assert_eq!(
            default_cfg.fsr_sharpness_percent,
            DEFAULT_FSR_SHARPNESS_PERCENT
        );
        assert_eq!(default_cfg.background_rgba, [0, 0, 0, 255]);
        assert!(default_cfg.speed_limiter.enabled);
        assert_eq!(default_cfg.speed_limiter.limit_percent, 100);
        assert_eq!(default_cfg.speed_limiter.slow_percent, 50);
        assert_eq!(default_cfg.speed_limiter.turbo_percent, 200);
        assert_eq!(default_cfg.validate(), Ok(()));

        let empty_chain = super::PresentPassChain::empty(PresentRect {
            x: 0,
            y: 0,
            width: 1,
            height: 1,
        });
        assert!(empty_chain.is_empty());
        assert_eq!(empty_chain.len(), 0);

        // Default Bilinear + No AA -> 1 step, no compute, linear filtering required.
        let chain_default = plan_present_chain(src, dst, &default_cfg).unwrap();
        assert!(!chain_default.is_empty());
        assert_eq!(chain_default.len(), 1);
        assert_eq!(chain_default.as_slice().len(), 1);
        assert_eq!(
            chain_default.iter().collect::<Vec<_>>(),
            vec![PresentPassStep::ScaleFilter(PresentFilterMode::Bilinear)]
        );
        assert!(!chain_default.requires_compute());
        assert!(chain_default.requires_linear_filtering());
        assert_eq!(
            chain_default.target_rect(),
            PresentRect {
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
            }
        );

        // Nearest + No AA -> neither compute nor linear filtering.
        let nearest_cfg = DisplayConfig {
            present_filter: PresentFilterMode::Nearest,
            ..default_cfg
        };
        let chain_nearest = plan_present_chain(src, dst, &nearest_cfg).unwrap();
        assert!(!chain_nearest.requires_compute());
        assert!(!chain_nearest.requires_linear_filtering());

        // Nearest + FXAA -> linear filtering required due to FXAA, still no compute.
        let fxaa_nearest = DisplayConfig {
            present_filter: PresentFilterMode::Nearest,
            present_aa: PresentAaMode::Fxaa,
            ..default_cfg
        };
        let chain_fxaa = plan_present_chain(src, dst, &fxaa_nearest).unwrap();
        assert_eq!(
            chain_fxaa.iter().collect::<Vec<_>>(),
            vec![
                PresentPassStep::PostAa(PresentAaMode::Fxaa),
                PresentPassStep::ScaleFilter(PresentFilterMode::Nearest),
            ]
        );
        assert!(!chain_fxaa.requires_compute());
        assert!(chain_fxaa.requires_linear_filtering());

        // FSR1 + SMAA + sharpness > 0 -> 3 steps including Sharpen, compute + linear required.
        let fsr_cfg = DisplayConfig {
            present_filter: PresentFilterMode::Fsr1,
            present_aa: PresentAaMode::Smaa,
            fsr_sharpness_percent: 75,
            ..default_cfg
        };
        let chain_fsr = plan_present_chain(src, dst, &fsr_cfg).unwrap();
        assert_eq!(chain_fsr.len(), 3);
        assert_eq!(
            chain_fsr.iter().collect::<Vec<_>>(),
            vec![
                PresentPassStep::PostAa(PresentAaMode::Smaa),
                PresentPassStep::ScaleFilter(PresentFilterMode::Fsr1),
                PresentPassStep::Sharpen {
                    sharpness_percent: 75,
                },
            ]
        );
        assert!(chain_fsr.requires_compute());
        assert!(chain_fsr.requires_linear_filtering());

        // FSR1 with sharpness == 0 omits Sharpen step, still requires compute.
        let fsr_no_sharp = DisplayConfig {
            present_filter: PresentFilterMode::Fsr1,
            fsr_sharpness_percent: 0,
            ..default_cfg
        };
        let chain_fsr_no_sharp = plan_present_chain(src, dst, &fsr_no_sharp).unwrap();
        assert_eq!(
            chain_fsr_no_sharp.iter().collect::<Vec<_>>(),
            vec![PresentPassStep::ScaleFilter(PresentFilterMode::Fsr1)]
        );
        assert!(chain_fsr_no_sharp.requires_compute());
    }

    #[test]
    fn display_config_validation_enforces_sharpness_and_speed_bounds() {
        let src = Extent2D::new(1280, 720);
        let dst = Extent2D::new(1920, 1080);
        let default_cfg = DisplayConfig::default();

        // Exact boundary values (MIN and MAX for every field) pass validation.
        let boundary_min = DisplayConfig {
            fsr_sharpness_percent: MAX_FSR_SHARPNESS_PERCENT,
            speed_limiter: SpeedLimiterConfig {
                enabled: false,
                limit_percent: MIN_SPEED_PERCENT,
                slow_percent: MIN_SPEED_PERCENT,
                turbo_percent: MIN_SPEED_PERCENT,
            },
            ..default_cfg
        };
        assert_eq!(boundary_min.validate(), Ok(()));
        let boundary_max = DisplayConfig {
            speed_limiter: SpeedLimiterConfig {
                enabled: true,
                limit_percent: MAX_SPEED_PERCENT,
                slow_percent: MAX_SPEED_PERCENT,
                turbo_percent: MAX_SPEED_PERCENT,
            },
            ..default_cfg
        };
        assert_eq!(boundary_max.validate(), Ok(()));

        // Out-of-bounds sharpness and speed values fail closed.
        let bad_sharp = DisplayConfig {
            fsr_sharpness_percent: MAX_FSR_SHARPNESS_PERCENT + 1,
            ..default_cfg
        };
        assert_eq!(
            plan_present_chain(src, dst, &bad_sharp),
            Err(DisplayConfigError::InvalidSharpnessPercent(101))
        );

        for (limiter, field, value) in [
            (
                SpeedLimiterConfig {
                    limit_percent: 0,
                    ..SpeedLimiterConfig::default()
                },
                "limit_percent",
                0,
            ),
            (
                SpeedLimiterConfig {
                    limit_percent: MAX_SPEED_PERCENT + 1,
                    ..SpeedLimiterConfig::default()
                },
                "limit_percent",
                1001,
            ),
            (
                SpeedLimiterConfig {
                    slow_percent: 0,
                    ..SpeedLimiterConfig::default()
                },
                "slow_percent",
                0,
            ),
            (
                SpeedLimiterConfig {
                    slow_percent: MAX_SPEED_PERCENT + 1,
                    ..SpeedLimiterConfig::default()
                },
                "slow_percent",
                1001,
            ),
            (
                SpeedLimiterConfig {
                    turbo_percent: 0,
                    ..SpeedLimiterConfig::default()
                },
                "turbo_percent",
                0,
            ),
            (
                SpeedLimiterConfig {
                    turbo_percent: MAX_SPEED_PERCENT + 1,
                    ..SpeedLimiterConfig::default()
                },
                "turbo_percent",
                1001,
            ),
        ] {
            let cfg = DisplayConfig {
                speed_limiter: limiter,
                ..default_cfg
            };
            assert_eq!(
                cfg.validate(),
                Err(DisplayConfigError::InvalidSpeedPercent { field, value })
            );
        }
    }

    #[test]
    fn system_locale_config_enums_and_validation() {
        assert_eq!(SystemLanguage::default(), SystemLanguage::AmericanEnglish);
        assert_eq!(SystemLanguage::ALL.len(), 18);
        for &lang in SystemLanguage::ALL {
            assert_eq!(lang.to_string(), lang.as_str());
            assert_eq!(SystemLanguage::from_str(lang.as_str()), Ok(lang));
        }
        assert!(matches!(
            SystemLanguage::from_str("klingon"),
            Err(DisplayConfigError::InvalidToken {
                kind: "system_language",
                ..
            })
        ));

        assert_eq!(SystemRegion::default(), SystemRegion::Usa);
        assert_eq!(SystemRegion::ALL.len(), 7);
        for &region in SystemRegion::ALL {
            assert_eq!(region.to_string(), region.as_str());
            assert_eq!(SystemRegion::from_str(region.as_str()), Ok(region));
        }
        assert!(matches!(
            SystemRegion::from_str("mars"),
            Err(DisplayConfigError::InvalidToken {
                kind: "system_region",
                ..
            })
        ));

        assert_eq!(DockedMode::default(), DockedMode::Docked);
        for &mode in DockedMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(DockedMode::from_str(mode.as_str()), Ok(mode));
        }
        assert!(matches!(
            DockedMode::from_str("tabletop"),
            Err(DisplayConfigError::InvalidToken {
                kind: "docked_mode",
                ..
            })
        ));

        let valid = SystemLocaleConfig::default();
        assert_eq!(valid.time_zone, "Auto");
        assert_eq!(valid.device_name, "VibeRden");
        assert_eq!(valid.validate(), Ok(()));

        let exact_max = "a".repeat(MAX_LOCALE_TEXT_BYTES);
        let max_cfg = SystemLocaleConfig {
            time_zone: exact_max.clone(),
            device_name: exact_max,
            ..valid.clone()
        };
        assert_eq!(max_cfg.validate(), Ok(()));

        let too_long = "a".repeat(MAX_LOCALE_TEXT_BYTES + 1);
        for bad in [
            "",
            "  ",
            " Auto",
            "Auto ",
            "bad\nzone",
            "bad\u{2028}zone",
            "bad\u{2029}zone",
            too_long.as_str(),
        ] {
            let bad_tz = SystemLocaleConfig {
                time_zone: String::from(bad),
                ..valid.clone()
            };
            assert_eq!(
                bad_tz.validate(),
                Err(DisplayConfigError::InvalidLocaleField("time_zone"))
            );
            let bad_dev = SystemLocaleConfig {
                device_name: String::from(bad),
                ..valid.clone()
            };
            assert_eq!(
                bad_dev.validate(),
                Err(DisplayConfigError::InvalidLocaleField("device_name"))
            );
        }

        // Exercise Display formatting for all DisplayConfigError variants.
        for err in [
            DisplayConfigError::InvalidToken {
                kind: "vsync",
                token: String::from("x"),
            },
            DisplayConfigError::InvalidSourceExtent(Extent2D::new(0, 1)),
            DisplayConfigError::InvalidDestinationExtent(Extent2D::new(1, 0)),
            DisplayConfigError::InvalidSharpnessPercent(101),
            DisplayConfigError::InvalidSpeedPercent {
                field: "limit_percent",
                value: 0,
            },
            DisplayConfigError::InvalidLocaleField("time_zone"),
        ] {
            assert_ne!(err.to_string(), "");
        }
    }

    #[test]
    fn w27a_resolution_scale_specs_parsing_and_extent_bounds() {
        assert_eq!(ResolutionScale::ALL.len(), 7);
        assert_eq!(ResolutionScale::SPECS.len(), ResolutionScale::ALL.len());
        assert_eq!(ResolutionScale::default(), ResolutionScale::Native);

        for (scale, spec) in ResolutionScale::ALL
            .iter()
            .copied()
            .zip(ResolutionScale::SPECS.iter())
        {
            assert_eq!(scale.spec(), spec);
            assert_eq!(spec.scale, scale);
            assert_eq!(scale.as_str(), spec.display_name);
            assert_eq!(scale.to_string(), scale.as_str());
            assert_eq!(scale.as_str().parse::<ResolutionScale>(), Ok(scale));
        }

        assert_eq!(
            "5x".parse::<ResolutionScale>(),
            Err(DisplayConfigError::InvalidToken {
                kind: "resolution_scale",
                token: String::from("5x")
            })
        );

        let hd = Extent2D::new(1280, 720);
        assert_eq!(
            ResolutionScale::Half.scale_extent(hd, 8192),
            Ok(Extent2D::new(640, 360))
        );
        assert_eq!(
            ResolutionScale::ThreeQuarter.scale_extent(hd, 8192),
            Ok(Extent2D::new(960, 540))
        );
        assert_eq!(
            ResolutionScale::Native.scale_extent(hd, 8192),
            Ok(Extent2D::new(1280, 720))
        );
        assert_eq!(
            ResolutionScale::OneAndHalf.scale_extent(hd, 8192),
            Ok(Extent2D::new(1920, 1080))
        );
        assert_eq!(
            ResolutionScale::Double.scale_extent(hd, 8192),
            Ok(Extent2D::new(2560, 1440))
        );
        assert_eq!(
            ResolutionScale::Triple.scale_extent(hd, 8192),
            Ok(Extent2D::new(3840, 2160))
        );
        assert_eq!(
            ResolutionScale::Quadruple.scale_extent(hd, 8192),
            Ok(Extent2D::new(5120, 2880))
        );

        // Odd/tiny dimensions round up cleanly (never 0).
        assert_eq!(
            ResolutionScale::Half.scale_extent(Extent2D::new(1, 3), 16),
            Ok(Extent2D::new(1, 2))
        );

        // Exact max_dim boundary passes on both axes; max_dim - 1 fails closed on either axis.
        assert_eq!(
            ResolutionScale::Double.scale_extent(Extent2D::new(100, 50), 200),
            Ok(Extent2D::new(200, 100))
        );
        assert_eq!(
            ResolutionScale::Double.scale_extent(Extent2D::new(50, 100), 200),
            Ok(Extent2D::new(100, 200))
        );
        assert_eq!(
            ResolutionScale::Double.scale_extent(Extent2D::new(100, 50), 199),
            Err(DisplayConfigError::InvalidDestinationExtent(Extent2D::new(
                200, 100
            )))
        );
        assert_eq!(
            ResolutionScale::Double.scale_extent(Extent2D::new(50, 100), 199),
            Err(DisplayConfigError::InvalidDestinationExtent(Extent2D::new(
                100, 200
            )))
        );

        // Zero source extent, zero max_dim, and u32 overflow fail closed.
        assert_eq!(
            ResolutionScale::Native.scale_extent(Extent2D::new(0, 720), 4096),
            Err(DisplayConfigError::InvalidSourceExtent(Extent2D::new(
                0, 720
            )))
        );
        assert_eq!(
            ResolutionScale::Native.scale_extent(Extent2D::new(1280, 0), 4096),
            Err(DisplayConfigError::InvalidSourceExtent(Extent2D::new(
                1280, 0
            )))
        );
        assert_eq!(
            ResolutionScale::Native.scale_extent(hd, 0),
            Err(DisplayConfigError::InvalidDestinationExtent(Extent2D::new(
                0, 0
            )))
        );
        assert_eq!(
            ResolutionScale::Quadruple.scale_extent(Extent2D::new(u32::MAX, 1), u32::MAX),
            Err(DisplayConfigError::InvalidDestinationExtent(Extent2D::new(
                u32::MAX,
                u32::MAX
            )))
        );
    }
}
