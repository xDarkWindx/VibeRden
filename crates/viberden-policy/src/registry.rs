//! Derived unified policy registry, resolution engine, safe downgrades, and log formatting.
//!
//! Enforces `docs/architecture.md` §10.1 and §10.2:
//! - Policies are declared once via [`define_policy_ids!`] — counts, lookup, and exhaustive storage
//!   are derived automatically (never counted by hand).
//! - Precedence is strictly `Default -> TitleProfile -> EnvOrCli`.
//! - Automatic changes move strictly toward `Exact` (`SafeDowngrade`), never toward relaxed modes.
//! - [`read_env_policy`] is the sole authorized production reader of `VIBERDEN_POLICY`.

use std::collections::BTreeSet;
use std::fmt::{self, Write as _};
use std::num::NonZeroU64;

use crate::experiments::{RETIRED_KEY_NAMES, find_experiment};
use crate::presets::FAST_PRESET;
use crate::spec::{
    ModeKind, PolicyBoundary, PolicyModeSpec, PolicyOrigin, PolicyProblem, PolicyRequirement,
    PolicySpec, ProblemSeverity,
};

/// Canonical environment variable carrying comma-separated `policy=mode` overrides.
pub const ENV_POLICY_VAR: &str = "VIBERDEN_POLICY";

const FNV1A_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;

const CPU_BACKEND_EXACT: PolicyModeSpec = PolicyModeSpec::exact("interp");
const CPU_BACKEND_SPEC: PolicySpec = PolicySpec {
    name: "cpu_backend",
    modes: &[
        CPU_BACKEND_EXACT,
        PolicyModeSpec::alternative("dynarmic-base", false),
        PolicyModeSpec::relaxed(
            "dynarmic-fast",
            "enables Vibeden dynarmic fast optimizations; verify against interp before trusting",
            None,
            false,
        ),
        PolicyModeSpec::alternative("dynarmic-arm64", false),
        PolicyModeSpec::alternative("nce", false),
        PolicyModeSpec::verify("verify-base"),
        PolicyModeSpec::verify("verify-fast"),
    ],
    default_mode: "interp",
    boundary: PolicyBoundary::Process,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: true,
};

/// Typed modes declared for `PolicyId::MemoryLayout` (`docs/architecture.md` §6.3, §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryLayoutMode {
    /// Platform-derived default (`4 GiB` on Switch 1, `12 GiB` on Switch 2).
    #[default]
    Auto,
    /// Explicit 4 GiB layout.
    Gb4,
    /// Explicit 6 GiB layout.
    Gb6,
    /// Explicit 8 GiB layout.
    Gb8,
    /// Explicit 12 GiB layout.
    Gb12,
}

impl MemoryLayoutMode {
    /// Every declared `memory_layout` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Auto, Self::Gb4, Self::Gb6, Self::Gb8, Self::Gb12];

    /// Canonical lowercase mode token matching `PolicyId::MemoryLayout`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gb4 => "4gb",
            Self::Gb6 => "6gb",
            Self::Gb8 => "8gb",
            Self::Gb12 => "12gb",
        }
    }

    /// Parses a `memory_layout` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for MemoryLayoutMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const MEMORY_LAYOUT_EXACT: PolicyModeSpec = PolicyModeSpec::exact(MemoryLayoutMode::Auto.as_str());
const MEMORY_LAYOUT_SPEC: PolicySpec = PolicySpec {
    name: "memory_layout",
    modes: &[
        MEMORY_LAYOUT_EXACT,
        PolicyModeSpec::alternative(MemoryLayoutMode::Gb4.as_str(), false),
        PolicyModeSpec::alternative(MemoryLayoutMode::Gb6.as_str(), false),
        PolicyModeSpec::alternative(MemoryLayoutMode::Gb8.as_str(), false),
        PolicyModeSpec::alternative(MemoryLayoutMode::Gb12.as_str(), false),
    ],
    default_mode: MemoryLayoutMode::Auto.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const GPU_THREADING_EXACT: PolicyModeSpec = PolicyModeSpec::exact("exact");
const GPU_THREADING_SPEC: PolicySpec = PolicySpec {
    name: "gpu_threading",
    modes: &[
        GPU_THREADING_EXACT,
        PolicyModeSpec::relaxed(
            "split",
            "runs GPU Front/Back/Render asynchronously across dedicated threads",
            None,
            false,
        ),
        PolicyModeSpec::verify("verify"),
    ],
    default_mode: "exact",
    boundary: PolicyBoundary::Session,
    requirements: &[
        PolicyRequirement {
            when_mode: "verify",
            requires_policy: "async_pipeline_compile",
            required_mode: "off",
        },
        PolicyRequirement {
            when_mode: "verify",
            requires_policy: "temporal_upscaler",
            required_mode: "off",
        },
        PolicyRequirement {
            when_mode: "verify",
            requires_policy: "frame_gen",
            required_mode: "off",
        },
    ],
    affects_shader_cache: false,
    supports_verify: true,
};

const GPU_FRONT_BACK_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const GPU_FRONT_BACK_SPEC: PolicySpec = PolicySpec {
    name: "gpu_front_back",
    modes: &[
        GPU_FRONT_BACK_EXACT,
        PolicyModeSpec::relaxed(
            "on",
            "reads the commands of the game on one thread and runs them on another; needs gpu_threading=split",
            None,
            false,
        ),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const GPU_DATA_IMAGE_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const GPU_DATA_IMAGE_SPEC: PolicySpec = PolicySpec {
    name: "gpu_data_image",
    modes: &[
        GPU_DATA_IMAGE_EXACT,
        PolicyModeSpec::relaxed(
            "on",
            "prepares the data of draws on one thread and their images on another; needs gpu_front_back=on and gpu_residency=resident",
            None,
            false,
        ),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const LIST_INDIRECT_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const LIST_INDIRECT_SPEC: PolicySpec = PolicySpec {
    name: "list_indirect",
    modes: &[
        LIST_INDIRECT_EXACT,
        PolicyModeSpec::relaxed(
            "on",
            "lets command lists that the GPU wrote reach draws and dispatches as indirect arguments, without waiting for the GPU; needs gpu_front_back=on",
            None,
            false,
        ),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const VIDEO_DECODE_EXACT: PolicyModeSpec = PolicyModeSpec::exact("call");
const VIDEO_DECODE_SPEC: PolicySpec = PolicySpec {
    name: "video_decode",
    modes: &[
        VIDEO_DECODE_EXACT,
        PolicyModeSpec::relaxed(
            "ahead",
            "decodes the movies of a game on threads of their own, so that a picture reaches its image some time after the call that asked for it, as on the console",
            None,
            false,
        ),
    ],
    default_mode: "call",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const UNMAPPED_ACCESS_EXACT: PolicyModeSpec = PolicyModeSpec::exact("stop");
const UNMAPPED_ACCESS_SPEC: PolicySpec = PolicySpec {
    name: "unmapped_access",
    modes: &[
        UNMAPPED_ACCESS_EXACT,
        PolicyModeSpec::relaxed(
            "zero",
            "a game that reads memory it never mapped gets zeros and goes on where a console ends it, so a fault of the emulator can show up later than where it happened",
            None,
            false,
        ),
    ],
    default_mode: "stop",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const GPU_CLOCK_EXACT: PolicyModeSpec = PolicyModeSpec::exact("driver");
const GPU_CLOCK_SPEC: PolicySpec = PolicySpec {
    name: "gpu_clock",
    modes: &[
        GPU_CLOCK_EXACT,
        PolicyModeSpec::relaxed(
            "held",
            "keeps a small dispatch running on the card while the game sends work, so that the driver does not lower its clock between two bursts; the card draws more power",
            None,
            false,
        ),
    ],
    default_mode: "driver",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const UNGATED_INLINE_WRITES_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const UNGATED_INLINE_WRITES_SPEC: PolicySpec = PolicySpec {
    name: "ungated_inline_writes",
    modes: &[
        UNGATED_INLINE_WRITES_EXACT,
        PolicyModeSpec::relaxed(
            "on",
            "lets inline GPU writes to pages that no cache watches and no producer holds go without the coherence gate; needs gpu_front_back=on",
            None,
            false,
        ),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::ReadTrap` (`docs/architecture.md` §7.2, §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadTrapMode {
    /// Exact reference mode: arms only `Producer` pages (`read_trap=owner`).
    #[default]
    Owner,
    /// Verification oracle mode: compares guest RAM against shadow resources (`read_trap=verify`).
    Verify,
}

impl ReadTrapMode {
    /// Every declared `read_trap` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Owner, Self::Verify];

    /// Canonical lowercase mode token matching `PolicyId::ReadTrap`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Owner => "owner",
            Self::Verify => "verify",
        }
    }

    /// Parses a `read_trap` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }

    /// Extracts [`ReadTrapMode`] from a resolved session [`PolicySet`].
    #[must_use]
    pub fn from_policy(policies: &PolicySet) -> Self {
        policies.read_trap_mode()
    }
}

impl fmt::Display for ReadTrapMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const READ_TRAP_EXACT: PolicyModeSpec = PolicyModeSpec::exact(ReadTrapMode::Owner.as_str());
const READ_TRAP_SPEC: PolicySpec = PolicySpec {
    name: "read_trap",
    modes: &[
        READ_TRAP_EXACT,
        PolicyModeSpec::verify(ReadTrapMode::Verify.as_str()),
    ],
    default_mode: ReadTrapMode::Owner.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: true,
};

const SHADER_UNKNOWN_OPCODE_EXACT: PolicyModeSpec = PolicyModeSpec::exact("reject");
const SHADER_UNKNOWN_OPCODE_SPEC: PolicySpec = PolicySpec {
    name: "shader_unknown_opcode",
    modes: &[
        SHADER_UNKNOWN_OPCODE_EXACT,
        PolicyModeSpec::relaxed(
            "zero_nop",
            "replaces unsupported shader opcodes with zero/nop instead of rejecting the program",
            None,
            false,
        ),
    ],
    default_mode: "reject",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: true,
    supports_verify: false,
};

const ASYNC_PIPELINE_COMPILE_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const ASYNC_PIPELINE_COMPILE_SPEC: PolicySpec = PolicySpec {
    name: "async_pipeline_compile",
    modes: &[
        ASYNC_PIPELINE_COMPILE_EXACT,
        PolicyModeSpec::relaxed(
            "graphics",
            "compiles graphics pipelines in background, using a validated equivalent variant or waiting on the specific key at draw time (never drops draws or dispatches)",
            None,
            false,
        ),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const TEMPORAL_UPSCALER_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const TEMPORAL_UPSCALER_SPEC: PolicySpec = PolicySpec {
    name: "temporal_upscaler",
    modes: &[
        TEMPORAL_UPSCALER_EXACT,
        PolicyModeSpec::relaxed(
            "fsr31",
            "replaces native temporal pass with AMD FSR 3.1 compute upscaler",
            None,
            false,
        ),
        PolicyModeSpec::relaxed(
            "fsr4",
            "replaces native temporal pass with AMD FSR 4.0 runtime upscaler (falls back on black/NaN probe)",
            None,
            false,
        ),
        PolicyModeSpec::relaxed(
            "dlss",
            "replaces native temporal pass with NVIDIA DLSS via Streamline runtime",
            None,
            false,
        ),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::PresentFilter` (`docs/architecture.md` §8.4, §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentFilterMode {
    /// Hardware linear interpolation (`VK_FILTER_LINEAR`, default exact present filter).
    #[default]
    Bilinear,
    /// Nearest-neighbor point sampling (`VK_FILTER_NEAREST`).
    Nearest,
    /// Bicubic resampling filter.
    Bicubic,
    /// Lanczos resampling filter.
    Lanczos,
    /// Edge-preserving `ScaleForce` resampling filter.
    ScaleForce,
    /// AMD FSR 1.0 spatial edge-adaptive upscaler (EASU + RCAS).
    Fsr1,
}

/// Static declarative metadata describing a [`PresentFilterMode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentFilterSpec {
    /// Mode described by this table entry.
    pub mode: PresentFilterMode,
    /// Human-readable filter label for diagnostics and frontends.
    pub display_name: &'static str,
    /// Number of GPU passes required to apply this filter (`>= 1`).
    pub pass_count: u8,
    /// Whether this filter accepts a configurable sharpness parameter.
    pub supports_sharpness: bool,
    /// Whether this filter requires a compute pass.
    pub requires_compute: bool,
    /// Whether this filter requires linear texture filtering on the source surface.
    pub requires_linear_filtering: bool,
}

impl PresentFilterMode {
    /// Every declared `present_filter` mode in declaration order.
    pub const ALL: &'static [Self] = &[
        Self::Bilinear,
        Self::Nearest,
        Self::Bicubic,
        Self::Lanczos,
        Self::ScaleForce,
        Self::Fsr1,
    ];

    /// Static declarative specification table aligned 1:1 with [`Self::ALL`].
    pub const SPECS: &'static [PresentFilterSpec] = &[
        PRESENT_FILTER_SPEC_BILINEAR,
        PRESENT_FILTER_SPEC_NEAREST,
        PRESENT_FILTER_SPEC_BICUBIC,
        PRESENT_FILTER_SPEC_LANCZOS,
        PRESENT_FILTER_SPEC_SCALEFORCE,
        PRESENT_FILTER_SPEC_FSR1,
    ];

    /// Returns the static declarative [`PresentFilterSpec`] for this mode.
    #[must_use]
    pub const fn spec(self) -> &'static PresentFilterSpec {
        match self {
            Self::Bilinear => &PRESENT_FILTER_SPEC_BILINEAR,
            Self::Nearest => &PRESENT_FILTER_SPEC_NEAREST,
            Self::Bicubic => &PRESENT_FILTER_SPEC_BICUBIC,
            Self::Lanczos => &PRESENT_FILTER_SPEC_LANCZOS,
            Self::ScaleForce => &PRESENT_FILTER_SPEC_SCALEFORCE,
            Self::Fsr1 => &PRESENT_FILTER_SPEC_FSR1,
        }
    }

    /// Canonical lowercase mode token matching `PolicyId::PresentFilter`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bilinear => "bilinear",
            Self::Nearest => "nearest",
            Self::Bicubic => "bicubic",
            Self::Lanczos => "lanczos",
            Self::ScaleForce => "scaleforce",
            Self::Fsr1 => "fsr1",
        }
    }

    /// Parses a `present_filter` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for PresentFilterMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const PRESENT_FILTER_SPEC_BILINEAR: PresentFilterSpec = PresentFilterSpec {
    mode: PresentFilterMode::Bilinear,
    display_name: "Bilinear",
    pass_count: 1,
    supports_sharpness: false,
    requires_compute: false,
    requires_linear_filtering: true,
};
const PRESENT_FILTER_SPEC_NEAREST: PresentFilterSpec = PresentFilterSpec {
    mode: PresentFilterMode::Nearest,
    display_name: "Nearest",
    pass_count: 1,
    supports_sharpness: false,
    requires_compute: false,
    requires_linear_filtering: false,
};
const PRESENT_FILTER_SPEC_BICUBIC: PresentFilterSpec = PresentFilterSpec {
    mode: PresentFilterMode::Bicubic,
    display_name: "Bicubic",
    pass_count: 1,
    supports_sharpness: false,
    requires_compute: false,
    requires_linear_filtering: true,
};
const PRESENT_FILTER_SPEC_LANCZOS: PresentFilterSpec = PresentFilterSpec {
    mode: PresentFilterMode::Lanczos,
    display_name: "Lanczos",
    pass_count: 1,
    supports_sharpness: false,
    requires_compute: false,
    requires_linear_filtering: true,
};
const PRESENT_FILTER_SPEC_SCALEFORCE: PresentFilterSpec = PresentFilterSpec {
    mode: PresentFilterMode::ScaleForce,
    display_name: "ScaleForce",
    pass_count: 1,
    supports_sharpness: false,
    requires_compute: false,
    requires_linear_filtering: true,
};
const PRESENT_FILTER_SPEC_FSR1: PresentFilterSpec = PresentFilterSpec {
    mode: PresentFilterMode::Fsr1,
    display_name: "AMD FidelityFX Super Resolution",
    pass_count: 2,
    supports_sharpness: true,
    requires_compute: true,
    requires_linear_filtering: true,
};

const PRESENT_FILTER_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(PresentFilterMode::Bilinear.as_str());
const PRESENT_FILTER_SPEC: PolicySpec = PolicySpec {
    name: "present_filter",
    modes: &[
        PRESENT_FILTER_EXACT,
        PolicyModeSpec::alternative(PresentFilterMode::Nearest.as_str(), false),
        PolicyModeSpec::alternative(PresentFilterMode::Bicubic.as_str(), false),
        PolicyModeSpec::alternative(PresentFilterMode::Lanczos.as_str(), false),
        PolicyModeSpec::alternative(PresentFilterMode::ScaleForce.as_str(), false),
        PolicyModeSpec::alternative(PresentFilterMode::Fsr1.as_str(), false),
    ],
    default_mode: PresentFilterMode::Bilinear.as_str(),
    boundary: PolicyBoundary::Quiescent,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const FRAME_GEN_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const FRAME_GEN_SPEC: PolicySpec = PolicySpec {
    name: "frame_gen",
    modes: &[
        FRAME_GEN_EXACT,
        PolicyModeSpec::relaxed(
            "optical_flow",
            "synthesizes intermediate present frames via GPU optical flow; benchmark_valid=false",
            None,
            true,
        ),
        PolicyModeSpec::relaxed(
            "fsr3_fg",
            "synthesizes intermediate frames via AMD FSR 3.1 FG; benchmark_valid=false",
            None,
            true,
        ),
        PolicyModeSpec::relaxed(
            "dlss_g",
            "synthesizes intermediate frames via NVIDIA DLSS-G; benchmark_valid=false",
            None,
            true,
        ),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Quiescent,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

const TELEMETRY_LEVEL_EXACT: PolicyModeSpec = PolicyModeSpec::exact("off");
const TELEMETRY_LEVEL_SPEC: PolicySpec = PolicySpec {
    name: "telemetry_level",
    modes: &[
        TELEMETRY_LEVEL_EXACT,
        PolicyModeSpec::alternative("frame", false),
        PolicyModeSpec::alternative("zone", true),
    ],
    default_mode: "off",
    boundary: PolicyBoundary::Quiescent,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::DetachedSurface` (`docs/architecture.md` §15, §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DetachedSurfaceMode {
    /// Pauses guest execution while no presentation surface is attached (`detached_surface=pause`).
    #[default]
    Pause,
    /// Keeps guest running and drops detached presents cleanly (`detached_surface=discard`).
    Discard,
}

impl DetachedSurfaceMode {
    /// Every declared `detached_surface` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Pause, Self::Discard];

    /// Canonical lowercase mode token matching `PolicyId::DetachedSurface`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pause => "pause",
            Self::Discard => "discard",
        }
    }

    /// Parses a `detached_surface` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for DetachedSurfaceMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const DETACHED_SURFACE_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(DetachedSurfaceMode::Pause.as_str());
const DETACHED_SURFACE_SPEC: PolicySpec = PolicySpec {
    name: "detached_surface",
    modes: &[
        DETACHED_SURFACE_EXACT,
        PolicyModeSpec::relaxed(
            DetachedSurfaceMode::Discard.as_str(),
            "keeps guest running and drops presents with counter while no presentation surface is attached",
            None,
            false,
        ),
    ],
    default_mode: DetachedSurfaceMode::Pause.as_str(),
    boundary: PolicyBoundary::Quiescent,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::DepthD24EarlyZ` (`D-W22P1-3`).
///
/// Controls how fragment shaders requesting `mandated_early_z` behave over emulated D24-via-D32
/// depth attachments (`emulated_d24_via_d32`, e.g. on AMD Vulkan drivers lacking native
/// `VK_FORMAT_D24_UNORM_S8_UINT`):
/// - `early_z_preserved` (default, `Exact`): preserves hardware `EarlyFragmentTests` semantics so
///   depth-rejected fragments never execute side effects (`ATOM`/`RED`/stores), omitting only the
///   synthetic host-side UNORM24 `FragDepth` quantization (which never existed on Maxwell hardware)
///   with an observable `[VkDepthFallback]` diagnostic and counter.
/// - `fail_on_conflict` (`Alternative`): fails pipeline compilation closed with
///   `UnsupportedDeviceFeature("maxwell3d_mandated_early_z_conflict_on_emulated_d24")` whenever
///   `emulated_d24_via_d32` collides with `mandated_early_z` on an active depth attachment.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DepthD24EarlyZMode {
    /// Preserves hardware `EarlyFragmentTests` on emulated D24-via-D32 (`depth_d24_early_z=early_z_preserved`).
    #[default]
    EarlyZPreserved,
    /// Fails closed on emulated D24-via-D32 + `mandated_early_z` conflict (`depth_d24_early_z=fail_on_conflict`).
    FailOnConflict,
}

impl DepthD24EarlyZMode {
    /// Every declared `depth_d24_early_z` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::EarlyZPreserved, Self::FailOnConflict];

    /// Canonical lowercase mode token matching `PolicyId::DepthD24EarlyZ`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EarlyZPreserved => "early_z_preserved",
            Self::FailOnConflict => "fail_on_conflict",
        }
    }

    /// Parses a `depth_d24_early_z` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for DepthD24EarlyZMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const DEPTH_D24_EARLY_Z_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(DepthD24EarlyZMode::EarlyZPreserved.as_str());
const DEPTH_D24_EARLY_Z_SPEC: PolicySpec = PolicySpec {
    name: "depth_d24_early_z",
    modes: &[
        DEPTH_D24_EARLY_Z_EXACT,
        PolicyModeSpec::alternative(DepthD24EarlyZMode::FailOnConflict.as_str(), false),
    ],
    default_mode: DepthD24EarlyZMode::EarlyZPreserved.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: true,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::GpuResidency` (`Lote 3B`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuResidencyMode {
    /// Exact reference mode (`gpu_residency=exact`).
    #[default]
    Exact,
    /// Keeps read-only textures and eligible GPU surfaces resident on device with write-epoch coherence (`gpu_residency=resident`).
    Resident,
    /// Verification oracle mode (`gpu_residency=verify`).
    Verify,
}

impl GpuResidencyMode {
    /// Every declared `gpu_residency` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Exact, Self::Resident, Self::Verify];

    /// Canonical lowercase mode token matching `PolicyId::GpuResidency`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Resident => "resident",
            Self::Verify => "verify",
        }
    }

    /// Parses a `gpu_residency` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for GpuResidencyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const GPU_RESIDENCY_EXACT: PolicyModeSpec = PolicyModeSpec::exact(GpuResidencyMode::Exact.as_str());
const GPU_RESIDENCY_SPEC: PolicySpec = PolicySpec {
    name: "gpu_residency",
    modes: &[
        GPU_RESIDENCY_EXACT,
        PolicyModeSpec::relaxed(
            GpuResidencyMode::Resident.as_str(),
            "keeps read-only textures and eligible GPU surfaces resident on device with write-epoch coherence",
            None,
            false,
        ),
        PolicyModeSpec::verify(GpuResidencyMode::Verify.as_str()),
    ],
    default_mode: GpuResidencyMode::Exact.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: true,
};

/// Typed modes declared for `PolicyId::ProducerCpuWrite` (`docs/architecture.md` §7.2 rule 2).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProducerCpuWriteMode {
    /// Exact reference mode: lands GPU producer bytes before applying a CPU write (`land-first`).
    #[default]
    LandFirst,
    /// Relaxed mode: records exact CPU-written byte spans as GPU buffer overlays without draining.
    Overlay,
}

impl ProducerCpuWriteMode {
    /// Every declared `producer_cpu_write` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::LandFirst, Self::Overlay];

    /// Canonical lowercase mode token matching `PolicyId::ProducerCpuWrite`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LandFirst => "land-first",
            Self::Overlay => "overlay",
        }
    }

    /// Parses a `producer_cpu_write` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for ProducerCpuWriteMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const PRODUCER_CPU_WRITE_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(ProducerCpuWriteMode::LandFirst.as_str());
const PRODUCER_CPU_WRITE_SPEC: PolicySpec = PolicySpec {
    name: "producer_cpu_write",
    modes: &[
        PRODUCER_CPU_WRITE_EXACT,
        PolicyModeSpec::relaxed(
            ProducerCpuWriteMode::Overlay.as_str(),
            "writes CPU stores on GPU-producer SSBO pages to guest RAM and replays exact overlay patches before GPU consumption",
            None,
            false,
        ),
    ],
    default_mode: ProducerCpuWriteMode::LandFirst.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::ReadbackEager` (`docs/architecture.md` §7.3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadbackEagerMode {
    /// Exact reference mode: initiates GPU-to-RAM readbacks strictly on demand (`off`).
    #[default]
    Off,
    /// Relaxed mode: schedules async early readbacks on ranges historically read by CPU (`history`).
    History,
}

impl ReadbackEagerMode {
    /// Every declared `readback_eager` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Off, Self::History];

    /// Canonical lowercase mode token matching `PolicyId::ReadbackEager`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::History => "history",
        }
    }

    /// Parses a `readback_eager` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for ReadbackEagerMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const READBACK_EAGER_EXACT: PolicyModeSpec = PolicyModeSpec::exact(ReadbackEagerMode::Off.as_str());
const READBACK_EAGER_SPEC: PolicySpec = PolicySpec {
    name: "readback_eager",
    modes: &[
        READBACK_EAGER_EXACT,
        PolicyModeSpec::relaxed(
            ReadbackEagerMode::History.as_str(),
            "schedules non-blocking early readbacks for GPU producer ranges previously read by the CPU",
            None,
            false,
        ),
    ],
    default_mode: ReadbackEagerMode::Off.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::StorageSpeed`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StorageSpeedMode {
    /// Reads take as long as the PC takes (`host`).
    #[default]
    Host,
    /// Reads take at least as long as from a game card (`card`), for games that only fit in memory
    /// because their files arrive slowly.
    Card,
}

impl StorageSpeedMode {
    /// Every declared `storage_speed` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Host, Self::Card];

    /// Canonical lowercase mode token matching `PolicyId::StorageSpeed`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Host => "host",
            Self::Card => "card",
        }
    }

    /// Parses a `storage_speed` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }

    /// Bytes the storage delivers per second, or `None` without a limit.
    #[must_use]
    pub const fn bytes_per_sec(self) -> Option<NonZeroU64> {
        match self {
            Self::Host => None,
            Self::Card => NonZeroU64::new(50_000_000),
        }
    }
}

impl fmt::Display for StorageSpeedMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const STORAGE_SPEED_EXACT: PolicyModeSpec = PolicyModeSpec::exact(StorageSpeedMode::Host.as_str());
const STORAGE_SPEED_SPEC: PolicySpec = PolicySpec {
    name: "storage_speed",
    modes: &[
        STORAGE_SPEED_EXACT,
        PolicyModeSpec::alternative(StorageSpeedMode::Card.as_str(), false),
    ],
    default_mode: StorageSpeedMode::Host.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::VramLimit`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VramLimitMode {
    /// All the memory of the graphics card (`off`).
    #[default]
    Off,
    /// As on a card of 12 GB (`12gb`).
    Gb12,
    /// As on a card of 8 GB (`8gb`).
    Gb8,
    /// As on a card of 6 GB (`6gb`).
    Gb6,
    /// As on a card of 4 GB (`4gb`).
    Gb4,
}

impl VramLimitMode {
    /// Every declared `vram_limit` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Off, Self::Gb12, Self::Gb8, Self::Gb6, Self::Gb4];

    /// Canonical lowercase mode token matching `PolicyId::VramLimit`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Gb12 => "12gb",
            Self::Gb8 => "8gb",
            Self::Gb6 => "6gb",
            Self::Gb4 => "4gb",
        }
    }

    /// Parses a `vram_limit` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }

    /// Bytes of the card that the emulator may use, or `None` without a limit.
    #[must_use]
    pub const fn bytes(self) -> Option<NonZeroU64> {
        match self {
            Self::Off => None,
            Self::Gb12 => NonZeroU64::new(12 << 30),
            Self::Gb8 => NonZeroU64::new(8 << 30),
            Self::Gb6 => NonZeroU64::new(6 << 30),
            Self::Gb4 => NonZeroU64::new(4 << 30),
        }
    }
}

impl fmt::Display for VramLimitMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const VRAM_LIMIT_EXACT: PolicyModeSpec = PolicyModeSpec::exact(VramLimitMode::Off.as_str());
const VRAM_LIMIT_SPEC: PolicySpec = PolicySpec {
    name: "vram_limit",
    modes: &[
        VRAM_LIMIT_EXACT,
        PolicyModeSpec::alternative(VramLimitMode::Gb12.as_str(), false),
        PolicyModeSpec::alternative(VramLimitMode::Gb8.as_str(), false),
        PolicyModeSpec::alternative(VramLimitMode::Gb6.as_str(), false),
        PolicyModeSpec::alternative(VramLimitMode::Gb4.as_str(), false),
    ],
    default_mode: VramLimitMode::Off.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::ConstantsAhead`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstantsAheadMode {
    /// The data stage reads the constants of every draw (`off`).
    #[default]
    Off,
    /// The front looks them up while the data stage is still busy with earlier commands (`on`).
    On,
    /// As `On`, and the data stage reads them too and compares (`verify`).
    Verify,
}

impl ConstantsAheadMode {
    /// Every declared `constants_ahead` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Off, Self::On, Self::Verify];

    /// Canonical lowercase mode token matching `PolicyId::ConstantsAhead`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::On => "on",
            Self::Verify => "verify",
        }
    }

    /// Parses a `constants_ahead` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for ConstantsAheadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const CONSTANTS_AHEAD_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(ConstantsAheadMode::Off.as_str());
const CONSTANTS_AHEAD_SPEC: PolicySpec = PolicySpec {
    name: "constants_ahead",
    modes: &[
        CONSTANTS_AHEAD_EXACT,
        PolicyModeSpec::alternative(ConstantsAheadMode::On.as_str(), false),
        PolicyModeSpec::verify(ConstantsAheadMode::Verify.as_str()),
    ],
    default_mode: ConstantsAheadMode::Off.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: true,
};

/// Typed modes declared for `PolicyId::GuestMemory`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GuestMemoryMode {
    /// The memory is there before the guest uses it, as on the console: a thread of the emulator
    /// touches it as soon as the guest gets it (`ahead`).
    #[default]
    Ahead,
    /// The host gives a page its backing when the guest first touches it, which stops the guest for
    /// a moment each time (`on_touch`). Saves memory of the PC, but threads that a game starts
    /// together get out of step: Kirby's Dream Buffet then closes in every run (7 of 7, against
    /// none of 20).
    OnTouch,
}

impl GuestMemoryMode {
    /// Every declared `guest_memory` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Ahead, Self::OnTouch];

    /// Canonical lowercase mode token matching `PolicyId::GuestMemory`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ahead => "ahead",
            Self::OnTouch => "on_touch",
        }
    }

    /// Parses a `guest_memory` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for GuestMemoryMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const GUEST_MEMORY_EXACT: PolicyModeSpec = PolicyModeSpec::exact(GuestMemoryMode::Ahead.as_str());
const GUEST_MEMORY_SPEC: PolicySpec = PolicySpec {
    name: "guest_memory",
    modes: &[
        GUEST_MEMORY_EXACT,
        PolicyModeSpec::alternative(GuestMemoryMode::OnTouch.as_str(), false),
    ],
    default_mode: GuestMemoryMode::Ahead.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::ImageAlias`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageAliasMode {
    /// What was drawn goes back to guest memory and from there to the new image (`land`).
    #[default]
    Land,
    /// The new image takes the bytes on the GPU, and guest memory stays as old as it was (`gpu`).
    Gpu,
}

impl ImageAliasMode {
    /// Every declared `image_alias` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Land, Self::Gpu];

    /// Canonical lowercase mode token matching `PolicyId::ImageAlias`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Land => "land",
            Self::Gpu => "gpu",
        }
    }

    /// Parses an `image_alias` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for ImageAliasMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const IMAGE_ALIAS_EXACT: PolicyModeSpec = PolicyModeSpec::exact(ImageAliasMode::Land.as_str());
const IMAGE_ALIAS_SPEC: PolicySpec = PolicySpec {
    name: "image_alias",
    modes: &[
        IMAGE_ALIAS_EXACT,
        PolicyModeSpec::relaxed(
            ImageAliasMode::Gpu.as_str(),
            "moves the bytes between images that share guest memory with compute shaders instead of through guest memory",
            None,
            false,
        ),
    ],
    default_mode: ImageAliasMode::Land.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::GpuPointerRead`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuPointerReadMode {
    /// A draw waits for the GPU to finish a table that holds the address of a buffer (`wait`).
    #[default]
    Wait,
    /// It takes the address that it read there last, and looks again now and then (`known`).
    Known,
}

impl GpuPointerReadMode {
    /// Every declared `gpu_pointer_read` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Wait, Self::Known];

    /// Canonical lowercase mode token matching `PolicyId::GpuPointerRead`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Wait => "wait",
            Self::Known => "known",
        }
    }

    /// Parses a `gpu_pointer_read` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for GpuPointerReadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const GPU_POINTER_READ_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(GpuPointerReadMode::Wait.as_str());
const GPU_POINTER_READ_SPEC: PolicySpec = PolicySpec {
    name: "gpu_pointer_read",
    modes: &[
        GPU_POINTER_READ_EXACT,
        PolicyModeSpec::relaxed(
            GpuPointerReadMode::Known.as_str(),
            "a draw uses the address of a buffer as it was read last from a table that the GPU wrote since; a change is seen some draws late",
            None,
            false,
        ),
    ],
    default_mode: GpuPointerReadMode::Wait.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::HeapTextureRead`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeapTextureReadMode {
    /// A slot of the bindless heap waits for what the GPU wrote to its memory as a buffer (`land`).
    #[default]
    Land,
    /// It keeps the texture that it had, and looks again now and then (`known`).
    Known,
}

impl HeapTextureReadMode {
    /// Every declared `heap_texture_read` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Land, Self::Known];

    /// Canonical lowercase mode token matching `PolicyId::HeapTextureRead`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Land => "land",
            Self::Known => "known",
        }
    }

    /// Parses a `heap_texture_read` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for HeapTextureReadMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const HEAP_TEXTURE_READ_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(HeapTextureReadMode::Land.as_str());
const HEAP_TEXTURE_READ_SPEC: PolicySpec = PolicySpec {
    name: "heap_texture_read",
    modes: &[
        HEAP_TEXTURE_READ_EXACT,
        PolicyModeSpec::relaxed(
            HeapTextureReadMode::Known.as_str(),
            "a shader that takes from the bindless heap a texture whose memory the GPU wrote as a buffer sees the one from before, for up to 512 looks at the slot",
            None,
            false,
        ),
    ],
    default_mode: HeapTextureReadMode::Land.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::ImageToBuffer`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageToBufferMode {
    /// What the GPU drew goes to guest memory before a shader uses that memory as a buffer (`land`).
    #[default]
    Land,
    /// The same for whole images. What is left of one whose memory another image took is forgotten,
    /// so the buffer sees the bytes from before it was drawn (`forget`).
    Forget,
}

impl ImageToBufferMode {
    /// Every declared `image_to_buffer` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Land, Self::Forget];

    /// Canonical lowercase mode token matching `PolicyId::ImageToBuffer`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Land => "land",
            Self::Forget => "forget",
        }
    }

    /// Parses an `image_to_buffer` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for ImageToBufferMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const IMAGE_TO_BUFFER_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(ImageToBufferMode::Land.as_str());
const IMAGE_TO_BUFFER_SPEC: PolicySpec = PolicySpec {
    name: "image_to_buffer",
    modes: &[
        IMAGE_TO_BUFFER_EXACT,
        PolicyModeSpec::relaxed(
            ImageToBufferMode::Forget.as_str(),
            "a shader that uses as a buffer the memory of an image that another one took the place of sees the bytes from before it was drawn",
            None,
            false,
        ),
    ],
    default_mode: ImageToBufferMode::Land.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::LinearClearFill`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LinearClearFillMode {
    /// Routes exact full-rect 4-bpp linear clears overlapping cached SSBOs to `vkCmdFillBuffer`.
    #[default]
    Auto,
    /// Disables SSBO fill routing and executes linear clears through resident `VkImage` targets.
    Off,
}

impl LinearClearFillMode {
    /// Every declared `linear_clear_fill` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Auto, Self::Off];

    /// Canonical lowercase mode token matching `PolicyId::LinearClearFill`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Off => "off",
        }
    }

    /// Parses a `linear_clear_fill` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for LinearClearFillMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const LINEAR_CLEAR_FILL_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(LinearClearFillMode::Auto.as_str());
const LINEAR_CLEAR_FILL_SPEC: PolicySpec = PolicySpec {
    name: "linear_clear_fill",
    modes: &[
        LINEAR_CLEAR_FILL_EXACT,
        PolicyModeSpec::alternative(LinearClearFillMode::Off.as_str(), false),
    ],
    default_mode: LinearClearFillMode::Auto.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::FastmemFaultSite` (`docs/architecture.md` §6.3 item 4).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FastmemFaultSiteMode {
    /// Exact reference mode: recompiles faulting JIT sites to memory callbacks (`recompile`).
    #[default]
    Recompile,
    /// Relaxed mode: keeps fastmem sites whose fault resolved by a state transition (`by-cause`).
    ByCause,
    /// Relaxed mode: never recompiles faulting fastmem sites (`keep`).
    Keep,
}

impl FastmemFaultSiteMode {
    /// Every declared `fastmem_fault_site` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Recompile, Self::ByCause, Self::Keep];

    /// Canonical lowercase mode token matching `PolicyId::FastmemFaultSite`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Recompile => "recompile",
            Self::ByCause => "by-cause",
            Self::Keep => "keep",
        }
    }

    /// Parses a `fastmem_fault_site` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for FastmemFaultSiteMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const FASTMEM_FAULT_SITE_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(FastmemFaultSiteMode::Recompile.as_str());
const FASTMEM_FAULT_SITE_SPEC: PolicySpec = PolicySpec {
    name: "fastmem_fault_site",
    modes: &[
        FASTMEM_FAULT_SITE_EXACT,
        PolicyModeSpec::relaxed(
            FastmemFaultSiteMode::ByCause.as_str(),
            "keeps JIT sites on fastmem when the fault resolved via write-watch/overlay state transition",
            None,
            false,
        ),
        PolicyModeSpec::relaxed(
            FastmemFaultSiteMode::Keep.as_str(),
            "keeps faulting JIT memory sites on fastmem without recompiling to callbacks",
            None,
            false,
        ),
    ],
    default_mode: FastmemFaultSiteMode::Recompile.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::PageRewatch` (`docs/architecture.md` §7.2).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PageRewatchMode {
    /// Exact reference mode: always re-arms quiet non-producer pages (`always`).
    #[default]
    Always,
    /// Relaxed mode: promotes frequently rewritten non-producer pages to `Volatile` (`learned`).
    Learned,
}

impl PageRewatchMode {
    /// Every declared `page_rewatch` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Always, Self::Learned];

    /// Canonical lowercase mode token matching `PolicyId::PageRewatch`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Always => "always",
            Self::Learned => "learned",
        }
    }

    /// Parses a `page_rewatch` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for PageRewatchMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const PAGE_REWATCH_EXACT: PolicyModeSpec = PolicyModeSpec::exact(PageRewatchMode::Always.as_str());
const PAGE_REWATCH_SPEC: PolicySpec = PolicySpec {
    name: "page_rewatch",
    modes: &[
        PAGE_REWATCH_EXACT,
        PolicyModeSpec::relaxed(
            PageRewatchMode::Learned.as_str(),
            "promotes repeatedly rewritten non-producer pages to Volatile to avoid per-frame protect faults",
            None,
            false,
        ),
    ],
    default_mode: PageRewatchMode::Always.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::CpuAccuracy` (`docs/architecture.md` §6.2–6.3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuAccuracyMode {
    /// Exact reference mode: per-access halt checks, DC op hooks, regalloc guard, 10k quantum (`exact`).
    #[default]
    Exact,
    /// Relaxed fast mode: enables `A64GetSetElimination` (`check_halt_on_memory_access=0`),
    /// inline fastmem DC ZVA and exclusives, release non-guard codegen, and 100k quantum (`fast`).
    Fast,
    /// Relaxed unsafe mode: additionally permits unsafe JIT optimizations on `dynarmic-fast` (`unsafe`).
    Unsafe,
}

impl CpuAccuracyMode {
    /// Every declared `cpu_accuracy` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Exact, Self::Fast, Self::Unsafe];

    /// Canonical lowercase mode token matching `PolicyId::CpuAccuracy`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Fast => "fast",
            Self::Unsafe => "unsafe",
        }
    }

    /// Parses a `cpu_accuracy` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for CpuAccuracyMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const CPU_ACCURACY_EXACT: PolicyModeSpec = PolicyModeSpec::exact(CpuAccuracyMode::Exact.as_str());
const CPU_ACCURACY_SPEC: PolicySpec = PolicySpec {
    name: "cpu_accuracy",
    modes: &[
        CPU_ACCURACY_EXACT,
        PolicyModeSpec::relaxed(
            CpuAccuracyMode::Fast.as_str(),
            "disables per-access halt checks to enable A64GetSetElimination, inline fastmem DC ZVA/exclusives, and larger scheduling quanta",
            None,
            false,
        ),
        PolicyModeSpec::relaxed(
            CpuAccuracyMode::Unsafe.as_str(),
            "additionally enables unsafe JIT optimizations (UnfuseFMA, 64-bit fastmem bounds, IgnoreGlobalMonitor) on dynarmic-fast",
            None,
            false,
        ),
    ],
    default_mode: CpuAccuracyMode::Exact.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::CpuColdCode` (`docs/architecture.md` §6).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuColdCodeMode {
    /// Every block is translated before it runs (`translate`).
    #[default]
    Translate,
    /// A block runs in the interpreter until it has shown that it comes back (`interpret`).
    Interpret,
}

impl CpuColdCodeMode {
    /// Every declared `cpu_cold_code` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Translate, Self::Interpret];

    /// Canonical lowercase mode token matching `PolicyId::CpuColdCode`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Translate => "translate",
            Self::Interpret => "interpret",
        }
    }

    /// Parses a `cpu_cold_code` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for CpuColdCodeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const CPU_COLD_CODE_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(CpuColdCodeMode::Translate.as_str());
const CPU_COLD_CODE_SPEC: PolicySpec = PolicySpec {
    name: "cpu_cold_code",
    modes: &[
        CPU_COLD_CODE_EXACT,
        PolicyModeSpec::relaxed(
            CpuColdCodeMode::Interpret.as_str(),
            "runs a block of a 64-bit game in the interpreter the first times, so that no guest thread stands still for the translation of code that does not come back",
            None,
            false,
        ),
    ],
    default_mode: CpuColdCodeMode::Translate.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::CpuThreading` (`docs/architecture.md` §5.1–§5.3).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CpuThreadingMode {
    /// Deterministic single-host-thread cooperative scheduler across virtual cores (`exact`).
    #[default]
    Exact,
    /// Dedicated host thread per guest application CPU core (4 Switch 1 / 6 Switch 2) (`multicore`).
    Multicore,
}

impl CpuThreadingMode {
    /// Every declared `cpu_threading` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Exact, Self::Multicore];

    /// Canonical lowercase mode token matching `PolicyId::CpuThreading`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Multicore => "multicore",
        }
    }

    /// Parses a `cpu_threading` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for CpuThreadingMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const CPU_THREADING_EXACT: PolicyModeSpec = PolicyModeSpec::exact(CpuThreadingMode::Exact.as_str());
const CPU_THREADING_SPEC: PolicySpec = PolicySpec {
    name: "cpu_threading",
    modes: &[
        CPU_THREADING_EXACT,
        PolicyModeSpec::relaxed(
            CpuThreadingMode::Multicore.as_str(),
            "runs each virtual Switch CPU core on its own host thread with wall-clock CNTPCT and shared exclusive monitor",
            None,
            false,
        ),
    ],
    default_mode: CpuThreadingMode::Exact.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::FeedbackBarrier` (`docs/architecture.md` §8.2, §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeedbackBarrierMode {
    /// Per-usage optimal image layouts with `FeedbackCopy` snapshots on any active RT/ZETA overlap (`exact`).
    #[default]
    Exact,
    /// Keeps resident GPU surfaces in `VK_IMAGE_LAYOUT_GENERAL`, eliminating per-draw bindless
    /// `FeedbackCopy` copies and layout thrashing while emitting post-pass and guest engine barriers (`general`).
    General,
}

impl FeedbackBarrierMode {
    /// Every declared `feedback_barrier` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Exact, Self::General];

    /// Canonical lowercase mode token matching `PolicyId::FeedbackBarrier`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::General => "general",
        }
    }

    /// Parses a `feedback_barrier` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|m| m.as_str() == name)
    }
}

impl fmt::Display for FeedbackBarrierMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const FEEDBACK_BARRIER_EXACT: PolicyModeSpec =
    PolicyModeSpec::exact(FeedbackBarrierMode::Exact.as_str());
const FEEDBACK_BARRIER_SPEC: PolicySpec = PolicySpec {
    name: "feedback_barrier",
    modes: &[
        FEEDBACK_BARRIER_EXACT,
        PolicyModeSpec::relaxed(
            FeedbackBarrierMode::General.as_str(),
            "keeps resident GPU surfaces in VK_IMAGE_LAYOUT_GENERAL and binds non-cropped bindless heap slots directly without per-draw FeedbackCopy",
            None,
            false,
        ),
    ],
    default_mode: FeedbackBarrierMode::Exact.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

/// Typed modes declared for `PolicyId::AstcDecode` (`docs/architecture.md` §8.1, §10.1).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AstcDecodeMode {
    /// Decodes ASTC textures on the CPU thread pool before upload (`cpu`, exact default).
    #[default]
    Cpu,
    /// Uploads linear deswizzled ASTC blocks and transcodes ASTC -> BC3 via Vulkan compute (`gpu`).
    Gpu,
}

impl AstcDecodeMode {
    /// Every declared `astc_decode` mode in declaration order.
    pub const ALL: &'static [Self] = &[Self::Cpu, Self::Gpu];

    /// Canonical lowercase mode token matching `PolicyId::AstcDecode`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }

    /// Parses an `astc_decode` mode token.
    #[must_use]
    pub fn from_mode_name(name: &str) -> Option<Self> {
        match name {
            "cpu" => Some(Self::Cpu),
            "gpu" => Some(Self::Gpu),
            _ => None,
        }
    }
}

impl fmt::Display for AstcDecodeMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

const ASTC_DECODE_EXACT: PolicyModeSpec = PolicyModeSpec::exact(AstcDecodeMode::Cpu.as_str());
const ASTC_DECODE_SPEC: PolicySpec = PolicySpec {
    name: "astc_decode",
    modes: &[
        ASTC_DECODE_EXACT,
        PolicyModeSpec::relaxed(
            AstcDecodeMode::Gpu.as_str(),
            "uploads linear deswizzled ASTC blocks and transcodes ASTC to BC3 via Vulkan compute shaders instead of CPU threads",
            None,
            false,
        ),
    ],
    default_mode: AstcDecodeMode::Cpu.as_str(),
    boundary: PolicyBoundary::Session,
    requirements: &[],
    affects_shader_cache: false,
    supports_verify: false,
};

macro_rules! define_policy_ids {
    ($( $(#[$meta:meta])* $variant:ident => ($field:ident, $spec:ident, $exact:ident) ),+ $(,)?) => {
        /// Closed enumeration of every formal policy in VibeRden.
        ///
        /// Counts, specs, and per-policy storage are derived directly from this declaration so
        /// manual array-size or index drift is impossible (`docs/architecture.md` §10.1).
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum PolicyId {
            $( $(#[$meta])* $variant, )+
        }

        impl PolicyId {
            /// Every declared policy in deterministic declaration order.
            pub const ALL: &'static [Self] = &[ $( Self::$variant, )+ ];

            /// Total number of declared policies, derived automatically from [`Self::ALL`].
            pub const COUNT: usize = Self::ALL.len();

            /// Returns the static declarative specification for this policy.
            #[must_use]
            pub const fn spec(self) -> &'static PolicySpec {
                match self {
                    $( Self::$variant => &$spec, )+
                }
            }

            /// Returns the guaranteed `Exact` mode specification for this policy.
            #[must_use]
            pub const fn exact_mode(self) -> &'static PolicyModeSpec {
                match self {
                    $( Self::$variant => &$exact, )+
                }
            }

            /// Looks up a policy by its canonical `snake_case` name.
            #[must_use]
            pub fn from_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|id| id.spec().name == name)
            }

            /// Returns all static specifications in [`Self::ALL`] order.
            #[must_use]
            pub const fn all_specs() -> [&'static PolicySpec; Self::COUNT] {
                [ $( &$spec, )+ ]
            }

            const fn as_index(self) -> usize {
                self as usize
            }
        }

        #[derive(Debug, Clone, PartialEq, Eq)]
        struct PolicyMap<T> {
            entries: [T; PolicyId::COUNT],
        }

        impl<T> PolicyMap<T> {
            fn from_fn(mut init: impl FnMut(PolicyId) -> T) -> Self {
                Self {
                    entries: [ $( init(PolicyId::$variant), )+ ],
                }
            }

            const fn get(&self, id: PolicyId) -> &T {
                let [ $( $field, )+ ] = &self.entries;
                match id {
                    $( PolicyId::$variant => $field, )+
                }
            }

            const fn get_mut(&mut self, id: PolicyId) -> &mut T {
                let [ $( $field, )+ ] = &mut self.entries;
                match id {
                    $( PolicyId::$variant => $field, )+
                }
            }

            const fn as_mut_slice(&mut self) -> &mut [T] {
                &mut self.entries
            }
        }
    };
}

define_policy_ids! {
    /// CPU execution backend and differential oracle selection (§6.2, Process boundary).
    CpuBackend => (cpu_backend, CPU_BACKEND_SPEC, CPU_BACKEND_EXACT),
    /// Guest RAM size layout (`auto` derives from title platform per D3, §6.3).
    MemoryLayout => (memory_layout, MEMORY_LAYOUT_SPEC, MEMORY_LAYOUT_EXACT),
    /// GPU pipeline threading and differential verification mode (§5.1, §8.1).
    GpuThreading => (gpu_threading, GPU_THREADING_SPEC, GPU_THREADING_EXACT),
    /// Whether the commands of the game are read and run on two threads (`off | on`, §5.4).
    GpuFrontBack => (gpu_front_back, GPU_FRONT_BACK_SPEC, GPU_FRONT_BACK_EXACT),
    /// Whether the data and the images of draws are prepared on two threads (`off | on`, §5.4).
    GpuDataImage => (gpu_data_image, GPU_DATA_IMAGE_SPEC, GPU_DATA_IMAGE_EXACT),
    /// Whether lists that the GPU wrote reach draws without a wait (`off | on`).
    ListIndirect => (list_indirect, LIST_INDIRECT_SPEC, LIST_INDIRECT_EXACT),
    /// Whether inline GPU writes go without the coherence gate where they can (`off | on`, §7.2).
    UngatedInlineWrites => (ungated_inline_writes, UNGATED_INLINE_WRITES_SPEC, UNGATED_INLINE_WRITES_EXACT),
    /// Where the movies of a game are decoded (`call | ahead`, §8.4.1).
    VideoDecode => (video_decode, VIDEO_DECODE_SPEC, VIDEO_DECODE_EXACT),
    /// Who sets the clock of the card while a game runs (`driver | held`, §8.6).
    GpuClock => (gpu_clock, GPU_CLOCK_SPEC, GPU_CLOCK_EXACT),
    /// GPU read-trap strategy and shadow-map verification (§7.2).
    ReadTrap => (read_trap, READ_TRAP_SPEC, READ_TRAP_EXACT),
    /// Behavior when encountering an unknown shader opcode (§8.3, enters shader cache key).
    ShaderUnknownOpcode => (shader_unknown_opcode, SHADER_UNKNOWN_OPCODE_SPEC, SHADER_UNKNOWN_OPCODE_EXACT),
    /// Background graphics pipeline compilation policy (§8.6.1).
    AsyncPipelineCompile => (async_pipeline_compile, ASYNC_PIPELINE_COMPILE_SPEC, ASYNC_PIPELINE_COMPILE_EXACT),
    /// Temporal upscaler backend selection (§8.6.2).
    TemporalUpscaler => (temporal_upscaler, TEMPORAL_UPSCALER_SPEC, TEMPORAL_UPSCALER_EXACT),
    /// Spatial present filter applied at `PresentTarget` (§8.6.2).
    PresentFilter => (present_filter, PRESENT_FILTER_SPEC, PRESENT_FILTER_EXACT),
    /// Frame generation backend selection (§8.6.3; invalidates benchmarks when active).
    FrameGen => (frame_gen, FRAME_GEN_SPEC, FRAME_GEN_EXACT),
    /// Optional runtime telemetry level (`off | frame | zone`, §8.2.1/§10.2; `zone` invalidates benchmarks).
    TelemetryLevel => (telemetry_level, TELEMETRY_LEVEL_SPEC, TELEMETRY_LEVEL_EXACT),
    /// Session behavior while no presentation surface is attached (`pause | discard`, §15).
    DetachedSurface => (detached_surface, DETACHED_SURFACE_SPEC, DETACHED_SURFACE_EXACT),
    /// Emulated D24-via-D32 depth behavior when `mandated_early_z` is set (`early_z_preserved | fail_on_conflict`).
    DepthD24EarlyZ => (depth_d24_early_z, DEPTH_D24_EARLY_Z_SPEC, DEPTH_D24_EARLY_Z_EXACT),
    /// Device-resident GPU texture/surface caching with write-epoch coherence (`exact | resident | verify`).
    GpuResidency => (gpu_residency, GPU_RESIDENCY_SPEC, GPU_RESIDENCY_EXACT),
    /// CPU store behavior on active GPU-producer pages (`land-first | overlay`, §7.2 rule 2).
    ProducerCpuWrite => (producer_cpu_write, PRODUCER_CPU_WRITE_SPEC, PRODUCER_CPU_WRITE_EXACT),
    /// Early asynchronous readback scheduling for historically CPU-read producer ranges (`off | history`, §7.3).
    ReadbackEager => (readback_eager, READBACK_EAGER_SPEC, READBACK_EAGER_EXACT),
    /// Fastmem fault-site recompilation policy (`recompile | by-cause | keep`, §6.3 item 4).
    FastmemFaultSite => (fastmem_fault_site, FASTMEM_FAULT_SITE_SPEC, FASTMEM_FAULT_SITE_EXACT),
    /// Non-producer write-watch re-arming policy (`always | learned`, §7.2).
    PageRewatch => (page_rewatch, PAGE_REWATCH_SPEC, PAGE_REWATCH_EXACT),
    /// CPU JIT accuracy and scheduling quantum policy (`exact | fast | unsafe`, §6.2–6.3).
    CpuAccuracy => (cpu_accuracy, CPU_ACCURACY_SPEC, CPU_ACCURACY_EXACT),
    /// Guest CPU host-threading policy (`exact | multicore`, §5.1–§5.3).
    CpuThreading => (cpu_threading, CPU_THREADING_SPEC, CPU_THREADING_EXACT),
    /// How code of the guest runs the first times (`translate | interpret`, §6).
    CpuColdCode => (cpu_cold_code, CPU_COLD_CODE_SPEC, CPU_COLD_CODE_EXACT),
    /// Resident GPU layout and bindless feedback-barrier policy (`exact | general`, §8.2).
    FeedbackBarrier => (feedback_barrier, FEEDBACK_BARRIER_SPEC, FEEDBACK_BARRIER_EXACT),
    /// ASTC texture decoding execution target (`cpu | gpu`, §8.1).
    AstcDecode => (astc_decode, ASTC_DECODE_SPEC, ASTC_DECODE_EXACT),
    /// Pace of the storage the games read from (`host | card`).
    StorageSpeed => (storage_speed, STORAGE_SPEED_SPEC, STORAGE_SPEED_EXACT),
    /// How much of the graphics card's memory there is to use (`off | 12gb | 8gb | 6gb | 4gb`).
    VramLimit => (vram_limit, VRAM_LIMIT_SPEC, VRAM_LIMIT_EXACT),
    /// Whether the front looks up the constants of draws (`off | on | verify`).
    ConstantsAhead => (constants_ahead, CONSTANTS_AHEAD_SPEC, CONSTANTS_AHEAD_EXACT),
    /// When the host backs the memory of the guest with pages (`ahead | on_touch`).
    GuestMemory => (guest_memory, GUEST_MEMORY_SPEC, GUEST_MEMORY_EXACT),
    /// What becomes of a game that uses memory it never mapped (`stop | zero`, §6.3).
    UnmappedAccess => (unmapped_access, UNMAPPED_ACCESS_SPEC, UNMAPPED_ACCESS_EXACT),
    /// How an image gets what a game drew to another one in the same memory (`land | gpu`).
    ImageAlias => (image_alias, IMAGE_ALIAS_SPEC, IMAGE_ALIAS_EXACT),
    /// What a buffer sees where the GPU drew an image (`land | forget`).
    ImageToBuffer => (image_to_buffer, IMAGE_TO_BUFFER_SPEC, IMAGE_TO_BUFFER_EXACT),
    /// Whether a draw waits for a buffer address that the GPU may have written (`wait | known`).
    GpuPointerRead => (gpu_pointer_read, GPU_POINTER_READ_SPEC, GPU_POINTER_READ_EXACT),
    /// What a slot of the bindless heap shows where the GPU wrote a buffer (`land | known`).
    HeapTextureRead => (heap_texture_read, HEAP_TEXTURE_READ_SPEC, HEAP_TEXTURE_READ_EXACT),
    /// Whether exact full-rect 4-bpp linear clears overlapping cached SSBOs use `vkCmdFillBuffer`.
    LinearClearFill => (linear_clear_fill, LINEAR_CLEAR_FILL_SPEC, LINEAR_CLEAR_FILL_EXACT),
}

/// Effective selection recorded for one policy inside a [`PolicySet`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicySelection {
    /// Active mode specification.
    pub mode: &'static PolicyModeSpec,
    /// Origin that selected this mode.
    pub origin: PolicyOrigin,
    /// Optional explanation attached when [`Self::origin`] is [`PolicyOrigin::SafeDowngrade`].
    pub downgrade_reason: Option<String>,
    /// Mode originally selected before an automatic [`PolicyOrigin::SafeDowngrade`].
    pub downgraded_from: Option<&'static str>,
}

/// Result of resolving policies, pairing the effective [`PolicySet`] with non-silent diagnostics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicyResolution {
    /// Effective resolved policy table ready to attach to a `Runtime` or `Session`.
    pub effective: PolicySet,
    /// Warnings and errors observed during parsing, boundary checks, and safe downgrades.
    pub problems: Vec<PolicyProblem>,
}

/// Action selected when an inter-policy [`PolicyRequirement`] is violated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequirementResolutionAction {
    /// Owner is in `Verify` mode and target's required mode is `Exact`: pin target to `Exact` (§10.1 rule 3).
    PinTargetToExact,
    /// Never promote a target away from `Exact`: downgrade the owning policy to its `Exact` mode.
    DowngradeOwnerToExact,
}

/// Pure decision rule for enforcing a violated inter-policy requirement without ever promoting
/// any policy away from `Exact`.
#[must_use]
pub const fn decide_requirement_action(
    owner_kind: ModeKind,
    target_required_is_exact: bool,
) -> RequirementResolutionAction {
    if owner_kind.is_verify() && target_required_is_exact {
        RequirementResolutionAction::PinTargetToExact
    } else {
        RequirementResolutionAction::DowngradeOwnerToExact
    }
}

/// Resolved set of all formal policies owned by a `Runtime` or `Session`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PolicySet {
    selections: PolicyMap<PolicySelection>,
    safe_downgrades: u64,
    enabled_experiments: BTreeSet<&'static str>,
    experiment_downgrades: Vec<(&'static str, String)>,
}

impl Default for PolicySet {
    fn default() -> Self {
        Self::defaults()
    }
}

impl PolicySet {
    /// Builds a [`PolicySet`] populated with each policy's built-in `default_mode`.
    #[must_use]
    pub fn defaults() -> Self {
        let selections = PolicyMap::from_fn(|id| {
            let spec = id.spec();
            let mode = spec
                .find_mode(spec.default_mode)
                .unwrap_or_else(|| id.exact_mode());
            PolicySelection {
                mode,
                origin: PolicyOrigin::Default,
                downgrade_reason: None,
                downgraded_from: None,
            }
        });
        Self {
            selections,
            safe_downgrades: 0,
            enabled_experiments: BTreeSet::new(),
            experiment_downgrades: Vec::new(),
        }
    }

    /// The defaults under [`FAST_PRESET`], the set that games run with.
    #[must_use]
    pub fn fast() -> Self {
        let mut set = Self::defaults();
        for &(name, mode_name) in FAST_PRESET {
            if let Some(id) = PolicyId::from_name(name)
                && let Some(mode) = id.spec().find_mode(mode_name)
            {
                let selection = set.selections.get_mut(id);
                selection.mode = mode;
                selection.origin = PolicyOrigin::Preset;
            }
        }
        set
    }

    /// This set under the choices of the environment and the command line.
    #[must_use]
    pub fn overridden(mut self, env_override: Option<&str>) -> PolicyResolution {
        let mut problems = Vec::new();
        if let Some(raw) = env_override {
            let scope = EnvScope::AllBoundaries;
            self.apply_env_string(raw, scope, RETIRED_KEY_NAMES, &mut problems);
        }
        self.enforce_requirements(&mut problems);
        PolicyResolution {
            effective: self,
            problems,
        }
    }

    /// Resolves `Process`-boundary policies at executable boot from `VIBERDEN_POLICY`/CLI.
    ///
    /// Non-process entries in `env_override` are still validated for syntax, retired keys, and
    /// valid mode names so configuration typos surface immediately at startup.
    #[must_use]
    pub fn resolve_process(env_override: Option<&str>) -> PolicyResolution {
        Self::resolve_process_with_retired(env_override, RETIRED_KEY_NAMES)
    }

    /// Resolves `Process`-boundary policies using an explicit retired-key slice (useful for tests).
    #[must_use]
    pub fn resolve_process_with_retired(
        env_override: Option<&str>,
        retired_keys: &[&str],
    ) -> PolicyResolution {
        let mut set = Self::defaults();
        let mut problems = Vec::new();
        if let Some(raw) = env_override {
            set.apply_env_string(raw, EnvScope::ProcessBoot, retired_keys, &mut problems);
        }
        set.enforce_requirements(&mut problems);
        PolicyResolution {
            effective: set,
            problems,
        }
    }

    /// Resolves `Session` and `Quiescent` policies for a new session while keeping `Process`
    /// policies locked to `self`.
    #[must_use]
    pub fn resolve_session(
        &self,
        title_profile: &[(String, String)],
        env_override: Option<&str>,
    ) -> PolicyResolution {
        self.resolve_session_with_retired(title_profile, env_override, RETIRED_KEY_NAMES)
    }

    /// Resolves session policies using an explicit retired-key slice (useful for tests).
    #[must_use]
    pub fn resolve_session_with_retired(
        &self,
        title_profile: &[(String, String)],
        env_override: Option<&str>,
        retired_keys: &[&str],
    ) -> PolicyResolution {
        let mut set = Self::defaults();
        for &id in PolicyId::ALL {
            if id.spec().boundary == PolicyBoundary::Process {
                let inherited = self.selections.get(id).clone();
                if inherited.origin == PolicyOrigin::SafeDowngrade {
                    set.safe_downgrades = set.safe_downgrades.saturating_add(1);
                }
                *set.selections.get_mut(id) = inherited;
            }
        }

        let mut problems = Vec::new();
        set.apply_title_profile(title_profile, retired_keys, &mut problems);
        if let Some(raw) = env_override {
            set.apply_env_string(raw, EnvScope::SessionLocked, retired_keys, &mut problems);
        }
        set.enforce_requirements(&mut problems);
        PolicyResolution {
            effective: set,
            problems,
        }
    }

    /// Single-shot resolution (`Default -> TitleProfile -> EnvOrCli`) for standalone tools and tests.
    #[must_use]
    pub fn resolve(
        title_profile: &[(String, String)],
        env_override: Option<&str>,
    ) -> PolicyResolution {
        Self::resolve_with_retired(title_profile, env_override, RETIRED_KEY_NAMES)
    }

    /// Single-shot resolution with an explicit retired-key slice (useful for tests).
    #[must_use]
    pub fn resolve_with_retired(
        title_profile: &[(String, String)],
        env_override: Option<&str>,
        retired_keys: &[&str],
    ) -> PolicyResolution {
        let mut set = Self::defaults();
        let mut problems = Vec::new();
        set.apply_title_profile(title_profile, retired_keys, &mut problems);
        if let Some(raw) = env_override {
            set.apply_env_string(raw, EnvScope::AllBoundaries, retired_keys, &mut problems);
        }
        set.enforce_requirements(&mut problems);
        PolicyResolution {
            effective: set,
            problems,
        }
    }

    /// Returns the full active [`PolicySelection`] for `id`.
    #[must_use]
    pub const fn selection(&self, id: PolicyId) -> &PolicySelection {
        self.selections.get(id)
    }

    /// Returns the active [`PolicyModeSpec`] for `id`.
    #[must_use]
    pub const fn mode(&self, id: PolicyId) -> &'static PolicyModeSpec {
        self.selections.get(id).mode
    }

    /// Returns the active mode token for `id`.
    #[must_use]
    pub const fn mode_name(&self, id: PolicyId) -> &'static str {
        self.selections.get(id).mode.name
    }

    /// Returns the typed [`MemoryLayoutMode`] selected for `PolicyId::MemoryLayout`.
    #[must_use]
    pub fn memory_layout_mode(&self) -> MemoryLayoutMode {
        MemoryLayoutMode::from_mode_name(self.mode_name(PolicyId::MemoryLayout)).unwrap_or_default()
    }

    /// Returns the typed [`DetachedSurfaceMode`] selected for `PolicyId::DetachedSurface`.
    #[must_use]
    pub fn detached_surface_mode(&self) -> DetachedSurfaceMode {
        DetachedSurfaceMode::from_mode_name(self.mode_name(PolicyId::DetachedSurface))
            .unwrap_or_default()
    }

    /// Returns the typed [`DepthD24EarlyZMode`] selected for `PolicyId::DepthD24EarlyZ`.
    #[must_use]
    pub fn depth_d24_early_z_mode(&self) -> DepthD24EarlyZMode {
        DepthD24EarlyZMode::from_mode_name(self.mode_name(PolicyId::DepthD24EarlyZ))
            .unwrap_or_default()
    }

    /// Returns the typed [`GpuResidencyMode`] selected for `PolicyId::GpuResidency`.
    #[must_use]
    pub fn gpu_residency_mode(&self) -> GpuResidencyMode {
        GpuResidencyMode::from_mode_name(self.mode_name(PolicyId::GpuResidency)).unwrap_or_default()
    }

    /// Returns the typed [`ProducerCpuWriteMode`] selected for `PolicyId::ProducerCpuWrite`.
    #[must_use]
    pub fn producer_cpu_write_mode(&self) -> ProducerCpuWriteMode {
        ProducerCpuWriteMode::from_mode_name(self.mode_name(PolicyId::ProducerCpuWrite))
            .unwrap_or_default()
    }

    /// Returns the typed [`ReadbackEagerMode`] selected for `PolicyId::ReadbackEager`.
    #[must_use]
    pub fn readback_eager_mode(&self) -> ReadbackEagerMode {
        ReadbackEagerMode::from_mode_name(self.mode_name(PolicyId::ReadbackEager))
            .unwrap_or_default()
    }

    /// Returns the typed [`ConstantsAheadMode`] selected for `PolicyId::ConstantsAhead`.
    #[must_use]
    pub fn constants_ahead_mode(&self) -> ConstantsAheadMode {
        ConstantsAheadMode::from_mode_name(self.mode_name(PolicyId::ConstantsAhead))
            .unwrap_or_default()
    }

    /// Returns the typed [`VramLimitMode`] selected for `PolicyId::VramLimit`.
    #[must_use]
    pub fn vram_limit_mode(&self) -> VramLimitMode {
        VramLimitMode::from_mode_name(self.mode_name(PolicyId::VramLimit)).unwrap_or_default()
    }

    /// Returns the typed [`StorageSpeedMode`] selected for `PolicyId::StorageSpeed`.
    #[must_use]
    pub fn storage_speed_mode(&self) -> StorageSpeedMode {
        StorageSpeedMode::from_mode_name(self.mode_name(PolicyId::StorageSpeed)).unwrap_or_default()
    }

    /// Returns the typed [`GuestMemoryMode`] selected for `PolicyId::GuestMemory`.
    #[must_use]
    pub fn guest_memory_mode(&self) -> GuestMemoryMode {
        GuestMemoryMode::from_mode_name(self.mode_name(PolicyId::GuestMemory)).unwrap_or_default()
    }

    /// Returns the typed [`ImageAliasMode`] selected for `PolicyId::ImageAlias`.
    #[must_use]
    pub fn image_alias_mode(&self) -> ImageAliasMode {
        ImageAliasMode::from_mode_name(self.mode_name(PolicyId::ImageAlias)).unwrap_or_default()
    }

    /// Returns the typed [`ImageToBufferMode`] selected for `PolicyId::ImageToBuffer`.
    #[must_use]
    pub fn image_to_buffer_mode(&self) -> ImageToBufferMode {
        ImageToBufferMode::from_mode_name(self.mode_name(PolicyId::ImageToBuffer))
            .unwrap_or_default()
    }

    /// Returns the typed [`GpuPointerReadMode`] selected for `PolicyId::GpuPointerRead`.
    #[must_use]
    pub fn gpu_pointer_read_mode(&self) -> GpuPointerReadMode {
        GpuPointerReadMode::from_mode_name(self.mode_name(PolicyId::GpuPointerRead))
            .unwrap_or_default()
    }

    /// Returns the typed [`HeapTextureReadMode`] selected for `PolicyId::HeapTextureRead`.
    #[must_use]
    pub fn heap_texture_read_mode(&self) -> HeapTextureReadMode {
        HeapTextureReadMode::from_mode_name(self.mode_name(PolicyId::HeapTextureRead))
            .unwrap_or_default()
    }

    /// Returns the typed [`LinearClearFillMode`] selected for `PolicyId::LinearClearFill`.
    #[must_use]
    pub fn linear_clear_fill_mode(&self) -> LinearClearFillMode {
        LinearClearFillMode::from_mode_name(self.mode_name(PolicyId::LinearClearFill))
            .unwrap_or_default()
    }

    /// Returns the typed [`FastmemFaultSiteMode`] selected for `PolicyId::FastmemFaultSite`.
    #[must_use]
    pub fn fastmem_fault_site_mode(&self) -> FastmemFaultSiteMode {
        FastmemFaultSiteMode::from_mode_name(self.mode_name(PolicyId::FastmemFaultSite))
            .unwrap_or_default()
    }

    /// Returns the typed [`PageRewatchMode`] selected for `PolicyId::PageRewatch`.
    #[must_use]
    pub fn page_rewatch_mode(&self) -> PageRewatchMode {
        PageRewatchMode::from_mode_name(self.mode_name(PolicyId::PageRewatch)).unwrap_or_default()
    }

    /// Returns the typed [`CpuAccuracyMode`] selected for `PolicyId::CpuAccuracy`.
    #[must_use]
    pub fn cpu_accuracy_mode(&self) -> CpuAccuracyMode {
        CpuAccuracyMode::from_mode_name(self.mode_name(PolicyId::CpuAccuracy)).unwrap_or_default()
    }

    /// Returns the typed [`CpuColdCodeMode`] selected for `PolicyId::CpuColdCode`.
    #[must_use]
    pub fn cpu_cold_code_mode(&self) -> CpuColdCodeMode {
        CpuColdCodeMode::from_mode_name(self.mode_name(PolicyId::CpuColdCode)).unwrap_or_default()
    }

    /// Returns the typed [`CpuThreadingMode`] selected for `PolicyId::CpuThreading`.
    #[must_use]
    pub fn cpu_threading_mode(&self) -> CpuThreadingMode {
        CpuThreadingMode::from_mode_name(self.mode_name(PolicyId::CpuThreading)).unwrap_or_default()
    }

    /// Returns the typed [`FeedbackBarrierMode`] selected for `PolicyId::FeedbackBarrier`.
    #[must_use]
    pub fn feedback_barrier_mode(&self) -> FeedbackBarrierMode {
        FeedbackBarrierMode::from_mode_name(self.mode_name(PolicyId::FeedbackBarrier))
            .unwrap_or_default()
    }

    /// Returns the typed [`AstcDecodeMode`] selected for `PolicyId::AstcDecode`.
    #[must_use]
    pub fn astc_decode_mode(&self) -> AstcDecodeMode {
        AstcDecodeMode::from_mode_name(self.mode_name(PolicyId::AstcDecode)).unwrap_or_default()
    }

    /// Returns the typed [`ReadTrapMode`] selected for `PolicyId::ReadTrap`.
    #[must_use]
    pub fn read_trap_mode(&self) -> ReadTrapMode {
        ReadTrapMode::from_mode_name(self.mode_name(PolicyId::ReadTrap)).unwrap_or_default()
    }

    /// Returns the typed [`PresentFilterMode`] selected for `PolicyId::PresentFilter`.
    #[must_use]
    pub fn present_filter_mode(&self) -> PresentFilterMode {
        PresentFilterMode::from_mode_name(self.mode_name(PolicyId::PresentFilter))
            .unwrap_or_default()
    }

    /// Returns the [`PolicyOrigin`] for `id`.
    #[must_use]
    pub const fn origin(&self, id: PolicyId) -> PolicyOrigin {
        self.selections.get(id).origin
    }

    /// Returns how many automatic safe downgrades occurred on this [`PolicySet`].
    #[must_use]
    pub const fn safe_downgrades(&self) -> u64 {
        self.safe_downgrades
    }

    /// Updates a `Quiescent`-boundary policy at runtime (e.g. pause/frame boundary).
    ///
    /// Rejects non-`Quiescent` policies, invalid mode names, and `Default` or `SafeDowngrade` origins.
    pub fn set_quiescent(
        &mut self,
        id: PolicyId,
        mode_name: &str,
        origin: PolicyOrigin,
    ) -> Result<Vec<PolicyProblem>, PolicyProblem> {
        let spec = id.spec();
        if spec.boundary != PolicyBoundary::Quiescent {
            return Err(PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from(spec.name),
                message: format!(
                    "cannot update {}-boundary policy at a quiescent boundary",
                    spec.boundary
                ),
            });
        }
        match origin {
            PolicyOrigin::Default | PolicyOrigin::Preset => {
                return Err(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(spec.name),
                    message: String::from(
                        "set_quiescent cannot stamp Default or Preset origin; use EnvOrCli, TitleProfile, or RuntimeControl",
                    ),
                });
            }
            PolicyOrigin::SafeDowngrade => {
                return Err(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(spec.name),
                    message: String::from("use downgrade_to_exact() for SafeDowngrade transitions"),
                });
            }
            PolicyOrigin::TitleProfile | PolicyOrigin::EnvOrCli | PolicyOrigin::RuntimeControl => {}
        }
        let Some(mode) = spec.find_mode(mode_name) else {
            return Err(PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from(spec.name),
                message: format!("unknown mode `{mode_name}`"),
            });
        };
        let current = self.selections.get(id);
        if current.origin == PolicyOrigin::SafeDowngrade {
            let reason = current
                .downgrade_reason
                .as_deref()
                .unwrap_or("unspecified safe downgrade");
            return Err(PolicyProblem {
                severity: ProblemSeverity::Error,
                policy: String::from(spec.name),
                message: format!(
                    "cannot override safe-downgraded policy `{}` (downgraded: {reason})",
                    spec.name
                ),
            });
        }

        *self.selections.get_mut(id) = PolicySelection {
            mode,
            origin,
            downgrade_reason: None,
            downgraded_from: None,
        };
        let mut warnings = Vec::new();
        self.enforce_requirements(&mut warnings);
        Ok(warnings)
    }

    /// Safely downgrades `id` to its `Exact` mode (e.g. missing host capability or probe failure).
    ///
    /// Idempotent: returns an empty vector if `id` is already in its `Exact` mode; otherwise
    /// records the downgrade and cascades any violated policy requirements. Never promotes a policy
    /// toward a relaxed mode (`docs/architecture.md` §10.1).
    pub fn downgrade_to_exact(&mut self, id: PolicyId, reason: &str) -> Vec<PolicyProblem> {
        let specs = PolicyId::all_specs();
        apply_downgrade_and_enforce(
            &specs,
            self.selections.as_mut_slice(),
            &mut self.safe_downgrades,
            id.as_index(),
            reason,
        )
    }

    /// Whether a policy with the modes `off` and `on` is on.
    #[must_use]
    pub fn is_on(&self, id: PolicyId) -> bool {
        self.mode_name(id) == "on"
    }

    /// Returns `true` when the active experimental key `name` is explicitly enabled (`on`).
    #[must_use]
    pub fn experiment_enabled(&self, name: &str) -> bool {
        self.enabled_experiments.contains(name)
    }

    /// Disables an active experimental key toward exact behavior and records a safe-downgrade
    /// entry logged in `[Policy] effective:`. Idempotent when `name` is already disabled.
    pub fn disable_experiment(&mut self, name: &str, reason: &str) {
        if let Some(spec) = find_experiment(name)
            && self.enabled_experiments.remove(spec.name)
        {
            let clean_reason = if reason.trim().is_empty() {
                "unspecified safe downgrade"
            } else {
                reason.trim()
            };
            self.safe_downgrades = self.safe_downgrades.saturating_add(1);
            self.experiment_downgrades
                .push((spec.name, String::from(clean_reason)));
        }
    }

    /// Deterministic 64-bit FNV-1a digest over all active policies with `affects_shader_cache == true`.
    ///
    /// Changing any shader-affecting policy produces a different digest; changing unrelated
    /// policies keeps the digest identical (`docs/architecture.md` §8.3, §10.1).
    #[must_use]
    pub fn shader_cache_policy_bits(&self) -> u64 {
        let mut hash = FNV1A_OFFSET_BASIS;
        for &id in PolicyId::ALL {
            let spec = id.spec();
            if !spec.affects_shader_cache {
                continue;
            }
            hash = fnv1a_update(hash, spec.name.as_bytes());
            hash = fnv1a_byte(hash, 0xFF);
            hash = fnv1a_update(hash, self.mode_name(id).as_bytes());
            hash = fnv1a_byte(hash, 0x00);
        }
        hash
    }

    /// Returns `true` iff no active mode invalidates frame-time benchmarks (`Verify`, `frame_gen`,
    /// `telemetry_level=zone`).
    #[must_use]
    pub fn is_benchmark_compatible(&self) -> bool {
        PolicyId::ALL
            .iter()
            .all(|&id| !self.mode(id).benchmark_invalidating())
    }

    /// Returns every active `<policy>=<mode>` pair that marks `benchmark_valid = false`.
    #[must_use]
    pub fn benchmark_invalidation_reasons(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        for &id in PolicyId::ALL {
            let mode = self.mode(id);
            if mode.benchmark_invalidating() {
                reasons.push(format!("{}={}", id.spec().name, mode.name));
            }
        }
        reasons
    }

    /// Formats the deterministic `[Policy] effective:` block required at session startup (§10.2),
    /// defaulting to `guest_arch=a64`.
    #[must_use]
    pub fn format_effective_log(&self) -> String {
        self.format_effective_log_with_guest_arch("a64")
    }

    /// Formats the deterministic `[Policy] effective:` block required at session startup (§10.2)
    /// with an explicit `guest_arch` token (`"a64"` or `"a32"`, `docs/architecture.md` §6.4.1).
    #[must_use]
    pub fn format_effective_log_with_guest_arch(&self, guest_arch: &str) -> String {
        let mut out = String::from("[Policy] effective:");
        for &id in PolicyId::ALL {
            let sel = self.selection(id);
            let _ = write!(
                out,
                " {}={}({})",
                id.spec().name,
                sel.mode.name,
                sel.origin.as_str()
            );
        }
        for &exp_name in &self.enabled_experiments {
            let _ = write!(out, " exp:{exp_name}=on(env)");
        }
        let _ = write!(
            out,
            " guest_arch={guest_arch} safe_downgrades={} benchmark_compatible={} shader_policy_bits=0x{:016x}",
            self.safe_downgrades,
            self.is_benchmark_compatible(),
            self.shader_cache_policy_bits()
        );

        for &id in PolicyId::ALL {
            let sel = self.selection(id);
            if let Some(note) = sel.mode.mitigation_note {
                let _ = write!(
                    out,
                    "\n[Policy] mitigation: {}={}: {note}",
                    id.spec().name,
                    sel.mode.name
                );
            }
            if let Some(reason) = &sel.downgrade_reason {
                let _ = write!(
                    out,
                    "\n[Policy] safe_downgrade: {}={}: {reason}",
                    id.spec().name,
                    sel.mode.name
                );
            }
        }
        for (exp_name, reason) in &self.experiment_downgrades {
            let _ = write!(
                out,
                "\n[Policy] safe_downgrade: exp:{exp_name}=off: {reason}"
            );
        }

        out
    }

    /// Formats a compact `"name=mode, name=mode"` summary of policies whose active mode differs
    /// from their built-in default (empty when all policies are at default).
    #[must_use]
    pub fn format_non_default_summary(&self) -> String {
        let mut out = String::new();
        for &id in PolicyId::ALL {
            let spec = id.spec();
            let active = self.mode_name(id);
            if active == spec.default_mode {
                continue;
            }
            if !out.is_empty() {
                out.push_str(", ");
            }
            let _ = write!(out, "{}={active}", spec.name);
        }
        for &exp_name in &self.enabled_experiments {
            if !out.is_empty() {
                out.push_str(", ");
            }
            let _ = write!(out, "exp:{exp_name}=on");
        }
        out
    }

    /// Applies the settings of a game that became known after the environment and the command line
    /// were read: they change only the policies that nobody chose.
    pub fn apply_profile(&mut self, title_profile: &[(String, String)]) -> Vec<PolicyProblem> {
        let chosen = self.selections.clone();
        let mut problems = Vec::new();
        self.apply_title_profile(title_profile, RETIRED_KEY_NAMES, &mut problems);
        for &id in PolicyId::ALL {
            let origin = chosen.get(id).origin;
            if !matches!(origin, PolicyOrigin::Default | PolicyOrigin::Preset) {
                *self.selections.get_mut(id) = chosen.get(id).clone();
            }
        }
        self.enforce_requirements(&mut problems);
        problems
    }

    fn apply_title_profile(
        &mut self,
        title_profile: &[(String, String)],
        retired_keys: &[&str],
        problems: &mut Vec<PolicyProblem>,
    ) {
        let mut seen = PolicyMap::from_fn(|_| SeenEntry::Unseen);
        for (raw_key, raw_mode) in title_profile {
            let key = raw_key.trim();
            let mode_name = raw_mode.trim();
            if key.is_empty() || mode_name.is_empty() {
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(key),
                    message: String::from("title profile entry has empty policy key or mode"),
                });
                continue;
            }
            if retired_keys.contains(&key) {
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(key),
                    message: String::from("retired key is no longer supported"),
                });
                continue;
            }
            let Some(id) = PolicyId::from_name(key) else {
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(key),
                    message: String::from("unknown policy in title profile"),
                });
                continue;
            };
            let spec = id.spec();
            if spec.boundary == PolicyBoundary::Process {
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Warning,
                    policy: String::from(spec.name),
                    message: String::from(
                        "cannot override process-boundary policy from title profile",
                    ),
                });
                continue;
            }
            if seen
                .get(id)
                .record_duplicate("policy entry in title profile", spec.name, problems)
            {
                continue;
            }
            let Some(mode) = spec.find_mode(mode_name) else {
                *seen.get_mut(id) = SeenEntry::Invalid;
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(spec.name),
                    message: format!("unknown mode `{mode_name}` in title profile"),
                });
                continue;
            };
            *seen.get_mut(id) = SeenEntry::Valid;
            *self.selections.get_mut(id) = PolicySelection {
                mode,
                origin: PolicyOrigin::TitleProfile,
                downgrade_reason: None,
                downgraded_from: None,
            };
        }
    }

    fn apply_env_string(
        &mut self,
        raw: &str,
        scope: EnvScope,
        retired_keys: &[&str],
        problems: &mut Vec<PolicyProblem>,
    ) {
        let mut seen = PolicyMap::from_fn(|_| SeenEntry::Unseen);
        let mut seen_experiments: BTreeSet<&'static str> = BTreeSet::new();
        for segment in raw.split(',') {
            let item = segment.trim();
            if item.is_empty() {
                continue;
            }
            let Some((raw_key, raw_mode)) = item.split_once('=') else {
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(item),
                    message: String::from("malformed policy override (expected `policy=mode`)"),
                });
                continue;
            };
            let key = raw_key.trim();
            let mode_name = raw_mode.trim();
            if key.is_empty() || mode_name.is_empty() {
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(key),
                    message: format!("malformed policy override `{item}` (empty key or mode)"),
                });
                continue;
            }
            if retired_keys.contains(&key) {
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(key),
                    message: String::from("retired key is no longer supported"),
                });
                continue;
            }
            let Some(id) = PolicyId::from_name(key) else {
                if let Some(exp) = find_experiment(key) {
                    if !seen_experiments.insert(exp.name) {
                        problems.push(PolicyProblem {
                            severity: ProblemSeverity::Error,
                            policy: String::from(exp.name),
                            message: String::from("duplicate experimental key in VIBERDEN_POLICY"),
                        });
                        continue;
                    }
                    match mode_name {
                        "on" => {
                            if !matches!(scope, EnvScope::ProcessBoot) {
                                let _ = self.enabled_experiments.insert(exp.name);
                            }
                        }
                        "off" => {
                            if !matches!(scope, EnvScope::ProcessBoot) {
                                let _ = self.enabled_experiments.remove(exp.name);
                            }
                        }
                        _ => {
                            problems.push(PolicyProblem {
                                severity: ProblemSeverity::Error,
                                policy: String::from(exp.name),
                                message: format!(
                                    "unknown mode `{mode_name}` for experimental key (expected `on` or `off`)"
                                ),
                            });
                        }
                    }
                    continue;
                }
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(key),
                    message: String::from("unknown policy in VIBERDEN_POLICY"),
                });
                continue;
            };
            let spec = id.spec();
            if seen.get(id).record_duplicate(
                "policy override in VIBERDEN_POLICY",
                spec.name,
                problems,
            ) {
                continue;
            }
            let Some(mode) = spec.find_mode(mode_name) else {
                *seen.get_mut(id) = SeenEntry::Invalid;
                problems.push(PolicyProblem {
                    severity: ProblemSeverity::Error,
                    policy: String::from(spec.name),
                    message: format!("unknown mode `{mode_name}` in VIBERDEN_POLICY"),
                });
                continue;
            };
            *seen.get_mut(id) = SeenEntry::Valid;

            match (scope, spec.boundary) {
                (EnvScope::ProcessBoot, PolicyBoundary::Session | PolicyBoundary::Quiescent) => {
                    // Validated at boot; applied when opening each Session.
                }
                (EnvScope::SessionLocked, PolicyBoundary::Process) => {
                    let locked = self.selections.get(id);
                    let matches_boot_selection =
                        locked.mode.name == mode.name || locked.downgraded_from == Some(mode.name);
                    if !matches_boot_selection {
                        problems.push(PolicyProblem {
                            severity: ProblemSeverity::Error,
                            policy: String::from(spec.name),
                            message: format!(
                                "cannot change locked process-boundary policy from `{}` to `{}` after boot",
                                locked.mode.name,
                                mode.name
                            ),
                        });
                    }
                }
                _ => {
                    *self.selections.get_mut(id) = PolicySelection {
                        mode,
                        origin: PolicyOrigin::EnvOrCli,
                        downgrade_reason: None,
                        downgraded_from: None,
                    };
                }
            }
        }
    }

    fn enforce_requirements(&mut self, problems: &mut Vec<PolicyProblem>) {
        let specs = PolicyId::all_specs();
        enforce_requirements_on_specs(
            &specs,
            self.selections.as_mut_slice(),
            &mut self.safe_downgrades,
            problems,
        );
    }
}

fn downgrade_selection_to_exact(
    specs: &[&'static PolicySpec],
    selections: &mut [PolicySelection],
    safe_downgrades: &mut u64,
    idx: usize,
    reason: &str,
) -> Option<PolicyProblem> {
    let spec = *specs.get(idx)?;
    let sel = selections.get_mut(idx)?;
    if sel.mode.kind.is_exact() {
        return None;
    }
    let previous = sel.mode.name;
    let exact = spec.modes.iter().find(|mode| mode.kind.is_exact())?;
    let clean_reason = if reason.trim().is_empty() {
        "unspecified safe downgrade"
    } else {
        reason.trim()
    };

    *sel = PolicySelection {
        mode: exact,
        origin: PolicyOrigin::SafeDowngrade,
        downgrade_reason: Some(String::from(clean_reason)),
        downgraded_from: Some(previous),
    };
    *safe_downgrades = safe_downgrades.saturating_add(1);

    Some(PolicyProblem {
        severity: ProblemSeverity::Warning,
        policy: String::from(spec.name),
        message: format!(
            "downgraded `{previous}` -> `{}`: {clean_reason}",
            exact.name
        ),
    })
}

fn apply_downgrade_and_enforce(
    specs: &[&'static PolicySpec],
    selections: &mut [PolicySelection],
    safe_downgrades: &mut u64,
    idx: usize,
    reason: &str,
) -> Vec<PolicyProblem> {
    let mut problems = Vec::new();
    if let Some(problem) =
        downgrade_selection_to_exact(specs, selections, safe_downgrades, idx, reason)
    {
        problems.push(problem);
        enforce_requirements_on_specs(specs, selections, safe_downgrades, &mut problems);
    }
    problems
}

fn find_first_requirement_violation(
    specs: &[&'static PolicySpec],
    selections: &[PolicySelection],
    wanted_action: RequirementResolutionAction,
) -> Option<(usize, String)> {
    for (owner_idx, (&owner_spec, owner_sel)) in specs.iter().zip(selections.iter()).enumerate() {
        for req in owner_spec.requirements {
            if owner_sel.mode.name != req.when_mode {
                continue;
            }
            let Some((target_idx, &target_spec)) = specs
                .iter()
                .enumerate()
                .find(|(_, spec)| spec.name == req.requires_policy)
            else {
                continue;
            };
            let Some(target_sel) = selections.get(target_idx) else {
                continue;
            };
            if target_sel.mode.name == req.required_mode {
                continue;
            }
            let Some(target_exact) = target_spec.modes.iter().find(|mode| mode.kind.is_exact())
            else {
                continue;
            };
            let target_required_is_exact = target_exact.name == req.required_mode;
            let action = decide_requirement_action(owner_sel.mode.kind, target_required_is_exact);
            if action != wanted_action {
                continue;
            }
            return match action {
                RequirementResolutionAction::PinTargetToExact => Some((
                    target_idx,
                    format!(
                        "pinned to exact because `{}={}` requires `{}={}`",
                        owner_spec.name,
                        owner_sel.mode.name,
                        req.requires_policy,
                        req.required_mode
                    ),
                )),
                RequirementResolutionAction::DowngradeOwnerToExact => Some((
                    owner_idx,
                    format!(
                        "requires `{}={}` (actual `{}`)",
                        req.requires_policy, req.required_mode, target_sel.mode.name
                    ),
                )),
            };
        }
    }
    None
}

fn enforce_requirements_on_specs(
    specs: &[&'static PolicySpec],
    selections: &mut [PolicySelection],
    safe_downgrades: &mut u64,
    problems: &mut Vec<PolicyProblem>,
) {
    // Every fix moves one non-Exact policy strictly to Exact, and Exact modes cannot declare
    // requirements, so convergence is guaranteed within specs.len() passes. Evaluate all
    // DowngradeOwnerToExact violations before any PinTargetToExact so doomed owners never pin targets.
    for _ in 0..=specs.len() {
        let next_fix = find_first_requirement_violation(
            specs,
            selections,
            RequirementResolutionAction::DowngradeOwnerToExact,
        )
        .or_else(|| {
            find_first_requirement_violation(
                specs,
                selections,
                RequirementResolutionAction::PinTargetToExact,
            )
        });
        let Some((idx, reason)) = next_fix else {
            break;
        };
        if let Some(problem) =
            downgrade_selection_to_exact(specs, selections, safe_downgrades, idx, &reason)
        {
            problems.push(problem);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EnvScope {
    ProcessBoot,
    SessionLocked,
    AllBoundaries,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SeenEntry {
    Unseen,
    Valid,
    Invalid,
}

impl SeenEntry {
    fn record_duplicate(
        self,
        source_desc: &str,
        policy: &str,
        problems: &mut Vec<PolicyProblem>,
    ) -> bool {
        let suffix = match self {
            Self::Unseen => return false,
            Self::Valid => "keeping first value",
            Self::Invalid => "ignoring duplicate after invalid earlier entry",
        };
        problems.push(PolicyProblem {
            severity: ProblemSeverity::Error,
            policy: String::from(policy),
            message: format!("duplicate {source_desc}; {suffix}"),
        });
        true
    }
}

const fn fnv1a_byte(hash: u64, byte: u8) -> u64 {
    (hash ^ byte as u64).wrapping_mul(FNV1A_PRIME)
}

fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash = fnv1a_byte(hash, b);
    }
    hash
}

/// Reads [`ENV_POLICY_VAR`] (`VIBERDEN_POLICY`) from the process environment.
///
/// This is the sole production entrypoint allowed to inspect `VIBERDEN_POLICY`; every other crate
/// receives a resolved [`PolicySet`] instead of calling `std::env::var` directly.
pub fn read_env_policy() -> Result<Option<String>, PolicyProblem> {
    #[expect(
        clippy::disallowed_methods,
        reason = "viberden-policy is the single authorized boundary for reading VIBERDEN_POLICY"
    )]
    match std::env::var(ENV_POLICY_VAR) {
        Ok(value) => Ok(Some(value)),
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(std::env::VarError::NotUnicode(_)) => Err(PolicyProblem {
            severity: ProblemSeverity::Error,
            policy: String::from(ENV_POLICY_VAR),
            message: String::from("environment variable contains non-UTF-8 bytes"),
        }),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU64;
    use std::process::Command;

    use super::{
        DepthD24EarlyZMode, DetachedSurfaceMode, ENV_POLICY_VAR, FNV1A_OFFSET_BASIS,
        GpuResidencyMode, MemoryLayoutMode, PolicyId, PolicySelection, PolicySet,
        PresentFilterMode, ReadTrapMode, RequirementResolutionAction, apply_downgrade_and_enforce,
        decide_requirement_action, enforce_requirements_on_specs, fnv1a_update, read_env_policy,
    };
    use crate::experiments::{ACTIVE_EXPERIMENTS, RETIRED_KEY_NAMES};
    use crate::spec::{
        ModeKind, PolicyBoundary, PolicyModeSpec, PolicyOrigin, PolicyProblem, PolicyRequirement,
        PolicySpec, ProblemSeverity, validate_registry,
    };

    #[test]
    fn a_limit_of_video_memory_is_the_size_that_its_name_says() {
        assert_eq!(PolicySet::fast().vram_limit_mode().bytes(), None);
        for (mode, gib) in [("12gb", 12), ("8gb", 8), ("6gb", 6), ("4gb", 4)] {
            let chosen = PolicySet::resolve(&[], Some(&format!("vram_limit={mode}")));
            assert_eq!(chosen.problems.len(), 0);
            let bytes = chosen.effective.vram_limit_mode().bytes();
            assert_eq!(bytes.map(NonZeroU64::get), Some(gib << 30), "{mode}");
        }
    }

    #[test]
    fn a_profile_found_later_changes_only_what_nobody_chose() {
        let profile = |mode: &str| {
            [
                (String::from("memory_layout"), String::from("6gb")),
                (String::from("storage_speed"), String::from(mode)),
            ]
        };
        let mut set = PolicySet::resolve(&[], Some("memory_layout=8gb")).effective;
        assert_eq!(set.storage_speed_mode().bytes_per_sec(), None);
        assert_eq!(set.apply_profile(&profile("card")), Vec::new());
        assert_eq!(set.mode_name(PolicyId::MemoryLayout), "8gb");
        assert_eq!(set.origin(PolicyId::MemoryLayout), PolicyOrigin::EnvOrCli);
        assert_eq!(
            set.origin(PolicyId::StorageSpeed),
            PolicyOrigin::TitleProfile
        );
        let speed = set
            .storage_speed_mode()
            .bytes_per_sec()
            .map(NonZeroU64::get);
        assert_eq!(speed, Some(50_000_000));
        assert_eq!(
            PolicySet::default().apply_profile(&profile("tape")).len(),
            1
        );
    }

    #[test]
    fn workspace_policy_registry_satisfies_all_invariants() {
        let specs = PolicyId::all_specs();
        assert_eq!(specs.len(), PolicyId::COUNT);
        assert_eq!(
            validate_registry(&specs, ACTIVE_EXPERIMENTS, RETIRED_KEY_NAMES),
            Vec::<String>::new()
        );

        // Every declared policy defaults to its Exact mode in Phase 0 and round-trips by name.
        let defaults = PolicySet::default();
        assert_eq!(defaults.safe_downgrades(), 0);
        assert!(defaults.is_benchmark_compatible());
        assert_eq!(
            defaults.benchmark_invalidation_reasons(),
            Vec::<String>::new()
        );
        assert_eq!(defaults.format_non_default_summary(), "");

        for &id in PolicyId::ALL {
            assert_eq!(PolicyId::from_name(id.spec().name), Some(id));
            assert_eq!(id.spec().exact_mode(), Some(id.exact_mode()));
            assert_eq!(defaults.mode(id), id.exact_mode());
            assert_eq!(defaults.origin(id), PolicyOrigin::Default);
        }
        assert_eq!(PolicyId::from_name("nonexistent_policy"), None);
    }

    #[test]
    fn resolution_precedence_and_process_session_locking() {
        let profile = vec![
            (String::from("cpu_backend"), String::from("dynarmic-base")),
            (String::from("memory_layout"), String::from("12gb")),
            (String::from("present_filter"), String::from("lanczos")),
            (String::from("gpu_threading"), String::from("split")),
        ];

        // 1. Boot resolves Process policies and validates Session keys without applying them yet.
        let boot = PolicySet::resolve_process(Some(
            "cpu_backend=dynarmic-base, gpu_threading=exact, , bad_override",
        ));
        assert_eq!(
            boot.effective.mode_name(PolicyId::CpuBackend),
            "dynarmic-base"
        );
        assert_eq!(
            boot.effective.origin(PolicyId::CpuBackend),
            PolicyOrigin::EnvOrCli
        );
        assert_eq!(boot.effective.mode_name(PolicyId::GpuThreading), "exact");
        assert_eq!(
            boot.effective.origin(PolicyId::GpuThreading),
            PolicyOrigin::Default
        );
        assert_eq!(boot.problems.len(), 1);
        assert_eq!(boot.problems[0].severity, ProblemSeverity::Error);
        assert!(boot.problems[0].message.contains("malformed"));

        // 2. Session keeps Process locked; rejects Process override in profile; Env overrides profile.
        let session = boot.effective.resolve_session(
            &profile,
            Some("cpu_backend=dynarmic-base,gpu_threading=exact"),
        );
        assert_eq!(
            session.effective.mode_name(PolicyId::CpuBackend),
            "dynarmic-base"
        );
        assert_eq!(session.effective.mode_name(PolicyId::MemoryLayout), "12gb");
        assert_eq!(
            session.effective.origin(PolicyId::MemoryLayout),
            PolicyOrigin::TitleProfile
        );
        assert_eq!(
            session.effective.mode_name(PolicyId::PresentFilter),
            "lanczos"
        );
        assert_eq!(session.effective.mode_name(PolicyId::GpuThreading), "exact");
        assert_eq!(
            session.effective.origin(PolicyId::GpuThreading),
            PolicyOrigin::EnvOrCli
        );
        assert_eq!(
            session.effective.format_non_default_summary(),
            "cpu_backend=dynarmic-base, memory_layout=12gb, present_filter=lanczos"
        );
        assert_eq!(session.problems.len(), 1);
        assert_eq!(session.problems[0].severity, ProblemSeverity::Warning);
        assert!(session.problems[0].message.contains("process-boundary"));

        // 3. Attempting to change locked Process policy via session env override fails cleanly.
        let conflict = boot
            .effective
            .resolve_session(&[], Some("cpu_backend=interp"));
        assert_eq!(
            conflict.effective.mode_name(PolicyId::CpuBackend),
            "dynarmic-base"
        );
        assert_eq!(conflict.problems.len(), 1);
        assert_eq!(conflict.problems[0].severity, ProblemSeverity::Error);
        assert!(
            conflict.problems[0]
                .message
                .contains("locked process-boundary")
        );
    }

    #[test]
    fn resolve_session_accepts_repassed_downgraded_process_env_and_rejects_changes() {
        let mut boot =
            PolicySet::resolve_process(Some("cpu_backend=dynarmic-base,memory_layout=12gb"));
        assert_eq!(
            boot.effective
                .downgrade_to_exact(PolicyId::CpuBackend, "dynarmic DLL missing")
                .len(),
            1
        );

        // Re-passing the same boot env after Process SafeDowngrade produces 0 errors ([B2]).
        let downgraded_session = boot
            .effective
            .resolve_session(&[], Some("cpu_backend=dynarmic-base,memory_layout=12gb"));
        assert_eq!(
            downgraded_session.effective.mode_name(PolicyId::CpuBackend),
            "interp"
        );
        assert_eq!(
            downgraded_session.effective.origin(PolicyId::CpuBackend),
            PolicyOrigin::SafeDowngrade
        );
        assert_eq!(
            downgraded_session
                .effective
                .mode_name(PolicyId::MemoryLayout),
            "12gb"
        );
        assert_eq!(downgraded_session.effective.safe_downgrades(), 1);
        assert_eq!(downgraded_session.problems, Vec::new());

        // Passing a different Process mode after boot still emits Error and keeps SafeDowngrade.
        let downgraded_conflict = boot
            .effective
            .resolve_session(&[], Some("cpu_backend=dynarmic-fast"));
        assert_eq!(
            downgraded_conflict
                .effective
                .mode_name(PolicyId::CpuBackend),
            "interp"
        );
        assert_eq!(downgraded_conflict.problems.len(), 1);
        assert_eq!(
            downgraded_conflict.problems[0].severity,
            ProblemSeverity::Error
        );
        assert!(
            downgraded_conflict.problems[0]
                .message
                .contains("locked process-boundary")
        );
    }

    #[test]
    fn resolution_reports_invalid_retired_duplicate_and_malformed_entries_without_silence() {
        let profile = vec![
            (String::new(), String::from("12gb")),
            (String::from("memory_layout"), String::new()),
            (String::from("retired_probe"), String::from("on")),
            (String::from("mystery_key"), String::from("on")),
            (
                String::from("present_filter"),
                String::from("bogus_profile"),
            ),
            (String::from("memory_layout"), String::from("8gb")),
            (String::from("memory_layout"), String::from("12gb")),
        ];

        // Profile alone: duplicate valid key keeps first value ("8gb") and reports Error ([B3]).
        let profile_only = PolicySet::resolve_with_retired(&profile, None, &["retired_probe"]);
        assert_eq!(
            profile_only.effective.mode_name(PolicyId::MemoryLayout),
            "8gb"
        );
        assert_eq!(profile_only.problems.len(), 6);
        assert!(profile_only.problems.iter().any(|p| {
            p.message
                .contains("duplicate policy entry in title profile")
        }));

        let env = "no_equals, =val, key=, retired_probe=1, unknown_env=1, present_filter=bogus, \
                   memory_layout=6gb, memory_layout=12gb";

        let res = PolicySet::resolve_with_retired(&profile, Some(env), &["retired_probe"]);
        // First valid VIBERDEN_POLICY value wins over profile; duplicate is rejected (not silent overwrite).
        assert_eq!(res.effective.mode_name(PolicyId::MemoryLayout), "6gb");
        assert_eq!(res.effective.mode_name(PolicyId::PresentFilter), "bilinear");
        assert_eq!(res.problems.len(), 13);
        assert!(
            res.problems
                .iter()
                .all(|p| p.severity == ProblemSeverity::Error)
        );
        assert_eq!(
            res.problems
                .iter()
                .filter(|p| p.message.contains("empty policy key or mode"))
                .count(),
            2
        );
        assert_eq!(
            res.problems
                .iter()
                .filter(|p| p.message.contains("empty key or mode"))
                .count(),
            2
        );
        assert!(
            res.problems
                .iter()
                .any(|p| p.message.contains("retired key is no longer supported"))
        );
        assert!(res.problems.iter().any(|p| {
            p.message
                .contains("duplicate policy entry in title profile")
        }));
        assert!(
            res.problems
                .iter()
                .any(|p| p.message.contains("duplicate policy override"))
        );
        assert!(
            res.problems
                .iter()
                .any(|p| p.message.contains("unknown policy in title profile"))
        );
        assert!(
            res.problems
                .iter()
                .any(|p| p.message.contains("unknown policy in VIBERDEN_POLICY"))
        );
        assert!(
            res.problems
                .iter()
                .any(|p| p.message.contains("unknown mode `bogus_profile`"))
        );
        assert!(
            res.problems
                .iter()
                .any(|p| p.message.contains("unknown mode `bogus`"))
        );
    }

    #[test]
    fn requirement_enforcement_pins_all_relaxed_targets_for_verify_and_never_promotes() {
        // Pure rule covers all four (ModeKind, target_required_is_exact) combinations.
        assert_eq!(
            decide_requirement_action(ModeKind::Verify, true),
            RequirementResolutionAction::PinTargetToExact
        );
        assert_eq!(
            decide_requirement_action(ModeKind::Verify, false),
            RequirementResolutionAction::DowngradeOwnerToExact
        );
        assert_eq!(
            decide_requirement_action(ModeKind::Relaxed { ab_evidence: None }, true),
            RequirementResolutionAction::DowngradeOwnerToExact
        );
        assert_eq!(
            decide_requirement_action(ModeKind::Alternative, true),
            RequirementResolutionAction::DowngradeOwnerToExact
        );

        // Multi-requirement convergence: gpu_threading=verify pins all three relaxed GPU modes to exact.
        let mut res = PolicySet::resolve(
            &[],
            Some(
                "gpu_threading=verify,async_pipeline_compile=graphics,\
                 temporal_upscaler=fsr4,frame_gen=optical_flow",
            ),
        );
        assert_eq!(res.effective.mode_name(PolicyId::GpuThreading), "verify");
        assert_eq!(
            res.effective.mode_name(PolicyId::AsyncPipelineCompile),
            "off"
        );
        assert_eq!(res.effective.mode_name(PolicyId::TemporalUpscaler), "off");
        assert_eq!(res.effective.mode_name(PolicyId::FrameGen), "off");
        assert_eq!(res.effective.safe_downgrades(), 3);
        assert_eq!(res.problems.len(), 3);
        assert!(
            res.problems
                .iter()
                .all(|p| p.severity == ProblemSeverity::Warning)
        );

        // Already safe-downgraded frame_gen refuses re-promotion via set_quiescent.
        let err_repromote = res
            .effective
            .set_quiescent(PolicyId::FrameGen, "optical_flow", PolicyOrigin::EnvOrCli)
            .unwrap_err();
        assert_eq!(err_repromote.severity, ProblemSeverity::Error);
        assert_eq!(err_repromote.policy, "frame_gen");
        assert!(err_repromote.message.contains("safe-downgraded"));
        assert_eq!(res.effective.mode_name(PolicyId::FrameGen), "off");
        assert_eq!(
            res.effective.origin(PolicyId::FrameGen),
            PolicyOrigin::SafeDowngrade
        );
        assert_eq!(res.effective.safe_downgrades(), 3);

        // When required targets are already `off(default)`, zero downgrades occur, and trying to
        // enable frame_gen at a quiescent boundary while gpu_threading=verify is active triggers
        // immediate safe downgrade back to `off(safe_downgrade)`.
        let mut clean = PolicySet::resolve(&[], Some("gpu_threading=verify"));
        assert_eq!(clean.effective.safe_downgrades(), 0);
        assert_eq!(clean.problems, Vec::new());
        let warnings = clean
            .effective
            .set_quiescent(PolicyId::FrameGen, "optical_flow", PolicyOrigin::EnvOrCli)
            .unwrap();
        assert_eq!(clean.effective.mode_name(PolicyId::FrameGen), "off");
        assert_eq!(
            clean.effective.origin(PolicyId::FrameGen),
            PolicyOrigin::SafeDowngrade
        );
        assert_eq!(warnings.len(), 1);
        assert_eq!(warnings[0].policy, "frame_gen");
        // Subsequent set_quiescent on the newly safe-downgraded policy is rejected without erasing downgrade.
        assert!(
            clean
                .effective
                .set_quiescent(
                    PolicyId::FrameGen,
                    "optical_flow",
                    PolicyOrigin::RuntimeControl
                )
                .is_err()
        );
    }

    #[test]
    fn set_quiescent_refuses_overriding_safe_downgraded_policy() {
        let mut set = PolicySet::resolve(&[], Some("frame_gen=optical_flow")).effective;
        assert_eq!(set.downgrade_to_exact(PolicyId::FrameGen, "   ").len(), 1);
        let err = set
            .set_quiescent(
                PolicyId::FrameGen,
                "optical_flow",
                PolicyOrigin::RuntimeControl,
            )
            .unwrap_err();
        assert_eq!(err.severity, ProblemSeverity::Error);
        assert_eq!(err.policy, "frame_gen");
        assert!(err.message.contains("unspecified safe downgrade"));
        assert_eq!(set.mode_name(PolicyId::FrameGen), "off");
        assert_eq!(set.origin(PolicyId::FrameGen), PolicyOrigin::SafeDowngrade);
        // Even re-setting the exact mode cannot erase SafeDowngrade origin/reason.
        assert!(
            set.set_quiescent(PolicyId::FrameGen, "off", PolicyOrigin::RuntimeControl)
                .is_err()
        );
        assert_eq!(set.origin(PolicyId::FrameGen), PolicyOrigin::SafeDowngrade);
    }

    #[test]
    fn quiescent_updates_runtime_downgrades_benchmark_validity_and_shader_bits() {
        // Verify exact standard IETF FNV-1a 64-bit vector ("foobar").
        assert_eq!(
            fnv1a_update(FNV1A_OFFSET_BASIS, b"foobar"),
            0x8594_4171_f739_67e8
        );

        let mut set =
            PolicySet::resolve(&[], Some("temporal_upscaler=fsr4,present_filter=fsr1")).effective;
        let baseline_bits = set.shader_cache_policy_bits();
        assert!(set.is_benchmark_compatible());

        // Flipping a non-shader-cache policy keeps shader_cache_policy_bits unchanged.
        assert_eq!(
            set.set_quiescent(PolicyId::FrameGen, "optical_flow", PolicyOrigin::EnvOrCli)
                .unwrap(),
            Vec::new()
        );
        assert_eq!(set.shader_cache_policy_bits(), baseline_bits);
        assert!(!set.is_benchmark_compatible());
        assert_eq!(
            set.benchmark_invalidation_reasons(),
            vec![String::from("frame_gen=optical_flow")]
        );

        // Non-quiescent policy, Default/SafeDowngrade origins, and unknown mode are rejected without mutation.
        assert!(
            set.set_quiescent(PolicyId::MemoryLayout, "12gb", PolicyOrigin::EnvOrCli)
                .is_err()
        );
        assert!(
            set.set_quiescent(PolicyId::FrameGen, "dlss_g", PolicyOrigin::Default)
                .is_err()
        );
        assert_eq!(set.mode_name(PolicyId::FrameGen), "optical_flow");
        assert!(
            set.set_quiescent(PolicyId::FrameGen, "off", PolicyOrigin::SafeDowngrade)
                .is_err()
        );
        assert!(
            set.set_quiescent(PolicyId::FrameGen, "invalid_mode", PolicyOrigin::EnvOrCli)
                .is_err()
        );

        assert_eq!(
            set.set_quiescent(PolicyId::FrameGen, "dlss_g", PolicyOrigin::RuntimeControl)
                .unwrap(),
            Vec::new()
        );
        assert_eq!(set.mode_name(PolicyId::FrameGen), "dlss_g");
        assert_eq!(set.origin(PolicyId::FrameGen), PolicyOrigin::RuntimeControl);
        assert!(
            set.format_effective_log()
                .contains("frame_gen=dlss_g(control)")
        );

        // Runtime safe downgrade moves relaxed -> exact once and is idempotent on repeat.
        let warns = set.downgrade_to_exact(PolicyId::TemporalUpscaler, "black/NaN probe failed");
        assert_eq!(warns.len(), 1);
        assert_eq!(warns[0].severity, ProblemSeverity::Warning);
        assert_eq!(set.mode_name(PolicyId::TemporalUpscaler), "off");
        assert_eq!(
            set.origin(PolicyId::TemporalUpscaler),
            PolicyOrigin::SafeDowngrade
        );
        assert_eq!(set.safe_downgrades(), 1);
        assert_eq!(
            set.downgrade_to_exact(PolicyId::TemporalUpscaler, "duplicate"),
            Vec::new()
        );
        assert_eq!(set.safe_downgrades(), 1);

        // Blank downgrade reason falls back to non-empty sentinel.
        assert_eq!(set.downgrade_to_exact(PolicyId::FrameGen, "   ").len(), 1);
        assert!(set.is_benchmark_compatible());
        let log = set.format_effective_log();
        assert!(log.starts_with("[Policy] effective:"));
        assert!(log.contains("guest_arch=a64"));
        let log_a32 = set.format_effective_log_with_guest_arch("a32");
        assert!(log_a32.contains("guest_arch=a32"));
        assert!(log.contains("temporal_upscaler=off(safe_downgrade)"));
        assert!(log.contains("present_filter=fsr1(env)"));
        assert!(log.contains("safe_downgrades=2"));
        assert!(log.contains("benchmark_compatible=true"));
        assert!(
            log.contains("[Policy] safe_downgrade: temporal_upscaler=off: black/NaN probe failed")
        );
        assert!(log.contains("[Policy] safe_downgrade: frame_gen=off: unspecified safe downgrade"));

        // Flipping shader_unknown_opcode (affects_shader_cache=true) MUST change the digest and emit mitigation note.
        let relaxed_shader =
            PolicySet::resolve(&[], Some("shader_unknown_opcode=zero_nop")).effective;
        assert_ne!(relaxed_shader.shader_cache_policy_bits(), baseline_bits);
        let shader_log = relaxed_shader.format_effective_log();
        assert!(shader_log.contains("[Policy] mitigation: shader_unknown_opcode=zero_nop:"));

        // telemetry_level=off|frame stay benchmark-compatible; zone and verify invalidate benchmarks ([B1]).
        let frame_tel = PolicySet::resolve(&[], Some("telemetry_level=frame")).effective;
        assert!(frame_tel.is_benchmark_compatible());

        let zone_tel =
            PolicySet::resolve(&[], Some("telemetry_level=zone,read_trap=verify")).effective;
        assert!(!zone_tel.is_benchmark_compatible());
        assert_eq!(
            zone_tel.benchmark_invalidation_reasons(),
            vec![
                String::from("read_trap=verify"),
                String::from("telemetry_level=zone"),
            ]
        );
    }

    #[test]
    fn read_env_policy_handles_absent_present_and_non_utf8_in_isolated_subprocesses() {
        const CHILD_MODE_VAR: &str = "VIBERDEN_POLICY_TEST_CHILD_MODE";
        const TEST_FILTER: &str = "registry::tests::read_env_policy_handles_absent_present_and_non_utf8_in_isolated_subprocesses";

        #[expect(
            clippy::disallowed_methods,
            reason = "test inspects child sentinel variable to run isolated subprocess assertions"
        )]
        let child_mode = std::env::var(CHILD_MODE_VAR).ok();

        match child_mode.as_deref() {
            Some("absent") => {
                assert_eq!(read_env_policy(), Ok(None));
                return;
            }
            Some("present") => {
                assert_eq!(
                    read_env_policy(),
                    Ok(Some(String::from("gpu_threading=split")))
                );
                return;
            }
            Some("non_utf8") => {
                let err = read_env_policy().unwrap_err();
                assert_eq!(err.severity, ProblemSeverity::Error);
                assert_eq!(err.policy, ENV_POLICY_VAR);
                assert!(err.message.contains("non-UTF-8"));
                return;
            }
            Some(other) => panic!("unexpected child test mode: {other}"),
            None => {}
        }

        let exe = std::env::current_exe().unwrap();

        let absent_out = Command::new(&exe)
            .args(["--exact", TEST_FILTER])
            .env(CHILD_MODE_VAR, "absent")
            .env_remove(ENV_POLICY_VAR)
            .output()
            .unwrap();
        let absent_stdout = String::from_utf8_lossy(&absent_out.stdout);
        assert!(
            absent_out.status.success() && absent_stdout.contains("1 passed"),
            "absent child failed: stdout={absent_stdout} stderr={}",
            String::from_utf8_lossy(&absent_out.stderr)
        );

        let present_out = Command::new(&exe)
            .args(["--exact", TEST_FILTER])
            .env(CHILD_MODE_VAR, "present")
            .env(ENV_POLICY_VAR, "gpu_threading=split")
            .output()
            .unwrap();
        let present_stdout = String::from_utf8_lossy(&present_out.stdout);
        assert!(
            present_out.status.success() && present_stdout.contains("1 passed"),
            "present child failed: stdout={present_stdout} stderr={}",
            String::from_utf8_lossy(&present_out.stderr)
        );

        #[cfg(unix)]
        {
            use std::ffi::OsStr;
            use std::os::unix::ffi::OsStrExt;

            let non_utf8_out = Command::new(&exe)
                .args(["--exact", TEST_FILTER])
                .env(CHILD_MODE_VAR, "non_utf8")
                .env(ENV_POLICY_VAR, OsStr::from_bytes(b"\xff\xfe"))
                .output()
                .unwrap();
            let non_utf8_stdout = String::from_utf8_lossy(&non_utf8_out.stdout);
            assert!(
                non_utf8_out.status.success() && non_utf8_stdout.contains("1 passed"),
                "non_utf8 child failed: stdout={non_utf8_stdout} stderr={}",
                String::from_utf8_lossy(&non_utf8_out.stderr)
            );
        }
    }

    #[test]
    fn typed_policy_mode_enums_cover_every_declared_spec_mode() {
        let mem_spec_modes: Vec<&str> = PolicyId::MemoryLayout
            .spec()
            .modes
            .iter()
            .map(|m| m.name)
            .collect();
        let mem_enum_modes: Vec<&str> = MemoryLayoutMode::ALL.iter().map(|m| m.as_str()).collect();
        assert_eq!(mem_enum_modes, mem_spec_modes);

        let detached_spec_modes: Vec<&str> = PolicyId::DetachedSurface
            .spec()
            .modes
            .iter()
            .map(|m| m.name)
            .collect();
        let detached_enum_modes: Vec<&str> = DetachedSurfaceMode::ALL
            .iter()
            .map(|m| m.as_str())
            .collect();
        assert_eq!(detached_enum_modes, detached_spec_modes);

        let trap_spec_modes: Vec<&str> = PolicyId::ReadTrap
            .spec()
            .modes
            .iter()
            .map(|m| m.name)
            .collect();
        let trap_enum_modes: Vec<&str> = ReadTrapMode::ALL.iter().map(|m| m.as_str()).collect();
        assert_eq!(trap_enum_modes, trap_spec_modes);

        let mut policies = PolicySet::default();
        for &mode in MemoryLayoutMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(MemoryLayoutMode::from_mode_name(mode.as_str()), Some(mode));
            let mut problems: Vec<PolicyProblem> = Vec::new();
            let mut set = PolicySet::default();
            set.apply_title_profile(
                &[(String::from("memory_layout"), String::from(mode.as_str()))],
                &[],
                &mut problems,
            );
            assert_eq!(problems, Vec::new());
            assert_eq!(set.memory_layout_mode(), mode);
        }
        for &mode in DetachedSurfaceMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(
                DetachedSurfaceMode::from_mode_name(mode.as_str()),
                Some(mode)
            );
            let problems = policies
                .set_quiescent(
                    PolicyId::DetachedSurface,
                    mode.as_str(),
                    PolicyOrigin::TitleProfile,
                )
                .unwrap();
            assert_eq!(problems, Vec::new());
            assert_eq!(policies.detached_surface_mode(), mode);
        }
        for &mode in ReadTrapMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(ReadTrapMode::from_mode_name(mode.as_str()), Some(mode));
            let mut problems: Vec<PolicyProblem> = Vec::new();
            let mut set = PolicySet::default();
            set.apply_title_profile(
                &[(String::from("read_trap"), String::from(mode.as_str()))],
                &[],
                &mut problems,
            );
            assert_eq!(problems, Vec::new());
            assert_eq!(set.read_trap_mode(), mode);
            assert_eq!(ReadTrapMode::from_policy(&set), mode);
        }
    }

    #[test]
    fn depth_d24_early_z_mode_enum_resolution_and_shader_cache_key() {
        let spec_modes: Vec<&str> = PolicyId::DepthD24EarlyZ
            .spec()
            .modes
            .iter()
            .map(|m| m.name)
            .collect();
        let enum_modes: Vec<&str> = DepthD24EarlyZMode::ALL.iter().map(|m| m.as_str()).collect();
        assert_eq!(spec_modes, enum_modes);
        assert_eq!(
            DepthD24EarlyZMode::default(),
            DepthD24EarlyZMode::EarlyZPreserved
        );
        assert_eq!(DepthD24EarlyZMode::from_mode_name("invalid"), None);
        assert_eq!(
            PolicyId::from_name("depth_d24_early_z"),
            Some(PolicyId::DepthD24EarlyZ)
        );

        let defaults = PolicySet::defaults();
        assert_eq!(
            defaults.depth_d24_early_z_mode(),
            DepthD24EarlyZMode::EarlyZPreserved
        );
        assert!(
            defaults
                .format_effective_log()
                .contains("depth_d24_early_z=early_z_preserved")
        );
        let default_fp = defaults.shader_cache_policy_bits();

        for &mode in DepthD24EarlyZMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(
                DepthD24EarlyZMode::from_mode_name(mode.as_str()),
                Some(mode)
            );
            let mut problems: Vec<PolicyProblem> = Vec::new();
            let mut set = PolicySet::defaults();
            set.apply_title_profile(
                &[(
                    String::from("depth_d24_early_z"),
                    String::from(mode.as_str()),
                )],
                &[],
                &mut problems,
            );
            assert_eq!(problems, Vec::new());
            assert_eq!(set.depth_d24_early_z_mode(), mode);
            assert!(
                set.format_effective_log()
                    .contains(&format!("depth_d24_early_z={}", mode.as_str()))
            );
            if mode == DepthD24EarlyZMode::FailOnConflict {
                assert_ne!(set.shader_cache_policy_bits(), default_fp);
            } else {
                assert_eq!(set.shader_cache_policy_bits(), default_fp);
            }
        }
    }

    #[test]
    fn gpu_residency_mode_enum_resolution_and_verify_support() {
        let spec_modes: Vec<&str> = PolicyId::GpuResidency
            .spec()
            .modes
            .iter()
            .map(|m| m.name)
            .collect();
        let enum_modes: Vec<&str> = GpuResidencyMode::ALL.iter().map(|m| m.as_str()).collect();
        assert_eq!(spec_modes, enum_modes);
        assert_eq!(GpuResidencyMode::default(), GpuResidencyMode::Exact);
        assert_eq!(GpuResidencyMode::from_mode_name("invalid"), None);
        assert_eq!(
            PolicyId::from_name("gpu_residency"),
            Some(PolicyId::GpuResidency)
        );
        assert!(PolicyId::GpuResidency.spec().supports_verify);
        assert!(!PolicyId::GpuResidency.spec().affects_shader_cache);

        let defaults = PolicySet::defaults();
        assert_eq!(defaults.gpu_residency_mode(), GpuResidencyMode::Exact);
        assert!(
            defaults
                .format_effective_log()
                .contains("gpu_residency=exact")
        );

        for &mode in GpuResidencyMode::ALL {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(GpuResidencyMode::from_mode_name(mode.as_str()), Some(mode));
            let mut problems: Vec<PolicyProblem> = Vec::new();
            let mut set = PolicySet::defaults();
            set.apply_title_profile(
                &[(String::from("gpu_residency"), String::from(mode.as_str()))],
                &[],
                &mut problems,
            );
            assert_eq!(problems, Vec::new());
            assert_eq!(set.gpu_residency_mode(), mode);
            assert!(
                set.format_effective_log()
                    .contains(&format!("gpu_residency={}", mode.as_str()))
            );
            if mode == GpuResidencyMode::Verify {
                assert!(!set.is_benchmark_compatible());
            } else {
                assert!(set.is_benchmark_compatible());
            }
        }
    }

    #[test]
    fn present_filter_mode_enum_covers_every_declared_spec_mode() {
        let spec_modes: Vec<&str> = PolicyId::PresentFilter
            .spec()
            .modes
            .iter()
            .map(|m| m.name)
            .collect();
        let enum_modes: Vec<&str> = PresentFilterMode::ALL.iter().map(|m| m.as_str()).collect();
        assert_eq!(enum_modes, spec_modes);
        assert_eq!(PresentFilterMode::default(), PresentFilterMode::Bilinear);
        assert_eq!(PresentFilterMode::from_mode_name("unknown"), None);

        assert_eq!(PresentFilterMode::SPECS.len(), PresentFilterMode::ALL.len());
        let mut policies = PolicySet::default();
        assert_eq!(policies.present_filter_mode(), PresentFilterMode::Bilinear);
        for (idx, &mode) in PresentFilterMode::ALL.iter().enumerate() {
            assert_eq!(mode.to_string(), mode.as_str());
            assert_eq!(PresentFilterMode::from_mode_name(mode.as_str()), Some(mode));
            let spec = mode.spec();
            assert_eq!(spec, &PresentFilterMode::SPECS[idx]);
            assert_eq!(spec.mode, mode);
            assert!(spec.pass_count >= 1);
            assert_ne!(spec.display_name, "");
            let problems = policies
                .set_quiescent(
                    PolicyId::PresentFilter,
                    mode.as_str(),
                    PolicyOrigin::TitleProfile,
                )
                .unwrap();
            assert_eq!(problems, Vec::new());
            assert_eq!(policies.present_filter_mode(), mode);
        }

        let bilinear = PresentFilterMode::Bilinear.spec();
        assert_eq!(
            (
                bilinear.pass_count,
                bilinear.supports_sharpness,
                bilinear.requires_compute,
                bilinear.requires_linear_filtering,
            ),
            (1, false, false, true)
        );
        let nearest = PresentFilterMode::Nearest.spec();
        assert_eq!(
            (
                nearest.pass_count,
                nearest.supports_sharpness,
                nearest.requires_compute,
                nearest.requires_linear_filtering,
            ),
            (1, false, false, false)
        );
        for mode in [
            PresentFilterMode::Bicubic,
            PresentFilterMode::Lanczos,
            PresentFilterMode::ScaleForce,
        ] {
            let spec = mode.spec();
            assert_eq!(
                (
                    spec.pass_count,
                    spec.supports_sharpness,
                    spec.requires_compute,
                    spec.requires_linear_filtering,
                ),
                (1, false, false, true)
            );
        }
        let fsr1 = PresentFilterMode::Fsr1.spec();
        assert_eq!(
            (
                fsr1.pass_count,
                fsr1.supports_sharpness,
                fsr1.requires_compute,
                fsr1.requires_linear_filtering,
            ),
            (2, true, true, true)
        );
    }

    #[test]
    fn duplicate_entry_after_invalid_reports_ignoring_duplicate_without_applying() {
        let profile = vec![
            (String::from("memory_layout"), String::from("bogus")),
            (String::from("memory_layout"), String::from("12gb")),
        ];
        let res = PolicySet::resolve(
            &profile,
            Some("present_filter=bogus_env, present_filter=lanczos"),
        );

        assert_eq!(res.effective.mode_name(PolicyId::MemoryLayout), "auto");
        assert_eq!(res.effective.mode_name(PolicyId::PresentFilter), "bilinear");
        assert!(res.problems.iter().any(|p| {
            p.policy == "memory_layout"
                && p.message
                    .contains("ignoring duplicate after invalid earlier entry")
        }));
        assert!(res.problems.iter().any(|p| {
            p.policy == "present_filter"
                && p.message
                    .contains("ignoring duplicate after invalid earlier entry")
        }));
        assert!(
            !res.problems
                .iter()
                .any(|p| { p.message.contains("keeping first value") })
        );
    }

    #[test]
    fn downgrade_to_exact_cascades_to_dependent_relaxed_policies() {
        const LEAF_MODES: &[PolicyModeSpec] = &[
            PolicyModeSpec::exact("off"),
            PolicyModeSpec::alternative("alt", false),
        ];
        const LEAF_SPEC: PolicySpec = PolicySpec {
            name: "leaf",
            modes: LEAF_MODES,
            default_mode: "off",
            boundary: PolicyBoundary::Quiescent,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const MID_REQS: &[PolicyRequirement] = &[PolicyRequirement {
            when_mode: "alt",
            requires_policy: "leaf",
            required_mode: "alt",
        }];
        const MID_SPEC: PolicySpec = PolicySpec {
            name: "mid",
            modes: LEAF_MODES,
            default_mode: "off",
            boundary: PolicyBoundary::Quiescent,
            requirements: MID_REQS,
            affects_shader_cache: false,
            supports_verify: false,
        };
        const OWNER_REQS: &[PolicyRequirement] = &[PolicyRequirement {
            when_mode: "alt",
            requires_policy: "mid",
            required_mode: "alt",
        }];
        const OWNER_SPEC: PolicySpec = PolicySpec {
            name: "owner",
            modes: LEAF_MODES,
            default_mode: "off",
            boundary: PolicyBoundary::Quiescent,
            requirements: OWNER_REQS,
            affects_shader_cache: false,
            supports_verify: false,
        };

        let specs = [&OWNER_SPEC, &MID_SPEC, &LEAF_SPEC];
        let mut selections = [
            PolicySelection {
                mode: &OWNER_SPEC.modes[1],
                origin: PolicyOrigin::EnvOrCli,
                downgrade_reason: None,
                downgraded_from: None,
            },
            PolicySelection {
                mode: &MID_SPEC.modes[1],
                origin: PolicyOrigin::EnvOrCli,
                downgrade_reason: None,
                downgraded_from: None,
            },
            PolicySelection {
                mode: &LEAF_SPEC.modes[1],
                origin: PolicyOrigin::EnvOrCli,
                downgrade_reason: None,
                downgraded_from: None,
            },
        ];
        let mut safe_downgrades = 0;

        let problems = apply_downgrade_and_enforce(
            &specs,
            &mut selections,
            &mut safe_downgrades,
            2,
            "leaf disabled",
        );

        assert_eq!(safe_downgrades, 3);
        assert_eq!(problems.len(), 3);
        assert_eq!(problems[0].policy, "leaf");
        assert_eq!(problems[1].policy, "mid");
        assert_eq!(problems[2].policy, "owner");
        assert!(selections.iter().all(|sel| sel.mode.name == "off"));
    }

    #[test]
    fn requirement_enforcement_evaluates_all_owner_downgrades_before_pinning_targets() {
        const PIN_MODES: &[PolicyModeSpec] = &[
            PolicyModeSpec::exact("off"),
            PolicyModeSpec::alternative("alt", false),
        ];
        const TARGET_PIN: PolicySpec = PolicySpec {
            name: "target_pin",
            modes: PIN_MODES,
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const TARGET_BROKEN: PolicySpec = PolicySpec {
            name: "target_broken",
            modes: PIN_MODES,
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: &[],
            affects_shader_cache: false,
            supports_verify: false,
        };
        const OWNER_MODES: &[PolicyModeSpec] = &[
            PolicyModeSpec::exact("off"),
            PolicyModeSpec::verify("verify"),
        ];
        const OWNER_REQS: &[PolicyRequirement] = &[
            PolicyRequirement {
                when_mode: "verify",
                requires_policy: "target_pin",
                required_mode: "off",
            },
            PolicyRequirement {
                when_mode: "verify",
                requires_policy: "target_broken",
                required_mode: "alt",
            },
        ];
        const OWNER: PolicySpec = PolicySpec {
            name: "owner",
            modes: OWNER_MODES,
            default_mode: "off",
            boundary: PolicyBoundary::Session,
            requirements: OWNER_REQS,
            affects_shader_cache: false,
            supports_verify: true,
        };

        let sel =
            |spec: &'static PolicySpec, mode_idx: usize, origin: PolicyOrigin| PolicySelection {
                mode: &spec.modes[mode_idx],
                origin,
                downgrade_reason: None,
                downgraded_from: None,
            };
        let specs = [&OWNER, &TARGET_PIN, &TARGET_BROKEN];
        let mut selections = [
            sel(&OWNER, 1, PolicyOrigin::EnvOrCli),
            sel(&TARGET_PIN, 1, PolicyOrigin::EnvOrCli),
            sel(&TARGET_BROKEN, 0, PolicyOrigin::Default),
        ];
        let mut safe_downgrades = 0;
        let mut problems = Vec::new();
        enforce_requirements_on_specs(&specs, &mut selections, &mut safe_downgrades, &mut problems);

        assert_eq!(safe_downgrades, 1);
        assert_eq!(problems.len(), 1);
        assert_eq!(problems[0].policy, "owner");
        assert_eq!(selections[0].mode.name, "off");
        assert_eq!(selections[1].mode.name, "alt");
        assert_eq!(selections[1].origin, PolicyOrigin::EnvOrCli);

        // When no DowngradeOwnerToExact fires, PinTargetToExact still pins the target.
        let mut happy_selections = [
            sel(&OWNER, 1, PolicyOrigin::EnvOrCli),
            sel(&TARGET_PIN, 1, PolicyOrigin::EnvOrCli),
            sel(&TARGET_BROKEN, 1, PolicyOrigin::EnvOrCli),
        ];
        let mut happy_downgrades = 0;
        let mut happy_problems = Vec::new();
        enforce_requirements_on_specs(
            &specs,
            &mut happy_selections,
            &mut happy_downgrades,
            &mut happy_problems,
        );
        assert_eq!(happy_downgrades, 1);
        assert_eq!(happy_problems.len(), 1);
        assert_eq!(happy_problems[0].policy, "target_pin");
        assert_eq!(happy_selections[0].mode.name, "verify");
        assert_eq!(happy_selections[1].mode.name, "off");
    }

    #[test]
    fn async_pipeline_compile_defaults_off_and_prohibits_dropping_draws() {
        let spec = PolicyId::AsyncPipelineCompile.spec();
        assert_eq!(spec.default_mode, "off");
        let exact = spec.exact_mode().unwrap();
        assert_eq!(exact.name, "off");
        let graphics = spec.find_mode("graphics").unwrap();
        assert_eq!(graphics.kind, ModeKind::Relaxed { ab_evidence: None });
        let desc = graphics.mitigation_note.unwrap();
        assert!(
            !desc.to_ascii_lowercase().contains("skips graphics draws"),
            "graphics mode must not describe skipping/dropping draws (§8.6.1): {desc}"
        );
        assert!(
            desc.contains("never drops draws or dispatches"),
            "graphics mode must declare the §8.6.1 no-drop contract: {desc}"
        );
    }

    #[test]
    fn an_experimental_key_parses_logs_and_downgrades() {
        let on = PolicySet::resolve(&[], Some("gpu_threading=split,test_probe=on"));
        assert!(on.problems.is_empty(), "{:?}", on.problems);
        assert!(on.effective.experiment_enabled("test_probe"));
        let log = on.effective.format_effective_log();
        assert!(log.contains("exp:test_probe=on(env)"), "log={log}");
        assert!(
            on.effective
                .format_non_default_summary()
                .contains("exp:test_probe=on")
        );

        let off = PolicySet::resolve(&[], Some("test_probe=off"));
        assert_eq!(off.problems.len(), 0);
        assert!(!off.effective.experiment_enabled("test_probe"));
        assert!(!off.effective.format_effective_log().contains("test_probe"));

        let bad = PolicySet::resolve(&[], Some("test_probe=maybe"));
        assert_ne!(bad.problems.len(), 0);

        let dup = PolicySet::resolve(&[], Some("test_probe=on,test_probe=off"));
        assert_ne!(dup.problems.len(), 0);

        let mut downgraded = on.effective;
        downgraded.disable_experiment("test_probe", "record_trace requires exact");
        assert!(!downgraded.experiment_enabled("test_probe"));
        let dg_log = downgraded.format_effective_log();
        assert!(
            dg_log.contains(
                "[Policy] safe_downgrade: exp:test_probe=off: record_trace requires exact"
            ),
            "dg_log={dg_log}"
        );
    }
}
