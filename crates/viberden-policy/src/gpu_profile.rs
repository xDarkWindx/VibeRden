//! GPU timestamp profiling request read from the process environment.

use std::ffi::OsStr;
use std::path::PathBuf;

/// Enables GPU timestamp profiling; the value `cb` limits it to whole command buffers.
pub const ENV_GPU_PROFILE_VAR: &str = "VIBERDEN_GPU_PROFILE";
/// Overrides the file that receives the profile.
pub const ENV_GPU_PROFILE_LOG_VAR: &str = "VIBERDEN_GPU_PROFILE_LOG";

/// What the Vulkan backend timestamps during the profiled submit window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuProfileMode {
    #[default]
    Off,
    CommandBuffers,
    CommandBuffersAndDispatches,
}

/// GPU profiling request handed to the Vulkan sink.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GpuProfileConfig {
    pub mode: GpuProfileMode,
    /// `None` writes to `viberden_gpu_profile.log` in the system temporary directory.
    pub log_path: Option<PathBuf>,
}

fn parse_mode(raw: Option<&OsStr>) -> GpuProfileMode {
    match raw {
        None => GpuProfileMode::Off,
        Some(value) if value == "cb" => GpuProfileMode::CommandBuffers,
        Some(_) => GpuProfileMode::CommandBuffersAndDispatches,
    }
}

/// Reads [`ENV_GPU_PROFILE_VAR`] and [`ENV_GPU_PROFILE_LOG_VAR`] from the process environment.
#[must_use]
#[expect(
    clippy::disallowed_methods,
    reason = "viberden-policy is the authorized boundary for reading VIBERDEN_* variables"
)]
pub fn read_env_gpu_profile() -> GpuProfileConfig {
    GpuProfileConfig {
        mode: parse_mode(std::env::var_os(ENV_GPU_PROFILE_VAR).as_deref()),
        log_path: std::env::var_os(ENV_GPU_PROFILE_LOG_VAR).map(PathBuf::from),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::{GpuProfileMode, parse_mode};

    #[test]
    fn gpu_profile_mode_follows_the_environment_value() {
        assert_eq!(parse_mode(None), GpuProfileMode::Off);
        assert_eq!(
            parse_mode(Some(OsStr::new("cb"))),
            GpuProfileMode::CommandBuffers
        );
        assert_eq!(
            parse_mode(Some(OsStr::new("1"))),
            GpuProfileMode::CommandBuffersAndDispatches
        );
    }
}
