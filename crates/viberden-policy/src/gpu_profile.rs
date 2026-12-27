//! GPU timestamp profiling request read from the process environment.

use std::ffi::OsStr;
use std::path::PathBuf;

/// Enables GPU timestamp profiling; the value `cb` limits it to whole command buffers.
pub const ENV_GPU_PROFILE_VAR: &str = "VIBERDEN_GPU_PROFILE";
/// Overrides the file that receives the profile.
pub const ENV_GPU_PROFILE_LOG_VAR: &str = "VIBERDEN_GPU_PROFILE_LOG";
/// Picks the profiled submits as `first:count`; the profile names the window it used.
pub const ENV_GPU_PROFILE_WINDOW_VAR: &str = "VIBERDEN_GPU_PROFILE_WINDOW";

/// Submits profiled when none are asked for, late enough for a game to be past its loading
/// screens.
const DEFAULT_WINDOW: (u64, u64) = (1080, 4);

/// What the Vulkan backend timestamps during the profiled submit window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GpuProfileMode {
    #[default]
    Off,
    CommandBuffers,
    CommandBuffersAndDispatches,
}

/// GPU profiling request handed to the Vulkan sink.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuProfileConfig {
    pub mode: GpuProfileMode,
    /// `None` writes to `viberden_gpu_profile.log` in the system temporary directory.
    pub log_path: Option<PathBuf>,
    /// First profiled submit and how many submits follow it.
    pub window: (u64, u64),
}

impl Default for GpuProfileConfig {
    fn default() -> Self {
        Self {
            mode: GpuProfileMode::Off,
            log_path: None,
            window: DEFAULT_WINDOW,
        }
    }
}

fn parse_mode(raw: Option<&OsStr>) -> GpuProfileMode {
    match raw {
        None => GpuProfileMode::Off,
        Some(value) if value == "cb" => GpuProfileMode::CommandBuffers,
        Some(_) => GpuProfileMode::CommandBuffersAndDispatches,
    }
}

/// `first:count`; anything else keeps the default window, which the profile then names.
fn parse_window(raw: Option<&OsStr>) -> (u64, u64) {
    raw.and_then(OsStr::to_str)
        .and_then(|text| text.split_once(':'))
        .and_then(|(first, count)| Some((first.parse().ok()?, count.parse().ok()?)))
        .unwrap_or(DEFAULT_WINDOW)
}

/// Reads [`ENV_GPU_PROFILE_VAR`], [`ENV_GPU_PROFILE_LOG_VAR`] and
/// [`ENV_GPU_PROFILE_WINDOW_VAR`] from the process environment.
#[must_use]
#[expect(
    clippy::disallowed_methods,
    reason = "viberden-policy is the authorized boundary for reading VIBERDEN_* variables"
)]
pub fn read_env_gpu_profile() -> GpuProfileConfig {
    GpuProfileConfig {
        mode: parse_mode(std::env::var_os(ENV_GPU_PROFILE_VAR).as_deref()),
        log_path: std::env::var_os(ENV_GPU_PROFILE_LOG_VAR).map(PathBuf::from),
        window: parse_window(std::env::var_os(ENV_GPU_PROFILE_WINDOW_VAR).as_deref()),
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::path::PathBuf;
    use std::process::Command;

    use super::{
        DEFAULT_WINDOW, ENV_GPU_PROFILE_LOG_VAR, ENV_GPU_PROFILE_VAR, ENV_GPU_PROFILE_WINDOW_VAR,
        GpuProfileConfig, GpuProfileMode, parse_mode, parse_window, read_env_gpu_profile,
    };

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

    #[test]
    fn gpu_profile_window_is_first_and_count_or_the_default() {
        assert_eq!(parse_window(None), DEFAULT_WINDOW);
        assert_eq!(parse_window(Some(OsStr::new("20000:96"))), (20000, 96));
        assert_eq!(parse_window(Some(OsStr::new("20000"))), DEFAULT_WINDOW);
        assert_eq!(parse_window(Some(OsStr::new("a:96"))), DEFAULT_WINDOW);
        assert_eq!(parse_window(Some(OsStr::new("7:-1"))), DEFAULT_WINDOW);
    }

    #[test]
    fn read_env_gpu_profile_takes_all_three_variables_from_the_process() {
        const CHILD_VAR: &str = "VIBERDEN_TEST_READ_ENV_GPU_PROFILE";
        const TEST_FILTER: &str =
            "gpu_profile::tests::read_env_gpu_profile_takes_all_three_variables_from_the_process";

        #[expect(
            clippy::disallowed_methods,
            reason = "test child process reads its own mode selector"
        )]
        if std::env::var_os(CHILD_VAR).is_some() {
            assert_eq!(
                read_env_gpu_profile(),
                GpuProfileConfig {
                    mode: GpuProfileMode::CommandBuffers,
                    log_path: Some(PathBuf::from("profile.log")),
                    window: (20000, 96),
                }
            );
            return;
        }

        let child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", TEST_FILTER])
            .env(CHILD_VAR, "1")
            .env(ENV_GPU_PROFILE_VAR, "cb")
            .env(ENV_GPU_PROFILE_LOG_VAR, "profile.log")
            .env(ENV_GPU_PROFILE_WINDOW_VAR, "20000:96")
            .output()
            .unwrap();
        assert!(
            child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"),
            "child failed: {}",
            String::from_utf8_lossy(&child.stderr)
        );
    }
}
