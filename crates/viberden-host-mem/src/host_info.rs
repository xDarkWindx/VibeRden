//! Host operating system, CPU, and physical RAM probing for session diagnostics (`Layer 2`).
//!
//! Never panics and never installs OS exception handlers. Windows queries use thin
//! `extern "system"` FFI (`GlobalMemoryStatusEx`, `RtlGetVersion`, `RegGetValueW`); non-Windows
//! targets (Linux / Android) use pure safe `/proc` reads.

use std::thread;

/// Snapshot of host hardware and OS identity emitted in the session `[Host]` log header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostSystemInfo {
    /// Human-readable OS version string (e.g. `"Windows 10.0.26100 (x86_64)"`).
    pub os_name: String,
    /// Host CPU brand string (fallback: `std::env::consts::ARCH`).
    pub cpu_name: String,
    /// Number of logical CPU cores (`>= 1`).
    pub logical_cores: u32,
    /// Total installed physical RAM in bytes (`0` if unavailable).
    pub ram_total_bytes: u64,
    /// Currently available physical RAM in bytes (`0` if unavailable).
    pub ram_avail_bytes: u64,
}

/// Decodes a UTF-16LE `REG_SZ` buffer bounded strictly by `byte_len` bytes and the first NUL.
#[cfg(any(windows, test))]
#[must_use]
pub(crate) fn decode_utf16_reg_sz(buf: &[u16], byte_len: u32) -> Option<String> {
    let u16_count = usize::try_from(byte_len / 2).unwrap_or(0).min(buf.len());
    let slice = buf.get(..u16_count)?;
    let nul_pos = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
    let decoded = String::from_utf16_lossy(slice.get(..nul_pos)?);
    let trimmed = decoded.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Formats a Windows `major.minor.build` version tuple into the canonical `[Host]` OS string.
#[cfg(any(windows, test))]
#[must_use]
pub(crate) fn format_windows_os_version(major: u32, minor: u32, build: u32, arch: &str) -> String {
    format!("Windows {major}.{minor}.{build} ({arch})")
}

/// Extracts the first non-empty `model name` value from Linux `/proc/cpuinfo` text.
#[cfg(any(not(windows), test))]
#[must_use]
pub(crate) fn parse_proc_cpuinfo_model(content: &str) -> Option<String> {
    for line in content.lines() {
        if let Some((key, val)) = line.split_once(':')
            && key.trim().eq_ignore_ascii_case("model name")
        {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
    }
    None
}

/// Parses `MemTotal` and `MemAvailable` (in bytes) from Linux `/proc/meminfo` text.
#[cfg(any(not(windows), test))]
#[must_use]
pub(crate) fn parse_proc_meminfo_bytes(content: &str) -> (u64, u64) {
    let mut total_kib = 0_u64;
    let mut avail_kib = 0_u64;
    for line in content.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let key_trim = key.trim();
        let val_kib = rest
            .split_whitespace()
            .next()
            .and_then(|tok| tok.parse::<u64>().ok())
            .unwrap_or(0);
        if key_trim == "MemTotal" {
            total_kib = val_kib;
        } else if key_trim == "MemAvailable" {
            avail_kib = val_kib;
        }
    }
    (
        total_kib.saturating_mul(1024),
        avail_kib.saturating_mul(1024),
    )
}

/// Formats Linux/Android `/proc` contents into `(os_name, cpu_name, ram_total_bytes, ram_avail_bytes)`.
#[cfg(any(not(windows), test))]
#[must_use]
pub(crate) fn parse_proc_host_info(
    os_release_raw: Option<&str>,
    cpuinfo_raw: Option<&str>,
    meminfo_raw: Option<&str>,
    os: &str,
    arch: &str,
) -> (String, String, u64, u64) {
    let os_release = os_release_raw.map(str::trim).filter(|s| !s.is_empty());
    let os_name = match os_release {
        Some(rel) => format!("{os} {rel} ({arch})"),
        None => format!("{os} ({arch})"),
    };
    let cpu_name = cpuinfo_raw
        .and_then(parse_proc_cpuinfo_model)
        .unwrap_or_else(|| arch.to_owned());
    let (ram_total, ram_avail) = meminfo_raw.map_or((0, 0), parse_proc_meminfo_bytes);
    (os_name, cpu_name, ram_total, ram_avail)
}

/// Probes host OS, CPU model, logical core count, and physical RAM without panicking.
#[must_use]
pub fn probe_host_system_info() -> HostSystemInfo {
    let logical_cores =
        thread::available_parallelism().map_or(1, |n| u32::try_from(n.get()).unwrap_or(u32::MAX));
    #[cfg(windows)]
    let (os_name, cpu_name, ram_total_bytes, ram_avail_bytes) = {
        let (ram_total, ram_avail) = win_probe_ram_bytes();
        let os_name = win_probe_os_version()
            .unwrap_or_else(|| format!("{} ({})", std::env::consts::OS, std::env::consts::ARCH));
        let cpu_name = win_probe_cpu_name().unwrap_or_else(|| String::from(std::env::consts::ARCH));
        (os_name, cpu_name, ram_total, ram_avail)
    };
    #[cfg(not(windows))]
    let (os_name, cpu_name, ram_total_bytes, ram_avail_bytes) = {
        let os_release = std::fs::read_to_string("/proc/sys/kernel/osrelease").ok();
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok();
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok();
        parse_proc_host_info(
            os_release.as_deref(),
            cpuinfo.as_deref(),
            meminfo.as_deref(),
            std::env::consts::OS,
            std::env::consts::ARCH,
        )
    };
    HostSystemInfo {
        os_name,
        cpu_name,
        logical_cores,
        ram_total_bytes,
        ram_avail_bytes,
    }
}

#[cfg(windows)]
fn win_probe_ram_bytes() -> (u64, u64) {
    use std::mem;

    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: u32::try_from(mem::size_of::<MemoryStatusEx>()).unwrap_or(0),
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status` is properly aligned with `dw_length` set to `size_of::<MemoryStatusEx>()`.
    let ok = unsafe { GlobalMemoryStatusEx(&raw mut status) };
    if ok != 0 {
        (status.ull_total_phys, status.ull_avail_phys)
    } else {
        (0, 0)
    }
}

#[cfg(windows)]
fn win_probe_os_version() -> Option<String> {
    use std::mem;

    #[repr(C)]
    struct RtlOsVersionInfoW {
        dw_os_version_info_size: u32,
        dw_major_version: u32,
        dw_minor_version: u32,
        dw_build_number: u32,
        dw_platform_id: u32,
        sz_csd_version: [u16; 128],
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn RtlGetVersion(lp_version_information: *mut RtlOsVersionInfoW) -> i32;
    }

    let mut info = RtlOsVersionInfoW {
        dw_os_version_info_size: u32::try_from(mem::size_of::<RtlOsVersionInfoW>()).unwrap_or(0),
        dw_major_version: 0,
        dw_minor_version: 0,
        dw_build_number: 0,
        dw_platform_id: 0,
        sz_csd_version: [0_u16; 128],
    };
    // SAFETY: `info` is properly aligned with `dw_os_version_info_size` initialized.
    let status = unsafe { RtlGetVersion(&raw mut info) };
    if status == 0 {
        Some(format_windows_os_version(
            info.dw_major_version,
            info.dw_minor_version,
            info.dw_build_number,
            std::env::consts::ARCH,
        ))
    } else {
        None
    }
}

#[cfg(windows)]
fn win_probe_cpu_name() -> Option<String> {
    use std::ffi::c_void;
    use std::ptr;

    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32.cast_signed() as isize;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn RegGetValueW(
            hkey: isize,
            lp_sub_key: *const u16,
            lp_value: *const u16,
            dw_flags: u32,
            pdw_type: *mut u32,
            pv_data: *mut c_void,
            pcb_data: *mut u32,
        ) -> i32;
    }

    let sub_key: Vec<u16> = "HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0\0"
        .encode_utf16()
        .collect();
    let value_name: Vec<u16> = "ProcessorNameString\0".encode_utf16().collect();
    let mut buf = [0_u16; 256];
    let mut byte_len = u32::try_from(std::mem::size_of_val(&buf)).unwrap_or(0);
    // SAFETY: `sub_key` and `value_name` are NUL-terminated UTF-16 strings; `buf` holds `byte_len` bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            sub_key.as_ptr(),
            value_name.as_ptr(),
            RRF_RT_REG_SZ,
            ptr::null_mut(),
            buf.as_mut_ptr().cast::<c_void>(),
            &raw mut byte_len,
        )
    };
    if status != 0 {
        return None;
    }
    decode_utf16_reg_sz(&buf, byte_len)
}

/// RAII guard requesting 1 ms host timer resolution (`timeBeginPeriod(1)` on Windows) so
/// sub-15 ms `Condvar::wait_timeout` / `thread::sleep` waits do not stall at the default
/// 15.625 ms Windows OS tick during guest execution.
#[derive(Debug)]
pub struct HighResTimerGuard {
    #[cfg(windows)]
    active: bool,
}

impl HighResTimerGuard {
    /// Requests 1 ms timer resolution for the lifetime of the returned guard.
    #[must_use]
    pub fn acquire() -> Self {
        #[cfg(windows)]
        {
            #[link(name = "winmm")]
            unsafe extern "system" {
                fn timeBeginPeriod(u_period: u32) -> u32;
            }
            // SAFETY: `timeBeginPeriod(1)` is a standard process-wide WinMM timer request with no
            // pointer arguments; paired with `timeEndPeriod(1)` in `Drop` iff it returns `0`.
            let rc = unsafe { timeBeginPeriod(1) };
            Self { active: rc == 0 }
        }
        #[cfg(not(windows))]
        {
            Self {}
        }
    }
}

impl Drop for HighResTimerGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        if self.active {
            #[link(name = "winmm")]
            unsafe extern "system" {
                fn timeEndPeriod(u_period: u32) -> u32;
            }
            // SAFETY: Matches the prior successful `timeBeginPeriod(1)` call in `acquire`.
            let _ = unsafe { timeEndPeriod(1) };
            self.active = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_host_info_parsers_and_formatters() {
        assert_eq!(
            format_windows_os_version(10, 0, 26100, "x86_64"),
            "Windows 10.0.26100 (x86_64)"
        );
        // Trailing non-NUL garbage past `byte_len / 2` must not be decoded.
        assert_eq!(
            decode_utf16_reg_sz(
                &[
                    u16::from(b'A'),
                    u16::from(b'B'),
                    u16::from(b'X'),
                    u16::from(b'Y')
                ],
                4
            )
            .as_deref(),
            Some("AB")
        );
        assert_eq!(
            decode_utf16_reg_sz(&[u16::from(b' '), u16::from(b' '), 0, u16::from(b'Z')], 8),
            None
        );

        let cpuinfo =
            "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD Ryzen 7 9800X3D\n";
        assert_eq!(
            parse_proc_cpuinfo_model(cpuinfo).as_deref(),
            Some("AMD Ryzen 7 9800X3D")
        );
        assert_eq!(parse_proc_cpuinfo_model("model name\t:   \n"), None);
        assert_eq!(parse_proc_cpuinfo_model("no model line"), None);

        let meminfo = "MemTotal:       32768000 kB\nMemFree:        1000000 kB\nMemAvailable:   16384000 kB\n";
        assert_eq!(
            parse_proc_meminfo_bytes(meminfo),
            (32_768_000 * 1024, 16_384_000 * 1024)
        );
        assert_eq!(parse_proc_meminfo_bytes("invalid line\n"), (0, 0));

        assert_eq!(
            parse_proc_host_info(
                Some(" 6.8.0-generic \n"),
                Some(cpuinfo),
                Some(meminfo),
                "linux",
                "x86_64",
            ),
            (
                String::from("linux 6.8.0-generic (x86_64)"),
                String::from("AMD Ryzen 7 9800X3D"),
                32_768_000 * 1024,
                16_384_000 * 1024,
            )
        );
        assert_eq!(
            parse_proc_host_info(Some("   "), None, None, "android", "aarch64"),
            (
                String::from("android (aarch64)"),
                String::from("aarch64"),
                0,
                0,
            )
        );
    }

    #[test]
    fn probe_host_system_info_returns_valid_live_host_fields() {
        let info = probe_host_system_info();
        assert!(!info.os_name.is_empty(), "os_name must not be empty");
        assert!(!info.cpu_name.is_empty(), "cpu_name must not be empty");
        assert!(info.logical_cores >= 1, "logical_cores must be >= 1");
        assert!(
            info.ram_total_bytes >= 64 * 1024 * 1024,
            "ram_total_bytes must be >= 64 MiB, got {}",
            info.ram_total_bytes
        );
        assert!(
            info.ram_avail_bytes > 0 && info.ram_avail_bytes <= info.ram_total_bytes,
            "ram_avail_bytes={} out of 1..={}",
            info.ram_avail_bytes,
            info.ram_total_bytes
        );
        #[cfg(windows)]
        {
            assert!(
                info.os_name.starts_with("Windows ")
                    && info.os_name.contains(std::env::consts::ARCH)
                    && info.os_name.split('.').count() >= 3,
                "unexpected Windows os_name: {}",
                info.os_name
            );
            assert!(
                info.cpu_name.len() > std::env::consts::ARCH.len()
                    && info.cpu_name.contains(' ')
                    && !info.cpu_name.contains('\0'),
                "unexpected Windows cpu_name: {:?}",
                info.cpu_name
            );
        }
    }
}
