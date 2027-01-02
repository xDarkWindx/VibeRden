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
    /// Scheduling priority of this process (`"unknown"` if unavailable).
    pub process_priority: &'static str,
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
        process_priority: process_priority_name(process_priority_class()),
    }
}

/// Memory of the PC and how much of it is free, in bytes; zeros when the system does not tell.
#[cfg(windows)]
pub(crate) fn ram_bytes() -> (u64, u64) {
    win_probe_ram_bytes()
}

/// Memory of the PC and how much of it is free, in bytes; zeros when the system does not tell.
#[cfg(not(windows))]
pub(crate) fn ram_bytes() -> (u64, u64) {
    std::fs::read_to_string("/proc/meminfo").map_or((0, 0), |raw| parse_proc_meminfo_bytes(&raw))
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
    #[cfg(windows)]
    nt_active: bool,
}

impl HighResTimerGuard {
    /// Requests 0.5 ms NT timer resolution (with 1 ms WinMM fallback) for the lifetime of the
    /// returned guard so short guest sleeps and condvar timeouts do not oversleep by 1+ ms.
    #[must_use]
    pub fn acquire() -> Self {
        #[cfg(windows)]
        {
            #[link(name = "winmm")]
            unsafe extern "system" {
                fn timeBeginPeriod(u_period: u32) -> u32;
            }
            #[link(name = "ntdll")]
            unsafe extern "system" {
                fn NtSetTimerResolution(
                    desired_resolution: u32,
                    set_resolution: u8,
                    current_resolution: *mut u32,
                ) -> i32;
            }
            // SAFETY: `timeBeginPeriod(1)` is a standard process-wide WinMM timer request with no
            // pointer arguments; paired with `timeEndPeriod(1)` in `Drop` iff it returns `0`.
            let rc = unsafe { timeBeginPeriod(1) };
            let mut cur_res: u32 = 0;
            // SAFETY: `NtSetTimerResolution(5000, 1, &mut cur_res)` requests 0.5 ms (5000 * 100 ns)
            // timer resolution for this process; paired with `set_resolution = 0` in `Drop` iff
            // it succeeds (`NTSTATUS >= 0`).
            let nt_rc = unsafe { NtSetTimerResolution(5000, 1, &raw mut cur_res) };
            Self {
                active: rc == 0,
                nt_active: nt_rc >= 0,
            }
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
        {
            if self.nt_active {
                #[link(name = "ntdll")]
                unsafe extern "system" {
                    fn NtSetTimerResolution(
                        desired_resolution: u32,
                        set_resolution: u8,
                        current_resolution: *mut u32,
                    ) -> i32;
                }
                let mut cur_res: u32 = 0;
                // SAFETY: Matches the prior successful `NtSetTimerResolution(5000, 1, ..)` call.
                let _ = unsafe { NtSetTimerResolution(5000, 0, &raw mut cur_res) };
                self.nt_active = false;
            }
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
}

const NORMAL_PRIORITY_CLASS: u32 = 0x20;
const ABOVE_NORMAL_PRIORITY_CLASS: u32 = 0x8000;

fn process_priority_name(class: u32) -> &'static str {
    match class {
        0x40 => "idle",
        0x4000 => "below_normal",
        NORMAL_PRIORITY_CLASS => "normal",
        ABOVE_NORMAL_PRIORITY_CLASS => "above_normal",
        0x80 => "high",
        0x100 => "realtime",
        _ => "unknown",
    }
}

/// The Win32 priority class of this process, `0` if the host does not tell.
fn process_priority_class() -> u32 {
    #[cfg(windows)]
    {
        use std::ffi::c_void;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn GetPriorityClass(process: *mut c_void) -> u32;
        }
        // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle for this process.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: `process` is a valid handle; the call takes nothing else.
        unsafe { GetPriorityClass(process) }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Returns whether the host took the new class.
fn set_process_priority_class(class: u32) -> bool {
    #[cfg(windows)]
    {
        use std::ffi::c_void;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn SetPriorityClass(process: *mut c_void, class: u32) -> i32;
        }
        // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle for this process.
        let process = unsafe { GetCurrentProcess() };
        // SAFETY: `process` is a valid handle; the call refuses a class that does not exist.
        unsafe { SetPriorityClass(process, class) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = class;
        false
    }
}

/// Opts the calling thread into Windows High QoS (`ThreadPowerThrottling` `EXECUTION_SPEED`
/// disabled) so the OS scheduler does not demote hot emulator threads to EcoQoS when the window
/// is unfocused or hidden. Safe no-op on non-Windows targets (Linux / Android).
pub fn enable_current_thread_high_qos() -> bool {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::sync::OnceLock;

        const THREAD_POWER_THROTTLING: u32 = 4;
        const THREAD_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
        const THREAD_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;

        #[repr(C)]
        struct ThreadPowerThrottlingState {
            version: u32,
            control_mask: u32,
            state_mask: u32,
        }

        type SetThreadInformationFn =
            unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
            fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *const c_void;
        }

        static FN_PTR: OnceLock<Option<SetThreadInformationFn>> = OnceLock::new();
        let func = *FN_PTR.get_or_init(|| {
            const KERNEL32: &[u16] = &[
                b'k' as u16, b'e' as u16, b'r' as u16, b'n' as u16, b'e' as u16, b'l' as u16,
                b'3' as u16, b'2' as u16, b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
            ];
            // SAFETY: `KERNEL32` and the procedure name are valid NUL-terminated strings;
            // `SetThreadInformation` signature matches Win32 `processthreadsapi.h`.
            unsafe {
                let hmod = GetModuleHandleW(KERNEL32.as_ptr());
                if hmod.is_null() {
                    return None;
                }
                let addr = GetProcAddress(hmod, c"SetThreadInformation".as_ptr());
                if addr.is_null() {
                    None
                } else {
                    Some(std::mem::transmute::<*const c_void, SetThreadInformationFn>(addr))
                }
            }
        });
        let Some(set_thread_info) = func else {
            return false;
        };
        let state = ThreadPowerThrottlingState {
            version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
            control_mask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
            state_mask: 0,
        };
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle and `state` matches
        // `THREAD_POWER_THROTTLING_STATE` size/layout.
        unsafe {
            set_thread_info(
                GetCurrentThread(),
                THREAD_POWER_THROTTLING,
                (&raw const state).cast::<c_void>(),
                u32::try_from(std::mem::size_of::<ThreadPowerThrottlingState>()).unwrap_or(0),
            ) != 0
        }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

#[cfg(windows)]
fn set_process_high_qos(on: bool) -> bool {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    const PROCESS_POWER_THROTTLING: u32 = 4;
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 0x1;
    const PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION: u32 = 0x4;

    #[repr(C)]
    struct ProcessPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    type SetProcessInformationFn =
        unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetModuleHandleW(lp_module_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *const c_void;
    }

    static FN_PTR: OnceLock<Option<SetProcessInformationFn>> = OnceLock::new();
    let func = *FN_PTR.get_or_init(|| {
        const KERNEL32: &[u16] = &[
            b'k' as u16, b'e' as u16, b'r' as u16, b'n' as u16, b'e' as u16, b'l' as u16,
            b'3' as u16, b'2' as u16, b'.' as u16, b'd' as u16, b'l' as u16, b'l' as u16, 0,
        ];
        // SAFETY: `KERNEL32` and procedure name are NUL-terminated; signature matches Win32.
        unsafe {
            let hmod = GetModuleHandleW(KERNEL32.as_ptr());
            if hmod.is_null() {
                return None;
            }
            let addr = GetProcAddress(hmod, c"SetProcessInformation".as_ptr());
            if addr.is_null() {
                None
            } else {
                Some(std::mem::transmute::<*const c_void, SetProcessInformationFn>(addr))
            }
        }
    });
    let Some(set_proc_info) = func else {
        return false;
    };
    let state = ProcessPowerThrottlingState {
        version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        control_mask: if on {
            PROCESS_POWER_THROTTLING_EXECUTION_SPEED
                | PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION
        } else {
            0
        },
        state_mask: 0,
    };
    // SAFETY: `GetCurrentProcess` returns a valid pseudo-handle and `state` has exact WDK layout.
    unsafe {
        set_proc_info(
            GetCurrentProcess(),
            PROCESS_POWER_THROTTLING,
            (&raw const state).cast::<c_void>(),
            u32::try_from(std::mem::size_of::<ProcessPowerThrottlingState>()).unwrap_or(0),
        ) != 0
    }
}

#[cfg(windows)]
fn d3dkmt_gpu_priority_fns() -> Option<(
    unsafe extern "system" fn(*mut std::ffi::c_void, i32) -> i32,
    unsafe extern "system" fn(*mut std::ffi::c_void, *mut i32) -> i32,
)> {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type SetGpuPrioFn = unsafe extern "system" fn(*mut c_void, i32) -> i32;
    type GetGpuPrioFn = unsafe extern "system" fn(*mut c_void, *mut i32) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const i8) -> *const c_void;
    }

    static FNS: OnceLock<Option<(SetGpuPrioFn, GetGpuPrioFn)>> = OnceLock::new();
    *FNS.get_or_init(|| {
        const GDI32: &[u16] = &[
            b'g' as u16, b'd' as u16, b'i' as u16, b'3' as u16, b'2' as u16, b'.' as u16,
            b'd' as u16, b'l' as u16, b'l' as u16, 0,
        ];
        // SAFETY: `GDI32` and procedure names are NUL-terminated; signatures match `d3dkmthk.h`.
        unsafe {
            let hmod = LoadLibraryW(GDI32.as_ptr());
            if hmod.is_null() {
                return None;
            }
            let set_p = GetProcAddress(hmod, c"D3DKMTSetProcessSchedulingPriorityClass".as_ptr());
            let get_p = GetProcAddress(hmod, c"D3DKMTGetProcessSchedulingPriorityClass".as_ptr());
            if set_p.is_null() || get_p.is_null() {
                None
            } else {
                Some((
                    std::mem::transmute::<*const c_void, SetGpuPrioFn>(set_p),
                    std::mem::transmute::<*const c_void, GetGpuPrioFn>(get_p),
                ))
            }
        }
    })
}

/// RAII guard that runs a session one step above ordinary programs, opts the process out of
/// Windows background power throttling (EcoQoS / timer coalescing), and requests High WDDM GPU
/// scheduling priority (`D3DKMTSetProcessSchedulingPriorityClass`) so unfocused/hidden sessions
/// keep full CPU/GPU scheduling bandwidth.
#[derive(Debug)]
pub struct SessionPriorityGuard {
    raised: bool,
    #[cfg(windows)]
    qos_raised: bool,
    #[cfg(windows)]
    prev_gpu_priority: Option<i32>,
}

impl SessionPriorityGuard {
    /// Raises the process from normal priority for the lifetime of the returned guard.
    #[must_use]
    pub fn acquire() -> Self {
        let raised = process_priority_class() == NORMAL_PRIORITY_CLASS
            && set_process_priority_class(ABOVE_NORMAL_PRIORITY_CLASS);
        #[cfg(windows)]
        let qos_raised = set_process_high_qos(true);
        #[cfg(windows)]
        let prev_gpu_priority = {
            // `D3DKMT_SCHEDULINGPRIORITYCLASS`: 2 = Normal, 3 = AboveNormal, 4 = High.
            const D3DKMT_NORMAL: i32 = 2;
            const D3DKMT_HIGH: i32 = 4;
            if let Some((set_fn, get_fn)) = d3dkmt_gpu_priority_fns() {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetCurrentProcess() -> *mut std::ffi::c_void;
                }
                // SAFETY: `GetCurrentProcess` returns the process pseudo-handle; `cur` is valid.
                let proc_h = unsafe { GetCurrentProcess() };
                let mut cur: i32 = -1;
                if unsafe { get_fn(proc_h, &raw mut cur) } == 0 && cur == D3DKMT_NORMAL {
                    if unsafe { set_fn(proc_h, D3DKMT_HIGH) } == 0 {
                        Some(cur)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            }
        };
        Self {
            raised,
            #[cfg(windows)]
            qos_raised,
            #[cfg(windows)]
            prev_gpu_priority,
        }
    }
}

impl Drop for SessionPriorityGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            if let Some(prev) = self.prev_gpu_priority
                && let Some((set_fn, _)) = d3dkmt_gpu_priority_fns()
            {
                #[link(name = "kernel32")]
                unsafe extern "system" {
                    fn GetCurrentProcess() -> *mut std::ffi::c_void;
                }
                // SAFETY: Restores the GPU scheduling priority class saved in `acquire()`.
                let _ = unsafe { set_fn(GetCurrentProcess(), prev) };
            }
            if self.qos_raised {
                let _ = set_process_high_qos(false);
            }
        }
        if self.raised {
            let _ = set_process_priority_class(NORMAL_PRIORITY_CLASS);
        }
    }
}

/// Discovered host physical-core topology intersected with the current process affinity mask.
///
/// Each entry in [`Self::primary_core_masks`] is a single-bit logical-CPU mask for the primary
/// thread of one distinct physical core (avoiding SMT sibling contention). When multiple L3 cache
/// domains exist (e.g. dual-CCD Ryzen), cores in the largest L3 domain are placed at the end of
/// [`Self::primary_core_masks`] so GPU pipeline stages assigned from the tail share L3 cache.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PhysicalCoreTopology {
    /// One single-bit logical CPU mask per usable physical core, ordered with the largest L3
    /// domain at the end.
    pub primary_core_masks: Vec<usize>,
    /// Full usable logical CPU mask (primary + SMT siblings) per physical core, matching the
    /// exact order of [`Self::primary_core_masks`].
    pub full_core_masks: Vec<usize>,
    /// Bitwise OR of all entries in [`Self::primary_core_masks`].
    pub all_primary_mask: usize,
}

/// Pure selection logic extracting one primary logical CPU per physical core inside `process_mask`,
/// grouping the largest L3 cache domain at the tail so GPU stages co-locate inside one L3 CCD.
#[must_use]
pub fn select_physical_core_masks(
    core_masks: &[usize],
    l3_masks: &[usize],
    process_mask: usize,
) -> PhysicalCoreTopology {
    if process_mask == 0 {
        return PhysicalCoreTopology::default();
    }
    let mut entries: Vec<(usize, usize)> = Vec::new();
    for &mask in core_masks {
        let usable = mask & process_mask;
        if usable == 0 {
            continue;
        }
        let lowest = usable.isolate_lowest_one();
        if !entries.iter().any(|&(p, _)| p == lowest) {
            entries.push((lowest, usable));
        }
    }
    entries.sort_unstable_by_key(|&(p, _)| p);

    if l3_masks.len() >= 2 && entries.len() >= 2 {
        let mut best_l3 = 0_usize;
        let mut best_count = 0_usize;
        for &l3 in l3_masks {
            let cnt = entries.iter().filter(|&&(bit, _)| (bit & l3) != 0).count();
            if cnt > best_count {
                best_count = cnt;
                best_l3 = l3;
            }
        }
        if best_l3 != 0 && best_count < entries.len() {
            let mut others = Vec::with_capacity(entries.len());
            let mut preferred = Vec::with_capacity(best_count);
            for entry in entries {
                if (entry.0 & best_l3) != 0 {
                    preferred.push(entry);
                } else {
                    others.push(entry);
                }
            }
            others.extend(preferred);
            entries = others;
        }
    }

    let mut primaries = Vec::with_capacity(entries.len());
    let mut fulls = Vec::with_capacity(entries.len());
    let mut all_primary_mask = 0_usize;
    for (bit, full) in entries {
        primaries.push(bit);
        fulls.push(full);
        all_primary_mask |= bit;
    }
    PhysicalCoreTopology {
        primary_core_masks: primaries,
        full_core_masks: fulls,
        all_primary_mask,
    }
}

/// Probes usable physical cores in the current process affinity mask (Group 0 on Windows).
/// Returns an empty topology on non-Windows targets or if the OS query fails.
#[must_use]
pub fn probe_physical_core_topology() -> PhysicalCoreTopology {
    #[cfg(windows)]
    {
        use std::ffi::c_void;
        use std::mem::{MaybeUninit, size_of};
        use std::ptr;

        const RELATION_PROCESSOR_CORE: u32 = 0;
        const RELATION_CACHE: u32 = 2;
        const ERROR_INSUFFICIENT_BUFFER: u32 = 122;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SystemLogicalProcessorInformation {
            processor_mask: usize,
            relationship: u32,
            _pad: u32,
            payload: [u8; 16],
        }

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut c_void;
            fn GetProcessAffinityMask(
                h_process: *mut c_void,
                lp_process_affinity_mask: *mut usize,
                lp_system_affinity_mask: *mut usize,
            ) -> i32;
            fn GetLogicalProcessorInformation(
                buffer: *mut SystemLogicalProcessorInformation,
                returned_length: *mut u32,
            ) -> i32;
            fn GetLastError() -> u32;
        }

        let mut proc_mask: usize = 0;
        let mut sys_mask: usize = 0;
        // SAFETY: `GetCurrentProcess` returns a pseudo-handle valid for the calling process.
        let current_proc = unsafe { GetCurrentProcess() };
        // SAFETY: `current_proc` is the process pseudo-handle and `proc_mask`/`sys_mask` are valid
        // aligned out-pointers.
        let aff_ok =
            unsafe { GetProcessAffinityMask(current_proc, &raw mut proc_mask, &raw mut sys_mask) };
        if aff_ok == 0 || proc_mask == 0 {
            return PhysicalCoreTopology::default();
        }

        let mut byte_len: u32 = 0;
        // SAFETY: Passing null buffer with `byte_len = 0` queries the required buffer size.
        let rc0 = unsafe { GetLogicalProcessorInformation(ptr::null_mut(), &raw mut byte_len) };
        if rc0 != 0 {
            return PhysicalCoreTopology::default();
        }
        // SAFETY: `GetLastError` reads thread-local Win32 error state with no pointer arguments.
        if unsafe { GetLastError() } != ERROR_INSUFFICIENT_BUFFER || byte_len == 0 {
            return PhysicalCoreTopology::default();
        }
        let elem_size = size_of::<SystemLogicalProcessorInformation>();
        let count = usize::try_from(byte_len)
            .unwrap_or(0)
            .checked_div(elem_size)
            .unwrap_or(0);
        if count == 0 || count > 4096 {
            return PhysicalCoreTopology::default();
        }
        let mut buf: Vec<MaybeUninit<SystemLogicalProcessorInformation>> =
            vec![MaybeUninit::uninit(); count];
        let mut actual_len = u32::try_from(count.saturating_mul(elem_size)).unwrap_or(0);
        // SAFETY: `buf` has capacity for `count` `SystemLogicalProcessorInformation` structs
        // matching `actual_len` bytes.
        let rc1 =
            unsafe { GetLogicalProcessorInformation(buf.as_mut_ptr().cast(), &raw mut actual_len) };
        if rc1 == 0 {
            return PhysicalCoreTopology::default();
        }
        let written = usize::try_from(actual_len)
            .unwrap_or(0)
            .checked_div(elem_size)
            .unwrap_or(0)
            .min(buf.len());
        let mut core_masks = Vec::new();
        let mut l3_masks = Vec::new();
        for slot in buf.iter().take(written) {
            // SAFETY: First `written` entries were initialized by `GetLogicalProcessorInformation`.
            let info = unsafe { slot.assume_init() };
            if info.relationship == RELATION_PROCESSOR_CORE {
                core_masks.push(info.processor_mask);
            } else if info.relationship == RELATION_CACHE && info.payload[0] == 3 {
                l3_masks.push(info.processor_mask);
            }
        }
        select_physical_core_masks(&core_masks, &l3_masks, proc_mask)
    }
    #[cfg(not(windows))]
    {
        PhysicalCoreTopology::default()
    }
}

/// Raises the calling thread's OS scheduling priority one notch above normal
/// (`THREAD_PRIORITY_ABOVE_NORMAL` on Windows) so dedicated GPU pipeline threads are not
/// preempted by background OS or driver maintenance work mid-frame. Safe no-op on non-Windows.
#[must_use]
pub fn raise_current_thread_priority_above_normal() -> bool {
    #[cfg(windows)]
    {
        use std::ffi::c_void;

        const THREAD_PRIORITY_ABOVE_NORMAL: i32 = 1;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadPriority(h_thread: *mut c_void, n_priority: i32) -> i32;
        }
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle for the calling thread and
        // `THREAD_PRIORITY_ABOVE_NORMAL` (1) is a standard Win32 priority level.
        unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) != 0 }
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Pins the calling thread to `mask` (intersected with the process affinity mask by Windows) and
/// opts the thread into Windows High QoS (`ThreadPowerThrottling`) so unfocused/hidden windows do
/// not throttle hot emulator threads.
/// Returns `true` if the OS accepted the affinity mask, `false` otherwise or on non-Windows.
#[must_use]
pub fn pin_current_thread_to_mask(mask: usize) -> bool {
    let _ = enable_current_thread_high_qos();
    if mask == 0 {
        return false;
    }
    #[cfg(windows)]
    {
        use std::ffi::c_void;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThread() -> *mut c_void;
            fn SetThreadAffinityMask(
                h_thread: *mut c_void,
                dw_thread_affinity_mask: usize,
            ) -> usize;
        }
        // SAFETY: `GetCurrentThread` returns a valid pseudo-handle for the calling thread.
        let current_thread = unsafe { GetCurrentThread() };
        // SAFETY: `current_thread` is the calling thread pseudo-handle; `SetThreadAffinityMask`
        // fails cleanly (returning 0) if `mask` is not a subset of the process affinity mask.
        unsafe { SetThreadAffinityMask(current_thread, mask) != 0 }
    }
    #[cfg(not(windows))]
    {
        let _ = mask;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn a_session_runs_above_ordinary_programs_unless_the_user_chose_a_priority() {
        struct PutBack(u32);
        impl Drop for PutBack {
            fn drop(&mut self) {
                let _ = set_process_priority_class(self.0);
            }
        }
        let _put_back = PutBack(process_priority_class());
        let priority = || probe_host_system_info().process_priority;
        assert!(set_process_priority_class(NORMAL_PRIORITY_CLASS));
        let session = SessionPriorityGuard::acquire();
        assert_eq!(priority(), "above_normal");
        drop(session);
        assert_eq!(priority(), "normal");

        for (class, name) in [(0x4000, "below_normal"), (0x80, "high")] {
            assert!(set_process_priority_class(class));
            let session = SessionPriorityGuard::acquire();
            assert_eq!(priority(), name);
            drop(session);
            assert_eq!(priority(), name);
        }
    }

    #[test]
    fn pure_host_info_parsers_and_formatters() {
        assert_eq!(process_priority_name(0x40), "idle");
        assert_eq!(process_priority_name(0x100), "realtime");
        assert_eq!(process_priority_name(0), "unknown");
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
            let topo = probe_physical_core_topology();
            assert!(
                !topo.primary_core_masks.is_empty(),
                "Windows physical core probe must find >= 1 core"
            );
            assert_ne!(topo.all_primary_mask, 0);
        }
    }

    #[test]
    fn select_physical_core_masks_avoids_smt_and_groups_largest_l3_at_tail() {
        let smt_8c = [
            0x0003, 0x000C, 0x0030, 0x00C0, 0x0300, 0x0C00, 0x3000, 0xC000,
        ];
        let topo = select_physical_core_masks(&smt_8c, &[0xFFFF], 0xFFFF);
        assert_eq!(
            topo.primary_core_masks,
            vec![
                0x0001, 0x0004, 0x0010, 0x0040, 0x0100, 0x0400, 0x1000, 0x4000
            ]
        );
        assert_eq!(topo.all_primary_mask, 0x5555);

        let restricted = select_physical_core_masks(&smt_8c, &[0xFFFF], 0x00AA);
        assert_eq!(
            restricted.primary_core_masks,
            vec![0x0002, 0x0008, 0x0020, 0x0080]
        );
        assert_eq!(restricted.all_primary_mask, 0x00AA);

        let dual_ccd = [0x0003, 0x000C, 0x0030, 0x00C0, 0x0300, 0x0C00];
        let grouped = select_physical_core_masks(&dual_ccd, &[0x00FF, 0x0F00], 0x0FFF);
        assert_eq!(
            grouped.primary_core_masks,
            vec![0x0100, 0x0400, 0x0001, 0x0004, 0x0010, 0x0040]
        );
    }
}
