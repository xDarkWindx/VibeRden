//! Host crash reporting: a native fault (access violation, illegal instruction, stack overflow)
//! that no vectored handler claims (dynarmic fastmem claims its own guest faults first) is written
//! to `--log-file` as `[HostCrash]` lines before the process dies, so it never fails in silence.

#[cfg(any(windows, test))]
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::OnceLock;

static CRASH_LOG_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Formats the `[HostCrash]` header for one native exception.
#[cfg(any(windows, test))]
pub(crate) fn format_crash_header(
    code: u32,
    pc: usize,
    pc_module: Option<(&str, usize)>,
    access: Option<(usize, usize)>,
    thread: &str,
) -> String {
    let mut line = format!("[HostCrash] code=0x{code:08x} pc=0x{pc:x}");
    if let Some((module, offset)) = pc_module {
        let _ = write!(line, " module={module}+0x{offset:x}");
    }
    if let Some((kind, addr)) = access {
        let op = match kind {
            0 => "read",
            1 => "write",
            8 => "execute",
            _ => "unknown",
        };
        let _ = write!(line, " access={op} fault_addr=0x{addr:x}");
    }
    let _ = write!(line, " thread=\"{thread}\"");
    line
}

/// Installs the process-wide unhandled exception filter writing into `path`.
pub(crate) fn install(path: PathBuf) {
    if CRASH_LOG_PATH.set(path).is_ok() {
        imp::install();
    }
}

#[cfg(windows)]
#[expect(
    unsafe_code,
    reason = "Win32 SetUnhandledExceptionFilter / module lookup FFI for host crash reporting"
)]
mod imp {
    use std::fs::OpenOptions;
    use std::io::Write as _;

    use super::{CRASH_LOG_PATH, format_crash_header};

    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const EXCEPTION_IN_PAGE_ERROR: u32 = 0xC000_0006;
    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x4;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x2;

    #[repr(C)]
    struct ExceptionRecord {
        code: u32,
        flags: u32,
        record: *mut ExceptionRecord,
        address: *mut core::ffi::c_void,
        number_parameters: u32,
        information: [usize; 15],
    }

    #[repr(C)]
    struct ExceptionPointers {
        record: *mut ExceptionRecord,
        context: *mut core::ffi::c_void,
    }

    type Filter = unsafe extern "system" fn(*mut ExceptionPointers) -> i32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(filter: Option<Filter>) -> Option<Filter>;
        fn GetModuleHandleExW(flags: u32, address: *const u16, module: *mut usize) -> i32;
        fn GetModuleFileNameW(module: usize, name: *mut u16, size: u32) -> u32;
    }

    fn module_of(addr: usize) -> Option<(String, usize)> {
        let mut base = 0usize;
        // SAFETY: FROM_ADDRESS treats the pointer as an address inside a module; UNCHANGED_REFCOUNT
        // leaves no reference to release, and `base` is a valid out pointer.
        let ok = unsafe {
            GetModuleHandleExW(
                GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS
                    | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                addr as *const u16,
                &raw mut base,
            )
        };
        if ok == 0 || base == 0 {
            return None;
        }
        let mut buf = [0u16; 260];
        // SAFETY: `base` is a loaded module handle and `buf` holds `buf.len()` u16s.
        let len = unsafe { GetModuleFileNameW(base, buf.as_mut_ptr(), 260) };
        let full = String::from_utf16_lossy(buf.get(..len as usize).unwrap_or(&[]));
        let name = full.rsplit(['\\', '/']).next().unwrap_or(&full).to_owned();
        Some((name, addr.wrapping_sub(base)))
    }

    unsafe extern "system" fn filter(info: *mut ExceptionPointers) -> i32 {
        let Some(path) = CRASH_LOG_PATH.get() else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        // SAFETY: the OS passes valid EXCEPTION_POINTERS whose record lives for this call.
        let Some(record) = (unsafe { info.as_ref() }).and_then(|p| unsafe { p.record.as_ref() })
        else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let pc = record.address as usize;
        let module = module_of(pc);
        let access = matches!(
            record.code,
            EXCEPTION_ACCESS_VIOLATION | EXCEPTION_IN_PAGE_ERROR
        )
        .then_some(record.number_parameters >= 2)
        .filter(|&has| has)
        .map(|_| (record.information[0], record.information[1]));
        let thread = std::thread::current();
        let header = format_crash_header(
            record.code,
            pc,
            module.as_ref().map(|(m, o)| (m.as_str(), *o)),
            access,
            thread.name().unwrap_or("<unnamed>"),
        );
        if let Ok(mut file) = OpenOptions::new().append(true).create(true).open(path) {
            let _ = writeln!(file, "{header}");
            // The filter runs on the faulting thread above the faulting frames, so the captured
            // stack still contains them.
            let bt = std::backtrace::Backtrace::force_capture().to_string();
            for line in bt.lines() {
                let _ = writeln!(file, "[HostCrash][bt] {}", line.trim());
            }
            let _ = file.flush();
        }
        EXCEPTION_CONTINUE_SEARCH
    }

    pub(super) fn install() {
        // SAFETY: `filter` matches LPTOP_LEVEL_EXCEPTION_FILTER and stays valid for the process.
        let _ = unsafe { SetUnhandledExceptionFilter(Some(filter)) };
    }
}

#[cfg(not(windows))]
mod imp {
    pub(super) const fn install() {}
}

#[cfg(test)]
mod tests {
    use super::format_crash_header;

    #[test]
    fn crash_header_names_code_module_access_and_thread() {
        let line = format_crash_header(
            0xC000_0005,
            0x7ff6_1234,
            Some(("viberden-cli.exe", 0x1234)),
            Some((1, 0xdead_0000)),
            "viberden-vk-compute",
        );
        assert_eq!(
            line,
            "[HostCrash] code=0xc0000005 pc=0x7ff61234 module=viberden-cli.exe+0x1234 access=write fault_addr=0xdead0000 thread=\"viberden-vk-compute\""
        );
        let bare = format_crash_header(0xC000_001D, 0x10, None, None, "<unnamed>");
        assert_eq!(
            bare,
            "[HostCrash] code=0xc000001d pc=0x10 thread=\"<unnamed>\""
        );
    }
}
