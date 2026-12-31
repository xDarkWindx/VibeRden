//! Horizon OS 32-bit [`ResultCode`] bit-packing (`[0..9)` module, `[9..22)` description).
//!
//! ABI values verified against `Vibeden/src/core/hle/result.h` and `svc_results.h`.

use std::fmt;

/// Horizon OS error module identifiers (9-bit field `[0..9)`).
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorModule {
    /// Common / success module (`0`).
    Common = 0,
    /// Kernel / SVC module (`1`).
    Kernel = 1,
    /// Filesystem service module (`2`).
    Fs = 2,
    /// OS / `nn::os` module (`3`).
    Os = 3,
    /// Loader module (`9`).
    Loader = 9,
    /// CMIF IPC module (`10`).
    Cmif = 10,
    /// HIPC IPC module (`11`).
    Hipc = 11,
    /// Service manager (`sm:`) module (`21`).
    Sm = 21,
    /// TIPC IPC module (`35`).
    Tipc = 35,
    /// System settings (`set`/`set:sys`) module (`105`).
    Settings = 105,
    /// Visual interface (`vi`) module (`114`).
    Vi = 114,
    /// Time service (`time:*`) module (`116`).
    Time = 116,
    /// Account service (`acc:*`) module (`124`).
    Account = 124,
    /// Applet manager (`am`/`appletOE`/`appletAE`) module (`128`).
    Am = 128,
    /// Application performance manager (`apm`) module (`148`).
    Apm = 148,
    /// Human interface device (`hid`) module (`202`).
    Hid = 202,
}

impl ErrorModule {
    /// Returns the raw 9-bit module identifier.
    #[must_use]
    pub const fn as_u16(self) -> u16 {
        self as u16
    }
}

/// 32-bit Horizon OS result code: `module` in bits `[0..9)`, `description` in bits `[9..22)`.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct ResultCode(u32);

impl ResultCode {
    const MODULE_MASK: u32 = 0x1FF;
    const DESC_SHIFT: u32 = 9;
    const DESC_MASK: u32 = 0x1FFF;
    const MAX_MODULE: u16 = 0x1FF;
    const MAX_DESCRIPTION: u16 = 0x1FFF;

    /// Operation succeeded (`0x0000_0000`).
    pub const SUCCESS: Self = Self(0);

    /// Kernel: out of sessions (`module = 1, desc = 7`).
    pub const KERNEL_OUT_OF_SESSIONS: Self = Self::new_kernel(7);
    /// Kernel: invalid argument (`module = 1, desc = 14`).
    pub const KERNEL_INVALID_ARGUMENT: Self = Self::new_kernel(14);
    /// Kernel: not implemented (`module = 1, desc = 33`).
    pub const KERNEL_NOT_IMPLEMENTED: Self = Self::new_kernel(33);
    /// Kernel: no synchronization object (`module = 1, desc = 57`).
    pub const KERNEL_NO_SYNCHRONIZATION_OBJECT: Self = Self::new_kernel(57);
    /// Kernel: termination requested (`module = 1, desc = 59`).
    pub const KERNEL_TERMINATION_REQUESTED: Self = Self::new_kernel(59);
    /// Kernel: invalid size (`module = 1, desc = 101`).
    pub const KERNEL_INVALID_SIZE: Self = Self::new_kernel(101);
    /// Kernel: invalid address (`module = 1, desc = 102`).
    pub const KERNEL_INVALID_ADDRESS: Self = Self::new_kernel(102);
    /// Kernel: out of resource (`module = 1, desc = 103`).
    pub const KERNEL_OUT_OF_RESOURCE: Self = Self::new_kernel(103);
    /// Kernel: out of memory (`module = 1, desc = 104`).
    pub const KERNEL_OUT_OF_MEMORY: Self = Self::new_kernel(104);
    /// Kernel: out of handles (`module = 1, desc = 105`).
    pub const KERNEL_OUT_OF_HANDLES: Self = Self::new_kernel(105);
    /// Kernel: invalid current memory (`module = 1, desc = 106`).
    pub const KERNEL_INVALID_CURRENT_MEMORY: Self = Self::new_kernel(106);
    /// Kernel: invalid new memory permission (`module = 1, desc = 108`).
    pub const KERNEL_INVALID_NEW_MEMORY_PERMISSION: Self = Self::new_kernel(108);
    /// Kernel: invalid memory region (`module = 1, desc = 110`).
    pub const KERNEL_INVALID_MEMORY_REGION: Self = Self::new_kernel(110);
    /// Kernel: invalid priority (`module = 1, desc = 112`).
    pub const KERNEL_INVALID_PRIORITY: Self = Self::new_kernel(112);
    /// Kernel: invalid core ID (`module = 1, desc = 113`).
    pub const KERNEL_INVALID_CORE_ID: Self = Self::new_kernel(113);
    /// Kernel: invalid handle (`module = 1, desc = 114`).
    pub const KERNEL_INVALID_HANDLE: Self = Self::new_kernel(114);
    /// Kernel: invalid pointer (`module = 1, desc = 115`).
    pub const KERNEL_INVALID_POINTER: Self = Self::new_kernel(115);
    /// Kernel: invalid combination (`module = 1, desc = 116`).
    pub const KERNEL_INVALID_COMBINATION: Self = Self::new_kernel(116);
    /// Kernel: timed out (`module = 1, desc = 117`).
    pub const KERNEL_TIMED_OUT: Self = Self::new_kernel(117);
    /// Kernel: cancelled (`module = 1, desc = 118`).
    pub const KERNEL_CANCELLED: Self = Self::new_kernel(118);
    /// Kernel: out of range (`module = 1, desc = 119`).
    pub const KERNEL_OUT_OF_RANGE: Self = Self::new_kernel(119);
    /// Kernel: invalid enum value (`module = 1, desc = 120`).
    pub const KERNEL_INVALID_ENUM_VALUE: Self = Self::new_kernel(120);
    /// Kernel: not found (`module = 1, desc = 121`).
    pub const KERNEL_NOT_FOUND: Self = Self::new_kernel(121);
    /// Kernel: busy (`module = 1, desc = 122`).
    pub const KERNEL_BUSY: Self = Self::new_kernel(122);
    /// Kernel: session closed (`module = 1, desc = 123`).
    pub const KERNEL_SESSION_CLOSED: Self = Self::new_kernel(123);
    /// Kernel: invalid state (`module = 1, desc = 125`).
    pub const KERNEL_INVALID_STATE: Self = Self::new_kernel(125);
    /// Kernel: reserved used (`module = 1, desc = 126`).
    pub const KERNEL_RESERVED_USED: Self = Self::new_kernel(126);
    /// Kernel: port closed (`module = 1, desc = 131`).
    pub const KERNEL_PORT_CLOSED: Self = Self::new_kernel(131);
    /// Kernel: limit reached (`module = 1, desc = 132`).
    pub const KERNEL_LIMIT_REACHED: Self = Self::new_kernel(132);
    /// Kernel: out of address space (`module = 1, desc = 259`).
    pub const KERNEL_OUT_OF_ADDRESS_SPACE: Self = Self::new_kernel(259);

    /// FS: path not found (`module = 2, desc = 1`).
    pub const FS_PATH_NOT_FOUND: Self = Self::new_module(ErrorModule::Fs, 1);
    /// FS: path already exists (`module = 2, desc = 2`).
    pub const FS_PATH_ALREADY_EXISTS: Self = Self::new_module(ErrorModule::Fs, 2);
    /// FS: target locked (`module = 2, desc = 7`, `2002-0007`).
    pub const FS_TARGET_LOCKED: Self = Self::new_module(ErrorModule::Fs, 7);
    /// FS: target not found (`module = 2, desc = 1002`, `2002-1002`).
    pub const FS_TARGET_NOT_FOUND: Self = Self::new_module(ErrorModule::Fs, 1002);
    /// FS: not implemented (`module = 2, desc = 3001`).
    pub const FS_NOT_IMPLEMENTED: Self = Self::new_module(ErrorModule::Fs, 3001);
    /// FS: out of range (`module = 2, desc = 3005`).
    pub const FS_OUT_OF_RANGE: Self = Self::new_module(ErrorModule::Fs, 3005);
    /// FS: invalid argument (`module = 2, desc = 6001`).
    pub const FS_INVALID_ARGUMENT: Self = Self::new_module(ErrorModule::Fs, 6001);
    /// FS: invalid path (`module = 2, desc = 6002`).
    pub const FS_INVALID_PATH: Self = Self::new_module(ErrorModule::Fs, 6002);
    /// FS: too long path (`module = 2, desc = 6003`).
    pub const FS_TOO_LONG_PATH: Self = Self::new_module(ErrorModule::Fs, 6003);
    /// FS: invalid character (`module = 2, desc = 6004`).
    pub const FS_INVALID_CHARACTER: Self = Self::new_module(ErrorModule::Fs, 6004);
    /// FS: invalid path format (`module = 2, desc = 6005`).
    pub const FS_INVALID_PATH_FORMAT: Self = Self::new_module(ErrorModule::Fs, 6005);
    /// FS: invalid offset (`module = 2, desc = 6061`).
    pub const FS_INVALID_OFFSET: Self = Self::new_module(ErrorModule::Fs, 6061);
    /// FS: invalid size (`module = 2, desc = 6062`).
    pub const FS_INVALID_SIZE: Self = Self::new_module(ErrorModule::Fs, 6062);
    /// FS: invalid open mode (`module = 2, desc = 6072`).
    pub const FS_INVALID_OPEN_MODE: Self = Self::new_module(ErrorModule::Fs, 6072);
    /// FS: file extension without `AllowAppend` (`module = 2, desc = 6201`).
    pub const FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND: Self =
        Self::new_module(ErrorModule::Fs, 6201);
    /// FS: read not permitted (`module = 2, desc = 6202`).
    pub const FS_READ_NOT_PERMITTED: Self = Self::new_module(ErrorModule::Fs, 6202);
    /// FS: write not permitted (`module = 2, desc = 6203`).
    pub const FS_WRITE_NOT_PERMITTED: Self = Self::new_module(ErrorModule::Fs, 6203);
    /// FS: permission denied (`module = 2, desc = 6400`).
    pub const FS_PERMISSION_DENIED: Self = Self::new_module(ErrorModule::Fs, 6400);

    /// CMIF: invalid header size (`module = 10, desc = 201`).
    pub const CMIF_INVALID_HEADER_SIZE: Self = Self::new_module(ErrorModule::Cmif, 201);
    /// CMIF: invalid header (`module = 10, desc = 202`).
    pub const CMIF_INVALID_HEADER: Self = Self::new_module(ErrorModule::Cmif, 202);
    /// CMIF: invalid in raw size (`module = 10, desc = 232`).
    pub const CMIF_INVALID_IN_RAW_SIZE: Self = Self::new_module(ErrorModule::Cmif, 232);
    /// CMIF: invalid out raw size (`module = 10, desc = 233`).
    pub const CMIF_INVALID_OUT_RAW_SIZE: Self = Self::new_module(ErrorModule::Cmif, 233);
    /// CMIF: invalid in object count (`module = 10, desc = 234`).
    pub const CMIF_INVALID_IN_OBJECT_COUNT: Self = Self::new_module(ErrorModule::Cmif, 234);
    /// CMIF: invalid out object count (`module = 10, desc = 235`).
    pub const CMIF_INVALID_OUT_OBJECT_COUNT: Self = Self::new_module(ErrorModule::Cmif, 235);
    /// CMIF: invalid in object (`module = 10, desc = 236`).
    pub const CMIF_INVALID_IN_OBJECT: Self = Self::new_module(ErrorModule::Cmif, 236);
    /// CMIF: target not found (`module = 10, desc = 261`).
    pub const CMIF_TARGET_NOT_FOUND: Self = Self::new_module(ErrorModule::Cmif, 261);

    /// HIPC: not supported (`module = 11, desc = 1`).
    pub const HIPC_NOT_SUPPORTED: Self = Self::new_module(ErrorModule::Hipc, 1);
    /// HIPC: invalid message (`module = 11, desc = 102`).
    pub const HIPC_INVALID_MESSAGE: Self = Self::new_module(ErrorModule::Hipc, 102);
    /// HIPC: domain already converted (`module = 11, desc = 201`).
    pub const HIPC_DOMAIN_ALREADY_CONVERTED: Self = Self::new_module(ErrorModule::Hipc, 201);
    /// HIPC: session closed (`module = 11, desc = 301`).
    pub const HIPC_SESSION_CLOSED: Self = Self::new_module(ErrorModule::Hipc, 301);

    /// SM: invalid client (`module = 21, desc = 2`).
    pub const SM_INVALID_CLIENT: Self = Self::new_module(ErrorModule::Sm, 2);
    /// SM: already registered (`module = 21, desc = 4`).
    pub const SM_ALREADY_REGISTERED: Self = Self::new_module(ErrorModule::Sm, 4);
    /// SM: invalid service name (`module = 21, desc = 6`).
    pub const SM_INVALID_SERVICE_NAME: Self = Self::new_module(ErrorModule::Sm, 6);
    /// SM: not registered (`module = 21, desc = 7`).
    pub const SM_NOT_REGISTERED: Self = Self::new_module(ErrorModule::Sm, 7);

    /// VI: operation failed (`module = 114, desc = 1`).
    pub const VI_OPERATION_FAILED: Self = Self::new_module(ErrorModule::Vi, 1);
    /// VI: permission denied (`module = 114, desc = 5`).
    pub const VI_PERMISSION_DENIED: Self = Self::new_module(ErrorModule::Vi, 5);
    /// VI: not supported (`module = 114, desc = 6`).
    pub const VI_NOT_SUPPORTED: Self = Self::new_module(ErrorModule::Vi, 6);
    /// VI: not found (`module = 114, desc = 7`).
    pub const VI_NOT_FOUND: Self = Self::new_module(ErrorModule::Vi, 7);

    /// Time: permission denied (`module = 116, desc = 1`).
    pub const TIME_PERMISSION_DENIED: Self = Self::new_module(ErrorModule::Time, 1);
    /// Time: clock source ID mismatch (`module = 116, desc = 102`).
    pub const TIME_CLOCK_MISMATCH: Self = Self::new_module(ErrorModule::Time, 102);
    /// Time: clock uninitialized (`module = 116, desc = 103`).
    pub const TIME_CLOCK_UNINITIALIZED: Self = Self::new_module(ErrorModule::Time, 103);
    /// Time: arithmetic overflow (`module = 116, desc = 201`).
    pub const TIME_OVERFLOW: Self = Self::new_module(ErrorModule::Time, 201);
    /// Time: invalid argument (`module = 116, desc = 901`).
    pub const TIME_INVALID_ARGUMENT: Self = Self::new_module(ErrorModule::Time, 901);
    /// Time: time zone out of range (`module = 116, desc = 902`).
    pub const TIME_ZONE_OUT_OF_RANGE: Self = Self::new_module(ErrorModule::Time, 902);

    /// Account: invalid user ID (`module = 124, desc = 20`).
    pub const ACC_INVALID_USER_ID: Self = Self::new_module(ErrorModule::Account, 20);
    /// Account: invalid array / buffer length (`module = 124, desc = 32`).
    pub const ACC_INVALID_ARRAY_LENGTH: Self = Self::new_module(ErrorModule::Account, 32);
    /// Account: application info already initialized (`module = 124, desc = 41`).
    pub const ACC_APPLICATION_INFO_ALREADY_INITIALIZED: Self =
        Self::new_module(ErrorModule::Account, 41);

    /// AM: no data in channel (`module = 128, desc = 2`).
    pub const AM_NO_DATA_IN_CHANNEL: Self = Self::new_module(ErrorModule::Am, 2);
    /// AM: no messages (`module = 128, desc = 3`).
    pub const AM_NO_MESSAGES: Self = Self::new_module(ErrorModule::Am, 3);

    const fn new_kernel(description: u16) -> Self {
        Self::new_module(ErrorModule::Kernel, description)
    }

    const fn new_module(module: ErrorModule, description: u16) -> Self {
        // Disjoint bitfields [0..9) and [9..22).
        Self((module as u32).wrapping_add((description as u32) << Self::DESC_SHIFT))
    }

    /// Wraps a raw 32-bit Horizon OS result code without masking.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Packs `(module, description)` into a [`ResultCode`], rejecting values outside the 9-bit
    /// module (`0..=511`) or 13-bit description (`0..=8191`) fields.
    #[must_use]
    pub const fn from_parts(module: u16, description: u16) -> Option<Self> {
        if module > Self::MAX_MODULE || description > Self::MAX_DESCRIPTION {
            return None;
        }
        // Disjoint bitfields [0..9) and [9..22).
        Some(Self(
            (module as u32).wrapping_add((description as u32) << Self::DESC_SHIFT),
        ))
    }

    /// Returns the raw 32-bit wire representation.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Extracts the 9-bit module field (`bits [0..9)`).
    #[must_use]
    pub const fn module(self) -> u16 {
        (self.0 & Self::MODULE_MASK) as u16
    }

    /// Extracts the 13-bit description field (`bits [9..22)`).
    #[must_use]
    pub const fn description(self) -> u16 {
        ((self.0 >> Self::DESC_SHIFT) & Self::DESC_MASK) as u16
    }

    /// Returns `true` when this code is [`Self::SUCCESS`] (`0`).
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }

    /// Returns `true` when this code represents a non-zero error.
    #[must_use]
    pub const fn is_error(self) -> bool {
        self.0 != 0
    }
}

impl fmt::Display for ResultCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "ResultCode(0x{:08X}, mod={}, desc={})",
            self.0,
            self.module(),
            self.description()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::{ErrorModule, ResultCode};

    #[test]
    fn result_code_pack_unpack_and_bounds() {
        assert_eq!(ResultCode::SUCCESS.raw(), 0);
        assert!(ResultCode::SUCCESS.is_success());
        assert!(!ResultCode::SUCCESS.is_error());
        assert_eq!(ResultCode::SUCCESS.module(), 0);
        assert_eq!(ResultCode::SUCCESS.description(), 0);
        assert_eq!(ResultCode::default(), ResultCode::SUCCESS);

        let max = ResultCode::from_parts(0x1FF, 0x1FFF).unwrap();
        assert_eq!(max.module(), 0x1FF);
        assert_eq!(max.description(), 0x1FFF);
        assert_eq!(max.raw(), 0x003F_FFFF);
        assert!(!max.is_success());
        assert!(max.is_error());

        // Reject out-of-range module or description without silent truncation.
        assert_eq!(ResultCode::from_parts(0x200, 0), None);
        assert_eq!(ResultCode::from_parts(0, 0x2000), None);
        assert_eq!(ResultCode::from_parts(u16::MAX, u16::MAX), None);

        // Round-trip through from_raw and verify reserved top bits do not leak into fields.
        let with_reserved = ResultCode::from_raw(0xFFC0_0000 | (0x2A << 9) | 0x15);
        assert_eq!(with_reserved.module(), ErrorModule::Sm.as_u16());
        assert_eq!(with_reserved.description(), 42);
        assert!(with_reserved.to_string().contains("mod=21, desc=42"));
    }

    #[test]
    fn error_module_discriminants_and_kernel_constants_match_hos_abi() {
        assert_eq!(ErrorModule::Common.as_u16(), 0);
        assert_eq!(ErrorModule::Kernel.as_u16(), 1);
        assert_eq!(ErrorModule::Fs.as_u16(), 2);
        assert_eq!(ErrorModule::Os.as_u16(), 3);
        assert_eq!(ErrorModule::Loader.as_u16(), 9);
        assert_eq!(ErrorModule::Cmif.as_u16(), 10);
        assert_eq!(ErrorModule::Hipc.as_u16(), 11);
        assert_eq!(ErrorModule::Sm.as_u16(), 21);
        assert_eq!(ErrorModule::Tipc.as_u16(), 35);
        assert_eq!(ErrorModule::Settings.as_u16(), 105);
        assert_eq!(ErrorModule::Vi.as_u16(), 114);
        assert_eq!(ErrorModule::Time.as_u16(), 116);
        assert_eq!(ErrorModule::Am.as_u16(), 128);
        assert_eq!(ErrorModule::Apm.as_u16(), 148);
        assert_eq!(ErrorModule::Hid.as_u16(), 202);

        let expected: &[(ResultCode, u16)] = &[
            (ResultCode::KERNEL_OUT_OF_SESSIONS, 7),
            (ResultCode::KERNEL_INVALID_ARGUMENT, 14),
            (ResultCode::KERNEL_NOT_IMPLEMENTED, 33),
            (ResultCode::KERNEL_NO_SYNCHRONIZATION_OBJECT, 57),
            (ResultCode::KERNEL_TERMINATION_REQUESTED, 59),
            (ResultCode::KERNEL_INVALID_SIZE, 101),
            (ResultCode::KERNEL_INVALID_ADDRESS, 102),
            (ResultCode::KERNEL_OUT_OF_RESOURCE, 103),
            (ResultCode::KERNEL_OUT_OF_MEMORY, 104),
            (ResultCode::KERNEL_OUT_OF_HANDLES, 105),
            (ResultCode::KERNEL_INVALID_CURRENT_MEMORY, 106),
            (ResultCode::KERNEL_INVALID_NEW_MEMORY_PERMISSION, 108),
            (ResultCode::KERNEL_INVALID_MEMORY_REGION, 110),
            (ResultCode::KERNEL_INVALID_PRIORITY, 112),
            (ResultCode::KERNEL_INVALID_CORE_ID, 113),
            (ResultCode::KERNEL_INVALID_HANDLE, 114),
            (ResultCode::KERNEL_INVALID_POINTER, 115),
            (ResultCode::KERNEL_INVALID_COMBINATION, 116),
            (ResultCode::KERNEL_TIMED_OUT, 117),
            (ResultCode::KERNEL_CANCELLED, 118),
            (ResultCode::KERNEL_OUT_OF_RANGE, 119),
            (ResultCode::KERNEL_INVALID_ENUM_VALUE, 120),
            (ResultCode::KERNEL_NOT_FOUND, 121),
            (ResultCode::KERNEL_BUSY, 122),
            (ResultCode::KERNEL_SESSION_CLOSED, 123),
            (ResultCode::KERNEL_INVALID_STATE, 125),
            (ResultCode::KERNEL_RESERVED_USED, 126),
            (ResultCode::KERNEL_PORT_CLOSED, 131),
            (ResultCode::KERNEL_LIMIT_REACHED, 132),
            (ResultCode::KERNEL_OUT_OF_ADDRESS_SPACE, 259),
        ];

        for &(code, desc) in expected {
            assert_eq!(code.module(), ErrorModule::Kernel.as_u16());
            assert_eq!(code.description(), desc);
            assert_eq!(code.raw(), 1_u32 | (u32::from(desc) << 9));
            assert!(code.is_error());
        }
    }

    #[test]
    fn round2_service_and_ipc_result_codes_match_hos_abi() {
        let expected: &[(ResultCode, ErrorModule, u16)] = &[
            (ResultCode::FS_PATH_NOT_FOUND, ErrorModule::Fs, 1),
            (ResultCode::FS_PATH_ALREADY_EXISTS, ErrorModule::Fs, 2),
            (ResultCode::FS_TARGET_LOCKED, ErrorModule::Fs, 7),
            (ResultCode::FS_TARGET_NOT_FOUND, ErrorModule::Fs, 1002),
            (ResultCode::FS_NOT_IMPLEMENTED, ErrorModule::Fs, 3001),
            (ResultCode::FS_OUT_OF_RANGE, ErrorModule::Fs, 3005),
            (ResultCode::FS_INVALID_ARGUMENT, ErrorModule::Fs, 6001),
            (ResultCode::FS_INVALID_PATH, ErrorModule::Fs, 6002),
            (ResultCode::FS_TOO_LONG_PATH, ErrorModule::Fs, 6003),
            (ResultCode::FS_INVALID_CHARACTER, ErrorModule::Fs, 6004),
            (ResultCode::FS_INVALID_PATH_FORMAT, ErrorModule::Fs, 6005),
            (ResultCode::FS_INVALID_OFFSET, ErrorModule::Fs, 6061),
            (ResultCode::FS_INVALID_SIZE, ErrorModule::Fs, 6062),
            (ResultCode::FS_INVALID_OPEN_MODE, ErrorModule::Fs, 6072),
            (
                ResultCode::FS_FILE_EXTENSION_WITHOUT_ALLOW_APPEND,
                ErrorModule::Fs,
                6201,
            ),
            (ResultCode::FS_READ_NOT_PERMITTED, ErrorModule::Fs, 6202),
            (ResultCode::FS_WRITE_NOT_PERMITTED, ErrorModule::Fs, 6203),
            (ResultCode::FS_PERMISSION_DENIED, ErrorModule::Fs, 6400),
            (ResultCode::CMIF_INVALID_HEADER_SIZE, ErrorModule::Cmif, 201),
            (ResultCode::CMIF_INVALID_HEADER, ErrorModule::Cmif, 202),
            (ResultCode::CMIF_INVALID_IN_RAW_SIZE, ErrorModule::Cmif, 232),
            (
                ResultCode::CMIF_INVALID_OUT_RAW_SIZE,
                ErrorModule::Cmif,
                233,
            ),
            (
                ResultCode::CMIF_INVALID_IN_OBJECT_COUNT,
                ErrorModule::Cmif,
                234,
            ),
            (
                ResultCode::CMIF_INVALID_OUT_OBJECT_COUNT,
                ErrorModule::Cmif,
                235,
            ),
            (ResultCode::CMIF_INVALID_IN_OBJECT, ErrorModule::Cmif, 236),
            (ResultCode::CMIF_TARGET_NOT_FOUND, ErrorModule::Cmif, 261),
            (ResultCode::HIPC_NOT_SUPPORTED, ErrorModule::Hipc, 1),
            (ResultCode::HIPC_INVALID_MESSAGE, ErrorModule::Hipc, 102),
            (
                ResultCode::HIPC_DOMAIN_ALREADY_CONVERTED,
                ErrorModule::Hipc,
                201,
            ),
            (ResultCode::HIPC_SESSION_CLOSED, ErrorModule::Hipc, 301),
            (ResultCode::SM_INVALID_CLIENT, ErrorModule::Sm, 2),
            (ResultCode::SM_ALREADY_REGISTERED, ErrorModule::Sm, 4),
            (ResultCode::SM_INVALID_SERVICE_NAME, ErrorModule::Sm, 6),
            (ResultCode::SM_NOT_REGISTERED, ErrorModule::Sm, 7),
            (ResultCode::VI_OPERATION_FAILED, ErrorModule::Vi, 1),
            (ResultCode::VI_PERMISSION_DENIED, ErrorModule::Vi, 5),
            (ResultCode::VI_NOT_SUPPORTED, ErrorModule::Vi, 6),
            (ResultCode::VI_NOT_FOUND, ErrorModule::Vi, 7),
            (ResultCode::TIME_PERMISSION_DENIED, ErrorModule::Time, 1),
            (ResultCode::TIME_CLOCK_MISMATCH, ErrorModule::Time, 102),
            (ResultCode::TIME_CLOCK_UNINITIALIZED, ErrorModule::Time, 103),
            (ResultCode::TIME_OVERFLOW, ErrorModule::Time, 201),
            (ResultCode::TIME_INVALID_ARGUMENT, ErrorModule::Time, 901),
            (ResultCode::TIME_ZONE_OUT_OF_RANGE, ErrorModule::Time, 902),
            (ResultCode::AM_NO_DATA_IN_CHANNEL, ErrorModule::Am, 2),
            (ResultCode::AM_NO_MESSAGES, ErrorModule::Am, 3),
        ];

        assert_eq!(ResultCode::FS_TARGET_LOCKED.raw(), 0x0000_0E02);
        assert_eq!(ResultCode::FS_TARGET_NOT_FOUND.raw(), 0x0007_D402);
        for &(code, module, desc) in expected {
            assert_eq!(code.module(), module.as_u16());
            assert_eq!(code.description(), desc);
            assert_eq!(
                code.raw(),
                u32::from(module.as_u16()) | (u32::from(desc) << 9)
            );
            assert!(code.is_error());
        }
    }
}
