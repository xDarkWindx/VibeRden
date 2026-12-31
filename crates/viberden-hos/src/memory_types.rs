//! Horizon OS memory ABI types (`AddressSpaceKind`, `MemoryState`, `MemoryPermission`,
//! `MemoryAttribute`, `MemoryInfo`, `PageInfo`, `RegionBounds`).
//!
//! ABI values and state flag predicates verified against `Vibeden/src/core/hle/kernel/svc_types.h`
//! and `k_memory_block.h`.

use viberden_memory_model::{GuestAccessError, GuestPod};
use viberden_types::{ByteLen, GuestVAddr};

/// Process address space width encoded in Horizon `CreateProcessFlag` bits `[1..4)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressSpaceKind {
    /// 32-bit address space (`CreateProcessFlag::AddressSpace32Bit`, Switch 1 A32).
    Bit32,
    /// Deprecated 36-bit A64 address space (`AddressSpace64BitDeprecated`, rejected fail-closed).
    Bit64Deprecated,
    /// 32-bit address space without alias region (`AddressSpace32BitWithoutAlias`, Switch 1 A32).
    Bit32WithoutAlias,
    /// Standard 39-bit A64 address space (`AddressSpace64Bit`).
    Bit64,
}

impl AddressSpaceKind {
    /// Decodes bits `[1..4)` of `CreateProcessFlag`, rejecting reserved values `4..=7`.
    #[must_use]
    pub const fn from_create_process_flags(flags: u32) -> Option<Self> {
        match (flags >> 1) & 0x7 {
            0 => Some(Self::Bit32),
            1 => Some(Self::Bit64Deprecated),
            2 => Some(Self::Bit32WithoutAlias),
            3 => Some(Self::Bit64),
            _ => None,
        }
    }

    /// Returns the architectural virtual address width in bits (`32`, `36`, or `39`).
    #[must_use]
    pub const fn bits(self) -> u8 {
        match self {
            Self::Bit32 | Self::Bit32WithoutAlias => 32,
            Self::Bit64Deprecated => 36,
            Self::Bit64 => 39,
        }
    }
}

/// Horizon OS `Svc::MemoryState` values (`0x00..=0x17`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum MemoryState {
    /// Unmapped free region (`0x00`).
    Free = 0x00,
    /// Memory-mapped I/O (`0x01`).
    Io = 0x01,
    /// Static kernel mapping (`0x02`).
    Static = 0x02,
    /// Process executable code (`0x03`).
    Code = 0x03,
    /// Process read/write data segment (`0x04`).
    CodeData = 0x04,
    /// Normal heap / anonymous memory (`0x05`).
    Normal = 0x05,
    /// Shared memory (`0x06`).
    Shared = 0x06,
    /// Legacy alias state removed after 1.0.0 (`0x07`).
    Alias = 0x07,
    /// Aliased executable code (`0x08`).
    AliasCode = 0x08,
    /// Aliased code data (`0x09`).
    AliasCodeData = 0x09,
    /// IPC mapped buffer (`0x0A`).
    Ipc = 0x0A,
    /// Thread stack / `svcMapMemory` alias target (`0x0B`).
    Stack = 0x0B,
    /// Thread-local region (`0x0C`).
    ThreadLocal = 0x0C,
    /// Transferred memory (`0x0D`).
    Transferred = 0x0D,
    /// Shared transferred memory (`0x0E`).
    SharedTransferred = 0x0E,
    /// Shared code (`0x0F`).
    SharedCode = 0x0F,
    /// Outside user address space (`0x10`).
    Inaccessible = 0x10,
    /// Non-secure IPC buffer (`0x11`).
    NonSecureIpc = 0x11,
    /// Non-device IPC buffer (`0x12`).
    NonDeviceIpc = 0x12,
    /// Kernel-private memory (`0x13`).
    Kernel = 0x13,
    /// JIT-generated code (`0x14`).
    GeneratedCode = 0x14,
    /// Code memory mapped out (`0x15`).
    CodeOut = 0x15,
    /// Coverage instrumentation memory (`0x16`).
    Coverage = 0x16,
    /// Insecure memory (`0x17`).
    Insecure = 0x17,
}

impl MemoryState {
    /// Converts a raw ABI `u32` into a typed [`MemoryState`], returning `None` for unknown values.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0x00 => Some(Self::Free),
            0x01 => Some(Self::Io),
            0x02 => Some(Self::Static),
            0x03 => Some(Self::Code),
            0x04 => Some(Self::CodeData),
            0x05 => Some(Self::Normal),
            0x06 => Some(Self::Shared),
            0x07 => Some(Self::Alias),
            0x08 => Some(Self::AliasCode),
            0x09 => Some(Self::AliasCodeData),
            0x0A => Some(Self::Ipc),
            0x0B => Some(Self::Stack),
            0x0C => Some(Self::ThreadLocal),
            0x0D => Some(Self::Transferred),
            0x0E => Some(Self::SharedTransferred),
            0x0F => Some(Self::SharedCode),
            0x10 => Some(Self::Inaccessible),
            0x11 => Some(Self::NonSecureIpc),
            0x12 => Some(Self::NonDeviceIpc),
            0x13 => Some(Self::Kernel),
            0x14 => Some(Self::GeneratedCode),
            0x15 => Some(Self::CodeOut),
            0x16 => Some(Self::Coverage),
            0x17 => Some(Self::Insecure),
            _ => None,
        }
    }

    /// Returns `true` when Horizon `KMemoryState::FlagCanReprotect` is set.
    #[must_use]
    pub const fn can_reprotect(self) -> bool {
        matches!(self, Self::CodeData | Self::Normal | Self::AliasCodeData)
    }

    /// Returns `true` when Horizon `KMemoryState::FlagCanChangeAttribute` is set.
    #[must_use]
    pub const fn can_change_attribute(self) -> bool {
        matches!(
            self,
            Self::CodeData
                | Self::Normal
                | Self::AliasCodeData
                | Self::Transferred
                | Self::Insecure
        )
    }

    /// Returns `true` when Horizon `KMemoryState::FlagCanAlias` is set (`svcMapMemory` source).
    #[must_use]
    pub const fn can_map_alias_source(self) -> bool {
        matches!(self, Self::CodeData | Self::Normal | Self::AliasCodeData)
    }
}

/// Horizon OS `Svc::MemoryPermission` bitflags.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct MemoryPermission(u32);

impl MemoryPermission {
    /// No access (`0`).
    pub const NONE: Self = Self(0x00);
    /// Read permission (`1 << 0`).
    pub const READ: Self = Self(0x01);
    /// Write permission (`1 << 1`).
    pub const WRITE: Self = Self(0x02);
    /// Execute permission (`1 << 2`).
    pub const EXECUTE: Self = Self(0x04);
    /// Read + write (`READ | WRITE`).
    pub const READ_WRITE: Self = Self(0x03);
    /// Read + execute (`READ | EXECUTE`).
    pub const READ_EXECUTE: Self = Self(0x05);
    /// Don't-care sentinel (`1 << 28`).
    pub const DONT_CARE: Self = Self(0x1000_0000);

    /// Wraps raw ABI permission bits.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw ABI bitmask.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` when all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Validates Horizon W^X rules for `svcSetMemoryPermission`: only `{NONE, READ, READ_WRITE}`
    /// are permitted from user space (rejects `WRITE` without `READ`, `EXECUTE`, `W|X`, and
    /// unknown bits).
    #[must_use]
    pub const fn is_valid_user_reprotect(self) -> bool {
        matches!(self, Self::NONE | Self::READ | Self::READ_WRITE)
    }
}

/// Horizon OS `Svc::MemoryAttribute` bitflags.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct MemoryAttribute(u32);

impl MemoryAttribute {
    /// No attributes (`0`).
    pub const NONE: Self = Self(0x00);
    /// Locked by `svcMapMemory` or kernel (`1 << 0`).
    pub const LOCKED: Self = Self(0x01);
    /// Locked by active IPC transfer (`1 << 1`).
    pub const IPC_LOCKED: Self = Self(0x02);
    /// Shared with a hardware device (`1 << 2`).
    pub const DEVICE_SHARED: Self = Self(0x04);
    /// Uncached mapping (`1 << 3`).
    pub const UNCACHED: Self = Self(0x08);
    /// Permissions permanently locked (`1 << 4`).
    pub const PERMISSION_LOCKED: Self = Self(0x10);
    /// Accessible by GPU (`1 << 5`).
    pub const GPU_ACCESSIBLE: Self = Self(0x20);

    const KNOWN_MASK: u32 = 0x3F;

    /// Wraps raw ABI attribute bits.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Returns the raw ABI bitmask.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` when all bits in `other` are set in `self`.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `self | other`.
    #[must_use]
    pub const fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `self & !other`.
    #[must_use]
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Returns `true` when any bit outside the 6 defined Horizon attributes is set.
    #[must_use]
    pub const fn has_unknown_bits(self) -> bool {
        (self.0 & !Self::KNOWN_MASK) != 0
    }
}

/// Horizon OS `Svc::MemoryInfo` (40 bytes, 8-byte aligned on AArch64).
///
/// Stores `state_raw: u32` so [`GuestPod::from_le_bytes`] is total over any 40-byte guest slice,
/// while [`Self::state`] validates [`MemoryState`] fail-closed.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryInfo {
    /// Base virtual address of the coalesced region.
    pub base_address: GuestVAddr,
    /// Size of the coalesced region in bytes.
    pub size: ByteLen,
    /// Raw Horizon `MemoryState` discriminant (`0x00..=0x17` when valid).
    pub state_raw: u32,
    /// Region attributes.
    pub attribute: MemoryAttribute,
    /// Region permissions.
    pub permission: MemoryPermission,
    /// Active IPC reference count.
    pub ipc_count: u32,
    /// Active device-map reference count.
    pub device_count: u32,
}

impl MemoryInfo {
    /// Constructs a [`MemoryInfo`] with a validated [`MemoryState`].
    #[must_use]
    pub const fn new(
        base_address: GuestVAddr,
        size: ByteLen,
        state: MemoryState,
        attribute: MemoryAttribute,
        permission: MemoryPermission,
        ipc_count: u32,
        device_count: u32,
    ) -> Self {
        Self {
            base_address,
            size,
            state_raw: state as u32,
            attribute,
            permission,
            ipc_count,
            device_count,
        }
    }

    /// Validates `self.state_raw` into a typed [`MemoryState`], returning `None` if unknown.
    #[must_use]
    pub const fn state(self) -> Option<MemoryState> {
        MemoryState::from_raw(self.state_raw)
    }
}

impl GuestPod for MemoryInfo {
    const SIZE: usize = 40;
    const ALIGN: usize = 8;

    fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
        let [
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            s0,
            s1,
            s2,
            s3,
            s4,
            s5,
            s6,
            s7,
            st0,
            st1,
            st2,
            st3,
            at0,
            at1,
            at2,
            at3,
            p0,
            p1,
            p2,
            p3,
            i0,
            i1,
            i2,
            i3,
            d0,
            d1,
            d2,
            d3,
            _,
            _,
            _,
            _,
        ]: [u8; Self::SIZE] =
            bytes
                .try_into()
                .map_err(|_| GuestAccessError::BufferLengthMismatch {
                    expected: Self::SIZE,
                    actual: bytes.len(),
                })?;

        Ok(Self {
            base_address: GuestVAddr::new(u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7])),
            size: ByteLen::new(u64::from_le_bytes([s0, s1, s2, s3, s4, s5, s6, s7])),
            state_raw: u32::from_le_bytes([st0, st1, st2, st3]),
            attribute: MemoryAttribute::from_raw(u32::from_le_bytes([at0, at1, at2, at3])),
            permission: MemoryPermission::from_raw(u32::from_le_bytes([p0, p1, p2, p3])),
            ipc_count: u32::from_le_bytes([i0, i1, i2, i3]),
            device_count: u32::from_le_bytes([d0, d1, d2, d3]),
        })
    }

    fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        let actual = dst.len();
        let out: &mut [u8; Self::SIZE] =
            dst.try_into()
                .map_err(|_| GuestAccessError::BufferLengthMismatch {
                    expected: Self::SIZE,
                    actual,
                })?;
        let [b0, b1, b2, b3, b4, b5, b6, b7] = self.base_address.get().to_le_bytes();
        let [s0, s1, s2, s3, s4, s5, s6, s7] = self.size.get().to_le_bytes();
        let [st0, st1, st2, st3] = self.state_raw.to_le_bytes();
        let [at0, at1, at2, at3] = self.attribute.raw().to_le_bytes();
        let [p0, p1, p2, p3] = self.permission.raw().to_le_bytes();
        let [i0, i1, i2, i3] = self.ipc_count.to_le_bytes();
        let [d0, d1, d2, d3] = self.device_count.to_le_bytes();
        *out = [
            b0, b1, b2, b3, b4, b5, b6, b7, s0, s1, s2, s3, s4, s5, s6, s7, st0, st1, st2, st3,
            at0, at1, at2, at3, p0, p1, p2, p3, i0, i1, i2, i3, d0, d1, d2, d3, 0, 0, 0, 0,
        ];
        Ok(())
    }
}

/// Horizon OS `Svc::PageInfo` returned alongside [`MemoryInfo`] by `svcQueryMemory`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PageInfo {
    /// Page flags (`0` on standard user mappings).
    pub flags: u32,
}

impl GuestPod for PageInfo {
    const SIZE: usize = 4;
    const ALIGN: usize = 4;

    fn from_le_bytes(bytes: &[u8]) -> Result<Self, GuestAccessError> {
        <u32 as GuestPod>::from_le_bytes(bytes).map(|flags| Self { flags })
    }

    fn write_le_bytes(self, dst: &mut [u8]) -> Result<(), GuestAccessError> {
        self.flags.write_le_bytes(dst)
    }
}

/// Half-open virtual address interval `[start, start + size)` with overflow-checked containment.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub struct RegionBounds {
    /// Inclusive starting virtual address.
    pub start: GuestVAddr,
    /// Region length in bytes.
    pub size: ByteLen,
}

impl RegionBounds {
    /// Constructs a [`RegionBounds`] from `(start, size)`.
    #[must_use]
    pub const fn new(start: GuestVAddr, size: ByteLen) -> Self {
        Self { start, size }
    }

    /// Returns the exclusive end address `start + size`, or `None` on `u64` overflow.
    #[must_use]
    pub const fn end(self) -> Option<GuestVAddr> {
        self.start.checked_add(self.size)
    }

    /// Returns `true` when `addr` lies in `[start, start + size)`.
    #[must_use]
    pub const fn contains_addr(self, addr: GuestVAddr) -> bool {
        match self.end() {
            Some(end) => addr.get() >= self.start.get() && addr.get() < end.get(),
            None => false,
        }
    }

    /// Returns `true` when the half-open interval `[addr, addr + len)` lies entirely within
    /// `[start, start + size)` without overflowing `u64`.
    #[must_use]
    pub const fn contains_range(self, addr: GuestVAddr, len: ByteLen) -> bool {
        let Some(region_end) = self.end() else {
            return false;
        };
        let Some(range_end) = addr.checked_add(len) else {
            return false;
        };
        addr.get() >= self.start.get() && range_end.get() <= region_end.get()
    }
}

#[cfg(test)]
mod tests {
    use viberden_memory_model::{GuestAccessError, GuestPod};
    use viberden_types::{ByteLen, GuestVAddr};

    use super::{
        AddressSpaceKind, MemoryAttribute, MemoryInfo, MemoryPermission, MemoryState, PageInfo,
        RegionBounds,
    };

    #[test]
    fn address_space_kind_decodes_create_process_flags_and_rejects_reserved() {
        // Low bit (Is64Bit) and high bits (>= bit 4) must not interfere with bits [1..4).
        assert_eq!(
            AddressSpaceKind::from_create_process_flags(0b0000),
            Some(AddressSpaceKind::Bit32)
        );
        assert_eq!(
            AddressSpaceKind::from_create_process_flags(0b0011),
            Some(AddressSpaceKind::Bit64Deprecated)
        );
        assert_eq!(
            AddressSpaceKind::from_create_process_flags(0b0100),
            Some(AddressSpaceKind::Bit32WithoutAlias)
        );
        assert_eq!(
            AddressSpaceKind::from_create_process_flags(0xFFFF_FFF0 | 0b0111),
            Some(AddressSpaceKind::Bit64)
        );

        for invalid in 4_u32..=7 {
            assert_eq!(
                AddressSpaceKind::from_create_process_flags(invalid << 1),
                None
            );
        }

        assert_eq!(AddressSpaceKind::Bit32.bits(), 32);
        assert_eq!(AddressSpaceKind::Bit32WithoutAlias.bits(), 32);
        assert_eq!(AddressSpaceKind::Bit64Deprecated.bits(), 36);
        assert_eq!(AddressSpaceKind::Bit64.bits(), 39);
    }

    #[test]
    fn memory_state_exhaustive_round_trip_and_flag_predicates() {
        let all_states = [
            (0x00, MemoryState::Free, false, false, false),
            (0x01, MemoryState::Io, false, false, false),
            (0x02, MemoryState::Static, false, false, false),
            (0x03, MemoryState::Code, false, false, false),
            (0x04, MemoryState::CodeData, true, true, true),
            (0x05, MemoryState::Normal, true, true, true),
            (0x06, MemoryState::Shared, false, false, false),
            (0x07, MemoryState::Alias, false, false, false),
            (0x08, MemoryState::AliasCode, false, false, false),
            (0x09, MemoryState::AliasCodeData, true, true, true),
            (0x0A, MemoryState::Ipc, false, false, false),
            (0x0B, MemoryState::Stack, false, false, false),
            (0x0C, MemoryState::ThreadLocal, false, false, false),
            (0x0D, MemoryState::Transferred, false, true, false),
            (0x0E, MemoryState::SharedTransferred, false, false, false),
            (0x0F, MemoryState::SharedCode, false, false, false),
            (0x10, MemoryState::Inaccessible, false, false, false),
            (0x11, MemoryState::NonSecureIpc, false, false, false),
            (0x12, MemoryState::NonDeviceIpc, false, false, false),
            (0x13, MemoryState::Kernel, false, false, false),
            (0x14, MemoryState::GeneratedCode, false, false, false),
            (0x15, MemoryState::CodeOut, false, false, false),
            (0x16, MemoryState::Coverage, false, false, false),
            (0x17, MemoryState::Insecure, false, true, false),
        ];

        for (raw, state, reprotect, change_attr, alias_src) in all_states {
            assert_eq!(MemoryState::from_raw(raw), Some(state));
            assert_eq!(state as u32, raw);
            assert_eq!(state.can_reprotect(), reprotect);
            assert_eq!(state.can_change_attribute(), change_attr);
            assert_eq!(state.can_map_alias_source(), alias_src);
        }

        assert_eq!(MemoryState::from_raw(0x18), None);
        assert_eq!(MemoryState::from_raw(u32::MAX), None);
    }

    #[test]
    fn memory_permission_wx_and_attribute_operations() {
        assert!(MemoryPermission::NONE.is_valid_user_reprotect());
        assert!(MemoryPermission::READ.is_valid_user_reprotect());
        assert!(MemoryPermission::READ_WRITE.is_valid_user_reprotect());

        assert!(!MemoryPermission::WRITE.is_valid_user_reprotect());
        assert!(!MemoryPermission::EXECUTE.is_valid_user_reprotect());
        assert!(!MemoryPermission::READ_EXECUTE.is_valid_user_reprotect());
        assert!(
            !MemoryPermission::from_raw(
                MemoryPermission::READ_WRITE.raw() | MemoryPermission::EXECUTE.raw()
            )
            .is_valid_user_reprotect()
        );
        assert!(!MemoryPermission::DONT_CARE.is_valid_user_reprotect());
        assert!(!MemoryPermission::from_raw(1 << 3).is_valid_user_reprotect());

        assert_eq!(MemoryPermission::NONE.raw(), 0x00);
        assert_eq!(MemoryPermission::READ.raw(), 0x01);
        assert_eq!(MemoryPermission::WRITE.raw(), 0x02);
        assert_eq!(MemoryPermission::EXECUTE.raw(), 0x04);
        assert_eq!(MemoryPermission::READ_WRITE.raw(), 0x03);
        assert_eq!(MemoryPermission::READ_EXECUTE.raw(), 0x05);
        assert_eq!(MemoryPermission::DONT_CARE.raw(), 1 << 28);

        assert!(MemoryPermission::READ_WRITE.contains(MemoryPermission::READ));
        assert!(MemoryPermission::READ_WRITE.contains(MemoryPermission::WRITE));
        assert!(!MemoryPermission::READ_WRITE.contains(MemoryPermission::EXECUTE));

        assert_eq!(MemoryAttribute::NONE.raw(), 0x00);
        assert_eq!(MemoryAttribute::LOCKED.raw(), 0x01);
        assert_eq!(MemoryAttribute::IPC_LOCKED.raw(), 0x02);
        assert_eq!(MemoryAttribute::DEVICE_SHARED.raw(), 0x04);
        assert_eq!(MemoryAttribute::UNCACHED.raw(), 0x08);
        assert_eq!(MemoryAttribute::PERMISSION_LOCKED.raw(), 0x10);
        assert_eq!(MemoryAttribute::GPU_ACCESSIBLE.raw(), 0x20);

        let attrs = MemoryAttribute::LOCKED.with(MemoryAttribute::UNCACHED);
        assert_eq!(attrs.with(MemoryAttribute::LOCKED), attrs);
        assert!(attrs.contains(MemoryAttribute::LOCKED));
        assert!(attrs.contains(MemoryAttribute::UNCACHED));
        assert!(!attrs.contains(MemoryAttribute::PERMISSION_LOCKED));
        assert!(!attrs.has_unknown_bits());

        let cleared = attrs.without(MemoryAttribute::LOCKED);
        assert!(!cleared.contains(MemoryAttribute::LOCKED));
        assert!(cleared.contains(MemoryAttribute::UNCACHED));

        let all_known = MemoryAttribute::LOCKED
            .with(MemoryAttribute::IPC_LOCKED)
            .with(MemoryAttribute::DEVICE_SHARED)
            .with(MemoryAttribute::UNCACHED)
            .with(MemoryAttribute::PERMISSION_LOCKED)
            .with(MemoryAttribute::GPU_ACCESSIBLE);
        assert!(!all_known.has_unknown_bits());
        assert!(MemoryAttribute::from_raw(1 << 6).has_unknown_bits());
        assert!(MemoryAttribute::from_raw(1 << 31).has_unknown_bits());
    }

    #[test]
    fn memory_info_and_page_info_guest_pod_round_trip_and_fail_closed_state() {
        assert_eq!(MemoryInfo::SIZE, 40);
        assert_eq!(MemoryInfo::ALIGN, 8);
        assert_eq!(PageInfo::SIZE, 4);
        assert_eq!(PageInfo::ALIGN, 4);

        let info = MemoryInfo::new(
            GuestVAddr::new(0x0102_0304_0506_0708),
            ByteLen::new(0x1112_1314_1516_1718),
            MemoryState::Stack,
            MemoryAttribute::UNCACHED.with(MemoryAttribute::GPU_ACCESSIBLE),
            MemoryPermission::READ_WRITE,
            0x2122_2324,
            0x3132_3334,
        );
        assert_eq!(info.state(), Some(MemoryState::Stack));

        let mut buf = [0xAA_u8; MemoryInfo::SIZE];
        info.write_le_bytes(&mut buf).unwrap();
        // Trailing 4-byte padding must always be zeroed.
        assert_eq!(&buf[36..40], &[0, 0, 0, 0]);
        assert_eq!(&buf[0..8], &0x0102_0304_0506_0708_u64.to_le_bytes());
        assert_eq!(&buf[8..16], &0x1112_1314_1516_1718_u64.to_le_bytes());
        assert_eq!(&buf[16..20], &(MemoryState::Stack as u32).to_le_bytes());

        // Non-zero padding in guest input is ignored on decode without panicking.
        buf[36..40].copy_from_slice(&[1, 2, 3, 4]);
        let decoded = MemoryInfo::from_le_bytes(&buf).unwrap();
        assert_eq!(decoded, info);

        // Unknown raw state decodes totally as GuestPod and fails closed on .state().
        buf[16..20].copy_from_slice(&0x99_u32.to_le_bytes());
        let unknown_state = MemoryInfo::from_le_bytes(&buf).unwrap();
        assert_eq!(unknown_state.state_raw, 0x99);
        assert_eq!(unknown_state.state(), None);

        // Wrong slice lengths rejected cleanly.
        assert_eq!(
            MemoryInfo::from_le_bytes(&[0_u8; 39]),
            Err(GuestAccessError::BufferLengthMismatch {
                expected: 40,
                actual: 39,
            })
        );
        let mut short = [0_u8; 39];
        assert_eq!(
            info.write_le_bytes(&mut short),
            Err(GuestAccessError::BufferLengthMismatch {
                expected: 40,
                actual: 39,
            })
        );

        // PageInfo round-trip.
        let page = PageInfo { flags: 0xDEAD_BEEF };
        let mut pbuf = [0_u8; 4];
        page.write_le_bytes(&mut pbuf).unwrap();
        assert_eq!(PageInfo::from_le_bytes(&pbuf), Ok(page));
        assert_eq!(
            PageInfo::from_le_bytes(&[0_u8; 3]),
            Err(GuestAccessError::BufferLengthMismatch {
                expected: 4,
                actual: 3,
            })
        );
    }

    #[test]
    fn region_bounds_checked_containment() {
        let region = RegionBounds::new(GuestVAddr::new(0x1000), ByteLen::new(0x2000));
        assert_eq!(region.end(), Some(GuestVAddr::new(0x3000)));

        assert!(!region.contains_addr(GuestVAddr::new(0x0FFF)));
        assert!(region.contains_addr(GuestVAddr::new(0x1000)));
        assert!(region.contains_addr(GuestVAddr::new(0x2FFF)));
        assert!(!region.contains_addr(GuestVAddr::new(0x3000)));

        assert!(region.contains_range(GuestVAddr::new(0x1000), ByteLen::new(0x2000)));
        assert!(region.contains_range(GuestVAddr::new(0x2000), ByteLen::new(0x1000)));
        assert!(!region.contains_range(GuestVAddr::new(0x0FFF), ByteLen::new(0x1000)));
        assert!(!region.contains_range(GuestVAddr::new(0x2000), ByteLen::new(0x1001)));
        assert!(!region.contains_range(GuestVAddr::new(u64::MAX), ByteLen::new(1)));

        let overflowing = RegionBounds::new(GuestVAddr::new(u64::MAX - 10), ByteLen::new(20));
        assert_eq!(overflowing.end(), None);
        assert!(!overflowing.contains_addr(GuestVAddr::new(u64::MAX - 5)));
        assert!(!overflowing.contains_range(GuestVAddr::new(u64::MAX - 5), ByteLen::new(1)));
    }
}
