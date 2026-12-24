//! Declarative console platform facts, DRAM layouts, and pure tick <-> nanosecond conversions.
//!
//! All values are pure, immutable data derived from verified hardware/emulator references
//! (`Vibeden` @ `8f45ec86` and `docs/architecture.md` §5.1, §6.3, §14.1 item 5, §15).

use std::fmt;

use viberden_types::{ByteLen, GUEST_PAGE_SIZE, Platform};

/// Nanoseconds per second (`10^9`), widened to `u128` for overflow-free intermediate scaling.
const NANOS_PER_SEC: u128 = 1_000_000_000;

/// `NANOS_PER_SEC - 1`, used for ceiling division in nanosecond-to-tick conversions.
const NANOS_PER_SEC_MINUS_ONE: u128 = 999_999_999;

/// Concrete guest DRAM capacity layout (`docs/architecture.md` §6.3).
///
/// Mirrors the non-`Auto` variants of `viberden_policy::MemoryLayoutMode` without introducing a
/// Layer 1 dependency on `viberden-policy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DramLayout {
    /// 4 GiB physical guest DRAM (retail Switch 1 default).
    Gb4,
    /// 6 GiB physical guest DRAM (extended Switch 1 devkit/custom layout).
    Gb6,
    /// 8 GiB physical guest DRAM (Switch 1 8 GiB devkit layout).
    Gb8,
    /// 12 GiB physical guest DRAM (Switch 2 / NX2 default).
    Gb12,
}

impl DramLayout {
    /// Exhaustive list of all concrete guest DRAM layouts in ascending capacity order.
    pub const ALL: &'static [Self] = &[Self::Gb4, Self::Gb6, Self::Gb8, Self::Gb12];

    /// Total physical guest DRAM size in bytes for this layout.
    ///
    /// Verified against `Vibeden` @ `8f45ec86`
    /// `src/core/hle/kernel/board/nintendo/nx/k_system_control.cpp:85-99`.
    #[must_use]
    pub const fn total_bytes(self) -> ByteLen {
        match self {
            // 4 GiB = 4 * 1024^3
            Self::Gb4 => ByteLen::new(4_294_967_296),
            // 6 GiB = 6 * 1024^3
            Self::Gb6 => ByteLen::new(6_442_450_944),
            // 8 GiB = 8 * 1024^3
            Self::Gb8 => ByteLen::new(8_589_934_592),
            // 12 GiB = 12 * 1024^3
            Self::Gb12 => ByteLen::new(12_884_901_888),
        }
    }
}

/// Error returned by pure guest tick <-> nanosecond conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TickConversionError {
    /// `cntfrq_hz` is zero (division by zero or silent zero scaling refused).
    ZeroFrequency,
    /// Converted value exceeds `u64::MAX` (silent truncation/wrap refused).
    Overflow,
}

impl fmt::Display for TickConversionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroFrequency => f.write_str("guest timer frequency (cntfrq_hz) is zero"),
            Self::Overflow => f.write_str("tick/nanosecond conversion overflows u64"),
        }
    }
}

impl std::error::Error for TickConversionError {}

/// Declarative hardware/platform facts for a target console ([`Platform`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlatformFacts {
    /// Target console platform.
    pub platform: Platform,
    /// Number of guest application CPU cores exposed to titles.
    pub application_cores: u8,
    /// Architectural generic timer frequency (`CNTFRQ_EL0`) in Hz.
    pub cntfrq_hz: u32,
    /// Default physical guest DRAM capacity layout for this console.
    pub default_dram_layout: DramLayout,
    /// Logical guest MMU page size (4 KiB, distinct from runtime-probed `HostPageSize`).
    pub guest_page_size: ByteLen,
    /// Default userland virtual address width in bits for 64-bit processes.
    ///
    /// # Caveat (36-bit A64 process metadata)
    ///
    /// `39` bits (`512 GiB`) is the **default** for 64-bit userland processes, not an
    /// unconditional assumption for every binary. HOS process metadata also distinguishes legacy
    /// 36-bit A64 processes (`AddressSpace64BitOld`, see `Vibeden` @ `8f45ec86`
    /// `src/core/hle/kernel/k_process.cpp:1218-1231` and `k_page_table_base.h:156-162`). The HOS
    /// loader and process creation path MUST inspect NPDM address-space metadata and explicitly
    /// refuse 36-bit A64 processes while they remain out of scope, rather than silently assuming
    /// 39-bit layout.
    pub virtual_address_bits: u8,
}

/// Steps of the GPU's counter, the one in reports and in `NVGPU_GPU_IOCTL_GET_GPU_TIME`, for each
/// step of `CNTPCT_EL0`.
///
/// It gives 614.4 MHz on Switch 1, where programs multiply by 625 and divide by 384 to get
/// nanoseconds (`deko3d.h`, `dkTimestampToNs`; the same in the graphics library that ships inside
/// the titles), and 1 GHz on Switch 2, whose titles read nanoseconds (`Vibeden` @ `356f8d66`,
/// `video_core/gpu_timestamp.h`).
pub const GPU_TICKS_PER_SYSTEM_TICK: u64 = 32;

impl PlatformFacts {
    /// Declarative platform facts for Nintendo Switch 1 (64-bit bring-up scaffold).
    ///
    /// Sources: `Vibeden` @ `8f45ec86` (`hardware_properties.h:18,25`, `svc_info.cpp:40,195-197`,
    /// `k_system_control.cpp:85-99`, `k_page_table_base.h:156-162`), corroborated by independent
    /// public Switch 1 documentation (Switchbrew / Atmosphère Mesosphere / `libnx`).
    pub const SWITCH1: Self = Self {
        platform: Platform::Switch1,
        application_cores: 4,
        cntfrq_hz: 19_200_000,
        default_dram_layout: DramLayout::Gb4,
        guest_page_size: ByteLen::new(GUEST_PAGE_SIZE),
        virtual_address_bits: 39,
    };

    /// Declarative platform facts for Nintendo Switch 2 / NX2 (primary target).
    ///
    /// # Source-independence caveat (`docs/architecture.md` §14.1 item 5)
    ///
    /// Switch 2 values (`6` cores, `31.25 MHz`, `12 GiB` / `9809 MiB` pool, `39`-bit default VA)
    /// are sourced from `Vibeden` @ `8f45ec86` (`hardware_properties.h:22`, `guest_clock.h:10-12`,
    /// `svc_info.cpp:195-197,225-227`, `k_system_control.cpp:97,136`) and `Longshot` citations in
    /// `docs/architecture.md`. **`Vibeden` and `Longshot` are not proven independent sources**;
    /// treat these values as subject to verification against a second independent source or real
    /// hardware.
    pub const SWITCH2: Self = Self {
        platform: Platform::Switch2,
        application_cores: 6,
        cntfrq_hz: 31_250_000,
        default_dram_layout: DramLayout::Gb12,
        guest_page_size: ByteLen::new(GUEST_PAGE_SIZE),
        virtual_address_bits: 39,
    };

    /// Nominal application CPU clock in Hz, used to convert retired instructions to guest time.
    ///
    /// Sources: `Vibeden` `hardware_properties.h` (`1020 MHz`) and `Switchbrew` for Switch 1; the
    /// Switch 2 value is the docked clock and shares the caveat of [`Self::SWITCH2`].
    #[must_use]
    pub const fn nominal_cpu_hz(self) -> u32 {
        match self.platform {
            Platform::Switch1 => 1_020_000_000,
            Platform::Switch2 => 998_400_000,
        }
    }

    /// Exhaustive projection from [`Platform`] to its immutable [`PlatformFacts`].
    #[must_use]
    pub const fn for_platform(platform: Platform) -> Self {
        match platform {
            Platform::Switch1 => Self::SWITCH1,
            Platform::Switch2 => Self::SWITCH2,
        }
    }

    /// Derived default physical guest DRAM size in bytes (`self.default_dram_layout.total_bytes()`).
    ///
    /// Derived rather than stored as a separate field so `default_dram_layout` and its byte size
    /// can never diverge.
    #[must_use]
    pub const fn default_dram_bytes(self) -> ByteLen {
        self.default_dram_layout.total_bytes()
    }

    /// Returns the guest application memory pool size in bytes for `(self.platform, layout)`, or
    /// `None` (fail-closed) when the combination is unsupported.
    ///
    /// - `Switch1`: supports `Gb4` (`3285 MiB`), `Gb6` (`4916 MiB`), and `Gb8` (`6547 MiB`);
    ///   rejects `Gb12` (`None`).
    /// - `Switch2`: supports `Gb12` (`9809 MiB`); rejects `Gb4`/`Gb6`/`Gb8` (`None`) to prevent
    ///   silently under-sizing NX2 titles.
    ///
    /// # Caveat (8 GiB devkit `6547 MiB` emulator choice)
    ///
    /// For `(Platform::Switch1, DramLayout::Gb8)`, `6547 MiB` (`6_865_027_072` bytes) is an
    /// **emulator choice** inherited from `Vibeden` @ `8f45ec86`
    /// (`src/core/hle/kernel/board/nintendo/nx/k_system_control.cpp:130-132`). On real 8 GiB
    /// devkit hardware, the kernel reserves `4916 MiB` for the application pool and `2193 MiB` for
    /// applet debugging.
    #[must_use]
    pub const fn application_memory_bytes(self, layout: DramLayout) -> Option<ByteLen> {
        match (self.platform, layout) {
            // 3285 MiB = 3285 * 1_048_576
            (Platform::Switch1, DramLayout::Gb4) => Some(ByteLen::new(3_444_572_160)),
            // 4916 MiB = 4916 * 1_048_576
            (Platform::Switch1, DramLayout::Gb6) => Some(ByteLen::new(5_154_799_616)),
            // 6547 MiB = 6547 * 1_048_576 (emulator choice for 8 GiB devkit; see doc caveat)
            (Platform::Switch1, DramLayout::Gb8) => Some(ByteLen::new(6_865_027_072)),
            // 9809 MiB = 9809 * 1_048_576
            (Platform::Switch2, DramLayout::Gb12) => Some(ByteLen::new(10_285_481_984)),
            // Fail closed on unsupported platform/layout pairs.
            (Platform::Switch1, DramLayout::Gb12)
            | (Platform::Switch2, DramLayout::Gb4 | DramLayout::Gb6 | DramLayout::Gb8) => None,
        }
    }

    /// Converts guest timer ticks to nanoseconds, rounding **down** (`floor((ticks * 1e9) / freq)`).
    ///
    /// Suitable for observed elapsed time (`CNTPCT_EL0`, `svcGetSystemTick`, `ThreadTickCount`).
    pub fn ticks_to_nanos_floor(self, ticks: u64) -> Result<u64, TickConversionError> {
        let freq = u128::from(self.cntfrq_hz);
        if freq == 0 {
            return Err(TickConversionError::ZeroFrequency);
        }
        let numerator = u128::from(ticks)
            .checked_mul(NANOS_PER_SEC)
            .ok_or(TickConversionError::Overflow)?;
        let nanos = numerator
            .checked_div(freq)
            .ok_or(TickConversionError::ZeroFrequency)?;
        u64::try_from(nanos).map_err(|_| TickConversionError::Overflow)
    }

    /// Converts guest timer ticks to nanoseconds, rounding **up** (`ceil((ticks * 1e9) / freq)`).
    ///
    /// Suitable for converting a guest tick deadline/budget into a host wait duration without
    /// underestimating the deadline.
    pub fn ticks_to_nanos_ceil(self, ticks: u64) -> Result<u64, TickConversionError> {
        let freq = u128::from(self.cntfrq_hz);
        if freq == 0 {
            return Err(TickConversionError::ZeroFrequency);
        }
        let round_up = freq
            .checked_sub(1)
            .ok_or(TickConversionError::ZeroFrequency)?;
        let numerator = u128::from(ticks)
            .checked_mul(NANOS_PER_SEC)
            .and_then(|product| product.checked_add(round_up))
            .ok_or(TickConversionError::Overflow)?;
        let nanos = numerator
            .checked_div(freq)
            .ok_or(TickConversionError::ZeroFrequency)?;
        u64::try_from(nanos).map_err(|_| TickConversionError::Overflow)
    }

    /// Converts nanoseconds to guest timer ticks, rounding **down** (`floor((nanos * freq) / 1e9)`).
    ///
    /// Suitable for converting elapsed host nanoseconds into guest ticks without overestimating
    /// forward progress.
    pub fn nanos_to_ticks_floor(self, nanos: u64) -> Result<u64, TickConversionError> {
        let freq = u128::from(self.cntfrq_hz);
        if freq == 0 {
            return Err(TickConversionError::ZeroFrequency);
        }
        let numerator = u128::from(nanos)
            .checked_mul(freq)
            .ok_or(TickConversionError::Overflow)?;
        let ticks = numerator
            .checked_div(NANOS_PER_SEC)
            .ok_or(TickConversionError::Overflow)?;
        u64::try_from(ticks).map_err(|_| TickConversionError::Overflow)
    }

    /// Converts nanoseconds to guest timer ticks, rounding **up** (`ceil((nanos * freq) / 1e9)`).
    ///
    /// Required for kernel timers, `svcSleepThread`, and timeouts so a timer never wakes earlier
    /// than the requested nanosecond deadline.
    ///
    /// # Integer-tick vs. sub-tick deadline rule
    ///
    /// Virtual guest time advances in integer `CNTPCT` ticks: for a duration relative to an
    /// integer tick `now_tick`, `now_tick.checked_add(nanos_to_ticks_ceil(delta_ns))` never wakes
    /// early.
    ///
    /// If a caller starts from a nanosecond timestamp `start_ns` that may carry a sub-tick
    /// fraction, it **must** compute the absolute deadline `deadline_ns = start_ns.checked_add(delta_ns)`
    /// first and apply `nanos_to_ticks_ceil(deadline_ns)` (never
    /// `nanos_to_ticks_floor(start_ns) + nanos_to_ticks_ceil(delta_ns)`), or re-check the
    /// nanosecond deadline on wakeup. For example, on [`Self::SWITCH2`] (`32 ns/tick`),
    /// `31 ns + 2 ns = 33 ns` requires tick `2` (`64 ns >= 33 ns`), whereas `floor(31) + ceil(2)`
    /// yields tick `1` (`32 ns < 33 ns`, waking early).
    pub fn nanos_to_ticks_ceil(self, nanos: u64) -> Result<u64, TickConversionError> {
        let freq = u128::from(self.cntfrq_hz);
        if freq == 0 {
            return Err(TickConversionError::ZeroFrequency);
        }
        let numerator = u128::from(nanos)
            .checked_mul(freq)
            .and_then(|product| product.checked_add(NANOS_PER_SEC_MINUS_ONE))
            .ok_or(TickConversionError::Overflow)?;
        let ticks = numerator
            .checked_div(NANOS_PER_SEC)
            .ok_or(TickConversionError::Overflow)?;
        u64::try_from(ticks).map_err(|_| TickConversionError::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::{ByteLen, GUEST_PAGE_SIZE, Platform};

    use super::{DramLayout, PlatformFacts, TickConversionError};

    const MIB: u64 = 1_048_576;
    const GIB: u64 = 1_073_741_824;

    #[test]
    fn platform_facts_match_switch1_and_switch2_specifications() {
        let s1 = PlatformFacts::for_platform(Platform::Switch1);
        assert_eq!(s1, PlatformFacts::SWITCH1);
        assert_eq!(s1.platform, Platform::Switch1);
        assert_eq!(s1.application_cores, 4);
        assert_eq!(s1.cntfrq_hz, 19_200_000);
        assert_eq!(s1.default_dram_layout, DramLayout::Gb4);
        assert_eq!(s1.default_dram_bytes(), ByteLen::new(4 * GIB));
        assert_eq!(
            s1.default_dram_bytes(),
            s1.default_dram_layout.total_bytes()
        );
        assert_eq!(s1.guest_page_size, ByteLen::new(GUEST_PAGE_SIZE));
        assert_eq!(s1.virtual_address_bits, 39);

        let s2 = PlatformFacts::for_platform(Platform::Switch2);
        assert_eq!(s2, PlatformFacts::SWITCH2);
        assert_eq!(s2.platform, Platform::Switch2);
        assert_eq!(s2.application_cores, 6);
        assert_eq!(s2.cntfrq_hz, 31_250_000);
        assert_eq!(s2.default_dram_layout, DramLayout::Gb12);
        assert_eq!(s2.default_dram_bytes(), ByteLen::new(12 * GIB));
        assert_eq!(
            s2.default_dram_bytes(),
            s2.default_dram_layout.total_bytes()
        );
        assert_eq!(s2.guest_page_size, ByteLen::new(GUEST_PAGE_SIZE));
        assert_eq!(s2.virtual_address_bits, 39);
    }

    #[test]
    fn dram_layout_all_totals_and_application_memory_matrix() {
        assert_eq!(
            DramLayout::ALL,
            &[
                DramLayout::Gb4,
                DramLayout::Gb6,
                DramLayout::Gb8,
                DramLayout::Gb12,
            ]
        );
        assert_eq!(DramLayout::Gb4.total_bytes(), ByteLen::new(4 * GIB));
        assert_eq!(DramLayout::Gb6.total_bytes(), ByteLen::new(6 * GIB));
        assert_eq!(DramLayout::Gb8.total_bytes(), ByteLen::new(8 * GIB));
        assert_eq!(DramLayout::Gb12.total_bytes(), ByteLen::new(12 * GIB));

        // Switch 1 application memory pools (and fail-closed on Gb12).
        let s1 = PlatformFacts::SWITCH1;
        assert_eq!(
            s1.application_memory_bytes(DramLayout::Gb4),
            Some(ByteLen::new(3285 * MIB))
        );
        assert_eq!(
            s1.application_memory_bytes(DramLayout::Gb6),
            Some(ByteLen::new(4916 * MIB))
        );
        assert_eq!(
            s1.application_memory_bytes(DramLayout::Gb8),
            Some(ByteLen::new(6547 * MIB))
        );
        assert_eq!(s1.application_memory_bytes(DramLayout::Gb12), None);

        // Switch 2 application memory pool (fail-closed on Switch 1 layouts).
        let s2 = PlatformFacts::SWITCH2;
        assert_eq!(s2.application_memory_bytes(DramLayout::Gb4), None);
        assert_eq!(s2.application_memory_bytes(DramLayout::Gb6), None);
        assert_eq!(s2.application_memory_bytes(DramLayout::Gb8), None);
        assert_eq!(
            s2.application_memory_bytes(DramLayout::Gb12),
            Some(ByteLen::new(9809 * MIB))
        );

        // Every supported application pool is strictly smaller than its total physical DRAM.
        for platform in [Platform::Switch1, Platform::Switch2] {
            let facts = PlatformFacts::for_platform(platform);
            for &layout in DramLayout::ALL {
                if let Some(app_mem) = facts.application_memory_bytes(layout) {
                    assert!(app_mem < layout.total_bytes());
                }
            }
        }
    }

    #[test]
    fn tick_nanos_conversions_zero_unit_and_exact_multiples() {
        let s1 = PlatformFacts::SWITCH1;
        let s2 = PlatformFacts::SWITCH2;

        // Zero converts to zero in all 4 directions on both consoles.
        for facts in [s1, s2] {
            assert_eq!(facts.ticks_to_nanos_floor(0), Ok(0));
            assert_eq!(facts.ticks_to_nanos_ceil(0), Ok(0));
            assert_eq!(facts.nanos_to_ticks_floor(0), Ok(0));
            assert_eq!(facts.nanos_to_ticks_ceil(0), Ok(0));
        }

        // Switch 1 (19.2 MHz): 1 tick = 1250/24 = 52.0833... ns; 24 ticks = 1250 ns exact.
        assert_eq!(s1.ticks_to_nanos_floor(1), Ok(52));
        assert_eq!(s1.ticks_to_nanos_ceil(1), Ok(53));
        assert_eq!(s1.ticks_to_nanos_floor(24), Ok(1_250));
        assert_eq!(s1.ticks_to_nanos_ceil(24), Ok(1_250));
        assert_eq!(s1.ticks_to_nanos_floor(19_200_000), Ok(1_000_000_000));
        assert_eq!(s1.ticks_to_nanos_ceil(19_200_000), Ok(1_000_000_000));

        assert_eq!(s1.nanos_to_ticks_floor(1), Ok(0));
        assert_eq!(s1.nanos_to_ticks_ceil(1), Ok(1));
        assert_eq!(s1.nanos_to_ticks_floor(1_249), Ok(23));
        assert_eq!(s1.nanos_to_ticks_ceil(1_249), Ok(24));
        assert_eq!(s1.nanos_to_ticks_floor(1_250), Ok(24));
        assert_eq!(s1.nanos_to_ticks_ceil(1_250), Ok(24));
        assert_eq!(s1.nanos_to_ticks_floor(1_251), Ok(24));
        assert_eq!(s1.nanos_to_ticks_ceil(1_251), Ok(25));
        assert_eq!(s1.nanos_to_ticks_floor(1_000_000_000), Ok(19_200_000));
        assert_eq!(s1.nanos_to_ticks_ceil(1_000_000_000), Ok(19_200_000));

        // Switch 2 (31.25 MHz): 1 tick = 32 ns exact.
        assert_eq!(s2.ticks_to_nanos_floor(1), Ok(32));
        assert_eq!(s2.ticks_to_nanos_ceil(1), Ok(32));
        assert_eq!(s2.ticks_to_nanos_floor(31_250_000), Ok(1_000_000_000));
        assert_eq!(s2.ticks_to_nanos_ceil(31_250_000), Ok(1_000_000_000));

        assert_eq!(s2.nanos_to_ticks_floor(1), Ok(0));
        assert_eq!(s2.nanos_to_ticks_ceil(1), Ok(1));
        assert_eq!(s2.nanos_to_ticks_floor(31), Ok(0));
        assert_eq!(s2.nanos_to_ticks_ceil(31), Ok(1));
        assert_eq!(s2.nanos_to_ticks_floor(32), Ok(1));
        assert_eq!(s2.nanos_to_ticks_ceil(32), Ok(1));
        assert_eq!(s2.nanos_to_ticks_floor(33), Ok(1));
        assert_eq!(s2.nanos_to_ticks_ceil(33), Ok(2));
        assert_eq!(s2.nanos_to_ticks_floor(1_000_000_000), Ok(31_250_000));
        assert_eq!(s2.nanos_to_ticks_ceil(1_000_000_000), Ok(31_250_000));
    }

    #[test]
    fn timer_ceiling_invariant_never_wakes_early() {
        let sample_ns = [
            0_u64,
            1,
            31,
            32,
            33,
            52,
            53,
            1_249,
            1_250,
            1_251,
            16_666_667,
            1_000_000_000,
        ];
        for facts in [PlatformFacts::SWITCH1, PlatformFacts::SWITCH2] {
            for ns in sample_ns {
                let floor_ticks = facts.nanos_to_ticks_floor(ns).unwrap_or(u64::MAX);
                let ceil_ticks = facts.nanos_to_ticks_ceil(ns).unwrap_or(0);
                assert!(ceil_ticks >= floor_ticks);
                let wake_ns = facts.ticks_to_nanos_ceil(ceil_ticks).unwrap_or(0);
                assert!(wake_ns >= ns);
            }
        }
    }

    #[test]
    fn sub_tick_timestamp_deadline_requires_absolute_nanos_before_ceil() {
        // Switch 2 (31.25 MHz = 32 ns/tick): starting at 31 ns (sub-tick fraction) + 2 ns = 33 ns.
        let s2 = PlatformFacts::SWITCH2;
        let start_ns = 31_u64;
        let delta_ns = 2_u64;
        let deadline_ns = start_ns + delta_ns;
        assert_eq!(deadline_ns, 33);

        // Correct rule: ceil on absolute nanosecond deadline -> tick 2 (64 ns >= 33 ns).
        let abs_ticks = s2.nanos_to_ticks_ceil(deadline_ns);
        assert_eq!(abs_ticks, Ok(2));
        assert_eq!(s2.ticks_to_nanos_floor(2), Ok(64));

        // Naive composition floor(start_ns) + ceil(delta_ns) -> tick 1 (32 ns < 33 ns, early wake).
        let start_tick_floor = s2.nanos_to_ticks_floor(start_ns).unwrap_or(u64::MAX);
        let delta_ticks_ceil = s2.nanos_to_ticks_ceil(delta_ns).unwrap_or(u64::MAX);
        let naive_ticks = start_tick_floor + delta_ticks_ceil;
        assert_eq!(naive_ticks, 1);
        assert_eq!(s2.ticks_to_nanos_ceil(naive_ticks), Ok(32));
    }

    #[test]
    fn tick_nanos_conversions_exact_u64_overflow_boundaries() {
        // Switch 1: max ticks fitting in u64 nanoseconds is 354_177_486_215_223_391.
        let s1 = PlatformFacts::SWITCH1;
        let s1_max_ticks = 354_177_486_215_223_391_u64;
        assert_eq!(
            s1.ticks_to_nanos_floor(s1_max_ticks),
            Ok(18_446_744_073_709_551_614)
        );
        assert_eq!(s1.ticks_to_nanos_ceil(s1_max_ticks), Ok(u64::MAX));
        assert_eq!(
            s1.ticks_to_nanos_floor(s1_max_ticks + 1),
            Err(TickConversionError::Overflow)
        );
        assert_eq!(
            s1.ticks_to_nanos_ceil(s1_max_ticks + 1),
            Err(TickConversionError::Overflow)
        );
        assert_eq!(
            s1.ticks_to_nanos_floor(u64::MAX),
            Err(TickConversionError::Overflow)
        );
        assert_eq!(
            s1.ticks_to_nanos_ceil(u64::MAX),
            Err(TickConversionError::Overflow)
        );

        // Switch 2: max ticks fitting in u64 nanoseconds is u64::MAX / 32 = 576_460_752_303_423_487.
        let s2 = PlatformFacts::SWITCH2;
        let s2_max_ticks = 576_460_752_303_423_487_u64;
        assert_eq!(
            s2.ticks_to_nanos_floor(s2_max_ticks),
            Ok(18_446_744_073_709_551_584)
        );
        assert_eq!(
            s2.ticks_to_nanos_ceil(s2_max_ticks),
            Ok(18_446_744_073_709_551_584)
        );
        assert_eq!(
            s2.ticks_to_nanos_floor(s2_max_ticks + 1),
            Err(TickConversionError::Overflow)
        );
        assert_eq!(
            s2.ticks_to_nanos_ceil(s2_max_ticks + 1),
            Err(TickConversionError::Overflow)
        );
        assert_eq!(
            s2.ticks_to_nanos_floor(u64::MAX),
            Err(TickConversionError::Overflow)
        );
        assert_eq!(
            s2.ticks_to_nanos_ceil(u64::MAX),
            Err(TickConversionError::Overflow)
        );

        // u64::MAX nanoseconds fits in u64 ticks for both Switch 1 and Switch 2 (freq < 1e9).
        assert_eq!(
            s1.nanos_to_ticks_floor(u64::MAX),
            Ok(354_177_486_215_223_391)
        );
        assert_eq!(
            s1.nanos_to_ticks_ceil(u64::MAX),
            Ok(354_177_486_215_223_392)
        );
        assert_eq!(
            s2.nanos_to_ticks_floor(u64::MAX),
            Ok(576_460_752_303_423_487)
        );
        assert_eq!(
            s2.nanos_to_ticks_ceil(u64::MAX),
            Ok(576_460_752_303_423_488)
        );

        // Synthetic >1 GHz frequency exercises u64 overflow in nanos_to_ticks_*.
        let fast = PlatformFacts {
            cntfrq_hz: 2_000_000_000,
            ..PlatformFacts::SWITCH2
        };
        assert_eq!(
            fast.nanos_to_ticks_floor(u64::MAX),
            Err(TickConversionError::Overflow)
        );
        assert_eq!(
            fast.nanos_to_ticks_ceil(u64::MAX),
            Err(TickConversionError::Overflow)
        );
        let half_max = u64::MAX / 2;
        assert_eq!(fast.nanos_to_ticks_floor(half_max), Ok(u64::MAX - 1));
        assert_eq!(fast.nanos_to_ticks_ceil(half_max), Ok(u64::MAX - 1));
    }

    #[test]
    fn zero_frequency_rejected_and_error_display_is_distinct() {
        let zero = PlatformFacts {
            cntfrq_hz: 0,
            ..PlatformFacts::SWITCH1
        };
        for input in [0_u64, 1, u64::MAX] {
            assert_eq!(
                zero.ticks_to_nanos_floor(input),
                Err(TickConversionError::ZeroFrequency)
            );
            assert_eq!(
                zero.ticks_to_nanos_ceil(input),
                Err(TickConversionError::ZeroFrequency)
            );
            assert_eq!(
                zero.nanos_to_ticks_floor(input),
                Err(TickConversionError::ZeroFrequency)
            );
            assert_eq!(
                zero.nanos_to_ticks_ceil(input),
                Err(TickConversionError::ZeroFrequency)
            );
        }

        let zero_msg = TickConversionError::ZeroFrequency.to_string();
        let overflow_msg = TickConversionError::Overflow.to_string();
        assert_ne!(zero_msg, "");
        assert_ne!(overflow_msg, "");
        assert_ne!(zero_msg, overflow_msg);
        // Verify Error trait implementation.
        let err_ref: &dyn std::error::Error = &TickConversionError::Overflow;
        assert_eq!(err_ref.to_string(), overflow_msg);
    }
}
