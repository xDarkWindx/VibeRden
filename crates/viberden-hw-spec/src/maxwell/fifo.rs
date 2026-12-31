//! Maxwell host GPFIFO entries, pushbuffer method headers, puller methods, and syncpoints.
//!
//! Sources:
//! - Primary: `Vibeden/src/video_core/dma_pusher.h:39-103`, `engines/puller.h:71-80,171-189`,
//!   `engines/puller.cpp:716-738`.
//! - Independent hardware references: `NVIDIA/open-gpu-doc/classes/host/cla26f.h:82-96`,
//!   `manuals/volta/gv100/dev_pbdma.ref.txt`, `envytools/rnndb/fifo/dma-pusher`, `deko3d`
//!   (`source/maxwell/channel_gpfifo.cpp`), and `libnx` (`nv/ioctl/channel.h`).

use viberden_types::{ByteLen, GpuVAddr, WordCount};

use super::{MaxwellSpecError, bits_u32, bits_u64, u32_to_u8_masked, u32_to_u16_masked};

/// Puller-handled host method offsets in 32-bit words (`byte_offset / 4`).
///
/// Sources: `NVIDIA/open-gpu-doc/classes/host/cla26f.h`, `Vibeden/src/video_core/dma_pusher.h:56-79`.
pub mod puller_method {
    /// Bind an engine class to a subchannel (`NVA26F_SET_OBJECT`).
    pub const SET_OBJECT: u16 = 0x0000;
    /// Illegal method trap.
    pub const ILLEGAL: u16 = 0x0001;
    /// No-operation method (`NVA26F_NOP`).
    pub const NOP: u16 = 0x0002;
    /// Host semaphore GPU VA upper bits (`NVA26F_SEMAPHOREA`).
    pub const SEMAPHORE_ADDRESS_HIGH: u16 = 0x0004;
    /// Host semaphore GPU VA lower 32 bits (`NVA26F_SEMAPHOREB`).
    pub const SEMAPHORE_ADDRESS_LOW: u16 = 0x0005;
    /// Host semaphore payload / sequence value (`NVA26F_SEMAPHOREC`).
    pub const SEMAPHORE_SEQUENCE: u16 = 0x0006;
    /// Host semaphore trigger / operation word (`NVA26F_SEMAPHORED`).
    pub const SEMAPHORE_TRIGGER: u16 = 0x0007;
    /// Non-stalling interrupt (`NVA26F_NON_STALL_INTERRUPT`).
    pub const NON_STALL_INTERRUPT: u16 = 0x0008;
    /// Host write-cache flush (`NVA26F_WRCACHE_FLUSH`).
    pub const WRCACHE_FLUSH: u16 = 0x0009;
    /// Memory operation parameter A (`NVA26F_MEM_OP_A`, `0x0028 / 4`).
    pub const MEM_OP_A: u16 = 0x000A;
    /// GPU cache flush / invalidate barrier (`NVA26F_MEM_OP_B`, `0x002C / 4`).
    pub const MEM_OP_B: u16 = 0x000B;
    /// Memory operation parameter C (`NVA26F_MEM_OP_C`, `0x0030 / 4`).
    pub const MEM_OP_C: u16 = 0x000C;
    /// Memory operation parameter D (`NVA26F_MEM_OP_D`, `0x0034 / 4`).
    pub const MEM_OP_D: u16 = 0x000D;
    /// Reference counter (`NVA26F_SET_REFERENCE`).
    pub const REF_CNT: u16 = 0x0014;
    /// Legacy semaphore acquire.
    pub const SEMAPHORE_ACQUIRE: u16 = 0x001A;
    /// Legacy 4-byte semaphore release.
    pub const SEMAPHORE_RELEASE: u16 = 0x001B;
    /// Host1x syncpoint payload (`NVA26F_SYNCPOINTA`).
    pub const SYNCPOINT_PAYLOAD: u16 = 0x001C;
    /// Host1x syncpoint action (`NVA26F_SYNCPOINTB`).
    pub const SYNCPOINT_ACTION: u16 = 0x001D;
    /// Wait for bound engine idle (`NVA26F_WFI`).
    pub const WAIT_FOR_IDLE: u16 = 0x001E;
    /// First method word offset routed to the bound subchannel engine rather than the puller.
    pub const NON_PULLER_METHODS: u16 = 0x0040;
}

/// 64-bit GPFIFO entry descriptor (`dev_pbdma.ref.txt`, `dma_pusher.h:81-91`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GpfifoEntry {
    /// 40-bit GPU virtual address (bits `[0..40)`). Alignment is validated by the Puller.
    pub addr: GpuVAddr,
    /// Allow flush flag (bit `40`).
    pub allow_flush: bool,
    /// Hardware `LEVEL` bit (bit `41`: `false = MAIN`, `true = SUBROUTINE` pushbuffer level).
    pub is_push_buffer: bool,
    /// 21-bit count of 32-bit command words (bits `[42..63)`).
    pub word_count: WordCount,
    /// Sync barrier flag (bit `63`).
    pub sync: bool,
}

impl GpfifoEntry {
    const MAX_ADDR_EXCLUSIVE: u64 = 1_u64 << 40;
    const MAX_WORDS_EXCLUSIVE: u64 = 1_u64 << 21;

    /// Decodes a raw 64-bit GPFIFO entry word.
    #[must_use]
    pub const fn decode(raw: u64) -> Self {
        Self {
            addr: GpuVAddr::new(bits_u64::<0, 40>(raw)),
            allow_flush: bits_u64::<40, 1>(raw) != 0,
            is_push_buffer: bits_u64::<41, 1>(raw) != 0,
            word_count: WordCount::new(bits_u64::<42, 21>(raw)),
            sync: bits_u64::<63, 1>(raw) != 0,
        }
    }

    /// Encodes this entry into a 64-bit GPFIFO word, returning `None` if `addr >= 1 << 40` or
    /// `word_count >= 1 << 21`.
    #[must_use]
    pub const fn encode(self) -> Option<u64> {
        let addr = self.addr.get();
        let words = self.word_count.get();
        if addr >= Self::MAX_ADDR_EXCLUSIVE || words >= Self::MAX_WORDS_EXCLUSIVE {
            return None;
        }
        let mut raw = addr.wrapping_add(words << 42);
        if self.allow_flush {
            raw |= 1_u64 << 40;
        }
        if self.is_push_buffer {
            raw |= 1_u64 << 41;
        }
        if self.sync {
            raw |= 1_u64 << 63;
        }
        Some(raw)
    }
}

/// 3-bit pushbuffer method packet submission mode (`envytools/rnndb/fifo/dma-pusher`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, viberden_state::SaveState)]
pub enum SubmissionMode {
    /// Legacy incrementing method packet (`0`).
    IncreasingOld = 0,
    /// Incrementing method packet (`1`).
    Increasing = 1,
    /// Legacy non-incrementing method packet (`2`).
    NonIncreasingOld = 2,
    /// Non-incrementing method packet (`3`).
    NonIncreasing = 3,
    /// Inline 13-bit immediate argument in header (`4`).
    Inline = 4,
    /// Increment once after first word, then hold (`5`).
    IncreasingOnce = 5,
}

impl SubmissionMode {
    /// Decodes a 3-bit submission mode, rejecting reserved values `6` and `7`.
    pub const fn try_from_u8(raw: u8) -> Result<Self, MaxwellSpecError> {
        match raw {
            0 => Ok(Self::IncreasingOld),
            1 => Ok(Self::Increasing),
            2 => Ok(Self::NonIncreasingOld),
            3 => Ok(Self::NonIncreasing),
            4 => Ok(Self::Inline),
            5 => Ok(Self::IncreasingOnce),
            _ => Err(MaxwellSpecError::ReservedSubmissionMode(raw)),
        }
    }
}

/// Single-word sub-device mask command: `SEC_OP = 0` (`GRP0_USE_TERT`) with a non-zero `TERT_OP`
/// (`clc36f.h`: `NVC36F_DMA_TERT_OP 17:16`, `NVC36F_DMA_SUBDEVICE_MASK 15:4`). It carries no data
/// words and selects which GPUs execute the methods that follow.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SubDeviceMaskOp {
    /// `SET_SUB_DEVICE_MASK` (`TERT_OP = 1`): the current mask becomes the operand.
    Set(u16),
    /// `STORE_SUB_DEVICE_MASK` (`TERT_OP = 2`): remembers the operand for a later `Use`.
    Store(u16),
    /// `USE_SUB_DEVICE_MASK` (`TERT_OP = 3`): the current mask becomes the stored one.
    Use,
}

impl SubDeviceMaskOp {
    /// Decodes a sub-device mask command, or `None` for any method packet header.
    #[must_use]
    pub const fn decode(word: u32) -> Option<Self> {
        if bits_u32::<29, 3>(word) != 0 {
            return None;
        }
        let mask = u32_to_u16_masked(bits_u32::<4, 12>(word));
        match bits_u32::<16, 2>(word) {
            1 => Some(Self::Set(mask)),
            2 => Some(Self::Store(mask)),
            3 => Some(Self::Use),
            _ => None,
        }
    }
}

/// Decoded 32-bit pushbuffer command header (`dma_pusher.h:93-103`, `rnndb/fifo/dma-pusher`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MethodHeader {
    /// 13-bit method word offset (`0..=0x1FFF`, bits `[0..13)`).
    pub method: u16,
    /// 3-bit target subchannel (`0..=7`, bits `[13..16)`).
    pub subchannel: u8,
    /// 13-bit word count or inline immediate value (`0..=0x1FFF`, bits `[16..29)`).
    pub arg_or_count: u16,
    /// 3-bit packet submission mode (bits `[29..32)`).
    pub mode: SubmissionMode,
}

impl MethodHeader {
    /// Decodes a 32-bit pushbuffer method header word.
    ///
    /// The legacy `GRP0`/`GRP2` modes (`0`, `2`) keep the NV04 layout: byte method address in
    /// bits `[2..13)` and count in bits `[18..29)`, with `TERT_OP` (bits `[16..18)`) zero. A
    /// non-zero `TERT_OP` there is a sub-device mask command ([`SubDeviceMaskOp`]) or reserved.
    pub const fn decode(word: u32) -> Result<Self, MaxwellSpecError> {
        let mode_raw = u32_to_u8_masked(bits_u32::<29, 3>(word));
        let mode = match SubmissionMode::try_from_u8(mode_raw) {
            Ok(mode) => mode,
            Err(err) => return Err(err),
        };
        if matches!(
            mode,
            SubmissionMode::IncreasingOld | SubmissionMode::NonIncreasingOld
        ) {
            let tert = bits_u32::<16, 2>(word);
            if tert != 0 {
                return Err(MaxwellSpecError::InvalidEnumField {
                    field: "pushbuffer_tert_op",
                    raw: tert,
                });
            }
            return Ok(Self {
                method: u32_to_u16_masked(bits_u32::<2, 11>(word)),
                subchannel: u32_to_u8_masked(bits_u32::<13, 3>(word)),
                arg_or_count: u32_to_u16_masked(bits_u32::<18, 11>(word)),
                mode,
            });
        }
        Ok(Self {
            method: u32_to_u16_masked(bits_u32::<0, 13>(word)),
            subchannel: u32_to_u8_masked(bits_u32::<13, 3>(word)),
            arg_or_count: u32_to_u16_masked(bits_u32::<16, 13>(word)),
            mode,
        })
    }

    /// Encodes this method header into a 32-bit word, returning `None` if any field overflows its
    /// bit width (`method > 0x1FFF`, `subchannel > 7`, `arg_or_count > 0x1FFF`).
    #[must_use]
    pub const fn encode(self) -> Option<u32> {
        if self.method > 0x1FFF || self.subchannel > 7 || self.arg_or_count > 0x1FFF {
            return None;
        }
        if matches!(
            self.mode,
            SubmissionMode::IncreasingOld | SubmissionMode::NonIncreasingOld
        ) {
            if self.method > 0x7FF || self.arg_or_count > 0x7FF {
                return None;
            }
            let method = (self.method as u32) << 2;
            let subchannel = (self.subchannel as u32) << 13;
            let count = (self.arg_or_count as u32) << 18;
            let mode = (self.mode as u32) << 29;
            return Some(
                method
                    .wrapping_add(subchannel)
                    .wrapping_add(count)
                    .wrapping_add(mode),
            );
        }
        let method = self.method as u32;
        let subchannel = (self.subchannel as u32) << 13;
        let arg = (self.arg_or_count as u32) << 16;
        let mode = (self.mode as u32) << 29;
        Some(
            method
                .wrapping_add(subchannel)
                .wrapping_add(arg)
                .wrapping_add(mode),
        )
    }
}

/// Host1x syncpoint operation (`SYNCPOINT_ACTION` bit `0`, `puller.h:71-74`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FenceOp {
    /// Wait until syncpoint reaches threshold (`0`).
    Acquire = 0,
    /// Increment syncpoint counter (`1`).
    Increment = 1,
}

/// Decoded `SYNCPOINT_ACTION` (`0x001D`) register (`puller.h:76-80`, `cla26f.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FenceAction {
    /// Syncpoint operation (bit `0`).
    pub op: FenceOp,
    /// 24-bit syncpoint identifier (bits `[8..32)`).
    pub syncpoint_id: u32,
}

impl FenceAction {
    /// Decodes a raw `SYNCPOINT_ACTION` word.
    #[must_use]
    pub const fn decode(raw: u32) -> Self {
        let op = if bits_u32::<0, 1>(raw) == 0 {
            FenceOp::Acquire
        } else {
            FenceOp::Increment
        };
        Self {
            op,
            syncpoint_id: bits_u32::<8, 24>(raw),
        }
    }

    /// Encodes a `FenceAction`, returning `None` if `syncpoint_id` exceeds 24 bits.
    #[must_use]
    pub const fn encode(self) -> Option<u32> {
        if self.syncpoint_id > 0x00FF_FFFF {
            return None;
        }
        Some((self.op as u32).wrapping_add(self.syncpoint_id << 8))
    }
}

/// Host `SEMAPHORE_TRIGGER` (`0x0007`) operation code in bits `[0..4)`.
///
/// Sources: `NVIDIA/open-gpu-doc/classes/host/cla26f.h:82-96` (`NVA26F_SEMAPHORED_OPERATION`),
/// `Vibeden/src/video_core/engines/puller.h:171-176`, `puller.cpp:716-725`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SemaphoreTriggerOp {
    /// Wait until memory equals payload (`0x1`).
    AcquireEqual = 0x1,
    /// Write release payload (4 B or 16 B per [`SemaphoreReleaseSize`]) (`0x2`).
    WriteLong = 0x2,
    /// Wait until memory is `>=` payload (`0x4`).
    AcquireGequal = 0x4,
    /// Wait until `(memory & payload) != 0` (`0x8`).
    AcquireMask = 0x8,
}

impl SemaphoreTriggerOp {
    /// Decodes bits `[0..4)` of `SEMAPHORE_TRIGGER`, failing closed on any value outside
    /// `{0x1, 0x2, 0x4, 0x8}`.
    pub const fn decode(trigger_word: u32) -> Result<Self, MaxwellSpecError> {
        let raw = bits_u32::<0, 4>(trigger_word);
        match raw {
            0x1 => Ok(Self::AcquireEqual),
            0x2 => Ok(Self::WriteLong),
            0x4 => Ok(Self::AcquireGequal),
            0x8 => Ok(Self::AcquireMask),
            _ => Err(MaxwellSpecError::InvalidEnumField {
                field: "semaphore_trigger_op",
                raw,
            }),
        }
    }
}

/// Host `SEMAPHORE_TRIGGER` (`0x0007`) release payload size in bit `24`.
///
/// Sources: `NVIDIA/open-gpu-doc/classes/host/cla26f.h:82-96` (`NVA26F_SEMAPHORED_RELEASE_SIZE`:
/// `RELEASE_SIZE_16BYTE = 0x0`, `RELEASE_SIZE_4BYTE = 0x1`),
/// `Vibeden/src/video_core/engines/puller.cpp:721-738`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SemaphoreReleaseSize {
    /// 16-byte release (payload + timestamp, bit `24 == 0`).
    Bytes16 = 0,
    /// 4-byte fence release (payload word only, bit `24 == 1`).
    Bytes4 = 1,
}

impl SemaphoreReleaseSize {
    /// Decodes bit `24` of `SEMAPHORE_TRIGGER`.
    #[must_use]
    pub const fn decode(trigger_word: u32) -> Self {
        if bits_u32::<24, 1>(trigger_word) == 0 {
            Self::Bytes16
        } else {
            Self::Bytes4
        }
    }

    /// Returns the exact number of guest bytes written by a `WriteLong` release.
    #[must_use]
    pub const fn byte_len(self) -> ByteLen {
        match self {
            Self::Bytes16 => ByteLen::new(16),
            Self::Bytes4 => ByteLen::new(4),
        }
    }
}

#[cfg(test)]
mod tests {
    use viberden_types::{ByteLen, GpuVAddr, WordCount};

    use super::{
        FenceAction, FenceOp, GpfifoEntry, MethodHeader, SemaphoreReleaseSize, SemaphoreTriggerOp,
        SubmissionMode, puller_method,
    };
    use crate::maxwell::MaxwellSpecError;

    #[test]
    fn gpfifo_entry_bitfields_and_boundaries() {
        let zero = GpfifoEntry::decode(0);
        assert_eq!(zero.addr, GpuVAddr::ZERO);
        assert!(!zero.allow_flush);
        assert!(!zero.is_push_buffer);
        assert_eq!(zero.word_count, WordCount::ZERO);
        assert!(!zero.sync);
        assert_eq!(zero.encode(), Some(0));

        // Isolate each field at its exact bit position.
        let addr_max = GpfifoEntry {
            addr: GpuVAddr::new(0x00FF_FFFF_FFFC),
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::ZERO,
            sync: false,
        };
        assert_eq!(addr_max.encode(), Some(0x0000_00FF_FFFF_FFFC));
        assert_eq!(GpfifoEntry::decode(0x0000_00FF_FFFF_FFFC), addr_max);

        let allow_flush = GpfifoEntry::decode(1_u64 << 40);
        assert!(allow_flush.allow_flush);
        assert!(!allow_flush.is_push_buffer);
        assert!(!allow_flush.sync);
        assert_eq!(allow_flush.addr, GpuVAddr::ZERO);
        assert_eq!(allow_flush.word_count, WordCount::ZERO);
        assert_eq!(allow_flush.encode(), Some(1_u64 << 40));

        let push_buf = GpfifoEntry::decode(1_u64 << 41);
        assert!(!push_buf.allow_flush);
        assert!(push_buf.is_push_buffer);
        assert!(!push_buf.sync);
        assert_eq!(push_buf.encode(), Some(1_u64 << 41));

        let words_max = GpfifoEntry {
            addr: GpuVAddr::ZERO,
            allow_flush: false,
            is_push_buffer: false,
            word_count: WordCount::new(0x1F_FFFF),
            sync: false,
        };
        assert_eq!(words_max.encode(), Some(0x1F_FFFF_u64 << 42));
        assert_eq!(GpfifoEntry::decode(0x1F_FFFF_u64 << 42), words_max);

        let sync = GpfifoEntry::decode(1_u64 << 63);
        assert!(sync.sync);
        assert!(!sync.allow_flush);
        assert!(!sync.is_push_buffer);
        assert_eq!(sync.word_count, WordCount::ZERO);
        assert_eq!(sync.encode(), Some(1_u64 << 63));

        // Reject out-of-range addr (>= 1 << 40) and word_count (>= 1 << 21).
        assert_eq!(
            GpfifoEntry {
                addr: GpuVAddr::new(1_u64 << 40),
                ..zero
            }
            .encode(),
            None
        );
        assert_eq!(
            GpfifoEntry {
                word_count: WordCount::new(1_u64 << 21),
                ..zero
            }
            .encode(),
            None
        );
    }

    #[test]
    fn method_header_all_modes_and_reserved_rejected() {
        // Legacy GRP0/GRP2 methods: byte address [2..13), count [18..29), TERT_OP zero.
        for (raw_mode, mode) in [
            (0_u32, SubmissionMode::IncreasingOld),
            (2, SubmissionMode::NonIncreasingOld),
        ] {
            let hdr = MethodHeader {
                method: 0x05A5,
                subchannel: 5,
                arg_or_count: 0x04F1,
                mode,
            };
            let word = (0x05A5_u32 << 2) | (5 << 13) | (0x04F1 << 18) | (raw_mode << 29);
            assert_eq!(hdr.encode(), Some(word));
            assert_eq!(MethodHeader::decode(word), Ok(hdr));
            assert_eq!(
                MethodHeader {
                    method: 0x800,
                    ..hdr
                }
                .encode(),
                None
            );
            assert_eq!(
                MethodHeader::decode(word | (1 << 16)),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "pushbuffer_tert_op",
                    raw: 1
                })
            );
        }
        let modes = [
            (1_u8, SubmissionMode::Increasing),
            (3, SubmissionMode::NonIncreasing),
            (4, SubmissionMode::Inline),
            (5, SubmissionMode::IncreasingOnce),
        ];
        for (raw_mode, expected_mode) in modes {
            let hdr = MethodHeader {
                method: 0x1A5A,
                subchannel: 5,
                arg_or_count: 0x13C7,
                mode: expected_mode,
            };
            let encoded = hdr.encode();
            let expected_word =
                0x1A5A_u32 | (5_u32 << 13) | (0x13C7_u32 << 16) | (u32::from(raw_mode) << 29);
            assert_eq!(encoded, Some(expected_word));
            assert_eq!(MethodHeader::decode(expected_word), Ok(hdr));
        }

        // Max legal boundaries.
        let max_hdr = MethodHeader {
            method: 0x1FFF,
            subchannel: 7,
            arg_or_count: 0x1FFF,
            mode: SubmissionMode::IncreasingOnce,
        };
        assert_eq!(
            max_hdr.encode().and_then(|w| MethodHeader::decode(w).ok()),
            Some(max_hdr)
        );

        // Reserved submission modes 6 and 7 fail closed.
        assert_eq!(
            MethodHeader::decode(6_u32 << 29),
            Err(MaxwellSpecError::ReservedSubmissionMode(6))
        );
        assert_eq!(
            MethodHeader::decode(7_u32 << 29),
            Err(MaxwellSpecError::ReservedSubmissionMode(7))
        );

        // Out-of-range encode fields fail closed.
        assert_eq!(
            MethodHeader {
                method: 0x2000,
                ..max_hdr
            }
            .encode(),
            None
        );
        assert_eq!(
            MethodHeader {
                subchannel: 8,
                ..max_hdr
            }
            .encode(),
            None
        );
        assert_eq!(
            MethodHeader {
                arg_or_count: 0x2000,
                ..max_hdr
            }
            .encode(),
            None
        );
    }

    #[test]
    fn fence_action_and_puller_methods() {
        let acq = FenceAction {
            op: FenceOp::Acquire,
            syncpoint_id: 0x00AB_CDEF,
        };
        assert_eq!(acq.encode(), Some(0xABCD_EF00));
        assert_eq!(FenceAction::decode(0xABCD_EF00), acq);

        let inc = FenceAction {
            op: FenceOp::Increment,
            syncpoint_id: 0x0000_002A,
        };
        assert_eq!(inc.encode(), Some(0x0000_2A01));
        assert_eq!(FenceAction::decode(0x0000_2A01), inc);

        let max_id = FenceAction {
            op: FenceOp::Increment,
            syncpoint_id: 0x00FF_FFFF,
        };
        assert_eq!(max_id.encode(), Some(0xFFFF_FF01));
        assert_eq!(FenceAction::decode(0xFFFF_FF01), max_id);

        assert_eq!(
            FenceAction {
                op: FenceOp::Acquire,
                syncpoint_id: 0x0100_0000,
            }
            .encode(),
            None
        );

        assert_eq!(puller_method::SET_OBJECT, 0x0000);
        assert_eq!(puller_method::SEMAPHORE_TRIGGER, 0x0007);
        assert_eq!(puller_method::SYNCPOINT_ACTION, 0x001D);
        assert_eq!(puller_method::NON_PULLER_METHODS, 0x0040);
    }

    #[test]
    fn semaphore_trigger_op_and_release_size_vectors() {
        // Explicit valid ops with upper bits set to ensure only bits [0..4) are inspected.
        assert_eq!(
            SemaphoreTriggerOp::decode(0xFFFF_FFF1),
            Ok(SemaphoreTriggerOp::AcquireEqual)
        );
        assert_eq!(
            SemaphoreTriggerOp::decode(0x0100_0002),
            Ok(SemaphoreTriggerOp::WriteLong)
        );
        assert_eq!(
            SemaphoreTriggerOp::decode(0xABCD_0004),
            Ok(SemaphoreTriggerOp::AcquireGequal)
        );
        assert_eq!(
            SemaphoreTriggerOp::decode(0x0000_0008),
            Ok(SemaphoreTriggerOp::AcquireMask)
        );

        // Fail closed on every reserved 4-bit op code outside {1, 2, 4, 8}.
        for raw in 0_u32..16 {
            if matches!(raw, 1 | 2 | 4 | 8) {
                continue;
            }
            assert_eq!(
                SemaphoreTriggerOp::decode(0x0100_0000 | raw),
                Err(MaxwellSpecError::InvalidEnumField {
                    field: "semaphore_trigger_op",
                    raw,
                })
            );
        }

        // Bit 24 = 0 => Bytes16 (16 B payload + timestamp); Bit 24 = 1 => Bytes4 (4 B fence).
        let rel16 = SemaphoreReleaseSize::decode(0xFEFF_FFFF);
        assert_eq!(rel16, SemaphoreReleaseSize::Bytes16);
        assert_eq!(rel16.byte_len(), ByteLen::new(16));

        let rel4 = SemaphoreReleaseSize::decode(1_u32 << 24);
        assert_eq!(rel4, SemaphoreReleaseSize::Bytes4);
        assert_eq!(rel4.byte_len(), ByteLen::new(4));
    }

    #[test]
    fn subdevice_mask_and_legacy_method_header_boundaries() {
        use super::SubDeviceMaskOp;
        assert_eq!(
            SubDeviceMaskOp::decode((1u32 << 16) | (0x5Au32 << 4)),
            Some(SubDeviceMaskOp::Set(0x5A))
        );
        assert_eq!(
            SubDeviceMaskOp::decode((2u32 << 16) | (0xA5u32 << 4)),
            Some(SubDeviceMaskOp::Store(0xA5))
        );
        assert_eq!(
            SubDeviceMaskOp::decode(3u32 << 16),
            Some(SubDeviceMaskOp::Use)
        );
        assert_eq!(SubDeviceMaskOp::decode(0x0000_00F0), None);
        assert_eq!(SubDeviceMaskOp::decode((1u32 << 29) | (1u32 << 16)), None);

        let max_legacy = MethodHeader {
            method: 0x7FF,
            subchannel: 7,
            arg_or_count: 0x7FF,
            mode: SubmissionMode::IncreasingOld,
        };
        let encoded = max_legacy.encode().expect("exact 11-bit max must encode");
        assert_eq!(MethodHeader::decode(encoded), Ok(max_legacy));
        assert_eq!(
            MethodHeader {
                method: 0x800,
                ..max_legacy
            }
            .encode(),
            None
        );
        assert_eq!(
            MethodHeader {
                arg_or_count: 0x800,
                ..max_legacy
            }
            .encode(),
            None
        );
    }
}
