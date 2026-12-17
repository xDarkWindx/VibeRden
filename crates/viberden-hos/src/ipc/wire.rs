//! Pure Horizon OS HIPC / CMIF / TIPC wire format parser and builder (`#![forbid(unsafe_code)]`).
//!
//! Operates strictly over the fixed 256-byte (`0x100` B / 64 `u32` words) TLS IPC command buffer
//! with fail-closed validation, explicit separation of unaligned vs 16-byte-aligned raw-section
//! cursors, and a bodyless fast-path for `Close (2)` / `TipcClose (15)` before alignment.

use std::error::Error;
use std::fmt;

use crate::page_table::HOS_VA_LIMIT_39;
use crate::result::ResultCode;

/// Fixed byte size of the Horizon OS TLS IPC command buffer (`0x100` bytes).
pub const IPC_BUFFER_SIZE: usize = 0x100;
/// Fixed 32-bit word count of the Horizon OS TLS IPC command buffer (`64` words).
pub const IPC_BUFFER_WORDS: usize = IPC_BUFFER_SIZE / 4;
/// CMIF incoming data payload magic (`"SFCI"`, little-endian `0x4943_4653`).
pub const CMIF_IN_MAGIC: u32 = 0x4943_4653;
/// CMIF outgoing data payload magic (`"SFCO"`, little-endian `0x4F43_4653`).
pub const CMIF_OUT_MAGIC: u32 = 0x4F43_4653;
/// Mandatory 16-byte (4-word) CMIF raw-section alignment.
pub const CMIF_ALIGNMENT_WORDS: usize = 4;
/// Mandatory 4-word (16-byte) padding budget included in CMIF response `data_words`.
pub const CMIF_PADDING_WORDS: usize = 4;
/// Byte size of [`CmifInHeader`] and [`CmifOutHeader`] (`16` bytes / 4 words).
pub const CMIF_HEADER_BYTES: usize = 16;
/// Byte size of [`CmifDomainInHeader`] and [`CmifDomainOutHeader`] (`16` bytes / 4 words).
pub const CMIF_DOMAIN_HEADER_BYTES: usize = 16;
/// Maximum number of copy or move handles representable in a 4-bit `HandleDescriptor` field.
pub const MAX_DESCRIPTOR_HANDLES: usize = 15;

/// Diagnostic counters incremented on fail-closed wire rejections.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct WireCounters {
    /// Count of requests rejected for carrying `W` (receive-static-override) descriptors (`num_buf_w > 0`).
    pub unsupported_w_descriptors: u64,
    /// Count of requests rejected for using `BufferCFlags::Inlined (1)`.
    pub unsupported_inline_c_buffers: u64,
    /// Count of malformed wire frames rejected fail-closed.
    pub malformed_messages: u64,
}

/// Fail-closed error returned by the HIPC / CMIF / TIPC wire parser or builder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WireError {
    /// Command type `0` (`Invalid`) or reserved `8..=14`.
    UnknownCommandType(u16),
    /// `Close (2)` or `TipcClose (15)` carried non-zero descriptors or `data_words > 0`.
    MalformedCloseCommand,
    /// `num_buf_w > 0` is unsupported in Phase 1 (fail-closed).
    UnsupportedDescriptorW,
    /// `BufferCFlags::Inlined (1)` is unsupported in Phase 1 (fail-closed).
    UnsupportedInlineBufferC,
    /// Handle or buffer descriptors extend past the 64-word TLS buffer.
    DescriptorOutOfBounds,
    /// Raw data section or trailing `C` descriptors extend past the 64-word TLS buffer.
    RawDataOutOfBounds,
    /// Buffer descriptor virtual address exceeds the HOS VA limit.
    InvalidBufferAddress(u64),
    /// CMIF incoming header magic was not `"SFCI"`.
    InvalidCmifMagic(u32),
    /// Raw data section is too small to hold the required CMIF / domain header.
    TruncatedCmifHeader,
    /// Domain header command byte was neither `SendMessage (1)` nor `CloseVirtualHandle (2)`.
    InvalidDomainCommand(u8),
    /// Domain header carried `object_id == 0`.
    InvalidDomainObjectId,
    /// Domain `SendMessage` carried `data_payload_size < 16` or out of bounds.
    InvalidDomainPayloadSize,
    /// Outgoing reply does not fit inside the 256-byte TLS IPC buffer.
    ResponseTooLarge,
    /// Outgoing reply requested more than 15 copy or move handles.
    TooManyHandles,
}

impl WireError {
    /// Maps a wire error to its Horizon OS [`ResultCode`].
    #[must_use]
    pub const fn to_result_code(self) -> ResultCode {
        match self {
            Self::UnsupportedDescriptorW | Self::UnsupportedInlineBufferC => {
                ResultCode::HIPC_NOT_SUPPORTED
            }
            Self::UnknownCommandType(_)
            | Self::MalformedCloseCommand
            | Self::DescriptorOutOfBounds
            | Self::RawDataOutOfBounds
            | Self::InvalidBufferAddress(_)
            | Self::TooManyHandles => ResultCode::HIPC_INVALID_MESSAGE,
            Self::InvalidCmifMagic(_) | Self::InvalidDomainCommand(_) => {
                ResultCode::CMIF_INVALID_HEADER
            }
            Self::TruncatedCmifHeader => ResultCode::CMIF_INVALID_HEADER_SIZE,
            Self::InvalidDomainObjectId => ResultCode::CMIF_INVALID_IN_OBJECT,
            Self::InvalidDomainPayloadSize => ResultCode::CMIF_INVALID_IN_RAW_SIZE,
            Self::ResponseTooLarge => ResultCode::CMIF_INVALID_OUT_RAW_SIZE,
        }
    }
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnknownCommandType(ty) => write!(f, "unknown IPC command type {ty}"),
            Self::MalformedCloseCommand => {
                write!(f, "IPC Close/TipcClose command must carry no body")
            }
            Self::UnsupportedDescriptorW => {
                write!(f, "HIPC W buffer descriptors are not supported in Phase 1")
            }
            Self::UnsupportedInlineBufferC => {
                write!(f, "HIPC inlined C buffers are not supported in Phase 1")
            }
            Self::DescriptorOutOfBounds => write!(f, "IPC descriptors exceed 256-byte TLS buffer"),
            Self::RawDataOutOfBounds => write!(f, "IPC raw data section exceeds TLS buffer"),
            Self::InvalidBufferAddress(addr) => {
                write!(f, "IPC buffer address 0x{addr:X} exceeds HOS VA limit")
            }
            Self::InvalidCmifMagic(magic) => {
                write!(f, "invalid CMIF magic 0x{magic:08X} (expected SFCI)")
            }
            Self::TruncatedCmifHeader => write!(f, "truncated CMIF or domain header"),
            Self::InvalidDomainCommand(cmd) => write!(f, "invalid CMIF domain command {cmd}"),
            Self::InvalidDomainObjectId => write!(f, "CMIF domain object_id must be non-zero"),
            Self::InvalidDomainPayloadSize => write!(f, "invalid CMIF domain data_payload_size"),
            Self::ResponseTooLarge => write!(f, "IPC response exceeds 256-byte TLS buffer"),
            Self::TooManyHandles => write!(f, "IPC handle descriptor exceeds 15 handles"),
        }
    }
}

impl Error for WireError {}

/// Decoded 16-bit HIPC/CMIF/TIPC command type (word 0, bits `[0..16)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CommandType {
    /// Invalid (`0`).
    Invalid,
    /// Legacy CMIF request (`1`).
    LegacyRequest,
    /// CMIF session close (`2`).
    Close,
    /// Legacy CMIF control (`3`).
    LegacyControl,
    /// Standard CMIF request (`4`).
    Request,
    /// Standard CMIF control (`5`).
    Control,
    /// CMIF request with context (`6`).
    RequestWithContext,
    /// CMIF control with context (`7`).
    ControlWithContext,
    /// TIPC session close (`15`).
    TipcClose,
    /// TIPC command (`raw >= 16`, storing `tipc_cmd_id = raw - 16`).
    Tipc(u16),
}

impl CommandType {
    /// Decodes a raw 16-bit command type, rejecting reserved values `8..=14`.
    pub const fn from_raw(raw: u16) -> Result<Self, WireError> {
        match raw {
            0 => Ok(Self::Invalid),
            1 => Ok(Self::LegacyRequest),
            2 => Ok(Self::Close),
            3 => Ok(Self::LegacyControl),
            4 => Ok(Self::Request),
            5 => Ok(Self::Control),
            6 => Ok(Self::RequestWithContext),
            7 => Ok(Self::ControlWithContext),
            8..=14 => Err(WireError::UnknownCommandType(raw)),
            15 => Ok(Self::TipcClose),
            _ => Ok(Self::Tipc(raw.wrapping_sub(16))),
        }
    }

    /// Encodes this command type back to its raw 16-bit wire discriminant.
    #[must_use]
    pub const fn to_raw(self) -> u16 {
        match self {
            Self::Invalid => 0,
            Self::LegacyRequest => 1,
            Self::Close => 2,
            Self::LegacyControl => 3,
            Self::Request => 4,
            Self::Control => 5,
            Self::RequestWithContext => 6,
            Self::ControlWithContext => 7,
            Self::TipcClose => 15,
            Self::Tipc(id) => id.wrapping_add(16),
        }
    }

    /// Returns `true` for TIPC commands (`>= 16`) or `TipcClose (15)`.
    #[must_use]
    pub const fn is_tipc(self) -> bool {
        matches!(self, Self::Tipc(_) | Self::TipcClose)
    }

    /// Returns `true` for bodyless close commands (`Close (2)` or `TipcClose (15)`).
    #[must_use]
    pub const fn is_close(self) -> bool {
        matches!(self, Self::Close | Self::TipcClose)
    }

    /// Returns `true` for CMIF control commands (`3`, `5`, `7`).
    #[must_use]
    pub const fn is_control(self) -> bool {
        matches!(
            self,
            Self::LegacyControl | Self::Control | Self::ControlWithContext
        )
    }
}

/// Decoded 4-bit receive-list (`C`) descriptor flags (word 1, bits `[10..14)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferCFlags {
    /// `0`: no `C` descriptors.
    Disabled,
    /// `1`: inlined `C` buffer (rejected fail-closed in Phase 1).
    Inlined,
    /// `2`: single `C` descriptor at `buffer_c_offset_word`.
    Single,
    /// `3..=15`: `count = flags - 2` (`1..=13`) `C` descriptors at `buffer_c_offset_word`.
    Multi(u8),
}

impl BufferCFlags {
    /// Decodes the 4-bit raw `c_descriptor_flags` field.
    #[must_use]
    pub const fn from_raw(raw: u8) -> Self {
        match raw & 0x0F {
            0 => Self::Disabled,
            1 => Self::Inlined,
            2 => Self::Single,
            n => Self::Multi(n.wrapping_sub(2)),
        }
    }

    /// Encodes back to the 4-bit wire field.
    #[must_use]
    pub const fn to_raw(self) -> u8 {
        match self {
            Self::Disabled => 0,
            Self::Inlined => 1,
            Self::Single => 2,
            Self::Multi(count) => count.wrapping_add(2) & 0x0F,
        }
    }

    /// Returns the number of `BufferDescriptorC` entries, or `UnsupportedInlineBufferC` for `Inlined`.
    pub const fn descriptor_count(self) -> Result<usize, WireError> {
        match self {
            Self::Disabled => Ok(0),
            Self::Inlined => Err(WireError::UnsupportedInlineBufferC),
            Self::Single => Ok(1),
            Self::Multi(n) => Ok(n as usize),
        }
    }
}

/// First 2 words (8 bytes) of every HIPC / CMIF / TIPC message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandHeader {
    /// Command type (`word0[0..16)`).
    pub command_type: CommandType,
    /// Number of `X` (pointer/static) input buffer descriptors (`word0[16..20)`).
    pub num_buf_x: u8,
    /// Number of `A` (send/map-alias) input buffer descriptors (`word0[20..24)`).
    pub num_buf_a: u8,
    /// Number of `B` (receive/map-alias) output buffer descriptors (`word0[24..28)`).
    pub num_buf_b: u8,
    /// Number of `W` (exchange) buffer descriptors (`word0[28..32)`).
    pub num_buf_w: u8,
    /// Raw data section length in 32-bit words (`word1[0..10)`).
    pub data_words: u16,
    /// `C` descriptor flags (`word1[10..14)`).
    pub c_descriptor_flags: BufferCFlags,
    /// Whether a [`HandleDescriptor`] follows word 1 (`word1[31]`).
    pub enable_handle_descriptor: bool,
}

impl CommandHeader {
    /// Decodes a [`CommandHeader`] from words 0 and 1 (little-endian).
    pub const fn decode(w0: u32, w1: u32) -> Result<Self, WireError> {
        let raw_type = (w0 & 0xFFFF) as u16;
        let command_type = match CommandType::from_raw(raw_type) {
            Ok(ty) => ty,
            Err(e) => return Err(e),
        };
        let num_buf_x = ((w0 >> 16) & 0x0F) as u8;
        let num_buf_a = ((w0 >> 20) & 0x0F) as u8;
        let num_buf_b = ((w0 >> 24) & 0x0F) as u8;
        let num_buf_w = ((w0 >> 28) & 0x0F) as u8;
        let data_words = (w1 & 0x03FF) as u16;
        let c_descriptor_flags = BufferCFlags::from_raw(((w1 >> 10) & 0x0F) as u8);
        let enable_handle_descriptor = (w1 >> 31) != 0;

        Ok(Self {
            command_type,
            num_buf_x,
            num_buf_a,
            num_buf_b,
            num_buf_w,
            data_words,
            c_descriptor_flags,
            enable_handle_descriptor,
        })
    }

    /// Encodes this [`CommandHeader`] into `[word0, word1]`.
    #[must_use]
    pub const fn encode(self) -> [u32; 2] {
        let w0 = (self.command_type.to_raw() as u32)
            | (((self.num_buf_x & 0x0F) as u32) << 16)
            | (((self.num_buf_a & 0x0F) as u32) << 20)
            | (((self.num_buf_b & 0x0F) as u32) << 24)
            | (((self.num_buf_w & 0x0F) as u32) << 28);
        let w1 = ((self.data_words & 0x03FF) as u32)
            | (((self.c_descriptor_flags.to_raw() & 0x0F) as u32) << 10)
            | (if self.enable_handle_descriptor {
                1u32 << 31
            } else {
                0
            });
        [w0, w1]
    }
}

/// Decoded HIPC `HandleDescriptor`.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct HandleDescriptor {
    /// Whether the caller requested PID injection (`header[0]`).
    pub send_pid: bool,
    /// Caller PID (when `send_pid == true`; kernel overrides guest value on receive).
    pub pid: Option<u64>,
    /// Guest handles to copy (`num_copy_handles` × `u32`).
    pub copy_handles: Vec<u32>,
    /// Guest handles to move (`num_move_handles` × `u32`).
    pub move_handles: Vec<u32>,
}

/// Decoded HIPC `BufferDescriptorX` (2 words = 8 bytes, 39-bit address + 16-bit size).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescriptorX {
    /// Decoded 12-bit pointer buffer index (`counter[0..6] | counter[9..12]`).
    pub counter: u16,
    /// Reconstructed 39-bit guest virtual address.
    pub address: u64,
    /// 16-bit byte length.
    pub size: u16,
}

impl BufferDescriptorX {
    /// Decodes a `BufferDescriptorX` from two 32-bit little-endian words.
    #[must_use]
    pub const fn decode(w0: u32, w1: u32) -> Self {
        let counter_lo = (w0 & 0x3F) as u16;
        let counter_hi = (((w0 >> 9) & 0x07) as u16) << 9;
        let counter = counter_lo | counter_hi;
        let addr_32_35 = ((w0 >> 12) & 0x0F) as u64;
        let addr_36_38 = ((w0 >> 6) & 0x07) as u64;
        let address = (w1 as u64) | (addr_32_35 << 32) | (addr_36_38 << 36);
        let size = (w0 >> 16) as u16;
        Self {
            counter,
            address,
            size,
        }
    }

    /// Encodes a `BufferDescriptorX` into `[w0, w1]`.
    #[must_use]
    pub const fn encode(self) -> [u32; 2] {
        let counter_lo = (self.counter & 0x3F) as u32;
        let counter_hi = (((self.counter >> 9) & 0x07) as u32) << 9;
        let addr_36_38 = (((self.address >> 36) & 0x07) as u32) << 6;
        let addr_32_35 = (((self.address >> 32) & 0x0F) as u32) << 12;
        let size_bits = (self.size as u32) << 16;
        let w0 = counter_lo | addr_36_38 | counter_hi | addr_32_35 | size_bits;
        let w1 = (self.address & 0xFFFF_FFFF) as u32;
        [w0, w1]
    }
}

/// Decoded HIPC `BufferDescriptorABW` (3 words = 12 bytes, 39-bit address + 36-bit size).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescriptorABW {
    /// Reconstructed 39-bit guest virtual address.
    pub address: u64,
    /// Reconstructed 36-bit byte length.
    pub size: u64,
    /// 2-bit transfer flags (`w2[0..2)`).
    pub flags: u8,
}

impl BufferDescriptorABW {
    /// Decodes a `BufferDescriptorABW` from three 32-bit little-endian words.
    #[must_use]
    pub const fn decode(w0: u32, w1: u32, w2: u32) -> Self {
        let flags = (w2 & 0x03) as u8;
        let addr_36_38 = ((w2 >> 2) & 0x07) as u64;
        let size_32_35 = ((w2 >> 24) & 0x0F) as u64;
        let addr_32_35 = ((w2 >> 28) & 0x0F) as u64;
        let address = (w1 as u64) | (addr_32_35 << 32) | (addr_36_38 << 36);
        let size = (w0 as u64) | (size_32_35 << 32);
        Self {
            address,
            size,
            flags,
        }
    }

    /// Encodes a `BufferDescriptorABW` into `[w0, w1, w2]`.
    #[must_use]
    pub const fn encode(self) -> [u32; 3] {
        let w0 = (self.size & 0xFFFF_FFFF) as u32;
        let w1 = (self.address & 0xFFFF_FFFF) as u32;
        let w2 = ((self.flags & 0x03) as u32)
            | ((((self.address >> 36) & 0x07) as u32) << 2)
            | ((((self.size >> 32) & 0x0F) as u32) << 24)
            | ((((self.address >> 32) & 0x0F) as u32) << 28);
        [w0, w1, w2]
    }
}

/// Decoded HIPC `BufferDescriptorC` (2 words = 8 bytes, 48-bit address validated against the
/// process address-space limit: `HOS_VA_LIMIT_39` for A64, `HOS_VA_LIMIT_32` for A32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDescriptorC {
    /// Guest virtual address (validated against `address_limit` without overflow).
    pub address: u64,
    /// 16-bit byte length.
    pub size: u16,
}

/// Validates that `[address, address + size)` fits within `[0, address_limit)` in `u64` without
/// overflow (`docs/architecture.md` §6.4.5, `#250 [D]`).
pub const fn validate_buffer_address_range(
    address: u64,
    size: u64,
    address_limit: u64,
) -> Result<(), WireError> {
    if address >= address_limit {
        return Err(WireError::InvalidBufferAddress(address));
    }
    match address.checked_add(size) {
        Some(end) if end <= address_limit => Ok(()),
        _ => Err(WireError::InvalidBufferAddress(address)),
    }
}

impl BufferDescriptorC {
    /// Decodes a `BufferDescriptorC` from two 32-bit little-endian words and validates against
    /// [`HOS_VA_LIMIT_39`].
    pub const fn decode(w0: u32, w1: u32) -> Result<Self, WireError> {
        Self::decode_with_address_limit(w0, w1, HOS_VA_LIMIT_39)
    }

    /// Decodes a `BufferDescriptorC` from two 32-bit little-endian words and validates both base
    /// and exclusive end against `address_limit` without overflow.
    pub const fn decode_with_address_limit(
        w0: u32,
        w1: u32,
        address_limit: u64,
    ) -> Result<Self, WireError> {
        let addr_hi = (w1 & 0xFFFF) as u64;
        let address = (w0 as u64) | (addr_hi << 32);
        let size = (w1 >> 16) as u16;
        if let Err(err) = validate_buffer_address_range(address, size as u64, address_limit) {
            return Err(err);
        }
        Ok(Self { address, size })
    }

    /// Encodes a `BufferDescriptorC` into `[w0, w1]`.
    #[must_use]
    pub const fn encode(self) -> [u32; 2] {
        let w0 = (self.address & 0xFFFF_FFFF) as u32;
        let w1 = (((self.address >> 32) & 0xFFFF) as u32) | ((self.size as u32) << 16);
        [w0, w1]
    }
}

/// CMIF incoming data header (`16` bytes: `"SFCI"`, `version`, `cmd_id`, `token`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmifInHeader {
    /// Magic (`0x4943_4653` = `"SFCI"`).
    pub magic: u32,
    /// Protocol version (typically `0`).
    pub version: u32,
    /// Service command identifier.
    pub cmd_id: u32,
    /// Optional token / padding word.
    pub token: u32,
}

impl CmifInHeader {
    /// Decodes a 16-byte [`CmifInHeader`] from `bytes` and validates `magic == CMIF_IN_MAGIC`.
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < CMIF_HEADER_BYTES {
            return Err(WireError::TruncatedCmifHeader);
        }
        let magic = read_u32_le(bytes, 0)?;
        if magic != CMIF_IN_MAGIC {
            return Err(WireError::InvalidCmifMagic(magic));
        }
        Ok(Self {
            magic,
            version: read_u32_le(bytes, 4)?,
            cmd_id: read_u32_le(bytes, 8)?,
            token: read_u32_le(bytes, 12)?,
        })
    }

    /// Encodes this [`CmifInHeader`] into 16 little-endian bytes.
    #[must_use]
    pub fn encode(self) -> [u8; CMIF_HEADER_BYTES] {
        let mut out = [0u8; CMIF_HEADER_BYTES];
        write_u32_le_arr(&mut out, 0, self.magic);
        write_u32_le_arr(&mut out, 4, self.version);
        write_u32_le_arr(&mut out, 8, self.cmd_id);
        write_u32_le_arr(&mut out, 12, self.token);
        out
    }
}

/// CMIF outgoing data header (`16` bytes: `"SFCO"`, `version`, `result`, `token`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmifOutHeader {
    /// Magic (`0x4F43_4653` = `"SFCO"`).
    pub magic: u32,
    /// Protocol version (`0`).
    pub version: u32,
    /// Horizon OS result code.
    pub result: ResultCode,
    /// Reserved / token (`0`).
    pub token: u32,
}

impl CmifOutHeader {
    /// Constructs a standard `"SFCO"` outgoing header with `version = 0` and `token = 0`.
    #[must_use]
    pub const fn new(result: ResultCode) -> Self {
        Self {
            magic: CMIF_OUT_MAGIC,
            version: 0,
            result,
            token: 0,
        }
    }

    /// Encodes this [`CmifOutHeader`] into 16 little-endian bytes.
    #[must_use]
    pub fn encode(self) -> [u8; CMIF_HEADER_BYTES] {
        let mut out = [0u8; CMIF_HEADER_BYTES];
        write_u32_le_arr(&mut out, 0, self.magic);
        write_u32_le_arr(&mut out, 4, self.version);
        write_u32_le_arr(&mut out, 8, self.result.raw());
        write_u32_le_arr(&mut out, 12, self.token);
        out
    }
}

/// CMIF domain incoming command selector (`CmifDomainInHeader::command`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmifDomainCommand {
    /// Forward a CMIF request to `object_id` (`1`).
    SendMessage = 1,
    /// Close virtual domain object `object_id` (`2`).
    CloseVirtualHandle = 2,
}

/// CMIF domain incoming header (`16` bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmifDomainInHeader {
    /// Domain command (`SendMessage = 1`, `CloseVirtualHandle = 2`).
    pub command: CmifDomainCommand,
    /// Number of trailing input domain object IDs (`u32` each).
    pub input_object_count: u8,
    /// Byte size of the CMIF payload (`CmifInHeader` + raw input bytes).
    pub data_payload_size: u16,
    /// Target 1-based virtual domain object ID (must be `!= 0`).
    pub object_id: u32,
}

impl CmifDomainInHeader {
    /// Decodes a 16-byte [`CmifDomainInHeader`], validating `command` and `object_id != 0`.
    pub fn decode(bytes: &[u8]) -> Result<Self, WireError> {
        if bytes.len() < CMIF_DOMAIN_HEADER_BYTES {
            return Err(WireError::TruncatedCmifHeader);
        }
        let w0 = read_u32_le(bytes, 0)?;
        let w1 = read_u32_le(bytes, 4)?;
        let raw_cmd = (w0 & 0xFF) as u8;
        let command = match raw_cmd {
            1 => CmifDomainCommand::SendMessage,
            2 => CmifDomainCommand::CloseVirtualHandle,
            other => return Err(WireError::InvalidDomainCommand(other)),
        };
        if w1 == 0 {
            return Err(WireError::InvalidDomainObjectId);
        }
        Ok(Self {
            command,
            input_object_count: ((w0 >> 8) & 0xFF) as u8,
            data_payload_size: ((w0 >> 16) & 0xFFFF) as u16,
            object_id: w1,
        })
    }

    /// Encodes this [`CmifDomainInHeader`] into 16 little-endian bytes.
    #[must_use]
    pub fn encode(self) -> [u8; CMIF_DOMAIN_HEADER_BYTES] {
        let w0 = u32::from(self.command as u8)
            | (u32::from(self.input_object_count) << 8)
            | (u32::from(self.data_payload_size) << 16);
        let mut out = [0u8; CMIF_DOMAIN_HEADER_BYTES];
        write_u32_le_arr(&mut out, 0, w0);
        write_u32_le_arr(&mut out, 4, self.object_id);
        out
    }
}

/// CMIF domain outgoing header (`16` bytes: `num_out_objects`, 3 zero words).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CmifDomainOutHeader {
    /// Number of trailing output domain object IDs (`u32` each).
    pub num_out_objects: u32,
}

impl CmifDomainOutHeader {
    /// Encodes this [`CmifDomainOutHeader`] into 16 little-endian bytes.
    #[must_use]
    pub fn encode(self) -> [u8; CMIF_DOMAIN_HEADER_BYTES] {
        let mut out = [0u8; CMIF_DOMAIN_HEADER_BYTES];
        write_u32_le_arr(&mut out, 0, self.num_out_objects);
        out
    }
}

/// Output of [`preparse_descriptors`] (Step 1 outside `KernelLock`).
///
/// Explicitly separates `raw_section_unaligned_word` (used to locate trailing `C` descriptors)
/// from `raw_section_aligned_word` (16-byte aligned for CMIF, unaligned for TIPC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparsedDescriptors {
    /// Decoded 2-word [`CommandHeader`].
    pub header: CommandHeader,
    /// Optional [`HandleDescriptor`] (always `None` for bodyless `Close`/`TipcClose`).
    pub handle_descriptor: Option<HandleDescriptor>,
    /// `X` (pointer) input buffer descriptors.
    pub buffers_x: Vec<BufferDescriptorX>,
    /// `A` (send map-alias) input buffer descriptors.
    pub buffers_a: Vec<BufferDescriptorABW>,
    /// `B` (receive map-alias) output buffer descriptors.
    pub buffers_b: Vec<BufferDescriptorABW>,
    /// `C` (receive pointer) output buffer descriptors located at `buffer_c_offset_word`.
    pub buffers_c: Vec<BufferDescriptorC>,
    /// Word offset immediately after `W` descriptors (before any 16-byte CMIF alignment).
    pub raw_section_unaligned_word: usize,
    /// Word offset where the CMIF/TIPC payload begins (`(unaligned + 3) & !3` for CMIF; `unaligned` for TIPC).
    pub raw_section_aligned_word: usize,
    /// Word offset where trailing `C` descriptors begin (`raw_section_unaligned_word + data_words`).
    pub buffer_c_offset_word: usize,
}

/// Decoded payload framing of a complete IPC request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedPayload {
    /// Bodyless `Close (2)` or `TipcClose (15)`.
    Close {
        /// `true` for `TipcClose (15)`, `false` for CMIF `Close (2)`.
        is_tipc: bool,
    },
    /// Plain CMIF request (`Request`, `RequestWithContext`, `LegacyRequest`).
    CmifRequest {
        /// Decoded `"SFCI"` header.
        header: CmifInHeader,
        /// Raw input bytes following `CmifInHeader`.
        raw_in: Vec<u8>,
    },
    /// CMIF domain `SendMessage` request.
    DomainRequest {
        /// Target 1-based domain object ID.
        object_id: u32,
        /// Decoded `"SFCI"` header.
        header: CmifInHeader,
        /// Raw input bytes following `CmifInHeader` (`data_payload_size - 16` bytes).
        raw_in: Vec<u8>,
        /// Trailing input domain object IDs.
        domain_in_objects: Vec<u32>,
    },
    /// CMIF domain `CloseVirtualHandle` request (no `CmifInHeader`).
    DomainCloseVirtualHandle {
        /// Target 1-based domain object ID to close.
        object_id: u32,
    },
    /// CMIF control request (`Control = 5`, `ControlWithContext = 7`, `LegacyControl = 3`).
    Control {
        /// Decoded `"SFCI"` header (`cmd_id` in `0..=4`).
        header: CmifInHeader,
        /// Raw input bytes following `CmifInHeader`.
        raw_in: Vec<u8>,
    },
    /// TIPC request (`CommandType::Tipc(id)` — no `SFCI` header, no 16-byte alignment).
    Tipc {
        /// TIPC command ID (`raw_type - 16`).
        cmd_id: u32,
        /// Raw input bytes immediately following descriptors.
        raw_in: Vec<u8>,
    },
}

/// Complete parsed incoming IPC message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedIpcMessage {
    /// Preparsed headers, handle descriptor, buffer descriptors, and section cursors.
    pub descriptors: PreparsedDescriptors,
    /// Decoded CMIF / Domain / Control / TIPC / Close payload.
    pub payload: ParsedPayload,
}

/// Pre-parses command header, handle descriptor, and `X`/`A`/`B`/`C` buffer descriptors from a
/// 256-byte guest TLS IPC buffer.
///
/// Applies the bodyless fast-path for `Close (2)` and `TipcClose (15)` **before** 16-byte raw
/// section alignment so `[2, 0]` and `[15, 0]` succeed cleanly while malformed close frames fail
/// closed with [`WireError::MalformedCloseCommand`].
pub fn preparse_descriptors(
    buf: &[u8; IPC_BUFFER_SIZE],
    counters: &mut WireCounters,
) -> Result<PreparsedDescriptors, WireError> {
    preparse_descriptors_with_address_limit(buf, HOS_VA_LIMIT_39, counters)
}

/// Pre-parses command header, handle descriptor, and `X`/`A`/`B`/`C` buffer descriptors from a
/// 256-byte guest TLS IPC buffer, validating all buffer descriptor ranges against `address_limit`.
pub fn preparse_descriptors_with_address_limit(
    buf: &[u8; IPC_BUFFER_SIZE],
    address_limit: u64,
    counters: &mut WireCounters,
) -> Result<PreparsedDescriptors, WireError> {
    preparse_descriptors_slice(buf, address_limit, counters)
}

/// Pre-parses command header, handle descriptor, and `X`/`A`/`B`/`C` buffer descriptors from an
/// arbitrarily sized guest IPC buffer slice, validating descriptor ranges against `address_limit`.
pub fn preparse_descriptors_slice(
    buf: &[u8],
    address_limit: u64,
    counters: &mut WireCounters,
) -> Result<PreparsedDescriptors, WireError> {
    let w0 = read_u32_le(buf, 0)?;
    let w1 = read_u32_le(buf, 4)?;
    let header = match CommandHeader::decode(w0, w1) {
        Ok(h) => h,
        Err(e) => {
            counters.malformed_messages = counters.malformed_messages.saturating_add(1);
            return Err(e);
        }
    };

    if header.command_type == CommandType::Invalid {
        counters.malformed_messages = counters.malformed_messages.saturating_add(1);
        return Err(WireError::UnknownCommandType(0));
    }

    // Bodyless fast-path for Close (2) and TipcClose (15) BEFORE handle/buffer descriptors
    // and BEFORE 16-byte raw-section alignment.
    if header.command_type.is_close() {
        let is_clean_close = header.num_buf_x == 0
            && header.num_buf_a == 0
            && header.num_buf_b == 0
            && header.num_buf_w == 0
            && header.c_descriptor_flags == BufferCFlags::Disabled
            && !header.enable_handle_descriptor
            && header.data_words == 0;
        if !is_clean_close {
            counters.malformed_messages = counters.malformed_messages.saturating_add(1);
            return Err(WireError::MalformedCloseCommand);
        }
        return Ok(PreparsedDescriptors {
            header,
            handle_descriptor: None,
            buffers_x: Vec::new(),
            buffers_a: Vec::new(),
            buffers_b: Vec::new(),
            buffers_c: Vec::new(),
            raw_section_unaligned_word: 2,
            raw_section_aligned_word: 2,
            buffer_c_offset_word: 2,
        });
    }

    // Fail-closed rejections for unsupported Phase 1 features.
    if header.num_buf_w > 0 {
        counters.unsupported_w_descriptors = counters.unsupported_w_descriptors.saturating_add(1);
        return Err(WireError::UnsupportedDescriptorW);
    }
    let c_count = match header.c_descriptor_flags.descriptor_count() {
        Ok(n) => n,
        Err(WireError::UnsupportedInlineBufferC) => {
            counters.unsupported_inline_c_buffers =
                counters.unsupported_inline_c_buffers.saturating_add(1);
            return Err(WireError::UnsupportedInlineBufferC);
        }
        Err(e) => {
            counters.malformed_messages = counters.malformed_messages.saturating_add(1);
            return Err(e);
        }
    };

    match preparse_body(buf, header, c_count, address_limit) {
        Ok(desc) => Ok(desc),
        Err(e) => {
            counters.malformed_messages = counters.malformed_messages.saturating_add(1);
            Err(e)
        }
    }
}

fn preparse_body(
    buf: &[u8],
    header: CommandHeader,
    c_count: usize,
    address_limit: u64,
) -> Result<PreparsedDescriptors, WireError> {
    let max_words = buf.len() / 4;
    let mut word = 2usize;

    let handle_descriptor = if header.enable_handle_descriptor {
        let (hd, next_word) = parse_handle_descriptor(buf, word)?;
        word = next_word;
        Some(hd)
    } else {
        None
    };

    let (buffers_x, word) =
        parse_x_descriptors(buf, word, usize::from(header.num_buf_x), address_limit)?;
    let (buffers_a, word) =
        parse_abw_descriptors(buf, word, usize::from(header.num_buf_a), address_limit)?;
    let (buffers_b, word) =
        parse_abw_descriptors(buf, word, usize::from(header.num_buf_b), address_limit)?;

    let raw_section_unaligned_word = word;
    let buffer_c_offset_word = raw_section_unaligned_word
        .checked_add(usize::from(header.data_words))
        .ok_or(WireError::RawDataOutOfBounds)?;
    if buffer_c_offset_word > max_words {
        return Err(WireError::RawDataOutOfBounds);
    }

    let c_words = c_count
        .checked_mul(2)
        .ok_or(WireError::DescriptorOutOfBounds)?;
    let c_end_word = buffer_c_offset_word
        .checked_add(c_words)
        .ok_or(WireError::DescriptorOutOfBounds)?;
    if c_end_word > max_words {
        return Err(WireError::DescriptorOutOfBounds);
    }

    let raw_section_aligned_word = if header.command_type.is_tipc() {
        raw_section_unaligned_word
    } else {
        raw_section_unaligned_word
            .checked_add(3)
            .ok_or(WireError::RawDataOutOfBounds)?
            & !3
    };
    if raw_section_aligned_word > buffer_c_offset_word {
        return Err(WireError::RawDataOutOfBounds);
    }

    let mut buffers_c = Vec::with_capacity(c_count);
    let mut c_cursor = buffer_c_offset_word;
    for _ in 0..c_count {
        let cw0 = read_word(buf, c_cursor)?;
        let cw1 = read_word(
            buf,
            c_cursor
                .checked_add(1)
                .ok_or(WireError::DescriptorOutOfBounds)?,
        )?;
        buffers_c.push(BufferDescriptorC::decode_with_address_limit(
            cw0,
            cw1,
            address_limit,
        )?);
        c_cursor = c_cursor
            .checked_add(2)
            .ok_or(WireError::DescriptorOutOfBounds)?;
    }

    Ok(PreparsedDescriptors {
        header,
        handle_descriptor,
        buffers_x,
        buffers_a,
        buffers_b,
        buffers_c,
        raw_section_unaligned_word,
        raw_section_aligned_word,
        buffer_c_offset_word,
    })
}

fn parse_handle_descriptor(
    buf: &[u8],
    start_word: usize,
) -> Result<(HandleDescriptor, usize), WireError> {
    let hw = read_word(buf, start_word)?;
    let send_pid = (hw & 1) != 0;
    let num_copy = usize::from(((hw >> 1) & 0x0F) as u8);
    let num_move = usize::from(((hw >> 5) & 0x0F) as u8);

    let mut cursor = start_word
        .checked_add(1)
        .ok_or(WireError::DescriptorOutOfBounds)?;
    let pid = if send_pid {
        let lo = read_word(buf, cursor)?;
        let hi = read_word(
            buf,
            cursor
                .checked_add(1)
                .ok_or(WireError::DescriptorOutOfBounds)?,
        )?;
        cursor = cursor
            .checked_add(2)
            .ok_or(WireError::DescriptorOutOfBounds)?;
        Some(u64::from(lo) | (u64::from(hi) << 32))
    } else {
        None
    };

    let mut copy_handles = Vec::with_capacity(num_copy);
    for _ in 0..num_copy {
        copy_handles.push(read_word(buf, cursor)?);
        cursor = cursor
            .checked_add(1)
            .ok_or(WireError::DescriptorOutOfBounds)?;
    }

    let mut move_handles = Vec::with_capacity(num_move);
    for _ in 0..num_move {
        move_handles.push(read_word(buf, cursor)?);
        cursor = cursor
            .checked_add(1)
            .ok_or(WireError::DescriptorOutOfBounds)?;
    }

    Ok((
        HandleDescriptor {
            send_pid,
            pid,
            copy_handles,
            move_handles,
        },
        cursor,
    ))
}

fn parse_x_descriptors(
    buf: &[u8],
    start_word: usize,
    count: usize,
    address_limit: u64,
) -> Result<(Vec<BufferDescriptorX>, usize), WireError> {
    let mut out = Vec::with_capacity(count);
    let mut cursor = start_word;
    for _ in 0..count {
        let w0 = read_word(buf, cursor)?;
        let w1 = read_word(
            buf,
            cursor
                .checked_add(1)
                .ok_or(WireError::DescriptorOutOfBounds)?,
        )?;
        let desc = BufferDescriptorX::decode(w0, w1);
        validate_buffer_address_range(desc.address, u64::from(desc.size), address_limit)?;
        out.push(desc);
        cursor = cursor
            .checked_add(2)
            .ok_or(WireError::DescriptorOutOfBounds)?;
    }
    Ok((out, cursor))
}

fn parse_abw_descriptors(
    buf: &[u8],
    start_word: usize,
    count: usize,
    address_limit: u64,
) -> Result<(Vec<BufferDescriptorABW>, usize), WireError> {
    let mut out = Vec::with_capacity(count);
    let mut cursor = start_word;
    for _ in 0..count {
        let w0 = read_word(buf, cursor)?;
        let w1 = read_word(
            buf,
            cursor
                .checked_add(1)
                .ok_or(WireError::DescriptorOutOfBounds)?,
        )?;
        let w2 = read_word(
            buf,
            cursor
                .checked_add(2)
                .ok_or(WireError::DescriptorOutOfBounds)?,
        )?;
        let desc = BufferDescriptorABW::decode(w0, w1, w2);
        validate_buffer_address_range(desc.address, desc.size, address_limit)?;
        out.push(desc);
        cursor = cursor
            .checked_add(3)
            .ok_or(WireError::DescriptorOutOfBounds)?;
    }
    Ok((out, cursor))
}

/// Parses a complete incoming HIPC / CMIF / TIPC message from `buf` against [`HOS_VA_LIMIT_39`].
///
/// When `caller_pid_override` is `Some(pid)` and the request carries `send_pid == true`, the
/// kernel-supplied PID replaces any value written by the guest.
pub fn parse_request(
    buf: &[u8; IPC_BUFFER_SIZE],
    is_domain: bool,
    caller_pid_override: Option<u64>,
    counters: &mut WireCounters,
) -> Result<ParsedIpcMessage, WireError> {
    parse_request_with_address_limit(
        buf,
        is_domain,
        caller_pid_override,
        HOS_VA_LIMIT_39,
        counters,
    )
}

/// Parses a complete incoming HIPC / CMIF / TIPC message from `buf` against `address_limit`.
pub fn parse_request_with_address_limit(
    buf: &[u8; IPC_BUFFER_SIZE],
    is_domain: bool,
    caller_pid_override: Option<u64>,
    address_limit: u64,
    counters: &mut WireCounters,
) -> Result<ParsedIpcMessage, WireError> {
    parse_request_slice(buf, is_domain, caller_pid_override, address_limit, counters)
}

/// Parses a complete incoming HIPC / CMIF / TIPC message from an arbitrarily sized guest IPC
/// buffer slice against `address_limit`.
pub fn parse_request_slice(
    buf: &[u8],
    is_domain: bool,
    caller_pid_override: Option<u64>,
    address_limit: u64,
    counters: &mut WireCounters,
) -> Result<ParsedIpcMessage, WireError> {
    let mut descriptors = preparse_descriptors_slice(buf, address_limit, counters)?;
    if let Some(ref mut hd) = descriptors.handle_descriptor
        && hd.send_pid
        && let Some(real_pid) = caller_pid_override
    {
        hd.pid = Some(real_pid);
    }

    let payload = match parse_payload(buf, &descriptors, is_domain) {
        Ok(p) => p,
        Err(e) => {
            counters.malformed_messages = counters.malformed_messages.saturating_add(1);
            return Err(e);
        }
    };

    Ok(ParsedIpcMessage {
        descriptors,
        payload,
    })
}

fn parse_payload(
    buf: &[u8],
    descriptors: &PreparsedDescriptors,
    is_domain: bool,
) -> Result<ParsedPayload, WireError> {
    match descriptors.header.command_type {
        CommandType::Close => Ok(ParsedPayload::Close { is_tipc: false }),
        CommandType::TipcClose => Ok(ParsedPayload::Close { is_tipc: true }),
        CommandType::Tipc(cmd_id) => {
            let start = descriptors
                .raw_section_unaligned_word
                .checked_mul(4)
                .ok_or(WireError::RawDataOutOfBounds)?;
            let end = descriptors
                .buffer_c_offset_word
                .checked_mul(4)
                .ok_or(WireError::RawDataOutOfBounds)?;
            let raw = buf.get(start..end).ok_or(WireError::RawDataOutOfBounds)?;
            Ok(ParsedPayload::Tipc {
                cmd_id: u32::from(cmd_id),
                raw_in: raw.to_vec(),
            })
        }
        CommandType::LegacyControl | CommandType::Control | CommandType::ControlWithContext => {
            let (header, raw_in) = parse_plain_cmif_section(buf, descriptors)?;
            Ok(ParsedPayload::Control { header, raw_in })
        }
        CommandType::LegacyRequest | CommandType::Request | CommandType::RequestWithContext => {
            if is_domain {
                parse_domain_cmif_section(buf, descriptors)
            } else {
                let (header, raw_in) = parse_plain_cmif_section(buf, descriptors)?;
                Ok(ParsedPayload::CmifRequest { header, raw_in })
            }
        }
        CommandType::Invalid => Err(WireError::UnknownCommandType(0)),
    }
}

fn parse_plain_cmif_section(
    buf: &[u8],
    descriptors: &PreparsedDescriptors,
) -> Result<(CmifInHeader, Vec<u8>), WireError> {
    let start = descriptors
        .raw_section_aligned_word
        .checked_mul(4)
        .ok_or(WireError::RawDataOutOfBounds)?;
    let end = descriptors
        .buffer_c_offset_word
        .checked_mul(4)
        .ok_or(WireError::RawDataOutOfBounds)?;
    let section = buf.get(start..end).ok_or(WireError::RawDataOutOfBounds)?;
    let header = CmifInHeader::decode(section)?;
    let raw = section
        .get(CMIF_HEADER_BYTES..)
        .ok_or(WireError::TruncatedCmifHeader)?;
    Ok((header, raw.to_vec()))
}

fn parse_domain_cmif_section(
    buf: &[u8],
    descriptors: &PreparsedDescriptors,
) -> Result<ParsedPayload, WireError> {
    let start = descriptors
        .raw_section_aligned_word
        .checked_mul(4)
        .ok_or(WireError::RawDataOutOfBounds)?;
    let end = descriptors
        .buffer_c_offset_word
        .checked_mul(4)
        .ok_or(WireError::RawDataOutOfBounds)?;
    let section = buf.get(start..end).ok_or(WireError::RawDataOutOfBounds)?;
    let dom = CmifDomainInHeader::decode(section)?;

    match dom.command {
        CmifDomainCommand::CloseVirtualHandle => Ok(ParsedPayload::DomainCloseVirtualHandle {
            object_id: dom.object_id,
        }),
        CmifDomainCommand::SendMessage => {
            let payload_size = usize::from(dom.data_payload_size);
            if payload_size < CMIF_HEADER_BYTES {
                return Err(WireError::InvalidDomainPayloadSize);
            }
            let obj_count = usize::from(dom.input_object_count);
            let obj_bytes = obj_count
                .checked_mul(4)
                .ok_or(WireError::RawDataOutOfBounds)?;
            let payload_start = CMIF_DOMAIN_HEADER_BYTES;
            let payload_end = payload_start
                .checked_add(payload_size)
                .ok_or(WireError::RawDataOutOfBounds)?;
            let total_needed = payload_end
                .checked_add(obj_bytes)
                .ok_or(WireError::RawDataOutOfBounds)?;
            if total_needed > section.len() {
                return Err(WireError::RawDataOutOfBounds);
            }

            let cmif_slice = section
                .get(payload_start..payload_end)
                .ok_or(WireError::RawDataOutOfBounds)?;
            let header = CmifInHeader::decode(cmif_slice)?;
            let raw_in = cmif_slice
                .get(CMIF_HEADER_BYTES..)
                .ok_or(WireError::TruncatedCmifHeader)?
                .to_vec();

            let mut domain_in_objects = Vec::with_capacity(obj_count);
            let mut obj_off = payload_end;
            for _ in 0..obj_count {
                domain_in_objects.push(read_u32_le(section, obj_off)?);
                obj_off = obj_off
                    .checked_add(4)
                    .ok_or(WireError::RawDataOutOfBounds)?;
            }

            Ok(ParsedPayload::DomainRequest {
                object_id: dom.object_id,
                header,
                raw_in,
                domain_in_objects,
            })
        }
    }
}

/// Specification for building a CMIF (plain or domain) response frame.
#[derive(Debug, Clone, Copy)]
pub struct CmifResponseSpec<'a> {
    /// Horizon OS result code placed in `CmifOutHeader::result`.
    pub result: ResultCode,
    /// Raw output bytes placed after `CmifOutHeader`.
    pub raw_out: &'a [u8],
    /// Guest copy handles written to `HandleDescriptor`.
    pub copy_handles: &'a [u32],
    /// Guest move handles written to `HandleDescriptor`.
    pub move_handles: &'a [u32],
    /// Optional domain object IDs (`Some(ids)` emits `CmifDomainOutHeader` + trailing IDs).
    pub domain_out_objects: Option<&'a [u32]>,
}

/// Builds a 256-byte CMIF (plain or domain) response frame.
///
/// Includes the mandatory 4-word (16-byte) CMIF padding budget in `data_words`.
pub fn build_cmif_response(
    spec: &CmifResponseSpec<'_>,
) -> Result<[u8; IPC_BUFFER_SIZE], WireError> {
    let vec = build_cmif_response_with_max_bytes(spec, IPC_BUFFER_SIZE)?;
    let mut out = [0u8; IPC_BUFFER_SIZE];
    let copy_len = vec.len().min(IPC_BUFFER_SIZE);
    if let (Some(dst), Some(src)) = (out.get_mut(..copy_len), vec.get(..copy_len)) {
        dst.copy_from_slice(src);
    }
    Ok(out)
}

/// Builds a CMIF (plain or domain) response frame bounded by `max_bytes`.
///
/// Includes the mandatory 4-word (16-byte) CMIF padding budget in `data_words`.
pub fn build_cmif_response_with_max_bytes(
    spec: &CmifResponseSpec<'_>,
    max_bytes: usize,
) -> Result<Vec<u8>, WireError> {
    let max_words = max_bytes / 4;
    let has_handles = !spec.copy_handles.is_empty() || !spec.move_handles.is_empty();
    let mut header_buf = [0u8; IPC_BUFFER_SIZE];
    let mut word = 2usize;

    if has_handles {
        word = write_handle_descriptor(
            &mut header_buf,
            word,
            false,
            None,
            spec.copy_handles,
            spec.move_handles,
        )?;
    }

    let raw_unaligned_word = word;
    let raw_aligned_word = raw_unaligned_word
        .checked_add(3)
        .ok_or(WireError::ResponseTooLarge)?
        & !3;

    let domain_header_words = if spec.domain_out_objects.is_some() {
        4usize
    } else {
        0usize
    };
    let sfco_words = 4usize;
    let raw_out_words = spec.raw_out.len().div_ceil(4);
    let domain_obj_words = spec.domain_out_objects.map_or(0, <[u32]>::len);

    let data_words_usize = CMIF_PADDING_WORDS
        .checked_add(domain_header_words)
        .and_then(|v| v.checked_add(sfco_words))
        .and_then(|v| v.checked_add(raw_out_words))
        .and_then(|v| v.checked_add(domain_obj_words))
        .ok_or(WireError::ResponseTooLarge)?;

    let total_words = raw_unaligned_word
        .checked_add(data_words_usize)
        .ok_or(WireError::ResponseTooLarge)?;
    if total_words > max_words {
        return Err(WireError::ResponseTooLarge);
    }

    let out_words = total_words.max(IPC_BUFFER_WORDS.min(max_words));
    let out_bytes = out_words
        .checked_mul(4)
        .ok_or(WireError::ResponseTooLarge)?;
    let mut out = vec![0u8; out_bytes];
    if has_handles {
        let hdr_bytes = word.checked_mul(4).ok_or(WireError::ResponseTooLarge)?;
        if let (Some(dst), Some(src)) = (out.get_mut(..hdr_bytes), header_buf.get(..hdr_bytes)) {
            dst.copy_from_slice(src);
        } else {
            return Err(WireError::ResponseTooLarge);
        }
    }

    if data_words_usize > 0x03FF {
        return Err(WireError::ResponseTooLarge);
    }
    let data_words = u16::try_from(data_words_usize).map_err(|_| WireError::ResponseTooLarge)?;
    let cmd_hdr = CommandHeader {
        command_type: CommandType::Invalid,
        num_buf_x: 0,
        num_buf_a: 0,
        num_buf_b: 0,
        num_buf_w: 0,
        data_words,
        c_descriptor_flags: BufferCFlags::Disabled,
        enable_handle_descriptor: has_handles,
    }
    .encode();
    write_word(&mut out, 0, cmd_hdr[0])?;
    write_word(&mut out, 1, cmd_hdr[1])?;

    let mut cur_word = raw_aligned_word;
    if let Some(dom_objs) = spec.domain_out_objects {
        let num_out = u32::try_from(dom_objs.len()).map_err(|_| WireError::ResponseTooLarge)?;
        let dom_bytes = CmifDomainOutHeader {
            num_out_objects: num_out,
        }
        .encode();
        write_slice_at(
            &mut out,
            cur_word.checked_mul(4).ok_or(WireError::ResponseTooLarge)?,
            &dom_bytes,
        )?;
        cur_word = cur_word.checked_add(4).ok_or(WireError::ResponseTooLarge)?;
    }

    let sfco_bytes = CmifOutHeader::new(spec.result).encode();
    write_slice_at(
        &mut out,
        cur_word.checked_mul(4).ok_or(WireError::ResponseTooLarge)?,
        &sfco_bytes,
    )?;
    cur_word = cur_word.checked_add(4).ok_or(WireError::ResponseTooLarge)?;

    let raw_byte_off = cur_word.checked_mul(4).ok_or(WireError::ResponseTooLarge)?;
    write_slice_at(&mut out, raw_byte_off, spec.raw_out)?;
    cur_word = cur_word
        .checked_add(raw_out_words)
        .ok_or(WireError::ResponseTooLarge)?;

    if let Some(dom_objs) = spec.domain_out_objects {
        for &obj_id in dom_objs {
            write_word(&mut out, cur_word, obj_id)?;
            cur_word = cur_word.checked_add(1).ok_or(WireError::ResponseTooLarge)?;
        }
    }

    Ok(out)
}

/// Specification for building a TIPC response frame.
#[derive(Debug, Clone, Copy)]
pub struct TipcResponseSpec<'a> {
    /// Horizon OS result code placed at word 0 of the raw section.
    pub result: ResultCode,
    /// Raw output bytes placed immediately after the result code word.
    pub raw_out: &'a [u8],
    /// Guest copy handles written to `HandleDescriptor`.
    pub copy_handles: &'a [u32],
    /// Guest move handles written to `HandleDescriptor`.
    pub move_handles: &'a [u32],
}

/// Builds a 256-byte TIPC response frame (no 16-byte padding, no `SFCO`, `result` in word 0).
pub fn build_tipc_response(
    spec: &TipcResponseSpec<'_>,
) -> Result<[u8; IPC_BUFFER_SIZE], WireError> {
    let vec = build_tipc_response_with_max_bytes(spec, IPC_BUFFER_SIZE)?;
    let mut out = [0u8; IPC_BUFFER_SIZE];
    let copy_len = vec.len().min(IPC_BUFFER_SIZE);
    if let (Some(dst), Some(src)) = (out.get_mut(..copy_len), vec.get(..copy_len)) {
        dst.copy_from_slice(src);
    }
    Ok(out)
}

/// Builds a TIPC response frame bounded by `max_bytes` (no 16-byte padding, no `SFCO`, `result` in word 0).
pub fn build_tipc_response_with_max_bytes(
    spec: &TipcResponseSpec<'_>,
    max_bytes: usize,
) -> Result<Vec<u8>, WireError> {
    build_tipc_response_with_type_and_max_bytes(CommandType::Invalid, spec, max_bytes)
}

/// Builds a TIPC response frame echoing `command_type` in word 0 (`CommandType::Tipc(cmd_id)`).
pub fn build_tipc_response_with_type_and_max_bytes(
    command_type: CommandType,
    spec: &TipcResponseSpec<'_>,
    max_bytes: usize,
) -> Result<Vec<u8>, WireError> {
    let max_words = max_bytes / 4;
    let has_handles = !spec.copy_handles.is_empty() || !spec.move_handles.is_empty();
    let mut header_buf = [0u8; IPC_BUFFER_SIZE];
    let mut word = 2usize;

    if has_handles {
        word = write_handle_descriptor(
            &mut header_buf,
            word,
            false,
            None,
            spec.copy_handles,
            spec.move_handles,
        )?;
    }

    let raw_out_words = spec.raw_out.len().div_ceil(4);
    let data_words_usize = 1usize
        .checked_add(raw_out_words)
        .ok_or(WireError::ResponseTooLarge)?;
    let total_words = word
        .checked_add(data_words_usize)
        .ok_or(WireError::ResponseTooLarge)?;
    if total_words > max_words {
        return Err(WireError::ResponseTooLarge);
    }

    let out_words = total_words.max(IPC_BUFFER_WORDS.min(max_words));
    let out_bytes = out_words
        .checked_mul(4)
        .ok_or(WireError::ResponseTooLarge)?;
    let mut out = vec![0u8; out_bytes];
    if has_handles {
        let hdr_bytes = word.checked_mul(4).ok_or(WireError::ResponseTooLarge)?;
        if let (Some(dst), Some(src)) = (out.get_mut(..hdr_bytes), header_buf.get(..hdr_bytes)) {
            dst.copy_from_slice(src);
        } else {
            return Err(WireError::ResponseTooLarge);
        }
    }

    if data_words_usize > 0x03FF {
        return Err(WireError::ResponseTooLarge);
    }
    let data_words = u16::try_from(data_words_usize).map_err(|_| WireError::ResponseTooLarge)?;
    let cmd_hdr = CommandHeader {
        command_type,
        num_buf_x: 0,
        num_buf_a: 0,
        num_buf_b: 0,
        num_buf_w: 0,
        data_words,
        c_descriptor_flags: BufferCFlags::Disabled,
        enable_handle_descriptor: has_handles,
    }
    .encode();
    write_word(&mut out, 0, cmd_hdr[0])?;
    write_word(&mut out, 1, cmd_hdr[1])?;

    write_word(&mut out, word, spec.result.raw())?;
    let raw_byte_off = word
        .checked_add(1)
        .and_then(|w| w.checked_mul(4))
        .ok_or(WireError::ResponseTooLarge)?;
    write_slice_at(&mut out, raw_byte_off, spec.raw_out)?;

    Ok(out)
}

fn write_handle_descriptor(
    out: &mut [u8],
    start_word: usize,
    send_pid: bool,
    pid: Option<u64>,
    copy_handles: &[u32],
    move_handles: &[u32],
) -> Result<usize, WireError> {
    if copy_handles.len() > MAX_DESCRIPTOR_HANDLES || move_handles.len() > MAX_DESCRIPTOR_HANDLES {
        return Err(WireError::TooManyHandles);
    }
    let num_copy = u32::try_from(copy_handles.len()).map_err(|_| WireError::TooManyHandles)?;
    let num_move = u32::try_from(move_handles.len()).map_err(|_| WireError::TooManyHandles)?;
    let header_word = u32::from(send_pid) | (num_copy << 1) | (num_move << 5);

    let mut cur = start_word;
    write_word(out, cur, header_word)?;
    cur = cur.checked_add(1).ok_or(WireError::ResponseTooLarge)?;

    if send_pid {
        let p = pid.unwrap_or(0);
        write_word(out, cur, (p & 0xFFFF_FFFF) as u32)?;
        cur = cur.checked_add(1).ok_or(WireError::ResponseTooLarge)?;
        write_word(out, cur, ((p >> 32) & 0xFFFF_FFFF) as u32)?;
        cur = cur.checked_add(1).ok_or(WireError::ResponseTooLarge)?;
    }
    for &h in copy_handles {
        write_word(out, cur, h)?;
        cur = cur.checked_add(1).ok_or(WireError::ResponseTooLarge)?;
    }
    for &h in move_handles {
        write_word(out, cur, h)?;
        cur = cur.checked_add(1).ok_or(WireError::ResponseTooLarge)?;
    }
    Ok(cur)
}

fn read_word(buf: &[u8], word_idx: usize) -> Result<u32, WireError> {
    let byte_off = word_idx
        .checked_mul(4)
        .ok_or(WireError::DescriptorOutOfBounds)?;
    read_u32_le(buf, byte_off)
}

fn read_u32_le(slice: &[u8], byte_off: usize) -> Result<u32, WireError> {
    let end = byte_off
        .checked_add(4)
        .ok_or(WireError::DescriptorOutOfBounds)?;
    let bytes = slice
        .get(byte_off..end)
        .ok_or(WireError::DescriptorOutOfBounds)?;
    let arr: [u8; 4] = bytes
        .try_into()
        .map_err(|_| WireError::DescriptorOutOfBounds)?;
    Ok(u32::from_le_bytes(arr))
}

fn write_word(out: &mut [u8], word_idx: usize, val: u32) -> Result<(), WireError> {
    let byte_off = word_idx.checked_mul(4).ok_or(WireError::ResponseTooLarge)?;
    write_slice_at(out, byte_off, &val.to_le_bytes())
}

fn write_slice_at(out: &mut [u8], byte_off: usize, src: &[u8]) -> Result<(), WireError> {
    let end = byte_off
        .checked_add(src.len())
        .ok_or(WireError::ResponseTooLarge)?;
    let dst = out
        .get_mut(byte_off..end)
        .ok_or(WireError::ResponseTooLarge)?;
    dst.copy_from_slice(src);
    Ok(())
}

fn write_u32_le_arr<const N: usize>(out: &mut [u8; N], byte_off: usize, val: u32) {
    if let Some(dst) = out.get_mut(byte_off..byte_off.saturating_add(4)) {
        dst.copy_from_slice(&val.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::{
        BufferCFlags, BufferDescriptorABW, BufferDescriptorC, BufferDescriptorX, CMIF_IN_MAGIC,
        CMIF_OUT_MAGIC, CmifDomainCommand, CmifDomainInHeader, CmifInHeader, CmifResponseSpec,
        CommandHeader, CommandType, IPC_BUFFER_SIZE, ParsedPayload, TipcResponseSpec, WireCounters,
        WireError, build_cmif_response, build_tipc_response, parse_request, preparse_descriptors,
    };
    use crate::page_table::HOS_VA_LIMIT_39;
    use crate::result::ResultCode;

    fn write_words(buf: &mut [u8; IPC_BUFFER_SIZE], start_word: usize, words: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let off = start_word.saturating_add(i).saturating_mul(4);
            buf[off..off.saturating_add(4)].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn read_words(buf: &[u8; IPC_BUFFER_SIZE], start_word: usize, count: usize) -> Vec<u32> {
        (0..count)
            .map(|i| {
                let off = start_word.saturating_add(i).saturating_mul(4);
                u32::from_le_bytes(buf[off..off.saturating_add(4)].try_into().unwrap())
            })
            .collect()
    }

    #[test]
    fn close_and_tipc_close_fast_path_before_16b_alignment_and_reject_malformed() {
        let mut counters = WireCounters::default();

        // Exact [2, 0] CMIF Close
        let mut buf_close = [0u8; IPC_BUFFER_SIZE];
        write_words(&mut buf_close, 0, &[2, 0]);
        let parsed = parse_request(&buf_close, false, None, &mut counters).unwrap();
        assert_eq!(parsed.payload, ParsedPayload::Close { is_tipc: false });
        assert_eq!(parsed.descriptors.raw_section_unaligned_word, 2);
        assert_eq!(parsed.descriptors.buffer_c_offset_word, 2);

        // Exact [15, 0] TIPC Close
        let mut buf_tipc_close = [0u8; IPC_BUFFER_SIZE];
        write_words(&mut buf_tipc_close, 0, &[15, 0]);
        let parsed_tipc = parse_request(&buf_tipc_close, true, None, &mut counters).unwrap();
        assert_eq!(parsed_tipc.payload, ParsedPayload::Close { is_tipc: true });
        assert_eq!(counters.malformed_messages, 0);

        // Malformed Close with data_words > 0 or handle descriptor or X/A/B/W/C descriptor
        let malformed_cases: &[[u32; 2]] = &[
            [2, 1],             // data_words = 1
            [15, 1],            // data_words = 1 on TipcClose
            [2, 1 << 31],       // enable_handle_descriptor
            [2 | (1 << 16), 0], // num_buf_x = 1
            [2 | (1 << 20), 0], // num_buf_a = 1
            [2 | (1 << 24), 0], // num_buf_b = 1
            [2 | (1 << 28), 0], // num_buf_w = 1
            [2, 2 << 10],       // c_descriptor_flags = Single
        ];
        for &pair in malformed_cases {
            let mut b = [0u8; IPC_BUFFER_SIZE];
            write_words(&mut b, 0, &pair);
            let err = preparse_descriptors(&b, &mut counters).unwrap_err();
            assert_eq!(err, WireError::MalformedCloseCommand);
            assert_eq!(err.to_result_code(), ResultCode::HIPC_INVALID_MESSAGE);
        }
        assert_eq!(
            counters.malformed_messages,
            u64::try_from(malformed_cases.len()).unwrap()
        );
    }

    #[test]
    fn descriptors_reconstruct_39bit_addr_36bit_size_and_validate_c_limit() {
        // BufferDescriptorX: 39-bit addr (bits 32..36 = 0xA, bits 36..39 = 0x5 -> 0x5A_1234_5678)
        let x = BufferDescriptorX {
            counter: 0x0A15, // bits 0..6 = 0x15, bits 9..12 = 0x5
            address: 0x005A_1234_5678,
            size: 0x0301,
        };
        let x_enc = x.encode();
        let x_dec = BufferDescriptorX::decode(x_enc[0], x_enc[1]);
        assert_eq!(x_dec, x);

        // BufferDescriptorABW: 39-bit addr + 36-bit size (bits 32..36 = 0xB -> 0xB_8765_4321)
        let abw = BufferDescriptorABW {
            address: 0x007E_ABCD_EF00,
            size: 0x000B_8765_4321,
            flags: 3,
        };
        let abw_enc = abw.encode();
        let abw_dec = BufferDescriptorABW::decode(abw_enc[0], abw_enc[1], abw_enc[2]);
        assert_eq!(abw_dec, abw);

        // BufferDescriptorC valid 39-bit addr
        let c = BufferDescriptorC {
            address: HOS_VA_LIMIT_39 - 0x1000,
            size: 0x100,
        };
        let c_enc = c.encode();
        assert_eq!(BufferDescriptorC::decode(c_enc[0], c_enc[1]), Ok(c));

        // BufferDescriptorC at/above 39-bit limit rejected
        let bad_c = BufferDescriptorC {
            address: HOS_VA_LIMIT_39,
            size: 0x100,
        };
        let bad_enc = bad_c.encode();
        assert_eq!(
            BufferDescriptorC::decode(bad_enc[0], bad_enc[1]),
            Err(WireError::InvalidBufferAddress(HOS_VA_LIMIT_39))
        );
    }

    #[test]
    fn unaligned_vs_aligned_raw_section_places_c_descriptors_at_unaligned_offset() {
        // Test all mod 4 alignments {0, 1, 2, 3} for raw_section_unaligned_word.
        // Header = 2 words. Adding 1 handle descriptor header + N copy handles shifts unaligned word:
        // N=0 -> word 3 (mod 4 == 3), N=1 -> word 4 (mod 4 == 0),
        // N=2 -> word 5 (mod 4 == 1), N=3 -> word 6 (mod 4 == 2).
        for num_copy in 0u32..4 {
            let mut buf = [0u8; IPC_BUFFER_SIZE];
            let unaligned = 3usize + usize::try_from(num_copy).unwrap();
            let aligned = (unaligned + 3) & !3;
            let pre_pad = aligned - unaligned;
            // data_words = pre_pad + 4 (SFCI) + 1 (u32 payload)
            let data_words = u16::try_from(pre_pad + 5).unwrap();
            let c_offset = unaligned + usize::from(data_words);

            let hdr = CommandHeader {
                command_type: CommandType::Request,
                num_buf_x: 0,
                num_buf_a: 0,
                num_buf_b: 0,
                num_buf_w: 0,
                data_words,
                c_descriptor_flags: BufferCFlags::Multi(2), // flags = 4 -> 2 C descriptors
                enable_handle_descriptor: true,
            }
            .encode();
            write_words(&mut buf, 0, &hdr);
            // HandleDescriptor: send_pid = false, num_copy, num_move = 0
            write_words(&mut buf, 2, &[num_copy << 1]);
            for i in 0..usize::try_from(num_copy).unwrap() {
                write_words(&mut buf, 3 + i, &[0x100 + u32::try_from(i).unwrap()]);
            }

            // SFCI header at `aligned`
            let sfci = CmifInHeader {
                magic: CMIF_IN_MAGIC,
                version: 0,
                cmd_id: 77,
                token: 0,
            }
            .encode();
            buf[aligned * 4..aligned * 4 + 16].copy_from_slice(&sfci);
            write_words(&mut buf, aligned + 4, &[0xDEAD_BEEF]);

            // Two C descriptors at `c_offset` (= unaligned + data_words, NOT aligned + data_words)
            let c0 = BufferDescriptorC {
                address: 0x0800_1000,
                size: 0x100,
            };
            let c1 = BufferDescriptorC {
                address: 0x0800_2000,
                size: 0x200,
            };
            write_words(&mut buf, c_offset, &c0.encode());
            write_words(&mut buf, c_offset + 2, &c1.encode());

            let mut counters = WireCounters::default();
            let parsed = parse_request(&buf, false, None, &mut counters).unwrap();
            assert_eq!(parsed.descriptors.raw_section_unaligned_word, unaligned);
            assert_eq!(parsed.descriptors.raw_section_aligned_word, aligned);
            assert_eq!(parsed.descriptors.buffer_c_offset_word, c_offset);
            assert_eq!(parsed.descriptors.buffers_c, vec![c0, c1]);
            assert_eq!(
                parsed.payload,
                ParsedPayload::CmifRequest {
                    header: CmifInHeader {
                        magic: CMIF_IN_MAGIC,
                        version: 0,
                        cmd_id: 77,
                        token: 0,
                    },
                    raw_in: 0xDEAD_BEEFu32.to_le_bytes().to_vec(),
                }
            );
        }
    }

    #[test]
    fn fail_closed_counters_for_w_descriptors_and_inline_c_buffers() {
        let mut counters = WireCounters::default();

        // num_buf_w = 1
        let mut buf_w = [0u8; IPC_BUFFER_SIZE];
        let hdr_w = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 1,
            data_words: 8,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut buf_w, 0, &hdr_w);
        let err_w = preparse_descriptors(&buf_w, &mut counters).unwrap_err();
        assert_eq!(err_w, WireError::UnsupportedDescriptorW);
        assert_eq!(err_w.to_result_code(), ResultCode::HIPC_NOT_SUPPORTED);
        assert_eq!(counters.unsupported_w_descriptors, 1);

        // c_descriptor_flags = Inlined (1)
        let mut buf_c = [0u8; IPC_BUFFER_SIZE];
        let hdr_c = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 8,
            c_descriptor_flags: BufferCFlags::Inlined,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut buf_c, 0, &hdr_c);
        let err_c = preparse_descriptors(&buf_c, &mut counters).unwrap_err();
        assert_eq!(err_c, WireError::UnsupportedInlineBufferC);
        assert_eq!(err_c.to_result_code(), ResultCode::HIPC_NOT_SUPPORTED);
        assert_eq!(counters.unsupported_inline_c_buffers, 1);
    }

    #[test]
    fn domain_send_message_and_close_virtual_handle() {
        let mut counters = WireCounters::default();

        // Domain SendMessage with 1 input domain object and 4-byte raw_in
        let mut buf = [0u8; IPC_BUFFER_SIZE];
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 12,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut buf, 0, &hdr);
        let dom = CmifDomainInHeader {
            command: CmifDomainCommand::SendMessage,
            input_object_count: 1,
            data_payload_size: 20,
            object_id: 5,
        }
        .encode();
        buf[16..32].copy_from_slice(&dom);
        let sfci = CmifInHeader {
            magic: CMIF_IN_MAGIC,
            version: 0,
            cmd_id: 18,
            token: 0,
        }
        .encode();
        buf[32..48].copy_from_slice(&sfci);
        write_words(&mut buf, 12, &[0x1122_3344, 9]);

        let parsed = parse_request(&buf, true, None, &mut counters).unwrap();
        assert_eq!(
            parsed.payload,
            ParsedPayload::DomainRequest {
                object_id: 5,
                header: CmifInHeader {
                    magic: CMIF_IN_MAGIC,
                    version: 0,
                    cmd_id: 18,
                    token: 0,
                },
                raw_in: 0x1122_3344u32.to_le_bytes().to_vec(),
                domain_in_objects: vec![9],
            }
        );

        // Domain SendMessage with data_payload_size < 16 rejected
        let bad_dom = CmifDomainInHeader {
            command: CmifDomainCommand::SendMessage,
            input_object_count: 0,
            data_payload_size: 12,
            object_id: 5,
        }
        .encode();
        buf[16..32].copy_from_slice(&bad_dom);
        assert_eq!(
            parse_request(&buf, true, None, &mut counters).unwrap_err(),
            WireError::InvalidDomainPayloadSize
        );

        // Domain CloseVirtualHandle (no SFCI required)
        let close_dom = CmifDomainInHeader {
            command: CmifDomainCommand::CloseVirtualHandle,
            input_object_count: 0,
            data_payload_size: 0,
            object_id: 7,
        }
        .encode();
        buf[16..32].copy_from_slice(&close_dom);
        let parsed_close = parse_request(&buf, true, None, &mut counters).unwrap();
        assert_eq!(
            parsed_close.payload,
            ParsedPayload::DomainCloseVirtualHandle { object_id: 7 }
        );
    }

    #[test]
    fn control_bypasses_domain_header_and_xab_descriptors_parse_in_order() {
        let mut counters = WireCounters::default();

        // Control command on a domain session has NO domain header
        let mut ctrl_buf = [0u8; IPC_BUFFER_SIZE];
        let ctrl_hdr = CommandHeader {
            command_type: CommandType::Control,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 6,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut ctrl_buf, 0, &ctrl_hdr);
        let ctrl_sfci = CmifInHeader {
            magic: CMIF_IN_MAGIC,
            version: 0,
            cmd_id: 3,
            token: 0,
        }
        .encode();
        ctrl_buf[16..32].copy_from_slice(&ctrl_sfci);
        let parsed_ctrl = parse_request(&ctrl_buf, true, None, &mut counters).unwrap();
        assert_eq!(
            parsed_ctrl.payload,
            ParsedPayload::Control {
                header: CmifInHeader {
                    magic: CMIF_IN_MAGIC,
                    version: 0,
                    cmd_id: 3,
                    token: 0,
                },
                raw_in: Vec::new(),
            }
        );

        // Request carrying 1 X, 1 A, 1 B, 1 C descriptor in strict X -> A -> B -> raw -> C order
        let mut xab = [0u8; IPC_BUFFER_SIZE];
        let x_desc = BufferDescriptorX {
            counter: 0,
            address: 0x0800_1000,
            size: 0x301,
        };
        let a_desc = BufferDescriptorABW {
            address: 0x0800_2000,
            size: 0x4000,
            flags: 0,
        };
        let b_desc = BufferDescriptorABW {
            address: 0x0800_6000,
            size: 0x8000,
            flags: 1,
        };
        let c_desc = BufferDescriptorC {
            address: 0x0800_E000,
            size: 0x100,
        };
        // Words: 0..2 hdr, 2..4 X, 4..7 A, 7..10 B -> unaligned = 10, aligned = 12 (pre_pad = 2)
        // data_words = 2 + 4 (SFCI) = 6 -> c_offset = 16
        let req_hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 1,
            num_buf_a: 1,
            num_buf_b: 1,
            num_buf_w: 0,
            data_words: 6,
            c_descriptor_flags: BufferCFlags::Single,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut xab, 0, &req_hdr);
        write_words(&mut xab, 2, &x_desc.encode());
        write_words(&mut xab, 4, &a_desc.encode());
        write_words(&mut xab, 7, &b_desc.encode());
        let sfci = CmifInHeader {
            magic: CMIF_IN_MAGIC,
            version: 0,
            cmd_id: 0,
            token: 0,
        }
        .encode();
        xab[48..64].copy_from_slice(&sfci);
        write_words(&mut xab, 16, &c_desc.encode());

        let parsed_xab = parse_request(&xab, false, None, &mut counters).unwrap();
        assert_eq!(parsed_xab.descriptors.buffers_x, vec![x_desc]);
        assert_eq!(parsed_xab.descriptors.buffers_a, vec![a_desc]);
        assert_eq!(parsed_xab.descriptors.buffers_b, vec![b_desc]);
        assert_eq!(parsed_xab.descriptors.buffers_c, vec![c_desc]);
    }

    #[test]
    fn tipc_request_and_response_and_cmif_response_builders() {
        let mut counters = WireCounters::default();

        // TIPC cmd_id = 1 (raw type = 17) with send_pid (kernel overrides guest PID)
        let mut tipc_buf = [0u8; IPC_BUFFER_SIZE];
        let hdr = CommandHeader {
            command_type: CommandType::Tipc(1),
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 2, // 8-byte service name, NO 16-byte padding
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: true,
        }
        .encode();
        write_words(&mut tipc_buf, 0, &hdr);
        // HandleDescriptor: send_pid = true, 0 copy, 0 move (3 words: 2, 3, 4)
        write_words(&mut tipc_buf, 2, &[1, 0x9999_9999, 0x8888_8888]);
        // Raw TIPC payload starts immediately at word 5 (unaligned!)
        tipc_buf[20..28].copy_from_slice(b"fsp-srv\0");

        let parsed = parse_request(&tipc_buf, false, Some(42), &mut counters).unwrap();
        assert_eq!(parsed.descriptors.raw_section_unaligned_word, 5);
        assert_eq!(parsed.descriptors.raw_section_aligned_word, 5);
        assert_eq!(
            parsed.descriptors.handle_descriptor.as_ref().unwrap().pid,
            Some(42)
        );
        assert_eq!(
            parsed.payload,
            ParsedPayload::Tipc {
                cmd_id: 1,
                raw_in: b"fsp-srv\0".to_vec(),
            }
        );

        // Build TIPC response with 1 move handle
        let tipc_out = build_tipc_response(&TipcResponseSpec {
            result: ResultCode::SM_NOT_REGISTERED,
            raw_out: &[0xAA, 0xBB],
            copy_handles: &[],
            move_handles: &[0],
        })
        .unwrap();
        let out_hdr = CommandHeader::decode(
            read_words(&tipc_out, 0, 1)[0],
            read_words(&tipc_out, 1, 1)[0],
        )
        .unwrap();
        assert!(out_hdr.enable_handle_descriptor);
        assert_eq!(out_hdr.data_words, 2); // 1 result + 1 raw word
        // Word 2 = handle desc (1 move handle = 1 << 5 = 32), word 3 = handle 0, word 4 = result
        assert_eq!(
            read_words(&tipc_out, 2, 3),
            vec![1 << 5, 0, ResultCode::SM_NOT_REGISTERED.raw()]
        );
        assert_eq!(&tipc_out[20..22], &[0xAA, 0xBB]);

        // Build CMIF domain response with 1 copy handle and 2 domain out objects
        let cmif_out = build_cmif_response(&CmifResponseSpec {
            result: ResultCode::SUCCESS,
            raw_out: &0x1234_5678u32.to_le_bytes(),
            copy_handles: &[0x0001_0005],
            move_handles: &[],
            domain_out_objects: Some(&[10, 11]),
        })
        .unwrap();
        let cmif_hdr = CommandHeader::decode(
            read_words(&cmif_out, 0, 1)[0],
            read_words(&cmif_out, 1, 1)[0],
        )
        .unwrap();
        // data_words = 4 (padding) + 4 (DomainOut) + 4 (SFCO) + 1 (raw) + 2 (objs) = 15
        assert_eq!(cmif_hdr.data_words, 15);
        // Header (2) + HandleDesc (2: hdr + 1 copy) = word 4 (already 16-byte aligned!)
        assert_eq!(read_words(&cmif_out, 4, 4), vec![2, 0, 0, 0]); // DomainOutHeader
        assert_eq!(read_words(&cmif_out, 8, 4), vec![CMIF_OUT_MAGIC, 0, 0, 0]); // SFCO
        assert_eq!(read_words(&cmif_out, 12, 3), vec![0x1234_5678, 10, 11]);
    }

    #[test]
    fn malformed_and_oob_inputs_never_panic() {
        let mut counters = WireCounters::default();

        // Reserved CommandTypes 8..=14 and Invalid (0)
        for ty in 8u16..=14 {
            assert_eq!(
                CommandType::from_raw(ty),
                Err(WireError::UnknownCommandType(ty))
            );
        }
        let zero_buf = [0u8; IPC_BUFFER_SIZE];
        assert_eq!(
            preparse_descriptors(&zero_buf, &mut counters),
            Err(WireError::UnknownCommandType(0))
        );

        // data_words > 64 (65..=1023)
        for dw in [63u16, 65, 512, 1023] {
            let mut b = [0u8; IPC_BUFFER_SIZE];
            let hdr = CommandHeader {
                command_type: CommandType::Request,
                num_buf_x: 0,
                num_buf_a: 0,
                num_buf_b: 0,
                num_buf_w: 0,
                data_words: dw,
                c_descriptor_flags: BufferCFlags::Disabled,
                enable_handle_descriptor: false,
            }
            .encode();
            write_words(&mut b, 0, &hdr);
            assert_eq!(
                preparse_descriptors(&b, &mut counters),
                Err(WireError::RawDataOutOfBounds)
            );
        }

        // Corrupted SFCI magic
        let mut bad_magic = [0u8; IPC_BUFFER_SIZE];
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 6,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut bad_magic, 0, &hdr);
        write_words(&mut bad_magic, 4, &[0xBAD0_0000, 0, 0, 0]);
        assert_eq!(
            parse_request(&bad_magic, false, None, &mut counters),
            Err(WireError::InvalidCmifMagic(0xBAD0_0000))
        );

        // Too many handles in response builder
        let too_many = [1u32; 16];
        assert_eq!(
            build_cmif_response(&CmifResponseSpec {
                result: ResultCode::SUCCESS,
                raw_out: &[],
                copy_handles: &too_many,
                move_handles: &[],
                domain_out_objects: None,
            }),
            Err(WireError::TooManyHandles)
        );
    }

    #[test]
    fn command_type_variants_display_and_domain_header_boundaries() {
        // All CommandType::from_raw / to_raw / is_control / is_tipc / is_close cases
        let cases: &[(u16, CommandType, bool, bool, bool)] = &[
            (0, CommandType::Invalid, false, false, false),
            (1, CommandType::LegacyRequest, false, false, false),
            (2, CommandType::Close, false, true, false),
            (3, CommandType::LegacyControl, true, false, false),
            (4, CommandType::Request, false, false, false),
            (5, CommandType::Control, true, false, false),
            (6, CommandType::RequestWithContext, false, false, false),
            (7, CommandType::ControlWithContext, true, false, false),
            (15, CommandType::TipcClose, false, true, true),
            (16, CommandType::Tipc(0), false, false, true),
            (25, CommandType::Tipc(9), false, false, true),
        ];
        for &(raw, ty, is_ctrl, is_close, is_tipc) in cases {
            assert_eq!(CommandType::from_raw(raw), Ok(ty));
            assert_eq!(ty.to_raw(), raw);
            assert_eq!(ty.is_control(), is_ctrl);
            assert_eq!(ty.is_close(), is_close);
            assert_eq!(ty.is_tipc(), is_tipc);
        }

        // WireError Display formatting is non-empty and informative
        let errs = [
            WireError::UnknownCommandType(9),
            WireError::MalformedCloseCommand,
            WireError::UnsupportedDescriptorW,
            WireError::UnsupportedInlineBufferC,
            WireError::DescriptorOutOfBounds,
            WireError::RawDataOutOfBounds,
            WireError::InvalidBufferAddress(HOS_VA_LIMIT_39),
            WireError::InvalidCmifMagic(0x1234),
            WireError::TruncatedCmifHeader,
            WireError::InvalidDomainCommand(99),
            WireError::InvalidDomainObjectId,
            WireError::InvalidDomainPayloadSize,
            WireError::ResponseTooLarge,
            WireError::TooManyHandles,
        ];
        for e in errs {
            assert_ne!(e.to_string(), "");
        }

        // CmifDomainInHeader::decode exact 16 B accepted, 15 B rejected
        let valid_dom = CmifDomainInHeader {
            command: CmifDomainCommand::SendMessage,
            input_object_count: 0,
            data_payload_size: 16,
            object_id: 1,
        }
        .encode();
        assert!(CmifDomainInHeader::decode(&valid_dom).is_ok());
        assert_eq!(
            CmifDomainInHeader::decode(&valid_dom[..15]),
            Err(WireError::TruncatedCmifHeader)
        );
    }

    #[test]
    fn preparse_body_handle_descriptor_and_domain_exact_boundaries() {
        let mut counters = WireCounters::default();

        // Exact buffer_c_offset_word == 64 accepted; 65 rejected
        let mut b64 = [0u8; IPC_BUFFER_SIZE];
        let hdr_62 = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 62, // 2 + 62 == 64
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut b64, 0, &hdr_62);
        let p64 = preparse_descriptors(&b64, &mut counters).unwrap();
        assert_eq!(p64.buffer_c_offset_word, 64);

        // Exact c_end_word == 64 (buffer_c_offset_word = 62, 1 C desc) accepted; 65 rejected
        let mut c64 = [0u8; IPC_BUFFER_SIZE];
        let hdr_c_ok = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 60, // 2 + 60 = 62, + 2 C words = 64
            c_descriptor_flags: BufferCFlags::Single,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut c64, 0, &hdr_c_ok);
        assert_eq!(
            preparse_descriptors(&c64, &mut counters)
                .unwrap()
                .buffers_c
                .len(),
            1
        );

        let hdr_c_oob = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 61, // 2 + 61 = 63, + 2 C words = 65 > 64
            c_descriptor_flags: BufferCFlags::Single,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut c64, 0, &hdr_c_oob);
        assert_eq!(
            preparse_descriptors(&c64, &mut counters),
            Err(WireError::DescriptorOutOfBounds)
        );

        // raw_section_aligned_word == buffer_c_offset_word (2 + 2 == 4) accepted; 2 + 1 < 4 rejected
        let mut align_buf = [0u8; IPC_BUFFER_SIZE];
        let hdr_align_ok = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 2,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut align_buf, 0, &hdr_align_ok);
        assert_eq!(
            preparse_descriptors(&align_buf, &mut counters)
                .unwrap()
                .raw_section_aligned_word,
            4
        );

        let hdr_align_bad = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 1,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut align_buf, 0, &hdr_align_bad);
        assert_eq!(
            preparse_descriptors(&align_buf, &mut counters),
            Err(WireError::RawDataOutOfBounds)
        );
    }

    #[test]
    fn handle_descriptor_round_trip_with_64bit_pid_copy_and_move_handles() {
        let mut counters = WireCounters::default();
        let mut hbuf = [0u8; IPC_BUFFER_SIZE];
        let pid_val: u64 = 0x1122_3344_5566_7788;
        let next_w = super::write_handle_descriptor(
            &mut hbuf,
            2,
            true,
            Some(pid_val),
            &[0xA1, 0xA2],
            &[0xB1, 0xB2, 0xB3],
        )
        .unwrap();
        assert_eq!(next_w, 10);
        let h_hdr = CommandHeader {
            command_type: CommandType::Tipc(0),
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 0,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: true,
        }
        .encode();
        write_words(&mut hbuf, 0, &h_hdr);
        let parsed_h = parse_request(&hbuf, false, None, &mut counters).unwrap();
        let hd = parsed_h.descriptors.handle_descriptor.unwrap();
        assert!(hd.send_pid);
        assert_eq!(hd.pid, Some(pid_val));
        assert_eq!(hd.copy_handles, vec![0xA1, 0xA2]);
        assert_eq!(hd.move_handles, vec![0xB1, 0xB2, 0xB3]);

        assert_eq!(
            super::write_handle_descriptor(&mut hbuf, 2, false, None, &[], &[1; 16]),
            Err(WireError::TooManyHandles)
        );
        // Exact boundary: 15 copy handles and 15 move handles both succeed.
        assert_eq!(
            super::write_handle_descriptor(&mut hbuf, 2, false, None, &[0x11; 15], &[]),
            Ok(18)
        );
        assert_eq!(
            super::write_handle_descriptor(&mut hbuf, 2, false, None, &[], &[0x22; 15]),
            Ok(18)
        );
    }

    #[test]
    fn domain_exact_payload_16_and_response_builder_exact_fit_and_overflow() {
        let mut counters = WireCounters::default();

        // Domain SendMessage with exact data_payload_size == 16 and exact section fit
        let mut dbuf = [0u8; IPC_BUFFER_SIZE];
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 10, // 2 pad + 4 dom + 4 SFCI = 10 -> section.len() == 32
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut dbuf, 0, &hdr);
        let dom = CmifDomainInHeader {
            command: CmifDomainCommand::SendMessage,
            input_object_count: 0,
            data_payload_size: 16,
            object_id: 2,
        }
        .encode();
        dbuf[16..32].copy_from_slice(&dom);
        let sfci = CmifInHeader {
            magic: CMIF_IN_MAGIC,
            version: 0,
            cmd_id: 5,
            token: 0,
        }
        .encode();
        dbuf[32..48].copy_from_slice(&sfci);
        let ok_dom = parse_request(&dbuf, true, None, &mut counters).unwrap();
        assert!(matches!(
            ok_dom.payload,
            ParsedPayload::DomainRequest {
                object_id: 2,
                ref raw_in,
                ..
            } if raw_in.is_empty()
        ));

        // Domain SendMessage overflowing section by 1 byte -> RawDataOutOfBounds
        let dom_oob = CmifDomainInHeader {
            command: CmifDomainCommand::SendMessage,
            input_object_count: 0,
            data_payload_size: 17, // 16 + 17 = 33 > 32
            object_id: 2,
        }
        .encode();
        dbuf[16..32].copy_from_slice(&dom_oob);
        assert_eq!(
            parse_request(&dbuf, true, None, &mut counters),
            Err(WireError::RawDataOutOfBounds)
        );

        // Domain SendMessage with trailing post-alignment padding (section.len() > total_needed) accepted.
        let hdr_extra = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 0,
            num_buf_a: 0,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 12, // 2 pre-pad + 4 dom + 4 SFCI + 2 post-pad -> section.len() = 40 > 32
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        write_words(&mut dbuf, 0, &hdr_extra);
        dbuf[16..32].copy_from_slice(&dom);
        assert!(parse_request(&dbuf, true, None, &mut counters).is_ok());
    }

    #[test]
    fn response_builders_cover_no_handles_single_handle_exact_fit_and_overflow() {
        // build_cmif_response: no handles, only move handles, exact 64-word fit (216 B), overflow (217 B)
        let cmif_no_h = build_cmif_response(&CmifResponseSpec {
            result: ResultCode::SUCCESS,
            raw_out: &[0x55; 216], // 2 hdr + (4 pad + 4 SFCO + 54 raw) = 64 words
            copy_handles: &[],
            move_handles: &[],
            domain_out_objects: None,
        })
        .unwrap();
        let no_h_hdr = CommandHeader::decode(
            read_words(&cmif_no_h, 0, 1)[0],
            read_words(&cmif_no_h, 1, 1)[0],
        )
        .unwrap();
        assert!(!no_h_hdr.enable_handle_descriptor);
        assert_eq!(no_h_hdr.data_words, 62);

        assert_eq!(
            build_cmif_response(&CmifResponseSpec {
                result: ResultCode::SUCCESS,
                raw_out: &[0x55; 217],
                copy_handles: &[],
                move_handles: &[],
                domain_out_objects: None,
            }),
            Err(WireError::ResponseTooLarge)
        );

        let cmif_move = build_cmif_response(&CmifResponseSpec {
            result: ResultCode::SUCCESS,
            raw_out: &[],
            copy_handles: &[],
            move_handles: &[0x77],
            domain_out_objects: None,
        })
        .unwrap();
        assert_eq!(read_words(&cmif_move, 2, 2), vec![1 << 5, 0x77]);

        // build_tipc_response: no handles, copy handles, exact 64-word fit (244 B), overflow (245 B)
        let tipc_no_h = build_tipc_response(&TipcResponseSpec {
            result: ResultCode::SUCCESS,
            raw_out: &[0xAA; 244], // 2 hdr + 1 res + 61 raw = 64 words
            copy_handles: &[],
            move_handles: &[],
        })
        .unwrap();
        let t_hdr = CommandHeader::decode(
            read_words(&tipc_no_h, 0, 1)[0],
            read_words(&tipc_no_h, 1, 1)[0],
        )
        .unwrap();
        assert!(!t_hdr.enable_handle_descriptor);
        assert_eq!(t_hdr.data_words, 62);

        assert_eq!(
            build_tipc_response(&TipcResponseSpec {
                result: ResultCode::SUCCESS,
                raw_out: &[0xAA; 245],
                copy_handles: &[],
                move_handles: &[],
            }),
            Err(WireError::ResponseTooLarge)
        );

        let tipc_copy = build_tipc_response(&TipcResponseSpec {
            result: ResultCode::SUCCESS,
            raw_out: &[],
            copy_handles: &[0x88],
            move_handles: &[],
        })
        .unwrap();
        assert_eq!(read_words(&tipc_copy, 2, 2), vec![1 << 1, 0x88]);
    }

    #[test]
    fn buffer_address_limit_32bit_validates_base_end_and_overflow() {
        use super::{preparse_descriptors_with_address_limit, validate_buffer_address_range};
        use crate::page_table::HOS_VA_LIMIT_32;

        // Exact fit at 32-bit boundary: 0xFFFF_FFF0 + 16 == 4 GiB -> Ok.
        assert_eq!(
            validate_buffer_address_range(0xFFFF_FFF0, 16, HOS_VA_LIMIT_32),
            Ok(())
        );
        // Crossing 32-bit boundary: 0xFFFF_FFF0 + 32 > 4 GiB -> InvalidBufferAddress.
        assert_eq!(
            validate_buffer_address_range(0xFFFF_FFF0, 32, HOS_VA_LIMIT_32),
            Err(WireError::InvalidBufferAddress(0xFFFF_FFF0))
        );
        // Base at limit or u64 overflow -> InvalidBufferAddress.
        assert_eq!(
            validate_buffer_address_range(HOS_VA_LIMIT_32, 0, HOS_VA_LIMIT_32),
            Err(WireError::InvalidBufferAddress(HOS_VA_LIMIT_32))
        );
        assert_eq!(
            validate_buffer_address_range(u64::MAX - 8, 16, u64::MAX),
            Err(WireError::InvalidBufferAddress(u64::MAX - 8))
        );

        // BufferDescriptorC respects address_limit (pass at +16, fail at +32).
        let ok_c = BufferDescriptorC {
            address: 0xFFFF_FFF0,
            size: 16,
        }
        .encode();
        assert!(
            BufferDescriptorC::decode_with_address_limit(ok_c[0], ok_c[1], HOS_VA_LIMIT_32).is_ok()
        );
        let bad_c = BufferDescriptorC {
            address: 0xFFFF_FFF0,
            size: 32,
        }
        .encode();
        assert_eq!(
            BufferDescriptorC::decode_with_address_limit(bad_c[0], bad_c[1], HOS_VA_LIMIT_32),
            Err(WireError::InvalidBufferAddress(0xFFFF_FFF0))
        );

        // Full HIPC frame with X and A descriptors crossing HOS_VA_LIMIT_32 fails closed.
        let mut frame = [0u8; IPC_BUFFER_SIZE];
        let hdr = CommandHeader {
            command_type: CommandType::Request,
            num_buf_x: 1,
            num_buf_a: 1,
            num_buf_b: 0,
            num_buf_w: 0,
            data_words: 8,
            c_descriptor_flags: BufferCFlags::Disabled,
            enable_handle_descriptor: false,
        }
        .encode();
        let x_ok = BufferDescriptorX {
            counter: 0,
            address: 0xFFFF_FFF0,
            size: 16,
        }
        .encode();
        let a_bad = BufferDescriptorABW {
            address: 0xFFFF_FFF0,
            size: 32,
            flags: 0,
        }
        .encode();
        let words = [
            hdr[0], hdr[1], x_ok[0], x_ok[1], a_bad[0], a_bad[1], a_bad[2],
        ];
        for (idx, w) in words.into_iter().enumerate() {
            frame[idx * 4..idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let mut counters = WireCounters::default();
        assert_eq!(
            preparse_descriptors_with_address_limit(&frame, HOS_VA_LIMIT_32, &mut counters),
            Err(WireError::InvalidBufferAddress(0xFFFF_FFF0))
        );
        // Same frame fits under 39-bit limit!
        assert!(
            preparse_descriptors_with_address_limit(&frame, HOS_VA_LIMIT_39, &mut counters).is_ok()
        );
    }
}
