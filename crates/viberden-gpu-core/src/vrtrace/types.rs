//! `.vrtrace` v1 constants, domain data structures, limits, and typed errors.

use std::error::Error;
use std::fmt;

use viberden_types::{
    AddressSpaceHandle, ByteLen, ChannelHandle, DepTicket, DeviceAddr, FrameId, GpuVAddr,
    GuestPAddr, Platform, TitleId, WorkSeq,
};

/// 8-byte file magic prefix identifying `.vrtrace` v1 captures.
pub const VRTRACE_MAGIC: [u8; 8] = *b"VRTRACE1";
/// Binary format version for `.vrtrace` v1.
pub const VRTRACE_FORMAT_VERSION: u32 = 1;
/// Default uncompressed chunk size emitted by `Lz4Chunks` encoding (256 KiB).
pub const DEFAULT_LZ4_CHUNK_BYTES: u32 = 256 * 1024;
/// Highest valid Host1x/Maxwell/Ampere channel subchannel index (`0..=7`).
pub const MAX_SUBCHANNEL: u8 = 7;
/// Minimum virtual address space width in bits (aligned with `viberden-memory-model`).
pub const MIN_TRACE_ADDRESS_BITS: u32 = 13;
/// Maximum virtual address space width in bits (aligned with `viberden-memory-model`).
pub const MAX_TRACE_ADDRESS_BITS: u32 = 48;

/// 128-bit `XXH3-128` digest stored in canonical big-endian byte order.
#[repr(transparent)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Xxh3Hash128([u8; 16]);

impl Xxh3Hash128 {
    /// Wraps raw canonical big-endian digest bytes.
    #[must_use]
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }

    /// Returns the raw canonical big-endian digest bytes.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }

    /// Computes the `XXH3-128` digest of `bytes`.
    #[must_use]
    pub fn of(bytes: &[u8]) -> Self {
        Self(xxhash_rust::xxh3::xxh3_128(bytes).to_be_bytes())
    }
}

impl fmt::Display for Xxh3Hash128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", u128::from_be_bytes(self.0))
    }
}

/// Payload compression codec recorded in the `.vrtrace` header.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VrTraceCodec {
    Uncompressed = 0,
    Lz4Chunks = 1,
}

/// Virtual address-space domain recorded in a trace.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AddressSpaceKind {
    Gmmu = 0,
    Smmu = 1,
}

/// Uncompressed pixel format of a presented framebuffer layer.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Rgba8Unorm = 0,
    Bgra8Unorm = 1,
    Rgba8Srgb = 2,
    Rgb565Unorm = 3,
    A2B10G10R10Unorm = 4,
    Rgba16Float = 5,
}

impl PixelFormat {
    /// Bytes per pixel for this framebuffer format.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> u32 {
        match self {
            Self::Rgb565Unorm => 2,
            Self::Rgba8Unorm | Self::Bgra8Unorm | Self::Rgba8Srgb | Self::A2B10G10R10Unorm => 4,
            Self::Rgba16Float => 8,
        }
    }
}

/// Display composition flip/rotation transform applied to a `PresentLayer`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PresentTransform {
    Identity = 0,
    FlipH = 1,
    FlipV = 2,
    Rotate90 = 3,
    Rotate180 = 4,
    Rotate270 = 5,
    FlipHRotate90 = 6,
    FlipVRotate90 = 7,
}

/// Memory tiling layout of a presented surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceMemoryLayout {
    Linear {
        stride_bytes: u32,
    },
    TegraBlockLinear {
        block_height_log2: u8,
        block_depth_log2: u8,
    },
}

/// Guest physical or `Gmmu` virtual memory backing of a presented surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SurfaceBacking {
    GuestPhysical {
        paddr: GuestPAddr,
    },
    GpuVirtual {
        address_space: AddressSpaceHandle,
        gpu_va: GpuVAddr,
    },
}

/// Source crop rectangle within a presented layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfaceRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// One GPU engine register value captured in an `EngineState` snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RegWrite {
    pub offset: u16,
    pub value: u32,
}

/// One GPU macro entry-point mapping into `EngineState::macro_ram`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MacroPosition {
    pub index: u16,
    pub start_word: u32,
}

/// One Host1x syncpoint counter captured at snapshot time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SyncpointState {
    pub id: u32,
    pub value: u64,
}

/// Initial engine state snapshot for one `(channel, subchannel)` pair.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineState {
    pub channel: ChannelHandle,
    pub subchannel: u8,
    pub engine_class: u32,
    pub qmd_addr: Option<GpuVAddr>,
    pub regs: Vec<RegWrite>,
    pub macro_ram: Vec<u32>,
    pub macro_positions: Vec<MacroPosition>,
}

/// One framebuffer layer composited back-to-front in a `Present` record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PresentLayer {
    pub backing: SurfaceBacking,
    pub layout: SurfaceMemoryLayout,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub crop: SurfaceRect,
    pub transform: PresentTransform,
}

/// Trace header metadata validated before recording or serialization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VrTraceMetadata {
    pub platform: Platform,
    pub title_id: TitleId,
    pub trace_revision: u32,
    pub producer_build: String,
    pub memory_layout: String,
    pub effective_policies: String,
    pub surface_width: u32,
    pub surface_height: u32,
}

impl VrTraceMetadata {
    /// Validates every metadata field against the `.vrtrace` v1 contract.
    pub fn validate(&self) -> Result<(), VrTraceError> {
        let bad_build = self.producer_build.is_empty()
            || self.producer_build.len() > 256
            || self.producer_build.chars().any(char::is_control);
        let bad_layout = !matches!(
            self.memory_layout.as_str(),
            "auto" | "4gb" | "6gb" | "8gb" | "12gb"
        );
        let bad_policies = self.effective_policies.len() > 4096
            || self.effective_policies.chars().any(char::is_control)
            || (!self.effective_policies.is_empty()
                && !self.effective_policies.split(',').all(is_valid_policy_pair));
        let checks = [
            ("trace_revision", "must be >= 1", self.trace_revision == 0),
            (
                "producer_build",
                "must be 1..=256 bytes, no controls",
                bad_build,
            ),
            ("memory_layout", "must be auto|4gb|6gb|8gb|12gb", bad_layout),
            (
                "effective_policies",
                "invalid single-line name=mode list",
                bad_policies,
            ),
            ("surface_width", "must be > 0", self.surface_width == 0),
            ("surface_height", "must be > 0", self.surface_height == 0),
        ];
        for (field, reason, failed) in checks {
            if failed {
                return Err(VrTraceError::InvalidMetadata(field, reason));
            }
        }
        Ok(())
    }
}

fn is_valid_policy_pair(entry: &str) -> bool {
    entry.split_once('=').is_some_and(|(k, v)| {
        !k.is_empty()
            && !v.is_empty()
            && !k.chars().any(char::is_whitespace)
            && !v.chars().any(char::is_whitespace)
            && !v.contains('=')
    })
}

/// Fail-closed resource and OOM/DoS caps for `.vrtrace` validation and decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VrTraceLimits {
    pub max_metadata_bytes: u32,
    pub max_uncompressed_bytes: u64,
    pub max_lz4_chunk_bytes: u32,
    pub max_records: usize,
    pub max_record_payload_bytes: u32,
    pub max_memory_blobs: usize,
    pub max_blob_bytes: u32,
    pub max_engine_regs: usize,
    pub max_macro_ram_words: usize,
    pub max_macro_positions: usize,
    pub max_syncpoints: usize,
    pub max_gpfifo_entries: usize,
    pub max_inline_words: usize,
    pub max_present_layers: usize,
    pub max_present_fences: usize,
    pub max_materialize_bytes: usize,
}

impl Default for VrTraceLimits {
    fn default() -> Self {
        Self {
            max_metadata_bytes: 64 * 1024,
            max_uncompressed_bytes: 64 * 1024 * 1024,
            max_lz4_chunk_bytes: 1024 * 1024,
            max_records: 1_000_000,
            max_record_payload_bytes: 16 * 1024 * 1024,
            max_memory_blobs: 262_144,
            max_blob_bytes: 4 * 1024 * 1024,
            max_engine_regs: 16_384,
            max_macro_ram_words: 65_536,
            max_macro_positions: 256,
            max_syncpoints: 1_024,
            max_gpfifo_entries: 65_536,
            max_inline_words: 65_536,
            max_present_layers: 16,
            max_present_fences: 64,
            max_materialize_bytes: 16 * 1024 * 1024,
        }
    }
}

impl VrTraceLimits {
    /// Rejects any zero limit field.
    pub fn validate(&self) -> Result<(), VrTraceError> {
        let l = self;
        let checks = [
            ("max_metadata_bytes", l.max_metadata_bytes == 0),
            ("max_uncompressed_bytes", l.max_uncompressed_bytes == 0),
            ("max_lz4_chunk_bytes", l.max_lz4_chunk_bytes == 0),
            ("max_records", l.max_records == 0),
            ("max_record_payload_bytes", l.max_record_payload_bytes == 0),
            ("max_memory_blobs", l.max_memory_blobs == 0),
            ("max_blob_bytes", l.max_blob_bytes == 0),
            ("max_engine_regs", l.max_engine_regs == 0),
            ("max_macro_ram_words", l.max_macro_ram_words == 0),
            ("max_macro_positions", l.max_macro_positions == 0),
            ("max_syncpoints", l.max_syncpoints == 0),
            ("max_gpfifo_entries", l.max_gpfifo_entries == 0),
            ("max_inline_words", l.max_inline_words == 0),
            ("max_present_layers", l.max_present_layers == 0),
            ("max_present_fences", l.max_present_fences == 0),
            ("max_materialize_bytes", l.max_materialize_bytes == 0),
        ];
        for (field, is_zero) in checks {
            if is_zero {
                return Err(VrTraceError::ZeroLimit(field));
            }
        }
        Ok(())
    }
}

/// Ordered snapshot and stream records captured in `.vrtrace` v1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VrTraceRecord {
    AddressSpaceCreate {
        space: AddressSpaceHandle,
        kind: AddressSpaceKind,
        address_bits: u32,
    },
    GmmuMap {
        space: AddressSpaceHandle,
        gpu_va: GpuVAddr,
        paddr: GuestPAddr,
        len: ByteLen,
    },
    SmmuMap {
        space: AddressSpaceHandle,
        device_va: DeviceAddr,
        paddr: GuestPAddr,
        len: ByteLen,
    },
    ChannelCreate {
        channel: ChannelHandle,
        address_space: AddressSpaceHandle,
    },
    EngineState(Box<EngineState>),
    MemoryBlob {
        hash: Xxh3Hash128,
        data: Vec<u8>,
    },
    MemoryRangeRef {
        paddr: GuestPAddr,
        len: ByteLen,
        blob_hash: Xxh3Hash128,
        blob_offset: u32,
    },
    SnapshotEnd,
    SyncpointSnapshot {
        syncpoints: Vec<SyncpointState>,
    },
    CpuWrite {
        paddr: GuestPAddr,
        work_seq: WorkSeq,
        bytes: Vec<u8>,
    },
    GpuSubmit {
        channel: ChannelHandle,
        work_seq: WorkSeq,
        gpfifo_entries: Vec<u64>,
        inline_words: Vec<u32>,
    },
    GmmuUnmap {
        space: AddressSpaceHandle,
        gpu_va: GpuVAddr,
        len: ByteLen,
    },
    SmmuUnmap {
        space: AddressSpaceHandle,
        device_va: DeviceAddr,
        len: ByteLen,
    },
    SemaphoreRegionChange {
        space: AddressSpaceHandle,
        gpu_va: GpuVAddr,
        len: ByteLen,
        enabled: bool,
    },
    ChannelResume {
        channel: ChannelHandle,
        work_seq: WorkSeq,
    },
    Present {
        frame_id: FrameId,
        layers: Vec<PresentLayer>,
        fences: Vec<DepTicket>,
    },
    End,
}

/// Typed validation, limit, and structural errors for `.vrtrace` v1.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VrTraceError {
    ZeroLimit(&'static str),
    InvalidMetadata(&'static str, &'static str),
    InvalidPhase(&'static str, &'static str),
    IncompleteTrace,
    LimitExceeded {
        field: &'static str,
        actual: u64,
        limit: u64,
    },
    InvalidAddressBits(u32),
    DuplicateItem(&'static str),
    UnknownReference(&'static str),
    EmptyRange(&'static str),
    Misaligned(&'static str),
    AddressOutOfRange(&'static str),
    InvalidMemoryBlob(&'static str),
    OverlappingSnapshotRange(GuestPAddr, ByteLen),
    OrphanMemoryBlob(usize),
    InvalidEngineState(&'static str),
    NonMonotonicSequence {
        kind: &'static str,
        actual: u64,
        previous: u64,
    },
    InvalidPresentLayer(&'static str),
    InvalidHeader(&'static str),
    UnexpectedEof(&'static str),
    TrailingBytes(&'static str),
    TrailingRecordBytes {
        tag: u16,
        extra: usize,
    },
    InvalidJson(&'static str),
    CompressionError(&'static str),
    ChecksumMismatch,
    UnknownRecordTag(u16),
    InvalidWireValue(&'static str),
}

impl fmt::Display for VrTraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::ZeroLimit(field) => write!(f, "vrtrace limit `{field}` must be > 0"),
            Self::InvalidMetadata(field, r) => write!(f, "invalid metadata `{field}`: {r}"),
            Self::InvalidPhase(rec, exp) => write!(f, "record `{rec}` forbidden outside {exp}"),
            Self::IncompleteTrace => write!(f, "vrtrace finished before End record"),
            Self::LimitExceeded {
                field,
                actual,
                limit,
            } => write!(f, "limit `{field}` exceeded ({actual} > {limit})"),
            Self::InvalidAddressBits(bits) => write!(
                f,
                "address_bits {bits} outside {MIN_TRACE_ADDRESS_BITS}..={MAX_TRACE_ADDRESS_BITS}"
            ),
            Self::DuplicateItem(k) => write!(f, "duplicate vrtrace {k}"),
            Self::UnknownReference(k) => write!(f, "unknown or mismatched vrtrace {k}"),
            Self::EmptyRange(ctx) => write!(f, "empty range/payload in {ctx}"),
            Self::Misaligned(ctx) => write!(f, "range in {ctx} is not 4 KiB aligned"),
            Self::AddressOutOfRange(ctx) => write!(f, "address/slice out of range in {ctx}"),
            Self::InvalidMemoryBlob(r) => write!(f, "invalid MemoryBlob: {r}"),
            Self::OverlappingSnapshotRange(s, l) => {
                write!(f, "overlapping snapshot range ({s}, {l})")
            }
            Self::OrphanMemoryBlob(n) => write!(f, "SnapshotEnd rejected {n} orphan MemoryBlob(s)"),
            Self::InvalidEngineState(r) => write!(f, "invalid EngineState: {r}"),
            Self::NonMonotonicSequence {
                kind,
                actual,
                previous,
            } => write!(f, "non-monotonic {kind}: {actual} after {previous}"),
            Self::InvalidPresentLayer(r) => write!(f, "invalid PresentLayer: {r}"),
            Self::InvalidHeader(r) => write!(f, "invalid vrtrace header: {r}"),
            Self::UnexpectedEof(ctx) => write!(f, "unexpected EOF in {ctx}"),
            Self::TrailingBytes(ctx) => write!(f, "unexpected trailing bytes in {ctx}"),
            Self::TrailingRecordBytes { tag, extra } => {
                write!(f, "record 0x{tag:04x} had {extra} trailing payload byte(s)")
            }
            Self::InvalidJson(r) => write!(f, "invalid vrtrace metadata JSON: {r}"),
            Self::CompressionError(r) => write!(f, "vrtrace compression error: {r}"),
            Self::ChecksumMismatch => write!(f, "vrtrace stream XXH3-128 checksum mismatch"),
            Self::UnknownRecordTag(tag) => write!(f, "unknown vrtrace record tag 0x{tag:04x}"),
            Self::InvalidWireValue(ctx) => write!(f, "invalid wire value in {ctx}"),
        }
    }
}

impl Error for VrTraceError {}

#[cfg(test)]
mod tests {
    use viberden_types::{
        AddressSpaceHandle, ByteLen, ChannelHandle, DepKind, DepTicket, DeviceAddr, FrameId,
        GpuVAddr, GuestPAddr, Platform, TitleId, WorkSeq,
    };

    use super::{
        AddressSpaceKind, DEFAULT_LZ4_CHUNK_BYTES, EngineState, MAX_SUBCHANNEL,
        MAX_TRACE_ADDRESS_BITS, MIN_TRACE_ADDRESS_BITS, MacroPosition, PixelFormat, PresentLayer,
        PresentTransform, RegWrite, SurfaceBacking, SurfaceMemoryLayout, SurfaceRect,
        SyncpointState, VRTRACE_FORMAT_VERSION, VRTRACE_MAGIC, VrTraceCodec, VrTraceError,
        VrTraceLimits, VrTraceMetadata, VrTraceRecord, Xxh3Hash128,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    fn sample_metadata() -> VrTraceMetadata {
        VrTraceMetadata {
            platform: Platform::Switch2,
            title_id: TitleId::new(0x0400_A3A0_1EE4_C000),
            trace_revision: 1,
            producer_build: String::from("0.1.0+3e8d251"),
            memory_layout: String::from("12gb"),
            effective_policies: String::from("memory_layout=12gb,read_trap=exact"),
            surface_width: 1280,
            surface_height: 720,
        }
    }

    #[test]
    fn constants_types_send_sync_and_pixel_format_bpp_match_spec() {
        assert_send_sync::<Xxh3Hash128>();
        assert_send_sync::<VrTraceCodec>();
        assert_send_sync::<VrTraceMetadata>();
        assert_send_sync::<VrTraceLimits>();
        assert_send_sync::<AddressSpaceKind>();
        assert_send_sync::<PixelFormat>();
        assert_send_sync::<PresentTransform>();
        assert_send_sync::<SurfaceMemoryLayout>();
        assert_send_sync::<SurfaceBacking>();
        assert_send_sync::<SurfaceRect>();
        assert_send_sync::<RegWrite>();
        assert_send_sync::<MacroPosition>();
        assert_send_sync::<SyncpointState>();
        assert_send_sync::<EngineState>();
        assert_send_sync::<PresentLayer>();
        assert_send_sync::<VrTraceRecord>();
        assert_send_sync::<VrTraceError>();

        assert!(std::mem::size_of::<VrTraceRecord>() <= 128);

        assert_eq!(VRTRACE_MAGIC, *b"VRTRACE1");
        assert_eq!(VRTRACE_FORMAT_VERSION, 1);
        assert_eq!(DEFAULT_LZ4_CHUNK_BYTES, 262_144);
        assert_eq!(MAX_SUBCHANNEL, 7);
        assert_eq!(MIN_TRACE_ADDRESS_BITS, 13);
        assert_eq!(MAX_TRACE_ADDRESS_BITS, 48);

        assert_eq!(VrTraceCodec::Uncompressed as u8, 0);
        assert_eq!(VrTraceCodec::Lz4Chunks as u8, 1);
        assert_eq!(AddressSpaceKind::Gmmu as u8, 0);
        assert_eq!(AddressSpaceKind::Smmu as u8, 1);
        assert_eq!(PresentTransform::Identity as u8, 0);
        assert_eq!(PresentTransform::FlipH as u8, 1);
        assert_eq!(PresentTransform::FlipV as u8, 2);
        assert_eq!(PresentTransform::Rotate90 as u8, 3);
        assert_eq!(PresentTransform::Rotate180 as u8, 4);
        assert_eq!(PresentTransform::Rotate270 as u8, 5);
        assert_eq!(PresentTransform::FlipHRotate90 as u8, 6);
        assert_eq!(PresentTransform::FlipVRotate90 as u8, 7);

        assert_eq!(PixelFormat::Rgba8Unorm as u8, 0);
        assert_eq!(PixelFormat::Bgra8Unorm as u8, 1);
        assert_eq!(PixelFormat::Rgba8Srgb as u8, 2);
        assert_eq!(PixelFormat::Rgb565Unorm as u8, 3);
        assert_eq!(PixelFormat::A2B10G10R10Unorm as u8, 4);
        assert_eq!(PixelFormat::Rgba16Float as u8, 5);
        assert_eq!(PixelFormat::Rgba8Unorm.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::Bgra8Unorm.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::Rgba8Srgb.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::Rgb565Unorm.bytes_per_pixel(), 2);
        assert_eq!(PixelFormat::A2B10G10R10Unorm.bytes_per_pixel(), 4);
        assert_eq!(PixelFormat::Rgba16Float.bytes_per_pixel(), 8);

        // Known official XXH3-128("") canonical big-endian digest.
        let h_empty = Xxh3Hash128::of(b"");
        assert_eq!(h_empty.to_string(), "99aa06d3014798d86001c324468d497f");
        let h_abc = Xxh3Hash128::of(b"abc");
        assert_ne!(h_empty, h_abc);
        let raw = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let wrapped = Xxh3Hash128::from_bytes(raw);
        assert_eq!(wrapped.as_bytes(), &raw);
        assert_eq!(wrapped.to_string(), "000102030405060708090a0b0c0d0e0f");
    }

    #[test]
    fn snapshot_record_and_subtype_values_construct_cleanly() {
        let space = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let channel = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let state = EngineState {
            channel,
            subchannel: 0,
            engine_class: 0xB197,
            qmd_addr: Some(GpuVAddr::new(0x2000)),
            regs: vec![RegWrite {
                offset: 0x10,
                value: 0x20,
            }],
            macro_ram: vec![0xDEAD_BEEF],
            macro_positions: vec![MacroPosition {
                index: 0,
                start_word: 0,
            }],
        };
        let snapshot = [
            VrTraceRecord::AddressSpaceCreate {
                space,
                kind: AddressSpaceKind::Gmmu,
                address_bits: 40,
            },
            VrTraceRecord::GmmuMap {
                space,
                gpu_va: GpuVAddr::new(0x1000),
                paddr: GuestPAddr::new(0x1000),
                len: ByteLen::new(0x1000),
            },
            VrTraceRecord::SmmuMap {
                space,
                device_va: DeviceAddr::new(0x1000),
                paddr: GuestPAddr::new(0x1000),
                len: ByteLen::new(0x1000),
            },
            VrTraceRecord::ChannelCreate {
                channel,
                address_space: space,
            },
            VrTraceRecord::EngineState(Box::new(state)),
            VrTraceRecord::MemoryBlob {
                hash: Xxh3Hash128::of(b"x"),
                data: vec![b'x'],
            },
            VrTraceRecord::MemoryRangeRef {
                paddr: GuestPAddr::new(0x1000),
                len: ByteLen::new(1),
                blob_hash: Xxh3Hash128::of(b"x"),
                blob_offset: 0,
            },
            VrTraceRecord::SyncpointSnapshot {
                syncpoints: vec![SyncpointState { id: 0, value: 1 }],
            },
            VrTraceRecord::SnapshotEnd,
        ];
        assert_eq!(snapshot.len(), 9);
    }

    #[test]
    fn stream_record_and_layer_values_construct_cleanly() {
        let space = AddressSpaceHandle::from_raw_parts(0, 1).unwrap();
        let channel = ChannelHandle::from_raw_parts(1, 1).unwrap();
        let layer = PresentLayer {
            backing: SurfaceBacking::GpuVirtual {
                address_space: space,
                gpu_va: GpuVAddr::new(0x1000),
            },
            layout: SurfaceMemoryLayout::TegraBlockLinear {
                block_height_log2: 4,
                block_depth_log2: 0,
            },
            width: 64,
            height: 64,
            format: PixelFormat::Rgba8Unorm,
            crop: SurfaceRect {
                x: 0,
                y: 0,
                width: 64,
                height: 64,
            },
            transform: PresentTransform::Identity,
        };
        let stream = [
            VrTraceRecord::CpuWrite {
                paddr: GuestPAddr::new(0x1000),
                work_seq: WorkSeq::ZERO,
                bytes: vec![1],
            },
            VrTraceRecord::GpuSubmit {
                channel,
                work_seq: WorkSeq::new(1),
                gpfifo_entries: vec![0x1000],
                inline_words: vec![0x2000],
            },
            VrTraceRecord::GmmuUnmap {
                space,
                gpu_va: GpuVAddr::new(0x1000),
                len: ByteLen::new(0x1000),
            },
            VrTraceRecord::SmmuUnmap {
                space,
                device_va: DeviceAddr::new(0x1000),
                len: ByteLen::new(0x1000),
            },
            VrTraceRecord::SemaphoreRegionChange {
                space,
                gpu_va: GpuVAddr::new(0x1000),
                len: ByteLen::new(4),
                enabled: true,
            },
            VrTraceRecord::ChannelResume {
                channel,
                work_seq: WorkSeq::new(1),
            },
            VrTraceRecord::Present {
                frame_id: FrameId::new(1),
                layers: vec![layer],
                fences: vec![DepTicket {
                    kind: DepKind::Syncpoint,
                    id: 0,
                    value: 1,
                }],
            },
            VrTraceRecord::End,
        ];
        assert_eq!(stream.len(), 8);
        assert_ne!(
            SurfaceBacking::GuestPhysical {
                paddr: GuestPAddr::ZERO
            },
            layer.backing
        );
        assert_ne!(
            SurfaceMemoryLayout::Linear { stride_bytes: 256 },
            layer.layout
        );
    }

    #[test]
    fn metadata_validation_enforces_every_field_and_boundary() {
        assert_eq!(sample_metadata().validate(), Ok(()));

        for layout in ["auto", "4gb", "6gb", "8gb", "12gb"] {
            let mut m = sample_metadata();
            m.memory_layout = String::from(layout);
            assert_eq!(m.validate(), Ok(()));
        }

        // Exact upper and lower boundary lengths pass.
        let mut at_max = sample_metadata();
        at_max.producer_build = "b".repeat(256);
        at_max.effective_policies = format!("k={}", "v".repeat(4094));
        at_max.surface_width = 1;
        at_max.surface_height = 1;
        assert_eq!(at_max.effective_policies.len(), 4096);
        assert_eq!(at_max.validate(), Ok(()));

        let mut empty_pol = sample_metadata();
        empty_pol.effective_policies.clear();
        assert_eq!(empty_pol.validate(), Ok(()));

        // trace_revision == 0 rejected.
        let mut bad = sample_metadata();
        bad.trace_revision = 0;
        assert!(matches!(
            bad.validate(),
            Err(VrTraceError::InvalidMetadata("trace_revision", _))
        ));

        // producer_build: empty, >256, or control char rejected.
        for bad_build in [
            String::new(),
            "b".repeat(257),
            String::from("0.1.0\x00"),
            String::from("0.1.0\x7f"),
        ] {
            let mut m = sample_metadata();
            m.producer_build = bad_build;
            assert!(matches!(
                m.validate(),
                Err(VrTraceError::InvalidMetadata("producer_build", _))
            ));
        }

        // memory_layout: invalid tokens rejected.
        for bad_layout in ["16gb", "AUTO", ""] {
            let mut m = sample_metadata();
            m.memory_layout = String::from(bad_layout);
            assert!(matches!(
                m.validate(),
                Err(VrTraceError::InvalidMetadata("memory_layout", _))
            ));
        }

        // effective_policies: >4096, non-whitespace control chars, newlines, malformed pairs, whitespace.
        let bad_policies = [
            format!("k={}", "v".repeat(4095)),
            String::from("a=b\x07"),
            String::from("a=b\x7f"),
            String::from("a=b\nc=d"),
            String::from("no_equals"),
            String::from("=val"),
            String::from("key="),
            String::from("a=b,"),
            String::from(",a=b"),
            String::from("a=b,bad"),
            String::from("a=b=c"),
            String::from("a b=c"),
            String::from("a=b c"),
        ];
        for bad_pol in bad_policies {
            let mut m = sample_metadata();
            m.effective_policies = bad_pol;
            assert!(matches!(
                m.validate(),
                Err(VrTraceError::InvalidMetadata("effective_policies", _))
            ));
        }

        // surface dimensions == 0 rejected.
        let mut zero_w = sample_metadata();
        zero_w.surface_width = 0;
        assert!(matches!(
            zero_w.validate(),
            Err(VrTraceError::InvalidMetadata("surface_width", _))
        ));
        let mut zero_h = sample_metadata();
        zero_h.surface_height = 0;
        assert!(matches!(
            zero_h.validate(),
            Err(VrTraceError::InvalidMetadata("surface_height", _))
        ));
    }

    #[test]
    fn limits_defaults_and_zero_rejection_cover_all_16_fields() {
        type ZeroFn = (&'static str, fn(&mut VrTraceLimits));

        let def = VrTraceLimits::default();
        assert_eq!(def.validate(), Ok(()));
        assert_eq!(def.max_metadata_bytes, 65_536);
        assert_eq!(def.max_uncompressed_bytes, 67_108_864);
        assert_eq!(def.max_lz4_chunk_bytes, 1_048_576);
        assert_eq!(def.max_records, 1_000_000);
        assert_eq!(def.max_record_payload_bytes, 16_777_216);
        assert_eq!(def.max_memory_blobs, 262_144);
        assert_eq!(def.max_blob_bytes, 4_194_304);
        assert_eq!(def.max_engine_regs, 16_384);
        assert_eq!(def.max_macro_ram_words, 65_536);
        assert_eq!(def.max_macro_positions, 256);
        assert_eq!(def.max_syncpoints, 1_024);
        assert_eq!(def.max_gpfifo_entries, 65_536);
        assert_eq!(def.max_inline_words, 65_536);
        assert_eq!(def.max_present_layers, 16);
        assert_eq!(def.max_present_fences, 64);
        assert_eq!(def.max_materialize_bytes, 16_777_216);

        let all_one = VrTraceLimits {
            max_metadata_bytes: 1,
            max_uncompressed_bytes: 1,
            max_lz4_chunk_bytes: 1,
            max_records: 1,
            max_record_payload_bytes: 1,
            max_memory_blobs: 1,
            max_blob_bytes: 1,
            max_engine_regs: 1,
            max_macro_ram_words: 1,
            max_macro_positions: 1,
            max_syncpoints: 1,
            max_gpfifo_entries: 1,
            max_inline_words: 1,
            max_present_layers: 1,
            max_present_fences: 1,
            max_materialize_bytes: 1,
        };
        assert_eq!(all_one.validate(), Ok(()));

        let cases: &[ZeroFn] = &[
            ("max_metadata_bytes", |l| l.max_metadata_bytes = 0),
            ("max_uncompressed_bytes", |l| l.max_uncompressed_bytes = 0),
            ("max_lz4_chunk_bytes", |l| l.max_lz4_chunk_bytes = 0),
            ("max_records", |l| l.max_records = 0),
            ("max_record_payload_bytes", |l| {
                l.max_record_payload_bytes = 0;
            }),
            ("max_memory_blobs", |l| l.max_memory_blobs = 0),
            ("max_blob_bytes", |l| l.max_blob_bytes = 0),
            ("max_engine_regs", |l| l.max_engine_regs = 0),
            ("max_macro_ram_words", |l| l.max_macro_ram_words = 0),
            ("max_macro_positions", |l| l.max_macro_positions = 0),
            ("max_syncpoints", |l| l.max_syncpoints = 0),
            ("max_gpfifo_entries", |l| l.max_gpfifo_entries = 0),
            ("max_inline_words", |l| l.max_inline_words = 0),
            ("max_present_layers", |l| l.max_present_layers = 0),
            ("max_present_fences", |l| l.max_present_fences = 0),
            ("max_materialize_bytes", |l| l.max_materialize_bytes = 0),
        ];
        for &(expected_field, mutate) in cases {
            let mut limits = VrTraceLimits::default();
            mutate(&mut limits);
            assert_eq!(
                limits.validate(),
                Err(VrTraceError::ZeroLimit(expected_field))
            );
        }
    }

    #[test]
    fn error_display_formats_every_variant_distinctly() {
        let cases = [
            (
                VrTraceError::ZeroLimit("max_records"),
                "vrtrace limit `max_records` must be > 0",
            ),
            (
                VrTraceError::InvalidMetadata("title", "bad"),
                "invalid metadata `title`: bad",
            ),
            (
                VrTraceError::InvalidPhase("End", "Stream"),
                "record `End` forbidden outside Stream",
            ),
            (
                VrTraceError::IncompleteTrace,
                "vrtrace finished before End record",
            ),
            (
                VrTraceError::LimitExceeded {
                    field: "max_records",
                    actual: 5,
                    limit: 4,
                },
                "limit `max_records` exceeded (5 > 4)",
            ),
            (
                VrTraceError::InvalidAddressBits(12),
                "address_bits 12 outside 13..=48",
            ),
            (
                VrTraceError::DuplicateItem("channel"),
                "duplicate vrtrace channel",
            ),
            (
                VrTraceError::UnknownReference("gmmu"),
                "unknown or mismatched vrtrace gmmu",
            ),
            (
                VrTraceError::EmptyRange("cpu_write"),
                "empty range/payload in cpu_write",
            ),
            (
                VrTraceError::Misaligned("gmmu_map"),
                "range in gmmu_map is not 4 KiB aligned",
            ),
            (
                VrTraceError::AddressOutOfRange("gmmu_map"),
                "address/slice out of range in gmmu_map",
            ),
            (
                VrTraceError::InvalidMemoryBlob("all zero"),
                "invalid MemoryBlob: all zero",
            ),
            (
                VrTraceError::OverlappingSnapshotRange(
                    GuestPAddr::new(0x1000),
                    ByteLen::new(0x2000),
                ),
                "overlapping snapshot range (0x0000000000001000, 8192 B)",
            ),
            (
                VrTraceError::OrphanMemoryBlob(3),
                "SnapshotEnd rejected 3 orphan MemoryBlob(s)",
            ),
            (
                VrTraceError::InvalidEngineState("bad class"),
                "invalid EngineState: bad class",
            ),
            (
                VrTraceError::NonMonotonicSequence {
                    kind: "work_seq",
                    actual: 1,
                    previous: 2,
                },
                "non-monotonic work_seq: 1 after 2",
            ),
            (
                VrTraceError::InvalidPresentLayer("zero crop"),
                "invalid PresentLayer: zero crop",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
        }
    }

    #[test]
    fn wire_error_display_formats_every_variant_distinctly() {
        let cases = [
            (
                VrTraceError::InvalidHeader("bad magic"),
                "invalid vrtrace header: bad magic",
            ),
            (
                VrTraceError::UnexpectedEof("envelope"),
                "unexpected EOF in envelope",
            ),
            (
                VrTraceError::TrailingBytes("envelope"),
                "unexpected trailing bytes in envelope",
            ),
            (
                VrTraceError::TrailingRecordBytes {
                    tag: 0x0101,
                    extra: 3,
                },
                "record 0x0101 had 3 trailing payload byte(s)",
            ),
            (
                VrTraceError::InvalidJson("duplicate key"),
                "invalid vrtrace metadata JSON: duplicate key",
            ),
            (
                VrTraceError::CompressionError("short decode"),
                "vrtrace compression error: short decode",
            ),
            (
                VrTraceError::ChecksumMismatch,
                "vrtrace stream XXH3-128 checksum mismatch",
            ),
            (
                VrTraceError::UnknownRecordTag(0x9999),
                "unknown vrtrace record tag 0x9999",
            ),
            (
                VrTraceError::InvalidWireValue("bool"),
                "invalid wire value in bool",
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.to_string(), expected);
        }
    }
}
