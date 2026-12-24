//! Tegra X1 Host1x multimedia engines: NVDEC (`/dev/nvhost-nvdec`, `/dev/nvhost-nvdec1`) and
//! VIC (`/dev/nvhost-vic`), pure Layer 1 (`#![forbid(unsafe_code)]`).
//!
//! NVDEC parses codec-specific picture-info structures from Host1x device memory, reconstructs
//! standard H.264 (Annex B), VP8, or VP9 bitstreams, decodes frames through [`VideoBackend`],
//! and stores decoded [`Picture`]s in a shared [`Host1xFrameQueue`] keyed by their output luma
//! IOVA. VIC reads its `ConfigStruct` from Host1x device memory, pulls decoded frames from the
//! shared queue, applies deinterlacing and the guest's 3x4 color conversion matrix, and writes
//! pitch-linear or Tegra X1 `Generic_16Bx2` block-linear RGBA/BGRA/NV12 surfaces back into
//! Host1x device memory.

pub mod nvdec;
pub mod vic;
mod vic_pixels;
mod vp9;

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::sync::Arc;

use crate::backend::{Picture, VideoBackend};

/// Maximum decoded frames retained per NVDEC channel in [`Host1xFrameQueue`].
const MAX_QUEUED_FRAMES_PER_CHANNEL: usize = 64;

/// Maximum guest bitstream read permitted for a single NVDEC decode (anti-OOM cap: 64 MiB).
pub const MAX_NVDEC_BITSTREAM_BYTES: usize = 64 * 1024 * 1024;

/// Maximum surface width or height accepted by VIC (anti-OOM cap).
pub const MAX_VIC_SURFACE_DIM: u32 = 16_384;

/// Closed error type for Host1x NVDEC and VIC execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Host1xVideoError {
    /// Reading or writing Host1x IOVA memory failed.
    MemoryAccess,
    /// Codec application ID is not supported by NVDEC.
    UnsupportedCodec(u32),
    /// The attached [`VideoBackend`] could not open a decoder for the codec.
    DecoderUnavailable(String),
    /// Bitstream assembly or decoding failed.
    DecodeFailed(String),
    /// Surface geometry is invalid or exceeds safety caps.
    InvalidDimensions { width: u32, height: u32 },
    /// VIC output pixel format is not supported.
    UnsupportedPixelFormat(u32),
    /// VIC output block kind is not supported.
    UnsupportedBlockKind(u32),
    /// Block-linear swizzle failed.
    SwizzleFailed,
}

impl fmt::Display for Host1xVideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MemoryAccess => write!(f, "host1x IOVA memory access failed"),
            Self::UnsupportedCodec(id) => write!(f, "unsupported NVDEC codec id {id:#x}"),
            Self::DecoderUnavailable(msg) => write!(f, "NVDEC decoder unavailable: {msg}"),
            Self::DecodeFailed(msg) => write!(f, "NVDEC decode failed: {msg}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid VIC surface dimensions {width}x{height}")
            }
            Self::UnsupportedPixelFormat(fmt_id) => {
                write!(f, "unsupported VIC output pixel format {fmt_id}")
            }
            Self::UnsupportedBlockKind(kind) => {
                write!(f, "unsupported VIC output block kind {kind}")
            }
            Self::SwizzleFailed => write!(f, "VIC block-linear swizzle failed"),
        }
    }
}

impl std::error::Error for Host1xVideoError {}

/// Host1x 32-bit IOVA memory bus used by NVDEC and VIC to access pinned `nvmap` buffers.
pub trait Host1xMemory {
    /// Reads `dst.len()` bytes starting at Host1x IOVA `iova`.
    fn read_bytes(&self, iova: u64, dst: &mut [u8]) -> Result<(), Host1xVideoError>;

    /// Writes `src` starting at Host1x IOVA `iova`.
    fn write_bytes(&mut self, iova: u64, src: &[u8]) -> Result<(), Host1xVideoError>;
}

#[derive(Debug, Default)]
struct ChannelFrameStore {
    /// Latest decoded frame stored at each luma IOVA (non-destructive lookup mirrors RAM).
    by_offset: BTreeMap<u64, Arc<Picture>>,
    /// Insertion order for bounded eviction when a channel cycles through many offsets.
    order: VecDeque<u64>,
    /// Presentation-order fallback queue for codecs/streams whose output offset is not matched.
    present_fifo: VecDeque<(u64, Arc<Picture>)>,
}

impl ChannelFrameStore {
    fn push(&mut self, luma_iova: u64, frame: Arc<Picture>) {
        if !self.by_offset.contains_key(&luma_iova) {
            if self.order.len() >= MAX_QUEUED_FRAMES_PER_CHANNEL
                && let Some(evicted) = self.order.pop_front()
            {
                self.by_offset.remove(&evicted);
            }
            self.order.push_back(luma_iova);
        }
        self.by_offset.insert(luma_iova, Arc::clone(&frame));
        if self.present_fifo.len() >= MAX_QUEUED_FRAMES_PER_CHANNEL {
            self.present_fifo.pop_front();
        }
        self.present_fifo.push_back((luma_iova, frame));
    }

    fn get_by_offset(&self, luma_iova: u64) -> Option<Arc<Picture>> {
        self.by_offset.get(&luma_iova).map(Arc::clone)
    }

    fn pop_fifo(&mut self) -> Option<Arc<Picture>> {
        self.present_fifo.pop_front().map(|(_, pic)| pic)
    }
}

/// Shared queue of NVDEC-decoded pictures consumed by VIC channels in the same session.
#[derive(Debug, Default)]
pub struct Host1xFrameQueue {
    channels: BTreeMap<i32, ChannelFrameStore>,
}

impl Host1xFrameQueue {
    /// Creates an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an open NVDEC channel descriptor.
    pub fn open_channel(&mut self, fd: i32) {
        self.channels.insert(fd, ChannelFrameStore::default());
    }

    /// Closes an NVDEC channel descriptor and drops its buffered frames.
    pub fn close_channel(&mut self, fd: i32) {
        self.channels.remove(&fd);
    }

    /// Stores a decoded picture produced by NVDEC channel `fd` for target surface `luma_iova`.
    pub fn store_frame(&mut self, fd: i32, luma_iova: u64, frame: Arc<Picture>) {
        self.channels.entry(fd).or_default().push(luma_iova, frame);
    }

    /// Resolves a decoded frame for VIC slot surface `luma_iova`, remembering which NVDEC
    /// channel owns the surface. Exact `luma_iova` lookup is non-destructive so repeated VIC
    /// reads of the same surface (field pairs, frame-rate hold) match real hardware RAM.
    pub fn lookup_for_vic(
        &mut self,
        bound_nvdec_fd: &mut Option<i32>,
        luma_iova: u64,
    ) -> Option<Arc<Picture>> {
        if let Some(fd) = *bound_nvdec_fd {
            if let Some(store) = self.channels.get(&fd) {
                if let Some(pic) = store.get_by_offset(luma_iova) {
                    return Some(pic);
                }
            } else {
                // Previously bound NVDEC channel was closed; re-discover below.
                *bound_nvdec_fd = None;
            }
        }

        // Search all open NVDEC channels for an exact luma surface IOVA match.
        for (&fd, store) in &self.channels {
            if let Some(pic) = store.get_by_offset(luma_iova) {
                *bound_nvdec_fd = Some(fd);
                return Some(pic);
            }
        }

        // Fallback: if already bound to a live channel whose frames arrived with mismatched
        // offsets (e.g. presentation-order reordering), pop from its FIFO queue.
        if let Some(fd) = *bound_nvdec_fd
            && let Some(store) = self.channels.get_mut(&fd)
        {
            return store.pop_fifo();
        }
        None
    }
}

/// Session-wide Host1x NVDEC + VIC coordinator managing per-FD channels and the shared frame queue.
pub struct Host1xVideoEngine {
    backend: Arc<dyn VideoBackend>,
    frame_queue: Host1xFrameQueue,
    nvdec_channels: BTreeMap<i32, nvdec::NvdecChannel>,
    vic_channels: BTreeMap<i32, vic::VicChannel>,
}

impl fmt::Debug for Host1xVideoEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Host1xVideoEngine")
            .field("backend", &self.backend.name())
            .field("nvdec_channels", &self.nvdec_channels.len())
            .field("vic_channels", &self.vic_channels.len())
            .finish_non_exhaustive()
    }
}

impl Host1xVideoEngine {
    /// Creates a new Host1x NVDEC + VIC engine backed by `backend`.
    #[must_use]
    pub fn new(backend: Arc<dyn VideoBackend>) -> Self {
        Self {
            backend,
            frame_queue: Host1xFrameQueue::new(),
            nvdec_channels: BTreeMap::new(),
            vic_channels: BTreeMap::new(),
        }
    }

    /// Registers an open `/dev/nvhost-nvdec` or `/dev/nvhost-nvdec1` channel.
    pub fn open_nvdec(&mut self, fd: i32) {
        self.frame_queue.open_channel(fd);
        self.nvdec_channels
            .insert(fd, nvdec::NvdecChannel::new(fd, Arc::clone(&self.backend)));
    }

    /// Closes an NVDEC channel and releases its decoder and queued frames.
    pub fn close_nvdec(&mut self, fd: i32) {
        self.nvdec_channels.remove(&fd);
        self.frame_queue.close_channel(fd);
    }

    /// Registers an open `/dev/nvhost-vic` channel.
    pub fn open_vic(&mut self, fd: i32) {
        self.vic_channels.insert(fd, vic::VicChannel::new());
    }

    /// Closes a VIC channel.
    pub fn close_vic(&mut self, fd: i32) {
        self.vic_channels.remove(&fd);
    }

    /// Dispatches a single NVDEC indirect register write (`method` is the word offset).
    /// Returns `Ok(true)` when `method == EXECUTE` ran a decode, `Ok(false)` for register writes.
    pub fn write_nvdec_method(
        &mut self,
        fd: i32,
        method: u32,
        arg: u32,
        mem: &mut dyn Host1xMemory,
    ) -> Result<bool, Host1xVideoError> {
        let chan = self
            .nvdec_channels
            .entry(fd)
            .or_insert_with(|| nvdec::NvdecChannel::new(fd, Arc::clone(&self.backend)));
        chan.process_method(method, arg, mem, &mut self.frame_queue)
    }

    /// Dispatches a single VIC indirect register write (`method` is the word offset).
    /// Returns `Ok(true)` when `method == EXECUTE` ran composition, `Ok(false)` for register writes.
    pub fn write_vic_method(
        &mut self,
        fd: i32,
        method: u32,
        arg: u32,
        mem: &mut dyn Host1xMemory,
    ) -> Result<bool, Host1xVideoError> {
        let chan = self.vic_channels.entry(fd).or_default();
        chan.process_method(method, arg, mem, &mut self.frame_queue)
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "unit tests construct fixed synthetic Host1x memory buffers"
)]
mod tests {
    use super::*;
    use crate::backend::{BackendError, PicturePlanes, StreamDecoder};
    use crate::codec::Codec;
    use std::sync::Mutex;
    use viberden_gpu_core::maxwell::exec::{
        BlockLinearSubrect, BlockLinearSurfaceDesc, unswizzle_subrect,
    };

    #[derive(Debug)]
    struct SyntheticMem {
        base: u64,
        bytes: Vec<u8>,
    }

    impl SyntheticMem {
        fn new(base: u64, size: usize) -> Self {
            Self {
                base,
                bytes: vec![0u8; size],
            }
        }

        fn write_raw(&mut self, iova: u64, data: &[u8]) {
            let off = usize::try_from(iova - self.base).unwrap();
            self.bytes[off..off + data.len()].copy_from_slice(data);
        }

        fn read_slice(&self, iova: u64, len: usize) -> &[u8] {
            let off = usize::try_from(iova - self.base).unwrap();
            &self.bytes[off..off + len]
        }
    }

    impl Host1xMemory for SyntheticMem {
        fn read_bytes(&self, iova: u64, dst: &mut [u8]) -> Result<(), Host1xVideoError> {
            let off = iova
                .checked_sub(self.base)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(Host1xVideoError::MemoryAccess)?;
            let slice = self
                .bytes
                .get(
                    off..off
                        .checked_add(dst.len())
                        .ok_or(Host1xVideoError::MemoryAccess)?,
                )
                .ok_or(Host1xVideoError::MemoryAccess)?;
            dst.copy_from_slice(slice);
            Ok(())
        }

        fn write_bytes(&mut self, iova: u64, src: &[u8]) -> Result<(), Host1xVideoError> {
            let off = iova
                .checked_sub(self.base)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or(Host1xVideoError::MemoryAccess)?;
            let slice = self
                .bytes
                .get_mut(
                    off..off
                        .checked_add(src.len())
                        .ok_or(Host1xVideoError::MemoryAccess)?,
                )
                .ok_or(Host1xVideoError::MemoryAccess)?;
            slice.copy_from_slice(src);
            Ok(())
        }
    }

    #[derive(Debug)]
    struct RecordingDecoder {
        packets: Arc<Mutex<Vec<Vec<u8>>>>,
        y_val: u8,
        u_val: u8,
        v_val: u8,
    }

    impl StreamDecoder for RecordingDecoder {
        fn decode(
            &mut self,
            packet: &[u8],
            submission_id: u64,
            out: &mut Vec<Picture>,
        ) -> Result<(), BackendError> {
            self.packets.lock().unwrap().push(packet.to_vec());
            let w = 64u32;
            let h = 16u32;
            out.push(Picture {
                width: w,
                height: h,
                full_range: false,
                submission_id,
                planes: PicturePlanes::Yuv420 {
                    y: vec![self.y_val; (w * h) as usize],
                    u: vec![self.u_val; ((w / 2) * (h / 2)) as usize],
                    v: vec![self.v_val; ((w / 2) * (h / 2)) as usize],
                },
            });
            Ok(())
        }

        fn drain(&mut self, _out: &mut Vec<Picture>) -> Result<(), BackendError> {
            Ok(())
        }

        fn flush(&mut self) {}
    }

    #[derive(Debug)]
    struct RecordingBackend {
        packets: Arc<Mutex<Vec<Vec<u8>>>>,
        y_val: u8,
        u_val: u8,
        v_val: u8,
    }

    impl VideoBackend for RecordingBackend {
        fn name(&self) -> String {
            String::from("recording-test")
        }

        fn open(
            &self,
            _codec: Codec,
            _extradata: &[u8],
        ) -> Result<Box<dyn StreamDecoder>, BackendError> {
            Ok(Box::new(RecordingDecoder {
                packets: Arc::clone(&self.packets),
                y_val: self.y_val,
                u_val: self.u_val,
                v_val: self.v_val,
            }))
        }
    }

    fn build_vic_config(
        width: u32,
        height: u32,
        pixel_format: u32,
        block_kind: u32,
        block_height: u32,
        enable_identity_matrix: bool,
    ) -> [u8; 0x610] {
        let mut cfg = [0u8; 0x610];
        let w_m1 = width - 1;
        let h_m1 = height - 1;
        let chroma_last_column = (width / 2) - 1;
        let chroma_last_row = (height / 2) - 1;

        // OutputConfig target_rect (offset 0x18..0x20)
        cfg[0x18..0x1C].copy_from_slice(&(w_m1 << 16).to_le_bytes());
        cfg[0x1C..0x20].copy_from_slice(&(h_m1 << 16).to_le_bytes());

        // OutputSurfaceConfig (offset 0x20..0x30)
        let os_w0 =
            (pixel_format & 0x7F) | ((block_kind & 0xF) << 11) | ((block_height & 0xF) << 15);
        let os_w1 = (w_m1 & 0x3FFF) | ((h_m1 & 0x3FFF) << 14);
        let os_w3 = (chroma_last_column & 0x3FFF) | ((chroma_last_row & 0x3FFF) << 14);
        cfg[0x20..0x24].copy_from_slice(&os_w0.to_le_bytes());
        cfg[0x24..0x28].copy_from_slice(&os_w1.to_le_bytes());
        cfg[0x28..0x2C].copy_from_slice(&os_w1.to_le_bytes());
        cfg[0x2C..0x30].copy_from_slice(&os_w3.to_le_bytes());

        // Slot 0 at offset 0x90
        let s = 0x90usize;
        cfg[s..s + 8].copy_from_slice(&1u64.to_le_bytes()); // slot_enable = 1, Progressive = 0
        // soft_clamp_low=0, soft_clamp_high=1023, planar_alpha=1023
        let q2 = (1023u64 << 10) | (1023u64 << 32);
        cfg[s + 0x10..s + 0x18].copy_from_slice(&q2.to_le_bytes());
        let q4 = u64::from(w_m1) << 32;
        let q5 = u64::from(h_m1) << 32;
        cfg[s + 0x20..s + 0x28].copy_from_slice(&q4.to_le_bytes());
        cfg[s + 0x28..s + 0x30].copy_from_slice(&q5.to_le_bytes());
        let q6 = (u64::from(w_m1) << 16) | (u64::from(h_m1) << 48);
        cfg[s + 0x30..s + 0x38].copy_from_slice(&q6.to_le_bytes());
        // SlotSurfaceConfig dims at s + 0x44
        cfg[s + 0x44..s + 0x48].copy_from_slice(&os_w1.to_le_bytes());

        if enable_identity_matrix {
            // Identity matrix in S12.8: diag = 256, r_shift = 0, matrix_enable = 1
            let m = s + 0x60;
            let q0 = 256u64; // c00 = 256
            let q1 = (256u64 << 20) | (1u64 << 63); // c11 = 256, enable = 1
            let q2 = 256u64 << 40; // c22 = 256
            cfg[m..m + 8].copy_from_slice(&q0.to_le_bytes());
            cfg[m + 8..m + 16].copy_from_slice(&q1.to_le_bytes());
            cfg[m + 16..m + 24].copy_from_slice(&q2.to_le_bytes());
        }
        cfg
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one NVDEC to VIC frame checked end to end"
    )]
    fn host1x_nvdec_h264_and_vic_compose_pitch_block_linear_and_nv12() {
        let base = 0x1000_0000u64;
        let pic_info_iova = base;
        let bitstream_iova = base + 0x1000;
        let dpb_luma_iova = base + 0x2000;
        let vic_cfg_iova = base + 0x4000;
        let out_luma_iova = base + 0x6000;
        let out_chroma_iova = base + 0xA000;

        let mut mem = SyntheticMem::new(base, 0x1_0000);
        // Build H264DecoderContext (64x16 = 4x1 macroblocks, slice payload = [0x00, 0x00, 0x01, 0x65, 0xAA])
        let slice_bytes = [0x00u8, 0x00, 0x01, 0x65, 0xAA];
        mem.write_raw(bitstream_iova, &slice_bytes);
        let mut h264_ctx = [0u8; 0x2FC];
        h264_ctx[0x48..0x4C]
            .copy_from_slice(&u32::try_from(slice_bytes.len()).unwrap().to_le_bytes());
        let p = 0x58usize;
        h264_ctx[p + 0x08..p + 0x0C].copy_from_slice(&1i32.to_le_bytes()); // frame_mbs_only_flag
        h264_ctx[p + 0x0C..p + 0x10].copy_from_slice(&4u32.to_le_bytes()); // pic_width_in_mbs = 4 (64px)
        h264_ctx[p + 0x10..p + 0x14].copy_from_slice(&1u32.to_le_bytes()); // frame_height_in_mbs = 1 (16px)
        let flags = (1u64 << 12) | (2u64 << 34); // chroma_format_idc=1, curr_pic_idx=2
        h264_ctx[p + 0x58..p + 0x60].copy_from_slice(&flags.to_le_bytes());
        mem.write_raw(pic_info_iova, &h264_ctx);

        let packets = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(RecordingBackend {
            packets: Arc::clone(&packets),
            y_val: 200,
            u_val: 110,
            v_val: 140,
        });
        let mut engine = Host1xVideoEngine::new(backend);
        engine.open_nvdec(1);
        engine.open_vic(2);

        // NVDEC setup & execute (H.264 app_id = 3, DPB slot 2 -> dpb_luma_iova)
        assert!(
            !engine
                .write_nvdec_method(1, nvdec::reg::SET_APPLICATION_ID, 3, &mut mem)
                .unwrap()
        );
        assert!(
            !engine
                .write_nvdec_method(
                    1,
                    nvdec::reg::PICTURE_INFO_OFFSET,
                    u32::try_from(pic_info_iova >> 8).unwrap(),
                    &mut mem
                )
                .unwrap()
        );
        assert!(
            !engine
                .write_nvdec_method(
                    1,
                    nvdec::reg::FRAME_BITSTREAM_OFFSET,
                    u32::try_from(bitstream_iova >> 8).unwrap(),
                    &mut mem
                )
                .unwrap()
        );
        assert!(
            !engine
                .write_nvdec_method(
                    1,
                    nvdec::reg::SURFACE_LUMA_BASE + 2,
                    u32::try_from(dpb_luma_iova >> 8).unwrap(),
                    &mut mem
                )
                .unwrap()
        );
        assert!(
            engine
                .write_nvdec_method(1, nvdec::reg::EXECUTE, 0, &mut mem)
                .unwrap()
        );

        // Verify Annex B SPS (0x00000167), PPS (0x00000168), and trailing guest slice arrived.
        let pkt = &packets.lock().unwrap()[0];
        assert!(pkt.starts_with(&[0x00, 0x00, 0x01, 0x67]));
        assert!(pkt.windows(4).any(|w| w == [0x00, 0x00, 0x01, 0x68]));
        assert!(pkt.ends_with(&slice_bytes));

        // 1. VIC Pitch A8B8G8R8 with identity color matrix
        let cfg_pitch = build_vic_config(64, 16, 31, 0, 0, true);
        mem.write_raw(vic_cfg_iova, &cfg_pitch);
        assert!(
            !engine
                .write_vic_method(
                    2,
                    vic::reg::CONFIG_STRUCT_OFFSET,
                    u32::try_from(vic_cfg_iova >> 8).unwrap(),
                    &mut mem
                )
                .unwrap()
        );
        assert!(
            !engine
                .write_vic_method(
                    2,
                    vic::reg::SURFACES_BASE,
                    u32::try_from(dpb_luma_iova >> 8).unwrap(),
                    &mut mem
                )
                .unwrap()
        );
        assert!(
            !engine
                .write_vic_method(
                    2,
                    vic::reg::OUTPUT_SURFACE_LUMA,
                    u32::try_from(out_luma_iova >> 8).unwrap(),
                    &mut mem
                )
                .unwrap()
        );
        assert!(
            engine
                .write_vic_method(2, vic::reg::EXECUTE, 0, &mut mem)
                .unwrap()
        );
        assert_eq!(&mem.read_slice(out_luma_iova, 4), &[200, 110, 140, 255]);

        // 2. VIC Generic_16Bx2 block-linear (block_height_log2 = 1) round-trips cleanly via deswizzle_subrect
        let cfg_bl = build_vic_config(64, 16, 31, 1, 1, true);
        mem.write_raw(vic_cfg_iova, &cfg_bl);
        assert!(
            engine
                .write_vic_method(2, vic::reg::EXECUTE, 0, &mut mem)
                .unwrap()
        );
        let swizzled = mem.read_slice(out_luma_iova, 64 * 4 * 16);
        let mut linear = vec![0u8; 64 * 4 * 16];
        unswizzle_subrect(
            &mut linear,
            swizzled,
            BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: 64 * 4,
                    height: 16,
                    depth: 1,
                    block_height_log2: 1,
                    block_depth_log2: 0,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: 64 * 4,
                num_lines: 16,
                pitch_linear: 64 * 4,
                reverse_linear_rows: false,
            },
        )
        .unwrap();
        assert_eq!(&linear[..4], &[200, 110, 140, 255]);

        // 3. VIC Pitch NV12 (Y8__V8U8_N420 = 68, no matrix) writes exact Y and interleaved UV planes
        let cfg_nv12 = build_vic_config(64, 16, 68, 0, 0, false);
        mem.write_raw(vic_cfg_iova, &cfg_nv12);
        assert!(
            !engine
                .write_vic_method(
                    2,
                    vic::reg::OUTPUT_SURFACE_CHROMA_U,
                    u32::try_from(out_chroma_iova >> 8).unwrap(),
                    &mut mem
                )
                .unwrap()
        );
        assert!(
            engine
                .write_vic_method(2, vic::reg::EXECUTE, 0, &mut mem)
                .unwrap()
        );
        assert_eq!(&mem.read_slice(out_luma_iova, 4), &[200, 200, 200, 200]);
        assert_eq!(&mem.read_slice(out_chroma_iova, 4), &[110, 140, 110, 140]);
    }

    type Encode = fn([u8; 4]) -> [u8; 4];

    #[test]
    fn vic_writes_the_bytes_of_each_output_format_inside_the_target() {
        const CONFIG: u64 = 0x1000_0000;
        const FRAME: u64 = 0x1000_1000;
        const PLANES: [u64; 3] = [0x1000_2000, 0x1000_4000, 0x1000_5000];
        const WIDTH: usize = 32;
        const TOP: usize = 4;
        // Each sample tells where it is: luma by column and row, chroma by pair of columns.
        let luma = |x: usize, y: usize| u8::try_from(x + y * 8).unwrap();
        let (cb, cr) = (
            |x: usize| u8::try_from(100 + x / 2).unwrap(),
            |x: usize| u8::try_from(200 + x / 2).unwrap(),
        );
        let row = |f: &dyn Fn(usize) -> u8| (0..WIDTH).map(f).collect::<Vec<u8>>();
        let half = |f: &dyn Fn(usize) -> u8| (0..WIDTH).step_by(2).map(f).collect::<Vec<u8>>();
        let picture = Arc::new(Picture {
            width: 32,
            height: 16,
            full_range: false,
            submission_id: 1,
            planes: PicturePlanes::Yuv420 {
                y: (0..16).flat_map(|y| row(&|x| luma(x, y))).collect(),
                u: half(&cb).repeat(8),
                v: half(&cr).repeat(8),
            },
        });
        let of_pixels: [(u32, Encode); 6] = [
            (31, |[r, g, b, a]| [r, g, b, a]),
            (32, |[r, g, b, a]| [b, g, r, a]),
            (33, |[r, g, b, a]| [a, r, g, b]),
            (34, |[r, g, b, a]| [a, b, g, r]),
            (35, |[r, g, b, _]| [r, g, b, 255]),
            (36, |[r, g, b, _]| [b, g, r, 255]),
        ];
        let mut queue = Host1xFrameQueue::new();
        queue.open_channel(1);
        queue.store_frame(1, FRAME, picture);
        let run = |queue: &mut Host1xFrameQueue, format: u32| {
            let mut mem = SyntheticMem::new(CONFIG, 0x8000);
            let mut config = build_vic_config(32, 16, format, 0, 0, false);
            // The slot is shown from its fourth row on, with an alpha of its own.
            let rect = u64::from_le_bytes(config[0xC0..0xC8].try_into().unwrap());
            let top = u64::try_from(TOP - 1).unwrap();
            config[0xC0..0xC8].copy_from_slice(&(rect | (top << 32)).to_le_bytes());
            let planar = (1023u64 << 10) | (480u64 << 32);
            config[0xA0..0xA8].copy_from_slice(&planar.to_le_bytes());
            mem.write_raw(CONFIG, &config);
            let mut vic = vic::VicChannel::new();
            let mut set = |method, value: u64| {
                let value = u32::try_from(value).unwrap();
                vic.process_method(method, value, &mut mem, queue).unwrap()
            };
            set(vic::reg::CONFIG_STRUCT_OFFSET, CONFIG >> 8);
            set(vic::reg::SURFACES_BASE, FRAME >> 8);
            for (plane, at) in (0..).zip(PLANES) {
                set(vic::reg::OUTPUT_SURFACE_LUMA + plane, at >> 8);
            }
            assert!(set(vic::reg::EXECUTE, 0));
            mem
        };

        for (format, encode) in of_pixels {
            let mem = run(&mut queue, format);
            for y in 0..16 {
                let want: Vec<u8> = (0..WIDTH)
                    .flat_map(|x| {
                        encode(if y < TOP {
                            [0; 4]
                        } else {
                            [luma(x, y), cb(x), cr(x), 120]
                        })
                    })
                    .collect();
                let at = PLANES[0] + (y * WIDTH * 4) as u64;
                assert_eq!(
                    mem.read_slice(at, WIDTH * 4),
                    want,
                    "format {format}, row {y}"
                );
            }
        }

        let pairs = |first: &dyn Fn(usize) -> u8, second: &dyn Fn(usize) -> u8| {
            row(&|x| if x % 2 == 0 { first(x) } else { second(x) })
        };
        let chroma = [
            (67, vec![pairs(&cr, &cb)]),
            (68, vec![pairs(&cb, &cr)]),
            (72, vec![half(&cb), half(&cr)]),
        ];
        for (format, planes) in chroma {
            let mem = run(&mut queue, format);
            for y in 0..16 {
                let shown = |bytes: &[u8]| {
                    let bytes = bytes.to_vec();
                    if y < TOP { vec![0; bytes.len()] } else { bytes }
                };
                let at = |plane: usize, y: usize, len: usize| {
                    mem.read_slice(PLANES[plane] + (y * len) as u64, len)
                };
                let want = shown(&row(&|x| luma(x, y)));
                assert_eq!(at(0, y, WIDTH), want, "format {format}, row {y}");
                for (plane, bytes) in planes.iter().enumerate() {
                    let got = at(plane + 1, y / 2, bytes.len());
                    assert_eq!(got, shown(bytes), "format {format}, chroma of row {y}");
                }
            }
        }
    }

    #[test]
    fn host1x_frame_queue_rediscovers_after_nvdec_channel_close() {
        let mut q = Host1xFrameQueue::new();
        q.open_channel(10);
        let pic1 = Arc::new(Picture {
            width: 16,
            height: 16,
            full_range: false,
            submission_id: 1,
            planes: PicturePlanes::Yuv420 {
                y: vec![11; 256],
                u: vec![128; 64],
                v: vec![128; 64],
            },
        });
        q.store_frame(10, 0x1000_0000, Arc::clone(&pic1));
        let mut bound = None;
        let hit1 = q.lookup_for_vic(&mut bound, 0x1000_0000).unwrap();
        assert_eq!(bound, Some(10));
        assert_eq!(hit1.submission_id, 1);

        // Close old NVDEC channel and open a new one for the next cutscene.
        q.close_channel(10);
        q.open_channel(20);
        let pic2 = Arc::new(Picture {
            width: 16,
            height: 16,
            full_range: false,
            submission_id: 2,
            planes: PicturePlanes::Yuv420 {
                y: vec![22; 256],
                u: vec![128; 64],
                v: vec![128; 64],
            },
        });
        q.store_frame(20, 0x1000_4000, pic2);
        let hit2 = q.lookup_for_vic(&mut bound, 0x1000_4000).unwrap();
        assert_eq!(bound, Some(20));
        assert_eq!(hit2.submission_id, 2);
    }
}
