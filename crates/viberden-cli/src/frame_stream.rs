//! Loopback-only TCP frame, telemetry, & live input transport (`--frame-tcp` / `--input-tcp`)
//! compatible with `front-gui`.
//!
//! Wire framing (little-endian):
//! - Outbound `VRFR` (36-byte header + `width * height * 4` RGBA bytes):
//!   `magic[4] = b"VRFR"`, `width: u32`, `height: u32`, `frame_index: u64`, `steps: u64`,
//!   `draws_3d: u32`, `clears_3d: u32`.
//! - Outbound `VRTM` (36-byte header, 0 payload bytes):
//!   same 36-byte layout with `magic[4] = b"VRTM"` for zero-pixel telemetry under `--present-hwnd`.
//! - Inbound `VRIN` (28 bytes):
//!   `magic[4] = b"VRIN"`, `buttons: u64`, `left_x: i32`, `left_y: i32`, `right_x: i32`, `right_y: i32`.
//! - Inbound `VRKB` (44 bytes):
//!   `magic[4] = b"VRKB"`, `modifier: u64`, `keys: [u64; 4]`.
//! - Outbound `VRSH` (36 bytes): `magic[4] = b"VRSH"`, `building: u32`, `built: u64`, zeros.
//! - Outbound `VRFW` (36 bytes): `magic[4] = b"VRFW"`, `missing: u32` (`FirmwareGaps` bits),
//!   `has_firmware: u32`, zeros.
//! - Outbound `VRSP` (36 bytes): `magic[4] = b"VRSP"`, `work: u32` (`0` nothing, `1` saving, `2` loading
//!   a save state), `done: u32` and `all: u32` blocks, zeros.
//! - Inbound `VRLC`: see [`viberden_session::LiveControl`].

use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use viberden_gpu_core::maxwell::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, block_linear_footprint_bytes,
    unswizzle_subrect_with_gob_swap,
};
use viberden_hos::{HidInputSample, HidKeyboardSample, PresentedFrameInfo};
use viberden_session::{LIVE_CONTROL_MAGIC, LIVE_CONTROL_PACKET_SIZE};

/// Byte size of an outbound `VRFR` frame header or zero-pixel `VRTM` telemetry packet (`36` bytes).
pub(crate) const VRFR_HEADER_SIZE: usize = 36;
/// Wire magic for zero-pixel `VRTM` telemetry packets sent over `--input-tcp`.
pub(crate) const VRTM_MAGIC: [u8; 4] = *b"VRTM";
/// Wire magic for 36-byte zero-pixel `VRRT` display-rate packets (`target_fps`, `swap_interval`,
/// `refresh_hz`) sent whenever the guest's presentation interval changes.
pub(crate) const VRRT_MAGIC: [u8; 4] = *b"VRRT";
/// Byte size of an inbound `VRIN` controller packet (`28` bytes).
pub(crate) const VRIN_PACKET_SIZE: usize = 28;
/// Byte size of an inbound `VRKB` keyboard packet (`44` bytes).
pub(crate) const VRKB_PACKET_SIZE: usize = 44;
/// Byte size of an inbound `VRAU` live audio volume/mute packet (`8` bytes).
pub(crate) const VRAU_PACKET_SIZE: usize = 8;
/// Wire magic for 36-byte zero-pixel `VRSH` shader build packets (`building: u32`, `built: u64`).
pub(crate) const VRSH_MAGIC: [u8; 4] = *b"VRSH";
/// Wire magic for 36-byte zero-pixel `VRVM` VRAM usage packets (`used_bytes: u64`, `free_bytes: u64`).
pub(crate) const VRVM_MAGIC: [u8; 4] = *b"VRVM";

/// Encodes a zero-pixel `VRSH` packet in little-endian wire format.
#[must_use]
pub(crate) fn encode_vrsh(builds: viberden_gpu_vk::ShaderBuildSnapshot) -> [u8; VRFR_HEADER_SIZE] {
    let mut out = [0u8; VRFR_HEADER_SIZE];
    out[0..4].copy_from_slice(&VRSH_MAGIC);
    out[4..8].copy_from_slice(&builds.building.to_le_bytes());
    out[8..16].copy_from_slice(&builds.built.to_le_bytes());
    out
}

/// Encodes a zero-pixel `VRVM` VRAM usage packet in little-endian wire format.
#[must_use]
pub(crate) fn encode_vrvm(vram: viberden_gpu_vk::VramUsageSnapshot) -> [u8; VRFR_HEADER_SIZE] {
    let mut out = [0u8; VRFR_HEADER_SIZE];
    out[0..4].copy_from_slice(&VRVM_MAGIC);
    out[4..12].copy_from_slice(&vram.used_bytes.to_le_bytes());
    out[12..20].copy_from_slice(&vram.free_bytes.to_le_bytes());
    out
}

/// Encodes a `VRFW` packet: what the title missed of the firmware, and whether there is one.
#[must_use]
pub(crate) fn encode_vrfw(missing: u32, has_firmware: bool) -> [u8; VRFR_HEADER_SIZE] {
    let mut out = [0u8; VRFR_HEADER_SIZE];
    out[0..4].copy_from_slice(b"VRFW");
    out[4..8].copy_from_slice(&missing.to_le_bytes());
    out[8..12].copy_from_slice(&u32::from(has_firmware).to_le_bytes());
    out
}

/// Encodes a `VRSP` packet: how far a save state is.
#[must_use]
pub(crate) fn encode_vrsp(step: crate::save_state::StateStep) -> [u8; VRFR_HEADER_SIZE] {
    use crate::save_state::StateWork;
    let work: u32 = match step.work {
        StateWork::Nothing => 0,
        StateWork::Saving => 1,
        StateWork::Loading => 2,
    };
    let mut out = [0u8; VRFR_HEADER_SIZE];
    out[0..4].copy_from_slice(b"VRSP");
    out[4..8].copy_from_slice(&work.to_le_bytes());
    out[8..12].copy_from_slice(&step.done.to_le_bytes());
    out[12..16].copy_from_slice(&step.all.to_le_bytes());
    out
}

/// Tegra X1 block-linear log2 block height used by Switch VI display layers (`16` GOBs = `128` rows).
pub(crate) const SWITCH_DISPLAY_BLOCK_HEIGHT_LOG2: u8 = 4;
/// Maximum accepted presented framebuffer width in pixels (`3840`).
pub(crate) const MAX_FRAME_WIDTH: u32 = 3840;
/// Maximum accepted presented framebuffer height in pixels (`2160`).
pub(crate) const MAX_FRAME_HEIGHT: u32 = 2160;
/// Maximum accepted tiled framebuffer byte size (`32 MiB`).
pub(crate) const MAX_TILED_FRAME_BYTES: usize = 32 * 1024 * 1024;
/// Bounded wall-clock budget for a single non-blocking `VRFR` frame write (`25 ms`).
pub(crate) const FRAME_WRITE_BUDGET: Duration = Duration::from_millis(25);

/// Android/HOS pixel format: `RGBA_8888` (`1`).
pub(crate) const PIXEL_FORMAT_RGBA8888: u32 = 1;
/// Android/HOS pixel format: `RGBX_8888` (`2`).
pub(crate) const PIXEL_FORMAT_RGBX8888: u32 = 2;
/// Android/HOS pixel format: `RGB_565` (`4`, used by `libnx` console framebuffers).
pub(crate) const PIXEL_FORMAT_RGB565: u32 = 4;
/// Android/HOS pixel format: `BGRA_8888` (`5`).
pub(crate) const PIXEL_FORMAT_BGRA8888: u32 = 5;
/// Android/HOS pixel format: `RGBA_1010102` (`43`, Switch 2 HDR / 10-bit swapchain).
pub(crate) const PIXEL_FORMAT_RGBA1010102: u32 = 43;

/// Android `BufferTransformFlags`: horizontal flip (`0x01`).
pub(crate) const TRANSFORM_FLIP_H: u32 = 0x01;
/// Android `BufferTransformFlags`: vertical flip (`0x02`).
pub(crate) const TRANSFORM_FLIP_V: u32 = 0x02;
const TRANSFORM_SUPPORTED_MASK: u32 = TRANSFORM_FLIP_H | TRANSFORM_FLIP_V;

const MAX_INBOUND_RING_BYTES: usize = 4096;
type LiveControlPacket = [u8; LIVE_CONTROL_PACKET_SIZE];
const MAX_INBOUND_BYTES_PER_POLL: usize = MAX_INBOUND_RING_BYTES;

/// Outbound `VRFR` / `VRTM` frame metadata header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct FrameStreamHeader {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) frame_index: u64,
    pub(crate) steps: u64,
    pub(crate) draws_3d: u32,
    pub(crate) clears_3d: u32,
}

impl FrameStreamHeader {
    /// Encodes a 36-byte zero-pixel `VRTM` telemetry packet in little-endian wire format.
    #[must_use]
    pub(crate) fn encode_vrtm(self) -> [u8; VRFR_HEADER_SIZE] {
        encode_header_with_magic(VRTM_MAGIC, self)
    }
}

/// Outbound 36-byte zero-pixel `VRRT` display-rate metadata packet (`target_fps`, `swap_interval`,
/// `refresh_hz`) emitted when a guest first presents or switches between 30/60/120 FPS modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DisplayRatePacket {
    pub(crate) target_fps: u32,
    pub(crate) swap_interval: u32,
    pub(crate) refresh_hz: u32,
}

impl DisplayRatePacket {
    /// Derives a display-rate packet from a presented VI / `IVi2Session` frame descriptor.
    #[must_use]
    pub(crate) const fn from_frame_info(info: PresentedFrameInfo) -> Self {
        let refresh_hz = if info.refresh_hz == 0 {
            60
        } else {
            info.refresh_hz
        };
        let swap_interval = if info.swap_interval == 0 {
            1
        } else if info.swap_interval > 4 {
            4
        } else {
            info.swap_interval
        };
        Self {
            target_fps: info.target_fps(),
            swap_interval,
            refresh_hz,
        }
    }

    /// Encodes a 36-byte zero-pixel `VRRT` packet in little-endian wire format.
    #[must_use]
    pub(crate) fn encode_vrrt(self) -> [u8; VRFR_HEADER_SIZE] {
        let mut out = [0_u8; VRFR_HEADER_SIZE];
        out[0..4].copy_from_slice(&VRRT_MAGIC);
        out[4..8].copy_from_slice(&self.target_fps.to_le_bytes());
        out[8..12].copy_from_slice(&self.swap_interval.to_le_bytes());
        out[12..16].copy_from_slice(&self.refresh_hz.to_le_bytes());
        out
    }
}

/// Decoded inbound control/input packet from `front-gui`.
/// Live host audio volume/mute update delivered over an inbound `VRAU` packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LiveAudioControl {
    /// Master volume percentage (`0..=200`).
    pub(crate) volume_percent: u16,
    /// When `true`, mutes playback while preserving `volume_percent`.
    pub(crate) muted: bool,
}

impl LiveAudioControl {
    /// Linear master gain (`0.0..=2.0`) to apply to `HostAudioMixer`.
    #[must_use]
    pub(crate) fn effective_gain(self) -> f32 {
        if self.muted {
            0.0
        } else {
            f32::from(
                self.volume_percent
                    .min(viberden_audio_host::MAX_MASTER_VOLUME_PERCENT),
            ) / 100.0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InboundInputPacket {
    Npad(HidInputSample),
    Keyboard(HidKeyboardSample),
    Audio(LiveAudioControl),
}

/// Outcome of a bounded non-blocking `VRFR` frame write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FrameSendOutcome {
    /// Complete header and RGBA payload were written to the socket.
    Sent,
    /// Socket stayed backpressured (`WouldBlock`) before writing any byte; frame dropped cleanly.
    DroppedBackpressure,
}

/// Reusable scratch buffers for zero-steady-state-allocation VI framebuffer decoding.
#[derive(Debug, Default)]
pub(crate) struct FrameDecodeScratch {
    #[cfg(test)]
    pub(crate) tiled: Vec<u8>,
    pub(crate) linear: Vec<u8>,
    pub(crate) rgba: Vec<u8>,
}

#[must_use]
const fn effective_pixel_format(info: PresentedFrameInfo) -> Option<u32> {
    let raw = if info.external_format != 0 {
        info.external_format
    } else {
        info.format
    };
    match raw {
        PIXEL_FORMAT_RGBA8888
        | PIXEL_FORMAT_RGBX8888
        | PIXEL_FORMAT_RGB565
        | PIXEL_FORMAT_BGRA8888
        | PIXEL_FORMAT_RGBA1010102 => Some(raw),
        _ => None,
    }
}

#[must_use]
const fn pixel_format_bpp(pixel_format: u32) -> Option<u32> {
    match pixel_format {
        PIXEL_FORMAT_RGB565 => Some(2),
        PIXEL_FORMAT_RGBA8888
        | PIXEL_FORMAT_RGBX8888
        | PIXEL_FORMAT_BGRA8888
        | PIXEL_FORMAT_RGBA1010102 => Some(4),
        _ => None,
    }
}

#[must_use]
fn validate_crop_rect(width: u32, height: u32, crop: [i32; 4]) -> Option<(usize, usize, u32, u32)> {
    if crop == [0, 0, 0, 0] {
        return Some((0, 0, width, height));
    }
    let [left, top, right, bottom] = crop;
    let crop_x = usize::try_from(left).ok()?;
    let crop_y = usize::try_from(top).ok()?;
    let width_i32 = i32::try_from(width).ok()?;
    let height_i32 = i32::try_from(height).ok()?;
    if right <= left || bottom <= top || right > width_i32 || bottom > height_i32 {
        return None;
    }
    let out_w = u32::try_from(right.checked_sub(left)?).ok()?;
    let out_h = u32::try_from(bottom.checked_sub(top)?).ok()?;
    Some((crop_x, crop_y, out_w, out_h))
}

/// Validates [`PresentedFrameInfo`] bounds/format/transform/crop and computes the Tegra X1
/// block-linear tiled framebuffer footprint in bytes. Returns `None` (fail closed) on any invalid
/// or unsupported descriptor.
#[must_use]
pub(crate) fn presented_frame_tiled_size(info: PresentedFrameInfo) -> Option<usize> {
    if info.width == 0
        || info.width > MAX_FRAME_WIDTH
        || info.height == 0
        || info.height > MAX_FRAME_HEIGHT
        || info.stride < info.width
    {
        return None;
    }
    let fmt = effective_pixel_format(info)?;
    let bpp = pixel_format_bpp(fmt)?;
    if (info.transform & !TRANSFORM_SUPPORTED_MASK) != 0 {
        return None;
    }
    let _ = validate_crop_rect(info.width, info.height, info.crop)?;
    let stride_bytes = info.stride.checked_mul(bpp)?;
    let footprint = block_linear_footprint_bytes(
        stride_bytes,
        info.height,
        1,
        SWITCH_DISPLAY_BLOCK_HEIGHT_LOG2,
        0,
    )
    .ok()?;
    let tiled_size = usize::try_from(footprint.get()).ok()?;
    (tiled_size <= MAX_TILED_FRAME_BYTES).then_some(tiled_size)
}

/// Normalizes a tightly-packed linear `width x height` 32-bpp framebuffer into RGBA8888 inside
/// `out` (reusing its capacity), applying `crop`, `FlipH` (`0x01`), `FlipV` (`0x02`), and channel
/// conversion. Returns `None` (fail closed) on unsupported formats, transforms, or bad geometry.
#[must_use]
pub(crate) fn normalize_linear_to_rgba8_into(
    linear: &[u8],
    width: u32,
    height: u32,
    pixel_format: u32,
    transform: u32,
    crop: [i32; 4],
    out: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    if width == 0
        || width > MAX_FRAME_WIDTH
        || height == 0
        || height > MAX_FRAME_HEIGHT
        || (transform & !TRANSFORM_SUPPORTED_MASK) != 0
    {
        return None;
    }
    let src_bpp = usize::try_from(pixel_format_bpp(pixel_format)?).ok()?;
    let width_usize = usize::try_from(width).ok()?;
    let height_usize = usize::try_from(height).ok()?;
    let expected_in = width_usize
        .checked_mul(height_usize)?
        .checked_mul(src_bpp)?;
    if linear.len() < expected_in {
        return None;
    }
    let (crop_x, crop_y, out_w, out_h) = validate_crop_rect(width, height, crop)?;
    let out_width = usize::try_from(out_w).ok()?;
    let out_height = usize::try_from(out_h).ok()?;
    let out_len = out_width.checked_mul(out_height)?.checked_mul(4)?;
    out.resize(out_len, 0);

    let flip_h = (transform & TRANSFORM_FLIP_H) != 0;
    let flip_v = (transform & TRANSFORM_FLIP_V) != 0;
    let row_bytes = out_width.checked_mul(4)?;
    let src_row_bytes = out_width.checked_mul(src_bpp)?;
    for (dst_y, dst_row) in out.chunks_exact_mut(row_bytes).enumerate() {
        let rel_y = if flip_v {
            out_height.checked_sub(1)?.checked_sub(dst_y)?
        } else {
            dst_y
        };
        let src_off = crop_y
            .checked_add(rel_y)?
            .checked_mul(width_usize)?
            .checked_add(crop_x)?
            .checked_mul(src_bpp)?;
        let src_row = linear.get(src_off..src_off.checked_add(src_row_bytes)?)?;
        if pixel_format == PIXEL_FORMAT_RGB565 {
            let (pixels, _) = dst_row.as_chunks_mut::<4>();
            let (src_pxs, _) = src_row.as_chunks::<2>();
            for (dst_px, &[lo, hi]) in pixels.iter_mut().zip(src_pxs.iter()) {
                let raw = u16::from_le_bytes([lo, hi]);
                let [r5, _] = (raw.wrapping_shr(11) & 0x1F).to_le_bytes();
                let [g6, _] = (raw.wrapping_shr(5) & 0x3F).to_le_bytes();
                let [b5, _] = (raw & 0x1F).to_le_bytes();
                let r = r5.wrapping_shl(3) | r5.wrapping_shr(2);
                let g = g6.wrapping_shl(2) | g6.wrapping_shr(4);
                let b = b5.wrapping_shl(3) | b5.wrapping_shr(2);
                *dst_px = [r, g, b, 0xFF];
            }
            if flip_h {
                pixels.reverse();
            }
            continue;
        }
        dst_row.copy_from_slice(src_row);
        let (pixels, _) = dst_row.as_chunks_mut::<4>();
        if flip_h {
            pixels.reverse();
        }
        match pixel_format {
            PIXEL_FORMAT_RGBX8888 => pixels.iter_mut().for_each(|px| px[3] = 0xFF),
            PIXEL_FORMAT_BGRA8888 => pixels.iter_mut().for_each(|px| px.swap(0, 2)),
            PIXEL_FORMAT_RGBA1010102 => {
                for px in pixels {
                    let word = u32::from_le_bytes(*px);
                    let r =
                        u8::try_from((word & 0x3FF).saturating_mul(255).saturating_add(511) / 1023)
                            .unwrap_or(0);
                    let g = u8::try_from(
                        ((word >> 10) & 0x3FF)
                            .saturating_mul(255)
                            .saturating_add(511)
                            / 1023,
                    )
                    .unwrap_or(0);
                    let b = u8::try_from(
                        ((word >> 20) & 0x3FF)
                            .saturating_mul(255)
                            .saturating_add(511)
                            / 1023,
                    )
                    .unwrap_or(0);
                    let a = match (word >> 30) & 0x3 {
                        0 => 0,
                        1 => 85,
                        2 => 170,
                        _ => 255,
                    };
                    *px = [r, g, b, a];
                }
            }
            _ => {}
        }
    }
    Some((out_w, out_h))
}

/// Normalizes a tightly-packed linear `width x height` 32-bpp framebuffer into a newly allocated
/// RGBA8888 `Vec<u8>`.
#[cfg(test)]
#[must_use]
pub(crate) fn normalize_linear_to_rgba8(
    linear: &[u8],
    width: u32,
    height: u32,
    pixel_format: u32,
    transform: u32,
    crop: [i32; 4],
) -> Option<(u32, u32, Vec<u8>)> {
    let mut out = Vec::new();
    let (out_w, out_h) = normalize_linear_to_rgba8_into(
        linear,
        width,
        height,
        pixel_format,
        transform,
        crop,
        &mut out,
    )?;
    Some((out_w, out_h, out))
}

/// Unswizzles a Tegra block-linear Switch display framebuffer (`block_height_log2 = 4`) into
/// reusable `linear` and `rgba` scratch buffers with crop and `FlipH`/`FlipV` applied.
///
/// Set `turing_gob_swap` to `true` on Switch 2 (`T239` / Turing+ GOB bit-5/6 layout).
#[must_use]
pub(crate) fn decode_presented_rgba8_with_gob_swap_into(
    info: PresentedFrameInfo,
    tiled_bytes: &[u8],
    turing_gob_swap: bool,
    linear: &mut Vec<u8>,
    rgba: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    let tiled_size = presented_frame_tiled_size(info)?;
    if tiled_bytes.len() < tiled_size {
        return None;
    }
    let pixel_format = effective_pixel_format(info)?;
    let bpp = pixel_format_bpp(pixel_format)?;
    let width_bytes = info.width.checked_mul(bpp)?;
    let stride_bytes = info.stride.checked_mul(bpp)?;
    let linear_len = usize::try_from(width_bytes)
        .ok()?
        .checked_mul(usize::try_from(info.height).ok()?)?;
    linear.resize(linear_len, 0);
    let rect = BlockLinearSubrect {
        surface: BlockLinearSurfaceDesc {
            width_bytes: stride_bytes,
            height: info.height,
            depth: 1,
            block_height_log2: SWITCH_DISPLAY_BLOCK_HEIGHT_LOG2,
            block_depth_log2: 0,
        },
        origin_x_bytes: 0,
        origin_y: 0,
        origin_z: 0,
        extent_x_bytes: width_bytes,
        num_lines: info.height,
        pitch_linear: width_bytes,
        reverse_linear_rows: false,
    };
    unswizzle_subrect_with_gob_swap(
        linear,
        tiled_bytes.get(..tiled_size)?,
        rect,
        turing_gob_swap,
    )
    .ok()?;
    normalize_linear_to_rgba8_into(
        linear,
        info.width,
        info.height,
        pixel_format,
        info.transform,
        info.crop,
        rgba,
    )
}

/// Unswizzles a Tegra X1 block-linear Switch display framebuffer (`block_height_log2 = 4`) into
/// reusable `linear` and `rgba` scratch buffers with crop and `FlipH`/`FlipV` applied.
#[cfg(test)]
#[must_use]
pub(crate) fn decode_presented_rgba8_into(
    info: PresentedFrameInfo,
    tiled_bytes: &[u8],
    linear: &mut Vec<u8>,
    rgba: &mut Vec<u8>,
) -> Option<(u32, u32)> {
    decode_presented_rgba8_with_gob_swap_into(info, tiled_bytes, false, linear, rgba)
}

/// Unswizzles a Tegra X1 block-linear Switch display framebuffer (`block_height_log2 = 4`) into
/// a freshly allocated RGBA8888 `Vec<u8>`.
#[cfg(test)]
#[must_use]
pub(crate) fn decode_presented_rgba8(
    info: PresentedFrameInfo,
    tiled_bytes: &[u8],
) -> Option<(u32, u32, Vec<u8>)> {
    let mut linear = Vec::new();
    let mut rgba = Vec::new();
    let (out_w, out_h) = decode_presented_rgba8_into(info, tiled_bytes, &mut linear, &mut rgba)?;
    Some((out_w, out_h, rgba))
}

/// Validates that `raw` parses as a loopback `SocketAddr` (`127.0.0.1:<port>` or `[::1]:<port>`)
/// for the named CLI flag.
pub(crate) fn parse_loopback_addr(raw: &str, flag: &str) -> Result<SocketAddr, String> {
    let addr: SocketAddr = raw
        .parse()
        .map_err(|_| format!("invalid `{flag}` address `{raw}` (expected loopback ip:port)"))?;
    if !addr.ip().is_loopback() {
        return Err(format!(
            "`{flag}` must use a loopback address (127.0.0.1 or ::1), got `{raw}`"
        ));
    }
    Ok(addr)
}

/// Validates that `raw` parses as a loopback `SocketAddr` (`127.0.0.1:<port>` or `[::1]:<port>`).
pub(crate) fn parse_loopback_frame_addr(raw: &str) -> Result<SocketAddr, String> {
    parse_loopback_addr(raw, "--frame-tcp")
}

#[must_use]
fn encode_header_with_magic(magic: [u8; 4], hdr: FrameStreamHeader) -> [u8; VRFR_HEADER_SIZE] {
    let mut out = [0_u8; VRFR_HEADER_SIZE];
    out[0..4].copy_from_slice(&magic);
    out[4..8].copy_from_slice(&hdr.width.to_le_bytes());
    out[8..12].copy_from_slice(&hdr.height.to_le_bytes());
    out[12..20].copy_from_slice(&hdr.frame_index.to_le_bytes());
    out[20..28].copy_from_slice(&hdr.steps.to_le_bytes());
    out[28..32].copy_from_slice(&hdr.draws_3d.to_le_bytes());
    out[32..36].copy_from_slice(&hdr.clears_3d.to_le_bytes());
    out
}

/// Encodes a 36-byte `VRFR` header in little-endian wire format.
#[must_use]
pub(crate) fn encode_vrfr_header(hdr: FrameStreamHeader) -> [u8; VRFR_HEADER_SIZE] {
    encode_header_with_magic(*b"VRFR", hdr)
}

/// Decodes a 28-byte `VRIN` packet into [`HidInputSample`].
#[must_use]
pub(crate) fn decode_vrin_packet(bytes: &[u8]) -> Option<HidInputSample> {
    if bytes.len() < VRIN_PACKET_SIZE || bytes.get(0..4) != Some(b"VRIN".as_slice()) {
        return None;
    }
    Some(HidInputSample {
        buttons: u64::from_le_bytes(bytes.get(4..12)?.try_into().ok()?),
        left_x: i32::from_le_bytes(bytes.get(12..16)?.try_into().ok()?),
        left_y: i32::from_le_bytes(bytes.get(16..20)?.try_into().ok()?),
        right_x: i32::from_le_bytes(bytes.get(20..24)?.try_into().ok()?),
        right_y: i32::from_le_bytes(bytes.get(24..28)?.try_into().ok()?),
    })
}

/// Decodes a 44-byte `VRKB` packet into [`HidKeyboardSample`].
#[must_use]
pub(crate) fn decode_vrkb_packet(bytes: &[u8]) -> Option<HidKeyboardSample> {
    if bytes.len() < VRKB_PACKET_SIZE || bytes.get(0..4) != Some(b"VRKB".as_slice()) {
        return None;
    }
    let modifier = u64::from_le_bytes(bytes.get(4..12)?.try_into().ok()?);
    let keys = [
        u64::from_le_bytes(bytes.get(12..20)?.try_into().ok()?),
        u64::from_le_bytes(bytes.get(20..28)?.try_into().ok()?),
        u64::from_le_bytes(bytes.get(28..36)?.try_into().ok()?),
        u64::from_le_bytes(bytes.get(36..44)?.try_into().ok()?),
    ];
    Some(HidKeyboardSample { modifier, keys })
}

/// Decodes an 8-byte `VRAU` live audio control packet (`b"VRAU"`, `volume_percent: u16 LE`,
/// `muted: u8`, `reserved: u8`).
#[must_use]
pub(crate) fn decode_vrau_packet(bytes: &[u8]) -> Option<LiveAudioControl> {
    if bytes.len() < VRAU_PACKET_SIZE || bytes.get(0..4) != Some(b"VRAU".as_slice()) {
        return None;
    }
    let volume_percent = u16::from_le_bytes(bytes.get(4..6)?.try_into().ok()?)
        .min(viberden_audio_host::MAX_MASTER_VOLUME_PERCENT);
    let muted = *bytes.get(6)? != 0;
    Some(LiveAudioControl {
        volume_percent,
        muted,
    })
}

/// Writes as much of `bytes` as `budget` allows and returns how much went out.
///
/// With `give_up_untouched` a peer that accepts nothing is not waited for.
fn write_within_budget<W: Write>(
    writer: &mut W,
    bytes: &[u8],
    budget: Duration,
    give_up_untouched: bool,
) -> Result<usize, (io::Error, String)> {
    let started = Instant::now();
    let mut written = 0_usize;
    while let Some(rest) = bytes.get(written..).filter(|rest| !rest.is_empty()) {
        match writer.write(rest) {
            Ok(0) => {
                return Err((
                    io::Error::new(io::ErrorKind::WriteZero, "VRFR write returned 0 bytes"),
                    String::from("peer closed during VRFR write"),
                ));
            }
            Ok(n) => written = written.saturating_add(n),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                if started.elapsed() >= budget {
                    break;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                if (written == 0 && give_up_untouched) || started.elapsed() >= budget {
                    break;
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(err) => {
                let reason = format!("VRFR write error: {err}");
                return Err((err, reason));
            }
        }
    }
    Ok(written)
}

/// Sends one frame, or drops it whole when the peer is busy.
///
/// A peer that stalls halfway through a frame keeps its connection: the rest waits in `tail` and goes
/// out before any later frame, so a slow window skips frames instead of freezing for good.
fn write_frame_nonblocking<W: Write>(
    writer: &mut W,
    tail: &mut Vec<u8>,
    header_bytes: &[u8; VRFR_HEADER_SIZE],
    rgba: &[u8],
    budget: Duration,
) -> Result<FrameSendOutcome, (io::Error, String)> {
    if !tail.is_empty() {
        let written = write_within_budget(writer, tail, budget, true)?;
        tail.drain(..written.min(tail.len()));
        if !tail.is_empty() {
            return Ok(FrameSendOutcome::DroppedBackpressure);
        }
    }
    let header_written = write_within_budget(writer, header_bytes, budget, true)?;
    if header_written == 0 {
        return Ok(FrameSendOutcome::DroppedBackpressure);
    }
    let rgba_written = if header_written == header_bytes.len() {
        write_within_budget(writer, rgba, budget, false)?
    } else {
        0
    };
    tail.extend_from_slice(header_bytes.get(header_written..).unwrap_or(&[]));
    tail.extend_from_slice(rgba.get(rgba_written..).unwrap_or(&[]));
    Ok(FrameSendOutcome::Sent)
}

fn drain_rx_nonblocking<R: Read>(
    reader: &mut R,
    max_bytes: usize,
    mut on_bytes: impl FnMut(&[u8]),
) -> Option<String> {
    let mut tmp = [0_u8; 512];
    let mut total_read = 0_usize;
    while total_read < max_bytes {
        let cap = max_bytes.saturating_sub(total_read).min(tmp.len());
        let buf = tmp.get_mut(..cap)?;
        match reader.read(buf) {
            Ok(0) => return Some(String::from("peer closed connection (EOF)")),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return None,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Some(format!("poll_inputs read error: {err}")),
            Ok(n) => {
                total_read = total_read.saturating_add(n);
                if let Some(chunk) = tmp.get(..n) {
                    on_bytes(chunk);
                }
            }
        }
    }
    None
}

#[derive(Debug, Default)]
struct DisconnectDetail {
    disconnect_events: u64,
    disconnect_reason: Option<String>,
}

/// Shared disconnect state coordinated between [`FrameStreamInputReader`] (guest thread) and
/// [`FrameStreamWriter`] (background presenter thread).
#[derive(Debug, Default)]
struct StreamDisconnectState {
    disconnected: AtomicBool,
    detail: Mutex<DisconnectDetail>,
}

impl StreamDisconnectState {
    fn is_disconnected(&self) -> bool {
        self.disconnected.load(Ordering::Acquire)
    }

    fn mark_disconnected(&self, reason: impl Into<String>) {
        if !self.disconnected.swap(true, Ordering::AcqRel)
            && let Ok(mut guard) = self.detail.lock()
        {
            guard.disconnect_events = guard.disconnect_events.saturating_add(1);
            guard.disconnect_reason = Some(reason.into());
        }
    }

    fn disconnect_events(&self) -> u64 {
        self.detail.lock().map_or(0, |g| g.disconnect_events)
    }

    fn disconnect_reason(&self) -> Option<String> {
        self.detail
            .lock()
            .ok()
            .and_then(|g| g.disconnect_reason.clone())
    }
}

/// Non-blocking inbound `VRIN` / `VRKB` / `VRAU` reader half of a split [`FrameStreamClient`].
pub(crate) struct FrameStreamInputReader {
    stream: TcpStream,
    rx_buf: Vec<u8>,
    latest_npad: Option<HidInputSample>,
    latest_keyboard: Option<HidKeyboardSample>,
    pending_audio: Option<LiveAudioControl>,
    pending_live: Option<LiveControlPacket>,
    disconnect: Arc<StreamDisconnectState>,
}

impl FrameStreamInputReader {
    fn clear_on_disconnect(&mut self) {
        self.latest_npad = None;
        self.latest_keyboard = None;
        self.pending_audio = None;
        self.pending_live = None;
        self.rx_buf.clear();
    }

    fn mark_disconnected(&mut self, reason: impl Into<String>) {
        self.disconnect.mark_disconnected(reason);
        self.clear_on_disconnect();
    }

    /// Drains any available `VRIN` / `VRKB` / `VRAU` packets without blocking (bounded per poll by
    /// [`MAX_INBOUND_BYTES_PER_POLL`]) and returns decoded updates.
    pub(crate) fn poll_inputs(&mut self) -> Vec<InboundInputPacket> {
        if self.disconnect.is_disconnected() {
            self.clear_on_disconnect();
            return Vec::new();
        }
        match FrameStreamClient::poll_inputs_from_reader_with_audio(
            &mut self.stream,
            &mut self.rx_buf,
            &mut self.latest_npad,
            &mut self.latest_keyboard,
            &mut self.pending_audio,
            &mut self.pending_live,
        ) {
            Ok(out) => out,
            Err(reason) => {
                self.mark_disconnected(reason);
                Vec::new()
            }
        }
    }

    /// Takes the latest pending `VRAU` live audio volume/mute update, if any arrived since the
    /// last call.
    #[must_use]
    pub(crate) fn take_pending_audio(&mut self) -> Option<LiveAudioControl> {
        if self.disconnect.is_disconnected() {
            return None;
        }
        self.pending_audio.take()
    }

    /// Takes the latest live control packet, still undecoded so its reader reports a refused one.
    #[must_use]
    pub(crate) fn take_pending_live(&mut self) -> Option<LiveControlPacket> {
        if self.disconnect.is_disconnected() {
            return None;
        }
        self.pending_live.take()
    }

    /// Returns the most recent `VRIN` sample received, or `None` once disconnected.
    #[must_use]
    pub(crate) fn latest_npad(&self) -> Option<HidInputSample> {
        if self.disconnect.is_disconnected() {
            return None;
        }
        self.latest_npad
    }

    /// Returns the most recent `VRKB` keyboard sample received, or `None` once disconnected.
    #[must_use]
    pub(crate) fn latest_keyboard(&self) -> Option<HidKeyboardSample> {
        if self.disconnect.is_disconnected() {
            return None;
        }
        self.latest_keyboard
    }

    /// Returns `true` if either half of the TCP stream has been marked disconnected.
    #[must_use]
    pub(crate) fn is_disconnected(&self) -> bool {
        self.disconnect.is_disconnected()
    }

    /// Returns the number of disconnect transitions recorded (`0` or `1`).
    #[must_use]
    pub(crate) fn disconnect_events(&self) -> u64 {
        self.disconnect.disconnect_events()
    }

    /// Returns the recorded disconnect reason, if disconnected.
    #[must_use]
    pub(crate) fn disconnect_reason(&self) -> Option<String> {
        self.disconnect.disconnect_reason()
    }
}

/// Non-blocking outbound `VRFR` frame writer half of a split [`FrameStreamClient`], designed to
/// live exclusively on the background presenter thread.
pub(crate) struct FrameStreamWriter {
    stream: TcpStream,
    /// Rest of the last frame the peer has not accepted yet.
    tx_tail: Vec<u8>,
    disconnect: Arc<StreamDisconnectState>,
    frames_sent: u64,
    frames_dropped: u64,
    send_errors: u64,
}

impl FrameStreamWriter {
    fn record_send_result(
        &mut self,
        res: Result<FrameSendOutcome, (io::Error, String)>,
    ) -> Result<FrameSendOutcome, io::Error> {
        match res {
            Ok(FrameSendOutcome::Sent) => {
                self.frames_sent = self.frames_sent.saturating_add(1);
                Ok(FrameSendOutcome::Sent)
            }
            Ok(FrameSendOutcome::DroppedBackpressure) => {
                self.frames_dropped = self.frames_dropped.saturating_add(1);
                Ok(FrameSendOutcome::DroppedBackpressure)
            }
            Err((err, reason)) => {
                let _ = self.stream.shutdown(Shutdown::Both);
                self.disconnect.mark_disconnected(reason);
                self.send_errors = self.send_errors.saturating_add(1);
                Err(err)
            }
        }
    }

    /// Sends a `VRFR` header + RGBA payload using strictly non-blocking writes bounded by
    /// [`FRAME_WRITE_BUDGET`]. Drops the frame cleanly while the peer is backpressured; disconnects
    /// only on a transport error.
    pub(crate) fn send_frame(
        &mut self,
        hdr: FrameStreamHeader,
        rgba: &[u8],
    ) -> Result<FrameSendOutcome, io::Error> {
        if self.disconnect.is_disconnected() {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "frame-tcp disconnected",
            ));
        }
        let expected = usize::try_from(hdr.width)
            .ok()
            .and_then(|w| w.checked_mul(usize::try_from(hdr.height).ok()?))
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "frame size overflow"))?;
        if rgba.len() != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "rgba payload length mismatch",
            ));
        }
        let header_bytes = encode_vrfr_header(hdr);
        let res = write_frame_nonblocking(
            &mut self.stream,
            &mut self.tx_tail,
            &header_bytes,
            rgba,
            FRAME_WRITE_BUDGET,
        );
        self.record_send_result(res)
    }

    /// Sends a 36-byte zero-pixel `VRTM` telemetry header using non-blocking writes bounded by
    /// [`FRAME_WRITE_BUDGET`]. Returns `true` when the packet was accepted by the socket.
    pub(crate) fn send_telemetry(&mut self, header: FrameStreamHeader) -> bool {
        if self.disconnect.is_disconnected() {
            return false;
        }
        let header_bytes = header.encode_vrtm();
        let res = write_frame_nonblocking(
            &mut self.stream,
            &mut self.tx_tail,
            &header_bytes,
            &[],
            FRAME_WRITE_BUDGET,
        );
        matches!(self.record_send_result(res), Ok(FrameSendOutcome::Sent))
    }

    /// Sends a 36-byte zero-pixel `VRRT` display-rate metadata packet without incrementing
    /// `frames_sent`. Returns `true` when the packet was accepted by the socket.
    pub(crate) fn send_rate(&mut self, rate: DisplayRatePacket) -> bool {
        if self.disconnect.is_disconnected() {
            return false;
        }
        self.send_metadata(&rate.encode_vrrt())
    }

    /// Sends a `VRSH` shader build packet. Returns `true` when the socket accepted it.
    pub(crate) fn send_shader_builds(
        &mut self,
        builds: viberden_gpu_vk::ShaderBuildSnapshot,
    ) -> bool {
        if self.disconnect.is_disconnected() {
            return false;
        }
        self.send_metadata(&encode_vrsh(builds))
    }

    /// Sends a `VRVM` VRAM usage packet. Returns `true` when the socket accepted it.
    pub(crate) fn send_vram_usage(&mut self, vram: viberden_gpu_vk::VramUsageSnapshot) -> bool {
        if self.disconnect.is_disconnected() {
            return false;
        }
        self.send_metadata(&encode_vrvm(vram))
    }

    /// Sends a `VRSP` packet. Returns `true` when the socket accepted it.
    pub(crate) fn send_state_step(&mut self, step: crate::save_state::StateStep) -> bool {
        !self.disconnect.is_disconnected() && self.send_metadata(&encode_vrsp(step))
    }

    /// Sends a `VRFW` packet. Returns `true` when the socket accepted it.
    pub(crate) fn send_firmware_gaps(&mut self, missing: u32, has_firmware: bool) -> bool {
        !self.disconnect.is_disconnected()
            && self.send_metadata(&encode_vrfw(missing, has_firmware))
    }

    fn send_metadata(&mut self, bytes: &[u8; VRFR_HEADER_SIZE]) -> bool {
        match write_frame_nonblocking(
            &mut self.stream,
            &mut self.tx_tail,
            bytes,
            &[],
            FRAME_WRITE_BUDGET,
        ) {
            Ok(FrameSendOutcome::Sent) => true,
            Ok(FrameSendOutcome::DroppedBackpressure) => false,
            Err((_err, reason)) => {
                let _ = self.stream.shutdown(Shutdown::Both);
                self.disconnect.mark_disconnected(reason);
                self.send_errors = self.send_errors.saturating_add(1);
                false
            }
        }
    }

    /// Returns `true` if either half of the TCP stream has been marked disconnected.
    #[must_use]
    pub(crate) fn is_disconnected(&self) -> bool {
        self.disconnect.is_disconnected()
    }

    /// Returns the number of complete `VRFR` frames sent.
    #[must_use]
    pub(crate) const fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    /// Returns the number of `VRFR` frames dropped due to pre-write backpressure.
    #[must_use]
    pub(crate) const fn frames_dropped(&self) -> u64 {
        self.frames_dropped
    }

    /// Returns the number of `VRFR` send errors (partial-write timeout or transport error).
    #[must_use]
    pub(crate) const fn send_errors(&self) -> u64 {
        self.send_errors
    }
}

/// Non-blocking loopback TCP client for streaming `VRFR` frames and receiving `VRIN`/`VRKB`.
pub(crate) struct FrameStreamClient {
    reader: FrameStreamInputReader,
    writer: FrameStreamWriter,
}

impl FrameStreamClient {
    /// Connects to a loopback `front-gui` frame server with a short bounded timeout.
    pub(crate) fn connect(addr: SocketAddr) -> Result<Self, String> {
        Self::connect_for_flag(addr, "--frame-tcp")
    }

    /// Connects to a loopback `front-gui` server for the named CLI transport flag.
    pub(crate) fn connect_for_flag(addr: SocketAddr, flag: &str) -> Result<Self, String> {
        if !addr.ip().is_loopback() {
            return Err(format!("refusing non-loopback `{flag}` address `{addr}`"));
        }
        let rx_stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2))
            .map_err(|e| format!("failed to connect `{flag}` to {addr}: {e}"))?;
        let _ = rx_stream.set_nodelay(true);
        rx_stream
            .set_nonblocking(true)
            .map_err(|e| format!("failed to configure non-blocking `{flag}`: {e}"))?;
        let tx_stream = rx_stream
            .try_clone()
            .map_err(|e| format!("failed to clone `{flag}` socket: {e}"))?;
        let disconnect = Arc::new(StreamDisconnectState::default());
        Ok(Self {
            reader: FrameStreamInputReader {
                stream: rx_stream,
                rx_buf: Vec::with_capacity(256),
                latest_npad: None,
                latest_keyboard: None,
                pending_audio: None,
                pending_live: None,
                disconnect: Arc::clone(&disconnect),
            },
            writer: FrameStreamWriter {
                stream: tx_stream,
                tx_tail: Vec::new(),
                disconnect,
                frames_sent: 0,
                frames_dropped: 0,
                send_errors: 0,
            },
        })
    }

    /// Splits this client into independent inbound-input and outbound-frame halves sharing only
    /// disconnect state, so the guest thread can poll inputs without contending on frame writes.
    pub(crate) fn split(self) -> (FrameStreamInputReader, FrameStreamWriter) {
        (self.reader, self.writer)
    }

    #[cfg(test)]
    fn record_send_result(
        &mut self,
        res: Result<FrameSendOutcome, (io::Error, String)>,
    ) -> Result<FrameSendOutcome, io::Error> {
        self.writer.record_send_result(res)
    }

    /// Sends a `VRFR` header + RGBA payload using strictly non-blocking writes bounded by
    /// [`FRAME_WRITE_BUDGET`]. Drops the frame cleanly while the peer is backpressured; disconnects
    /// only on a transport error.
    #[cfg(test)]
    pub(crate) fn send_frame(
        &mut self,
        hdr: FrameStreamHeader,
        rgba: &[u8],
    ) -> Result<FrameSendOutcome, io::Error> {
        self.writer.send_frame(hdr, rgba)
    }

    fn append_rx_bytes_to(rx_buf: &mut Vec<u8>, chunk: &[u8]) {
        rx_buf.extend_from_slice(chunk);
        let drop_n = rx_buf.len().saturating_sub(MAX_INBOUND_RING_BYTES);
        rx_buf.drain(..drop_n);
    }

    #[cfg(test)]
    fn append_rx_bytes(&mut self, chunk: &[u8]) {
        Self::append_rx_bytes_to(&mut self.reader.rx_buf, chunk);
    }

    fn parse_rx_packets(
        rx_buf: &mut Vec<u8>,
        latest_npad: &mut Option<HidInputSample>,
        latest_keyboard: &mut Option<HidKeyboardSample>,
        pending_audio: &mut Option<LiveAudioControl>,
        pending_live: &mut Option<LiveControlPacket>,
        out: &mut Vec<InboundInputPacket>,
    ) {
        while rx_buf.len() >= 4 {
            let magic = rx_buf.get(0..4);
            if magic == Some(b"VRIN".as_slice()) {
                if rx_buf.len() < VRIN_PACKET_SIZE {
                    break;
                }
                if let Some(sample) = decode_vrin_packet(rx_buf) {
                    *latest_npad = Some(sample);
                    out.push(InboundInputPacket::Npad(sample));
                }
                rx_buf.drain(..VRIN_PACKET_SIZE);
            } else if magic == Some(b"VRKB".as_slice()) {
                if rx_buf.len() < VRKB_PACKET_SIZE {
                    break;
                }
                if let Some(kb) = decode_vrkb_packet(rx_buf) {
                    *latest_keyboard = Some(kb);
                    out.push(InboundInputPacket::Keyboard(kb));
                }
                rx_buf.drain(..VRKB_PACKET_SIZE);
            } else if magic == Some(b"VRAU".as_slice()) {
                if rx_buf.len() < VRAU_PACKET_SIZE {
                    break;
                }
                if let Some(audio) = decode_vrau_packet(rx_buf) {
                    *pending_audio = Some(audio);
                    out.push(InboundInputPacket::Audio(audio));
                }
                rx_buf.drain(..VRAU_PACKET_SIZE);
            } else if magic == Some(LIVE_CONTROL_MAGIC.as_slice()) {
                let Some(packet) = rx_buf.first_chunk::<LIVE_CONTROL_PACKET_SIZE>() else {
                    break;
                };
                *pending_live = Some(*packet);
                rx_buf.drain(..LIVE_CONTROL_PACKET_SIZE);
            } else {
                // Re-sync one byte forward on unknown framing bytes.
                rx_buf.drain(..1);
            }
        }
    }

    #[cfg(test)]
    fn poll_inputs_from_reader<R: Read>(
        reader: &mut R,
        rx_buf: &mut Vec<u8>,
        latest_npad: &mut Option<HidInputSample>,
        latest_keyboard: &mut Option<HidKeyboardSample>,
    ) -> Result<Vec<InboundInputPacket>, String> {
        let mut ignored_audio = None;
        Self::poll_inputs_from_reader_with_audio(
            reader,
            rx_buf,
            latest_npad,
            latest_keyboard,
            &mut ignored_audio,
            &mut None,
        )
    }

    fn poll_inputs_from_reader_with_audio<R: Read>(
        reader: &mut R,
        rx_buf: &mut Vec<u8>,
        latest_npad: &mut Option<HidInputSample>,
        latest_keyboard: &mut Option<HidKeyboardSample>,
        pending_audio: &mut Option<LiveAudioControl>,
        pending_live: &mut Option<LiveControlPacket>,
    ) -> Result<Vec<InboundInputPacket>, String> {
        let mut out = Vec::new();
        if let Some(reason) = drain_rx_nonblocking(reader, MAX_INBOUND_BYTES_PER_POLL, |chunk| {
            // Parse complete packets on every chunk so partial packets carried across
            // polls (at most VRKB_PACKET_SIZE - 1 = 43 B) can never be evicted by the
            // 4096 B ring cap when the next poll fills the per-poll byte budget.
            Self::append_rx_bytes_to(rx_buf, chunk);
            Self::parse_rx_packets(
                rx_buf,
                latest_npad,
                latest_keyboard,
                pending_audio,
                pending_live,
                &mut out,
            );
        }) {
            return Err(reason);
        }
        Ok(out)
    }

    /// Drains any available `VRIN` / `VRKB` packets without blocking (bounded per poll by
    /// [`MAX_INBOUND_BYTES_PER_POLL`]) and returns decoded updates.
    #[cfg(test)]
    pub(crate) fn poll_inputs(&mut self) -> Vec<InboundInputPacket> {
        self.reader.poll_inputs()
    }

    /// Returns the most recent `VRIN` sample received, if any.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn latest_npad(&self) -> Option<HidInputSample> {
        self.reader.latest_npad()
    }

    /// Returns the most recent `VRKB` keyboard sample received, if any.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn latest_keyboard(&self) -> Option<HidKeyboardSample> {
        self.reader.latest_keyboard()
    }

    /// Returns `true` if the TCP stream has been marked disconnected.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_disconnected(&self) -> bool {
        self.reader.is_disconnected()
    }

    /// Returns the number of disconnect transitions recorded (`0` or `1`).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn disconnect_events(&self) -> u64 {
        self.reader.disconnect_events()
    }

    /// Returns the recorded disconnect reason, if disconnected.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn disconnect_reason(&self) -> Option<String> {
        self.reader.disconnect_reason()
    }

    /// Returns the number of complete `VRFR` frames sent.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn frames_sent(&self) -> u64 {
        self.writer.frames_sent()
    }

    /// Returns the number of `VRFR` frames dropped due to pre-write backpressure.
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn frames_dropped(&self) -> u64 {
        self.writer.frames_dropped()
    }

    /// Returns the number of `VRFR` send errors (partial-write timeout or transport error).
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn send_errors(&self) -> u64 {
        self.writer.send_errors()
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    #[test]
    fn loopback_validation_and_packet_codecs_roundtrip() {
        assert!(parse_loopback_frame_addr("127.0.0.1:19876").is_ok());
        assert!(parse_loopback_frame_addr("[::1]:19876").is_ok());
        assert!(parse_loopback_frame_addr("192.168.1.10:19876").is_err());
        assert!(parse_loopback_frame_addr("not-an-addr").is_err());

        let hdr = FrameStreamHeader {
            width: 1280,
            height: 720,
            frame_index: 42,
            steps: 99_000,
            draws_3d: 17,
            clears_3d: 3,
        };
        let enc = encode_vrfr_header(hdr);
        assert_eq!(&enc[0..4], b"VRFR");
        assert_eq!(u32::from_le_bytes(enc[4..8].try_into().unwrap()), 1280);
        assert_eq!(u32::from_le_bytes(enc[8..12].try_into().unwrap()), 720);
        assert_eq!(u64::from_le_bytes(enc[12..20].try_into().unwrap()), 42);
        assert_eq!(u64::from_le_bytes(enc[20..28].try_into().unwrap()), 99_000);
        assert_eq!(u32::from_le_bytes(enc[28..32].try_into().unwrap()), 17);
        assert_eq!(u32::from_le_bytes(enc[32..36].try_into().unwrap()), 3);

        let vrrt = DisplayRatePacket {
            target_fps: 30,
            swap_interval: 2,
            refresh_hz: 60,
        }
        .encode_vrrt();
        assert_eq!(&vrrt[0..4], b"VRRT");
        assert_eq!(u32::from_le_bytes(vrrt[4..8].try_into().unwrap()), 30);
        assert_eq!(u32::from_le_bytes(vrrt[8..12].try_into().unwrap()), 2);
        assert_eq!(u32::from_le_bytes(vrrt[12..16].try_into().unwrap()), 60);
        assert!(vrrt[16..36].iter().all(|&b| b == 0));

        assert!(decode_vrin_packet(&[0_u8; 27]).is_none());
        assert!(decode_vrin_packet(&[0_u8; 28]).is_none());
        let mut vrin = [0_u8; VRIN_PACKET_SIZE + 4];
        vrin[0..4].copy_from_slice(b"VRIN");
        vrin[4..12].copy_from_slice(&0x105_u64.to_le_bytes());
        vrin[12..16].copy_from_slice(&(-12_345_i32).to_le_bytes());
        vrin[16..20].copy_from_slice(&23_456_i32.to_le_bytes());
        vrin[20..24].copy_from_slice(&1_000_i32.to_le_bytes());
        vrin[24..28].copy_from_slice(&(-2_000_i32).to_le_bytes());
        let expected_vrin = Some(HidInputSample {
            buttons: 0x105,
            left_x: -12_345,
            left_y: 23_456,
            right_x: 1_000,
            right_y: -2_000,
        });
        assert_eq!(decode_vrin_packet(&vrin[..VRIN_PACKET_SIZE]), expected_vrin);
        assert_eq!(decode_vrin_packet(&vrin), expected_vrin);

        assert!(decode_vrkb_packet(&[0_u8; 43]).is_none());
        assert!(decode_vrkb_packet(&[0_u8; 44]).is_none());
        let mut vrkb = [0_u8; VRKB_PACKET_SIZE + 4];
        vrkb[0..4].copy_from_slice(b"VRKB");
        vrkb[4..12].copy_from_slice(&0x03_u64.to_le_bytes());
        vrkb[12..20].copy_from_slice(&0x10_u64.to_le_bytes());
        vrkb[36..44].copy_from_slice(&0x8000_u64.to_le_bytes());
        let expected_vrkb = Some(HidKeyboardSample {
            modifier: 0x03,
            keys: [0x10, 0, 0, 0x8000],
        });
        assert_eq!(decode_vrkb_packet(&vrkb[..VRKB_PACKET_SIZE]), expected_vrkb);
        assert_eq!(decode_vrkb_packet(&vrkb), expected_vrkb);
        assert!(FrameStreamClient::connect("192.168.1.10:19876".parse().unwrap()).is_err());
    }

    #[test]
    fn live_control_packets_survive_a_split_read_and_keep_the_stream_in_step() {
        let live = [b'V', b'R', b'L', b'C', 5, 2, 40, 1, 3, 1, 0, 0];
        let mut rx = live[..7].to_vec();
        let (mut pad, mut keys, mut audio, mut pending) = (None, None, None, None);
        let mut out = Vec::new();
        FrameStreamClient::parse_rx_packets(
            &mut rx,
            &mut pad,
            &mut keys,
            &mut audio,
            &mut pending,
            &mut out,
        );
        assert_eq!((rx.len(), pending), (7, None));
        rx.extend_from_slice(&live[7..]);
        rx.extend_from_slice(b"VRAU\x32\x00\x01\x00");
        FrameStreamClient::parse_rx_packets(
            &mut rx,
            &mut pad,
            &mut keys,
            &mut audio,
            &mut pending,
            &mut out,
        );
        assert_eq!((rx.len(), pending), (0, Some(live)));
        assert_eq!(audio.map(|a| a.volume_percent), Some(50));
    }

    #[test]
    fn shader_build_packet_layout() {
        let packet = encode_vrsh(viberden_gpu_vk::ShaderBuildSnapshot {
            building: 3,
            built: 0x1_0000_0002,
            reused: 7,
        });
        assert_eq!(&packet[..16], b"VRSH\x03\0\0\0\x02\0\0\0\x01\0\0\0");
        assert!(packet[16..].iter().all(|b| *b == 0));
    }

    #[test]
    fn state_step_packet_layout() {
        use crate::save_state::{StateStep, StateWork};
        let packet = encode_vrsp(StateStep {
            work: StateWork::Loading,
            done: 3,
            all: 0x0102,
        });
        assert_eq!(&packet[..16], b"VRSP\x02\0\0\0\x03\0\0\0\x02\x01\0\0");
        assert!(packet[16..].iter().all(|b| *b == 0));
    }

    #[test]
    fn vram_usage_packet_layout() {
        let packet = encode_vrvm(viberden_gpu_vk::VramUsageSnapshot {
            used_bytes: 0x0102_0304_0506_0708,
            free_bytes: 0x1112_1314_1516_1718,
            refusals: 0,
        });
        assert_eq!(&packet[0..4], b"VRVM");
        assert_eq!(
            u64::from_le_bytes(packet[4..12].try_into().unwrap()),
            0x0102_0304_0506_0708
        );
        assert_eq!(
            u64::from_le_bytes(packet[12..20].try_into().unwrap()),
            0x1112_1314_1516_1718
        );
        assert!(packet[20..].iter().all(|b| *b == 0));
    }

    #[test]
    fn firmware_gaps_packet_layout() {
        let packet = encode_vrfw(5, true);
        assert_eq!(&packet[..12], b"VRFW\x05\0\0\0\x01\0\0\0");
        assert_eq!(encode_vrfw(5, false)[8..], [0; 28]);
    }

    #[test]
    fn frame_stream_client_sends_vrfr_and_receives_vrin_and_vrkb_over_loopback() {
        use std::sync::mpsc;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (step_tx, step_rx) = mpsc::channel::<()>();
        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut hdr = [0_u8; VRFR_HEADER_SIZE];
            sock.read_exact(&mut hdr).unwrap();
            let mut px = [0_u8; 16];
            sock.read_exact(&mut px).unwrap();

            let mut vrin = [0_u8; VRIN_PACKET_SIZE];
            vrin[0..4].copy_from_slice(b"VRIN");
            vrin[4..12].copy_from_slice(&1_u64.to_le_bytes());
            let mut vrin2 = [0_u8; VRIN_PACKET_SIZE];
            vrin2[0..4].copy_from_slice(b"VRIN");
            vrin2[4..12].copy_from_slice(&3_u64.to_le_bytes());
            let mut vrkb = [0_u8; VRKB_PACKET_SIZE];
            vrkb[0..4].copy_from_slice(b"VRKB");
            vrkb[4..12].copy_from_slice(&2_u64.to_le_bytes());
            vrkb[12..20].copy_from_slice(&0x20_u64.to_le_bytes());
            let mut vrkb2 = [0_u8; VRKB_PACKET_SIZE];
            vrkb2[0..4].copy_from_slice(b"VRKB");
            vrkb2[4..12].copy_from_slice(&4_u64.to_le_bytes());
            vrkb2[12..20].copy_from_slice(&0x40_u64.to_le_bytes());

            // Phase 1: resync junk + fragmented standalone exact-length VRIN (28 B).
            sock.write_all(&[0xFF_u8; 16]).unwrap();
            sock.write_all(&vrin[..10]).unwrap();
            thread::sleep(Duration::from_millis(10));
            sock.write_all(&vrin[10..]).unwrap();
            step_rx.recv_timeout(Duration::from_secs(2)).unwrap();

            // Phase 2: VRKB followed immediately by VRIN (> 44 B buffered at once).
            let mut combined = Vec::with_capacity(VRKB_PACKET_SIZE + VRIN_PACKET_SIZE);
            combined.extend_from_slice(&vrkb);
            combined.extend_from_slice(&vrin2);
            sock.write_all(&combined).unwrap();
            step_rx.recv_timeout(Duration::from_secs(2)).unwrap();

            // Phase 3: standalone exact-length VRKB (44 B); keep socket open until client polls it.
            sock.write_all(&vrkb2).unwrap();
            let _ = step_rx.recv_timeout(Duration::from_secs(2));
            (hdr, px)
        });

        let mut client = FrameStreamClient::connect(addr).unwrap();
        let hdr = FrameStreamHeader {
            width: 2,
            height: 2,
            frame_index: 1,
            steps: 500,
            draws_3d: 2,
            clears_3d: 1,
        };
        assert!(client.send_frame(hdr, &[0_u8; 4]).is_err());
        let rgba = [0xAA_u8; 16];
        client.send_frame(hdr, &rgba).unwrap();

        let poll_until = |c: &mut FrameStreamClient, target: usize| -> Vec<InboundInputPacket> {
            let mut batch = Vec::new();
            for _ in 0..100 {
                batch.extend(c.poll_inputs());
                if batch.len() >= target {
                    break;
                }
                thread::sleep(Duration::from_millis(5));
            }
            batch
        };

        let p1 = poll_until(&mut client, 1);
        assert_eq!(p1.len(), 1);
        assert_eq!(
            client.latest_npad(),
            Some(HidInputSample {
                buttons: 1,
                ..HidInputSample::default()
            })
        );
        step_tx.send(()).unwrap();

        let p2 = poll_until(&mut client, 2);
        assert_eq!(p2.len(), 2);
        assert_eq!(
            client.latest_keyboard(),
            Some(HidKeyboardSample {
                modifier: 2,
                keys: [0x20, 0, 0, 0],
            })
        );
        assert_eq!(
            client.latest_npad(),
            Some(HidInputSample {
                buttons: 3,
                ..HidInputSample::default()
            })
        );
        step_tx.send(()).unwrap();

        let p3 = poll_until(&mut client, 1);
        assert_eq!(p3.len(), 1);
        assert_eq!(
            client.latest_keyboard(),
            Some(HidKeyboardSample {
                modifier: 4,
                keys: [0x40, 0, 0, 0],
            })
        );
        let _ = step_tx.send(());

        // Deterministic ring-buffer cap boundary check (exact cap keeps prefix; +1 byte evicts).
        client.append_rx_bytes(b"VRIN");
        client.append_rx_bytes(&vec![0xFF_u8; MAX_INBOUND_RING_BYTES - 4]);
        assert_eq!(client.reader.rx_buf.len(), MAX_INBOUND_RING_BYTES);
        assert_eq!(&client.reader.rx_buf[..4], b"VRIN");
        client.append_rx_bytes(&[0xEE_u8]);
        assert_eq!(client.reader.rx_buf.len(), MAX_INBOUND_RING_BYTES);
        assert_eq!(&client.reader.rx_buf[..3], b"RIN");

        let (rx_hdr, rx_px) = server.join().unwrap();
        assert_eq!(rx_hdr, encode_vrfr_header(hdr));
        assert_eq!(rx_px, rgba);
        assert_eq!(client.frames_sent(), 1);
        assert_eq!(client.frames_dropped(), 0);
        assert_eq!(
            client
                .record_send_result(Ok(FrameSendOutcome::DroppedBackpressure))
                .unwrap(),
            FrameSendOutcome::DroppedBackpressure
        );
        assert_eq!(client.frames_dropped(), 1);
        assert_eq!(client.send_errors(), 0);
    }

    #[test]
    fn presented_frame_decoder_rejects_invalid_descriptors_fail_closed() {
        let base_info = PresentedFrameInfo {
            frame_number: 1,
            width: 4,
            height: 2,
            stride: 4,
            format: PIXEL_FORMAT_RGBA8888,
            external_format: 0,
            buffer_handle: 1,
            offset: 0,
            transform: 0,
            crop: [0, 0, 0, 0],
            fences: [None; 4],
            swap_interval: 1,
            refresh_hz: 60,
        };
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                width: 0,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                width: MAX_FRAME_WIDTH + 1,
                stride: MAX_FRAME_WIDTH + 1,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                height: 0,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                height: MAX_FRAME_HEIGHT + 1,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                stride: 3,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                format: 99,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                transform: 0x04,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                transform: 0x08,
                ..base_info
            })
            .is_none()
        );
        for bad_crop in [
            [-1, 0, 2, 2],
            [0, -1, 2, 2],
            [2, 0, 2, 2],
            [0, 2, 2, 2],
            [0, 0, 5, 2],
            [0, 0, 4, 3],
        ] {
            assert!(
                presented_frame_tiled_size(PresentedFrameInfo {
                    crop: bad_crop,
                    ..base_info
                })
                .is_none(),
                "bad crop {bad_crop:?} must fail closed"
            );
        }
        let linear = vec![0_u8; 32];
        assert!(normalize_linear_to_rgba8(&linear[..31], 4, 2, 1, 0, [0; 4]).is_none());
        assert!(normalize_linear_to_rgba8(&linear, 0, 2, 1, 0, [0; 4]).is_none());
        assert!(normalize_linear_to_rgba8(&linear, 4, 0, 1, 0, [0; 4]).is_none());
        assert!(normalize_linear_to_rgba8(&linear, 4, 2, 3, 0, [0; 4]).is_none());
        assert!(normalize_linear_to_rgba8(&linear, 4, 2, 1, 0x04, [0; 4]).is_none());
        assert!(normalize_linear_to_rgba8(&linear, MAX_FRAME_WIDTH + 1, 1, 1, 0, [0; 4]).is_none());
        assert!(
            normalize_linear_to_rgba8(&linear, 1, MAX_FRAME_HEIGHT + 1, 1, 0, [0; 4]).is_none()
        );
        // Exact boundary checks (valid max dims, stride == width, crop at exact edges, oversized linear).
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                width: MAX_FRAME_WIDTH,
                height: 1,
                stride: MAX_FRAME_WIDTH,
                ..base_info
            })
            .is_some()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                width: 1,
                height: MAX_FRAME_HEIGHT,
                stride: 1,
                ..base_info
            })
            .is_some()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                width: MAX_FRAME_WIDTH,
                height: MAX_FRAME_HEIGHT,
                stride: 4096,
                ..base_info
            })
            .is_none()
        );
        assert!(
            presented_frame_tiled_size(PresentedFrameInfo {
                crop: [-2, 1, 3, 2],
                ..base_info
            })
            .is_none()
        );
        assert_eq!(validate_crop_rect(4, 2, [0, 0, 4, 2]), Some((0, 0, 4, 2)));
        assert_eq!(validate_crop_rect(4, 2, [1, 1, 4, 2]), Some((1, 1, 3, 1)));
        let max_w_row = vec![0_u8; (MAX_FRAME_WIDTH as usize) * 4 + 4];
        assert!(normalize_linear_to_rgba8(&max_w_row, MAX_FRAME_WIDTH, 1, 1, 0, [0; 4]).is_some());
        let max_h_col = vec![0_u8; (MAX_FRAME_HEIGHT as usize) * 4];
        assert!(normalize_linear_to_rgba8(&max_h_col, 1, MAX_FRAME_HEIGHT, 1, 0, [0; 4]).is_some());
    }

    #[test]
    fn decode_presented_rgba8_handles_formats_transforms_crop_and_stride() {
        use viberden_gpu_core::maxwell::swizzle_subrect;

        let stride_info = PresentedFrameInfo {
            frame_number: 1,
            width: 4,
            height: 2,
            stride: 16,
            format: PIXEL_FORMAT_RGBA8888,
            external_format: 0,
            buffer_handle: 1,
            offset: 0,
            transform: 0,
            crop: [0, 0, 0, 0],
            fences: [None; 4],
            swap_interval: 1,
            refresh_hz: 60,
        };
        let mut linear_4x2 = Vec::with_capacity(32);
        for y in 0_u8..2 {
            for x in 0_u8..4 {
                linear_4x2.extend_from_slice(&[x * 10 + 1, y * 50 + 2, x * 30 + 3, 0x80]);
            }
        }
        let tiled_size = presented_frame_tiled_size(stride_info).unwrap();
        let mut tiled = vec![0xEE_u8; tiled_size];
        let mut linear_strided = vec![0xDD_u8; 16 * 2 * 4];
        for y in 0..2 {
            linear_strided[y * 64..y * 64 + 16].copy_from_slice(&linear_4x2[y * 16..(y + 1) * 16]);
        }
        swizzle_subrect(
            &mut tiled,
            &linear_strided,
            BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: 64,
                    height: 2,
                    depth: 1,
                    block_height_log2: SWITCH_DISPLAY_BLOCK_HEIGHT_LOG2,
                    block_depth_log2: 0,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: 64,
                num_lines: 2,
                pitch_linear: 64,
                reverse_linear_rows: false,
            },
        )
        .unwrap();

        // Truncated tiled buffer fails closed; oversized tiled buffer succeeds.
        assert!(decode_presented_rgba8(stride_info, &tiled[..tiled_size - 1]).is_none());
        let mut oversized_tiled = tiled.clone();
        oversized_tiled.extend_from_slice(&[0_u8; 16]);
        assert!(decode_presented_rgba8(stride_info, &oversized_tiled).is_some());

        // RGBA8888 identity.
        let (w, h, rgba_out) = decode_presented_rgba8(stride_info, &tiled).unwrap();
        assert_eq!((w, h), (4, 2));
        assert_eq!(rgba_out, linear_4x2);

        // RGBX8888 forces alpha = 0xFF (and external_format overrides format when non-zero).
        let rgbx_info = PresentedFrameInfo {
            format: PIXEL_FORMAT_RGBA8888,
            external_format: PIXEL_FORMAT_RGBX8888,
            ..stride_info
        };
        let (_, _, opaque_out) = decode_presented_rgba8(rgbx_info, &tiled).unwrap();
        assert_eq!(&opaque_out[0..4], &[1, 2, 3, 0xFF]);
        assert_eq!(&opaque_out[4..8], &[11, 2, 33, 0xFF]);

        // BGRA8888 swaps R and B channels.
        let bgra_info = PresentedFrameInfo {
            format: PIXEL_FORMAT_BGRA8888,
            external_format: 0,
            ..stride_info
        };
        let (_, _, bgra_out) = decode_presented_rgba8(bgra_info, &tiled).unwrap();
        assert_eq!(&bgra_out[0..4], &[3, 2, 1, 0x80]);
        assert_eq!(&bgra_out[16..20], &[3, 52, 1, 0x80]);

        // FlipH reverses X in each row.
        let horiz_flip_info = PresentedFrameInfo {
            transform: TRANSFORM_FLIP_H,
            ..stride_info
        };
        let (_, _, fh) = decode_presented_rgba8(horiz_flip_info, &tiled).unwrap();
        assert_eq!(&fh[0..4], &[31, 2, 93, 0x80]); // (3, 0)
        assert_eq!(&fh[12..16], &[1, 2, 3, 0x80]); // (0, 0)

        // FlipV reverses Y rows.
        let vert_flip_info = PresentedFrameInfo {
            transform: TRANSFORM_FLIP_V,
            ..stride_info
        };
        let (_, _, fv) = decode_presented_rgba8(vert_flip_info, &tiled).unwrap();
        assert_eq!(&fv[0..4], &[1, 52, 3, 0x80]); // (0, 1)
        assert_eq!(&fv[16..20], &[1, 2, 3, 0x80]); // (0, 0)

        // Rotate180 = FlipH | FlipV with crop [1, 0, 3, 2] -> 2x2 subrect reversed in both axes.
        let crop_rot180 = PresentedFrameInfo {
            transform: TRANSFORM_FLIP_H | TRANSFORM_FLIP_V,
            crop: [1, 0, 3, 2],
            ..stride_info
        };
        let (cw, ch, cropped) = decode_presented_rgba8(crop_rot180, &tiled).unwrap();
        assert_eq!((cw, ch), (2, 2));
        // Cropped pixels before flip: row 0 = (1,0),(2,0); row 1 = (1,1),(2,1).
        // After FlipH|FlipV: row 0 = (2,1),(1,1); row 1 = (2,0),(1,0).
        assert_eq!(&cropped[0..4], &[21, 52, 63, 0x80]); // (2, 1)
        assert_eq!(&cropped[4..8], &[11, 52, 33, 0x80]); // (1, 1)
        assert_eq!(&cropped[8..12], &[21, 2, 63, 0x80]); // (2, 0)
        assert_eq!(&cropped[12..16], &[11, 2, 33, 0x80]); // (1, 0)

        // Scratch-buffer reuse keeps identical heap allocations across repeated decodes.
        let mut scratch = FrameDecodeScratch::default();
        assert_eq!(
            decode_presented_rgba8_into(
                stride_info,
                &tiled,
                &mut scratch.linear,
                &mut scratch.rgba
            ),
            Some((4, 2))
        );
        let lin_ptr = scratch.linear.as_ptr();
        let rgba_ptr = scratch.rgba.as_ptr();
        assert_eq!(
            decode_presented_rgba8_into(bgra_info, &tiled, &mut scratch.linear, &mut scratch.rgba),
            Some((4, 2))
        );
        assert_eq!(scratch.linear.as_ptr(), lin_ptr);
        assert_eq!(scratch.rgba.as_ptr(), rgba_ptr);
        assert_eq!(&scratch.rgba[0..4], &[3, 2, 1, 0x80]);
    }

    #[test]
    fn decode_presented_rgba8_with_gob_swap_decodes_turing_block_linear_frames() {
        // 16x4 RGBA8 spans a full 64-byte GOB width and multiple rows so bits 5 and 6 of the
        // intra-GOB offset (sector/row parity) differ between Switch 1 Maxwell and Switch 2 Turing.
        let width = 16_u32;
        let height = 4_u32;
        let mut linear = Vec::with_capacity((width * height * 4) as usize);
        for y in 0..height {
            for x in 0..width {
                let r = u8::try_from(x * 13 + 5).unwrap();
                let g = u8::try_from(y * 50 + 11).unwrap();
                let b = u8::try_from((x ^ y) * 11 + 3).unwrap();
                linear.extend_from_slice(&[r, g, b, 0xFF]);
            }
        }
        let info = PresentedFrameInfo {
            frame_number: 1,
            width,
            height,
            stride: width,
            format: PIXEL_FORMAT_RGBA8888,
            external_format: 0,
            transform: 0,
            crop: [0, 0, 0, 0],
            buffer_handle: 1,
            offset: 0,
            fences: [None; 4],
            swap_interval: 1,
            refresh_hz: 60,
        };
        let tiled_size = presented_frame_tiled_size(info).unwrap();
        let mut turing_tiled = vec![0_u8; tiled_size];
        let rect = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes: width * 4,
                height,
                depth: 1,
                block_height_log2: SWITCH_DISPLAY_BLOCK_HEIGHT_LOG2,
                block_depth_log2: 0,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: width * 4,
            num_lines: height,
            pitch_linear: width * 4,
            reverse_linear_rows: false,
        };
        viberden_gpu_core::maxwell::swizzle_subrect_turing(&mut turing_tiled, &linear, rect)
            .unwrap();

        let mut scratch = FrameDecodeScratch::default();
        assert_eq!(
            decode_presented_rgba8_with_gob_swap_into(
                info,
                &turing_tiled,
                true,
                &mut scratch.linear,
                &mut scratch.rgba,
            ),
            Some((width, height))
        );
        assert_eq!(scratch.rgba, linear);

        // Without Turing GOB swap, the same Turing-tiled buffer must decode differently.
        let mut sw1_linear = Vec::new();
        let mut sw1_rgba = Vec::new();
        assert_eq!(
            decode_presented_rgba8_with_gob_swap_into(
                info,
                &turing_tiled,
                false,
                &mut sw1_linear,
                &mut sw1_rgba,
            ),
            Some((width, height))
        );
        assert_ne!(sw1_rgba, linear);
    }

    #[test]
    fn frame_stream_client_handles_eof_vs_wouldblock_and_unresponsive_peer_without_stalling() {
        // Part 1: WouldBlock preserves latest_npad/latest_keyboard; EOF disconnects and clears both.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (eof_tx, eof_rx) = std::sync::mpsc::channel::<()>();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut vrin = [0_u8; VRIN_PACKET_SIZE];
            vrin[0..4].copy_from_slice(b"VRIN");
            vrin[4..12].copy_from_slice(&0x5_u64.to_le_bytes());
            let mut vrkb = [0_u8; VRKB_PACKET_SIZE];
            vrkb[0..4].copy_from_slice(b"VRKB");
            vrkb[4..12].copy_from_slice(&0x7_u64.to_le_bytes());
            sock.write_all(&vrin).unwrap();
            sock.write_all(&vrkb).unwrap();
            eof_rx.recv_timeout(Duration::from_secs(2)).unwrap();
            drop(sock);
        });
        let mut client = FrameStreamClient::connect(addr).unwrap();
        for _ in 0..100 {
            let _ = client.poll_inputs();
            if client.latest_npad().is_some() && client.latest_keyboard().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(client.latest_npad().is_some());
        assert!(client.latest_keyboard().is_some());
        // Polling again hits WouldBlock: must stay connected and preserve active inputs.
        assert_eq!(client.poll_inputs().len(), 0);
        assert!(!client.is_disconnected());
        assert_eq!(client.disconnect_events(), 0);
        assert_eq!(client.disconnect_reason(), None);
        assert_eq!(client.frames_sent(), 0);
        assert!(client.latest_npad().is_some());
        assert!(client.latest_keyboard().is_some());

        // Trigger peer EOF.
        eof_tx.send(()).unwrap();
        srv.join().unwrap();
        for _ in 0..100 {
            let _ = client.poll_inputs();
            if client.is_disconnected() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(client.is_disconnected());
        assert_eq!(client.disconnect_events(), 1);
        assert!(client.disconnect_reason().is_some());
        assert!(client.latest_npad().is_none());
        assert!(client.latest_keyboard().is_none());
        // Once disconnected, send_frame fails closed immediately with BrokenPipe.
        let dummy_hdr = FrameStreamHeader {
            width: 1,
            height: 1,
            frame_index: 1,
            steps: 0,
            draws_3d: 0,
            clears_3d: 0,
        };
        assert_eq!(
            client
                .send_frame(dummy_hdr, &[0, 0, 0, 255])
                .unwrap_err()
                .kind(),
            io::ErrorKind::BrokenPipe
        );

        // Part 2: Unresponsive peer (accepts and NEVER reads) must NOT stall send_frame.
        let stall_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stall_addr = stall_listener.local_addr().unwrap();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let stall_srv = thread::spawn(move || {
            let (mut sock, _) = stall_listener.accept().unwrap();
            let mut vrin = [0_u8; VRIN_PACKET_SIZE];
            vrin[0..4].copy_from_slice(b"VRIN");
            vrin[4..12].copy_from_slice(&0x9_u64.to_le_bytes());
            let _ = sock.write_all(&vrin);
            // Hold socket open without ever reading from it!
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
            drop(sock);
        });
        let mut stall_client = FrameStreamClient::connect(stall_addr).unwrap();
        for _ in 0..100 {
            let _ = stall_client.poll_inputs();
            if stall_client.latest_npad().is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(stall_client.latest_npad().is_some());

        let big_hdr = FrameStreamHeader {
            width: 512,
            height: 512,
            frame_index: 1,
            steps: 10,
            draws_3d: 1,
            clears_3d: 1,
        };
        let big_rgba = vec![0x42_u8; 512 * 512 * 4]; // 1 MiB per frame
        let started = Instant::now();
        let mut hit_backpressure_or_disconnect = false;
        for idx in 1..=64_u64 {
            let hdr = FrameStreamHeader {
                frame_index: idx,
                ..big_hdr
            };
            match stall_client.send_frame(hdr, &big_rgba) {
                Ok(FrameSendOutcome::Sent) => {}
                Ok(FrameSendOutcome::DroppedBackpressure) | Err(_) => {
                    hit_backpressure_or_disconnect = true;
                    break;
                }
            }
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "non-blocking send_frame stalled for {elapsed:?}"
        );
        assert!(hit_backpressure_or_disconnect);
        assert!(stall_client.frames_dropped() > 0 || stall_client.send_errors() > 0);
        if stall_client.is_disconnected() {
            assert_eq!(stall_client.disconnect_events(), 1);
            assert!(stall_client.latest_npad().is_none());
        }
        let _ = done_tx.send(());
        stall_srv.join().unwrap();
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "exercises nonblocking frame_stream cases end-to-end in one fixture"
    )]
    fn nonblocking_io_helpers_cover_interrupted_wouldblock_budget_and_errors() {
        use std::collections::VecDeque;

        struct ScriptedWriter {
            steps: VecDeque<io::Result<usize>>,
            written: Vec<u8>,
        }
        impl Write for ScriptedWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                match self.steps.pop_front() {
                    Some(Ok(n)) => {
                        let take = n.min(buf.len());
                        self.written.extend_from_slice(&buf[..take]);
                        Ok(take)
                    }
                    Some(Err(e)) => Err(e),
                    None => Err(io::Error::new(io::ErrorKind::WouldBlock, "blocked")),
                }
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        struct ScriptedReader {
            steps: VecDeque<io::Result<Vec<u8>>>,
        }
        impl Read for ScriptedReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                match self.steps.pop_front() {
                    Some(Ok(data)) => {
                        let n = data.len().min(buf.len());
                        buf[..n].copy_from_slice(&data[..n]);
                        Ok(n)
                    }
                    Some(Err(e)) => Err(e),
                    None => Err(io::Error::new(io::ErrorKind::WouldBlock, "wb")),
                }
            }
        }
        struct AlwaysInterrupted;
        impl Write for AlwaysInterrupted {
            fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
                Err(io::Error::new(io::ErrorKind::Interrupted, "eintr"))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }

        let hdr = [0xAB_u8; VRFR_HEADER_SIZE];
        let rgba = [0xCD_u8; 4];
        let mut tail = Vec::new();

        // 1. Interrupted followed by partial + full write succeeds.
        let mut w_ok = ScriptedWriter {
            steps: VecDeque::from([
                Err(io::Error::new(io::ErrorKind::Interrupted, "eintr")),
                Ok(10),
                Err(io::Error::new(io::ErrorKind::WouldBlock, "wait")),
                Ok(VRFR_HEADER_SIZE - 10),
                Ok(4),
            ]),
            written: Vec::new(),
        };
        assert_eq!(
            write_frame_nonblocking(&mut w_ok, &mut tail, &hdr, &rgba, Duration::from_millis(50))
                .unwrap(),
            FrameSendOutcome::Sent
        );
        assert_eq!(w_ok.written.len(), VRFR_HEADER_SIZE + 4);

        // 2. WouldBlock with 0 bytes written -> DroppedBackpressure IMMEDIATELY without waiting for budget.
        let mut w_drop = ScriptedWriter {
            steps: VecDeque::new(),
            written: Vec::new(),
        };
        let drop_started = Instant::now();
        assert_eq!(
            write_frame_nonblocking(
                &mut w_drop,
                &mut tail,
                &hdr,
                &rgba,
                Duration::from_millis(200)
            )
            .unwrap(),
            FrameSendOutcome::DroppedBackpressure
        );
        assert!(
            drop_started.elapsed() < Duration::from_millis(50),
            "byte-0 WouldBlock must drop immediately without sleeping for budget"
        );

        // 3. A peer that stalls mid-frame keeps the connection: the rest goes out first next time, so
        // the stream never loses its framing and only whole frames are dropped.
        let mut w_partial = ScriptedWriter {
            steps: VecDeque::from([Ok(VRFR_HEADER_SIZE), Ok(1)]),
            written: Vec::new(),
        };
        let budget = Duration::from_millis(15);
        let mut send = |w: &mut ScriptedWriter, rgba: &[u8; 4]| {
            write_frame_nonblocking(w, &mut tail, &hdr, rgba, budget).unwrap()
        };
        assert_eq!(send(&mut w_partial, &rgba), FrameSendOutcome::Sent);
        w_partial.steps.push_back(Ok(1));
        assert_eq!(
            send(&mut w_partial, &[0xEE; 4]),
            FrameSendOutcome::DroppedBackpressure
        );
        w_partial.steps.extend([Ok(2), Ok(VRFR_HEADER_SIZE), Ok(4)]);
        assert_eq!(send(&mut w_partial, &[0x11; 4]), FrameSendOutcome::Sent);
        let expected = [&hdr[..], &rgba, &hdr, &[0x11; 4]].concat();
        assert_eq!(w_partial.written, expected);
        assert_eq!(tail, [] as [u8; 0]);

        // 4. Transport error fails immediately without waiting for budget.
        let mut w_err = ScriptedWriter {
            steps: VecDeque::from([Err(io::Error::new(io::ErrorKind::ConnectionReset, "reset"))]),
            written: Vec::new(),
        };
        let started = Instant::now();
        let (err, _) = write_frame_nonblocking(
            &mut w_err,
            &mut tail,
            &hdr,
            &rgba,
            Duration::from_millis(200),
        )
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::ConnectionReset);
        assert!(started.elapsed() < Duration::from_millis(50));

        // 4b. Repeated Interrupted ends with the budget instead of spinning forever.
        assert_eq!(
            write_frame_nonblocking(
                &mut AlwaysInterrupted,
                &mut tail,
                &hdr,
                &rgba,
                Duration::from_millis(5),
            )
            .unwrap(),
            FrameSendOutcome::DroppedBackpressure
        );

        // 5. drain_rx_nonblocking: Interrupted retries, WouldBlock returns None, error returns Some.
        let mut r_ok = ScriptedReader {
            steps: VecDeque::from([
                Err(io::Error::new(io::ErrorKind::Interrupted, "eintr")),
                Ok(b"VRIN".to_vec()),
                Err(io::Error::new(io::ErrorKind::WouldBlock, "wb")),
            ]),
        };
        let mut got = Vec::new();
        assert_eq!(
            drain_rx_nonblocking(&mut r_ok, MAX_INBOUND_BYTES_PER_POLL, |b| {
                got.extend_from_slice(b);
            }),
            None
        );
        assert_eq!(got, b"VRIN");

        let mut r_err = ScriptedReader {
            steps: VecDeque::from([Err(io::Error::new(io::ErrorKind::ConnectionReset, "reset"))]),
        };
        assert!(drain_rx_nonblocking(&mut r_err, MAX_INBOUND_BYTES_PER_POLL, |_| {}).is_some());

        // 6. Per-poll byte cap stops reading at exact `max_bytes` and keeps ring continuously bounded.
        let mut r_flood = ScriptedReader {
            steps: VecDeque::from([vec![0xAA_u8; 400], vec![0xBB_u8; 400], vec![0xCC_u8; 400]])
                .into_iter()
                .map(Ok)
                .collect(),
        };
        let mut ring = Vec::new();
        let mut seen_bytes = 0_usize;
        assert_eq!(
            drain_rx_nonblocking(&mut r_flood, 600, |chunk| {
                seen_bytes += chunk.len();
                FrameStreamClient::append_rx_bytes_to(&mut ring, chunk);
                assert!(ring.len() <= MAX_INBOUND_RING_BYTES);
            }),
            None
        );
        assert_eq!(seen_bytes, 600);
        assert_eq!(ring.len(), 600);
        assert_eq!(r_flood.steps.len(), 1);
    }

    fn encode_test_vrkb(kb: HidKeyboardSample) -> [u8; VRKB_PACKET_SIZE] {
        let mut pkt = [0_u8; VRKB_PACKET_SIZE];
        pkt[0..4].copy_from_slice(b"VRKB");
        pkt[4..12].copy_from_slice(&kb.modifier.to_le_bytes());
        for (idx, word) in kb.keys.iter().enumerate() {
            let off = 12_usize.saturating_add(idx.saturating_mul(8));
            pkt[off..off.saturating_add(8)].copy_from_slice(&word.to_le_bytes());
        }
        pkt
    }

    fn build_split_vrkb_burst(neutral_kb: HidKeyboardSample) -> Vec<u8> {
        let mut zero_vrin = [0_u8; VRIN_PACKET_SIZE];
        zero_vrin[0..4].copy_from_slice(b"VRIN");
        let neutral_pkt = encode_test_vrkb(neutral_kb);
        // Exact #203 [B1] layout: 146 VRIN (4088 B) + 1 neutral VRKB (44 B, split 8 + 36)
        // + 145 VRIN (4060 B) = 8192 B (2 * MAX_INBOUND_BYTES_PER_POLL).
        let mut burst = Vec::with_capacity(MAX_INBOUND_BYTES_PER_POLL * 2);
        for _ in 0..146 {
            burst.extend_from_slice(&zero_vrin);
        }
        burst.extend_from_slice(&neutral_pkt);
        for _ in 0..145 {
            burst.extend_from_slice(&zero_vrin);
        }
        assert_eq!(burst.len(), MAX_INBOUND_BYTES_PER_POLL * 2);
        burst
    }

    #[test]
    fn poll_inputs_preserves_split_vrkb_across_full_budget_polls_scripted() {
        use std::collections::VecDeque;

        struct ScriptedReader {
            steps: VecDeque<io::Result<Vec<u8>>>,
        }
        impl Read for ScriptedReader {
            fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
                let Some(front) = self.steps.pop_front() else {
                    return Err(io::Error::new(io::ErrorKind::WouldBlock, "wb"));
                };
                match front {
                    Ok(mut data) => {
                        let n = data.len().min(buf.len());
                        buf[..n].copy_from_slice(&data[..n]);
                        if n < data.len() {
                            data.drain(..n);
                            self.steps.push_front(Ok(data));
                        }
                        Ok(n)
                    }
                    Err(err) => Err(err),
                }
            }
        }

        let pressed_kb = HidKeyboardSample {
            modifier: 0x02,
            keys: [1 << 4, 0, 0, 0],
        };
        let neutral_kb = HidKeyboardSample::default();
        let burst = build_split_vrkb_burst(neutral_kb);
        let mut reader = ScriptedReader {
            steps: VecDeque::from([
                Ok(burst[..MAX_INBOUND_BYTES_PER_POLL].to_vec()),
                Ok(burst[MAX_INBOUND_BYTES_PER_POLL..].to_vec()),
            ]),
        };

        let mut rx_buf = Vec::new();
        let mut latest_npad = None;
        let mut latest_keyboard = Some(pressed_kb);

        // Poll 1: exact 4096 B cap -> 146 VRIN decoded, 8 B of neutral VRKB retained in rx_buf.
        let poll1 = FrameStreamClient::poll_inputs_from_reader(
            &mut reader,
            &mut rx_buf,
            &mut latest_npad,
            &mut latest_keyboard,
        )
        .unwrap();
        assert_eq!(poll1.len(), 146);
        assert!(
            poll1
                .iter()
                .all(|pkt| matches!(pkt, InboundInputPacket::Npad(_)))
        );
        assert_eq!(rx_buf.len(), 8);
        assert_eq!(latest_keyboard, Some(pressed_kb));

        // Poll 2: remaining 4096 B -> 36 B completing neutral VRKB + 145 VRIN, total 291 VRIN.
        let poll2 = FrameStreamClient::poll_inputs_from_reader(
            &mut reader,
            &mut rx_buf,
            &mut latest_npad,
            &mut latest_keyboard,
        )
        .unwrap();
        assert_eq!(poll2.len(), 146);
        assert_eq!(poll2[0], InboundInputPacket::Keyboard(neutral_kb));
        assert!(
            poll2[1..]
                .iter()
                .all(|pkt| matches!(pkt, InboundInputPacket::Npad(_)))
        );
        assert_eq!(poll1.len() + poll2[1..].len(), 291);
        assert_eq!(latest_keyboard, Some(neutral_kb));
        assert_eq!(rx_buf.len(), 0);

        // Transport errors propagate as Err(reason).
        let mut err_reader = ScriptedReader {
            steps: VecDeque::from([Err(io::Error::new(io::ErrorKind::ConnectionReset, "reset"))]),
        };
        assert!(
            FrameStreamClient::poll_inputs_from_reader(
                &mut err_reader,
                &mut rx_buf,
                &mut latest_npad,
                &mut latest_keyboard,
            )
            .is_err()
        );
    }

    #[test]
    fn poll_inputs_preserves_split_vrkb_across_full_budget_polls() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let pressed_kb = HidKeyboardSample {
            modifier: 0x02,
            keys: [1 << 4, 0, 0, 0],
        };
        let neutral_kb = HidKeyboardSample::default();

        let (sent_pressed_tx, sent_pressed_rx) = std::sync::mpsc::channel::<()>();
        let (send_burst_tx, send_burst_rx) = std::sync::mpsc::channel::<()>();
        let (burst_ready_tx, burst_ready_rx) = std::sync::mpsc::channel::<()>();
        let (close_tx, close_rx) = std::sync::mpsc::channel::<()>();
        let pressed_pkt = encode_test_vrkb(pressed_kb);

        let srv = std::thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let _ = sock.set_nodelay(true);
            sock.write_all(&pressed_pkt).unwrap();
            sent_pressed_tx.send(()).unwrap();
            send_burst_rx.recv().unwrap();
            let burst = build_split_vrkb_burst(neutral_kb);
            sock.write_all(&burst).unwrap();
            burst_ready_tx.send(()).unwrap();
            let _ = close_rx.recv_timeout(Duration::from_secs(2));
            drop(sock);
        });

        let mut client = FrameStreamClient::connect(addr).unwrap();
        sent_pressed_rx.recv().unwrap();
        for _ in 0..50 {
            let _ = client.poll_inputs();
            if client.latest_keyboard() == Some(pressed_kb) {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(client.latest_keyboard(), Some(pressed_kb));
        assert_eq!(client.reader.rx_buf.len(), 0);

        send_burst_tx.send(()).unwrap();
        burst_ready_rx.recv().unwrap();

        // Drain the 8192 B burst in a bounded loop to stay immune to OS loopback TCP
        // segmentation while verifying all 291 VRIN + neutral VRKB arrive intact without
        // evicting the split VRKB header across full-budget polls.
        let mut all_pkts = Vec::with_capacity(292);
        let deadline = Instant::now() + Duration::from_secs(2);
        while all_pkts.len() < 292 && Instant::now() < deadline {
            let batch = client.poll_inputs();
            assert!(batch.len() <= 146);
            if batch.is_empty() {
                std::thread::sleep(Duration::from_millis(5));
            } else {
                all_pkts.extend(batch);
            }
        }
        assert_eq!(all_pkts.len(), 292);
        assert_eq!(all_pkts[146], InboundInputPacket::Keyboard(neutral_kb));
        assert_eq!(
            all_pkts
                .iter()
                .filter(|pkt| matches!(pkt, InboundInputPacket::Npad(_)))
                .count(),
            291
        );
        assert_eq!(client.latest_keyboard(), Some(neutral_kb));
        assert_eq!(client.reader.rx_buf.len(), 0);
        assert!(!client.is_disconnected());

        let _ = close_tx.send(());
        srv.join().unwrap();
    }

    #[test]
    fn vrtm_zero_pixel_telemetry_encode_and_tcp_wire_roundtrip() {
        let hdr = FrameStreamHeader {
            width: 1920,
            height: 1080,
            frame_index: 77,
            steps: 123_456_789,
            draws_3d: 42,
            clears_3d: 5,
        };
        let encoded = hdr.encode_vrtm();
        assert_eq!(encoded.len(), VRFR_HEADER_SIZE);
        assert_eq!(&encoded[0..4], &VRTM_MAGIC);
        assert_eq!(u32::from_le_bytes(encoded[4..8].try_into().unwrap()), 1920);
        assert_eq!(u32::from_le_bytes(encoded[8..12].try_into().unwrap()), 1080);
        assert_eq!(u64::from_le_bytes(encoded[12..20].try_into().unwrap()), 77);
        assert_eq!(
            u64::from_le_bytes(encoded[20..28].try_into().unwrap()),
            123_456_789
        );
        assert_eq!(u32::from_le_bytes(encoded[28..32].try_into().unwrap()), 42);
        assert_eq!(u32::from_le_bytes(encoded[32..36].try_into().unwrap()), 5);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            sock.read_to_end(&mut buf).unwrap();
            buf
        });

        let client = FrameStreamClient::connect_for_flag(addr, "--input-tcp").unwrap();
        let (reader, mut writer) = client.split();
        assert!(writer.send_telemetry(hdr));
        assert_eq!(writer.frames_sent(), 1);
        assert_eq!(writer.send_errors(), 0);
        drop(writer);
        drop(reader);

        let received = srv.join().unwrap();
        // Strictly 36 bytes on the wire: zero pixel bytes follow `VRTM`.
        assert_eq!(received.len(), VRFR_HEADER_SIZE);
        assert_eq!(received.as_slice(), &encoded);
    }

    #[test]
    fn vrau_audio_control_packet_decodes_and_coexists_with_vrin() {
        let mut pkt = [0_u8; VRAU_PACKET_SIZE];
        pkt[0..4].copy_from_slice(b"VRAU");
        pkt[4..6].copy_from_slice(&145_u16.to_le_bytes());
        pkt[6] = 0;
        let ctrl = decode_vrau_packet(&pkt).unwrap();
        assert_eq!(ctrl.volume_percent, 145);
        assert!(!ctrl.muted);
        assert!((ctrl.effective_gain() - 1.45).abs() < 0.001);

        let mut muted_pkt = [0_u8; VRAU_PACKET_SIZE];
        muted_pkt[0..4].copy_from_slice(b"VRAU");
        muted_pkt[4..6].copy_from_slice(&250_u16.to_le_bytes()); // clamped to 200
        muted_pkt[6] = 1;
        let muted_ctrl = decode_vrau_packet(&muted_pkt).unwrap();
        assert_eq!(muted_ctrl.volume_percent, 200);
        assert!(muted_ctrl.muted);
        assert_eq!(muted_ctrl.effective_gain(), 0.0);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut stream = Vec::new();
            stream.extend_from_slice(&pkt);
            stream.extend_from_slice(&muted_pkt);
            sock.write_all(&stream).unwrap();
            thread::sleep(Duration::from_millis(80));
        });

        let client = FrameStreamClient::connect(addr).unwrap();
        let (mut reader, _writer) = client.split();
        let mut got = None;
        for _ in 0..50 {
            let _ = reader.poll_inputs();
            if let Some(a) = reader.take_pending_audio() {
                got = Some(a);
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(got.is_some());
        assert_eq!(reader.take_pending_audio(), None);
        srv.join().unwrap();
    }

    #[test]
    fn live_settings_and_small_reports_cross_the_socket_until_the_launcher_leaves() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = FrameStreamClient::connect(listener.local_addr().unwrap()).unwrap();
        let (mut launcher, _) = listener.accept().unwrap();
        let (mut reader, mut writer) = client.split();

        let rate = DisplayRatePacket {
            target_fps: 30,
            swap_interval: 2,
            refresh_hz: 60,
        };
        let builds = viberden_gpu_vk::ShaderBuildSnapshot {
            building: 1,
            built: 9,
            reused: 0,
        };
        assert!(writer.send_rate(rate));
        assert!(writer.send_shader_builds(builds));
        let mut received = [0_u8; VRFR_HEADER_SIZE * 2];
        launcher
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        launcher.read_exact(&mut received).unwrap();
        let (first, second) = received.split_at(VRFR_HEADER_SIZE);
        assert_eq!(first, rate.encode_vrrt());
        assert_eq!(second, encode_vrsh(builds));

        let live = *b"VRLC\x05\x02\x28\x01\x03\x01\0\0";
        assert_eq!(reader.take_pending_live(), None);
        launcher.write_all(&live).unwrap();
        let mut taken = None;
        for _ in 0..200 {
            let _ = reader.poll_inputs();
            taken = reader.take_pending_live();
            if taken.is_some() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(taken, Some(live));
        assert_eq!(reader.take_pending_live(), None, "delivered once");

        // A setting from a launcher that is gone must not reach the game later.
        reader.pending_live = Some(live);
        reader.mark_disconnected("test");
        assert_eq!(reader.pending_live, None);
        assert_eq!(reader.take_pending_live(), None);
        assert!(!writer.send_rate(rate));
        assert!(!writer.send_shader_builds(builds));
    }
}
