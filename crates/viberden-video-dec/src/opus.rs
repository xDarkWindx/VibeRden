//! Raw Opus audio decoding via `libavcodec` (`ff_opus_decoder`) + `libswresample` for Horizon OS
//! `hwopus` (`unsafe-island`, `docs/architecture.md` §2).
//!
//! Builds without `VIBERDEN_FFMPEG_DIR` return [`DecoderError::BackendUnavailable`] on open.

use crate::DecoderError;

#[cfg(viberden_ffmpeg)]
mod raw {
    use std::ptr::{self, NonNull};

    use crate::DecoderError;
    use crate::ffi::backend_error;

    const OPUS_ABI_VERSION: i32 = 1;
    const OPUS_OK: i32 = 0;
    const OPUS_NO_DECODER: i32 = 4;
    const OPUS_BUFFER_TOO_SMALL: i32 = 5;

    #[repr(C)]
    struct VrOpusDec {
        _opaque: [u8; 0],
    }

    unsafe extern "C" {
        fn vr_opus_abi_version() -> i32;
        fn vr_opus_open(
            sample_rate: u32,
            channels: u32,
            total_streams: u32,
            stereo_streams: u32,
            mapping: *const u8,
            mapping_len: usize,
            out: *mut *mut VrOpusDec,
        ) -> i32;
        fn vr_opus_decode(
            dec: *mut VrOpusDec,
            pkt: *const u8,
            pkt_len: usize,
            reset: i32,
            out_i16: *mut i16,
            out_frames_cap: usize,
            out_frames: *mut u32,
        ) -> i32;
        fn vr_opus_close(dec: *mut VrOpusDec);
    }

    #[derive(Debug)]
    pub(crate) struct RawOpusDecoder {
        dec: NonNull<VrOpusDec>,
    }

    // SAFETY: a libavcodec/libswresample context may move across threads as long as only one
    // thread uses it at a time; all methods take `&mut self`.
    unsafe impl Send for RawOpusDecoder {}

    impl RawOpusDecoder {
        pub(crate) fn open(
            sample_rate: u32,
            channels: u32,
            total_streams: u32,
            stereo_streams: u32,
            mapping: Option<&[u8]>,
        ) -> Result<Self, DecoderError> {
            // SAFETY: plain constant query.
            if unsafe { vr_opus_abi_version() } != OPUS_ABI_VERSION {
                return Err(DecoderError::BackendUnavailable);
            }
            let (map_ptr, map_len) = match mapping {
                Some(m) => (m.as_ptr(), m.len()),
                None => (ptr::null(), 0),
            };
            let mut out: *mut VrOpusDec = ptr::null_mut();
            // SAFETY: `map_ptr` is either null or valid for `map_len` bytes during the call;
            // `out` is a valid out-pointer.
            let code = unsafe {
                vr_opus_open(
                    sample_rate,
                    channels,
                    total_streams,
                    stereo_streams,
                    map_ptr,
                    map_len,
                    &raw mut out,
                )
            };
            match code {
                OPUS_OK => {}
                OPUS_NO_DECODER => return Err(DecoderError::BackendUnavailable),
                c if c < 0 => return Err(backend_error(c)),
                _ => return Err(DecoderError::MalformedFrame),
            }
            let dec = NonNull::new(out).ok_or(DecoderError::BackendUnavailable)?;
            Ok(Self { dec })
        }

        pub(crate) fn decode_i16(
            &mut self,
            packet: &[u8],
            reset: bool,
            out_pcm: &mut [i16],
            out_frames_cap: usize,
        ) -> Result<u32, DecoderError> {
            if i32::try_from(packet.len()).is_err() {
                return Err(DecoderError::PacketTooLarge(packet.len()));
            }
            let mut out_frames: u32 = 0;
            // SAFETY: `self.dec` is live and exclusively borrowed via `&mut self`; `packet` is
            // readable for `packet.len()` bytes; `out_pcm` has capacity for at least
            // `out_frames_cap * channels` i16 samples; `out_frames` is a valid out-pointer.
            let code = unsafe {
                vr_opus_decode(
                    self.dec.as_ptr(),
                    packet.as_ptr(),
                    packet.len(),
                    i32::from(reset),
                    out_pcm.as_mut_ptr(),
                    out_frames_cap,
                    &raw mut out_frames,
                )
            };
            match code {
                OPUS_OK => Ok(out_frames),
                OPUS_BUFFER_TOO_SMALL => Err(DecoderError::BufferTooSmall),
                c if c < 0 => Err(backend_error(c)),
                _ => Err(DecoderError::MalformedFrame),
            }
        }
    }

    impl Drop for RawOpusDecoder {
        fn drop(&mut self) {
            // SAFETY: `self.dec` was allocated by `vr_opus_open` and is closed once on drop.
            unsafe { vr_opus_close(self.dec.as_ptr()) };
        }
    }
}

/// A stateful raw-packet Opus audio decoder producing interleaved signed 16-bit PCM.
#[derive(Debug)]
pub struct OpusDecoder {
    sample_rate: u32,
    channels: u32,
    #[cfg(viberden_ffmpeg)]
    raw: raw::RawOpusDecoder,
}

impl OpusDecoder {
    /// Opens a single-stream Opus decoder (`channels` in `1..=2`, `sample_rate` in
    /// `{8000, 12000, 16000, 24000, 48000}`).
    pub fn open_single(sample_rate: u32, channels: u32) -> Result<Self, DecoderError> {
        #[cfg(viberden_ffmpeg)]
        {
            let stereo = u32::from(channels == 2);
            let raw = raw::RawOpusDecoder::open(sample_rate, channels, 1, stereo, None)?;
            Ok(Self {
                sample_rate,
                channels,
                raw,
            })
        }
        #[cfg(not(viberden_ffmpeg))]
        {
            let _ = (sample_rate, channels);
            Err(DecoderError::BackendUnavailable)
        }
    }

    /// Opens a multi-stream Opus decoder with an explicit channel mapping table of length
    /// `>= channels`.
    pub fn open_multi(
        sample_rate: u32,
        channels: u32,
        total_streams: u32,
        stereo_streams: u32,
        mapping: &[u8],
    ) -> Result<Self, DecoderError> {
        #[cfg(viberden_ffmpeg)]
        {
            let raw = raw::RawOpusDecoder::open(
                sample_rate,
                channels,
                total_streams,
                stereo_streams,
                Some(mapping),
            )?;
            Ok(Self {
                sample_rate,
                channels,
                raw,
            })
        }
        #[cfg(not(viberden_ffmpeg))]
        {
            let _ = (
                sample_rate,
                channels,
                total_streams,
                stereo_streams,
                mapping,
            );
            Err(DecoderError::BackendUnavailable)
        }
    }

    /// Target output sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Output channel count.
    #[must_use]
    pub const fn channels(&self) -> u32 {
        self.channels
    }

    /// Decodes one raw RFC 6716 Opus packet into interleaved `i16` samples in `out_pcm`.
    ///
    /// Returns the number of decoded frames per channel.
    pub fn decode_i16(
        &mut self,
        packet: &[u8],
        reset: bool,
        out_pcm: &mut [i16],
    ) -> Result<u32, DecoderError> {
        let chs = usize::try_from(self.channels).unwrap_or(0);
        let Some(out_frames_cap) = out_pcm.len().checked_div(chs) else {
            return Err(DecoderError::MalformedFrame);
        };
        if packet.is_empty() {
            return Err(DecoderError::MalformedFrame);
        }
        #[cfg(viberden_ffmpeg)]
        {
            self.raw.decode_i16(packet, reset, out_pcm, out_frames_cap)
        }
        #[cfg(not(viberden_ffmpeg))]
        {
            let _ = (reset, out_frames_cap);
            Err(DecoderError::BackendUnavailable)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opus_decoder_single_and_multistream_decode_or_unavailable() {
        // Minimal valid 20 ms stereo CELT Opus packet (TOC=0xFC: config 31 = CELT FB 20ms, stereo,
        // code 0; 2 zero payload bytes decode cleanly as valid CELT frame).
        let celt_20ms_stereo: &[u8] = &[0xFC, 0xFF, 0xFE];

        match OpusDecoder::open_single(48_000, 2) {
            Ok(mut dec) => {
                let mut pcm = vec![0_i16; 960 * 2];
                let frames = dec
                    .decode_i16(celt_20ms_stereo, false, &mut pcm)
                    .expect("48 kHz stereo Opus packet should decode");
                assert_eq!(frames, 960);

                // Reset + re-decode must succeed cleanly.
                let frames_after_reset = dec
                    .decode_i16(celt_20ms_stereo, true, &mut pcm)
                    .expect("reset + decode should succeed");
                assert_eq!(frames_after_reset, 960);

                // Undersized output buffer must return BufferTooSmall.
                let mut tiny = vec![0_i16; 120 * 2];
                assert_eq!(
                    dec.decode_i16(celt_20ms_stereo, false, &mut tiny),
                    Err(DecoderError::BufferTooSmall)
                );

                // 24 kHz resampled path via libswresample.
                let mut dec24 = OpusDecoder::open_single(24_000, 2)
                    .expect("24 kHz Opus decoder should open");
                let mut pcm24 = vec![0_i16; 480 * 2];
                let frames24 = dec24
                    .decode_i16(celt_20ms_stereo, false, &mut pcm24)
                    .expect("24 kHz packet should decode via swresample");
                assert!(frames24 > 0 && frames24 <= 480, "frames24={frames24}");

                // Multi-stream 6ch (4 streams, 2 coupled) opens cleanly with family 255 mapping.
                let mapping = [0_u8, 4, 1, 2, 3, 5];
                let dec_ms = OpusDecoder::open_multi(48_000, 6, 4, 2, &mapping)
                    .expect("6ch multi-stream Opus decoder should open");
                assert_eq!(dec_ms.channels(), 6);
                assert_eq!(dec_ms.sample_rate(), 48_000);
            }
            Err(DecoderError::BackendUnavailable) => {
                assert_eq!(crate::BACKEND, "none");
            }
            Err(other) => panic!("unexpected OpusDecoder error: {other}"),
        }
    }
}
