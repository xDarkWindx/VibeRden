//! Multi-stream real-time PCM mixer, resampler, and stereo downmixer for host audio playback.
//!
//! 100% safe Rust — compiles and unit-tests identically on Windows and Linux.

use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

/// Fixed host WASAPI output sample rate (`48,000 Hz`, matching Tegra/HOS native rate).
pub const HOST_SAMPLE_RATE: u32 = 48_000;
/// Fixed host WASAPI output channel count (`2`, interleaved stereo `[L, R]`).
pub const HOST_CHANNELS: usize = 2;
/// Maximum buffered stereo frames per stream before oldest excess is trimmed (`200 ms`).
const MAX_STREAM_BUFFERED_FRAMES: usize = 9_600;
/// Target buffered stereo frames after overrun trim (`80 ms`, keeping latency tight).
const TRIM_TARGET_FRAMES: usize = 3_840;
/// Default jitter pre-roll per stream before playback starts or resumes after underrun (`20 ms`).
pub(crate) const DEFAULT_PREROLL_FRAMES: usize = 960;
/// Maximum time a non-empty stream waits in pre-roll before draining short one-shot clips (`40 ms`).
const PREROLL_FLUSH_WAIT_FRAMES: usize = 1_920;
/// Number of consecutive empty render frames before an idle stream is pruned (`2.0 s`).
const IDLE_PRUNE_FRAMES: u64 = 96_000;
/// Smooth ramp-down length in stereo frames on stream underrun to avoid audible clicks (`3 ms`).
const UNDERRUN_FADE_FRAMES: usize = 144;
/// ITU-R BS.775 / Switch center & surround stereo downmix coefficient (`1 / sqrt(2)`).
const DOWNMIX_COEFF: f32 = core::f32::consts::FRAC_1_SQRT_2;

/// Snapshot of host audio output counters.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct HostAudioDiagnostics {
    /// Total stereo frames accepted from guest streams (post-resample).
    pub submitted_frames: u64,
    /// Total stereo frames rendered to the host device.
    pub rendered_frames: u64,
    /// Number of host render callbacks that hit an underrun on an active stream.
    pub underruns: u64,
    /// Total stereo frames trimmed from stream rings to bound latency during overrun.
    pub overrun_drops: u64,
    /// Peak absolute `i16` sample observed on output (`0..=32767`).
    pub peak_abs_sample: u32,
    /// Current number of active mixer streams.
    pub active_streams: u32,
}

#[derive(Debug)]
struct StreamState {
    ring: VecDeque<[f32; 2]>,
    last_sample: [f32; 2],
    /// Remaining fade-out frames when the ring runs dry.
    fade_remaining: usize,
    /// Fractional source frame cursor for linear resampling when `sample_rate != 48_000`.
    resample_phase: f64,
    /// Last source stereo frame kept for continuity across `push_pcm_i16` chunks.
    prev_src_frame: [f32; 2],
    has_prev_src: bool,
    /// Consecutive host frames rendered while this stream's ring was empty.
    idle_frames: u64,
    /// True once at least one non-empty frame has been queued so underrun counting is meaningful.
    ever_had_audio: bool,
    /// True while accumulating the initial / post-underrun jitter pre-roll cushion.
    buffering: bool,
    /// Host frames waited in `buffering` state with queued data (flushes short one-shot clips).
    preroll_wait_frames: usize,
}

impl StreamState {
    fn new(preroll_enabled: bool) -> Self {
        Self {
            ring: VecDeque::with_capacity(4_096),
            last_sample: [0.0, 0.0],
            fade_remaining: 0,
            resample_phase: 0.0,
            prev_src_frame: [0.0, 0.0],
            has_prev_src: false,
            idle_frames: 0,
            ever_had_audio: false,
            buffering: preroll_enabled,
            preroll_wait_frames: 0,
        }
    }
}

/// Thread-safe multi-stream host PCM mixer shared between guest HOS handlers and the audio thread.
#[derive(Debug)]
pub struct HostAudioMixer {
    streams: Mutex<BTreeMap<u32, StreamState>>,
    preroll_frames: usize,
    master_volume_bits: AtomicU32,
    submitted_frames: AtomicU64,
    rendered_frames: AtomicU64,
    underruns: AtomicU64,
    overrun_drops: AtomicU64,
    peak_abs_sample: AtomicU32,
}

impl Default for HostAudioMixer {
    fn default() -> Self {
        Self::new()
    }
}

impl HostAudioMixer {
    /// Creates an empty mixer at unity master volume (`1.0`) with the default 20 ms pre-roll.
    #[must_use]
    pub fn new() -> Self {
        Self::with_preroll_frames(DEFAULT_PREROLL_FRAMES)
    }

    /// Creates an empty mixer with an explicit per-stream pre-roll threshold in stereo frames.
    #[must_use]
    pub fn with_preroll_frames(preroll_frames: usize) -> Self {
        Self {
            streams: Mutex::new(BTreeMap::new()),
            preroll_frames: preroll_frames.min(TRIM_TARGET_FRAMES),
            master_volume_bits: AtomicU32::new(1.0_f32.to_bits()),
            submitted_frames: AtomicU64::new(0),
            rendered_frames: AtomicU64::new(0),
            underruns: AtomicU64::new(0),
            overrun_drops: AtomicU64::new(0),
            peak_abs_sample: AtomicU32::new(0),
        }
    }

    /// Sets master output gain (clamped to `0.0..=2.0`, non-finite mapped to `0.0`).
    pub fn set_master_volume(&self, volume: f32) {
        let clamped = sanitize_volume(volume);
        self.master_volume_bits
            .store(clamped.to_bits(), Ordering::Relaxed);
    }

    /// Returns the current master volume.
    #[must_use]
    pub fn master_volume(&self) -> f32 {
        f32::from_bits(self.master_volume_bits.load(Ordering::Relaxed))
    }

    /// Appends interleaved signed 16-bit PCM samples for logical stream `stream_id`.
    ///
    /// Downmixes 1/2/4/6-channel inputs to stereo and linearly resamples to `48,000 Hz`.
    /// Non-blocking: excess frames past `MAX_STREAM_BUFFERED_FRAMES` drop the oldest samples.
    pub fn push_pcm_i16(
        &self,
        stream_id: u32,
        sample_rate: u32,
        channels: u32,
        volume: f32,
        samples: &[i16],
    ) {
        let ch = usize::try_from(channels).unwrap_or(0);
        if sample_rate == 0 || ch == 0 || samples.len() < ch {
            return;
        }
        let gain = sanitize_volume(volume);
        let src_frames = samples.len().checked_div(ch).unwrap_or(0);
        if src_frames == 0 {
            return;
        }

        let Ok(mut map) = self.streams.lock() else {
            return;
        };
        let preroll_enabled = self.preroll_frames > 0;
        let stream = map
            .entry(stream_id)
            .or_insert_with(|| StreamState::new(preroll_enabled));
        stream.idle_frames = 0;
        stream.ever_had_audio = true;

        let pushed: u64 = if sample_rate == HOST_SAMPLE_RATE {
            for frame_idx in 0..src_frames {
                let stereo = decode_stereo_frame(samples, frame_idx, ch, gain);
                stream.ring.push_back(stereo);
            }
            if let Some(&last) = stream.ring.back() {
                stream.prev_src_frame = last;
                stream.has_prev_src = true;
            }
            u64::try_from(src_frames).unwrap_or(0)
        } else {
            resample_push_linear(stream, samples, src_frames, ch, sample_rate, gain)
        };

        self.submitted_frames.fetch_add(pushed, Ordering::Relaxed);
        let mut sub_peak = 0_u32;
        for &s in samples {
            let scaled = (f32::from(s) * gain).abs().min(32_767.0);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "scaled is clamped to finite non-negative 0.0..=32767.0"
            )]
            let mag = scaled as u32;
            sub_peak = sub_peak.max(mag);
        }
        if sub_peak > 0 {
            self.peak_abs_sample.fetch_max(sub_peak, Ordering::Relaxed);
        }

        if stream.ring.len() > MAX_STREAM_BUFFERED_FRAMES {
            let excess = stream.ring.len().saturating_sub(TRIM_TARGET_FRAMES);
            for _ in 0..excess {
                let _ = stream.ring.pop_front();
            }
            self.overrun_drops
                .fetch_add(u64::try_from(excess).unwrap_or(0), Ordering::Relaxed);
        }
    }

    /// Removes a logical stream and discards any queued samples (on guest Stop/Flush/Close).
    pub fn clear_stream(&self, stream_id: u32) {
        if let Ok(mut map) = self.streams.lock() {
            let _ = map.remove(&stream_id);
        }
    }

    /// Mixes active streams into `out_interleaved` (`[L0, R0, L1, R1, ...]`) at `48,000 Hz`.
    pub fn render_mixed_i16(&self, out_interleaved: &mut [i16]) {
        let frames = out_interleaved.len() / HOST_CHANNELS;
        if frames == 0 {
            return;
        }
        let master = self.master_volume();
        let mut mix_buf = vec![[0.0_f32; 2]; frames];
        let mut new_underruns = 0_u64;

        if let Ok(mut map) = self.streams.lock() {
            for stream in map.values_mut() {
                if stream.buffering {
                    if stream.ring.len() >= self.preroll_frames
                        || (!stream.ring.is_empty()
                            && stream.preroll_wait_frames >= PREROLL_FLUSH_WAIT_FRAMES)
                    {
                        stream.buffering = false;
                        stream.preroll_wait_frames = 0;
                    } else {
                        if !stream.ring.is_empty() {
                            stream.preroll_wait_frames =
                                stream.preroll_wait_frames.saturating_add(frames);
                        } else {
                            stream.idle_frames = stream
                                .idle_frames
                                .saturating_add(u64::try_from(frames).unwrap_or(0));
                        }
                        continue;
                    }
                }
                let mut stream_underran = false;
                for dst in &mut mix_buf {
                    if let Some(s) = stream.ring.pop_front() {
                        stream.last_sample = s;
                        stream.fade_remaining = UNDERRUN_FADE_FRAMES;
                        stream.idle_frames = 0;
                        dst[0] += s[0];
                        dst[1] += s[1];
                    } else {
                        if stream.ever_had_audio && stream.idle_frames == 0 {
                            stream_underran = true;
                        }
                        stream.idle_frames = stream.idle_frames.saturating_add(1);
                        if stream.fade_remaining > 0 {
                            stream.fade_remaining = stream.fade_remaining.saturating_sub(1);
                            #[expect(
                                clippy::cast_precision_loss,
                                reason = "fade counters are <= 144 and exact in f32"
                            )]
                            let scale =
                                (stream.fade_remaining as f32) / (UNDERRUN_FADE_FRAMES as f32);
                            dst[0] += stream.last_sample[0] * scale;
                            dst[1] += stream.last_sample[1] * scale;
                        }
                    }
                }
                if stream_underran {
                    new_underruns = new_underruns.saturating_add(1);
                }
                // Once an underrun finishes fading to silence, re-arm the pre-roll cushion so
                // recovery does not repeatedly stutter on partial 5 ms guest chunks.
                if stream.ring.is_empty() && stream.fade_remaining == 0 && self.preroll_frames > 0 {
                    stream.buffering = true;
                    stream.preroll_wait_frames = 0;
                }
            }
            map.retain(|_, st| !st.ring.is_empty() || st.idle_frames < IDLE_PRUNE_FRAMES);
        }

        let mut local_peak = 0_u32;
        for (idx, frame) in mix_buf.iter().enumerate() {
            let l = float_to_i16(frame[0] * master);
            let r = float_to_i16(frame[1] * master);
            let base = idx.saturating_mul(HOST_CHANNELS);
            if let Some(slot) = out_interleaved.get_mut(base) {
                *slot = l;
            }
            if let Some(slot) = out_interleaved.get_mut(base.saturating_add(1)) {
                *slot = r;
            }
            let peak_l = u32::from(l.unsigned_abs()).min(32_767);
            let peak_r = u32::from(r.unsigned_abs()).min(32_767);
            local_peak = local_peak.max(peak_l).max(peak_r);
        }

        if new_underruns > 0 {
            self.underruns.fetch_add(new_underruns, Ordering::Relaxed);
        }
        self.rendered_frames
            .fetch_add(u64::try_from(frames).unwrap_or(0), Ordering::Relaxed);
        if local_peak > 0 {
            self.peak_abs_sample
                .fetch_max(local_peak, Ordering::Relaxed);
        }
    }

    /// Returns a snapshot of mixer counters for diagnostics and session logs.
    #[must_use]
    pub fn diagnostics(&self) -> HostAudioDiagnostics {
        let active_streams = self
            .streams
            .lock()
            .ok()
            .and_then(|m| u32::try_from(m.len()).ok())
            .unwrap_or(0);
        HostAudioDiagnostics {
            submitted_frames: self.submitted_frames.load(Ordering::Relaxed),
            rendered_frames: self.rendered_frames.load(Ordering::Relaxed),
            underruns: self.underruns.load(Ordering::Relaxed),
            overrun_drops: self.overrun_drops.load(Ordering::Relaxed),
            peak_abs_sample: self.peak_abs_sample.load(Ordering::Relaxed),
            active_streams,
        }
    }
}

fn sanitize_volume(volume: f32) -> f32 {
    if volume.is_finite() {
        volume.clamp(0.0, 2.0)
    } else {
        0.0
    }
}

#[inline]
fn i16_to_f32(sample: i16) -> f32 {
    f32::from(sample) * (1.0_f32 / 32_768.0_f32)
}

#[inline]
fn float_to_i16(sample: f32) -> i16 {
    if !sample.is_finite() {
        return 0;
    }
    let scaled = (sample.clamp(-1.0, 1.0) * 32_767.0_f32).round();
    #[expect(
        clippy::cast_possible_truncation,
        reason = "scaled is clamped to [-32767.0, 32767.0] before i16 conversion"
    )]
    {
        scaled as i16
    }
}

fn decode_stereo_frame(samples: &[i16], frame_idx: usize, ch: usize, gain: f32) -> [f32; 2] {
    let base = frame_idx.saturating_mul(ch);
    let read_ch = |offset: usize| -> f32 {
        samples
            .get(base.saturating_add(offset))
            .copied()
            .map_or(0.0, i16_to_f32)
    };
    let (l, r) = match ch {
        1 => {
            let m = read_ch(0);
            (m, m)
        }
        4 => {
            let fl = read_ch(0);
            let fr = read_ch(1);
            let bl = read_ch(2);
            let br = read_ch(3);
            (fl + bl * DOWNMIX_COEFF, fr + br * DOWNMIX_COEFF)
        }
        6 => {
            // Switch channel order: FL, FR, C, LFE, BL, BR.
            let fl = read_ch(0);
            let fr = read_ch(1);
            let c = read_ch(2);
            let bl = read_ch(4);
            let br = read_ch(5);
            (
                fl + c * DOWNMIX_COEFF + bl * DOWNMIX_COEFF,
                fr + c * DOWNMIX_COEFF + br * DOWNMIX_COEFF,
            )
        }
        _ => (read_ch(0), read_ch(1)),
    };
    [l * gain, r * gain]
}

fn resample_push_linear(
    stream: &mut StreamState,
    samples: &[i16],
    src_frames: usize,
    ch: usize,
    sample_rate: u32,
    gain: f32,
) -> u64 {
    let ratio = f64::from(sample_rate) / f64::from(HOST_SAMPLE_RATE);
    #[expect(
        clippy::cast_precision_loss,
        reason = "audio chunk frame counts fit well inside f64 53-bit mantissa"
    )]
    let src_len_f = src_frames as f64;
    let prev = if stream.has_prev_src {
        stream.prev_src_frame
    } else {
        decode_stereo_frame(samples, 0, ch, gain)
    };

    let mut phase = stream.resample_phase;
    let mut pushed = 0_u64;
    let mut guard = 0_usize;
    let max_out = src_frames
        .saturating_mul(4)
        .saturating_add(16)
        .min(MAX_STREAM_BUFFERED_FRAMES);
    while phase < src_len_f && guard < max_out {
        guard = guard.saturating_add(1);
        let floor_f = phase.floor();
        #[expect(
            clippy::cast_possible_truncation,
            reason = "floor_f is in [-1.0, src_len_f) and checked before indexing"
        )]
        let idx_i = floor_f as i64;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "fractional interpolation weight in [0.0, 1.0]"
        )]
        let frac = (phase - floor_f) as f32;
        let s0 = if idx_i < 0 {
            prev
        } else {
            let idx = usize::try_from(idx_i)
                .unwrap_or(0)
                .min(src_frames.saturating_sub(1));
            decode_stereo_frame(samples, idx, ch, gain)
        };
        let next_idx = usize::try_from(idx_i.saturating_add(1))
            .unwrap_or(0)
            .min(src_frames.saturating_sub(1));
        let s1 = decode_stereo_frame(samples, next_idx, ch, gain);
        let inv = 1.0_f32 - frac;
        stream
            .ring
            .push_back([s0[0] * inv + s1[0] * frac, s0[1] * inv + s1[1] * frac]);
        pushed = pushed.saturating_add(1);
        phase += ratio;
    }

    stream.resample_phase = (phase - src_len_f).max(-1.0);
    stream.prev_src_frame = decode_stereo_frame(samples, src_frames.saturating_sub(1), ch, gain);
    stream.has_prev_src = true;
    pushed
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_PREROLL_FRAMES, HOST_SAMPLE_RATE, HostAudioMixer, MAX_STREAM_BUFFERED_FRAMES,
    };

    #[test]
    fn stereo_48k_passthrough_and_mix_preserves_signal() {
        let mixer = HostAudioMixer::with_preroll_frames(0);
        let src: [i16; 8] = [
            10_000, -10_000, 12_000, -12_000, 8_000, -8_000, 4_000, -4_000,
        ];
        mixer.push_pcm_i16(1, HOST_SAMPLE_RATE, 2, 1.0, &src);

        let mut out = [0_i16; 8];
        mixer.render_mixed_i16(&mut out);
        for (a, b) in out.iter().zip(src.iter()) {
            assert!((i32::from(*a) - i32::from(*b)).abs() <= 2);
        }
        let diag = mixer.diagnostics();
        assert_eq!(diag.submitted_frames, 4);
        assert_eq!(diag.rendered_frames, 4);
        assert!(diag.peak_abs_sample >= 11_990);
    }

    #[test]
    fn resamples_32khz_and_downmixes_surround() {
        let mixer = HostAudioMixer::with_preroll_frames(0);
        // 160 frames @ 32 kHz (5 ms) -> ~240 frames @ 48 kHz.
        let mut src = Vec::with_capacity(160 * 6);
        for _ in 0..160 {
            src.extend_from_slice(&[8_000, -8_000, 4_000, 0, 2_000, -2_000]);
        }
        mixer.push_pcm_i16(2, 32_000, 6, 1.0, &src);
        let diag = mixer.diagnostics();
        assert!((238..=242).contains(&diag.submitted_frames));

        let mut out = vec![0_i16; 240 * 2];
        mixer.render_mixed_i16(&mut out);
        assert!(out[0] > 9_000);
        assert!(out[1] < -4_000);
    }

    #[test]
    fn overrun_trims_oldest_frames_to_bound_latency() {
        let mixer = HostAudioMixer::with_preroll_frames(0);
        let big = vec![1_000_i16; (MAX_STREAM_BUFFERED_FRAMES + 2_000) * 2];
        mixer.push_pcm_i16(3, HOST_SAMPLE_RATE, 2, 1.0, &big);
        let diag = mixer.diagnostics();
        assert!(diag.overrun_drops > 0);
    }

    #[test]
    fn default_preroll_buffers_without_startup_underruns_and_rearms_after_dry() {
        let mixer = HostAudioMixer::new();
        // Submit one 5 ms (240 frame) packet: below 20 ms pre-roll, so first 10 ms render is silent
        // with zero underruns.
        let chunk_5ms = vec![8_000_i16; 240 * 2];
        mixer.push_pcm_i16(7, HOST_SAMPLE_RATE, 2, 1.0, &chunk_5ms);
        let mut out_10ms = vec![0_i16; 480 * 2];
        mixer.render_mixed_i16(&mut out_10ms);
        assert!(out_10ms.iter().all(|&s| s == 0));
        assert_eq!(mixer.diagnostics().underruns, 0);

        // Push 3 more 5 ms packets (reaching 960 frames = DEFAULT_PREROLL_FRAMES): playback begins.
        for _ in 0..3 {
            mixer.push_pcm_i16(7, HOST_SAMPLE_RATE, 2, 1.0, &chunk_5ms);
        }
        assert_eq!(
            mixer.diagnostics().submitted_frames,
            DEFAULT_PREROLL_FRAMES as u64
        );
        mixer.render_mixed_i16(&mut out_10ms);
        assert!(out_10ms[0] >= 7_900);
        assert_eq!(mixer.diagnostics().underruns, 0);

        // Drain past the remaining 480 frames to trigger exactly 1 underrun + fade + re-arm.
        mixer.render_mixed_i16(&mut out_10ms);
        mixer.render_mixed_i16(&mut out_10ms);
        assert_eq!(mixer.diagnostics().underruns, 1);

        // After re-arming, a single 5 ms packet stays buffered instead of immediately underrunning.
        mixer.push_pcm_i16(7, HOST_SAMPLE_RATE, 2, 1.0, &chunk_5ms);
        mixer.render_mixed_i16(&mut out_10ms);
        assert!(out_10ms.iter().all(|&s| s == 0));
        assert_eq!(mixer.diagnostics().underruns, 1);
    }
}
