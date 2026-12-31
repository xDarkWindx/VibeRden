//! `AAudio` playback on Android.
//!
//! One thread mixes a short piece and hands it to `AAudioStream_write`, which waits until there is
//! room: the device sets the pace, and no callback of the system ever waits for the mixer's lock.

use core::ffi::{CStr, c_char, c_void};
use core::ptr::{NonNull, null_mut};
use std::io::{Write as _, stderr};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::sync_channel;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::mixer::{HOST_CHANNELS, HOST_SAMPLE_RATE, HostAudioMixer};

// `aaudio/AAudio.h`
const AAUDIO_OK: i32 = 0;
const AAUDIO_FORMAT_PCM_I16: i32 = 1;
const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;
const AAUDIO_USAGE_GAME: i32 = 14;

/// 5 ms at 48 kHz.
const PIECE_FRAMES: usize = 240;
/// Longest wait of one write, so that the thread sees a request to stop.
const WRITE_TIMEOUT_NS: i64 = 100_000_000;
/// Pause before the device is opened again after it went away (headphones pulled out).
const REOPEN_DELAY: Duration = Duration::from_millis(200);

#[link(name = "aaudio")]
unsafe extern "C" {
    fn AAudio_createStreamBuilder(builder: *mut *mut c_void) -> i32;
    fn AAudioStreamBuilder_setFormat(builder: *mut c_void, format: i32);
    fn AAudioStreamBuilder_setChannelCount(builder: *mut c_void, channels: i32);
    fn AAudioStreamBuilder_setSampleRate(builder: *mut c_void, rate: i32);
    fn AAudioStreamBuilder_setPerformanceMode(builder: *mut c_void, mode: i32);
    fn AAudioStreamBuilder_setUsage(builder: *mut c_void, usage: i32);
    fn AAudioStreamBuilder_openStream(builder: *mut c_void, stream: *mut *mut c_void) -> i32;
    fn AAudioStreamBuilder_delete(builder: *mut c_void) -> i32;
    fn AAudioStream_requestStart(stream: *mut c_void) -> i32;
    fn AAudioStream_write(
        stream: *mut c_void,
        buffer: *const c_void,
        frames: i32,
        timeout_ns: i64,
    ) -> i32;
    fn AAudioStream_close(stream: *mut c_void) -> i32;
    fn AAudio_convertResultToText(result: i32) -> *const c_char;
}

fn check(call: &str, result: i32) -> Result<i32, String> {
    if result >= AAUDIO_OK {
        return Ok(result);
    }
    // SAFETY: Takes any number and returns a string that lives as long as the program, or null.
    let text = unsafe { AAudio_convertResultToText(result) };
    let text = if text.is_null() {
        "unknown"
    } else {
        // SAFETY: Not null, so a string that ends in NUL and is never freed.
        unsafe { CStr::from_ptr(text) }
            .to_str()
            .unwrap_or("unknown")
    };
    Err(format!("{call} failed: {text} ({result})"))
}

/// A started output stream. Lives on the thread that writes to it.
struct Stream(NonNull<c_void>);

impl Stream {
    fn open() -> Result<Self, String> {
        let mut builder = null_mut();
        // SAFETY: `builder` is writable, and the call only stores a pointer in it.
        let created = unsafe { AAudio_createStreamBuilder(&raw mut builder) };
        check("AAudio_createStreamBuilder", created)?;
        // SAFETY: `builder` came from the call above and is deleted only below.
        unsafe { AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16) };
        let channels = i32::try_from(HOST_CHANNELS).unwrap_or(2);
        // SAFETY: As above.
        unsafe { AAudioStreamBuilder_setChannelCount(builder, channels) };
        // SAFETY: As above.
        unsafe { AAudioStreamBuilder_setSampleRate(builder, HOST_SAMPLE_RATE.cast_signed()) };
        // SAFETY: As above.
        unsafe {
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
        };
        // SAFETY: As above.
        unsafe { AAudioStreamBuilder_setUsage(builder, AAUDIO_USAGE_GAME) };
        let mut stream = null_mut();
        // SAFETY: As above, and `stream` is writable.
        let opened = unsafe { AAudioStreamBuilder_openStream(builder, &raw mut stream) };
        // SAFETY: Last use of `builder`; a stream does not need it once open.
        let _ = unsafe { AAudioStreamBuilder_delete(builder) };
        check("AAudioStreamBuilder_openStream", opened)?;
        let stream =
            Self(NonNull::new(stream).ok_or("AAudioStreamBuilder_openStream gave no stream")?);
        // SAFETY: `stream` is open; it is closed only when dropped.
        let started = unsafe { AAudioStream_requestStart(stream.0.as_ptr()) };
        check("AAudioStream_requestStart", started)?;
        Ok(stream)
    }

    /// Writes `samples` (whole stereo frames) and returns how many frames the device took.
    fn write(&self, samples: &[i16]) -> Result<usize, String> {
        let frames = i32::try_from(samples.len() / HOST_CHANNELS).unwrap_or(0);
        // SAFETY: The stream is open, takes 16-bit stereo, and `samples` holds `frames` of them.
        let written = unsafe {
            AAudioStream_write(
                self.0.as_ptr(),
                samples.as_ptr().cast(),
                frames,
                WRITE_TIMEOUT_NS,
            )
        };
        let written = check("AAudioStream_write", written)?;
        Ok(usize::try_from(written).unwrap_or(0))
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        // SAFETY: Open until here, and nobody else has the pointer.
        let _ = unsafe { AAudioStream_close(self.0.as_ptr()) };
    }
}

fn play(mixer: &HostAudioMixer, stop: &AtomicBool, mut stream: Option<Stream>) {
    let mut piece = [0_i16; PIECE_FRAMES * HOST_CHANNELS];
    while !stop.load(Ordering::Relaxed) {
        let Some(open) = &stream else {
            thread::sleep(REOPEN_DELAY);
            stream = Stream::open().ok();
            continue;
        };
        mixer.render_mixed_i16(&mut piece);
        let mut rest = piece.as_slice();
        while !rest.is_empty() && !stop.load(Ordering::Relaxed) {
            match open.write(rest) {
                Ok(frames) => {
                    let taken = frames.saturating_mul(HOST_CHANNELS);
                    rest = rest.get(taken..).unwrap_or(&[]);
                }
                Err(why) => {
                    let _ = writeln!(stderr(), "[Audio] {why}; opening the device again");
                    stream = None;
                    break;
                }
            }
        }
    }
}

/// The playback thread. Dropping it stops the sound and waits for the thread.
#[derive(Debug)]
pub(crate) struct AAudioThread {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl AAudioThread {
    pub(crate) fn spawn(mixer: Arc<HostAudioMixer>) -> Result<Self, String> {
        let stop = Arc::new(AtomicBool::new(false));
        let (opened, wait_opened) = sync_channel(1);
        let thread = thread::Builder::new()
            .name(String::from("viberden-aaudio"))
            .spawn({
                let stop = Arc::clone(&stop);
                move || match Stream::open() {
                    Ok(stream) => {
                        let _ = opened.send(Ok(()));
                        play(&mixer, &stop, Some(stream));
                    }
                    Err(why) => {
                        let _ = opened.send(Err(why));
                    }
                }
            })
            .map_err(|e| format!("cannot start the sound thread: {e}"))?;
        wait_opened
            .recv()
            .map_err(|_| String::from("the sound thread ended early"))??;
        Ok(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for AAudioThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
