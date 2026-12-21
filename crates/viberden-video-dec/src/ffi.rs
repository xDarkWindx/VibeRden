//! Bindings to the C bridge ABI v2 (`bridge/video_dec_bridge.h`) and the owning wrapper.

use std::ffi::{CStr, CString, c_char};
use std::ptr::{self, NonNull};
use std::sync::atomic::Ordering;

use crate::status::{ABI_VERSION, Status, classify, layout_of};
use crate::{Codec, DecoderError, Frame, LIVE_DECODERS, Received, SendOutcome, plane_lengths};

#[repr(C)]
struct VrDec {
    _opaque: [u8; 0],
}

#[repr(C)]
struct VrFrame {
    planes: [*const u8; 3],
    strides: [i32; 3],
    width: i32,
    height: i32,
    format: i32,
    av_format: i32,
    pts: i64,
    full_range: i32,
}

unsafe extern "C" {
    fn vr_dec_abi_version() -> i32;
    fn vr_dec_backend_version() -> *const c_char;
    fn vr_dec_open(codec_name: *const c_char, threads: i32, out: *mut *mut VrDec) -> i32;
    fn vr_dec_send(dec: *mut VrDec, data: *const u8, len: usize, pts: i64) -> i32;
    fn vr_dec_receive(dec: *mut VrDec, out: *mut VrFrame) -> i32;
    fn vr_dec_flush(dec: *mut VrDec);
    fn vr_dec_close(dec: *mut VrDec);
    fn vr_dec_strerror(err: i32, buf: *mut c_char, len: usize) -> i32;
}

pub(crate) fn backend_version() -> String {
    // SAFETY: the bridge returns libavutil's static, NUL-terminated version string.
    let raw = unsafe { vr_dec_backend_version() };
    if raw.is_null() {
        return String::from("unknown");
    }
    // SAFETY: `raw` is non-null and points to a static NUL-terminated string.
    unsafe { CStr::from_ptr(raw) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn backend_error(code: i32) -> DecoderError {
    let mut buf = [0 as c_char; 128];
    // SAFETY: `buf` is writable for `buf.len()` bytes; av_strerror NUL-terminates within it.
    let _ = unsafe { vr_dec_strerror(code, buf.as_mut_ptr(), buf.len()) };
    // SAFETY: `buf` is NUL-terminated (zero-initialized, and av_strerror terminates it).
    let message = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    DecoderError::Backend { code, message }
}

/// A status a call cannot return under ABI v2.
const fn protocol_error() -> DecoderError {
    DecoderError::MalformedFrame
}

/// Owner of one bridge decoder.
#[derive(Debug)]
pub(crate) struct RawDecoder {
    dec: NonNull<VrDec>,
}

// SAFETY: a libavcodec context may move between threads as long as one thread uses it at a
// time; `RawDecoder` is only reachable through `&mut` (or by value), so calls never overlap.
unsafe impl Send for RawDecoder {}

impl RawDecoder {
    pub(crate) fn open(codec: Codec, threads: u32) -> Result<Self, DecoderError> {
        // SAFETY: plain query of a constant.
        if unsafe { vr_dec_abi_version() } != ABI_VERSION {
            return Err(DecoderError::BackendUnavailable);
        }
        let name = CString::new(codec.decoder_name())
            .map_err(|_| DecoderError::CodecUnavailable(codec))?;
        let threads = i32::try_from(threads).unwrap_or(i32::MAX);
        let mut out: *mut VrDec = ptr::null_mut();
        // SAFETY: `name` is NUL-terminated and outlives the call; `out` is a valid out-pointer.
        let code = unsafe { vr_dec_open(name.as_ptr(), threads, &raw mut out) };
        match classify(code) {
            Status::Ok => {}
            Status::NoDecoder => return Err(DecoderError::CodecUnavailable(codec)),
            Status::Error(code) => return Err(backend_error(code)),
            Status::NeedInput | Status::End | Status::Full | Status::Unknown(_) => {
                return Err(protocol_error());
            }
        }
        let dec = NonNull::new(out).ok_or(DecoderError::BackendUnavailable)?;
        LIVE_DECODERS.fetch_add(1, Ordering::Relaxed);
        Ok(Self { dec })
    }

    pub(crate) fn send(&mut self, packet: &[u8], pts: i64) -> Result<SendOutcome, DecoderError> {
        if i32::try_from(packet.len()).is_err() {
            return Err(DecoderError::PacketTooLarge(packet.len()));
        }
        // SAFETY: `self.dec` is a live decoder used exclusively here; `packet` is readable for
        // `packet.len()` bytes and libavcodec copies it before returning.
        let code = unsafe { vr_dec_send(self.dec.as_ptr(), packet.as_ptr(), packet.len(), pts) };
        match classify(code) {
            Status::Ok => Ok(SendOutcome::Accepted),
            Status::Full => Ok(SendOutcome::Full),
            Status::Error(code) => Err(backend_error(code)),
            Status::NeedInput | Status::End | Status::NoDecoder | Status::Unknown(_) => {
                Err(protocol_error())
            }
        }
    }

    pub(crate) fn drain(&mut self) -> Result<(), DecoderError> {
        // SAFETY: `self.dec` is live; a zero-length send is the bridge's drain request.
        let code = unsafe { vr_dec_send(self.dec.as_ptr(), ptr::null(), 0, 0) };
        match classify(code) {
            Status::Ok => Ok(()),
            Status::Error(code) => Err(backend_error(code)),
            Status::NeedInput
            | Status::End
            | Status::Full
            | Status::NoDecoder
            | Status::Unknown(_) => Err(protocol_error()),
        }
    }

    pub(crate) fn receive(&mut self) -> Result<Received<'_>, DecoderError> {
        let mut raw = VrFrame {
            planes: [ptr::null(); 3],
            strides: [0; 3],
            width: 0,
            height: 0,
            format: 0,
            av_format: 0,
            pts: 0,
            full_range: 0,
        };
        // SAFETY: `self.dec` is live and `raw` is a valid out-struct of the ABI v2 layout.
        let code = unsafe { vr_dec_receive(self.dec.as_ptr(), &raw mut raw) };
        match classify(code) {
            Status::Ok => {}
            Status::NeedInput => return Ok(Received::NeedInput),
            Status::End => return Ok(Received::End),
            Status::Error(code) => return Err(backend_error(code)),
            Status::Full | Status::NoDecoder | Status::Unknown(_) => return Err(protocol_error()),
        }
        let layout = layout_of(raw.format).ok_or(DecoderError::UnsupportedFormat(raw.av_format))?;
        let (Ok(width), Ok(height)) = (u32::try_from(raw.width), u32::try_from(raw.height)) else {
            return Err(DecoderError::MalformedFrame);
        };
        let lengths =
            plane_lengths(layout, height, raw.strides).ok_or(DecoderError::MalformedFrame)?;
        let mut planes: [&[u8]; 3] = [&[]; 3];
        let mut strides = [0_usize; 3];
        for (index, ((plane, stride), &len)) in planes
            .iter_mut()
            .zip(strides.iter_mut())
            .zip(lengths.iter())
            .enumerate()
        {
            if len == 0 {
                continue;
            }
            let ptr = raw.planes.get(index).copied().unwrap_or(ptr::null());
            if ptr.is_null() {
                return Err(DecoderError::MalformedFrame);
            }
            // SAFETY: libavcodec allocates each plane as `linesize * rows` bytes (plus padding)
            // for the reported height, and keeps the frame alive until the next call on this
            // decoder, which needs `&mut self` and so ends the borrow handed out here.
            *plane = unsafe { std::slice::from_raw_parts(ptr, len) };
            *stride = raw
                .strides
                .get(index)
                .and_then(|&s| usize::try_from(s).ok())
                .unwrap_or(0);
        }
        Ok(Received::Frame(Frame {
            width,
            height,
            layout,
            pts: raw.pts,
            full_range: raw.full_range != 0,
            planes,
            strides,
        }))
    }

    pub(crate) fn flush(&mut self) {
        // SAFETY: `self.dec` is live and used exclusively here.
        unsafe { vr_dec_flush(self.dec.as_ptr()) };
    }
}

impl Drop for RawDecoder {
    fn drop(&mut self) {
        // SAFETY: `self.dec` was returned by `vr_dec_open` and is closed exactly once.
        unsafe { vr_dec_close(self.dec.as_ptr()) };
        LIVE_DECODERS.fetch_sub(1, Ordering::Relaxed);
    }
}
