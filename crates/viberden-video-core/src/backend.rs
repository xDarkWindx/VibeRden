//! Decoder backend seen by the session. The app layer implements it over `viberden-video-dec`;
//! tests implement it with synthetic pictures. One call per packet or picture, never per pixel.

use std::fmt;

use crate::codec::Codec;

/// A decoded 8-bit 4:2:0 picture with tightly packed rows.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct Picture {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Full (`0..=255`) rather than limited (`16..=235`) range.
    pub full_range: bool,
    /// Submission id of the packet that produced it.
    pub submission_id: u64,
    /// Planes.
    pub planes: PicturePlanes,
}

/// Plane storage of a [`Picture`]; chroma is `ceil(width / 2) x ceil(height / 2)`.
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub enum PicturePlanes {
    /// Y, U and V planes.
    Yuv420 {
        /// `width * height` bytes.
        y: Vec<u8>,
        /// `chroma_width * chroma_height` bytes.
        u: Vec<u8>,
        /// `chroma_width * chroma_height` bytes.
        v: Vec<u8>,
    },
    /// Y plane and interleaved UV plane.
    Nv12 {
        /// `width * height` bytes.
        y: Vec<u8>,
        /// `2 * chroma_width * chroma_height` bytes.
        uv: Vec<u8>,
    },
}

impl Picture {
    /// Chroma plane width.
    #[must_use]
    pub const fn chroma_width(&self) -> u32 {
        self.width.div_ceil(2)
    }

    /// Chroma plane height.
    #[must_use]
    pub const fn chroma_height(&self) -> u32 {
        self.height.div_ceil(2)
    }

    /// Whether the plane sizes match the dimensions (backends must only return such pictures).
    #[must_use]
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "products of two u32 dimensions fit u64; chroma uses half dimensions"
    )]
    pub fn is_consistent(&self) -> bool {
        let luma = u64::from(self.width) * u64::from(self.height);
        let chroma = u64::from(self.chroma_width()) * u64::from(self.chroma_height());
        let len = |v: &Vec<u8>| u64::try_from(v.len()).unwrap_or(u64::MAX);
        match &self.planes {
            PicturePlanes::Yuv420 { y, u, v } => {
                len(y) == luma && len(u) == chroma && len(v) == chroma
            }
            PicturePlanes::Nv12 { y, uv } => len(y) == luma && len(uv) == chroma * 2,
        }
    }
}

/// A backend failure, reported to the guest as a recoverable codec error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendError {
    /// No backend in this build, or it has no decoder for the codec.
    Unavailable(String),
    /// The bitstream was rejected.
    InvalidData(String),
    /// A picture the emulator cannot store (bit depth, chroma format).
    Unsupported(String),
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable(m) => write!(f, "decoder unavailable: {m}"),
            Self::InvalidData(m) => write!(f, "invalid bitstream: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported picture: {m}"),
        }
    }
}

/// Opens stream decoders.
pub trait VideoBackend: Send + Sync + fmt::Debug {
    /// Backend name for the log (`ffmpeg 9.0.2`, `none`).
    fn name(&self) -> String;
    /// Opens a decoder; `extradata` is H.264 codec-specific data or empty.
    fn open(&self, codec: Codec, extradata: &[u8]) -> Result<Box<dyn StreamDecoder>, BackendError>;
}

/// One stream. Pictures come out in presentation order, tagged with their submission id.
pub trait StreamDecoder: Send + fmt::Debug {
    /// Decodes one packet, appending the pictures it completes (zero or more).
    fn decode(
        &mut self,
        packet: &[u8],
        submission_id: u64,
        out: &mut Vec<Picture>,
    ) -> Result<(), BackendError>;
    /// Ends the stream, appending every remaining picture; the decoder then restarts clean.
    fn drain(&mut self, out: &mut Vec<Picture>) -> Result<(), BackendError>;
    /// Drops every buffered packet and picture.
    fn flush(&mut self);
}

/// A backend with no decoders: every open fails (builds without `FFmpeg`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoBackend;

impl VideoBackend for NoBackend {
    fn name(&self) -> String {
        String::from("none")
    }

    fn open(&self, codec: Codec, _: &[u8]) -> Result<Box<dyn StreamDecoder>, BackendError> {
        Err(BackendError::Unavailable(format!(
            "{} (no video backend in this build)",
            codec.label()
        )))
    }
}
