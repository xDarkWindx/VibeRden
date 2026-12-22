//! Native decoders behind the `VideoBackend` contract of `viberden-video-core`.

use crate::{Decoder, Frame, PixelLayout, Received, SendOutcome};
use viberden_video_core::{
    backend::{BackendError, Picture, PicturePlanes, StreamDecoder, VideoBackend},
    codec::Codec,
};

/// Session-local backend for native video services.
#[derive(Debug)]
pub struct NativeBackend;
impl VideoBackend for NativeBackend {
    fn name(&self) -> String {
        crate::backend_version().unwrap_or_else(|| crate::BACKEND.into())
    }
    fn open(&self, c: Codec, extra: &[u8]) -> Result<Box<dyn StreamDecoder>, BackendError> {
        let codec = match c {
            Codec::Av1 => crate::Codec::Av1,
            Codec::H264 => crate::Codec::H264,
            Codec::Vp8 => crate::Codec::Vp8,
            Codec::Vp9 => crate::Codec::Vp9,
            Codec::Hevc => crate::Codec::Hevc,
        };
        let decoder =
            Decoder::open(codec, 0).map_err(|e| BackendError::Unavailable(e.to_string()))?;
        if !extra.is_empty() && !extra.starts_with(&[0, 0, 1]) && !extra.starts_with(&[0, 0, 0, 1])
        {
            return Err(BackendError::Unsupported(
                "expected Annex B parameter sets".into(),
            ));
        }
        Ok(Box::new(Stream {
            decoder,
            header: extra.to_vec(),
            first: true,
        }))
    }
}
#[derive(Debug)]
struct Stream {
    decoder: Decoder,
    header: Vec<u8>,
    first: bool,
}
fn invalid(e: &crate::DecoderError) -> BackendError {
    BackendError::InvalidData(e.to_string())
}
fn malformed() -> BackendError {
    BackendError::InvalidData("invalid decoded frame".into())
}
fn picture(f: &Frame<'_>) -> Result<Picture, BackendError> {
    let w = f.width as usize;
    let h = f.height as usize;
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let plane = |index: usize, width: usize, rows: usize| -> Result<Vec<u8>, BackendError> {
        let stride = *f.strides.get(index).ok_or_else(malformed)?;
        let data = f.planes.get(index).ok_or_else(malformed)?;
        if width == 0 || rows == 0 || stride < width || stride.checked_mul(rows) != Some(data.len())
        {
            return Err(malformed());
        }
        let mut out = Vec::with_capacity(width.checked_mul(rows).ok_or_else(malformed)?);
        for row in data.chunks_exact(stride) {
            out.extend_from_slice(row.get(..width).ok_or_else(malformed)?);
        }
        Ok(out)
    };
    let planes = match f.layout {
        PixelLayout::Yuv420p => PicturePlanes::Yuv420 {
            y: plane(0, w, h)?,
            u: plane(1, cw, ch)?,
            v: plane(2, cw, ch)?,
        },
        PixelLayout::Nv12 => PicturePlanes::Nv12 {
            y: plane(0, w, h)?,
            uv: plane(1, cw.checked_mul(2).ok_or_else(malformed)?, ch)?,
        },
        PixelLayout::Yuv420p10 => return Err(BackendError::Unsupported("10-bit video".into())),
    };
    Ok(Picture {
        width: f.width,
        height: f.height,
        full_range: f.full_range,
        submission_id: u64::try_from(f.pts).map_err(|_| malformed())?,
        planes,
    })
}
impl Stream {
    fn receive(&mut self, out: &mut Vec<Picture>) -> Result<bool, BackendError> {
        loop {
            match self.decoder.receive().map_err(|e| invalid(&e))? {
                Received::Frame(f) => out.push(picture(&f)?),
                Received::NeedInput => return Ok(false),
                Received::End => return Ok(true),
            }
        }
    }
}
impl StreamDecoder for Stream {
    fn decode(
        &mut self,
        packet: &[u8],
        id: u64,
        out: &mut Vec<Picture>,
    ) -> Result<(), BackendError> {
        let combined;
        let data = if self.first && !self.header.is_empty() {
            combined = [self.header.as_slice(), packet].concat();
            &combined[..]
        } else {
            packet
        };
        let pts = i64::try_from(id).map_err(|_| malformed())?;
        while self.decoder.send(data, pts).map_err(|e| invalid(&e))? == SendOutcome::Full {
            let before = out.len();
            if self.receive(out)? || out.len() == before {
                return Err(malformed());
            }
        }
        self.first = false;
        self.receive(out)?;
        Ok(())
    }
    fn drain(&mut self, out: &mut Vec<Picture>) -> Result<(), BackendError> {
        self.decoder.drain().map_err(|e| invalid(&e))?;
        if !self.receive(out)? {
            return Err(malformed());
        }
        self.flush();
        Ok(())
    }
    fn flush(&mut self) {
        self.decoder.flush();
        self.first = true;
    }
}
