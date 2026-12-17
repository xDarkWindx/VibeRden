//! Status codes of the C bridge ABI v1 (`bridge/video_dec_bridge.h`), classified without the
//! backend so the mapping is tested in every build.

use crate::PixelLayout;

#[cfg_attr(
    all(not(viberden_ffmpeg), test),
    expect(dead_code, reason = "checked by the FFmpeg bridge")
)]
pub(crate) const ABI_VERSION: i32 = 2;

/// What a bridge call returned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Status {
    /// `0`: success; for `vr_dec_receive`, a picture was returned.
    Ok,
    /// `VR_DEC_NEED_INPUT`: no picture until more input is sent.
    NeedInput,
    /// `VR_DEC_END`: the drained stream has no picture left.
    End,
    /// `VR_DEC_FULL`: pictures must be received before the packet can be sent.
    Full,
    /// `VR_DEC_NO_DECODER`: libavcodec has no decoder of that name.
    NoDecoder,
    /// A negative `AVERROR` code.
    Error(i32),
    /// A positive code outside ABI v1.
    Unknown(i32),
}

pub(crate) const fn classify(code: i32) -> Status {
    match code {
        c if c < 0 => Status::Error(c),
        0 => Status::Ok,
        1 => Status::NeedInput,
        2 => Status::End,
        3 => Status::Full,
        4 => Status::NoDecoder,
        c => Status::Unknown(c),
    }
}

/// `struct vr_frame.format` to a layout, `None` for `VR_FMT_UNSUPPORTED` or anything unknown.
pub(crate) const fn layout_of(format: i32) -> Option<PixelLayout> {
    match format {
        1 => Some(PixelLayout::Yuv420p),
        2 => Some(PixelLayout::Nv12),
        3 => Some(PixelLayout::Yuv420p10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bridge_codes_classify_by_abi_v2() {
        let cases = [
            (0, Status::Ok),
            (1, Status::NeedInput),
            (2, Status::End),
            (3, Status::Full),
            (4, Status::NoDecoder),
            (5, Status::Unknown(5)),
            (-1, Status::Error(-1)),
            (i32::MIN, Status::Error(i32::MIN)),
        ];
        for (code, status) in cases {
            assert_eq!(classify(code), status, "{code}");
        }
        assert_eq!(layout_of(0), None);
        assert_eq!(layout_of(1), Some(PixelLayout::Yuv420p));
        assert_eq!(layout_of(2), Some(PixelLayout::Nv12));
        assert_eq!(layout_of(3), Some(PixelLayout::Yuv420p10));
        assert_eq!(layout_of(4), None);
    }
}
