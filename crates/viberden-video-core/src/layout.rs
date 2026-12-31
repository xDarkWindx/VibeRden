//! Memory layout of a video image pool (`IGraphicsSupervisor::CreateVideoImagePool`, cmd `911`).
//!
//! Transcribed from Vibeden `native_video_layout.h` (`CalculateNativeVideoImageLayout`), which
//! measured the graphics supervisor's own size calculation over a grid of sizes.

/// How a pool stores its images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub enum ImageFormat {
    /// Kind `1`: two-plane 8-bit 4:2:0, pitch linear; luma at `0`, interleaved chroma at
    /// `chroma_offset`, both with `row_bytes` pitch.
    Nv12 {
        /// Byte offset of the chroma plane inside an image.
        chroma_offset: u32,
        /// Bytes of the luma plane (`row_bytes * height`).
        luma_bytes: u32,
        /// Bytes of the chroma plane (`row_bytes * height / 2`).
        chroma_bytes: u32,
    },
    /// Kind `5`: 8-bit RGBA, block linear with 128-row blocks (block height `log2 4`).
    Rgba8BlockLinear,
}

/// Geometry of one pool, from its 16-word preference and image count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, viberden_state::SaveState)]
pub struct ImageLayout {
    /// Pixel width of every image.
    pub width: u32,
    /// Pixel height of every image.
    pub height: u32,
    /// Bytes the pool needs for all its images.
    pub pool_bytes: u64,
    /// Bytes per row (pitch of both NV12 planes, or the block-linear row width in bytes).
    pub row_bytes: u32,
    /// Bytes of one image.
    pub image_bytes: u32,
    /// Distance between consecutive images.
    pub image_stride: u32,
    /// Storage format.
    pub format: ImageFormat,
}

/// Block height (`log2` GOBs) of RGBA pools: 128 rows per block.
pub const RGBA_BLOCK_HEIGHT_LOG2: u8 = 4;

const fn align_up(value: u64, align: u64) -> u64 {
    value.div_ceil(align).saturating_mul(align)
}

impl ImageLayout {
    /// Computes the layout of a pool of `count` images, or `None` for a preference the graphics
    /// supervisor does not accept (word 0 not `0`, kind not `1`/`5`, words `3..16` not zero,
    /// zero count, odd NV12 dimensions, or sizes past `u32`).
    #[must_use]
    pub fn from_preference(preference: &[u32; 16], count: u32) -> Option<Self> {
        let [0, kind, dims, rest @ ..] = preference else {
            return None;
        };
        if count == 0 || rest.iter().any(|&w| w != 0) {
            return None;
        }
        let width = (dims & 0xFFFF).checked_add(1)?;
        let height = (dims >> 16).checked_add(1)?;
        let (w, h, count64) = (u64::from(width), u64::from(height), u64::from(count));
        match kind {
            1 => {
                // Dimensions are at least 1, so even ones are at least 2.
                if width & 1 != 0 || height & 1 != 0 {
                    return None;
                }
                let pitch = align_up(w, 256);
                let chroma_offset = pitch.saturating_mul(align_up(h, 4));
                let image = chroma_offset
                    .saturating_add(pitch.saturating_mul(align_up(h / 2, 4)))
                    .max(4096);
                Some(Self {
                    width,
                    height,
                    pool_bytes: image.saturating_mul(count64),
                    row_bytes: u32::try_from(pitch).ok()?,
                    image_bytes: u32::try_from(image).ok()?,
                    image_stride: u32::try_from(image).ok()?,
                    format: ImageFormat::Nv12 {
                        chroma_offset: u32::try_from(chroma_offset).ok()?,
                        luma_bytes: u32::try_from(pitch.saturating_mul(h)).ok()?,
                        chroma_bytes: u32::try_from(pitch.saturating_mul(h / 2)).ok()?,
                    },
                })
            }
            5 => {
                let row = align_up(w, 16).saturating_mul(4);
                let image = row.saturating_mul(align_up(h, 128)).max(4096);
                let stride = align_up(image, 8192);
                Some(Self {
                    width,
                    height,
                    pool_bytes: stride
                        .saturating_mul(count64.saturating_sub(1))
                        .saturating_add(image),
                    row_bytes: u32::try_from(row).ok()?,
                    image_bytes: u32::try_from(image).ok()?,
                    image_stride: u32::try_from(stride).ok()?,
                    format: ImageFormat::Rgba8BlockLinear,
                })
            }
            _ => None,
        }
    }

    /// Byte offset of image `index` inside the pool.
    #[must_use]
    pub fn image_offset(&self, index: u32) -> u64 {
        u64::from(index).saturating_mul(u64::from(self.image_stride))
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "small fixture dimensions and counters"
)]
mod tests {
    use super::*;

    fn pref(kind: u32, width: u32, height: u32) -> [u32; 16] {
        let mut p = [0; 16];
        p[1] = kind;
        p[2] = (width - 1) | ((height - 1) << 16);
        p
    }

    #[test]
    fn nv12_pools_pad_pitch_and_rows() {
        let layout = ImageLayout::from_preference(&pref(1, 1920, 1080), 3).unwrap();
        assert_eq!((layout.width, layout.height), (1920, 1080));
        assert_eq!(layout.row_bytes, 2048);
        assert_eq!(
            layout.format,
            ImageFormat::Nv12 {
                chroma_offset: 2048 * 1080,
                luma_bytes: 2048 * 1080,
                chroma_bytes: 2048 * 540,
            }
        );
        assert_eq!(layout.image_bytes, 2048 * 1080 + 2048 * 540);
        assert_eq!(layout.image_stride, layout.image_bytes);
        assert_eq!(layout.pool_bytes, 3 * u64::from(layout.image_bytes));
        assert_eq!(layout.image_offset(2), 2 * u64::from(layout.image_bytes));
        // Rows round up to 4 per plane; small images use at least a page.
        let odd = ImageLayout::from_preference(&pref(1, 6, 10), 1).unwrap();
        assert_eq!(odd.row_bytes, 256);
        assert_eq!(
            odd.format,
            ImageFormat::Nv12 {
                chroma_offset: 256 * 12,
                luma_bytes: 2560,
                chroma_bytes: 1280
            }
        );
        assert_eq!(odd.image_bytes, 256 * 12 + 256 * 8);
        let rows = ImageLayout::from_preference(&pref(1, 512, 20), 1).unwrap();
        assert_eq!(rows.image_bytes, 512 * 20 + 512 * 12);
        assert!(ImageLayout::from_preference(&pref(1, 7, 10), 1).is_none());
        assert!(ImageLayout::from_preference(&pref(1, 8, 9), 1).is_none());
        assert!(ImageLayout::from_preference(&pref(1, 7, 9), 1).is_none());
    }

    #[test]
    fn rgba_pools_are_block_linear_with_8k_strides() {
        let layout = ImageLayout::from_preference(&pref(5, 2560, 1440), 2).unwrap();
        assert_eq!(layout.row_bytes, 2560 * 4);
        assert_eq!(layout.image_bytes, 2560 * 4 * 1536);
        assert_eq!(layout.image_stride, layout.image_bytes);
        assert_eq!(layout.format, ImageFormat::Rgba8BlockLinear);
        let small = ImageLayout::from_preference(&pref(5, 17, 3), 3).unwrap();
        assert_eq!(small.row_bytes, 32 * 4);
        assert_eq!(small.image_bytes, 128 * 128);
        assert_eq!(small.image_stride, 16384);
        assert_eq!(small.pool_bytes, 2 * 16384 + 16384);
        let tiny = ImageLayout::from_preference(&pref(5, 4, 4), 2).unwrap();
        assert_eq!(
            (tiny.image_bytes, tiny.image_stride, tiny.pool_bytes),
            (8192, 8192, 16384)
        );
        let mid = ImageLayout::from_preference(&pref(5, 64, 129), 1).unwrap();
        assert_eq!((mid.image_bytes, mid.image_stride), (256 * 256, 65536));
        let unaligned = ImageLayout::from_preference(&pref(5, 24, 128), 2).unwrap();
        assert_eq!(unaligned.image_bytes, 128 * 128);
        assert_eq!(unaligned.image_stride, 16384);
        let stride = ImageLayout::from_preference(&pref(5, 48, 130), 2).unwrap();
        assert_eq!(stride.image_bytes, 192 * 256);
        assert_eq!(stride.image_stride, 49152);
        assert_eq!(stride.pool_bytes, 49152 + 192 * 256);
    }

    #[test]
    fn rejected_preferences() {
        assert!(ImageLayout::from_preference(&pref(1, 64, 64), 0).is_none());
        assert!(ImageLayout::from_preference(&pref(2, 64, 64), 1).is_none());
        let mut word0 = pref(1, 64, 64);
        word0[0] = 1;
        assert!(ImageLayout::from_preference(&word0, 1).is_none());
        let mut tail = pref(5, 64, 64);
        tail[15] = 1;
        assert!(ImageLayout::from_preference(&tail, 1).is_none());
    }
}
