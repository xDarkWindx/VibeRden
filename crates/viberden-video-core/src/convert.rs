//! Writes a decoded [`Picture`] into one image of a pool, in the pool's storage format.
//!
//! NV12 pools get the planes copied at the pool pitch. RGBA pools get BT.709 RGB (table and
//! rounding from Vibeden `native_video_layout.h`, `NativeVideoYuv709Table`) swizzled block
//! linear with the Ampere intra-GOB swap, as the Switch 2 GPU samples them.

use viberden_gpu_core::maxwell::exec::{
    BlockLinearSubrect, BlockLinearSurfaceDesc, swizzle_subrect_turing,
};

use crate::backend::{Picture, PicturePlanes};
type RowPair<'a> = (&'a [u8], &'a [u8], bool);
use crate::layout::{ImageFormat, ImageLayout, RGBA_BLOCK_HEIGHT_LOG2};

/// Why a picture could not be written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvertError {
    /// The picture is larger than the pool's images.
    TooLarge,
    /// The picture's planes do not match its dimensions.
    Inconsistent,
    /// The block-linear swizzle rejected the surface.
    Swizzle,
}

/// BT.709 YUV to RGB with per-component terms tabulated.
#[derive(Debug)]
pub struct Yuv709Table {
    luma: [f32; 256],
    r_cr: [f32; 256],
    g_cb: [f32; 256],
    g_cr: [f32; 256],
    b_cb: [f32; 256],
}

impl Yuv709Table {
    /// Builds the table for full or limited range input.
    #[must_use]
    #[expect(clippy::cast_precision_loss, reason = "0..=255 is exact in f32")]
    pub fn new(full_range: bool) -> Self {
        let chroma_scale = if full_range { 1.0 } else { 255.0 / 224.0 };
        let mut t = Self {
            luma: [0.0; 256],
            r_cr: [0.0; 256],
            g_cb: [0.0; 256],
            g_cr: [0.0; 256],
            b_cb: [0.0; 256],
        };
        for i in 0..256_usize {
            let f = i as f32;
            let chroma = (f - 128.0) * chroma_scale;
            if let (Some(l), Some(rcr), Some(gcb), Some(gcr), Some(bcb)) = (
                t.luma.get_mut(i),
                t.r_cr.get_mut(i),
                t.g_cb.get_mut(i),
                t.g_cr.get_mut(i),
                t.b_cb.get_mut(i),
            ) {
                *l = if full_range {
                    f
                } else {
                    (f - 16.0) * (255.0 / 219.0)
                };
                *rcr = 1.5748 * chroma;
                *gcb = 0.187_324 * chroma;
                *gcr = 0.468_124 * chroma;
                *bcb = 1.8556 * chroma;
            }
        }
        t
    }

    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "float to int `as` saturates to 0..=255 and maps NaN to 0, which is the clamp"
    )]
    fn channel(value: f32) -> u8 {
        // Round half up, as Vibeden's `lround` with clamping; the f64 sum is exact for f32.
        (f64::from(value) + 0.5) as u8
    }

    /// Converts one pixel to RGBA.
    #[must_use]
    pub fn convert(&self, y: u8, u: u8, v: u8) -> [u8; 4] {
        let at = |table: &[f32; 256], i: u8| table.get(usize::from(i)).copied().unwrap_or(0.0);
        let l = at(&self.luma, y);
        [
            Self::channel(l + at(&self.r_cr, v)),
            Self::channel(l - at(&self.g_cb, u) - at(&self.g_cr, v)),
            Self::channel(l + at(&self.b_cb, u)),
            255,
        ]
    }
}

/// Fixed-point (`Q16.16`) BT.709 YUV->RGB lookup table for fast per-frame conversion.
#[derive(Debug)]
struct FastYuv709Table {
    full_range: bool,
    /// `round(luma * 65536) + 32768` (pre-biased for half-up rounding).
    luma_biased: [i32; 256],
    r_cr: [i32; 256],
    g_cb: [i32; 256],
    g_cr: [i32; 256],
    b_cb: [i32; 256],
}

impl FastYuv709Table {
    #[expect(
        clippy::cast_possible_truncation,
        reason = "Q16.16 BT.709 coefficients fit comfortably in i32"
    )]
    fn new(full_range: bool) -> Self {
        let base = Yuv709Table::new(full_range);
        let scale = 65_536.0_f64;
        let to_q16 = |v: f32| (f64::from(v) * scale).round() as i32;
        let mut t = Self {
            full_range,
            luma_biased: [0; 256],
            r_cr: [0; 256],
            g_cb: [0; 256],
            g_cr: [0; 256],
            b_cb: [0; 256],
        };
        let q16 = |src: &[f32; 256]| src.map(to_q16);
        t.luma_biased = q16(&base.luma).map(|v| v.saturating_add(32_768));
        t.r_cr = q16(&base.r_cr);
        t.g_cb = q16(&base.g_cb);
        t.g_cr = q16(&base.g_cr);
        t.b_cb = q16(&base.b_cb);
        t
    }

    #[inline]
    #[expect(clippy::cast_sign_loss, reason = "clamped to 0..=255 before the cast")]
    fn clamp_u8(q16: i32) -> u8 {
        (q16 >> 16).clamp(0, 255) as u8
    }
}

/// A byte always lands inside the 256 entries, so the compiler drops the bounds check.
#[inline]
fn lut(table: &[i32; 256], index: u8) -> i32 {
    table.get(usize::from(index)).copied().unwrap_or(0)
}

/// Reusable scratch for [`write_picture`] (kept between frames: avoids per-frame large
/// `VirtualAlloc`/`VirtualFree` cycles and redundant zeroing of the RGBA and output buffers).
#[derive(Debug, Default)]
pub struct ConvertScratch {
    rgba: Vec<u8>,
    shape: (u32, u32),
    yuv_table: Option<FastYuv709Table>,
    recycled_image: Vec<u8>,
    recycled_nv12_shape: (u32, u32, u32, u32),
}

impl ConvertScratch {
    /// Returns a previously produced output buffer for reuse on the next frame, avoiding
    /// repeated multi-megabyte OS allocations and page faults.
    pub fn recycle_image_buffer(&mut self, buf: Vec<u8>) {
        if !buf.is_empty() {
            self.recycled_image = buf;
        }
    }
}

/// Renders `picture` into a fresh image-sized buffer in `layout`'s format; bytes outside the
/// picture are zero.
#[expect(
    clippy::arithmetic_side_effects,
    reason = "indices bounded by validated 4:2:0 dimensions and plane lengths on 64-bit hosts"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one arm per output layout and chroma arrangement"
)]
pub fn write_picture(
    picture: &Picture,
    layout: &ImageLayout,
    scratch: &mut ConvertScratch,
) -> Result<Vec<u8>, ConvertError> {
    if picture.width > layout.width || picture.height > layout.height {
        return Err(ConvertError::TooLarge);
    }
    if !picture.is_consistent() {
        return Err(ConvertError::Inconsistent);
    }
    let image_len = usize::try_from(layout.image_bytes).map_err(|_| ConvertError::TooLarge)?;
    let mut image = std::mem::take(&mut scratch.recycled_image);
    let resized = image.len() != image_len;
    if resized {
        image.clear();
        image.resize(image_len, 0);
    }
    let pitch = layout.row_bytes as usize;
    let (w, h) = (picture.width as usize, picture.height as usize);
    let (cw, ch) = (
        picture.chroma_width() as usize,
        picture.chroma_height() as usize,
    );
    match layout.format {
        ImageFormat::Nv12 { chroma_offset, .. } => {
            let nv12_shape = (
                picture.width,
                picture.height,
                layout.row_bytes,
                layout.image_bytes,
            );
            if !resized && scratch.recycled_nv12_shape != nv12_shape {
                image.fill(0);
            }
            scratch.recycled_nv12_shape = nv12_shape;
            let (y_plane, chroma) = match &picture.planes {
                PicturePlanes::Yuv420 { y, .. } | PicturePlanes::Nv12 { y, .. } => {
                    (y, &picture.planes)
                }
            };
            for (row, src) in y_plane.chunks_exact(w.max(1)).take(h).enumerate() {
                let at = row.saturating_mul(pitch);
                if let Some(dst) = image.get_mut(at..at.saturating_add(w)) {
                    dst.copy_from_slice(src);
                }
            }
            let base = chroma_offset as usize;
            for row in 0..ch {
                let at = base.saturating_add(row.saturating_mul(pitch));
                let Some(dst) = image.get_mut(at..at.saturating_add(cw * 2)) else {
                    continue;
                };
                match chroma {
                    PicturePlanes::Nv12 { uv, .. } => {
                        if let Some(src) = uv.get(row * cw * 2..(row + 1) * cw * 2) {
                            dst.copy_from_slice(src);
                        }
                    }
                    PicturePlanes::Yuv420 { u, v, .. } => {
                        let (Some(us), Some(vs)) = (
                            u.get(row * cw..(row + 1) * cw),
                            v.get(row * cw..(row + 1) * cw),
                        ) else {
                            continue;
                        };
                        for ((pair, &cb), &cr) in
                            dst.as_chunks_mut::<2>().0.iter_mut().zip(us).zip(vs)
                        {
                            pair.copy_from_slice(&[cb, cr]);
                        }
                    }
                }
            }
        }
        ImageFormat::Rgba8BlockLinear => {
            scratch.recycled_nv12_shape = (0, 0, 0, 0);
            let rows = layout.image_bytes / layout.row_bytes.max(1);
            let covered_bytes = pitch.saturating_mul(rows as usize);
            if !resized
                && covered_bytes < image_len
                && let Some(tail) = image.get_mut(covered_bytes..)
            {
                tail.fill(0);
            }
            let staging_len = pitch.saturating_mul(rows as usize);
            if scratch.rgba.len() != staging_len {
                scratch.rgba = vec![0; staging_len];
                scratch.shape = (0, 0);
            }
            if scratch.shape != (picture.width, picture.height) {
                scratch.rgba.fill(0);
                scratch.shape = (picture.width, picture.height);
            }
            let table = match &scratch.yuv_table {
                Some(t) if t.full_range == picture.full_range => t,
                _ => scratch
                    .yuv_table
                    .insert(FastYuv709Table::new(picture.full_range)),
            };

            let (luma, chroma_rows): (&[u8], Vec<RowPair<'_>>) = match &picture.planes {
                PicturePlanes::Yuv420 { y, u, v } => (
                    y,
                    u.chunks_exact(cw.max(1))
                        .zip(v.chunks_exact(cw.max(1)))
                        .map(|(u, v)| (u, v, false))
                        .collect(),
                ),
                PicturePlanes::Nv12 { y, uv } => (
                    y,
                    uv.chunks_exact((cw * 2).max(1))
                        .map(|row| (row, row, true))
                        .collect(),
                ),
            };
            let pair_count = (w / 2).min(cw);
            for ((out_row, y_row), row) in scratch
                .rgba
                .chunks_exact_mut(pitch.max(1))
                .zip(luma.chunks_exact(w.max(1)))
                .zip(0..h)
            {
                let Some(&(cb_row, red_row, interleaved)) = chroma_rows.get(row / 2) else {
                    continue;
                };
                let Some(out_pairs) = out_row.get_mut(..pair_count * 8) else {
                    continue;
                };
                if interleaved {
                    for ((dst8, y2), uv2) in out_pairs
                        .as_chunks_mut::<8>()
                        .0
                        .iter_mut()
                        .zip(y_row.as_chunks::<2>().0)
                        .zip(cb_row.as_chunks::<2>().0)
                    {
                        let u = uv2[0];
                        let v = uv2[1];
                        let r_d = lut(&table.r_cr, v);
                        let g_d = lut(&table.g_cb, u) + lut(&table.g_cr, v);
                        let b_d = lut(&table.b_cb, u);
                        let l0 = lut(&table.luma_biased, y2[0]);
                        let l1 = lut(&table.luma_biased, y2[1]);
                        dst8[0] = FastYuv709Table::clamp_u8(l0 + r_d);
                        dst8[1] = FastYuv709Table::clamp_u8(l0 - g_d);
                        dst8[2] = FastYuv709Table::clamp_u8(l0 + b_d);
                        dst8[3] = 255;
                        dst8[4] = FastYuv709Table::clamp_u8(l1 + r_d);
                        dst8[5] = FastYuv709Table::clamp_u8(l1 - g_d);
                        dst8[6] = FastYuv709Table::clamp_u8(l1 + b_d);
                        dst8[7] = 255;
                    }
                } else {
                    for (((dst8, y2), &cb), &cr) in out_pairs
                        .as_chunks_mut::<8>()
                        .0
                        .iter_mut()
                        .zip(y_row.as_chunks::<2>().0)
                        .zip(cb_row)
                        .zip(red_row)
                    {
                        let u = cb;
                        let v = cr;
                        let r_d = lut(&table.r_cr, v);
                        let g_d = lut(&table.g_cb, u) + lut(&table.g_cr, v);
                        let b_d = lut(&table.b_cb, u);
                        let l0 = lut(&table.luma_biased, y2[0]);
                        let l1 = lut(&table.luma_biased, y2[1]);
                        dst8[0] = FastYuv709Table::clamp_u8(l0 + r_d);
                        dst8[1] = FastYuv709Table::clamp_u8(l0 - g_d);
                        dst8[2] = FastYuv709Table::clamp_u8(l0 + b_d);
                        dst8[3] = 255;
                        dst8[4] = FastYuv709Table::clamp_u8(l1 + r_d);
                        dst8[5] = FastYuv709Table::clamp_u8(l1 - g_d);
                        dst8[6] = FastYuv709Table::clamp_u8(l1 + b_d);
                        dst8[7] = 255;
                    }
                }
                // Trailing pixels when width is odd or exceeds `2 * cw`.
                for x in (pair_count * 2)..w {
                    let c = x / 2;
                    let (cb, cr) = if interleaved {
                        (
                            cb_row.get(c * 2).copied().unwrap_or(128),
                            red_row.get(c * 2 + 1).copied().unwrap_or(128),
                        )
                    } else {
                        (
                            cb_row.get(c).copied().unwrap_or(128),
                            red_row.get(c).copied().unwrap_or(128),
                        )
                    };
                    let l = lut(&table.luma_biased, y_row.get(x).copied().unwrap_or(0));
                    if let Some(px) = out_row
                        .get_mut(x * 4..)
                        .and_then(<[u8]>::first_chunk_mut::<4>)
                    {
                        px[0] = FastYuv709Table::clamp_u8(l + lut(&table.r_cr, cr));
                        px[1] = FastYuv709Table::clamp_u8(
                            l - lut(&table.g_cb, cb) - lut(&table.g_cr, cr),
                        );
                        px[2] = FastYuv709Table::clamp_u8(l + lut(&table.b_cb, cb));
                        px[3] = 255;
                    }
                }
            }
            let rect = BlockLinearSubrect {
                surface: BlockLinearSurfaceDesc {
                    width_bytes: layout.row_bytes,
                    height: rows,
                    depth: 1,
                    block_height_log2: RGBA_BLOCK_HEIGHT_LOG2,
                    block_depth_log2: 0,
                },
                origin_x_bytes: 0,
                origin_y: 0,
                origin_z: 0,
                extent_x_bytes: layout.row_bytes,
                num_lines: rows,
                pitch_linear: layout.row_bytes,
                reverse_linear_rows: false,
            };
            swizzle_subrect_turing(&mut image, &scratch.rgba, rect)
                .map_err(|_| ConvertError::Swizzle)?;
        }
    }
    Ok(image)
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "small fixture dimensions and counters"
)]
mod tests {
    use viberden_gpu_core::maxwell::exec::unswizzle_subrect_turing;

    use super::*;

    fn layout(kind: u32, width: u32, height: u32) -> ImageLayout {
        let mut pref = [0_u32; 16];
        pref[1] = kind;
        pref[2] = (width - 1) | ((height - 1) << 16);
        ImageLayout::from_preference(&pref, 1).unwrap()
    }

    fn yuv(
        width: u32,
        height: u32,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
        full_range: bool,
    ) -> Picture {
        Picture {
            width,
            height,
            full_range,
            submission_id: 0,
            planes: PicturePlanes::Yuv420 { y, u, v },
        }
    }

    #[test]
    fn bt709_table_matches_the_reference_points() {
        let limited = Yuv709Table::new(false);
        assert_eq!(limited.convert(16, 128, 128), [0, 0, 0, 255]);
        assert_eq!(limited.convert(235, 128, 128), [255, 255, 255, 255]);
        assert_eq!(limited.convert(126, 128, 128), [128, 128, 128, 255]);
        // Pure red in limited BT.709: Y 63, Cb 102, Cr 240.
        assert_eq!(limited.convert(63, 102, 240), [255, 1, 0, 255]);
        let full = Yuv709Table::new(true);
        assert_eq!(full.convert(128, 128, 128), [128, 128, 128, 255]);
        assert_eq!(full.convert(0, 0, 0), [0, 84, 0, 255]);
        assert_eq!(full.convert(255, 255, 255), [255, 172, 255, 255]);
        assert_eq!(full.convert(100, 128, 200), [213, 66, 100, 255]);
    }

    #[test]
    fn nv12_pools_get_planes_at_their_pitch() {
        let target = layout(1, 4, 4);
        let picture = yuv(4, 2, (1..=8).collect(), vec![20, 21], vec![30, 31], false);
        let image = write_picture(&picture, &target, &mut ConvertScratch::default()).unwrap();
        assert_eq!(image.len(), target.image_bytes as usize);
        assert_eq!(&image[..5], &[1, 2, 3, 4, 0]);
        assert_eq!(&image[256..261], &[5, 6, 7, 8, 0]);
        assert_eq!(&image[512..516], &[0; 4]);
        let ImageFormat::Nv12 { chroma_offset, .. } = target.format else {
            panic!()
        };
        let c = chroma_offset as usize;
        assert_eq!(&image[c..c + 5], &[20, 30, 21, 31, 0]);
        let nv12 = Picture {
            planes: PicturePlanes::Nv12 {
                y: vec![9; 8],
                uv: vec![40, 50, 41, 51],
            },
            ..picture
        };
        let image = write_picture(&nv12, &target, &mut ConvertScratch::default()).unwrap();
        assert_eq!(&image[256..260], &[9; 4]);
        assert_eq!(&image[c..c + 5], &[40, 50, 41, 51, 0]);
    }

    fn unswizzle(target: &ImageLayout, image: &[u8]) -> Vec<u8> {
        let rows = target.image_bytes / target.row_bytes;
        let mut linear = vec![0_u8; image.len()];
        let rect = BlockLinearSubrect {
            surface: BlockLinearSurfaceDesc {
                width_bytes: target.row_bytes,
                height: rows,
                depth: 1,
                block_height_log2: 4,
                block_depth_log2: 0,
            },
            origin_x_bytes: 0,
            origin_y: 0,
            origin_z: 0,
            extent_x_bytes: target.row_bytes,
            num_lines: rows,
            pitch_linear: target.row_bytes,
            reverse_linear_rows: false,
        };
        unswizzle_subrect_turing(&mut linear, image, rect).unwrap();
        linear
    }

    fn px(linear: &[u8], x: usize, y: usize) -> [u8; 4] {
        linear[y * 128 + x * 4..y * 128 + x * 4 + 4]
            .try_into()
            .unwrap()
    }

    #[test]
    fn rgba_pools_are_converted_and_swizzled_with_the_ampere_gob_layout() {
        // 32-pixel rows (128 bytes); a 30x8 picture leaves two columns unused.
        let target = layout(5, 32, 8);
        let mut y = vec![16_u8; 30 * 8];
        let mut u = vec![128_u8; 15 * 4];
        let mut v = vec![128_u8; 15 * 4];
        y[3 * 30 + 5] = 235;
        // Pixel (16, 2) is red: its chroma block is (8, 1).
        y[2 * 30 + 16] = 63;
        u[15 + 8] = 102;
        v[15 + 8] = 240;
        let picture = yuv(30, 8, y, u, v, false);
        let mut scratch = ConvertScratch::default();
        let linear = unswizzle(
            &target,
            &write_picture(&picture, &target, &mut scratch).unwrap(),
        );
        assert_eq!(px(&linear, 0, 0), [0, 0, 0, 255]);
        assert_eq!(px(&linear, 5, 3), [255, 255, 255, 255]);
        assert_eq!(px(&linear, 16, 2), [255, 1, 0, 255]);
        assert_eq!(px(&linear, 30, 0), [0; 4]);
        assert_eq!(px(&linear, 0, 8), [0; 4]);
        // NV12 pictures convert the same way.
        let nv12 = Picture {
            planes: PicturePlanes::Nv12 {
                y: vec![63; 30 * 8],
                uv: [102, 240].repeat(15 * 4),
            },
            ..picture.clone()
        };
        let linear = unswizzle(
            &target,
            &write_picture(&nv12, &target, &mut scratch).unwrap(),
        );
        assert_eq!(px(&linear, 29, 7), [255, 1, 0, 255]);
        // A smaller picture later clears what the larger one left in the staging buffer.
        let small = yuv(2, 2, vec![235; 4], vec![128], vec![128], false);
        let linear = unswizzle(
            &target,
            &write_picture(&small, &target, &mut scratch).unwrap(),
        );
        assert_eq!(px(&linear, 1, 1), [255, 255, 255, 255]);
        assert_eq!(px(&linear, 5, 3), [0; 4]);
    }

    #[test]
    fn every_chroma_row_and_column_lands_in_place() {
        // 6x6: three chroma rows of three samples each.
        let target = layout(1, 6, 6);
        let ImageFormat::Nv12 { chroma_offset, .. } = target.format else {
            panic!("nv12")
        };
        let c = chroma_offset as usize;
        let u: Vec<u8> = (10..19).collect();
        let v: Vec<u8> = (20..29).collect();
        let planar = yuv(6, 6, vec![1; 36], u.clone(), v.clone(), false);
        let image = write_picture(&planar, &target, &mut ConvertScratch::default()).unwrap();
        for row in 0..3 {
            let at = c + row * 256;
            let expect: Vec<u8> = (0..3)
                .flat_map(|i| [u[row * 3 + i], v[row * 3 + i]])
                .collect();
            assert_eq!(
                &image[at..at + 7],
                &[expect.as_slice(), &[0]].concat()[..],
                "row {row}"
            );
        }
        let uv: Vec<u8> = (30..48).collect();
        let interleaved = Picture {
            planes: PicturePlanes::Nv12 {
                y: vec![1; 36],
                uv: uv.clone(),
            },
            ..planar.clone()
        };
        let image = write_picture(&interleaved, &target, &mut ConvertScratch::default()).unwrap();
        for row in 0..3 {
            let at = c + row * 256;
            assert_eq!(&image[at..at + 6], &uv[row * 6..row * 6 + 6], "row {row}");
            assert_eq!(image[at + 6], 0);
        }
        // RGBA: chroma pairs of an NV12 picture are read per column.
        let rgba = layout(5, 32, 8);
        let mut uv = [128_u8; 2 * 4 * 2];
        uv[2] = 102; // column pair 1: Cb
        uv[3] = 240; // column pair 1: Cr
        let red = Picture {
            width: 4,
            height: 2,
            full_range: false,
            submission_id: 0,
            planes: PicturePlanes::Nv12 {
                y: vec![63; 8],
                uv: uv[..4].to_vec(),
            },
        };
        let linear = unswizzle(
            &rgba,
            &write_picture(&red, &rgba, &mut ConvertScratch::default()).unwrap(),
        );
        assert_eq!(px(&linear, 0, 0), [55, 55, 55, 255]);
        assert_eq!(px(&linear, 2, 1), [255, 1, 0, 255]);
        assert_eq!(px(&linear, 3, 0), [255, 1, 0, 255]);
    }

    #[test]
    fn oversized_or_inconsistent_pictures_are_refused() {
        let target = layout(1, 4, 4);
        let big = yuv(6, 2, vec![0; 12], vec![0; 3], vec![0; 3], false);
        assert_eq!(
            write_picture(&big, &target, &mut ConvertScratch::default()),
            Err(ConvertError::TooLarge)
        );
        let tall = yuv(4, 6, vec![0; 24], vec![0; 6], vec![0; 6], false);
        assert_eq!(
            write_picture(&tall, &target, &mut ConvertScratch::default()),
            Err(ConvertError::TooLarge)
        );
        let short = yuv(4, 2, vec![0; 7], vec![0; 2], vec![0; 2], false);
        assert_eq!(
            write_picture(&short, &target, &mut ConvertScratch::default()),
            Err(ConvertError::Inconsistent)
        );
        let short_nv12 = Picture {
            planes: PicturePlanes::Nv12 {
                y: vec![0; 8],
                uv: vec![0; 3],
            },
            ..short
        };
        assert_eq!(
            write_picture(&short_nv12, &target, &mut ConvertScratch::default()),
            Err(ConvertError::Inconsistent)
        );
        let short_v = yuv(4, 2, vec![0; 8], vec![0; 2], vec![0; 1], false);
        assert_eq!(
            write_picture(&short_v, &target, &mut ConvertScratch::default()),
            Err(ConvertError::Inconsistent)
        );
    }

    #[test]
    fn recycled_output_buffer_produces_exact_same_bytes_for_rgba_and_nv12() {
        let rgba_layout = layout(5, 32, 16);
        let pic = yuv(
            32,
            16,
            vec![180; 32 * 16],
            vec![100; 16 * 8],
            vec![150; 16 * 8],
            false,
        );
        let mut fresh_scratch = ConvertScratch::default();
        let expected_rgba = write_picture(&pic, &rgba_layout, &mut fresh_scratch).unwrap();

        let mut recycled_scratch = ConvertScratch::default();
        recycled_scratch.recycle_image_buffer(vec![0xCD; rgba_layout.image_bytes as usize]);
        let actual_rgba = write_picture(&pic, &rgba_layout, &mut recycled_scratch).unwrap();
        assert_eq!(actual_rgba, expected_rgba);

        let nv12_layout = layout(1, 64, 16);
        let expected_nv12 = write_picture(&pic, &nv12_layout, &mut fresh_scratch).unwrap();
        recycled_scratch.recycle_image_buffer(vec![0xEF; nv12_layout.image_bytes as usize]);
        let actual_nv12 = write_picture(&pic, &nv12_layout, &mut recycled_scratch).unwrap();
        assert_eq!(actual_nv12, expected_nv12);
    }
}
