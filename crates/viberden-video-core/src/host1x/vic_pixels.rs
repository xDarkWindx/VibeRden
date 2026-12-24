//! The pixels of the VIC compositor: rows of decoded pictures, color matrices and output planes.
//!
//! Everything works on whole rows of bytes, a plane for each channel, so that the compiler turns
//! the loops into vector instructions. A movie goes through here pixel by pixel.

use core::ops::Range;

use crate::backend::{Picture, PicturePlanes};

/// Row `row` of a plane, as far as the plane has it.
fn row_of(plane: &[u8], row: usize, stride: usize, width: usize) -> &[u8] {
    let start = row.saturating_mul(stride).min(plane.len());
    let end = start.saturating_add(width).min(plane.len());
    plane.get(start..end).unwrap_or(&[])
}

/// The composed picture: red or luma, green or Cb, blue or Cr, and alpha.
#[derive(Default)]
pub(super) struct OutputPlanes {
    channels: [Vec<u8>; 4],
}

impl OutputPlanes {
    pub(super) fn resize(&mut self, pixels: usize) {
        for channel in &mut self.channels {
            channel.resize(pixels, 0);
        }
    }

    #[cfg(test)]
    pub(super) fn set_channels(&mut self, channels: [&[u8]; 4]) {
        self.channels = channels.map(<[u8]>::to_vec);
    }

    /// `width` pixels of row `y`, or nothing if the surface has no such row.
    pub(super) fn row(&self, y: usize, stride: usize, width: usize) -> Option<[&[u8]; 4]> {
        let start = y.saturating_mul(stride);
        let pixels = start..start.saturating_add(width);
        let [red, green, blue, alpha] = &self.channels;
        Some([
            red.get(pixels.clone())?,
            green.get(pixels.clone())?,
            blue.get(pixels.clone())?,
            alpha.get(pixels)?,
        ])
    }

    fn pixels_mut(&mut self, pixels: Range<usize>) -> Option<[&mut [u8]; 4]> {
        let [red, green, blue, alpha] = &mut self.channels;
        Some([
            red.get_mut(pixels.clone())?,
            green.get_mut(pixels.clone())?,
            blue.get_mut(pixels.clone())?,
            alpha.get_mut(pixels)?,
        ])
    }
}

/// One row of a decoded picture, with a chroma sample for each luma sample.
#[derive(Default)]
pub(super) struct PictureRow {
    /// Luma, Cb and Cr.
    channels: [Vec<u8>; 3],
}

impl PictureRow {
    /// Loads `width` samples of row `y`. Samples that the picture lacks are black.
    fn load(&mut self, picture: &Picture, y: usize, width: usize) {
        let size = |v: u32| usize::try_from(v).unwrap_or(0);
        let (stride, chroma_stride) = (size(picture.width), size(picture.chroma_width()));
        let pairs = width.div_ceil(2);
        let [luma, blues, reds] = &mut self.channels;
        for chroma in [&mut *blues, &mut *reds] {
            chroma.clear();
            chroma.resize(pairs.saturating_mul(2), 128);
        }
        let blues = blues.as_chunks_mut::<2>().0;
        let reds = reds.as_chunks_mut::<2>().0;
        let picture_luma = match &picture.planes {
            PicturePlanes::Yuv420 { y: luma, u, v } => {
                for (out, plane) in [(blues, u), (reds, v)] {
                    let samples = row_of(plane, y >> 1, chroma_stride, pairs);
                    for (pair, &sample) in out.iter_mut().zip(samples) {
                        *pair = [sample; 2];
                    }
                }
                luma
            }
            PicturePlanes::Nv12 { y: luma, uv } => {
                let (stride, width) = (chroma_stride.saturating_mul(2), pairs.saturating_mul(2));
                let samples = row_of(uv, y >> 1, stride, width).as_chunks::<2>().0;
                for ((blue, red), &[u, v]) in blues.iter_mut().zip(reds).zip(samples) {
                    *blue = [u; 2];
                    *red = [v; 2];
                }
                luma
            }
        };
        luma.clear();
        luma.extend_from_slice(row_of(picture_luma, y, stride, width));
        luma.resize(width, 16);
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct Matrix3x4 {
    pub(super) c: [[i32; 4]; 3],
    pub(super) r_shift: u32,
    pub(super) enable: bool,
}

/// What happens to the samples of a slot on their way to the output.
#[derive(Debug, Clone, Copy)]
pub(super) struct SlotColors {
    pub(super) matrix: Matrix3x4,
    pub(super) soft_clamp_low: u16,
    pub(super) soft_clamp_high: u16,
    pub(super) planar_alpha: u16,
}

impl SlotColors {
    /// The eight bits that every output format keeps of a channel, within the limits of the slot.
    /// The guest may give a lowest value above the highest one.
    #[inline]
    fn limit(&self, eight_bits: i32) -> u8 {
        let [low, high] = [self.soft_clamp_low, self.soft_clamp_high]
            .map(|limit| u8::try_from(limit >> 2).unwrap_or(u8::MAX));
        let [value, ..] = eight_bits.clamp(0, 255).to_le_bytes();
        value.max(low).min(high)
    }

    /// One line of the matrix, over samples of eight bits that count as ten.
    #[inline]
    fn converted(&self, line: [i32; 4], samples: [u8; 3]) -> u8 {
        let [y, cb, cr] = samples.map(|sample| i32::from(sample) << 2);
        let sum = y
            .wrapping_mul(line[0])
            .wrapping_add(cb.wrapping_mul(line[1]))
            .wrapping_add(cr.wrapping_mul(line[2]));
        // Eight bits of fraction, and two that no output keeps.
        self.limit((sum >> self.matrix.r_shift.min(31)).wrapping_add(line[3]) >> 10)
    }

    /// Writes a channel of the output, whose pixels past the picture have zero in every sample.
    fn write_channel(&self, channel: usize, row: [&[u8]; 3], out: &mut [u8]) {
        let [y, cb, cr] = row;
        let (inside, outside) = out.split_at_mut(y.len().min(out.len()));
        if !self.matrix.enable {
            let samples = row.get(channel).copied().unwrap_or(&[]);
            for (out, &sample) in inside.iter_mut().zip(samples) {
                *out = sample;
            }
            outside.fill(0);
            return;
        }
        let line = self.matrix.c.get(channel).copied().unwrap_or([0; 4]);
        for (((out, &y), &cb), &cr) in inside.iter_mut().zip(y).zip(cb).zip(cr) {
            *out = self.converted(line, [y, cb, cr]);
        }
        outside.fill(self.converted(line, [0; 3]));
    }

    fn write_alpha(&self, inside: usize, out: &mut [u8]) {
        let (inside, outside) = out.split_at_mut(inside.min(out.len()));
        for (out, alpha) in [(inside, self.planar_alpha), (outside, 0)] {
            let eight_bits = i32::from(alpha >> 2);
            out.fill(if self.matrix.enable {
                self.limit(eight_bits)
            } else {
                u8::try_from(eight_bits).unwrap_or(u8::MAX)
            });
        }
    }
}

/// Which row of the picture each row of the slot shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SlotScan {
    Progressive,
    /// Every pair of rows shows the first one.
    TopField,
    /// Every pair of rows shows the second one.
    BottomField,
}

/// A picture seen through a slot of `width` by `rows` pixels.
#[derive(Clone, Copy)]
pub(super) struct Slot<'a> {
    pub(super) picture: &'a Picture,
    pub(super) scan: SlotScan,
    pub(super) width: usize,
    pub(super) rows: usize,
    pub(super) colors: SlotColors,
}

impl Slot<'_> {
    fn picture_row(&self, y: usize) -> Option<usize> {
        let size = |v: u32| usize::try_from(v).unwrap_or(0);
        let (row, picture_rows) = match self.scan {
            SlotScan::Progressive => (y, size(self.picture.height)),
            SlotScan::TopField => (y & !1, size(self.picture.chroma_height()).saturating_mul(2)),
            SlotScan::BottomField => (y | 1, size(self.picture.chroma_height()).saturating_mul(2)),
        };
        (row < picture_rows.min(self.rows)).then_some(row)
    }

    /// Writes row `y` of the slot, from its column `x` on, to `to` in the output.
    pub(super) fn write_row(
        &self,
        (x, y): (usize, usize),
        to: Range<usize>,
        row: &mut PictureRow,
        output: &mut OutputPlanes,
    ) {
        if y >= self.rows {
            return;
        }
        let Some([red, green, blue, alpha]) = output.pixels_mut(to) else {
            return;
        };
        let samples = if let Some(picture_y) = self.picture_row(y) {
            let picture_width = usize::try_from(self.picture.width).unwrap_or(0);
            row.load(self.picture, picture_y, picture_width.min(self.width));
            row.channels
                .each_ref()
                .map(|samples| samples.get(x..).unwrap_or(&[]))
        } else {
            [&[][..]; 3]
        };
        for (channel, out) in [red, green, blue].into_iter().enumerate() {
            self.colors.write_channel(channel, samples, out);
        }
        self.colors.write_alpha(samples[0].len(), alpha);
    }
}

/// Writes a row of pixels in the byte order that `encode` gives to red, green, blue and alpha.
pub(super) fn encode_row(row: [&[u8]; 4], out: &mut [u8], encode: impl Fn([u8; 4]) -> [u8; 4]) {
    let [red, green, blue, alpha] = row;
    let colors = red.iter().zip(green).zip(blue).zip(alpha);
    for (out, (((&red, &green), &blue), &alpha)) in
        out.as_chunks_mut::<4>().0.iter_mut().zip(colors)
    {
        *out = encode([red, green, blue, alpha]);
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    clippy::cast_possible_truncation,
    reason = "small numbers of a test picture"
)]
mod tests {
    use super::*;

    /// The converter written pixel by pixel, in ten bits, the way the hardware is described.
    fn pixel(slot: &Slot<'_>, x: usize, y: usize) -> [u8; 4] {
        let picture = slot.picture;
        let width = picture.width as usize;
        let row = match slot.scan {
            SlotScan::Progressive => y,
            SlotScan::TopField => y - y % 2,
            SlotScan::BottomField => y - y % 2 + 1,
        };
        let rows = if slot.scan == SlotScan::Progressive {
            picture.height
        } else {
            picture.chroma_height() * 2
        };
        let inside = x < width && row < rows as usize && row < slot.rows;
        let at = (row / 2) * picture.chroma_width() as usize + x / 2;
        let (luma, cb, cr) = match &picture.planes {
            PicturePlanes::Yuv420 { y, u, v } => (y, u.get(at), v.get(at)),
            PicturePlanes::Nv12 { y, uv } => (y, uv.get(at * 2), uv.get(at * 2 + 1)),
        };
        let ten = |sample: Option<&u8>, black: u8| match (inside, sample) {
            (true, Some(sample)) => i32::from(*sample) << 2,
            (true, None) => i32::from(black) << 2,
            (false, _) => 0,
        };
        let input = [
            ten(luma.get(row * width + x), 16),
            ten(cb, 128),
            ten(cr, 128),
        ];
        let alpha = if inside {
            i32::from(slot.colors.planar_alpha)
        } else {
            0
        };
        let matrix = &slot.colors.matrix;
        let mut out = [input[0], input[1], input[2], alpha];
        if matrix.enable {
            for (out, line) in out.iter_mut().zip(&matrix.c) {
                let sum: i32 = (0..3).map(|i| input[i] * line[i]).sum();
                *out = ((sum >> matrix.r_shift) + line[3]) >> 8;
            }
            let (low, high) = (slot.colors.soft_clamp_low, slot.colors.soft_clamp_high);
            out = out.map(|v| v.max(i32::from(low)).min(i32::from(high)));
        }
        out.map(|v| u8::try_from((v >> 2).min(255)).unwrap())
    }

    fn samples(count: u32, seed: u32) -> Vec<u8> {
        (0..count)
            .map(|i| (i.wrapping_add(seed).wrapping_mul(0x9E37_79B1) >> 21) as u8)
            .collect()
    }

    fn picture(width: u32, height: u32, nv12: bool) -> Picture {
        let chroma = width.div_ceil(2) * height.div_ceil(2);
        let y = samples(width * height, 1);
        Picture {
            width,
            height,
            full_range: false,
            submission_id: 0,
            planes: if nv12 {
                let uv = samples(chroma * 2, 7);
                PicturePlanes::Nv12 { y, uv }
            } else {
                let (u, v) = (samples(chroma, 3), samples(chroma, 5));
                PicturePlanes::Yuv420 { y, u, v }
            },
        }
    }

    fn colors(enable: bool, (soft_clamp_low, soft_clamp_high): (u16, u16)) -> SlotColors {
        SlotColors {
            // BT.601 to RGB, as a game asks for it.
            matrix: Matrix3x4 {
                c: [
                    [0x4A80, 0, 0x6625, -0x3_7E80],
                    [0x4A80, -0x1914, -0x3408, 0x2_1FC0],
                    [0x4A80, 0x811A, 0, -0x4_5400],
                ],
                r_shift: 6,
                enable,
            },
            soft_clamp_low,
            soft_clamp_high,
            planar_alpha: 777,
        }
    }

    #[test]
    fn rows_give_the_pixels_of_the_plain_converter() {
        const STRIDE: usize = 24;
        let scans = [
            SlotScan::Progressive,
            SlotScan::TopField,
            SlotScan::BottomField,
        ];
        for (width, height, nv12) in [(18, 8, false), (18, 8, true), (17, 7, false), (17, 7, true)]
        {
            let picture = picture(width, height, nv12);
            for scan in scans {
                for (enable, clamp) in [(true, (0, 1023)), (true, (64, 940)), (false, (64, 940))] {
                    let slot = Slot {
                        picture: &picture,
                        scan,
                        width: 22,
                        rows: 10,
                        colors: colors(enable, clamp),
                    };
                    let mut output = OutputPlanes::default();
                    output.resize(STRIDE * 12);
                    let mut row = PictureRow::default();
                    for y in 0..12 {
                        let to = y * STRIDE + 2;
                        slot.write_row((1, y), to..to + 21, &mut row, &mut output);
                    }
                    for y in 0..12 {
                        let got = output.row(y, STRIDE, STRIDE).unwrap();
                        for x in 0..STRIDE {
                            let want = if y < 10 && (2..23).contains(&x) {
                                pixel(&slot, x - 1, y)
                            } else {
                                [0; 4]
                            };
                            let at = format!("{width}x{height} {scan:?} {enable} {x},{y}");
                            assert_eq!(got.map(|channel| channel[x]), want, "{at}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_soft_clamp_that_is_upside_down_does_not_stop_the_emulator() {
        let picture = picture(16, 2, false);
        let slot = Slot {
            picture: &picture,
            scan: SlotScan::Progressive,
            width: 16,
            rows: 2,
            colors: colors(true, (900, 100)),
        };
        let mut output = OutputPlanes::default();
        output.resize(16);
        slot.write_row((0, 0), 0..16, &mut PictureRow::default(), &mut output);
        assert_eq!(output.row(0, 16, 16).unwrap(), [[25; 16]; 4]);
    }
}
