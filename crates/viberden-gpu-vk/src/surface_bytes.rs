//! How the bytes of a surface go from its image to guest memory and back, for the shader that
//! does it on the GPU (`shaders/surface_bytes.comp`), and which bytes move when a game draws to one
//! surface where others are.

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::maxwell::block_linear_footprint_bytes;
use viberden_hw_spec::maxwell::MaxwellZetaFormat;

use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{ResidentSurfaceKey, ResidentSurfaceLayout, ranges_overlap};

/// Largest buffer that the bytes go through: every device binds this much as one storage buffer.
const MAX_BUFFER_BYTES: u64 = 128 << 20;
/// Alignment of each part of the buffer. Copies ask for that of a texel, at most 16 bytes.
const PART_ALIGN: u64 = 256;
/// Side of the group of words that one workgroup of the shader moves.
const GROUP: u32 = 8;

const TO_GUEST: u32 = 1 << 4;
const LINEAR: u32 = 1 << 5;
const TURING: u32 = 1 << 6;
const DEPTH_IS_24_BITS: u32 = 1 << 7;
const BLOCK_HEIGHT_SHIFT: u32 = 8;

/// Meaning of the words of a surface, with the numbers of the shader.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Words {
    Color = 0,
    Z32Float = 1,
    Z24S8 = 2,
    S8Z24 = 3,
    X8Z24 = 4,
    Z32FloatX24S8 = 5,
    Z16 = 6,
}

/// A surface whose bytes the shader can move: one image in one piece of memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SurfaceBytes {
    /// Physical address of the first byte.
    pub(crate) start: u64,
    pub(crate) len: u64,
    words: Words,
    width: u32,
    rows: u32,
    row_bytes: u32,
    texel_bytes: u32,
    pitch: u32,
    /// `None` for rows one after the other.
    block_height_log2: Option<u8>,
}

/// Where the color or the depth, and the stencil, are in a buffer. In bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TexelsAt {
    pub(crate) texels: u64,
    /// Texels in a row, which `vkCmdCopyBufferToImage` calls the row length.
    pub(crate) texels_row_len: u32,
    pub(crate) stencil: u64,
    pub(crate) stencil_row_len: u32,
    pub(crate) end: u64,
}

/// Push constants of one run of the shader and its size in workgroups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Job {
    pub(crate) constants: [u32; Job::WORDS],
    pub(crate) groups: (u32, u32),
}

impl Job {
    pub(crate) const WORDS: usize = 13;
}

/// The traits of the device and of the console that the bytes depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Conventions {
    pub(crate) turing_gob_swap: bool,
    /// The image keeps 24-bit depth as such, not as a float.
    pub(crate) host_depth_is_24_bits: bool,
}

impl SurfaceBytes {
    /// `None` when only the CPU can move the bytes of the surface.
    pub(crate) fn of(key: &ResidentSurfaceKey) -> Option<Self> {
        let &[(start, len)] = &*key.phys_ranges else {
            return None;
        };
        let words = if key.is_depth_stencil {
            match MaxwellZetaFormat::from_raw(key.zeta_guest_format?)? {
                MaxwellZetaFormat::Z32Float => Words::Z32Float,
                MaxwellZetaFormat::Z24UnormS8Uint => Words::Z24S8,
                MaxwellZetaFormat::S8Z24Unorm => Words::S8Z24,
                MaxwellZetaFormat::X8Z24Unorm | MaxwellZetaFormat::V8Z24Unorm => Words::X8Z24,
                MaxwellZetaFormat::Z32FloatX24S8Uint => Words::Z32FloatX24S8,
                MaxwellZetaFormat::Z16Unorm => Words::Z16,
                MaxwellZetaFormat::S8Uint => return None,
            }
        } else {
            Words::Color
        };
        let one_image = key.depth <= 1
            && !key.is_3d
            && key.array_layers <= 1
            && key.sample_count == Maxwell3dSampleCount::S1;
        let row_bytes = key.width.checked_mul(key.bpp_bytes)?;
        if !one_image
            || !key.bpp_bytes.is_power_of_two()
            || row_bytes == 0
            || key.height == 0
            || len > MAX_BUFFER_BYTES
            || !start.is_multiple_of(4)
        {
            return None;
        }
        let (pitch, block_height_log2) = match key.layout {
            ResidentSurfaceLayout::Linear { pitch_bytes } => {
                let before_last =
                    u64::from(pitch_bytes).checked_mul(u64::from(key.height.saturating_sub(1)))?;
                let used = before_last.checked_add(u64::from(row_bytes))?;
                if !pitch_bytes.is_multiple_of(4) || pitch_bytes < row_bytes || used > len {
                    return None;
                }
                (pitch_bytes, None)
            }
            ResidentSurfaceLayout::BlockLinear {
                block_height_log2, ..
            } => {
                // One slice of a block that has several is not in one piece.
                let whole =
                    block_linear_footprint_bytes(row_bytes, key.height, 1, block_height_log2, 0);
                if whole.ok()?.get() != len {
                    return None;
                }
                let block_row = row_bytes
                    .div_ceil(64)
                    .checked_mul(512_u32.checked_shl(u32::from(block_height_log2))?)?;
                (block_row, Some(block_height_log2))
            }
        };
        Some(Self {
            start,
            len,
            words,
            width: key.width,
            rows: key.height,
            row_bytes,
            texel_bytes: key.bpp_bytes,
            pitch,
            block_height_log2,
        })
    }

    pub(crate) const fn has_stencil(&self) -> bool {
        matches!(
            self.words,
            Words::Z24S8 | Words::S8Z24 | Words::Z32FloatX24S8
        )
    }

    /// Places the texels in a buffer, from `at` on.
    pub(crate) fn texels_at(&self, at: u64) -> TexelsAt {
        let align = |at: u64| at.next_multiple_of(PART_ALIGN);
        let texels = align(at);
        // Depth takes four bytes a texel whatever it takes in guest memory.
        let texel_bytes = match self.words {
            Words::Color => self.texel_bytes,
            _ => 4,
        };
        let row_len = |texel_bytes: u32| {
            let whole_words = 4_u32.checked_div(texel_bytes).unwrap_or(1).max(1);
            self.width.next_multiple_of(whole_words)
        };
        let size = |row_len: u32, texel_bytes: u32| {
            u64::from(row_len)
                .saturating_mul(u64::from(texel_bytes))
                .saturating_mul(u64::from(self.rows))
        };
        let texels_row_len = row_len(texel_bytes);
        let stencil = align(texels.saturating_add(size(texels_row_len, texel_bytes)));
        let stencil_row_len = row_len(1);
        let stencil_size = if self.has_stencil() {
            size(stencil_row_len, 1)
        } else {
            0
        };
        TexelsAt {
            texels,
            texels_row_len,
            stencil,
            stencil_row_len,
            end: stencil.saturating_add(stencil_size),
        }
    }

    /// Writes to the guest bytes at `guest_at`, which start at the physical address `guest_start`,
    /// those of this surface in `(start, length)`.
    pub(crate) fn job_to_guest(
        &self,
        texels: &TexelsAt,
        (guest_at, guest_start): (u64, u64),
        (part, part_len): (u64, u64),
        conventions: Conventions,
    ) -> Option<Job> {
        if !part.is_multiple_of(4) || !part_len.is_multiple_of(4) {
            return None;
        }
        // Only the rows of blocks, or the rows, that the part touches.
        let rows_each = self
            .block_height_log2
            .map_or(1, |log2| 8_u32.wrapping_shl(u32::from(log2)));
        let first = part.saturating_sub(self.start) / u64::from(self.pitch);
        let part_end = part.checked_add(part_len)?.checked_sub(self.start)?;
        let first_row = u32::try_from(first).ok()?.checked_mul(rows_each)?;
        let end_row = u32::try_from(part_end.div_ceil(u64::from(self.pitch)))
            .ok()?
            .checked_mul(rows_each)?
            .min(self.rows);
        let relative = |address: u64| {
            let distance = i128::from(address).checked_sub(i128::from(guest_start))?;
            i32::try_from(distance).ok()
        };
        let from = relative(part)?;
        let to = relative(part.checked_add(part_len)?)?;
        let shift = relative(self.start)?;
        self.job(
            TO_GUEST,
            texels,
            guest_at,
            (first_row, end_row),
            [shift, from, to],
            conventions,
        )
    }

    /// Reads the whole surface from the guest bytes at `guest_at`, which are those of the surface.
    pub(crate) fn job_from_guest(
        &self,
        texels: &TexelsAt,
        guest_at: u64,
        conventions: Conventions,
    ) -> Option<Job> {
        self.job(0, texels, guest_at, (0, self.rows), [0; 3], conventions)
    }

    fn job(
        &self,
        direction: u32,
        texels: &TexelsAt,
        guest_at: u64,
        (first_row, end_row): (u32, u32),
        place: [i32; 3],
        conventions: Conventions,
    ) -> Option<Job> {
        let word = |byte: u64| u32::try_from(byte / 4).ok();
        let texel_bytes = match self.words {
            Words::Color => self.texel_bytes,
            _ => 4,
        };
        let layout = self.block_height_log2.map_or(LINEAR, |log2| {
            u32::from(log2).wrapping_shl(BLOCK_HEIGHT_SHIFT)
        });
        let mut flags = self.words as u32 | direction | layout;
        if conventions.turing_gob_swap && self.block_height_log2.is_some() {
            flags |= TURING;
        }
        if conventions.host_depth_is_24_bits {
            flags |= DEPTH_IS_24_BITS;
        }
        let [shift, from, to] = place.map(i32::cast_unsigned);
        Some(Job {
            constants: [
                flags,
                word(guest_at)?,
                word(texels.texels)?,
                word(texels.stencil)?,
                texels.texels_row_len.checked_mul(texel_bytes)? / 4,
                texels.stencil_row_len / 4,
                self.row_bytes,
                first_row,
                self.rows,
                self.pitch,
                shift,
                from,
                to,
            ],
            groups: (
                self.row_bytes.div_ceil(4).div_ceil(GROUP),
                end_row.checked_sub(first_row)?.div_ceil(GROUP),
            ),
        })
    }

    /// Whether the rows of the image are the guest bytes as they are.
    fn is_plain(&self) -> bool {
        self.words == Words::Color
            && self.block_height_log2.is_none()
            && self.pitch == self.row_bytes
            && self.len == u64::from(self.row_bytes).saturating_mul(u64::from(self.rows))
            && self.row_bytes.is_multiple_of(4)
    }

    const fn end(&self) -> u64 {
        self.start.saturating_add(self.len)
    }
}

/// Bytes in a row of a surface that holds guest memory as it is.
const PLAIN_ROW_BYTES: u64 = 16 << 10;
/// Most rows of such a surface: any device has images this high.
const PLAIN_MAX_ROWS: u64 = 16 << 10;

/// The surface that holds the guest bytes from `start` on, as words: what is left of a drawn surface
/// when another one took the rest of its memory.
fn plain_surface(start: u64, row_bytes: u64, rows: u64) -> Option<ResidentSurfaceKey> {
    let pitch_bytes = u32::try_from(row_bytes).ok()?;
    Some(ResidentSurfaceKey {
        phys_ranges: Arc::from([(start, row_bytes.checked_mul(rows)?)]),
        width: pitch_bytes / 4,
        height: u32::try_from(rows).ok()?,
        depth: 1,
        is_3d: false,
        array_layers: 1,
        bpp_bytes: 4,
        layout: ResidentSurfaceLayout::Linear { pitch_bytes },
        sample_count: Maxwell3dSampleCount::S1,
        is_depth_stencil: false,
        canonical_format: vk::Format::R32_UINT,
        zeta_guest_format: None,
    })
}

/// One surface of a [`HandOver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Part {
    pub(crate) key: ResidentSurfaceKey,
    pub(crate) bytes: SurfaceBytes,
    /// Where its texels are in the buffer. `None` when they are the guest bytes themselves.
    pub(crate) texels: Option<TexelsAt>,
}

/// A surface that a game draws to where others hold what it drew before.
///
/// The hardware has one memory, so the new surface starts with the bytes that are there. They are
/// gathered in a buffer that stands for the memory from [`Self::start`] on, go from there to the new
/// surface, and what the others held around it goes to surfaces of plain bytes. Guest memory stays
/// as old as it was, and each byte keeps one surface that owes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HandOver {
    /// Physical address of the first byte in the buffer.
    pub(crate) start: u64,
    /// Guest bytes in the buffer, which come first in it.
    pub(crate) len: u64,
    pub(crate) sources: Vec<Part>,
    pub(crate) target: Part,
    /// Physical `(start, length)` of what only guest memory has.
    pub(crate) from_memory: Vec<(u64, u64)>,
    pub(crate) rest: Vec<ResidentSurfaceKey>,
    pub(crate) buffer_bytes: u64,
}

impl HandOver {
    /// `None` when the bytes have to go through guest memory.
    pub(crate) fn plan(
        target: &ResidentSurfaceKey,
        sources: &[&ResidentSurfaceKey],
    ) -> Option<Self> {
        let target_bytes = SurfaceBytes::of(target)?;
        let mut parts = sources
            .iter()
            .map(|&key| {
                ranges_overlap(&key.phys_ranges, &target.phys_ranges)
                    .then(|| Some((SurfaceBytes::of(key)?, key)))
                    .flatten()
            })
            .collect::<Option<Vec<_>>>()?;
        parts.sort_unstable_by_key(|(bytes, _)| bytes.start);
        // One byte has one surface that owes it.
        let apart = parts
            .windows(2)
            .all(|pair| matches!(pair, [(a, _), (b, _)] if a.end() <= b.start));
        if parts.is_empty() || !apart {
            return None;
        }
        // Each source reaches into the target, so together they leave no hole.
        let start = parts.first()?.0.start.min(target_bytes.start);
        let end = parts.last()?.0.end().max(target_bytes.end());
        let len = end.checked_sub(start)?;

        let mut from_memory = Vec::new();
        let mut at = target_bytes.start;
        for (part, _) in &parts {
            if at < part.start {
                from_memory.push((at, part.start.checked_sub(at)?));
            }
            at = at.max(part.end());
        }
        if at < target_bytes.end() {
            from_memory.push((at, target_bytes.end().checked_sub(at)?));
        }
        let mut rest = Vec::new();
        for (from, to) in [(start, target_bytes.start), (target_bytes.end(), end)] {
            let mut from = from;
            while from < to {
                let left = to.checked_sub(from)?;
                let (row_bytes, rows) = if left >= PLAIN_ROW_BYTES {
                    (
                        PLAIN_ROW_BYTES,
                        (left / PLAIN_ROW_BYTES).min(PLAIN_MAX_ROWS),
                    )
                } else {
                    (left, 1)
                };
                if !from.is_multiple_of(4) || !row_bytes.is_multiple_of(4) {
                    return None;
                }
                let surface = plain_surface(from, row_bytes, rows)?;
                from = from.checked_add(surface.phys_ranges.first()?.1)?;
                rest.push(surface);
            }
        }

        let mut buffer_bytes = len;
        let mut place = |bytes: SurfaceBytes, key: &ResidentSurfaceKey| {
            // An image takes its texels from a multiple of their size.
            let whole_texels = bytes
                .start
                .saturating_sub(start)
                .is_multiple_of(u64::from(bytes.texel_bytes.max(4)));
            let texels =
                (!bytes.is_plain() || !whole_texels).then(|| bytes.texels_at(buffer_bytes));
            if let Some(texels) = texels {
                buffer_bytes = texels.end;
            }
            Part {
                key: key.clone(),
                bytes,
                texels,
            }
        };
        let sources = parts
            .into_iter()
            .map(|(bytes, key)| place(bytes, key))
            .collect();
        let target = place(target_bytes, target);
        (buffer_bytes <= MAX_BUFFER_BYTES).then_some(Self {
            start,
            len,
            sources,
            target,
            from_memory,
            rest,
            buffer_bytes,
        })
    }

    /// Where the guest byte at the physical `address` is in the buffer.
    pub(crate) const fn at(&self, address: u64) -> u64 {
        address.saturating_sub(self.start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn linear(start: u64, row_bytes: u32, rows: u32) -> ResidentSurfaceKey {
        plain_surface(start, u64::from(row_bytes), u64::from(rows)).unwrap()
    }

    fn tiled(start: u64, width: u32, height: u32) -> ResidentSurfaceKey {
        let len = block_linear_footprint_bytes(width * 4, height, 1, 1, 0)
            .unwrap()
            .get();
        ResidentSurfaceKey {
            phys_ranges: Arc::from([(start, len)]),
            layout: ResidentSurfaceLayout::BlockLinear {
                block_height_log2: 1,
                block_depth_log2: 0,
            },
            ..linear(start, width * 4, height)
        }
    }

    fn ranges(keys: &[ResidentSurfaceKey]) -> Vec<(u64, u64)> {
        keys.iter()
            .flat_map(|key| key.phys_ranges.to_vec())
            .collect()
    }

    #[test]
    fn every_byte_goes_somewhere_and_comes_from_where_it_was() {
        // 0x1000..0x2000 and 0x3000..0x5000 were drawn; the new surface is on 0x1800..0x4000.
        let (low, high) = (tiled(0x1000, 64, 16), tiled(0x3000, 128, 16));
        let target = tiled(0x1800, 64, 40);
        assert_eq!(target.phys_ranges[..], [(0x1800, 0x3000)]);
        let target = ResidentSurfaceKey {
            phys_ranges: Arc::from([(0x1800, 0x2800)]),
            ..linear(0x1800, 0x100, 0x28)
        };
        let plan = HandOver::plan(&target, &[&high, &low]).unwrap();
        assert_eq!((plan.start, plan.len), (0x1000, 0x4000));
        assert_eq!(plan.from_memory, [(0x2000, 0x1000)]);
        assert_eq!(ranges(&plan.rest), [(0x1000, 0x800), (0x4000, 0x1000)]);
        assert_eq!(plan.at(0x1800), 0x800);
        // The texels of the tiled ones have their own places after the guest bytes.
        let places: Vec<TexelsAt> = plan.sources.iter().map(|s| s.texels.unwrap()).collect();
        assert_eq!(plan.sources[0].bytes.start, 0x1000);
        assert_eq!(places[0].texels, 0x4000);
        assert!(places[1].texels >= places[0].end);
        assert_eq!(plan.target.texels, None);
        assert_eq!(plan.buffer_bytes, places[1].end);
    }

    #[test]
    fn what_is_left_is_cut_into_surfaces_that_a_device_has() {
        let whole = PLAIN_ROW_BYTES * 600 + 0x200;
        let old = ResidentSurfaceKey {
            phys_ranges: Arc::from([(0x10_0000, whole)]),
            ..linear(0x10_0000, 0x200, u32::try_from(whole / 0x200).unwrap())
        };
        let new = linear(0x10_0000, 0x100, 1);
        let plan = HandOver::plan(&new, &[&old]).unwrap();
        assert!(plan.from_memory.is_empty());
        let mut at = 0x10_0100;
        for key in &plan.rest {
            assert_eq!(key.phys_ranges[0].0, at);
            at += key.phys_ranges[0].1;
            assert!(key.width <= 4096 && u64::from(key.height) <= PLAIN_MAX_ROWS);
            assert!(SurfaceBytes::of(key).unwrap().is_plain());
        }
        assert_eq!(at, 0x10_0000 + whole);
        assert_eq!(plan.rest.len(), 2);
    }

    #[test]
    fn what_the_shader_cannot_move_goes_through_memory() {
        let (old, new) = (tiled(0x1000, 64, 16), tiled(0x1800, 64, 16));
        assert!(HandOver::plan(&new, &[&old]).is_some());
        // Two layers, pieces of memory apart, two owners of a byte, and a surface elsewhere.
        let layers = ResidentSurfaceKey {
            array_layers: 2,
            ..old.clone()
        };
        assert!(HandOver::plan(&new, &[&layers]).is_none());
        assert!(HandOver::plan(&layers, &[&new]).is_none());
        let apart = ResidentSurfaceKey {
            phys_ranges: Arc::from([(0x1000, 0x800), (0x8000, 0x800)]),
            ..old.clone()
        };
        assert!(HandOver::plan(&new, &[&apart]).is_none());
        assert!(HandOver::plan(&new, &[&old, &tiled(0x1400, 64, 16)]).is_none());
        assert!(HandOver::plan(&new, &[&old, &tiled(0x9000, 64, 16)]).is_none());
        assert!(HandOver::plan(&new, &[]).is_none());
        // More than one buffer holds.
        let huge = |start| ResidentSurfaceKey {
            phys_ranges: Arc::from([(start, 65 << 20)]),
            ..linear(start, 16 << 10, 65 << 6)
        };
        assert!(HandOver::plan(&huge(0), &[&huge(4096)]).is_some());
        assert!(HandOver::plan(&huge(0), &[&huge(64 << 20)]).is_none());
    }
}
