//! How the bytes of a surface go from its image to guest memory and back, for the shader that
//! does it on the GPU (`shaders/surface_bytes.comp`), and which bytes move when a game draws to one
//! surface where others are.

use std::sync::Arc;

use ash::vk;
use viberden_gpu_core::maxwell::block_linear_footprint_bytes;
use viberden_hw_spec::maxwell::MaxwellZetaFormat;

use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resident_surfaces::{
    ResidentSurfaceKey, ResidentSurfaceLayout, normalize_phys_ranges, ranges_overlap,
};

/// Largest buffer that the bytes go through: every device binds this much as one storage buffer.
const MAX_BUFFER_BYTES: u64 = 128 << 20;
/// Alignment of each part of the buffer. Copies ask for that of a texel, at most 16 bytes.
const PART_ALIGN: u64 = 256;
/// Most pieces of memory of one surface; each of them is one run of the shader.
const MAX_PIECES: usize = 256;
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

/// One layer of a surface whose bytes the shader can move.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SurfaceBytes {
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
    /// Those of each layer of `key`, `None` when only the CPU can move the bytes of the surface.
    pub(crate) fn of(key: &ResidentSurfaceKey) -> Option<Self> {
        let whole = key
            .phys_ranges
            .iter()
            .try_fold(0_u64, |sum, &(_, len)| sum.checked_add(len))?;
        let layers = u64::from(key.array_layers.max(1));
        let len = whole.checked_div(layers)?;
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
        let is_flat = key.depth <= 1 && !key.is_3d && key.sample_count == Maxwell3dSampleCount::S1;
        let row_bytes = key.width.checked_mul(key.bpp_bytes)?;
        if !is_flat
            || !whole.is_multiple_of(layers)
            || !key.bpp_bytes.is_power_of_two()
            || row_bytes == 0
            || key.height == 0
        {
            return None;
        }
        let (pitch, block_height_log2) = match key.layout {
            // Nothing tells which bytes between two of its layers belong to the first.
            ResidentSurfaceLayout::Linear { .. } if layers > 1 => return None,
            ResidentSurfaceLayout::Linear { pitch_bytes } => {
                let before_last =
                    u64::from(pitch_bytes).checked_mul(u64::from(key.height.saturating_sub(1)))?;
                let used = before_last.checked_add(u64::from(row_bytes))?;
                // No row has the bytes after the last one.
                let rows = u64::from(pitch_bytes).checked_mul(u64::from(key.height))?;
                if !pitch_bytes.is_multiple_of(4)
                    || pitch_bytes < row_bytes
                    || !(used..=rows).contains(&len)
                {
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

    /// Writes the guest bytes of `piece` to `at`.
    pub(crate) fn job_to_guest(
        &self,
        texels: &TexelsAt,
        piece: Piece,
        at: u64,
        conventions: Conventions,
    ) -> Option<Job> {
        // Only the rows of blocks, or the rows, that the piece touches.
        let rows_each = self
            .block_height_log2
            .map_or(1, |log2| 8_u32.wrapping_shl(u32::from(log2)));
        let pitch = u64::from(self.pitch);
        let end = piece.offset.checked_add(piece.len)?;
        let first_row = u32::try_from(piece.offset.checked_div(pitch)?)
            .ok()?
            .checked_mul(rows_each)?;
        let end_row = u32::try_from(end.div_ceil(pitch))
            .ok()?
            .checked_mul(rows_each)?
            .min(self.rows);
        let from = i32::try_from(at).ok()?;
        let to = i32::try_from(at.checked_add(piece.len)?).ok()?;
        let shift = from.checked_sub(i32::try_from(piece.offset).ok()?)?;
        self.job(
            TO_GUEST,
            texels,
            0,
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
}

/// Bytes of a layer that are together in physical memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Piece {
    /// Of its first byte, from the start of the layer.
    pub(crate) offset: u64,
    pub(crate) physical: u64,
    pub(crate) len: u64,
}

/// The pieces of each layer of the surface, which has `layer_len` bytes in each and no others, in
/// the order of its bytes. `None` when the shader, which moves words, cannot move them.
///
/// The pieces are of the rows of the surface ([`ResidentSurfaceKey::rows`]): a layer that ends
/// before its last block does has no bytes after them.
fn pieces_of(key: &ResidentSurfaceKey, layer_len: u64) -> Option<Vec<Vec<Piece>>> {
    let mut layers = Vec::new();
    let mut pieces = Vec::new();
    let mut offset = 0_u64;
    let mut count = 0_usize;
    let rows = key.rows();
    for &(mut physical, mut left) in rows.iter() {
        while left > 0 {
            let len = left.min(layer_len.checked_sub(offset)?);
            count = count.checked_add(1)?;
            let is_words = physical.is_multiple_of(4) && len.is_multiple_of(4);
            if !is_words || len == 0 || count > MAX_PIECES {
                return None;
            }
            pieces.push(Piece {
                offset,
                physical,
                len,
            });
            offset = offset.checked_add(len)?;
            physical = physical.checked_add(len)?;
            left = left.checked_sub(len)?;
            if offset == layer_len {
                layers.push(std::mem::take(&mut pieces));
                offset = 0;
            }
        }
    }
    if layers.is_empty() && key.rows_len() == Some(offset) {
        layers.push(pieces);
    }
    Some(layers)
}

/// Intersection of two sorted, non-overlapping `(start, len)` physical range slices.
pub(crate) fn intersect_ranges(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while let (Some(&(as_, al)), Some(&(bs, bl))) = (a.get(i), b.get(j)) {
        let ae = as_.saturating_add(al);
        let be = bs.saturating_add(bl);
        let s = as_.max(bs);
        let e = ae.min(be);
        if s < e {
            out.push((s, e.saturating_sub(s)));
        }
        if ae <= be {
            i = i.saturating_add(1);
        } else {
            j = j.saturating_add(1);
        }
    }
    out
}

/// The parts of `ranges` that are not in `taken`, both of them sorted and without overlaps.
fn without(ranges: &[(u64, u64)], taken: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut left = Vec::new();
    for &(start, len) in ranges {
        let (mut at, end) = (start, start.saturating_add(len));
        for &(from, len) in taken {
            let to = from.saturating_add(len);
            if to <= at || from >= end {
                continue;
            }
            if from > at {
                left.push((at, from.saturating_sub(at)));
            }
            at = to;
        }
        if at < end {
            left.push((at, end.saturating_sub(at)));
        }
    }
    left
}

/// Returns the parts of `ranges` not covered by `taken`, sorted in ascending physical address
/// order with no overlaps or zero-length spans.
pub(crate) fn subtract_ranges(ranges: &[(u64, u64)], taken: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut sorted_ranges: Vec<(u64, u64)> = ranges
        .iter()
        .copied()
        .filter(|&(_, len)| len != 0)
        .collect();
    if sorted_ranges.is_empty() {
        return Vec::new();
    }
    normalize_phys_ranges(&mut sorted_ranges);
    let mut sorted_taken: Vec<(u64, u64)> =
        taken.iter().copied().filter(|&(_, len)| len != 0).collect();
    if sorted_taken.is_empty() {
        return sorted_ranges;
    }
    normalize_phys_ranges(&mut sorted_taken);
    without(&sorted_ranges, &sorted_taken)
}

/// Intersects `pieces` with sorted, non-overlapping `owned` physical ranges, preserving each
/// piece's byte offset within its layer and enforcing 4-byte word alignment.
fn clip_pieces_to_ranges(
    pieces: &[Piece],
    owned: &[(u64, u64)],
    total_count: &mut usize,
) -> Option<Vec<Piece>> {
    let mut clipped = Vec::new();
    for &piece in pieces {
        let p_start = piece.physical;
        let p_end = p_start.saturating_add(piece.len);
        for &(o_start, o_len) in owned {
            let o_end = o_start.saturating_add(o_len);
            if o_end <= p_start {
                continue;
            }
            if o_start >= p_end {
                break;
            }
            let ov_s = p_start.max(o_start);
            let ov_e = p_end.min(o_end);
            let len = ov_e.saturating_sub(ov_s);
            if len != 0 {
                if !ov_s.is_multiple_of(4) || !len.is_multiple_of(4) {
                    return None;
                }
                *total_count = total_count.checked_add(1)?;
                if *total_count > MAX_PIECES {
                    return None;
                }
                let delta = ov_s.saturating_sub(p_start);
                clipped.push(Piece {
                    offset: piece.offset.checked_add(delta)?,
                    physical: ov_s,
                    len,
                });
            }
        }
    }
    Some(clipped)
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
    /// Those of each layer.
    pub(crate) bytes: SurfaceBytes,
    pub(crate) layers: Vec<Layer>,
}

/// One layer of a surface of a [`HandOver`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Layer {
    pub(crate) index: u32,
    pub(crate) pieces: Vec<Piece>,
    /// Where its guest bytes are in the buffer, one after the other. `None` for a source in several
    /// pieces, whose bytes go to the place of each piece.
    pub(crate) guest_at: Option<u64>,
    /// Where its texels are in the buffer. `None` when they are the guest bytes themselves.
    pub(crate) texels: Option<TexelsAt>,
}

/// A surface that a game draws to where others hold what it drew before.
///
/// The hardware has one memory, so the new surface starts with the bytes that are there. They are
/// gathered in a buffer that stands for the memory of all of them, go from there to the new surface,
/// and what the others held around it goes to surfaces of plain bytes. Guest memory stays as old as
/// it was, and each byte keeps one surface that owes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HandOver {
    /// The physical memory that the buffer stands for: `(start, length)`, sorted.
    memory: Vec<(u64, u64)>,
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
    /// `Err` says why the bytes have to go through guest memory.
    #[cfg(test)]
    pub(crate) fn plan(
        target: &ResidentSurfaceKey,
        sources: &[&ResidentSurfaceKey],
    ) -> Result<Self, &'static str> {
        let rows: Vec<Arc<[(u64, u64)]>> = sources.iter().map(|key| key.rows()).collect();
        let pairs: Vec<(&ResidentSurfaceKey, &[(u64, u64)])> = sources
            .iter()
            .zip(rows.iter())
            .map(|(&key, owned)| (key, owned.as_ref()))
            .collect();
        Self::plan_owned(target, &pairs)
    }

    /// Plans a GPU hand-over from `sources`, where each source owns only the physical byte ranges
    /// paired with it (which may be a strict subset of `key.rows()` for an in-place trimmed
    /// surface). `Err` says why the bytes have to go through guest memory.
    pub(crate) fn plan_owned(
        target: &ResidentSurfaceKey,
        sources: &[(&ResidentSurfaceKey, &[(u64, u64)])],
    ) -> Result<Self, &'static str> {
        let rows = target.rows();
        let all_reach_the_target = sources
            .iter()
            .all(|&(_, owned)| ranges_overlap(owned, &rows));
        if sources.is_empty() || !all_reach_the_target {
            return Err("nothing_to_take");
        }
        // Only the rows of a surface are its bytes: what a game keeps after them in the last block
        // is neither taken by the new surface nor left to one of plain bytes.
        let new = sorted_apart(rows.to_vec()).ok_or("a_byte_twice")?;
        // One byte has one surface that owes it.
        let old = sorted_apart(
            sources
                .iter()
                .flat_map(|&(_, owned)| owned.iter().copied())
                .collect(),
        )
        .ok_or("a_byte_of_two")?;
        let from_memory = without(&new, &old);
        let rest = without(&old, &new)
            .into_iter()
            .map(|(start, len)| plain_surfaces(start, len))
            .collect::<Option<Vec<_>>>()
            .ok_or("rest_is_not_words")?
            .concat();

        let mut memory = [new, old].concat();
        normalize_phys_ranges(&mut memory);
        let len = memory
            .iter()
            .try_fold(0_u64, |sum, &(_, len)| sum.checked_add(len))
            .ok_or("too_many_bytes")?;
        let mut plan = Self {
            memory,
            len,
            sources: Vec::with_capacity(sources.len()),
            target: Part::new(target)?,
            from_memory,
            rest,
            buffer_bytes: len,
        };
        for &(key, owned) in sources {
            let owned_sorted = sorted_apart(owned.to_vec()).ok_or("a_byte_twice")?;
            let mut source = Part::new(key)?;
            let mut clipped_count = 0usize;
            for layer in &mut source.layers {
                layer.pieces =
                    clip_pieces_to_ranges(&layer.pieces, &owned_sorted, &mut clipped_count)
                        .ok_or("pieces")?;
            }
            source.layers.retain(|layer| !layer.pieces.is_empty());
            for layer in &mut source.layers {
                if let &[only] = &*layer.pieces
                    && only.offset == 0
                    && only.len == source.bytes.len
                {
                    layer.guest_at = Some(plan.at(only.physical));
                }
                plan.place(&source.bytes, layer);
            }
            plan.sources.push(source);
        }
        let mut target = plan.target.clone();
        for layer in &mut target.layers {
            layer.guest_at = Some(if let &[only] = &*layer.pieces {
                plan.at(only.physical)
            } else {
                let at = plan.buffer_bytes.next_multiple_of(PART_ALIGN);
                plan.buffer_bytes = at.saturating_add(target.bytes.len);
                at
            });
            plan.place(&target.bytes, layer);
        }
        plan.target = target;
        if plan.buffer_bytes > MAX_BUFFER_BYTES {
            return Err("too_many_bytes");
        }
        Ok(plan)
    }

    /// Builds a target-only plan from sources whose contributions are clipped to disjoint
    /// physical `allowed` subranges (used when expanding deferred leftovers from original drawn
    /// `VkImage`s without copying dead leftover bytes).
    pub(crate) fn plan_clipped(
        target: &ResidentSurfaceKey,
        clipped_sources: &[(&ResidentSurfaceKey, &[(u64, u64)])],
    ) -> Result<Self, &'static str> {
        let rows = target.rows();
        let new = sorted_apart(rows.to_vec()).ok_or("a_byte_twice")?;
        let mut old_raw: Vec<(u64, u64)> = Vec::new();
        for &(_, allowed) in clipped_sources {
            for &(s, l) in allowed {
                if l > 0 {
                    old_raw.push((s, l));
                }
            }
        }
        if old_raw.is_empty() {
            return Err("nothing_to_take");
        }
        let old = sorted_apart(old_raw).ok_or("a_byte_of_two")?;
        let from_memory = without(&new, &old);

        let mut memory = [new, old].concat();
        normalize_phys_ranges(&mut memory);
        let len = memory
            .iter()
            .try_fold(0_u64, |sum, &(_, len)| sum.checked_add(len))
            .ok_or("too_many_bytes")?;
        let mut plan = Self {
            memory,
            len,
            sources: Vec::with_capacity(clipped_sources.len()),
            target: Part::new(target)?,
            from_memory,
            rest: Vec::new(),
            buffer_bytes: len,
        };
        for &(key, allowed) in clipped_sources {
            let mut source = Part::new(key)?;
            let mut total_pieces = 0usize;
            for layer in &mut source.layers {
                let mut clipped = Vec::new();
                for &piece in &layer.pieces {
                    let ps = piece.physical;
                    let pe = ps.saturating_add(piece.len);
                    for &(as_, al) in allowed {
                        let ae = as_.saturating_add(al);
                        if ae <= ps {
                            continue;
                        }
                        if as_ >= pe {
                            break;
                        }
                        let s = ps.max(as_);
                        let e = pe.min(ae);
                        let clen = e.saturating_sub(s);
                        if clen == 0 || !s.is_multiple_of(4) || !clen.is_multiple_of(4) {
                            return Err("clipped_not_words");
                        }
                        clipped.push(Piece {
                            offset: piece.offset.saturating_add(s.saturating_sub(ps)),
                            physical: s,
                            len: clen,
                        });
                    }
                }
                total_pieces = total_pieces.saturating_add(clipped.len());
                if total_pieces > MAX_PIECES {
                    return Err("pieces");
                }
                layer.pieces = clipped;
            }
            source.layers.retain(|l| !l.pieces.is_empty());
            if source.layers.is_empty() {
                return Err("nothing_to_take");
            }
            for layer in &mut source.layers {
                // Force texel-buffer copy + `job_to_guest` so clipped sub-ranges are masked
                // byte-exact even for plain linear origins.
                let texels = source.bytes.texels_at(plan.buffer_bytes);
                plan.buffer_bytes = texels.end;
                layer.texels = Some(texels);
            }
            plan.sources.push(source);
        }
        let mut target_part = plan.target.clone();
        for layer in &mut target_part.layers {
            layer.guest_at = Some(if let &[only] = &*layer.pieces {
                plan.at(only.physical)
            } else {
                let at = plan.buffer_bytes.next_multiple_of(PART_ALIGN);
                plan.buffer_bytes = at.saturating_add(target_part.bytes.len);
                at
            });
            plan.place(&target_part.bytes, layer);
        }
        plan.target = target_part;
        if plan.buffer_bytes > MAX_BUFFER_BYTES {
            return Err("too_many_bytes");
        }
        Ok(plan)
    }

    /// The plan for a texture that only reads the sources, which keep their bytes.
    pub(crate) fn only_reading(mut self) -> Self {
        for source in &mut self.sources {
            source.layers.retain(|layer| {
                let is_read = |piece: &Piece| {
                    ranges_overlap(&[(piece.physical, piece.len)], &self.target.key.phys_ranges)
                };
                layer.pieces.iter().any(is_read)
            });
        }
        self.rest.clear();
        self
    }

    /// The plan for a target that the next operation writes all bytes of: only the surfaces of
    /// `rest` get bytes, and those come from the sources.
    pub(crate) fn without_target_bytes(mut self) -> Self {
        self.from_memory.clear();
        self
    }

    /// Gives the texels of `layer` a place in the buffer when its guest `bytes` cannot be them.
    fn place(&mut self, bytes: &SurfaceBytes, layer: &mut Layer) {
        // An image takes its texels from a multiple of their size.
        let texel_bytes = u64::from(bytes.texel_bytes.max(4));
        let as_they_are = bytes.is_plain()
            && layer
                .guest_at
                .is_some_and(|at| at.is_multiple_of(texel_bytes));
        if !as_they_are {
            let texels = bytes.texels_at(self.buffer_bytes);
            self.buffer_bytes = texels.end;
            layer.texels = Some(texels);
        }
    }

    /// Where the guest byte at the physical `address` is in the buffer.
    pub(crate) fn at(&self, address: u64) -> u64 {
        let mut at = 0_u64;
        for &(start, len) in &self.memory {
            if address < start.saturating_add(len) {
                return at.saturating_add(address.saturating_sub(start));
            }
            at = at.saturating_add(len);
        }
        at
    }

    /// The pieces of the new surface that have to be put together, as `(from, to, length)` in the
    /// buffer.
    pub(crate) fn gathered(&self) -> Vec<(u64, u64, u64)> {
        let mut gathered = Vec::new();
        for layer in &self.target.layers {
            if let (Some(to), [_, _, ..]) = (layer.guest_at, &*layer.pieces) {
                gathered.extend(layer.pieces.iter().map(|piece| {
                    let to = to.saturating_add(piece.offset);
                    (self.at(piece.physical), to, piece.len)
                }));
            }
        }
        gathered
    }
}

impl Part {
    fn new(key: &ResidentSurfaceKey) -> Result<Self, &'static str> {
        let bytes = SurfaceBytes::of(key).ok_or("shape")?;
        let layers = pieces_of(key, bytes.len).ok_or("pieces")?;
        Ok(Self {
            key: key.clone(),
            bytes,
            layers: (0..)
                .zip(layers)
                .map(|(index, pieces)| Layer {
                    index,
                    pieces,
                    guest_at: None,
                    texels: None,
                })
                .collect(),
        })
    }
}

/// `ranges` in the order of their addresses, `None` when two of them share a byte.
pub(crate) fn sorted_apart(mut ranges: Vec<(u64, u64)>) -> Option<Vec<(u64, u64)>> {
    ranges.sort_unstable();
    ranges
        .windows(2)
        .all(|pair| matches!(pair, [(a, len), (b, _)] if a.saturating_add(*len) <= *b))
        .then_some(ranges)
}

/// Surfaces that hold the guest bytes from `start` on as they are.
fn plain_surfaces(start: u64, len: u64) -> Option<Vec<ResidentSurfaceKey>> {
    let mut surfaces = Vec::new();
    let (mut from, mut left) = (start, len);
    while left > 0 {
        let (row_bytes, rows) = if left >= PLAIN_ROW_BYTES {
            let rows = (left / PLAIN_ROW_BYTES).min(PLAIN_MAX_ROWS);
            (PLAIN_ROW_BYTES, rows)
        } else {
            (left, 1)
        };
        if !from.is_multiple_of(4) || !row_bytes.is_multiple_of(4) {
            return None;
        }
        let bytes = row_bytes.checked_mul(rows)?;
        surfaces.push(plain_surface(from, row_bytes, rows)?);
        from = from.checked_add(bytes)?;
        left = left.checked_sub(bytes)?;
    }
    Some(surfaces)
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "test offsets are small constants"
)]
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
        let plan = HandOver::plan(&target, &[&low, &high]).unwrap();
        assert_eq!((&*plan.memory, plan.len), (&[(0x1000, 0x4000)][..], 0x4000));
        assert_eq!(plan.from_memory, [(0x2000, 0x1000)]);
        assert_eq!(ranges(&plan.rest), [(0x1000, 0x800), (0x4000, 0x1000)]);
        assert_eq!(plan.at(0x1800), 0x800);
        // The texels of the tiled ones have their own places after the guest bytes.
        let places: Vec<TexelsAt> = plan
            .sources
            .iter()
            .map(|s| s.layers[0].texels.unwrap())
            .collect();
        assert_eq!(places[0].texels, 0x4000);
        assert!(places[1].texels >= places[0].end);
        assert_eq!(plan.target.layers[0].texels, None);
        assert_eq!(plan.buffer_bytes, places[1].end);
    }

    #[test]
    fn surfaces_in_pieces_keep_the_order_of_their_bytes() {
        // The second half of each surface is before the first one in physical memory.
        let old = ResidentSurfaceKey {
            phys_ranges: Arc::from([(0x9000, 0x800), (0x1000, 0x800)]),
            ..tiled(0, 64, 16)
        };
        let new = ResidentSurfaceKey {
            phys_ranges: Arc::from([(0x9400, 0x400), (0x1000, 0x400), (0x5000, 0x800)]),
            ..tiled(0, 64, 16)
        };
        let plan = HandOver::plan(&new, &[&old]).unwrap();
        assert_eq!(
            plan.memory,
            [(0x1000, 0x800), (0x5000, 0x800), (0x9000, 0x800)]
        );
        assert_eq!(plan.from_memory, [(0x5000, 0x800)]);
        assert_eq!(ranges(&plan.rest), [(0x1400, 0x400), (0x9000, 0x400)]);
        assert_eq!(
            [0x1000, 0x5000, 0x9400].map(|at| plan.at(at)),
            [0, 0x800, 0x1400]
        );
        let to = plan.target.layers[0].guest_at.unwrap();
        assert_eq!(
            plan.gathered(),
            [
                (0x1400, to, 0x400),
                (0, to + 0x400, 0x400),
                (0x800, to + 0x800, 0x800)
            ]
        );
        assert_eq!(plan.sources[0].layers[0].guest_at, None);
        assert_eq!(plan.sources[0].layers[0].pieces[1].offset, 0x800);
        // A surface in one piece has nothing to put together.
        let whole = HandOver::plan(&tiled(0x9000, 64, 16), &[&old]).unwrap();
        assert_eq!(whole.gathered(), []);
        // Bytes that are not whole words, and one that the surface has twice.
        let all = tiled(0x1000, 64, 64);
        for bad in [
            [(0x3002, 0x800), (0x1000, 0x800)],
            [(0x3000, 0x7FE), (0x1000, 0x802)],
            [(0x3000, 0x800), (0x3400, 0x800)],
        ] {
            let bad = ResidentSurfaceKey {
                phys_ranges: Arc::from(bad),
                ..tiled(0, 64, 16)
            };
            assert!(HandOver::plan(&all, &[&bad]).is_err());
        }
    }

    /// Layers of 0x1000 bytes in `ranges`.
    fn layered(ranges: &[(u64, u64)]) -> ResidentSurfaceKey {
        let len: u64 = ranges.iter().map(|&(_, len)| len).sum();
        ResidentSurfaceKey {
            phys_ranges: Arc::from(ranges),
            array_layers: u32::try_from(len / 0x1000).unwrap(),
            ..tiled(0, 64, 16)
        }
    }

    #[test]
    fn each_layer_has_pieces_of_its_own() {
        // The second layer starts in the middle of the first piece of memory.
        let all = layered(&[(0x9000, 0x1800), (0x4000, 0x1800)]);
        let one = tiled(0x4000, 64, 16);
        let piece = |offset, physical, len| Piece {
            offset,
            physical,
            len,
        };
        let layers = [
            vec![piece(0, 0x9000, 0x1000)],
            vec![piece(0, 0xA000, 0x800), piece(0x800, 0x4000, 0x800)],
            vec![piece(0, 0x4800, 0x1000)],
        ];
        let plan = HandOver::plan(&one, &[&all]).unwrap();
        assert_eq!(plan.sources[0].bytes.len, 0x1000);
        for (layer, (index, pieces)) in plan.sources[0].layers.iter().zip((0..).zip(&layers)) {
            assert_eq!((layer.index, &layer.pieces), (index, pieces));
        }
        assert_eq!(ranges(&plan.rest), [(0x5000, 0x800), (0x9000, 0x1800)]);

        // To read it, the first layer can stay where it is.
        let plan = plan.only_reading();
        let read = plan.sources[0].layers.iter().map(|layer| layer.index);
        assert_eq!(read.collect::<Vec<_>>(), [1, 2]);
        assert_eq!(plan.rest, []);

        // And the other way around: only the layer in two pieces has to be put together.
        let plan = HandOver::plan(&all, &[&one]).unwrap();
        let to = plan.target.layers[1].guest_at.unwrap();
        assert_eq!(
            plan.gathered(),
            [
                (plan.at(0xA000), to, 0x800),
                (plan.at(0x4000), to + 0x800, 0x800)
            ]
        );
        // Each has its own place in the buffer, after the bytes of the guest.
        let texels = |layer: &Layer| layer.texels.map(|at| (at.texels, at.end));
        let mut places: Vec<_> = plan.target.layers.iter().filter_map(texels).collect();
        assert_eq!(places.len(), 3);
        places.push((to, to + 0x1000));
        places.sort_unstable();
        assert!(places[0].0 >= 0x3000);
        assert!(places.is_sorted_by(|a, b| a.1 <= b.0));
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
        assert_eq!(plan.from_memory, []);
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
        assert!(HandOver::plan(&new, &[&old]).is_ok());
        // Two layers, two owners of a byte, and a surface elsewhere.
        let layers = ResidentSurfaceKey {
            array_layers: 2,
            ..old.clone()
        };
        assert!(HandOver::plan(&new, &[&layers]).is_err());
        assert!(HandOver::plan(&layers, &[&new]).is_err());
        assert!(HandOver::plan(&new, &[&old, &tiled(0x1400, 64, 16)]).is_err());
        assert!(HandOver::plan(&new, &[&old, &tiled(0x9000, 64, 16)]).is_err());
        assert!(HandOver::plan(&new, &[]).is_err());
        // The last row may end with its texels. Nothing may come after it.
        for (len, is_ok) in [(0x7C0, true), (0x800, true), (0x804, false), (0x7BC, false)] {
            let rows = ResidentSurfaceKey {
                phys_ranges: Arc::from([(0x1000, len)]),
                layout: ResidentSurfaceLayout::Linear { pitch_bytes: 128 },
                ..linear(0x1000, 64, 16)
            };
            assert_eq!(SurfaceBytes::of(&rows).is_some(), is_ok, "{len:#x}");
        }
        // Layers of rows, and one whose bytes end early.
        let rows = linear(0x1000, 256, 64);
        assert!(SurfaceBytes::of(&rows).is_some());
        let rows = ResidentSurfaceKey {
            array_layers: 2,
            height: 32,
            ..rows
        };
        assert_eq!(SurfaceBytes::of(&rows), None);
        // One dispatch for each piece.
        for (pieces, is_ok) in [(256, true), (512, false)] {
            let scattered = ResidentSurfaceKey {
                phys_ranges: (0..pieces).map(|i| (i * 0x100, 0x80)).collect(),
                ..linear(0, 128, u32::try_from(pieces).unwrap())
            };
            let result = HandOver::plan(&scattered, &[&linear(0, 128, 1)]);
            assert_eq!(result.is_ok(), is_ok, "{pieces}: {result:?}");
        }
        assert!(SurfaceBytes::of(&layered(&[(0, 0x2000)])).is_some());
        let short = ResidentSurfaceKey {
            array_layers: 2,
            ..layered(&[(0, 0x2001)])
        };
        assert_eq!(SurfaceBytes::of(&short), None);
        // A level that lacks a page of its memory.
        let partly = ResidentSurfaceKey {
            phys_ranges: Arc::from([(0x2000, 0x3000)]),
            ..tiled(0x1000, 64, 64)
        };
        assert_eq!(SurfaceBytes::of(&partly), None);
        // More than one buffer holds.
        let huge = |start| ResidentSurfaceKey {
            phys_ranges: Arc::from([(start, 65 << 20)]),
            ..linear(start, 16 << 10, 65 << 6)
        };
        assert!(HandOver::plan(&huge(0), &[&huge(4096)]).is_ok());
        assert!(HandOver::plan(&huge(0), &[&huge(64 << 20)]).is_err());
    }

    #[test]
    fn plan_owned_clips_partial_source_pieces_without_touching_overwritten_bytes() {
        // Original plain surface A occupies [0x1000, 0x3000) (8 KiB), but [0x1000, 0x2000) was
        // overwritten by B, so A only owns [0x2000, 0x3000).
        let surf_a = linear(0x1000, 0x100, 0x20);
        let surf_b = linear(0x1000, 0x100, 0x10);
        // New target reads across both B ([0x1000, 0x2000)) and the first half of A's remaining
        // bytes ([0x2000, 0x2800)).
        let target = linear(0x1000, 0x100, 0x18);
        let owned_a = [(0x2000, 0x1000)];
        let owned_b = [(0x1000, 0x1000)];

        let plan = HandOver::plan_owned(&target, &[(&surf_a, &owned_a), (&surf_b, &owned_b)])
            .expect("partial source plan should succeed");
        assert_eq!(plan.memory, [(0x1000, 0x2000)]);
        assert_eq!(plan.from_memory, []);
        assert_eq!(ranges(&plan.rest), [(0x2800, 0x800)]);

        // Partial source A must NOT use direct `guest_at` (which would copy the whole image over B);
        // it must unpack through `texels` and emit only the clipped piece starting at offset 0x1000.
        let part_a = &plan.sources[0];
        assert_eq!(part_a.layers.len(), 1);
        assert_eq!(part_a.layers[0].guest_at, None);
        assert!(part_a.layers[0].texels.is_some());
        assert_eq!(
            part_a.layers[0].pieces,
            [Piece {
                offset: 0x1000,
                physical: 0x2000,
                len: 0x1000,
            }]
        );

        // Whole plain source B keeps direct `guest_at` with no scratch `texels`.
        let part_b = &plan.sources[1];
        assert_eq!(part_b.layers.len(), 1);
        assert_eq!(part_b.layers[0].guest_at, Some(plan.at(0x1000)));
        assert_eq!(part_b.layers[0].texels, None);
    }

    #[test]
    fn subtract_ranges_handles_zero_len_overlaps_and_splits() {
        assert_eq!(subtract_ranges(&[(0x100, 0)], &[(0x100, 0x10)]), []);
        assert_eq!(
            subtract_ranges(&[(0x100, 0x40)], &[(0x100, 0)]),
            [(0x100, 0x40)]
        );
        assert_eq!(
            subtract_ranges(
                &[(0x280, 0x80), (0x100, 0), (0x200, 0x80)],
                &[(0x300, 0), (0x240, 0x40)],
            ),
            [(0x200, 0x40), (0x280, 0x80)]
        );
    }

    #[test]
    fn clip_pieces_to_ranges_enforces_alignment_bounds_and_piece_cap() {
        let piece = [Piece {
            offset: 0x10,
            physical: 0x1000,
            len: 0x40,
        }];
        // Zero-length owned span produces no piece; aligned overlap preserves offset delta.
        let mut count = 0usize;
        let clipped =
            clip_pieces_to_ranges(&piece, &[(0x1000, 0), (0x1010, 0x20)], &mut count).unwrap();
        assert_eq!(
            clipped,
            [Piece {
                offset: 0x20,
                physical: 0x1010,
                len: 0x20,
            }]
        );
        assert_eq!(count, 1);

        // Misaligned start with aligned len -> None.
        let mut count = 0usize;
        assert_eq!(
            clip_pieces_to_ranges(&piece, &[(0x1002, 4)], &mut count),
            None
        );
        // Aligned start with misaligned len -> None.
        let mut count = 0usize;
        assert_eq!(
            clip_pieces_to_ranges(&piece, &[(0x1004, 2)], &mut count),
            None
        );
        // Exact piece cap boundary: MAX_PIECES allowed, MAX_PIECES + 1 rejected.
        let mut at_limit = MAX_PIECES.saturating_sub(1);
        assert!(clip_pieces_to_ranges(&piece, &[(0x1000, 0x10)], &mut at_limit).is_some());
        assert_eq!(at_limit, MAX_PIECES);
        let mut over_limit = MAX_PIECES;
        assert_eq!(
            clip_pieces_to_ranges(&piece, &[(0x1000, 0x10)], &mut over_limit),
            None
        );
    }
}
