//! Resident GPU render target (Color RT and Depth/Stencil ZETA) surface table (`Lote 3C-1`).
//!
//! Keeps eligible render targets and ZETA surfaces resident in `DEVICE_LOCAL` Vulkan images across
//! clears, draws, and RT-as-texture reads, keyed by canonical physical backing ranges so aliased
//! GPU VAs and sRGB/UNORM format views share the same backing `VkImage`.

use std::cell::Cell;
use std::cmp::Reverse;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

/// Physical byte ranges currently owned by a resident surface (`(paddr, len)`).
pub(crate) type OwnedRows = Arc<[(u64, u64)]>;
/// An in-place ownership trim on an existing surface: `(image_id, new_owned_rows)`.
pub(crate) type TrimmedSurface = (u64, OwnedRows);

/// Fast non-cryptographic hasher (`FxHash`) for internal Vulkan cache maps where keys are trusted.
#[derive(Default)]
pub(crate) struct FxHasher {
    hash: u64,
}

const FX_SEED_K: u64 = 0x517c_c1b7_2722_0a95;

impl FxHasher {
    #[inline]
    fn add_to_hash(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(FX_SEED_K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while let Some((chunk, rest)) = bytes.split_first_chunk::<8>() {
            self.add_to_hash(u64::from_ne_bytes(*chunk));
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<4>() {
            self.add_to_hash(u64::from(u32::from_ne_bytes(*chunk)));
            bytes = rest;
        }
        if let Some((chunk, rest)) = bytes.split_first_chunk::<2>() {
            self.add_to_hash(u64::from(u16::from_ne_bytes(*chunk)));
            bytes = rest;
        }
        if let Some(&b) = bytes.first() {
            self.add_to_hash(u64::from(b));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.add_to_hash(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.add_to_hash(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.add_to_hash(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_to_hash(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_to_hash(i as u64);
    }
}

pub(crate) type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub(crate) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(crate) type FxHashSet<K> = HashSet<K, FxBuildHasher>;

use ash::vk;
use viberden_gpu_core::maxwell::{
    Fermi2dSurface, Fermi2dSurfaceLayout, Maxwell3dRenderTarget, Maxwell3dSurfaceLayout,
    Maxwell3dZetaTarget, block_linear_footprint_bytes, block_linear_rows_extent_bytes,
};
use viberden_hw_spec::maxwell::{MaxwellRtFormat, MaxwellZetaFormat};
use viberden_types::{ContentEpoch, ImageDomain, ImageHandle, PageIndex, SlotMap};

use crate::by_address::{ByAddress, RecentChanges, bounds_of};
use crate::held_surfaces::HeldSurfaces;

use crate::VkBackendError as E;
use crate::context::VkHeadlessContext;
use crate::context_probe::vk_err;
use crate::maxwell_3d_state::Maxwell3dSampleCount;
use crate::resources::{VkMemAlloc, dev_handles};

type Res<T> = Result<T, E>;

/// Default resident surface memory budget when device VRAM size is unknown (1 GiB).
pub(crate) const RESIDENT_SURFACE_MAX_BYTES: usize = 1024 * 1024 * 1024;
/// Maximum number of resident surfaces tracked simultaneously.
pub(crate) const RESIDENT_SURFACE_MAX_ENTRIES: usize = 2048;

/// Which pipeline path first created a resident surface (diagnostic only).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum SurfaceOrigin {
    #[default]
    Unknown,
    DrawRt,
    Clear,
    Blit2d,
    ComputeStorage,
    DrawStorage,
    /// Took the bytes of the images that were in its memory.
    HandOver,
    /// Plain bytes that an old image had around the one that took its place.
    Leftover,
    Zeta,
}

impl SurfaceOrigin {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::Unknown => "",
            Self::DrawRt => "draw_rt",
            Self::Clear => "clear",
            Self::Blit2d => "blit2d",
            Self::ComputeStorage => "cp_simg",
            Self::DrawStorage => "dr_simg",
            Self::HandOver => "hand_over",
            Self::Leftover => "leftover",
            Self::Zeta => "zeta",
        }
    }
}

/// Guest memory layout metadata for a resident surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ResidentSurfaceLayout {
    Linear {
        pitch_bytes: u32,
    },
    BlockLinear {
        block_height_log2: u8,
        block_depth_log2: u8,
    },
}

impl ResidentSurfaceLayout {
    pub(crate) const fn from_guest(layout: Maxwell3dSurfaceLayout, pitch_bytes: u32) -> Self {
        match layout {
            Maxwell3dSurfaceLayout::Linear => Self::Linear { pitch_bytes },
            Maxwell3dSurfaceLayout::BlockLinear {
                block_height_log2,
                block_depth_log2,
            } => Self::BlockLinear {
                block_height_log2,
                block_depth_log2,
            },
        }
    }

    pub(crate) const fn from_fermi2d_layout(layout: Fermi2dSurfaceLayout) -> Self {
        match layout {
            Fermi2dSurfaceLayout::Linear { pitch } => Self::Linear { pitch_bytes: pitch },
            Fermi2dSurfaceLayout::BlockLinear {
                block_height_log2,
                block_depth_log2,
            } => Self::BlockLinear {
                block_height_log2,
                block_depth_log2,
            },
        }
    }
}

/// Normalizes sRGB/UNORM color format pairs so alias views share one `ResidentSurfaceKey`,
/// while keeping incompatible formats (e.g. `R8G8B8A8_UNORM` vs `A2B10G10R10_UNORM_PACK32`) distinct (`[B3]`).
#[must_use]
pub(crate) const fn canonical_resident_color_format(vk_format: vk::Format) -> vk::Format {
    match vk_format {
        vk::Format::R8G8B8A8_SRGB => vk::Format::R8G8B8A8_UNORM,
        vk::Format::B8G8R8A8_SRGB => vk::Format::B8G8R8A8_UNORM,
        _ => vk_format,
    }
}

/// Canonical key for a resident Color RT or Depth/Stencil ZETA surface.
///
/// Normalizes sRGB vs UNORM alias pairs so compatible views share one `VkImage`,
/// while keeping incompatible formats distinct (`[B3]`).
#[derive(Debug, Clone, Eq)]
pub(crate) struct ResidentSurfaceKey {
    pub(crate) phys_ranges: Arc<[(u64, u64)]>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) depth: u32,
    pub(crate) is_3d: bool,
    pub(crate) array_layers: u32,
    pub(crate) bpp_bytes: u32,
    pub(crate) layout: ResidentSurfaceLayout,
    pub(crate) sample_count: Maxwell3dSampleCount,
    pub(crate) is_depth_stencil: bool,
    pub(crate) canonical_format: vk::Format,
    /// Raw Maxwell guest ZETA format code (`None` for Color RTs), distinguishing e.g.
    /// `Z24UnormS8Uint` (`0x14`) from `S8Z24Unorm` (`0x16`) when mapped to the same host `VkFormat` (`#383 [D2]`, `#392 [D6]`).
    pub(crate) zeta_guest_format: Option<u32>,
}

impl ResidentSurfaceKey {
    /// Layers that a draw can reach: the slices of a volume or the layers of an array.
    pub(crate) fn target_layers(&self) -> u32 {
        if self.is_3d {
            self.depth.max(1)
        } else {
            self.array_layers.max(1)
        }
    }

    /// Whether the image lets a shader read its layers as the faces of cubes.
    pub(crate) fn may_be_cubes(&self) -> bool {
        !self.is_3d
            && self.array_layers >= 6
            && self.width == self.height
            && !self.sample_count.is_multisampled()
    }

    /// The view that a draw writes the surface through.
    pub(crate) fn target_view_type(&self) -> vk::ImageViewType {
        if self.is_3d || self.array_layers > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        }
    }
}

impl PartialEq for ResidentSurfaceKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.phys_ranges.first() == other.phys_ranges.first()
            && self.width == other.width
            && self.height == other.height
            && self.canonical_format == other.canonical_format
            && self.is_depth_stencil == other.is_depth_stencil
            && self.layout == other.layout
            && self.array_layers == other.array_layers
            && self.depth == other.depth
            && self.bpp_bytes == other.bpp_bytes
            && self.sample_count == other.sample_count
            && self.is_3d == other.is_3d
            && self.zeta_guest_format == other.zeta_guest_format
            && (Arc::ptr_eq(&self.phys_ranges, &other.phys_ranges)
                || (self.phys_ranges.len() == other.phys_ranges.len()
                    && (self.phys_ranges.len() <= 1
                        || (self.phys_ranges.last() == other.phys_ranges.last()
                            && *self.phys_ranges == *other.phys_ranges))))
    }
}

impl std::hash::Hash for ResidentSurfaceKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        if let &[(start, len)] = &*self.phys_ranges {
            state.write_u64(start);
            state.write_u64(len);
        } else {
            state.write_usize(self.phys_ranges.len());
            for &(start, len) in &*self.phys_ranges {
                state.write_u64(start);
                state.write_u64(len);
            }
        }
        let dims = (u64::from(self.width) << 32) | u64::from(self.height);
        let depth_layers = (u64::from(self.array_layers) << 32) | u64::from(self.depth);
        let sample_bits = match self.sample_count {
            Maxwell3dSampleCount::S1 => 0u64,
            Maxwell3dSampleCount::S2 => 1u64,
            Maxwell3dSampleCount::S4 => 2u64,
            Maxwell3dSampleCount::S8 => 3u64,
        };
        let fmt_flags = (u64::from(self.canonical_format.as_raw().cast_unsigned()) << 32)
            | (u64::from(self.bpp_bytes) << 8)
            | (sample_bits << 2)
            | (u64::from(self.is_depth_stencil) << 1)
            | u64::from(self.is_3d);
        let layout_word = match self.layout {
            ResidentSurfaceLayout::Linear { pitch_bytes } => u64::from(pitch_bytes),
            ResidentSurfaceLayout::BlockLinear {
                block_height_log2,
                block_depth_log2,
            } => (1u64 << 32) | (u64::from(block_height_log2) << 8) | u64::from(block_depth_log2),
        };
        state.write_u64(dims);
        state.write_u64(depth_layers);
        state.write_u64(fmt_flags);
        state.write_u64(layout_word);
        if let Some(zeta) = self.zeta_guest_format {
            state.write_u64((1u64 << 32) | u64::from(zeta));
        }
    }
}

/// Packing metadata required to read back and swizzle a resident surface to guest RAM on landing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ResidentSurfacePackingMeta {
    Color {
        rt: Maxwell3dRenderTarget,
        effective_format: MaxwellRtFormat,
    },
    DepthStencil {
        zeta: Maxwell3dZetaTarget,
        /// Guest memory of each layer, in order. Empty when there is only one.
        layer_phys_ranges: Vec<Vec<(u64, u64)>>,
    },
    Fermi2d {
        surface: Fermi2dSurface,
        bpp_bytes: u32,
    },
    /// Color of a volume, of an array or of what a shader stored to.
    Layers {
        width: u32,
        height: u32,
        depth: u32,
        array_layers: u32,
        bpp_bytes: u32,
        is_pitch: bool,
        pitch_bytes: u32,
        block_height_log2: u8,
        block_depth_log2: u8,
        /// Per-layer physical `(start, len)` ranges in exact guest layer order.
        layer_phys_ranges: Vec<Vec<(u64, u64)>>,
    },
}

/// View cache key for a resident surface `VkImageView`.
pub(crate) type ResidentSurfaceViewKey = (
    vk::Format,
    vk::ImageAspectFlags,
    [vk::ComponentSwizzle; 4],
    vk::ImageViewType,
);

/// Identity component swizzle for attachment and unswizzled texture views.
pub(crate) const IDENTITY_SWIZZLE: [vk::ComponentSwizzle; 4] = [
    vk::ComponentSwizzle::IDENTITY,
    vk::ComponentSwizzle::IDENTITY,
    vk::ComponentSwizzle::IDENTITY,
    vk::ComponentSwizzle::IDENTITY,
];

const GOB_ROW_BYTES: u64 = 64;
const GOB_ROWS: u32 = 8;

/// The first `left` bytes of a surface that is at `place`, in the order of its bytes.
fn first_bytes(place: &[(u64, u64)], mut left: u64) -> Vec<(u64, u64)> {
    let mut first = Vec::with_capacity(place.len());
    for &(start, len) in place {
        let len = len.min(left);
        if len == 0 {
            break;
        }
        first.push((start, len));
        left = left.saturating_sub(len);
    }
    first
}

impl ResidentSurfaceKey {
    /// The memory that holds rows of the surface: what it owns once it is drawn, and all that it
    /// gives back to guest memory.
    ///
    /// `phys_ranges` is the place of the surface, to the end of its last block. A block-linear
    /// surface whose last block is not full of rows has room after them that the console never
    /// writes, and a game may keep something else there.
    pub(crate) fn rows(&self) -> Arc<[(u64, u64)]> {
        self.rows_len().map_or_else(
            || Arc::clone(&self.phys_ranges),
            |len| Arc::from(first_bytes(&self.phys_ranges, len)),
        )
    }

    /// Bytes from the start of the surface to the end of its rows, when the place of the surface
    /// goes on after them.
    pub(crate) fn rows_len(&self) -> Option<u64> {
        let ResidentSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2: 0,
        } = self.layout
        else {
            return None;
        };
        let one_layer = !self.is_3d && self.depth <= 1 && self.array_layers <= 1;
        if !one_layer || self.sample_count != Maxwell3dSampleCount::S1 {
            return None;
        }
        let row_bytes = self.width.checked_mul(self.bpp_bytes)?;
        let footprint =
            block_linear_footprint_bytes(row_bytes, self.height, 1, block_height_log2, 0).ok()?;
        let place =
            (self.phys_ranges.iter()).try_fold(0_u64, |sum, &(_, len)| sum.checked_add(len))?;
        let rows = block_linear_rows_extent_bytes(row_bytes, self.height, block_height_log2)
            .ok()?
            .get();
        // A surface of another shape has its bytes elsewhere, and keeps all of its place.
        (place == footprint.get() && rows < place).then_some(rows)
    }

    /// Memory of the surface where every byte is part of a texel, so that whoever writes all texels
    /// writes all of it. It stops before a last row of blocks that is not full, whose blocks have
    /// room between them. Empty for a surface with other gaps, or where that is not known.
    pub(crate) fn filled(&self) -> Vec<(u64, u64)> {
        let one_layer = !self.is_3d && self.depth <= 1 && self.array_layers <= 1;
        let has_unused_bits = matches!(
            self.zeta_guest_format.and_then(MaxwellZetaFormat::from_raw),
            Some(
                MaxwellZetaFormat::X8Z24Unorm
                    | MaxwellZetaFormat::V8Z24Unorm
                    | MaxwellZetaFormat::Z32FloatX24S8Uint
            )
        );
        if !one_layer || has_unused_bits || self.sample_count != Maxwell3dSampleCount::S1 {
            return Vec::new();
        }
        let row_bytes = u64::from(self.width).saturating_mul(u64::from(self.bpp_bytes));
        let filled_rows = match self.layout {
            ResidentSurfaceLayout::BlockLinear {
                block_height_log2,
                block_depth_log2: 0,
            } if row_bytes.is_multiple_of(GOB_ROW_BYTES) => {
                let block_rows = GOB_ROWS
                    .checked_shl(u32::from(block_height_log2))
                    .unwrap_or(u32::MAX);
                self.height
                    .checked_div(block_rows)
                    .map_or(0, |blocks| blocks.saturating_mul(block_rows))
            }
            ResidentSurfaceLayout::Linear { pitch_bytes }
                if u64::from(pitch_bytes) == row_bytes =>
            {
                self.height
            }
            _ => 0,
        };
        first_bytes(
            &self.phys_ranges,
            row_bytes.saturating_mul(u64::from(filled_rows)),
        )
    }
}

/// Sorts and coalesces non-empty physical `(start, len)` intervals into canonical order.
pub(crate) fn normalize_phys_ranges(ranges: &mut Vec<(u64, u64)>) {
    if ranges.len() <= 1 {
        if ranges.first().is_some_and(|&(_, len)| len == 0) {
            ranges.clear();
        }
        return;
    }
    // Fast path: already non-empty, strictly sorted, and disjoint (common for resolved runs).
    let mut prev_end = 0u64;
    let mut already_normalized = true;
    for &(start, len) in ranges.iter() {
        if len == 0 || (prev_end != 0 && start <= prev_end) {
            already_normalized = false;
            break;
        }
        prev_end = start.saturating_add(len);
    }
    if already_normalized {
        return;
    }
    ranges.retain(|&(_, len)| len > 0);
    if ranges.len() <= 1 {
        return;
    }
    if !ranges.is_sorted_by_key(|&(start, len)| (start, len)) {
        ranges.sort_unstable_by_key(|&(start, len)| (start, len));
    }
    let mut write_idx = 0usize;
    for read_idx in 1..ranges.len() {
        let Some(&(cur_start, cur_len)) = ranges.get(read_idx) else {
            break;
        };
        if let Some((prev_start, prev_len)) = ranges.get_mut(write_idx) {
            let prev_end = prev_start.saturating_add(*prev_len);
            if cur_start <= prev_end {
                let cur_end = cur_start.saturating_add(cur_len);
                let merged_end = prev_end.max(cur_end);
                *prev_len = merged_end.saturating_sub(*prev_start);
            } else {
                write_idx = write_idx.saturating_add(1);
                if let Some(slot) = ranges.get_mut(write_idx) {
                    *slot = (cur_start, cur_len);
                }
            }
        }
    }
    ranges.truncate(write_idx.saturating_add(1));
}

/// Joins the pieces that go on where the one before them ends. The pieces of a surface stay in the
/// order of its bytes, which need not be that of their physical addresses.
pub(crate) fn join_phys_ranges(ranges: &mut Vec<(u64, u64)>) {
    ranges.retain(|&(_, len)| len > 0);
    ranges.dedup_by(|next, last| {
        let follows = last.0.checked_add(last.1) == Some(next.0);
        if follows {
            last.1 = last.1.saturating_add(next.1);
        }
        follows
    });
}

/// Returns `true` if `inner` is non-empty and every byte covered by `inner` is contained in
/// `outer`, each in any order.
#[must_use]
pub(crate) fn ranges_cover(outer: &[(u64, u64)], inner: &[(u64, u64)]) -> bool {
    let mut has_inner = false;
    for &(start, len) in inner {
        if len == 0 {
            continue;
        }
        has_inner = true;
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        let mut at = start;
        while at < end {
            let holds_it = |&&(start, len): &&(u64, u64)| {
                len > 0 && start <= at && at < start.saturating_add(len)
            };
            let Some(&(start, len)) = outer.iter().find(holds_it) else {
                return false;
            };
            at = start.saturating_add(len);
        }
    }
    has_inner
}

/// Returns `true` when `canonical_format` is a normalized/float color format safe to sample with
/// `PresentPassExecutor`'s float `sampler2D` without unwanted sRGB decoding or integer format VUIDs.
#[must_use]
pub(crate) const fn is_presentable_color_vk_format(canonical_format: vk::Format) -> bool {
    matches!(
        canonical_format,
        vk::Format::R8G8B8A8_UNORM
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::R5G6B5_UNORM_PACK16
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::R16G16B16A16_SFLOAT
            | vk::Format::B10G11R11_UFLOAT_PACK32
    )
}

/// Returns `true` if any non-empty interval in `a` overlaps any non-empty interval in `b`.
pub(crate) fn ranges_overlap(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    for &(a_start, a_len) in a {
        if a_len == 0 {
            continue;
        }
        let a_end = a_start.saturating_add(a_len);
        for &(b_start, b_len) in b {
            if b_len == 0 {
                continue;
            }
            let b_end = b_start.saturating_add(b_len);
            if a_start < b_end && b_start < a_end {
                return true;
            }
        }
    }
    false
}

/// Returns the normalized ascending intersection of `a` and `b`, dropping zero-length spans.
#[must_use]
pub(crate) fn intersect_phys_ranges(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for &(a_start, a_len) in a {
        if a_len == 0 {
            continue;
        }
        let a_end = a_start.saturating_add(a_len);
        for &(b_start, b_len) in b {
            if b_len == 0 {
                continue;
            }
            let b_end = b_start.saturating_add(b_len);
            let start = a_start.max(b_start);
            let end = a_end.min(b_end);
            let len = end.saturating_sub(start);
            if len != 0 {
                out.push((start, len));
            }
        }
    }
    normalize_phys_ranges(&mut out);
    out
}

/// Which physical memory currently has its newest bytes on the GPU, as seen from other threads.
///
/// The worker thread owns the surfaces and is the only publisher; it publishes before it replies, so
/// whoever waited for a draw sees that draw here. Lets a memory access that touches no dirty surface
/// go ahead without a round trip to the worker.
/// Wait-free, diff-stored 512 KiB block bitmap (64 x `AtomicU64` = 512 B = 4,096 bits, 2 GiB
/// cycle). Rejects disjoint virtual/physical lookups without acquiring the exact interval `Mutex`,
/// without seqlock RMW storms, and without memory fences.
#[derive(Debug)]
pub(crate) struct ChunkBloom {
    words: [AtomicU64; Self::WORDS],
}

impl Default for ChunkBloom {
    fn default() -> Self {
        Self {
            words: [const { AtomicU64::new(0) }; Self::WORDS],
        }
    }
}

impl ChunkBloom {
    pub(crate) const WORDS: usize = 64;
    const BITS: u64 = (Self::WORDS as u64) * 64;
    const BIT_MASK: u64 = Self::BITS - 1;
    const SHIFT: u32 = 19;

    fn mark_bit_span_nowrap(words: &mut [u64; Self::WORDS], fb: u64, lb: u64) {
        let fw = usize::try_from(fb >> 6).unwrap_or(0);
        let lw = usize::try_from(lb >> 6).unwrap_or(0);
        let fbit = fb & 63;
        let lbit = lb & 63;
        if fw == lw {
            let mask = (u64::MAX >> 63_u64.saturating_sub(lb.saturating_sub(fb))) << fbit;
            if let Some(slot) = words.get_mut(fw) {
                *slot |= mask;
            }
            return;
        }
        if let Some(slot) = words.get_mut(fw) {
            *slot |= u64::MAX << fbit;
        }
        if let Some(mid) = words.get_mut(fw.saturating_add(1)..lw) {
            mid.fill(u64::MAX);
        }
        if let Some(slot) = words.get_mut(lw) {
            *slot |= u64::MAX >> 63_u64.saturating_sub(lbit);
        }
    }

    fn mark_range_words(words: &mut [u64; Self::WORDS], start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first = start >> Self::SHIFT;
        let last = start.saturating_add(len).saturating_sub(1) >> Self::SHIFT;
        if last.saturating_sub(first) >= Self::BITS {
            words.fill(u64::MAX);
            return;
        }
        let fb = first & Self::BIT_MASK;
        let lb = last & Self::BIT_MASK;
        if fb <= lb {
            Self::mark_bit_span_nowrap(words, fb, lb);
        } else {
            Self::mark_bit_span_nowrap(words, fb, Self::BIT_MASK);
            Self::mark_bit_span_nowrap(words, 0, lb);
        }
    }

    /// Marks `[start, start + len)` under the owning `Mutex` before publishing `count`/`bbox`.
    /// Skips RMW atomic ops whenever the target bits are already set so shared cache lines stay
    /// clean across cores.
    pub(crate) fn insert_range(&self, start: u64, len: u64) {
        if len == 0 {
            return;
        }
        let first = start >> Self::SHIFT;
        let last = start.saturating_add(len).saturating_sub(1) >> Self::SHIFT;
        if first == last {
            let bit = first & Self::BIT_MASK;
            let wi = usize::try_from(bit >> 6).unwrap_or(0);
            let mask = 1_u64 << (bit & 63);
            if let Some(word) = self.words.get(wi)
                && (word.load(Ordering::Relaxed) & mask) != mask
            {
                word.fetch_or(mask, Ordering::Release);
            }
            return;
        }
        let mut tmp = [0_u64; Self::WORDS];
        Self::mark_range_words(&mut tmp, start, len);
        for (dst, &src) in self.words.iter().zip(tmp.iter()) {
            if src != 0 && (dst.load(Ordering::Relaxed) & src) != src {
                dst.fetch_or(src, Ordering::Release);
            }
        }
    }

    /// Replaces the bitmap contents under the owning `Mutex`, storing only words that changed.
    /// Wait-free and linearizable: any still-live range keeps its bit set in both old and new
    /// words.
    pub(crate) fn insert_words(&self, words: &[u64; Self::WORDS]) {
        for (dst, &src) in self.words.iter().zip(words.iter()) {
            if src != 0 && (dst.load(Ordering::Relaxed) & src) != src {
                dst.fetch_or(src, Ordering::Release);
            }
        }
    }

    pub(crate) fn store_words(&self, words: &[u64; Self::WORDS]) {
        for (dst, &src) in self.words.iter().zip(words.iter()) {
            if dst.load(Ordering::Relaxed) != src {
                dst.store(src, Ordering::Release);
            }
        }
    }

    pub(crate) fn rebuild_from_ranges(&self, ranges: impl Iterator<Item = (u64, u64)>) {
        let mut new_words = [0_u64; Self::WORDS];
        for (start, len) in ranges {
            Self::mark_range_words(&mut new_words, start, len);
        }
        self.store_words(&new_words);
    }

    #[inline]
    pub(crate) fn may_overlap_range(&self, start: u64, len: u64) -> bool {
        if len == 0 {
            return false;
        }
        let first = start >> Self::SHIFT;
        let last = start.saturating_add(len).saturating_sub(1) >> Self::SHIFT;
        if first == last {
            let bit = first & Self::BIT_MASK;
            let wi = usize::try_from(bit >> 6).unwrap_or(0);
            return self
                .words
                .get(wi)
                .is_none_or(|w| (w.load(Ordering::Acquire) & (1_u64 << (bit & 63))) != 0);
        }
        let span = last.saturating_sub(first);
        if span >= Self::BITS {
            return true;
        }
        let fb = first & Self::BIT_MASK;
        let lb = last & Self::BIT_MASK;
        let fw = usize::try_from(fb >> 6).unwrap_or(0);
        let lw = usize::try_from(lb >> 6).unwrap_or(0);
        if fw == lw && fb <= lb {
            let mask = (u64::MAX >> 63_u64.saturating_sub(span)) << (fb & 63);
            return self
                .words
                .get(fw)
                .is_none_or(|w| (w.load(Ordering::Acquire) & mask) != 0);
        }
        for blk in first..=last {
            let bit = blk & Self::BIT_MASK;
            let wi = usize::try_from(bit >> 6).unwrap_or(0);
            if self
                .words
                .get(wi)
                .is_none_or(|w| (w.load(Ordering::Acquire) & (1_u64 << (bit & 63))) != 0)
            {
                return true;
            }
        }
        false
    }

    #[inline]
    pub(crate) fn may_overlap_ranges(&self, ranges: &[(u64, u64)]) -> bool {
        ranges
            .iter()
            .any(|&(start, len)| self.may_overlap_range(start, len))
    }
}

type PreMarkEntry = (u64, Arc<[(u64, u64)]>);
pub(crate) type LeftoverEntry = (u64, bool, Arc<[(u64, u64)]>);
type PendingAsyncForget = (u64, Vec<u64>, Vec<(u64, u64)>);

#[derive(Debug)]
struct PendingLeftoverPreMark {
    seq: u64,
    /// Becomes `true` once `ImageStage` has pushed the corresponding `HandOverAsync` /
    /// `TrimAndCreateSurfaceAsync` into `PendingAsyncMsgs` so any subsequent
    /// `ForgetLeftoversAsync` flushed after it is guaranteed to execute strictly afterwards.
    sent: bool,
    entries: Vec<LeftoverEntry>,
}

#[derive(Debug, Default)]
struct DirtySurfaceState {
    /// Merged sorted disjoint intervals (`worker_non_leftover_ranges ∪ merged_leftovers ∪ pending_pre_marks`).
    merged: Vec<(u64, u64)>,
    /// Reusable scratch buffer for diffing rebuilt intervals against `merged`.
    scratch_merged: Vec<(u64, u64)>,
    /// Reusable scratch buffer for normalizing small pending pre-mark tails before O(N+K) merge.
    scratch_pending: Vec<(u64, u64)>,
    /// Secondary scratch buffer for two-stage O(N+M) sorted merges without allocation.
    scratch_merge_tmp: Vec<(u64, u64)>,
    /// Latest sorted disjoint intervals of NON-forgettable dirty surfaces published by `VulkanWorker`.
    worker_non_leftover_ranges: Vec<(u64, u64)>,
    /// Non-forgettable dirty surface count from the latest `VulkanWorker` publication.
    worker_non_leftover_count: u64,
    /// Ranges pre-marked by `GPUBack` for in-flight async ops (`(pre_mark_seq, phys_ranges)`).
    pending_pre_marks: Vec<PreMarkEntry>,
    /// Merged sorted disjoint intervals of dirty forgettable (`Leftover` / partial) surfaces.
    merged_leftovers: Vec<(u64, u64)>,
    /// Reusable scratch buffer for rebuilding `merged_leftovers`.
    scratch_leftovers: Vec<(u64, u64)>,
    /// Per-surface forgettable entries `(image_id, is_partial_trim, owned_rows)` published by `VulkanWorker`.
    worker_leftover_entries: Vec<LeftoverEntry>,
    /// Latest dirty leftover ranges published by `VulkanWorker` (after applying `pending_async_forgets`).
    worker_leftover_ranges: Vec<(u64, u64)>,
    /// Dirty leftover surface count from the latest `VulkanWorker` publication (after async forgets).
    worker_leftover_count: u64,
    /// Pre-marked forgettable entries for in-flight `HandOverAsync` / `TrimAndCreateSurfaceAsync`.
    pending_leftover_pre_marks: Vec<PendingLeftoverPreMark>,
    /// Monotonic sequence and in-flight async forgets initiated by `gpu-back` before `VulkanWorker` catches up.
    next_forget_seq: u64,
    pending_async_forgets: Vec<PendingAsyncForget>,
    /// Forgotten byte ranges `(until_pre_mark_seq, ranges)` from in-flight `HandOverAsync` /
    /// `TrimAndCreateSurfaceAsync` pre-marks whose old non-leftover source is still in
    /// `worker_non_leftover_ranges` until `retired_seq >= until_pre_mark_seq`. Subtracted ONLY from
    /// `worker_non_leftover_ranges` (never from `pending_pre_marks`), and dropped as soon as
    /// `retired_seq >= until_pre_mark_seq`, so any later draw (`seq > until_pre_mark_seq`) is untouched.
    pending_worker_non_leftover_cuts: Vec<(u64, Vec<(u64, u64)>)>,
    /// Highest `pre_mark_seq` retired by `VulkanWorker`.
    retired_seq: u64,
    /// `(table_ptr, snapshot_revision)` of the last published `ResidentSurfaceTable`.
    worker_snapshot_rev: Option<(usize, u64)>,
    /// Monotonic cursor for `mirror_forgets`, assigned strictly inside `publish_mirror_forget` /
    /// `publish_sync_mirror_forget` while holding the state write lock so concurrent async and
    /// sync publishers never regress `mirror_forget_seq`.
    next_mirror_forget_seq: u64,
    /// Ordered async leftover forgets queued to `VulkanWorker` for `ImageStage` to apply locally
    /// to `SurfaceMirror` without forcing a synchronous `QueryResidentSurfaces` roundtrip.
    mirror_forgets: std::collections::VecDeque<(u64, crate::maxwell_3d::ForgottenLeftovers)>,
    /// Set if `mirror_forgets` exceeded its cap before `ImageStage` drained it (forces fallback).
    mirror_forgets_overflowed: bool,
}

fn ranges_overlap_slice(a: &[(u64, u64)], b: &[(u64, u64)]) -> bool {
    a.iter().any(|&(s, l)| {
        if l == 0 {
            return false;
        }
        let e = s.saturating_add(l);
        b.iter()
            .any(|&(bs, bl)| bl > 0 && s < bs.saturating_add(bl) && bs < e)
    })
}

fn apply_forgets_to_entries(
    entries: &mut Vec<LeftoverEntry>,
    target_ids: Option<&[u64]>,
    phys_ranges: &[(u64, u64)],
    mut out: Option<&mut crate::maxwell_3d::ForgottenLeftovers>,
) {
    apply_forgets_to_entries_dedup(
        entries,
        target_ids,
        phys_ranges,
        None,
        out.as_deref_mut(),
        None,
    );
}

fn apply_forgets_to_entries_dedup(
    entries: &mut Vec<LeftoverEntry>,
    target_ids: Option<&[u64]>,
    phys_ranges: &[(u64, u64)],
    mut seen_ids: Option<&mut Vec<u64>>,
    mut out: Option<&mut crate::maxwell_3d::ForgottenLeftovers>,
    mut forgotten_ranges: Option<&mut Vec<(u64, u64)>>,
) -> bool {
    if entries.is_empty() || phys_ranges.is_empty() {
        return false;
    }
    let mut changed = false;
    let mut keep = Vec::with_capacity(entries.len());
    for (image_id, is_partial_trim, owned_rows) in entries.drain(..) {
        let is_newest = match seen_ids.as_deref_mut() {
            Some(seen) => {
                if seen.contains(&image_id) {
                    false
                } else {
                    seen.push(image_id);
                    true
                }
            }
            None => true,
        };
        if target_ids.is_some_and(|ids| !ids.contains(&image_id))
            || !ranges_overlap_slice(&owned_rows, phys_ranges)
        {
            keep.push((image_id, is_partial_trim, owned_rows));
            continue;
        }
        if !is_partial_trim {
            changed = true;
            if is_newest {
                if let Some(ref mut acc) = out {
                    acc.discarded.push(image_id);
                }
                if let Some(ref mut fr) = forgotten_ranges {
                    fr.extend_from_slice(&owned_rows);
                }
            }
            continue;
        }
        let remaining = crate::surface_bytes::subtract_ranges(&owned_rows, phys_ranges);
        if remaining.is_empty() {
            changed = true;
            if is_newest {
                if let Some(ref mut acc) = out {
                    acc.discarded.push(image_id);
                }
                if let Some(ref mut fr) = forgotten_ranges {
                    fr.extend_from_slice(&owned_rows);
                }
            }
        } else if remaining.as_slice() != owned_rows.as_ref() {
            changed = true;
            if is_newest {
                let cut = crate::surface_bytes::subtract_ranges(&owned_rows, &remaining);
                if let Some(ref mut fr) = forgotten_ranges {
                    fr.extend_from_slice(&cut);
                }
                if let Some(ref mut acc) = out {
                    acc.trimmed.push((image_id, cut));
                }
            }
            keep.push((image_id, true, Arc::from(remaining)));
        } else {
            keep.push((image_id, true, owned_rows));
        }
    }
    *entries = keep;
    changed
}

fn rebuild_worker_leftover_ranges_from_entries(st: &mut DirtySurfaceState) {
    st.worker_leftover_ranges.clear();
    for (_, _, rows) in &st.worker_leftover_entries {
        st.worker_leftover_ranges.extend_from_slice(rows);
    }
    normalize_phys_ranges(&mut st.worker_leftover_ranges);
    st.worker_leftover_count = u64::try_from(st.worker_leftover_entries.len()).unwrap_or(u64::MAX);
}

#[derive(Debug, Default)]
pub(crate) struct DirtySurfaceIndex {
    generation: AtomicU64,
    count: AtomicU64,
    min_start: AtomicU64,
    max_end: AtomicU64,
    pa_bloom: ChunkBloom,
    leftover_count: AtomicU64,
    leftover_min_start: AtomicU64,
    leftover_max_end: AtomicU64,
    leftover_bloom: ChunkBloom,
    /// Last published `(table_ptr, drawn_revision, leftovers_revision)` for lock-free unchanged-rev
    /// fast exit on `VulkanWorker` (`0` means `None`).
    last_worker_ptr: AtomicUsize,
    last_worker_drawn_rev: AtomicU64,
    last_worker_leftover_rev: AtomicU64,
    /// Latest `forget_seq` published into `state.mirror_forgets` after `ForgetLeftoversAsync` was
    /// queued into `VulkanWorker`'s FIFO (`ImageStage` fast-path lock-free check).
    mirror_forget_seq: AtomicU64,
    /// Worker-only scratch buffers used to collect and pre-normalize surface ranges outside
    /// `self.state.write()`, minimizing RwLock hold time against `gpu-back` / `gpu-image` readers.
    publish_scratch: Mutex<(Vec<(u64, u64)>, Vec<LeftoverEntry>)>,
    state: RwLock<DirtySurfaceState>,
}

/// Merges two already-normalized (strictly ascending, disjoint, non-empty) physical range slices
/// into `out` in O(a.len() + b.len()), coalescing overlapping or adjacent intervals without sorting.
fn merge_normalized_phys_ranges_into(
    a: &[(u64, u64)],
    b: &[(u64, u64)],
    out: &mut Vec<(u64, u64)>,
) {
    out.clear();
    out.reserve(a.len().saturating_add(b.len()));
    let mut i = 0usize;
    let mut j = 0usize;
    let push_coalesced = |out: &mut Vec<(u64, u64)>, (start, len): (u64, u64)| {
        if len == 0 {
            return;
        }
        if let Some((prev_start, prev_len)) = out.last_mut() {
            let prev_end = prev_start.saturating_add(*prev_len);
            if start <= prev_end {
                let end = start.saturating_add(len);
                if end > prev_end {
                    *prev_len = end.saturating_sub(*prev_start);
                }
                return;
            }
        }
        out.push((start, len));
    };
    while let (Some(&va), Some(&vb)) = (a.get(i), b.get(j)) {
        if va <= vb {
            push_coalesced(out, va);
            i = i.saturating_add(1);
        } else {
            push_coalesced(out, vb);
            j = j.saturating_add(1);
        }
    }
    if let Some(rest) = a.get(i..) {
        for &v in rest {
            push_coalesced(out, v);
        }
    }
    if let Some(rest) = b.get(j..) {
        for &v in rest {
            push_coalesced(out, v);
        }
    }
}

impl DirtySurfaceIndex {
    fn rebuild_and_publish_leftovers_locked(&self, st: &mut DirtySurfaceState) {
        let mut pending_leftover_count = 0_u64;
        if st.pending_leftover_pre_marks.is_empty() {
            st.scratch_leftovers.clear();
            st.scratch_leftovers
                .extend_from_slice(&st.worker_leftover_ranges);
        } else {
            st.scratch_pending.clear();
            for pm in &st.pending_leftover_pre_marks {
                for (_, _, rows) in &pm.entries {
                    st.scratch_pending.extend_from_slice(rows);
                    pending_leftover_count = pending_leftover_count.saturating_add(1);
                }
            }
            normalize_phys_ranges(&mut st.scratch_pending);
            if st.worker_leftover_ranges.is_empty() {
                std::mem::swap(&mut st.scratch_leftovers, &mut st.scratch_pending);
            } else if st.scratch_pending.is_empty() {
                st.scratch_leftovers.clear();
                st.scratch_leftovers
                    .extend_from_slice(&st.worker_leftover_ranges);
            } else {
                merge_normalized_phys_ranges_into(
                    &st.worker_leftover_ranges,
                    &st.scratch_pending,
                    &mut st.scratch_leftovers,
                );
            }
        }
        let total_leftovers = st
            .worker_leftover_count
            .saturating_add(pending_leftover_count);
        if st.scratch_leftovers != st.merged_leftovers {
            std::mem::swap(&mut st.merged_leftovers, &mut st.scratch_leftovers);
            let mut new_words = [0_u64; ChunkBloom::WORDS];
            for &(s, l) in &st.merged_leftovers {
                ChunkBloom::mark_range_words(&mut new_words, s, l);
            }
            self.leftover_bloom.insert_words(&new_words);
            let (min_s, max_e) = match (st.merged_leftovers.first(), st.merged_leftovers.last()) {
                (Some(&(s, _)), Some(&(ls, ll))) => (s, ls.saturating_add(ll)),
                _ => (u64::MAX, 0),
            };
            self.leftover_min_start.store(min_s, Ordering::Release);
            self.leftover_max_end.store(max_e, Ordering::Release);
            self.leftover_count.store(total_leftovers, Ordering::Release);
            self.leftover_bloom.store_words(&new_words);
        } else {
            self.leftover_count.store(total_leftovers, Ordering::Release);
        }
    }

    fn rebuild_and_publish_locked(&self, st: &mut DirtySurfaceState) {
        self.rebuild_and_publish_leftovers_locked(st);
        self.rebuild_and_publish_drawn_locked(st);
    }

    fn rebuild_and_publish_drawn_locked(&self, st: &mut DirtySurfaceState) {
        st.scratch_merged.clear();
        if st.pending_worker_non_leftover_cuts.is_empty() || st.worker_non_leftover_ranges.is_empty()
        {
            if st.merged_leftovers.is_empty() {
                st.scratch_merged
                    .extend_from_slice(&st.worker_non_leftover_ranges);
            } else if st.worker_non_leftover_ranges.is_empty() {
                st.scratch_merged.extend_from_slice(&st.merged_leftovers);
            } else {
                merge_normalized_phys_ranges_into(
                    &st.worker_non_leftover_ranges,
                    &st.merged_leftovers,
                    &mut st.scratch_merged,
                );
            }
        } else {
            let mut cur = st.worker_non_leftover_ranges.clone();
            for (_, cut) in &st.pending_worker_non_leftover_cuts {
                cur = crate::surface_bytes::subtract_ranges(&cur, cut);
                if cur.is_empty() {
                    break;
                }
            }
            if st.merged_leftovers.is_empty() {
                st.scratch_merged.extend_from_slice(&cur);
            } else if cur.is_empty() {
                st.scratch_merged.extend_from_slice(&st.merged_leftovers);
            } else {
                merge_normalized_phys_ranges_into(
                    &cur,
                    &st.merged_leftovers,
                    &mut st.scratch_merged,
                );
            }
        }
        if !st.pending_pre_marks.is_empty() {
            st.scratch_pending.clear();
            for (_, ranges) in &st.pending_pre_marks {
                st.scratch_pending.extend_from_slice(ranges);
            }
            normalize_phys_ranges(&mut st.scratch_pending);
            if st.scratch_merged.is_empty() {
                std::mem::swap(&mut st.scratch_merged, &mut st.scratch_pending);
            } else if !st.scratch_pending.is_empty() {
                merge_normalized_phys_ranges_into(
                    &st.scratch_merged,
                    &st.scratch_pending,
                    &mut st.scratch_merge_tmp,
                );
                std::mem::swap(&mut st.scratch_merged, &mut st.scratch_merge_tmp);
            }
        }
        let pending_leftover_count: u64 = st
            .pending_leftover_pre_marks
            .iter()
            .map(|pm| u64::try_from(pm.entries.len()).unwrap_or(u64::MAX))
            .fold(0_u64, u64::saturating_add);
        let total_count = st
            .worker_non_leftover_count
            .saturating_add(st.worker_leftover_count)
            .saturating_add(pending_leftover_count)
            .saturating_add(u64::try_from(st.pending_pre_marks.len()).unwrap_or(u64::MAX));
        if st.scratch_merged == st.merged {
            self.count.store(total_count, Ordering::Release);
            return;
        }
        std::mem::swap(&mut st.merged, &mut st.scratch_merged);
        let mut new_words = [0_u64; ChunkBloom::WORDS];
        for &(s, l) in &st.merged {
            ChunkBloom::mark_range_words(&mut new_words, s, l);
        }
        // Insert newly covered chunks before publishing `min_start`/`max_end`/`count`/`generation`,
        // then clear stale bits so readers never observe a false negative during removals.
        self.pa_bloom.insert_words(&new_words);
        let (min_s, max_e) = match (st.merged.first(), st.merged.last()) {
            (Some(&(s, _)), Some(&(ls, ll))) => (s, ls.saturating_add(ll)),
            _ => (u64::MAX, 0),
        };
        self.min_start.store(min_s, Ordering::Release);
        self.max_end.store(max_e, Ordering::Release);
        self.count.store(total_count, Ordering::Release);
        self.generation.fetch_add(1, Ordering::Release);
        self.pa_bloom.store_words(&new_words);
    }

    /// Pre-marks `ranges` as dirty for an in-flight async worker op tagged with `seq`.
    ///
    /// Survives concurrent `publish()` calls from earlier worker ops and is retired atomically
    /// when `VulkanWorker` completes the op with `publish_with_retire(_, Some(seq))`.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the caller gives its only copy away"
    )]
    /// Pre-marks `ranges` (and optional `leftover_ranges`) for an in-flight async worker op
    /// tagged with `seq` under a single write lock.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "the caller gives its only copies away"
    )]
    pub(crate) fn pre_mark_with_leftovers(
        &self,
        seq: u64,
        ranges: Arc<[(u64, u64)]>,
        leftover_entries: Option<Vec<LeftoverEntry>>,
    ) {
        let has_ranges = !ranges.is_empty();
        let has_leftovers = leftover_entries.as_ref().is_some_and(|r| !r.is_empty());
        if !has_ranges && !has_leftovers {
            return;
        }
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if seq <= st.retired_seq {
            return;
        }
        if has_ranges {
            // ALWAYS record the entry in `pending_pre_marks` even when `merged` already covers it
            // so an earlier op retiring from `merged` cannot unmark these bytes.
            let already_covered = ranges_cover(&st.merged, &ranges);
            let owed = Arc::clone(&ranges);
            st.pending_pre_marks.push((seq, owed));
            let total_count = st
                .worker_non_leftover_count
                .saturating_add(st.worker_leftover_count)
                .saturating_add(u64::try_from(st.pending_pre_marks.len()).unwrap_or(u64::MAX));
            if already_covered {
                self.count.store(total_count, Ordering::Release);
            } else {
                let st_ref = &mut *st;
                st_ref.scratch_pending.clear();
                st_ref.scratch_pending.extend_from_slice(&ranges);
                normalize_phys_ranges(&mut st_ref.scratch_pending);
                merge_normalized_phys_ranges_into(
                    &st_ref.merged,
                    &st_ref.scratch_pending,
                    &mut st_ref.scratch_merged,
                );
                std::mem::swap(&mut st_ref.merged, &mut st_ref.scratch_merged);
                for &(s, l) in ranges.iter() {
                    self.pa_bloom.insert_range(s, l);
                }
                let (min_s, max_e) = match (st.merged.first(), st.merged.last()) {
                    (Some(&(s, _)), Some(&(ls, ll))) => (s, ls.saturating_add(ll)),
                    _ => (u64::MAX, 0),
                };
                self.min_start.store(min_s, Ordering::Release);
                self.max_end.store(max_e, Ordering::Release);
                self.count.store(total_count, Ordering::Release);
                self.generation.fetch_add(1, Ordering::Release);
            }
        }
        if let Some(mut entries) = leftover_entries
            && !entries.is_empty()
        {
            // Preserve `SurfaceOrigin::Leftover` (`is_partial_trim == false`) if an in-place
            // trim updates an existing leftover whose immutable origin is already known here.
            for (id, is_partial_trim, _) in &mut entries {
                if *is_partial_trim
                    && (st
                        .worker_leftover_entries
                        .iter()
                        .any(|&(oid, partial, _)| oid == *id && !partial)
                        || st.pending_leftover_pre_marks.iter().any(|pm| {
                            pm.entries
                                .iter()
                                .any(|&(oid, partial, _)| oid == *id && !partial)
                        }))
                {
                    *is_partial_trim = false;
                }
            }
            if !st.pending_async_forgets.is_empty() {
                for (_, target_ids, phys) in &st.pending_async_forgets {
                    apply_forgets_to_entries(&mut entries, Some(target_ids.as_slice()), phys, None);
                }
            }
            if !entries.is_empty() {
                let leftovers_covered = entries
                    .iter()
                    .all(|(_, _, r)| ranges_cover(&st.merged_leftovers, r));
                let drawn_covered = leftovers_covered
                    || entries.iter().all(|(_, _, r)| ranges_cover(&st.merged, r));
                st.pending_leftover_pre_marks.push(PendingLeftoverPreMark {
                    seq,
                    sent: false,
                    entries,
                });
                if leftovers_covered {
                    let pending_leftover_count: u64 = st
                        .pending_leftover_pre_marks
                        .iter()
                        .map(|pm| u64::try_from(pm.entries.len()).unwrap_or(u64::MAX))
                        .fold(0_u64, u64::saturating_add);
                    self.leftover_count.store(
                        st.worker_leftover_count
                            .saturating_add(pending_leftover_count),
                        Ordering::Release,
                    );
                } else {
                    self.rebuild_and_publish_leftovers_locked(&mut st);
                }
                if drawn_covered {
                    let pending_leftover_count: u64 = st
                        .pending_leftover_pre_marks
                        .iter()
                        .map(|pm| u64::try_from(pm.entries.len()).unwrap_or(u64::MAX))
                        .fold(0_u64, u64::saturating_add);
                    let total_count = st
                        .worker_non_leftover_count
                        .saturating_add(st.worker_leftover_count)
                        .saturating_add(pending_leftover_count)
                        .saturating_add(
                            u64::try_from(st.pending_pre_marks.len()).unwrap_or(u64::MAX),
                        );
                    self.count.store(total_count, Ordering::Release);
                } else {
                    self.rebuild_and_publish_drawn_locked(&mut st);
                }
            }
        }
    }

    /// Marks the leftover pre-mark for `seq` as enqueued in `PendingAsyncMsgs` so `gpu-back`
    /// can safely forget it asynchronously via `ForgetLeftoversAsync` strictly after it.
    pub(crate) fn mark_leftover_pre_mark_sent(&self, seq: u64) {
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        for pm in &mut st.pending_leftover_pre_marks {
            if pm.seq == seq {
                pm.sent = true;
                break;
            }
        }
    }

    pub(crate) fn pre_mark(&self, seq: u64, ranges: Arc<[(u64, u64)]>) {
        self.pre_mark_with_leftovers(seq, ranges, None);
    }

    pub(crate) fn publish(&self, surfaces: Option<&ResidentSurfaceTable>) {
        self.publish_with_retire(surfaces, None);
    }

    pub(crate) fn publish_with_retire(
        &self,
        surfaces: Option<&ResidentSurfaceTable>,
        retire_seq: Option<u64>,
    ) {
        self.publish_with_retire_and_forget(surfaces, retire_seq, None);
    }

    pub(crate) fn publish_retiring_async_forget(
        &self,
        surfaces: Option<&ResidentSurfaceTable>,
        retire_forget_seq: u64,
    ) {
        self.publish_with_retire_and_forget(surfaces, None, Some(retire_forget_seq));
    }

    fn publish_with_retire_and_forget(
        &self,
        surfaces: Option<&ResidentSurfaceTable>,
        retire_seq: Option<u64>,
        retire_forget_seq: Option<u64>,
    ) {
        let (cur_ptr, cur_drawn_rev, cur_leftover_rev) =
            surfaces.map_or((0_usize, 0_u64, 0_u64), |s| {
                (
                    std::ptr::from_ref(s) as usize,
                    s.drawn_revision(),
                    s.leftovers_revision(),
                )
            });
        let prev_ptr = self.last_worker_ptr.load(Ordering::Relaxed);
        let drawn_unchanged = cur_ptr == prev_ptr
            && cur_drawn_rev == self.last_worker_drawn_rev.load(Ordering::Relaxed);
        let leftover_unchanged = cur_ptr == prev_ptr
            && cur_leftover_rev == self.last_worker_leftover_rev.load(Ordering::Relaxed);
        if drawn_unchanged && leftover_unchanged {
            if retire_seq.is_none() && retire_forget_seq.is_none() {
                return;
            }
            let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
            if let Some(fseq) = retire_forget_seq {
                st.pending_async_forgets.retain(|(s, _, _)| *s != fseq);
            }
            let mut drawn_pre_changed = false;
            let mut leftover_pre_changed = false;
            if let Some(seq) = retire_seq
                && seq > st.retired_seq
            {
                st.retired_seq = seq;
                let before_p = st.pending_pre_marks.len();
                let before_l = st.pending_leftover_pre_marks.len();
                let before_c = st.pending_worker_non_leftover_cuts.len();
                st.pending_pre_marks.retain(|(s, _)| *s > seq);
                st.pending_leftover_pre_marks.retain(|pm| pm.seq > seq);
                st.pending_worker_non_leftover_cuts
                    .retain(|(s, _)| *s > seq);
                drawn_pre_changed = st.pending_pre_marks.len() != before_p
                    || st.pending_worker_non_leftover_cuts.len() != before_c;
                leftover_pre_changed = st.pending_leftover_pre_marks.len() != before_l;
            }
            if leftover_pre_changed {
                self.rebuild_and_publish_leftovers_locked(&mut st);
            }
            if drawn_pre_changed || leftover_pre_changed {
                self.rebuild_and_publish_drawn_locked(&mut st);
            }
            return;
        }

        // Collect and pre-normalize ONLY the sets whose revision changed OUTSIDE `self.state.write()`
        // so concurrent readers on `gpu-back` and `gpu-image` are not blocked while scanning.
        let mut scratch = self
            .publish_scratch
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let (ref mut non_leftover_buf, ref mut leftover_entries_buf) = *scratch;
        let non_leftover_count = if !drawn_unchanged || !leftover_unchanged {
            non_leftover_buf.clear();
            if let Some(s) = surfaces {
                s.collect_drawn_non_leftover_memory(non_leftover_buf);
                s.dirty_count().saturating_sub(s.dirty_leftover_count())
            } else {
                0
            }
        } else {
            0
        };
        if !leftover_unchanged {
            leftover_entries_buf.clear();
            if let Some(s) = surfaces {
                s.collect_drawn_leftover_entries(leftover_entries_buf);
            }
        }

        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(fseq) = retire_forget_seq {
            st.pending_async_forgets.retain(|(s, _, _)| *s != fseq);
        }
        let mut drawn_pre_changed = false;
        let mut leftover_pre_changed = false;
        if let Some(seq) = retire_seq
            && seq > st.retired_seq
        {
            st.retired_seq = seq;
            let before_p = st.pending_pre_marks.len();
            let before_l = st.pending_leftover_pre_marks.len();
            let before_c = st.pending_worker_non_leftover_cuts.len();
            st.pending_pre_marks.retain(|(s, _)| *s > seq);
            st.pending_leftover_pre_marks.retain(|pm| pm.seq > seq);
            st.pending_worker_non_leftover_cuts
                .retain(|(s, _)| *s > seq);
            drawn_pre_changed = st.pending_pre_marks.len() != before_p
                || st.pending_worker_non_leftover_cuts.len() != before_c;
            leftover_pre_changed = st.pending_leftover_pre_marks.len() != before_l;
        }
        st.worker_snapshot_rev = surfaces.map(|s| (cur_ptr, s.snapshot_revision()));
        if !drawn_unchanged || !leftover_unchanged {
            std::mem::swap(&mut st.worker_non_leftover_ranges, non_leftover_buf);
            st.worker_non_leftover_count = non_leftover_count;
            self.last_worker_drawn_rev
                .store(cur_drawn_rev, Ordering::Relaxed);
        }
        if !leftover_unchanged {
            std::mem::swap(&mut st.worker_leftover_entries, leftover_entries_buf);
            if !st.pending_async_forgets.is_empty() {
                let pending = std::mem::take(&mut st.pending_async_forgets);
                for (_, target_ids, phys) in &pending {
                    apply_forgets_to_entries(
                        &mut st.worker_leftover_entries,
                        Some(target_ids.as_slice()),
                        phys,
                        None,
                    );
                }
                st.pending_async_forgets = pending;
            }
            rebuild_worker_leftover_ranges_from_entries(&mut st);
            self.last_worker_leftover_rev
                .store(cur_leftover_rev, Ordering::Relaxed);
        }
        self.last_worker_ptr.store(cur_ptr, Ordering::Relaxed);
        if !leftover_unchanged || leftover_pre_changed {
            self.rebuild_and_publish_leftovers_locked(&mut st);
        }
        if !drawn_unchanged || !leftover_unchanged || drawn_pre_changed || leftover_pre_changed {
            self.rebuild_and_publish_drawn_locked(&mut st);
        }
    }

    /// Attempts to forget published leftover/partial surfaces overlapping `phys_ranges` locally on
    /// `gpu-back` without stalling for `VulkanWorker`. Returns `None` when an in-flight
    /// `ImageStage` leftover pre-mark overlaps `phys_ranges` (caller falls back to synchronous
    /// `WorkerMsg::ForgetLeftovers`). Otherwise returns `Some((forget_seq, target_ids, forgotten))`.
    pub(crate) fn try_forget_leftovers_async(
        &self,
        phys_ranges: &[(u64, u64)],
    ) -> Option<(u64, Vec<u64>, crate::maxwell_3d::ForgottenLeftovers)> {
        self.try_forget_leftovers_in_order(phys_ranges, |_| true)
    }

    /// Like [`Self::try_forget_leftovers_async`], first collecting the full owned physical extent
    /// of every leftover/partial surface overlapping `phys_ranges` and invoking `extent_safe` before
    /// mutating state. When `extent_safe` returns `false`, returns `None` without side effects so
    /// the caller can drain `ImageStage` up to `last_surface_op` first.
    pub(crate) fn try_forget_leftovers_in_order<F>(
        &self,
        phys_ranges: &[(u64, u64)],
        extent_safe: F,
    ) -> Option<(u64, Vec<u64>, crate::maxwell_3d::ForgottenLeftovers)>
    where
        F: FnOnce(&[(u64, u64)]) -> bool,
    {
        self.try_forget_leftovers_in_order_or_wait(phys_ranges, |extent| {
            if extent_safe(extent) { None } else { Some(0) }
        })
        .ok()
    }

    /// Like [`Self::try_forget_leftovers_in_order`], taking `blocking_op(extent) -> Option<u64>`
    /// which returns `None` when `extent` is free of queued writes or `Some(op_seq)` naming the
    /// highest blocking queued op. Returns `Err(Some(op_seq))` when blocked by a specific op (so
    /// the caller can wait only up to `op_seq` instead of draining all trailing ops) or `Err(None)`
    /// when an unsent leftover pre-mark overlaps `phys_ranges`.
    #[expect(
        clippy::type_complexity,
        reason = "internal tuple matching try_forget_leftovers_in_order"
    )]
    pub(crate) fn try_forget_leftovers_in_order_or_wait<F>(
        &self,
        phys_ranges: &[(u64, u64)],
        blocking_op: F,
    ) -> Result<(u64, Vec<u64>, crate::maxwell_3d::ForgottenLeftovers), Option<u64>>
    where
        F: FnOnce(&[(u64, u64)]) -> Option<u64>,
    {
        if self.leftover_count.load(Ordering::Acquire) == 0 || phys_ranges.is_empty() {
            return Ok((0, Vec::new(), crate::maxwell_3d::ForgottenLeftovers::default()));
        }
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        // Only bail to synchronous `ForgetLeftovers` if an overlapping `HandOverAsync` /
        // `TrimAndCreateSurfaceAsync` pre-mark has NOT been pushed to `PendingAsyncMsgs` yet
        // (brief window while `ImageStage` is mid-hand-over). Once `sent == true`, its message
        // is already ahead of our `ForgetLeftoversAsync` in the FIFO.
        if st.pending_leftover_pre_marks.iter().any(|pm| {
            !pm.sent
                && pm
                    .entries
                    .iter()
                    .any(|(_, _, rows)| ranges_overlap_slice(rows, phys_ranges))
        }) {
            return Err(None);
        }
        let mut extent: Vec<(u64, u64)> = Vec::new();
        for pm in &st.pending_leftover_pre_marks {
            for (_, _, rows) in &pm.entries {
                if ranges_overlap_slice(rows, phys_ranges) {
                    extent.extend_from_slice(rows);
                }
            }
        }
        for (_, _, rows) in &st.worker_leftover_entries {
            if ranges_overlap_slice(rows, phys_ranges) {
                extent.extend_from_slice(rows);
            }
        }
        if extent.is_empty() {
            return Ok((0, Vec::new(), crate::maxwell_3d::ForgottenLeftovers::default()));
        }
        normalize_phys_ranges(&mut extent);
        if let Some(op) = blocking_op(&extent) {
            return Err(Some(op));
        }
        let mut out = crate::maxwell_3d::ForgottenLeftovers::default();
        let mut seen_ids: Vec<u64> = Vec::new();
        let mut pre_changed = false;
        let mut new_cuts: Vec<(u64, Vec<(u64, u64)>)> = Vec::new();
        for pm in st.pending_leftover_pre_marks.iter_mut().rev() {
            let mut pm_forgotten: Vec<(u64, u64)> = Vec::new();
            if apply_forgets_to_entries_dedup(
                &mut pm.entries,
                None,
                phys_ranges,
                Some(&mut seen_ids),
                Some(&mut out),
                Some(&mut pm_forgotten),
            ) {
                pre_changed = true;
                if !pm_forgotten.is_empty() {
                    normalize_phys_ranges(&mut pm_forgotten);
                    new_cuts.push((pm.seq, pm_forgotten));
                }
            }
        }
        if pre_changed {
            st.pending_leftover_pre_marks
                .retain(|pm| !pm.entries.is_empty());
        }
        let worker_changed = apply_forgets_to_entries_dedup(
            &mut st.worker_leftover_entries,
            None,
            phys_ranges,
            Some(&mut seen_ids),
            Some(&mut out),
            None,
        );
        if !new_cuts.is_empty() {
            st.pending_worker_non_leftover_cuts.extend(new_cuts);
        }
        if out.is_empty() {
            if pre_changed || worker_changed {
                if worker_changed {
                    rebuild_worker_leftover_ranges_from_entries(&mut st);
                }
                self.rebuild_and_publish_locked(&mut st);
            }
            return Ok((0, Vec::new(), out));
        }
        let mut target_ids = Vec::with_capacity(out.len());
        target_ids.extend_from_slice(&out.discarded);
        for &(id, _) in &out.trimmed {
            target_ids.push(id);
        }
        st.next_forget_seq = st.next_forget_seq.wrapping_add(1).max(1);
        let forget_seq = st.next_forget_seq;
        st.pending_async_forgets
            .push((forget_seq, target_ids.clone(), phys_ranges.to_vec()));
        if worker_changed {
            rebuild_worker_leftover_ranges_from_entries(&mut st);
        }
        self.rebuild_and_publish_locked(&mut st);
        Ok((forget_seq, target_ids, out))
    }

    /// Returns the newest `forget_seq` published for `ImageStage::sync_mirror_forgets`.
    #[inline]
    pub(crate) fn mirror_forget_seq(&self) -> u64 {
        self.mirror_forget_seq.load(Ordering::Acquire)
    }

    /// Publishes an already-queued `ForgetLeftoversAsync` delta for `ImageStage` to apply directly
    /// to its local `SurfaceMirror` without a blocking `QueryResidentSurfaces` roundtrip.
    pub(crate) fn publish_mirror_forget(
        &self,
        forget_seq: u64,
        forgotten: crate::maxwell_3d::ForgottenLeftovers,
    ) {
        if forget_seq == 0 || forgotten.is_empty() {
            return;
        }
        self.publish_sync_mirror_forget(forgotten);
    }

    /// Publishes a completed synchronous `ForgetLeftovers` delta for `ImageStage` to apply
    /// directly to its local `SurfaceMirror` without bumping `mirror_epoch` and forcing a
    /// blocking `QueryResidentSurfaces` roundtrip.
    pub(crate) fn publish_sync_mirror_forget(
        &self,
        forgotten: crate::maxwell_3d::ForgottenLeftovers,
    ) {
        if forgotten.is_empty() {
            return;
        }
        const MAX_PENDING_MIRROR_FORGETS: usize = 256;
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        st.next_mirror_forget_seq = st.next_mirror_forget_seq.wrapping_add(1).max(1);
        let mseq = st.next_mirror_forget_seq;
        if st.mirror_forgets.len() >= MAX_PENDING_MIRROR_FORGETS {
            st.mirror_forgets.clear();
            st.mirror_forgets_overflowed = true;
        } else if !st.mirror_forgets_overflowed {
            st.mirror_forgets.push_back((mseq, forgotten));
        }
        self.mirror_forget_seq.store(mseq, Ordering::Release);
    }

    /// Drains all published async leftover forgets newer than `last_seq` for `ImageStage`.
    /// Returns `None` if the bounded queue overflowed (caller must resync via
    /// `QueryResidentSurfaces`).
    pub(crate) fn take_mirror_forgets_since(
        &self,
        last_seq: u64,
    ) -> Option<(u64, Vec<crate::maxwell_3d::ForgottenLeftovers>)> {
        let head = self.mirror_forget_seq.load(Ordering::Acquire);
        if head == last_seq {
            return Some((last_seq, Vec::new()));
        }
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let latest = self.mirror_forget_seq.load(Ordering::Acquire);
        if st.mirror_forgets_overflowed {
            st.mirror_forgets_overflowed = false;
            st.mirror_forgets.clear();
            return None;
        }
        let mut out = Vec::new();
        while let Some(&(seq, _)) = st.mirror_forgets.front() {
            if seq > latest {
                break;
            }
            if let Some((seq, forgotten)) = st.mirror_forgets.pop_front()
                && seq > last_seq
            {
                out.push(forgotten);
            }
        }
        Some((latest, out))
    }

    /// Retires pre-marks up to `seq` when an async op completed without needing a table snapshot
    /// rebuild (e.g. a surface that was already dirty on the worker or failed cleanly).
    pub(crate) fn retire_pre_marks(&self, seq: u64) {
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if seq <= st.retired_seq {
            return;
        }
        st.retired_seq = seq;
        let before = st.pending_pre_marks.len();
        let before_l = st.pending_leftover_pre_marks.len();
        let before_c = st.pending_worker_non_leftover_cuts.len();
        st.pending_pre_marks.retain(|(s, _)| *s > seq);
        st.pending_leftover_pre_marks.retain(|pm| pm.seq > seq);
        st.pending_worker_non_leftover_cuts
            .retain(|(s, _)| *s > seq);
        if st.pending_pre_marks.len() != before
            || st.pending_leftover_pre_marks.len() != before_l
            || st.pending_worker_non_leftover_cuts.len() != before_c
        {
            self.rebuild_and_publish_locked(&mut st);
        }
    }

    /// Takes back the pre-mark of an op that never got to the worker. Those of the ops before it,
    /// which may still wait there, stay.
    pub(crate) fn cancel_pre_mark(&self, seq: u64) {
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let before = st.pending_pre_marks.len();
        let before_l = st.pending_leftover_pre_marks.len();
        let before_c = st.pending_worker_non_leftover_cuts.len();
        st.pending_pre_marks.retain(|&(other, _)| other != seq);
        st.pending_leftover_pre_marks.retain(|pm| pm.seq != seq);
        st.pending_worker_non_leftover_cuts
            .retain(|&(other, _)| other != seq);
        if st.pending_pre_marks.len() != before
            || st.pending_leftover_pre_marks.len() != before_l
            || st.pending_worker_non_leftover_cuts.len() != before_c
        {
            self.rebuild_and_publish_locked(&mut st);
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    pub(crate) fn count(&self) -> u64 {
        self.count.load(Ordering::Acquire)
    }

    /// Lock-free conservative overlap check for a single physical bounding box `[min_pa, max_pa)`.
    #[inline]
    pub(crate) fn may_overlap_pa_bounds(&self, min_pa: u64, max_pa: u64) -> bool {
        if min_pa >= max_pa || self.count() == 0 {
            return false;
        }
        let min_s = self.min_start.load(Ordering::Acquire);
        let max_e = self.max_end.load(Ordering::Acquire);
        if min_pa >= max_e || max_pa <= min_s {
            return false;
        }
        self.pa_bloom
            .may_overlap_ranges(&[(min_pa, max_pa.saturating_sub(min_pa))])
    }

    /// Lock-free fast-reject overlap check against dirty `SurfaceOrigin::Leftover` ranges.
    pub(crate) fn overlaps_leftovers(&self, ranges: &[(u64, u64)]) -> bool {
        if self.leftover_count.load(Ordering::Acquire) == 0 || ranges.is_empty() {
            return false;
        }
        let min_s = self.leftover_min_start.load(Ordering::Acquire);
        let max_e = self.leftover_max_end.load(Ordering::Acquire);
        let any_in_bbox = ranges
            .iter()
            .any(|&(start, len)| len > 0 && start < max_e && start.saturating_add(len) > min_s);
        if !any_in_bbox || !self.leftover_bloom.may_overlap_ranges(ranges) {
            return false;
        }
        let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
        ranges
            .iter()
            .filter(|&&(_, len)| len > 0)
            .any(|&(start, len)| {
                let idx = st
                    .merged_leftovers
                    .partition_point(|&(s, l)| s.saturating_add(l) <= start);
                st.merged_leftovers
                    .get(idx)
                    .is_some_and(|&(s, _)| s < start.saturating_add(len))
            })
    }

    pub(crate) fn overlaps(&self, ranges: &[(u64, u64)]) -> bool {
        if self.count() == 0 {
            return false;
        }
        let min_s = self.min_start.load(Ordering::Acquire);
        let max_e = self.max_end.load(Ordering::Acquire);
        let any_in_bbox = ranges
            .iter()
            .any(|&(start, len)| len > 0 && start < max_e && start.saturating_add(len) > min_s);
        if !any_in_bbox {
            return false;
        }
        if !self.pa_bloom.may_overlap_ranges(ranges) {
            return false;
        }
        let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
        ranges
            .iter()
            .filter(|&&(_, len)| len > 0)
            .any(|&(start, len)| {
                // First dirty interval that ends after `start`.
                let idx = st
                    .merged
                    .partition_point(|&(s, l)| s.saturating_add(l) <= start);
                st.merged
                    .get(idx)
                    .is_some_and(|&(s, _)| s < start.saturating_add(len))
            })
    }

    /// Marks every `Pending` item in `items` that overlaps a dirty resident surface as `Skipped`,
    /// taking the read lock at most once for the whole batch after a lock-free envelope pre-check.
    pub(crate) fn mark_overlaps_hot_batch(
        &self,
        env_min: u64,
        env_max: u64,
        items: &mut [viberden_gpu_core::maxwell::HotPageDiffItem<'_>],
    ) {
        if items.is_empty() || !self.may_overlap_pa_bounds(env_min, env_max) {
            return;
        }
        let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
        if st.merged.is_empty() {
            return;
        }
        for item in items.iter_mut() {
            if !matches!(
                item.outcome,
                viberden_gpu_core::maxwell::HotPageDiffOutcome::Pending
            ) {
                continue;
            }
            let len = item.shadow.len() as u64;
            if len == 0 {
                continue;
            }
            let start = item.phys_addr;
            let end = start.saturating_add(len);
            let idx = st
                .merged
                .partition_point(|&(s, l)| s.saturating_add(l) <= start);
            if st.merged.get(idx).is_some_and(|&(s, _)| s < end) {
                item.outcome = viberden_gpu_core::maxwell::HotPageDiffOutcome::Skipped;
            }
        }
    }
}

impl DirtySurfaceIndex {
    /// Those of `pages`, which are in order, that hold bytes of a drawn surface.
    pub(crate) fn drawn_pages(&self, pages: &[PageIndex]) -> Vec<PageIndex> {
        let (Some(first), Some(last)) = (pages.first(), pages.last()) else {
            return Vec::new();
        };
        let bytes_of = |page: PageIndex| (page.get().wrapping_shl(12), 0x1000_u64);
        let (start, end) = (bytes_of(*first).0, bytes_of(*last).0.saturating_add(0x1000));
        if !self.overlaps(&[(start, end.saturating_sub(start))]) {
            return Vec::new();
        }
        let state = self.state.read().unwrap_or_else(PoisonError::into_inner);
        let is_drawn = |page: &PageIndex| {
            let (start, len) = bytes_of(*page);
            let next = state
                .merged
                .partition_point(|&(at, len)| at.saturating_add(len) <= start);
            let next = state.merged.get(next);
            next.is_some_and(|&(at, _)| at < start.saturating_add(len))
        };
        pages.iter().copied().filter(is_drawn).collect()
    }
}

/// The first byte of the surfaces of `keys` and the one past the last.
pub(crate) fn bounds_of_all<'a>(keys: impl Iterator<Item = &'a ResidentSurfaceKey>) -> (u64, u64) {
    keys.map(|key| bounds_of(&key.phys_ranges))
        .fold((u64::MAX, 0), |all, one| {
            (all.0.min(one.0), all.1.max(one.1))
        })
}

/// What came of [`ResidentSurfaceTable::mark_clean`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MarkCleanOutcome {
    Cleaned,
    /// It was written to again since, and still holds bytes that guest memory lacks.
    StillDirtyMismatch,
    NotFound,
}

/// What the GPU did to a surface. Only [`ResidentSurfaceTable`] changes it, which keeps count.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct SurfaceContent {
    dirty_on_gpu: bool,
    producer_gen: u64,
}

impl SurfaceContent {
    /// Whether it holds bytes that guest memory lacks.
    pub(crate) const fn is_drawn(self) -> bool {
        self.dirty_on_gpu
    }

    /// Another number with each change of the content.
    pub(crate) const fn producer_gen(self) -> u64 {
        self.producer_gen
    }
}

/// Single resident Color RT or Depth/Stencil ZETA image with cached alias views and coherence metadata.
pub(crate) struct ResidentSurfaceEntry {
    pub(crate) handle: Option<ImageHandle>,
    pub(crate) key: ResidentSurfaceKey,
    /// Precomputed `[first, last)` physical bounds of `key.phys_ranges`, used by `note_drawn` to
    /// avoid walking `phys_ranges` on every draw.
    pub(crate) phys_bounds: (u64, u64),
    /// When `Some`, this surface was partially overwritten in place and owns only these sorted,
    /// non-overlapping physical byte ranges (a strict subset of `key.rows()`). Detached from
    /// `key_to_handle` so it is never mistakenly reused as a whole surface.
    pub(crate) owned_rows: Option<Arc<[(u64, u64)]>>,
    pub(crate) image: vk::Image,
    pub(crate) memory: Option<VkMemAlloc>,
    pub(crate) base_format: vk::Format,
    pub(crate) supports_storage: bool,
    pub(crate) current_layout: vk::ImageLayout,
    /// Inline L0 cache for the most recently requested view (mirrors `ResidentTextureImage::primary_view`),
    /// avoiding `FxHashMap` hashing/probing on every RT/ZETA/sampled-surface lookup.
    pub(crate) last_view: Option<(ResidentSurfaceViewKey, vk::ImageView)>,
    pub(crate) views: FxHashMap<ResidentSurfaceViewKey, vk::ImageView>,
    pub(crate) content: SurfaceContent,
    pub(crate) image_id: u64,
    pub(crate) region_write_epoch: Option<u64>,
    pub(crate) page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
    pub(crate) packing_meta: ResidentSurfacePackingMeta,
    pub(crate) footprint_bytes: usize,
    pub(crate) last_used_seq: u64,
    pub(crate) origin: SurfaceOrigin,
    /// When `true`, this leftover surface has no allocated `VkImage` yet (`image == null()`) and
    /// is backed lazily by original drawn images stored in `Maxwell3dVkSession::deferred_origins`.
    pub(crate) deferred_leftover: bool,
}

impl ResidentSurfaceEntry {
    /// Whether this surface owns only a trimmed subset of its original `key.rows()`.
    #[must_use]
    pub(crate) const fn is_partial(&self) -> bool {
        self.owned_rows.is_some()
    }

    /// Whether `forget_leftovers` may discard or trim this surface (`SurfaceOrigin::Leftover` or
    /// an in-place trimmed partial surface, matching `maxwell_3d::surfaces::forget_leftovers`).
    #[must_use]
    pub(crate) const fn is_forgettable(&self) -> bool {
        matches!(self.origin, SurfaceOrigin::Leftover) || self.is_partial()
    }

    /// The physical byte ranges this surface currently owns (`owned_rows` if trimmed, else
    /// `key.rows()`).
    #[must_use]
    pub(crate) fn owned_rows(&self) -> Arc<[(u64, u64)]> {
        match &self.owned_rows {
            Some(rows) => Arc::clone(rows),
            None => self.key.rows(),
        }
    }

    /// Every aspect of the image.
    pub(crate) fn aspects(&self) -> vk::ImageAspectFlags {
        if !self.key.is_depth_stencil {
            vk::ImageAspectFlags::COLOR
        } else if self.base_format == vk::Format::D32_SFLOAT {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
    }

    /// Returns a cached `VkImageView` for `(vk_format, aspect, swizzle, view_type)`, creating it on demand.
    pub(crate) fn get_or_create_view(
        &mut self,
        dev: &ash::Device,
        view_key: ResidentSurfaceViewKey,
    ) -> Res<vk::ImageView> {
        if let Some((cached_key, cached_view)) = self.last_view
            && cached_key == view_key
        {
            return Ok(cached_view);
        }
        if let Some(&view) = self.views.get(&view_key) {
            self.last_view = Some((view_key, view));
            return Ok(view);
        }
        let (vk_format, aspect, swizzle, view_type) = view_key;
        let is_cross_format_alias = !self.key.is_depth_stencil
            && vk_format != self.base_format
            && !crate::resources::compatible_formats_for(self.base_format).contains(&vk_format);
        let mut restricted_usage_info = vk::ImageViewUsageCreateInfo::default().usage(
            if is_cross_format_alias {
                vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED
            } else {
                vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST
                    | vk::ImageUsageFlags::SAMPLED
            },
        );
        let needs_usage_strip = is_cross_format_alias
            || (self.supports_storage
                && !self.key.is_depth_stencil
                && crate::kepler_compute_sink::storage_image_linear_vk_format(vk_format)
                    != vk_format);
        let layer_count = match view_type {
            vk::ImageViewType::TYPE_2D_ARRAY => self.key.target_layers(),
            vk::ImageViewType::TYPE_2D | vk::ImageViewType::TYPE_3D => 1,
            _ => self.key.array_layers.max(1),
        };
        let mut view_info = vk::ImageViewCreateInfo::default()
            .image(self.image)
            .view_type(view_type)
            .format(vk_format)
            .components(vk::ComponentMapping {
                r: swizzle[0],
                g: swizzle[1],
                b: swizzle[2],
                a: swizzle[3],
            })
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count,
            });
        if needs_usage_strip {
            view_info = view_info.push_next(&mut restricted_usage_info);
        }
        // SAFETY: `dev` and `self.image` are live, and `vk_format`/`aspect` match image creation.
        let view = unsafe { dev.create_image_view(&view_info, None) }
            .map_err(|e| vk_err("vkCreateImageView", e))?;
        self.views.insert(view_key, view);
        self.last_view = Some((view_key, view));
        Ok(view)
    }

    /// Destroys all cached `VkImageView`s, the `VkImage`, and releases its `VkMemAlloc`.
    pub(crate) fn destroy_raw(
        self,
        dev: &ash::Device,
        pool: &std::sync::Mutex<crate::resources::VkMemoryPool>,
    ) {
        for (_, view) in self.views {
            // SAFETY: Device is idle / no GPU work references `view`.
            unsafe { dev.destroy_image_view(view, None) };
        }
        if self.image != vk::Image::null() {
            // SAFETY: Device is idle / no GPU work references `self.image`.
            unsafe { dev.destroy_image(self.image, None) };
        }
        if let Some(alloc) = self.memory {
            crate::resources::free_mem_alloc_raw(dev, pool, alloc);
        }
    }

    /// Destroys all cached `VkImageView`s, the `VkImage`, and releases its `VkMemAlloc`.
    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        let Ok((h, dev)) = dev_handles(ctx) else {
            return;
        };
        self.destroy_raw(dev, &h.memory_pool);
    }
}

const SURFACE_ID_CACHE_SLOTS: usize = 512;
const SURFACE_ID_CACHE_MASK: usize = SURFACE_ID_CACHE_SLOTS - 1;

/// LRU-bounded table of resident Color RT and Depth/Stencil ZETA surfaces backed by a
/// generational [`SlotMap`] for O(1) handle-indexed hot-path access (`docs/architecture.md` §4.3).
pub(crate) struct ResidentSurfaceTable {
    slots: SlotMap<ImageDomain, ResidentSurfaceEntry>,
    /// Those that the bindless heap reads, which making room spares.
    pub(crate) held: HeldSurfaces,
    key_to_handle: FxHashMap<ResidentSurfaceKey, ImageHandle>,
    by_image: FxHashMap<u64, ImageHandle>,
    /// 512-entry direct-mapped cache `(image_id, handle)` fronting `by_image` for O(1) lookups in
    /// `find_with_id` when `ImageStage` passes optimistic `image_id` without a `SlotMap` handle.
    /// Self-populates on `by_image` hit so long-lived targets are never permanently evicted by
    /// monotonically increasing transient `image_id`s.
    id_cache: Box<[Cell<Option<(u64, ImageHandle)>>; SURFACE_ID_CACHE_SLOTS]>,
    on_memory: ByAddress<ImageHandle>,
    /// Those that hold bytes guest memory lacks.
    drawn: ByAddress<ImageHandle>,
    /// Dirty non-forgettable surfaces maintained incrementally so `collect_drawn_non_leftover_memory`
    /// is O(merged_intervals) with zero `by_image` scan or `key.rows()` allocations.
    drawn_non_leftovers: ByAddress<ImageHandle>,
    drawn_count: u64,
    /// Dirty `SurfaceOrigin::Leftover` handles maintained incrementally so `drawn_leftover_memory`
    /// and `dirty_leftover_count` never scan `by_image`.
    drawn_leftovers: FxHashSet<ImageHandle>,
    /// Clean (`!dirty_on_gpu`) surfaces ordered by ascending `(last_used_seq, handle)` for O(1)
    /// amortized LRU eviction without scanning `key_to_handle`.
    clean_lru: BTreeSet<(u64, ImageHandle)>,
    written: RecentChanges,
    total_bytes: usize,
    seq: u64,
    next_image_id: Arc<AtomicU64>,
    snapshot_revision: u64,
    topology_revision: u64,
    drawn_revision: u64,
    leftovers_revision: u64,
    max_bytes: usize,
    max_entries: usize,
}

impl Default for ResidentSurfaceTable {
    fn default() -> Self {
        Self::with_limits(RESIDENT_SURFACE_MAX_BYTES, RESIDENT_SURFACE_MAX_ENTRIES)
    }
}

impl ResidentSurfaceTable {
    #[must_use]
    pub(crate) fn from_device_local(device_local_bytes: u64) -> Self {
        let budget =
            crate::cache_budget::CacheBudget::surfaces_from_device_local(device_local_bytes);
        let max_bytes = usize::try_from(budget.expected).unwrap_or(RESIDENT_SURFACE_MAX_BYTES);
        Self::with_limits(max_bytes, RESIDENT_SURFACE_MAX_ENTRIES)
    }

    #[must_use]
    pub(crate) fn with_limits(max_bytes: usize, max_entries: usize) -> Self {
        // Give the SlotMap headroom above the soft LRU entry cap so dirty-pinned surfaces can
        // transiently exceed `max_entries` before a safe landing point without insert failure.
        let slot_cap = u32::try_from(max_entries.saturating_mul(4).max(64)).unwrap_or(u32::MAX);
        let slots = SlotMap::new(NonZeroU32::new(slot_cap).unwrap_or(NonZeroU32::MIN));
        Self {
            slots,
            held: HeldSurfaces::default(),
            key_to_handle: FxHashMap::default(),
            by_image: FxHashMap::default(),
            id_cache: Box::new(std::array::from_fn(|_| Cell::new(None))),
            on_memory: ByAddress::default(),
            drawn: ByAddress::default(),
            drawn_non_leftovers: ByAddress::default(),
            drawn_count: 0,
            drawn_leftovers: FxHashSet::default(),
            clean_lru: BTreeSet::new(),
            written: RecentChanges::default(),
            total_bytes: 0,
            seq: 0,
            next_image_id: Arc::new(AtomicU64::new(1)),
            snapshot_revision: 0,
            topology_revision: 0,
            drawn_revision: 0,
            leftovers_revision: 0,
            max_bytes,
            max_entries,
        }
    }

    /// Monotonic revision bumped whenever table membership or snapshot-visible metadata changes.
    #[must_use]
    pub(crate) const fn snapshot_revision(&self) -> u64 {
        self.snapshot_revision
    }

    /// Monotonic revision bumped ONLY when table membership changes (insert, replace, evict,
    /// destroy) — NOT when `dirty_on_gpu` flips on an existing resident surface.
    #[must_use]
    pub(crate) const fn topology_revision(&self) -> u64 {
        self.topology_revision
    }

    /// Monotonic revision bumped ONLY when `self.drawn` (dirty surface intervals) changes.
    #[must_use]
    pub(crate) const fn drawn_revision(&self) -> u64 {
        self.drawn_revision
    }

    /// Monotonic revision bumped ONLY when `self.drawn_leftovers` or a leftover's owned rows change.
    #[must_use]
    pub(crate) const fn leftovers_revision(&self) -> u64 {
        self.leftovers_revision
    }

    /// Marks snapshot-visible surface metadata as changed so sink-side caches refresh.
    pub(crate) fn mark_snapshot_changed(&mut self) {
        self.snapshot_revision = self.snapshot_revision.wrapping_add(1);
    }

    fn mark_topology_changed(&mut self) {
        self.topology_revision = self.topology_revision.wrapping_add(1);
    }

    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.by_image.len()
    }

    #[must_use]
    pub(crate) const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    #[must_use]
    pub(crate) const fn dirty_count(&self) -> u64 {
        self.drawn_count
    }

    /// The memory whose bytes a surface holds and guest memory lacks, as few ranges as possible in
    /// ascending order.
    #[cfg(test)]
    pub(crate) fn drawn_memory(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.drawn.covered()
    }

    /// Collects normalized physical ranges of dirty surfaces that are NOT forgettable leftovers.
    pub(crate) fn collect_drawn_non_leftover_memory(&self, out: &mut Vec<(u64, u64)>) {
        out.extend(self.drawn_non_leftovers.covered());
    }

    /// Collects `(image_id, is_partial_trim, owned_rows)` for all dirty forgettable surfaces.
    pub(crate) fn collect_drawn_leftover_entries(&self, out: &mut Vec<LeftoverEntry>) {
        for &handle in &self.drawn_leftovers {
            if let Ok(entry) = self.slots.get(handle) {
                let is_partial_trim = entry.origin != SurfaceOrigin::Leftover && entry.is_partial();
                out.push((entry.image_id, is_partial_trim, entry.owned_rows()));
            }
        }
    }

    /// Physical ranges of dirty `SurfaceOrigin::Leftover` surfaces.
    #[cfg(test)]
    pub(crate) fn drawn_leftover_memory(&self) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.drawn_leftovers
            .iter()
            .filter_map(|&handle| self.slots.get(handle).ok())
            .flat_map(|entry| {
                let rows: &[(u64, u64)] = match &entry.owned_rows {
                    Some(owned) => owned.as_ref(),
                    None => entry.key.phys_ranges.as_ref(),
                };
                rows.iter().copied()
            })
    }

    /// Count of dirty `SurfaceOrigin::Leftover` surfaces.
    #[must_use]
    pub(crate) fn dirty_leftover_count(&self) -> u64 {
        self.drawn_leftovers.len() as u64
    }

    /// Where surfaces came, left or got another content.
    pub(crate) const fn written(&self) -> &RecentChanges {
        &self.written
    }

    /// The GPU writes to the surface. Gives its image, the number of its content, and whether guest
    /// memory had its bytes until now.
    pub(crate) fn note_drawn(&mut self, handle: ImageHandle) -> Option<(u64, u64, bool)> {
        let entry = self.slots.get_mut(handle).ok()?;
        self.written.note_bounds(entry.phys_bounds);
        entry.content.producer_gen = entry.content.producer_gen.saturating_add(1);
        let newly = !entry.content.dirty_on_gpu;
        let old_seq = entry.last_used_seq;
        entry.content.dirty_on_gpu = true;
        let drawn = (entry.image_id, entry.content.producer_gen, newly);
        if newly {
            let owned = entry.owned_rows();
            self.clean_lru.remove(&(old_seq, handle));
            self.drawn.add(handle, &owned);
            self.drawn_count = self.drawn_count.saturating_add(1);
            self.drawn_revision = self.drawn_revision.wrapping_add(1);
            if entry.is_forgettable() {
                if self.drawn_leftovers.insert(handle) {
                    self.leftovers_revision = self.leftovers_revision.wrapping_add(1);
                }
            } else {
                self.drawn_non_leftovers.add(handle, &owned);
            }
            self.mark_snapshot_changed();
        }
        Some(drawn)
    }

    /// An operation of the GPU uses the surface again. With `from_memory` it first gets the bytes
    /// that guest memory has.
    pub(crate) fn use_again(
        &mut self,
        handle: ImageHandle,
        packing_meta: ResidentSurfacePackingMeta,
        from_memory: bool,
    ) {
        self.touch_handle(handle);
        let Ok(entry) = self.slots.get_mut(handle) else {
            return;
        };
        entry.packing_meta = packing_meta;
        if from_memory {
            self.written.note_bounds(entry.phys_bounds);
            entry.content.producer_gen = entry.content.producer_gen.saturating_add(1);
            if entry.region_write_epoch.is_some() || !entry.page_stamps.is_empty() {
                entry.region_write_epoch = None;
                entry.page_stamps = Arc::from([]);
                self.mark_snapshot_changed();
            }
        }
    }

    /// Guest memory has the content `producer_gen` of the image, which `page_stamps` and
    /// `region_write_epoch` prove as long as they hold. Only the last content makes it clean.
    pub(crate) fn mark_clean(
        &mut self,
        image_id: u64,
        producer_gen: u64,
        page_stamps: Arc<[(PageIndex, ContentEpoch)]>,
        region_write_epoch: Option<u64>,
    ) -> MarkCleanOutcome {
        let Some((handle, entry)) = self
            .by_image
            .get(&image_id)
            .and_then(|&handle| Some((handle, self.slots.get_mut(handle).ok()?)))
        else {
            return MarkCleanOutcome::NotFound;
        };
        if entry.content.producer_gen != producer_gen {
            return if entry.content.dirty_on_gpu {
                MarkCleanOutcome::StillDirtyMismatch
            } else {
                MarkCleanOutcome::NotFound
            };
        }
        let mut changed = false;
        let is_partial = entry.is_partial();
        let is_forgettable = entry.is_forgettable();
        let owned = entry.owned_rows();
        if std::mem::take(&mut entry.content.dirty_on_gpu) {
            self.drawn.remove(handle, &owned);
            self.drawn_count = self.drawn_count.saturating_sub(1);
            self.drawn_revision = self.drawn_revision.wrapping_add(1);
            if is_forgettable && self.drawn_leftovers.remove(&handle) {
                self.leftovers_revision = self.leftovers_revision.wrapping_add(1);
            } else {
                self.drawn_non_leftovers.remove(handle, &owned);
            }
            self.clean_lru.insert((entry.last_used_seq, handle));
            changed = true;
        }
        if !is_partial && !page_stamps.is_empty() {
            changed |=
                entry.page_stamps != page_stamps || entry.region_write_epoch != region_write_epoch;
            entry.page_stamps = page_stamps;
            entry.region_write_epoch = region_write_epoch;
        }
        if changed {
            self.mark_snapshot_changed();
        }
        MarkCleanOutcome::Cleaned
    }

    pub(crate) fn set_shared_image_id(&mut self, shared: Arc<AtomicU64>) {
        self.next_image_id = shared;
    }

    pub(crate) fn allocate_image_id(&self) -> u64 {
        loop {
            let id = self.next_image_id.fetch_add(1, Ordering::Relaxed);
            if id != 0 {
                return id;
            }
        }
    }

    pub(crate) fn next_seq(&mut self) -> u64 {
        self.seq = self.seq.saturating_add(1);
        self.seq
    }

    #[must_use]
    pub(crate) fn handle_for_key(&self, key: &ResidentSurfaceKey) -> Option<ImageHandle> {
        self.key_to_handle.get(key).copied()
    }

    /// The surface of `key`, which was at `last_seen` some time ago.
    pub(crate) fn find(
        &self,
        key: &ResidentSurfaceKey,
        last_seen: Option<ImageHandle>,
    ) -> Option<ImageHandle> {
        last_seen
            .filter(|&handle| {
                self.slots
                    .get(handle)
                    .is_ok_and(|entry| !entry.is_partial() && entry.key == *key)
            })
            .or_else(|| self.handle_for_key(key))
    }

    /// O(1) lookup by `(last_seen, image_id)` when `image_id` came from a whole, key-matched
    /// snapshot (`SurfaceMirror::get(key)`), avoiding `ResidentSurfaceKey` hashing and
    /// `phys_ranges` slice comparisons even when `last_seen` is `None` (optimistic surfaces).
    #[inline(always)]
    #[expect(
        clippy::inline_always,
        reason = "hottest vk-worker lookup; inline fast slot/cache hit while keeping HashMap fallback cold"
    )]
    pub(crate) fn find_with_id(
        &self,
        key: &ResidentSurfaceKey,
        last_seen: Option<ImageHandle>,
        image_id: Option<u64>,
    ) -> Option<ImageHandle> {
        if let Some(id) = image_id {
            if let Some(h) = last_seen
                && self
                    .slots
                    .get(h)
                    .is_ok_and(|e| !e.is_partial() && e.image_id == id)
            {
                return Some(h);
            }
            let cache_slot = &self.id_cache[(id as usize) & SURFACE_ID_CACHE_MASK];
            if let Some((cached_id, h)) = cache_slot.get()
                && cached_id == id
                && self
                    .slots
                    .get(h)
                    .is_ok_and(|e| !e.is_partial() && e.image_id == id)
            {
                return Some(h);
            }
        }
        self.find_with_id_slow(key, last_seen, image_id)
    }

    #[cold]
    #[inline(never)]
    fn find_with_id_slow(
        &self,
        key: &ResidentSurfaceKey,
        last_seen: Option<ImageHandle>,
        image_id: Option<u64>,
    ) -> Option<ImageHandle> {
        if let Some(id) = image_id
            && let Some(&h) = self.by_image.get(&id)
            && self
                .slots
                .get(h)
                .is_ok_and(|e| !e.is_partial() && e.image_id == id)
        {
            self.id_cache[(id as usize) & SURFACE_ID_CACHE_MASK].set(Some((id, h)));
            return Some(h);
        }
        self.find(key, last_seen)
    }

    #[must_use]
    pub(crate) fn get_by_handle(&self, handle: ImageHandle) -> Option<&ResidentSurfaceEntry> {
        self.slots.get(handle).ok()
    }

    pub(crate) fn get_mut_by_handle(
        &mut self,
        handle: ImageHandle,
    ) -> Option<&mut ResidentSurfaceEntry> {
        self.slots.get_mut(handle).ok()
    }

    pub(crate) fn touch_handle(&mut self, handle: ImageHandle) {
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        if let Ok(entry) = self.slots.get_mut(handle) {
            let old_seq = entry.last_used_seq;
            entry.last_used_seq = seq;
            if !entry.content.dirty_on_gpu {
                self.clean_lru.remove(&(old_seq, handle));
                self.clean_lru.insert((seq, handle));
            }
        }
    }

    /// Touches `handle` and syncs `packing_meta` in a single `SlotMap` lookup, skipping `clean_lru`
    /// maintenance for dirty targets (the common case in draw hot paths).
    #[inline]
    pub(crate) fn touch_and_sync_packing_meta(
        &mut self,
        handle: ImageHandle,
        packing_meta: &ResidentSurfacePackingMeta,
    ) -> bool {
        let Ok(entry) = self.slots.get_mut(handle) else {
            return false;
        };
        if entry.packing_meta != *packing_meta {
            entry.packing_meta = packing_meta.clone();
        }
        self.seq = self.seq.saturating_add(1);
        let seq = self.seq;
        let old_seq = entry.last_used_seq;
        entry.last_used_seq = seq;
        if !entry.content.dirty_on_gpu {
            self.clean_lru.remove(&(old_seq, handle));
            self.clean_lru.insert((seq, handle));
        }
        true
    }

    #[must_use]
    pub(crate) fn get(&self, key: &ResidentSurfaceKey) -> Option<&ResidentSurfaceEntry> {
        let &handle = self.key_to_handle.get(key)?;
        self.slots.get(handle).ok()
    }

    pub(crate) fn get_mut(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Option<&mut ResidentSurfaceEntry> {
        let &handle = self.key_to_handle.get(key)?;
        self.slots.get_mut(handle).ok()
    }

    pub(crate) fn touch(&mut self, key: &ResidentSurfaceKey) {
        if let Some(&handle) = self.key_to_handle.get(key) {
            self.touch_handle(handle);
        }
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &ResidentSurfaceEntry> {
        self.by_image
            .values()
            .filter_map(|&h| self.slots.get(h).ok())
    }

    #[must_use]
    pub(crate) fn find_by_image_id(&self, image_id: u64) -> Option<&ResidentSurfaceEntry> {
        self.slots.get(*self.by_image.get(&image_id)?).ok()
    }

    pub(crate) fn find_by_image_id_mut(
        &mut self,
        image_id: u64,
    ) -> Option<&mut ResidentSurfaceEntry> {
        let handle = *self.by_image.get(&image_id)?;
        self.slots.get_mut(handle).ok()
    }

    /// Shrinks the physical byte ranges owned by `image_id` in place by intersecting with its
    /// current owned rows, detaches it from `key_to_handle` so it is never mistakenly reused as a
    /// whole surface, and advances `producer_gen` so any in-flight readback captured before the
    /// trim cannot land stale bytes over a newer owner.
    ///
    /// If the intersection is empty or the surface is no longer dirty on GPU (for example, `Data`
    /// already forgot or landed it before this message arrived), it transitions to clean with no
    /// page stamps and empty `owned_rows`, staying in `by_image` until retired.
    pub(crate) fn trim_owned_rows(&mut self, image_id: u64, new_owned: Arc<[(u64, u64)]>) -> bool {
        let Some(&handle) = self.by_image.get(&image_id) else {
            return false;
        };
        let Ok(entry) = self.slots.get_mut(handle) else {
            return false;
        };
        let old_owned = entry.owned_rows();
        let is_drawn = entry.content.dirty_on_gpu;
        let kept = if is_drawn {
            intersect_phys_ranges(&old_owned, &new_owned)
        } else {
            Vec::new()
        };
        if !entry.is_partial() && self.key_to_handle.get(&entry.key) == Some(&handle) {
            self.key_to_handle.remove(&entry.key);
        }
        if kept.is_empty() {
            self.on_memory.remove(handle, &old_owned);
            if is_drawn {
                entry.content.dirty_on_gpu = false;
                self.drawn.remove(handle, &old_owned);
                self.drawn_count = self.drawn_count.saturating_sub(1);
                self.drawn_revision = self.drawn_revision.wrapping_add(1);
                if self.drawn_leftovers.remove(&handle) {
                    self.leftovers_revision = self.leftovers_revision.wrapping_add(1);
                } else {
                    self.drawn_non_leftovers.remove(handle, &old_owned);
                }
                self.clean_lru.insert((entry.last_used_seq, handle));
            }
            entry.owned_rows = Some(Arc::from([]));
        } else {
            let owned = if kept.as_slice() == new_owned.as_ref() {
                new_owned
            } else {
                Arc::from(kept)
            };
            let cut = crate::surface_bytes::subtract_ranges(&old_owned, &owned);
            if !cut.is_empty() {
                self.on_memory.remove(handle, &cut);
                self.drawn.remove(handle, &cut);
            }
            self.drawn_revision = self.drawn_revision.wrapping_add(1);
            if self.drawn_leftovers.insert(handle) {
                self.drawn_non_leftovers.remove(handle, &old_owned);
            }
            self.leftovers_revision = self.leftovers_revision.wrapping_add(1);
            entry.owned_rows = Some(owned);
        }
        entry.page_stamps = Arc::from([]);
        entry.region_write_epoch = None;
        entry.content.producer_gen = entry.content.producer_gen.saturating_add(1);
        self.written.note_bounds(entry.phys_bounds);
        self.mark_topology_changed();
        self.mark_snapshot_changed();
        true
    }

    fn remove(&mut self, handle: ImageHandle) -> Option<ResidentSurfaceEntry> {
        let entry = self.slots.remove(handle).ok()?;
        let rows = entry.owned_rows();
        if self.key_to_handle.get(&entry.key) == Some(&handle) {
            self.key_to_handle.remove(&entry.key);
        }
        self.by_image.remove(&entry.image_id);
        let cache_slot = &self.id_cache[(entry.image_id as usize) & SURFACE_ID_CACHE_MASK];
        if cache_slot.get().is_some_and(|(cid, _)| cid == entry.image_id) {
            cache_slot.set(None);
        }
        self.on_memory.remove(handle, &rows);
        if entry.content.dirty_on_gpu {
            self.drawn.remove(handle, &rows);
            self.drawn_count = self.drawn_count.saturating_sub(1);
            self.drawn_revision = self.drawn_revision.wrapping_add(1);
            if entry.is_forgettable() && self.drawn_leftovers.remove(&handle) {
                self.leftovers_revision = self.leftovers_revision.wrapping_add(1);
            } else {
                self.drawn_non_leftovers.remove(handle, &rows);
            }
        } else {
            self.clean_lru.remove(&(entry.last_used_seq, handle));
        }
        self.written.note_bounds(entry.phys_bounds);
        self.total_bytes = self.total_bytes.saturating_sub(entry.footprint_bytes);
        self.mark_topology_changed();
        self.mark_snapshot_changed();
        Some(entry)
    }

    /// Takes those of `there` out that are not of `key` and that `which` says so of.
    fn remove_others(
        &mut self,
        key: &ResidentSurfaceKey,
        there: Vec<ImageHandle>,
        which: impl Fn(&ResidentSurfaceEntry) -> bool,
    ) -> Vec<ResidentSurfaceEntry> {
        let mut removed = Vec::new();
        for handle in there {
            if self
                .get_by_handle(handle)
                .is_some_and(|entry| (entry.is_partial() || entry.key != *key) && which(entry))
            {
                removed.extend(self.remove(handle));
            }
        }
        removed
    }

    /// Returns all keys whose physical ranges overlap `phys_ranges`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn find_overlapping_phys_ranges(
        &self,
        phys_ranges: &[(u64, u64)],
    ) -> Vec<ResidentSurfaceKey> {
        self.key_to_handle
            .keys()
            .filter(|k| ranges_overlap(&k.phys_ranges, phys_ranges))
            .cloned()
            .collect()
    }

    /// Finds the most recently used live single-sample Color RT matching `(phys_ranges, width, height)`
    /// suitable for zero-copy VRAM-to-swapchain presentation.
    ///
    /// Matches exact normalized physical ranges first, then tolerates trailing alignment padding
    /// differences between VI `tiled_size` and Maxwell block-linear RT footprint while rejecting
    /// depth/stencil, MSAA, uninitialized, and integer-format surfaces.
    ///
    /// Without one of that size, the smallest larger surface whose first rows the frame is: games
    /// draw on surfaces rounded up to whole blocks. The caller crops it.
    #[must_use]
    pub(crate) fn find_presentable_color_key(
        &self,
        phys_ranges: &[(u64, u64)],
        width: u32,
        height: u32,
    ) -> Option<ResidentSurfaceKey> {
        if phys_ranges.is_empty() || width == 0 || height == 0 {
            return None;
        }
        let presentable = |entry: &ResidentSurfaceEntry| -> bool {
            let key = &entry.key;
            !entry.is_partial()
                && !key.is_depth_stencil
                && key.array_layers == 1
                && key.sample_count == Maxwell3dSampleCount::S1
                && is_presentable_color_vk_format(key.canonical_format)
                && entry.current_layout != vk::ImageLayout::UNDEFINED
        };
        let eligible = |entry: &ResidentSurfaceEntry| -> bool {
            entry.key.width == width && entry.key.height == height && presentable(entry)
        };
        if let Some(entry) = self
            .values()
            .filter(|e| eligible(e) && e.key.phys_ranges.as_ref() == phys_ranges)
            .max_by_key(|e| e.last_used_seq)
        {
            return Some(entry.key.clone());
        }
        if let Some(entry) = self
            .values()
            .filter(|e| eligible(e) && ranges_cover(phys_ranges, &e.key.phys_ranges))
            .max_by_key(|e| e.last_used_seq)
        {
            return Some(entry.key.clone());
        }
        let query_first_start = phys_ranges.first().map(|&(s, _)| s);
        let starts_with_frame = |e: &ResidentSurfaceEntry| {
            e.key.phys_ranges.first().map(|&(s, _)| s) == query_first_start
                && ranges_cover(&e.key.phys_ranges, phys_ranges)
        };
        if let Some(entry) = self
            .values()
            .filter(|e| eligible(e) && starts_with_frame(e))
            .max_by_key(|e| e.last_used_seq)
        {
            return Some(entry.key.clone());
        }
        self.values()
            .filter(|e| {
                e.key.width == width
                    && e.key.height > height
                    && presentable(e)
                    && starts_with_frame(e)
            })
            .min_by_key(|e| (e.key.height, Reverse(e.last_used_seq)))
            .map(|e| e.key.clone())
    }

    /// Returns keys of all dirty surfaces, optionally filtered to those overlapping `phys_ranges`.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn find_dirty_keys(
        &self,
        phys_ranges: Option<&[(u64, u64)]>,
    ) -> Vec<ResidentSurfaceKey> {
        match phys_ranges {
            Some(ranges) => (self.drawn.on(ranges).into_iter())
                .filter_map(|handle| Some(self.get_by_handle(handle)?.key.clone()))
                .collect(),
            None => (self.values())
                .filter(|entry| entry.content.dirty_on_gpu)
                .map(|entry| entry.key.clone())
                .collect(),
        }
    }

    /// Returns `image_id`s of all dirty surfaces (including detached partial surfaces), optionally
    /// filtered to those whose owned physical ranges overlap `phys_ranges`.
    #[must_use]
    pub(crate) fn find_dirty_image_ids(&self, phys_ranges: Option<&[(u64, u64)]>) -> Vec<u64> {
        match phys_ranges {
            Some(ranges) => (self.drawn.on(ranges).into_iter())
                .filter_map(|handle| Some(self.get_by_handle(handle)?.image_id))
                .collect(),
            None => (self.values())
                .filter(|entry| entry.content.dirty_on_gpu)
                .map(|entry| entry.image_id)
                .collect(),
        }
    }

    /// Evicts clean LRU entries until `incoming_bytes` and one new entry fit within budget,
    /// returning evicted entries so the caller can tear down their Vulkan handles.
    /// Drawn entries and `protected_handles` are never evicted (`[D1]`, `[D3]`).
    pub(crate) fn evict_for_handles(
        &mut self,
        incoming_bytes: usize,
        protected_handles: &[ImageHandle],
    ) -> Vec<ResidentSurfaceEntry> {
        if self.clean_lru.is_empty() {
            return Vec::new();
        }
        let mut evicted = Vec::new();
        while (self.by_image.len() >= self.max_entries
            || self.total_bytes.saturating_add(incoming_bytes) > self.max_bytes)
            && let Some(&(_, evict_handle)) = self
                .clean_lru
                .iter()
                .find(|&&(_, h)| !protected_handles.contains(&h) && !self.held.is_held(h))
        {
            let Some(removed) = self.remove(evict_handle) else {
                break;
            };
            evicted.push(removed);
        }
        evicted
    }

    /// Evicts clean LRU entries protecting the given keys.
    #[cfg(test)]
    pub(crate) fn evict_for(
        &mut self,
        incoming_bytes: usize,
        protected_keys: &[ResidentSurfaceKey],
    ) -> Vec<ResidentSurfaceEntry> {
        let protected_handles: Vec<ImageHandle> = protected_keys
            .iter()
            .filter_map(|k| self.key_to_handle.get(k).copied())
            .collect();
        self.evict_for_handles(incoming_bytes, &protected_handles)
    }

    /// Removes and returns any clean entries overlapping `key.phys_ranges` with a different key (`[B3]`).
    pub(crate) fn remove_clean_overlapping(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Vec<ResidentSurfaceEntry> {
        let there = self.on_memory.on(&key.rows());
        self.remove_others(key, there, |entry| !entry.content.dirty_on_gpu)
    }

    /// Removes and returns any dirty entries whose owned physical ranges are fully covered by
    /// `key.rows()` with a different key (or a detached partial surface). Safe only when the
    /// upcoming GPU operation unconditionally overwrites 100% of `key` (full-surface clear or
    /// full-surface blit dst).
    pub(crate) fn remove_covered_dirty_overlapping(
        &mut self,
        key: &ResidentSurfaceKey,
    ) -> Vec<ResidentSurfaceEntry> {
        let rows = key.rows();
        let there = self.drawn.on(&rows);
        self.remove_others(key, there, |entry| ranges_cover(&rows, &entry.owned_rows()))
    }

    /// Takes a surface out by `image_id` whether guest memory has its bytes or not (works for
    /// both whole and detached partial surfaces).
    pub(crate) fn take_out_by_image_id(&mut self, image_id: u64) -> Option<ResidentSurfaceEntry> {
        let handle = *self.by_image.get(&image_id)?;
        self.remove(handle)
    }

    /// Evicts the specified clean entries by `image_id` (used for 75% high-watermark trim `[D1]`).
    pub(crate) fn evict_by_image_ids(&mut self, image_ids: &[u64]) -> Vec<ResidentSurfaceEntry> {
        let mut evicted = Vec::new();
        for &image_id in image_ids {
            if let Some(&handle) = self.by_image.get(&image_id)
                && self
                    .get_by_handle(handle)
                    .is_some_and(|entry| !entry.content.dirty_on_gpu)
            {
                evicted.extend(self.remove(handle));
            }
        }
        evicted
    }

    /// Evicts the specified clean entries by key (used for tests).
    #[cfg(test)]
    pub(crate) fn evict_by_keys(
        &mut self,
        keys: &[ResidentSurfaceKey],
    ) -> Vec<ResidentSurfaceEntry> {
        let mut evicted = Vec::new();
        for key in keys {
            if let Some(handle) = self.handle_for_key(key)
                && self
                    .get_by_handle(handle)
                    .is_some_and(|entry| !entry.content.dirty_on_gpu)
            {
                evicted.extend(self.remove(handle));
            }
        }
        evicted
    }

    /// Inserts `entry`, replacing any existing entry with the same key and evicting LRU entries if needed.
    /// Returns any replaced or evicted entries for Vulkan handle teardown.
    pub(crate) fn insert_or_replace_with_handles(
        &mut self,
        mut entry: ResidentSurfaceEntry,
        protected_handles: &[ImageHandle],
    ) -> (Option<ImageHandle>, Vec<ResidentSurfaceEntry>) {
        let mut retired = Vec::new();
        if let Some(prev) = self.handle_for_key(&entry.key) {
            retired.extend(self.remove(prev));
        }
        retired.extend(self.evict_for_handles(entry.footprint_bytes, protected_handles));
        let entry_seq = self.next_seq();
        entry.last_used_seq = entry_seq;
        let phys_bounds = crate::by_address::bounds_of(&entry.key.phys_ranges);
        entry.phys_bounds = phys_bounds;
        let key = entry.key.clone();
        let (image_id, footprint) = (entry.image_id, entry.footprint_bytes);
        let is_drawn = entry.content.dirty_on_gpu;
        let is_forgettable = entry.is_forgettable();
        let Ok(handle) = self.slots.insert(entry) else {
            return (None, retired);
        };
        if let Ok(slot) = self.slots.get_mut(handle) {
            slot.handle = Some(handle);
        }
        self.total_bytes = self.total_bytes.saturating_add(footprint);
        self.by_image.insert(image_id, handle);
        self.id_cache[(image_id as usize) & SURFACE_ID_CACHE_MASK].set(Some((image_id, handle)));
        let rows = key.rows();
        self.on_memory.add(handle, &rows);
        if is_drawn {
            self.drawn.add(handle, &rows);
            self.drawn_count = self.drawn_count.saturating_add(1);
            self.drawn_revision = self.drawn_revision.wrapping_add(1);
            if is_forgettable {
                if self.drawn_leftovers.insert(handle) {
                    self.leftovers_revision = self.leftovers_revision.wrapping_add(1);
                }
            } else {
                self.drawn_non_leftovers.add(handle, &rows);
            }
        } else {
            self.clean_lru.insert((entry_seq, handle));
        }
        self.written.note_bounds(phys_bounds);
        self.key_to_handle.insert(key, handle);
        self.mark_topology_changed();
        self.mark_snapshot_changed();
        (Some(handle), retired)
    }

    /// Inserts `entry` protecting the given keys (test/legacy wrapper).
    #[cfg(test)]
    pub(crate) fn insert_or_replace(
        &mut self,
        entry: ResidentSurfaceEntry,
        protected_keys: &[ResidentSurfaceKey],
    ) -> Vec<ResidentSurfaceEntry> {
        let protected_handles: Vec<ImageHandle> = protected_keys
            .iter()
            .filter_map(|k| self.key_to_handle.get(k).copied())
            .collect();
        self.insert_or_replace_with_handles(entry, &protected_handles)
            .1
    }

    /// Destroys all resident surface views, images, and memory allocations.
    pub(crate) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        let had_entries = !self.by_image.is_empty();
        let handles: Vec<ImageHandle> = self.by_image.drain().map(|(_, h)| h).collect();
        for slot in self.id_cache.iter() {
            slot.set(None);
        }
        for h in handles {
            if let Ok(entry) = self.slots.remove(h) {
                entry.destroy(ctx);
            }
        }
        self.key_to_handle.clear();
        self.on_memory.clear();
        let had_drawn = self.drawn_count > 0;
        let had_leftovers = !self.drawn_leftovers.is_empty();
        self.drawn.clear();
        self.drawn_non_leftovers.clear();
        self.drawn_count = 0;
        self.drawn_leftovers.clear();
        if had_drawn {
            self.drawn_revision = self.drawn_revision.wrapping_add(1);
        }
        if had_leftovers {
            self.leftovers_revision = self.leftovers_revision.wrapping_add(1);
        }
        self.clean_lru.clear();
        self.written.note_all();
        self.total_bytes = 0;
        if had_entries {
            self.mark_topology_changed();
            self.mark_snapshot_changed();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use viberden_gpu_core::GpuVAddrRange;
    use viberden_gpu_core::maxwell::Maxwell3dSurfaceLayout;
    use viberden_types::{ByteLen, GpuVAddr};

    pub(crate) fn dummy_key(
        phys_start: u64,
        len: u64,
        is_depth_stencil: bool,
    ) -> ResidentSurfaceKey {
        ResidentSurfaceKey {
            phys_ranges: Arc::from([(phys_start, len)]),
            width: 64,
            height: 64,
            depth: 1,
            is_3d: false,
            array_layers: 1,
            bpp_bytes: 4,
            layout: ResidentSurfaceLayout::Linear { pitch_bytes: 256 },
            sample_count: Maxwell3dSampleCount::S1,
            is_depth_stencil,
            canonical_format: if is_depth_stencil {
                vk::Format::D32_SFLOAT
            } else {
                vk::Format::R8G8B8A8_UNORM
            },
            zeta_guest_format: is_depth_stencil.then_some(0x0A),
        }
    }

    /// The texels of a surface are the only judge of where it is filled.
    #[test]
    fn a_surface_is_filled_where_its_texels_leave_no_byte_out() {
        use viberden_gpu_core::maxwell::{BlockLinearSurfaceDesc, block_linear_byte_offset};
        let (mut whole, mut partly) = (0, 0);
        for (width, height) in [(16, 8), (32, 40), (24, 32), (48, 17), (16, 64), (16, 3)] {
            for block_height_log2 in 0..=3 {
                let desc = BlockLinearSurfaceDesc {
                    width_bytes: width * 4,
                    height,
                    depth: 1,
                    block_height_log2,
                    block_depth_log2: 0,
                };
                let len = viberden_gpu_core::maxwell::block_linear_footprint_bytes(
                    width * 4,
                    height,
                    1,
                    block_height_log2,
                    0,
                )
                .unwrap()
                .get();
                let mut texels = BTreeSet::new();
                for (x, y) in (0..width * 4).flat_map(|x| (0..height).map(move |y| (x, y))) {
                    let offset = block_linear_byte_offset(desc, x, y, 0).unwrap();
                    texels.insert(u64::try_from(offset).unwrap());
                }
                // The second half of the surface is before the first one in memory.
                let half = len / 2;
                let key = ResidentSurfaceKey {
                    phys_ranges: Arc::from([(0x8_0000, half), (0x1_0000, len - half)]),
                    width,
                    height,
                    layout: ResidentSurfaceLayout::BlockLinear {
                        block_height_log2,
                        block_depth_log2: 0,
                    },
                    ..dummy_key(0, len, false)
                };
                let case = format!("{width}x{height}, blocks of {}", 8 << block_height_log2);
                let filled = key.filled();
                for &(start, len) in &filled {
                    for at in start..start + len {
                        let offset = if at >= 0x8_0000 {
                            at - 0x8_0000
                        } else {
                            at - 0x1_0000 + half
                        };
                        assert!(texels.contains(&offset), "{case}: no texel at {offset:#x}");
                    }
                }
                let bytes: u64 = filled.iter().map(|&(_, len)| len).sum();
                if texels.len() as u64 == len {
                    assert_eq!(bytes, len, "{case}");
                    whole += 1;
                }
                partly += u32::from(bytes > 0 && bytes < len);
            }
        }
        assert!(whole > 3 && partly > 1, "{whole} {partly}");
    }

    #[test]
    fn a_surface_with_gaps_or_unused_bits_is_not_filled() {
        let filled = |change: &dyn Fn(&mut ResidentSurfaceKey), is_depth: bool| {
            let mut key = dummy_key(0x1000, 0x4000, is_depth);
            change(&mut key);
            key.filled()
        };
        let all = [(0x1000, 0x4000)];
        assert_eq!(filled(&|_| {}, false), all);
        assert_eq!(filled(&|_| {}, true), all);
        assert_eq!(filled(&|key| key.zeta_guest_format = Some(0x14), true), all);
        for unused_bits in [0x15, 0x18, 0x19] {
            let key = |key: &mut ResidentSurfaceKey| key.zeta_guest_format = Some(unused_bits);
            assert_eq!(filled(&key, true), [], "{unused_bits:#x}");
        }
        let wide = ResidentSurfaceLayout::Linear { pitch_bytes: 512 };
        assert_eq!(filled(&|key| key.layout = wide, false), []);
        let deep = ResidentSurfaceLayout::BlockLinear {
            block_height_log2: 0,
            block_depth_log2: 1,
        };
        assert_eq!(filled(&|key| key.layout = deep, false), []);
        assert_eq!(filled(&|key| key.array_layers = 2, false), []);
        assert_eq!(filled(&|key| key.depth = 2, false), []);
        assert_eq!(filled(&|key| key.is_3d = true, false), []);
        assert_eq!(
            filled(&|key| key.sample_count = Maxwell3dSampleCount::S4, false),
            []
        );
    }

    fn dummy_entry(
        phys_start: u64,
        len: u64,
        footprint_bytes: usize,
        dirty_on_gpu: bool,
        image_id: u64,
        is_depth_stencil: bool,
    ) -> ResidentSurfaceEntry {
        ResidentSurfaceEntry {
            handle: None,
            key: dummy_key(phys_start, len, is_depth_stencil),
            phys_bounds: (u64::MAX, 0),
            owned_rows: None,
            image: vk::Image::null(),
            memory: None,
            base_format: if is_depth_stencil {
                vk::Format::D32_SFLOAT
            } else {
                vk::Format::R8G8B8A8_UNORM
            },
            supports_storage: !is_depth_stencil,
            current_layout: vk::ImageLayout::UNDEFINED,
            last_view: None,
            views: FxHashMap::default(),
            content: SurfaceContent {
                dirty_on_gpu,
                producer_gen: 1,
            },
            image_id,
            region_write_epoch: None,
            page_stamps: Arc::from([]),
            packing_meta: ResidentSurfacePackingMeta::Color {
                rt: Maxwell3dRenderTarget {
                    layer_stride: 0,
                    is_volume: false,
                    slot: 0,
                    address: GpuVAddr::new(0x1000_0000),
                    width: 256,
                    height: 64,
                    depth: 1,
                    format: 0xD5,
                    layout: Maxwell3dSurfaceLayout::Linear,
                    range: GpuVAddrRange::new(GpuVAddr::new(0x1000_0000), ByteLen::new(256 * 64))
                        .unwrap(),
                },
                effective_format: MaxwellRtFormat::A8B8G8R8Unorm,
            },
            footprint_bytes,
            last_used_seq: 0,
            origin: SurfaceOrigin::Unknown,
            deferred_leftover: false,
        }
    }

    #[test]
    fn normalize_and_overlap_phys_ranges() {
        let mut ranges = vec![
            (0x3000, 0x1000),
            (0x1000, 0x1000),
            (0x2000, 0x1000),
            (0x9000, 0),
        ];
        normalize_phys_ranges(&mut ranges);
        assert_eq!(ranges, vec![(0x1000, 0x3000)]);
        assert!(ranges_overlap(&ranges, &[(0x3800, 0x100)]));
        assert!(!ranges_overlap(&ranges, &[(0x4000, 0x1000)]));
        assert!(!ranges_overlap(&ranges, &[(0x1000, 0)]));
    }

    #[test]
    fn lru_eviction_prefers_clean_and_respects_budget() {
        let mut table = ResidentSurfaceTable::with_limits(1024, 3);
        let r0 = table.insert_or_replace(dummy_entry(0x1000, 256, 400, true, 1, false), &[]);
        assert!(r0.is_empty());
        let r1 = table.insert_or_replace(dummy_entry(0x2000, 256, 400, false, 2, false), &[]);
        assert!(r1.is_empty());
        // Adding 400 bytes exceeds 1024 -> should evict clean entry (image_id=2) over dirty (image_id=1).
        let r2 = table.insert_or_replace(dummy_entry(0x3000, 256, 400, false, 3, true), &[]);
        assert_eq!(r2.len(), 1);
        assert_eq!(r2[0].image_id, 2);
        assert_eq!(table.len(), 2);
        assert_eq!(table.total_bytes(), 800);
        assert_eq!(table.dirty_count(), 1);

        let overlap = table.find_overlapping_phys_ranges(&[(0x3080, 64)]);
        assert_eq!(overlap.len(), 1);
        assert!(overlap[0].is_depth_stencil);

        let dirty = table.find_dirty_keys(None);
        assert_eq!(dirty.len(), 1);
        assert_eq!(dirty[0].phys_ranges.as_ref(), &[(0x1000, 256)]);
    }

    #[test]
    fn evict_for_never_evicts_dirty_entries() {
        let mut table = ResidentSurfaceTable::with_limits(512, 2);
        let r0 = table.insert_or_replace(dummy_entry(0x1000, 256, 300, true, 1, false), &[]);
        assert!(r0.is_empty());
        let r1 = table.insert_or_replace(dummy_entry(0x2000, 256, 300, true, 2, false), &[]);
        assert!(
            r1.is_empty(),
            "dirty entries must never be evicted by evict_for without landing"
        );
        assert_eq!(table.len(), 2);
        assert_eq!(table.dirty_count(), 2);
    }

    #[test]
    fn evict_for_protects_active_draw_keys_and_canonical_format_distinguishes() {
        let mut table = ResidentSurfaceTable::with_limits(600, 2);
        let e1 = dummy_entry(0x1000, 256, 300, false, 1, false);
        let protected = e1.key.clone();
        assert!(table.insert_or_replace(e1, &[]).is_empty());
        let e2 = dummy_entry(0x2000, 256, 300, false, 2, false);
        assert!(table.insert_or_replace(e2, &[]).is_empty());

        // Protected oldest key (0x1000) must be skipped; e2 (0x2000) is evicted instead.
        let evicted = table.evict_for(300, std::slice::from_ref(&protected));
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].image_id, 2);
        assert!(table.get(&protected).is_some());

        // Incompatible canonical format at the same phys range creates a distinct key and is
        // removed cleanly by `remove_clean_overlapping`.
        let mut alt_key = protected;
        alt_key.canonical_format = vk::Format::A2B10G10R10_UNORM_PACK32;
        let removed = table.remove_clean_overlapping(&alt_key);
        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0].image_id, 1);
        assert_eq!(table.len(), 0);
    }

    #[test]
    fn table_helpers_and_canonical_format_cover_mutations() {
        assert_eq!(RESIDENT_SURFACE_MAX_BYTES, 1024 * 1024 * 1024);
        assert_eq!(
            canonical_resident_color_format(vk::Format::R8G8B8A8_SRGB),
            vk::Format::R8G8B8A8_UNORM
        );
        assert_eq!(
            canonical_resident_color_format(vk::Format::B8G8R8A8_SRGB),
            vk::Format::B8G8R8A8_UNORM
        );
        assert_eq!(
            canonical_resident_color_format(vk::Format::A2B10G10R10_UNORM_PACK32),
            vk::Format::A2B10G10R10_UNORM_PACK32
        );
        // Adjacent non-overlapping intervals ([0x1000..0x2000) and [0x2000..0x3000)) must not overlap.
        assert!(!ranges_overlap(&[(0x1000, 0x1000)], &[(0x2000, 0x1000)]));

        let mut table = ResidentSurfaceTable::default();
        assert_eq!(table.allocate_image_id(), 1);
        assert_eq!(table.allocate_image_id(), 2);
        assert_eq!(table.next_seq(), 1);

        let clean = dummy_entry(0x1000, 256, 400, false, 10, false);
        let clean_key = clean.key.clone();
        let dirty = dummy_entry(0x2000, 256, 400, true, 20, false);
        let dirty_key = dirty.key.clone();
        assert!(table.insert_or_replace(clean, &[]).is_empty());
        assert!(table.insert_or_replace(dirty, &[]).is_empty());
        assert_eq!(table.values().count(), 2);

        assert_eq!(table.find_by_image_id(10).map(|e| e.image_id), Some(10));
        assert!(table.find_by_image_id(99).is_none());
        let prev_seq = table.get(&clean_key).unwrap().last_used_seq;
        table.touch(&clean_key);
        assert!(table.get(&clean_key).unwrap().last_used_seq > prev_seq);

        // `remove_clean_overlapping` must ignore exact-same key and dirty entries.
        assert!(table.remove_clean_overlapping(&clean_key).is_empty());
        let mut dirty_alt = dirty_key.clone();
        dirty_alt.canonical_format = vk::Format::A2B10G10R10_UNORM_PACK32;
        assert!(table.remove_clean_overlapping(&dirty_alt).is_empty());

        // `evict_by_keys` evicts clean keys and refuses dirty keys.
        let evicted = table.evict_by_keys(&[clean_key, dirty_key]);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].image_id, 10);
        assert_eq!(table.len(), 1);
    }

    /// Puts a surface of `ranges` that no other has the key of into `table`.
    fn put(
        table: &mut ResidentSurfaceTable,
        image_id: u64,
        ranges: &[(u64, u64)],
        drawn: bool,
    ) -> ImageHandle {
        let mut entry = dummy_entry(0, 1, 100, drawn, image_id, false);
        entry.key.phys_ranges = Arc::from(ranges);
        entry.key.width = u32::try_from(image_id).unwrap();
        let (handle, retired) = table.insert_or_replace_with_handles(entry, &[]);
        assert!(retired.is_empty());
        handle.unwrap()
    }

    /// The lookups and counts say what a search through all surfaces says.
    #[expect(
        clippy::arithmetic_side_effects,
        reason = "a handful of surfaces of 100 bytes"
    )]
    fn check_lookups(table: &ResidentSurfaceTable, images: &[u64]) {
        let mut there: Vec<u64> = table.values().map(|entry| entry.image_id).collect();
        there.sort_unstable();
        assert_eq!(there, images);
        for &image_id in images {
            let found = table.find_by_image_id(image_id).unwrap();
            assert_eq!(found.image_id, image_id);
        }
        let drawn = || table.values().filter(|entry| entry.content.is_drawn());
        assert_eq!(table.dirty_count(), drawn().count() as u64);
        assert_eq!(table.total_bytes(), images.len() * 100);
        let mut memory: Vec<(u64, u64)> = drawn()
            .flat_map(|entry| entry.key.phys_ranges.iter().copied())
            .collect();
        normalize_phys_ranges(&mut memory);
        assert_eq!(table.drawn_memory().collect::<Vec<_>>(), memory);
        for at in (0..0x100).step_by(8) {
            let mut wanted: Vec<u32> = drawn()
                .filter(|entry| ranges_overlap(&entry.key.phys_ranges, &[(at, 1)]))
                .map(|entry| entry.key.width)
                .collect();
            let keys = table.find_dirty_keys(Some(&[(at, 1)]));
            let mut found: Vec<u32> = keys.iter().map(|key| key.width).collect();
            wanted.sort_unstable();
            found.sort_unstable();
            assert_eq!(found, wanted, "{at:#x}");
        }
    }

    #[test]
    fn the_table_finds_surfaces_by_memory_and_by_image_through_every_change() {
        let mut table = ResidentSurfaceTable::with_limits(10_000, 64);
        let clean = put(&mut table, 1, &[(0x00, 0x20), (0x40, 0x10)], false);
        put(&mut table, 2, &[(0x10, 0x20)], true);
        put(&mut table, 3, &[(0x80, 0x20)], true);
        put(&mut table, 4, &[(0x88, 0x08)], false);
        put(&mut table, 5, &[(0x90, 0x08)], true);
        check_lookups(&table, &[1, 2, 3, 4, 5]);

        // The first draw makes the surface owe its bytes, and each one changes its content.
        let revision = table.snapshot_revision();
        assert_eq!(table.note_drawn(clean), Some((1, 2, true)));
        assert_ne!(table.snapshot_revision(), revision);
        let revision = table.snapshot_revision();
        assert_eq!(table.note_drawn(clean), Some((1, 3, false)));
        assert_eq!(table.snapshot_revision(), revision);
        check_lookups(&table, &[1, 2, 3, 4, 5]);

        // An older content in guest memory is not enough.
        let stamps: Arc<[_]> = Arc::from([(PageIndex::new(1), ContentEpoch::new(1))]);
        let mut land = |image, content| {
            let outcome = table.mark_clean(image, content, Arc::clone(&stamps), Some(7));
            check_lookups(&table, &[1, 2, 3, 4, 5]);
            (outcome, table.snapshot_revision())
        };
        assert_eq!(land(1, 2), (MarkCleanOutcome::StillDirtyMismatch, revision));
        let (outcome, cleaned) = land(1, 3);
        assert_eq!(outcome, MarkCleanOutcome::Cleaned);
        assert_ne!(cleaned, revision);
        assert_eq!(land(1, 3), (MarkCleanOutcome::Cleaned, cleaned));
        assert_eq!(land(9, 1), (MarkCleanOutcome::NotFound, cleaned));
        let entry = table.get_by_handle(clean).unwrap();
        assert_eq!(
            (entry.region_write_epoch, entry.page_stamps.len()),
            (Some(7), 1)
        );

        // The next upload is another content, which nothing proves yet.
        let (packing, before) = (entry.packing_meta.clone(), entry.last_used_seq);
        table.use_again(clean, packing.clone(), false);
        assert_eq!(table.snapshot_revision(), cleaned);
        assert!(table.get_by_handle(clean).unwrap().last_used_seq > before);
        table.use_again(clean, packing, true);
        let entry = table.get_by_handle(clean).unwrap();
        assert_eq!(
            (entry.region_write_epoch, entry.page_stamps.len()),
            (None, 0)
        );
        assert_eq!(entry.content.producer_gen(), 4);
        assert_ne!(table.snapshot_revision(), cleaned);

        // One that is drawn over: the clean ones go, and of the others those that it covers.
        let mut over = dummy_key(0x80, 0x18, false);
        let gone = |removed: Vec<ResidentSurfaceEntry>| -> Vec<u64> {
            removed.iter().map(|entry| entry.image_id).collect()
        };
        assert_eq!(gone(table.remove_clean_overlapping(&over)), [4]);
        check_lookups(&table, &[1, 2, 3, 5]);
        assert_eq!(gone(table.remove_covered_dirty_overlapping(&over)), [5]);
        check_lookups(&table, &[1, 2, 3]);
        over.phys_ranges = Arc::from([(0x10, 0x20)]);
        let revisions = (table.snapshot_revision(), table.topology_revision());
        assert_eq!(gone(table.remove_covered_dirty_overlapping(&over)), [2]);
        assert_ne!(table.snapshot_revision(), revisions.0);
        assert_ne!(table.topology_revision(), revisions.1);
        assert_eq!(table.take_out_by_image_id(3).unwrap().image_id, 3);
        assert!(table.take_out_by_image_id(3).is_none());
        check_lookups(&table, &[1]);
    }

    #[test]
    fn the_table_tells_where_the_content_changed() {
        let mut table = ResidentSurfaceTable::with_limits(10_000, 64);
        let [one, _, three] = [1, 2, 3].map(|id| put(&mut table, id, &[(id * 0x100, 0x10)], false));
        let mut check = |what: &str, touched: [bool; 3], change: &dyn Fn(&mut _)| {
            let before = table.written().now();
            change(&mut table);
            let told =
                [0x100, 0x200, 0x300].map(|at| table.written().any_since(before, (at, at + 1)));
            assert_eq!(told, touched, "{what}");
        };
        let packing = dummy_entry(0, 1, 1, false, 1, false).packing_meta;
        check("nothing", [false; 3], &|_| {});
        check("drawn", [true, false, false], &|table| {
            table.note_drawn(one);
        });
        check("drawn again", [true, false, false], &|table| {
            table.note_drawn(one);
        });
        check("used", [false; 3], &|table| {
            table.use_again(three, packing.clone(), false);
        });
        check("uploaded", [false, false, true], &|table| {
            table.use_again(three, packing.clone(), true);
        });
        check("landed", [false; 3], &|table| {
            let outcome = table.mark_clean(1, 3, Arc::from([]), None);
            assert_eq!(outcome, MarkCleanOutcome::Cleaned);
        });
        check("gone", [false, true, false], &|table| {
            assert_eq!(
                table
                    .remove_clean_overlapping(&dummy_key(0x200, 1, false))
                    .len(),
                1
            );
        });
        check("new", [false, true, false], &|table| {
            put(table, 4, &[(0x200, 0x10)], true);
        });
    }

    #[test]
    fn resident_zeta_z24s8_vs_s8z24_distinct_keys() {
        let mut z24s8 = dummy_key(0x5000, 0x1000, true);
        z24s8.canonical_format = vk::Format::D24_UNORM_S8_UINT;
        z24s8.zeta_guest_format = Some(0x11);
        let mut s8z24 = z24s8.clone();
        s8z24.zeta_guest_format = Some(0x14);
        assert_ne!(z24s8, s8z24);

        let mut table = ResidentSurfaceTable::default();
        let mut e1 = dummy_entry(0x5000, 0x1000, 0x1000, false, 1, true);
        e1.key = z24s8.clone();
        assert!(table.insert_or_replace(e1, &[]).is_empty());

        let mut e2 = dummy_entry(0x5000, 0x1000, 0x1000, false, 2, true);
        e2.key = s8z24.clone();
        assert!(table.insert_or_replace(e2, &[]).is_empty());

        assert!(table.get(&z24s8).is_some());
        assert!(table.get(&s8z24).is_some());
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn find_presentable_color_key_handles_exact_and_padded_ranges() {
        let mut table = ResidentSurfaceTable::default();

        // UNDEFINED layout must not be matched for direct presentation.
        let undef = dummy_entry(0x1000, 0x2000, 0x2000, true, 1, false);
        assert!(table.insert_or_replace(undef, &[]).is_empty());
        assert!(
            table
                .find_presentable_color_key(&[(0x1000, 0x2000)], 64, 64)
                .is_none()
        );

        // Live Color RT with initialized layout replaces `undef` at the same key and matches exact,
        // VI-padded superset, and GOB-padded subset.
        let mut live = dummy_entry(0x1000, 0x2000, 0x2000, true, 2, false);
        live.current_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        let live_key = live.key.clone();
        assert_eq!(table.insert_or_replace(live, &[]).len(), 1);

        assert_eq!(
            table.find_presentable_color_key(&[(0x1000, 0x2000)], 64, 64),
            Some(live_key.clone())
        );
        // VI allocation with trailing 4 KiB padding pages covers Maxwell RT footprint.
        assert_eq!(
            table.find_presentable_color_key(&[(0x1000, 0x3000)], 64, 64),
            Some(live_key.clone())
        );
        // Maxwell GOB-padded footprint covers slightly smaller VI unpadded byte count at same base.
        assert_eq!(
            table.find_presentable_color_key(&[(0x1000, 0x1800)], 64, 64),
            Some(live_key)
        );
        // The frame is the first rows of a surface rounded up to whole blocks.
        assert_eq!(
            table.find_presentable_color_key(&[(0x1000, 0x2000)], 64, 60),
            table.find_presentable_color_key(&[(0x1000, 0x2000)], 64, 64)
        );
        for (frame, width, height) in [
            ((0x1000, 0x2000), 60, 60),
            ((0x1000, 0x2000), 64, 65),
            ((0x1000, 0x2001), 64, 60),
            ((0x1800, 0x1800), 64, 60),
        ] {
            let found = table.find_presentable_color_key(&[frame], width, height);
            assert_eq!(found, None, "{frame:x?} {width}x{height}");
        }
        // Wrong base physical address or dimensions must miss cleanly.
        assert!(
            table
                .find_presentable_color_key(&[(0x1800, 0x800)], 64, 64)
                .is_none()
        );
        assert!(
            table
                .find_presentable_color_key(&[(0x1000, 0x2000)], 128, 64)
                .is_none()
        );

        // Depth/stencil and integer color formats must never be selected for presentation.
        let mut depth = dummy_entry(0x8000, 0x2000, 0x2000, true, 3, true);
        depth.current_layout = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        assert!(table.insert_or_replace(depth, &[]).is_empty());
        assert!(
            table
                .find_presentable_color_key(&[(0x8000, 0x2000)], 64, 64)
                .is_none()
        );

        let mut int_rt = dummy_entry(0xC000, 0x2000, 0x2000, true, 4, false);
        int_rt.key.canonical_format = vk::Format::R8G8B8A8_UINT;
        int_rt.current_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        assert!(table.insert_or_replace(int_rt, &[]).is_empty());
        assert!(
            table
                .find_presentable_color_key(&[(0xC000, 0x2000)], 64, 64)
                .is_none()
        );

        // Degenerate zero-dimension or empty-range entries must never be returned.
        let mut zero_w = dummy_entry(0x1_0000, 0x2000, 0x2000, true, 5, false);
        zero_w.key.width = 0;
        zero_w.current_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        assert!(table.insert_or_replace(zero_w, &[]).is_empty());
        assert!(
            table
                .find_presentable_color_key(&[(0x1_0000, 0x2000)], 0, 64)
                .is_none()
        );

        let mut zero_h = dummy_entry(0x1_4000, 0x2000, 0x2000, true, 6, false);
        zero_h.key.height = 0;
        zero_h.current_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        assert!(table.insert_or_replace(zero_h, &[]).is_empty());
        assert!(
            table
                .find_presentable_color_key(&[(0x1_4000, 0x2000)], 64, 0)
                .is_none()
        );

        let mut empty_phys = dummy_entry(0x1_8000, 0x2000, 0x2000, true, 7, false);
        empty_phys.key.phys_ranges = Arc::from([]);
        empty_phys.current_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
        assert!(table.insert_or_replace(empty_phys, &[]).is_empty());
        assert!(table.find_presentable_color_key(&[], 64, 64).is_none());
    }

    #[test]
    fn pieces_are_joined_in_the_order_of_the_surface() {
        let mut ranges = vec![
            (0x9000, 0x1000),
            (0xA000, 0x1000),
            (0x5000, 0),
            (0x1000, 0x1000),
            (0x2000, 0x800),
            (0x0800, 0x800),
        ];
        join_phys_ranges(&mut ranges);
        assert_eq!(
            ranges,
            [(0x9000, 0x2000), (0x1000, 0x1800), (0x0800, 0x800)]
        );
    }

    #[test]
    fn ranges_cover_enforces_exact_containment_and_nonzero_lengths() {
        assert!(ranges_cover(&[(0x1000, 0x2000)], &[(0x1000, 0x2000)]));
        assert!(ranges_cover(&[(0x1000, 0x3000)], &[(0x1000, 0x2000)]));
        assert!(ranges_cover(&[(0x1000, 0x3000)], &[(0x1800, 0x1000)]));
        // Inner extending beyond outer end must return false.
        assert!(!ranges_cover(&[(0x1000, 0x1000)], &[(0x1000, 0x2000)]));
        assert!(!ranges_cover(&[(0x1000, 0x1000)], &[(0x1800, 0x1000)]));
        // Two pieces that go on from one another cover what lies on both, in any order.
        assert!(ranges_cover(
            &[(0x2000, 0x1000), (0x1000, 0x1000)],
            &[(0x1800, 0x1000)]
        ));
        assert!(!ranges_cover(
            &[(0x2800, 0x1000), (0x1000, 0x1000)],
            &[(0x1800, 0x1800)]
        ));
        // Zero-length outer segment must never cover a non-empty inner segment, even at u64::MAX.
        assert!(!ranges_cover(&[(u64::MAX, 0)], &[(u64::MAX, 1)]));
        // Empty or all-zero-length inner ranges are never covered.
        assert!(!ranges_cover(&[(0x1000, 0x2000)], &[]));
        assert!(!ranges_cover(&[(0x1000, 0x2000)], &[(0x1000, 0)]));
    }

    #[test]
    fn snapshot_revision_tracks_membership_and_explicit_changes_only() {
        let mut table = ResidentSurfaceTable::with_limits(600, 3);
        assert_eq!(table.snapshot_revision(), 0);

        // No-op operations on an empty table must not bump snapshot_revision.
        let missing = dummy_key(0x9000, 256, false);
        assert!(table.evict_for(100, &[]).is_empty());
        assert!(
            table
                .evict_by_keys(std::slice::from_ref(&missing))
                .is_empty()
        );
        assert!(table.remove_clean_overlapping(&missing).is_empty());
        table.touch(&missing);
        assert_eq!(table.snapshot_revision(), 0);

        // Insert bumps revision.
        let e1 = dummy_entry(0x1000, 256, 300, false, 1, false);
        let k1 = e1.key.clone();
        assert!(table.insert_or_replace(e1, &[]).is_empty());
        let rev_after_ins1 = table.snapshot_revision();
        assert!(rev_after_ins1 > 0);

        // Touching an existing entry must NOT bump snapshot_revision.
        table.touch(&k1);
        assert_eq!(table.snapshot_revision(), rev_after_ins1);

        // Replacing same key bumps revision.
        let e1_rep = dummy_entry(0x1000, 256, 300, false, 2, false);
        assert_eq!(table.insert_or_replace(e1_rep, &[]).len(), 1);
        let rev_after_rep = table.snapshot_revision();
        assert!(rev_after_rep > rev_after_ins1);

        // Explicit metadata change bumps revision.
        table.mark_snapshot_changed();
        let rev_after_mark = table.snapshot_revision();
        assert_eq!(rev_after_mark, rev_after_rep.wrapping_add(1));

        // Insert dirty entry + no-op evictions against dirty/protected entries keep revision stable.
        let e2 = dummy_entry(0x2000, 256, 300, true, 3, false);
        let k2 = e2.key.clone();
        assert!(table.insert_or_replace(e2, &[]).is_empty());
        let rev_after_ins2 = table.snapshot_revision();
        assert!(rev_after_ins2 > rev_after_mark);
        assert!(table.evict_by_keys(std::slice::from_ref(&k2)).is_empty());
        assert!(table.evict_for(300, std::slice::from_ref(&k1)).is_empty());
        assert!(table.remove_clean_overlapping(&k1).is_empty());
        assert_eq!(table.snapshot_revision(), rev_after_ins2);

        // Real eviction via evict_for bumps revision.
        assert_eq!(table.evict_for(400, &[]).len(), 1);
        let rev_after_evict_for = table.snapshot_revision();
        assert!(rev_after_evict_for > rev_after_ins2);

        // Real removal via remove_clean_overlapping bumps revision.
        let e3 = dummy_entry(0x3000, 256, 200, false, 4, false);
        let k3 = e3.key.clone();
        assert!(table.insert_or_replace(e3, &[]).is_empty());
        let rev_after_ins3 = table.snapshot_revision();
        let mut k3_alt = k3;
        k3_alt.canonical_format = vk::Format::A2B10G10R10_UNORM_PACK32;
        assert_eq!(table.remove_clean_overlapping(&k3_alt).len(), 1);
        let rev_after_remove_overlap = table.snapshot_revision();
        assert!(rev_after_remove_overlap > rev_after_ins3);

        // Real eviction via evict_by_keys bumps revision.
        let e4 = dummy_entry(0x4000, 256, 200, false, 5, false);
        let k4 = e4.key.clone();
        assert!(table.insert_or_replace(e4, &[]).is_empty());
        let rev_after_ins4 = table.snapshot_revision();
        assert_eq!(table.evict_by_keys(&[k4]).len(), 1);
        assert!(table.snapshot_revision() > rev_after_ins4);
    }

    #[test]
    fn dirty_surface_pre_mark_survives_earlier_publish_and_retires_atomically() {
        let idx = DirtySurfaceIndex::default();
        assert_eq!(idx.count(), 0);
        assert!(!idx.overlaps(&[(0x20_0000, 0x1000)]));

        // GPUBack pre-marks a newly dirty range for in-flight async op seq=1.
        idx.pre_mark(1, Arc::from([(0x20_0000_u64, 0x4000_u64)]));
        assert!(idx.count() > 0);
        assert!(idx.overlaps(&[(0x20_1000, 0x1000)]));
        assert!(!idx.overlaps(&[(0x30_0000, 0x1000)]));

        // An earlier worker op publishing an empty table MUST NOT erase seq=1's pre-mark.
        idx.publish(None);
        assert!(idx.count() > 0);
        assert!(idx.overlaps(&[(0x20_1000, 0x1000)]));

        // Retiring seq=1 with the now-dirty table keeps the range dirty seamlessly.
        let mut table = ResidentSurfaceTable::with_limits(4096, 8);
        let dirty_entry = dummy_entry(0x20_0000, 0x4000, 0x4000, true, 1, false);
        let _ = table.insert_or_replace(dirty_entry, &[]);
        idx.publish_with_retire(Some(&table), Some(1));
        assert_eq!(idx.count(), 1);
        assert!(idx.overlaps(&[(0x20_1000, 0x1000)]));

        // Pre-marking seq=2 and retiring without table entry clears seq=2 cleanly.
        idx.pre_mark(2, Arc::from([(0x40_0000_u64, 0x2000_u64)]));
        assert!(idx.overlaps(&[(0x40_0000, 0x1000)]));
        idx.retire_pre_marks(2);
        assert!(!idx.overlaps(&[(0x40_0000, 0x1000)]));
        assert!(idx.overlaps(&[(0x20_1000, 0x1000)]));

        // An op that is given up before the worker gets it says nothing about the one before.
        idx.pre_mark(3, Arc::from([(0x50_0000_u64, 0x1000_u64)]));
        idx.pre_mark(4, Arc::from([(0x60_0000_u64, 0x1000_u64)]));
        idx.cancel_pre_mark(4);
        assert!(!idx.overlaps(&[(0x60_0000, 0x1000)]));
        assert!(idx.overlaps(&[(0x50_0000, 0x1000)]));
        idx.publish_with_retire(Some(&table), Some(3));
        assert!(!idx.overlaps(&[(0x50_0000, 0x1000)]));
    }

    #[test]
    fn resident_surface_key_equal_across_distinct_arcs_and_consistent_hash() {
        use std::hash::{BuildHasher, Hash};

        let k1 = dummy_entry(0x50_0000, 0x4000, 0x4000, false, 1, false).key;
        let mut k2 = k1.clone();
        k2.phys_ranges = Arc::from([(0x50_0000_u64, 0x4000_u64)]);
        assert!(!Arc::ptr_eq(&k1.phys_ranges, &k2.phys_ranges));
        assert_eq!(k1, k2);
        let bh = FxBuildHasher::default();
        assert_eq!(bh.hash_one(&k1), bh.hash_one(&k2));

        let mut k3 = k1.clone();
        k3.phys_ranges = Arc::from([(0x50_0000_u64, 0x2000_u64), (0x50_4000_u64, 0x2000_u64)]);
        let mut k4 = k3.clone();
        k4.phys_ranges = Arc::from([(0x50_0000_u64, 0x2000_u64), (0x50_4000_u64, 0x2000_u64)]);
        assert_ne!(k1, k3);
        assert_eq!(k3, k4);
        assert_eq!(bh.hash_one(&k3), bh.hash_one(&k4));

        // Ensure HashMap lookup hits across distinct Arc instances.
        let mut map: FxHashMap<ResidentSurfaceKey, u32> = FxHashMap::default();
        map.insert(k1, 42);
        map.insert(k3, 99);
        assert_eq!(map.get(&k2), Some(&42));
        assert_eq!(map.get(&k4), Some(&99));
        let mut diff_zeta = k2.clone();
        diff_zeta.zeta_guest_format = Some(0x14);
        assert_ne!(k2, diff_zeta);
        let mut h = FxHasher::default();
        diff_zeta.hash(&mut h);
        assert_ne!(h.finish(), bh.hash_one(&k2));
    }

    #[test]
    fn chunk_bloom_rejects_disjoint_tracks_cross_chunk_rebuilds_and_saturates() {
        let bloom = ChunkBloom::default();
        assert!(!bloom.may_overlap_range(0x10_0000, 0x1000));
        assert!(!bloom.may_overlap_range(0x10_0000, 0));

        // Single-block and multi-block (same word, 4 MiB RT) ranges.
        bloom.insert_range(0x01_0000_0000, 0x2000);
        bloom.insert_range(0x01_0020_0000, 0x0040_0000); // 4 MiB across 8x 512 KiB blocks
        assert!(bloom.may_overlap_range(0x01_0000_0000, 0x1000));
        assert!(bloom.may_overlap_range(0x01_0058_0000, 0x1000));
        assert!(!bloom.may_overlap_range(0x01_0080_0000, 0x1000));
        // Same-word multi-block query disjoint from set bits returns false.
        assert!(!bloom.may_overlap_range(0x01_0080_0000, 0x0020_0000));
        // Cross-word multi-block query overlapping a set bit returns true.
        assert!(bloom.may_overlap_range(0x01_0050_0000, 0x0100_0000));

        // Disjoint 16 MiB query stays exact.
        assert!(!bloom.may_overlap_range(0x01_0400_0000, 16 * 0x10_0000));

        // Rebuild clears stale blocks.
        bloom.rebuild_from_ranges([(0x01_0080_0000_u64, 0x0008_0000_u64)].into_iter());
        assert!(!bloom.may_overlap_range(0x01_0000_0000, 0x1000));
        assert!(bloom.may_overlap_range(0x01_0080_0000, 0x1000));

        // Range >= 2 GiB (4,096 x 512 KiB blocks) fills bitmap conservatively.
        bloom.insert_range(0x20_0000_0000, 4096 * 0x0008_0000);
        assert!(bloom.may_overlap_range(0x03_0000_0000, 0x1000));
        bloom.rebuild_from_ranges(std::iter::empty());
        assert!(!bloom.may_overlap_range(0x03_0000_0000, 0x1000));

        // Range wrapping around the 4,096-bit boundary (blocks 4090..=4102 -> 4090..=4095 and 0..=6).
        let mut words = [0_u64; ChunkBloom::WORDS];
        ChunkBloom::mark_range_words(&mut words, 4090_u64 << 19, 13_u64 << 19);
        assert_eq!(words[63], 0xFC00_0000_0000_0000);
        assert_eq!(words[0], 0x0000_0000_0000_007F);
        assert!(words[1..63].iter().all(|&w| w == 0));
    }

    #[test]
    fn dirty_surface_index_pre_mark_retains_covered_entry_and_skips_noop_generation() {
        let idx = DirtySurfaceIndex::default();
        idx.pre_mark(1, Arc::from([(0x10_0000_u64, 0x2000_u64)]));
        let gen1 = idx.generation();
        assert_eq!(idx.count(), 1);
        assert!(idx.overlaps(&[(0x10_0000, 0x1000)]));

        // Already-covered pre_mark keeps generation unchanged, yet MUST stay in pending_pre_marks.
        idx.pre_mark(2, Arc::from([(0x10_0000_u64, 0x1000_u64)]));
        assert_eq!(idx.generation(), gen1);
        assert_eq!(idx.count(), 2);

        // Retiring seq 1 leaves seq 2 active and covering [0x10_0000, 0x10_1000).
        idx.retire_pre_marks(1);
        assert!(idx.generation() > gen1);
        assert!(idx.overlaps(&[(0x10_0000, 0x1000)]));
        assert!(!idx.overlaps(&[(0x10_1000, 0x1000)]));

        // No-op publish with identical worker_ranges leaves generation unchanged.
        let gen2 = idx.generation();
        idx.publish_with_retire(None, None);
        assert_eq!(idx.generation(), gen2);
    }

    #[test]
    fn clean_lru_tracks_touch_dirty_clean_and_evicts_oldest_unprotected() {
        let mut table = ResidentSurfaceTable::with_limits(4096 * 3, 3);
        let k1 = dummy_key(0x10_0000, 4096, false);
        let k3 = dummy_key(0x30_0000, 4096, false);

        let (h1, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x10_0000, 4096, 4096, false, 1, false),
            &[],
        );
        let (h2, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x20_0000, 4096, 4096, false, 2, false),
            &[],
        );
        let (h3, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x30_0000, 4096, 4096, true, 3, false),
            &[],
        );
        let (h1, h2, h3) = (h1.unwrap(), h2.unwrap(), h3.unwrap());
        assert_eq!(table.clean_lru.len(), 2);

        // Touch h1 so h2 becomes the oldest clean entry.
        table.touch_handle(h1);
        assert_eq!(table.clean_lru.len(), 2);

        // Protecting h2 skips it and evicts h1 instead.
        let evicted = table.evict_for_handles(4096, &[h2]);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].key, k1);
        assert_eq!(table.clean_lru.len(), 1);

        // Marking h2 dirty removes it from clean_lru; eviction finds nothing to evict.
        let _ = table.note_drawn(h2);
        assert!(table.clean_lru.is_empty());
        assert!(table.evict_for_handles(4096, &[]).is_empty());

        // Marking h3 clean inserts it into clean_lru so k4 evicts h3.
        let id3 = table.get_by_handle(h3).unwrap().image_id;
        let gen3 = table.get_by_handle(h3).unwrap().content.producer_gen;
        assert_eq!(
            table.mark_clean(id3, gen3, Arc::from([]), None),
            MarkCleanOutcome::Cleaned
        );
        assert_eq!(table.clean_lru.len(), 1);
        let (_, retired) = table.insert_or_replace_with_handles(
            dummy_entry(0x40_0000, 4096 * 2, 4096 * 2, false, 4, false),
            &[],
        );
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].key, k3);
        assert_eq!(table.clean_lru.len(), 1);
    }

    #[test]
    fn find_ignores_stale_handle_after_trim_owned_rows() {
        let mut table = ResidentSurfaceTable::with_limits(4096 * 4, 8);
        let key = dummy_key(0x10_0000, 0x2000, false);
        let (handle, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x10_0000, 0x2000, 0x2000, true, 7, false),
            &[],
        );
        let handle = handle.unwrap();
        assert_eq!(table.find(&key, Some(handle)), Some(handle));

        assert!(table.trim_owned_rows(7, Arc::from([(0x10_1000, 0x1000)])));
        assert_eq!(table.handle_for_key(&key), None);
        assert_eq!(table.find(&key, Some(handle)), None);
        assert_eq!(table.find_by_image_id(7).unwrap().image_id, 7);
    }

    #[test]
    fn partial_surface_table_helpers_and_guards() {
        let mut table = ResidentSurfaceTable::with_limits(4096 * 16, 16);
        let k1 = dummy_key(0x10_0000, 0x2000, false);
        let k2 = dummy_key(0x20_0000, 0x1000, false);

        let (h1, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x10_0000, 0x2000, 0x2000, true, 10, false),
            &[],
        );
        let h1 = h1.unwrap();
        // `find` rejects a live whole handle whose key does not match the queried key.
        assert_eq!(table.find(&k2, Some(h1)), None);
        assert_eq!(table.find_by_image_id_mut(10).unwrap().image_id, 10);

        // Trim img 10 in place, then insert a fresh whole img 11 with the exact same key `k1`.
        assert!(table.trim_owned_rows(10, Arc::from([(0x10_1000, 0x1000)])));
        let (h11, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x10_0000, 0x2000, 0x2000, true, 11, false),
            &[],
        );
        let h11 = h11.unwrap();
        let (_, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x20_0000, 0x1000, 0x1000, false, 12, false),
            &[],
        );

        // `find_dirty_image_ids` returns both whole and partial dirty surfaces, never clean ones.
        let mut all_dirty = table.find_dirty_image_ids(None);
        all_dirty.sort_unstable();
        assert_eq!(all_dirty, [10, 11]);
        let mut partial_hit = table.find_dirty_image_ids(Some(&[(0x10_1000, 0x1000)]));
        partial_hit.sort_unstable();
        assert_eq!(partial_hit, [10, 11]);
        assert_eq!(table.find_dirty_image_ids(Some(&[(0x20_0000, 0x1000)])), []);

        // Removing detached partial img 10 must NOT disturb `key_to_handle` for whole img 11.
        assert_eq!(table.take_out_by_image_id(10).unwrap().image_id, 10);
        assert_eq!(table.handle_for_key(&k1), Some(h11));

        // `evict_by_image_ids` evicts only clean entries and preserves dirty ones.
        let evicted = table.evict_by_image_ids(&[11, 12]);
        assert_eq!(evicted.len(), 1);
        assert_eq!(evicted[0].image_id, 12);
        assert!(table.find_by_image_id(11).is_some());
        assert!(table.find_by_image_id(12).is_none());

        // `destroy` clears non-empty tables and bumps topology revision, and is a no-op on empty.
        let ctx = crate::VkHeadlessContext::new(&crate::VkHeadlessConfig {
            require_validation: false,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap();
        let rev_before = table.topology_revision();
        table.destroy(&ctx);
        assert_eq!(table.len(), 0);
        assert_ne!(table.topology_revision(), rev_before);
        let rev_empty = table.topology_revision();
        table.destroy(&ctx);
        assert_eq!(table.topology_revision(), rev_empty);
    }

    #[test]
    fn intersect_phys_ranges_handles_empty_unsorted_overlaps_and_overflow() {
        assert_eq!(intersect_phys_ranges(&[], &[(0x1000, 0x1000)]), []);
        assert_eq!(
            intersect_phys_ranges(&[(0x1000, 0)], &[(0x1000, 0x1000)]),
            []
        );
        assert_eq!(
            intersect_phys_ranges(&[(0x1000, 0x1000)], &[(0x1000, 0)]),
            []
        );
        assert_eq!(
            intersect_phys_ranges(&[(0x1000, 0x1000)], &[(0x2000, 0x1000)]),
            []
        );
        assert_eq!(
            intersect_phys_ranges(&[(u64::MAX, 1)], &[(u64::MAX, 1)]),
            []
        );
        assert_eq!(
            intersect_phys_ranges(
                &[(0x3000, 0x2000), (0x1000, 0x1800)],
                &[(0x2000, 0x2000), (0x1400, 0x1000)],
            ),
            [(0x1400, 0x1400), (0x3000, 0x1000)]
        );
    }

    #[test]
    fn trim_owned_rows_intersects_discards_empty_or_clean_and_bumps_producer_gen() {
        let mut table = ResidentSurfaceTable::with_limits(4096 * 16, 16);
        let a = (0x10_0000_u64, 0x1000_u64);
        let r = (0x10_1000_u64, 0x1000_u64);
        let b = (0x10_2000_u64, 0x1000_u64);

        let (h1, _) = table.insert_or_replace_with_handles(
            dummy_entry(0x10_0000, 0x3000, 0x3000, true, 20, false),
            &[],
        );
        let h1 = h1.unwrap();
        let gen0 = table.get_by_handle(h1).unwrap().content.producer_gen();

        // First trim removes R (e.g. Data::ForgetLeftovers), keeping {A, B}.
        assert!(table.trim_owned_rows(20, Arc::from([a, b])));
        let e1 = table.find_by_image_id(20).unwrap();
        assert_eq!(e1.owned_rows().as_ref(), [a, b]);
        assert_eq!(e1.content.producer_gen(), gen0 + 1);

        // Stale trim passes {A, R} computed before R was dropped: intersection keeps only {A}.
        assert!(table.trim_owned_rows(20, Arc::from([a, r])));
        let e2 = table.find_by_image_id(20).unwrap();
        assert_eq!(e2.owned_rows().as_ref(), [a]);
        assert_eq!(e2.content.producer_gen(), gen0 + 2);
        assert_eq!(table.find_dirty_image_ids(Some(&[r])), []);
        assert_eq!(table.find_dirty_image_ids(Some(&[a])), [20]);

        // Disjoint trim yields empty intersection -> transitions dirty to clean Discard (no stamps).
        assert!(table.trim_owned_rows(20, Arc::from([b])));
        let e3 = table.find_by_image_id(20).unwrap();
        assert!(!e3.content.is_drawn());
        assert_eq!(e3.owned_rows().as_ref(), []);
        assert!(e3.page_stamps.is_empty());
        assert_eq!(e3.region_write_epoch, None);
        assert_eq!(e3.content.producer_gen(), gen0 + 3);
        assert_eq!(table.dirty_count(), 0);
        assert_eq!(table.find_dirty_image_ids(None), []);
        assert_eq!(table.clean_lru.len(), 1);
        assert_eq!(table.take_out_by_image_id(20).unwrap().image_id, 20);
        assert_eq!(table.clean_lru.len(), 0);

        // Already-clean entry with whole-surface stamps also turns into clean Discard (no stamps).
        let k_clean = dummy_key(0x20_0000, 0x2000, false);
        let mut clean_entry = dummy_entry(0x20_0000, 0x2000, 0x2000, false, 21, false);
        clean_entry.page_stamps = Arc::from([(PageIndex::new(1), ContentEpoch::new(5))]);
        clean_entry.region_write_epoch = Some(9);
        let (h2, _) = table.insert_or_replace_with_handles(clean_entry, &[]);
        let h2 = h2.unwrap();
        let gen_clean = table.get_by_handle(h2).unwrap().content.producer_gen();
        assert_eq!(table.clean_lru.len(), 1);
        assert!(table.trim_owned_rows(21, Arc::from([(0x20_0000, 0x1000)])));
        let e_clean = table.find_by_image_id(21).unwrap();
        assert!(!e_clean.content.is_drawn());
        assert_eq!(e_clean.owned_rows().as_ref(), []);
        assert!(e_clean.page_stamps.is_empty());
        assert_eq!(e_clean.region_write_epoch, None);
        assert_eq!(e_clean.content.producer_gen(), gen_clean + 1);
        assert_eq!(table.handle_for_key(&k_clean), None);
        assert_eq!(table.dirty_count(), 0);
        assert_eq!(table.clean_lru.len(), 1);
        assert_eq!(table.take_out_by_image_id(21).unwrap().image_id, 21);
        assert_eq!(table.clean_lru.len(), 0);
    }
}
