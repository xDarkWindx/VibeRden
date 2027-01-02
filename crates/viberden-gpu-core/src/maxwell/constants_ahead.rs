//! Constants of draws, looked up by the front while the data stage is still busy with earlier
//! commands.
//!
//! The front sees the commands in their order, so it knows the inline constants that the data stage
//! has yet to write. It keeps a copy of each window of constants that draws read, writes the inline
//! constants into the copies as they pass, and hands every draw the bytes that belong to it. The
//! data stage takes them only while nothing else wrote to that memory since ([`FoundConstants`]),
//! and otherwise reads them as it does without all this.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use viberden_policy::ConstantsAheadMode;
use viberden_types::GpuVAddr;

use super::pipeline_queue::PieceHasher;
use super::{
    BackDrawBase, BackDrawDelta, InlineCbufBatch, MAX_CONST_BUFFER_SLOTS,
    Maxwell3dConstBufferBinding, Maxwell3dDrawState, NUM_BIND_GROUP_STAGES,
};

type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<PieceHasher>>;
type Bound = [[Option<Maxwell3dConstBufferBinding>; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES];

/// Bytes of one window of constants, up to [`Self::INLINE`] of them without an allocation that one
/// thread would make and another one free.
#[derive(Debug, Clone)]
pub enum ConstBytes {
    /// Few bytes.
    Inline {
        /// How many of `data` there are.
        len: u16,
        /// The bytes, and then whatever.
        data: [u8; Self::INLINE],
    },
    /// Many bytes.
    Shared(Arc<[u8]>),
    /// Bytes borrowed directly from a cached front-end [`FoundConstants`] snapshot with zero copy
    /// and zero extra refcount traffic between `GPUFront`, `GPUBack`, and `vk-worker`.
    Found(Arc<FoundConstants>),
    /// Streaming constant buffer written directly by `gpu-front` into the persistent Vulkan UBO
    /// ring (`packed_pos` packs `ring_id: u16` in bits 48..64 and `pos_abs: u48` in bits 0..48).
    PreStaged {
        /// Packed `(ring_id << 48) | pos_abs`.
        packed_pos: u64,
        /// Physical byte offset inside the single persistent UBO `VkBuffer`.
        phys_off: u32,
        /// Byte length of the staged UBO window.
        len: u32,
    },
}

impl ConstBytes {
    /// The most bytes that need no allocation.
    pub const INLINE: usize = 64;

    /// Empty zero-length inline value (zero allocation, used to replace owned buffers in place).
    pub const EMPTY: Self = Self::Inline {
        len: 0,
        data: [0; Self::INLINE],
    };

    /// Constructs a direct-mapped pre-staged UBO reference.
    #[inline]
    #[must_use]
    pub const fn pre_staged(ring_id: u16, pos_abs: u64, phys_off: u32, len: u32) -> Self {
        let packed_pos = ((ring_id as u64) << 48) | (pos_abs & ((1_u64 << 48) - 1));
        Self::PreStaged {
            packed_pos,
            phys_off,
            len,
        }
    }

    /// Unpacks `(ring_id, pos_abs, phys_off, len)` if this window was directly pre-staged into
    /// the Vulkan UBO ring.
    #[inline]
    #[must_use]
    pub const fn as_pre_staged(&self) -> Option<(u16, u64, u32, u32)> {
        match *self {
            Self::PreStaged {
                packed_pos,
                phys_off,
                len,
            } => Some((
                (packed_pos >> 48) as u16,
                packed_pos & ((1_u64 << 48) - 1),
                phys_off,
                len,
            )),
            _ => None,
        }
    }

    /// Returns `true` if this window holds a direct GPU ring handle rather than CPU bytes.
    #[inline]
    #[must_use]
    pub const fn is_pre_staged(&self) -> bool {
        matches!(self, Self::PreStaged { .. })
    }

    /// A copy of `slice`.
    #[inline]
    #[must_use]
    pub fn from_slice(slice: &[u8]) -> Self {
        if slice.len() <= Self::INLINE
            && let Ok(len) = u16::try_from(slice.len())
        {
            let mut data = [0u8; Self::INLINE];
            if let Some(dst) = data.get_mut(..slice.len()) {
                dst.copy_from_slice(slice);
            }
            return Self::Inline { len, data };
        }
        Self::Shared(Arc::from(slice))
    }

    #[inline(always)]
    fn as_slice_leaf(&self) -> &[u8] {
        match self {
            Self::Inline { len, data } => data.get(..usize::from(*len)).unwrap_or(&[]),
            Self::Shared(arc) => arc.as_ref(),
            Self::Found(arc) => Self::as_slice_nested(&arc.bytes),
            Self::PreStaged { .. } => &[],
        }
    }

    #[cold]
    #[inline(never)]
    fn as_slice_nested(inner: &Self) -> &[u8] {
        match inner {
            Self::Inline { len, data } => data.get(..usize::from(*len)).unwrap_or(&[]),
            Self::Shared(arc) => arc.as_ref(),
            Self::Found(arc) => Self::as_slice_nested(&arc.bytes),
            Self::PreStaged { .. } => &[],
        }
    }

    /// The bytes.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Found(arc) => arc.bytes.as_slice_leaf(),
            Self::Inline { len, data } => data.get(..usize::from(*len)).unwrap_or(&[]),
            Self::Shared(arc) => arc.as_ref(),
            Self::PreStaged { .. } => &[],
        }
    }
}

impl AsRef<[u8]> for ConstBytes {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl std::ops::Deref for ConstBytes {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

/// What a shader reads of one of the constant buffers that are bound for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConstantWindow {
    /// Stage, as the groups of bindings count them.
    pub group: u8,
    /// Slot in the group.
    pub slot: u8,
    /// Whether the shader also picks bytes by a number that only it knows.
    pub whole: bool,
    /// Bytes up to the last one that the shader names.
    pub declared: u32,
}

impl ConstantWindow {
    /// The most bytes that a constant buffer has.
    pub const MAX_BYTES: u32 = 65536;
    /// Step that a host may round the range of a descriptor up to.
    pub const RANGE_ROUNDING: u64 = 256;

    /// Bytes to read from a buffer that the guest bound with `size`, and bytes that the shader is
    /// given, which are zero past those. `is_zero_past_range` tells that the host gives zeros past
    /// the range of a descriptor by itself.
    #[inline]
    #[must_use]
    pub fn lens(self, size: u32, is_zero_past_range: bool) -> (u32, u32) {
        if self.whole {
            let read = size.min(Self::MAX_BYTES);
            let len = Self::whole_len(
                u64::from(read),
                u64::from(self.declared),
                is_zero_past_range,
            );
            let len = u32::try_from(len).unwrap_or(self.declared);
            (read.min(len), len)
        } else {
            (self.declared.min(size), self.declared)
        }
    }

    /// Bytes to give a shader that picks its constants itself, of a buffer of `size`.
    ///
    /// Past `size` the hardware reads zero. The host does too past the range of the descriptor, but
    /// it may round that range up by [`Self::RANGE_ROUNDING`], so the rest of the last step is
    /// filled with zeros. A host that promises nothing gets zeros up to `declared`.
    #[must_use]
    pub fn whole_len(size: u64, declared: u64, is_zero_past_range: bool) -> u64 {
        if is_zero_past_range {
            size.max(1)
                .next_multiple_of(Self::RANGE_ROUNDING)
                .min(declared)
        } else {
            declared
        }
    }
}

/// All that the shaders of a draw read of constant buffers, in the order that the data stage wants
/// it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DrawConstantNeeds {
    /// The windows.
    pub windows: Vec<ConstantWindow>,
    /// [`ConstantWindow::lens`].
    pub is_zero_past_range: bool,
    /// Bitmask over `windows[i]` (`i < 32`) that the CPU never reads for fixed SSBO/texture/image
    /// handles, eligible for direct `gpu-front` UBO ring pre-staging.
    pub gpu_only_mask: u32,
    /// Bitmask over `windows[i]` (`i < 32`) whose stage uses bindless texture/image handles
    /// (requiring `window.slot != bindless_texture_cb_slot` before pre-staging).
    pub bindless_stage_mask: u32,
}

/// One window with its bytes, which are right for the draw as long as
/// - nobody but inline constants wrote to the 2 MiB of memory around `phys` since: the count of
///   those writes is still `writes`;
/// - no program or image of the GPU has newer bytes for it.
///
/// `#[repr(C, align(64))]` places `FoundConstants` on a separate 64-byte cache line from
/// `ArcInner::{strong, weak}` so `Arc::clone`/`Arc::drop` atomics on `gpu-front` and `vk-worker`
/// never bounce the read-only metadata line read by `gpu-back` on every draw.
#[repr(C, align(64))]
#[derive(Debug, Clone)]
pub struct FoundConstants {
    /// Where they are in the memory of the guest, in one piece.
    pub phys: u64,
    /// Writes to that part of the memory before the bytes were read.
    pub writes: u64,
    /// Where the guest bound them.
    pub va: u64,
    /// Two windows with the same number have the same bytes.
    pub id: u64,
    /// How many of the bytes are from memory.
    pub read: u32,
    /// Cached `bytes.len()` so `gpu-back` verifies lengths from cache line 1 without touching `bytes`.
    pub bytes_len: u32,
    /// Shared 2 MiB wide non-inline write epoch paired with `ni_page_fines[..ni_page_count]`.
    pub ni_wide_epoch: u32,
    /// Number of valid entries in `ni_page_fines` (`0..=16`); `0` disables the per-page fast path.
    pub ni_page_count: u8,
    /// One-shot hint to `gpu-back` to RO-arm `[va, va + read)` after repeated unchanged cross-submit
    /// reads so subsequent submits skip `read_constants_if_changed` via `armed_reg_epoch`.
    pub request_arm_ro: bool,
    /// Per-4 KiB-page fine non-inline write epochs covering `[phys, phys + read)` (up to 16 pages =
    /// 64 KiB, covering the full hardware constant buffer limit), immune to inline cbuf writes so
    /// `gpu-back` skips `bytes_equal_physical` on 2 MiB region collisions.
    pub ni_page_fines: [u32; 16],
    /// The bytes, as long as the shader wants them.
    pub bytes: ConstBytes,
}

/// What the front has for one draw.
#[derive(Debug, Clone, Default)]
pub struct ConstantsAhead {
    /// Number of the set of shaders, to tell their needs with ([`ConstantsShared::tell_needs`]).
    pub programs: u32,
    /// What the front took the shaders to need. `None` before anybody told.
    pub needs: Option<Arc<DrawConstantNeeds>>,
    /// Which mapping the addresses went through: that of the GPU, and that of the guest.
    pub mapping: (u64, u64),
    /// One for each window of `needs`. `None` where the data stage has to look.
    pub found: Vec<Option<Arc<FoundConstants>>>,
}

/// Result of verifying one front-looked-up constant window on `GPUBack`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ConstantsAheadCheck {
    /// Entry was not prechecked (caller falls back to per-entry verification).
    #[default]
    Unchecked,
    /// Not owed by GPU and region non-inline write epoch still matches.
    Clean,
    /// Not owed by GPU; region epoch moved, but DRAM bytes still match.
    EqualBytes,
    /// Owed by an active GPU producer or in-flight image write.
    OwedByGpu,
    /// Region epoch moved and DRAM bytes differ (or unreadable).
    Changed,
}

/// How often the constants of a window came from the front, and why not.
/// Front-written and back-written counters are separated by a full 64-byte cache line to avoid
/// cross-thread false sharing between `GPUFront` and `GPUBack`.
#[repr(C)]
#[derive(Debug, Default)]
pub struct ConstantsCounters {
    /// Windows that the front looked for.
    pub looked: AtomicU64,
    /// Those that it had as they were.
    pub kept: AtomicU64,
    /// Those that it read from memory.
    pub read: AtomicU64,
    /// Streaming GPU-only windows written directly into the persistent Vulkan UBO ring.
    pub prestaged: AtomicU64,
    /// Draws whose shaders nobody had told the needs of.
    pub needs_unknown: AtomicU64,
    /// Windows without a buffer, or with one that is not in one piece.
    pub not_in_one_piece: AtomicU64,
    /// Windows with bytes that the GPU has newer ones for.
    pub gpu_has_newer: AtomicU64,
    /// Windows that somebody wrote to right then.
    pub being_written: AtomicU64,
    /// Windows with inline constants on the way that a write of another kind may come after.
    pub order_unknown: AtomicU64,
    /// `try_shadow_query` returned `NoOverlap`.
    pub shadow_no_ovl: AtomicU64,
    /// `try_shadow_query` returned `FullShadow`.
    pub shadow_full: AtomicU64,
    /// `try_shadow_query` returned `PartialShadow`.
    pub shadow_part: AtomicU64,
    /// `try_shadow_query` returned `OrderUnknown`.
    pub shadow_ord_unk: AtomicU64,
    /// `try_shadow_query` fell back due to mixed live epochs on a line.
    pub shadow_fb_prev_ep: AtomicU64,
    /// `try_shadow_query` fell back due to partially drained single-epoch line.
    pub shadow_fb_min_seq: AtomicU64,
    /// `try_shadow_query` fell back due to other reason (`u64::MAX` / `unknown_gen`).
    pub shadow_fb_other: AtomicU64,
    _pad_front_back: [u64; 8],
    /// Windows that the data stage took.
    pub taken: AtomicU64,
    /// Those of them that it had to compare with memory.
    pub compared: AtomicU64,
    /// Those that it did not, because the shaders need something else.
    pub refused_needs: AtomicU64,
    /// Because the memory is mapped otherwise by now.
    pub refused_mapping: AtomicU64,
    /// Because somebody wrote to that memory.
    pub refused_written: AtomicU64,
    /// Because a program or an image of the GPU has it.
    pub refused_gpu: AtomicU64,
    /// Windows that came out different in [`ConstantsAheadMode::Verify`].
    pub wrong: AtomicU64,
}

impl std::fmt::Display for ConstantsCounters {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "looked={} kept={} read={} prestaged={} needs_unknown={} not_in_one_piece={} gpu_has_newer={} being_written={} order_unknown={} taken={} compared={} refused_needs={} refused_mapping={} refused_written={} refused_gpu={} wrong={} shadow=(no:{} full:{} part:{} ord:{} fb_pe:{} fb_ms:{} fb_oth:{})",
            self.looked.load(Ordering::Relaxed),
            self.kept.load(Ordering::Relaxed),
            self.read.load(Ordering::Relaxed),
            self.prestaged.load(Ordering::Relaxed),
            self.needs_unknown.load(Ordering::Relaxed),
            self.not_in_one_piece.load(Ordering::Relaxed),
            self.gpu_has_newer.load(Ordering::Relaxed),
            self.being_written.load(Ordering::Relaxed),
            self.order_unknown.load(Ordering::Relaxed),
            self.taken.load(Ordering::Relaxed),
            self.compared.load(Ordering::Relaxed),
            self.refused_needs.load(Ordering::Relaxed),
            self.refused_mapping.load(Ordering::Relaxed),
            self.refused_written.load(Ordering::Relaxed),
            self.refused_gpu.load(Ordering::Relaxed),
            self.wrong.load(Ordering::Relaxed),
            self.shadow_no_ovl.load(Ordering::Relaxed),
            self.shadow_full.load(Ordering::Relaxed),
            self.shadow_part.load(Ordering::Relaxed),
            self.shadow_ord_unk.load(Ordering::Relaxed),
            self.shadow_fb_prev_ep.load(Ordering::Relaxed),
            self.shadow_fb_min_seq.load(Ordering::Relaxed),
            self.shadow_fb_other.load(Ordering::Relaxed),
        )
    }
}

fn count(counter: &AtomicU64) {
    counter.fetch_add(1, Ordering::Relaxed);
}

/// What the front and the data stage tell each other.
#[derive(Debug, Default)]
pub struct ConstantsShared {
    mode: ConstantsAheadMode,
    needs: Mutex<Vec<Option<Arc<DrawConstantNeeds>>>>,
    /// Counts the changes of `needs`.
    needs_told: AtomicU64,
    /// The first windows that came out different.
    first_wrong: Mutex<Vec<String>>,
    /// Place in the stream up to which the data stage ran all commands.
    done: AtomicU64,
    /// For the log.
    pub counters: ConstantsCounters,
}

impl ConstantsShared {
    /// For one session.
    #[must_use]
    pub fn new(mode: ConstantsAheadMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }

    /// Whether the front looks up constants.
    #[must_use]
    pub const fn mode(&self) -> ConstantsAheadMode {
        self.mode
    }

    /// The data stage ran all commands up to `seq`. It says so before a later command may tell the
    /// guest: what the guest writes to memory after that must not be taken for older than inline
    /// constants from before.
    pub fn note_done(&self, seq: u64) {
        self.done.store(seq, Ordering::Release);
    }

    /// The set of shaders `programs` ([`ConstantsAhead::programs`]) needs `needs`.
    pub fn tell_needs(&self, programs: u32, needs: DrawConstantNeeds) {
        let mut all = self.needs.lock().unwrap_or_else(PoisonError::into_inner);
        let at = usize::try_from(programs).unwrap_or(usize::MAX);
        if at >= ConstantsTracker::MAX_PROGRAMS {
            return;
        }
        if all.len() <= at {
            all.resize(at.saturating_add(1), None);
        }
        if let Some(slot) = all.get_mut(at) {
            *slot = Some(Arc::new(needs));
        }
        drop(all);
        self.needs_told.fetch_add(1, Ordering::Release);
    }

    /// The data stage had `right` where the front had `given`. `now` is what is in memory.
    pub fn note_wrong(&self, given: &FoundConstants, right: &[u8], now: &[u8]) {
        count(&self.counters.wrong);
        let mut first = self
            .first_wrong
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if first.len() < 16 {
            let words = |bytes: &[u8]| -> Vec<u32> {
                (bytes.as_chunks::<4>().0.iter())
                    .map(|word| u32::from_le_bytes(*word))
                    .collect()
            };
            let (given_words, right, now) = (words(&given.bytes), words(right), words(now));
            let other = |at: &usize| given_words.get(*at) != right.get(*at);
            let differing: Vec<usize> = (0..given_words.len()).filter(other).collect();
            let shown = differing.iter().take(4).map(|&at| {
                let word = |of: &[u32]| of.get(at).copied().unwrap_or(0);
                let (given, right, now) = (word(&given_words), word(&right), word(&now));
                format!(" [{at}] front={given:#x} data={right:#x} memory={now:#x}")
            });
            first.push(format!(
                "\n  va={:#x} phys={:#x} read={} words_differing={}{}",
                given.va,
                given.phys,
                given.read,
                differing.len(),
                shown.collect::<String>(),
            ));
        }
    }

    /// For the log: the counters, and the first window that came out different.
    #[must_use]
    pub fn summary(&self) -> String {
        let first = self
            .first_wrong
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        format!("{}{}", self.counters, first.concat())
    }

    #[cold]
    #[inline(never)]
    fn sync_needs_into(&self, dst: &mut Vec<Option<Arc<DrawConstantNeeds>>>) {
        let all = self.needs.lock().unwrap_or_else(PoisonError::into_inner);
        if dst.len() < all.len() {
            dst.resize(all.len(), None);
        }
        for (slot, src) in dst.iter_mut().zip(all.iter()) {
            match (slot.as_ref(), src.as_ref()) {
                (Some(a), Some(b)) if Arc::ptr_eq(a, b) => {}
                (None, None) => {}
                _ => slot.clone_from(src),
            }
        }
    }
}

/// Memory of the guest, as the front may look at it: it never waits, and never fetches anything
/// from the GPU. Without an answer the data stage looks itself.
pub trait ConstantsMemory {
    /// Where `len` bytes at `va` are in the memory of the guest, if they are there in one piece.
    fn constants_at(&mut self, _va: u64, _len: u64) -> Option<u64> {
        None
    }

    /// Generations of the two mappings that [`Self::constants_at`] goes through.
    fn constants_mapping(&self) -> (u64, u64) {
        (0, 0)
    }

    /// Writes to the 2 MiB around `phys` so far, without those of inline constants.
    fn writes_around(&self, _phys: u64) -> Option<u64> {
        None
    }

    /// Non-inline writes to the 4 KiB page containing `phys` so far (defaults to 2 MiB region).
    fn page_writes_around(&self, phys: u64) -> Option<u64> {
        self.writes_around(phys)
    }

    /// Captures the shared 2 MiB wide epoch and up to 16 per-4 KiB-page fine non-inline write
    /// epochs covering `[phys, phys + len)`. Returns `(wide, count)` with `count == 0` if empty,
    /// `> 16` pages, crossing a 2 MiB region boundary, or unsupported.
    fn page_non_inline_epochs_for(&self, _phys: u64, _len: u64, _out_fines: &mut [u32; 16]) -> (u32, u8) {
        (0, 0)
    }

    /// Returns `true` iff the 2 MiB wide epoch and all `fines` bucket epochs for pages starting at
    /// `phys >> 12` still match live non-inline write epochs.
    fn page_non_inline_epochs_match(&self, _phys: u64, _wide: u32, _fines: &[u32]) -> bool {
        false
    }

    /// Writes to memory that all counts tell of.
    fn writes_told(&self) -> u64 {
        0
    }

    /// Writes to memory that began. While there are more of them than [`Self::writes_told`], a
    /// count may tell of bytes that are not there yet.
    fn writes_begun(&self) -> u64 {
        0
    }

    /// Whether the GPU has newer bytes for `len` bytes at `phys`.
    fn gpu_has_newer(&self, _phys: u64, _len: u64) -> bool {
        true
    }

    /// Copies the bytes at `phys`. Returns whether they are there.
    fn read_constants(&mut self, _phys: u64, _dst: &mut [u8]) -> bool {
        false
    }

    /// Zero-copy compare-and-read: returns `Some(false)` when guest RAM at
    /// `[phys, phys + current.len())` already matches `current`, `Some(true)` after overwriting
    /// `current` with the updated bytes, or `None` when unsupported or unreadable.
    fn read_constants_if_changed(&mut self, _phys: u64, _current: &mut [u8]) -> Option<bool> {
        None
    }

    /// Returns `true` iff every 4 KiB page covering `[phys, phys + len)` (up to 16 pages) has
    /// `PAGE_STAMP_GPU_DIRTY_BIT` clear in `PageStampMirror`, allowing `gpu_has_newer` to be
    /// skipped on `gpu-front` (`gpu-back` still verifies authoritatively).
    fn all_pages_gpu_clean(&self, _phys: u64, _len: u64) -> bool {
        false
    }

    /// Armed-invalidation epoch of the 2 MiB region containing `phys` (`region_armed_invalidation_epochs`).
    fn armed_around(&self, _phys: u64) -> Option<u64> {
        None
    }

    /// Returns `true` iff every 4 KiB page covering `[phys, phys + len)` (up to 16 pages) currently
    /// has `PAGE_STAMP_CLOSED_BIT == 1` and `PAGE_STAMP_GPU_DIRTY_BIT == 0` (`Armed`, RO/NoAccess).
    fn all_pages_armed_ro(&self, _phys: u64, _len: u64) -> bool {
        false
    }

    /// Single-pass `PageStampMirror` state for `[phys, phys + len)` (`1..=16` pages):
    /// `0` = GPU-dirty/out-of-range, `1` = GPU-clean (unarmed), `2` = GPU-clean & RO-armed.
    fn pages_stamp_state(&self, phys: u64, len: u64) -> u8 {
        if self.all_pages_armed_ro(phys, len) {
            2
        } else if self.all_pages_gpu_clean(phys, len) {
            1
        } else {
            0
        }
    }

    /// Reserves a `src.len()`-byte slot in the direct-mapped `gpu-front` Vulkan UBO ring, copies
    /// `src` into it, and returns `(ring_id, pos_abs, phys_off)` on success.
    fn try_prestage_slice(&mut self, _src: &[u8]) -> Option<(u16, u64, u32)> {
        None
    }

    /// Returns `true` iff a previously pre-staged `(ring_id, pos_abs)` slot is still within the
    /// active session and safe reuse window.
    fn prestage_is_live(&self, _ring_id: u16, _pos_abs: u64) -> bool {
        false
    }
}

/// Shift of the parts of memory that [`ConstantsMemory::writes_around`] counts.
const PART_SHIFT: u32 = 21;
const PAGE_SHIFT: u32 = 12;

/// Copy of one window of constants.
#[derive(Debug)]
struct KeptWindow {
    key: WindowKey,
    phys: u64,
    /// When it was read: the submit and the count of writes.
    submit: u64,
    writes: u64,
    /// If every page of this window was `Armed` (`PAGE_READONLY`) across `read()`, the 2 MiB
    /// region armed-invalidation epoch captured before reading. While unchanged (and pages still
    /// report `all_pages_armed_ro`), no CPU fastmem write could have occurred across submits.
    armed_reg_epoch: Option<u64>,
    unknown_inline_gen: u64,
    ni_wide_epoch: u32,
    ni_page_fines: [u32; 16],
    ni_page_count: u8,
    /// Consecutive cross-submit unarmed reads whose bytes were unchanged (`>= 64` / `256` / `1024`
    /// triggers bounded RO-arm hints to `gpu-back`).
    clean_rereads: u16,
    /// Dynamic change hysteresis (`>= 2` graduates GPU-only windows to zero-copy direct Vulkan UBO
    /// ring pre-staging; only resets after sustained clean rereads so per-frame UBOs stay eligible).
    consecutive_changes: u8,
    pending_arm_ro: bool,
    /// Active `(ring_id, pos_abs, phys_off)` when `handed_found` holds `ConstBytes::PreStaged`.
    prestaged: Option<(u16, u64, u32)>,
    /// The bytes at this place of the stream, and zeros past those that are from memory.
    now: Vec<u8>,
    /// What the last draw got, with its number.
    handed: Option<(ConstBytes, u64)>,
    /// Cached ready-to-clone snapshot for zero-copy reuse across draws and unchanged re-reads.
    handed_found: Option<Arc<FoundConstants>>,
    /// Whether `now` may differ from that.
    changed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WindowKey {
    va: u64,
    read: u32,
    len: u32,
}

impl std::hash::Hash for WindowKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let lens = (u64::from(self.read) << 40) ^ (u64::from(self.len) << 20);
        state.write_u64(self.va.rotate_left(17) ^ lens);
    }
}

/// Per-64-byte-cache-line shadow state inside a 4 KiB [`ShadowPage`].
///
/// Storing all 6 fields per line contiguously (AoS) touches 1–2 cache lines per 64-byte inline
/// write instead of 6 separate SoA arrays and performs a single bounds check per line.
#[derive(Debug, Clone, Copy)]
struct ShadowLine {
    /// Highest `seq` written to this 64-byte cache line.
    max_seq: u64,
    /// Lowest `seq` written to this cache line in the current `latest_writes` epoch.
    latest_min_seq: u64,
    /// Highest `seq` written to this cache line with an epoch DIFFERENT from `latest_writes`
    /// (`0` when all writes since reset shared `latest_writes`). Once `prev_epoch_seq <= done`,
    /// all older-epoch writes have drained to guest RAM and ONLY `latest_valid_bits` with
    /// `latest_writes` remain live.
    prev_epoch_seq: u64,
    /// `w_tag` (`u64::MAX` for `None`) of the most recent write to this cache line.
    latest_writes: u64,
    /// Union of all bytes written to this cache line since page/line reset (used while
    /// `prev_epoch_seq > done`).
    valid_bits: u64,
    /// Bytes written to this cache line strictly during the current `latest_writes` epoch.
    latest_valid_bits: u64,
}

impl ShadowLine {
    const EMPTY: Self = Self {
        max_seq: 0,
        latest_min_seq: 0,
        prev_epoch_seq: 0,
        latest_writes: u64::MAX,
        valid_bits: 0,
        latest_valid_bits: 0,
    };
}

/// Coalesced per-4 KiB-page shadow buffer for O(1) inline constant reads without maintaining a
/// per-write linked list.
#[derive(Debug)]
struct ShadowPage {
    max_seq: u64,
    unknown_gen: u64,
    /// Bitmask of 64-byte cache lines initialized since the last page reset (`live_lines == 0`
    /// resets the whole page in one store instead of zeroing 3 KiB of per-line arrays).
    live_lines: u64,
    lines: [ShadowLine; 64],
    data: [u8; 4096],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FallbackReason {
    PrevEpoch,
    MinSeq,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ShadowQuery {
    NoOverlap,
    FullShadow,
    PartialShadow,
    OrderUnknown,
    Fallback(FallbackReason),
}

impl ShadowPage {
    fn new_zeroed() -> Box<Self> {
        Box::new(Self {
            max_seq: 0,
            unknown_gen: 0,
            live_lines: 0,
            lines: [ShadowLine::EMPTY; 64],
            data: [0; 4096],
        })
    }

    #[inline]
    fn word_mask(start_bit: usize, end_bit_incl: usize) -> u64 {
        let width = end_bit_incl.saturating_sub(start_bit).saturating_add(1);
        if width >= 64 {
            u64::MAX
        } else {
            ((1_u64 << width) - 1) << start_bit
        }
    }

    #[inline]
    fn line_range_mask(l: usize, off: usize, end: usize) -> u64 {
        let l_start = l << 6;
        let b0 = off.saturating_sub(l_start);
        let b1 = end
            .min(l_start.saturating_add(64))
            .saturating_sub(1)
            .saturating_sub(l_start);
        Self::word_mask(b0, b1)
    }

    #[inline]
    fn write_run(&mut self, seq: u64, off: usize, part: &[u8], w_tag: u64, done: u64) {
        let end = off.saturating_add(part.len());
        if off >= end || end > 4096 {
            return;
        }
        let l0 = off >> 6;
        let l1 = end.saturating_sub(1) >> 6;
        if l0 == l1 {
            let b0 = off & 63;
            let b1 = end.saturating_sub(1) & 63;
            let w_mask = Self::word_mask(b0, b1);
            let line_bit = 1_u64 << l0;
            let was_live = (self.live_lines & line_bit) != 0;
            if let Some(line) = self.lines.get_mut(l0) {
                let prev_seq = if was_live { line.max_seq } else { 0 };
                if !was_live || prev_seq <= done {
                    self.live_lines |= line_bit;
                    line.valid_bits = w_mask;
                    line.latest_valid_bits = w_mask;
                    line.latest_min_seq = seq;
                    line.prev_epoch_seq = 0;
                    line.latest_writes = w_tag;
                } else if line.latest_writes != w_tag {
                    line.prev_epoch_seq = prev_seq;
                    line.latest_writes = w_tag;
                    line.latest_min_seq = seq;
                    line.latest_valid_bits = w_mask;
                    line.valid_bits |= w_mask;
                } else {
                    if line.prev_epoch_seq <= done {
                        line.prev_epoch_seq = 0;
                        let prev_lvb = line.latest_valid_bits;
                        let healed = prev_lvb | w_mask;
                        line.latest_valid_bits = healed;
                        if (prev_lvb & !w_mask) == 0 {
                            line.latest_min_seq = seq;
                        }
                        line.valid_bits = healed;
                    } else {
                        let prev_lvb = line.latest_valid_bits;
                        line.latest_valid_bits = prev_lvb | w_mask;
                        if (prev_lvb & !w_mask) == 0 {
                            line.latest_min_seq = seq;
                        }
                        line.valid_bits |= w_mask;
                    }
                }
                line.max_seq = seq;
            }
            self.max_seq = seq;
            if let Some(dst) = self.data.get_mut(off..end) {
                dst.copy_from_slice(part);
            }
            return;
        }
        for l in l0..=l1 {
            let w_mask = Self::line_range_mask(l, off, end);
            let line_bit = 1_u64 << l;
            let was_live = (self.live_lines & line_bit) != 0;
            let Some(line) = self.lines.get_mut(l) else {
                continue;
            };
            let prev_seq = if was_live { line.max_seq } else { 0 };
            if !was_live || prev_seq <= done {
                self.live_lines |= line_bit;
                line.valid_bits = w_mask;
                line.latest_valid_bits = w_mask;
                line.latest_min_seq = seq;
                line.prev_epoch_seq = 0;
                line.latest_writes = w_tag;
            } else if line.latest_writes != w_tag {
                line.prev_epoch_seq = prev_seq;
                line.latest_writes = w_tag;
                line.latest_min_seq = seq;
                line.latest_valid_bits = w_mask;
                line.valid_bits |= w_mask;
            } else if line.prev_epoch_seq <= done {
                // Auto-heal: every write from earlier epochs has drained to guest RAM.
                line.prev_epoch_seq = 0;
                let prev_lvb = line.latest_valid_bits;
                let healed = prev_lvb | w_mask;
                line.latest_valid_bits = healed;
                if (prev_lvb & !w_mask) == 0 {
                    line.latest_min_seq = seq;
                }
                line.valid_bits = healed;
            } else {
                let prev_lvb = line.latest_valid_bits;
                line.latest_valid_bits = prev_lvb | w_mask;
                if (prev_lvb & !w_mask) == 0 {
                    line.latest_min_seq = seq;
                }
                line.valid_bits |= w_mask;
            }
            line.max_seq = seq;
        }
        self.max_seq = seq;
        if let Some(dst) = self.data.get_mut(off..end) {
            dst.copy_from_slice(part);
        }
    }

    fn overlay_matching_into(&self, dst: &mut [u8], off: usize, done: u64, writes: u64) {
        if dst.is_empty() {
            return;
        }
        let end = off.saturating_add(dst.len()).min(4096);
        if off >= end {
            return;
        }
        let first_w = off >> 6;
        let last_w = end.saturating_sub(1) >> 6;
        let first_bit = off & 63;
        let last_bit = end.saturating_sub(1) & 63;
        let mut active = self.live_lines & Self::word_mask(first_w, last_w);
        while active != 0 {
            let w_idx = active.trailing_zeros() as usize;
            active &= active.wrapping_sub(1);
            let Some(line) = self.lines.get(w_idx) else {
                continue;
            };
            if line.max_seq <= done || line.prev_epoch_seq > done || line.latest_writes != writes {
                continue;
            }
            let b0 = if w_idx == first_w { first_bit } else { 0 };
            let b1 = if w_idx == last_w { last_bit } else { 63 };
            let mask = Self::word_mask(b0, b1);
            let mut bits = line.latest_valid_bits & mask;
            if bits == 0 {
                continue;
            }
            if bits == mask {
                let abs_start = (w_idx << 6).saturating_add(b0);
                let abs_end = (w_idx << 6).saturating_add(b1).saturating_add(1);
                let rel_start = abs_start.saturating_sub(off);
                let rel_end = abs_end.saturating_sub(off);
                if let (Some(d), Some(s)) = (
                    dst.get_mut(rel_start..rel_end),
                    self.data.get(abs_start..abs_end),
                ) {
                    d.copy_from_slice(s);
                }
                continue;
            }
            while bits != 0 {
                let run_start = bits.trailing_zeros() as usize;
                let shifted = bits >> run_start;
                let run_len = (!shifted).trailing_zeros() as usize;
                let abs_start = (w_idx << 6).saturating_add(run_start);
                let abs_end = abs_start.saturating_add(run_len);
                let rel_start = abs_start.saturating_sub(off);
                let rel_end = abs_end.saturating_sub(off);
                if let (Some(d), Some(s)) = (
                    dst.get_mut(rel_start..rel_end),
                    self.data.get(abs_start..abs_end),
                ) {
                    d.copy_from_slice(s);
                }
                bits &= !Self::word_mask(
                    run_start,
                    run_start.saturating_add(run_len).saturating_sub(1),
                );
            }
        }
    }
}

/// Inline constants on their way to memory, coalesced per 4 KiB shadow page.
#[derive(Debug)]
struct PendingWrites {
    /// 1024-bit bloom filter over 4 KiB pages present in `shadow_pages` for O(1) miss rejection.
    page_bloom: [u64; 16],
    /// Direct-mapped 64-entry L1 `(page, arena_idx)` fronting `shadow_pages` so consecutive
    /// inline cbuf batches hitting hot pages avoid `FastMap` hashing.
    shadow_l1: [(u64, u32); 64],
    /// Dense slab holding live `(page, Box<ShadowPage>)` entries indexed by `shadow_pages` and
    /// `shadow_l1`.
    shadow_arena: Vec<Option<(u64, Box<ShadowPage>)>>,
    /// Free slot indices in `shadow_arena` for O(1) reuse without unbounded Vec growth.
    shadow_free_slots: Vec<u32>,
    /// Page -> `shadow_arena` index for O(1) lookup and eviction.
    shadow_pages: FastMap<u64, u32>,
    /// Recycled `ShadowPage` boxes (capped at `MAX_FREE_SHADOW_PAGES`).
    free_shadow_pages: Vec<Box<ShadowPage>>,
    /// Highest `seq` pushed into `shadow_pages` (for O(1) empty/drained checks).
    max_pushed_seq: u64,
    /// Number of pushes since last dead-page sweep.
    pushes_since_sweep: u32,
    /// Until the data stage is there, nobody knows what is on the way.
    unknown_until: u64,
    /// Bumped every time `unknown_until` advances so stale shadow pages reset cleanly.
    unknown_gen: u64,
}

impl Default for PendingWrites {
    fn default() -> Self {
        Self {
            page_bloom: [0; 16],
            shadow_l1: [(u64::MAX, u32::MAX); 64],
            shadow_arena: Vec::new(),
            shadow_free_slots: Vec::new(),
            shadow_pages: FastMap::default(),
            free_shadow_pages: Vec::new(),
            max_pushed_seq: 0,
            pushes_since_sweep: 0,
            unknown_until: 0,
            unknown_gen: 0,
        }
    }
}

impl PendingWrites {
    const MAX_FREE_SHADOW_PAGES: usize = Self::MAX_SHADOW_PAGES;
    const MAX_SHADOW_PAGES: usize = 4096;
    const SWEEP_INTERVAL_PUSHES: u32 = 1024;
    const SWEEP_MIN_PAGES: usize = 128;

    #[inline(always)]
    const fn l1_slot(page: u64) -> usize {
        ((page ^ (page >> 6)) & 63) as usize
    }

    #[inline(always)]
    fn get_shadow_page(&self, page: u64) -> Option<&ShadowPage> {
        let s = Self::l1_slot(page);
        let (lp, li) = self.shadow_l1[s];
        let idx = if li != u32::MAX && lp == page {
            li
        } else {
            *self.shadow_pages.get(&page)?
        };
        self.shadow_arena
            .get(idx as usize)
            .and_then(|e| e.as_ref())
            .map(|(_, sp)| sp.as_ref())
    }

    #[inline]
    fn mark_unknown(&mut self, seq: u64) {
        self.unknown_until = self.unknown_until.max(seq);
        self.unknown_gen = self.unknown_gen.wrapping_add(1);
    }

    #[inline]
    fn bloom_mark(bloom: &mut [u64; 16], page: u64) {
        let bit = usize::try_from((page ^ (page >> 10)) & 1023).unwrap_or(0);
        if let Some(word) = bloom.get_mut(bit >> 6) {
            *word |= 1_u64 << (bit & 63);
        }
    }

    #[inline]
    fn bloom_may_contain(&self, page: u64) -> bool {
        let bit = usize::try_from((page ^ (page >> 10)) & 1023).unwrap_or(0);
        self.page_bloom
            .get(bit >> 6)
            .is_some_and(|&word| (word & (1_u64 << (bit & 63))) != 0)
    }

    fn sweep_done(&mut self, done: u64) {
        let mut bloom = [0_u64; 16];
        for (idx, slot) in self.shadow_arena.iter_mut().enumerate() {
            let Some((page, sp)) = slot.as_ref() else {
                continue;
            };
            if sp.max_seq <= done {
                let page = *page;
                self.shadow_pages.remove(&page);
                let s = Self::l1_slot(page);
                if self.shadow_l1[s].0 == page {
                    self.shadow_l1[s] = (u64::MAX, u32::MAX);
                }
                if let Some((_, p)) = slot.take()
                    && self.free_shadow_pages.len() < Self::MAX_FREE_SHADOW_PAGES
                {
                    self.free_shadow_pages.push(p);
                }
                self.shadow_free_slots.push(idx as u32);
            } else {
                Self::bloom_mark(&mut bloom, *page);
            }
        }
        self.page_bloom = bloom;
        self.pushes_since_sweep = 0;
    }

    fn drop_done(&mut self, done: u64) {
        if self.shadow_pages.is_empty() {
            return;
        }
        if self.max_pushed_seq <= done {
            let free = &mut self.free_shadow_pages;
            for slot in self.shadow_arena.drain(..) {
                if let Some((_, p)) = slot
                    && free.len() < Self::MAX_FREE_SHADOW_PAGES
                {
                    free.push(p);
                }
            }
            self.shadow_free_slots.clear();
            self.shadow_pages.clear();
            self.shadow_l1 = [(u64::MAX, u32::MAX); 64];
            self.page_bloom = [0; 16];
            self.pushes_since_sweep = 0;
        } else if self.shadow_pages.len() >= Self::SWEEP_MIN_PAGES
            && self.pushes_since_sweep >= Self::SWEEP_INTERVAL_PUSHES
        {
            self.sweep_done(done);
        }
    }

    #[inline]
    fn get_or_prepare_page_mut(
        &mut self,
        seq: u64,
        page: u64,
        done: u64,
    ) -> Option<&mut ShadowPage> {
        let s = Self::l1_slot(page);
        let (lp, li) = self.shadow_l1[s];
        let hit_idx = if li != u32::MAX && lp == page {
            let i = li as usize;
            self.shadow_arena.get(i).and_then(Option::as_ref).map(|_| i)
        } else {
            None
        };
        if let Some(i) = hit_idx {
            self.max_pushed_seq = self.max_pushed_seq.max(seq);
            let cur_unknown_gen = self.unknown_gen;
            let (_, sp) = self.shadow_arena[i].as_mut()?;
            if sp.max_seq <= done || sp.unknown_gen != cur_unknown_gen {
                sp.live_lines = 0;
                sp.unknown_gen = cur_unknown_gen;
            }
            return Some(sp.as_mut());
        }
        self.get_or_prepare_page_mut_cold(seq, page, done, s)
    }

    #[cold]
    fn get_or_prepare_page_mut_cold(
        &mut self,
        seq: u64,
        page: u64,
        done: u64,
        s: usize,
    ) -> Option<&mut ShadowPage> {
        if let Some(&idx) = self.shadow_pages.get(&page) {
            self.max_pushed_seq = self.max_pushed_seq.max(seq);
            self.shadow_l1[s] = (page, idx);
            let cur_unknown_gen = self.unknown_gen;
            if let Some(Some((_, sp))) = self.shadow_arena.get_mut(idx as usize) {
                if sp.max_seq <= done || sp.unknown_gen != cur_unknown_gen {
                    sp.live_lines = 0;
                    sp.unknown_gen = cur_unknown_gen;
                }
                return Some(sp.as_mut());
            }
            return None;
        }
        if self.shadow_pages.len() >= Self::MAX_SHADOW_PAGES {
            self.sweep_done(done);
            if self.shadow_pages.len() >= Self::MAX_SHADOW_PAGES {
                self.mark_unknown(seq);
                return None;
            }
        }
        self.max_pushed_seq = self.max_pushed_seq.max(seq);
        Self::bloom_mark(&mut self.page_bloom, page);
        let cur_unknown_gen = self.unknown_gen;
        let mut recycled = self
            .free_shadow_pages
            .pop()
            .unwrap_or_else(ShadowPage::new_zeroed);
        recycled.live_lines = 0;
        recycled.unknown_gen = cur_unknown_gen;
        let idx = if let Some(free_idx) = self.shadow_free_slots.pop() {
            if let Some(slot) = self.shadow_arena.get_mut(free_idx as usize) {
                *slot = Some((page, recycled));
                free_idx
            } else {
                let i = self.shadow_arena.len() as u32;
                self.shadow_arena.push(Some((page, recycled)));
                i
            }
        } else {
            let i = self.shadow_arena.len() as u32;
            self.shadow_arena.push(Some((page, recycled)));
            i
        };
        self.shadow_pages.insert(page, idx);
        self.shadow_l1[s] = (page, idx);
        self.shadow_arena
            .get_mut(idx as usize)
            .and_then(|e| e.as_mut())
            .map(|(_, sp)| sp.as_mut())
    }

    fn update_shadow_single_page(
        &mut self,
        seq: u64,
        page: u64,
        off: usize,
        part: &[u8],
        writes: Option<u64>,
        done: u64,
    ) {
        let Some(sp) = self.get_or_prepare_page_mut(seq, page, done) else {
            return;
        };
        let w_tag = writes.filter(|&w| w != u64::MAX).unwrap_or(u64::MAX);
        sp.write_run(seq, off, part, w_tag, done);
    }

    fn update_shadow(
        &mut self,
        seq: u64,
        mut phys: u64,
        mut bytes: &[u8],
        writes: Option<u64>,
        done: u64,
    ) {
        while !bytes.is_empty() {
            let page = phys >> PAGE_SHIFT;
            let off = usize::try_from(phys & ((1_u64 << PAGE_SHIFT) - 1)).unwrap_or(0);
            let room = 4096_usize.saturating_sub(off);
            let take = room.min(bytes.len());
            let (part, more) = bytes.split_at(take);
            self.update_shadow_single_page(seq, page, off, part, writes, done);
            phys = page.wrapping_add(1) << PAGE_SHIFT;
            bytes = more;
        }
    }

    fn push_single_page(
        &mut self,
        seq: u64,
        page: u64,
        off: usize,
        bytes: &[u8],
        writes: Option<u64>,
        done: u64,
    ) {
        if bytes.is_empty() {
            return;
        }
        if self.shadow_pages.len() >= Self::MAX_SHADOW_PAGES {
            self.sweep_done(done);
            if self.shadow_pages.len() >= Self::MAX_SHADOW_PAGES {
                self.mark_unknown(seq);
                return;
            }
        }
        self.max_pushed_seq = self.max_pushed_seq.max(seq);
        self.pushes_since_sweep = self.pushes_since_sweep.saturating_add(1);
        self.update_shadow_single_page(seq, page, off, bytes, writes, done);
    }

    #[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests for multi-page pushes"))]
    fn push(&mut self, seq: u64, phys: u64, bytes: &[u8], writes: Option<u64>, done: u64) {
        if bytes.is_empty() {
            return;
        }
        if self.shadow_pages.len() >= Self::MAX_SHADOW_PAGES {
            self.sweep_done(done);
            if self.shadow_pages.len() >= Self::MAX_SHADOW_PAGES {
                self.mark_unknown(seq);
                return;
            }
        }
        self.max_pushed_seq = self.max_pushed_seq.max(seq);
        self.pushes_since_sweep = self.pushes_since_sweep.saturating_add(1);
        self.update_shadow(seq, phys, bytes, writes, done);
    }

    fn try_shadow_query(
        &self,
        phys: u64,
        len: u64,
        done: u64,
        writes: u64,
        ni_wide_epoch: u32,
        ni_page_fines: &[u32; 16],
        ni_page_count: u8,
        memory: &impl ConstantsMemory,
    ) -> ShadowQuery {
        if self.unknown_until > done {
            return ShadowQuery::OrderUnknown;
        }
        if self.shadow_pages.is_empty() || self.max_pushed_seq <= done || len == 0 {
            return ShadowQuery::NoOverlap;
        }
        if writes == u64::MAX {
            return ShadowQuery::Fallback(FallbackReason::Other);
        }
        let end = phys.saturating_add(len);
        let p0 = phys >> PAGE_SHIFT;
        let p1 = end.saturating_sub(1) >> PAGE_SHIFT;
        if p0 == p1 && !self.bloom_may_contain(p0) {
            return ShadowQuery::NoOverlap;
        }
        let mut any_live = false;
        let mut all_full = true;
        let mut fallback_reason: Option<FallbackReason> = None;
        for page in p0..=p1 {
            if !self.bloom_may_contain(page) {
                all_full = false;
                continue;
            }
            let Some(sp) = self.get_shadow_page(page) else {
                all_full = false;
                continue;
            };
            if sp.max_seq <= done {
                all_full = false;
                continue;
            }
            if sp.unknown_gen != self.unknown_gen {
                return ShadowQuery::Fallback(FallbackReason::Other);
            }
            let page_writes = if ni_page_count > 0
                && let Ok(idx) = usize::try_from(page.wrapping_sub(p0))
                && idx < usize::from(ni_page_count)
                && let Some(&fine) = ni_page_fines.get(idx)
            {
                (u64::from(ni_wide_epoch) << 32) | u64::from(fine)
            } else {
                match memory.page_writes_around(page << PAGE_SHIFT) {
                    Some(ep) if ep != u64::MAX => ep,
                    _ => return ShadowQuery::Fallback(FallbackReason::Other),
                }
            };
            let page_base = page << PAGE_SHIFT;
            let off = usize::try_from(phys.max(page_base).wrapping_sub(page_base)).unwrap_or(0);
            let p_end = usize::try_from(
                end.min(page_base.wrapping_add(4096))
                    .wrapping_sub(page_base),
            )
            .unwrap_or(4096);
            if off >= p_end {
                all_full = false;
                continue;
            }
            let l0 = off >> 6;
            let l1 = (p_end - 1) >> 6;
            let range_mask = ShadowPage::word_mask(l0, l1);
            if (sp.live_lines & range_mask) == 0 {
                all_full = false;
                continue;
            }
            for l in l0..=l1 {
                let Some(line) = sp.lines.get(l) else {
                    all_full = false;
                    continue;
                };
                if (sp.live_lines & (1_u64 << l)) == 0 || line.max_seq <= done {
                    all_full = false;
                    continue;
                }
                let b0 = if l == l0 { off & 63 } else { 0 };
                let b1 = if l == l1 {
                    p_end.saturating_sub(1) & 63
                } else {
                    63
                };
                let mask = ShadowPage::word_mask(b0, b1);
                if line.prev_epoch_seq <= done {
                    let lvb = line.latest_valid_bits;
                    let bits = lvb & mask;
                    if bits == 0 {
                        all_full = false;
                        continue;
                    }
                    if line.latest_writes != page_writes {
                        if line.latest_min_seq > done || (lvb & !mask) == 0 {
                            return ShadowQuery::OrderUnknown;
                        }
                        fallback_reason.get_or_insert(FallbackReason::MinSeq);
                        continue;
                    }
                    any_live = true;
                    if bits != mask {
                        all_full = false;
                    }
                } else {
                    let vb = line.valid_bits;
                    let bits = vb & mask;
                    if bits == 0 {
                        all_full = false;
                        continue;
                    }
                    // When all recorded writes on this line lie within `mask`, both the
                    // `prev_epoch_seq > done` write and the `max_seq` write strictly
                    // overlap `mask` with distinct epochs, so at least one differs from `page_writes`.
                    if (vb & !mask) == 0 {
                        return ShadowQuery::OrderUnknown;
                    }
                    if line.latest_writes != page_writes
                        && (line.latest_valid_bits & mask) != 0
                        && line.latest_min_seq > done
                    {
                        return ShadowQuery::OrderUnknown;
                    }
                    fallback_reason.get_or_insert(FallbackReason::PrevEpoch);
                }
            }
        }
        if let Some(reason) = fallback_reason {
            ShadowQuery::Fallback(reason)
        } else if !any_live {
            ShadowQuery::NoOverlap
        } else if all_full {
            ShadowQuery::FullShadow
        } else {
            ShadowQuery::PartialShadow
        }
    }

    fn copy_full_shadow_into(&self, phys: u64, now: &mut [u8]) -> bool {
        let len = now.len() as u64;
        if len == 0 {
            return false;
        }
        let end = phys.saturating_add(len);
        let p0 = phys >> PAGE_SHIFT;
        let p1 = end.saturating_sub(1) >> PAGE_SHIFT;
        let mut changed = false;
        let mut cursor = 0_usize;
        for page in p0..=p1 {
            let page_base = page << PAGE_SHIFT;
            let off = usize::try_from(phys.max(page_base).wrapping_sub(page_base)).unwrap_or(0);
            let p_end = usize::try_from(
                end.min(page_base.wrapping_add(4096))
                    .wrapping_sub(page_base),
            )
            .unwrap_or(4096);
            let take = p_end.saturating_sub(off);
            if let Some(sp) = self.get_shadow_page(page)
                && let (Some(dst), Some(src)) =
                    (now.get_mut(cursor..cursor + take), sp.data.get(off..p_end))
                && *dst != *src
            {
                dst.copy_from_slice(src);
                changed = true;
            }
            cursor = cursor.saturating_add(take);
        }
        changed
    }

    fn overlay_partial_shadow_into(
        &self,
        phys: u64,
        done: u64,
        ni_wide_epoch: u32,
        ni_page_fines: &[u32; 16],
        ni_page_count: u8,
        memory: &impl ConstantsMemory,
        dst: &mut [u8],
    ) {
        let len = dst.len() as u64;
        if len == 0 {
            return;
        }
        let end = phys.saturating_add(len);
        let p0 = phys >> PAGE_SHIFT;
        let p1 = end.saturating_sub(1) >> PAGE_SHIFT;
        let mut cursor = 0_usize;
        for page in p0..=p1 {
            let page_base = page << PAGE_SHIFT;
            let off = usize::try_from(phys.max(page_base).wrapping_sub(page_base)).unwrap_or(0);
            let p_end = usize::try_from(
                end.min(page_base.wrapping_add(4096))
                    .wrapping_sub(page_base),
            )
            .unwrap_or(4096);
            let take = p_end.saturating_sub(off);
            if let Some(sp) = self.get_shadow_page(page)
                && sp.max_seq > done
                && let Some(slice) = dst.get_mut(cursor..cursor + take)
            {
                let page_writes = if ni_page_count > 0
                    && let Ok(idx) = usize::try_from(page.wrapping_sub(p0))
                    && idx < usize::from(ni_page_count)
                    && let Some(&fine) = ni_page_fines.get(idx)
                {
                    (u64::from(ni_wide_epoch) << 32) | u64::from(fine)
                } else {
                    memory
                        .page_writes_around(page << PAGE_SHIFT)
                        .unwrap_or(u64::MAX)
                };
                if page_writes != u64::MAX {
                    sp.overlay_matching_into(slice, off, done, page_writes);
                }
            }
            cursor = cursor.saturating_add(take);
        }
    }
}

/// Copies the part of `bytes` at `phys` that falls into the first `read` bytes of `into`, which is
/// at `into_phys`. Returns whether that changed any.
fn overlay(into: &mut [u8], into_phys: u64, read: u32, phys: u64, bytes: &[u8]) -> bool {
    let into_end = into_phys.saturating_add(u64::from(read));
    let start = phys.max(into_phys);
    let end = phys.saturating_add(bytes.len() as u64).min(into_end);
    if start >= end {
        return false;
    }
    let span = |from: u64| {
        let first = usize::try_from(start.wrapping_sub(from)).ok()?;
        let last = usize::try_from(end.wrapping_sub(from)).ok()?;
        Some(first..last)
    };
    let (Some(to), Some(of)) = (span(into_phys), span(phys)) else {
        return false;
    };
    let (Some(dst), Some(src)) = (into.get_mut(to), bytes.get(of)) else {
        return false;
    };
    let is_other = dst != src;
    if is_other {
        dst.copy_from_slice(src);
    }
    is_other
}

/// Shaders of a draw, by where they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Programs {
    region: u64,
    at: [Option<u64>; 6],
    has_mesh: bool,
    is_ampere: bool,
}

impl Programs {
    fn of(state: &Maxwell3dDrawState) -> Self {
        let (region, at) = if state.is_ampere_shader {
            (
                0,
                state
                    .ampere_shader_addresses
                    .map(|at| at.map(GpuVAddr::get)),
            )
        } else {
            let at = state.shader_offsets.map(|at| at.map(u64::from));
            (state.program_region.get(), at)
        };
        Self {
            region,
            at,
            has_mesh: state.mesh.is_some(),
            is_ampere: state.is_ampere_shader,
        }
    }

    fn of_delta(delta: &BackDrawDelta, program_region: u64) -> Self {
        let (region, at) = if delta.gens.ampere_mode {
            (
                0,
                delta
                    .ampere_shader_addresses
                    .map(|at| at.map(GpuVAddr::get)),
            )
        } else {
            let at = delta.shader_offsets.map(|at| at.map(u64::from));
            (program_region, at)
        };
        Self {
            region,
            at,
            has_mesh: delta.mesh.is_some(),
            is_ampere: delta.gens.ampere_mode,
        }
    }
}

/// The last draw of a channel, which the next one only tells the difference to.
#[derive(Debug)]
struct LastDraw {
    /// Of the executor of the channel.
    executor: u64,
    bound: Box<Bound>,
    bound_gen: u64,
    program_region: u64,
    bindless_cb_slot: u32,
    programs: Option<u32>,
    /// Which copy each window had.
    copies: Vec<u32>,
    /// Whole-draw L0 cache for repeated consecutive draws sharing the same program, cbuf bindings,
    /// submit, mapping, and untouched 2 MiB regions (`l0_bound_gen == 0` means invalid).
    l0_bound_gen: u64,
    l0_programs: u32,
    l0_submit: u64,
    l0_overlay_gen: u64,
    l0_mapping: (u64, u64),
    l0_needs: Option<Arc<DrawConstantNeeds>>,
    l0_regions: [(u64, u64); 4],
    l0_oldest_prestage: Option<(u16, u64)>,
    l0_found: Vec<Option<Arc<FoundConstants>>>,
    /// Adaptive 2-bit predictor for whole-draw L0 usefulness: avoids cloning/dropping all window
    /// `Arc<FoundConstants>` into `l0_found` on every draw when `bound_gen` changes every draw.
    l0_useful: u8,
    l0_hit_since_store: bool,
    l0_last_key: (u64, u32),
}

/// Plain thread-local front-end counters flushed to [`ConstantsCounters`] per submit and on drop.
#[derive(Debug, Default)]
struct LocalFrontCounters {
    looked: u64,
    kept: u64,
    read: u64,
    prestaged: u64,
    needs_unknown: u64,
    not_in_one_piece: u64,
    gpu_has_newer: u64,
    being_written: u64,
    order_unknown: u64,
    shadow_no_ovl: u64,
    shadow_full: u64,
    shadow_part: u64,
    shadow_ord_unk: u64,
    shadow_fb_prev_ep: u64,
    shadow_fb_min_seq: u64,
    shadow_fb_other: u64,
    l0_hits: u64,
    rd_changed: u64,
    rd_unchanged: u64,
    rd_diff_submit: u64,
    rd_prestage_ok: u64,
    rd_stamp0: u64,
    rd_consec_lt2: u64,
}

impl LocalFrontCounters {
    fn flush(&mut self, dst: &ConstantsCounters) {
        let add = |dst: &AtomicU64, src: &mut u64| {
            let n = *src;
            if n != 0 {
                *src = 0;
                dst.fetch_add(n, Ordering::Relaxed);
            }
        };
        add(&dst.looked, &mut self.looked);
        add(&dst.kept, &mut self.kept);
        add(&dst.read, &mut self.read);
        add(&dst.prestaged, &mut self.prestaged);
        add(&dst.needs_unknown, &mut self.needs_unknown);
        add(&dst.not_in_one_piece, &mut self.not_in_one_piece);
        add(&dst.gpu_has_newer, &mut self.gpu_has_newer);
        add(&dst.being_written, &mut self.being_written);
        add(&dst.order_unknown, &mut self.order_unknown);
        add(&dst.shadow_no_ovl, &mut self.shadow_no_ovl);
        add(&dst.shadow_full, &mut self.shadow_full);
        add(&dst.shadow_part, &mut self.shadow_part);
        add(&dst.shadow_ord_unk, &mut self.shadow_ord_unk);
        add(&dst.shadow_fb_prev_ep, &mut self.shadow_fb_prev_ep);
        add(&dst.shadow_fb_min_seq, &mut self.shadow_fb_min_seq);
        add(&dst.shadow_fb_other, &mut self.shadow_fb_other);
        let flush3f = |slot: usize, src: &mut u64| {
            let n = *src;
            if n != 0 {
                *src = 0;
                super::pipeline_queue::add_front_3f_diag(slot, n);
            }
        };
        flush3f(17, &mut self.l0_hits);
        flush3f(18, &mut self.rd_changed);
        flush3f(19, &mut self.rd_unchanged);
        flush3f(20, &mut self.rd_diff_submit);
        flush3f(21, &mut self.rd_prestage_ok);
        flush3f(22, &mut self.rd_stamp0);
        flush3f(25, &mut self.rd_consec_lt2);
    }
}

/// Mutable front-end state split from `shared` so lookups borrow `&ConstantsShared` without
/// cloning the `Arc` on every draw.
#[derive(Debug)]
struct TrackerState {
    /// Address space that `copies` are of.
    space: Option<u64>,
    /// Mapping generation `(gmmu, host)` that `copies` and negative `by_key` entries belong to.
    copies_mapping: (u64, u64),
    /// Persistent 256-entry direct-mapped `(va_page, phys_page)` TLB for `note_inline` single-page
    /// runs, invalidated whenever `inline_tlb_mapping` diverges from `memory.constants_mapping()`.
    inline_va_tlb: Box<[(u64, u64); 256]>,
    inline_tlb_mapping: (u64, u64),
    /// Bumped whenever `note_inline` overlays any `KeptWindow` or `forget_copies` runs so
    /// per-channel `LastDraw` whole-draw L0 caches invalidate in O(1).
    overlay_gen: u64,
    /// Throttled snapshot of `ConstantsShared::done` for `note_inline` (reloaded every 32 calls).
    cached_done: u64,
    note_inline_calls: u32,
    submit: u64,
    /// Bumped only when `note_inline` cannot resolve a batch run's single physical address.
    unknown_inline_gen: u64,
    next_id: u64,
    programs: FastMap<Programs, u32>,
    last_program: Option<(Programs, u32)>,
    /// Front-local lock-free mirror of `ConstantsShared::needs`, refreshed only when
    /// `ConstantsShared::needs_told` advances (never on steady-state shader program switches).
    local_needs: Vec<Option<Arc<DrawConstantNeeds>>>,
    local_needs_told: u64,
    copies: Vec<KeptWindow>,
    copied_bytes: usize,
    by_key: FastMap<WindowKey, u32>,
    /// Physical page -> dense `(copy_idx, page_start_off, page_end_off)` entries so `note_inline`
    /// filters non-overlapping cbuf windows in registers without touching `self.copies`.
    by_page: FastMap<u64, (u64, Vec<(u32, u16, u16)>)>,
    /// 1024-bit bloom filter over `by_page` keys so `note_inline` skips `FxHashMap::get` in O(1)
    /// for inline writes targeting pages without cached `KeptWindow`s.
    by_page_bloom: [u64; 16],
    /// 4 KiB physical pages -> bounded RO-arm hint attempt count (`1..=3`) emitted by
    /// `ConstantsTracker` to `gpu-back` (persists across `forget_copies()` so dynamic/shared pages
    /// never thrash while load-touched static pages can re-arm with exponential backoff).
    armed_pages_requested: FastMap<u64, u8>,
    pending: PendingWrites,
    scratch: Vec<u8>,
    front_counters: LocalFrontCounters,
}

impl Default for TrackerState {
    fn default() -> Self {
        Self {
            space: None,
            copies_mapping: (0, 0),
            inline_va_tlb: Box::new([(u64::MAX, 0); 256]),
            inline_tlb_mapping: (u64::MAX, u64::MAX),
            overlay_gen: 1,
            cached_done: 0,
            note_inline_calls: 0,
            submit: 0,
            unknown_inline_gen: 0,
            next_id: 0,
            programs: FastMap::default(),
            last_program: None,
            local_needs: Vec::new(),
            local_needs_told: 0,
            copies: Vec::new(),
            copied_bytes: 0,
            by_key: FastMap::default(),
            by_page: FastMap::default(),
            by_page_bloom: [0; 16],
            armed_pages_requested: FastMap::default(),
            pending: PendingWrites::default(),
            scratch: Vec::new(),
            front_counters: LocalFrontCounters::default(),
        }
    }
}

/// Keeps the constants of draws at the place of the stream where the front is.
#[derive(Debug, Default)]
pub struct ConstantsTracker {
    shared: Option<Arc<ConstantsShared>>,
    /// Per-channel draw binding state split from `state` so `look_up` borrows `&mut LastDraw`
    /// directly across `state.find` with zero stack-hoist copy and zero `Vec` take/restore.
    last_draw: Option<(u64, usize)>,
    draws: Vec<LastDraw>,
    state: TrackerState,
}

impl Drop for ConstantsTracker {
    fn drop(&mut self) {
        if let Some(shared) = self.shared.as_deref() {
            self.state.front_counters.flush(&shared.counters);
        }
    }
}

impl ConstantsTracker {
    /// Shaders that needs are kept for.
    const MAX_PROGRAMS: usize = 65536;
    const MAX_COPIES: usize = 16384;
    const MAX_COPIED_BYTES: usize = 64 << 20;
    const MAX_CHANNELS: usize = 16;
    /// Numbers of the front, apart from those that the data stage gives.
    const FIRST_ID: u64 = 1 << 62;

    /// Keeps constants if `shared` says so.
    #[must_use]
    pub fn new(shared: Arc<ConstantsShared>) -> Self {
        Self {
            shared: (shared.mode() != ConstantsAheadMode::Off).then_some(shared),
            last_draw: None,
            draws: Vec::new(),
            state: TrackerState {
                next_id: Self::FIRST_ID,
                ..TrackerState::default()
            },
        }
    }

    /// Whether it keeps any.
    #[must_use]
    pub const fn is_on(&self) -> bool {
        self.shared.is_some()
    }

    /// The guest may have written to memory since: a submit began, or it was waited for.
    pub fn begin_submit(&mut self, space: u64) {
        self.state.submit = self.state.submit.wrapping_add(1);
        if let Some(shared) = self.shared.as_deref() {
            self.state.front_counters.flush(&shared.counters);
            if self.state.space != Some(space) {
                self.state.forget_copies();
                self.state.space = Some(space);
            }
        }
    }

    /// The same without a new submit.
    pub fn note_guest_may_have_written(&mut self) {
        self.state.submit = self.state.submit.wrapping_add(1);
    }

    /// Inline constants pass at `seq`.
    pub fn note_inline(
        &mut self,
        batch: &InlineCbufBatch,
        seq: u64,
        memory: &mut impl ConstantsMemory,
    ) {
        let Some(shared) = self.shared.as_deref() else {
            return;
        };
        self.state.note_inline(batch, seq, shared, memory);
    }

    /// The constants of a draw with a state of its own.
    pub fn for_base(&mut self, base: &mut BackDrawBase, memory: &mut impl ConstantsMemory) {
        self.for_base_with_skip(base, false, memory);
    }

    /// Like [`Self::for_base`], optionally skipping speculative constant reads (e.g. when a
    /// clean `RenderCondition` already evaluates to false) while still keeping channel binding and
    /// program tracking synchronized for subsequent delta draws.
    pub fn for_base_with_skip(
        &mut self,
        base: &mut BackDrawBase,
        skip_lookup: bool,
        memory: &mut impl ConstantsMemory,
    ) {
        let Some(shared) = self.shared.as_deref() else {
            return;
        };
        let known = Programs::of(&base.state);
        let programs = self.state.resolve_program(known);
        let executor = base.state_epoch >> 40;
        let at = if let Some((cached_ex, idx)) = self.last_draw
            && cached_ex == executor
            && self.draws.get(idx).is_some_and(|d| d.executor == executor)
        {
            idx
        } else if let Some(idx) = self.draws.iter().position(|draw| draw.executor == executor) {
            self.last_draw = Some((executor, idx));
            idx
        } else {
            if self.draws.len() >= Self::MAX_CHANNELS {
                self.draws.clear();
                self.last_draw = None;
            }
            self.draws.push(LastDraw {
                executor,
                bound: Box::new([[None; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES]),
                bound_gen: 0,
                program_region: 0,
                bindless_cb_slot: 0,
                programs: None,
                copies: Vec::new(),
                l0_bound_gen: 0,
                l0_programs: 0,
                l0_submit: 0,
                l0_overlay_gen: 0,
                l0_mapping: (0, 0),
                l0_needs: None,
                l0_regions: [(u64::MAX, 0); 4],
                l0_oldest_prestage: None,
                l0_found: Vec::new(),
                l0_useful: 2,
                l0_hit_since_store: false,
                l0_last_key: (0, u32::MAX),
            });
            let idx = self.draws.len().saturating_sub(1);
            self.last_draw = Some((executor, idx));
            idx
        };
        let Some(draw) = self.draws.get_mut(at) else {
            return;
        };
        let const_buffers_gen = base.gens.const_buffers_gen;
        if const_buffers_gen == 0 || draw.bound_gen != const_buffers_gen {
            *draw.bound = *base.state.const_buffers;
            draw.bound_gen = const_buffers_gen;
            draw.l0_bound_gen = 0;
        }
        if draw.bindless_cb_slot != base.state.bindless_texture_cb_slot {
            draw.bindless_cb_slot = base.state.bindless_texture_cb_slot;
            draw.l0_bound_gen = 0;
        }
        draw.program_region = base.state.program_region.get();
        if draw.programs != programs {
            draw.l0_bound_gen = 0;
        }
        draw.programs = programs;
        if skip_lookup {
            base.ahead = None;
            return;
        }
        self.state
            .look_up(draw, base.state_epoch, &mut base.ahead, shared, memory);
    }

    /// The constants of a draw that tells the difference to the last one.
    pub fn for_delta(&mut self, delta: &mut BackDrawDelta, memory: &mut impl ConstantsMemory) {
        self.for_delta_with_skip(delta, false, memory);
    }

    /// Like [`Self::for_delta`], optionally skipping speculative constant reads while still
    /// applying channel binding and shader updates for subsequent draws.
    pub fn for_delta_with_skip(
        &mut self,
        delta: &mut BackDrawDelta,
        skip_lookup: bool,
        memory: &mut impl ConstantsMemory,
    ) {
        let Some(shared) = self.shared.as_deref() else {
            return;
        };
        let executor = delta.state_epoch >> 40;
        let at = if let Some((cached_ex, idx)) = self.last_draw
            && cached_ex == executor
            && self
                .draws
                .get(idx)
                .is_some_and(|draw| draw.executor == executor)
        {
            Some(idx)
        } else {
            let found = self
                .draws
                .iter()
                .position(|draw| draw.executor == executor);
            if let Some(idx) = found {
                self.last_draw = Some((executor, idx));
            }
            found
        };
        let Some(at) = at else {
            delta.ahead = None;
            return;
        };
        let Some(draw) = self.draws.get_mut(at) else {
            return;
        };
        if delta.shaders_changed {
            let known = Programs::of_delta(delta, draw.program_region);
            draw.programs = self.state.resolve_program(known);
            draw.l0_bound_gen = 0;
        }
        if !delta.const_buffer_updates.is_empty() {
            for &(stage, slot, binding) in &delta.const_buffer_updates {
                if let Some(slot) = (draw.bound.get_mut(usize::from(stage)))
                    .and_then(|slots| slots.get_mut(usize::from(slot)))
                {
                    *slot = binding;
                }
            }
            draw.bound_gen = delta.gens.const_buffers_gen;
            draw.l0_bound_gen = 0;
        }
        if skip_lookup {
            delta.ahead = None;
            return;
        }
        self.state
            .look_up(draw, delta.state_epoch, &mut delta.ahead, shared, memory);
    }
}

impl TrackerState {
    fn forget_copies(&mut self) {
        self.copies.clear();
        self.copied_bytes = 0;
        self.by_key.clear();
        self.by_page.clear();
        self.by_page_bloom = [0; 16];
        self.inline_va_tlb.fill((u64::MAX, 0));
        self.inline_tlb_mapping = (u64::MAX, u64::MAX);
        self.overlay_gen = self.overlay_gen.wrapping_add(1).max(1);
    }

    #[inline]
    fn by_page_bloom_mark(&mut self, page: u64) {
        let bit = usize::try_from((page ^ (page >> 10)) & 1023).unwrap_or(0);
        if let Some(word) = self.by_page_bloom.get_mut(bit >> 6) {
            *word |= 1_u64 << (bit & 63);
        }
    }

    #[inline]
    const fn page_line_mask_64(start: usize, end: usize) -> u64 {
        if start >= end {
            return 0;
        }
        let first = start >> 6;
        if first >= 64 {
            return 0;
        }
        let last_raw = end.saturating_sub(1) >> 6;
        let last = if last_raw >= 64 { 63 } else { last_raw };
        let count = last - first + 1;
        let bits = if count >= 64 {
            u64::MAX
        } else {
            (1_u64 << count) - 1
        };
        bits << first
    }

    #[inline]
    fn by_page_bloom_may_contain(&self, page: u64) -> bool {
        let bit = usize::try_from((page ^ (page >> 10)) & 1023).unwrap_or(0);
        self.by_page_bloom
            .get(bit >> 6)
            .is_some_and(|&word| (word & (1_u64 << (bit & 63))) != 0)
    }

    fn note_inline(
        &mut self,
        batch: &InlineCbufBatch,
        seq: u64,
        shared: &ConstantsShared,
        memory: &mut impl ConstantsMemory,
    ) {
        let cur_mapping = memory.constants_mapping();
        if self.inline_tlb_mapping != cur_mapping {
            self.inline_va_tlb.fill((u64::MAX, 0));
            self.inline_tlb_mapping = cur_mapping;
        }
        let calls = self.note_inline_calls;
        self.note_inline_calls = calls.wrapping_add(1);
        let done = if (calls & 31) == 0
            || self.pending.shadow_pages.len() >= PendingWrites::MAX_SHADOW_PAGES - 4
        {
            let fresh = shared.done.load(Ordering::Acquire);
            self.cached_done = fresh;
            self.pending.drop_done(fresh);
            fresh
        } else {
            self.cached_done
        };
        let has_by_page = !self.by_page.is_empty();
        let runs = batch.runs.as_slice();
        let mut idx = 0_usize;
        while let Some(&(va, at, len)) = runs.get(idx) {
            idx = idx.saturating_add(1);
            let Some(bytes) = at
                .checked_add(len)
                .and_then(|end| batch.bytes.get(at..end))
                .filter(|bytes| !bytes.is_empty())
            else {
                continue;
            };
            let va_page = va >> PAGE_SHIFT;
            let va_off = usize::try_from(va & ((1_u64 << PAGE_SHIFT) - 1)).unwrap_or(0);
            let single_va_page = va_off.saturating_add(bytes.len()) <= 4096;
            let tlb_slot = ((va_page ^ (va_page >> 8)) & 255) as usize;
            let mut phys = if single_va_page {
                let (tv, tp) = self.inline_va_tlb[tlb_slot];
                if tv == va_page {
                    (tp << PAGE_SHIFT) | (va_off as u64)
                } else {
                    let Some(p) = memory.constants_at(va, bytes.len() as u64) else {
                        self.pending.mark_unknown(seq);
                        self.submit = self.submit.wrapping_add(1);
                        self.unknown_inline_gen = self.unknown_inline_gen.wrapping_add(1);
                        continue;
                    };
                    if (p & ((1_u64 << PAGE_SHIFT) - 1)) == (va_off as u64) {
                        self.inline_va_tlb[tlb_slot] = (va_page, p >> PAGE_SHIFT);
                    }
                    p
                }
            } else {
                let Some(p) = memory.constants_at(va, bytes.len() as u64) else {
                    // It lands in several places, or nowhere.
                    self.pending.mark_unknown(seq);
                    self.submit = self.submit.wrapping_add(1);
                    self.unknown_inline_gen = self.unknown_inline_gen.wrapping_add(1);
                    continue;
                };
                p
            };
            let fits_one_page = single_va_page
                && (phys & ((1_u64 << PAGE_SHIFT) - 1)) == (va_off as u64);
            if fits_one_page {
                let page = phys >> PAGE_SHIFT;
                let page_base = page << PAGE_SHIFT;
                let by_page_entry = if has_by_page && self.by_page_bloom_may_contain(page) {
                    self.by_page
                        .get(&page)
                        .map(|(mask, indices)| (*mask, indices.as_slice()))
                } else {
                    None
                };
                let mut sp = self.pending.get_or_prepare_page_mut(seq, page, done);
                let w_tag = if sp.is_some() {
                    memory
                        .page_writes_around(page_base)
                        .filter(|&w| w != u64::MAX)
                        .unwrap_or(u64::MAX)
                } else {
                    u64::MAX
                };
                let mut pushed: u32 = 0;
                let mut cur_off = va_off;
                let mut cur_bytes = bytes;
                // Group consecutive single-page runs landing on the same VA/physical page so
                // `constants_at`, `by_page.get`, `page_writes_around`, and `shadow_pages.entry`
                // execute once per page.
                loop {
                    let cur_phys = page_base | (cur_off as u64);
                    let cur_end = cur_off.saturating_add(cur_bytes.len());
                    if let Some((page_mask, indices)) = by_page_entry
                        && (page_mask & Self::page_line_mask_64(cur_off, cur_end)) != 0
                    {
                        for &(copy_idx, c_start, c_end) in indices {
                            if cur_off < usize::from(c_end)
                                && usize::from(c_start) < cur_end
                                && let Some(copy) = self.copies.get_mut(copy_idx as usize)
                            {
                                if overlay(
                                    &mut copy.now,
                                    copy.phys,
                                    copy.key.read,
                                    cur_phys,
                                    cur_bytes,
                                ) {
                                    copy.changed = true;
                                    copy.clean_rereads = 0;
                                    copy.handed_found = None;
                                    copy.prestaged = None;
                                    self.overlay_gen = self.overlay_gen.wrapping_add(1).max(1);
                                }
                            }
                        }
                    }
                    if let Some(sp_ref) = sp.as_deref_mut() {
                        sp_ref.write_run(seq, cur_off, cur_bytes, w_tag, done);
                        pushed = pushed.saturating_add(1);
                    }
                    let mut next_found = None;
                    while let Some(&(next_va, next_at, next_len)) = runs.get(idx) {
                        if (next_va >> PAGE_SHIFT) != va_page {
                            break;
                        }
                        let Some(next_bytes) = next_at
                            .checked_add(next_len)
                            .and_then(|end| batch.bytes.get(next_at..end))
                            .filter(|b| !b.is_empty())
                        else {
                            idx = idx.saturating_add(1);
                            continue;
                        };
                        let next_off =
                            usize::try_from(next_va & ((1_u64 << PAGE_SHIFT) - 1)).unwrap_or(0);
                        if next_off.saturating_add(next_bytes.len()) > 4096 {
                            break;
                        }
                        idx = idx.saturating_add(1);
                        next_found = Some((next_off, next_bytes));
                        break;
                    }
                    let Some((next_off, next_bytes)) = next_found else {
                        break;
                    };
                    cur_off = next_off;
                    cur_bytes = next_bytes;
                }
                if pushed > 0 {
                    self.pending.pushes_since_sweep =
                        self.pending.pushes_since_sweep.saturating_add(pushed);
                }
                continue;
            }
            let mut rest = bytes;
            while !rest.is_empty() {
                let page = phys >> PAGE_SHIFT;
                let off = usize::try_from(phys & ((1_u64 << PAGE_SHIFT) - 1)).unwrap_or(0);
                let room = 4096_usize.saturating_sub(off);
                let (part, more) = rest.split_at(room.min(rest.len()));
                let part_end = off.saturating_add(part.len());
                if has_by_page
                    && self.by_page_bloom_may_contain(page)
                    && let Some((page_mask, indices)) = self.by_page.get(&page)
                    && (*page_mask & Self::page_line_mask_64(off, part_end)) != 0
                {
                    for &(copy_idx, c_start, c_end) in indices {
                        if off < usize::from(c_end)
                            && usize::from(c_start) < part_end
                            && let Some(copy) = self.copies.get_mut(copy_idx as usize)
                        {
                            if overlay(&mut copy.now, copy.phys, copy.key.read, phys, part) {
                                copy.changed = true;
                                copy.clean_rereads = 0;
                                copy.handed_found = None;
                                copy.prestaged = None;
                                self.overlay_gen = self.overlay_gen.wrapping_add(1).max(1);
                            }
                        }
                    }
                }
                let pw = memory.page_writes_around(phys);
                self.pending.push_single_page(seq, page, off, part, pw, done);
                phys = page.wrapping_add(1) << PAGE_SHIFT;
                rest = more;
            }
        }
    }

    /// Resolves `known` to its dense program index (using 1-slot L0 cache before `FastMap`).
    #[inline]
    fn resolve_program(&mut self, known: Programs) -> Option<u32> {
        if let Some((last_known, last_id)) = self.last_program
            && last_known == known
        {
            return Some(last_id);
        }
        let next = u32::try_from(self.programs.len()).unwrap_or(u32::MAX);
        let id = match self.programs.get(&known) {
            Some(&number) => Some(number),
            None if self.programs.len() < ConstantsTracker::MAX_PROGRAMS => {
                self.programs.insert(known, next);
                Some(next)
            }
            None => None,
        };
        if let Some(num) = id {
            self.last_program = Some((known, num));
        }
        id
    }

    fn look_up(
        &mut self,
        draw: &mut LastDraw,
        state_epoch: u64,
        out: &mut Option<Box<ConstantsAhead>>,
        shared: &ConstantsShared,
        memory: &mut impl ConstantsMemory,
    ) {
        // Without a number the next draw cannot say which one it differs from.
        let Some(programs) = draw.programs.filter(|_| state_epoch != 0) else {
            *out = None;
            return;
        };
        let told = shared.needs_told.load(Ordering::Acquire);
        if self.local_needs_told != told {
            shared.sync_needs_into(&mut self.local_needs);
            self.local_needs_told = told;
        }
        let ahead = out.get_or_insert_default();
        ahead.programs = programs;
        ahead.mapping = memory.constants_mapping();
        if !ahead.found.is_empty() {
            ahead.found.clear();
        }
        let local_src = self
            .local_needs
            .get(programs as usize)
            .and_then(Option::as_ref);
        match (&mut ahead.needs, local_src) {
            (Some(cur), Some(want)) if Arc::ptr_eq(cur, want) => {}
            (dst, Some(want)) => *dst = Some(Arc::clone(want)),
            (dst, None) => *dst = None,
        }
        let Some(needs) = ahead.needs.as_ref() else {
            self.front_counters.needs_unknown =
                self.front_counters.needs_unknown.saturating_add(1);
            return;
        };
        let win_len = needs.windows.len();
        ahead.found.reserve(win_len);
        if draw.bound_gen != 0
            && draw.l0_bound_gen == draw.bound_gen
            && draw.l0_programs == programs
            && draw.l0_submit == self.submit
            && draw.l0_overlay_gen == self.overlay_gen
            && draw.l0_mapping == ahead.mapping
            && draw.l0_found.len() == win_len
            && draw.l0_needs.as_ref().is_some_and(|n| Arc::ptr_eq(n, needs))
            && draw
                .l0_oldest_prestage
                .is_none_or(|(r, p)| memory.prestage_is_live(r, p))
        {
            let regs_ok = draw
                .l0_regions
                .iter()
                .all(|&(pa, w)| pa == u64::MAX || memory.writes_around(pa) == Some(w));
            if regs_ok {
                ahead.found.extend(draw.l0_found.iter().cloned());
                draw.l0_hit_since_store = true;
                draw.l0_useful = 3;
                self.front_counters.l0_hits = self.front_counters.l0_hits.saturating_add(1);
                self.front_counters.looked =
                    self.front_counters.looked.saturating_add(win_len as u64);
                self.front_counters.kept = self.front_counters.kept.saturating_add(win_len as u64);
                return;
            }
        }
        // Drop stale L0 `Arc<FoundConstants>` refs before `find()` so `Arc::get_mut` can reuse
        // single-owner `PreStaged` `FoundConstants` allocations in place across submits.
        if !draw.l0_found.is_empty() {
            if !draw.l0_hit_since_store {
                draw.l0_useful = draw.l0_useful.saturating_sub(1);
            }
            draw.l0_found.clear();
            draw.l0_oldest_prestage = None;
            draw.l0_bound_gen = 0;
        }
        let l0_key = (draw.bound_gen, programs);
        let want_l0 = draw.bound_gen != 0
            && win_len > 0
            && (draw.l0_useful > 0 || draw.l0_last_key == l0_key);
        draw.l0_last_key = l0_key;
        if draw.copies.len() != win_len {
            draw.copies.resize(win_len, u32::MAX);
        }
        if self.copies_mapping != ahead.mapping {
            if !self.copies.is_empty() || !self.by_key.is_empty() {
                self.forget_copies();
            }
            self.copies_mapping = ahead.mapping;
        }
        let mut last_region: (u64, Option<u64>, Option<u64>) = (u64::MAX, None, None);
        let mut cached_done: Option<u64> = None;
        self.front_counters.looked = self.front_counters.looked.saturating_add(win_len as u64);
        let bound_ref = &*draw.bound;
        let zero_past = needs.is_zero_past_range;
        let prestage_mode_on = shared.mode() == ConstantsAheadMode::On;
        let gpu_only_mask = needs.gpu_only_mask;
        let bindless_stage_mask = needs.bindless_stage_mask;
        let bindless_cb_slot = draw.bindless_cb_slot;
        let mut can_cache_l0 = want_l0;
        let mut l0_regions = [(u64::MAX, 0_u64); 4];
        let mut l0_oldest_prestage: Option<(u16, u64)> = None;
        for (win_idx, (window, copy)) in needs.windows.iter().zip(&mut draw.copies).enumerate() {
            let win_bit = u32::try_from(win_idx)
                .ok()
                .and_then(|i| 1_u32.checked_shl(i))
                .unwrap_or(0);
            let allow_prestage = prestage_mode_on
                && (gpu_only_mask & win_bit) != 0
                && ((bindless_stage_mask & win_bit) == 0
                    || u32::from(window.slot) != bindless_cb_slot);
            let found = if let Some(b) = bound_ref
                .get(usize::from(window.group))
                .and_then(|slots| slots.get(usize::from(window.slot)).copied().flatten())
                && b.address.get() != 0
                && b.size > 0
            {
                let (read, len) = window.lens(b.size, zero_past);
                let key = WindowKey {
                    va: b.address.get(),
                    read,
                    len,
                };
                self.find(
                    key,
                    copy,
                    allow_prestage,
                    &mut last_region,
                    &mut cached_done,
                    shared,
                    memory,
                )
            } else {
                self.front_counters.not_in_one_piece =
                    self.front_counters.not_in_one_piece.saturating_add(1);
                None
            };
            if can_cache_l0 {
                if let Some(ref f) = found
                    && !f.request_arm_ro
                {
                    if let Some((r_id, pos_abs, _, _)) = f.bytes.as_pre_staged() {
                        l0_oldest_prestage = match l0_oldest_prestage {
                            None => Some((r_id, pos_abs)),
                            Some((prev_r, prev_p)) if prev_r == r_id => {
                                Some((r_id, prev_p.min(pos_abs)))
                            }
                            Some(_) => {
                                can_cache_l0 = false;
                                None
                            }
                        };
                    }
                    let reg = f.phys >> PART_SHIFT;
                    let mut placed = false;
                    for slot in &mut l0_regions {
                        if slot.0 == u64::MAX {
                            *slot = (f.phys, f.writes);
                            placed = true;
                            break;
                        }
                        if (slot.0 >> PART_SHIFT) == reg {
                            if slot.1 != f.writes {
                                can_cache_l0 = false;
                            }
                            placed = true;
                            break;
                        }
                    }
                    if !placed {
                        can_cache_l0 = false;
                    }
                } else {
                    can_cache_l0 = false;
                }
            }
            ahead.found.push(found);
        }
        if can_cache_l0 {
            draw.l0_bound_gen = draw.bound_gen;
            draw.l0_programs = programs;
            draw.l0_submit = self.submit;
            draw.l0_overlay_gen = self.overlay_gen;
            draw.l0_mapping = ahead.mapping;
            match (&mut draw.l0_needs, ahead.needs.as_ref()) {
                (Some(dst), Some(src)) if Arc::ptr_eq(dst, src) => {}
                (dst, Some(src)) => *dst = Some(Arc::clone(src)),
                (dst, None) => *dst = None,
            }
            draw.l0_regions = l0_regions;
            draw.l0_oldest_prestage = l0_oldest_prestage;
            draw.l0_found.clear();
            draw.l0_found.extend(ahead.found.iter().cloned());
            draw.l0_hit_since_store = false;
        } else {
            draw.l0_bound_gen = 0;
            draw.l0_oldest_prestage = None;
        }
    }

    const NOT_IN_ONE_PIECE: u32 = u32::MAX - 1;

    #[expect(
        clippy::too_many_arguments,
        reason = "per-draw region-epoch and done caches avoid repeated atomic loads across windows"
    )]
    fn find(
        &mut self,
        key: WindowKey,
        at: &mut u32,
        allow_prestage: bool,
        last_region: &mut (u64, Option<u64>, Option<u64>),
        cached_done: &mut Option<u64>,
        shared: &ConstantsShared,
        memory: &mut impl ConstantsMemory,
    ) -> Option<Arc<FoundConstants>> {
        // Ultra-fast single-lookup hit path for the dominant case (`*at` matches, same submit,
        // region epoch clean, cached `handed_found` ready): avoids double `self.copies` indexing.
        if let Some(copy) = self.copies.get(*at as usize)
            && copy.key == key
        {
            let prestaged_ok = match copy.prestaged {
                None => true,
                Some((r_id, pos_abs, _)) => allow_prestage && memory.prestage_is_live(r_id, pos_abs),
            };
            if copy.submit == self.submit
                && !copy.changed
                && prestaged_ok
                && let Some(ref arc) = copy.handed_found
            {
                let reg = copy.phys >> PART_SHIFT;
                let writes_now = if last_region.0 == reg {
                    last_region.1
                } else {
                    let w = memory.writes_around(copy.phys);
                    *last_region = (reg, w, None);
                    w
                };
                if writes_now == Some(copy.writes) {
                    self.front_counters.kept = self.front_counters.kept.saturating_add(1);
                    return Some(Arc::clone(arc));
                }
            }
        } else {
            *at = match self.by_key.get(&key) {
                Some(&Self::NOT_IN_ONE_PIECE) => {
                    self.front_counters.not_in_one_piece =
                        self.front_counters.not_in_one_piece.saturating_add(1);
                    return None;
                }
                Some(&known) => known,
                None => self.add(key, memory)?,
            };
        }
        let copy = self.copies.get_mut(*at as usize)?;
        let same_submit = copy.submit == self.submit;
        let prestaged_ok = match copy.prestaged {
            None => true,
            Some((r_id, pos_abs, _)) => allow_prestage && memory.prestage_is_live(r_id, pos_abs),
        };
        let can_reuse_across_submit = if !prestaged_ok {
            false
        } else if same_submit {
            true
        } else if let Some(saved_armed) = copy.armed_reg_epoch
            && copy.unknown_inline_gen == self.unknown_inline_gen
        {
            let reg = copy.phys >> PART_SHIFT;
            let armed_now = if last_region.0 == reg {
                if last_region.2.is_none() {
                    last_region.2 = memory.armed_around(copy.phys);
                }
                last_region.2
            } else {
                let w = memory.writes_around(copy.phys);
                let a = memory.armed_around(copy.phys);
                *last_region = (reg, w, a);
                a
            };
            let pages_still_ro = memory.all_pages_armed_ro(copy.phys, u64::from(copy.key.read));
            if pages_still_ro && armed_now == Some(saved_armed) {
                true
            } else if pages_still_ro
                && copy.ni_page_count > 0
                && copy
                    .ni_page_fines
                    .get(..usize::from(copy.ni_page_count).min(copy.ni_page_fines.len()))
                    .is_some_and(|fines| {
                        memory.page_non_inline_epochs_match(copy.phys, copy.ni_wide_epoch, fines)
                    })
            {
                // Every page of this window was RO-armed at capture, is still RO-armed now, and
                // its per-4 KiB-page non-inline write epochs did not move (any CPU write fault
                // would have bumped the page bucket). Rescue the 2 MiB region collision without
                // re-reading guest RAM.
                copy.armed_reg_epoch = armed_now;
                true
            } else {
                false
            }
        } else {
            false
        };
        let is_as_it_was = if can_reuse_across_submit {
            let reg = copy.phys >> PART_SHIFT;
            let writes_now = if last_region.0 == reg {
                last_region.1
            } else {
                let w = memory.writes_around(copy.phys);
                *last_region = (reg, w, None);
                w
            };
            if writes_now == Some(copy.writes) {
                if !same_submit {
                    copy.submit = self.submit;
                }
                if !copy.changed
                    && let Some(ref arc) = copy.handed_found
                {
                    self.front_counters.kept = self.front_counters.kept.saturating_add(1);
                    return Some(Arc::clone(arc));
                }
                true
            } else {
                let matched = if copy.ni_page_count > 0 {
                    let count = usize::from(copy.ni_page_count).min(copy.ni_page_fines.len());
                    copy.ni_page_fines.get(..count).is_some_and(|fines| {
                        memory.page_non_inline_epochs_match(copy.phys, copy.ni_wide_epoch, fines)
                    })
                } else {
                    false
                };
                if matched && let Some(w) = writes_now {
                    // `writes_now` was loaded before the per-page check, and `HostMemory` updates
                    // `non_inline_page_buckets`/`wide` before `non_inline_region_write_epochs`:
                    // refreshing `copy.writes` turns subsequent draws on both `gpu-front` and
                    // `gpu-back` into O(1) region-epoch hits while letting `Arc::get_mut` below
                    // update `copy.handed_found` in place when unshared.
                    copy.writes = w;
                    if !same_submit {
                        copy.submit = self.submit;
                    }
                }
                matched
            }
        } else {
            false
        };
        if is_as_it_was {
            self.front_counters.kept = self.front_counters.kept.saturating_add(1);
        } else {
            self.read(*at, allow_prestage, last_region, cached_done, shared, memory)?;
        }
        let copy = self.copies.get_mut(*at as usize)?;
        let ni_wide = copy.ni_wide_epoch;
        let ni_fines = copy.ni_page_fines;
        let ni_count = copy.ni_page_count;
        if let Some((ring_id, pos_abs, phys_off)) = copy.prestaged {
            let staged = ConstBytes::pre_staged(ring_id, pos_abs, phys_off, key.len);
            if let Some(ref mut arc) = copy.handed_found
                && let Some(inner) = Arc::get_mut(arc)
            {
                inner.writes = copy.writes;
                inner.id = 0;
                inner.ni_wide_epoch = ni_wide;
                inner.ni_page_count = ni_count;
                inner.request_arm_ro = false;
                inner.ni_page_fines = ni_fines;
                inner.bytes = staged;
                return Some(Arc::clone(arc));
            }
            let arc = Arc::new(FoundConstants {
                phys: copy.phys,
                writes: copy.writes,
                va: key.va,
                id: 0,
                read: key.read,
                bytes_len: key.len,
                ni_wide_epoch: ni_wide,
                ni_page_count: ni_count,
                request_arm_ro: false,
                ni_page_fines: ni_fines,
                bytes: staged,
            });
            copy.handed_found = Some(Arc::clone(&arc));
            return Some(arc);
        }
        let mut bytes_rebuilt = false;
        if copy.changed || copy.handed.is_none() {
            copy.changed = false;
            let is_same = |(bytes, _): &(ConstBytes, u64)| bytes.as_slice() == copy.now;
            if !copy.handed.as_ref().is_some_and(is_same) {
                self.next_id = self.next_id.wrapping_add(1);
                copy.handed = Some((ConstBytes::from_slice(&copy.now), self.next_id));
                copy.handed_found = None;
                bytes_rebuilt = true;
            }
        }
        if copy.pending_arm_ro {
            copy.pending_arm_ro = false;
            let (bytes, id) = copy.handed.as_ref()?;
            let bytes_len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
            return Some(Arc::new(FoundConstants {
                phys: copy.phys,
                writes: copy.writes,
                va: key.va,
                id: *id,
                read: key.read,
                bytes_len,
                ni_wide_epoch: ni_wide,
                ni_page_count: ni_count,
                request_arm_ro: true,
                ni_page_fines: ni_fines,
                bytes: bytes.clone(),
            }));
        }
        if !bytes_rebuilt
            && let Some(ref mut arc) = copy.handed_found
        {
            let fines_match = ni_count > 0
                && arc.ni_page_count == ni_count
                && arc.ni_wide_epoch == ni_wide
                && {
                    let n = usize::from(ni_count).min(ni_fines.len());
                    arc.ni_page_fines.get(..n) == ni_fines.get(..n)
                };
            if arc.writes == copy.writes && (ni_count == 0 && arc.ni_page_count == 0 || fines_match) {
                return Some(Arc::clone(arc));
            }
            if let Some(inner) = Arc::get_mut(arc) {
                inner.writes = copy.writes;
                inner.ni_wide_epoch = ni_wide;
                inner.ni_page_fines = ni_fines;
                inner.ni_page_count = ni_count;
                return Some(Arc::clone(arc));
            }
            // When `arc` is still referenced by in-flight draws on `gpu-back` and the per-4KiB-page
            // fine non-inline epochs still match (only an unrelated page in the same 2 MiB region
            // bumped `copy.writes`), reuse the existing `Arc<FoundConstants>` with zero heap
            // allocation — `verify_constants_ahead_batch` validates `ni_page_fines` in O(1).
            if fines_match {
                return Some(Arc::clone(arc));
            }
        }
        let (bytes, id) = copy.handed.as_ref()?;
        let bytes_len = u32::try_from(bytes.len()).unwrap_or(u32::MAX);
        let arc = Arc::new(FoundConstants {
            phys: copy.phys,
            writes: copy.writes,
            va: key.va,
            id: *id,
            read: key.read,
            bytes_len,
            ni_wide_epoch: ni_wide,
            ni_page_count: ni_count,
            request_arm_ro: false,
            ni_page_fines: ni_fines,
            bytes: bytes.clone(),
        });
        copy.handed_found = Some(Arc::clone(&arc));
        Some(arc)
    }

    /// A copy that is yet to be read.
    fn add(&mut self, key: WindowKey, memory: &mut impl ConstantsMemory) -> Option<u32> {
        let len = u64::from(key.read);
        let phys = memory.constants_at(key.va, len).filter(|&phys| {
            // The writes around it have one count only.
            phys >> PART_SHIFT == phys.saturating_add(len.saturating_sub(1)) >> PART_SHIFT
        });
        let Some(phys) = phys else {
            self.front_counters.not_in_one_piece =
                self.front_counters.not_in_one_piece.saturating_add(1);
            if self.by_key.len() < ConstantsTracker::MAX_COPIES * 2 {
                self.by_key.insert(key, Self::NOT_IN_ONE_PIECE);
            }
            return None;
        };
        let size = usize::try_from(key.len.max(key.read)).ok()?;
        if self.copies.len() >= ConstantsTracker::MAX_COPIES
            || self.copied_bytes.saturating_add(size) > ConstantsTracker::MAX_COPIED_BYTES
        {
            self.forget_copies();
        }
        let number = u32::try_from(self.copies.len()).ok()?;
        self.copied_bytes = self.copied_bytes.saturating_add(size);
        self.copies.push(KeptWindow {
            key,
            phys,
            submit: self.submit.wrapping_sub(1),
            writes: 0,
            armed_reg_epoch: None,
            unknown_inline_gen: 0,
            ni_wide_epoch: 0,
            ni_page_fines: [0; 16],
            ni_page_count: 0,
            clean_rereads: 0,
            consecutive_changes: 0,
            pending_arm_ro: false,
            prestaged: None,
            now: vec![0; usize::try_from(key.len).ok()?],
            handed: None,
            handed_found: None,
            changed: true,
        });
        self.by_key.insert(key, number);
        let read_end = phys.saturating_add(u64::from(key.read));
        let last = phys.saturating_add(len.saturating_sub(1));
        for page in (phys >> PAGE_SHIFT)..=(last >> PAGE_SHIFT) {
            let page_base = page << PAGE_SHIFT;
            let page_end = page_base.saturating_add(4096);
            let s_off = u16::try_from(phys.max(page_base).saturating_sub(page_base)).unwrap_or(0);
            let e_off =
                u16::try_from(read_end.min(page_end).saturating_sub(page_base)).unwrap_or(4096);
            if s_off < e_off {
                self.by_page_bloom_mark(page);
                let entry = self.by_page.entry(page).or_insert_with(|| (0, Vec::new()));
                entry.0 |= Self::page_line_mask_64(usize::from(s_off), usize::from(e_off));
                entry.1.push((number, s_off, e_off));
            }
        }
        Some(number)
    }

    /// Reads the bytes of a copy as they will be when the data stage is where the front is now.
    #[expect(
        clippy::too_many_arguments,
        reason = "reuses caller region/done caches and direct pre-staging eligibility flag"
    )]
    fn read(
        &mut self,
        at: u32,
        allow_prestage: bool,
        last_region: &mut (u64, Option<u64>, Option<u64>),
        cached_done: &mut Option<u64>,
        shared: &ConstantsShared,
        memory: &mut impl ConstantsMemory,
    ) -> Option<()> {
        let copy = self.copies.get_mut(at as usize)?;
        let (phys, len) = (copy.phys, u64::from(copy.key.read));
        let had_prior = copy.handed.is_some() || copy.prestaged.is_some();
        let was_diff_submit = copy.submit != self.submit && had_prior;
        let stamp_state = memory.pages_stamp_state(phys, len);
        if was_diff_submit {
            self.front_counters.rd_diff_submit =
                self.front_counters.rd_diff_submit.saturating_add(1);
        }
        if stamp_state == 0 {
            self.front_counters.rd_stamp0 = self.front_counters.rd_stamp0.saturating_add(1);
        }
        let armed_before = stamp_state == 2;
        let armed_reg_before = if armed_before {
            memory.armed_around(phys)
        } else {
            None
        };
        // Whoever counts a write later than this look has the data stage refuse the bytes.
        let told = memory.writes_told();
        let writes = memory.writes_around(phys)?;
        *last_region = (phys >> PART_SHIFT, Some(writes), armed_reg_before);
        let mut ni_page_fines = [0_u32; 16];
        let (ni_wide_epoch, ni_page_count) =
            memory.page_non_inline_epochs_for(phys, len, &mut ni_page_fines);
        if memory.writes_begun() != told {
            self.front_counters.being_written =
                self.front_counters.being_written.saturating_add(1);
            return None;
        }
        // `stamp_state >= 1` proves `PAGE_STAMP_GPU_DIRTY_BIT == 0` across 1..=16 pages so
        // clean windows skip `gpu_has_newer`; `gpu-back` still verifies authoritatively.
        if stamp_state == 0 && memory.gpu_has_newer(phys, len) {
            self.front_counters.gpu_has_newer =
                self.front_counters.gpu_has_newer.saturating_add(1);
            return None;
        }
        let mut done = *cached_done.get_or_insert_with(|| shared.done.load(Ordering::Acquire));
        let mut q = self.pending.try_shadow_query(
            phys,
            len,
            done,
            writes,
            ni_wide_epoch,
            &ni_page_fines,
            ni_page_count,
            memory,
        );
        if matches!(q, ShadowQuery::Fallback(_) | ShadowQuery::OrderUnknown) {
            let fresh_done = shared.done.load(Ordering::Acquire);
            if fresh_done != done {
                done = fresh_done;
                *cached_done = Some(done);
                q = self.pending.try_shadow_query(
                    phys,
                    len,
                    done,
                    writes,
                    ni_wide_epoch,
                    &ni_page_fines,
                    ni_page_count,
                    memory,
                );
            }
        }
        let read = usize::try_from(copy.key.read).ok()?.min(copy.now.len());
        let full_len = usize::try_from(copy.key.len).ok()?;
        let prestage_eligible = allow_prestage && full_len >= 16;
        match q {
            ShadowQuery::NoOverlap => {
                self.front_counters.shadow_no_ovl =
                    self.front_counters.shadow_no_ovl.saturating_add(1);
                let changed = if let Some(c) =
                    memory.read_constants_if_changed(phys, copy.now.get_mut(..read)?)
                {
                    self.front_counters.read = self.front_counters.read.saturating_add(1);
                    c
                } else {
                    self.scratch.resize(read, 0);
                    if !memory.read_constants(phys, &mut self.scratch) {
                        self.front_counters.not_in_one_piece =
                            self.front_counters.not_in_one_piece.saturating_add(1);
                        return None;
                    }
                    self.front_counters.read = self.front_counters.read.saturating_add(1);
                    let now = copy.now.get_mut(..read)?;
                    if *now != *self.scratch {
                        now.copy_from_slice(&self.scratch);
                        true
                    } else {
                        false
                    }
                };
                if changed {
                    self.front_counters.rd_changed =
                        self.front_counters.rd_changed.saturating_add(1);
                    if prestage_eligible {
                        self.front_counters.rd_prestage_ok =
                            self.front_counters.rd_prestage_ok.saturating_add(1);
                    }
                    copy.clean_rereads = 0;
                    if had_prior {
                        copy.consecutive_changes = copy.consecutive_changes.saturating_add(1);
                    }
                    if prestage_eligible && copy.consecutive_changes < 2 {
                        self.front_counters.rd_consec_lt2 =
                            self.front_counters.rd_consec_lt2.saturating_add(1);
                    }
                    if prestage_eligible
                        && copy.consecutive_changes >= 2
                        && let Some(staged) = memory.try_prestage_slice(&copy.now)
                    {
                        copy.prestaged = Some(staged);
                        copy.changed = false;
                        self.front_counters.prestaged =
                            self.front_counters.prestaged.saturating_add(1);
                    } else {
                        copy.prestaged = None;
                        copy.changed = true;
                    }
                } else {
                    self.front_counters.rd_unchanged =
                        self.front_counters.rd_unchanged.saturating_add(1);
                    if was_diff_submit {
                        copy.clean_rereads = copy.clean_rereads.saturating_add(1);
                    }
                    // Keep `consecutive_changes` warm across intra-frame unchanged rereads so
                    // per-frame dynamic UBOs still graduate to direct Vulkan ring pre-staging
                    // instead of allocating CPU `Arc<[u8]>` on every frame's first submit.
                    if copy.clean_rereads >= 48 {
                        copy.consecutive_changes = 0;
                    }
                    // Preserve a live pre-staged UBO ring slot on unchanged cross-submit rereads
                    // (avoiding CPU `Arc<[u8]>` allocation + `vk-worker` re-upload within the same
                    // frame); only demote once expired, disallowed, or genuinely static (`>= 64`).
                    if let Some((r_id, pos_abs, _)) = copy.prestaged
                        && (!allow_prestage
                            || copy.clean_rereads >= 64
                            || !memory.prestage_is_live(r_id, pos_abs))
                    {
                        copy.prestaged = None;
                        copy.changed = true;
                        copy.handed_found = None;
                    }
                    if was_diff_submit && stamp_state == 1 && len > 0 {
                        let threshold_hit = matches!(copy.clean_rereads, 64 | 256 | 1024);
                        if threshold_hit {
                            let p0 = phys >> PAGE_SHIFT;
                            let p1 = phys.saturating_add(len.saturating_sub(1)) >> PAGE_SHIFT;
                            let max_attempt: u8 = match copy.clean_rereads {
                                64 => 0,
                                256 => 1,
                                _ => 2,
                            };
                            if self.armed_pages_requested.len() < 8_192
                                && (p0..=p1).any(|pg| {
                                    self.armed_pages_requested.get(&pg).copied().unwrap_or(0)
                                        <= max_attempt
                                })
                            {
                                for pg in p0..=p1 {
                                    let entry = self.armed_pages_requested.entry(pg).or_insert(0);
                                    if *entry <= max_attempt {
                                        *entry = max_attempt.saturating_add(1);
                                    }
                                }
                                copy.pending_arm_ro = true;
                            }
                        }
                    }
                }
                copy.submit = self.submit;
                copy.writes = writes;
                copy.armed_reg_epoch = if copy.prestaged.is_some() {
                    None
                } else {
                    armed_reg_before.filter(|_| {
                        memory.armed_around(phys) == armed_reg_before
                            && memory.all_pages_armed_ro(phys, len)
                    })
                };
                copy.unknown_inline_gen = self.unknown_inline_gen;
                copy.ni_wide_epoch = ni_wide_epoch;
                copy.ni_page_fines = ni_page_fines;
                copy.ni_page_count = ni_page_count;
                return Some(());
            }
            ShadowQuery::FullShadow => {
                self.front_counters.shadow_full =
                    self.front_counters.shadow_full.saturating_add(1);
                self.front_counters.read = self.front_counters.read.saturating_add(1);
                let shadow_changed =
                    self.pending.copy_full_shadow_into(phys, copy.now.get_mut(..read)?);
                if shadow_changed {
                    copy.clean_rereads = 0;
                    if had_prior {
                        copy.consecutive_changes = copy.consecutive_changes.saturating_add(1);
                    }
                    if prestage_eligible
                        && copy.consecutive_changes >= 2
                        && let Some(staged) = memory.try_prestage_slice(&copy.now)
                    {
                        copy.prestaged = Some(staged);
                        copy.changed = false;
                        self.front_counters.prestaged =
                            self.front_counters.prestaged.saturating_add(1);
                    } else {
                        copy.prestaged = None;
                        copy.changed = true;
                    }
                } else {
                    if was_diff_submit {
                        copy.clean_rereads = copy.clean_rereads.saturating_add(1);
                    }
                    if copy.clean_rereads >= 48 {
                        copy.consecutive_changes = 0;
                    }
                    if let Some((r_id, pos_abs, _)) = copy.prestaged
                        && (!allow_prestage
                            || copy.clean_rereads >= 64
                            || !memory.prestage_is_live(r_id, pos_abs))
                    {
                        copy.prestaged = None;
                        copy.changed = true;
                        copy.handed_found = None;
                    }
                }
                copy.submit = self.submit;
                copy.writes = writes;
                copy.armed_reg_epoch = if copy.prestaged.is_some() {
                    None
                } else {
                    armed_reg_before.filter(|_| {
                        memory.armed_around(phys) == armed_reg_before
                            && memory.all_pages_armed_ro(phys, len)
                    })
                };
                copy.unknown_inline_gen = self.unknown_inline_gen;
                copy.ni_wide_epoch = ni_wide_epoch;
                copy.ni_page_fines = ni_page_fines;
                copy.ni_page_count = ni_page_count;
                return Some(());
            }
            ShadowQuery::PartialShadow => {
                self.front_counters.shadow_part =
                    self.front_counters.shadow_part.saturating_add(1);
                self.scratch.resize(read, 0);
                if !memory.read_constants(phys, &mut self.scratch) {
                    self.front_counters.not_in_one_piece =
                        self.front_counters.not_in_one_piece.saturating_add(1);
                    return None;
                }
                self.pending.overlay_partial_shadow_into(
                    phys,
                    done,
                    ni_wide_epoch,
                    &ni_page_fines,
                    ni_page_count,
                    memory,
                    &mut self.scratch,
                );
                self.front_counters.read = self.front_counters.read.saturating_add(1);
                let now = copy.now.get_mut(..read)?;
                if *now != *self.scratch {
                    now.copy_from_slice(&self.scratch);
                    copy.clean_rereads = 0;
                    if had_prior {
                        copy.consecutive_changes = copy.consecutive_changes.saturating_add(1);
                    }
                    if prestage_eligible
                        && copy.consecutive_changes >= 2
                        && let Some(staged) = memory.try_prestage_slice(&copy.now)
                    {
                        copy.prestaged = Some(staged);
                        copy.changed = false;
                        self.front_counters.prestaged =
                            self.front_counters.prestaged.saturating_add(1);
                    } else {
                        copy.prestaged = None;
                        copy.changed = true;
                    }
                } else {
                    if was_diff_submit {
                        copy.clean_rereads = copy.clean_rereads.saturating_add(1);
                    }
                    if copy.clean_rereads >= 48 {
                        copy.consecutive_changes = 0;
                    }
                    if let Some((r_id, pos_abs, _)) = copy.prestaged
                        && (!allow_prestage
                            || copy.clean_rereads >= 64
                            || !memory.prestage_is_live(r_id, pos_abs))
                    {
                        copy.prestaged = None;
                        copy.changed = true;
                        copy.handed_found = None;
                    }
                }
                copy.submit = self.submit;
                copy.writes = writes;
                copy.armed_reg_epoch = if copy.prestaged.is_some() {
                    None
                } else {
                    armed_reg_before.filter(|_| {
                        memory.armed_around(phys) == armed_reg_before
                            && memory.all_pages_armed_ro(phys, len)
                    })
                };
                copy.unknown_inline_gen = self.unknown_inline_gen;
                copy.ni_wide_epoch = ni_wide_epoch;
                copy.ni_page_fines = ni_page_fines;
                copy.ni_page_count = ni_page_count;
                return Some(());
            }
            ShadowQuery::OrderUnknown => {
                self.front_counters.shadow_ord_unk =
                    self.front_counters.shadow_ord_unk.saturating_add(1);
                self.front_counters.order_unknown =
                    self.front_counters.order_unknown.saturating_add(1);
                return None;
            }
            ShadowQuery::Fallback(reason) => {
                match reason {
                    FallbackReason::PrevEpoch => {
                        self.front_counters.shadow_fb_prev_ep =
                            self.front_counters.shadow_fb_prev_ep.saturating_add(1);
                    }
                    FallbackReason::MinSeq => {
                        self.front_counters.shadow_fb_min_seq =
                            self.front_counters.shadow_fb_min_seq.saturating_add(1);
                    }
                    FallbackReason::Other => {
                        self.front_counters.shadow_fb_other =
                            self.front_counters.shadow_fb_other.saturating_add(1);
                    }
                }
                self.front_counters.order_unknown =
                    self.front_counters.order_unknown.saturating_add(1);
                return None;
            }
        }
    }
}

#[cfg(test)]
#[expect(
    clippy::arithmetic_side_effects,
    reason = "a test may stop where a place lies outside of its memory"
)]
mod tests {
    use super::*;

    /// Memory of the guest at the addresses that the GPU uses plus `offset`.
    struct Memory {
        bytes: Vec<u8>,
        offset: u64,
        mapping: u64,
        writes: u64,
        begun: u64,
        gpu_has: bool,
        reads: usize,
    }

    impl Memory {
        fn new() -> Self {
            Self {
                bytes: vec![0; 0x40_0000],
                offset: 0,
                mapping: 1,
                writes: 0,
                begun: 0,
                gpu_has: false,
                reads: 0,
            }
        }

        fn write(&mut self, phys: u64, bytes: &[u8]) {
            let at = usize::try_from(phys).unwrap();
            self.bytes[at..at + bytes.len()].copy_from_slice(bytes);
        }

        /// A write that is told of.
        fn cpu_write(&mut self, phys: u64, bytes: &[u8]) {
            self.write(phys, bytes);
            self.writes += 1;
        }
    }

    impl ConstantsMemory for Memory {
        fn constants_at(&mut self, va: u64, _len: u64) -> Option<u64> {
            (va != UNMAPPED).then_some(va + self.offset)
        }

        fn constants_mapping(&self) -> (u64, u64) {
            (self.mapping, 0)
        }

        fn writes_around(&self, _phys: u64) -> Option<u64> {
            Some(self.writes)
        }

        fn writes_told(&self) -> u64 {
            0
        }

        fn writes_begun(&self) -> u64 {
            self.begun
        }

        fn gpu_has_newer(&self, _phys: u64, _len: u64) -> bool {
            self.gpu_has
        }

        fn read_constants(&mut self, phys: u64, dst: &mut [u8]) -> bool {
            self.reads += 1;
            let at = usize::try_from(phys).unwrap();
            dst.copy_from_slice(&self.bytes[at..at + dst.len()]);
            true
        }
    }

    const UNMAPPED: u64 = 0x30_0000;
    const VA: u64 = 0x1_0000;
    const EPOCH: u64 = (7 << 40) | 1;

    struct Front {
        tracker: ConstantsTracker,
        shared: Arc<ConstantsShared>,
        memory: Memory,
        seq: u64,
        draw: usize,
    }

    impl Front {
        /// A draw reads `declared` bytes of a buffer of 0x100 at [`VA`].
        fn new(declared: u32) -> Self {
            let shared = Arc::new(ConstantsShared::new(ConstantsAheadMode::On));
            let mut tracker = ConstantsTracker::new(Arc::clone(&shared));
            tracker.begin_submit(1);
            let draw = tracker.state.bind(7, programs(1), &bound(VA, 0x100));
            let mut front = Self {
                tracker,
                shared,
                memory: Memory::new(),
                seq: 0,
                draw,
            };
            assert!(front.look().unwrap().needs.is_none(), "nobody told");
            front.need(declared);
            front
        }

        fn need(&self, declared: u32) {
            let window = ConstantWindow {
                group: 0,
                slot: 3,
                whole: false,
                declared,
            };
            let needs = DrawConstantNeeds {
                windows: vec![window],
                is_zero_past_range: false,
                gpu_only_mask: 0,
                bindless_stage_mask: 0,
            };
            self.shared.tell_needs(0, needs);
        }

        fn look(&mut self) -> Option<Box<ConstantsAhead>> {
            let mut out = None;
            self.tracker
                .state
                .look_up(self.draw, EPOCH, &mut out, &self.shared, &mut self.memory);
            out
        }

        fn window(&mut self) -> Option<Arc<FoundConstants>> {
            let ahead = self.look().unwrap();
            assert_eq!(ahead.found.len(), 1);
            ahead.found[0].clone()
        }

        fn inline(&mut self, va: u64, bytes: &[u8]) -> u64 {
            self.seq += 1;
            let batch = InlineCbufBatch {
                runs: vec![(va, 0, bytes.len())],
                bytes: bytes.to_vec(),
            };
            self.tracker.note_inline(&batch, self.seq, &mut self.memory);
            self.seq
        }

        fn count(&mut self, of: impl Fn(&ConstantsCounters) -> &AtomicU64) -> u64 {
            self.tracker.state.front_counters.flush(&self.shared.counters);
            of(&self.shared.counters).load(Ordering::Relaxed)
        }
    }

    fn programs(region: u64) -> Programs {
        Programs {
            region,
            at: [None; 6],
            has_mesh: false,
            is_ampere: false,
        }
    }

    fn bound(va: u64, size: u32) -> Bound {
        let mut bound = [[None; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES];
        bound[0][3] = Some(Maxwell3dConstBufferBinding {
            address: GpuVAddr::new(va),
            size,
        });
        bound
    }

    #[test]
    fn a_draw_gets_the_inline_constants_that_are_still_on_the_way() {
        let mut front = Front::new(16);
        front.memory.write(VA, &[1; 16]);
        front.inline(VA + 4, &[2; 4]);
        let first = front.window().unwrap();
        assert_eq!(
            first.bytes[..],
            [1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]
        );
        assert_eq!((first.va, first.read, first.phys), (VA, 16, VA));

        // The next constants do not reach a draw from before them.
        front.inline(VA, &[3; 8]);
        let second = front.window().unwrap();
        assert_eq!(
            second.bytes[..],
            [3, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1]
        );
        assert_eq!(first.bytes[4], 2);
        assert_ne!(first.id, second.id);
        assert_eq!(front.memory.reads, 1, "the copy is kept up to date");
    }

    #[test]
    fn the_same_bytes_keep_their_number() {
        let mut front = Front::new(16);
        let first = front.window().unwrap();
        assert_eq!(front.window().unwrap().id, first.id);
        front.inline(VA, &[0; 8]);
        assert_eq!(front.window().unwrap().id, first.id, "nothing changed");
        front.tracker.begin_submit(1);
        assert_eq!(front.window().unwrap().id, first.id, "read again");
        assert_eq!(front.memory.reads, 2);
        front.inline(VA + 15, &[1]);
        assert_ne!(front.window().unwrap().id, first.id);
        // One byte past what the shader reads.
        let last = front.window().unwrap().id;
        front.inline(VA + 16, &[1]);
        assert_eq!(front.window().unwrap().id, last);
    }

    #[test]
    fn what_is_done_is_in_memory_and_does_not_come_back() {
        let mut front = Front::new(16);
        let done = front.inline(VA, &[2; 16]);
        front.memory.write(VA, &[2; 16]);
        front.shared.note_done(done);
        // The guest waited for that and wrote its own.
        front.memory.cpu_write(VA, &[9; 16]);
        front.tracker.begin_submit(1);
        assert_eq!(front.window().unwrap().bytes[..], [9; 16]);

        // One that is not done goes over what is in memory, also when it is half done.
        front.inline(VA, &[4; 8]);
        front.memory.write(VA, &[4; 4]);
        front.tracker.begin_submit(1);
        let found = front.window().unwrap();
        assert_eq!(found.bytes[..8], [4; 8]);
        assert_eq!(found.bytes[8..], [9; 8]);
    }

    #[test]
    fn nobody_guesses_the_order_of_two_writes() {
        let mut front = Front::new(16);
        let on_the_way = front.inline(VA, &[2; 4]);
        front.memory.cpu_write(VA, &[9; 16]);
        assert!(front.window().is_none());
        assert_eq!(front.count(|c| &c.order_unknown), 1);
        front.shared.note_done(on_the_way);
        assert_eq!(front.window().unwrap().bytes[..], [9; 16]);

        // A write that lands nowhere in one piece may be to anything.
        let anywhere = front.inline(UNMAPPED, &[1; 4]);
        assert!(front.window().is_none());
        front.shared.note_done(anywhere);
        assert!(front.window().is_some());
    }

    #[test]
    fn a_write_that_is_told_of_is_read_and_one_that_is_not_waits_for_the_submit() {
        let mut front = Front::new(16);
        let before = front.window().unwrap();
        assert_eq!(before.writes, 0);
        front.memory.cpu_write(VA, &[5; 16]);
        let after = front.window().unwrap();
        assert_eq!(after.bytes[..], [5; 16]);
        assert_eq!(after.writes, 1, "the data stage compares it");

        front.memory.write(VA, &[6; 16]);
        assert_eq!(front.window().unwrap().bytes[..], [5; 16]);
        front.tracker.note_guest_may_have_written();
        assert_eq!(front.window().unwrap().bytes[..], [6; 16]);
    }

    #[test]
    fn bytes_that_the_gpu_or_a_writer_has_are_left_to_the_data_stage() {
        let mut front = Front::new(16);
        front.memory.gpu_has = true;
        assert!(front.window().is_none());
        assert_eq!(front.count(|c| &c.gpu_has_newer), 1);
        front.memory.gpu_has = false;
        front.memory.begun = 1;
        assert!(front.window().is_none());
        assert_eq!(front.count(|c| &c.being_written), 1);
        front.memory.begun = 0;
        assert!(front.window().is_some());
        assert_eq!(front.memory.reads, 1);
    }

    #[test]
    fn a_window_goes_where_the_buffer_is_bound_and_mapped() {
        let mut front = Front::new(16);
        front.memory.write(VA + 0x1000, &[7; 16]);
        front.memory.write(VA + 0x2000, &[8; 16]);
        assert_eq!(front.window().unwrap().bytes[..], [0; 16]);
        front.memory.mapping = 2;
        front.memory.offset = 0x1000;
        let moved = front.window().unwrap();
        assert_eq!((moved.phys, moved.va), (VA + 0x1000, VA));
        assert_eq!(moved.bytes[..], [7; 16]);
        assert_eq!(front.look().unwrap().mapping, (2, 0));

        // The next draw tells only what it binds otherwise.
        let mut delta = BackDrawDelta::empty();
        delta.state_epoch = EPOCH;
        let binding = |va| bound(va, 0x100)[0][3];
        delta.const_buffer_updates = vec![(0, 3, binding(VA + 0x1000))];
        front.tracker.for_delta(&mut delta, &mut front.memory);
        let found = delta.ahead.as_ref().unwrap().found[0].clone().unwrap();
        assert_eq!(found.bytes[..], [8; 16]);
        delta.const_buffer_updates = vec![(0, 3, None)];
        front.tracker.for_delta(&mut delta, &mut front.memory);
        assert!(delta.ahead.as_ref().unwrap().found[0].is_none());
        // Nobody knows what a channel had bound that drew nothing yet.
        delta.state_epoch = 8 << 40;
        front.tracker.for_delta(&mut delta, &mut front.memory);
        assert!(delta.ahead.is_none());
    }

    #[test]
    fn a_window_over_two_parts_of_memory_has_no_count_of_its_own() {
        let mut front = Front::new(16);
        let part = 1 << PART_SHIFT;
        front.draw = front.tracker.state.bind(7, programs(1), &bound(part - 8, 0x100));
        assert!(front.window().is_none());
        front.draw = front.tracker.state.bind(7, programs(1), &bound(part - 16, 0x100));
        assert!(front.window().is_some());
        // Over two pages it gets the writes to both.
        front.draw = (front.tracker)
            .state
            .bind(7, programs(1), &bound(VA + 0xff8, 0x100));
        front.inline(VA + 0xff0, &[3; 0x20]);
        assert_eq!(front.window().unwrap().bytes[..], [3; 16]);
        front.inline(VA + 0xff0, &[4; 0x20]);
        assert_eq!(front.window().unwrap().bytes[..], [4; 16]);
    }

    #[test]
    fn bytes_past_the_buffer_are_zero() {
        let mut front = Front::new(32);
        front.memory.write(VA, &[1; 32]);
        front.draw = front.tracker.state.bind(7, programs(1), &bound(VA, 20));
        front.inline(VA + 16, &[2; 16]);
        let found = front.window().unwrap();
        assert_eq!(found.read, 20);
        assert_eq!(found.bytes[..16], [1; 16]);
        assert_eq!(found.bytes[16..20], [2; 4]);
        assert_eq!(found.bytes[20..], [0; 12]);
    }

    #[test]
    fn other_shaders_have_other_needs() {
        let mut front = Front::new(16);
        assert_eq!(front.window().unwrap().bytes.len(), 16);
        front.need(32);
        assert_eq!(front.window().unwrap().bytes.len(), 32);
        front.draw = front.tracker.state.bind(7, programs(2), &bound(VA, 0x100));
        let ahead = front.look().unwrap();
        assert_eq!(ahead.programs, 1);
        assert!(ahead.needs.is_none() && ahead.found.is_empty());
        front.draw = front.tracker.state.bind(7, programs(1), &bound(VA, 0x100));
        assert_eq!(front.window().unwrap().bytes.len(), 32);
        // A draw without a number cannot be told what the next one differs in.
        let mut out = front.look();
        (front.tracker)
            .state
            .look_up(front.draw, 0, &mut out, &front.shared, &mut front.memory);
        assert!(out.is_none());
    }

    #[test]
    fn nothing_is_looked_up_when_it_is_off() {
        let shared = Arc::new(ConstantsShared::new(ConstantsAheadMode::Off));
        let mut tracker = ConstantsTracker::new(shared);
        assert!(!tracker.is_on());
        let mut memory = Memory::new();
        let batch = InlineCbufBatch {
            runs: vec![(VA, 0, 4)],
            bytes: vec![1; 4],
        };
        tracker.note_inline(&batch, 1, &mut memory);
        assert!(tracker.state.pending.shadow_pages.is_empty());
        let mut delta = BackDrawDelta::empty();
        delta.state_epoch = EPOCH;
        tracker.for_delta(&mut delta, &mut memory);
        assert!(delta.ahead.is_none());
    }

    struct FixedWritesMemory(u64);

    impl ConstantsMemory for FixedWritesMemory {
        fn writes_around(&self, _phys: u64) -> Option<u64> {
            Some(self.0)
        }
    }

    fn shadow_query_at(
        pw: &PendingWrites,
        phys: u64,
        len: u64,
        done: u64,
        writes: u64,
    ) -> ShadowQuery {
        let mem = FixedWritesMemory(writes);
        pw.try_shadow_query(phys, len, done, writes, &[0; 4], 0, &mem)
    }

    #[test]
    fn writes_that_are_done_make_room_for_others() {
        let mut writes = PendingWrites::default();
        let bytes = vec![1; 0x1000];
        let last = (PendingWrites::SWEEP_MIN_PAGES as u64) * 2;
        for seq in 1..=last {
            writes.push(seq, seq << PAGE_SHIFT, &bytes, Some(1), 0);
        }
        writes.drop_done(last - 1);
        assert_eq!(
            shadow_query_at(&writes, last << PAGE_SHIFT, 16, last - 1, 1),
            ShadowQuery::FullShadow
        );
        writes.push(last + 1, last << PAGE_SHIFT, &[2; 4], Some(1), last - 1);
        assert_eq!(
            shadow_query_at(&writes, last << PAGE_SHIFT, 4, last - 1, 1),
            ShadowQuery::FullShadow
        );
        writes.drop_done(last + 1);
        assert!(writes.shadow_pages.is_empty());
        assert_eq!(writes.page_bloom, [0; 4]);

        // Overflowing MAX_SHADOW_PAGES marks unknown_until without panicking.
        for seq in 1..=PendingWrites::MAX_SHADOW_PAGES as u64 {
            writes.push(seq, seq << PAGE_SHIFT, &[1], Some(1), 0);
        }
        let overflow_seq = PendingWrites::MAX_SHADOW_PAGES as u64 + 1;
        writes.push(overflow_seq, 0, &[1], Some(1), 0);
        assert_eq!(writes.unknown_until, overflow_seq);
    }

    #[test]
    fn shadow_query_short_circuits_mismatched_line_epochs() {
        // Single-epoch live mismatch returns OrderUnknown.
        let mut pw = PendingWrites::default();
        pw.push(10, 0x1000, &[1u8; 16], Some(5), 0);
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 16, 0, 6),
            ShadowQuery::OrderUnknown
        );
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 16, 0, 5),
            ShadowQuery::FullShadow
        );

        // Self-healing after an epoch change drains: older-epoch bits must never leak into
        // NoOverlap/PartialShadow/overlay, and new-epoch writes resolve in O(1) without fallback.
        let mut pw = PendingWrites::default();
        pw.push(10, 0x1000, &[1u8; 16], Some(5), 5);
        pw.push(12, 0x1010, &[2u8; 16], Some(6), 5);
        // While seq=10 is still live (done=5), mixed live epochs fall back cleanly.
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 16, 5, 6),
            ShadowQuery::Fallback(FallbackReason::PrevEpoch)
        );
        assert_eq!(
            shadow_query_at(&pw, 0x1010, 16, 5, 6),
            ShadowQuery::Fallback(FallbackReason::PrevEpoch)
        );

        // Once seq=10 drains (done=11), only seq=12 (epoch=6, [16..32)) remains live.
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 16, 11, 6),
            ShadowQuery::NoOverlap
        );
        assert_eq!(
            shadow_query_at(&pw, 0x1010, 16, 11, 6),
            ShadowQuery::FullShadow
        );
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 32, 11, 6),
            ShadowQuery::PartialShadow
        );
        let mut buf = [99u8; 32];
        let mem6 = FixedWritesMemory(6);
        pw.overlay_partial_shadow_into(0x1000, 11, &[0; 4], 0, &mem6, &mut buf);
        assert_eq!(&buf[..16], &[99u8; 16]);
        assert_eq!(&buf[16..], &[2u8; 16]);
        assert_eq!(
            shadow_query_at(&pw, 0x1010, 16, 11, 7),
            ShadowQuery::OrderUnknown
        );

        // Continuous writes on the active line auto-heal line_prev_epoch_seq to 0.
        pw.push(14, 0x1000, &[3u8; 16], Some(6), 11);
        assert_eq!(pw.shadow_pages[&1].line_prev_epoch_seq[0], 0);
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 32, 11, 6),
            ShadowQuery::FullShadow
        );
        pw.push(16, 0x1010, &[4u8; 16], Some(6), 13);
        assert_eq!(pw.shadow_pages[&1].line_prev_epoch_seq[0], 0);
        assert_eq!(
            shadow_query_at(&pw, 0x1010, 16, 13, 6),
            ShadowQuery::FullShadow
        );
        pw.push(18, 0x1000, &[5u8; 16], Some(6), 15);
        assert_eq!(pw.shadow_pages[&1].line_prev_epoch_seq[0], 0);
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 32, 15, 6),
            ShadowQuery::FullShadow
        );

        // All-None live line returns OrderUnknown; None mixed with finite short-circuits to
        // OrderUnknown when the query covers all valid bits on the line, and self-heals once the
        // None write drains.
        let mut pw = PendingWrites::default();
        pw.push(10, 0x1000, &[1u8; 16], None, 0);
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 16, 0, 5),
            ShadowQuery::OrderUnknown
        );
        pw.push(12, 0x1010, &[2u8; 16], Some(7), 0);
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 32, 0, 7),
            ShadowQuery::OrderUnknown
        );
        assert_eq!(
            shadow_query_at(&pw, 0x1010, 16, 11, 7),
            ShadowQuery::FullShadow
        );
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 16, 11, 7),
            ShadowQuery::NoOverlap
        );

        // Partially-drained single-epoch line (line_latest_min_seq <= done < line_max_seq)
        // short-circuits when the query covers all valid bits and falls back on partial overlap.
        let mut pw = PendingWrites::default();
        pw.push(10, 0x1000, &[1u8; 16], Some(5), 0);
        pw.push(20, 0x1010, &[2u8; 16], Some(5), 0);
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 32, 15, 6),
            ShadowQuery::OrderUnknown
        );
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 16, 15, 6),
            ShadowQuery::Fallback(FallbackReason::MinSeq)
        );

        // unknown_until > done returns OrderUnknown immediately.
        pw.mark_unknown(30);
        assert_eq!(
            shadow_query_at(&pw, 0x1000, 32, 20, 5),
            ShadowQuery::OrderUnknown
        );
    }
}
