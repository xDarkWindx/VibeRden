//! Host memory where the uploads of one batch wait for the GPU.
//!
//! It grows by pieces: most batches upload little, and a few a lot, as when a game loads a scene.
//! Everything in it starts over together, once the GPU is done with the batch.

use std::ops::BitOr as _;

use ash::vk;
use ash::vk::MemoryPropertyFlags as Mpf;

use crate::context::VkHeadlessContext;
use crate::resources::VkBufferEntry;

const PIECE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_BYTES: u64 = 128 * 1024 * 1024;
/// Batches in a row that leave a piece alone before it is given back.
const IDLE_BATCHES: u32 = 256;

/// Size of the single persistent circular UBO ring buffer (`64 MiB`, power of two).
pub(crate) const UBO_RING_BYTES: u64 = 64 * 1024 * 1024;
/// Bitmask converting an absolute UBO ring byte offset into its physical ring offset.
pub(crate) const UBO_RING_MASK: u64 = UBO_RING_BYTES - 1;

#[inline(always)]
const fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    if align <= 1 {
        Some(val)
    } else if align.is_power_of_two() {
        let mask = align - 1;
        match val.checked_add(mask) {
            Some(sum) => Some(sum & !mask),
            None => None,
        }
    } else {
        val.checked_next_multiple_of(align)
    }
}
/// Maximum byte distance behind `head_abs` for reusing a cached static UBO in [`UboRingBuffer`].
/// Keeping this at `1/2` of the ring guarantees at least `32 MiB` of safe headroom ahead of any
/// reused static UBO across in-flight batches while doubling cross-frame `UniformKeepCache` hits.
pub(crate) const UBO_RING_REUSE_WINDOW: u64 = UBO_RING_BYTES / 2;

/// Persistent single-`VkBuffer` circular ring for dynamic UBO uploads.
///
/// Because the `vk::Buffer` handle never changes across `Present` boundaries, dynamic UBO
/// descriptors `(buffer, offset = 0, range)` remain stable across frames and static UBOs stay
/// cached in [`super::maxwell_3d::descriptors::UniformKeepCache`] without per-frame re-copies.
pub(crate) struct UboRingBuffer {
    buffer: Option<VkBufferEntry>,
    head_abs: u64,
    batch_min_ref_abs: Option<u64>,
    size_bytes: u64,
}

impl Default for UboRingBuffer {
    fn default() -> Self {
        Self::new()
    }
}

impl UboRingBuffer {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            buffer: None,
            head_abs: 0,
            batch_min_ref_abs: None,
            size_bytes: UBO_RING_BYTES,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn vk_buffer(&self) -> vk::Buffer {
        self.buffer
            .as_ref()
            .map_or(vk::Buffer::null(), |b| b.buffer)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn head_abs(&self) -> u64 {
        self.head_abs
    }

    #[inline]
    #[must_use]
    pub(crate) const fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    #[inline]
    #[must_use]
    pub(crate) const fn batch_min_ref_abs(&self) -> Option<u64> {
        self.batch_min_ref_abs
    }

    #[inline]
    pub(crate) fn note_reuse(&mut self, pos_abs: u64) {
        self.batch_min_ref_abs = Some(match self.batch_min_ref_abs {
            Some(prev) => prev.min(pos_abs),
            None => pos_abs,
        });
    }

    #[inline]
    pub(crate) fn take_batch_watermark(&mut self) -> Option<u64> {
        self.batch_min_ref_abs.take()
    }

    #[cold]
    #[inline(never)]
    fn ensure_buffer(&mut self, ctx: &VkHeadlessContext) {
        let usage = vk::BufferUsageFlags::UNIFORM_BUFFER
            .bitor(vk::BufferUsageFlags::STORAGE_BUFFER)
            .bitor(vk::BufferUsageFlags::TRANSFER_SRC)
            .bitor(vk::BufferUsageFlags::TRANSFER_DST);
        let memory = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
        self.buffer = VkBufferEntry::create(ctx, UBO_RING_BYTES, usage, memory, false).ok();
    }

    /// Stages `bytes` into the circular ring if `[aligned_abs, end_abs) <= safe_end_abs` without
    /// updating `batch_min_ref_abs` (caller folds the minimum position once per draw).
    /// Returns `Some((vk_buffer, phys_offset, aligned_abs))`, or `None` to fall back to `UploadArena`.
    #[inline]
    pub(crate) fn stage_ubo_no_reuse(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
        safe_end_abs: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let len = bytes.len() as u64;
        if len == 0 || len > UBO_RING_REUSE_WINDOW {
            return None;
        }
        if self.buffer.is_none() {
            self.ensure_buffer(ctx);
        }
        let buf = self.buffer.as_ref()?;
        let mut aligned_abs = align_up_u64(self.head_abs, align)?;
        let mut phys_off = aligned_abs & UBO_RING_MASK;
        if phys_off.checked_add(len)? > UBO_RING_BYTES {
            aligned_abs = aligned_abs
                .checked_sub(phys_off)?
                .checked_add(UBO_RING_BYTES)?;
            phys_off = 0;
        }
        let end_abs = aligned_abs.checked_add(len)?;
        if end_abs > safe_end_abs {
            return None;
        }
        if !buf.write_host_at_fast(phys_off, bytes) {
            return None;
        }
        let vk_buf = buf.buffer;
        self.head_abs = end_abs;
        Some((vk_buf, phys_off, aligned_abs))
    }

    /// Stages `bytes` into the circular ring if `[aligned_abs, end_abs) <= safe_end_abs`.
    /// Returns `Some((vk_buffer, phys_offset, aligned_abs))`, or `None` to fall back to `UploadArena`.
    #[inline]
    pub(crate) fn stage_ubo(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
        safe_end_abs: u64,
    ) -> Option<(vk::Buffer, u64, u64)> {
        let (vk_buf, phys_off, aligned_abs) =
            self.stage_ubo_no_reuse(ctx, bytes, align, safe_end_abs)?;
        self.note_reuse(aligned_abs);
        Some((vk_buf, phys_off, aligned_abs))
    }

    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        if let Some(buf) = self.buffer {
            buf.destroy(ctx);
        }
    }
}

struct Piece {
    buffer: VkBufferEntry,
    used: u64,
    idle_batches: u32,
}

impl Piece {
    fn place(&self, len: u64, align: u64) -> Option<u64> {
        let at = align_up_u64(self.used, align)?;
        (at.checked_add(len)? <= self.buffer.size_bytes).then_some(at)
    }

    const fn room(&self) -> u64 {
        self.buffer.size_bytes.saturating_sub(self.used)
    }
}

pub(crate) struct UploadArena {
    pieces: Vec<Piece>,
    /// The piece that is tried first.
    current: usize,
    piece_bytes: u64,
    max_bytes: u64,
}

impl Default for UploadArena {
    fn default() -> Self {
        Self::new(PIECE_BYTES, MAX_BYTES)
    }
}

impl UploadArena {
    const fn new(piece_bytes: u64, max_bytes: u64) -> Self {
        Self {
            pieces: Vec::new(),
            current: 0,
            piece_bytes,
            max_bytes,
        }
    }

    /// The size of a new piece for `len` bytes, if the arena may grow by it.
    fn next_piece(&self, len: u64) -> Option<u64> {
        let size = len.max(1).checked_next_multiple_of(self.piece_bytes)?;
        let held = (self.pieces.iter()).fold(0, |sum: u64, piece| {
            sum.saturating_add(piece.buffer.size_bytes)
        });
        (held.checked_add(size)? <= self.max_bytes).then_some(size)
    }

    /// Whether [`Self::stage`] takes `len` more bytes of this batch.
    pub(crate) fn has_room(&self, len: u64, align: u64) -> bool {
        self.pieces.iter().any(|p| p.place(len, align).is_some()) || self.next_piece(len).is_some()
    }

    /// Copies `bytes` where the GPU can read them until the batch ends. `None` when the arena is
    /// full, or the host has no memory left for it.
    pub(crate) fn stage(
        &mut self,
        ctx: &VkHeadlessContext,
        bytes: &[u8],
        align: u64,
    ) -> Option<(vk::Buffer, u64)> {
        let len = u64::try_from(bytes.len()).ok()?;
        let fits = |piece: &Piece| piece.place(len, align).is_some();
        let index = if self.pieces.get(self.current).is_some_and(fits) {
            self.current
        } else if let Some(other) = self.pieces.iter().position(fits) {
            other
        } else {
            let buffer = create_buffer(ctx, self.next_piece(len)?)?;
            self.pieces.push(Piece {
                buffer,
                used: 0,
                idle_batches: 0,
            });
            self.pieces.len().checked_sub(1)?
        };
        let piece = self.pieces.get_mut(index)?;
        let at = piece.place(len, align)?;
        piece.buffer.write_host_at(at, bytes).ok()?;
        piece.used = at.checked_add(len)?;
        let (buffer, room) = (piece.buffer.buffer, piece.room());
        // A large upload may leave less in its new piece than there is in the one before.
        if self
            .pieces
            .get(self.current)
            .is_none_or(|p| p.room() < room)
        {
            self.current = index;
        }
        Some((buffer, at))
    }

    /// Starts over, and gives back the pieces that no batch needed for a while. The GPU has
    /// finished whatever reads the arena.
    pub(crate) fn reset(&mut self, ctx: &VkHeadlessContext) {
        self.current = 0;
        let mut kept: usize = 0;
        for mut piece in std::mem::take(&mut self.pieces) {
            piece.idle_batches = if piece.used == 0 {
                piece.idle_batches.saturating_add(1)
            } else {
                0
            };
            piece.used = 0;
            if kept > 0 && piece.idle_batches >= IDLE_BATCHES {
                piece.buffer.destroy(ctx);
            } else {
                kept = kept.saturating_add(1);
                self.pieces.push(piece);
            }
        }
    }

    /// Gives everything back. The GPU has finished whatever reads the arena.
    pub(crate) fn destroy(self, ctx: &VkHeadlessContext) {
        for piece in self.pieces {
            piece.buffer.destroy(ctx);
        }
    }
}

fn create_buffer(ctx: &VkHeadlessContext, size: u64) -> Option<VkBufferEntry> {
    let usage = vk::BufferUsageFlags::TRANSFER_SRC
        .bitor(vk::BufferUsageFlags::TRANSFER_DST)
        .bitor(vk::BufferUsageFlags::VERTEX_BUFFER)
        .bitor(vk::BufferUsageFlags::INDEX_BUFFER)
        .bitor(vk::BufferUsageFlags::UNIFORM_BUFFER)
        .bitor(vk::BufferUsageFlags::STORAGE_BUFFER)
        .bitor(vk::BufferUsageFlags::INDIRECT_BUFFER);
    let memory = Mpf::HOST_VISIBLE.bitor(Mpf::HOST_COHERENT);
    VkBufferEntry::create(ctx, size, usage, memory, false).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VkHeadlessConfig;

    fn val_ctx() -> VkHeadlessContext {
        VkHeadlessContext::new(&VkHeadlessConfig {
            require_validation: true,
            extra_instance_extensions: Vec::new(),
            extra_device_extensions: Vec::new(),
            device_name_filter: None,
        })
        .unwrap()
    }

    fn sizes(arena: &UploadArena) -> Vec<u64> {
        (arena.pieces.iter()).map(|p| p.buffer.size_bytes).collect()
    }

    #[test]
    fn an_arena_grows_by_pieces_up_to_its_limit() {
        let ctx = val_ctx();
        let mut arena = UploadArena::new(256, 1024);
        assert!(arena.has_room(1024, 16) && !arena.has_room(1025, 16));
        assert_eq!(arena.stage(&ctx, &[0; 1025], 16), None);
        assert_eq!(sizes(&arena), []);

        let (first, at) = arena.stage(&ctx, &[1; 13], 16).unwrap();
        assert_eq!((sizes(&arena), at), (vec![256], 0));
        assert_eq!(arena.stage(&ctx, &[2; 100], 64), Some((first, 64)));
        // What does not fit goes to a piece of its own, as long as it needs.
        let (large, at) = arena.stage(&ctx, &[3; 500], 16).unwrap();
        assert_eq!((sizes(&arena), at), (vec![256, 512], 0));
        assert_ne!(first, large);
        // The first one has more room, and it still serves.
        assert_eq!(arena.stage(&ctx, &[4; 80], 16), Some((first, 176)));
        assert_eq!(arena.stage(&ctx, &[5; 8], 4), Some((large, 500)));

        // The last piece reaches the limit.
        assert!(arena.has_room(256, 16) && !arena.has_room(257, 16));
        let (last, _) = arena.stage(&ctx, &[6; 200], 16).unwrap();
        assert_eq!(sizes(&arena), [256, 512, 256]);
        assert_eq!(arena.current, 2, "the one with most room is tried first");
        assert_eq!(arena.stage(&ctx, &[7; 64], 16), None);
        assert!(!arena.has_room(64, 16) && arena.has_room(48, 16));
        assert_eq!(arena.stage(&ctx, &[7; 48], 16), Some((last, 208)));

        let mut bytes = Vec::new();
        arena.pieces[0]
            .buffer
            .read_host_into(256, &mut bytes)
            .unwrap();
        assert_eq!(bytes[..13], [1; 13]);
        assert_eq!(bytes[64..164], [2; 100]);
        assert_eq!(bytes[176..], [4; 80]);
        arena.destroy(&ctx);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }

    #[test]
    fn an_arena_gives_back_what_no_batch_needs_anymore() {
        let ctx = val_ctx();
        let mut arena = UploadArena::new(256, 1024);
        arena.stage(&ctx, &[1; 700], 16).unwrap();
        arena.stage(&ctx, &[1; 200], 16).unwrap();
        arena.reset(&ctx);
        assert_eq!(sizes(&arena), [768, 256]);
        // A batch that needs both starts the count again.
        for batch in 1..=IDLE_BATCHES + 10 {
            assert_eq!(sizes(&arena), [768, 256], "{batch}");
            assert_eq!(arena.stage(&ctx, &[2; 16], 16).unwrap().1, 0);
            if batch == 10 {
                arena.stage(&ctx, &[2; 752], 16).unwrap();
                arena.stage(&ctx, &[2; 16], 16).unwrap();
            }
            arena.reset(&ctx);
        }
        assert_eq!(sizes(&arena), [768]);
        for _ in 0..=IDLE_BATCHES {
            arena.reset(&ctx);
        }
        assert_eq!(sizes(&arena), [768], "one stays ready");
        arena.destroy(&ctx);
        assert_eq!(ctx.finish().unwrap().error_count, 0);
    }
}
