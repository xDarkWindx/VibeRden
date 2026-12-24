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

struct Piece {
    buffer: VkBufferEntry,
    used: u64,
    idle_batches: u32,
}

impl Piece {
    fn place(&self, len: u64, align: u64) -> Option<u64> {
        let at = self.used.checked_next_multiple_of(align.max(1))?;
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
        .bitor(vk::BufferUsageFlags::VERTEX_BUFFER)
        .bitor(vk::BufferUsageFlags::INDEX_BUFFER)
        .bitor(vk::BufferUsageFlags::UNIFORM_BUFFER)
        .bitor(vk::BufferUsageFlags::STORAGE_BUFFER);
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
