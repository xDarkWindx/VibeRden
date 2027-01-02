//! What recorded commands may still be reading when a compute program comes to write it.
//!
//! Work that writes is tracked apart, as what comes after it has to see its results. Here only the
//! order matters, across the command buffers of the queue too.

use ash::vk::PipelineStageFlags as Stg;
use viberden_types::ImageHandle;

use crate::resident_surfaces::FxHashSet;

#[inline]
fn image_handle_key(h: ImageHandle) -> u64 {
    (u64::from(h.generation()) << 32) | u64::from(h.index())
}

/// Compact inline `u64` set avoiding `FxHashSet` hashing for the common case of `<= 16` distinct
/// buffer `content_id`s read between graphics/compute barriers.
#[derive(Clone, Default)]
struct SmallU64Set {
    inline: [u64; 16],
    inline_len: u8,
    overflow: Option<FxHashSet<u64>>,
}

impl SmallU64Set {
    #[inline]
    fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.overflow.as_ref().is_none_or(FxHashSet::is_empty)
    }

    #[inline]
    fn clear(&mut self) {
        self.inline_len = 0;
        if let Some(ov) = &mut self.overflow {
            ov.clear();
        }
    }

    #[inline]
    fn contains(&self, val: u64) -> bool {
        let len = usize::from(self.inline_len);
        if let Some(ov) = &self.overflow {
            if !ov.is_empty() {
                return ov.contains(&val);
            }
        }
        self.inline[..len].contains(&val)
    }

    #[inline]
    fn insert(&mut self, val: u64) {
        if let Some(ov) = &mut self.overflow
            && !ov.is_empty()
        {
            ov.insert(val);
            return;
        }
        let len = usize::from(self.inline_len);
        if self.inline[..len].contains(&val) {
            return;
        }
        if len < self.inline.len() {
            self.inline[len] = val;
            self.inline_len = self.inline_len.saturating_add(1);
        } else {
            let ov = self.overflow.get_or_insert_with(FxHashSet::default);
            ov.extend(self.inline.iter().copied());
            ov.insert(val);
        }
    }

    #[inline]
    fn extend_slice(&mut self, vals: &[u64]) {
        let mut last = u64::MAX;
        for &v in vals {
            if v != last {
                self.insert(v);
                last = v;
            }
        }
    }

    fn copy_from(&mut self, other: &Self) {
        self.inline = other.inline;
        self.inline_len = other.inline_len;
        if let Some(ov) = &other.overflow
            && !ov.is_empty()
        {
            let dst = self.overflow.get_or_insert_with(FxHashSet::default);
            dst.clear();
            dst.extend(ov.iter().copied());
        } else if let Some(dst) = &mut self.overflow {
            dst.clear();
        }
    }
}

/// Reads since the last barrier that a compute program waits behind.
pub(super) struct PendingReads {
    /// All buffers that draws read (including RW SSBOs, used for compute WAR hazards).
    draw_buffers: SmallU64Set,
    /// Buffers that draws read via non-RW paths (VB/IB/UBO/indirect/texel/RO-SSBO, used for
    /// graphics SSBO write WAR hazards without serializing consecutive RW-SSBO draws).
    /// Only populated once `draw_same_as_non_rw == false`.
    draw_non_rw_buffers: SmallU64Set,
    /// True while `draw_non_rw_buffers` is identical to `draw_buffers` (common RO-draw streak),
    /// eliminating duplicate set inserts on 99%+ of draws.
    draw_same_as_non_rw: bool,
    /// Draws may read any surface through the bindless heap.
    drew: bool,
    dispatch_buffers: SmallU64Set,
    dispatch_surfaces: SmallU64Set,
    /// Compute programs may too.
    dispatch_reads_heap: bool,
    /// A copy reads a surface.
    pub(super) copied_surface: bool,
    /// Buffers that a copy for the CPU reads.
    copied_buffers: SmallU64Set,
    /// Monotonic generation bumped whenever `draw_buffers` or `draw_non_rw_buffers` clears, so
    /// consecutive non-RW draws reading already-recorded SSBO/geometry sets skip per-draw hashing.
    draw_read_gen: u64,
}

impl Default for PendingReads {
    fn default() -> Self {
        Self {
            draw_buffers: SmallU64Set::default(),
            draw_non_rw_buffers: SmallU64Set::default(),
            draw_same_as_non_rw: true,
            drew: false,
            dispatch_buffers: SmallU64Set::default(),
            dispatch_surfaces: SmallU64Set::default(),
            dispatch_reads_heap: false,
            copied_surface: false,
            copied_buffers: SmallU64Set::default(),
            draw_read_gen: 1,
        }
    }
}

impl PendingReads {
    #[inline]
    pub(super) const fn draw_read_gen(&self) -> u64 {
        self.draw_read_gen
    }
    #[cfg(test)]
    pub(super) fn draw(&mut self, buffers: impl IntoIterator<Item = u64>) {
        self.drew = true;
        for buf in buffers {
            self.draw_buffers.insert(buf);
            if !self.draw_same_as_non_rw {
                self.draw_non_rw_buffers.insert(buf);
            }
        }
    }

    /// Fast single-pass recording when a draw has no writable SSBOs (`all == non_rw`). `buffers`
    /// may leave out what the sets held at `seen_gen`. A barrier of the draw itself may have
    /// emptied them since then, so `all` names everything that it reads.
    #[inline]
    pub(super) fn draw_all_non_rw(
        &mut self,
        buffers: &[u64],
        seen_gen: u64,
        all: impl IntoIterator<Item = u64>,
    ) {
        self.drew = true;
        if self.draw_read_gen != seen_gen {
            for buffer in all {
                self.draw_buffers.insert(buffer);
                if !self.draw_same_as_non_rw {
                    self.draw_non_rw_buffers.insert(buffer);
                }
            }
        }
        if buffers.is_empty() {
            return;
        }
        self.draw_buffers.extend_slice(buffers);
        if !self.draw_same_as_non_rw {
            self.draw_non_rw_buffers.extend_slice(buffers);
        }
    }

    pub(super) fn draw_split(
        &mut self,
        all_buffers: impl IntoIterator<Item = u64>,
        non_rw_buffers: impl IntoIterator<Item = u64>,
    ) {
        self.drew = true;
        if self.draw_same_as_non_rw {
            self.draw_non_rw_buffers.copy_from(&self.draw_buffers);
            self.draw_same_as_non_rw = false;
        }
        for b in all_buffers {
            self.draw_buffers.insert(b);
        }
        for b in non_rw_buffers {
            self.draw_non_rw_buffers.insert(b);
        }
    }

    /// Whether any prior non-RW draw read, compute dispatch, or CPU copy may still be reading any
    /// buffer in `buffers` (requiring a WAR barrier before a draw writes those SSBOs).
    pub(super) fn has_non_rw_buffer_readers(
        &self,
        buffers: impl IntoIterator<Item = u64>,
    ) -> bool {
        let non_rw = if self.draw_same_as_non_rw {
            &self.draw_buffers
        } else {
            &self.draw_non_rw_buffers
        };
        if non_rw.is_empty() && self.dispatch_buffers.is_empty() && self.copied_buffers.is_empty() {
            return false;
        }
        buffers.into_iter().any(|buf| {
            non_rw.contains(buf)
                || self.dispatch_buffers.contains(buf)
                || self.copied_buffers.contains(buf)
        })
    }

    /// Clears non-RW graphics buffer readers after `wait_for_ssbo_readers` drains them before
    /// graphics shader writes.
    pub(super) fn on_wait_for_ssbo_readers(&mut self) {
        self.draw_same_as_non_rw = false;
        self.draw_non_rw_buffers.clear();
        self.draw_read_gen = self.draw_read_gen.wrapping_add(1).max(1);
    }

    pub(super) fn dispatch(
        &mut self,
        buffers: impl IntoIterator<Item = u64>,
        surfaces: impl IntoIterator<Item = ImageHandle>,
        reads_heap: bool,
    ) {
        for b in buffers {
            self.dispatch_buffers.insert(b);
        }
        for s in surfaces {
            self.dispatch_surfaces.insert(image_handle_key(s));
        }
        self.dispatch_reads_heap |= reads_heap;
    }

    pub(super) fn copy_buffer(&mut self, buffer: u64) {
        self.copied_buffers.insert(buffer);
    }

    /// The stages that may still read what a compute program writes. `graphics` are the ones in
    /// which draws read.
    pub(super) fn before_writes(
        &self,
        buffers: impl IntoIterator<Item = u64>,
        surfaces: impl IntoIterator<Item = ImageHandle>,
        graphics: Stg,
    ) -> Stg {
        let mut stages = Stg::empty();
        for buffer in buffers {
            if self.draw_buffers.contains(buffer) {
                stages |= graphics;
            }
            if self.dispatch_buffers.contains(buffer) {
                stages |= Stg::COMPUTE_SHADER;
            }
            if self.copied_buffers.contains(buffer) {
                stages |= Stg::TRANSFER;
            }
        }
        for surface in surfaces {
            if self.drew {
                stages |= graphics;
            }
            if self.dispatch_reads_heap
                || self.dispatch_surfaces.contains(image_handle_key(surface))
            {
                stages |= Stg::COMPUTE_SHADER;
            }
            if self.copied_surface {
                stages |= Stg::TRANSFER;
            }
        }
        stages
    }

    /// A barrier makes the commands in `waiting` wait for what ran in `stages`.
    pub(super) fn barrier(&mut self, stages: Stg, waiting: Stg) {
        if !waiting.intersects(Stg::COMPUTE_SHADER | Stg::ALL_COMMANDS) {
            return;
        }
        if stages.intersects(Stg::ALL_GRAPHICS | Stg::VERTEX_INPUT) {
            self.draw_buffers.clear();
            self.draw_non_rw_buffers.clear();
            self.draw_same_as_non_rw = true;
            self.drew = false;
            self.draw_read_gen = self.draw_read_gen.wrapping_add(1).max(1);
        }
        if stages.contains(Stg::COMPUTE_SHADER) {
            self.dispatch_buffers.clear();
            self.dispatch_surfaces.clear();
            self.dispatch_reads_heap = false;
        }
        if stages.contains(Stg::TRANSFER) {
            self.copied_surface = false;
            self.copied_buffers.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRAPHICS: Stg = Stg::VERTEX_SHADER;
    const COMPUTE: Stg = Stg::COMPUTE_SHADER;

    #[test]
    fn a_program_waits_only_for_the_readers_of_what_it_writes() {
        let [read, other] = [
            ImageHandle::from_raw_parts(1, 1).unwrap(),
            ImageHandle::from_raw_parts(2, 1).unwrap(),
        ];
        let mut reads = PendingReads::default();
        reads.dispatch([1], [read], false);
        let stages = |reads: &PendingReads, buffer: u64, surface: Option<ImageHandle>| {
            reads.before_writes([buffer], surface, GRAPHICS)
        };
        assert_eq!(stages(&reads, 2, Some(other)), Stg::empty());
        assert_eq!(stages(&reads, 1, None), COMPUTE);
        assert_eq!(stages(&reads, 2, Some(read)), COMPUTE);

        // Nobody knows which surfaces a draw reads.
        reads.draw([3]);
        assert_eq!(stages(&reads, 1, None), COMPUTE);
        assert_eq!(stages(&reads, 3, None), GRAPHICS);
        assert_eq!(stages(&reads, 2, Some(other)), GRAPHICS);
        reads.copy_buffer(4);
        assert_eq!(stages(&reads, 4, None), Stg::TRANSFER);
        reads.copied_surface = true;
        reads.dispatch([], [], true);
        assert_eq!(stages(&reads, 3, None), GRAPHICS);
        let all = GRAPHICS | COMPUTE | Stg::TRANSFER;
        assert_eq!(stages(&reads, 2, Some(other)), all);

        reads.barrier(COMPUTE | GRAPHICS, Stg::HOST | Stg::FRAGMENT_SHADER);
        assert_eq!(stages(&reads, 2, Some(other)), all);
        reads.barrier(COMPUTE, COMPUTE);
        let left = GRAPHICS | Stg::TRANSFER;
        assert_eq!(stages(&reads, 1, Some(read)), left);
        reads.barrier(Stg::TRANSFER, Stg::ALL_COMMANDS);
        assert_eq!(stages(&reads, 3, Some(read)), GRAPHICS);
        assert_eq!(stages(&reads, 4, None), Stg::empty());
        reads.barrier(Stg::VERTEX_INPUT | GRAPHICS, COMPUTE);
        assert_eq!(stages(&reads, 3, Some(read)), Stg::empty());
    }

    /// The second draw left out a buffer that the first one had recorded. Its own barrier emptied
    /// the sets after that, and a program wrote to the buffer without waiting for the draw.
    #[test]
    fn a_draw_that_empties_the_sets_still_counts_as_a_reader() {
        let mut reads = PendingReads::default();
        let seen = reads.draw_read_gen();
        reads.draw_all_non_rw(&[1, 2], seen, []);
        let stages = |reads: &PendingReads, buffer: u64| {
            reads.before_writes([buffer], None, GRAPHICS)
        };

        let seen = reads.draw_read_gen();
        reads.barrier(Stg::ALL_GRAPHICS, Stg::ALL_COMMANDS);
        reads.draw_all_non_rw(&[3], seen, [1, 3]);
        assert_eq!(stages(&reads, 1), GRAPHICS);
        assert_eq!(stages(&reads, 2), Stg::empty());
        assert_eq!(stages(&reads, 3), GRAPHICS);
        assert!(reads.has_non_rw_buffer_readers([1]));

        // Draws that write buffers keep a second set.
        reads.draw_split([4], []);
        let seen = reads.draw_read_gen();
        reads.on_wait_for_ssbo_readers();
        reads.draw_all_non_rw(&[], seen, [1]);
        assert!(reads.has_non_rw_buffer_readers([1]));
        assert!(!reads.has_non_rw_buffer_readers([3]));
    }
}
