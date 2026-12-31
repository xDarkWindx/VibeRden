//! What recorded commands may still be reading when a compute program comes to write it.
//!
//! Work that writes is tracked apart, as what comes after it has to see its results. Here only the
//! order matters, across the command buffers of the queue too.

use ash::vk::PipelineStageFlags as Stg;

use crate::resident_surfaces::{FxHashSet, ResidentSurfaceKey};

/// Reads since the last barrier that a compute program waits behind.
#[derive(Default)]
pub(super) struct PendingReads {
    /// All buffers that draws read (including RW SSBOs, used for compute WAR hazards).
    draw_buffers: FxHashSet<u64>,
    /// Buffers that draws read via non-RW paths (VB/IB/UBO/indirect/texel/RO-SSBO, used for
    /// graphics SSBO write WAR hazards without serializing consecutive RW-SSBO draws).
    draw_non_rw_buffers: FxHashSet<u64>,
    /// Draws may read any surface through the bindless heap.
    drew: bool,
    dispatch_buffers: FxHashSet<u64>,
    dispatch_surfaces: FxHashSet<ResidentSurfaceKey>,
    /// Compute programs may too.
    dispatch_reads_heap: bool,
    /// A copy reads a surface.
    pub(super) copied_surface: bool,
    /// Buffers that a copy for the CPU reads.
    copied_buffers: FxHashSet<u64>,
}

impl PendingReads {
    #[cfg(test)]
    pub(super) fn draw(&mut self, buffers: impl IntoIterator<Item = u64>) {
        self.drew = true;
        for buf in buffers {
            self.draw_buffers.insert(buf);
            self.draw_non_rw_buffers.insert(buf);
        }
    }

    pub(super) fn draw_split(
        &mut self,
        all_buffers: impl IntoIterator<Item = u64>,
        non_rw_buffers: impl IntoIterator<Item = u64>,
    ) {
        self.drew = true;
        self.draw_buffers.extend(all_buffers);
        self.draw_non_rw_buffers.extend(non_rw_buffers);
    }

    /// Whether any prior non-RW draw read, compute dispatch, or CPU copy may still be reading any
    /// buffer in `buffers` (requiring a WAR barrier before a draw writes those SSBOs).
    pub(super) fn has_non_rw_buffer_readers(
        &self,
        buffers: impl IntoIterator<Item = u64>,
    ) -> bool {
        if self.draw_non_rw_buffers.is_empty()
            && self.dispatch_buffers.is_empty()
            && self.copied_buffers.is_empty()
        {
            return false;
        }
        buffers.into_iter().any(|buf| {
            self.draw_non_rw_buffers.contains(&buf)
                || self.dispatch_buffers.contains(&buf)
                || self.copied_buffers.contains(&buf)
        })
    }

    /// Clears non-RW graphics buffer readers after `wait_for_ssbo_readers` drains them before
    /// graphics shader writes.
    pub(super) fn on_wait_for_ssbo_readers(&mut self) {
        self.draw_non_rw_buffers.clear();
    }

    pub(super) fn dispatch<'a>(
        &mut self,
        buffers: impl IntoIterator<Item = u64>,
        surfaces: impl IntoIterator<Item = &'a ResidentSurfaceKey>,
        reads_heap: bool,
    ) {
        self.dispatch_buffers.extend(buffers);
        self.dispatch_surfaces.extend(surfaces.into_iter().cloned());
        self.dispatch_reads_heap |= reads_heap;
    }

    pub(super) fn copy_buffer(&mut self, buffer: u64) {
        self.copied_buffers.insert(buffer);
    }

    /// The stages that may still read what a compute program writes. `graphics` are the ones in
    /// which draws read.
    pub(super) fn before_writes<'a>(
        &self,
        buffers: impl IntoIterator<Item = u64>,
        surfaces: impl IntoIterator<Item = &'a ResidentSurfaceKey>,
        graphics: Stg,
    ) -> Stg {
        let mut stages = Stg::empty();
        for buffer in buffers {
            if self.draw_buffers.contains(&buffer) {
                stages |= graphics;
            }
            if self.dispatch_buffers.contains(&buffer) {
                stages |= Stg::COMPUTE_SHADER;
            }
            if self.copied_buffers.contains(&buffer) {
                stages |= Stg::TRANSFER;
            }
        }
        for surface in surfaces {
            if self.drew {
                stages |= graphics;
            }
            if self.dispatch_reads_heap || self.dispatch_surfaces.contains(surface) {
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
            self.drew = false;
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
    use crate::resident_surfaces::tests::dummy_key;

    const GRAPHICS: Stg = Stg::VERTEX_SHADER;
    const COMPUTE: Stg = Stg::COMPUTE_SHADER;

    #[test]
    fn a_program_waits_only_for_the_readers_of_what_it_writes() {
        let [read, other] = [0x1000, 0x8000].map(|at| dummy_key(at, 0x1000, false));
        let mut reads = PendingReads::default();
        reads.dispatch([1], [&read], false);
        let stages = |reads: &PendingReads, buffer: u64, surface: Option<&ResidentSurfaceKey>| {
            reads.before_writes([buffer], surface, GRAPHICS)
        };
        assert_eq!(stages(&reads, 2, Some(&other)), Stg::empty());
        assert_eq!(stages(&reads, 1, None), COMPUTE);
        assert_eq!(stages(&reads, 2, Some(&read)), COMPUTE);

        // Nobody knows which surfaces a draw reads.
        reads.draw([3]);
        assert_eq!(stages(&reads, 1, None), COMPUTE);
        assert_eq!(stages(&reads, 3, None), GRAPHICS);
        assert_eq!(stages(&reads, 2, Some(&other)), GRAPHICS);
        reads.copy_buffer(4);
        assert_eq!(stages(&reads, 4, None), Stg::TRANSFER);
        reads.copied_surface = true;
        reads.dispatch([], [], true);
        assert_eq!(stages(&reads, 3, None), GRAPHICS);
        let all = GRAPHICS | COMPUTE | Stg::TRANSFER;
        assert_eq!(stages(&reads, 2, Some(&other)), all);

        reads.barrier(COMPUTE | GRAPHICS, Stg::HOST | Stg::FRAGMENT_SHADER);
        assert_eq!(stages(&reads, 2, Some(&other)), all);
        reads.barrier(COMPUTE, COMPUTE);
        let left = GRAPHICS | Stg::TRANSFER;
        assert_eq!(stages(&reads, 1, Some(&read)), left);
        reads.barrier(Stg::TRANSFER, Stg::ALL_COMMANDS);
        assert_eq!(stages(&reads, 3, Some(&read)), GRAPHICS);
        assert_eq!(stages(&reads, 4, None), Stg::empty());
        reads.barrier(Stg::VERTEX_INPUT | GRAPHICS, COMPUTE);
        assert_eq!(stages(&reads, 3, Some(&read)), Stg::empty());
    }
}
