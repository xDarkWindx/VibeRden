//! What the data stage does with the constants that the front looked up for it
//! ([`viberden_gpu_core::maxwell::ConstantsTracker`]): it takes the bytes that are still right.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use viberden_gpu_core::maxwell::{
    ConstantWindow, ConstantsAhead, ConstantsAheadCheck, ConstantsShared, DrawConstantNeeds,
    FoundConstants, GpuMemoryBus, NativeRootTables,
};
use viberden_policy::ConstantsAheadMode;
use viberden_types::{ByteLen, GpuVAddr};

use super::data_stage::DataStage;

/// Batched back-end counters for [`GivenConstants`], flushed every 64 draws to avoid per-draw
/// atomic RMWs on `ConstantsCounters`.
#[derive(Debug, Default)]
pub(super) struct LocalBackAheadCounters {
    taken: u64,
    compared: u64,
    refused_needs: u64,
    refused_mapping: u64,
    refused_written: u64,
    refused_gpu: u64,
    draws_since_flush: u32,
}

impl LocalBackAheadCounters {
    #[inline]
    pub(super) fn flush(&mut self, shared: &ConstantsShared) {
        let add = |dst: &AtomicU64, src: &mut u64| {
            let n = *src;
            if n != 0 {
                *src = 0;
                dst.fetch_add(n, Ordering::Relaxed);
            }
        };
        let c = &shared.counters;
        add(&c.taken, &mut self.taken);
        add(&c.compared, &mut self.compared);
        add(&c.refused_needs, &mut self.refused_needs);
        add(&c.refused_mapping, &mut self.refused_mapping);
        add(&c.refused_written, &mut self.refused_written);
        add(&c.refused_gpu, &mut self.refused_gpu);
        self.draws_since_flush = 0;
    }

    #[inline]
    pub(super) fn record_fast_batch(
        &mut self,
        shared: &ConstantsShared,
        taken: u64,
        compared: u64,
    ) {
        self.taken = self.taken.saturating_add(taken);
        self.compared = self.compared.saturating_add(compared);
        self.draws_since_flush = self.draws_since_flush.saturating_add(1);
        if self.draws_since_flush >= 64 {
            self.flush(shared);
        }
    }
}

/// Constants from the front, on the way into one draw.
pub(super) struct GivenConstants<'a> {
    pub(super) shared: &'a ConstantsShared,
    ahead: &'a mut ConstantsAhead,
    /// Which window comes next.
    at: usize,
    /// Whether the front took the shaders to need what they do.
    needs_match: bool,
    is_mapping_the_same: bool,
    /// [`ConstantWindow::lens`].
    is_zero_past_range: bool,
    prechecked: [ConstantsAheadCheck; 32],
    prechecked_len: usize,
    taken: u64,
    compared: u64,
    refused_mapping: u64,
    refused_written: u64,
    refused_gpu: u64,
}

impl<'a> GivenConstants<'a> {
    pub(super) fn new(
        ahead: &'a mut ConstantsAhead,
        shared: &'a ConstantsShared,
        mapping: (Option<u64>, Option<u64>),
        is_zero_past_range: bool,
        bus: &dyn GpuMemoryBus,
    ) -> Self {
        let told = ahead.needs.as_ref();
        let needs_match = told.is_some_and(|needs| needs.is_zero_past_range == is_zero_past_range);
        let is_mapping_the_same = mapping == (Some(ahead.mapping.0), Some(ahead.mapping.1));
        let mut prechecked = [ConstantsAheadCheck::Unchecked; 32];
        let prechecked_len = if needs_match && is_mapping_the_same && !ahead.found.is_empty() {
            if bus.verify_constants_ahead_batch(&ahead.found, &mut prechecked) {
                ahead.found.len().min(prechecked.len())
            } else {
                0
            }
        } else {
            0
        };
        Self {
            shared,
            at: 0,
            needs_match,
            is_zero_past_range,
            is_mapping_the_same,
            prechecked,
            prechecked_len,
            ahead,
            taken: 0,
            compared: 0,
            refused_mapping: 0,
            refused_written: 0,
            refused_gpu: 0,
        }
    }

    pub(super) fn verifies(&self) -> bool {
        self.shared.mode() == ConstantsAheadMode::Verify
    }

    /// The bytes of the next window, of which the guest bound `size` bytes at `va`, if they are
    /// right.
    #[inline]
    pub(super) fn next(
        &mut self,
        window: ConstantWindow,
        bound: Option<(u64, u32)>,
        bus: &dyn GpuMemoryBus,
    ) -> Option<Arc<FoundConstants>> {
        let at = self.at;
        self.at = at.saturating_add(1);
        if !self.needs_match {
            return None;
        }
        let expected = self
            .ahead
            .needs
            .as_ref()
            .and_then(|needs| needs.windows.get(at));
        if expected != Some(&window) {
            self.needs_match = false;
            return None;
        }
        let found = self.ahead.found.get_mut(at)?.take()?;
        let (va, size) = bound?;
        let (read, len) = window.lens(size, self.is_zero_past_range);
        if (found.va, found.read) != (va, read) || found.bytes_len != len {
            return None;
        }
        if at < self.prechecked_len
            && let Some(&status) = self.prechecked.get(at)
            && status != ConstantsAheadCheck::Unchecked
        {
            return match status {
                ConstantsAheadCheck::Clean => {
                    self.taken = self.taken.saturating_add(1);
                    Some(found)
                }
                ConstantsAheadCheck::EqualBytes => {
                    self.compared = self.compared.saturating_add(1);
                    self.taken = self.taken.saturating_add(1);
                    Some(found)
                }
                ConstantsAheadCheck::OwedByGpu => {
                    self.refused_gpu = self.refused_gpu.saturating_add(1);
                    None
                }
                ConstantsAheadCheck::Changed => {
                    self.refused_written = self.refused_written.saturating_add(1);
                    None
                }
                ConstantsAheadCheck::Unchecked => None,
            };
        }
        let len = u64::from(read);
        // Something is mapped otherwise by now, which is hardly ever this.
        if !self.is_mapping_the_same
            && bus.resolve_single_span_phys(GpuVAddr::new(found.va), ByteLen::new(len))
                != Some(found.phys)
        {
            self.refused_mapping = self.refused_mapping.saturating_add(1);
            return None;
        }
        // Asked first: what the GPU owes moves the number below before it is no longer owed.
        if bus.owes_physical_range(found.phys, len) {
            self.refused_gpu = self.refused_gpu.saturating_add(1);
            return None;
        }
        let region = usize::try_from(found.phys >> 21).ok()?;
        if bus.physical_region_non_inline_write_epoch(region) != Some(found.writes) {
            // Pre-staged windows have no CPU-side slice; reject cleanly so `gpu-back` rescues
            // from guest DRAM without reading back write-combined Vulkan memory.
            if found.bytes.is_pre_staged() {
                self.refused_written = self.refused_written.saturating_add(1);
                return None;
            }
            // Somebody wrote to the memory around them. They are right if they are in memory.
            let bytes = found.bytes.get(..usize::try_from(len).ok()?)?;
            if bus.bytes_equal_physical(found.phys, bytes) != Some(true) {
                self.refused_written = self.refused_written.saturating_add(1);
                return None;
            }
            self.compared = self.compared.saturating_add(1);
        }
        self.taken = self.taken.saturating_add(1);
        Some(found)
    }

    /// The draw has all its constants. Tells the front what the shaders need if it did not know;
    /// `needs` finds that out.
    #[cfg(test)]
    pub(super) fn finish(self, needs: impl FnOnce() -> DrawConstantNeeds) {
        let mut acc = LocalBackAheadCounters::default();
        let shared = self.shared;
        self.finish_into(&mut acc, needs);
        acc.flush(shared);
    }

    /// Accumulates draw counters into `acc` (flushing every 64 draws) to avoid per-draw atomic
    /// RMWs on `ConstantsCounters`.
    pub(super) fn finish_into(
        self,
        acc: &mut LocalBackAheadCounters,
        needs: impl FnOnce() -> DrawConstantNeeds,
    ) {
        acc.taken = acc.taken.saturating_add(self.taken);
        acc.compared = acc.compared.saturating_add(self.compared);
        acc.refused_written = acc.refused_written.saturating_add(self.refused_written);
        acc.refused_gpu = acc.refused_gpu.saturating_add(self.refused_gpu);
        acc.refused_mapping = acc.refused_mapping.saturating_add(self.refused_mapping);
        let windows = self
            .ahead
            .needs
            .as_ref()
            .map_or(0, |needs| needs.windows.len());
        let mut flush_now = false;
        if !self.needs_match || windows != self.at {
            acc.refused_needs = acc.refused_needs.saturating_add(1);
            self.shared.tell_needs(self.ahead.programs, needs());
            flush_now = true;
        }
        // Clear `ahead.found` while hot in L1d (entries are already mostly `None` from `.take()`)
        // so `gpu-front`'s `clear_for_recycle` skips touching the buffer cold.
        self.ahead.found.clear();
        acc.draws_since_flush = acc.draws_since_flush.saturating_add(1);
        if flush_now || acc.draws_since_flush >= 64 {
            acc.flush(self.shared);
        }
    }
}

/// Adds what the shader of one stage needs.
pub(super) fn add_needs(
    needs: &mut DrawConstantNeeds,
    group: usize,
    resources: &viberden_shader::ResourceInfo,
) {
    let (cpu_fixed, uses_bindless) = super::cbufs::split_draw_stage_cpu_read_cbuf_mask(resources);
    for cbuf in &resources.cbufs {
        if !NativeRootTables::is_bank(cbuf.binding) {
            let win_idx = needs.windows.len();
            needs
                .windows
                .push(window_of(group, cbuf, resources.dynamic_cbuf_mask));
            if let Some(win_bit) = u32::try_from(win_idx)
                .ok()
                .and_then(|i| 1_u32.checked_shl(i))
            {
                let is_fixed_cpu = 1_u32
                    .checked_shl(cbuf.binding)
                    .is_none_or(|b| (cpu_fixed & b) != 0);
                if !is_fixed_cpu {
                    needs.gpu_only_mask |= win_bit;
                    if uses_bindless {
                        needs.bindless_stage_mask |= win_bit;
                    }
                }
            }
        }
    }
}

/// What a shader reads of one constant buffer.
pub(super) fn window_of(
    group: usize,
    cbuf: &viberden_shader::CbufBinding,
    dynamic_cbuf_mask: u32,
) -> ConstantWindow {
    let is_picked = |bit| dynamic_cbuf_mask & bit != 0;
    ConstantWindow {
        group: u8::try_from(group).unwrap_or(u8::MAX),
        slot: u8::try_from(cbuf.binding).unwrap_or(u8::MAX),
        whole: 1_u32.checked_shl(cbuf.binding).is_some_and(is_picked),
        declared: (cbuf.max_byte_offset / 16)
            .saturating_add(1)
            .saturating_mul(16),
    }
}

impl DataStage {
    /// What [`GivenConstants`] are made of for the draw that comes.
    pub(super) fn constants_of_draw<'a>(
        constants: &'a mut Option<Box<ConstantsAhead>>,
        shared: &'a ConstantsShared,
    ) -> Option<(&'a mut ConstantsAhead, &'a ConstantsShared)> {
        Some((constants.as_deref_mut()?, shared))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use viberden_gpu_core::maxwell::{ConstBytes, GpuExecError, GpuMemoryReader};
    use viberden_shader::{CbufBinding, ResourceInfo};

    const VA: u64 = 0x5000;
    const PHYS: u64 = 0x9000;

    /// Memory with `byte` everywhere, which the GPU sees `offset` bytes higher.
    struct Bus {
        byte: u8,
        offset: u64,
        writes: u64,
        /// What the GPU wrote and memory does not have yet.
        owed: std::ops::Range<u64>,
    }

    impl GpuMemoryReader for Bus {
        fn read_gpu(&mut self, _gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
            dst.fill(self.byte);
            Ok(())
        }
    }

    impl GpuMemoryBus for Bus {
        fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
            Ok(())
        }

        fn gpu_ticks(&self) -> u64 {
            0
        }

        fn physical_region_non_inline_write_epoch(&self, region_idx: usize) -> Option<u64> {
            (region_idx == 0).then_some(self.writes)
        }

        fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
            gpu_va.get().checked_add(self.offset)
        }

        fn owes_physical_range(&self, phys: u64, len: u64) -> bool {
            phys < self.owed.end && self.owed.start < phys.saturating_add(len)
        }

        fn bytes_equal_physical(&self, _phys: u64, expected: &[u8]) -> Option<bool> {
            Some(expected.iter().all(|&byte| byte == self.byte))
        }
    }

    const BUS: Bus = Bus {
        byte: 3,
        offset: PHYS - VA,
        writes: 4,
        owed: 0..0,
    };
    const WINDOW: ConstantWindow = ConstantWindow {
        group: 1,
        slot: 2,
        whole: false,
        declared: 32,
    };

    /// 20 bytes from memory, and zeros up to 32.
    fn ahead(windows: &[ConstantWindow]) -> ConstantsAhead {
        let mut bytes = [0; 32];
        bytes[..20].fill(3);
        let found = FoundConstants {
            phys: PHYS,
            writes: 4,
            va: VA,
            id: 77,
            read: 20,
            bytes_len: 32,
            ni_wide_epoch: 0,
            ni_page_count: 0,
            request_arm_ro: false,
            ni_page_fines: [0; 16],
            bytes: ConstBytes::from_slice(&bytes),
        };
        let needs = DrawConstantNeeds {
            windows: windows.to_vec(),
            is_zero_past_range: false,
            gpu_only_mask: 0,
            bindless_stage_mask: 0,
        };
        ConstantsAhead {
            programs: 0,
            needs: Some(needs.into()),
            mapping: (5, 6),
            found: vec![Some(Arc::new(found)); windows.len()],
        }
    }

    /// Whether a draw takes the only window that it has.
    fn takes(change: impl FnOnce(&mut Case)) -> bool {
        let mut case = Case {
            ahead: ahead(&[WINDOW]),
            bus: BUS,
            window: WINDOW,
            bound: Some((VA, 20)),
            mapping: (Some(5), Some(6)),
            is_zero_past_range: false,
        };
        change(&mut case);
        let shared = ConstantsShared::new(ConstantsAheadMode::On);
        let is_zero = case.is_zero_past_range;
        let mut given =
            GivenConstants::new(&mut case.ahead, &shared, case.mapping, is_zero, &case.bus);
        assert!(!given.verifies());
        let found = given.next(case.window, case.bound, &case.bus);
        assert!(found.as_ref().is_none_or(|found| found.id == 77));
        found.is_some()
    }

    struct Case {
        ahead: ConstantsAhead,
        bus: Bus,
        window: ConstantWindow,
        bound: Option<(u64, u32)>,
        mapping: (Option<u64>, Option<u64>),
        is_zero_past_range: bool,
    }

    #[test]
    fn constants_are_taken_while_they_are_right() {
        assert!(takes(|_| {}));
        assert!(!takes(|case| case.ahead.needs = None));
        assert!(!takes(|case| case.window.declared = 48));
        assert!(!takes(|case| case.bound = Some((VA + 16, 20))));
        assert!(!takes(|case| case.bound = None));
        assert!(!takes(|case| case.ahead.found[0] = None));
        // The GPU wrote to them, or right behind them.
        assert!(!takes(|case| case.bus.owed = PHYS + 16..PHYS + 17));
        assert!(takes(|case| case.bus.owed = PHYS + 20..PHYS + 64));
    }

    /// The front may have taken the host for another one, or the buffer for a longer one.
    #[test]
    fn constants_of_another_length_are_not_taken() {
        assert!(!takes(|case| case.is_zero_past_range = true));
        assert!(!takes(|case| case.bound = Some((VA, 24))));
        let cut = |case: &mut Case| {
            let found = Arc::make_mut(case.ahead.found[0].as_mut().unwrap());
            found.bytes = ConstBytes::from_slice(&[3; 20]);
        };
        assert!(!takes(cut));
    }

    #[test]
    fn a_write_around_them_or_another_mapping_only_costs_a_look() {
        // The number moved, but memory has the same bytes.
        assert!(takes(|case| case.bus.writes = 5));
        assert!(!takes(|case| {
            case.bus.writes = 5;
            case.bus.byte = 9;
        }));
        // Something else was mapped, or this was.
        assert!(takes(|case| case.mapping.0 = Some(8)));
        assert!(!takes(|case| {
            case.mapping.1 = Some(8);
            case.bus.offset += 0x1000;
        }));
        // Nobody asks while the mapping is the same.
        assert!(takes(|case| case.bus.offset += 0x1000));
    }

    #[test]
    fn the_front_is_told_when_shaders_need_something_else() {
        let shared = ConstantsShared::new(ConstantsAheadMode::On);
        let mapping = (Some(5), Some(6));
        let other = ConstantWindow { slot: 3, ..WINDOW };
        // What it told of, what the shaders need, and whether that is news.
        let cases: [(&[_], &[_], bool); 4] = [
            (&[WINDOW, other], &[WINDOW, other], false),
            (&[WINDOW, other], &[WINDOW], true),
            (&[WINDOW], &[WINDOW, other], true),
            (&[other, WINDOW], &[WINDOW, other], true),
        ];
        for (told, needed, is_news) in cases {
            let mut ahead = ahead(told);
            let mut given = GivenConstants::new(&mut ahead, &shared, mapping, false, &BUS);
            for &window in needed {
                let _ = given.next(window, Some((VA, 20)), &BUS);
            }
            let mut asked = false;
            given.finish(|| {
                asked = true;
                DrawConstantNeeds::default()
            });
            assert_eq!(asked, is_news, "{told:?} {needed:?}");
        }
        assert_eq!(shared.counters.refused_needs.load(Ordering::Relaxed), 3);
        assert_eq!(shared.counters.taken.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn a_shader_needs_the_buffers_that_are_in_memory() {
        let cbuf = |binding, max_byte_offset| CbufBinding {
            binding,
            descriptor_binding: 0,
            max_byte_offset,
        };
        let resources = ResourceInfo {
            cbufs: vec![
                cbuf(2, 31),
                cbuf(NativeRootTables::FIRST_BANK, 15),
                cbuf(5, 0xffff),
            ],
            dynamic_cbuf_mask: 1 << 5,
            ..ResourceInfo::default()
        };
        let mut needs = DrawConstantNeeds::default();
        add_needs(&mut needs, 1, &resources);
        let whole = ConstantWindow {
            slot: 5,
            whole: true,
            declared: 0x1_0000,
            ..WINDOW
        };
        assert_eq!(needs.windows, [WINDOW, whole]);
        assert_eq!(WINDOW.lens(0x100, true), (32, 32));
        assert_eq!(WINDOW.lens(20, true), (20, 32));
        assert_eq!(whole.lens(0x120, true), (0x120, 0x200));
        assert_eq!(whole.lens(0x120, false), (0x120, 0x1_0000));
        assert_eq!(whole.lens(0x2_0000, true), (0x1_0000, 0x1_0000));
    }
}
