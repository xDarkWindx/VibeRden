//! A memory bus for tests on which the guest writes in the middle of whatever a cache does.
//!
//! It publishes a write in the order in which `HostMemory` does, one step at a time, and any call
//! to the bus may be when the next steps happen. A cache that keeps a number which it read too late
//! then has old bytes, and nothing tells it so.
#![expect(
    clippy::arithmetic_side_effects,
    reason = "a test may stop where a place lies outside of its few pages"
)]

use std::cell::RefCell;

use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, GpuMemoryReader};
use viberden_types::{ByteLen, ContentEpoch, GpuVAddr, PageIndex};

use crate::by_address::tests::Dice;

pub(super) const PAGE: usize = 0x1000;
pub(super) const PAGES: usize = 8;
/// Half of the pages are in one region of 2 MiB and half in the next. The memory is mapped one to
/// one.
pub(super) const VA: u64 = 0x1_0020_0000 - 4 * 0x1000;

#[derive(Debug, Clone, Copy)]
enum Step {
    /// The rest is in the order of the list, under the lock of the page ledger.
    Bytes(usize, u8),
    /// The page is not watched from here on.
    Ledger(usize),
    BeginWrite,
    Region(usize),
    BeginArmed,
    ArmedRegion(usize),
    Armed,
    NonInline,
    Global,
    Settled,
    /// The store of a CPU core, which faults on a page that is watched and then runs again. It
    /// leaves no trace on others.
    Store(usize, u8),
}

struct Memory {
    ram: Vec<u8>,
    dice: Dice,
    /// What is left of the write under way, the next step last.
    steps: Vec<Step>,
    /// One in so many steps of the guest happens at a call. None at 0.
    odds: u64,
    /// One in so many reads fails while the guest writes. None at 0.
    lost_reads: u64,
    /// Whether a store left no trace since the last look at this.
    is_silent: bool,
    /// How often bytes were read or compared.
    looks: usize,
    is_armed: [bool; PAGES],
    pages: [u64; PAGES],
    regions: [u64; 2],
    armed_regions: [u64; 2],
    armed: u64,
    global: u64,
    non_inline: u64,
    begun_write: u64,
    settled: u64,
    begun_armed: u64,
}

impl Memory {
    fn publish(&mut self, page: usize, bytes: Option<(usize, u8)>) {
        // The last step first.
        self.steps
            .extend([Step::Settled, Step::Global, Step::NonInline]);
        if self.is_armed[page] {
            let region = page * 2 / PAGES;
            self.steps
                .extend([Step::Armed, Step::ArmedRegion(region), Step::BeginArmed]);
        }
        let region = page * 2 / PAGES;
        self.steps
            .extend([Step::Region(region), Step::BeginWrite, Step::Ledger(page)]);
        if let Some((at, value)) = bytes {
            self.steps.push(Step::Bytes(at, value));
        }
    }

    fn run(&mut self, step: Step) {
        match step {
            Step::Bytes(at, value) => self.ram[at] = value,
            Step::BeginWrite => self.begun_write += 1,
            Step::Region(region) => self.regions[region] += 1,
            Step::Ledger(page) => {
                self.pages[page] += 1;
                self.is_armed[page] = false;
            }
            Step::BeginArmed => self.begun_armed += 1,
            Step::ArmedRegion(region) => self.armed_regions[region] += 1,
            Step::Armed => self.armed += 1,
            Step::NonInline => self.non_inline += 1,
            Step::Global => self.global += 1,
            Step::Settled => self.settled = self.begun_write,
            Step::Store(at, value) if self.is_armed[at / PAGE] => {
                self.steps.push(Step::Store(at, value));
                self.publish(at / PAGE, None);
            }
            Step::Store(at, value) => {
                self.ram[at] = value;
                self.is_silent = true;
            }
        }
    }

    /// Any call may be when the guest goes on.
    fn pass(&mut self) {
        while self.odds != 0 && self.dice.roll(self.odds) != 0 {
            if self.dice.roll(8) == 0 {
                // Another core, which waits for nobody where the page is not watched.
                let (at, value) = self.any_place();
                if !self.is_armed[at / PAGE] {
                    self.run(Step::Store(at, value));
                }
            }
            let Some(step) = self.steps.pop() else {
                return self.start();
            };
            self.run(step);
        }
    }

    fn any_place(&mut self) -> (usize, u8) {
        let at = usize::try_from(self.dice.roll((PAGES * PAGE) as u64)).unwrap() & !63;
        (at, u8::try_from(self.dice.roll(256)).unwrap())
    }

    fn start(&mut self) {
        let (at, value) = self.any_place();
        if self.dice.roll(2) == 0 {
            self.steps.push(Step::Store(at, value));
        } else {
            self.publish(at / PAGE, Some((at, value)));
        }
    }

    /// Waits for the lock of the ledger, which a write holds until it is told of everywhere.
    fn lock(&mut self) {
        while let Some(&step) = self.steps.last()
            && !matches!(step, Step::Store(..))
        {
            self.steps.pop();
            self.run(step);
        }
    }
}

pub(super) struct RacingBus(RefCell<Memory>);

impl RacingBus {
    pub(super) fn new(seed: u64) -> Self {
        Self(RefCell::new(Memory {
            ram: vec![0; PAGES * PAGE],
            dice: Dice(seed),
            steps: Vec::new(),
            odds: 0,
            lost_reads: 0,
            is_silent: false,
            looks: 0,
            is_armed: [false; PAGES],
            pages: [1; PAGES],
            regions: [1; 2],
            armed_regions: [1; 2],
            armed: 1,
            global: 1,
            non_inline: 1,
            begun_write: 1,
            settled: 1,
            begun_armed: 1,
        }))
    }

    pub(super) fn roll(&mut self, sides: u64) -> u64 {
        self.0.get_mut().dice.roll(sides)
    }

    /// From now on the guest writes while others use the bus.
    pub(super) fn race(&mut self) {
        self.0.get_mut().odds = 3;
    }

    /// Lets one in `odds` reads fail during a race, as when memory is unmapped for a moment.
    pub(super) fn lose_reads(&mut self, odds: u64) {
        self.0.get_mut().lost_reads = odds;
    }

    /// Finishes the write under way and lets nobody begin another. `true` if a store left no trace
    /// since the last time, so that only the next submission has to see it.
    pub(super) fn settle(&mut self) -> bool {
        let memory = self.0.get_mut();
        memory.odds = 0;
        while let Some(step) = memory.steps.pop() {
            memory.run(step);
        }
        std::mem::take(&mut memory.is_silent)
    }

    pub(super) fn ram(&mut self) -> &[u8] {
        &self.0.get_mut().ram
    }

    pub(super) fn looks(&mut self) -> usize {
        self.0.get_mut().looks
    }

    /// A write that is told of everywhere before anybody asks.
    pub(super) fn write(&mut self, at: usize, value: u8) {
        let memory = self.0.get_mut();
        memory.lock();
        memory.publish(at / PAGE, Some((at, value)));
        memory.lock();
    }

    /// The store of a CPU core, which nobody hears of where the page is not watched.
    pub(super) fn store(&mut self, at: usize, value: u8) {
        let memory = self.0.get_mut();
        memory.lock();
        memory.steps.push(Step::Store(at, value));
        while let Some(step) = memory.steps.pop() {
            memory.run(step);
        }
    }

    /// Constants that the GPU writes from its own commands, on the thread that reads, too.
    pub(super) fn write_inline(&mut self, at: usize, bytes: &[u8]) {
        let memory = self.0.get_mut();
        memory.lock();
        memory.ram[at..at + bytes.len()].copy_from_slice(bytes);
        let non_inline = memory.non_inline;
        let left = std::mem::take(&mut memory.steps);
        memory.publish(at / PAGE, None);
        memory.lock();
        memory.steps = left;
        memory.non_inline = non_inline;
    }

    fn now<T>(&self, read: impl FnOnce(&mut Memory) -> T) -> T {
        let mut memory = self.0.borrow_mut();
        memory.pass();
        read(&mut memory)
    }

    fn look<T>(&self, read: impl FnOnce(&[u8]) -> T) -> T {
        self.now(|memory| {
            memory.looks += 1;
            read(&memory.ram)
        })
    }

    fn locked<T>(&self, read: impl FnOnce(&mut Memory) -> T) -> T {
        self.now(|memory| {
            memory.lock();
            read(memory)
        })
    }

    fn page_of(page: PageIndex) -> usize {
        usize::try_from(page.get() - (VA >> 12)).unwrap()
    }

    fn region_of(region: usize) -> Option<usize> {
        region.checked_sub(usize::try_from(VA >> 21).unwrap())
    }
}

impl GpuMemoryReader for RacingBus {
    fn read_gpu(&mut self, gpu_va: GpuVAddr, dst: &mut [u8]) -> Result<(), GpuExecError> {
        let at = usize::try_from(gpu_va.get() - VA).unwrap();
        let memory = self.0.get_mut();
        if memory.odds != 0 && memory.lost_reads != 0 && memory.dice.roll(memory.lost_reads) == 0 {
            let len = ByteLen::new(dst.len() as u64);
            return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
        }
        // The guest writes in the middle of long reads, too.
        for (part, bytes) in dst.chunks_mut(PAGE).enumerate() {
            let at = at + part * PAGE;
            self.look(|ram| bytes.copy_from_slice(&ram[at..at + bytes.len()]));
        }
        Ok(())
    }
}

impl GpuMemoryBus for RacingBus {
    fn write_gpu(&mut self, _gpu_va: GpuVAddr, _src: &[u8]) -> Result<(), GpuExecError> {
        Ok(())
    }

    fn increment_syncpoint(&mut self, _id: u32) -> Result<(), GpuExecError> {
        Ok(())
    }

    fn gpu_ticks(&self) -> u64 {
        0
    }

    fn global_write_epoch(&self) -> Option<u64> {
        Some(self.now(|memory| memory.global))
    }

    fn non_inline_write_epoch(&self) -> Option<u64> {
        Some(self.now(|memory| memory.non_inline))
    }

    fn armed_invalidation_epoch(&self) -> Option<u64> {
        Some(self.now(|memory| memory.armed))
    }

    fn begun_write_epoch(&self) -> Option<u64> {
        Some(self.now(|memory| memory.begun_write))
    }

    fn settled_write_epoch(&self) -> Option<u64> {
        Some(self.now(|memory| memory.settled))
    }

    fn begun_armed_invalidation_epoch(&self) -> Option<u64> {
        Some(self.now(|memory| memory.begun_armed))
    }

    fn physical_region_write_epoch(&self, region_idx: usize) -> Option<u64> {
        let region = Self::region_of(region_idx)?;
        self.now(|memory| memory.regions.get(region).copied())
    }

    /// One region after the other, as `HostMemory` reads them. The numbers only grow, so a sum
    /// tells of each change.
    fn region_write_epoch_for_gpu_range(&self, gpu_va: GpuVAddr, len: ByteLen) -> Option<u64> {
        let last = gpu_va.get() + len.get() - 1;
        let regions =
            usize::try_from(gpu_va.get() >> 21).ok()?..=usize::try_from(last >> 21).ok()?;
        regions
            .map(|region| self.physical_region_write_epoch(region))
            .sum()
    }

    fn physical_region_armed_invalidation_epoch(&self, region_idx: usize) -> Option<u64> {
        let region = Self::region_of(region_idx)?;
        self.now(|memory| memory.armed_regions.get(region).copied())
    }

    fn gmmu_mapping_generation(&self) -> Option<u64> {
        Some(1)
    }

    fn host_mapping_epoch(&self) -> Option<u64> {
        Some(1)
    }

    fn resolve_single_span_phys(&self, gpu_va: GpuVAddr, _len: ByteLen) -> Option<u64> {
        Some(gpu_va.get())
    }

    fn resolve_gpu_physical_ranges(
        &self,
        gpu_va: GpuVAddr,
        len: ByteLen,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuExecError> {
        if gpu_va.get() < VA || gpu_va.get() + len.get() > VA + (PAGES * PAGE) as u64 {
            return Err(GpuExecError::UnmappedGpuVa { gpu_va, len });
        }
        out.push((gpu_va.get(), len.get()));
        Ok(())
    }

    fn bytes_equal_physical(&self, phys: u64, expected: &[u8]) -> Option<bool> {
        let at = usize::try_from(phys - VA).unwrap();
        Some(self.look(|ram| ram[at..at + expected.len()] == *expected))
    }

    fn read_physical_bytes(&self, phys: u64, dst: &mut [u8]) -> bool {
        let at = usize::try_from(phys - VA).unwrap();
        self.look(|ram| dst.copy_from_slice(&ram[at..at + dst.len()]));
        true
    }

    fn arm_ro_gpu_range(
        &mut self,
        gpu_va: GpuVAddr,
        len: ByteLen,
    ) -> Result<Option<Vec<(PageIndex, ContentEpoch)>>, GpuExecError> {
        let pages = gpu_va.get() >> 12..=(gpu_va.get() + len.get() - 1) >> 12;
        Ok(Some(self.locked(|memory| {
            let arm = |page| {
                let page = PageIndex::new(page);
                memory.is_armed[Self::page_of(page)] = true;
                (page, ContentEpoch::new(memory.pages[Self::page_of(page)]))
            };
            pages.map(arm).collect()
        })))
    }

    fn validate_gpu_page_epochs(&self, stamps: &[(PageIndex, ContentEpoch)]) -> bool {
        let mut dirty = Vec::new();
        self.find_dirty_gpu_pages(stamps, &mut dirty) && dirty.is_empty()
    }

    fn validate_gpu_page_epochs_for_range(
        &self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
        stamps: &[(PageIndex, ContentEpoch)],
    ) -> bool {
        self.validate_gpu_page_epochs(stamps)
    }

    fn validate_gpu_page_mapping(
        &self,
        _gpu_va: GpuVAddr,
        _len: ByteLen,
        _stamps: &[(PageIndex, ContentEpoch)],
    ) -> bool {
        true
    }

    fn find_dirty_gpu_pages(
        &self,
        stamps: &[(PageIndex, ContentEpoch)],
        out_dirty_pages: &mut Vec<PageIndex>,
    ) -> bool {
        self.locked(|memory| {
            let is_old = |&&(page, epoch): &&(PageIndex, ContentEpoch)| {
                ContentEpoch::new(memory.pages[Self::page_of(page)]) != epoch
            };
            out_dirty_pages.extend(stamps.iter().filter(is_old).map(|&(page, _)| page));
        });
        true
    }

    fn refresh_dirty_gpu_page_epochs(
        &self,
        stamps: &mut [(PageIndex, ContentEpoch)],
        out_dirty_indices: &mut Vec<usize>,
    ) -> bool {
        self.locked(|memory| {
            for (at, (page, epoch)) in stamps.iter_mut().enumerate() {
                let now = ContentEpoch::new(memory.pages[Self::page_of(*page)]);
                if std::mem::replace(epoch, now) != now {
                    out_dirty_indices.push(at);
                }
            }
        });
        true
    }
}
