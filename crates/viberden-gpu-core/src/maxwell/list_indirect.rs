//! Pure Layer 1 SL-5 GPU-written indirect command-list tracking (`#![forbid(unsafe_code)]`).
//!
//! Carries GPU-written GPFIFO macro-argument entries (`AmpereCompute` 1–3 words, `Ampere3d` 2
//! words) from `GPUFront` to `GPUBack` via tagged placeholders (`0xF1A9_0000 | (slot << 2) | w`)
//! so the host GPU snapshots the words into a device-local indirect buffer and executes
//! `vkCmdDispatchIndirect` / `vkCmdDrawIndirect` / `vkCmdDrawMeshTasksIndirectEXT` without
//! draining `GPUBack` or landing GPU-written culling buffers to CPU memory.
//!
//! Verified against `Vibeden/src/video_core/gpu_written_list_indirect.h` and
//! `Vibeden/src/video_core/gpu_written_list_indirect_front.h`.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};

#[derive(Default)]
struct U64MixHasher(u64);

impl Hasher for U64MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self
                .0
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(u64::from(b));
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (i ^ (i >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
}

type FastU64Map<V> = HashMap<u64, V, BuildHasherDefault<U64MixHasher>>;

use viberden_hw_spec::maxwell::MaxwellEngineClass;

use super::mme_turing::{
    TURING_MME_DRAM_WORDS, TURING_MME_GPR_COUNT, TuringMmeInstruction, TuringMmeProgramSnapshot,
};
use super::reg_file::ShadowRamControl;

/// Number of device-local indirect list slots managed by [`ListSlotTable`].
pub const SLOT_COUNT: u32 = 4096;
/// Maximum 32-bit parameter words held in one slot (5 words for `VkDrawIndexedIndirectCommand`).
pub const SLOT_WORDS: u32 = 5;
/// Exact 32-bit parameter words of a carried compute grid dispatch (`x, y, z`).
pub const COMPUTE_SLOT_WORDS: u32 = 3;
/// Exact 32-bit parameter words of a carried 3D array-draw entry (`count` and `first`).
pub const DRAW_CALL_WORDS: u32 = 2;
/// Exact 32-bit parameter words of a carried 3D indexed-draw entry (`VkDrawIndexedIndirectCommand`).
pub const INDEXED_DRAW_CALL_WORDS: u32 = 5;

/// Magic upper 16 bits tagging carried placeholder words.
///
/// Even for `slot = 0`, `placeholder(0, 0) = 0xF1A9_0000 != 0`,
/// `(placeholder(0, 1) & 0xFFFF) = 1 != 0`, and `(placeholder(0, 2) & 0xFFFF) = 2 != 0`, so
/// QMD empty-grid checks never drop a carried compute dispatch.
pub const PLACEHOLDER_MAGIC: u32 = 0xF1A9_0000;

/// First method word offset of macro invocation registers (`0x0E00`).
pub const MACRO_REGISTERS_START: u16 = 0x0E00;
/// Maxwell/Ampere 3D `VERTEX_BUFFER_FIRST` (`0x035D`).
pub const DRAW_FIRST_REGISTER: u16 = 0x035D;
/// Maxwell/Ampere 3D `VERTEX_BUFFER_COUNT` (`0x035E`).
pub const DRAW_COUNT_REGISTER: u16 = 0x035E;
/// Maxwell/Ampere 3D `SHADOW_RAM_CONTROL` (`0x0049`).
pub const SHADOW_RAM_CONTROL_3D: u16 = 0x0049;

/// Ampere Compute I2M `LINE_COUNT` (`0x0061`).
pub const UPLOAD_LINE_COUNT: u16 = 0x0061;
/// Ampere Compute I2M `LAUNCH_EXEC` (`0x006C`).
pub const UPLOAD_EXEC: u16 = 0x006C;
/// Ampere Compute I2M `LOAD_INLINE_DATA` (`0x006D`).
pub const UPLOAD_DATA: u16 = 0x006D;
/// First inline QMD grid word register (`0x00C8 + 12 = 0x00D4`).
pub const INLINE_QMD_GRID_FIRST: u16 = 0x00D4;
/// Last inline QMD grid word register (`0x00C8 + 14 = 0x00D6`).
pub const INLINE_QMD_GRID_LAST: u16 = 0x00D6;
/// First MME64 program upload register (`0x0045`).
pub const MACRO_CODE_FIRST: u16 = 0x0045;
/// Last MME64 program upload register (`0x0048`).
pub const MACRO_CODE_LAST: u16 = 0x0048;

/// Maximum MME64 instructions stepped during a tagged dry run.
const MAX_TAGGED_STEPS: u32 = 1_000_000;

/// Encodes the placeholder for `word` (`0..SLOT_WORDS`) of `slot` (`0..SLOT_COUNT`).
#[inline]
#[must_use]
pub const fn placeholder(slot: u32, word: u32) -> u32 {
    PLACEHOLDER_MAGIC | (slot << 3) | (word & 7)
}

/// Extracts the slot index (`0..SLOT_COUNT`) from a placeholder word.
#[inline]
#[must_use]
pub const fn placeholder_slot(value: u32) -> u32 {
    (value & 0xFFFF) >> 3
}

/// Extracts the word index (`0..SLOT_WORDS`) from a placeholder word.
#[inline]
#[must_use]
pub const fn placeholder_word(value: u32) -> u32 {
    value & 7
}

/// Returns `true` if `value` is a valid SL-5 placeholder word.
#[inline]
#[must_use]
pub const fn is_placeholder(value: u32) -> bool {
    (value & 0xFFFF_0000) == PLACEHOLDER_MAGIC
        && (value & 7) < SLOT_WORDS
        && placeholder_slot(value) < SLOT_COUNT
}

/// Returns `Some(slot)` iff `(x, y, z)` are placeholders `0, 1, 2` of the same slot in order.
#[inline]
#[must_use]
pub const fn grid_slot(x: u32, y: u32, z: u32) -> Option<u32> {
    if !is_placeholder(x) {
        return None;
    }
    let slot = placeholder_slot(x);
    if x == placeholder(slot, 0) && y == placeholder(slot, 1) && z == placeholder(slot, 2) {
        Some(slot)
    } else {
        None
    }
}

/// Which word (`0` or `1`) of a carried 2-word 3D entry supplies `vertex_count` and `first_vertex`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ListDrawWords {
    /// Word index (`0` or `1`) moved into `VERTEX_BUFFER_COUNT` (`0x035E`).
    pub count: u8,
    /// Word index (`0` or `1`) moved into `VERTEX_BUFFER_FIRST` (`0x035D`).
    pub first: u8,
}

impl ListDrawWords {
    #[inline]
    const fn encode_u8(self) -> u8 {
        1_u8.wrapping_add(((self.count & 1) << 1) | (self.first & 1))
    }

    #[inline]
    const fn decode_u8(raw: u8) -> Option<Self> {
        if raw == 0 || raw > 4 {
            return None;
        }
        let bits = raw.wrapping_sub(1);
        Some(Self {
            count: (bits >> 1) & 1,
            first: bits & 1,
        })
    }
}

/// Classification of a mid-method GPFIFO entry eligible for SL-5 indirect carrying.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ListEntryKind {
    /// Ampere Compute macro call taking `1..=3` parameter words.
    ComputeCall,
    /// Ampere 3D macro call taking `2` parameter words.
    DrawCall,
    /// Ampere 3D `INC_ONCE` macro continuation taking `5` `VkDrawIndexedIndirectCommand` words.
    IndexedDrawCall,
}

/// Result of probing a GPFIFO entry's backing memory non-blockingly on `GPUFront`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ListEntryProbe {
    /// Entry is clean CPU RAM with no in-flight GPU writes: read directly without SL-5.
    Clean,
    /// Entry is contiguously mapped and either GPU-dirty or behind an unconsumed GPU write.
    CarryCandidate,
    /// Entry is unmapped, split across non-contiguous spans, or probing is unavailable.
    Fallback,
}

/// Classifies a pending puller method + entry word count for SL-5 carrying.
#[inline]
#[must_use]
pub const fn classify_entry(
    class: MaxwellEngineClass,
    method: u16,
    remaining_words: u16,
    incremented_once: bool,
    word_count: usize,
) -> Option<ListEntryKind> {
    if word_count == 0
        || method < MACRO_REGISTERS_START
        || (remaining_words as usize) != word_count
    {
        return None;
    }
    if incremented_once {
        if matches!(class, MaxwellEngineClass::Ampere3d)
            && (method & 1) == 1
            && word_count == INDEXED_DRAW_CALL_WORDS as usize
        {
            return Some(ListEntryKind::IndexedDrawCall);
        }
        return None;
    }
    if (method & 1) != 0 {
        return None;
    }
    match class {
        MaxwellEngineClass::AmpereCompute if word_count <= COMPUTE_SLOT_WORDS as usize => {
            Some(ListEntryKind::ComputeCall)
        }
        MaxwellEngineClass::Ampere3d if word_count == DRAW_CALL_WORDS as usize => {
            Some(ListEntryKind::DrawCall)
        }
        _ => None,
    }
}

/// Atomic telemetry snapshot for SL-5 indirect command-list carrying.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ListSlotStatsSnapshot {
    pub carried_compute: u64,
    pub carried_draw: u64,
    pub refused_dry_run: u64,
    pub refused_no_slot: u64,
    pub readbacks_front: u64,
    pub readbacks_back: u64,
    pub snapshots_gpu: u64,
    pub snapshots_cpu: u64,
    pub indirect_dispatches: u64,
    pub indirect_draws: u64,
    pub owed_words_landed: u64,
    pub replay_unheld_placeholders: u64,
}

/// Shared lock-free slot allocator and lifecycle table coordinating `GPUFront` and `GPUBack`.
///
/// Each slot packs `(front_refs: u16) << 16 | (back_refs: u16)` into one [`AtomicU32`]:
/// - `acquire()` CAS-transitions `0 -> (1 << 16) | 1` (1 front hold + 1 back hold).
/// - `front_hold()` / `front_drop()` manage `GPUFront`'s placeholder references; when the last
///   front hold drops (`front_refs` `1 -> 0`), `GPUFront` emits `BackOp::ReleaseListSlot`.
/// - `back_hold()` / `back_drop()` manage `GPUBack`'s holds (initial back hold + QMD grid holds).
/// - A slot becomes reusable only when both halves reach `0`.
#[derive(Debug)]
pub struct ListSlotTable {
    /// Packed `(front_refs << 16) | back_refs` per slot.
    refs: Box<[AtomicU32]>,
    /// Encoded `Option<ListDrawWords>` written on `GPUBack` when snapshotting a 3D draw slot.
    draw_words: Box<[AtomicU8]>,
    /// Optional `CONST_BUFFER_ADDRESS + 0x0640` GPU VA to patch with `[baseVertex, baseInstance]`
    /// from `[slot_base + 12..+20)` for carried `InstancedIndexedDrawCb` calls (`0` = none).
    indexed_cb_patch_va: Box<[AtomicU64]>,
    /// Whether a slot was ever taken. Until then a word that looks like a placeholder is one of the
    /// guest's own.
    is_used: AtomicBool,
    /// Rolling search cursor minimizing slot reuse stalls on the host GPU.
    cursor: AtomicU32,
    /// Fast-path count of active QMD addresses holding a slot in `qmd_holds`.
    qmd_hold_count: AtomicU32,
    /// Maps 256-byte-aligned QMD GPU VA -> held slot index on `GPUBack`.
    qmd_holds: Mutex<FastU64Map<u32>>,
    pub carried_compute: AtomicU64,
    pub carried_draw: AtomicU64,
    pub refused_dry_run: AtomicU64,
    pub refused_no_slot: AtomicU64,
    pub readbacks_front: AtomicU64,
    pub readbacks_back: AtomicU64,
    pub snapshots_gpu: AtomicU64,
    pub snapshots_cpu: AtomicU64,
    pub indirect_dispatches: AtomicU64,
    pub indirect_draws: AtomicU64,
    pub owed_words_landed: AtomicU64,
    pub replay_unheld_placeholders: AtomicU64,
}

impl Default for ListSlotTable {
    fn default() -> Self {
        Self::new()
    }
}

impl ListSlotTable {
    /// Creates an empty [`ListSlotTable`] with all [`SLOT_COUNT`] slots free.
    #[must_use]
    pub fn new() -> Self {
        let mut refs = Vec::with_capacity(SLOT_COUNT as usize);
        let mut draw_words = Vec::with_capacity(SLOT_COUNT as usize);
        let mut indexed_cb_patch_va = Vec::with_capacity(SLOT_COUNT as usize);
        for _ in 0..SLOT_COUNT {
            refs.push(AtomicU32::new(0));
            draw_words.push(AtomicU8::new(0));
            indexed_cb_patch_va.push(AtomicU64::new(0));
        }
        Self {
            refs: refs.into_boxed_slice(),
            draw_words: draw_words.into_boxed_slice(),
            indexed_cb_patch_va: indexed_cb_patch_va.into_boxed_slice(),
            is_used: AtomicBool::new(false),
            cursor: AtomicU32::new(0),
            qmd_hold_count: AtomicU32::new(0),
            qmd_holds: Mutex::new(FastU64Map::default()),
            carried_compute: AtomicU64::new(0),
            carried_draw: AtomicU64::new(0),
            refused_dry_run: AtomicU64::new(0),
            refused_no_slot: AtomicU64::new(0),
            readbacks_front: AtomicU64::new(0),
            readbacks_back: AtomicU64::new(0),
            snapshots_gpu: AtomicU64::new(0),
            snapshots_cpu: AtomicU64::new(0),
            indirect_dispatches: AtomicU64::new(0),
            indirect_draws: AtomicU64::new(0),
            owed_words_landed: AtomicU64::new(0),
            replay_unheld_placeholders: AtomicU64::new(0),
        }
    }

    /// Whether `words` hold a placeholder of this table.
    #[must_use]
    pub fn stands_in(&self, words: &[u32]) -> bool {
        self.is_used.load(Ordering::Relaxed) && words.iter().any(|&word| is_placeholder(word))
    }

    /// The slot that one of the parameters of a draw without indices stands for.
    #[must_use]
    pub fn draw_slot(&self, vertex_count: u32, first_vertex: u32) -> Option<u32> {
        if !self.is_used.load(Ordering::Relaxed) {
            return None;
        }
        let words = [vertex_count, first_vertex];
        let word = words.into_iter().find(|&word| is_placeholder(word))?;
        Some(placeholder_slot(word))
    }

    /// The slot that all 5 parameters of an indirect indexed draw stand for (`[indexCount,
    /// instanceCount, firstIndex, vertexOffset, firstInstance]`), or `Some(slot)` if any of them
    /// carries a placeholder (caller validates exact match before issuing `cmd_draw_indexed_indirect`).
    #[must_use]
    pub fn indexed_draw_slot(
        &self,
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        base_vertex: i32,
        base_instance: u32,
    ) -> Option<u32> {
        if !self.is_used.load(Ordering::Relaxed) {
            return None;
        }
        let words = [
            index_count,
            instance_count,
            first_index,
            base_vertex.cast_unsigned(),
            base_instance,
        ];
        let word = words.into_iter().find(|&word| is_placeholder(word))?;
        Some(placeholder_slot(word))
    }

    /// Records the optional `CONST_BUFFER_ADDRESS + 0x0640` GPU VA (`0` = none) patched by a
    /// carried `InstancedIndexedDrawCb` slot.
    #[inline]
    pub fn set_indexed_cb_patch_va(&self, slot: u32, va: u64) {
        if let Some(cell) = self.indexed_cb_patch_va.get(slot as usize) {
            cell.store(va, Ordering::Release);
        }
    }

    /// Returns the optional `CONST_BUFFER_ADDRESS + 0x0640` GPU VA for a carried indexed slot.
    #[inline]
    #[must_use]
    pub fn indexed_cb_patch_va(&self, slot: u32) -> Option<u64> {
        let va = self
            .indexed_cb_patch_va
            .get(slot as usize)?
            .load(Ordering::Acquire);
        (va != 0).then_some(va)
    }

    /// Acquires a free slot with initial `(front_refs = 1, back_refs = 1)`.
    pub fn acquire(&self) -> Option<u32> {
        // Whoever meets a placeholder got it through a queue after this.
        self.is_used.store(true, Ordering::Relaxed);
        let start = self.cursor.fetch_add(1, Ordering::Relaxed) % SLOT_COUNT;
        for step in 0..SLOT_COUNT {
            let slot = (start.wrapping_add(step)) % SLOT_COUNT;
            let Some(cell) = self.refs.get(slot as usize) else {
                continue;
            };
            if cell
                .compare_exchange(
                    0,
                    (1_u32 << 16) | 1_u32,
                    Ordering::AcqRel,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                if step > 0 {
                    self.cursor
                        .store(slot.wrapping_add(1) % SLOT_COUNT, Ordering::Relaxed);
                }
                return Some(slot);
            }
        }
        self.refused_no_slot.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Aborts a freshly acquired slot before any `BackOp` referencing it was emitted.
    pub fn abort_acquire(&self, slot: u32) {
        if let Some(cb) = self.indexed_cb_patch_va.get(slot as usize) {
            cb.store(0, Ordering::Release);
        }
        if let Some(cell) = self.refs.get(slot as usize) {
            cell.store(0, Ordering::Release);
        }
    }

    /// Adds one `GPUFront` reference to `slot`.
    #[inline]
    pub fn front_hold(&self, slot: u32) {
        if let Some(cell) = self.refs.get(slot as usize) {
            let _ = cell.fetch_add(1_u32 << 16, Ordering::AcqRel);
        }
    }

    /// Drops one `GPUFront` reference to `slot`. Returns `true` when the last front hold dropped
    /// (caller must emit `BackOp::ReleaseListSlot { slot }`).
    #[inline]
    #[must_use]
    pub fn front_drop(&self, slot: u32) -> bool {
        let Some(cell) = self.refs.get(slot as usize) else {
            return false;
        };
        let prev = cell.fetch_sub(1_u32 << 16, Ordering::AcqRel);
        (prev >> 16) == 1
    }

    /// Adds one `GPUBack` reference to `slot`.
    #[inline]
    pub fn back_hold(&self, slot: u32) {
        if let Some(cell) = self.refs.get(slot as usize) {
            let _ = cell.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Drops one `GPUBack` reference to `slot`.
    #[inline]
    pub fn back_drop(&self, slot: u32) {
        if let Some(cell) = self.refs.get(slot as usize) {
            let prev = cell.fetch_sub(1, Ordering::AcqRel);
            if (prev & 0xFFFF) == 1 {
                if let Some(dw) = self.draw_words.get(slot as usize) {
                    dw.store(0, Ordering::Release);
                }
                if let Some(cb) = self.indexed_cb_patch_va.get(slot as usize) {
                    cb.store(0, Ordering::Release);
                }
            }
        }
    }

    /// Returns `true` while `GPUBack` still holds at least one reference to `slot`.
    #[inline]
    #[must_use]
    pub fn is_held(&self, slot: u32) -> bool {
        self.refs
            .get(slot as usize)
            .is_some_and(|cell| (cell.load(Ordering::Acquire) & 0xFFFF) != 0)
    }

    /// Records the built 3D draw word mapping for `slot` on `GPUBack`.
    #[inline]
    pub fn set_draw_words(&self, slot: u32, words: Option<ListDrawWords>) {
        if let Some(cell) = self.draw_words.get(slot as usize) {
            cell.store(words.map_or(0, ListDrawWords::encode_u8), Ordering::Release);
        }
    }

    /// Returns the built 3D draw word mapping for `slot`, if any.
    #[inline]
    #[must_use]
    pub fn draw_words(&self, slot: u32) -> Option<ListDrawWords> {
        self.draw_words
            .get(slot as usize)
            .and_then(|cell| ListDrawWords::decode_u8(cell.load(Ordering::Acquire)))
    }

    /// Updates QMD memory slot ownership when an inline QMD (`0x0107`) is written to `qmd_va`.
    pub fn note_qmd_grid(&self, qmd_va: u64, x: u32, y: u32, z: u32) {
        let new_slot = grid_slot(x, y, z);
        if new_slot.is_none() && self.qmd_hold_count.load(Ordering::Acquire) == 0 {
            return;
        }
        let Ok(mut map) = self.qmd_holds.lock() else {
            return;
        };
        if let Some(slot) = new_slot {
            self.back_hold(slot);
            if let Some(old_slot) = map.insert(qmd_va, slot) {
                self.back_drop(old_slot);
            } else {
                self.qmd_hold_count.fetch_add(1, Ordering::Release);
            }
        } else if let Some(old_slot) = map.remove(&qmd_va) {
            self.qmd_hold_count.fetch_sub(1, Ordering::Release);
            self.back_drop(old_slot);
        }
    }

    /// Snapshots all SL-5 telemetry counters.
    #[must_use]
    pub fn stats(&self) -> ListSlotStatsSnapshot {
        ListSlotStatsSnapshot {
            carried_compute: self.carried_compute.load(Ordering::Relaxed),
            carried_draw: self.carried_draw.load(Ordering::Relaxed),
            refused_dry_run: self.refused_dry_run.load(Ordering::Relaxed),
            refused_no_slot: self.refused_no_slot.load(Ordering::Relaxed),
            readbacks_front: self.readbacks_front.load(Ordering::Relaxed),
            readbacks_back: self.readbacks_back.load(Ordering::Relaxed),
            snapshots_gpu: self.snapshots_gpu.load(Ordering::Relaxed),
            snapshots_cpu: self.snapshots_cpu.load(Ordering::Relaxed),
            indirect_dispatches: self.indirect_dispatches.load(Ordering::Relaxed),
            indirect_draws: self.indirect_draws.load(Ordering::Relaxed),
            owed_words_landed: self.owed_words_landed.load(Ordering::Relaxed),
            replay_unheld_placeholders: self.replay_unheld_placeholders.load(Ordering::Relaxed),
        }
    }
}

/// One write produced by [`run_tagged`]: an emitted engine method or Data RAM store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TaggedWrite {
    pub address: u16,
    pub value: u32,
    pub tagged: bool,
}

/// Outcome of a tagged MME64 dry run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaggedRunOutcome {
    /// Completed cleanly; `emits` and `data_ram` hold exact operations.
    Done,
    /// A tagged word was used in a computation, branch, address, or predicate.
    Escaped,
    /// Macro hit an execution error; run the normal interpreter to surface it.
    Failed,
}

/// Reusable scratch output of [`run_tagged`].
#[derive(Debug, Default, Clone)]
pub struct TaggedRun {
    pub status: Option<TaggedRunOutcome>,
    pub emits: Vec<TaggedWrite>,
    pub data_ram: Vec<TaggedWrite>,
    pub consumed: usize,
}

/// Runs a pure Turing/Ampere MME64 tagged dry run mirroring [`super::mme_turing::TuringMmeInterpreter`].
///
/// Tagged values may only be moved unchanged (via identity ALU ops, registers, Data RAM, or
/// emitted method values). Any arithmetic, branch, predicate, DMA, or address dependence on a
/// tagged word immediately terminates with [`TaggedRunOutcome::Escaped`].
#[expect(
    clippy::too_many_lines,
    clippy::similar_names,
    reason = "self-contained TU104 VLIW tagged dry-run interpreter mirroring execute_program"
)]
#[expect(
    clippy::indexing_slicing,
    clippy::arithmetic_side_effects,
    reason = "a lane is 0 or 1, and what it indexes has two elements"
)]
pub fn run_tagged<RD, RR>(
    code: &[TuringMmeInstruction],
    start_pc: u32,
    params: &[u32],
    params_tagged: &[bool],
    mut read_data_ram: RD,
    mut read_register: RR,
    run: &mut TaggedRun,
) where
    RD: FnMut(u16) -> (u32, bool),
    RR: FnMut(u16) -> (u32, bool),
{
    run.status = Some(TaggedRunOutcome::Failed);
    run.emits.clear();
    run.data_ram.clear();
    run.consumed = 0;

    let mut regs = [0_u32; TURING_MME_GPR_COUNT];
    let mut regs_tagged = [false; TURING_MME_GPR_COUNT];
    let mut initialized = 0_u32;
    let mut carry = 0_u32;
    let mut method = 0_u32;
    let mut increment = 0_u32;
    let mut pc = start_pc;
    let mut loop_count = 0_u32;
    let mut loop_start = 0_u32;
    let mut loop_end = 0_u32;
    let mut consumed = 0_usize;
    let mut param_cursor = 0_usize;
    let mut dma_count = 0_u32;
    let mut end_next = false;
    let mut stopped = false;

    for _ in 0..MAX_TAGGED_STEPS {
        let Some(&inst) = code.get(pc as usize) else {
            run.consumed = consumed;
            run.status = Some(TaggedRunOutcome::Failed);
            return;
        };

        let mut load = [0_u32; 2];
        let mut load_tagged = [false; 2];
        for lane in 0..2_usize {
            if (inst.load_mask & (1_u8 << lane)) != 0 {
                let Some(&val) = params.get(param_cursor) else {
                    run.consumed = consumed;
                    run.status = Some(TaggedRunOutcome::Failed);
                    return;
                };
                load[lane] = val;
                load_tagged[lane] = params_tagged.get(param_cursor).copied().unwrap_or(false);
                param_cursor = param_cursor.saturating_add(1);
                consumed = consumed.saturating_add(1);
            }
        }

        let get_src = |reg: u8, lane: usize| -> Result<(u32, bool), ()> {
            let r = usize::from(reg);
            if r < TURING_MME_GPR_COUNT {
                if (initialized & (1_u32 << r)) == 0 {
                    return Err(());
                }
                return Ok((
                    regs.get(r).copied().unwrap_or(0),
                    regs_tagged.get(r).copied().unwrap_or(false),
                ));
            }
            match reg {
                24 => Ok((0, false)),
                25 => Ok((inst.imm_sext[lane], false)),
                26 => Ok((inst.imm_sext[1 - lane], false)),
                27 => Ok(((inst.imm[0].wrapping_shl(16)) | inst.imm[1], false)),
                28 => Ok((load[0], load_tagged[0])),
                29 => Ok((load[1], load_tagged[1])),
                _ => Err(()),
            }
        };

        let mask = if inst.predicated {
            let Ok((pred, pred_tagged)) = get_src(inst.pred_reg, 0) else {
                run.consumed = consumed;
                run.status = Some(TaggedRunOutcome::Failed);
                return;
            };
            if pred_tagged {
                run.consumed = consumed;
                run.status = Some(TaggedRunOutcome::Escaped);
                return;
            }
            inst.predicate_masks[usize::from(pred != 0)]
        } else {
            15_u8
        };

        let mut next_pc = pc.wrapping_add(1);
        let mut branch_cancels_end = false;
        let mut alu = [0_u32; 2];
        let mut alu_tagged = [false; 2];
        let mut executed_mask = 0_u8;

        for lane in 0..2_usize {
            if (mask & (1_u8 << lane)) == 0 {
                continue;
            }
            executed_mask |= 1_u8 << lane;
            let Ok((x, tx)) = get_src(inst.src_a[lane], lane) else {
                run.consumed = consumed;
                run.status = Some(TaggedRunOutcome::Failed);
                return;
            };
            let Ok((y, ty)) = get_src(inst.src_b[lane], lane) else {
                run.consumed = consumed;
                run.status = Some(TaggedRunOutcome::Failed);
                return;
            };
            let any_tagged = tx || ty;
            let op = inst.op[lane];
            let imm_lane = inst.imm[lane];

            let move_identity = |identity: u32, commutes: bool| -> Option<(u32, bool)> {
                if tx && !ty && y == identity {
                    Some((x, true))
                } else if commutes && ty && !tx && x == identity {
                    Some((y, true))
                } else {
                    None
                }
            };
            let cmp_cond = |c: u8| -> bool {
                match c {
                    17 | 25 => x.cast_signed() < y.cast_signed(),
                    18 | 26 => x < y,
                    19 | 27 => x.cast_signed() <= y.cast_signed(),
                    20 | 28 => x <= y,
                    _ => x == y,
                }
            };

            let (val, val_tagged) = match op {
                0 => {
                    if any_tagged {
                        let Some(res) = move_identity(0, true) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        };
                        carry = 0;
                        res
                    } else {
                        let (sum, ovf) = x.overflowing_add(y);
                        carry = u32::from(ovf);
                        (sum, false)
                    }
                }
                1 => {
                    if !any_tagged {
                        (x.wrapping_add(y).wrapping_add(carry), false)
                    } else if carry == 0 {
                        let Some(res) = move_identity(0, true) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        };
                        res
                    } else {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                }
                2 => {
                    if any_tagged {
                        let Some(res) = move_identity(0, false) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        };
                        carry = 0;
                        res
                    } else {
                        let (diff, borrow) = x.overflowing_sub(y);
                        carry = u32::from(borrow);
                        (diff, false)
                    }
                }
                3 => {
                    if !any_tagged {
                        (x.wrapping_sub(y).wrapping_sub(carry), false)
                    } else if carry == 0 {
                        let Some(res) = move_identity(0, false) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        };
                        res
                    } else {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                }
                4 | 6 => {
                    if any_tagged {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    let (a, b) = if op == 4 {
                        (
                            i64::from(x.cast_signed()).cast_unsigned(),
                            i64::from(y.cast_signed()).cast_unsigned(),
                        )
                    } else {
                        (u64::from(x), u64::from(y))
                    };
                    let prod = a.wrapping_mul(b);
                    let [b0, b1, b2, b3, b4, b5, b6, b7] = prod.to_le_bytes();
                    carry = u32::from_le_bytes([b4, b5, b6, b7]);
                    (u32::from_le_bytes([b0, b1, b2, b3]), false)
                }
                5 => (carry, false),
                7 => {
                    if any_tagged {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    if x != 0x1000 || y != 1 {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Failed);
                        return;
                    }
                    if dma_count != 0 {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    (0, false)
                }
                8 => {
                    if tx {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    (x.leading_zeros(), false)
                }
                9..=11 => {
                    if any_tagged {
                        if tx && !ty && y.trailing_zeros() >= 5 {
                            (x, true)
                        } else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        }
                    } else {
                        let sh = y & 31;
                        let v = match op {
                            9 => x.wrapping_shl(sh),
                            10 => x.wrapping_shr(sh),
                            _ => x.cast_signed().wrapping_shr(sh).cast_unsigned(),
                        };
                        (v, false)
                    }
                }
                12 => {
                    if any_tagged {
                        let Some(res) = move_identity(u32::MAX, true) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        };
                        res
                    } else {
                        (x & y, false)
                    }
                }
                13 => {
                    if any_tagged {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    (!(x & y), false)
                }
                14 => {
                    if any_tagged {
                        let Some(res) = move_identity(0, true) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        };
                        res
                    } else {
                        (x | y, false)
                    }
                }
                15 => {
                    if any_tagged {
                        let Some(res) = move_identity(0, true) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        };
                        res
                    } else {
                        (x ^ y, false)
                    }
                }
                16 => {
                    let dest = (imm_lane >> 10) & 63;
                    let count = (imm_lane >> 5) & 31;
                    let source = imm_lane & 31;
                    if dest >= 32 {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Failed);
                        return;
                    }
                    if any_tagged {
                        if tx && !ty && count == 0 {
                            (x, true)
                        } else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        }
                    } else {
                        let bits_mask = (1_u32.wrapping_shl(count)).wrapping_sub(1);
                        let merged = (x & !(bits_mask.wrapping_shl(dest)))
                            | ((y.wrapping_shr(source) & bits_mask).wrapping_shl(dest));
                        (merged, false)
                    }
                }
                17..=21 => {
                    if any_tagged {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    (if cmp_cond(op) { u32::MAX } else { 0 }, false)
                }
                22 => {
                    if any_tagged {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    let addr = u16::try_from(x.wrapping_add(y) & 0xFFFF).unwrap_or(0);
                    let mut found = None;
                    for w in run.emits.iter().rev() {
                        if w.address == addr {
                            found = Some((w.value, w.tagged));
                            break;
                        }
                    }
                    found.unwrap_or_else(|| read_register(addr))
                }
                23 => {
                    if tx {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    if loop_count != 0 || imm_lane < 2 {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Failed);
                        return;
                    }
                    if x == 0 {
                        next_pc = pc.wrapping_add(imm_lane);
                    } else {
                        loop_count = x.wrapping_sub(1);
                        loop_start = pc;
                        loop_end = pc.wrapping_add(imm_lane).wrapping_sub(1);
                    }
                    (0, false)
                }
                24 => {
                    next_pc = pc.wrapping_add(imm_lane & 0x7FFF);
                    (0, false)
                }
                25..=29 => {
                    if any_tagged {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    if cmp_cond(op) == ((imm_lane & 0x8000) != 0) {
                        let offset = (imm_lane.wrapping_shl(19).cast_signed()) >> 19;
                        if offset == -4096 {
                            stopped = true;
                        } else {
                            next_pc = pc.cast_signed().wrapping_add(offset).cast_unsigned();
                            branch_cancels_end = (imm_lane & 0x4000) != 0;
                        }
                    }
                    (0, false)
                }
                30 => {
                    if tx {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    if (x as usize) >= TURING_MME_DRAM_WORDS {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Failed);
                        return;
                    }
                    let addr = u16::try_from(x).unwrap_or(0);
                    let mut found = None;
                    for w in run.data_ram.iter().rev() {
                        if w.address == addr {
                            found = Some((w.value, w.tagged));
                            break;
                        }
                    }
                    found.unwrap_or_else(|| read_data_ram(addr))
                }
                31 => {
                    if tx {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Escaped);
                        return;
                    }
                    if (x as usize) >= TURING_MME_DRAM_WORDS {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Failed);
                        return;
                    }
                    let addr = u16::try_from(x).unwrap_or(0);
                    run.data_ram.push(TaggedWrite {
                        address: addr,
                        value: y,
                        tagged: ty,
                    });
                    (0, false)
                }
                _ => (0, false),
            };
            alu[lane] = val;
            alu_tagged[lane] = val_tagged;
            if usize::from(inst.dst[lane]) > TURING_MME_GPR_COUNT {
                run.consumed = consumed;
                run.status = Some(TaggedRunOutcome::Failed);
                return;
            }
        }

        for lane in 0..2_usize {
            if (executed_mask & (1_u8 << lane)) != 0 {
                let d = usize::from(inst.dst[lane]);
                if let (Some(rslot), Some(tslot)) = (regs.get_mut(d), regs_tagged.get_mut(d)) {
                    *rslot = alu[lane];
                    *tslot = alu_tagged[lane];
                    initialized |= 1_u32 << d;
                }
            }
        }

        let get_out = |sel: u8| -> Result<(u32, bool), ()> {
            match sel {
                1 => Ok((alu[0], alu_tagged[0])),
                2 => Ok((alu[1], alu_tagged[1])),
                3 => Ok((load[0], load_tagged[0])),
                4 => Ok((load[1], load_tagged[1])),
                5 => Ok((inst.imm[0], false)),
                6 => Ok((inst.imm[1], false)),
                8 => Ok((inst.imm[0] >> 12, false)),
                9 => Ok((inst.imm[1] >> 12, false)),
                10 => Ok(((inst.imm[0].wrapping_shl(16)) | inst.imm[1], false)),
                _ => Err(()),
            }
        };

        for lane in 0..2_usize {
            if (mask & (4_u8 << lane)) == 0 {
                continue;
            }
            if inst.out_method[lane] != 0 {
                let Ok((addr, addr_tagged)) = get_out(inst.out_method[lane]) else {
                    run.consumed = consumed;
                    run.status = Some(TaggedRunOutcome::Failed);
                    return;
                };
                if addr_tagged {
                    run.consumed = consumed;
                    run.status = Some(TaggedRunOutcome::Escaped);
                    return;
                }
                method = addr & 0x0FFF;
                increment = (addr >> 12) & 0xF;
            }
            if inst.out_emit[lane] != 0 {
                let Ok((val, val_tagged)) = get_out(inst.out_emit[lane]) else {
                    run.consumed = consumed;
                    run.status = Some(TaggedRunOutcome::Failed);
                    return;
                };
                match method {
                    0x0154 | 0x0155 | 0x0158 => {
                        if val_tagged {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Escaped);
                            return;
                        }
                        if method == 0x0158 {
                            if val > 1024 {
                                run.consumed = consumed;
                                run.status = Some(TaggedRunOutcome::Failed);
                                return;
                            }
                            dma_count = val;
                        }
                    }
                    0x0156 | 0x0157 | 0x0159 | 0x015A => {
                        run.consumed = consumed;
                        run.status = Some(TaggedRunOutcome::Failed);
                        return;
                    }
                    _ => {
                        let Ok(method_u16) = u16::try_from(method) else {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Failed);
                            return;
                        };
                        if method_u16 >= MACRO_REGISTERS_START {
                            run.consumed = consumed;
                            run.status = Some(TaggedRunOutcome::Failed);
                            return;
                        }
                        run.emits.push(TaggedWrite {
                            address: method_u16,
                            value: val,
                            tagged: val_tagged,
                        });
                    }
                }
                method = method.wrapping_add(increment);
            }
        }

        if end_next || stopped {
            run.consumed = consumed;
            run.status = Some(TaggedRunOutcome::Done);
            return;
        }
        end_next = inst.end_next && !branch_cancels_end;
        if loop_count != 0 && pc == loop_end {
            loop_count = loop_count.wrapping_sub(1);
            next_pc = loop_start.wrapping_add(1);
        }
        pc = next_pc;
    }

    run.consumed = consumed;
    run.status = Some(TaggedRunOutcome::Failed);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Holder {
    address: u16,
    value: u32,
}

/// Validates that all tagged emits in a compute macro dry run target only inline QMD grid words or
/// 1-line linear inline upload data, and that no emit modifies MME64 macro code.
fn compute_places_ok(run: &TaggedRun, registers: &[u32]) -> bool {
    let reg_before = |before: usize, method: u16| -> u32 {
        for w in run.emits.get(..before).unwrap_or(&[]).iter().rev() {
            if w.address == method {
                return w.value;
            }
        }
        registers.get(usize::from(method)).copied().unwrap_or(0)
    };
    for (i, emit) in run.emits.iter().enumerate() {
        if emit.address >= MACRO_REGISTERS_START
            || (MACRO_CODE_FIRST..=MACRO_CODE_LAST).contains(&emit.address)
        {
            return false;
        }
        if !emit.tagged {
            continue;
        }
        if emit.address == UPLOAD_DATA {
            if (reg_before(i, UPLOAD_EXEC) & 1) == 0 || reg_before(i, UPLOAD_LINE_COUNT) != 1 {
                return false;
            }
            continue;
        }
        if !(INLINE_QMD_GRID_FIRST..=INLINE_QMD_GRID_LAST).contains(&emit.address) {
            return false;
        }
    }
    true
}

/// Validates that a 3D draw macro dry run writes tagged words only into `VERTEX_BUFFER_FIRST` and
/// `VERTEX_BUFFER_COUNT`, without storing tagged values to Data RAM or modifying macro code /
/// shadow RAM mode.
fn draw_places_ok(run: &TaggedRun) -> bool {
    for store in &run.data_ram {
        if store.tagged {
            return false;
        }
    }
    for emit in &run.emits {
        if (MACRO_CODE_FIRST..=MACRO_CODE_LAST).contains(&emit.address)
            || emit.address == SHADOW_RAM_CONTROL_3D
        {
            return false;
        }
        if emit.tagged && emit.address != DRAW_FIRST_REGISTER && emit.address != DRAW_COUNT_REGISTER
        {
            return false;
        }
    }
    true
}

/// Extracts the `(count_word, first_word)` mapping written to `0x035E` and `0x035D` by `run`.
fn prepared_draw_words(run: &TaggedRun, slot: u32) -> Option<ListDrawWords> {
    let mut count_emit: Option<TaggedWrite> = None;
    let mut first_emit: Option<TaggedWrite> = None;
    for &emit in &run.emits {
        if emit.address == DRAW_COUNT_REGISTER {
            count_emit = Some(emit);
        } else if emit.address == DRAW_FIRST_REGISTER {
            first_emit = Some(emit);
        }
    }
    let of_slot = |w: Option<TaggedWrite>| -> Option<u8> {
        let w = w?;
        if w.tagged && is_placeholder(w.value) && placeholder_slot(w.value) == slot {
            u8::try_from(placeholder_word(w.value)).ok()
        } else {
            None
        }
    };
    Some(ListDrawWords {
        count: of_slot(count_emit)?,
        first: of_slot(first_emit)?,
    })
}

/// Concrete Data RAM and register patches sent from `GPUFront` to `GPUBack` when a compute macro
/// either runs carried on `GPUFront` (syncing Data RAM + clearing buffered macro params) or
/// escapes SL-5 placeholder tracking and forces concretization.
#[derive(Debug, Default, Clone)]
pub struct ComputeListPatches {
    pub dram: Vec<(u16, u32)>,
    pub regs: Vec<(u16, u32)>,
    pub clear_pending_macro: bool,
    pub macro_params_prefix: Vec<u32>,
}

/// Front-side placeholder tracker for one channel's Ampere Compute (`0xC7C0`) engine.
#[derive(Debug, Default, Clone)]
pub struct ComputeListFront {
    data_ram_words: Vec<Holder>,
    registers: Vec<Holder>,
    pending: Option<(u32, u8)>,
    run: TaggedRun,
    params_tagged: Vec<bool>,
    committing: Vec<u32>,
}

/// `(register, value)` pairs.
type RegWrites = Vec<(u16, u32)>;

impl ComputeListFront {
    #[inline]
    #[must_use]
    pub fn busy(&self) -> bool {
        self.pending.is_some() || !self.data_ram_words.is_empty() || !self.registers.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Data RAM writes produced by the most recent committed carried macro run.
    #[must_use]
    pub fn last_dram_stores(&self) -> Vec<(u16, u32)> {
        self.run
            .data_ram
            .iter()
            .map(|w| (w.address, w.value))
            .collect()
    }

    /// Prunes holders overwritten by untagged writes, pushing any newly released slots to `releases`.
    pub fn prune_all(
        &mut self,
        dram: &[u32],
        regs: &[u32],
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        self.data_ram_words.retain(|h| {
            let still = dram.get(usize::from(h.address)).copied() == Some(h.value);
            if !still && table.front_drop(placeholder_slot(h.value)) {
                releases.push(u16::try_from(placeholder_slot(h.value)).unwrap_or(0));
            }
            still
        });
        self.registers.retain(|h| {
            let still = regs.get(usize::from(h.address)).copied() == Some(h.value);
            if !still && table.front_drop(placeholder_slot(h.value)) {
                releases.push(u16::try_from(placeholder_slot(h.value)).unwrap_or(0));
            }
            still
        });
    }

    /// Dry-runs the upcoming compute macro call with `count` placeholders from `slot`.
    /// Returns `true` if the call is accepted (and holds `slot` in `pending`).
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts of the engine that the call reads are borrowed one by one"
    )]
    pub fn prepare_call(
        &mut self,
        snap: &TuringMmeProgramSnapshot,
        macro_index: usize,
        slot: u32,
        count: u8,
        dram: &[u32],
        regs: &[u32],
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) -> bool {
        self.prune_all(dram, regs, table, releases);
        let Some(start_pc) = snap.macro_start_pc(macro_index) else {
            return false;
        };
        let mut params = [0_u32; SLOT_WORDS as usize];
        let cnt = usize::from(count).min(SLOT_WORDS as usize);
        for (k, p) in params.iter_mut().take(cnt).enumerate() {
            *p = placeholder(slot, u32::try_from(k).unwrap_or(0));
        }
        self.dry_run(
            snap.decoded_instructions(),
            start_pc,
            params.get(..cnt).unwrap_or(&params),
            true,
            dram,
            regs,
        );
        if self.run.status != Some(TaggedRunOutcome::Done) || !compute_places_ok(&self.run, regs) {
            table.refused_dry_run.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if let Some((old_slot, _)) = self.pending.take()
            && table.front_drop(old_slot)
        {
            releases.push(u16::try_from(old_slot).unwrap_or(0));
        }
        self.pending = Some((slot, count));
        // `table.acquire()` already set `front_refs = 1`; transfer that initial hold to `pending`.
        true
    }

    /// Runs a compute macro call when [`Self::busy`] is true.
    ///
    /// Returns:
    /// - `Ok(true)`: ran tagged; caller must execute `emits` (and emit `LandListWord` for any
    ///   tagged `UPLOAD_DATA` emit) and push `releases`.
    /// - `Ok(false)`: call does not touch any held placeholder; run normally.
    /// - `Err(slots)`: call escaped or refused; caller must read `slots` back from `GPUBack`,
    ///   call [`Self::apply_concretized`], emit `PatchComputeListState`, and run normally.
    #[expect(
        clippy::too_many_arguments,
        reason = "coordinates front compute macro state, snapshot, slot table, and output buffers"
    )]
    pub fn run_macro(
        &mut self,
        snap: &TuringMmeProgramSnapshot,
        macro_index: usize,
        params: &[u32],
        dram: &mut [u32],
        regs: &[u32],
        table: &ListSlotTable,
        out_emits: &mut Vec<TaggedWrite>,
        releases: &mut Vec<u16>,
    ) -> Result<bool, Vec<u32>> {
        let takes = self.pending.is_some_and(|(slot, count)| {
            params.len() == usize::from(count)
                && params
                    .iter()
                    .enumerate()
                    .all(|(k, &v)| v == placeholder(slot, u32::try_from(k).unwrap_or(0)))
        });
        if self.pending.is_some() && !takes {
            return Err(self.collect_concretize_slots());
        }
        if !takes {
            if self.data_ram_words.is_empty() && self.registers.is_empty() {
                return Ok(false);
            }
            let reads_dram = !self.data_ram_words.is_empty() && snap.macro_reads_dram(macro_index);
            let reads_state = !self.registers.is_empty() && snap.macro_reads_state(macro_index);
            if !reads_dram && !reads_state {
                return Ok(false);
            }
            self.prune_all(dram, regs, table, releases);
            if self.data_ram_words.is_empty() && self.registers.is_empty() {
                return Ok(false);
            }
        }
        let Some(start_pc) = snap.macro_start_pc(macro_index) else {
            return Err(self.collect_concretize_slots());
        };
        self.dry_run(
            snap.decoded_instructions(),
            start_pc,
            params,
            takes,
            dram,
            regs,
        );
        if self.run.status == Some(TaggedRunOutcome::Done) && compute_places_ok(&self.run, regs) {
            self.commit(dram, table, out_emits, releases);
            if takes
                && let Some((slot, _)) = self.pending.take()
                && table.front_drop(slot)
            {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
            return Ok(true);
        }
        Err(self.collect_concretize_slots())
    }

    /// Collects all unique slot indices currently held in `data_ram_words`, `registers`, or `pending`.
    #[must_use]
    pub fn collect_concretize_slots(&self) -> Vec<u32> {
        let mut slots = Vec::new();
        let mut add = |s: u32| {
            if !slots.contains(&s) {
                slots.push(s);
            }
        };
        for h in &self.data_ram_words {
            add(placeholder_slot(h.value));
        }
        for h in &self.registers {
            add(placeholder_slot(h.value));
        }
        if let Some((s, _)) = self.pending {
            add(s);
        }
        slots
    }

    /// Replaces all held placeholders with the concrete words read back from `GPUBack`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts of the engine that the call reads are borrowed one by one"
    )]
    pub fn apply_concretized(
        &mut self,
        slots: &[u32],
        words: &[u32],
        dram: &mut [u32],
        regs: &mut [u32],
        params: &mut [u32],
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) -> ComputeListPatches {
        let lookup = |ph: u32| -> u32 {
            let s = placeholder_slot(ph);
            let w = placeholder_word(ph) as usize;
            slots
                .iter()
                .position(|&id| id == s)
                .and_then(|idx| {
                    words.get(idx.saturating_mul(SLOT_WORDS as usize).saturating_add(w))
                })
                .copied()
                .unwrap_or(0)
        };
        let mut patches = ComputeListPatches::default();
        for h in self.data_ram_words.drain(..) {
            let idx = usize::from(h.address);
            if dram.get(idx).copied() == Some(h.value) {
                let real = lookup(h.value);
                if let Some(cell) = dram.get_mut(idx) {
                    *cell = real;
                }
                patches.dram.push((h.address, real));
            }
            let s = placeholder_slot(h.value);
            if table.front_drop(s) {
                releases.push(u16::try_from(s).unwrap_or(0));
            }
        }
        for h in self.registers.drain(..) {
            let idx = usize::from(h.address);
            if regs.get(idx).copied() == Some(h.value) {
                let real = lookup(h.value);
                if let Some(cell) = regs.get_mut(idx) {
                    *cell = real;
                }
                if h.address != UPLOAD_DATA {
                    patches.regs.push((h.address, real));
                }
            }
            let s = placeholder_slot(h.value);
            if table.front_drop(s) {
                releases.push(u16::try_from(s).unwrap_or(0));
            }
        }
        if let Some((slot, count)) = self.pending.take() {
            for p in params.iter_mut() {
                if is_placeholder(*p)
                    && placeholder_slot(*p) == slot
                    && placeholder_word(*p) < u32::from(count)
                {
                    *p = lookup(*p);
                }
            }
            if table.front_drop(slot) {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
        }
        table.readbacks_front.fetch_add(1, Ordering::Relaxed);
        patches
    }

    fn dry_run(
        &mut self,
        code: &[TuringMmeInstruction],
        start_pc: u32,
        params: &[u32],
        tagged: bool,
        dram: &[u32],
        regs: &[u32],
    ) {
        self.params_tagged.clear();
        self.params_tagged.resize(params.len(), tagged);
        let dram_holders = &self.data_ram_words;
        let reg_holders = &self.registers;
        run_tagged(
            code,
            start_pc,
            params,
            &self.params_tagged,
            |addr| {
                let v = dram.get(usize::from(addr)).copied().unwrap_or(0);
                let is_t = dram_holders
                    .iter()
                    .any(|h| h.address == addr && h.value == v);
                (v, is_t)
            },
            |addr| {
                let v = regs.get(usize::from(addr)).copied().unwrap_or(0);
                let is_t = reg_holders
                    .iter()
                    .any(|h| h.address == addr && h.value == v);
                (v, is_t)
            },
            &mut self.run,
        );
    }

    fn hold(
        holders: &mut Vec<Holder>,
        address: u16,
        value: u32,
        tagged: bool,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        if tagged {
            table.front_hold(placeholder_slot(value));
        }
        if let Some(pos) = holders.iter().position(|h| h.address == address) {
            let old_slot = placeholder_slot(holders.swap_remove(pos).value);
            if table.front_drop(old_slot) {
                releases.push(u16::try_from(old_slot).unwrap_or(0));
            }
        }
        if tagged {
            holders.push(Holder { address, value });
        }
    }

    fn commit(
        &mut self,
        dram: &mut [u32],
        table: &ListSlotTable,
        out_emits: &mut Vec<TaggedWrite>,
        releases: &mut Vec<u16>,
    ) {
        self.committing.clear();
        for w in self.run.data_ram.iter().chain(self.run.emits.iter()) {
            if w.tagged {
                let s = placeholder_slot(w.value);
                if !self.committing.contains(&s) {
                    self.committing.push(s);
                    table.front_hold(s);
                }
            }
        }
        for store in &self.run.data_ram {
            if let Some(cell) = dram.get_mut(usize::from(store.address)) {
                *cell = store.value;
            }
            Self::hold(
                &mut self.data_ram_words,
                store.address,
                store.value,
                store.tagged,
                table,
                releases,
            );
        }
        out_emits.clear();
        out_emits.extend_from_slice(&self.run.emits);
        for emit in &self.run.emits {
            if emit.tagged || !self.registers.is_empty() {
                Self::hold(
                    &mut self.registers,
                    emit.address,
                    emit.value,
                    emit.tagged,
                    table,
                    releases,
                );
            }
        }
        for &slot in &self.committing {
            if table.front_drop(slot) {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
        }
    }
}

/// Snapshot of `DrawListFront` register and shadow holders used to roll back cleanly on a
/// mid-macro 3D error without dropping restored slots.
#[derive(Debug, Default)]
pub struct DrawListHoldersSnapshot {
    registers: Vec<Holder>,
    shadow: Vec<Holder>,
}

/// Front-side placeholder tracker for one channel's Ampere 3D (`0xC797`) engine.
#[derive(Debug, Default, Clone)]
pub struct DrawListFront {
    registers: Vec<Holder>,
    shadow: Vec<Holder>,
    pending: Option<u32>,
    /// Pending 5-word indirect indexed draw: `(slot, macro_method, with_cb)`.
    pending_indexed: Option<(u32, u16, bool)>,
    run: TaggedRun,
    committing: Vec<u32>,
}

impl DrawListFront {
    #[inline]
    #[must_use]
    pub fn busy(&self) -> bool {
        self.pending.is_some()
            || self.pending_indexed.is_some()
            || !self.registers.is_empty()
            || !self.shadow.is_empty()
    }

    #[inline]
    #[must_use]
    pub fn pending(&self) -> bool {
        self.pending.is_some() || self.pending_indexed.is_some()
    }

    /// Registers a prepared 5-word indirect indexed draw (`InstancedIndexedDraw` / `Cb`) for
    /// `slot`, transferring the initial `front_refs = 1` hold into `pending_indexed`.
    pub fn prepare_indexed_call(
        &mut self,
        slot: u32,
        macro_method: u16,
        with_cb: bool,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        if let Some(old_slot) = self.pending.take()
            && table.front_drop(old_slot)
        {
            releases.push(u16::try_from(old_slot).unwrap_or(0));
        }
        if let Some((old_slot, ..)) = self.pending_indexed.take()
            && table.front_drop(old_slot)
        {
            releases.push(u16::try_from(old_slot).unwrap_or(0));
        }
        self.pending_indexed = Some((slot, macro_method, with_cb));
    }

    /// Matches and takes a pending 5-word indirect indexed draw if `macro_method` and `params`
    /// match `[p0, ph0..ph4]`. Leaves `pending_indexed` set on mismatch so concretization handles it.
    pub fn take_pending_indexed(&mut self, macro_method: u16, params: &[u32]) -> Option<(u32, bool)> {
        let (slot, expected_method, with_cb) = self.pending_indexed?;
        if macro_method == expected_method
            && params.len() == 6
            && params.get(1..6)
                == Some(&[
                    placeholder(slot, 0),
                    placeholder(slot, 1),
                    placeholder(slot, 2),
                    placeholder(slot, 3),
                    placeholder(slot, 4),
                ])
        {
            self.pending_indexed = None;
            Some((slot, with_cb))
        } else {
            None
        }
    }

    /// Records the post-draw tagged register holders (`0x05F7 = firstIndex`, `0x05F8 = indexCount`)
    /// for a carried indirect indexed draw and drops the initial `pending_indexed` hold on `slot`.
    pub fn finish_indexed_draw(
        &mut self,
        slot: u32,
        shadow_ctrl: ShadowRamControl,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        let tracks_shadow = matches!(
            shadow_ctrl,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter
        );
        for (addr, value) in [(0x05F7_u16, placeholder(slot, 2)), (0x05F8_u16, placeholder(slot, 0))] {
            Self::update_holder(&mut self.registers, addr, value, true, table, releases);
            if tracks_shadow {
                Self::update_holder(&mut self.shadow, addr, value, true, table, releases);
            }
        }
        if table.front_drop(slot) {
            releases.push(u16::try_from(slot).unwrap_or(0));
        }
    }

    #[inline]
    #[must_use]
    pub fn holds(&self, address: u16, value: u32) -> bool {
        self.registers
            .iter()
            .any(|h| h.address == address && h.value == value)
    }

    #[inline]
    #[must_use]
    pub fn holds_shadow(&self, address: u16, value: u32) -> bool {
        self.shadow
            .iter()
            .any(|h| h.address == address && h.value == value)
    }

    /// Captures current `registers` and `shadow` holders, taking a temporary `front_hold` on each
    /// so a mid-macro rollback can restore them without their slot refs ever reaching 0.
    #[must_use]
    pub fn snapshot_holders(&self, table: &ListSlotTable) -> DrawListHoldersSnapshot {
        for h in self.registers.iter().chain(self.shadow.iter()) {
            table.front_hold(placeholder_slot(h.value));
        }
        DrawListHoldersSnapshot {
            registers: self.registers.clone(),
            shadow: self.shadow.clone(),
        }
    }

    /// Releases the temporary `front_hold`s of a snapshot after a carried 3D macro succeeds.
    pub fn discard_snapshot(
        &self,
        snap: DrawListHoldersSnapshot,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        for h in snap.registers.into_iter().chain(snap.shadow) {
            let slot = placeholder_slot(h.value);
            if table.front_drop(slot) {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
        }
    }

    /// Restores pre-macro holders on a mid-macro 3D error rollback, dropping only the rolled-back
    /// holders while transferring the snapshot's live holds back into `self`.
    pub fn restore_snapshot(
        &mut self,
        snap: DrawListHoldersSnapshot,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        for h in self.registers.drain(..).chain(self.shadow.drain(..)) {
            let slot = placeholder_slot(h.value);
            if table.front_drop(slot) {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
        }
        self.registers = snap.registers;
        self.shadow = snap.shadow;
    }

    fn update_holder(
        holders: &mut Vec<Holder>,
        address: u16,
        value: u32,
        tagged: bool,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        if tagged {
            table.front_hold(placeholder_slot(value));
        }
        if let Some(pos) = holders.iter().position(|h| h.address == address) {
            let old_slot = placeholder_slot(holders.swap_remove(pos).value);
            if table.front_drop(old_slot) {
                releases.push(u16::try_from(old_slot).unwrap_or(0));
            }
        }
        if tagged {
            holders.push(Holder { address, value });
        }
    }

    /// Prunes held registers and shadow entries overwritten by untagged writes, and promotes any
    /// live shadow placeholder replayed into registers without a GPU readback.
    pub fn prune<F: Fn(u16) -> u32, G: Fn(u16) -> u32>(
        &mut self,
        read_reg: F,
        read_shadow: G,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        if self.registers.is_empty() && self.shadow.is_empty() {
            return;
        }
        self.shadow.retain(|h| {
            let still = read_shadow(h.address) == h.value;
            if !still && table.front_drop(placeholder_slot(h.value)) {
                releases.push(u16::try_from(placeholder_slot(h.value)).unwrap_or(0));
            }
            still
        });
        self.registers.retain(|h| {
            let still = read_reg(h.address) == h.value;
            if !still && table.front_drop(placeholder_slot(h.value)) {
                releases.push(u16::try_from(placeholder_slot(h.value)).unwrap_or(0));
            }
            still
        });
        for &h in &self.shadow {
            if read_reg(h.address) == h.value
                && !self
                    .registers
                    .iter()
                    .any(|r| r.address == h.address && r.value == h.value)
            {
                table.front_hold(placeholder_slot(h.value));
                self.registers.push(h);
            }
        }
    }

    /// Dry-runs the upcoming 2-word 3D draw macro with placeholders from `slot`.
    #[expect(
        clippy::too_many_arguments,
        reason = "the parts of the engine that the call reads are borrowed one by one"
    )]
    pub fn prepare_call<F: Fn(u16) -> u32, G: Fn(u16) -> u32>(
        &mut self,
        snap: &TuringMmeProgramSnapshot,
        macro_index: usize,
        slot: u32,
        dram: &[u32],
        read_reg: F,
        read_shadow: G,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) -> Option<ListDrawWords> {
        self.prune(&read_reg, &read_shadow, table, releases);
        let start_pc = snap.macro_start_pc(macro_index)?;
        let params = [placeholder(slot, 0), placeholder(slot, 1)];
        self.dry_run(
            snap.decoded_instructions(),
            start_pc,
            &params,
            dram,
            &read_reg,
        );
        if self.run.status != Some(TaggedRunOutcome::Done) || !draw_places_ok(&self.run) {
            table.refused_dry_run.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        let words = prepared_draw_words(&self.run, slot)?;
        if let Some(old_slot) = self.pending.take()
            && table.front_drop(old_slot)
        {
            releases.push(u16::try_from(old_slot).unwrap_or(0));
        }
        self.pending = Some(slot);
        Some(words)
    }

    /// Executes the prepared 3D draw macro tagged, returning emitted writes in `out_emits`.
    /// Returns `Err(slots)` if concretization is required.
    #[expect(
        clippy::too_many_arguments,
        reason = "executes prepared 3D list draw against current register/DRAM state"
    )]
    pub fn run_prepared<F: Fn(u16) -> u32>(
        &mut self,
        snap: &TuringMmeProgramSnapshot,
        macro_index: usize,
        params: &[u32],
        dram: &[u32],
        read_reg: F,
        shadow_ctrl: ShadowRamControl,
        table: &ListSlotTable,
        out_emits: &mut Vec<TaggedWrite>,
        releases: &mut Vec<u16>,
    ) -> Result<(), Vec<u32>> {
        let Some(slot) = self.pending else {
            return Err(Vec::new());
        };
        const { assert!(DRAW_CALL_WORDS == 2) };
        if params == [placeholder(slot, 0), placeholder(slot, 1)]
            && let Some(start_pc) = snap.macro_start_pc(macro_index)
        {
            self.dry_run(
                snap.decoded_instructions(),
                start_pc,
                params,
                dram,
                &read_reg,
            );
            if self.run.status == Some(TaggedRunOutcome::Done)
                && draw_places_ok(&self.run)
                && prepared_draw_words(&self.run, slot).is_some()
            {
                self.commit(shadow_ctrl, table, out_emits, releases);
                if let Some(s) = self.pending.take()
                    && table.front_drop(s)
                {
                    releases.push(u16::try_from(s).unwrap_or(0));
                }
                return Ok(());
            }
        }
        Err(self.collect_concretize_slots())
    }

    /// Collects all unique slot indices currently held by `DrawListFront`.
    #[must_use]
    pub fn collect_concretize_slots(&self) -> Vec<u32> {
        let mut slots = Vec::new();
        for h in self.registers.iter().chain(self.shadow.iter()) {
            let s = placeholder_slot(h.value);
            if !slots.contains(&s) {
                slots.push(s);
            }
        }
        if let Some(s) = self.pending
            && !slots.contains(&s)
        {
            slots.push(s);
        }
        if let Some((s, ..)) = self.pending_indexed
            && !slots.contains(&s)
        {
            slots.push(s);
        }
        slots
    }

    /// Replaces held draw registers, shadow entries, and pending call parameters with concrete
    /// slot words. Returns `(reg_updates, shadow_updates)` pairs to write directly into `regs`.
    pub fn apply_concretized(
        &mut self,
        slots: &[u32],
        words: &[u32],
        params: &mut [u32],
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) -> (RegWrites, RegWrites) {
        let lookup = |ph: u32| -> u32 {
            let s = placeholder_slot(ph);
            let w = placeholder_word(ph) as usize;
            slots
                .iter()
                .position(|&id| id == s)
                .and_then(|idx| {
                    words.get(idx.saturating_mul(SLOT_WORDS as usize).saturating_add(w))
                })
                .copied()
                .unwrap_or(0)
        };
        let mut reg_updates = Vec::with_capacity(self.registers.len());
        for h in self.registers.drain(..) {
            reg_updates.push((h.address, lookup(h.value)));
            let s = placeholder_slot(h.value);
            if table.front_drop(s) {
                releases.push(u16::try_from(s).unwrap_or(0));
            }
        }
        let mut shadow_updates = Vec::with_capacity(self.shadow.len());
        for h in self.shadow.drain(..) {
            shadow_updates.push((h.address, lookup(h.value)));
            let s = placeholder_slot(h.value);
            if table.front_drop(s) {
                releases.push(u16::try_from(s).unwrap_or(0));
            }
        }
        if let Some(slot) = self.pending.take() {
            for p in params.iter_mut() {
                if is_placeholder(*p)
                    && placeholder_slot(*p) == slot
                    && placeholder_word(*p) < DRAW_CALL_WORDS
                {
                    *p = lookup(*p);
                }
            }
            if table.front_drop(slot) {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
        }
        if let Some((slot, ..)) = self.pending_indexed.take() {
            for p in params.iter_mut() {
                if is_placeholder(*p)
                    && placeholder_slot(*p) == slot
                    && placeholder_word(*p) < INDEXED_DRAW_CALL_WORDS
                {
                    *p = lookup(*p);
                }
            }
            if table.front_drop(slot) {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
        }
        table.readbacks_front.fetch_add(1, Ordering::Relaxed);
        (reg_updates, shadow_updates)
    }

    fn dry_run<F: Fn(u16) -> u32>(
        &mut self,
        code: &[TuringMmeInstruction],
        start_pc: u32,
        params: &[u32],
        dram: &[u32],
        read_reg: &F,
    ) {
        let holders = &self.registers;
        run_tagged(
            code,
            start_pc,
            params,
            // Both words of the call.
            &[true; 2],
            |addr| (dram.get(usize::from(addr)).copied().unwrap_or(0), false),
            |addr| {
                let v = read_reg(addr);
                let is_t = holders.iter().any(|h| h.address == addr && h.value == v);
                (v, is_t)
            },
            &mut self.run,
        );
    }

    fn commit(
        &mut self,
        shadow_ctrl: ShadowRamControl,
        table: &ListSlotTable,
        out_emits: &mut Vec<TaggedWrite>,
        releases: &mut Vec<u16>,
    ) {
        self.committing.clear();
        for w in &self.run.emits {
            if w.tagged {
                let s = placeholder_slot(w.value);
                if !self.committing.contains(&s) {
                    self.committing.push(s);
                    table.front_hold(s);
                }
            }
        }
        out_emits.clear();
        out_emits.extend_from_slice(&self.run.emits);
        let tracks_shadow = matches!(
            shadow_ctrl,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter
        );
        for emit in &self.run.emits {
            if shadow_ctrl == ShadowRamControl::Replay {
                if let Some(sh) = self
                    .shadow
                    .iter()
                    .find(|h| h.address == emit.address)
                    .copied()
                {
                    Self::update_holder(
                        &mut self.registers,
                        sh.address,
                        sh.value,
                        true,
                        table,
                        releases,
                    );
                } else if !self.registers.is_empty() {
                    Self::update_holder(
                        &mut self.registers,
                        emit.address,
                        0,
                        false,
                        table,
                        releases,
                    );
                }
            } else {
                if emit.tagged || !self.registers.is_empty() {
                    Self::update_holder(
                        &mut self.registers,
                        emit.address,
                        emit.value,
                        emit.tagged,
                        table,
                        releases,
                    );
                }
                if tracks_shadow && (emit.tagged || !self.shadow.is_empty()) {
                    Self::update_holder(
                        &mut self.shadow,
                        emit.address,
                        emit.value,
                        emit.tagged,
                        table,
                        releases,
                    );
                }
            }
        }
        for &slot in &self.committing {
            if table.front_drop(slot) {
                releases.push(u16::try_from(slot).unwrap_or(0));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_of_the_guest_is_no_placeholder_before_a_slot_was_taken() {
        let table = ListSlotTable::new();
        let (count, first) = (placeholder(7, 0), placeholder(7, 1));
        assert!(!table.stands_in(&[count]));
        assert_eq!(table.draw_slot(count, first), None);
        assert!(table.acquire().is_some());
        assert!(table.stands_in(&[3, count]));
        assert!(!table.stands_in(&[3, 4]));
        assert_eq!(table.draw_slot(count, first), Some(7));
        assert_eq!(table.draw_slot(3, first), Some(7));
        assert_eq!(table.draw_slot(3, 4), None);
    }

    fn seed_draw_commit(
        front: &mut DrawListFront,
        slot: u32,
        shadow_ctrl: ShadowRamControl,
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
    ) {
        front.run.emits.clear();
        front.run.emits.push(TaggedWrite {
            address: DRAW_COUNT_REGISTER,
            value: placeholder(slot, 0),
            tagged: true,
        });
        front.run.emits.push(TaggedWrite {
            address: DRAW_FIRST_REGISTER,
            value: placeholder(slot, 1),
            tagged: true,
        });
        let mut out_emits = Vec::new();
        front.commit(shadow_ctrl, table, &mut out_emits, releases);
        // Simulate `run_prepared` dropping the pending hold.
        if table.front_drop(slot) {
            releases.push(u16::try_from(slot).unwrap_or(0));
        }
    }

    #[test]
    fn draw_list_front_track_settle_concretizes_regs_and_shadow() {
        let table = ListSlotTable::new();
        let slot = table.acquire().unwrap();
        let mut front = DrawListFront::default();
        let mut releases = Vec::new();
        seed_draw_commit(
            &mut front,
            slot,
            ShadowRamControl::Track,
            &table,
            &mut releases,
        );
        assert_eq!(releases, [] as [u16; 0]);
        assert!(front.holds(DRAW_COUNT_REGISTER, placeholder(slot, 0)));
        assert!(front.holds_shadow(DRAW_COUNT_REGISTER, placeholder(slot, 0)));

        let slots = front.collect_concretize_slots();
        assert_eq!(slots, vec![slot]);
        let words = [42_u32, 7_u32, 0_u32];
        let (reg_updates, shadow_updates) =
            front.apply_concretized(&slots, &words, &mut [], &table, &mut releases);
        assert_eq!(
            reg_updates,
            vec![(DRAW_COUNT_REGISTER, 42), (DRAW_FIRST_REGISTER, 7)]
        );
        assert_eq!(
            shadow_updates,
            vec![(DRAW_COUNT_REGISTER, 42), (DRAW_FIRST_REGISTER, 7)]
        );
        assert_eq!(releases, vec![u16::try_from(slot).unwrap()]);
        assert!(!front.busy());
    }

    #[test]
    fn draw_list_front_track_then_passthrough_keeps_shadow_alive_and_replay_promotes_without_readback()
     {
        let table = ListSlotTable::new();
        let slot_a = table.acquire().unwrap();
        let mut front = DrawListFront::default();
        let mut releases = Vec::new();
        seed_draw_commit(
            &mut front,
            slot_a,
            ShadowRamControl::Track,
            &table,
            &mut releases,
        );
        assert_eq!(releases, [] as [u16; 0]);

        // Untagged Passthrough write overwrites regs, while shadow retains slot_a.
        let mut regs_val = (100_u32, 200_u32);
        let shadow_val = (placeholder(slot_a, 0), placeholder(slot_a, 1));
        front.prune(
            |m| {
                if m == DRAW_COUNT_REGISTER {
                    regs_val.0
                } else {
                    regs_val.1
                }
            },
            |m| {
                if m == DRAW_COUNT_REGISTER {
                    shadow_val.0
                } else {
                    shadow_val.1
                }
            },
            &table,
            &mut releases,
        );
        assert!(releases.is_empty(), "slot_a must stay held by shadow");
        assert!(front.busy());
        assert!(!front.holds(DRAW_COUNT_REGISTER, placeholder(slot_a, 0)));
        assert!(front.holds_shadow(DRAW_COUNT_REGISTER, placeholder(slot_a, 0)));

        // Replay copies shadow back into regs; prune promotes slot_a into registers with 0 readbacks.
        regs_val = shadow_val;
        front.prune(
            |m| {
                if m == DRAW_COUNT_REGISTER {
                    regs_val.0
                } else {
                    regs_val.1
                }
            },
            |m| {
                if m == DRAW_COUNT_REGISTER {
                    shadow_val.0
                } else {
                    shadow_val.1
                }
            },
            &table,
            &mut releases,
        );
        assert_eq!(releases, [] as [u16; 0]);
        assert!(front.holds(DRAW_COUNT_REGISTER, placeholder(slot_a, 0)));
        assert!(front.holds(DRAW_FIRST_REGISTER, placeholder(slot_a, 1)));
        assert_eq!(table.stats().readbacks_front, 0);
    }

    #[test]
    fn draw_list_front_track_a_then_passthrough_b_settles_independently() {
        let table = ListSlotTable::new();
        let slot_a = table.acquire().unwrap();
        let slot_b = table.acquire().unwrap();
        let mut front = DrawListFront::default();
        let mut releases = Vec::new();
        seed_draw_commit(
            &mut front,
            slot_a,
            ShadowRamControl::Track,
            &table,
            &mut releases,
        );
        seed_draw_commit(
            &mut front,
            slot_b,
            ShadowRamControl::Passthrough,
            &table,
            &mut releases,
        );
        assert!(releases.is_empty(), "slot_a is still held in shadow");

        let slots = front.collect_concretize_slots();
        assert!(slots.contains(&slot_a) && slots.contains(&slot_b));
        let mut words = vec![0_u32; slots.len() * (SLOT_WORDS as usize)];
        for (idx, &s) in slots.iter().enumerate() {
            let base = idx * (SLOT_WORDS as usize);
            if s == slot_a {
                words[base] = 11;
                words[base + 1] = 12;
            } else {
                words[base] = 21;
                words[base + 1] = 22;
            }
        }
        let (reg_updates, shadow_updates) =
            front.apply_concretized(&slots, &words, &mut [], &table, &mut releases);
        assert_eq!(
            reg_updates,
            vec![(DRAW_COUNT_REGISTER, 21), (DRAW_FIRST_REGISTER, 22)]
        );
        assert_eq!(
            shadow_updates,
            vec![(DRAW_COUNT_REGISTER, 11), (DRAW_FIRST_REGISTER, 12)]
        );
        assert!(releases.contains(&u16::try_from(slot_a).unwrap()));
        assert!(releases.contains(&u16::try_from(slot_b).unwrap()));
        assert!(!front.busy());
    }

    #[test]
    fn draw_list_front_track_passthrough_then_track_overwrite_releases_shadow_slot() {
        let table = ListSlotTable::new();
        let slot_a = table.acquire().unwrap();
        let mut front = DrawListFront::default();
        let mut releases = Vec::new();
        seed_draw_commit(
            &mut front,
            slot_a,
            ShadowRamControl::Track,
            &table,
            &mut releases,
        );

        // Passthrough overwrite: shadow still holds slot_a.
        front.prune(
            |_| 999,
            |m| {
                if m == DRAW_COUNT_REGISTER {
                    placeholder(slot_a, 0)
                } else {
                    placeholder(slot_a, 1)
                }
            },
            &table,
            &mut releases,
        );
        assert_eq!(releases, [] as [u16; 0]);

        // Subsequent Track untagged overwrite clears both regs and shadow -> releases slot_a.
        front.prune(|_| 555, |_| 555, &table, &mut releases);
        assert_eq!(releases, vec![u16::try_from(slot_a).unwrap()]);
        assert!(!front.busy());
    }
}
