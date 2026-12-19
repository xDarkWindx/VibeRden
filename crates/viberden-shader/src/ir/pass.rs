//! Bounded, memoized IR pass helpers and translation watchdog (`docs/architecture.md` §8.3).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::contract::{
    BindingClass, ShaderCacheKey, ShaderError, cbuf_descriptor_binding, resolve_descriptor_binding,
};
use crate::ir::{
    AttrId, CbufBinding, DYNAMIC_CBUF_MAX_BYTE_OFFSET, Inst, IrProgram, SsboBinding,
    StorageImageBinding, StorageImageDim, StorageImageFormat, StorageImageHandle, SysVal,
    TexTarget, Texture2dBinding, ValueId,
};

/// Bounded node-visit budget preventing runaway IR analysis passes (§8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrPassBudget {
    visited: u32,
    limit: u32,
}

impl IrPassBudget {
    /// Creates a new visit budget allowing at most `limit` node visits.
    #[must_use]
    pub const fn new(limit: u32) -> Self {
        Self { visited: 0, limit }
    }

    /// Records one node visit and fails closed with [`ShaderError::PassBudgetExceeded`] if over limit.
    pub fn visit(&mut self, pass: &'static str) -> Result<(), ShaderError> {
        let next = self.visited.saturating_add(1);
        if next > self.limit {
            return Err(ShaderError::PassBudgetExceeded {
                pass,
                visited: next,
                limit: self.limit,
            });
        }
        self.visited = next;
        Ok(())
    }

    /// Number of node visits consumed so far.
    #[must_use]
    pub const fn visited(&self) -> u32 {
        self.visited
    }
}

/// Positive and negative memoization cache for SSA graph walks (`O(N)` instead of `O(2^N)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoCache<T> {
    entries: BTreeMap<ValueId, Option<T>>,
}

impl<T> Default for MemoCache<T> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
}

impl<T: Copy> MemoCache<T> {
    /// Returns `Some(cached_result)` on cache hit (positive `Some(v)` or negative `None`).
    #[must_use]
    pub fn get(&self, id: ValueId) -> Option<Option<T>> {
        self.entries.get(&id).copied()
    }

    /// Inserts a positive (`Some(v)`) or negative (`None`) memoized result.
    pub fn insert(&mut self, id: ValueId, value: Option<T>) {
        self.entries.insert(id, value);
    }
}

/// Structured watchdog alert emitted when a translation pass exceeds its latency threshold (§8.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchdogReport {
    pub shader_hash: ShaderCacheKey,
    pub pass_name: &'static str,
    pub elapsed_ms: u64,
    pub ir_nodes: u32,
}

/// Pure pass-latency watchdog checking elapsed time against a configured millisecond threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IrPassWatchdog {
    pub threshold_ms: u64,
}

impl IrPassWatchdog {
    /// Creates a watchdog with the given millisecond threshold (default 200 ms per §8.3).
    #[must_use]
    pub const fn new(threshold_ms: u64) -> Self {
        Self { threshold_ms }
    }

    /// Evaluates a completed pass and returns a [`WatchdogReport`] if `elapsed_ms >= threshold_ms`.
    #[must_use]
    pub const fn check(
        &self,
        shader_hash: ShaderCacheKey,
        pass_name: &'static str,
        elapsed_ms: u64,
        ir_nodes: u32,
    ) -> Option<WatchdogReport> {
        if elapsed_ms >= self.threshold_ms {
            Some(WatchdogReport {
                shader_hash,
                pass_name,
                elapsed_ms,
                ir_nodes,
            })
        } else {
            None
        }
    }
}

/// Maximum per-thread local memory words (`64 KiB`, fail-closed cap, `[B5]`).
pub const MAX_LOCAL_MEM_WORDS: u32 = 16_384;
/// Maximum workgroup shared memory words (`48 KiB`, Maxwell `SM_53` hardware cap, `[B5]`).
pub const MAX_SHARED_MEM_WORDS: u32 = 12_288;

fn static_word_index(program: &IrProgram, val: ValueId) -> Option<u32> {
    match program.get_inst(val).map(|n| &n.inst)? {
        Inst::ConstU32(w) => Some(*w),
        Inst::IAdd(a, b) => match (
            program.get_inst(*a).map(|n| &n.inst),
            program.get_inst(*b).map(|n| &n.inst),
        ) {
            (Some(Inst::ConstU32(x)), Some(Inst::ConstU32(y))) => Some(x.saturating_add(*y)),
            _ => None,
        },
        _ => None,
    }
}

/// Walks all IR blocks under `budget` and populates `program.resources` deterministically.
type TexKeyMap = BTreeMap<(Option<u32>, u32), (Option<TexTarget>, bool)>;

pub fn collect_resources(
    program: &mut IrProgram,
    budget: &mut IrPassBudget,
) -> Result<(), ShaderError> {
    let mut cbuf_max: BTreeMap<u32, u32> = BTreeMap::new();
    let mut dynamic_cbuf_mask: u32 = 0;
    let mut tex_keys: TexKeyMap = BTreeMap::new();
    let mut heap_bindings = 0u8;
    // (cbuf_binding, cbuf_byte_offset) -> (writable, min_byte_range)
    let mut ssbo_map: BTreeMap<(u32, u32), (bool, u32)> = BTreeMap::new();
    let mut storage_image_map: BTreeMap<
        StorageImageHandle,
        (StorageImageDim, StorageImageFormat, bool, bool),
    > = BTreeMap::new();
    let mut uses_local_mem = false;
    let mut max_local_word = 0u32;
    let mut uses_shared_mem = false;
    let mut max_shared_word = 0u32;
    let mut inputs: BTreeSet<AttrId> = BTreeSet::new();
    let mut outputs: BTreeSet<AttrId> = BTreeSet::new();
    let mut sys_vals: BTreeSet<SysVal> = BTreeSet::new();
    let mut uses_discard = false;

    for block in &program.blocks {
        for node in &block.insts {
            budget.visit("collect_resources")?;
            match node.inst {
                Inst::LoadCbuf {
                    binding,
                    byte_offset,
                } => {
                    let entry = cbuf_max.entry(binding).or_insert(0);
                    *entry = (*entry).max(byte_offset);
                }
                Inst::LoadCbufDynamic { binding, .. } => {
                    if let Some(bit) = 1u32.checked_shl(binding) {
                        dynamic_cbuf_mask |= bit;
                    }
                    let entry = cbuf_max.entry(binding).or_insert(0);
                    *entry = (*entry).max(DYNAMIC_CBUF_MAX_BYTE_OFFSET);
                }
                Inst::SampleTex2d { .. }
                | Inst::FetchTex2d { .. }
                | Inst::SampleTex2dGrad { .. }
                | Inst::QueryTex2dSize { .. }
                | Inst::QueryTex2dLevels { .. }
                | Inst::SampleTex { .. }
                | Inst::FetchTex { .. }
                | Inst::GatherTex { .. }
                | Inst::GatherTexPtp { .. }
                | Inst::QueryTexLod { .. }
                | Inst::SampleTexGrad { .. } => {
                    record_tex_or_heap_inst(&node.inst, &mut tex_keys, &mut heap_bindings)?;
                }
                Inst::LoadAttr { attr } | Inst::LoadAttrVertex { attr, .. } => {
                    inputs.insert(attr);
                }
                Inst::LoadAttrIndexed {
                    active_slot_mask, ..
                } => {
                    for slot in 0..32u8 {
                        if (active_slot_mask & (1u32 << slot)) != 0 {
                            for comp in 0..4 {
                                inputs.insert(AttrId::Generic(slot, comp));
                            }
                        }
                    }
                }
                Inst::StoreAttr { attr, .. } | Inst::StoreAttrVertex { attr, .. } => {
                    outputs.insert(attr);
                }
                Inst::LoadSysVal(sv) => {
                    sys_vals.insert(sv);
                }
                Inst::TensorMulAdd168 { .. } => {
                    sys_vals.insert(SysVal::SubgroupLocalInvocationId);
                }
                Inst::Discard => {
                    uses_discard = true;
                }
                Inst::LoadGlobalU32 { .. }
                | Inst::SsboInBounds { .. }
                | Inst::StoreGlobalU32 { .. }
                | Inst::AtomicGlobalU32 { .. }
                | Inst::AtomicGlobalCasU32 { .. } => {
                    record_ssbo_inst(program, &node.inst, &mut cbuf_max, &mut ssbo_map);
                }
                Inst::ImageRead {
                    handle,
                    dim,
                    format,
                    ..
                }
                | Inst::ImageWrite {
                    handle,
                    dim,
                    format,
                    ..
                }
                | Inst::ImageAtomicU32 {
                    handle,
                    dim,
                    format,
                    ..
                } => {
                    let is_read = matches!(
                        node.inst,
                        Inst::ImageRead { .. } | Inst::ImageAtomicU32 { .. }
                    );
                    let is_write = matches!(
                        node.inst,
                        Inst::ImageWrite { .. } | Inst::ImageAtomicU32 { .. }
                    );
                    record_storage_image_inst(
                        handle,
                        dim,
                        format,
                        (is_read, is_write),
                        &mut storage_image_map,
                    )?;
                }
                Inst::LoadLocalMemU32 { word_index }
                | Inst::StoreLocalMemU32 { word_index, .. } => {
                    uses_local_mem = true;
                    if let Some(w) = static_word_index(program, word_index) {
                        max_local_word = max_local_word.max(w);
                    }
                }
                Inst::LoadSharedU32 { word_index }
                | Inst::StoreSharedU32 { word_index, .. }
                | Inst::AtomicSharedU32 { word_index, .. }
                | Inst::AtomicSharedCasU32 { word_index, .. } => {
                    uses_shared_mem = true;
                    if let Some(w) = static_word_index(program, word_index) {
                        max_shared_word = max_shared_word.max(w);
                    }
                }
                _ => {}
            }
        }
    }

    program.resources.bindless_heap_bindings = heap_bindings;
    finalize_collected_resources(
        program,
        cbuf_max,
        dynamic_cbuf_mask,
        tex_keys,
        ssbo_map,
        storage_image_map,
        (uses_local_mem, max_local_word),
        (uses_shared_mem, max_shared_word),
        inputs,
        outputs,
        sys_vals,
        uses_discard,
    )
}

fn record_storage_image_inst(
    handle: StorageImageHandle,
    dim: StorageImageDim,
    format: StorageImageFormat,
    (is_read, is_write): (bool, bool),
    map: &mut BTreeMap<StorageImageHandle, (StorageImageDim, StorageImageFormat, bool, bool)>,
) -> Result<(), ShaderError> {
    if let Some((prev_dim, prev_fmt, r, w)) = map.get_mut(&handle) {
        if *prev_dim != dim || *prev_fmt != format {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "storage image handle used with conflicting dimensionality or format",
            });
        }
        *r |= is_read;
        *w |= is_write;
    } else {
        map.insert(handle, (dim, format, is_read, is_write));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal helper splitting resource finalization from IR walk"
)]
fn finalize_collected_resources(
    program: &mut IrProgram,
    cbuf_max: BTreeMap<u32, u32>,
    dynamic_cbuf_mask: u32,
    tex_keys: TexKeyMap,
    ssbo_map: BTreeMap<(u32, u32), (bool, u32)>,
    storage_image_map: BTreeMap<
        StorageImageHandle,
        (StorageImageDim, StorageImageFormat, bool, bool),
    >,
    local_mem: (bool, u32),
    shared_mem: (bool, u32),
    inputs: BTreeSet<AttrId>,
    outputs: BTreeSet<AttrId>,
    sys_vals: BTreeSet<SysVal>,
    uses_discard: bool,
) -> Result<(), ShaderError> {
    let mut cbufs = Vec::with_capacity(cbuf_max.len());
    for (binding, max_byte_offset) in cbuf_max {
        let descriptor_binding =
            resolve_descriptor_binding(program.stage, BindingClass::Ubo, binding)?;
        cbufs.push(CbufBinding {
            binding,
            descriptor_binding,
            max_byte_offset,
        });
    }
    program.resources.cbufs = cbufs;
    program.resources.dynamic_cbuf_mask = dynamic_cbuf_mask;
    let mut textures_2d = Vec::with_capacity(tex_keys.len());
    for (idx, ((cbuf_binding, cbuf_byte_offset), (target, query_only))) in
        tex_keys.into_iter().enumerate()
    {
        let slot = u32::try_from(idx).unwrap_or(u32::MAX);
        let binding =
            resolve_descriptor_binding(program.stage, BindingClass::CombinedImageSampler, slot)?;
        textures_2d.push(Texture2dBinding {
            binding,
            cbuf_binding,
            cbuf_byte_offset,
            target: target.unwrap_or(TexTarget::Color2D),
            query_only,
        });
    }
    program.resources.textures_2d = textures_2d;
    let mut ssbos = Vec::with_capacity(ssbo_map.len());
    let mut uses_ssbo_writes = false;
    for (idx, ((cbuf_binding, cbuf_byte_offset), (writable, min_byte_range))) in
        ssbo_map.into_iter().enumerate()
    {
        let slot = u32::try_from(idx).unwrap_or(u32::MAX);
        let binding = resolve_descriptor_binding(program.stage, BindingClass::Ssbo, slot)?;
        if writable {
            uses_ssbo_writes = true;
        }
        ssbos.push(SsboBinding {
            binding,
            cbuf_binding,
            cbuf_byte_offset,
            writable,
            min_byte_range,
        });
    }
    program.resources.ssbos = ssbos;
    program.resources.uses_ssbo_writes = uses_ssbo_writes;
    let mut storage_images = Vec::with_capacity(storage_image_map.len());
    let mut uses_storage_image_writes = false;
    for (idx, (handle, (dim, format, readable, writable))) in
        storage_image_map.into_iter().enumerate()
    {
        let slot = u32::try_from(idx).unwrap_or(u32::MAX);
        let binding = resolve_descriptor_binding(program.stage, BindingClass::StorageImage, slot)?;
        if writable {
            uses_storage_image_writes = true;
        }
        storage_images.push(StorageImageBinding {
            binding,
            handle,
            dim,
            format,
            readable,
            writable,
        });
    }
    program.resources.storage_images = storage_images;
    program.resources.uses_storage_image_writes = uses_storage_image_writes;
    let (uses_local_mem, max_local_word) = local_mem;
    let (uses_shared_mem, max_shared_word) = shared_mem;
    if uses_local_mem {
        let base = if program.resources.local_mem_words > 0 {
            program.resources.local_mem_words
        } else {
            256
        };
        let needed = max_local_word.saturating_add(1).max(base);
        if needed > MAX_LOCAL_MEM_WORDS {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "local memory size exceeds MAX_LOCAL_MEM_WORDS",
            });
        }
        program.resources.local_mem_words = needed;
    } else {
        program.resources.local_mem_words = 0;
    }
    if uses_shared_mem {
        if program.resources.shared_mem_words > 0
            && max_shared_word >= program.resources.shared_mem_words
        {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "static shared memory offset exceeds declared shared_mem_words",
            });
        }
        let base = if program.resources.shared_mem_words > 0 {
            program.resources.shared_mem_words
        } else {
            256
        };
        let needed = max_shared_word.saturating_add(1).max(base);
        if needed > MAX_SHARED_MEM_WORDS {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "shared memory size exceeds MAX_SHARED_MEM_WORDS",
            });
        }
        program.resources.shared_mem_words = needed;
    } else {
        program.resources.shared_mem_words = 0;
    }
    program.resources.input_attrs = inputs.into_iter().collect();
    program.resources.output_attrs = outputs.into_iter().collect();
    program.resources.sys_vals = sys_vals.into_iter().collect();
    program.resources.uses_discard = uses_discard;
    Ok(())
}

fn record_tex_or_heap_inst(
    inst: &Inst,
    tex_keys: &mut TexKeyMap,
    heap_bindings: &mut u8,
) -> Result<(), ShaderError> {
    match heap_tex_binding(inst)? {
        Some(binding) => {
            *heap_bindings |= 1u8 << binding;
            Ok(())
        }
        None => record_tex_inst(inst, tex_keys),
    }
}

/// Heap binding of a texture instruction that reads through the bindless heap, or `None` when it
/// uses a constant buffer handle. Size/level queries carry no target and use the 2D array.
fn heap_tex_binding(inst: &Inst) -> Result<Option<u32>, ShaderError> {
    let target = match *inst {
        Inst::SampleTex2d {
            heap_handle: Some(_),
            ..
        }
        | Inst::FetchTex2d {
            heap_handle: Some(_),
            ..
        }
        | Inst::SampleTex2dGrad {
            heap_handle: Some(_),
            ..
        }
        | Inst::QueryTex2dSize {
            heap_handle: Some(_),
            ..
        }
        | Inst::QueryTex2dLevels {
            heap_handle: Some(_),
            ..
        } => TexTarget::Color2D,
        Inst::SampleTex {
            heap_handle: Some(_),
            target,
            ..
        }
        | Inst::FetchTex {
            heap_handle: Some(_),
            target,
            ..
        }
        | Inst::GatherTex {
            heap_handle: Some(_),
            target,
            ..
        }
        | Inst::GatherTexPtp {
            heap_handle: Some(_),
            target,
            ..
        }
        | Inst::QueryTexLod {
            heap_handle: Some(_),
            target,
            ..
        }
        | Inst::SampleTexGrad {
            heap_handle: Some(_),
            target,
            ..
        } => target,
        _ => return Ok(None),
    };
    target
        .heap_binding()
        .map(Some)
        .ok_or(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "multisampled texture through the bindless texture heap",
        })
}

fn record_tex_inst(inst: &Inst, tex_keys: &mut TexKeyMap) -> Result<(), ShaderError> {
    let (key, target, is_query) = match *inst {
        Inst::SampleTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            ..
        }
        | Inst::FetchTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            ..
        }
        | Inst::SampleTex2dGrad {
            cbuf_binding,
            cbuf_byte_offset,
            ..
        } => ((cbuf_binding, cbuf_byte_offset), Some(TexTarget::Color2D), false),
        Inst::QueryTex2dSize {
            cbuf_binding,
            cbuf_byte_offset,
            ..
        }
        | Inst::QueryTex2dLevels {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: _,
        } => ((cbuf_binding, cbuf_byte_offset), None, true),
        Inst::SampleTex {
            cbuf_binding,
            cbuf_byte_offset,
            target,
            ..
        }
        | Inst::FetchTex {
            cbuf_binding,
            cbuf_byte_offset,
            target,
            ..
        }
        | Inst::GatherTex {
            cbuf_binding,
            cbuf_byte_offset,
            target,
            ..
        }
        | Inst::GatherTexPtp {
            cbuf_binding,
            cbuf_byte_offset,
            target,
            ..
        }
        | Inst::QueryTexLod {
            cbuf_binding,
            cbuf_byte_offset,
            target,
            ..
        }
        | Inst::SampleTexGrad {
            cbuf_binding,
            cbuf_byte_offset,
            target,
            ..
        } => ((cbuf_binding, cbuf_byte_offset), Some(target), false),
        _ => return Ok(()),
    };
    match tex_keys.entry(key) {
        std::collections::btree_map::Entry::Vacant(v) => {
            v.insert((target, is_query));
        }
        std::collections::btree_map::Entry::Occupied(mut o) => {
            let (prev_target, prev_query_only) = o.get_mut();
            *prev_query_only &= is_query;
            if let Some(new_t) = target {
                match *prev_target {
                    None => *prev_target = Some(new_t),
                    Some(old_t) if old_t != new_t => {
                        return Err(ShaderError::UnsupportedFeature {
                            offset: 0,
                            detail: "conflicting texture target types on same handle",
                        });
                    }
                    Some(_) => {}
                }
            }
        }
    }
    Ok(())
}

fn record_ssbo_inst(
    program: &IrProgram,
    inst: &Inst,
    cbuf_max: &mut BTreeMap<u32, u32>,
    ssbo_map: &mut BTreeMap<(u32, u32), (bool, u32)>,
) {
    let (key, byte_offset, width_bytes, writable) = match *inst {
        Inst::LoadGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            access_bytes,
        } => (
            (cbuf_binding, cbuf_byte_offset),
            byte_offset,
            u32::from(access_bytes),
            false,
        ),
        Inst::SsboInBounds {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            width_bytes,
        } => (
            (cbuf_binding, cbuf_byte_offset),
            byte_offset,
            width_bytes,
            false,
        ),
        Inst::StoreGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        }
        | Inst::AtomicGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        }
        | Inst::AtomicGlobalCasU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            ..
        } => ((cbuf_binding, cbuf_byte_offset), byte_offset, 4, true),
        _ => return,
    };
    let cbuf_entry = cbuf_max.entry(key.0).or_insert(0);
    *cbuf_entry = (*cbuf_entry).max(key.1.saturating_add(4));
    let min_range = static_ssbo_min_range(program, byte_offset, width_bytes);
    let entry = ssbo_map.entry(key).or_insert((writable, 4));
    entry.0 |= writable;
    entry.1 = entry.1.max(min_range);
}

fn static_ssbo_min_range(program: &IrProgram, byte_offset: ValueId, width_bytes: u32) -> u32 {
    match program.get_inst(byte_offset).map(|n| &n.inst) {
        Some(Inst::ConstU32(off)) if off.cast_signed() >= 0 => {
            let end = off.saturating_add(width_bytes);
            end.saturating_add(3) & !3
        }
        _ => 4,
    }
}

struct TraceFrame {
    id: ValueId,
    children: Vec<ValueId>,
    next_child: usize,
}

enum TraceStep {
    Resolved(Option<CbufBinding>),
    Descend(Vec<ValueId>),
}

fn inspect_trace_node(program: &IrProgram, id: ValueId) -> TraceStep {
    match program.get_inst(id).map(|n| &n.inst) {
        Some(Inst::LoadCbuf {
            binding,
            byte_offset,
        }) => TraceStep::Resolved(Some(CbufBinding {
            binding: *binding,
            descriptor_binding: cbuf_descriptor_binding(program.stage, *binding),
            max_byte_offset: *byte_offset,
        })),
        Some(Inst::BitcastU32ToF32(src) | Inst::BitcastF32ToU32(src)) => {
            TraceStep::Descend(vec![*src])
        }
        Some(Inst::Select {
            if_true, if_false, ..
        }) => {
            // Deliberately skip `cond` (U1) per §8.3; walk data arms only.
            TraceStep::Descend(vec![*if_true, *if_false])
        }
        Some(Inst::Phi { incoming, .. }) => {
            TraceStep::Descend(incoming.iter().map(|&(_, val)| val).collect())
        }
        _ => TraceStep::Resolved(None),
    }
}

/// Iterative, memoized SSA origin walk tracing whether `root` originates from a constant buffer load.
///
/// Uses an explicit worklist stack (zero recursion / stack-overflow risk within [`IrPassBudget`]),
/// follows data operands of `Select`, `Bitcast*`, and `Phi` only (never `Select.cond`), and caches
/// both positive and negative results so DAG diamonds stay `O(N)`.
pub fn trace_cbuf_origin(
    program: &IrProgram,
    root: ValueId,
    budget: &mut IrPassBudget,
    memo: &mut MemoCache<CbufBinding>,
) -> Result<Option<CbufBinding>, ShaderError> {
    if let Some(cached) = memo.get(root) {
        return Ok(cached);
    }
    budget.visit("trace_cbuf_origin")?;
    let mut in_stack: HashSet<ValueId> = HashSet::new();
    let mut stack: Vec<TraceFrame> = match inspect_trace_node(program, root) {
        TraceStep::Resolved(res) => {
            memo.insert(root, res);
            return Ok(res);
        }
        TraceStep::Descend(children) => {
            in_stack.insert(root);
            vec![TraceFrame {
                id: root,
                children,
                next_child: 0,
            }]
        }
    };

    let mut last_result: Option<CbufBinding> = None;
    while let Some(top) = stack.last_mut() {
        if let Some(hit) = last_result {
            let finished_id = top.id;
            stack.pop();
            in_stack.remove(&finished_id);
            memo.insert(finished_id, Some(hit));
            continue;
        }
        let Some(&child) = top.children.get(top.next_child) else {
            let finished_id = top.id;
            stack.pop();
            in_stack.remove(&finished_id);
            memo.insert(finished_id, None);
            last_result = None;
            continue;
        };
        top.next_child = top.next_child.saturating_add(1);

        if let Some(cached) = memo.get(child) {
            last_result = cached;
            continue;
        }
        if in_stack.contains(&child) {
            last_result = None;
            continue;
        }
        budget.visit("trace_cbuf_origin")?;
        match inspect_trace_node(program, child) {
            TraceStep::Resolved(res) => {
                memo.insert(child, res);
                last_result = res;
            }
            TraceStep::Descend(children) => {
                in_stack.insert(child);
                stack.push(TraceFrame {
                    id: child,
                    children,
                    next_child: 0,
                });
                last_result = None;
            }
        }
    }
    Ok(last_result)
}

struct UniqueTraceFrame {
    id: ValueId,
    children: Vec<ValueId>,
    next_child: usize,
    accum: Option<CbufBinding>,
    failed: bool,
}

fn merge_unique_origin(frame: &mut UniqueTraceFrame, child_res: Option<CbufBinding>) {
    let Some(cb) = child_res else {
        frame.failed = true;
        return;
    };
    if let Some(prev) = frame.accum {
        if prev.binding != cb.binding || prev.max_byte_offset != cb.max_byte_offset {
            frame.failed = true;
        }
    } else {
        frame.accum = Some(cb);
    }
}

/// Strict iterative, memoized SSA origin walk requiring ALL reachable data arms of `Select`,
/// `Phi`, and `Bitcast*` to resolve to the exact same `(binding, max_byte_offset)` cbuf load.
///
/// Returns `Ok(None)` if any arm is non-cbuf (constant/dynamic), cyclic, empty, or disagrees on
/// constant buffer bank or byte offset. Used for fail-closed bindless texture handle resolution.
pub fn trace_unique_cbuf_origin(
    program: &IrProgram,
    root: ValueId,
    budget: &mut IrPassBudget,
    memo: &mut MemoCache<CbufBinding>,
) -> Result<Option<CbufBinding>, ShaderError> {
    if let Some(cached) = memo.get(root) {
        return Ok(cached);
    }
    budget.visit("trace_unique_cbuf_origin")?;
    let mut in_stack: HashSet<ValueId> = HashSet::new();
    let mut stack: Vec<UniqueTraceFrame> = match inspect_trace_node(program, root) {
        TraceStep::Resolved(res) => {
            memo.insert(root, res);
            return Ok(res);
        }
        TraceStep::Descend(children) => {
            if children.is_empty() {
                memo.insert(root, None);
                return Ok(None);
            }
            in_stack.insert(root);
            vec![UniqueTraceFrame {
                id: root,
                children,
                next_child: 0,
                accum: None,
                failed: false,
            }]
        }
    };

    while let Some(top) = stack.last_mut() {
        if top.failed || top.next_child >= top.children.len() {
            let finished_id = top.id;
            let res = if top.failed { None } else { top.accum };
            stack.pop();
            in_stack.remove(&finished_id);
            memo.insert(finished_id, res);
            if let Some(parent) = stack.last_mut() {
                merge_unique_origin(parent, res);
            } else {
                return Ok(res);
            }
            continue;
        }
        let Some(&child) = top.children.get(top.next_child) else {
            top.failed = true;
            continue;
        };
        top.next_child = top.next_child.saturating_add(1);

        if let Some(cached) = memo.get(child) {
            merge_unique_origin(top, cached);
            continue;
        }
        if in_stack.contains(&child) {
            top.failed = true;
            continue;
        }
        budget.visit("trace_unique_cbuf_origin")?;
        match inspect_trace_node(program, child) {
            TraceStep::Resolved(res) => {
                memo.insert(child, res);
                merge_unique_origin(top, res);
            }
            TraceStep::Descend(children) => {
                if children.is_empty() {
                    memo.insert(child, None);
                    top.failed = true;
                } else {
                    in_stack.insert(child);
                    stack.push(UniqueTraceFrame {
                        id: child,
                        children,
                        next_child: 0,
                        accum: None,
                        failed: false,
                    });
                }
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{ShaderStage, texture_2d_descriptor_binding};
    use crate::ir::IrType;

    #[test]
    fn memoized_select_diamond_is_linear_and_skips_condition() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let cond = prog.emit(blk, Some(IrType::U1), Inst::ConstBool(true));
        let mut cur = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));

        // 24-deep Select diamond would be 2^24 visits without memoization; with memoization <= 26.
        for _ in 0..24 {
            cur = prog.emit(
                blk,
                Some(IrType::U32),
                Inst::Select {
                    cond,
                    if_true: cur,
                    if_false: cur,
                    ty: IrType::U32,
                },
            );
        }

        let mut budget = IrPassBudget::new(32);
        let mut memo = MemoCache::default();
        let origin = trace_cbuf_origin(&prog, cur, &mut budget, &mut memo).unwrap();
        assert_eq!(origin, None);
        assert_eq!(budget.visited(), 25);
    }

    #[test]
    fn trace_cbuf_origin_finds_load_through_bitcast_and_select() {
        let mut prog = IrProgram::new(ShaderStage::Vertex);
        let blk = prog.new_block();
        let cond = prog.emit(blk, Some(IrType::U1), Inst::ConstBool(false));
        let cbuf = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 2,
                byte_offset: 16,
            },
        );
        let as_f32 = prog.emit(blk, Some(IrType::F32), Inst::BitcastU32ToF32(cbuf));
        let zero = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(0));
        let sel = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::Select {
                cond,
                if_true: zero,
                if_false: as_f32,
                ty: IrType::F32,
            },
        );

        let mut budget = IrPassBudget::new(16);
        let mut memo = MemoCache::default();
        let origin = trace_cbuf_origin(&prog, sel, &mut budget, &mut memo).unwrap();
        assert_eq!(
            origin,
            Some(CbufBinding {
                binding: 2,
                descriptor_binding: cbuf_descriptor_binding(ShaderStage::Vertex, 2),
                max_byte_offset: 16,
            })
        );

        // Also trace through Inst::Phi (both miss-then-hit and direct).
        let blk2 = prog.new_block();
        let phi = prog.emit(
            blk2,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: vec![(blk, zero), (blk2, cbuf)],
            },
        );
        let mut budget2 = IrPassBudget::new(16);
        let mut memo2 = MemoCache::default();
        assert_eq!(
            trace_cbuf_origin(&prog, phi, &mut budget2, &mut memo2).unwrap(),
            Some(CbufBinding {
                binding: 2,
                descriptor_binding: cbuf_descriptor_binding(ShaderStage::Vertex, 2),
                max_byte_offset: 16,
            })
        );
    }

    #[test]
    fn pass_budget_and_watchdog_enforce_thresholds() {
        let mut budget = IrPassBudget::new(1);
        assert_eq!(budget.visit("test_pass"), Ok(()));
        assert_eq!(
            budget.visit("test_pass"),
            Err(ShaderError::PassBudgetExceeded {
                pass: "test_pass",
                visited: 2,
                limit: 1,
            })
        );

        let wd = IrPassWatchdog::new(200);
        let key = ShaderCacheKey([0xAB; 32]);
        assert_eq!(wd.check(key, "p", 199, 10), None);
        let report = wd.check(key, "p", 200, 10).unwrap();
        assert_eq!(report.shader_hash, key);
        assert_eq!(report.pass_name, "p");
        assert_eq!(report.elapsed_ms, 200);
        assert_eq!(report.ir_nodes, 10);
    }

    #[test]
    fn collect_resources_tracks_max_cbuf_offsets_attrs_and_discard() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 1,
                byte_offset: 32,
            },
        );
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 1,
                byte_offset: 16,
            },
        );
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 1,
                byte_offset: 48,
            },
        );
        let inp = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttr {
                attr: AttrId::Generic(0, 0),
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::StoreAttr {
                attr: AttrId::ColorTarget(0, 0),
                value: inp,
            },
        );
        let _ = prog.emit(blk, None, Inst::Discard);

        let mut budget = IrPassBudget::new(16);
        collect_resources(&mut prog, &mut budget).unwrap();
        assert_eq!(
            prog.resources.cbufs,
            vec![CbufBinding {
                binding: 1,
                descriptor_binding: cbuf_descriptor_binding(ShaderStage::Fragment, 1),
                max_byte_offset: 48,
            }]
        );
        assert_eq!(prog.resources.input_attrs, vec![AttrId::Generic(0, 0)]);
        assert_eq!(prog.resources.output_attrs, vec![AttrId::ColorTarget(0, 0)]);
        assert!(prog.resources.uses_discard);
        assert_eq!(prog.node_count(), 6);
        assert!(prog.is_block_terminated(blk));
    }

    #[test]
    fn collect_resources_load_attr_indexed_records_all_32_generic_slots() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let off = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let _ = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttrIndexed {
                byte_offset: off,
                vertex: None,
                active_slot_mask: u32::MAX,
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);
        let mut budget = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut budget).unwrap();
        assert_eq!(prog.resources.input_attrs.len(), 128);
        assert!(prog.resources.input_attrs.contains(&AttrId::Generic(31, 3)));
    }

    #[test]
    fn collect_resources_load_attr_indexed_respects_active_slot_mask() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let off = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let _ = prog.emit(
            blk,
            Some(IrType::F32),
            Inst::LoadAttrIndexed {
                byte_offset: off,
                vertex: None,
                active_slot_mask: (1u32 << 0) | (1u32 << 3),
            },
        );
        let _ = prog.emit(blk, None, Inst::Return);
        let mut budget = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut budget).unwrap();
        assert_eq!(prog.resources.input_attrs.len(), 8);
        for comp in 0..4 {
            assert!(
                prog.resources
                    .input_attrs
                    .contains(&AttrId::Generic(0, comp))
            );
            assert!(
                prog.resources
                    .input_attrs
                    .contains(&AttrId::Generic(3, comp))
            );
        }
        assert!(!prog.resources.input_attrs.contains(&AttrId::Generic(1, 0)));
    }

    #[test]
    fn collect_resources_tracks_unbounded_textures_2d_and_sys_vals() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let u = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(0));
        let v = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(0));
        let ix = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        // 20 unique 2D texture bindings (> 16) verify zero 16-slot truncation.
        for i in 0u32..18u32 {
            let _ = prog.emit(
                blk,
                Some(IrType::Vec4F32),
                Inst::SampleTex2d {
                    cbuf_binding: None,
                    cbuf_byte_offset: i.saturating_mul(4),
                    heap_handle: None,
                    coord_u: u,
                    coord_v: v,
                },
            );
        }
        for i in 18u32..20u32 {
            let _ = prog.emit(
                blk,
                Some(IrType::Vec4F32),
                Inst::FetchTex2d {
                    cbuf_binding: None,
                    cbuf_byte_offset: i.saturating_mul(4),
                    heap_handle: None,
                    coord_x: ix,
                    coord_y: ix,
                    lod: ix,
                },
            );
        }
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId),
        );
        let _ = prog.emit(blk, None, Inst::Return);

        let mut budget = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut budget).unwrap();
        assert_eq!(prog.resources.textures_2d.len(), 20);
        assert_eq!(
            prog.resources.textures_2d[0],
            Texture2dBinding {
                binding: texture_2d_descriptor_binding(ShaderStage::Fragment, 0),
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                target: TexTarget::Color2D,
                query_only: false,
            }
        );
        assert_eq!(
            prog.resources.textures_2d[19],
            Texture2dBinding {
                binding: texture_2d_descriptor_binding(ShaderStage::Fragment, 19),
                cbuf_binding: None,
                cbuf_byte_offset: 76,
                target: TexTarget::Color2D,
                query_only: false,
            }
        );
        assert_eq!(
            prog.resources.sys_vals,
            vec![SysVal::SubgroupLocalInvocationId]
        );
    }

    #[test]
    fn collect_resources_marks_txq_only_bindings_query_only_even_when_written_by_sust() {
        let mut prog = IrProgram::new(ShaderStage::Compute);
        let blk = prog.new_block();
        let zero_u = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let zero_f = prog.emit(blk, Some(IrType::F32), Inst::ConstF32(0));

        // Handle 0:0xe8 used ONLY by QueryTex2dSize + QueryTex2dLevels AND written by ImageWrite (SUST).
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::QueryTex2dSize {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0xe8,
                heap_handle: None,
                lod: zero_u,
                component: 0,
            },
        );
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::QueryTex2dLevels {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0xe8,
                heap_handle: None,
            },
        );
        let _ = prog.emit(
            blk,
            None,
            Inst::ImageWrite {
                handle: StorageImageHandle {
                    cbuf_binding: Some(0),
                    cbuf_byte_offset: 0xe8,
                },
                dim: StorageImageDim::Dim2D,
                format: StorageImageFormat::Rgba16f,
                coords: [zero_u, zero_u, zero_u],
                data: [zero_u, zero_u, zero_u, zero_u],
            },
        );

        // Handle 0:0x98 used by BOTH QueryTex2dSize AND SampleTex -> MUST NOT be query_only.
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::QueryTex2dSize {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0x98,
                heap_handle: None,
                lod: zero_u,
                component: 1,
            },
        );
        let _ = prog.emit(
            blk,
            Some(IrType::Vec4F32),
            Inst::SampleTex {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0x98,
                heap_handle: None,
                target: TexTarget::Color2D,
                coords: [Some(zero_f), Some(zero_f), None, None],
                lod: crate::ir::TexLodMode::Implicit,
                dref: None,
                offset: [None, None, None],
            },
        );

        // Handle 0:0x40 used by FetchTex then QueryTex2dLevels (reverse order) -> MUST NOT be query_only.
        let _ = prog.emit(
            blk,
            Some(IrType::Vec4F32),
            Inst::FetchTex {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0x40,
                heap_handle: None,
                target: TexTarget::Color2D,
                coords: [Some(zero_u), Some(zero_u), None, None],
                lod: zero_u,
                sample_index: None,
                offset: [None, None, None],
            },
        );
        let _ = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::QueryTex2dLevels {
                cbuf_binding: Some(0),
                cbuf_byte_offset: 0x40,
                heap_handle: None,
            },
        );

        let _ = prog.emit(blk, None, Inst::Return);

        let mut budget = IrPassBudget::new(64);
        collect_resources(&mut prog, &mut budget).unwrap();
        assert_eq!(prog.resources.textures_2d.len(), 3);
        assert_eq!(prog.resources.storage_images.len(), 1);

        let by_off = |off: u32| {
            prog.resources
                .textures_2d
                .iter()
                .find(|t| t.cbuf_binding == Some(0) && t.cbuf_byte_offset == off)
                .copied()
                .unwrap()
        };
        assert!(!by_off(0x40).query_only);
        assert!(!by_off(0x98).query_only);
        assert!(by_off(0xe8).query_only);
    }

    #[test]
    fn trace_cbuf_origin_iterative_handles_deep_chain_and_cyclic_phi() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let cbuf = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 3,
                byte_offset: 24,
            },
        );
        let mut cur = cbuf;
        for _ in 0..400 {
            let f = prog.emit(blk, Some(IrType::F32), Inst::BitcastU32ToF32(cur));
            cur = prog.emit(blk, Some(IrType::U32), Inst::BitcastF32ToU32(f));
        }
        let mut budget = IrPassBudget::new(1000);
        let mut memo = MemoCache::default();
        let found = trace_cbuf_origin(&prog, cur, &mut budget, &mut memo).unwrap();
        assert_eq!(
            found,
            Some(CbufBinding {
                binding: 3,
                descriptor_binding: cbuf_descriptor_binding(ShaderStage::Fragment, 3),
                max_byte_offset: 24,
            })
        );
        // Second lookup is O(1) from memo (0 additional visits).
        let before = budget.visited();
        assert_eq!(
            trace_cbuf_origin(&prog, cur, &mut budget, &mut memo).unwrap(),
            found
        );
        assert_eq!(budget.visited(), before);

        // Self-referential Phi terminates without infinite loop.
        let mut cyc = IrProgram::new(ShaderStage::Fragment);
        let b0 = cyc.new_block();
        let phi_id = ValueId(0);
        let _ = cyc.emit(
            b0,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: vec![(b0, phi_id)],
            },
        );
        let mut b_cyc = IrPassBudget::new(16);
        let mut m_cyc = MemoCache::default();
        assert_eq!(
            trace_cbuf_origin(&cyc, phi_id, &mut b_cyc, &mut m_cyc).unwrap(),
            None
        );

        // Two-node mutually recursive Phi cycle terminates in O(1) per edge via `in_stack`.
        let mut cyc2 = IrProgram::new(ShaderStage::Fragment);
        let c0 = cyc2.new_block();
        let p0 = ValueId(0);
        let p1 = ValueId(1);
        let _ = cyc2.emit(
            c0,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: vec![(c0, p1)],
            },
        );
        let _ = cyc2.emit(
            c0,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: vec![(c0, p0)],
            },
        );
        let mut b_cyc2 = IrPassBudget::new(16);
        let mut m_cyc2 = MemoCache::default();
        assert_eq!(
            trace_cbuf_origin(&cyc2, p0, &mut b_cyc2, &mut m_cyc2).unwrap(),
            None
        );
    }

    #[test]
    fn trace_unique_cbuf_origin_enforces_strict_all_arm_agreement() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let blk = prog.new_block();
        let cond = prog.emit(blk, Some(IrType::U1), Inst::ConstBool(true));
        let zero = prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let cb0_10 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0x10,
            },
        );
        let cb0_10_dup = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0x10,
            },
        );
        let cb0_20 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 0,
                byte_offset: 0x20,
            },
        );
        let cb2_10 = prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 2,
                byte_offset: 0x10,
            },
        );
        let mk_sel = |p: &mut IrProgram, b, t, f| {
            p.emit(
                b,
                Some(IrType::U32),
                Inst::Select {
                    cond,
                    if_true: t,
                    if_false: f,
                    ty: IrType::U32,
                },
            )
        };
        let sel_same = mk_sel(&mut prog, blk, cb0_10, cb0_10_dup);
        let sel_diff_off = mk_sel(&mut prog, blk, cb0_10, cb0_20);
        let sel_diff_bank = mk_sel(&mut prog, blk, cb0_10, cb2_10);
        let sel_mixed = mk_sel(&mut prog, blk, cb0_10, zero);
        // Nested Select diamond where both arms resolve to same cbuf -> succeeds via memo cache.
        let bc_f = prog.emit(blk, Some(IrType::F32), Inst::BitcastU32ToF32(sel_same));
        let bc_u = prog.emit(blk, Some(IrType::U32), Inst::BitcastF32ToU32(bc_f));
        let sel_diamond = mk_sel(&mut prog, blk, bc_u, bc_u);
        // Phi with divergent branches -> None; empty Phi -> None.
        let blk2 = prog.new_block();
        let phi_div = prog.emit(
            blk2,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: vec![(blk, cb0_10), (blk2, cb2_10)],
            },
        );
        let phi_empty = prog.emit(
            blk2,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: Vec::new(),
            },
        );
        let sel_nested_empty = mk_sel(&mut prog, blk2, cb0_10, phi_empty);

        let expected = Some(CbufBinding {
            binding: 0,
            descriptor_binding: cbuf_descriptor_binding(ShaderStage::Fragment, 0),
            max_byte_offset: 0x10,
        });
        let mut budget = IrPassBudget::new(128);
        let mut memo = MemoCache::default();
        assert_eq!(
            trace_unique_cbuf_origin(&prog, sel_same, &mut budget, &mut memo).unwrap(),
            expected
        );
        let visits_before = budget.visited();
        assert_eq!(
            trace_unique_cbuf_origin(&prog, sel_same, &mut budget, &mut memo).unwrap(),
            expected
        );
        assert_eq!(budget.visited(), visits_before);
        assert_eq!(
            trace_unique_cbuf_origin(&prog, sel_diamond, &mut budget, &mut memo).unwrap(),
            expected
        );
        assert_eq!(
            trace_unique_cbuf_origin(&prog, sel_diff_off, &mut budget, &mut memo).unwrap(),
            None
        );
        assert_eq!(
            trace_unique_cbuf_origin(&prog, sel_diff_bank, &mut budget, &mut memo).unwrap(),
            None
        );
        assert_eq!(
            trace_unique_cbuf_origin(&prog, sel_mixed, &mut budget, &mut memo).unwrap(),
            None
        );
        assert_eq!(
            trace_unique_cbuf_origin(&prog, phi_div, &mut budget, &mut memo).unwrap(),
            None
        );
        assert_eq!(
            trace_unique_cbuf_origin(&prog, phi_empty, &mut budget, &mut memo).unwrap(),
            None
        );
        assert_eq!(
            trace_unique_cbuf_origin(&prog, sel_nested_empty, &mut budget, &mut memo).unwrap(),
            None
        );
    }

    #[test]
    fn trace_unique_cbuf_origin_rejects_cyclic_phi() {
        // Cyclic Phi fails closed -> None.
        let mut cyc = IrProgram::new(ShaderStage::Fragment);
        let c0 = cyc.new_block();
        let p0 = ValueId(0);
        let _ = cyc.emit(
            c0,
            Some(IrType::U32),
            Inst::Phi {
                ty: IrType::U32,
                incoming: vec![(c0, p0)],
            },
        );
        let mut b_cyc = IrPassBudget::new(16);
        let mut m_cyc = MemoCache::default();
        assert_eq!(
            trace_unique_cbuf_origin(&cyc, p0, &mut b_cyc, &mut m_cyc).unwrap(),
            None
        );
    }

    #[test]
    fn collect_resources_local_and_shared_mem_caps_and_declared_overflow() {
        // 1. Declared local_mem_words smaller than 256 is respected when static accesses fit;
        //    and unused local_mem_words is cleared to 0.
        let mut p_unused = IrProgram::new(ShaderStage::Fragment);
        p_unused.resources.local_mem_words = 64;
        let b0 = p_unused.new_block();
        p_unused.emit(b0, None, Inst::Return);
        let mut budget = IrPassBudget::new(1024);
        collect_resources(&mut p_unused, &mut budget).unwrap();
        assert_eq!(p_unused.resources.local_mem_words, 0);

        let mut p_loc_exact = IrProgram::new(ShaderStage::Fragment);
        p_loc_exact.resources.local_mem_words = 64;
        let bl = p_loc_exact.new_block();
        let w10 = p_loc_exact.emit(bl, Some(IrType::U32), Inst::ConstU32(10));
        p_loc_exact.emit(
            bl,
            Some(IrType::U32),
            Inst::LoadLocalMemU32 { word_index: w10 },
        );
        p_loc_exact.emit(bl, None, Inst::Return);
        collect_resources(&mut p_loc_exact, &mut budget).unwrap();
        assert_eq!(p_loc_exact.resources.local_mem_words, 64);

        let mut p_loc_default = IrProgram::new(ShaderStage::Fragment);
        let bld = p_loc_default.new_block();
        let w0 = p_loc_default.emit(bld, Some(IrType::U32), Inst::ConstU32(0));
        p_loc_default.emit(
            bld,
            Some(IrType::U32),
            Inst::LoadLocalMemU32 { word_index: w0 },
        );
        p_loc_default.emit(bld, None, Inst::Return);
        collect_resources(&mut p_loc_default, &mut budget).unwrap();
        assert_eq!(p_loc_default.resources.local_mem_words, 256);

        let mut p_sh_default = IrProgram::new(ShaderStage::Compute);
        let bsd = p_sh_default.new_block();
        let ws0 = p_sh_default.emit(bsd, Some(IrType::U32), Inst::ConstU32(0));
        p_sh_default.emit(
            bsd,
            Some(IrType::U32),
            Inst::LoadSharedU32 { word_index: ws0 },
        );
        p_sh_default.emit(bsd, None, Inst::Return);
        collect_resources(&mut p_sh_default, &mut budget).unwrap();
        assert_eq!(p_sh_default.resources.shared_mem_words, 256);

        let mut p_loc_cap = IrProgram::new(ShaderStage::Fragment);
        let blc = p_loc_cap.new_block();
        let max_l = p_loc_cap.emit(
            blc,
            Some(IrType::U32),
            Inst::ConstU32(MAX_LOCAL_MEM_WORDS - 1),
        );
        p_loc_cap.emit(
            blc,
            Some(IrType::U32),
            Inst::LoadLocalMemU32 { word_index: max_l },
        );
        p_loc_cap.emit(blc, None, Inst::Return);
        collect_resources(&mut p_loc_cap, &mut budget).unwrap();
        assert_eq!(p_loc_cap.resources.local_mem_words, MAX_LOCAL_MEM_WORDS);

        // 2. Explicit shared_mem_words respects declared size and fails closed on overflow.
        let mut p_sh_exact = IrProgram::new(ShaderStage::Compute);
        p_sh_exact.resources.shared_mem_words = 64;
        let bs = p_sh_exact.new_block();
        let w8 = p_sh_exact.emit(bs, Some(IrType::U32), Inst::ConstU32(8));
        p_sh_exact.emit(
            bs,
            Some(IrType::U32),
            Inst::LoadSharedU32 { word_index: w8 },
        );
        p_sh_exact.emit(bs, None, Inst::Return);
        collect_resources(&mut p_sh_exact, &mut budget).unwrap();
        assert_eq!(p_sh_exact.resources.shared_mem_words, 64);

        let mut p_sh_cap = IrProgram::new(ShaderStage::Compute);
        let bsc = p_sh_cap.new_block();
        let max_s = p_sh_cap.emit(
            bsc,
            Some(IrType::U32),
            Inst::ConstU32(MAX_SHARED_MEM_WORDS - 1),
        );
        p_sh_cap.emit(
            bsc,
            Some(IrType::U32),
            Inst::LoadSharedU32 { word_index: max_s },
        );
        p_sh_cap.emit(bsc, None, Inst::Return);
        collect_resources(&mut p_sh_cap, &mut budget).unwrap();
        assert_eq!(p_sh_cap.resources.shared_mem_words, MAX_SHARED_MEM_WORDS);

        let mut p_sh_oob = IrProgram::new(ShaderStage::Compute);
        p_sh_oob.resources.shared_mem_words = 32;
        let b1 = p_sh_oob.new_block();
        let idx = p_sh_oob.emit(b1, Some(IrType::U32), Inst::ConstU32(32));
        p_sh_oob.emit(
            b1,
            Some(IrType::U32),
            Inst::LoadSharedU32 { word_index: idx },
        );
        p_sh_oob.emit(b1, None, Inst::Return);
        assert!(matches!(
            collect_resources(&mut p_sh_oob, &mut budget),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("shared_mem_words")
        ));

        // 3. Static local / shared offset exceeding MAX_*_MEM_WORDS fails closed.
        let mut p_loc_max = IrProgram::new(ShaderStage::Fragment);
        let b2 = p_loc_max.new_block();
        let big_loc = p_loc_max.emit(b2, Some(IrType::U32), Inst::ConstU32(MAX_LOCAL_MEM_WORDS));
        p_loc_max.emit(
            b2,
            Some(IrType::U32),
            Inst::LoadLocalMemU32 {
                word_index: big_loc,
            },
        );
        p_loc_max.emit(b2, None, Inst::Return);
        assert!(matches!(
            collect_resources(&mut p_loc_max, &mut budget),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("MAX_LOCAL_MEM_WORDS")
        ));

        let mut p_sh_max = IrProgram::new(ShaderStage::Compute);
        let b3 = p_sh_max.new_block();
        let a = p_sh_max.emit(
            b3,
            Some(IrType::U32),
            Inst::ConstU32(MAX_SHARED_MEM_WORDS - 1),
        );
        let one = p_sh_max.emit(b3, Some(IrType::U32), Inst::ConstU32(1));
        let sum = p_sh_max.emit(b3, Some(IrType::U32), Inst::IAdd(a, one));
        p_sh_max.emit(
            b3,
            Some(IrType::U32),
            Inst::LoadSharedU32 { word_index: sum },
        );
        p_sh_max.emit(b3, None, Inst::Return);
        assert!(matches!(
            collect_resources(&mut p_sh_max, &mut budget),
            Err(ShaderError::UnsupportedFeature { detail, .. }) if detail.contains("MAX_SHARED_MEM_WORDS")
        ));
    }

    #[test]
    fn w22b_b2_ssbo_min_range_negative_subword_and_standalone_in_bounds() {
        let mut budget = IrPassBudget::new(1024);

        // 1. Negative static offset (-4 = 0xFFFF_FFFC) must yield min_byte_range == 4, not u32::MAX.
        let mut p_neg = IrProgram::new(ShaderStage::Fragment);
        let b0 = p_neg.new_block();
        let neg4 = p_neg.emit(
            b0,
            Some(IrType::U32),
            Inst::ConstU32((-4i32).cast_unsigned()),
        );
        p_neg.emit(
            b0,
            Some(IrType::U32),
            Inst::LoadGlobalU32 {
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                byte_offset: neg4,
                access_bytes: 4,
            },
        );
        p_neg.emit(b0, None, Inst::Return);
        collect_resources(&mut p_neg, &mut budget).unwrap();
        assert_eq!(p_neg.resources.ssbos.len(), 1);
        assert_eq!(p_neg.resources.ssbos[0].min_byte_range, 4);

        // 2. Sub-word LDG.U8 [R6+3] and LDG.U16 [R6+2] fit in 4 B; [R6+4]/[R6+3] need 8 B.
        for (off, access_bytes, expected_min) in [
            (0u32, 1u8, 4u32),
            (3, 1, 4),
            (4, 1, 8),
            (2, 2, 4),
            (3, 2, 8),
        ] {
            let mut p = IrProgram::new(ShaderStage::Fragment);
            let blk = p.new_block();
            let off_id = p.emit(blk, Some(IrType::U32), Inst::ConstU32(off));
            p.emit(
                blk,
                Some(IrType::U32),
                Inst::LoadGlobalU32 {
                    cbuf_binding: 0,
                    cbuf_byte_offset: 0,
                    byte_offset: off_id,
                    access_bytes,
                },
            );
            p.emit(blk, None, Inst::Return);
            collect_resources(&mut p, &mut budget).unwrap();
            assert_eq!(
                p.resources.ssbos[0].min_byte_range, expected_min,
                "off={off} access_bytes={access_bytes}"
            );
        }

        // 3. Standalone Inst::SsboInBounds registers SSBO (read-only) and reserves cbuf_byte_offset + 4.
        let mut p_ib = IrProgram::new(ShaderStage::Fragment);
        let blk = p_ib.new_block();
        let off4 = p_ib.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        p_ib.emit(
            blk,
            Some(IrType::U1),
            Inst::SsboInBounds {
                cbuf_binding: 0,
                cbuf_byte_offset: 0x0C,
                byte_offset: off4,
                width_bytes: 8,
            },
        );
        p_ib.emit(blk, None, Inst::Return);
        collect_resources(&mut p_ib, &mut budget).unwrap();
        assert_eq!(p_ib.resources.ssbos.len(), 1);
        assert!(!p_ib.resources.ssbos[0].writable);
        assert_eq!(p_ib.resources.ssbos[0].min_byte_range, 12);
        assert!(p_ib.resources.cbufs[0].max_byte_offset >= 16);

        // 4. Conflicting texture targets on the same handle fail closed.
        let mut p_conflict = IrProgram::new(ShaderStage::Fragment);
        let blk = p_conflict.new_block();
        let zero = p_conflict.emit(blk, Some(IrType::F32), Inst::ConstF32(0));
        p_conflict.emit(
            blk,
            Some(IrType::Vec4F32),
            Inst::SampleTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: crate::ir::TexTarget::Color2D,
                coords: [Some(zero), Some(zero), None, None],
                lod: crate::ir::TexLodMode::Implicit,
                dref: None,
                offset: [None; 3],
            },
        );
        p_conflict.emit(
            blk,
            Some(IrType::Vec4F32),
            Inst::SampleTex {
                cbuf_binding: None,
                cbuf_byte_offset: 0,
                heap_handle: None,
                target: crate::ir::TexTarget::Color3D,
                coords: [Some(zero), Some(zero), Some(zero), None],
                lod: crate::ir::TexLodMode::Implicit,
                dref: None,
                offset: [None; 3],
            },
        );
        p_conflict.emit(blk, None, Inst::Return);
        assert!(matches!(
            collect_resources(&mut p_conflict, &mut budget),
            Err(ShaderError::UnsupportedFeature {
                detail: "conflicting texture target types on same handle",
                ..
            })
        ));
    }
}
