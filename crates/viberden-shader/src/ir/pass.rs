//! Bounded, memoized IR pass helpers and translation watchdog (`docs/architecture.md` §8.3).

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::contract::{
    BindingClass, ShaderCacheKey, ShaderError, array_element_binding, cbuf_descriptor_binding,
    resolve_descriptor_binding,
};
use crate::ir::array_reach::array_lens;
use crate::ir::{
    AttrId, BlockId, CbufBinding, DYNAMIC_CBUF_MAX_BYTE_OFFSET, Inst, IrProgram, LocalId,
    PointerArray, PointerTable, SsboBinding, SsboWriteExtent, StorageImageBinding,
    StorageImageView, SysVal, TexLodMode, TexTarget, Texture2dBinding, ValueId, split_table_entry,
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

pub(crate) fn static_word_index(program: &IrProgram, val: ValueId) -> Option<u32> {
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
    read_first_layer_of_arrays(program, budget)?;
    let mut tex_keys: TexKeyMap = BTreeMap::new();
    let mut heap_bindings = 0u8;
    // (cbuf_binding, cbuf_byte_offset) -> (writable, min_byte_range)
    let mut ssbo_map: BTreeMap<(u32, u32), (bool, u32)> = BTreeMap::new();
    let mut storage_image_map = StorageImageMap::new();
    let mut uses_local_mem = false;
    let mut max_local_word = 0u32;
    let mut uses_shared_mem = false;
    let mut max_shared_word = 0u32;
    let mut inputs: BTreeSet<AttrId> = BTreeSet::new();
    let mut outputs: BTreeSet<AttrId> = BTreeSet::new();
    let mut sys_vals: BTreeSet<SysVal> = BTreeSet::new();
    let mut uses_discard = false;
    let mut emits_vertices = false;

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
                Inst::EmitVertex => {
                    emits_vertices = true;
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
                    let is_read = !matches!(node.inst, Inst::ImageWrite { .. });
                    let is_write = !matches!(node.inst, Inst::ImageRead { .. });
                    let view = StorageImageView {
                        handle,
                        dim,
                        format,
                    };
                    let (reads, writes) = storage_image_map.entry(view).or_default();
                    *reads |= is_read;
                    *writes |= is_write;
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
    program.resources.emits_vertices = emits_vertices;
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

/// Whether a program reads and writes each of its images.
type StorageImageMap = BTreeMap<StorageImageView, (bool, bool)>;

#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal helper splitting resource finalization from IR walk"
)]
fn finalize_collected_resources(
    program: &mut IrProgram,
    cbuf_max: BTreeMap<u32, u32>,
    dynamic_cbuf_mask: u32,
    tex_keys: TexKeyMap,
    ssbo_map: BTreeMap<(u32, u32), (bool, u32)>,
    storage_image_map: StorageImageMap,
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
    let write_extents = if ssbo_map.values().any(|&(writable, _)| writable) {
        prove_ssbo_write_extents(program, &ssbo_map)
    } else {
        BTreeMap::new()
    };
    let is_array = |&(_, location): &(u32, u32)| PointerArray::unpack(location).is_some();
    let array_lens = if ssbo_map.keys().any(is_array) {
        array_lens(program)
    } else {
        BTreeMap::new()
    };
    let mut ssbos = Vec::with_capacity(ssbo_map.len());
    let mut uses_ssbo_writes = false;
    let mut arrays: Vec<SsboArray> = Vec::new();
    let mut slot = 0u32;
    for ((cbuf_binding, location), (writable, min_byte_range)) in ssbo_map {
        uses_ssbo_writes |= writable;
        if let Some(array) = PointerArray::unpack(location) {
            SsboArray::add(
                &mut arrays,
                SsboArray {
                    cbuf_binding,
                    array,
                    len: (array_lens.get(&(cbuf_binding, location)).copied())
                        .unwrap_or(PointerArray::MAX_LEN),
                    writable,
                    min_byte_range,
                },
            );
            continue;
        }
        let min_byte_range = match program.table_reach.get(&(cbuf_binding, location)) {
            Some(reach) => reach.unwrap_or(0),
            None => min_byte_range,
        };
        let write_extent = if writable {
            write_extents
                .get(&(cbuf_binding, location))
                .copied()
                .unwrap_or_default()
        } else {
            SsboWriteExtent::default()
        };
        ssbos.push(SsboBinding {
            binding: resolve_descriptor_binding(program.stage, BindingClass::Ssbo, slot)?,
            cbuf_binding,
            cbuf_byte_offset: location,
            writable,
            min_byte_range,
            write_extent,
            array: None,
            size_follows: false,
        });
        slot = slot.saturating_add(1);
    }
    for array in arrays {
        let binding = resolve_descriptor_binding(program.stage, BindingClass::Ssbo, slot)?;
        for (element, location) in (0..).zip(array.array.locations(array.len)) {
            ssbos.push(SsboBinding {
                binding: array_element_binding(binding, element),
                cbuf_binding: array.cbuf_binding,
                cbuf_byte_offset: location,
                writable: array.writable,
                min_byte_range: array.min_byte_range,
                write_extent: SsboWriteExtent::default(),
                array: Some(array.array),
                size_follows: false,
            });
            // Each element takes one of the descriptors a stage can have.
            slot = slot.saturating_add(1);
        }
    }
    if slot > BindingClass::Ssbo.max_per_stage() {
        return Err(ShaderError::ResourceBindingError {
            reason: "logical descriptor index exceeds per-stage class cap",
        });
    }
    program.resources.ssbos = ssbos;
    program.resources.uses_ssbo_writes = uses_ssbo_writes;
    let mut storage_images = Vec::with_capacity(storage_image_map.len());
    let mut uses_storage_image_writes = false;
    for (idx, (view, (readable, writable))) in storage_image_map.into_iter().enumerate() {
        let slot = u32::try_from(idx).unwrap_or(u32::MAX);
        let binding = resolve_descriptor_binding(program.stage, BindingClass::StorageImage, slot)?;
        if writable {
            uses_storage_image_writes = true;
        }
        storage_images.push(StorageImageBinding {
            binding,
            handle: view.handle,
            dim: view.dim,
            format: view.format,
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

/// The handle that a texture read names in a constant buffer, and what it takes the texture for.
fn bound_texture(inst: &Inst) -> Option<((Option<u32>, u32), TexTarget)> {
    match *inst {
        Inst::SampleTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            ..
        }
        | Inst::FetchTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            ..
        }
        | Inst::SampleTex2dGrad {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            ..
        } => Some(((cbuf_binding, cbuf_byte_offset), TexTarget::Color2D)),
        Inst::SampleTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            target,
            ..
        }
        | Inst::FetchTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            target,
            ..
        }
        | Inst::GatherTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            target,
            ..
        }
        | Inst::GatherTexPtp {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            target,
            ..
        }
        | Inst::QueryTexLod {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            target,
            ..
        }
        | Inst::SampleTexGrad {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle: None,
            target,
            ..
        } => Some(((cbuf_binding, cbuf_byte_offset), target)),
        _ => None,
    }
}

/// `inst`, a read of one image, as a read of the first layer of an array of them.
fn read_of_first_layer(inst: &Inst) -> Inst {
    let mut read = match *inst {
        Inst::SampleTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle,
            coord_u,
            coord_v,
        } => Inst::SampleTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle,
            target: TexTarget::Color2D,
            coords: [Some(coord_u), Some(coord_v), None, None],
            lod: TexLodMode::Implicit,
            dref: None,
            offset: [None; 3],
        },
        Inst::FetchTex2d {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle,
            coord_x,
            coord_y,
            lod,
        } => Inst::FetchTex {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle,
            target: TexTarget::Color2D,
            coords: [Some(coord_x), Some(coord_y), None, None],
            lod,
            sample_index: None,
            offset: [None; 3],
        },
        Inst::SampleTex2dGrad {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle,
            coord_u,
            coord_v,
            ddx_x,
            ddx_y,
            ddy_x,
            ddy_y,
        } => Inst::SampleTexGrad {
            cbuf_binding,
            cbuf_byte_offset,
            heap_handle,
            target: TexTarget::Color2D,
            coords: [Some(coord_u), Some(coord_v), None, None],
            ddx: [Some(ddx_x), Some(ddx_y), None],
            ddy: [Some(ddy_x), Some(ddy_y), None],
            offset: [None; 3],
        },
        _ => inst.clone(),
    };
    if let Inst::SampleTex { target, .. }
    | Inst::FetchTex { target, .. }
    | Inst::GatherTex { target, .. }
    | Inst::GatherTexPtp { target, .. }
    | Inst::QueryTexLod { target, .. }
    | Inst::SampleTexGrad { target, .. } = &mut read
        && let Some(array) = target.in_array()
    {
        *target = array;
    }
    read
}

/// A program may read one handle both as an image and as an array of them. The hardware goes by the
/// texture that is there and takes its first layer where the program names none, and so does one
/// view of the array for both.
fn read_first_layer_of_arrays(
    program: &mut IrProgram,
    budget: &mut IrPassBudget,
) -> Result<(), ShaderError> {
    let mut targets: BTreeMap<(Option<u32>, u32), BTreeSet<TexTarget>> = BTreeMap::new();
    for node in program.blocks.iter().flat_map(|block| &block.insts) {
        budget.visit("collect_resources")?;
        if let Some((key, target)) = bound_texture(&node.inst) {
            targets.entry(key).or_default().insert(target);
        }
    }
    targets.retain(|_, of| {
        of.iter()
            .any(|one| one.in_array().is_some_and(|array| of.contains(&array)))
    });
    if targets.is_empty() {
        return Ok(());
    }
    for block in &mut program.blocks {
        for node in &mut block.insts {
            budget.visit("collect_resources")?;
            let Some((key, target)) = bound_texture(&node.inst) else {
                continue;
            };
            if let Some(array) = target.in_array()
                && targets.get(&key).is_some_and(|of| of.contains(&array))
            {
                node.inst = read_of_first_layer(&node.inst);
            }
        }
    }
    Ok(())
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
        } => (
            (cbuf_binding, cbuf_byte_offset),
            Some(TexTarget::Color2D),
            false,
        ),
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

/// Pointer arrays of the program that become one array of descriptors.
#[derive(Debug, Clone, Copy)]
struct SsboArray {
    cbuf_binding: u32,
    array: PointerArray,
    len: u32,
    writable: bool,
    min_byte_range: u32,
}

impl SsboArray {
    /// Adds `new` to the one of `arrays` it shares elements with, or as another one.
    ///
    /// A constant buffer often holds several arrays one after the other. Those of a run-time index
    /// have no known length, so each would bind the elements of the next ones again. `new` must not
    /// start before an earlier array of the same kind.
    fn add(arrays: &mut Vec<Self>, new: Self) {
        for old in arrays.iter_mut() {
            if old.cbuf_binding == new.cbuf_binding
                && let Some(index) = old.array.index_of(new.array)
                && index <= old.len
            {
                old.len = old.len.max(index.saturating_add(new.len));
                old.writable |= new.writable;
                old.min_byte_range = old.min_byte_range.max(new.min_byte_range);
                return;
            }
        }
        arrays.push(new);
    }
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
    if let Some((table, _)) = PointerTable::unpack(key.1) {
        // The size of the table is behind its address.
        *cbuf_entry = (*cbuf_entry).max(table.holder.saturating_add(12));
    } else if PointerArray::unpack(key.1).is_none() {
        // The constant buffer may end before the last element an index could reach.
        *cbuf_entry = (*cbuf_entry).max(split_table_entry(key.1).0.saturating_add(4));
    }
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

/// Affine + non-negative upper-bound term for proving exact SSBO write extents (`[0..end)`).
///
/// When `exact && max_extra == 0`, the value equals
/// `(pointer * base_lo + exact_const + sum(local[i]*tid[i]) + sum(group[i]*gid[i])) mod 2^32`.
/// Otherwise, `exact_const.cast_signed() >= 0` and the non-pointer part lies in
/// `[exact_const, exact_const + max_extra + sum(local[i]*tid[i]) + sum(group[i]*gid[i])]`.
#[derive(Debug, Clone, Copy)]
struct WriteExtentTerm {
    pointer: i64,
    exact: bool,
    exact_const: u32,
    max_extra: u64,
    local: [u64; 3],
    group: [u64; 3],
}

impl WriteExtentTerm {
    const fn constant(c: u32) -> Self {
        Self {
            pointer: 0,
            exact: true,
            exact_const: c,
            max_extra: 0,
            local: [0; 3],
            group: [0; 3],
        }
    }

    const fn bounded_range(max_val: u64) -> Self {
        Self {
            pointer: 0,
            exact: false,
            exact_const: 0,
            max_extra: max_val,
            local: [0; 3],
            group: [0; 3],
        }
    }

    const fn is_exact_affine(&self) -> bool {
        self.exact && self.max_extra == 0
    }

    fn upper_bound_from(self) -> Option<Self> {
        if self.pointer != 0 || !self.is_nonneg_const() {
            return None;
        }
        let max_extra = u64::from(self.exact_const).checked_add(self.max_extra)?;
        if max_extra > u64::from(u32::MAX) {
            return None;
        }
        Some(Self {
            pointer: 0,
            exact: false,
            exact_const: 0,
            max_extra,
            local: self.local,
            group: self.group,
        })
    }

    const fn is_nonneg_const(&self) -> bool {
        self.exact_const.cast_signed() >= 0
    }

    fn add(self, rhs: Self) -> Option<Self> {
        let pointer = self.pointer.checked_add(rhs.pointer)?;
        if pointer.abs() > 2 {
            return None;
        }
        let max_coeff = u64::from(u32::MAX);
        let mut local = [0u64; 3];
        let mut group = [0u64; 3];
        for (dst, (&a, &b)) in local
            .iter_mut()
            .zip(self.local.iter().zip(rhs.local.iter()))
        {
            let l = a.checked_add(b)?;
            if l > max_coeff {
                return None;
            }
            *dst = l;
        }
        for (dst, (&a, &b)) in group
            .iter_mut()
            .zip(self.group.iter().zip(rhs.group.iter()))
        {
            let g = a.checked_add(b)?;
            if g > max_coeff {
                return None;
            }
            *dst = g;
        }
        if self.is_exact_affine() && rhs.is_exact_affine() {
            return Some(Self {
                pointer,
                exact: true,
                exact_const: self.exact_const.wrapping_add(rhs.exact_const),
                max_extra: 0,
                local,
                group,
            });
        }
        if !self.is_nonneg_const() || !rhs.is_nonneg_const() {
            return None;
        }
        let total_const = u64::from(self.exact_const)
            .checked_add(u64::from(rhs.exact_const))?
            .checked_add(self.max_extra)?
            .checked_add(rhs.max_extra)?;
        if total_const > max_coeff {
            return None;
        }
        Some(Self {
            pointer,
            exact: false,
            exact_const: 0,
            max_extra: total_const,
            local,
            group,
        })
    }

    fn sub(self, rhs: Self) -> Option<Self> {
        if rhs.local != [0; 3] || rhs.group != [0; 3] || !rhs.is_exact_affine() {
            return None;
        }
        let pointer = self.pointer.checked_sub(rhs.pointer)?;
        if pointer.abs() > 2 {
            return None;
        }
        if self.is_exact_affine() {
            return Some(Self {
                pointer,
                exact: true,
                exact_const: self.exact_const.wrapping_sub(rhs.exact_const),
                max_extra: 0,
                local: self.local,
                group: self.group,
            });
        }
        if rhs.exact_const == 0 {
            return Some(Self {
                pointer,
                exact: self.exact,
                ..self
            });
        }
        if self.exact_const >= rhs.exact_const {
            return Some(Self {
                pointer,
                exact: false,
                exact_const: self.exact_const.wrapping_sub(rhs.exact_const),
                ..self
            });
        }
        None
    }

    fn mul_const(self, factor: u32) -> Option<Self> {
        if self.pointer != 0 || factor.cast_signed() < 0 {
            return None;
        }
        let f = u64::from(factor);
        let max_coeff = u64::from(u32::MAX);
        let mut local = [0u64; 3];
        let mut group = [0u64; 3];
        for (dst, &a) in local.iter_mut().zip(self.local.iter()) {
            let l = a.checked_mul(f)?;
            if l > max_coeff {
                return None;
            }
            *dst = l;
        }
        for (dst, &a) in group.iter_mut().zip(self.group.iter()) {
            let g = a.checked_mul(f)?;
            if g > max_coeff {
                return None;
            }
            *dst = g;
        }
        if self.is_exact_affine() {
            return Some(Self {
                pointer: 0,
                exact: true,
                exact_const: self.exact_const.wrapping_mul(factor),
                max_extra: 0,
                local,
                group,
            });
        }
        if !self.is_nonneg_const() {
            return None;
        }
        let total = u64::from(self.exact_const)
            .checked_add(self.max_extra)?
            .checked_mul(f)?;
        if total > max_coeff {
            return None;
        }
        Some(Self {
            pointer: 0,
            exact: false,
            exact_const: 0,
            max_extra: total,
            local,
            group,
        })
    }

    fn shr_u_const(self, shift: u32) -> Option<Self> {
        if self.pointer != 0 || shift >= 32 || !self.is_nonneg_const() {
            return None;
        }
        let div_minus_1 = (1u64 << shift).saturating_sub(1);
        let mut local = [0u64; 3];
        let mut group = [0u64; 3];
        for (dst, &a) in local.iter_mut().zip(self.local.iter()) {
            *dst = a.saturating_add(div_minus_1) >> shift;
        }
        for (dst, &a) in group.iter_mut().zip(self.group.iter()) {
            *dst = a.saturating_add(div_minus_1) >> shift;
        }
        let c_sum = u64::from(self.exact_const).checked_add(self.max_extra)?;
        Some(Self {
            pointer: 0,
            exact: false,
            exact_const: 0,
            max_extra: c_sum >> shift,
            local,
            group,
        })
    }

    fn join(self, rhs: Self) -> Option<Self> {
        if self.pointer != rhs.pointer {
            return None;
        }
        if self.is_exact_affine()
            && rhs.is_exact_affine()
            && self.exact_const == rhs.exact_const
            && self.local == rhs.local
            && self.group == rhs.group
        {
            return Some(self);
        }
        if !self.is_nonneg_const() || !rhs.is_nonneg_const() {
            return None;
        }
        let max_coeff = u64::from(u32::MAX);
        let a_const = u64::from(self.exact_const).checked_add(self.max_extra)?;
        let b_const = u64::from(rhs.exact_const).checked_add(rhs.max_extra)?;
        let joined_const = a_const.max(b_const);
        if joined_const > max_coeff {
            return None;
        }
        Some(Self {
            pointer: self.pointer,
            exact: false,
            exact_const: 0,
            max_extra: joined_const,
            local: [
                self.local[0].max(rhs.local[0]),
                self.local[1].max(rhs.local[1]),
                self.local[2].max(rhs.local[2]),
            ],
            group: [
                self.group[0].max(rhs.group[0]),
                self.group[1].max(rhs.group[1]),
                self.group[2].max(rhs.group[2]),
            ],
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReachingDefs {
    Empty,
    Exact(Vec<ValueId>),
    Overflow,
}

impl ReachingDefs {
    const MAX_DEFS: usize = 8;

    fn union_from(&mut self, other: &Self) -> bool {
        match (&mut *self, other) {
            (_, Self::Empty) | (Self::Overflow, _) => false,
            (_, Self::Overflow) => {
                *self = Self::Overflow;
                true
            }
            (Self::Empty, Self::Exact(vals)) => {
                *self = Self::Exact(vals.clone());
                true
            }
            (Self::Exact(dst), Self::Exact(src)) => {
                let mut changed = false;
                for &v in src {
                    if !dst.contains(&v) {
                        if dst.len() >= Self::MAX_DEFS {
                            *self = Self::Overflow;
                            return true;
                        }
                        dst.push(v);
                        changed = true;
                    }
                }
                changed
            }
        }
    }
}

pub(super) struct LocalStoreIndex {
    same_block_store: BTreeMap<ValueId, ValueId>,
    /// Exact CFG-reaching `StoreLocal` values for each cross-block `LoadLocal` instruction.
    reaching_at_load: BTreeMap<ValueId, Vec<ValueId>>,
}

impl LocalStoreIndex {
    const MAX_ITERS: usize = 32;

    /// The values that the load `load` of a local can find there, unless they are not all known.
    pub(super) fn stores_of(&self, load: ValueId) -> Option<&[ValueId]> {
        match self.same_block_store.get(&load) {
            Some(value) => Some(std::slice::from_ref(value)),
            None => self.reaching_at_load.get(&load).map(Vec::as_slice),
        }
    }

    pub(super) fn build(program: &IrProgram) -> Self {
        let n_blocks = program.blocks.len();
        let mut block_idx_by_id: BTreeMap<BlockId, usize> = BTreeMap::new();
        for (idx, block) in program.blocks.iter().enumerate() {
            block_idx_by_id.insert(block.id, idx);
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut add_edge = |from: usize, target: BlockId| {
            if let Some(&to) = block_idx_by_id.get(&target)
                && let Some(p) = preds.get_mut(to)
                && !p.contains(&from)
            {
                p.push(from);
            }
        };
        for (b_idx, block) in program.blocks.iter().enumerate() {
            if let Some(term) = block.insts.last() {
                for next in term.inst.next_blocks() {
                    add_edge(b_idx, next);
                }
            }
        }

        let mut same_block_store = BTreeMap::new();
        let mut cross_block_loads: Vec<(ValueId, usize, LocalId)> = Vec::new();
        let mut needed_locals: BTreeSet<LocalId> = BTreeSet::new();
        let mut block_gen: Vec<BTreeMap<LocalId, ValueId>> = Vec::with_capacity(n_blocks);
        for (b_idx, block) in program.blocks.iter().enumerate() {
            let mut cur: BTreeMap<LocalId, ValueId> = BTreeMap::new();
            for node in &block.insts {
                match node.inst {
                    Inst::StoreLocal { local, value } => {
                        cur.insert(local, value);
                    }
                    Inst::LoadLocal(local) => {
                        if let Some(&val) = cur.get(&local) {
                            same_block_store.insert(node.id, val);
                        } else {
                            cross_block_loads.push((node.id, b_idx, local));
                            needed_locals.insert(local);
                        }
                    }
                    _ => {}
                }
            }
            block_gen.push(cur);
        }

        let mut reaching_at_load = BTreeMap::new();
        if cross_block_loads.is_empty() || n_blocks == 0 {
            return Self {
                same_block_store,
                reaching_at_load,
            };
        }

        // Standard forward reaching-definitions fixed point per needed `LocalId`.
        // Compute reachable blocks from entry block 0 so unreachable dead blocks never pollute
        // `in_defs`.
        let mut reachable = vec![false; n_blocks];
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        for (to, ps) in preds.iter().enumerate() {
            for &from in ps {
                if let Some(s) = succs.get_mut(from) {
                    s.push(to);
                }
            }
        }
        let mut work = vec![0usize];
        if let Some(r0) = reachable.first_mut() {
            *r0 = true;
        }
        while let Some(u) = work.pop() {
            if let Some(us) = succs.get(u) {
                for &v in us {
                    if let Some(rv) = reachable.get_mut(v)
                        && !*rv
                    {
                        *rv = true;
                        work.push(v);
                    }
                }
            }
        }

        let mut in_defs: Vec<ReachingDefs> = vec![ReachingDefs::Empty; n_blocks];
        let mut out_defs: Vec<ReachingDefs> = vec![ReachingDefs::Empty; n_blocks];
        for local in needed_locals {
            for b in 0..n_blocks {
                if let Some(slot) = in_defs.get_mut(b) {
                    *slot = ReachingDefs::Empty;
                }
                if let Some(slot) = out_defs.get_mut(b) {
                    *slot = if reachable.get(b).copied().unwrap_or(false)
                        && let Some(&g) = block_gen.get(b).and_then(|m| m.get(&local))
                    {
                        ReachingDefs::Exact(vec![g])
                    } else {
                        ReachingDefs::Empty
                    };
                }
            }
            let mut converged = false;
            for _ in 0..Self::MAX_ITERS {
                let mut changed = false;
                for b in 0..n_blocks {
                    if !reachable.get(b).copied().unwrap_or(false) {
                        continue;
                    }
                    let mut next_in = ReachingDefs::Empty;
                    if let Some(ps) = preds.get(b) {
                        for &p in ps {
                            if reachable.get(p).copied().unwrap_or(false)
                                && let Some(p_out) = out_defs.get(p)
                            {
                                let _ = next_in.union_from(p_out);
                            }
                        }
                    }
                    if in_defs.get(b).is_some_and(|cur| *cur != next_in) {
                        if let Some(slot) = in_defs.get_mut(b) {
                            *slot = next_in.clone();
                        }
                        changed = true;
                    }
                    if block_gen.get(b).is_none_or(|m| !m.contains_key(&local))
                        && out_defs.get(b).is_some_and(|cur| *cur != next_in)
                    {
                        if let Some(slot) = out_defs.get_mut(b) {
                            *slot = next_in;
                        }
                        changed = true;
                    }
                }
                if !changed {
                    converged = true;
                    break;
                }
            }
            if !converged {
                continue;
            }
            for &(vid, b_idx, load_local) in &cross_block_loads {
                if load_local == local
                    && let Some(ReachingDefs::Exact(defs)) = in_defs.get(b_idx)
                    && !defs.is_empty()
                {
                    reaching_at_load.insert(vid, defs.clone());
                }
            }
        }

        Self {
            same_block_store,
            reaching_at_load,
        }
    }
}

struct WriteExtentEval<'a> {
    program: &'a IrProgram,
    locals: &'a LocalStoreIndex,
    ssbo_cb: u32,
    ssbo_off: u32,
    memo: BTreeMap<ValueId, Option<WriteExtentTerm>>,
    visiting_values: Vec<ValueId>,
    saw_cycle_or_depth: bool,
}

impl WriteExtentEval<'_> {
    const MAX_DEPTH: u32 = 64;
    const MAX_LOCAL_STORES: usize = 8;

    fn eval(&mut self, id: ValueId, depth: u32) -> Option<WriteExtentTerm> {
        if depth > Self::MAX_DEPTH {
            self.saw_cycle_or_depth = true;
            return None;
        }
        if let Some(&cached) = self.memo.get(&id) {
            return cached;
        }
        if self.visiting_values.contains(&id) {
            self.saw_cycle_or_depth = true;
            return None;
        }
        let prev_flag = self.saw_cycle_or_depth;
        self.saw_cycle_or_depth = false;
        self.visiting_values.push(id);
        let res = self.eval_inner(id, depth);
        let _ = self.visiting_values.pop();
        if !self.saw_cycle_or_depth {
            self.memo.insert(id, res);
        }
        self.saw_cycle_or_depth |= prev_flag;
        res
    }

    fn const_u32(&self, id: ValueId) -> Option<u32> {
        match self.program.get_inst(id).map(|n| &n.inst) {
            Some(Inst::ConstU32(c)) => Some(*c),
            _ => None,
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "one arm per instruction the extent analysis folds"
    )]
    fn eval_inner(&mut self, id: ValueId, depth: u32) -> Option<WriteExtentTerm> {
        let inst = &self.program.get_inst(id)?.inst;
        match *inst {
            Inst::ConstU32(c) => Some(WriteExtentTerm::constant(c)),
            Inst::LoadCbuf {
                binding,
                byte_offset,
            } => {
                if binding == self.ssbo_cb && byte_offset == self.ssbo_off {
                    Some(WriteExtentTerm {
                        pointer: 1,
                        exact: true,
                        exact_const: 0,
                        max_extra: 0,
                        local: [0; 3],
                        group: [0; 3],
                    })
                } else {
                    None
                }
            }
            Inst::LoadSysVal(SysVal::LocalInvocationId(axis)) if axis < 3 => {
                let mut t = WriteExtentTerm::constant(0);
                if let Some(slot) = t.local.get_mut(usize::from(axis)) {
                    *slot = 1;
                }
                Some(t)
            }
            Inst::LoadSysVal(SysVal::WorkgroupId(axis)) if axis < 3 => {
                let mut t = WriteExtentTerm::constant(0);
                if let Some(slot) = t.group.get_mut(usize::from(axis)) {
                    *slot = 1;
                }
                Some(t)
            }
            Inst::LoadSysVal(SysVal::SubgroupLocalInvocationId) => {
                // Conservative upper bound across wave32/wave64/wave128 devices.
                Some(WriteExtentTerm::bounded_range(127))
            }
            Inst::IAdd(a, b) => {
                let ta = self.eval(a, depth.saturating_add(1))?;
                let tb = self.eval(b, depth.saturating_add(1))?;
                ta.add(tb)
            }
            Inst::ISub(a, b) => {
                let ta = self.eval(a, depth.saturating_add(1))?;
                let tb = self.eval(b, depth.saturating_add(1))?;
                ta.sub(tb)
            }
            Inst::IMul(a, b) => {
                if let Some(k) = self.const_u32(b) {
                    self.eval(a, depth.saturating_add(1))?.mul_const(k)
                } else if let Some(k) = self.const_u32(a) {
                    self.eval(b, depth.saturating_add(1))?.mul_const(k)
                } else {
                    None
                }
            }
            Inst::Shl(a, shift) => {
                let s = self.const_u32(shift)?;
                if s >= 32 {
                    return None;
                }
                self.eval(a, depth.saturating_add(1))?
                    .mul_const(1u32.wrapping_shl(s))
            }
            Inst::ShrU(a, shift) => {
                let s = self.const_u32(shift)?;
                self.eval(a, depth.saturating_add(1))?.shr_u_const(s)
            }
            Inst::BitAnd(a, b) => {
                let (other, mask) = if let Some(m) = self.const_u32(b) {
                    (a, m)
                } else {
                    let m = self.const_u32(a)?;
                    (b, m)
                };
                if let Some(t) = self.eval(other, depth.saturating_add(1))
                    && t.pointer == 0
                    && t.local == [0; 3]
                    && t.group == [0; 3]
                    && t.is_nonneg_const()
                {
                    let ub = u64::from(t.exact_const)
                        .saturating_add(t.max_extra)
                        .min(u64::from(mask));
                    return Some(WriteExtentTerm::bounded_range(ub));
                }
                Some(WriteExtentTerm::bounded_range(u64::from(mask)))
            }
            Inst::BitFieldExtract {
                count,
                signed: false,
                ..
            } => {
                let bits = self.const_u32(count)?;
                if bits == 0 {
                    Some(WriteExtentTerm::constant(0))
                } else if bits < 32 {
                    Some(WriteExtentTerm::bounded_range(
                        (1u64 << bits).saturating_sub(1),
                    ))
                } else {
                    None
                }
            }
            Inst::BitOr(a, b) => {
                let ta = self.eval(a, depth.saturating_add(1))?;
                let tb = self.eval(b, depth.saturating_add(1))?;
                if ta.pointer != 0
                    || tb.pointer != 0
                    || !ta.is_nonneg_const()
                    || !tb.is_nonneg_const()
                {
                    return None;
                }
                if ta.is_exact_affine()
                    && tb.is_exact_affine()
                    && ta.local == [0; 3]
                    && ta.group == [0; 3]
                    && tb.local == [0; 3]
                    && tb.group == [0; 3]
                {
                    return Some(WriteExtentTerm::constant(ta.exact_const | tb.exact_const));
                }
                ta.add(tb).and_then(WriteExtentTerm::upper_bound_from)
            }
            Inst::UMin(a, b) => {
                let ta = self.eval(a, depth.saturating_add(1));
                let tb = self.eval(b, depth.saturating_add(1));
                let valid = |t: Option<WriteExtentTerm>| {
                    t.filter(|x| x.pointer == 0 && x.is_nonneg_const())
                };
                match (valid(ta), valid(tb)) {
                    (Some(x), Some(y)) => {
                        let x_is_const = x.local == [0; 3] && x.group == [0; 3];
                        let y_is_const = y.local == [0; 3] && y.group == [0; 3];
                        if x_is_const && y_is_const {
                            let xm = u64::from(x.exact_const).saturating_add(x.max_extra);
                            let ym = u64::from(y.exact_const).saturating_add(y.max_extra);
                            Some(WriteExtentTerm::bounded_range(xm.min(ym)))
                        } else if x_is_const {
                            x.upper_bound_from()
                        } else {
                            y.upper_bound_from()
                        }
                    }
                    (Some(x), None) | (None, Some(x)) => x.upper_bound_from(),
                    (None, None) => None,
                }
            }
            Inst::Select {
                if_true, if_false, ..
            } => {
                let t = self.eval(if_true, depth.saturating_add(1))?;
                let f = self.eval(if_false, depth.saturating_add(1))?;
                t.join(f)
            }
            Inst::Phi { ref incoming, .. } => {
                if incoming.is_empty() || incoming.len() > Self::MAX_LOCAL_STORES {
                    return None;
                }
                let mut acc: Option<WriteExtentTerm> = None;
                for &(_, val) in incoming {
                    let t = self.eval(val, depth.saturating_add(1))?;
                    acc = Some(match acc {
                        None => t,
                        Some(prev) => prev.join(t)?,
                    });
                }
                acc
            }
            Inst::LoadLocal(_local) => {
                if let Some(&val) = self.locals.same_block_store.get(&id) {
                    return self.eval(val, depth.saturating_add(1));
                }
                let stores = self.locals.reaching_at_load.get(&id)?;
                if stores.is_empty() || stores.len() > Self::MAX_LOCAL_STORES {
                    return None;
                }
                let mut acc: Option<WriteExtentTerm> = None;
                for &val in stores {
                    let t = self.eval(val, depth.saturating_add(1))?;
                    acc = Some(match acc {
                        None => t,
                        Some(prev) => prev.join(t)?,
                    });
                }
                acc
            }
            _ => None,
        }
    }
}

fn prove_ssbo_write_extents(
    program: &IrProgram,
    ssbo_map: &BTreeMap<(u32, u32), (bool, u32)>,
) -> BTreeMap<(u32, u32), SsboWriteExtent> {
    let locals = LocalStoreIndex::build(program);
    let mut stores_by_ssbo: BTreeMap<(u32, u32), Vec<(ValueId, u32)>> = BTreeMap::new();
    for block in &program.blocks {
        for node in &block.insts {
            match node.inst {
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
                } => {
                    stores_by_ssbo
                        .entry((cbuf_binding, cbuf_byte_offset))
                        .or_default()
                        .push((byte_offset, 4));
                }
                _ => {}
            }
        }
    }
    let mut out = BTreeMap::new();
    for (&(cb, off), &(writable, _)) in ssbo_map {
        if !writable {
            continue;
        }
        let Some(stores) = stores_by_ssbo.get(&(cb, off)) else {
            continue;
        };
        let mut eval = WriteExtentEval {
            program,
            locals: &locals,
            ssbo_cb: cb,
            ssbo_off: off,
            memo: BTreeMap::new(),
            visiting_values: Vec::new(),
            saw_cycle_or_depth: false,
        };
        let mut merged: Option<SsboWriteExtent> = None;
        for &(byte_offset, width_bytes) in stores {
            let Some(term) = eval.eval(byte_offset, 0) else {
                merged = Some(SsboWriteExtent::default());
                break;
            };
            if term.pointer != 0 || !term.is_nonneg_const() {
                merged = Some(SsboWriteExtent::default());
                break;
            }
            let Some(end_u64) = u64::from(term.exact_const)
                .checked_add(term.max_extra)
                .and_then(|v| v.checked_add(u64::from(width_bytes)))
            else {
                merged = Some(SsboWriteExtent::default());
                break;
            };
            let (Ok(const_end), Ok(l0), Ok(l1), Ok(l2), Ok(g0), Ok(g1), Ok(g2)) = (
                u32::try_from(end_u64),
                u32::try_from(term.local[0]),
                u32::try_from(term.local[1]),
                u32::try_from(term.local[2]),
                u32::try_from(term.group[0]),
                u32::try_from(term.group[1]),
                u32::try_from(term.group[2]),
            ) else {
                merged = Some(SsboWriteExtent::default());
                break;
            };
            let ext = SsboWriteExtent {
                bounded: true,
                const_end,
                local_stride: [l0, l1, l2],
                group_stride: [g0, g1, g2],
            };
            merged = Some(match merged {
                None => ext,
                Some(prev) => prev.merge(ext),
            });
            if merged.is_some_and(|m| !m.bounded) {
                break;
            }
        }
        if let Some(ext) = merged
            && ext.bounded
        {
            out.insert((cb, off), ext);
        }
    }
    out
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
    use crate::ir::{StorageImageDim, StorageImageFormat, StorageImageHandle};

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

        // One image: written as it is and then read that way, and read as integers.
        let handle = StorageImageHandle {
            cbuf_binding: Some(0),
            cbuf_byte_offset: 0x120,
        };
        let (dim, coords) = (StorageImageDim::Buffer1D, [zero_u; 3]);
        let write = Inst::ImageWrite {
            handle,
            dim,
            format: StorageImageFormat::Unknown,
            coords,
            data: [zero_u; 4],
        };
        let _ = prog.emit(blk, None, write);
        for format in [StorageImageFormat::Unknown, StorageImageFormat::R32ui] {
            let read = Inst::ImageRead {
                handle,
                dim,
                format,
                coords,
            };
            let _ = prog.emit(blk, Some(IrType::Vec4F32), read);
        }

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
        let images = &prog.resources.storage_images;
        let views: Vec<_> = images
            .iter()
            .map(|i| (i.handle.cbuf_byte_offset, i.format, i.readable, i.writable))
            .collect();
        assert_eq!(
            views,
            [
                (0xe8, StorageImageFormat::Rgba16f, false, true),
                (0x120, StorageImageFormat::Unknown, true, true),
                (0x120, StorageImageFormat::R32ui, true, false),
            ]
        );
        let bindings: BTreeSet<_> = images.iter().map(|i| i.binding).collect();
        assert_eq!(bindings.len(), 3);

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

    #[test]
    fn a_handle_read_as_image_and_as_array_is_the_array_at_its_first_layer() {
        // Ocarina (0400486024DEC000) has two pixel programs that read c[2][0x40] both ways.
        let mut p = IrProgram::new(ShaderStage::Fragment);
        let blk = p.new_block();
        let zero = p.emit(blk, Some(IrType::F32), Inst::ConstF32(0));
        let sample = |offset, target, layer| Inst::SampleTex {
            cbuf_binding: Some(2),
            cbuf_byte_offset: offset,
            heap_handle: None,
            target,
            coords: [Some(zero), Some(zero), layer, None],
            lod: crate::ir::TexLodMode::Implicit,
            dref: None,
            offset: [None; 3],
        };
        for inst in [
            sample(0x40, TexTarget::Color2D, None),
            sample(0x40, TexTarget::ColorArray2D, Some(zero)),
            Inst::SampleTex2d {
                cbuf_binding: Some(2),
                cbuf_byte_offset: 0x40,
                heap_handle: None,
                coord_u: zero,
                coord_v: zero,
            },
            sample(0x44, TexTarget::Color2D, None),
        ] {
            p.emit(blk, Some(IrType::Vec4F32), inst);
        }
        p.emit(blk, None, Inst::Return);
        collect_resources(&mut p, &mut IrPassBudget::new(1024)).unwrap();
        let bound: Vec<_> = (p.resources.textures_2d.iter())
            .map(|t| (t.cbuf_byte_offset, t.target))
            .collect();
        assert_eq!(
            bound,
            [(0x40, TexTarget::ColorArray2D), (0x44, TexTarget::Color2D)]
        );
        let read: Vec<_> = (p.blocks[0].insts.iter())
            .filter_map(|node| match node.inst {
                Inst::SampleTex { target, coords, .. } => Some((target, coords[2])),
                _ => None,
            })
            .collect();
        let first_layer = (TexTarget::ColorArray2D, None);
        assert_eq!(
            read,
            [
                first_layer,
                (TexTarget::ColorArray2D, Some(zero)),
                first_layer,
                (TexTarget::Color2D, None)
            ]
        );
        let caps = crate::DeviceCaps::default();
        let spirv = crate::emit_spirv_with_config(&p, &caps, &crate::TranslateConfig::default());
        crate::validate_spirv_structure(&spirv.unwrap()).unwrap();
    }

    #[test]
    fn write_extent_umin_constant_is_not_exact_for_subtraction() {
        let mut budget = IrPassBudget::new(1024);

        // `0x100 - UMin(unknown, 0xff)` must NOT prove bounded (real write reaches 0x100).
        let mut p_sub = IrProgram::new(ShaderStage::Compute);
        let blk = p_sub.new_block();
        let c100 = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(0x100));
        let cff = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(0xFF));
        let unk = p_sub.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 1,
                byte_offset: 0,
            },
        );
        let m = p_sub.emit(blk, Some(IrType::U32), Inst::UMin(unk, cff));
        let off = p_sub.emit(blk, Some(IrType::U32), Inst::ISub(c100, m));
        let val = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(1));
        p_sub.emit(
            blk,
            None,
            Inst::StoreGlobalU32 {
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                byte_offset: off,
                value: val,
            },
        );
        p_sub.emit(blk, None, Inst::Return);
        collect_resources(&mut p_sub, &mut budget).unwrap();
        assert!(!p_sub.resources.ssbos[0].write_extent.bounded);

        // `UMin(unknown, 0xff)` directly proves `[0, 0x103)`.
        let mut p_dir = IrProgram::new(ShaderStage::Compute);
        let blk = p_dir.new_block();
        let cff = p_dir.emit(blk, Some(IrType::U32), Inst::ConstU32(0xFF));
        let unk = p_dir.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 1,
                byte_offset: 0,
            },
        );
        let off = p_dir.emit(blk, Some(IrType::U32), Inst::UMin(unk, cff));
        let val = p_dir.emit(blk, Some(IrType::U32), Inst::ConstU32(1));
        p_dir.emit(
            blk,
            None,
            Inst::StoreGlobalU32 {
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                byte_offset: off,
                value: val,
            },
        );
        p_dir.emit(blk, None, Inst::Return);
        collect_resources(&mut p_dir, &mut budget).unwrap();
        let ext = p_dir.resources.ssbos[0].write_extent;
        assert!(ext.bounded);
        assert_eq!(ext.const_end, 0x103);
        assert_eq!(ext.local_stride, [0; 3]);
        assert_eq!(ext.group_stride, [0; 3]);
    }

    #[test]
    fn write_extent_umin_strided_is_not_exact_for_subtraction() {
        let mut budget = IrPassBudget::new(1024);

        // `0x100 - UMin(tid.x * 4, unknown)` must NOT prove bounded.
        let mut p_sub = IrProgram::new(ShaderStage::Compute);
        let blk = p_sub.new_block();
        let c100 = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(0x100));
        let c4 = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        let tidx = p_sub.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::LocalInvocationId(0)),
        );
        let strided = p_sub.emit(blk, Some(IrType::U32), Inst::IMul(tidx, c4));
        let unk = p_sub.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 1,
                byte_offset: 0,
            },
        );
        let m = p_sub.emit(blk, Some(IrType::U32), Inst::UMin(strided, unk));
        let off = p_sub.emit(blk, Some(IrType::U32), Inst::ISub(c100, m));
        let val = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(1));
        p_sub.emit(
            blk,
            None,
            Inst::StoreGlobalU32 {
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                byte_offset: off,
                value: val,
            },
        );
        p_sub.emit(blk, None, Inst::Return);
        collect_resources(&mut p_sub, &mut budget).unwrap();
        assert!(!p_sub.resources.ssbos[0].write_extent.bounded);

        // `UMin(tid.x * 4, unknown)` directly proves bounded with `local_stride = [4, 0, 0]`.
        let mut p_dir = IrProgram::new(ShaderStage::Compute);
        let blk = p_dir.new_block();
        let c4 = p_dir.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        let tidx = p_dir.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::LocalInvocationId(0)),
        );
        let strided = p_dir.emit(blk, Some(IrType::U32), Inst::IMul(tidx, c4));
        let unk = p_dir.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadCbuf {
                binding: 1,
                byte_offset: 0,
            },
        );
        let off = p_dir.emit(blk, Some(IrType::U32), Inst::UMin(strided, unk));
        let val = p_dir.emit(blk, Some(IrType::U32), Inst::ConstU32(1));
        p_dir.emit(
            blk,
            None,
            Inst::StoreGlobalU32 {
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                byte_offset: off,
                value: val,
            },
        );
        p_dir.emit(blk, None, Inst::Return);
        collect_resources(&mut p_dir, &mut budget).unwrap();
        let ext = p_dir.resources.ssbos[0].write_extent;
        assert!(ext.bounded);
        assert_eq!(ext.const_end, 4);
        assert_eq!(ext.local_stride, [4, 0, 0]);
        assert_eq!(ext.group_stride, [0; 3]);
    }

    #[test]
    fn write_extent_bitor_non_const_is_not_exact_for_subtraction() {
        let mut budget = IrPassBudget::new(1024);

        // `0x100 - BitOr(tid.x, 4)` must NOT prove bounded (or is not addition).
        let mut p_sub = IrProgram::new(ShaderStage::Compute);
        let blk = p_sub.new_block();
        let c100 = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(0x100));
        let c4 = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        let tidx = p_sub.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadSysVal(SysVal::LocalInvocationId(0)),
        );
        let o = p_sub.emit(blk, Some(IrType::U32), Inst::BitOr(tidx, c4));
        let off = p_sub.emit(blk, Some(IrType::U32), Inst::ISub(c100, o));
        let val = p_sub.emit(blk, Some(IrType::U32), Inst::ConstU32(1));
        p_sub.emit(
            blk,
            None,
            Inst::StoreGlobalU32 {
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                byte_offset: off,
                value: val,
            },
        );
        p_sub.emit(blk, None, Inst::Return);
        collect_resources(&mut p_sub, &mut budget).unwrap();
        assert!(!p_sub.resources.ssbos[0].write_extent.bounded);

        // `BitOr(Const(0x10), Const(0x4))` is exact `0x14`, so store end is `0x18`.
        let mut p_const = IrProgram::new(ShaderStage::Compute);
        let blk = p_const.new_block();
        let c10 = p_const.emit(blk, Some(IrType::U32), Inst::ConstU32(0x10));
        let c4 = p_const.emit(blk, Some(IrType::U32), Inst::ConstU32(0x4));
        let off = p_const.emit(blk, Some(IrType::U32), Inst::BitOr(c10, c4));
        let val = p_const.emit(blk, Some(IrType::U32), Inst::ConstU32(1));
        p_const.emit(
            blk,
            None,
            Inst::StoreGlobalU32 {
                cbuf_binding: 0,
                cbuf_byte_offset: 0,
                byte_offset: off,
                value: val,
            },
        );
        p_const.emit(blk, None, Inst::Return);
        collect_resources(&mut p_const, &mut budget).unwrap();
        let ext = p_const.resources.ssbos[0].write_extent;
        assert!(ext.bounded);
        assert_eq!(ext.const_end, 0x18);
    }
}
