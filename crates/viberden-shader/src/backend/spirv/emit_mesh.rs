//! Task and mesh stages: the stage buffer regions, and the entry point that hands them to Vulkan.
//!
//! The guest program is emitted as a plain function. The entry point clears the counts, calls it,
//! waits for the whole workgroup and then launches the mesh workgroups (task) or copies the
//! regions to the outputs of `VK_EXT_mesh_shader` (mesh). A thread that leaves the program early
//! only returns from that function, so both barriers stay in uniform control flow.
//!
//! The arrays have one extra element. A write with an address past its region lands there, and
//! nothing reads it; a read past the region gives `0`.

use std::collections::BTreeMap;

use crate::backend::spirv::emit::{SpirvBuilder, VarKey};
use crate::backend::spirv::emit_alu::lookup_val;
use crate::backend::spirv::emit_io::swizzled_clip_position;
use crate::backend::spirv::ops::{
    BUILTIN_LAYER, BUILTIN_POINT_SIZE, BUILTIN_POSITION, BUILTIN_PRIMITIVE_ID,
    BUILTIN_PRIMITIVE_LINE_INDICES_EXT, BUILTIN_PRIMITIVE_POINT_INDICES_EXT,
    BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT, BUILTIN_VIEWPORT_INDEX, DEC_BUILT_IN, DEC_LOCATION,
    DEC_PER_PRIMITIVE_EXT, GLSL_UMIN, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR,
    OP_BRANCH, OP_BRANCH_CONDITIONAL, OP_COMPOSITE_CONSTRUCT, OP_CONTROL_BARRIER, OP_DECORATE,
    OP_EMIT_MESH_TASKS_EXT, OP_EXT_INST, OP_FUNCTION, OP_FUNCTION_CALL, OP_FUNCTION_END, OP_IADD,
    OP_IEQUAL, OP_IMUL, OP_ISUB, OP_LABEL, OP_LOAD, OP_LOOP_MERGE, OP_PHI, OP_RETURN, OP_SELECT,
    OP_SELECTION_MERGE, OP_SET_MESH_OUTPUTS_EXT, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL,
    OP_STORE, OP_ULESS_THAN, OP_VARIABLE, SCOPE_WORKGROUP, SEMANTICS_ACQ_REL_WORKGROUP,
    STORAGE_OUTPUT, STORAGE_TASK_PAYLOAD_WORKGROUP_EXT, STORAGE_WORKGROUP, push_op,
};
use crate::backend::spirv::types::{SpvCapabilities, SpvTypeKey};
use crate::contract::{ShaderError, ShaderStage};
use crate::ir::{Inst, IrProgram, ValueId};
use crate::mesh::{ISBE_GROUP, MeshInfo, MeshLine};

/// Mesh workgroups one task may launch. Vulkan requires `maxMeshWorkGroupCount` to be at least
/// this, and a larger count is undefined behavior.
const MAX_TASK_LAUNCH: u32 = 65_535;
/// Word of the task region that holds the number of mesh workgroups (byte 4).
const TASK_COUNT_WORD: u32 = 1;
/// Bytes of the primitive count at the start of the map region.
const MAP_COUNT_BYTES: u32 = 4;

/// Array of words of the stage buffer, without the extra element in `words`.
#[derive(Debug, Clone, Copy)]
struct Region {
    var: u32,
    storage: u32,
    words: u32,
}

/// Regions of the task or mesh program being emitted.
#[derive(Debug, Clone, Copy)]
pub(super) struct MeshRegions {
    /// `None` in a mesh program without a task program: Vulkan forbids to declare it there.
    payload: Option<Region>,
    attributes: Option<Region>,
    map: Option<Region>,
    primitive_count: Option<u32>,
}

/// Outputs of the entry point of a mesh program.
struct MeshOutputs {
    indices: u32,
    position: u32,
    point_size: Option<u32>,
    vertex_generics: BTreeMap<u8, u32>,
    primitive_generics: BTreeMap<u8, u32>,
    layer: Option<u32>,
    viewport: Option<u32>,
    primitive_id: Option<u32>,
}

const fn missing_mesh_info() -> ShaderError {
    ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "task or mesh stage without its execution metadata",
    }
}

impl SpirvBuilder<'_> {
    fn value_op(&mut self, op: u16, ty: u32, operands: &[u32]) -> u32 {
        let id = self.alloc_id();
        let mut words = vec![ty, id];
        words.extend_from_slice(operands);
        push_op(&mut self.body, op, &words);
        id
    }

    fn u32_op(&mut self, op: u16, operands: &[u32]) -> u32 {
        self.value_op(op, self.ty_u32, operands)
    }

    fn umin(&mut self, a: u32, b: u32) -> u32 {
        let glsl = self.glsl_ext_id;
        self.u32_op(OP_EXT_INST, &[glsl, GLSL_UMIN, a, b])
    }

    fn pointer_type(&mut self, storage: u32, pointee: u32) -> u32 {
        self.intern_type(SpvTypeKey::Pointer { storage, pointee })
    }

    fn global_array(&mut self, elem: u32, count: u32, storage: u32) -> u32 {
        let len_const = self.const_u32(count);
        let array = self.intern_type(SpvTypeKey::Array { elem, len_const });
        let pointer = self.pointer_type(storage, array);
        let var = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[pointer, var, storage],
        );
        var
    }

    fn mesh_output(&mut self, elem: u32, count: u32, decorations: &[&[u32]]) -> u32 {
        let var = self.global_array(elem, count, STORAGE_OUTPUT);
        for &decoration in decorations {
            let mut words = vec![var];
            words.extend_from_slice(decoration);
            push_op(&mut self.annotations, OP_DECORATE, &words);
        }
        var
    }

    fn region(&mut self, storage: u32, words: u32) -> Region {
        let var = self.global_array(self.ty_u32, words.saturating_add(1), storage);
        Region {
            var,
            storage,
            words,
        }
    }

    fn region_pointer(&mut self, region: Region, index: u32) -> u32 {
        let ty = self.pointer_type(region.storage, self.ty_u32);
        self.value_op(OP_ACCESS_CHAIN, ty, &[region.var, index])
    }

    fn region_load(&mut self, region: Region, index: u32) -> u32 {
        let pointer = self.region_pointer(region, index);
        self.u32_op(OP_LOAD, &[pointer])
    }

    fn region_store(&mut self, region: Region, index: u32, value: u32) {
        let pointer = self.region_pointer(region, index);
        push_op(&mut self.body, OP_STORE, &[pointer, value]);
    }

    fn compute_id(&mut self, key: VarKey) -> Result<u32, ShaderError> {
        let var = self.declare_io_var(key)?;
        let ty = self.ty_ptr_in_u32();
        let zero = self.const_u32(0);
        let pointer = self.value_op(OP_ACCESS_CHAIN, ty, &[var, zero]);
        Ok(self.u32_op(OP_LOAD, &[pointer]))
    }

    fn workgroup_barrier(&mut self) {
        let scope = self.const_u32(SCOPE_WORKGROUP);
        let semantics = self.const_u32(SEMANTICS_ACQ_REL_WORKGROUP);
        push_op(
            &mut self.body,
            OP_CONTROL_BARRIER,
            &[scope, scope, semantics],
        );
    }

    /// Declares the stage buffer regions of a task or mesh program.
    pub(super) fn declare_mesh_regions(&mut self, info: &MeshInfo) {
        self.capabilities.enable(SpvCapabilities::MESH_SHADING_EXT);
        let is_mesh = self.stage == ShaderStage::Mesh;
        let payload = (!is_mesh || info.has_task)
            .then(|| self.region(STORAGE_TASK_PAYLOAD_WORKGROUP_EXT, info.payload_words));
        let attributes = is_mesh.then(|| self.region(STORAGE_WORKGROUP, info.attribute_words()));
        let map = is_mesh.then(|| self.region(STORAGE_WORKGROUP, info.map_bytes()));
        let primitive_count = is_mesh.then(|| {
            let pointer = self.pointer_type(STORAGE_WORKGROUP, self.ty_u32);
            let var = self.alloc_id();
            push_op(
                &mut self.types_consts_vars,
                OP_VARIABLE,
                &[pointer, var, STORAGE_WORKGROUP],
            );
            var
        });
        self.mesh_regions = Some(MeshRegions {
            payload,
            attributes,
            map,
            primitive_count,
        });
    }

    fn declare_mesh_outputs(&mut self, info: &MeshInfo) -> MeshOutputs {
        let (vertices, primitives) = (info.max_vertices, info.max_primitives);
        let (vec4, f32_ty, u32_ty) = (self.ty_vec4_f32, self.ty_f32, self.ty_u32);
        let (index_ty, index_builtin) = match info.topology.vertices() {
            1 => (u32_ty, BUILTIN_PRIMITIVE_POINT_INDICES_EXT),
            2 => (self.ty_vec_u32(2), BUILTIN_PRIMITIVE_LINE_INDICES_EXT),
            _ => (self.ty_vec_u32(3), BUILTIN_PRIMITIVE_TRIANGLE_INDICES_EXT),
        };
        let mut out = MeshOutputs {
            indices: self.mesh_output(index_ty, primitives, &[&[DEC_BUILT_IN, index_builtin]]),
            position: self.mesh_output(vec4, vertices, &[&[DEC_BUILT_IN, BUILTIN_POSITION]]),
            point_size: None,
            vertex_generics: BTreeMap::new(),
            primitive_generics: BTreeMap::new(),
            layer: None,
            viewport: None,
            primitive_id: None,
        };
        // Vulkan takes the size of a point from the program alone.
        if info.topology.vertices() == 1 || info.vertex_lines.contains(&MeshLine::PointSize) {
            out.point_size =
                Some(self.mesh_output(f32_ty, vertices, &[&[DEC_BUILT_IN, BUILTIN_POINT_SIZE]]));
        }
        let read = |location: u8| info.consumer_generics.checked_shr(u32::from(location));
        for line in &info.vertex_lines {
            if let MeshLine::Generic(location, _) = *line
                && read(location).is_some_and(|bits| bits & 1 != 0)
                && !out.vertex_generics.contains_key(&location)
            {
                let var = self.mesh_output(vec4, vertices, &[&[DEC_LOCATION, u32::from(location)]]);
                out.vertex_generics.insert(location, var);
            }
        }
        for line in &info.primitive_lines {
            let builtin = |b: &mut Self, id: u32| {
                Some(b.mesh_output(
                    u32_ty,
                    primitives,
                    &[&[DEC_BUILT_IN, id], &[DEC_PER_PRIMITIVE_EXT]],
                ))
            };
            match *line {
                MeshLine::Generic(location, _)
                    if read(location).is_some_and(|bits| bits & 1 != 0)
                        && !out.primitive_generics.contains_key(&location) =>
                {
                    let var = self.mesh_output(
                        vec4,
                        primitives,
                        &[
                            &[DEC_LOCATION, u32::from(location)],
                            &[DEC_PER_PRIMITIVE_EXT],
                        ],
                    );
                    out.primitive_generics.insert(location, var);
                }
                MeshLine::Layer => out.layer = builtin(self, BUILTIN_LAYER),
                MeshLine::ViewportIndex => out.viewport = builtin(self, BUILTIN_VIEWPORT_INDEX),
                MeshLine::PrimitiveId if info.consumer_primitive_id => {
                    out.primitive_id = builtin(self, BUILTIN_PRIMITIVE_ID);
                }
                _ => {}
            }
        }
        out
    }

    /// Emits `body` for each element `invocation + k * threads` below `limit`. `most` is the
    /// highest value `limit` can have.
    fn for_own_elements(
        &mut self,
        label: &mut u32,
        invocation: u32,
        threads: u32,
        (limit, most): (u32, u32),
        body: impl FnOnce(&mut Self, u32) -> Result<(), ShaderError>,
    ) -> Result<(), ShaderError> {
        let body_label = self.alloc_id();
        let merge = self.alloc_id();
        if most <= threads {
            let inside = self.value_op(OP_ULESS_THAN, self.ty_bool, &[invocation, limit]);
            push_op(&mut self.body, OP_SELECTION_MERGE, &[merge, 0]);
            push_op(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[inside, body_label, merge],
            );
            push_op(&mut self.body, OP_LABEL, &[body_label]);
            body(self, invocation)?;
            push_op(&mut self.body, OP_BRANCH, &[merge]);
        } else {
            let (header, test, next) = (self.alloc_id(), self.alloc_id(), self.alloc_id());
            let (element, following) = (self.alloc_id(), self.alloc_id());
            push_op(&mut self.body, OP_BRANCH, &[header]);
            push_op(&mut self.body, OP_LABEL, &[header]);
            push_op(
                &mut self.body,
                OP_PHI,
                &[self.ty_u32, element, invocation, *label, following, next],
            );
            push_op(&mut self.body, OP_LOOP_MERGE, &[merge, next, 0]);
            push_op(&mut self.body, OP_BRANCH, &[test]);
            push_op(&mut self.body, OP_LABEL, &[test]);
            let inside = self.value_op(OP_ULESS_THAN, self.ty_bool, &[element, limit]);
            push_op(
                &mut self.body,
                OP_BRANCH_CONDITIONAL,
                &[inside, body_label, merge],
            );
            push_op(&mut self.body, OP_LABEL, &[body_label]);
            body(self, element)?;
            push_op(&mut self.body, OP_BRANCH, &[next]);
            push_op(&mut self.body, OP_LABEL, &[next]);
            let step = self.const_u32(threads);
            push_op(
                &mut self.body,
                OP_IADD,
                &[self.ty_u32, following, element, step],
            );
            push_op(&mut self.body, OP_BRANCH, &[header]);
        }
        push_op(&mut self.body, OP_LABEL, &[merge]);
        *label = merge;
        Ok(())
    }

    /// First word of `element` in its group of the attribute region.
    fn first_word(&mut self, element: u32, base: u32, lines: usize) -> u32 {
        let group_words = u32::try_from(lines)
            .unwrap_or(u32::MAX)
            .saturating_mul(ISBE_GROUP);
        let (five, mask) = (self.const_u32(5), self.const_u32(ISBE_GROUP - 1));
        let (stride, base) = (self.const_u32(group_words), self.const_u32(base));
        let group = self.u32_op(OP_SHIFT_RIGHT_LOGICAL, &[element, five]);
        let slot = self.u32_op(OP_BITWISE_AND, &[element, mask]);
        let start = self.u32_op(OP_IMUL, &[group, stride]);
        let slot = self.u32_op(OP_IADD, &[slot, base]);
        self.u32_op(OP_IADD, &[start, slot])
    }

    fn line_word(&mut self, attributes: Region, first: u32, line: usize) -> u32 {
        let offset = u32::try_from(line)
            .unwrap_or(u32::MAX)
            .saturating_mul(ISBE_GROUP);
        let offset = self.const_u32(offset);
        let index = self.u32_op(OP_IADD, &[first, offset]);
        self.region_load(attributes, index)
    }

    /// Four components of an attribute; the ones without a line are those of `(0, 0, 0, 1)`.
    fn line_vec4(
        &mut self,
        attributes: Region,
        first: u32,
        lines: &[MeshLine],
        component: impl Fn(&MeshLine) -> Option<u8>,
    ) -> [u32; 4] {
        let (zero, one) = (
            self.const_f32(0.0_f32.to_bits()),
            self.const_f32(1.0_f32.to_bits()),
        );
        let mut out = [zero, zero, zero, one];
        for (index, line) in lines.iter().enumerate() {
            if let Some(slot) = component(line).and_then(|c| out.get_mut(usize::from(c))) {
                let word = self.line_word(attributes, first, index);
                *slot = self.value_op(OP_BITCAST, self.ty_f32, &[word]);
            }
        }
        out
    }

    fn store_output(&mut self, var: u32, element: u32, ty: u32, value: u32) {
        let pointer_ty = self.pointer_type(STORAGE_OUTPUT, ty);
        let pointer = self.value_op(OP_ACCESS_CHAIN, pointer_ty, &[var, element]);
        push_op(&mut self.body, OP_STORE, &[pointer, value]);
    }

    fn copy_generics(
        &mut self,
        attributes: Region,
        (element, first): (u32, u32),
        lines: &[MeshLine],
        outputs: &BTreeMap<u8, u32>,
    ) {
        for (&location, &var) in outputs {
            let parts = self.line_vec4(attributes, first, lines, |line| match *line {
                MeshLine::Generic(l, c) if l == location => Some(c),
                _ => None,
            });
            let value = self.value_op(OP_COMPOSITE_CONSTRUCT, self.ty_vec4_f32, &parts);
            self.store_output(var, element, self.ty_vec4_f32, value);
        }
    }

    fn copy_vertex(
        &mut self,
        info: &MeshInfo,
        attributes: Region,
        outputs: &MeshOutputs,
        vertex: u32,
    ) -> Result<(), ShaderError> {
        let lines = &info.vertex_lines;
        let first = self.first_word(vertex, 0, lines.len());
        let clip = self.line_vec4(attributes, first, lines, |line| match *line {
            MeshLine::Position(c) => Some(c),
            _ => None,
        });
        let clip = swizzled_clip_position(self, clip)?;
        let value = self.value_op(OP_COMPOSITE_CONSTRUCT, self.ty_vec4_f32, &clip);
        self.store_output(outputs.position, vertex, self.ty_vec4_f32, value);
        if let Some(var) = outputs.point_size {
            let line = lines.iter().position(|l| *l == MeshLine::PointSize);
            let size = match (self.config.fixed_state_point_size, line) {
                (Some(bits), _) => self.const_f32(bits),
                (None, Some(line)) => {
                    let word = self.line_word(attributes, first, line);
                    self.value_op(OP_BITCAST, self.ty_f32, &[word])
                }
                (None, None) => self.const_f32(1.0_f32.to_bits()),
            };
            self.store_output(var, vertex, self.ty_f32, size);
        }
        self.copy_generics(attributes, (vertex, first), lines, &outputs.vertex_generics);
        Ok(())
    }

    fn copy_primitive(
        &mut self,
        info: &MeshInfo,
        (attributes, map): (Region, Region),
        outputs: &MeshOutputs,
        primitive: u32,
    ) {
        let corners = info.topology.vertices();
        let (stride, header) = (self.const_u32(corners), self.const_u32(MAP_COUNT_BYTES));
        let start = self.u32_op(OP_IMUL, &[primitive, stride]);
        let start = self.u32_op(OP_IADD, &[start, header]);
        let last_vertex = self.const_u32(info.max_vertices.saturating_sub(1));
        let mut indices = Vec::with_capacity(3);
        for corner in 0..corners {
            let corner = self.const_u32(corner);
            let index = self.u32_op(OP_IADD, &[start, corner]);
            let vertex = self.region_load(map, index);
            // An index past the declared vertices is undefined behavior on the host.
            indices.push(self.umin(vertex, last_vertex));
        }
        let (index_ty, value) = match indices.as_slice() {
            [single] => (self.ty_u32, *single),
            several => {
                let ty = self.ty_vec_u32(corners);
                (ty, self.value_op(OP_COMPOSITE_CONSTRUCT, ty, several))
            }
        };
        self.store_output(outputs.indices, primitive, index_ty, value);

        let lines = &info.primitive_lines;
        if lines.is_empty() {
            return;
        }
        let first = self.first_word(primitive, info.primitive_base(), lines.len());
        for (line, var) in [
            (MeshLine::Layer, outputs.layer),
            (MeshLine::ViewportIndex, outputs.viewport),
            (MeshLine::PrimitiveId, outputs.primitive_id),
        ] {
            if let (Some(var), Some(index)) = (var, lines.iter().position(|l| *l == line)) {
                let word = self.line_word(attributes, first, index);
                self.store_output(var, primitive, self.ty_u32, word);
            }
        }
        self.copy_generics(
            attributes,
            (primitive, first),
            lines,
            &outputs.primitive_generics,
        );
    }

    /// Emits the entry point `main_fn` around the guest program `guest_fn`.
    pub(super) fn emit_mesh_entry_point(
        &mut self,
        info: &MeshInfo,
        main_fn: u32,
        guest_fn: u32,
    ) -> Result<(), ShaderError> {
        let regions = self.mesh_regions.ok_or(missing_mesh_info())?;
        push_op(
            &mut self.body,
            OP_FUNCTION,
            &[self.ty_void, main_fn, 0, self.ty_fn],
        );
        let mut label = self.alloc_id();
        push_op(&mut self.body, OP_LABEL, &[label]);
        let zero = self.const_u32(0);
        let one = self.const_u32(1);
        let task_count = self.const_u32(TASK_COUNT_WORD);
        if let (Some(attributes), Some(map), Some(count_var)) =
            (regions.attributes, regions.map, regions.primitive_count)
        {
            let outputs = self.declare_mesh_outputs(info);
            // Every thread stores the same zeros: a program that writes no count draws nothing.
            push_op(&mut self.body, OP_STORE, &[count_var, zero]);
            for byte in 0..MAP_COUNT_BYTES {
                let byte = self.const_u32(byte);
                self.region_store(map, byte, zero);
            }
            self.workgroup_barrier();
            self.value_op(OP_FUNCTION_CALL, self.ty_void, &[guest_fn]);
            self.workgroup_barrier();

            // The count can also be written byte by byte.
            let mut count = self.u32_op(OP_LOAD, &[count_var]);
            for byte in 0..MAP_COUNT_BYTES {
                let index = self.const_u32(byte);
                let shift = self.const_u32(byte.saturating_mul(8));
                let part = self.region_load(map, index);
                let part = self.u32_op(OP_SHIFT_LEFT_LOGICAL, &[part, shift]);
                count = self.u32_op(OP_BITWISE_OR, &[count, part]);
            }
            let vertices = self.const_u32(info.max_vertices);
            let most = self.const_u32(info.max_primitives);
            let count = self.umin(count, most);
            push_op(&mut self.body, OP_SET_MESH_OUTPUTS_EXT, &[vertices, count]);
            let invocation = self.compute_id(VarKey::InputLocalInvocationId)?;
            self.for_own_elements(
                &mut label,
                invocation,
                info.threads,
                (vertices, info.max_vertices),
                |b, vertex| b.copy_vertex(info, attributes, &outputs, vertex),
            )?;
            self.for_own_elements(
                &mut label,
                invocation,
                info.threads,
                (count, info.max_primitives),
                |b, primitive| {
                    b.copy_primitive(info, (attributes, map), &outputs, primitive);
                    Ok(())
                },
            )?;
            push_op(&mut self.body, OP_RETURN, &[]);
        } else {
            let payload = regions.payload.ok_or_else(missing_mesh_info)?;
            self.region_store(payload, task_count, zero);
            self.workgroup_barrier();
            self.value_op(OP_FUNCTION_CALL, self.ty_void, &[guest_fn]);
            self.workgroup_barrier();
            let count = self.region_load(payload, task_count);
            let most = self.const_u32(MAX_TASK_LAUNCH);
            let count = self.umin(count, most);
            push_op(
                &mut self.body,
                OP_EMIT_MESH_TASKS_EXT,
                &[count, one, one, payload.var],
            );
        }
        push_op(&mut self.body, OP_FUNCTION_END, &[]);
        Ok(())
    }

    /// `region[address >> 2]`, `0` past the region.
    fn load_region_word(&mut self, region: Region, address: u32) -> u32 {
        let two = self.const_u32(2);
        let limit = self.const_u32(region.words);
        let index = self.u32_op(OP_SHIFT_RIGHT_LOGICAL, &[address, two]);
        let clamped = self.umin(index, limit);
        let word = self.region_load(region, clamped);
        let inside = self.value_op(OP_ULESS_THAN, self.ty_bool, &[index, limit]);
        let zero = self.const_u32(0);
        self.u32_op(OP_SELECT, &[inside, word, zero])
    }

    fn store_map_byte(&mut self, map: Region, address: u32, value: u32) {
        let limit = self.const_u32(map.words);
        let mask = self.const_u32(0xFF);
        let index = self.umin(address, limit);
        let byte = self.u32_op(OP_BITWISE_AND, &[value, mask]);
        self.region_store(map, index, byte);
    }

    /// `ISBEWR.32` to the map: the address is that of the highest byte. Byte 3 is the primitive
    /// count; any other word is four vertex indices.
    fn store_map_word(&mut self, map: Region, count_var: u32, address: u32, value: u32) -> u32 {
        let three = self.const_u32(3);
        let (count_label, bytes_label, merge) = (self.alloc_id(), self.alloc_id(), self.alloc_id());
        let is_count = self.value_op(OP_IEQUAL, self.ty_bool, &[address, three]);
        push_op(&mut self.body, OP_SELECTION_MERGE, &[merge, 0]);
        push_op(
            &mut self.body,
            OP_BRANCH_CONDITIONAL,
            &[is_count, count_label, bytes_label],
        );
        push_op(&mut self.body, OP_LABEL, &[count_label]);
        push_op(&mut self.body, OP_STORE, &[count_var, value]);
        push_op(&mut self.body, OP_BRANCH, &[merge]);
        push_op(&mut self.body, OP_LABEL, &[bytes_label]);
        let base = self.u32_op(OP_ISUB, &[address, three]);
        for byte in 0..4u32 {
            let (offset, shift) = (self.const_u32(byte), self.const_u32(byte.saturating_mul(8)));
            let index = self.u32_op(OP_IADD, &[base, offset]);
            let part = self.u32_op(OP_SHIFT_RIGHT_LOGICAL, &[value, shift]);
            self.store_map_byte(map, index, part);
        }
        push_op(&mut self.body, OP_BRANCH, &[merge]);
        push_op(&mut self.body, OP_LABEL, &[merge]);
        merge
    }
}

fn is_const_zero(program: &IrProgram, value: ValueId) -> bool {
    program
        .get_inst(value)
        .is_some_and(|node| node.inst == Inst::ConstU32(0))
}

/// Emits a stage buffer access. Returns the value of a load.
pub(super) fn emit_isbe_inst(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<Option<u32>, ShaderError> {
    let regions = b.mesh_regions.ok_or(ShaderError::UnsupportedFeature {
        offset: 0,
        detail: "stage buffer access outside a task or mesh program",
    })?;
    match *inst {
        Inst::LoadIsbeInput { byte_address } => {
            // The input region of a task holds only its workgroup index.
            if b.stage == ShaderStage::Task || is_const_zero(b.ir_program, byte_address) {
                return b.compute_id(VarKey::InputWorkgroupId).map(Some);
            }
            let address = lookup_val(byte_address, val_map)?;
            let own = b.compute_id(VarKey::InputWorkgroupId)?;
            let zero = b.const_u32(0);
            let word = match regions.payload {
                Some(payload) => b.load_region_word(payload, address),
                None => zero,
            };
            let is_index = b.value_op(OP_IEQUAL, b.ty_bool, &[address, zero]);
            Ok(Some(b.u32_op(OP_SELECT, &[is_index, own, word])))
        }
        Inst::LoadIsbeOutput { byte_address } => {
            let address = lookup_val(byte_address, val_map)?;
            let region = (regions.attributes.or(regions.payload)).ok_or_else(missing_mesh_info)?;
            Ok(Some(b.load_region_word(region, address)))
        }
        Inst::StoreIsbeAttr {
            byte_address,
            value,
        } => {
            let address = lookup_val(byte_address, val_map)?;
            let value = lookup_val(value, val_map)?;
            let region = (regions.attributes.or(regions.payload)).ok_or_else(missing_mesh_info)?;
            let (two, limit) = (b.const_u32(2), b.const_u32(region.words));
            let index = b.u32_op(OP_SHIFT_RIGHT_LOGICAL, &[address, two]);
            let index = b.umin(index, limit);
            b.region_store(region, index, value);
            Ok(None)
        }
        Inst::StoreIsbeMap {
            byte_address,
            value,
            word,
        } => {
            let (Some(map), Some(count_var)) = (regions.map, regions.primitive_count) else {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "stage buffer map write in a task program",
                });
            };
            let address = lookup_val(byte_address, val_map)?;
            let value = lookup_val(value, val_map)?;
            if word {
                *cur_label = b.store_map_word(map, count_var, address, value);
            } else {
                b.store_map_byte(map, address, value);
            }
            Ok(None)
        }
        _ => Err(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "not a stage buffer access",
        }),
    }
}
