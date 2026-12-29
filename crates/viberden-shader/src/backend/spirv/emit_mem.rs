//! SPIR-V 1.3 emission for global (SSBO), local (`Private`), and shared (`Workgroup`) memory,
//! atomic operations, and control/memory barriers (`docs/architecture.md` §8.3.1).

use std::collections::BTreeMap;

use crate::backend::spirv::emit::SpirvBuilder;
use crate::backend::spirv::emit_alu::lookup_val;
use crate::backend::spirv::ops::{
    DEC_ALIASED, DEC_ARRAY_STRIDE, DEC_BINDING, DEC_BLOCK, DEC_DESCRIPTOR_SET, DEC_NON_READABLE,
    DEC_NON_WRITABLE, DEC_OFFSET, OP_ACCESS_CHAIN, OP_ARRAY_LENGTH, OP_ATOMIC_AND,
    OP_ATOMIC_COMPARE_EXCHANGE, OP_ATOMIC_EXCHANGE, OP_ATOMIC_FADD_EXT, OP_ATOMIC_IADD,
    OP_ATOMIC_LOAD, OP_ATOMIC_OR, OP_ATOMIC_SMAX, OP_ATOMIC_SMIN, OP_ATOMIC_UMAX, OP_ATOMIC_UMIN,
    OP_ATOMIC_XOR, OP_BITCAST, OP_BITWISE_AND, OP_BRANCH, OP_BRANCH_CONDITIONAL,
    OP_COMPOSITE_CONSTRUCT, OP_CONTROL_BARRIER, OP_COPY_OBJECT, OP_DECORATE, OP_IADD, OP_IEQUAL,
    OP_IMAGE_READ, OP_IMAGE_TEXEL_POINTER, OP_IMAGE_WRITE, OP_ISUB, OP_LABEL, OP_LOAD,
    OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_MEMBER_DECORATE, OP_MEMORY_BARRIER, OP_PHI,
    OP_SELECT, OP_SELECTION_MERGE, OP_SHIFT_LEFT_LOGICAL, OP_SHIFT_RIGHT_LOGICAL, OP_STORE,
    OP_TYPE_POINTER, OP_TYPE_STRUCT, OP_UDIV, OP_UGREATER_THAN, OP_UGREATER_THAN_EQUAL,
    OP_ULESS_THAN, OP_ULESS_THAN_EQUAL, OP_VARIABLE, SCOPE_DEVICE, SCOPE_INVOCATION,
    SCOPE_WORKGROUP, SEMANTICS_ACQ_REL_ALL, SEMANTICS_ACQ_REL_WORKGROUP, SEMANTICS_NONE,
    STORAGE_IMAGE, STORAGE_PRIVATE, STORAGE_STORAGE_BUFFER, STORAGE_UNIFORM_CONSTANT,
    STORAGE_WORKGROUP, push_op,
};
use crate::backend::spirv::types::{SpvCapabilities, SpvTypeKey};
use crate::contract::{ShaderError, ShaderStage, split_array_binding};
use crate::ir::{
    AtomicOp, BarrierScope, Inst, PointerArray, PointerTable, SsboBinding, StorageImageBinding,
    StorageImageDim, StorageImageFormat, StorageImageHandle, StorageImageView, ValueId,
    split_table_entry,
};

impl SpirvBuilder<'_> {
    pub(super) fn declare_storage_image(
        &mut self,
        img: StorageImageBinding,
        all: &[StorageImageBinding],
    ) -> Result<(), ShaderError> {
        if matches!(img.dim, StorageImageDim::Dim1D | StorageImageDim::Array1D) {
            self.capabilities.enable(SpvCapabilities::IMAGE_1D);
        }
        if img.dim == StorageImageDim::Buffer1D {
            self.capabilities.enable(SpvCapabilities::IMAGE_BUFFER);
        }
        if img.format.needs_extended_formats() {
            self.capabilities
                .enable(SpvCapabilities::STORAGE_IMAGE_EXTENDED_FORMATS);
        }
        if img.format == StorageImageFormat::Unknown {
            if img.readable {
                if !self.device_caps.supports_storage_image_read_without_format {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: 0,
                        detail: "storage image Unknown read requires DeviceCaps::supports_storage_image_read_without_format",
                    });
                }
                self.capabilities
                    .enable(SpvCapabilities::STORAGE_IMAGE_READ_WITHOUT_FORMAT);
            }
            if img.writable {
                if !self.device_caps.supports_storage_image_write_without_format {
                    return Err(ShaderError::UnsupportedFeature {
                        offset: 0,
                        detail: "storage image Unknown write requires DeviceCaps::supports_storage_image_write_without_format",
                    });
                }
                self.capabilities
                    .enable(SpvCapabilities::STORAGE_IMAGE_WRITE_WITHOUT_FORMAT);
            }
        }
        let sampled_ty = if img.format.is_float() {
            self.ty_f32
        } else if img.format.is_signed_int() {
            self.ty_i32()
        } else {
            self.ty_u32
        };
        let img_ty = self.intern_type(SpvTypeKey::StorageImage {
            sampled_ty,
            dim: img.dim.spirv_dim(),
            arrayed: img.dim.is_arrayed(),
            format: img.format.spirv_format(),
        });
        let ptr_ty = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_UNIFORM_CONSTANT,
            pointee: img_ty,
        });
        let var_id = self.alloc_id();
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_DESCRIPTOR_SET, 0],
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_BINDING, img.binding],
        );
        // Two views of one image show each other's writes.
        let views = all.iter().filter(|other| other.handle == img.handle);
        if views.count() > 1 {
            push_op(&mut self.annotations, OP_DECORATE, &[var_id, DEC_ALIASED]);
        }
        if !img.writable {
            push_op(
                &mut self.annotations,
                OP_DECORATE,
                &[var_id, DEC_NON_WRITABLE],
            );
        }
        if !img.readable {
            push_op(
                &mut self.annotations,
                OP_DECORATE,
                &[var_id, DEC_NON_READABLE],
            );
        }
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_ty, var_id, STORAGE_UNIFORM_CONSTANT],
        );
        let view = StorageImageView {
            handle: img.handle,
            dim: img.dim,
            format: img.format,
        };
        self.storage_image_vars.insert(view, (var_id, img_ty));
        Ok(())
    }

    /// The variable of an image as an access sees it, and its type.
    fn storage_image(
        &self,
        handle: StorageImageHandle,
        dim: StorageImageDim,
        format: StorageImageFormat,
    ) -> Result<(u32, u32), ShaderError> {
        let view = StorageImageView {
            handle,
            dim,
            format,
        };
        let declared = self.storage_image_vars.get(&view).copied();
        declared.ok_or(ShaderError::InvalidSpirv {
            word_offset: 0,
            reason: "undeclared storage image binding (run collect_resources first)",
        })
    }

    pub(super) fn ensure_ssbo_u32_types(&mut self) -> (u32, u32) {
        if let Some(pair) = self.ssbo_u32_types {
            return pair;
        }
        let arr_ty = self.intern_type(SpvTypeKey::RuntimeArray { elem: self.ty_u32 });
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[arr_ty, DEC_ARRAY_STRIDE, 4],
        );
        let struct_ty = self.alloc_id();
        push_op(
            &mut self.annotations,
            OP_MEMBER_DECORATE,
            &[struct_ty, 0, DEC_OFFSET, 0],
        );
        push_op(&mut self.annotations, OP_DECORATE, &[struct_ty, DEC_BLOCK]);
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_STRUCT,
            &[struct_ty, arr_ty],
        );
        let ptr_struct = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_STORAGE_BUFFER,
            pointee: struct_ty,
        });
        let ptr_elem = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_STORAGE_BUFFER,
            pointee: self.ty_u32,
        });
        let pair = (ptr_struct, ptr_elem);
        self.ssbo_blocks.insert(ptr_struct, struct_ty);
        self.ssbo_u32_types = Some(pair);
        pair
    }

    fn ensure_ssbo_f32_types(&mut self) -> (u32, u32) {
        if let Some(pair) = self.ssbo_f32_types {
            return pair;
        }
        let arr_ty = self.intern_type(SpvTypeKey::RuntimeArray { elem: self.ty_f32 });
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[arr_ty, DEC_ARRAY_STRIDE, 4],
        );
        let struct_ty = self.alloc_id();
        push_op(
            &mut self.annotations,
            OP_MEMBER_DECORATE,
            &[struct_ty, 0, DEC_OFFSET, 0],
        );
        push_op(&mut self.annotations, OP_DECORATE, &[struct_ty, DEC_BLOCK]);
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_STRUCT,
            &[struct_ty, arr_ty],
        );
        let ptr_struct = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_STORAGE_BUFFER,
            pointee: struct_ty,
        });
        let ptr_elem = self.intern_type(SpvTypeKey::Pointer {
            storage: STORAGE_STORAGE_BUFFER,
            pointee: self.ty_f32,
        });
        let pair = (ptr_struct, ptr_elem);
        self.ssbo_blocks.insert(ptr_struct, struct_ty);
        self.ssbo_f32_types = Some(pair);
        pair
    }

    /// Declares the variable of `ssbo`, one of `all`. The elements of a pointer array share one, an
    /// array of blocks.
    pub(super) fn declare_ssbo(
        &mut self,
        ssbo: &SsboBinding,
        all: &[SsboBinding],
    ) -> Result<(), ShaderError> {
        let (binding, element) = split_array_binding(ssbo.binding);
        let key = (ssbo.cbuf_binding, ssbo.cbuf_byte_offset);
        if element != 0 || (ssbo.array.is_none() && self.ssbo_vars.contains_key(&key)) {
            return Ok(());
        }
        let len = ssbo.array.map(|_| {
            let elements = all
                .iter()
                .filter(|other| split_array_binding(other.binding).0 == binding);
            u32::try_from(elements.count()).unwrap_or(u32::MAX)
        });
        if len.is_some() {
            if !self.device_caps.supports_descriptor_indexing {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "an array of pointers requires DeviceCaps::supports_descriptor_indexing",
                });
            }
            self.capabilities
                .enable(SpvCapabilities::SHADER_NON_UNIFORM);
            self.capabilities
                .enable(SpvCapabilities::STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);
        }
        let (ptr_block, _) = self.ensure_ssbo_u32_types();
        let var_id = self.declare_ssbo_var(ptr_block, len, 0, binding);
        if !ssbo.writable {
            push_op(
                &mut self.annotations,
                OP_DECORATE,
                &[var_id, DEC_NON_WRITABLE],
            );
        }
        match (ssbo.array, len) {
            (Some(array), Some(len)) => self.ssbo_arrays.push(SsboArrayVar {
                cbuf_binding: ssbo.cbuf_binding,
                array,
                len,
                var: var_id,
                binding,
            }),
            _ => {
                self.ssbo_vars.insert(key, (var_id, binding));
            }
        }
        Ok(())
    }

    /// Declares a variable of the block behind `ptr_block`, or of `len` of them.
    pub(super) fn declare_ssbo_var(
        &mut self,
        ptr_block: u32,
        len: Option<u32>,
        set: u32,
        binding: u32,
    ) -> u32 {
        let ptr_var = match len {
            None => ptr_block,
            Some(len) => {
                let elem = self.ssbo_blocks.get(&ptr_block).copied().unwrap_or(0);
                let len_const = self.const_u32(len);
                let pointee = self.intern_type(SpvTypeKey::Array { elem, len_const });
                self.intern_type(SpvTypeKey::Pointer {
                    storage: STORAGE_STORAGE_BUFFER,
                    pointee,
                })
            }
        };
        let var_id = self.alloc_id();
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_DESCRIPTOR_SET, set],
        );
        push_op(
            &mut self.annotations,
            OP_DECORATE,
            &[var_id, DEC_BINDING, binding],
        );
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_var, var_id, STORAGE_STORAGE_BUFFER],
        );
        var_id
    }

    /// The variable of the blocks at `binding`, seen as `f32` words.
    fn declare_ssbo_f32_alias(&mut self, binding: u32, len: Option<u32>) -> u32 {
        if let Some(&var_id) = self.ssbo_f32_vars.get(&binding) {
            return var_id;
        }
        let (ptr_block, _) = self.ensure_ssbo_f32_types();
        let var_id = self.declare_ssbo_var(ptr_block, len, 0, binding);
        self.ssbo_f32_vars.insert(binding, var_id);
        var_id
    }

    pub(super) fn declare_local_mem(&mut self, word_count: u32) {
        if word_count == 0 || self.local_mem_var.is_some() {
            return;
        }
        let len_id = self.const_u32(word_count);
        let arr_ty = self.intern_type(SpvTypeKey::Array {
            elem: self.ty_u32,
            len_const: len_id,
        });
        let ptr_arr = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[ptr_arr, STORAGE_PRIVATE, arr_ty],
        );
        let var_id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_arr, var_id, STORAGE_PRIVATE],
        );
        self.local_mem_var = Some((var_id, word_count));
    }

    pub(super) fn declare_shared_mem(&mut self, word_count: u32) {
        if word_count == 0 || self.shared_mem_var.is_some() {
            return;
        }
        let spare = u32::from(has_spare_shared_word(word_count));
        let len_id = self.const_u32(word_count.saturating_add(spare));
        let arr_ty = self.intern_type(SpvTypeKey::Array {
            elem: self.ty_u32,
            len_const: len_id,
        });
        let ptr_arr = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_TYPE_POINTER,
            &[ptr_arr, STORAGE_WORKGROUP, arr_ty],
        );
        let var_id = self.alloc_id();
        push_op(
            &mut self.types_consts_vars,
            OP_VARIABLE,
            &[ptr_arr, var_id, STORAGE_WORKGROUP],
        );
        self.shared_mem_var = Some((var_id, word_count));
    }
}

/// Bytes between the bound start of a storage buffer and the address the guest holds.
///
/// Zero for a table entry, an array element or the memory of a table: the frontend measured its byte
/// offset from the bound start already, because the address is not at a fixed place of a constant
/// buffer.
fn emit_ssbo_sub_offset(
    b: &mut SpirvBuilder<'_>,
    cbuf_binding: u32,
    cbuf_byte_offset: u32,
) -> Result<u32, ShaderError> {
    let zero_id = b.const_u32(0);
    if split_table_entry(cbuf_byte_offset).1.is_some()
        || PointerArray::unpack(cbuf_byte_offset).is_some()
        || PointerTable::unpack(cbuf_byte_offset).is_some()
    {
        return Ok(zero_id);
    }
    let (cbuf_var_id, _, ptr_u32_ty) =
        b.cbuf_vars
            .get(&cbuf_binding)
            .copied()
            .ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared cbuf binding for SSBO sub-alignment",
            })?;
    let vec_idx = b.const_u32(cbuf_byte_offset / 16);
    let comp_idx = b.const_u32((cbuf_byte_offset % 16) / 4);
    let cbuf_ptr = b.alloc_id();
    let addr_lo = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[
            ptr_u32_ty,
            cbuf_ptr,
            cbuf_var_id,
            zero_id,
            vec_idx,
            comp_idx,
        ],
    );
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, addr_lo, cbuf_ptr]);

    let align_mask = b
        .device_caps
        .effective_ssbo_offset_align()
        .saturating_sub(1);
    let mask_id = b.const_u32(align_mask);
    let sub_off = b.alloc_id();
    push_op(
        &mut b.body,
        OP_BITWISE_AND,
        &[b.ty_u32, sub_off, addr_lo, mask_id],
    );
    Ok(sub_off)
}

/// The variable of an array of storage buffers.
#[derive(Debug, Clone, Copy)]
pub(super) struct SsboArrayVar {
    cbuf_binding: u32,
    array: PointerArray,
    len: u32,
    var: u32,
    binding: u32,
}

/// A checked access to one word of a storage buffer.
#[derive(Clone, Copy)]
struct SsboAccess {
    binding: u32,
    /// Blocks in the variable, when it is an array.
    len: Option<u32>,
    /// Pointer to the block.
    block: u32,
    /// Array element of the block, when it is only known at run time.
    element: Option<u32>,
    word_idx: u32,
    in_bounds: u32,
}

impl SsboAccess {
    /// Pointer of type `ptr_elem` to the word. Only for use where `in_bounds` is true.
    fn word_ptr(&self, b: &mut SpirvBuilder<'_>, ptr_elem: u32) -> u32 {
        let zero_id = b.const_u32(0);
        let ptr = b.alloc_id();
        push_op(
            &mut b.body,
            OP_ACCESS_CHAIN,
            &[ptr_elem, ptr, self.block, zero_id, self.word_idx],
        );
        if self.element.is_some() {
            b.decorate_non_uniform(ptr);
        }
        ptr
    }
}

/// Pointer to the block at `element` of the array of blocks `var`.
fn emit_ssbo_element_ptr(
    b: &mut SpirvBuilder<'_>,
    ptr_block: u32,
    var: u32,
    element: Option<u32>,
) -> u32 {
    let Some(element) = element else {
        return var;
    };
    let block = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[ptr_block, block, var, element],
    );
    b.decorate_non_uniform(block);
    block
}

/// The block that an access goes to.
struct SsboTarget {
    binding: u32,
    /// Number of descriptors in the binding, if it is an array.
    len: Option<u32>,
    block: u32,
    /// For an array, the descriptor's index and whether the array has the wanted element.
    element: Option<(u32, u32)>,
}

fn emit_ssbo_target(
    b: &mut SpirvBuilder<'_>,
    cbuf_binding: u32,
    location: u32,
    byte_offset_id: u32,
) -> Result<SsboTarget, ShaderError> {
    const UNDECLARED: ShaderError = ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "undeclared SSBO binding (run collect_resources first)",
    };
    // The descriptor index and whether it is inside the array.
    let (var, binding, len, element) = match PointerArray::unpack(location) {
        None => {
            let key = (cbuf_binding, location);
            let &(var, binding) = b.ssbo_vars.get(&key).ok_or(UNDECLARED)?;
            (var, binding, None, None)
        }
        Some(array) => {
            let mut arrays = b.ssbo_arrays.iter();
            let &declared = arrays
                .find(|declared| {
                    declared.cbuf_binding == cbuf_binding
                        && declared
                            .array
                            .index_of(array)
                            .is_some_and(|index| index < declared.len)
                })
                .ok_or(UNDECLARED)?;
            let &element =
                b.element_offsets
                    .get(&byte_offset_id)
                    .ok_or(ShaderError::InvalidSpirv {
                        word_offset: 0,
                        reason: "access to a pointer array without its element",
                    })?;
            let first = b.const_u32(declared.array.first);
            let stride = b.const_u32(array.stride);
            let len = b.const_u32(declared.len);
            let zero = b.const_u32(0);
            let from_first = b.emit_u32_op(OP_ISUB, element, first);
            let index = b.emit_u32_op(OP_UDIV, from_first, stride);
            let inside = b.alloc_id();
            push_op(&mut b.body, OP_ULESS_THAN, &[b.ty_bool, inside, index, len]);
            // Even a length query must name a descriptor that exists.
            let index_or_first = b.alloc_id();
            push_op(
                &mut b.body,
                OP_SELECT,
                &[b.ty_u32, index_or_first, inside, index, zero],
            );
            b.decorate_non_uniform(index_or_first);
            (
                declared.var,
                declared.binding,
                Some(declared.len),
                Some((index_or_first, inside)),
            )
        }
    };
    let (ptr_block, _) = b.ensure_ssbo_u32_types();
    let block = emit_ssbo_element_ptr(b, ptr_block, var, element.map(|(index, _)| index));
    Ok(SsboTarget {
        binding,
        len,
        block,
        element,
    })
}

/// Finds the word of a read that `robustBufferAccess2` answers with zero when it is out of bounds,
/// so that the read needs no branch: a shader has thousands of them, and each branch costs the
/// driver's compiler and the GPU.
///
/// The result has no valid `in_bounds`.
fn emit_robust_ssbo_word(
    b: &mut SpirvBuilder<'_>,
    cbuf_binding: u32,
    location: u32,
    byte_offset_id: u32,
) -> Result<SsboAccess, ShaderError> {
    /// Its last byte is at 4 GiB, past the largest range that a descriptor can have.
    const OUT_OF_BOUNDS_WORD: u32 = u32::MAX >> 2;
    let target = emit_ssbo_target(b, cbuf_binding, location, byte_offset_id)?;
    let (byte_offset, mut valid) =
        emit_ssbo_byte_offset(b, cbuf_binding, location, byte_offset_id)?;
    if let Some((_, inside)) = target.element {
        let both = b.alloc_id();
        push_op(
            &mut b.body,
            OP_LOGICAL_AND,
            &[b.ty_bool, both, inside, valid],
        );
        valid = both;
    }
    let two = b.const_u32(2);
    let word = b.emit_u32_op(OP_SHIFT_RIGHT_LOGICAL, byte_offset, two);
    let outside = b.const_u32(OUT_OF_BOUNDS_WORD);
    let word_idx = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_u32, word_idx, valid, word, outside],
    );
    Ok(SsboAccess {
        binding: target.binding,
        len: target.len,
        block: target.block,
        element: target.element.map(|(index, _)| index),
        word_idx,
        in_bounds: valid,
    })
}

/// Finds the block that an access goes to and checks its bounds ([`emit_ssbo_word_index_checked`]).
fn emit_ssbo_access(
    b: &mut SpirvBuilder<'_>,
    cbuf_binding: u32,
    location: u32,
    byte_offset_id: u32,
    width_bytes: u32,
) -> Result<SsboAccess, ShaderError> {
    let SsboTarget {
        binding,
        len,
        block,
        element,
    } = emit_ssbo_target(b, cbuf_binding, location, byte_offset_id)?;
    let index = element.map(|(index, _)| index);
    let (word_idx, mut in_bounds) = emit_ssbo_word_index_checked(
        b,
        block,
        cbuf_binding,
        location,
        byte_offset_id,
        width_bytes,
    )?;
    if let Some((_, inside)) = element {
        let both = b.alloc_id();
        push_op(
            &mut b.body,
            OP_LOGICAL_AND,
            &[b.ty_bool, both, inside, in_bounds],
        );
        in_bounds = both;
    }
    Ok(SsboAccess {
        binding,
        len,
        block,
        element: index,
        word_idx,
        in_bounds,
    })
}

/// Computes the offset of an access from the start of its binding, and whether it is valid: it is
/// not when the sum wraps around.
fn emit_ssbo_byte_offset(
    b: &mut SpirvBuilder<'_>,
    cbuf_binding: u32,
    cbuf_byte_offset: u32,
    byte_offset_id: u32,
) -> Result<(u32, u32), ShaderError> {
    let sub_off = emit_ssbo_sub_offset(b, cbuf_binding, cbuf_byte_offset)?;
    let eff_byte_off = b.emit_u32_op(OP_IADD, byte_offset_id, sub_off);
    let no_wrap_prefix = b.alloc_id();
    push_op(
        &mut b.body,
        OP_UGREATER_THAN_EQUAL,
        &[b.ty_bool, no_wrap_prefix, eff_byte_off, sub_off],
    );
    Ok((eff_byte_off, no_wrap_prefix))
}

/// Computes `word_idx = (byte_offset + sub_off) >> 2` and a full-width prefix + upper-bound
/// guard using `OpArrayLength`:
/// `in_bounds = (eff >= sub_off) && (width <= physical_bytes) && (eff <= physical_bytes - width)`
/// (`#239 [B1]`, `#249 [B1]`, `#253`, consuming 0 bytes of push constants).
fn emit_ssbo_word_index_checked(
    b: &mut SpirvBuilder<'_>,
    ssbo_var: u32,
    cbuf_binding: u32,
    cbuf_byte_offset: u32,
    byte_offset_id: u32,
    width_bytes: u32,
) -> Result<(u32, u32), ShaderError> {
    let (eff_byte_off, no_wrap_prefix) =
        emit_ssbo_byte_offset(b, cbuf_binding, cbuf_byte_offset, byte_offset_id)?;

    let shift_two = b.const_u32(2);
    let phys_words = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ARRAY_LENGTH,
        &[b.ty_u32, phys_words, ssbo_var, 0],
    );
    let phys_bytes = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SHIFT_LEFT_LOGICAL,
        &[b.ty_u32, phys_bytes, phys_words, shift_two],
    );
    let width_id = b.const_u32(width_bytes);
    let has_room = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ULESS_THAN_EQUAL,
        &[b.ty_bool, has_room, width_id, phys_bytes],
    );
    let max_eff = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ISUB,
        &[b.ty_u32, max_eff, phys_bytes, width_id],
    );
    let within_upper = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ULESS_THAN_EQUAL,
        &[b.ty_bool, within_upper, eff_byte_off, max_eff],
    );
    let upper_ok = b.alloc_id();
    push_op(
        &mut b.body,
        OP_LOGICAL_AND,
        &[b.ty_bool, upper_ok, has_room, within_upper],
    );
    let in_bounds = b.alloc_id();
    push_op(
        &mut b.body,
        OP_LOGICAL_AND,
        &[b.ty_bool, in_bounds, no_wrap_prefix, upper_ok],
    );

    let word_idx = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SHIFT_RIGHT_LOGICAL,
        &[b.ty_u32, word_idx, eff_byte_off, shift_two],
    );
    Ok((word_idx, in_bounds))
}

fn emit_guarded_u32_cfg<F>(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    cond: u32,
    emit_body: F,
) -> u32
where
    F: FnOnce(&mut SpirvBuilder<'_>, &mut u32) -> u32,
{
    let pre_lbl = *cur_label;
    let then_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();
    push_op(&mut b.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[cond, then_lbl, merge_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[then_lbl]);
    let mut then_cur = then_lbl;
    let val = emit_body(b, &mut then_cur);
    push_op(&mut b.body, OP_BRANCH, &[merge_lbl]);
    push_op(&mut b.body, OP_LABEL, &[merge_lbl]);
    let zero_id = b.const_u32(0);
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[b.ty_u32, res, val, then_cur, zero_id, pre_lbl],
    );
    *cur_label = merge_lbl;
    res
}

fn emit_guarded_u32<F>(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    cond: u32,
    emit_body: F,
) -> u32
where
    F: FnOnce(&mut SpirvBuilder<'_>) -> u32,
{
    emit_guarded_u32_cfg(b, cur_label, cond, |b, _| emit_body(b))
}

fn emit_guarded_void<F>(b: &mut SpirvBuilder<'_>, cur_label: &mut u32, cond: u32, emit_body: F)
where
    F: FnOnce(&mut SpirvBuilder<'_>),
{
    let then_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();
    push_op(&mut b.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[cond, then_lbl, merge_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[then_lbl]);
    emit_body(b);
    push_op(&mut b.body, OP_BRANCH, &[merge_lbl]);
    push_op(&mut b.body, OP_LABEL, &[merge_lbl]);
    *cur_label = merge_lbl;
}

/// Whether the shared array is declared with one more word than the program has, which nothing
/// writes. Every device has room for it below 32 KiB; an array that large may fill what it has.
const fn has_spare_shared_word(word_count: u32) -> bool {
    word_count < 8192
}

/// Reads a word of the shared array, or zero past its end.
///
/// Out-of-bounds reads go to the spare word instead of around a branch: programs that keep a table
/// in shared memory read it hundreds of times, and each branch costs the driver's compiler and the
/// GPU.
fn emit_shared_word_or_zero(
    b: &mut SpirvBuilder<'_>,
    var_id: u32,
    word_count: u32,
    word_index_id: u32,
) -> u32 {
    let limit = b.const_u32(word_count);
    let in_bounds = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ULESS_THAN,
        &[b.ty_bool, in_bounds, word_index_id, limit],
    );
    let index = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_u32, index, in_bounds, word_index_id, limit],
    );
    let ptr_elem = b.intern_type(SpvTypeKey::Pointer {
        storage: STORAGE_WORKGROUP,
        pointee: b.ty_u32,
    });
    let elem_ptr = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[ptr_elem, elem_ptr, var_id, index],
    );
    let loaded = b.alloc_id();
    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, loaded, elem_ptr]);
    let zero = b.const_u32(0);
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_SELECT,
        &[b.ty_u32, res, in_bounds, loaded, zero],
    );
    res
}

/// Emits a bounds-checked read or atomic on a fixed-size `Private` or `Workgroup` u32 array.
/// Out-of-bounds indices (`word_index >= word_count`) skip the memory access and return `0`
/// without touching `arr[word_count - 1]`.
fn emit_guarded_array_read_cfg<F>(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    var_id: u32,
    word_count: u32,
    storage: u32,
    word_index_id: u32,
    emit_op: F,
) -> u32
where
    F: FnOnce(&mut SpirvBuilder<'_>, &mut u32, u32) -> u32,
{
    let pre_lbl = *cur_label;
    let limit_id = b.const_u32(word_count);
    let in_bounds = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ULESS_THAN,
        &[b.ty_bool, in_bounds, word_index_id, limit_id],
    );
    let then_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();
    push_op(&mut b.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[in_bounds, then_lbl, merge_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[then_lbl]);
    let ptr_elem = b.intern_type(SpvTypeKey::Pointer {
        storage,
        pointee: b.ty_u32,
    });
    let elem_ptr = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[ptr_elem, elem_ptr, var_id, word_index_id],
    );
    let mut then_cur = then_lbl;
    let loaded = emit_op(b, &mut then_cur, elem_ptr);
    push_op(&mut b.body, OP_BRANCH, &[merge_lbl]);
    push_op(&mut b.body, OP_LABEL, &[merge_lbl]);
    let zero_id = b.const_u32(0);
    let res = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[b.ty_u32, res, loaded, then_cur, zero_id, pre_lbl],
    );
    *cur_label = merge_lbl;
    res
}

fn emit_guarded_array_read<F>(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    var_id: u32,
    word_count: u32,
    storage: u32,
    word_index_id: u32,
    emit_op: F,
) -> u32
where
    F: FnOnce(&mut SpirvBuilder<'_>, u32) -> u32,
{
    emit_guarded_array_read_cfg(
        b,
        cur_label,
        var_id,
        word_count,
        storage,
        word_index_id,
        |b, _, ptr| emit_op(b, ptr),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "shared CAS loop emitter for Global/Shared/Image INC and DEC atomics"
)]
fn emit_atomic_inc_dec_loop(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    elem_ty: u32,
    ptr_id: u32,
    scope_id: u32,
    sem_id: u32,
    limit_u32: u32,
    is_inc: bool,
) -> u32 {
    let pre_lbl = *cur_label;
    let init_val = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ATOMIC_LOAD,
        &[elem_ty, init_val, ptr_id, scope_id, sem_id],
    );
    let hdr_lbl = b.alloc_id();
    let body_lbl = b.alloc_id();
    let cont_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();
    push_op(&mut b.body, OP_BRANCH, &[hdr_lbl]);
    push_op(&mut b.body, OP_LABEL, &[hdr_lbl]);
    let cur_old = b.alloc_id();
    let prev_cas = b.alloc_id();
    push_op(
        &mut b.body,
        OP_PHI,
        &[elem_ty, cur_old, init_val, pre_lbl, prev_cas, cont_lbl],
    );
    push_op(&mut b.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
    push_op(&mut b.body, OP_BRANCH, &[body_lbl]);
    push_op(&mut b.body, OP_LABEL, &[body_lbl]);
    let old_u32 = if elem_ty == b.ty_u32 {
        cur_old
    } else {
        let bc = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, bc, cur_old]);
        bc
    };
    let zero_u32 = b.const_u32(0);
    let one_u32 = b.const_u32(1);
    let next_u32 = if is_inc {
        let ge_lim = b.alloc_id();
        push_op(
            &mut b.body,
            OP_UGREATER_THAN_EQUAL,
            &[b.ty_bool, ge_lim, old_u32, limit_u32],
        );
        let inc_v = b.alloc_id();
        push_op(&mut b.body, OP_IADD, &[b.ty_u32, inc_v, old_u32, one_u32]);
        let res = b.alloc_id();
        push_op(
            &mut b.body,
            OP_SELECT,
            &[b.ty_u32, res, ge_lim, zero_u32, inc_v],
        );
        res
    } else {
        let is_zero = b.alloc_id();
        push_op(
            &mut b.body,
            OP_IEQUAL,
            &[b.ty_bool, is_zero, old_u32, zero_u32],
        );
        let gt_lim = b.alloc_id();
        push_op(
            &mut b.body,
            OP_UGREATER_THAN,
            &[b.ty_bool, gt_lim, old_u32, limit_u32],
        );
        let wrap = b.alloc_id();
        push_op(
            &mut b.body,
            OP_LOGICAL_OR,
            &[b.ty_bool, wrap, is_zero, gt_lim],
        );
        let dec_v = b.alloc_id();
        push_op(&mut b.body, OP_ISUB, &[b.ty_u32, dec_v, old_u32, one_u32]);
        let res = b.alloc_id();
        push_op(
            &mut b.body,
            OP_SELECT,
            &[b.ty_u32, res, wrap, limit_u32, dec_v],
        );
        res
    };
    let next_val = if elem_ty == b.ty_u32 {
        next_u32
    } else {
        let bc = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[elem_ty, bc, next_u32]);
        bc
    };
    push_op(
        &mut b.body,
        OP_ATOMIC_COMPARE_EXCHANGE,
        &[
            elem_ty, prev_cas, ptr_id, scope_id, sem_id, sem_id, next_val, cur_old,
        ],
    );
    let done = b.alloc_id();
    push_op(
        &mut b.body,
        OP_IEQUAL,
        &[b.ty_bool, done, prev_cas, cur_old],
    );
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[done, merge_lbl, cont_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[cont_lbl]);
    push_op(&mut b.body, OP_BRANCH, &[hdr_lbl]);
    push_op(&mut b.body, OP_LABEL, &[merge_lbl]);
    *cur_label = merge_lbl;
    old_u32
}

/// Emits a bounds-checked store on a fixed-size `Private` or `Workgroup` u32 array.
/// Out-of-bounds indices (`word_index >= word_count`) are dropped without corrupting any element.
fn emit_guarded_array_write(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    var_id: u32,
    word_count: u32,
    storage: u32,
    word_index_id: u32,
    store_val: u32,
) {
    let limit_id = b.const_u32(word_count);
    let in_bounds = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ULESS_THAN,
        &[b.ty_bool, in_bounds, word_index_id, limit_id],
    );
    let then_lbl = b.alloc_id();
    let merge_lbl = b.alloc_id();
    push_op(&mut b.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    push_op(
        &mut b.body,
        OP_BRANCH_CONDITIONAL,
        &[in_bounds, then_lbl, merge_lbl],
    );
    push_op(&mut b.body, OP_LABEL, &[then_lbl]);
    let ptr_elem = b.intern_type(SpvTypeKey::Pointer {
        storage,
        pointee: b.ty_u32,
    });
    let elem_ptr = b.alloc_id();
    push_op(
        &mut b.body,
        OP_ACCESS_CHAIN,
        &[ptr_elem, elem_ptr, var_id, word_index_id],
    );
    push_op(&mut b.body, OP_STORE, &[elem_ptr, store_val]);
    push_op(&mut b.body, OP_BRANCH, &[merge_lbl]);
    push_op(&mut b.body, OP_LABEL, &[merge_lbl]);
    *cur_label = merge_lbl;
}

fn atomic_u32_opcode(op: AtomicOp) -> Option<u16> {
    match op {
        AtomicOp::IAdd => Some(OP_ATOMIC_IADD),
        AtomicOp::UMin => Some(OP_ATOMIC_UMIN),
        AtomicOp::UMax => Some(OP_ATOMIC_UMAX),
        AtomicOp::SMin => Some(OP_ATOMIC_SMIN),
        AtomicOp::SMax => Some(OP_ATOMIC_SMAX),
        AtomicOp::And => Some(OP_ATOMIC_AND),
        AtomicOp::Or => Some(OP_ATOMIC_OR),
        AtomicOp::Xor => Some(OP_ATOMIC_XOR),
        AtomicOp::Exchange => Some(OP_ATOMIC_EXCHANGE),
        AtomicOp::F32Add | AtomicOp::Inc | AtomicOp::Dec => None,
    }
}

fn emit_global_atomic_u32(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    cbuf_binding: u32,
    cbuf_byte_offset: u32,
    byte_offset_id: u32,
    op: AtomicOp,
    val_id: u32,
) -> Result<u32, ShaderError> {
    let access = emit_ssbo_access(b, cbuf_binding, cbuf_byte_offset, byte_offset_id, 1)?;
    let in_bounds = access.in_bounds;
    let scope_id = b.const_u32(SCOPE_DEVICE);
    let sem_id = b.const_u32(SEMANTICS_NONE);

    if let Some(spv_op) = atomic_u32_opcode(op) {
        let (_, ptr_elem) = b.ensure_ssbo_u32_types();
        return Ok(emit_guarded_u32(b, cur_label, in_bounds, |b| {
            let elem_ptr = access.word_ptr(b, ptr_elem);
            let res = b.alloc_id();
            push_op(
                &mut b.body,
                spv_op,
                &[b.ty_u32, res, elem_ptr, scope_id, sem_id, val_id],
            );
            res
        }));
    }

    if matches!(op, AtomicOp::Inc | AtomicOp::Dec) {
        let (_, ptr_elem) = b.ensure_ssbo_u32_types();
        let is_inc = op == AtomicOp::Inc;
        return Ok(emit_guarded_u32_cfg(b, cur_label, in_bounds, |b, cur| {
            let elem_ptr = access.word_ptr(b, ptr_elem);
            emit_atomic_inc_dec_loop(b, cur, b.ty_u32, elem_ptr, scope_id, sem_id, val_id, is_inc)
        }));
    }

    // AtomicOp::F32Add requires VK_EXT_shader_atomic_float::shaderBufferFloat32AtomicAdd.
    if !b.device_caps.supports_buffer_f32_atomic_add {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "SSBO atomic F32 add requires shaderBufferFloat32AtomicAdd",
        });
    }
    b.capabilities
        .enable(SpvCapabilities::ATOMIC_FLOAT32_ADD_EXT);
    let f32_var = b.declare_ssbo_f32_alias(access.binding, access.len);
    let (ptr_block_f32, ptr_elem_f32) = b.ensure_ssbo_f32_types();
    let access = SsboAccess {
        block: emit_ssbo_element_ptr(b, ptr_block_f32, f32_var, access.element),
        ..access
    };
    Ok(emit_guarded_u32(b, cur_label, in_bounds, |b| {
        let elem_ptr = access.word_ptr(b, ptr_elem_f32);
        let val_f32 = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[b.ty_f32, val_f32, val_id]);
        let res_f32 = b.alloc_id();
        push_op(
            &mut b.body,
            OP_ATOMIC_FADD_EXT,
            &[b.ty_f32, res_f32, elem_ptr, scope_id, sem_id, val_f32],
        );
        let bits_u32 = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, bits_u32, res_f32]);
        bits_u32
    }))
}

fn emit_global_cas_u32(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    cbuf_binding: u32,
    cbuf_byte_offset: u32,
    off_id: u32,
    cmp_id: u32,
    val_id: u32,
) -> Result<u32, ShaderError> {
    let access = emit_ssbo_access(b, cbuf_binding, cbuf_byte_offset, off_id, 4)?;
    let in_bounds = access.in_bounds;
    let (_, ptr_elem) = b.ensure_ssbo_u32_types();
    let scope_id = b.const_u32(SCOPE_DEVICE);
    let sem_id = b.const_u32(SEMANTICS_NONE);
    Ok(emit_guarded_u32(b, cur_label, in_bounds, |b| {
        let elem_ptr = access.word_ptr(b, ptr_elem);
        let v = b.alloc_id();
        push_op(
            &mut b.body,
            OP_ATOMIC_COMPARE_EXCHANGE,
            &[
                b.ty_u32, v, elem_ptr, scope_id, sem_id, sem_id, val_id, cmp_id,
            ],
        );
        v
    }))
}

/// Dispatch outcome for [`emit_mem_inst`].
pub(super) enum MemEmitOutcome {
    NotMem,
    HandledVoid,
    HandledValue(u32),
}

fn emit_global_mem_inst(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<MemEmitOutcome, ShaderError> {
    match *inst {
        Inst::LoadGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            access_bytes,
        } => {
            let off_id = lookup_val(byte_offset, val_map)?;
            let (_, ptr_elem) = b.ensure_ssbo_u32_types();
            // A 16-bit read at the last byte of a buffer starts inside it and ends outside: it is out
            // of bounds although its word is not.
            if b.device_caps.supports_robust_buffer_access2 && access_bytes != 2 {
                let ptr = emit_robust_ssbo_word(b, cbuf_binding, cbuf_byte_offset, off_id)?
                    .word_ptr(b, ptr_elem);
                let v = b.alloc_id();
                push_op(&mut b.body, OP_LOAD, &[b.ty_u32, v, ptr]);
                return Ok(MemEmitOutcome::HandledValue(v));
            }
            let access = emit_ssbo_access(
                b,
                cbuf_binding,
                cbuf_byte_offset,
                off_id,
                u32::from(access_bytes),
            )?;
            let res = emit_guarded_u32(b, cur_label, access.in_bounds, |b| {
                let elem_ptr = access.word_ptr(b, ptr_elem);
                let v = b.alloc_id();
                push_op(&mut b.body, OP_LOAD, &[b.ty_u32, v, elem_ptr]);
                v
            });
            Ok(MemEmitOutcome::HandledValue(res))
        }
        Inst::StoreGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            value,
        } => {
            let off_id = lookup_val(byte_offset, val_map)?;
            let val_id = lookup_val(value, val_map)?;
            let access = emit_ssbo_access(b, cbuf_binding, cbuf_byte_offset, off_id, 4)?;
            let (_, ptr_elem) = b.ensure_ssbo_u32_types();
            emit_guarded_void(b, cur_label, access.in_bounds, |b| {
                let elem_ptr = access.word_ptr(b, ptr_elem);
                push_op(&mut b.body, OP_STORE, &[elem_ptr, val_id]);
            });
            Ok(MemEmitOutcome::HandledVoid)
        }
        Inst::AtomicGlobalU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            op,
            value,
        } => {
            let off_id = lookup_val(byte_offset, val_map)?;
            let val_id = lookup_val(value, val_map)?;
            let res = emit_global_atomic_u32(
                b,
                cur_label,
                cbuf_binding,
                cbuf_byte_offset,
                off_id,
                op,
                val_id,
            )?;
            Ok(MemEmitOutcome::HandledValue(res))
        }
        Inst::AtomicGlobalCasU32 {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            cmp,
            swap,
        } => {
            let off_id = lookup_val(byte_offset, val_map)?;
            let cmp_id = lookup_val(cmp, val_map)?;
            let val_id = lookup_val(swap, val_map)?;
            let res = emit_global_cas_u32(
                b,
                cur_label,
                cbuf_binding,
                cbuf_byte_offset,
                off_id,
                cmp_id,
                val_id,
            )?;
            Ok(MemEmitOutcome::HandledValue(res))
        }
        Inst::SsboInBounds {
            cbuf_binding,
            cbuf_byte_offset,
            byte_offset,
            width_bytes,
        } => {
            let off_id = lookup_val(byte_offset, val_map)?;
            let access = emit_ssbo_access(b, cbuf_binding, cbuf_byte_offset, off_id, width_bytes)?;
            Ok(MemEmitOutcome::HandledValue(access.in_bounds))
        }
        Inst::ElementOffset {
            element,
            byte_offset,
        } => {
            // A new id, so that the element can be found from the operand of the access.
            let element = lookup_val(element, val_map)?;
            let byte_offset = lookup_val(byte_offset, val_map)?;
            let id = b.alloc_id();
            push_op(&mut b.body, OP_COPY_OBJECT, &[b.ty_u32, id, byte_offset]);
            b.element_offsets.insert(id, element);
            Ok(MemEmitOutcome::HandledValue(id))
        }
        _ => Ok(MemEmitOutcome::NotMem),
    }
}

fn shared_mem_info(
    b: &SpirvBuilder<'_>,
    word_index: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
    stage_err: &'static str,
) -> Result<(u32, u32, u32), ShaderError> {
    if b.stage != ShaderStage::Compute {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: stage_err,
        });
    }
    let (arr_var, word_count) = b.shared_mem_var.ok_or(ShaderError::InvalidSpirv {
        word_offset: 0,
        reason: "undeclared shared memory array (run collect_resources first)",
    })?;
    let idx_id = lookup_val(word_index, val_map)?;
    Ok((arr_var, word_count, idx_id))
}

fn emit_shared_atomic_inst(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<MemEmitOutcome, ShaderError> {
    match *inst {
        Inst::AtomicSharedU32 {
            word_index,
            op,
            value,
        } => {
            let (arr_var, word_count, idx_id) = shared_mem_info(
                b,
                word_index,
                val_map,
                "shared memory atomic outside Compute stage",
            )?;
            let val_id = lookup_val(value, val_map)?;
            let scope_id = b.const_u32(SCOPE_WORKGROUP);
            let sem_id = b.const_u32(SEMANTICS_NONE);
            if matches!(op, AtomicOp::Inc | AtomicOp::Dec) {
                let is_inc = op == AtomicOp::Inc;
                let res = emit_guarded_array_read_cfg(
                    b,
                    cur_label,
                    arr_var,
                    word_count,
                    STORAGE_WORKGROUP,
                    idx_id,
                    |b, cur, elem_ptr| {
                        emit_atomic_inc_dec_loop(
                            b, cur, b.ty_u32, elem_ptr, scope_id, sem_id, val_id, is_inc,
                        )
                    },
                );
                return Ok(MemEmitOutcome::HandledValue(res));
            }
            let Some(spv_op) = atomic_u32_opcode(op) else {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "shared memory F32 atomic add",
                });
            };
            let res = emit_guarded_array_read(
                b,
                cur_label,
                arr_var,
                word_count,
                STORAGE_WORKGROUP,
                idx_id,
                |b, elem_ptr| {
                    let v = b.alloc_id();
                    push_op(
                        &mut b.body,
                        spv_op,
                        &[b.ty_u32, v, elem_ptr, scope_id, sem_id, val_id],
                    );
                    v
                },
            );
            Ok(MemEmitOutcome::HandledValue(res))
        }
        Inst::AtomicSharedCasU32 {
            word_index,
            cmp,
            swap,
        } => {
            let (arr_var, word_count, idx_id) = shared_mem_info(
                b,
                word_index,
                val_map,
                "shared memory atomic CAS outside Compute stage",
            )?;
            let cmp_id = lookup_val(cmp, val_map)?;
            let swap_id = lookup_val(swap, val_map)?;
            let scope_id = b.const_u32(SCOPE_WORKGROUP);
            let sem_id = b.const_u32(SEMANTICS_NONE);
            let res = emit_guarded_array_read(
                b,
                cur_label,
                arr_var,
                word_count,
                STORAGE_WORKGROUP,
                idx_id,
                |b, elem_ptr| {
                    let v = b.alloc_id();
                    push_op(
                        &mut b.body,
                        OP_ATOMIC_COMPARE_EXCHANGE,
                        &[
                            b.ty_u32, v, elem_ptr, scope_id, sem_id, sem_id, swap_id, cmp_id,
                        ],
                    );
                    v
                },
            );
            Ok(MemEmitOutcome::HandledValue(res))
        }
        _ => Ok(MemEmitOutcome::NotMem),
    }
}

fn emit_local_shared_barrier_inst(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<MemEmitOutcome, ShaderError> {
    match *inst {
        Inst::LoadLocalMemU32 { word_index } => {
            let (arr_var, word_count) = b.local_mem_var.ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared local memory array (run collect_resources first)",
            })?;
            let idx_id = lookup_val(word_index, val_map)?;
            let res = emit_guarded_array_read(
                b,
                cur_label,
                arr_var,
                word_count,
                STORAGE_PRIVATE,
                idx_id,
                |b, elem_ptr| {
                    let v = b.alloc_id();
                    push_op(&mut b.body, OP_LOAD, &[b.ty_u32, v, elem_ptr]);
                    v
                },
            );
            Ok(MemEmitOutcome::HandledValue(res))
        }
        Inst::StoreLocalMemU32 { word_index, value } => {
            let (arr_var, word_count) = b.local_mem_var.ok_or(ShaderError::InvalidSpirv {
                word_offset: 0,
                reason: "undeclared local memory array (run collect_resources first)",
            })?;
            let idx_id = lookup_val(word_index, val_map)?;
            let store_val = lookup_val(value, val_map)?;
            emit_guarded_array_write(
                b,
                cur_label,
                arr_var,
                word_count,
                STORAGE_PRIVATE,
                idx_id,
                store_val,
            );
            Ok(MemEmitOutcome::HandledVoid)
        }
        Inst::LoadSharedU32 { word_index } => {
            let (arr_var, word_count, idx_id) = shared_mem_info(
                b,
                word_index,
                val_map,
                "shared memory load outside Compute stage",
            )?;
            let res = if has_spare_shared_word(word_count) {
                emit_shared_word_or_zero(b, arr_var, word_count, idx_id)
            } else {
                emit_guarded_array_read(
                    b,
                    cur_label,
                    arr_var,
                    word_count,
                    STORAGE_WORKGROUP,
                    idx_id,
                    |b, elem_ptr| {
                        let v = b.alloc_id();
                        push_op(&mut b.body, OP_LOAD, &[b.ty_u32, v, elem_ptr]);
                        v
                    },
                )
            };
            Ok(MemEmitOutcome::HandledValue(res))
        }
        Inst::StoreSharedU32 { word_index, value } => {
            let (arr_var, word_count, idx_id) = shared_mem_info(
                b,
                word_index,
                val_map,
                "shared memory store outside Compute stage",
            )?;
            let store_val = lookup_val(value, val_map)?;
            emit_guarded_array_write(
                b,
                cur_label,
                arr_var,
                word_count,
                STORAGE_WORKGROUP,
                idx_id,
                store_val,
            );
            Ok(MemEmitOutcome::HandledVoid)
        }
        Inst::ControlBarrier => {
            if !matches!(
                b.stage,
                ShaderStage::Compute
                    | ShaderStage::TessControl
                    | ShaderStage::Task
                    | ShaderStage::Mesh
            ) {
                return Err(ShaderError::UnsupportedFeature {
                    offset: 0,
                    detail: "control barrier outside Compute or TessControl stage",
                });
            }
            let exec_scope = b.const_u32(SCOPE_WORKGROUP);
            let (mem_scope_val, sem_val) = if b.stage == ShaderStage::TessControl {
                // VUID-StandaloneSpirv-ExecutionModel-07320: TessellationControl under GLSL450
                // memory model must use Invocation memory scope (not Workgroup) with None semantics.
                (SCOPE_INVOCATION, SEMANTICS_NONE)
            } else {
                (SCOPE_WORKGROUP, SEMANTICS_ACQ_REL_WORKGROUP)
            };
            let mem_scope = b.const_u32(mem_scope_val);
            let sem = b.const_u32(sem_val);
            push_op(
                &mut b.body,
                OP_CONTROL_BARRIER,
                &[exec_scope, mem_scope, sem],
            );
            Ok(MemEmitOutcome::HandledVoid)
        }
        Inst::MemoryBarrier(scope) => {
            let (spv_scope, spv_sem) = match scope {
                BarrierScope::Workgroup => (SCOPE_WORKGROUP, SEMANTICS_ACQ_REL_WORKGROUP),
                BarrierScope::Device => (SCOPE_DEVICE, SEMANTICS_ACQ_REL_ALL),
            };
            let scope_id = b.const_u32(spv_scope);
            let sem_id = b.const_u32(spv_sem);
            push_op(&mut b.body, OP_MEMORY_BARRIER, &[scope_id, sem_id]);
            Ok(MemEmitOutcome::HandledVoid)
        }
        _ => emit_shared_atomic_inst(b, cur_label, inst, val_map),
    }
}

fn emit_storage_image_coords(
    b: &mut SpirvBuilder<'_>,
    dim: StorageImageDim,
    coords: [ValueId; 3],
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<u32, ShaderError> {
    let ty_i32 = b.ty_i32();
    let count = dim.coord_components();
    let mut comps = [0u32; 3];
    for (dst, &c) in comps.iter_mut().zip(coords.iter()).take(count as usize) {
        let raw_u = lookup_val(c, val_map)?;
        let as_i = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[ty_i32, as_i, raw_u]);
        *dst = as_i;
    }
    if count == 1 {
        return Ok(comps[0]);
    }
    let vec_ty = b.intern_type(SpvTypeKey::Vector {
        elem: ty_i32,
        count,
    });
    let vec_id = b.alloc_id();
    if count == 2 {
        push_op(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[vec_ty, vec_id, comps[0], comps[1]],
        );
    } else {
        push_op(
            &mut b.body,
            OP_COMPOSITE_CONSTRUCT,
            &[vec_ty, vec_id, comps[0], comps[1], comps[2]],
        );
    }
    Ok(vec_id)
}

fn emit_storage_image_inst(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<MemEmitOutcome, ShaderError> {
    match *inst {
        Inst::ImageRead {
            handle,
            dim,
            format,
            coords,
        } => {
            let (var_id, img_ty) = b.storage_image(handle, dim, format)?;
            let img_val = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[img_ty, img_val, var_id]);
            let coord_id = emit_storage_image_coords(b, dim, coords, val_map)?;
            let raw_ty = if format.is_float() {
                b.ty_vec4_f32
            } else if format.is_signed_int() {
                let ty_i32 = b.ty_i32();
                b.intern_type(SpvTypeKey::Vector {
                    elem: ty_i32,
                    count: 4,
                })
            } else {
                b.ty_vec4_u32
            };
            let read_id = b.alloc_id();
            push_op(
                &mut b.body,
                OP_IMAGE_READ,
                &[raw_ty, read_id, img_val, coord_id],
            );
            let out_id = if raw_ty == b.ty_vec4_f32 {
                read_id
            } else {
                let bc = b.alloc_id();
                push_op(&mut b.body, OP_BITCAST, &[b.ty_vec4_f32, bc, read_id]);
                bc
            };
            Ok(MemEmitOutcome::HandledValue(out_id))
        }
        Inst::ImageWrite {
            handle,
            dim,
            format,
            coords,
            data,
        } => {
            let (var_id, img_ty) = b.storage_image(handle, dim, format)?;
            let img_val = b.alloc_id();
            push_op(&mut b.body, OP_LOAD, &[img_ty, img_val, var_id]);
            let coord_id = emit_storage_image_coords(b, dim, coords, val_map)?;
            let (elem_ty, vec_ty) = if format.is_float() {
                (b.ty_f32, b.ty_vec4_f32)
            } else if format.is_signed_int() {
                let ty_i32 = b.ty_i32();
                let v4i = b.intern_type(SpvTypeKey::Vector {
                    elem: ty_i32,
                    count: 4,
                });
                (ty_i32, v4i)
            } else {
                (b.ty_u32, b.ty_vec4_u32)
            };
            let mut lanes = [0u32; 4];
            for (dst, &d) in lanes.iter_mut().zip(data.iter()) {
                let raw_u = lookup_val(d, val_map)?;
                *dst = if elem_ty == b.ty_u32 {
                    raw_u
                } else {
                    let bc = b.alloc_id();
                    push_op(&mut b.body, OP_BITCAST, &[elem_ty, bc, raw_u]);
                    bc
                };
            }
            let texel = b.alloc_id();
            push_op(
                &mut b.body,
                OP_COMPOSITE_CONSTRUCT,
                &[vec_ty, texel, lanes[0], lanes[1], lanes[2], lanes[3]],
            );
            push_op(&mut b.body, OP_IMAGE_WRITE, &[img_val, coord_id, texel]);
            Ok(MemEmitOutcome::HandledVoid)
        }
        Inst::ImageAtomicU32 {
            handle,
            dim,
            format,
            coords,
            op,
            value,
        } => {
            let view = StorageImageView {
                handle,
                dim,
                format,
            };
            emit_storage_image_atomic(b, cur_label, view, coords, op, value, val_map)
        }
        _ => Ok(MemEmitOutcome::NotMem),
    }
}

fn emit_storage_image_atomic(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    view: StorageImageView,
    coords: [ValueId; 3],
    op: AtomicOp,
    value: ValueId,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<MemEmitOutcome, ShaderError> {
    let (var_id, _) = b.storage_image(view.handle, view.dim, view.format)?;
    let StorageImageView { dim, format, .. } = view;
    let coord_id = emit_storage_image_coords(b, dim, coords, val_map)?;
    let elem_ty = if format.is_signed_int() {
        b.ty_i32()
    } else {
        b.ty_u32
    };
    let ptr_ty = b.intern_type(SpvTypeKey::Pointer {
        storage: STORAGE_IMAGE,
        pointee: elem_ty,
    });
    let sample_0 = b.const_u32(0);
    let texel_ptr = b.alloc_id();
    push_op(
        &mut b.body,
        OP_IMAGE_TEXEL_POINTER,
        &[ptr_ty, texel_ptr, var_id, coord_id, sample_0],
    );
    let raw_val = lookup_val(value, val_map)?;
    let scope_id = b.const_u32(SCOPE_DEVICE);
    let sem_id = b.const_u32(SEMANTICS_NONE);
    if matches!(op, AtomicOp::Inc | AtomicOp::Dec) {
        let res_u32 = emit_atomic_inc_dec_loop(
            b,
            cur_label,
            elem_ty,
            texel_ptr,
            scope_id,
            sem_id,
            raw_val,
            op == AtomicOp::Inc,
        );
        return Ok(MemEmitOutcome::HandledValue(res_u32));
    }
    let op_val = if elem_ty == b.ty_u32 {
        raw_val
    } else {
        let bc = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[elem_ty, bc, raw_val]);
        bc
    };
    let spv_op = match op {
        AtomicOp::IAdd => OP_ATOMIC_IADD,
        AtomicOp::SMin => OP_ATOMIC_SMIN,
        AtomicOp::UMin => OP_ATOMIC_UMIN,
        AtomicOp::SMax => OP_ATOMIC_SMAX,
        AtomicOp::UMax => OP_ATOMIC_UMAX,
        AtomicOp::And => OP_ATOMIC_AND,
        AtomicOp::Or => OP_ATOMIC_OR,
        AtomicOp::Xor => OP_ATOMIC_XOR,
        AtomicOp::Exchange => OP_ATOMIC_EXCHANGE,
        AtomicOp::F32Add | AtomicOp::Inc | AtomicOp::Dec => {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "SUATOM F32Add not supported",
            });
        }
    };
    let res_raw = b.alloc_id();
    push_op(
        &mut b.body,
        spv_op,
        &[elem_ty, res_raw, texel_ptr, scope_id, sem_id, op_val],
    );
    let res_u32 = if elem_ty == b.ty_u32 {
        res_raw
    } else {
        let bc = b.alloc_id();
        push_op(&mut b.body, OP_BITCAST, &[b.ty_u32, bc, res_raw]);
        bc
    };
    Ok(MemEmitOutcome::HandledValue(res_u32))
}

/// Emits SPIR-V for global/local/shared memory, storage image, atomic, and barrier IR instructions.
pub(super) fn emit_mem_inst(
    b: &mut SpirvBuilder<'_>,
    cur_label: &mut u32,
    inst: &Inst,
    val_map: &BTreeMap<ValueId, u32>,
) -> Result<MemEmitOutcome, ShaderError> {
    match emit_global_mem_inst(b, cur_label, inst, val_map)? {
        MemEmitOutcome::NotMem => {
            match emit_local_shared_barrier_inst(b, cur_label, inst, val_map)? {
                MemEmitOutcome::NotMem => emit_storage_image_inst(b, cur_label, inst, val_map),
                handled => Ok(handled),
            }
        }
        handled => Ok(handled),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::spirv::emit::emit_spirv_with_config;
    use crate::backend::spirv::validate::validate_spirv_structure;
    use crate::contract::{DeviceCaps, TranslateConfig};
    use crate::header::MaxwellHeader;
    use crate::ir::{IrPassBudget, IrProgram, IrType, collect_resources};
    use crate::translate_maxwell_parts;

    fn pack_words(words: &[u64]) -> Vec<u8> {
        let mut out = Vec::new();
        for chunk in words.chunks(3) {
            out.extend_from_slice(&0u64.to_le_bytes());
            for &w in chunk {
                out.extend_from_slice(&w.to_le_bytes());
            }
            for _ in chunk.len()..3 {
                out.extend_from_slice(&0x50B0_0000_0007_0F00u64.to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn emit_mem_global_atomics_f32_gate_and_sub_alignment_mask() {
        let pred_pt: u64 = 7 << 16;
        let ldc64_r0 = (0xEF90u64 << 48) | (5u64 << 48) | pred_pt | (0x18u64 << 20) | (255u64 << 8);
        let mov_r2_1 = (0x0100u64 << 48) | pred_pt | (0xFu64 << 12) | (1u64 << 20) | 2;
        let red_0 = 0xEBF9_0000_0007_0002u64;
        let red_4 = 0xEBF9_0000_4007_0002u64;
        let ldg_r3 = (0xEED0u64 << 48) | (4u64 << 48) | (1u64 << 45) | pred_pt | (8u64 << 20) | 3;
        let stg_r3 = (0xEED8u64 << 48) | (4u64 << 48) | (1u64 << 45) | pred_pt | (12u64 << 20) | 3;
        let atom_cas =
            (0xEEF0u64 << 48) | (1u64 << 48) | pred_pt | (16u64 << 28) | (2u64 << 20) | 5;
        let exit = (0xE300u64 << 48) | pred_pt | 0x0F;
        let code = pack_words(&[
            ldc64_r0, mov_r2_1, red_0, red_4, ldg_r3, stg_r3, atom_cas, exit,
        ]);
        let hdr =
            MaxwellHeader::parse(&MaxwellHeader::synthetic_fragment(&[], 0xF, false)).unwrap();

        let count_op = |words: &[u32], target_op: u16| -> usize {
            let mut n = 0usize;
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xFFFF) as u16;
                if op == target_op {
                    n += 1;
                }
                i += wc.max(1);
            }
            n
        };
        let has_decorate = |words: &[u32], dec: u32| -> bool {
            let mut i = 5usize;
            while i < words.len() {
                let wc = (words[i] >> 16) as usize;
                let op = (words[i] & 0xFFFF) as u16;
                if op == OP_DECORATE && wc >= 3 && words[i + 2] == dec {
                    return true;
                }
                i += wc.max(1);
            }
            false
        };

        let mut cfg16 = TranslateConfig::default();
        cfg16.device_caps.min_storage_buffer_offset_align = 16;
        let res16 = translate_maxwell_parts(&hdr, &code, &cfg16).unwrap();
        assert!(res16.resources.uses_ssbo_writes);
        assert_eq!(res16.resources.ssbos.len(), 1);
        assert_eq!(res16.resources.ssbos[0].min_byte_range, 20);
        assert!(res16.spirv.contains(&15)); // align_mask = 16 - 1
        assert!(validate_spirv_structure(&res16.spirv).is_ok());
        assert_eq!(count_op(&res16.spirv, OP_STORE), 5); // 4 FS color outputs + 1 STG
        assert_eq!(count_op(&res16.spirv, OP_ATOMIC_IADD), 2);
        assert_eq!(count_op(&res16.spirv, OP_ATOMIC_COMPARE_EXCHANGE), 1);
        assert_eq!(count_op(&res16.spirv, 29), 1); // OP_TYPE_RUNTIME_ARRAY (u32 SSBO)
        assert_eq!(count_op(&res16.spirv, OP_ARRAY_LENGTH), 5); // RED x2 + LDG + STG + ATOM.CAS
        assert_eq!(count_op(&res16.spirv, OP_UGREATER_THAN_EQUAL), 5);
        assert_eq!(count_op(&res16.spirv, OP_SELECTION_MERGE), 5);
        assert!(!has_decorate(&res16.spirv, DEC_NON_WRITABLE));

        // Multi-word LDG.64 + STG.64 emit Inst::SsboInBounds with width=8 (OpArrayLength + guard).
        let ldg64 = (0xEED0u64 << 48) | (5u64 << 48) | (1u64 << 45) | pred_pt | (4u64 << 20) | 4;
        let stg64 = (0xEED8u64 << 48) | (5u64 << 48) | (1u64 << 45) | pred_pt | (4u64 << 20) | 4;
        let mw_code = pack_words(&[ldc64_r0, ldg64, stg64, exit]);
        let mw_res = translate_maxwell_parts(&hdr, &mw_code, &cfg16).unwrap();
        assert!(validate_spirv_structure(&mw_res.spirv).is_ok());
        assert_eq!(count_op(&mw_res.spirv, OP_ARRAY_LENGTH), 6); // 1 SsboInBounds + 2 lanes each x2
        assert!(mw_res.spirv.contains(&8)); // width_bytes = 8 constant

        // Read-only SSBO (LDG only) sets NonWritable, !uses_ssbo_writes, and cbuf_byte_offset=0x18 -> (1, 2).
        let ro_code = pack_words(&[ldc64_r0, ldg_r3, exit]);
        let ro_res = translate_maxwell_parts(&hdr, &ro_code, &cfg16).unwrap();
        assert!(!ro_res.resources.uses_ssbo_writes);
        assert_eq!(ro_res.resources.ssbos.len(), 1);
        assert!(!ro_res.resources.ssbos[0].writable);
        assert_eq!(ro_res.resources.ssbos[0].min_byte_range, 12);
        assert!(has_decorate(&ro_res.spirv, DEC_NON_WRITABLE));
        let mut const_u32_map = BTreeMap::new();
        let mut idx = 5usize;
        let mut cbuf_chain_1_2_count = 0usize;
        while idx < ro_res.spirv.len() {
            let wc = (ro_res.spirv[idx] >> 16) as usize;
            let op = (ro_res.spirv[idx] & 0xFFFF) as u16;
            if op == 43 && wc == 4 {
                const_u32_map.insert(ro_res.spirv[idx + 2], ro_res.spirv[idx + 3]);
            } else if op == OP_ACCESS_CHAIN && wc == 7 {
                let v_idx = const_u32_map.get(&ro_res.spirv[idx + 5]).copied();
                let c_idx = const_u32_map.get(&ro_res.spirv[idx + 6]).copied();
                if v_idx == Some(1) && c_idx == Some(2) {
                    cbuf_chain_1_2_count += 1;
                }
            }
            idx += wc.max(1);
        }
        assert_eq!(
            cbuf_chain_1_2_count, 2,
            "both LDC.64 low word and emit_ssbo_word_index must access cbuf vec_idx=1, comp_idx=2"
        );

        let mut cfg256 = TranslateConfig::default();
        cfg256.device_caps.min_storage_buffer_offset_align = 256;
        let res256 = translate_maxwell_parts(&hdr, &code, &cfg256).unwrap();
        assert_ne!(res16.cache_key, res256.cache_key);
        assert_ne!(res16.spirv, res256.spirv);
        assert!(res256.spirv.contains(&255)); // align_mask = 256 - 1

        // F32 atomic add gate: fails closed without cap, succeeds with cap + extension.
        let red_f32 = (0xEBF8u64 << 48) | (1u64 << 48) | (3u64 << 20) | pred_pt | 2;
        let f32_code = pack_words(&[ldc64_r0, mov_r2_1, red_f32, exit]);
        assert!(matches!(
            translate_maxwell_parts(&hdr, &f32_code, &cfg16),
            Err(ShaderError::UnsupportedFeature { .. })
        ));
        let mut cfg_f32 = cfg16;
        cfg_f32.device_caps.supports_buffer_f32_atomic_add = true;
        let f32_res = translate_maxwell_parts(&hdr, &f32_code, &cfg_f32).unwrap();
        assert!(validate_spirv_structure(&f32_res.spirv).is_ok());
        assert_eq!(count_op(&f32_res.spirv, OP_ATOMIC_FADD_EXT), 1);
        assert_eq!(count_op(&f32_res.spirv, 29), 2); // u32 + f32 OP_TYPE_RUNTIME_ARRAY
        let mut ssbo_var_ids = Vec::new();
        let mut j = 5usize;
        while j < f32_res.spirv.len() {
            let wc = (f32_res.spirv[j] >> 16) as usize;
            let op = (f32_res.spirv[j] & 0xFFFF) as u16;
            if op == OP_VARIABLE && wc >= 4 && f32_res.spirv[j + 3] == STORAGE_STORAGE_BUFFER {
                assert!(f32_res.spirv[j + 1] > 1);
                assert!(f32_res.spirv[j + 2] > 1);
                ssbo_var_ids.push(f32_res.spirv[j + 2]);
            }
            j += wc.max(1);
        }
        assert_eq!(ssbo_var_ids.len(), 2);
        assert_ne!(ssbo_var_ids[0], ssbo_var_ids[1]);
    }

    #[test]
    fn emit_mem_local_shared_barriers_and_stage_guards() {
        let pred_pt: u64 = 7 << 16;
        let mov_r2 = (0x0100u64 << 48) | pred_pt | (0xFu64 << 12) | (42u64 << 20) | 2;
        let stl = (0xEF50u64 << 48) | (4u64 << 48) | pred_pt | (4u64 << 20) | (255u64 << 8) | 2;
        let ldl = (0xEF40u64 << 48) | (4u64 << 48) | pred_pt | (4u64 << 20) | (255u64 << 8);
        let shared_st = (0xEF58u64 << 48) | (4u64 << 48) | pred_pt | (255u64 << 8) | 2;
        let shared_ld = (0xEF48u64 << 48) | (4u64 << 48) | pred_pt | (255u64 << 8) | 3;
        let atoms_add =
            (0xEC00u64 << 48) | pred_pt | (1u64 << 30) | (2u64 << 20) | (255u64 << 8) | 4;
        let bar_sync = (0xF0A8u64 << 48) | (0x80u64 << 32) | (1u64 << 43) | (1u64 << 44) | pred_pt;
        let membar_cta = (0xEF98u64 << 48) | pred_pt;
        let membar_gl = (0xEF98u64 << 48) | pred_pt | (1u64 << 8);
        let exit = (0xE300u64 << 48) | pred_pt | 0x0F;

        let comp_hdr = MaxwellHeader {
            stage: ShaderStage::Compute,
            ..MaxwellHeader::parse(&MaxwellHeader::synthetic_vertex(&[], 0, &[])).unwrap()
        };
        let comp_code = pack_words(&[
            mov_r2, stl, ldl, shared_st, bar_sync, membar_cta, shared_ld, atoms_add, membar_gl,
            exit,
        ]);
        let cfg = TranslateConfig::default();
        let res = translate_maxwell_parts(&comp_hdr, &comp_code, &cfg).unwrap();
        assert!(res.resources.local_mem_words > 0);
        assert!(res.resources.shared_mem_words > 0);
        assert!(validate_spirv_structure(&res.spirv).is_ok());

        let (mut stores, mut uless_ops, mut sel_merges, mut ctrl_bars, mut mem_bars) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        let mut idx = 5usize;
        while idx < res.spirv.len() {
            let wc = (res.spirv[idx] >> 16) as usize;
            let op = (res.spirv[idx] & 0xFFFF) as u16;
            match op {
                OP_STORE => stores += 1,
                OP_ULESS_THAN => uless_ops += 1,
                OP_SELECTION_MERGE => sel_merges += 1,
                OP_CONTROL_BARRIER => ctrl_bars += 1,
                OP_MEMORY_BARRIER => mem_bars += 1,
                _ => {}
            }
            idx += wc.max(1);
        }
        assert!(stores >= 2, "expected STL + STS OpStore");
        assert!(
            uless_ops >= 5,
            "expected OOB OpULessThan guards on STL/LDL/STS/LDS/ATOMS"
        );
        assert_eq!(
            sel_merges, 4,
            "STL, LDL, STS and ATOMS are guarded; LDS reads a spare word instead"
        );
        assert_eq!(ctrl_bars, 1, "expected BAR OpControlBarrier");
        assert_eq!(
            mem_bars, 2,
            "expected MEMBAR.CTA + MEMBAR.GL OpMemoryBarrier"
        );

        let dummy_prog = IrProgram::new(ShaderStage::Compute);
        let mut b = SpirvBuilder::new(&dummy_prog, &cfg, DeviceCaps::default());
        b.declare_local_mem(0);
        assert!(b.local_mem_var.is_none());
        b.declare_local_mem(16);
        let first_local = b.local_mem_var;
        assert!(first_local.is_some());
        b.declare_local_mem(32);
        assert_eq!(b.local_mem_var, first_local);
        b.declare_shared_mem(0);
        assert!(b.shared_mem_var.is_none());
        b.declare_shared_mem(16);
        let first_shared = b.shared_mem_var;
        assert!(first_shared.is_some());
        b.declare_shared_mem(32);
        assert_eq!(b.shared_mem_var, first_shared);

        // Shared memory / ControlBarrier outside Compute must fail closed in emitter too.
        let mut bad_prog = IrProgram::new(ShaderStage::Fragment);
        let blk = bad_prog.new_block();
        let idx = bad_prog.emit(blk, Some(IrType::U32), Inst::ConstU32(0));
        let _ = bad_prog.emit(
            blk,
            Some(IrType::U32),
            Inst::LoadSharedU32 { word_index: idx },
        );
        bad_prog.emit(blk, None, Inst::Return);
        let mut budget = IrPassBudget::new(1024);
        collect_resources(&mut bad_prog, &mut budget).unwrap();
        assert!(matches!(
            emit_spirv_with_config(&bad_prog, &DeviceCaps::default(), &cfg),
            Err(ShaderError::UnsupportedFeature { .. })
        ));

        // Direct IR test for Inst::AtomicSharedCasU32 (emits OpAtomicCompareExchange).
        let mut cas_prog = IrProgram::new(ShaderStage::Compute);
        let cb = cas_prog.new_block();
        let c0 = cas_prog.emit(cb, Some(IrType::U32), Inst::ConstU32(0));
        let c1 = cas_prog.emit(cb, Some(IrType::U32), Inst::ConstU32(1));
        cas_prog.emit(
            cb,
            Some(IrType::U32),
            Inst::AtomicSharedCasU32 {
                word_index: c0,
                cmp: c0,
                swap: c1,
            },
        );
        cas_prog.emit(cb, None, Inst::Return);
        collect_resources(&mut cas_prog, &mut budget).unwrap();
        let cas_spv = emit_spirv_with_config(&cas_prog, &DeviceCaps::default(), &cfg).unwrap();
        assert!(validate_spirv_structure(&cas_spv).is_ok());
        let mut found_cas = false;
        let mut i = 5usize;
        while i < cas_spv.len() {
            let wc = (cas_spv[i] >> 16) as usize;
            if (cas_spv[i] & 0xFFFF) as u16 == OP_ATOMIC_COMPARE_EXCHANGE {
                found_cas = true;
            }
            i += wc.max(1);
        }
        assert!(
            found_cas,
            "expected OpAtomicCompareExchange for AtomicSharedCasU32"
        );
    }

    #[test]
    fn emit_mem_subword_ldg_width_and_standalone_ssbo_in_bounds() {
        let cfg = TranslateConfig::default();
        let mut budget = IrPassBudget::new(1024);

        // Standalone Inst::SsboInBounds passes collect_resources + emit_spirv + validate_spirv_structure.
        let mut p_ib = IrProgram::new(ShaderStage::Fragment);
        let blk = p_ib.new_block();
        let off = p_ib.emit(blk, Some(IrType::U32), Inst::ConstU32(4));
        p_ib.emit(
            blk,
            Some(IrType::U1),
            Inst::SsboInBounds {
                cbuf_binding: 0,
                cbuf_byte_offset: 0x0C,
                byte_offset: off,
                width_bytes: 8,
            },
        );
        p_ib.emit(blk, None, Inst::Return);
        collect_resources(&mut p_ib, &mut budget).unwrap();
        let spv_ib = emit_spirv_with_config(&p_ib, &DeviceCaps::default(), &cfg).unwrap();
        assert!(validate_spirv_structure(&spv_ib).is_ok());

        // Sub-word LoadGlobalU32 (access_bytes = 1 and 2) produces distinct SPIR-V from access_bytes = 4.
        let emit_width = |access_bytes: u8| -> Vec<u32> {
            let mut p = IrProgram::new(ShaderStage::Fragment);
            let b = p.new_block();
            let o = p.emit(b, Some(IrType::U32), Inst::ConstU32(0));
            p.emit(
                b,
                Some(IrType::U32),
                Inst::LoadGlobalU32 {
                    cbuf_binding: 0,
                    cbuf_byte_offset: 0,
                    byte_offset: o,
                    access_bytes,
                },
            );
            p.emit(b, None, Inst::Return);
            let mut bgt = IrPassBudget::new(1024);
            collect_resources(&mut p, &mut bgt).unwrap();
            let words = emit_spirv_with_config(&p, &DeviceCaps::default(), &cfg).unwrap();
            assert!(validate_spirv_structure(&words).is_ok());
            words
        };
        let spv_1 = emit_width(1);
        let spv_2 = emit_width(2);
        let spv_4 = emit_width(4);
        assert_ne!(spv_1, spv_4);
        assert_ne!(spv_2, spv_4);
        assert_ne!(spv_1, spv_2);
    }
}
