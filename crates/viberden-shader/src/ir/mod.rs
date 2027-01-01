//! Ampere-superset pure SSA IR (`docs/architecture.md` §8.3).

mod array_reach;
pub mod pass;
mod pointer_table;

pub use pass::{
    IrPassBudget, IrPassWatchdog, MAX_LOCAL_MEM_WORDS, MAX_SHARED_MEM_WORDS, MemoCache,
    WatchdogReport, collect_resources, trace_cbuf_origin, trace_unique_cbuf_origin,
};
pub use pointer_table::{PointerTable, TablePart};

use std::collections::BTreeMap;

use crate::contract::{
    GeometryInputTopology, GeometryOutputTopology, ShaderStage, TessellationDomain,
    TessellationSpacing, TessellationWinding,
};
use crate::header::PixelImap;
use crate::mesh::MeshInfo;

/// Value types in the Ampere-superset SSA IR.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrType {
    U1,
    U32,
    F32,
    U64,
    Vec4F32,
}

/// Dense SSA value identifier within an [`IrProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ValueId(pub u32);

/// Dense basic-block identifier within an [`IrProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BlockId(pub u32);

/// Dense function-scope local variable identifier within an [`IrProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LocalId(pub u32);

/// Function-scope mutable local variable (`OpVariable Function`) declared in entry block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LocalVar {
    pub id: LocalId,
    pub ty: IrType,
}

/// Logical shader attribute slot and scalar component (`0..4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum AttrId {
    /// Built-in clip-space position (`gl_Position` / `gl_FragCoord`), component `0..4`.
    Position(u8),
    /// Built-in vertex point diameter (`gl_PointSize`, Maxwell offset `0x06C`).
    PointSize,
    /// Built-in fragment point sprite coordinate (`gl_PointCoord`, `0 = S/x`, `1 = T/y`, `0x2E0`/`0x2E4`).
    PointCoord(u8),
    /// Generic vertex/varying attribute `(location: 0..32, component: 0..4)`.
    Generic(u8, u8),
    /// Fragment color attachment `(render_target: 0..8, component: 0..4)`.
    ColorTarget(u8, u8),
    /// Built-in fragment depth output (`gl_FragDepth`, Maxwell SPH `ps.omap.depth`).
    FragDepth,
    /// Built-in fragment sample mask output (`gl_SampleMask[0]`, Maxwell SPH `ps.omap.sample_mask`).
    SampleMask,
    /// Built-in clip distance (`gl_ClipDistance[0..8]`, Maxwell `0x2C0..=0x2DC`).
    ClipDistance(u8),
    /// Built-in render target array layer (`gl_Layer`, Maxwell `0x064`, 32-bit integer).
    Layer,
    /// Built-in viewport array index (`gl_ViewportIndex`, Maxwell `0x068`, 32-bit integer).
    ViewportIndex,
    /// Built-in primitive ID (`gl_PrimitiveID`, Maxwell `0x060`, 32-bit integer; GS/FS input, GS output).
    PrimitiveId,
    /// Built-in tessellation outer level (`gl_TessLevelOuter[0..4]`, Maxwell `ALD.P`/`AST.P` `0x00..=0x0C`).
    TessLevelOuter(u8),
    /// Built-in tessellation inner level (`gl_TessLevelInner[0..2]`, Maxwell `ALD.P`/`AST.P` `0x10..=0x14`).
    TessLevelInner(u8),
    /// Built-in tessellation evaluation coordinate (`gl_TessCoord.x/y`, Maxwell `ALD` `0x2F0`/`0x2F4`).
    TessCoord(u8),
    /// Per-patch generic attribute (`slot: 0..30`, `component: 0..4`, `ALD.P`/`AST.P` `0x18..`).
    PatchGeneric(u8, u8),
}

/// Built-in integer system value (`ALD` system attributes and `S2R` special registers).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum SysVal {
    /// Vertex index (`ALD` `0x2FC` -> SPIR-V `BuiltIn VertexIndex`).
    VertexIndex,
    /// Guest instance ID (`ALD` `0x2F8` -> SPIR-V `InstanceIndex - BaseInstance` plus the
    /// `DRAW_INSTANCE_OFFSET_PUSH_CONSTANT` of the draw).
    InstanceIndex,
    /// Subgroup lane index (`S2R SR_LANEID` -> SPIR-V `BuiltIn SubgroupLocalInvocationId`).
    SubgroupLocalInvocationId,
    /// Which of the 2x2 pixels of its quad this one is, column in bit 0 and row in bit 1
    /// (`BuiltIn FragCoord`), for hosts without subgroup operations in fragment shaders.
    QuadLane,
    /// Subgroup lane equal mask (`S2R SR_EQMASK` -> SPIR-V `BuiltIn SubgroupEqMask`).
    SubgroupEqMask,
    /// Subgroup lane less-than mask (`S2R SR_LTMASK` -> SPIR-V `BuiltIn SubgroupLtMask`).
    SubgroupLtMask,
    /// Subgroup lane less-than-or-equal mask (`S2R SR_LEMASK` -> SPIR-V `BuiltIn SubgroupLeMask`).
    SubgroupLeMask,
    /// Subgroup lane greater-than mask (`S2R SR_GTMASK` -> SPIR-V `BuiltIn SubgroupGtMask`).
    SubgroupGtMask,
    /// Subgroup lane greater-than-or-equal mask (`S2R SR_GEMASK` -> SPIR-V `BuiltIn SubgroupGeMask`).
    SubgroupGeMask,
    /// Compute local invocation ID component (`S2R SR_TID_X/Y/Z` -> `BuiltIn LocalInvocationId`, `0..3`).
    LocalInvocationId(u8),
    /// Workgroup ID component (`S2R SR_CTAID_X/Y/Z` -> `BuiltIn WorkgroupId`, `0..3`).
    WorkgroupId(u8),
    /// Invocation ID (`S2R SR_INVOCATION_ID = 17` -> `BuiltIn InvocationId`, TCS/GS).
    InvocationId,
    /// Fragment front-facing (`ALD 0x3FC` -> `BuiltIn FrontFacing`, `-1` / `0`).
    FrontFacing,
    /// Fragment sample ID (`PIXLD MyIndex` -> `BuiltIn SampleId` + `Capability SampleRateShading`).
    SampleId,
    /// Fragment helper invocation (`S2R SR_THREAD_KILL = 19` -> `BuiltIn HelperInvocation`, `-1` / `0`).
    HelperInvocation,
    /// Tessellation patch vertices in (`S2R SR_INVOCATION_INFO = 29` -> `BuiltIn PatchVertices`).
    PatchVertices,
}

/// Comparison predicate for `CmpF32` and `CmpU32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Global/shared atomic operation kind (`ATOM`, `RED`, `ATOMS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AtomicOp {
    IAdd,
    SMin,
    UMin,
    SMax,
    UMax,
    And,
    Or,
    Xor,
    Exchange,
    F32Add,
    Inc,
    Dec,
}

/// Memory barrier scope (`MEMBAR.CTA` vs `MEMBAR.GL`/`MEMBAR.SYS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BarrierScope {
    Workgroup,
    Device,
}

/// Subgroup vote predicate reduction (`VOTE.ALL`/`ANY`/`EQ`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VoteOp {
    All,
    Any,
    Eq,
}

/// Subgroup shuffle addressing mode (`SHFL.IDX`/`UP`/`DOWN`/`BFLY`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShuffleMode {
    Idx,
    Up,
    Down,
    Bfly,
}

/// Storage image descriptor handle (`SULD`/`SUST`/`SUATOM`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StorageImageHandle {
    /// `None` for bound surface (`bound_offset * 4`); `Some(bank)` for bindless cbuf bank.
    pub cbuf_binding: Option<u32>,
    pub cbuf_byte_offset: u32,
}

/// Storage image dimensionality (`SULD`/`SUST`/`SUATOM` bits `[35:33]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StorageImageDim {
    Dim1D,
    Buffer1D,
    Array1D,
    Dim2D,
    Array2D,
    Dim3D,
}

impl StorageImageDim {
    /// SPIR-V `Dim` operand (`0=1D, 1=2D, 2=3D, 5=Buffer`).
    #[must_use]
    pub const fn spirv_dim(self) -> u32 {
        match self {
            Self::Dim1D | Self::Array1D => 0,
            Self::Dim2D | Self::Array2D => 1,
            Self::Dim3D => 2,
            Self::Buffer1D => 5,
        }
    }

    #[must_use]
    pub const fn is_arrayed(self) -> bool {
        matches!(self, Self::Array1D | Self::Array2D)
    }

    #[must_use]
    pub const fn coord_components(self) -> u32 {
        match self {
            Self::Dim1D | Self::Buffer1D => 1,
            Self::Array1D | Self::Dim2D => 2,
            Self::Array2D | Self::Dim3D => 3,
        }
    }
}

/// Storage image SPIR-V `ImageFormat` for `OpTypeImage(..., Sampled=2, ImageFormat)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum StorageImageFormat {
    Unknown,
    R8ui,
    R8i,
    R16ui,
    R16i,
    R32ui,
    R32i,
    Rg32ui,
    Rgba32ui,
    R32f,
    Rgba16f,
    Rgba32f,
    Rgba8,
}

impl StorageImageFormat {
    /// SPIR-V 1.3 `ImageFormat` word value.
    #[must_use]
    pub const fn spirv_format(self) -> u32 {
        match self {
            Self::Unknown => 0,
            Self::Rgba32f => 1,
            Self::Rgba16f => 2,
            Self::R32f => 3,
            Self::Rgba8 => 4,
            Self::R32i => 24,
            Self::R16i => 28,
            Self::R8i => 29,
            Self::Rgba32ui => 30,
            Self::R32ui => 33,
            Self::Rg32ui => 35,
            Self::R16ui => 38,
            Self::R8ui => 39,
        }
    }

    /// True if SPIR-V 1.3 requires `Capability StorageImageExtendedFormats` (49).
    #[must_use]
    pub const fn needs_extended_formats(self) -> bool {
        matches!(
            self,
            Self::R8ui | Self::R8i | Self::R16ui | Self::R16i | Self::Rg32ui
        )
    }

    /// True if `OpTypeImage` sampled type is `f32` (false = integer `u32`/`i32`).
    #[must_use]
    pub const fn is_float(self) -> bool {
        matches!(
            self,
            Self::Unknown | Self::R32f | Self::Rgba16f | Self::Rgba32f | Self::Rgba8
        )
    }

    /// True if `OpTypeImage` sampled type is signed `i32`.
    #[must_use]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::R8i | Self::R16i | Self::R32i)
    }
}

/// A storage image as one kind of access sees it.
///
/// The same descriptor may have more than one: Unreal Engine programs read the texels of a buffer
/// as integers and write them in the format of the descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct StorageImageView {
    pub(crate) handle: StorageImageHandle,
    pub(crate) dim: StorageImageDim,
    pub(crate) format: StorageImageFormat,
}

/// Resolved storage image binding summary (`DescriptorSet 0`, `STORAGE_IMAGE_BINDING_BASE..256`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct StorageImageBinding {
    pub binding: u32,
    pub handle: StorageImageHandle,
    pub dim: StorageImageDim,
    pub format: StorageImageFormat,
    pub readable: bool,
    pub writable: bool,
}

/// Proven upper bound on bytes written relative to an SSBO's guest base pointer.
///
/// When `bounded` is `true`, every store or atomic to this SSBO across all invocations of a
/// compute dispatch writes strictly within
/// `[0, const_end + sum(local_stride[i] * (block[i] - 1)) + sum(group_stride[i] * (grid[i] - 1)))`.
/// When `bounded` is `false`, the write reach is unproven and callers must treat the full bound
/// range as conservatively dirty.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SsboWriteExtent {
    pub bounded: bool,
    pub const_end: u32,
    pub local_stride: [u32; 3],
    pub group_stride: [u32; 3],
}

impl SsboWriteExtent {
    /// Resolves the proven byte reach above the guest base pointer for a dispatch with `block`
    /// (`cta_thread_dim`) and optional `grid` (`cta_raster_dim`; `None` for indirect dispatches).
    /// Returns `None` when unproven, zero-dimensioned, missing a needed grid, or on `u64` overflow.
    #[must_use]
    pub fn resolve_bytes(self, block: [u32; 3], grid: Option<[u32; 3]>) -> Option<u64> {
        if !self.bounded {
            return None;
        }
        let mut total = u64::from(self.const_end);
        for axis in 0..3usize {
            let b_dim = *block.get(axis)?;
            if b_dim == 0 {
                return None;
            }
            let l_stride = u64::from(*self.local_stride.get(axis)?);
            if l_stride > 0 {
                let prod = l_stride.checked_mul(u64::from(b_dim.saturating_sub(1)))?;
                total = total.checked_add(prod)?;
            }
            let g_stride = u64::from(*self.group_stride.get(axis)?);
            if g_stride > 0 {
                let g_arr = grid?;
                let g_dim = *g_arr.get(axis)?;
                if g_dim == 0 {
                    return None;
                }
                let prod = g_stride.checked_mul(u64::from(g_dim.saturating_sub(1)))?;
                total = total.checked_add(prod)?;
            }
        }
        Some(total)
    }

    /// The bytes above the guest base pointer that every invocation of a draw stays within. `None`
    /// when what the program writes depends on which invocation it is: a draw has no `block` or
    /// `grid` to resolve that with.
    #[must_use]
    pub fn of_any_invocation(self) -> Option<u64> {
        let same = self.local_stride == [0; 3] && self.group_stride == [0; 3];
        (self.bounded && same).then_some(u64::from(self.const_end))
    }

    /// Combines two write extents for the same SSBO by taking the component-wise maximum;
    /// if either side is unproven, the result is unproven.
    #[must_use]
    pub const fn merge(self, other: Self) -> Self {
        if !self.bounded || !other.bounded {
            return Self {
                bounded: false,
                const_end: 0,
                local_stride: [0; 3],
                group_stride: [0; 3],
            };
        }
        Self {
            bounded: true,
            const_end: if self.const_end >= other.const_end {
                self.const_end
            } else {
                other.const_end
            },
            local_stride: [
                if self.local_stride[0] >= other.local_stride[0] {
                    self.local_stride[0]
                } else {
                    other.local_stride[0]
                },
                if self.local_stride[1] >= other.local_stride[1] {
                    self.local_stride[1]
                } else {
                    other.local_stride[1]
                },
                if self.local_stride[2] >= other.local_stride[2] {
                    self.local_stride[2]
                } else {
                    other.local_stride[2]
                },
            ],
            group_stride: [
                if self.group_stride[0] >= other.group_stride[0] {
                    self.group_stride[0]
                } else {
                    other.group_stride[0]
                },
                if self.group_stride[1] >= other.group_stride[1] {
                    self.group_stride[1]
                } else {
                    other.group_stride[1]
                },
                if self.group_stride[2] >= other.group_stride[2] {
                    self.group_stride[2]
                } else {
                    other.group_stride[2]
                },
            ],
        }
    }
}

/// Resolved SSBO binding summary (`Model (a)`, `docs/architecture.md` §8.3.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SsboBinding {
    /// Assigned Vulkan `Binding` in `DescriptorSet 0` (`ssbo_descriptor_binding(stage, slot)`).
    pub binding: u32,
    /// Guest Maxwell constant buffer bank holding the SSBO base address (`0..18`).
    pub cbuf_binding: u32,
    /// Byte offset of the base address within `cbuf_binding`, a table entry
    /// ([`split_table_entry`]) or a [`PointerTable`].
    pub cbuf_byte_offset: u32,
    /// True when any instruction writes (`STG`/`ATOM`/`ATOMCAS`/`RED`) to this SSBO.
    pub writable: bool,
    /// Minimum byte range accessed above the base address (4-byte aligned, `>= 4`).
    ///
    /// For [`TablePart::Memory`], the most that is accessed above each pointer, and zero when that
    /// is not known.
    pub min_byte_range: u32,
    /// Proven upper bound on bytes written relative to the guest base pointer (when `writable`).
    pub write_extent: SsboWriteExtent,
    /// The pointer array this buffer is an element of, bound as one array of descriptors
    /// ([`split_array_binding`](crate::contract::split_array_binding)). It holds every array of the
    /// program that shares elements with it ([`PointerArray::index_of`]).
    ///
    /// The shader may never use the element, so its pointer can be anything: past the end of the
    /// constant buffer or not an address at all.
    pub array: Option<PointerArray>,
    /// The guest's driver writes the size of the buffer in the word after its address.
    pub size_follows: bool,
}

/// Pure SSA IR instruction (Ampere superset).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Inst {
    ConstU32(u32),
    /// IEEE-754 `f32` bit pattern stored as `u32` for deterministic `Eq`/`Hash`.
    ConstF32(u32),
    ConstBool(bool),
    LoadAttr {
        attr: AttrId,
    },
    /// Per-vertex Geometry shader attribute load (`ALD` with vertex index register).
    LoadAttrVertex {
        attr: AttrId,
        vertex: ValueId,
    },
    /// Indexed generic attribute load (`ALD`/`IPA` with non-`RZ` index register).
    LoadAttrIndexed {
        byte_offset: ValueId,
        vertex: Option<ValueId>,
        /// Bitmask of active generic slots (`0..32`) declared in the Maxwell SPH.
        active_slot_mask: u32,
    },
    StoreAttr {
        attr: AttrId,
        value: ValueId,
    },
    /// Per-vertex Tessellation Control shader attribute store (`AST` with vertex index register).
    StoreAttrVertex {
        attr: AttrId,
        vertex: ValueId,
        value: ValueId,
    },
    /// Geometry shader vertex emission (`OUT.EMIT` -> SPIR-V `OpEmitVertex`).
    EmitVertex,
    /// Geometry shader primitive termination (`OUT.CUT` -> SPIR-V `OpEndPrimitive`).
    EndPrimitive,
    LoadCbuf {
        binding: u32,
        byte_offset: u32,
    },
    /// Dynamically indexed constant buffer load (`LDC Rd, c[binding][Ra + imm]`), returning `U32`.
    LoadCbufDynamic {
        binding: u32,
        byte_offset: ValueId,
    },
    LoadSysVal(SysVal),
    /// Samples a 2D combined image sampler with implicit LOD (`TEX`/`TEX_b`/`TEXS`), returning `Vec4F32`.
    SampleTex2d {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        coord_u: ValueId,
        coord_v: ValueId,
    },
    /// Fetches a texel from a 2D image by integer coordinates and LOD (`TLD`/`TLD_b`/`TLDS`), returning `Vec4F32`.
    FetchTex2d {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        coord_x: ValueId,
        coord_y: ValueId,
        lod: ValueId,
    },
    /// Explicit-gradient 2D texture sample (`TXD`/`TXD_b` -> `OpImageSampleExplicitLod` with `Grad`).
    SampleTex2dGrad {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        coord_u: ValueId,
        coord_v: ValueId,
        ddx_x: ValueId,
        ddx_y: ValueId,
        ddy_x: ValueId,
        ddy_y: ValueId,
    },
    /// Queries 2D texture width (`component = 0`) or height (`component = 1`) at `lod` (`TXQ`/`TXQ_b` -> `OpImageQuerySizeLod`).
    QueryTex2dSize {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        lod: ValueId,
        component: u8,
    },
    /// Queries texture mipmap level count (`TXQ`/`TXQ_b` -> `OpImageQueryLevels`).
    QueryTex2dLevels {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
    },
    /// General texture sample (`TEXS` extended modes, `TEX`/`TEX_b` with LOD/bias/dref/aoffi/targets).
    /// Result is `IrType::F32` when `dref.is_some()`, otherwise `IrType::Vec4F32`.
    SampleTex {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        target: TexTarget,
        /// An array without a layer here, as in the other instructions, is read at its first one.
        coords: [Option<ValueId>; 4],
        lod: TexLodMode,
        dref: Option<ValueId>,
        offset: [Option<ValueId>; 3],
    },
    /// General integer-coordinate texture fetch (`TLD`/`TLD_b`/`TLDS` for 1D/2D/Array2D/2DMS/3D/etc.).
    FetchTex {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        target: TexTarget,
        coords: [Option<ValueId>; 4],
        lod: ValueId,
        sample_index: Option<ValueId>,
        offset: [Option<ValueId>; 3],
    },
    /// Texture gather (`TLD4`/`TLD4_b`/`TLD4S`, color or shadow `dref`); always returns `IrType::Vec4F32`.
    GatherTex {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        target: TexTarget,
        coords: [Option<ValueId>; 4],
        component: u8,
        dref: Option<ValueId>,
        offset: [Option<ValueId>; 3],
    },
    /// Texture gather with 4x2 `PTP` constant offsets (`TLD4.PTP` -> `OpImageGather` with `ConstOffsets`).
    GatherTexPtp {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        target: TexTarget,
        coords: [Option<ValueId>; 4],
        component: u8,
        dref: Option<ValueId>,
        ptp_offsets: [[i32; 2]; 4],
    },
    /// Queries texture mipmap LOD (`TMML`/`TMML_b` -> `OpImageQueryLod`), returning `Vec4F32` `(lod_x, lod_y, 0, 0)`.
    QueryTexLod {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        target: TexTarget,
        coords: [Option<ValueId>; 4],
    },
    /// Explicit-gradient texture sample (`TXD`/`TXD_b` for 1D/Array1D/2D/Array2D/3D/Cube + aoffi).
    SampleTexGrad {
        cbuf_binding: Option<u32>,
        cbuf_byte_offset: u32,
        /// Raw bindless handle (`tic | tsc << 20`) read through the global texture heap when the
        /// handle is not one constant buffer word; `cbuf_binding`/`cbuf_byte_offset` are unused then.
        heap_handle: Option<ValueId>,
        target: TexTarget,
        coords: [Option<ValueId>; 4],
        ddx: [Option<ValueId>; 3],
        ddy: [Option<ValueId>; 3],
        offset: [Option<ValueId>; 3],
    },
    /// Extracts a scalar `F32` component (`0..4`) from a `Vec4F32` value (`OpCompositeExtract`).
    Vec4ExtractF32 {
        vec: ValueId,
        component: u8,
    },
    FAdd(ValueId, ValueId),
    FMul(ValueId, ValueId),
    FDiv(ValueId, ValueId),
    FFma(ValueId, ValueId, ValueId),
    FNeg(ValueId),
    FAbs(ValueId),
    FSqrt(ValueId),
    /// Right pixel of the row in this quad minus the left one (`OpDPdxFine`, fragment only).
    FDdxFine(ValueId),
    /// Bottom pixel of the column in this quad minus the top one (`OpDPdyFine`, fragment only).
    FDdyFine(ValueId),
    FInvSqrt(ValueId),
    FSin(ValueId),
    FCos(ValueId),
    FExp2(ValueId),
    FLog2(ValueId),
    FMin(ValueId, ValueId),
    FMax(ValueId, ValueId),
    FRoundEven(ValueId),
    FFloor(ValueId),
    FCeil(ValueId),
    FTrunc(ValueId),
    IAdd(ValueId, ValueId),
    ISub(ValueId, ValueId),
    IMul(ValueId, ValueId),
    UMulHi(ValueId, ValueId),
    SMulHi(ValueId, ValueId),
    SMin(ValueId, ValueId),
    SMax(ValueId, ValueId),
    UMin(ValueId, ValueId),
    UMax(ValueId, ValueId),
    SAbs(ValueId),
    Shl(ValueId, ValueId),
    ShrU(ValueId, ValueId),
    ShrS(ValueId, ValueId),
    BitFieldExtract {
        base: ValueId,
        offset: ValueId,
        count: ValueId,
        signed: bool,
    },
    BitFieldInsert {
        base: ValueId,
        insert: ValueId,
        offset: ValueId,
        count: ValueId,
    },
    ConvertSToF(ValueId),
    ConvertUToF(ValueId),
    ConvertFToS(ValueId),
    ConvertFToU(ValueId),
    /// Packs two `F32` values (`lo`, `hi`) into a `U32` containing two IEEE-754 binary16 halves (`PackHalf2x16`).
    PackHalf2x16(ValueId, ValueId),
    /// Unpacks the low (`high == false`) or high (`high == true`) IEEE-754 binary16 half of a `U32` into `F32` (`UnpackHalf2x16`).
    UnpackHalf2x16 {
        packed: ValueId,
        high: bool,
    },
    BitAnd(ValueId, ValueId),
    BitOr(ValueId, ValueId),
    BitXor(ValueId, ValueId),
    BitNot(ValueId),
    BitReverse(ValueId),
    BitCount(ValueId),
    FindUMsb(ValueId),
    FindSMsb(ValueId),
    LogicalNot(ValueId),
    LogicalAnd(ValueId, ValueId),
    LogicalOr(ValueId, ValueId),
    LogicalXor(ValueId, ValueId),
    Select {
        cond: ValueId,
        if_true: ValueId,
        if_false: ValueId,
        ty: IrType,
    },
    CmpF32 {
        op: CmpOp,
        ordered: bool,
        lhs: ValueId,
        rhs: ValueId,
    },
    CmpU32 {
        op: CmpOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
    },
    BitcastU32ToF32(ValueId),
    BitcastF32ToU32(ValueId),
    /// SSA join node merging predecessor values at a CFG merge block (`OpPhi`).
    Phi {
        ty: IrType,
        incoming: Vec<(BlockId, ValueId)>,
    },
    /// Loads the current value of a function-scope [`LocalVar`].
    LoadLocal(LocalId),
    /// Stores `value` into a function-scope [`LocalVar`].
    StoreLocal {
        local: LocalId,
        value: ValueId,
    },
    /// Subgroup predicate vote (`VOTE.ALL`/`ANY`/`EQ` -> `OpGroupNonUniformAll`/`Any`/`AllEqual`).
    SubgroupVote {
        op: VoteOp,
        pred: ValueId,
    },
    /// Subgroup 32-lane predicate ballot (`VOTE` -> `OpGroupNonUniformBallot`, 32-bit lane mask).
    SubgroupBallot {
        pred: ValueId,
    },
    /// Subgroup value shuffle (`SHFL.IDX`/`UP`/`DOWN`/`BFLY` -> `OpGroupNonUniformShuffle*`).
    SubgroupShuffle {
        mode: ShuffleMode,
        value: ValueId,
        lane_or_delta: ValueId,
    },
    /// Ampere warp-level `HMMA.1688` / `HMMA.16816` FP16 matrix multiply-accumulate.
    ///
    /// Returns `IrType::Vec4F32`: when `dst_f32` is true, holds the 4 FP32 accumulators;
    /// when `dst_f32` is false, lanes `0..2` hold the two packed `FP16x2` `u32` words bitcast to `f32`.
    TensorMulAdd168 {
        a: [ValueId; 4],
        b: [ValueId; 2],
        c: [ValueId; 4],
        depth: u8,
        src_c_f32: bool,
        dst_f32: bool,
    },
    /// Fragment discard (`KIL` -> SPIR-V `OpKill`; block terminator).
    Discard,
    /// Unconditional branch to `BlockId` (block terminator).
    Branch(BlockId),
    /// Structured conditional branch with explicit SPIR-V merge target (block terminator).
    CondBranch {
        cond: ValueId,
        true_block: BlockId,
        false_block: BlockId,
        merge_block: BlockId,
    },
    /// Structured loop header branch (`OpLoopMerge` + `OpBranchConditional`; block terminator).
    LoopCondBranch {
        cond: ValueId,
        body_block: BlockId,
        merge_block: BlockId,
        continue_block: BlockId,
    },
    /// Structured unconditional loop header (`OpLoopMerge` + `OpBranch`; block terminator).
    LoopBranch {
        body_block: BlockId,
        merge_block: BlockId,
        continue_block: BlockId,
    },
    /// Structured multi-way switch (`OpSelectionMerge` + `OpSwitch`; block terminator).
    Switch {
        selector: ValueId,
        default_block: BlockId,
        merge_block: BlockId,
        targets: Vec<(u32, BlockId)>,
    },
    /// Function return (block terminator).
    Return,
    /// Unreachable block terminator (`OpUnreachable`).
    Unreachable,
    /// Global SSBO load (`LDG`, Model `(a)` resolved to cbuf base + dynamic byte offset).
    /// `access_bytes` is the real guest width (`1` for U8/S8, `2` for U16/S16, `4` for B32/lane).
    LoadGlobalU32 {
        cbuf_binding: u32,
        cbuf_byte_offset: u32,
        byte_offset: ValueId,
        access_bytes: u8,
    },
    /// `byte_offset` in the buffer that the array element at the constant buffer offset `element`
    /// points to.
    ///
    /// The offset operand of an access whose `cbuf_byte_offset` is a [`PointerArray`] must be one of
    /// these. Its bytes count from where the buffer is bound: the pointer rounded down to
    /// `DeviceCaps::effective_ssbo_offset_align`.
    ElementOffset {
        element: ValueId,
        byte_offset: ValueId,
    },
    /// Global SSBO 32-bit store (`STG`, Model `(a)` resolved to cbuf base + dynamic byte offset).
    StoreGlobalU32 {
        cbuf_binding: u32,
        cbuf_byte_offset: u32,
        byte_offset: ValueId,
        value: ValueId,
    },
    /// Global SSBO 32-bit atomic RMW (`ATOM` / `RED`, always side-effecting).
    AtomicGlobalU32 {
        cbuf_binding: u32,
        cbuf_byte_offset: u32,
        byte_offset: ValueId,
        op: AtomicOp,
        value: ValueId,
    },
    /// Global SSBO 32-bit atomic compare-and-swap (`ATOM.CAS`).
    AtomicGlobalCasU32 {
        cbuf_binding: u32,
        cbuf_byte_offset: u32,
        byte_offset: ValueId,
        cmp: ValueId,
        swap: ValueId,
    },
    /// Per-thread local memory 32-bit load (`LDL`).
    LoadLocalMemU32 {
        word_index: ValueId,
    },
    /// Per-thread local memory 32-bit store (`STL`).
    StoreLocalMemU32 {
        word_index: ValueId,
        value: ValueId,
    },
    /// Workgroup shared memory 32-bit load (`LDS`).
    LoadSharedU32 {
        word_index: ValueId,
    },
    /// Workgroup shared memory 32-bit store (`STS`).
    StoreSharedU32 {
        word_index: ValueId,
        value: ValueId,
    },
    /// Workgroup shared memory 32-bit atomic RMW (`ATOMS`).
    AtomicSharedU32 {
        word_index: ValueId,
        op: AtomicOp,
        value: ValueId,
    },
    /// Workgroup shared memory 32-bit atomic compare-and-swap (`ATOMS.CAS`).
    AtomicSharedCasU32 {
        word_index: ValueId,
        cmp: ValueId,
        swap: ValueId,
    },
    /// Word of the stage buffer input region of a task or mesh program (`ISBERD.ATTR`).
    LoadIsbeInput {
        byte_address: ValueId,
    },
    /// Word of the stage buffer output region the program itself writes (`ISBERD.ATTR.O`).
    LoadIsbeOutput {
        byte_address: ValueId,
    },
    /// Word of the task payload or of the mesh attribute region (`ISBEWR.ATTR.O`).
    StoreIsbeAttr {
        byte_address: ValueId,
        value: ValueId,
    },
    /// Write to the mesh map region (`ISBEWR.O`): one byte, or four when `word`, where
    /// `byte_address` names the highest of them.
    StoreIsbeMap {
        byte_address: ValueId,
        value: ValueId,
        word: bool,
    },
    /// Workgroup execution + memory barrier (`BAR.SYNC` -> `OpControlBarrier`).
    ControlBarrier,
    /// Memory-only barrier (`MEMBAR` -> `OpMemoryBarrier`).
    MemoryBarrier(BarrierScope),
    /// Full-width SSBO bounds predicate (`eff = byte_offset + sub_off`, no prefix wrap,
    /// `width_bytes <= physical_bytes`, and `eff <= physical_bytes - width_bytes`; `#249/#253`).
    SsboInBounds {
        cbuf_binding: u32,
        cbuf_byte_offset: u32,
        byte_offset: ValueId,
        width_bytes: u32,
    },
    /// Storage image read (`SULD.P` / `SULD.D` -> `OpImageRead`, result bitcast to `Vec4F32`).
    ImageRead {
        handle: StorageImageHandle,
        dim: StorageImageDim,
        format: StorageImageFormat,
        coords: [ValueId; 3],
    },
    /// Storage image write (`SUST.P` / `SUST.D` -> `OpImageWrite`, 4 raw 32-bit lane values).
    ImageWrite {
        handle: StorageImageHandle,
        dim: StorageImageDim,
        format: StorageImageFormat,
        coords: [ValueId; 3],
        data: [ValueId; 4],
    },
    /// Storage image 32-bit atomic RMW (`SUATOM` -> `OpImageTexelPointer` + `OpAtomic*`).
    ImageAtomicU32 {
        handle: StorageImageHandle,
        dim: StorageImageDim,
        format: StorageImageFormat,
        coords: [ValueId; 3],
        op: AtomicOp,
        value: ValueId,
    },
}

impl Inst {
    /// Returns true if this instruction terminates a basic block.
    #[must_use]
    pub const fn is_terminator(&self) -> bool {
        matches!(
            self,
            Self::Discard
                | Self::Branch(_)
                | Self::CondBranch { .. }
                | Self::LoopCondBranch { .. }
                | Self::LoopBranch { .. }
                | Self::Switch { .. }
                | Self::Return
                | Self::Unreachable
        )
    }

    /// The blocks that may run right after a block that ends with this instruction.
    pub(crate) fn next_blocks(&self) -> Vec<BlockId> {
        match self {
            Self::Branch(next)
            | Self::LoopBranch {
                body_block: next, ..
            } => vec![*next],
            Self::CondBranch {
                true_block: first,
                false_block: second,
                ..
            }
            | Self::LoopCondBranch {
                body_block: first,
                merge_block: second,
                ..
            } => vec![*first, *second],
            Self::Switch {
                default_block,
                targets,
                ..
            } => targets
                .iter()
                .map(|&(_, block)| block)
                .chain([*default_block])
                .collect(),
            _ => Vec::new(),
        }
    }
}

/// One SSA instruction node with its assigned [`ValueId`] and optional result [`IrType`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstNode {
    pub id: ValueId,
    pub ty: Option<IrType>,
    pub inst: Inst,
}

/// Basic block containing a linear list of SSA [`InstNode`]s ending in a terminator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    pub id: BlockId,
    pub insts: Vec<InstNode>,
}

/// Base Vulkan `Binding` index for 2D combined image samplers in `DescriptorSet 0` (§8.3.1).
///
/// Kept disjoint from UBO (`0..32`) and SSBO (`32..96`) ranges.
pub const TEXTURE_2D_BINDING_BASE: u32 = crate::contract::COMBINED_IMAGE_SAMPLER_BINDING_BASE;

/// Constant buffer binding usage summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CbufBinding {
    /// Guest Maxwell constant buffer slot (`0..18`).
    pub binding: u32,
    /// Assigned Vulkan `Binding` in `DescriptorSet 0` (`cbuf_descriptor_binding(stage, binding)`).
    pub descriptor_binding: u32,
    pub max_byte_offset: u32,
}

impl CbufBinding {
    /// Whether the shader can read any byte of the buffer, so that a draw has to bind all of it.
    #[must_use]
    pub const fn reads_whole_buffer(&self) -> bool {
        self.max_byte_offset >= DYNAMIC_CBUF_MAX_BYTE_OFFSET
    }
}

/// Descriptor set of the bindless texture heap (Vibeden `Info::BINDLESS_HEAP_SET`).
pub const BINDLESS_HEAP_SET: u32 = 1;
/// Heap binding holding the sampler array (one per TSC index).
pub const BINDLESS_HEAP_SAMPLER_BINDING: u32 = 0;
/// Sampled images per heap binding. One place holds a descriptor however many slots of the guest's
/// pool repeat it.
pub const BINDLESS_HEAP_TEXTURE_COUNT: u32 = 32768;
/// Heap binding of the storage buffer with the place of each slot of the guest's pool, one `u32`
/// for each. Its last word is the place of every slot past the end of the pool.
pub const BINDLESS_HEAP_PLACES_BINDING: u32 = 8;
/// Slots of the guest's pool that a handle can name.
pub const TEXTURE_POOL_SLOTS: u32 = 1 << 20;
/// Samplers in the heap (TSC indices `0..4096`, Vibeden `BINDLESS_SAMPLER_COUNT`).
pub const BINDLESS_HEAP_SAMPLER_COUNT: u32 = 4096;
/// Every target the heap holds, in binding order (`heap_binding` `1..=7`).
pub const BINDLESS_HEAP_TARGETS: [TexTarget; 7] = [
    TexTarget::Color1D,
    TexTarget::Color2D,
    TexTarget::Color3D,
    TexTarget::ColorCube,
    TexTarget::ColorArray1D,
    TexTarget::ColorArray2D,
    TexTarget::ColorArrayCube,
];

/// Texture dimensionality / target type for Maxwell texture operations and SPIR-V `OpTypeImage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum TexTarget {
    Color1D,
    ColorArray1D,
    #[default]
    Color2D,
    ColorArray2D,
    Color2DMs,
    ColorArray2DMs,
    Color3D,
    ColorCube,
    ColorArrayCube,
}

impl TexTarget {
    /// Binding of this target's sampled-image array in the bindless texture heap
    /// (`DescriptorSet 1`; binding `0` holds the samplers), or `None` for targets the heap does
    /// not hold (multisampled).
    #[must_use]
    pub const fn heap_binding(self) -> Option<u32> {
        match self {
            Self::Color1D => Some(1),
            Self::Color2D => Some(2),
            Self::Color3D => Some(3),
            Self::ColorCube => Some(4),
            Self::ColorArray1D => Some(5),
            Self::ColorArray2D => Some(6),
            Self::ColorArrayCube => Some(7),
            Self::Color2DMs | Self::ColorArray2DMs => None,
        }
    }

    /// SPIR-V `Dim` operand (`0=1D, 1=2D, 2=3D, 3=Cube`).
    #[must_use]
    pub const fn spirv_dim(self) -> u32 {
        match self {
            Self::Color1D | Self::ColorArray1D => 0,
            Self::Color2D | Self::ColorArray2D | Self::Color2DMs | Self::ColorArray2DMs => 1,
            Self::Color3D => 2,
            Self::ColorCube | Self::ColorArrayCube => 3,
        }
    }

    /// True when the SPIR-V `OpTypeImage` `Arrayed` operand is `1`.
    #[must_use]
    pub const fn is_arrayed(self) -> bool {
        matches!(
            self,
            Self::ColorArray1D | Self::ColorArray2D | Self::ColorArray2DMs | Self::ColorArrayCube
        )
    }

    /// The array of such images, of which this one is the first layer.
    #[must_use]
    pub const fn in_array(self) -> Option<Self> {
        match self {
            Self::Color1D => Some(Self::ColorArray1D),
            Self::Color2D => Some(Self::ColorArray2D),
            Self::Color2DMs => Some(Self::ColorArray2DMs),
            Self::ColorCube => Some(Self::ColorArrayCube),
            _ => None,
        }
    }

    /// True when the shader names the sample it reads.
    #[must_use]
    pub const fn is_ms(self) -> bool {
        matches!(self, Self::Color2DMs | Self::ColorArray2DMs)
    }

    /// The target the host binds: a multisampled texture is the grid of its samples, one texel
    /// each (`TranslateConfig::tex_sample_grid`).
    #[must_use]
    pub const fn on_sample_grid(self) -> Self {
        match self {
            Self::Color2DMs => Self::Color2D,
            Self::ColorArray2DMs => Self::ColorArray2D,
            other => other,
        }
    }

    /// Number of spatial coordinate components (excluding array layer): `1`, `2`, or `3`.
    #[must_use]
    pub const fn spatial_dims(self) -> u8 {
        match self {
            Self::Color1D | Self::ColorArray1D => 1,
            Self::Color2D | Self::ColorArray2D | Self::Color2DMs | Self::ColorArray2DMs => 2,
            Self::Color3D | Self::ColorCube | Self::ColorArrayCube => 3,
        }
    }

    /// Total coordinate vector length (spatial + optional array layer): `1..=4`.
    #[must_use]
    pub const fn coord_components(self) -> u8 {
        match self {
            Self::Color1D => 1,
            Self::ColorArray1D | Self::Color2D | Self::Color2DMs => 2,
            Self::ColorArray2D | Self::ColorArray2DMs | Self::Color3D | Self::ColorCube => 3,
            Self::ColorArrayCube => 4,
        }
    }
}

/// Names a storage buffer whose address is not in a constant buffer but in a table: the entry
/// `entry_offset` bytes past the address held by `c[bank][holder_offset]`.
///
/// The result takes the place of the constant buffer offset in every storage buffer access and in
/// [`SsboBinding`]. `None` if an offset is unaligned or does not fit (table past 256 KiB).
#[must_use]
pub const fn pack_table_entry(holder_offset: u32, entry_offset: u32) -> Option<u32> {
    if holder_offset > 0xFFFC || entry_offset >= 0x3_FFFC || (holder_offset | entry_offset) & 3 != 0
    {
        return None;
    }
    Some(((entry_offset >> 2).saturating_add(1) << 16) | holder_offset)
}

/// Splits the pointer location of a storage buffer into the constant buffer offset and, when the
/// address is an entry of a table, the offset of the entry ([`pack_table_entry`]).
///
/// For a [`PointerTable`], the constant buffer offset is that of the buffer with the table.
#[must_use]
pub const fn split_table_entry(pointer_offset: u32) -> (u32, Option<u32>) {
    if let Some((table, _)) = PointerTable::unpack(pointer_offset) {
        return (table.holder, None);
    }
    match pointer_offset >> 16 {
        0 => (pointer_offset, None),
        entry => (pointer_offset & 0xFFFF, Some(entry.saturating_sub(1) << 2)),
    }
}

/// Pointer that a shader takes from an array in a constant buffer with a run-time index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PointerArray {
    /// Constant buffer offset of element zero.
    pub first: u32,
    /// Bytes between elements.
    pub stride: u32,
    /// `None` when the element is the pointer. Otherwise the element leads to a table, and the
    /// pointer is the table entry at this offset ([`pack_table_entry`]).
    pub entry: Option<u32>,
}

impl PointerArray {
    /// Elements a shader can reach with an index of the run time. The real bound is not in the
    /// shader; an index past this one reads zero, as it does past the end of the constant buffer.
    pub const MAX_LEN: u32 = 16;

    /// Where the pointer of each of the first `len` elements is, as in
    /// [`SsboBinding::cbuf_byte_offset`].
    pub fn locations(self, len: u32) -> impl Iterator<Item = u32> {
        (0..len)
            .map_while(move |i| self.first.checked_add(i.checked_mul(self.stride)?))
            .take_while(|&element| element <= 0xFFF8)
            .map_while(move |element| match self.entry {
                None => Some(element),
                Some(entry) => pack_table_entry(element, entry),
            })
    }

    /// Index in this array of element zero of `other`, when all of `other` can be in it.
    #[must_use]
    pub const fn index_of(self, other: Self) -> Option<u32> {
        let same_entry = match (self.entry, other.entry) {
            (None, None) => true,
            (Some(a), Some(b)) => a == b,
            _ => false,
        };
        if !same_entry || self.stride != other.stride {
            return None;
        }
        match other.first.checked_sub(self.first) {
            // No quotient for a stride of zero.
            Some(bytes) if bytes.is_multiple_of(self.stride) => bytes.checked_div(self.stride),
            _ => None,
        }
    }

    /// Packs the array to take the place of a constant buffer offset in the instructions.
    ///
    /// Bit 0 tells it from [`pack_table_entry`]. `None` if an offset is unaligned or does not fit.
    #[must_use]
    pub const fn pack(self) -> Option<u32> {
        let entry = match self.entry {
            None => 0,
            Some(entry) if entry.is_multiple_of(4) && entry <= 0x3F8 => {
                (entry >> 2).saturating_add(1)
            }
            Some(_) => return None,
        };
        if self.first > 0xFFFC
            || self.first & 3 != 0
            || self.stride == 0
            || self.stride > 0x7F8
            || self.stride & 7 != 0
        {
            return None;
        }
        Some(entry << 24 | (self.stride >> 3) << 16 | self.first | 1)
    }

    /// The array in a location made by [`Self::pack`].
    #[must_use]
    pub const fn unpack(location: u32) -> Option<Self> {
        if location & 1 == 0 {
            return None;
        }
        Some(Self {
            first: location & 0xFFFC,
            stride: (location >> 16 & 0xFF) << 3,
            entry: match location >> 24 {
                0 => None,
                entry => Some(entry.saturating_sub(1) << 2),
            },
        })
    }
}

/// Location of the low word of an address, from the location of its high word.
#[must_use]
pub const fn low_word_location(high: u32) -> Option<u32> {
    const fn low_word(high: u32) -> Option<u32> {
        match high.checked_sub(4) {
            Some(low) if low.is_multiple_of(8) => Some(low),
            _ => None,
        }
    }
    if let Some(array) = PointerArray::unpack(high) {
        let (first, entry) = match array.entry {
            None => match low_word(array.first) {
                Some(first) => (first, None),
                None => return None,
            },
            Some(entry) => match low_word(entry) {
                Some(entry) => (array.first, Some(entry)),
                None => return None,
            },
        };
        return PointerArray {
            first,
            stride: array.stride,
            entry,
        }
        .pack();
    }
    match split_table_entry(high) {
        (offset, None) => low_word(offset),
        (holder, Some(entry)) => match low_word(entry) {
            Some(entry) => pack_table_entry(holder, entry),
            None => None,
        },
    }
}

const HANDLE_PAIR: u32 = 1 << 31;

/// Packs the byte offsets of the two halves of a texture handle that lives in two constant-buffer
/// words into one `cbuf_byte_offset`. `None` if an offset is unaligned or past 64 KiB.
#[must_use]
pub const fn pack_handle_pair(first: u32, second: u32) -> Option<u32> {
    if first > 0xFFFC || second > 0xFFFC || (first | second) & 3 != 0 {
        return None;
    }
    Some(HANDLE_PAIR | (second >> 2) << 16 | first)
}

/// Byte offsets of the words whose OR is the texture handle at `cbuf_byte_offset`.
#[must_use]
pub const fn handle_word_offsets(cbuf_byte_offset: u32) -> (u32, Option<u32>) {
    if cbuf_byte_offset & HANDLE_PAIR == 0 {
        return (cbuf_byte_offset, None);
    }
    (
        cbuf_byte_offset & 0xFFFF,
        Some((cbuf_byte_offset & !HANDLE_PAIR) >> 16 << 2),
    )
}

/// Reads the texture handle at `cbuf_byte_offset`, joining both words when it is a pair.
pub fn read_handle<E>(
    cbuf_byte_offset: u32,
    mut read_word: impl FnMut(u32) -> Result<u32, E>,
) -> Result<u32, E> {
    let (first, second) = handle_word_offsets(cbuf_byte_offset);
    let word = read_word(first)?;
    match second {
        Some(second) => Ok(word | read_word(second)?),
        None => Ok(word),
    }
}

/// LOD selection mode for [`Inst::SampleTex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TexLodMode {
    /// Implicit derivative-based LOD (`OpImageSampleImplicitLod` / `OpImageSampleDrefImplicitLod`).
    Implicit,
    /// Implicit LOD with additive float bias (`IMAGE_OPERAND_BIAS`).
    Bias(ValueId),
    /// Explicit float LOD (`OpImageSampleExplicitLod` / `OpImageSampleDrefExplicitLod` with `Lod`).
    ExplicitLod(ValueId),
}

/// Bound/bindless combined image sampler descriptor usage summary (unbounded slot count).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Texture2dBinding {
    /// Assigned Vulkan `Binding` in `DescriptorSet 0` (`>= COMBINED_IMAGE_SAMPLER_BINDING_BASE`).
    pub binding: u32,
    /// Explicit guest Maxwell constant buffer bank for bindless `*_b` handles (`None` uses the
    /// stage's bound texture cbuf slot from Maxwell register `0x0982`).
    pub cbuf_binding: Option<u32>,
    /// Guest Maxwell texture handle byte offset in the texture constant buffer (`cbuf_offset * 4`).
    pub cbuf_byte_offset: u32,
    /// Texture dimensionality/array/MS target derived from shader instructions.
    pub target: TexTarget,
    /// True when this binding is only used by metadata queries (TXQ: `QueryTex2dSize` / `QueryTex2dLevels`) and never reads texel memory.
    pub query_only: bool,
}

/// Reserved metadata for Ampere/Switch 2 bindless, storage, and BDA pointer tracking (§8.3).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BindlessMeta {
    pub uses_buffer_device_address: bool,
    pub uses_descriptor_indexing: bool,
    pub storage_buffers: Vec<u32>,
    pub dynamic_pointer_tables: u32,
}

/// Offset of the last vector of the largest constant buffer the hardware binds (64 KiB). A shader
/// that computes an offset into a buffer declares all of it, because the size the guest bound is
/// only known at the draw.
pub const DYNAMIC_CBUF_MAX_BYTE_OFFSET: u32 = 0xFFF0;

/// Summary of all shader I/O and descriptor resources used by an [`IrProgram`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is an independent fact read from the shader"
)]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ResourceInfo {
    /// Heap bindings (`TexTarget::heap_binding`, bit `binding`) read through the bindless texture
    /// heap; `0` when the shader does not use the heap.
    pub bindless_heap_bindings: u8,
    pub cbufs: Vec<CbufBinding>,
    /// Bitmask of guest constant buffer banks (`0..18`) accessed via dynamic register offsets (`LDC`).
    pub dynamic_cbuf_mask: u32,
    pub textures_2d: Vec<Texture2dBinding>,
    pub ssbos: Vec<SsboBinding>,
    /// True when any instruction writes to an SSBO (`STG`/`ATOM`/`ATOMCAS`/`RED`).
    pub uses_ssbo_writes: bool,
    pub storage_images: Vec<StorageImageBinding>,
    /// True when any instruction writes to a storage image (`SUST`/`SUATOM`).
    pub uses_storage_image_writes: bool,
    /// Per-thread local memory word count (`LDL`/`STL`), `0` when unused.
    pub local_mem_words: u32,
    /// Workgroup shared memory word count (`LDS`/`STS`/`ATOMS`), `0` when unused.
    pub shared_mem_words: u32,
    pub input_attrs: Vec<AttrId>,
    pub output_attrs: Vec<AttrId>,
    /// Per-generic-slot interpolation mode for fragment shader inputs (`Location -> PixelImap`).
    pub input_generic_imap: BTreeMap<u8, PixelImap>,
    pub sys_vals: Vec<SysVal>,
    pub uses_discard: bool,
    /// True when a geometry program writes a vertex on some path.
    pub emits_vertices: bool,
    /// The shader picks a shading rate per primitive (`AST a[0x5c]`). The host shades every pixel.
    pub ignores_shading_rate: bool,
    pub bindless: BindlessMeta,
}

/// Geometry shader execution metadata extracted from Maxwell SPH + [`crate::TranslateConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GeometryInfo {
    pub input_topology: GeometryInputTopology,
    pub output_topology: GeometryOutputTopology,
    pub max_output_vertices: u32,
    pub invocations: u32,
}

/// Tessellation Control shader execution metadata (`OpExecutionMode OutputVertices`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TessControlInfo {
    pub output_vertices: u32,
}

/// Tessellation Evaluation shader execution metadata (`Triangles`/`Quads`/`Isolines`, spacing, winding, point mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TessEvalInfo {
    pub domain: TessellationDomain,
    pub spacing: TessellationSpacing,
    pub winding: TessellationWinding,
    pub point_mode: bool,
}

/// Complete SSA IR program for a single shader entry point.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrProgram {
    pub stage: ShaderStage,
    pub geometry: Option<GeometryInfo>,
    pub tess_control: Option<TessControlInfo>,
    pub tess_eval: Option<TessEvalInfo>,
    /// Limits and stage buffer layout of a task or mesh program.
    pub mesh: Option<MeshInfo>,
    pub compute_local_size: [u32; 3],
    pub y_negate: bool,
    /// Emits `OpCapability DenormFlushToZero` + `OpExecutionMode %main DenormFlushToZero 32`
    /// (`SPV_KHR_float_controls`) when every FP32 arithmetic/compare/convert op uses FTZ.
    pub fp32_denorm_flush: bool,
    pub blocks: Vec<Block>,
    pub locals: Vec<LocalVar>,
    pub resources: ResourceInfo,
    /// For the [`TablePart::Memory`] of each [`PointerTable`], by constant buffer and location: the
    /// most bytes accessed above a pointer, when that is known.
    pub(crate) table_reach: BTreeMap<(u32, u32), Option<u32>>,
    next_value_id: u32,
    next_block_id: u32,
    next_local_id: u32,
    value_index: Vec<Option<(usize, usize)>>,
    block_index: Vec<Option<usize>>,
}

impl IrProgram {
    /// Creates an empty IR program for `stage` with no blocks.
    #[must_use]
    pub fn new(stage: ShaderStage) -> Self {
        Self {
            stage,
            geometry: None,
            tess_control: None,
            tess_eval: None,
            mesh: None,
            compute_local_size: [1, 1, 1],
            y_negate: false,
            fp32_denorm_flush: false,
            blocks: Vec::new(),
            locals: Vec::new(),
            resources: ResourceInfo::default(),
            table_reach: BTreeMap::new(),
            next_value_id: 0,
            next_block_id: 0,
            next_local_id: 0,
            value_index: Vec::new(),
            block_index: Vec::new(),
        }
    }

    /// Declares a fresh function-scope [`LocalVar`] of type `ty` and returns its [`LocalId`].
    pub fn new_local(&mut self, ty: IrType) -> LocalId {
        let id = LocalId(self.next_local_id);
        self.next_local_id = self.next_local_id.saturating_add(1);
        self.locals.push(LocalVar { id, ty });
        id
    }

    /// Reserves a fresh [`BlockId`] without appending the block to `blocks` yet.
    pub fn reserve_block_id(&mut self) -> BlockId {
        let id = BlockId(self.next_block_id);
        self.next_block_id = self.next_block_id.saturating_add(1);
        id
    }

    /// Appends a previously reserved [`BlockId`] to `blocks` in topological emission order.
    pub fn push_block(&mut self, id: BlockId) {
        let block_idx = self.blocks.len();
        self.blocks.push(Block {
            id,
            insts: Vec::new(),
        });
        set_dense_slot(&mut self.block_index, id.0, block_idx);
    }

    /// Appends a new empty basic block and returns its [`BlockId`].
    pub fn new_block(&mut self) -> BlockId {
        let id = self.reserve_block_id();
        self.push_block(id);
        id
    }

    fn find_block_idx_indexed(&self, block_id: BlockId) -> Option<usize> {
        let key = usize::try_from(block_id.0).ok()?;
        let &Some(idx) = self.block_index.get(key)? else {
            return None;
        };
        self.blocks
            .get(idx)
            .is_some_and(|b| b.id == block_id)
            .then_some(idx)
    }

    fn find_block_idx(&self, block_id: BlockId) -> Option<usize> {
        self.find_block_idx_indexed(block_id)
            .or_else(|| self.blocks.iter().position(|b| b.id == block_id))
    }

    /// Appends an SSA instruction to `block_id` and returns its [`ValueId`].
    pub fn emit(&mut self, block_id: BlockId, ty: Option<IrType>, inst: Inst) -> ValueId {
        let id = ValueId(self.next_value_id);
        self.next_value_id = self.next_value_id.saturating_add(1);
        if let Some(block_idx) = self.find_block_idx(block_id)
            && let Some(block) = self.blocks.get_mut(block_idx)
        {
            let inst_idx = block.insts.len();
            block.insts.push(InstNode { id, ty, inst });
            set_dense_slot(&mut self.value_index, id.0, (block_idx, inst_idx));
        }
        id
    }

    /// Total number of SSA instruction nodes across all basic blocks.
    #[must_use]
    pub fn node_count(&self) -> u32 {
        let total: usize = self.blocks.iter().map(|b| b.insts.len()).sum();
        u32::try_from(total).unwrap_or(u32::MAX)
    }

    fn get_inst_indexed(&self, value: ValueId) -> Option<&InstNode> {
        let key = usize::try_from(value.0).ok()?;
        let &Some((block_idx, inst_idx)) = self.value_index.get(key)? else {
            return None;
        };
        let node = self.blocks.get(block_idx)?.insts.get(inst_idx)?;
        (node.id == value).then_some(node)
    }

    /// Looks up an [`InstNode`] by its [`ValueId`] in `O(1)` via the dense value index,
    /// falling back to a linear scan only if the index slot is absent or stale.
    #[must_use]
    pub fn get_inst(&self, value: ValueId) -> Option<&InstNode> {
        if let Some(node) = self.get_inst_indexed(value) {
            return Some(node);
        }
        for block in &self.blocks {
            for node in &block.insts {
                if node.id == value {
                    return Some(node);
                }
            }
        }
        None
    }

    /// Returns whether `block_id` already ends in a terminator instruction.
    #[must_use]
    pub fn is_block_terminated(&self, block_id: BlockId) -> bool {
        self.find_block_idx(block_id)
            .and_then(|idx| self.blocks.get(idx))
            .and_then(|b| b.insts.last())
            .is_some_and(|n| n.inst.is_terminator())
    }

    /// Like [`Self::is_block_terminated`], but a trailing `Discard` only ends the block when it
    /// lowers to `OpKill`: with `demote_to_helper_invocation` it is `OpDemoteToHelperInvocation`,
    /// which keeps executing, so the block still needs its own branch or return.
    #[must_use]
    pub fn is_block_terminated_for_discard(&self, block_id: BlockId, demote_discard: bool) -> bool {
        self.find_block_idx(block_id)
            .and_then(|idx| self.blocks.get(idx))
            .and_then(|b| b.insts.last())
            .is_some_and(|n| {
                n.inst.is_terminator() && !(demote_discard && matches!(n.inst, Inst::Discard))
            })
    }
}

fn set_dense_slot<T: Copy>(table: &mut Vec<Option<T>>, id: u32, val: T) {
    if let Ok(key) = usize::try_from(id)
        && let Some(need_len) = key.checked_add(1)
    {
        table.resize(table.len().max(need_len), None);
        if let Some(slot) = table.get_mut(key) {
            *slot = Some(val);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_value_and_block_indices_handle_out_of_order_and_manual_fallback() {
        let mut prog = IrProgram::new(ShaderStage::Fragment);
        let b0 = prog.reserve_block_id();
        let b1 = prog.reserve_block_id();
        // Push b1 before b0 to exercise non-identity block_id -> block_idx mapping and non-shrinking insert.
        prog.push_block(b1);
        prog.push_block(b0);
        assert_eq!(prog.find_block_idx_indexed(b1), Some(0));
        assert_eq!(prog.find_block_idx_indexed(b0), Some(1));
        assert_eq!(prog.block_index, vec![Some(1), Some(0)]);

        let v0 = prog.emit(b0, Some(IrType::U32), Inst::ConstU32(42));
        let v1 = prog.emit(b1, Some(IrType::U32), Inst::ConstU32(99));
        assert_eq!(
            prog.get_inst_indexed(v0).map(|n| &n.inst),
            Some(&Inst::ConstU32(42))
        );
        assert_eq!(
            prog.get_inst_indexed(v1).map(|n| &n.inst),
            Some(&Inst::ConstU32(99))
        );
        assert_eq!(prog.value_index, vec![Some((1, 0)), Some((0, 0))]);
        assert_eq!(prog.get_inst(ValueId(999)), None);
        assert!(!prog.is_block_terminated(b0));
        prog.emit(b0, None, Inst::Return);
        assert!(prog.is_block_terminated(b0));

        // Hand-constructed / externally mutated block falls back cleanly to linear scan.
        prog.blocks.push(Block {
            id: BlockId(5),
            insts: vec![InstNode {
                id: ValueId(50),
                ty: Some(IrType::U32),
                inst: Inst::ConstU32(7),
            }],
        });
        assert_eq!(prog.get_inst_indexed(ValueId(50)), None);
        assert_eq!(
            prog.get_inst(ValueId(50)).map(|n| &n.inst),
            Some(&Inst::ConstU32(7))
        );
        assert_eq!(prog.find_block_idx_indexed(BlockId(5)), None);
        assert_eq!(prog.find_block_idx(BlockId(5)), Some(2));
    }
}
