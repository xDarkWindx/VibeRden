//! Vertex input layout and bounds.

use ash::vk;
use viberden_shader::{GeometryInputTopology, ShaderStage};

use super::Res;
use super::limits::Maxwell3dDeviceLimits;
use crate::VkBackendError as E;
use crate::maxwell_3d_state::PrimitiveRestartMode;
use crate::resident_surfaces::FxHashSet;

/// Supported primitive topologies for Maxwell 3D draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dTopology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
    TriangleFan,
    Patches,
    /// The draw runs workgroups of a mesh pipeline: its count is a number of groups and nothing is
    /// fetched from vertex or index buffers.
    MeshGroups {
        /// A task program runs before the mesh program.
        task: bool,
    },
}

impl Maxwell3dTopology {
    /// Stage of the program in the first pipeline slot (`vs_*`).
    #[must_use]
    pub const fn first_stage(self) -> ShaderStage {
        match self {
            Self::MeshGroups { task: true } => ShaderStage::Task,
            Self::MeshGroups { task: false } => ShaderStage::Mesh,
            _ => ShaderStage::Vertex,
        }
    }

    /// Stage of the program in the slot before the fragment stage (`gs_*`), when there is one.
    #[must_use]
    pub const fn last_slot_stage(self) -> ShaderStage {
        match self {
            Self::MeshGroups { .. } => ShaderStage::Mesh,
            _ => ShaderStage::Geometry,
        }
    }
    /// Decodes a Maxwell 3D `Begin.PrimitiveTopology` raw nibble (`NV9097_BEGIN_OP_*`).
    pub const fn from_maxwell_raw(raw: u32) -> Res<Self> {
        match raw {
            0x1 => Ok(Self::PointList),
            0x2 => Ok(Self::LineList),
            0x3 => Ok(Self::LineStrip),
            0x4 => Ok(Self::TriangleList),
            0x5 => Ok(Self::TriangleStrip),
            0x6 => Ok(Self::TriangleFan),
            0xE => Ok(Self::Patches),
            _ => Err(E::UnsupportedPacket("unsupported_maxwell_topology")),
        }
    }

    pub(crate) const fn to_vk(self) -> vk::PrimitiveTopology {
        match self {
            Self::PointList => vk::PrimitiveTopology::POINT_LIST,
            Self::LineList => vk::PrimitiveTopology::LINE_LIST,
            Self::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
            // A mesh pipeline has no input assembly: the mesh program declares its output.
            Self::TriangleList | Self::MeshGroups { .. } => vk::PrimitiveTopology::TRIANGLE_LIST,
            Self::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
            Self::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
            Self::Patches => vk::PrimitiveTopology::PATCH_LIST,
        }
    }

    /// Maps the draw primitive topology to the SPIR-V / Vulkan Geometry Shader input topology.
    #[must_use]
    pub const fn to_geometry_input_topology(self) -> GeometryInputTopology {
        match self {
            Self::PointList => GeometryInputTopology::Points,
            Self::LineList | Self::LineStrip => GeometryInputTopology::Lines,
            Self::TriangleList
            | Self::TriangleStrip
            | Self::TriangleFan
            | Self::Patches
            | Self::MeshGroups { .. } => GeometryInputTopology::Triangles,
        }
    }
}

/// Float-compatible vertex attribute formats supported by Maxwell 3D `ALD` generic inputs.
///
/// Integer vertex formats (`R*_UINT`/`R*_SINT`) remain unrepresentable until `viberden-shader`
/// supports typed (`vec4<u32>`/`vec4<i32>`) vertex inputs, preventing Vulkan
/// `VUID-VkGraphicsPipelineCreateInfo-pVertexInputState-08929`/`08930` mismatches against
/// `vec4<f32>` SPIR-V inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dVertexFormat {
    // Float (type = 7)
    Float1,
    Float2,
    Float3,
    Float4,
    Half2,
    Half4,
    // UNorm (type = 2)
    Unorm8x1,
    Unorm8x2,
    Unorm8x4,
    Bgra8Unorm,
    Unorm16x1,
    Unorm16x2,
    Unorm16x4,
    // SNorm (type = 1)
    Snorm8x4,
    Snorm16x2,
    Snorm16x4,
    // UInt (type = 4)
    Uint8x1,
    Uint8x2,
    Uint8x4,
    Uint16x1,
    Uint16x2,
    Uint16x4,
    Uint32x1,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    // SInt (type = 3)
    Sint8x1,
    Sint8x2,
    Sint8x4,
    Sint16x1,
    Sint16x2,
    Sint16x4,
    Sint32x1,
    Sint32x2,
    Sint32x3,
    Sint32x4,
    // Remaining formats of `Vibeden` `maxwell_to_vk.cpp` (`VertexFormat`)
    Unorm8x3,
    Unorm16x3,
    Unorm1010102,
    Snorm8x1,
    Snorm8x2,
    Snorm8x3,
    Snorm16x1,
    Snorm16x3,
    Snorm1010102,
    Uint8x3,
    Uint16x3,
    Uint1010102,
    Sint8x3,
    Sint16x3,
    Sint1010102,
    Uscaled8x1,
    Uscaled8x2,
    Uscaled8x3,
    Uscaled8x4,
    Uscaled16x1,
    Uscaled16x2,
    Uscaled16x3,
    Uscaled16x4,
    Uscaled1010102,
    Sscaled8x1,
    Sscaled8x2,
    Sscaled8x3,
    Sscaled8x4,
    Sscaled16x1,
    Sscaled16x2,
    Sscaled16x3,
    Sscaled16x4,
    Sscaled1010102,
    Half1,
    Half3,
    Float111110,
}

impl Maxwell3dVertexFormat {
    /// Byte size of one vertex attribute element.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Unorm8x1
            | Self::Uint8x1
            | Self::Sint8x1
            | Self::Snorm8x1
            | Self::Uscaled8x1
            | Self::Sscaled8x1 => 1,
            Self::Unorm8x2
            | Self::Unorm16x1
            | Self::Uint8x2
            | Self::Uint16x1
            | Self::Sint8x2
            | Self::Sint16x1
            | Self::Snorm8x2
            | Self::Snorm16x1
            | Self::Uscaled8x2
            | Self::Uscaled16x1
            | Self::Sscaled8x2
            | Self::Sscaled16x1
            | Self::Half1 => 2,
            Self::Float1
            | Self::Half2
            | Self::Unorm8x4
            | Self::Bgra8Unorm
            | Self::Unorm16x2
            | Self::Snorm8x4
            | Self::Snorm16x2
            | Self::Uint8x4
            | Self::Uint16x2
            | Self::Uint32x1
            | Self::Sint8x4
            | Self::Sint16x2
            | Self::Sint32x1
            | Self::Unorm1010102
            | Self::Snorm1010102
            | Self::Uint1010102
            | Self::Sint1010102
            | Self::Uscaled8x4
            | Self::Uscaled16x2
            | Self::Uscaled1010102
            | Self::Sscaled8x4
            | Self::Sscaled16x2
            | Self::Sscaled1010102
            | Self::Float111110 => 4,
            Self::Float2
            | Self::Half4
            | Self::Unorm16x4
            | Self::Snorm16x4
            | Self::Uint16x4
            | Self::Uint32x2
            | Self::Sint16x4
            | Self::Sint32x2
            | Self::Uscaled16x4
            | Self::Sscaled16x4 => 8,
            Self::Unorm8x3
            | Self::Snorm8x3
            | Self::Uint8x3
            | Self::Sint8x3
            | Self::Uscaled8x3
            | Self::Sscaled8x3 => 3,
            Self::Unorm16x3
            | Self::Snorm16x3
            | Self::Uint16x3
            | Self::Sint16x3
            | Self::Uscaled16x3
            | Self::Sscaled16x3
            | Self::Half3 => 6,
            Self::Float3 | Self::Uint32x3 | Self::Sint32x3 => 12,
            Self::Float4 | Self::Uint32x4 | Self::Sint32x4 => 16,
        }
    }

    /// Returns the shader `VertexInputType` matching this vertex attribute format.
    #[must_use]
    pub const fn to_shader_input_type(self) -> viberden_shader::VertexInputType {
        match self {
            Self::Uint8x1
            | Self::Uint8x2
            | Self::Uint8x4
            | Self::Uint16x1
            | Self::Uint16x2
            | Self::Uint16x4
            | Self::Uint32x1
            | Self::Uint32x2
            | Self::Uint32x3
            | Self::Uint8x3
            | Self::Uint16x3
            | Self::Uint1010102
            | Self::Uint32x4 => viberden_shader::VertexInputType::Uint,
            Self::Sint8x1
            | Self::Sint8x2
            | Self::Sint8x4
            | Self::Sint16x1
            | Self::Sint16x2
            | Self::Sint16x4
            | Self::Sint32x1
            | Self::Sint32x2
            | Self::Sint32x3
            | Self::Sint8x3
            | Self::Sint16x3
            | Self::Sint1010102
            | Self::Sint32x4 => viberden_shader::VertexInputType::Sint,
            _ => viberden_shader::VertexInputType::Float,
        }
    }

    pub(crate) const fn to_vk(self) -> vk::Format {
        match self {
            Self::Float1 => vk::Format::R32_SFLOAT,
            Self::Float2 => vk::Format::R32G32_SFLOAT,
            Self::Float3 => vk::Format::R32G32B32_SFLOAT,
            Self::Float4 => vk::Format::R32G32B32A32_SFLOAT,
            Self::Half2 => vk::Format::R16G16_SFLOAT,
            Self::Half4 => vk::Format::R16G16B16A16_SFLOAT,
            Self::Unorm8x1 => vk::Format::R8_UNORM,
            Self::Unorm8x2 => vk::Format::R8G8_UNORM,
            Self::Unorm8x4 => vk::Format::R8G8B8A8_UNORM,
            Self::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
            Self::Unorm16x1 => vk::Format::R16_UNORM,
            Self::Unorm16x2 => vk::Format::R16G16_UNORM,
            Self::Unorm16x4 => vk::Format::R16G16B16A16_UNORM,
            Self::Snorm8x4 => vk::Format::R8G8B8A8_SNORM,
            Self::Snorm16x2 => vk::Format::R16G16_SNORM,
            Self::Snorm16x4 => vk::Format::R16G16B16A16_SNORM,
            Self::Uint8x1 => vk::Format::R8_UINT,
            Self::Uint8x2 => vk::Format::R8G8_UINT,
            Self::Uint8x4 => vk::Format::R8G8B8A8_UINT,
            Self::Uint16x1 => vk::Format::R16_UINT,
            Self::Uint16x2 => vk::Format::R16G16_UINT,
            Self::Uint16x4 => vk::Format::R16G16B16A16_UINT,
            Self::Uint32x1 => vk::Format::R32_UINT,
            Self::Uint32x2 => vk::Format::R32G32_UINT,
            Self::Uint32x3 => vk::Format::R32G32B32_UINT,
            Self::Uint32x4 => vk::Format::R32G32B32A32_UINT,
            Self::Sint8x1 => vk::Format::R8_SINT,
            Self::Sint8x2 => vk::Format::R8G8_SINT,
            Self::Sint8x4 => vk::Format::R8G8B8A8_SINT,
            Self::Sint16x1 => vk::Format::R16_SINT,
            Self::Sint16x2 => vk::Format::R16G16_SINT,
            Self::Sint16x4 => vk::Format::R16G16B16A16_SINT,
            Self::Sint32x1 => vk::Format::R32_SINT,
            Self::Sint32x2 => vk::Format::R32G32_SINT,
            Self::Sint32x3 => vk::Format::R32G32B32_SINT,
            Self::Sint32x4 => vk::Format::R32G32B32A32_SINT,
            Self::Unorm8x3 => vk::Format::R8G8B8_UNORM,
            Self::Unorm16x3 => vk::Format::R16G16B16_UNORM,
            Self::Unorm1010102 => vk::Format::A2B10G10R10_UNORM_PACK32,
            Self::Snorm8x1 => vk::Format::R8_SNORM,
            Self::Snorm8x2 => vk::Format::R8G8_SNORM,
            Self::Snorm8x3 => vk::Format::R8G8B8_SNORM,
            Self::Snorm16x1 => vk::Format::R16_SNORM,
            Self::Snorm16x3 => vk::Format::R16G16B16_SNORM,
            Self::Snorm1010102 => vk::Format::A2B10G10R10_SNORM_PACK32,
            Self::Uint8x3 => vk::Format::R8G8B8_UINT,
            Self::Uint16x3 => vk::Format::R16G16B16_UINT,
            Self::Uint1010102 => vk::Format::A2B10G10R10_UINT_PACK32,
            Self::Sint8x3 => vk::Format::R8G8B8_SINT,
            Self::Sint16x3 => vk::Format::R16G16B16_SINT,
            Self::Sint1010102 => vk::Format::A2B10G10R10_SINT_PACK32,
            Self::Uscaled8x1 => vk::Format::R8_USCALED,
            Self::Uscaled8x2 => vk::Format::R8G8_USCALED,
            Self::Uscaled8x3 => vk::Format::R8G8B8_USCALED,
            Self::Uscaled8x4 => vk::Format::R8G8B8A8_USCALED,
            Self::Uscaled16x1 => vk::Format::R16_USCALED,
            Self::Uscaled16x2 => vk::Format::R16G16_USCALED,
            Self::Uscaled16x3 => vk::Format::R16G16B16_USCALED,
            Self::Uscaled16x4 => vk::Format::R16G16B16A16_USCALED,
            Self::Uscaled1010102 => vk::Format::A2B10G10R10_USCALED_PACK32,
            Self::Sscaled8x1 => vk::Format::R8_SSCALED,
            Self::Sscaled8x2 => vk::Format::R8G8_SSCALED,
            Self::Sscaled8x3 => vk::Format::R8G8B8_SSCALED,
            Self::Sscaled8x4 => vk::Format::R8G8B8A8_SSCALED,
            Self::Sscaled16x1 => vk::Format::R16_SSCALED,
            Self::Sscaled16x2 => vk::Format::R16G16_SSCALED,
            Self::Sscaled16x3 => vk::Format::R16G16B16_SSCALED,
            Self::Sscaled16x4 => vk::Format::R16G16B16A16_SSCALED,
            Self::Sscaled1010102 => vk::Format::A2B10G10R10_SSCALED_PACK32,
            Self::Half1 => vk::Format::R16_SFLOAT,
            Self::Half3 => vk::Format::R16G16B16_SFLOAT,
            Self::Float111110 => vk::Format::B10G11R11_UFLOAT_PACK32,
        }
    }
}

/// Vertex buffer step rate (`VK_VERTEX_INPUT_RATE_VERTEX` vs `VK_VERTEX_INPUT_RATE_INSTANCE`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dVertexInputRate {
    #[default]
    Vertex,
    Instance,
}

impl Maxwell3dVertexInputRate {
    pub(super) const fn to_vk(self) -> vk::VertexInputRate {
        match self {
            Self::Vertex => vk::VertexInputRate::VERTEX,
            Self::Instance => vk::VertexInputRate::INSTANCE,
        }
    }
}

/// Single vertex buffer binding descriptor (`binding`, `stride`, `input_rate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexStreamLayout {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: Maxwell3dVertexInputRate,
}

impl Maxwell3dVertexStreamLayout {
    /// Per-vertex stream (`divisor == 0`).
    #[must_use]
    pub const fn vertex(binding: u32, stride: u32) -> Self {
        Self {
            binding,
            stride,
            input_rate: Maxwell3dVertexInputRate::Vertex,
        }
    }

    /// Per-instance stream (`divisor == 1`).
    #[must_use]
    pub const fn instance(binding: u32, stride: u32) -> Self {
        Self {
            binding,
            stride,
            input_rate: Maxwell3dVertexInputRate::Instance,
        }
    }
}

/// Single vertex attribute mapping to `viberden-shader` `ALD` `Generic(location)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: Maxwell3dVertexFormat,
    pub offset: u32,
}

/// Multi-stream vertex buffer layout (enters [`Maxwell3dPipelineKey`]).
#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexLayout {
    pub streams: Vec<Maxwell3dVertexStreamLayout>,
    pub attributes: Vec<Maxwell3dVertexAttribute>,
}

impl Maxwell3dVertexLayout {
    /// Convenience constructor for a single-stream (binding 0) vertex layout.
    #[must_use]
    pub fn single_stream(stride: u32, attributes: Vec<Maxwell3dVertexAttribute>) -> Self {
        let streams = if stride == 0 && attributes.is_empty() {
            Vec::new()
        } else {
            vec![Maxwell3dVertexStreamLayout::vertex(0, stride)]
        };
        Self {
            streams,
            attributes,
        }
    }

    /// Validates streams, strides, attribute bounds, and unique binding/location indices.
    pub fn validate(&self) -> Res<()> {
        let mut seen_bindings_mask = 0u64;
        let mut seen_bindings_overflow: Option<FxHashSet<u32>> = None;
        for stream in &self.streams {
            if stream.binding < 64 {
                let bit = 1u64 << stream.binding;
                if (seen_bindings_mask & bit) != 0 {
                    return Err(E::RecorderStateViolation("duplicate_vertex_stream_binding"));
                }
                seen_bindings_mask |= bit;
            } else if !seen_bindings_overflow
                .get_or_insert_with(FxHashSet::default)
                .insert(stream.binding)
            {
                return Err(E::RecorderStateViolation("duplicate_vertex_stream_binding"));
            }
        }
        let mut seen_locs_mask = 0u64;
        let mut seen_locs_overflow: Option<FxHashSet<u32>> = None;
        for attr in &self.attributes {
            if attr.location < 64 {
                let bit = 1u64 << attr.location;
                if (seen_locs_mask & bit) != 0 {
                    return Err(E::RecorderStateViolation("duplicate_vertex_attr_location"));
                }
                seen_locs_mask |= bit;
            } else if !seen_locs_overflow
                .get_or_insert_with(FxHashSet::default)
                .insert(attr.location)
            {
                return Err(E::RecorderStateViolation("duplicate_vertex_attr_location"));
            }
            let stream = self
                .streams
                .iter()
                .find(|s| s.binding == attr.binding)
                .ok_or(E::RecorderStateViolation("vertex_attr_missing_stream"))?;
            let end = attr
                .offset
                .checked_add(attr.format.byte_size())
                .ok_or(E::RecorderStateViolation("vertex_attr_offset_overflow"))?;
            // Vulkan 1.3 and Tegra Maxwell explicitly allow `stride == 0` for constant/repeating
            // vertex streams; bounds checks still enforce `vb.len() >= attr.offset + size`.
            if stream.stride != 0 && end > stream.stride {
                return Err(E::RecorderStateViolation("vertex_attr_exceeds_stride"));
            }
        }
        Ok(())
    }

    /// Validates structural invariants and physical-device vertex-input limits before Vulkan calls.
    pub fn validate_against(&self, limits: &Maxwell3dDeviceLimits) -> Res<()> {
        self.validate()?;
        let max_attrs = usize::try_from(limits.max_vertex_input_attributes).unwrap_or(usize::MAX);
        if self.attributes.len() > max_attrs {
            return Err(E::RecorderStateViolation("vertex_attr_count_exceeds_limit"));
        }
        let max_bindings = usize::try_from(limits.max_vertex_input_bindings).unwrap_or(usize::MAX);
        if self.streams.len() > max_bindings {
            return Err(E::RecorderStateViolation(
                "vertex_binding_count_exceeds_limit",
            ));
        }
        for stream in &self.streams {
            if stream.binding >= limits.max_vertex_input_bindings {
                return Err(E::RecorderStateViolation(
                    "vertex_binding_count_exceeds_limit",
                ));
            }
            if stream.stride > limits.max_vertex_input_binding_stride {
                return Err(E::RecorderStateViolation("vertex_stride_exceeds_limit"));
            }
        }
        for attr in &self.attributes {
            if attr.location >= limits.max_vertex_input_attributes {
                return Err(E::RecorderStateViolation(
                    "vertex_attr_location_exceeds_limit",
                ));
            }
            if attr.offset > limits.max_vertex_input_attribute_offset {
                return Err(E::RecorderStateViolation(
                    "vertex_attr_offset_exceeds_limit",
                ));
            }
        }
        Ok(())
    }
}

/// Index buffer element width for [`Maxwell3dVkSession::draw_indexed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dIndexType {
    U16,
    U32,
}

impl Maxwell3dIndexType {
    #[must_use]
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }

    pub(super) const fn to_vk(self) -> vk::IndexType {
        match self {
            Self::U16 => vk::IndexType::UINT16,
            Self::U32 => vk::IndexType::UINT32,
        }
    }
}

pub(super) fn find_vertex_buffer_bytes<'a>(
    vertex_buffers: &'a [(u32, &'a [u8])],
    binding: u32,
) -> Option<&'a [u8]> {
    vertex_buffers
        .iter()
        .find(|(b, _)| *b == binding)
        .map(|(_, bytes)| *bytes)
}

pub(super) const DUMMY_ZERO_VERTEX_INDEX_BYTES: [u8; 16] = [0u8; 16];

pub(crate) fn stream_max_attr_end(
    vertex_layout: &Maxwell3dVertexLayout,
    binding: u32,
) -> Option<u64> {
    let mut max_end = 0_u64;
    for attr in &vertex_layout.attributes {
        if attr.binding == binding {
            let attr_end =
                u64::from(attr.offset).checked_add(u64::from(attr.format.byte_size()))?;
            max_end = max_end.max(attr_end);
        }
    }
    Some(max_end)
}

/// Returns `Ok(true)` if all vertex stream accesses are within bounds, `Ok(false)` if OOB
/// (hardware `robustBufferAccess` returns 0), or `Err` on integer/host-limit overflow.
pub(super) fn validate_vertex_bounds(
    vertex_layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    first_vertex: u32,
    vertex_count: u32,
    first_instance: u32,
    instance_count: u32,
) -> Res<bool> {
    if vertex_count == 0 || vertex_layout.attributes.is_empty() {
        return Ok(true);
    }
    let oob = || E::RecorderStateViolation("draw_vertex_buffer_oob");
    let last_v = u64::from(first_vertex)
        .checked_add(u64::from(vertex_count))
        .and_then(|end| end.checked_sub(1))
        .ok_or_else(oob)?;
    let last_i_opt = u64::from(first_instance)
        .checked_add(u64::from(instance_count))
        .ok_or_else(oob)?
        .checked_sub(1);
    for stream in &vertex_layout.streams {
        let Some(bytes) = find_vertex_buffer_bytes(vertex_buffers, stream.binding) else {
            return Ok(false);
        };
        let max_attr_end = stream_max_attr_end(vertex_layout, stream.binding).ok_or_else(oob)?;
        if max_attr_end == 0 {
            continue;
        }
        let last_elem_opt = match stream.input_rate {
            Maxwell3dVertexInputRate::Vertex => Some(last_v),
            Maxwell3dVertexInputRate::Instance => last_i_opt,
        };
        let Some(last_elem) = last_elem_opt else {
            continue;
        };
        let required = last_elem
            .checked_mul(u64::from(stream.stride))
            .and_then(|base| base.checked_add(max_attr_end))
            .ok_or_else(oob)?;
        let actual = u64::try_from(bytes.len()).map_err(|_| oob())?;
        if required > actual {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Slices the index buffer range `[first_index .. first_index + index_count]` for an indexed draw.
/// Returns `(Cow::Borrowed(slice), true)` when in bounds (no allocation or prefix bytes), or
/// `(Cow::Owned(zero_padded), false)` when OOB within `DEFAULT_MAX_SURFACE_BYTES` (matching
/// hardware `robustBufferAccess` zero-fill semantics).
pub(super) fn slice_indexed_draw_buffer(
    indices: &[u8],
    index_type: Maxwell3dIndexType,
    first_index: u32,
    index_count: u32,
) -> Res<(std::borrow::Cow<'_, [u8]>, bool)> {
    if index_count == 0 {
        return Ok((
            std::borrow::Cow::Borrowed(&DUMMY_ZERO_VERTEX_INDEX_BYTES[..]),
            true,
        ));
    }
    let oob = || E::RecorderStateViolation("draw_index_buffer_oob");
    let elem_size = index_type.byte_size();
    let start_byte = u64::from(first_index)
        .checked_mul(elem_size)
        .ok_or_else(oob)?;
    let draw_bytes = u64::from(index_count)
        .checked_mul(elem_size)
        .ok_or_else(oob)?;
    let end_byte = start_byte.checked_add(draw_bytes).ok_or_else(oob)?;
    let actual = u64::try_from(indices.len()).map_err(|_| oob())?;
    if end_byte <= actual {
        let start_usize = usize::try_from(start_byte).map_err(|_| oob())?;
        let end_usize = usize::try_from(end_byte).map_err(|_| oob())?;
        let slice = indices.get(start_usize..end_usize).ok_or_else(oob)?;
        if slice.is_empty() {
            return Ok((
                std::borrow::Cow::Borrowed(&DUMMY_ZERO_VERTEX_INDEX_BYTES[..]),
                true,
            ));
        }
        return Ok((std::borrow::Cow::Borrowed(slice), true));
    }
    let draw_usize = usize::try_from(draw_bytes).map_err(|_| oob())?;
    if draw_usize > viberden_gpu_core::maxwell::DEFAULT_MAX_SURFACE_BYTES {
        return Err(oob());
    }
    let mut buf = vec![0_u8; draw_usize];
    let overlap_start = usize::try_from(start_byte.min(actual)).map_err(|_| oob())?;
    let overlap_end = usize::try_from(end_byte.min(actual)).map_err(|_| oob())?;
    if let Some(src) = indices.get(overlap_start..overlap_end)
        && let Some(dst) = buf.get_mut(..src.len())
    {
        dst.copy_from_slice(src);
    }
    if buf.is_empty() {
        return Ok((
            std::borrow::Cow::Borrowed(&DUMMY_ZERO_VERTEX_INDEX_BYTES[..]),
            false,
        ));
    }
    Ok((std::borrow::Cow::Owned(buf), false))
}

#[cfg(test)]
#[expect(
    clippy::too_many_arguments,
    reason = "indexed vertex bounds check validates both per-vertex and per-instance stream ranges"
)]
pub(super) fn validate_indexed_vertex_bounds(
    vertex_layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    indices: &[u8],
    index_type: Maxwell3dIndexType,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    first_instance: u32,
    instance_count: u32,
) -> Res<bool> {
    validate_indexed_vertex_bounds_with_restart(
        vertex_layout,
        vertex_buffers,
        indices,
        index_type,
        first_index,
        index_count,
        vertex_offset,
        first_instance,
        instance_count,
        PrimitiveRestartMode::Disabled,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "bounds-check helper accepts all draw index, stream, and restart parameters"
)]
pub(super) fn validate_indexed_vertex_bounds_with_restart(
    vertex_layout: &Maxwell3dVertexLayout,
    vertex_buffers: &[(u32, &[u8])],
    indices: &[u8],
    index_type: Maxwell3dIndexType,
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    first_instance: u32,
    instance_count: u32,
    primitive_restart: PrimitiveRestartMode,
) -> Res<bool> {
    if index_count == 0 || vertex_layout.attributes.is_empty() {
        return Ok(true);
    }
    let oob = || E::RecorderStateViolation("draw_vertex_buffer_oob");
    let last_i_opt = u64::from(first_instance)
        .checked_add(u64::from(instance_count))
        .ok_or_else(oob)?
        .checked_sub(1);
    let mut vertex_stream_bounds: Vec<(u64, u64, u64)> =
        Vec::with_capacity(vertex_layout.streams.len());
    for stream in &vertex_layout.streams {
        let Some(bytes) = find_vertex_buffer_bytes(vertex_buffers, stream.binding) else {
            return Ok(false);
        };
        let max_attr_end = stream_max_attr_end(vertex_layout, stream.binding).ok_or_else(oob)?;
        if max_attr_end == 0 {
            continue;
        }
        let stride_u64 = u64::from(stream.stride);
        let vb_len_u64 = u64::try_from(bytes.len()).map_err(|_| oob())?;
        match stream.input_rate {
            Maxwell3dVertexInputRate::Vertex => {
                if vb_len_u64 < max_attr_end {
                    return Ok(false);
                }
                vertex_stream_bounds.push((stride_u64, max_attr_end, vb_len_u64));
            }
            Maxwell3dVertexInputRate::Instance => {
                if let Some(last_i) = last_i_opt {
                    let required = last_i
                        .checked_mul(stride_u64)
                        .and_then(|base| base.checked_add(max_attr_end))
                        .ok_or_else(oob)?;
                    if required > vb_len_u64 {
                        return Ok(false);
                    }
                }
            }
        }
    }
    if vertex_stream_bounds.is_empty() {
        return Ok(true);
    }
    let elem_sz = index_type.byte_size();
    let start_u64 = u64::from(first_index)
        .checked_mul(elem_sz)
        .ok_or_else(oob)?;
    let span_u64 = u64::from(index_count)
        .checked_mul(elem_sz)
        .ok_or_else(oob)?;
    let end_u64 = start_u64.checked_add(span_u64).ok_or_else(oob)?;
    let start = usize::try_from(start_u64).map_err(|_| oob())?;
    let end = usize::try_from(end_u64).map_err(|_| oob())?;
    let Some(slice) = indices.get(start..end) else {
        return Ok(false);
    };

    let check_idx = |raw_idx: u32| -> Res<bool> {
        let Some(effective) = i64::from(raw_idx).checked_add(i64::from(vertex_offset)) else {
            return Ok(false);
        };
        let Ok(eff_u64) = u64::try_from(effective) else {
            return Ok(false);
        };
        for &(stride_u64, max_attr_end, vb_len_u64) in &vertex_stream_bounds {
            let Some(required) = eff_u64
                .checked_mul(stride_u64)
                .and_then(|base| base.checked_add(max_attr_end))
            else {
                return Ok(false);
            };
            if required > vb_len_u64 {
                return Ok(false);
            }
        }
        Ok(true)
    };

    match index_type {
        Maxwell3dIndexType::U16 => {
            for &chunk in slice.as_chunks::<2>().0 {
                let raw = u16::from_le_bytes(chunk);
                if primitive_restart == PrimitiveRestartMode::Enabled && raw == u16::MAX {
                    continue;
                }
                if !check_idx(u32::from(raw))? {
                    return Ok(false);
                }
            }
        }
        Maxwell3dIndexType::U32 => {
            for &chunk in slice.as_chunks::<4>().0 {
                let raw = u32::from_le_bytes(chunk);
                if primitive_restart == PrimitiveRestartMode::Enabled && raw == u32::MAX {
                    continue;
                }
                if !check_idx(raw)? {
                    return Ok(false);
                }
            }
        }
    }
    Ok(true)
}
