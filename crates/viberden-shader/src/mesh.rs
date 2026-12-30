//! Task and mesh programs of Ampere: the state they run with, and the layout of the stage buffer
//! (ISBE) they use to talk to the hardware.
//!
//! A task or mesh program is bound to the vertex or tessellation slot and carries that slot's
//! header; only the mesh registers say what it is. The state is stored between the header and the
//! code ([`attach_mesh_state`]), so every cache keyed by the bytes of the program stays valid.
//!
//! Stage buffer: a task writes the number of mesh workgroups at byte 4 of its output region and its
//! payload after it. Each mesh workgroup reads that region (its own index at byte 0), writes its
//! vertices and primitives to an attribute region in groups of 32 elements, one 32-word line per
//! attribute, and writes the primitive count and the vertex indices to a map region. Encoding and
//! layout: `Vibeden translate_program.cpp:349-549` and `emit_spirv_mesh.cpp`.

use crate::contract::{ShaderError, ShaderStage};
use crate::header::MAXWELL_HEADER_BYTES;

/// Elements (vertices or primitives) in one group of the attribute region, and words in one line.
pub const ISBE_GROUP: u32 = 32;
/// Bytes of the state block between the header and the code of a task or mesh program.
pub const MESH_STATE_BYTES: usize = 112;
const MESH_STATE_FIXED_BYTES: usize = 32;
const MESH_STATE_MAGIC: u32 = 0x4853_454D; // "MESH"

const OMAP_SYSTEM_A: std::ops::Range<usize> = 50..53;
const OMAP_SYSTEM_B: usize = 53;
const OMAP_GENERIC: std::ops::Range<usize> = 54..70;
const OMAP_COLOR: std::ops::Range<usize> = 70..72;
const OMAP_SYSTEM_C: std::ops::Range<usize> = 72..74;
const OMAP_TAIL: std::ops::Range<usize> = 74..80;

/// What a task or mesh program needs besides its own code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MeshProgramState {
    /// [`ShaderStage::Task`] or [`ShaderStage::Mesh`].
    pub stage: ShaderStage,
    /// `SET_MESH_SHADER_A`: topology `3:0`, maximum vertices `12:4`, maximum primitives `22:13`.
    pub shader_a: u32,
    /// `SET_MESH_SHADER_B`: mesh threads `25:20`.
    pub shader_b: u32,
    /// `SET_MESH_INIT_SHADER`: task threads `5:0`, task region lines `20:12`, lines handed to the
    /// mesh `30:22`. A line has 128 bytes. `0` for a mesh program that no task program launches.
    pub init: u32,
    /// Generics (bit per location) the fragment program reads; the others are not copied out.
    pub consumer_generics: u32,
    /// The fragment program reads `PrimitiveId`.
    pub consumer_primitive_id: bool,
    /// Header bound to the geometry slot: its output map lists the per-primitive attributes.
    pub primitive_header: [u8; MAXWELL_HEADER_BYTES],
}

/// Output topology of a mesh program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshTopology {
    Points,
    Lines,
    Triangles,
}

impl MeshTopology {
    /// Vertex indices of one primitive, which is also its size in the map region in bytes.
    #[must_use]
    pub const fn vertices(self) -> u32 {
        match self {
            Self::Points => 1,
            Self::Lines => 2,
            Self::Triangles => 3,
        }
    }
}

/// Attribute held by one line of a group in the attribute region.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MeshLine {
    PrimitiveId,
    Layer,
    ViewportIndex,
    PointSize,
    Position(u8),
    Generic(u8, u8),
}

/// Decoded execution metadata of a task or mesh program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshInfo {
    pub threads: u32,
    /// Words of the task output region, which is the mesh input region.
    pub payload_words: u32,
    /// A task program launches the mesh workgroups, and its output region is there to be read.
    pub has_task: bool,
    pub topology: MeshTopology,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// Lines of a group of vertices, from the output map of the mesh program.
    pub vertex_lines: Vec<MeshLine>,
    /// Lines of a group of primitives, from [`MeshProgramState::primitive_header`].
    pub primitive_lines: Vec<MeshLine>,
    pub consumer_generics: u32,
    pub consumer_primitive_id: bool,
    /// Lines that keep their place in a group but have no output in `VK_EXT_mesh_shader`.
    pub dropped_lines: u32,
}

impl MeshInfo {
    /// First word of the primitives in the attribute region.
    #[must_use]
    pub fn primitive_base(&self) -> u32 {
        region_words(self.max_vertices, self.vertex_lines.len())
    }

    /// Words of the attribute region (at least one: a region cannot be empty).
    #[must_use]
    pub fn attribute_words(&self) -> u32 {
        self.primitive_base()
            .saturating_add(region_words(
                self.max_primitives,
                self.primitive_lines.len(),
            ))
            .max(1)
    }

    /// Bytes of the map region: the primitive count and the vertex indices.
    #[must_use]
    pub const fn map_bytes(&self) -> u32 {
        self.topology
            .vertices()
            .saturating_mul(self.max_primitives)
            .saturating_add(4)
    }
}

fn region_words(elements: u32, lines: usize) -> u32 {
    elements
        .div_ceil(ISBE_GROUP)
        .saturating_mul(u32::try_from(lines).unwrap_or(u32::MAX))
        .saturating_mul(ISBE_GROUP)
}

fn word(bytes: &[u8], index: usize) -> Option<u32> {
    let start = index.checked_mul(4)?;
    let raw = bytes.get(start..start.checked_add(4)?)?;
    Some(u32::from_le_bytes(raw.try_into().ok()?))
}

/// Returns `program` (`[header | code]`) as the task or mesh program `state` describes:
/// `[header with the stage | state | code]`.
pub fn attach_mesh_state(program: &[u8], state: &MeshProgramState) -> Result<Vec<u8>, ShaderError> {
    let raw_stage: u8 = match state.stage {
        ShaderStage::Task => 6,
        ShaderStage::Mesh => 7,
        other => return Err(ShaderError::UnsupportedStage(other)),
    };
    let (Some(header), Some(code)) = (
        program.get(..MAXWELL_HEADER_BYTES),
        program.get(MAXWELL_HEADER_BYTES..),
    ) else {
        return Err(ShaderError::TruncatedStream {
            expected_min: MAXWELL_HEADER_BYTES,
            actual: program.len(),
        });
    };
    let mut out = Vec::with_capacity(program.len().saturating_add(MESH_STATE_BYTES));
    out.extend_from_slice(header);
    // The shader type is bits 13:10 of the first header word.
    if let Some(byte) = out.get_mut(1) {
        *byte = (*byte & !0x3C) | (raw_stage << 2);
    }
    for value in [
        MESH_STATE_MAGIC,
        u32::from(raw_stage),
        state.shader_a,
        state.shader_b,
        state.init,
        state.consumer_generics,
        u32::from(state.consumer_primitive_id),
        0,
    ] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&state.primitive_header);
    out.extend_from_slice(code);
    Ok(out)
}

/// Splits `[state | code]` (the bytes after the header) of a task or mesh program.
pub fn split_mesh_state(
    stage: ShaderStage,
    bytes: &[u8],
) -> Result<(MeshProgramState, &[u8]), ShaderError> {
    let missing = ShaderError::InvalidHeader {
        reason: "task or mesh program without the mesh registers it runs with",
    };
    let (Some(block), Some(code)) = (bytes.get(..MESH_STATE_BYTES), bytes.get(MESH_STATE_BYTES..))
    else {
        return Err(missing);
    };
    let raw_stage = match stage {
        ShaderStage::Task => 6,
        ShaderStage::Mesh => 7,
        other => return Err(ShaderError::UnsupportedStage(other)),
    };
    if word(block, 0) != Some(MESH_STATE_MAGIC) || word(block, 1) != Some(raw_stage) {
        return Err(missing);
    }
    let mut primitive_header = [0u8; MAXWELL_HEADER_BYTES];
    if let Some(src) = block.get(MESH_STATE_FIXED_BYTES..) {
        primitive_header.copy_from_slice(src);
    }
    Ok((
        MeshProgramState {
            stage,
            shader_a: word(block, 2).unwrap_or(0),
            shader_b: word(block, 3).unwrap_or(0),
            init: word(block, 4).unwrap_or(0),
            consumer_generics: word(block, 5).unwrap_or(0),
            consumer_primitive_id: word(block, 6) == Some(1),
            primitive_header,
        },
        code,
    ))
}

/// Generics (bit per location) a primitive header hands to the fragment program.
#[must_use]
pub fn per_primitive_generics(primitive_header: &[u8; MAXWELL_HEADER_BYTES]) -> u32 {
    let mut mask = 0u32;
    for (pair, &byte) in primitive_header
        .get(OMAP_GENERIC)
        .unwrap_or(&[])
        .iter()
        .enumerate()
    {
        let bits = u32::from(byte & 0x0F != 0) | (u32::from(byte & 0xF0 != 0) << 1);
        mask |= bits << (pair.saturating_mul(2) & 31);
    }
    mask
}

/// Attributes an output map enables, in the order of their lines in a group.
fn output_lines(header: &[u8; MAXWELL_HEADER_BYTES]) -> Result<Vec<MeshLine>, ShaderError> {
    let any = |range: std::ops::Range<usize>| {
        header
            .get(range)
            .is_some_and(|bytes| bytes.iter().any(|&b| b != 0))
    };
    // Each output VK_EXT_mesh_shader has no place for is refused with its name: a line dropped
    // here would shift every line after it.
    let refused = [
        (OMAP_SYSTEM_A, "mesh output map enables system values A"),
        (OMAP_COLOR, "mesh output map enables fixed-function colors"),
        (
            OMAP_SYSTEM_C,
            "mesh output map enables clip distances or system values C",
        ),
        (
            OMAP_TAIL,
            "mesh output map enables fixed-function textures or its reserved byte",
        ),
    ];
    for (range, detail) in refused {
        if any(range) {
            return Err(ShaderError::UnsupportedFeature { offset: 0, detail });
        }
    }
    let system_b = header.get(OMAP_SYSTEM_B).copied().unwrap_or(0);
    let mut lines = Vec::new();
    for bit in 0..8u8 {
        if system_b & (1 << bit) != 0 {
            lines.push(match bit {
                0 => MeshLine::PrimitiveId,
                1 => MeshLine::Layer,
                2 => MeshLine::ViewportIndex,
                3 => MeshLine::PointSize,
                _ => MeshLine::Position(bit.wrapping_sub(4)),
            });
        }
    }
    for (pair, &byte) in header.get(OMAP_GENERIC).unwrap_or(&[]).iter().enumerate() {
        for (half, nibble) in [byte & 0x0F, byte >> 4].into_iter().enumerate() {
            let location = pair.saturating_mul(2).saturating_add(half);
            for component in 0..4u8 {
                if nibble & (1 << component) != 0 {
                    lines.push(MeshLine::Generic(
                        u8::try_from(location).unwrap_or(u8::MAX),
                        component,
                    ));
                }
            }
        }
    }
    Ok(lines)
}

/// Lines without an output in `VK_EXT_mesh_shader`, which takes the primitive id, the layer and
/// the viewport per primitive, and the position and the point size per vertex.
fn lines_without_output(lines: &[MeshLine], per_primitive: bool) -> u32 {
    let count = lines
        .iter()
        .filter(|line| match line {
            MeshLine::PrimitiveId | MeshLine::Layer | MeshLine::ViewportIndex => !per_primitive,
            MeshLine::PointSize | MeshLine::Position(_) => per_primitive,
            MeshLine::Generic(..) => false,
        })
        .count();
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// Decodes the execution metadata of the program with header `header` and state `state`.
pub fn mesh_info(
    header: &[u8; MAXWELL_HEADER_BYTES],
    state: &MeshProgramState,
) -> Result<MeshInfo, ShaderError> {
    let region_lines = ((state.init >> 12) & 0x1FF).max((state.init >> 22) & 0x1FF);
    let is_mesh = state.stage == ShaderStage::Mesh;
    let threads = if is_mesh {
        (state.shader_b >> 20) & 0x3F
    } else {
        state.init & 0x3F
    };
    let topology = match state.shader_a & 0xF {
        0 => MeshTopology::Points,
        1 => MeshTopology::Lines,
        4 => MeshTopology::Triangles,
        _ if !is_mesh => MeshTopology::Triangles,
        _ => {
            return Err(ShaderError::UnsupportedFeature {
                offset: 0,
                detail: "mesh output topology is not points, lines or triangles",
            });
        }
    };
    let mut info = MeshInfo {
        threads: threads.max(1),
        payload_words: region_lines.max(1).saturating_mul(ISBE_GROUP),
        has_task: state.init != 0,
        topology,
        max_vertices: (state.shader_a >> 4) & 0x1FF,
        max_primitives: (state.shader_a >> 13) & 0x3FF,
        vertex_lines: Vec::new(),
        primitive_lines: Vec::new(),
        consumer_generics: state.consumer_generics,
        consumer_primitive_id: state.consumer_primitive_id,
        dropped_lines: 0,
    };
    if !is_mesh {
        return Ok(info);
    }
    if info.max_vertices == 0 || info.max_primitives == 0 {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "mesh program without output vertices or primitives",
        });
    }
    info.vertex_lines = output_lines(header)?;
    info.primitive_lines = output_lines(&state.primitive_header)?;
    info.dropped_lines = lines_without_output(&info.vertex_lines, false)
        .saturating_add(lines_without_output(&info.primitive_lines, true));
    let generic = |line: &MeshLine| match *line {
        MeshLine::Generic(location, _) => Some(location),
        _ => None,
    };
    if info
        .primitive_lines
        .iter()
        .filter_map(generic)
        .any(|location| {
            info.vertex_lines
                .iter()
                .filter_map(generic)
                .any(|v| v == location)
        })
    {
        return Err(ShaderError::UnsupportedFeature {
            offset: 0,
            detail: "mesh generic written both per vertex and per primitive",
        });
    }
    Ok(info)
}
