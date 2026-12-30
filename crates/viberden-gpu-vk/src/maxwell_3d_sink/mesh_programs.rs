//! Task and mesh programs as the shader compiler takes them: the guest bytecode joined with the
//! mesh registers, the primitive header and the inputs of the fragment program that reads them.

use std::sync::Arc;

use viberden_gpu_core::Maxwell3dMeshState;
use viberden_gpu_core::maxwell::{GpuExecError, GpuMemoryBus, Maxwell3dDrawSnapshot};
use viberden_shader::mesh::{MeshProgramState, attach_mesh_state, per_primitive_generics};
use viberden_shader::{MAXWELL_HEADER_BYTES, MaxwellHeader, ShaderBytecodeDigest, ShaderStage};

use crate::maxwell_3d_sink::state::first_stage;
use crate::resident_surfaces::FxHashMap;

/// Byte of a program header with the input map of the system attributes `0x60..0x80`; bit 0 is the
/// primitive id.
const IMAP_SYSTEM_B: usize = 23;

/// Programs kept before the cache starts over.
const MAX_MESH_PROGRAMS: usize = 4096;

/// What the task and mesh programs of one draw run with, besides their own bytecode.
#[derive(Debug, Clone, Copy)]
pub(super) struct MeshDrawState {
    registers: Maxwell3dMeshState,
    has_task: bool,
    primitive_header: [u8; MAXWELL_HEADER_BYTES],
    consumer_generics: u32,
    consumer_primitive_id: bool,
}

impl MeshDrawState {
    /// Reads the mesh state of `cmd`, or `None` when it runs a vertex pipeline. The guest can
    /// rewrite the primitive header without touching a register, so it is read on every draw.
    pub(super) fn read(
        cmd: &Maxwell3dDrawSnapshot,
        fragment_program: &[u8],
        bus: &mut dyn GpuMemoryBus,
    ) -> Result<Option<Self>, GpuExecError> {
        let Some(registers) = cmd.mesh else {
            return Ok(None);
        };
        let mut primitive_header = [0u8; MAXWELL_HEADER_BYTES];
        if let Some(gpu_va) = registers.primitive_header {
            bus.read_gpu(gpu_va, &mut primitive_header)?;
        }
        let fragment = MaxwellHeader::parse(fragment_program)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_shader_header"))?;
        Ok(Some(Self {
            registers,
            has_task: first_stage(cmd) == ShaderStage::Task,
            primitive_header,
            consumer_generics: fragment.active_generic_inputs_mask(),
            consumer_primitive_id: fragment
                .raw
                .get(IMAP_SYSTEM_B)
                .is_some_and(|byte| byte & 1 != 0),
        }))
    }

    /// Fragment inputs that come from a primitive instead of its vertices.
    pub(super) fn per_primitive_generics(&self) -> u32 {
        per_primitive_generics(&self.primitive_header)
    }

    pub(super) const fn primitive_header(&self) -> &[u8; MAXWELL_HEADER_BYTES] {
        &self.primitive_header
    }

    const fn program_state(&self, stage: ShaderStage) -> MeshProgramState {
        MeshProgramState {
            stage,
            shader_a: self.registers.shader_a,
            shader_b: self.registers.shader_b,
            // Without a task program the register keeps what an earlier draw left in it.
            init: if self.has_task {
                self.registers.init
            } else {
                0
            },
            consumer_generics: self.consumer_generics,
            consumer_primitive_id: self.consumer_primitive_id,
            primitive_header: self.primitive_header,
        }
    }
}

struct MeshProgram {
    /// Guest bytecode this was built from; another `Arc` means the guest program changed.
    source: Arc<[u8]>,
    bytecode: Arc<[u8]>,
    digest: Option<ShaderBytecodeDigest>,
}

/// Joined task and mesh programs, by program address and state.
#[derive(Default)]
pub(super) struct MeshProgramCache {
    entries: FxHashMap<(u64, MeshProgramState), MeshProgram>,
}

impl MeshProgramCache {
    /// Returns `source`, the program at `gpu_va`, joined with the state it runs with as `stage`.
    pub(super) fn attach(
        &mut self,
        gpu_va: u64,
        source: &Arc<[u8]>,
        stage: ShaderStage,
        draw: &MeshDrawState,
    ) -> Result<(Arc<[u8]>, Option<ShaderBytecodeDigest>), GpuExecError> {
        let key = (gpu_va, draw.program_state(stage));
        if let Some(hit) = self.entries.get(&key)
            && Arc::ptr_eq(&hit.source, source)
        {
            return Ok((Arc::clone(&hit.bytecode), hit.digest));
        }
        let joined = attach_mesh_state(source, &key.1)
            .map_err(|_| GpuExecError::InvalidSurface("maxwell3d_invalid_mesh_program"))?;
        let digest = MaxwellHeader::parse(&joined).ok().and_then(|h| {
            joined
                .get(MAXWELL_HEADER_BYTES..)
                .map(|code| ShaderBytecodeDigest::compute(code, h.stage, &h.raw))
        });
        let bytecode: Arc<[u8]> = Arc::from(joined);
        if self.entries.len() >= MAX_MESH_PROGRAMS && !self.entries.contains_key(&key) {
            self.entries.clear();
        }
        self.entries.insert(
            key,
            MeshProgram {
                source: Arc::clone(source),
                bytecode: Arc::clone(&bytecode),
                digest,
            },
        );
        Ok((bytecode, digest))
    }
}
