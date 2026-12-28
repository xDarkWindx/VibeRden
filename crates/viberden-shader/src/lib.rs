#![forbid(unsafe_code)]

//! Pure Rust shader translation pipeline (Layer 1, `#![forbid(unsafe_code)]`, `docs/architecture.md` §8.3).
//!
//! Pipeline:
//! - Maxwell `SM_53` SASS bytecode + 80-byte SPH header (`frontend::maxwell`, `header`)
//! - Ampere-superset pure SSA IR + bounded memoized passes & watchdog (`ir`)
//! - Pure Rust SPIR-V 1.3 binary emitter + structural validator (`backend::spirv`)

pub mod backend;
pub mod contract;
pub mod frontend;
pub mod header;
pub mod ir;
pub mod mesh;
mod saved;

pub use backend::spirv::{
    SPIRV_MAGIC, SPIRV_VERSION_1_3, emit_spirv, emit_spirv_with_config, emit_spirv_with_outputs,
    validate_spirv_structure,
};
pub use contract::{
    AlphaTestConfig, AlphaTestFunc, AttributeWords, BINDING_PLAN_VERSION, BindingClass,
    BindingPlan, BindingPlanEntry, COMBINED_IMAGE_SAMPLER_BINDING_BASE, ColorOutputType,
    DRAW_INSTANCE_OFFSET_PUSH_CONSTANT, DeviceCaps, GRAPHICS_PUSH_CONSTANTS, GeometryInputTopology,
    GeometryOutputTopology, MAX_COLOR_OUTPUT_TARGETS, MAX_MAXWELL_UBOS_PER_STAGE,
    MAX_PUSH_CONSTANT_BYTES, MAX_SSBO_BIND_RANGE, MAX_SSBOS_PER_STAGE,
    MAX_STORAGE_IMAGES_PER_STAGE, MAX_TEXTURES_PER_STAGE, MAX_UBOS_PER_STAGE,
    PUSH_CONSTANT_ABI_VERSION, PushConstantField, ResourceAccess, SSBO_BINDING_BASE,
    STAGE_BINDING_STRIDE, STORAGE_IMAGE_BINDING_BASE, ShaderBytecodeDigest, ShaderCacheKey,
    ShaderError, ShaderIsa, ShaderStage, ShaderUnknownOpcodePolicy, TRANSLATOR_REVISION,
    TessellationConfig, TessellationDomain, TessellationSpacing, TessellationWinding,
    TranslateConfig, TranslateResult, TranslateStats, UBO_BINDING_BASE, VertexInputType,
    ViewportSwizzle, XfbConfig, XfbVarying, array_element_binding, build_binding_plan,
    cbuf_descriptor_binding, hash_spirv_words, pack_color_output_types, resolve_descriptor_binding,
    split_array_binding, ssbo_descriptor_binding, stage_binding_base,
    storage_image_descriptor_binding, texture_2d_descriptor_binding, validate_push_constant_layout,
};
pub use frontend::ampere::{
    AmpereJumpTable, attach_jump_tables as attach_ampere_jump_tables,
    discover_jump_tables as discover_ampere_jump_tables,
};
pub use header::{MAXWELL_HEADER_BYTES, MaxwellHeader, MaxwellSphType, PixelImap};
pub use ir::{
    AtomicOp, AttrId, BINDLESS_HEAP_PLACES_BINDING, BINDLESS_HEAP_SAMPLER_BINDING,
    BINDLESS_HEAP_SAMPLER_COUNT, BINDLESS_HEAP_SET, BINDLESS_HEAP_TARGETS,
    BINDLESS_HEAP_TEXTURE_COUNT, BarrierScope, BindlessMeta, Block, BlockId, CbufBinding, CmpOp,
    Inst, InstNode, IrPassBudget, IrPassWatchdog, IrProgram, IrType, LocalId, LocalVar, MemoCache,
    PointerArray, PointerTable, ResourceInfo, SsboBinding, SsboWriteExtent, SysVal,
    TEXTURE_2D_BINDING_BASE, TEXTURE_POOL_SLOTS, TablePart, TessControlInfo, TessEvalInfo,
    TexLodMode, TexTarget, Texture2dBinding, ValueId, WatchdogReport, split_table_entry,
};
pub use saved::TRANSLATOR_SOURCES;

use std::time::Instant;

use crate::frontend::{
    ampere::{self, lower_ampere},
    maxwell::{self, lower_maxwell},
};
use crate::ir::collect_resources;

/// Translates a combined `[80-byte SPH header | guest SASS bytecode]` stream to SPIR-V 1.3,
/// dispatching to Maxwell (`SM_53`) or Ampere (`SM_86`/`SM_87`) according to `config.isa`.
pub fn translate_to_spirv(
    header_and_code: &[u8],
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    match config.isa {
        ShaderIsa::Maxwell => translate_maxwell_to_spirv(header_and_code, config),
        ShaderIsa::Ampere => translate_ampere_to_spirv(header_and_code, config),
    }
}

/// Translates a parsed [`MaxwellHeader`] and guest SASS bytecode slice to SPIR-V 1.3,
/// dispatching to Maxwell (`SM_53`) or Ampere (`SM_86`/`SM_87`) according to `config.isa`.
pub fn translate_parts(
    header: &MaxwellHeader,
    code: &[u8],
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    match config.isa {
        ShaderIsa::Maxwell => translate_maxwell_parts(header, code, config),
        ShaderIsa::Ampere => translate_ampere_parts(header, code, config),
    }
}

/// Translates a combined `[80-byte SPH header | 128-bit Ampere SM86/SM87 instructions]` stream to SPIR-V 1.3.
pub fn translate_ampere_to_spirv(
    header_and_code: &[u8],
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    let header = MaxwellHeader::parse(header_and_code)?;
    let code = header_and_code
        .get(MAXWELL_HEADER_BYTES..)
        .ok_or(ShaderError::TruncatedStream {
            expected_min: MAXWELL_HEADER_BYTES,
            actual: header_and_code.len(),
        })?;
    translate_ampere_parts(&header, code, config)
}

/// Declares the launch's compute shared memory size before resource collection.
///
/// Register-indexed shared accesses are invisible to the static offset scan in
/// [`collect_resources`], so without the QMD size the array falls back to its static floor and
/// every access past it reads `0` and drops its store. `collect_resources` keeps the larger of
/// this size and the highest statically known offset.
fn seed_compute_shared_memory(program: &mut ir::IrProgram, config: &TranslateConfig) {
    if program.stage == ShaderStage::Compute {
        program.resources.shared_mem_words = config.compute_shared_memory_bytes.div_ceil(4);
    }
}

/// Translates raw 128-bit Ampere `SM_86`/`SM_87` compute bytecode (without an 80-byte SPH header) to SPIR-V 1.3.
pub fn translate_ampere_compute_to_spirv(
    code: &[u8],
    local_memory_size: u64,
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    let mut raw = [0u8; MAXWELL_HEADER_BYTES];
    raw[0..4].copy_from_slice(&config.compute_local_size[0].to_le_bytes());
    raw[4..8].copy_from_slice(&config.compute_local_size[1].to_le_bytes());
    raw[8..12].copy_from_slice(&config.compute_local_size[2].to_le_bytes());
    let header = MaxwellHeader {
        sph_type: MaxwellSphType::Vtg,
        version: 3,
        stage: ShaderStage::Compute,
        mrt_enable: false,
        kills_pixels: false,
        does_global_store: true,
        sass_version: 2,
        does_load_or_store: true,
        does_fp64: false,
        local_memory_size,
        local_memory_crs_size: 0,
        gs_threads_per_input_primitive: 0,
        gs_output_topology_raw: 0,
        gs_max_output_vertices: 0,
        imap_position_mask: 0,
        omap_position_mask: 0,
        vtg_imap_generic: [0u8; 32],
        vtg_omap_generic: [0u8; 32],
        ps_imap_generic: [0u8; 32],
        ps_omap_target: 0,
        ps_omap_sample_mask: false,
        ps_omap_depth: false,
        raw,
    };
    translate_ampere_parts(&header, code, config)
}

/// Translates a parsed [`MaxwellHeader`] and 128-bit Ampere `SM_86`/`SM_87` instruction slice to SPIR-V 1.3.
pub fn translate_ampere_parts(
    header: &MaxwellHeader,
    code: &[u8],
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    let ampere_cfg = TranslateConfig {
        isa: ShaderIsa::Ampere,
        ..config.clone()
    };
    let cache_key =
        ShaderCacheKey::compute_for_config(code, header.stage, &header.raw, &ampere_cfg);
    let watchdog = IrPassWatchdog::new(ampere_cfg.watchdog_threshold_ms);
    let mut watchdog_alerts = Vec::new();

    let (mesh, code) = if matches!(header.stage, ShaderStage::Task | ShaderStage::Mesh) {
        let (state, code) = mesh::split_mesh_state(header.stage, code)?;
        (Some(mesh::mesh_info(&header.raw, &state)?), code)
    } else {
        (None, code)
    };
    let t_lower = Instant::now();
    let mut lowered = lower_ampere(header, code, &ampere_cfg)?;
    lowered.program.mesh = mesh;
    let lower_ms = u64::try_from(t_lower.elapsed().as_millis()).unwrap_or(u64::MAX);
    let ir_nodes = lowered.program.node_count();
    if let Some(report) = watchdog.check(cache_key, "ampere_lower", lower_ms, ir_nodes) {
        watchdog_alerts.push(report);
    }

    let t_res = Instant::now();
    let mut budget = IrPassBudget::new(ampere_cfg.ir_visit_budget);
    seed_compute_shared_memory(&mut lowered.program, &ampere_cfg);
    collect_resources(&mut lowered.program, &mut budget)?;
    ampere::mark_sized_buffers(&mut lowered.program);
    let res_ms = u64::try_from(t_res.elapsed().as_millis()).unwrap_or(u64::MAX);
    if let Some(report) = watchdog.check(cache_key, "collect_resources", res_ms, ir_nodes) {
        watchdog_alerts.push(report);
    }

    let t_emit = Instant::now();
    if header.stage == ShaderStage::Vertex {
        lowered.program.resources.input_attrs.retain(|attr| {
            !matches!(attr, ir::AttrId::Generic(slot, _)
                if ampere_cfg.vertex_input_types.get(usize::from(*slot)) == Some(&VertexInputType::Constant))
        });
    }

    let spirv = emit_spirv_with_config(&lowered.program, &ampere_cfg.device_caps, &ampere_cfg)?;
    validate_spirv_structure(&spirv)?;
    let emit_ms = u64::try_from(t_emit.elapsed().as_millis()).unwrap_or(u64::MAX);
    if let Some(report) = watchdog.check(cache_key, "spirv_emit", emit_ms, ir_nodes) {
        watchdog_alerts.push(report);
    }

    Ok(TranslateResult {
        cache_key,
        stage: header.stage,
        resources: lowered.program.resources,
        spirv,
        stats: TranslateStats {
            instructions_decoded: lowered.instructions_decoded,
            ir_nodes,
            unknown_opcodes_mitigated: lowered.unknown_opcodes_mitigated,
            watchdog_alerts,
        },
    })
}

/// Translates a combined `[80-byte Maxwell SPH header | Maxwell SASS bundles]` stream to SPIR-V 1.3.
pub fn translate_maxwell_to_spirv(
    header_and_code: &[u8],
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    let header = MaxwellHeader::parse(header_and_code)?;
    let code = header_and_code
        .get(MAXWELL_HEADER_BYTES..)
        .ok_or(ShaderError::TruncatedStream {
            expected_min: MAXWELL_HEADER_BYTES,
            actual: header_and_code.len(),
        })?;
    translate_maxwell_parts(&header, code, config)
}

/// Translates a parsed [`MaxwellHeader`] and Maxwell `SM_53` SASS bundle slice to SPIR-V 1.3.
pub fn translate_maxwell_parts(
    header: &MaxwellHeader,
    code: &[u8],
    config: &TranslateConfig,
) -> Result<TranslateResult, ShaderError> {
    let cache_key = ShaderCacheKey::compute_for_config(code, header.stage, &header.raw, config);
    let watchdog = IrPassWatchdog::new(config.watchdog_threshold_ms);
    let mut watchdog_alerts = Vec::new();

    let t_lower = Instant::now();
    let mut lowered = lower_maxwell(header, code, config)?;
    let lower_ms = u64::try_from(t_lower.elapsed().as_millis()).unwrap_or(u64::MAX);
    let ir_nodes = lowered.program.node_count();
    if let Some(report) = watchdog.check(cache_key, "maxwell_lower", lower_ms, ir_nodes) {
        watchdog_alerts.push(report);
    }

    let t_res = Instant::now();
    let mut budget = IrPassBudget::new(config.ir_visit_budget);
    seed_compute_shared_memory(&mut lowered.program, config);
    collect_resources(&mut lowered.program, &mut budget)?;
    maxwell::mark_sized_buffers(&mut lowered.program.resources.ssbos);
    let res_ms = u64::try_from(t_res.elapsed().as_millis()).unwrap_or(u64::MAX);
    if let Some(report) = watchdog.check(cache_key, "collect_resources", res_ms, ir_nodes) {
        watchdog_alerts.push(report);
    }

    let t_emit = Instant::now();
    if header.stage == ShaderStage::Vertex {
        // Slots no stream feeds were replaced by a constant: the host does not have to bind them.
        lowered.program.resources.input_attrs.retain(|attr| {
            !matches!(attr, ir::AttrId::Generic(slot, _)
                if config.vertex_input_types.get(usize::from(*slot)) == Some(&VertexInputType::Constant))
        });
    }

    let spirv = emit_spirv_with_config(&lowered.program, &config.device_caps, config)?;
    validate_spirv_structure(&spirv)?;
    let emit_ms = u64::try_from(t_emit.elapsed().as_millis()).unwrap_or(u64::MAX);
    if let Some(report) = watchdog.check(cache_key, "spirv_emit", emit_ms, ir_nodes) {
        watchdog_alerts.push(report);
    }

    Ok(TranslateResult {
        cache_key,
        stage: header.stage,
        resources: lowered.program.resources,
        spirv,
        stats: TranslateStats {
            instructions_decoded: lowered.instructions_decoded,
            ir_nodes,
            unknown_opcodes_mitigated: lowered.unknown_opcodes_mitigated,
            watchdog_alerts,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::maxwell::pack_bundles;

    #[test]
    fn translate_reports_watchdog_alerts_when_threshold_is_zero() {
        let hdr = MaxwellHeader::synthetic_fragment(&[], 0x0000_000F, false);
        let mut stream = Vec::from(hdr);
        stream.extend_from_slice(&pack_bundles(&[(0xE300u64 << 48) | (7u64 << 16) | 0x0F]));
        let cfg = TranslateConfig {
            watchdog_threshold_ms: 0,
            ..TranslateConfig::default()
        };
        let res = translate_maxwell_to_spirv(&stream, &cfg).unwrap();
        assert_eq!(res.stats.watchdog_alerts.len(), 3);
        assert_eq!(res.stats.watchdog_alerts[0].pass_name, "maxwell_lower");
        assert_eq!(res.stats.watchdog_alerts[1].pass_name, "collect_resources");
        assert_eq!(res.stats.watchdog_alerts[2].pass_name, "spirv_emit");
    }

    #[test]
    fn vertex_constant_attribute_omits_input_var_while_fragment_keeps_it() {
        let mut cfg = TranslateConfig::default();
        cfg.vertex_input_types[0] = VertexInputType::Constant;
        let pt = 7u64 << 16;

        let vs_hdr = MaxwellHeader::synthetic_vertex(&[(0, 0xF)], 0xF, &[]);
        let ald_gen0 = (0xEFD8u64 << 48) | (0x80u64 << 20) | pt | (255u64 << 8) | 2;
        let mov_r4_zero = (0x0100u64 << 48) | pt | (0x0Fu64 << 12) | 4;
        let ald_indexed = (0xEFD8u64 << 48) | (0x80u64 << 20) | pt | (4u64 << 8) | 3;
        let ast_pos = (0xEFF0u64 << 48) | (0x70u64 << 20) | pt | (255u64 << 8) | 2;
        let exit = (0xE300u64 << 48) | pt | 0x0F;
        let mut vs_stream = vs_hdr.to_vec();
        vs_stream.extend_from_slice(&pack_bundles(&[
            ald_gen0,
            mov_r4_zero,
            ald_indexed,
            ast_pos,
            exit,
        ]));

        let vs_res = translate_maxwell_to_spirv(&vs_stream, &cfg).unwrap();
        assert!(
            !vs_res
                .resources
                .input_attrs
                .iter()
                .any(|a| matches!(a, ir::AttrId::Generic(0, _)))
        );
        let has_input_loc0 = |spv: &[u32]| {
            let mut input_vars = Vec::new();
            let mut loc0_ids = Vec::new();
            let mut i = 5usize;
            while i < spv.len() {
                let word = spv[i];
                let wc = usize::try_from(word >> 16).unwrap().max(1);
                let op = word & 0xFFFF;
                if op == 59 && wc >= 4 && spv[i + 3] == 1 {
                    input_vars.push(spv[i + 2]);
                } else if op == 71 && wc >= 4 && spv[i + 2] == 30 && spv[i + 3] == 0 {
                    loc0_ids.push(spv[i + 1]);
                }
                i += wc;
            }
            loc0_ids.iter().any(|id| input_vars.contains(id))
        };
        assert!(!has_input_loc0(&vs_res.spirv));

        let fs_hdr =
            MaxwellHeader::synthetic_fragment(&[(0, [PixelImap::Perspective; 4])], 0xF, false);
        let ipa_gen0 = (0xE000u64 << 48) | (32u64 << 30) | pt | (255u64 << 8) | 2;
        let ipa_idx = (0xE000u64 << 48) | (1u64 << 38) | (32u64 << 30) | pt | (4u64 << 8) | 3;
        let mut fs_stream = fs_hdr.to_vec();
        fs_stream.extend_from_slice(&pack_bundles(&[ipa_gen0, mov_r4_zero, ipa_idx, exit]));
        let fs_res = translate_maxwell_to_spirv(&fs_stream, &cfg).unwrap();
        assert!(has_input_loc0(&fs_res.spirv));
    }
}
