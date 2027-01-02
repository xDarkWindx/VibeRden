//! Pure Maxwell 3D (`0xB197`) engine state decoder and [`PassTracker`] bridge.
//!
//! Register word offsets verified against `Vibeden/src/video_core/engines/maxwell_3d.h` and
//! `NVIDIA/open-gpu-doc/classes/3d/clb197.h`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use viberden_hw_spec::maxwell::{
    MaxwellEngineClass, MaxwellSpecError, SubmissionMode, ampere_3d_reg, i2m_reg,
};
use viberden_memory_model::WritePos;
use viberden_state::{SaveState, StateError, StateReader, StateWriter};
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, ImageHandle};

use crate::pipeline::{
    AttachmentUse, GpuVAddrRange, PassHazardDecision, PassTracker, PipelineError,
};

use super::list_indirect::{
    DrawListFront, INDEXED_DRAW_CALL_WORDS, ListDrawWords, ListSlotTable, SLOT_WORDS, TaggedWrite,
    is_placeholder, placeholder,
};
use super::{
    BackDrawBase, BackDrawDelta, BackDrawKind, BlockLinearRuns, DrawStateGens,
    EngineMethodDispatch, GpuMemoryReader, I2mUploadOp, LOAD_MME_INSTRUCTION_RAM,
    LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
    LOAD_MME_START_ADDRESS_RAM_POINTER, MAXWELL_3D_DIRTY_WORDS, MAXWELL_3D_REG_COUNT,
    MAXWELL_3D_SHADOW_RAM_CONTROL, MME_MACRO_COUNT, MaxwellFrontError, MaxwellI2mState,
    MaxwellMmeState, MmeEmittedMethod, MmeLimits, RegisterBank, RenderTest, RootTableBankUpdate,
    ShadowRamControl, TuringMmeError, TuringMmeInterpreter, TuringMmeProgramSnapshot,
    TuringMmeSharedContext,
    back_op::Front3dOp,
    combine_gpu_va_40, depth_format_bpp,
    exec_3d::build_clear_snapshot,
    make_gpu_range,
    mme_turing::TURING_MME_DRAM_WORDS,
    mme_turing_hle::NativeMacroHleId,
    reg_file::{FastMaxwell3dProvisionalView, ProvisionalRegScratch, hash_of_register},
    render_condition::{Painting, RENDER_REPORT_BYTES, RenderCondition, StandIns},
    render_target_format_bpp,
};

/// Maxwell 3D (`0xB197`) register word offsets (`byte_offset / 4`, verified in `maxwell_3d.h`).
pub mod maxwell3d_reg {
    /// `WAIT_FOR_IDLE` (`0x0110 / 4`).
    pub const WAIT_FOR_IDLE: u16 = 0x0044;
    /// `MANDATED_EARLY_Z` (`0x0210 / 4`, verified in `Vibeden` `maxwell_3d.h:2679,3545`, default `0`).
    pub const MANDATED_EARLY_Z: u16 = 0x0084;
    /// Ampere 3D (`0xC597`/`0xC797`) 40-bit index buffer byte size (`0x0238 / 4`: `size_hi`, `size_lo`).
    ///
    /// Source: `NVIDIA/open-gpu-doc/classes/3d/clc597.h` & `clc797.h`
    /// (`NVC797_SET_INDEX_BUFFER_SIZE_A = 0x0238`, `NVC797_SET_INDEX_BUFFER_SIZE_B = 0x023C`).
    pub const AMPERE_INDEX_BUFFER_SIZE_BASE: u16 = 0x008E;
    /// `SYNC_INFO` (`0x02C8 / 4`).
    pub const SYNC_INFO: u16 = 0x00B2;
    /// `TESS_MODE` (`0x0320 / 4`: `domain_type` `[1:0]`, `spacing` `[5:4]`, `output_primitives` `[9:8]`).
    pub const TESS_MODE: u16 = 0x00C8;
    /// `TESS_LEVEL_OUTER[0..4]` base (`0x0324 / 4`, 4 IEEE-754 `f32` words).
    pub const TESS_LEVEL_OUTER_BASE: u16 = 0x00C9;
    /// `TESS_LEVEL_INNER[0..2]` base (`0x0334 / 4`, 2 IEEE-754 `f32` words).
    pub const TESS_LEVEL_INNER_BASE: u16 = 0x00CD;
    /// `RASTERIZE_ENABLE` (`0x037C / 4`, power-on default `1`).
    pub const RASTERIZE_ENABLE: u16 = 0x00DF;
    /// `TRANSFORM_FEEDBACK.buffers[0]` base (`0x0380 / 4`), stride `8` words (`4` buffers).
    pub const TRANSFORM_FEEDBACK_BUFFER_BASE: u16 = 0x00E0;
    /// Stride between consecutive `TRANSFORM_FEEDBACK.buffers[i]` blocks in 32-bit words (`0x20 / 4`).
    pub const TRANSFORM_FEEDBACK_BUFFER_STRIDE: u16 = 0x0008;
    /// Ampere 3D `SET_ROOT_TABLE_SELECTOR` (`0x0504 / 4`).
    pub const SET_ROOT_TABLE_SELECTOR: u16 = super::ampere_3d_reg::SET_ROOT_TABLE_SELECTOR;
    /// Ampere 3D `SET_ROOT_TABLE_DATA` (`0x0508 / 4`).
    pub const SET_ROOT_TABLE_DATA: u16 = super::ampere_3d_reg::SET_ROOT_TABLE_DATA;
    /// Ampere 3D (`0xC597`/`0xC797`) per-stream 40-bit byte sizes (`0x0600 / 4`), stride `2` words (`32` streams).
    ///
    /// Source: `Vibeden/src/video_core/engines/maxwell_3d.h:2645-2649` (`NativeVertexStreamSize`).
    pub const AMPERE_VERTEX_STREAM_SIZES_BASE: u16 = 0x0180;
    /// `TRANSFORM_FEEDBACK.controls[0]` base (`0x0700 / 4`), stride `4` words (`4` buffers).
    pub const TRANSFORM_FEEDBACK_CONTROL_BASE: u16 = 0x01C0;
    /// Stride between consecutive `TRANSFORM_FEEDBACK.controls[i]` blocks in 32-bit words (`0x10 / 4`).
    pub const TRANSFORM_FEEDBACK_CONTROL_STRIDE: u16 = 0x0004;
    /// `TRANSFORM_FEEDBACK_ENABLED` (`0x0744 / 4`).
    pub const TRANSFORM_FEEDBACK_ENABLE: u16 = 0x01D1;
    /// Ampere 3D `SET_MESH_CONTROL` (`0x114C / 4`).
    pub const SET_MESH_CONTROL: u16 = super::ampere_3d_reg::SET_MESH_CONTROL;
    /// `RT[0]` base (`0x0800 / 4`), stride `0x10` words (`8` render targets).
    pub const RT_BASE: u16 = 0x0200;
    /// Stride between consecutive `RT[i]` blocks in 32-bit words (`0x40 / 4`).
    pub const RT_STRIDE: u16 = 0x0010;
    /// `VIEWPORT_TRANSFORM[0]` base (`0x0A00 / 4`), stride `8` words (`scale_{x,y,z}`, `translate_{x,y,z}`, ...).
    pub const VIEWPORT_TRANSFORM_BASE: u16 = 0x0280;
    /// `VIEWPORTS[0]` base (`0x0C00 / 4`), stride `4` words.
    pub const VIEWPORT_BASE: u16 = 0x0300;
    /// `VERTEX_BUFFER_FIRST` (`0x0D74 / 4`).
    pub const VERTEX_BUFFER_FIRST: u16 = 0x035D;
    /// `VERTEX_BUFFER_COUNT` (`0x0D78 / 4`).
    pub const VERTEX_BUFFER_COUNT: u16 = 0x035E;
    /// `DEPTH_MODE` (`0x0D7C / 4`: `0 = MinusOneToOne`, `1 = ZeroToOne`, default `1`).
    pub const DEPTH_MODE: u16 = 0x035F;
    /// `CLEAR_COLOR[0]` (`0x0D80 / 4`, 4 `f32` words).
    pub const CLEAR_COLOR_BASE: u16 = 0x0360;
    /// `CLEAR_DEPTH` (`0x0D90 / 4`).
    pub const CLEAR_DEPTH: u16 = 0x0364;
    /// `CLEAR_STENCIL` (`0x0DA0 / 4`).
    pub const CLEAR_STENCIL: u16 = 0x0368;
    /// `POLYGON_MODE_FRONT` (`0x0DAC / 4`: `0x1B00=Point, 0x1B01=Line, 0x1B02=Fill`, default `0x1B02`).
    pub const POLYGON_MODE_FRONT: u16 = 0x036B;
    /// `POLYGON_MODE_BACK` (`0x0DB0 / 4`: `0x1B00=Point, 0x1B01=Line, 0x1B02=Fill`, default `0x1B02`).
    pub const POLYGON_MODE_BACK: u16 = 0x036C;
    /// `POLYGON_OFFSET_POINT_ENABLE` (`0x0DC0 / 4`).
    pub const POLYGON_OFFSET_POINT_ENABLE: u16 = 0x0370;
    /// `POLYGON_OFFSET_LINE_ENABLE` (`0x0DC4 / 4`).
    pub const POLYGON_OFFSET_LINE_ENABLE: u16 = 0x0371;
    /// `POLYGON_OFFSET_FILL_ENABLE` (`0x0DC8 / 4`).
    pub const POLYGON_OFFSET_FILL_ENABLE: u16 = 0x0372;
    /// `PATCH_VERTICES` (`0x0DCC / 4`: number of control points per tessellation patch).
    pub const PATCH_VERTICES: u16 = 0x0373;
    /// `FRAGMENT_BARRIER` (`0x0DE0 / 4`).
    pub const FRAGMENT_BARRIER: u16 = 0x0378;
    /// `SCISSOR_TEST[0]` base (`0x0E00 / 4`), stride `4` words.
    pub const SCISSOR_BASE: u16 = 0x0380;
    /// `STENCIL_BACK_REF` (`0x0F54 / 4`).
    pub const STENCIL_BACK_REF: u16 = 0x03D5;
    /// `STENCIL_BACK_MASK` (`0x0F58 / 4`, write mask).
    pub const STENCIL_BACK_MASK: u16 = 0x03D6;
    /// `STENCIL_BACK_FUNC_MASK` (`0x0F5C / 4`, compare mask).
    pub const STENCIL_BACK_FUNC_MASK: u16 = 0x03D7;
    /// `TILED_CACHE_BARRIER` (`0x0F7C / 4`).
    pub const TILED_CACHE_BARRIER: u16 = 0x03DF;
    /// `COLOR_MASK_COMMON` (`0x0F90 / 4`).
    pub const COLOR_MASK_COMMON: u16 = 0x03E4;
    /// `DEPTH_BOUNDS` base (`0x0F9C / 4`: `min`, `max` IEEE-754 `f32`, default `0.0..=1.0`).
    pub const DEPTH_BOUNDS_BASE: u16 = 0x03E7;
    /// `ZETA` base (`0x0FE0 / 4`: `addr_hi`, `addr_lo`, `format`, `tile_mode`, `array_pitch`).
    pub const ZETA_BASE: u16 = 0x03F8;
    /// `SURFACE_CLIP_HORIZONTAL` (`0x0FF4 / 4`: `low_u16` = `x`, `high_u16` = `width`).
    pub const SURFACE_CLIP_HORIZONTAL: u16 = 0x03FD;
    /// `SURFACE_CLIP_VERTICAL` (`0x0FF8 / 4`: `low_u16` = `y`, `high_u16` = `height`).
    pub const SURFACE_CLIP_VERTICAL: u16 = 0x03FE;
    /// `CLEAR_CONTROL` (`0x10F8 / 4`: bit 8 = `use_scissor`).
    pub const CLEAR_CONTROL: u16 = 0x043E;
    /// `VERTEX_ATTRIB_FORMAT[0]` base (`0x1160 / 4`), `32` attributes.
    pub const VERTEX_ATTRIB_FORMAT_BASE: u16 = 0x0458;
    /// Last word of `DRAW_TEXTURE` (`0x10AC / 4`): starts the draw.
    pub const DRAW_TEXTURE_SRC_Y0: u16 = 0x042B;
    /// `INLINE_INDEX_4X8` (`0x1300 / 4`): four indices in the word.
    pub const INLINE_INDEX_4X8: u16 = 0x04C0;
    /// `DRAW_INLINE_INDEX` (`0x15E8 / 4`): one index in the word.
    pub const DRAW_INLINE_INDEX: u16 = 0x057A;
    /// `INLINE_INDEX_2X16` (`0x15EC / 4`): two indices in the word.
    pub const INLINE_INDEX_2X16: u16 = 0x057B;
    /// `VERTEX_ARRAY_INSTANCE_FIRST` (`0x1214 / 4`).
    pub const VERTEX_ARRAY_INSTANCE_FIRST: u16 = 0x0485;
    /// `VERTEX_ARRAY_INSTANCE_SUBSEQUENT` (`0x1218 / 4`).
    pub const VERTEX_ARRAY_INSTANCE_SUBSEQUENT: u16 = 0x0486;
    /// `RT_CONTROL` (`0x121C / 4`).
    pub const RT_CONTROL: u16 = 0x0487;
    /// `ZETA_SIZE` base (`0x1228 / 4`: `width`, `height`, `depth`).
    pub const ZETA_SIZE_BASE: u16 = 0x048A;
    /// `SAMPLER_BINDING` (`0x1234 / 4`: `0 = Independently`, `1 = ViaHeaderBinding`).
    pub const SAMPLER_BINDING: u16 = 0x048D;
    /// `POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK[0..8]`: a bit for each word of the attribute space that a
    /// pass-through geometry program does not copy.
    pub const POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK_BASE: u16 = 0x0490;
    /// `DEPTH_TEST_ENABLE` (`0x12CC / 4`).
    pub const DEPTH_TEST_ENABLE: u16 = 0x04B3;
    /// `BLEND_PER_TARGET_ENABLED` (`0x12E4 / 4`).
    pub const BLEND_PER_TARGET_ENABLED: u16 = 0x04B9;
    /// `DEPTH_WRITE_ENABLE` (`0x12E8 / 4`).
    pub const DEPTH_WRITE_ENABLE: u16 = 0x04BA;
    /// `ALPHA_TEST_ENABLED` (`0x12EC / 4`).
    pub const ALPHA_TEST_ENABLED: u16 = 0x04BB;
    /// `DEPTH_TEST_FUNC` (`0x130C / 4`).
    pub const DEPTH_TEST_FUNC: u16 = 0x04C3;
    /// `ALPHA_TEST_REF` (`0x1310 / 4`, IEEE-754 `f32`).
    pub const ALPHA_TEST_REF: u16 = 0x04C4;
    /// `ALPHA_TEST_FUNC` (`0x1314 / 4`, Maxwell `ComparisonOp`).
    pub const ALPHA_TEST_FUNC: u16 = 0x04C5;
    /// `BLEND_COLOR` base (`0x131C / 4`: `r`, `g`, `b`, `a` IEEE-754 `f32` words).
    pub const BLEND_COLOR_BASE: u16 = 0x04C7;
    /// `BLEND` common state base (`0x133C / 4`).
    pub const BLEND_BASE: u16 = 0x04CF;
    /// `BLEND.enable[0]` base (`0x1360 / 4`, `8` render targets).
    pub const BLEND_ENABLE_BASE: u16 = 0x04D8;
    /// `STENCIL_ENABLE` (`0x1380 / 4`).
    pub const STENCIL_ENABLE: u16 = 0x04E0;
    /// `STENCIL_FRONT_OP.fail` (`0x1384 / 4`).
    pub const STENCIL_FRONT_OP_FAIL: u16 = 0x04E1;
    /// `STENCIL_FRONT_OP.zfail` (`0x1388 / 4`).
    pub const STENCIL_FRONT_OP_ZFAIL: u16 = 0x04E2;
    /// `STENCIL_FRONT_OP.zpass` (`0x138C / 4`).
    pub const STENCIL_FRONT_OP_ZPASS: u16 = 0x04E3;
    /// `STENCIL_FRONT_OP.func` (`0x1390 / 4`).
    pub const STENCIL_FRONT_OP_FUNC: u16 = 0x04E4;
    /// `STENCIL_FRONT_REF` (`0x1394 / 4`).
    pub const STENCIL_FRONT_REF: u16 = 0x04E5;
    /// `STENCIL_FRONT_FUNC_MASK` (`0x1398 / 4`, compare mask).
    pub const STENCIL_FRONT_FUNC_MASK: u16 = 0x04E6;
    /// `STENCIL_FRONT_MASK` (`0x139C / 4`, write mask).
    pub const STENCIL_FRONT_MASK: u16 = 0x04E7;
    /// `WINDOW_ORIGIN` (`0x13AC / 4`: bit 0 = `mode`, bit 4 = `flip_y`).
    pub const WINDOW_ORIGIN: u16 = 0x04EB;
    /// `GLOBAL_BASE_VERTEX_INDEX` (`0x1434 / 4`).
    pub const GLOBAL_BASE_VERTEX_INDEX: u16 = 0x050D;
    /// `GLOBAL_BASE_INSTANCE_INDEX` (`0x1438 / 4`).
    pub const GLOBAL_BASE_INSTANCE_INDEX: u16 = 0x050E;
    /// `USER_CLIP_ENABLE` (`0x1510 / 4`: bits `[7:0]` = clip/cull plane `0..8` enable).
    pub const USER_CLIP_ENABLE: u16 = 0x0544;
    /// `POINT_SIZE` (`0x1518 / 4`, IEEE-754 `f32`, power-on default `1.0`).
    pub const POINT_SIZE: u16 = 0x0546;
    /// `POINT_SPRITE_ENABLE` (`0x1520 / 4`).
    pub const POINT_SPRITE_ENABLE: u16 = 0x0548;
    /// `ANTI_ALIAS_ENABLE` (`0x1534 / 4`).
    pub const ANTI_ALIAS_ENABLE: u16 = 0x054D;
    /// `ZETA_ENABLE` (`0x1538 / 4`).
    pub const ZETA_ENABLE: u16 = 0x054E;
    /// `ANTI_ALIAS_ALPHA_CONTROL` (`0x153C / 4`: bit 0 = `alpha_to_coverage`, bit 4 = `alpha_to_one`).
    pub const ANTI_ALIAS_ALPHA_CONTROL: u16 = 0x054F;
    /// `TEX_SAMPLER` (TSC pool) base (`0x155C / 4`: `addr_hi`, `addr_lo`, `limit`).
    pub const TEX_SAMPLER_BASE: u16 = 0x0557;
    /// `SLOPE_SCALE_DEPTH_BIAS` (`0x156C / 4`, IEEE-754 `f32`).
    pub const SLOPE_SCALE_DEPTH_BIAS: u16 = 0x055B;
    /// `TEX_HEADER` (TIC pool) base (`0x1574 / 4`: `addr_hi`, `addr_lo`, `limit`).
    pub const TEX_HEADER_BASE: u16 = 0x055D;
    /// `STENCIL_TWO_SIDE_ENABLE` (`0x1594 / 4`, power-on default `1`).
    pub const STENCIL_TWO_SIDE_ENABLE: u16 = 0x0565;
    /// `STENCIL_BACK_OP.fail` (`0x1598 / 4`).
    pub const STENCIL_BACK_OP_FAIL: u16 = 0x0566;
    /// `STENCIL_BACK_OP.zfail` (`0x159C / 4`).
    pub const STENCIL_BACK_OP_ZFAIL: u16 = 0x0567;
    /// `STENCIL_BACK_OP.zpass` (`0x15A0 / 4`).
    pub const STENCIL_BACK_OP_ZPASS: u16 = 0x0568;
    /// `STENCIL_BACK_OP.func` (`0x15A4 / 4`).
    pub const STENCIL_BACK_OP_FUNC: u16 = 0x0569;
    /// `RENDER_ENABLE_ADDRESS_HIGH` (`0x1550 / 4`), where the condition of modes `2..=4` lives.
    pub const RENDER_ENABLE_ADDRESS_HIGH: u16 = 0x0554;
    /// `RENDER_ENABLE_ADDRESS_LOW` (`0x1554 / 4`).
    pub const RENDER_ENABLE_ADDRESS_LOW: u16 = 0x0555;
    /// `RENDER_ENABLE_MODE` (`0x1558 / 4`: `0` = never, `1` = always, `2` = if the report is not
    /// zero, `3` / `4` = if the two reports at the address are equal / differ).
    pub const RENDER_ENABLE_MODE: u16 = 0x0556;
    /// `RENDER_ENABLE_OVERRIDE` (`0x1944 / 4`: `0` = use the mode, `1` = always, `2` = never).
    pub const RENDER_ENABLE_OVERRIDE: u16 = 0x0651;
    /// `ZPASS_PIXEL_COUNT_ENABLE` (`0x1514 / 4`): whether draws add to the depth-test counter.
    pub const ZPASS_PIXEL_COUNT_ENABLE: u16 = 0x0545;
    /// `CLEAR_REPORT_VALUE` (`0x1530 / 4`): zeroes the counter it names.
    pub const CLEAR_REPORT_VALUE: u16 = 0x054C;
    /// `FRAMEBUFFER_SRGB` (`0x15B8 / 4`, power-on default `1`).
    pub const FRAMEBUFFER_SRGB: u16 = 0x056E;
    /// `DEPTH_BIAS` (`0x15BC / 4`, IEEE-754 `f32`, 2x Vulkan constant depth bias factor).
    pub const DEPTH_BIAS: u16 = 0x056F;
    /// `ANTI_ALIAS_SAMPLES_MODE` (`0x15D0 / 4`, Maxwell `MsaaMode`).
    pub const ANTI_ALIAS_SAMPLES_MODE: u16 = 0x0574;
    /// `POINT_SPRITE` (`0x1604 / 4`: bit 2 = `origin`, `0 = Bottom`, `1 = Top`).
    pub const POINT_SPRITE: u16 = 0x0581;
    /// `PROGRAM_REGION` base (`0x1608 / 4`: `addr_hi`, `addr_lo`).
    pub const PROGRAM_REGION_BASE: u16 = 0x0582;
    /// `DRAW_END` (`0x1614 / 4`).
    pub const DRAW_END: u16 = 0x0585;
    /// `DRAW_BEGIN` (`0x1618 / 4`).
    pub const DRAW_BEGIN: u16 = 0x0586;
    /// `PRIMITIVE_RESTART.enabled` (`0x1644 / 4`).
    pub const PRIMITIVE_RESTART_ENABLE: u16 = 0x0591;
    /// `PRIMITIVE_RESTART.index` (`0x1648 / 4`).
    pub const PRIMITIVE_RESTART_INDEX: u16 = 0x0592;
    /// `INDEX_BUFFER` base (`0x17C8 / 4`: `start_hi`, `start_lo`, `limit_hi`, `limit_lo`, `format`, `first`, `count`).
    pub const INDEX_BUFFER_BASE: u16 = 0x05F2;
    /// `INDEX_BUFFER_COUNT` (`0x17E0 / 4`).
    pub const INDEX_BUFFER_COUNT: u16 = 0x05F8;
    /// `DRAW_INDEX_BUFFER32_BEGIN_END_INSTANCE_FIRST` (`0x17E4 / 4`): a whole indexed draw in one
    /// word (`first` 15:0, `count` 27:16, `topology` 31:28). The 16-bit and 8-bit forms follow it.
    pub const INDEX_BUFFER32_INSTANCE_FIRST: u16 = 0x05F9;
    /// `DRAW_INDEX_BUFFER8_BEGIN_END_INSTANCE_FIRST` (`0x17EC / 4`).
    pub const INDEX_BUFFER8_INSTANCE_FIRST: u16 = 0x05FB;
    /// `DRAW_INDEX_BUFFER32_BEGIN_END_INSTANCE_SUBSEQUENT` (`0x17F0 / 4`), then 16-bit and 8-bit.
    pub const INDEX_BUFFER32_INSTANCE_SUBSEQUENT: u16 = 0x05FC;
    /// `DRAW_INDEX_BUFFER8_BEGIN_END_INSTANCE_SUBSEQUENT` (`0x17F8 / 4`).
    pub const INDEX_BUFFER8_INSTANCE_SUBSEQUENT: u16 = 0x05FE;
    /// `DEPTH_BIAS_CLAMP` (`0x187C / 4`, IEEE-754 `f32`).
    pub const DEPTH_BIAS_CLAMP: u16 = 0x061F;
    /// `VERTEX_STREAM_INSTANCES[0]` base (`0x1880 / 4`), `32` streams.
    pub const VERTEX_STREAM_INSTANCES_BASE: u16 = 0x0620;
    /// `POINT_SIZE_ATTRIBUTE` (`0x1910 / 4`: bit 0 = program point-size enable).
    pub const POINT_SIZE_ATTRIBUTE: u16 = 0x0644;
    /// `GL_CULL_TEST_ENABLED` (`0x1918 / 4`).
    pub const GL_CULL_TEST_ENABLED: u16 = 0x0646;
    /// `GL_FRONT_FACE` (`0x191C / 4`).
    pub const GL_FRONT_FACE: u16 = 0x0647;
    /// `GL_CULL_FACE` (`0x1920 / 4`).
    pub const GL_CULL_FACE: u16 = 0x0648;
    /// `VIEWPORT_SCALE_OFFSET_ENABLED` (`0x192C / 4`, power-on default `1`).
    pub const VIEWPORT_SCALE_OFFSET_ENABLED: u16 = 0x064B;
    /// `VIEWPORT_CLIP_CONTROL` (`0x193C / 4`, power-on default `FrustumXYZ` = `3 << 11`).
    pub const VIEWPORT_CLIP_CONTROL: u16 = 0x064F;
    /// `USER_CLIP_OP` (`0x1940 / 4`: 8 planes at bit `plane * 4`, `0 = Clip`, `1 = Cull`).
    pub const USER_CLIP_OP: u16 = 0x0650;
    /// `PRIMITIVE_TOPOLOGY_CONTROL` (`0x1948 / 4`).
    pub const PRIMITIVE_TOPOLOGY_CONTROL: u16 = 0x0652;
    /// `LOGIC_OP.enable` (`0x19C4 / 4`).
    pub const LOGIC_OP_ENABLE: u16 = 0x0671;
    /// `LOGIC_OP.operation` (`0x19C8 / 4`: `0x1500..=0x150F`, power-on default `0x1503` = Copy).
    pub const LOGIC_OP_FUNC: u16 = 0x0672;
    /// `TOPOLOGY_OVERRIDE` (`0x1970 / 4`).
    pub const TOPOLOGY_OVERRIDE: u16 = 0x065C;
    /// `DEPTH_BOUNDS_ENABLE` (`0x19BC / 4`).
    pub const DEPTH_BOUNDS_ENABLE: u16 = 0x066F;
    /// `CLEAR_SURFACE` (`0x19D0 / 4`).
    pub const CLEAR_SURFACE: u16 = 0x0674;
    /// `COLOR_MASK[0]` base (`0x1A00 / 4`), `8` render targets.
    pub const COLOR_MASK_BASE: u16 = 0x0680;
    /// `REPORT_SEMAPHORE` base (`0x1B00 / 4`: `addr_hi`, `addr_lo`, `payload`, `query`).
    pub const REPORT_SEMAPHORE_BASE: u16 = 0x06C0;
    /// `REPORT_SEMAPHORE_QUERY` trigger (`0x1B0C / 4`).
    pub const REPORT_SEMAPHORE_QUERY: u16 = 0x06C3;
    /// `VERTEX_STREAMS[0]` base (`0x1C00 / 4`), stride `4` words (`32` streams).
    pub const VERTEX_STREAMS_BASE: u16 = 0x0700;
    /// `BLEND_PER_TARGET[0]` base (`0x1E00 / 4`), stride `8` words (`8` render targets).
    pub const BLEND_PER_TARGET_BASE: u16 = 0x0780;
    /// `VERTEX_STREAM_LIMITS[0]` base (`0x1F00 / 4`), stride `2` words (`32` streams).
    pub const VERTEX_STREAM_LIMITS_BASE: u16 = 0x07C0;
    /// `PIPELINES[0]` base (`0x2000 / 4`), stride `0x10` words (`6` shader stages).
    pub const PIPELINES_BASE: u16 = 0x0800;
    /// Stride between consecutive `PIPELINES[i]` blocks in 32-bit words (`0x40 / 4`).
    pub const PIPELINES_STRIDE: u16 = 0x0010;
    /// `PIPELINES[2]` (`TessellationInit` / TCS, `0x2080 / 4`).
    pub const PIPELINE_TCS_BASE: u16 = 0x0820;
    /// `PIPELINES[3]` (`Tessellation` / TES, `0x20C0 / 4`).
    pub const PIPELINE_TES_BASE: u16 = 0x0830;
    /// `PIPELINES[4]` (`Geometry` / GS, `0x2100 / 4`).
    pub const PIPELINE_GS_BASE: u16 = 0x0840;
    /// `FALCON_FIRMWARE_CALL4` (`0x2310 / 4`).
    pub const FALCON_FIRMWARE_CALL4: u16 = 0x08C4;
    /// `CONST_BUFFER_SIZE` (`0x2380 / 4`).
    pub const CONST_BUFFER_SIZE: u16 = 0x08E0;
    /// `CONST_BUFFER_ADDRESS_HIGH` (`0x2384 / 4`).
    pub const CONST_BUFFER_ADDRESS_HIGH: u16 = 0x08E1;
    /// `CONST_BUFFER_ADDRESS_LOW` (`0x2388 / 4`).
    pub const CONST_BUFFER_ADDRESS_LOW: u16 = 0x08E2;
    /// `CONST_BUFFER_OFFSET` (`0x238C / 4`).
    pub const CONST_BUFFER_OFFSET: u16 = 0x08E3;
    /// First `CONST_BUFFER_DATA` word (`0x2390 / 4`).
    pub const CONST_BUFFER_DATA_FIRST: u16 = 0x08E4;
    /// Last `CONST_BUFFER_DATA` word (`0x23CC / 4`).
    pub const CONST_BUFFER_DATA_LAST: u16 = 0x08F3;
    /// `BIND_GROUPS[0]` base (`0x2400 / 4`), stride `8` words (`5` shader stages).
    pub const BIND_GROUPS_BASE: u16 = 0x0900;
    /// Stride between consecutive `BIND_GROUPS[stage]` blocks in 32-bit words (`0x20 / 4`).
    pub const BIND_GROUP_STRIDE: u16 = 0x0008;
    /// Offset of `BIND_GROUPS[stage].CONSTANT_BUFFER` (`raw_config`) in 32-bit words (`0x10 / 4`).
    pub const BIND_GROUP_CB_OFFSET: u16 = 0x0004;
    /// `BINDLESS_TEXTURE_CONST_BUFFER_SLOT` (`0x2608 / 4`).
    pub const BINDLESS_TEXTURE_CONST_BUFFER_SLOT: u16 = 0x0982;
    /// `STREAM_OUT_LAYOUT[0][0]` base (`0x2800 / 4`), stride `32` words (`4` buffers × `32` words).
    pub const STREAM_OUT_LAYOUT_BASE: u16 = 0x0A00;
    /// Stride between consecutive `STREAM_OUT_LAYOUT[i]` tables in 32-bit words (`0x80 / 4`).
    pub const STREAM_OUT_LAYOUT_STRIDE: u16 = 0x0020;
    /// `SHADOW_SCRATCH[0]` (`0x3400 / 4`).
    pub const SHADOW_SCRATCH_BASE: u16 = 0x0D00;
    /// First MME macro dispatch/argument method (`0x0E00`).
    pub const MACRO_REGISTERS_START: u16 = 0x0E00;
}

const MAX_MACRO_PARAMS: usize = 4096;
pub(super) const DEFAULT_MAX_INLINE_UPLOAD_BYTES: usize = 4 * 1024 * 1024;
pub const NUM_RENDER_TARGETS: usize = 8;
const NUM_VERTEX_STREAMS: usize = 32;
const NUM_VERTEX_ATTRIBS: usize = 32;
const NUM_SHADER_STAGES: usize = 6;
/// Number of Maxwell 3D `BIND_GROUPS` shader stages (`Vertex`, `TessControl`, `TessEval`,
/// `Geometry`, `Fragment`).
pub const NUM_BIND_GROUP_STAGES: usize = 5;
/// Number of shader-visible constant buffer slots per stage (`0..18`).
pub const MAX_CONST_BUFFER_SLOTS: usize = 18;
/// Number of Maxwell 3D transform feedback (stream-out) buffer bindings (`0..4`).
pub const NUM_TRANSFORM_FEEDBACK_BUFFERS: usize = 4;
/// Number of packed 32-bit `STREAM_OUT_LAYOUT` words per transform feedback buffer (`32` words = `128` byte slots).
pub const STREAM_OUT_LAYOUT_WORDS: usize = 32;

static NEXT_ROOT_TABLE_CACHE_TAG: AtomicU64 = AtomicU64::new(1);

/// Switch 2 / Ampere 3D inline root tables (`0x0141` selector, `0x0142` data word),
/// mapped to constant buffer banks `24..=31` (8 tables × 256 bytes = 64 `u32` words each).
///
/// Reference: `Vibeden/src/video_core/native_root_table.h`.
#[derive(Debug, Clone)]
pub struct NativeRootTables {
    tables: [[u32; Self::WORDS_PER_TABLE]; Self::COUNT],
    generations: [u64; Self::COUNT],
    overall_gen: u64,
    owner_exec_id: u64,
    cache_tag: u64,
    selected: usize,
    offset: usize,
}

impl PartialEq for NativeRootTables {
    fn eq(&self, other: &Self) -> bool {
        self.tables == other.tables
            && self.generations == other.generations
            && self.selected == other.selected
            && self.offset == other.offset
    }
}

impl Eq for NativeRootTables {}

impl Default for NativeRootTables {
    fn default() -> Self {
        Self::new()
    }
}

impl SaveState for NativeRootTables {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.tables.save(w)?;
        self.selected.save(w)?;
        self.offset.save(w)
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let mut tables = Self::new();
        tables.restore(r)?;
        Ok(tables)
    }

    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        self.tables.restore(r)?;
        self.selected.restore(r)?;
        self.offset.restore(r)?;
        self.overall_gen = self.overall_gen.saturating_add(1);
        self.generations = [self.overall_gen; Self::COUNT];
        self.cache_tag = NEXT_ROOT_TABLE_CACHE_TAG
            .fetch_add(1, Ordering::Relaxed)
            .max(1);
        Ok(())
    }
}

impl NativeRootTables {
    /// First constant buffer bank index mapped to native root tables (`24`).
    pub const FIRST_BANK: u32 = 24;
    /// Number of native root table banks (`8`: banks `24..=31`).
    pub const COUNT: usize = 8;
    const COUNT_U32: u32 = 8;
    /// Size of each root table in bytes (`256`).
    pub const SIZE_BYTES: usize = 256;
    /// Size of each root table in 32-bit words (`64`).
    pub const WORDS_PER_TABLE: usize = Self::SIZE_BYTES / 4;
    /// `SET_ROOT_TABLE_SELECTOR` method word offset (`0x0504 / 4 = 0x0141`).
    pub const SELECTOR_METHOD: u16 = ampere_3d_reg::SET_ROOT_TABLE_SELECTOR;
    /// `SET_ROOT_TABLE_DATA` method word offset (`0x0508 / 4 = 0x0142`).
    pub const LOAD_METHOD: u16 = ampere_3d_reg::SET_ROOT_TABLE_DATA;

    /// Creates zero-initialized root tables for banks `24..=31`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tables: [[0_u32; Self::WORDS_PER_TABLE]; Self::COUNT],
            generations: [0_u64; Self::COUNT],
            overall_gen: 0,
            owner_exec_id: 0,
            cache_tag: 0,
            selected: 0,
            offset: 0,
        }
    }

    /// Creates zero-initialized root tables stamped with a process-unique cache tag so back-end
    /// constant-buffer caches can hit on `(cache_tag, bank_generation)` without a 256-byte compare.
    #[must_use]
    pub fn new_tagged() -> Self {
        let mut tables = Self::new();
        tables.cache_tag = NEXT_ROOT_TABLE_CACHE_TAG
            .fetch_add(1, Ordering::Relaxed)
            .max(1);
        tables
    }

    /// Process-unique timeline tag for `(cache_tag, generation(bank))` cache validation (`0` = untagged).
    #[must_use]
    pub const fn cache_tag(&self) -> u64 {
        self.cache_tag
    }

    /// Returns `true` if `bank` lies in `24..=31`.
    #[must_use]
    pub const fn is_bank(bank: u32) -> bool {
        bank >= Self::FIRST_BANK && bank.wrapping_sub(Self::FIRST_BANK) < Self::COUNT_U32
    }

    /// Handles `SET_ROOT_TABLE_SELECTOR` (`0x0141`): selects bank index (`bits [2:0]`) and byte
    /// offset (`bits [15:8]`).
    pub fn select(&mut self, value: u32) {
        self.selected = (value & 7) as usize;
        self.offset = ((value >> 8) & 0xFF) as usize;
    }

    /// Handles `SET_ROOT_TABLE_DATA` (`0x0142`): writes one 32-bit word at `(selected, offset)`
    /// and advances `offset` by `4`. Returns `false` if `offset` is misaligned or `>= 256`.
    pub fn load(&mut self, value: u32) -> bool {
        self.load_with_undo(value, None)
    }

    pub(crate) fn selected_offset(&self) -> (usize, usize) {
        (self.selected, self.offset)
    }

    pub(crate) fn load_slice(&mut self, words: &[u32]) -> bool {
        if words.is_empty() {
            return true;
        }
        let byte_len = words.len().saturating_mul(4);
        if !self.offset.is_multiple_of(4) || self.offset.saturating_add(byte_len) > Self::SIZE_BYTES
        {
            return false;
        }
        let start_word = self.offset / 4;
        let end_word = start_word.saturating_add(words.len());
        if let Some(table) = self.tables.get_mut(self.selected)
            && let Some(dst_slice) = table.get_mut(start_word..end_word)
        {
            let mut changed = false;
            for (dst, &val) in dst_slice.iter_mut().zip(words.iter()) {
                if *dst != val {
                    *dst = val;
                    changed = true;
                }
            }
            if changed && let Some(gen_slot) = self.generations.get_mut(self.selected) {
                *gen_slot = gen_slot.wrapping_add(1);
                self.overall_gen = self.overall_gen.wrapping_add(1);
            }
            self.offset = self.offset.saturating_add(byte_len);
            return true;
        }
        false
    }

    pub(crate) fn load_with_undo(
        &mut self,
        value: u32,
        undo: Option<&mut Vec<(usize, usize, u32, u64)>>,
    ) -> bool {
        if !self.offset.is_multiple_of(4) || self.offset >= Self::SIZE_BYTES {
            return false;
        }
        let word_idx = self.offset / 4;
        if let Some(table) = self.tables.get_mut(self.selected)
            && let Some(dst) = table.get_mut(word_idx)
        {
            if *dst != value {
                let prev_val = *dst;
                let prev_gen = self.generations.get(self.selected).copied().unwrap_or(0);
                if let Some(log) = undo {
                    log.push((self.selected, word_idx, prev_val, prev_gen));
                }
                *dst = value;
                if let Some(gen_slot) = self.generations.get_mut(self.selected) {
                    *gen_slot = gen_slot.wrapping_add(1);
                    self.overall_gen = self.overall_gen.wrapping_add(1);
                }
            }
            self.offset = self.offset.saturating_add(4);
            return true;
        }
        false
    }

    pub(crate) fn restore_undo(
        &mut self,
        prev_selected: usize,
        prev_offset: usize,
        undo: &[(usize, usize, u32, u64)],
    ) {
        for &(bank, word_idx, prev_val, _prev_gen) in undo.iter().rev() {
            if let Some(table) = self.tables.get_mut(bank)
                && let Some(dst) = table.get_mut(word_idx)
            {
                *dst = prev_val;
            }
            if let Some(gen_slot) = self.generations.get_mut(bank) {
                *gen_slot = gen_slot.wrapping_add(1);
            }
        }
        if !undo.is_empty() {
            self.overall_gen = self.overall_gen.wrapping_add(1);
        }
        self.selected = prev_selected;
        self.offset = prev_offset;
    }

    /// Incrementally copies only banks whose monotonic generation counter differs from `src`.
    pub fn sync_from(&mut self, src: &Self) {
        if self.overall_gen == src.overall_gen
            && self.overall_gen != u64::MAX
            && self.cache_tag == src.cache_tag
        {
            self.selected = src.selected;
            self.offset = src.offset;
            return;
        }
        if self.cache_tag != src.cache_tag {
            self.copy_from(src);
            return;
        }
        let ours = self.generations.iter_mut().zip(&mut self.tables);
        let theirs = src.generations.iter().zip(&src.tables);
        for ((generation, table), (src_generation, src_table)) in ours.zip(theirs) {
            if generation != src_generation {
                *table = *src_table;
                *generation = *src_generation;
            }
        }
        self.overall_gen = src.overall_gen;
        self.selected = src.selected;
        self.offset = src.offset;
    }

    /// Incrementally syncs from `src` when `self` was last populated by `exec_id` (`!= 0`), or
    /// performs a full copy and stamps `owner_exec_id` otherwise.
    pub(crate) fn sync_from_exec(&mut self, src: &Self, exec_id: u64) {
        if exec_id != 0 && self.owner_exec_id == exec_id {
            self.sync_from(src);
        } else {
            self.copy_from(src);
            self.owner_exec_id = exec_id;
        }
    }

    /// Unconditionally copies all 8 root tables and generations from `src` (safe across untagged
    /// cross-channel pool recycling and macro rollbacks).
    pub(crate) fn copy_from(&mut self, src: &Self) {
        self.tables = src.tables;
        self.generations = src.generations;
        self.overall_gen = src.overall_gen;
        self.owner_exec_id = src.owner_exec_id;
        self.cache_tag = src.cache_tag;
        self.selected = src.selected;
        self.offset = src.offset;
    }

    /// Returns the mutation generation counter for constant buffer `bank` (`24..=31`), or `0`.
    #[must_use]
    pub fn generation(&self, bank: u32) -> u64 {
        if !Self::is_bank(bank) {
            return 0;
        }
        let idx = bank.wrapping_sub(Self::FIRST_BANK) as usize;
        self.generations.get(idx).copied().unwrap_or(0)
    }

    /// Returns the 64-word (`256`-byte) table for constant buffer `bank` (`24..=31`), if in range.
    #[must_use]
    pub fn data(&self, bank: u32) -> Option<&[u32; Self::WORDS_PER_TABLE]> {
        if !Self::is_bank(bank) {
            return None;
        }
        let idx = bank.wrapping_sub(Self::FIRST_BANK) as usize;
        self.tables.get(idx)
    }

    /// Returns all 8 root tables (`banks 24..=31`).
    #[must_use]
    pub const fn tables(&self) -> &[[u32; Self::WORDS_PER_TABLE]; Self::COUNT] {
        &self.tables
    }

    /// Returns all 8 bank mutation generations (`banks 24..=31`).
    #[must_use]
    pub const fn generations(&self) -> &[u64; Self::COUNT] {
        &self.generations
    }

    /// Returns a monotonic counter incremented on every mutation of any root table bank.
    #[must_use]
    pub const fn overall_gen(&self) -> u64 {
        self.overall_gen
    }

    /// Replaces the table contents and generation counter for `bank` (`24..=31`).
    pub fn set_bank(&mut self, bank: u32, data: [u32; Self::WORDS_PER_TABLE], generation: u64) {
        if !Self::is_bank(bank) {
            return;
        }
        let idx = bank.wrapping_sub(Self::FIRST_BANK) as usize;
        if let Some(slot) = self.tables.get_mut(idx) {
            *slot = data;
        }
        if let Some(gen_slot) = self.generations.get_mut(idx) {
            *gen_slot = generation;
        }
        self.overall_gen = u64::MAX;
        self.overall_gen = self.overall_gen.wrapping_add(1);
    }

    /// Reads one aligned 32-bit word from `bank` (`24..=31`) at `byte_offset`, returning `0` if
    /// out of range or misaligned.
    #[must_use]
    pub fn read(&self, bank: u32, byte_offset: u32) -> u32 {
        let off = byte_offset as usize;
        if !Self::is_bank(bank) || !off.is_multiple_of(4) || off >= Self::SIZE_BYTES {
            return 0;
        }
        self.data(bank)
            .and_then(|table| table.get(off / 4))
            .copied()
            .unwrap_or(0)
    }
}

/// Memory layout of a Maxwell 3D render target or depth/stencil surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dSurfaceLayout {
    /// Pitch-linear surface (`tile_mode.is_pitch_linear == 1`).
    Linear,
    /// Tegra block-linear tiled surface (`tile_mode.is_pitch_linear == 0`).
    BlockLinear {
        /// Log2 block height in GOBs (`0..=5`).
        block_height_log2: u8,
        /// Log2 block depth in slices (`0..=5`).
        block_depth_log2: u8,
    },
}

/// Decoded Maxwell 3D color render target (`RT[0..8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dRenderTarget {
    /// Render-target slot (`0..8`).
    pub slot: u8,
    /// 40-bit GPU virtual address.
    pub address: GpuVAddr,
    /// Width in pixels (block-linear) or pitch in bytes (linear).
    pub width: u32,
    /// Height in rows.
    pub height: u32,
    /// Array/volume depth (`>= 1`).
    pub depth: u16,
    /// Byte stride between array layers (`RT[i].ARRAY_PITCH * 4`, `0` if unset).
    pub layer_stride: u32,
    /// `true` when `TILE_MODE.dim_control == DefineDepthSize` or `RT[i].volume != 0` (3D volume).
    pub is_volume: bool,
    /// Raw Maxwell `RenderTargetFormat` code.
    pub format: u32,
    /// Linear vs block-linear layout.
    pub layout: Maxwell3dSurfaceLayout,
    /// Validated GPU virtual address footprint.
    pub range: GpuVAddrRange,
}

/// Decoded Maxwell 3D depth/stencil (`ZETA`) surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dZetaTarget {
    /// 40-bit GPU virtual address.
    pub address: GpuVAddr,
    /// Width in pixels.
    pub width: u32,
    /// Height in rows.
    pub height: u32,
    /// Array depth (`>= 1`).
    pub depth: u16,
    /// Byte stride between array layers (`ZETA.ARRAY_PITCH * 4`, `0` if unset).
    pub layer_stride: u32,
    /// `true` when `ZETA.TILE_MODE.dim_control == DefineDepthSize` (3D volume).
    pub is_volume: bool,
    /// Raw Maxwell `DepthFormat` code.
    pub format: u32,
    /// Linear vs block-linear layout.
    pub layout: Maxwell3dSurfaceLayout,
    /// Whether `ZETA_ENABLE` is non-zero.
    pub enabled: bool,
    /// Validated GPU virtual address footprint.
    pub range: GpuVAddrRange,
}

/// Decoded Maxwell 3D `VIEWPORT_CLIP_CONTROL` register (`0x193C` / `0x064F`).
///
/// Bitfields verified against `Vibeden/src/video_core/engines/maxwell_3d.h:2294-2322`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dViewportClipControl {
    /// Bit 0 (`MIN_Z_ZERO_MAX_Z_ONE` / `depth_0_to_1`): clamp Z to `[0.0, 1.0]` instead of viewport clip Z.
    pub min_z_zero_max_z_one: bool,
    /// Bits 1..=2 (`GEOMETRY_GUARDBAND_Z`): `0 = SameAsXY`, `1 = Scale256`, `2 = Scale1`.
    pub geometry_guardband_z: u8,
    /// Bit 3 (`PIXEL_MIN_Z`): `0 = Clip`, `1 = Clamp`.
    pub pixel_min_z_clamp: bool,
    /// Bit 4 (`PIXEL_MAX_Z`): `0 = Clip`, `1 = Clamp`.
    pub pixel_max_z_clamp: bool,
    /// Bit 7 (`GEOMETRY_GUARDBAND`): `0 = Scale256`, `1 = Scale1`.
    pub geometry_guardband: u8,
    /// Bits 11..=13 (`GEOMETRY_CLIP`):
    /// `0=WZero, 1=Passthrough, 2=FrustumXY, 3=FrustumXYZ, 4=WZeroNoZCull, 5=FrustumZ, 6=WZeroTriFillOrClip`.
    pub geometry_clip: u8,
}

impl Maxwell3dViewportClipControl {
    /// Power-on default raw register value (`GeometryClip::FrustumXYZ` = `3 << 11`, depth clamp off).
    pub const DEFAULT_RAW: u32 = 3 << 11;

    /// Decodes a raw 32-bit `VIEWPORT_CLIP_CONTROL` (`0x064F`) register value.
    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        Self {
            min_z_zero_max_z_one: (raw & 1) != 0,
            geometry_guardband_z: ((raw >> 1) & 0x3) as u8,
            pixel_min_z_clamp: ((raw >> 3) & 1) != 0,
            pixel_max_z_clamp: ((raw >> 4) & 1) != 0,
            geometry_guardband: ((raw >> 7) & 1) as u8,
            geometry_clip: ((raw >> 11) & 0x7) as u8,
        }
    }

    /// Resolves whether Vulkan `depthClampEnable` is enabled for this `geometry_clip` mode
    /// (`Vibeden fixed_pipeline_state.cpp:388-393`, `vk_rasterizer.cpp:10609-10614`).
    /// Returns `None` for the reserved encoding `7` so callers fail closed.
    #[must_use]
    pub const fn depth_clamp_enable(self) -> Option<bool> {
        match self.geometry_clip {
            0 | 2 | 4 | 6 => Some(true),
            1 | 3 | 5 => Some(false),
            _ => None,
        }
    }
}

impl Default for Maxwell3dViewportClipControl {
    fn default() -> Self {
        Self::from_raw(Self::DEFAULT_RAW)
    }
}

/// Decoded Maxwell 3D viewport (`VIEWPORTS[0]` + `VIEWPORT_CLIP_CONTROL`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dViewport {
    /// Viewport X origin in pixels.
    pub x: u16,
    /// Viewport width in pixels.
    pub width: u16,
    /// Viewport Y origin in pixels.
    pub y: u16,
    /// Viewport height in pixels.
    pub height: u16,
    /// IEEE-754 bit pattern of `depth_range_near` (`VIEWPORT_CLIP_MIN_Z[0]`, default `0.0`).
    pub depth_near_bits: u32,
    /// IEEE-754 bit pattern of `depth_range_far` (`VIEWPORT_CLIP_MAX_Z[0]`, default `1.0`).
    pub depth_far_bits: u32,
    /// Decoded `VIEWPORT_CLIP_CONTROL` (`0x193C` / `0x064F`).
    pub clip_control: Maxwell3dViewportClipControl,
}

/// Decoded Maxwell 3D scissor rectangle (`SCISSOR_TEST[0]`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dScissor {
    /// Whether scissor test is enabled.
    pub enabled: bool,
    /// Minimum X coordinate.
    pub min_x: u16,
    /// Maximum X coordinate.
    pub max_x: u16,
    /// Minimum Y coordinate.
    pub min_y: u16,
    /// Maximum Y coordinate.
    pub max_y: u16,
}

/// Decoded TIC or TSC descriptor pool base address and entry limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dDescriptorPool {
    /// 40-bit base GPU virtual address.
    pub address: GpuVAddr,
    /// Entry limit register value.
    pub limit: u32,
}

/// Bound per-stage Maxwell 3D constant buffer slot (`BIND_GROUPS[stage].CONSTANT_BUFFER`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[derive(viberden_state::SaveState)]
pub struct Maxwell3dConstBufferBinding {
    /// 40-bit base GPU virtual address of the constant buffer.
    pub address: GpuVAddr,
    /// Configured constant buffer size in bytes (`CONST_BUFFER_SIZE`).
    pub size: u32,
}

/// Decoded Maxwell 3D depth test/write state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dDepthState {
    /// Whether `DEPTH_TEST_ENABLE` is non-zero.
    pub test_enable: bool,
    /// Whether `DEPTH_WRITE_ENABLE` is non-zero.
    pub write_enable: bool,
    /// Raw Maxwell `ComparisonOp` code (`DEPTH_TEST_FUNC`).
    pub compare_func: u32,
    /// Whether `DEPTH_BOUNDS_ENABLE` (`0x066F`) is non-zero.
    pub bounds_test_enable: bool,
    /// Minimum depth bound IEEE-754 `f32` bits (`DEPTH_BOUNDS[0]`, `0x03E7`).
    pub bounds_min_bits: u32,
    /// Maximum depth bound IEEE-754 `f32` bits (`DEPTH_BOUNDS[1]`, `0x03E8`, default `1.0`).
    pub bounds_max_bits: u32,
}

/// Decoded Maxwell 3D fixed-function alpha-test state (`ALPHA_TEST_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dAlphaTestState {
    /// Whether `ALPHA_TEST_ENABLED` (`0x04BB`) is non-zero.
    pub enable: bool,
    /// Raw Maxwell `ComparisonOp` code (`ALPHA_TEST_FUNC`, `0x04C5`).
    pub func: u32,
    /// Reference alpha IEEE-754 `f32` bits (`ALPHA_TEST_REF`, `0x04C4`).
    pub ref_bits: u32,
}

impl Default for Maxwell3dAlphaTestState {
    fn default() -> Self {
        Self {
            enable: false,
            func: 0x207, // Always_GL
            ref_bits: 0,
        }
    }
}

/// Decoded Maxwell 3D RT[0] blend and color write-mask state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dBlendState {
    /// Whether RT[0] blending is enabled (`BLEND.enable[0]`).
    pub enable: bool,
    /// Raw Maxwell `Blend::Equation` code for RGB.
    pub color_op: u32,
    /// Raw Maxwell `Blend::Factor` code for source RGB.
    pub src_color_factor: u32,
    /// Raw Maxwell `Blend::Factor` code for destination RGB.
    pub dst_color_factor: u32,
    /// Raw Maxwell `Blend::Equation` code for alpha.
    pub alpha_op: u32,
    /// Raw Maxwell `Blend::Factor` code for source alpha.
    pub src_alpha_factor: u32,
    /// Raw Maxwell `Blend::Factor` code for destination alpha.
    pub dst_alpha_factor: u32,
    /// Compact 4-bit RGBA write mask (`bit 0 = R`, `1 = G`, `2 = B`, `3 = A`).
    pub color_write_mask: u8,
}

/// Decoded active Maxwell 3D vertex stream (`VERTEX_STREAMS[i]` + `VERTEX_STREAM_LIMITS[i]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexStream {
    /// Vertex stream index (`0..32`).
    pub index: u8,
    /// 40-bit start GPU virtual address.
    pub gpu_va: GpuVAddr,
    /// 40-bit inclusive limit GPU virtual address.
    pub limit: GpuVAddr,
    /// Per-element stride in bytes (`bits [0..12)`).
    pub stride: u16,
    /// Whether `VERTEX_STREAM_INSTANCES[i] != 0` (per-instance stream rate).
    pub instanced: bool,
    /// Instance divisor (`frequency` when `instanced`, else `0`).
    pub divisor: u32,
    /// Validated GPU virtual address footprint.
    pub range: GpuVAddrRange,
}

/// Decoded active Maxwell 3D vertex attribute (`VERTEX_ATTRIB_FORMAT[i]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dVertexAttrib {
    /// Vertex attribute location (`0..32`).
    pub location: u8,
    /// Bound vertex stream index (`bits [0..5)`).
    pub stream: u8,
    /// Byte offset within the vertex element (`bits [7..21)`).
    pub offset: u16,
    /// Raw Maxwell `VertexAttribute::Size` code (`bits [21..27)`).
    pub size: u8,
    /// Raw Maxwell `VertexAttribute::Type` code (`bits [27..30)`).
    pub format: u8,
    /// Whether this attribute is constant across vertices (`bit 6`).
    pub constant: bool,
    /// Whether component order is BGRA (`bit 31`).
    pub bgra: bool,
}

/// Window origin mode (`WINDOW_ORIGIN.mode`, `0x04EB` bit 0).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dWindowOriginMode {
    /// Origin at upper-left (`0`, Vulkan/D3D convention).
    #[default]
    UpperLeft,
    /// Origin at lower-left (`1`, OpenGL convention).
    LowerLeft,
}

/// Decoded Maxwell 3D `WINDOW_ORIGIN` register (`0x04EB`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dWindowOrigin {
    /// Window origin mode (`bit 0`).
    pub mode: Maxwell3dWindowOriginMode,
    /// Whether Y is flipped (`bit 4`).
    pub flip_y: bool,
}

/// Size in bytes of a `DrawArraysIndirectCommand` (`4 * u32`).
pub const DRAW_ARRAYS_INDIRECT_COMMAND_BYTES: usize = 16;

/// Size in bytes of a `DrawElementsIndirectCommand` (`5 * u32`).
pub const DRAW_ELEMENTS_INDIRECT_COMMAND_BYTES: usize = 20;

/// Maxwell 3D (`0xB197`) graphics pipeline shader stage slot (`PIPELINES[0..6]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dShaderSlot {
    /// Slot 0 (`0x0800`): `VertexA`.
    VertexA,
    /// Slot 1 (`0x0810`): `VertexB` (always enabled on Maxwell hardware).
    VertexB,
    /// Slot 2 (`0x0820`): `TessellationInit` (Tessellation Control Shader / TCS).
    TessControl,
    /// Slot 3 (`0x0830`): `Tessellation` (Tessellation Evaluation Shader / TES).
    TessEval,
    /// Slot 4 (`0x0840`): `Geometry` (Geometry Shader / GS).
    Geometry,
    /// Slot 5 (`0x0850`): `Pixel` (Fragment Shader / FS).
    Fragment,
}

impl Maxwell3dShaderSlot {
    /// Returns the 0..6 slot index matching `PIPELINES[index]`.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::VertexA => 0,
            Self::VertexB => 1,
            Self::TessControl => 2,
            Self::TessEval => 3,
            Self::Geometry => 4,
            Self::Fragment => 5,
        }
    }

    /// Returns the register word base (`PIPELINES_BASE + slot * PIPELINES_STRIDE`).
    #[must_use]
    pub const fn base_reg(self) -> u16 {
        match self {
            Self::VertexA => maxwell3d_reg::PIPELINES_BASE,
            Self::VertexB => maxwell3d_reg::PIPELINES_BASE + maxwell3d_reg::PIPELINES_STRIDE,
            Self::TessControl => maxwell3d_reg::PIPELINE_TCS_BASE,
            Self::TessEval => maxwell3d_reg::PIPELINE_TES_BASE,
            Self::Geometry => maxwell3d_reg::PIPELINE_GS_BASE,
            Self::Fragment => maxwell3d_reg::PIPELINES_BASE + 5 * maxwell3d_reg::PIPELINES_STRIDE,
        }
    }
}

/// Decoded Maxwell 3D `PIPELINES[slot]` shader program state (`clb197.h` / `maxwell_3d.h:2535`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dPipelineStage {
    /// Target shader slot (`0..6`).
    pub slot: Maxwell3dShaderSlot,
    /// Whether the stage is enabled (`enable` bit 0, or unconditionally `true` for `VertexB`).
    pub enabled: bool,
    /// Hardware `ShaderType` nibble (`bits [7:4]`).
    pub program_type: u8,
    /// Byte offset relative to `PROGRAM_REGION` (`+1`).
    pub offset: u32,
    /// General-purpose register count (`+3`).
    pub register_count: u32,
    /// Constant buffer bind group index (`+4`).
    pub binding_group: u32,
}

/// Maxwell 3D tessellation domain (`TESS_MODE` bits `[1:0]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dTessDomain {
    /// `Isolines` (`0`).
    Isolines,
    /// `Triangles` (`1`).
    Triangles,
    /// `Quads` (`2`).
    Quads,
}

/// Maxwell 3D tessellation partition spacing (`TESS_MODE` bits `[5:4]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dTessSpacing {
    /// `Integer` / equal spacing (`0`).
    Integer,
    /// `FractionalOdd` (`1`).
    FractionalOdd,
    /// `FractionalEven` (`2`).
    FractionalEven,
}

/// Maxwell 3D tessellation output primitive topology (`TESS_MODE` bits `[9:8]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dTessOutputPrimitives {
    /// `Points` (`0`).
    Points,
    /// `Lines` (`1`).
    Lines,
    /// `TrianglesCw` (`2`).
    TrianglesCw,
    /// `TrianglesCcw` (`3`).
    TrianglesCcw,
}

/// Decoded Maxwell 3D tessellation mode, default levels, and patch vertex count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dTessellationState {
    /// Tessellation domain (`TESS_MODE[1:0]`).
    pub domain: Maxwell3dTessDomain,
    /// Tessellation spacing (`TESS_MODE[5:4]`).
    pub spacing: Maxwell3dTessSpacing,
    /// Tessellation output primitives (`TESS_MODE[9:8]`).
    pub output_primitives: Maxwell3dTessOutputPrimitives,
    /// IEEE-754 `f32` bit patterns of `TESS_LEVEL_OUTER[0..4]`.
    pub level_outer_bits: [u32; 4],
    /// IEEE-754 `f32` bit patterns of `TESS_LEVEL_INNER[0..2]`.
    pub level_inner_bits: [u32; 2],
    /// Patch control point count (`PATCH_VERTICES`, `0x0373`).
    pub patch_vertices: u32,
}

/// Decoded 16-byte `DrawArraysIndirectCommand` (`count`, `instance_count`, `first`, `base_instance`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawArraysIndirectCommand {
    /// Number of vertices to draw.
    pub count: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
    /// Starting vertex index.
    pub first: u32,
    /// Base instance index.
    pub base_instance: u32,
}

impl DrawArraysIndirectCommand {
    /// Decodes a 16-byte little-endian `DrawArraysIndirectCommand`, failing closed on wrong length.
    pub fn decode_le_bytes(bytes: &[u8]) -> Result<Self, MaxwellFrontError> {
        let [
            c0,
            c1,
            c2,
            c3,
            i0,
            i1,
            i2,
            i3,
            f0,
            f1,
            f2,
            f3,
            b0,
            b1,
            b2,
            b3,
        ] = *bytes
        else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "DrawArraysIndirectCommand requires exactly 16 bytes",
            ));
        };
        Ok(Self {
            count: u32::from_le_bytes([c0, c1, c2, c3]),
            instance_count: u32::from_le_bytes([i0, i1, i2, i3]),
            first: u32::from_le_bytes([f0, f1, f2, f3]),
            base_instance: u32::from_le_bytes([b0, b1, b2, b3]),
        })
    }
}

/// Decoded 20-byte `DrawElementsIndirectCommand`
/// (`count`, `instance_count`, `first_index`, `base_vertex`, `base_instance`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DrawElementsIndirectCommand {
    /// Number of indices to draw.
    pub count: u32,
    /// Number of instances to draw.
    pub instance_count: u32,
    /// Starting index offset.
    pub first_index: u32,
    /// Signed base vertex offset added to each fetched index.
    pub base_vertex: i32,
    /// Base instance index.
    pub base_instance: u32,
}

impl DrawElementsIndirectCommand {
    /// Decodes a 20-byte little-endian `DrawElementsIndirectCommand`, failing closed on wrong length.
    pub fn decode_le_bytes(bytes: &[u8]) -> Result<Self, MaxwellFrontError> {
        let [
            c0,
            c1,
            c2,
            c3,
            i0,
            i1,
            i2,
            i3,
            f0,
            f1,
            f2,
            f3,
            v0,
            v1,
            v2,
            v3,
            b0,
            b1,
            b2,
            b3,
        ] = *bytes
        else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "DrawElementsIndirectCommand requires exactly 20 bytes",
            ));
        };
        Ok(Self {
            count: u32::from_le_bytes([c0, c1, c2, c3]),
            instance_count: u32::from_le_bytes([i0, i1, i2, i3]),
            first_index: u32::from_le_bytes([f0, f1, f2, f3]),
            base_vertex: i32::from_le_bytes([v0, v1, v2, v3]),
            base_instance: u32::from_le_bytes([b0, b1, b2, b3]),
        })
    }
}

/// Validates a strided indirect draw buffer GPU VA range (`draw_count` commands of `min_cmd_bytes`).
pub fn validate_indirect_draw_range(
    base_va: GpuVAddr,
    draw_count: u32,
    stride: u32,
    min_cmd_bytes: u32,
) -> Result<GpuVAddrRange, MaxwellFrontError> {
    if draw_count == 0 || min_cmd_bytes == 0 || stride < min_cmd_bytes {
        return Err(MaxwellFrontError::InvalidEngineConfig(
            "invalid indirect draw count or stride",
        ));
    }
    let span_before_last = u64::from(draw_count.wrapping_sub(1))
        .checked_mul(u64::from(stride))
        .ok_or(MaxwellFrontError::InvalidEngineConfig(
            "indirect draw buffer span overflow",
        ))?;
    let total_bytes = span_before_last
        .checked_add(u64::from(min_cmd_bytes))
        .ok_or(MaxwellFrontError::InvalidEngineConfig(
            "indirect draw buffer total byte length overflow",
        ))?;
    make_gpu_range(
        "maxwell3d_draw_indirect",
        base_va,
        ByteLen::new(total_bytes),
    )
}

/// Packs the 8-plane `USER_CLIP_OP` (`0x0650`) 4-bit-per-plane nibbles into an 8-bit mask
/// where bit `plane` is set iff nibble `plane` is non-zero (`0 = Clip`, non-zero = `Cull`/other).
const fn pack_user_clip_op_mask(raw: u32) -> u8 {
    let mut mask = 0_u8;
    let mut plane = 0_u32;
    let mut shift = 0_u32;
    while plane < 8 {
        if (raw.wrapping_shr(shift) & 0xF) != 0 {
            mask |= 1_u8 << plane;
        }
        plane = plane.wrapping_add(1);
        shift = shift.wrapping_add(4);
    }
    mask
}

/// Decoded Maxwell 3D `USER_CLIP_ENABLE` (`0x0544`) and `USER_CLIP_OP` (`0x0650`) state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Maxwell3dUserClipState {
    /// Bitmask of enabled user clip/cull planes (`0..8`, bits `[7:0]` of `USER_CLIP_ENABLE`).
    pub enable_mask: u8,
    /// Raw `USER_CLIP_OP` register (`bit plane * 4`: `0 = Clip`, `1 = Cull`).
    pub op_raw: u32,
}

impl Maxwell3dUserClipState {
    /// Returns `true` if user clip/cull plane `plane` (`0..8`) is enabled.
    #[must_use]
    pub const fn is_plane_enabled(self, plane: u8) -> bool {
        plane < 8 && (self.enable_mask.wrapping_shr(plane as u32) & 1) != 0
    }

    /// Returns `true` if plane `plane` (`0..8`) is configured as `Cull` (`1`) rather than `Clip` (`0`).
    #[must_use]
    pub const fn is_plane_cull(self, plane: u8) -> bool {
        plane < 8 && (self.op_raw.wrapping_shr((plane as u32).wrapping_mul(4)) & 1) != 0
    }
}

/// Maxwell 3D MSAA sample layout (`ANTI_ALIAS_SAMPLES_MODE`, `0x15D0 / 4 = 0x0574`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Maxwell3dMsaaMode {
    /// 1x1 (1 sample, non-MSAA).
    Ms1x1,
    /// 2x1 (2 samples, including D3D variant).
    Ms2x1,
    /// 2x2 (4 samples, including VC4/VC12 variants).
    Ms2x2,
    /// 4x2 (8 samples, including D3D/VC8/VC24 variants).
    Ms4x2,
    /// 4x4 (16 samples).
    Ms4x4,
}

impl Maxwell3dMsaaMode {
    /// Decodes a raw `ANTI_ALIAS_SAMPLES_MODE` (`MsaaMode`) register value, failing closed on
    /// reserved encodings (`7`, `>= 12`).
    pub fn from_raw(raw: u32) -> Result<Self, MaxwellFrontError> {
        match raw {
            0 => Ok(Self::Ms1x1),
            1 | 5 => Ok(Self::Ms2x1),
            2 | 8 | 9 => Ok(Self::Ms2x2),
            3 | 4 | 10 | 11 => Ok(Self::Ms4x2),
            6 => Ok(Self::Ms4x4),
            _ => Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "anti_alias_samples_mode",
                    raw,
                },
            )),
        }
    }

    /// Returns the number of color/depth samples per pixel (`1`, `2`, `4`, `8`, or `16`).
    #[must_use]
    pub const fn sample_count(self) -> u8 {
        match self {
            Self::Ms1x1 => 1,
            Self::Ms2x1 => 2,
            Self::Ms2x2 => 4,
            Self::Ms4x2 => 8,
            Self::Ms4x4 => 16,
        }
    }

    /// Returns the `(x_scale, y_scale)` multisample grid dimensions.
    #[must_use]
    pub const fn scale_xy(self) -> (u32, u32) {
        match self {
            Self::Ms1x1 => (1, 1),
            Self::Ms2x1 => (2, 1),
            Self::Ms2x2 => (2, 2),
            Self::Ms4x2 => (4, 2),
            Self::Ms4x4 => (4, 4),
        }
    }
}

/// A rectangle of registers that count pixels, on the grid of samples of a multisampled target.
///
/// Such a target is stored with one texel per sample, and its registers hold that larger size, but
/// the viewport, the scissor and the clip rectangle still count pixels.
pub(crate) trait OnSampleGrid: Sized {
    /// The same area counted in samples of `mode`.
    #[must_use]
    fn on_sample_grid(self, mode: Maxwell3dMsaaMode) -> Self;
}

fn in_samples(pixels: u16, scale: u32) -> u16 {
    u16::try_from(u32::from(pixels).saturating_mul(scale)).unwrap_or(u16::MAX)
}

impl OnSampleGrid for Maxwell3dScissor {
    fn on_sample_grid(self, mode: Maxwell3dMsaaMode) -> Self {
        let (across, down) = mode.scale_xy();
        Self {
            enabled: self.enabled,
            min_x: in_samples(self.min_x, across),
            max_x: in_samples(self.max_x, across),
            min_y: in_samples(self.min_y, down),
            max_y: in_samples(self.max_y, down),
        }
    }
}

impl OnSampleGrid for Maxwell3dSurfaceClip {
    fn on_sample_grid(self, mode: Maxwell3dMsaaMode) -> Self {
        let (across, down) = mode.scale_xy();
        Self {
            x: in_samples(self.x, across),
            width: in_samples(self.width, across),
            y: in_samples(self.y, down),
            height: in_samples(self.height, down),
        }
    }
}

impl OnSampleGrid for Maxwell3dViewport {
    fn on_sample_grid(self, mode: Maxwell3dMsaaMode) -> Self {
        let (across, down) = mode.scale_xy();
        Self {
            x: in_samples(self.x, across),
            width: in_samples(self.width, across),
            y: in_samples(self.y, down),
            height: in_samples(self.height, down),
            ..self
        }
    }
}

/// Decoded Maxwell 3D MSAA sample and alpha-coverage state (`0x054D`, `0x054F`, `0x0574`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dMsaaState {
    /// `ANTI_ALIAS_ENABLE` (`0x054D` bit 0).
    pub anti_alias_enable: bool,
    /// Decoded `ANTI_ALIAS_SAMPLES_MODE` (`0x0574`).
    pub samples_mode: Maxwell3dMsaaMode,
    /// `ANTI_ALIAS_ALPHA_CONTROL.alpha_to_coverage` (`0x054F` bit 0).
    pub alpha_to_coverage: bool,
    /// `ANTI_ALIAS_ALPHA_CONTROL.alpha_to_one` (`0x054F` bit 4).
    pub alpha_to_one: bool,
}

/// Decoded Maxwell 3D `SURFACE_CLIP_HORIZONTAL` / `SURFACE_CLIP_VERTICAL` (`0x03FD` / `0x03FE`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dSurfaceClip {
    /// Clip X origin in pixels.
    pub x: u16,
    /// Clip width in pixels.
    pub width: u16,
    /// Clip Y origin in pixels.
    pub y: u16,
    /// Clip height in pixels.
    pub height: u16,
}

/// Decoded Maxwell 3D polygon offset / depth bias registers (`0x0370..=0x0372`, `0x055B`, `0x056F`, `0x061F`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dPolygonOffsetState {
    /// Enable polygon offset for point rasterization (`POLYGON_OFFSET_POINT_ENABLE`, `0x0370`).
    pub point_enable: bool,
    /// Enable polygon offset for line rasterization (`POLYGON_OFFSET_LINE_ENABLE`, `0x0371`).
    pub line_enable: bool,
    /// Enable polygon offset for filled polygon rasterization (`POLYGON_OFFSET_FILL_ENABLE`, `0x0372`).
    pub fill_enable: bool,
    /// Slope-scaled depth bias factor IEEE-754 `f32` bits (`SLOPE_SCALE_DEPTH_BIAS`, `0x055B`).
    pub slope_factor_bits: u32,
    /// Constant depth bias IEEE-754 `f32` bits (`DEPTH_BIAS`, `0x056F`, 2x Vulkan constant factor).
    pub depth_bias_bits: u32,
    /// Maximum/minimum depth bias clamp IEEE-754 `f32` bits (`DEPTH_BIAS_CLAMP`, `0x061F`).
    pub clamp_bits: u32,
}

/// Decoded Maxwell 3D primitive restart state (`PRIMITIVE_RESTART`, `0x0591..=0x0592`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dPrimitiveRestartState {
    /// Whether primitive restart is enabled (`PRIMITIVE_RESTART.enabled`, `0x0591`).
    pub enable: bool,
    /// Restart index sentinel (`PRIMITIVE_RESTART.index`, `0x0592`).
    pub index: u32,
}

/// Decoded Maxwell 3D framebuffer logic-op state (`LOGIC_OP`, `0x0671..=0x0672`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dLogicOpState {
    /// Whether logical framebuffer operations are enabled (`LOGIC_OP.enable`, `0x0671`).
    pub enable: bool,
    /// Raw Maxwell/GL logic op code (`LOGIC_OP.operation`, `0x0672`, `0x1500..=0x150F`).
    pub op: u32,
}

/// Captured target surfaces and scissor state for a `CLEAR_SURFACE` operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dClearTargets {
    /// Bound target render target (`RT[rt_index]`), present only when color is cleared.
    pub rt: Option<Maxwell3dRenderTarget>,
    /// Bound depth/stencil target (`ZETA`), present only when depth or stencil is cleared.
    pub zeta: Option<Maxwell3dZetaTarget>,
    /// Primary scissor rectangle (`SCISSOR_TEST[0]`), present only when both
    /// `CLEAR_CONTROL.use_scissor` and `SCISSOR_TEST[0].enable` are set.
    pub scissor: Option<Maxwell3dScissor>,
    /// Window origin (`WINDOW_ORIGIN`, `0x04EB`).
    pub window_origin: Maxwell3dWindowOrigin,
    /// Surface clip rectangle (`SURFACE_CLIP_HORIZONTAL` / `SURFACE_CLIP_VERTICAL`).
    pub surface_clip: Maxwell3dSurfaceClip,
    /// Whether sRGB conversion is enabled (`FRAMEBUFFER_SRGB`, `0x056E`, default `true`).
    pub framebuffer_srgb: bool,
}

/// Per-face Maxwell 3D stencil operation, comparison, reference, and mask registers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dStencilFaceState {
    pub op_fail: u32,
    pub op_zfail: u32,
    pub op_zpass: u32,
    pub func: u32,
    pub reference: u32,
    pub func_mask: u32,
    pub write_mask: u32,
}

/// Complete Maxwell 3D stencil state (`STENCIL_ENABLE`, `STENCIL_TWO_SIDE_ENABLE`, front & back faces).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dStencilState {
    pub enable: bool,
    pub two_side_enable: bool,
    pub front: Maxwell3dStencilFaceState,
    pub back: Maxwell3dStencilFaceState,
}

/// Decoded Maxwell 3D `TRANSFORM_FEEDBACK.buffers[i]` binding (`0x0380 + i * 0x20`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dTransformFeedbackBuffer {
    /// Whether this transform feedback buffer slot is enabled (`+0 != 0`).
    pub enable: bool,
    /// 40-bit base GPU virtual address (`+1` high, `+2` low).
    pub address: GpuVAddr,
    /// Configured byte size (`+3`).
    pub size: u32,
    /// Byte offset from `address` where stream-out writes start (`+4`).
    pub start_offset: u32,
}

impl Maxwell3dTransformFeedbackBuffer {
    /// Returns the effective `(gpu_va, size)` write target when enabled with a non-zero size
    /// and a valid 40-bit GPU virtual address range.
    #[must_use]
    pub fn effective_va_and_size(&self) -> Option<(GpuVAddr, u32)> {
        if !self.enable || self.size == 0 || self.address.get() == 0 {
            return None;
        }
        let start = self
            .address
            .get()
            .checked_add(u64::from(self.start_offset))?;
        let end = start.checked_add(u64::from(self.size))?;
        if end > super::MAX_GPU_VA_40_EXCLUSIVE {
            return None;
        }
        Some((GpuVAddr::new(start), self.size))
    }
}

/// Decoded Maxwell 3D `TRANSFORM_FEEDBACK.controls[i]` descriptor (`0x0700 + i * 0x10`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dTransformFeedbackControl {
    /// Output stream index (`+0`, `0..4`).
    pub stream: u32,
    /// Number of 32-bit varying components captured into this buffer (`+1`, `0..=128`).
    pub varying_count: u32,
    /// Output vertex stride in bytes (`+2`).
    pub stride: u32,
}

/// Decoded Maxwell 3D transform feedback (stream-out) draw state (`TRANSFORM_FEEDBACK_*` +
/// `STREAM_OUT_LAYOUT[0..4][0..32]`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dTransformFeedback {
    /// Output buffer bindings (`0..4`).
    pub buffers: [Maxwell3dTransformFeedbackBuffer; NUM_TRANSFORM_FEEDBACK_BUFFERS],
    /// Per-buffer control descriptors (`0..4`).
    pub controls: [Maxwell3dTransformFeedbackControl; NUM_TRANSFORM_FEEDBACK_BUFFERS],
    /// Per-buffer packed `STREAM_OUT_LAYOUT` words (`4` attribute byte indices per LE word).
    pub layout: [[u32; STREAM_OUT_LAYOUT_WORDS]; NUM_TRANSFORM_FEEDBACK_BUFFERS],
}

impl Maxwell3dTransformFeedback {
    /// Returns the attribute byte index at `slot` (`0..128`) for `buffer` (`0..4`).
    #[must_use]
    pub fn layout_attr(&self, buffer: usize, slot: usize) -> Option<u8> {
        let words = self.layout.get(buffer)?;
        let word = *words.get(slot.wrapping_shr(2))?;
        let shift = u32::try_from(slot & 3).ok()?.wrapping_mul(8);
        let [attr, _, _, _] = word.wrapping_shr(shift).to_le_bytes();
        Some(attr)
    }
}

/// Essential Maxwell 3D draw-time state snapshot for `deko3d` / `amberlith`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Maxwell 3D hardware draw state carries independent cull/stencil/color-mask/sRGB enable registers"
)]
pub struct Maxwell3dDrawState {
    /// Active primitive topology (`DRAW_BEGIN` or `TOPOLOGY_OVERRIDE`).
    pub topology: u32,
    /// Bound active color render targets (compacted non-empty targets).
    pub render_targets: Vec<Maxwell3dRenderTarget>,
    /// Logical color output slots `0..RT_CONTROL.count` (`None` if unconfigured).
    pub render_target_slots: Vec<Option<Maxwell3dRenderTarget>>,
    /// Bound depth/stencil target, if enabled and valid.
    pub zeta: Option<Maxwell3dZetaTarget>,
    /// Primary viewport (`VIEWPORTS[0]`).
    pub viewport: Maxwell3dViewport,
    /// Primary viewport transform scale IEEE-754 bits (`VIEWPORT_TRANSFORM[0].scale_{x,y,z}`).
    pub viewport_scale_bits: [u32; 3],
    /// Primary viewport transform translate IEEE-754 bits (`VIEWPORT_TRANSFORM[0].translate_{x,y,z}`).
    pub viewport_translate_bits: [u32; 3],
    /// Primary viewport swizzle register (`VIEWPORT_TRANSFORM[0].swizzle`, `0x0286`, default `0x6420`).
    pub viewport_swizzle_raw: u32,
    /// Words that a pass-through geometry program does not copy.
    pub attribute_skip_mask: [u32; 8],
    /// Whether `VIEWPORT_SCALE_OFFSET_ENABLED` (`0x064B`, default `true`) is enabled.
    pub viewport_scale_offset_enable: bool,
    /// Whether `DEPTH_MODE` (`0x035F`) is `MinusOneToOne` (`0`) instead of `ZeroToOne` (`1`).
    pub depth_mode_minus_one_to_one: bool,
    /// Primary scissor rectangle (`SCISSOR_TEST[0]`).
    pub scissor: Maxwell3dScissor,
    /// Depth test/write state.
    pub depth_state: Maxwell3dDepthState,
    /// Fixed-function alpha-test state (`ALPHA_TEST_ENABLED`/`FUNC`/`REF`).
    pub alpha_test: Maxwell3dAlphaTestState,
    /// RT[0] blend and color write-mask state.
    pub blend_state: Maxwell3dBlendState,
    /// Per-attachment blend and color write-mask states (`RT[0..8]`).
    pub blend_states: [Maxwell3dBlendState; NUM_RENDER_TARGETS],
    /// Constant blend color IEEE-754 `f32` bits (`BLEND_COLOR.{r,g,b,a}`, `0x131C`).
    pub blend_color_bits: [u32; 4],
    /// Enabled vertex buffer ranges (`VERTEX_STREAMS[0..32]`).
    pub vertex_buffers: Vec<GpuVAddrRange>,
    /// Detailed enabled vertex stream descriptors (`VERTEX_STREAMS[0..32]`).
    pub vertex_streams: Vec<Maxwell3dVertexStream>,
    /// Active vertex attribute formats (`VERTEX_ATTRIB_FORMAT[0..32]`).
    pub vertex_attribs: Vec<Maxwell3dVertexAttrib>,
    /// Bound per-stage constant buffer slots (`[stage][0..18]`), boxed for O(1) pointer swap
    /// into `Maxwell3dDrawSnapshot` on `GPUBack`.
    pub const_buffers:
        Box<[[Option<Maxwell3dConstBufferBinding>; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES]>,
    /// Texture header (TIC) pool.
    pub tic_pool: Maxwell3dDescriptorPool,
    /// Texture sampler (TSC) pool.
    pub tsc_pool: Maxwell3dDescriptorPool,
    /// Shader program region base GPU VA.
    pub program_region: GpuVAddr,
    /// Enabled shader program offsets (`[VertexA, VertexB, TessInit, Tess, Geometry, Pixel]`).
    pub shader_offsets: [Option<u32>; NUM_SHADER_STAGES],
    /// Signed base vertex offset (`GLOBAL_BASE_VERTEX_INDEX`, `0x050D`).
    pub base_vertex: i32,
    /// First instance fetched: `GLOBAL_BASE_INSTANCE_INDEX` (`0x050E`) plus
    /// [`Self::draw_instance_offset`].
    pub base_instance: u32,
    /// Instance ID the guest shader sees for this draw's first instance: `Subsequent` draws keep
    /// counting from the previous one, and the base instance is not part of it.
    pub draw_instance_offset: u32,
    /// Number of consecutive instances coalesced into this draw (`>= 1`).
    pub instance_count: u32,
    /// Whether face culling is enabled (`GL_CULL_TEST_ENABLED`, `0x0646`).
    pub cull_test_enable: bool,
    /// Raw Maxwell/GL front-face winding (`GL_FRONT_FACE`, `0x0647`).
    pub front_face: u32,
    /// Raw Maxwell/GL culled face mode (`GL_CULL_FACE`, `0x0648`).
    pub cull_face: u32,
    /// Whether stencil testing is enabled (`STENCIL_ENABLE`, `0x04E0`).
    pub stencil_enable: bool,
    /// Complete front/back stencil test state (`STENCIL_*`).
    pub stencil_state: Maxwell3dStencilState,
    /// Whether RT[0] color write mask is shared across all render targets (`COLOR_MASK_COMMON`, `0x03E4`).
    pub color_mask_common: bool,
    /// Constant buffer slot carrying bindless texture handles (`BINDLESS_TEXTURE_CONST_BUFFER_SLOT`, `0x0982`).
    pub bindless_texture_cb_slot: u32,
    /// Sampler binding mode (`SAMPLER_BINDING`, `0x048D`: `0 = Independently`, `1 = ViaHeaderBinding`).
    pub sampler_binding: u32,
    /// Window origin (`WINDOW_ORIGIN`, `0x04EB`).
    pub window_origin: Maxwell3dWindowOrigin,
    /// Surface clip rectangle (`SURFACE_CLIP_HORIZONTAL` / `SURFACE_CLIP_VERTICAL`).
    pub surface_clip: Maxwell3dSurfaceClip,
    /// Whether sRGB conversion is enabled (`FRAMEBUFFER_SRGB`, `0x056E`, default `true`).
    pub framebuffer_srgb: bool,
    /// Fixed-function point diameter IEEE-754 `f32` bits (`POINT_SIZE`, `0x0546`, default `1.0`).
    pub point_size_bits: u32,
    /// Whether vertex shader `gl_PointSize` output overrides fixed-function `POINT_SIZE`
    /// (`POINT_SIZE_ATTRIBUTE`, `0x0644`, bit 0).
    pub point_size_program_enable: bool,
    /// Whether point sprite coordinate replacement is enabled (`POINT_SPRITE_ENABLE`, `0x0548`).
    pub point_sprite_enable: bool,
    /// Point sprite coordinate origin (`POINT_SPRITE`, `0x0581`, bit 2: `true = Top`, `false = Bottom`).
    pub point_sprite_origin_top: bool,
    /// Whether rasterization is enabled (`RASTERIZE_ENABLE`, `0x00DF`, default `true`).
    pub rasterize_enable: bool,
    /// Front-facing polygon rasterization mode (`POLYGON_MODE_FRONT`, `0x036B`, default `0x1B02` Fill).
    pub polygon_mode_front: u32,
    /// Back-facing polygon rasterization mode (`POLYGON_MODE_BACK`, `0x036C`, default `0x1B02` Fill).
    pub polygon_mode_back: u32,
    /// Polygon offset / depth bias state.
    pub polygon_offset: Maxwell3dPolygonOffsetState,
    /// Primitive restart enable and index sentinel.
    pub primitive_restart: Maxwell3dPrimitiveRestartState,
    /// Vertices of one patch (`PATCH_VERTICES`, `0x0373`), for draws of the patch topology.
    pub patch_vertices: u32,
    /// Framebuffer logic-op state.
    pub logic_op: Maxwell3dLogicOpState,
    /// Whether hardware early fragment tests are mandated (`MANDATED_EARLY_Z`, `0x0210 / 4 = 0x0084`).
    pub mandated_early_z: bool,
    /// Enabled user clip-distance planes (`USER_CLIP_ENABLE`, `0x0544`, bits `[7:0]`).
    pub user_clip_enable: u8,
    /// Packed 8-plane `USER_CLIP_OP` (`0x0650`) non-clip/cull mask (bit `i` set iff nibble `i != 0`).
    pub user_clip_op: u8,
    /// Raw `ANTI_ALIAS_SAMPLES_MODE` (`0x0574`) register word decoded into [`Maxwell3dMsaaMode`].
    pub anti_alias_samples_mode_raw: u32,
    /// `ANTI_ALIAS_ALPHA_CONTROL.alpha_to_coverage` (`0x054F` bit 0).
    pub alpha_to_coverage: bool,
    /// `true` when captured from Ampere 3D (`0xC797`), selecting 64-bit per-stage shader VAs and
    /// Switch 2 Ampere SASS/shader translation (`false` for Switch 1 Maxwell `0xB197`).
    pub is_ampere_shader: bool,
    /// Per-stage 64-bit GPU virtual addresses (`PIPELINES[stage]` words `5` high + `6` low)
    /// populated when `is_ampere_shader` is `true` (`[None; 6]` on Maxwell).
    pub ampere_shader_addresses: [Option<GpuVAddr>; NUM_SHADER_STAGES],
    /// Mesh pipeline registers when an Ampere draw runs task/mesh programs.
    pub mesh: Option<Maxwell3dMeshState>,
    /// Snapshot of Ampere inline root tables (`banks 24..=31`) when `is_ampere_shader` is `true`.
    pub native_root_tables: Option<Box<NativeRootTables>>,
    /// Decoded transform feedback (stream-out) state when `TRANSFORM_FEEDBACK_ENABLE != 0`.
    pub transform_feedback: Option<Box<Maxwell3dTransformFeedback>>,
}

/// Mesh pipeline registers of an Ampere 3D draw with `SET_MESH_CONTROL` bit 0 set.
///
/// The task and mesh programs are bound to the vertex and tessellation slots, so these registers are
/// all that tells them from a vertex or tessellation program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Maxwell3dMeshState {
    /// `SET_MESH_SHADER_A` (`0x0454`): topology and output limits of the mesh program.
    pub shader_a: u32,
    /// `SET_MESH_SHADER_B` (`0x0455`): thread count of the mesh program.
    pub shader_b: u32,
    /// `SET_MESH_INIT_SHADER` (`0x0456`): threads and output size of the task program.
    pub init: u32,
    /// Program address of the geometry slot, when enabled. In a mesh pipeline it holds a program
    /// header without code: the per-primitive outputs of the mesh program.
    pub primitive_header: Option<GpuVAddr>,
}

/// `CLEAR_REPORT_VALUE` naming the counter of samples that pass the depth test.
const CLEAR_REPORT_ZPASS_PIXEL_COUNT: u32 = 1;

/// Change of the counter of samples that pass the depth test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maxwell3dZPassCounterOp {
    /// Whether the next draws add their samples.
    Enable(bool),
    /// Back to zero.
    Clear,
}

/// What a `REPORT_SEMAPHORE_QUERY` report contains.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maxwell3dReport {
    /// The payload of the semaphore.
    Payload,
    /// The value of a counter.
    Counter(Maxwell3dCounter),
}

/// Counters a report can ask for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Maxwell3dCounter {
    /// Samples that passed the depth test since the counter was cleared.
    ZPassPixelCount,
    /// A counter that is not implemented, by its hardware number.
    Other(u8),
}

impl Maxwell3dReport {
    /// Decodes bits `23..=27` of `REPORT_SEMAPHORE_QUERY`.
    #[must_use]
    pub const fn from_query(query: u32) -> Self {
        let [kind, _, _, _] = (query.wrapping_shr(23) & 0x1F).to_le_bytes();
        match kind {
            0 => Self::Payload,
            // The 32-bit and the 64-bit forms of the same counter.
            2 | 21 => Self::Counter(Maxwell3dCounter::ZPassPixelCount),
            other => Self::Counter(Maxwell3dCounter::Other(other)),
        }
    }
}

/// Value-boundary operation kind emitted by [`Maxwell3dEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Maxwell3dOpKind {
    /// Render-target and/or depth/stencil surface clear (`CLEAR_SURFACE`).
    ClearSurface {
        /// Target RT slot (`bits [6..10)`).
        rt_index: u8,
        /// Target layer index (`bits [10..26)`).
        layer: u16,
        /// Color channel mask (`bits [2..6)` = R, G, B, A).
        color_mask: u8,
        /// Clear depth (`bit 0`).
        clear_depth: bool,
        /// Clear stencil (`bit 1`).
        clear_stencil: bool,
        /// IEEE-754 bit patterns of `clear_color[0..4]`.
        color_bits: [u32; 4],
        /// IEEE-754 bit pattern of `clear_depth`.
        depth_bits: u32,
        /// `clear_stencil` value.
        stencil: u32,
        /// Depth/stencil range cleared (used to classify depth vs color in [`PassTracker`]).
        zeta_range: Option<GpuVAddrRange>,
        /// Captured target surfaces and scissor state at clear time.
        targets: Box<Maxwell3dClearTargets>,
    },
    /// Non-indexed vertex-array draw (`DRAW_END` or `VERTEX_ARRAY_INSTANCE_*`).
    DrawArrays {
        /// First vertex index.
        first_vertex: u32,
        /// Vertex count.
        vertex_count: u32,
        /// Captured draw state snapshot.
        state: Box<Maxwell3dDrawState>,
    },
    /// Indexed draw (`DRAW_END` after `INDEX_BUFFER_COUNT`).
    DrawIndexed {
        /// First index in index buffer.
        first_index: u32,
        /// Index count.
        index_count: u32,
        /// Index element size in bytes (`1`, `2`, or `4`).
        index_format_bytes: u8,
        /// Validated index buffer range.
        index_buffer: GpuVAddrRange,
        /// Captured draw state snapshot.
        state: Box<Maxwell3dDrawState>,
    },
    /// Change of the counter of samples that pass the depth test.
    ZPassCounter(Maxwell3dZPassCounterOp),
    /// Maxwell 3D semaphore / query report (`REPORT_SEMAPHORE_QUERY`).
    SemaphoreReport {
        /// What the report contains.
        report: Maxwell3dReport,
        /// Target 40-bit GPU virtual address.
        addr: GpuVAddr,
        /// Semaphore payload word.
        payload: u32,
        /// Exact bytes written (`4` for short query, `16` for long query).
        byte_len: ByteLen,
        /// Operation bits (`0=Release, 1=Acquire, 2=ReportOnly, 3=Trap`).
        operation: u8,
    },
    /// Maxwell 3D Host1x syncpoint increment (`SYNC_INFO`).
    Syncpoint {
        /// 16-bit syncpoint ID.
        id: u16,
        /// Whether L2 clean was requested (`bit 16`).
        clean_l2: bool,
        /// Condition bit (`bit 20`).
        condition: u8,
    },
    /// Engine synchronization barrier (`WAIT_FOR_IDLE`, `FRAGMENT_BARRIER`, `TILED_CACHE_BARRIER`).
    Barrier {
        /// Triggering Maxwell 3D method word offset.
        method: u16,
    },
    /// Completed inline-to-memory upload (`0x0060..=0x006D` on Maxwell 3D `0xB197`).
    InlineUpload(I2mUploadOp),
    /// Inline constant buffer 32-bit word upload (`CONST_BUFFER_DATA` `0x08E4..=0x08F3`).
    ConstBufferUpdate {
        /// Configured constant buffer base GPU VA (`CONST_BUFFER_ADDRESS`).
        base_addr: GpuVAddr,
        /// Configured constant buffer byte size (`CONST_BUFFER_SIZE`).
        size: u32,
        /// Pre-increment byte offset (`CONST_BUFFER_OFFSET`).
        offset: u32,
        /// 32-bit word written in little-endian order.
        word: u32,
    },
}

/// Value-boundary GPU operation emitted by [`Maxwell3dEngine`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Maxwell3dOp {
    /// Fixed lexicographical write position `(WorkSeq, op_ordinal)`.
    pub pos: WritePos,
    /// Originating GPU channel.
    pub channel: ChannelHandle,
    /// GPU virtual address ranges read by this operation (vertex/index buffers, semaphore acquires).
    pub reads: Vec<GpuVAddrRange>,
    /// Bound render-pass attachments (`RT[0..8]` + `ZETA`).
    pub bound_attachments: Vec<GpuVAddrRange>,
    /// Render-pass attachments actually written by this operation.
    pub actually_written_attachments: Vec<GpuVAddrRange>,
    /// Guest-visible non-attachment GPU memory writes (e.g. semaphore reports).
    pub guest_memory_writes: Vec<GpuVAddrRange>,
    /// Decoded Maxwell 3D operation payload.
    pub kind: Maxwell3dOpKind,
}

impl Maxwell3dOp {
    /// Pure bridge feeding this Maxwell 3D operation into [`PassTracker`] (`pipeline.rs`).
    ///
    /// Returns `Ok(Some(decision))` for render-pass operations (`ClearSurface`, `DrawArrays`,
    /// `DrawIndexed`) and `Ok(None)` for non-render-pass operations (`SemaphoreReport`,
    /// `Syncpoint`, `Barrier`, `InlineUpload`).
    pub fn evaluate_pass_tracker(
        &self,
        tracker: &mut PassTracker,
        resolve_image: impl Fn(GpuVAddrRange) -> ImageHandle,
    ) -> Result<Option<PassHazardDecision>, PipelineError> {
        let to_att = |range: GpuVAddrRange, zeta_range: Option<GpuVAddrRange>| {
            let handle = resolve_image(range);
            if zeta_range == Some(range) {
                AttachmentUse::whole_depth(handle)
            } else {
                AttachmentUse::whole_color(handle)
            }
        };
        match &self.kind {
            Maxwell3dOpKind::ClearSurface { zeta_range, .. } => {
                let cleared: Vec<AttachmentUse> = self
                    .actually_written_attachments
                    .iter()
                    .map(|&r| to_att(r, *zeta_range))
                    .collect();
                Ok(Some(tracker.evaluate_clear(&cleared)))
            }
            Maxwell3dOpKind::DrawArrays { state, .. }
            | Maxwell3dOpKind::DrawIndexed { state, .. } => {
                let zeta_range = state.zeta.map(|z| z.range);
                let bound: Vec<AttachmentUse> = self
                    .bound_attachments
                    .iter()
                    .map(|&r| to_att(r, zeta_range))
                    .collect();
                let written: Vec<AttachmentUse> = self
                    .actually_written_attachments
                    .iter()
                    .map(|&r| to_att(r, zeta_range))
                    .collect();
                let decision = tracker.evaluate_draw(&bound, &[], &written)?;
                Ok(Some(decision))
            }
            Maxwell3dOpKind::SemaphoreReport { .. }
            | Maxwell3dOpKind::ZPassCounter(_)
            | Maxwell3dOpKind::Syncpoint { .. }
            | Maxwell3dOpKind::Barrier { .. }
            | Maxwell3dOpKind::InlineUpload(_)
            | Maxwell3dOpKind::ConstBufferUpdate { .. } => Ok(None),
        }
    }
}

#[derive(Debug, Clone)]
struct CachedDrawState {
    draw_state_gen: u64,
    const_buffers_gen: u64,
    vertex_stream_range_gen: u64,
    blend_state_gen: u64,
    cull_bias_gen: u64,
    viewport_scissor_gen: u64,
    depth_stencil_gen: u64,
    shader_programs_gen: u64,
    vertex_layout_gen: u64,
    primitive_restart_gen: u64,
    ampere_mode: bool,
    state: Box<Maxwell3dDrawState>,
}

/// Persistent `GPUFront` tracking state for emitting [`BackDrawBase`] vs [`BackDrawDelta`]
/// without ever lending tagged boxes to `GPUBack`.
#[derive(Debug, Clone)]
struct LastFrontDrawState {
    /// Of the base that the back has.
    draw_state_gen: u64,
    draw_state_hash: u128,
    shader_programs_gen: u64,
    shader_programs_hash: u128,
    vertex_layout_gen: u64,
    vertex_layout_hash: u128,
    primitive_restart_gen: u64,
    layout_hash: u128,
    state_epoch: u64,
    const_buffers_gen: u64,
    vertex_stream_range_gen: u64,
    blend_state_gen: u64,
    cull_bias_gen: u64,
    viewport_scissor_gen: u64,
    depth_stencil_gen: u64,
    ampere_mode: bool,
    vs_meta_len: usize,
    vs_meta: [(u8, u16, bool, u32); NUM_VERTEX_STREAMS],
    const_buffers:
        [[Option<Maxwell3dConstBufferBinding>; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES],
    root_table_gens: [u64; NativeRootTables::COUNT],
    root_table_overall_gen: u64,
}

/// Fast non-cryptographic hasher for 128-bit Zobrist-hashed draw state keys.
#[derive(Debug, Default, Clone, Copy)]
struct U128FoldHasher(u64);

impl std::hash::Hasher for U128FoldHasher {
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.rotate_left(5) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u128(&mut self, v: u128) {
        let [
            b0,
            b1,
            b2,
            b3,
            b4,
            b5,
            b6,
            b7,
            b8,
            b9,
            b10,
            b11,
            b12,
            b13,
            b14,
            b15,
        ] = v.to_le_bytes();
        let lo64 = u64::from_le_bytes([b0, b1, b2, b3, b4, b5, b6, b7]);
        let hi64 = u64::from_le_bytes([b8, b9, b10, b11, b12, b13, b14, b15]);
        self.0 = lo64 ^ hi64.rotate_left(32);
    }

    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
}

/// Numbers draw states by what is in them, so that whoever prepared one knows it when it comes back.
/// No number is used again for another state.
#[derive(Debug, Clone, Default)]
struct DrawStateNumbers {
    known: HashMap<u128, u64, std::hash::BuildHasherDefault<U128FoldHasher>>,
    last_hit: Option<(u128, u64)>,
    last: u64,
}

impl DrawStateNumbers {
    const MAX_KNOWN: usize = 4096;

    #[inline]
    fn of(&mut self, state: u128) -> u64 {
        if let Some((prev_state, prev_number)) = self.last_hit
            && prev_state == state
        {
            return prev_number;
        }
        if let Some(&number) = self.known.get(&state) {
            self.last_hit = Some((state, number));
            return number;
        }
        if self.known.len() >= Self::MAX_KNOWN {
            self.known.clear();
        }
        self.last = self.last.saturating_add(1);
        self.known.insert(state, self.last);
        self.last_hit = Some((state, self.last));
        self.last
    }
}

/// What tells apart the draw states whose registers have the same values: the vertex streams that
/// have memory, and the class of the engine.
fn hash_of_layout(streams: &[(u8, u16, bool, u32)], ampere_mode: bool) -> u128 {
    let class = hash_of_register(MAXWELL_3D_REG_COUNT, u32::from(ampere_mode));
    let streams = streams
        .iter()
        .zip((MAXWELL_3D_REG_COUNT..).skip(1).step_by(2));
    streams.fold(class, |all, (&(index, stride, instanced, divisor), at)| {
        let layout = u32::from_le_bytes([index, u8::from(instanced), 0, 0]);
        let layout = layout | u32::from(stride).wrapping_shl(16);
        all ^ hash_of_register(at, layout) ^ hash_of_register(at.wrapping_add(1), divisor)
    })
}

enum DrawCoalesceTarget<'a> {
    Indexed {
        first_index: u32,
        index_count: u32,
        topology: u32,
        base_instance: u32,
        instance_count: &'a mut u32,
    },
    Arrays {
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
        base_instance: u32,
        instance_count: &'a mut u32,
    },
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal zero-cost monomorphized sink unifying public Maxwell3dOp and fast Front3dOp"
)]
trait Op3dOut {
    const IS_FAST_FRONT: bool;
    type CapturedDraw;

    fn len(&self) -> usize;
    fn truncate(&mut self, len: usize);

    fn push_cbuf(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        base_addr: GpuVAddr,
        size: u32,
        offset: u32,
        word: u32,
        guest_memory_writes: Vec<GpuVAddrRange>,
    );
    fn push_inline_upload(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        upload: I2mUploadOp,
        write_range: GpuVAddrRange,
    );
    fn push_syncpoint(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        id: u16,
        clean_l2: bool,
        condition: u8,
    );
    fn push_zpass_counter(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        op: Maxwell3dZPassCounterOp,
    );
    fn push_semaphore_report(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        report: Maxwell3dReport,
        addr: GpuVAddr,
        payload: u32,
        byte_len: ByteLen,
        operation: u8,
        reads: Vec<GpuVAddrRange>,
        writes: Vec<GpuVAddrRange>,
    );
    fn push_barrier(&mut self, pos: WritePos, channel: ChannelHandle, method: u16);
    /// Sends a condition that only the fast front leaves to `GPUBack`.
    fn push_render_condition(&mut self, addr: GpuVAddr, test: RenderTest);
    fn push_clear_surface(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        conditional: bool,
        rt_index: u8,
        layer: u16,
        color_mask: u8,
        clear_depth: bool,
        clear_stencil: bool,
        color_bits: [u32; 4],
        depth_bits: u32,
        stencil: u32,
        zeta_range: Option<GpuVAddrRange>,
        targets: Box<Maxwell3dClearTargets>,
        bound: Vec<GpuVAddrRange>,
        written: Vec<GpuVAddrRange>,
    );
    fn push_draw_arrays(
        &mut self,
        eng: &mut Maxwell3dEngine,
        pos: WritePos,
        channel: ChannelHandle,
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
    ) -> Result<(), MaxwellFrontError>;
    fn capture_draw_arrays(
        eng: &mut Maxwell3dEngine,
        pos: WritePos,
        channel: ChannelHandle,
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
        instance_count: u32,
    ) -> Result<Self::CapturedDraw, MaxwellFrontError>;
    fn capture_draw_indexed(
        eng: &mut Maxwell3dEngine,
        pos: WritePos,
        channel: ChannelHandle,
        first_index: u32,
        index_count: u32,
        index_format_bytes: u8,
        index_buffer: GpuVAddrRange,
        topology: u32,
        instance_count: u32,
    ) -> Result<Self::CapturedDraw, MaxwellFrontError>;
    fn push_captured_draw(&mut self, draw: Self::CapturedDraw);
    fn last_draw_coalesce_target(&mut self) -> Option<DrawCoalesceTarget<'_>>;
    fn push_release_list_slot(&mut self, _slot: u16) {}
}

impl Op3dOut for Vec<Maxwell3dOp> {
    const IS_FAST_FRONT: bool = false;
    type CapturedDraw = Maxwell3dOp;

    #[inline]
    fn len(&self) -> usize {
        Self::len(self)
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        Self::truncate(self, len);
    }

    fn push_cbuf(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        base_addr: GpuVAddr,
        size: u32,
        offset: u32,
        word: u32,
        guest_memory_writes: Vec<GpuVAddrRange>,
    ) {
        self.push(Maxwell3dOp {
            pos,
            channel,
            reads: Vec::new(),
            bound_attachments: Vec::new(),
            actually_written_attachments: Vec::new(),
            guest_memory_writes,
            kind: Maxwell3dOpKind::ConstBufferUpdate {
                base_addr,
                size,
                offset,
                word,
            },
        });
    }

    fn push_inline_upload(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        upload: I2mUploadOp,
        write_range: GpuVAddrRange,
    ) {
        self.push(Maxwell3dOp {
            pos,
            channel,
            reads: Vec::new(),
            bound_attachments: Vec::new(),
            actually_written_attachments: Vec::new(),
            guest_memory_writes: vec![write_range],
            kind: Maxwell3dOpKind::InlineUpload(upload),
        });
    }

    fn push_syncpoint(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        id: u16,
        clean_l2: bool,
        condition: u8,
    ) {
        self.push(Maxwell3dOp {
            pos,
            channel,
            reads: Vec::new(),
            bound_attachments: Vec::new(),
            actually_written_attachments: Vec::new(),
            guest_memory_writes: Vec::new(),
            kind: Maxwell3dOpKind::Syncpoint {
                id,
                clean_l2,
                condition,
            },
        });
    }

    fn push_zpass_counter(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        op: Maxwell3dZPassCounterOp,
    ) {
        self.push(Maxwell3dOp {
            pos,
            channel,
            reads: Vec::new(),
            bound_attachments: Vec::new(),
            actually_written_attachments: Vec::new(),
            guest_memory_writes: Vec::new(),
            kind: Maxwell3dOpKind::ZPassCounter(op),
        });
    }

    fn push_semaphore_report(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        report: Maxwell3dReport,
        addr: GpuVAddr,
        payload: u32,
        byte_len: ByteLen,
        operation: u8,
        reads: Vec<GpuVAddrRange>,
        writes: Vec<GpuVAddrRange>,
    ) {
        self.push(Maxwell3dOp {
            pos,
            channel,
            reads,
            bound_attachments: Vec::new(),
            actually_written_attachments: Vec::new(),
            guest_memory_writes: writes,
            kind: Maxwell3dOpKind::SemaphoreReport {
                report,
                addr,
                payload,
                byte_len,
                operation,
            },
        });
    }

    fn push_barrier(&mut self, pos: WritePos, channel: ChannelHandle, method: u16) {
        self.push(Maxwell3dOp {
            pos,
            channel,
            reads: Vec::new(),
            bound_attachments: Vec::new(),
            actually_written_attachments: Vec::new(),
            guest_memory_writes: Vec::new(),
            kind: Maxwell3dOpKind::Barrier { method },
        });
    }

    fn push_render_condition(&mut self, _addr: GpuVAddr, _test: RenderTest) {}

    fn push_clear_surface(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        _conditional: bool,
        rt_index: u8,
        layer: u16,
        color_mask: u8,
        clear_depth: bool,
        clear_stencil: bool,
        color_bits: [u32; 4],
        depth_bits: u32,
        stencil: u32,
        zeta_range: Option<GpuVAddrRange>,
        targets: Box<Maxwell3dClearTargets>,
        bound: Vec<GpuVAddrRange>,
        written: Vec<GpuVAddrRange>,
    ) {
        self.push(Maxwell3dOp {
            pos,
            channel,
            reads: Vec::new(),
            bound_attachments: bound,
            actually_written_attachments: written,
            guest_memory_writes: Vec::new(),
            kind: Maxwell3dOpKind::ClearSurface {
                rt_index,
                layer,
                color_mask,
                clear_depth,
                clear_stencil,
                color_bits,
                depth_bits,
                stencil,
                zeta_range,
                targets,
            },
        });
    }

    fn push_draw_arrays(
        &mut self,
        eng: &mut Maxwell3dEngine,
        pos: WritePos,
        channel: ChannelHandle,
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
    ) -> Result<(), MaxwellFrontError> {
        let op = eng.decode_draw_arrays(pos, channel, first_vertex, vertex_count, topology)?;
        self.push(op);
        Ok(())
    }

    fn capture_draw_arrays(
        eng: &mut Maxwell3dEngine,
        pos: WritePos,
        channel: ChannelHandle,
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
        instance_count: u32,
    ) -> Result<Self::CapturedDraw, MaxwellFrontError> {
        let mut op = eng.decode_draw_arrays(pos, channel, first_vertex, vertex_count, topology)?;
        if let Maxwell3dOpKind::DrawArrays { ref mut state, .. } = op.kind {
            state.instance_count = instance_count;
        }
        Ok(op)
    }

    fn capture_draw_indexed(
        eng: &mut Maxwell3dEngine,
        pos: WritePos,
        channel: ChannelHandle,
        first_index: u32,
        index_count: u32,
        index_format_bytes: u8,
        index_buffer: GpuVAddrRange,
        topology: u32,
        instance_count: u32,
    ) -> Result<Self::CapturedDraw, MaxwellFrontError> {
        let mut state = eng.capture_draw_state_boxed(topology)?;
        state.instance_count = instance_count;
        let (reads, bound, written, guest_writes) = if eng.fast_draw_capture {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        } else {
            let mut reads = state.vertex_buffers.clone();
            reads.push(index_buffer);
            let bound = collect_attachments(&state);
            let written = bound.clone();
            let guest_writes = collect_transform_feedback_writes(&state);
            (reads, bound, written, guest_writes)
        };
        Ok(Maxwell3dOp {
            pos,
            channel,
            reads,
            bound_attachments: bound,
            actually_written_attachments: written,
            guest_memory_writes: guest_writes,
            kind: Maxwell3dOpKind::DrawIndexed {
                first_index,
                index_count,
                index_format_bytes,
                index_buffer,
                state,
            },
        })
    }

    fn push_captured_draw(&mut self, draw: Self::CapturedDraw) {
        self.push(draw);
    }

    fn last_draw_coalesce_target(&mut self) -> Option<DrawCoalesceTarget<'_>> {
        match &mut self.last_mut()?.kind {
            Maxwell3dOpKind::DrawIndexed {
                first_index,
                index_count,
                state,
                ..
            } => Some(DrawCoalesceTarget::Indexed {
                first_index: *first_index,
                index_count: *index_count,
                topology: state.topology,
                base_instance: state.base_instance,
                instance_count: &mut state.instance_count,
            }),
            Maxwell3dOpKind::DrawArrays {
                first_vertex,
                vertex_count,
                state,
            } => Some(DrawCoalesceTarget::Arrays {
                first_vertex: *first_vertex,
                vertex_count: *vertex_count,
                topology: state.topology,
                base_instance: state.base_instance,
                instance_count: &mut state.instance_count,
            }),
            _ => None,
        }
    }
}

impl Op3dOut for Vec<Front3dOp> {
    const IS_FAST_FRONT: bool = true;
    type CapturedDraw = Front3dOp;

    #[inline]
    fn len(&self) -> usize {
        Self::len(self)
    }

    #[inline]
    fn truncate(&mut self, len: usize) {
        Self::truncate(self, len);
    }

    fn push_cbuf(
        &mut self,
        _pos: WritePos,
        _channel: ChannelHandle,
        base_addr: GpuVAddr,
        size: u32,
        offset: u32,
        word: u32,
        _guest_memory_writes: Vec<GpuVAddrRange>,
    ) {
        self.push(Front3dOp::ConstBufferUpdate {
            base_addr,
            size,
            offset,
            word,
        });
    }

    fn push_inline_upload(
        &mut self,
        _pos: WritePos,
        _channel: ChannelHandle,
        upload: I2mUploadOp,
        _write_range: GpuVAddrRange,
    ) {
        self.push(Front3dOp::InlineUpload(Box::new(upload)));
    }

    fn push_syncpoint(
        &mut self,
        _pos: WritePos,
        _channel: ChannelHandle,
        id: u16,
        _clean_l2: bool,
        _condition: u8,
    ) {
        self.push(Front3dOp::Syncpoint { id });
    }

    fn push_zpass_counter(
        &mut self,
        _pos: WritePos,
        channel: ChannelHandle,
        op: Maxwell3dZPassCounterOp,
    ) {
        self.push(Front3dOp::ZPassCounter { channel, op });
    }

    fn push_semaphore_report(
        &mut self,
        _pos: WritePos,
        channel: ChannelHandle,
        report: Maxwell3dReport,
        addr: GpuVAddr,
        payload: u32,
        byte_len: ByteLen,
        operation: u8,
        _reads: Vec<GpuVAddrRange>,
        _writes: Vec<GpuVAddrRange>,
    ) {
        let len_u8 = u8::try_from(byte_len.get()).unwrap_or(16);
        self.push(Front3dOp::SemaphoreReport {
            channel,
            report,
            addr,
            payload,
            byte_len: len_u8,
            operation,
        });
    }

    fn push_barrier(&mut self, _pos: WritePos, _channel: ChannelHandle, method: u16) {
        self.push(Front3dOp::Barrier { method });
    }

    fn push_render_condition(&mut self, addr: GpuVAddr, test: RenderTest) {
        self.push(Front3dOp::RenderCondition { addr, test });
    }

    fn push_clear_surface(
        &mut self,
        _pos: WritePos,
        _channel: ChannelHandle,
        conditional: bool,
        rt_index: u8,
        layer: u16,
        color_mask: u8,
        clear_depth: bool,
        clear_stencil: bool,
        color_bits: [u32; 4],
        depth_bits: u32,
        stencil: u32,
        _zeta_range: Option<GpuVAddrRange>,
        targets: Box<Maxwell3dClearTargets>,
        _bound: Vec<GpuVAddrRange>,
        _written: Vec<GpuVAddrRange>,
    ) {
        let snap = build_clear_snapshot(
            rt_index,
            layer,
            color_mask,
            clear_depth,
            clear_stencil,
            color_bits,
            depth_bits,
            stencil,
            &targets,
        );
        self.push(Front3dOp::ClearSurface {
            clear: Box::new(snap),
            conditional,
        });
    }

    fn push_draw_arrays(
        &mut self,
        eng: &mut Maxwell3dEngine,
        _pos: WritePos,
        _channel: ChannelHandle,
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
    ) -> Result<(), MaxwellFrontError> {
        let op = eng.capture_front_draw(
            BackDrawKind::Arrays {
                first_vertex,
                vertex_count,
            },
            topology,
            1,
        )?;
        self.push(op);
        Ok(())
    }

    fn capture_draw_arrays(
        eng: &mut Maxwell3dEngine,
        _pos: WritePos,
        _channel: ChannelHandle,
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
        instance_count: u32,
    ) -> Result<Self::CapturedDraw, MaxwellFrontError> {
        eng.capture_front_draw(
            BackDrawKind::Arrays {
                first_vertex,
                vertex_count,
            },
            topology,
            instance_count,
        )
    }

    fn capture_draw_indexed(
        eng: &mut Maxwell3dEngine,
        _pos: WritePos,
        _channel: ChannelHandle,
        first_index: u32,
        index_count: u32,
        index_format_bytes: u8,
        index_buffer: GpuVAddrRange,
        topology: u32,
        instance_count: u32,
    ) -> Result<Self::CapturedDraw, MaxwellFrontError> {
        eng.capture_front_draw(
            BackDrawKind::Indexed {
                first_index,
                index_count,
                index_format_bytes,
                index_buffer,
            },
            topology,
            instance_count,
        )
    }

    fn push_captured_draw(&mut self, draw: Self::CapturedDraw) {
        self.push(draw);
    }

    fn push_release_list_slot(&mut self, slot: u16) {
        self.push(Front3dOp::ReleaseListSlot { slot });
    }

    fn last_draw_coalesce_target(&mut self) -> Option<DrawCoalesceTarget<'_>> {
        match self.last_mut()? {
            Front3dOp::DrawBase(base) => match base.kind {
                BackDrawKind::Indexed {
                    first_index,
                    index_count,
                    ..
                } if !is_placeholder(index_count) => Some(DrawCoalesceTarget::Indexed {
                    first_index,
                    index_count,
                    topology: base.state.topology,
                    base_instance: base.state.base_instance,
                    instance_count: &mut base.state.instance_count,
                }),
                BackDrawKind::Indexed { .. } => None,
                BackDrawKind::Arrays {
                    first_vertex,
                    vertex_count,
                } if !is_placeholder(vertex_count) => Some(DrawCoalesceTarget::Arrays {
                    first_vertex,
                    vertex_count,
                    topology: base.state.topology,
                    base_instance: base.state.base_instance,
                    instance_count: &mut base.state.instance_count,
                }),
                BackDrawKind::Arrays { .. } => None,
            },
            Front3dOp::DrawDelta(delta) => match delta.kind {
                BackDrawKind::Indexed {
                    first_index,
                    index_count,
                    ..
                } if !is_placeholder(index_count) => Some(DrawCoalesceTarget::Indexed {
                    first_index,
                    index_count,
                    topology: delta.topology,
                    base_instance: delta.base_instance,
                    instance_count: &mut delta.instance_count,
                }),
                BackDrawKind::Indexed { .. } => None,
                BackDrawKind::Arrays {
                    first_vertex,
                    vertex_count,
                } if !is_placeholder(vertex_count) => Some(DrawCoalesceTarget::Arrays {
                    first_vertex,
                    vertex_count,
                    topology: delta.topology,
                    base_instance: delta.base_instance,
                    instance_count: &mut delta.instance_count,
                }),
                BackDrawKind::Arrays { .. } => None,
            },
            _ => None,
        }
    }
}

/// Draws that were left out because their kind is not implemented.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Undrawn {
    /// Draws whose indices come in the pushbuffer (`DRAW_INLINE_INDEX` and its shorter forms).
    pub inline_indexed: u64,
    /// `DRAW_TEXTURE`, a rectangle filled from a texture without shaders of the guest.
    pub textures: u64,
}

impl Undrawn {
    /// Adds the draws of `other`.
    pub const fn merge_from(&mut self, other: Self) {
        self.inline_indexed = self.inline_indexed.saturating_add(other.inline_indexed);
        self.textures = self.textures.saturating_add(other.textures);
    }
}

/// Pure Maxwell 3D (`0xB197`) and Ampere 3D (`0xC797`) engine owning its shadow register bank,
/// MME/MME64 state, native root tables, and inline upload state.
#[expect(
    clippy::struct_excessive_bools,
    reason = "each flag is one independent latch of the engine"
)]
#[derive(Debug, Clone)]
#[derive(viberden_state::SaveState)]
#[state(in_place)]
pub struct Maxwell3dEngine {
    regs: RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
    mme: MaxwellMmeState,
    turing_mme: TuringMmeInterpreter,
    #[state(skip, reason = "the front saves it with the group of channels")]
    turing_shared: Arc<Mutex<TuringMmeSharedContext>>,
    #[state(skip, reason = "the front saves it with the group of channels")]
    turing_version: Arc<AtomicU64>,
    #[state(skip, reason = "made from the program")]
    turing_snapshot_cache: Option<(u64, Arc<TuringMmeProgramSnapshot>)>,
    ampere_mode: bool,
    native_root_tables: NativeRootTables,
    upload: MaxwellI2mState,
    #[state(skip, reason = "a setting of the session")]
    max_upload_bytes: usize,
    pending_macro: Option<u16>,
    macro_params: Vec<u32>,
    #[state(skip, reason = "room for work")]
    macro_emitted_scratch: Vec<MmeEmittedMethod>,
    #[state(skip, reason = "room for work")]
    macro_carried_releases_scratch: Vec<u16>,
    #[state(skip, reason = "room for work")]
    macro_reg_undo_scratch: Vec<super::reg_file::RegUndoEntry>,
    #[state(skip, reason = "room for work")]
    macro_cb_undo_scratch: Vec<(usize, usize, Option<Maxwell3dConstBufferBinding>)>,
    #[state(skip, reason = "room for work")]
    macro_rt_undo_scratch: Vec<(usize, usize, u32, u64)>,
    #[state(skip, reason = "room for work")]
    provisional_scratch: ProvisionalRegScratch,
    draw_indexed: bool,
    /// The indices of the next draw come in the pushbuffer.
    draw_inline_indexed: bool,
    #[state(skip, reason = "only a report")]
    undrawn: Undrawn,
    draw_instance_offset: u32,
    /// What the condition of `RENDER_ENABLE_MODE` `2..=4` said when the mode was written.
    render_condition: RenderCondition,
    #[state(skip, reason = "none is left at a cut")]
    render_mode_stand_ins: StandIns,
    #[expect(
        clippy::vec_box,
        reason = "the boxes are recycled as they are, moving the large state would defeat the pool"
    )]
    #[state(skip, reason = "room for work")]
    draw_state_pool: Vec<Box<Maxwell3dDrawState>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled BackDrawBase boxes avoid per-DrawBase outer Box and ahead allocations"
    )]
    #[state(skip, reason = "room for work")]
    draw_base_pool: Vec<Box<BackDrawBase>>,
    #[expect(
        clippy::vec_box,
        reason = "recycled delta containers retain heap vec capacities across draws"
    )]
    #[state(skip, reason = "room for work")]
    draw_delta_pool: Vec<Box<BackDrawDelta>>,
    #[state(skip, reason = "made from the registers")]
    cached_draw_state: Option<CachedDrawState>,
    #[state(skip, reason = "made from the registers")]
    last_front_draw: Option<LastFrontDrawState>,
    #[state(skip, reason = "made from the registers")]
    draw_state_numbers: DrawStateNumbers,
    #[state(skip, reason = "room for work")]
    front_vs_scratch: Vec<Maxwell3dVertexStream>,
    #[state(skip, reason = "belongs to the session")]
    exec_id: u64,
    #[state(skip, reason = "none is left at a cut")]
    in_flight_fast_draw: Option<DrawStateGens>,
    #[state(skip, reason = "none is left at a cut")]
    in_flight_fast_draw_count: u32,
    #[state(skip, reason = "room for work")]
    root_tables_pool: Option<Box<NativeRootTables>>,
    #[state(skip, reason = "a setting of the session")]
    fast_draw_capture: bool,
    #[state(skip, reason = "counts in this session")]
    const_buffers_gen: u64,
    #[state(skip, reason = "counts in this session")]
    const_buffers_stage_gens: [u64; NUM_BIND_GROUP_STAGES],
    #[state(skip, reason = "counts in this session")]
    const_buffers_dirty_mask: u128,
    const_buffers:
        [[Option<Maxwell3dConstBufferBinding>; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES],
    #[state(skip, reason = "belongs to the session")]
    list_slots: Option<Arc<ListSlotTable>>,
    #[state(skip, reason = "none is left at a cut")]
    list_draw_front: DrawListFront,
    #[state(skip, reason = "room for work")]
    list_emits_scratch: Vec<TaggedWrite>,
    #[state(skip, reason = "room for work")]
    list_releases_scratch: Vec<u16>,
}

impl Maxwell3dEngine {
    /// Creates a clean Maxwell 3D engine with validated MME execution ceilings and default 4 MiB
    /// inline upload ceiling.
    pub fn new(mme_limits: MmeLimits) -> Result<Self, MaxwellFrontError> {
        Self::with_max_upload_bytes(mme_limits, DEFAULT_MAX_INLINE_UPLOAD_BYTES)
    }

    /// Creates a clean Maxwell 3D engine with explicit inline upload byte ceiling.
    pub fn with_max_upload_bytes(
        mme_limits: MmeLimits,
        max_upload_bytes: usize,
    ) -> Result<Self, MaxwellFrontError> {
        if max_upload_bytes == 0 {
            return Err(MaxwellFrontError::InvalidLimit(
                "max_i2m_upload_bytes must be > 0",
            ));
        }
        let mut regs = RegisterBank::new();
        regs.set_reset_default(maxwell3d_reg::RASTERIZE_ENABLE, 1);
        regs.set_reset_default(maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED, 1);
        regs.set_reset_default(
            maxwell3d_reg::VIEWPORT_CLIP_CONTROL,
            Maxwell3dViewportClipControl::DEFAULT_RAW,
        );
        for vp in 0u16..16 {
            regs.set_reset_default(
                maxwell3d_reg::VIEWPORT_BASE
                    .wrapping_add(vp.wrapping_mul(4))
                    .wrapping_add(3),
                1.0_f32.to_bits(),
            );
            regs.set_reset_default(
                maxwell3d_reg::VIEWPORT_TRANSFORM_BASE
                    .wrapping_add(vp.wrapping_mul(8))
                    .wrapping_add(6),
                0x6420, // +X, +Y, +Z, +W identity swizzle
            );
        }
        regs.set_reset_default(maxwell3d_reg::DEPTH_MODE, 1); // ZeroToOne
        regs.set_reset_default(maxwell3d_reg::DEPTH_TEST_FUNC, 0x207); // Always_GL
        regs.set_reset_default(
            maxwell3d_reg::DEPTH_BOUNDS_BASE.wrapping_add(1),
            1.0_f32.to_bits(),
        );
        // Hardware/NVN power-on default: all RGBA channels enabled on all 8 render targets
        // (`Vibeden maxwell_3d.cpp:265-272`). Guests like Sonic Mania rely on this default.
        for rt in 0u16..8 {
            regs.set_reset_default(maxwell3d_reg::COLOR_MASK_BASE.wrapping_add(rt), 0x1111);
        }
        // A guest that never touches conditional rendering draws.
        regs.set_reset_default(maxwell3d_reg::RENDER_ENABLE_MODE, 1);
        regs.set_reset_default(maxwell3d_reg::FRAMEBUFFER_SRGB, 1);
        regs.set_reset_default(maxwell3d_reg::POINT_SIZE, 1.0_f32.to_bits());
        regs.set_reset_default(maxwell3d_reg::GL_FRONT_FACE, 0x0900);
        regs.set_reset_default(maxwell3d_reg::GL_CULL_FACE, 0x0405);
        regs.set_reset_default(maxwell3d_reg::POLYGON_MODE_FRONT, 0x1B02); // Fill
        regs.set_reset_default(maxwell3d_reg::POLYGON_MODE_BACK, 0x1B02); // Fill
        regs.set_reset_default(maxwell3d_reg::LOGIC_OP_FUNC, 0x1503); // Copy
        // Stencil power-on defaults (`Vibeden maxwell_3d.cpp:243-255`).
        for r in [
            maxwell3d_reg::STENCIL_FRONT_OP_FAIL,
            maxwell3d_reg::STENCIL_FRONT_OP_ZFAIL,
            maxwell3d_reg::STENCIL_FRONT_OP_ZPASS,
            maxwell3d_reg::STENCIL_BACK_OP_FAIL,
            maxwell3d_reg::STENCIL_BACK_OP_ZFAIL,
            maxwell3d_reg::STENCIL_BACK_OP_ZPASS,
        ] {
            regs.set_reset_default(r, 1); // Keep_D3D
        }
        regs.set_reset_default(maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x207); // Always_GL
        regs.set_reset_default(maxwell3d_reg::STENCIL_BACK_OP_FUNC, 0x207); // Always_GL
        regs.set_reset_default(maxwell3d_reg::ALPHA_TEST_FUNC, 0x207); // Always_GL
        regs.set_reset_default(maxwell3d_reg::STENCIL_FRONT_FUNC_MASK, 0xFFFF_FFFF);
        regs.set_reset_default(maxwell3d_reg::STENCIL_FRONT_MASK, 0xFFFF_FFFF);
        regs.set_reset_default(maxwell3d_reg::STENCIL_BACK_FUNC_MASK, 0xFFFF_FFFF);
        regs.set_reset_default(maxwell3d_reg::STENCIL_BACK_MASK, 0xFFFF_FFFF);
        regs.set_reset_default(maxwell3d_reg::STENCIL_TWO_SIDE_ENABLE, 1);
        // Blend power-on defaults (`Vibeden maxwell_3d.cpp:229-241`), with separate_alpha = 1
        // so guests writing per-RT alpha equations/factors without rewriting separate_alpha work.
        regs.set_reset_default(maxwell3d_reg::BLEND_BASE, 1);
        regs.set_reset_default(maxwell3d_reg::BLEND_BASE.wrapping_add(1), 1); // Add_D3D
        regs.set_reset_default(maxwell3d_reg::BLEND_BASE.wrapping_add(2), 2); // One_D3D
        regs.set_reset_default(maxwell3d_reg::BLEND_BASE.wrapping_add(3), 1); // Zero_D3D
        regs.set_reset_default(maxwell3d_reg::BLEND_BASE.wrapping_add(4), 1); // Add_D3D
        regs.set_reset_default(maxwell3d_reg::BLEND_BASE.wrapping_add(5), 2); // One_D3D
        regs.set_reset_default(maxwell3d_reg::BLEND_BASE.wrapping_add(7), 1); // Zero_D3D
        for rt in 0u16..8 {
            let b = maxwell3d_reg::BLEND_PER_TARGET_BASE.wrapping_add(rt.wrapping_mul(8));
            regs.set_reset_default(b, 1);
            regs.set_reset_default(b.wrapping_add(1), 1);
            regs.set_reset_default(b.wrapping_add(2), 2);
            regs.set_reset_default(b.wrapping_add(3), 1);
            regs.set_reset_default(b.wrapping_add(4), 1);
            regs.set_reset_default(b.wrapping_add(5), 2);
            regs.set_reset_default(b.wrapping_add(6), 1);
        }
        let turing_shared = TuringMmeSharedContext::new_shared();
        let turing_version = turing_shared
            .lock()
            .map_or_else(|_| Arc::new(AtomicU64::new(0)), |ctx| ctx.version_counter());
        Ok(Self {
            regs,
            mme: MaxwellMmeState::new(mme_limits)?,
            turing_mme: TuringMmeInterpreter::default(),
            turing_shared,
            turing_version,
            turing_snapshot_cache: None,
            ampere_mode: false,
            native_root_tables: NativeRootTables::new_tagged(),
            upload: MaxwellI2mState::default(),
            max_upload_bytes,
            pending_macro: None,
            macro_params: Vec::new(),
            macro_emitted_scratch: Vec::new(),
            macro_carried_releases_scratch: Vec::new(),
            macro_reg_undo_scratch: Vec::new(),
            macro_cb_undo_scratch: Vec::new(),
            macro_rt_undo_scratch: Vec::new(),
            provisional_scratch: ProvisionalRegScratch::default(),
            draw_indexed: false,
            draw_inline_indexed: false,
            undrawn: Undrawn::default(),
            draw_instance_offset: 0,
            render_condition: RenderCondition::Known(true),
            render_mode_stand_ins: StandIns::NONE,
            draw_state_pool: Vec::new(),
            draw_base_pool: Vec::new(),
            draw_delta_pool: Vec::new(),
            cached_draw_state: None,
            last_front_draw: None,
            draw_state_numbers: DrawStateNumbers::default(),
            front_vs_scratch: Vec::new(),
            exec_id: 0,
            in_flight_fast_draw: None,
            in_flight_fast_draw_count: 0,
            root_tables_pool: None,
            fast_draw_capture: false,
            const_buffers_gen: 1,
            const_buffers_stage_gens: [1; NUM_BIND_GROUP_STAGES],
            const_buffers_dirty_mask: 0,
            const_buffers: [[None; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES],
            list_slots: None,
            list_draw_front: DrawListFront::default(),
            list_emits_scratch: Vec::new(),
            list_releases_scratch: Vec::new(),
        })
    }

    /// Returns `true` when Ampere 3D (`0xC797`) mode is active (Turing MME64, `NativeRootTables`,
    /// 64-bit per-stage shader GPU VAs).
    #[must_use]
    pub const fn is_ampere_mode(&self) -> bool {
        self.ampere_mode
    }

    /// Explicitly enables or disables Ampere 3D (`0xC797`) mode.
    pub fn set_ampere_mode(&mut self, enabled: bool) {
        self.ampere_mode = enabled;
    }

    /// Returns a shared reference to the Ampere inline root tables (`banks 24..=31`).
    #[must_use]
    pub const fn native_root_tables(&self) -> &NativeRootTables {
        &self.native_root_tables
    }

    /// Returns a shared reference to the owned Turing MME64 interpreter.
    #[must_use]
    pub const fn turing_mme(&self) -> &TuringMmeInterpreter {
        &self.turing_mme
    }

    /// Returns a cloned handle to the TSG-shared MME64 program store context.
    #[must_use]
    pub fn shared_turing_context(&self) -> Arc<Mutex<TuringMmeSharedContext>> {
        Arc::clone(&self.turing_shared)
    }

    /// Attaches a TSG-shared MME64 program store context so 3D (`0xC797`) and Compute (`0xC7C0`)
    /// channels bound to the same TSG share MME64 instruction RAM and macro start addresses.
    pub fn set_shared_turing_context(&mut self, ctx: Arc<Mutex<TuringMmeSharedContext>>) {
        let ver = ctx
            .lock()
            .map_or_else(|_| Arc::new(AtomicU64::new(0)), |c| c.version_counter());
        self.turing_shared = ctx;
        self.turing_version = ver;
        self.turing_snapshot_cache = None;
    }

    /// Attaches the shared SL-5 indirect list slot table for carried 3D array draws.
    pub fn set_list_slots(&mut self, table: Arc<ListSlotTable>) {
        self.list_slots = Some(table);
    }

    #[inline]
    pub(crate) fn can_prepare_list_draw(&self) -> bool {
        self.list_slots.is_some()
            && self.pending_macro.is_none()
            && self.macro_params.is_empty()
            && self.regs.shadow_control() != ShadowRamControl::Replay
    }

    #[inline]
    pub(crate) fn can_prepare_list_indexed_draw(&self, data_method: u16) -> bool {
        self.list_slots.is_some()
            && self.ampere_mode
            && !self.list_draw_front.pending()
            && self.pending_macro == Some(data_method.wrapping_sub(1))
            && self.macro_params.len() == 1
            && self.regs.shadow_control() != ShadowRamControl::Replay
    }

    /// Validates an upcoming 5-word indirect indexed draw continuation (`0x0E51` etc.) matching
    /// `InstancedIndexedDraw` or `InstancedIndexedDrawCb` and prepares `slot` on `DrawListFront`.
    pub(crate) fn prepare_list_indexed_draw(
        &mut self,
        data_method: u16,
        slot: u32,
        releases: &mut Vec<u16>,
    ) -> Result<bool, MaxwellFrontError> {
        let Some(ref table) = self.list_slots else {
            return Ok(false);
        };
        let macro_method = data_method.wrapping_sub(1);
        if self.pending_macro != Some(macro_method) || self.macro_params.len() != 1 {
            return Ok(false);
        }
        let Some(&p0) = self.macro_params.first() else {
            return Ok(false);
        };
        // Only carry non-subsequent draws (`inst_mode == 0`) with native Vulkan u16/u32 IB and
        // non-emulated topology so `vkCmdDrawIndexedIndirect` matches hardware bit-for-bit.
        if (p0.wrapping_shr(26) & 3) != 0
            || !self.rendering_enabled()
            || self.regs.read(0x05F2) >= 0x100
            || !matches!(self.regs.read(0x05F6), 1 | 2)
        {
            return Ok(false);
        }
        let topology = if self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL) == 1 {
            match self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE) {
                0x0 => p0 & 0xFFFF,
                0x1 => 0x0,
                0x2 => 0x1,
                v @ (0x3..=0x5 | 0xA..=0xE) => v,
                _ => return Ok(false),
            }
        } else {
            p0 & 0xFFFF
        };
        if matches!(topology, 2 | 7 | 8) {
            return Ok(false);
        }
        let size_base = maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE;
        let native_size = u64::from(self.regs.read(size_base) & 0xFF)
            .wrapping_shl(32)
            .wrapping_add(u64::from(self.regs.read(size_base.wrapping_add(1))));
        if native_size == 0 {
            return Ok(false);
        }
        let cur_ver = self.turing_version.load(Ordering::Acquire);
        let cache_stale = !matches!(
            self.turing_snapshot_cache,
            Some((cached_ver, _)) if cached_ver == cur_ver
        );
        if cache_stale {
            let mut ctx = self.turing_shared.lock().map_err(|_| {
                MaxwellFrontError::InvalidEngineConfig("Turing MME64 shared context lock poisoned")
            })?;
            let (ver, s) = ctx.graphics_snapshot();
            drop(ctx);
            self.turing_snapshot_cache = Some((ver, s));
        }
        let Some((_, ref snap)) = self.turing_snapshot_cache else {
            return Ok(false);
        };
        let offset = usize::from(macro_method.wrapping_sub(maxwell3d_reg::MACRO_REGISTERS_START));
        let macro_index = offset.wrapping_shr(1) % MME_MACRO_COUNT;
        let with_cb = match snap.macro_hle(macro_index) {
            NativeMacroHleId::InstancedIndexedDraw => false,
            NativeMacroHleId::InstancedIndexedDrawCb => true,
            _ => return Ok(false),
        };
        let cb_patch_va = if with_cb {
            let Ok(cb_base) = combine_gpu_va_40(
                self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH),
                self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW),
                "maxwell3d_const_buffer",
            ) else {
                return Ok(false);
            };
            let cb_size = self.regs.read(maxwell3d_reg::CONST_BUFFER_SIZE);
            if cb_base.get() == 0 || cb_size < 0x0648 {
                return Ok(false);
            }
            cb_base.get().wrapping_add(0x0640)
        } else {
            0
        };
        let regs = &self.regs;
        self.list_draw_front
            .prune(|m| regs.read(m), |m| regs.read_shadow(m), table, releases);
        table.set_indexed_cb_patch_va(slot, cb_patch_va);
        self.list_draw_front
            .prepare_indexed_call(slot, macro_method, with_cb, table, releases);
        Ok(true)
    }

    /// Dry-runs an upcoming 2-word Ampere 3D macro call with placeholders from `slot`.
    pub(crate) fn prepare_list_draw(
        &mut self,
        macro_method: u16,
        slot: u32,
        releases: &mut Vec<u16>,
    ) -> Result<Option<ListDrawWords>, MaxwellFrontError> {
        let Some(ref table) = self.list_slots else {
            return Ok(None);
        };
        self.ampere_mode = true;
        let cur_ver = self.turing_version.load(Ordering::Acquire);
        let cache_stale = !matches!(
            self.turing_snapshot_cache,
            Some((cached_ver, _)) if cached_ver == cur_ver
        );
        if cache_stale {
            let mut ctx = self.turing_shared.lock().map_err(|_| {
                MaxwellFrontError::InvalidEngineConfig("Turing MME64 shared context lock poisoned")
            })?;
            let (ver, s) = ctx.graphics_snapshot();
            drop(ctx);
            self.turing_snapshot_cache = Some((ver, s));
        }
        let Some((_, ref snap)) = self.turing_snapshot_cache else {
            return Ok(None);
        };
        let offset = usize::from(macro_method.wrapping_sub(maxwell3d_reg::MACRO_REGISTERS_START));
        let macro_index = offset.wrapping_shr(1) % MME_MACRO_COUNT;
        let regs = &self.regs;
        Ok(self.list_draw_front.prepare_call(
            snap,
            macro_index,
            slot,
            self.turing_mme.data_ram(),
            |m| regs.read(m),
            |m| regs.read_shadow(m),
            table,
            releases,
        ))
    }

    fn prune_list_draw_front<O: Op3dOut>(&mut self, out: &mut O) {
        if !self.list_draw_front.busy() {
            return;
        }
        let Some(ref table) = self.list_slots else {
            return;
        };
        let regs = &self.regs;
        self.list_releases_scratch.clear();
        self.list_draw_front.prune(
            |m| regs.read(m),
            |m| regs.read_shadow(m),
            table,
            &mut self.list_releases_scratch,
        );
        if regs.shadow_control() == ShadowRamControl::Replay {
            for m in [
                maxwell3d_reg::VERTEX_BUFFER_FIRST,
                maxwell3d_reg::VERTEX_BUFFER_COUNT,
            ] {
                let val = regs.read(m);
                if table.stands_in(&[val]) && !self.list_draw_front.holds(m, val) {
                    table
                        .replay_unheld_placeholders
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        for &slot in &self.list_releases_scratch {
            out.push_release_list_slot(slot);
        }
        self.list_releases_scratch.clear();
    }

    fn settle_list_draw_regs<O: Op3dOut>(
        &mut self,
        bus: Option<&mut (dyn GpuMemoryReader + '_)>,
        params: &mut [u32],
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        if !self.list_draw_front.busy() {
            return Ok(());
        }
        let Some(table) = self.list_slots.clone() else {
            return Ok(());
        };
        let slots = self.list_draw_front.collect_concretize_slots();
        let mut words = vec![0_u32; slots.len().saturating_mul(SLOT_WORDS as usize)];
        if !slots.is_empty() {
            let Some(bus) = bus else {
                return Err(MaxwellFrontError::InvalidEngineConfig(
                    "list indirect draw slot read requires bus",
                ));
            };
            bus.read_list_slots(&slots, &mut words).map_err(|_| {
                MaxwellFrontError::InvalidEngineConfig("list indirect draw slot read failed")
            })?;
        }
        self.list_releases_scratch.clear();
        let (reg_updates, shadow_updates) = self.list_draw_front.apply_concretized(
            &slots,
            &words,
            params,
            &table,
            &mut self.list_releases_scratch,
        );
        for (method, val) in reg_updates {
            let _ = self.regs.write_direct(method, val);
        }
        for (method, val) in shadow_updates {
            self.regs.write_shadow_direct(method, val);
        }
        for &slot in &self.list_releases_scratch {
            out.push_release_list_slot(slot);
        }
        self.list_releases_scratch.clear();
        Ok(())
    }

    /// Returns the currently bound per-stage constant buffer slots (`[stage][0..18]`).
    #[must_use]
    pub const fn const_buffers(
        &self,
    ) -> &[[Option<Maxwell3dConstBufferBinding>; MAX_CONST_BUFFER_SLOTS]; NUM_BIND_GROUP_STAGES]
    {
        &self.const_buffers
    }

    /// Returns `Some((written_bytes, expected_bytes))` if an inline upload is still in flight.
    #[must_use]
    pub fn active_upload_progress(&self) -> Option<(usize, usize)> {
        self.upload.active_progress()
    }

    /// Returns a shared reference to the Maxwell 3D shadow register bank.
    #[must_use]
    pub const fn regs(&self) -> &RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS> {
        &self.regs
    }

    /// Returns a mutable reference to the Maxwell 3D shadow register bank.
    pub fn regs_mut(&mut self) -> &mut RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS> {
        &mut self.regs
    }

    /// Returns a shared reference to the owned MME bytecode/macro state.
    #[must_use]
    pub const fn mme(&self) -> &MaxwellMmeState {
        &self.mme
    }

    /// Returns a mutable reference to the owned MME bytecode/macro state.
    pub fn mme_mut(&mut self) -> &mut MaxwellMmeState {
        &mut self.mme
    }

    /// Processes a single forwarded [`EngineMethodDispatch`] for class `0xB197` or `0xC797`,
    /// appending zero or more [`Maxwell3dOp`]s to caller-owned `out`.
    pub fn call_method(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        dispatch: EngineMethodDispatch,
        out: &mut Vec<Maxwell3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        self.call_method_with_bus(pos, channel, dispatch, None, out)
    }

    #[cfg(test)]
    pub(crate) fn recycle_draw_state(
        &mut self,
        mut state: Box<Maxwell3dDrawState>,
        restored: bool,
    ) {
        self.in_flight_fast_draw_count = self.in_flight_fast_draw_count.saturating_sub(1);
        let tag = self.in_flight_fast_draw.take();
        if restored
            && self.in_flight_fast_draw_count == 0
            && let Some(gens) = tag
        {
            if let Some(prev) = self.cached_draw_state.replace(CachedDrawState {
                draw_state_gen: gens.draw_state_gen,
                const_buffers_gen: gens.const_buffers_gen,
                vertex_stream_range_gen: gens.vertex_stream_range_gen,
                blend_state_gen: gens.blend_state_gen,
                cull_bias_gen: gens.cull_bias_gen,
                viewport_scissor_gen: gens.viewport_scissor_gen,
                depth_stencil_gen: gens.depth_stencil_gen,
                shader_programs_gen: gens.shader_programs_gen,
                vertex_layout_gen: gens.vertex_layout_gen,
                primitive_restart_gen: gens.primitive_restart_gen,
                ampere_mode: gens.ampere_mode,
                state,
            }) {
                let mut prev_state = prev.state;
                if let Some(rt) = prev_state.native_root_tables.take() {
                    self.root_tables_pool = Some(rt);
                }
                if self.draw_state_pool.len() < 4 {
                    self.draw_state_pool.push(prev_state);
                }
            }
            return;
        }
        if let Some(rt) = state.native_root_tables.take() {
            self.root_tables_pool = Some(rt);
        }
        if self.draw_state_pool.len() < 4 {
            self.draw_state_pool.push(state);
        }
    }

    pub(crate) fn set_exec_id(&mut self, exec_id: u64) {
        self.exec_id = exec_id;
    }

    #[inline]
    pub(crate) fn has_recycled_draw_base(&self) -> bool {
        !self.draw_base_pool.is_empty()
    }

    #[inline]
    pub(crate) fn has_recycled_draw_delta(&self) -> bool {
        !self.draw_delta_pool.is_empty()
    }

    /// Returns a cleared [`BackDrawBase`] allocation back to `GPUFront`'s pool.
    pub(crate) fn push_recycled_draw_base(&mut self, mut base: Box<BackDrawBase>) {
        if self.draw_base_pool.len() < 128 {
            base.clear_for_recycle();
            self.draw_base_pool.push(base);
        }
    }

    /// Returns a [`BackDrawBase`] that `FrontRecyclePools` already cleared, avoiding touching cold
    /// cross-core cache lines until `capture_front_draw` pops it.
    #[inline]
    pub(crate) fn push_precleared_draw_base(&mut self, base: Box<BackDrawBase>) {
        if self.draw_base_pool.len() < 128 {
            self.draw_base_pool.push(base);
        }
    }

    /// Returns a [`BackDrawDelta`] that `FrontRecyclePools` already cleared.
    #[inline]
    pub(crate) fn push_precleared_draw_delta(&mut self, delta: Box<BackDrawDelta>) {
        if self.draw_delta_pool.len() < 128 {
            self.draw_delta_pool.push(delta);
        }
    }

    #[inline]
    const fn state_epoch_for(&self, number: u64) -> u64 {
        if number < (1_u64 << 40) && self.exec_id < (1_u64 << 24) {
            self.exec_id.wrapping_shl(40) | number
        } else {
            0
        }
    }

    pub(crate) fn call_method_with_bus_fast(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        dispatch: EngineMethodDispatch,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut Vec<Front3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        if !dispatch.class.is_3d() {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "dispatch class is not Maxwell3d",
            ));
        }
        self.ampere_mode = dispatch.class == MaxwellEngineClass::Ampere3d;
        if dispatch.method >= maxwell3d_reg::MACRO_REGISTERS_START {
            return self.process_macro_dispatch(pos, channel, dispatch, bus, out);
        }
        if self.pending_macro.is_some() {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "non-macro method arrived while macro call was pending",
            ));
        }
        self.apply_non_macro_method(pos, channel, dispatch.method, dispatch.argument, bus, out)
    }

    /// Fast path for a single plain (non-special, non-macro) 3D register write when no macro call
    /// is pending, bypassing `LazyFlushMacroBus` and `ops_3d` setup in the front executor loop.
    #[inline]
    pub(crate) fn try_write_plain_single(
        &mut self,
        class: MaxwellEngineClass,
        method: u16,
        argument: u32,
    ) -> Option<Result<(), MaxwellFrontError>> {
        if method < maxwell3d_reg::MACRO_REGISTERS_START
            && self.pending_macro.is_none()
            && !is_special_3d_method(method)
        {
            self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
            return Some(self.regs.write(method, argument).map(|_| ()));
        }
        None
    }

    /// Fast path for a single direct non-macro or macro 3D method from the streaming puller.
    ///
    /// Pure register writes (no side effects or triggers) take 1 register write and zero
    /// `Front3dOp` buffer touches.
    #[inline]
    #[expect(
        clippy::too_many_arguments,
        reason = "one parameter per value the caller already decoded"
    )]
    pub(crate) fn call_single_3d_fast(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        class: MaxwellEngineClass,
        method: u16,
        argument: u32,
        is_last_call: bool,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut Vec<Front3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
        if method < maxwell3d_reg::MACRO_REGISTERS_START
            && self.pending_macro.is_none()
            && !is_special_3d_method(method)
        {
            let _ = self.regs.write(method, argument)?;
            return Ok(());
        }
        if method >= maxwell3d_reg::MACRO_REGISTERS_START {
            self.process_macro_dispatch(
                pos,
                channel,
                EngineMethodDispatch {
                    subchannel: 0,
                    class,
                    method,
                    argument,
                    is_last_call,
                },
                bus,
                out,
            )
        } else if self.pending_macro.is_some() {
            Err(MaxwellFrontError::InvalidEngineConfig(
                "non-macro method arrived while macro call was pending",
            ))
        } else {
            self.apply_non_macro_method(pos, channel, method, argument, bus, out)
        }
    }

    /// Attempts to apply a contiguous `CONST_BUFFER_DATA` (`0x08E4..=0x08F3`) burst directly,
    /// including NVN's `IncreasingOnce` `(CONST_BUFFER_OFFSET, data...)` and `Increasing`
    /// `(0x08E0..=0x08E3, data...)` forms, returning `Some((write_va, data_start_idx))` if all
    /// data words fit the configured constant buffer and shadow RAM is not in `Replay` mode.
    /// On `None`, caller falls back word-by-word without side effects.
    pub(crate) fn try_apply_const_buffer_burst(
        &mut self,
        class: MaxwellEngineClass,
        mode: SubmissionMode,
        method: u16,
        incremented_once: bool,
        words: &[u32],
    ) -> Option<(GpuVAddr, usize)> {
        if words.is_empty()
            || self.pending_macro.is_some()
            || self.regs.shadow_control() == ShadowRamControl::Replay
        {
            return None;
        }
        // Form A: `IncreasingOnce` starting at `CONST_BUFFER_OFFSET` (`0x08E3`), where word 0
        // updates the offset and words `1..` stream into `CONST_BUFFER_DATA_FIRST` (`0x08E4`).
        if mode == SubmissionMode::IncreasingOnce
            && !incremented_once
            && method == maxwell3d_reg::CONST_BUFFER_OFFSET
            && words.len() >= 2
        {
            let data = words.get(1..)?;
            let base_addr = combine_gpu_va_40(
                self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH),
                self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW),
                "maxwell3d_const_buffer",
            )
            .ok()?;
            if base_addr.get() == 0 {
                return None;
            }
            let size = self.regs.read(maxwell3d_reg::CONST_BUFFER_SIZE);
            let offset = *words.first()?;
            let byte_len_u32 = u32::try_from(data.len().checked_mul(4)?).ok()?;
            let end_offset = offset.checked_add(byte_len_u32)?;
            if end_offset > size {
                return None;
            }
            let write_va = base_addr.get().checked_add(u64::from(offset))?;
            self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
            let _ = self.regs.write(maxwell3d_reg::CONST_BUFFER_OFFSET, offset).ok()?;
            if let Some(&last_word) = data.last() {
                let _ = self
                    .regs
                    .write(maxwell3d_reg::CONST_BUFFER_DATA_FIRST, last_word)
                    .ok()?;
            }
            self.regs
                .write_direct(maxwell3d_reg::CONST_BUFFER_OFFSET, end_offset)
                .ok()?;
            return Some((GpuVAddr::new(write_va), 1));
        }

        // Form B: `Increasing` starting at `0x08E0..=0x08E3` spilling into `0x08E4..=0x08F3`.
        if matches!(mode, SubmissionMode::Increasing | SubmissionMode::IncreasingOld)
            && (maxwell3d_reg::CONST_BUFFER_SIZE..=maxwell3d_reg::CONST_BUFFER_OFFSET)
                .contains(&method)
        {
            let last_step = u16::try_from(words.len().saturating_sub(1)).ok()?;
            let end_method = method.checked_add(last_step)?;
            if end_method < maxwell3d_reg::CONST_BUFFER_DATA_FIRST
                || end_method > maxwell3d_reg::CONST_BUFFER_DATA_LAST
            {
                return None;
            }
            let data_start = usize::from(maxwell3d_reg::CONST_BUFFER_DATA_FIRST.saturating_sub(method));
            let data = words.get(data_start..)?;
            if data.is_empty() {
                return None;
            }
            let mut size = self.regs.read(maxwell3d_reg::CONST_BUFFER_SIZE);
            let mut addr_hi = self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH);
            let mut addr_lo = self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW);
            let mut offset = self.regs.read(maxwell3d_reg::CONST_BUFFER_OFFSET);
            for (i, &w) in words.get(..data_start)?.iter().enumerate() {
                let m = method.wrapping_add(u16::try_from(i).ok()?);
                match m {
                    maxwell3d_reg::CONST_BUFFER_SIZE => size = w,
                    maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH => addr_hi = w,
                    maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW => addr_lo = w,
                    maxwell3d_reg::CONST_BUFFER_OFFSET => offset = w,
                    _ => return None,
                }
            }
            let base_addr = combine_gpu_va_40(addr_hi, addr_lo, "maxwell3d_const_buffer").ok()?;
            if base_addr.get() == 0 {
                return None;
            }
            let byte_len_u32 = u32::try_from(data.len().checked_mul(4)?).ok()?;
            let end_offset = offset.checked_add(byte_len_u32)?;
            if end_offset > size {
                return None;
            }
            let write_va = base_addr.get().checked_add(u64::from(offset))?;
            self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
            for (i, &w) in words.iter().enumerate() {
                let step = u16::try_from(i).ok()?;
                let _ = self.regs.write(method.wrapping_add(step), w).ok()?;
            }
            self.regs
                .write_direct(maxwell3d_reg::CONST_BUFFER_OFFSET, end_offset)
                .ok()?;
            return Some((GpuVAddr::new(write_va), data_start));
        }

        // Form C: direct `CONST_BUFFER_DATA_FIRST..=LAST` burst (`NonIncreasing`, `Increasing`,
        // or continuation of `IncreasingOnce` after the initial step).
        let is_non_inc = matches!(
            mode,
            SubmissionMode::NonIncreasing | SubmissionMode::NonIncreasingOld
        ) || (mode == SubmissionMode::IncreasingOnce && incremented_once);
        let is_cbuf_range = if is_non_inc {
            (maxwell3d_reg::CONST_BUFFER_DATA_FIRST..=maxwell3d_reg::CONST_BUFFER_DATA_LAST)
                .contains(&method)
        } else if matches!(mode, SubmissionMode::Increasing | SubmissionMode::IncreasingOld) {
            let last_step = u16::try_from(words.len().saturating_sub(1)).ok()?;
            let end_method = method.checked_add(last_step)?;
            method >= maxwell3d_reg::CONST_BUFFER_DATA_FIRST
                && end_method <= maxwell3d_reg::CONST_BUFFER_DATA_LAST
        } else {
            false
        };
        if !is_cbuf_range {
            return None;
        }
        self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
        let base_addr = combine_gpu_va_40(
            self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH),
            self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW),
            "maxwell3d_const_buffer",
        )
        .ok()?;
        if base_addr.get() == 0 {
            return None;
        }
        let size = self.regs.read(maxwell3d_reg::CONST_BUFFER_SIZE);
        let offset = self.regs.read(maxwell3d_reg::CONST_BUFFER_OFFSET);
        let byte_len_u32 = u32::try_from(words.len().checked_mul(4)?).ok()?;
        let end_offset = offset.checked_add(byte_len_u32)?;
        if end_offset > size {
            return None;
        }
        let write_va = base_addr.get().checked_add(u64::from(offset))?;
        if is_non_inc {
            if let Some(&last_word) = words.last() {
                let _ = self.regs.write(method, last_word).ok()?;
            }
        } else {
            for (i, &w) in words.iter().enumerate() {
                let step = u16::try_from(i).ok()?;
                let _ = self.regs.write(method.wrapping_add(step), w).ok()?;
            }
        }
        self.regs
            .write_direct(maxwell3d_reg::CONST_BUFFER_OFFSET, end_offset)
            .ok()?;
        Some((GpuVAddr::new(write_va), 0))
    }

    /// Attempts to apply a contiguous `SET_ROOT_TABLE_DATA` burst (or `IncreasingOnce`
    /// `(SET_ROOT_TABLE_SELECTOR, data...)` burst) on Ampere 3D.
    pub(crate) fn try_apply_root_table_burst(
        &mut self,
        class: MaxwellEngineClass,
        mode: SubmissionMode,
        method: u16,
        incremented_once: bool,
        words: &[u32],
    ) -> bool {
        if words.is_empty()
            || class != MaxwellEngineClass::Ampere3d
            || self.pending_macro.is_some()
            || self.regs.shadow_control() == ShadowRamControl::Replay
        {
            return false;
        }
        if method == maxwell3d_reg::SET_ROOT_TABLE_SELECTOR
            && mode == SubmissionMode::IncreasingOnce
            && !incremented_once
            && words.len() >= 2
        {
            let Some(&sel) = words.first() else {
                return false;
            };
            let Some(data) = words.get(1..) else {
                return false;
            };
            let offset = ((sel >> 8) & 0xFF) as usize;
            let byte_len = data.len().saturating_mul(4);
            if !offset.is_multiple_of(4) || offset.saturating_add(byte_len) > 256 {
                return false;
            }
            self.ampere_mode = true;
            let _ = self.regs.write(maxwell3d_reg::SET_ROOT_TABLE_SELECTOR, sel);
            self.native_root_tables.select(sel);
            if !self.native_root_tables.load_slice(data) {
                return false;
            }
            if let Some(&last_word) = data.last() {
                let _ = self.regs.write(maxwell3d_reg::SET_ROOT_TABLE_DATA, last_word);
            }
            return true;
        }
        let is_non_inc = matches!(
            mode,
            SubmissionMode::NonIncreasing | SubmissionMode::NonIncreasingOld
        ) || (mode == SubmissionMode::IncreasingOnce && incremented_once);
        if method != maxwell3d_reg::SET_ROOT_TABLE_DATA || !is_non_inc {
            return false;
        }
        self.ampere_mode = true;
        if !self.native_root_tables.load_slice(words) {
            return false;
        }
        if let Some(&last_word) = words.last() {
            let _ = self.regs.write(method, last_word);
        }
        true
    }

    /// Attempts to apply a contiguous burst of plain (non-special, non-macro) 3D register writes
    /// directly into the register bank, bypassing per-word dispatch, `WritePos` construction, and
    /// `Maxwell3dOp` scratch handling.
    #[inline]
    pub(crate) fn try_apply_plain_reg_burst(
        &mut self,
        class: MaxwellEngineClass,
        mode: SubmissionMode,
        method: u16,
        incremented_once: bool,
        words: &[u32],
    ) -> bool {
        if words.is_empty()
            || self.pending_macro.is_some()
            || method >= maxwell3d_reg::MACRO_REGISTERS_START
        {
            return false;
        }
        let start = usize::from(method);
        match mode {
            SubmissionMode::Increasing | SubmissionMode::IncreasingOld => {
                let Some(end) = start.checked_add(words.len().saturating_sub(1)) else {
                    return false;
                };
                if end >= usize::from(maxwell3d_reg::MACRO_REGISTERS_START)
                    || end >= MAXWELL_3D_REG_COUNT
                    || any_special_3d_method_in_range(start, end)
                {
                    return false;
                }
                if self.list_draw_front.busy()
                    && ((start <= usize::from(maxwell3d_reg::VERTEX_BUFFER_COUNT)
                        && end >= usize::from(maxwell3d_reg::VERTEX_BUFFER_FIRST))
                        || (start <= 0x05F8 && end >= 0x05F7))
                {
                    return false;
                }
                self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
                self.regs.write_increasing_plain_slice(start, words);
                true
            }
            SubmissionMode::NonIncreasing | SubmissionMode::NonIncreasingOld => {
                if start >= MAXWELL_3D_REG_COUNT || is_special_3d_method(method) {
                    return false;
                }
                if self.list_draw_front.busy()
                    && (method == maxwell3d_reg::VERTEX_BUFFER_FIRST
                        || method == maxwell3d_reg::VERTEX_BUFFER_COUNT
                        || method == 0x05F7
                        || method == 0x05F8)
                {
                    return false;
                }
                self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
                self.regs.write_non_increasing_plain_slice(start, words);
                true
            }
            SubmissionMode::IncreasingOnce => {
                if incremented_once || words.len() == 1 {
                    if start >= MAXWELL_3D_REG_COUNT || is_special_3d_method(method) {
                        return false;
                    }
                    if self.list_draw_front.busy()
                        && (method == maxwell3d_reg::VERTEX_BUFFER_FIRST
                            || method == maxwell3d_reg::VERTEX_BUFFER_COUNT
                            || method == 0x05F7
                            || method == 0x05F8)
                    {
                        return false;
                    }
                    self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
                    self.regs.write_non_increasing_plain_slice(start, words);
                    return true;
                }
                let next_method = method.wrapping_add(1);
                let next = start.saturating_add(1);
                if next >= usize::from(maxwell3d_reg::MACRO_REGISTERS_START)
                    || next >= MAXWELL_3D_REG_COUNT
                    || is_special_3d_method(method)
                    || is_special_3d_method(next_method)
                {
                    return false;
                }
                if self.list_draw_front.busy()
                    && ((start <= usize::from(maxwell3d_reg::VERTEX_BUFFER_COUNT)
                        && next >= usize::from(maxwell3d_reg::VERTEX_BUFFER_FIRST))
                        || (start <= 0x05F8 && next >= 0x05F7))
                {
                    return false;
                }
                let (Some(&first), Some(rest)) = (words.first(), words.get(1..)) else {
                    return false;
                };
                self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
                self.regs.write_non_increasing_plain_slice(start, &[first]);
                self.regs.write_non_increasing_plain_slice(next, rest);
                true
            }
            SubmissionMode::Inline => false,
        }
    }

    /// Processes a contiguous MME macro argument burst (`method >= MACRO_REGISTERS_START`) in one
    /// slice append instead of per-word dispatch.
    #[expect(
        clippy::too_many_arguments,
        reason = "batched macro parameter ingestion avoids per-argument puller and engine round-trips"
    )]
    pub(crate) fn call_macro_burst_fast(
        &mut self,
        last_pos: WritePos,
        channel: ChannelHandle,
        class: MaxwellEngineClass,
        mode: SubmissionMode,
        method: u16,
        incremented_once: bool,
        ends_packet: bool,
        words: &[u32],
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut Vec<Front3dOp>,
    ) -> Result<bool, MaxwellFrontError> {
        if words.is_empty() || method < maxwell3d_reg::MACRO_REGISTERS_START {
            return Ok(false);
        }
        self.ampere_mode = class == MaxwellEngineClass::Ampere3d;
        // Standard NVN macro invocation packets:
        // - `IncreasingOnce` starting on even method (`!incremented_once`): word 0 starts macro,
        //   words 1.. go to `method + 1`.
        // - `NonIncreasing` / `IncreasingOnce` already on odd method (`active + 1`): continuation.
        // - Single word on even method (`words.len() == 1`).
        let macro_method = match (self.pending_macro, mode) {
            (None, SubmissionMode::IncreasingOnce) if !incremented_once && (method & 1) == 0 => {
                self.pending_macro = Some(method);
                method
            }
            (None, _) if words.len() == 1 && (method & 1) == 0 => {
                self.pending_macro = Some(method);
                method
            }
            (
                Some(active),
                SubmissionMode::NonIncreasing
                | SubmissionMode::NonIncreasingOld
                | SubmissionMode::IncreasingOnce,
            ) if (mode != SubmissionMode::IncreasingOnce || incremented_once)
                && method == active.wrapping_add(1) =>
            {
                active
            }
            _ => return Ok(false),
        };
        let new_len = self.macro_params.len().saturating_add(words.len());
        if new_len > MAX_MACRO_PARAMS {
            self.pending_macro = None;
            self.macro_params.clear();
            return Err(MaxwellFrontError::LimitExceeded {
                field: "max_macro_params",
                actual: MAX_MACRO_PARAMS.saturating_add(1),
                limit: MAX_MACRO_PARAMS,
            });
        }
        if !ends_packet {
            self.macro_params.extend_from_slice(words);
            return Ok(true);
        }
        let res = if self.macro_params.is_empty() {
            self.finish_macro_dispatch_with_params(last_pos, channel, macro_method, words, bus, out)
        } else {
            self.macro_params.extend_from_slice(words);
            self.finish_macro_dispatch(last_pos, channel, macro_method, bus, out)
        };
        res?;
        Ok(true)
    }

    /// Processes a single forwarded [`EngineMethodDispatch`] for class `0xB197` or `0xC797`,
    /// supplying an optional [`GpuMemoryReader`] for Ampere MME64 FIFO DMA reads (`op 7`).
    pub fn call_method_with_bus(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        dispatch: EngineMethodDispatch,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut Vec<Maxwell3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        if !dispatch.class.is_3d() {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "dispatch class is not Maxwell3d",
            ));
        }
        self.ampere_mode = dispatch.class == MaxwellEngineClass::Ampere3d;
        if dispatch.method >= maxwell3d_reg::MACRO_REGISTERS_START {
            return self.process_macro_dispatch(pos, channel, dispatch, bus, out);
        }
        if self.pending_macro.is_some() {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "non-macro method arrived while macro call was pending",
            ));
        }

        self.apply_non_macro_method(pos, channel, dispatch.method, dispatch.argument, bus, out)
    }

    fn apply_non_macro_method<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        method: u16,
        argument: u32,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        if !is_special_3d_method(method) {
            let _ = self.regs.write(method, argument)?;
            if self.list_draw_front.busy()
                && (method == maxwell3d_reg::VERTEX_BUFFER_FIRST
                    || method == maxwell3d_reg::VERTEX_BUFFER_COUNT)
            {
                self.prune_list_draw_front(out);
            }
            return Ok(());
        }
        let mut bus = bus;
        let next_shadow_control = next_shadow_control(method, argument)?;
        if method == maxwell3d_reg::RENDER_ENABLE_MODE {
            self.settle_before_mode(argument, bus.as_deref_mut())?;
        }
        let resolved = self.regs.write(method, argument)?;
        if let Some(ctrl) = next_shadow_control {
            self.regs.set_shadow_control(ctrl);
            self.regs
                .write_shadow_direct(MAXWELL_3D_SHADOW_RAM_CONTROL, argument);
        }
        if method == maxwell3d_reg::RENDER_ENABLE_MODE {
            return self.latch_render_condition(resolved, bus, out);
        }
        self.apply_side_effects_and_triggers(pos, channel, method, resolved, out, None, None)
    }

    /// Whether draws and clears are executed now. The ones that are not still move the registers
    /// and the instance counter, they only paint nothing.
    fn painting(&self) -> Painting {
        let known = match self.regs.read(maxwell3d_reg::RENDER_ENABLE_OVERRIDE) {
            1 => true,
            2 => false,
            _ => match self.regs.read(maxwell3d_reg::RENDER_ENABLE_MODE) {
                0 => false,
                1 => true,
                _ => match self.render_condition {
                    RenderCondition::Known(paints) => paints,
                    RenderCondition::OnBack => return Painting::OnCondition,
                },
            },
        };
        if known {
            Painting::Done
        } else {
            Painting::Skipped
        }
    }

    /// Whether draws and clears are sent to the renderer.
    fn rendering_enabled(&self) -> bool {
        self.painting() != Painting::Skipped
    }

    /// Puts what a macro would have written to `RENDER_ENABLE_MODE` in the place of the modes that
    /// stand in for it, before somebody reads one. Returns what it was, if there were any.
    fn settle_render_mode(
        &mut self,
        bus: Option<&mut (dyn GpuMemoryReader + '_)>,
    ) -> Result<Option<bool>, MaxwellFrontError> {
        if !self.render_mode_stand_ins.any() {
            return Ok(None);
        }
        let paints = bus.and_then(|bus| bus.render_condition().ok()).ok_or(
            MaxwellFrontError::InvalidEngineConfig("render enable mode is not known"),
        )?;
        self.replace_stand_ins(paints);
        Ok(Some(paints))
    }

    /// Replaces every value that stands in for one that only the back knows, for a save state.
    pub(crate) fn settle(
        &mut self,
        bus: &mut dyn GpuMemoryReader,
        out: &mut Vec<Front3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        let _ = self.settle_render_mode(Some(&mut *bus))?;
        let mut params = std::mem::take(&mut self.macro_params);
        let settled = self.settle_list_draw_regs(Some(bus), &mut params, out);
        self.macro_params = params;
        settled
    }

    fn replace_stand_ins(&mut self, paints: bool) {
        let places = std::mem::replace(&mut self.render_mode_stand_ins, StandIns::NONE);
        let (mode, value) = (maxwell3d_reg::RENDER_ENABLE_MODE, u32::from(paints));
        if places.register {
            let _ = self.regs.write_direct(mode, value);
        }
        if places.shadow {
            self.regs.write_shadow_direct(mode, value);
        }
    }

    /// Settles the render mode if a write of `argument` to it reads the shadow, or if it sends
    /// another condition while the shadow still stands in for the last one.
    fn settle_before_mode(
        &mut self,
        argument: u32,
        bus: Option<&mut (dyn GpuMemoryReader + '_)>,
    ) -> Result<Option<bool>, MaxwellFrontError> {
        let settles = self.render_mode_stand_ins.shadow
            && match self.regs.shadow_control() {
                ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => false,
                ShadowRamControl::Passthrough => RenderTest::of_mode(argument).is_some(),
                ShadowRamControl::Replay => true,
            };
        if settles {
            self.settle_render_mode(bus)
        } else {
            Ok(None)
        }
    }

    /// The render mode was written, and what was written stands in for a value or not.
    fn render_mode_written(&mut self, stands_in: bool) {
        self.render_mode_stand_ins = StandIns {
            register: stands_in,
            shadow: if self.regs.tracks_writes() {
                stands_in
            } else {
                self.render_mode_stand_ins.shadow
            },
        };
    }

    /// Runs a macro of the program and puts the methods that it sends in `emitted`.
    ///
    /// Most macros that read registers read other ones than the render mode, and to know that one
    /// takes a wait for all that was sent. So only a macro that comes to read it is held up, and
    /// starts again.
    fn run_turing_macro<O: Op3dOut>(
        &mut self,
        program: &TuringMmeProgramSnapshot,
        macro_index: usize,
        params: &[u32],
        mut bus: Option<&mut (dyn GpuMemoryReader + '_)>,
        emitted: &mut Vec<MmeEmittedMethod>,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        loop {
            let u0 =
                (self.render_mode_stand_ins.any()).then_some(maxwell3d_reg::RENDER_ENABLE_MODE);
            let (u1, u2) = if self.list_draw_front.busy() {
                let first_m = maxwell3d_reg::VERTEX_BUFFER_FIRST;
                let count_m = maxwell3d_reg::VERTEX_BUFFER_COUNT;
                let is_replay = self.regs.shadow_control() == ShadowRamControl::Replay;
                (
                    (self.list_draw_front.holds(first_m, self.regs.read(first_m))
                        || (is_replay
                            && self
                                .list_draw_front
                                .holds_shadow(first_m, self.regs.read_shadow(first_m))))
                    .then_some(first_m),
                    (self.list_draw_front.holds(count_m, self.regs.read(count_m))
                        || (is_replay
                            && self
                                .list_draw_front
                                .holds_shadow(count_m, self.regs.read_shadow(count_m))))
                    .then_some(count_m),
                )
            } else {
                (None, None)
            };
            let mut view =
                FastMaxwell3dProvisionalView::new(&self.regs, &mut self.provisional_scratch)
                    .without_many([u0, u1, u2]);
            let bus = &mut bus;
            let run = (self.turing_mme).execute_snapshot(
                program,
                macro_index,
                params,
                &mut view,
                bus.as_deref_mut(),
                emitted,
            );
            match run {
                Err(TuringMmeError::ValueNotKnown { method }) => {
                    if method == maxwell3d_reg::RENDER_ENABLE_MODE {
                        self.settle_render_mode(bus.as_deref_mut())?;
                    } else {
                        self.settle_list_draw_regs(bus.as_deref_mut(), &mut [], out)?;
                    }
                }
                run => return Ok(run.map(|_| ())?),
            }
        }
    }

    /// Evaluates the condition of a `RENDER_ENABLE_MODE` write, or sends it to who can. The hardware
    /// reads the reports when the mode is written, not at each draw.
    fn latch_render_condition<O: Op3dOut>(
        &mut self,
        mode: u32,
        bus: Option<&mut (dyn GpuMemoryReader + '_)>,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        self.render_mode_written(false);
        let Some(test) = RenderTest::of_mode(mode) else {
            return match mode {
                0 | 1 => Ok(()),
                raw => Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "render_enable_mode",
                        raw,
                    },
                )),
            };
        };
        let address = combine_gpu_va_40(
            self.regs.read(maxwell3d_reg::RENDER_ENABLE_ADDRESS_HIGH),
            self.regs.read(maxwell3d_reg::RENDER_ENABLE_ADDRESS_LOW),
            "maxwell3d_render_enable",
        )?;
        if O::IS_FAST_FRONT && bus.as_ref().is_some_and(|b| b.defers_render_conditions()) {
            out.push_render_condition(address, test);
            self.render_condition = RenderCondition::OnBack;
            return Ok(());
        }
        let mut reports = [0_u8; RENDER_REPORT_BYTES];
        let read = match (bus, reports.get_mut(..test.byte_len())) {
            (Some(bus), Some(dst)) => bus.read_gpu(address, dst).is_ok(),
            _ => false,
        };
        if !read {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "render enable condition is not readable",
            ));
        }
        self.render_condition = RenderCondition::Known(test.paints(&reports));
        Ok(())
    }

    fn process_macro_dispatch<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        dispatch: EngineMethodDispatch,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        let macro_method = match self.pending_macro {
            None => {
                if (dispatch.method & 1) != 0 {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "macro dispatch must start on even method",
                    ));
                }
                self.pending_macro = Some(dispatch.method);
                dispatch.method
            }
            Some(active) => {
                if dispatch.method != active.wrapping_add(1) {
                    self.pending_macro = None;
                    self.macro_params.clear();
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "unexpected macro argument method",
                    ));
                }
                active
            }
        };

        if self.macro_params.len() >= MAX_MACRO_PARAMS {
            self.pending_macro = None;
            self.macro_params.clear();
            return Err(MaxwellFrontError::LimitExceeded {
                field: "max_macro_params",
                actual: MAX_MACRO_PARAMS.saturating_add(1),
                limit: MAX_MACRO_PARAMS,
            });
        }
        self.macro_params.push(dispatch.argument);

        if !dispatch.is_last_call {
            return Ok(());
        }

        self.finish_macro_dispatch(pos, channel, macro_method, bus, out)
    }

    fn finish_macro_dispatch<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        macro_method: u16,
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        let mut params = std::mem::take(&mut self.macro_params);
        let res =
            self.finish_macro_dispatch_with_params(pos, channel, macro_method, &params, bus, out);
        params.clear();
        self.macro_params = params;
        res
    }

    #[expect(
        clippy::too_many_lines,
        reason = "single sequence from the macro result to its committed state"
    )]
    fn finish_macro_dispatch_with_params<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        macro_method: u16,
        params: &[u32],
        bus: Option<&mut dyn GpuMemoryReader>,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        self.pending_macro = None;
        let offset = usize::from(macro_method.wrapping_sub(maxwell3d_reg::MACRO_REGISTERS_START));
        let macro_index = offset.wrapping_shr(1) % MME_MACRO_COUNT;

        let mut bus = bus;
        // Ultra-fast direct Ampere HLE macro path: when no indirect list-draw state is pending
        // and shadow RAM is not replaying, skip taking/clearing/restoring scratch Vecs completely.
        if self.ampere_mode {
            let cur_ver = self.turing_version.load(Ordering::Acquire);
            let cache_stale = !matches!(
                self.turing_snapshot_cache,
                Some((cached_ver, _)) if cached_ver == cur_ver
            );
            if cache_stale {
                let mut ctx = self.turing_shared.lock().map_err(|_| {
                    MaxwellFrontError::InvalidEngineConfig(
                        "Turing MME64 shared context lock poisoned",
                    )
                })?;
                let (ver, s) = ctx.graphics_snapshot();
                drop(ctx);
                self.turing_snapshot_cache = Some((ver, s));
            }
            if !self.list_draw_front.pending()
                && self.regs.shadow_control() != ShadowRamControl::Replay
                && let Some((_, ref snap)) = self.turing_snapshot_cache
            {
                let hle_id = snap.macro_hle(macro_index);
                if hle_id != NativeMacroHleId::None
                    && self.try_run_direct_turing_hle(
                        hle_id,
                        pos,
                        channel,
                        params,
                        bus.as_deref_mut(),
                        out,
                    )
                {
                    if self.list_draw_front.busy() {
                        self.prune_list_draw_front(out);
                    }
                    return Ok(());
                }
            }
        }

        let mut concrete_params: Option<Vec<u32>> = None;
        let mut carried_emitted = false;
        let mut saved_draw_holders: Option<(
            Arc<ListSlotTable>,
            super::list_indirect::DrawListHoldersSnapshot,
        )> = None;
        let mut carried_releases = std::mem::take(&mut self.macro_carried_releases_scratch);
        carried_releases.clear();
        let mut emitted = std::mem::take(&mut self.macro_emitted_scratch);
        emitted.clear();
        if self.ampere_mode {
            if self.list_draw_front.pending()
                && let Some(table) = self.list_slots.clone()
            {
                if let Some((slot, with_cb)) =
                    self.list_draw_front.take_pending_indexed(macro_method, params)
                {
                    let executed = self.try_emit_carried_indexed_draw(
                        pos,
                        channel,
                        slot,
                        with_cb,
                        params,
                        &table,
                        &mut carried_releases,
                        out,
                    )?;
                    for &rel_slot in &carried_releases {
                        out.push_release_list_slot(rel_slot);
                    }
                    if executed {
                        self.macro_emitted_scratch = emitted;
                        self.macro_carried_releases_scratch = carried_releases;
                        return Ok(());
                    }
                    // Preconditions changed unexpectedly: concretize `slot` and run normal HLE.
                    let mut raw_words = [0_u32; SLOT_WORDS as usize];
                    let Some(bus_ref) = bus.as_deref_mut() else {
                        self.macro_emitted_scratch = emitted;
                        self.macro_carried_releases_scratch = carried_releases;
                        return Err(MaxwellFrontError::InvalidEngineConfig(
                            "missing bus for SL-5 indirect indexed draw concretization",
                        ));
                    };
                    bus_ref.read_list_slots(&[slot], &mut raw_words).map_err(|_| {
                        MaxwellFrontError::InvalidEngineConfig(
                            "SL-5 indirect indexed draw readback failed",
                        )
                    })?;
                    table.readbacks_front.fetch_add(1, Ordering::Relaxed);
                    if table.front_drop(slot) {
                        out.push_release_list_slot(u16::try_from(slot).unwrap_or(0));
                    }
                    let mut patched = params.to_vec();
                    for (dst, &src) in patched
                        .iter_mut()
                        .skip(1)
                        .zip(raw_words.iter().take(INDEXED_DRAW_CALL_WORDS as usize))
                    {
                        *dst = src;
                    }
                    concrete_params = Some(patched);
                } else {
                let pre_snap = self.list_draw_front.snapshot_holders(&table);
                let run_res = if let Some((_, ref snap)) = self.turing_snapshot_cache {
                    let regs = &self.regs;
                    self.list_emits_scratch.clear();
                    self.list_releases_scratch.clear();
                    self.list_draw_front.run_prepared(
                        snap,
                        macro_index,
                        params,
                        self.turing_mme.data_ram(),
                        |m| regs.read(m),
                        regs.shadow_control(),
                        &table,
                        &mut self.list_emits_scratch,
                        &mut self.list_releases_scratch,
                    )
                } else {
                    Err(self.list_draw_front.collect_concretize_slots())
                };
                if run_res.is_ok() {
                    for &tw in &self.list_emits_scratch {
                        emitted.push(MmeEmittedMethod {
                            method: tw.address,
                            arg: tw.value,
                        });
                    }
                    self.list_emits_scratch.clear();
                    carried_releases.append(&mut self.list_releases_scratch);
                    saved_draw_holders = Some((table, pre_snap));
                    carried_emitted = true;
                } else {
                    self.list_releases_scratch.clear();
                    self.list_draw_front.discard_snapshot(
                        pre_snap,
                        &table,
                        &mut self.list_releases_scratch,
                    );
                    for &slot in &self.list_releases_scratch {
                        out.push_release_list_slot(slot);
                    }
                    self.list_releases_scratch.clear();
                    let mut patched_params = params.to_vec();
                    if let Err(err) =
                        self.settle_list_draw_regs(bus.as_deref_mut(), &mut patched_params, out)
                    {
                        self.macro_emitted_scratch = emitted;
                        self.macro_carried_releases_scratch = carried_releases;
                        return Err(err);
                    }
                    concrete_params = Some(patched_params);
                }
                }
            }
            let effective_params = concrete_params.as_deref().unwrap_or(params);
            if !carried_emitted && let Some((_, ref snap)) = self.turing_snapshot_cache {
                let hle_id = snap.macro_hle(macro_index);
                if hle_id != NativeMacroHleId::None
                    && self.regs.shadow_control() != ShadowRamControl::Replay
                    && self.try_run_direct_turing_hle(
                        hle_id,
                        pos,
                        channel,
                        effective_params,
                        bus.as_deref_mut(),
                        out,
                    )
                {
                    if self.list_draw_front.busy() {
                        self.prune_list_draw_front(out);
                    }
                    self.macro_emitted_scratch = emitted;
                    self.macro_carried_releases_scratch = carried_releases;
                    return Ok(());
                }
            }
        }

        // Such a program tells only by running that it reads the mode, and may not be run again.
        if !self.ampere_mode
            && let Err(err) = self.settle_render_mode(bus.as_deref_mut())
        {
            self.macro_emitted_scratch = emitted;
            self.macro_carried_releases_scratch = carried_releases;
            return Err(err);
        }

        let effective_params = concrete_params.as_deref().unwrap_or(params);
        let exec_res = if carried_emitted {
            Ok(())
        } else if self.ampere_mode {
            let cache = self.turing_snapshot_cache.take();
            let result = match &cache {
                Some((_, snap)) => self.run_turing_macro(
                    snap,
                    macro_index,
                    effective_params,
                    bus.as_deref_mut(),
                    &mut emitted,
                    out,
                ),
                None => Err(MaxwellFrontError::InvalidEngineConfig(
                    "Turing MME64 snapshot missing",
                )),
            };
            self.turing_snapshot_cache = cache;
            result
        } else {
            self.mme
                .execute_macro_for_engine(
                    macro_index,
                    effective_params,
                    &self.regs,
                    &mut self.provisional_scratch,
                    &mut emitted,
                )
                .map_err(MaxwellFrontError::from)
        };
        if let Err(err) = exec_res {
            self.macro_emitted_scratch = emitted;
            self.macro_carried_releases_scratch = carried_releases;
            return Err(err);
        }

        if emitted.is_empty() {
            if let Some((table, snap)) = saved_draw_holders.take() {
                self.list_draw_front
                    .discard_snapshot(snap, &table, &mut carried_releases);
            }
            for slot in carried_releases.drain(..) {
                out.push_release_list_slot(slot);
            }
            self.macro_emitted_scratch = emitted;
            self.macro_carried_releases_scratch = carried_releases;
            return Ok(());
        }

        // Fast path: when every emitted method is an in-bounds pure register write (no side
        // effects or triggers), `regs.write` is infallible so zero undo logging is needed.
        let all_infallible_plain_regs = emitted.iter().all(|item| {
            usize::from(item.method) < MAXWELL_3D_REG_COUNT && !is_special_3d_method(item.method)
        });
        if all_infallible_plain_regs {
            for item in &emitted {
                let _ = self.regs.write(item.method, item.arg);
            }
            if !carried_emitted && self.list_draw_front.busy() {
                self.prune_list_draw_front(out);
            }
            if let Some((table, snap)) = saved_draw_holders.take() {
                self.list_draw_front
                    .discard_snapshot(snap, &table, &mut carried_releases);
            }
            for slot in carried_releases.drain(..) {
                out.push_release_list_slot(slot);
            }
            self.macro_emitted_scratch = emitted;
            self.macro_carried_releases_scratch = carried_releases;
            return Ok(());
        }

        let mut reg_undo = std::mem::take(&mut self.macro_reg_undo_scratch);
        reg_undo.clear();
        let mut cb_undo = std::mem::take(&mut self.macro_cb_undo_scratch);
        cb_undo.clear();
        let mut rt_undo = std::mem::take(&mut self.macro_rt_undo_scratch);
        rt_undo.clear();
        let prev_shadow_ctrl = self.regs.shadow_control();
        let prev_gen = self.regs.generation();
        let prev_draw_gen = self.regs.draw_state_gen();
        let draw_indexed_snapshot = self.draw_indexed;
        let draw_instance_offset_snapshot = self.draw_instance_offset;
        let render_condition_snapshot = (self.render_condition, self.render_mode_stand_ins);
        let mut settled = None;
        let (prev_rt_sel, prev_rt_off) = self.native_root_tables.selected_offset();
        let mut mme_snapshot: Option<Box<MaxwellMmeState>> = None;
        let mut upload_snapshot: Option<Box<MaxwellI2mState>> = None;
        let start_out = out.len();
        let mut emit_idx = 0usize;
        while let Some(&item) = emitted.get(emit_idx) {
            emit_idx = emit_idx.saturating_add(1);
            let m = item.method;
            if usize::from(m) >= MAXWELL_3D_REG_COUNT {
                continue;
            }
            if !is_special_3d_method(m) {
                if let Ok(Some(entry)) = self.regs.save_undo_and_write_if_changed(m, item.arg) {
                    reg_undo.push(entry);
                }
                continue;
            }
            match m {
                maxwell3d_reg::FALCON_FIRMWARE_CALL4 => {
                    if let Some(entry) = self.regs.save_undo(maxwell3d_reg::SHADOW_SCRATCH_BASE) {
                        reg_undo.push(entry);
                    }
                }
                maxwell3d_reg::CONST_BUFFER_DATA_FIRST..=maxwell3d_reg::CONST_BUFFER_DATA_LAST => {
                    if let Some(entry) = self.regs.save_undo(maxwell3d_reg::CONST_BUFFER_OFFSET) {
                        reg_undo.push(entry);
                    }
                }
                LOAD_MME_INSTRUCTION_RAM_POINTER
                | LOAD_MME_INSTRUCTION_RAM
                | LOAD_MME_START_ADDRESS_RAM_POINTER
                | LOAD_MME_START_ADDRESS_RAM => {
                    if !self.ampere_mode && mme_snapshot.is_none() {
                        mme_snapshot = Some(Box::new(self.mme.clone()));
                    }
                    if let Some(entry) = self.regs.save_undo(LOAD_MME_INSTRUCTION_RAM_POINTER) {
                        reg_undo.push(entry);
                    }
                    if let Some(entry) = self.regs.save_undo(LOAD_MME_START_ADDRESS_RAM_POINTER) {
                        reg_undo.push(entry);
                    }
                }
                i2m_reg::LINE_LENGTH_IN..=i2m_reg::LOAD_INLINE_DATA
                    if upload_snapshot.is_none() =>
                {
                    upload_snapshot = Some(Box::new(self.upload.clone()));
                }
                _ => {}
            }
            let prev_out_len = out.len();
            let step_res = (|| -> Result<(), MaxwellFrontError> {
                let next_shadow_control = next_shadow_control(m, item.arg)?;
                if m == maxwell3d_reg::RENDER_ENABLE_MODE {
                    settled = self
                        .settle_before_mode(item.arg, bus.as_deref_mut())?
                        .or(settled);
                }
                let (entry, resolved) = self.regs.save_undo_and_write_resolved(m, item.arg)?;
                reg_undo.push(entry);
                if let Some(ctrl) = next_shadow_control {
                    self.regs.set_shadow_control(ctrl);
                    self.regs
                        .write_shadow_direct(MAXWELL_3D_SHADOW_RAM_CONTROL, item.arg);
                }
                if m == maxwell3d_reg::RENDER_ENABLE_MODE {
                    return self.latch_render_condition(resolved, bus.as_deref_mut(), out);
                }
                self.apply_side_effects_and_triggers(
                    pos,
                    channel,
                    m,
                    resolved,
                    out,
                    Some(&mut cb_undo),
                    Some(&mut rt_undo),
                )
            })();
            if let Err(err) = step_res {
                self.regs.restore_undo_with_draw_gen(
                    &reg_undo,
                    prev_shadow_ctrl,
                    prev_gen,
                    prev_draw_gen,
                );
                self.cached_draw_state = None;
                self.last_front_draw = None;
                self.draw_indexed = draw_indexed_snapshot;
                self.draw_instance_offset = draw_instance_offset_snapshot;
                (self.render_condition, self.render_mode_stand_ins) = render_condition_snapshot;
                if let Some(paints) = settled {
                    self.replace_stand_ins(paints);
                }
                if let Some(mme) = mme_snapshot {
                    self.mme = *mme;
                }
                if let Some(upload) = upload_snapshot {
                    self.upload = *upload;
                }
                if !cb_undo.is_empty() {
                    self.const_buffers_gen = self.const_buffers_gen.wrapping_add(1);
                }
                for &(stage, slot, prev_cb) in cb_undo.iter().rev() {
                    if let Some(stage_slots) = self.const_buffers.get_mut(stage)
                        && let Some(entry) = stage_slots.get_mut(slot)
                    {
                        *entry = prev_cb;
                        self.mark_const_buffer_dirty(stage, slot);
                    }
                }
                if !rt_undo.is_empty()
                    || self.native_root_tables.selected_offset() != (prev_rt_sel, prev_rt_off)
                {
                    self.native_root_tables
                        .restore_undo(prev_rt_sel, prev_rt_off, &rt_undo);
                    // Invalidate pooled root-table copies so `sync_from` never trusts a rolled-back generation.
                    self.root_tables_pool = None;
                    for s in &mut self.draw_state_pool {
                        s.native_root_tables = None;
                    }
                    for b in &mut self.draw_base_pool {
                        b.state.native_root_tables = None;
                    }
                }
                out.truncate(start_out);
                if let Some((table, snap)) = saved_draw_holders.take() {
                    self.list_draw_front
                        .restore_snapshot(snap, &table, &mut carried_releases);
                    for slot in carried_releases.drain(..) {
                        out.push_release_list_slot(slot);
                    }
                } else if self.list_draw_front.busy() {
                    self.prune_list_draw_front(out);
                }
                self.macro_emitted_scratch = emitted;
                self.macro_carried_releases_scratch = carried_releases;
                self.macro_reg_undo_scratch = reg_undo;
                self.macro_cb_undo_scratch = cb_undo;
                self.macro_rt_undo_scratch = rt_undo;
                return Err(err);
            }
            if out.len() > prev_out_len
                && let Some(tail) = emitted.get(emit_idx..)
                && !tail.is_empty()
            {
                let consumed = self.coalesce_instanced_macro_draws(m, tail, out);
                emit_idx = emit_idx.saturating_add(consumed);
            }
        }
        self.macro_emitted_scratch = emitted;
        self.macro_reg_undo_scratch = reg_undo;
        self.macro_cb_undo_scratch = cb_undo;
        self.macro_rt_undo_scratch = rt_undo;
        if !carried_emitted && self.list_draw_front.busy() {
            self.prune_list_draw_front(out);
        }
        if let Some((table, snap)) = saved_draw_holders.take() {
            self.list_draw_front
                .discard_snapshot(snap, &table, &mut carried_releases);
        }
        for slot in carried_releases.drain(..) {
            out.push_release_list_slot(slot);
        }
        self.macro_carried_releases_scratch = carried_releases;
        Ok(())
    }

    /// Executes the hottest bytecode-verified NVN2 Turing MME64 HLE macros directly against the
    /// engine state when shadow RAM is not in `Replay` mode, bypassing `FastMaxwell3dProvisionalView`,
    /// intermediate `MmeEmittedMethod` buffering, and undo logging.
    ///
    /// Returns `false` without mutating any state if any precondition fails so the caller falls
    /// back to the general HLE / interpreter path with identical error semantics.
    #[expect(
        clippy::too_many_lines,
        reason = "direct zero-undo fast paths for hottest bytecode-matched NVN2 MME64 HLE macros"
    )]
    #[expect(
        clippy::too_many_arguments,
        reason = "emits one carried SL-5 indirect indexed draw directly from placeholder parameters"
    )]
    fn try_emit_carried_indexed_draw<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        slot: u32,
        with_cb: bool,
        params: &[u32],
        table: &ListSlotTable,
        releases: &mut Vec<u16>,
        out: &mut O,
    ) -> Result<bool, MaxwellFrontError> {
        let Some(&p0) = params.first() else {
            return Ok(false);
        };
        if (p0.wrapping_shr(26) & 3) != 0 || !self.rendering_enabled() {
            return Ok(false);
        }
        let ib_hi = self.regs.read(0x05F2);
        if ib_hi >= 0x100 {
            return Ok(false);
        }
        let ib_lo = self.regs.read(0x05F3);
        let index_format_bytes: u8 = match self.regs.read(0x05F6) {
            1 => 2,
            2 => 4,
            _ => return Ok(false),
        };
        let topology = if self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL) == 1 {
            match self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE) {
                0x0 => p0 & 0xFFFF,
                0x1 => 0x0,
                0x2 => 0x1,
                v @ (0x3..=0x5 | 0xA..=0xE) => v,
                _ => return Ok(false),
            }
        } else {
            p0 & 0xFFFF
        };
        if matches!(topology, 2 | 7 | 8) {
            return Ok(false);
        }
        let start_va = GpuVAddr::new(u64::from(ib_hi).wrapping_shl(32) | u64::from(ib_lo));
        let size_base = maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE;
        let native_size = u64::from(self.regs.read(size_base) & 0xFF)
            .wrapping_shl(32)
            .wrapping_add(u64::from(self.regs.read(size_base.wrapping_add(1))));
        if native_size == 0 {
            return Ok(false);
        }
        let max_len = super::MAX_GPU_VA_40_EXCLUSIVE.wrapping_sub(start_va.get());
        let ib_len = native_size.min(max_len);
        let Ok(index_buffer) =
            make_gpu_range("maxwell3d_index_buffer", start_va, ByteLen::new(ib_len))
        else {
            return Ok(false);
        };
        let ph_count = placeholder(slot, 0);
        let ph_instances = placeholder(slot, 1);
        let ph_first = placeholder(slot, 2);
        let ph_base_vertex = placeholder(slot, 3);
        let ph_base_instance = placeholder(slot, 4);
        let prev_base_vertex = self.regs.read(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX);
        let prev_base_instance = self.regs.read(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX);
        let prev_inst_off = self.draw_instance_offset;
        let _ = self
            .regs
            .write(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX, ph_base_vertex);
        let _ = self
            .regs
            .write(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, ph_base_instance);
        self.draw_instance_offset = 0;
        let Ok(draw_op) = O::capture_draw_indexed(
            self,
            pos,
            channel,
            ph_first,
            ph_count,
            index_format_bytes,
            index_buffer,
            topology,
            ph_instances,
        ) else {
            let _ = self
                .regs
                .write(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX, prev_base_vertex);
            let _ = self
                .regs
                .write(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, prev_base_instance);
            self.draw_instance_offset = prev_inst_off;
            return Ok(false);
        };
        let _ = self.regs.write(0x05F7, ph_first);
        let _ = self.regs.write(0x0586, p0);
        let _ = self.regs.write(0x05F8, ph_count);
        let _ = self.regs.write(0x0585, 0);
        let _ = self.regs.write(0x0446, 0);
        let _ = self.regs.write(0x050D, 0);
        let _ = self.regs.write(0x050E, 0);
        self.draw_indexed = false;
        self.draw_instance_offset = 0;
        out.push_captured_draw(draw_op);
        if with_cb {
            // `InstancedIndexedDrawCb` restores `CB[0x0640..0x0648]` to `[0, 0]` after the draw.
            let _ = self.regs.write(0x08E3, 0x0640);
            let _ = self.regs.write(0x08E4, 0);
            let _ = self.emit_const_buffer_update(pos, channel, 0, out);
            let _ = self.regs.write(0x08E5, 0);
            let _ = self.emit_const_buffer_update(pos, channel, 0, out);
        }
        let shadow_ctrl = self.regs.shadow_control();
        self.list_draw_front
            .finish_indexed_draw(slot, shadow_ctrl, table, releases);
        self.turing_mme.record_hle_execution(10, 0);
        Ok(true)
    }

    fn try_run_direct_turing_hle<O: Op3dOut>(
        &mut self,
        id: NativeMacroHleId,
        pos: WritePos,
        channel: ChannelHandle,
        params: &[u32],
        bus: Option<&mut (dyn GpuMemoryReader + '_)>,
        out: &mut O,
    ) -> bool {
        const FIRST_MACRO_METHOD: u64 = 0x0E00;
        const MAX_HLE_INSTANCES: u32 = 0x1_0000;
        #[inline]
        fn methods_fit(first: u32, writes: u64, stride: u32) -> bool {
            if writes == 0 {
                return true;
            }
            let Some(span) = writes.saturating_sub(1).checked_mul(u64::from(stride)) else {
                return false;
            };
            u64::from(first)
                .checked_add(span)
                .is_some_and(|last| last < FIRST_MACRO_METHOD)
        }
        let max_emitted = self.turing_mme.limits().max_emitted_methods;
        match id {
            NativeMacroHleId::BindConstBuffer => {
                let (Some(&p0), Some(&p1), Some(&p2), Some(&p3)) =
                    (params.first(), params.get(1), params.get(2), params.get(3))
                else {
                    return false;
                };
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let mut stage = p0;
                let mut cache_write: Option<(usize, u32, u32)> = None;
                if p0.cast_signed() >= 8 {
                    let Some(index_u32) = 0x520_u32.checked_add(p0) else {
                        return false;
                    };
                    let Some(&loaded_stage) = dram.get(index_u32 as usize) else {
                        return false;
                    };
                    stage = loaded_stage;
                    let cache = (0x480_u32
                        | ((p0 & 3).wrapping_shl(5))
                        | ((p1 & 15).wrapping_shl(1))) as usize;
                    if cache.saturating_add(1) >= TURING_MME_DRAM_WORDS {
                        return false;
                    }
                    cache_write = Some((cache, p2, p3));
                }
                let will_emit = stage.cast_signed() < 15;
                if will_emit {
                    if max_emitted < 4 {
                        return false;
                    }
                    let stage_idx = (stage & 7) as usize;
                    let slot = (p1.wrapping_add(3) & 0x1F) as usize;
                    if stage_idx >= NUM_BIND_GROUP_STAGES || slot >= MAX_CONST_BUFFER_SLOTS {
                        return false;
                    }
                    if let Some((cache, v0, v1)) = cache_write
                        && let Some(slice) = dram.get_mut(cache..cache.saturating_add(2))
                    {
                        slice.copy_from_slice(&[v0, v1]);
                    }
                    let size = p3.wrapping_shr(12) & 0x000F_FFFF;
                    let addr_hi = p3 & 0xFF;
                    let addr_lo = p2;
                    let Ok(bind_method) = u16::try_from(0x0904_u32 | ((stage & 7).wrapping_shl(3)))
                    else {
                        return false;
                    };
                    let bind_val = 1_u32 | (p1.wrapping_add(3).wrapping_shl(4));
                    let _ = self.regs.write(0x08E0, size);
                    let _ = self.regs.write(0x08E1, addr_hi);
                    let _ = self.regs.write(0x08E2, addr_lo);
                    let _ = self.regs.write(bind_method, bind_val);
                    let next_binding = Some(Maxwell3dConstBufferBinding {
                        address: GpuVAddr::new(
                            u64::from(addr_hi).wrapping_shl(32) | u64::from(addr_lo),
                        ),
                        size,
                    });
                    if let Some(binding_slot) = self
                        .const_buffers
                        .get_mut(stage_idx)
                        .and_then(|s| s.get_mut(slot))
                        && *binding_slot != next_binding
                    {
                        *binding_slot = next_binding;
                        self.const_buffers_gen = self.const_buffers_gen.wrapping_add(1);
                        self.mark_const_buffer_dirty(stage_idx, slot);
                    }
                    self.turing_mme.record_hle_execution(4, 0);
                } else {
                    if let Some((cache, v0, v1)) = cache_write
                        && let Some(slice) = dram.get_mut(cache..cache.saturating_add(2))
                    {
                        slice.copy_from_slice(&[v0, v1]);
                    }
                    self.turing_mme.record_hle_execution(0, 0);
                }
                true
            }

            NativeMacroHleId::StageProgram => {
                let (Some(&p0), Some(&p1)) = (params.first(), params.get(1)) else {
                    return false;
                };
                let Some(base_u32) = p0.checked_mul(4).and_then(|o| 0x500_u32.checked_add(o))
                else {
                    return false;
                };
                let base = base_u32 as usize;
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&cached) = dram.get(base) else {
                    return false;
                };
                if p1 == cached {
                    self.turing_mme.record_hle_execution(0, 0);
                    return true;
                }
                let (Some(&p2), Some(&p3), Some(&p4)) =
                    (params.get(2), params.get(3), params.get(4))
                else {
                    return false;
                };
                if base.saturating_add(3) >= TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&enable_mask) = dram.get(0x52C) else {
                    return false;
                };
                let enabled = (enable_mask & (1_u32 << (p0 & 31))) != 0;
                if enabled {
                    let bg_stage = ((p4.wrapping_shr(28)) & 7) as usize;
                    if max_emitted < 9 || bg_stage >= NUM_BIND_GROUP_STAGES {
                        return false;
                    }
                    let stage_bits = ((p4.wrapping_shr(24)) & 7).wrapping_shl(4);
                    let (Ok(m_805), Ok(m_806), Ok(m_807), Ok(m_904), Ok(m_803), Ok(m_800)) = (
                        u16::try_from(0x0805_u32 | stage_bits),
                        u16::try_from(0x0806_u32 | stage_bits),
                        u16::try_from(0x0807_u32 | stage_bits),
                        u16::try_from(0x0904_u32 | (((p4.wrapping_shr(28)) & 7).wrapping_shl(3))),
                        u16::try_from(0x0803_u32 | stage_bits),
                        u16::try_from(0x0800_u32 | stage_bits),
                    ) else {
                        return false;
                    };
                    if let Some(slice) = dram.get_mut(base..base.saturating_add(4)) {
                        slice.copy_from_slice(&[p1, p2, p3, p4]);
                    }
                    let cb_hi = p3.wrapping_shr(24);
                    let cb_lo = (p3 & 0x00FF_FFFF).wrapping_shl(8);
                    let _ = self.regs.write(m_805, p2.wrapping_shr(24));
                    let _ = self.regs.write(m_806, (p2 & 0x00FF_FFFF).wrapping_shl(8));
                    let _ = self.regs.write(m_807, (p4.wrapping_shr(9)) & 0x7F);
                    let _ = self.regs.write(0x08E0, 0x1_0000);
                    let _ = self.regs.write(0x08E1, cb_hi);
                    let _ = self.regs.write(0x08E2, cb_lo);
                    let _ = self.regs.write(m_904, 0x11);
                    let _ = self.regs.write(m_803, p4 & 0x1FF);
                    let _ = self.regs.write(m_800, 1_u32 | stage_bits);
                    let next_binding = Some(Maxwell3dConstBufferBinding {
                        address: GpuVAddr::new(
                            u64::from(cb_hi).wrapping_shl(32) | u64::from(cb_lo),
                        ),
                        size: 0x1_0000,
                    });
                    if let Some(binding_slot) = self
                        .const_buffers
                        .get_mut(bg_stage)
                        .and_then(|s| s.get_mut(1))
                        && *binding_slot != next_binding
                    {
                        *binding_slot = next_binding;
                        self.const_buffers_gen = self.const_buffers_gen.wrapping_add(1);
                        self.mark_const_buffer_dirty(bg_stage, 1);
                    }
                    self.turing_mme.record_hle_execution(9, 0);
                } else {
                    if let Some(slice) = dram.get_mut(base..base.saturating_add(4)) {
                        slice.copy_from_slice(&[p1, p2, p3, p4]);
                    }
                    self.turing_mme.record_hle_execution(0, 0);
                }
                true
            }

            NativeMacroHleId::IndexedDraw => {
                if max_emitted < 7 {
                    return false;
                }
                let (Some(&p0), Some(&p1), Some(&p2), Some(&p3), Some(&p4)) = (
                    params.first(),
                    params.get(1),
                    params.get(2),
                    params.get(3),
                    params.get(4),
                ) else {
                    return false;
                };
                let inst_mode = p0.wrapping_shr(26) & 3;
                let next_inst_off = match inst_mode {
                    0 => 0,
                    1 => match self.draw_instance_offset.checked_add(1) {
                        Some(v) => v,
                        None => return false,
                    },
                    2 => self.draw_instance_offset,
                    _ => return false,
                };
                if p1 >= 0x100 {
                    return false;
                }
                let index_format_bytes: u8 = match p3 {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    _ => return false,
                };
                let topology = if self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL) == 1 {
                    match self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE) {
                        0x0 => p0 & 0xFFFF,
                        0x1 => 0x0,
                        0x2 => 0x1,
                        v @ (0x3..=0x5 | 0xA..=0xE) => v,
                        _ => return false,
                    }
                } else {
                    p0 & 0xFFFF
                };
                let start_va = GpuVAddr::new(u64::from(p1).wrapping_shl(32) | u64::from(p2));
                let size_base = maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE;
                let size_hi = self.regs.read(size_base) & 0xFF;
                let size_lo = self.regs.read(size_base.wrapping_add(1));
                let native_size = u64::from(size_hi)
                    .wrapping_shl(32)
                    .wrapping_add(u64::from(size_lo));
                let op_opt = if native_size == 0 || !self.rendering_enabled() {
                    None
                } else {
                    let max_len = super::MAX_GPU_VA_40_EXCLUSIVE.wrapping_sub(start_va.get());
                    let ib_len = native_size.min(max_len);
                    let Ok(index_buffer) =
                        make_gpu_range("maxwell3d_index_buffer", start_va, ByteLen::new(ib_len))
                    else {
                        return false;
                    };
                    let prev_inst_off = self.draw_instance_offset;
                    self.draw_instance_offset = next_inst_off;
                    let Ok(draw_op) = O::capture_draw_indexed(
                        self,
                        pos,
                        channel,
                        0,
                        p4,
                        index_format_bytes,
                        index_buffer,
                        topology,
                        1,
                    ) else {
                        self.draw_instance_offset = prev_inst_off;
                        return false;
                    };
                    Some(draw_op)
                };
                let _ = self.regs.write(0x0586, p0);
                let _ = self.regs.write(0x05F2, p1);
                let _ = self.regs.write(0x05F3, p2);
                let _ = self.regs.write(0x05F6, p3);
                let _ = self.regs.write(0x05F7, 0);
                let _ = self.regs.write(0x05F8, p4);
                let _ = self.regs.write(0x0585, 0);
                self.draw_indexed = false;
                self.draw_instance_offset = next_inst_off;
                if let Some(op) = op_opt {
                    out.push_captured_draw(op);
                }
                self.turing_mme.record_hle_execution(7, 0);
                true
            }

            NativeMacroHleId::SelectCachedConstBuffer => {
                if max_emitted < 3 {
                    return false;
                }
                let Some(&p0) = params.first() else {
                    return false;
                };
                let Some(idx_u32) = 0x53C_u32.checked_add(p0) else {
                    return false;
                };
                let dram = self.turing_mme.data_ram();
                let (Some(&address), Some(&size)) = (dram.get(idx_u32 as usize), dram.get(0x543))
                else {
                    return false;
                };
                let _ = self.regs.write(0x08E0, size);
                let _ = self.regs.write(0x08E1, address.wrapping_shr(24));
                let _ = self
                    .regs
                    .write(0x08E2, (address & 0x00FF_FFFF).wrapping_shl(8));
                self.turing_mme.record_hle_execution(3, 0);
                true
            }

            NativeMacroHleId::SelectConstBufferOffset => {
                if max_emitted < 4 {
                    return false;
                }
                let Some(&p0) = params.first() else {
                    return false;
                };
                let Some(&address) = self.turing_mme.data_ram().get(0x537) else {
                    return false;
                };
                let _ = self.regs.write(0x08E0, 0x0900);
                let _ = self.regs.write(0x08E1, address.wrapping_shr(24));
                let _ = self
                    .regs
                    .write(0x08E2, (address & 0x00FF_FFFF).wrapping_shl(8));
                let _ = self.regs.write(0x08E3, p0.wrapping_shl(2));
                self.turing_mme.record_hle_execution(4, 0);
                true
            }

            NativeMacroHleId::StateCache3 => {
                let (Some(&p0), Some(&p1), Some(&p2)) =
                    (params.first(), params.get(1), params.get(2))
                else {
                    return false;
                };
                let dram = self.turing_mme.data_ram_mut();
                let Some(slice) = dram.get_mut(0x548..0x54B) else {
                    return false;
                };
                let [d0, d1, d2] = match slice {
                    [a, b, c] => [*a, *b, *c],
                    _ => return false,
                };
                if ((d0 ^ p0) | (d1 ^ p1) | (d2 ^ p2)) != 0 {
                    if max_emitted < 1 {
                        return false;
                    }
                    slice.copy_from_slice(&[p0, p1, p2]);
                    let _ = self.regs.write(0x04B2, 0x19);
                    self.turing_mme.record_hle_execution(1, 0);
                } else {
                    self.turing_mme.record_hle_execution(0, 0);
                }
                true
            }

            NativeMacroHleId::RenderEnableMode => {
                if max_emitted < 1 {
                    return false;
                }
                // Modes with a condition go through the general path, which reads it.
                let Some(&p0 @ 0..=1) = params.first() else {
                    return false;
                };
                let _ = self.regs.write(maxwell3d_reg::RENDER_ENABLE_MODE, p0);
                self.render_mode_written(false);
                self.turing_mme.record_hle_execution(1, 0);
                true
            }

            NativeMacroHleId::DataRamWrite => {
                let (Some(&p0), Some(&p1)) = (params.first(), params.get(1)) else {
                    return false;
                };
                let Some(slot) = self.turing_mme.data_ram_mut().get_mut(p0 as usize) else {
                    return false;
                };
                *slot = p1;
                self.turing_mme.record_hle_execution(0, 0);
                true
            }

            NativeMacroHleId::NoOp1 => {
                if params.is_empty() {
                    return false;
                }
                self.turing_mme.record_hle_execution(0, 0);
                true
            }

            NativeMacroHleId::TriggerFlag => {
                let Some(&p0) = params.first() else {
                    return false;
                };
                let Some(slot) = self.turing_mme.data_ram_mut().get_mut(0x54B) else {
                    return false;
                };
                let any = *slot | p0;
                if any != 0 && max_emitted < 1 {
                    return false;
                }
                *slot = p0;
                if any != 0 {
                    let _ = self.regs.write(0x047D, 0);
                    self.turing_mme.record_hle_execution(1, 0);
                } else {
                    self.turing_mme.record_hle_execution(0, 0);
                }
                true
            }

            NativeMacroHleId::BlendMaskBits => {
                if max_emitted < 9 {
                    return false;
                }
                let Some(&p0) = params.first() else {
                    return false;
                };
                let _ = self.regs.write(0x0671, 0);
                for i in 0..8_u16 {
                    let shift = u32::from(i).saturating_add(8);
                    let _ = self
                        .regs
                        .write(0x04D8_u16.saturating_add(i), p0.wrapping_shr(shift) & 1);
                }
                self.turing_mme.record_hle_execution(9, 0);
                true
            }

            NativeMacroHleId::ScissorPairs => {
                if params.len() < 4 || max_emitted < 8 {
                    return false;
                }
                for i in 0..4_u16 {
                    let Some(&p) = params.get(usize::from(i)) else {
                        return false;
                    };
                    let base = 0x0680_u16.saturating_add(i.saturating_mul(2));
                    let _ = self.regs.write(base, p & 0x1FFF);
                    let _ = self
                        .regs
                        .write(base.saturating_add(1), p.wrapping_shr(16) & 0x1FFF);
                }
                self.turing_mme.record_hle_execution(8, 0);
                true
            }

            NativeMacroHleId::ViewportGuard => {
                let Some(&p0) = params.first() else {
                    return false;
                };
                let flag = p0 & 1;
                if flag != 0 && params.len() < 9 {
                    return false;
                }
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&skip) = dram.get(0x52D) else {
                    return false;
                };
                let needed = if skip == 0 {
                    if flag != 0 { 9 } else { 1 }
                } else {
                    0
                };
                if max_emitted < needed {
                    return false;
                }
                if let Some(slot) = dram.get_mut(0x52E) {
                    *slot = p0;
                }
                if flag != 0
                    && let (Some(src), Some(dst)) = (params.get(1..9), dram.get_mut(0x52F..0x537))
                {
                    dst.copy_from_slice(src);
                    if skip == 0 {
                        for (i, &v) in src.iter().enumerate() {
                            if let Ok(idx) = u16::try_from(i) {
                                let _ = self.regs.write(0x0490_u16.saturating_add(idx), v);
                            }
                        }
                    }
                }
                if skip == 0 {
                    let _ = self.regs.write(0x0082, flag);
                }
                self.turing_mme.record_hle_execution(needed, 0);
                true
            }

            NativeMacroHleId::ConditionalRender => {
                if max_emitted < 1 {
                    return false;
                }
                let (Some(&p0 @ 0..=1), Some(&p1), Some(&p2), Some(bus)) =
                    (params.first(), params.get(1), params.get(2), bus)
                else {
                    return false;
                };
                let addr = GpuVAddr::new(u64::from(p1 & 0xFF).wrapping_shl(32) | u64::from(p2));
                let test = if p0 == 0 {
                    RenderTest::Differ
                } else {
                    RenderTest::Equal
                };
                let mode = maxwell3d_reg::RENDER_ENABLE_MODE;
                if O::IS_FAST_FRONT && bus.defers_render_conditions() {
                    if (self.settle_before_mode(test.mode(), Some(&mut *bus))).is_err() {
                        return false;
                    }
                    out.push_render_condition(addr, test);
                    let _ = self.regs.write(mode, test.mode());
                    self.render_condition = RenderCondition::OnBack;
                    self.render_mode_written(true);
                    self.turing_mme.record_hle_execution(1, 0);
                    return true;
                }
                let mut reports = [0_u8; RENDER_REPORT_BYTES];
                if bus.read_gpu(addr, &mut reports).is_err() {
                    return false;
                }
                let _ = self.regs.write(mode, u32::from(test.paints(&reports)));
                self.render_mode_written(false);
                self.turing_mme.record_hle_execution(1, 1);
                true
            }

            NativeMacroHleId::StageDisable => {
                let Some(&p0) = params.first() else {
                    return false;
                };
                let stage = p0 & 15;
                let base = 0x500_usize.saturating_add((stage as usize).saturating_mul(4));
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS || base >= TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&enable_mask) = dram.get(0x52C) else {
                    return false;
                };
                let enabled = enable_mask & (1_u32 << stage);
                if enabled != 0 && max_emitted < 1 {
                    return false;
                }
                let emit_pair = if enabled != 0 {
                    let bits = ((p0.wrapping_shr(4)) & 7).wrapping_shl(4);
                    let Ok(m) = u16::try_from(0x0800_u32 | bits) else {
                        return false;
                    };
                    Some((m, bits))
                } else {
                    None
                };
                if let Some(slot) = dram.get_mut(base) {
                    *slot = 0;
                }
                if let Some((m, bits)) = emit_pair {
                    let _ = self.regs.write(m, bits);
                    self.turing_mme.record_hle_execution(1, 0);
                } else {
                    self.turing_mme.record_hle_execution(0, 0);
                }
                true
            }

            NativeMacroHleId::RasterStateBits => {
                if max_emitted < 1 {
                    return false;
                }
                let dram = self.turing_mme.data_ram();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&mode) = dram.get(0x52D) else {
                    return false;
                };
                let word = if mode == 0 {
                    let (
                        Some(&w0),
                        Some(&f1),
                        Some(&w1),
                        Some(&f2),
                        Some(&w2),
                        Some(&f3),
                        Some(&w3),
                    ) = (
                        dram.get(0x507),
                        dram.get(0x508),
                        dram.get(0x50B),
                        dram.get(0x50C),
                        dram.get(0x50F),
                        dram.get(0x510),
                        dram.get(0x513),
                    )
                    else {
                        return false;
                    };
                    let mut w = w0;
                    if f1 != 0 {
                        w = w1;
                    }
                    if f2 != 0 {
                        w = w2;
                    }
                    if f3 != 0 {
                        w = w3;
                    }
                    w
                } else if mode == 2 {
                    let Some(&w) = dram.get(0x523) else {
                        return false;
                    };
                    w
                } else {
                    let Some(&w) = dram.get(0x51F) else {
                        return false;
                    };
                    w
                };
                let bit =
                    |from: u32, to: u32| -> u32 { (word.wrapping_shr(from) & 1).wrapping_shl(to) };
                let mut value = bit(16, 0) | bit(17, 4);
                if (word.wrapping_shr(20) & 15) != 0 {
                    value |= bit(20, 16) | bit(21, 20) | bit(22, 24) | bit(23, 28);
                }
                value |= bit(18, 8) | bit(19, 12);
                let _ = self.regs.write(0x0650, value);
                self.turing_mme.record_hle_execution(1, 0);
                true
            }

            NativeMacroHleId::DepthBoundsPack => {
                if max_emitted < 2 {
                    return false;
                }
                let (Some(&p0), Some(&p1)) = (params.first(), params.get(1)) else {
                    return false;
                };
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&limit) = dram.get(0x53A) else {
                    return false;
                };
                let top = p1.wrapping_shr(8) & 0x1FF;
                if let Some(s) = dram.get_mut(0x538) {
                    *s = p0;
                }
                if let Some(s) = dram.get_mut(0x539) {
                    *s = top;
                }
                let mut value = p0;
                if (limit.wrapping_shr(8) & 1) != 0 {
                    let high = if limit.cast_signed() <= top.cast_signed() {
                        limit
                    } else {
                        top
                    };
                    value = (p0 & 0x00FF_FFFF) | ((high & 0xFF).wrapping_shl(24));
                }
                let _ = self.regs.write(0x00D8, value);
                let _ = self.regs.write(0x00D9, p1 & 0xFF);
                self.turing_mme.record_hle_execution(2, 0);
                true
            }

            NativeMacroHleId::VertexAttribFormats => {
                let Some(&pairs) = params.first() else {
                    return false;
                };
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&prev) = dram.get(0x54C) else {
                    return false;
                };
                let pad = prev.wrapping_sub(pairs);
                let pad_pairs: u64 = if pad.cast_signed() > 0 {
                    u64::from(pad)
                } else {
                    0
                };
                let Some(param_words) = u64::from(pairs).checked_mul(2) else {
                    return false;
                };
                let Some(needed_params) = param_words.checked_add(1) else {
                    return false;
                };
                if needed_params > params.len() as u64 {
                    return false;
                }
                let Some(total_writes) = u64::from(pairs)
                    .checked_add(pad_pairs)
                    .and_then(|v| v.checked_mul(2))
                else {
                    return false;
                };
                if !methods_fit(0x0458, total_writes, 1) {
                    return false;
                }
                let (Ok(total_usize), Ok(param_words_usize), Ok(pad_words_usize)) = (
                    usize::try_from(total_writes),
                    usize::try_from(param_words),
                    pad_pairs
                        .checked_mul(2)
                        .ok_or(())
                        .and_then(|v| usize::try_from(v).map_err(|_| ())),
                ) else {
                    return false;
                };
                if total_usize > max_emitted {
                    return false;
                }
                let Some(src) = params.get(1..1_usize.saturating_add(param_words_usize)) else {
                    return false;
                };
                if let Some(s) = dram.get_mut(0x54C) {
                    *s = pairs;
                }
                let mut method: u16 = 0x0458;
                for &v in src {
                    let _ = self.regs.write(method, v);
                    method = method.saturating_add(1);
                }
                for _ in 0..pad_words_usize {
                    let _ = self.regs.write(method, 0x3A40_0040);
                    method = method.saturating_add(1);
                }
                self.turing_mme.record_hle_execution(total_usize, 0);
                true
            }

            NativeMacroHleId::VertexStreams => {
                let Some(&n0) = params.first() else {
                    return false;
                };
                let Some(n0_words) = u64::from(n0).checked_mul(2) else {
                    return false;
                };
                let Some(header_len) = n0_words.checked_add(3) else {
                    return false;
                };
                if header_len > params.len() as u64 {
                    return false;
                }
                let (Ok(n1_idx), Ok(bits_idx)) = (
                    n0_words
                        .checked_add(1)
                        .ok_or(())
                        .and_then(|v| usize::try_from(v).map_err(|_| ())),
                    n0_words
                        .checked_add(2)
                        .ok_or(())
                        .and_then(|v| usize::try_from(v).map_err(|_| ())),
                ) else {
                    return false;
                };
                let (Some(&n1), Some(&bits)) = (params.get(n1_idx), params.get(bits_idx)) else {
                    return false;
                };
                let Some(n1_words) = u64::from(n1).checked_mul(2) else {
                    return false;
                };
                let Some(total_params) = header_len.checked_add(n1_words) else {
                    return false;
                };
                if total_params > params.len() as u64 {
                    return false;
                }
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let (Some(&prev_n0), Some(&prev_n1)) = (dram.get(0x54D), dram.get(0x54E)) else {
                    return false;
                };
                let pad0 = prev_n0.wrapping_sub(n0);
                let pad0_pairs: u64 = if pad0.cast_signed() > 0 {
                    u64::from(pad0)
                } else {
                    0
                };
                let pad1 = prev_n1.wrapping_sub(n1);
                let pad1_pairs: u64 = if pad1.cast_signed() > 0 {
                    u64::from(pad1)
                } else {
                    0
                };
                let (Some(w0), Some(w1_620)) = (
                    u64::from(n0)
                        .checked_add(pad0_pairs)
                        .and_then(|v| v.checked_mul(2)),
                    u64::from(n1)
                        .checked_add(pad1_pairs)
                        .and_then(|v| v.checked_mul(2)),
                ) else {
                    return false;
                };
                let w1_703 = n1_words;
                if !methods_fit(0x0700, w0, 4)
                    || !methods_fit(0x0703, w1_703, 4)
                    || !methods_fit(0x0620, w1_620, 1)
                {
                    return false;
                }
                let Some(total_writes) = w0.checked_add(w1_703).and_then(|v| v.checked_add(w1_620))
                else {
                    return false;
                };
                let (
                    Ok(total_usize),
                    Ok(n0_words_usize),
                    Ok(pad0_words_usize),
                    Ok(n1_words_usize),
                    Ok(pad1_words_usize),
                    Ok(base),
                ) = (
                    usize::try_from(total_writes),
                    usize::try_from(n0_words),
                    pad0_pairs
                        .checked_mul(2)
                        .ok_or(())
                        .and_then(|v| usize::try_from(v).map_err(|_| ())),
                    usize::try_from(n1_words),
                    pad1_pairs
                        .checked_mul(2)
                        .ok_or(())
                        .and_then(|v| usize::try_from(v).map_err(|_| ())),
                    usize::try_from(header_len),
                )
                else {
                    return false;
                };
                if total_usize > max_emitted {
                    return false;
                }
                let (Some(src0), Some(src1)) = (
                    params.get(1..1_usize.saturating_add(n0_words_usize)),
                    params.get(base..base.saturating_add(n1_words_usize)),
                ) else {
                    return false;
                };
                if let Some(s) = dram.get_mut(0x54D) {
                    *s = n0;
                }
                if let Some(s) = dram.get_mut(0x54E) {
                    *s = n1;
                }
                let mut method: u16 = 0x0700;
                for &v in src0 {
                    let _ = self.regs.write(method, v);
                    method = method.saturating_add(4);
                }
                for _ in 0..pad0_words_usize {
                    let _ = self.regs.write(method, 0);
                    method = method.saturating_add(4);
                }
                method = 0x0703;
                for &v in src1 {
                    let _ = self.regs.write(method, v);
                    method = method.saturating_add(4);
                }
                method = 0x0620;
                let mut rest = bits;
                for _ in 0..n1 {
                    let _ = self.regs.write(method, rest & 1);
                    method = method.saturating_add(1);
                    let _ = self.regs.write(method, rest.wrapping_shr(1) & 1);
                    method = method.saturating_add(1);
                    rest = rest.wrapping_shr(2);
                }
                for _ in 0..pad1_words_usize {
                    let _ = self.regs.write(method, 0);
                    method = method.saturating_add(1);
                }
                self.turing_mme.record_hle_execution(total_usize, 0);
                true
            }

            NativeMacroHleId::FlagLatch => {
                if max_emitted < 1 {
                    return false;
                }
                let Some(&p0) = params.first() else {
                    return false;
                };
                let Some(slot) = self.turing_mme.data_ram_mut().get_mut(0x54F) else {
                    return false;
                };
                let old = *slot;
                let value = if old.wrapping_shl(16) != 0 { 1 } else { p0 & 1 };
                *slot = (old & 0xFFFF) | p0.wrapping_shl(16);
                let _ = self.regs.write(0x054D, value);
                self.turing_mme.record_hle_execution(1, 0);
                true
            }

            NativeMacroHleId::BitMaskSelect => {
                if max_emitted < 1 {
                    return false;
                }
                let Some(&p0) = params.first() else {
                    return false;
                };
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let (Some(&prev_state), Some(&mode)) = (dram.get(0x545), dram.get(0x52D)) else {
                    return false;
                };
                let mask = p0.wrapping_shr(16);
                let state = (prev_state & !mask) | (p0 & mask);
                let value = if mode == 0 {
                    let mut v = state & 1;
                    if (state.wrapping_shr(5) & 1) != 0 {
                        v = state.wrapping_shr(4) & 1;
                    }
                    if (state.wrapping_shr(7) & 1) != 0 {
                        v = state.wrapping_shr(6) & 1;
                    }
                    v
                } else {
                    state.wrapping_shr(8) & 1
                };
                if let Some(s) = dram.get_mut(0x545) {
                    *s = state;
                }
                let _ = self.regs.write(0x047C, value);
                self.turing_mme.record_hle_execution(1, 0);
                true
            }

            NativeMacroHleId::InstancedIndexedDraw | NativeMacroHleId::InstancedIndexedDrawCb => {
                let with_cb = id == NativeMacroHleId::InstancedIndexedDrawCb;
                let (Some(&p0), Some(&p1), Some(&instances), Some(&p3), Some(&p4), Some(&p5)) = (
                    params.first(),
                    params.get(1),
                    params.get(2),
                    params.get(3),
                    params.get(4),
                    params.get(5),
                ) else {
                    return false;
                };
                if instances > MAX_HLE_INSTANCES {
                    return false;
                }
                let base_methods = if with_cb { 13_usize } else { 7_usize };
                let expected = base_methods.saturating_add((instances as usize).saturating_mul(3));
                if expected > max_emitted {
                    return false;
                }
                let cb_meta = if with_cb {
                    let Ok(cb_base) = combine_gpu_va_40(
                        self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH),
                        self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW),
                        "maxwell3d_const_buffer",
                    ) else {
                        return false;
                    };
                    let cb_size = self.regs.read(maxwell3d_reg::CONST_BUFFER_SIZE);
                    Some((cb_base, cb_size))
                } else {
                    None
                };
                if instances == 0 {
                    let _ = self.regs.write(0x05F7, p3);
                    let _ = self.regs.write(0x0446, 0);
                    let _ = self.regs.write(0x050D, 0);
                    let _ = self.regs.write(0x050E, 0);
                    if let Some((cb_base, cb_size)) = cb_meta {
                        let _ = self.regs.write(0x08E3, 0x0640);
                        let _ = self.regs.write(0x08E4, p4);
                        let _ = self.emit_const_buffer_update(pos, channel, p4, out);
                        let _ = self.regs.write(0x08E5, p5);
                        let _ = self.emit_const_buffer_update(pos, channel, p5, out);
                        let _ = self.regs.write(0x08E3, 0x0640);
                        let _ = self.regs.write(0x08E4, 0);
                        let _ = self.emit_const_buffer_update(pos, channel, 0, out);
                        let _ = self.regs.write(0x08E5, 0);
                        let _ = self.emit_const_buffer_update(pos, channel, 0, out);
                        let _ = (cb_base, cb_size);
                    }
                    self.turing_mme.record_hle_execution(expected, 0);
                    return true;
                }
                let inst_mode = p0.wrapping_shr(26) & 3;
                let first_inst_off = match inst_mode {
                    0 => 0,
                    1 => match self.draw_instance_offset.checked_add(1) {
                        Some(v) => v,
                        None => return false,
                    },
                    2 => self.draw_instance_offset,
                    _ => return false,
                };
                let extra = instances.saturating_sub(1);
                let Some(final_inst_off) = first_inst_off.checked_add(extra) else {
                    return false;
                };
                let Some(first_base_instance) = p5.checked_add(first_inst_off) else {
                    return false;
                };
                if first_base_instance.checked_add(extra).is_none() {
                    return false;
                }
                let ib_hi = self.regs.read(0x05F2);
                if ib_hi >= 0x100 {
                    return false;
                }
                let ib_lo = self.regs.read(0x05F3);
                let index_format_bytes: u8 = match self.regs.read(0x05F6) {
                    0 => 1,
                    1 => 2,
                    2 => 4,
                    _ => return false,
                };
                let topology = if self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL) == 1 {
                    match self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE) {
                        0x0 => p0 & 0xFFFF,
                        0x1 => 0x0,
                        0x2 => 0x1,
                        v @ (0x3..=0x5 | 0xA..=0xE) => v,
                        _ => return false,
                    }
                } else {
                    p0 & 0xFFFF
                };
                let start_va = GpuVAddr::new(u64::from(ib_hi).wrapping_shl(32) | u64::from(ib_lo));
                let size_base = maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE;
                let size_hi = self.regs.read(size_base) & 0xFF;
                let size_lo = self.regs.read(size_base.wrapping_add(1));
                let native_size = u64::from(size_hi)
                    .wrapping_shl(32)
                    .wrapping_add(u64::from(size_lo));
                let op_opt = if native_size == 0 || !self.rendering_enabled() {
                    None
                } else {
                    let max_len = super::MAX_GPU_VA_40_EXCLUSIVE.wrapping_sub(start_va.get());
                    let ib_len = native_size.min(max_len);
                    let Ok(index_buffer) =
                        make_gpu_range("maxwell3d_index_buffer", start_va, ByteLen::new(ib_len))
                    else {
                        return false;
                    };
                    let prev_base_vertex = self.regs.read(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX);
                    let prev_base_instance =
                        self.regs.read(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX);
                    let prev_inst_off = self.draw_instance_offset;
                    let _ = self.regs.write(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX, p4);
                    let _ = self
                        .regs
                        .write(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, p5);
                    self.draw_instance_offset = first_inst_off;
                    let Ok(draw_op) = O::capture_draw_indexed(
                        self,
                        pos,
                        channel,
                        p3,
                        p1,
                        index_format_bytes,
                        index_buffer,
                        topology,
                        instances,
                    ) else {
                        let _ = self
                            .regs
                            .write(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX, prev_base_vertex);
                        let _ = self.regs.write(
                            maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX,
                            prev_base_instance,
                        );
                        self.draw_instance_offset = prev_inst_off;
                        return false;
                    };
                    Some(draw_op)
                };
                if cb_meta.is_some() {
                    let _ = self.regs.write(0x08E3, 0x0640);
                    let _ = self.regs.write(0x08E4, p4);
                    let _ = self.emit_const_buffer_update(pos, channel, p4, out);
                    let _ = self.regs.write(0x08E5, p5);
                    let _ = self.emit_const_buffer_update(pos, channel, p5, out);
                }
                let final_begin = if instances > 1 {
                    (p0 & !(3_u32 << 26)) | (1_u32 << 26)
                } else {
                    p0
                };
                let _ = self.regs.write(0x05F7, p3);
                let _ = self.regs.write(0x0586, final_begin);
                let _ = self.regs.write(0x05F8, p1);
                let _ = self.regs.write(0x0585, 0);
                let _ = self.regs.write(0x0446, 0);
                let _ = self.regs.write(0x050D, 0);
                let _ = self.regs.write(0x050E, 0);
                self.draw_indexed = false;
                self.draw_instance_offset = final_inst_off;
                if let Some(op) = op_opt {
                    out.push_captured_draw(op);
                }
                if cb_meta.is_some() {
                    let _ = self.regs.write(0x08E3, 0x0640);
                    let _ = self.regs.write(0x08E4, 0);
                    let _ = self.emit_const_buffer_update(pos, channel, 0, out);
                    let _ = self.regs.write(0x08E5, 0);
                    let _ = self.emit_const_buffer_update(pos, channel, 0, out);
                }
                self.turing_mme.record_hle_execution(expected, 0);
                true
            }

            NativeMacroHleId::ViewportGuardV2 => {
                let Some(&p0) = params.first() else {
                    return false;
                };
                let flag = p0 & 1;
                if flag != 0 && params.len() < 9 {
                    return false;
                }
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&skip) = dram.get(0x52D) else {
                    return false;
                };
                let needed = if skip == 0 {
                    if flag != 0 { 10 } else { 2 }
                } else {
                    0
                };
                if max_emitted < needed {
                    return false;
                }
                if let Some(s) = dram.get_mut(0x52E) {
                    *s = p0;
                }
                if flag != 0 {
                    for i in 0..8_usize {
                        let Some(&v) = params.get(i.saturating_add(1)) else {
                            return false;
                        };
                        if let Some(s) = dram.get_mut(0x52F_usize.saturating_add(i)) {
                            *s = v;
                        }
                    }
                    if skip == 0 {
                        for idx in 0..8_u16 {
                            let Some(&v) = params.get(usize::from(idx).saturating_add(1)) else {
                                return false;
                            };
                            let _ = self.regs.write(0x0490_u16.saturating_add(idx), v);
                        }
                    }
                }
                if skip == 0 {
                    let _ = self.regs.write(0x0082, flag);
                    let _ = self.regs.write(0x047C, p0.wrapping_shr(4) & 1);
                }
                self.turing_mme.record_hle_execution(needed, 0);
                true
            }

            NativeMacroHleId::ModeSwitchNoOpGuard | NativeMacroHleId::ModeSwitchFull => {
                let Some(&p0) = params.first() else {
                    return false;
                };
                if self.turing_mme.data_ram().get(0x52D).copied() != Some(p0) {
                    return false;
                }
                self.turing_mme.record_hle_execution(0, 0);
                true
            }

            NativeMacroHleId::ClearReportFlagged => {
                let dram = self.turing_mme.data_ram();
                if dram.len() < TURING_MME_DRAM_WORDS || dram.get(0x544).copied() == Some(1) {
                    return false;
                }
                self.turing_mme.record_hle_execution(0, 0);
                true
            }

            NativeMacroHleId::TriggerFlagOr => {
                let Some(&p0) = params.first() else {
                    return false;
                };
                let dram = self.turing_mme.data_ram();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&flag) = dram.get(0x54B) else {
                    return false;
                };
                if (flag | p0) != 0 {
                    if max_emitted < 1 {
                        return false;
                    }
                    let _ = self.regs.write(0x047D, 0);
                    self.turing_mme.record_hle_execution(1, 0);
                } else {
                    self.turing_mme.record_hle_execution(0, 0);
                }
                true
            }

            NativeMacroHleId::ClipMsaaMask7 => {
                if max_emitted < 7 {
                    return false;
                }
                let (Some(&p0), Some(&p1), Some(&p2)) =
                    (params.first(), params.get(1), params.get(2))
                else {
                    return false;
                };
                let _ = self.regs.write(0x03FD, p0);
                let _ = self.regs.write(0x03FE, p1);
                let _ = self.regs.write(0x0574, p2);
                let _ = self.regs.write(0x0487, 0x0FAC_6881);
                let _ = self.regs.write(0x0380, 0);
                let _ = self.regs.write(0x0651, 1);
                let _ = self.regs.write(0x0680, 0x1111);
                self.turing_mme.record_hle_execution(7, 0);
                true
            }

            NativeMacroHleId::RtBlendMaskEnable => {
                if max_emitted < 4 {
                    return false;
                }
                let (Some(&p0), Some(&p1), Some(&p2)) =
                    (params.first(), params.get(1), params.get(2))
                else {
                    return false;
                };
                let dram = self.turing_mme.data_ram_mut();
                if dram.len() < TURING_MME_DRAM_WORDS {
                    return false;
                }
                let Some(&old) = dram.get(0x54F) else {
                    return false;
                };
                let en = p0 & 1;
                let rt = (p0.wrapping_shr(4)) & 0xF;
                let Ok(rt_u16) = u16::try_from(rt) else {
                    return false;
                };
                let base = 0x0A80_u16.wrapping_add(rt_u16.wrapping_shl(2));
                let next = (old & !(1_u32 << rt)) | (en << rt);
                if let Some(s) = dram.get_mut(0x54F) {
                    *s = next;
                }
                let _ = self.regs.write(base, en);
                let _ = self.regs.write(base.wrapping_add(1), p1);
                let _ = self.regs.write(base.wrapping_add(2), p2);
                let _ = self.regs.write(0x054D, u32::from((next & 0x1_FFFF) != 0));
                self.turing_mme.record_hle_execution(4, 0);
                true
            }

            NativeMacroHleId::ArraysDrawZeroTopo | NativeMacroHleId::ArraysDraw => {
                if max_emitted < 4 || self.list_draw_front.busy() {
                    return false;
                }
                let (topo_arg, first, count) = if id == NativeMacroHleId::ArraysDrawZeroTopo {
                    let (Some(&count), Some(&first)) = (params.first(), params.get(1)) else {
                        return false;
                    };
                    (0_u32, first, count)
                } else {
                    let (Some(&topo), Some(&first), Some(&count)) =
                        (params.first(), params.get(1), params.get(2))
                    else {
                        return false;
                    };
                    (topo, first, count)
                };
                if self
                    .list_slots
                    .as_ref()
                    .is_some_and(|t| t.draw_slot(count, first).is_some())
                {
                    return false;
                }
                let inst_mode = topo_arg.wrapping_shr(26) & 3;
                let next_inst_off = match inst_mode {
                    0 => 0,
                    1 => match self.draw_instance_offset.checked_add(1) {
                        Some(v) => v,
                        None => return false,
                    },
                    2 => self.draw_instance_offset,
                    _ => return false,
                };
                let topology = if self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL) == 1 {
                    match self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE) {
                        0x0 => topo_arg & 0xFFFF,
                        0x1 => 0x0,
                        0x2 => 0x1,
                        v @ (0x3..=0x5 | 0xA..=0xE) => v,
                        _ => return false,
                    }
                } else {
                    topo_arg & 0xFFFF
                };
                let prev_inst_off = self.draw_instance_offset;
                self.draw_instance_offset = next_inst_off;
                let op_opt = if count == 0 || !self.rendering_enabled() {
                    None
                } else {
                    let Ok(draw_op) =
                        O::capture_draw_arrays(self, pos, channel, first, count, topology, 1)
                    else {
                        self.draw_instance_offset = prev_inst_off;
                        return false;
                    };
                    Some(draw_op)
                };
                let _ = self.regs.write(0x0586, topo_arg);
                let _ = self.regs.write(0x035D, first);
                let _ = self.regs.write(0x035E, count);
                let _ = self.regs.write(0x0585, 0);
                self.draw_indexed = false;
                if let Some(op) = op_opt {
                    out.push_captured_draw(op);
                }
                self.turing_mme.record_hle_execution(4, 0);
                true
            }

            NativeMacroHleId::InstancedArraysDraw | NativeMacroHleId::InstancedArraysDrawCb => {
                if self.list_draw_front.busy() {
                    return false;
                }
                let with_cb = id == NativeMacroHleId::InstancedArraysDrawCb;
                let (Some(&topo_arg), Some(&count), Some(&instances), Some(&first), Some(&base_inst)) =
                    (
                        params.first(),
                        params.get(1),
                        params.get(2),
                        params.get(3),
                        params.get(4),
                    )
                else {
                    return false;
                };
                if instances > MAX_HLE_INSTANCES {
                    return false;
                }
                if self
                    .list_slots
                    .as_ref()
                    .is_some_and(|t| t.draw_slot(count, first).is_some())
                {
                    return false;
                }
                let base_methods = if with_cb { 7_usize } else { 3_usize };
                let expected = base_methods.saturating_add((instances as usize).saturating_mul(3));
                if expected > max_emitted {
                    return false;
                }
                let cb_ok = if with_cb {
                    combine_gpu_va_40(
                        self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH),
                        self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW),
                        "maxwell3d_const_buffer",
                    )
                    .is_ok()
                } else {
                    true
                };
                if !cb_ok {
                    return false;
                }
                if instances == 0 {
                    let _ = self.regs.write(0x035D, first);
                    let _ = self.regs.write(0x050E, 0);
                    if with_cb {
                        let _ = self.regs.write(0x08E3, 0x0644);
                        let _ = self.regs.write(0x08E4, base_inst);
                        let _ = self.emit_const_buffer_update(pos, channel, base_inst, out);
                        let _ = self.regs.write(0x08E3, 0x0644);
                        let _ = self.regs.write(0x08E4, 0);
                        let _ = self.emit_const_buffer_update(pos, channel, 0, out);
                    }
                    self.turing_mme.record_hle_execution(expected, 0);
                    return true;
                }
                let inst_mode = topo_arg.wrapping_shr(26) & 3;
                let first_inst_off = match inst_mode {
                    0 => 0,
                    1 => match self.draw_instance_offset.checked_add(1) {
                        Some(v) => v,
                        None => return false,
                    },
                    2 => self.draw_instance_offset,
                    _ => return false,
                };
                let extra = instances.saturating_sub(1);
                let Some(final_inst_off) = first_inst_off.checked_add(extra) else {
                    return false;
                };
                let Some(first_base_instance) = base_inst.checked_add(first_inst_off) else {
                    return false;
                };
                if first_base_instance.checked_add(extra).is_none() {
                    return false;
                }
                let topology = if self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL) == 1 {
                    match self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE) {
                        0x0 => topo_arg & 0xFFFF,
                        0x1 => 0x0,
                        0x2 => 0x1,
                        v @ (0x3..=0x5 | 0xA..=0xE) => v,
                        _ => return false,
                    }
                } else {
                    topo_arg & 0xFFFF
                };
                let op_opt = if count == 0 || !self.rendering_enabled() {
                    None
                } else {
                    let prev_base_instance =
                        self.regs.read(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX);
                    let prev_inst_off = self.draw_instance_offset;
                    let _ = self
                        .regs
                        .write(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, base_inst);
                    self.draw_instance_offset = first_inst_off;
                    let Ok(draw_op) = O::capture_draw_arrays(
                        self, pos, channel, first, count, topology, instances,
                    ) else {
                        let _ = self.regs.write(
                            maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX,
                            prev_base_instance,
                        );
                        self.draw_instance_offset = prev_inst_off;
                        return false;
                    };
                    Some(draw_op)
                };
                if with_cb {
                    let _ = self.regs.write(0x08E3, 0x0644);
                    let _ = self.regs.write(0x08E4, base_inst);
                    let _ = self.emit_const_buffer_update(pos, channel, base_inst, out);
                }
                let final_begin = if instances > 1 {
                    (topo_arg & !(3_u32 << 26)) | (1_u32 << 26)
                } else {
                    topo_arg
                };
                let _ = self.regs.write(0x035D, first);
                let _ = self.regs.write(0x0586, final_begin);
                let _ = self.regs.write(0x035E, count);
                let _ = self.regs.write(0x0585, 0);
                let _ = self.regs.write(0x050E, 0);
                self.draw_indexed = false;
                self.draw_instance_offset = final_inst_off;
                if let Some(op) = op_opt {
                    out.push_captured_draw(op);
                }
                if with_cb {
                    let _ = self.regs.write(0x08E3, 0x0644);
                    let _ = self.regs.write(0x08E4, 0);
                    let _ = self.emit_const_buffer_update(pos, channel, 0, out);
                }
                self.turing_mme.record_hle_execution(expected, 0);
                true
            }

            NativeMacroHleId::ClearSurfaceBankLoop
            | NativeMacroHleId::ClearSurfaceRegLoop
            | NativeMacroHleId::ClearSurfaceCountLoop
            | NativeMacroHleId::ComputeI2mUpload
            | NativeMacroHleId::ComputeLoadInlineQmd
            | NativeMacroHleId::ComputeDispatchQmd
            | NativeMacroHleId::None => false,
        }
    }

    /// Coalesces consecutive identical MME instanced-draw loop iterations (`DRAW_BEGIN(Subsequent)`
    /// then matching count and `DRAW_END`, or `VERTEX_ARRAY_INSTANCE_SUBSEQUENT`) into a single draw op
    /// with `state.instance_count > 1`, preserving exact final register state and overflow checks.
    #[expect(
        clippy::too_many_lines,
        reason = "recognises the whole loop pattern before touching any state"
    )]
    fn coalesce_instanced_macro_draws<O: Op3dOut>(
        &mut self,
        trigger_method: u16,
        rem: &[MmeEmittedMethod],
        out: &mut O,
    ) -> usize {
        if matches!(self.regs.shadow_control(), ShadowRamControl::Replay) {
            return 0;
        }
        let Some(target) = out.last_draw_coalesce_target() else {
            return 0;
        };
        let topo_overridden = self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL) == 1
            && self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE) != 0;

        match target {
            DrawCoalesceTarget::Indexed {
                first_index,
                index_count,
                topology,
                base_instance,
                instance_count,
            } if trigger_method == maxwell3d_reg::DRAW_END => {
                let expected_topo = topology;
                let expected_first = first_index;
                let expected_count = index_count;
                let index_first_reg = maxwell3d_reg::INDEX_BUFFER_BASE.wrapping_add(5);
                let mut pos = 0usize;
                let mut extra: u32 = 0;
                let mut last_begin_arg: u32 = 0;
                let mut last_end_arg: u32 = 0;
                let mut wrote_first = false;

                while pos < rem.len() {
                    let Some(m0) = rem.get(pos) else {
                        break;
                    };
                    if m0.method != maxwell3d_reg::DRAW_BEGIN
                        || (m0.arg.wrapping_shr(26) & 0x3) != 1
                        || (!topo_overridden && (m0.arg & 0xFFFF) != expected_topo)
                    {
                        break;
                    }
                    let step = if let (Some(m1), Some(m2)) = (
                        rem.get(pos.saturating_add(1)),
                        rem.get(pos.saturating_add(2)),
                    ) && m1.method == maxwell3d_reg::INDEX_BUFFER_COUNT
                        && m1.arg == expected_count
                        && m2.method == maxwell3d_reg::DRAW_END
                    {
                        last_begin_arg = m0.arg;
                        last_end_arg = m2.arg;
                        3usize
                    } else if let (Some(m1), Some(m2), Some(m3)) = (
                        rem.get(pos.saturating_add(1)),
                        rem.get(pos.saturating_add(2)),
                        rem.get(pos.saturating_add(3)),
                    ) && m1.method == index_first_reg
                        && m1.arg == expected_first
                        && m2.method == maxwell3d_reg::INDEX_BUFFER_COUNT
                        && m2.arg == expected_count
                        && m3.method == maxwell3d_reg::DRAW_END
                    {
                        last_begin_arg = m0.arg;
                        last_end_arg = m3.arg;
                        wrote_first = true;
                        4usize
                    } else {
                        break;
                    };
                    let Some(next_extra) = extra.checked_add(1) else {
                        break;
                    };
                    if self.draw_instance_offset.checked_add(next_extra).is_none()
                        || base_instance.checked_add(next_extra).is_none()
                        || instance_count.checked_add(next_extra).is_none()
                    {
                        break;
                    }
                    extra = next_extra;
                    pos = pos.saturating_add(step);
                }

                if extra > 0 {
                    let _ = self.regs.write(maxwell3d_reg::DRAW_BEGIN, last_begin_arg);
                    if wrote_first {
                        let _ = self.regs.write(index_first_reg, expected_first);
                    }
                    let _ = self
                        .regs
                        .write(maxwell3d_reg::INDEX_BUFFER_COUNT, expected_count);
                    let _ = self.regs.write(maxwell3d_reg::DRAW_END, last_end_arg);
                    self.draw_instance_offset = self.draw_instance_offset.saturating_add(extra);
                    self.draw_indexed = false;
                    *instance_count = instance_count.saturating_add(extra);
                }
                pos
            }
            DrawCoalesceTarget::Arrays {
                first_vertex,
                vertex_count,
                topology,
                base_instance,
                instance_count,
            } if trigger_method == maxwell3d_reg::DRAW_END
                && (self.list_slots.as_ref())
                    .is_none_or(|table| table.draw_slot(vertex_count, first_vertex).is_none()) =>
            {
                let expected_topo = topology;
                let expected_first = first_vertex;
                let expected_count = vertex_count;
                let mut pos = 0usize;
                let mut extra: u32 = 0;
                let mut last_begin_arg: u32 = 0;
                let mut last_end_arg: u32 = 0;
                let mut wrote_first = false;
                let mut wrote_count = false;

                while pos < rem.len() {
                    let Some(m0) = rem.get(pos) else {
                        break;
                    };
                    if m0.method != maxwell3d_reg::DRAW_BEGIN
                        || (m0.arg.wrapping_shr(26) & 0x3) != 1
                        || (!topo_overridden && (m0.arg & 0xFFFF) != expected_topo)
                    {
                        break;
                    }
                    let step = if let (Some(m1), Some(m2)) = (
                        rem.get(pos.saturating_add(1)),
                        rem.get(pos.saturating_add(2)),
                    ) && m1.method == maxwell3d_reg::VERTEX_BUFFER_COUNT
                        && m1.arg == expected_count
                        && m2.method == maxwell3d_reg::DRAW_END
                    {
                        last_begin_arg = m0.arg;
                        last_end_arg = m2.arg;
                        wrote_count = true;
                        3usize
                    } else if let Some(m1) = rem.get(pos.saturating_add(1))
                        && m1.method == maxwell3d_reg::DRAW_END
                    {
                        last_begin_arg = m0.arg;
                        last_end_arg = m1.arg;
                        2usize
                    } else if let (Some(m1), Some(m2), Some(m3)) = (
                        rem.get(pos.saturating_add(1)),
                        rem.get(pos.saturating_add(2)),
                        rem.get(pos.saturating_add(3)),
                    ) && m1.method == maxwell3d_reg::VERTEX_BUFFER_FIRST
                        && m1.arg == expected_first
                        && m2.method == maxwell3d_reg::VERTEX_BUFFER_COUNT
                        && m2.arg == expected_count
                        && m3.method == maxwell3d_reg::DRAW_END
                    {
                        last_begin_arg = m0.arg;
                        last_end_arg = m3.arg;
                        wrote_first = true;
                        wrote_count = true;
                        4usize
                    } else {
                        break;
                    };
                    let Some(next_extra) = extra.checked_add(1) else {
                        break;
                    };
                    if self.draw_instance_offset.checked_add(next_extra).is_none()
                        || base_instance.checked_add(next_extra).is_none()
                        || instance_count.checked_add(next_extra).is_none()
                    {
                        break;
                    }
                    extra = next_extra;
                    pos = pos.saturating_add(step);
                }

                if extra > 0 {
                    let _ = self.regs.write(maxwell3d_reg::DRAW_BEGIN, last_begin_arg);
                    if wrote_first {
                        let _ = self
                            .regs
                            .write(maxwell3d_reg::VERTEX_BUFFER_FIRST, expected_first);
                    }
                    if wrote_count {
                        let _ = self
                            .regs
                            .write(maxwell3d_reg::VERTEX_BUFFER_COUNT, expected_count);
                    }
                    let _ = self.regs.write(maxwell3d_reg::DRAW_END, last_end_arg);
                    self.draw_instance_offset = self.draw_instance_offset.saturating_add(extra);
                    *instance_count = instance_count.saturating_add(extra);
                }
                pos
            }
            DrawCoalesceTarget::Arrays {
                first_vertex,
                vertex_count,
                topology,
                base_instance,
                instance_count,
            } if trigger_method == maxwell3d_reg::VERTEX_ARRAY_INSTANCE_FIRST
                || trigger_method == maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT =>
            {
                let expected_first = first_vertex;
                let expected_count = vertex_count;
                let expected_topo = topology;
                let mut pos = 0usize;
                let mut extra: u32 = 0;
                let mut last_arg: u32 = 0;

                while let Some(m0) = rem.get(pos) {
                    if m0.method != maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT {
                        break;
                    }
                    let f = m0.arg & 0xFFFF;
                    let c = m0.arg.wrapping_shr(16) & 0x0FFF;
                    let t = m0.arg.wrapping_shr(28);
                    if f != expected_first || c != expected_count || t != expected_topo {
                        break;
                    }
                    let Some(next_extra) = extra.checked_add(1) else {
                        break;
                    };
                    if self.draw_instance_offset.checked_add(next_extra).is_none()
                        || base_instance.checked_add(next_extra).is_none()
                        || instance_count.checked_add(next_extra).is_none()
                    {
                        break;
                    }
                    extra = next_extra;
                    last_arg = m0.arg;
                    pos = pos.saturating_add(1);
                }

                if extra > 0 {
                    let _ = self
                        .regs
                        .write(maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT, last_arg);
                    self.draw_instance_offset = self.draw_instance_offset.saturating_add(extra);
                    *instance_count = instance_count.saturating_add(extra);
                }
                pos
            }
            _ => 0,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "optional macro rollback logs avoid full const_buffers and NativeRootTables clones"
    )]
    fn apply_side_effects_and_triggers<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        method: u16,
        resolved: u32,
        out: &mut O,
        cb_undo: Option<&mut Vec<(usize, usize, Option<Maxwell3dConstBufferBinding>)>>,
        rt_undo: Option<&mut Vec<(usize, usize, u32, u64)>>,
    ) -> Result<(), MaxwellFrontError> {
        match method {
            maxwell3d_reg::FALCON_FIRMWARE_CALL4 => {
                self.regs
                    .write_direct(maxwell3d_reg::SHADOW_SCRATCH_BASE, 1)?;
            }
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST..=maxwell3d_reg::CONST_BUFFER_DATA_LAST => {
                self.emit_const_buffer_update(pos, channel, resolved, out)?;
            }
            0x0904 | 0x090C | 0x0914 | 0x091C | 0x0924 => {
                let stage = usize::from(
                    method.wrapping_sub(
                        maxwell3d_reg::BIND_GROUPS_BASE
                            .wrapping_add(maxwell3d_reg::BIND_GROUP_CB_OFFSET),
                    ) / maxwell3d_reg::BIND_GROUP_STRIDE,
                );
                self.apply_bind_group_cb(stage, resolved, cb_undo)?;
            }
            maxwell3d_reg::SET_ROOT_TABLE_SELECTOR => {
                if self.ampere_mode {
                    self.native_root_tables.select(resolved);
                }
            }
            maxwell3d_reg::SET_ROOT_TABLE_DATA => {
                if self.ampere_mode && !self.native_root_tables.load_with_undo(resolved, rt_undo) {
                    return Err(MaxwellFrontError::InvalidEngineConfig(
                        "invalid native root table upload",
                    ));
                }
            }
            LOAD_MME_INSTRUCTION_RAM_POINTER
            | LOAD_MME_INSTRUCTION_RAM
            | LOAD_MME_START_ADDRESS_RAM_POINTER
            | LOAD_MME_START_ADDRESS_RAM => {
                if self.ampere_mode {
                    let mut ctx = self.turing_shared.lock().map_err(|_| {
                        MaxwellFrontError::InvalidEngineConfig(
                            "Turing MME64 shared context lock poisoned",
                        )
                    })?;
                    ctx.graphics_mut().write_upload_method(method, resolved)?;
                    drop(ctx);
                    if method == LOAD_MME_START_ADDRESS_RAM {
                        let next = self
                            .regs
                            .read(LOAD_MME_START_ADDRESS_RAM_POINTER)
                            .wrapping_add(1);
                        self.regs
                            .write_direct(LOAD_MME_START_ADDRESS_RAM_POINTER, next)?;
                    }
                } else {
                    self.mme.write_upload_method(method, resolved)?;
                    if method == LOAD_MME_INSTRUCTION_RAM {
                        let next = self
                            .regs
                            .read(LOAD_MME_INSTRUCTION_RAM_POINTER)
                            .wrapping_add(1);
                        self.regs
                            .write_direct(LOAD_MME_INSTRUCTION_RAM_POINTER, next)?;
                    } else if method == LOAD_MME_START_ADDRESS_RAM {
                        let next = self
                            .regs
                            .read(LOAD_MME_START_ADDRESS_RAM_POINTER)
                            .wrapping_add(1);
                        self.regs
                            .write_direct(LOAD_MME_START_ADDRESS_RAM_POINTER, next)?;
                    }
                }
            }
            _ => {}
        }
        self.apply_post_commit_triggers(pos, channel, method, resolved, out)
    }

    /// Draws that were left out since the last call because their kind is not implemented.
    pub(crate) fn take_undrawn(&mut self) -> Undrawn {
        std::mem::take(&mut self.undrawn)
    }

    fn apply_post_commit_triggers<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        method: u16,
        resolved: u32,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        match method {
            i2m_reg::LINE_LENGTH_IN..=i2m_reg::LOAD_INLINE_DATA => {
                if let Some((upload, write_range)) =
                    self.upload
                        .call_method(method, resolved, self.max_upload_bytes)?
                {
                    out.push_inline_upload(pos, channel, upload, write_range);
                }
            }
            maxwell3d_reg::INDEX_BUFFER_COUNT => {
                self.draw_indexed = true;
            }
            maxwell3d_reg::DRAW_INLINE_INDEX
            | maxwell3d_reg::INLINE_INDEX_2X16
            | maxwell3d_reg::INLINE_INDEX_4X8 => {
                self.draw_inline_indexed = true;
            }
            maxwell3d_reg::DRAW_TEXTURE_SRC_Y0 => {
                if self.rendering_enabled() {
                    self.undrawn.textures = self.undrawn.textures.saturating_add(1);
                }
            }
            maxwell3d_reg::DRAW_BEGIN => {
                // `DRAW_BEGIN` bits [27:26] encode instance-ID sequence control
                // (`0=First, 1=Subsequent, 2=Unchanged`; `3` is reserved).
                let instance_id = resolved.wrapping_shr(26) & 0x3;
                match instance_id {
                    0 => self.draw_instance_offset = 0,
                    1 => {
                        self.draw_instance_offset = self
                            .draw_instance_offset
                            .checked_add(1)
                            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                                "draw_instance_offset overflow",
                            ))?;
                    }
                    2 => {}
                    _ => {
                        return Err(MaxwellFrontError::Spec(
                            MaxwellSpecError::InvalidEnumField {
                                field: "draw_begin_instance_id",
                                raw: instance_id,
                            },
                        ));
                    }
                }
            }
            maxwell3d_reg::CLEAR_SURFACE => {
                if self.rendering_enabled() {
                    self.decode_clear_surface(pos, channel, resolved, out)?;
                }
            }
            maxwell3d_reg::DRAW_END => {
                let indexed = std::mem::take(&mut self.draw_indexed);
                let inline_indexed = std::mem::take(&mut self.draw_inline_indexed);
                if !self.rendering_enabled() {
                    return Ok(());
                }
                if inline_indexed {
                    self.undrawn.inline_indexed = self.undrawn.inline_indexed.saturating_add(1);
                    return Ok(());
                }
                if indexed {
                    self.decode_draw_indexed(pos, channel, out)?;
                } else {
                    let first = self.regs.read(maxwell3d_reg::VERTEX_BUFFER_FIRST);
                    let count = self.regs.read(maxwell3d_reg::VERTEX_BUFFER_COUNT);
                    let topology = self.active_topology()?;
                    out.push_draw_arrays(self, pos, channel, first, count, topology)?;
                }
            }
            maxwell3d_reg::VERTEX_ARRAY_INSTANCE_FIRST => {
                self.draw_instance_offset = 0;
                if !self.rendering_enabled() {
                    return Ok(());
                }
                let small = SmallDraw::decode(resolved);
                let topology = self.resolve_topology(small.topology)?;
                out.push_draw_arrays(self, pos, channel, small.first, small.count, topology)?;
            }
            maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT => {
                self.draw_instance_offset = self.draw_instance_offset.checked_add(1).ok_or(
                    MaxwellFrontError::InvalidEngineConfig("draw_instance_offset overflow"),
                )?;
                if !self.rendering_enabled() {
                    return Ok(());
                }
                let small = SmallDraw::decode(resolved);
                let topology = self.resolve_topology(small.topology)?;
                out.push_draw_arrays(self, pos, channel, small.first, small.count, topology)?;
            }
            maxwell3d_reg::INDEX_BUFFER32_INSTANCE_FIRST
                ..=maxwell3d_reg::INDEX_BUFFER8_INSTANCE_SUBSEQUENT => {
                let subsequent = method >= maxwell3d_reg::INDEX_BUFFER32_INSTANCE_SUBSEQUENT;
                self.draw_instance_offset = if subsequent {
                    self.draw_instance_offset.checked_add(1).ok_or(
                        MaxwellFrontError::InvalidEngineConfig("draw_instance_offset overflow"),
                    )?
                } else {
                    0
                };
                if !self.rendering_enabled() {
                    return Ok(());
                }
                let index_format_bytes: u8 =
                    match method.wrapping_sub(maxwell3d_reg::INDEX_BUFFER32_INSTANCE_FIRST) % 3 {
                        0 => 4,
                        1 => 2,
                        _ => 1,
                    };
                let small = SmallDraw::decode(resolved);
                let topology = self.resolve_topology(small.topology)?;
                self.push_draw_indexed(
                    pos,
                    channel,
                    small.first,
                    small.count,
                    index_format_bytes,
                    topology,
                    out,
                )?;
            }
            maxwell3d_reg::ZPASS_PIXEL_COUNT_ENABLE => {
                let enabled = resolved & 1 != 0;
                out.push_zpass_counter(pos, channel, Maxwell3dZPassCounterOp::Enable(enabled));
            }
            maxwell3d_reg::CLEAR_REPORT_VALUE => {
                // The other counters are not implemented and always report zero.
                if resolved == CLEAR_REPORT_ZPASS_PIXEL_COUNT {
                    out.push_zpass_counter(pos, channel, Maxwell3dZPassCounterOp::Clear);
                }
            }
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY => {
                self.decode_semaphore_report(pos, channel, resolved, out)?;
            }
            maxwell3d_reg::SYNC_INFO => {
                let [b0, b1, _, _] = (resolved & 0xFFFF).to_le_bytes();
                let id = u16::from_le_bytes([b0, b1]);
                let clean_l2 = (resolved.wrapping_shr(16) & 1) != 0;
                let [cond, _, _, _] = (resolved.wrapping_shr(20) & 1).to_le_bytes();
                out.push_syncpoint(pos, channel, id, clean_l2, cond);
            }
            maxwell3d_reg::WAIT_FOR_IDLE
            | maxwell3d_reg::FRAGMENT_BARRIER
            | maxwell3d_reg::TILED_CACHE_BARRIER => {
                out.push_barrier(pos, channel, method);
            }
            _ => {}
        }
        Ok(())
    }

    fn emit_const_buffer_update<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        word: u32,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        let base_addr = combine_gpu_va_40(
            self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH),
            self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW),
            "maxwell3d_const_buffer",
        )?;
        let size = self.regs.read(maxwell3d_reg::CONST_BUFFER_SIZE);
        let offset = self.regs.read(maxwell3d_reg::CONST_BUFFER_OFFSET);
        let next = offset.wrapping_add(4);
        self.regs
            .write_direct(maxwell3d_reg::CONST_BUFFER_OFFSET, next)?;

        let mut guest_memory_writes = Vec::new();
        if !O::IS_FAST_FRONT
            && !self.fast_draw_capture
            && base_addr.get() != 0
            && offset.checked_add(4).is_some_and(|end| end <= size)
            && let Some(write_va) = base_addr.get().checked_add(u64::from(offset))
            && let Ok(range) = make_gpu_range(
                "maxwell3d_const_buffer_update",
                GpuVAddr::new(write_va),
                ByteLen::new(4),
            )
        {
            guest_memory_writes.push(range);
        }

        out.push_cbuf(
            pos,
            channel,
            base_addr,
            size,
            offset,
            word,
            guest_memory_writes,
        );
        Ok(())
    }

    fn apply_bind_group_cb(
        &mut self,
        stage: usize,
        raw_config: u32,
        cb_undo: Option<&mut Vec<(usize, usize, Option<Maxwell3dConstBufferBinding>)>>,
    ) -> Result<(), MaxwellFrontError> {
        let valid = (raw_config & 1) != 0;
        let [slot_u8, _, _, _] = (raw_config.wrapping_shr(4) & 0x1F).to_le_bytes();
        let slot = usize::from(slot_u8);
        let next_binding = if valid {
            let address = combine_gpu_va_40(
                self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_HIGH),
                self.regs.read(maxwell3d_reg::CONST_BUFFER_ADDRESS_LOW),
                "maxwell3d_const_buffer",
            )?;
            let size = self.regs.read(maxwell3d_reg::CONST_BUFFER_SIZE);
            Some(Maxwell3dConstBufferBinding { address, size })
        } else {
            None
        };
        let binding_slot = self
            .const_buffers
            .get_mut(stage)
            .and_then(|stage_slots| stage_slots.get_mut(slot))
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "const buffer slot out of range",
            ))?;
        if let Some(log) = cb_undo {
            log.push((stage, slot, *binding_slot));
        }
        if *binding_slot != next_binding {
            *binding_slot = next_binding;
            self.const_buffers_gen = self.const_buffers_gen.wrapping_add(1);
            self.mark_const_buffer_dirty(stage, slot);
        }
        Ok(())
    }

    #[inline]
    fn mark_const_buffer_dirty(&mut self, stage: usize, slot: usize) {
        if let Some(g) = self.const_buffers_stage_gens.get_mut(stage) {
            *g = self.const_buffers_gen;
        }
        let bit = stage.saturating_mul(MAX_CONST_BUFFER_SLOTS).saturating_add(slot);
        if bit < 128 {
            self.const_buffers_dirty_mask |= 1_u128 << bit;
        }
    }

    fn active_topology(&self) -> Result<u32, MaxwellFrontError> {
        self.resolve_topology(self.regs.read(maxwell3d_reg::DRAW_BEGIN) & 0xFFFF)
    }

    /// The topology a draw that asks for `requested` is assembled with.
    fn resolve_topology(&self, requested: u32) -> Result<u32, MaxwellFrontError> {
        let control = self.regs.read(maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL);
        if control == 1 {
            let override_topo = self.regs.read(maxwell3d_reg::TOPOLOGY_OVERRIDE);
            return match override_topo {
                0x0 => Ok(requested),
                0x1 => Ok(0x0),
                0x2 => Ok(0x1),
                0x3..=0x5 | 0xA..=0xE => Ok(override_topo),
                _ => Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "topology_override",
                        raw: override_topo,
                    },
                )),
            };
        }
        Ok(requested)
    }

    fn decode_clear_surface<O: Op3dOut>(
        &self,
        pos: WritePos,
        channel: ChannelHandle,
        raw: u32,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        let clear_depth = (raw & 1) != 0;
        let clear_stencil = (raw.wrapping_shr(1) & 1) != 0;
        let [color_mask, _, _, _] = (raw.wrapping_shr(2) & 0xF).to_le_bytes();
        let [rt_index, _, _, _] = (raw.wrapping_shr(6) & 0xF).to_le_bytes();
        let [l0, l1, _, _] = (raw.wrapping_shr(10) & 0xFFFF).to_le_bytes();
        let layer = u16::from_le_bytes([l0, l1]);

        let mut bound = Vec::new();
        let mut written = Vec::new();
        let rt = if color_mask != 0 {
            if usize::from(rt_index) >= NUM_RENDER_TARGETS {
                return Err(MaxwellFrontError::InvalidEngineConfig(
                    "CLEAR_SURFACE RT index out of range",
                ));
            }
            let rt = self
                .decode_rt(rt_index)?
                .ok_or(MaxwellFrontError::InvalidEngineConfig(
                    "CLEAR_SURFACE targets unbound RT",
                ))?;
            if !O::IS_FAST_FRONT && !self.fast_draw_capture {
                bound.push(rt.range);
                written.push(rt.range);
            }
            Some(rt)
        } else {
            None
        };

        let mut zeta_range = None;
        let zeta = if clear_depth || clear_stencil {
            let zeta = self
                .decode_zeta(true)?
                .ok_or(MaxwellFrontError::InvalidEngineConfig(
                    "CLEAR_SURFACE targets unbound ZETA",
                ))?;
            zeta_range = Some(zeta.range);
            if !O::IS_FAST_FRONT && !self.fast_draw_capture {
                bound.push(zeta.range);
                written.push(zeta.range);
            }
            Some(zeta)
        } else {
            None
        };
        let use_scissor = (self.regs.read(maxwell3d_reg::CLEAR_CONTROL).wrapping_shr(8) & 1) != 0;
        let sc = self.decode_scissor0();
        let scissor = (use_scissor && sc.enabled).then_some(sc);

        let color_bits = [
            self.regs.read(maxwell3d_reg::CLEAR_COLOR_BASE),
            self.regs
                .read(maxwell3d_reg::CLEAR_COLOR_BASE.wrapping_add(1)),
            self.regs
                .read(maxwell3d_reg::CLEAR_COLOR_BASE.wrapping_add(2)),
            self.regs
                .read(maxwell3d_reg::CLEAR_COLOR_BASE.wrapping_add(3)),
        ];
        // A reserved mode stops the draws; a clear of the whole target does not depend on it.
        let msaa =
            Maxwell3dMsaaMode::from_raw(self.regs.read(maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE))
                .unwrap_or(Maxwell3dMsaaMode::Ms1x1);
        out.push_clear_surface(
            pos,
            channel,
            self.painting() == Painting::OnCondition,
            rt_index,
            layer,
            color_mask,
            clear_depth,
            clear_stencil,
            color_bits,
            self.regs.read(maxwell3d_reg::CLEAR_DEPTH),
            self.regs.read(maxwell3d_reg::CLEAR_STENCIL),
            zeta_range,
            Box::new(Maxwell3dClearTargets {
                rt,
                zeta,
                scissor: scissor.map(|rect| rect.on_sample_grid(msaa)),
                window_origin: self.decode_window_origin(),
                surface_clip: self.decode_surface_clip().on_sample_grid(msaa),
                framebuffer_srgb: self.regs.read(maxwell3d_reg::FRAMEBUFFER_SRGB) != 0,
            }),
            bound,
            written,
        );
        Ok(())
    }

    fn decode_draw_arrays(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        first_vertex: u32,
        vertex_count: u32,
        topology: u32,
    ) -> Result<Maxwell3dOp, MaxwellFrontError> {
        let state = self.capture_draw_state_boxed(topology)?;
        let (reads, bound, written, guest_writes) = if self.fast_draw_capture {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        } else {
            let reads = state.vertex_buffers.clone();
            let bound = collect_attachments(&state);
            let written = bound.clone();
            let guest_writes = collect_transform_feedback_writes(&state);
            (reads, bound, written, guest_writes)
        };
        Ok(Maxwell3dOp {
            pos,
            channel,
            reads,
            bound_attachments: bound,
            actually_written_attachments: written,
            guest_memory_writes: guest_writes,
            kind: Maxwell3dOpKind::DrawArrays {
                first_vertex,
                vertex_count,
                state,
            },
        })
    }

    fn decode_draw_indexed<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        let base = maxwell3d_reg::INDEX_BUFFER_BASE;
        let index_format_bytes: u8 = match self.regs.read(base.wrapping_add(4)) {
            0 => 1,
            1 => 2,
            2 => 4,
            _ => {
                return Err(MaxwellFrontError::InvalidEngineConfig(
                    "invalid Maxwell3D index buffer format",
                ));
            }
        };
        let first_index = self.regs.read(base.wrapping_add(5));
        let index_count = self.regs.read(base.wrapping_add(6));
        let topology = self.active_topology()?;
        self.push_draw_indexed(
            pos,
            channel,
            first_index,
            index_count,
            index_format_bytes,
            topology,
            out,
        )
    }

    /// Emits an indexed draw from the index buffer the registers name.
    #[expect(
        clippy::too_many_arguments,
        reason = "one parameter per value the caller already decoded"
    )]
    fn push_draw_indexed<O: Op3dOut>(
        &mut self,
        pos: WritePos,
        channel: ChannelHandle,
        first_index: u32,
        index_count: u32,
        index_format_bytes: u8,
        topology: u32,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        let base = maxwell3d_reg::INDEX_BUFFER_BASE;
        let start_va = combine_gpu_va_40(
            self.regs.read(base),
            self.regs.read(base.wrapping_add(1)),
            "maxwell3d_index_start",
        )?;
        let ib_len = if self.ampere_mode {
            // Turing/Ampere (`0xC597`/`0xC797`) removed `SET_INDEX_BUFFER_C/D` (`0x17D0`/`0x17D4`)
            // and replaced them with 40-bit `SET_INDEX_BUFFER_SIZE_A/B` at `0x0238`/`0x023C`
            // (`AMPERE_INDEX_BUFFER_SIZE_BASE = 0x008E`).
            let size_base = maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE;
            let size_hi = self.regs.read(size_base) & 0xFF;
            let size_lo = self.regs.read(size_base.wrapping_add(1));
            let native_size = u64::from(size_hi)
                .wrapping_shl(32)
                .wrapping_add(u64::from(size_lo));
            if native_size == 0 {
                // Zero-byte index buffer is empty/null on Tegra/Ampere hardware.
                return Ok(());
            }
            let max_len = super::MAX_GPU_VA_40_EXCLUSIVE.wrapping_sub(start_va.get());
            native_size.min(max_len)
        } else {
            let limit_va = combine_gpu_va_40(
                self.regs.read(base.wrapping_add(2)),
                self.regs.read(base.wrapping_add(3)),
                "maxwell3d_index_limit",
            )?;
            if limit_va < start_va {
                // Real Tegra/Maxwell hardware bounds-checks `addr <= limit` per index fetch;
                // a stale or zero limit smaller than `start` yields an empty/null index buffer
                // rather than aborting the draw (`AGENTS.md §0`).
                return Ok(());
            }
            limit_va
                .get()
                .wrapping_sub(start_va.get())
                .checked_add(1)
                .ok_or(MaxwellFrontError::InvalidEngineConfig(
                    "index buffer length overflow",
                ))?
        };
        let index_buffer =
            make_gpu_range("maxwell3d_index_buffer", start_va, ByteLen::new(ib_len))?;

        let draw = O::capture_draw_indexed(
            self,
            pos,
            channel,
            first_index,
            index_count,
            index_format_bytes,
            index_buffer,
            topology,
            1,
        )?;
        out.push_captured_draw(draw);
        Ok(())
    }

    fn decode_semaphore_report<O: Op3dOut>(
        &self,
        pos: WritePos,
        channel: ChannelHandle,
        query: u32,
        out: &mut O,
    ) -> Result<(), MaxwellFrontError> {
        let base = maxwell3d_reg::REPORT_SEMAPHORE_BASE;
        let addr = combine_gpu_va_40(
            self.regs.read(base),
            self.regs.read(base.wrapping_add(1)),
            "maxwell3d_semaphore",
        )?;
        let payload = self.regs.read(base.wrapping_add(2));
        let [operation, _, _, _] = (query & 0x3).to_le_bytes();
        let short_query = (query.wrapping_shr(28) & 1) != 0;
        let byte_len = if short_query {
            ByteLen::new(4)
        } else {
            ByteLen::new(16)
        };
        let range = make_gpu_range("maxwell3d_semaphore", addr, byte_len)?;
        let (reads, writes) = if O::IS_FAST_FRONT || self.fast_draw_capture {
            (Vec::new(), Vec::new())
        } else {
            match operation {
                1 => (vec![range], Vec::new()),
                0 | 2 => (Vec::new(), vec![range]),
                _ => (Vec::new(), Vec::new()),
            }
        };
        let report = Maxwell3dReport::from_query(query);
        out.push_semaphore_report(
            pos, channel, report, addr, payload, byte_len, operation, reads, writes,
        );
        Ok(())
    }

    fn decode_descriptor_pool(
        &self,
        base_reg: u16,
        label: &'static str,
    ) -> Result<Maxwell3dDescriptorPool, MaxwellFrontError> {
        Ok(Maxwell3dDescriptorPool {
            address: combine_gpu_va_40(
                self.regs.read(base_reg),
                self.regs.read(base_reg.wrapping_add(1)),
                label,
            )?,
            limit: self.regs.read(base_reg.wrapping_add(2)),
        })
    }

    fn decode_render_target_slots_into(
        &self,
        render_target_slots: &mut Vec<Option<Maxwell3dRenderTarget>>,
    ) -> Result<(), MaxwellFrontError> {
        let rt_ctrl = self.regs.read(maxwell3d_reg::RT_CONTROL);
        let raw_rt_count = usize::try_from(rt_ctrl & 0xF).unwrap_or(0);
        if raw_rt_count > NUM_RENDER_TARGETS {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "rt_control count > 8",
            ));
        }
        render_target_slots.clear();
        if render_target_slots.capacity() < raw_rt_count {
            render_target_slots.reserve(raw_rt_count);
        }
        let mut seen_slots = 0u8;
        for i in 0..raw_rt_count {
            let shift = 4_u32.wrapping_add(u32::try_from(i).unwrap_or(0).wrapping_mul(3));
            let [slot, _, _, _] = (rt_ctrl.wrapping_shr(shift) & 0x7).to_le_bytes();
            let bit = 1u8.wrapping_shl(u32::from(slot));
            if (seen_slots & bit) != 0 {
                return Err(MaxwellFrontError::InvalidEngineConfig(
                    "rt_control duplicate slot",
                ));
            }
            seen_slots |= bit;
            render_target_slots.push(self.decode_rt(slot)?);
        }
        Ok(())
    }

    /// Captures either a compact [`Front3dOp::DrawDelta`] or a full [`Front3dOp::DrawBase`] on
    /// `GPUFront`, keeping base tracking state permanently on `GPUFront` and treating recycled
    /// `Box<Maxwell3dDrawState>` allocations strictly as untagged free memory.
    #[expect(
        clippy::too_many_lines,
        reason = "keeps Base vs Delta decision and sparse diff atomic in one place"
    )]
    fn capture_front_draw(
        &mut self,
        kind: BackDrawKind,
        topology: u32,
        instance_count: u32,
    ) -> Result<Front3dOp, MaxwellFrontError> {
        let conditional = self.painting() == Painting::OnCondition;
        let cur_vs_gen = self.regs.vertex_stream_range_gen();
        let cur_blend_gen = self.regs.blend_state_gen();
        let cur_cull_bias_gen = self.regs.cull_bias_gen();
        let cur_vp_sc_gen = self.regs.viewport_scissor_gen();
        let cur_ds_gen = self.regs.depth_stencil_gen();
        let cur_shader_gen = self.regs.shader_programs_gen();
        let cur_shader_hash = self.regs.shader_programs_hash();
        let cur_vlayout_gen = self.regs.vertex_layout_gen();
        let cur_vlayout_hash = self.regs.vertex_layout_hash();
        let cur_pr_gen = self.regs.primitive_restart_gen();
        let cur_draw_hash = self.regs.draw_state_hash();

        let delta_gens = self.last_front_draw.as_ref().and_then(|last| {
            (last.draw_state_hash == cur_draw_hash && last.ampere_mode == self.ampere_mode).then(
                || {
                    (
                        last.vertex_stream_range_gen != cur_vs_gen,
                        last.blend_state_gen != cur_blend_gen,
                        last.cull_bias_gen != cur_cull_bias_gen,
                        last.viewport_scissor_gen != cur_vp_sc_gen,
                        last.depth_stencil_gen != cur_ds_gen,
                        last.shader_programs_gen != cur_shader_gen,
                        last.vertex_layout_gen != cur_vlayout_gen,
                        last.primitive_restart_gen != cur_pr_gen,
                    )
                },
            )
        });
        if let Some((
            vs_changed,
            blend_changed,
            cull_bias_changed,
            vp_sc_changed,
            ds_changed,
            shaders_changed,
            vlayout_changed,
            pr_changed,
        )) = delta_gens
        {
            let base_vertex = self
                .regs
                .read(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX)
                .cast_signed();
            let base_instance = self
                .regs
                .read(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX)
                .checked_add(self.draw_instance_offset)
                .ok_or(MaxwellFrontError::InvalidEngineConfig(
                    "base_instance overflow",
                ))?;

            let need_vs_decode = vs_changed || vlayout_changed;
            let mut new_vs_meta = None;
            if need_vs_decode {
                let mut vs_scratch = std::mem::take(&mut self.front_vs_scratch);
                let decode_res = self.decode_vertex_streams_into(&mut vs_scratch);
                if let Err(err) = decode_res {
                    self.front_vs_scratch = vs_scratch;
                    return Err(err);
                }
                let layout_matches = self.last_front_draw.as_ref().is_some_and(|last| {
                    vs_scratch.len() == last.vs_meta_len
                        && vs_scratch
                            .iter()
                            .zip(last.vs_meta.iter().take(last.vs_meta_len))
                            .all(|(s, &(i, st, inst, div))| {
                                s.index == i
                                    && s.stride == st
                                    && s.instanced == inst
                                    && s.divisor == div
                            })
                });
                if !layout_matches {
                    let mut vs_meta = [(0_u8, 0_u16, false, 0_u32); NUM_VERTEX_STREAMS];
                    let vs_meta_len = vs_scratch.len().min(NUM_VERTEX_STREAMS);
                    for (dst, s) in vs_meta
                        .iter_mut()
                        .zip(vs_scratch.iter().take(vs_meta_len))
                    {
                        *dst = (s.index, s.stride, s.instanced, s.divisor);
                    }
                    let layout_slice = vs_meta.get(..vs_meta_len).unwrap_or(&vs_meta);
                    let layout_hash = hash_of_layout(layout_slice, self.ampere_mode);
                    new_vs_meta = Some((vs_meta, vs_meta_len, layout_hash));
                }
                self.front_vs_scratch = vs_scratch;
            }

            let blend_update = if blend_changed {
                let color_mask_common = self.regs.read(maxwell3d_reg::COLOR_MASK_COMMON) != 0;
                Some((
                    color_mask_common,
                    self.decode_blend_states(color_mask_common),
                    self.decode_blend_color_bits(),
                ))
            } else {
                None
            };

            let cull_bias_update = if cull_bias_changed {
                Some((
                    self.regs.read(maxwell3d_reg::GL_CULL_TEST_ENABLED) != 0,
                    self.regs.read(maxwell3d_reg::GL_FRONT_FACE),
                    self.regs.read(maxwell3d_reg::GL_CULL_FACE),
                    Maxwell3dPolygonOffsetState {
                        point_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_POINT_ENABLE)
                            != 0,
                        line_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_LINE_ENABLE) != 0,
                        fill_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE) != 0,
                        slope_factor_bits: self.regs.read(maxwell3d_reg::SLOPE_SCALE_DEPTH_BIAS),
                        depth_bias_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS),
                        clamp_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS_CLAMP),
                    },
                ))
            } else {
                None
            };

            let vp_sc_update = if vp_sc_changed {
                let vp_base = maxwell3d_reg::VIEWPORT_BASE;
                let vp_xy = self.regs.read(vp_base);
                let vp_wh = self.regs.read(vp_base.wrapping_add(1));
                let vp_xf_base = maxwell3d_reg::VIEWPORT_TRANSFORM_BASE;
                Some((
                    low_u16(vp_xy),
                    high_u16(vp_xy),
                    low_u16(vp_wh),
                    high_u16(vp_wh),
                    self.regs.read(vp_base.wrapping_add(2)),
                    self.regs.read(vp_base.wrapping_add(3)),
                    [
                        self.regs.read(vp_xf_base),
                        self.regs.read(vp_xf_base.wrapping_add(1)),
                        self.regs.read(vp_xf_base.wrapping_add(2)),
                    ],
                    [
                        self.regs.read(vp_xf_base.wrapping_add(3)),
                        self.regs.read(vp_xf_base.wrapping_add(4)),
                        self.regs.read(vp_xf_base.wrapping_add(5)),
                    ],
                    self.decode_scissor0(),
                ))
            } else {
                None
            };

            let ds_update = if ds_changed {
                Some((self.decode_depth_state(), self.decode_stencil_state()))
            } else {
                None
            };

            let shader_update = if shaders_changed {
                if self.ampere_mode {
                    let addrs = self.decode_ampere_shader_addresses();
                    let mesh = self.decode_mesh_state(&addrs);
                    Some(([None; NUM_SHADER_STAGES], addrs, mesh))
                } else {
                    Some((
                        self.decode_shader_offsets(),
                        [None; NUM_SHADER_STAGES],
                        None,
                    ))
                }
            } else {
                None
            };

            let pr_update = if pr_changed {
                Some(Maxwell3dPrimitiveRestartState {
                    enable: self.regs.read(maxwell3d_reg::PRIMITIVE_RESTART_ENABLE) != 0,
                    index: self.regs.read(maxwell3d_reg::PRIMITIVE_RESTART_INDEX),
                })
            } else {
                None
            };

            let mut delta = self
                .draw_delta_pool
                .pop()
                .unwrap_or_else(|| Box::new(BackDrawDelta::empty()));
            if vlayout_changed {
                self.decode_vertex_attribs_into(&mut delta.vertex_attribs);
                delta.vertex_attribs_changed = true;
            } else {
                delta.vertex_attribs_changed = false;
            }

            let epoch_recompute = if let Some(last) = self.last_front_draw.as_ref() {
                let effective_layout_hash = new_vs_meta
                    .as_ref()
                    .map_or(last.layout_hash, |&(_, _, h)| h);
                if cur_shader_hash != last.shader_programs_hash
                    || cur_vlayout_hash != last.vertex_layout_hash
                    || effective_layout_hash != last.layout_hash
                {
                    let content =
                        cur_draw_hash ^ cur_shader_hash ^ cur_vlayout_hash ^ effective_layout_hash;
                    let number = self.draw_state_numbers.of(content);
                    Some(self.state_epoch_for(number))
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(ref mut last) = self.last_front_draw {
                if let Some((vs_meta, vs_meta_len, layout_hash)) = new_vs_meta {
                    last.vs_meta = vs_meta;
                    last.vs_meta_len = vs_meta_len;
                    last.layout_hash = layout_hash;
                }
                if let Some(new_epoch) = epoch_recompute {
                    last.state_epoch = new_epoch;
                }
                delta.gens = DrawStateGens {
                    draw_state_gen: last.draw_state_gen,
                    const_buffers_gen: self.const_buffers_gen,
                    vertex_stream_range_gen: cur_vs_gen,
                    blend_state_gen: cur_blend_gen,
                    cull_bias_gen: cur_cull_bias_gen,
                    viewport_scissor_gen: cur_vp_sc_gen,
                    depth_stencil_gen: cur_ds_gen,
                    shader_programs_gen: cur_shader_gen,
                    vertex_layout_gen: cur_vlayout_gen,
                    primitive_restart_gen: cur_pr_gen,
                    ampere_mode: self.ampere_mode,
                };
                delta.state_epoch = last.state_epoch;
                delta.kind = kind;
                delta.conditional = conditional;
                delta.topology = topology;
                delta.base_vertex = base_vertex;
                delta.base_instance = base_instance;
                delta.draw_instance_offset = self.draw_instance_offset;
                delta.instance_count = instance_count;
                if need_vs_decode {
                    delta.vertex_streams_changed = true;
                    std::mem::swap(&mut delta.vertex_streams, &mut self.front_vs_scratch);
                    last.vertex_stream_range_gen = cur_vs_gen;
                } else {
                    delta.vertex_streams_changed = false;
                }
                if vlayout_changed {
                    last.vertex_layout_gen = cur_vlayout_gen;
                    last.vertex_layout_hash = cur_vlayout_hash;
                }
                if let Some((shader_offsets, ampere_shader_addresses, mesh)) = shader_update {
                    delta.shaders_changed = true;
                    delta.shader_offsets = shader_offsets;
                    delta.ampere_shader_addresses = ampere_shader_addresses;
                    delta.mesh = mesh;
                    last.shader_programs_gen = cur_shader_gen;
                    last.shader_programs_hash = cur_shader_hash;
                } else {
                    delta.shaders_changed = false;
                }
                if let Some(primitive_restart) = pr_update {
                    delta.primitive_restart_changed = true;
                    delta.primitive_restart = primitive_restart;
                    last.primitive_restart_gen = cur_pr_gen;
                } else {
                    delta.primitive_restart_changed = false;
                }
                if let Some((color_mask_common, blend_states, blend_color_bits)) = blend_update {
                    delta.blend_changed = true;
                    delta.color_mask_common = color_mask_common;
                    delta.blend_states = blend_states;
                    delta.blend_color_bits = blend_color_bits;
                    last.blend_state_gen = cur_blend_gen;
                } else {
                    delta.blend_changed = false;
                }
                if let Some((cull_test_enable, front_face, cull_face, polygon_offset)) =
                    cull_bias_update
                {
                    delta.cull_bias_changed = true;
                    delta.cull_test_enable = cull_test_enable;
                    delta.front_face = front_face;
                    delta.cull_face = cull_face;
                    delta.polygon_offset = polygon_offset;
                    last.cull_bias_gen = cur_cull_bias_gen;
                } else {
                    delta.cull_bias_changed = false;
                }
                if let Some((
                    vp_x,
                    vp_w,
                    vp_y,
                    vp_h,
                    vp_near,
                    vp_far,
                    vp_scale,
                    vp_trans,
                    scissor,
                )) = vp_sc_update
                {
                    delta.viewport_scissor_changed = true;
                    delta.viewport_x = vp_x;
                    delta.viewport_width = vp_w;
                    delta.viewport_y = vp_y;
                    delta.viewport_height = vp_h;
                    delta.viewport_depth_near_bits = vp_near;
                    delta.viewport_depth_far_bits = vp_far;
                    delta.viewport_scale_bits = vp_scale;
                    delta.viewport_translate_bits = vp_trans;
                    delta.scissor = scissor;
                    last.viewport_scissor_gen = cur_vp_sc_gen;
                } else {
                    delta.viewport_scissor_changed = false;
                }
                if let Some((depth_state, stencil_state)) = ds_update {
                    delta.depth_stencil_changed = true;
                    delta.depth_state = depth_state;
                    delta.stencil_state = stencil_state;
                    last.depth_stencil_gen = cur_ds_gen;
                } else {
                    delta.depth_stencil_changed = false;
                }
                delta.const_buffer_updates.clear();
                if last.const_buffers_gen != self.const_buffers_gen {
                    let mut mask = self.const_buffers_dirty_mask;
                    self.const_buffers_dirty_mask = 0;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let stage_idx = bit / MAX_CONST_BUFFER_SLOTS;
                        let slot_idx = bit % MAX_CONST_BUFFER_SLOTS;
                        if let Some(cur) = self
                            .const_buffers
                            .get(stage_idx)
                            .and_then(|s| s.get(slot_idx))
                            && let Some(prev) = last
                                .const_buffers
                                .get_mut(stage_idx)
                                .and_then(|s| s.get_mut(slot_idx))
                            && cur != prev
                        {
                            *prev = *cur;
                            let stage_u8 = u8::try_from(stage_idx).unwrap_or(0);
                            let slot_u8 = u8::try_from(slot_idx).unwrap_or(0);
                            delta.const_buffer_updates.push((stage_u8, slot_u8, *cur));
                        }
                    }
                    last.const_buffers_gen = self.const_buffers_gen;
                }
                delta.root_table_updates.clear();
                if self.ampere_mode {
                    let cur_overall = self.native_root_tables.overall_gen();
                    if cur_overall != last.root_table_overall_gen {
                        last.root_table_overall_gen = cur_overall;
                        let cur_gens = self.native_root_tables.generations();
                        let cur_tables = self.native_root_tables.tables();
                        for (bank_idx, ((&cur_gen, last_gen), words)) in cur_gens
                            .iter()
                            .zip(last.root_table_gens.iter_mut())
                            .zip(cur_tables.iter())
                            .enumerate()
                        {
                            if cur_gen != *last_gen {
                                *last_gen = cur_gen;
                                let bank_u8 = u8::try_from(bank_idx).unwrap_or(0);
                                delta.root_table_updates.push(RootTableBankUpdate {
                                    bank_idx: bank_u8,
                                    generation: cur_gen,
                                    words: *words,
                                });
                            }
                        }
                    }
                }
                return Ok(Front3dOp::DrawDelta(delta));
            }
        }

        // Full base capture reusing a pooled `Box<BackDrawBase>` (and its inner state/ahead boxes)
        // when available so steady-state `DrawBase`s perform zero heap allocations and mutate
        // `pooled_base.state` directly in place (zero 6 KiB stack build / memmove / SEH unwind).
        let prev_fast = self.fast_draw_capture;
        self.fast_draw_capture = true;
        let mut base = if let Some(mut pooled_base) = self.draw_base_pool.pop() {
            let same_exec = self.exec_id != 0 && pooled_base.cached_exec_id == self.exec_id;
            let skip_cbufs = same_exec
                && self.const_buffers_gen != 0
                && pooled_base.cached_cbuf_gen == self.const_buffers_gen;
            let prev_stage_gens = if same_exec {
                Some(&pooled_base.cached_cbuf_stage_gens)
            } else {
                None
            };
            let cap_res = self.capture_draw_state_into_mut(
                topology,
                &mut pooled_base.state,
                true,
                skip_cbufs,
                prev_stage_gens,
            );
            self.fast_draw_capture = prev_fast;
            if let Err(err) = cap_res {
                pooled_base.cached_cbuf_gen = 0;
                pooled_base.cached_cbuf_stage_gens = [0; NUM_BIND_GROUP_STAGES];
                self.push_recycled_draw_base(pooled_base);
                return Err(err);
            }
            pooled_base.cached_exec_id = self.exec_id;
            pooled_base.cached_cbuf_gen = self.const_buffers_gen;
            pooled_base.cached_cbuf_stage_gens = self.const_buffers_stage_gens;
            pooled_base
        } else {
            let state_res = self.capture_draw_state_full_boxed(topology, true);
            self.fast_draw_capture = prev_fast;
            let state = state_res?;
            Box::new(BackDrawBase {
                gens: DrawStateGens {
                    draw_state_gen: 0,
                    const_buffers_gen: 0,
                    vertex_stream_range_gen: 0,
                    blend_state_gen: 0,
                    cull_bias_gen: 0,
                    viewport_scissor_gen: 0,
                    depth_stencil_gen: 0,
                    shader_programs_gen: 0,
                    vertex_layout_gen: 0,
                    primitive_restart_gen: 0,
                    ampere_mode: false,
                },
                state_epoch: 0,
                kind,
                conditional,
                state,
                cached_exec_id: self.exec_id,
                cached_cbuf_gen: self.const_buffers_gen,
                cached_cbuf_stage_gens: self.const_buffers_stage_gens,
                ahead: None,
            })
        };
        base.state.instance_count = instance_count;

        let final_draw_gen = self.regs.draw_state_gen();
        let gens = DrawStateGens {
            draw_state_gen: final_draw_gen,
            const_buffers_gen: self.const_buffers_gen,
            vertex_stream_range_gen: cur_vs_gen,
            blend_state_gen: cur_blend_gen,
            cull_bias_gen: cur_cull_bias_gen,
            viewport_scissor_gen: cur_vp_sc_gen,
            depth_stencil_gen: cur_ds_gen,
            shader_programs_gen: cur_shader_gen,
            vertex_layout_gen: cur_vlayout_gen,
            primitive_restart_gen: cur_pr_gen,
            ampere_mode: self.ampere_mode,
        };
        let mut vs_meta = [(0_u8, 0_u16, false, 0_u32); NUM_VERTEX_STREAMS];
        let vs_meta_len = base.state.vertex_streams.len().min(NUM_VERTEX_STREAMS);
        for (dst, s) in vs_meta
            .iter_mut()
            .zip(base.state.vertex_streams.iter().take(vs_meta_len))
        {
            *dst = (s.index, s.stride, s.instanced, s.divisor);
        }
        let layout = vs_meta.get(..vs_meta_len).unwrap_or(&vs_meta);
        let layout_hash = hash_of_layout(layout, self.ampere_mode);
        let content = cur_draw_hash ^ cur_shader_hash ^ cur_vlayout_hash ^ layout_hash;
        let number = self.draw_state_numbers.of(content);
        let state_epoch = self.state_epoch_for(number);
        let (root_table_gens, root_table_overall_gen) = if self.ampere_mode {
            (
                *self.native_root_tables.generations(),
                self.native_root_tables.overall_gen(),
            )
        } else {
            ([0_u64; NativeRootTables::COUNT], 0)
        };
        let dirty_cb_mask = self.const_buffers_dirty_mask;
        self.const_buffers_dirty_mask = 0;
        if let Some(ref mut last) = self.last_front_draw {
            last.draw_state_gen = final_draw_gen;
            last.draw_state_hash = cur_draw_hash;
            last.shader_programs_gen = cur_shader_gen;
            last.shader_programs_hash = cur_shader_hash;
            last.vertex_layout_gen = cur_vlayout_gen;
            last.vertex_layout_hash = cur_vlayout_hash;
            last.primitive_restart_gen = cur_pr_gen;
            last.layout_hash = layout_hash;
            last.state_epoch = state_epoch;
            last.vertex_stream_range_gen = cur_vs_gen;
            last.blend_state_gen = cur_blend_gen;
            last.cull_bias_gen = cur_cull_bias_gen;
            last.viewport_scissor_gen = cur_vp_sc_gen;
            last.depth_stencil_gen = cur_ds_gen;
            last.ampere_mode = self.ampere_mode;
            last.vs_meta_len = vs_meta_len;
            if let (Some(dst_m), Some(src_m)) =
                (last.vs_meta.get_mut(..vs_meta_len), vs_meta.get(..vs_meta_len))
            {
                dst_m.copy_from_slice(src_m);
            }
            if last.const_buffers_gen != self.const_buffers_gen {
                if dirty_cb_mask != 0 {
                    let mut mask = dirty_cb_mask;
                    while mask != 0 {
                        let bit = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        let stage_idx = bit / MAX_CONST_BUFFER_SLOTS;
                        let slot_idx = bit % MAX_CONST_BUFFER_SLOTS;
                        if let Some(src_slot) = self
                            .const_buffers
                            .get(stage_idx)
                            .and_then(|s| s.get(slot_idx))
                            && let Some(dst_slot) = last
                                .const_buffers
                                .get_mut(stage_idx)
                                .and_then(|s| s.get_mut(slot_idx))
                        {
                            *dst_slot = *src_slot;
                        }
                    }
                } else {
                    last.const_buffers = self.const_buffers;
                }
                last.const_buffers_gen = self.const_buffers_gen;
            }
            if self.ampere_mode && last.root_table_overall_gen != root_table_overall_gen {
                last.root_table_gens = root_table_gens;
                last.root_table_overall_gen = root_table_overall_gen;
            }
        } else {
            self.last_front_draw = Some(LastFrontDrawState {
                draw_state_gen: final_draw_gen,
                draw_state_hash: cur_draw_hash,
                shader_programs_gen: cur_shader_gen,
                shader_programs_hash: cur_shader_hash,
                vertex_layout_gen: cur_vlayout_gen,
                vertex_layout_hash: cur_vlayout_hash,
                primitive_restart_gen: cur_pr_gen,
                layout_hash,
                state_epoch,
                const_buffers_gen: self.const_buffers_gen,
                vertex_stream_range_gen: cur_vs_gen,
                blend_state_gen: cur_blend_gen,
                cull_bias_gen: cur_cull_bias_gen,
                viewport_scissor_gen: cur_vp_sc_gen,
                depth_stencil_gen: cur_ds_gen,
                ampere_mode: self.ampere_mode,
                vs_meta_len,
                vs_meta,
                const_buffers: self.const_buffers,
                root_table_gens,
                root_table_overall_gen,
            });
        }

        base.gens = gens;
        base.state_epoch = state_epoch;
        base.kind = kind;
        base.conditional = conditional;
        Ok(Front3dOp::DrawBase(base))
    }

    fn capture_draw_state_boxed(
        &mut self,
        topology: u32,
    ) -> Result<Box<Maxwell3dDrawState>, MaxwellFrontError> {
        let mut cur_draw_gen = self.regs.draw_state_gen();
        let cur_vs_gen = self.regs.vertex_stream_range_gen();
        let cur_blend_gen = self.regs.blend_state_gen();
        let cur_cull_bias_gen = self.regs.cull_bias_gen();
        let cur_vp_sc_gen = self.regs.viewport_scissor_gen();
        let cur_ds_gen = self.regs.depth_stencil_gen();
        let cur_shader_gen = self.regs.shader_programs_gen();
        let cur_vlayout_gen = self.regs.vertex_layout_gen();
        let cur_pr_gen = self.regs.primitive_restart_gen();
        let pooled = if self.fast_draw_capture {
            if let Some(mut cached) = self.cached_draw_state.take() {
                if cached.draw_state_gen == cur_draw_gen
                    && cached.shader_programs_gen == cur_shader_gen
                    && cached.vertex_layout_gen == cur_vlayout_gen
                    && cached.primitive_restart_gen == cur_pr_gen
                    && cached.ampere_mode == self.ampere_mode
                {
                    let base_vertex = self
                        .regs
                        .read(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX)
                        .cast_signed();
                    let base_instance = self
                        .regs
                        .read(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX)
                        .checked_add(self.draw_instance_offset)
                        .ok_or(MaxwellFrontError::InvalidEngineConfig(
                            "base_instance overflow",
                        ))?;
                    cached.state.topology = topology;
                    cached.state.base_vertex = base_vertex;
                    cached.state.base_instance = base_instance;
                    cached.state.draw_instance_offset = self.draw_instance_offset;
                    cached.state.instance_count = 1;
                    if cached.vertex_stream_range_gen != cur_vs_gen {
                        let mut prev_meta = [(0u8, 0u16, false, 0u32); NUM_VERTEX_STREAMS];
                        let prev_len = cached.state.vertex_streams.len().min(NUM_VERTEX_STREAMS);
                        for (dst, s) in prev_meta
                            .iter_mut()
                            .zip(cached.state.vertex_streams.iter().take(prev_len))
                        {
                            *dst = (s.index, s.stride, s.instanced, s.divisor);
                        }
                        self.decode_vertex_streams_into(&mut cached.state.vertex_streams)?;
                        let same_layout = cached.state.vertex_streams.len() == prev_len
                            && cached
                                .state
                                .vertex_streams
                                .iter()
                                .zip(prev_meta.iter().take(prev_len))
                                .all(|(s, &(i, st, inst, div))| {
                                    s.index == i
                                        && s.stride == st
                                        && s.instanced == inst
                                        && s.divisor == div
                                });
                        if !same_layout {
                            self.regs.bump_draw_state_gen();
                            cur_draw_gen = self.regs.draw_state_gen();
                        }
                    }
                    if cached.blend_state_gen != cur_blend_gen {
                        let color_mask_common =
                            self.regs.read(maxwell3d_reg::COLOR_MASK_COMMON) != 0;
                        let blend_states = self.decode_blend_states(color_mask_common);
                        cached.state.color_mask_common = color_mask_common;
                        cached.state.blend_state = blend_states[0];
                        cached.state.blend_states = blend_states;
                        cached.state.blend_color_bits = self.decode_blend_color_bits();
                    }
                    if cached.cull_bias_gen != cur_cull_bias_gen {
                        cached.state.cull_test_enable =
                            self.regs.read(maxwell3d_reg::GL_CULL_TEST_ENABLED) != 0;
                        cached.state.front_face = self.regs.read(maxwell3d_reg::GL_FRONT_FACE);
                        cached.state.cull_face = self.regs.read(maxwell3d_reg::GL_CULL_FACE);
                        cached.state.polygon_offset = Maxwell3dPolygonOffsetState {
                            point_enable: self
                                .regs
                                .read(maxwell3d_reg::POLYGON_OFFSET_POINT_ENABLE)
                                != 0,
                            line_enable: self
                                .regs
                                .read(maxwell3d_reg::POLYGON_OFFSET_LINE_ENABLE)
                                != 0,
                            fill_enable: self
                                .regs
                                .read(maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE)
                                != 0,
                            slope_factor_bits: self
                                .regs
                                .read(maxwell3d_reg::SLOPE_SCALE_DEPTH_BIAS),
                            depth_bias_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS),
                            clamp_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS_CLAMP),
                        };
                    }
                    if cached.viewport_scissor_gen != cur_vp_sc_gen {
                        let vp_base = maxwell3d_reg::VIEWPORT_BASE;
                        let vp_xy = self.regs.read(vp_base);
                        let vp_wh = self.regs.read(vp_base.wrapping_add(1));
                        cached.state.viewport.x = low_u16(vp_xy);
                        cached.state.viewport.width = high_u16(vp_xy);
                        cached.state.viewport.y = low_u16(vp_wh);
                        cached.state.viewport.height = high_u16(vp_wh);
                        cached.state.viewport.depth_near_bits =
                            self.regs.read(vp_base.wrapping_add(2));
                        cached.state.viewport.depth_far_bits =
                            self.regs.read(vp_base.wrapping_add(3));
                        let vp_xf_base = maxwell3d_reg::VIEWPORT_TRANSFORM_BASE;
                        cached.state.viewport_scale_bits = [
                            self.regs.read(vp_xf_base),
                            self.regs.read(vp_xf_base.wrapping_add(1)),
                            self.regs.read(vp_xf_base.wrapping_add(2)),
                        ];
                        cached.state.viewport_translate_bits = [
                            self.regs.read(vp_xf_base.wrapping_add(3)),
                            self.regs.read(vp_xf_base.wrapping_add(4)),
                            self.regs.read(vp_xf_base.wrapping_add(5)),
                        ];
                        cached.state.scissor = self.decode_scissor0();
                    }
                    if cached.depth_stencil_gen != cur_ds_gen {
                        cached.state.depth_state = self.decode_depth_state();
                        let st = self.decode_stencil_state();
                        cached.state.stencil_enable = st.enable;
                        cached.state.stencil_state = st;
                    }
                    if cached.const_buffers_gen != self.const_buffers_gen {
                        *cached.state.const_buffers = self.const_buffers;
                    }
                    if self.ampere_mode {
                        let rt_box = cached.state.native_root_tables.get_or_insert_with(|| {
                            self.root_tables_pool
                                .take()
                                .unwrap_or_else(|| Box::new(NativeRootTables::new()))
                        });
                        rt_box.sync_from(&self.native_root_tables);
                    }
                    self.in_flight_fast_draw_count =
                        self.in_flight_fast_draw_count.saturating_add(1);
                    self.in_flight_fast_draw = if self.in_flight_fast_draw_count == 1 {
                        Some(DrawStateGens {
                            draw_state_gen: cur_draw_gen,
                            const_buffers_gen: self.const_buffers_gen,
                            vertex_stream_range_gen: cur_vs_gen,
                            blend_state_gen: cur_blend_gen,
                            cull_bias_gen: cur_cull_bias_gen,
                            viewport_scissor_gen: cur_vp_sc_gen,
                            depth_stencil_gen: cur_ds_gen,
                            shader_programs_gen: cur_shader_gen,
                            vertex_layout_gen: cur_vlayout_gen,
                            primitive_restart_gen: cur_pr_gen,
                            ampere_mode: self.ampere_mode,
                        })
                    } else {
                        None
                    };
                    return Ok(cached.state);
                }
                Some(cached.state)
            } else {
                self.draw_state_pool.pop()
            }
        } else {
            self.draw_state_pool
                .pop()
                .or_else(|| self.cached_draw_state.take().map(|c| c.state))
        };
        let out_box = self.capture_draw_state_into_pooled(topology, pooled, false)?;
        if self.fast_draw_capture {
            self.in_flight_fast_draw_count = self.in_flight_fast_draw_count.saturating_add(1);
            self.in_flight_fast_draw = if self.in_flight_fast_draw_count == 1 {
                Some(DrawStateGens {
                    draw_state_gen: cur_draw_gen,
                    const_buffers_gen: self.const_buffers_gen,
                    vertex_stream_range_gen: cur_vs_gen,
                    blend_state_gen: cur_blend_gen,
                    cull_bias_gen: cur_cull_bias_gen,
                    viewport_scissor_gen: cur_vp_sc_gen,
                    depth_stencil_gen: cur_ds_gen,
                    shader_programs_gen: cur_shader_gen,
                    vertex_layout_gen: cur_vlayout_gen,
                    primitive_restart_gen: cur_pr_gen,
                    ampere_mode: self.ampere_mode,
                })
            } else {
                None
            };
        }
        Ok(out_box)
    }

    fn capture_draw_state_full_boxed(
        &mut self,
        topology: u32,
        untagged_pool: bool,
    ) -> Result<Box<Maxwell3dDrawState>, MaxwellFrontError> {
        let pooled = self.draw_state_pool.pop();
        self.capture_draw_state_into_pooled(topology, pooled, untagged_pool)
    }

    #[expect(
        clippy::too_many_lines,
        reason = "writes the full draw state directly into dst in place without a 6 KiB stack copy"
    )]
    fn capture_draw_state_into_mut(
        &mut self,
        topology: u32,
        dst: &mut Maxwell3dDrawState,
        untagged_pool: bool,
        skip_const_buffers: bool,
        cached_cbuf_stage_gens: Option<&[u64; NUM_BIND_GROUP_STAGES]>,
    ) -> Result<(), MaxwellFrontError> {
        let base_instance = self
            .regs
            .read(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX)
            .checked_add(self.draw_instance_offset)
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "base_instance overflow",
            ))?;
        self.decode_render_target_slots_into(&mut dst.render_target_slots)?;
        dst.render_targets.clear();
        if !self.fast_draw_capture {
            dst.render_targets
                .extend(dst.render_target_slots.iter().flatten().copied());
        }
        dst.zeta = self.decode_zeta(false)?;
        self.decode_vertex_streams_into(&mut dst.vertex_streams)?;
        dst.vertex_buffers.clear();
        if !self.fast_draw_capture {
            dst.vertex_buffers
                .extend(dst.vertex_streams.iter().map(|s| s.range));
        }
        self.decode_vertex_attribs_into(&mut dst.vertex_attribs);
        dst.tic_pool =
            self.decode_descriptor_pool(maxwell3d_reg::TEX_HEADER_BASE, "maxwell3d_tic_pool")?;
        dst.tsc_pool =
            self.decode_descriptor_pool(maxwell3d_reg::TEX_SAMPLER_BASE, "maxwell3d_tsc_pool")?;
        if self.ampere_mode {
            let rt_box = dst.native_root_tables.get_or_insert_with(|| {
                self.root_tables_pool
                    .take()
                    .unwrap_or_else(|| Box::new(NativeRootTables::new()))
            });
            if untagged_pool {
                (*rt_box).sync_from_exec(&self.native_root_tables, self.exec_id);
            } else {
                (*rt_box).sync_from(&self.native_root_tables);
            }
            dst.program_region = GpuVAddr::ZERO;
            dst.ampere_shader_addresses = self.decode_ampere_shader_addresses();
        } else {
            if let Some(rt_box) = dst.native_root_tables.take() {
                self.root_tables_pool = Some(rt_box);
            }
            dst.program_region = combine_gpu_va_40(
                self.regs.read(maxwell3d_reg::PROGRAM_REGION_BASE),
                self.regs
                    .read(maxwell3d_reg::PROGRAM_REGION_BASE.wrapping_add(1)),
                "maxwell3d_program_region",
            )?;
            dst.ampere_shader_addresses = [None; NUM_SHADER_STAGES];
        }
        let prev_tfb_box = dst.transform_feedback.take();
        dst.transform_feedback = self.decode_transform_feedback(prev_tfb_box)?;

        let vp_base = maxwell3d_reg::VIEWPORT_BASE;
        let vp_xy = self.regs.read(vp_base);
        let vp_wh = self.regs.read(vp_base.wrapping_add(1));
        dst.viewport = Maxwell3dViewport {
            x: low_u16(vp_xy),
            width: high_u16(vp_xy),
            y: low_u16(vp_wh),
            height: high_u16(vp_wh),
            depth_near_bits: self.regs.read(vp_base.wrapping_add(2)),
            depth_far_bits: self.regs.read(vp_base.wrapping_add(3)),
            clip_control: Maxwell3dViewportClipControl::from_raw(
                self.regs.read(maxwell3d_reg::VIEWPORT_CLIP_CONTROL),
            ),
        };
        let vp_xf_base = maxwell3d_reg::VIEWPORT_TRANSFORM_BASE;
        dst.viewport_scale_bits = [
            self.regs.read(vp_xf_base),
            self.regs.read(vp_xf_base.wrapping_add(1)),
            self.regs.read(vp_xf_base.wrapping_add(2)),
        ];
        dst.viewport_translate_bits = [
            self.regs.read(vp_xf_base.wrapping_add(3)),
            self.regs.read(vp_xf_base.wrapping_add(4)),
            self.regs.read(vp_xf_base.wrapping_add(5)),
        ];
        dst.viewport_swizzle_raw = self.regs.read(vp_xf_base.wrapping_add(6));
        dst.viewport_scale_offset_enable =
            self.regs.read(maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED) != 0;
        dst.depth_mode_minus_one_to_one = self.regs.read(maxwell3d_reg::DEPTH_MODE) == 0;
        dst.scissor = self.decode_scissor0();
        dst.depth_state = self.decode_depth_state();
        dst.alpha_test = self.decode_alpha_test_state();
        let color_mask_common = self.regs.read(maxwell3d_reg::COLOR_MASK_COMMON) != 0;
        dst.color_mask_common = color_mask_common;
        let blend_states = self.decode_blend_states(color_mask_common);
        dst.blend_state = blend_states[0];
        dst.blend_states = blend_states;
        dst.blend_color_bits = self.decode_blend_color_bits();
        dst.shader_offsets = self.decode_shader_offsets();
        dst.topology = topology;
        for (i, slot) in dst.attribute_skip_mask.iter_mut().enumerate() {
            let word = u16::try_from(i).unwrap_or(0);
            *slot = self.regs.read(
                maxwell3d_reg::POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK_BASE.wrapping_add(word),
            );
        }
        if !skip_const_buffers {
            if let Some(prev_gens) = cached_cbuf_stage_gens {
                for (stage_idx, ((dst_stage, src_stage), (&prev_g, &cur_g))) in dst
                    .const_buffers
                    .iter_mut()
                    .zip(self.const_buffers.iter())
                    .zip(prev_gens.iter().zip(self.const_buffers_stage_gens.iter()))
                    .enumerate()
                {
                    let _ = stage_idx;
                    if prev_g != cur_g || cur_g == 0 {
                        *dst_stage = *src_stage;
                    }
                }
            } else {
                *dst.const_buffers = self.const_buffers;
            }
        }
        dst.base_vertex = self
            .regs
            .read(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX)
            .cast_signed();
        dst.base_instance = base_instance;
        dst.draw_instance_offset = self.draw_instance_offset;
        dst.instance_count = 1;
        dst.cull_test_enable = self.regs.read(maxwell3d_reg::GL_CULL_TEST_ENABLED) != 0;
        dst.front_face = self.regs.read(maxwell3d_reg::GL_FRONT_FACE);
        dst.cull_face = self.regs.read(maxwell3d_reg::GL_CULL_FACE);
        let stencil_state = self.decode_stencil_state();
        dst.stencil_enable = stencil_state.enable;
        dst.stencil_state = stencil_state;
        dst.bindless_texture_cb_slot = self
            .regs
            .read(maxwell3d_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT);
        dst.sampler_binding = self.regs.read(maxwell3d_reg::SAMPLER_BINDING);
        dst.window_origin = self.decode_window_origin();
        dst.surface_clip = self.decode_surface_clip();
        dst.framebuffer_srgb = self.regs.read(maxwell3d_reg::FRAMEBUFFER_SRGB) != 0;
        dst.point_size_bits = self.regs.read(maxwell3d_reg::POINT_SIZE);
        dst.point_size_program_enable =
            (self.regs.read(maxwell3d_reg::POINT_SIZE_ATTRIBUTE) & 1) != 0;
        dst.point_sprite_enable = self.regs.read(maxwell3d_reg::POINT_SPRITE_ENABLE) != 0;
        dst.point_sprite_origin_top = ((self.regs.read(maxwell3d_reg::POINT_SPRITE) >> 2) & 1) != 0;
        dst.rasterize_enable = self.regs.read(maxwell3d_reg::RASTERIZE_ENABLE) != 0;
        dst.polygon_mode_front = self.regs.read(maxwell3d_reg::POLYGON_MODE_FRONT);
        dst.polygon_mode_back = self.regs.read(maxwell3d_reg::POLYGON_MODE_BACK);
        dst.polygon_offset = Maxwell3dPolygonOffsetState {
            point_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_POINT_ENABLE) != 0,
            line_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_LINE_ENABLE) != 0,
            fill_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE) != 0,
            slope_factor_bits: self.regs.read(maxwell3d_reg::SLOPE_SCALE_DEPTH_BIAS),
            depth_bias_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS),
            clamp_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS_CLAMP),
        };
        dst.primitive_restart = Maxwell3dPrimitiveRestartState {
            enable: self.regs.read(maxwell3d_reg::PRIMITIVE_RESTART_ENABLE) != 0,
            index: self.regs.read(maxwell3d_reg::PRIMITIVE_RESTART_INDEX),
        };
        dst.patch_vertices = self.regs.read(maxwell3d_reg::PATCH_VERTICES);
        dst.mandated_early_z = self.regs.read(maxwell3d_reg::MANDATED_EARLY_Z) != 0;
        dst.user_clip_enable = self.user_clip_enable();
        dst.user_clip_op = pack_user_clip_op_mask(self.user_clip_op());
        dst.anti_alias_samples_mode_raw = self.regs.read(maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE);
        dst.alpha_to_coverage = (self.regs.read(maxwell3d_reg::ANTI_ALIAS_ALPHA_CONTROL) & 1) != 0;
        dst.logic_op = Maxwell3dLogicOpState {
            enable: self.regs.read(maxwell3d_reg::LOGIC_OP_ENABLE) != 0,
            op: self.regs.read(maxwell3d_reg::LOGIC_OP_FUNC),
        };
        dst.is_ampere_shader = self.ampere_mode;
        dst.mesh = self.decode_mesh_state(&dst.ampere_shader_addresses);
        Ok(())
    }

    fn capture_draw_state_into_pooled(
        &mut self,
        topology: u32,
        mut pooled: Option<Box<Maxwell3dDrawState>>,
        untagged_pool: bool,
    ) -> Result<Box<Maxwell3dDrawState>, MaxwellFrontError> {
        let (
            render_target_slots,
            render_targets,
            vertex_streams,
            vertex_buffers,
            vertex_attribs,
            prev_rt_box,
            prev_tfb_box,
        ) = if let Some(ref mut s) = pooled {
            (
                std::mem::take(&mut s.render_target_slots),
                std::mem::take(&mut s.render_targets),
                std::mem::take(&mut s.vertex_streams),
                std::mem::take(&mut s.vertex_buffers),
                std::mem::take(&mut s.vertex_attribs),
                s.native_root_tables.take(),
                s.transform_feedback.take(),
            )
        } else {
            (
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                None,
                None,
            )
        };
        let next = self.capture_draw_state_value(
            topology,
            render_target_slots,
            render_targets,
            vertex_streams,
            vertex_buffers,
            vertex_attribs,
            prev_rt_box,
            prev_tfb_box,
            untagged_pool,
        )?;
        let out_box = if let Some(mut boxed) = pooled {
            *boxed = next;
            boxed
        } else {
            Box::new(next)
        };
        Ok(out_box)
    }

    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "captures the full draw state in register order reusing caller Vec/Box scratch"
    )]
    fn capture_draw_state_value(
        &mut self,
        topology: u32,
        mut render_target_slots: Vec<Option<Maxwell3dRenderTarget>>,
        mut render_targets: Vec<Maxwell3dRenderTarget>,
        mut vertex_streams: Vec<Maxwell3dVertexStream>,
        mut vertex_buffers: Vec<GpuVAddrRange>,
        mut vertex_attribs: Vec<Maxwell3dVertexAttrib>,
        prev_rt_box: Option<Box<NativeRootTables>>,
        prev_tfb_box: Option<Box<Maxwell3dTransformFeedback>>,
        untagged_pool: bool,
    ) -> Result<Maxwell3dDrawState, MaxwellFrontError> {
        self.decode_render_target_slots_into(&mut render_target_slots)?;
        render_targets.clear();
        if !self.fast_draw_capture {
            render_targets.extend(render_target_slots.iter().flatten().copied());
        }

        let zeta = self.decode_zeta(false)?;
        let vp_base = maxwell3d_reg::VIEWPORT_BASE;
        let vp_xy = self.regs.read(vp_base);
        let vp_wh = self.regs.read(vp_base.wrapping_add(1));
        let viewport = Maxwell3dViewport {
            x: low_u16(vp_xy),
            width: high_u16(vp_xy),
            y: low_u16(vp_wh),
            height: high_u16(vp_wh),
            depth_near_bits: self.regs.read(vp_base.wrapping_add(2)),
            depth_far_bits: self.regs.read(vp_base.wrapping_add(3)),
            clip_control: Maxwell3dViewportClipControl::from_raw(
                self.regs.read(maxwell3d_reg::VIEWPORT_CLIP_CONTROL),
            ),
        };

        let vp_xf_base = maxwell3d_reg::VIEWPORT_TRANSFORM_BASE;
        let viewport_scale_bits = [
            self.regs.read(vp_xf_base),
            self.regs.read(vp_xf_base.wrapping_add(1)),
            self.regs.read(vp_xf_base.wrapping_add(2)),
        ];
        let viewport_translate_bits = [
            self.regs.read(vp_xf_base.wrapping_add(3)),
            self.regs.read(vp_xf_base.wrapping_add(4)),
            self.regs.read(vp_xf_base.wrapping_add(5)),
        ];
        let viewport_swizzle_raw = self.regs.read(vp_xf_base.wrapping_add(6));
        let viewport_scale_offset_enable =
            self.regs.read(maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED) != 0;
        let depth_mode_minus_one_to_one = self.regs.read(maxwell3d_reg::DEPTH_MODE) == 0;
        let scissor = self.decode_scissor0();
        let depth_state = self.decode_depth_state();
        let alpha_test = self.decode_alpha_test_state();
        let color_mask_common = self.regs.read(maxwell3d_reg::COLOR_MASK_COMMON) != 0;
        let blend_states = self.decode_blend_states(color_mask_common);
        let blend_state = blend_states[0];
        let blend_color_bits = self.decode_blend_color_bits();
        self.decode_vertex_streams_into(&mut vertex_streams)?;
        vertex_buffers.clear();
        if !self.fast_draw_capture {
            vertex_buffers.extend(vertex_streams.iter().map(|s| s.range));
        }
        self.decode_vertex_attribs_into(&mut vertex_attribs);
        let header_pool =
            self.decode_descriptor_pool(maxwell3d_reg::TEX_HEADER_BASE, "maxwell3d_tic_pool")?;
        let sampler_pool =
            self.decode_descriptor_pool(maxwell3d_reg::TEX_SAMPLER_BASE, "maxwell3d_tsc_pool")?;
        let (program_region, ampere_shader_addresses, native_root_tables) = if self.ampere_mode {
            let mut rt_box = prev_rt_box
                .or_else(|| self.root_tables_pool.take())
                .unwrap_or_else(|| Box::new(NativeRootTables::new()));
            if untagged_pool {
                (*rt_box).copy_from(&self.native_root_tables);
            } else {
                (*rt_box).sync_from(&self.native_root_tables);
            }
            (
                GpuVAddr::ZERO,
                self.decode_ampere_shader_addresses(),
                Some(rt_box),
            )
        } else {
            if let Some(rt_box) = prev_rt_box {
                self.root_tables_pool = Some(rt_box);
            }
            let pr = combine_gpu_va_40(
                self.regs.read(maxwell3d_reg::PROGRAM_REGION_BASE),
                self.regs
                    .read(maxwell3d_reg::PROGRAM_REGION_BASE.wrapping_add(1)),
                "maxwell3d_program_region",
            )?;
            (pr, [None; NUM_SHADER_STAGES], None)
        };
        let shader_offsets = self.decode_shader_offsets();

        let base_vertex = self
            .regs
            .read(maxwell3d_reg::GLOBAL_BASE_VERTEX_INDEX)
            .cast_signed();
        let base_instance = self
            .regs
            .read(maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX)
            .checked_add(self.draw_instance_offset)
            .ok_or(MaxwellFrontError::InvalidEngineConfig(
                "base_instance overflow",
            ))?;
        let cull_test_enable = self.regs.read(maxwell3d_reg::GL_CULL_TEST_ENABLED) != 0;
        let front_face = self.regs.read(maxwell3d_reg::GL_FRONT_FACE);
        let cull_face = self.regs.read(maxwell3d_reg::GL_CULL_FACE);
        let stencil_state = self.decode_stencil_state();
        let stencil_enable = stencil_state.enable;
        let bindless_texture_cb_slot = self
            .regs
            .read(maxwell3d_reg::BINDLESS_TEXTURE_CONST_BUFFER_SLOT);
        let sampler_binding = self.regs.read(maxwell3d_reg::SAMPLER_BINDING);

        let transform_feedback = self.decode_transform_feedback(prev_tfb_box)?;

        let next = Maxwell3dDrawState {
            topology,
            render_targets,
            render_target_slots,
            zeta,
            viewport,
            viewport_scale_bits,
            viewport_translate_bits,
            viewport_swizzle_raw,
            attribute_skip_mask: std::array::from_fn(|i| {
                let word = u16::try_from(i).unwrap_or(0);
                self.regs.read(
                    maxwell3d_reg::POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK_BASE.wrapping_add(word),
                )
            }),
            viewport_scale_offset_enable,
            depth_mode_minus_one_to_one,
            scissor,
            depth_state,
            alpha_test,
            blend_state,
            blend_states,
            blend_color_bits,
            vertex_buffers,
            vertex_streams,
            vertex_attribs,
            const_buffers: Box::new(self.const_buffers),
            tic_pool: header_pool,
            tsc_pool: sampler_pool,
            program_region,
            shader_offsets,
            base_vertex,
            base_instance,
            draw_instance_offset: self.draw_instance_offset,
            instance_count: 1,
            cull_test_enable,
            front_face,
            cull_face,
            stencil_enable,
            stencil_state,
            color_mask_common,
            bindless_texture_cb_slot,
            sampler_binding,
            window_origin: self.decode_window_origin(),
            surface_clip: self.decode_surface_clip(),
            framebuffer_srgb: self.regs.read(maxwell3d_reg::FRAMEBUFFER_SRGB) != 0,
            point_size_bits: self.regs.read(maxwell3d_reg::POINT_SIZE),
            point_size_program_enable: (self.regs.read(maxwell3d_reg::POINT_SIZE_ATTRIBUTE) & 1)
                != 0,
            point_sprite_enable: self.regs.read(maxwell3d_reg::POINT_SPRITE_ENABLE) != 0,
            point_sprite_origin_top: ((self.regs.read(maxwell3d_reg::POINT_SPRITE) >> 2) & 1) != 0,
            rasterize_enable: self.regs.read(maxwell3d_reg::RASTERIZE_ENABLE) != 0,
            polygon_mode_front: self.regs.read(maxwell3d_reg::POLYGON_MODE_FRONT),
            polygon_mode_back: self.regs.read(maxwell3d_reg::POLYGON_MODE_BACK),
            polygon_offset: Maxwell3dPolygonOffsetState {
                point_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_POINT_ENABLE) != 0,
                line_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_LINE_ENABLE) != 0,
                fill_enable: self.regs.read(maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE) != 0,
                slope_factor_bits: self.regs.read(maxwell3d_reg::SLOPE_SCALE_DEPTH_BIAS),
                depth_bias_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS),
                clamp_bits: self.regs.read(maxwell3d_reg::DEPTH_BIAS_CLAMP),
            },
            primitive_restart: Maxwell3dPrimitiveRestartState {
                enable: self.regs.read(maxwell3d_reg::PRIMITIVE_RESTART_ENABLE) != 0,
                index: self.regs.read(maxwell3d_reg::PRIMITIVE_RESTART_INDEX),
            },
            patch_vertices: self.regs.read(maxwell3d_reg::PATCH_VERTICES),
            mandated_early_z: self.regs.read(maxwell3d_reg::MANDATED_EARLY_Z) != 0,
            user_clip_enable: self.user_clip_enable(),
            user_clip_op: pack_user_clip_op_mask(self.user_clip_op()),
            anti_alias_samples_mode_raw: self.regs.read(maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE),
            alpha_to_coverage: (self.regs.read(maxwell3d_reg::ANTI_ALIAS_ALPHA_CONTROL) & 1) != 0,
            logic_op: Maxwell3dLogicOpState {
                enable: self.regs.read(maxwell3d_reg::LOGIC_OP_ENABLE) != 0,
                op: self.regs.read(maxwell3d_reg::LOGIC_OP_FUNC),
            },
            is_ampere_shader: self.ampere_mode,
            ampere_shader_addresses,
            mesh: self.decode_mesh_state(&ampere_shader_addresses),
            native_root_tables,
            transform_feedback,
        };
        Ok(next)
    }

    fn decode_transform_feedback(
        &self,
        prev: Option<Box<Maxwell3dTransformFeedback>>,
    ) -> Result<Option<Box<Maxwell3dTransformFeedback>>, MaxwellFrontError> {
        if self.regs.read(maxwell3d_reg::TRANSFORM_FEEDBACK_ENABLE) == 0 {
            return Ok(None);
        }
        let mut tfb = prev.unwrap_or_else(|| Box::new(Maxwell3dTransformFeedback::default()));
        for i in 0..NUM_TRANSFORM_FEEDBACK_BUFFERS {
            let idx_u16 = u16::try_from(i).unwrap_or(0);
            let buf_base = maxwell3d_reg::TRANSFORM_FEEDBACK_BUFFER_BASE.wrapping_add(
                idx_u16.wrapping_mul(maxwell3d_reg::TRANSFORM_FEEDBACK_BUFFER_STRIDE),
            );
            let enable = self.regs.read(buf_base) != 0;
            let raw_size = self.regs.read(buf_base.wrapping_add(3));
            let buffer = if enable && raw_size > 0 {
                let address = combine_gpu_va_40(
                    self.regs.read(buf_base.wrapping_add(1)),
                    self.regs.read(buf_base.wrapping_add(2)),
                    "maxwell3d_transform_feedback_buffer",
                )?;
                let start_offset = self.regs.read(buf_base.wrapping_add(4));
                Maxwell3dTransformFeedbackBuffer {
                    enable: true,
                    address,
                    size: raw_size,
                    start_offset,
                }
            } else {
                Maxwell3dTransformFeedbackBuffer::default()
            };
            if let Some(dst) = tfb.buffers.get_mut(i) {
                *dst = buffer;
            }

            let ctrl_base = maxwell3d_reg::TRANSFORM_FEEDBACK_CONTROL_BASE.wrapping_add(
                idx_u16.wrapping_mul(maxwell3d_reg::TRANSFORM_FEEDBACK_CONTROL_STRIDE),
            );
            let control = Maxwell3dTransformFeedbackControl {
                stream: self.regs.read(ctrl_base),
                varying_count: self.regs.read(ctrl_base.wrapping_add(1)),
                stride: self.regs.read(ctrl_base.wrapping_add(2)),
            };
            if let Some(dst) = tfb.controls.get_mut(i) {
                *dst = control;
            }

            let layout_base = maxwell3d_reg::STREAM_OUT_LAYOUT_BASE
                .wrapping_add(idx_u16.wrapping_mul(maxwell3d_reg::STREAM_OUT_LAYOUT_STRIDE));
            if let Some(dst_words) = tfb.layout.get_mut(i) {
                for (w, dst) in dst_words.iter_mut().enumerate() {
                    let w_u16 = u16::try_from(w).unwrap_or(0);
                    *dst = self.regs.read(layout_base.wrapping_add(w_u16));
                }
            }
        }
        Ok(Some(tfb))
    }

    fn decode_stencil_state(&self) -> Maxwell3dStencilState {
        let enable = self.regs.read(maxwell3d_reg::STENCIL_ENABLE) != 0;
        let two_side_enable = self.regs.read(maxwell3d_reg::STENCIL_TWO_SIDE_ENABLE) != 0;
        let front = Maxwell3dStencilFaceState {
            op_fail: self.regs.read(maxwell3d_reg::STENCIL_FRONT_OP_FAIL),
            op_zfail: self.regs.read(maxwell3d_reg::STENCIL_FRONT_OP_ZFAIL),
            op_zpass: self.regs.read(maxwell3d_reg::STENCIL_FRONT_OP_ZPASS),
            func: self.regs.read(maxwell3d_reg::STENCIL_FRONT_OP_FUNC),
            reference: self.regs.read(maxwell3d_reg::STENCIL_FRONT_REF),
            func_mask: self.regs.read(maxwell3d_reg::STENCIL_FRONT_FUNC_MASK),
            write_mask: self.regs.read(maxwell3d_reg::STENCIL_FRONT_MASK),
        };
        let back = if two_side_enable {
            Maxwell3dStencilFaceState {
                op_fail: self.regs.read(maxwell3d_reg::STENCIL_BACK_OP_FAIL),
                op_zfail: self.regs.read(maxwell3d_reg::STENCIL_BACK_OP_ZFAIL),
                op_zpass: self.regs.read(maxwell3d_reg::STENCIL_BACK_OP_ZPASS),
                func: self.regs.read(maxwell3d_reg::STENCIL_BACK_OP_FUNC),
                reference: self.regs.read(maxwell3d_reg::STENCIL_BACK_REF),
                func_mask: self.regs.read(maxwell3d_reg::STENCIL_BACK_FUNC_MASK),
                write_mask: self.regs.read(maxwell3d_reg::STENCIL_BACK_MASK),
            }
        } else {
            front
        };
        Maxwell3dStencilState {
            enable,
            two_side_enable,
            front,
            back,
        }
    }

    fn decode_window_origin(&self) -> Maxwell3dWindowOrigin {
        let raw = self.regs.read(maxwell3d_reg::WINDOW_ORIGIN);
        let mode = if (raw & 1) != 0 {
            Maxwell3dWindowOriginMode::LowerLeft
        } else {
            Maxwell3dWindowOriginMode::UpperLeft
        };
        let flip_y = (raw.wrapping_shr(4) & 1) != 0;
        Maxwell3dWindowOrigin { mode, flip_y }
    }

    fn decode_surface_clip(&self) -> Maxwell3dSurfaceClip {
        let horiz = self.regs.read(maxwell3d_reg::SURFACE_CLIP_HORIZONTAL);
        let vert = self.regs.read(maxwell3d_reg::SURFACE_CLIP_VERTICAL);
        Maxwell3dSurfaceClip {
            x: low_u16(horiz),
            width: high_u16(horiz),
            y: low_u16(vert),
            height: high_u16(vert),
        }
    }

    /// Decodes a single Maxwell 3D `PIPELINES[slot]` shader stage descriptor.
    #[must_use]
    pub fn pipeline_stage(&self, slot: Maxwell3dShaderSlot) -> Maxwell3dPipelineStage {
        let base = slot.base_reg();
        let ctrl = self.regs.read(base);
        let [lo_byte, _, _, _] = ctrl.wrapping_shr(4).to_le_bytes();
        Maxwell3dPipelineStage {
            slot,
            enabled: (ctrl & 1) != 0 || slot == Maxwell3dShaderSlot::VertexB,
            program_type: lo_byte & 0xF,
            offset: self.regs.read(base.wrapping_add(1)),
            register_count: self.regs.read(base.wrapping_add(3)),
            binding_group: self.regs.read(base.wrapping_add(4)),
        }
    }

    /// Decodes the Tessellation Control Shader (`TCS`, slot 2, `0x0820`) pipeline stage.
    #[must_use]
    pub fn tcs_stage(&self) -> Maxwell3dPipelineStage {
        self.pipeline_stage(Maxwell3dShaderSlot::TessControl)
    }

    /// Decodes the Tessellation Evaluation Shader (`TES`, slot 3, `0x0830`) pipeline stage.
    #[must_use]
    pub fn tes_stage(&self) -> Maxwell3dPipelineStage {
        self.pipeline_stage(Maxwell3dShaderSlot::TessEval)
    }

    /// Decodes the Geometry Shader (`GS`, slot 4, `0x0840`) pipeline stage.
    #[must_use]
    pub fn gs_stage(&self) -> Maxwell3dPipelineStage {
        self.pipeline_stage(Maxwell3dShaderSlot::Geometry)
    }

    /// Returns `true` if any optional geometry or tessellation stage (`TCS`, `TES`, or `GS`) is enabled.
    #[must_use]
    pub fn has_optional_geometry_or_tess_stages(&self) -> bool {
        self.tcs_stage().enabled || self.tes_stage().enabled || self.gs_stage().enabled
    }

    /// Decodes Maxwell 3D tessellation mode (`0x00C8`), outer/inner levels (`0x00C9..=0x00CE`),
    /// and `PATCH_VERTICES` (`0x0373`), failing closed on reserved domain/spacing encodings.
    pub fn decode_tessellation_state(
        &self,
    ) -> Result<Maxwell3dTessellationState, MaxwellFrontError> {
        let mode = self.regs.read(maxwell3d_reg::TESS_MODE);
        let domain = match mode & 0x3 {
            0 => Maxwell3dTessDomain::Isolines,
            1 => Maxwell3dTessDomain::Triangles,
            2 => Maxwell3dTessDomain::Quads,
            raw => {
                return Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "tess_domain",
                        raw,
                    },
                ));
            }
        };
        let spacing = match mode.wrapping_shr(4) & 0x3 {
            0 => Maxwell3dTessSpacing::Integer,
            1 => Maxwell3dTessSpacing::FractionalOdd,
            2 => Maxwell3dTessSpacing::FractionalEven,
            raw => {
                return Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "tess_spacing",
                        raw,
                    },
                ));
            }
        };
        let output_primitives = match mode.wrapping_shr(8) & 0x3 {
            0 => Maxwell3dTessOutputPrimitives::Points,
            1 => Maxwell3dTessOutputPrimitives::Lines,
            2 => Maxwell3dTessOutputPrimitives::TrianglesCw,
            _ => Maxwell3dTessOutputPrimitives::TrianglesCcw,
        };
        let outer_base = maxwell3d_reg::TESS_LEVEL_OUTER_BASE;
        let inner_base = maxwell3d_reg::TESS_LEVEL_INNER_BASE;
        Ok(Maxwell3dTessellationState {
            domain,
            spacing,
            output_primitives,
            level_outer_bits: [
                self.regs.read(outer_base),
                self.regs.read(outer_base.wrapping_add(1)),
                self.regs.read(outer_base.wrapping_add(2)),
                self.regs.read(outer_base.wrapping_add(3)),
            ],
            level_inner_bits: [
                self.regs.read(inner_base),
                self.regs.read(inner_base.wrapping_add(1)),
            ],
            patch_vertices: self.regs.read(maxwell3d_reg::PATCH_VERTICES),
        })
    }

    /// Returns the 8-bit `USER_CLIP_ENABLE` (`0x0544`) plane enable mask (bits `[7:0]`).
    #[must_use]
    pub fn user_clip_enable(&self) -> u8 {
        let [lo, _, _, _] = self
            .regs
            .read(maxwell3d_reg::USER_CLIP_ENABLE)
            .to_le_bytes();
        lo
    }

    /// Returns the raw `USER_CLIP_OP` (`0x0650`) register word (`0 = Clip`, `1 = Cull` at `plane * 4`).
    #[must_use]
    pub fn user_clip_op(&self) -> u32 {
        self.regs.read(maxwell3d_reg::USER_CLIP_OP)
    }

    /// Returns the decoded [`Maxwell3dUserClipState`] (`USER_CLIP_ENABLE` + `USER_CLIP_OP`).
    #[must_use]
    pub fn user_clip_state(&self) -> Maxwell3dUserClipState {
        Maxwell3dUserClipState {
            enable_mask: self.user_clip_enable(),
            op_raw: self.user_clip_op(),
        }
    }

    /// Decodes Maxwell 3D MSAA sample and alpha-coverage state (`0x054D`, `0x054F`, `0x0574`),
    /// failing closed on reserved `ANTI_ALIAS_SAMPLES_MODE` encodings.
    pub fn decode_msaa_state(&self) -> Result<Maxwell3dMsaaState, MaxwellFrontError> {
        let alpha_ctrl = self.regs.read(maxwell3d_reg::ANTI_ALIAS_ALPHA_CONTROL);
        let samples_mode =
            Maxwell3dMsaaMode::from_raw(self.regs.read(maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE))?;
        Ok(Maxwell3dMsaaState {
            anti_alias_enable: (self.regs.read(maxwell3d_reg::ANTI_ALIAS_ENABLE) & 1) != 0,
            samples_mode,
            alpha_to_coverage: (alpha_ctrl & 1) != 0,
            alpha_to_one: (alpha_ctrl.wrapping_shr(4) & 1) != 0,
        })
    }

    fn decode_shader_offsets(&self) -> [Option<u32>; NUM_SHADER_STAGES] {
        let mut shader_offsets = [None; NUM_SHADER_STAGES];
        for (stage, slot) in shader_offsets.iter_mut().enumerate() {
            let p_base = maxwell3d_reg::PIPELINES_BASE
                .wrapping_add(u16::try_from(stage).unwrap_or(0).wrapping_mul(0x10));
            let enabled = (self.regs.read(p_base) & 1) != 0 || stage == 1;
            if enabled {
                *slot = Some(self.regs.read(p_base.wrapping_add(1)));
            }
        }
        shader_offsets
    }

    /// Decodes Ampere 3D (`0xC797`) per-stage 64-bit (40-bit GMMU) shader program GPU VAs from
    /// `PIPELINES[stage]` words `5` (`reserved[0] & 0xFF`) and `6` (`reserved[1]`), matching
    /// `Vibeden/src/video_core/shader_cache.cpp:239`.
    fn decode_ampere_shader_addresses(&self) -> [Option<GpuVAddr>; NUM_SHADER_STAGES] {
        let mut addrs = [None; NUM_SHADER_STAGES];
        for (stage, slot) in addrs.iter_mut().enumerate() {
            let p_base = maxwell3d_reg::PIPELINES_BASE
                .wrapping_add(u16::try_from(stage).unwrap_or(0).wrapping_mul(0x10));
            let enabled = (self.regs.read(p_base) & 1) != 0 || stage == 1;
            if enabled {
                let hi = self
                    .regs
                    .read(p_base.wrapping_add(ampere_3d_reg::PIPELINE_PROGRAM_ADDR_HIGH_OFFSET))
                    & 0xFF;
                let lo = self
                    .regs
                    .read(p_base.wrapping_add(ampere_3d_reg::PIPELINE_PROGRAM_ADDR_LOW_OFFSET));
                let raw = u64::from(hi).wrapping_shl(32).wrapping_add(u64::from(lo));
                *slot = Some(GpuVAddr::new(raw));
            }
        }
        addrs
    }

    /// Mesh registers of the draw, or `None` when it runs a vertex pipeline.
    fn decode_mesh_state(
        &self,
        programs: &[Option<GpuVAddr>; NUM_SHADER_STAGES],
    ) -> Option<Maxwell3dMeshState> {
        if !self.ampere_mode || (self.regs.read(maxwell3d_reg::SET_MESH_CONTROL) & 1) == 0 {
            return None;
        }
        Some(Maxwell3dMeshState {
            shader_a: self.regs.read(ampere_3d_reg::SET_MESH_SHADER_A),
            shader_b: self.regs.read(ampere_3d_reg::SET_MESH_SHADER_B),
            init: self.regs.read(ampere_3d_reg::SET_MESH_INIT_SHADER),
            primitive_header: programs
                .get(Maxwell3dShaderSlot::Geometry.index())
                .copied()
                .flatten(),
        })
    }

    fn decode_scissor0(&self) -> Maxwell3dScissor {
        let sc_base = maxwell3d_reg::SCISSOR_BASE;
        let sc_x = self.regs.read(sc_base.wrapping_add(1));
        let sc_y = self.regs.read(sc_base.wrapping_add(2));
        Maxwell3dScissor {
            enabled: self.regs.read(sc_base) != 0,
            min_x: low_u16(sc_x),
            max_x: high_u16(sc_x),
            min_y: low_u16(sc_y),
            max_y: high_u16(sc_y),
        }
    }

    fn decode_alpha_test_state(&self) -> Maxwell3dAlphaTestState {
        Maxwell3dAlphaTestState {
            enable: self.regs.read(maxwell3d_reg::ALPHA_TEST_ENABLED) != 0,
            func: self.regs.read(maxwell3d_reg::ALPHA_TEST_FUNC),
            ref_bits: self.regs.read(maxwell3d_reg::ALPHA_TEST_REF),
        }
    }

    fn decode_depth_state(&self) -> Maxwell3dDepthState {
        Maxwell3dDepthState {
            test_enable: self.regs.read(maxwell3d_reg::DEPTH_TEST_ENABLE) != 0,
            write_enable: self.regs.read(maxwell3d_reg::DEPTH_WRITE_ENABLE) != 0,
            compare_func: self.regs.read(maxwell3d_reg::DEPTH_TEST_FUNC),
            bounds_test_enable: self.regs.read(maxwell3d_reg::DEPTH_BOUNDS_ENABLE) != 0,
            bounds_min_bits: self.regs.read(maxwell3d_reg::DEPTH_BOUNDS_BASE),
            bounds_max_bits: self
                .regs
                .read(maxwell3d_reg::DEPTH_BOUNDS_BASE.wrapping_add(1)),
        }
    }

    fn decode_blend_state_for_rt(
        &self,
        rt_idx: usize,
        color_mask_common: bool,
    ) -> Maxwell3dBlendState {
        let rt_u16 = u16::try_from(rt_idx).unwrap_or(0);
        let enable = self
            .regs
            .read(maxwell3d_reg::BLEND_ENABLE_BASE.wrapping_add(rt_u16))
            != 0;
        let per_target = self.regs.read(maxwell3d_reg::BLEND_PER_TARGET_ENABLED) != 0;
        let (
            color_op,
            src_color_factor,
            dst_color_factor,
            alpha_op,
            src_alpha_factor,
            dst_alpha_factor,
        ) = if per_target {
            let b = maxwell3d_reg::BLEND_PER_TARGET_BASE.wrapping_add(rt_u16.wrapping_mul(8));
            let separate_alpha = self.regs.read(b) != 0;
            let c_op = self.regs.read(b.wrapping_add(1));
            let c_src = self.regs.read(b.wrapping_add(2));
            let c_dst = self.regs.read(b.wrapping_add(3));
            if separate_alpha {
                (
                    c_op,
                    c_src,
                    c_dst,
                    self.regs.read(b.wrapping_add(4)),
                    self.regs.read(b.wrapping_add(5)),
                    self.regs.read(b.wrapping_add(6)),
                )
            } else {
                (c_op, c_src, c_dst, c_op, c_src, c_dst)
            }
        } else {
            let b = maxwell3d_reg::BLEND_BASE;
            let separate_alpha = self.regs.read(b) != 0;
            let c_op = self.regs.read(b.wrapping_add(1));
            let c_src = self.regs.read(b.wrapping_add(2));
            let c_dst = self.regs.read(b.wrapping_add(3));
            if separate_alpha {
                (
                    c_op,
                    c_src,
                    c_dst,
                    self.regs.read(b.wrapping_add(4)),
                    self.regs.read(b.wrapping_add(5)),
                    self.regs.read(b.wrapping_add(7)),
                )
            } else {
                (c_op, c_src, c_dst, c_op, c_src, c_dst)
            }
        };
        let cm_slot = if color_mask_common { 0 } else { rt_u16 };
        let cm = self
            .regs
            .read(maxwell3d_reg::COLOR_MASK_BASE.wrapping_add(cm_slot));
        let mut color_write_mask = 0_u8;
        if (cm & 1) != 0 {
            color_write_mask = color_write_mask.wrapping_add(1);
        }
        if (cm.wrapping_shr(4) & 1) != 0 {
            color_write_mask = color_write_mask.wrapping_add(2);
        }
        if (cm.wrapping_shr(8) & 1) != 0 {
            color_write_mask = color_write_mask.wrapping_add(4);
        }
        if (cm.wrapping_shr(12) & 1) != 0 {
            color_write_mask = color_write_mask.wrapping_add(8);
        }
        Maxwell3dBlendState {
            enable,
            color_op,
            src_color_factor,
            dst_color_factor,
            alpha_op,
            src_alpha_factor,
            dst_alpha_factor,
            color_write_mask,
        }
    }

    fn decode_blend_states(
        &self,
        color_mask_common: bool,
    ) -> [Maxwell3dBlendState; NUM_RENDER_TARGETS] {
        std::array::from_fn(|i| self.decode_blend_state_for_rt(i, color_mask_common))
    }

    fn decode_blend_color_bits(&self) -> [u32; 4] {
        [
            self.regs.read(maxwell3d_reg::BLEND_COLOR_BASE),
            self.regs
                .read(maxwell3d_reg::BLEND_COLOR_BASE.wrapping_add(1)),
            self.regs
                .read(maxwell3d_reg::BLEND_COLOR_BASE.wrapping_add(2)),
            self.regs
                .read(maxwell3d_reg::BLEND_COLOR_BASE.wrapping_add(3)),
        ]
    }

    fn decode_vertex_streams_into(
        &self,
        streams: &mut Vec<Maxwell3dVertexStream>,
    ) -> Result<(), MaxwellFrontError> {
        streams.clear();
        for i in 0..NUM_VERTEX_STREAMS {
            let i_u16 = u16::try_from(i).unwrap_or(0);
            let i_u8 = u8::try_from(i).unwrap_or(0);
            let vs = maxwell3d_reg::VERTEX_STREAMS_BASE.wrapping_add(i_u16.wrapping_mul(4));
            let ctl = self.regs.read(vs);
            if (ctl.wrapping_shr(12) & 1) == 0 {
                continue;
            }
            let start = combine_gpu_va_40(
                self.regs.read(vs.wrapping_add(1)),
                self.regs.read(vs.wrapping_add(2)),
                "maxwell3d_vertex_stream",
            )?;
            if start.get() == 0 {
                continue;
            }
            let (end, len) = if self.ampere_mode {
                // Ampere (`0xC597`/`0xC797`) stores 40-bit per-stream byte sizes at `0x0600`
                // (`0x0180 + i * 2`) rather than legacy end addresses at `0x1F00`
                // (`Vibeden/src/video_core/engines/maxwell_3d.h:2645-2649`).
                let size_base = maxwell3d_reg::AMPERE_VERTEX_STREAM_SIZES_BASE
                    .wrapping_add(i_u16.wrapping_mul(2));
                let size_hi = self.regs.read(size_base) & 0xFF;
                let size_lo = self.regs.read(size_base.wrapping_add(1));
                let native_size = u64::from(size_hi)
                    .wrapping_shl(32)
                    .wrapping_add(u64::from(size_lo));
                if native_size == 0 {
                    // Zero-byte stream is empty on Tegra/Ampere hardware (null binding).
                    continue;
                }
                let max_len = super::MAX_GPU_VA_40_EXCLUSIVE.wrapping_sub(start.get());
                let clamped_len = native_size.min(max_len);
                let end_raw = start.get().wrapping_add(clamped_len.wrapping_sub(1));
                (GpuVAddr::new(end_raw), clamped_len)
            } else {
                let lim =
                    maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE.wrapping_add(i_u16.wrapping_mul(2));
                let end = combine_gpu_va_40(
                    self.regs.read(lim),
                    self.regs.read(lim.wrapping_add(1)),
                    "maxwell3d_vertex_stream_limit",
                )?;
                if end < start {
                    // Real Tegra/Maxwell hardware checks `addr <= limit` per fetch; a stale or
                    // zero limit smaller than `start` yields an empty/null stream rather than
                    // aborting the draw (`AGENTS.md §0`).
                    continue;
                }
                let len = end.get().wrapping_sub(start.get()).checked_add(1).ok_or(
                    MaxwellFrontError::InvalidEngineConfig("vertex stream length overflow"),
                )?;
                (end, len)
            };
            let range = make_gpu_range("maxwell3d_vertex_stream", start, ByteLen::new(len))?;
            let instanced = self
                .regs
                .read(maxwell3d_reg::VERTEX_STREAM_INSTANCES_BASE.wrapping_add(i_u16))
                != 0;
            let divisor = if instanced {
                self.regs.read(vs.wrapping_add(3))
            } else {
                0
            };
            streams.push(Maxwell3dVertexStream {
                index: i_u8,
                gpu_va: start,
                limit: end,
                stride: low_u16(ctl & 0x0FFF),
                instanced,
                divisor,
                range,
            });
        }
        Ok(())
    }

    fn decode_vertex_attribs_into(&self, attribs: &mut Vec<Maxwell3dVertexAttrib>) {
        attribs.clear();
        for i in 0..NUM_VERTEX_ATTRIBS {
            let i_u16 = u16::try_from(i).unwrap_or(0);
            let i_u8 = u8::try_from(i).unwrap_or(0);
            let raw = self
                .regs
                .read(maxwell3d_reg::VERTEX_ATTRIB_FORMAT_BASE.wrapping_add(i_u16));
            let [size, _, _, _] = (raw.wrapping_shr(21) & 0x3F).to_le_bytes();
            if size == 0 {
                continue;
            }
            let [stream, _, _, _] = (raw & 0x1F).to_le_bytes();
            let constant = (raw.wrapping_shr(6) & 1) != 0;
            let offset = low_u16(raw.wrapping_shr(7) & 0x3FFF);
            let [format, _, _, _] = (raw.wrapping_shr(27) & 0x7).to_le_bytes();
            let bgra = (raw.wrapping_shr(31) & 1) != 0;
            attribs.push(Maxwell3dVertexAttrib {
                location: i_u8,
                stream,
                offset,
                size,
                format,
                constant,
                bgra,
            });
        }
    }

    fn decode_rt(&self, slot: u8) -> Result<Option<Maxwell3dRenderTarget>, MaxwellFrontError> {
        let base = maxwell3d_reg::RT_BASE
            .wrapping_add(u16::from(slot).wrapping_mul(maxwell3d_reg::RT_STRIDE));
        let address = combine_gpu_va_40(
            self.regs.read(base),
            self.regs.read(base.wrapping_add(1)),
            "maxwell3d_rt",
        )?;
        let width = self.regs.read(base.wrapping_add(2));
        let height = self.regs.read(base.wrapping_add(3));
        let format = self.regs.read(base.wrapping_add(4));
        if address.get() == 0 || format == 0 || width == 0 || height == 0 {
            return Ok(None);
        }
        let bpp = render_target_format_bpp(format).ok_or(MaxwellFrontError::Spec(
            MaxwellSpecError::InvalidEnumField {
                field: "render_target_format",
                raw: format,
            },
        ))?;
        let tile_mode = self.regs.read(base.wrapping_add(5));
        let depth_reg = self.regs.read(base.wrapping_add(6));
        let depth = low_u16(depth_reg).max(1);
        let is_pitch_linear = (tile_mode.wrapping_shr(12) & 1) != 0;
        // Maxwell hardware classifies an RT as 3D volume strictly via
        // `TILE_MODE.dim_control == DefineDepthSize` on block-linear surfaces
        // (`Vibeden/src/video_core/texture_cache/image_info.cpp:173`), not `depth_reg` bit 16.
        let is_volume = !is_pitch_linear && ((tile_mode.wrapping_shr(16) & 1) != 0);
        let layer_stride = self.regs.read(base.wrapping_add(7)).saturating_mul(4);
        let (layout, byte_len) = if !is_volume && depth > 1 && layer_stride > 0 {
            let (layout, slice_len) =
                decode_surface_footprint(tile_mode, width, height, 1, bpp, true)?;
            let total = u64::from(depth.saturating_sub(1))
                .checked_mul(u64::from(layer_stride))
                .and_then(|o| o.checked_add(slice_len.get()))
                .ok_or(MaxwellFrontError::InvalidEngineConfig(
                    "rt array surface footprint overflow",
                ))?;
            (layout, ByteLen::new(total))
        } else {
            decode_surface_footprint(tile_mode, width, height, u32::from(depth), bpp, true)?
        };
        let range = make_gpu_range("maxwell3d_rt", address, byte_len)?;
        Ok(Some(Maxwell3dRenderTarget {
            slot,
            address,
            width,
            height,
            depth,
            layer_stride,
            is_volume,
            format,
            layout,
            range,
        }))
    }

    fn decode_zeta(
        &self,
        ignore_enable: bool,
    ) -> Result<Option<Maxwell3dZetaTarget>, MaxwellFrontError> {
        let enabled = (self.regs.read(maxwell3d_reg::ZETA_ENABLE) & 1) != 0;
        if !enabled && !ignore_enable {
            return Ok(None);
        }
        let base = maxwell3d_reg::ZETA_BASE;
        let address = combine_gpu_va_40(
            self.regs.read(base),
            self.regs.read(base.wrapping_add(1)),
            "maxwell3d_zeta",
        )?;
        let format = self.regs.read(base.wrapping_add(2));
        let tile_mode = self.regs.read(base.wrapping_add(3));
        let layer_stride = self.regs.read(base.wrapping_add(4)).saturating_mul(4);
        let sz = maxwell3d_reg::ZETA_SIZE_BASE;
        let width = self.regs.read(sz);
        let height = self.regs.read(sz.wrapping_add(1));
        let sz_depth_reg = self.regs.read(sz.wrapping_add(2));
        let is_pitch_linear = (tile_mode.wrapping_shr(12) & 1) != 0;
        let is_volume = !is_pitch_linear && ((tile_mode.wrapping_shr(16) & 1) != 0);
        let array_size_is_one = (sz_depth_reg.wrapping_shr(16) & 1) != 0;
        let depth = if !is_volume && array_size_is_one {
            1
        } else {
            low_u16(sz_depth_reg).max(1)
        };
        if address.get() == 0 || format == 0 || width == 0 || height == 0 {
            return Ok(None);
        }
        let bpp = depth_format_bpp(format).ok_or(MaxwellFrontError::Spec(
            MaxwellSpecError::InvalidEnumField {
                field: "depth_format",
                raw: format,
            },
        ))?;
        let (layout, byte_len) = if !is_volume && depth > 1 && layer_stride > 0 {
            let (layout, slice_len) =
                decode_surface_footprint(tile_mode, width, height, 1, bpp, false)?;
            let total = u64::from(depth.saturating_sub(1))
                .checked_mul(u64::from(layer_stride))
                .and_then(|o| o.checked_add(slice_len.get()))
                .ok_or(MaxwellFrontError::InvalidEngineConfig(
                    "zeta array surface footprint overflow",
                ))?;
            (layout, ByteLen::new(total))
        } else {
            decode_surface_footprint(tile_mode, width, height, u32::from(depth), bpp, false)?
        };
        let range = make_gpu_range("maxwell3d_zeta", address, byte_len)?;
        Ok(Some(Maxwell3dZetaTarget {
            address,
            width,
            height,
            depth,
            layer_stride,
            is_volume,
            format,
            layout,
            enabled,
            range,
        }))
    }
}

fn collect_attachments(state: &Maxwell3dDrawState) -> Vec<GpuVAddrRange> {
    let mut out: Vec<GpuVAddrRange> = state
        .render_target_slots
        .iter()
        .flatten()
        .map(|rt| rt.range)
        .collect();
    if let Some(zeta) = state.zeta {
        out.push(zeta.range);
    }
    out
}

fn collect_transform_feedback_writes(state: &Maxwell3dDrawState) -> Vec<GpuVAddrRange> {
    let Some(tfb) = state.transform_feedback.as_deref() else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for buf in &tfb.buffers {
        if let Some((va, size)) = buf.effective_va_and_size()
            && let Ok(range) = make_gpu_range(
                "maxwell3d_transform_feedback_buffer",
                va,
                ByteLen::new(u64::from(size)),
            )
        {
            out.push(range);
        }
    }
    out
}

fn decode_surface_footprint(
    tile_mode: u32,
    width: u32,
    height: u32,
    depth: u32,
    bpp: u32,
    linear_width_is_pitch: bool,
) -> Result<(Maxwell3dSurfaceLayout, ByteLen), MaxwellFrontError> {
    let is_pitch_linear = (tile_mode.wrapping_shr(12) & 1) != 0;
    if is_pitch_linear {
        let row_bytes = if linear_width_is_pitch {
            width
        } else {
            width
                .checked_mul(bpp)
                .ok_or(MaxwellFrontError::InvalidEngineConfig(
                    "surface row byte width overflow",
                ))?
        };
        let total = u64::from(row_bytes).checked_mul(u64::from(height)).ok_or(
            MaxwellFrontError::InvalidEngineConfig("linear surface footprint overflow"),
        )?;
        return Ok((Maxwell3dSurfaceLayout::Linear, ByteLen::new(total)));
    }
    let [block_height_log2, _, _, _] = (tile_mode.wrapping_shr(4) & 0xF).to_le_bytes();
    let [block_depth_log2, _, _, _] = (tile_mode.wrapping_shr(8) & 0xF).to_le_bytes();
    let width_bytes = width
        .checked_mul(bpp)
        .ok_or(MaxwellFrontError::InvalidEngineConfig(
            "surface row byte width overflow",
        ))?;
    // After the last run of a lone slice of a volume come other slices, or nothing: they are no part
    // of it, and can be past the end of the mapping.
    let footprint = BlockLinearRuns::new(
        width_bytes,
        height,
        depth,
        block_height_log2,
        block_depth_log2,
    )?
    .extent();
    Ok((
        Maxwell3dSurfaceLayout::BlockLinear {
            block_height_log2,
            block_depth_log2,
        },
        footprint,
    ))
}

const fn low_u16(word: u32) -> u16 {
    let [b0, b1, _, _] = word.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

const fn high_u16(word: u32) -> u16 {
    let [_, _, b2, b3] = word.to_le_bytes();
    u16::from_le_bytes([b2, b3])
}

const SPECIAL_3D_METHOD_MASK_WORDS: usize = 64;

/// The one-word form of a draw (`DRAW_*_BEGIN_END_INSTANCE_*`).
struct SmallDraw {
    first: u32,
    count: u32,
    topology: u32,
}

impl SmallDraw {
    const fn decode(raw: u32) -> Self {
        Self {
            first: raw & 0xFFFF,
            count: raw.wrapping_shr(16) & 0x0FFF,
            topology: raw.wrapping_shr(28),
        }
    }
}

const fn build_special_3d_method_mask() -> [u64; SPECIAL_3D_METHOD_MASK_WORDS] {
    #[expect(
        clippy::indexing_slicing,
        reason = "const bitset builder checks method < 4096 before indexing 64-word array"
    )]
    const fn mark(mask: &mut [u64; SPECIAL_3D_METHOD_MASK_WORDS], method: u16) {
        let idx = method as usize;
        let word = idx >> 6;
        if word < SPECIAL_3D_METHOD_MASK_WORDS {
            mask[word] |= 1_u64 << (method & 63);
        }
    }
    const fn mark_range(mask: &mut [u64; SPECIAL_3D_METHOD_MASK_WORDS], start: u16, end: u16) {
        let mut m = start;
        while m <= end {
            mark(mask, m);
            if m == u16::MAX {
                break;
            }
            m = m.wrapping_add(1);
        }
    }

    let mut mask = [0_u64; SPECIAL_3D_METHOD_MASK_WORDS];
    mark(&mut mask, MAXWELL_3D_SHADOW_RAM_CONTROL);
    mark(&mut mask, maxwell3d_reg::FALCON_FIRMWARE_CALL4);
    mark_range(
        &mut mask,
        maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
        maxwell3d_reg::CONST_BUFFER_DATA_LAST,
    );
    mark(&mut mask, 0x0904);
    mark(&mut mask, 0x090C);
    mark(&mut mask, 0x0914);
    mark(&mut mask, 0x091C);
    mark(&mut mask, 0x0924);
    mark(&mut mask, maxwell3d_reg::SET_ROOT_TABLE_SELECTOR);
    mark(&mut mask, maxwell3d_reg::SET_ROOT_TABLE_DATA);
    mark(&mut mask, LOAD_MME_INSTRUCTION_RAM_POINTER);
    mark(&mut mask, LOAD_MME_INSTRUCTION_RAM);
    mark(&mut mask, LOAD_MME_START_ADDRESS_RAM_POINTER);
    mark(&mut mask, LOAD_MME_START_ADDRESS_RAM);
    mark_range(
        &mut mask,
        i2m_reg::LINE_LENGTH_IN,
        i2m_reg::LOAD_INLINE_DATA,
    );
    mark(&mut mask, maxwell3d_reg::INDEX_BUFFER_COUNT);
    mark(&mut mask, maxwell3d_reg::DRAW_INLINE_INDEX);
    mark(&mut mask, maxwell3d_reg::INLINE_INDEX_2X16);
    mark(&mut mask, maxwell3d_reg::INLINE_INDEX_4X8);
    mark(&mut mask, maxwell3d_reg::DRAW_TEXTURE_SRC_Y0);
    mark(&mut mask, maxwell3d_reg::DRAW_BEGIN);
    mark(&mut mask, maxwell3d_reg::RENDER_ENABLE_MODE);
    mark(&mut mask, maxwell3d_reg::CLEAR_SURFACE);
    mark(&mut mask, maxwell3d_reg::DRAW_END);
    mark(&mut mask, maxwell3d_reg::VERTEX_ARRAY_INSTANCE_FIRST);
    mark(&mut mask, maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT);
    mark_range(
        &mut mask,
        maxwell3d_reg::INDEX_BUFFER32_INSTANCE_FIRST,
        maxwell3d_reg::INDEX_BUFFER8_INSTANCE_SUBSEQUENT,
    );
    mark(&mut mask, maxwell3d_reg::ZPASS_PIXEL_COUNT_ENABLE);
    mark(&mut mask, maxwell3d_reg::CLEAR_REPORT_VALUE);
    mark(&mut mask, maxwell3d_reg::REPORT_SEMAPHORE_QUERY);
    mark(&mut mask, maxwell3d_reg::SYNC_INFO);
    mark(&mut mask, maxwell3d_reg::WAIT_FOR_IDLE);
    mark(&mut mask, maxwell3d_reg::FRAGMENT_BARRIER);
    mark(&mut mask, maxwell3d_reg::TILED_CACHE_BARRIER);
    mask
}

static SPECIAL_3D_METHOD_MASK: [u64; SPECIAL_3D_METHOD_MASK_WORDS] = build_special_3d_method_mask();

/// The shadow control that a write of `argument` to `method` sets.
fn next_shadow_control(
    method: u16,
    argument: u32,
) -> Result<Option<ShadowRamControl>, MaxwellFrontError> {
    if method != MAXWELL_3D_SHADOW_RAM_CONTROL {
        return Ok(None);
    }
    Ok(Some(ShadowRamControl::decode(argument)?))
}

#[inline]
pub(crate) fn is_special_3d_method(method: u16) -> bool {
    let idx = usize::from(method);
    let word_idx = idx.wrapping_shr(6);
    let bit = u32::from(method) & 63;
    SPECIAL_3D_METHOD_MASK
        .get(word_idx)
        .is_some_and(|&w| (w & 1_u64.wrapping_shl(bit)) != 0)
}

#[inline]
fn any_special_3d_method_in_range(start: usize, end_inclusive: usize) -> bool {
    if start > end_inclusive {
        return false;
    }
    let first_word = start >> 6;
    let last_word = end_inclusive >> 6;
    let start_bit = u32::try_from(start & 63).unwrap_or(0);
    let end_bit = u32::try_from(end_inclusive & 63).unwrap_or(0);
    let low_mask = u64::MAX.wrapping_shl(start_bit);
    let high_mask = if end_bit == 63 {
        u64::MAX
    } else {
        1_u64.wrapping_shl(end_bit.wrapping_add(1)).wrapping_sub(1)
    };
    if first_word == last_word {
        return SPECIAL_3D_METHOD_MASK
            .get(first_word)
            .is_none_or(|&w| (w & (low_mask & high_mask)) != 0);
    }
    if SPECIAL_3D_METHOD_MASK
        .get(first_word)
        .is_none_or(|&w| (w & low_mask) != 0)
    {
        return true;
    }
    let mut wi = first_word.wrapping_add(1);
    while wi < last_word {
        if SPECIAL_3D_METHOD_MASK.get(wi).is_none_or(|&w| w != 0) {
            return true;
        }
        wi = wi.wrapping_add(1);
    }
    SPECIAL_3D_METHOD_MASK
        .get(last_word)
        .is_none_or(|&w| (w & high_mask) != 0)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use viberden_hw_spec::maxwell::{MaxwellEngineClass, MaxwellSpecError};
    use viberden_memory_model::WritePos;
    use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, ImageHandle, WorkSeq};

    use super::{
        DrawArraysIndirectCommand, DrawElementsIndirectCommand, DrawStateNumbers, Maxwell3dEngine,
        Maxwell3dOp, Maxwell3dOpKind, Maxwell3dShaderSlot, Maxwell3dStencilFaceState,
        Maxwell3dSurfaceClip, Maxwell3dSurfaceLayout, Maxwell3dTessDomain,
        Maxwell3dTessOutputPrimitives, Maxwell3dTessSpacing, Maxwell3dWindowOrigin,
        Maxwell3dWindowOriginMode, Undrawn, ampere_3d_reg, low_u16, maxwell3d_reg,
        validate_indirect_draw_range,
    };
    use crate::{
        maxwell::{
            EngineMethodDispatch, LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER,
            LOAD_MME_START_ADDRESS_RAM, LOAD_MME_START_ADDRESS_RAM_POINTER,
            MAXWELL_3D_SHADOW_RAM_CONTROL, MaxwellFrontError, MmeLimits, ShadowRamControl,
        },
        pipeline::{AttachmentUse, GpuVAddrRange, PassEndReason, PassTracker},
    };

    fn ch() -> Result<ChannelHandle, MaxwellFrontError> {
        ChannelHandle::from_raw_parts(1, 1)
            .ok_or(MaxwellFrontError::InvalidEngineConfig("bad test channel"))
    }

    fn pos(ord: u32) -> WritePos {
        WritePos::new(WorkSeq::new(1), ord)
    }

    fn dispatch(method: u16, argument: u32, is_last_call: bool) -> EngineMethodDispatch {
        EngineMethodDispatch {
            subchannel: 0,
            class: MaxwellEngineClass::Maxwell3d,
            method,
            argument,
            is_last_call,
        }
    }

    fn write_reg(
        eng: &mut Maxwell3dEngine,
        method: u16,
        arg: u32,
        out: &mut Vec<Maxwell3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        eng.call_method(pos(0), ch()?, dispatch(method, arg, true), out)
    }

    fn setup_rt0(
        eng: &mut Maxwell3dEngine,
        va: u64,
        w: u32,
        h: u32,
        out: &mut Vec<Maxwell3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        let hi = u32::try_from(va >> 32).unwrap_or(0);
        let lo = u32::try_from(va & 0xFFFF_FFFF).unwrap_or(0);
        write_reg(eng, maxwell3d_reg::RT_BASE, hi, out)?;
        write_reg(eng, maxwell3d_reg::RT_BASE + 1, lo, out)?;
        write_reg(eng, maxwell3d_reg::RT_BASE + 2, w, out)?;
        write_reg(eng, maxwell3d_reg::RT_BASE + 3, h, out)?;
        write_reg(eng, maxwell3d_reg::RT_BASE + 4, 0xD5, out)?; // RGBA8_UNORM
        write_reg(eng, maxwell3d_reg::RT_BASE + 5, 0x0040, out)?; // block_height_log2=4
        write_reg(eng, maxwell3d_reg::RT_BASE + 6, 1, out)?;
        write_reg(eng, maxwell3d_reg::RT_CONTROL, 1, out)?; // count=1, target0=0
        Ok(())
    }

    fn setup_zeta(
        eng: &mut Maxwell3dEngine,
        va: u64,
        w: u32,
        h: u32,
        out: &mut Vec<Maxwell3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        let hi = u32::try_from(va >> 32).unwrap_or(0);
        let lo = u32::try_from(va & 0xFFFF_FFFF).unwrap_or(0);
        write_reg(eng, maxwell3d_reg::ZETA_BASE, hi, out)?;
        write_reg(eng, maxwell3d_reg::ZETA_BASE + 1, lo, out)?;
        write_reg(eng, maxwell3d_reg::ZETA_BASE + 2, 0x0A, out)?; // Z32_FLOAT
        write_reg(eng, maxwell3d_reg::ZETA_BASE + 3, 0x0040, out)?;
        write_reg(eng, maxwell3d_reg::ZETA_SIZE_BASE, w, out)?;
        write_reg(eng, maxwell3d_reg::ZETA_SIZE_BASE + 1, h, out)?;
        write_reg(eng, maxwell3d_reg::ZETA_SIZE_BASE + 2, 1, out)?;
        write_reg(eng, maxwell3d_reg::ZETA_ENABLE, 1, out)?;
        Ok(())
    }

    fn build_standard_ops() -> Result<Vec<Maxwell3dOp>, MaxwellFrontError> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 128, 64, &mut ops)?;
        setup_zeta(&mut eng, 0x0008_0000, 128, 64, &mut ops)?;

        for &(reg, val) in &[
            (maxwell3d_reg::VIEWPORT_BASE, 128 << 16),
            (maxwell3d_reg::VIEWPORT_BASE + 1, 64 << 16),
            (maxwell3d_reg::VIEWPORT_BASE + 2, 0.0_f32.to_bits()),
            (maxwell3d_reg::VIEWPORT_BASE + 3, 1.0_f32.to_bits()),
            (maxwell3d_reg::SCISSOR_BASE, 1),
            (maxwell3d_reg::SCISSOR_BASE + 1, 128 << 16),
            (maxwell3d_reg::SCISSOR_BASE + 2, 64 << 16),
            (maxwell3d_reg::TEX_HEADER_BASE + 1, 0x20_0000),
            (maxwell3d_reg::TEX_HEADER_BASE + 2, 63),
            (maxwell3d_reg::TEX_SAMPLER_BASE + 1, 0x21_0000),
            (maxwell3d_reg::TEX_SAMPLER_BASE + 2, 31),
            (maxwell3d_reg::PROGRAM_REGION_BASE + 1, 0x30_0000),
            (maxwell3d_reg::PIPELINES_BASE + 0x11, 0x100),
            (maxwell3d_reg::PIPELINES_BASE + 0x50, 1),
            (maxwell3d_reg::PIPELINES_BASE + 0x51, 0x200),
            (maxwell3d_reg::VERTEX_STREAMS_BASE, (1 << 12) | 16),
            (maxwell3d_reg::VERTEX_STREAMS_BASE + 2, 0x40_0000),
            (maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 1, 0x40_00FF),
            (maxwell3d_reg::CLEAR_COLOR_BASE, 1.0_f32.to_bits()),
            (maxwell3d_reg::CLEAR_DEPTH, 1.0_f32.to_bits()),
            (maxwell3d_reg::CLEAR_STENCIL, 0x7F),
            (maxwell3d_reg::CLEAR_SURFACE, 0x3F),
            (maxwell3d_reg::CLEAR_SURFACE, 0x3F),
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::VERTEX_BUFFER_FIRST, 0),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::DRAW_END, 0),
            (maxwell3d_reg::CLEAR_SURFACE, 0x3F),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x50_0000),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x50_000B),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 5, 0),
            (maxwell3d_reg::INDEX_BUFFER_COUNT, 6),
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::DRAW_END, 0),
        ] {
            write_reg(&mut eng, reg, val, &mut ops)?;
        }

        setup_rt0(&mut eng, 0x0002_0000, 128, 64, &mut ops)?;
        for &(reg, val) in &[
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::DRAW_END, 0),
            (maxwell3d_reg::REPORT_SEMAPHORE_BASE + 1, 0x60_0000),
            (maxwell3d_reg::REPORT_SEMAPHORE_BASE + 2, 0x42),
            (maxwell3d_reg::REPORT_SEMAPHORE_QUERY, 1 << 28),
            (maxwell3d_reg::SYNC_INFO, (1 << 16) | 7),
            (maxwell3d_reg::WAIT_FOR_IDLE, 0),
        ] {
            write_reg(&mut eng, reg, val, &mut ops)?;
        }
        Ok(ops)
    }

    #[test]
    fn clear_draw_arrays_and_draw_indexed_decode_state() -> Result<(), Box<dyn std::error::Error>> {
        let ops = build_standard_ops()?;
        assert_eq!(ops.len(), 9);
        assert!(matches!(
            ops[0].kind,
            Maxwell3dOpKind::ClearSurface {
                rt_index: 0,
                color_mask: 0xF,
                clear_depth: true,
                clear_stencil: true,
                stencil: 0x7F,
                ..
            }
        ));
        if let Maxwell3dOpKind::DrawArrays {
            vertex_count,
            ref state,
            ..
        } = ops[2].kind
        {
            assert_eq!(vertex_count, 3);
            assert_eq!(state.topology, 4);
            assert_eq!(state.render_targets.len(), 1);
            assert_eq!(
                state.render_targets[0].layout,
                Maxwell3dSurfaceLayout::BlockLinear {
                    block_height_log2: 4,
                    block_depth_log2: 0,
                }
            );
            assert_eq!(state.viewport.width, 128);
            assert!(state.scissor.enabled);
            assert_eq!(state.tic_pool.address, GpuVAddr::new(0x20_0000));
            assert_eq!(state.tsc_pool.limit, 31);
            assert_eq!(state.program_region, GpuVAddr::new(0x30_0000));
            assert_eq!(state.shader_offsets[1], Some(0x100));
            assert_eq!(state.shader_offsets[5], Some(0x200));
            assert_eq!(state.vertex_buffers.len(), 1);
        } else {
            return Err("expected DrawArrays".into());
        }
        assert!(matches!(
            ops[4].kind,
            Maxwell3dOpKind::DrawIndexed {
                index_count: 6,
                index_format_bytes: 2,
                ..
            }
        ));
        assert!(matches!(
            ops[6].kind,
            Maxwell3dOpKind::SemaphoreReport {
                payload: 0x42,
                byte_len,
                ..
            } if byte_len == ByteLen::new(4)
        ));
        assert!(matches!(
            ops[7].kind,
            Maxwell3dOpKind::Syncpoint {
                id: 7,
                clean_l2: true,
                condition: 0,
            }
        ));
        assert!(matches!(
            ops[8].kind,
            Maxwell3dOpKind::Barrier {
                method: maxwell3d_reg::WAIT_FOR_IDLE,
            }
        ));
        Ok(())
    }

    #[test]
    fn pass_tracker_bridge_covers_hazards_and_non_pass_ops()
    -> Result<(), Box<dyn std::error::Error>> {
        let ops = build_standard_ops()?;
        let mut tracker = PassTracker::new();
        let mut handles: BTreeMap<GpuVAddrRange, ImageHandle> = BTreeMap::new();
        let mut next_id = 1_u32;
        for op in &ops {
            for &r in op
                .bound_attachments
                .iter()
                .chain(op.actually_written_attachments.iter())
            {
                if let std::collections::btree_map::Entry::Vacant(slot) = handles.entry(r) {
                    let h =
                        ImageHandle::from_raw_parts(next_id, 1).ok_or("bad test image handle")?;
                    next_id = next_id.wrapping_add(1);
                    slot.insert(h);
                }
            }
        }
        let lookup = |r: GpuVAddrRange| handles[&r];

        let d0 = ops[0].evaluate_pass_tracker(&mut tracker, lookup)?;
        assert_eq!(d0.map(|d| d.end_pass), Some(false));
        // Verify zeta was classified as Depth (not Color) by probing SampleAfterWriteDepth.
        if let Maxwell3dOpKind::ClearSurface {
            zeta_range: Some(zr),
            ..
        } = ops[0].kind
        {
            let depth_att = AttachmentUse::whole_depth(lookup(zr));
            let color_att = AttachmentUse::whole_color(lookup(ops[0].bound_attachments[0]));
            assert_eq!(
                tracker.peek_draw_hazard(&[color_att, depth_att], &[depth_att], &[color_att]),
                Some(PassEndReason::SampleAfterWriteDepth)
            );
            assert_eq!(
                tracker.peek_draw_hazard(&[color_att, depth_att], &[color_att], &[color_att]),
                Some(PassEndReason::SampleAfterWriteColor)
            );
        } else {
            return Err("expected ClearSurface with zeta_range".into());
        }
        let d1 = ops[1].evaluate_pass_tracker(&mut tracker, lookup)?;
        assert_eq!(
            d1.and_then(|d| d.reason),
            Some(PassEndReason::RepeatedClear)
        );
        let d2 = ops[2].evaluate_pass_tracker(&mut tracker, lookup)?;
        assert_eq!(d2.map(|d| d.end_pass), Some(false));
        let d3 = ops[3].evaluate_pass_tracker(&mut tracker, lookup)?;
        assert_eq!(
            d3.and_then(|d| d.reason),
            Some(PassEndReason::ClearAfterDraw)
        );
        let d4 = ops[4].evaluate_pass_tracker(&mut tracker, lookup)?;
        assert_eq!(d4.map(|d| d.end_pass), Some(false));
        let d5 = ops[5].evaluate_pass_tracker(&mut tracker, lookup)?;
        assert_eq!(
            d5.and_then(|d| d.reason),
            Some(PassEndReason::TargetChanged)
        );
        assert_eq!(ops[6].evaluate_pass_tracker(&mut tracker, lookup)?, None);
        assert_eq!(ops[7].evaluate_pass_tracker(&mut tracker, lookup)?, None);
        assert_eq!(ops[8].evaluate_pass_tracker(&mut tracker, lookup)?, None);
        Ok(())
    }

    #[test]
    fn mme_macro_dispatch_triggers_clear_and_draw_and_rejects_bad_calls()
    -> Result<(), MaxwellFrontError> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0004_0000, 64, 64, &mut ops)?;

        // Upload macro 0 at word 0:
        //   method_addr = CLEAR_SURFACE (0x0674)
        //   send r1 (param0) -> CLEAR_SURFACE, exit + nop delay slot
        let set_addr = 1_u32 | (2 << 4) | (u32::from(maxwell3d_reg::CLEAR_SURFACE) << 14);
        // Send r1 via ADDI(res_op=4, exit=1, dst=0, src_a=1, imm=0)
        let send_r1_exit = 1_u32 | (4 << 4) | (1 << 7) | (1 << 11);
        let nop = 1_u32 | (1 << 4);

        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM_POINTER, 0, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM, set_addr, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM, send_r1_exit, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM, nop, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_START_ADDRESS_RAM_POINTER, 0, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_START_ADDRESS_RAM, 0, &mut ops)?;

        // Dispatch macro 0 via method 0x0E00 with param 0x3C (RGBA clear on RT0).
        eng.call_method(
            pos(1),
            ch()?,
            dispatch(maxwell3d_reg::MACRO_REGISTERS_START, 0x3C, true),
            &mut ops,
        )?;
        assert_eq!(ops.len(), 1);
        assert!(matches!(
            ops[0].kind,
            Maxwell3dOpKind::ClearSurface {
                rt_index: 0,
                color_mask: 0xF,
                ..
            }
        ));

        // Odd macro start method fails closed.
        assert_eq!(
            eng.call_method(
                pos(2),
                ch()?,
                dispatch(maxwell3d_reg::MACRO_REGISTERS_START + 1, 0, true),
                &mut ops,
            ),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "macro dispatch must start on even method"
            ))
        );
        // Wrong engine class fails closed.
        assert_eq!(
            eng.call_method(
                pos(3),
                ch()?,
                EngineMethodDispatch {
                    subchannel: 0,
                    class: MaxwellEngineClass::Fermi2d,
                    method: maxwell3d_reg::WAIT_FOR_IDLE,
                    argument: 0,
                    is_last_call: true,
                },
                &mut ops,
            ),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "dispatch class is not Maxwell3d"
            ))
        );
        Ok(())
    }

    #[test]
    fn side_effects_triggers_topology_semaphores_and_edges()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 64, &mut ops)?;
        setup_zeta(&mut eng, 0x0008_0000, 64, 64, &mut ops)?;

        // regs_mut(), FALCON_FIRMWARE_CALL4, CONST_BUFFER_DATA, LOAD_MME_* pointer increments.
        eng.regs_mut()
            .write_direct(maxwell3d_reg::CONST_BUFFER_OFFSET, 0x20)?;
        assert_eq!(eng.regs().read(maxwell3d_reg::CONST_BUFFER_OFFSET), 0x20);
        write_reg(&mut eng, maxwell3d_reg::FALCON_FIRMWARE_CALL4, 0, &mut ops)?;
        assert_eq!(eng.regs().read(maxwell3d_reg::SHADOW_SCRATCH_BASE), 1);
        write_reg(
            &mut eng,
            maxwell3d_reg::CONST_BUFFER_DATA_FIRST,
            0xAA,
            &mut ops,
        )?;
        assert_eq!(eng.regs().read(maxwell3d_reg::CONST_BUFFER_OFFSET), 0x24);
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM_POINTER, 0, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_START_ADDRESS_RAM_POINTER, 0, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM, 0x11, &mut ops)?;
        assert_eq!(eng.regs().read(LOAD_MME_INSTRUCTION_RAM_POINTER), 1);
        assert_eq!(eng.regs().read(LOAD_MME_START_ADDRESS_RAM_POINTER), 0);
        write_reg(&mut eng, LOAD_MME_START_ADDRESS_RAM, 0, &mut ops)?;
        assert_eq!(eng.regs().read(LOAD_MME_START_ADDRESS_RAM_POINTER), 1);
        assert_eq!(eng.regs().read(LOAD_MME_INSTRUCTION_RAM_POINTER), 1);

        // VERTEX_ARRAY_INSTANCE_FIRST with non-zero first=3, count=12, topology=4.
        let inst_arg = 3_u32 | (12 << 16) | (4 << 28);
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_ARRAY_INSTANCE_FIRST,
            inst_arg,
            &mut ops,
        )?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays {
                first_vertex: 3,
                vertex_count: 12,
                state,
            }) if state.topology == 4
        ));

        // SYNC_INFO condition bit 20 = 1 vs 0 (with bit 21 set to test & 1 mask).
        write_reg(&mut eng, maxwell3d_reg::SYNC_INFO, (1 << 20) | 5, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::Syncpoint {
                id: 5,
                clean_l2: false,
                condition: 1,
            })
        ));
        write_reg(&mut eng, maxwell3d_reg::SYNC_INFO, (1 << 21) | 6, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::Syncpoint {
                id: 6,
                condition: 0,
                ..
            })
        ));

        // active_topology: control=0 uses DRAW_BEGIN; control=1 + override=0 uses DRAW_BEGIN;
        // control=1 + override=5 uses 5.
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL,
            0,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::TOPOLOGY_OVERRIDE, 5, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == 4
        ));
        write_reg(
            &mut eng,
            maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL,
            1,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::TOPOLOGY_OVERRIDE, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == 4
        ));
        write_reg(&mut eng, maxwell3d_reg::TOPOLOGY_OVERRIDE, 5, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == 5
        ));
        Ok(())
    }

    #[test]
    fn clear_surface_rt1_layer_and_stencil_only() -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_zeta(&mut eng, 0x0008_0000, 64, 64, &mut ops)?;
        // CLEAR_SURFACE on RT1 with layer=3 + stencil-only clear (bit 1 set, bit 0 clear).
        let rt1_base = maxwell3d_reg::RT_BASE + maxwell3d_reg::RT_STRIDE;
        write_reg(&mut eng, rt1_base + 1, 0x0003_0000, &mut ops)?;
        write_reg(&mut eng, rt1_base + 2, 64, &mut ops)?;
        write_reg(&mut eng, rt1_base + 3, 64, &mut ops)?;
        write_reg(&mut eng, rt1_base + 4, 0xD5, &mut ops)?;
        write_reg(&mut eng, rt1_base + 5, 0x0040, &mut ops)?;
        let clear_rt1_layer3 = 0x3C_u32 | (1 << 6) | (3 << 10);
        write_reg(
            &mut eng,
            maxwell3d_reg::CLEAR_SURFACE,
            clear_rt1_layer3,
            &mut ops,
        )?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::ClearSurface {
                rt_index: 1,
                layer: 3,
                clear_depth: false,
                clear_stencil: false,
                ..
            })
        ));
        // Stencil-only clear (bit 1 = 1, bit 0 = 0) with ZETA_ENABLE = 0 still resolves zeta_range.
        write_reg(&mut eng, maxwell3d_reg::ZETA_ENABLE, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x2, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::ClearSurface {
                clear_depth: false,
                clear_stencil: true,
                zeta_range: Some(_),
                ..
            })
        ));
        Ok(())
    }

    #[test]
    fn one_word_draws_carry_their_range_size_topology_and_instance()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 64, &mut ops)?;
        let base = maxwell3d_reg::INDEX_BUFFER_BASE;
        // The format register says 32 bits: the size of a one-word draw is the method's.
        for (method, value) in [(base + 1, 0x50_0000), (base + 3, 0x50_0FFF), (base + 4, 2)] {
            write_reg(&mut eng, method, value, &mut ops)?;
        }
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;

        let first = maxwell3d_reg::INDEX_BUFFER32_INSTANCE_FIRST;
        let next = maxwell3d_reg::INDEX_BUFFER32_INSTANCE_SUBSEQUENT;
        for (method, bytes, instance) in [
            (first, 4, 0),
            (first + 1, 2, 0),
            (first + 2, 1, 0),
            (next, 4, 1),
            (next + 1, 2, 2),
            (next + 2, 1, 3),
            (first + 1, 2, 0),
        ] {
            let before = ops.len();
            write_reg(&mut eng, method, 0xE096_0120, &mut ops)?;
            assert_eq!(ops.len(), before + 1, "{method:#x}");
            let Some(Maxwell3dOpKind::DrawIndexed {
                first_index: 0x120,
                index_count: 0x96,
                index_format_bytes,
                index_buffer,
                state,
            }) = ops.last().map(|o| &o.kind)
            else {
                panic!("{method:#x}: {:?}", ops.last());
            };
            assert_eq!(*index_format_bytes, bytes, "{method:#x}");
            assert_eq!(index_buffer.len(), ByteLen::new(0x1000));
            assert_eq!((state.topology, state.base_instance), (0xE, instance));
        }

        // Without an index buffer count of its own, it leaves the next plain draw alone.
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == 4
        ));

        // The separate topology replaces the one of the word, in both kinds of one-word draw.
        write_reg(
            &mut eng,
            maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL,
            1,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::TOPOLOGY_OVERRIDE, 5, &mut ops)?;
        write_reg(&mut eng, first, 0x4003_0000, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawIndexed { state, .. }) if state.topology == 5
        ));
        let arrays = maxwell3d_reg::VERTEX_ARRAY_INSTANCE_FIRST;
        write_reg(&mut eng, arrays, 0x4003_0000, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == 5
        ));
        write_reg(&mut eng, maxwell3d_reg::TOPOLOGY_OVERRIDE, 0, &mut ops)?;
        write_reg(&mut eng, arrays, 0xE003_0000, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == 0xE
        ));

        // Nothing is painted while the guest has drawing turned off, but the instance still moves.
        write_reg(&mut eng, maxwell3d_reg::RENDER_ENABLE_MODE, 0, &mut ops)?;
        let before = ops.len();
        write_reg(&mut eng, first, 0x4003_0000, &mut ops)?;
        write_reg(&mut eng, next, 0x4003_0000, &mut ops)?;
        assert_eq!(ops.len(), before);
        write_reg(&mut eng, maxwell3d_reg::RENDER_ENABLE_MODE, 1, &mut ops)?;
        write_reg(&mut eng, next, 0x4003_0000, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawIndexed { state, .. }) if state.base_instance == 2
        ));
        Ok(())
    }

    #[test]
    fn indexed_formats_semaphores_rt_control_streams_zeta_and_macros()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 64, &mut ops)?;
        setup_zeta(&mut eng, 0x0008_0000, 64, 64, &mut ops)?;

        // Index formats U8 (0), U32 (2), exact start==limit (1 byte), and stale limit < start no-op.
        write_reg(
            &mut eng,
            maxwell3d_reg::INDEX_BUFFER_BASE + 1,
            0x50_0000,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::INDEX_BUFFER_BASE + 3,
            0x50_0000,
            &mut ops,
        )?;
        for &(fmt, expected_bytes) in &[(0_u32, 1_u8), (2, 4)] {
            write_reg(
                &mut eng,
                maxwell3d_reg::INDEX_BUFFER_BASE + 4,
                fmt,
                &mut ops,
            )?;
            write_reg(&mut eng, maxwell3d_reg::INDEX_BUFFER_COUNT, 1, &mut ops)?;
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
            assert!(matches!(
                ops.last().map(|o| &o.kind),
                Some(Maxwell3dOpKind::DrawIndexed {
                    index_format_bytes,
                    index_buffer,
                    ..
                }) if *index_format_bytes == expected_bytes && index_buffer.len() == ByteLen::new(1)
            ));
        }
        // Real Tegra/Maxwell hardware treats limit < start as an empty/null index buffer (no-op).
        write_reg(
            &mut eng,
            maxwell3d_reg::INDEX_BUFFER_BASE + 1,
            0x50_0010,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::INDEX_BUFFER_BASE + 3,
            0x50_000F,
            &mut ops,
        )?;
        let ops_before_empty_ib = ops.len();
        write_reg(&mut eng, maxwell3d_reg::INDEX_BUFFER_COUNT, 1, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert_eq!(ops.len(), ops_before_empty_ib);
        // Invalid index format (3) still fails closed.
        write_reg(&mut eng, maxwell3d_reg::INDEX_BUFFER_BASE + 4, 3, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::INDEX_BUFFER_COUNT, 1, &mut ops)?;
        assert!(write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops).is_err());
        write_reg(&mut eng, maxwell3d_reg::INDEX_BUFFER_BASE + 4, 2, &mut ops)?;

        // SemaphoreReport: long release (op=0, short_query=0, bit 29 set) vs short acquire (op=1, bit 4 set).
        write_reg(
            &mut eng,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE + 1,
            0x60_0000,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            1 << 29,
            &mut ops,
        )?;
        let rel = ops.last().ok_or("missing release")?;
        assert_eq!(rel.reads, Vec::new());
        assert_eq!(rel.guest_memory_writes.len(), 1);
        assert_eq!(rel.guest_memory_writes[0].len(), ByteLen::new(16));
        assert!(matches!(
            rel.kind,
            Maxwell3dOpKind::SemaphoreReport { operation: 0, .. }
        ));
        write_reg(
            &mut eng,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            (1 << 28) | (1 << 4) | 1,
            &mut ops,
        )?;
        let acq = ops.last().ok_or("missing acquire")?;
        assert_eq!(acq.reads.len(), 1);
        assert_eq!(acq.guest_memory_writes, Vec::new());
        assert!(matches!(
            acq.kind,
            Maxwell3dOpKind::SemaphoreReport { operation: 1, .. }
        ));
        Ok(())
    }

    #[test]
    fn semaphore_report_only_and_trap_memory_effects() -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        write_reg(
            &mut eng,
            maxwell3d_reg::REPORT_SEMAPHORE_BASE + 1,
            0x60_0000,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            (1 << 28) | 2,
            &mut ops,
        )?;
        let report_only = ops.last().ok_or("missing report_only")?;
        assert_eq!(report_only.reads, Vec::new());
        assert_eq!(report_only.guest_memory_writes.len(), 1);
        assert!(matches!(
            report_only.kind,
            Maxwell3dOpKind::SemaphoreReport { operation: 2, .. }
        ));
        write_reg(
            &mut eng,
            maxwell3d_reg::REPORT_SEMAPHORE_QUERY,
            (1 << 28) | 3,
            &mut ops,
        )?;
        let trap = ops.last().ok_or("missing trap")?;
        assert_eq!(trap.reads, Vec::new());
        assert_eq!(trap.guest_memory_writes, Vec::new());
        assert!(matches!(
            trap.kind,
            Maxwell3dOpKind::SemaphoreReport { operation: 3, .. }
        ));
        Ok(())
    }

    #[test]
    fn rt_control_streams_zeta_zero_fields_and_macro_wrap() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 64, &mut ops)?;
        setup_zeta(&mut eng, 0x0008_0000, 64, 64, &mut ops)?;

        // RT_CONTROL = 0 binds zero color RTs (depth-only pass); pipeline stage 4 with bit 4=1,
        // bit 0=0 stays None; vertex stream with bit 13=1, bit 12=0 skipped; stream with
        // end==start succeeds; end<start errors; ZETA_ENABLE = 2 (bit 0=0, bit 1=1) disables zeta
        // on draw.
        write_reg(&mut eng, maxwell3d_reg::RT_CONTROL, 0, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::PIPELINES_BASE + 0x40,
            0x10,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAMS_BASE,
            1 << 13,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 2,
            0x40_0000,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 4,
            1 << 12,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 6,
            0x41_0000,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 3,
            0x41_0000,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::ZETA_ENABLE, 2, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        if let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.last().map(|o| &o.kind) {
            assert_eq!(state.render_targets.len(), 0);
            assert_eq!(state.shader_offsets[4], None);
            assert_eq!(state.vertex_buffers.len(), 1);
            assert_eq!(state.vertex_buffers[0].len(), ByteLen::new(1));
            assert_eq!(state.zeta, None);
        } else {
            return Err("expected DrawArrays".into());
        }
        // Stale Maxwell vertex stream limit < start is treated as an empty/null stream on real
        // Tegra hardware (`addr <= limit` bounds check), rather than aborting the draw.
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 3,
            0x40_FFFF,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        if let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.last().map(|o| &o.kind) {
            assert_eq!(state.vertex_buffers.len(), 0);
            assert_eq!(state.vertex_streams.len(), 0);
        } else {
            return Err("expected DrawArrays for stale vertex stream limit".into());
        }
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAMS_BASE + 4,
            0,
            &mut ops,
        )?;

        // decode_rt & decode_zeta return None when each of address/format/width/height is 0.
        for &(reg, orig) in &[
            (maxwell3d_reg::RT_BASE + 1, 0x0001_0000_u32),
            (maxwell3d_reg::RT_BASE + 2, 64),
            (maxwell3d_reg::RT_BASE + 3, 64),
            (maxwell3d_reg::RT_BASE + 4, 0xD5),
        ] {
            write_reg(&mut eng, reg, 0, &mut ops)?;
            assert!(eng.decode_rt(0)?.is_none());
            write_reg(&mut eng, reg, orig, &mut ops)?;
        }
        write_reg(&mut eng, maxwell3d_reg::ZETA_ENABLE, 1, &mut ops)?;
        for &(reg, orig) in &[
            (maxwell3d_reg::ZETA_BASE + 1, 0x0008_0000_u32),
            (maxwell3d_reg::ZETA_BASE + 2, 0x0A),
            (maxwell3d_reg::ZETA_SIZE_BASE, 64),
            (maxwell3d_reg::ZETA_SIZE_BASE + 1, 64),
        ] {
            write_reg(&mut eng, reg, 0, &mut ops)?;
            assert!(eng.decode_zeta(false)?.is_none());
            write_reg(&mut eng, reg, orig, &mut ops)?;
        }
        Ok(())
    }

    #[test]
    fn multiword_macro_wrap_and_bpp_helpers() -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 64, &mut ops)?;
        // Multi-word macro dispatch + bad arg method + macro_index % 128 wrap (0x0F00 -> slot 0).
        let set_addr = 1_u32 | (2 << 4) | (u32::from(maxwell3d_reg::CLEAR_SURFACE) << 14);
        let send_r1_exit = 1_u32 | (4 << 4) | (1 << 7) | (1 << 11);
        let nop = 1_u32 | (1 << 4);
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM_POINTER, 0, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM, set_addr, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM, send_r1_exit, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_INSTRUCTION_RAM, nop, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_START_ADDRESS_RAM_POINTER, 0, &mut ops)?;
        write_reg(&mut eng, LOAD_MME_START_ADDRESS_RAM, 0, &mut ops)?;

        // Bad arg method (0x0E02 instead of 0x0E01) fails closed.
        eng.call_method(
            pos(1),
            ch()?,
            dispatch(maxwell3d_reg::MACRO_REGISTERS_START, 0x3C, false),
            &mut ops,
        )?;
        assert_eq!(
            eng.call_method(
                pos(1),
                ch()?,
                dispatch(maxwell3d_reg::MACRO_REGISTERS_START + 2, 0, true),
                &mut ops,
            ),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "unexpected macro argument method"
            ))
        );
        // Valid 2-word dispatch at 0x0F00 (offset 0x100 -> 128 % 128 == 0).
        let before = ops.len();
        eng.call_method(
            pos(2),
            ch()?,
            dispatch(maxwell3d_reg::MACRO_REGISTERS_START + 0x100, 0x3C, false),
            &mut ops,
        )?;
        eng.call_method(
            pos(2),
            ch()?,
            dispatch(maxwell3d_reg::MACRO_REGISTERS_START + 0x101, 0, true),
            &mut ops,
        )?;
        assert_eq!(ops.len(), before + 1);
        assert_eq!(low_u16(0xABCD_1234), 0x1234);
        Ok(())
    }

    #[test]
    fn a_target_on_one_slice_of_a_volume_ends_with_its_last_run()
    -> Result<(), Box<dyn std::error::Error>> {
        // Ocarina (0400486024DEC000) renders 8 slices of a 16x8x8 volume at once, each as a target
        // of its own with the tile mode of the volume. They are 512 bytes apart, and the memory ends
        // with the volume.
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 16, 8, &mut ops)?;
        for (tile_mode, expected_bytes) in [(0x000, 512), (0x300, 512), (0x310, 1024)] {
            ops.clear();
            write_reg(&mut eng, maxwell3d_reg::RT_BASE + 5, tile_mode, &mut ops)?;
            write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x3C, &mut ops)?;
            let written = &ops[0].actually_written_attachments;
            assert_eq!(
                written[0].len(),
                ByteLen::new(expected_bytes),
                "{tile_mode:#x}"
            );
        }
        Ok(())
    }

    #[test]
    fn clear_surface_format_bpp_footprints_and_fail_closed_formats()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        // RT0: 64x8x1 block-linear (tile_mode = 0 -> block_height_log2 = 0, block_depth_log2 = 0).
        setup_rt0(&mut eng, 0x0001_0000, 64, 8, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::RT_BASE + 5, 0, &mut ops)?;

        let rt_cases: &[(u32, u64)] = &[
            (0xD5, 2048),
            (0xCF, 2048),
            (0xC6, 4096),
            (0xC7, 4096),
            (0xC8, 4096),
            (0xC9, 4096),
            (0xF2, 1024),
            (0xEB, 1024),
            (0xEC, 1024),
            (0xED, 1024),
            (0xEE, 1024),
            (0xEF, 1024),
            (0xF0, 1024),
            (0xF1, 1024),
            (0xF8, 1024),
            (0xC3, 8192),
            (0xC4, 8192),
            (0xC5, 8192),
            (0xF3, 512),
        ];
        for &(format, expected_bytes) in rt_cases {
            ops.clear();
            write_reg(&mut eng, maxwell3d_reg::RT_BASE + 4, format, &mut ops)?;
            write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x3C, &mut ops)?;
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].actually_written_attachments.len(), 1);
            assert_eq!(
                ops[0].actually_written_attachments[0].len(),
                ByteLen::new(expected_bytes),
                "rt format=0x{format:02x}"
            );
        }

        // Unsupported RT formats fail closed with InvalidEnumField; 0x0 is unbound RT.
        for bad_format in [0xD3, 0xE1, 0xF7, 0xFF] {
            write_reg(&mut eng, maxwell3d_reg::RT_BASE + 4, bad_format, &mut ops)?;
            assert_eq!(
                write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x3C, &mut ops),
                Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "render_target_format",
                        raw: bad_format,
                    }
                ))
            );
        }
        write_reg(&mut eng, maxwell3d_reg::RT_BASE + 4, 0x0, &mut ops)?;
        assert_eq!(
            write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x3C, &mut ops),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "CLEAR_SURFACE targets unbound RT"
            ))
        );

        // ZETA: 64x8x1 block-linear (tile_mode = 0).
        setup_zeta(&mut eng, 0x0008_0000, 64, 8, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::ZETA_BASE + 3, 0, &mut ops)?;
        let zeta_cases: &[(u32, u64)] = &[
            (0x17, 512),
            (0x13, 1024),
            (0x0A, 2048),
            (0x14, 2048),
            (0x15, 2048),
            (0x16, 2048),
            (0x18, 2048),
            (0x19, 4096),
        ];
        for &(format, expected_bytes) in zeta_cases {
            ops.clear();
            write_reg(&mut eng, maxwell3d_reg::ZETA_BASE + 2, format, &mut ops)?;
            write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x03, &mut ops)?;
            assert_eq!(ops.len(), 1);
            assert_eq!(ops[0].actually_written_attachments.len(), 1);
            assert_eq!(
                ops[0].actually_written_attachments[0].len(),
                ByteLen::new(expected_bytes),
                "zeta format=0x{format:02x}"
            );
        }

        // Unsupported depth formats fail closed with InvalidEnumField; 0x0 is unbound ZETA.
        for bad_depth in [0x12, 0x1A] {
            write_reg(&mut eng, maxwell3d_reg::ZETA_BASE + 2, bad_depth, &mut ops)?;
            assert_eq!(
                write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x03, &mut ops),
                Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "depth_format",
                        raw: bad_depth,
                    }
                ))
            );
        }
        write_reg(&mut eng, maxwell3d_reg::ZETA_BASE + 2, 0x0, &mut ops)?;
        assert_eq!(
            write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x03, &mut ops),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "CLEAR_SURFACE targets unbound ZETA"
            ))
        );
        Ok(())
    }

    #[test]
    fn topology_override_translation_and_depth_only_rt_control_zero()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 8, &mut ops)?;
        setup_zeta(&mut eng, 0x0008_0000, 64, 8, &mut ops)?;

        // [D37]: PrimitiveTopologyOverride -> DRAW_BEGIN PrimitiveTopology translation.
        // Set bit 16 on DRAW_BEGIN to verify the 16-bit topology mask on both fallback paths.
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, (1 << 16) | 6, &mut ops)?; // TriangleFan
        write_reg(
            &mut eng,
            maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL,
            1,
            &mut ops,
        )?;
        let valid_overrides: &[(u32, u32)] = &[
            (0x0, 0x6), // None -> fallback to DRAW_BEGIN
            (0x1, 0x0), // Points
            (0x2, 0x1), // Lines
            (0x3, 0x3), // LineStrip
            (0x4, 0x4), // Triangles
            (0x5, 0x5), // TriangleStrip
            (0xA, 0xA), // LinesAdjacency
            (0xB, 0xB), // LineStripAdjacency
            (0xC, 0xC), // TrianglesAdjacency
            (0xD, 0xD), // TriangleStripAdjacency
            (0xE, 0xE), // Patches
        ];
        for &(override_val, expected_topo) in valid_overrides {
            ops.clear();
            write_reg(
                &mut eng,
                maxwell3d_reg::TOPOLOGY_OVERRIDE,
                override_val,
                &mut ops,
            )?;
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
            assert!(
                matches!(
                    ops.last().map(|o| &o.kind),
                    Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == expected_topo
                ),
                "override=0x{override_val:x} expected=0x{expected_topo:x}"
            );
        }

        // Invalid PrimitiveTopologyOverride values fail closed when control == 1.
        for bad_override in [0x6, 0x9, 0xF, 0x1001] {
            write_reg(
                &mut eng,
                maxwell3d_reg::TOPOLOGY_OVERRIDE,
                bad_override,
                &mut ops,
            )?;
            assert_eq!(
                write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops),
                Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "topology_override",
                        raw: bad_override,
                    }
                ))
            );
        }
        // When control == 0 (UseInBeginMethods), invalid TOPOLOGY_OVERRIDE is ignored.
        write_reg(
            &mut eng,
            maxwell3d_reg::PRIMITIVE_TOPOLOGY_CONTROL,
            0,
            &mut ops,
        )?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) if state.topology == 6
        ));

        // [D39]: RT_CONTROL.count == 0 binds zero color RTs (depth-only pass) even when RT0 is valid.
        write_reg(&mut eng, maxwell3d_reg::RT_CONTROL, 0, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let op = ops.last().ok_or("missing depth-only draw")?;
        if let Maxwell3dOpKind::DrawArrays { state, .. } = &op.kind {
            assert_eq!(state.render_targets.len(), 0);
            let zeta = state.zeta.ok_or("expected bound zeta")?;
            assert_eq!(op.bound_attachments, vec![zeta.range]);
            assert_eq!(op.actually_written_attachments, vec![zeta.range]);
        } else {
            return Err("expected DrawArrays".into());
        }
        Ok(())
    }

    fn mme_nop() -> u32 {
        1_u32 | (1 << 4)
    }

    fn mme_set_addr_and_send_param(method: u16, exit: bool) -> u32 {
        1_u32 | (6 << 4) | (u32::from(exit) << 7) | (u32::from(method) << 14)
    }

    fn upload_macro(
        eng: &mut Maxwell3dEngine,
        slot: u32,
        start_word: u32,
        code: &[u32],
        ops: &mut Vec<Maxwell3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        write_reg(eng, LOAD_MME_INSTRUCTION_RAM_POINTER, start_word, ops)?;
        for &word in code {
            write_reg(eng, LOAD_MME_INSTRUCTION_RAM, word, ops)?;
        }
        write_reg(eng, LOAD_MME_START_ADDRESS_RAM_POINTER, slot, ops)?;
        write_reg(eng, LOAD_MME_START_ADDRESS_RAM, start_word, ops)?;
        Ok(())
    }

    fn run_macro(
        eng: &mut Maxwell3dEngine,
        slot: u16,
        params: &[u32],
        ops: &mut Vec<Maxwell3dOp>,
    ) -> Result<(), MaxwellFrontError> {
        let base_method = maxwell3d_reg::MACRO_REGISTERS_START.wrapping_add(slot.wrapping_mul(2));
        for (idx, &param) in params.iter().enumerate() {
            let method = if idx == 0 {
                base_method
            } else {
                base_method.wrapping_add(1)
            };
            let is_last = idx.saturating_add(1) == params.len();
            eng.call_method(pos(10), ch()?, dispatch(method, param, is_last), ops)?;
        }
        Ok(())
    }

    #[test]
    fn shadow_ram_control_direct_validation_replay_and_slot_update() -> Result<(), MaxwellFrontError>
    {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        assert_eq!(eng.regs().shadow_control(), ShadowRamControl::Track);

        // Track (0): writes shadow and active.
        write_reg(&mut eng, 0x0200, 0x1111, &mut ops)?;
        assert_eq!(eng.regs().read(0x0200), 0x1111);
        assert_eq!(eng.regs().read_shadow(0x0200), 0x1111);

        // Passthrough (2): updates shadow slot 0x0049 with raw argument, subsequent reg writes bypass shadow.
        write_reg(
            &mut eng,
            MAXWELL_3D_SHADOW_RAM_CONTROL,
            ShadowRamControl::Passthrough as u32,
            &mut ops,
        )?;
        assert_eq!(eng.regs().shadow_control(), ShadowRamControl::Passthrough);
        assert_eq!(
            eng.regs().read_shadow(MAXWELL_3D_SHADOW_RAM_CONTROL),
            ShadowRamControl::Passthrough as u32
        );
        write_reg(&mut eng, 0x0200, 0x2222, &mut ops)?;
        assert_eq!(eng.regs().read(0x0200), 0x2222);
        assert_eq!(eng.regs().read_shadow(0x0200), 0x1111);

        // Replay (3): restores shadow for 0x0200, and transitioning out of Replay uses raw argument (not replayed!).
        write_reg(
            &mut eng,
            MAXWELL_3D_SHADOW_RAM_CONTROL,
            ShadowRamControl::Replay as u32,
            &mut ops,
        )?;
        assert_eq!(eng.regs().shadow_control(), ShadowRamControl::Replay);
        assert_eq!(
            eng.regs().read_shadow(MAXWELL_3D_SHADOW_RAM_CONTROL),
            ShadowRamControl::Replay as u32
        );
        write_reg(&mut eng, 0x0200, 0xDEAD, &mut ops)?;
        assert_eq!(eng.regs().read(0x0200), 0x1111);

        write_reg(
            &mut eng,
            MAXWELL_3D_SHADOW_RAM_CONTROL,
            ShadowRamControl::Track as u32,
            &mut ops,
        )?;
        assert_eq!(eng.regs().shadow_control(), ShadowRamControl::Track);
        assert_eq!(
            eng.regs().read_shadow(MAXWELL_3D_SHADOW_RAM_CONTROL),
            ShadowRamControl::Track as u32
        );

        // Invalid ShadowRamControl (>= 4) fails closed WITHOUT mutating regs, shadow, dirty, or generation.
        let _ = eng.regs_mut().take_dirty_indices();
        let gen_before = eng.regs().generation();
        let reg_before = eng.regs().read(MAXWELL_3D_SHADOW_RAM_CONTROL);
        let shadow_before = eng.regs().read_shadow(MAXWELL_3D_SHADOW_RAM_CONTROL);
        assert_eq!(
            write_reg(&mut eng, MAXWELL_3D_SHADOW_RAM_CONTROL, 4, &mut ops),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "shadow_ram_control",
                    raw: 4,
                }
            ))
        );
        assert_eq!(eng.regs().shadow_control(), ShadowRamControl::Track);
        assert_eq!(eng.regs().read(MAXWELL_3D_SHADOW_RAM_CONTROL), reg_before);
        assert_eq!(
            eng.regs().read_shadow(MAXWELL_3D_SHADOW_RAM_CONTROL),
            shadow_before
        );
        assert_eq!(eng.regs().generation(), gen_before);
        assert!(!eng.regs().dirty().any_dirty());
        Ok(())
    }

    #[test]
    fn macro_sequential_replay_preserves_intermediate_clears_and_draws()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 64, &mut ops)?;
        setup_zeta(&mut eng, 0x0008_0000, 64, 64, &mut ops)?;

        // (a) Single macro emitting two distinct CLEAR_SURFACE ops with distinct intermediate state.
        let two_clears = [
            mme_set_addr_and_send_param(maxwell3d_reg::CLEAR_STENCIL, false),
            mme_set_addr_and_send_param(maxwell3d_reg::CLEAR_SURFACE, false),
            mme_set_addr_and_send_param(maxwell3d_reg::CLEAR_STENCIL, false),
            mme_set_addr_and_send_param(maxwell3d_reg::CLEAR_SURFACE, true),
            mme_nop(),
        ];
        upload_macro(&mut eng, 0, 0, &two_clears, &mut ops)?;
        run_macro(&mut eng, 0, &[0, 0x11, 0x3C, 0x22, 0x03], &mut ops)?;
        assert_eq!(ops.len(), 2);
        assert!(matches!(
            ops[0].kind,
            Maxwell3dOpKind::ClearSurface {
                color_mask: 0xF,
                clear_depth: false,
                clear_stencil: false,
                stencil: 0x11,
                ..
            }
        ));
        assert!(matches!(
            ops[1].kind,
            Maxwell3dOpKind::ClearSurface {
                color_mask: 0,
                clear_depth: true,
                clear_stencil: true,
                stencil: 0x22,
                ..
            }
        ));

        // (b) Single macro emitting VERTEX_BUFFER_COUNT=6 -> DRAW_END -> VERTEX_BUFFER_COUNT=3 -> DRAW_END.
        let two_draws = [
            mme_set_addr_and_send_param(maxwell3d_reg::VERTEX_BUFFER_COUNT, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_END, false),
            mme_set_addr_and_send_param(maxwell3d_reg::VERTEX_BUFFER_COUNT, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_END, true),
            mme_nop(),
        ];
        upload_macro(&mut eng, 1, 16, &two_draws, &mut ops)?;
        ops.clear();
        run_macro(&mut eng, 1, &[0, 6, 0, 3, 0], &mut ops)?;
        assert_eq!(ops.len(), 2);
        assert!(matches!(
            ops[0].kind,
            Maxwell3dOpKind::DrawArrays {
                vertex_count: 6,
                ..
            }
        ));
        assert!(matches!(
            ops[1].kind,
            Maxwell3dOpKind::DrawArrays {
                vertex_count: 3,
                ..
            }
        ));
        Ok(())
    }

    #[test]
    fn macro_replay_rolls_back_atomically_and_supports_load_mme()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0001_0000, 64, 64, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;

        // (c) Single macro emitting valid ops + state mutations followed by invalid ShadowRamControl
        // must atomically roll back regs, draw_indexed, mme, and out.
        let failing_macro = [
            mme_set_addr_and_send_param(maxwell3d_reg::CLEAR_STENCIL, false),
            mme_set_addr_and_send_param(maxwell3d_reg::CLEAR_SURFACE, false),
            mme_set_addr_and_send_param(maxwell3d_reg::INDEX_BUFFER_COUNT, false),
            mme_set_addr_and_send_param(LOAD_MME_START_ADDRESS_RAM_POINTER, false),
            mme_set_addr_and_send_param(LOAD_MME_START_ADDRESS_RAM, false),
            mme_set_addr_and_send_param(MAXWELL_3D_SHADOW_RAM_CONTROL, true),
            mme_nop(),
        ];
        upload_macro(&mut eng, 2, 32, &failing_macro, &mut ops)?;
        ops.clear();
        let stencil_before = eng.regs().read(maxwell3d_reg::CLEAR_STENCIL);
        let gen_before = eng.regs().generation();
        assert_eq!(eng.mme().macro_start_word(9), None);
        assert_eq!(
            run_macro(&mut eng, 2, &[0, 0x99, 0x3C, 12, 9, 0, 5], &mut ops),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "shadow_ram_control",
                    raw: 5,
                }
            ))
        );
        assert_eq!(ops.len(), 0);
        assert_eq!(
            eng.regs().read(maxwell3d_reg::CLEAR_STENCIL),
            stencil_before
        );
        assert_eq!(eng.regs().generation(), gen_before);
        assert_eq!(eng.mme().macro_start_word(9), None);
        // Verify draw_indexed was rolled back: subsequent DRAW_END emits DrawArrays, not DrawIndexed.
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays {
                vertex_count: 3,
                ..
            })
        ));

        // (d) Single macro emitting LOAD_MME_* updates self.mme and binds a runnable macro.
        let load_mme_macro = [
            mme_set_addr_and_send_param(LOAD_MME_INSTRUCTION_RAM_POINTER, false),
            mme_set_addr_and_send_param(LOAD_MME_INSTRUCTION_RAM, false),
            mme_set_addr_and_send_param(LOAD_MME_INSTRUCTION_RAM, false),
            mme_set_addr_and_send_param(LOAD_MME_START_ADDRESS_RAM_POINTER, false),
            mme_set_addr_and_send_param(LOAD_MME_START_ADDRESS_RAM, true),
            mme_nop(),
        ];
        upload_macro(&mut eng, 3, 48, &load_mme_macro, &mut ops)?;
        let dynamic_wfi = mme_set_addr_and_send_param(maxwell3d_reg::WAIT_FOR_IDLE, true);
        run_macro(
            &mut eng,
            3,
            &[0, 64, dynamic_wfi, mme_nop(), 7, 64],
            &mut ops,
        )?;
        assert_eq!(eng.mme().macro_start_word(7), Some(64));
        ops.clear();
        run_macro(&mut eng, 7, &[0, 0], &mut ops)?;
        assert_eq!(ops.len(), 1);
        assert!(matches!(
            ops[0].kind,
            Maxwell3dOpKind::Barrier {
                method: maxwell3d_reg::WAIT_FOR_IDLE,
            }
        ));
        Ok(())
    }

    #[test]
    fn inline_upload_via_puller_and_maxwell3d_emits_exact_payload_and_write_range()
    -> Result<(), Box<dyn std::error::Error>> {
        use viberden_hw_spec::maxwell::{MethodHeader, SubmissionMode, i2m_reg, puller_method};

        use crate::maxwell::{I2mLayout, I2mUploadOp, MaxwellOpKind, Puller, PullerLimits};

        let mut puller = Puller::new(PullerLimits::default())?;
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let channel = ch()?;
        let hdr =
            |mode: SubmissionMode, sub: u8, method: u16, count: u16| -> Result<u32, &'static str> {
                MethodHeader {
                    mode,
                    subchannel: sub,
                    method,
                    arg_or_count: count,
                }
                .encode()
                .ok_or("bad header")
            };

        let mut stream = Vec::new();
        stream.push(hdr(
            SubmissionMode::Increasing,
            0,
            puller_method::SET_OBJECT,
            1,
        )?);
        stream.push(MaxwellEngineClass::Maxwell3d as u32);
        // Methods 0x60..=0x64 = [4, 1, 0, 0x10000, 4]
        stream.push(hdr(
            SubmissionMode::Increasing,
            0,
            i2m_reg::LINE_LENGTH_IN,
            5,
        )?);
        stream.extend_from_slice(&[4, 1, 0, 0x10000, 4]);
        // Methods 0x6C..=0x6D = [1, 0x11223344]
        stream.push(hdr(SubmissionMode::Increasing, 0, i2m_reg::LAUNCH_EXEC, 2)?);
        stream.extend_from_slice(&[1, 0x1122_3344]);

        let mut puller_ops = Vec::new();
        puller.push_words(channel, WorkSeq::new(1), &stream, &mut puller_ops)?;
        puller.finish_submit()?;

        let mut ops_3d = Vec::new();
        for op in puller_ops {
            if let MaxwellOpKind::EngineMethod(d) = op.kind {
                eng.call_method(op.pos, op.channel, d, &mut ops_3d)?;
            }
        }
        assert_eq!(eng.active_upload_progress(), None);
        assert_eq!(ops_3d.len(), 1);
        let Some(op) = ops_3d.first() else {
            return Err("expected 1 op".into());
        };
        let expected_range = GpuVAddrRange::new(GpuVAddr::new(0x10000), ByteLen::new(4))?;
        assert_eq!(op.guest_memory_writes, vec![expected_range]);
        assert_eq!(op.reads.len(), 0);
        assert_eq!(op.bound_attachments.len(), 0);
        assert_eq!(op.actually_written_attachments.len(), 0);
        assert_eq!(
            op.kind,
            Maxwell3dOpKind::InlineUpload(I2mUploadOp {
                dst_va: GpuVAddr::new(0x10000),
                layout: I2mLayout::Linear {
                    pitch: 4,
                    line_length: 4,
                    line_count: 1,
                },
                bytes: vec![0x44, 0x33, 0x22, 0x11].into_boxed_slice(),
            })
        );
        let dummy_img = ImageHandle::from_raw_parts(1, 1).ok_or("bad image handle")?;
        let mut tracker = PassTracker::new();
        assert_eq!(op.evaluate_pass_tracker(&mut tracker, |_| dummy_img)?, None);
        Ok(())
    }

    #[test]
    fn inline_upload_fragmented_across_is_last_call_matches_single_packet()
    -> Result<(), Box<dyn std::error::Error>> {
        use viberden_hw_spec::maxwell::i2m_reg;

        let mut eng_single = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops_single = Vec::new();
        for (m, v) in [
            (i2m_reg::LINE_LENGTH_IN, 8),
            (i2m_reg::LINE_COUNT, 1),
            (i2m_reg::DST_ADDR_HIGH, 0),
            (i2m_reg::DST_ADDR_LOW, 0x20000),
            (i2m_reg::DST_PITCH, 8),
            (i2m_reg::LAUNCH_EXEC, 1),
        ] {
            write_reg(&mut eng_single, m, v, &mut ops_single)?;
        }
        assert_eq!(eng_single.active_upload_progress(), Some((0, 8)));

        // Non-increasing multi-word packet: first word has is_last_call = false, second has true.
        eng_single.call_method(
            pos(10),
            ch()?,
            dispatch(i2m_reg::LOAD_INLINE_DATA, 0x0403_0201, false),
            &mut ops_single,
        )?;
        assert_eq!(eng_single.active_upload_progress(), Some((4, 8)));
        assert_eq!(ops_single.len(), 0);

        eng_single.call_method(
            pos(11),
            ch()?,
            dispatch(i2m_reg::LOAD_INLINE_DATA, 0x0807_0605, true),
            &mut ops_single,
        )?;
        assert_eq!(eng_single.active_upload_progress(), None);
        assert_eq!(ops_single.len(), 1);
        let Some(single_op) = ops_single.first() else {
            return Err("expected 1 single op".into());
        };
        let expected_range = GpuVAddrRange::new(GpuVAddr::new(0x20000), ByteLen::new(8))?;
        assert_eq!(single_op.guest_memory_writes, vec![expected_range]);
        assert!(matches!(
            &single_op.kind,
            Maxwell3dOpKind::InlineUpload(up)
                if up.bytes.as_ref() == [1, 2, 3, 4, 5, 6, 7, 8]
        ));

        // Split across two separate 1-word packets (both is_last_call = true) produces identical op kind.
        let mut eng_split = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops_split = Vec::new();
        for (m, v) in [
            (i2m_reg::LINE_LENGTH_IN, 8),
            (i2m_reg::LINE_COUNT, 1),
            (i2m_reg::DST_ADDR_HIGH, 0),
            (i2m_reg::DST_ADDR_LOW, 0x20000),
            (i2m_reg::DST_PITCH, 8),
            (i2m_reg::LAUNCH_EXEC, 1),
            (i2m_reg::LOAD_INLINE_DATA, 0x0403_0201),
            (i2m_reg::LOAD_INLINE_DATA, 0x0807_0605),
        ] {
            write_reg(&mut eng_split, m, v, &mut ops_split)?;
        }
        assert_eq!(ops_split.len(), 1);
        let Some(split_op) = ops_split.first() else {
            return Err("expected 1 split op".into());
        };
        assert_eq!(split_op.kind, single_op.kind);
        assert_eq!(split_op.guest_memory_writes, single_op.guest_memory_writes);

        // Zero upload limit fails closed, and macro rollback restores inline upload state.
        assert!(matches!(
            Maxwell3dEngine::with_max_upload_bytes(MmeLimits::default(), 0),
            Err(MaxwellFrontError::InvalidLimit(
                "max_i2m_upload_bytes must be > 0"
            ))
        ));
        let failing_upload_macro = [
            mme_set_addr_and_send_param(i2m_reg::LINE_LENGTH_IN, false),
            mme_set_addr_and_send_param(i2m_reg::LINE_COUNT, false),
            mme_set_addr_and_send_param(i2m_reg::DST_ADDR_LOW, false),
            mme_set_addr_and_send_param(i2m_reg::LAUNCH_EXEC, false),
            mme_set_addr_and_send_param(MAXWELL_3D_SHADOW_RAM_CONTROL, true),
            mme_nop(),
        ];
        upload_macro(&mut eng_split, 4, 80, &failing_upload_macro, &mut ops_split)?;
        assert!(run_macro(&mut eng_split, 4, &[0, 8, 1, 0x30000, 1, 5], &mut ops_split).is_err());
        assert_eq!(eng_split.active_upload_progress(), None);
        Ok(())
    }

    #[test]
    fn decode_window_origin_and_surface_clip_for_clear_and_draws()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        // Bind RT[0] (linear 16x4), ZETA, RT_CONTROL, SURFACE_CLIP, WINDOW_ORIGIN.
        let rt_base = maxwell3d_reg::RT_BASE;
        for (m, v) in [
            (rt_base, 0),
            (rt_base + 1, 0x0010_0000),
            (rt_base + 2, 64),
            (rt_base + 3, 4),
            (rt_base + 4, 0xD5),
            (rt_base + 5, 1 << 12),
            (rt_base + 6, 1),
            (maxwell3d_reg::RT_CONTROL, 1),
            (maxwell3d_reg::SURFACE_CLIP_HORIZONTAL, (16 << 16) | 2),
            (maxwell3d_reg::SURFACE_CLIP_VERTICAL, (8 << 16) | 1),
            (maxwell3d_reg::WINDOW_ORIGIN, 0x11), // mode = LowerLeft (1), flip_y = true (bit 4)
            (maxwell3d_reg::CLEAR_SURFACE, 0x3C),
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::VERTEX_BUFFER_FIRST, 0),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::DRAW_END, 0),
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::INDEX_BUFFER_BASE, 0),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x0020_0000),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 2, 0),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x0020_000B),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 4, 2),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 5, 0),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 6, 3),
            (maxwell3d_reg::DRAW_END, 0),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }
        let expected_origin = Maxwell3dWindowOrigin {
            mode: Maxwell3dWindowOriginMode::LowerLeft,
            flip_y: true,
        };
        let expected_clip = Maxwell3dSurfaceClip {
            x: 2,
            width: 16,
            y: 1,
            height: 8,
        };
        assert_eq!(ops.len(), 3);
        let [clear_op, arrays_op, indexed_op] = ops.as_slice() else {
            return Err("expected 3 ops".into());
        };
        assert!(matches!(
            &clear_op.kind,
            Maxwell3dOpKind::ClearSurface { targets, .. }
                if targets.window_origin == expected_origin && targets.surface_clip == expected_clip
        ));
        assert!(matches!(
            &arrays_op.kind,
            Maxwell3dOpKind::DrawArrays { state, .. }
                if state.window_origin == expected_origin && state.surface_clip == expected_clip
        ));
        assert!(matches!(
            &indexed_op.kind,
            Maxwell3dOpKind::DrawIndexed { state, .. }
                if state.window_origin == expected_origin && state.surface_clip == expected_clip
        ));

        // Flip back to UpperLeft (0) with flip_y = false and verify decoding changes.
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::WINDOW_ORIGIN, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x3C, &mut ops)?;
        assert!(matches!(
            ops.first().map(|o| &o.kind),
            Some(Maxwell3dOpKind::ClearSurface { targets, .. })
                if targets.window_origin == Maxwell3dWindowOrigin::default()
        ));
        Ok(())
    }

    #[test]
    fn framebuffer_srgb_defaults_to_true_and_toggles_in_clear_and_draw()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        // Boot default is 1 without marking dirty or advancing generation.
        assert_eq!(eng.regs().read(maxwell3d_reg::FRAMEBUFFER_SRGB), 1);
        assert_eq!(eng.regs().read_shadow(maxwell3d_reg::FRAMEBUFFER_SRGB), 1);
        assert_eq!(eng.regs().generation(), 0);
        assert!(!eng.regs().dirty().any_dirty());

        // Replay mode preserves the power-on reset default of 1.
        let mut ops = Vec::new();
        write_reg(
            &mut eng,
            MAXWELL_3D_SHADOW_RAM_CONTROL,
            ShadowRamControl::Replay as u32,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::FRAMEBUFFER_SRGB, 0, &mut ops)?;
        assert_eq!(eng.regs().read(maxwell3d_reg::FRAMEBUFFER_SRGB), 1);
        write_reg(
            &mut eng,
            MAXWELL_3D_SHADOW_RAM_CONTROL,
            ShadowRamControl::Track as u32,
            &mut ops,
        )?;

        // Bind minimal RT[0] and verify default=true -> 0 -> 1 in ClearSurface and DrawArrays.
        for (m, v) in [
            (maxwell3d_reg::RT_BASE, 0),
            (maxwell3d_reg::RT_BASE + 1, 0x0010_0000),
            (maxwell3d_reg::RT_BASE + 2, 16),
            (maxwell3d_reg::RT_BASE + 3, 4),
            (maxwell3d_reg::RT_BASE + 4, 0xD6),
            (maxwell3d_reg::RT_BASE + 5, 1 << 12),
            (maxwell3d_reg::RT_CONTROL, 1),
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }

        for (set_val, expected) in [(None, true), (Some(0u32), false), (Some(1u32), true)] {
            ops.clear();
            if let Some(v) = set_val {
                write_reg(&mut eng, maxwell3d_reg::FRAMEBUFFER_SRGB, v, &mut ops)?;
            }
            write_reg(&mut eng, maxwell3d_reg::CLEAR_SURFACE, 0x3C, &mut ops)?;
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
            assert_eq!(ops.len(), 2);
            let [clear_op, draw_op] = ops.as_slice() else {
                return Err("expected 2 ops".into());
            };
            assert!(matches!(
                &clear_op.kind,
                Maxwell3dOpKind::ClearSurface { targets, .. }
                    if targets.framebuffer_srgb == expected
            ));
            assert!(matches!(
                &draw_op.kind,
                Maxwell3dOpKind::DrawArrays { state, .. }
                    if state.framebuffer_srgb == expected
            ));
        }
        Ok(())
    }

    #[test]
    fn draw_begin_and_vertex_array_instance_sequence_updates_base_instance_and_rolls_back()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        for (m, v) in [
            (maxwell3d_reg::RT_BASE, 0),
            (maxwell3d_reg::RT_BASE + 1, 0x0010_0000),
            (maxwell3d_reg::RT_BASE + 2, 16),
            (maxwell3d_reg::RT_BASE + 3, 4),
            (maxwell3d_reg::RT_BASE + 4, 0xD5),
            (maxwell3d_reg::RT_BASE + 5, 1 << 12),
            (maxwell3d_reg::RT_CONTROL, 1),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, 3),
            (maxwell3d_reg::INDEX_BUFFER_BASE, 0),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x0020_0000),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 2, 0),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x0020_000B),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 4, 2),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 5, 0),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }

        // 1) DrawArrays: First(0) -> 3, Subsequent(1) -> 4, Unchanged(2) -> 4, First(0) -> 3.
        let mut arrays_seq = Vec::new();
        for inst_mode in [0u32, 1, 2, 0] {
            ops.clear();
            write_reg(
                &mut eng,
                maxwell3d_reg::DRAW_BEGIN,
                (inst_mode << 26) | 4,
                &mut ops,
            )?;
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
            let [
                Maxwell3dOp {
                    kind: Maxwell3dOpKind::DrawArrays { state, .. },
                    ..
                },
            ] = ops.as_slice()
            else {
                return Err("expected DrawArrays".into());
            };
            arrays_seq.push((state.base_instance, state.draw_instance_offset));
        }
        assert_eq!(arrays_seq, [(3, 0), (4, 1), (4, 1), (3, 0)]);

        // 2) DrawIndexed: First(0) -> 3, Subsequent(1) -> 4, Unchanged(2) -> 4, First(0) -> 3.
        let mut indexed_seq = Vec::new();
        for inst_mode in [0u32, 1, 2, 0] {
            ops.clear();
            write_reg(
                &mut eng,
                maxwell3d_reg::DRAW_BEGIN,
                (inst_mode << 26) | 4,
                &mut ops,
            )?;
            write_reg(&mut eng, maxwell3d_reg::INDEX_BUFFER_COUNT, 3, &mut ops)?;
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
            let [
                Maxwell3dOp {
                    kind: Maxwell3dOpKind::DrawIndexed { state, .. },
                    ..
                },
            ] = ops.as_slice()
            else {
                return Err("expected DrawIndexed".into());
            };
            indexed_seq.push((state.base_instance, state.draw_instance_offset));
        }
        assert_eq!(indexed_seq, [(3, 0), (4, 1), (4, 1), (3, 0)]);

        // 3) Reserved instance_id == 3 fails closed with InvalidEnumField.
        assert_eq!(
            write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, (3 << 26) | 4, &mut ops),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "draw_begin_instance_id",
                    raw: 3,
                }
            ))
        );

        // 4) VERTEX_ARRAY_INSTANCE_FIRST / SUBSEQUENT reset & increment base_instance.
        ops.clear();
        let draw_arg = (4u32 << 28) | (3u32 << 16);
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_ARRAY_INSTANCE_FIRST,
            draw_arg,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT,
            draw_arg,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT,
            draw_arg,
            &mut ops,
        )?;
        let inst_vals: Vec<(u32, u32)> = ops
            .iter()
            .filter_map(|o| match &o.kind {
                Maxwell3dOpKind::DrawArrays { state, .. } => {
                    Some((state.base_instance, state.draw_instance_offset))
                }
                _ => None,
            })
            .collect();
        assert_eq!(inst_vals, [(3, 0), (4, 1), (5, 2)]);

        // 5) Overflow on GLOBAL_BASE_INSTANCE_INDEX = u32::MAX + offset > 0 fails closed.
        write_reg(
            &mut eng,
            maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX,
            u32::MAX,
            &mut ops,
        )?;
        assert_eq!(
            write_reg(
                &mut eng,
                maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT,
                draw_arg,
                &mut ops,
            ),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "base_instance overflow"
            ))
        );
        Ok(())
    }

    #[test]
    fn macro_draws_starting_at_subsequent_continue_the_instance_id()
    -> Result<(), Box<dyn std::error::Error>> {
        const FIRST: u32 = 4;
        const SUBSEQUENT: u32 = (1 << 26) | 4;
        // (first instance fetched, guest instance ID of it, instance count)
        fn instances(op: &Maxwell3dOp) -> (u32, u32, u32) {
            match &op.kind {
                Maxwell3dOpKind::DrawArrays { state, .. }
                | Maxwell3dOpKind::DrawIndexed { state, .. } => (
                    state.base_instance,
                    state.draw_instance_offset,
                    state.instance_count,
                ),
                other => panic!("expected a draw, got {other:?}"),
            }
        }
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        let mut setup = vec![
            (maxwell3d_reg::RT_BASE, 0),
            (maxwell3d_reg::RT_BASE + 1, 0x0010_0000),
            (maxwell3d_reg::RT_BASE + 2, 16),
            (maxwell3d_reg::RT_BASE + 3, 4),
            (maxwell3d_reg::RT_BASE + 4, 0xD5),
            (maxwell3d_reg::RT_BASE + 5, 1 << 12),
            (maxwell3d_reg::RT_CONTROL, 1),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, 3),
        ];
        setup.extend([
            (maxwell3d_reg::DRAW_BEGIN, FIRST),
            (maxwell3d_reg::DRAW_END, 0),
        ]);
        for (m, v) in setup {
            write_reg(&mut eng, m, v, &mut ops)?;
        }
        assert_eq!(ops.iter().map(instances).collect::<Vec<_>>(), [(3, 0, 1)]);

        // 1) Three `Subsequent` draws emitted by one macro coalesce into one instanced draw.
        let mme_prog = [
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_BEGIN, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_END, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_BEGIN, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_END, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_BEGIN, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_END, true),
            mme_nop(),
        ];
        upload_macro(&mut eng, 0, 0, &mme_prog, &mut ops)?;
        ops.clear();
        run_macro(
            &mut eng,
            0,
            &[0, SUBSEQUENT, 0, SUBSEQUENT, 0, SUBSEQUENT, 0],
            &mut ops,
        )?;
        assert_eq!(ops.iter().map(instances).collect::<Vec<_>>(), [(4, 1, 3)]);

        // 2) The draw after the macro counts on from its last instance.
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, SUBSEQUENT, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert_eq!(ops.iter().map(instances).collect::<Vec<_>>(), [(7, 4, 1)]);

        // 3) So do the draw macros the engine runs natively; the second brings its own base (9).
        for (m, v) in [
            (maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE + 1, 6),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x0020_0000),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }
        ops.clear();
        for (id, params) in [
            (
                crate::maxwell::mme_turing_hle::NativeMacroHleId::IndexedDraw,
                &[SUBSEQUENT, 0, 0x0020_0000, 1, 3][..],
            ),
            (
                crate::maxwell::mme_turing_hle::NativeMacroHleId::InstancedIndexedDraw,
                &[SUBSEQUENT, 3, 2, 0, 0, 9][..],
            ),
        ] {
            assert!(eng.try_run_direct_turing_hle(id, pos(0), ch()?, params, None, &mut ops,));
        }
        assert_eq!(
            ops.iter().map(instances).collect::<Vec<_>>(),
            [(8, 5, 1), (15, 6, 2)]
        );
        Ok(())
    }

    /// Sixteen-byte reports at `0x4000`, the only memory these tests can read.
    struct ReportBus([u32; 8]);

    impl crate::maxwell::GpuMemoryReader for ReportBus {
        fn read_gpu(
            &mut self,
            gpu_va: GpuVAddr,
            dst: &mut [u8],
        ) -> Result<(), crate::maxwell::GpuExecError> {
            let bytes: Vec<u8> = self.0.iter().flat_map(|w| w.to_le_bytes()).collect();
            let at = usize::try_from(gpu_va.get().wrapping_sub(0x4000)).unwrap_or(usize::MAX);
            let src = at
                .checked_add(dst.len())
                .and_then(|end| bytes.get(at..end))
                .ok_or(crate::maxwell::GpuExecError::UnmappedGpuVa {
                    gpu_va,
                    len: ByteLen::new(dst.len() as u64),
                })?;
            dst.copy_from_slice(src);
            Ok(())
        }
    }

    #[test]
    fn render_enable_decides_whether_draws_and_clears_are_executed()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::maxwell::mme_turing_hle::NativeMacroHleId;
        const SUBSEQUENT: u32 = (1 << 26) | 4;

        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0010_0000, 16, 4, &mut ops)?;
        for (m, v) in [
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE + 1, 6),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 1, 0x0020_0000),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 3, 0x0020_0005),
            (maxwell3d_reg::INDEX_BUFFER_BASE + 4, 1),
            (maxwell3d_reg::RENDER_ENABLE_ADDRESS_LOW, 0x4000),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }
        // Every way to ask for a draw or a clear: how many reach the renderer, and the instance the
        // next draw starts at.
        let mut run = |eng: &mut Maxwell3dEngine| -> Result<usize, Box<dyn std::error::Error>> {
            ops.clear();
            for (m, v) in [
                (maxwell3d_reg::CLEAR_SURFACE, 0x3C),
                (maxwell3d_reg::DRAW_BEGIN, 4),
                (maxwell3d_reg::DRAW_END, 0),
                (maxwell3d_reg::DRAW_BEGIN, SUBSEQUENT),
                (maxwell3d_reg::INDEX_BUFFER_COUNT, 3),
                (maxwell3d_reg::DRAW_END, 0),
                (maxwell3d_reg::VERTEX_ARRAY_INSTANCE_FIRST, 3 << 16),
                (maxwell3d_reg::VERTEX_ARRAY_INSTANCE_SUBSEQUENT, 3 << 16),
            ] {
                write_reg(eng, m, v, &mut ops)?;
            }
            for (id, params) in [
                (
                    NativeMacroHleId::IndexedDraw,
                    &[SUBSEQUENT, 0, 0x0020_0000, 1, 3][..],
                ),
                (
                    NativeMacroHleId::InstancedIndexedDraw,
                    &[SUBSEQUENT, 3, 2, 0, 0, 0][..],
                ),
            ] {
                assert!(eng.try_run_direct_turing_hle(id, pos(0), ch()?, params, None, &mut ops));
            }
            assert_eq!(eng.draw_instance_offset, 4);
            assert!(!eng.draw_indexed);
            Ok(ops.len())
        };
        let set_mode = |eng: &mut Maxwell3dEngine, mode: u32, reports: [u32; 8]| {
            eng.call_method_with_bus(
                pos(0),
                ch()?,
                dispatch(maxwell3d_reg::RENDER_ENABLE_MODE, mode, true),
                Some(&mut ReportBus(reports)),
                &mut Vec::new(),
            )
        };

        assert_eq!(run(&mut eng)?, 7, "a guest that never touches it draws");
        let same = [5, 6, 0, 0, 5, 6, 9, 9];
        let low_differs = [5, 6, 0, 0, 4, 6, 0, 0];
        let high_differs = [5, 6, 0, 0, 5, 7, 0, 0];
        for (mode, reports, executes) in [
            (0, same, false),
            (1, same, true),
            (2, same, true),
            (2, [0, 6, 1, 1, 1, 1, 1, 1], false),
            (2, [5, 0, 1, 1, 1, 1, 1, 1], false),
            (3, same, true),
            (3, low_differs, false),
            (3, high_differs, false),
            (4, same, false),
            (4, low_differs, true),
            (4, high_differs, true),
        ] {
            set_mode(&mut eng, mode, reports)?;
            let want = if executes { 7 } else { 0 };
            assert_eq!(run(&mut eng)?, want, "mode {mode} with {reports:?}");
        }

        // The override wins over the mode, whichever was written last.
        let mut none = Vec::new();
        write_reg(
            &mut eng,
            maxwell3d_reg::RENDER_ENABLE_OVERRIDE,
            2,
            &mut none,
        )?;
        assert_eq!(run(&mut eng)?, 0);
        set_mode(&mut eng, 0, same)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::RENDER_ENABLE_OVERRIDE,
            1,
            &mut none,
        )?;
        assert_eq!(run(&mut eng)?, 7);
        write_reg(
            &mut eng,
            maxwell3d_reg::RENDER_ENABLE_OVERRIDE,
            0,
            &mut none,
        )?;
        assert_eq!(run(&mut eng)?, 0);

        // A mode that does not exist and a condition that cannot be read are not guessed.
        assert!(set_mode(&mut eng, 5, same).is_err());
        assert!(
            write_reg(&mut eng, maxwell3d_reg::RENDER_ENABLE_MODE, 3, &mut none).is_err(),
            "no memory to read the condition from"
        );
        Ok(())
    }

    #[test]
    fn macros_that_write_render_enable_read_its_condition() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::maxwell::mme_turing_hle::NativeMacroHleId;
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        setup_rt0(&mut eng, 0x0010_0000, 16, 4, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::RENDER_ENABLE_ADDRESS_LOW,
            0x4000,
            &mut ops,
        )?;
        let equal = ReportBus([5, 6, 0, 0, 5, 6, 0, 0]);
        let differ = ReportBus([5, 6, 0, 0, 5, 7, 0, 0]);

        // The native macros decide 0 and 1 by themselves and leave the other modes to the program.
        for (id, params, mut bus, want) in [
            (
                NativeMacroHleId::RenderEnableMode,
                &[0][..],
                equal,
                Some(false),
            ),
            (
                NativeMacroHleId::RenderEnableMode,
                &[1][..],
                differ,
                Some(true),
            ),
        ] {
            assert!(eng.try_run_direct_turing_hle(
                id,
                pos(0),
                ch()?,
                params,
                Some(&mut bus),
                &mut ops
            ));
            assert_eq!(Some(eng.rendering_enabled()), want);
        }
        for (id, params) in [
            (NativeMacroHleId::RenderEnableMode, &[3][..]),
            (NativeMacroHleId::ConditionalRender, &[3, 0, 0x4000][..]),
        ] {
            let mut bus = ReportBus([5, 6, 0, 0, 5, 7, 0, 0]);
            assert!(!eng.try_run_direct_turing_hle(
                id,
                pos(0),
                ch()?,
                params,
                Some(&mut bus),
                &mut ops
            ));
            assert!(eng.rendering_enabled(), "a refused macro changes nothing");
        }
        for (p0, second, want) in [(1, 6, true), (1, 7, false), (0, 6, false), (0, 7, true)] {
            let mut bus = ReportBus([5, 6, 0, 0, 5, second, 0, 0]);
            assert!(eng.try_run_direct_turing_hle(
                NativeMacroHleId::ConditionalRender,
                pos(0),
                ch()?,
                &[p0, 0, 0x4000],
                Some(&mut bus),
                &mut ops,
            ));
            assert_eq!(eng.rendering_enabled(), want, "{p0} {second}");
        }

        // A program that writes the mode itself: the condition is read, and a later failure in the
        // same program takes it back.
        let program = [
            mme_set_addr_and_send_param(maxwell3d_reg::RENDER_ENABLE_MODE, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_BEGIN, true),
            mme_nop(),
        ];
        upload_macro(&mut eng, 0, 0, &program, &mut ops)?;
        let mut run = |eng: &mut Maxwell3dEngine, mode: u32, begin: u32, second: u32| {
            let mut bus = ReportBus([5, 6, 0, 0, 5, second, 0, 0]);
            let args = [0, mode, begin];
            for (i, &arg) in args.iter().enumerate() {
                let step = u16::from(i != 0);
                eng.call_method_with_bus(
                    pos(0),
                    ch()?,
                    dispatch(
                        maxwell3d_reg::MACRO_REGISTERS_START + step,
                        arg,
                        i + 1 == args.len(),
                    ),
                    Some(&mut bus),
                    &mut ops,
                )?;
            }
            Ok::<_, MaxwellFrontError>(())
        };
        run(&mut eng, 3, 4, 6)?;
        assert!(eng.rendering_enabled());
        run(&mut eng, 3, 4, 7)?;
        assert!(!eng.rendering_enabled());
        assert!(run(&mut eng, 3, (3 << 26) | 4, 6).is_err());
        assert!(!eng.rendering_enabled(), "the failed program is undone");
        Ok(())
    }

    /// A state is known when all of it is back, whatever was drawn in between.
    #[test]
    fn a_draw_state_that_comes_back_has_the_same_number() -> Result<(), Box<dyn std::error::Error>>
    {
        use crate::maxwell::back_op::Front3dOp;
        const SIZE: u16 = maxwell3d_reg::POINT_SIZE;
        const STREAM: u16 = maxwell3d_reg::VERTEX_STREAMS_BASE;
        const LIMIT: u16 = maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE;
        const START: u16 = STREAM + 2;

        #[derive(Debug, PartialEq, Eq)]
        enum Sent {
            Base(u64),
            Delta(u64),
        }
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut none = Vec::new();
        setup_rt0(&mut eng, 0x0010_0000, 16, 4, &mut none)?;
        let mut base_gen = None;
        let mut draw = |writes: &[(u16, u32)]| {
            let mut out = Vec::new();
            let draw = [
                (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
                (maxwell3d_reg::DRAW_BEGIN, 4),
                (maxwell3d_reg::DRAW_END, 0),
            ];
            for &(m, v) in writes.iter().chain(&draw) {
                let write = dispatch(m, v, true);
                eng.call_method_with_bus_fast(pos(0), ch()?, write, None, &mut out)?;
            }
            Ok::<_, MaxwellFrontError>(match out.as_slice() {
                [Front3dOp::DrawBase(base)] => {
                    base_gen = Some(base.gens.draw_state_gen);
                    Sent::Base(base.state_epoch)
                }
                [Front3dOp::DrawDelta(delta)] => {
                    assert_eq!(Some(delta.gens.draw_state_gen), base_gen);
                    Sent::Delta(delta.state_epoch)
                }
                other => panic!("{other:?}"),
            })
        };

        let Sent::Base(first) = draw(&[(SIZE, 1)])? else {
            panic!("the back has nothing yet");
        };
        assert_ne!(first, 0);
        let Sent::Base(second) = draw(&[(SIZE, 2)])? else {
            panic!("another state");
        };
        assert_ne!(first, second);
        assert_eq!(draw(&[])?, Sent::Delta(second));
        assert_eq!(draw(&[(SIZE, 1)])?, Sent::Base(first));
        assert_eq!(draw(&[(SIZE, 2), (SIZE, 1)])?, Sent::Delta(first));

        // A stream without memory is none, although the registers that count are the same.
        let stream = [
            (STREAM, (1 << 12) | 16),
            (START, 0x1000),
            (LIMIT + 1, 0x1FFF),
        ];
        let Sent::Base(with) = draw(&stream)? else {
            panic!("another state");
        };
        assert_eq!(draw(&[(START, 0x1800)])?, Sent::Delta(with));
        let Sent::Base(without) = draw(&[(START, 0)])? else {
            panic!("another layout");
        };
        assert!(![first, second, with].contains(&without));
        assert_eq!(draw(&[(START, 0x1000)])?, Sent::Base(with));
        Ok(())
    }

    #[test]
    fn a_number_never_stands_for_two_draw_states() {
        let mut numbers = DrawStateNumbers::default();
        let many = 3 * DrawStateNumbers::MAX_KNOWN as u64;
        let mut before = 0;
        for state in 0..many {
            let number = numbers.of(u128::from(state));
            assert!(number > before);
            assert_eq!(numbers.of(u128::from(state)), number);
            before = number;
        }
        assert!(numbers.known.len() <= DrawStateNumbers::MAX_KNOWN);
        assert!(numbers.of(0) > before, "forgotten, so it gets another one");
    }

    /// A reader ahead of the back: it cannot read a report, only ask what the back decided.
    struct AheadBus {
        paints: bool,
        asked: u32,
    }

    impl crate::maxwell::GpuMemoryReader for AheadBus {
        fn read_gpu(
            &mut self,
            _gpu_va: GpuVAddr,
            _dst: &mut [u8],
        ) -> Result<(), crate::maxwell::GpuExecError> {
            Err(crate::maxwell::GpuExecError::InvalidSurface(
                "must not read",
            ))
        }

        fn defers_render_conditions(&self) -> bool {
            true
        }

        fn render_condition(&mut self) -> Result<bool, crate::maxwell::GpuExecError> {
            self.asked = self.asked.saturating_add(1);
            Ok(self.paints)
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one engine goes through every way to ask for a render mode"
    )]
    fn a_front_ahead_of_the_back_marks_the_draws_under_a_condition()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::maxwell::RenderTest;
        use crate::maxwell::back_op::Front3dOp;
        use crate::maxwell::mme_turing_hle::NativeMacroHleId;
        const MODE: u16 = maxwell3d_reg::RENDER_ENABLE_MODE;

        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut none = Vec::new();
        setup_rt0(&mut eng, 0x0010_0000, 16, 4, &mut none)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut none)?;
        let mut bus = AheadBus {
            paints: true,
            asked: 0,
        };
        let write = |eng: &mut Maxwell3dEngine, bus: &mut AheadBus, m: u16, v: u32| {
            let mut out = Vec::new();
            eng.call_method_with_bus_fast(
                pos(0),
                ch()?,
                dispatch(m, v, true),
                Some(bus),
                &mut out,
            )?;
            Ok::<_, MaxwellFrontError>(out)
        };
        // Whether a clear and a draw are sent, and marked.
        let paint = |eng: &mut Maxwell3dEngine, bus: &mut AheadBus| {
            let mut marks = Vec::new();
            for (m, v) in [
                (maxwell3d_reg::CLEAR_SURFACE, 0x3C),
                (maxwell3d_reg::DRAW_BEGIN, 4),
                (maxwell3d_reg::DRAW_END, 0),
            ] {
                for op in write(eng, bus, m, v)? {
                    marks.push(match op {
                        Front3dOp::ClearSurface { conditional, .. } => conditional,
                        Front3dOp::DrawBase(base) => base.conditional,
                        Front3dOp::DrawDelta(delta) => delta.conditional,
                        other => panic!("{other:?}"),
                    });
                }
            }
            Ok::<_, MaxwellFrontError>(marks)
        };
        let conditional_render = |eng: &mut Maxwell3dEngine, bus: &mut AheadBus, p0: u32| {
            let mut out: Vec<Front3dOp> = Vec::new();
            assert!(eng.try_run_direct_turing_hle(
                NativeMacroHleId::ConditionalRender,
                pos(0),
                ch()?,
                &[p0, 0, 0x4000],
                Some(bus),
                &mut out,
            ));
            Ok::<_, MaxwellFrontError>(out)
        };
        let is_condition = |ops: &[Front3dOp], address: u64, want: RenderTest| {
            matches!(ops, [Front3dOp::RenderCondition { addr, test }]
                if addr.get() == address && *test == want)
        };

        assert_eq!(paint(&mut eng, &mut bus)?, [false, false]);
        write(
            &mut eng,
            &mut bus,
            maxwell3d_reg::RENDER_ENABLE_ADDRESS_LOW,
            0x5000,
        )?;
        for (mode, test) in [
            (2, RenderTest::Counted),
            (3, RenderTest::Equal),
            (4, RenderTest::Differ),
        ] {
            let ops = write(&mut eng, &mut bus, MODE, mode)?;
            assert!(is_condition(&ops, 0x5000, test), "{ops:?}");
            assert_eq!(paint(&mut eng, &mut bus)?, [true, true]);
        }
        // The override knows without asking.
        write(&mut eng, &mut bus, maxwell3d_reg::RENDER_ENABLE_OVERRIDE, 1)?;
        assert_eq!(paint(&mut eng, &mut bus)?, [false, false]);
        write(&mut eng, &mut bus, maxwell3d_reg::RENDER_ENABLE_OVERRIDE, 2)?;
        assert_eq!(paint(&mut eng, &mut bus)?, [] as [bool; 0]);
        write(&mut eng, &mut bus, maxwell3d_reg::RENDER_ENABLE_OVERRIDE, 0)?;
        assert_eq!(paint(&mut eng, &mut bus)?, [true, true]);
        write(&mut eng, &mut bus, MODE, 0)?;
        assert_eq!(paint(&mut eng, &mut bus)?, [] as [bool; 0]);

        // The macro writes 0 or 1 according to the reports, so nobody knows the register yet.
        for (p0, test) in [(0, RenderTest::Differ), (1, RenderTest::Equal)] {
            let ops = conditional_render(&mut eng, &mut bus, p0)?;
            assert!(is_condition(&ops, 0x4000, test), "{ops:?}");
            assert_eq!(paint(&mut eng, &mut bus)?, [true, true]);
        }
        assert_eq!(bus.asked, 0);

        // A program that reads the register gets what the macro would have left there, and only that
        // program asks the back for it.
        let instruction = |fields: &[(u32, u128)]| {
            let bits = fields.iter().fold(0_u128, |b, &(at, v)| b | (v << at));
            let word = |at: u32| u32::try_from((bits >> at) & 0xFFFF_FFFF).unwrap_or(0);
            [word(64), word(32), word(0)]
        };
        let idle = [
            (5, 24),
            (15, 24),
            (20, 24),
            (25, 24),
            (51, 24),
            (56, 24),
            (61, 24),
        ];
        let nop = instruction(&idle);
        let end = instruction(&[&idle[..], &[(0, 1)]].concat());
        // `STATE` (22) of a register, emitted to a plain one.
        let state = |of: u16, to: u16| {
            instruction(&[
                (5, 24),
                (10, 22),
                (15, 24),
                (20, 25),
                (25, 24),
                (30, u128::from(of)),
                (51, 24),
                (56, 24),
                (61, 24),
                (66, u128::from(to)),
                (82, 6),
                (85, 1),
            ])
        };
        let ampere = |eng: &mut Maxwell3dEngine, bus: &mut AheadBus, m: u16, v: u32| {
            let mut call = dispatch(m, v, true);
            call.class = MaxwellEngineClass::Ampere3d;
            eng.call_method_with_bus_fast(pos(0), ch()?, call, Some(bus), &mut Vec::new())
        };
        ampere(&mut eng, &mut bus, LOAD_MME_INSTRUCTION_RAM_POINTER, 0)?;
        let program = [
            state(MODE, 0x0D00),
            end,
            nop,
            state(0x0D01, 0x0D02),
            end,
            nop,
        ];
        for word in program.concat() {
            ampere(&mut eng, &mut bus, LOAD_MME_INSTRUCTION_RAM, word)?;
        }
        for (slot, start) in [(0, 0), (1, 3)] {
            ampere(&mut eng, &mut bus, LOAD_MME_START_ADDRESS_RAM_POINTER, slot)?;
            ampere(&mut eng, &mut bus, LOAD_MME_START_ADDRESS_RAM, start)?;
        }
        for paints in [true, false] {
            bus = AheadBus { paints, asked: 0 };
            conditional_render(&mut eng, &mut bus, 1)?;
            let other = u32::from(paints).wrapping_add(7);
            write(&mut eng, &mut bus, 0x0D01, other)?;
            ampere(
                &mut eng,
                &mut bus,
                maxwell3d_reg::MACRO_REGISTERS_START + 2,
                0,
            )?;
            assert_eq!(eng.regs().read(0x0D02), other);
            assert_eq!(bus.asked, 0, "a program that reads another register");
            for _ in 0..2 {
                ampere(&mut eng, &mut bus, maxwell3d_reg::MACRO_REGISTERS_START, 0)?;
                assert_eq!(eng.regs().read(0x0D00), u32::from(paints));
                assert_eq!(bus.asked, 1);
            }
            assert_eq!(eng.regs().read(MODE), u32::from(paints));
            assert_eq!(eng.rendering_enabled(), paints);
        }

        // Writing the mode back from its shadow reads it, also from a program that does both, but
        // to change the shadow control does not.
        // `ADD` of a parameter and nothing, to the register that the immediate tells.
        let send = |method: u16, last: u128| {
            instruction(&[
                (0, last),
                (5, 24),
                (15, 24),
                (20, 28),
                (25, 24),
                (30, u128::from(method)),
                (51, 24),
                (56, 24),
                (61, 24),
                (82, 5),
                (85, 1),
            ])
        };
        let program = [
            send(MAXWELL_3D_SHADOW_RAM_CONTROL, 0),
            send(MODE, 0),
            send(MAXWELL_3D_SHADOW_RAM_CONTROL, 1),
            nop,
            send(MAXWELL_3D_SHADOW_RAM_CONTROL, 0),
            send(MODE, 0),
            send(MAXWELL_3D_SHADOW_RAM_CONTROL, 0),
            state(MODE, 0x0D00),
            end,
            nop,
        ];
        ampere(&mut eng, &mut bus, LOAD_MME_INSTRUCTION_RAM_POINTER, 8)?;
        for word in program.concat() {
            ampere(&mut eng, &mut bus, LOAD_MME_INSTRUCTION_RAM, word)?;
        }
        ampere(&mut eng, &mut bus, LOAD_MME_START_ADDRESS_RAM_POINTER, 2)?;
        for start in [8, 12] {
            ampere(&mut eng, &mut bus, LOAD_MME_START_ADDRESS_RAM, start)?;
        }
        let call = |eng: &mut Maxwell3dEngine, bus: &mut AheadBus, slot: u16, params: [u32; 3]| {
            let first = maxwell3d_reg::MACRO_REGISTERS_START + slot * 2;
            let mut done = Ok(());
            for (at, param) in (0_u16..).zip(params) {
                let mut call = dispatch(first + at.min(1), param, at == 2);
                call.class = MaxwellEngineClass::Ampere3d;
                done = eng.call_method_with_bus_fast(
                    pos(0),
                    ch()?,
                    call,
                    Some(&mut *bus),
                    &mut Vec::new(),
                );
            }
            done
        };
        let mode = |eng: &Maxwell3dEngine| (eng.regs().read(MODE), eng.regs().read_shadow(MODE));
        for paints in [true, false] {
            let value = u32::from(paints);
            bus = AheadBus { paints, asked: 0 };
            conditional_render(&mut eng, &mut bus, 0)?;
            for control in [0, 2, 1, 3] {
                write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, control)?;
            }
            assert_eq!((mode(&eng), bus.asked), ((4, 4), 0));
            assert!(write(&mut eng, &mut bus, MODE, 7)?.is_empty());
            assert_eq!((mode(&eng), bus.asked), ((value, value), 1));
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 0)?;

            conditional_render(&mut eng, &mut bus, 0)?;
            call(&mut eng, &mut bus, 2, [3, 7, 0])?;
            assert_eq!((mode(&eng), bus.asked), ((value, value), 2));

            // The macro is undone, but not what others did before it.
            conditional_render(&mut eng, &mut bus, 0)?;
            assert!(call(&mut eng, &mut bus, 2, [3, 7, 9]).is_err());
            assert_eq!((mode(&eng), bus.asked), ((value, value), 3));
            assert_eq!(eng.rendering_enabled(), paints);
            ampere(&mut eng, &mut bus, maxwell3d_reg::MACRO_REGISTERS_START, 0)?;
            assert_eq!((eng.regs().read(0x0D00), bus.asked), (value, 3));

            // A write that is not tracked leaves the shadow alone, whatever it has.
            write(&mut eng, &mut bus, MODE, 4)?;
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 2)?;
            conditional_render(&mut eng, &mut bus, 0)?;
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 0)?;
            assert_eq!((mode(&eng), bus.asked), ((4, 4), 3));
            ampere(&mut eng, &mut bus, maxwell3d_reg::MACRO_REGISTERS_START, 0)?;
            assert_eq!((mode(&eng), bus.asked), ((value, 4), 4));

            // So the shadow goes on to stand in for the value of a mode that others wrote over.
            conditional_render(&mut eng, &mut bus, 0)?;
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 2)?;
            write(&mut eng, &mut bus, MODE, 1)?;
            assert_eq!((mode(&eng), bus.asked), ((1, 4), 4));
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 3)?;
            write(&mut eng, &mut bus, MODE, 7)?;
            assert_eq!((mode(&eng), bus.asked), ((value, value), 5));

            // A program that writes it back and then reads the mode reads the shadow.
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 0)?;
            conditional_render(&mut eng, &mut bus, 0)?;
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 2)?;
            write(&mut eng, &mut bus, MODE, 1)?;
            call(&mut eng, &mut bus, 3, [3, 7, 0])?;
            assert_eq!((eng.regs().read(0x0D00), bus.asked), (value, 6));

            // The next condition is not the one that the shadow is about.
            for by_macro in [true, false] {
                bus.asked = 0;
                write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 0)?;
                conditional_render(&mut eng, &mut bus, 0)?;
                write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 2)?;
                let ops = if by_macro {
                    conditional_render(&mut eng, &mut bus, 1)?
                } else {
                    write(&mut eng, &mut bus, MODE, 3)?
                };
                assert!(matches!(ops[..], [Front3dOp::RenderCondition { .. }]));
                assert_eq!((mode(&eng), bus.asked), ((3, value), 1));
                assert_eq!(eng.render_mode_stand_ins.register, by_macro);
                assert!(!eng.render_mode_stand_ins.shadow);
            }
            write(&mut eng, &mut bus, MAXWELL_3D_SHADOW_RAM_CONTROL, 0)?;
        }

        // A mode written after the macro is the mode.
        bus.asked = 0;
        conditional_render(&mut eng, &mut bus, 0)?;
        write(&mut eng, &mut bus, MODE, 1)?;
        ampere(&mut eng, &mut bus, maxwell3d_reg::MACRO_REGISTERS_START, 0)?;
        assert_eq!((eng.regs().read(0x0D00), bus.asked), (1, 0));
        Ok(())
    }

    #[test]
    fn mme_macro_failure_rolls_back_draw_instance_offset() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        for (m, v) in [
            (maxwell3d_reg::RT_BASE, 0),
            (maxwell3d_reg::RT_BASE + 1, 0x0010_0000),
            (maxwell3d_reg::RT_BASE + 2, 16),
            (maxwell3d_reg::RT_BASE + 3, 4),
            (maxwell3d_reg::RT_BASE + 4, 0xD5),
            (maxwell3d_reg::RT_BASE + 5, 1 << 12),
            (maxwell3d_reg::RT_CONTROL, 1),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::GLOBAL_BASE_INSTANCE_INDEX, 3),
            (maxwell3d_reg::DRAW_BEGIN, 4),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }
        // Load macro 0: emit DRAW_BEGIN(Subsequent), then emit DRAW_BEGIN(reserved=3) to fail.
        let mme_prog = [
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_BEGIN, false),
            mme_set_addr_and_send_param(maxwell3d_reg::DRAW_BEGIN, true),
            mme_nop(),
        ];
        upload_macro(&mut eng, 0, 0, &mme_prog, &mut ops)?;
        assert!(run_macro(&mut eng, 0, &[0, (1 << 26) | 4, (3 << 26) | 4], &mut ops).is_err());
        // Verify draw_instance_offset was rolled back to 0 (Unchanged still yields base 3, not 4!).
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, (2 << 26) | 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.as_slice(),
            [Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            }] if state.base_instance == 3
        ));
        Ok(())
    }

    #[test]
    fn stencil_state_boot_defaults_and_two_side_decoding() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        for (m, v) in [
            (maxwell3d_reg::RT_BASE, 0),
            (maxwell3d_reg::RT_BASE + 1, 0x0010_0000),
            (maxwell3d_reg::RT_BASE + 2, 16),
            (maxwell3d_reg::RT_BASE + 3, 4),
            (maxwell3d_reg::RT_BASE + 4, 0xD5),
            (maxwell3d_reg::RT_BASE + 5, 1 << 12),
            (maxwell3d_reg::RT_CONTROL, 1),
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays".into());
        };
        assert!(!state.stencil_enable);
        assert!(state.stencil_state.two_side_enable);
        assert_eq!(state.stencil_state.front.op_fail, 1);
        assert_eq!(state.stencil_state.front.func, 0x207);
        assert_eq!(state.stencil_state.front.func_mask, 0xFFFF_FFFF);
        assert_eq!(state.stencil_state.front.write_mask, 0xFFFF_FFFF);
        assert_eq!(state.stencil_state.back, state.stencil_state.front);

        // Configure distinct front & back stencil with two_side_enable = 1.
        for (m, v) in [
            (maxwell3d_reg::STENCIL_ENABLE, 1),
            (maxwell3d_reg::STENCIL_FRONT_OP_FAIL, 0x1E00),
            (maxwell3d_reg::STENCIL_FRONT_OP_ZFAIL, 0x1E02),
            (maxwell3d_reg::STENCIL_FRONT_OP_ZPASS, 0x1E01),
            (maxwell3d_reg::STENCIL_FRONT_OP_FUNC, 0x202),
            (maxwell3d_reg::STENCIL_FRONT_REF, 0x5A),
            (maxwell3d_reg::STENCIL_FRONT_FUNC_MASK, 0xF0),
            (maxwell3d_reg::STENCIL_FRONT_MASK, 0x0F),
            (maxwell3d_reg::STENCIL_BACK_OP_FAIL, 2),
            (maxwell3d_reg::STENCIL_BACK_OP_ZFAIL, 6),
            (maxwell3d_reg::STENCIL_BACK_OP_ZPASS, 8),
            (maxwell3d_reg::STENCIL_BACK_OP_FUNC, 0x205),
            (maxwell3d_reg::STENCIL_BACK_REF, 0x33),
            (maxwell3d_reg::STENCIL_BACK_FUNC_MASK, 0x7F),
            (maxwell3d_reg::STENCIL_BACK_MASK, 0xAA),
        ] {
            write_reg(&mut eng, m, v, &mut ops)?;
        }
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays".into());
        };
        assert!(state.stencil_enable);
        assert!(state.stencil_state.two_side_enable);
        assert_eq!(
            state.stencil_state.front,
            Maxwell3dStencilFaceState {
                op_fail: 0x1E00,
                op_zfail: 0x1E02,
                op_zpass: 0x1E01,
                func: 0x202,
                reference: 0x5A,
                func_mask: 0xF0,
                write_mask: 0x0F,
            }
        );
        assert_eq!(
            state.stencil_state.back,
            Maxwell3dStencilFaceState {
                op_fail: 2,
                op_zfail: 6,
                op_zpass: 8,
                func: 0x205,
                reference: 0x33,
                func_mask: 0x7F,
                write_mask: 0xAA,
            }
        );

        // Disabling STENCIL_TWO_SIDE_ENABLE mirrors front into back.
        write_reg(
            &mut eng,
            maxwell3d_reg::STENCIL_TWO_SIDE_ENABLE,
            0,
            &mut ops,
        )?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays".into());
        };
        assert!(!state.stencil_state.two_side_enable);
        assert_eq!(state.stencil_state.back, state.stencil_state.front);
        Ok(())
    }

    #[test]
    fn vertex_stream_instanced_flag_is_distinct_from_divisor_zero()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        // Stream 0: not instanced, non-zero frequency reg ignored -> instanced=false, divisor=0.
        let s0 = maxwell3d_reg::VERTEX_STREAMS_BASE;
        write_reg(&mut eng, s0, (1 << 12) | 16, &mut ops)?;
        write_reg(&mut eng, s0 + 1, 0, &mut ops)?;
        write_reg(&mut eng, s0 + 2, 0x1000, &mut ops)?;
        write_reg(&mut eng, s0 + 3, 5, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE,
            0,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 1,
            0x10FF,
            &mut ops,
        )?;
        // Stream 1: instanced=true with frequency=0 -> instanced=true, divisor=0.
        let s1 = maxwell3d_reg::VERTEX_STREAMS_BASE + 4;
        write_reg(&mut eng, s1, (1 << 12) | 4, &mut ops)?;
        write_reg(&mut eng, s1 + 1, 0, &mut ops)?;
        write_reg(&mut eng, s1 + 2, 0x2000, &mut ops)?;
        write_reg(&mut eng, s1 + 3, 0, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 2,
            0,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 3,
            0x203F,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_INSTANCES_BASE + 1,
            1,
            &mut ops,
        )?;
        // Stream 2: instanced=true with frequency=1 -> instanced=true, divisor=1.
        let s2 = maxwell3d_reg::VERTEX_STREAMS_BASE + 8;
        write_reg(&mut eng, s2, (1 << 12) | 4, &mut ops)?;
        write_reg(&mut eng, s2 + 1, 0, &mut ops)?;
        write_reg(&mut eng, s2 + 2, 0x3000, &mut ops)?;
        write_reg(&mut eng, s2 + 3, 1, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 4,
            0,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 5,
            0x303F,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VERTEX_STREAM_INSTANCES_BASE + 2,
            1,
            &mut ops,
        )?;

        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays".into());
        };
        assert_eq!(state.vertex_streams.len(), 3);
        assert!(!state.vertex_streams[0].instanced);
        assert_eq!(state.vertex_streams[0].divisor, 0);
        assert!(state.vertex_streams[1].instanced);
        assert_eq!(state.vertex_streams[1].divisor, 0);
        assert!(state.vertex_streams[2].instanced);
        assert_eq!(state.vertex_streams[2].divisor, 1);
        Ok(())
    }

    #[test]
    fn mrt_rt_control_per_target_blend_and_color_mask_decoding()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        // Configure RT[0] and RT[2] (16x4 linear RGBA8).
        for (slot, addr) in [(0u16, 0x1000u32), (2, 0x2000)] {
            let base = maxwell3d_reg::RT_BASE + slot * 0x10;
            write_reg(&mut eng, base, 0, &mut ops)?;
            write_reg(&mut eng, base + 1, addr, &mut ops)?;
            write_reg(&mut eng, base + 2, 16, &mut ops)?;
            write_reg(&mut eng, base + 3, 4, &mut ops)?;
            write_reg(&mut eng, base + 4, 0xD5, &mut ops)?;
            write_reg(&mut eng, base + 5, 1 << 12, &mut ops)?;
        }
        // RT_CONTROL: count=2, map0=2, map1=0 -> 2 | (2 << 4) | (0 << 7) = 0x22.
        write_reg(&mut eng, maxwell3d_reg::RT_CONTROL, 2 | (2 << 4), &mut ops)?;
        // Per-target color masks & blend states.
        write_reg(&mut eng, maxwell3d_reg::COLOR_MASK_COMMON, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::COLOR_MASK_BASE, 0x1001, &mut ops)?; // R+A = 0x9
        write_reg(
            &mut eng,
            maxwell3d_reg::COLOR_MASK_BASE + 1,
            0x1010,
            &mut ops,
        )?; // G+A = 0xA
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_ENABLED,
            1,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::BLEND_ENABLE_BASE, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::BLEND_ENABLE_BASE + 1, 1, &mut ops)?;
        let b1 = maxwell3d_reg::BLEND_PER_TARGET_BASE + 8;
        write_reg(&mut eng, b1, 1, &mut ops)?; // separate_alpha
        write_reg(&mut eng, b1 + 1, 1, &mut ops)?; // Add
        write_reg(&mut eng, b1 + 2, 5, &mut ops)?; // SrcAlpha
        write_reg(&mut eng, b1 + 3, 6, &mut ops)?; // OneMinusSrcAlpha
        write_reg(&mut eng, b1 + 4, 2, &mut ops)?; // Subtract
        write_reg(&mut eng, b1 + 5, 2, &mut ops)?; // One
        write_reg(&mut eng, b1 + 6, 1, &mut ops)?; // Zero
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays".into());
        };
        assert_eq!(state.render_target_slots.len(), 2);
        assert_eq!(state.render_target_slots[0].unwrap().slot, 2);
        assert_eq!(state.render_target_slots[1].unwrap().slot, 0);
        assert_eq!(state.blend_states[0].color_write_mask, 0x9);
        assert!(!state.blend_states[0].enable);
        assert_eq!(state.blend_states[1].color_write_mask, 0xA);
        assert!(state.blend_states[1].enable);
        assert_eq!(state.blend_states[1].color_op, 1);
        assert_eq!(state.blend_states[1].alpha_op, 2);
        assert_eq!(state.blend_states[1].src_alpha_factor, 2);
        assert_eq!(state.blend_states[1].dst_alpha_factor, 1);

        // COLOR_MASK_COMMON = 1 shares COLOR_MASK[0] across all attachments.
        write_reg(&mut eng, maxwell3d_reg::COLOR_MASK_COMMON, 1, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays".into());
        };
        assert_eq!(state.blend_states[1].color_write_mask, 0x9);

        // Boundary: RT_CONTROL count == 8 with distinct map0..map7 = 0..7 succeeds.
        for slot in 0u16..8 {
            let base = maxwell3d_reg::RT_BASE + slot * maxwell3d_reg::RT_STRIDE;
            write_reg(
                &mut eng,
                base + 1,
                0x10_0000 + u32::from(slot) * 0x1000,
                &mut ops,
            )?;
            write_reg(&mut eng, base + 2, 16, &mut ops)?;
            write_reg(&mut eng, base + 3, 4, &mut ops)?;
            write_reg(&mut eng, base + 4, 0xD5, &mut ops)?;
            write_reg(&mut eng, base + 5, 1 << 12, &mut ops)?;
        }
        let rt_ctrl_8 =
            8u32 | (1 << 7) | (2 << 10) | (3 << 13) | (4 << 16) | (5 << 19) | (6 << 22) | (7 << 25);
        write_reg(&mut eng, maxwell3d_reg::RT_CONTROL, rt_ctrl_8, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for 8 RTs".into());
        };
        assert_eq!(state.render_target_slots.len(), 8);
        assert_eq!(state.render_targets.len(), 8);

        // Fail closed on RT_CONTROL count > 8 and duplicate slot mapping.
        write_reg(&mut eng, maxwell3d_reg::RT_CONTROL, 9, &mut ops)?;
        assert!(matches!(
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "rt_control count > 8"
            ))
        ));
        write_reg(&mut eng, maxwell3d_reg::RT_CONTROL, 2, &mut ops)?; // map0=0, map1=0
        assert!(matches!(
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "rt_control duplicate slot"
            ))
        ));
        Ok(())
    }

    #[test]
    fn blend_color_and_separate_alpha_boot_defaults() -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        write_reg(&mut eng, maxwell3d_reg::RT_BASE + 1, 0x10_0000, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::RT_BASE + 2, 16, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::RT_BASE + 3, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::RT_BASE + 4, 0xD5, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::RT_BASE + 5, 1 << 12, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::RT_CONTROL, 1, &mut ops)?;
        let bc = [
            0.25f32.to_bits(),
            0.5f32.to_bits(),
            0.75f32.to_bits(),
            1.0f32.to_bits(),
        ];
        for (i, &w) in bc.iter().enumerate() {
            write_reg(
                &mut eng,
                maxwell3d_reg::BLEND_COLOR_BASE + u16::try_from(i).unwrap(),
                w,
                &mut ops,
            )?;
        }
        // Write alpha_op/factors WITHOUT writing separate_alpha -> boot default separate_alpha = 1 preserves them.
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_ENABLED,
            1,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 1,
            0x8006,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 2,
            0xC001,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 3,
            0x4000,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 4,
            0x800B,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 5,
            0xC004,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::BLEND_PER_TARGET_BASE + 6,
            0x4001,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for blend_color".into());
        };
        assert_eq!(state.blend_color_bits, bc);
        assert_eq!(state.blend_states[0].color_op, 0x8006);
        assert_eq!(state.blend_states[0].alpha_op, 0x800B);
        assert_eq!(state.blend_states[0].src_alpha_factor, 0xC004);
        assert_eq!(state.blend_states[0].dst_alpha_factor, 0x4001);
        // Boot defaults on untouched RT1 (separate_alpha = 1, Add_D3D, One_D3D, Zero_D3D).
        assert_eq!(state.blend_states[1].color_op, 1);
        assert_eq!(state.blend_states[1].src_color_factor, 2);
        assert_eq!(state.blend_states[1].dst_color_factor, 1);
        assert_eq!(state.blend_states[1].alpha_op, 1);
        assert_eq!(state.blend_states[1].src_alpha_factor, 2);
        assert_eq!(state.blend_states[1].dst_alpha_factor, 1);

        // Explicitly setting separate_alpha = 0 mirrors color fields into alpha fields.
        write_reg(&mut eng, maxwell3d_reg::BLEND_PER_TARGET_BASE, 0, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for separate_alpha=0".into());
        };
        assert_eq!(state.blend_states[0].alpha_op, 0x8006);
        assert_eq!(state.blend_states[0].src_alpha_factor, 0xC001);
        assert_eq!(state.blend_states[0].dst_alpha_factor, 0x4000);
        Ok(())
    }

    #[test]
    fn draws_of_a_kind_that_is_not_implemented_are_counted_and_not_guessed()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        for (method, word) in [
            (maxwell3d_reg::DRAW_INLINE_INDEX, 2),
            (maxwell3d_reg::INLINE_INDEX_2X16, 0x0001_0000),
            (maxwell3d_reg::INLINE_INDEX_4X8, 0x0302_0100),
        ] {
            write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
            write_reg(&mut eng, method, word, &mut ops)?;
            ops.clear();
            write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
            assert_eq!(ops, [], "method {method:#x}");
        }
        write_reg(&mut eng, maxwell3d_reg::DRAW_TEXTURE_SRC_Y0, 0, &mut ops)?;
        assert_eq!(
            eng.take_undrawn(),
            Undrawn {
                inline_indexed: 3,
                textures: 1
            }
        );

        // The next draw is an ordinary one again.
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.as_slice(),
            [Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { .. },
                ..
            }]
        ));
        assert_eq!(eng.take_undrawn(), Undrawn::default());
        Ok(())
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one draw before the registers are written and one after"
    )]
    fn draw_decodes_point_size_and_point_sprite_registers() -> Result<(), Box<dyn std::error::Error>>
    {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 1, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for point defaults".into());
        };
        assert_eq!(state.point_size_bits, 1.0_f32.to_bits());
        assert_eq!(state.attribute_skip_mask, [0; 8]);
        assert!(!state.point_size_program_enable);
        assert!(!state.point_sprite_enable);
        assert!(!state.point_sprite_origin_top);

        write_reg(
            &mut eng,
            maxwell3d_reg::POINT_SIZE,
            8.0_f32.to_bits(),
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::POINT_SIZE_ATTRIBUTE,
            0x1B1,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::POINT_SPRITE_ENABLE, 1, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::POINT_SPRITE, 1 << 2, &mut ops)?;
        for word in 0..8 {
            write_reg(
                &mut eng,
                maxwell3d_reg::POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK_BASE + word,
                0x100 + u32::from(word),
                &mut ops,
            )?;
        }
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for point state".into());
        };
        assert_eq!(state.point_size_bits, 8.0_f32.to_bits());
        assert_eq!(
            state.attribute_skip_mask,
            [0x100, 0x101, 0x102, 0x103, 0x104, 0x105, 0x106, 0x107]
        );
        assert!(state.point_size_program_enable);
        assert!(state.point_sprite_enable);
        assert!(state.point_sprite_origin_top);
        assert!(state.rasterize_enable);
        assert!(!state.mandated_early_z);
        assert!(!state.depth_state.bounds_test_enable);
        assert_eq!(state.depth_state.bounds_min_bits, 0);
        assert_eq!(state.depth_state.bounds_max_bits, 1.0_f32.to_bits());

        write_reg(&mut eng, maxwell3d_reg::RASTERIZE_ENABLE, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::MANDATED_EARLY_Z, 1, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DEPTH_BOUNDS_ENABLE, 1, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::DEPTH_BOUNDS_BASE,
            0.25_f32.to_bits(),
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::DEPTH_BOUNDS_BASE + 1,
            0.75_f32.to_bits(),
            &mut ops,
        )?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for rasterize/depth_bounds".into());
        };
        assert!(!state.rasterize_enable);
        assert!(state.mandated_early_z);
        assert!(state.depth_state.bounds_test_enable);
        assert_eq!(state.depth_state.bounds_min_bits, 0.25_f32.to_bits());
        assert_eq!(state.depth_state.bounds_max_bits, 0.75_f32.to_bits());
        assert!(!state.alpha_test.enable);
        assert_eq!(state.alpha_test.func, 0x207);
        assert_eq!(state.alpha_test.ref_bits, 0);

        write_reg(&mut eng, maxwell3d_reg::ALPHA_TEST_ENABLED, 1, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::ALPHA_TEST_FUNC, 0x204, &mut ops)?; // Greater_GL
        write_reg(
            &mut eng,
            maxwell3d_reg::ALPHA_TEST_REF,
            0.5_f32.to_bits(),
            &mut ops,
        )?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for alpha_test".into());
        };
        assert!(state.alpha_test.enable);
        assert_eq!(state.alpha_test.func, 0x204);
        assert_eq!(state.alpha_test.ref_bits, 0.5_f32.to_bits());
        assert_eq!(state.viewport_swizzle_raw, 0x6420);
        assert!(state.viewport_scale_offset_enable);
        assert!(!state.depth_mode_minus_one_to_one);

        write_reg(
            &mut eng,
            maxwell3d_reg::VIEWPORT_TRANSFORM_BASE + 6,
            0x6430,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VIEWPORT_SCALE_OFFSET_ENABLED,
            0,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::DEPTH_MODE, 0, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for viewport_swizzle/depth_mode".into());
        };
        assert_eq!(state.viewport_swizzle_raw, 0x6430);
        assert!(!state.viewport_scale_offset_enable);
        assert!(state.depth_mode_minus_one_to_one);
        Ok(())
    }

    #[test]
    fn polygon_mode_offset_restart_and_logic_op_defaults_and_decode()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected default DrawArrays".into());
        };
        assert_eq!(state.polygon_mode_front, 0x1B02);
        assert_eq!(state.polygon_mode_back, 0x1B02);
        assert!(!state.polygon_offset.point_enable);
        assert!(!state.polygon_offset.line_enable);
        assert!(!state.polygon_offset.fill_enable);
        assert!(!state.primitive_restart.enable);
        assert!(!state.logic_op.enable);
        assert_eq!(state.logic_op.op, 0x1503);

        write_reg(
            &mut eng,
            maxwell3d_reg::POLYGON_MODE_FRONT,
            0x1B01,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::POLYGON_MODE_BACK, 0x1B00, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::POLYGON_OFFSET_POINT_ENABLE,
            1,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::POLYGON_OFFSET_LINE_ENABLE,
            1,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::POLYGON_OFFSET_FILL_ENABLE,
            1,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::SLOPE_SCALE_DEPTH_BIAS,
            1.5_f32.to_bits(),
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::DEPTH_BIAS,
            4.0_f32.to_bits(),
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::DEPTH_BIAS_CLAMP,
            0.25_f32.to_bits(),
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::PRIMITIVE_RESTART_ENABLE,
            1,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::PRIMITIVE_RESTART_INDEX,
            0xFFFF,
            &mut ops,
        )?;
        write_reg(&mut eng, maxwell3d_reg::LOGIC_OP_ENABLE, 1, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::LOGIC_OP_FUNC, 0x1506, &mut ops)?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for rasterizer/OM extras".into());
        };
        assert_eq!(state.polygon_mode_front, 0x1B01);
        assert_eq!(state.polygon_mode_back, 0x1B00);
        assert!(state.polygon_offset.point_enable);
        assert!(state.polygon_offset.line_enable);
        assert!(state.polygon_offset.fill_enable);
        assert_eq!(state.polygon_offset.slope_factor_bits, 1.5_f32.to_bits());
        assert_eq!(state.polygon_offset.depth_bias_bits, 4.0_f32.to_bits());
        assert_eq!(state.polygon_offset.clamp_bits, 0.25_f32.to_bits());
        assert!(state.primitive_restart.enable);
        assert_eq!(state.primitive_restart.index, 0xFFFF);
        assert!(state.logic_op.enable);
        assert_eq!(state.logic_op.op, 0x1506);
        Ok(())
    }

    #[test]
    fn viewport_clip_control_decodes_all_fields_and_power_on_defaults()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::Maxwell3dViewportClipControl;
        // Default power-on state: depth_range_far = 1.0, geometry_clip = FrustumXYZ (3) -> clamp off.
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for default viewport clip control".into());
        };
        assert_eq!(state.viewport.depth_near_bits, 0.0_f32.to_bits());
        assert_eq!(state.viewport.depth_far_bits, 1.0_f32.to_bits());
        assert_eq!(
            state.viewport.clip_control,
            Maxwell3dViewportClipControl::default()
        );
        assert_eq!(
            state.viewport.clip_control.depth_clamp_enable(),
            Some(false)
        );

        // Decode all bitfields from a packed raw register word.
        let raw = 1u32 | (2u32 << 1) | (1u32 << 3) | (1u32 << 4) | (1u32 << 7) | (2u32 << 11);
        write_reg(
            &mut eng,
            maxwell3d_reg::VIEWPORT_CLIP_CONTROL,
            raw,
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VIEWPORT_BASE + 2,
            0.25_f32.to_bits(),
            &mut ops,
        )?;
        write_reg(
            &mut eng,
            maxwell3d_reg::VIEWPORT_BASE + 3,
            0.75_f32.to_bits(),
            &mut ops,
        )?;
        ops.clear();
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let [
            Maxwell3dOp {
                kind: Maxwell3dOpKind::DrawArrays { state, .. },
                ..
            },
        ] = ops.as_slice()
        else {
            return Err("expected DrawArrays for explicit viewport clip control".into());
        };
        assert_eq!(state.viewport.depth_near_bits, 0.25_f32.to_bits());
        assert_eq!(state.viewport.depth_far_bits, 0.75_f32.to_bits());
        assert!(state.viewport.clip_control.min_z_zero_max_z_one);
        assert_eq!(state.viewport.clip_control.geometry_guardband_z, 2);
        assert!(state.viewport.clip_control.pixel_min_z_clamp);
        assert!(state.viewport.clip_control.pixel_max_z_clamp);
        assert_eq!(state.viewport.clip_control.geometry_guardband, 1);
        assert_eq!(state.viewport.clip_control.geometry_clip, 2);
        assert_eq!(state.viewport.clip_control.depth_clamp_enable(), Some(true));

        // Verify each bitfield of VIEWPORT_CLIP_CONTROL in isolation (zero vs single-field).
        let zero_cc = Maxwell3dViewportClipControl::from_raw(0);
        assert!(!zero_cc.min_z_zero_max_z_one);
        assert_eq!(zero_cc.geometry_guardband_z, 0);
        assert!(!zero_cc.pixel_min_z_clamp);
        assert!(!zero_cc.pixel_max_z_clamp);
        assert_eq!(zero_cc.geometry_guardband, 0);
        assert_eq!(zero_cc.geometry_clip, 0);

        let only_b0 = Maxwell3dViewportClipControl::from_raw(1 << 0);
        assert!(only_b0.min_z_zero_max_z_one);
        assert!(!only_b0.pixel_min_z_clamp);
        assert!(!only_b0.pixel_max_z_clamp);
        assert_eq!(only_b0.geometry_guardband_z, 0);

        let only_gbz = Maxwell3dViewportClipControl::from_raw(1 << 1);
        assert_eq!(only_gbz.geometry_guardband_z, 1);
        assert!(!only_gbz.min_z_zero_max_z_one);
        assert!(!only_gbz.pixel_min_z_clamp);

        let only_pmin = Maxwell3dViewportClipControl::from_raw(1 << 3);
        assert!(only_pmin.pixel_min_z_clamp);
        assert!(!only_pmin.min_z_zero_max_z_one);
        assert!(!only_pmin.pixel_max_z_clamp);

        let only_pmax = Maxwell3dViewportClipControl::from_raw(1 << 4);
        assert!(only_pmax.pixel_max_z_clamp);
        assert!(!only_pmax.min_z_zero_max_z_one);
        assert!(!only_pmax.pixel_min_z_clamp);

        // Verify all 8 3-bit geometry_clip values.
        for (gc, expected) in [
            (0u32, Some(true)),
            (1, Some(false)),
            (2, Some(true)),
            (3, Some(false)),
            (4, Some(true)),
            (5, Some(false)),
            (6, Some(true)),
            (7, None),
        ] {
            let decoded = Maxwell3dViewportClipControl::from_raw(gc << 11);
            assert_eq!(decoded.geometry_clip, u8::try_from(gc).unwrap());
            assert_eq!(decoded.depth_clamp_enable(), expected);
        }
        Ok(())
    }

    #[test]
    fn tcs_tes_gs_pipeline_stages_tessellation_and_draw_indirect_decoding()
    -> Result<(), MaxwellFrontError> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        assert!(!eng.has_optional_geometry_or_tess_stages());
        assert_eq!(Maxwell3dShaderSlot::VertexA.index(), 0);
        assert_eq!(Maxwell3dShaderSlot::VertexB.index(), 1);
        assert_eq!(Maxwell3dShaderSlot::TessControl.index(), 2);
        assert_eq!(Maxwell3dShaderSlot::TessEval.index(), 3);
        assert_eq!(Maxwell3dShaderSlot::Geometry.index(), 4);
        assert_eq!(Maxwell3dShaderSlot::Fragment.index(), 5);
        assert_eq!(
            Maxwell3dShaderSlot::VertexA.base_reg(),
            maxwell3d_reg::PIPELINES_BASE
        );
        assert_eq!(
            Maxwell3dShaderSlot::VertexB.base_reg(),
            maxwell3d_reg::PIPELINES_BASE + 0x10
        );
        assert_eq!(
            Maxwell3dShaderSlot::Fragment.base_reg(),
            maxwell3d_reg::PIPELINES_BASE + 0x50
        );
        assert!(eng.pipeline_stage(Maxwell3dShaderSlot::VertexB).enabled);

        // Enabling any single optional stage (TCS, TES, or GS) makes has_optional_geometry_or_tess_stages true.
        for base in [
            maxwell3d_reg::PIPELINE_TCS_BASE,
            maxwell3d_reg::PIPELINE_TES_BASE,
            maxwell3d_reg::PIPELINE_GS_BASE,
        ] {
            write_reg(&mut eng, base, 1, &mut ops)?;
            assert!(eng.has_optional_geometry_or_tess_stages());
            write_reg(&mut eng, base, 0, &mut ops)?;
            assert!(!eng.has_optional_geometry_or_tess_stages());
        }

        // Configure TCS (slot 2), TES (slot 3), GS (slot 4) with distinct offsets, reg counts, bind groups.
        for (base, prog_ty, off, regs, bg) in [
            (
                maxwell3d_reg::PIPELINE_TCS_BASE,
                2_u32,
                0x1200_u32,
                24_u32,
                1_u32,
            ),
            (maxwell3d_reg::PIPELINE_TES_BASE, 3, 0x2400, 32, 2),
            (maxwell3d_reg::PIPELINE_GS_BASE, 4, 0x3600, 40, 3),
        ] {
            write_reg(&mut eng, base, (prog_ty << 4) | 1, &mut ops)?;
            write_reg(&mut eng, base + 1, off, &mut ops)?;
            write_reg(&mut eng, base + 3, regs, &mut ops)?;
            write_reg(&mut eng, base + 4, bg, &mut ops)?;
        }
        assert!(eng.has_optional_geometry_or_tess_stages());
        let tcs = eng.tcs_stage();
        assert!(tcs.enabled);
        assert_eq!(tcs.program_type, 2);
        assert_eq!(tcs.offset, 0x1200);
        assert_eq!(tcs.register_count, 24);
        assert_eq!(tcs.binding_group, 1);

        let tes = eng.tes_stage();
        assert!(tes.enabled);
        assert_eq!(tes.program_type, 3);
        assert_eq!(tes.offset, 0x2400);
        assert_eq!(tes.register_count, 32);
        assert_eq!(tes.binding_group, 2);

        let gs = eng.gs_stage();
        assert!(gs.enabled);
        assert_eq!(gs.program_type, 4);
        assert_eq!(gs.offset, 0x3600);
        assert_eq!(gs.register_count, 40);
        assert_eq!(gs.binding_group, 3);
        Ok(())
    }

    #[test]
    fn tessellation_mode_levels_and_patch_vertices_decoding() -> Result<(), MaxwellFrontError> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        // Tessellation mode (Quads=2, FractionalEven=2, TrianglesCcw=3) + levels + patch vertices.
        write_reg(
            &mut eng,
            maxwell3d_reg::TESS_MODE,
            2 | (2 << 4) | (3 << 8),
            &mut ops,
        )?;
        for (i, val) in [1.0_f32, 2.0, 3.0, 4.0].iter().enumerate() {
            write_reg(
                &mut eng,
                maxwell3d_reg::TESS_LEVEL_OUTER_BASE + u16::try_from(i).unwrap(),
                val.to_bits(),
                &mut ops,
            )?;
        }
        for (i, val) in [5.0_f32, 6.0].iter().enumerate() {
            write_reg(
                &mut eng,
                maxwell3d_reg::TESS_LEVEL_INNER_BASE + u16::try_from(i).unwrap(),
                val.to_bits(),
                &mut ops,
            )?;
        }
        write_reg(&mut eng, maxwell3d_reg::PATCH_VERTICES, 4, &mut ops)?;
        let tess = eng.decode_tessellation_state()?;
        assert_eq!(tess.domain, Maxwell3dTessDomain::Quads);
        assert_eq!(tess.spacing, Maxwell3dTessSpacing::FractionalEven);
        assert_eq!(
            tess.output_primitives,
            Maxwell3dTessOutputPrimitives::TrianglesCcw
        );
        assert_eq!(
            tess.level_outer_bits,
            [
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
            ]
        );
        assert_eq!(
            tess.level_inner_bits,
            [5.0_f32.to_bits(), 6.0_f32.to_bits()]
        );
        assert_eq!(tess.patch_vertices, 4);

        // Cover remaining enum arms + reserved domain/spacing fail-closed.
        write_reg(&mut eng, maxwell3d_reg::TESS_MODE, 0, &mut ops)?;
        let t0 = eng.decode_tessellation_state()?;
        assert_eq!(t0.domain, Maxwell3dTessDomain::Isolines);
        assert_eq!(t0.spacing, Maxwell3dTessSpacing::Integer);
        assert_eq!(t0.output_primitives, Maxwell3dTessOutputPrimitives::Points);
        write_reg(
            &mut eng,
            maxwell3d_reg::TESS_MODE,
            1 | (1 << 4) | (1 << 8),
            &mut ops,
        )?;
        let t1 = eng.decode_tessellation_state()?;
        assert_eq!(t1.domain, Maxwell3dTessDomain::Triangles);
        assert_eq!(t1.spacing, Maxwell3dTessSpacing::FractionalOdd);
        assert_eq!(t1.output_primitives, Maxwell3dTessOutputPrimitives::Lines);
        write_reg(&mut eng, maxwell3d_reg::TESS_MODE, 2 << 8, &mut ops)?;
        assert_eq!(
            eng.decode_tessellation_state()?.output_primitives,
            Maxwell3dTessOutputPrimitives::TrianglesCw
        );
        write_reg(&mut eng, maxwell3d_reg::TESS_MODE, 3, &mut ops)?;
        assert!(matches!(
            eng.decode_tessellation_state(),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "tess_domain",
                    raw: 3,
                }
            ))
        ));
        write_reg(&mut eng, maxwell3d_reg::TESS_MODE, 3 << 4, &mut ops)?;
        assert!(matches!(
            eng.decode_tessellation_state(),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "tess_spacing",
                    raw: 3,
                }
            ))
        ));
        Ok(())
    }

    #[test]
    fn draw_indirect_command_and_range_decoding() -> Result<(), MaxwellFrontError> {
        let mut arr_bytes = Vec::new();
        for w in [36_u32, 2, 4, 7] {
            arr_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let arr_cmd = DrawArraysIndirectCommand::decode_le_bytes(&arr_bytes)?;
        assert_eq!(
            arr_cmd,
            DrawArraysIndirectCommand {
                count: 36,
                instance_count: 2,
                first: 4,
                base_instance: 7,
            }
        );
        assert!(DrawArraysIndirectCommand::decode_le_bytes(&arr_bytes[..12]).is_err());

        let mut idx_bytes = Vec::new();
        for w in [48_u32, 3, 6, (-5_i32).cast_unsigned(), 9] {
            idx_bytes.extend_from_slice(&w.to_le_bytes());
        }
        let idx_cmd = DrawElementsIndirectCommand::decode_le_bytes(&idx_bytes)?;
        assert_eq!(
            idx_cmd,
            DrawElementsIndirectCommand {
                count: 48,
                instance_count: 3,
                first_index: 6,
                base_vertex: -5,
                base_instance: 9,
            }
        );
        assert!(DrawElementsIndirectCommand::decode_le_bytes(&idx_bytes[..16]).is_err());

        // validate_indirect_draw_range checked range & fail-closed rejections.
        let r = validate_indirect_draw_range(GpuVAddr::new(0x10_0000), 3, 24, 16)?;
        assert_eq!(r.gpu_va(), GpuVAddr::new(0x10_0000));
        assert_eq!(r.len(), ByteLen::new(2 * 24 + 16));
        assert!(validate_indirect_draw_range(GpuVAddr::new(0x10_0000), 0, 16, 16).is_err());
        assert!(validate_indirect_draw_range(GpuVAddr::new(0x10_0000), 1, 12, 16).is_err());
        assert!(validate_indirect_draw_range(GpuVAddr::new(0x10_0000), 1, 16, 0).is_err());
        assert!(validate_indirect_draw_range(GpuVAddr::new(0x00FF_FFFF_FFF0), 2, 16, 16).is_err());
        Ok(())
    }

    #[test]
    fn user_clip_and_msaa_state_decoding() -> Result<(), MaxwellFrontError> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();

        // Power-on defaults: clip disabled, MSAA 1x1.
        assert_eq!(eng.user_clip_enable(), 0);
        assert_eq!(eng.user_clip_op(), 0);
        let msaa_def = eng.decode_msaa_state()?;
        assert!(!msaa_def.anti_alias_enable);
        assert_eq!(msaa_def.samples_mode, super::Maxwell3dMsaaMode::Ms1x1);
        assert!(!msaa_def.alpha_to_coverage);
        assert!(!msaa_def.alpha_to_one);

        // User clip planes: enable planes 0, 3, 7; mark planes 3 and 7 as Cull (bit 12 and bit 28).
        write_reg(&mut eng, maxwell3d_reg::USER_CLIP_ENABLE, 0x1089, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::USER_CLIP_OP,
            (1 << 12) | (1 << 28),
            &mut ops,
        )?;
        assert_eq!(eng.user_clip_enable(), 0x89);
        assert_eq!(eng.user_clip_op(), (1 << 12) | (1 << 28));
        let uc = eng.user_clip_state();
        for p in 0..8_u8 {
            assert_eq!(uc.is_plane_enabled(p), matches!(p, 0 | 3 | 7));
            assert_eq!(uc.is_plane_cull(p), matches!(p, 3 | 7));
        }
        assert!(!uc.is_plane_enabled(8));
        assert!(!uc.is_plane_cull(8));
        // With bit 0 set in op_raw, plane == 8 would wrap shift 32 -> 0 if `< 8` became `<= 8`.
        let uc_bit0 = super::Maxwell3dUserClipState {
            enable_mask: 0x01,
            op_raw: 0x01,
        };
        assert!(uc_bit0.is_plane_cull(0));
        assert!(!uc_bit0.is_plane_cull(8));

        // MSAA modes + sample_count + scale_xy + reserved rejection.
        for (raw, expected, samples, scale) in [
            (0_u32, super::Maxwell3dMsaaMode::Ms1x1, 1_u8, (1_u32, 1_u32)),
            (1, super::Maxwell3dMsaaMode::Ms2x1, 2, (2, 1)),
            (5, super::Maxwell3dMsaaMode::Ms2x1, 2, (2, 1)),
            (2, super::Maxwell3dMsaaMode::Ms2x2, 4, (2, 2)),
            (8, super::Maxwell3dMsaaMode::Ms2x2, 4, (2, 2)),
            (9, super::Maxwell3dMsaaMode::Ms2x2, 4, (2, 2)),
            (3, super::Maxwell3dMsaaMode::Ms4x2, 8, (4, 2)),
            (4, super::Maxwell3dMsaaMode::Ms4x2, 8, (4, 2)),
            (10, super::Maxwell3dMsaaMode::Ms4x2, 8, (4, 2)),
            (11, super::Maxwell3dMsaaMode::Ms4x2, 8, (4, 2)),
            (6, super::Maxwell3dMsaaMode::Ms4x4, 16, (4, 4)),
        ] {
            write_reg(
                &mut eng,
                maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE,
                raw,
                &mut ops,
            )?;
            let st = eng.decode_msaa_state()?;
            assert_eq!(st.samples_mode, expected);
            assert_eq!(st.samples_mode.sample_count(), samples);
            assert_eq!(st.samples_mode.scale_xy(), scale);
        }
        write_reg(&mut eng, maxwell3d_reg::ANTI_ALIAS_ENABLE, 1, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::ANTI_ALIAS_ALPHA_CONTROL,
            0x11,
            &mut ops,
        )?;
        let st = eng.decode_msaa_state()?;
        assert!(st.anti_alias_enable);
        assert!(st.alpha_to_coverage);
        assert!(st.alpha_to_one);

        for bad in [7_u32, 12, 0xFF] {
            write_reg(
                &mut eng,
                maxwell3d_reg::ANTI_ALIAS_SAMPLES_MODE,
                bad,
                &mut ops,
            )?;
            assert!(matches!(
                eng.decode_msaa_state(),
                Err(MaxwellFrontError::Spec(
                    MaxwellSpecError::InvalidEnumField {
                        field: "anti_alias_samples_mode",
                        raw,
                    }
                )) if raw == bad
            ));
        }
        Ok(())
    }

    #[test]
    fn ampere_0x600_vertex_stream_sizes_and_maxwell_stale_limits_match_tegra_hw()
    -> Result<(), Box<dyn std::error::Error>> {
        let ch = ChannelHandle::from_raw_parts(0, 1).ok_or("channel handle")?;
        let pos = WritePos::new(WorkSeq::new(1), 0);
        let write_amp = |eng: &mut Maxwell3dEngine,
                         method: u16,
                         arg: u32,
                         ops: &mut Vec<Maxwell3dOp>|
         -> Result<(), MaxwellFrontError> {
            eng.call_method(
                pos,
                ch,
                EngineMethodDispatch {
                    subchannel: 0,
                    class: MaxwellEngineClass::Ampere3d,
                    method,
                    argument: arg,
                    is_last_call: true,
                },
                ops,
            )
        };

        // 1. Ampere 3D (0xC797): vertex stream sizes come from 0x0600 (AMPERE_VERTEX_STREAM_SIZES_BASE = 0x0180),
        //    NOT legacy VERTEX_STREAM_LIMITS (0x1F00), which remains 0 (< start).
        let mut amp = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        // Stream 0: start = 0x0001_0020_0000, legacy limit = 0, native size = 0x1200, stride = 32.
        let s0 = maxwell3d_reg::VERTEX_STREAMS_BASE;
        write_amp(&mut amp, s0, (1 << 12) | 32, &mut ops)?;
        write_amp(&mut amp, s0 + 1, 0x01, &mut ops)?;
        write_amp(&mut amp, s0 + 2, 0x0020_0000, &mut ops)?;
        write_amp(
            &mut amp,
            maxwell3d_reg::AMPERE_VERTEX_STREAM_SIZES_BASE,
            0,
            &mut ops,
        )?;
        write_amp(
            &mut amp,
            maxwell3d_reg::AMPERE_VERTEX_STREAM_SIZES_BASE + 1,
            0x1200,
            &mut ops,
        )?;
        // Stream 1: enabled with non-zero start, native size = 0 -> empty/null stream, omitted.
        let s1 = maxwell3d_reg::VERTEX_STREAMS_BASE + 4;
        write_amp(&mut amp, s1, (1 << 12) | 16, &mut ops)?;
        write_amp(&mut amp, s1 + 1, 0x01, &mut ops)?;
        write_amp(&mut amp, s1 + 2, 0x0030_0000, &mut ops)?;
        // Stream 2: near top of 40-bit VA with unbounded sentinel size -> clamped cleanly to 40-bit top.
        let s2 = maxwell3d_reg::VERTEX_STREAMS_BASE + 8;
        write_amp(&mut amp, s2, (1 << 12) | 16, &mut ops)?;
        write_amp(&mut amp, s2 + 1, 0xFF, &mut ops)?;
        write_amp(&mut amp, s2 + 2, 0xFFFF_F000, &mut ops)?;
        write_amp(
            &mut amp,
            maxwell3d_reg::AMPERE_VERTEX_STREAM_SIZES_BASE + 4,
            0xFF,
            &mut ops,
        )?;
        write_amp(
            &mut amp,
            maxwell3d_reg::AMPERE_VERTEX_STREAM_SIZES_BASE + 5,
            0xFFFF_FFFF,
            &mut ops,
        )?;
        write_amp(&mut amp, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::DRAW_END, 0, &mut ops)?;

        let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.last().map(|o| &o.kind) else {
            return Err("expected Ampere DrawArrays".into());
        };
        assert!(state.is_ampere_shader);
        assert_eq!(state.vertex_streams.len(), 2);
        assert_eq!(state.vertex_streams[0].index, 0);
        assert_eq!(
            state.vertex_streams[0].gpu_va,
            GpuVAddr::new(0x0001_0020_0000)
        );
        assert_eq!(
            state.vertex_streams[0].limit,
            GpuVAddr::new(0x0001_0020_11FF)
        );
        assert_eq!(state.vertex_streams[0].range.len(), ByteLen::new(0x1200));
        assert_eq!(state.vertex_streams[0].stride, 32);
        assert_eq!(state.vertex_streams[1].index, 2);
        assert_eq!(
            state.vertex_streams[1].gpu_va,
            GpuVAddr::new(0x00FF_FFFF_F000)
        );
        assert_eq!(
            state.vertex_streams[1].limit,
            GpuVAddr::new(0x00FF_FFFF_FFFF)
        );
        assert_eq!(state.vertex_streams[1].range.len(), ByteLen::new(0x1000));

        // 2. Maxwell 3D (0xB197): valid stream 0 preserved while stale stream 1 (limit = 0 < start)
        //    is omitted cleanly rather than aborting the draw.
        let mut mx = Maxwell3dEngine::new(MmeLimits::default())?;
        ops.clear();
        write_reg(&mut mx, s0, (1 << 12) | 16, &mut ops)?;
        write_reg(&mut mx, s0 + 2, 0x0040_0000, &mut ops)?;
        write_reg(
            &mut mx,
            maxwell3d_reg::VERTEX_STREAM_LIMITS_BASE + 1,
            0x0040_00FF,
            &mut ops,
        )?;
        write_reg(&mut mx, s1, (1 << 12) | 16, &mut ops)?;
        write_reg(&mut mx, s1 + 2, 0x0050_0000, &mut ops)?;
        // Leave VERTEX_STREAM_LIMITS[1] = 0 (< start).
        write_reg(&mut mx, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.last().map(|o| &o.kind) else {
            return Err("expected Maxwell DrawArrays".into());
        };
        assert!(!state.is_ampere_shader);
        assert_eq!(state.vertex_streams.len(), 1);
        assert_eq!(state.vertex_streams[0].index, 0);
        assert_eq!(state.vertex_streams[0].range.len(), ByteLen::new(256));
        Ok(())
    }

    /// Ampere draws take the mesh registers while `SET_MESH_CONTROL` bit 0 is set; the header of the
    /// per-primitive outputs is the program of the geometry slot.
    #[test]
    fn ampere_draw_carries_the_mesh_registers_while_mesh_control_is_on()
    -> Result<(), Box<dyn std::error::Error>> {
        let write_as = |class, eng: &mut Maxwell3dEngine, writes: &[(u16, u32)]| {
            let mut ops = Vec::new();
            for &(method, argument) in writes {
                eng.call_method(
                    pos(0),
                    ch()?,
                    EngineMethodDispatch {
                        subchannel: 0,
                        class,
                        method,
                        argument,
                        is_last_call: true,
                    },
                    &mut ops,
                )?;
            }
            Ok::<_, MaxwellFrontError>(ops)
        };
        let mesh_of = |ops: &[Maxwell3dOp]| match ops.last().map(|op| &op.kind) {
            Some(Maxwell3dOpKind::DrawArrays { state, .. }) => Ok(state.mesh),
            _ => Err("expected DrawArrays"),
        };
        let turn_mesh_on = [
            (maxwell3d_reg::SET_MESH_CONTROL, 1),
            (ampere_3d_reg::SET_MESH_SHADER_A, 0x0012_3452),
            (ampere_3d_reg::SET_MESH_SHADER_B, 0x0200_0000),
            (ampere_3d_reg::SET_MESH_INIT_SHADER, 0x0040_1020),
        ];
        let draw = [
            (maxwell3d_reg::DRAW_BEGIN, 4),
            (maxwell3d_reg::VERTEX_BUFFER_COUNT, 3),
            (maxwell3d_reg::DRAW_END, 0),
        ];

        let mut ampere = Maxwell3dEngine::new(MmeLimits::default())?;
        write_as(MaxwellEngineClass::Ampere3d, &mut ampere, &turn_mesh_on)?;
        let ops = write_as(MaxwellEngineClass::Ampere3d, &mut ampere, &draw)?;
        let mesh = mesh_of(&ops)?.ok_or("the draw lost the mesh registers")?;
        assert_eq!(mesh.shader_a, 0x0012_3452);
        assert_eq!(mesh.shader_b, 0x0200_0000);
        assert_eq!(mesh.init, 0x0040_1020);
        assert_eq!(mesh.primitive_header, None);

        // Turning the mesh pipeline off gives a vertex draw again, whatever the other registers hold.
        write_as(
            MaxwellEngineClass::Ampere3d,
            &mut ampere,
            &[(maxwell3d_reg::SET_MESH_CONTROL, 0)],
        )?;
        let ops = write_as(MaxwellEngineClass::Ampere3d, &mut ampere, &draw)?;
        assert_eq!(mesh_of(&ops)?, None);

        // Maxwell has no mesh pipeline: the same register number means something else there.
        let mut maxwell = Maxwell3dEngine::new(MmeLimits::default())?;
        write_as(MaxwellEngineClass::Maxwell3d, &mut maxwell, &turn_mesh_on)?;
        let ops = write_as(MaxwellEngineClass::Maxwell3d, &mut maxwell, &draw)?;
        assert_eq!(mesh_of(&ops)?, None);
        Ok(())
    }

    #[test]
    fn ampere_index_buffer_size_and_maxwell_stale_limit() -> Result<(), Box<dyn std::error::Error>>
    {
        let ch = ChannelHandle::from_raw_parts(0, 1).ok_or("channel handle")?;
        let pos = WritePos::new(WorkSeq::new(1), 0);
        let write_amp = |eng: &mut Maxwell3dEngine,
                         method: u16,
                         arg: u32,
                         ops: &mut Vec<Maxwell3dOp>|
         -> Result<(), MaxwellFrontError> {
            eng.call_method(
                pos,
                ch,
                EngineMethodDispatch {
                    subchannel: 0,
                    class: MaxwellEngineClass::Ampere3d,
                    method,
                    argument: arg,
                    is_last_call: true,
                },
                ops,
            )
        };

        // 1. Ampere 3D (0xC797): index buffer byte size comes from SET_INDEX_BUFFER_SIZE_A/B
        //    (0x0238/0x023C -> 0x008E/0x008F), NOT legacy SET_INDEX_BUFFER_C/D (0x17D0/0x17D4).
        let mut amp = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        let ib = maxwell3d_reg::INDEX_BUFFER_BASE;
        let ib_sz = maxwell3d_reg::AMPERE_INDEX_BUFFER_SIZE_BASE;
        // Start VA = 0x0001_0040_0000, legacy limit = 0 (< start), native size = 0x0400, U16.
        write_amp(&mut amp, ib, 0x01, &mut ops)?;
        write_amp(&mut amp, ib + 1, 0x0040_0000, &mut ops)?;
        write_amp(&mut amp, ib + 4, 1, &mut ops)?;
        write_amp(&mut amp, ib + 5, 4, &mut ops)?;
        write_amp(&mut amp, ib_sz, 0, &mut ops)?;
        write_amp(&mut amp, ib_sz + 1, 0x0400, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::INDEX_BUFFER_COUNT, 36, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawIndexed {
                first_index: 4,
                index_count: 36,
                index_format_bytes: 2,
                index_buffer,
                state,
            }) if state.is_ampere_shader
                && index_buffer.gpu_va() == GpuVAddr::new(0x0001_0040_0000)
                && index_buffer.len() == ByteLen::new(0x0400)
        ));

        // Unbounded sentinel size near top of 40-bit VA clamps cleanly without overflow.
        write_amp(&mut amp, ib, 0xFF, &mut ops)?;
        write_amp(&mut amp, ib + 1, 0xFFFF_FC00, &mut ops)?;
        write_amp(&mut amp, ib_sz, 0xFF, &mut ops)?;
        write_amp(&mut amp, ib_sz + 1, 0xFFFF_FFFF, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::INDEX_BUFFER_COUNT, 6, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawIndexed { index_buffer, .. })
                if index_buffer.gpu_va() == GpuVAddr::new(0x00FF_FFFF_FC00)
                    && index_buffer.len() == ByteLen::new(0x0400)
        ));

        // Zero-byte Ampere index buffer is empty/null (no-op draw, no error).
        write_amp(&mut amp, ib_sz, 0, &mut ops)?;
        write_amp(&mut amp, ib_sz + 1, 0, &mut ops)?;
        let before_zero = ops.len();
        write_amp(&mut amp, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::INDEX_BUFFER_COUNT, 6, &mut ops)?;
        write_amp(&mut amp, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert_eq!(ops.len(), before_zero);

        // 2. Maxwell 3D (0xB197): stale limit < start is empty/null (no-op) and does not leak
        //    `draw_indexed` into a subsequent DrawArrays; valid inclusive limit still works.
        let mut mx = Maxwell3dEngine::new(MmeLimits::default())?;
        ops.clear();
        write_reg(&mut mx, ib + 1, 0x0050_0000, &mut ops)?;
        write_reg(&mut mx, ib + 3, 0x004F_FFFF, &mut ops)?;
        write_reg(&mut mx, ib + 4, 2, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::INDEX_BUFFER_COUNT, 6, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert_eq!(ops.len(), 0);
        // Subsequent non-indexed draw must decode as DrawArrays, not stale DrawIndexed.
        write_reg(&mut mx, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawArrays {
                vertex_count: 3,
                ..
            })
        ));
        // Restoring valid inclusive limit decodes DrawIndexed normally.
        write_reg(&mut mx, ib + 3, 0x0050_0017, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::INDEX_BUFFER_COUNT, 6, &mut ops)?;
        write_reg(&mut mx, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        assert!(matches!(
            ops.last().map(|o| &o.kind),
            Some(Maxwell3dOpKind::DrawIndexed {
                index_count: 6,
                index_format_bytes: 4,
                index_buffer,
                state,
                ..
            }) if !state.is_ampere_shader && index_buffer.len() == ByteLen::new(24)
        ));
        Ok(())
    }

    #[test]
    fn color_mask_depth_func_and_viewport_power_on_defaults() -> Result<(), MaxwellFrontError> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        let mut ops = Vec::new();
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 3, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.last().map(|o| &o.kind) else {
            panic!("expected DrawArrays op");
        };
        assert_eq!(state.blend_state.color_write_mask, 0x0F);
        for blend in &state.blend_states {
            assert_eq!(blend.color_write_mask, 0x0F);
        }
        assert_eq!(state.depth_state.compare_func, 0x0207);
        for vp in 0u16..16 {
            assert_eq!(
                eng.regs.read(
                    maxwell3d_reg::VIEWPORT_BASE
                        .wrapping_add(vp * 4)
                        .wrapping_add(3)
                ),
                1.0_f32.to_bits()
            );
            assert_eq!(
                eng.regs.read(
                    maxwell3d_reg::VIEWPORT_TRANSFORM_BASE
                        .wrapping_add(vp * 8)
                        .wrapping_add(6)
                ),
                0x6420
            );
        }
        Ok(())
    }

    #[test]
    fn transform_feedback_register_capture_and_fast_cache_invalidation()
    -> Result<(), MaxwellFrontError> {
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        eng.fast_draw_capture = true;
        let mut ops = Vec::new();
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 4, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.pop().map(|o| o.kind) else {
            panic!("expected DrawArrays");
        };
        assert!(state.transform_feedback.is_none());
        eng.recycle_draw_state(state, true);

        // Configure TFB buffer 0, control 0, layout 0 (Generic0.xyz + Generic1.x + Generic2.x = 5 varyings, stride 20).
        let buf0 = maxwell3d_reg::TRANSFORM_FEEDBACK_BUFFER_BASE;
        write_reg(&mut eng, buf0, 1, &mut ops)?;
        write_reg(&mut eng, buf0 + 1, 0x0000_0001, &mut ops)?;
        write_reg(&mut eng, buf0 + 2, 0x2000_0000, &mut ops)?;
        write_reg(&mut eng, buf0 + 3, 0x0000_4000, &mut ops)?;
        write_reg(&mut eng, buf0 + 4, 0x0000_0100, &mut ops)?;
        let ctrl0 = maxwell3d_reg::TRANSFORM_FEEDBACK_CONTROL_BASE;
        write_reg(&mut eng, ctrl0, 0, &mut ops)?;
        write_reg(&mut eng, ctrl0 + 1, 5, &mut ops)?;
        write_reg(&mut eng, ctrl0 + 2, 20, &mut ops)?;
        let lay0 = maxwell3d_reg::STREAM_OUT_LAYOUT_BASE;
        // bytes: [32, 33, 34, 36], [40, 0, 0, 0]
        write_reg(
            &mut eng,
            lay0,
            32 | (33 << 8) | (34 << 16) | (36 << 24),
            &mut ops,
        )?;
        write_reg(&mut eng, lay0 + 1, 40, &mut ops)?;
        write_reg(
            &mut eng,
            maxwell3d_reg::TRANSFORM_FEEDBACK_ENABLE,
            1,
            &mut ops,
        )?;

        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 10, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.pop().map(|o| o.kind) else {
            panic!("expected DrawArrays with TFB");
        };
        let tfb = state.transform_feedback.as_deref().expect("TFB captured");
        assert_eq!(
            tfb.buffers[0].effective_va_and_size(),
            Some((GpuVAddr::new(0x1_2000_0100), 0x4000))
        );
        assert_eq!(tfb.controls[0].varying_count, 5);
        assert_eq!(tfb.controls[0].stride, 20);
        assert_eq!(tfb.layout_attr(0, 0), Some(32));
        assert_eq!(tfb.layout_attr(0, 3), Some(36));
        assert_eq!(tfb.layout_attr(0, 4), Some(40));
        eng.recycle_draw_state(state, true);

        // Updating TFB start_offset must invalidate fast draw state cache.
        write_reg(&mut eng, buf0 + 4, 0x0000_0200, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_BEGIN, 0, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::VERTEX_BUFFER_COUNT, 10, &mut ops)?;
        write_reg(&mut eng, maxwell3d_reg::DRAW_END, 0, &mut ops)?;
        let Some(Maxwell3dOpKind::DrawArrays { state, .. }) = ops.pop().map(|o| o.kind) else {
            panic!("expected second DrawArrays with updated TFB");
        };
        assert_eq!(
            state
                .transform_feedback
                .as_deref()
                .and_then(|t| t.buffers[0].effective_va_and_size()),
            Some((GpuVAddr::new(0x1_2000_0200), 0x4000))
        );
        Ok(())
    }

    #[test]
    fn send_sync_static_assert() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<Maxwell3dOp>();
        assert_send_sync::<Maxwell3dEngine>();
        assert_eq!(super::DEFAULT_MAX_INLINE_UPLOAD_BYTES, 4_194_304);
    }

    #[test]
    fn carried_3d_macro_error_rollback_preserves_old_slot_and_releases_new_slot()
    -> Result<(), MaxwellFrontError> {
        use std::sync::Arc;

        use super::super::list_indirect::{
            DRAW_COUNT_REGISTER, DRAW_FIRST_REGISTER, ListSlotTable, placeholder,
        };
        use super::super::mme_turing::TuringMmeSharedContext;
        use super::Front3dOp;
        use viberden_hw_spec::maxwell::MaxwellEngineClass;
        use viberden_types::{ChannelHandle, WorkSeq};

        let encode_inst =
            |end_next: bool, imm0: u16, imm1: u16, out_mthd: u8, out_emit: u8| -> [u32; 3] {
                let mut bits = [0_u32; 3];
                let mut put = |low: u32, count: u32, val: u32| {
                    let mask = 1_u64.wrapping_shl(count).wrapping_sub(1);
                    let v = (u64::from(val) & mask).wrapping_shl(low % 32);
                    let word_idx = (low / 32) as usize;
                    let [b0, b1, b2, b3, b4, b5, b6, b7] = v.to_le_bytes();
                    bits[word_idx] |= u32::from_le_bytes([b0, b1, b2, b3]);
                    if word_idx < 2 {
                        bits[word_idx.wrapping_add(1)] |= u32::from_le_bytes([b4, b5, b6, b7]);
                    }
                };
                put(0, 1, u32::from(end_next));
                for lane in 0..2_u32 {
                    let base = lane.wrapping_mul(36);
                    put(15_u32.wrapping_add(base), 5, 24);
                    put(20_u32.wrapping_add(base), 5, 24);
                    put(25_u32.wrapping_add(base), 5, 24);
                }
                put(30, 16, u32::from(imm0));
                put(66, 16, u32::from(imm1));
                put(82, 3, u32::from(out_mthd));
                put(85, 4, u32::from(out_emit));
                [bits[2], bits[1], bits[0]]
            };

        // Macro 0 (PC 0): writes count=load0, first=load1 (valid carried draw).
        let ok_0 = encode_inst(false, DRAW_COUNT_REGISTER, 0, 5, 3);
        let ok_1 = encode_inst(true, DRAW_FIRST_REGISTER, 0, 5, 3);
        let ok_2 = encode_inst(false, 0, 0, 0, 0);
        // Macro 1 (PC 3): writes count=load0, first=load1, then writes invalid RENDER_ENABLE_MODE (0x00FF) -> Err!
        let fail_0 = encode_inst(false, DRAW_COUNT_REGISTER, 0, 5, 3);
        let fail_1 = encode_inst(false, DRAW_FIRST_REGISTER, 0, 5, 3);
        let fail_2 = encode_inst(true, maxwell3d_reg::RENDER_ENABLE_MODE, 0x00FF, 5, 6);
        let fail_3 = encode_inst(false, 0, 0, 0, 0);

        let mut ctx = TuringMmeSharedContext::default();
        ctx.graphics_mut()
            .write_upload_method(LOAD_MME_START_ADDRESS_RAM_POINTER, 0)
            .unwrap();
        ctx.graphics_mut()
            .write_upload_method(LOAD_MME_START_ADDRESS_RAM, 0)
            .unwrap();
        ctx.graphics_mut()
            .write_upload_method(LOAD_MME_START_ADDRESS_RAM, 3)
            .unwrap();
        ctx.graphics_mut()
            .write_upload_method(LOAD_MME_INSTRUCTION_RAM_POINTER, 0)
            .unwrap();
        for inst in [ok_0, ok_1, ok_2, fail_0, fail_1, fail_2, fail_3] {
            for word in inst {
                ctx.graphics_mut()
                    .write_upload_method(LOAD_MME_INSTRUCTION_RAM, word)
                    .unwrap();
            }
        }

        let shared = Arc::new(std::sync::Mutex::new(ctx));
        let mut eng = Maxwell3dEngine::new(MmeLimits::default())?;
        eng.set_shared_turing_context(shared);
        eng.ampere_mode = true;
        eng.regs.set_shadow_control(ShadowRamControl::Track);
        let table = Arc::new(ListSlotTable::new());
        eng.set_list_slots(Arc::clone(&table));

        let ch = ChannelHandle::from_raw_parts(1, 1).unwrap();
        // 1) Run valid carried draw macro 0 with slot_a under Track mode.
        let slot_a = table.acquire().expect("slot_a");
        let mut rel = Vec::new();
        assert!(
            eng.prepare_list_draw(maxwell3d_reg::MACRO_REGISTERS_START, slot_a, &mut rel)?
                .is_some()
        );
        let mut out_ok: Vec<Front3dOp> = Vec::new();
        eng.finish_macro_dispatch_with_params(
            WritePos::new(WorkSeq::new(1), 0),
            ch,
            maxwell3d_reg::MACRO_REGISTERS_START,
            &[placeholder(slot_a, 0), placeholder(slot_a, 1)],
            None,
            &mut out_ok,
        )?;
        assert_eq!(eng.regs.read(DRAW_COUNT_REGISTER), placeholder(slot_a, 0));
        assert_eq!(
            eng.regs.read_shadow(DRAW_COUNT_REGISTER),
            placeholder(slot_a, 0)
        );
        assert!(
            eng.list_draw_front
                .holds(DRAW_COUNT_REGISTER, placeholder(slot_a, 0))
        );
        assert!(
            eng.list_draw_front
                .holds_shadow(DRAW_COUNT_REGISTER, placeholder(slot_a, 0))
        );

        // 2) Run failing carried draw macro 1 with slot_b: must roll back regs + shadow + holders.
        let slot_b = table.acquire().expect("slot_b");
        rel.clear();
        assert!(
            eng.prepare_list_draw(maxwell3d_reg::MACRO_REGISTERS_START + 2, slot_b, &mut rel)?
                .is_some()
        );
        let mut out_err: Vec<Front3dOp> = Vec::new();
        let err = eng.finish_macro_dispatch_with_params(
            WritePos::new(WorkSeq::new(2), 0),
            ch,
            maxwell3d_reg::MACRO_REGISTERS_START + 2,
            &[placeholder(slot_b, 0), placeholder(slot_b, 1)],
            None,
            &mut out_err,
        );
        assert!(
            err.is_err(),
            "invalid RENDER_ENABLE_MODE 0x00FF must fail macro"
        );

        // Registers, shadow, and DrawListFront holders must all be restored to slot_a.
        assert_eq!(eng.regs.read(DRAW_COUNT_REGISTER), placeholder(slot_a, 0));
        assert_eq!(
            eng.regs.read_shadow(DRAW_COUNT_REGISTER),
            placeholder(slot_a, 0)
        );
        assert!(
            eng.list_draw_front
                .holds(DRAW_COUNT_REGISTER, placeholder(slot_a, 0))
        );
        assert!(
            eng.list_draw_front
                .holds_shadow(DRAW_COUNT_REGISTER, placeholder(slot_a, 0))
        );

        // Only slot_b should be released in `out_err`; slot_a must NEVER be released.
        let released: Vec<u16> = out_err
            .iter()
            .filter_map(|op| match op {
                Front3dOp::ReleaseListSlot { slot } => Some(*slot),
                _ => None,
            })
            .collect();
        assert_eq!(released, vec![u16::try_from(slot_b).unwrap()]);
        let _ = MaxwellEngineClass::Ampere3d;
        Ok(())
    }
}
