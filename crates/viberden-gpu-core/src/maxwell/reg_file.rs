//! Pure Maxwell shadow register bank, fixed dirty bitmask, and transactional MME register file.
//!
//! Implements single-consumer clear-on-read dirty tracking and value-compared generation counters
//! (`docs/architecture.md` §4.4), plus atomic commit/rollback MME transactions over Maxwell 3D's
//! `0xE00`-word register bank.

use std::collections::BTreeMap;

use viberden_hw_spec::maxwell::MaxwellSpecError;
use viberden_state::{SaveState, StateError, StateReader, StateWriter};

use super::{
    LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
    LOAD_MME_START_ADDRESS_RAM_POINTER, MaxwellFrontError, MmeRegisterFile,
};

/// Number of 32-bit registers in the Maxwell 3D (`0xB197`) register bank (`0xE00 = 3584`).
pub const MAXWELL_3D_REG_COUNT: usize = 0x0E00;
/// Number of 64-bit words in the Maxwell 3D dirty bitmask (`56 * 64 = 3584 == 0xE00`).
pub const MAXWELL_3D_DIRTY_WORDS: usize = 56;
/// `NVB197_SET_SHADOW_RAM_CONTROL` word offset (`0x0124 / 4`).
pub const MAXWELL_3D_SHADOW_RAM_CONTROL: u16 = 0x0049;

/// `NVB197_FALCON_FIRMWARE_CALL4` word offset (`0x2310 / 4`).
const FALCON_FIRMWARE_CALL4: u16 = 0x08C4;
/// `NVB197_SET_CONSTANT_BUFFER_OFFSET` word offset (`0x238C / 4`).
const CONST_BUFFER_OFFSET: u16 = 0x08E3;
/// First `NVB197_LOAD_CONSTANT_BUFFER_DATA` word offset (`0x2390 / 4`).
const CONST_BUFFER_DATA_FIRST: u16 = 0x08E4;
/// Last `NVB197_LOAD_CONSTANT_BUFFER_DATA` word offset (`0x23CC / 4`).
const CONST_BUFFER_DATA_LAST: u16 = 0x08F3;
/// `NVB197_SHADOW_SCRATCH[0]` word offset (`0x3400 / 4`).
const SHADOW_SCRATCH_BASE: u16 = 0x0D00;

/// Maxwell shadow RAM operating mode (`SET_SHADOW_RAM_CONTROL`, `0x0049`).
///
/// Discriminants match hardware `ShadowRamControl` (`Vibeden/src/video_core/engines/maxwell_3d.h`).
#[repr(u32)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[derive(viberden_state::SaveState)]
pub enum ShadowRamControl {
    /// Writes update both shadow RAM and the active register bank (`0`).
    #[default]
    Track = 0,
    /// Writes update both shadow RAM and the active register bank with filtering (`1`).
    TrackWithFilter = 1,
    /// Writes bypass shadow RAM and update only the active register bank (`2`).
    Passthrough = 2,
    /// Writes ignore the incoming argument and replay the stored shadow RAM value (`3`).
    Replay = 3,
}

impl ShadowRamControl {
    /// Decodes a raw `SET_SHADOW_RAM_CONTROL` value, failing closed on values outside `0..=3`.
    pub const fn decode(raw: u32) -> Result<Self, MaxwellFrontError> {
        match raw {
            0 => Ok(Self::Track),
            1 => Ok(Self::TrackWithFilter),
            2 => Ok(Self::Passthrough),
            3 => Ok(Self::Replay),
            _ => Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "shadow_ram_control",
                    raw,
                },
            )),
        }
    }
}

/// Fixed-capacity heap-free bitset tracking dirty register indices for a single consumer
/// (`docs/architecture.md` §4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DirtyMask<const WORDS: usize> {
    words: [u64; WORDS],
}

impl<const WORDS: usize> Default for DirtyMask<WORDS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const WORDS: usize> DirtyMask<WORDS> {
    /// Creates an empty dirty mask with all bits cleared.
    #[must_use]
    pub const fn new() -> Self {
        Self { words: [0; WORDS] }
    }

    /// Marks `index` dirty if within bitset capacity (`WORDS * 64`).
    pub fn mark(&mut self, index: usize) {
        let word_idx = index.wrapping_shr(6);
        if let Some(word) = self.words.get_mut(word_idx) {
            *word |= bit_mask_u64(index);
        }
    }

    /// Sets or clears the dirty bit at `index` if within bitset capacity (`WORDS * 64`).
    pub fn set_bit(&mut self, index: usize, dirty: bool) {
        let word_idx = index.wrapping_shr(6);
        if let Some(word) = self.words.get_mut(word_idx) {
            let mask = bit_mask_u64(index);
            if dirty {
                *word |= mask;
            } else {
                *word &= !mask;
            }
        }
    }

    /// Returns `true` iff `index` is within capacity and currently marked dirty.
    #[must_use]
    pub fn is_dirty(&self, index: usize) -> bool {
        let word_idx = index.wrapping_shr(6);
        self.words
            .get(word_idx)
            .is_some_and(|&word| (word & bit_mask_u64(index)) != 0)
    }

    /// Returns `true` iff at least one bit in the mask is set.
    #[must_use]
    pub fn any_dirty(&self) -> bool {
        self.words.iter().any(|&w| w != 0)
    }

    /// Clears all dirty bits.
    pub fn clear(&mut self) {
        self.words.fill(0);
    }

    /// Drains all set bit indices in ascending order and clears the mask (single-consumer
    /// clear-on-read, `docs/architecture.md` §4.4).
    pub fn take_dirty_indices(&mut self) -> Vec<usize> {
        let mut indices = Vec::new();
        for (word_idx, word) in self.words.iter_mut().enumerate() {
            let bits = *word;
            if bits == 0 {
                continue;
            }
            *word = 0;
            let base = word_idx.wrapping_mul(64);
            for bit in 0..64usize {
                if (bits & bit_mask_u64(bit)) != 0 {
                    indices.push(base.wrapping_add(bit));
                }
            }
        }
        indices
    }
}

const fn bit_mask_u64(index: usize) -> u64 {
    let [low_byte, ..] = index.to_le_bytes();
    1_u64.wrapping_shl(low_byte as u32)
}

/// Single saved register slot for lightweight atomic macro rollback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegUndoEntry {
    pub(crate) idx: usize,
    pub(crate) reg: u32,
    pub(crate) shadow: u32,
    pub(crate) was_dirty: bool,
}

#[expect(
    clippy::indexing_slicing,
    reason = "const table builder checks idx < MAXWELL_3D_REG_COUNT before indexing"
)]
const fn set_kind(table: &mut [u8; MAXWELL_3D_REG_COUNT], idx: usize, kind: u8) {
    if idx < MAXWELL_3D_REG_COUNT {
        table[idx] = kind;
    }
}

const fn set_kind_range(
    table: &mut [u8; MAXWELL_3D_REG_COUNT],
    start: usize,
    end_inclusive: usize,
    kind: u8,
) {
    let mut i = start;
    while i <= end_inclusive {
        set_kind(table, i, kind);
        i = i.wrapping_add(1);
    }
}

const REG_MEANING_DRAW_STATE: u8 = 0;
const REG_MEANING_VOLATILE_OTHER: u8 = 1;
const REG_MEANING_VERTEX_STREAM_RANGE: u8 = 2;
const REG_MEANING_BLEND_STATE: u8 = 3;
const REG_MEANING_CULL_BIAS: u8 = 4;
const REG_MEANING_VIEWPORT_SCISSOR: u8 = 5;
const REG_MEANING_DEPTH_STENCIL: u8 = 6;
const REG_MEANING_SHADER_PROGRAMS: u8 = 7;
const REG_MEANING_VERTEX_LAYOUT: u8 = 8;
const REG_MEANING_PRIMITIVE_RESTART: u8 = 9;

/// Compile-time exact whitelist classifying every Maxwell/Ampere 3D register actually read by
/// `Maxwell3dEngine::capture_draw_state_into_mut` into either base draw state or a compact
/// `BackDrawDelta` group. Unread hardware registers default to `REG_MEANING_VOLATILE_OTHER` so
/// Ampere/NVN2 writes to unemulated/auxiliary registers never trigger spurious `DrawBase`s or
/// split `state_epoch`.
const fn build_reg_meaning_kind() -> [u8; MAXWELL_3D_REG_COUNT] {
    let mut t = [REG_MEANING_VOLATILE_OTHER; MAXWELL_3D_REG_COUNT];

    // Base draw-state registers (trigger DrawBase when changed and hash into `draw_state_hash`).
    set_kind(&mut t, 0x0084, REG_MEANING_DRAW_STATE); // MANDATED_EARLY_Z
    set_kind(&mut t, 0x00DF, REG_MEANING_DRAW_STATE); // RASTERIZE_ENABLE
    let mut tfb_i = 0usize;
    while tfb_i < 4 {
        let buf_base = 0x00E0usize.wrapping_add(tfb_i.wrapping_mul(8));
        set_kind_range(&mut t, buf_base, buf_base.wrapping_add(4), REG_MEANING_DRAW_STATE);
        let ctrl_base = 0x01C0usize.wrapping_add(tfb_i.wrapping_mul(4));
        set_kind_range(&mut t, ctrl_base, ctrl_base.wrapping_add(2), REG_MEANING_DRAW_STATE);
        tfb_i = tfb_i.wrapping_add(1);
    }
    set_kind(&mut t, 0x01D1, REG_MEANING_DRAW_STATE); // TRANSFORM_FEEDBACK_ENABLE
    let mut rt_i = 0usize;
    while rt_i < 8 {
        let rt_base = 0x0200usize.wrapping_add(rt_i.wrapping_mul(0x10));
        set_kind_range(&mut t, rt_base, rt_base.wrapping_add(7), REG_MEANING_DRAW_STATE);
        rt_i = rt_i.wrapping_add(1);
    }
    set_kind(&mut t, 0x0286, REG_MEANING_DRAW_STATE); // VIEWPORT_TRANSFORM[0].swizzle
    set_kind(&mut t, 0x035F, REG_MEANING_DRAW_STATE); // DEPTH_MODE
    set_kind_range(&mut t, 0x036B, 0x036C, REG_MEANING_DRAW_STATE); // POLYGON_MODE_{FRONT,BACK}
    set_kind(&mut t, 0x0373, REG_MEANING_DRAW_STATE); // PATCH_VERTICES
    set_kind_range(&mut t, 0x03F8, 0x03FC, REG_MEANING_DRAW_STATE); // ZETA[0..5]
    set_kind_range(&mut t, 0x03FD, 0x03FE, REG_MEANING_DRAW_STATE); // SURFACE_CLIP_{H,V}
    set_kind(&mut t, 0x0487, REG_MEANING_DRAW_STATE); // RT_CONTROL
    set_kind_range(&mut t, 0x048A, 0x048C, REG_MEANING_DRAW_STATE); // ZETA_SIZE[0..3]
    set_kind(&mut t, 0x048D, REG_MEANING_DRAW_STATE); // SAMPLER_BINDING
    set_kind_range(&mut t, 0x0490, 0x0497, REG_MEANING_DRAW_STATE); // POST_VTG_SHADER_ATTRIBUTE_SKIP_MASK[0..8]
    set_kind(&mut t, 0x04BB, REG_MEANING_DRAW_STATE); // ALPHA_TEST_ENABLED
    set_kind_range(&mut t, 0x04C4, 0x04C5, REG_MEANING_DRAW_STATE); // ALPHA_TEST_{REF,FUNC}
    set_kind(&mut t, 0x04EB, REG_MEANING_DRAW_STATE); // WINDOW_ORIGIN
    set_kind(&mut t, 0x0544, REG_MEANING_DRAW_STATE); // USER_CLIP_ENABLE
    set_kind(&mut t, 0x0546, REG_MEANING_DRAW_STATE); // POINT_SIZE
    set_kind(&mut t, 0x0548, REG_MEANING_DRAW_STATE); // POINT_SPRITE_ENABLE
    set_kind(&mut t, 0x054E, REG_MEANING_DRAW_STATE); // ZETA_ENABLE
    set_kind(&mut t, 0x054F, REG_MEANING_DRAW_STATE); // ANTI_ALIAS_ALPHA_CONTROL
    set_kind_range(&mut t, 0x0557, 0x0559, REG_MEANING_DRAW_STATE); // TEX_SAMPLER (TSC pool)
    set_kind_range(&mut t, 0x055D, 0x055F, REG_MEANING_DRAW_STATE); // TEX_HEADER (TIC pool)
    set_kind(&mut t, 0x056E, REG_MEANING_DRAW_STATE); // FRAMEBUFFER_SRGB
    set_kind(&mut t, 0x0574, REG_MEANING_DRAW_STATE); // ANTI_ALIAS_SAMPLES_MODE
    set_kind(&mut t, 0x0581, REG_MEANING_DRAW_STATE); // POINT_SPRITE
    set_kind_range(&mut t, 0x0582, 0x0583, REG_MEANING_DRAW_STATE); // PROGRAM_REGION_{HI,LO}
    set_kind(&mut t, 0x0644, REG_MEANING_DRAW_STATE); // POINT_SIZE_ATTRIBUTE
    set_kind(&mut t, 0x064B, REG_MEANING_DRAW_STATE); // VIEWPORT_SCALE_OFFSET_ENABLED
    set_kind(&mut t, 0x064F, REG_MEANING_DRAW_STATE); // VIEWPORT_CLIP_CONTROL
    set_kind(&mut t, 0x0650, REG_MEANING_DRAW_STATE); // USER_CLIP_OP
    set_kind_range(&mut t, 0x0671, 0x0672, REG_MEANING_DRAW_STATE); // LOGIC_OP_{ENABLE,FUNC}
    set_kind(&mut t, 0x0982, REG_MEANING_DRAW_STATE); // BINDLESS_TEXTURE_CONST_BUFFER_SLOT
    set_kind_range(&mut t, 0x0A00, 0x0A7F, REG_MEANING_DRAW_STATE); // STREAM_OUT_LAYOUT[0..4][0..32]

    // Vertex-stream address/size/limit ranges (BackDrawDelta::vertex_streams).
    set_kind_range(&mut t, 0x0180, 0x01BF, REG_MEANING_VERTEX_STREAM_RANGE); // AMPERE_VERTEX_STREAM_SIZES[0..32]
    set_kind_range(&mut t, 0x07C0, 0x07FF, REG_MEANING_VERTEX_STREAM_RANGE); // VERTEX_STREAM_LIMITS[0..32]
    let mut vs_i = 0usize;
    while vs_i < 32 {
        let base = 0x0700usize.wrapping_add(vs_i.wrapping_mul(4));
        set_kind(&mut t, base, REG_MEANING_VERTEX_LAYOUT); // VERTEX_STREAMS[i].FORMAT
        set_kind(&mut t, base.wrapping_add(1), REG_MEANING_VERTEX_STREAM_RANGE); // START_A
        set_kind(&mut t, base.wrapping_add(2), REG_MEANING_VERTEX_STREAM_RANGE); // START_B
        set_kind(&mut t, base.wrapping_add(3), REG_MEANING_VERTEX_LAYOUT); // FREQUENCY
        vs_i = vs_i.wrapping_add(1);
    }

    // Vertex layout registers (BackDrawDelta::vertex_attribs + vertex_streams + state_epoch).
    set_kind_range(&mut t, 0x0458, 0x0477, REG_MEANING_VERTEX_LAYOUT); // VERTEX_ATTRIB_FORMAT[0..32]
    set_kind_range(&mut t, 0x0620, 0x063F, REG_MEANING_VERTEX_LAYOUT); // VERTEX_STREAM_INSTANCES[0..32]

    // Shader programs & Ampere mesh registers (BackDrawDelta::shaders_changed + state_epoch).
    set_kind_range(&mut t, 0x0453, 0x0456, REG_MEANING_SHADER_PROGRAMS); // SET_MESH_{CONTROL,SHADER_A,SHADER_B,INIT_SHADER}
    let mut sp_i = 0usize;
    while sp_i < 6 {
        let p_base = 0x0800usize.wrapping_add(sp_i.wrapping_mul(0x10));
        set_kind(&mut t, p_base, REG_MEANING_SHADER_PROGRAMS); // PIPELINES[sp].control/enable
        set_kind(&mut t, p_base.wrapping_add(1), REG_MEANING_SHADER_PROGRAMS); // offset
        set_kind(&mut t, p_base.wrapping_add(5), REG_MEANING_SHADER_PROGRAMS); // Ampere addr_hi
        set_kind(&mut t, p_base.wrapping_add(6), REG_MEANING_SHADER_PROGRAMS); // Ampere addr_lo
        sp_i = sp_i.wrapping_add(1);
    }

    // Primitive restart (BackDrawDelta::primitive_restart_changed; dynamic in preamble cache).
    set_kind_range(&mut t, 0x0591, 0x0592, REG_MEANING_PRIMITIVE_RESTART);

    // Blend & color write-mask state (BackDrawDelta::blend_changed).
    set_kind(&mut t, 0x03E4, REG_MEANING_BLEND_STATE); // COLOR_MASK_COMMON
    set_kind(&mut t, 0x04B9, REG_MEANING_BLEND_STATE); // BLEND_PER_TARGET_ENABLED
    set_kind_range(&mut t, 0x04C7, 0x04CA, REG_MEANING_BLEND_STATE); // BLEND_COLOR[0..4]
    set_kind_range(&mut t, 0x04CF, 0x04DF, REG_MEANING_BLEND_STATE); // BLEND_BASE + BLEND_ENABLE[0..8]
    set_kind_range(&mut t, 0x0680, 0x0687, REG_MEANING_BLEND_STATE); // COLOR_MASK[0..8]
    set_kind_range(&mut t, 0x0780, 0x07BF, REG_MEANING_BLEND_STATE); // BLEND_PER_TARGET[0..8]

    // Cull, front-face & polygon-offset bias state (BackDrawDelta::cull_bias_changed).
    set_kind_range(&mut t, 0x0370, 0x0372, REG_MEANING_CULL_BIAS);
    set_kind(&mut t, 0x055B, REG_MEANING_CULL_BIAS);
    set_kind(&mut t, 0x056F, REG_MEANING_CULL_BIAS);
    set_kind(&mut t, 0x061F, REG_MEANING_CULL_BIAS);
    set_kind_range(&mut t, 0x0646, 0x0648, REG_MEANING_CULL_BIAS);

    // Viewport 0 & scissor 0 (BackDrawDelta::viewport_scissor_changed).
    set_kind_range(&mut t, 0x0280, 0x0285, REG_MEANING_VIEWPORT_SCISSOR);
    set_kind_range(&mut t, 0x0300, 0x0303, REG_MEANING_VIEWPORT_SCISSOR);
    set_kind_range(&mut t, 0x0380, 0x0382, REG_MEANING_VIEWPORT_SCISSOR);

    // Depth & stencil state (BackDrawDelta::depth_stencil_changed).
    set_kind_range(&mut t, 0x03D5, 0x03D7, REG_MEANING_DEPTH_STENCIL);
    set_kind_range(&mut t, 0x03E7, 0x03E8, REG_MEANING_DEPTH_STENCIL);
    set_kind(&mut t, 0x04B3, REG_MEANING_DEPTH_STENCIL);
    set_kind(&mut t, 0x04BA, REG_MEANING_DEPTH_STENCIL);
    set_kind(&mut t, 0x04C3, REG_MEANING_DEPTH_STENCIL);
    set_kind_range(&mut t, 0x04E0, 0x04E7, REG_MEANING_DEPTH_STENCIL);
    set_kind_range(&mut t, 0x0565, 0x0569, REG_MEANING_DEPTH_STENCIL);
    set_kind(&mut t, 0x066F, REG_MEANING_DEPTH_STENCIL);

    t
}

/// Compile-time L1-resident register category lookup table replacing 25+ range comparisons per
/// register write on `Maxwell3dEngine`.
static REG_MEANING_KIND: [u8; MAXWELL_3D_REG_COUNT] = build_reg_meaning_kind();

/// Returns `true` for Maxwell 3D registers that do not affect the base cached decoded fields of
/// `Maxwell3dDrawState` (`draw_state_hash`).
#[cfg_attr(not(test), expect(dead_code, reason = "used by unit tests"))]
#[expect(clippy::inline_always, reason = "runs on every register write")]
#[inline(always)]
fn is_draw_volatile_reg(idx: usize) -> bool {
    REG_MEANING_KIND
        .get(idx)
        .copied()
        .is_none_or(|kind| kind != REG_MEANING_DRAW_STATE)
}

/// Pure Maxwell engine register bank with shadow RAM, dirty bitmask, and change generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisterBank<const N: usize, const DIRTY_WORDS: usize> {
    regs: [u32; N],
    shadow: [u32; N],
    shadow_control: ShadowRamControl,
    changes: Changes<DIRTY_WORDS>,
}

/// What changed in a [`RegisterBank`], by what the registers are for.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Changes<const DIRTY_WORDS: usize> {
    generation: u64,
    draw_state_gen: u64,
    vertex_stream_range_gen: u64,
    blend_state_gen: u64,
    cull_bias_gen: u64,
    viewport_scissor_gen: u64,
    depth_stencil_gen: u64,
    shader_programs_gen: u64,
    vertex_layout_gen: u64,
    primitive_restart_gen: u64,
    draw_state_hash: u128,
    shader_programs_hash: u128,
    vertex_layout_hash: u128,
    dirty: DirtyMask<DIRTY_WORDS>,
}

impl<const DIRTY_WORDS: usize> Changes<DIRTY_WORDS> {
    /// Takes note of another value in a register.
    #[inline]
    fn note(&mut self, idx: usize, old: u32, new: u32) {
        self.dirty.mark(idx);
        self.generation = self.generation.saturating_add(1);
        self.note_meaning(idx, old, new);
    }

    #[inline]
    fn note_meaning(&mut self, idx: usize, old: u32, new: u32) {
        // Non-3D register banks (Compute, 2D, DMA, I2M) never query 3D draw-state generations or
        // `draw_state_hash`; monomorphizing on `DIRTY_WORDS` dead-code-eliminates all 3D tracking
        // and 128-bit hashing for those engines.
        if DIRTY_WORDS != MAXWELL_3D_DIRTY_WORDS {
            return;
        }
        match REG_MEANING_KIND
            .get(idx)
            .copied()
            .unwrap_or(REG_MEANING_VOLATILE_OTHER)
        {
            REG_MEANING_VOLATILE_OTHER => {}
            REG_MEANING_DRAW_STATE => {
                self.draw_state_gen = self.draw_state_gen.wrapping_add(1);
                self.draw_state_hash ^= hash_of_register(idx, old) ^ hash_of_register(idx, new);
            }
            REG_MEANING_VERTEX_STREAM_RANGE => {
                self.vertex_stream_range_gen = self.vertex_stream_range_gen.wrapping_add(1);
            }
            REG_MEANING_BLEND_STATE => {
                self.blend_state_gen = self.blend_state_gen.wrapping_add(1);
            }
            REG_MEANING_CULL_BIAS => {
                self.cull_bias_gen = self.cull_bias_gen.wrapping_add(1);
            }
            REG_MEANING_VIEWPORT_SCISSOR => {
                self.viewport_scissor_gen = self.viewport_scissor_gen.wrapping_add(1);
            }
            REG_MEANING_DEPTH_STENCIL => {
                self.depth_stencil_gen = self.depth_stencil_gen.wrapping_add(1);
            }
            REG_MEANING_SHADER_PROGRAMS => {
                self.shader_programs_gen = self.shader_programs_gen.wrapping_add(1);
                self.shader_programs_hash ^=
                    hash_of_register(idx, old) ^ hash_of_register(idx, new);
            }
            REG_MEANING_VERTEX_LAYOUT => {
                self.vertex_layout_gen = self.vertex_layout_gen.wrapping_add(1);
                self.vertex_layout_hash ^= hash_of_register(idx, old) ^ hash_of_register(idx, new);
            }
            REG_MEANING_PRIMITIVE_RESTART => {
                self.primitive_restart_gen = self.primitive_restart_gen.wrapping_add(1);
            }
            _ => {}
        }
    }
}

/// 128 bits that stand for `value` in the register `idx`. Those of several registers are combined
/// with an exclusive or, so that one of them can be replaced without reading the others.
#[inline]
pub(super) fn hash_of_register(idx: usize, value: u32) -> u128 {
    const KEYS: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xE703_7ED1_A0B4_28DB,
        0x8EBC_6AF0_9C88_C6E3,
        0x5899_65CC_7537_4CC3,
    ];
    let wide = |a: u64, b: u64| u128::from(a).wrapping_mul(u128::from(b));
    let word = (idx as u64).wrapping_shl(32) | u64::from(value);
    let first = wide(word ^ KEYS[0], word.rotate_left(32) ^ KEYS[1]);
    let turned = first.rotate_left(64);
    let half = |of: u128| u64::try_from(of & u128::from(u64::MAX)).unwrap_or(0);
    let [low, high] = [half(first), half(turned)];
    wide(low ^ KEYS[2], high ^ KEYS[3]) ^ turned
}

/// Registers and their shadow. A restored bank counts every register that differs as written, so
/// whoever keeps something derived from the registers builds it anew.
impl<const N: usize, const DIRTY_WORDS: usize> SaveState for RegisterBank<N, DIRTY_WORDS> {
    fn save(&self, w: &mut StateWriter) -> Result<(), StateError> {
        self.regs.save(w)?;
        self.shadow.save(w)?;
        self.shadow_control.save(w)
    }

    fn load(r: &mut StateReader<'_>) -> Result<Self, StateError> {
        let mut bank = Self::new();
        bank.restore(r)?;
        Ok(bank)
    }

    fn restore(&mut self, r: &mut StateReader<'_>) -> Result<(), StateError> {
        let regs = <[u32; N]>::load(r)?;
        for (idx, (reg, new)) in self.regs.iter_mut().zip(regs).enumerate() {
            let old = std::mem::replace(reg, new);
            if old != new {
                self.changes.note(idx, old, new);
            }
        }
        self.shadow.restore(r)?;
        self.shadow_control.restore(r)
    }
}

impl<const N: usize, const DIRTY_WORDS: usize> Default for RegisterBank<N, DIRTY_WORDS> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize, const DIRTY_WORDS: usize> RegisterBank<N, DIRTY_WORDS> {
    /// Creates a zero-initialized register bank with [`ShadowRamControl::Track`].
    #[must_use]
    pub const fn new() -> Self {
        const {
            assert!(DIRTY_WORDS * 64 >= N);
        }
        Self {
            regs: [0; N],
            shadow: [0; N],
            shadow_control: ShadowRamControl::Track,
            changes: Changes {
                generation: 0,
                draw_state_gen: 1,
                vertex_stream_range_gen: 1,
                blend_state_gen: 1,
                cull_bias_gen: 1,
                viewport_scissor_gen: 1,
                depth_stencil_gen: 1,
                shader_programs_gen: 1,
                vertex_layout_gen: 1,
                primitive_restart_gen: 1,
                draw_state_hash: 0,
                shader_programs_hash: 0,
                vertex_layout_hash: 0,
                dirty: DirtyMask::new(),
            },
        }
    }

    /// Reads the active register value at `method`, returning `0` if out of bounds.
    #[must_use]
    pub fn read(&self, method: u16) -> u32 {
        self.regs.get(usize::from(method)).copied().unwrap_or(0)
    }

    /// Reads the shadow RAM value at `method`, returning `0` if out of bounds.
    #[must_use]
    pub fn read_shadow(&self, method: u16) -> u32 {
        self.shadow.get(usize::from(method)).copied().unwrap_or(0)
    }

    /// Returns the active [`ShadowRamControl`] mode.
    #[must_use]
    pub const fn shadow_control(&self) -> ShadowRamControl {
        self.shadow_control
    }

    /// Captures the current `(reg, shadow, dirty)` state of `method` for lightweight rollback.
    #[must_use]
    pub fn save_undo(&self, method: u16) -> Option<RegUndoEntry> {
        let idx = usize::from(method);
        let reg = *self.regs.get(idx)?;
        let shadow = *self.shadow.get(idx)?;
        Some(RegUndoEntry {
            idx,
            reg,
            shadow,
            was_dirty: self.changes.dirty.is_dirty(idx),
        })
    }

    /// Restores entries previously saved via [`Self::save_undo`] in reverse order alongside
    /// `shadow_control` and `generation`.
    pub fn restore_undo(
        &mut self,
        entries: &[RegUndoEntry],
        shadow_control: ShadowRamControl,
        generation: u64,
    ) {
        let next_draw_gen = if entries.is_empty() {
            self.changes.draw_state_gen
        } else {
            self.changes.draw_state_gen.wrapping_add(1)
        };
        self.restore_undo_with_draw_gen(entries, shadow_control, generation, next_draw_gen);
    }

    pub(crate) fn restore_undo_with_draw_gen(
        &mut self,
        entries: &[RegUndoEntry],
        shadow_control: ShadowRamControl,
        generation: u64,
        draw_state_gen: u64,
    ) {
        for entry in entries.iter().rev() {
            if let Some(r) = self.regs.get_mut(entry.idx) {
                if *r != entry.reg {
                    self.changes.note_meaning(entry.idx, *r, entry.reg);
                }
                *r = entry.reg;
            }
            if let Some(s) = self.shadow.get_mut(entry.idx) {
                *s = entry.shadow;
            }
            self.changes.dirty.set_bit(entry.idx, entry.was_dirty);
        }
        self.shadow_control = shadow_control;
        self.changes.generation = generation;
        self.changes.draw_state_gen = draw_state_gen;
        if !entries.is_empty() {
            self.changes.vertex_stream_range_gen =
                self.changes.vertex_stream_range_gen.wrapping_add(1);
            self.changes.blend_state_gen = self.changes.blend_state_gen.wrapping_add(1);
            self.changes.cull_bias_gen = self.changes.cull_bias_gen.wrapping_add(1);
            self.changes.viewport_scissor_gen = self.changes.viewport_scissor_gen.wrapping_add(1);
            self.changes.depth_stencil_gen = self.changes.depth_stencil_gen.wrapping_add(1);
            self.changes.shader_programs_gen = self.changes.shader_programs_gen.wrapping_add(1);
            self.changes.vertex_layout_gen = self.changes.vertex_layout_gen.wrapping_add(1);
            self.changes.primitive_restart_gen =
                self.changes.primitive_restart_gen.wrapping_add(1);
        }
    }

    /// Updates the active [`ShadowRamControl`] mode.
    pub fn set_shadow_control(&mut self, control: ShadowRamControl) {
        self.shadow_control = control;
    }

    /// Initializes a hardware power-on reset default in both `regs` and `shadow` without
    /// marking the register dirty or advancing `generation`.
    pub fn set_reset_default(&mut self, method: u16, value: u32) {
        let idx = usize::from(method);
        if let (Some(reg_slot), Some(shadow_slot)) =
            (self.regs.get_mut(idx), self.shadow.get_mut(idx))
        {
            if *reg_slot != value {
                self.changes.note_meaning(idx, *reg_slot, value);
            }
            *reg_slot = value;
            *shadow_slot = value;
        }
    }

    /// Returns the monotonic generation counter, incremented only when a register value changes.
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.changes.generation
    }

    /// Returns the draw-state generation counter, incremented only when a non-volatile register
    /// value changes.
    #[must_use]
    pub const fn draw_state_gen(&self) -> u64 {
        self.changes.draw_state_gen
    }

    /// Stands for the values of all registers that [`Self::draw_state_gen`] counts, and is the same
    /// again when they are.
    #[must_use]
    pub(crate) const fn draw_state_hash(&self) -> u128 {
        self.changes.draw_state_hash
    }

    /// Returns the vertex-stream address/size/limit generation counter.
    #[must_use]
    pub const fn vertex_stream_range_gen(&self) -> u64 {
        self.changes.vertex_stream_range_gen
    }

    /// Returns the blend/color-mask register generation counter.
    #[must_use]
    pub const fn blend_state_gen(&self) -> u64 {
        self.changes.blend_state_gen
    }

    /// Returns the cull/front-face/polygon-offset register generation counter.
    #[must_use]
    pub const fn cull_bias_gen(&self) -> u64 {
        self.changes.cull_bias_gen
    }

    /// Returns the viewport 0 / scissor 0 register generation counter.
    #[must_use]
    pub const fn viewport_scissor_gen(&self) -> u64 {
        self.changes.viewport_scissor_gen
    }

    /// Returns the depth/stencil state register generation counter.
    #[must_use]
    pub const fn depth_stencil_gen(&self) -> u64 {
        self.changes.depth_stencil_gen
    }

    /// Returns the shader program + Ampere mesh register generation counter.
    #[must_use]
    pub const fn shader_programs_gen(&self) -> u64 {
        self.changes.shader_programs_gen
    }

    /// Zobrist hash of `PIPELINES[0..6]` and Ampere mesh registers.
    #[must_use]
    pub(crate) const fn shader_programs_hash(&self) -> u128 {
        self.changes.shader_programs_hash
    }

    /// Returns the vertex attribute / stream format / instancing register generation counter.
    #[must_use]
    pub const fn vertex_layout_gen(&self) -> u64 {
        self.changes.vertex_layout_gen
    }

    /// Zobrist hash of vertex attributes, stream formats/frequencies, and instance enables.
    #[must_use]
    pub(crate) const fn vertex_layout_hash(&self) -> u128 {
        self.changes.vertex_layout_hash
    }

    /// Returns the primitive-restart register generation counter.
    #[must_use]
    pub const fn primitive_restart_gen(&self) -> u64 {
        self.changes.primitive_restart_gen
    }

    /// Explicitly advances `draw_state_gen` (e.g. when a volatile stream-range write toggles
    /// whether a vertex stream is null/active, changing vertex layout).
    #[inline]
    pub(crate) fn bump_draw_state_gen(&mut self) {
        self.changes.draw_state_gen = self.changes.draw_state_gen.wrapping_add(1);
    }

    /// Returns a shared reference to the dirty bitmask.
    #[must_use]
    pub const fn dirty(&self) -> &DirtyMask<DIRTY_WORDS> {
        &self.changes.dirty
    }

    /// Drains and clears all dirty register indices in ascending order.
    pub fn take_dirty_indices(&mut self) -> Vec<usize> {
        self.changes.dirty.take_dirty_indices()
    }

    /// Writes `arg` to `method` applying [`ShadowRamControl`], marking dirty and advancing
    /// `generation` only if the resolved active register value changed.
    ///
    /// Returns the resolved value written into `regs[method]`.
    #[inline]
    pub fn write(&mut self, method: u16, arg: u32) -> Result<u32, MaxwellFrontError> {
        let idx = usize::from(method);
        let Some(shadow_slot) = self.shadow.get_mut(idx) else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds",
            ));
        };
        let resolved = match self.shadow_control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                *shadow_slot = arg;
                arg
            }
            ShadowRamControl::Passthrough => arg,
            ShadowRamControl::Replay => *shadow_slot,
        };
        if let Some(reg_slot) = self.regs.get_mut(idx)
            && *reg_slot != resolved
        {
            self.changes.note(idx, *reg_slot, resolved);
            *reg_slot = resolved;
        }
        Ok(resolved)
    }

    /// Writes `arg` to `method` and returns a [`RegUndoEntry`] only when either the active
    /// register or shadow slot actually changed (`EXP14`: drops unchanged macro state writes
    /// before touching the dirty bitmap or undo log).
    #[inline]
    pub(crate) fn save_undo_and_write_if_changed(
        &mut self,
        method: u16,
        arg: u32,
    ) -> Result<Option<RegUndoEntry>, MaxwellFrontError> {
        let idx = usize::from(method);
        let Some(shadow_slot) = self.shadow.get_mut(idx) else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds",
            ));
        };
        let Some(reg_slot) = self.regs.get_mut(idx) else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds",
            ));
        };
        let prev_reg = *reg_slot;
        let prev_shadow = *shadow_slot;
        let (new_shadow, resolved) = match self.shadow_control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => (arg, arg),
            ShadowRamControl::Passthrough => (prev_shadow, arg),
            ShadowRamControl::Replay => (prev_shadow, prev_shadow),
        };
        if prev_reg == resolved && prev_shadow == new_shadow {
            return Ok(None);
        }
        let was_dirty = self.changes.dirty.is_dirty(idx);
        *shadow_slot = new_shadow;
        if prev_reg != resolved {
            self.changes.note(idx, prev_reg, resolved);
            *reg_slot = resolved;
        }
        Ok(Some(RegUndoEntry {
            idx,
            reg: prev_reg,
            shadow: prev_shadow,
            was_dirty,
        }))
    }

    /// Saves a [`RegUndoEntry`] and writes `arg` to `method` in one indexed lookup for macro
    /// replay fast paths.
    #[cfg(test)]
    #[inline]
    pub(crate) fn save_undo_and_write(
        &mut self,
        method: u16,
        arg: u32,
    ) -> Result<RegUndoEntry, MaxwellFrontError> {
        let (entry, _) = self.save_undo_and_write_resolved(method, arg)?;
        Ok(entry)
    }

    /// Saves a [`RegUndoEntry`], writes `arg` to `method`, and returns both the undo entry and
    /// the resolved active register value in a single indexed lookup.
    #[inline]
    pub(crate) fn save_undo_and_write_resolved(
        &mut self,
        method: u16,
        arg: u32,
    ) -> Result<(RegUndoEntry, u32), MaxwellFrontError> {
        let idx = usize::from(method);
        let Some(shadow_slot) = self.shadow.get_mut(idx) else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds",
            ));
        };
        let Some(reg_slot) = self.regs.get_mut(idx) else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds",
            ));
        };
        let prev_reg = *reg_slot;
        let prev_shadow = *shadow_slot;
        let was_dirty = self.changes.dirty.is_dirty(idx);
        let resolved = match self.shadow_control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                *shadow_slot = arg;
                arg
            }
            ShadowRamControl::Passthrough => arg,
            ShadowRamControl::Replay => prev_shadow,
        };
        if prev_reg != resolved {
            self.changes.note(idx, *reg_slot, resolved);
            *reg_slot = resolved;
        }
        Ok((
            RegUndoEntry {
                idx,
                reg: prev_reg,
                shadow: prev_shadow,
                was_dirty,
            },
            resolved,
        ))
    }

    /// Writes `value` directly to `regs[method]` bypassing shadow RAM control, marking dirty and
    /// advancing `generation` only if the value changed.
    pub fn write_direct(&mut self, method: u16, value: u32) -> Result<(), MaxwellFrontError> {
        let idx = usize::from(method);
        let Some(reg_slot) = self.regs.get_mut(idx) else {
            return Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds",
            ));
        };
        if *reg_slot != value {
            self.changes.note(idx, *reg_slot, value);
            *reg_slot = value;
        }
        Ok(())
    }

    /// Whether writes go to the shadow too.
    pub(crate) const fn tracks_writes(&self) -> bool {
        matches!(
            self.shadow_control,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter
        )
    }

    pub(crate) fn write_shadow_direct(&mut self, method: u16, value: u32) {
        if let Some(slot) = self.shadow.get_mut(usize::from(method)) {
            *slot = value;
        }
    }

    /// Writes a contiguous `Increasing` slice of plain (non-special) registers starting at
    /// `start_idx`, hoisting shadow-RAM mode dispatch outside the loop.
    #[inline]
    pub(crate) fn write_increasing_plain_slice(&mut self, start_idx: usize, words: &[u32]) {
        let Some(end) = start_idx.checked_add(words.len()) else {
            return;
        };
        let (Some(regs_slice), Some(shadow_slice)) = (
            self.regs.get_mut(start_idx..end),
            self.shadow.get_mut(start_idx..end),
        ) else {
            return;
        };
        match self.shadow_control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                for (offset, ((reg_slot, shadow_slot), &arg)) in regs_slice
                    .iter_mut()
                    .zip(shadow_slice.iter_mut())
                    .zip(words.iter())
                    .enumerate()
                {
                    *shadow_slot = arg;
                    if *reg_slot != arg {
                        let idx = start_idx.wrapping_add(offset);
                        self.changes.note(idx, *reg_slot, arg);
                        *reg_slot = arg;
                    }
                }
            }
            ShadowRamControl::Passthrough => {
                for (offset, (reg_slot, &arg)) in
                    regs_slice.iter_mut().zip(words.iter()).enumerate()
                {
                    if *reg_slot != arg {
                        let idx = start_idx.wrapping_add(offset);
                        self.changes.note(idx, *reg_slot, arg);
                        *reg_slot = arg;
                    }
                }
            }
            ShadowRamControl::Replay => {
                for (offset, (reg_slot, &shadow_val)) in
                    regs_slice.iter_mut().zip(shadow_slice.iter()).enumerate()
                {
                    if *reg_slot != shadow_val {
                        let idx = start_idx.wrapping_add(offset);
                        self.changes.note(idx, *reg_slot, shadow_val);
                        *reg_slot = shadow_val;
                    }
                }
            }
        }
    }

    /// Writes a `NonIncreasing` slice to a single plain (non-special) register slot `idx`,
    /// performing one slot lookup and hoisting shadow-RAM mode dispatch outside the loop.
    #[inline]
    pub(crate) fn write_non_increasing_plain_slice(&mut self, idx: usize, words: &[u32]) {
        let Some(&last) = words.last() else {
            return;
        };
        let (Some(reg_slot), Some(shadow_slot)) =
            (self.regs.get_mut(idx), self.shadow.get_mut(idx))
        else {
            return;
        };
        match self.shadow_control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                *shadow_slot = last;
                if *reg_slot != last {
                    self.changes.note(idx, *reg_slot, last);
                    *reg_slot = last;
                }
            }
            ShadowRamControl::Passthrough => {
                if *reg_slot != last {
                    self.changes.note(idx, *reg_slot, last);
                    *reg_slot = last;
                }
            }
            ShadowRamControl::Replay => {
                let shadow_val = *shadow_slot;
                if *reg_slot != shadow_val {
                    self.changes.note(idx, *reg_slot, shadow_val);
                    *reg_slot = shadow_val;
                }
            }
        }
    }
}

#[derive(Debug)]
struct ProvisionalRegisterDelta {
    pending_regs: BTreeMap<u16, u32>,
    pending_shadow: BTreeMap<u16, u32>,
    pending_shadow_control: ShadowRamControl,
    shadow_control_changed: bool,
}

impl ProvisionalRegisterDelta {
    fn new(initial_control: ShadowRamControl) -> Self {
        Self {
            pending_regs: BTreeMap::new(),
            pending_shadow: BTreeMap::new(),
            pending_shadow_control: initial_control,
            shadow_control_changed: false,
        }
    }

    fn read_reg(
        &self,
        bank: &RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
        method: u16,
    ) -> u32 {
        self.pending_regs
            .get(&method)
            .copied()
            .unwrap_or_else(|| bank.read(method))
    }

    fn read_shadow(
        &self,
        bank: &RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
        method: u16,
    ) -> u32 {
        self.pending_shadow
            .get(&method)
            .copied()
            .unwrap_or_else(|| bank.read_shadow(method))
    }

    fn write_provisional(
        &mut self,
        bank: &RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
        method: u16,
        arg: u32,
    ) {
        if usize::from(method) >= MAXWELL_3D_REG_COUNT {
            return;
        }
        let resolved = match self.pending_shadow_control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                self.pending_shadow.insert(method, arg);
                arg
            }
            ShadowRamControl::Passthrough => arg,
            ShadowRamControl::Replay => self.read_shadow(bank, method),
        };
        self.pending_regs.insert(method, resolved);

        if method == MAXWELL_3D_SHADOW_RAM_CONTROL
            && let Ok(next_ctrl) = ShadowRamControl::decode(arg)
        {
            self.pending_shadow_control = next_ctrl;
            self.pending_shadow.insert(method, arg);
            self.shadow_control_changed = true;
        }

        match method {
            FALCON_FIRMWARE_CALL4 => {
                self.pending_regs.insert(SHADOW_SCRATCH_BASE, 1);
            }
            CONST_BUFFER_DATA_FIRST..=CONST_BUFFER_DATA_LAST => {
                let next = self.read_reg(bank, CONST_BUFFER_OFFSET).wrapping_add(4);
                self.pending_regs.insert(CONST_BUFFER_OFFSET, next);
            }
            LOAD_MME_INSTRUCTION_RAM => {
                let next = self
                    .read_reg(bank, LOAD_MME_INSTRUCTION_RAM_POINTER)
                    .wrapping_add(1);
                self.pending_regs
                    .insert(LOAD_MME_INSTRUCTION_RAM_POINTER, next);
            }
            LOAD_MME_START_ADDRESS_RAM => {
                let next = self
                    .read_reg(bank, LOAD_MME_START_ADDRESS_RAM_POINTER)
                    .wrapping_add(1);
                self.pending_regs
                    .insert(LOAD_MME_START_ADDRESS_RAM_POINTER, next);
            }
            _ => {}
        }
    }

    fn clear(&mut self, base_control: ShadowRamControl) {
        self.pending_regs.clear();
        self.pending_shadow.clear();
        self.pending_shadow_control = base_control;
        self.shadow_control_changed = false;
    }
}

/// Reusable O(1) epoch-stamped provisional register overlay eliminating per-macro `BTreeMap` churn.
#[derive(Debug, Clone)]
pub(crate) struct ProvisionalRegScratch {
    epoch: u32,
    reg_epoch: Box<[u32]>,
    reg_val: Box<[u32]>,
    shadow_epoch: Box<[u32]>,
    shadow_val: Box<[u32]>,
    pending_shadow_control: ShadowRamControl,
}

impl Default for ProvisionalRegScratch {
    fn default() -> Self {
        Self {
            epoch: 0,
            reg_epoch: vec![0_u32; MAXWELL_3D_REG_COUNT].into_boxed_slice(),
            reg_val: vec![0_u32; MAXWELL_3D_REG_COUNT].into_boxed_slice(),
            shadow_epoch: vec![0_u32; MAXWELL_3D_REG_COUNT].into_boxed_slice(),
            shadow_val: vec![0_u32; MAXWELL_3D_REG_COUNT].into_boxed_slice(),
            pending_shadow_control: ShadowRamControl::default(),
        }
    }
}

impl ProvisionalRegScratch {
    fn reset(&mut self, initial_control: ShadowRamControl) {
        let next = self.epoch.wrapping_add(1);
        if next == 0 {
            self.reg_epoch.fill(0);
            self.shadow_epoch.fill(0);
            self.epoch = 1;
        } else {
            self.epoch = next;
        }
        self.pending_shadow_control = initial_control;
    }

    #[inline]
    fn read_reg(
        &self,
        bank: &RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
        method: u16,
    ) -> u32 {
        let idx = usize::from(method);
        if let Some(&ep) = self.reg_epoch.get(idx)
            && ep == self.epoch
            && let Some(&v) = self.reg_val.get(idx)
        {
            return v;
        }
        bank.read(method)
    }

    #[inline]
    fn read_shadow(
        &self,
        bank: &RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
        method: u16,
    ) -> u32 {
        let idx = usize::from(method);
        if let Some(&ep) = self.shadow_epoch.get(idx)
            && ep == self.epoch
            && let Some(&v) = self.shadow_val.get(idx)
        {
            return v;
        }
        bank.read_shadow(method)
    }

    #[inline]
    fn set_reg(&mut self, method: u16, value: u32) {
        let idx = usize::from(method);
        if let (Some(ep), Some(slot)) = (self.reg_epoch.get_mut(idx), self.reg_val.get_mut(idx)) {
            *ep = self.epoch;
            *slot = value;
        }
    }

    #[inline]
    fn set_shadow(&mut self, method: u16, value: u32) {
        let idx = usize::from(method);
        if let (Some(ep), Some(slot)) =
            (self.shadow_epoch.get_mut(idx), self.shadow_val.get_mut(idx))
        {
            *ep = self.epoch;
            *slot = value;
        }
    }

    fn write_provisional(
        &mut self,
        bank: &RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
        method: u16,
        arg: u32,
    ) {
        if usize::from(method) >= MAXWELL_3D_REG_COUNT {
            return;
        }
        let resolved = match self.pending_shadow_control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                self.set_shadow(method, arg);
                arg
            }
            ShadowRamControl::Passthrough => arg,
            ShadowRamControl::Replay => self.read_shadow(bank, method),
        };
        self.set_reg(method, resolved);

        if method == MAXWELL_3D_SHADOW_RAM_CONTROL
            && let Ok(next_ctrl) = ShadowRamControl::decode(arg)
        {
            self.pending_shadow_control = next_ctrl;
            self.set_shadow(method, arg);
        }

        match method {
            FALCON_FIRMWARE_CALL4 => {
                self.set_reg(SHADOW_SCRATCH_BASE, 1);
            }
            CONST_BUFFER_DATA_FIRST..=CONST_BUFFER_DATA_LAST => {
                let next = self.read_reg(bank, CONST_BUFFER_OFFSET).wrapping_add(4);
                self.set_reg(CONST_BUFFER_OFFSET, next);
            }
            LOAD_MME_INSTRUCTION_RAM => {
                let next = self
                    .read_reg(bank, LOAD_MME_INSTRUCTION_RAM_POINTER)
                    .wrapping_add(1);
                self.set_reg(LOAD_MME_INSTRUCTION_RAM_POINTER, next);
            }
            LOAD_MME_START_ADDRESS_RAM => {
                let next = self
                    .read_reg(bank, LOAD_MME_START_ADDRESS_RAM_POINTER)
                    .wrapping_add(1);
                self.set_reg(LOAD_MME_START_ADDRESS_RAM_POINTER, next);
            }
            _ => {}
        }
    }
}

/// Zero-allocation provisional [`MmeRegisterFile`] view backed by [`ProvisionalRegScratch`].
#[derive(Debug)]
pub(crate) struct FastMaxwell3dProvisionalView<'a> {
    bank: &'a RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
    scratch: &'a mut ProvisionalRegScratch,
    unknown: [Option<u16>; 3],
}

impl<'a> FastMaxwell3dProvisionalView<'a> {
    #[must_use]
    pub(crate) fn new(
        bank: &'a RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
        scratch: &'a mut ProvisionalRegScratch,
    ) -> Self {
        scratch.reset(bank.shadow_control());
        Self {
            bank,
            scratch,
            unknown: [None; 3],
        }
    }

    /// The view while up to three registers hold deferred/placeholder values.
    #[must_use]
    pub(crate) fn without_many(mut self, unknown: [Option<u16>; 3]) -> Self {
        self.unknown = unknown;
        self
    }
}

impl MmeRegisterFile for FastMaxwell3dProvisionalView<'_> {
    const PROVISIONAL_ONLY_FOR_READS: bool = true;

    #[inline]
    fn is_known(&self, method: u16) -> bool {
        let m = Some(method);
        self.unknown[0] != m && self.unknown[1] != m && self.unknown[2] != m
    }

    #[inline]
    fn read_reg(&mut self, method: u16) -> u32 {
        self.scratch.read_reg(self.bank, method)
    }

    #[inline]
    fn write_provisional(&mut self, method: u16, arg: u32) {
        self.scratch.write_provisional(self.bank, method, arg);
    }

    fn commit(&mut self) {}

    fn rollback(&mut self) {}
}

/// Non-committing provisional [`MmeRegisterFile`] view over a shared Maxwell 3D [`RegisterBank`].
///
/// Allows MME `READ` instructions to observe provisional in-macro writes, mirrored side effects,
/// and provisional `ShadowRamControl` transitions without mutating the underlying register bank.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "reference the fast view is tested against")
)]
#[derive(Debug)]
pub(crate) struct Maxwell3dProvisionalView<'a> {
    bank: &'a RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
    delta: ProvisionalRegisterDelta,
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "reference the fast view is tested against")
)]
impl<'a> Maxwell3dProvisionalView<'a> {
    #[must_use]
    pub(crate) fn new(
        bank: &'a RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
    ) -> Self {
        Self {
            delta: ProvisionalRegisterDelta::new(bank.shadow_control()),
            bank,
        }
    }
}

impl MmeRegisterFile for Maxwell3dProvisionalView<'_> {
    fn read_reg(&mut self, method: u16) -> u32 {
        self.delta.read_reg(self.bank, method)
    }

    fn write_provisional(&mut self, method: u16, arg: u32) {
        self.delta.write_provisional(self.bank, method, arg);
    }

    fn commit(&mut self) {
        self.delta.clear(self.bank.shadow_control());
    }

    fn rollback(&mut self) {
        self.delta.clear(self.bank.shadow_control());
    }
}

/// Transactional [`MmeRegisterFile`] view over a Maxwell 3D [`RegisterBank`].
///
/// Buffers provisional register writes, shadow RAM updates, and `ShadowRamControl` transitions
/// while mirroring the four Maxwell 3D register-visible side effects (`0x08C4`, `0x08E4..=0x08F3`,
/// `0x0046`, `0x0048`). On [`MmeRegisterFile::commit`], all buffered changes are applied
/// atomically to the underlying bank; on [`MmeRegisterFile::rollback`], all provisional changes
/// are discarded leaving the bank untouched.
#[derive(Debug)]
pub struct Maxwell3dRegisterTransaction<'a> {
    bank: &'a mut RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>,
    delta: ProvisionalRegisterDelta,
}

impl<'a> Maxwell3dRegisterTransaction<'a> {
    /// Begins a new MME register transaction over `bank`.
    #[must_use]
    pub fn new(bank: &'a mut RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>) -> Self {
        let initial_control = bank.shadow_control();
        Self {
            bank,
            delta: ProvisionalRegisterDelta::new(initial_control),
        }
    }

    /// Returns the provisional [`ShadowRamControl`] active inside this transaction.
    #[must_use]
    pub const fn pending_shadow_control(&self) -> ShadowRamControl {
        self.delta.pending_shadow_control
    }
}

impl MmeRegisterFile for Maxwell3dRegisterTransaction<'_> {
    fn read_reg(&mut self, method: u16) -> u32 {
        self.delta.read_reg(self.bank, method)
    }

    fn write_provisional(&mut self, method: u16, arg: u32) {
        self.delta.write_provisional(self.bank, method, arg);
    }

    fn commit(&mut self) {
        for (method, value) in std::mem::take(&mut self.delta.pending_shadow) {
            self.bank.write_shadow_direct(method, value);
        }
        for (method, value) in std::mem::take(&mut self.delta.pending_regs) {
            let _ = self.bank.write_direct(method, value);
        }
        if self.delta.shadow_control_changed {
            self.bank
                .set_shadow_control(self.delta.pending_shadow_control);
            self.delta.shadow_control_changed = false;
        }
    }

    fn rollback(&mut self) {
        self.delta.clear(self.bank.shadow_control());
    }
}

#[cfg(test)]
mod tests {
    use viberden_hw_spec::maxwell::MaxwellSpecError;

    use super::{
        CONST_BUFFER_DATA_FIRST, CONST_BUFFER_DATA_LAST, CONST_BUFFER_OFFSET, DirtyMask,
        FALCON_FIRMWARE_CALL4, MAXWELL_3D_DIRTY_WORDS, MAXWELL_3D_REG_COUNT,
        MAXWELL_3D_SHADOW_RAM_CONTROL, Maxwell3dProvisionalView, Maxwell3dRegisterTransaction,
        RegisterBank, SHADOW_SCRATCH_BASE, ShadowRamControl, hash_of_register,
        is_draw_volatile_reg,
    };
    use crate::maxwell::{
        LOAD_MME_INSTRUCTION_RAM, LOAD_MME_INSTRUCTION_RAM_POINTER, LOAD_MME_START_ADDRESS_RAM,
        LOAD_MME_START_ADDRESS_RAM_POINTER, MaxwellFrontError, MmeRegisterFile,
    };

    #[test]
    fn shadow_ram_control_decode_valid_and_invalid() {
        assert_eq!(ShadowRamControl::default(), ShadowRamControl::Track);
        assert_eq!(ShadowRamControl::decode(0), Ok(ShadowRamControl::Track));
        assert_eq!(
            ShadowRamControl::decode(1),
            Ok(ShadowRamControl::TrackWithFilter)
        );
        assert_eq!(
            ShadowRamControl::decode(2),
            Ok(ShadowRamControl::Passthrough)
        );
        assert_eq!(ShadowRamControl::decode(3), Ok(ShadowRamControl::Replay));
        assert_eq!(
            ShadowRamControl::decode(4),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "shadow_ram_control",
                    raw: 4,
                }
            ))
        );
        assert_eq!(
            ShadowRamControl::decode(u32::MAX),
            Err(MaxwellFrontError::Spec(
                MaxwellSpecError::InvalidEnumField {
                    field: "shadow_ram_control",
                    raw: u32::MAX,
                }
            ))
        );
    }

    #[test]
    fn dirty_mask_mark_query_clear_and_take_indices() {
        let mut mask = DirtyMask::<4>::default();
        assert!(!mask.any_dirty());
        assert!(!mask.is_dirty(0));
        assert!(!mask.is_dirty(256)); // out of bounds

        mask.mark(0);
        mask.mark(63);
        mask.mark(64);
        mask.mark(130);
        mask.mark(255);
        mask.mark(256); // out of bounds ignored

        assert!(mask.any_dirty());
        assert!(mask.is_dirty(0));
        assert!(mask.is_dirty(63));
        assert!(mask.is_dirty(64));
        assert!(mask.is_dirty(130));
        assert!(mask.is_dirty(255));
        assert!(!mask.is_dirty(1));
        assert!(!mask.is_dirty(256));

        let drained = mask.take_dirty_indices();
        assert_eq!(drained, vec![0, 63, 64, 130, 255]);
        assert!(!mask.any_dirty());
        assert_eq!(mask.take_dirty_indices(), Vec::<usize>::new());

        mask.mark(5);
        assert!(mask.any_dirty());
        mask.clear();
        assert!(!mask.any_dirty());
        assert!(!mask.is_dirty(5));
    }

    #[test]
    fn register_bank_shadow_modes_dirty_and_generation() -> Result<(), MaxwellFrontError> {
        let mut bank = RegisterBank::<16, 1>::default();
        assert_eq!(bank.shadow_control(), ShadowRamControl::Track);
        assert_eq!(bank.generation(), 0);
        assert_eq!(bank.read(0), 0);
        assert_eq!(bank.read(99), 0);
        assert_eq!(bank.read_shadow(99), 0);

        // Passthrough: writes active reg only; same value does not mark dirty or bump generation.
        bank.set_shadow_control(ShadowRamControl::Passthrough);
        assert_eq!(bank.write(2, 0)?, 0);
        assert_eq!(bank.generation(), 0);
        assert!(!bank.dirty().any_dirty());

        assert_eq!(bank.write(2, 0xAAAA)?, 0xAAAA);
        assert_eq!(bank.read(2), 0xAAAA);
        assert_eq!(bank.read_shadow(2), 0);
        assert_eq!(bank.generation(), 1);
        assert!(bank.dirty().is_dirty(2));

        // Same value again: no generation bump.
        assert_eq!(bank.take_dirty_indices(), vec![2]);
        assert_eq!(bank.write(2, 0xAAAA)?, 0xAAAA);
        assert_eq!(bank.generation(), 1);
        assert!(!bank.dirty().any_dirty());

        // Track & TrackWithFilter: writes both shadow and active regs.
        bank.set_shadow_control(ShadowRamControl::Track);
        assert_eq!(bank.write(3, 0x1111)?, 0x1111);
        assert_eq!(bank.read(3), 0x1111);
        assert_eq!(bank.read_shadow(3), 0x1111);
        assert_eq!(bank.generation(), 2);

        bank.set_shadow_control(ShadowRamControl::TrackWithFilter);
        assert_eq!(bank.write(4, 0x2222)?, 0x2222);
        assert_eq!(bank.read(4), 0x2222);
        assert_eq!(bank.read_shadow(4), 0x2222);
        assert_eq!(bank.generation(), 3);

        // Passthrough modifies active reg 3 without changing shadow 3.
        bank.set_shadow_control(ShadowRamControl::Passthrough);
        assert_eq!(bank.write(3, 0x9999)?, 0x9999);
        assert_eq!(bank.read(3), 0x9999);
        assert_eq!(bank.read_shadow(3), 0x1111);
        assert_eq!(bank.generation(), 4);

        // Replay ignores argument and restores shadow 3 (0x1111).
        bank.set_shadow_control(ShadowRamControl::Replay);
        assert_eq!(bank.write(3, 0xDEAD)?, 0x1111);
        assert_eq!(bank.read(3), 0x1111);
        assert_eq!(bank.read_shadow(3), 0x1111);
        assert_eq!(bank.generation(), 5);
        assert_eq!(bank.take_dirty_indices(), vec![3, 4]);

        // Out-of-bounds fails closed.
        assert_eq!(
            bank.write(16, 1),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds"
            ))
        );
        assert_eq!(
            bank.write_direct(16, 1),
            Err(MaxwellFrontError::InvalidEngineConfig(
                "register method out of bounds"
            ))
        );
        Ok(())
    }

    #[test]
    fn maxwell_3d_register_transaction_commit_rollback_and_side_effects()
    -> Result<(), MaxwellFrontError> {
        let mut bank = RegisterBank::<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>::new();
        bank.write_direct(CONST_BUFFER_OFFSET, 0x10)?;
        bank.write_direct(LOAD_MME_INSTRUCTION_RAM_POINTER, 5)?;
        bank.write_direct(LOAD_MME_START_ADDRESS_RAM_POINTER, 2)?;
        let _ = bank.take_dirty_indices();
        let base_gen = bank.generation();

        // Rollback discards all provisional writes, shadow updates, and shadow_control changes.
        {
            let mut tx = Maxwell3dRegisterTransaction::new(&mut bank);
            tx.write_provisional(
                MAXWELL_3D_SHADOW_RAM_CONTROL,
                ShadowRamControl::Passthrough as u32,
            );
            assert_eq!(tx.pending_shadow_control(), ShadowRamControl::Passthrough);
            tx.write_provisional(0x0200, 0xBEEF);
            tx.write_provisional(FALCON_FIRMWARE_CALL4, 0);
            tx.write_provisional(CONST_BUFFER_DATA_FIRST, 0xAA);
            tx.write_provisional(LOAD_MME_INSTRUCTION_RAM, 0x11);
            tx.write_provisional(LOAD_MME_START_ADDRESS_RAM, 0x22);
            // Macro-range write (>= 0x0E00) is ignored.
            tx.write_provisional(0x0E00, 0x9999);
            assert_eq!(tx.read_reg(0x0200), 0xBEEF);
            assert_eq!(tx.read_reg(SHADOW_SCRATCH_BASE), 1);
            assert_eq!(tx.read_reg(CONST_BUFFER_OFFSET), 0x14);
            assert_eq!(tx.read_reg(LOAD_MME_INSTRUCTION_RAM_POINTER), 6);
            assert_eq!(tx.read_reg(LOAD_MME_START_ADDRESS_RAM_POINTER), 3);
            tx.rollback();
            assert_eq!(tx.pending_shadow_control(), ShadowRamControl::Track);
        }
        assert_eq!(bank.generation(), base_gen);
        assert!(!bank.dirty().any_dirty());
        assert_eq!(bank.read(0x0200), 0);
        assert_eq!(bank.read_shadow(0x0200), 0);
        assert_eq!(bank.read(SHADOW_SCRATCH_BASE), 0);
        assert_eq!(bank.read(CONST_BUFFER_OFFSET), 0x10);
        assert_eq!(bank.shadow_control(), ShadowRamControl::Track);

        // Non-committing provisional view observes provisional writes without mutating bank.
        {
            let mut view = Maxwell3dProvisionalView::new(&bank);
            view.write_provisional(0x0200, 0x1234);
            view.write_provisional(
                MAXWELL_3D_SHADOW_RAM_CONTROL,
                ShadowRamControl::Passthrough as u32,
            );
            view.write_provisional(0x0200, 0x5678);
            assert_eq!(view.read_reg(0x0200), 0x5678);
            view.write_provisional(
                MAXWELL_3D_SHADOW_RAM_CONTROL,
                ShadowRamControl::Replay as u32,
            );
            view.write_provisional(0x0200, 0x9999);
            assert_eq!(view.read_reg(0x0200), 0x1234);
            view.commit();
            assert_eq!(view.read_reg(0x0200), 0);
        }
        assert_eq!(bank.generation(), base_gen);
        assert_eq!(bank.read(0x0200), 0);
        assert_eq!(bank.shadow_control(), ShadowRamControl::Track);

        // Commit applies shadow tracking, replay, and all 4 side effects atomically.
        {
            let mut tx = Maxwell3dRegisterTransaction::new(&mut bank);
            tx.write_provisional(
                MAXWELL_3D_SHADOW_RAM_CONTROL,
                ShadowRamControl::Track as u32,
            );
            tx.write_provisional(0x0200, 0xCAFE);
            tx.write_provisional(
                MAXWELL_3D_SHADOW_RAM_CONTROL,
                ShadowRamControl::Passthrough as u32,
            );
            tx.write_provisional(0x0200, 0x0001);
            assert_eq!(tx.read_reg(0x0200), 0x0001);
            tx.write_provisional(
                MAXWELL_3D_SHADOW_RAM_CONTROL,
                ShadowRamControl::Replay as u32,
            );
            tx.write_provisional(0x0200, 0x9999);
            assert_eq!(tx.read_reg(0x0200), 0xCAFE);

            tx.write_provisional(FALCON_FIRMWARE_CALL4, 0);
            tx.write_provisional(CONST_BUFFER_DATA_LAST, 0x55);
            tx.write_provisional(LOAD_MME_INSTRUCTION_RAM, 0x11);
            tx.write_provisional(LOAD_MME_START_ADDRESS_RAM, 0x22);
            tx.commit();
        }
        assert_eq!(bank.shadow_control(), ShadowRamControl::Replay);
        assert_eq!(bank.read(0x0200), 0xCAFE);
        assert_eq!(bank.read_shadow(0x0200), 0xCAFE);
        assert_eq!(
            bank.read_shadow(MAXWELL_3D_SHADOW_RAM_CONTROL),
            ShadowRamControl::Replay as u32
        );
        assert_eq!(bank.read(SHADOW_SCRATCH_BASE), 1);
        assert_eq!(bank.read(CONST_BUFFER_OFFSET), 0x14);
        assert_eq!(bank.read(LOAD_MME_INSTRUCTION_RAM_POINTER), 6);
        assert_eq!(bank.read(LOAD_MME_START_ADDRESS_RAM_POINTER), 3);
        assert!(bank.generation() > base_gen);
        assert!(bank.dirty().is_dirty(0x0200));
        assert!(bank.dirty().is_dirty(usize::from(SHADOW_SCRATCH_BASE)));
        Ok(())
    }

    #[test]
    fn provisional_view_rollback_discards_buffered_writes() -> Result<(), MaxwellFrontError> {
        let mut bank: RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS> =
            RegisterBank::new();
        bank.write(0x0200, 0x1111)?;
        let mut view = Maxwell3dProvisionalView::new(&bank);
        view.write_provisional(0x0200, 0x2222);
        assert_eq!(view.read_reg(0x0200), 0x2222);
        view.rollback();
        assert_eq!(view.read_reg(0x0200), 0x1111);
        Ok(())
    }

    type Bank = RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS>;

    /// The hash that a bank with these values has if nothing was ever written twice.
    fn hash_of_values(bank: &Bank) -> u128 {
        let values = bank.regs.iter().copied().enumerate();
        let state = values.filter(|&(idx, _)| !is_draw_volatile_reg(idx));
        state.fold(0, |all, (idx, value)| {
            all ^ hash_of_register(idx, 0) ^ hash_of_register(idx, value)
        })
    }

    #[test]
    fn the_hash_of_the_draw_state_follows_every_writer() -> Result<(), MaxwellFrontError> {
        // A register that is state, one that is not, and two in a row that are.
        const STATE: u16 = 0x0546;
        const VOLATILE: u16 = 0x050D;
        const ROW: usize = 0x0200;
        let modes = [
            ShadowRamControl::Track,
            ShadowRamControl::Passthrough,
            ShadowRamControl::Replay,
        ];
        let mut bank = Bank::new();
        let mut seen = vec![bank.draw_state_hash()];
        let mut check = |bank: &Bank, what: &str| {
            assert_eq!(bank.draw_state_hash(), hash_of_values(bank), "{what}");
            assert!(!seen.contains(&bank.draw_state_hash()), "{what} changed it");
            seen.push(bank.draw_state_hash());
        };
        bank.set_reset_default(STATE, 7);
        check(&bank, "the reset default");
        for (at, mode) in (1_u32..).zip(modes) {
            // What the last mode puts back comes from the shadow.
            for idx in [usize::from(STATE), ROW, ROW + 1, ROW + 2] {
                bank.write_shadow_direct(u16::try_from(idx).unwrap(), at * 100);
            }
            bank.set_shadow_control(mode);
            bank.write(STATE, at * 10)?;
            check(&bank, "write");
            bank.write_direct(STATE, at * 10 + 1)?;
            check(&bank, "write_direct");
            let before = (bank.draw_state_hash(), bank.draw_state_gen());
            let undo = bank.save_undo_and_write(STATE, at * 10 + 2)?;
            assert_eq!(bank.draw_state_hash(), hash_of_values(&bank));
            assert_ne!(bank.draw_state_hash(), before.0);
            bank.restore_undo_with_draw_gen(&[undo], mode, 0, before.1);
            assert_eq!((bank.draw_state_hash(), bank.draw_state_gen()), before);
            bank.write_increasing_plain_slice(ROW, &[at, at + 1]);
            check(&bank, "a row of registers");
            bank.write_non_increasing_plain_slice(ROW + 2, &[at, at + 1, at + 2]);
            check(&bank, "one register many times");
            let before = bank.draw_state_hash();
            bank.write(VOLATILE, at)?;
            bank.write_direct(VOLATILE, at + 1)?;
            assert_eq!(bank.draw_state_hash(), before, "it is no state");
        }
        Ok(())
    }

    #[test]
    fn no_two_values_of_registers_have_the_same_hash() {
        let mut halves = std::collections::HashSet::new();
        for idx in 0..=MAXWELL_3D_REG_COUNT {
            for value in [0, 1, 2, 3, 0x10, 0x3F80_0000, 0x8000_0000, u32::MAX] {
                let hash = hash_of_register(idx, value);
                assert!(halves.insert(hash >> 64), "{idx:#x} {value:#x}");
                assert!(
                    halves.insert(hash & u128::from(u64::MAX)),
                    "{idx:#x} {value:#x}"
                );
            }
        }
    }

    #[test]
    fn set_reset_default_initializes_regs_and_shadow_without_dirty_or_generation()
    -> Result<(), MaxwellFrontError> {
        let mut bank: RegisterBank<MAXWELL_3D_REG_COUNT, MAXWELL_3D_DIRTY_WORDS> =
            RegisterBank::new();
        bank.set_reset_default(0x056E, 1);
        assert_eq!(bank.read(0x056E), 1);
        assert_eq!(bank.read_shadow(0x056E), 1);
        assert_eq!(bank.generation(), 0);
        assert!(!bank.dirty().any_dirty());

        // Under ShadowRamControl::Replay, writes replay the reset default from shadow RAM.
        bank.set_shadow_control(ShadowRamControl::Replay);
        assert_eq!(bank.write(0x056E, 0)?, 1);
        assert_eq!(bank.read(0x056E), 1);
        assert_eq!(bank.generation(), 0);
        assert!(!bank.dirty().any_dirty());

        // Out-of-bounds method is safely ignored.
        bank.set_reset_default(u16::MAX, 0xDEAD);
        assert_eq!(bank.generation(), 0);
        Ok(())
    }
}
