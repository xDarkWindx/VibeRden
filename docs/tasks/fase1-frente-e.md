# Fase 1 — Frente E (Maxwell Front-End): Desenho Rodada 1, Lotes `1.5.1a`–`1.5.1d`

Desenho descartável de contrato da **Frente E** (`viberden-hw-spec::maxwell` + `viberden-gpu-core::maxwell`, Camada 1 `pure`, `#![forbid(unsafe_code)]`) sobre a base da Etapa 1.0 (`20ba3d7`). Subordinado a `PRINCIPLES.md`, `docs/architecture.md` (§2, §4, §5, §7.3, §8.1–§8.2, §9) e `docs/tasks/fase1.md` (§1, §4).

---

## 1. Classificação de Superfície

- **Classe:** `Contrato` (`docs/roles/orchestrator.md` §1 — adiciona itens `pub` em dois crates da Camada 1).
- **Trailer obrigatório no 1º commit:** `Surface: contract (viberden-hw-spec::maxwell and viberden-gpu-core::maxwell pub API)`.
- **Ilhas `unsafe`:** nenhuma (`#![forbid(unsafe_code)]` em `crates/viberden-hw-spec/src/lib.rs:1` e `crates/viberden-gpu-core/src/lib.rs:1`).
- **Tipos que cruzam fronteira de estágio/thread:** todos os valores emitidos por `Puller` (`MaxwellOp`, `MaxwellOpKind`, `SyncpointAction`, `SemaphoreAction`, `SemaphoreAcquireOp`, `I2mUploadOp`, `DmaCopyOp`, `DmaClearOp`, `DmaQueryReport`) + `WritePos` (`viberden_memory_model::WritePos`) e `GpuVAddrRange` (`crates/viberden-gpu-core/src/pipeline.rs:24`) são `Send + Sync + 'static`, por valor, sem ponteiros nem mutabilidade interior.
- **Superfície `pub` imediata (`1.5.1a` + `1.5.1b`):**
  - `viberden_hw_spec::maxwell`: `MaxwellSpecError`, `MaxwellEngineClass`, `SubmissionMode`, `GpfifoEntry`, `MethodHeader`, `FenceOp`, `FenceAction`, `SemaphoreTriggerOp`, `puller_method`, `i2m_reg`, `dma_reg`, `DmaMemoryLayout`, `DmaTransferType`, `DmaSemaphoreType`, `DmaRemapSwizzle`, `LaunchDma`, `DmaBlockSize`, `DmaRemapControl`, `TextureHandle`, `TicHeaderVersion`, `TextureFormat`, `TextureType`, `ComponentType`, `SwizzleSource`, `MsaaMode`, `TicDescriptor`, `WrapMode`, `DepthCompareFunc`, `TextureFilter`, `TextureMipmapFilter`, `SamplerReduction`, `TscDescriptor`.
  - `viberden_gpu_core::maxwell`: `MaxwellFrontError`, `PullerLimits`, `PullerCounters`, `Puller`, `SyncpointAction`, `SemaphoreAcquireOp`, `SemaphoreAction`, `I2mLayout`, `I2mUploadOp`, `DmaCopyKind`, `DmaCopyOp`, `DmaClearOp`, `DmaQueryReport`, `MaxwellOpKind`, `MaxwellOp`, `EngineMethodDispatch`, `block_linear_footprint_bytes`, além do re-export canônico `TicDescriptor`, `TscDescriptor`, `TextureHandle` de `viberden_hw_spec::maxwell` (`docs/architecture.md` §8.2.1).

---

## 2. Fatiamento da Rodada 1 (`1.5.1a`–`1.5.1d`)

Cada sublote tem **1 efeito por commit**, teto **≤ ~400 LOC de produção** (fora testes), zero crates vazios no workspace, e mantém `crates/viberden-gpu-core/src/{synthetic.rs, replay.rs}` 100% intactos e verdes.

| Sublote | Arquivos alvo | Escopo (1 efeito) | LOC prod. est. | Dependências |
| --- | --- | --- | --- | --- |
| **`1.5.1a`** | `crates/viberden-hw-spec/src/maxwell/{mod.rs, fifo.rs, engines.rs, descriptors.rs}` (substitui placeholder `src/maxwell.rs`) | Fatos declarativos Maxwell (classes de motor, bitfields GPFIFO/MethodHeader/FenceAction, offsets Puller/I2M/DMA, decodificador canônico único de TIC/TSC) com 2ª fonte independente citada (`rnndb` / `open-gpu-doc` / `deko3d` / `libnx`). | ~360 | `viberden-types` (já em `Cargo.toml`) |
| **`1.5.1b`** | `crates/viberden-gpu-core/src/maxwell/{mod.rs, puller.rs, dma.rs}` + re-export em `src/lib.rs` | `Puller` puro invariante a fragmentação (palavra-a-palavra, rajada, corte mid-upload `9fca3e8f`/`8dcbeb8d`), `WritePos` fixo em retries, `SET_OBJECT` (`0x0000`), syncpoints/semaphores, decodificação pura de I2M (`0xA140`) e Maxwell DMA (`0xB0B5`) em `MaxwellOp` tipado. | ~380 | `1.5.1a` + **wiring de `viberden-hw-spec` em `viberden-gpu-core/Cargo.toml`** (ver §8) |
| **`1.5.1c`** | `crates/viberden-gpu-core/src/maxwell/mme.rs` | Carregador de bytecode MME (`0xB197` + import/export `EngineState::{macro_ram, macro_positions}`) e interpretador determinístico com orçamento de passos (`max_steps`) e teto de métodos emitidos (falha fechada + contador em laço infinito do guest). | ~320 | `1.5.1b` |
| **`1.5.1d`** | `crates/viberden-gpu-core/src/maxwell/{reg_file.rs, engine_3d.rs, engine_2d.rs}` | Banco sombra de registradores 2D/3D com geração/bitmask *dirty* por consumidor (`docs/architecture.md` §4.4) e ponte pura para `GpuOp` + `PassTracker` (`crates/viberden-gpu-core/src/pipeline.rs`), pronto para Rodada 2 (`viberden-shader` + `viberden-gpu-vk`). | ~390 | `1.5.1c` |

---

## 3. Desenho Detalhado — Lote `1.5.1a` (`viberden-hw-spec::maxwell`)

### 3.1 Evolução sem quebra de imports

Atualmente existe `crates/viberden-hw-spec/src/maxwell.rs` (4 linhas de docstring, zero itens) declarado como `pub mod maxwell;` em `crates/viberden-hw-spec/src/lib.rs:16`.
Em `1.5.1a`:
- Remove-se `src/maxwell.rs` e cria-se `src/maxwell/mod.rs` + submódulos `fifo.rs`, `engines.rs`, `descriptors.rs`.
- `crates/viberden-hw-spec/src/lib.rs` **não precisa mudar** (`pub mod maxwell;` resolve para `src/maxwell/mod.rs`), mantendo 100% de compatibilidade com importadores existentes.

### 3.2 Helpers internos de bitfield (zero truncamento, zero panic)

O workspace impõe `clippy::cast_possible_truncation = "deny"`, `clippy::cast_possible_wrap = "deny"`, `clippy::cast_sign_loss = "deny"`, `clippy::arithmetic_side_effects = "deny"`, `clippy::indexing_slicing = "deny"` (`Cargo.toml:40-67`). Em `src/maxwell/mod.rs` (privados `pub(super)`), usando const-generics + `wrapping_shl`/`wrapping_shr` para satisfazer `arithmetic_side_effects = "deny"` sem `#[allow]`/`#[expect]`:

```rust
pub(super) const fn bits_u32<const SHIFT: u32, const WIDTH: u32>(word: u32) -> u32 {
    const { assert!(SHIFT < 32 && WIDTH >= 1 && WIDTH <= 32 && SHIFT + WIDTH <= 32); }
    let mask = if WIDTH == 32 { u32::MAX } else { 1_u32.wrapping_shl(WIDTH).wrapping_sub(1) };
    word.wrapping_shr(SHIFT) & mask
}

pub(super) const fn bits_u64<const SHIFT: u32, const WIDTH: u32>(word: u64) -> u64 {
    const { assert!(SHIFT < 64 && WIDTH >= 1 && WIDTH <= 64 && SHIFT + WIDTH <= 64); }
    let mask = if WIDTH == 64 { u64::MAX } else { 1_u64.wrapping_shl(WIDTH).wrapping_sub(1) };
    word.wrapping_shr(SHIFT) & mask
}

pub(super) const fn u32_to_u16_masked(val: u32) -> u16 {
    let [b0, b1, _, _] = val.to_le_bytes();
    u16::from_le_bytes([b0, b1])
}

pub(super) const fn u32_to_u8_masked(val: u32) -> u8 {
    let [b0, _, _, _] = val.to_le_bytes();
    b0
}

pub(super) const fn sign_extend_13(raw: u32) -> i16 {
    let masked = bits_u32::<0, 13>(raw);
    // Bit 12 is sign bit; widen via byte extraction to avoid `as` truncation/wrap.
    let extended = if (masked & 0x1000) != 0 { masked | 0xE000 } else { masked };
    let [b0, b1, _, _] = extended.to_le_bytes();
    i16::from_le_bytes([b0, b1])
}
```

Todas as operações verificam `SHIFT`/`WIDTH` em tempo de compilação (`const { assert!(...) }`), usam `wrapping_shl`/`wrapping_shr`/`wrapping_sub` e `to_le_bytes()`/`from_le_bytes()`, passando sem `#[allow]`/`#[expect]`.

### 3.3 Erro tipado (`src/maxwell/mod.rs`)

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MaxwellSpecError {
    UnknownEngineClass(u32),
    ReservedSubmissionMode(u8),
    InvalidEnumField { field: &'static str, raw: u32 },
}
```
Implementa `fmt::Display` e `std::error::Error`.

### 3.4 `src/maxwell/fifo.rs` — GPFIFO, Pushbuffer Method Header e Puller/Syncpoints

Fontes verificadas:
- Primária: `Vibeden/src/video_core/dma_pusher.h:39-103`, `Vibeden/src/video_core/engines/puller.h:30-80`.
- Segunda fonte independente (`AGENTS.md` §1): `NVIDIA/open-gpu-doc` (`classes/host/cla26f.h`, `manuals/volta/gv100/dev_pbdma.ref.txt`), `envytools/rnndb` (`fifo/dma-pusher`), `deko3d` (`source/maxwell/channel_gpfifo.cpp`, `include/deko3d.h`) e `libnx` (`nv/ioctl/channel.h`).

Itens `pub`:
- **`MaxwellEngineClass`** (`#[repr(u32)]`, `Copy + Eq + Hash`):
  - `Fermi2d = 0x902D` (`FERMI_TWOD_A`)
  - `KeplerInlineToMemory = 0xA140` (`KEPLER_INLINE_TO_MEMORY_B`)
  - `MaxwellDma = 0xB0B5` (`MAXWELL_DMA_COPY_A`)
  - `Maxwell3d = 0xB197` (`MAXWELL_B`)
  - `MaxwellCompute = 0xB1C0` (`KEPLER_COMPUTE_B`)
  - `pub const fn try_from_u32(raw: u32) -> Result<Self, MaxwellSpecError>`
- **`GpfifoEntry`** (`Copy + Eq + Hash`):
  - `pub addr: GpuVAddr` (bits `[0..40)` — 40-bit GMMU VA, alinhamento validado no Puller)
  - `pub allow_flush: bool` (bit `40`)
  - `pub is_push_buffer: bool` (bit `41`)
  - `pub word_count: WordCount` (bits `[42..63)` — 21 bits, contagem de words `u32`, nunca confundida com `ByteLen`)
  - `pub sync: bool` (bit `63`)
  - `pub const fn decode(raw: u64) -> Self` e `pub const fn encode(self) -> Option<u64>` (retorna `None` se `addr >= 1 << 40` ou `word_count >= 1 << 21`).
- **`SubmissionMode`** (`#[repr(u8)]`, `Copy + Eq + Hash`):
  - `IncreasingOld = 0`, `Increasing = 1`, `NonIncreasingOld = 2`, `NonIncreasing = 3`, `Inline = 4`, `IncreasingOnce = 5`.
  - Valores `6..=7` falham fechado com `MaxwellSpecError::ReservedSubmissionMode(raw)`.
- **`MethodHeader`** (`Copy + Eq + Hash`):
  - `pub method: u16` (bits `[0..13)` — offset em words `u32`, `0..=0x1FFF`)
  - `pub subchannel: u8` (bits `[13..16)` — `0..=7`)
  - `pub arg_or_count: u16` (bits `[16..29)` — `count` em `Increasing`/`NonIncreasing`/`IncreasingOnce`, valor inline de 13 bits em `Inline`)
  - `pub mode: SubmissionMode` (bits `[29..32)`)
  - `pub const fn decode(word: u32) -> Result<Self, MaxwellSpecError>` e `pub const fn encode(self) -> Option<u32>`.
- **`pub mod puller_method`** (offsets em words `u32`, conforme `cla26f.h` / `dma_pusher.h:56-79`):
  - `SET_OBJECT: u16 = 0x0000`, `ILLEGAL: u16 = 0x0001`, `NOP: u16 = 0x0002`, `SEMAPHORE_ADDRESS_HIGH: u16 = 0x0004`, `SEMAPHORE_ADDRESS_LOW: u16 = 0x0005`, `SEMAPHORE_SEQUENCE: u16 = 0x0006`, `SEMAPHORE_TRIGGER: u16 = 0x0007`, `NON_STALL_INTERRUPT: u16 = 0x0008`, `WRCACHE_FLUSH: u16 = 0x0009`, `REF_CNT: u16 = 0x0014`, `SEMAPHORE_ACQUIRE: u16 = 0x001A`, `SEMAPHORE_RELEASE: u16 = 0x001B`, `SYNCPOINT_PAYLOAD: u16 = 0x001C`, `SYNCPOINT_ACTION: u16 = 0x001D`, `WAIT_FOR_IDLE: u16 = 0x001E`, `NON_PULLER_METHODS: u16 = 0x0040`.
- **`FenceOp`** (`Acquire = 0`, `Increment = 1`) e **`FenceAction`** (`pub op: FenceOp`, `pub syncpoint_id: u32` bits `[8..32)`), `decode(u32)` / `encode(self) -> Option<u32>`.
- **`SemaphoreTriggerOp`** (`#[repr(u8)]`, `Copy + Eq + Hash`, bits `[0..4)` de `SEMAPHORE_TRIGGER` `0x0007`, conforme `cla26f.h` / `Vibeden/src/video_core/engines/puller.cpp:716-739`):
  - `AcquireEqual = 0x1`, `WriteLong = 0x2` (release de 16 B: payload `u32` + padding `u32` + timestamp `u64`), `AcquireGequal = 0x4`, `AcquireMask = 0x8`.
  - `pub const fn decode(trigger_word: u32) -> Result<Self, MaxwellSpecError>`: rejeita fail-closed qualquer valor em bits `[0..4)` fora de `{0x1, 0x2, 0x4, 0x8}` com `MaxwellSpecError::InvalidEnumField { field: "semaphore_trigger_op", raw }`.
- **Regra de `SET_OBJECT` (`0x0000`) GF100+ (`cla26f.h`):** o argumento de `SET_OBJECT` codifica `(engine_id << 16) | class_id`, com `class_id` em bits `[0..16)` e `engine_id` opcional em bits `[16..21)`. `MaxwellEngineClass::decode_set_object(raw: u32) -> Result<Self, MaxwellSpecError>` rejeita fail-closed se bits `[21..32) != 0` (`UnknownEngineClass(raw)`) e decodifica `bits_u32::<0, 16>(raw)` contra as 5 classes válidas.

### 3.5 `src/maxwell/engines.rs` — Offsets e Bitfields Declarativos de I2M (`0xA140`) e DMA (`0xB0B5`)

Fontes verificadas:
- Primária: `Vibeden/src/video_core/engines/{kepler_memory.h:54-89, engine_upload.h:24-60, maxwell_dma.h:34-330}`.
- Segunda fonte independente: `envytools/rnndb/graph/gk104_p2mf.xml`, `NVIDIA/open-gpu-doc/classes/dma-copy/clb0b5.h`, `envytools/rnndb/fifo/gk104_copy.xml`, `deko3d` (`cmdbuf` I2M/DMA).

Itens `pub`:
- **`pub mod i2m_reg`** (offsets em words `u32` — `byte_offset / 4`):
  - `LINE_LENGTH_IN = 0x0060`, `LINE_COUNT = 0x0061`, `DST_ADDR_HIGH = 0x0062`, `DST_ADDR_LOW = 0x0063`, `DST_PITCH = 0x0064`, `DST_BLOCK_SIZE = 0x0065`, `DST_WIDTH = 0x0066`, `DST_HEIGHT = 0x0067`, `DST_DEPTH = 0x0068`, `DST_LAYER = 0x0069`, `DST_X = 0x006A`, `DST_Y = 0x006B`, `LAUNCH_EXEC = 0x006C`, `LOAD_INLINE_DATA = 0x006D`.
- **`pub mod dma_reg`** (offsets em words `u32`, divididos por 4 dos offsets em bytes de `clb0b5.h` / `maxwell_dma.h:316-329`):
  - `NOP = 0x0040`, `SEMAPHORE_ADDR_HIGH = 0x0090`, `SEMAPHORE_ADDR_LOW = 0x0091`, `SEMAPHORE_PAYLOAD = 0x0092`, `LAUNCH_DMA = 0x00C0`, `OFFSET_IN_HIGH = 0x0100`, `OFFSET_IN_LOW = 0x0101`, `OFFSET_OUT_HIGH = 0x0102`, `OFFSET_OUT_LOW = 0x0103`, `PITCH_IN = 0x0104`, `PITCH_OUT = 0x0105`, `LINE_LENGTH_IN = 0x0106`, `LINE_COUNT = 0x0107`, `REMAP_CONST_A = 0x01C0`, `REMAP_CONST_B = 0x01C1`, `REMAP_COMPONENTS = 0x01C2`, `DST_BLOCK_SIZE = 0x01C3`, `DST_WIDTH = 0x01C4`, `DST_HEIGHT = 0x01C5`, `DST_DEPTH = 0x01C6`, `DST_LAYER = 0x01C7`, `DST_ORIGIN = 0x01C8`, `SRC_BLOCK_SIZE = 0x01CA`, `SRC_WIDTH = 0x01CB`, `SRC_HEIGHT = 0x01CC`, `SRC_DEPTH = 0x01CD`, `SRC_LAYER = 0x01CE`, `SRC_ORIGIN = 0x01CF`.
- **`LaunchDma::decode(u32) -> Result<Self, MaxwellSpecError>`**: decodifica `transfer_type: DmaTransferType` (`None=0`, `Pipelined=1`, `NonPipelined=2`; `3` rejeitado), `flush_enable`, `semaphore_type: DmaSemaphoreType` (`None=0`, `ReleaseOneWord=1`, `ReleaseFourWord=2`; `3` rejeitado), `src_layout: DmaMemoryLayout`, `dst_layout: DmaMemoryLayout`, `multi_line_enable`, `remap_enable`, `bypass_l2`.
- **`DmaBlockSize::decode(u32)`**: `width_log2`, `height_log2`, `depth_log2`, `gob_height` (nibbles `[0..4)`, `[4..8)`, `[8..12)`, `[12..16)`).
- **`DmaRemapControl::decode(u32) -> Result<Self, MaxwellSpecError>`**: `dst_components: [DmaRemapSwizzle; 4]` (bits `[0..3)`, `[4..7)`, `[8..11)`, `[12..15)` — `7` rejeitado), `component_size_bytes: u8` (`1..=4`), `src_components: u8` (`1..=4`), `dst_component_count: u8` (`1..=4`).

### 3.6 `src/maxwell/descriptors.rs` — Decodificador Canônico Único de TIC / TSC

Regra de `docs/architecture.md` §8.2.1 (`Vibeden c8953647`): **um único decodificador puro de TIC/TSC** compartilhado por gráficos, compute e caches.
Fontes verificadas: `Vibeden/src/video_core/textures/texture.h:16-402` + `envytools/rnndb/graph/gm107_texture.xml` + `deko3d/source/maxwell/tic.h` e `tsc.h`.

Itens `pub`:
- **`TextureHandle`** (`Copy + Eq + Hash`): `tic_id: u32` (bits `[0..20)`), `tsc_id: u32` (bits `[20..32)`), `decode(raw: u32)` e `decode_pair(raw: u32, via_header_index: bool) -> (u32, u32)`.
- **`TicDescriptor`** (`Copy + Eq + Hash`, sem padding para chave de cache §2):
  - `pub fn decode(words: [u32; 8]) -> Result<Self, MaxwellSpecError>`
  - Campos decodificados: `format: TextureFormat`, `component_types: [ComponentType; 4]`, `swizzle: [SwizzleSource; 4]`, `address: GpuVAddr` (48-bit `address_high[0..16] << 32 | address_low`), `header_version: TicHeaderVersion` (`0..=4`; `5..=7` rejeitado), `texture_type: TextureType` (`0..=8`; `9..=15` rejeitado), `width: u32` (`width_minus_one + 1`, ou 32-bit `((w3[0..16] << 16) | w4[0..16]) + 1` com `checked_add(1)` em `OneDBuffer` — rejeita `u32::MAX` overflow), `height: u32`, `depth: u32`, `base_layer: u16` (11 bits combinados `w4[16..19] | w2[16..21] << 3 | w2[29..32] << 8`), `max_mip_level: u8`, `res_min_mip_level: u8`, `res_max_mip_level: u8`, `pitch_bytes: u32` (`w3[0..16] << 5` quando `Pitch`/`PitchColorKey`, `0` caso contrário), `block_size_log2: [u8; 3]`, `srgb: bool`, `normalized_coords: bool`, `is_sparse: bool`, `msaa_mode: MsaaMode`, `min_lod_clamp_q4_8: u16`.
- **`TscDescriptor`** (`Copy + Eq + Hash`):
  - `pub fn decode(words: [u32; 8]) -> Result<Self, MaxwellSpecError>`
  - Campos decodificados: `wrap: [WrapMode; 3]`, `depth_compare_enabled: bool`, `depth_compare_func: DepthCompareFunc`, `srgb_conversion: bool`, `max_anisotropy_raw: u8`, `mag_filter: TextureFilter` (`1..=2`; `0`/`3` rejeitado), `min_filter: TextureFilter`, `mipmap_filter: TextureMipmapFilter` (`1..=3`; `0` rejeitado), `reduction: SamplerReduction` (`0..=2`; `3` rejeitado), `mip_lod_bias_q5_8: i16` (via `sign_extend_13`), `min_lod_clamp_q4_8: u16`, `max_lod_clamp_q4_8: u16`, `float_coord_normalization: bool`, `border_color_bits: [u32; 4]` (armazenado como `[u32; 4]` em vez de `[f32; 4]` para manter `Eq + Hash` exato sem surpresas de `NaN`/`-0.0`), `srgb_border_rgb: [u8; 3]`.

---

## 4. Desenho Detalhado — Lote `1.5.1b` (`viberden-gpu-core::maxwell::{puller, dma}`)

### 4.1 Layout de Módulos

- `crates/viberden-gpu-core/src/maxwell/mod.rs`: tipos públicos (`MaxwellOp`, `MaxwellOpKind`, `MaxwellFrontError`, `PullerLimits`, `PullerCounters`), re-exports de `puller` e `dma`.
- `crates/viberden-gpu-core/src/maxwell/puller.rs`: `Puller` (máquina de estados de stream + GPFIFO + `SET_OBJECT` + syncpoints/semaphores + dispatch para subcanais).
- `crates/viberden-gpu-core/src/maxwell/dma.rs`: `I2mState` (`0xA140`) e `MaxwellDmaState` (`0xB0B5`), decodificação pura em `I2mUploadOp`, `DmaCopyOp`, `DmaClearOp`, `DmaQueryReport`.

### 4.2 Contratos Públicos Principais

```rust
use viberden_hw_spec::maxwell::{FenceOp, MaxwellEngineClass, MaxwellSpecError, SubmissionMode};
use viberden_memory_model::WritePos;
use viberden_types::{ByteLen, ChannelHandle, GpuVAddr, WorkSeq};
use crate::pipeline::GpuVAddrRange;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PullerLimits {
    /// Max words accepted in a single method packet (`0..=8191` hardware max, cap configurable).
    pub max_method_words: u16,
    /// Max byte payload buffered by one in-flight I2M inline upload (default: 4 MiB).
    pub max_i2m_upload_bytes: usize,
    /// Max emitted ops in a single `push_words` / `push_gpfifo_segment` call (default: 65_536).
    pub max_ops_per_push: usize,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PullerCounters {
    pub gpfifo_entries_processed: u64,
    pub words_consumed: u64,
    pub methods_dispatched: u64,
    pub subchannel_binds: u64,
    pub syncpoint_increments: u64,
    pub syncpoint_acquires: u64,
    pub wfi_ops: u64,
    pub i2m_uploads: u64,
    pub dma_copies: u64,
    pub dma_clears: u64,
    pub dma_queries: u64,
    pub errors_rejected: u64,
}
```

**Operações puras emitidas (`MaxwellOp`):**
- Reutiliza `WritePos { work_seq: WorkSeq, op_ordinal: u32 }` de `viberden_memory_model::WritePos` (`crates/viberden-memory-model/src/page_ledger.rs:153-158`), garantindo ordem lexicográfica total `(WorkSeq, op_ordinal)` conforme `docs/architecture.md` §7.3.
- Todo `MaxwellOp` carrega:
  - `pub pos: WritePos` (ordinal atribuído **uma única vez** na emissão, preservado em retries)
  - `pub channel: ChannelHandle`
  - `pub reads: Vec<GpuVAddrRange>` (faixas virtuais lidas na GPU, ex.: `offset_in` do DMA)
  - `pub guest_memory_writes: Vec<GpuVAddrRange>` (faixas escritas na RAM/GPU, ex.: destino I2M, `offset_out` DMA, relatório 4 B / 16 B de semaphore/query — `docs/architecture.md` §8.1)
  - `pub kind: MaxwellOpKind` (variantes grandes encapsuladas em `Box<...>` para respeitar `clippy::large_enum_variant = "deny"`):
    - `BindSubchannel { subchannel: u8, class: MaxwellEngineClass }`
    - `Syncpoint(SyncpointAction)` (`Increment { id: u32, payload: u32 }` | `Acquire { id: u32, threshold: u32 }`)
    - `Semaphore(SemaphoreAction)`:
      - `Acquire { addr: GpuVAddr, payload: u32, op: SemaphoreAcquireOp }` onde `SemaphoreAcquireOp` é `Equal | Gequal | Mask` (`SEMAPHORE_ACQUIRE` `0x001A` emite `Equal`; `SEMAPHORE_TRIGGER` `0x0007` com `AcquireEqual`/`AcquireGequal`/`AcquireMask` emite o predicado correspondente; `reads = [addr..addr+4)`).
      - `Release { addr: GpuVAddr, payload: u32, byte_len: ByteLen }` onde `byte_len` é `ByteLen::new(4)` para `SEMAPHORE_RELEASE` (`0x001B`) e `ByteLen::new(16)` para `SEMAPHORE_TRIGGER::WriteLong` (`0x0007` payload + timestamp de 16 B); refletido diretamente em `guest_memory_writes = [GpuVAddrRange::new(addr, byte_len)?]`.
    - `WaitForIdle`
    - `WriteCacheFlush`
    - `I2mUpload(Box<I2mUploadOp>)` (destino, layout linear/block-linear, `bytes: Box<[u8]>`, `guest_memory_writes` calculado pelas fórmulas exatas abaixo)
    - `DmaCopy(Box<DmaCopyOp>)` (linear↔linear, pitch↔block-linear, block-linear↔block-linear, com `reads`/`guest_memory_writes` validados via `GpuVAddrRange` e footprint exato abaixo)
    - `DmaClear(Box<DmaClearOp>)` (quando `remap_enable` preenche destino usando apenas `CONST_A`/`CONST_B`/`NO_WRITE` sem fonte `SRC_*` — `reads` vazio; para `multi_line_enable = 0`: `byte_len = line_length_in * component_size_bytes * dst_component_count` via `checked_mul`, onde `line_length_in` é contagem de elementos/pixels e cada elemento escreve `component_size_bytes * dst_component_count` bytes, eliminando a classe `Vibeden 5982c380`; para `multi_line_enable = 1`: linear usa `(line_count - 1) * pitch_out + line_bytes` rejeitando `pitch_out < line_bytes` ou `pitch_out <= 0`, e block-linear usa `block_linear_footprint_bytes` — ou falha fechado com `InvalidDmaConfig` em combinação inválida)
    - `DmaQueryReport(DmaQueryReport)` (`addr: GpuVAddr`, `payload: u32`, `byte_len: ByteLen` = `4` para `ReleaseOneWord` ou `16` para `ReleaseFourWord` — declara cobertura integral de 16 B mesmo atravessando fronteira de página 4 KiB, `Vibeden 577b4656`)
    - `EngineMethod(EngineMethodDispatch)` (métodos de `Maxwell3d` / `Fermi2d` / `MaxwellCompute` encaminhados em ordem com `subchannel`, `class`, `method: u16`, `argument: u32`, `is_last_call: bool` — ponto de acoplamento limpo para `1.5.1c` MME e `1.5.1d` Engine 2D/3D).

**Regras exatas de endereço, pitch e footprint (`dma.rs`):**
- **Endereços GPU de 40 bits (`OFFSET_*_HIGH`, `DST_ADDR_HIGH`, `SEMAPHORE_ADDR_HIGH`):** fail-closed se bits `[8..32) != 0` (`InvalidAddressRange`), combinando `((hi & 0xFF) << 32) | lo` sem truncamento silencioso de endereços acima de 40 bits.
- **I2M linear multi-linha (`0xA140`):** `line_length_in > 0` e `line_count > 0` obrigatórios; para `line_count == 1`, `guest_memory_writes` cobre `[dst_va, dst_va + line_length_in)`; para `line_count > 1`, exige `dst_pitch >= line_length_in` e cobre `span = (line_count - 1) * dst_pitch + line_length_in` via `checked_mul`/`checked_add` (rejeitando `dst_pitch < line_length_in` ou overflow com `InvalidDmaConfig` / `InvalidAddressRange`), enquanto `expected_bytes` do payload inline é `line_length_in * line_count`.
- **Pitch assinado no Maxwell DMA (`pitch_in` / `pitch_out: i32` em `0xB0B5`):** para `multi_line_enable = 1` em layout linear (`line_count > 1`), `pitch <= 0` (inclui pitch negativo reverso ainda não suportado no andaime Fase 1) ou `u32::try_from(pitch) < line_bytes` **falha fechado** com `InvalidDmaConfig("negative or under-sized DMA pitch")` (zero silent cast para `u32` e zero intervalo invertido).
- **Footprint Tegra Block-Linear (`pub fn block_linear_footprint_bytes(width_bytes: u32, height: u32, depth: u32, block_height_log2: u8, block_depth_log2: u8) -> Result<ByteLen, MaxwellFrontError>`):** função pura compartilhada por `I2mUpload` e `DmaCopy` block-linear:
  - Constantes de hardware Tegra X1/Maxwell: GOB = `64` bytes de largura × `8` linhas de altura = `512` bytes (`gob_width = 64`, `gob_height = 8`); exige `width_bytes > 0`, `height > 0`, `depth > 0`, `block_height_log2 <= 5` (1..=32 GOBs/bloco) e `block_depth_log2 <= 5` (1..=32 slices/bloco).
  - Calcula `gobs_x = width_bytes.div_ceil(64)`, `block_lines = 8 << block_height_log2`, `blocks_y = height.div_ceil(block_lines)`, `block_slices = 1 << block_depth_log2`, `blocks_z = depth.div_ceil(block_slices)`, e `footprint = gobs_x * blocks_y * blocks_z * 512 * (1 << block_height_log2) * (1 << block_depth_log2)` usando apenas `u64::checked_mul` (falhando fechado em overflow). O resultado alimenta `reads` / `guest_memory_writes` em `GpuVAddrRange::new(base_va, footprint)?`.

**Erros tipados (`MaxwellFrontError`):**
- `Spec(MaxwellSpecError)`
- `InvalidLimit(&'static str)`
- `SubchannelOutOfRange(u8)`
- `UnboundSubchannel { subchannel: u8, method: u16 }`
- `IllegalPullerMethod(u16)`
- `UnsupportedMethod { class: MaxwellEngineClass, method: u16 }`
- `TruncatedCommand { remaining_words: u16 }`
- `TruncatedI2mUpload { written_bytes: usize, expected_bytes: usize }`
- `InvalidAddressRange { context: &'static str, gpu_va: GpuVAddr, len: ByteLen }`
- `MisalignedGpfifoAddress(GpuVAddr)`
- `OrdinalOverflow(WorkSeq)`
- `NonMonotonicWorkSeq { actual: WorkSeq, previous: WorkSeq }`
- `LimitExceeded { field: &'static str, actual: usize, limit: usize }`
- `InvalidDmaConfig(&'static str)`

### 4.3 Invariância a Fragmentação, Mid-Upload Split e Ordinal Fixo (`9fca3e8f` / `8dcbeb8d`)

1. **Máquina de estados de pacote no `Puller` (`PendingMethod`):**
   - `Puller` mantém `pending: Option<PendingMethod>` com `{ mode, subchannel, method, remaining_words }` — análogo a `FrontDecoder::pending` (`crates/viberden-gpu-core/src/synthetic.rs:186`), estendido para os 6 modos Maxwell (`IncreasingOld`, `Increasing`, `NonIncreasingOld`, `NonIncreasing`, `Inline`, `IncreasingOnce`).
   - Modo `Inline`: executa imediatamente no próprio header (`remaining_words = 0`, argumento = `header.arg_or_count`), sem entrar em `pending`.
   - Modo `Increasing` / `IncreasingOld`: cada palavra recebida despacha para `method` e incrementa `method = method.checked_add(1)` (falha se cruzar `0x1FFF`); `is_last_call = remaining_words == 1`.
   - Modo `NonIncreasing` / `NonIncreasingOld`: cada palavra despacha para o mesmo `method` (usado em `I2M::LOAD_INLINE_DATA` e bursts de dados).
   - Modo `IncreasingOnce`: 1ª palavra despacha para `method` e avança `method += 1`; todas as palavras seguintes ficam no novo `method` (usado para cabeçalho + payload inline).
   - Contagem `0` em modo não-inline é NOP legal do pushbuffer (consome 0 palavras, não entra em `pending`).
2. **Invariância a rajada vs palavra-a-palavra (`9fca3e8f` / `8dcbeb8d`):**
   - `push_words(&mut self, channel, work_seq, words: &[u32]) -> Result<Vec<MaxwellOp>, MaxwellFrontError>` processa **sempre** a mesma máquina de estados palavra a palavra (ou chunk contíguo em `NonIncreasing` apenas para `I2M::LOAD_INLINE_DATA`, drenando **sempre** no mesmo `write_offset` de `I2mState` sem nunca ultrapassar palavras anteriores).
   - **Mid-upload split de I2M (`0xA140`):** `I2mState` guarda `active: Option<ActiveI2mUpload>` com `{ dst_va, layout, expected_bytes, buffer: Vec<u8> }`. Um `LAUNCH_EXEC` inicia `active`; palavras `LOAD_INLINE_DATA` podem chegar em qualquer combinação de chunks (1 palavra, 3 palavras, rajada inteira, ou divididas entre dois `push_words` dentro do mesmo `WorkSeq`). Quando `buffer.len() >= expected_bytes`, trunca exatamente para `expected_bytes` (os últimos bytes padding do último `u32` não excedem `line_length_in * line_count`), encerra `active` e emite exatamente 1 `MaxwellOpKind::I2mUpload`. Palavras extras após `expected_bytes` sem novo `LAUNCH_EXEC` falham fechado (`InvalidDmaConfig("unexpected I2M data without active exec")`). `finish_submit()` rejeita tanto `pending.is_some()` quanto `i2m.is_active()` (`TruncatedCommand` / `TruncatedI2mUpload`).
3. **Ordinal interno fixo preservado em retries (`docs/tasks/fase1.md` §4, `docs/architecture.md` §7.3):**
   - `Puller` mantém `(active_work_seq: WorkSeq, next_ordinal: u32)`.
   - Quando `work_seq > active_work_seq`: atualiza `active_work_seq = work_seq` e zera `next_ordinal = 0`.
   - Quando `work_seq == active_work_seq`: continua `next_ordinal` (permitindo múltiplos chunks `push_words` para o mesmo `WorkSeq` sem reiniciar o ordinal).
   - Quando `work_seq < active_work_seq`: falha fechado com `NonMonotonicWorkSeq`.
   - Cada `MaxwellOp` emitido consome `next_ordinal` via `checked_add(1)` (`OrdinalOverflow` em `u32::MAX`).
   - **Retries:** `Puller` expõe `push_words_idempotent` / ou o chamador retém o `Vec<MaxwellOp>` já numerado (cada `MaxwellOp` já carrega `pos: WritePos`), de modo que re-executar/re-validar uma operação suspensa no `Back` após `MappingEpoch` mudar reutiliza **exatamente** o `op.pos` atribuído pelo `Front`, nunca renumerando.
4. **Validação de entradas GPFIFO (`decode_gpfifo_entry`):**
   - `Puller::validate_gpfifo_entry(raw: u64) -> Result<GpfifoEntry, MaxwellFrontError>` decodifica via `GpfifoEntry::decode(raw)`, exige `(addr.get() & 3) == 0` (`MisalignedGpfifoAddress`), valida `addr + word_count * 4` sem overflow `u64` (`InvalidAddressRange`), e conta `gpfifo_entries_processed`. A leitura dos bytes na RAM do guest permanece fora do `Puller` (quem lê é o integrador via `GmmuAddressSpace::translate_span` + `GuestMemoryAccess` conforme §7.1–§7.2, entregando `&[u32]` ao `Puller::push_words`).

---

## 5. Dono, Threads, Travas, Ciclo de Vida e Falha

- **Dono e thread:** propriedade exclusiva da **GPU Reference Thread (`exact`)** (`docs/architecture.md` §5.1–§5.2). Nenhuma outra thread lê ou muta `Puller`, `I2mState`, `MaxwellDmaState` ou tabelas de subcanal. Em eventual evolução pós-trace (`gpu_threading=split`, §5.3), passa integralmente para a thread `GpuFront`, enviando `MaxwellOp` por valor via anel SPSC ao `GpuBack`.
- **Ordem de travas:** zero mutexes, zero `RwLock`, zero atômicos.
- **Ciclo de vida e ordem de drop:** vive dentro do `GpuSubsystem` pertencente à `Session` (`docs/architecture.md` §3). Criado zerado em nova `Session` (zero globais mutáveis); descartado em `StoppingGpu` antes de `DrainingBackend`.
- **Comportamento de erro (fail-closed) e semântica pós-erro:**
  - Nenhum dado do guest dispara `panic!`, `unwrap()`, `expect()` ou índice não-checado.
  - Monotonia de `work_seq` é validada **antes** de mutar qualquer registrador ou avançar `active_work_seq`.
  - Todo erro durante o processamento de stream incrementa `PullerCounters::errors_rejected`, retorna `Err(MaxwellFrontError::...)` sem emitir `Vec<MaxwellOp>` parcial, e é tratado como **erro fatal para o submit/canal** (o `Puller` não clona buffers I2M de até 4 MiB por chamada para rollback transacional; em falha de stream, o canal não continua consumindo palavras subsequentes).
  - Em `finish_submit()`, estado pendente truncado é reportado explicitamente, nunca descartado em silêncio.

---

## 6. Não Muda

- **Fase 0 intacta:** `crates/viberden-gpu-core/src/{synthetic.rs, replay.rs, pipeline.rs}` e `crates/viberden-gpu-core/src/vrtrace/*` permanecem 100% inalterados nos lotes `1.5.1a`–`1.5.1c` (todos os testes sintéticos e replay `.vrtrace` seguem idênticos e verdes).
- **Outros módulos de `viberden-hw-spec`:** `crates/viberden-hw-spec/src/{lib.rs, platform.rs, hos_catalog.rs}` não mudam.
- **Fora da posse da Frente E (`docs/tasks/fase1.md` §1):** `Cargo.toml` raiz, `Cargo.lock`, `xtask/`, `docs/architecture.md`, `docs/status.md`, `viberden-types`, `viberden-memory-model`, `viberden-gpu-vk` (este último entra só na Rodada 2).

---

## 7. Testes Unitários, Mutação (`cargo-mutants`) e Aceitação

### 7.1 Testes unitários (`1.5.1a` — `viberden-hw-spec`)
1. `engine_class_round_trip_and_unknown_rejected`: todos os 5 IDs (`0x902D`, `0xA140`, `0xB0B5`, `0xB197`, `0xB1C0`) + valores vizinhos/inválidos (`0`, `0xB196`, `0xFFFF_FFFF`).
2. `gpfifo_entry_bitfields_and_boundaries`: extremidades de 40-bit `addr` (`0`, `0xFF_FFFF_FFFC`), `word_count` 21-bit (`0`, `0x1F_FFFF`), flags `allow_flush`/`is_push_buffer`/`sync` isoladas uma a uma (garantindo que cada bit vai para a posição exata), e `encode` rejeitando overflow `>= 1 << 40` / `>= 1 << 21`.
3. `method_header_all_modes_and_reserved_rejected`: `IncreasingOld..=IncreasingOnce` + `6`/`7` falhando com `ReservedSubmissionMode`; subcanal `0..=7`, método `0..=0x1FFF`, `arg_or_count` `0..=0x1FFF`.
4. `fence_action_launch_dma_and_remap_bitfields`: cada campo de `FenceAction`, `LaunchDma`, `DmaBlockSize` e `DmaRemapControl` isolado + enums reservados rejeitados.
5. `tic_tsc_canonical_decode_vectors`: vetores reais de TIC (`OneDBuffer` 32-bit width + overflow `u32::MAX`, `Pitch` com alinhamento 32 B, `BlockLinear` com `base_layer` de 11 bits cruzando palavras `w2`/`w4`, `srgb`, `is_sparse`, `msaa_mode`) e TSC (`mip_lod_bias` negativo/positivo 13-bit sign-extend `-4096..=+4095`, `wrap`, filtros inválidos `0`/`3` rejeitados, `border_color_bits` `Eq+Hash` determinístico).

### 7.2 Testes unitários e regressões (`1.5.1b` — `viberden-gpu-core::maxwell`)
1. **Invariância a fragmentação (`9fca3e8f`, `8dcbeb8d`):** mesma sequência mista (`SET_OBJECT` + `Increasing` + `NonIncreasing` + `IncreasingOnce` + `Inline` + upload I2M linear e block-linear + `DMA` copy/clear/query + `SYNCPOINT_ACTION`) entregue inteira, em chunks de `1, 2, 3, 5, 7` words e com corte no meio de `I2M::LOAD_INLINE_DATA` produz `Vec<MaxwellOp>` **bit-a-bit idêntico**, mesmos `WritePos` e mesmos `PullerCounters`.
2. **Ordinal fixo e monotonia (`docs/architecture.md` §7.3):** múltiplas operações no mesmo `WorkSeq` recebem `op_ordinal = 0, 1, 2, ...`; novo `WorkSeq` reinicia `op_ordinal = 0`; `WorkSeq` regressivo retorna `NonMonotonicWorkSeq`; overflow de `u32::MAX` retorna `OrdinalOverflow`.
3. **Clear DMA em bytes, não words (`5982c380`):**
   - `multi_line_enable = 0`: clear `remap_enable` com `CONST_A`, `component_size = 4`, `dst_component_count = 1`, `line_length_in = 16` declara `guest_memory_writes` de exatos **`64` bytes** (`16 * 4 * 1`) e `reads.is_empty()`.
   - `multi_line_enable = 1` linear: `line_length_in = 16`, `component_size = 4`, `dst_component_count = 1` (`line_bytes = 64`), `line_count = 3`, `pitch_out = 128` declara `guest_memory_writes` de `(3 - 1) * 128 + 64 = 320` bytes; `pitch_out < 64` ou `pitch_out < 0` falha fechado com `InvalidDmaConfig`.
4. **Query report e `SEMAPHORE_TRIGGER::WriteLong` de 16 B atravessando fronteira de 4 KiB (`577b4656`, `4d29c416`):**
   - `DmaSemaphoreType::ReleaseFourWord` em `gpu_va = 0x1FF8` emite `DmaQueryReport` com `byte_len = 16` e `guest_memory_writes = [0x1FF8..0x2008)`.
   - `SEMAPHORE_TRIGGER::WriteLong` (`0x0007`, op `0x2`) em `gpu_va = 0x1FF8` emite `SemaphoreAction::Release { byte_len: 16, .. }` com `guest_memory_writes = [0x1FF8..0x2008)` (vs `4` B em `SEMAPHORE_RELEASE` `0x001B`), e rejeita wrap em `u64::MAX - 8`.
   - `SEMAPHORE_TRIGGER` com `AcquireEqual` (`0x1`), `AcquireGequal` (`0x4`), `AcquireMask` (`0x8`) preserva o predicado exato em `SemaphoreAcquireOp`; valores reservados (`0x0`, `0x3`, `0xF`) falham fechado.
5. **Footprint block-linear, I2M multi-linha e pitch negativo:**
   - `block_linear_footprint_bytes` validado em casos de borda (1 GOB = 512 B, não-múltiplo de 64 B / 8 linhas, `block_height_log2` 0..=5, `block_depth_log2` 0..=5, rejeição de dimensão 0, `log2 > 5` e overflow `u64`).
   - I2M linear multi-linha (`line_length_in = 16`, `line_count = 3`, `dst_pitch = 64`) declara `expected_bytes = 48` e `guest_memory_writes = (3 - 1) * 64 + 16 = 144` bytes; `dst_pitch < line_length_in` falha fechado.
   - `MaxwellDmaState` rejeita `pitch_in < 0` e `pitch_out < 0` (e `OFFSET_*_HIGH` com bits `[8..32) != 0`).
6. **Falha fechada em entrada malformada:** subcanal não vinculado, `SET_OBJECT` com `engine_id` válido em bits `[16..21)` aceito e bits `[21..32) != 0` rejeitado, método ilegal `0x0001`, modo reservado `6`/`7`, GPFIFO desalinhado (`addr & 3 != 0`) ou com overflow `u64`, `finish_submit()` com comando ou upload I2M truncado, upload I2M acima de `max_i2m_upload_bytes`, `Send + Sync` assert em todos os tipos públicos.

### 7.3 Alvos de mutação (`cargo-mutants`)
- `1.5.1a`: `cargo mutants -p viberden-hw-spec --file crates/viberden-hw-spec/src/maxwell/*.rs` — meta: **0 mutantes sobreviventes** (cada máscara de bit, shift, `+ 1`, e rejeição de enum reservado coberta por vetor dedicado).
- `1.5.1b`: `cargo mutants -p viberden-gpu-core --file crates/viberden-gpu-core/src/maxwell/*.rs` — meta: **0 mutantes sobreviventes** nos caminhos de fragmentação, `WritePos`, limites e `guest_memory_writes`.
- Comando único verde + cross-check: `cargo xtask verify` (incluindo `cargo check --target x86_64-pc-windows-msvc`).

---

## 8. Pare Se / Escalar

1. **Dependência `viberden-hw-spec` em `crates/viberden-gpu-core/Cargo.toml` (pré-requisito entre `1.5.1a` e `1.5.1b`):** verificado em `crates/viberden-gpu-core/Cargo.toml:9-14` que `viberden-gpu-core` ainda **não** depende de `viberden-hw-spec`. Adicionar `viberden-hw-spec = { path = "../viberden-hw-spec" }` atualiza `Cargo.lock`, cuja posse exclusiva na `dev` é do Integrador F (`docs/tasks/fase1.md` §1). **Ação:** implementar e integrar `1.5.1a` primeiro; antes de codar `1.5.1b`, escalar ao Integrador F para liberar o wiring de `viberden-hw-spec` em `crates/viberden-gpu-core/Cargo.toml` + `Cargo.lock` (nunca duplicar constantes Maxwell dentro de `viberden-gpu-core`).
2. **Extensão de `GpuOp` / `GpuOpKind` em `pipeline.rs` (adiada para `1.5.1d`):** `crates/viberden-gpu-core/src/pipeline.rs:75-83` tem `GpuOp { work_seq, .. }` sem `op_ordinal` (embora `viberden_memory_model::WritePos` já exista em `crates/viberden-memory-model/src/page_ledger.rs:153-158`) e `GpuOpKind` só possui as duas variantes sintéticas da Fase 0 (`ClearColor`, `DrawQuad`). Em `1.5.1b`–`1.5.1c` o `Puller` emite `MaxwellOp` com `WritePos` sem tocar `pipeline.rs`. **Pare e abra desenho delta antes de `1.5.1d`** para decidir se `GpuOp` ganha `op_ordinal: u32` (ou `pos: WritePos`) e novas variantes Maxwell em `GpuOpKind` preservando `synthetic.rs`.
3. **Divergência entre fonte primária (`Vibeden`) e segunda fonte independente (`rnndb`/`open-gpu-doc`/`deko3d`):** se qualquer bitfield de TIC/TSC, `LaunchDma` ou `RemapConst` divergir entre as fontes, **pare**, documente ambas as citações (arquivo:linha) e escale antes de codar.
4. **Estouro de orçamento de LOC:** se `1.5.1a` ou `1.5.1b` passar de ~400 LOC de produção, fatiar `1.5.1a` em `(fifo+engines)` e `(descriptors)`, ou `1.5.1b` em `(puller)` e `(dma+i2m)`.
