# Lote 0.6b (fatiado em `0.6b1` + `0.6b2` + `0.6b3`) — Pipeline `Front -> Back -> Recorder`, trace sintético e `TraceReplaySession`

**Classe:** Contrato (`docs/roles/orchestrator.md` §1) — adiciona contratos `pub` na Camada 1
(`viberden-gpu-core`, `#![forbid(unsafe_code)]`) para os 3 estágios por valor (§8.1, §8.4, §8.6.2,
§8.6.3), classificador de realimentação de render pass, decodificador `Front` invariante a
fragmentação, gerador de trace sintético clear + quad e motor puro de replay/re-gravação
(`--record-from K`) integrado a `viberden-memory-model::AddressSpace`.

Em resposta ao `[B4]` da revisão de desenho, o escopo fica fatiado **antes de codar** em três
sub-lotes independentes, verdes, mutados e revisados separadamente na `dev`:
- **`0.6b1`** (`≤ ~480` LOC só-código): `pipeline.rs` — tipos por valor `GpuOp`, `RenderPacket`
  (incluindo criação de recursos por handle e invariante `UploadBuffer` fora de render pass),
  `LateOperand`, `TemporalUpscaleInputs` (`Box`, com `TemporalCameraParams` opcional), `QuadVertex`,
  `PresentPacket` (com `PresentTransform`), `PresentLifecycleTracker`, `PassTracker` e `PipelineError`.
- **`0.6b2`** (`≤ ~420` LOC só-código): `synthetic.rs` (sem dep `viberden-memory-model`) — protocolo
  sintético de palavras, encoders, `FrontDecoder` (invariante a fragmentação, restauração/exportação
  de `EngineState`) e `build_synthetic_clear_quad_trace`.
- **`0.6b3`** (`≤ ~750` LOC só-código, 3 módulos limpos sem code-golf): `replay/{mod.rs,ram.rs,record_from.rs}`
  (+ dep pura `viberden-memory-model`) — `ReplayLimits`, RAM lógica esparsa limitada, `TraceReplaySession`
  (decoders por canal/subcanal, `GmmuAddressSpace::with_config` + `MappingEpochClock` compartilhado,
  tradução de handles, `translate_span` em VB + render target + `PresentLayer`, cache/reuso de
  handles, emissão com `UploadBuffer` fora de render pass e `--record-from K`).

---

## 1. Superfície declarada (por sub-lote)

### Sub-lote `0.6b1` (`≤ ~480` LOC só-código de produção)
Arquivos:
- `docs/tasks/lote-0.6b.md` (este desenho; `git rm` ao encerrar `0.6b3`)
- `crates/viberden-gpu-core/src/lib.rs` (expõe `pub mod pipeline;` e re-exports)
- `crates/viberden-gpu-core/src/pipeline.rs`

Itens `pub` do `0.6b1`:
- Constantes: `QUAD_VERTEX_STRIDE_BYTES: u32` (`24`), `MAX_TARGET_DIMENSION: u32` (`4096`)
- Tipos: `GpuVAddrRange`, `GpuOpKind`, `GpuOp`, `QuadVertex`, `BufferUsage`, `PipelineKind`,
  `LateOperand`, `DepthConvention`, `ColorSpace`, `TemporalCameraParams`, `TemporalUpscaleInputs`,
  `PresentPacket`, `PresentPhase`, `PresentLifecycleTracker`, `RenderPacket`, `AttachmentKind`,
  `AttachmentUse`, `PassEndReason`, `PassEndCounters`, `PassHazardDecision`, `PassTracker`,
  `PipelineError`

### Sub-lote `0.6b2` (`≤ ~420` LOC só-código de produção)
Arquivos:
- `crates/viberden-gpu-core/src/lib.rs` (expõe `pub mod synthetic;` e re-exports)
- `crates/viberden-gpu-core/src/synthetic.rs`

Itens `pub` adicionais do `0.6b2`:
- Constantes: `SYNTHETIC_ENGINE_CLASS: u32` (`0x594E_0001`), `SYNTHETIC_OP_SET_TARGET: u16` (`0x0001`),
  `SYNTHETIC_OP_CLEAR_COLOR: u16` (`0x0002`), `SYNTHETIC_OP_DRAW_QUAD: u16` (`0x0003`),
  `MAX_SYNTHETIC_QUAD_VERTICES: u32` (`64`), `REG_TARGET_GPU_VA_LO: u16` (`0`),
  `REG_TARGET_GPU_VA_HI: u16` (`1`), `REG_TARGET_WIDTH: u16` (`2`), `REG_TARGET_HEIGHT: u16` (`3`)
- Tipos e funções: `BoundTarget`, `FrontDecoder`, `encode_set_target_words`,
  `encode_clear_color_words`, `encode_draw_quad_words`, `encode_quad_vertices_le`,
  `build_synthetic_clear_quad_trace`

### Sub-lote `0.6b3` (`≤ ~750` LOC só-código de produção, 3 módulos limpos)
Arquivos:
- `Cargo.lock` + `crates/viberden-gpu-core/Cargo.toml` (adiciona dep interna pura
  `viberden-memory-model = { path = "../viberden-memory-model" }`)
- `crates/viberden-gpu-core/src/lib.rs` (expõe `pub mod replay;` e re-exports)
- `crates/viberden-gpu-core/src/replay/ram.rs` (`ReplayLimits`, `GuestSparseRam`)
- `crates/viberden-gpu-core/src/replay/mod.rs` (`ReplayFramePackets`, `ReplayOutcome`, `TraceReplaySession`)
- `crates/viberden-gpu-core/src/replay/record_from.rs` (`RecordFromConfig`, re-gravação `--record-from K`)

Itens `pub` adicionais do `0.6b3`:
- `replay::{ReplayLimits, ReplayFramePackets, ReplayOutcome, RecordFromConfig, TraceReplaySession}`

---

## 2. Problema verificado

Com `.vrtrace` v1 fechado no `0.6a`, faltam na Camada 1 os contratos de fronteira por valor entre
`Front`, `Back` e `Recorder` (§8.1) e o orquestrador puro de replay/re-gravação que alimentará
`viberden-gpu-vk` (`0.6c`–`0.6d`) e `viberden-cli replay --record --record-from K` (`0.6e`).

---

## 3. Mecanismo e contratos

### 3.1 `pipeline.rs` (`0.6b1`)
1. **`GpuVAddrRange` e `GpuOp` (saída por valor do `Front`, §8.1):**
   - `GpuVAddrRange` com **campos privados** (`gpu_va: GpuVAddr`, `len: ByteLen`), construtor falível
     `GpuVAddrRange::new(gpu_va, len) -> Result<Self, PipelineError>` exigindo `!len.is_zero()` e
     `gpu_va.checked_add(len).is_some()`, e getters `gpu_va()`, `len()`, `end_exclusive()` (`[D3]`).
   - `GpuOpKind`:
     - `ClearColor { target: GpuVAddr, width: u32, height: u32, color_rgba: [f32; 4] }`
     - `DrawQuad { target: GpuVAddr, width: u32, height: u32, vertex_gpu_va: GpuVAddr, vertex_count: u32 }`
   - `GpuOp { work_seq: WorkSeq, channel: ChannelHandle, reads: Vec<GpuVAddrRange>, bound_attachments: Vec<GpuVAddrRange>, actually_written_attachments: Vec<GpuVAddrRange>, guest_memory_writes: Vec<GpuVAddrRange>, kind: GpuOpKind }`.
2. **Realimentação de render pass nos dois sentidos (`PassTracker`, §8.1 — fecha `[B2]`):**
   - `AttachmentKind`: `Color | Depth`.
   - `AttachmentUse { image: ImageHandle, kind: AttachmentKind }`.
   - `PassEndReason`: `SampleAfterWriteColor | SampleAfterWriteDepth | WriteAfterSample | ClearAfterDraw | TargetChanged | RepeatedClear`.
   - Estado por pass aberto: `pass_open: bool`, `active_attachments: BTreeSet<ImageHandle>`,
     `written_color: BTreeSet<ImageHandle>`, `written_depth: BTreeSet<ImageHandle>`,
     `sampled: BTreeSet<ImageHandle>`, `draws_in_pass: u32`, e contadores monotônicos
     `PassEndCounters { sample_after_write_color, sample_after_write_depth, write_after_sample, clear_after_draw, target_changed, repeated_clear, self_feedback_preserved, load_only_preserved }`.
   - `evaluate_clear(&mut self, cleared: &[AttachmentUse]) -> PassHazardDecision`:
     - Se `pass_open`:
       - se `draws_in_pass > 0` → `end_pass = true` (`PassEndReason::ClearAfterDraw`, incrementa `clear_after_draw`);
       - senão (pass já aberto sem draws, i.e., clear repetido ou em outro alvo) → `end_pass = true` (`PassEndReason::RepeatedClear`, incrementa `repeated_clear`);
       - limpa estado do pass antes de registrar o novo clear.
     - Marca `pass_open = true`, registra todos os `cleared` em `active_attachments` e em
       `written_color`/`written_depth` conforme `kind` (assim `Clear(A) -> Draw(sample A)` enxerga
       o risco RAW).
   - `evaluate_draw(&mut self, bound: &[AttachmentUse], sampled: &[AttachmentUse], actually_written: &[AttachmentUse]) -> PassHazardDecision`:
     - **Primeiro checa conflito contra o estado PRÉVIO do pass** (se `pass_open`):
       1. Se o conjunto de `bound` não é subconjunto de `active_attachments` (troca de alvo sem clear) → `end_pass = true` (`PassEndReason::TargetChanged`, incrementa `target_changed`).
       2. Senão, para **todo** `s` em `sampled` (inclusive se este draw também escrever `s.image` — auto-realimentação nunca mascara conflito inter-draw!):
          - se `written_color.contains(&s.image)` → `end_pass = true` (`SampleAfterWriteColor`);
          - se `written_depth.contains(&s.image)` → `end_pass = true` (`SampleAfterWriteDepth`).
       3. Senão, para **todo** `w` em `actually_written`:
          - se `sampled.contains(&w.image)` (amostrado por draw anterior no mesmo pass) → `end_pass = true` (`WriteAfterSample`).
     - Se `end_pass == true`: limpa `active_attachments`, `written_color`, `written_depth`, `sampled`, `draws_in_pass`.
     - Se `end_pass == false` (pass preservado):
       - incrementa `self_feedback_preserved` no máximo 1× por draw se existir `img` presente simultaneamente em `sampled` e `actually_written` deste draw;
       - incrementa `load_only_preserved` no máximo 1× por draw se existir `s` em `sampled` que pertença a `bound` (attachment ligado), não seja escrito neste draw e não estivesse em `written_color`/`written_depth`.
     - Marca `pass_open = true`, adiciona `bound` e `actually_written` a `active_attachments`, adiciona `actually_written` a `written_color`/`written_depth`, adiciona `sampled` a `self.sampled`, e incrementa `draws_in_pass`.
   - `end_pass_explicit(&mut self)`: zera `pass_open`, conjuntos e `draws_in_pass` (mantém `counters`).
3. **`RenderPacket` (saída por valor do `Back` → `Recorder`, §8.1, §8.6.2, §8.6.3 — fecha `[B1]`):**
   - Carrega **exclusivamente** `Handle<Domain>` + valores copiados (zero ponteiros para caches ou RAM).
   - **Criação explícita de recursos por handle** (permite lookup O(1) puro em `viberden-gpu-vk` sem adivinhar tamanho/formato/uso):
     - `BufferUsage`: `Vertex | Indirect | Uniform`
     - `PipelineKind`: `SyntheticColoredQuad`
     - `RenderPacket::CreateBuffer { handle: BufferHandle, size_bytes: u64, usage: BufferUsage }`
     - `RenderPacket::CreateImage { handle: ImageHandle, width: u32, height: u32, format: PixelFormat }`
     - `RenderPacket::CreatePipeline { handle: PipelineHandle, kind: PipelineKind }`
   - **Invariante de ordenação (VUID Vulkan):** `UploadBuffer`, `CreateBuffer`, `CreateImage` e
     `CreatePipeline` **nunca** podem ser emitidos entre `BeginRenderPass` e `EndRenderPass`. Todo
     `BeginRenderPass` é pareado com `EndRenderPass` antes de `Present` ou de qualquer upload/criação
     tardia (caso ocorra upload entre draws, o pass é fechado com `EndRenderPass`, o upload roda fora
     do pass, e o pass é reaberto com `clear_color: None`).
   - `QuadVertex { pos_ndc: [f32; 2], color_rgba: [f32; 4] }` (`24` B LE).
   - `LateOperand { buffer: BufferHandle, offset_bytes: u64, stride_bytes: u32 }`.
   - `TemporalCameraParams { fov_y_radians: f32, near_plane: f32, far_plane: f32 }` (`[D1]`, reservado dentro do `Box` de `TemporalUpscaleInputs` sem inflar `RenderPacket`).
   - `TemporalUpscaleInputs` (encaixotado em `Box`): `color`, `depth`, `motion_vectors`, `output: ImageHandle`, `reactive_mask: Option<ImageHandle>`, `exposure: Option<ImageHandle>`, `render_width/height`, `upscale_width/height`, `jitter: [f32; 2]`, `motion_vector_scale: [f32; 2]`, `depth_convention: DepthConvention`, `color_space: ColorSpace`, `reset: bool`, `frame_time_ms: f32`, `camera: Option<TemporalCameraParams>`.
   - `PresentPacket` (encaixotado em `Box`): `frame_id: FrameId`, `target: ImageHandle`, `has_temporal_inputs: bool`, `reset: bool`, `guest_rect: SurfaceRect`, `transform: PresentTransform` (`[D2]`), `swapchain_width: u32`, `swapchain_height: u32`, `swapchain_format: PixelFormat`, `free_present_slots: u32`.
   - Variantes restantes de `RenderPacket` (todas compactas, `≤ 56` B, respeitando `clippy::large_enum_variant`):
     - `UploadBuffer { buffer: BufferHandle, offset_bytes: u64, data: Box<[u8]> }`
     - `BeginRenderPass { target: ImageHandle, width: u32, height: u32, clear_color: Option<[f32; 4]> }`
     - `DrawQuad { pipeline: PipelineHandle, vertex_buffer: BufferHandle, vertex_offset_bytes: u64, vertex_count: u32, late_indirect: Option<LateOperand> }`
     - `EndRenderPass`
     - `TemporalUpscale(Box<TemporalUpscaleInputs>)`
     - `Present(Box<PresentPacket>)`
4. **`PresentLifecycleTracker` (§8.6.3 — fecha `[D4]`):**
   - Estados observáveis (`PresentPhase`): `Idle`, `BeginFrame`, `EndFrame`, `BeforePresent`, `AfterPresent`.
   - `begin_frame(frame_id)`: exige `Idle`, `frame_id >= 1`, `frame_id > last_completed_or_aborted_frame_id`; grava `active_frame = Some(frame_id)`, transita para `BeginFrame`.
   - `end_frame(frame_id)`, `before_present(frame_id)`, `after_present(frame_id)`: exigem estado anterior exato e `active_frame == Some(frame_id)`.
   - `close_present(frame_id)`: exige `AfterPresent` e `active_frame == Some(frame_id)`; retorna a `Idle`, limpa `active_frame`, incrementa `completed_frames`.
   - `abort_to_close(&mut self) -> Option<FrameId>`: se `Idle`, retorna `None` (no-op explícito); se em qualquer fase ativa (`BeginFrame..=AfterPresent`), fecha o token voltando a `Idle`, limpa `active_frame`, incrementa `aborted_frames` e devolve `Some(frame_id)` para que o backend feche o token sem vazar estado.

### 3.2 `synthetic.rs` (`0.6b2`)
1. **Protocolo sintético e `FrontDecoder` (invariância de fragmentação, §8.1 — fecha `[B3.1]` e `[D6]`):**
   - Cabeçalho de 1 `u32`: `(opcode: u16 << 16) | (payload_words: u16)`.
   - `BoundTarget { gpu_va: GpuVAddr, width: u32, height: u32 }` com `byte_len()` validado.
   - Opcodes fechados:
     - `SYNTHETIC_OP_SET_TARGET = 0x0001` (`payload_words = 4`: `gpu_va_lo`, `gpu_va_hi`, `width`, `height`): exige `1..=MAX_TARGET_DIMENSION` (`4096`) em `width`/`height`, e `gpu_va + width * height * 4` sem overflow `u64`; atualiza `BoundTarget`.
     - `SYNTHETIC_OP_CLEAR_COLOR = 0x0002` (`payload_words = 4`: 4 × `f32::to_bits()`, todos `is_finite()`): exige alvo vinculado; emite `GpuOpKind::ClearColor` com `bound_attachments = [target]`, `actually_written_attachments = [target]`, `guest_memory_writes = [target]`.
     - `SYNTHETIC_OP_DRAW_QUAD = 0x0003` (`payload_words = 3`: `vb_gpu_va_lo`, `vb_gpu_va_hi`, `vertex_count`): exige alvo vinculado, `3 <= vertex_count <= MAX_SYNTHETIC_QUAD_VERTICES` (`64`) **e `vertex_count.is_multiple_of(3)`** (`TRIANGLE_LIST`, `[D6]`), `vb_gpu_va + vertex_count * 24` sem overflow; emite `GpuOpKind::DrawQuad` com `reads = [vb_range]`, `bound_attachments = [target]`, `actually_written_attachments = [target]`, `guest_memory_writes = [target]`.
   - `FrontDecoder`:
     - `from_engine_state(state: &EngineState) -> Result<Self, PipelineError>`: exige `state.engine_class == SYNTHETIC_ENGINE_CLASS`, `state.qmd_addr.is_none()`, `state.macro_ram.is_empty()`, `state.macro_positions.is_empty()`; rejeita registrador desconhecido (`offset` fora de `0..=3`) e conjunto parcial (ou nenhum dos 4 registradores `REG_TARGET_*`, ou todos os 4 passando pela mesma validação de `SetTarget`).
     - `export_regs(&self) -> Vec<RegWrite>`: exporta os 4 registradores `REG_TARGET_*` se houver alvo vinculado, ou vazio se não houver.
     - `push_words(&mut self, channel, work_seq, words: &[u32]) -> Result<Vec<GpuOp>, PipelineError>` com buffer parcial limitado (`<= 8` palavras) e `finish_submit(&self) -> Result<(), PipelineError>` rejeitando comando truncado.
     - **Invariância de fragmentação:** `chunks(1)` == `chunks(2)` == rajada inteira.
2. **`build_synthetic_clear_quad_trace(frame_count: u32, width: u32, height: u32) -> Result<VrTraceDocument, VrTraceError>`:**
   - Exige `frame_count >= 1`, `1..=MAX_TARGET_DIMENSION` em `width`/`height`.
   - Snapshot: `AddressSpaceCreate(Gmmu, 40)`, `GmmuMap` do vertex buffer (`paddr 0x1000 -> gpu_va 0x10_0000`, 4 KiB) e color target (`paddr 0x1_0000 -> gpu_va 0x20_0000`, alinhado a 4 KiB cobrindo `width * height * 4`), `ChannelCreate`, `EngineState` (subcanal 0, `SYNTHETIC_ENGINE_CLASS`), `SyncpointSnapshot` (id 0 = 0), `push_snapshot_memory` com 6 vértices (2 triângulos) do quadro 1, `SnapshotEnd`.
   - Stream:
     - Quadro 1: `GpuSubmit(WorkSeq(1))` com `[SetTarget, ClearColor(C1), DrawQuad(vb, 6)]`, `Present(FrameId(1))` (`GpuVirtual`, `Linear`, `Rgba8Unorm`, `Identity`, crop total).
     - Quadro `f >= 2`: `CpuWrite(vb_paddr, updated_vertices(f), WorkSeq(f))` + `GpuSubmit(WorkSeq(f))` com **`[ClearColor(Cf), DrawQuad(vb, 6)]`** (sem repetir `SetTarget`, exercitando persistência de `EngineState` no `--record-from K`) + `Present(FrameId(f))`.
     - `End`.

### 3.3 `replay.rs` (`0.6b3` — fecha `[B1]`, `[B3]`, `[D5]`, `[D7]`)
1. **`ReplayLimits` (anti-OOM fail-closed, todos `> 0`):**
   - `max_guest_ram_bytes: usize` (default `16 * 1024 * 1024`)
   - `max_address_spaces: u32` (default `64`), `max_channels: u32` (default `64`)
   - `max_buffers: u32` (default `4_096`), `max_images: u32` (default `1_024`), `max_pipelines: u32` (default `256`)
   - `max_packets_per_frame: usize` (default `65_536`)
2. **RAM lógica esparsa limitada (`GuestSparseRam`, privada em `replay.rs`):**
   - Armazena páginas de 4 KiB (`BTreeMap<u64, Box<[u8; 4096]>>` indexada por `page_base`), impondo `pages.len() * 4096 <= limits.max_guest_ram_bytes` **antes** de inserir qualquer página nova e rejeitando a última página `0xFFFF_FFFF_FFFF_F000` (onde `paddr + 4096` daria overflow em `push_snapshot_memory` / `ByteLen`).
   - Populada no `Snapshot` pelos `MemoryRangeRef` (lendo os `MemoryBlob` correspondentes) e atualizada na `Stream` por `CpuWrite`.
   - Leitura de um span traduzido (`&[SpanSegment]` de `AddressSpace::translate_span`): remonta bytes contíguos a partir dos segmentos `Mapped` (páginas ausentes leem zero) e rejeita qualquer segmento `Unmapped`.
3. **Tradução de handles, `AddressSpace` e decodificadores por canal:**
   - Um único `MappingEpochClock` compartilhado na sessão (`[D7]`).
   - Cada `AddressSpaceCreate(Gmmu)` cria `GmmuAddressSpace::with_config(local_handle, clock.clone(), address_bits, DEFAULT_MAX_MAPPINGS)` (`[D7]`) e registra `trace_handle -> local_handle` (rejeitando `AddressSpaceKind::Smmu` com `PipelineError::UnsupportedRecord` na Fase 0).
   - Cada `ChannelCreate` aloca `local_channel` e mapeia `trace_channel -> (local_channel, local_gmmu)`.
   - `EngineState` cria um `FrontDecoder` por `(local_channel, subchannel)` (na Fase 0 exige `subchannel == 0`, rejeitando outros subcanais ou `EngineState` incompatível).
   - Cache de recursos do `Back` por chave (`SlotMap` com `limits`):
     - `ImageHandle` reutilizado por chave `(local_gmmu, target_gpu_va, width, height, PixelFormat::Rgba8Unorm)` — emite `RenderPacket::CreateImage` apenas na criação;
     - `BufferHandle` reutilizado por chave `(local_gmmu, vb_gpu_va, aligned_cap_bytes)` — emite `RenderPacket::CreateBuffer` apenas na criação (ou troca de tamanho);
     - `PipelineHandle` único para `PipelineKind::SyntheticColoredQuad` — emite `RenderPacket::CreatePipeline` uma vez.
4. **Processamento exaustivo fail-closed da `Stream` e invariante `UploadBuffer` fora de pass (`[B1]`, `[B3]`):**
   - `match` exaustivo sobre as 17 variantes de `VrTraceRecord`:
     - `CpuWrite`: aplica em `GuestSparseRam`.
     - `GmmuMap` / `GmmuUnmap`: aplica em `GmmuAddressSpace::map` / `unmap`.
     - `GpuSubmit`: exige `gpfifo_entries.is_empty()` (erro `UnsupportedRecord` se não vazio); decodifica `inline_words` no `FrontDecoder` do canal + `finish_submit()`.
       - Valida **todo** `target_gpu_va..+width*height*4` e `vertex_gpu_va..+vertex_count*24` via `AddressSpace::translate_span` (rejeitando `Unmapped` ou fora de `1 << address_bits`).
       - **Invariante `UploadBuffer` fora de render pass:** mantém `pending_clear: Option<(ImageHandle, u32, u32, [f32; 4])>` e `pass_open_target: Option<(ImageHandle, u32, u32)>`:
         - Ao receber `ClearColor`: consulta `PassTracker::evaluate_clear`; se `end_pass` e pass estava aberto, emite `EndRenderPass`; guarda `pending_clear = Some(...)` (adiando `BeginRenderPass` até o primeiro draw ou até `Present` se frame for clear-only!).
         - Ao receber `DrawQuad`: consulta `PassTracker::evaluate_draw`; se `end_pass` e pass estava aberto, emite `EndRenderPass`; como `DrawQuad` precisa subir vértices (`UploadBuffer`), se o pass já estiver aberto de um draw anterior, emite `EndRenderPass` (e seta `pass_open_target = None`), emite `CreateBuffer`/`CreateImage`/`CreatePipeline` se novos + `UploadBuffer`, e então abre/reabre `BeginRenderPass { clear_color: pending_clear.take() }` seguido de `DrawQuad`!
         - Ao receber `Present`: se `pending_clear` ainda existir (frame clear-only!), emite `CreateImage` se novo + `BeginRenderPass { clear_color: Some(c) }` + `EndRenderPass`; se pass estiver aberto, emite `EndRenderPass` + `PassTracker::end_pass_explicit()`.
     - `Present`: exige `layers.len() == 1`, `SurfaceBacking::GpuVirtual`, `SurfaceMemoryLayout::Linear`, `PixelFormat::Rgba8Unorm`, `transform == Identity`, e `target_gpu_va..+stride*height` mapeado em `AddressSpace::translate_span` (qualquer outro caso retorna `PipelineError::UnsupportedPresentLayer` — zero descarte silencioso!). Valida `PresentLifecycleTracker` (`begin_frame -> end_frame -> before_present -> after_present -> close_present`) e emite `RenderPacket::Present`.
     - `SmmuMap`, `SmmuUnmap`, `SemaphoreRegionChange`, `ChannelResume` (e `AddressSpaceCreate(Smmu)`): retornam `Err(PipelineError::UnsupportedRecord(...))` na Fase 0 (fail-closed explícito, zero omissão silenciosa!).
     - `End`: encerra a stream.
5. **Re-gravação `--record-from K` (`RecordFromConfig { from_frame: NonZeroU64, producer_build: String }` — fecha `[B3.4]`):**
   - `from_frame` é índice ordinal **1-based** de `Present` (não o valor bruto de `FrameId` do trace).
   - **Fronteira de captura:** se `from_frame == 1`, captura o snapshot fresco logo após o `SnapshotEnd` de `A` (antes do 1º registro de stream); se `from_frame == K > 1`, aguarda o `Present` ordinal `K - 1` e só abre o `VrTraceWriter` + snapshot fresco ao observar o primeiro registro do quadro `K` (ou ao fim, garantindo que se `K > frames_replayed`, retorna erro explícito `RecordFromOutOfRange` sem nunca emitir trace vazio!).
   - **Snapshot fresco:** usa os **handles locais traduzidos** de forma uniforme tanto no snapshot quanto na stream regravada (incluindo `PresentLayer::backing::GpuVirtual.address_space`); exporta mapeamentos vivos de cada `GmmuAddressSpace` via `translate_span(GpuVAddr::ZERO, ByteLen::new(space.address_limit()))` (`[D5]`, sem alterar `viberden-memory-model`); exporta `EngineState` com `FrontDecoder::export_regs()` de cada canal; exporta `SyncpointSnapshot` atual; grava toda página presente em `GuestSparseRam` via `push_snapshot_memory` (omissão de zeros + deduplicação `XXH3-128`).
   - **Renumeração densa de `WorkSeq` e `FrameId`:** mapeia cada `WorkSeq` original distinto para uma sequência densa `1, 2, 3, ...` preservando igualdade (vários `CpuWrite`s e `GpuSubmit` que compartilhavam o mesmo `WorkSeq` mantêm o mesmo `WorkSeq` renumerado, e submits distintos permanecem estritamente crescentes `>= 1`!); `FrameId` renumerado densamente `1, 2, ...` a partir do quadro `K`.
   - **Pré-condição explícita (Camada 1 pura):** o replay puro de `0.6b3` regrava RAM do guest e escritas de CPU; não executa readback de render targets escritos pela GPU em quadros `< K` (o que exige o backend Vulkan em `0.6d`/`0.6e` caso um trace futuro leia render targets de quadros anteriores via CPU).

---

## 4. Dono, thread e tempo de vida

- Camada 1 100% pura (`#![forbid(unsafe_code)]`), sem I/O, sem Vulkan, sem globais mutáveis.
- Todo estado pertence por valor ao chamador (GPU Reference Thread em `exact` ou `viberden-cli` em replay).

---

## 5. O que NÃO muda

- Não altera `vrtrace/*` já aprovado no `0.6a` nem `viberden-memory-model`.
- Não cria `viberden-gpu-vk` (`0.6c`/`0.6d`) nem `viberden-cli`/`xtask` (`0.6e`).
- Não commita nenhum arquivo `.vrtrace` no git.

---

## 6. Testes, mutação e critério de parada

- Em **cada** sub-lote (`0.6b1`, `0.6b2`, `0.6b3` separadamente):
  - `cargo xtask check` verde (isolamento nos 3 grafos `host`, `x86_64-pc-windows-msvc`, `aarch64-linux-android`, `-F unsafe_code`).
  - `cargo xtask check --mutants --mutants-base <base>` com `caught > 0`, `missed == 0`, `timeout == 0`.
- Testes obrigatórios:
  - `0.6b1`: `PassTracker` cobrindo `Draw1(write A) -> Draw2(sample A + write A)`, `Draw1(sample A) -> Draw2(sample A + write A)`, `Clear(A) -> Draw(sample A)`, `Clear(A) -> Clear(A)`, `Draw(A) -> Draw(B)`, `sampled = [unwritten_bound, written]` com `load_only_preserved == 0` quando `end_pass == true`, load-only preservado, auto-realimentação sem conflito prévio preservada, clear-after-draw; `PresentLifecycleTracker` (ordem estrita + `abort_to_close` em `Idle` e em fases ativas + rejeição de `frame_id` trocado); `GpuVAddrRange` construtor/overflow; `RenderPacket` compacto (`size_of <= 64` B).
  - `0.6b2`: invariância de fragmentação de `FrontDecoder` (`chunks(1)` == `chunks(2)` == rajada), rejeição de opcodes/floats NaN/Inf/truncamento/alvo ausente/`vertex_count % 3 != 0`/dimensão `> 4096`/`EngineState` incompatível ou parcial; `build_synthetic_clear_quad_trace` passando por `encode_trace`/`decode_trace` em `Lz4Chunks`.
  - `0.6b3`: validação estrutural da sequência de pacotes (`UploadBuffer`/`Create*` NUNCA entre `BeginRenderPass` e `EndRenderPass`) para `[ClearColor, DrawQuad]`, `[ClearColor, DrawQuad(vb1), DrawQuad(vb2)]` e frame clear-only `[ClearColor] -> Present`; tradução descontínua multi-segmento em `AddressSpace::translate_span` + rejeição de alvo/VB desmapeado; multi-canal sem vazamento de estado; rejeição fail-closed de registros/`PresentLayer` não suportados e teto `max_guest_ram_bytes`; **round-trip puro `--record-from 2`** (reexecutar `A` gravando `B` a partir do quadro ordinal 2, encodar/decodar `B` em `Lz4Chunks`, reexecutar `B` e provar sequência equivalente de draws/clears/uploads com os mesmos bytes de vértices e cores) e erro explícito em `from_frame > frames_replayed`.
- **Pare se:** `viberden-gpu-core` puxar dependência proibida, ou qualquer sub-lote exceder o teto declarado na §1 (`0.6b1`: ~480, `0.6b2`: ~420, `0.6b3`: ~750 LOC só-código).
