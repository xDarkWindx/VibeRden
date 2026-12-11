# Lote 0.6d (fatiado em `0.6d1a` + `0.6d1b` + `0.6d2a` + `0.6d2b` + `0.6d3a` + `0.6d3b`) — Ilha `unsafe` Vulkan 1.3 headless em `viberden-gpu-vk`

**Classe:** Contrato (`docs/roles/orchestrator.md` §1) — introduz a primeira ilha `unsafe` da
Camada 2 (`ash = "0.38.0"`, resolvido para `0.38.0+1.3.281` em `Cargo.lock`, `loaded`, zero script
C/C++) dentro de `viberden-gpu-vk` para executar `RenderPacket`s de clear + quad em Vulkan 1.3 real
sobre `VK_EXT_headless_surface` + `VK_KHR_swapchain` com `VK_LAYER_KHRONOS_validation`, timeline
semaphore 1:1 com `GpuFenceSeq` e readback RGBA com hash `Xxh3Hash128`. Nenhum tipo `ash::vk::*`
vaza na API pública do crate.

Fatiado em seis sub-lotes independentes, verdes, mutados e revisados na `dev`, cada um
respeitando o teto `≤ ~400` linhas de produção (fora testes e arrays SPIR-V gerados por `spirv-as`,
conforme `docs/roles/orchestrator.md` §3):
- **`0.6d1a`** (`≤ ~320` LOC produção, fora testes e arrays SPIR-V): `shaders.rs`
  (`#![forbid(unsafe_code)]`, SPIR-V pré-montado para `QuadVertex`, validado por `spirv-val`) +
  `context_probe.rs` (`VkHeadlessConfig`, `ValidationReport`, `ValidationSinkInner`,
  `debug_utils_callback`, `debug_messenger_info`, checagem de versão/layers/extensões,
  `physical_device_rank`, `build_device_facts` e `select_physical_device`).
- **`0.6d1b`** (`≤ ~380` LOC produção, fora testes): `context.rs` (`VkContextHandles`, `InitGuard`,
  inicialização Vulkan 1.3 + `VK_EXT_headless_surface` + `VK_LAYER_KHRONOS_validation`,
  `VkHeadlessContext` com `finish(self) -> Result<ValidationReport, VkBackendError>`, `Drop`
  idempotente, `fmt::Debug` manual, e acessor único `pub(crate) fn handles(&self)`).
- **`0.6d2a`** (`≤ ~380` LOC produção, fora testes): `resources.rs` (módulo `pub(crate)` com
  `find_memory_type`, alocação/mapeamento/teardown de `VkBufferEntry`, `VkImageEntry` +
  `VkImageView` e criação do `VkPipelineLayout`/`VkPipeline` Vulkan 1.3 `dynamicRendering` +
  `extended_dynamic_state`, validado no llvmpipe com `finish().is_ok()`).
- **`0.6d2b`** (`≤ ~320` LOC produção, fora testes): `swapchain.rs` (módulo `pub(crate)` com
  `SwapchainSurfaceParams`, `select_swapchain_surface_params`, `HeadlessSwapchain` e
  `ensure_swapchain` com consulta completa de superfície, `SwapchainHookState` atômico,
  `acquire_fence`, 1 `render_finished` por imagem e teardown seguro de `old_swapchain`, validado no
  llvmpipe com `finish().is_ok()`).
- **`0.6d3a`** (`≤ ~360` LOC produção, fora testes): `cmd_ops.rs` (módulo `pub(crate)` com
  validadores puros de multiplicidade de `Present`, bounds de `Present`/upload/draw VB, tabela pura
  de barreiras de layout, e primitivas Vulkan 1.3 de gravação/cópia/blit/readback/espera timeline,
  validado no llvmpipe com `finish().is_ok()`).
- **`0.6d3b`** (`≤ 520` LOC produção autorizados para manter o único struct `VkHeadlessRenderer`
  coeso em `headless.rs`, fora testes): `headless.rs` (`RenderedFrame`, `HeadlessRenderSummary`,
  `VkHeadlessRenderer` com `render_frame_packets`, `render_replay_outcome`,
  `finish(self) -> Result<ValidationReport, VkBackendError>`, `Drop` idempotente, `RecorderState`,
  commit transacional de `VkImageLayout`, staging dedicado por `UploadBuffer`, readback RGBA +
  `Xxh3Hash128` e suíte end-to-end `--record-from 2` no llvmpipe).

---

## 1. Superfície declarada (por sub-lote)

### Sub-lote `0.6d1a` (`≤ ~320` LOC produção, fora testes e arrays SPIR-V)
Arquivos:
- `docs/tasks/lote-0.6d.md` (este desenho; `git rm` ao encerrar `0.6d3b`)
- `Cargo.lock` + `crates/viberden-gpu-vk/Cargo.toml` (adiciona `ash = { version = "0.38.0", default-features = false, features = ["loaded", "debug", "std"] }`, travando `0.38.0+1.3.281` em `Cargo.lock`)
- `crates/viberden-gpu-vk/src/lib.rs` (expõe `pub mod shaders;`, `pub(crate) mod context_probe;` e re-exports `VkHeadlessConfig`, `ValidationReport` e itens de `shaders`)
- `crates/viberden-gpu-vk/src/shaders.rs` (`#![forbid(unsafe_code)]`)
- `crates/viberden-gpu-vk/src/context_probe.rs` (ilha `unsafe` mínima apenas no `extern "system"` callback `debug_utils_callback`: 1 op `unsafe` por bloco, `// SAFETY:` exato)

Itens `pub` do `0.6d1a`:
- `shaders::{SPIRV_MAGIC, QUAD_VERT_SPV, QUAD_FRAG_SPV, validate_spirv_words}`
- `VkHeadlessConfig`, `ValidationReport` (re-exportados na raiz e em `context` no `0.6d1b`)

### Sub-lote `0.6d1b` (`≤ ~380` LOC produção, fora testes)
Arquivos:
- `crates/viberden-gpu-vk/src/lib.rs` (expõe `pub mod context;` e re-exports)
- `crates/viberden-gpu-vk/src/context_probe.rs` (remove eventuais `#[cfg_attr(not(test), expect(dead_code))]` agora consumidos por `context.rs`)
- `crates/viberden-gpu-vk/src/context.rs` (ilha `unsafe`: 1 op `unsafe` por bloco, `// SAFETY:` exato)

Itens `pub` adicionais do `0.6d1b`:
- `context::{VkHeadlessConfig, ValidationReport, VkHeadlessContext}` (inclui `VkHeadlessContext::new`, `policy`, `facts`, `device_name`, `quirk_logs -> Vec<String>`, `validation_report`, `assert_no_validation_errors`, `finish(self) -> Result<ValidationReport, VkBackendError>`, e `fmt::Debug` manual)

### Sub-lote `0.6d2a` (`≤ ~380` LOC produção, fora testes)
Arquivos:
- `crates/viberden-gpu-vk/src/lib.rs` (declara `pub(crate) mod resources;`)
- `crates/viberden-gpu-vk/src/context.rs` (remove `expect(dead_code)` de `handles`/`device`, fecha `[D1]` no teste de features)
- `crates/viberden-gpu-vk/src/resources.rs` (ilha `unsafe`: 1 op `unsafe` por bloco, `// SAFETY:` exato; zero novos itens `pub` externos)

### Sub-lote `0.6d2b` (`≤ ~320` LOC produção, fora testes)
Arquivos:
- `crates/viberden-gpu-vk/src/lib.rs` (declara `pub(crate) mod swapchain;`)
- `crates/viberden-gpu-vk/src/swapchain.rs` (ilha `unsafe`: 1 op `unsafe` por bloco, `// SAFETY:` exato; zero novos itens `pub` externos)

### Sub-lote `0.6d3a` (`≤ ~360` LOC produção, fora testes)
Arquivos:
- `crates/viberden-gpu-vk/src/lib.rs` (declara `pub(crate) mod cmd_ops;`)
- `crates/viberden-gpu-vk/src/cmd_ops.rs` (ilha `unsafe`: 1 op `unsafe` por bloco, `// SAFETY:` exato; zero novos itens `pub` externos)

### Sub-lote `0.6d3b` (`≤ 520` LOC produção autorizados, fora testes)
Arquivos:
- `crates/viberden-gpu-vk/src/lib.rs` (expõe `pub mod headless;` e re-exports)
- `crates/viberden-gpu-vk/src/{resources.rs,swapchain.rs,cmd_ops.rs}` (remove `expect(dead_code)` agora consumidos por `headless.rs`)
- `crates/viberden-gpu-vk/src/context.rs` (helper `#[cfg(test)]` para inspecionar `validation_sink` após `Drop`)
- `crates/viberden-gpu-vk/src/headless.rs` (ilha `unsafe`: 1 op `unsafe` por bloco, `// SAFETY:` exato)

Itens `pub` adicionais do `0.6d3b`:
- `headless::{RenderedFrame, HeadlessRenderSummary, VkHeadlessRenderer}` (inclui `VkHeadlessRenderer::new`, `context`, `swapchain_hook`, `recorder`, `render_frame_packets`, `render_replay_outcome`, `finish(self) -> Result<ValidationReport, VkBackendError>`, e `fmt::Debug` manual)

---

## 2. Problema verificado

Os crates puros (`0.6a`–`0.6c`) já fecham `.vrtrace` v1, `TraceReplaySession`, `DevicePolicy`,
`SwapchainHookState` e `RecorderState`, mas ainda não existe execução real em Vulkan 1.3 sobre
`VK_EXT_headless_surface` com `VK_LAYER_KHRONOS_validation` para renderizar o trace sintético
(clear + quad) e confirmar hashes `Xxh3Hash128` idênticos no round-trip (`docs/status.md` §1 item 4).

---

## 3. Mecanismo e contratos

### 3.1 `shaders.rs` (`0.6d1`, `#![forbid(unsafe_code)]`)
- Dois módulos SPIR-V 1.0 pré-montados via `spirv-as` e validados por `spirv-val --target-env vulkan1.3`:
  - `QUAD_VERT_SPV: &[u32]`: recebe `QuadVertex` (`location 0`: `vec2 in_pos` em offset `0`;
    `location 1`: `vec4 in_color` em offset `8`), grava `gl_Position = vec4(in_pos.x, in_pos.y, 0.0, 1.0)`
    e repassa `location 0`: `vec4 out_color = in_color`.
  - `QUAD_FRAG_SPV: &[u32]`: recebe `location 0`: `vec4 in_color` e grava `location 0`:
    `vec4 out_frag_color = in_color`.
- `validate_spirv_words(words: &[u32]) -> Result<(), VkBackendError>`: checa tamanho mínimo de
  cabeçalho SPIR-V (`>= 5` palavras) e `words[0] == SPIRV_MAGIC` (`0x0723_0203`), além de teste
  unitário validando `QUAD_VERT_SPV` e `QUAD_FRAG_SPV` com `spirv-val --target-env vulkan1.3`
  (fail-closed: nunca pula o teste; falha se `spirv-val` não existir ou reprovar).

### 3.2 `context.rs` (`0.6d1`, ilha `unsafe` controlada)
- `VkHeadlessConfig { require_validation: bool, extra_instance_extensions: Vec<String>, extra_device_extensions: Vec<String> }`.
- `ValidationReport { error_count: u64, warning_count: u64, messages: Vec<String> }`.
- **`ValidationSink` (sincronização única, zero `AtomicU64` separado, zero `Ordering::Relaxed`):**
  - `Arc<Mutex<ValidationSinkInner>>` contendo `{ error_count: u64, warning_count: u64, messages: Vec<String> }`
    com tetos `MAX_CAPTURED_VALIDATION_MESSAGES = 64` e `MAX_VALIDATION_MESSAGE_BYTES = 1024`.
  - Callback `extern "system" fn debug_utils_callback(...) -> vk::Bool32`: checa
    `!p_user_data.is_null()` e `!p_callback_data.is_null()`, checa `!(*p_callback_data).p_message.is_null()`
    antes de `CStr::from_ptr`, trunca mensagem em fronteira UTF-8 segura até `MAX_VALIDATION_MESSAGE_BYTES`,
    recupera mutex com `lock().unwrap_or_else(|e| e.into_inner())` (zero `panic!` através de FFI C),
    incrementa `error_count` / `warning_count` + grava mensagem sob o mesmo lock, e retorna `vk::FALSE`.
- **Ordem estrita de inicialização em `VkHeadlessContext::new(config: &VkHeadlessConfig) -> Result<Self, VkBackendError>`:**
  1. `ash::Entry::load()` → em erro retorna
     `VkBackendError::VulkanApi { op: "Entry::load", code: vk::Result::ERROR_INITIALIZATION_FAILED.as_raw() }`.
  2. `entry.try_enumerate_instance_version()` → exige `Some(raw)` com
     `VulkanApiVersion::from_raw(raw).meets_baseline_1_3()`, senão
     `Err(VkBackendError::MissingBaselineFeature("vulkan_1_3"))`.
  3. Monta `reqs = VkExtensionRequests::for_session(true, config.require_validation, &config.extra_instance_extensions, &config.extra_device_extensions)?`.
  4. Consulta camadas (`enumerate_instance_layer_properties`) e extensões de instância
     (`enumerate_instance_extension_properties(None)`):
     - Falha fechado (`ValidationLayerUnavailable`) se `require_validation` e
       `"VK_LAYER_KHRONOS_validation"` ou `"VK_EXT_debug_utils"` estiver ausente.
     - Falha fechado (`MissingBaselineFeature("VK_KHR_surface")` /
       `MissingBaselineFeature("VK_EXT_headless_surface")`) para baseline headless, ou
       `MissingBaselineFeature("extra_instance_extension")` se alguma extensão de
       `config.extra_instance_extensions` estiver ausente.
  5. Aloca `validation_sink: Arc<Mutex<ValidationSinkInner>>` (vivo além de `vkDestroyInstance`).
  6. Cria `VkInstance` com `api_version = vk::make_api_version(0, 1, 3, 0)` encadeando
     `VkDebugUtilsMessengerCreateInfoEXT` no `p_next` quando `require_validation == true` (validando
     inclusive `vkCreateInstance` e `vkDestroyInstance`), e cria `VkDebugUtilsMessengerEXT`
     apontando para `Arc::as_ptr(&validation_sink)`.
  7. Cria `VkSurfaceKHR` via `ash::ext::headless_surface::Instance::create_headless_surface`.
  8. Enumera `VkPhysicalDevice`s; para cada um:
     - **Primeiro** chama `get_physical_device_properties(pdev)` (Vulkan 1.0) e **pula** dispositivos
       com `!VulkanApiVersion::from_raw(props.api_version).meets_baseline_1_3()` antes de encadear
       qualquer struct 1.2/1.3 em `pNext` (`VUID-VkPhysicalDeviceFeatures2-pNext-pNext`).
     - Encontra família de fila com `GRAPHICS` e `get_physical_device_surface_support == true`.
     - Consulta `get_physical_device_properties2` (`VkPhysicalDeviceDriverProperties`),
       `get_physical_device_features2` (`VkPhysicalDeviceVulkan12Features`,
       `VkPhysicalDeviceVulkan13Features`), e `enumerate_device_extension_properties`.
     - Verifica todas as extensões de `reqs.device_extensions`: falta de `"VK_KHR_swapchain"` →
       `MissingBaselineFeature("VK_KHR_swapchain")`; falta de extensão extra →
       `MissingBaselineFeature("extra_device_extension")`.
     - Preenche `DeviceFacts` completo (todos os bits de `DeviceFeatureBits` disponíveis nas
       consultas 1.2/1.3 + extensões presentes, incluindo `EXTENDED_DYNAMIC_STATE` e
       `PIPELINE_CREATION_CACHE_CONTROL` como core 1.3) e roda
       `evaluate_device_policy(&facts, true, config.require_validation)`.
     - Seleciona o melhor candidato aprovado via função pura testada
       `pub(crate) fn physical_device_rank(device_type: DeviceType) -> u8`
       (`DiscreteGpu > IntegratedGpu > VirtualGpu > Cpu > Other`). Se nenhum for aprovado, devolve
       o erro da política do melhor candidato avaliado ou
       `MissingBaselineFeature("physical_device_vulkan_1_3")`.
  9. Cria `VkDevice` com structs **novas** (nunca reutilizando as structs de query!)
     `PhysicalDeviceVulkan12Features { timeline_semaphore: TRUE, ..default }` +
     `PhysicalDeviceVulkan13Features { dynamic_rendering: TRUE, ..default }` + extensões de
     `reqs.device_extensions`, e obtém `VkQueue` gráfica + `VkCommandPool` (`RESET_COMMAND_BUFFER_BIT`)
     + 1 `VkCommandBuffer` primário + timeline `VkSemaphore` (`VK_SEMAPHORE_TYPE_TIMELINE`, `initial_value = 0`).
  10. `assert_no_validation_errors(&self) -> Result<(), VkBackendError>`: lê `validation_sink` sob
      mutex e falha fechado com `Err(VkBackendError::ValidationError(first_msg))` se `error_count > 0`.
- **Teardown determinístico e fail-closed (`finish(self)` + `Drop` idempotente):**
  - Estado vivo de handles Vulkan fica em `handles: Option<VkContextHandles>` + `validation_sink: Arc<Mutex<ValidationSinkInner>>`.
  - Helper `destroy_handles(&mut self)` (chamado por `finish(mut self)` e por `Drop`) executa em
    ordem reversa estrita se `handles.take()` retornar `Some(h)`:
    1. `vkDeviceWaitIdle` (único dreno global permitido, fronteira `DrainingBackend` §3).
    2. `vkDestroySemaphore` (timeline), `vkDestroyCommandPool`, `vkDestroyDevice`.
    3. `vkDestroySurfaceKHR` (headless surface).
    4. `vkDestroyDebugUtilsMessengerEXT` (se criado).
    5. `vkDestroyInstance`.
  - **`pub fn finish(mut self) -> Result<ValidationReport, VkBackendError>`:** chama
    `self.destroy_handles()`, lê o `ValidationReport` final de `self.validation_sink` **após**
    `vkDestroyDevice` e `vkDestroyInstance` (capturando qualquer leak `VUID-05137`/`VUID-00629`
    emitido no teardown!), e retorna `Err(VkBackendError::ValidationError(...))` se `error_count > 0`,
    ou `Ok(report)` se `error_count == 0`. Só depois `self.validation_sink` é dropado.
  - **`Drop`:** chama `self.destroy_handles()` (idempotente se `finish()` já foi chamado), mantendo
    `validation_sink` vivo durante `vkDestroyInstance`.
  - Falhas parciais no meio de `new()` montam os handles já criados num guard RAII local que executa
    a mesma sequência reversa — zero vazamento em caminhos de erro.
  - `fmt::Debug` implementado manualmente (satisfaz `missing_debug_implementations` sem expor ponteiros crus).

### 3.3 `resources.rs` (`0.6d2`, módulo `pub(crate)`, ilha `unsafe` controlada)
- Encapsula criação/destruição de recursos filhos do `VkDevice` e o ciclo de vida da swapchain:
  - `find_memory_type(mem_props, type_filter, required_flags) -> Result<u32, VkBackendError>` (puro sobre `vk::PhysicalDeviceMemoryProperties`, com fallback `HOST_VISIBLE` somente quando solicitado em `CreateBuffer`).
  - `VkBufferEntry { buffer, memory, size_bytes }`: `create_buffer(ctx, size_bytes, usage, mem_flags, allow_host_fallback)` + `destroy(ctx)`.
  - `VkImageEntry { image, memory, view, width, height, format, layout }`: `create_color_image(ctx, width, height, format)` — valida `format == PixelFormat::Rgba8Unorm` (senão `UnsupportedPacket("non_rgba8_image_format")`), aloca `VkImage` (`R8G8B8A8_UNORM`, `COLOR_ATTACHMENT | TRANSFER_SRC`, `OPTIMAL`, `layout = UNDEFINED`) + memória + `VkImageView` + `destroy(ctx)`.
  - `create_quad_pipeline_layout(ctx)` e `create_quad_pipeline(ctx, layout)`:
    - Cria `VkShaderModule` de `QUAD_VERT_SPV` e `QUAD_FRAG_SPV` com limpeza garantida mesmo em erro.
    - `VkPipelineRenderingCreateInfo { color_attachment_formats: [R8G8B8A8_UNORM] }`.
    - Vertex input: binding `0`, stride `24` (`size_of::<QuadVertex>()`), `location 0`: `R32G32_SFLOAT` offset `0`, `location 1`: `R32G32B32A32_SFLOAT` offset `8`.
    - Input assembly: **`topology = TRIANGLE_LIST`** (`VUID-vkCmdDraw-primitiveTopology-03420` exige mesma classe de topologia do `vkCmdSetPrimitiveTopology`).
    - Viewport state: **`viewport_count = 0`, `scissor_count = 0`** (`VUID-04135`/`VUID-04136` exigidos por `VIEWPORT_WITH_COUNT` + `SCISSOR_WITH_COUNT`).
    - Rasterization: `line_width = 1.0`, `polygon_mode = FILL`; Multisample: `rasterization_samples = TYPE_1`; Color blend attachment: `color_write_mask = RGBA`, `blend_enable = false`.
    - Dynamic states: `[VIEWPORT_WITH_COUNT, SCISSOR_WITH_COUNT, PRIMITIVE_TOPOLOGY, CULL_MODE, FRONT_FACE]`.
    - Destrói ambos `VkShaderModule`s imediatamente após `vkCreateGraphicsPipelines`.
  - **`HeadlessSwapchain`:**
    - Possui `swapchain: vk::SwapchainKHR`, `images: Vec<vk::Image>`, `render_finished: Vec<vk::Semaphore>` (1 semáforo binário por imagem — fecha `VUID-00067`!), `acquire_fence: vk::Fence`, `width: u32`, `height: u32`, `format: PixelFormat`.
    - **Negociação obrigatória de superfície (`ensure_swapchain`):**
      1. Consulta `get_physical_device_surface_capabilities`, `get_physical_device_surface_formats`, `get_physical_device_surface_present_modes`.
      2. Valida: `R8G8B8A8_UNORM` presente em `formats` (usa o `color_space` anunciado pelo driver), `TRANSFER_DST` presente em `caps.supported_usage_flags`, `width`/`height` dentro de `[min_image_extent, max_image_extent]` (respeitando `u32::MAX` headless extent), `min_image_count = caps.min_image_count.max(2)` clamped a `caps.max_image_count` quando `caps.max_image_count > 0`, `pre_transform = current_transform` (ou `IDENTITY` se suportado), `composite_alpha` (primeiro bit suportado preferindo `OPAQUE`), `present_mode = FIFO` presente em `present_modes`.
      3. Valida transição de `SwapchainHookState` numa **cópia local** antes de `vkCreateSwapchainKHR` (para primeiro create: `begin_create` -> `mark_created`; para resize: `suspend` -> `begin_resize` -> `mark_created`).
      4. Se houver `old: HeadlessSwapchain` (resize): drena `vkQueueWaitIdle` antes de criar/destruir `old` (`VUID-01282`/`VUID-05149`), chama `vkCreateSwapchainKHR(..., old_swapchain = old.swapchain)`, **destrói `old.swapchain` e os `old.render_finished` + `old.acquire_fence` incondicionalmente** (mesmo se `vkCreateSwapchainKHR` falhar, pois a spec Vulkan aposenta `oldSwapchain` em qualquer retorno!). Em erro, deixa `slot = None` e chama `swapchain_hook.suspend()` (ou mantém `Detached` se era o 1º create). Em sucesso, aloca `render_finished[0..images.len()]` + `acquire_fence` e comita a cópia local em `*swapchain_hook`.
    - `destroy(ctx)`: chama `vkQueueWaitIdle`, destrói `acquire_fence`, todos os `render_finished` e `swapchain`.

### 3.4 `headless.rs` (`0.6d3`, ilha `unsafe` controlada)
- `RenderedFrame`: `{ frame_id: FrameId, width: u32, height: u32, fence_seq: GpuFenceSeq, pixel_hash: Xxh3Hash128, rgba_bytes: Vec<u8> }` onde `width`/`height` são `pkt.guest_rect.{width, height}` (`rgba_bytes.len() == width * height * 4`).
- `HeadlessRenderSummary`: `{ device_name: String, driver_version: DriverVersion, is_software_renderer: bool, validation_enabled: bool, quirk_logs: Vec<String>, frames: Vec<RenderedFrame> }`.
- `VkHeadlessRenderer`:
  - Possui `context: Option<VkHeadlessContext>`, `recorder: RecorderState`, `swapchain_hook: SwapchainHookState`, `swapchain: Option<HeadlessSwapchain>`, `buffers: BTreeMap<BufferHandle, VkBufferEntry>`, `images: BTreeMap<ImageHandle, VkImageEntry>`, `pipelines: BTreeMap<PipelineHandle, vk::Pipeline>`, `pipeline_layout: vk::PipelineLayout`.
  - **`render_frame_packets(&mut self, packets: &[RenderPacket]) -> Result<RenderedFrame, VkBackendError>`:**
    1. **Pré-validação de multiplicidade de `Present`:** exige exatamente 1 `RenderPacket::Present` e que ele seja o **último** elemento de `packets` (0 `Present`, 2+ `Present`, ou pacote após `Present` → `Err(VkBackendError::RecorderStateViolation(...))` antes de tocar a GPU).
    2. `recorder.begin()?` + `vkResetCommandBuffer` + `vkBeginCommandBuffer(ONE_TIME_SUBMIT)`. Cria mapas transitórios do quadro: `pending_layouts: BTreeMap<ImageHandle, vk::ImageLayout>` e `frame_stagings: Vec<VkBufferEntry>`.
    3. Percorre `packets` passando cada pacote por `recorder.record_packet(pkt)?`:
       - `CreateBuffer`: rejeita handle duplicado, cria `VkBufferEntry` (`VERTEX_BUFFER | TRANSFER_DST`).
       - `CreateImage`: rejeita handle duplicado, cria `VkImageEntry` (`R8G8B8A8_UNORM`, validado em `resources.rs`).
       - `CreatePipeline(SyntheticColoredQuad)`: rejeita handle duplicado, cria `vk::Pipeline` via `resources::create_quad_pipeline`.
       - `UploadBuffer`: valida handle existente e `offset_bytes.checked_add(data.len()) <= Some(buf.size_bytes)`. Aloca `VkBufferEntry` staging dedicado (`TRANSFER_SRC`, `HOST_VISIBLE | HOST_COHERENT`), escreve `data`, guarda em `frame_stagings` (nunca sobrescreve upload anterior do mesmo quadro!). Grava barreira pré-cópia (`src = VERTEX_INPUT | TRANSFER`, `src_access = TRANSFER_WRITE`, `dst = TRANSFER`, `dst_access = TRANSFER_WRITE`) + `vkCmdCopyBuffer` + barreira pós-cópia (`TRANSFER_WRITE -> VERTEX_ATTRIBUTE_READ`).
       - `BeginDynamicRendering`: valida handle existente e `width <= img.width && height <= img.height` (`VUID-06067`). Lê `old_layout` de `pending_layouts` (fallback `img.layout`) e emite **sempre** `vkCmdPipelineBarrier` para `COLOR_ATTACHMENT_OPTIMAL`:
         - `UNDEFINED`: `TOP_OF_PIPE (0) -> COLOR_ATTACHMENT_OUTPUT (COLOR_ATTACHMENT_READ | COLOR_ATTACHMENT_WRITE)`
         - `COLOR_ATTACHMENT_OPTIMAL`: `COLOR_ATTACHMENT_OUTPUT (COLOR_ATTACHMENT_WRITE) -> COLOR_ATTACHMENT_OUTPUT (COLOR_ATTACHMENT_READ | COLOR_ATTACHMENT_WRITE)` (fecha RAW/WAW entre passes!)
         - `TRANSFER_SRC_OPTIMAL`: `TRANSFER (TRANSFER_READ) -> COLOR_ATTACHMENT_OUTPUT (COLOR_ATTACHMENT_READ | COLOR_ATTACHMENT_WRITE)`
         Registra `pending_layouts.insert(target, COLOR_ATTACHMENT_OPTIMAL)` e grava `vkCmdBeginRendering` (`CLEAR` ou `LOAD`, `STORE`).
       - `DrawQuad`: valida handles `pipeline`/`vertex_buffer`, valida `vertex_offset_bytes + vertex_count * 24 <= vb.size_bytes` (`VUID-00626`), aplica `DrawBindMask` (`vkCmdBindPipeline`, `vkCmdBindVertexBuffers`, e quando `emit_dynamic_state`: os 5 `vkCmdSet*`), grava `vkCmdDraw(vertex_count, 1, 0, 0)`.
       - `EndDynamicRendering`: grava `vkCmdEndRendering`.
       - `Present(pkt)`:
         1. **Tudo pré-acquire:** valida `pkt.transform == PresentTransform::Identity`, `pkt.swapchain_format == PixelFormat::Rgba8Unorm`, `pkt.swapchain_width/height <= i32::MAX as u32`, `guest_rect` dentro de `img.{width,height}` e `<= i32::MAX` (`x + width <= img.width`, `y + height <= img.height`), `readback_size = guest_rect.width * guest_rect.height * 4`, aloca `readback_buffer` (`TRANSFER_DST`, `HOST_VISIBLE | HOST_COHERENT`), garante `HeadlessSwapchain` via `resources::ensure_swapchain`, e valida `next_fence = recorder.prepare_submit()?`.
         2. **Acquire nomeado:** `vkAcquireNextImageKHR(swapchain, u64::MAX, Semaphore::null(), acquire_fence)` → `vkWaitForFences(&[acquire_fence], true, u64::MAX)` → `vkResetFences(&[acquire_fence])` + `swapchain_hook.record_acquire()`!
         3. **Cópia/Blit + Readback:** transita `target` (`old_layout` em `pending_layouts` → `TRANSFER_SRC_OPTIMAL`), atualiza `pending_layouts`, transita `swapchain_image` (`UNDEFINED -> TRANSFER_DST_OPTIMAL`). Se `guest_rect.width == swapchain.width && guest_rect.height == swapchain.height`, grava `vkCmdCopyImage`; caso contrário grava `vkCmdBlitImage(FILTER_NEAREST)`. Grava `vkCmdCopyImageToBuffer` (região `guest_rect` → `readback_buffer`) + barreira `TRANSFER_WRITE -> HOST_READ`. Transita `swapchain_image` (`TRANSFER_DST_OPTIMAL -> PRESENT_SRC_KHR`).
         4. **Submit + Present + Espera nomeada:** `vkEndCommandBuffer`; `vkQueueSubmit` com `VkTimelineSemaphoreSubmitInfo { wait_semaphore_value_count: 0, signal_semaphore_value_count: 2, p_signal_semaphore_values: [next_fence.get(), 0] }` e `signal_semaphores = [timeline, swapchain.render_finished[image_index]]` (`wait_semaphores = []`).
         5. Em erro de `vkEndCommandBuffer` ou `vkQueueSubmit` pós-acquire: `vkQueueWaitIdle` + destrói `self.swapchain` (`swapchain_hook.suspend()`) + `recorder.abort_recording()` + libera `frame_stagings` e `readback_buffer` (descarta `pending_layouts`!).
         6. Em sucesso de `vkQueueSubmit`: **comita `pending_layouts` em `self.images`**, chama `recorder.finish_and_advance_fence()?`, executa `vkQueuePresentKHR(wait = swapchain.render_finished[image_index])` + `swapchain_hook.record_present()`, e executa **espera nomeada** `vkWaitSemaphores(timeline, next_fence)` (ZERO `vkDeviceWaitIdle` no caminho do quadro!).
         7. Lê `rgba_bytes` de `readback_buffer`, calcula `Xxh3Hash128::of(&rgba_bytes)`, libera `frame_stagings` e `readback_buffer`, chama `context.assert_no_validation_errors()?`, e devolve `RenderedFrame`.
    - Em erro antes de acquire: chama `recorder.abort_recording()` e destrói `frame_stagings` (nunca altera `self.images[*].layout`!).
  - **`render_replay_outcome(&mut self, outcome: &ReplayOutcome)`:** itera `outcome.frames`, chama `render_frame_packets`, valida `rendered.frame_id == frame.frame_id` (`[D3]`), devolve `HeadlessRenderSummary`.
  - **`finish(mut self) -> Result<ValidationReport, VkBackendError>` + `Drop` idempotente:**
    - Destrói todos os filhos do `VkDevice` após `vkDeviceWaitIdle` (`swapchain`, `pipelines`, `pipeline_layout`, `images`, `buffers`) e em seguida chama `context.finish()` (em `finish(self)`) ou deixa `context` dropar (em `Drop`). Assim **todo leak** em `resources.rs`/`headless.rs` é capturado em `finish()`!

- **Regras `unsafe` inegociáveis (`Cargo.toml`):**
  - Exatamente 1 op `unsafe` por bloco (`clippy::multiple_unsafe_ops_per_block = "deny"`) + `// SAFETY:` nomeando handle vivo, lifetimes e pré-condições Vulkan (`clippy::undocumented_unsafe_blocks = "deny"`).
  - Zero `panic!`/`unwrap()`/`expect()` em código de produção (inclusive no callback FFI).

---

## 4. Dono, thread e tempo de vida

- `VkHeadlessContext` e `VkHeadlessRenderer` pertencem exclusivamente à GPU Reference Thread (sem
  `Sync`, zero globais mutáveis).
- Ordem estrita de destruição: recursos de `VkHeadlessRenderer` (`swapchain`, `pipelines`,
  `pipeline_layout`, `images`, `buffers`) → handles de `VkHeadlessContext` (`timeline`,
  `command_pool`, `device`, `surface`, `debug_messenger`, `instance`) → `validation_sink`.
- `ValidationSink` permanece vivo durante `vkDestroyInstance`, permitindo a `finish()` reportar
  erros/leaks de teardown de forma fail-closed.

---

## 5. O que NÃO muda

- Não altera nenhum crate da Camada 1 (`types`, `policy`, `session`, `control`, `memory-model`,
  `gpu-core`) nem os módulos puros já aprovados de `viberden-gpu-vk` (`device_policy.rs`,
  `seams.rs`, `recorder.rs`).
- Não cria `viberden-cli` nem liga o estágio 5 do `xtask` ainda (ficam no `0.6e`).

---

## 6. Testes, mutação e critério de parada

- Em **cada** sub-lote (`0.6d1`, `0.6d2`, `0.6d3` separadamente):
  - `cargo xtask check` verde (`clippy -D warnings`, `-F unsafe_code` nos 7 crates puros, 0 falhas, 0 ignorados).
  - `cargo check --target x86_64-pc-windows-msvc -p viberden-gpu-vk` verde (cross-check Windows da camada `unsafe-island`).
  - `cargo xtask check --mutants --mutants-base <base>` com `caught > 0`, `missed == 0`, `timeout == 0`.
- Testes obrigatórios:
  - **`0.6d1`:** `validate_spirv_words` + validação real de `QUAD_VERT_SPV` e `QUAD_FRAG_SPV` via `spirv-val --target-env vulkan1.3` (fail-closed, nunca pulado); ranking puro `physical_device_rank`; abertura + `finish().is_ok()` de `VkHeadlessContext` com `require_validation = true` E `require_validation = false` sobre llvmpipe (`policy.validation_enabled`, `quirk_logs`, `Debug`), caminho `Drop`, e rejeição fail-closed de extensão extra inexistente (instância e device).
  - **`0.6d2`:** criação/destruição de `VkBufferEntry`, `VkImageEntry` (incluindo rejeição de formato não-`Rgba8Unorm`), `create_quad_pipeline`, criação + resize + recriação + teardown de `HeadlessSwapchain` com `SwapchainHookState` no llvmpipe + `context.finish().is_ok()` (0 erros/leaks de Validation Layers!).
  - **`0.6d3`:** execução real no llvmpipe + `VK_LAYER_KHRONOS_validation` de `build_synthetic_clear_quad_trace(3, 64, 64)` -> `TraceReplaySession::replay_document_from(..., record_from = 2)` -> `VkHeadlessRenderer`:
    1. `3` quadros renderizados com `validation_errors == 0`, `fence_seq` `1, 2, 3`, `swapchain_hook.present_count() == 3`, `finish().is_ok()`;
    2. Pixels RGBA reais conferidos (fundo = `clear_color`, centro = cor do quad, 3 hashes `Xxh3Hash128` distintos entre si);
    3. Re-codifica/re-decodifica trace regravado `B` em `Lz4Chunks`, renderiza `B` num novo `VkHeadlessRenderer` zerado, **prova `B.frames[0].pixel_hash == A.frames[1].pixel_hash` e `B.frames[1].pixel_hash == A.frames[2].pixel_hash` com `finish().is_ok()`**;
    4. Frame clear-only, multi-draw com `UploadBuffer` fora de pass (verificando pixels de ambos os quads sem sobrescrita de staging nem hazard), resize de swapchain e crop/blit (`guest_rect != swapchain_extent`), e todos os caminhos fail-closed (formato não-RGBA8, `renderArea` maior que imagem, draw OOB no VB, 0 `Present`, pacote após `Present`, handle desconhecido/duplicado, `guest_rect` fora do alvo, recuperação limpa de erro seguida de novo quadro válido + `finish().is_ok()`).
- **Pare se:** qualquer `unsafe` violar 1-op-por-bloco ou `// SAFETY:`, `finish()` reportar qualquer erro/leak de Validation Layers, ou algum sub-lote passar de `~420` LOC de produção (fora testes e arrays SPIR-V).
