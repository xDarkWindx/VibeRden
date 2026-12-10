# Lote 0.6d (fatiado em `0.6d1` + `0.6d2`) — Ilha `unsafe` Vulkan 1.3 headless em `viberden-gpu-vk`

**Classe:** Contrato (`docs/roles/orchestrator.md` §1) — introduz a primeira ilha `unsafe` da
Camada 2 (`ash = "0.38.0+1.3.281"`, `loaded`, zero script C/C++) dentro de `viberden-gpu-vk` para
executar `RenderPacket`s de clear + quad em Vulkan 1.3 real sobre `VK_EXT_headless_surface` +
`VK_KHR_swapchain` com `VK_LAYER_KHRONOS_validation`, timeline semaphore 1:1 com `GpuFenceSeq` e
readback RGBA com hash `Xxh3Hash128`.

Fatiado **antes de codar** em dois sub-lotes independentes, verdes, mutados e revisados na `dev`:
- **`0.6d1`** (`≤ ~480` LOC só-código): `shaders.rs` (`#![forbid(unsafe_code)]`, SPIR-V pré-montado
  de vertex + fragment para `QuadVertex`, validado por `spirv-val --target-env vulkan1.3` em teste)
  + `context.rs` (`VkHeadlessConfig`, `VkHeadlessContext`: `ash::Entry`, `VkInstance` 1.3,
  `VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils` fail-closed, `VK_EXT_headless_surface`,
  seleção de `VkPhysicalDevice` via `DeviceFacts -> evaluate_device_policy`, `VkDevice` 1.3 com
  `dynamicRendering` + `timelineSemaphore` + `VK_KHR_swapchain`, fila gráfica, `VkCommandPool`,
  `VkCommandBuffer`, timeline `VkSemaphore` e `Drop` ordenado sem vazamentos).
- **`0.6d2`** (`≤ ~550` LOC só-código): `headless.rs` (`RenderedFrame`, `HeadlessRenderSummary`,
  `VkHeadlessRenderer`: swapchain real sobre `VK_EXT_headless_surface` via `SwapchainHookState`,
  pipeline Vulkan 1.3 `dynamicRendering` + `extended_dynamic_state`, tabelas de recursos
  `Handle -> VkObject`, gravação via `RecorderState`, upload via staging buffer + `vkCmdCopyBuffer`,
  draw do quad colorido, cópia/blit para swapchain + buffer de readback linear, espera nomeada em
  `vkWaitSemaphores(timeline, GpuFenceSeq)` sem `vkDeviceWaitIdle` no caminho do quadro,
  `vkQueuePresentKHR`, leitura RGBA + `Xxh3Hash128`, validação zero erros de Validation Layers, e
  teste end-to-end de round-trip `--record-from 2` no llvmpipe).

---

## 1. Superfície declarada (por sub-lote)

### Sub-lote `0.6d1` (`≤ ~480` LOC só-código de produção)
Arquivos:
- `docs/tasks/lote-0.6d.md` (este desenho; `git rm` ao encerrar `0.6d2`)
- `Cargo.lock` + `crates/viberden-gpu-vk/Cargo.toml` (adiciona `ash = { version = "0.38.0+1.3.281", default-features = false, features = ["loaded", "debug", "std"] }`)
- `crates/viberden-gpu-vk/src/lib.rs` (expõe `pub mod shaders;`, `pub mod context;` e re-exports)
- `crates/viberden-gpu-vk/src/shaders.rs` (`#![forbid(unsafe_code)]`)
- `crates/viberden-gpu-vk/src/context.rs` (ilha `unsafe`: máximo 1 operação `unsafe` por bloco, cada bloco com `// SAFETY:` exato)

Itens `pub` do `0.6d1`:
- `shaders::{SPIRV_MAGIC, QUAD_VERT_SPV, QUAD_FRAG_SPV, validate_spirv_words}`
- `context::{VkHeadlessConfig, ValidationReport, VkHeadlessContext}`

### Sub-lote `0.6d2` (`≤ ~550` LOC só-código de produção)
Arquivos:
- `crates/viberden-gpu-vk/src/lib.rs` (expõe `pub mod headless;` e re-exports)
- `crates/viberden-gpu-vk/src/headless.rs` (ilha `unsafe`: máximo 1 operação `unsafe` por bloco, cada bloco com `// SAFETY:` exato)

Itens `pub` adicionais do `0.6d2`:
- `headless::{RenderedFrame, HeadlessRenderSummary, VkHeadlessRenderer}`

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
  unitário validando `QUAD_VERT_SPV` e `QUAD_FRAG_SPV` com `spirv-val --target-env vulkan1.3` no
  ambiente Linux (falhando se `spirv-val` reportar qualquer erro).

### 3.2 `context.rs` (`0.6d1`, ilha `unsafe` controlada)
- `VkHeadlessConfig { require_validation: bool, extra_instance_extensions: Vec<String>, extra_device_extensions: Vec<String> }`.
- `ValidationReport { error_count: u64, warning_count: u64, messages: Vec<String> }`.
- **Ordem estrita de inicialização em `VkHeadlessContext::new(config: &VkHeadlessConfig) -> Result<Self, VkBackendError>`:**
  1. `ash::Entry::load()` (erro `VulkanApi` se loader ausente).
  2. Monta `VkExtensionRequests::for_session(true, config.require_validation, ...)`.
  3. Consulta camadas (`enumerate_instance_layer_properties`) e extensões de instância
     (`enumerate_instance_extension_properties(None)`):
     - Falha fechado (`ValidationLayerUnavailable`) se `require_validation` e
       `"VK_LAYER_KHRONOS_validation"` ou `"VK_EXT_debug_utils"` estiver ausente.
     - Falha fechado (`MissingBaselineFeature`) se `"VK_KHR_surface"` ou
       `"VK_EXT_headless_surface"` (ou extensão extra solicitada) estiver ausente.
  4. Aloca `validation_sink: Arc<ValidationSink>` (com `AtomicU64` para `error_count` e
     `warning_count`, e `Mutex<Vec<String>>` com teto `MAX_CAPTURED_VALIDATION_MESSAGES = 64` — nunca
     `panic!` no callback C!).
  5. Cria `VkInstance` com `api_version = vk::make_api_version(0, 1, 3, 0)` encadeando
     `VkDebugUtilsMessengerCreateInfoEXT` no `p_next` quando `require_validation == true` (assim
     até `vkCreateInstance` e `vkDestroyInstance` são validados!).
  6. Quando `require_validation == true`, cria `VkDebugUtilsMessengerEXT` apontando para o mesmo
     `Arc<ValidationSink>` (mantido vivo por campo do struct e solto **estritamente depois** de
     `vkDestroyInstance` no `Drop`!).
  7. Cria `VkSurfaceKHR` via `ash::ext::headless_surface::Instance::create_headless_surface`.
  8. Enumera `VkPhysicalDevice`s; para cada um:
     - Encontra família de fila com `GRAPHICS` e `get_physical_device_surface_support == true`.
     - Consulta `get_physical_device_properties2` (+ `VkPhysicalDeviceDriverProperties`),
       `get_physical_device_features2` (+ `VkPhysicalDeviceVulkan12Features`,
       `VkPhysicalDeviceVulkan13Features`), e `enumerate_device_extension_properties`.
     - Preenche `DeviceFacts` (`EXTENDED_DYNAMIC_STATE` verdadeiro quando `api_version >= 1.3`,
       pois é core obrigatório em Vulkan 1.3) e roda `evaluate_device_policy(&facts, true, config.require_validation)`.
     - Seleciona o primeiro dispositivo aprovado (preferindo `DiscreteGpu` > `IntegratedGpu` >
       `VirtualGpu` > `Cpu` quando houver mais de um).
  9. Cria `VkDevice` habilitando `VkPhysicalDeviceVulkan12Features { timeline_semaphore: TRUE }` +
     `VkPhysicalDeviceVulkan13Features { dynamic_rendering: TRUE }` + extensões de
     `VkExtensionRequests::device_extensions()` (`VK_KHR_swapchain` + extras) e obtém a `VkQueue`
     gráfica + `VkCommandPool` (`RESET_COMMAND_BUFFER_BIT`) + 1 `VkCommandBuffer` primário +
     `VkSemaphore` timeline (`VK_SEMAPHORE_TYPE_TIMELINE`, `initial_value = 0`).
  10. `assert_no_validation_errors(&self) -> Result<(), VkBackendError>`: checa
      `validation_sink.error_count == 0` (retorna `Err(VkBackendError::ValidationError(...))` com
      a primeira mensagem se `> 0`).
- **Invariante de destruição (`Drop` em `VkHeadlessContext` — ordem reversa estrita, zero vazamentos):**
  1. `vkDeviceWaitIdle` (único dreno global permitido, fronteira `DrainingBackend` §3).
  2. `vkDestroySemaphore` (timeline), `vkDestroyCommandPool`, `vkDestroyDevice`.
  3. `vkDestroySurfaceKHR` (headless surface).
  4. `vkDestroyDebugUtilsMessengerEXT` (se criado).
  5. `vkDestroyInstance`.
  6. Por último, `drop(validation_sink)` (garantindo que o ponteiro `p_user_data` do callback de
     instância permaneça válido durante `vkDestroyInstance`!).
  *(Nota: falhas parciais no meio de `new()` limpam todos os handles já criados na mesma ordem
  reversa via RAII ou helper de teardown explícito — zero vazamento em caminhos de erro!)*

### 3.3 `headless.rs` (`0.6d2`, ilha `unsafe` controlada)
- `RenderedFrame`: `{ frame_id: FrameId, width: u32, height: u32, fence_seq: GpuFenceSeq, pixel_hash: Xxh3Hash128, rgba_bytes: Vec<u8> }`.
- `HeadlessRenderSummary`: `{ device_name: String, driver_version: DriverVersion, is_software_renderer: bool, validation_enabled: bool, quirk_logs: Vec<String>, frames: Vec<RenderedFrame> }`.
- `VkHeadlessRenderer`:
  - Possui `context: VkHeadlessContext` (ou `Arc`/posse direta — posse direta por valor na sessão,
    destruindo primeiro os recursos do renderer antes de `drop(context)`!), `recorder: RecorderState`,
    `swapchain_hook: SwapchainHookState`, `swapchain: Option<HeadlessSwapchain>`, semáforos binários
    `image_available` e `render_finished`, tabelas `BTreeMap<BufferHandle, VkBufferEntry>`,
    `BTreeMap<ImageHandle, VkImageEntry>`, `BTreeMap<PipelineHandle, VkPipelineEntry>` e
    `pipeline_layout: VkPipelineLayout`.
  - **Execução de um quadro (`render_frame_packets(&mut self, packets: &[RenderPacket]) -> Result<RenderedFrame, VkBackendError>`):**
    1. `recorder.begin()?` + `vkResetCommandBuffer` + `vkBeginCommandBuffer(ONE_TIME_SUBMIT)`.
    2. Percorre `packets` passando **todo** pacote por `recorder.record_packet(pkt)?`:
       - `CreateBuffer`: aloca `VkBuffer` (`VERTEX_BUFFER | TRANSFER_DST`) + memória `DEVICE_LOCAL` (ou `HOST_VISIBLE` fallback se tipo não existir) e guarda em `buffers` (rejeita handle duplicado).
       - `CreateImage`: aloca `VkImage` (`R8G8B8A8_UNORM`, `COLOR_ATTACHMENT | TRANSFER_SRC`, `OPTIMAL`) + memória + `VkImageView` (`layout = UNDEFINED`) e guarda em `images`.
       - `CreatePipeline(SyntheticColoredQuad)`: cria `VkShaderModule` de `QUAD_VERT_SPV`/`QUAD_FRAG_SPV`, cria graphics `VkPipeline` com `VkPipelineRenderingCreateInfo { color_attachment_formats: [R8G8B8A8_UNORM] }`, vertex input binding `0` stride `24` (`location 0`: `R32G32_SFLOAT` offset `0`; `location 1`: `R32G32B32A32_SFLOAT` offset `8`), dynamic states `[VIEWPORT_WITH_COUNT, SCISSOR_WITH_COUNT, PRIMITIVE_TOPOLOGY, CULL_MODE, FRONT_FACE]` (`[D2]` da revisão `0.6c2`), e destrói os `VkShaderModule` imediatamente após `vkCreateGraphicsPipelines`.
       - `UploadBuffer`: valida `offset_bytes + data.len() <= entry.size_bytes`, aloca/reutiliza staging buffer `HOST_VISIBLE | HOST_COHERENT` para o quadro, copia bytes no mapeamento host, grava `vkCmdCopyBuffer` + `vkCmdPipelineBarrier` (`TRANSFER_WRITE -> VERTEX_ATTRIBUTE_READ`).
       - `BeginDynamicRendering`: transita `target` para `COLOR_ATTACHMENT_OPTIMAL`, chama `vkCmdBeginRendering` (`CLEAR` com `clear_color` ou `LOAD`, `STORE`).
       - `DrawQuad`: aplica `DrawBindMask` (`vkCmdBindPipeline`, `vkCmdBindVertexBuffers`, e quando `emit_dynamic_state`: `vkCmdSetViewportWithCount`, `vkCmdSetScissorWithCount`, `vkCmdSetPrimitiveTopology(TRIANGLE_LIST)`, `vkCmdSetCullMode(NONE)`, `vkCmdSetFrontFace(COUNTER_CLOCKWISE)`), chama `vkCmdDraw(vertex_count, 1, 0, 0)`.
       - `EndDynamicRendering`: chama `vkCmdEndRendering`.
       - `Present(pkt)`:
         - Valida `pkt.transform == PresentTransform::Identity`, `pkt.swapchain_format == PixelFormat::Rgba8Unorm`, e `guest_rect` dentro das dimensões reais do `ImageHandle` alvo e `<= i32::MAX` (`[D1]` da revisão `0.6c2`)!
         - Garante `VkSwapchainKHR` ativo em `(pkt.swapchain_width, pkt.swapchain_height, pkt.swapchain_format)` sobre `VK_EXT_headless_surface` (usando cópia local de `SwapchainHookState` antes de `vkCreateSwapchainKHR` para atomicidade em erro — `[D3]` da revisão `0.6c2`!; se redimensionar, chama `suspend()` + `begin_resize()` passando `old_swapchain` e destruindo o antigo após criação!).
         - `vkAcquireNextImageKHR` (sinalizando `image_available`) + `swapchain_hook.record_acquire()`.
         - Transita `target` para `TRANSFER_SRC_OPTIMAL` e `swapchain_image` para `TRANSFER_DST_OPTIMAL`; grava `vkCmdCopyImage` (ou `vkCmdBlitImage` quando crop/escala diferir) de `target` para `swapchain_image`, E `vkCmdCopyImageToBuffer` de `target` (região `guest_rect`) para `readback_buffer` (`HOST_VISIBLE | HOST_COHERENT`, tamanho exato `guest_rect.width * guest_rect.height * 4`), mais barreira `TRANSFER_WRITE -> HOST_READ`!
         - Transita `swapchain_image` para `PRESENT_SRC_KHR`.
         - Valida `next_fence = recorder.prepare_submit()?`, fecha `vkEndCommandBuffer`, submete `vkQueueSubmit` com `VkTimelineSemaphoreSubmitInfo` (esperando `image_available` em `TRANSFER`, sinalizando `timeline = next_fence` e `render_finished`), comita `recorder.finish_and_advance_fence()?`, executa `vkQueuePresentKHR` esperando `render_finished` (`swapchain_hook.record_present()`), e faz **espera nomeada** `vkWaitSemaphores(timeline, next_fence)` (ZERO `vkDeviceWaitIdle` no caminho do quadro!).
         - Mapeia `readback_buffer` (invalidando se não-coherent ou usando `HOST_COHERENT`), copia `rgba_bytes`, calcula `Xxh3Hash128::of(&rgba_bytes)`, chama `context.assert_no_validation_errors()?`, libera staging buffers do quadro e devolve `RenderedFrame`!
    - Qualquer erro no meio chama `recorder.abort_recording()` (e `vkDeviceWaitIdle` se um submit/acquire já tiver entrado) mantendo o renderer em estado consistente.
  - Helper de alto nível `render_replay_outcome(&mut self, outcome: &ReplayOutcome) -> Result<HeadlessRenderSummary, VkBackendError>` (consumido diretamente pelo `viberden-cli` no `0.6e`!).
- **Regras `unsafe` inegociáveis (`Cargo.toml`):**
  - Cada bloco `unsafe` contém **exatamente 1 operação `unsafe`** (`clippy::multiple_unsafe_ops_per_block = "deny"`) com comentário `// SAFETY:` nomeando o handle vivo, lifetimes de ponteiros/slices e pré-condições Vulkan (`clippy::undocumented_unsafe_blocks = "deny"`).
  - Nenhum `panic!`/`unwrap()`/`expect()` em código de produção (inclusive no callback `extern "system"` do debug messenger!).

---

## 4. Dono, thread e tempo de vida

- `VkHeadlessContext` e `VkHeadlessRenderer` pertencem exclusivamente à GPU Reference Thread (não
  implementam `Sync`; zero globais mutáveis).
- Todo recurso Vulkan pertence a `VkHeadlessRenderer` ou `VkHeadlessContext` com ordem de `Drop`
  determinística (`VkHeadlessRenderer` libera todos os filhos do `VkDevice` antes de `Drop` de
  `VkHeadlessContext` destruir o `VkDevice` e `VkInstance`).
- O callback `extern "system"` do `VK_EXT_debug_utils` só acessa `ValidationSink` via `Arc` vivo
  além de `vkDestroyInstance`.

---

## 5. O que NÃO muda

- Não altera nenhum crate da Camada 1 (`types`, `policy`, `session`, `control`, `memory-model`,
  `gpu-core`) nem os módulos puros já aprovados de `viberden-gpu-vk` (`device_policy.rs`,
  `seams.rs`, `recorder.rs`).
- Não cria `viberden-cli` nem liga o estágio 5 do `xtask` ainda (ficam no `0.6e`).

---

## 6. Testes, mutação e critério de parada

- Em **cada** sub-lote (`0.6d1` e `0.6d2` separadamente):
  - `cargo xtask check` verde (`clippy -D warnings`, `-F unsafe_code` nos 7 crates puros, testes reais rodando no llvmpipe com `VK_LAYER_KHRONOS_validation`, 0 falhas, 0 ignorados).
  - `cargo xtask check --mutants --mutants-base <base>` com `caught > 0`, `missed == 0`, `timeout == 0` (ou registrar justificativa se `context.rs`/`headless.rs` tiverem mutantes de teardown FFI não testáveis por unidade — preferência é cobrir todos ou testar sem `exclude_globs`!).
- Testes obrigatórios:
  - `0.6d1`: `validate_spirv_words` + validação real de `QUAD_VERT_SPV` e `QUAD_FRAG_SPV` via `spirv-val --target-env vulkan1.3`; abertura + teardown limpo de `VkHeadlessContext` com `require_validation = true` sobre llvmpipe (`VK_EXT_headless_surface` + `VK_LAYER_KHRONOS_validation`), confirmando `policy.validation_enabled == true`, `quirks` populados, `assert_no_validation_errors().is_ok()`, e rejeição fail-closed de extensão inexistente.
  - `0.6d2`: execução real no llvmpipe + `VK_LAYER_KHRONOS_validation` de `build_synthetic_clear_quad_trace(3, 64, 64)` -> `TraceReplaySession::replay_document_from(..., record_from = 2)` -> `VkHeadlessRenderer`:
    1. Prova `3` quadros renderizados com `validation_errors == 0`, `fence_seq` monotônico `1, 2, 3`, `swapchain_hook.present_count() == 3`;
    2. Confirma pixels RGBA reais (pixel de fundo bate com `clear_color` do quadro, pixel central do quad bate com a cor interpolada do quad, e os 3 quadros têm hashes `Xxh3Hash128` distintos entre si!);
    3. Re-codifica/re-decodifica o trace regravado `B` em `Lz4Chunks`, reexecuta e renderiza `B` num novo `VkHeadlessRenderer` zerado, e **prova `B.frames[0].pixel_hash == A.frames[1].pixel_hash` e `B.frames[1].pixel_hash == A.frames[2].pixel_hash` com 0 erros de Validation Layers!**
    4. Testa também frame clear-only, multi-draw com `UploadBuffer` fora de pass, resize de swapchain no meio da sessão, e erro fail-closed em handle desconhecido / `guest_rect` fora do alvo.
- **Pare se:** qualquer `unsafe` violar 1-op-por-bloco ou `// SAFETY:`, Validation Layers reportarem qualquer erro/leak no teardown, ou `0.6d1` passar de ~520 LOC / `0.6d2` passar de ~620 LOC só-código.
