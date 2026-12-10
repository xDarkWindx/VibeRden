# Lote 0.6c (fatiado em `0.6c1` + `0.6c2`) — Contratos puros de `viberden-gpu-vk`

**Classe:** Contrato (`docs/roles/orchestrator.md` §1) — cria o crate da Camada 2
`viberden-gpu-vk` (`layer = "unsafe-island"`) com os contratos puros (todos levando
`#![forbid(unsafe_code)]` no módulo) testáveis sem driver Vulkan que alimentarão a ilha `unsafe`
do `0.6d`.

Em resposta ao `[B7]` da revisão de desenho, o escopo fica fatiado **antes de codar** em dois
sub-lotes independentes, verdes, mutados e revisados separadamente na `dev`:
- **`0.6c1`** (`≤ ~430` LOC só-código incluindo `lib.rs`): esqueleto do crate `viberden-gpu-vk`,
  `VkBackendError` completo (`lib.rs`) e `device_policy.rs` (`VulkanApiVersion`, `DriverId`,
  `DeviceType`, `DriverVersion`, `DeviceFeatureBits`, `DeviceFacts`, `DeviceCaps`, `DRIVER_QUIRKS`,
  `evaluate_device_policy` e `evaluate_device_policy_with_quirks`).
- **`0.6c2`** (`≤ ~430` LOC só-código): `seams.rs` (`VkExtensionRequests`, `validate_swapchain_format`,
  `SwapchainHookState`) e `recorder.rs` (`RecorderState` dono único do `VkCommandBuffer` com
  `emitted_dynamic_extent`, `RecordedAction<'a>` sem cópia, `prepare_submit`/`finish_and_advance_fence`/`abort_recording`
  e guardas VUID completos).

---

## 1. Superfície declarada (por sub-lote)

### Sub-lote `0.6c1` (`≤ ~430` LOC só-código de produção, incluindo `lib.rs`)
Arquivos:
- `docs/tasks/lote-0.6c.md` (este desenho; `git rm` ao encerrar `0.6c2`)
- `Cargo.toml` + `Cargo.lock` (adiciona membro `crates/viberden-gpu-vk`; `ash` só entra no `0.6d` junto ao primeiro consumidor `unsafe`)
- `crates/viberden-gpu-vk/Cargo.toml` (`layer = "unsafe-island"`, `[lints] workspace = true`, deps internas: `viberden-types`, `viberden-gpu-core`)
- `crates/viberden-gpu-vk/src/lib.rs` (expõe `VkBackendError` + `pub mod device_policy;` + re-exports; sem `#![forbid(unsafe_code)]` na raiz porque `0.6d` adicionará submódulos `unsafe`, mas zero `unsafe` no `lib.rs`)
- `crates/viberden-gpu-vk/src/device_policy.rs` (`#![forbid(unsafe_code)]`)

Itens `pub` do `0.6c1`:
- Raiz: `VkBackendError` (`Display` + `Error`, cobrindo `0.6c1`, `0.6c2` e `0.6d`: `MissingBaselineFeature`, `ValidationLayerUnavailable`, `ValidationError`, `VulkanApi`, `InvalidExtensionName`, `UnsupportedSwapchainFormat`, `SwapchainNotSuspended`, `SwapchainStateViolation`, `InvalidSwapchainExtent`, `RecorderStateViolation`, `UnsupportedPacket`, `FenceExhausted`, `UnknownResourceHandle`, `ReadbackError`)
- `device_policy::{VENDOR_NVIDIA, VENDOR_AMD, VENDOR_INTEL, VENDOR_QUALCOMM, VENDOR_ARM, VENDOR_MESA, VulkanApiVersion, DriverId, DeviceType, DriverVersion, DeviceFeatureBits, DeviceFacts, DeviceCaps, QuirkMatch, QuirkEffect, DriverQuirkSpec, QuirkLogEntry, DevicePolicy, DRIVER_QUIRKS, decode_driver_version, evaluate_device_policy, evaluate_device_policy_with_quirks}`

### Sub-lote `0.6c2` (`≤ ~430` LOC só-código de produção)
Arquivos:
- `crates/viberden-gpu-vk/src/lib.rs` (expõe `pub mod seams;`, `pub mod recorder;` + re-exports)
- `crates/viberden-gpu-vk/src/seams.rs` (`#![forbid(unsafe_code)]`)
- `crates/viberden-gpu-vk/src/recorder.rs` (`#![forbid(unsafe_code)]`)

Itens `pub` adicionais do `0.6c2`:
- `seams::{MAX_VK_EXTENSION_NAME_BYTES, VALIDATION_LAYER_NAME, BASELINE_INSTANCE_EXTENSIONS, HEADLESS_INSTANCE_EXTENSIONS, VALIDATION_INSTANCE_EXTENSIONS, BASELINE_DEVICE_EXTENSIONS, VkExtensionRequests, SwapchainHookPhase, SwapchainHookState, validate_swapchain_format}`
- `recorder::{OpenPassState, DrawBindMask, RecordedAction, RecorderState}`

---

## 2. Problema verificado

Antes de ligar `ash` e a ilha `unsafe` Vulkan headless no `0.6d`, `docs/architecture.md` (§8.1,
§8.2.1, §8.3, §8.6.2, §8.6.3, §15) exige três costuras puras verificáveis na nuvem contra
dispositivos sintéticos e sem GPU física:
1. Decodificação correta de versão de driver por fabricante/ID e tabela de quirks orientada a dados
   (`DeviceFacts -> DevicePolicy`) com 1 linha de log por quirk.
2. Costura de extensões Vulkan extensíveis (sem incluir extensões promovidas ao core 1.2/1.3) e
   máquina fail-closed de negociação/suspensão de swapchain.
3. `RecorderState` como dono único do `VkCommandBuffer` com reset automático, viewport/scissor por
   extensão de pass, commit em duas fases do `GpuFenceSeq`, recuperação por `abort_recording` e
   guardas VUID no ponto de consumo.

---

## 3. Mecanismo e contratos

### 3.1 `device_policy.rs` (`0.6c1` — fecha `[B1]`, `[B2]`, `[B7]`, `[D1]`–`[D4]`, `[D6]`)
- `VulkanApiVersion { variant: u32, major: u32, minor: u32, patch: u32 }`:
  - `from_vk_raw(raw: u32)`: `variant = raw >> 29`, `major = (raw >> 22) & 0x7F`, `minor = (raw >> 12) & 0x3FF`, `patch = raw & 0xFFF` (`VK_API_VERSION_*`).
  - `meets_baseline_1_3(self) -> bool`: exige `self.variant == 0 && (self.major, self.minor) >= (1, 3)` (rejeita Vulkan SC / variantes `!= 0`).
- `DriverId`: `NvidiaProprietary`, `AmdProprietary`, `AmdOpenSource`, `MesaRadv`, `MesaLlvmpipe`,
  `IntelProprietaryWindows`, `IntelOpenSourceMesa`, `QualcommProprietary`, `ArmProprietary`,
  `MesaTurnip`, `Unknown(u32)` com `from_vk_raw(u32)` (`VK_DRIVER_ID_*`: `1, 2, 3, 4, 5, 6, 8, 9, 13, 18`).
- `DeviceType`: `Other`, `IntegratedGpu`, `DiscreteGpu`, `VirtualGpu`, `Cpu`, com `from_vk_raw(u32)`
  (`0..=4` + fallback `Other`).
- `DriverVersion { major: u32, minor: u32, patch: u32, subpatch: u32 }` (`Ord`, `Display`):
  - `decode_driver_version(vendor_id: u32, driver_id: DriverId, raw: u32) -> DriverVersion`:
    - `DriverId::NvidiaProprietary` (ou `vendor_id == VENDOR_NVIDIA` com `Unknown`):
      `((raw >> 22) & 0x3FF, (raw >> 14) & 0xFF, (raw >> 6) & 0xFF, raw & 0x3F)`.
    - `DriverId::IntelProprietaryWindows`: `(raw >> 14, raw & 0x3FFF, 0, 0)`.
    - Demais drivers (`VK_MAKE_VERSION`, **10 bits de `major`**, sem máscara `0x7F` — preserva
      Qualcomm Adreno `major = 512`, Mesa `25.2.8`, AMDVLK `2.0.xxx`):
      `(raw >> 22, (raw >> 12) & 0x3FF, raw & 0xFFF, 0)`.
- `DeviceFeatureBits(u32)` (bitset compacto sem `clippy::struct_excessive_bools`, estilo
  `IntrusiveTools`):
  - Bits baseline/runtime: `DYNAMIC_RENDERING`, `EXTENDED_DYNAMIC_STATE`, `TIMELINE_SEMAPHORE`,
    `SYNCHRONIZATION2` (`[D6]`), `HEADLESS_SURFACE`, `SWAPCHAIN`, `DEBUG_UTILS`,
    `EXTERNAL_MEMORY_HOST`, `GRAPHICS_PIPELINE_LIBRARY`, `VALIDATION_LAYER_AVAILABLE`.
  - Bits que afetam código SPIR-V gerado (§8.3, `[D2]`): `BUFFER_DEVICE_ADDRESS`,
    `DESCRIPTOR_INDEXING`.
  - Máscara `SHADER_CACHE_MASK = BUFFER_DEVICE_ADDRESS | DESCRIPTOR_INDEXING`.
- `DeviceFacts`: snapshot puro (`device_name`, `vendor_id`, `device_id`, `device_type`,
  `api_version`, `driver_id`, `raw_driver_version`, `driver_name`, `driver_info`,
  `max_image_dimension_2d`, `max_color_attachments`, `features: DeviceFeatureBits`) — zero `bool`
  solto, zero `cfg(target_os)`!
- `DeviceCaps`: snapshot canônico derivado (`max_image_dimension_2d`, `max_color_attachments`,
  `features: DeviceFeatureBits` após efeitos de quirks como desabilitar GPL), com
  `shader_cache_caps_bits(&self) -> u64` expondo deterministicamente **exclusivamente** os bits de
  `features & SHADER_CACHE_MASK` (assim capacidades só de runtime como `HEADLESS_SURFACE` ou
  `GRAPHICS_PIPELINE_LIBRARY` nunca invalidam indevidamente o cache de shaders, `[D2]`).
- Tabela declarativa `DRIVER_QUIRKS: &[DriverQuirkSpec]` (`[B2]`, `[D3]`, `[D4]`):
  - `QuirkMatch`:
    - `ByDriverId { driver_id: DriverId, max_version_exclusive: Option<DriverVersion> }`
    - `ByVendorHardware { vendor_id: u32, device_id: Option<u32>, max_version_exclusive: Option<DriverVersion> }`
  - `QuirkEffect`: `MarkSoftwareRenderer | ForceStrictVbRebind | DisableGraphicsPipelineLibrary`.
  - Entradas iniciais em `DRIVER_QUIRKS` (sem limiares fictícios de AMD Adrenalin `26.0.0.0`; a
    lista concreta de quirks de driver proprietário fica aberta até medida real, §12):
    1. `llvmpipe_software_oracle`: `ByDriverId(MesaLlvmpipe, None)` → `MarkSoftwareRenderer` (evidência `architecture.md §8.2.1`).
    2. `nvidia_pre_535_disable_gpl`: `ByDriverId(NvidiaProprietary, Some(535.0.0.0))` → `DisableGraphicsPipelineLibrary` (evidência baseline GPL Vulkan 1.3).
  - Além dos quirks, `DeviceType::Cpu` também seta `is_software_renderer = true` (`[D3]`, cobre SwiftShader/llvmpipe).
  - `evaluate_device_policy(facts, require_headless, require_validation)` delega para
    `evaluate_device_policy_with_quirks(facts, DRIVER_QUIRKS, require_headless, require_validation)`
    (permitindo testar `ForceStrictVbRebind`, `ByVendorHardware { device_id }` e limites AMDVLK
    reais `2.0.xxx` sem inserir quirks fictícios em produção!).
  - Valida baseline fail-closed: `api_version.meets_baseline_1_3()`, `DYNAMIC_RENDERING`,
    `EXTENDED_DYNAMIC_STATE`, `TIMELINE_SEMAPHORE`, `SWAPCHAIN`, `max_image_dimension_2d >= MAX_TARGET_DIMENSION`,
    `max_color_attachments >= 1`, `require_headless => HEADLESS_SURFACE`, e
    `require_validation => VALIDATION_LAYER_AVAILABLE && DEBUG_UTILS` (`ValidationLayerUnavailable`).
  - Emite exatamente 1 `QuirkLogEntry` por quirk na tabela com `format_log_line()` (`[VkQuirk] name=... applied=true|false driver=... version=... evidence="..."`).

### 3.2 `seams.rs` (`0.6c2` — fecha `[B3]`, `[B6]`)
- Constantes explícitas Vulkan 1.3 (`[B3]`):
  - `MAX_VK_EXTENSION_NAME_BYTES: usize = 255` (`VK_MAX_EXTENSION_NAME_SIZE - 1`, excluindo `\0`)
  - `VALIDATION_LAYER_NAME: &str = "VK_LAYER_KHRONOS_validation"`
  - `BASELINE_INSTANCE_EXTENSIONS: &[&str] = &["VK_KHR_surface"]`
  - `HEADLESS_INSTANCE_EXTENSIONS: &[&str] = &["VK_EXT_headless_surface"]`
  - `VALIDATION_INSTANCE_EXTENSIONS: &[&str] = &["VK_EXT_debug_utils"]`
  - `BASELINE_DEVICE_EXTENSIONS: &[&str] = &["VK_KHR_swapchain"]` *(sem extensões promovidas ao core 1.2/1.3: `dynamicRendering` e `timelineSemaphore` entram via `VkPhysicalDeviceVulkan1{2,3}Features` no `0.6d`, e `extended_dynamic_state` é core 1.3)*
- `VkExtensionRequests`:
  - `for_session(headless: bool, validation: bool, extra_instance: &[&str], extra_device: &[&str]) -> Result<Self, VkBackendError>`:
    - Valida cada nome extra: `1..=255` bytes ASCII (`[A-Za-z0-9_]`), sem NUL/whitespace (`InvalidExtensionName`).
    - Deduplica em ordem determinística, inclui `layers: Vec<String>` (`VALIDATION_LAYER_NAME` quando `validation == true`).
- `validate_swapchain_format(format: PixelFormat, frame_gen_active: bool) -> Result<(), VkBackendError>`:
  - Aceita `Rgba8Unorm`, `Bgra8Unorm`, `Rgba8Srgb`, `A2B10G10R10Unorm`; rejeita `Rgb565Unorm`; aceita `Rgba16Float` apenas quando `!frame_gen_active` (§8.6.3).
- `SwapchainHookState` (tabela completa fail-closed, `[B6]`):
  - Fases (`SwapchainHookPhase`): `Detached`, `Active { format, width, height }`, `Suspended`.
  - `create(&mut self, format, width, height, frame_gen_active)`: exige `Detached` ou `Suspended` (rejeita `Active` com `SwapchainNotSuspended`), `width > 0 && height > 0` (`InvalidSwapchainExtent`), `validate_swapchain_format(...)`; vai para `Active`, incrementa `create_count`.
  - `suspend(&mut self)`: `Active -> Suspended` (incrementa `suspend_count`); idempotente em `Suspended` e `Detached` (não soma `suspend_count`).
  - `begin_resize(&mut self, format, width, height, frame_gen_active)`: rejeita `Active` (`SwapchainNotSuspended`), rejeita `Detached` (`SwapchainStateViolation`), valida extensão `> 0` e formato; vai para `Active`, incrementa `create_count`.
  - `detach(&mut self)`: rejeita `Active` (`SwapchainNotSuspended`); `Suspended -> Detached` (incrementa `detach_count`); idempotente em `Detached`.
  - `record_acquire(&mut self)` / `record_present(&mut self)`: exigem `Active` (rejeitam `Detached` e `Suspended` com `SwapchainStateViolation`); incrementam `acquire_count`/`present_count`.

### 3.3 `recorder.rs` (`0.6c2` — fecha `[B4]`, `[B5]`, `[D5]`)
- `RecorderState::new(caps: DeviceCaps, force_strict_vb_rebind: bool)`:
  - Guarda `max_image_dimension_2d` (de `caps`), `force_strict_vb_rebind`, `recording: bool`,
    `open_pass: Option<OpenPassState>`, `bound_pipeline: Option<PipelineHandle>`,
    `bound_vertex_buffer: Option<(BufferHandle, u64)>`,
    **`emitted_dynamic_extent: Option<(u32, u32)>`** (`[B4.1]`),
    `last_submitted_fence: GpuFenceSeq`, e contadores monotônicos (`submits`, `passes_recorded`,
    `draws_recorded`, `rebinds_after_reset`, `aborted_recordings`).
  - `rebinds_after_reset` conta o 1º draw que reemite pipeline/estado após um `begin()` posterior a
    pelo menos um submit ou abort (`has_prior_cb == true`), ou qualquer 1º draw pós-`begin()` —
    fixado explicitamente como **1º draw após qualquer `begin()`** (`bound_pipeline.is_none()`),
    documentado no doc comment (`[D5]`).
- `RecordedAction<'a>` (zero cópia no caminho quente, `[B4.2]`):
  - `CreateBuffer { handle: BufferHandle, size_bytes: u64, usage: BufferUsage }`
  - `CreateImage { handle: ImageHandle, width: u32, height: u32, format: PixelFormat }`
  - `CreatePipeline { handle: PipelineHandle, kind: PipelineKind }`
  - `UploadBuffer { buffer: BufferHandle, offset_bytes: u64, data: &'a [u8] }`
  - `BeginDynamicRendering { target: ImageHandle, width: u32, height: u32, clear_color: Option<[f32; 4]> }`
  - `DrawQuad { pipeline: PipelineHandle, vertex_buffer: BufferHandle, vertex_offset_bytes: u64, vertex_count: u32, binds: DrawBindMask }`
  - `EndDynamicRendering`
  - `Present(&'a PresentPacket)` *(preserva todos os 10 campos de `PresentPacket`!)*
- Validações fail-closed de VUID/overflow em `record_packet<'a>(&mut self, packet: &'a RenderPacket) -> Result<RecordedAction<'a>, VkBackendError>` (`[B4.3]`):
  - Exige `self.recording == true`.
  - `CreateBuffer`: fora de pass, `size_bytes > 0`.
  - `CreateImage`: fora de pass, `1..=max_image_dimension_2d` em `width`/`height`.
  - `CreatePipeline`: fora de pass.
  - `UploadBuffer`: fora de pass, `!data.is_empty()`, `offset_bytes.checked_add(data.len() as u64).is_some()`.
  - `BeginRenderPass`: `open_pass.is_none()`, `1..=max_image_dimension_2d` em `width`/`height`.
  - `DrawQuad`: `open_pass.is_some()`, `vertex_count > 0`, `late_indirect.is_none()` (`UnsupportedPacket`), `vertex_count * QUAD_VERTEX_STRIDE_BYTES` + `vertex_offset_bytes` sem overflow `u64`; `emit_dynamic_state = self.emitted_dynamic_extent != Some((pass.width, pass.height))` (`[B4.1]`), atualiza `emitted_dynamic_extent = Some((pass.width, pass.height))`.
  - `EndRenderPass`: `open_pass.is_some()`.
  - `Present(pkt)`: `open_pass.is_none()`, `pkt.swapchain_width > 0 && pkt.swapchain_height > 0`, `pkt.guest_rect.width > 0 && pkt.guest_rect.height > 0`.
  - `TemporalUpscale(_)`: `UnsupportedPacket("TemporalUpscale")`.
- Ciclo de vida em duas fases + recuperação (`[B5]`):
  - `begin(&mut self)`: exige `!recording`; zera `open_pass`, `bound_pipeline`, `bound_vertex_buffer`, `emitted_dynamic_extent`; marca `recording = true`.
  - `prepare_submit(&self) -> Result<GpuFenceSeq, VkBackendError>`: valida `recording && open_pass.is_none()` e retorna `last_submitted_fence.checked_next().ok_or(FenceExhausted)` **sem mutar estado** (entrega o valor alvo ao `vkQueueSubmit` no `0.6d`!).
  - `finish_and_advance_fence(&mut self) -> Result<GpuFenceSeq, VkBackendError>`: executa `prepare_submit()`, comita `last_submitted_fence = next`, reseta `recording = false`, `open_pass = None`, `bound_pipeline = None`, `bound_vertex_buffer = None`, `emitted_dynamic_extent = None`, incrementa `submits`, retorna `next`.
  - `abort_recording(&mut self)`: se `recording`, zera `recording`, `open_pass`, binds e `emitted_dynamic_extent` sem avançar `last_submitted_fence` e incrementa `aborted_recordings`; no-op se `!recording`.

---

## 4. Dono, thread e tempo de vida

- Todos os módulos de `0.6c1` e `0.6c2` carregam `#![forbid(unsafe_code)]`, sem globais mutáveis,
  sem `std::env::var`, sem handles Vulkan crus.
- `RecorderState` e `SwapchainHookState` pertencem exclusivamente à GPU Reference Thread;
  `DevicePolicy`/`DeviceCaps` são snapshots imutáveis criados na inicialização do dispositivo.

---

## 5. O que NÃO muda

- Não adiciona `ash` nem blocos `unsafe` (ficam no `0.6d`).
- Não altera crates da Camada 1 nem `xtask`.
- Não cria `viberden-cli` (`0.6e`).

---

## 6. Testes, mutação e critério de parada

- Em **cada** sub-lote (`0.6c1` e `0.6c2` separadamente):
  - `cargo xtask check` verde (`clippy -D warnings`, `-F unsafe_code` nos 7 crates puros, 0 regressões + novos testes em `viberden-gpu-vk`).
  - `cargo xtask check --mutants --mutants-base <base>` com `caught > 0`, `missed == 0`, `timeout == 0`.
- Testes obrigatórios:
  - `0.6c1`: `VulkanApiVersion` (`variant == 0` vs `variant != 0` rejeitado, `1.2` vs `1.3` vs `1.4`); `decode_driver_version` (NVIDIA `610.88.0.0`, Intel Windows, Mesa `25.2.8`, **Qualcomm Adreno `major = 512`**, AMDVLK `2.0.317`); `evaluate_device_policy` + `evaluate_device_policy_with_quirks` (NVIDIA pré-535 vs pós-535, llvmpipe + `DeviceType::Cpu`, AMDVLK `2.0.xxx` via tabela de teste, `ByVendorHardware` com `device_id`, 1 linha de log por quirk); rejeição de cada requisito baseline + `headless_surface` + `validation_layer_available`/`debug_utils`; `shader_cache_caps_bits()` reagindo apenas a `SHADER_CACHE_MASK` e invariante a bits só-runtime.
  - `0.6c2`: `VkExtensionRequests` (constantes baseline sem promoções core 1.2/1.3, dedup, rejeição de nome `> 255` B ou inválido, `VALIDATION_LAYER_NAME`); `validate_swapchain_format` (SDR/HDR10/`Rgb565Unorm`/`Rgba16Float` com e sem `FrameGen`); `SwapchainHookState` (todas as transições válidas e inválidas, `suspend()` obrigatório, extensão zero); `RecorderState` (dois passes `64×64` → `128×128` no mesmo CB reemitindo `emit_dynamic_state`, todos os guardas VUID de `Create*`/`UploadBuffer`/`DrawQuad`/`Present`, `prepare_submit` não-mutante + `finish_and_advance_fence` + `abort_recording` preservando `GpuFenceSeq`, `force_strict_vb_rebind`, e `FenceExhausted`).
- **Pare se:** `0.6c1` ou `0.6c2` exceder o teto de produção declarado na §1 (`≤ ~450` LOC só-código cada).
