# Desenho de Contrato (Delta 1): `#158 D-Δ14-1` — Suporte exato a Z24 (`0x14`/`0x16`) sem `VK_FORMAT_D24_UNORM_S8_UINT` nativo

- **Classe:** `Contrato` (toca `pub` em `viberden-shader::TranslateConfig`, `pub` em `viberden-gpu-vk::{Maxwell3dDeviceLimits, Maxwell3dPipelineKey, Maxwell3dVkSession, VkMaxwell3dSink}`, consultas `unsafe` em `VkHeadlessContext`, e chave de cache de shader/pipeline).
- **Evidência física (`medido` na AMD Radeon RX 9070 XT, driver `26.11.2 LLPC`):**
  - `vulkaninfo` confirma apenas `D16_UNORM`, `D16_UNORM_S8_UINT`, `D32_SFLOAT` e `D32_SFLOAT_S8_UINT` (`VK_FORMAT_D24_UNORM_S8_UINT` ausente).
  - `viberden.ps1 gate -Gpu amd` em `dev` (`c759cc7`) falha em 5 testes Z24 (`maxwell3d_zeta_d24_unsupported_on_device` / `maxwell3d_depth_d24_format_unsupported`).

---

## 1. Objetivo e invariantes

Fechar `#158 D-Δ14-1` preservando **semântica exata de 24-bit UNORM no modo `exact`** na porta de dois fabricantes (NVIDIA + AMD):
1. **NVIDIA / dispositivos com `VK_FORMAT_D24_UNORM_S8_UINT` nativo:** comportamento 100% inalterado (`emulated_d24_via_d32 == false`, `quantize_frag_depth_unorm24 == false`, zero custo adicional).
2. **AMD RDNA / dispositivos sem `VK_FORMAT_D24_UNORM_S8_UINT` nativo:** usa `VK_FORMAT_D32_SFLOAT_S8_UINT` como armazenamento físico do attachment de depth-stencil, mantendo o formato lógico `MaxwellDepthFormat::D24UnormS8Uint`, com:
   - biijeção monotônica estrita dos $2^{24}$ valores (`0..=0x00FF_FFFF`) entre `u24` e `f32`,
   - quantização 24-bit UNORM no Fragment Shader (`BuiltIn FragDepth` + `ExecutionMode DepthReplacing` + `OpDecorate NoContraction` + sanitização bitwise de não-finitos),
   - quantização 24-bit UNORM no `clear_target_typed` (`AttachmentLoadOp::CLEAR`),
   - observabilidade explícita sem silêncio: contador `d24_emulated_via_d32_count`, predicado `is_d24_emulated_via_d32` e log estruturado no estilo `VkHeadlessContext::quirk_logs()` em `Maxwell3dVkSession` e `VkMaxwell3dSink`.
3. **Sem `D24_UNORM_S8_UINT` nem `D32_SFLOAT_S8_UINT`:** falha fechado com `VkBackendError::UnsupportedDeviceFeature("maxwell3d_depth_d24_format_unsupported")` → `GpuExecError::UnsupportedOp { op: "maxwell3d_zeta_d24_unsupported_on_device" }`.
4. **Sem novas threads, locks ou relaxamento de política:** o suporte de formatos é sondado uma única vez na criação de `VkHeadlessContext` (imutável), propagado para `Maxwell3dDeviceLimits` e compartilhado por `MaxwellDepthTarget`, `PipelineCompilePool`, `compute_pipeline_key` e `compile_maxwell_pipeline_unlocked`.

---

## 2. Matemática da biijeção `u24 ↔ f32` (zero `OpFDiv`, `NoContraction` obrigatório)

Em Vulkan SPIR-V, `OpFDiv` permite até 2,5 ULP de erro. CPU (`maxwell_3d_state.rs`) e SPIR-V (`viberden-shader`) executam a mesma fórmula baseada em $\frac{1}{2^{24}-1} = 2^{-24} + 2^{-48} + \cdots$:

```rust
const POW2_NEG24: f32 = f32::from_bits(0x3380_0000); // 2^-24 exato
const Z24_MAX_F32: f32 = 16_777_215.0;               // 2^24 - 1 exato em f32

// u24 -> f32 (com #[expect(clippy::cast_precision_loss, reason = "24-bit integer fits exactly in IEEE-754 f32 significand")]):
let n_f = (z24 & 0x00FF_FFFF) as f32;
let t = n_f * POW2_NEG24;         // exato (0.0 ULP)
let t2 = t * POW2_NEG24;          // exato (0.0 ULP)
let q = t + t2;                   // 0.5 ULP IEEE-754; FMA(t, 2^-24, t) == t + t2 bit a bit

// f32 -> u24 (CPU e GPU):
// 1) Se não-finito ((bits & 0x7FFF_FFFF) >= 0x7F80_0000) -> 0.0 (imune a nnan/fast-math; alinha NaN e ±Inf entre CPU e GPU).
// 2) clamped = z.clamp(0.0, 1.0)
// 3) n = (clamped * Z24_MAX_F32).round_ties_even() (GLSL.std.450 RoundEven)
// 4) u32 em 0..=0x00FF_FFFF
```

- **Guarda crítica contra reassociação (`[B2]`):** sem `OpDecorate %id NoContraction` (`42`), compiladores com `reassoc` (AMD LLPC) podem fatorar `t + (t * 2^-24)` em `t * (1.0 + 2^-24) == t`, corrompendo 16.777.191 valores (incluindo `0xFF_FFFF -> 0xFF_FFFE`). Por isso, **todos** os resultados intermediários (`%scaled`, `%t`, `%t2`, `%q`) recebem `OpDecorate %id NoContraction`.
- **Propriedade nos $2^{24}$ valores (`verificado`):** `non_mono == 0`, `fail_even == 0`, `fma_diff == 0`, `z24_to_f32(0) == 0.0`, `z24_to_f32(0x0080_0000) == 0.5`, `z24_to_f32(0x00FF_FFFF) == 1.0`. Nas 24 potências de 2 ($n = 2^k$), `z24_to_f32(2^k) = 2^{k-24}` fica 0,5 ULP abaixo de `rn(2^k / (2^24 - 1))`, preservando ordenação estrita e `clear(0.5)`/`bounds=[0.5, 0.5]`.

---

## 3. Alterações por crate e contrato

### 3.1 `viberden-shader` (Camada 1, `#![forbid(unsafe_code)]`)

1. **`crates/viberden-shader/src/contract.rs`:**
   - Adicionar `pub quantize_frag_depth_unorm24: bool` (default `false`) em `TranslateConfig`.
   - Em `ShaderCacheKey::compute_for_config` para `ShaderStage::Fragment`: empacotar flags booleanas de Fragment em máscara sem colisão (`bit 0 = invert_point_coord_y`, `bit 1 = quantize_frag_depth_unorm24`); só escreve `write_u64(frag_flags)` quando `frag_flags != 0` (preserva hashes padrão e separa os 4 pares `(false,false)`, `(true,false)`, `(false,true)`, `(true,true)`).
2. **`crates/viberden-shader/src/backend/spirv/emit.rs`:**
   - Adicionar constantes SPIR-V: `EXEC_MODE_DEPTH_REPLACING = 12`, `DEC_NO_CONTRACTION = 42`, `BUILTIN_FRAG_DEPTH = 22`, e `VarKey::OutputFragDepth`.
   - **Reusar `VarKey::InputPosition` existente** (`emit.rs:193,740-748`, já decorado com `BuiltIn FragCoord`) — nunca criar uma segunda `OpVariable` de `BuiltIn FragCoord` (`[B3]`).
   - Quando `stage == ShaderStage::Fragment && config.quantize_frag_depth_unorm24`:
     - Emitir `OpExecutionMode %main DepthReplacing`.
     - Declarar `VarKey::OutputFragDepth` (`OpVariable %ptr_out_f32 Output`, `BuiltIn FragDepth`) e `VarKey::InputPosition` (`BuiltIn FragCoord`).
     - Emitir o prólogo via função auxiliar dedicada (respeitando `clippy::too_many_lines = 150`) em `blk_idx == 0` **estritamente após `local_decls`** (todos os `OpVariable` Function permanecem logo após o primeiro `OpLabel`, SPIR-V §2.16.1):
       1. Carregar `gl_FragCoord.z` (componente 2 de `VarKey::InputPosition`).
       2. Sanitização bitwise inteira de não-finitos: `bits = OpBitcast<u32>(z)`, `abs_bits = OpBitwiseAnd(bits, 0x7FFF_FFFF)`, `is_non_finite = OpUGreaterThanEqual(abs_bits, 0x7F80_0000)`, `finite_z = OpSelect(is_non_finite, 0.0, z)` (imune a `nnan`; alinha `NaN` e `±Inf` com CPU `f32_to_z24`).
       3. `clamped = GLSL_FMIN(GLSL_FMAX(finite_z, 0.0), 1.0)` (operandos garantidos finitos → sem UB em `FMin`/`FMax`).
       4. `%scaled = OpFMul(clamped, 16_777_215.0)` + `OpDecorate %scaled NoContraction`.
       5. `%n = GLSL_ROUND_EVEN(%scaled)`.
       6. `%t = OpFMul(%n, 2^-24)` + `OpDecorate %t NoContraction`.
       7. `%t2 = OpFMul(%t, 2^-24)` + `OpDecorate %t2 NoContraction`.
       8. `%q = OpFAdd(%t, %t2)` + `OpDecorate %q NoContraction`.
       9. `OpStore %frag_depth %q`.
   - **Invariantes para futuras waves (`[D1]`/`[D2]`):**
     - Ao integrar `omap_depth` da Wave 19A, se o Fragment escrever `AttrId::FragDepth`, quantizar o valor em `emit_store_attr_inst` com o mesmo helper e omitir o prólogo de `FragCoord.z`.
     - Ao integrar `polygon offset` (`depthBiasEnable`) da Wave 19A, registrar guarda explícita quando `emulated_d24_via_d32 && depth_bias_enable` (pois Vulkan 1.3 descarta depth bias fixed-function quando `FragDepth` é escrito).
     - Caso `EarlyFragmentTests` seja adicionado no futuro, suprimi-lo quando `quantize_frag_depth_unorm24 == true`.

### 3.2 `viberden-gpu-vk` (Camada 2)

1. **`crates/viberden-gpu-vk/src/context.rs` (`[B1]`/`[D4]`):**
   - Sondar uma única vez na criação de `VkHeadlessContext` o suporte de `VK_FORMAT_D24_UNORM_S8_UINT` e `VK_FORMAT_D32_SFLOAT_S8_UINT` para `DEPTH_STENCIL_ATTACHMENT | TRANSFER_SRC | TRANSFER_DST` (dois blocos `unsafe` separados com `// SAFETY:` ou helper único respeitando `multiple_unsafe_ops_per_block = "deny"`).
   - Armazenar `d24_unorm_s8_supported: bool` e `d32_sfloat_s8_supported: bool` em `VkHeadlessContext`, com getters `pub(crate) fn d24_unorm_s8_supported(&self) -> bool` e `pub(crate) fn d32_sfloat_s8_supported(&self) -> bool`.
   - Adicionar construtor `#[cfg(test)] pub(crate) fn new_with_d24_unorm_s8(config: &VkHeadlessConfig, allow_d24: bool) -> Res<Self>` (seguindo exatamente o padrão de `new_with_depth_bounds` em `context.rs:536-549`) para que testes em NVIDIA exercitem o caminho completo (`MaxwellDepthTarget`, `reconfigure_targets`, `PipelineCompilePool`, `VkMaxwell3dSink`) com `d24_unorm_s8_supported = false`.
2. **`crates/viberden-gpu-vk/src/maxwell_3d_state.rs`:**
   - Função pura `pub(crate) fn resolve_host_depth_vk_format(requested: MaxwellDepthFormat, d24_supported: bool, d32_supported: bool) -> Res<(vk::Format, bool)>`:
     - `D32SfloatS8Uint`: se `d32_supported` → `Ok((D32_SFLOAT_S8_UINT, false))`, senão `Err(UnsupportedDeviceFeature("maxwell3d_depth_d32_format_unsupported"))`.
     - `D24UnormS8Uint`: se `d24_supported` → `Ok((D24_UNORM_S8_UINT, false))`; senão se `d32_supported` → `Ok((D32_SFLOAT_S8_UINT, true))`; senão `Err(UnsupportedDeviceFeature("maxwell3d_depth_d24_format_unsupported"))`.
   - Funções puras `pub(crate) fn z24_to_f32(word: u32) -> f32` e `pub(crate) fn f32_to_z24(depth: f32) -> u32` (reutilizadas por `maxwell_3d.rs` e `maxwell_3d_sink.rs`, com `#[expect(clippy::cast_precision_loss, ...)]`).
   - Em `MaxwellDepthTarget`: armazenar `format: MaxwellDepthFormat` (lógico), `vk_format: vk::Format` (físico) e `emulated_d24_via_d32: bool`.
   - `MaxwellDepthTarget::create` consome `ctx.d24_unorm_s8_supported()` / `ctx.d32_sfloat_s8_supported()` via `resolve_host_depth_vk_format` (nunca reconsulta Vulkan bypassando o override do contexto).
3. **`crates/viberden-gpu-vk/src/maxwell_3d.rs` e `maxwell_3d_pool.rs` (`[B1]`/`[B4]`/`[B5]`):**
   - Em `Maxwell3dDeviceLimits` (com `#[expect(clippy::struct_excessive_bools, ...)]` ou struct `DepthFormatSupport { d24_unorm_s8: bool, d32_sfloat_s8: bool }`): propagar `d24_unorm_s8_supported` e `d32_sfloat_s8_supported` de `VkHeadlessContext::from_context`.
   - Função pura única `resolve_pipeline_depth_contract(depth_format, limits, depth_state, rasterizer_state) -> Res<(vk::Format, bool, bool)>` retornando `(depth_vk_format, depth_emulated_via_d32, quantize_frag_depth_unorm24)` onde `quantize_frag_depth_unorm24 = depth_emulated_via_d32 && (depth_state.test_enable || depth_state.write_enable) && !rasterizer_state.rasterizer_discard_enable`.
   - Usada de forma idêntica por **`compute_pipeline_key`**, **`compile_maxwell_pipeline_unlocked`** (`CompilePipelineInputs`), **`PipelineCompilePool::prefetch`** e **`PipelineCompilePool::worker_loop`**.
   - Em `Maxwell3dPipelineKey` (`pub`, sem expor `ash::vk::Format`): adicionar `pub depth_emulated_via_d32: bool`, garantindo ausência de colisão entre D24 nativo e D24 emulado sobre D32 mesmo em draws stencil-only (`test_enable=false, write_enable=false`).
   - **Observabilidade estruturada sem `tracing` (`[B4]`):**
     - `Maxwell3dVkSession` mantém `d24_emulated_via_d32_count: u64` e `depth_fallback_logs: Vec<String>` (linha canônica `[VkDepthFallback] logical=D24UnormS8Uint physical=D32_SFLOAT_S8_UINT reason=d24_unorm_s8_unsupported`, seguindo o formato de `VkHeadlessContext::quirk_logs()`), gravada sempre que `MaxwellDepthTarget::create` entra no caminho emulado (`new` e `reconfigure_targets`).
     - Getters `pub fn is_d24_emulated_via_d32(&self) -> bool`, `pub fn d24_emulated_via_d32_count(&self) -> u64`, `pub fn depth_fallback_logs(&self) -> &[String]`.
   - **`clear_target_typed` (`[B5]`):** quando `clear_depth` está presente e `depth_target.emulated_d24_via_d32 == true`, validar `validate_clear_depth(depth)` primeiro e então quantizar para `z24_to_f32(f32_to_z24(depth))` no `vk::ClearDepthStencilValue` usado pelo `vk::AttachmentLoadOp::CLEAR` em `RenderingAttachmentInfo`.
   - **`upload_depth_target_u24` / `readback_depth_u24` (`[B5]`):**
     - Validar `format == MaxwellDepthFormat::D24UnormS8Uint` (`depth_format_mismatch`) e `actual_u64 == expected_u64` (`depth_upload_size_mismatch`) **antes** de qualquer transformação em `as_chunks::<4>()`, impedindo truncamento silencioso de buffers com resto `1..3` bytes.
     - No caminho emulado: `upload_depth_target_u24` converte cada word LE via `z24_to_f32` em `f32` LE; `readback_depth_u24` converte cada `f32` LE via `f32_to_z24` em word `u32` LE (byte alto `0`).
4. **`crates/viberden-gpu-vk/src/maxwell_3d_sink.rs` (`[B4]`/`[D5]`):**
   - Reutilizar `f32_to_z24` de `maxwell_3d_state.rs` (alinhando clear em RAM com `round_ties_even`).
   - Espelhar `d24_emulated_via_d32_count: Arc<AtomicU64>` e `d24_emulated_via_d32: Arc<AtomicBool>` em `VkMaxwell3dSink` (atualizados em `WorkerState::ensure_session`, mesmo padrão de `depth_reconfigure_count`) + getters `pub fn d24_emulated_via_d32_count(&self) -> u64` e `pub fn is_d24_emulated_via_d32(&self) -> bool`, além de incluir `depth_fallback_logs` no relatório/observabilidade do sink.
   - Construtor `#[cfg(test)] pub(crate) fn new_with_d24_unorm_s8(config: VkMaxwell3dSinkConfig, allow_d24: bool) -> Self` repassando `allow_d24` ao `VkHeadlessContext` para cobertura E2E do modo emulado também na NVIDIA.

---

## 4. Plano de verificação

1. **Testes unitários puros (`viberden-shader`):**
   - `ShaderCacheKey::compute_for_config`: os 4 pares `(invert_point_coord_y, quantize_frag_depth_unorm24)` geram 4 chaves distintas em Fragment e não alteram Vertex/Compute.
   - Emissor SPIR-V + `spirv-val`:
     - Fragment com `quantize_frag_depth_unorm24 = true` combinando leitura de `AttrId::Position(0)`/`Position(2)` + `program.locals` não-vazio + `Inst::Discard` (`OpKill`): valida **1 única** `OpVariable` com `BuiltIn FragCoord`, todos os `OpVariable` Function antes do prólogo, `ExecutionMode DepthReplacing`, `BuiltIn FragDepth`, sanitização bitwise `>= 0x7F80_0000`, `GLSL_ROUND_EVEN`, `OpDecorate NoContraction` (`42`) sobre `%scaled`, `%t`, `%t2` e `%q`, e ausência total quando `false`.
2. **Testes unitários puros (`viberden-gpu-vk`):**
   - `resolve_host_depth_vk_format` nas 4 combinações `(d24_supported, d32_supported)` para `D32` e `D24`.
   - `z24_to_f32` / `f32_to_z24`: bordas, `NaN`, `±Inf`, `<0`, `>1`, monotonicidade estrita e round-trip exato (amostra densa + varredura completa).
   - `compute_pipeline_key`: `k32 != k24_native`, `k32 != k24_emulated`, `k24_native != k24_emulated` inclusive com `test_enable=false, write_enable=false` (stencil-only), e `quantize_frag_depth_unorm24` desligado sob `rasterizer_discard_enable = true`.
   - `upload_depth_target_u24` rejeita `expected + 1` bytes com `depth_upload_size_mismatch` em modo emulado (sem truncamento silencioso).
3. **Testes GPU reais na AMD RX 9070 XT (e modo `allow_d24 = false` na NVIDIA):**
   - Os 5 testes Z24 existentes passam com `validation_errors == 0`, `validation_warnings == 0`:
     - `rtx_w14_delta_depth_format_pipeline_key_and_upload_readback_guards`
     - `rtx_w14_delta_b1_z24_equal_and_less_precision`
     - `rtx_w14_delta_b1_z24_quantization_edges_preserve_stencil`
     - `rtx_w14_stencil_clear_two_sided_ops_masks_and_formats`
     - `rtx_w15_c1_color_clear_preserves_active_d24_depth_target`
   - Novo teste E2E em modo emulado (`allow_d24 = false`):
     - `prefetch_pipeline` com `D24UnormS8Uint` antes da reconfiguração do alvo (prova `PipelineCompilePool` sem `depth_target` em D24),
     - `clear_target_typed` + `EQUAL` + `LESS` + `readback_depth_u24` em **valores não-potência de 2** (`0.3`, `1.0 / 3.0`, `1.0` / `0x00FF_FFFF`, além de `0.5`) — detectando qualquer regressão de reassociação LLPC,
     - `is_d24_emulated_via_d32() == true`, `d24_emulated_via_d32_count() > 0` e `depth_fallback_logs()` preenchido tanto na sessão quanto no `VkMaxwell3dSink`.
4. **Mutação (`cargo-mutants` em `E:\Temp`) + `viberden.ps1 gate -Gpu amd` GREEN.**
