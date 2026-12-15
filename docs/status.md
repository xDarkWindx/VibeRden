# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-15 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–22C + Wave A32-1/A32-2 + `gpu-vk-deixas` aprovadas por unanimidade em AMD + NVIDIA; **Wave 23A–23D + Delta-1** integradas na `dev`)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–22C + Deltas, Wave A32-1/A32-2 e `gpu-vk-deixas` + Delta-1 (`bc92bf3`, `#288`/`#291` unânime) aprovadas por unanimidade (`0 [B]`) em AMD + NVIDIA; Wave 23A–23D + Delta-1 (`368ef8c..5d78d9a`, fechando `#290 [B1]` e `#292 [B1]`–`[B5]`) aprovadas internamente (`0 [B]`) e integradas na `dev`:**
- **Wave 23A–23D + Delta-1 (`368ef8c..5d78d9a`, 4 frentes paralelas + Delta-1 aprovados internamente `0 [B]` com `0 missed` mutantes):**
  - **23A (`ba88d06..b26f5a2` + `31ef3fa`, `708/0` mutantes):** fechou `#280 [D2-srgb]` (`srgb_conversion`/`srgb_border_rgb`), `#280 [D3]` (`tile_width_in_gobs` `w3[10..13)` fail-closed), `#280 [D5]` (`align_layer_size` com altura alinhada a `block_h`), `W22C-D1 [D1]` (`array_layers`), e entregou decodificador **ASTC 2D LDR** puro em Rust (`#![forbid(unsafe_code)]`, 14 footprints `4×4`..`12×12`, 1–4 partições, 10 modos LDR, dual-plane, sRGB RGB + Alpha linear, `infill_weights` `w00` sem saturação precoce `#292 [B1]`, teto de `32 MiB` pré-decodificação, teste live RX 9070 XT `rtx_w23a_astc_4x4_and_8x8_sample`, vazão `118–198 MPix/s` em release).
  - **23B (`6529ee2..a24bc74` + `cf6b31f` + `31ef3fa`, `TRANSLATOR_REVISION 17 → 18`, `279/0` mutantes):** Storage Images (`SULD`/`SUST`/`SUATOM` em `STORAGE_IMAGE_BINDING_BASE` `224..256`, fail-closed no pipeline gráfico 3D até os descritores existirem `#292 [B5]`), `ClipDistance[0..8]` (`0x2C0..=0x2DC`), `Layer` (`0x064`), `ViewportIndex` (`0x068`) com gates fail-closed em `DeviceCaps` (`supports_shader_clip_distance`, `supports_geometry_shader`, `supports_multi_viewport`, `supports_shader_viewport_index_layer`, `supports_storage_image_{read,write}_without_format`, todos `false` coerentes com `context.rs`, `#290 [B1]`/`#292 [B3]/[B4]`) e `spirv-val` + golden corpus `50/50`.
  - **23C (`2096bb4..85e55ce` + `5d78d9a`, `78/0` mutantes):** SaveData persistente no host (`SaveDataBackend` em Camada 1 + `HostSaveDataBackend` `--save-dir` com contenção passo a passo, isolamento completo de todos os campos de `SaveDataKey` no disco e `Temporary` estritamente efêmero `#292 [B2]`, `HostSdFs::commit` via `sync_data`) e memória compartilhada `pl:u` (`PL_SHARED_MEMORY_SIZE`, `--shared-font-dir` com descriptografia `.bfttf` big-endian ou sintético determinístico, `pl_shared_font=host|synthetic`, A64 + A32 + `verify-base`).
  - **23D (`368ef8c`, aprovado externamente `#292` `0 [B]`, `128/0` mutantes):** `KeplerCompute` (`0xB1C0`) com decodificador QMD v0.6/v2.2 (`clb1c0.h`/`clb1c0qmd.h`/`clc3c0qmd.h`, `register_count: u16`) + `KeplerComputeSink` + `Fermi2dEngine` (`0x902D`) `CLIP_*`/`OPERATION` + `block_width_log2 == 0` fail-closed em `viberden-gpu-core`.
- **Lote `gpu-vk-deixas` + Delta-1 (`4ac1e30..bc92bf3`, `#288`/`#291` unânime em AMD + NVIDIA):** `PolicyId::DepthD24EarlyZ` atômico (`D-W22P1-3`), rejeição conservadora pré-draw de alias físico SSBO `writable_i || writable_j` + writeback streaming zero-alloc (`for_each_changed_byte_span`) + `ssbo_alias_rejects`/`ssbo_probed_bytes` (inclusive em draws rejeitados), `WrapMode::Clamp` (`#280 [D4]`), logs monotônicos e `rtx_w22c_d6_vs_texs_unnormalized_tex_mask`. *(Deixas abertas: `#286 [D1]` expor `ssbo_*` no `--stats` da CLI; `#280 [D6]` cache de residência GPU na Wave 24.)*
- **Wave 22C + Delta-1 & Wave A32-1/A32-2 (`c3df890`, `#268`/`#273`/`#277`/`#282`/`#283` unânime):** texturas Maxwell completas (`TEXS`..`TXQ`, BC1–BC7, arrays/cubemaps/3D, mipmaps Tegra X1), FP16 bitwise RN, e plataforma Switch 1 A32 (32-bit) completa. **Validação física 2 fabricantes:** **AMD RX 9070 XT** (`amberlith-1.31.0.nro`: `1.052/1.052` PASS, `lod 14/14` 100% PASS) e **NVIDIA RTX 5060 Ti (`610.88`, `#292`)**: `301/301` `viberden-gpu-vk --lib -- --include-ignored` PASS. *(Pendências registradas: `D-A32W1-1` `qemu-arm` VFP/NEON32; fila de sonda 2 GPUs `D-W22A-1` `IADD` `neg_b` + `.CC`/`.X` e nota `#273` FTZ `[0x387F_F000, 0x3880_0000)`.)*

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C catálogo Switch 1 + A32)** | **Waves 1–22C + A32 + `gpu-vk-deixas` aprovadas por unanimidade (`bc92bf3`); Wave 23A–23D + Delta-1 (`5d78d9a`) integradas na `dev` em re-revisão externa (`#289`)** | Fechar aprovação externa da **Wave 23 Delta-1** e concluir **Wave 24** (`VkKeplerComputeSink` + `VOTE`/`SHFL`/`GS` + XCI/Update/DLC + `GS`/`TCS`/`TES`/`DrawIndirect` + cache GPU `#280 [D6]`) |
| **2** | **Validação física dois fabricantes (AMD + NVIDIA, Windows)** | **PASS em ambos os fabricantes (`dev@7ef204d`):** **AMD RX 9070 XT (`26.11.2 LLPC`)** (`fixed 36/36`, `depth 31/31`, `viberden.ps1 gate -Gpu amd` GREEN) e **NVIDIA RTX 5060 Ti (`610.88`, `VK_LOADER_DRIVERS_SELECT='*nv-vk*'`, `#206`)** (`210/210` GPU suites PASS, `fixed 36/36`, `depth 31/31`, `rtx_ 78/78` incluindo `allow_d24=false`) → **`[D4]` fechado** | Manter porta AMD + NVIDIA verde nos marcos antes de promover `dev` → `main` |
| **3** | **Fase 2 — Switch 2 (NX2)** | **Após critério de saída da Fase 1** | Famílias não-gráficas de `amberlith-ounce` (NPDM `0x300`, 12 GB, serviços NX2) → Pokopia → Ocarina → FE → Bananza; re-medição de otimizações adiadas (P1–P3, consolidação de pousos, residência/caches) apenas sobre traces representativos (§13.1). *Refs `Vibeden` (8 GB VRAM / `dynarmic-fast`): `8f45ec86` (`GC_V2` ASTC/ImagePool), `77d67f89` (present lazy), `eab623bb` (`EDEN_SIMULATE_VRAM_MIB` + VMA 64 MiB), `5531e8c5` (Fritchii v6.5 JIT).* |

**Decisões em aberto:**

| # | Ponto | Estado | Decisão pendente |
| --- | --- | --- | --- |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |
| **D5** | Lastro de buffer do guest na GPU (§8.5) | **Aberta (não bloqueia Fase 1)** | Manter a cópia no consumo como referência. Medir custo por draw no primeiro trace pesado. Só testar espelho ou importação se houver ganho plausível e prova de estabilidade até a última leitura (§8.5 e §9). |

---

## 2. Escopo e marcos da Fase 1 (Switch 1 completo → porta para Switch 2)

O **Switch 1 (64-bit e A32)** é **plataforma de primeira classe** do VibeRden (não apenas andaime):
a Fase 1 entrega os blocos coerentes completos de Maxwell/GPU, serviços HOS, A32 e `.vrtrace` para
rodar um catálogo amplo de jogos Switch 1 antes de iniciar a Fase 2 (Switch 2 / NX2) sobre essa
mesma base compartilhada.

- [x] `GGLinnk/nxdiag` (`nxdiag export`) gerando `report.json` limpo (33.951 B, 7/7 categorias em
      `dynarmic`: `Storage` 14/14 good, `GPU` 9/10 good, `System Info` 19 good; `verify-base`
      17.233 instruções sem divergência até `InterpA64::UnsupportedInstruction(0x6ebea7de)`, agora
      decodificada/implementada na Wave 21B).
- [ ] `scarletnx/amberlith` (NRO Switch 1 / `deko3d`) passando (`cpu`, `kernel`, `display`,
      `service`, `graphics`, `blit2d`) com conferência diferencial `InterpA64` vs `dynarmic-base`
      (`verify-base`). *Refs de consulta em `Vibeden` (Degrau 1B / `dynarmic-base`): `e6822ae5` (MaxwellDMA linhas pitched invertidas e slices de volume), `bb3f4cc8` (TCS/PRET/tess/ClipDistance), `e7749e51` (NEON `SQRSHL/UQRSHL/SQDMLAL/SQDMLSL/SQDMULL/SQRSHRN`), `4853bb58` (`SDIV32/0`, SM4 ptr, `SQSHLU`, `FRINT`/`FRSQRTE` IXC, `MRS CNTVCT/DAIF`), `02886061` (`VK_FORMAT_R64_UINT`/`R64_SINT`).*
- [ ] Blocos coerentes completos de Maxwell/GPU/HOS + suporte **A32** rodando catálogo amplo de
      jogos Switch 1 com imagem certa em modo `exact` (Windows + Vulkan).
- [x] Captura e replay determinístico (`.vrtrace`) funcionando com round-trip validado
      (replay × replay validado: `replay --record --record-from N` com hashes `XXH3-128` idênticos e 0 erros de Validation Layers na RX 9070 XT, Wave 22-VrTrace `e6f4d53..6c52632`; captura ao vivo com contador `trace_capture_drops` na Wave 22C).

Fechando os itens acima → **Fase 2 (Switch 2 / NX2)** sobre a base madura compartilhada: famílias
não-gráficas de `amberlith-ounce` (NPDM `0x300` + 12 GB + serviços NX2) → Pokopia → Ocarina → FE →
Bananza.

---

## 3. Âncoras de desempenho (Fase 2 — Switch 2)

Orçamento (definido em `PRINCIPLES.md`): por cena de referência (cauda + `1% low` + quadro), com
âncora fixa e orçamento por item e acumulado.

Incluir uma placa física de **8 GB** na validação de [residência](architecture.md#742-residência-e-descarte)
da Fase 2. Medir carga, cena e retorno com a mesma qualidade pelo [critério de aceite](architecture.md#131-aceite-de-caches-e-custo-do-quadro).
A escolha de alocador, pool e estratégia de coleta fica aberta até os traces reais.

| Jogo | Cena de referência | Âncora | Meta inicial |
| --- | --- | --- | --- |
| **Pokopia** (`0400A3A01EE4C000`) | Cena leve (primeiro alvo NX2) | A fixar após abrir em `exact` | 60 FPS estáveis, imagem certa |
| **Ocarina** (`0400486024DEC000`) | Embaixo da sacada | A fixar após abrir em `exact` | ~16,7 ms (60 FPS), `>40 ms/min` ~0 |
| **FE** (`04007EF01F8AE000`) | Praça | A fixar após abrir em `exact` | `1% low` ≥ 25 FPS, imagem certa |
| **Bananza** (`040074A01BF12000`) | Caverna | A fixar após abrir em `exact` | `1% low` ≥ 25 FPS, imagem certa |

---

## 4. Becos sem saída (máx. 20 linhas — podar antes de acrescentar)

| Ideia tentada | Por que não serviu |
| --- | --- |
| `sokdak/NX-MemTest` como suíte da Fase 1 | Só repete ~6 instruções triviais (NEON load/store + XOR/shift/mul 64-bit), pula `svcGetInfo`, sem GPU/DMA e sem CLI; `nxdiag` + `amberlith` + `viberden-cpu-oracle` cobrem muito mais |
