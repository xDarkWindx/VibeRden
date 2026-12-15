# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-15 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–25 + Delta-1 + Wave A32-1/A32-2 + `gpu-vk-deixas` aprovadas por unanimidade em AMD + NVIDIA; **Wave 26 (26A1+26A2+26B+26C+26D+26E)** integrada na `dev`)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–25 + Delta-1, Wave A32-1/A32-2 e `gpu-vk-deixas` + Delta-1 (`34a4512`, `#288`/`#291`/`#294`/`#295`/`#300`/`#301`/`#306`/`#307`/`#308` unânime) aprovadas por unanimidade (`0 [B]`) em AMD + NVIDIA; Wave 26 (`d0d2af8..ca9bee8`, 6 frentes) aprovada internamente (`0 [B]`, `0 missed` mutantes) e integrada na `dev`:**
- **Wave 26 (`d0d2af8..ca9bee8`, 6 frentes paralelas aprovadas internamente `0 [B]` com `937 caught / 0 missed` mutantes):**
  - **26A1 (`10120e6..4174f80`, `294/0` mutantes):** `TextureDecodeCache` LRU com validação de conteúdo (`#280 [D6]`), cache LRU de tradução compute com `local_memory_size` + `code` (`#298 [D5]`), persistência em disco de `VkPipelineCache` (`save`/`load` com header UUID/vendor/device + `.tmp` único), shared-backing SSBO aliasing (`#286(a)` com validação `minStorageBufferOffsetAlignment` VUID `00340`), `min_subgroup_size >= 32` (`#300 [D]`/`#301 [D1]`), **`VkFermi2dSink`** (Linear + BlockLinear GOB, equivalência de classe numérica VUID `00229/00230/00231`, coordenadas 32.32 exatas, teardown seguro sob `StillInFlight`), `TCS`/`TES` + `GS` + `MSAA` + `#304 [D2]` (`GS > TES > VS`), ASTC 4K `128 MiB` (`#292 [D1]`), e retry limitado `VK_INCOMPLETE` em `context.rs`.
  - **26A2 (`476e1ab..6ecb838`, `98/0` mutantes):** negociação `VSyncMode` (`FIFO`/`FIFO_RELAXED`/`MAILBOX`/`IMMEDIATE`) em `swapchain.rs`, **9 shaders SPIR-V** validados por `spirv-val --target-env vulkan1.3` (`Nearest`, `Bilinear`, `Bicubic`, `Lanczos`, `ScaleForce`, `FSR 1.0` EASU + RCAS com sharpness, `FXAA`, `SMAA`) e executor declarativo `PresentPassExecutor` (`AspectRatioMode` letterbox/pillarbox, `ExecutorInitGuard`, teardown seguro sob `VK_TIMEOUT`).
  - **26B (`d0d2af8..aa7fc85`, `124/0` mutantes):** tabela declarativa `PresentFilterSpec` (`Bicubic`, `ScaleForce`), `PresentAaMode`/`PresentAaSpec`, `PresentPassChain`, `VSyncMode`, `AspectRatioMode` + `compute_present_rect`, `DisplayConfig`, `SystemLocaleConfig` (18 idiomas + 7 regiões) e raízes opcionais em `SessionStorageRoots`.
  - **26C (`17e4bf0..5106208`, `379/0` mutantes):** `#298 [D1]` (`overlay_exefs` substituição integral), `#298 [D2]` (**BKTR `AesCtrEx`** `BktrPatchedRomFsStorage` puro Camada 1 com `patch_data_size = indirect_offset`), `#298 [D3]` (`--update` title_id check + log/`--json`), `#298 [D7]` (HFS0 SHA-256), motor **IPS/IPS32/PCHTXT** descomprimindo `NSO0` LZ4 antes de aplicar patches, **`--mod-dir`** (LayeredFS lazy via `HostDirRomFsStorage::open` + contenção canônica + caps explícitos), `--nand-dir`, `--gpu` fail-closed e flags Display/Locale propagadas para `ServiceSet` (`set.rs` 18 idiomas incl. `pt-BR` + `applet.rs`).
  - **26D (`5e0e7a5..b0c97dc`, `TRANSLATOR_REVISION 20 → 21`, `28/0` mutantes):** fecha `#304 [D1]` (GS `ALD` bit `39` `vertex_reg` + fail-closed `index_reg != RZ`), `#304 [D5]` (TCS `AST` `BuiltIn InvocationId`) e `#298 [D6]` (`ISBERD` `0xEFD0` pass-through + `.SKEW`).
  - **26E (`503d219..ca9bee8`, `14/0` mutantes):** `VkFermi2dSink` plugado no `nvdrv` da CLI via `submit_gpfifo_with_all_sinks` (teste live E2E `0x902D`), `msaa_mode` propagado para `Maxwell3dDrawSnapshot` (modo reservado `7` fail-closed; `VkMaxwell3dSink` falha fechado em `maxwell3d_sink_msaa_draw` preservando guest RAM intacta, `#304 [D3]`), `(user_clip_enable & user_clip_op) != 0` (`#308 [D2]`) e `validate_fs_clip_distance_inputs` (`#308 [D1]`).
- **Wave 25A–25D + Delta-1 (`e937f93..34a4512`, `#306`/`#307`/`#308` unânime em AMD RX 9070 XT + NVIDIA RTX 5060 Ti `610.88`, `337/337` `gpu-vk` PASS):** MSAA `2x`/`4x`/`8x` + resolve, 2D Storage Images + GS no pipeline 3D, `USER_CLIP_ENABLE/OP` + `shaderClipDistance` real E2E, `TCS`/`TES`, `VkKeplerComputeSink` no CLI e `HostSdFs::rename_dir` atômico.
- **Wave 24A–24D + Delta-1 (`389a97b..7af3068`, `#300`/`#301` unânime em AMD RX 9070 XT + NVIDIA RTX 5060 Ti `610.88`, `324/324` `gpu-vk` PASS):** `VkKeplerComputeSink`, subgroups/warp ops + `ShaderStage::Geometry`, XCI/HFS0 + `--update`, `GS`/`TCS`/`TES` regs + `DrawIndirect`. *(Deixas `#300 [D]`/`#301 [D1]` `minSubgroupSize >= 32` e `#298 [D1]`–`[D7]` na fila da Wave 26.)*
- **Wave 23A–23D + Delta-1 (`368ef8c..266a407`, `#294`/`#295` unânime em AMD + NVIDIA):** ASTC 2D LDR puro em Rust (`14` footprints, `118–198 MPix/s`), Storage Images (`SULD`/`SUST`/`SUATOM`), `ClipDistance`/`Layer`/`ViewportIndex` com gates `DeviceCaps` fail-closed, SaveData persistente isolado por chave inteira + `Temporary` efêmero, `pl:u` shared font, `KeplerCompute` QMD v0.6/v2.2 e `Fermi2D`. **Validação física 2 fabricantes:** **AMD RX 9070 XT** (`amberlith-1.31.0.nro`: `1.052/1.052` PASS, `lod 14/14` 100% PASS) e **NVIDIA RTX 5060 Ti (`610.88`, `#295`)**: `304/304` `viberden-gpu-vk --lib -- --include-ignored` PASS + 8 draws recusados com `0` erros VL.
- **Waves 1–22C + A32-1/A32-2 + `gpu-vk-deixas` (`bc92bf3`, `#268`/`#273`/`#277`/`#282`/`#283`/`#288`/`#291` unânime):** texturas Maxwell completas, FP16 bitwise RN, `DepthD24EarlyZ`, SSBO alias/streaming writeback e plataforma Switch 1 A32 (32-bit) completa. *(Pendências registradas: `D-A32W1-1` `qemu-arm` VFP/NEON32; fila de sonda 2 GPUs `D-W22A-1` `IADD` `neg_b` + `.CC`/`.X` e nota `#273` FTZ `[0x387F_F000, 0x3880_0000)`.)*

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C catálogo Switch 1 + A32)** | **Waves 1–25 + Delta-1 + A32 + `gpu-vk-deixas` aprovadas por unanimidade (`34a4512`); Wave 26 (`ca9bee8`) integrada na `dev`** | Submeter **Wave 26** à revisão externa e executar **Wave 27** (`ResolutionScale 0.5x..4x`, `NVDEC` H.264/VP9, `viberden-gui` Settings/Overlay Monitor e bring-up ao vivo de jogos comerciais Switch 1!) |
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
