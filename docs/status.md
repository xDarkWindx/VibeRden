# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-15 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–26 + Delta-1/Delta-2 + Wave A32-1/A32-2 + `gpu-vk-deixas` aprovadas por unanimidade em AMD + NVIDIA; **Wave 27 (27A+27B+27C+27E+27F)** integrada na `dev` + **Wave 27D** GUI em `feat/gui-minimal-themed`)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–26 + Delta-1/Delta-2 (`bb8bc2f`, `#319`/`#320` unânime em AMD RX 9070 XT + NVIDIA RTX 5060 Ti `610.88`, `367/367` `gpu-vk` PASS, `0 [B]`) aprovadas por unanimidade em AMD + NVIDIA; Wave 27 (`d808717..7139b68`, 5 frentes na `dev` + 27D GUI em `feat/gui-minimal-themed`) aprovada internamente (`0 [B]`, `0 missed` mutantes) e integrada na `dev`:**
- **Wave 27 (`d808717..7139b68`, aprovada internamente `0 [B]` com `0 missed` mutantes em todas as frentes):**
  - **27A (`20ec05a..c76662b`):** `ResolutionScale` declarativo (`0.5x..4x`) em `viberden-session`, seleção real de adaptador `--gpu <substring>` (`device_name_filter`), `VSyncMode` no `swapchain.rs`, e alvos escalados + readback `LINEAR` nativo em `Maxwell3dVkSession` (com validação de formato/features/rollback atômico e `clear_color_rect` escalado).
  - **27B (`d808717..6229468`):** contratos Camada 1 `NvdecVideoSink` / `VicVideoSink` (fail-closed por padrão), motor puro VIC `execute_vic_compose` (NV12/YUV420 → RGBA8/BGRA8 BT.601/BT.709), registro de `/dev/nvhost-nvdec`, `/dev/nvhost-nvdec1` e `/dev/nvhost-vic` em `nvdrv.rs` com decodificador Host1x THI, checagem de `current_class`, `mm_map_buffer` atômico em 2 fases e `NVDEC_NOMINAL_CLK_RATE_HZ`.
  - **27C (`e463369..7812222`):** `--resolution-scale` e `--gpu` real conectados em `run` e `replay` (fail-closed antecipado em `!= 1x` até transfer raw escalado), consumidor live `FrameStreamPresentPipeline` (`PresentPassExecutor` em thread Vulkan dedicada `"viberden-present-pass"` no `--frame-tcp`, liberando filtros/AA/FSR sharpness/aspect somente com `--frame-tcp` ativo) e telemetria `nvdec_*`/`vic_*` em `gpu_diag`.
  - **27E (`13e2392..f86d203`):** `#312 [D7]` (`PRESENT_AA_SPEC_SMAA.pass_count = 1` alinhado ao shader `SmaaLuma`) e `#312 [D5]` (shared-backing SSBO aliasing no `VkKeplerComputeSink` com chaves canônicas ordenadas).
  - **27F (`47704b0..7139b68`):** `#310 [D]`/`#312 [D3]/[D4]`/`#316 [D3]` (`TextureDecodeCache` com leitura única + hash FNV-1a antes do decode + `Arc<[u8]>` zero-clone em hit), `#312 [D6]` (`PipelineCacheIdentity::from_context` + `VkPipelineCache` em disco `<sd-dir>/.viberden-cache/maxwell3d.vkcache` com flush determinístico antes do `gpu_diag` e contador de erros de gravação) e `#319 [D]` (`blits_2d_cpu_fallback` exposto em `gpu_diag:` texto e JSON).
  - **27D (`feat/gui-minimal-themed`, `504b402`):** Settings em abas (`Graphics`/`System`/`Filesystem`) consumindo tabelas declarativas de `viberden-policy`/`viberden-session`, Overlay Monitor ao vivo com sparkline 60 amostras e barra de status.
- **Wave 26 + Delta-1/Delta-2 (`d0d2af8..bb8bc2f`, `#319`/`#320` unânime em AMD RX 9070 XT + NVIDIA RTX 5060 Ti `610.88`, `367/367` `gpu-vk` PASS, `0 [B]`):** `VkFermi2dSink` (Linear + BlockLinear + fallback exato CPU contado em `blits_2d_cpu_fallback`), 9 shaders SPIR-V de present/AA + `PresentPassExecutor` (`destroy -> Result<(), (Self, VkBackendError)>`), BKTR `AesCtrEx`, IPS/IPS32/PCHTXT (`@nsobid` ≤ 64 hex direcional), `--mod-dir`, `TCS`/`TES` + `ISBERD` (`TRANSLATOR_REVISION 21`) e `DisplayConfig`/`SystemLocaleConfig`.
- **Wave 25A–25D + Delta-1 (`e937f93..34a4512`, `#306`/`#307`/`#308` unânime em AMD RX 9070 XT + NVIDIA RTX 5060 Ti `610.88`, `337/337` `gpu-vk` PASS):** MSAA `2x`/`4x`/`8x` + resolve, 2D Storage Images + GS no pipeline 3D, `USER_CLIP_ENABLE/OP` + `shaderClipDistance` real E2E, `TCS`/`TES`, `VkKeplerComputeSink` no CLI e `HostSdFs::rename_dir` atômico.
- **Wave 24A–24D + Delta-1 (`389a97b..7af3068`, `#300`/`#301` unânime em AMD RX 9070 XT + NVIDIA RTX 5060 Ti `610.88`, `324/324` `gpu-vk` PASS):** `VkKeplerComputeSink`, subgroups/warp ops + `ShaderStage::Geometry`, XCI/HFS0 + `--update`, `GS`/`TCS`/`TES` regs + `DrawIndirect`. *(Deixas `#300 [D]`/`#301 [D1]` `minSubgroupSize >= 32` e `#298 [D1]`–`[D7]` na fila da Wave 26.)*
- **Wave 23A–23D + Delta-1 (`368ef8c..266a407`, `#294`/`#295` unânime em AMD + NVIDIA):** ASTC 2D LDR puro em Rust (`14` footprints, `118–198 MPix/s`), Storage Images (`SULD`/`SUST`/`SUATOM`), `ClipDistance`/`Layer`/`ViewportIndex` com gates `DeviceCaps` fail-closed, SaveData persistente isolado por chave inteira + `Temporary` efêmero, `pl:u` shared font, `KeplerCompute` QMD v0.6/v2.2 e `Fermi2D`. **Validação física 2 fabricantes:** **AMD RX 9070 XT** (`amberlith-1.31.0.nro`: `1.052/1.052` PASS, `lod 14/14` 100% PASS) e **NVIDIA RTX 5060 Ti (`610.88`, `#295`)**: `304/304` `viberden-gpu-vk --lib -- --include-ignored` PASS + 8 draws recusados com `0` erros VL.
- **Waves 1–22C + A32-1/A32-2 + `gpu-vk-deixas` (`bc92bf3`, `#268`/`#273`/`#277`/`#282`/`#283`/`#288`/`#291` unânime):** texturas Maxwell completas, FP16 bitwise RN, `DepthD24EarlyZ`, SSBO alias/streaming writeback e plataforma Switch 1 A32 (32-bit) completa. *(Pendências registradas: `D-A32W1-1` `qemu-arm` VFP/NEON32; fila de sonda 2 GPUs `D-W22A-1` `IADD` `neg_b` + `.CC`/`.X` e nota `#273` FTZ `[0x387F_F000, 0x3880_0000)`.)*

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C catálogo Switch 1 + A32)** | **Waves 1–26 + Delta-1/2 aprovadas por unanimidade (`bb8bc2f`); Wave 27 (`7139b68`) integrada na `dev`; Wave 28A1 (HID Joy-Cons + SixAxis + TouchScreen) aprovada internamente em `work/w28a-joycons`** | Submeter **Wave 27** à revisão externa, sincronizar GUI (`feat/gui-minimal-themed`) com ajustes de boot, integrar **Wave 28A1** e iniciar bring-up ao vivo de jogos comerciais Switch 1 |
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
