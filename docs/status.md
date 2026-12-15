# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-15 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–21 + Wave 22 Parte 1 integradas)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–21 + Deltas aprovadas por unanimidade (`0 [B]`, `#237` + `#248`); Wave 22 Fundação (`c0db2be..9a4b3b5`, `#243` + `#249` `0 [B]` unânime) + Wave 22 Parte 1 (`9a4b3b5..8efaeb5`, 6 blocos + fix `mandated_early_z`×`emulated_d24_via_d32` + `#249 [B1]`/`#253` guarda integral `OpArrayLength` + prefixo/writeback/16 MiB cap, todos aprovados internamente `0 [B]`) integradas na `dev` com validação ao vivo na AMD RX 9070 XT (`amberlith-1.31.0.nro`: `1.040/1.040` PASS até `lod` — `selfcheck 16/16`, `support 253/253`, `reference 455/455`, `cpu 38/38`, `clear 7/7`, `format 64/64`, `raster 10/10`, `intmath 49/49`, `blend 13/13`, `depth 31/31`, `fixed 36/36`, `stencil 56/56` 100% PASS em `z24s8`+`z32fs8`, `texture 12/12`, `service_gaps=0`, `service_diag:` com 6 serviços offline; `.vrtrace` round-trip `--validation` 0 erros e hashes `XXH3-128` idênticos em `--record-from 2`) e contrato A32 congelado em `docs/architecture.md` §6.4 (`#244`–`#252`):**
- **Wave 22 Parte 1 (`9a4b3b5..8efaeb5`):**
  - **22-HosCpu (`c279673..39fbd74`):** fechou `#216 D-W21-1` (`AudioPcmSink` paced release + `Stop`/`Flush`), `#216 D-W21-2` (`BsdService::handle_select` `EINVAL`), `W21-D2 [D1]/[D2]` (`DisconnectNpad` event/idempotência) e NEON `SQDMULL`/`SQDMLAL`/`SQDMLSL`/`SQRSHRN`/`UQRSHRN`/`SQSHLU`.
  - **22-VrTrace (`e6f4d53..6c52632`):** `LiveTraceRecorder` + `MaxwellTraceReplaySession` puros em `viberden-gpu-core`, `--record-trace`/`--record-from` no CLI e round-trip validado com hashes `XXH3-128` idênticos.
  - **22-HwSpec TIC (`d68f2bc`):** catálogo completo de 42 formatos TIC Maxwell (color/BCn/ASTC/depth-stencil) em `viberden-hw-spec`.
  - **22-CpuDynarmic (`83e45dd..11b65ee`):** 25 testes diferenciais ao vivo `DynarmicA64` vs `InterpA64` + `TBX` + `FRECPE`/`FRECPS`/`FRSQRTE`/`FRSQRTS` escalar/vetorial.
  - **22-HosCommercial (`ffafa4b..ff9ce6a`):** `pl:u` (`ISharedFontManager` fail-closed `Option<GuestPAddr>`; backing de fonte compartilhada ainda não provisionado pelo CLI, `D-W22P1-4`) e serviços offline determinísticos `sfdnsres`, `nsd:u` e `ssl` com contadores no `service_diag:`.
  - **22B Global Memory + Early-Z + `#249 [B1]`/`#253` (`2893f6c..8efaeb5`):** plano determinístico de bindings `[B2]` (`STAGE_BINDING_STRIDE=256`, `TRANSLATOR_REVISION 11→13`, ABI push constants ≤ 128 B), `LDG`/`STG`/`ATOM`/`ATOM.CAS`/`RED`/`LDL`/`STL`/`LDS`/`STS`/`ATOMS`/`BAR`/`MEMBAR`, guarda integral de prefixo `[0..sub_off)` + limite superior via `OpArrayLength` (1/2/4/8/16 B) + writeback `&bytes[sub_offset..]` + diagnóstico de teto `16 MiB` (`[VkSsboCap]`), `MANDATED_EARLY_Z` (`0x0084`), `VK_EXT_robustness2` (`robustBufferAccess2`), `VkMemoryBarrier2`, `DeviceCaps` sincronizado no `VkMaxwell3dSink`, e omissão observável de `quantize_frag_depth_unorm24` sob `mandated_early_z` em D24 emulado (`[VkDepthFallback]`) — fechando **`stencil 56/56` PASS** na RX 9070 XT.
- **Wave 21 (`89e01f0..a921d54`):**
  - **21A (`89e01f0..87667f9`, `viberden-hos`):** contadores observáveis (`D-W18-1` `offline_rejections` em `bsd`/`nifm`/`friend`, `D-W18-2` `bsd` `infinite_timeout_immediate_returns`, `D-W19-1` `AudioPcmSink::paces_buffer_release` + `audout_instant_releases`), `ServiceDiagnostics` em `ServiceSet`, e `IHidServer` stateful (`0x64`/`0x66`/`0x67`/`0x6d`) zerando todos os `service_gaps` do `amberlith` (`count=0`).
  - **21B (`9a2f70a..93e1882`, `viberden-cpu-interp` + `viberden-cpu-oracle`):** `MRS DAIF`, `CRC32`/`CRC32C`, AdvSIMD 3-same (`CMHI`/`CMHS`/`CMTST`/`SMAX`/`UMAX`/`SMIN`/`UMIN`/`SMAXP`/`UMAXP`/`SMINP`/`UMINP`/`ADDP`/`MUL`/`MLA`/`MLS` — destravando `0x6ebea7de` `UMAXP V30.4S` do `nxdiag verify-base`), 2-reg (`CLS`/`CLZ`/`ABS`) e saturating/variable/rounding shifts (`SQADD`/`UQADD`/`SQSUB`/`UQSUB`/`SSHL`/`USHL`/`SRSHL`/`URSHL`/`SQSHL`/`UQSHL`/`SQRSHL`/`UQRSHL`) com `FPSR.QC`.
  - **21C (`9af13ec..bd057bb`, `viberden-shader`):** fechados `D-W17-1` (`F2F` bit 42 fail-closed) e `D-W13-2` (`IMAD.HI` borrow na negação 64-bit), decodificados SPH `common0[26..27]` (`does_load_or_store`/`does_fp64`), `LDG`/`STG`/`ATOM`/`ATOMCAS`/`RED` e `TEXS` (14 modos), com `TRANSLATOR_REVISION` `10 → 11` e golden `imad_hi_neg_ab`.
  - **21D (`a32e8c1..a921d54`, `cli`/`gpu-core`/`hos`):** linha `service_diag:` conectada ao resumo do CLI (`run.rs`), fechamento de `#209 [D]` (`ScriptedReader` determinístico em `frame_stream.rs`), `#204 D-W20-1` / `#203 [D]` / `20C [D1]/[D3b]` (teto VA 40-bit em `execute_pitched_copy_signed` + limpeza `dma.rs`/`mod.rs`) e `21A [D1]` (teto `MAX_BSD_FDS / 8 = 16` B em `BsdService::handle_select` contra OOM do guest).
- **Wave 20A — Maxwell 3D Viewport/Clip/Origin + `D-W19-3` + `D-W18-3` (`e2c0cbf..cf1f40c`):** `VIEWPORT_CLIP_CONTROL` (`0x193C`) + `depthClampEnable` (com gate `features.depthClamp` e quantização UNORM24 de `vk_vp.{min_depth,max_depth}` no fallback `emulated_d24_via_d32`, preservando `[depth_near, depth_far]` quando depth clamp está desligado), `WINDOW_ORIGIN.flip_y` + `LowerLeft` winding/`FragCoord.y`, `#195 D-W19-3` (`ALPHA_TEST` fail-closed sem RT0 float) e `D-W18-3` (normalização de `depth_bounds` no cache key) — no `amberlith-1.31.0.nro` ao vivo na **AMD RX 9070 XT**: **`fixed 36/36 PASS` (`0 fail, 0 skip`)**, **`depth 31/31`**, `clear 7/7`, `raster 10/10`, `intmath 49/49`, `blend 13/13`.
- **Wave 20B + Delta-1 — Hardening `frame_stream`/`run` (`4f420ca..cbb7750`, `026cded`):** fechadas as 3 deixas `[D]` da Wave 19C + `#203 [B1]` — `#198 D-Δ19C-1` (descarte imediato em `WouldBlock` no byte 0 sem sleep), `#198 D-Δ19C-2` (`FrameDecodeScratch` reutilizado entre presents + `non_benchmark=true`/`benchmark_valid=false` com `--frame-tcp` + verificado que `NvGraphicBuffer` não possui `block_height_log2` em `Vibeden`), `#197 [D]` (rechecagem de desconexão sem lock antes do decode + teto `MAX_INBOUND_BYTES_PER_POLL = 4096`), e `#203 [B1]` (`parse_rx_packets` por chunk impedindo evicção de `VRKB` dividido entre polls cheios).
- **Wave 20C — `MaxwellDMA` pitched invertido e slices de volume (`50db5b8`, ref `Vibeden@e6822ae5`):** suporte a `pitch_in`/`pitch_out` negativos com pré-validação atômica em `execute_pitched_copy_signed` e origens de slices 3D (`origin_z`/`block_depth`) em Rust puro Camada 1 (`#![forbid(unsafe_code)]`).
- **Porta AMD RDNA / LLPC (`f6431d0`, `cdb1f2d..0437538`):** guarda bitwise IEEE-754 de `NaN` em `F2I` contra `nnan` do LLPC; `#158 D-Δ14-1` fechado em modo `exact` via `VK_FORMAT_D32_SFLOAT_S8_UINT` + quantização UNORM24 no `FragDepth` (`OpDecorate NoContraction`), `clear`/upload/readback biunívocos, falha fechada em `depthBiasEnable` emulado e observabilidade `[VkDepthFallback]`.
- **Wave 19A — Maxwell 3D `fixed` + Output-Merger (`4d27812..a5e9d4f`):** `ALPHA_TEST` (com guarda bitwise de `NaN` + `Never` sem RT0), `VIEWPORT_TRANSFORM` swizzle/`DEPTH_MODE`/unscaled `LowerLeft`+`SURFACE_CLIP`, Fragment `omap_depth` (composto com quantização UNORM24) e `omap_sample_mask`, `POLYGON_MODE` (canonizado em topologias não-poligonais), `POLYGON_OFFSET`, `PRIMITIVE_RESTART` e `LOGIC_OP` — no `amberlith-1.31.0.nro` ao vivo na **AMD RX 9070 XT**: `depth` **`31/31`**, `fixed` **`31 pass / 3 fail / 2 crash`** (3 `depthClampEnable` + 2 `maxwell3d_window_origin_flip_y` fora do escopo 19A), `blend 13/13`, `raster 10/10`, `clear 7/7`, `format 64/64`, `intmath 49/49`, `texture 12/12`, `cpu 38/38`.
- **Wave 19B — Upload/I2M, DMA e Semáforos (`eaf2bdc..03d626a`):** I2M/DMA zero-length no-op/relaunch reset + semáforo síncrono `Acquire` (`Equal`/`Gequal`/`Mask`) — **`Into the Breach`**: `submits_ok=1`, `i2m_uploads=1`, `nvdrv_gpfifo_submits_rejected=0`, `break_events=0`.
- **Wave 19C + `#188 [D]` + Deltas 1–2 (`7f1be47..3141297`, `effed3c..7d30a88`, `84b9879`):** HID Pro Controller (`Fullkey`) + teclado SHM `0x3800` + `IHidServer` stateful + `SendVibrationValues` limitado com `BTreeMap` (`#188 [D]`), `nifm:u`/`nifm:s` (sinalizando `event1` em `Submit`/`Cancel`, `#194 [B3]`) e `friend:u` offline determinísticos, XInput nativo Windows (`LoadLibraryExW` System32, `#195 D-W19-4`), neutralização isolada por fonte desconectada + staging atômico de `hid_mirror` (`hid_staging` + `swap` só em `Ok`, `#194/#197 [B2]`), e `VRFR` real com deswizzle Tegra block-linear de `NvGraphicBuffer`/`NvMap` e escrita estritamente non-blocking com orçamento de `25 ms` + contadores observáveis (`#194 [B1]/[B4]`, `#195 D-W19-5`).
- **Wave 19D — Serviços de Áudio (`6465b9b..2f3594f`):** `audout:u` (com `AudioPcmSink`), `audren:u` e `audctl` em Rust puro Camada 1 (`#![forbid(unsafe_code)]`).

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C catálogo Switch 1 + A32)** | **Wave 22 Parte 1 (`9a4b3b5..8efaeb5`) integrada na `dev` (`amberlith` RX 9070 XT: `1.040/1.040` PASS até `lod` — `stencil 56/56` 100% PASS, `fixed 36/36`, `depth 31/31`, `texture 12/12`, `service_gaps=0`, parada fail-closed limpa em `lod` `TEXS`; `.vrtrace` round-trip `--validation` 100% PASS); contrato A32 congelado (§6.4, `#244`–`#252`) e Wave A32-1 em revisão interna** | Submeter Wave 22 Parte 1 à revisão externa e disparar em paralelo **Wave 22C** (`TEXS`/`TEX`/`TLD`/`TLD4`/`TXD`/`TXQ` + TIC/BC1–BC7/mipmaps/arrays/cubemaps → `amberlith lod` 100%), **Wave 22A** (ALU/FP16/LOP3/LEA.HI/IADD.X/FSWZADD) e **Wave A32-1 → A32-2** |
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
