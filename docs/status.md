# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-15 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–22A + Wave A32-1/A32-2 aprovadas por unanimidade; Wave 22C + `hos-a32-polish` integradas na `dev` com `amberlith lod 14/14` PASS ao vivo na RX 9070 XT)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–21 (`#237`/`#248`), Wave 22 Fundação (`#243`/`#249`), Wave 22 Parte 1 + Delta-1 (`#260`/`#261`), Wave A32-1 + Delta-1 (`#264`/`#267`/`#268`) e Wave 22A + Delta-1 + Wave A32-2 + `D-A32-2-1` + `D-W22P1-2` CLI (`38f1dbc`, `#273`/`#276`/`#277`) aprovadas por unanimidade (`0 [B]`) na `origin/dev`; `hos-a32-polish` (`7787c3e..fbd0e88`) e Wave 22C (`8fafcea..1032320`) aprovadas internamente (`0 [B]`) e integradas na `dev`:**
- **Wave 22C — Texturas/Samplers/TIC/TSC/BC1–BC7 + AOFFI Predicado (`8fafcea..1032320`, `TRANSLATOR_REVISION 15 → 17`, `569/0` mutantes em shader+vk):** `TEXS` (14 modos + F16 + shadow `DC`), `TEX`/`TLD`/`TLDS`/`TLD4`/`TLD4S` (6-bit signed AOFFI, bit 55 invertido), `TXD`/`TXQ`, coordenadas não-normalizadas (`OpImageQuerySizeLod` + gradiente escalado), resolução de constantes AOFFI sob predicado ativo (`resolve_u32_under_guard`), cadeia mipmap block-linear Tegra X1 (`AdjustTileSize`/`AlignLayerSize`), BC1–BC7, arrays/cubemaps/3D, swizzle, `samplerMirrorClampToEdge`, clamp `mip_lod_bias`, e Wave 22B `[D1]`/`[D2]`. **Validação ao vivo AMD RX 9070 XT (`amberlith-1.31.0.nro`):** **`1.053/1.053` PASS (`0 fail, 0 skip`, `service_gaps=0`)** incluindo **`lod 14/14` 100% PASS** (`textureGrad`/`textureGradOffset`/`textureLod`/`textureLodOffset`/`min_lod`/`max_lod`/`bias`/linear mip), `stencil 56/56`, `texture 12/12`, `fixed 36/36`, `depth 31/31`, com parada fail-closed limpa em `coverage` (`maxwell3d_zeta_dims_mismatch`).
- **Wave 22A + Delta-1 (`dd676d2..38af03f`, `5415169..45e8a9b`, `#273`/`#277` unânime, `289/0` mutantes):** `PackHalf2x16` bitwise IEEE-754 RN (`D-W17-2` + clamp superior `exp <= 112`), `HalfMerge::F32` arredondando em FP16 RN, FTZ half (`< 2^-14`) vs promovido F32 (`< 2^-126`) validado por avaliador numérico direto do SPIR-V emitido, `LOP3_reg` `dest_pred`, `IADD.CC`/`IADD.X`, `LEA.HI`, `FSWZADD` e 19 encodings FP16. *(Fila de sonda de hardware 2 GPUs: `D-W22A-1` `IADD` `neg_b` + `.CC`/`.X` e nota `#273` ordem de arredondamento FTZ em `[0x387F_F000, 0x3880_0000)`.)*
- **Wave A32-1 + A32-2 + `D-A32-2-1` + `hos-a32-polish` (`09f008e..38f1dbc`, `7787c3e..fbd0e88`, `#268`/`#273`/`#277` unânime):** `dynarmic-base` A32 (`PATCHES.md`), ABI C A32 aditiva (`flags == 0`), `InterpA32`, alinhamento de PC fail-closed (`D-A32W1-3`), `KPageTable` 32-bit (`stack`/`kernel_map` = `MapSmall [2 MiB, 1 GiB)` + `find_free_area`), `SVC_ABI_TABLE` única (38 SVCs), `GuestMachineA32` (paridade `time` SHM + `--control-tcp`/`--frame-tcp`/`--stats`), e portão ARM+Thumb-2 rodando idêntico em `InterpA32` e `DynarmicA32`. *(Pendente: `D-A32W1-1` vetores golden VFP/NEON32 via `qemu-arm`.)*
- **Wave 22 Parte 1 + Deixas (`9a4b3b5..38f1dbc`, `#260`/`#261`/`#277` unânime):** `.vrtrace` round-trip + `record_capture_drop()` ligado no CLI (`D-W22P1-2`), `pl:u`/`ssl`/`sfdnsres`/`nsd:u`, SSBO/memória global/atomics/barriers/`MANDATED_EARLY_Z`. **Nota (`#276`):** `D-W22P1-3` (`depth_d24_early_z` em `viberden-policy`) **segue aberto** — até a ligação atômica `viberden-policy` + `viberden-gpu-vk` + `viberden-cli` (no lote de deixas `viberden-gpu-vk` pós-22C), o fallback AMD D24×Early-Z é sinalizado apenas por `[VkDepthFallback]` + contador.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C catálogo Switch 1 + A32)** | **Wave 22C (`8fafcea..1032320`) + `hos-a32-polish` integradas na `dev`; `amberlith` ao vivo na RX 9070 XT: `1.053/1.053` PASS (`lod 14/14` 100% PASS, parada fail-closed limpa em `coverage`)** | Submeter Wave 22C + `hos-a32-polish` à revisão externa; fechar lote de deixas `viberden-gpu-vk` (`D-W22P1-1`, `D-W22P1-3` atômico, `D-W22P1-6`/`#261 [D]`, Wave 22C `[D2]/[D5]/[D6]`) e iniciar **Wave 23** (ASTC, `KeplerCompute`/Storage Images, `Fermi2D`/Blit2D, `GS`/`TCS`/`TES`, cache GPU, saves em disco) |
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
