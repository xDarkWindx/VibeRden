# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-15 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–21 + Wave 22 Parte 1 + Wave A32-1 aprovadas por unanimidade; Wave 22A + Wave A32-2 + deixas integradas na `dev`)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–21 (`#237`/`#248`), Wave 22 Fundação (`#243`/`#249`), Wave 22 Parte 1 + Delta-1 (`9a4b3b5..09f008e`, `#260`/`#261`) e Wave A32-1 + Delta-1 (`09f008e..7d12c3d`, `#264`/`#267`/`#268`) aprovadas por unanimidade (`0 [B]`) na `origin/dev`; Wave 22-Deixas (`7281ea2..51d9373`), Wave 22A (`dd676d2..38af03f`), `D-A32W1-2/3` (`197f6d6..0a90a5b`) e Wave A32-2 (`6e22590..92c721d`) aprovadas internamente (`0 [B]`) e integradas na `dev`:**
- **Wave 22A — ALU / FP16 / `PackHalf2x16` (`dd676d2..38af03f`, `265/0` mutantes):** `PackHalf2x16` bitwise IEEE-754 RN (`TRANSLATOR_REVISION 13 → 14`, fechando `D-W17-2`), `LOP3_reg` `dest_pred` + `IADD.CC`/`IADD.X` (`cc_carry` em SSA/BRA/CFG), `LEA.HI` (aritmética 32-bit + guarda `scale == 0`) + `FSWZADD` (`SubgroupLocalInvocationId & 3`), e os 19 encodings FP16 (`HADD2`/`HMUL2`/`HFMA2`/`HSET2`/`HSETP2`) em `lower_fp16.rs`.
- **Wave A32-1 + Delta-1 (`09f008e..7d12c3d`, `#264`/`#267`/`#268` unânime, `1.215/0` mutantes) + `D-A32W1-2/3` (`197f6d6..0a90a5b`, `11/0` mutantes):** `dynarmic-base` A32 vendored (`PATCHES.md`), ABI C A32 aditiva (`flags == 0` preservado), `CpuCoreA32<E>`, `InterpA32<E>` (fail-closed `CPSR.E=1` e `ITSTATE!=0`), alinhamento de PC fail-closed em `create`/`set_context` (`D-A32W1-3`). *(Pendente para próximo bloco: `D-A32W1-1` vetores golden VFP/NEON32 gerados por `qemu-arm -cpu cortex-a57`.)*
- **Wave A32-2 — HOS 32-bit completo (`6e22590..92c721d`, `619/619` testes, `0 missed` mutantes):** `KPageTable` 32-bit (`Bit32`/`Bit32WithoutAlias`, `Switch2` rejeita 32-bit fail-closed), cross-validation NPDM `exefs.rs`, `ipc/wire.rs` exclusive end `base + size <= address_limit`, tabela declarativa única `SVC_ABI_TABLE` (38 SVCs conferidos contra `*64From32`), `GuestMachineA32` (dispatch estático + `#50 [B]` + `--control-tcp`/`--frame-tcp`/`--stats`), `guest_arch=a64|a32` em `[Policy] effective:`, e portão sintético ARM+Thumb-2 ExeFS rodando idêntico em `InterpA32` e `DynarmicA32` ao vivo.
- **Wave 22 Parte 1 + Delta-1 (`9a4b3b5..09f008e`, `#260`/`#261` unânime) + Wave 22-Deixas (`7281ea2..51d9373`, `16/0` mutantes):** `22-HosCpu`, `22-VrTrace` (`LiveTraceRecorder::record_capture_drop` fail-closed), `22-HwSpec` (42 formatos TIC), `22-CpuDynarmic` (25 testes diferenciais + `TBX`/`FRECP`/`FRSQRTE`), `22-HosCommercial` (`pl:u` fail-closed sem backing + `ssl::SetHostName` >256 B fail-closed + `sfdnsres`/`nsd:u`), e `22B` (bindings determinísticos `[B2]`, `LDG`/`STG`/`ATOM`/`RED`/`LDL`/`STL`/`LDS`/`STS`/`BAR`/`MEMBAR`, guarda `OpArrayLength` + `verify_ssbo_hi_reg` + `reject_overlapping_writable_ssbos` + writeback por spans alterados, `MANDATED_EARLY_Z` + `[VkDepthFallback]`). Validação física 2 fabricantes: **AMD RX 9070 XT** (`amberlith-1.31.0.nro` `1.040/1.040` PASS até `lod` — `stencil 56/56`, `fixed 36/36`, `depth 31/31`, `texture 12/12`, `service_gaps=0`; `.vrtrace` round-trip `--validation` 0 erros; `8/8` `rtx_w22b_*`) e **NVIDIA RTX 5060 Ti** (`610.88`, `#257`: `8/8` `rtx_w22b_*` PASS).

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C catálogo Switch 1 + A32)** | **Wave 22A + Wave A32-2 + deixas integradas na `dev` (`92c721d`); Wave 22C (texturas/TIC/TSC/BCn → `amberlith lod`) e deixas `D-W22P1-2/3` em andamento** | Submeter Wave 22A + Wave A32-2 à revisão externa; integrar e validar ao vivo na RX 9070 XT a **Wave 22C** (`amberlith lod` 100% PASS) + fechamento das deixas `viberden-gpu-vk` (`D-W22P1-1`/`D-W22P1-6`/`#261 [D]`) |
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
