# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-14 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–16 integradas)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–15 + Deltas aprovadas por unanimidade (`0 [B]`, `#160`/`#163`); Wave 16 + Delta-1 + Delta-2 (`b0462a3`..`b9ed0a3`, 18 commits de código/ferramentas, `1650` testes em `37` suítes, `cargo xtask check` 7/7 GREEN + Android clippy + `--no-default-features` clippy + 6/6 `--self-test` Python + AST PowerShell + E2E `viberden.ps1 run`, `927` mutantes pegos / `0` sobreviventes, revisão interna `APROVADO 0 [B]`) integrada na `dev` aguardando fechamento externo (`#165`):** fecha integralmente `#169 [B3/B5]`, `[B3/B6]`, `[B4]`, `[B5]`, `[B6]`, `[B7 Unix]`, `[D1]` e `[D2]` (saúde/erros GPU/SVC/faults ao vivo no `status` invalidando `benchmark_valid` no 1º erro, `log_tail` ao vivo com `--log-file` e fail-closed desconectado, `gaps` fail-closed, propagação completa de `runtime` + `quit` no `verify-base`, 1º present como referência com `first_frame_latency_ms` separado e streaming incremental de CSV por delta de `draws_3d`/`clears_3d`, evidência positiva de `[Health]`/`[Exit]` no `perf_report.py`, erros de I/O em `--dump-failed-shaders` preservando a causa de tradução + gate pré-boot/emissão periódica de `--stats-window`, posse/identidade `(dev, ino)` de socket Unix sem remover path ocupado, e filtro de `*.err.txt` no `shader sweep`).
Próximo marco: **Wave 17** (já pré-construída em worktrees paralelos com `229` mutantes pegos / `0` sobreviventes): (1) shaders `amberlith` (`FMNMX.FTZ`, `F2F F16`, fix `F2I` neg/abs bit 45/49, `LDC` dinâmico — `intmath` `48/48`) + blend completo Maxwell 3D (`blend` `13/13` + `depth` `31/31`, `340 submits_ok`); (2) serviços HOS de bring-up comercial Switch 1 (`lm`, evento foco `AM` + `SetTerminateResult` + `time cmd 300`, `pctl*` — `Ikaruga` 59,1M, `Into the Breach` 58,1M, `Lovers` 172,1M passos).

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C jogo comercial)** | **Wave 16 Delta-2 (`b9ed0a3`, `1650` testes, revisão interna `0 [B]`, fechando `#169 [B3]..[B7]`/`[D1]`/`[D2]`) aguardando fechamento externo (`#170` já aprovou Delta-1)** | Após aprovação externa do Wave 16 Delta-2: integrar Wave 17 (`intmath 48/48` + `blend 13/13` + `depth 31/31` + `TRANSLATOR_REVISION = 7` + `lm`/`AM`/`pctl*`) |
| **2** | **Validação física AMD (Windows)** | **Aberto (paralelo, não bloqueia Fase 1 em `exact`). Lacuna conhecida (`#158 D-Δ14-1`): Z24 (`0x14`/`0x16`) usa `VK_FORMAT_D24_UNORM_S8_UINT` nativo e falha fechado (`maxwell3d_zeta_d24_unsupported_on_device`) em GPUs sem `D24_UNORM_S8_UINT` (hipótese AMD RDNA)** | Rodar `tools/windows/viberden.ps1 gate -Gpu amd` quando houver GPU AMD disponível; antes do gate AMD / promoção Fase 2, fechar Z24 sem D24 nativo (D32 + quantização `FragDepth` 24-bit no shader, persistência f32 no host sem volta quantizada, ou política relaxada explícita com contador) |
| **3** | **Fase 2 — Switch 2 (NX2)** | **Após critério de saída da Fase 1** | Famílias não-gráficas de `amberlith-ounce` (NPDM `0x300`, 12 GB, serviços NX2) → Pokopia → Ocarina → FE → Bananza; re-medição de otimizações adiadas (P1–P3, consolidação de pousos, residência/caches) apenas sobre traces representativos (§13.1). *Refs `Vibeden` (8 GB VRAM / `dynarmic-fast`): `8f45ec86` (`GC_V2` ASTC/ImagePool), `77d67f89` (present lazy), `eab623bb` (`EDEN_SIMULATE_VRAM_MIB` + VMA 64 MiB), `5531e8c5` (Fritchii v6.5 JIT).* |

**Decisões em aberto:**

| # | Ponto | Estado | Decisão pendente |
| --- | --- | --- | --- |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |
| **D5** | Lastro de buffer do guest na GPU (§8.5) | **Aberta (não bloqueia Fase 1)** | Manter a cópia no consumo como referência. Medir custo por draw no primeiro trace pesado. Só testar espelho ou importação se houver ganho plausível e prova de estabilidade até a última leitura (§8.5 e §9). |

---

## 2. Critério de saída do andaime Switch 1 (porta para Switch 2)

O Switch 1 existe **exclusivamente como andaime de bring-up** (oráculo de hardware aberto). Fora
de escopo nesta fase: A32, desempenho em Switch 1 e compatibilidade ampla de Switch 1.

- [x] `GGLinnk/nxdiag` (`nxdiag export`) gerando `report.json` limpo (33.951 B, 7/7 categorias em
      `dynarmic`: `Storage` 14/14 good, `GPU` 9/10 good, `System Info` 19 good; `verify-base`
      17.233 instruções sem divergência até `InterpA64::UnsupportedInstruction(0x6ebea7de)`).
- [ ] `scarletnx/amberlith` (NRO Switch 1 / `deko3d`) passando (`cpu`, `kernel`, `display`,
      `service`, `graphics`, `blit2d`) com conferência diferencial `InterpA64` vs `dynarmic-base`
      (`verify-base`). *Refs de consulta em `Vibeden` (Degrau 1B / `dynarmic-base`): `e6822ae5` (MaxwellDMA linhas pitched invertidas e slices de volume), `bb3f4cc8` (TCS/PRET/tess/ClipDistance), `e7749e51` (NEON `SQRSHL/UQRSHL/SQDMLAL/SQDMLSL/SQDMULL/SQRSHRN`), `4853bb58` (`SDIV32/0`, SM4 ptr, `SQSHLU`, `FRINT`/`FRSQRTE` IXC, `MRS CNTVCT/DAIF`), `02886061` (`VK_FORMAT_R64_UINT`/`R64_SINT`).*
- [ ] 1 jogo 64-bit simples de Switch 1 abrindo com imagem certa no modo `exact` (Windows + Vulkan).
- [ ] Captura e replay determinístico (`.vrtrace`) funcionando com round-trip validado
      (`replay --record --record-from N` com hashes idênticos).

Fechando os itens acima → **Switch 2 (NX2) vira alvo de primeira classe**: famílias não-gráficas de
`amberlith-ounce` (NPDM `0x300` + 12 GB + serviços NX2) → Pokopia → Ocarina → FE → Bananza.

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
