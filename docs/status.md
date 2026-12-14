# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-13 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Waves 1–14 integradas)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); Rodada 2 Waves 1–13 + Deltas (`70d19b5`..`1b0fe15`) aprovadas por unanimidade pelos dois revisores externos (`0 [B]`); Rodada 2 — Wave 14 (`1b0fe15`..`HEAD`, 1546 testes em 37 suítes, `cargo xtask check` 7/7 GREEN + Android clippy PASS, revisão interna `0 [B]`) integrada na `dev` em 3 trilhas: (1) `viberden-shader` `BFE.BREV` (`OpBitReverse`), `TRANSLATOR_REVISION = 5` + corpus golden de 10 fixtures, fall-off de `EXIT` predicado (`[D-Δ13-1]`), e família de textura Maxwell `TLDS`/`TXD`/`TXQ` (com correção do jacobiano 2D intercalado `dPdx`/`dPdy`); (2) `viberden-gpu-core`/`gpu-vk` teste de stencil Maxwell 3D (two-sided ops, formatos ZETA `0x14`/`0x16`/`0x17`/`0x19` em convenção NVIDIA MSB→LSB, clear de stencil), limite LRU da `PipelineCompilePool` (`DEFAULT_MAX_COMPILED_PIPELINES = 256`, `D-W12-2`/`D-W8B-3`) e stream de vértices por instância (`divisor == 1`); (3) `viberden-hos`/`viberden-cli` split puro `build_romfs_layout` + `HostDirRomFsStorage` lazy + `viberden-cli run --exefs-dir <dir> [--romfs-dir <dir>]` validado E2E em `interp`/`dynarmic`/`verify-base`. `amberlith-1.31.0.nro` (`detailed graphics`, RTX 5060 Ti): `selfcheck` 16/16, `support` 95/95, `reference` 450/450, `cpu` 38/38, `clear` 7/7, `format` 64/64, `raster` 10/10, `intmath` saltou de `3/3` setup para `16 pass / 0 fail` (13 draws GPU reais passando bit-a-bit — `POPC`, `FLO`, `BFE.BREV`, shifts, bitwise, div/rem — até fail-closed em `offset 0x03c8: I2F`).**
Próximo marco: **aprovação externa da Wave 14** + **Wave 15** (`I2F` completo + texturas bindless `TEX_b`/`TLD_b` + SSBO/image/compute `LDG`/`STG`/`RED`/`SULD`/`SUST`/`LDS`/`STS`/`BAR`/`MEMBAR`, MRT + VS typed inputs em `gpu-vk`, e primeiro teste de Degrau 1C via `--exefs-dir`/`--romfs-dir`).

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro` → 1B `amberlith.nro` → 1C jogo comercial)** | **Waves 1–13 + Deltas aprovadas por unanimidade (`1b0fe15`); Wave 14 (`1b0fe15`..`HEAD`, 1546 testes, `amberlith` `detailed` `intmath` `16 pass / 0 fail` até `I2F` em `0x03c8`, CLI `--exefs-dir`/`--romfs-dir` pronto) na `dev` em revisão externa** | Aguardar aprovação da Wave 14 e abrir Wave 15 (`I2F` + `TEX_b`/`TLD_b` + SSBO/image/compute, MRT/VS typed inputs, e bring-up Degrau 1C) |
| **2** | **Validação física AMD (Windows)** | **Aberto (paralelo, não bloqueia Fase 1 em `exact`)** | Rodar `tools/windows/viberden.ps1 gate -Gpu amd` quando houver GPU AMD disponível; obrigatório pela porta de dois fabricantes antes de qualquer padrão relaxado |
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
