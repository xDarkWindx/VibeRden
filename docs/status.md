# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-12 · branch `dev` (base `main` em `d5f069c`, Rodada 2 Wave 1 integrada)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 + Etapa 1.0 + Rodada 1 Waves 1–4 promovidas para `main` (`d5f069c`); desenhos da Rodada 2 (`revisar/fase1-rodada2-desenhos@125757b`) aprovados pelos dois revisores externos (`0 [B]`); Rodada 2 — Wave 1 integrada na `dev` (`d52f8b3`: 1034 testes em 34 suítes, `verify_base_oracle` 21/21 incluindo `[D55]`, `cargo xtask check` 6/6 GREEN no Windows MSVC).**
Próximo marco: **Rodada 2 — Waves 2–3 (Degrau 1A: primeiro homebrew real `nxdiag.nro`)** — `ipc/{domain,gap_report,sm}`, serviços `fsp-srv`/`set:sys`/`time`/`applet`/`hid`, `svc_abi`/`runner`, `[D64]`, `viberden-cli run`/`inspect` + `HostSdFs` + `verify-base` dual-CPU.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Rodada 2 (Degrau 1A `nxdiag.nro`)** | **Wave 1 na `dev` (em revisão externa); Wave 2 em andamento** | Integrar Wave 2 (`ipc`, `[D64]`, `HostSdFs`/`args`, depois `services` + `svc_abi`/`runner`) e Wave 3 (`viberden-cli run`/`inspect` + micro-NROs + `nxdiag.nro` real) |
| **2** | **Validação física AMD (Windows)** | **Aberto (paralelo, não bloqueia Fase 1 em `exact`)** | Rodar `tools/windows/viberden.ps1 gate -Gpu amd` quando houver GPU AMD disponível; obrigatório pela porta de dois fabricantes antes de qualquer padrão relaxado |
| **3** | **Fase 2 — Switch 2 (NX2)** | **Após critério de saída da Fase 1** | Famílias não-gráficas de `amberlith-ounce` (NPDM `0x300`, 12 GB, serviços NX2) → Pokopia → Ocarina → FE → Bananza; re-medição de otimizações adiadas (P1–P3, consolidação de pousos, residência/caches) apenas sobre traces representativos (§13.1) |

**Decisões em aberto:**

| # | Ponto | Estado | Decisão pendente |
| --- | --- | --- | --- |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |
| **D5** | Lastro de buffer do guest na GPU (§8.5) | **Aberta (não bloqueia Fase 1)** | Manter a cópia no consumo como referência. Medir custo por draw no primeiro trace pesado. Só testar espelho ou importação se houver ganho plausível e prova de estabilidade até a última leitura (§8.5 e §9). |

---

## 2. Critério de saída do andaime Switch 1 (porta para Switch 2)

O Switch 1 existe **exclusivamente como andaime de bring-up** (oráculo de hardware aberto). Fora
de escopo nesta fase: A32, desempenho em Switch 1 e compatibilidade ampla de Switch 1.

- [ ] `GGLinnk/nxdiag` (`nxdiag export`) gerando `report.json` limpo (SVCs, `svcGetInfo`,
      `svcQueryMemory`, serviços básicos, FS e bring-up `deko3d`).
- [ ] `scarletnx/amberlith` (NRO Switch 1 / `deko3d`) passando (`cpu`, `kernel`, `display`,
      `service`, `graphics`, `blit2d`) com conferência diferencial `InterpA64` vs `dynarmic-base`
      (`verify-base`). *Refs de consulta em `Vibeden` (Degrau 1B): `e7749e51` (NEON `SQRSHL/SQDMLAL/SQRSHRN`), `bb3f4cc8` (TCS/PRET/ClipDistance), `e6822ae5` (MaxwellDMA linhas pitched invertidas e slices de volume).*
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
