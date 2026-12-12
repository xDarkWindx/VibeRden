# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-12 · branch `dev` (base `main` em `fde51d3`, Etapa 1.0 + Rodada 1 Waves 1–3 integradas)

---

## 1. Marco atual e fila

**Marco atual:** **Fase 0 em `main` (`fde51d3`) + Etapa 1.0 + Rodada 1 Waves 1–3 integradas na `dev`** (`viberden-cpu-interp` `1.1.1a`–`1.1.1c` com DP imm/reg, Load/Store, LL/SC, LSE com retry e `DC`/`IC`; `viberden-cpu-dynarmic` `1.2.1a`–`1.2.1c` + novo crate puro `viberden-cpu-oracle` com suíte diferencial real `verify_base_oracle` 12/12 + alinhamento natural em ordenadas/atômicas, escrita por passo, `IC IVAU` e rewind de `fault_pc`; `viberden-host-mem` `1.3.1a`–`1.3.1c` com `FastmemArena`, `HostPageProtectionTable`, sondagem VM OS e fila acotada de icache; `viberden-hos` `1.4.1a`–`1.4.1b` com `KPageTable`/`PublishedPageTable` e loaders puros `NRO0`/`MOD0`, `NPDM` Switch 1/2 e `NSO0`/LZ4; `viberden-hw-spec::maxwell` + `viberden-gpu-core::maxwell` `1.5.1a`–`1.5.1c` com Puller/GPFIFO, I2M/DMA e interpretador determinístico de MME com `MmeRegisterFile` transacional — 16 crates no workspace, `cargo xtask check` 6/6 GREEN com 842 testes em 33 suítes no Windows MSVC; +2 testes Unix-only em Linux x64).
Próximo marco: **Rodada 1 Wave 4** nas frentes paralelas (fechamento do andaime da Rodada 1 após parecer externo da Wave 3).

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Fase 1 — Andaime Switch 1 (64-bit)** | **Em andamento (Waves 1–3 integradas na `dev`; aguardando parecer externo da Wave 3)** | Wave 4 em paralelo: A (`1.1.1d` FP/SIMD), B (`1.2.1d` cobertura diferencial completa Load/Store/Atomics/FP), C (`1.3.1d` integração Fastmem/tradutor/coerência), D (`1.4.1c` scheduler/threads/SVCs/IPC), E (`1.5.1d` Maxwell 3D/Compute + estado gráfico) |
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
      (`verify-base`).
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
