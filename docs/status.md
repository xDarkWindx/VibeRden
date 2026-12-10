# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-10 · branch `dev`

---

## 1. Marco atual e fila

**Marco atual (Fase 0 — Fundação):** Lotes 0.1–0.5 e as duas rodadas de auditoria/revisão
fechadas na `dev` (`cargo xtask check` verde com 200 testes em 13 suítes e 6 crates puros
cross-checked; mutação `595df90..HEAD` com `caught=430, missed=0, timeout=0, unviable=45`; revisão
independente aprovada sem achados bloqueantes ou importantes). Próximo passo: **Lote 0.6**
(`.vrtrace` + `viberden-gpu-vk` mínimo headless).

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Desenho arquitetural (`docs/architecture.md`)** | **Fechado e promovido para `main`** (costuras e contratos da Fase 0 atualizados na `dev`) | Concluído; Fase 0 fechada para Lote 0.6 |
| **2** | **Fase 0 / Lotes 0.1–0.4 — Fundação base (`build-info`, `types`, `policy`, `session`, `control`, `xtask`)** | **Fechado na `dev`** (auditoria forense encerrada: `clippy::unreachable` negado, `opt_level`/rustflags no log, `SessionLifecycle` atômico, `SurfacePlan`, vínculo de `SessionId`, limites estruturais e `xtask` fail-closed com 0 mutantes sobreviventes) | Base pronta para Lote 0.6 |
| **3** | **Fase 0 / Lote 0.5 — `viberden-memory-model`** | **Fechado na `dev`** (auditoria forense encerrada: `AddressSpace::map` coalescido, `ContentEpochClock`, `watch_write_ranges`, `page_landings` por dono, `ReadTrapMode::Verify`, desarme por sub-faixa e guardas de produtor estrangeiro; 0 mutantes sobreviventes) | Base pronta para Lote 0.6 |
| **4** | **Fase 0 / Lote 0.6 — `.vrtrace` + `viberden-gpu-vk` mínimo (headless)** | **Próximo da fila** | Trace sintético (clear + quad) gerado em código reexecutando em `VK_EXT_headless_surface` com Validation Layers e teste de round-trip |
| **5** | **Fase 1 — Andaime Switch 1 (64-bit)** | Futuro | `InterpA64` + FFI `dynarmic-base` (`verify-base`) + kernel HOS mínimo + `nxdiag.nro` + `amberlith.nro` + 1 jogo 64-bit simples (`dynarmic-fast` só entra na Fase 2 atrás da porta de §6.2) |

**Decisões da revisão cruzada:**

| # | Ponto | Estado | Decisão registrada |
| --- | --- | --- | --- |
| **D1** | Base do `dynarmic` (§1.1, §6.2) | **Fechada** | Duas bibliotecas dinâmicas sob a mesma ABI C plana (`viberden_dynarmic_base` pré-`5531e8c5` + `viberden_dynarmic_fast` otimizado do `Vibeden`), no máximo uma por processo (`cpu_backend=interp\|dynarmic-base\|dynarmic-fast\|verify-base\|verify-fast`): `dynarmic-base` na Fase 1 e fallback permanente; `dynarmic-fast` só na Fase 2 após oráculo verde nas duas ABIs e fechamento das 4 correções de `289b7bc0`. |
| **D2** | Coluna "Fixado AGORA" (§12, §8.2) | **Fechada** | Separada em corretude/costuras estruturais (§8.2.1, fixas na Fase 0) vs ferramentas de bring-up (junto ao 1º consumidor na Fase 1/2) e lições de desempenho do `Vibeden` (§8.2.2, re-medidas nos primeiros traces reais). |
| **D3** | Layout de memória padrão (§6.3) | **Fechada** | Deriva da plataforma do título (Switch 1 / Switch 2), trocável via política e registrado no bloco fixo do log. |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 0/1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |
| **D5** | Lastro de buffer do guest na GPU (§8.5) | **Aberta (não bloqueia Fase 0/1)** | Cópia por binding (`exact`) vs import sem cópia vs espelho versionado por página. No `Vibeden` o item custa 3,8–6,7 ms por quadro do `back`. Recomendado: espelho; decide o experimento de §8.5 no primeiro trace pesado. |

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
