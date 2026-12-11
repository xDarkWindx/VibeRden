# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-11 · branch `dev`

---

## 1. Marco atual e fila

**Marco atual (Fase 0 — Fundação fechada na `dev`):** Lotes 0.1–0.6 concluídos na `dev`
(`cargo xtask check` verde com 401 testes em 19 suítes, 7 crates puros cross-checked em Windows e
Android + 3 crates Rust não-puros sem ponte C++ em Windows com `clippy -D warnings`, estágio `[6/6] replay`
obrigatório executando `.vrtrace` sintético clear + quad sobre `VK_EXT_headless_surface` +
`VK_LAYER_KHRONOS_validation` com round-trip `--record-from 2` no llvmpipe; revisões externas
`81ace2b` e auditorias `07830b6` e `197676d` — todos os 9 achados — fechadas com 0 mutantes
sobreviventes e revisões independentes aprovadas).
Próximo passo: porta para `main` (quando solicitada) e **Fase 1 — Andaime Switch 1 (64-bit)**.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Desenho arquitetural (`docs/architecture.md`)** | **Fechado e promovido para `main`** (costuras e contratos da Fase 0 atualizados na `dev`) | Concluído; Fase 0 fechada na `dev` |
| **2** | **Fase 0 / Lotes 0.1–0.4 — Fundação base (`build-info`, `types`, `policy`, `session`, `control`, `xtask`)** | **Fechado na `dev`** (auditorias encerradas: `BuildIdentity` confirmado no binário final via `OUT_DIR` com `rustflags` em `argv` exato, `--codegen` e `--cfg debug_assertions` sticky; `SessionLifecycle` atômico com `Unclean` em `remaining_armed > 0` invalidando benchmark; `SurfacePlan` vinculado a revisão e `SessionId`; `QuiescentPoint` obrigatório sem `policies_mut`; `xtask` fail-closed exigindo `binary_confirmed=true`; 0 mutantes sobreviventes) | Pronto para porta `main` / Fase 1 |
| **3** | **Fase 0 / Lote 0.5 — `viberden-memory-model`** | **Fechado na `dev`** (auditorias encerradas: `AddressSpace::map` coalescido, `ContentEpochClock`, `watch_write_ranges`, `page_landings` por dono, `ReadTrapMode::Verify`, pouso transacional `complete_readback_landing_with` preservando retry em falha de staging e desarme parcial com `completed_fence_seq`; 0 mutantes sobreviventes) | Pronto para porta `main` / Fase 1 |
| **4** | **Fase 0 / Lote 0.6 — `.vrtrace` + `viberden-gpu-vk` mínimo (headless) + `viberden-cli replay`** | **Fechado na `dev`** (`viberden-gpu-core` `.vrtrace` v1 `lz4_flex` + `XXH3-128` + `TraceReplaySession` + `--record-from K` com chave física e rejeição fail-closed de imagem não inicializada, pré-corte ou suja por `CpuWrite` sem re-clear; `viberden-gpu-vk` Vulkan 1.3 `dynamicRendering`/`timelineSemaphore`/`VK_EXT_headless_surface` + Validation Layers rejeitando `LOAD` em imagem `UNDEFINED`, com retenção em falha de espera/idle e rollback de handles abortados; `viberden-cli replay` rejeitando políticas não-padrão não implementadas na Fase 0, com checagem de colisões + publicação atômica pós-round-trip e `[6/6] replay` obrigatório; 0 mutantes sobreviventes; cross-check Windows `clippy -D warnings` verde em todos os 10 crates Rust) | Validação em GPU física Windows (NVIDIA + AMD) quando disponível |
| **5** | **Fase 1 — Andaime Switch 1 (64-bit)** | **Próximo da fila** | `InterpA64` + FFI `dynarmic-base` (`verify-base`) + kernel HOS mínimo + `nxdiag.nro` + `amberlith.nro` + 1 jogo 64-bit simples (`dynarmic-fast` só entra na Fase 2 atrás da porta de §6.2) |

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
