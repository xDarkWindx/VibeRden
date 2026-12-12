# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-12 · branch `dev`

---

## 1. Marco atual e fila

**Marco atual (Fase 0 — Bloco 1 fechado na `dev`, delta B1 de `5b98073` + Bloco 2 pendentes):**
os bloqueantes **B2–B4**, **B1 entre submits + base de C8** e toda a seção **Imagem (I1–I6)** foram
fechados na `dev` com `cargo xtask check` verde (446 testes em 20 suítes, 0 mutantes sobreviventes
no código tocado, `[6/6] replay` no llvmpipe com `VK_LAYER_KHRONOS_validation` +
`SYNCHRONIZATION_VALIDATION`). Restam o novo delta de **B1** introduzido em `5b98073` (posição
`(WorkSeq, ordinal da operação)` para aliases dentro do mesmo submit), os contratos do Bloco 2
(**C8** restante, **C1**, **C7**, **C3–C5**, **C6**, **C9 + P4**, **C2**, alinhamento de
`async_pipeline_compile` e menores) em [`docs/tasks/fase0-review2-fixes.md`](tasks/fase0-review2-fixes.md)
e a validação em GPU física Windows (NVIDIA + AMD) antes da porta para `main` e **Fase 1**.
O desenho de [reutilização entre draws](architecture.md#741-o-que-um-acerto-de-cache-permite-economizar)
e de [residência](architecture.md#742-residência-e-descarte) passou por revisão de contrato
na `dev`. O [aceite](architecture.md#131-aceite-de-caches-e-custo-do-quadro) acompanha cada
consumidor real. Nenhum cache adicional é requisito da Fase 0.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Desenho arquitetural (`docs/architecture.md`)** | **Base promovida para `main`**. Revisões consolidadas na `dev` (§2, §3.1–§3.2, §4.2–§4.4, §5.3, §7.2–§7.4, §8.1, §8.4–§8.6.1, §9–§9.2, §10.1–§10.3, §11.1, §12–§13.1, §15) | Congelado até o fechamento do Bloco 2 / primeiros traces reais (ajustar §3, §5.3 e §8.4 só se o código exigir) |
| **2** | **Fase 0 / Lotes 0.1–0.4 — Fundação base (`build-info`, `types`, `policy`, `session`, `control`, `xtask`)** | **B3 fechado na `dev`** (wrapper controlado do `rustc`); pendentes **C3–C5** e alinhamento de `async_pipeline_compile` (§8.6.1) | Fechar C3–C5 e `async_pipeline_compile` em commits separados |
| **3** | **Fase 0 / Lote 0.5 — `viberden-memory-model`** | **B1 (entre submits) + base de C8 fechados na `dev`**; pendentes delta de `5b98073` (`(WorkSeq, ordinal)` no mesmo submit), **C8** restante e **P1** (pós-trace) | Fechar `(WorkSeq, ordinal)` em B1 e C8 restante (`watch_write_span` + remoção de dono) |
| **4** | **Fase 0 / Lote 0.6 — `.vrtrace` + `viberden-gpu-vk` mínimo (headless) + `viberden-cli replay`** | **B2, B4 e I1–I6 fechados na `dev`** (clear integral, sem auto-sobreposição/alias VB, filtro por valor, imagem intermediária + hash pré-WSI, Sync Validation, negociação RGBA8/BGRA8); pendentes **C1**, **C2**, **C6**, **C7**, **C9 + P4** | Fechar C1 (§7.4/§8.1), C7, C6, C9+P4 e C2; depois GPU física Windows (NVIDIA + AMD) |
| **5** | **Fase 1 — Andaime Switch 1 (64-bit)** | **Próximo da fila** | `InterpA64` + FFI `dynarmic-base` (`verify-base`) + kernel HOS mínimo + `nxdiag.nro` + `amberlith.nro` + 1 jogo 64-bit simples (`dynarmic-fast` só entra na Fase 2 atrás da porta de §6.2) |

**Decisões da revisão cruzada:**

| # | Ponto | Estado | Decisão registrada |
| --- | --- | --- | --- |
| **D1** | Base do `dynarmic` (§1.1, §6.2) | **Fechada** | Duas bibliotecas dinâmicas sob a mesma ABI C plana (`viberden_dynarmic_base` pré-`5531e8c5` + `viberden_dynarmic_fast` otimizado do `Vibeden`), no máximo uma por processo (`cpu_backend=interp\|dynarmic-base\|dynarmic-fast\|verify-base\|verify-fast`): `dynarmic-base` na Fase 1 e fallback permanente; `dynarmic-fast` só na Fase 2 após oráculo verde nas duas ABIs e fechamento das 4 correções de `289b7bc0`. |
| **D2** | Coluna "Fixado AGORA" (§12, §8.2) | **Fechada** | Separada em corretude/costuras estruturais (§8.2.1, fixas na Fase 0) vs ferramentas de bring-up (junto ao 1º consumidor na Fase 1/2) e lições de desempenho do `Vibeden` (§8.2.2, re-medidas nos primeiros traces reais). |
| **D3** | Layout de memória padrão (§6.3) | **Fechada** | Deriva da plataforma do título (Switch 1 / Switch 2), trocável via política e registrado no bloco fixo do log. |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 0/1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |
| **D5** | Lastro de buffer do guest na GPU (§8.5) | **Aberta (não bloqueia Fase 0/1)** | Manter a cópia no consumo como referência. Medir custo por draw no primeiro trace pesado. Só testar espelho ou importação se houver ganho plausível e prova de estabilidade até a última leitura (§8.5 e §9). |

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
