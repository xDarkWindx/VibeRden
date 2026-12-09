# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-09 · branch `dev`

---

## 1. Marco atual e fila

**Marco atual (Fase 0 — Fundação):** desenho revisado (`D1`–`D3` fechadas, `[B]` da revisão corrigidos);
subir o esqueleto do workspace Rust mínimo com as peças baratas e difíceis de retroajustar (ciclo
de sessão, 10 fatos tipados, `Handle<Domain>`, tabela de políticas, protocolo `viberden-control`,
formato `.vrtrace` sintético) antes do andaime Switch 1.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Desenho arquitetural (`docs/architecture.md`)** | `D1`–`D3` fechadas; `[B]` da revisão corrigidos na `dev` (falta conferência de segundo agente); `[D]` pendentes em [`docs/tasks/plan-review.md`](tasks/plan-review.md) | Planejador confere as correções, decide os `[D]` e apaga o arquivo; fast-forward `main` a pedido do usuário. Item 3 já pode abrir na `dev` |
| **2** | **Setup de branches + licença (`LICENSE`, `dev`)** | Branch `dev` criada | Adicionar `LICENSE` (GPL-3.0-or-later) no início do workspace |
| **3** | **Fase 0 — Esqueleto do workspace Rust** | Próximo na fila | Criar crates puros (`types`, `policy`, `session`, `control`) + comando único de verde (`cargo test` + `cargo check --target x86_64-pc-windows-msvc`) |
| **4** | **Fase 0 — `.vrtrace` + `viberden-gpu-vk` mínimo (headless)** | Aguardando item 3 | Trace sintético (clear + quad) reexecutando em `VK_EXT_headless_surface` com Validation Layers e teste de round-trip |
| **5** | **Fase 1 — Andaime Switch 1 (64-bit)** | Futuro | Interpretador A64 + FFI `dynarmic` (`base` + `fast`) + kernel HOS mínimo + homebrew sintético + 1 jogo 64-bit simples |

**Decisões da revisão cruzada:**

| # | Ponto | Estado | Decisão registrada |
| --- | --- | --- | --- |
| **D1** | Base do `dynarmic` (§1.1, §6.2) | **Fechada** | Duas bibliotecas dinâmicas sob a mesma ABI C plana (`viberden_dynarmic_base` pré-`5531e8c5` + `viberden_dynarmic_fast` otimizado do `Vibeden`), política `cpu_backend=interp\|dynarmic-base\|dynarmic-fast\|verify`: `dynarmic-base` padrão na Fase 1 (bring-up) e fallback permanente para bissecção; `dynarmic-fast` vira padrão na Fase 2 após oráculo verde nas duas ABIs e correção dos 4 testes de `c1374ad4`. |
| **D2** | Coluna "Fixado AGORA" (§12, §8.2) | **Fechada** | Separada em corretude/costuras estruturais (§8.2.1, fixas na Fase 0) vs lições de desempenho do `Vibeden` (§8.2.2, movidas para re-medição nos primeiros traces reais). |
| **D3** | Layout de memória padrão (§6.3) | **Fechada** | Deriva da plataforma do título (Switch 1 / Switch 2), trocável via política e registrado no bloco fixo do log. |
| **D4** | Onde rodam os traces reais (§9, §13) | **Aberta (não bloqueia Fase 0/1)** | Fechar antes do primeiro trace comercial (fim da Fase 1 / Pokopia): armazenamento privado acessível às sessões na nuvem vs runner na máquina Windows do usuário, mais teto para itens aguardando validação no alvo. |

---

## 2. Critério de saída do andaime Switch 1 (porta para Switch 2)

O Switch 1 existe **exclusivamente como andaime de bring-up** (oráculo de hardware aberto). Fora
de escopo nesta fase: A32, desempenho em Switch 1 e compatibilidade ampla de Switch 1.

- [ ] Suíte de homebrew sintético AArch64 (`libnx` / `deko3d`) passando com conferência diferencial
      `InterpA64` vs `DynarmicA64`.
- [ ] 1 jogo 64-bit simples de Switch 1 abrindo com imagem certa no modo `exact` (Windows + Vulkan).
- [ ] Captura e replay determinístico (`.vrtrace`) funcionando com round-trip validado
      (`replay --record --record-from N` com hashes idênticos).

Fechando os 3 itens → **Switch 2 (NX2) vira alvo de primeira classe**: Pokopia → Ocarina → FE →
Bananza.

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
| *(nenhum ainda)* | — |
