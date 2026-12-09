# Status vivo do VibeRden

Painel único de estado (sobrescrever no lugar; concluiu → remove; histórico fica no `git`).
Princípios obrigatórios em [`PRINCIPLES.md`](../PRINCIPLES.md) e desenho atual em
[`docs/architecture.md`](architecture.md).

Atualizado: 2026-12-09 · branch `main`

---

## 1. Marco atual e fila

**Marco atual (Fase 0 — Desenho & Fundação):** revisar e aprovar `docs/architecture.md`, criar o
workspace Rust mínimo com as peças baratas e difíceis de retroajustar (ciclo de sessão, 10 fatos
tipados, `Handle<Domain>`, tabela de políticas, protocolo `viberden-control`, formato `.vrtrace`
sintético) antes de subir o andaime Switch 1.

| Prioridade | Item | Estado | Próximo passo |
| --- | --- | --- | --- |
| **1** | **Revisão do desenho (`docs/architecture.md`)** | Revisão cruzada feita em 2026-12-09 contra os commits de 29/11 a 09/12 do `dev` do `Vibeden` (984 commits, 510 de código); lacunas aditivas já aplicadas no doc | Usuário decide os 4 pontos abaixo e aprova antes de criar `Cargo.toml` |
| **2** | **Setup de branches + licença (`LICENSE`, `dev`)** | Pendente aprovação | Criar `LICENSE` (GPL-3.0-or-later) e branch `dev` (se confirmado) |
| **3** | **Fase 0 — Esqueleto do workspace Rust** | Aguardando item 1 | Criar crates puros (`types`, `policy`, `session`, `control`) + CI local (`cargo test` + `cargo check --target x86_64-pc-windows-msvc`) |
| **4** | **Fase 0 — `.vrtrace` + `viberden-gpu-vk` mínimo (headless)** | Aguardando item 3 | Trace sintético (clear + quad) reexecutando em `VK_EXT_headless_surface` com teste de round-trip |
| **5** | **Fase 1 — Andaime Switch 1 (64-bit)** | Futuro | Interpretador A64 + FFI `dynarmic` + kernel HOS mínimo + homebrew sintético + 1 jogo 64-bit simples |

**Decisões pendentes da revisão (mudam escolhas já escritas; nenhuma foi aplicada):**

| # | Ponto | O que o plano diz hoje | Recomendação da revisão | Evidência |
| --- | --- | --- | --- | --- |
| **D1** | Base do `dynarmic` (§1.1, §6.2) | Partir da árvore otimizada do `Vibeden` | Partir da árvore anterior a `5531e8c5` e trazer cada otimização como passo próprio, com chave `cpu_jit_off` e oráculo verde nas duas ABIs | 7.555 linhas em 38 arquivos em 4 dias; defeito `4bcd3ca3` só achado pelo oráculo; 4 testes passavam com a correção revertida (`c1374ad4`); a Fase 1 proíbe otimizar desempenho em Switch 1 |
| **D2** | Coluna "Fixado AGORA" (§12, §8.2) | Fixa no dia 1 também ajustes de desempenho medidos no `Vibeden` | Manter fixas só as invariantes de corretude; mover tamanhos de tabela, `CNTPCT`, flush mid-stream, GPL, bitmap de 2 níveis e `align(64)` generalizado para "lições a re-medir no primeiro trace" | `PRINCIPLES.md` ("teto medido antes de arquitetar"); no `Vibeden` o `UniformPool` foi de 2048 a 8192 slots e voltou no mesmo dia por estourar o L2 (`e7713307` → `346935d1`) |
| **D3** | Layout de memória padrão (§6.3) | Não dizia; a revisão escreveu "deriva da plataforma do título" | Confirmar ou trocar por configuração explícita | `Vibeden 3cf42171` (8 GB num título de 12 GB); a causa por `svcGetInfo` ainda é hipótese lá |
| **D4** | Onde rodam os traces reais (§9, §13) | Traces de jogos comerciais ficam fora do repositório | Escolher: armazenamento privado que as sessões na nuvem alcançam, ou runner na máquina do usuário; e fixar um teto para itens "aguardando validação no alvo" | No `Vibeden`, 51 commits entraram no `dev` "devendo a rodada no Windows" (relato de subagente) e o Bananza ficou 10 dias sem rodar |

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
