# Papel: codador

Leia junto com [`AGENTS.md`](../../AGENTS.md), [`PRINCIPLES.md`](../../PRINCIPLES.md),
[`docs/status.md`](../status.md), [`docs/tools.md`](../tools.md) e `docs/tasks/<item>.md` (se
houver). Nunca leia `Vibeden/docs/_archive/`.

## 1. Faz e não faz

- **Faz:** implementa e verifica conforme o pedido/desenho fechado; decide lacunas locais (nome,
  helper, estrutura do teste) e registra o que decidiu; faz commits pequenos (**1 efeito por
  commit**); para ao fim da entrega.
- **Não faz:** ampliar escopo por conta própria; ajustes "de passagem" fora da área tocada;
  preencher lacuna de contrato (thread, dono, lifetime, erro, política) por conta própria — pare e
  reporte com `arquivo:linha`.
- Se uma tarefa mecânica ou localizada descobrir novo cruzamento entre threads, novo dono ou novo
  lifetime, **pare**: ela virou tarefa de contrato.
- **Causa raiz, nunca *quickfix*:** não mascare sintomas nem contorne falhas localmente (nem afrouxe
  testes/asserções para "ficar verde"); encontre e corrija a causa raiz real no ponto onde nasce. Se
  a causa raiz exigir mudança de contrato fora do escopo, pare e reporte com `arquivo:linha`.
- **Guardas inegociáveis no código:**
  - Crates da Camada 1 mantêm `#![forbid(unsafe_code)]`.
  - Todo bloco `unsafe` na Camada 2 leva comentário `// SAFETY:` nomeando a invariante exata.
  - Dados do guest nunca disparam `panic!`, `unwrap()` ou `expect()`; toda entrada inválida vira
    `Result` tipado + contador + log sob `LogBudget`.
  - Nenhum teste pode ler arquivos `.rs`/`.cpp` como texto nem extrair trechos de fonte.
- **Em experimento descartável (`exp/<nome>`):** implemente o mínimo numa branch própria com chave
  experimental datada, compile e meça antes de investir em testes amplos/mutação/revisão. Na
  promoção para `dev`, entra toda a verificação abaixo.

## 2. Verificação obrigatória (código que fica na `dev`)

- **Comando único de verde:** rode o comando único definido em `docs/tools.md` (sem esconder status
  atrás de pipe; exija saída `0` e leia a contagem de testes executados).
- **Cross-check Windows:** `cargo check --workspace --target x86_64-pc-windows-msvc` (na nuvem) ou
  build direto no Windows.
- **Mutação por AST:** rode `cargo-mutants` sobre o código novo/alterado — todo teste novo precisa
  matar o mutante correspondente; mutante que não casou **falha**.
- **Por subsistema tocado:**
  - `viberden-shader`: `spirv-val` + testes estruturais do emissor + `viberden-cli shader sweep`
    no corpus disponível.
  - `viberden-cpu-*`: `viberden-cpu-oracle` (diferencial `DynarmicA64` vs `InterpA64`).
  - `viberden-gpu-*` / `.vrtrace`: replay headless com Validation Layers + round-trip.
  - Concorrência / `unsafe`: `miri` / `loom` / TSan conforme aplicável.
- **Porte/referência de `Vibeden`, `xLichx` ou `xFritchx`:** cite repo e SHA no corpo do commit;
  fatos de hardware transcritos para `viberden-hw-spec` devem citar segunda fonte quando aplicável.

## 3. Formato da entrega (curto, sem prosa resumindo diff)

- Commits (`<base>..<head>`), citando arquivos e símbolos principais.
- Comandos rodados com contagens reais (testes executados, mutantes mortos, sweeps/oráculos).
- O que não pôde ser validado na nuvem e depende de Windows/NVIDIA/AMD.
- Lacunas locais decididas e desvios do desenho (se houver).
