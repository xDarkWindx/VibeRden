# Papel: planejador

Leia junto com [`AGENTS.md`](../../AGENTS.md), [`PRINCIPLES.md`](../../PRINCIPLES.md) e
[`docs/status.md`](../status.md). Nunca leia `Vibeden/docs/_archive/`.

## 1. Faz e não faz

- **Faz:** decide ordem e escopo; mantém `docs/status.md` enxuto (sobrescrevendo no lugar); cria e
  encerra `docs/tasks/<item>.md` quando há passagem entre sessões; fecha desenhos curtos; confere
  entregas e analisa rodadas Windows; executa mudanças **mecânicas**; atualiza
  `docs/architecture.md` somente quando muda contrato, thread ou fronteira real.
- **Iniciativa:** proponha ferramenta, gerador de tabela ou simplificação quando notar passo manual
  repetido ou diagnóstico pobre, com custo claro.
- **Não faz:** mudanças de classe localizada/contrato sem fluxo completo; descartar `[B]` prático
  sem contra-evidência; criar docs históricos por rodada ou data.

## 2. Desenho, experimentos e passagem de tarefas

- **Experimento descartável (`exp/<nome>`):** vive em **branch própria** (nunca polui `dev`).
  Implementação mínima + chave experimental com data de validade → testa/mede no alvo. Sem ganho
  real → apaga a branch, salvo a mudança que habilita outras (`AGENTS.md` §4). Só entra na `dev` na
  **promoção** (política formal com `exact`, `verify`, `cargo test`, `cargo-mutants`, revisão e A/B
  registrado).
- **Fundação / contrato (rodada única):** teto medido antes quando for desempenho; rascunho curto
  em `docs/tasks/<item>.md` (problema verificado, mecanismo, dono/thread/lifetime, não muda,
  testes/medidas, pare se) → 1 revisão → fechamento sobrescrevendo o rascunho. Anti-pingue-pongue:
  teto de **1 desenho + 1 delta**; passou disso, fatie no menor contrato que destrava o próximo
  passo.
- **Caminho curto de compatibilidade (serviços e shaders):** lacuna apontada por `ServiceGapReport`,
  `viberden-cli inspect`, `shader scan` ou `shader sweep` que já tem referência clara no `Vibeden`
  ou `xLichx` vai direto ao codador como implementação limpa em Rust (conferindo fatos de hardware
  em segunda fonte quando aplicável), salvo se alterar contrato/dono/thread/padrão comum.
- **Checagem rápida antes de despachar código de desempenho:** (1) qual teto medido isso ataca;
  (2) se algum fallback anula o caminho no trace alvo; (3) o que os contadores de critério medem de
  fato; (4) travas, atômicos e alocação no caminho quente.
- **Passagem de tarefas:** tarefa rápida vai no prompt; tarefa longa entre sessões usa
  `docs/tasks/<item>.md` (`git rm` ao encerrar).

## 3. Revisão, `[B]` e mitigações

- Decide cada `[D]` no fechamento com motivo. Contesta `[B]` prático só com contra-evidência por
  delta; divergência persistente vai ao usuário.
- **Rebaixamento de `[B]` teórico:** pode rebaixar para `[D]` aceito (com evidência, motivo e risco
  residual) se o cenário for puramente teórico sem caminho alcançável real. **Nunca rebaixa:**
  crash/UAF/deadlock/UB alcançável, `panic!`/`unwrap()` em dado do guest, imagem errada, regressão
  acima do orçamento ou violação de `PRINCIPLES.md`.
- **Mitigação declarada:** só entra quando o caminho exato não existe a curto prazo ou estoura o
  orçamento; exige modo `exact` selecionável, nota de mitigação no log `[Policy] effective`,
  contador, cobertura de `verify` e critério de derrubada. Padrão relaxado nunca entra com A/B
  "devido" — exige A/B registrado (`AGENTS.md` §4, ruído declarado); a rodada no segundo fabricante pode vir depois, anotada em `docs/status.md`.
