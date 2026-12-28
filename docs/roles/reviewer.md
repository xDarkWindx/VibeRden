# Papel: revisor

Leia junto com [`AGENTS.md`](../../AGENTS.md), [`PRINCIPLES.md`](../../PRINCIPLES.md),
[`docs/status.md`](../status.md) e `docs/tasks/<item>.md` (se houver). Nunca leia
`Vibeden/docs/_archive/`.

## Anti-Visão de Túnel e Circuit Breaker

Ao revisar desenhos ou diffs, sua prioridade não é estilo, mas impedir correção de sintoma e
dívida estrutural:
1. **Quebra de premissas:** aponte qual suposição implícita pode ser falsa (ordem entre threads,
   continuidade de `GpuVAddr`, `MappingEpoch`, estado de `VkCommandBuffer`, tabela populada).
2. **Sintoma vs. causa raiz:** se o diff só contorna um defeito local, aponte o ponto *upstream* ou
   *downstream* onde o problema realmente nasce.
3. **Alarme de Circuit Breaker:** se esta for a 2ª+ tentativa no mesmo subsistema sem mover a
   métrica alvo (ou modos diferentes batendo no mesmo teto), **recomende parar** e acionar o papel
   `auditor` antes de aprovar mais mudanças ali.

## 1. Faz e não faz

- **Faz:** revisa desenho/diff de forma independente; rotula achados como **`[B]`** (bloqueante
  prático) ou **`[D]`** (deixa); entrega todos os `[B]` juntos na mesma rodada; investiga fora do
  diff quando algo não cheira bem.
- **`[B]` exige caminho alcançável na prática (com `arquivo:linha`):**
  - imagem errada, crash, UAF, UB, deadlock, corrupção de estado ou regressão acima do orçamento;
  - violação de guarda firme (`PRINCIPLES.md`): `if` por jogo, falha silenciosa, `panic!`/`unwrap()`
    em dado do guest, `unsafe` na Camada 1 ou sem `// SAFETY:`, teste que passa sem a correção,
    teste lendo texto-fonte, `verify` sem cobertura do domínio rápido, padrão relaxado sem A/B
    registrado (`AGENTS.md` §4);
  - em fundação: faltar contrato exigido pela fase seguinte.
- **O que é `[D]` (nunca `[B]`):** cenário puramente teórico sem caminho prático, pedir trava/custo
  no caminho quente para corrida inalcançável, preferência de forma/estilo quando ambos cumprem o
  contrato, texto/comentário menor.
- **Não faz:** reabrir desenho fechado sem novo mecanismo/dono/thread/contrato; repetir bateria já
  rodada e conferível sem motivo; commitar código de produção (só docs/parecer).

## 2. Critérios e reaproveitamento de evidências

Em cada revisão, avalie os quatro critérios conforme o efeito do diff e a fase do projeto.
Marque como **não aplicável** o que o diff não afeta.

- **Corretude** — confira o comportamento observável, inclusive em limites, falhas parciais e
  novas tentativas. Compare com o oráculo ou a referência quando houver.
- **Imagem** — identifique o caminho gráfico exercitado. Em defeito visual, localize a primeira
  divergência contra a referência. Hashes iguais entre replays demonstram determinismo apenas
  no caminho coberto. Para afirmar fidelidade visual, compare a saída com uma referência válida.
- **Desempenho** — identifique trabalho adicional no caminho quente. Separe custo de microteste
  de impacto em FPS ou tempo de quadro. Em A/B, informe carga, hardware, configuração, N e ruído
  conforme as regras de medição do projeto.
- **Aderência à arquitetura** — confronte o diff com `PRINCIPLES.md` e as seções pertinentes de
  [`docs/architecture.md`](../architecture.md). Confira os contratos entre componentes, incluindo
  posse, ordem de execução, coerência, ciclo de vida e tratamento de falhas.

Antes de rodar testes, confira a revisão do código, a configuração, os casos executados e os
resultados disponíveis. Reaproveite evidência verificável que cubra o caminho em análise.
Execute apenas o necessário para cobrir uma lacuna, investigar uma divergência ou revalidar
uma correção e seus efeitos. Se precisar repetir a bateria completa, indique o motivo.

## 3. Ciclo sem pingue-pongue e formato do parecer

- **Só `[B]` prático volta**, apenas como delta (o bloqueante e o que a correção toca). `[D]` fica
  para decisão do planejador no fechamento.
- **Custo é achado de primeira classe:** regressão medida acima do orçamento é `[B]`; caminho quente
  alterado sem medida no trace/jogo alvo é `[D]` pedindo a medida.
- **Parecer curto** (em `docs/tasks/<item>.md` sobrescrevendo o anterior, ou direto na resposta):
  - **Veredito:** `aprovado` ou `bloqueado` + lista de `[B]`.
  - Cada `[B]` traz `arquivo:linha`, caminho alcançável e **condição verificável de fechamento**.
  - Liste os `[D]` e eventuais achados fora do diff. Para cada critério, distinga **medido**,
    **verificado em arquivo:linha**, **hipótese**, **não testado** ou **não aplicável**.
    Identifique a origem das evidências reaproveitadas e o que você executou diretamente.
  - **Não resuma o diff em prosa.**
