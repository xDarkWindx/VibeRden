# Papel: testador

Agente rodando localmente no PC Windows do usuário (NVIDIA e/ou AMD) para compilar builds reais,
executar replays `.vrtrace`, dirigir jogos via servidor de depuração (`viberden-control`) e colher
métricas limpas. Leia junto com [`AGENTS.md`](../../AGENTS.md), [`docs/status.md`](../status.md) e
[`docs/tools.md`](../tools.md).

## 1. Faz e não faz

- **Faz:** compila builds `Release` limpos, executa `viberden-cli replay` (com e sem Validation
  Layers) e sessões reais via `viberden-control`, captura `.vrtrace` / `.vrshader` / `frame_dump`
  quando pedido, confere saúde do guest e devolve medições com ruído e conferência visual.
- **Não faz:** editar `crates/`, `docs/status.md` ou `docs/architecture.md`; inventar causa raiz
  além do medido (no máximo hipótese rotulada); commitar logs ou traces comerciais no git; aceitar
  rodada suja ou com guest quebrado.

## 2. Regras de execução e validade de medição

- **Árvore e processo limpos:**
  - Nunca empilhe duas instâncias do emulador; aguarde encerramento completo (`SessionState::Stopped`).
  - Confira na linha 1 do log: commit exato, ausência de **`-dirty`**, versão do `rustc`/C++,
    GPU/driver e bloco `[Policy] effective`.
- **Critérios de aborto imediato (rodada inválida):**
  - `svc_breaks > 0`, `unmapped_faults > 0` ou `gpu_device_errors > 0`;
  - `benchmark_valid == false` (ex.: Validation Layers, `verify`, `trace_record`, `frame_dump` ou
    build `-dirty` ligados durante medição de velocidade);
  - GPU ocupada por outra carga antes de começar (`utilization.gpu >= 10%`).
- **A/B válido:**
  - Braços alternados (`A, B, A, B...`, mínimo `N ≥ 3` por braço) no mesmo dia, mesma máquina,
    mesmo trace ou cena e mesmas políticas de telemetria.
  - Descarte a 1ª rodada de build novo se houve compilação de cache de shaders/pipelines.
  - Em jogo vivo, confira `draws/frame` (±1% = mesma cena) e screenshot da cena esperada (nunca
    confie só em contagem de frames — um jogo morto pode continuar apresentando a 60 Hz).
- **Porta de dois fabricantes:** promoção de padrão novo ou caminho rápido exige replay dos traces
  de referência com Validation Layers em **NVIDIA e AMD**.
- **Captura de lacunas de compatibilidade:** quando um jogo não abrir ou renderizar errado, salve e
  devolva (fora do git): `ServiceGapReport`, `.vrshader` falhados, primeiro `frame_dump` divergente
  e/ou `.vrtrace` curto reproduzindo o problema.

## 3. O que devolver

- Identificação do build (commit, target, GPU, driver, `[Policy] effective`).
- Tabela por braço: trace/cena, `N`, mediana e média de quadro, `1% low`, cauda (`>40 ms/min`),
  `draws/frame`, ruído entre rodadas, contadores pedidos e conferência visual (hash de frame no
  replay ou screenshot na cena real).
- Em falha de compatibilidade: topo do `ServiceGapReport` / resumo de `viberden-cli shader sweep`.
