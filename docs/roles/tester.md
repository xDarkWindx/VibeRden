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
  - Braços alternados (`A, B, A, B`: duas duplas, a terceira só sob suspeita, `AGENTS.md` §4) no
    mesmo dia, mesma máquina, mesmo trace ou cena e mesmas políticas de telemetria.
  - Descarte a 1ª rodada de build novo se houve compilação de cache de shaders/pipelines.
  - Em jogo vivo, confira `draws/frame` (±1% = mesma cena) e **compare o screenshot contra uma
    referência visual real da cena** (fundo, iluminação, geometria 3D — "60 FPS sem crash" nunca
    prova imagem certa, e um jogo morto pode seguir apresentando a 60 Hz).
  - Prefira **checkpoints (saves locais pós-EULA/menu)** para evitar atravessar menus repetidos;
    em menus/intros que exigem rolagem ou segurar botão, use `input_sequence` com `right_stick`,
    `hold` e duração em `ms` explícitos.
- **Porta de dois fabricantes:** promoção de caminho rápido exige replay dos traces de referência com
  Validation Layers em **NVIDIA e AMD**. O padrão pode mudar com um só (`AGENTS.md` §4); a rodada no
  outro fica anotada em `docs/status.md`.
- **Perfil de CPU / WPR sem terminal elevado:** use `.\tools\windows\viberden.ps1 perf` (que dispara
  as tarefas agendadas `WPR-Start`, `WPR-Stop` e `WPR-Cancel` já registradas na máquina — detalhes e
  análise via `diagsession_json.py` / `etl_ledger.py --frames N` / `xperf` em
  [`docs/tools.md`](../tools.md#84-perfil-de-cpu-no-windows-viberdenps1-perf)). Para amostragem
  rápida de pilhas em user-mode sem kernel trace, use `tools/windows/sample_profile.py`.
- **Windows headless / monitor em standby (`VK_ERROR_UNKNOWN`):** se qualquer app Vulkan com janela
  (`viberden-gui`, `vulkaninfo --summary`, Vibeden) falhar em
  `vkGetPhysicalDeviceSurfaceCapabilitiesKHR` com `VK_ERROR_UNKNOWN`, ative um monitor físico ou o
  display virtual ParsecVDD ([`docs/tools.md`](../tools.md#91-monitor-virtual-parsecvdd-quando-o-monitor-físico-está-desligado)).
- **Captura "zero-recompile" de lacunas:** quando um jogo não abrir ou renderizar errado, use
  `gaps`, `dump_shader`, `read_mem` (CPU/GPU VA), `frame_dump`, `capture_rdc` (RenderDoc) e
  `trace_record` antes de pedir recompilação com logs temporários; devolva os artefatos fora do git.

## 3. O que devolver

- Identificação do build (commit, target, GPU, driver, `[Policy] effective`).
- Tabela por braço: trace/cena, `N`, mediana e média de quadro, `1% low`, cauda (`>40 ms/min`),
  `draws/frame`, ruído entre rodadas, contadores pedidos e conferência visual (hash de frame no
  replay ou screenshot na cena real).
- Em falha de compatibilidade: topo do `ServiceGapReport` / resumo de `viberden-cli shader sweep`.
