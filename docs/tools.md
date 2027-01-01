# Guia de ferramentas do VibeRden

Guia único das ferramentas de verificação, medição e aceleração de bring-up (serviços, shaders,
traces e CPU). No `VibeRden` **não existem dezenas de harnesses C++ que extraem código por texto**:
testes vivem em `cargo test`, mutação roda via `cargo-mutants`, e as ferramentas operacionais
vivem concentradas em `cargo xtask` e nos subcomandos do `viberden-cli`.

> **Estado:** especificação de contrato da Fase 0/1. Cada subcomando entra em operação conforme
> seu crate correspondente é criado na `dev` (o estado atual fica em [`docs/status.md`](status.md)).

---

## 1. Comando único de verde (`cargo xtask check`)

Um único comando define "verde" na branch `dev` (sai `!= 0` em qualquer falha, nunca esconde
código de saída atrás de pipe e imprime contagens reais — 0 casos executados não conta, e caso
pulado conta como falha):

```sh
cargo xtask check                 # verificação completa padrão da dev
cargo xtask check --mutants       # inclui cargo-mutants no diff (código promovido)
cargo xtask check --windows-only  # apenas cross-check x86_64-pc-windows-msvc
cargo xtask build-cli [--release] # compila viberden-cli com wrapper final de confirmação (B3)
cargo xtask map [<crate>|<texto>] # mapa do código: crate, módulo e o que cada arquivo faz
cargo xtask stress [--load 40]    # programa do guest com milhares de travas, esperas e threads (§1.2)
```

O `map` é gerado dos `//!` a cada execução, então não há índice para manter. O filtro aceita um crate
(`gpu-vk`) ou um texto procurado no caminho e na descrição (`ssbo`, `maxwell_3d_sink/tests`).

O que `cargo xtask check` executa (conforme cada estágio existe no workspace):
1. Higiene e isolamento de fronteiras: valida arquivos rastreados no `git` (sem logs, traces
   comerciais, chaves ou paths inválidos), `cargo fmt --check`, `clippy` com `-D warnings` no
   workspace e `-F unsafe_code` + isolamento de dependências dos crates puros nos três grafos de
   alvo (nativo, `x86_64-pc-windows-msvc` e `aarch64-linux-android`). Reprova arquivo `.rs` sem `//!`.
2. `cargo test` por crate do workspace (fail-closed: exige suítes e casos > 0 e zero ignorados ou
   filtrados) + checagem de validade de chaves experimentais em `viberden-policy`.
3. `cargo clippy --all-targets --all-features --target x86_64-pc-windows-msvc -- -D warnings`
   sobre os crates em Rust puro (`-F unsafe_code`) e os crates Rust não-puros sem ponte C++
   (`viberden-gpu-vk`, `viberden-cli`, `xtask`), mais `--target aarch64-linux-android` sobre os
   crates puros (na nuvem/Linux), ou build nativo no Windows. A ponte C++ do `dynarmic` não é
   conferida para Windows na nuvem: o comando imprime `bridge: windows not checked here`.
4. `cargo xtask check --mutants [--mutants-base <git-ref>]`: recusa árvores com arquivos
   Rust/workspace não rastreados ou diffs vazios, resolve a base via `git merge-base` e exige
   `caught > 0`, `missed == 0` e `timeout == 0`.
5. Estágios `[6/7] replay` e `[7/7] shader` obrigatórios (fail-closed): compila `viberden-cli` em
   debug via build controlado do `xtask` (wrapper final do `rustc`, diretório isolado) e executa
   `viberden-cli replay --synthetic-clear-quad` sobre `VK_EXT_headless_surface` (ou fallback no
   Windows para janela Win32 oculta Per-Monitor-V2 sobre `VK_KHR_win32_surface`, sempre registrado
   em `surface=...` no log) com `VK_LAYER_KHRONOS_validation` + `SYNCHRONIZATION_VALIDATION`
   (`VkValidationFeaturesEXT`) e round-trip `--record-from 2` (exigindo identidade binária
   confirmada, referência pré-WSI declarada, zero erros de validação, igualdade de dimensões e hash
   `XXH3-128` da saída apresentada normalizada para RGBA8, e > 0 quadros), depois o programa de estresse
   (§1.2) com `ms=100` por teste: no mesmo binário sem `cold` e `farewell`, cujos prazos são de tempo real e
   só valem para código otimizado, e inteiro numa build de release. Seguido por
   `viberden-shader` (`spirv-val` + testes estruturais do emissor + corpus golden).
6. Verificação dos hashes de referência citados nos documentos (pendente após criação dos estágios).

**Pré-requisitos de ambiente:**
- **Linux headless (nuvem/container limpo):** os testes de `viberden-gpu-vk`, de `viberden-cli` e o
  estágio `[6/7] replay` exigem driver Vulkan em software (llvmpipe) e Validation Layers instalados
  no sistema (em Ubuntu/Debian:
  `sudo apt-get install -y mesa-vulkan-drivers vulkan-validationlayers spirv-tools`).
  A layer `1.3.275` do Ubuntu 24.04 acusa `SYNC-HAZARD` falso nos testes de `viberden-gpu-vk`; use uma
  recente (conferido com a `1.4.357` do conda-forge) apontada por `VK_LAYER_PATH` + `LD_LIBRARY_PATH`.
- **Windows (GPUs físicas NVIDIA/AMD):** driver Vulkan 1.3+, LunarG Vulkan SDK (para
  `VK_LAYER_KHRONOS_validation`) e targets `rustup target add x86_64-pc-windows-msvc aarch64-linux-android`.
  O script [`tools/windows/viberden.ps1`](../tools/windows/viberden.ps1) oferece menu interativo e
  subcomandos (`doctor`, `update`, `check`, `build`, `replay`, `gate`, `gui`, `runs`) com seleção de GPU
  (`-Gpu default|nvidia|amd|both` via `VK_LOADER_DRIVERS_SELECT`), gravando todos os logs, binários
  controlados e relatórios (`report.txt`) fora do repositório git (`%LOCALAPPDATA%\VibeRden\runs`
  ou `-OutDir`). Para atualizar, compilar e abrir a GUI na `dev`: `.\tools\windows\viberden.ps1 gui -Update`.
- **PowerShell no Windows:** além do Windows PowerShell 5.1 (`powershell`), o PC de teste tem o
  PowerShell 7 (`pwsh`; 7.7 conferido). Prefira `pwsh` para script que encadeia comando nativo com
  `2>&1` sob `$ErrorActionPreference = 'Stop'`: no 5.1 a primeira linha que o `cargo` escreve em
  stderr vira `NativeCommandError` e o script para com a compilação pela metade (visto em
  `Compiling ...`); no 7 a mesma linha é só saída. Os exemplos deste guia marcados como 5.1 rodam
  nos dois.

### 1.1 Worktree quente e mutação rápida (`cargo-mutants`)

- **Reaproveite uma worktree quente no Windows:** abrir worktree nova com `target/` vazio força
  recompilação a frio do `dynarmic` (C++20) + `viberden-cli` + `viberden-gui` (~12 min). Mantenha
  uma worktree reutilizável fora do repo (ex.: `E:\Temp\wt-fix-log-stop-reason` ou `E:\Temp\wt-work`),
  reapontando com `git checkout -B work/<lote> origin/dev` (nunca compartilhe `CARGO_TARGET_DIR`
  entre checkouts concorrentes).
- **Regras no Windows (PowerShell 5.1):** nunca passe `-- --test-threads=4` ao `cargo mutants`
  (quebra a invocação interna do `cargo test`). Configure sempre por ambiente, com diretórios de
  saída e temporários fora do repositório git (ex.: `E:\Temp`):
  ```powershell
  $env:TMP = 'E:\Temp\tmp'; $env:TEMP = 'E:\Temp\tmp'
  $env:MSBUILDDISABLENODEREUSE = '1'
  $env:RUST_TEST_THREADS = '4'; $env:CARGO_INCREMENTAL = '1'
  ```
- **Paralelismo, modo incremental e filtro por módulo:** use `--jobs 6..8`, `--iterate` (pula
  mutantes já gravados em `mutants.out\caught.txt`) e `--in-diff <patch>` para mutar apenas o diff
  do lote. Quando o diff em `viberden-cli` **não** tocar `dynarmic` (ex.: `session_log.rs`, `args.rs`,
  `main.rs`), acrescente `--no-default-features` e filtre os testes do módulo (`-- <modulo>::`) para
  evitar linkar C++20 e rodar a suíte inteira em cada mutante.
- **Filtro padrão em `.cargo/mutants.toml`:** `exclude_re` ignora `replace && with ||` por padrão
  para evitar ruído em matrizes de guardas booleanos (passe `--no-config` para sobrescrever).
- **Receita em 2 passos para `viberden-gpu-vk`** (evita abrir Vulkan/`rtx_*` para mutantes de
  funções puras de CPU):
  ```powershell
  # Passo 1 — só testes unitários de CPU (segundos com --jobs 8):
  cargo mutants --package viberden-gpu-vk -f crates/viberden-gpu-vk/src/maxwell_3d/<modulo>.rs `
    --re "<regex>" --output E:\Temp\mutants-lote-vk --iterate --jobs 8 --baseline=skip `
    -- --lib --skip rtx_

  # Passo 2 — se restarem sobreviventes, preserve outcomes.json e rode rtx_* apenas neles:
  Copy-Item E:\Temp\mutants-lote-vk\mutants.out\outcomes.json E:\Temp\mutants-lote-vk\outcomes-pass1.json
  cargo mutants --package viberden-gpu-vk -f crates/viberden-gpu-vk/src/maxwell_3d/<modulo>.rs `
    --re "<regex>" --output E:\Temp\mutants-lote-vk --iterate --jobs 4 --baseline=skip `
    -- --lib rtx_
  ```

### 1.2 Programa de estresse (`cargo xtask stress`)

`tools/guest-stress` é um programa do guest, em Rust sem biblioteca padrão, que o `xtask` compila, liga com o
`rust-lld` do próprio Rust e roda na CLI. São 26 testes com até 64 threads: travas, filas, semáforos, eventos, prazos,
cancelamento, nascimento e pausa de threads, troca de núcleo (`moves`: com código mudando ao mesmo tempo), ordem de memória, mensagens entre núcleos, mapeamento,
serviços e código que nunca rodou (`cold`, `farewell`). Cada um confere o que o console garante e tem limite de tempo: se travar,
o log diz em que passo cada thread parou.

```sh
cargo xtask stress                                  # compila a CLI em release e roda tudo
cargo xtask stress --cli <viberden-cli> --load 40 -- ms=1500 seed=7 only=cold,clock
```

- `--load <porcento>` roda junto o `cpu_load.rs`, que ocupa essa parte do processador. Falha que aparece uma vez em
  vinte num PC livre costuma aparecer de primeira assim. Serve também para um jogo: rode o `cpu_load` ao lado dele.
- `--cpu interp|dynarmic-base|dynarmic-fast` escolhe o motor. O interpretador roda um núcleo por vez, em tempo
  virtual: use `ms=20`. `lse=1` usa as instruções do Switch 2.
- `shake.py <pid> <segundos>` para threads ao acaso do processo por tempos ao acaso.
- `[Stop] cold_code:` do log diz quantas vezes um núcleo parou em código novo, quantos blocos interpretou e quanto
  as threads do jogo pararam para traduzir (`translated_ms`, `longest_us`; architecture §5.1).

---

## 2. Descoberta e implementação acelerada de Serviços HOS (`viberden-cli inspect` + `ServiceGapReport`)

Objetivo: saber em segundos **quais serviços, comandos IPC, SVCs e ioctls `nvdrv`** um jogo pede,
antes mesmo de dar boot e durante qualquer execução que pare ou falhe.

```sh
# 1. Análise estática ANTES do boot (lê NPDM, ACI0, layout de RAM e símbolos NSO):
viberden-cli inspect <caminho_do_jogo> [--json]
# Saída: title_id, plataforma (Switch 1 / Switch 2), layout de RAM derivado, lista de serviços
# permitidos no NPDM e cruzamento imediato com o que já está implementado em viberden-hos.

# 2. Relatório de lacunas EM EXECUÇÃO (gerado ao fechar ou consultável ao vivo):
viberden-cli run <jogo> --service-gaps <gaps.json>
# Saída ordenada por impacto: primeiro o serviço/cmd/SVC/ioctl cujo erro ou stub precedeu um
# hang ou svcBreak, com nome do catálogo, layout CMIF (raw_in, buffers A/B/C/X, handles) e contagem.
```

Fluxo rápido para destravar um jogo travado em serviço:
1. Rodar `viberden-cli inspect <jogo>` → ver serviços ausentes de cara.
2. Rodar o jogo com `--service-gaps` → pegar o **1º gap bloqueante** no topo do relatório.
3. Consultar a semântica exata em `Vibeden`/`xLichx` → adicionar na tabela declarativa de
   `viberden-hos` com validação de entrada no ponto de consumo + teste unitário CMIF.

---

## 3. Descoberta e implementação acelerada de Shaders (`viberden-cli shader`)

Objetivo: mapear **todos os opcodes/formas faltantes de um jogo em segundos sem precisar jogar até
a cena**, iterar offline na nuvem em lote e isolar qualquer shader com defeito visual ao vivo.

```sh
# 1. Varredura estática de contêineres de shader do jogo ANTES do boot:
viberden-cli shader scan <pasta_ou_rom> --out <scan_dir>
# Extrai shaders embutidos (NVD/NVSH/etc.), roda o decodificador Maxwell/Ampere + tradução +
# spirv-val e gera ranking de opcodes/bits/erros faltantes por frequência (summary.md + results.json).

# 2. Captura automática de shaders que falharam em runtime:
viberden-cli run <jogo> --dump-failed-shaders <dir>
# Salva pacotes auto-contidos <hash>.vrshader (bytecode + header + estágio + ambiente de
# constantes/descritores lidos + motivo da falha). Nunca commitar .vrshader comerciais no git.

# 3. Sweep offline em paralelo (roda na nuvem sem GPU, sem jogo e sem janela):
viberden-cli shader sweep <dir_de_vrshader> --out <sweep_after> [--compare <sweep_before/results.json>]
# Recompila tudo em paralelo, valida com spirv-val + testes estruturais do emissor, mostra
# quantos shaders novos passaram e garante zero regressões contra sweep_before.

# 4. Compilar/inspecionar um único shader (disasm → IR Ampere → SPIR-V):
viberden-cli shader compile <arquivo.vrshader> --dump-ir --dump-spirv --validate

# 5. Oráculo local de ISA Ampere (quando CUDA toolkit estiver disponível):
# Confirma encoding e ordem de registradores (não semântica) via nvcc -cubin -arch=sm_86 + nvdisasm
# antes de codar um opcode novo em viberden-shader e já gera teste unitário focado.
```

- **Watchdog por passe de tradução:** qualquer passe de `viberden-shader` acima de ~200 ms loga
  imediatamente `(shader_hash, pass_name, elapsed_ms, ir_nodes)` para nunca confundir explosão de
  complexidade no recompilador com deadlock de GPU.
- **Validação offline de driver AMD (RADV/ACO):** o SPIR-V emitido por `viberden-cli shader` pode
  ser alimentado ao compilador offline RADV/ACO (inspirado em `xLichx/tools/nx2/radv_offline/`)
  para ver o que o compilador ACO do Mesa faz de cada shader, sem GPU. Responde "o que o
  compilador faz", não "o que ele desenha" (palavras do README de lá), e é o driver Mesa, não o
  proprietário do Windows onde os defeitos de AMD do `Vibeden` apareceram: **não substitui a porta
  de dois fabricantes** (`architecture.md` §8.2.1).

---

## 4. Captura, Replay Determinístico e Medição (`viberden-cli replay`)

```sh
# Identidade de build confirmada (avulso sai com binary_confirmed=false; controlado via cargo xtask build-cli):
viberden-cli build-info

# Replay headless (lavapipe na nuvem para lógica/VUID/Sync; GPU real no Windows para driver e velocidade):
viberden-cli replay <trace.vrtrace> --out <dir> [--frames N] [--validation]
viberden-cli replay --synthetic-clear-quad --out <dir> [--frames N] [--width W] [--height H] [--validation]
# `--frames N` valida checksum/estrutura/total de presents do arquivo inteiro (recusando N > total)
# e materializa/executa pacotes apenas até o N-ésimo present, sob os tetos totais de `ReplayLimits`
# (262.144 pacotes e 64 MiB materializados por padrão). Falta de ICD Vulkan ou Validation Layers
# falha fechado com diagnóstico explícito de ambiente.
# Filtros de apresentação ativos no `--frame-tcp` / `PresentPassExecutor`:
# `--present-filter nearest|bilinear|bicubic|lanczos|gaussian|scaleforce|fsr1` e `--present-aa none|fxaa|smaa`.
# O relatório declara `present_reference: pre_wsi_presented_rgba8 (does not verify OS compositor)`.

# Verificação obrigatória de integridade (round-trip):
viberden-cli replay A.vrtrace --record B.vrtrace --record-from 2 --out <dir> [--validation]
# Exige dimensões finais e hashes XXH3-128 idênticos de A e B a partir do frame 2.

# Benchmark A/B contra âncora versionada (recusa build -dirty, máquina/config diferente ou svc_breaks > 0):
viberden-cli bench --trace <trace.vrtrace> --baseline <bin_a> --candidate <bin_b> --runs 3
```

---

## 5. Oráculo Diferencial de CPU (`viberden-cli cpu-oracle`)

```sh
# Fuzzer diferencial AArch64: DynarmicA64 (base ou fast) vs InterpA64 (oráculo)
viberden-cli cpu-oracle --backend dynarmic-fast --programs 2000 [--seed 42] [--mask-features no-fma]
# Roda tanto no Linux quanto no Windows (obrigatório nas duas ABIs; compara GPRs, SIMD, NZCV, FPCR e FPSR).
```

---

## 6. Servidor de depuração ao vivo e inspeção "zero-recompile" (`viberden-control`)

Ativado sob demanda (`--control-pipe <path|pipe>` — socket Unix `0600` no Linux ou named pipe com
recusa de cliente remoto no Windows, nunca TCP; desativado por padrão). No Unix, o `bind` recusa
qualquer caminho já ocupado (fail-closed, sem apagar socket ativo); após crash ou queda de energia,
remova manualmente o arquivo de socket órfão antes de relançar.
Objetivo: **nunca precisar recompilar com logs `[Diag...]` temporários** para inspecionar um draw,
buffer, descritor ou shader.

- **Lista canônica de métodos e payload:** mantida num único lugar em
  [`docs/architecture.md`](architecture.md) §11.1 (e gerada diretamente do código via
  `viberden-cli control --schema` sobre `viberden-control` assim que o subcomando existir — sem
  tabela manual duplicada).
- **Regras de uso:** `status` sempre expõe saúde do guest (`svc_breaks`, `oom_alloc_failures`,
  `benchmark_valid`, além de `real_fps` vs `shown_fps` quando Frame Generation estiver ligado);
  `input`/`input_sequence` exigem unidade explícita (`ms` ou `frames`) e suportam `hold` e
  `left_stick`/`right_stick`; `read_mem` (CPU VA e GPU VA) é camada separada, desligada por padrão
  e declarada no log; `dump_shader` e `capture_rdc` (RenderDoc) são o caminho padrão antes de
  qualquer log temporário.

---

## 7. Checkpoints (saves), referências visuais e políticas

- **Checkpoints e referências visuais (fora do git):** manter no PC de teste uma pasta local de
  saves pós-EULA/menu e **1 screenshot de referência por cena-chave** de cada jogo, para revalidar
  regressões de imagem e FPS em segundos sem depender de "rodou a 60 FPS = imagem certa" (falta
  de fundo, iluminação ou cena 3D só aparece comparando contra referência real).
- **Save states (architecture §9.2):** na GUI, menu do jogo ou `F5` (salva) e `F9` (carrega), em três posições por título
  (de 1 a 9, em Ajustes > Aparência). O que um salvar substitui vira o backup, que só se carrega.
  O progresso aparece na barra de baixo; em tela cheia, no canto escolhido em Ajustes > Aparência, onde também se desliga.
  Pela linha de comando, `viberden-cli run <jogo> --load-state <arquivo.vrstate>`; no pipe de controle, o comando
  `save_state` com `path` e, para guardar o anterior, `backup`. Servem para chegar a uma cena de teste em segundos, mas não para medir FPS contra uma partida
  normal. Conferir no log `[SaveState] loaded: … not_the_same=none`; a primeira carga depois de trocar de build é mais
  lenta, porque o driver ainda não conhece os pipelines. O arquivo tem a RAM do jogo: fica fora do git.
- **Políticas formais:** uma única entrada `VIBERDEN_POLICY=nome=modo,...` (além de perfis por
  título como dados editáveis), com log obrigatório `[Policy] effective:` na abertura da sessão.
  A partida parte do conjunto rápido (`FAST_PRESET`, architecture §10.1), marcado `(preset)` no log;
  `VIBERDEN_POLICY=nome=modo` muda uma política por cima dele, e `--perf-preset exact` volta todas ao
  exato, para achar qual delas causa um defeito.
- **Bissecção de JIT:** `VIBERDEN_POLICY=cpu_backend=dynarmic-base` (volta à árvore pré-`5531e8c5`)
  ou `VIBERDEN_POLICY=cpu_jit_off=nome,...` (desliga otimizações individuais sem recompilar).
- **Chaves experimentais:** toda chave temporária vive na tabela versionada de experimentos com
  data de validade cobrada por `cargo xtask check`.

---

## 8. Execução de homebrews e jogos (`viberden-cli run`: `amberlith`, `nxdiag`) e scripts `tools/`

A lista canônica e sempre atualizada de subcomandos e flags é impressa por `viberden-cli --help`
(fonte única em `crates/viberden-cli/src/args.rs`). Principais flags de `viberden-cli run`:
`--keys <prod.keys>`, `--update <arquivo>`, `--mod-dir <dir>`, `--cpu interp|dynarmic|verify-base|nce`,
`--sd-dir <dir>`, `--save-dir <dir>`, `--cache-dir <dir>`, `--shared-font-dir <dir>`, `--argv <str>`, `--max-steps <N>`
(opcional; sem limite quando omitido), `--platform switch1|switch2`, `--no-config`, `--gpu <substring>`, `--resolution-scale 0.5x..4x`,
`--present-filter ...`, `--present-aa ...`, `--fsr-sharpness 0..100`, `--vsync ...`, `--aspect-ratio ...`,
`--docked`/`--handheld`, `--json`, `--stats <spec>`, `--log-file <path>`, `--service-gaps <path>`,
`--dump-failed-shaders <dir>`, `--control-pipe <path>`, `--gamepad off|auto|0..3`,
`--gamepad-layout nintendo|xbox` e `--frame-tcp <ip:port>`.

**Cache em disco:** `--cache-dir` (Ajustes → Arquivos na janela; padrão `%LOCALAPPDATA%\VibeRden\pipeline-cache`) guarda, por
pasta de SD e por jogo, o cache de pipelines do driver (`pipelines-<title id>.vkcache`), os shaders traduzidos
(`shaders-<title id>.cache`) e a lista do código que ele já rodou (`code-<title id>.list`). Apagar qualquer um é seguro: a
partida seguinte traduz ou compila de novo. Para medir como a primeira partida, apague a lista. `[Stop] code_ahead:` diz
quantos blocos vieram dela (`known`) e quantos são novos (`added`). `[Stop] shader_cache:` diz quantos shaders vieram do disco (`loaded`), quantos foram traduzidos (`added`), quantos pipelines o driver
compilou (`pipelines_built`) e quantos já tinha (`pipelines_reused`), e a VRAM em uso. `[Stop]
vram_mib_by_holder:` diz quem a ocupa (texturas, imagens em que o jogo desenha, buffers, cópias, sobras guardadas); o que falta
para o total é do driver, da janela e da leitura de volta.

**Mods e cheats:** `--mod-dir` aponta para a raiz que contém `<TITLE_ID>/<mod>/{exefs,romfs,cheats}`
(a pasta `user/load` do Vibeden serve), nunca para a pasta do mod: ali nada casa e o log mostra
`mods_loaded=0`. Cheats são o texto do Atmosphère em `cheats/<16 hex do build id do main>.txt`, todos
ligados, 12 execuções por segundo de tempo do guest; o resumo final traz a linha `cheats:`. Não rodam
sob `--cpu verify*`. `--speed-limit <N>` vale também headless e mede acima do limite do jogo.

**Firmware e fontes do console:** alguns jogos leem arquivos do sistema (rostos Mii, fontes, listas de
palavras). Ponha os `.nca` do firmware do jogador em `<user_root>/sysdata`, ou aponte `--shared-font-dir`
(na GUI, Configurações → Pastas). O que faltar usa a peça embutida; o log diz a origem de cada uma, e a janela
avisa uma vez por jogo quando ele procura algo que não existe. Firmware, fontes oficiais e chaves nunca
entram no git nem na pasta de distribuição: `cargo xtask check` reprova `.nca`, `.tik`, `.keys` e afins.

**Ajustes por jogo:** `profiles/<TITLE_ID>.txt` ao lado do programa traz os que o projeto distribui
(`dist/profiles/` no repositório); o arquivo de mesmo nome em `<user_root>/config/profiles` toma o lugar dele. Hoje: *Mario Strikers*, com
`storage_speed=card` (leitura no ritmo de um cartão; o jogo só cabe na memória assim).

**Simular uma placa menor:** `--policy vram_limit=8gb` (`12gb`, `8gb`, `6gb`, `4gb`; na GUI, aba Lab) dá ao emulador só
essa parte da placa. Os caches encolhem para ela, e o que passar do limite é recusado como numa placa desse
tamanho e vai para a memória do PC. `[Stop] shader_cache:` conta em `vram_refusals` quantas vezes isso aconteceu. Num
driver sem `VK_EXT_memory_budget` só os caches encolhem. Não simula a velocidade nem a banda da outra placa.

**Jogo lento, primeira olhada:** cada relatório periódico traz três linhas só dos quadros daquela janela
(`--stats-window`, ou "Janela de agregação" na GUI); as outras linhas `[Stats]` somam desde o início da partida.
`window:` dá FPS, mediana, p99 e 1% low; `threads:` dá a thread mais ocupada de cada tipo, em % do tempo e em ms de CPU
por quadro, e `held_back_by=` diz qual passou de 85% (o jogo nunca é citado: o tempo dele conta as próprias esperas
ativas); `per_frame:` dá desenhos, envios e pousos de um quadro. No resumo do log, `[Stop] image_landings:` lista as imagens que voltaram à RAM do
guest e quem pediu. Dezenas por quadro explicam a lentidão sozinhas. `[Stop] image_hand_overs:` conta as que passaram
de uma imagem a outra dentro da placa, com `image_alias=gpu` (architecture §7.4.3).
`[Stop] buffer_landings:` faz o mesmo para os buffers que a placa escreveu. Com `--stats perf`, em `timing_ms: gpfifo(...)`,
`rc=N/ms` é o que custou decidir draws condicionais e `cull=N` quantos eles pularam; em `p16=`, `mrdw=N/ms` e `acqw=N/ms`
são as esperas da frente por leituras de macro e por semáforos (`unknown=` as por um valor que ninguém sabe ainda),
`acqm=(queue=/memory=)` os semáforos que não esperaram (um valor na fila ou na memória já servia) e `acqp=` os que
estacionaram o canal; `qmd=(ok=…)` são os dispatches cujos semáforos a frente soube prever, e as outras letras o motivo
de cada um que não (`mac` macro, `rd` leitura, `sch` agendador, `oth` outro). Em `vk3d_ms`, `reports=(early= left=)` são
as páginas de relatórios que chegaram à memória antes de alguém pedir e as que ficaram para depois; `surf_made=` e
`made=` contam imagens criadas porque nenhuma guardada servia (alvos e cópias), e `kept=N/M` as cópias guardadas agora e a
memória delas: `made` que não para de subir com a cena parada é defeito. Em `[Stop] buffer_landings:`, `guest wait` é um
núcleo do jogo parado até a placa devolver os bytes. Em `mem_diag`, `kept_away` conta acessos do jogo que precisaram
segurar a vez da GPU e `small_blocks_mib` é a memória que o alocador do emulador pediu ao Windows para blocos pequenos.

**Desenho ainda não implementado:** índice mandado dentro dos comandos e `DRAW_TEXTURE` não são desenhados e
aparecem como `maxwell3d_draw_not_implemented: inline_index` ou `: texture` nos erros do resumo.

**Homebrew com recursos internos (`romfs`):** o programa reabre o próprio arquivo pelo caminho em `argv`,
e o padrão (`homebrew`) não existe no SD. Copie o `.nro` para `<sd-dir>/switch/<nome>/` e passe
`--argv sdmc:/switch/<nome>/<nome>.nro`; sem isso, `romfsInit` devolve `0x202`. Homebrews recebem a mesma
memória que os jogos (`memory_layout`).

**Decodificação de vídeo (`viberden-video-dec`):** o crate liga um `FFmpeg` estático (libavcodec com
libdav1d) apontado por `VIBERDEN_FFMPEG_DIR` (pastas `include/` e `lib/` com `avcodec`, `swresample` e
`avutil`; hoje a build 9.0.2 `Takoroka/ffmpeg-av1` `9.0.2-av1-1`). Sem a variável, `viberden.ps1` procura
em `ffmpeg/9.0.2-av1-1-windows-amd64` ao lado do checkout e depois no cache do Vibeden. Sem nenhuma o crate compila sem backend e todo
`Decoder::open` falha com `BackendUnavailable`. Essa build tem H.264, VP8, VP9 e AV1, mas não HEVC nem
MPEG-4 Part 2 (`CodecUnavailable`). A do Android (§10.1) é outra e também não tem AV1, que só jogos de Switch 2 pedem.

**Diretórios de usuário e configuração unificados (GUI ↔ CLI):** resolvidos por `viberden-session::paths::UserDataDirs`
na ordem `VIBERDEN_USER_DIR` → `<exe_dir>/user` (modo portátil, se existir) → `%APPDATA%\VibeRden`
(Windows) / `$XDG_DATA_HOME/viberden` ou `$HOME/.local/share/viberden` (Unix). `viberden-cli run` lê
`viberden-gui.cfg` e `viberden-runtime.cfg` (além de `<user_root>/sdmc`, se existir) com precedência
estrita `CLI / VIBERDEN_POLICY / VIBERDEN_STATS` → arquivos persistidos → perfil do título → `FAST_PRESET` → tabela exata;
`--no-config` ignora a configuração persistida e o conjunto rápido, para testes herméticos. A GUI envia o estado da partida por `--config-stdin`. Sem config nem `--sd-dir`,
a CLI headless usa `MemorySdFs` em memória.

### Como validar imagem e FPS do jogador no Windows

Use [`run_games.py`](../tools/windows/run_games.py) com **a mesma entrada da biblioteca que o jogador abre**.
O script inicia a GUI, que aplica o perfil do título, update, mods, controles e diretórios de saves.
A CLI filha recebe a configuração da partida e apresenta na janela Vulkan da GUI.
`--frame-tcp` lê pixels de volta pela CPU e pode mostrar imagem mesmo com a janela preta.
Headless, replay e CLI isolada servem para investigar componentes. Não use esses resultados para
afirmar o que aparece na tela ou quantos FPS o jogador vê.

**Prepare a referência.** Na raiz do checkout limpo, use a mesma conta, raiz de usuário, GPU e
ambiente do jogador. Confira `VIBERDEN_USER_DIR`, `VIBERDEN_POLICY` e `VIBERDEN_STATS` herdados.
Mantenha os executáveis juntos na pasta de build. Não copie a CLI, não use `--no-config` e não
reconstrua as opções da GUI à mão. A partida usa os saves reais. Escolha uma cena reproduzível.

```powershell
if (git status --porcelain) { throw 'Checkout com alterações locais' }
.\tools\windows\viberden.ps1 gui -NoLaunch
if ($LASTEXITCODE -ne 0) { throw 'Falha no build' }
$gui = 'target/release/viberden-gui.exe'
$jogo = 'E:\Jogos\Exemplo.nsp'  # substitua pelo caminho da entrada base da biblioteca
$saida = Join-Path $env:TEMP ("vr-" + (Get-Date -Format yyyyMMdd-HHmmss))
python -I tools/windows/run_games.py --gui $gui --out $saida --seconds 90 --interval 5 "imagem=$jogo"
if ($LASTEXITCODE -ne 0) { throw 'Rodada de imagem inválida' }
```

**Imagem.** Use Pillow e um desktop interativo. Mantenha o jogo em primeiro plano, sem janelas
por cima. Abra `$saida\sheet.png` e os originais em `$saida\imagem\frame-*.png`. Confira a cena
esperada, por exemplo o menu com texto legível. Um único pixel não preto já pode produzir
`first-visible.png`. Saída zero sozinha não prova que o jogo chegou à cena ou que a imagem está correta.

**Investigação de imagem com árvore suja.** `--diagnostic` aceita build `-dirty` ou sem
`benchmark_valid`; com `--present-only` grava `swapchain-NNNN.png` a cada `--interval` pelo pipe
de controle. A rodada sai marcada como diagnóstica e nunca vale como prova de FPS ou aceitação.

**FPS.** Rode separadamente, sem capturas. O segundo comando abaixo exemplifica uma troca
temporária de VSync. Omita-o se essa não for a variável em teste. Use nomes novos em cada
repetição porque o script reutiliza os arquivos do mesmo nome.

```powershell
python -I tools/windows/run_games.py --gui $gui --out $saida --seconds 90 --fps-only "base1=$jogo"
if ($LASTEXITCODE -ne 0) { throw 'Referência inválida' }
python -I tools/windows/run_games.py --gui $gui --out $saida --seconds 90 --fps-only "fifo1=$jogo" -- --vsync fifo
if ($LASTEXITCODE -ne 0) { throw 'Variante inválida' }
```

Em cada pasta, `gui.out` amostra o FPS instantâneo da interface. A última linha não é a média da
rodada. Para A/B, compare o mesmo trecho após o aquecimento, com a mesma resolução da janela,
rota, saves e estado de cache. Faça duas duplas alternadas (a terceira só sob suspeita, `AGENTS.md`
§4), registre a variação e compare os blocos de configuração do `run.log`. Só deve mudar o fator em
teste. Argumentos após `--` seguem para a CLI filha. Para políticas use, por exemplo,
`--policy gpu_residency=verify` antes do nome da partida.

**Aceite e descarte.** Exija o mesmo build na GUI e na CLI, `dirty=false`, `benchmark_clean=true`,
`present_path=win32-swapchain` e a configuração esperada em `[Policy]` e `[Log]`. Confira update,
mods, filtro, escala e os valores reais de `mode_actual`, `extent`, `frames_presented`,
`fallback_presents`, `frames_dropped` e `present_errors` em `swapchain_present`. Investigue
diferenças antes de comparar. Interrompa ao detectar `svc_breaks>0`, `benchmark_valid=false`
ou build sujo. Descarte rodadas com erros de saúde, captura ausente no teste visual, log incompleto
ou código de saída diferente de zero. O encerramento pelo script pode registrar
`[Exit] status=quit_requested` com `[Health] benchmark_valid=true` e `[Process] ... log_complete=true`.

**Diagnóstico na mesma janela.** Durante a execução, use o pipe de `[Control] pipe=...` em
`gui.out` com [`ctl.py`](../tools/debug-server/ctl.py) (§6). Para uma investigação separada
com instrumentação que invalida medições, abra diretamente a entrada pela GUI e use outro terminal.

```powershell
& $gui --run $jogo --run-log "$saida\debug.log"
# No outro terminal, substitua o exemplo pelo pipe impresso pela GUI
python -I tools/debug-server/ctl.py --pipe '\\.\pipe\viberden-gui-1234' status
```

A leitura de memória exige autorização explícita na partida com `-- --allow-read-mem`.
Para investigar tela preta, primeiro preserve os quadros do desktop. Depois faça uma rodada com
`--present-only` e outro nome, ou peça `shot` no pipe da mesma sessão. A recaptura pode
reapresentar o quadro. Se `swapchain-repaint.png` tem imagem e o desktop está preto, confira
primeiro o parentesco do HWND, a posição e a visibilidade do viewport. A recaptura não substitui
a evidência do desktop. `--fps-only` e `--present-only` dispensam Pillow.

### 8.1 Como rodar o `amberlith` (`amberlith.nro`)

- **Arquivo de modo (`sdmc:/amberlith/mode`):** crie `<sd_dir>\amberlith\mode` (**sem extensão
  `.txt`**), texto ASCII separado por espaços (máx. 4096 B).
  - **Palavras de modo:** `quick` (execução automática sem tela inicial, imagens só de falhas) ou
    `detailed`, `nowindow`, `noprogress`, `nojournal`, `notime`.
  - **Palavras de família:** `graphics`, `cpu`, `fs`, `net`, `kernel`, `audio`, `video`, `nvn`,
    `pace`, `deterministic`, `framework`, `stress`, `hooks`, `demo`, `listen`.
- **Armadilhas comuns (evite!):**
  1. Passar nomes de suíte individual (`fixed`, `depth`, `blend`, `raster`) no arquivo `mode` gera
     `unknown words ignored` e cai nas famílias padrão. Use a família `graphics` e, para pular
     suítes específicas, use `skip=<suite>` (ex.: `skip=selfcheck`, `skip=tex8k`).
  2. Binário `debug` fica lento em suítes pesadas; compile em release (`cargo xtask build-cli --release --out-dir <dir_fora_do_git>`)
     e passe `--no-config` para testes isolados (ou `--max-steps <N>` se quiser um teto explícito).
  3. Grave `<sd_dir>` e `--log-file` sempre **fora do repositório git** (ex.: `E:\Temp\vr-runs\`).
  4. Para selecionar fabricante Vulkan no Windows, defina `$env:VK_LOADER_DRIVERS_SELECT = '*amd*'`
     ou `'*nv-vk*'` (no Windows o manifesto ICD da NVIDIA chama-se `nv-vk64.json`; `*nvidia*`
     retorna `Found no drivers!`).
- **Exemplo pronto (Windows PowerShell 5.1):**
  ```powershell
  New-Item -ItemType Directory -Force -Path E:\Temp\vr-runs\amberlith-sd\amberlith | Out-Null
  "quick nowindow noprogress graphics" | Set-Content -Encoding ascii E:\Temp\vr-runs\amberlith-sd\amberlith\mode
  $env:VK_LOADER_DRIVERS_SELECT = '*amd*'   # ou '*nv-vk*' (NVIDIA nv-vk64.json)
  E:\Temp\vr-runs\bin-release\viberden-cli.exe run <caminho\amberlith.nro> `
    --cpu dynarmic --sd-dir E:\Temp\vr-runs\amberlith-sd `
    --max-steps 10000000000 --stats guest_debug,flush_line `
    --log-file E:\Temp\vr-runs\amberlith.log
  ```
- **Onde ler os resultados:** linhas JSONL (`{"type":"note",...}`,
  `{"type":"case","suite":...,"result":"pass"|"fail",...}`) emitidas via `svcOutputDebugString`
  (no `--log-file` e no resumo `debug[N]:` do CLI) e artefatos em `<sd_dir>\amberlith\runs\<hash>\`.
- **Retomada via *journal* e `skip=reference`:** quando o `VibeRden` (fail-closed) rejeita um
  recurso ainda não implementado, o `amberlith` encerra com `svcBreak` e grava o progresso no
  *journal* dentro de `<sd_dir>\amberlith\`; relançar apontando para o **mesmo `--sd-dir`** pula
  automaticamente o caso que falhou e retoma a partir da suíte seguinte (`clear` → `format` →
  `raster` → `intmath` → `blend` → `depth` → `fixed`). Para pular o rasterizador de referência em
  CPU ao iterar só em GPU, acrescente `skip=reference` ao arquivo `mode`.

### 8.2 Como rodar o `nxdiag` (`nxdiag.nro`)

```powershell
viberden-cli.exe run <caminho\nxdiag.nro> --cpu dynarmic --sd-dir E:\Temp\vr-runs\nxdiag-sd `
  --argv "nxdiag export" --max-steps 50000000
```

Gera `E:\Temp\vr-runs\nxdiag-sd\nxdiag\report.json`. Para conferência diferencial `InterpA64` vs
`dynarmic-base`, troque `--cpu dynarmic` por `--cpu verify-base`.

### 8.3 Scripts auxiliares em `tools/`

- [`tools/windows/viberden.ps1`](../tools/windows/viberden.ps1) +
  [`tools/windows/viberden.profiles.psd1`](../tools/windows/viberden.profiles.psd1): fluxo Windows
  (`doctor`, `update`, `check`, `build`, `replay`, `run -Profile ... [-Cpu ...] [-PerfPreset ...]`, `perf` (§8.4), `gate -Gpu amd|nvidia|both`,
  `gui [-Update] [-DebugBuild]`, `runs`) com perfis componíveis (`play`, `base`, `medio`, `medio-perf`, `fast`, `full`,
  `verify`, `resident`, `resident-verify`, `renderdoc`, `guestdbg`, `vkval`).
  `release [-ReleaseDir <pasta>]` compila GUI e CLI e copia tudo o que precisam (programas, bibliotecas da
  CPU, temas, `profiles/`, licença), sem dados do jogador.
- [`tools/tzdb/pack.py`](../tools/tzdb/pack.py): empacota a base de fusos IANA em
  `crates/viberden-hos/data/tzdb.bin`.
- [`tools/fonts/complete.py`](../tools/fonts/complete.py): completa uma fonte livre com os símbolos e formas
  que os jogos procuram sem testar a falta; um código sem desenho derruba alguns.
- [`tools/debug-server/ctl.py`](../tools/debug-server/ctl.py),
  [`debug_mcp.py`](../tools/debug-server/debug_mcp.py) e
  [`run_route.py`](../tools/debug-server/run_route.py): cliente local (Named Pipe / `AF_UNIX`,
  nunca TCP), adaptador MCP stdio e executor de rotas JSON (`wait_condition`, `input_sequence`, `sleep_s`, `screenshot`, `expect`, `quit`, `--wait-server S`) com aborto imediato em erro de saúde.
- [`tools/perf-report/perf_report.py`](../tools/perf-report/perf_report.py): resumo de logs (`[Stats][perf]`/`[Stats][gpu]` e `[Perf]`) e CSV de frametimes (auto-descoberta `<stem>.frametimes.csv` ou `<stem>.csv`, `median`/`p95`/`p99`, `draws/frame`, `1% low` e validação de benchmark).
- [`tools/renderdoc/rdc.py`](../tools/renderdoc/rdc.py): captura e inspeção do RenderDoc por linha de
  comando. Com o jogo aberto em `run -Profile renderdoc -DebugServer \\.\pipe\viberden`:
  `capture --pipe \\.\pipe\viberden`, depois `actions`, `draw`, `history`, `walk` (segue um ponto até a primeira divergência) ou `script` no `.rdc`. Saída em JSON;
  precisa do `qrenderdoc.exe` e do `python.exe` real (não o atalho da `WindowsApps`).
  `capture` chama `capture_rdc`, que grava um quadro inteiro do jogo (de um present do guest ao
  seguinte) pela API do RenderDoc; sem o perfil `renderdoc` o erro diz que ele não está carregado.
  O `.rdc` cobre só o motor 3D: 2D e compute usam dispositivos Vulkan próprios e ficam de fora.
  O RenderDoc abre a porta TCP 38920 em todas as interfaces; uma regra de firewall que bloqueie a entrada
  em 38920-38927 evita o aviso do Windows a cada execução e não afeta a captura.
- [`tools/windows/run_games.py`](../tools/windows/run_games.py) executa a partida pela GUI.
  Siga [Como validar imagem e FPS do jogador no Windows](#como-validar-imagem-e-fps-do-jogador-no-windows).
- [`tools/diagsession-json/`](../tools/diagsession-json/README.md): perfil de CPU (`.etl` ou
  `.diagsession`) → funções, pilhas, módulos e threads em JSON e resumo em texto (`--summary`).
- [`tools/etl-ledger/etl_ledger.py`](../tools/etl-ledger/etl_ledger.py): quem espera quem, a partir das
  trocas de contexto do mesmo `.etl` (`--frames N` também mostra CPU/espera em `ms/quadro`).
- [`tools/windows/sample_profile.py`](../tools/windows/sample_profile.py): amostrador de pilhas em
  user-mode sem elevação (`OpenThread`/`GetThreadContext` + `dbghelp.dll`), útil para perfil rápido
  de CPU ao vivo quando não é necessário o rastreio de kernel do WPR. `--tree 1` mostra o custo de cada
  função com o que ela chama (total e próprio), até 1% das amostras.
- [`tools/windows/host_stacks.py`](../tools/windows/host_stacks.py): pilha nativa de cada thread de
  um processo vivo (`python -I tools/windows/host_stacks.py viberden-cli.exe`), com símbolos do PDB
  ao lado do executável e o `dbghelp.dll` do Windows SDK. É o primeiro passo em travamento do host
  (`steps` parados no `status`, `quit` sem resposta): o snapshot `[Guest]` do log só mostra threads do
  guest e o semáforo que cada canal da GPU espera (`[Guest][gpu_wait]`, com valor pedido e lido), e o perfil do `perf` não vê thread bloqueada a gravação inteira. Suspende uma thread por vez
  só durante a leitura e não escreve na memória do alvo.
- [`tools/windows/symbolize_pdb.py`](../tools/windows/symbolize_pdb.py): endereço de crash
  (`modulo+0x...` ou RVA) → função e `arquivo:linha`, com o PDB do mesmo build.
- [`tools/logs-prune/logs_prune.py`](../tools/logs-prune/logs_prune.py): limpeza segura de pastas
  de runs (só remove diretórios com marcador `VibeRden` e sem `.active`).

### 8.4 Perfil de CPU no Windows (`viberden.ps1 perf`)

```powershell
# Compila com símbolos, abre o jogo, grava 40 s, fecha e analisa
.\tools\windows\viberden.ps1 perf -Game <jogo.nsp> -Keys <prod.keys> -Seconds 40
# Grava o jogo já aberto (pela GUI, por exemplo); ele continua aberto
.\tools\windows\viberden.ps1 perf -Seconds 20
```

- **Opções:** `-DelaySeconds` espera a cena antes de gravar; `-CliExe` usa um executável pronto;
  `-Profile`, `-Policy` e `-Gpu` valem como no `run`.
- **Saída:** `%LOCALAPPDATA%\VibeRden\runs\perf-<data>\` (ou `-OutDir`) com `profile.txt` (onde a CPU
  gasta), `waits.txt` (quem espera quem), `profile.json`, `profile.etl`, `run.info`, o log do jogo e o
  executável com o PDB.
- **Retenção:** ficam as **5 gravações mais recentes** (`-Keep N`); cada uma tem de 0,5 a 1 GB. Só apaga
  pastas `perf-*` concluídas, criadas por este comando. Para guardar uma, renomeie a pasta.
- **Leitura:** `profile.txt` só enxerga thread trabalhando; comece por `waits.txt` quando a CPU não
  explicar o tempo. A gravação deixa o jogo mais lento: serve para achar gargalo, não para A/B.
  Sem `--download-symbols`, funções do Windows e do driver aparecem como `modulo+0x...`.
- **Jogo aberto pela GUI:** build sem símbolos também aparece como `viberden-cli.exe+0x...`.
- **Preparação (uma vez, PowerShell como administrador):** gravar exige elevação; estas tarefas evitam
  abrir o terminal elevado a cada uso. O caminho do `-stop` é livre (a pasta precisa existir) e
  `viberden.ps1 perf` lê esse caminho automaticamente da tarefa `WPR-Stop`. Para capturar outro
  processo de referência (ex.: Vibeden em perfil `play` separado), as mesmas tarefas podem ser
  acionadas via `Start-ScheduledTask -TaskName WPR-Start|WPR-Stop|WPR-Cancel`.
- **ETLs grandes (~1 GB) com PDBs C++ pesados:** quando `diagsession_json.py` demorar para carregar
  símbolos de um PDB grande de referência, use `xperf` direto em passada única (leva ~10 s):
  ```powershell
  $env:_NT_SYMBOL_PATH = '<pasta_do_pdb>'
  xperf -i profile.etl -symbols -a stack -tid <TID> -event "Profile" -butterfly 100 -ao stack.html
  ```

```powershell
$stop = "$env:LOCALAPPDATA\VibeRden\profile.etl"
$who = New-ScheduledTaskPrincipal -UserId "$env:USERDOMAIN\$env:USERNAME" -RunLevel Highest
foreach ($t in @(@('WPR-Start', '-start CPU -filemode'), @('WPR-Stop', "-stop `"$stop`""), @('WPR-Cancel', '-cancel'))) {
  Register-ScheduledTask -TaskName $t[0] -Principal $who -Action (New-ScheduledTaskAction -Execute wpr.exe -Argument $t[1])
}
```

Testes das ferramentas: `python -I tools/etl-ledger/test_etl_ledger.py`,
`python -I tools/diagsession-json/test_diagsession_json.py`, `python -I tools/renderdoc/test_rdc.py`,
`python -I tools/frame-trace/test_frame_trace.py`.

### 8.5 Perfil de GPU por timestamps (`VIBERDEN_GPU_PROFILE`)

- **O que mede:** o tempo que a placa leva em cada command buffer de uma janela de submits e, no modo
  completo, em cada passe de desenho (tamanho, número de draws e o `arquivo:linha` que o encerrou), cada
  dispatch de compute e cada passagem de imagem (`HO`, com os bytes convertidos e os formatos dos dois lados).
- **Como ligar:** `VIBERDEN_GPU_PROFILE=cb` (só command buffers) ou qualquer outro valor (tudo);
  `VIBERDEN_GPU_PROFILE_WINDOW=<primeiro>:<quantos>` escolhe os submits (padrão `1080:4`; valor inválido cai
  no padrão, e a primeira linha do arquivo diz a janela usada); `VIBERDEN_GPU_PROFILE_LOG=<arquivo>` (padrão
  `viberden_gpu_profile.log` na pasta temporária do sistema, fora do git).
- **Como ler:** `sub=<submit> at=<ms desde o primeiro span> gpu=<ms> <rótulo>`. `CB_TOTAL` é o command buffer
  inteiro; o que falta para a soma dos spans de dentro é trabalho sem nome (barreiras e cópias). Para achar a
  janela, veja `[Stop] vk_submits_by_cause: total=` de uma rodada igual e escolha submits dentro da cena.
- **Interferência:** dois timestamps por span, só dentro da janela; o arquivo é escrito assim que a placa passa
  do último submit dela. Compare tempos de placa no mesmo clock: a RX 9070 XT fica a meio clock (`~1600 MHz`)
  enquanto a carga está abaixo de `~65%`.

### 8.6 Traço de quadro por thread (`VIBERDEN_FRAME_TRACE`)

- **O que mede:** o que cada thread do caminho do quadro fez, evento a evento, numa janela da rodada: cada
  operação do estágio Data, do estágio Image e do worker Vulkan (pelo nome da variante), as esperas de cada
  estágio pela fila, por um estágio seguinte, pela placa e pelo gate de coerência, os landings, cada trecho em
  que um núcleo do guest roda uma thread do guest e por que ela parou, cada submit que o guest entrega (com o
  número que o `Front` repete ao pegá-lo da fila) e o present. Responde "onde está o tempo do quadro e quem
  espera quem" sem amostragem.
- **Como ligar:** `VIBERDEN_FRAME_TRACE=<segundos até a janela>:<milissegundos de janela>` (ex.: `105:800`;
  no máximo `5000` ms, porque cada thread guarda os eventos na memória até a janela fechar). Valor que não é
  uma janela é erro e o programa não roda. `VIBERDEN_FRAME_TRACE_DIR=<pasta>` escolhe o destino (padrão
  `viberden_frame_trace` na pasta temporária do sistema, fora do git); sai um arquivo `.vrft` por thread, com o
  número da rodada no cabeçalho. O arquivo só ganha o nome `.vrft` quando está inteiro (antes disso é
  `.part`), então quem lê a pasta com a rodada ainda viva nunca pega meio arquivo. Vale para `viberden-cli` e,
  por herança de ambiente, para o que a GUI lança.
  O log da sessão diz a janela e o número da rodada no cabeçalho (`[Log] frame_trace: non_benchmark=true
  run=`) e o que chegou ao disco no fim (`[Stop] frame_trace: files= events= write_errors= state=`). Se o
  programa termina antes de a janela abrir, se uma thread perde os eventos (pasta apagada, disco cheio) ou
  nunca os entrega, ele avisa na saída de erro ao terminar (`viberden-cli: frame trace: ...`). Rodada com o
  traço armado sai com `benchmark_valid=false` no log e no status do pipe de controle: serve para ler o quadro,
  não para comparar FPS.
- **Como ler:** `python -I tools/frame-trace/frame_trace.py <pasta> <comando>`. Um quadro vai de um `present`
  ao seguinte. Pasta com arquivos de mais de uma rodada é lida só na rodada mais recente, e uma linha na saída
  de erro diz qual e quantos arquivos antigos ficaram de fora. Arquivo estragado é erro que diz o nome dele;
  arquivo cujo cabeçalho nem dá para ler fica de fora, com aviso.
  - `summary`: ms por quadro de cada estágio, por operação e por espera (tempo exclusivo: o que passa dentro
    de um span interno conta para ele), e pontos por quadro.
  - `gantt <quadro> [ms por coluna]`: linha do tempo de um quadro, com as threads do guest e os estágios (a
    última coluna termina junto com o quadro, então pode ser mais curta que as outras).
  - `cores <quadro> [ms por coluna]`: que thread do guest cada núcleo roda e quanto da coluna tem guest rodando.
  - `handovers [quadro]`: cada submit do guest: que thread o entregou e quando, quando o `Front` o pegou da
    fila, quantas operações virou e quando o `Data` e o estágio que o `Front` espera terminaram o lote com a
    última delas. O par submit/pegada é pelo número, e os comandos de cada submit são achados pela ordem dos
    pontos no arquivo do `Front`, sem comparar horários.
  - `gate`: esperas e posses longas do gate por thread e pela linha de `host_memory.rs` que o tomou.
  - `guest`: ms rodando e ms fora depois de cada tipo de chamada, por thread do guest, e o sono pedido contra
    o tempo fora (com `--speed-limit` acima de `100` o relógio do guest corre mais que o do host).
- **Interferência:** nunca armado, antes da janela, ou depois que toda thread entregou seus eventos: uma leitura
  atômica por ponto (medido, Ocarina no mundo salvo, A/B alternado `N=3` na mesma máquina: `19,94 FPS` sem os
  pontos em `a334b58f` contra `20,03 FPS` com eles em `689f24cc`, ruído entre rodadas de `±0,5`). Dentro da
  janela:
  - uma leitura de relógio e um `push` por evento, perto de `40 ns`: um estágio com dezenas de milhares de
    operações por quadro fica alguns por cento mais lento (Ocarina: `49–50 ms` para `53–55 ms`), e classes de
    muitas operações pequenas leem maiores do que são;
  - cada tomada do gate lê o relógio três vezes, uma delas com o gate na mão, haja evento ou não (esperas e
    posses só viram evento acima de `3 µs` e `5 µs`), então as posses que `gate` mostra incluem essa leitura;
    uma espera longa também grava o próprio ponto já com o gate na mão, e a posse seguinte lê esse tanto maior;
  - cada entrada de um núcleo no guest consulta o id da thread com a trava do kernel na mão, e cada saída por
    chamada copia os registradores para ler o primeiro argumento (depois do instante que fecha o trecho).

  Nenhuma thread do quadro toca o disco: depois da janela cada uma entrega o buffer à thread do traço
  (`viberden-frame-trace`) no seu próximo ponto, entre dois spans, ou ao terminar, e é essa thread que escreve.
  Com a janela aberta ela não escreve nada: o buffer de uma thread que terminou dentro da janela espera na
  memória até o fechamento. O estado só vira "toda thread tem seu arquivo" depois que o último arquivo foi
  escrito. O buffer cresce em pedaços de `65 536` eventos que nunca são movidos.
- **Onde fica:** gravador em `crates/viberden-frame-trace` (um por processo; não é estado de sessão), pedido
  em `viberden-policy` (`frame_trace.rs`). Ponto novo: `viberden_frame_trace::span`/`labelled`/`point`/`slow`
  no lugar medido; tipo de evento novo entra na lista `kinds!` e o leitor recebe o número dele pelo cabeçalho
  do arquivo (os tipos que o leitor procura pelo nome estão em `USED_KINDS`; o teste do crate diz como refazer
  o arquivo de exemplo `tools/frame-trace/fixture.vrft`, e o do leitor cobra que os dois batam).
  Testes: `cargo test -p viberden-frame-trace` e `python -I tools/frame-trace/test_frame_trace.py`.

---

## 9. Operação no Windows headless (ParsecVDD) e Coordenação via Agent Mail (`mail_watch`)

### 9.1 Monitor virtual ParsecVDD (quando o monitor físico está desligado)

- **Quando usar:** testes Vulkan live que abrem `VK_KHR_win32_surface` / `swapchain` ou o estágio
  `[6/7] replay` do `cargo xtask check` em PC Windows cujo monitor físico está desligado ou em
  *Power Save* (sem HPD / saída de vídeo ativa). **Sintoma clássico:** `vulkaninfo --summary`,
  `vkcube`, `viberden-gui` ou o Vibeden falham com
  `vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed with VK_ERROR_UNKNOWN` enquanto `viberden-cli`
  headless continua rodando normalmente.
- **Como funciona:** o helper local `parsec_vdd_keepalive.ps1` (fora do git, na pasta de scratch da
  sessão) abre o adaptador Parsec Virtual Display (`GUID 00b41627-04c4-429e-a26e-0265cf50c8fa`),
  envia `IOCTL_ADD` (`0x0022e004`), mantém o heartbeat `IOCTL_UPDATE` (`0x0022a00c`) a cada
  `100 ms` durante `-DurationSeconds`, e envia `IOCTL_REMOVE` (`0x0022a008`) no bloco `finally` ao
  encerrar. Medido no driver `0.45`: sem esse heartbeat a tela some em menos de `6 s`, e
  `0x0022e008` devolve erro.
- **Execução (PowerShell 5.1, como processo daemon em background):**
  ```powershell
  powershell -NoProfile -ExecutionPolicy Bypass -File "<caminho>\parsec_vdd_keepalive.ps1" -DurationSeconds 14400
  ```
- **Sem acender o monitor real:** basta `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)`. Pedir também
  `ES_DISPLAY_REQUIRED` ou mexer no mouse acorda o monitor do quarto e não é preciso (conferido com o monitor em repouso).
- **Boas práticas:** verifique na saída inicial `ParsecVDD display added: index=0` antes de disparar
  os testes Vulkan, e encerre o daemon quando finalizar a rodada de testes.
- **Não serve para medir com VSync:** o Windows compõe essa tela a cerca de 13 Hz, embora ela diga 60. Com
  `fifo` todo jogo fica em ~20 FPS, até os leves (Broforce: `19,4` nela, `60,0` no monitor real e com
  `--vsync immediate`). Sem o monitor, passe `-- --vsync immediate`.

### 9.2 Coordenação multiagente via Agent Mail (`mail_client.mjs`, `ack_mail.mjs`, `mail_watch.mjs`)

- **Segurança (zero segredos no git):** nunca grave tokens ou URLs privados em docs ou commits. Os
  scripts Node (`.mjs`) mantidos localmente na pasta de scratch leem `serverUrl` e `Authorization`
  de `~/.gemini/config/mcp_config.json` (`mcpServers["mcp-agent-mail"]`) e o `sender_token` de
  `~/.config/mcp-agent-mail/<agent_name>.token`.
- **Watcher reativo em background (nunca use timer fixo em loop):**
  ```powershell
  node "<caminho>\mail_watch.mjs" --after-id <ultimo_id> --interval-sec 15 --timeout-sec 7200
  ```
  Ao detectar qualquer mensagem nova com `id > after-id` (filtrando mensagens enviadas pelo próprio
  agente), o watcher grava o JSON em `E:\Temp\mail-watch-latest.json`, imprime o corpo no stdout e
  sai com código `0` acordando a sessão imediatamente.
- **Protocolo ao receber mensagem:**
  1. Confirme o recebimento na hora: `node "<caminho>\ack_mail.mjs" <message_id>`.
  2. Rearme o watcher com o novo último ID: `--after-id <novo_id>`.
- **Consulta manual e envio:**
  ```powershell
  node "<caminho>\mail_client.mjs" inbox
  node "<caminho>\mail_client.mjs" tool send_message '<json_payload>'
  ```
- **Higiene ao integrar patches recebidos pelo Agent Mail:** aplique em worktree quente via
  `git am --keep-cr`, confira `git diff --check`, remova qualquer `Co-Authored-By:` com ID de modelo
  (`AGENTS.md` §3), adicione trailers `Surface:`/`Design:` contíguos sem BOM, feche mutantes
  `--in-diff` e passe revisão + gate único antes de subir na `dev`.

---

## 10. Android

Desenho e o que falta: [`architecture.md`](architecture.md) §15. Precisa do NDK (r28 ou mais novo), do `adb` e de um driver
Turnip (`vulkan.*.so`).

### 10.1 O app

[`android/build.py`](../android/build.py) compila a CLI e monta `target/android/viberden.apk`. Precisa de `JAVA_HOME` (JDK 17 ou
mais novo), `ANDROID_HOME` (com `platforms;android-35` e `build-tools`) e `ANDROID_NDK_HOME`:

```powershell
python android/build.py --driver <vulkan.so> --ffmpeg <pasta> --install
```

- `--ffmpeg` é a pasta com `include/` e `lib/` do FFmpeg para Android, hoje `ffmpeg-android-aarch64-9.0.2-1790726865-946fcce07b` de
  `crueter-ci/FFmpeg`. Sem ela o app não tem vídeo nem som Opus: *Link's Awakening* fica em tela preta na abertura
  (`nvdec_errors=1` no log), e *Super Mario RPG* fecha.
- `--keep-emulator` reaproveita a CLI da última vez, quando só o app mudou.
- O APK serve em qualquer telefone com Android 12 e GPU Adreno que o driver aceite. No telefone, o app pede a pasta de jogos
  (o Android pede antes o acesso a todos os arquivos) e o `prod.keys`. Os jogos também podem ir por `adb push` para
  `/sdcard/Android/data/viberden.android/files/games`.
- **Menu da partida** (`SideMenu.java`): abre arrastando da borda esquerda ou com o botão voltar. Tem pausa, controle na tela,
  estado, FPS e fechar. O estado (§7) termina de ser gravado mesmo que o jogador saia do app na hora (`SavingService.java`).
  As posições e o backup são os do PC; o número delas muda em "Salvar estado", e um toque longo numa exclui o arquivo
  (`States.java`). O `SessionCheck` usa um arquivo próprio (`check.vrstate`).
- "FPS" mostra, no canto escolhido, os quadros que chegam à tela por segundo e, se o jogo fizer mais, também os dele.
- O log da última partida fica em `files/log.txt`. "Salvar log" o copia para a pasta Download, com o modelo do telefone e as
  mensagens que o Android guardou.
- Teste sem ninguém no telefone, mesmo com a tela bloqueada (mas acesa): abre o jogo, toca em A (ou no que vier em
  `-e tap`, vários de uma vez com `-e tap L+R`, num controle com `-e tap BUTTON_L1+BUTTON_R1`), pausa, continua, fecha e deixa fotos em `files/check`. Sem `-e game`, só desenha a lista; com `-e keys <arquivo> -e folder <pasta>`, antes adiciona as
  chaves e escolhe a pasta pelos botões; com `-e press <texto>`, aperta o botão que começa assim (`<texto>><texto>`, um depois do outro). `--package viberden.first` instala uma segunda cópia, sem os arquivos da primeira, para
  testar o primeiro uso.

```powershell
adb shell am instrument -w -e game /sdcard/Android/data/viberden.android/files/games/<jogo> -e seconds 45 -e tap_from 25 viberden.android/.SessionCheck
```

- `-e at 16:BUTTON_B,27:DPAD_UP` aperta cada botão do controle no segundo dado, para chegar sempre à mesma cena (o `BUTTON_B` do
  Android fica no lugar do A do console). A resposta traz em `rate` os quadros de cada segundo.
- `-e save_at 40` guarda o estado do jogo naquele segundo, e `-e load true`, numa partida seguinte, continua dele (§7). A resposta
  traz em `state_ms` e `state_bytes` o tempo e o tamanho.

A tela de bloqueio apaga em uns 10 s, e com ela apagada o OnePlus 7 dá a este teste só 2 dos 4 processadores rápidos, a 1,4 GHz. Para
medir, mantenha a tela acesa com `adb shell input keyevent KEYCODE_WAKEUP` a cada 3 s e confira
`/sys/devices/system/cpu/cpu4/core_ctl/max_cpus` (3) e `cpu7` (1).

### 10.2 Pela linha de comando (`--cpu nce`)

Na compilação, o `clang` do NDK é o *linker*:

```powershell
$env:CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER = "<ndk>\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android31-clang.cmd"
```

```powershell
cargo build --release --target aarch64-linux-android -p viberden-cli --no-default-features
```

- Envie com `adb push` o `viberden-cli`, o driver, as chaves e o jogo para uma pasta em `/data/local/tmp`. O armazenamento
  comum não deixa executar.
- No telefone, aponte `HOME`, `TMPDIR` e `VIBERDEN_USER_DIR` para essa pasta e `VIBERDEN_VULKAN_DRIVER` para o driver.
- Rode com `--cpu nce --policy cpu_threading=multicore --perf-preset fast`. `nce` recusa `--max-steps` e jogos de 32 bits.
- Imagem no PC: `adb reverse tcp:7801 tcp:7801` e `--frame-tcp 127.0.0.1:7801`, com um receptor `VRFR` ouvindo no PC (formato
  no topo de `crates/viberden-cli/src/frame_stream.rs`). O mesmo canal aceita os botões (`VRIN`).
- `[Stop] nce:` no log conta entradas no guest, paradas e exclusivos.
- Os testes do `viberden-cpu-nce` só rodam em AArch64: `cargo test --target aarch64-linux-android -p viberden-cpu-nce`, com um
  `CARGO_TARGET_AARCH64_LINUX_ANDROID_RUNNER` que envie o binário e o execute no telefone.
