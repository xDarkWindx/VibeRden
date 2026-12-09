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
código de saída atrás de pipe e imprime contagens reais — 0 casos executados não conta):

```sh
cargo xtask check                 # verificação completa padrão da dev
cargo xtask check --mutants       # inclui cargo-mutants no diff (código promovido)
cargo xtask check --windows-only  # apenas cross-check x86_64-pc-windows-msvc
```

O que `cargo xtask check` executa (conforme cada estágio existe no workspace):
1. `cargo test --workspace` (todos os crates puros da Camada 1 + testes de integração).
2. Checagem de validade de chaves experimentais (falha se qualquer chave temporária venceu).
3. `cargo check --target x86_64-pc-windows-msvc` e `--target aarch64-linux-android` sobre os crates
   em Rust puro (na nuvem/Linux), ou build nativo no Windows. A ponte C++ do `dynarmic` não é
   conferida para Windows na nuvem: o comando imprime `bridge: windows not checked here`.
4. Validação de `viberden-shader`: `spirv-val` + testes estruturais do emissor (ex.: CAS loop,
   bitfields não modelados).
5. Replay headless dos traces sintéticos (`.vrtrace`) com `VK_LAYER_KHRONOS_validation` e
   conferência de round-trip.
6. Verificação de hashes citados e ausência de logs/traces comerciais na árvore git.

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
# Replay headless (lavapipe na nuvem para lógica/VUID; GPU real no Windows para driver e velocidade):
viberden-cli replay <trace.vrtrace> --out <dir> [--frames N] [--validation]

# Verificação obrigatória de integridade (round-trip):
viberden-cli replay A.vrtrace --record B.vrtrace --record-from 2 --out <dir>
# Exige hashes XXH3-128 idênticos de A e B a partir do frame 2.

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

Ativado sob demanda (`--debug-server 127.0.0.1:6545`, apenas loopback; desativado por padrão).
Objetivo: **nunca precisar recompilar com logs `[Diag...]` temporários** para inspecionar um draw,
buffer, descritor ou shader. Expõe JSON-RPC local (compatível com CLI e adaptador MCP):

| Método | Para quê |
| --- | --- |
| `status` | Estado da sessão, commit/`-dirty`, políticas efetivas, `benchmark_valid`, FPS/frametime, `draws/frame`, áudio/underruns, shaders rejeitados únicos, último erro e saúde do guest (`svc_breaks`, `unmapped_faults`, `oom_alloc_failures`, `gpu_device_errors`) |
| `gaps` | Snapshot ao vivo do `ServiceGapReport` e ranking de opcodes/shaders rejeitados únicos |
| `screenshot` / `frame_dump` | Captura de tela ou dump pass-a-pass (alvos + entradas amostradas + manifesto de hashes) para achar a **primeira divergência visual** |
| `dump_shader` | Salva por `<hash\|gpu_va>` em 1 pasta: SASS bruto + disassembly + IR Ampere + SPIR-V + ambiente + motivo exato (zero recompilação) |
| `read_mem` | Lê bytes ao vivo tanto por **CPU VA (`GuestVAddr`)** quanto por **GPU VA (`GpuVAddr`)** |
| `capture_rdc` | Dispara captura RenderDoc (integrável a CLI headless para listar draws/dispatches que escreveram no alvo final, descritores, constantes e histórico de pixel) |
| `reject_shaders` | Rejeita/restaura hashes de shader de 16 dígitos hex ao vivo para bissecção visual binária |
| `trace_record` / `trace_stop` | Inicia/encerra gravação de `.vrtrace` em fronteira limpa |
| `input` / `input_sequence` | Botões, **`hold`**, analógicos **`left_stick` / `right_stick`** (EULAs/menus) e duração com **unidade explícita (`ms` vs `frames`)** |
| `log_tail` / `log_filter` | Lê log recente sem tocar em arquivo bloqueado |
| `pause` / `resume` / `quit` | Controle limpo da sessão |

---

## 7. Checkpoints (saves), referências visuais e políticas

- **Checkpoints e referências visuais (fora do git):** manter no PC de teste uma pasta local de
  saves pós-EULA/menu e **1 screenshot de referência por cena-chave** de cada jogo, para revalidar
  regressões de imagem e FPS em segundos sem depender de "rodou a 60 FPS = imagem certa" (falta
  de fundo, iluminação ou cena 3D só aparece comparando contra referência real).
- **Políticas formais:** uma única entrada `VIBERDEN_POLICY=nome=modo,...` (além de perfis por
  título como dados editáveis), com log obrigatório `[Policy] effective:` na abertura da sessão.
- **Bissecção de JIT:** `VIBERDEN_POLICY=cpu_backend=dynarmic-base` (volta à árvore pré-`5531e8c5`)
  ou `VIBERDEN_POLICY=cpu_jit_off=nome,...` (desliga otimizações individuais sem recompilar).
- **Chaves experimentais:** toda chave temporária vive na tabela versionada de experimentos com
  data de validade cobrada por `cargo xtask check`.
