# Arquitetura do VibeRden

Documento vivo único do desenho arquitetural do **VibeRden** (atualizar no lugar quando uma
mudança estrutural alterar contratos, threads, fronteiras ou donos de estado; histórico fica no
`git`). Todo conteúdo aqui é subordinado a [`PRINCIPLES.md`](../PRINCIPLES.md).

---

## 1. Escopo, Alvos, Licença e Escada de Bring-up

### 1.1 Decisões fundacionais (evidência e critério de derrubada)

| Decisão | Escolha | Evidência / porquê | O que a derrubaria |
| --- | --- | --- | --- |
| **Linguagem do núcleo** | **Rust** (workspace multi-crate) | Mesmo compilador na nuvem e no alvo para os crates em Rust puro (`cargo check --target x86_64-pc-windows-msvc` passa a partir do Linux só sem dependência de build C/C++ — ver §2); dono por thread e posse verificados em compilação; crates puros `#![forbid(unsafe_code)]`; elimina divergências de compilação C++/MSVC. | Custo de tradução dos protocolos dos forks C++ travar o bring-up por meses ou inviabilidade prática da ponte FFI para `dynarmic` no Windows. |
| **Plataformas suportadas** | **Switch 1 (64-bit e A32) como plataforma de primeira classe** na Fase 1, seguido de **Switch 2 (NX2)** na Fase 2 sobre a base madura | Switch 1 entrega oráculo externo aberto (`libnx`/`deko3d`, `amberlith`, catálogo amplo real) e consolida IR, SPIR-V, motor Vulkan 1.3+, HOS e `.vrtrace`, que são reaproveitados diretamente no Switch 2 (NX2). | Decisão explícita do autor alterando a ordem ou o escopo das plataformas. |
| **CPU / JIT** | **Interpretador AArch64 puro em Rust (oráculo)** + **`dynarmic` A64 via FFI em duas bibliotecas dinâmicas sob a mesma ABI C** (`dynarmic-base` pré-`5531e8c5` como fallback estável + `dynarmic-fast` otimizado do `Vibeden`); **JIT próprio só se medido** | Interpretador puro sozinho é lento demais para sessões longas e traces; `dynarmic-base` garante chão firme no bring-up e bissecção rápida de bugs estranhos em jogos longos sem colisão de símbolos C++, enquanto `dynarmic-fast` entrega o ganho já medido (FE 47,82 → 53,47 FPS, sem LTO, `f334540`) assim que fechar no oráculo diferencial nas duas ABIs. | `dynarmic` se mostrar teto medido de desempenho/compatibilidade sem correção viável, ou FFI/fastmem se mostrar instável no Windows. |
| **Plataforma e backend (Fase 1)** | **Windows x64 + Vulkan direto (`ash`, sem RHI)** + CLI/janela mínima; crates puros e replay headless também no Linux | Validação real de driver e desempenho ocorre no Windows + GPU real; crates puros e replay em lavapipe permitem verificação contínua na nuvem. Sem RHI até existir um segundo backend real. | Necessidade imediata de segundo backend gráfico antes de fechar os jogos de referência. |
| **Frontend e Temas** | **Sem `egui` descartável na Fase 1**; núcleo nasce como biblioteca/serviço dirigido por `viberden-control` sem conhecer toolkit, preparado para acoplar o launcher Qt com temas (`Vibeden/src/yuzu/theme/`) depois | `src/yuzu/theme/` (~13,5k linhas) é quase totalmente desacoplado do núcleo e entrega skins/manifestos/overlay que `egui` não atende. Separar controle e superfície agora evita retrabalho. | Decisão explícita de abandonar temas Qt e adotar outro frontend definitivo. |
| **IR de Shaders** | **IR única no superconjunto Ampere**, com **frontend Maxwell completo** (Fase 1, Switch 1) e **frontend Ampere/NX2** (Fase 2, Switch 2) → backend SPIR-V puro compartilhado | Evita repetir o lowering Ampere → Maxwell herdado dos forks e permite reutilizar integralmente IR, otimizações e backend SPIR-V nas duas plataformas. | Divergência semântica irreconciliável entre Maxwell e Ampere que exija IRs distintas (não observada no `Vibeden`). |
| **Licença** | **GPL-3.0-or-later** | Compatível com referência/derivação de fatos de hardware do `Vibeden`/`yuzu`, uso de `dynarmic` e reaproveitamento futuro de `src/yuzu/theme/`. | Mudança explícita de requisito de licenciamento pelo autor. |
| **Fluxo de branches** | `dev` (integração diária) + `main` (marcos validados) | Separa desenvolvimento incremental de marcos estáveis sem acumular histórico paralelo. | Preferência do autor por trunk único na `main`. |

### 1.2 Escada de bring-up — Fase 1 (Switch 1 completo) → Fase 2 (Switch 2 / NX2)

1. **Fase 0 — Fundação fixa (antes de emular jogos):** workspace Rust, tipos de domínio e fatos
   separados, `Handle<Domain>`, ciclo de sessão sem globais, tabela de políticas + log efetivo,
   esqueleto de `viberden-control`, formato `.vrtrace` com trace sintético e replay headless.
2. **Fase 1 — Switch 1 completo (plataforma de primeira classe, 64-bit e A32):**
   - **Degrau 1A (`GGLinnk/nxdiag`, MIT — smoke de sistema sem exigir 3D):** `nxdiag.nro`
     (`nxdiag export` → `report.json`), que renderiza UI em framebuffer software e testa varredura
     completa de `svcGetInfo`/`svcQueryMemory`, 19 serviços HOS, FS (round-trip 4 MiB), multi-core
     e bring-up básico de `deko3d`, conferindo contra referência real/emulador maduro (ignorando
     checagens específicas de CFW).
   - **Degrau 1B (`scarletnx/amberlith`, GPL-3.0 — NRO Switch 1 sobre `deko3d`):** suíte profunda
     validada em **Switch 1 real** (`cpu`, `kernel`, `display`, `service`, `graphics`, `blit2d`,
     `nvn` API 55, readbacks, formatos, `report.jsonl` + corte de log por falha), passando no
     `InterpA64` e no `dynarmic-base` (`verify-base`).
   - **Degrau 1C (catálogo Switch 1 + `.vrtrace` + A32):** fechar os blocos coerentes completos de
     Maxwell/GPU (memória global/atômicas, texturas/samplers/formatos, ALU/FP16, subgroups,
     storage images, geometria/tesselação, compute `QMD`, `Fermi2D`), serviços HOS e suporte **A32**
     (32-bit, precedido de RFC curto próprio fechando modelo de threads, ABI FFI e `verify-base`
     A32 antes de codar) para rodar um catálogo amplo de jogos Switch 1 com imagem certa em `exact`,
     somado a captura e replay determinístico (`.vrtrace`) com **round-trip validado**
     (`replay --record --record-from N` reproduzindo hashes idênticos). Em coerência com
     `PRINCIPLES.md`, homebrews e jogos de referência continuam sendo a porta de validação de cada
     bloco coerente, e o catálogo amplo é o alvo à medida que esses blocos fecham.
   - **Critério de entrada na Fase 2:** degraus 1A–1C maduros com base Maxwell/GPU/HOS/A32 e
     `.vrtrace` verdes → **Switch 2 (NX2)** entra em cima dessa base compartilhada sem reescrever
     IR, backend SPIR-V ou motor Vulkan.
3. **Fase 2 — Switch 2 (jogos de referência em ordem):**
   - **Entrada NX2 (sem GPU):** famílias não-gráficas de `amberlith-ounce`
     (`MODE="quick cpu kernel display service"`) para validar loader ExeFS, NPDM Switch 2 (ACID
     magic em `0x300` vs `0x200`), layout de RAM de 12 GB, kernel e serviços em modo Switch 2.
     *(A suíte gráfica `nvn2` de `amberlith-ounce` **não** se aplica ao `VibeRden`: `api231_surface.c`
     não emite GPFIFO e exige hook HLE de NVN do ScarletNX; os shaders `ounce/shaders/*.sm86` podem
     ser aproveitados só como casos sintéticos de `viberden-shader` após conferência de encoding em
     `nvcc -cubin -arch=sm_86` + `nvdisasm`.)*
   - **Pokopia** (`0400A3A01EE4C000`, leve, 60 FPS) → capturar traces reais e consolidar contratos
     NX2 (`vi2`, canais nativos, shaders Ampere, QMD, macros Turing/Ampere).
   - **Ocarina** (`0400486024DEC000`), **Fire Emblem** (`04007EF01F8AE000`), **Bananza**
     (`040074A01BF12000`) — abrindo primeiro em `exact`, gravando traces reais, medindo tetos e só
     então promovendo caminhos rápidos verificados por `verify`.

---

## 2. Fronteiras de Código e Mapa de Crates

O workspace Rust divide o projeto em três camadas rígidas. **Nenhuma regra de validade, coerência,
tradução ou política pode depender de Vulkan, janela, OS ou FFI.**

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ CAMADA 3 — Executáveis / Cascas                                            │
│   viberden-cli   (headless, replay .vrtrace, testes/oráculo, debug server) │
│   viberden-app   (janela mínima Fase 1 via winit; depois launcher Qt)      │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ sessões (app / cli run): viberden-control + NativeSurface
                                │ ferramentas offline do cli (replay/shader/oracle): núcleo direto
┌───────────────────────────────▼────────────────────────────────────────────┐
│ CAMADA 1 — Crates Puros (#![forbid(unsafe_code)], testáveis em qualquer OS)│
│   viberden-build-info     identidade de build, git -dirty, wrapper rustc   │
│   viberden-types          endereços, 10 fatos tipados, Handle<Domain>      │
│   viberden-policy         tabela única de políticas, constraints, log      │
│   viberden-session        máquina de estados da sessão, descartes/erros    │
│   viberden-hw-spec        fatos de hardware (tabelas geradas/declarativas) │
│   viberden-memory-model   GMMU/SMMU lógica, PageLedger lógico, decisões    │
│   viberden-gpu-core       GPFIFO/Puller, motores, macros, QMD, .vrtrace    │
│   viberden-shader         IR Ampere, frontends Maxwell/Ampere, SPIR-V      │
│   viberden-cpu-interp     interpretador AArch64 puro (oráculo diferencial) │
│   viberden-hos            kernel HOS, SVCs, IPC, loaders, serviços HLE     │
│   viberden-control        protocolo de controle, perfis por título, estado │
│   viberden-frame-trace    traço de quadro por thread (janela, diagnóstico) │
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ traits/interfaces finas sem despacho quente
┌───────────────────────────────▼────────────────────────────────────────────┐
│ CAMADA 2 — Ilhas `unsafe` Explícitas (cada bloco exige `// SAFETY:`)       │
│   viberden-host-mem       RAM do guest, fastmem (VEH/SIGSEGV), page traps  │
│   viberden-cpu-dynarmic   ponte FFI C para dynarmic A64 (sem panic em FFI) │
│   viberden-gpu-vk         Vulkan direto (ash), caches físicos, swapchain   │
│   viberden-alloc          blocos pequenos do host, em listas por thread    │
│   viberden-aes-arm        AES nas instruções do AArch64, para o viberden-hos│
│   viberden-audio-host     saída de áudio do host (WASAPI + mixer multi-stream)│
│   viberden-video-dec      FFI libavcodec/libdav1d (NVDEC, vídeo nativo)    │
└────────────────────────────────────────────────────────────────────────────┘
```

### Regras das fronteiras
- **Crates da Camada 1** levam `#![forbid(unsafe_code)]` no `lib.rs` e compilam/testam com `cargo
  test` puro no Linux e no Windows sem Vulkan, driver ou C++.
- **Crates da Camada 2** isolam `unsafe` ao menor escopo possível, com comentário `// SAFETY:`
  nomeando a invariante exata em todo bloco `unsafe`.
- **Sem despacho virtual no caminho quente:** usar genéricos/enums fechados em vez de `dyn Trait`
  em loops de draw, método GPU, leitura de memória ou instrução CPU.
- **Sem RHI:** `viberden-gpu-vk` fala direto com Vulkan (`ash`). A separação entre lógica pura
  (`viberden-gpu-core`, `viberden-memory-model`) e execução física (`viberden-gpu-vk`) existe para
  testabilidade, determinismo e clareza de donos — não para abstrair múltiplas APIs gráficas.
- **Dados do guest nunca disparam `panic!` / `unwrap()` / `expect()`:** qualquer entrada inválida
  do guest (contagem, offset, tamanho, handle, formato, instrução, ioctl) retorna `Result`
  tipado, incrementa contador e loga erro/warning.
- **Aritmética explícita, cobrada por lint:** `+`, `-`, `*` e `<<` em inteiro levam panic no build
  debug e viram em silêncio no release (o perfil release do Rust desliga `overflow-checks`). Nos
  crates da Camada 1 vale `clippy::arithmetic_side_effects = "deny"`: toda conta diz o que quer
  (`checked_*` com erro tipado, `saturating_*` com contador ou `wrapping_*` com motivo no
  comentário). Ligar `overflow-checks` no release das ilhas é política a medir, não padrão.
- **Fatos de hardware (`viberden-hw-spec`):** registradores, offsets, bitfields, formatos e hashes
  de macro são declarados como dados (não copiados como código imperativo do `Vibeden`) e
  conferidos contra segunda fonte (`rnndb` / `deko3d`) sempre que aplicável.
- **Unidades e índices tipados, não só endereços:** `ByteLen`, `WordCount` e `PageIndex` são
  newtypes distintos dos endereços, e existe **uma única API de tradução** (sem variante que
  devolve "base da página"). Evidência: `Vibeden 5982c380` (contagem em words usada como bytes num
  clear), `f2f538ee` (máscara aplicada ao índice da página em vez do endereço), `a63f3879`.
- **Chave de cache/hash é struct sem padding** (`derive(Hash, Eq)` ou bytes via `zerocopy`), nunca
  hash por prefixo de tamanho variável nem `memcmp` sobre padding. Mutação obrigatória: "mudar o
  campo muda a chave". Evidência: `Vibeden eaf78ce0` (line stipple fora do prefixo hasheado →
  pipeline errado vindo do cache em disco), `d1b1aa89` (padding de stack tornava payloads iguais
  diferentes).
- **Teste exercita o componente de produção, nunca um dublê copiado à mão** (evidência:
  `Vibeden 8dcbeb8d`, modelo `Back` duplicado no teste; `07aa72ca` e `db6cd540`, dois caminhos para
  a mesma coisa com só um deles respeitando a entrada/chave).
- **Coleções de sessão têm teto e gauge** (evidência: `Vibeden 857a66a6`, lista que crescia a
  sessão inteira sem leitor) e **varreduras com callback devolvem `ControlFlow`** (`2957e1e7`:
  callback que "parava" a varredura nunca parou).
- **Toolchain fixada e igual nos dois PCs:** `rust-toolchain.toml` + `Cargo.lock` versionados; o
  compilador C++ da ponte `dynarmic` também é fixado e sai no log (evidência: `Vibeden 71414012` —
  dois MSVC diferentes entre os PCs, LTCG derrubando o link com `C1001`, e uma partida "boa"
  medida sem LTCG).
- **Camada 1 não tem dependência de build C/C++** (nem transitiva: nada de crates `*-sys`). É o
  que mantém o cross-check da nuvem verdadeiro. Medido aqui (cargo 1.97.0, 1 rodada cada, crate
  de teste): com `zstd = "0.13"` o `cargo check` para `x86_64-pc-windows-msvc` falha em `zstd-sys`
  ("failed to find tool lib.exe") e para `aarch64-linux-android` falha por falta do clang do NDK;
  com um `.cpp` compilado por `cc` falha igual; com `ruzstd` (Rust puro) passa nos dois alvos.
  O C++ da ponte `dynarmic` (Camada 2) é compilado de verdade no Linux da nuvem e no Windows do
  usuário; a nuvem **não** o confere para Windows, e o comando de verde imprime isso em vez de
  pular calado. *Não testado: `clang-cl` + `xwin` como cross-check do C++ na nuvem.*
- **Verificação das ilhas `unsafe` e de todo código lock-free:** `cargo miri test` nos crates puros
  e nas estruturas de fila/publicação, `loom` em toda estrutura lock-free própria e TSan nos
  testes de `viberden-host-mem`. Primitiva de sincronização própria só com teste `loom`; o padrão
  é `std`/`parking_lot`. Evidência: `Vibeden 3c88b753` (wake espúrio e truncamento `u32` num
  `Event::WaitFor` próprio), `1d0715d3` e `1fbb12c7` (publicações que precisaram virar `SeqCst`).
  *Grau: hipótese quanto à eficácia — nenhuma dessas ferramentas rodou ainda aqui.*

---

## 3. Ciclo de Vida de Sessão (Zero Globais Mutáveis)

Lição herdada de `Vibeden/src/video_core/session_lifecycle.h`: globais soltos e destruição em
ordem implícita de membros causam corridas no shutdown e contaminação entre partidas.

### Hierarquia de posse
- **`Runtime` (nível de processo):** criado uma vez no boot do executável. Possui apenas:
  - sink de logging (com commit git, build, ambiente);
  - resolução de políticas de fronteira `Process`;
  - instância/dispositivo Vulkan (opcional; ausente em testes puros) ou fábrica de contexto.
  - **Não guarda nenhum estado de jogo, página, cache ou canal.**
- **`Session` (nível de partida — dono único):** criada ao abrir um título ou iniciar um replay.
  Possui, direta e exclusivamente:
  - `SessionLifecycle` (máquina de estados monotônica + contadores de descarte/violação);
  - resolução efetiva de políticas de fronteira `Session` (herdando `Process` + perfil por título);
  - `GuestMemory` (`viberden-host-mem`) e `PageLedger` (estruturas por página de 4 KiB);
  - `Kernel` + `Services` (`viberden-hos`);
  - `CpuCluster` (`InterpA64` e/ou `DynarmicA64`) e tratador de exceção fastmem vinculado à sessão;
  - `GpuSubsystem` (`viberden-gpu-core` + `viberden-gpu-vk`) e `TraceRecorder` opcional;
  - `HostTimer` e `PresentQueue`.

### Máquina de estados de `SessionLifecycle`
Estados avançam **apenas para frente** dentro de uma sessão:

```text
Idle ──► Running ──► StoppingProducers ──► StoppingGpu ──► DrainingBackend ──► Stopped
  ▲                                                                               │
  └────────────────────────── nova Session (drop limpo) ──────────────────────────┘
```

1. **`StoppingProducers`:** sinaliza stop token para núcleos CPU, serviços HLE (`nvdrv`/`vi`),
   timers e entrada; aguarda `join` de todas as threads produtoras. Novos envios são rejeitados e
   contados.
2. **`StoppingGpu`:** drena ou descarta comandos não executados (contados em `SessionDiscards`),
   encerra workers de shader e finaliza eventual gravação de trace de forma limpa.
3. **`DrainingBackend`:** única barreira de `vkDeviceWaitIdle` permitida no ciclo normal; processa
   unmaps/destruições adiadas, libera swapchain/recursos Vulkan e desarma o tratador de fastmem.
4. **`Stopped`:** todas as threads da sessão terminaram. `drop(session)` libera 100% da memória.
   Abrir uma segunda partida constrói uma nova `Session` zerada — nenhum estado sobrevive.

Qualquer transição fora de ordem, recurso ainda armado após sua fase ou item descartado incrementa
contadores em `SessionDiscards` / `SessionViolations` e emite log `[Session]`. `SessionLifecycle`
empacota `(SessionState, SessionExitMarker)` atomicamente num único `u8` (sem *tearing* entre
estado e marcador) e publica `SessionExitMarker::Unclean` (invalidando `benchmark_valid`) sempre que
qualquer fase termina com `remaining_armed > 0`. Mutações de superfície passam por plano em duas
fases (`SurfacePlan`) vinculado à `SessionId` e à revisão monotônica do `SurfaceController`
(avançada em todo `commit`, `abort` e `detach`, rejeitando planos obsoletos como `StalePlan`),
bloqueado a partir do início do encerramento (mantendo `detach` liberado para limpeza). Alterações
de políticas `Quiescent` exigem fronteira quiescente validada em escopo emprestado não forjável
(`QuiescentScope` em `Idle`, pausa observada `PausedObserved` após reconhecimento dos produtores
ativos ou `FrameBoundary` de uso único expirado ao sair do escopo, retomar, trocar superfície ou
encerrar), sem acesso irrestrito `&mut PolicySet` em `Runtime` ou `Session` (apenas rebaixamento
seguro para `exact`, bloqueado contra re-promoção silenciosa na mesma sessão) e com `GuestHealth` e
`VerifyStats` estritamente monotônicos (sem reset público).

### 3.0 Coletâneas: um programa chama outro
Uma coletânea guarda os jogos como programas do mesmo título, numerados a partir de zero, e abre num menu
que é um deles. `IApplicationFunctions::ExecuteProgram` anota em `ProgramSwitch` o número do próximo e os
parâmetros deixados para ele (`UnpopToUserChannel`) e pede o fim da sessão
(`StopReason::NextProgram`). A CLI (`run_programs`) desmonta tudo e abre outra sessão com o programa pedido,
no mesmo processo e no mesmo log. Nada mais atravessa. Uma atualização só vale
para o programa de mesmo número; se não traz nada para o que roda, ele abre sem ela e o log diz. A GUI só vê uma conexão nova na mesma porta e
reenvia áudio e controles ao vivo. Os saves são do programa zero, seja qual for o que roda.

### 3.1 Preparação para save states

Cada dono mantém explícito o que altera o próximo passo do guest. Conservar identidades,
referências compartilhadas e números visíveis ao guest (handles, fds, domínios IPC).
Na retomada, remapear referências internas. Threads, ponteiros, handles Vulkan, proteções,
código JIT e caches do host são reconstruídos. Nenhuma serialização por quadro.

- Antes de bloquear em SVC ou IPC, registrar na thread emulada a continuação, condição
  e prazo virtual. A espera do host deve ceder à pausa sem completar a operação do guest.
  Eventos pendentes têm dono, ação, dados e ordem recuperáveis mesmo sem a pilha original.
- O relógio virtual da sessão governa prazos, contadores e dispositivos. Mediar tempo
  externo e entropia nos serviços. Em teste determinístico, controlar essas entradas.
- Arquivos abertos têm montagem, identidade, modo e posição quando aplicável. Distinguir
  escritas pendentes e confirmadas. O estado do sistema de arquivos faz parte do corte (§9.2).

### 3.2 Serviços de rede e multiplayer

Todo estado de rede da partida (`bsd`, `nifm`, `ldn`, DNS) pertence à `Session`, encerra
em `StoppingProducers` (§3) e fica totalmente separado do servidor local de controle (§11.1).

- **Transporte injetável (Camada 1 sem socket do SO):** serviços de rede em `viberden-hos`
  recebem um transporte abstrato na criação da `Session` (como `HostFs` em §15), com padrão
  `Offline` reproduzível. Testes puros podem conectar 2+ sessões por transporte virtual em
  memória; adaptadores de host (`LAN` ou salas remotas futuras) ficam fora da Camada 1.
- **Sem espera global nem pilha bloqueada:** operações bloqueantes (`poll`, `recv`, eventos
  `ldn`) registram continuação na `KThread` e cedem à pausa e ao shutdown (§3.1). Uma thread
  aguardando rede nunca bloqueia os demais núcleos virtuais, o quadro nem a GPU.
- **Limites, identidade e segurança:** filas limitadas e pacotes por valor; todo pacote
  externo passa pela mesma validação fechada que dados do guest (sem `panic!`/`unwrap()`,
  com contadores e `LogBudget`). A identidade emulada do console (MAC, endereço local, nó
  `ldn`) é separada das interfaces físicas do host.
- **Offline por padrão, telemetria e save states:** nenhuma partida abre rede externa sem
  habilitação explícita registrada no cabeçalho do log (§10.2), e transporte externo ativo
  marca `benchmark_valid = false`. Save states (§9.2) ficam indisponíveis enquanto houver
  sessão de rede/multiplayer ativa.

---

## 4. Verdade, Fatos Separados e Generational Handles

### 4.1 O guest é a verdade
Todo objeto mantido pelo emulador no host declara explicitamente um de dois papéis:
- **`HostRole::Cache`:** cópia acelerada de bytes cuja verdade está na RAM do guest. Pode ser
  retirado do cache e reconstruído sem perda de dados. A liberação física respeita §7.4.
- **`HostRole::Producer`:** contém dados escritos pela GPU (render target, storage image, storage
  buffer, query result) ainda não devolvidos à RAM do guest. **Possui obrigatoriamente um caminho
  de devolução (readback).** Descartar um `Producer` sem devolver bytes só é permitido atrás de
  uma política de mitigação declarada, com contador e alarme se a faixa for relida depois.

### 4.2 Um fato, um tipo/número (Os 10 fatos separados)
Nunca reutilizar uma "versão genérica" para fatos distintos. Todos são tipos distintos em
`viberden-types` — newtypes `#[repr(transparent)]` para épocas/sequências `u64` e structs/enums
dedicados para os compostos (`DepTicket`, `InvalidationEvent`, `VisibilityState`) —, impossíveis
de misturar acidentalmente em tempo de compilação:

| Fato | Tipo | O que mede / representa | Quem incrementa (dono único) |
| --- | --- | --- | --- |
| **1. Bytes** | `ContentEpoch(u64)` | Mutação de conteúdo em uma faixa de memória/recurso | Dono da memória/cache ao observar escrita |
| **2. Mapeamento** | `MappingEpoch(u64)` | Mudança de mapeamento `GpuVAddr → GuestPAddr` ou `GuestVAddr → GuestPAddr` | Dono do `AddressSpace` (GMMU/SMMU) |
| **3. View / Descritor** | `ViewGen(u64)` | Revisão de descritor TIC/TSC ou `VkImageView`/`VkSampler` | Dono do `TextureCache` / tabela de descritores |
| **4. Trabalho processado** | `WorkSeq(u64)` | Posição monotônica na ordem de comandos do guest (por canal/sessão) | Dono do Puller / linha do tempo GPU |
| **5. Dependência satisfeita** | `DepTicket { kind, id, value }` | Condição de syncpoint, semaphore ou barreira lógica | Dono de `SyncManager` |
| **6. Conclusão física** | `GpuFenceSeq(u64)` | Submissão Vulkan fisicamente concluída pela GPU do host | Dono do `VkScheduler` / fences |
| **7. Publicação** | `PublishSeq(u64)` | Versão de snapshot/publicação visível a outras threads | Produtor da publicação (`Release`), lida (`Acquire`) |
| **8. Vida na GPU** | `GpuLifetimeEpoch(u64)` | Época de retenção de objetos Vulkan para destruição segura após conclusão | Dono do `VkGarbageCollector` |
| **9. Descarte / Invalidação** | `InvalidationEvent { seq: InvalidationSeq, reason: InvalidationReason }` | Por que um recurso/cache foi invalidado ou descartado (`CpuWrite`, `Unmap`, `FormatMismatch`, `OverlapReplace`, `PolicyMitigation`, `SessionShutdown`) | Dono do cache ao invalidar |
| **10. Visibilidade Host/Device** | `VisibilityState` (enum) | Onde está a cópia mais nova (`GuestAuthoritative`, `DeviceDirty`, `ReadbackInFlight(GpuFenceSeq)`, `HostStaged`) | Dono do recurso/cache |

### 4.3 Generational Handles (`Handle<Domain>`)
Nenhuma referência que cruza thread ou sobrevive além do tick atual usa ponteiro cru ou `&mut`.

```rust
#[repr(C)]
pub struct Handle<D> {
    index: u32,
    generation: NonZeroU32,
    _domain: PhantomData<fn() -> D>,
}
```
- 8 bytes (`Copy`, `Eq`, `Hash`; `Option<Handle<D>>` também 8 pelo nicho do `NonZeroU32`), campos
  privados lidos por acessor, com domínio estático distinto por tipo: `BufferHandle`,
  `ImageHandle`, `ImageViewHandle`, `SamplerHandle`, `PipelineHandle`, `QueryHandle`,
  `ChannelHandle`, `AddressSpaceHandle`, `KernelObjectHandle`.
- Armazenados em arenas contíguas (`SlotMap<D, T>`) com vetor paralelo de `generation: NonZeroU32`.
- Lookup com geração vencida nunca gera UB nem ponteiro pendente: retorna `Err(HandleError::...)`
  (`StaleGeneration`, `Vacant` ou `OutOfBounds`) e contabiliza evento — **todo** lookup, inclusive o
  de leitura (`get(&self)`), conta por um contador interior; não existe variante de lookup que
  devolva erro sem contar.
- **Sem wrap silencioso:** slot cuja `generation` chega a `u32::MAX` é aposentado (contado), não
  reutilizado. Qualquer sequência truncada para caber num plano por página usa aritmética serial
  com janela declarada e teste de virada (evidência: `Vibeden 54b93bbc`, carimbo `u32` comparado
  sem aritmética serial; os fatos de §4.2 são `u64` e não truncam).

### 4.4 Decisão pura, preparação idempotente e validação por valor lido
- **Decidir é puro e devolve motivo:** funções como `decide_buffer_action(...) -> (BufferAction,
  DecisionReason)` vivem em `viberden-memory-model` / `viberden-gpu-core`, sem I/O e sem Vulkan.
- **Preparar/sincronizar é idempotente:** preparar bindings/barreiras duas vezes para o mesmo
  estado produz o mesmo resultado; emissão de efeitos colaterais (draw, dispatch, query, marcação
  de escrita) ocorre num passo terminal único que não se repete.
- **Resultado guardado vale pelo que leu:** toda entrada de cache/memo guarda o `ContentEpoch`,
  `MappingEpoch`, `ViewGen` ou hash do que efetivamente leu, nunca confiando cegamente numa
  notificação que pode não chegar.
- **A decisão viaja com a operação:** política e configuração são lidas **uma vez por operação**,
  de um snapshot imutável válido para ela (resolvido na criação da `Session`, admitindo publicação
  de nova versão para operações futuras apenas em pontos `Quiescent` ou em rebaixamento seguro para
  `exact`, §3 e §10.1); o resultado da decisão segue como campo do `GpuOp`/`RenderPacket`. Proibido
  reler setting entre decidir e executar e proibido `static`/`OnceLock`/`thread_local` guardando
  política ou env. Evidência: `Vibeden c181a5e6`,
  `0a4f8117`, `879a7129` (quem decidiu e quem executou leram a exatidão em momentos diferentes e
  discordaram), `4fb2e022` (valor cacheado antes de carregar o perfil do jogo).
- **Dirty por consumidor:** um bit *clear-on-read* tem exatamente um consumidor, que é quem o
  limpa. Se dois estágios precisam saber "mudou desde a última vez que olhei", cada um compara
  uma geração copiada por valor. O mapa registrador → conjunto de flags é gerado de
  `viberden-hw-spec` (um registrador pode levantar mais de uma). Evidência: `Vibeden afb8165d`
  (duas flags disputando a mesma palavra da tabela), `6542c702` e `8fa081dd` (flag presa/re-levantada
  na visão da segunda thread), `b8cd8bf5`.

---

## 5. Modelo de Threads (Escrito Antes do Código)

### 5.1 Fase 1 — Modo `exact` (Caminho de Referência Permanente)

O modo `exact` é o primeiro a ser construído e **nunca é apagado**: vira a linha de base de
corretude e o oráculo do modo `verify`.

```text
┌──────────────────────┐        comandos (MPSC)        ┌───────────────────────────┐
│ Control / UI Thread  │ ────────────────────────────► │ Session Coordinator       │
│ (CLI / winit / Qt)   │ ◄──────────────────────────── │ (ControlHandle / estado)  │
└──────────────────────┘     snapshots de métricas     └───────────────────────────┘
                                                                    │
┌──────────────────────┐        GPFIFO / ioctl / maps               │ lifecycle
│ Guest CPU Threads    │ ──────────────────────────────────┐        ▼
│ (N cores HOS: 4|6;   │        (canal SPSC/MPSC por valor)│  ┌──────────────────────┐
│  modo 1-core p/ test)│ ◄─────────────────────────────────┼─►│ Host Timing / VSync  │
└──────────┬───────────┘   wait nomeado (GpuFenceSeq /     │  │ Thread               │
           │               DepTicket / VSyncSeq)           │  └──────────────────────┘
           │ fastmem / read-trap / write-watch             │
           ▼                                               ▼
   [viberden-host-mem]                             ┌───────────────────────────────┐
   (RAM do guest +                                 │ GPU Reference Thread (`exact`)│
    PageLedger)                                    │  • Puller + Motores + Macros  │
                                                   │  • GMMU/SMMU + Coerência      │
                                                   │  • Buffer/Texture/Query Cache │
                                                   │  • Gravação + Submit Vulkan   │
                                                   │  • Present + TraceRecorder    │
                                                   └──────────────┬────────────────┘
                                                                  │ snapshot imutável
                                                                  ▼ (opcional, fora do quadro)
                                                   ┌───────────────────────────────┐
                                                   │ Shader Compile Pool           │
                                                   │ (só bytecode + chave + IR →   │
                                                   │  SPIR-V/VkPipeline; sem cache)│
                                                   └───────────────────────────────┘
```

**Núcleos virtuais:** a contagem é fato da plataforma do título — 4 no Switch 1, 6 para a aplicação
no Switch 2 (`Vibeden/src/core/hardware_properties.h:22`; `Longshot/host/hos_thread.c:227`) —,
nunca constante espalhada. **No máximo uma thread do guest roda por núcleo virtual em qualquer
instante:** o jogo guarda dado por núcleo sem trava contando com isso
(`Longshot/host/hos_thread.c:147-153`); um escalonador de host que rode duas threads "do mesmo
núcleo" ao mesmo tempo corrompe estado do jogo sem nenhum erro do emulador.

**Cada thread espera em um núcleo (`placement.rs`).** A regra é a do kernel real
(`KScheduler::UpdateHighestPriorityThreadsImpl`), e a fila de um núcleo só tem as threads que esperam nele:
- Um núcleo ocupado não olha as outras filas: thread mais urgente de outro núcleo não toma o lugar de quem
  roda nele. Só a rotação de 10 ms faz isso, e só sobre as prioridades 59 a 63.
- Um núcleo sem ninguém puxa a mais urgente das que esperam em outros e podem rodar nele. Se não há nenhuma,
  ele assume a thread que *está rodando* em outro núcleo, desde que lá haja mais alguém esperando. Essa outra
  pode estar presa àquele núcleo e segurar algo que o jogo inteiro espera.
- A thread que dorme ou perde a vez volta a esperar no núcleo em que estava. O núcleo ideal só conta na
  criação e quando a máscara nova exclui o atual.

Antes, qualquer núcleo permitido trocava de thread por prioridade e ninguém assumia a de outro. No *Dragon
Quest XI* a saída de som (núcleos 0 a 2) ficava no núcleo 0, ao qual estão presas as threads do vídeo de
abertura; uma delas segurava a trava do alocador com três núcleos parados, e o jogo fechava. O teste `tied` de
`cargo xtask stress` repete isso sem o jogo.

**O número do núcleo sobrevive à perda da vez.** Quando o escalonador dá o núcleo a outra thread, o núcleo do
host ainda roda a antiga por alguns microssegundos, e ela pode chamar `svcGetCurrentProcessorNumber` nesse
intervalo. A resposta é o último núcleo que ela teve (`KThread::core_number`), como se tivesse perguntado
antes de perder a vez. O jogo pergunta uma vez, guarda o número na TLS e escolhe por ele dados sem trava
(leitor de fonte, listas de comandos): responder `0` fazia duas threads de *Tears of the Kingdom* usarem os
dados do núcleo 0.

**Thread que pede para não perder o núcleo (`preemption.rs`).** O SDK pega as travas de espera ativa
com `disable_count` levantado na TLS. Se ela perde o núcleo para uma de prioridade maior que quer a
mesma trava, a segunda gira para sempre no núcleo de que a primeira precisa (medido na abertura do
Ocarina). Como no kernel real, a interrupção fixa a thread no núcleo e levanta `interrupt_flag`; ela
devolve o núcleo com `svcSynchronizePreemptionState`. Só interrupção fixa: quem sai por SVC própria
não fixa. O núcleo dela fica parado enquanto ela espera alguma coisa.

**Pausa que só volta com a thread parada.** `svcSetThreadActivity(Paused)` e `svcGetThreadContext3` só
devolvem o controle depois que o alvo se soltou do núcleo fixado e saiu do núcleo do host em que
rodava. O coletor de lixo do guest lê a pilha e os registradores de quem parou: voltar antes entregava
valores velhos, e parar o dono de uma trava de espera ativa travava quem a quer. A cópia dos
registradores é uma escrita pendente de quem pediu (`PendingSvcWriteback::ThreadContext`), feita quando
ele volta a rodar. Se alguém retomou o alvo nesse meio-tempo, a resposta é `InvalidState`, sem copiar.

**Código novo não faz o jogo esperar (`cpu_cold_code=interpret`).** No console, código que nunca rodou custa o
mesmo que qualquer outro. Aqui a thread do jogo parava para traduzir, dezenas de microssegundos ou mais, e outra
chegava antes onde no console sempre chega depois. O *Clubhouse Games* avisa que um arquivo acabou e ainda precisa
de umas 50 instruções para soltá-lo; a thread avisada o destruía no meio. Agora:
- **Um bloco roda interpretado até se repetir.** O núcleo sai do código gerado num bloco sem tradução que rodou
  menos de 8 vezes, o `InterpA64` roda bloco a bloco (`run_blocks`) e devolve o núcleo no primeiro bloco já
  traduzido ou na nona vez, quando o próprio núcleo o traduz. O que o interpretador não faz (`ISB`, `IC IVAU`,
  `XPACLRI`, instrução que ele não conhece) é traduzido na hora.
- **Cada núcleo traduz para si, sem trava.** Um cache comum aos núcleos tem um tradutor por vez, e esperar por ele é
  o mesmo defeito. Seguir interpretando enquanto ele está ocupado também não serviu: *Dragon Quest XI* com 40% do
  processador ocupado caiu em 5 de 20 rodadas. Com um cache por núcleo, em 0 de 19.
- **A contagem é dos bytes.** Uma tabela por núcleo, indexada pelo endereço; mudar o código zera a contagem dele. Dois
  endereços a `16 MiB` um do outro dividem a mesma contagem, o que só adianta ou atrasa uma tradução.
- **Os registradores têm um dono por vez**, e a reserva de `LDXR` é do núcleo, não do motor: a carga num motor e a
  escrita no outro formam um par. Com exclusivos embutidos no código gerado, endereço e valor ficam no monitor
  global; sem eles, na ponte. `CLREX` e a volta do kernel acabam com ela nos dois. `CAS`, `CASP` e as operações
  LSE também passam por ela (`ExclusiveMemory`): carregam e gravam como um par, e acabam com a reserva dos outros
  núcleos no endereço. A gravação é feita com o monitor travado (`BlockOwner::store_exclusive`), como no código
  gerado. O monitor tem 64 travas, escolhidas pelo endereço (`ExclusiveMonitor::LockOf`): só esperam um pelo outro os
  exclusivos no mesmo endereço. Uma troca de ida e volta (*ABA*) por escritas comuns passa nos dois motores.
- **Uma leitura ou escrita alinhada de até 8 bytes é uma só** também no interpretador (`device_memory.rs`), e as
  barreiras de `LDAR`/`STLR` são as do código gerado.

- **O que as partidas anteriores traduziram vem pronto.** Uma cena nova traz dezenas de milhares de blocos de uma vez, e
  o *Ocarina* passava os primeiros ~12 s do mundo abaixo de 10 FPS traduzindo; com a lista são ~5 s. Ao fechar, o emulador grava os endereços do que cada núcleo
  traduziu (`code-<title id>.list`, ao lado do cache de shaders; só endereços, nenhum código do jogo). Na partida
  seguinte, o núcleo sem thread traduz a lista em fatias de `100 µs` (`known_code.rs`) e volta a procurar trabalho
  entre uma e outra; o código que ainda não foi carregado fica de fora e segue o caminho normal. A lista vale para os
  mesmos módulos nos mesmos endereços (`code_version`): uma atualização do jogo começa outra. Traduzir antes não muda
  o que roda, só quando: um `IC IVAU` nesse meio-tempo fica pendente no núcleo e é aplicado antes de ele entrar no
  jogo. `[Stop] code_ahead:` diz quantos blocos eram conhecidos, quantos foram adiantados e quantos são novos.

Só vale com vários núcleos, biblioteca rápida e jogo de 64 bits; fora disso o log diz por que o código é traduzido
direto. `[Stop] cold_code:` conta paradas, blocos interpretados, traduções e a mais longa. O interpretador não guarda
os avisos cumulativos do `FPSR` de contas comuns (inexato e outros). O teste `farewell` de `cargo xtask stress` repete a cena do
*Clubhouse* sem o jogo e falha com `cpu_cold_code=translate`.

### 5.2 Matriz de propriedade: quem escreve o quê e como cada dado cruza

| Dado / Estado | Único escritor (dono) | Quem lê | Como cruza threads |
| --- | --- | --- | --- |
| `SessionLifecycle` (estado) | Control Thread | Todas as threads | Atômico `Acquire`/`Release` (transições monotônicas) |
| Registradores CPU + contexto AArch64 | Própria Guest CPU Thread | Control Thread (somente pausada/snapshot) | Pause barrier + cópia de `CpuContext` por valor |
| Objetos de Kernel HOS / Scheduler / Timers | Kernel (sob trava dedicada da tabela de objetos, sem tocar GPU) | Guest CPU Threads, Host Timing | `KernelObjectHandle` / `TimerOwnerHandle` (generational — descarta com contador evento de dono expirado; `xFritchx 34058ce`) |
| RAM física do guest (`GuestMemory`) | Guest CPU Threads, HLE Services, GPU Reference (readback) | Guest CPU + GPU Reference | Memória compartilhada sob **contrato de coerência** (write-watch + read-trap/wait por `GpuFenceSeq`) |
| Páginas do host por trás da RAM do guest | `viberden-prepare` (`host-mem/prepare.rs`), política `guest_memory` | — | Recebe `(va, len)` de cada mapeamento de 2 MiB ou mais por canal com teto (o que não cabe fica para o primeiro toque) e só **lê** um byte por página, sem mudar conteúdo nem estado de coerência; faixa já desmapeada é contada em `left`. Para quando a memória livre cai a um quarto do total. Kernel anterior ao 5.14 (sem `MADV_POPULATE_READ`) lê por `process_vm_readv` |
| `CpuWriteLog` (escritas em páginas observadas) | **`WriterId::CpuCore(n)` e `WriterId::HleService(n)` isolados** (1 fila SPSC por escritor — preserva W1; `Vibeden 7d9a21e3`) | GPU Reference Thread (drena na ordem antes de consumir) | Canal SPSC por escritor (`#[repr(align(64))]`) de faixas `(GuestPAddr, len, ContentEpoch)` |
| `GpuProducerPages` (faixas com dados GPU não devolvidos) | GPU Reference Thread | Guest CPU Thread (via proteção de página / pré-filtro atômico) | Publicação por página (`Release`/`Acquire`) + wait nomeado em `GpuFenceSeq` |
| Submissões GPFIFO / ioctls `nvdrv` / maps | Guest CPU Threads (via `nvdrv`, validando índices/contagens/syncpoints na entrada; `xLichx 0288882`, `e22a512`) | GPU Reference Thread | Canal MPSC de comandos por valor (`GpuCommandPacket`) com `WorkSeq` |
| `AddressSpace` (GMMU/SMMU), Engines, Macros, Caches GPU, `VkCommandBuffer` | No modo `exact`: GPU Reference Thread. No pipeline 3 estágios (`GPUFront ∥ GPUBack ∥ VulkanWorker`): **`GPUFront`** é dono exclusivo de `Puller`, registradores/Data RAM de `Maxwell3dEngine`, `TuringMmeSharedContext`, `PendingCbufWrite`, `parked` e `CachedDrawState` (sem nunca escrever RAM do guest nem aterrissar superfícies, apenas visão de leitura por `WriterId` próprio); **`GPUBack`** é dono exclusivo de `MaxwellComputeEngine`, `NativeQmdScheduler`, `Fermi2dEngine`, caches, índices de sujos, coerência, escritas em RAM do guest e publicação de syncpoints; **`VulkanWorker`** é dono exclusivo do dispositivo e dos `VkCommandBuffer` | Front → Back por `BackOp` em lotes reciclados (`DrawBase` + delta, `InlineCbufBatch`, snapshots `Arc<TuringMmeProgramSnapshot>`, `SyncBarrier`); Back → Front apenas devolução de buffers/estados livres e posição consumida (`back_consumed_seq`); demais threads recebem apenas publicações (`PublishSeq`, `GpuFenceSeq`, `PublishedSyncpoints`) |
| Tarefas de compilação de shader | GPU Reference Thread envia; Shader Pool produz | GPU Reference Thread consome | Mensagem por valor: `(ShaderKey, Bytes, TranslateConfig) → CompiledSpirv/Pipeline` |
| Fila de Present (`PresentQueue`) | GPU Reference Thread produz; Compositor/Swapchain consome (fora da trava de syncpoint; `Vibeden f43c9dce`) | Guest (`vi`/`vi2`) recebe liberação | Token de backpressure (`PresentSlotId`, `GpuFenceSeq`): slot só volta ao guest após leitura concluir |
| Pós-processamento de stream (`FrameStreamPresentPipeline`) | Thread dedicada `"viberden-present-pass"` (dona exclusiva de `VkHeadlessContext` + `PresentPassExecutor`) | `viberden-cli` (`LiveInputHub` / `--frame-tcp`) | `SyncSender<PresentFrameReq>` síncrono por valor + `Drop` determinístico com `exec.destroy(&ctx)` + `ctx.finish()` + `join` |
| Métricas e estado para UI/CLI | Cada thread atualiza seus contadores locais/atômicos | Control / UI Thread | Snapshot imutável `TelemetrySnapshot` (`PublishSeq`) lido em baixa frequência |

### 5.3 Regras de espera e evolução pós-trace
- **Espera sempre nomeada no caminho do quadro:** toda espera especifica a condição exata
  (`wait_work(WorkSeq)`, `wait_fence(GpuFenceSeq)`, `wait_dep(DepTicket)`,
  `wait_present_slot(PresentSlotId)`). Proibido `drain_all` (`vkQueueWaitIdle`/`vkDeviceWaitIdle`)
  durante o quadro: em timeout ou erro, reter os recursos e propagar a falha sem fallback silencioso
  para fila ociosa. Em resize, aposentar a swapchain antiga e seus semáforos até prova de conclusão
  da apresentação (`VK_EXT_swapchain_maintenance1` present fence quando disponível, ou re-acquire
  concluído da primeira imagem apresentada na sucessora na mesma fila sob retenção limitada).
- **Dreno global (`drain_all`):** permitido **somente** em `Shutdown`, `Reset`, recuperação de
  `VK_ERROR_DEVICE_LOST` e fronteira de início de captura de trace (`TraceSnapshot`), sempre com
  motivo (`GlobalDrainReason`) e contador explícitos.
- A captura de sessão (§9.2) usa esperas nomeadas. Não aguarda canais suspensos
  em dependências futuras nem amplia as permissões de dreno global.
- **Prioridade no host (`SessionPriorityGuard`):** durante a sessão o processo roda um nível acima do
  normal. O guest passa trabalho de um núcleo a outro o tempo todo, e em prioridade normal cada
  passagem espera a vez dos programas que ocupam o PC. Prioridade escolhida pelo usuário é mantida;
  a efetiva sai no log (`[Host] process_priority=`). Medido no Ocarina com 16 núcleos ocupados, até o
  primeiro quadro: `78` a mais de `110 s` antes, `~20 s` depois; `9 s` com o PC livre nos dois casos.
- **Como o modelo evolui depois de traces reais (sem quebrar donos):**
  - Se traces reais provarem teto de CPU na GPU Reference Thread, o estágio `Puller/Motores` pode
    ser destacado para uma thread `GpuFront` enviando pacotes `BackOp` por valor (via `BackOpSink`
    genérico — execução síncrona direta em `exact`, lote reciclado em fila limitada no modo
    assíncrono) para `GpuBack` (dona exclusiva dos caches, coerência e escritas em RAM do guest),
    mantendo o modo `exact` (1 thread) intacto atrás de política (`gpu_threading=exact|split|verify`).
    O acesso da CPU a uma página da GPU (`wait_and_land`) não drena a fila: tudo que o guest pode ter
    visto como concluído (syncpoint, semáforo) o `Back` já executou, e por isso já está nos índices. Só
    os acessos de serviço que devolvem imagens (`flush_dirty_surfaces`, `flush_overlapping_guest_range`)
    ainda drenam, e a isenção deles nos estágios GPU usa flag `thread_local!`. `--record-trace` força `gpu_threading=exact` e registra o motivo no log.
  - **Comandos e acessos aos resultados se revezam (`SubmitGate`, `viberden-cli/src/submit_gate.rs`).**
    Enquanto os comandos de uma submissão ou de um lote do `Back` rodam, os bytes trocam de dono em
    etapas: a página já nomeia uma imagem que a thread das imagens ainda não conhece, ou uma imagem que
    já era a dona ganha mais um draw. Um acesso da CPU no meio disso não acharia quem lhe desse os bytes,
    ou levaria os de antes do draw e deixaria a página aberta para sempre. Por isso ele espera os comandos
    que estão rodando, e os seguintes esperam os acessos que já pediram a vez. Acessos correm lado a lado,
    e o da própria thread dos comandos passa. Um acesso cuja página volta a ser da GPU logo depois de
    pousar segura a vez até acabar (`keep_producers_away`), senão uma GPU ocupada o faria repetir até o
    limite; conta em `kept_away`. O acesso da CPU espera a GPU **antes** de pedir a vez
    (`wait_for_dirty_ssbos`): nada sai do índice, a thread das imagens traz os bytes pelo pouso adiantado e,
    com a vez, sobra só o que foi escrito de novo. Vale também em `exact`, que não tem dreno. O resumo mostra as
    esperas em `mem_diag` (`command_waits`, `command_waited_ms`).
  - **Leituras do `GpuFront` por posição:** antes de qualquer leitura que possa depender do stream
    anterior, o `Front` despeja `PendingCbufWrite` como `InlineCbufBatch` e publica o lote parcial,
    espera o `Back` consumir até a posição necessária (última entrada GPFIFO com bit `sync` para
    pushbuffer; `published_seq` para `ConditionalRender`, MME64 DMA `op 7`, `SemaphoreAction::Acquire`
    e shim de syncpoint, que lê `global + local` publicado pelo `Back`), consulta
    `DirtySurfaceIndex`/`DirtySsboIndex` e, havendo interseção, envia `GpuVisibleForRange` para o
    `Back` aterrissar as faixas; revalida `invalidation_epoch` após a leitura. Uploads de programa
    MME64 emitidos *de dentro* de uma macro compute retornam erro explícito contado no modo
    enfileirado (inalterados em `exact`).
  - **Semáforo se responde pela fila (`queued_releases.rs`).** O `Front` guarda o último valor que os
    comandos enfileirados, de todos os canais, escrevem em cada palavra, também o do fim de um dispatch
    (QMD). Um acquire que esse valor satisfaz segue sem esperar; sem escrita na fila, vale a palavra na
    memória, se já satisfaz. Sem valor que sirva, o canal estaciona na hora e a escrita que o satisfaz o
    acorda; só uma escrita de valor desconhecido faz esperar o `Back`. O que shaders, clears e blits
    escrevem não entra na lista: nenhum acquire do stream tem ordem com eles.
  - **Desenho condicional se decide no `Back` (`render_condition.rs`).** Um `ConditionalRender` compara
    relatórios que a GPU ainda deve, e o `Front` esperaria por eles em cada um (~1100 por quadro no
    Ocarina). Ele emite `BackOp::RenderCondition` (endereço e teste) e marca `conditional` os draws e
    clears seguintes; o `Back` lê os relatórios na ordem do stream e pula o que a condição reprova, com
    o mesmo resultado de `exact`. O que o `Front` tem no registrador e na shadow RAM enquanto isso é só
    um substituto (`StandIns`), e o valor real é pedido (`settle_render_mode`) quando alguém o lê: uma
    macro que lê o modo recomeça com ele (`TuringMmeError::ValueNotKnown`), uma escrita repetida da
    shadow RAM o pede antes, e outra condição só é enviada depois que a shadow deixa de representar a
    anterior. Ler outro registrador não espera. Custo no resumo: `rc=N/ms` (condições e tempo) e `cull=N`.
  - **Quadro que espera um fence só desiste com a GPU parada (`SyncpointWaitLimit::Idle`).** O prazo conta
    o tempo em que nenhuma thread executa comando de GPU (`gpu_at_work`), e não o que está em voo: o
    próprio quadro que espera está em voo, e um canal estacionado é revisitado a cada chamada do guest.
    Ao fechar a sessão (`SyncpointNotify::close`) o prazo cai para 100 ms, então trabalho estacionado
    não segura o encerramento.
  - **Acquire cumprido continua cumprido (`AcquireWaiters`).** O canal estacionado só relê o
    semáforo de tempos em tempos; um contador que vai de `N` a `N+1` entre duas leituras passaria
    pelo alvo de um `AcquireEqual` sem ser visto, e o canal pararia para sempre (medido no Ocarina
    ao carregar o save; `Vibeden 6db94afb`). O `Front` registra a espera (espaço de endereços,
    endereço, valor, comparação) **antes** de ler o semáforo, senão um valor que chega e some entre a
    leitura e o registro se perde. Todo release que o `Back` escreve (puller, relatório 3D, DMA, QMD)
    marca as esperas que cumpre, inclusive o relatório de contador que o emulador não implementa, e a
    marca só sai quando o canal retoma, fecha ou passa a esperar outra coisa. Escrita da CPU do guest
    não marca: quem a vê é a releitura. Vale igual em `exact` e no replay, que lista o canal que nunca
    retomou. O contador `acql` diz quantos canais passaram por um valor já trocado; na parada, o log
    nomeia cada espera em `[Guest][gpu_wait]`.
  - Se gravação Vulkan virar teto medido, uma `GpuRender` thread consome pacotes imutáveis de
    `Handle<Domain>` + parâmetros copiados emitidos por `GpuBack` — **nunca ponteiros para caches**.
- **Trabalho de quadro em 1..N executores.** Em `exact`, executar na chamadora, sem fila.
  Medir o custo serial em trace real antes de experimentar lotes independentes (§8.5).
  Reservar capacidade para o quadro, separada da pré-compilação em `idle` (§8.6.1).
  Só o Back altera caches e `PageLedger`, atribui handles e decide LRU e evicção.
  Publicar efeitos na ordem do guest (§7.3), mesmo se os lotes terminarem fora de ordem.
  Entregar saídas exclusivas e entradas copiadas ou protegidas contra escrita até o fim
  da leitura. Revalidar depois não torna seguro ler RAM mutável. O Recorder segue §8.1.
  Na gravação paralela, resolver objetos Vulkan antes de distribuir ou consultar tabela
  estável e imutável durante a leitura. Reter recursos até a última fence (§7.4.2).
  Cada executor usa arenas e pools Vulkan de comandos e descritores exclusivos, sob demanda
  e com orçamento conjunto (§15). Testar primeiro command buffers primários entre passes.
  Um dono por fila submete em ordem, preservando barreiras. Só avaliar secundários com
  estado inicial explícito e cortes válidos para renderização, queries e sincronização.
  Na captura, aguardar os lotes do corte por condição nomeada (§9.2). Em `StoppingGpu`,
  encerrar os executores antes de liberar pools em `DrainingBackend`. Comparar o mesmo
  `.vrtrace` com 1 e 2..N executores sob Validation Layers e `SYNCHRONIZATION_VALIDATION`.
  Injetar atrasos com semente registrada, forçar conclusões invertidas e conferir ordem
  dos efeitos, bytes e pixels (§13.1).
- **O custo do split não é a fila, é cada consumidor que precisa de resultado visível ao guest na
  ordem.** No `Vibeden` isso virou ~10 políticas em 2 dias (`posted_blit`, `posted_buffer_ops`,
  `posted_fence`, `wfi_guest_sync`, `list_cut_*`, `coalesced_signal_wait`, `compute_sides`,
  `payload_query_on_engine`; `7f0e3791`, `6d9373ba`, `09289167`). Por isso o contrato de `GpuOp`
  em §8.1 declara desde já as escritas em memória do guest e os operandos tardios.
- **Regras de ordem já escritas para quando houver split** (valem para qualquer par de threads):
  1. transição de estado, publicação e wake acontecem **na mesma função** (evidência:
     `Vibeden 796cad03`, `48d5d1bb`, estado marcado sem passar por quem publica e acorda);
  2. par *store → load* entre duas threads usa `SeqCst` ou uma única palavra atômica —
     `Release`/`Acquire` só serve para publicação de mão única (evidência: `1d0715d3`, `595b7b19`);
  3. todo agregado de pendências é consultado com teto `up_to: WorkSeq` (evidência: `98273caa`,
     fence contando lotes de pacotes posteriores);
  4. nenhuma espera acontece segurando guarda de outro subsistema (evidência: `f43c9dce`);
  5. wake só para waiter contado (evidência: `94a99458`, `WakeByAddressAll` por pacote sem ninguém
     esperando);
  6. threads da sessão nascem num único ponto, com nome e posicionamento (evidência: `e484d4d4`,
     HostTiming a 98% no mesmo núcleo físico do front por ter nascido antes do default).
- **O caminho quente do kernel entra no orçamento do quadro.** O jogo limitado pela própria thread
  principal (FE, §8.5) paga SVC e wake a cada quadro: 33 mil SVCs/s medidos, `Kernel::Svc` em 25,5%
  do núcleo 0 e ~11 µs por wake de worker (as duas últimas são medidas do `Vibeden`,
  não refeitas aqui). Fixado agora, por ser barato: (a) histograma por SVC e por comando IPC — contagem e tempo, incluindo a saída e a volta
  ao JIT — no nível `Frame` da telemetria; (b) a trava do kernel é detalhe interno de
  `viberden-hos`: handler de SVC recebe o estado travado por parâmetro e nunca toma trava por conta
  própria, de modo que estreitar a trava depois não reescreve handlers. **Aberto até medir aqui:**
  trava por balde de endereço na família de espera/sinal (`WaitForAddress`, `SignalToAddress`,
  `ArbitrateLock`/`Unlock`, `WaitProcessWideKeyAtomic`, `SignalProcessWideKey`) e espera ativa
  limitada antes de dormir. O caminho de referência é a trava única.

### 5.4 Divisão do `Back` em `Dados` e `Imagens` (implementada, atrás de `gpu_data_image`)

Motivo: o `Back` estava no caminho crítico quase 1 para 1 (`+9,4 ms` de CPU nele deram `+9,6 ms` no
quadro da Praça do FE). Medidas e plano em `docs/tasks/switch2-60fps.md`. A chave é experimental: até a
promoção, o padrão é a matriz de §5.2 com um `Back` só.

```text
Front ──BackOp──► Dados ──ImageOp──► Imagens ──WorkerMsg──► VulkanWorker
                  cbufs, SSBO,       TIC/TSC, texturas,     (sem mudança)
                  geometria, QMD,    alvos, clear, blit 2D,
                  tradução inicial   montagem e publicação
```

**O corte é pela posse dos caches, não por "ler" contra "montar".** Uma thread que só monta pacotes
a partir de dados prontos tiraria poucos ms do `Back`: a maior parte do custo valida bytes do guest.
Dividir por draw também não serve: são `~9 µs` por draw sobre caches compartilhados.

| Fato | Dono | Como o outro estágio usa |
| --- | --- | --- |
| `CbufReadCache`, `SsboContentCache`, `GeomBufferCache`, `ShaderBytecodeCache`, tradução inicial, `MaxwellComputeEngine`, `NativeQmdScheduler` | `Dados` | Resultado por valor ou `Arc` imutável dentro do `ImageOp` |
| `TextureDecodeCache`, heap bindless, `StageTexBankMemo`, snapshots de superfícies residentes, `Fermi2dEngine`, retradução por tipo de textura, envio ao `VulkanWorker` | `Imagens` | `Dados` não lê; consulta só as publicações abaixo |
| `Posição de comando (op_seq)` | `Dados`, monotônica em todo `BackOp` | Régua única de *overlays*, diário de desfazimento, `ImageWritesInFlight`, `images_seq` (último `op_seq` consumido por `Imagens`) e `P` (`op_seq` do comando atual em `Imagens`) |
| `WorkSeq` de escrita da GPU | `Dados`, só em escritas da GPU | Continua exclusivamente como identificador do produtor em `HostMemory`/`DirtySsboIndex`/`DirtySurfaceIndex`. Cada registro em `DirtySsboIndex` guarda também `(first_op_seq, last_op_seq)` das escritas da GPU que o alimentam, ligando as duas réguas |
| `DirtySsboIndex` e tabela somente-leitura de `WrittenBuffers` | `Dados` insere (SSBOs e páginas de relatório de query); pousos (`Imagens`, CPU e pouso antecipado no `VulkanWorker`) retiram | Registro com `(first_op_seq, last_op_seq)`, `WorkSeq` da GPU e metadados somente-leitura para `WrittenBuffers` (`va_base`, `entry_len`, `content_id`, `gmmu_gen`, `host_epoch`, `dirty_spans` com `first_written_op`, stamps das páginas limpas enviadas em `< P` e `left_out`); cada *overlay* (`pending_overlays` e `in_flight_overlays`) leva `start_op` e só sai do registro quando o `VulkanWorker` confirma que aplicou o `Patch` |
| `DirtySurfaceIndex` | `Imagens` marca; o pouso retira | `Dados` consulta depois de verificar `ImageWritesInFlight` |
| `ImageWritesInFlight` (faixas físicas de alvos, clears, blits, imagens de compute, `DmaCopy`/`DmaClear` e relatórios síncronos já enviados) | `Dados` | Privado de `Dados`, indexado por `op_seq`; item sai quando `images_seq` passa do `op_seq` do escritor |
| Relatório de query (`ZPassReports`) | `Dados` (decisão e registro) e `Imagens` (envio) | `Dados` decide se adia (depende de `DirtySurfaceIndex` via regra 2): se adia, cria o `WorkSeq`, insere no `DirtySsboIndex` com `op_seq` e marca a página em `HostMemory`, e `Imagens` só envia `ZPassMsg::Report` ao `VulkanWorker`; se síncrono, `Dados` registra a faixa em `ImageWritesInFlight` (como `DmaCopy`) e `Imagens` escreve na RAM na ordem |
| Syncpoint, semáforo e fim de submit | `Imagens` | Só publica depois que os **dois** estágios consumiram tudo o que vem antes |

**Regras:**
1. **Espera só para jusante.** `Front` espera `Dados` ou `Imagens`; `Dados` espera `Imagens`;
   `Imagens` espera o `VulkanWorker`. Nunca o contrário, senão há ciclo. Toda espera nomeia a posição
   (`data_seq` ou `images_seq`, ambos em `op_seq`) e publica antes o lote parcial, como já faz
   `QueuedBackOpSink`. Isso vale também para quem espera **por dentro de uma escrita**: o pouso pedido
   pela thread de `Dados` no meio de um lote (`attach_land_handle`) envia o que ela ainda segura
   (`send_unsent_image_ops`), ou os dois estágios dormem para sempre, um pela operação e o outro pelo lote.
2. **`Dados` lê ou escreve (`InlineCbufBatch`, `I2mUpload`) memória que uma imagem em voo escreve:**
   se a faixa cruza `ImageWritesInFlight`, espera `images_seq` chegar ao `op_seq` do escritor e só
   então consulta `DirtySurfaceIndex` e pousa antes de ler ou escrever (evitando que o pouso de uma
   imagem ainda em voo sobrescreva uma escrita já aplicada em RAM por `Dados`). **Acerto de cache
   em `Dados` também é leitura:** quando uma faixa física entra como **nova** em
   `ImageWritesInFlight`, `Dados` invalida os acertos de cache daquelas páginas em `CbufReadCache`,
   `SsboContentCache`, `GeomBufferCache` e `ShaderBytecodeCache` (só quando a faixa é nova na
   tabela, evitando invalidar a cada draw repetido no mesmo alvo), impedindo que um acerto devolva
   bytes velhos antes de `Imagens` marcar a página como produtora. **Exceção exata:** a condição de desenho
   (`BackOp::RenderCondition`) não espera por uma liberação de 16 bytes em voo, porque quem a emitiu já
   sabe o valor (`note_known`). O valor só serve se essa liberação for a última escrita da faixa, entre
   imagens e shaders (`VkMaxwell3dLandHandle::known_value`).
   **Condição sobre relatório que a GPU ainda deve:** `Dados` não lê nada, porque a RAM de agora pode ser mais
   velha que a condição. `Imagens`, na posição dela, separa valor por valor (`report_slots_waiting`): o que já
   está na RAM é lido ali, e o que um relatório ainda vai escrever fica para o `VulkanWorker`. O relatório pode
   pousar antes de o `VulkanWorker` chegar à condição; por isso ele guarda o que pousou por último em cada
   página (`LandedReports`) e decide com isso, nunca com bytes lidos antes (o draw sumia por um quadro e o céu
   aparecia no lugar). No resumo, `gpu_cond_diag`: `landed` conta esses casos, e `lost`, que deve ser `0`, as
   condições que desenharam porque ninguém sabia o valor.
3. **`Dados` está adiantado, então uma escrita dele não pode mudar o que `Imagens` ainda vai ler.**
   - **Dono e estrutura do diário de desfazimento:** um único `UndoJournal` limitado
     (`Arc<Mutex<UndoJournal>>`) é compartilhado entre `Dados`, `Imagens`, falhas de página da CPU e
     pousos antecipados do `VulkanWorker` (`land_ready_early_copies_batched`), com a trava segurada
     apenas para anexar, ler, corrigir bytes anteriores e podar. Como pousos nunca criam entradas
     novas (apenas atualizam entradas já existentes), "diário cheio é espera nomeada com contador,
     nunca descarte" vale **apenas** para `Dados` e **nenhum pouso pode travar em diário cheio**.
     Dimensionar o teto contando os ~7,5 mil *overlays* por quadro (acompanhar esperas por diário
     cheio).
   - Escrita pequena em RAM (`InlineCbufBatch`, `I2mUpload`, inclusive *overlays* em SSBO sujo):
     `commit_write_segments` (`host_memory.rs`) grava sempre na RAM na hora (§7.2 regra 2). Por
     isso, **toda** escrita pequena em `op_seq = S` (inclusive *overlay*) grava `(faixa, bytes
     anteriores, S)` no `UndoJournal` **antes** de escrever na RAM. `Imagens`, no comando `P`, lê a
     RAM e **em seguida** o diário, repondo os bytes de toda escrita com `op_seq > P`. Só o caminho
     de falha de cache consulta o diário; a entrada sai quando `images_seq` passa de `S`.
   - **Leitura corrigida pelo diário não entra em cache com vigia válida:** se o diário repôs ao
     menos um byte numa leitura em `P`, o resultado vale apenas para o comando `P` e **não** pode ser
     armazenado em `TextureDecodeCache`, `DescriptorPoolCache`, `StageTexBankMemo` ou
     `CachedBindlessHeapState` com vigia de página/região armada (vale também para TIC e TSC) — uma
     vigia armada depois da escrita adiantada veria época limpa no comando seguinte e devolveria
     bytes antigos para sempre.
   - ***Overlay* em SSBO sujo (`pending_overlays` + `in_flight_overlays`) e pouso em `P`:** além da
     entrada no `UndoJournal` acima, o run de *overlay* (com `start_op = S`) entra em
     `DirtySsboRecord::pending_overlays`. Quando um draw ou compute o leva via `take_overlays_for`,
     ele **não é apagado**: passa para `in_flight_overlays` (com sequência monotônica de `Patch`) e
     só sai do registro quando o `VulkanWorker` confirma que gravou o `ResidentSsboUpdate::Patch` no
     command buffer (`upload_resident_ssbos` + `ack_overlay_patches_delivered`). Enquanto houver run
     em `pending_overlays` ou `in_flight_overlays`, `begin_early_land_batch` no `VulkanWorker`
     recusa o pouso antecipado (contado em `early_land_blocked_in_flight_overlay`) e pousos
     síncronos consideram ambos. Num pouso na posição `P` (por `Imagens`, falha de página da CPU,
     `Dados` ou pouso antecipado no `VulkanWorker`), para cada byte devolvido pela GPU:
     1. coberto por run de *overlay* com `start_op <= P` **cujo `Patch` ainda não havia sido
        aplicado no buffer quando o `VulkanWorker` fez a leitura** (`patch_seq >
        applied_overlay_patch_seq` ou ainda em `pending_overlays`): **descarta** — a RAM já contém o
        valor mais novo gravado pela CPU. Se o `Patch` já estava aplicado no buffer antes da leitura
        (`patch_seq <= applied_overlay_patch_seq`), o byte devolvido pela GPU já incorpora o
        *overlay* e qualquer escrita posterior da GPU sobre ele, seguindo então a regra normal (vai
        para a RAM ou, se coberto por *overlay* mais novo `start_op > P`, corrige a entrada
        correspondente no `UndoJournal`);
     2. coberto apenas por runs de *overlay* com `start_op > P`: grava nos `"bytes anteriores"` da
        **primeira** entrada do `UndoJournal` para aquele byte com `op_seq > P` (e **não** na RAM,
        que já tem o valor de `> P`) — assim `Imagens` em `P` vê o byte da GPU pelo diário sem
        apagar a escrita adiantada da RAM;
     3. sem run de *overlay*: grava normalmente na RAM.
     Acompanhar `overlay_fallbacks` (teto 16.384; base ~32 por rodada) e
     `early_land_blocked_in_flight_overlay`.
   - Escrita grande ou guiada por imagem (`DmaCopy`, `DmaClear`, blit no caminho da CPU, relatório de
     query síncrono): quem executa é `Imagens`, na ordem. `Dados` guarda a faixa como pendente em
     `ImageWritesInFlight` e espera se for lê-la ou escrevê-la.
4. **`Imagens` lê memória que um compute escreve:** produtor cuja `first_op_seq` é posterior a `P` é
   ignorado, porque a RAM ainda tem os bytes corretos. Esperar por ele travaria. Se `first_op_seq < P`,
   pousa pelo `VulkanWorker` na posição `P`; quando `last_op_seq > P`, grava os bytes mas mantém a
   página como produtor.
   - **Textura 1D-buffer sobre SSBO sujo (`WrittenBuffers`, somente leitura):** antes de pousar uma
     textura 1D-buffer em `P`, `Imagens` consulta a visão somente-leitura de `DirtySsboIndex` (sem
     tocar `&mut SsboContentCache`, sem drenar *overlays* e sem gerar `pending_updates`). Só vincula
     `TexelWindow { content_id, offset, len }` se: (a) `first_op_seq < P`, a faixa cabe em
     `[va_base, va_base + entry_len)` e `offset % texel_align == 0`; (b) `gmmu_gen` e `host_epoch`
     batem com o snapshot de `P` (regra 6); (c) nenhum run de *overlay* não confirmado
     (`pending_overlays` ou `in_flight_overlays`) intercepta `[offset, offset + len)`; e (d) cada byte de
     `[offset, offset + len)` está coberto por `dirty_spans` gravados em `first_written_op < P`,
     **ou** está em páginas limpas sem `left_out`, sem interseção em `DirtySurfaceIndex` e cujos
     stamps enviados antes de `P` ainda batem com a RAM. Fora disso retorna `None` e cai no pouso
     normal da regra 4 (ou RAM + diário da regra 3).
5. **Pouso pedido por falha de página da CPU, ou por `Dados` (como leituras `ssbo_ptr` de compute):**
   a ordem obrigatória para evitar deadlock com `Imagens` (preservando o invariante de
   `lands_in_flight.rs` de nunca segurar um pouso enquanto espera) é: (1) ler `last_op_seq` do
   registro, (2) esperar `images_seq >= last_op_seq` **sem segurar trava nem `InFlightLand`**, e
   (3) só então chamar `take_*` e falar com o `VulkanWorker`. Se `last_op_seq` cresceu durante a
   espera porque `Dados` seguiu em frente, **não** persiga o novo valor (evita inanição da CPU):
   pouse na posição já alcançada (`images_seq`) e mantenha a página como produtora, como na regra 4.
   **Ordem das perguntas de quem vai ler a RAM:** primeiro os registros (`DirtyRecords`), depois os pousos em
   andamento (`LandsInFlight`), e só então os bytes. Um pouso entra na lista antes de o registro sair do
   índice, então nessa ordem um dos dois sempre responde. Na ordem contrária, o pouso que começa entre as duas
   perguntas passa por "nada pendente" e a leitura pega bytes velhos.
   **Mesma regra do diário para qualquer pouso:** os três casos da regra 3 (descartar GPU sob
   `start_op <= P` apenas quando o `Patch` ainda não estava aplicado na leitura do `VulkanWorker`,
   gravar GPU sob `start_op > P` na primeira entrada `> P` do `UndoJournal` sem tocar a RAM, gravar
   GPU sem run não aplicado na RAM) valem para todo pouso (`Imagens`, falha de página da CPU,
   `Dados` e pouso antecipado no `VulkanWorker`), sem criar entradas novas no diário e mantendo
   leituras futuras de `Imagens` em `P < start_op` corretas. `Drain` atravessa os dois estágios. Desde o primeiro dia,
   contadores dedicados registram: (a) em cada pouso pedido por `Dados`, a distância
   `current_op_seq - last_op_seq` (mostrando quando `Imagens` já passou do escritor e a espera
   some); (b) em falhas de página do guest, contagem e tempo acumulados especificamente da espera em
   `images_seq`.
6. **Mapeamento:** `as_view` e gerações de GMMU viajam com o lote; cada estágio usa os do comando que
   está executando, não os mais recentes.
7. **Erro em `Dados` ou `Imagens`:** erro em `Dados` vira item em ordem e aparece no mesmo
   `SubmitEnd` de hoje; `Imagens` não executa comando cujos dados falharam. Se `Imagens` recusar um
   comando (ex.: formato de textura ou imagem sem suporte) depois que `Dados` já registrou SSBOs
   sujos e drenou as atualizações de buffer (`ssbo_updates` / `geom_updates`) para o `ImageOp`,
   `Imagens` **ainda envia essas atualizações de buffer ao `VulkanWorker` na ordem do stream**
   (`WorkerMsg::ApplyBufferUpdates`) antes de devolver o erro, descartando apenas o draw ou
   dispatch — assim um pouso posterior daquele SSBO devolve os bytes corretos que já estavam no
   buffer.
8. **`exact` continua sendo o oráculo:** as mesmas duas funções, chamadas em sequência para cada comando,
   na mesma thread e sem fila, diário ou espera. Encerramento: `Front` → `Dados` → `Imagens` →
   `VulkanWorker`.

**Constantes procuradas antes, pelo `Front` (política `constants_ahead`).** Ler os cbufs de cada draw
era a maior fatia de `Dados`, e o `Front` tem folga. Ele guarda uma cópia de cada janela de
constantes que os shaders leem, aplica nela as escritas inline conforme passam e entrega os bytes
com o draw (`maxwell/constants_ahead.rs`). O dono das constantes continua sendo `Dados`: o que vem do
`Front` é um palpite conferido, e recusar um palpite só custa a leitura de sempre.

| Pergunta | Quem responde |
| --- | --- |
| Que janelas o par de shaders lê | `Dados` publica (`tell_needs`) na primeira vez e quando mudam; `Front` não traduz shader |
| Que escritas inline ainda não estão na RAM | `Front` (`PendingWrites`), por endereço físico; saem quando `Dados` publica `note_done(op_seq)` |
| Uma escrita inline pendente ou uma da CPU veio por último | Ninguém: a janela não é entregue (`order_unknown`) |
| Os bytes ainda valem na posição do draw | `Dados` (`GivenConstants::next`) |

`Dados` só aceita a janela se: (1) é a que o shader lê, no endereço e com o tamanho que o draw ligou;
(2) o mapeamento é o mesmo, ou o endereço ainda resolve para os mesmos bytes físicos; (3) a GPU não
deve bytes dela (`owes_physical_range`: buffer, alvo de draw ou imagem em voo, por endereço físico);
(4) a época de escritas não inline da região de 2 MiB não mudou, ou a memória tem os mesmos bytes. A
ordem de (3) e (4) importa: um pouso avança a época antes de a GPU deixar de dever os bytes. Escrita da CPU em página aberta não avisa ninguém: a cópia do `Front` vale até o fim do
submit, como a de `CbufReadCache`. Com `verify`, `Dados` lê do jeito de sempre, compara e lista as
diferenças com as três versões (`Front`, `Dados`, RAM). Contadores em `[Stop] constants_ahead:`.

**Testes de contrato na Camada 1**, com atraso semeado em cada estágio e comparação contra `exact`:
cbuf inline sobre textura ainda não lida; cbuf em cache relido depois de um alvo em voo entrar em
`ImageWritesInFlight`; textura lida antes **e depois** de escrita inline (a segunda leitura vê o
byte novo, sem cache envenenado por vigia); compute escreve SSBO, cbuf inline escreve *overlay* por
cima em `op2 > op1` e textura lê em `op1` entre os dois (pouso em `op1` corrige a primeira entrada
`> op1` do diário sem sobrescrever a RAM; `op1` vê os bytes da GPU e leituras `>= op2` veem o
*overlay*); pouso em `P` com *overlay* em `S <= P` descarta o byte da GPU preservando o valor da
RAM; *overlay* levado por draw (`take_overlays_for`) bloqueia pouso antecipado no `VulkanWorker` e
entra em pouso síncrono até a worker confirmar a aplicação do `Patch`; falha de página da CPU pousa
SSBO com *overlay* adiantado e textura lê depois em posição anterior ao *overlay*; pouso pedido por
`Imagens` com o `UndoJournal` cheio (sem deadlock, pois pouso não cria entradas); pouso por falha de
página da CPU e pouso de `Imagens` disputando a mesma faixa com atraso semeado (sem deadlock); inline
sobre alvo de draw ainda em voo (regra 2 na escrita); compute que escreve textura lida antes e
depois; draw em alvo lido como cbuf; semáforo publicado só depois de `Imagens`; falha de página entre
a marcação e o envio; diário cheio em `Dados`; canal de capacidade 1; erro em `Dados`; comando
recusado por `Imagens` carregando atualizações de buffer e SSBO já registrado como sujo, seguido de
leitura do mesmo SSBO; textura 1D-buffer (`WrittenBuffers`) lida em `P` sobre SSBO escrito pela GPU
antes de `P`, com e sem *overlay* pendente cruzando a faixa; encerramento com espera pendente.
Depois, o mesmo `.vrtrace` em `exact` e dividido, sob Validation Layers.

---

## 6. CPU, Oráculo Diferencial e Fronteira FFI (`dynarmic`)

### 6.1 Interface única `CpuCore<E: CpuEnv>: Sized`
Tanto o interpretador puro (`viberden-cpu-interp`) quanto o JIT (`viberden-cpu-dynarmic`) expõem
exatamente o mesmo contrato `CpuCore<E: CpuEnv>: Sized` em `viberden-types::cpu` (selecionado via
genérico ou enum fechado; `: Sized` mantém `CpuCore<E>` não *dyn-compatible* por construção e o
parâmetro `E: CpuEnv` elimina `dyn CpuEnv` nos callbacks quentes de memória, impedindo *type
confusion* em tempo de compilação):
- `run(&mut self, env: &mut E) -> HaltReason` (com `BlockLinking` + `enable_cycle_counting`, a
  latência observável de `PAUSE`/`STOP` é limitada a
  `<= remaining_ticks_in_budget + last_linked_block_instructions`; sem linking,
  `<= current_block_instructions`; em `step()`, exatamente `1` instrução)
- `step(&mut self, env: &mut E) -> HaltReason`
- `context(&self) -> Result<CpuContext, CpuStateError>` /
  `set_context(&mut self, ctx: &CpuContext) -> Result<(), CpuStateError>` /
  `set_tpidrro_el0(&mut self, val: u64) -> Result<(), CpuStateError>` (falíveis em erro de ABI ou
  `_reserved != 0`, sem fallback para `CpuContext::default()`, preservando o último estado válido)
- `interrupt_handle(&self) -> CpuInterruptHandle` (`Clone + Send + Sync`, `Arc<CachePadded<AtomicU32>>`
  + `Option<Arc<dyn InterruptWake>>` no caminho frio; ordenação `SeqCst` sem *lost wakeup* em ARM64
  conforme §5.3 regra 2 e §15; `PAUSE` limpo só pelo `SessionCoordinator` via `clear_pause()`,
  `STOP` monotônico) e `take_interrupt(&mut self, mask: InterruptMask) -> Result<InterruptMask, InterruptControlError>`
  (consumo *consume-before-drain* exclusivo das campainhas de borda `IRQ`/`BREAK_LOOP`)
- `invalidate_cache_range(&mut self, addr: GuestVAddr, len: ByteLen) -> Result<(), CpuControlError>` /
  `clear_cache(&mut self) -> Result<(), CpuControlError>` (erro do backend retorna
  `Err(CpuControlError::...)` e **envenena permanentemente** o núcleo: todas as chamadas
  subsequentes de `run`/`step` retornam `HaltReason::InternalFault(...)` com zero execução no
  backend)
- `clear_exclusive_state(&mut self, env: &mut E) -> Result<(), CpuControlError>` (falível com o
  mesmo envenenamento permanente; preserva reservas LL/SC em `HaltReason::StepComplete`,
  `HaltReason::TicksExhausted` e `HaltReason::Interrupt` na mesma thread, e limpa **ambos**
  `env.clear_exclusive()` — monitor físico + write-watch — e o estado local do backend em:
  (a) `CLREX` do guest, (b) troca de contexto de `KThread`, (c) fronteira de exceção
  síncrona/`SVC`/`ERET` e (d) restauração de save-state/reset §9.2)

O ambiente `CpuEnv` (passado como `&mut E` em `CpuCore<E>`) é **estritamente não-reentrante**: `SVC` e
exceções (`BRK`, `Undefined`, `Unsupported`, `MemoryFault`, `InternalFault`) retornam via
`HaltReason` e nunca reentram no kernel de dentro de um callback JIT. Expõe apenas: `read_code`
(busca especulativa de tradução nunca antecipa `MemoryFault(Execute)`), `read_u8..u128`,
`write_u8..u128`, `read_exclusive_u8..u128`, `write_exclusive_u8..u128` (`Result<..., CpuMemoryFault>`,
reserva por faixa física, esperas GPU `land-first` resolvidas fora da trava do monitor com revalidação
de reserva + `MappingEpoch`, e `STXR` rejeitado sem mutação), `clear_exclusive`,
`instruction_barrier`, `data_cache_op(DataCacheOp, GuestVAddr) -> Result<(), CpuMemoryFault>`,
`instruction_cache_op(InstructionCacheOp, GuestVAddr)`, `add_ticks`, `ticks_remaining`,
`cntpct_el0`, `cntfrq_el0() -> u32` (§14.1 item 5) e `is_read_only_memory` (padrão conservador `false`).

**Dado em endereço que o jogo nunca mapeou** (`unmapped_access=stop|zero`, `viberden-host-mem/src/unmapped_access.rs`): no
console o jogo acaba ali, e é o que `stop` faz. `zero`, no conjunto rápido, lê zeros, descarta a escrita e segue, como o
`Vibeden` com o dynarmic (`cpuopt_ignore_memory_aborts`, ligado de fábrica, `settings.h:312`). Fica no `CpuEnv`, então vale igual
para interpretador, JIT e NCE. Cada acesso vira `[Error][unmapped_access]` no log, na hora, e conta em `unmapped_faults`, que
invalida a medição. Código sem mapa, permissão negada e alinhamento continuam encerrando. Para achar o `pc` de um desses
acessos, rode com `stop`.

### 6.2 Oráculo diferencial (`cpu_backend=verify-base|verify-fast`) e fuzzer (`viberden-cpu-oracle`)
- **Execução diferencial (`verify-base` / `verify-fast`):** em testes unitários, homebrew e
  depuração de bugs de JIT, o modo `verify-base` (Fase 1) ou `verify-fast` (validação da Fase 2)
  executa o mesmo código em `InterpA64` e na imagem `dynarmic` correspondente, comparando
  `X0..X30`, `SP`, `PC`, `PSTATE/NZCV`, `V0..V31`, `FPCR`/`FPSR` e escritas em memória em
  fronteiras configuráveis (instrução, bloco ou SVC). Qualquer divergência para com dump do PC,
  opcode e diff de estado.
- **Fuzzer diferencial contínuo (`viberden-cpu-oracle`):** gera programas AArch64 aleatórios e
  compara `DynarmicA64` contra `InterpA64` antes de promover qualquer alteração no JIT/bridge
  (evidência: `Vibeden 2e77e2e`, criado após bugs sutis de regalloc/upperzero/flags derrubarem o
  Ocarina com `2002-6005`).
- **Bissecção em 1 build:** cada otimização do JIT/bridge é desligável por nome via política
  (`cpu_jit_off=...`), sem recompilar (evidência: `Vibeden 56a4d2d`, `a0992e8`).
- **Base do `dynarmic` (duas bibliotecas dinâmicas, uma única ABI C):** `viberden-cpu-dynarmic`
  carrega por política de processo
  (`cpu_backend=interp|dynarmic-base|dynarmic-fast|verify-base|verify-fast`) no máximo uma de duas
  bibliotecas compiladas separadamente sob a mesma ABI C plana (`viberden_dynarmic_v1.h`), sem
  colisão de símbolos C++:
  - **`dynarmic-base` (árvore anterior a `5531e8c5`):** padrão na Fase 1 (bring-up Switch 1, onde
    otimização de desempenho é fora de escopo) e fallback permanente para bissectar bugs estranhos
    em sessões longas onde `InterpA64` seria lento demais.
  - **`dynarmic-fast` (árvore otimizada do `Vibeden`; no FE, 47,82 → 53,47 FPS com a thread do jogo 21,4% mais
    curta, medido sem LTO em `f334540`; já com correções
    `01f4803`..`8001497`):** entra somente na Fase 2 (Switch 2), e vira padrão apenas após fechar
    `0` divergências no `viberden-cpu-oracle` nas duas ABIs (Linux + Windows, com `FPSR`) e fechar,
    uma a uma, as 4 correções de `289b7bc0` cujos testes passavam com a correção revertida
    (`Vibeden c1374ad4` os removeu dizendo que nenhum dos caminhos pode ser forçado por teste).
    Cada uma fecha com **teste que falha sem ela** — a de FMA sai com a máscara de features do host
    — **ou** com a justificativa de inalcançabilidade registrada aqui mais oráculo verde sobre
    aquele emissor; "corrigir os 4 testes" como condição única nunca fecharia. Mantém
    `cpu_jit_off=...` para bissecção por otimização individual (lembrando que `cpu_jit_off=all`
    desliga as 19 otimizações de `c502c8d`/`f334540`, enquanto `dynarmic-base` isola também os
    4.313 LOC de `5531e8c5`).
- **O oráculo roda nas duas ABIs.** O `jit-oracle` do `Vibeden` achou o defeito de regalloc (12 de
  1.800 programas divergiam) mas declara não cobrir os registradores fixados do Windows nem o
  `FPSR` (`2e77e2e`), e o defeito real só corrompia memória "com 5 GPRs fixados no Windows"
  (`4bcd3ca3`). `viberden-cpu-oracle` faz parte do `cargo test` no Windows, não só na nuvem, e
  compara `FPSR`.
- **`cpu_backend=verify-base|verify-fast` exige ordem total:** roda em modo 1 núcleo (ou lockstep);
  com vários núcleos livres a comparação de memória é não determinística e não vale como veredito.
- **A guarda de "alocação de registrador com desvio aberto" fica ligada em `verify` e em debug**
  (`Vibeden 97e7c73d`): transforma a classe do `4bcd3ca3` em falha imediata na emissão.
- **Instrumentação pode esconder o defeito:** o verificador em tempo de execução não reproduziu o
  pânico (`a0992e85`). Bissecção por chave (`cpu_jit_off`) vem antes de instrumentar, e toda
  otimização nasce já com a sua chave — a do `f334540b` entrou sem nenhuma (`56a4d2dc`).
- **Máscara de features do host no JIT** (fingir host sem FMA/AVX) para que correções dependentes
  de CPU tenham teste que falha sem elas (evidência: `c1374ad4`).
- **Terceira fonte para o oráculo do oráculo.** `InterpA64` é código novo: numa divergência contra o
  `dynarmic`, quem arbitra são vetores por instrução gerados fora do build por um terceiro emulador
  e commitados como dado (sem dependência em execução). O `Longshot` confere cada instrução contra
  o Unicorn e mantém a lista do que **não** compara e por quê — achou o próprio Unicorn errado em
  `LDSMAX`/`LDSMIN` estreitos (`Longshot/tests/test_lifter_semantics.py:1-18, 63-83`).
- **Exclusão é declarada, nunca máscara silenciosa:** cada linha nomeia classe de instrução,
  condição e motivo, e conta em `not_compared{motivo}` (§10.1). Primeira entrada prevista:
  `FPCR.FZ` — a Arm zera o resultado minúsculo **antes** de arredondar
  (`Longshot/builder/crates/sem/src/fp.rs:1-16`) e o `dynarmic` mapeia `FZ` em `FTZ|DAZ` do MXCSR
  (`Vibeden/src/dynarmic/src/dynarmic/backend/x64/a64_jitstate.cpp:72-75`), que o x86 aplica depois.
  *Grau: hipótese até o oráculo mostrar a divergência na faixa que arredonda para o menor normal.*
- **Pisos de cobertura de caminho:** caso com caminho rápido e lento falha se só um deles rodou
  (`Longshot/tests/test_lifter_semantics.py:961-973`) — o mesmo que `compared > 0`.
- **`Unsupported` ≠ `Undefined`:** o decodificador separa "a arquitetura define como indefinido" de
  "o emulador não implementa"; o segundo é lacuna contada com o opcode. A lista de conferência do
  `InterpA64` para NX2 é o conjunto EL0 do Cortex-A78C (Armv8.2 + LSE, RCpc, FlagM, PAuth, CRC32,
  FP16, RDM, DotProd, AES, SHA1/256, PMULL; sem MTE/SVE/SME —
  `Longshot/builder/crates/a64/README.md:26-28`). Lacuna já conhecida: a árvore `dynarmic` do
  `Vibeden` decodifica só parte de PAuth (`RETA`, `PACIA`/`AUTIA`, `PACGA`, `XPAC` —
  `src/dynarmic/src/dynarmic/frontend/A64/decoder/a64.inc:37,67-76`).

### 6.3 Regras estritas da fronteira FFI (`viberden-cpu-dynarmic`)
Baseadas na superfície real de `Vibeden/src/core/arm/dynarmic/arm_dynarmic_64.h` (~15 callbacks):
1. **ABI plana `extern "C"`:** um wrapper fino C++ (`dynarmic_bridge.cpp`) expõe funções `extern "C"`
   com structs `#[repr(C)]` (`ViberdenCpuContext`, `ViberdenDynarmicCallbacks`, `ViberdenCpuConfig`).
2. **Zero `panic!` cruzando FFI:** todo callback Rust entra num wrapper que impede unwind em C++
   (usando `extern "C"` sem `-unwind`, falha interna fatal registra erro no sink e sinaliza
   `HaltReason::InternalFault` ou abort controlado — nunca UB).
3. **Callbacks exatos:** leitura/escrita (8/16/32/64/128), leitura de código, escritas exclusivas
   (8/16/32/64/128 via `ExclusiveMonitor` em `viberden-host-mem`), `ISB`, cache ops, `Exception`,
   `CallSVC`, `AddTicks`, `GetTicksRemaining`, `GetCNTPCT`.
   **Um cache por núcleo:** nenhum outro lê, liga ou remove o que ele traduziu. Cada núcleo recebe os próprios
   avisos de invalidação. Um `IC *` do guest termina a execução do núcleo que o fez, e os outros são chamados para
   fora antes de ele seguir: a próxima instrução já pode contar a outro núcleo que o código novo está pronto.
   Nenhum núcleo entra no guest enquanto outro ainda roda o código antigo (`CoresInGuest`), como no kernel do
   console, que espera a resposta de todos. Essa espera vem antes de carregar a thread: que thread cada núcleo tem
   carregada é um fato só (`loaded_threads`), e quem solta a trava com uma thread carregada já a mostra aos outros.
   As cinco funções do código que ainda não vale traduzir (`ColdBlockVtable`, §5.1) só existem na
   biblioteca rápida, que é a única que declara `INTERPRET_COLD_BLOCKS`; com contagem de ciclos a opção é recusada.
   A máscara que desliga otimizações (`cpu_jit_off_mask`) também é de cada núcleo.
4. **Um decisor único de falta, não um tratador próprio do SO (Fastmem):**
   - **Quem trata a falta dentro de código JIT é o próprio `dynarmic`**, nos dois sistemas: no
     Linux/Android um `sigaction` global que desvia qualquer falta com PC em código JIT para o
     callback de memória (`Vibeden/src/dynarmic/src/dynarmic/backend/exception_handler_posix.cpp:84,124`),
     no Windows uma tabela de funções registrada para o código JIT
     (`.../x64/exception_handler_windows.cpp:230`). `viberden-host-mem` **não instala VEH nem
     `sigaction` para a arena**: um VEH rodaria antes do `dynarmic` no Windows e depois dele no
     Linux, e a nuvem testaria um caminho diferente do alvo.
   - **O tratador só desvia.** Nenhuma espera, trava, alocação ou log acontece dentro do tratador de
     sinal/exceção; todo o trabalho roda no callback, em contexto normal da thread do guest.
   - **O callback entra no ponto único de leitura/escrita de §7.2**, que consulta a máquina de
     estados da página:
     1. Página armada para **write-watch**: registra a escrita, passa a página para *quiet*
        (desprotege até a GPU rearmar; manter armado a cada store derrubou o FE de ~50 para 6 FPS,
        `Vibeden/docs/status.md`), grava pela visão de serviço e retorna.
     2. Página **`Producer`** (leitura ou escrita da CPU): espera o `GpuFenceSeq` da faixa, pousa os
        bytes na RAM do guest pelo contrato de §7.3, desarma e só então lê/grava.
   - **`InterpA64` nunca gera falta de host:** todo acesso dele passa pelo mesmo ponto único (MMU em
     software). É o caminho de referência; o fastmem é derivado dele.
   - **Site que faltou:** o `dynarmic` por padrão recompila o bloco com aquele acesso indo sempre
     pelo callback (`recompile_on_fastmem_failure = true`, `interface/A64/config.h:283`; o `Vibeden`
     não altera). Medido no `Vibeden` (§8.5): 1,46 / 2,42 / 2,44 milhões de escritas por segundo
     passam pelo callback (Ocarina / FE / Bananza) e só 50 mil / 9,8 mil / 704 alcançam um cache;
     no FE, `Write<u32>` é 4,0% do núcleo que limita o jogo (medida do `Vibeden`). *Hipótese para a
     diferença: site recompilado depois de uma falta segue no callback com a página já quieta.*
     Aqui é política `fastmem_fault_site=recompile|keep|by-cause`: `by-cause` decide antes do
     callback pela `page_table` e pelo mapa de páginas só de leitura da arena (`ro_bitmap`), sem
     perguntar ao SO — mantém o site no fastmem em página `ReadOnly` e `ReadWrite` (`Armed` e
     `Quiet`) e recompila quando ela está em `NoAccess` (`Producer`) ou fora da arena: para a
     `page_table` em software no A64, para o callback no A32, que só usa as tabelas para saber a
     causa. Núcleo criado sem as tabelas recompila sempre.
     Manter o site troca callbacks por faltas (uma por página por rearme), então decide-se junto
     com `page_rewatch` (§7.2) no primeiro trace, com três contadores sempre ligados: escritas pelo
     callback, escritas pelo callback em página observada e faltas de write-watch. Começa em
     `keep` na política atual (`recompile` em `exact`). *Grau: hipótese quanto a qual ganha.*
   - **Uma imagem de `dynarmic` por processo:** `cpu_backend` tem fronteira `Process`. Duas
     bibliotecas carregadas juntas seriam dois tratadores globais de sinal no POSIX (o singleton
     `sig_handler` existe por imagem).
   - Falta com PC fora de código JIT dentro da arena é defeito do emulador (ele usa a visão de
     serviço): vai ao relatório fatal com log, nunca é retomada.
   - Endereço não mapeado no processo do guest: **não engole nem dá crash silencioso** —
     reencaminha via exceção estruturada do núcleo com log completo (PC, endereço, tamanho,
     layout de memória ativo e última falha `OutOfMemory` do kernel HOS se houver; evidência:
     `Vibeden 3cf42171`, Bananza morrendo em ponteiro nulo com `Memory_8Gb` num título de 12 GB
     e reserva recusada sem log). O layout de memória padrão deriva da plataforma do título
     (Switch 1 / Switch 2), não de uma configuração global; trocá-lo é política. *Hipótese em
     aberto no `Vibeden`: o jogo pode se dimensionar por `svcGetInfo` e morrer sem nenhum
     pedido recusado — por isso o layout efetivo sai no bloco fixo do log.*
5. **Vida útil:** o ponteiro da arena fastmem entregue ao `dynarmic` vive na `Session` e o objeto
   `DynarmicA64` é destruído na fase `StoppingProducers`, estritamente antes da liberação da
   `GuestMemory`.

### 6.4 Contrato Switch 1 A32 (32-bit ARMv7 / Thumb-2)

Suporte de primeira classe a títulos **Switch 1 32-bit (AArch32 EL0: ARMv7-A / ARMv8 A32 + Thumb-2
+ VFPv4/AdvSIMD)** na Fase 1, com zero `if` por jogo (`PRINCIPLES.md`). Switch 2 (NX2) é 64-bit
apenas; `AddressSpaceKind::Bit64Deprecated` (36-bit A64) continua rejeitado fail-closed; e o
bring-up na Fase 1 roda exclusivamente em `dynarmic-base` (sem `dynarmic-fast` A32).

#### 1. Modelo de threads e posse (`D-A32-5`)
- Um `ViberdenDynarmicA32Handle` por núcleo, com o mesmo dono e a mesma thread de execução do A64
  (destruído em `StoppingProducers` antes de liberar a `GuestMemory`).
- O `ViberdenExclusiveMonitorHandle` (`Dynarmic::ExclusiveMonitor`) é compartilhado **apenas** entre
  núcleos do mesmo processo.
- Nunca coexistem núcleos A32 e A64 no mesmo processo: `npdm.header.is_64_bit` decide `GuestArch` na
  criação da sessão.
- O `GuestArch` efetivo (`a64` / `a32`) é registrado no bloco fixo `[Policy] effective` do log.

#### 2. Extensão aditiva da ABI C v1 (`viberden-cpu-dynarmic`, `#250 [B1]`)
- **Mesma biblioteca dinâmica por processo:** A32 vive em `viberden_dynarmic_base.{dll,so}` (mesma
  regra de `sig_handler` único por imagem).
- **Zero regressão em A64 v1 (`#250 [B1]`):** os 18 símbolos A64 existentes,
  `sizeof(ViberdenDynarmicAbiInfo) == 128` e **`ViberdenDynarmicAbiInfo::flags == 0`** permanecem
  **inalterados** (`src/abi.rs` continua rejeitando `flags != 0` como `NonZeroReserved`, preservando
  compatibilidade com consumidores A64 v1 + `dynarmic-base` nova).
- **Descoberta opcional e resolução sob demanda:** o suporte A32 é descoberto via export opcional
  separado `viberden_dynarmic_a32_query_abi(ViberdenDynarmicA32AbiInfo *out)` (`16 B`, align 4,
  conferindo `abi_version == 1` e `context_a32_struct_size == 344`), e a tabela completa dos 12
  símbolos A32 só é resolvida ao selecionar A32; ausência ou conjunto parcial rejeita A32 com
  diagnóstico preservando A64 intacto (validado nas combinações consumidor A64 antigo + base nova,
  consumidor novo + base antiga/nova e `dynarmic-fast` sem A32).
- **Contexto dedicado sem perdas (`ViberdenCpuContextA32`, 344 bytes, align 8, zero unions):**
  `uint32_t r[16]` (`@0`), `uint32_t ext_regs[64]` (`@64`), `uint32_t cpsr` (`@320`), `uint32_t fpscr`
  (`@324`), `uint32_t tpidr_urw` (`@328`), `uint32_t tpidr_uro` (`@332`), `uint64_t _reserved` (`@336`,
  obrigatório `0`).
- **12 símbolos aditivos:** `viberden_dynarmic_a32_{create,destroy,run,step,halt_execution,clear_halt,get_context,set_context,set_tpidruro,invalidate_cache_range,clear_cache,clear_exclusive_state}`.
  `create`, `get_context` e `set_context` recebem `size_t context_a32_size` e retornam
  `VIBERDEN_STATUS_SIZE_MISMATCH` se `!= 344`.
- **`SVC #imm24`:** SVCs do Switch 1 HOS são `<= 0x7F`; qualquer `svc_num > 0xFFFF` falha fechado como
  `VIBERDEN_HALT_UNSUPPORTED_INSTRUCTION` (nunca trunca em `ViberdenHaltInfo::imm16`).
- **`Dynarmic::A32::UserConfig`:** `arch_version = ArchVersion::v8`, `enable_cycle_counting = true`,
  `wall_clock_cntpct = false`, `check_halt_on_memory_access = true` em `exact`/`verify`,
  `unsafe_optimizations = false`, `optimizations = all_safe_optimizations & ~cpu_jit_off_mask`,
  `define_unpredictable_behaviour` via `VIBERDEN_CFG_DEFINE_UNPREDICTABLE_BEHAVIOUR`,
  `always_little_endian = false`, `page_table = nullptr`, **fastmem desligado em `exact`/`verify`**
  até prova de coerência de escritas comuns com o `PageLedger` (`#250 [D]`),
  `fastmem_exclusive_access = false`, `host_feature_mask` e `enable_regalloc_branch_guard` propagados;
  flags A64-only (`HOOK_DATA_CACHE_OPS`, `ENABLE_PAUTH_RETURNS`) e `address_space_bits > 32` falham
  fechado com `VIBERDEN_STATUS_INVALID_CONFIG`; fetch Thumb-2 32-bit atravessando fronteira de página
  com segunda metade não executável propaga `MemoryFault` (`NoExecuteFault`) com opcode completo de
  32 bits.
- **CP15 por núcleo (`coprocessors[15]`, zero globais mutáveis):** suporta `CP15ISB` (`c7,c5,4`),
  `CP15DSB`/`CP15DMB` (`c7,c10,{4,5}`), `TPIDRURW` (`c13,c0,2` R/W), `TPIDRURO` (`c13,c0,3` R/O —
  `MCR` falha fechado) e `CNTPCT` (`MRRC c14` via `cb.get_cntpct`). Qualquer outro CP15 (incluindo
  `CNTFRQ`/`CNTVCT` até evidência real) falha fechado como `UndefinedInstruction` com contador por
  `(CRn, CRm, opc1, opc2)` (`D-A32-3`).

#### 3. Estado inicial normativo da thread A32 (`#245 [B2]`)
Validado em `create`/`set_context` e coberto por teste comparando `get_context` logo após `create`
(referência `Vibeden/src/core/hle/kernel/k_thread.cpp:49-64`):

| Campo | Valor inicial normativo | Observação |
| --- | --- | --- |
| `r[0]` | `arg as u32` | Argumento de entrada da thread (`0` no `create` puro) |
| `r[1..=12]` | `0` | Zerados |
| `r[13]` (`SP`) | `stack_top as u32` | Topo da pilha da thread (`0` no `create` puro) |
| `r[14]` (`LR`) | `0` | Zerado |
| `r[15]` (`PC`) | `(entry & !1) as u32` | Bit 0 vai para `CPSR.T` |
| `ext_regs[0..64]` | `0` | `S0..S31` / `D0..D31` / `Q0..Q15` zerados |
| `cpsr` | `0x10 \| ((entry & 1) << 5)` | Modo User EL0 (`0x10`) + bit Thumb `T` (`0x20`) se `entry` ímpar |
| `fpscr` | `0` | `FZ=0, DN=0, RMode=RN` (`k_thread.cpp:54,64`) |
| `tpidr_urw` | `0` | TLS gravável da thread |
| `tpidr_uro` | `thread_tls_va as u32` | Slot TLS de `0x200` B da thread (não do processo) |
| `_reserved` | `0` | Obrigatório `0` |

#### 4. `viberden-types::cpu` e `verify-base` A32 em duas camadas (`D-A32-1`, `D-A32-2`, `#250 [D]`)
- `CpuContext` e `CpuCore<E: CpuEnv>` permanecem intocados; adicionam-se `CpuContextA32`, `Cpsr`,
  `Fpscr`, `GuestArch::{A64, A32}` e o trait irmão `CpuCoreA32<E: CpuEnv>: Sized` em
  `viberden-types::cpu` (`#![forbid(unsafe_code)]`). Qualquer alegação de custo zero no caminho A64
  depende de medição direta antes da promoção (`#250 [D]`).
- **Camada 1 (vetores golden):** gerador em `tools/` usando `qemu-arm -cpu cortex-a57` (versão fixada)
  produzindo fixtures commitadas como dados para ARM + Thumb-2 + VFP + NEON32 (`standard FPSCR`
  `FZ=1, DN=1` vs VFP `FPSCR=0`) + `LDREX`/`STREX` + CP15 (`cargo test` nunca depende de QEMU/Unicorn).
- **Camada 2 (`verify-base` — distinção explícita de cobertura):** (i) **cobertura diferencial real
  contra `InterpA32`** (`#![forbid(unsafe_code)]`) para inteiro/branches/interworking/load-store/
  exclusivos/CP15/`SVC`/`BKPT` (fail-closed `UnsupportedInstruction` fora do subconjunto); (ii)
  **auto-consistência do mesmo JIT** (`dynarmic-base` `optimizations = none` vs `dynarmic-base`
  normal e `step`-vs-`run`) para VFP/NEON32 enquanto fora do `InterpA32`, com qualquer divergência
  falhando fechado com contador (nunca confundida com prova diferencial de intérprete independente).

#### 5. Contrato HOS 32-bit (`viberden-hos`, `#245 [B1]`, `D-A32-4`, `#250 [D]`)
- **NPDM e mapa virtual (`KPageTable`):** `is_64_bit == true <-> Bit64`; `is_64_bit == false <->
  Bit32 | Bit32WithoutAlias` (todo mismatch e `Bit64Deprecated` falham fechado). `HOS_VA_LIMIT_32 =
  1 << 32`: `MapSmall = [2 MiB, 1 GiB)` (código base `0x0020_0000`, `stack_region`,
  `kernel_map_region`), `MapLarge = [1 GiB, 4 GiB)` (`Bit32`: alias `1 GiB` + heap `1 GiB`;
  `Bit32WithoutAlias`: alias `0` + heap `2 GiB`).
- **Tabela declarativa única de SVCs (`#245 [B1]`):** `svc_abi.rs` A32 é derivado da **mesma tabela
  declarativa única** do A64 (id, argumentos com tipo/largura, saídas), sem mapeamentos avulsos à mão;
  um teste confere a tabela inteira contra fixture de dados transcrita dos wrappers `*64From32` da
  referência (sem ler `.cpp` como texto), e qualquer SVC sem entrada A32 retorna `NotImplemented` com
  contador.
- **IPC e portão sintético (`D-A32-4`, `#250 [D]`):** HIPC/CMIF/TIPC mantêm wire layout idêntico,
  parametrizando `address_limit` em `ipc/wire.rs` e validando **tanto a base quanto o fim exclusivo
  em `u64` sem overflow** (`base.checked_add(size) <= address_limit`, ex.: `0xFFFF_FFF0 + 16` cabe,
  `+ 32` falha fechado como `WireError::InvalidBufferAddress`). O portão da Wave A32-2 usa
  blobs/NSO+NPDM 32-bit sintéticos ARM+Thumb-2 (determinísticos em teste / `tools/`), sem dependência
  de jogo comercial.

---

## 7. Contrato de Memória e Coerência

### 7.1 Espaços de endereço e tradução obrigatória por segmentos (`viberden-types` / `viberden-memory-model`)
- `GuestVAddr`: espaço virtual de 39/48 bits de um processo HOS (via tabela de páginas do kernel).
- `GuestPAddr`: deslocamento linear dentro da RAM física da `Session` (`DeviceMemory`).
- `DeviceAddr`: endereço no espaço SMMU (usado por dispositivos/Host1x).
- `GpuVAddr`: espaço virtual de GPU por `AddressSpaceHandle` (GMMU de 40 bits), mapeando para
  `GuestPAddr`/`DeviceAddr` (incluindo páginas esparsas/unmapped e aliasing).
- **Invariante contra descontinuidade e remap mid-op:** nenhuma API de operação GPU recebe
  `(GpuVAddr, size)` assumindo 1 faixa física contígua. Toda tradução passa por
  `AddressSpace::translate_span(gpu_va, size)` retornando um iterador de segmentos
  `SpanSegment::Mapped { paddr, len, epoch: MappingEpoch } | SpanSegment::Unmapped { len }`
  (evidência: `Vibeden 6dd9ce3d`, `cee8ec0e`, `7c93c0e7`, `a95444c5` em 2026-12-04 e `6c31a7ce`
  em 12-01, por assumir continuidade GPU→física ou reter tradução através de uma espera).
- **A operação consome os mesmos segmentos que validou.** Guarda, teste de páginas e execução
  usam um único objeto de segmentos; se o `MappingEpoch` mudou depois de qualquer espera, a
  operação inteira é **revalidada** (guarda, páginas, carimbos), não apenas re-traduzida.
  Re-traduzir na hora de operar foi o próprio defeito em `Vibeden ece8a799` e `7795062f`
  (cópia/clear caindo em páginas que ninguém verificou).
- **`MappingEpoch` é um contador único da sessão**, não um por espaço de endereço: todo map/unmap
  de qualquer `AddressSpace` (GMMU de qualquer canal, SMMU) sobe o mesmo contador (`MappingEpochClock`),
  assim como `ContentEpoch` compartilhado via `ContentEpochClock`. Mapeamentos físicos contíguos e
  adjacentes em `AddressSpace::map` são coalescidos, e `validate_byte_span` rejeita spans vazios no
  limite superior do espaço. O span validado guarda `AddressSpaceHandle` (com geração) e a época,
  e a revalidação recebe o próprio `AddressSpace`, conferindo identidade e época juntas — nunca uma
  época solta (`ValidatedSpan::check_current`). O plano `mapping_epoch` do `PageLedger` guarda a
  época global mais alta que tocou a página, então qualquer remap de qualquer alias a faz subir.

### 7.2 `PageLedger` limpo por sessão
Inspirado na lição do `Vibeden/src/video_core/page_ledger.h`, mas nascendo limpo desde o dia 1:
- Vive dentro de `Session` (alocado em chunks sob demanda para páginas de 4 KiB; chunks não
  tocados custam apenas um slot nulo). Estruturas de aceleração (bitmap resumo em 2 níveis,
  `RangeSet` plano) ficam como candidatos pós-trace (§8.2.2).
- Mantém **planos separados por fato e por domínio** (sem sobrecarregar um único inteiro):
  - `cpu_write_watch` (separado para `Buffer` e `Image` — escrita CPU que atinge somente buffers
    nunca sincroniza nem bloqueia o `TextureCache`; evidência: `Vibeden 2524207`, FE `116→0`
    catch-ups/s e `+5,5 FPS` no `1% low`), com suporte a múltiplas faixas por dono sem perda em
    redimensionamentos e revalidação obrigatória do span contra o `AddressSpace` atual antes de
    alterar o ledger;
  - `gpu_producer` (separado por `BufferProducer`, `ImageProducer`, `QueryProducer`) — **fonte
    única de verdade para armar/desarmar read-traps**. Cada extensão registra dono, intervalo
    físico, posição da escrita (§7.3), fence e geração de arme. A página permanece produtora
    enquanto alguma extensão viva a cruzar. Uma escrita posterior do mesmo dono substitui
    só a interseção. Extensões de donos diferentes coexistem. Remover dono com extensões vivas não
    pousadas é recusado no caminho exato (descarte só em recuperação explícita, registrando motivo,
    dono e bytes descartados);
  - `page_landings`: fences de pouso em voo indexados por `(página, dono)`, permitindo esperar
    apenas os donos ativos no pouso e limpar por dono/fence;
  - `landed_work_seq`: por faixa de bytes, a posição mais recente das escritas que já
    pousaram na RAM do guest — é o que impede um pouso velho de sobrescrever um novo (§7.3, regra
    1), com poda explícita até `settled_up_to` das faixas já liquidadas sem crescimento ilimitado;
  - `live_resources`: presença de recursos vivos por domínio; alterações de recursos vivos e do modo
    de read-trap devolvem um lote de proteções para que `ReadTrapMode::Verify` rebaixe ou restaure
    páginas cobertas para `NoAccess`;
  - `mapping_epoch`: `MappingEpoch` para detectar remapeamentos/aliasing.
- **Invariante de *quiet state*:** página com write-watch desprotege na primeira escrita CPU e só
  rearma quando a GPU voltar a cacheá-la (evita storm de page faults que derruba de ~50 para 6 FPS).
  **Registrar observador e rearmar são operações diferentes:** registrar/desregistrar o observador
  acompanha a vida do recurso (idempotente por dono: registrar o mesmo dono duas vezes não soma), e
  rearmar só leva `Quiet` → `Armed` sem mexer em dono. Com uma operação só, rearmar a cada reenvio
  vaza a contagem e deixa a página protegida depois que o recurso morre.
- **Uma máquina de estados de proteção por página, não planos independentes.** Estados:
  `Untracked` → `Armed` (write-watch) → `Quiet` (escrita vista, desprotegida) e `Producer`
  (sem acesso até pousar) → `Landing(GpuFenceSeq)` → `Untracked`/`Armed`; `Volatile` fica
  reservado (último item desta seção). Regras:
  1. **armar antes de ler:** a GPU protege a página e só então lê os bytes; a proteção é a
     barreira que ordena o store da CPU contra a leitura (evidência da janela armar × store:
     `Vibeden 2f8b13f6`, `b0a76816`, textura com bytes velhos);
  2. **`Producer` nunca é `Quiet`:** página com dado da GPU não devolvido ou pouso pendente fica
     sem acesso de leitura e de escrita, então toda escrita parcial da CPU pousa antes. Sem isso o
     item 2 do pouso seguro (§7.3) não teria de onde saber "a CPU escreveu desde o epoch"
     (evidência: `d4fc45c5`, página com download pendente classificada quiet). Esse é o modo
     `land-first` de `producer_cpu_write=land-first|overlay` e o `exact`. `overlay` grava pela visão
     de serviço e registra a **faixa exata de bytes** no `CpuWriteLog`, sem esperar a GPU: o pouso
     pula essas sub-faixas (§7.3 item 2) e o `Back` aplica a faixa ao recurso da GPU na ordem do
     log. Nunca a página inteira — o Ocarina escreve ~12 páginas por quadro dentro de um pool de
     160 MB que a GPU preenche, e sincronizar a página pôs bytes velhos sobre os da GPU
     (`Longshot/gpu/vk/wb_learn.h:1-12`). Com `land-first` cada uma dessas escritas é uma ida e
     volta à GPU; `overlay` decide-se, conferido por `verify`, no primeiro trace com o padrão;
  3. **desarme por geração, sub-faixa, dono e fence concluída:** o pouso pré-valida limites,
     dependências de fence e transições e copia o staging para a RAM do guest **antes** de comitar
     o desarme no `PageLedger`, preservando produtor armado e retry em caso de falha de staging; em
     seguida desarma apenas sub-faixas **do dono do readback** com posição até o corte da captura
     (§7.3), geração igual à do arme e `completed_fence_seq` explícita (aceitando várias gerações
     disjuntas por página), limpando `Landing` concluído e recalculando a proteção final da página
     uma única vez considerando todos os donos restantes (evidência: `cef42c45`, `48125fe2`,
     `939d342d`);
  4. **dono é identidade com faixa, não contagem nem bit**, quando mais de um recurso cobre a
     página (evidência: `e14fe404`). Contagem também quebra: zerar a contagem do domínio ao desarmar
     um dono libera a metade da página que outro dono escreveu e ainda não pousou;
  5. transições de proteção são agrupadas por faixa contígua e puladas quando o estado não muda
     (evidência: `b2db1cfa`, `NtProtectVirtualMemory` em 4,0% da thread de GPU no Ocarina).
  6. **a página que perde o último produtor fica fechada** (`left_closed`) e só abre quando a CPU a
     quer: quase tudo que a GPU deixa ali é reescrito por ela antes de a CPU olhar, e cada troca é
     uma chamada ao sistema com a trava na mão. Os bytes já estão na RAM: a leitura ou escrita que
     falha só abre a página, sem esperar a GPU. O log conta as deixadas fechadas (`left_closed`) e as
     abertas pela CPU (`opened_by_reads`).
- **Dois mapeamentos da RAM do guest:** a visão fastmem leva as proteções; a visão de serviço do
  emulador é sempre leitura/escrita e **só é usada através dos dois pontos únicos abaixo**.
- **Ponto único de leitura e ponto único de escrita fora do fastmem.** Toda leitura do emulador
  (callbacks do interpretador, cópias em bloco, IPC/HLE, kernel, `dc ivac`, e o próprio `Front` ao
  ler GPFIFO, dados inline, QMD e listas) passa pelo mesmo decisor que o read-trap; toda escrita
  do emulador na RAM do guest (relatório de query, release de semaphore, DMA, inline-to-memory,
  pouso de readback, HLE) passa por um único caminho que sobe `ContentEpoch` e avisa os dois
  domínios. Evidência: `Vibeden dfe35690` (só `Read<T>` consultava o mapa; block/copy iam direto),
  `4d29c416`, `a27a74c6`, `e14d36e8` (escritas do emulador sem aviso → uniforme retido velho).
  O HLE só enxerga a RAM por ponteiro tipado e conferido (`GuestPtr<T: Pod>`: leitura e escrita
  devolvem `Result`, e a escrita marca a página — `Longshot/game/crates/guest/src/ptr.rs:66-90`).
  A lista de escritas do emulador inclui o que o kernel faz **sem gravar valor do guest**: zerar ao
  mapear, liberar e desmapear (memória zerada na liberação sem marca deixou cópia velha no
  renderizador — `Longshot/host/hos.h:139-146`).
- **Escrita da CPU nunca é inferida por comparação de bytes** em recurso que a GPU também escreve:
  há jogo que zera todo quadro contadores que a GPU preenche, e um sync que copiava só as palavras
  alteradas fez os contadores crescerem e o trabalho da GPU mais que dobrar (relato do `Longshot`,
  `Longshot/gpu/vk/mem_check.h:19-36`). "Igual ao último upload" só vale onde não há produtor.
- **Oráculo do read-trap:** o `exact` arma só páginas `Producer` (o modo `owner` do `Vibeden`, que
  lá só virou padrão depois de um `verify` com mapa sombra e 6 correções: `f873a5e1`, `eb13ab21`).
  Aqui a política nasce com `ReadTrapMode::Verify` (confere, na leitura, os bytes do guest contra os
  recursos vivos que cobrem a página, registrando leituras vazias por motivo explícito) para que a
  marcação `Producer` tenha quem a desminta.
- **Páginas reescritas todo quadro** pagam 1 fault por página por quadro no quiet state. Medido
  no `Vibeden` (§8.5): as escritas da CPU que alcançam um cache caem em 161 / 330 / 29 páginas
  distintas (Ocarina / FE / Bananza) — conjunto pequeno. A máquina reserva por isso o estado
  **`Volatile`**: página **sem produtor da GPU** que foi rearmada e escrita em K quadros seguidos
  fica desprotegida e todo consumidor relê os bytes a cada uso (nunca guarda cópia como válida);
  sai após M quadros sem mudança de conteúdo. A entrada é por histórico da página, nunca por jogo.
  Política `page_rewatch=always|learned` (`exact` = `always`), a decidir no primeiro trace pesado
  junto com `fastmem_fault_site` (§6.3); o `Vibeden` mediu o teto de não re-proteger (`42dd5b7d`).
  *Grau: hipótese quanto ao tamanho do efeito.*
- **Páginas quentes das janelas de SSBO (`page_rewatch=learned`, `ssbo_cache.rs`).** A página que a
  CPU reescreve em 4 submissões seguidas fica sem proteção e passa a ser comparada com uma sombra uma
  vez por submissão GPFIFO. Quatro regras, cada uma nascida de um dado errado: promover uma página
  **nunca** dá a janela por conferida (as que já eram quentes guardavam o quadro anterior, e o HUD do
  Ocarina piscava); a página só deixa de ser quente depois de armada de novo, senão ninguém mais avisa
  das escritas dela; a cópia do host recebe sempre os bytes novos, mesmo se um draw anterior ainda a
  divide (ela é clonada); e a página pulada porque a GPU tem bytes mais novos dela volta a contar como
  não vista, para o primeiro draw depois do pouso comparar de novo.
- **Ordem em que uma escrita aparece nos contadores (`host_memory.rs`).** Sob a trava do ledger: bytes,
  época da página (que perde a proteção), `begun_write_epoch`, região de 2 MiB,
  `begun_armed_invalidation_epoch`, região armada, armada global, `non_inline`, a global e, por fim,
  `settled_write_epoch`. O contador da região anda **antes** do global, então "li a região depois dos
  bytes e o global não mudou" não prova nada: a escrita pode estar no meio. O store de um núcleo numa
  página vigiada é o caso pior: ele é anunciado, tira a proteção e só **depois** grava. Três regras para
  todo cache:
  1. armar a página primeiro, ler ou comparar os bytes depois;
  2. o número guardado para a próxima conferência é lido **antes** de armar a página e de ler os bytes. Se
     só dá para ler depois, passa por `WritesSeen` (`read_since`/`follow`), que o descarta quando alguma escrita
     *começou* desde então;
  3. quando um número confere, só se atualiza outro que é publicado **depois** dele e foi lido **antes**
     dele. A global pode acompanhar qualquer um; a armada não acompanha a global. O número da região só
     acompanha escritas inline enquanto `begun` é igual ao `settled` lido antes de todos.

  O barramento de teste `maxwell_3d_sink/racing_bus.rs` publica cada escrita nessa ordem, um passo por vez,
  no meio de qualquer chamada do cache. Cache novo com contadores entra nele.
- **Página quente que a placa escreveu (`SsboHotPage::is_behind`).** A sombra guarda o que o guest mandou por último, não o
  que o buffer tem. Quando a placa escreve numa página quente e isso pousa, os dois deixam de ser iguais: a próxima leitura
  em que alguém confere a página manda ela inteira, uma vez, mesmo igual à sombra. Sem isso um contador que o guest zera
  depois do pouso (`0`, a placa conta até `N`, `N` pousa, o guest grava `0`) continuaria em `N` na placa.
- **Escrita inline da GPU sem a trava (`ungated_inline_writes`, `page_stamps.rs`).** A trava existe para decidir
  quem fica com os bytes, e numa página que nenhum cache vigia e nenhum produtor segura não há o que decidir. O espelho
  sem trava dos carimbos diz isso de cada página com o bit 62 (*fechada*): `Armed`, `Volatile` ou com qualquer byte de
  um produtor, inclusive as carimbadas ao lado dele, que por isso não têm o bit 63. Página sem o bit está *aberta*.
  1. **Quem grava** sobe a contagem `writing`, e só então confere: mapeamento, nenhuma reserva exclusiva ativa, todas
     as páginas abertas. Grava os bytes e publica na mesma ordem do item anterior, depois baixa a contagem. Se algo não
     confere, nada foi escrito e a escrita segue pela trava. Com a contagem alta **nunca** se toma a trava: o dono dela
     pode estar esperando justamente essa escrita.
  2. **Quem fecha uma página, troca um mapeamento ou faz uma reserva**, com a trava na mão, primeiro publica a mudança e
     depois espera a contagem chegar a zero, antes de ler bytes, entregar carimbos ou soltar a página física. O
     fechamento mora em `flush_dirty_page_stamps_into_mirror`, então toda transição do ledger passa por ele, com uma
     espera por operação e só quando alguma página aberta fechou.
  3. A época de uma página aberta pode ser mais nova no espelho que no ledger. O ledger a adota ao sincronizar, e ela
     nunca volta: dos dois números, fica o maior.
  4. As escritas sem trava têm o próprio par `begun`/`settled`, porque uma pode acabar no meio de outra. Os leitores veem
     as somas, e somas iguais (lendo `settled` antes de `begun`) provam que cada par está igual. O par fecha antes de a
     contagem baixar.
  5. Um lote com mais de `64 KiB` (`MAX_UNGATED_BYTES`) vai pela trava: quem fecha uma página nunca espera uma cópia longa.

  O modo exato é a chave desligada. `mem_diag` mostra `inline_ungated` e `inline_gated`. Sem descarte do `CpuWriteLog`,
  toda escrita vai pela trava, que é quem dá a ordem do log.

### 7.3 Comportamento no modo `exact` (oráculo) e contrato de Readback/Landing
- Antes de cada operação GPU que lê faixas de memória, o estágio `Back` drena o `CpuWriteLog`
  pendente de todos os escritores (`CpuCore` + `HleService`), atualiza `ContentEpoch` das faixas
  tocadas e reenvia os bytes do guest aos caches afetados (separando eventos de buffer e textura).
- **Ordem de escrita.** `WorkSeq` identifica uma submissão no trace v1. O Front pode emitir
  várias operações com esse valor. Na sequência ordenada do replay, distinguir as escritas
  pela posição `(WorkSeq, ordinal da operação)`, em ordem lexicográfica. Numerar uma vez
  antes de otimizar, independentemente da fragmentação do stream, da gravação Vulkan e de
  retries. A posição é interna e não muda o formato do trace. A fence prova conclusão, a
  geração identifica o arme. Nenhuma delas desempata escritas. Entre canais, respeitar
  dependências do guest. Se duas escritas aos mesmos bytes não tiverem ordem representável
  por essa posição, recusar o caso antes de modificar o ledger ou emitir a operação.
- **Readback por fatias.** O ticket registra o corte da captura e o `ContentEpoch` observado.
  Aceitar várias faixas. Se a captura ocorrer no meio de um submit, incluir o ordinal no
  corte. A extensão, o token, a cópia planejada e o histórico de pouso conservam a posição
  da escrita original. Para decidir se os bytes podem chegar à RAM, aplicar estas regras.
  1. Comparar a posição de cada extensão com as escritas vivas e já pousadas **nos mesmos
     bytes**. Excluir os trechos com escrita posterior e gravar a posição da extensão apenas
     onde houve cópia. O corte é um limite superior. Usá-lo como versão permite que A em
     `(5,1)` sobrescreva B em `(7,1)` se ambos foram capturados no fim de 7. O mesmo erro
     ocorre com A em `(7,1)` e B em `(7,2)` se a comparação descartar o ordinal.
     Preservar trechos disjuntos e contar exclusões por motivo (escrita GPU mais nova,
     pouso mais novo, dono inativo ou escrita CPU). Ver Vibeden `384a544d` e `07291c61`.
  2. Ao pousar, aplica os bytes **somente** nas sub-faixas que não receberam escrita CPU desde
     `guest_content_epoch` (evidência: `Vibeden f9d2d0c9`, `a44d2ad0`, `a86c1f8c`). O pouso de
     SSBO compara com a sombra do que foi enviado e grava só as palavras de 32 bits que a GPU mudou:
     as que ficam entre duas mudanças podem ter escrita da CPU posterior ao envio, e gravar o trecho
     inteiro as desfazia.
  3. Validar juntos ticket, faixas e tokens antes de alterar estado. Exigir cobertura
     inequívoca de cada byte solicitado pelo dono e geração capturados. Rejeitar lacunas,
     sobreposições nas faixas pedidas, domínio incorreto e tokens estranhos ou duplicados.
  4. Pouso sobe `ContentEpoch` pelo ponto único de escrita, mas o consumidor nunca reutiliza nem
     pula upload quando há produtor estrangeiro sobreposto ou cópia `Cache` ainda sem época enviada,
     reenviando somente as sub-faixas sem produtor ativo do dono; reenviar o recurso inteiro por
     cima de bytes da GPU ainda não pousados é o defeito que o §7.2 regra 2 já proíbe para a CPU.
- Se o guest lê pela CPU (via read-trap/callback) uma página `Producer`/`Landing`, o sistema espera
  o fence efetivo (`max(landing_fence, producer_fence_seq)`), baixa os bytes exatos da GPU para a RAM
  do guest aplicando o contrato de pouso seguro acima e atualiza a visibilidade para
  `GuestAuthoritative` (uma nova leitura em seguida resolve bytes, aguarda uma fence identificada
  ou devolve erro explícito, sem repetir indefinidamente a mesma trap).
- **Leitura de produtor pela CPU é a espera mais cara medida** (§8.5): no Ocarina, 98 leituras/s
  que forçam sincronização × 2,96 ms = 5,3 ms por quadro (0,9 ms de fila até o ponto de sync +
  2,0 ms de GPU do host). Regras: (a) a espera vai só até o último escritor da faixa
  (`guest_memory_writes` com teto `up_to`), nunca dreno; (b) `readback_eager=off|history` — faixa
  que a CPU leu em quadros anteriores tem a cópia de volta emitida junto com o trabalho que a
  produz, e essa submissão não fica retida em lote. A entrada é pelo histórico de leitura da faixa,
  nunca por tamanho ou jogo; `exact` = `off` (os bytes entregues são os mesmos, muda quando a cópia
  sai); (c) contadores por leitura que esperou, com fila e GPU separados; (d) a cópia pousa enquanto
  o `Back` escreve: cada escrita tem número próprio, que o índice conhece antes de o comando sair, e a
  cópia só pousa com o último número e se ninguém pousou antes algo do que ela traz.
- Aliasing (múltiplos `GpuVAddr` ou views de formatos/dimensões diferentes sobre o mesmo
  `GuestPAddr`) resolve sempre via verdade em `GuestPAddr` no modo `exact`.

### 7.4 Buffers, texturas e views sobre os mesmos bytes

**Contrato para os consumidores do ledger.** Na Fase 0 valem as recusas de §9. A integração
com caches reais começa com o primeiro consumidor. O Back é o único dono das decisões.
Buffer, texel buffer (textura sobre buffer), imagem e render target consultam a mesma
autoridade por intervalo físico no ledger. Cada cache mantém sua representação derivada.

**Antes de consumir um recurso**

1. Resolver as faixas virtuais na ordem de leitura (§7.1). Conservar deslocamentos, lacunas
   e identidade do espaço. Um índice por página só seleciona candidatos. Confirmar a
   interseção em bytes, inclusive entre tipos diferentes e entre views com handles distintos.
   Tratar regiões esparsas segundo a semântica conhecida do guest. Recusar a operação se
   essa semântica faltar.
2. Separar os bytes de origem da interpretação. Para buffers, considerar offset e tamanho.
   Para texel buffers, incluir formato e alinhamento da view. Para imagens, considerar
   formato, dimensões, amostras, aspecto, mip, camada, stride, layout e blocos físicos
   tocados. Swizzle de canais e demais parâmetros da view integram a chave que os consome.
   Recriar uma view invalida seus descritores dependentes mesmo quando os bytes coincidem.
3. Reutilizar somente se todas as dependências lidas continuarem válidas. Conferir mapeamento,
   cobertura inicializada, versão de conteúdo de cada faixa, produtor pendente, geração da
   representação e visibilidade para o próximo acesso. Um máximo de épocas só serve se provar
   a validade do conjunto inteiro. Ausência de notificação, endereço igual ou hash isolado
   não bastam. Um acerto de conteúdo ainda pode exigir uma barreira ou novo bind.
4. Para leitura com produtor estrangeiro, resolver o último escritor de cada intervalo.
   Em `exact`, pousar pela regra de §7.3 e reconstruir as partes necessárias. Uma transferência
   direta GPU → GPU só substitui esse caminho quando preservar os bytes observáveis pelo guest,
   suas dependências e o caminho de devolução. Revalidar após espera. Views incompatíveis
   exigem reinterpretação fiel dos bits, inclusive padding observável. Uma conversão de cores
   usada para apresentação não serve como cópia de memória.
5. Publicar uma escrita como produtora só nas faixas realmente definidas. Registrar a intenção
   durante a preparação. Os comandos seguintes do lote consultam as escritas provisórias
   em ordem, inclusive clears pendentes. Se uma leitura exigir pouso desse lote, submetê-lo
   antes da espera. Vincular as escritas à fence no submit e reverter as provisórias em caso
   de aborto anterior a ele. A conclusão física e a disponibilidade na RAM seguem separadas.
   Invalidar também as representações sobrepostas do outro cache. Se a cobertura da escrita
   for incerta, preservar o conteúdo prévio de todo o conjunto potencialmente afetado antes
   de executar. Só uma sobrescrita integral comprovada dispensa carregar os bytes antigos.

**Escritas parciais.** Um store da CPU de 4 bytes em um bloco de textura cujo restante
pertence à GPU exige preservar o resto do bloco. Em `exact`, pousar antes do store, aplicar
os 4 bytes e reconstruir o bloco a partir do resultado. Respeitar as unidades de compressão,
tiling e cópia do host. Ampliar a região de transferência exige recompor também os vizinhos
que ela cobre. Nunca arredondar a propriedade dos bytes para o tamanho da transferência.
Se o caminho de volta perder informação, conservar o original necessário ou recusar antes
da primeira escrita. A otimização por camada depende de prova de independência física.

#### 7.4.1 O que um acerto de cache permite economizar

O Back resolve os recursos necessários ao próximo comando. O Recorder decide o que ainda
precisa gravar no command buffer atual. Cada linha define uma decisão de reuso. A primeira
implementação pode tomá-las diretamente, sem criar um cache separado para cada uma.

| Resultado reaproveitado | O que precisa continuar igual | Trabalho que continua obrigatório |
| --- | --- | --- |
| Cópia em buffer ou imagem | Intervalos, representação e conteúdo válidos conforme §7.4 | Resolver produtores, acessos sobrepostos e visibilidade do uso atual |
| View ou sampler | Objeto vivo e interpretação da faixa ou parâmetros de amostragem | Atualizar texels alterados mesmo com a mesma view |
| Banco resolvido de texturas | Mesmo contexto de interpretação, entradas lidas e associações válidas a recursos e views | Preparar os recursos alcançáveis, incluindo aliases e escritas pendentes |
| Descritores Vulkan | Layout compatível, mesmos tipos, posições, recursos, gerações, offsets, faixas, samplers e layouts de imagem declarados | Garantir vida do conjunto e aplicar os offsets dinâmicos e binds exigidos pelo comando |

Um banco é o conjunto de referências de imagem e sampler resolvidas a partir das tabelas
do guest. Dois materiais podem usar o mesmo banco em ordens diferentes. Resolver cada
referência distinta uma vez é suficiente, mas a sequência de índices, duplicatas e entradas
nulas tipadas faz parte do resultado entregue ao shader. No FE, o Vibeden relatou um banco
de cerca de 1.250 texturas repetido em 84% dos draws (`100adbf5`). Em outra medição, o reuso
do banco chegou a 95–98% e o dos descritores a 45–60% (`ed9d6f66`). Medir os dois separadamente.

**Primeira implementação.** Resolver diretamente em `exact` no primeiro consumidor real.
Se o custo justificar, experimentar guardar só a última resolução por ponto de uso vivo,
com limite de memória e queda para a resolução direta. Gráficos e compute usam o mesmo
decodificador. A validação segue a ordem abaixo.

1. Drenar os registros de escrita na ordem de consumo (§7.3). Conferir canal, espaço com geração,
   tabelas ativas, bases, limites, mapeamentos e os valores que selecionam as entradas.
   Incluir dados indiretos. Se a GPU ainda os produz, seguir §8.1. Nunca decidir com a
   cópia antiga da RAM.
2. Conferir as palavras de descritor usadas e as gerações dos objetos resultantes. Um
   resumo por página só elimina a releitura se cobrir todos os escritores e a janela de
   observação. Em `Quiet`, rearmar antes de reler. Aplicar a regra de `Volatile` em §7.2.
   Na falta de prova, ler a entrada coerente e comparar seu valor ou resolver novamente.
   Se a indexação for dinâmica, cobrir todo o domínio alcançável. Validar os limites
   antes de dimensionar o trabalho. Nenhuma varredura global dos caches por draw.
3. Preparar os acessos atuais (§7.4), inclusive de um render target que mudou sem alteração
   na tabela. Se uma espera, remap ou recriação de view invalidar uma dependência durante a
   preparação, refazer a decisão afetada antes da emissão. Preservar referências antigas
   usadas por comandos gravados. Escrever uma nova versão do descritor se a anterior estiver
   em uso. O Recorder começa cada command buffer sem binds herdados (§8.2.1).

**Exemplo.** A CPU altera um texel, o sampler e a view continuam válidos. Atualizar o
conteúdo e garantir visibilidade pode bastar. Se o material troca dois índices, os texels
continuam válidos, mas a ordem entregue ao shader muda. Um novo command buffer exige
restabelecer o estado mesmo quando ambos os resultados ainda valem.

#### 7.4.2 Residência e descarte

**Alvo de Fase 2.** Rodar as cenas de referência em placa de 8 GB com a mesma imagem.
A capacidade nominal serve para escolher a máquina de teste. A decisão de alocar depende
do espaço disponível no heap que atenderá ao pedido. A pressão pode mudar o que fica
residente. Preservar os bytes válidos do guest e a qualidade escolhida, inclusive precisão
e resolução.

- **Contabilizar uma vez.** O Back conhece o conteúdo e decide o que pode sair. O backend
  Vulkan informa por valor o custo físico e o orçamento por heap (§8.1). Separar tamanho
  lógico do guest, bytes ocupados por recursos e blocos reservados pelo alocador. Distinguir
  buffers, staging, imagens escaladas e transcodificadas. Registrar a alocação e a liberação
  no dono, sem consultar o driver por draw. Cada bloco conta uma vez na reserva, mesmo
  subdividido entre imagens e buffers. Views e aliases da mesma alocação não multiplicam
  o débito. Recursos retidos até a fence e estoque livre no pool continuam na reserva.
  Só devolver memória ao heap reduz a reserva.
  Detectar débito duplicado e subtração inválida mesmo ao mudar os mips residentes (`834736d`).
- **Antes de crescer.** Reutilizar espaço compatível se houver. Para crescer, confrontar
  o custo adicional do bloco, incluindo folga de alocação, com o orçamento e uso estimados
  do heap, deixando a margem da política. Contar o crescimento ainda ausente da amostra
  uma única vez. Sem estimativa confiável, aplicar limite configurável à reserva. Registrar
  a fonte e o limite efetivo em ambos os casos. Espaço livre disperso pode ser insuficiente
  para uma única alocação.
- **Conter o pico de carga.** Na conversão de textura (p. ex. ASTC), considerar a coexistência
  da origem, destino, staging e temporários nos respectivos heaps, inclusive lotes em voo.
  Limitar trabalho simultâneo por bytes. Se necessário, fatiar onde o resultado for idêntico
  ou concluir um lote antes de admitir o próximo. Preservar espaço para a devolução de
  produtores (§7.3) quando ela for necessária para liberar memória.
- **Sob pressão.** Liberar estoque ocioso e começar pela cópia reconstruível menos
  recentemente usada entre as elegíveis. Contar uso por acerto de banco também. Reavaliar
  o pedido após cada recuperação, distinguindo espaço reutilizável de bloco devolvido.
  Esperar só uma condição que possa liberar espaço (§5.3). Se o pedido mínimo não couber,
  ou a alocação falhar sem progresso possível, devolver erro explícito com heap, pedido e
  orçamento. Desfazer reservas provisórias sem publicar recurso incompleto. Ajustar margem
  e prioridade por custo de reconstrução somente com evidência (§13.1).
- **Aposentar com segurança.** Remover do índice impede novas consultas. Um produtor
  conserva seus bytes até devolução ou substituição comprovada por faixa (§7.3). O Back
  retém recursos, views e descritores antes de publicar o pacote. Essa retenção acompanha
  o pacote até o Recorder e a gravação até o submit. Cancelamento ou aborto solta somente
  as referências daquele trabalho. Submit transfere a retenção para a fence do último
  uso em cada fila relevante. Reciclar somente após todas as retenções terminarem, com geração nova e
  conteúdo indefinido. Aplicar também a subalocações e fatias de staging. A idade em
  quadros serve para seleção de candidatos, nunca como prova de conclusão.

#### 7.4.3 Imagens que usam a mesma memória

Um jogo desenha numa imagem e depois usa os mesmos bytes como outra: lê com outro formato, copia um pedaço, desenha
por cima com outro tamanho. No console isso não custa nada. Aqui cada imagem tem sua cópia na placa, e passar pela
RAM do guest custa uma espera pela GPU, a volta dos bytes e, quase sempre, um novo envio. Era a causa da maioria dos
jogos abaixo de 10 FPS.

- **Quem deve os bytes.** Uma imagem desenhada é dona dos bytes que cobre até devolvê-los. Cada byte tem um dono só.
- **Peças na ordem da imagem.** `ResidentSurfaceKey::phys_ranges` guarda os pedaços físicos na ordem dos bytes da
  imagem, que não precisa ser a dos endereços. Só pedaços seguidos se juntam (`join_phys_ranges`). Ordenar por
  endereço gravaria os bytes no lugar errado ao devolver. Conjuntos de faixas de várias imagens continuam ordenados
  (`normalize_phys_ranges`).
- **Primeiro, usar a imagem como está.** Uma textura é lida direto da imagem desenhada quando os texels são os
  mesmos: um nível, uma camada, um pedaço, um cubo ou outro formato de mesmo tamanho (`resident_textures.rs`). Numa
  cadeia de níveis, cada um que nenhuma imagem tem como tal vem convertido da imagem que tem os bytes dele ou, se
  nenhuma tem, do guest, com profundidade ou estêncil conforme o que o shader lê.
- **Senão, converter na placa** (política `image_alias=gpu`; o modo exato é `land`, pela RAM). `HandOver`
  (`surface_bytes.rs`) decide sem tocar na GPU: um buffer faz o papel da memória das imagens envolvidas, um shader
  de compute leva os texels de cada dona para os bytes do guest e outro leva os bytes para a imagem nova. Vale para
  layouts, formatos, tamanhos e profundidade diferentes. Quando o plano não serve, o caminho é o `land`.
  - *Imagem nova desenhada:* passa a ser a dona. O que sobra das antigas em volta vira imagens de bytes puros, que
    continuam devendo. A RAM fica tão velha quanto estava. A troca de dona segue uma ordem só
    (`maxwell_3d_sink/hand_over.rs`): marcar as novas, ler da RAM o que elas não recebem das antigas, mandar o
    trabalho e só então liberar as antigas. Assim uma escrita da CPU no meio ou já está na RAM lida ou espera, e um
    erro deixa tudo com as antigas.
  - *Imagem nova coberta inteira pelo que a cria* (limpeza ou cópia total): nada é copiado. Cada antiga fica onde está e
    perde só as linhas que a nova cobriu (`owned_rows`, `try_trim_in_place`); a que perde todas sai. Marcar a nova e
    cortar as antigas é uma chamada só, com a trava na mão uma vez. Uma imagem cortada (`is_partial`) não serve mais como
    alvo nem como textura inteira: só responde pelas linhas que ainda tem. O resumo conta os cortes (`in_place_trims`).
  - *Textura lida:* recebe uma cópia convertida (`ConvertedLevel`), e a dona continua a mesma.
- **Contadores do resumo.** `[Stop] image_landings:` diz quem pediu os bytes, que imagens estavam lá e, entre
  parênteses, por que não deu para ficar na placa;
  `[Stop] image_hand_overs:` conta as entregas dentro da placa. É por aí que se começa quando um jogo está lento.
- **Buffers de texturas de buffer** ficam guardados pelo conteúdo entre draws; `[Stop] texel_buffers:` conta os
  reaproveitados e os enviados.
- **Alvos em camadas** (`target_layers.rs`): um programa que escolhe a camada de cada primitiva desenha numa imagem com
  todas as camadas. Os outros draws alcançam só a primeira. A troca de dona vale também entre ela e imagens de uma
  camada.
- **Cubos e linhas.** As camadas de uma imagem só são lidas como faces se ela é quadrada, tem amostra única e seis
  camadas ou mais (`may_be_cubes`); senão a textura vem convertida, nível por nível. O Vulkan não lê uma imagem 2D como
  1D, então uma textura de uma dimensão também é uma cópia convertida.

#### 7.4.4 O que fica na placa entre um comando e outro

Cada volta à RAM do guest espera a GPU terminar tudo. Estes são os contratos que evitam as voltas sem mudar os bytes:

- **Janelas de buffer** (`ssbo_cache.rs`). Um buffer do guest é ligado como parte de uma janela maior, reaproveitada
  por outros. Ela tem sempre o tamanho que o jogo declarou para o buffer, até onde há memória mapeada, mesmo sob uma
  imagem desenhada, que então volta à RAM. **Depois** desse tamanho, acaba na última página antes de uma imagem
  desenhada. `WindowEnd` guarda por que ela acabou ali: uma janela cortada não serve a um buffer maior, e o motivo é
  conferido de novo quando o mapeamento muda. Se a placa devia bytes dali, eles voltam à RAM e a janela é planejada de
  novo antes de entrar no cache; fora dele, quem escreve espera a GPU. Páginas que uma imagem tomou depois e que nenhuma
  ligação pediu ficam de fora (`LeftOutPages`) até alguém pedir.
- **Dona dos bytes, não das páginas.** Uma janela é dona exatamente do que o programa escreveu. O resto da página é
  da RAM e continua sendo conferido. A memória é avisada de cada byte novo (`mark_gpu_image_producer_ranges`), mesmo
  numa página que a janela já tinha; `advance_gpu_image_producer_work_seq` só serve para bytes já marcados. O que a
  CPU escreve por cima vale até outro buffer escrever ali depois.
- **Janela que perdeu a memória** (mapeamento desfeito, imagem que não voltou) sai do cache na hora, e a próxima
  ligação cria outra. O buffer antigo espera em `owing` até as escritas dele chegarem à RAM.
- **Clear cheio em cima de um buffer** (`DirtySsboIndex::take_overwritten`). Um clear que escreve todos os bytes de uma página
  encerra o que o buffer devia ali, sem trazer nada: a imagem é a dona seguinte e devolve essa memória inteira. Vale só para
  páginas inteiras onde os texels não deixam buraco (`ResidentSurfaceKey::filled`), e nunca para um buffer que um comando
  posterior também escreve. O que a CPU escreveu por cima dele ainda vai para a RAM. Até a imagem pousar, a janela guarda
  bytes que a RAM não tem; o pouso sempre muda a época das páginas, e ela é relida. Entre largar
  o buffer e marcar a imagem nada protege essas páginas: a CPU que lê ali nesse instante, sem esperar pelo clear, vê bytes
  velhos. Trocar a dona numa só tomada da trava fecharia isso.
- **Janela sob uma sobra de imagem.** Com `image_to_buffer=forget`, a procura larga a sobra **antes** de conferir as páginas
  (`GpuMemoryBus::forget_leftovers`), e a janela volta a valer. No modo exato a imagem pousa e a janela é relida.
- **Leituras em curso** (`pending_reads.rs`). Um programa que escreve espera, por barreira, quem ainda lê os mesmos
  bytes, inclusive cópias antecipadas. Quem só depende de escritas de outros programas não espera na CPU.
- **Texturas e imagens de buffer** (`texel_windows.rs`) e **vértices capturados** (`captures.rs`, *transform
  feedback*) ficam no buffer da janela: o próximo programa ou draw lê dali.
- **Ponteiros vindos de tabela** (`pointer_tables.rs`): o programa recebe a memória que a tabela alcança como um só
  buffer. Distância negativa é recusada. Ponteiro nulo escrito é descartado, como no console.
- **Texturas esparsas** (`texture_watch.rs`): o que não está mapeado lê zero. Mapear mais memória, e não só tirar,
  refaz a textura.
- **Banco de texturas** (`bindless_heap.rs`, `heap_surfaces.rs`): só as posições sobre memória que mudou de dona são
  procuradas de novo. Uma posição sobre um pedaço de imagem desenhada fica vazia e guardada em `covered`; volta a
  ser resolvida quando a imagem sai dali ou o mapeamento muda.
- **Cópias para a CPU** (`cpu_copies.rs`, política `readback_eager`): o que a CPU já leu antes é copiado para a RAM
  logo depois de escrito, e a leitura espera só essa cópia.
- **Memória de envio** (`upload_arena.rs`): cresce em pedaços de `8 MiB` conforme o lote pede. Começar em `128 MiB`
  por lote ocupava 1,1 GB no *Tomodachi Life* desde o primeiro quadro.
- **Relógio da GPU:** `CNTPCT × 32`, ou seja, `614,4 MHz` no Switch 1 e `1 GHz` no Switch 2. Com a unidade errada,
  *Tears of the Kingdom* e *Tomodachi Life* mediam quadros mais caros do que eram e se travavam em 20 FPS.

---

## 8. Contrato de GPU, Shaders, Desempenho Estrutural e Apresentação

### 8.1 Pipeline GPU em 3 estágios (mesmo rodando em 1 thread no modo `exact`)
Lição direta do `Vibeden`: quando Puller, caches e gravação Vulkan compartilham ponteiros e
estado mutável, paralelizar depois exige remendos pesados (`LendDraw`, `render_view.h`,
`RenderMarks`). No `VibeRden`, o pipeline já nasce com **3 estágios e fronteiras por valor**,
executando como **3 chamadas diretas na mesma thread no modo `exact`** (zero fila, zero latência),
e permitindo inserir anéis SPSC depois sem reescrever os estágios:

```text
  [1. Front — Decodificação]          viberden-gpu-core
    GPFIFO + Puller + Macros + Registradores 3D (dirty bitmasks) + TuringMmeSharedContext
    → somente leitura de RAM (`GpuMemoryReader`), nunca escreve RAM nem aterrissa superfícies
    → emite `BackOp` por valor (`DrawBase` + delta, `InlineCbufBatch`, `ComputeMacro` com snapshot)
               │ (`BackOpSink`: chamada direta em `exact`; lotes reciclados em canal limitado)
               ▼
  [2. Back — Coerência & Recursos]    viberden-memory-model + caches físicos + Compute/2D
    Drena `CpuWriteLog`; executa `InlineCbufBatch`/DMA/I2M/Compute/2D/3D, caches, coerência e syncpoints
    → instala `DrawBase` incondicionalmente na chegada por canal; decide uploads, downloads e barreiras
    → emite pacotes `WorkerMsg` por valor contendo `Handle<Domain>` + parâmetros copiados
               │ (chamada direta em `exact`; canal limitado em `split`)
               ▼
  [3. Recorder — Gravação Vulkan]     viberden-gpu-vk (`ash` direto)
    Consome `RenderPacket` sem consultar caches nem travar mutex
    → DONO ÚNICO do estado do `VkCommandBuffer` (reset automático a cada begin/submit)
    → lookup direto em tabela contígua `Handle → VkObject`
    → grava `VkCommandBuffer`, submete com timeline semaphore (`GpuFenceSeq`), alimenta GC
```

**Contrato de `GpuOp` / `RenderPacket` (o que precisa existir antes de qualquer split):**
- Além de `reads`, `bound_attachments` e `actually_written_attachments`, todo `GpuOp` declara
  **`guest_memory_writes`**: as faixas da RAM do guest que a operação escreve pela GPU ou pelo
  emulador (relatório de query, release de semaphore/QMD, DMA, inline-to-memory, WFI). É o que
  permite a quem vem depois esperar só "até o último escritor desta faixa" em vez de um dreno.
  O `Back` valida que todo attachment escrito está vinculado e dirige abertura/fechamento de render
  passes diretamente pelas decisões do `PassTracker` (contando cada causa de fechamento uma única
  vez), mantendo pass compatível aberto quando um upload anterior ainda válido é reutilizado com
  prova de mesmo recurso, offset, tamanho, segmentos físicos validados e bytes idênticos.
- **O `Recorder` nunca lê RAM do guest.** Operando cujo valor depende de bytes que a GPU ainda vai
  escrever (tabela de handles, lista indireta, contagem) viaja como **operando tardio** no
  `RenderPacket` e é resolvido na gravação, a partir do recurso da GPU. Evidência: `Vibeden
  fd9ab264`, `3b5f8030`, `493421cb` (o Back tinha de "emprestar" o draw e esperar o render para
  ler a tabela: 27 esperas/s no FE).
- **Invariância de fragmentação do `Front`:** o mesmo stream de comandos entregue palavra a
  palavra ou em rajada produz a mesma sequência de `GpuOp` (teste obrigatório). Evidência:
  `Vibeden 9fca3e8f` (rajada escrita antes das palavras avulsas anteriores), `8dcbeb8d` (fim de
  laço instanciado desenhando de novo).
- **Laço de realimentação nos dois sentidos:** draw que amostra um attachment ligado **encerra** o
  pass se esse attachment foi escrito desde a abertura (cor e depth), e pode preservar o pass se houve
  apenas carga e o acesso for legal no layout atual. O sentido "não encerra" é o `27d5598`; o sentido "encerra" faltava para cor e deu
  leitura não ordenada — a AMD devolveu 0 em blocos de 64×64 (`Vibeden 10145453`, Bananza).
  São três riscos, cada um com contador próprio de fim de pass: draw que amostra alvo que o pass já
  escreveu; draw que escreve alvo que um draw anterior do mesmo pass amostrou; e clear depois de
  draws, que ganha pass próprio (`Longshot/gpu/vk/vk_draw.cpp:8245-8250, 8303-8307, 8342-8344`).
  Amostragem e escrita no mesmo draw seguem a regra de auto-realimentação abaixo.
- **Render enable (`RENDER_ENABLE_MODE`/`OVERRIDE`).** O `Front` avalia a condição quando o modo é
  escrito, como o hardware, e não a cada draw. Draw e clear desligados continuam movendo registradores e
  o contador de instâncias, só não pintam. A leitura do relatório segue a regra de posição do §5.3.
- **Contador de amostras do teste de profundidade (`zpass_counter.rs`, `zpass_reports.rs`).** O guest lê
  um contador que cresce; uma query Vulkan mede um trecho dentro de um render pass. O razão guarda
  trechos, zeragens e relatórios na ordem do stream e soma quando a GPU conclui. O relatório pousa
  depois: a página fica registrada como escrita pela GPU, e quem a lê espera o valor. Query sem draw
  conta zero; qualquer outro erro do Vulkan sobe em vez de virar zero amostras. Contador que nada
  incrementa ainda entrega relatório com horário, para o guest não esperar para sempre, e entra em
  `uncounted_reports`, fora dos erros de GPU.
- **Todo relatório da 3D passa pelo sink (`write_report`).** O de valor já conhecido (payload, horário,
  contador sem implementação) é escrito na hora, **salvo** se a página já tem contagem pendente: aí espera
  junto. Escrever direto pousaria a página e pararia a CPU até a GPU concluir (medido no FE: `7,5` mil
  pousos em `20 s`, contra `~50`).
- **Página de relatório não tem `VkBuffer`:** os bytes só existem no razão. Por isso a janela de SSBO só
  deixa de pousar uma página quando o registro pendente é do **próprio** `content_id`; página escrita por
  outra janela, por uma superfície ou por relatório pousa antes do uso (`owns_va`,
  `retain_pages_not_owned_by`).
- **Fatia de volume block-linear (`BlockLinearRuns`).** Um bloco guarda as fatias em sequência, então a
  fatia sozinha é uma lista de trechos com as outras no meio. A faixa física de um alvo exclui as vizinhas;
  fatia em trechos demais passa pela memória do guest em vez de residir na GPU.
- **Alvos que dividem memória** só recusam o draw se ele usa os dois: o jogo deixa ligados os alvos de
  outra passada, e o hardware não toca no que o fragment não escreve.

**Acessos usados pelo Back (§7.4).** Preservar no Front as faixas e a natureza do
acesso. No Back, resolver também a interseção física e o intervalo de aspectos, mips e
camadas que o shader pode acessar. Uma view dinâmica sem limite conhecido cobre todos
os sub-recursos possíveis. Para cada conflito de leitura/escrita ou escrita/escrita,
verificar ordem, visibilidade e layouts exigidos. Mesmo draw com auto-realimentação
exige suporte Vulkan válido ou caminho equivalente. Encerrar o pass sozinho não resolve
esse caso. Começar com granularidade de imagem inteira. Se a independência for incerta,
sincronizar conservadoramente e contar o motivo. Recusar os aliases ainda sem suporte. Não criar listas por draw para a análise detalhada antes de medir.

### 8.2 Costuras anti-remendo (Dia 1) vs Lições de desempenho pós-trace

Para não violar `PRINCIPLES.md` (*"teto medido antes de arquitetar"* e *"caminho `exact` primeiro"*),
as lições do `Vibeden` são divididas em dois grupos:

#### 8.2.1 Invariantes de corretude e costuras estruturais (fixados no dia 1)
São baratos de fixar do zero, não inflam o modo `exact` e impedem que o desenho futuro precise de
remendos estruturais:

| Dor histórica (evidência no Vibeden) | Regra estrutural fixa no VibeRden (dia 1) |
| --- | --- |
| `OnCPUWrite` bloqueando em mutex de cache; buffer write travando `texture_cache` (`2524207`) | **CPU nunca trava mutex de cache GPU.** `PageLedger` com máquina de estados e *quiet state* + `CpuWriteLog` SPSC por `WriterId` (`CpuCore` ≠ `HleService`) separando invalidação de buffer e imagem. |
| `GpuSplit` / `RenderThread` exigindo `LendDraw` e `render_view.h` de 240 KB | Fronteira `Front → Back → Recorder` trafega apenas `GpuOp` e `RenderPacket` por valor com `Handle<Domain>` (8 B `Copy`). `Recorder` nunca enxerga caches nem lê RAM do guest. |
| Estado de VB/bindings dessincronizando após submit → device loss no AMD (`b8cd8bf`, `VUID-04007`) | **`Recorder` é o único dono do estado gravado no `VkCommandBuffer`.** Toda abertura de command buffer zera automaticamente o estado vinculado e re-emite binds ativos; replay em CI roda com `VK_LAYER_KHRONOS_validation`. |
| Atalho em `FillDynamic` (`45e54ea`) e endereços de VB poluindo `PipelineKey` (`6542c702`) | Chave de pipeline derivada por **função pura sobre estado completo** (sem endereços de VB); otimização incremental só com `verify`. |
| Variantes de pipeline órfãs fora do cache em disco → Ocarina caindo a 9 FPS no AMD (`4bba193`) | **Zero variante de pipeline fora do cache persistente.** Toda variante (incluindo prepass/estado dinâmico) entra pela mesma chave serializável em disco. |
| 36k fins de render pass/s por sampling de depth apenas ligado (`27d5598`) e falta de quebra em cor (`10145453`) | Todo `GpuOp` declara separadamente `reads`, `bound_attachments`, **`actually_written_attachments`** e **`guest_memory_writes`**. Realimentação nos dois sentidos (cor e depth): encerra se escrito, mantém se apenas carregado. |
| Explosão de `VkRenderPass`/`VkFramebuffer` e semáforos binários soltos | **Baseline Vulkan 1.3:** `VK_KHR_dynamic_rendering`, `VK_EXT_extended_dynamic_state` e `VK_KHR_timeline_semaphore` (1:1 com `GpuFenceSeq`). |
| Relatórios de query de 16 B cortando página e occlusion em clear (`09210ad4`, `577b4656`) | `QueryCache` marca cobertura exata em bytes (16 B completos) e nunca inicia occlusion query em `loadOp = CLEAR` adiado. |
| Divergência entre decodificadores de TIC/TSC (`c8953647`) | Um único decodificador puro de TIC/TSC em `viberden-gpu-core` compartilhado por gráficos, compute e caches. |
| Cache de shaders quebrando ao mudar política, lowering Ampere→Maxwell ou bug SPIR-V CAS (`7b3e333a`) | IR única no superconjunto Ampere; chave inclui `translate_policy_bits` + `translator_revision`; `spirv-val` obrigatório nos testes de `viberden-shader` **mais teste estrutural do emissor** (o laço CAS que travou a AMD era SPIR-V válido; o validador só pegaria a metade `f16x2`). |
| Defeitos que só aparecem no segundo fabricante (`b8cd8bf`, `45e54ea`, `10145453`, `7b3e333a`, `09210ad4`, `c097ae75`) | **Dois fabricantes reais como porta de promoção:** padrão novo e caminho rápido só são promovidos depois de replay dos traces de referência com Validation Layers em NVIDIA **e** AMD. Lavapipe na nuvem serve para regressão lógica, não substitui esta porta. |
| Checagem de driver sempre falsa (`014b1226`), bloqueio largo (`f202e816`) e workaround por hipótese (`b52c9919` → `f96f1bfd`) | **Tabela única de quirks de driver como dados** em `viberden-gpu-vk`: `DriverVersion` tipado por fabricante, predicado mínimo, evidência, e uma linha de log por quirk dizendo aplicado/não aplicado com a versão decodificada. A tabela é consumida por uma **função pura `DeviceFacts → DevicePolicy`**, testada na nuvem contra dispositivos inventados; a chave é o `driverID` quando a causa é código do driver e o fabricante só quando é hardware, sempre com limite de versão (`Longshot/gpu/vk/device_policy.h:1-20`, `Longshot/docs/dev/reference/architecture.md:523-535`). |
| Decodificador de textura herdado sem oráculo: o `Longshot` registra que o ASTC do `suyu` erra em alguns blocos (`Longshot/tests/test_astc_decoder_gpu.py:2-5`; relato dele, não reproduzido) | Decodificação ASTC (CPU e compute) é conferida bloco a bloco contra vetores do `astcenc` commitados como dado; o caminho em compute roda o mesmo vetor no replay em lavapipe. |
| Capacidade fixa pequena caindo em silêncio no caminho lento (`83daebea`, `fc32159d`, `493421cb`; `e7713307` → `346935d1`) | Toda recusa por capacidade conta **por motivo** e guarda *high-water*; capacidades vivem num só lugar, com o trace e a medida que as fixaram. |
| Telemetria interferindo na medida (`LendReason::Diagnostic`) | Telemetria em níveis (`Off \| Frame \| Zone`) que **nunca altera o caminho de execução**; ferramentas intrusivas marcam a rodada como não-benchmark. |
| Ausência de `VK_FORMAT_D24_UNORM_S8_UINT` em AMD RDNA e `nnan`/reassociação do LLPC (medido na RX 9070 XT) | Z24 sem D24 nativo usa `D32_SFLOAT_S8_UINT` com quantização UNORM24 exata no `FragDepth` (`OpDecorate NoContraction` contra `reassoc`), `clear`/upload/readback biunívocos, `depthBiasEnable` emulado via `VK_EXT_depth_bias_control` (`UNORM`, `9bd936a`) com fallback para `vkCmdSetDepthBias` sob `EarlyZPreserved` quando a extensão está ausente (`2a8dc38`, mantendo falha fechada em `Exact`) e log `[VkDepthFallback]`; guardas de `NaN` em `viberden-shader` (`F2I`, `ALPHA_TEST`, quantização) usam inspeção bitwise IEEE-754 imune a `nnan`. |

#### 8.2.2 Lições de desempenho do `Vibeden` a re-medir nos primeiros traces reais (NÃO antecipar na Fase 0/1)
Nenhuma destas técnicas entra por padrão antes de trace real + medição de teto na arquitetura do
`VibeRden` (no `Vibeden`, até tamanhos como `UniformPool` 2048 → 8192 voltaram no mesmo dia por
estourar o L2 em `e7713307` → `346935d1`):

- **Tamanhos de tabelas e pacotes para L1D/L2** (`55fcfdf` encolheu `PostedSlot` de 25 KiB para
  1,4 KiB no L2 de 512 KiB do Zen 3; memos L1D de `3546580`, `b79ebac`; `const assert` numérico
  fino e tamanhos de `UniformPool` só após perfilar os traces reais).
- **Estruturas de aceleração de memória e contêineres:** bitmap resumo de 2 níveis (`41a5b1c`),
  `RangeSet` plano e `SmallVec` (`fd5128a4`, `588bab99`), bit-mixing específico para endereços
  alinhados a 256 B (`77c0ca4`), `#[repr(align(64))]` seletivo em linhas cross-thread quentes.
- **Sobreposição e agrupamento de submissão/readback:** flush no meio do stream desacoplado de
  `WorkSeq` (`b79ebac`), readbacks/snapshots em lote (`41a5b1c`), `AsyncVkFreeQueue` (`90891fe1`),
  compactação de spans de queries com 1 barreira por pacote (`949b82ff`) e leitura de resultado de
  query pós-`GpuFenceSeq` sem `WAIT_BIT` (`c097ae75` — *grau: hipótese — não medido*).
- **Extensões opcionais e micro-otimizações:** `VK_EXT_graphics_pipeline_library` (GPL),
  deduplicação de `vkCmdSetVertexInputEXT` (`6542c702`), `CNTPCT` por multiplicação `u128` sem
  divisão (`77575a5d`), arenas lineares customizadas por quadro (no `exact`, evitar alocações
  óbvias sem otimizar prematuramente).

### 8.3 Pipeline de Shaders (`viberden-shader`)
```text
  [Maxwell Bytecode (Switch 1)] ──┐
                                  ├──► [IR Ampere (superconjunto, SSA puro)] ──► [Passes] ──► [SPIR-V]
  [Ampere/NX2 Bytecode (Switch 2)]┘                                                              │
                                                                                                 ▼
                                                                             [viberden-gpu-vk: VkPipeline]
```
- **100% `#![forbid(unsafe_code)]`** da decodificação até a geração de palavras `u32` SPIR-V.
- **Bindless e recursos dinâmicos como cidadãos de 1ª classe (reserva de modelo na IR):**
  - A IR e o modelo de recursos já reservam lugar para **ponteiros dinâmicos coalescidos com
    bounds reais** (`VK_KHR_buffer_device_address` / `VK_EXT_descriptor_indexing` no Vulkan 1.3+),
    **descritores bindless carregados de buffer ou memória (incluindo `clamp`/`select`/`phi` de
    handle)**, **estágios mesh/task** e **descritores nulos tipados**.
  - **Banco de texturas (`BINDLESS_HEAP_*`, `ir/mod.rs`):** handle que não se rastreia até uma palavra de
    constante vira acesso ao banco quando `DeviceCaps::supports_bindless_texture_heap`; sem ele, erro
    explícito. Conjunto `1`: binding `0` com `4096` amostradores, `1..=7` com `32768` imagens por tipo de
    alvo e `8` com a posição de cada slot do pool do guest. Posição sem textura válida lê zero, como um
    TIC de outro tipo. Alvo multiamostrado ou de buffer por ali é recusado. Pipeline que não usa o banco
    não paga nada.
  - **Zero teto fixo arbitrário silencioso** (ex.: 16 slots estáticos quebrando ponteiros fora de
    ordem na RE Engine / PRAGMATA — relato de sessão local no `Vibeden`, 2026-12-09): limites reais
    de hardware são escalados ou contados/logados, nunca truncados ou zerados em silêncio.
  - **Shader que segue ponteiro (culling dirigido pela GPU) lê por uma tabela de páginas na GPU.**
    Três regras tiradas do `Longshot`: ponteiro que não cai em nenhum buffer ligado **nunca lê 0
    em silêncio** (devolver 0 apagou toda a vegetação) e acesso que cruza página de 4 KiB vai ao
    caminho de falta
    (`Longshot/gpu/vk/eden/shader_recompiler/backend/spirv/spirv_emit_context.cpp:1139-1141, 1205-1207`); mudança na tabela é operação ordenada dentro da submissão — escrita imediata
    perdeu o device em ~1 de 5 partidas (`Longshot/gpu/vk/vk_memory.cpp:621-626`).
- **Invariante de complexidade nos passes de IR + watchdog barato:**
  - Toda análise/walk sobre grafo SSA (`Phi`, `Select`, rastreamento de handle ou ponteiro) exige
    **memoização explícita (cache positivo e negativo)** e orçamento de nós visitados, nunca
    descendo em condições irrelevantes (ex.: condição `U1` de `Select`) — elimina explosões
    exponenciais $O(2^N)$ que se disfarçam de deadlock de semáforo/GPU (12–82 s travados em
    `texture_pass.cpp` no PRAGMATA — relato de sessão local no `Vibeden`, 2026-12-09).
  - **Watchdog barato por passe de tradução:** qualquer passe que exceder ~200 ms loga
    imediatamente `(shader_hash, pass_name, elapsed_ms, ir_nodes)` — mata horas de investigação de
    "hang fantasma".
- **Chave de cache por conteúdo + revisão explícita (`[B1]`):**
  `ShaderCacheKey = Hash(bytecode_bytes, guest_stage_and_header, translate_policy_bits, unknown_opcode_policy, translator_revision, device_caps, stage_and_abi_flags)`.
  `TRANSLATOR_REVISION` sobe em **toda** mudança no SPIR-V emitido para qualquer shader já aceito
  (nunca "uma vez por wave"): o corpus dourado de shaders sintéticos commitado falha se o SPIR-V de
  alguma entrada mudar sem a revisão subir. **Toda** escolha que afeta o módulo SPIR-V emitido entra
  explicitamente na chave: `mandated_early_z`, controles de FP/denorm/arredondamento, estratégia de
  endereçamento de memória global, versão da ABI de bindings/push constants, parâmetros de estágio
  (`color_output_types`, `alpha_test`, `lower_left_frag_coord_height_bits`,
  `quantize_frag_depth_unorm24`, `fixed_state_point_size`, `viewport_swizzle`,
  `convert_depth_mode_minus_one_to_one`) e os bits de capacidade do dispositivo derivados de
  `Maxwell3dDeviceLimits` que alteram o lowering (`DeviceCaps`, como atômicos `f32`/`i64` e
  emulação `D24 → D32`). Trocar qualquer política ou capacidade nunca reutiliza entrada antiga
  silenciosamente.
- **Falha fechada e visível:** instrução desconhecida ou bit não modelado gera erro explícito e
  contador (no `exact` recusa; mitigação com aviso só se declarada em política).
- **Mesh e task (`mesh.rs`, `emit_mesh.rs`).** Os programas vêm ligados aos slots de vértice e de
  tesselação; só `SET_MESH_CONTROL` e os registradores de mesh dizem o que são, e o slot de geometria traz
  apenas o cabeçalho das saídas por primitiva. Esse estado é gravado entre o cabeçalho e o código, então
  todo cache por bytes do programa continua válido. A contagem do draw é de grupos, e a que passa do
  limite do aparelho é recusada com erro. O programa do guest
  vira função comum, e a entrada espera o grupo inteiro antes de copiar as regiões para as saídas.
- **Estrutura do fluxo (`structurize.rs`).** Sai da árvore de dominadores, sem copiar código: o bloco a que
  vários caminhos chegam fica logo depois do trecho que o domina, e quem sai de vários trechos de uma vez
  grava o destino numa variável de rota. Laço com mais de uma entrada ganha um cabeçalho próprio. A identidade de um bloco inclui só as barreiras `B0..B15` que algum caminho
  ainda espera (`barriers.rs`): levar barreira morta duplicava o código comum, e uma votação passava a contar
  só parte das threads. O destino de cada `BSYNC` vem só dos `BSSY` que chegam até ele, porque o programa reusa os
  números: juntar todos os `BSSY` do mesmo número mantinha viva a barreira de outro trecho, e no *Ocarina* as
  plantas sumiam por um quadro. O salto para si mesmo que o compilador põe no fim encerra o programa.
- **Contas exatas.** Toda operação de ponto flutuante sai com `NoContraction`: o arredondamento de `FMUL`
  seguido de `FADD` é visível no guest.
- **Textura lida como imagem e como lista no mesmo programa:** quem não diz a camada lê a primeira, com a
  mesma vista de lista para os dois (`read_first_layer_of_arrays`).
- **Constante lida em posição calculada** declara os 64 KiB do hardware, e o descritor cobre só o que o
  guest ligou. Depois disso lê-se zero, como no Tegra; host sem `robustBufferAccess2` recebe zeros até o
  tamanho declarado, e o que não liga 64 KiB é recusado na abertura. O teto antigo de 16 KiB apagava a cor
  das folhas do Ocarina.
- **Profundidade e último estágio antes do rasterizador:** a conversão da faixa `-1..1` para `0..1` fica no
  último programa que escreve a posição (vértice, tesselação ou geometria), nunca sempre no de vértice.
- **Geometria *pass-through* (`passthrough.rs`):** o cabeçalho manda o hardware copiar os vértices do estágio
  anterior, menos as palavras da máscara de omissão. O tradutor escreve essa cópia, uma por viewport da
  máscara. Se algum caminho do programa acaba sem gravar a máscara, vale o viewport 0. Outro tipo de primitiva
  que não o do draw é recusado.
- **Programa de geometria que não emite nada:** o pipeline sai sem o programa de fragmento
  (`nothing_is_emitted`, `ResourceInfo::emits_vertices`). O driver AMD `32.0.32029` compila esse fragmento
  para nada e reusa o resultado no pipeline seguinte com o mesmo programa, que deixa de desenhar.
- **Teste de shader em placa real não pode confiar no cache do driver**, que vale por nome de executável e
  sobrevive à recompilação: o programa do teste muda a cada rodada, ou o cache responde por ele.
- **Cache de pipelines salvo durante a partida (`pipeline_cache_saver.rs`):** a cada 30 s, numa thread
  própria, se algo novo foi compilado. Salvar só no fim perdia tudo quando a sessão não terminava limpa.
- **Compilação fora do caminho do quadro:** quando habilitada por política, o `Shader Compile Pool`
  recebe `(ShaderCacheKey, SnapshotImutável)` e devolve o SPIR-V / pipeline compilado sem tocar
  estado mutável da GPU.

#### 8.3.1 Plano determinístico de bindings (`DescriptorSet 0`), Push Constant ABI e contrato de memória global (`[B2]`)

Este contrato fecha as fronteiras entre `viberden-shader` (Camada 1), `viberden-gpu-core` (Camada 1)
e `viberden-gpu-vk` (Camada 2) antes da implementação de `LDG`/`STG`/`ATOM`/`RED`, recursos de
storage e extensões de amostragem (Wave 22B/22C).

##### 1. Plano determinístico de binding de recursos (`DescriptorSet 0`)
- **Motivação:** o esquema legado em `crates/viberden-shader/src/contract.rs` (`STAGE_BINDING_STRIDE = 128`,
  `TEXTURE_2D_BINDING_BASE = 32`) reserva apenas 96 slots de textura por estágio antes de colidir
  silenciosamente com o estágio seguinte (`rank >= 96` invade `stage + 1`), não reserva faixas para
  `SSBO` nem `StorageImage` e não valida colisões de forma fail-closed.
- **Fonte única de verdade:** `viberden-shader::contract` define uma tabela explícita e
  determinística de bindings em `DescriptorSet 0` compartilhada pelo emissor SPIR-V, pela criação de
  `VkDescriptorSetLayout` (`viberden-gpu-vk`) e pelo preenchimento de `vkUpdateDescriptorSets`.
- **Estrutura de cada entrada do plano:**
  - `class`: `Ubo` (`VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`), `Ssbo`
    (`VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`), `CombinedImageSampler`
    (`VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER`) ou `StorageImage`
    (`VK_DESCRIPTOR_TYPE_STORAGE_IMAGE`);
  - `stage`: `ShaderStage` (`Vertex..=Mesh`, 8 estágios);
  - `logical_index`: índice lógico dentro da classe/estágio (`cbuf_index` em `0..18`, índice de SSBO
    resolvido, rank de textura ou imagem de storage);
  - `range`: faixa em bytes (`max_byte_offset` para UBO ou intervalo resolvido para SSBO);
  - `vk_descriptor_type`: tipo de descritor Vulkan correspondente;
  - `access`: `ReadOnly` ou `ReadWrite` (governa a decoração `NonWritable` no SPIR-V e as máscaras
    de acesso / `guest_memory_writes` no backend).
- **Particionamento sem colisão e limites duros por estágio (`STAGE_BINDING_STRIDE = 256`):**

  | Classe | Faixa relativa no estágio | Limite duro / estágio | `VkDescriptorType` |
  | --- | --- | --- | --- |
  | `Ubo` | `0..32` | `18` (slots `cbuf` Maxwell) | `UNIFORM_BUFFER` |
  | `Ssbo` | `32..96` | `64` | `STORAGE_BUFFER` |
  | `CombinedImageSampler` | `96..224` | `128` | `COMBINED_IMAGE_SAMPLER` |
  | `StorageImage` | `224..256` | `32` | `STORAGE_IMAGE` |

  `binding = stage.as_u8() * 256 + class_base + logical_index`. O plano carrega versão explícita
  **`BINDING_PLAN_VERSION`** (integrante de `ShaderCacheKey` e `PipelineKey`). Qualquer colisão de
  índice, estouro do limite duro por estágio ou divergência entre `ResourceInfo` e o plano **falha
  fechado** com erro explícito e contador (zero truncamento silencioso). A inclusão futura de novas
  classes de descritor (`UniformTexelBuffer`, `StorageTexelBuffer` ou arrays *bindless*) exige
  incremento explícito de `BINDING_PLAN_VERSION` quando alterar o particionamento.
- **Identidade de layout vs. conteúdo:** a identidade do `VkDescriptorSetLayout` (conjunto ordenado
  de `(binding, vk_descriptor_type, stage_flags)`) faz parte da chave de pipeline (`PipelineKey`),
  enquanto o conteúdo e a geração dos recursos (`Handle<Buffer>`, `Handle<Image>`, endereços do
  guest, `MappingEpoch`) ficam **fora** da chave de pipeline e alimentam apenas
  `vkUpdateDescriptorSets`.

##### 2. Push Constant ABI (teto estrito de 128 B)
- **Teto garantido pelo Vulkan 1.3:** o bloco de push constants é limitado estritamente a
  **`MAX_PUSH_CONSTANT_BYTES = 128`** (mínimo obrigatório da especificação Vulkan; nunca assumir
  256 B).
- **Tabela versionada em `viberden-shader::contract`:** offsets e tamanhos são declarados numa
  tabela versionada (`PUSH_CONSTANT_ABI_VERSION`, que integra `ShaderCacheKey`), com alinhamento
  escalar natural (`u32`/`f32` em 4 B, `vec2` em 8 B, `vec4` em 16 B), tamanho total múltiplo de 4 B
  e `stage_flags` restritos aos estágios consumidores.
- **Reserva sob demanda:** apenas campos com consumidor ativo implementado ocupam bytes no bloco
  (ex.: altura de viewport para `WINDOW_ORIGIN::LowerLeft`, `alpha_ref` para `ALPHA_TEST` quando
  dinamizado); campos especulativos não reservam espaço. Exceder 128 B falha fechado na validação da
  ABI.
- **Campo atual (`GRAPHICS_PUSH_CONSTANTS`):** `DRAW_INSTANCE_OFFSET_PUSH_CONSTANT` (`u32`, offset
  `0`, só `VERTEX`), presente apenas em pipelines cujo vertex shader lê `SysVal::InstanceIndex`. O
  `firstInstance` do Vulkan leva base + contagem de draws `Subsequent` (é o que os atributos
  instanciados precisam); o guest só deve ver a contagem, daí
  `(InstanceIndex - BaseInstance) + draw_instance_offset`.

##### 3. Modelo de memória global (`LDG`/`STG`/`ATOM`/`RED`) — Modelo `(a)` (SSBO por faixa resolvida)
- **Resolução estática de faixa (Modelo `(a)`):** acessos globais (`LDG`, `STG`, `ATOM`, `RED`) são
  traduzidos para `SSBO` sobre faixas conhecidas resolvidas via rastreamento de `cbuf`/endereço base
  + offset na IR (respeitando memoização e orçamento de nós de §8.3). Qualquer endereço global não
  resolvível falha fechado com erro explícito — é **proibido** fazer cast de VA bruto do guest
  diretamente para `VK_KHR_buffer_device_address` físico do host, preservando o cache descartável de
  host e o isolamento de memória.
- **Ponteiros dinâmicos (caminho futuro):** caso um workload real exija ponteiros dinâmicos não
  resolvíveis por `cbuf`, ativa-se exclusivamente o modelo de tabela de páginas na GPU descrito em
  §8.3 (falta explícita em cruzamento de página de 4 KiB e atualização ordenada da tabela na
  submissão), nunca leitura silenciosa de zero nem BDA bruto.
- **Ponteiros tirados de uma tabela (`PointerTable`, `lower_ptr_table.rs`, `pointer_tables.rs`; só
  Maxwell).** Quando o programa carrega o endereço de uma tabela em memória com índice de execução (o caso
  real é zerar as contagens de desenhos indiretos), o host lê a tabela ao preparar o draw, liga como **um**
  buffer a memória que vai do menor ao maior ponteiro mapeado e entrega ao programa, num segundo buffer, onde
  ele começa. O programa compara em 64 bits o endereço que calculou com esse início; fora dali a escrita cai e
  a leitura dá zero. A tabela tem de estar num buffer com descritor da NVN (o tamanho dela vem dali, teto de
  64 KiB) e os ponteiros têm de caber em `MAX_SSBO_BIND_RANGE`; senão o draw é recusado com o motivo. A
  tabela é lida de novo a cada uso, uma vez por estágio, para que as duas ligações falem da mesma memória.
- **Origem de um ponteiro (`sum_origin`, `lower_ptr_array.rs`, `lower_ptr_select.rs`).** Numa soma com
  vários termos vindos de constantes, o ponteiro é o que outro acesso já usa como endereço; se nenhum ou mais
  de um serve, vale o que não está no banco de constantes do compilador; se ainda há dúvida, a soma fica sem
  origem, porque um palpite contaminaria as seguintes. Além do ponteiro direto em `c[banco][offset]`:
  entrada de tabela apontada por constante (relida a cada draw), array de ponteiros com índice de execução
  (todos os elementos alcançáveis ligados como um array de descritores, índice não uniforme) e escolha entre
  dois ponteiros por condição (os dois ligados).
- **Responsabilidades de resolução, tempo de vida, ordenação e publicação:**
  1. **Resolução `(guest_va, range, epoch)` e sub-alinhamento (`minStorageBufferOffsetAlignment`):**
     `viberden-gpu-core` produz os descritores lógicos do draw/dispatch; o backend (`viberden-gpu-vk`,
     fora do `Recorder`) resolve `(guest_va, range, MappingEpoch)` em `Handle<Buffer>` + offset no
     cache de buffers sob coerência do `PageLedger`. Como endereços globais vindos de `cbuf` podem ter
     alinhamento arbitrário e o Vulkan exige `offset % minStorageBufferOffsetAlignment == 0`, o
     backend adota o alinhamento efetivo potência de 2 **`align = max(device.minStorageBufferOffsetAlignment, 16)`**
     (uniformizando AMD `4` B e NVIDIA `16` B no mesmo `16` B mínimo, até `256` B) e vincula o `SSBO`
     na base alinhada para baixo **`aligned_base = guest_va & !(align - 1)`**, enquanto o **shader
     calcula o deslocamento sub-alinhado `sub_offset = low_u32(cbuf_addr) & (align - 1)`** diretamente
     a partir do endereço carregado do `cbuf` e o soma ao offset do acesso — consumindo **0 bytes** de
     push constants (evitando estourar o teto de 128 B com 64 SSBOs). O alinhamento efetivo
     (`ssbo_offset_align_log2` / `align_mask`) integra `DeviceCaps` e `ShaderCacheKey`, e qualquer
     alteração dessa regra incrementa `BINDING_PLAN_VERSION` / `PUSH_CONSTANT_ABI_VERSION`.
  2. **Faixa lógica vs. faixa física, proteção do prefixo `[0 .. sub_offset)` e política OOB (`#249 [B1]`, `#253`, `VK_EXT_robustness2`):**
     quando o `cbuf`/descritor fornece um par explícito `(addr, logical_size)`, o tamanho físico do
     binding é **`physical_range = sub_offset.checked_add(logical_size)`** (soma verificada, validada
     contra o backing mapeado do guest e contra `MAX_SSBO_BIND_RANGE = 16 MiB` — jamais `range = size`
     sozinho, que cortaria offsets válidos em `addr % align != 0`); no writeback de `ReadWrite`, o
     backend grava de volta na RAM do guest **apenas os spans alterados dentro de `&bytes[sub_offset..]`
     relativos ao snapshot enviado** (writeback por diff, preservando escritas concorrentes da CPU
     em bytes não tocados pela GPU — escritas simultâneas de CPU e GPU no mesmo byte continuam sendo
     corrida do guest — e nunca sobrescrevendo o prefixo `[aligned_base .. guest_va)`). Quando o
     `cbuf` traz apenas um ponteiro bruto sem tamanho explícito, o backend resolve a **faixa contígua
     mapeada** contendo `aligned_base` até `MAX_SSBO_BIND_RANGE = 16 MiB`, distinguindo **estouro do
     teto de `16 MiB`** (`maxwell3d_ssbo_exceeds_16mib_cap` + contador observável
     `ssbo_bind_range_cap_hits` / log `[VkSsboCap]` quando memória mapeada continua além de `16 MiB`)
     de OOB real (`UnmappedGpuVa`). Hoje `viberden-gpu-vk` implementa o caminho de sondagem contígua
     de ponteiro bruto. Buffers do mesmo comando que se sobrepõem dividem um só buffer do host quando
     algum é escrito (`SsboRangeOwner::SharedGroup`); a recusa `maxwell3d_ssbo_overlapping_writable_alias`
     fica para a união maior que `16 MiB` e para o buffer em cima de uma imagem do mesmo programa, com um
     dos dois escrito. O repasse de pares explícitos `(addr, logical_size)`
     pelo sink fica planejado para quando metadados de descritor/API fornecerem limites explícitos.
     Buffer com ponteiro nulo ou que começa em endereço não mapeado é ligado a zeros e contado
     (`unmapped_ssbo_bindings`): o programa declara todo buffer que alcança, mesmo atrás de desvio não
     tomado, e o hardware só olha o endereço quando o usa. Faixa explícita que cruza página não mapeada
     **falha fechado** antes do draw. Em tempo de execução no shader, além do gate obrigatório
     **`VK_EXT_robustness2` (`robustBufferAccess2 = true`)** (verificado na RX 9070 XT com `4` B e na
     RTX 5060 Ti com `1` B; falha fechada se ausente), **todo acesso `LDG`/`STG`/`ATOM`/`ATOM.CAS`/`RED`
     valida a largura completa sem wrap antes de qualquer lane** via `OpArrayLength` (core SPIR-V 1.0,
     0 bytes de push constants): `eff = byte_offset + sub_off`, exigindo
     **`eff >= sub_off && width <= physical_bytes && eff <= physical_bytes - width`** (com `width = 1`
     para `U8`/`S8`, `2` para `U16`/`S16`, `4` para `B32`, `8` para `64-bit` e `16` para `128-bit`),
     protegendo tanto o prefixo `[0 .. sub_off)` contra offsets negativos quanto o limite superior em
     acessos decompostos `64`/`128` bits (leitura/atômico OOB retorna `0`; escrita/`RED` OOB é
     descartada integralmente), acompanhado de **`ssbo_conservative_dirty_bytes`** por draw/sessão.
     **Fim da janela:** quando o descritor declara um tamanho plausível ao lado do ponteiro, a janela
     acaba nele (`ssbo_size`, regra de `Vibeden storage_buffer_size.h`); até o fim do heap, vizinhos se
     juntavam numa faixa que cobria uma imagem do mesmo dispatch. No Switch 2 o banco 0 guarda
     endereço e tamanho em 16 bytes, mas só nos programas com descritores: um kernel de biblioteca de compute tem ali os
     próprios argumentos, e a palavra seguinte a um endereço pode ser outro endereço (`driver_bank.rs`).
     **Janela trocada durante a preparação:** se o guest mapeia mais memória ou uma união pede um buffer
     maior, o buffer solto vive até o próximo comando e o dispatch que o citava é resolvido de novo.
     Abrir espaço nunca tira do cache uma janela do comando atual.
     **Janelas sobrepostas entre comandos:** quando um shader que escreve pede uma janela ainda não
     guardada, o cache a une às vizinhas que ela cobre, num buffer só de até `64 MiB`
     (`plan_join`, `ssbo_cache.rs`). Sem isso, cada escrita obrigava a ler as outras janelas de volta.
     Janelas só de leitura não são unidas, e cada ligação ao shader continua limitada a `16 MiB`.
  3. **Tempo de vida do buffer de host:** o rastreador de submissão de `viberden-gpu-vk` retém
     posse/referência do `VkBuffer` e de sua alocação até a conclusão do `GpuFenceSeq` associado na
     timeline semaphore, impedindo liberação ou reuso enquanto o `VkCommandBuffer` estiver em voo.
     Bytes postos no anel de upload e as cópias que os leem são gravados no mesmo passo: uma submissão
     entre os dois deixaria a cópia num lote posterior, lendo um anel já reciclado. Cópias do mesmo lote
     que escrevem os mesmos bytes ganham barreira entre si.
  4. **Ordenação GPU (`VkMemoryBarrier2`):** antes de draws/dispatches que acessam `SSBO`, o
     `Recorder` emite `VkMemoryBarrier2` com `stageMask` e `accessMask` explícitos
     (`SHADER_STORAGE_READ_BIT`, `SHADER_STORAGE_WRITE_BIT` e `TRANSFER_*` em fronteiras de
     upload/readback), sob verificação contínua de `SYNCHRONIZATION_VALIDATION` (§8.4).
  5. **Registro e publicação de escritas (marcação conservadora):** todo draw/dispatch contendo `STG`,
     `ATOM` ou `RED` registra em `GpuOp::guest_memory_writes` (§8.2.1) de forma **conservadora** a
     faixa vinculada inteira de cada binding `ReadWrite` (alinhada a páginas de 4 KiB, já que sob o
     Modelo `(a)` o emissor não conhece o sub-intervalo dinâmico exato escrito por cada thread),
     publicando-a para: (i) o próximo leitor GPU (barreiras RAW/WAW/WAR e invalidação de visões
     dependentes), (ii) coerência/readback de CPU (`PageLedger` marca as páginas como sujas na GPU para
     readback antes da leitura pela CPU) e (iii) replay `.vrtrace` (que grava apenas entradas do guest
     e reexecuta deterministicamente resolução, barreiras e publicação de escritas).
- **Invariante de `RED`:** `RED` (redução atômica sem valor de retorno) é **efeito colateral
  observável obrigatório** mesmo sem resultado SSA — nunca é removido por DCE na IR, exige binding
  `ReadWrite`, registra escrita em `guest_memory_writes` e participa das regras de ordenação e
  `early_z`/`discard`.
- **Reversibilidade / critérios de saída do Modelo `(a)`:** o Modelo `(a)` será considerado
  insuficiente — acionando a implementação da tabela de páginas dinâmica de §8.3 — se um título-alvo
  real demonstrar: (i) *pointer chasing* / endereços globais carregados dinamicamente da própria
  memória global (não rastreáveis a `cbuf`), (ii) explosão de variantes de `VkDescriptorSetLayout`
  medida em trace real causada por variação de slots de SSBO por draw/dispatch, ou (iii) readback
  conservador medido via `ssbo_conservative_dirty_bytes` acima de `4 MiB` por quadro em cena de
  referência.

##### 4. Critérios de aceitação AMD LLPC vs. NVIDIA (Wave 22B/22C)
- **`RED.ADD.F32` / `ATOM.F32`:** exigem gate explícito em `shaderBufferFloat32AtomicAdd`
  (`VK_EXT_shader_atomic_float`); se ausente no dispositivo, **falha fechada** — proibido emular
  silenciosamente com laço CAS (lição do travamento AMD em `7b3e333a`, §8.2.1).
- **Atômicos de 64 bits (`ATOM.*.64` / `RED.*.64`):** exigem gate explícito em
  `shaderBufferInt64Atomics`; falha fechada se ausente.
- **`BAR` vs. `MEMBAR`:** semântica estritamente distinta — `BAR` traduz para barreira de execução e
  memória de workgroup (`OpControlBarrier`), enquanto `MEMBAR` traduz apenas para barreira de
  memória no escopo adequado (`OpMemoryBarrier`), sem confundir ou fundir os dois.
- **`mandated_early_z`:** validado de forma isolada e em matriz cruzada com `RED`/`STG`/`ATOM`,
  `discard`, `sample_mask` e escrita de `FragDepth` — incluindo a interação explícita com
  `emulated_d24_via_d32` (`quantize_frag_depth_unorm24` emite `DepthReplacing`, proibido junto de
  `EarlyFragmentTests` por `VUID-StandaloneSpirv-EarlyFragmentTests-04650`). Regra normativa:
  `viberden-shader` permanece **estritamente fail-closed** quando `mandated_early_z` combina com
  `FragDepth`/`DepthReplacing` (protegendo escrita genuína de `omap_depth` pelo guest); no backend
  Vulkan (`resolve_pipeline_depth_contract`), quando `emulated_d24_via_d32` está ativo e
  `mandated_early_z == true`, a quantização sintética `quantize_frag_depth_unorm24` do host é omitida
  com registro observável (`[VkDepthFallback] logical=D24UnormS8Uint physical=D32_SFLOAT_S8_UINT
  reason=mandated_early_z_omits_frag_depth_quantization` + contador dedicado), preservando
  `EarlyFragmentTests` real em hardware AMD (validado ao vivo na RX 9070 XT em `amberlith` `stencil`
  `56/56` PASS).
- **`TEXS` com coordenadas não normalizadas:** emulado no shader via divisão por `textureSize`
  (`coord / vecN(textureSize(...))`), sem habilitar `VkSamplerCreateInfo::unnormalizedCoordinates`.
- **`TLD4` (gather com offset):** valida offsets constantes contra `minTexelGatherOffset` e
  `maxTexelGatherOffset` de `Maxwell3dDeviceLimits`, falhando fechado quando fora dos limites do
  dispositivo.

### 8.4 Apresentação e Vídeo (Backpressure garantido)
- Serviços `vi` (Switch 1) e `vi2` (Switch 2) gerenciam a fila de buffers de exibição como
  contrato de backpressure: um buffer entregue pelo guest só é sinalizado como livre para reuso
  depois que o apresentador Vulkan terminou de lê-lo (`GpuFenceSeq` concluído ou cópia concluída).
  O pacote pré-gravado (`PresentPacket`) transporta apenas a intenção de apresentação; a posse dos
  slots vive na execução (`PresentSlotQueue` / `PresentLifecycleTracker`, iniciando com 1 slot em
  `exact`), reservando o slot antes do submit, vinculando `(slot_id, generation, FrameId,
  GpuFenceSeq)` ao sucesso do submit e liberando-o ao guest apenas com prova da fence de leitura
  (aborto pré-submit devolve a reserva; erro pós-submit mantém a retenção até conclusão ou
  recuperação explícita).
- **`DequeueBuffer` de um buffer que ainda vai à tela** não espera dentro do serviço: a resposta fica retida e só quem chamou dorme
  (`svc/reply_delay.rs`), até o quadro sair ou 5 s. Antes o kernel inteiro esperava junto, 10 a 28 ms por quadro no OnePlus 7.
  Um save state espera os quadros em voo, porque o arquivo não diz quem dormia por eles.
- **O quadro só aparece depois de desenhado.** O guest entrega até quatro fences por quadro e todas são
  esperadas enquanto a GPU trabalha, por mais que demore (um quadro com muitos pipelines novos leva
  segundos). Se uma não chega em 5 s sem trabalho nenhum, o quadro aparece mesmo assim, com o erro
  `present_fence_not_reached` dizendo qual syncpoint, o valor pedido e o alcançado.
- **Quem conta um syncpoint são os comandos.** `INCREMENT_VALUE` em `SUBMIT_GPFIFO` só declara quantos
  incrementos os comandos farão: sobe o valor prometido (`max`), nunca o alcançado (`min`). Submissão sem
  comandos entra na fila atrás das anteriores. O driver do Switch 2 é que incrementa por conta própria.
  Contar duas vezes adiantava todas as esperas e mostrava quadros vazios (*Pokémon Shield*).
- O mesmo contrato vale para o vídeo (§8.4.1): memória de bitstream e frames decodificados nunca são
  liberados ao guest enquanto o decodificador ou compositor ainda os lê.
- **Abstração mínima de destino (`PresentTarget`):**
  - `WindowSurface(NativeWindowHandle)` — swapchain Vulkan na janela/slot do frontend;
  - `HeadlessTarget` (prefere `VK_EXT_headless_surface` onde exposto — ex.: Mesa/llvmpipe na nuvem
    — e faz fallback no Windows para uma janela Win32 oculta, sem borda e Per-Monitor-V2 DPI-aware
    sobre `VK_KHR_win32_surface` em drivers físicos NVIDIA/AMD, registrando `surface=<extensão>` no
    log) — replay `.vrtrace`, testes na nuvem e screenshots determinísticos.
- **Negociação de superfície, filtragem e referência de saída:**
  - O formato lógico RGBA8 do guest é separado do par negociado da superfície WSI: o apresentador
    prefere `R8G8B8A8_UNORM`, faz fallback para `B8G8R8A8_UNORM` e exige `SRGB_NONLINEAR` em ambos,
    demandando apenas `TRANSFER_DST` na swapchain e validando as capabilities de formato da operação
    escolhida antes da gravação.
  - O filtro espacial efetivo (`PresentFilterMode`) trafega por valor no `PresentPacket`
    (`bilinear` → `LINEAR`, `nearest` → `NEAREST`; modos sem implementação falham fechado). O
    apresentador grava sempre na imagem intermediária (`TRANSFER_DST | TRANSFER_SRC`) no formato e
    tamanho negociados — usando cópia direta apenas com formato e extensão idênticos, ou blit para
    mudança de canais e escala (isolando sub-retângulo em imagem auxiliar antes do filtro linear
    para impedir vazamento de texels externos).
  - A partir da imagem intermediária sincronizada saem uma cópia idêntica para a swapchain e outra
    para staging (com sincronização explícita de reuso do buffer e visibilidade host). O digest
    `XXH3-128` e as dimensões do frame são calculados sobre linhas compactas em RGBA8 canônico
    (normalizando `BGRA8` em CPU) e identificados no log como referência **pré-WSI** (não verifica
    o compositor do sistema operacional).
  - Na suíte Vulkan e no replay com validação, as Validation Layers habilitam explicitamente
    `SYNCHRONIZATION_VALIDATION` via `VkValidationFeaturesEXT` e falham fechado se ausente.

#### 8.4.1 Vídeo (NVDEC/VIC no Switch 1, `INativeVideoCodec` no Switch 2)

`viberden-video-core` (Camada 1) tem a sessão, as filas, as imagens e as fences; `viberden-video-dec` (Camada 2)
decodifica com FFmpeg (`libavcodec` + `libdav1d`, `docs/tools.md` §8). A sessão é uma máquina de estados pura: quem chama aplica
os incrementos de syncpoint e as escritas que ela devolve. No caminho de referência (`video_decode=call`) a decodificação é
síncrona, no passo de IPC que escreve a memória do guest, e segura a trava do kernel (`PendingVideo::execute` recebe `&mut
KernelState`).

Com `video_decode=ahead` (o que um jogo roda) as chamadas só enfileiram, como no console (`video_ahead.rs`): uma thread
decodifica até 4 quadros à frente e outra converte, escreve a imagem na memória do guest por uma visão própria (`VideoFrameSink`)
e avança o syncpoint. Nenhuma pega a trava do kernel; o evento de entrada livre e os canais da GPU parados numa fence de vídeo
ficam para a próxima passada do relógio (`VideoWait::poll_ahead`). `Flush`, `Stop` e `Finalize` esperam as duas devolverem o que têm
(`VideoCell::quiesce`, um quadro no máximo), então nada de antes delas é publicado depois. Erro de decodificação sai na chamada
seguinte. Só com `cpu_threading=multicore`. Ocarina, abertura e título na RTX 5060 Ti: de 28–38 para 60 FPS.

No Switch 1 o mesmo modo tira da chamada o `Submit` do NVDEC e do VIC (`nvdrv/host1x_ahead.rs`): a chamada confere os comandos,
entrega os valores das fences e volta; uma thread executa os `Submit` de todos os canais na ordem do jogo e alcança as fences,
também quando um comando falha (contado em `nvdec_errors`/`vic_errors`) ou o canal fechou antes. Só com a GPU em thread própria
(`gpu_threading=split`). Um save state espera a fila esvaziar (`stand_still`). Dentro da chamada, a decodificação segurava o núcleo
do guest metade do tempo no OnePlus 7, e o filme de abertura de *Link's Awakening* travava: as threads dele dividem esse núcleo,
e uma fila de 128 mensagens do jogo enchia. Medido: trava em 2 de 2 com `call`, toca em 5 de 5 com `ahead`.

As regras nasceram de defeitos que o `Vibeden` corrigiu um codec e um jogo por vez (`21064159`, `db1bbf87`, `e75ce0c2`,
`141643e8`, `1207e2b7`, `8a5a9c61`, `e8674d5d`):

- Fence só nasce com caminho real de conclusão. `Stop` e `Finalize` alcançam todas as que foram entregues.
- Devolver uma imagem que o decodificador já tem devolve a fence que ela tem, sem valor novo. Devolver com a sessão
  parada, ou depois do fim do fluxo sem nada na fila, conclui na hora. Nenhuma variável de ambiente muda isso.
- Imagem cuja fence de devolução ainda não passou nunca é escrita: a sessão espera. Nenhum prazo vira "escreve assim mesmo".
- `Flush` descarta entrada e quadros prontos e devolve ao decodificador as imagens que o cliente não buscou.
- O fim do fluxo vai na última imagem de verdade. As filas têm limite, e fila cheia devolve `Busy`.

O FFmpeg fixado não traz HEVC nem MPEG-4 Parte 2.

### 8.5 Carga e gargalos medidos no `Vibeden` (entrada do desenho, não meta)

**Fonte e grau.** Pacote `2026-12-09/vibeden-logs-20261209-012844.zip` da branch `logs` do
`Vibeden`; rodadas `20261209-012249` (Ocarina), `-010552` (FE) e `-011415` (Bananza), lidas com
`tools/perf-report/perf_report.py` (janela de 20 s) e nos blocos `EDEN_BACK_THREAD_STATS` (um bloco
de 4 s por rodada, que pode ser outro trecho dela: vale a razão entre linhas, não o produto com a
tabela por quadro). Máquina: Ryzen 7 5700X + RTX 5060 Ti (610.88), perfil `medio`,
`render_thread=on`. **Ressalva:** build `da30d06` *with local changes* — hash do cabeçalho do log,
que não resolve no `dev` remoto, com árvore suja recompilada entre rodadas. Dimensiona classes de
custo, não compara braços nem antecipa otimizações na Fase 0. N = 1 por jogo nas tabelas; nas
repetições do dia, Ocarina 52,8–55,7 FPS com um ponto em 40,7 e FE 53,2–53,5 com um em 38,9.
*Grau:* os números desta seção e as citações a `Longshot/...` (`80945b4`) são relato de revisão
externa (repositório `Longshot` e branch `logs` não montados neste ambiente; os fatos de
`Vibeden/src/` e `Vibeden/docs/reference/host-*` foram reconferidos localmente). Nada aqui foi
medido no `VibeRden`.

| Por quadro (ms de trabalho da thread mais ocupada do grupo) | Ocarina | FE | Bananza |
| --- | --- | --- | --- |
| FPS (mediana do quadro) | 55,5 (17,9 ms) | 53,2 (18,8 ms) | 47,8 (20,9 ms) |
| Draws | 2.637 | 3.747 | 7.692 |
| Decodificação (`front`) | 11,2 | 10,7 | 8,7 |
| Coerência e recursos (`back`) — µs por draw | 16,2 — 6,54 | 15,5 — 4,18 | 16,2 — 2,20 |
| Gravação Vulkan (`render`) + espera ativa | 8,1 + 44% do tempo | 8,0 + 33% | 9,1 + 39% |
| Thread principal do jogo | 14,8 | 14,7 | 4,9 |
| `front` parado esperando o `back` | 5,3 | 0,0 | 2,0 a 7,9 ¹ |
| `front` parado esperando o guest | 0,5 | 8,1 | 0,8 |

¹ O resumo dá 2,0 ms; a linha por chamador do mesmo log soma 380 ms/s (corte de lista 282 + lista
escrita pela GPU 99). As duas contas não fecham; fica a faixa.

| Por segundo | Ocarina | FE | Bananza |
| --- | --- | --- | --- |
| Draws / dispatches de compute | 143.681 / 7.823 | 169.726 / 10.916 | 367.678 / 624 |
| Bindings de uniform / de storage | 405.181 / 321.656 | 1.001.525 / 155.093 | 577.155 / 124.193 |
| Relatórios de contador | 129.235 | 213 | 195 |
| Submissões ao host / `WaitForIdle` | 1.217 / 5.689 | 1.633 / 5.765 | 1.609 / 3.658 |
| Leituras da CPU que forçam sync × custo | 98 × 2,96 ms | 51 × 1,76 ms | 56 × 0,47 ms |
| Imagens criadas / destruídas | 83 / 58 | 0 / 0 | 0 / 0 |
| SVCs | 185.569 | 32.623 | 67.768 |
| Escritas pelo callback lento / que alcançam cache | 1,46 M / 50.048 | 2,42 M / 9.808 | 2,44 M / 704 |

**O que limita cada jogo** (leitura das tabelas; *hipótese* até repetir com árvore limpa):
- **Ocarina:** vazão do `back` mais idas e voltas à GPU — leitura de produtor (5,3 ms/quadro,
  §7.3) e acquires de semaphore no stream que drenam (118–139/s, 230–274 ms/s).
- **FE:** a thread principal do jogo (o `front` passa 8,1 ms por quadro sem comando para ler); o
  `Vibeden` atribui a código JIT, SVC e wake de workers (§5.3).
- **Bananza:** listas de comando escritas pela GPU (25 mil entradas/s caem em corte; ~2 drenos por
  quadro a ~2,9 ms pela linha por chamador) mais a vazão do `back`.
- Nos três o `back` serial trabalha 15,5–16,2 ms por quadro: uma thread no teto.

**Regras fixadas agora** (baratas, não mudam o `exact`):
1. **Orçamento por operação é número da âncora.** A 60 FPS o Bananza dá 16,67 ms ÷ 7.692 =
   2,17 µs por draw a cada estágio serial, e o `back` do `Vibeden` gasta 2,20. A âncora de cada
   cena (`docs/status.md` §3) carrega µs por draw por estágio, não só FPS.
2. **O livro-razão do quadro fecha.** No nível `Frame`, o tempo de cada estágio sai dividido por
   causa, e `unattributed` é categoria com teto. No resumo do `Vibeden`, 74–80% do tempo de parede
   do `back` cai em "other busy" (não atribuído), e os piores quadros (57–166 ms) saem com 0
   pipelines compilados e ≤ 1,3 ms de upload de imagem — cauda sem dono.
3. **Tudo que para ou corta conta por motivo:** submissão ao host, fim de pass, corte de lista,
   espera do `Front`, leitura de produtor, espera na trava de compilação do JIT. Submissão ao host
   só por motivo nomeado (fence com waiter, leitura de volta, present, pressão de memória): o
   `Vibeden` faz ~22–34 por quadro; o `Longshot` reporta 6 para ~2.190 draws
   (`Longshot/docs/dev/reference/parallel-replay.md:10-11`).
4. **Nenhuma thread da sessão faz espera ativa por padrão.** Giro é política com orçamento no log
   (a `render` do `Vibeden` gira 33–44% do tempo).
5. **Acquire no stream nunca vira dreno** (soma-se às regras de §5.3). Liberador já decodificado →
   aresta de dependência (`DepTicket`) até o `WorkSeq` dele; liberador ainda não visto → o canal
   suspende numa condição nomeada (release naquele endereço) e o `Front` segue nos outros canais.
   Tipo de acquire não suportado é lacuna contada.
6. **Palavra de lista escrita pela GPU tem duas classes.** Parâmetro de chamada de forma conhecida
   (contagem, base, instância) viaja como operando tardio/indireto (§8.1), sem espera; palavra que
   muda a decodificação é espera nomeada no produtor, com leitura de volta adiantada por histórico
   (`readback_eager`, §7.3). A recusa de carregar conta por motivo.

**Candidatos a decidir no primeiro trace pesado** (cada um nasce com chave, `verify` e contador):
- **Lastro de buffer na GPU (D5).** No Vibeden, buffers e staging ocuparam cerca de
  3,8–6,7 ms/quadro do Back. No FE houve até um milhão de bindings de uniform por segundo
  para 81–111 MiB/s copiados. Medir separadamente custo de decidir, transferir e esperar.
  O pacote já carrega handle e offset. Manter essa fronteira nas alternativas.
  - **Referência.** Copiar no consumo os bytes necessários, com faixa imutável para
    cada versão ainda em uso. Em C1, dois draws sintéticos com dados comprovadamente
    idênticos podem usar o mesmo upload. O teste de referência força a cópia.
  - **Primeiro experimento se a cópia limitar.** Espelhar páginas, atualizando só intervalos
    alterados conforme §7.4. Conferir a versão em cada consumo. Duas leituras no mesmo
    `GpuSubmit` podem ter uma escrita entre elas. Enquanto A estiver retida, usar outra
    faixa ou concluir o uso de A. Se ainda não houver fence, submeter antes de esperar.
    O teste é A → escrita → B, com o primeiro draw ainda lendo A e o segundo lendo B.
    Medir também o pico de versões retidas.
  - **Importação direta opcional.** Só avaliar `VK_EXT_external_memory_host` se houver
    ganho plausível depois de medir tráfego e tempo de GPU. Exigir alinhamento, vida e
    estabilidade dos bytes até a última leitura. Sem essa prova, usar a referência.
- **Relatórios de contador em tempo constante:** o Ocarina emite 129 mil por segundo. Um destino por arranjo
  contíguo e uma cópia por fence (soma-se a `949b82ff`, §8.2.2).
- **Reciclagem de imagens.** O Vibeden registrou 83 criações e 58 destruições/s no
  Ocarina. Distinguir alvos transitórios de cópias expulsas e reconstruídas (§13.1).
  Testar um pool limitado só se a alocação for cara. Exigir compatibilidade de criação
  e memória, incluindo formato, dimensões, mips, camadas, amostras, tiling, uso e flags.
  Aplicar §7.4.2 e contar o pool no orçamento. Sob pressão, liberar o estoque ocioso.
- **Unidade de passagem entre estágios:** 167–377 mil pacotes por segundo, com o anel de 256
  chegando a 229–255. Bloco de arena por lote em vez de pacote por draw.
- **Espera na compilação do JIT:** a trava de compilação soma 10,2 s (Ocarina) e 3,2 s (Bananza)
  de espera na sessão. Cache persistente de tradução fica aberto (§12).

### 8.6 Costuras de Qualidade de Vida (Compilação em Background, Upscaling Temporal e Frame Generation)

Estes recursos **não são implementados na Fase 0/1** (`PRINCIPLES.md`: abrir o jogo em `exact`
primeiro), mas suas **costuras estruturais baratas** ficam reservadas desde cedo para entrarem na
Fase 2/3 sem cirurgia no núcleo nem `if` por jogo:

#### 8.6.1 Compilação de shaders/pipelines em background sem perder desempenho (todos os jogos)
Referência de estudo (implementação no `VibeRden` 100% *clean-room* em Rust — **sem** portar código
de `xFritchx/src/video_core/nx2_precompile.{h,cpp}`, que carregam termos adicionais GPLv3 §7 em
`LICENSES/Fritchii-Additional-Terms.txt`): `xFritchx/src/video_core/renderer_vulkan/vk_pipeline_cache.cpp:1924-2050`,
`xFritchx/src/video_core/renderer_vulkan/vk_precompiled_kept.h` e `xFritchx/src/video_core/nx2_precompile.h`:
- **Estratégia geral proposta, a medir sem receita externa.**
  1. **Isolamento de CPU e prioridade (`QuietPrebuild`):** workers de compilação em background
     nascem pelo ponto único de threads (§5.3) em **prioridade `idle`**, afinidade **fora dos
     núcleos das threads quentes da GPU/CPU** (E-cores em CPUs híbridas; fora do CCX quente), com
     concorrência limitada (~1/4 dos núcleos, 1–6 threads) e teto de pipelines pré-construídos
     proporcional à RAM (lá: RAM física total ÷ 16 a ~0,45 MB por pipeline, entre 500 e 6.000).
     No `xFritchx` isso ainda é experimento desligado por padrão (`EDEN_NX2_EXP5`), justificado
     pelo Ocarina a 49 FPS em vez de 60 durante os 45–80 s de compilação em background
     (`vk_pipeline_cache.cpp:1946-1951`; relato no comentário, não medido aqui).
  2. **Prioridade de pré-compilação.** Começar por compute e depois gráficos recentes.
     Priorizar dependências já solicitadas no quadro. A ordem de emissão do guest permanece
     intacta. Nenhum draw ou dispatch pode ser descartado por compilação pendente. Um draw
     pode preencher um atlas de glifos uma única vez para toda a sessão (Vibeden `b3fa250`).
  3. **Cache em disco com índice compacto em RAM + leitura posicional + `PageCacheWarmer`:** o
     cache persistente guarda `(PipelineKey, ShaderEnvFacts, SPIR-V/Info comprimidos)` e mantém em
     RAM apenas o índice ordenado por chave, lendo blobs por offset sob demanda; uma thread em
     prioridade de CPU e I/O `idle` aquece o cache de páginas do OS apenas enquanto couber com folga
     na RAM física livre.
     **Feito, para os shaders traduzidos** (`shader_disk_cache.rs`): um arquivo por jogo, só o índice em RAM. A chave é a
     do cache em memória mais, no compute, os tamanhos de memória local que vêm do lançamento; o bytecode vai junto e é
     comparado na leitura. O arquivo nasce de novo quando qualquer fonte de `viberden-shader` muda (`build.rs`), sem número
     de versão para alguém esquecer. O SPIR-V é validado uma vez, ao traduzir, e não a cada pipeline que o usa. Quem grava
     é uma thread própria; um registro cortado ou alterado custa só aquele shader; uma segunda janela do mesmo jogo segue
     sem cache e o log diz.
  4. **Política `async_pipeline_compile`.** Manter `off` na Fase 0. A descrição de `graphics` no
     registro já segue o contrato sem descarte de draws/dispatches. O contrato futuro permite
     preparar pipelines em paralelo. No ponto de uso, empregar uma
     variante equivalente validada ou aguardar a chave específica sem reter travas necessárias
     ao compilador. Falha definitiva produz erro identificado. Medir esperas com cache frio
     e quente e verificar a persistência de todas as variantes (§8.2.1).
  5. **Pré-tradução estática + `VK_EXT_graphics_pipeline_library` (GPL, pós-trace):** em qualquer
     jogo, o `viberden-shader` pode extrair e traduzir os shaders do título para SPIR-V em
     background (`idle`) e, com GPL disponível no driver, pré-compilar os estágios de shader antes
     do primeiro draw, reduzindo o custo do 1º encontro à linkagem final.
- **Pré-compilação antes da 1ª execução (receita aberta `.vrrecipe`, opcional):** no `xFritchx` o
  precompile antecipado existe só para o Ocarina porque depende de uma receita de render states +
  fatos de ambiente gravados em jogo (`*.nx2recipe`, que lá tem licença proprietária e **nunca** é
  copiada nem reutilizada). Como no `VibeRden` o formato de cache já separa `(PipelineKey,
  ShaderEnvFacts)` do bytecode da ROM, qualquer jogo poderá gerar/montar localmente sua própria
  receita aberta `.vrrecipe` (zero código do jogo na receita) usando o mesmo formato agnóstico.

#### 8.6.2 Upscaling Temporal (NVIDIA DLSS, AMD FSR 3.1 e FSR 4.0) e Espacial
Referências verificadas em `xFritchx/src/video_core/{dlss_contract.h,vulkan_common/streamline.h,renderer_vulkan/{vk_streamline_dlss.h,vk_fsr3_upscaler.h,vk_fsr4_upscaler.h}}`:
- **Costura de dados no `RenderPacket` (`TemporalUpscaleInputs` fora de linha):** carrega
  `Handle<Image>` para `color`, `depth`, `motion_vectors`, `output` e opcionais
  `reactive_mask`/`exposure`, além de `render_extent`, `upscale_extent`, `jitter`,
  `motion_vector_scale`, `depth_convention`, `color_space` (HDR linear vs LDR tonemapped), `reset`,
  `frame_time_ms` e `camera` opcional (`fov`, `near`, `far`, matrizes). Como ocorre no máximo 1×/quadro
  e `RenderPacket` é caminho quente por draw (`clippy::large_enum_variant = "deny"`), a variante
  `RenderPacket::TemporalUpscale` trafega apenas um `Box<TemporalUpscaleInputs>` ou índice de slot
  lateral, sem inflar o tamanho dos pacotes de draw.
- **Zero `if` por jogo:** a substituição do passe temporal nativo (ex.: cadeia compute DLSS de
  jogos Switch 2) é dirigida por **descritor declarativo / perfil de dados** (assinaturas de
  entrada/saída + convenção de depth/cor + bindings), nunca `if (program_id == ...)`. No modo
  `exact`, executa sempre os shaders originais do jogo.
- **Costura de runtime em `viberden-gpu-vk` (Camada 2, Windows):**
  - Criação de `VkInstance` e `VkDevice` aceita extensões adicionais declaradas por módulos
    opcionais carregados dinamicamente em runtime (`sl.interposer.dll` + `nvngx_dlss.dll` do PC do
    usuário para NVIDIA DLSS via Streamline; AMD FidelityFX runtime do usuário para FSR 4.0 —
    **zero binários proprietários no repositório**, apenas bindings ABI/headers MIT).
  - Tabela de dispatch de swapchain (`vkCreateSwapchainKHR`, `vkAcquireNextImageKHR`,
    `vkQueuePresentKHR`) expõe ponto de hook explícito (requisito do manual hooking do Streamline).
  - **Política `temporal_upscaler=off|fsr31|fsr4|dlss`** (`exact` = `off`; entra no bloco
    `[Policy] effective:` para comparação justa de A/B): **fallback automático apenas para o lado
    seguro**, contado e logado — `FSR 4.0` inclui probe de saída preta/NaN (lição de
    `vk_fsr4_upscaler.h:89-93`) caindo para `FSR 3.1` (Vulkan compute puro, roda em NVIDIA/AMD/Intel)
    e, em falha, para os shaders originais; `DLSS` indisponível/falhou cai para `FSR 3.1` ou original.
- **Política separada de filtro espacial no `PresentTarget`**
  (`present_filter=bilinear|nearest|lanczos|fsr1`): roda em 100% dos jogos (Switch 1 e Switch 2),
  inclusive menus sem vetores de movimento, independente do `temporal_upscaler`.

#### 8.6.3 Frame Generation (NVIDIA DLSS-G, AMD FSR 3.1 FG, Optical Flow / Present FG)
Referências verificadas em `xLichx/src/video_core/{frame_gen_choice.h,vulkan_common/streamline_frame_gen.h,renderer_vulkan/present/frame_gen.h}`:
- **Costura de ciclo de quadro em `PresentTarget` (§8.4):**
  - Todo quadro do guest carrega um **`FrameId` monotônico** atravessando
    `BeginFrame → EndFrame → BeforePresent → AfterPresent → ClosePresent` (garantindo fechamento
    de token mesmo se o quadro for descartado, sem vazar estado no Streamline/Reflex).
  - Cada `PresentPacket` sinaliza `has_temporal_inputs: bool`, `reset: bool`, `guest_rect`,
    `swapchain_extent` e `swapchain_format`, enquanto a contagem viva de slots livres vem da fila
    de execução (§8.4), pausando interpolação automaticamente em menus, cutscenes e telas de carga.
  - **Negociação de swapchain e suspensão limpa:** backends com hook de swapchain (DLSS-G / FSR 3
    FG) declaram formatos suportados (SDR e HDR10; recusam FP16 scRGB) e recebem `suspend()`
    obrigatório antes de qualquer `resize_surface` ou `detach_surface` (§11.1, §15).
- **Zero `if` por jogo:** diferente de `xLichx/frame_gen_choice.h:40` (que trava por
  `OCARINA_PROGRAM_ID`), DLSS-G e FSR 3.1 FG habilitam-se puramente pela **presença efetiva dos
  insumos no quadro** (`depth + motion_vectors + camera`); qualquer jogo sem esses insumos (Switch 1
  ou títulos sem passe temporal detectado) pode usar o interpolador agnóstico no nível de `Present`
  (**Optical Flow GPU** + pacer orientado aos slots livres da fila de present, preservando backpressure).
- **Política e disciplina de medição (`PRINCIPLES.md`):**
  - `frame_gen=off|optical_flow|fsr3_fg|dlss_g` (`exact` = `off`, desligado por padrão).
  - `TelemetrySnapshot`, `viberden-control::status()` e o log reportam sempre **`real_fps`** e
    **`shown_fps`** separados e marcam **`benchmark_valid = false`** sempre que Frame Generation
    estiver ativo.
  - `.vrtrace` grava exclusivamente entradas do guest e **nunca** quadros gerados.

---

## 9. Captura e Replay Determinístico (`.vrtrace`)

Construído **antes do primeiro jogo pesado** (requisito do `PRINCIPLES.md`), incorporando as
lições do `.lxtrace` (`xLichx/docs/nx2/gpu-trace.md`) e fechando seus buracos conhecidos desde o
formato v1.

### Princípios do formato `.vrtrace`
- Grava **apenas entradas do guest** (nunca chamadas Vulkan): reexecuta tradução de shaders,
  coerência, caches e backend Vulkan do build atual.
- Cabeçalho fixo (magic `VRTRACE1`, versão `1`, codec em Rust puro, metadados JSON de `Config` +
  revisão) seguido do envelope de stream (`uncompressed_len`, `compressed_len`, checksum
  `XXH3-128` do stream descomprimido) e do stream comprimido de registros
  `(RecordType, payload_len, payload)` em little-endian fixo. Escolha de codec fechada na Fase 0
  (regra de §2, zero `unsafe` e zero dependências C): `Uncompressed` (`0`) e `Lz4Chunks` (`1`,
  blocos limitados via `lz4_flex` com `safe-encode`/`safe-decode`/`checked-decode`, validando
  `uncompressed_len` contra o teto antes de alocar):
  1. **Snapshot (fronteira controlada com dreno único):**
     - `AddressSpaceCreate`, `GmmuMap`, `SmmuMap` (preservando aliasing), `SemaphoreRegionChange`
       (regiões ativas associadas ao `AddressSpaceHandle`);
     - `ChannelCreate`, `EngineState` (encapsulado em `Box`, por `(channel, subchannel)` com
       `engine_class`, registradores, `macro_ram`, tabela `macro_positions` e `qmd_addr`),
       `SyncpointSnapshot` (syncpoints Host1x no nível de sessão);
     - `MemoryBlob` deduplicado por hash XXH3-128 + `MemoryRangeRef` não-sobreposto (páginas
       zeradas omitidas; `MemoryBlob` órfão recusado em `SnapshotEnd`);
     - `SnapshotEnd`.
  2. **Stream ordenado (a partir do snapshot):**
     - `CpuWrite(GuestPAddr, bytes, WorkSeq)` — bytes das faixas sujas **como o estágio `Back` os
       drenou** antes de consumir o comando `WorkSeq`. O registro é feito no ponto de consumo, não
       no store: com vários núcleos e páginas em *quiet state* não existe "escrita antes do
       próximo comando" observável, mas existe exatamente o que a GPU leu. Entram as escritas dos
       núcleos e dos serviços HLE; escritas que o próprio subsistema de GPU produz (relatório de
       query, pouso de readback) **não** são gravadas — o replay as refaz. Na stream, `WorkSeq` é
       monotônico não-decrescente em `CpuWrite`/`ChannelResume` (vários `CpuWrite` podem preceder o
       mesmo `GpuSubmit(WorkSeq)`) e estritamente crescente (`>= 1`) entre `GpuSubmit`s;
     - `GpuSubmit(ChannelHandle, WorkSeq, gpfifo_entries, inline_words)` (quando ambos presentes,
       consome `gpfifo_entries` antes de `inline_words`);
     - `GmmuMap` / **`GmmuUnmap`** / `SmmuMap` / **`SmmuUnmap`** (unmaps e mudanças de sparse
       incluídos desde v1);
     - `SemaphoreRegionChange` e `ChannelResume` (ordem explícita de retomada de canais);
     - `Present(frame_id, layers, fences)` (cada layer com lastro físico ou GPU VA, layout linear
       ou Tegra Block Linear, formato, `crop` e `transform`);
     - `End`.
- **Limite do replay.** Na v1, um `GpuSubmit` pode conter vários draws. Um trace que
  não representa uma escrita da CPU entre dois desses consumos não serve para validar
  D5 nessa situação. Se a captura observar tal dependência, recusar a captura inexata
  com motivo. Não deslocar a escrita para o começo da submissão. Cobrir a ordem no teste
  do consumidor real até existir representação fiel no trace.
- **Validação obrigatória de integridade (Round-Trip):**
  `viberden-cli replay A.vrtrace --record B.vrtrace --record-from K` deve produzir hashes de frame
  idênticos em `A` e `B` a partir do present `K`, validando a partir de arquivo temporário antes de
  publicar `B.vrtrace`.
  - **Restrições explícitas da Fase 0 (sintético sem upload/readback de imagem):**
    - toda imagem exige clear integral no primeiro uso: clear parcial inicial, desenho com `LOAD`
      ou `Present` sobre alvo ainda não inicializado integralmente falham fechado antes de gravar
      comandos (estado provisório de layout e inicialização só é publicado após `vkQueueSubmit`
      bem-sucedido e é descartado em aborto anterior; imagem recriada começa indefinida); após
      inicialização integral, operações parciais que preservam o restante são permitidas;
    - lastro físico com auto-sobreposição interna dentro da mesma imagem é recusado antes da
      criação do handle (preservando aliases válidos da GMMU); leituras de vertex buffer cuja faixa
      física traduzida intersecte imagem produzida pela GPU (inclusive clear pendente) falham
      fechado;
    - qualquer `CpuWrite` cuja faixa física intersecte o lastro de uma imagem já em cache marca-a
      como suja pela CPU; `DrawQuad` (mesmo com clear pendente anterior ao `CpuWrite`) e `Present`
      falham fechado até que um `ClearColor` integral posterior limpe a marca (upload de imagem
      RAM→GPU entra na Fase 1 junto ao readback);
    - como o snapshot puro da Fase 0 captura mapeamentos GMMU, registradores, syncpoints e RAM do
      guest (sem materializar render targets que vivem apenas no backend Vulkan), `--record-from K`
      exige que todo alvo desenhado com `LOAD` ou apresentado a partir do quadro `K` tenha sido
      inicializado por `ClearColor` dentro do recorte (`>= K`); qualquer dependência de imagem
      renderizada antes do corte `K` rejeita o recorte explicitamente antes de publicar `B.vrtrace`;
      a assinatura pura do recorte compara identidade canônica do alvo (por lastro físico,
      independente da numeração local de handles), extensão do pass, recorte, transformação,
      extensão final, formato e filtro;
    - o `viberden-cli replay` da Fase 0 aceita `present_filter=bilinear|nearest` (padrão
      `bilinear`) e recusa `lanczos`/`fsr1` ou qualquer outra `VIBERDEN_POLICY` que selecione modo
      efetivo diferente do padrão síncrono (`exact`/`auto`/`off`) ou produza problema de resolução,
      para nunca logar uma política não implementada como efetiva; o relatório declara a referência
      de hash como pré-WSI (sem verificar o compositor do OS);
    - `ReplayLimits` impõe tetos configuráveis e não nulos de pacotes acumulados (`262_144` padrão)
      e bytes materializados (`64 MiB` padrão) com aritmética verificada antes de reservar, ler ou
      clonar (pacotes, uploads, metadados por quadro e cópias do gravador, nunca truncando em
      silêncio); com `--frames N`, valida checksum, estrutura, referências e total de presents do
      arquivo inteiro (recusando `N > total` antes de renderizar) e materializa pacotes apenas até
      o `N`-ésimo present, descartando o documento decodificado antes da renderização Vulkan.
    Na Fase 1/2, quando o backend sincronizar superfícies com a memória física via `PageLedger`,
    imagens pré-corte e uploads de `CpuWrite` passam a viver na RAM do snapshot.
- **Privacidade e testes:** traces de jogos comerciais ficam fora do repositório; traces sintéticos
  e casos mínimos de regressão vivem nos testes e rodam headless em lavapipe na nuvem.

### 9.1 Comparação visual e primeira divergência

Usar o mesmo recorte e estado inicial para comparar `exact` e o caminho rápido. Comparar
saída pré-WSI, extensão, sequência de frames e conteúdo persistente lido nos frames seguintes.
O round-trip prova repetibilidade. Para verificar o resultado, usar pixels esperados calculados
de forma independente ou uma referência externa identificada. Guardar movimento de câmera e
transições junto das cenas estáticas. Declarar regiões, tolerâncias e motivos antes da comparação.
No primeiro desvio, localizar o primeiro pass divergente e seguir as entradas até o escritor
responsável (§10). Capturas intrusivas rodam em execução diagnóstica separada.

### 9.2 Save states

Um save state permite continuar com entradas novas. Não altera `.vrtrace` v1.

**O que existe** (`viberden-state`, `viberden-cli/src/save_state.rs`, `viberden-hos/src/cut.rs`):

- **Alcance:** jogos de 64 bits com `cpu_threading=multicore`, no conjunto rápido. Um serviço aberto que não sabe
  se guardar recusa o corte e diz o nome dele (`StateError::Unsupported`).
- **Corte:** os núcleos param fora do guest, a GPU termina, e tudo o que ela escreveu volta para a RAM
  (`StateSession::land`). Imagens, pipelines e código do JIT não vão para o arquivo: são refeitos a partir da RAM
  (do código vai só a lista de endereços, abaixo).
- **Tipos:** `#[derive(SaveState)]` guarda campo a campo. `#[state(skip|host|shared|in_place)]` declara o que é da
  máquina, compartilhado ou mudado no lugar. O arquivo leva o desenho de cada tipo, e só o que mudou de forma recusa
  a carga, com o nome do tipo.
- **Arquivo (`VRSTATE`, versão 2):** blocos de 1 MiB em LZ4, com índice e soma no fim. Oito threads compactam. O jogo
  anda de novo assim que a RAM está compactada, e outra thread termina o disco. Só um arquivo completo toma o lugar do
  anterior, que antes disso é renomeado para `backup.vrstate` (`StatePlace::take`).
- **Carga:** abre uma sessão nova do mesmo título, versão e memória, e troca o processo antes da primeira instrução. Depois
  guarda a sessão de novo e compara com o arquivo: `[SaveState] loaded: … not_the_same=none` no log é a prova, e um campo
  diferente aparece pelo nome.
- **Leitura:** todas as threads da máquina leem e desempacotam, primeiro os blocos de zeros, enquanto a thread da sessão repõe
  o processo.
- **Código da cena (`known_code.rs`):** a sessão nova não tem nada traduzido, e a lista das partidas anteriores é de todas as
  cenas. Por isso o arquivo leva o que cada núcleo rodou nos 2 s depois do corte, na ordem, num tipo de bloco opcional
  (`BlockKind::Code`; um estado sem ele carrega como antes). Para saber o que roda, o corte desfaz as ligações entre blocos do
  JIT (`watch_runs`): a próxima execução de cada um passa uma vez pelo despachante, que o anota e religa. Sem vigia nada muda.
  Na carga, com o relógio do jogo parado, cada núcleo traduz a própria lista por até 1,5 s; depois, sem thread, as dos outros, e a
  das partidas anteriores só após 1 ms inteiro ocioso, porque sem pausa ela custava um quarto dos quadros.
- **Progresso (`VRSP`):** quem grava ou lê só conta blocos; uma thread que vive durante o trabalho manda a conta à GUI a cada
  50 ms (`Teller`). Na carga só a leitura é contada: a abertura e o primeiro quadro são estimados pelo tempo
  (`states.rs`, `Loading`). Aparece na barra de baixo e, em tela cheia, num canto (`show_state_overlay`, `state_overlay_corner`).
- **O que uma carga refaz** é o que custa tempo: arquivos do jogo e dispositivo Vulkan abrem ao mesmo tempo que o resto, e as
  texturas do heap são decodificadas em threads próprias, que também leem os bytes e devolvem os buffers para as próximas (`heap_decoders.rs`,
  `spare_buffers.rs`). Os pipelines do driver ficam num arquivo por jogo: um arquivo só, de todos os jogos, custava 0,8 s.

**O que falta em relação ao desenho abaixo:** 32 bits e um núcleo só; vínculo com o save normal do jogador (item 4);
carga dentro do mesmo processo, que aproveitaria JIT, texturas e dispositivo; checkpoints em RAM; totais de `ZPass`;
estado do decodificador Opus, que é reaberto.

**Desenho completo:**

1. **Corte em `Running`.** Fechar admissões, estacionar CPU em fronteira de instrução ou
   SVC e obter confirmação dos produtores, incluindo HLE, timers e entrada. Manter ativos
   os consumidores necessários para liberar leituras presas na GPU e slots de present.
   Fixar tempo virtual e eventos. Drenar `CpuWriteLog`. Esperar a `GpuFenceSeq` do último
   submit de cada fila envolvida e as de cada lote de readback (§5.3). Guardar posição,
   comandos restantes e condição de cada canal suspenso à espera de um sinal futuro (§8.5).
   Sem progresso seguro, abortar com motivo. Manter o corte até o fim da gravação ou
   aborto e então repor a pausa anterior sem inventar sinais.
2. **Memória.** Materializar por faixa os produtores de buffers, imagens e queries (§7.2,
   §7.3), sem antecipar publicações ao guest. Preservar aliases, atributos e limites das
   regiões CPU, GMMU e SMMU. Após o pouso completo, a RAM é `GuestAuthoritative`. Ao continuar
   jogando, manter como `Cache` a cópia residente coerente do antigo `Producer` enquanto couber
   (§7.4.2). Revalidar por faixa, inclusive após sobrescrita por outro dono. Recusar o corte
   se faltar devolução fiel, se houver estado opaco indispensável de vídeo ou se houver sessão
   de rede/multiplayer ativa (§3.2).
   Percorrer as extensões físicas alocadas, mesmo sem mapa atual. Omitir dados zerados
   somente com prova, preservando os metadados. Nunca varrer a reserva virtual para testar zeros.
3. **Continuação.** Preservar contexto arquitetural por núcleo (§6.1, incluindo TLS, FP
   e PAuth quando aplicável), scheduler, esperas, IPC, serviços, áudio, HID, registradores,
   macros, syncpoints, queries e posse dos slots de vídeo. Cada efeito ocorre uma única
   vez. Preservar ordem e dependências lógicas, sem herdar fences físicas da sessão antiga.
   Para o primeiro teste determinístico, escolher corte sem reserva exclusiva LL/SC ativa.
4. **Persistência limitada.** Usar o mesmo fluxo de blocos para disco via `HostFs` e
   checkpoints opcionais em RAM, com a mesma validação e restauração. Limitar o total
   de metadados, filas, staging e buffers do codec. Gravar em estágio isolado e publicar
   por commit explícito após verificar integridade e conclusão. Se o provedor não garantir
   substituição atômica (p. ex. SAF no Android), alternar gerações e recuperar a última
   íntegra confirmada ou recusar o destino. Preservar o estado anterior mesmo se o processo
   morrer antes do commit. Proteger a captura como dado privado. Recusar transações
   pendentes sem suporte.
   Vincular a captura à versão do armazenamento mutável isolado. Recusar divergência sem
   reverter nem escrever sobre o save normal do jogador.
5. **Carga.** Validar em blocos sobre fonte estável antes de encerrar a partida. Conferir
   limites, integridade, vínculos, schema, build, título, conteúdo (incluindo atualizações,
   DLC e mods), plataforma, layout, núcleos e armazenamento. Garantir que a versão validada
   permaneça estável até a retomada, inclusive durante o shutdown. Liberar a sessão antiga
   antes de reconstruir outra em `Idle` com novo `SessionId`. Restaurar por blocos diretamente
   nas páginas de destino, com zeros implícitos sob demanda, sem zerar a reserva inteira.
   Rejeitar callbacks antigos, iniciar `ExclusiveMonitor` limpo e reconstruir vínculos antes
   de liberar produtores. Sinalizar `reset = true` no primeiro quadro para upscaling temporal
   e FrameGen (§8.6.2–§8.6.3). Falha após encerramento deixa o sistema sem partida, com erro.

**Compatibilidade.** Preservar o estado observável, inclusive `memory_layout`. Respeitar
os requisitos e a fronteira de cada política (§10.1). Trocar `cpu_backend` exige novo
processo e o oráculo de CPU exige ordem total (§6.2). Aplicar `present_filter` em ponto
`Quiescent`. Registrar as políticas efetivas da captura e da retomada. Voltar em `exact`
não corrige bytes já corrompidos antes da captura.

**Prova mínima.** Comparar execução contínua, captura seguida de continuação e retomada
a frio sob o mesmo escalonamento, tempo, entropia e entradas. Conferir RAM, pixels pré-WSI
e um único despertar por timer. Incluir alvo pré-corte lido com `LOAD` e canal que só a CPU
libera após a retomada. Repetir com entrada diferente e exigir o novo resultado previsto.
Em multicore livre, conferir progresso, saúde e imagem, sem presumir ordem idêntica.
Testar armazenamento alterado, arquivo truncado, disco cheio e interrupção durante o
commit. Verificar que a geração anterior continua utilizável. Medir o pico ao salvar e
restaurar dados esparsos e incompressíveis sob orçamento pequeno. Conferir que páginas
sem alocação continuam assim e que salvar não força reupload de cópias ainda válidas.

Captura é intrusiva (§10.2) e invalida o benchmark da sessão. Registrar na carga a origem,
build e saúde da captura. Separar aquecimento de JIT e pipelines. Uma retomada
diagnóstica em `verify` ou com trace não substitui a partida normal exigida em §13.

---

## 10. Tabela Única de Políticas, Perfis por Título e Observabilidade

### 10.1 Tabela única (`viberden-policy`)
Inspirada em `Vibeden/src/common/policy.h`, com validação automática em teste unitário:
- Toda escolha duradoura entra numa única tabela declarativa contendo:
  - `name` (token `snake_case`),
  - `modes` (lista finita; **sempre inclui um modo `exact` explicitamente marcado**),
  - `default_mode`,
  - `boundary`: `Process` | `Session` | `Quiescent`,
  - `requirements`: restrições entre políticas (ex.: política X exige política Y no modo Z),
  - `affects_shader_cache: bool` (entra automaticamente na chave do cache de shaders),
  - `supports_verify: bool` (compara caminho rápido contra `exact` em tempo de execução),
  - `mitigation_note` (obrigatória se o modo relaxar exatidão).
- **Resolução e precedência:** `Default` → `TitleProfile` (arquivo de dados visível e editável
  pelo jogador) → `Env/CLI` (`VIBERDEN_POLICY=...`).
- **Mudança automática só para o lado seguro:** se o dispositivo/driver não suportar uma
  otimização ou detectar falha, o sistema rebaixa automaticamente para `exact`/seguro, registra
  warning com o motivo, incrementa contador e trava a política contra re-promoção silenciosa na
  mesma sessão (`Quiescent` recusa voltar a modo relaxado). Nunca promove para modo relaxado
  automaticamente.
- **Chave temporária (experimento):** marcada como `experimental` ou env descartável com prazo;
  ou vira política formal após provar ganho (ou habilitar outra mudança, `AGENTS.md` §4) e passar em
  testes/mutação, ou é apagada.
  **O prazo é cobrado por teste, não por promessa:** toda chave experimental é uma linha numa
  lista com data de validade, e um teste quebra quando ela vence. No `Vibeden`, de 14 chaves de
  experimento abertas entre 29/11 e 01/12, 11 ainda aparecem em `src/` em 09/12, uma delas com
  "Remove after the Windows round" no próprio commit (`b366b5a6`); as chaves lidas por
  `getenv("EDEN_*")` foram de 34 para 102 na janela, 48 delas num único dia (medido: `git grep`
  em `src/` na base `95a27c73` e no HEAD do `dev`; o dia é relato de subagente). Uma chave
  removida por não dar ganho voltou com o mesmo nome dias depois (`98b75eb2` → `7e754a19`).
- **Env só é lido dentro de `viberden-policy`:** lint que falha em `std::env::var` fora do crate;
  nome de chave aposentada não é reutilizado.
- **Tabela derivada, nunca contada à mão:** políticas são `enum`s, e contagem, nomes e projeção de
  modos saem da própria declaração (evidência: `Vibeden c053d015`, registro quebrado ao juntar
  dois ramos por tamanho de array e contagem manual; `edebf331`, modos projetados por posição).
- **Padrão relaxado só com A/B registrado.** Modo que relaxa exatidão não vira `default_mode`
  com A/B "devido": a entrada da tabela carrega a referência da medida. Evidência: `Vibeden
  86201417`, `45ed15dc`, `6c86fe84` (padrões promovidos com A/B devido antes do `main`), e ida e
  volta de padrão no mesmo dia (`dc3135f3` → `cb581d59`, +8,7 ms/quadro no FE; `48288a5e` →
  `80014977`).
- **O que o jogador recebe é o `FAST_PRESET`** (`viberden-policy/src/presets.rs`), o conjunto mais rápido medido. A tabela de
  políticas segue exata, porque é o oráculo e a base de testes e replays; o conjunto é uma camada por cima dela, com origem
  própria no log (`preset`). Ordem: tabela → conjunto → perfil do jogo → escolha do jogador, ambiente ou linha de comando.
  O perfil do jogo vem depois do conjunto, então desliga uma política só no jogo em que ela dá defeito. A GUI parte dele, passa
  só o que o jogador mudou, e não o grava no arquivo: cada versão usa o seu. Volta ao exato: o botão do Lab ou
  `--perf-preset exact`. Sem configuração salva (`--no-config`, replay, testes), a CLI fica no exato.
- **Contrato de cobertura do `verify`** (um `bool` não basta):
  1. o modo rápido só age no domínio que o `verify` compara; o que ficar fora é contado em
     `uncovered` e impede a promoção (evidência: `Vibeden ed7602cc` — `on` pulava faixas maiores
     que os 64 B comparados e "zero mismatches" não cobria nada disso);
  2. o `verify` julga a equivalência do resultado observável (bytes/pixels) **depois do efeito**,
     não só antes (evidência: `b0a76816`); comparar decisões puras de cache antes da emissão (§13.1)
     evita duplicar o efeito, mas não dispensa conferir o resultado produzido;
  3. o `verify` da política X fixa em `exact` as outras políticas relaxadas que mexem no mesmo
     dado, ou declara no log que não fixou (evidência: `3104723d`, `da0381dd`);
  4. contador de sucesso conta o efeito concluído, não o enfileirado (evidência: `f4a28852`);
  5. todo `verify` publica `compared` e `not_compared{motivo}`, e "limpo" exige `compared > 0`
     (evidência: relatórios `Vibeden 4b2e146c` e `5e9abea0` — "verify clean" que não comparou
     nada, duas rodadas no Windows gastas).

### 10.2 Log obrigatório, saúde do guest e diagnósticos sem interferência
- Toda sessão abre o log com um bloco fixo de identidade do binário final:
  - confirmação binária produzida em build controlado pelo `xtask` com wrapper final do `rustc`,
    observando os argumentos reais da invocação do executável em diretório de artefatos isolado e
    fornecendo a prova ao compilador por variáveis lidas em tempo de compilação (`option_env!`);
    o `build.rs` conserva apenas os metadados declarados pelo Cargo (sem servir de prova dos flags
    finais), e builds avulsos continuam executáveis com `binary_confirmed=false`,
    `benchmark_clean=false` e `opt=unknown` quando não há invocação controlada observada;
  - commit git + sufixo **`-dirty` obrigatório** se houver qualquer arquivo modificado no build
    (evidência: `Vibeden 3f34a7c`, binário sujo mentindo como limpo no log);
  - perfil (`debug`/`release`), `opt_level` efetivo e `debug_assertions` efetivos (resolvendo flags
    finais em ordem — `-C`/`--codegen`, `-O` como `3`, `--cfg debug_assertions` — confrontados com
    `cfg!(debug_assertions)` no binário, invalidando a confirmação diante de argumentos indiretos ou
    ambíguos), exigindo `binary_confirmed=true`, release limpo, `opt` em `{2, 3}` e
    `debug_assertions=false` para `benchmark_clean=true`, `rustflags` sanitizado (redação de
    `--remap-path-prefix` mesmo em caminhos Windows com espaço e escape de aspas/controles) e target
    triple;
  - plataforma, CPU, GPU, versão do driver Vulkan e Validation Layers ativas;
  - `[Policy] effective:` todas as políticas com modo efetivo, origem (`default`/`profile`/`env`) e
    notas de mitigação ativas;
  - título (ID/nome), layout de memória configurado e se há perfil de usuário carregado;
  - nível de ISA com que cada binário foi compilado (crates e ponte C++) e features do host;
  - identificador da rodada e, no fecho, marcador de fim — `clean`, `quit_requested`, `unclean`
    (quando `remaining_armed > 0`, invalidando `benchmark_valid`) ou ausente —, para a automação
    separar saída normal, saída pedida, drenagem incompleta e morte
    (`Longshot/host/hos_crash_record.h:4-19`).
- **Saúde explícita do guest em `TelemetrySnapshot` e `viberden-control::status()`:**
  - Expõe contadores estritamente monotônicos `svc_breaks`, `unmapped_faults`,
    `oom_alloc_failures`, `gpu_device_errors` e `verify_mismatches`, sem acesso mutável irrestrito
    nem reset público (uma sessão invalidada permanece assim até encerrar; a próxima nasce limpa).
  - Ferramentas de medição e automação **abortam imediatamente** se `svc_breaks > 0` ou erro fatal
    ocorrer — um jogo morto continuando a dar `Present` a 60 Hz noutra thread nunca passa por
    benchmark válido (evidência: `Vibeden e001b02`).
- **Contadores vs medição quente (invariante de não-interferência):**
  - Contadores de erro, recusa, descarte, mitigação e `verify` mismatch ficam **sempre ligados**.
  - Logs de erros repetitivos vindos do guest (ex.: leituras/escritas unmapped em loop) aplicam
    **throttling / rate-limiting** mantendo contagem exata no sumário (evita inundar disco e travar
    o emulador por I/O; evidência: `xFritchx 9e71f06`).
  - **O log padrão não tem linha periódica.** Contador periódico só sai com a telemetria ligada;
    evento repetido passa por um `LogBudget` único (as primeiras 8 ocorrências, depois potências
    de dois, com o total da sessão no sumário). Evidência: numa partida padrão de 22,5 min do
    Bananza, 2.191 de 3.251 linhas vinham de temporizadores (`Vibeden 85c24ae6`, `8396997d`,
    `73ef3290`, `0846df91`).
  - Medições de caminho quente (timers por draw/pass/zona) ficam atrás de guarda barata e medida
    e **nunca podem alterar o caminho de execução** (proibido forçar sync/flush/fallback ao ligar
    estatísticas; evidência: `LendReason::Diagnostic` em `Vibeden/docs/status.md`).
  - **Traço de quadro (`viberden-frame-trace`, `VIBERDEN_FRAME_TRACE`):** um gravador por processo,
    fora do estado de sessão (como o log e o gancho de pânico: nada do que o guest vê passa por
    ele), com uma janela só por execução. Nunca armado, antes da janela e depois que toda thread
    entregou, um ponto custa uma leitura atômica relaxada; dentro dela, uma leitura de relógio e um
    `push` no buffer da própria thread, que depois da janela, entre dois spans, é entregue à thread
    do traço, a única que escreve no disco, e só com a janela fechada.
    O cabeçalho do log declara a janela e a rodada sai com `benchmark_valid=false` no log e no
    status ao vivo (`docs/tools.md` §8.6). O que derrubaria "por processo": um host que rode duas
    sessões no mesmo processo.
  - Ferramentas intrusivas (`verify`, `trace_record`, `frame_dump`, Validation Layers, captura de
    save state em §9.2), modos que sintetizam quadros (`frame_gen != off`) e transporte de rede
    externo ativo (§3.2) declaram interferência no log e marcam `benchmark_valid = false` no
    snapshot.

### 10.3 Histórico seletivo e comparação de sessões

A partir do primeiro consumidor real, correlacionar por sessão, quadro, canal, `WorkSeq` e
ordinal da operação dentro do submit. Para um recurso selecionado, registrar intervalos,
gerações, origem dos bytes, decisão de cache e motivo, transição de layout, barreira e fence
quando existirem. Associar aliases pelo intervalo físico resolvido à época. Usar buffers
circulares limitados por thread, sinalizar eventos perdidos e reconstruir o histórico fora
do quadro. Desligado, dispensar alocações, formatação e leitura adicional da GPU.

Na comparação de partidas, conferir primeiro build, versão do título, mods, layout de memória,
políticas efetivas, dispositivo, driver e estado inicial dos caches. Comparar depois os marcos
de loader, CPU, serviços, canal GPU, primeiro submit, primeiro present e entrada em gameplay.
Um present não certifica imagem correta. Relacionar a primeira diferença aos relatórios de
§14. Uma chamada próxima de uma falha é candidata até confirmação por teste ou reprodução.

---

## 11. Fronteira de Controle, Frontend e Temas Qt

O núcleo não sabe que existe Qt nem `winit`. Toda interação externa passa por `viberden-control`:

**Partida do jogador no Windows.** O clique e `viberden-gui --run` selecionam a mesma entrada
da biblioteca e passam por `VibeRdenApp::launch_game_at` (update, perfil e mods). A GUI transmite
`GuiSettings` e `RuntimeSettings` por valor ao processo filho (`run --config-stdin`, dois registros
KV UTF-8 terminados em NUL, limitados individualmente a 64 KiB, EOF depois do segundo).
`apply_persisted_config_to_run` aplica tanto esse estado como os arquivos da CLI direta, preservando
opções explícitas. A GUI fornece o destino, a entrada e as saídas de diagnóstico. O FPS exibido
vem de `LiveTelemetry` e a imagem visível da janela Vulkan. Headless recicla buffers sem apresentar.
`--frame-tcp` lê pixels de volta. Nenhum dos dois valida FPS ou imagem da janela.

**Temas na GUI egui.** Um pacote que declara `ui.nativeFrame: false`, `library.layout` e `style.sheet`
é desenhado por `themed_view.rs` / `settings_page.rs` a partir do próprio `theme.json` e `.qss` (mesmo
formato do Vibeden, subconjunto em `viberden-theme/src/sheet.rs`); nenhum tema é citado pelo nome. O que o
tema pede e a GUI não tem vai para os diagnósticos. Ícone, título e plataforma de `.nsp`/`.xci` vêm de
`viberden-cli library-scan`, em segundo plano: a GUI passa o caminho do `prod.keys` e nunca o abre.

### 11.1 Superfície de controle (`viberden-control`)
Exposta como API Rust limpa, com ponte C opcional (para acoplar in-process ao launcher Qt) e
servidor local JSON-RPC opcional (para CLI, automação e depuração ao vivo):
- **Sessão:** `load_title(source: TitleSource, profile)` (`TitleSource` = caminho, descritor de
  arquivo ou VFS do host — §15), `start()`, `pause()`, `resume()`, `stop()`, `reset()`.
- **Retomada futura (§9.2).** Vincular pedidos à sessão de destino e estender `HostFs` para
  leitura e gravação por blocos com publicação segura, inclusive por descritor (§15).
- **Superfície de vídeo:** `attach_surface(NativeWindowHandle, Extent2D)`, `resize_surface(Extent2D)`,
  `detach_surface()` — o núcleo **não assume posse exclusiva da janela**, suportando reparenting
  e troca entre janela separada, layout principal e `gameSurface` (`Slot`) do sistema de temas do
  `Vibeden` (`src/yuzu/theme/game_surface.h`).
- **Entrada:** envio de estado de controles/teclado por valor para o serviço `hid`, com suporte
  nativo a **`hold`**, analógicos **`left_stick` / `right_stick`** e duração com unidade explícita
  (`ms` vs `frames`). Política declarada de erros de publicação na SHM HID: no caminho de entrada
  ao vivo (`--gamepad` / `--frame-tcp`, `LiveInputHub`), falhas transitórias de escrita em SHM
  incrementam `shm_write_errors` (reportado no diagnóstico) e tentam novamente no poll seguinte
  sem interromper a sessão; já na publicação standalone sem `live_input` (ou em mutex envenenado do
  `LiveInputHub`), a falha interrompe imediatamente o observer (`0` passos extras) e retorna `Err`.
- **Observabilidade e inspeção "zero-recompile":** `status()` (incluindo FPS/frametime, áudio e
  underruns, draws, shaders rejeitados únicos, último erro e saúde do guest),
  `telemetry_snapshot()`, `effective_policies()`, `gaps()`, `log_tail()`, `screenshot()`,
  `read_mem` (**CPU VA `GuestVAddr` e GPU VA `GpuVAddr`**), `dump_shader(hash | gpu_va)`,
  `capture_rdc()` (RenderDoc, um quadro do guest), `reject_shaders()`, `trace_start()` / `trace_stop()` e
  `frame_dump()`.
- **Perfis por título:** leitura/escrita dos arquivos de perfil por título (dados visíveis e
  editáveis pelo usuário na UI ou manualmente em texto).
- **Servidor local, limitado e de erro fechado:** socket Unix `0600` com conferência do par ou
  named pipe que recusa cliente remoto, nunca TCP; limites declarados (tamanho de linha, clientes,
  pedidos em espera) e, estourou, a resposta é um erro do `enum` fechado, não fila sem teto
  (`Longshot/docs/dev/reference/control-bridge.md:54-62, 79-84, 113-118`). Pedidos de ciclo de
  vida, superfície, diagnóstico e políticas `Quiescent` (`start`, `pause`, `resume`, `stop`,
  `reset`, `attach_surface`/`resize_surface`/`detach_surface`, `status`, retomada futura) são
  atendidos pela thread dona mesmo com a sessão em `Idle`, pausada ou sem superfície (§15);
  pedidos acoplados à execução (`send_input`, `read_mem`, `trace_start`, `frame_dump`) entram numa
  fronteira de quadro ou corte quiescente. Acesso à RAM do guest (`read_mem` e qualquer escrita) é
  camada à parte, desligada por padrão e declarada no log.
- **Vínculo de sessão, validação estrutural e ciclo de vida:** `TelemetrySnapshot` e pedidos
  enfileirados carregam o `SessionId` alvo (`authorize_for_session` recusa sessão trocada e estados
  incompatíveis — `read_mem` exige `Running` e inspeção habilitada). O cálculo de tamanho antes do
  enfileiramento inclui sobrecarga estrutural por entrada de política e rejeita nomes, origens e
  perfis malformados ou com chaves duplicadas antes de entrar na fila.

### 11.2 Overlay (decisão preservada para a fase de UI/Temas)
Como o núcleo não assume posse exclusiva da janela, duas opções permanecem viáveis sem reescrever
a Fase 1:
- **Opção A:** frontend Qt compõe o overlay (widget filho / janela flutuante) sobre o `Slot`/janela
  do jogo, como já faz em `src/yuzu/theme/overlay.cpp`.
- **Opção B:** núcleo aceita comandos/camada de overlay declarativa para compor no próprio pass de
  apresentação Vulkan (útil em fullscreen exclusivo).
A escolha fica para quando o launcher Qt for acoplado, após validação em Windows.

---

## 12. Fixado Agora vs Aberto até Traces Reais

Guarda explícita contra super-arquitetura prematura (`PRINCIPLES.md`: *"Contratos se desenham
contra traces reais. Antes do trace, fixe só o barato e difícil de retroajustar"*):

| Fixado AGORA (Fase 0 — corretude e costuras difíceis de retroajustar) | Deliberadamente ABERTO (só após traces reais + teto medido) |
| --- | --- |
| Workspace Rust (`#![forbid(unsafe_code)]` vs ilhas `unsafe`), `miri`/`loom`/TSan e toolchain fixada (§2) | Ligar anéis SPSC / threads separadas (`GpuFront`, `GpuBack`, `GpuRender`). Decidir por trace se vale distribuir lotes (§5.3), quantos executores usar e como dividir e gravar o trabalho |
| Estado lógico explícito, esperas interrompíveis e identidade do guest (§3.1) | Overlay de armazenamento dos save states (§9.2), checkpoints em RAM, deltas e rewind. Sem vigilância permanente de escritas para esse fim antes de medir (§7.2) |
| Fronteira de rede injetável (`Offline` padrão), posse na `Session`, esperas interrompíveis, isolamento de identidade e recusa de save state com rede ativa (§3.2) | Implementação de `bsd`/`nifm`/`ldn`/DNS, LAN real, protocolos/servidores de sala (relay/P2P/NAT), lobby na UI, serviços de rede NX2 e netplay com rollback |
| `Session` como dono único sem globais mutáveis + shutdown em fases (§3) | Tamanhos de tabelas/pacotes para L1D/L2, memos L1D, `UniformPool` e `const assert` numérico fino (§8.2.2) |
| Os 10 fatos separados, unidades tipadas, chaves sem padding, `Handle<Domain>` com geração, decisão no pacote e dirty por consumidor (§2, §4) | Bitmap resumo de 2 níveis, `RangeSet` plano, `SmallVec`, bit-mixing 256 B, arenas lineares customizadas e `#[repr(align(64))]` seletivo (§8.2.2) |
| Pipeline `Front → Back → Recorder` por valor: `GpuOp` com `reads`/`bound`/`actually_written`/`guest_memory_writes`, operando tardio no `RenderPacket`, invariância de fragmentação do `Front`, `Recorder` dono único do `VkCommandBuffer`, realimentação de cor e depth nos dois sentidos (§8.1) | Flush no meio do stream, readbacks em lote avançados, compactação de queries com 1 barreira/pacote e leitura de query sem `WAIT_BIT` (§8.2.2) |
| CPU fora de mutex de cache + máquina de estados de proteção por página, dois mapeamentos da RAM, ponto único de leitura/escrita fora do fastmem, `WriterId` (`CpuCore` ≠ `HleService`), buffer ≠ imagem e read-trap com fonte única + `verify` (§7.2) | Granularidade sub-página de dirty tracking (4 B / 64 B), espelhos lock-free, `trap-early` e política para páginas reescritas todo quadro |
| `translate_span` consumindo os mesmos segmentos validados (`MappingEpoch`) + pouso seguro por posição da escrita e `ContentEpoch` (§7.1, §7.3) | Mitigações de descarte de imagens contidas / superseded targets e otimizações de root tables/uniformes |
| Regras de ordem entre threads (§5.3) | JIT de macros GPU / detecção de command lists indiretos escritos pela GPU |
| Baseline Vulkan 1.3 (`dynamic_rendering`, `extended_dynamic_state`, `timeline_semaphore`), zero variante de pipeline fora do cache, `QueryCache` (16 B + sem occlusion em clear adiado), decodificador TIC/TSC único, Validation Layers, tabela de quirks como dados e porta de dois fabricantes NVIDIA + AMD (§8.2.1) | `VK_EXT_graphics_pipeline_library` (GPL), `AsyncVkFreeQueue`, deduplicação de `vkCmdSetVertexInputEXT`, `CNTPCT` `u128`, cache de pipelines app vs driver e lista concreta de quirks |
| Tabela única de políticas (`enum` derivado, `exact` + contrato de cobertura do `verify` + prazo de experimento cobrado por teste + padrão relaxado só com A/B), `viberden-build-info` + wrapper `xtask` do `rustc` (`-dirty` a cada build + `rerun-if-changed`), saúde do guest (`svc_breaks`/OOM + layout derivado da plataforma do título), `LogBudget` sem linha periódica e telemetria sem interferência (§10, §13) | Políticas relaxadas de query/semaphore/acquire (derivadas do `exact`) |
| Interface `CpuCore` + `InterpA64` + duas libs `dynarmic` sob mesma ABI C (`dynarmic-base` pré-`5531e8c5` na Fase 1; `dynarmic-fast` na Fase 2) + `verify-base`/`verify-fast` + `viberden-cpu-oracle` nas duas ABIs + `cpu_jit_off` (§6.2, §6.3) | JIT próprio de CPU (somente se `dynarmic` for teto demonstrado) |
| IR única de shader no superconjunto Ampere (reservando bindless, ponteiros dinâmicos e estágios mesh/task sem teto fixo silencioso) + memoização e watchdog por passe + chave com políticas/revisão + `spirv-val` + teste estrutural do emissor (§8.2.1, §8.3) | Implementação completa de mesh/task shaders (junto ao 1º consumidor Switch 2), transcodificação ASTC→BC em compute e otimizações por vendor |
| Formato `.vrtrace` (com unmaps e `CpuWrite` no ponto de consumo `Back`, compressão em Rust puro) + replay headless + round-trip (§9) | Onde rodam traces comerciais reais (`docs/status.md`, D4 — fechar antes do 1º trace real) |
| Costuras de bring-up: formato de tabela declarativa de serviços + `ServiceGapReport`, formato de tabela ISA declarativa e formato `.vrshader` (§14) | Ferramentas de bring-up construídas junto ao 1º consumidor (Fase 1/2): `viberden-cli inspect`, `shader scan`/`sweep`, oráculo `nvcc -cubin`/`nvdisasm`, `dump_shader`, `capture_rdc`, `reject_shaders`, RADV/ACO offline |
| Pontos de ligação do porte Android (§15): estado lógico em página do guest e proteção em página do host sondada, arena fastmem como capacidade, `TitleSource`/`HostFs`, `NativeWindowHandle` como enum, `DeviceCaps` como dado, cross-check `aarch64-linux-android` dos crates puros, `.vrtrace` independente do host | O porte em si: backend arm64 do `dynarmic` ou NCE, Adreno/Mali, frontend Kotlin, SAF |
| Fronteira `viberden-control` + `PresentTarget` desacoplado de toolkit (§11) | Estratégia definitiva de composição do overlay de temas |
| Carga medida como entrada (§8.5): µs por draw por estágio na âncora, livro-razão do quadro com `unattributed`, contagem por motivo, sem espera ativa por padrão, acquire sem dreno, duas classes de palavra de lista, estado `Volatile` reservado, fatos de plataforma num só lugar (§14.1) | Lastro de buffer (D5), `page_rewatch`, `fastmem_fault_site`, `producer_cpu_write`, `readback_eager`, pool de imagens, bloco de arena por lote, trava do kernel por balde de endereço e cache persistente de tradução do JIT |
| Costuras de qualidade de vida (§8.6): workers `idle` fora dos cores quentes + compute-first + índice compacto em RAM; `TemporalUpscaleInputs` fora de linha no `RenderPacket` sem `if` por jogo; extensões Vulkan extensíveis + hook de swapchain em `viberden-gpu-vk`; `FrameId` + `has_temporal_inputs` + `suspend()` em `PresentTarget`; `real_fps` ≠ `shown_fps` + `benchmark_valid=false` com FrameGen | Implementação de `async_pipeline_compile`, receitas `.vrrecipe`, backends DLSS (Streamline), FSR 3.1, FSR 4.0 (FFX runtime), DLSS-G, FSR 3.1 FG e Optical Flow FG (Fase 2/3, após abrir os jogos em `exact`) |

---

## 13. Verificação, Medição e Experimentos (o que a ferramenta garante)

Lições de processo dos commits de 29/11 a 09/12 do `Vibeden` (39% deles `docs:`, 27 só para
realinhar harness, mutante ou checker). Aqui ficam apenas as que mudam o desenho das ferramentas;
regra de conduta de agente pertence a `AGENTS.md`. *Grau: os hashes foram conferidos (resolvem no
`dev`); contagens e tamanhos desta seção são relato de subagente, medidos por ele com `git log` e
`git grep`, não reconferidos.*

| Armadilha no `Vibeden` (evidência) | Regra no `VibeRden` |
| --- | --- |
| Harness que extrai código por texto e mutante ancorado por regex apodrecem a cada refactor; mutante que "não casou nada" não testava nada (`a6829e3f`); um harness ficou quebrado de 29/11 até o HEAD (`Vibeden/docs/status.md:31`) | Teste é `cargo test` do próprio crate, sem extração nem cópia; mutação por AST (`cargo-mutants` ou equivalente); mutante que não casa **falha**. |
| Teste de "contrato de fonte" que procura texto em `.h`/`.cpp` e quebrou por CRLF (`f4f5f7b9`) | Proibido teste que lê código-fonte. |
| Harness verde e jogo travado: uma peça entrou com 800+ casos e 42 mutantes mortos, e o FE pendurou na carga por uma busca quadrática (`f30b7932` → `31cb5ab2`) | Nada vira padrão sem replay de trace real; a fila "aguardando validação no alvo" tem teto. **Onde os traces reais rodam é decisão pendente (`docs/status.md`, D4).** |
| "Verde" sem definição: suíte parcial, falha antiga tolerada, check atrás de pipe perdendo o status, relato não conferido no painel (`Vibeden/docs/status.md:31`) | Um único comando define verde: sai ≠ 0 em qualquer falha e imprime contagens. Check quebrado é consertado ou apagado no mesmo dia. |
| Versão que mentia e build misto: `-dirty` só no configure (`3f34a7c`), dois MSVC entre os PCs, Ninja sem rastrear headers | `build.rs` reavalia `-dirty` a cada build e o wrapper `xtask` do `rustc` confirma flags efetivos do binário (§10.2); o cabeçalho do log traz versão do `rustc` e do compilador C++; a ponte `dynarmic` declara `rerun-if-changed`; `benchmark_valid = false` com árvore suja ou build avulso. |
| Âncora frouxa: jogos "a fixar", hash de âncora que não resolve, decisão por 1 rodada, ruído de ~5% não declarado | Âncora é dado versionado: trace, máquina, build alcançável do `main`, rodadas conforme `AGENTS.md` §4 e ruído. A ferramenta de medida recusa comparar máquina ou configuração diferentes. |
| Jogo de referência 10 dias sem rodar; a quebra do Bananza custou 4 hipóteses (JIT, flag, 17 políticas, LTCG) e era configuração (`ea12da23`, `3cf42171`) | Todos os traces de referência rodam a cada promoção; o primeiro passo de qualquer regressão é o diff do bloco fixo de configuração entre o log bom e o ruim. |
| Commits com 5–8 efeitos e até +4.313 linhas (`5531e8c5`, `f334540b`, `d45aa989`); o pânico do Ocarina só foi isolado porque existia chave por otimização (`56a4d2dc`) | 1 efeito por commit; toda otimização — CPU **e GPU** — nasce desligável por nome; `git bisect run` sobre replay de trace. |
| Experimento isento de testes morando na branch de integração quebrou a verificação alheia por 3 dias (`6fc7c346`) | Experimento vive em branch própria; na integração o comando único continua verde. |
| Rotas de automação com esperas em quadros e limiares por máquina; a automação mascarou um pânico que era 100% pela via normal (`3f9b7fbb`) | Rota espera condição do guest, não tempo; medição por replay; 1 partida pela via normal antes de promover. |
| Ruído entre rodadas maior que o efeito: no pacote de 09/12, Ocarina 52,8–55,7 FPS com um ponto em 40,7 e cauda `>40 ms/min` em dois patamares (1–2 e 15–26), em árvore suja — não dá para separar ruído de mudança | Ruído é amostrado **durante** a rodada e ela sai marcada `noisy` (`Longshot/docs/dev/developing.md:241-247`). Efeito menor que o ruído entre rodadas mede-se por A/B alternado dentro da mesma rodada, descartando os quadros de transição (`Longshot/host/hos_ab.c:1-18`) — só para chave que pode mudar entre dois usos sem invalidar o que o outro lado construiu. |
| "Passou" que pulou | Pulo não é verde (`Longshot/docs/dev/standards.md:90`): caso pulado falha o comando único, e o replay em lavapipe prova que rodou — dispositivo, validação ligada e contagem > 0 (`Longshot/tests/run_vulkan_fixtures.py:1-5`). |
| Logs dentro do git (branch de 408 MiB) e regra de retenção que apagava a sessão em curso | Logs ficam fora do repositório, com retenção definida desde o primeiro dia. |
| Tabelas mantidas à mão envelhecem (índice de código tocado 73 vezes, tabela de sites de estatística vermelha) | Tabela é gerada do código ou não existe — vale também para as citações de commit deste documento nos repositórios conectados (`VibeRden`, `Vibeden`, `xLichx`, `xFritchx`): um check confirma que cada hash resolve (excluindo explicitamente builds locais sujos marcados como tal, ex. `da30d06`, e terceiros externos não montados). |

### 13.1 Aceite de caches e custo do quadro

Em `verify`, comparar a decisão pura otimizada com a derivação completa sobre a mesma entrada
antes da emissão (evitando duplicar o efeito). A referência ignora o resultado guardado. Comparar
a seleção ordenada de recursos, os intervalos e os conteúdos necessários, incluindo a origem dos
bytes. Aceitar quantidades distintas de cópias quando equivalentes. Executar o efeito uma vez e
conferir os bytes produzidos e os pixels depois do efeito em replay separado (§9.1, §10.1). Na
primeira divergência, preservar a evidência, invalidar o benchmark e usar a referência se ainda for
seguro.

Casos mínimos no componente real, conforme cada consumidor entrar em uso.

- Banco A → B → A sobre as mesmas imagens com índices permutados, entrada repetida e nula.
  Alterar uma entrada sem mudar a base da tabela. Repetir com render target reescrito sem
  mudar os descritores e com view recriada sem mudar os texels. Verificar ordem, pixels e
  motivos de invalidação. Contar resoluções e uploads para detectar trabalho repetido.
- Buffer lido duas vezes com alteração intermediária (§8.5, D5). Incluir escrita parcial
  por outra VA, com versão antiga em voo e bytes sentinela fora da região escrita.
- Buffer → textura e imagem → buffer com overlap parcial, aliases virtuais e duas views
  de formatos distintos. Comparar bytes e pixels com um modelo independente em RAM.
- Escrita CPU no meio de um bloco produzido pela GPU, com sentinelas nos dois lados.
  Repetir com remapeamento durante espera e upload de uma única camada.
- Handles distintos sobre bytes comuns e camadas disjuntas da mesma imagem. Verificar tanto
  o conflito detectado quanto a ausência de cópia desnecessária no caminho granular.
- Evicção com produtor vivo, descritor em uso, cancelamento antes do submit e reciclagem
  após fence. Forçar pressão entre publicação e gravação. Conferir retenção antes da
  fence, saldo de memória ao fim da sessão e rejeição da geração antiga.
- Atlas gravado uma vez com pipeline atrasado e lido vários quadros depois. Conferir a
  primeira utilização e a reutilização após aquecimento, inclusive sob pressão de VRAM.
- Sob orçamento artificial pequeno, alternar upload de textura e uso de buffer no mesmo
  heap. Liberar uma fatia e reutilizá-la sem alterar a reserva do bloco. Forçar falta de
  espaço com um lote em voo, depois com um pedido mínimo que sozinho excede o limite.
  Conferir progresso após a fence no primeiro caso e erro sem repetição
  no segundo. Verificar saldo ao cancelar, bytes do produtor e pixels contra o replay
  com folga. Repetir sem estimativa do driver.

**Medição.** No nível de diagnóstico de §10.2, agregar no dono, sem formatar por draw.
Por janela, separar validação gráfica por draw e compute por dispatch. Sem operações
da classe, registrar “sem amostra”. Contar entradas examinadas, bytes comparados e
acertos/tentativas de banco e de descritor separadamente.
Por motivo de descarte, contar bytes liberados e reconstruídos para o mesmo lastro e
representação na janela. Medir o custo de reconstrução antes de sofisticar a seleção.
Se um acerto exigir quase todo o trabalho da resolução direta, manter o caminho simples.

Separar compilação fria e execução aquecida. Correlacionar esperas
com o trabalho que as satisfez até o present. Medir o caminho crítico sem somar tempos
sobrepostos entre threads nem subtrair relógios de CPU e GPU sem calibração. Sem evidência
suficiente, declarar o trecho desconhecido. Registrar por cena bytes reenviados, lidos de
volta e aposentados, pico residente, misses por motivo, custo por draw, p95/p99 e 1% low.
Uma queda local de barreiras ou misses só justifica promoção com ganho acima do ruído, ou por
habilitar outra mudança (`AGENTS.md` §4), e com imagem validada nas duas famílias de GPU.

**Validação em 8 GB (§7.4.2).** Em dois logs de FE no Vibeden `8f45ec8666` (uma execução
por configuração, 15.282 MiB informados pelo log), o último uso amostrado passou
de 5.769 a 4.376 MiB com `EDEN_GC_V2` e `EDEN_TC_ASYNC_GC` registrados juntos na segunda
execução. O censo de imagens caiu 552 MiB. Isso motiva medir a reserva além das imagens.
Os logs não isolam as causas nem comprovam equivalência visual ou funcionamento em 8 GB.

Na placa física de 8 GB, repetir a mesma carga fria, a cena aquecida e o retorno à cena
após uma troca de área. Separar pico de carga e patamar por heap. Correlacionar crescimento
de blocos, temporários em voo, esperas e reconstruções com a cauda do quadro. Comparar
com a referência de mesma qualidade (§9.1), inclusive na primeira reutilização. Aceitar
menor pressão como ganho se a redução superar o ruído, com bytes e pixels corretos e sem
regressão de fluidez além do ruído. Se o pool ou a coleta antecipada só aumentarem o
retrabalho, manter a solução simples. Limite simulado testa a decisão, sem validar o driver.

---

## 14. Aceleração de Bring-up: Detecção e Implementação de Serviços e Shaders

A maior parte do tempo para abrir jogos novos (Switch 1 no andaime e Switch 2 na Fase 2) é gasta
descobrindo **qual serviço HOS / `nvdrv` faltou** e **quais shaders falharam na tradução ou na
imagem**. Em vez de caçar esses erros em logs de texto, o `VibeRden` fixa essas duas costuras
desde a Fase 0/1 (ver comandos em [`docs/tools.md`](tools.md)):

### 14.1 Serviços HOS, SVCs e `nvdrv` (`viberden-hos` + `viberden-cli inspect`)
1. **Despacho declarativo por tabela + catálogo de nomes:** cada serviço em `viberden-hos` declara
   seus comandos numa tabela tipada `(cmd_id, nome, status: Implemented | StubOk | Unimplemented)`.
   Nomes de comandos ainda não implementados vêm de um catálogo declarativo em `viberden-hw-spec`
   (referenciado a partir de `Vibeden` / `switchbrew` / `libnx`), evitando "unknown cmd 47" opaco.
2. **Inspeção estática pré-boot (`viberden-cli inspect`):** lê o cabeçalho NPDM (ACI0 / Service
   Access Control, layout de memória) e referências de serviço nos NSOs do jogo para listar **antes
   mesmo de abrir o título** quais serviços existem vs faltam em `viberden-hos`.
3. **Relatório estruturado de lacunas (`ServiceGapReport`):** toda abertura de serviço ausente
   (`sm::GetService`), comando IPC não implementado/stubado, `SVC` ausente ou ioctl `nvdrv`
   desconhecido é deduplicado em memória (sem spam de log, respeitando `LogBudget`) com:
   - nome do serviço, `cmd_id` e nome do catálogo;
   - layout exato da requisição CMIF/Tip (bytes de raw input, contagens de buffers A/B/C/X, handles
     copiados/movidos e amostra curta do payload);
   - contagem e **marcador de causalidade** quando um `svcBreak`, exceção fatal ou travamento
     ocorre logo após aquela chamada — colocando no topo do relatório o **1º gap bloqueante**.
4. **Caminho rápido de implementação:** cada lacuna traz os dados exatos para cruzar com a
   referência (`Vibeden`/`xLichx`), implementar na tabela declarativa com validação de entrada no
   ponto de consumo e adicionar teste unitário CMIF puro sem precisar abrir o jogo.
5. **Fatos de plataforma num só lugar (`viberden-hw-spec`), cada um com duas fontes.** Para o
   Switch 2: 6 núcleos da aplicação (§5.1); contador a 31,25 MHz, contra 19,2 MHz no Switch 1
   (`Vibeden/src/core/hle/kernel/svc/svc_info.cpp:225`, `Longshot/host/hos.h:158`); 9.809 MiB de
   memória da aplicação no arranjo de 12 GB
   (`Vibeden/src/core/hle/kernel/board/nintendo/nx/k_system_control.cpp:136`,
   `Longshot/host/hos_mem.c:120-121`). *As duas fontes não são comprovadamente independentes.*
   `CNTFRQ_EL0`, conversão de tick e `svcGetInfo` leem o mesmo fato: converter com 19,2 MHz deixou
   as esperas 1,63× mais longas (`Longshot/host/hos_thread.c:2119-2122`), e o SDK aborta na
   inicialização se a frequência não for 31.250.000 (`Longshot/host/mkw_glue.c:1010-1011`).
6. **Casos-semente de regressão do kernel**, cada um um defeito real do `Longshot`, escritos como
   teste puro antes do primeiro jogo: o bit "há waiter" é gravado antes de soltar o mutex
   (`Longshot/host/hos_svc.c:182-185`); a passagem de mutex é CAS, não store simples (`:214-216`);
   `QueryMemory` devolve o vão livre inteiro (`:376-381`); só página recém-mapeada lê zero
   (`Longshot/host/hos_mem.c:596-602`).
7. **Micro-fixtures sintéticos do próprio repositório (loader/kernel/CPU):** pequenos pacotes NSO,
   NPDM e RomFS montados em Rust a partir de poucas instruções A64 codificadas em teste (sem
   toolchain C), para rodar testes unitários de regressão de loader + kernel + CPU na nuvem sem ROM
   (inspirado em `Longshot/builder/crates/synthetic-game/src/lib.rs:1-16`, mas estritamente como
   micro-fixtures de teste — **sem** virar um "jogo sintético" que duplique `nxdiag`/`amberlith`).
8. **Chamadas implementadas também contam:** histograma por SVC e por comando atrás de chave
   barata, entrada do orçamento de §5.3 (`Longshot/host/hos.h:17-33`).

### 14.2 Shaders Maxwell / Ampere (`viberden-shader` + `viberden-cli shader`)
1. **ISA declarativa com cobertura total de bits + oráculo `nvcc -cubin`/`nvdisasm`:** instruções Maxwell
   e Ampere são descritas em tabelas de encoding/máscara/campos em `viberden-shader` (em vez de
   `switch`es gigantes que ignoram bits). Qualquer bit não modelado produz diagnóstico estruturado
   (`UnknownOpcode` / `UnmodeledFormBit` com PC, palavras brutas 64/128-bit, estágio e hash do
   programa). Para opcodes Ampere, o montador da NVIDIA para `sm_86` mais `nvdisasm` serve de oráculo **de
   codificação e ordem de registradores, não de semântica** (o `xLichx` faz isso com
   `nvcc -cubin -arch=sm_86` em `tools/nx2/nvd_cubin.py:32`; exige o CUDA toolkit, ausente na
   nuvem por padrão) e gera teste unitário focado.
2. **Varredura estática pré-boot (`viberden-cli shader scan`):** extrai contêineres de shaders
   embutidos nos arquivos do jogo (NVD/NVSH/etc., inspirado em `xLichx/tools/nx2/sweep_static_shaders.py`),
   executa decodificador + IR + SPIR-V + `spirv-val` e produz um **ranking de opcodes/formas
   faltantes por frequência** em segundos, sem jogar até a cena.
3. **Pacote auto-contido e dump "zero-recompile" (`.vrshader` / `dump_shader`):** qualquer shader
   recusado ou consultado por `<hash|gpu_va>` salva numa única pasta: SASS bruto + disassembly +
   IR Ampere + SPIR-V + ambiente de constantes/descritores + motivo exato — eliminando ciclos de
   adicionar logs temporários `[Diag...]` e recompilar.
4. **Sweep offline paralelo (`viberden-cli shader sweep`) + watchdog de complexidade:** recompila
   milhares de `.vrshader` em paralelo na nuvem (sem GPU, sem janela, sem jogo), valida com
   `spirv-val` + testes estruturais do emissor, compara `antes → depois` garantindo zero regressões
   e dispara o watchdog se qualquer passe ultrapassar ~200 ms.
5. **Isolamento visual ao vivo + RenderDoc + validação AMD offline:** `viberden-control` expõe
   `reject_shaders` (bissecção binária por hash de 16 dígitos hex ao vivo), `frame_dump` (pass a
   pass com inputs/outputs) e `capture_rdc` (quadro do guest no RenderDoc, para apontar o
   draw/dispatch exato, descritores, constantes e histórico de pixel da **primeira divergência**);
   o SPIR-V gerado é compatível com verificação offline em RADV/ACO.

---

## 15. Porte para Android

**O que existe** (jogos de 64 bits do Switch 1, num app e pela linha de comando; como montar e rodar: [`tools.md`](tools.md) §10):

- **CPU:** `--cpu nce` (`viberden-cpu-nce`) roda o código do guest nos núcleos do telefone. O endereço do guest é o do host,
  então o processo do guest fica entre `NATIVE_GUEST_START` e `NATIVE_GUEST_END` (64 a 256 GiB), e o HOS só entrega endereços
  dali (`HOS_ASLR_START_39`, `HOS_VA_LIMIT_39`). O código que roda é uma cópia com `SVC`, `IC IVAU` e os registradores de
  sistema do host trocados por paradas (`patch.rs`); o `GuestMemory` guarda os bytes originais. Exclusivos rodam como estão e
  só param em página fechada: o host a abre e o guest repete o par.
- **Entrada e saída do guest** são por sinal: entra por `rt_sigreturn`, sai por parada, falta de página ou `SIGUSR2`. O
  tratador só guarda os registradores e volta ao host; o interpretador executa a instrução que parou. Uma parada custa 3,0 µs no
  OnePlus 7 e, em *Link's Awakening*, elas somam menos de 1 % do tempo dos três núcleos (165 s). Por isso as chamadas e a leitura
  do relógio sem sinal, como no Eden, ficam para depois: um jogo com dez vezes mais paradas mudaria isso.
- **Interpretador:** executa cada acesso que para numa página fechada, então precisa conhecer todos os loads e stores do
  Cortex-A57; `viberden-cpu-nce/tests/native.rs` compara os dois no aparelho.
- **Memória do host para o guest** (`copy_aarch64.rs`) copia por registradores inteiros e em ordem: byte a byte, outro núcleo
  via valores pela metade.
- **GPU:** o driver vem de um arquivo (`VIBERDEN_VULKAN_DRIVER`), aberto pelo símbolo `HMI`, sem o carregador do Android. Ele
  não tem superfície nem *swapchain* (`HeadlessSurfaceKind::None`), então a imagem só sai por `--frame-tcp`. A thread da GPU só
  põe a cópia do quadro na fila e o jogo recebe a tela de volta; quem envia o quadro espera por ela (`present_copies.rs`). Com
  dois a caminho (`present_places.rs`), o jogo espera no próximo.
- **Conjunto rápido:** o mesmo do PC, menos `gpu_clock=held`. Segurar o clock com dispatches custa mais do que rende numa placa de
  telefone: no save de *Echoes of Wisdom* (OnePlus 7), 25,3 e 24,9 FPS com ele, 29,7 e 29,0 sem. O que derrubaria: um telefone em
  que o driver deixe o clock baixo com a placa ocupada.
  O Adreno 6xx não tem subgrupos no fragmento: ali o pixel lê o quad pelas derivadas do host e, no resto, é a única faixa
  ativa do grupo, estado normal no console (`lower_quad.rs`).
- **App** (`android/`, Java sem Gradle): roda a CLI como processo próprio, porque a arena do guest e os sinais do NCE não
  cabem no processo do runtime Java. Recebe os quadros e manda os botões pelo `--frame-tcp`; fecha pelo `--control-pipe`. Em
  segundo plano congela o processo com `SIGSTOP`, já que a CLI não tem `pause`. Títulos e ícones vêm do `library-scan`.
- **Som:** `AAudio` (`viberden-audio-host/src/aaudio.rs`), uma thread que mistura e escreve no ritmo do aparelho.
- **Leitura de arquivo ocupa o núcleo do guest:** o pedido é atendido na thread do núcleo, e as outras threads do jogo nele esperam
  (no console a que lê dorme).
- ***Kirby's Dream Buffet* lê um objeto que ainda não existe** (endereço `0x8`, `pc=main+0x7f23ec`): a corrida é do jogo, e quem o
  mantém de pé é `unmapped_access=zero` (§6.1). Ele roda `InitializeBaseSystem`, que cria a pausa, e `InitializeInfo`, que lê dela,
  ao mesmo tempo em dois núcleos. Medido no OnePlus 7: a pausa nasce 97 a 111 ms depois do início e é lida aos 28 a 31 ms. A
  primeira é quase só memória (o alocador do jogo enche cada bloco novo com `0x7FBFFFFF`, `main+0x885c68`); a segunda é só cálculo, e
  o telefone calcula bem mais rápido que o console (hipótese: lá a ordem sai certa por isso). No PC sai certa porque o JIT ainda
  traduz a segunda. Mudar a ordem pelo emulador não bastou: liberar a trava do kernel, um processador por núcleo, páginas sempre
  residentes, núcleos pequenos. O Eden abre o jogo no mesmo telefone porque o NCE dele pula a instrução que falhou, sem avisar
  (`arm_nce.cpp:124`).
- **O Android devolve memória preparada:** página só lida é a primeira que o kernel descarta (no OnePlus 7, 3,4 GB residentes viram
  3,2 em 25 s), e com um quarto da RAM reservado sobram de 1 a 2,5 GB sem preparo.
- **Falta:** jogos de 32 bits (recusados com `nce`), atualizações, DLC e configurações no app, *swapchain* direto (hoje cada
  quadro ainda passa pela CPU, fora da thread da GPU) e desempenho.

O porte **não é meta das Fases 0–2** (`PRINCIPLES.md`: um backend, uma plataforma até rodar). O resto desta
seção reserva costuras que hoje custam um tipo ou um parâmetro e depois custariam uma
reescrita. Android continua em Vulkan: é uma segunda **plataforma**, não um segundo backend, então
"sem RHI" segue valendo. Referência para a hora do porte: o `Vibeden` tem frontend Android
(`src/android`, JNI) e execução nativa do guest (`src/core/arm/nce`).

*Grau:* o que cita `arquivo:linha` ou "medido" foi conferido nesta revisão; o que diz "de memória"
é hipótese a conferir no porte.

| Diferença do host | Onde liga | Reservado agora | Fica para o porte |
| --- | --- | --- | --- |
| **Página do host de 16 KiB** contra 4 KiB do guest. O Google Play exige suporte a 16 KB de apps com código nativo que miram Android 15+ (documentação consultada em 2026-12-09); o código herdado aborta fora de 4 KiB (`Vibeden/src/common/host_memory.cpp:628`) | `viberden-host-mem`, `PageLedger` (§7.2) | Estado lógico sempre em página do guest (`PageIndex`, 4 KiB); o plano de proteção é em `HostPage`, de tamanho **sondado em execução, nunca constante**; uma página do host fica armada se qualquer página do guest dentro dela precisa; região do guest que não alinha à página do host cai na MMU em software (o caminho de referência). Os testes puros do ledger rodam com página do host de 4, 16 e 64 KiB | Medir o custo das faltas falsas por armar a mais |
| **Espaço de endereços do host menor que a arena** (muitos SoCs dão 39 bits ao processo — de memória; o `Vibeden` já escolhe entre mapas de 36 e 39 bits em `host_memory.cpp:530`) | arena fastmem de `viberden-host-mem` | O tamanho da arena é capacidade sondada, com cobertura parcial e queda contada na MMU em software; ninguém fora de `host-mem` calcula `base + endereço do guest` | Layout de endereços para execução nativa |
| **CPU do host AArch64** | `CpuCore` (§6.1), `cpu_backend` | `CpuContext` e a ABI C `v1` não têm campo de x64; os nomes de `cpu_jit_off` pertencem a um backend; o enum `cpu_backend` tem lugar para `dynarmic-arm64` (o backend existe na árvore: `Vibeden/src/dynarmic/src/dynarmic/backend/arm64/`) e para execução nativa; o oráculo compara qualquer backend contra `InterpA64`, então serve ao porte sem mudança; toda ilha SIMD tem a referência escalar | Construir o backend arm64; decidir execução nativa por medida |
| **Memória fracamente ordenada** (ARM) contra TSO (x86) | todo código lock-free (§5.3, §2) | `loom` obrigatório e nenhuma ordenação relaxada "porque no x86 funciona"; preenchimento de linha de cache por um tipo único (`CachePadded`), não pelo literal 64 | TSan em arm64 |
| **Falta de página só por sinal**, sem VEH; o runtime Java instala o próprio tratador de `SIGSEGV` (de memória) | §6.3 item 4 | Já reservado: o caminho único pelo tratador POSIX do `dynarmic`, com "o tratador só desvia", é o caminho do Android — e a nuvem Linux o exercita desde a Fase 1 | Encadeamento com o tratador do runtime |
| **GPU móvel**: Adreno, Mali e Turnip, arquitetura em tiles, lacunas de formato (BCn ausente em muitas — de memória) e de extensões; o `Vibeden` carrega driver alternativo por `libadrenotools` (`src/android/app/src/main/jni/native.cpp:179`) | `viberden-gpu-vk`, tabela de quirks e porta de fabricantes (§8.2.1), `GpuOp` (§8.1) | Tudo além da baseline é consultado num snapshot único `DeviceCaps` (dado, logado), nunca por `cfg(target_os)` dentro de decisão; suporte a formato é tabela com substituto declarado e contado; a porta de fabricantes é uma matriz que aceita linhas; `actually_written_attachments` e load/store corretos ficam no `GpuOp`, porque em tiles cada quebra de render pass custa uma ordem de grandeza a mais (de memória) | Conferir a baseline Vulkan 1.3 nos aparelhos-alvo; quirks Adreno/Mali; transcodificação de textura |
| **Superfície e ciclo de vida**: o sistema destrói e recria a superfície quando o app sai de frente, gira a tela, pausa e mata o processo (de memória) | `viberden-control` (§11.1), `PresentTarget` (§8.4) | `NativeWindowHandle` é enum com lugar para janela Android (`Vibeden/src/video_core/vulkan_common/vulkan_surface.cpp:52`); a sessão sobrevive a `detach_surface` por tempo indefinido sob política declarada (pausar o guest ou descartar presents contados) — nunca uma espera de present sem superfície; `pause()` tem latência limitada a partir de qualquer estado | JNI e o app |
| **Frontend Kotlin por JNI** | ponte C de `viberden-control` (já prevista para o Qt) | A ABI C é a única superfície de frontend; nada depende do servidor de depuração; a origem de sobrescrita de política é abstrata (env/CLI no desktop, configuração entregue pelo controle no Android) | O app |
| **Arquivos por descritor**, não por caminho (armazenamento com escopo — de memória) | `load_title`, loaders de `viberden-hos`, saves, caches, logs | `TitleSource` = caminho, descritor ou VFS; o núcleo nunca abre caminho por conta própria: todo I/O de host passa por um `HostFs` entregue na criação da `Session` (caminho frio, `dyn` permitido); diretórios de cache, save e log são parâmetros | Implementação sobre o provedor de documentos do sistema |
| **RAM e energia**: aparelho de 8–16 GB contra guest de 12 GB; núcleos desiguais e limite térmico | `GuestMemory`; ponto único de criação de threads (§5.3) | Preservar o layout do guest com reserva virtual e alocação ao toque. Em memória unificada, RAM do guest, JIT, recursos GPU, caches e buffers de streaming dividem o orçamento físico disponível. Contar alocações compartilhadas uma vez e respeitar também os limites por heap (§7.4.2). Posicionar threads por tabela de plataforma no ponto único | Em Android com 8 GB compartilhados, medir em aparelho real a pressão do sistema e os picos ao abrir, trocar de área, salvar e retomar (§9.2). Registrar por cena o que cabe com imagem correta. A pausa não garante tempo para concluir um save state em `onStop` |
| **Toolchain** | comando único de verde (§13) | `cargo check --target aarch64-linux-android` sobre os crates puros desde o primeiro dia (medido: passa na nuvem sem NDK para Rust puro e falha com dependência C — §2); o alvo consta do `rust-toolchain.toml` | NDK para a ponte C++ |
| **Trace portátil** | `.vrtrace` (§9) | O formato não carrega ponteiro nem tamanho de página do host e é little-endian fixo: um trace gravado no Windows reexecuta no aparelho — a primeira ferramenta do porte, valida o driver móvel sem CPU nem kernel | — |

**O que derrubaria estas reservas:** qualquer uma delas exigir indireção no caminho quente — aí
vira política medida, não costura.
