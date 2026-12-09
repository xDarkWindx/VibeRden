# Arquitetura do VibeRden

Documento vivo único do desenho arquitetural do **VibeRden** (atualizar no lugar quando uma
mudança estrutural alterar contratos, threads, fronteiras ou donos de estado; histórico fica no
`git`). Todo conteúdo aqui é subordinado a [`PRINCIPLES.md`](../PRINCIPLES.md).

---

## 1. Escopo, Alvos, Licença e Escada de Bring-up

### 1.1 Decisões fundacionais (evidência e critério de derrubada)

| Decisão | Escolha | Evidência / porquê | O que a derrubaria |
| --- | --- | --- | --- |
| **Linguagem do núcleo** | **Rust** (workspace multi-crate) | Mesmo compilador na nuvem e no Windows (`cargo check --target x86_64-pc-windows-msvc`); dono por thread e posse verificados em compilação; crates puros `#![forbid(unsafe_code)]`; elimina divergências de compilação C++/MSVC. | Custo de tradução dos protocolos dos forks C++ travar o bring-up por meses ou inviabilidade prática da ponte FFI para `dynarmic` no Windows. |
| **Console inicial (andaime)** | **Switch 1 (64-bit) como andaime de bring-up** com critério de saída fechado; **Switch 2 (NX2)** como alvo principal logo após fechar o critério | Switch 1 possui oráculo externo (homebrew aberto `libnx`/`deko3d`, documentação pública, hardware real e emuladores maduros). Switch 2 compartilha linhagem de kernel, serviços, GPFIFO, motores e macros, mas hoje só tem outros forks como referência. | Existir forma prática de rodar código de teste controlado em hardware Switch 2 real como oráculo. |
| **CPU / JIT** | **Interpretador AArch64 puro em Rust (oráculo)** + **`dynarmic` A64 via FFI** atrás da mesma interface; **JIT próprio só se medido** | Interpretador puro sozinho é lento demais para chegar a jogos pesados e gravar traces; escrever JIT próprio do zero consome anos antes de desenhar um quadro. Ter ambos atrás da mesma interface dá oráculo diferencial (`verify`) desde cedo. | `dynarmic` se mostrar teto medido de desempenho/compatibilidade sem correção viável, ou FFI/fastmem se mostrar instável no Windows. |
| **Plataforma e backend (Fase 1)** | **Windows x64 + Vulkan direto (`ash`, sem RHI)** + CLI/janela mínima; crates puros e replay headless também no Linux | Validação real de driver e desempenho ocorre no Windows + GPU real; crates puros e replay em lavapipe permitem verificação contínua na nuvem. Sem RHI até existir um segundo backend real. | Necessidade imediata de segundo backend gráfico antes de fechar os jogos de referência. |
| **Frontend e Temas** | **Sem `egui` descartável na Fase 1**; núcleo nasce como biblioteca/serviço dirigido por `viberden-control` sem conhecer toolkit, preparado para acoplar o launcher Qt com temas (`Vibeden/src/yuzu/theme/`) depois | `src/yuzu/theme/` (~13,5k linhas) é quase totalmente desacoplado do núcleo e entrega skins/manifestos/overlay que `egui` não atende. Separar controle e superfície agora evita retrabalho. | Decisão explícita de abandonar temas Qt e adotar outro frontend definitivo. |
| **IR de Shaders** | **IR única no superconjunto Ampere**, com frontend Maxwell pequeno (andaime) e frontend Ampere/NX2 (principal) → backend SPIR-V puro | Evita repetir o lowering Ampere → Maxwell herdado dos forks e permite validar o backend SPIR-V já durante o andaime Switch 1. | Divergência semântica irreconciliável entre Maxwell e Ampere que exija IRs distintas (não observada no `Vibeden`). |
| **Licença** | **GPL-3.0-or-later** | Compatível com referência/derivação de fatos de hardware do `Vibeden`/`yuzu`, uso de `dynarmic` e reaproveitamento futuro de `src/yuzu/theme/`. | Mudança explícita de requisito de licenciamento pelo autor. |
| **Fluxo de branches** | `dev` (integração diária) + `main` (marcos validados) | Separa desenvolvimento incremental de marcos estáveis sem acumular histórico paralelo. | Preferência do autor por trunk único na `main`. |

### 1.2 Escada de bring-up e critério de saída do andaime Switch 1

1. **Fase 0 — Fundação fixa (antes de emular jogos):** workspace Rust, tipos de domínio e fatos
   separados, `Handle<Domain>`, ciclo de sessão sem globais, tabela de políticas + log efetivo,
   esqueleto de `viberden-control`, formato `.vrtrace` com trace sintético e replay headless.
2. **Fase 1 — Andaime Switch 1 (64-bit apenas):**
   - Homebrew sintético AArch64 (`libnx` / `deko3d`: memória, SVCs, IPC, clears, draws, texturas,
     compute, readbacks) passando no interpretador e no `dynarmic` com conferência diferencial.
   - 1 jogo 64-bit simples de Switch 1 abrindo com imagem certa no modo `exact`.
   - Captura e replay determinístico (`.vrtrace`) funcionando com **round-trip validado**
     (`replay --record --record-from N` reproduzindo hashes idênticos).
   - **Fora de escopo nesta fase (proibido gastar tempo):** A32, otimizações de desempenho em
     Switch 1, compatibilidade ampla de catálogo Switch 1.
   - **Critério de saída:** os 3 itens acima verdes → Switch 1 congela como suíte de regressão e
     **Switch 2 (NX2) vira o alvo de primeira classe**.
3. **Fase 2 — Switch 2 (jogos de referência em ordem):**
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
                                │ usa apenas viberden-control + NativeSurface
┌───────────────────────────────▼────────────────────────────────────────────┐
│ CAMADA 1 — Crates Puros (#![forbid(unsafe_code)], testáveis em qualquer OS)│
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
└───────────────────────────────┬────────────────────────────────────────────┘
                                │ traits/interfaces finas sem despacho quente
┌───────────────────────────────▼────────────────────────────────────────────┐
│ CAMADA 2 — Ilhas `unsafe` Explícitas (cada bloco exige `// SAFETY:`)       │
│   viberden-host-mem       RAM do guest, fastmem (VEH/SIGSEGV), page traps  │
│   viberden-cpu-dynarmic   ponte FFI C para dynarmic A64 (sem panic em FFI) │
│   viberden-gpu-vk         Vulkan direto (ash), caches físicos, swapchain   │
│   viberden-audio-host     (quando entrar) saída de áudio do host           │
│   viberden-video-dec      (quando entrar) FFI de decodificação (NVDEC)     │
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
- **Fatos de hardware (`viberden-hw-spec`):** registradores, offsets, bitfields, formatos e hashes
  de macro são declarados como dados (não copiados como código imperativo do `Vibeden`) e
  conferidos contra segunda fonte (`rnndb` / `deko3d`) sempre que aplicável.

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
contadores em `SessionDiscards` / `SessionViolations` e emite log `[Session]`.

---

## 4. Verdade, Fatos Separados e Generational Handles

### 4.1 O guest é a verdade
Todo objeto mantido pelo emulador no host declara explicitamente um de dois papéis:
- **`HostRole::Cache`:** cópia acelerada de bytes cuja verdade está na RAM do guest. Pode ser
  descartado e reconstruído a qualquer momento sem perda de corretude.
- **`HostRole::Producer`:** contém dados escritos pela GPU (render target, storage image, storage
  buffer, query result) ainda não devolvidos à RAM do guest. **Possui obrigatoriamente um caminho
  de devolução (readback).** Descartar um `Producer` sem devolver bytes só é permitido atrás de
  uma política de mitigação declarada, com contador e alarme se a faixa for relida depois.

### 4.2 Um fato, um tipo/número (Os 10 fatos separados)
Nunca reutilizar uma "versão genérica" para fatos distintos. Todos são newtypes `#[repr(transparent)]`
em `viberden-types`, impossíveis de misturar acidentalmente em tempo de compilação:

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
    pub index: u32,
    pub generation: u32,
    _domain: PhantomData<fn() -> D>,
}
```
- 8 bytes (`Copy`, `Eq`, `Hash`), com domínio estático distinto por tipo: `BufferHandle`,
  `ImageHandle`, `ImageViewHandle`, `SamplerHandle`, `PipelineHandle`, `QueryHandle`,
  `ChannelHandle`, `AddressSpaceHandle`, `KernelObjectHandle`.
- Armazenados em arenas contíguas (`SlotMap<D, T>`) com vetor paralelo de `generation: u32`.
- Lookup com geração vencida nunca gera UB nem ponteiro pendente: retorna `Err(StaleHandle { ... })`
  e contabiliza evento.

### 4.4 Decisão pura, preparação idempotente e validação por valor lido
- **Decidir é puro e devolve motivo:** funções como `decide_buffer_action(...) -> (BufferAction,
  DecisionReason)` vivem em `viberden-memory-model` / `viberden-gpu-core`, sem I/O e sem Vulkan.
- **Preparar/sincronizar é idempotente:** preparar bindings/barreiras duas vezes para o mesmo
  estado produz o mesmo resultado; emissão de efeitos colaterais (draw, dispatch, query, marcação
  de escrita) ocorre num passo terminal único que não se repete.
- **Resultado guardado vale pelo que leu:** toda entrada de cache/memo guarda o `ContentEpoch`,
  `MappingEpoch`, `ViewGen` ou hash do que efetivamente leu, nunca confiando cegamente numa
  notificação que pode não chegar.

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
│ (1..4 cores HOS;     │        (canal SPSC/MPSC por valor)│  ┌──────────────────────┐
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

### 5.2 Matriz de propriedade: quem escreve o quê e como cada dado cruza

| Dado / Estado | Único escritor (dono) | Quem lê | Como cruza threads |
| --- | --- | --- | --- |
| `SessionLifecycle` (estado) | Control Thread | Todas as threads | Atômico `Acquire`/`Release` (transições monotônicas) |
| Registradores CPU + contexto AArch64 | Própria Guest CPU Thread | Control Thread (somente pausada/snapshot) | Pause barrier + cópia de `CpuContext` por valor |
| Objetos de Kernel HOS / Scheduler / Timers | Kernel (sob trava dedicada da tabela de objetos, sem tocar GPU) | Guest CPU Threads, Host Timing | `KernelObjectHandle` / `TimerOwnerHandle` (generational — descarta com contador evento de dono expirado; `xFritchx 34058ce`) |
| RAM física do guest (`GuestMemory`) | Guest CPU Threads, HLE Services, GPU Reference (readback) | Guest CPU + GPU Reference | Memória compartilhada sob **contrato de coerência** (write-watch + read-trap/wait por `GpuFenceSeq`) |
| `CpuWriteLog` (escritas em páginas observadas) | **`WriterId::CpuCore(n)` e `WriterId::HleService(n)` isolados** (1 fila SPSC por escritor — preserva W1; `Vibeden 7d9a21e3`) | GPU Reference Thread (drena na ordem antes de consumir) | Canal SPSC por escritor (`#[repr(align(64))]`) de faixas `(GuestPAddr, len, ContentEpoch)` |
| `GpuProducerPages` (faixas com dados GPU não devolvidos) | GPU Reference Thread | Guest CPU Thread (via proteção de página / pré-filtro atômico) | Publicação por página (`Release`/`Acquire`) + wait nomeado em `GpuFenceSeq` |
| Submissões GPFIFO / ioctls `nvdrv` / maps | Guest CPU Threads (via `nvdrv`, validando índices/contagens/syncpoints na entrada; `xLichx 0288882`, `e22a512`) | GPU Reference Thread | Canal MPSC de comandos por valor (`GpuCommandPacket`) com `WorkSeq` |
| `AddressSpace` (GMMU/SMMU), Engines, Macros, Caches GPU, `VkCommandBuffer` | **Exclusivamente GPU Reference Thread** | **Nenhuma outra thread acessa diretamente** | Outras threads recebem apenas publicações (`PublishSeq`, `GpuFenceSeq`, `DepTicket`, snapshots) |
| Tarefas de compilação de shader | GPU Reference Thread envia; Shader Pool produz | GPU Reference Thread consome | Mensagem por valor: `(ShaderKey, Bytes, TranslateConfig) → CompiledSpirv/Pipeline` |
| Fila de Present (`PresentQueue`) | GPU Reference Thread produz; Compositor/Swapchain consome (fora da trava de syncpoint; `Vibeden f43c9dce`) | Guest (`vi`/`vi2`) recebe liberação | Token de backpressure (`PresentSlotId`, `GpuFenceSeq`): slot só volta ao guest após leitura concluir |
| Métricas e estado para UI/CLI | Cada thread atualiza seus contadores locais/atômicos | Control / UI Thread | Snapshot imutável `TelemetrySnapshot` (`PublishSeq`) lido em baixa frequência |

### 5.3 Regras de espera e evolução pós-trace
- **Espera sempre nomeada no caminho do quadro:** toda espera especifica a condição exata
  (`wait_work(WorkSeq)`, `wait_fence(GpuFenceSeq)`, `wait_dep(DepTicket)`,
  `wait_present_slot(PresentSlotId)`). Proibido `drain_all` durante o quadro.
- **Dreno global (`drain_all`):** permitido **somente** em `Shutdown`, `Reset`, recuperação de
  `VK_ERROR_DEVICE_LOST` e fronteira de início de captura de trace (`TraceSnapshot`).
- **Como o modelo evolui depois de traces reais (sem quebrar donos):**
  - Se traces reais provarem teto de CPU na GPU Reference Thread, o estágio `Puller/Motores` pode
    ser destacado para uma thread `GpuFront` enviando pacotes `GpuOp` por valor via anel SPSC para
    `GpuBack` (que continua dona exclusiva dos caches), mantendo o modo `exact` (1 thread) intacto
    atrás de política (`gpu_threading=exact|split|verify`).
  - Se gravação Vulkan virar teto medido, uma `GpuRender` thread consome pacotes imutáveis de
    `Handle<Domain>` + parâmetros copiados emitidos por `GpuBack` — **nunca ponteiros para caches**.

---

## 6. CPU, Oráculo Diferencial e Fronteira FFI (`dynarmic`)

### 6.1 Interface única `CpuCore`
Tanto o interpretador puro (`viberden-cpu-interp`) quanto o JIT (`viberden-cpu-dynarmic`) expõem
exatamente o mesmo contrato (selecionado via enum fechado, sem `dyn` no caminho quente):
- `run(&mut self, env: &mut impl CpuEnv) -> HaltReason`
- `step(&mut self, env: &mut impl CpuEnv) -> HaltReason`
- `context(&self) -> CpuContext` / `set_context(&mut self, ctx: &CpuContext)`
- `set_tpidrro_el0(&mut self, val: u64)`
- `signal_interrupt(&self)` (atômico, chamável de outra thread)
- `invalidate_cache_range(&mut self, addr: GuestVAddr, size: u64)` / `clear_cache(&mut self)`

### 6.2 Oráculo diferencial (`cpu_backend=verify`) e fuzzer (`viberden-cpu-oracle`)
- **Execução diferencial:** em testes unitários, homebrew e depuração de bugs de JIT, o modo
  `verify` executa o mesmo código em `InterpA64` e `DynarmicA64`, comparando `X0..X30`, `SP`,
  `PC`, `PSTATE/NZCV`, `V0..V31`, `FPCR`/`FPSR` e escritas em memória em fronteiras configuráveis
  (instrução, bloco ou SVC). Qualquer divergência para com dump do PC, opcode e diff de estado.
- **Fuzzer diferencial contínuo (`viberden-cpu-oracle`):** gera programas AArch64 aleatórios e
  compara `DynarmicA64` contra `InterpA64` antes de promover qualquer alteração no JIT/bridge
  (evidência: `Vibeden 2e77e2e`, criado após bugs sutis de regalloc/upperzero/flags derrubarem o
  Ocarina com `2002-6005`).
- **Bissecção em 1 build:** cada otimização do JIT/bridge é desligável por nome via política
  (`cpu_jit_off=...`), sem recompilar (evidência: `Vibeden 56a4d2d`, `a0992e8`).
- **Base do `dynarmic`:** partir da árvore `dynarmic` já otimizada do `Vibeden` (que ganhou
  `+21,4%` no FE em `f334540`, já com correções de `01f4803`..`8001497`), sempre validada contra
  `InterpA64`.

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
4. **Dono único do tratador de exceção (Fastmem):**
   - `viberden-host-mem` é o **único dono** do tratador de página do SO (VEH no Windows;
     `sigaction(SIGSEGV)` no Linux), instalado na inicialização da `Session` e removido na fase
     `DrainingBackend`.
   - Ao receber um fault num endereço dentro da arena fastmem da sessão:
     1. Se a página está armada para **write-watch** (CPU escrevendo em página observada pela GPU):
        registra escrita, **desprotege a página para estado *quiet*** até a GPU rearmar quando
        necessário (evidência: manter a proteção armada a cada store derrubou FE de ~50 para 6 FPS
        em `Vibeden/docs/status.md`), e retoma.
     2. Se a página está armada para **read-trap** (CPU lendo página `Producer` da GPU): espera o
        `GpuFenceSeq` da faixa, faz download para a RAM do guest, desarma a armadilha e retoma.
     3. Se o endereço não está mapeado no processo do guest: **não engole nem dá crash silencioso**
        — reencaminha via exceção estruturada do núcleo com log completo (PC, endereço, tamanho,
        layout de memória ativo e última falha `OutOfMemory` do kernel HOS se houver; evidência:
        `Vibeden f29acd0`, Bananza morrendo em ponteiro nulo sem log com `Memory_8Gb`).
5. **Vida útil:** o ponteiro da arena fastmem entregue ao `dynarmic` vive na `Session` e o objeto
   `DynarmicA64` é destruído na fase `StoppingProducers`, estritamente antes da liberação da
   `GuestMemory`.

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
  (com re-tradução caso `MappingEpoch` mude entre segmentos; evidência: `Vibeden 6dd9ce3d`,
  `cee8ec0e`, `5982c380`, `7c93c0e7`, `a95444c5`, `6c31a7ce` — 6 bugs num único dia por assumir
  continuidade GPU→física).

### 7.2 `PageLedger` limpo por sessão
Inspirado na lição do `Vibeden/src/video_core/page_ledger.h`, mas nascendo limpo desde o dia 1:
- Vive dentro de `Session` (alocado em chunks sob demanda para páginas de 4 KiB; chunks não
  tocados custam apenas um slot nulo) com **bitmap resumo em 2 níveis** para testes de faixa O(1)
  amigáveis a L1D/L2 e **estruturas planas (`RangeSet` contíguo + `SmallVec` na stack)** para
  batches de faixas (evidência: `Vibeden 3546580`, `41a5b1c`, `fd5128a4`, `588bab99`).
- Mantém **planos separados por fato e por domínio** (sem sobrecarregar um único inteiro):
  - `cpu_write_watch` (separado para `Buffer` e `Image` — escrita CPU que atinge somente buffers
    nunca sincroniza nem bloqueia o `TextureCache`; evidência: `Vibeden 2524207`, FE `116→0`
    catch-ups/s e `+5,5 FPS` no `1% low`);
  - `gpu_producer` (separado por `BufferProducer`, `ImageProducer`, `QueryProducer`) com
    `GpuFenceSeq` e `WorkSeq` — **fonte única de verdade para armar/desarmar read-traps**
    (evita read-traps órfãos ou desarmados por engano em `Vibeden 939d342d`, `48125fe2`,
    `b067a10c`);
  - `live_resources`: contagem/presença de recursos vivos por domínio;
  - `mapping_epoch`: `MappingEpoch` para detectar remapeamentos/aliasing.
- **Invariante de *quiet state*:** página com write-watch desprotege na primeira escrita CPU e só
  rearma quando a GPU voltar a cacheá-la (evita storm de page faults que derruba de ~50 para 6 FPS).
- **Mixing de endereços alinhados:** tabelas de hash / pools indexados por endereço de guest
  (alinhados a 256 B ou 4 KiB) aplicam bit-mixing obrigatório nos bits baixos para evitar colisões
  (evidência: `Vibeden 77c0ca4`, colisão 16× em `UniformPool` alinhado a 256 B).

### 7.3 Comportamento no modo `exact` (oráculo) e contrato de Readback/Landing
- Antes de cada operação GPU que lê faixas de memória, o estágio `Back` drena o `CpuWriteLog`
  pendente de todos os escritores (`CpuCore` + `HleService`), atualiza `ContentEpoch` das faixas
  tocadas e reenvia os bytes do guest aos caches afetados (separando eventos de buffer e textura).
- Quando a GPU escreve numa faixa (render target, storage buffer/image, query, DMA), a faixa é
  marcada como `Producer` com `WorkSeq` e `GpuFenceSeq`.
- **Leituras de volta em lote:** toda operação que precisa de múltiplas faixas (ex.: snapshot de
  listas escritas pela GPU ou readbacks agrupados) aceita uma fatia de faixas e submete uma única
  fence (`GpuFenceSeq`), nunca um `Finish()` por faixa isolada (evidência: `Vibeden 41a5b1c`,
  DK Bananza `674→119 Finish/s`, `33,78→40,03 FPS`).
- **Invariante de pouso seguro (mata corridas `SB2-B2` e `D1-B1` pela raiz):** todo readback
  carrega o par `(source_work_seq: WorkSeq, guest_content_epoch: ContentEpoch)` capturado na
  emissão:
  1. Ao pousar bytes na RAM do guest, **nunca** desmarca `gpu_producer` numa página cujo `WorkSeq`
     atual já seja `> source_work_seq` (nova escrita GPU venceu a cópia em voo; evidência:
     `Vibeden 384a544d`, `07291c61`).
  2. Ao pousar, aplica os bytes **somente** nas sub-faixas que não receberam escrita CPU desde
     `guest_content_epoch` (evidência: `Vibeden f9d2d0c9`, `a44d2ad0`, `a86c1f8c`).
- Se o guest lê pela CPU (via read-trap/callback) uma página `Producer`, o sistema espera o
  `GpuFenceSeq` correspondente, baixa os bytes exatos da GPU para a RAM do guest aplicando o
  contrato de pouso seguro acima e atualiza a visibilidade para `GuestAuthoritative`.
- Aliasing (múltiplos `GpuVAddr` ou views de formatos/dimensões diferentes sobre o mesmo
  `GuestPAddr`) resolve sempre via verdade em `GuestPAddr` no modo `exact`.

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
    GPFIFO + Puller + Macros + Registradores (dirty bitmasks)
    → valida contagens/offsets/tamanhos no ponto de consumo
    → emite `GpuOp` compacto em arena linear (WorkSeq + reads + bound + actually_written)
               │ (chamada direta em `exact`; anel SPSC só se medido pós-trace)
               ▼
  [2. Back — Coerência & Recursos]    viberden-memory-model + caches físicos
    Drena `CpuWriteLog` por core; resolve BufferCache, TextureCache, QueryCache, PipelineCache
    → decide uploads, downloads, barreiras e preservação de render pass (funções puras)
    → emite `RenderPacket` compacto contendo SOMENTE `Handle<Domain>` + offsets/estados copiados
               │ (chamada direta em `exact`; anel SPSC só se medido pós-trace)
               ▼
  [3. Recorder — Gravação Vulkan]     viberden-gpu-vk (`ash` direto)
    Consome `RenderPacket` sem consultar caches nem travar mutex
    → DONO ÚNICO do estado do `VkCommandBuffer` (reset automático a cada begin/submit)
    → lookup O(1) em tabela contígua `Handle → VkObject`
    → grava `VkCommandBuffer`, submete com timeline semaphore (`GpuFenceSeq`), alimenta GC
```

### 8.2 Invariantes estruturais de velocidade e anti-remendo (fixados no dia 1)
Estes itens são **baratos de fixar do zero** e atacam diretamente as causas raiz dos remendos e
regressões recorrentes no `Vibeden` (incluindo os incidentes dos últimos commits de 2026-12):

| Dor histórica (evidência no Vibeden) | Regra estrutural fixa no VibeRden (dia 1) |
| --- | --- |
| `OnCPUWrite` bloqueando em mutex de cache; buffer write travando `texture_cache` (`2524207`) | **CPU nunca trava mutex de cache GPU.** `PageLedger` com *quiet state* + `CpuWriteLog` SPSC por `WriterId` (`CpuCore` ≠ `HleService`, `#[repr(align(64))]`) separando invalidação de buffer e imagem. |
| `GpuSplit` / `RenderThread` exigindo `LendDraw` e `render_view.h` de 240 KB | Fronteira `Front → Back → Recorder` trafega apenas `GpuOp` e `RenderPacket` por valor com `Handle<Domain>` (8 B `Copy`). `Recorder` nunca enxerga caches. |
| Estado de VB/bindings dessincronizando após submit → device loss no AMD (`b8cd8bf`, `VUID-04007`) | **`Recorder` é o único dono do estado gravado no `VkCommandBuffer`.** Toda abertura de command buffer zera automaticamente o estado vinculado e re-emite binds ativos; replay em CI roda com `VK_LAYER_KHRONOS_validation`. |
| Atalho em `FillDynamic` (`45e54ea`) e endereços de VB poluindo `PipelineKey` (`6542c702`) | Chave de pipeline derivada por **função pura sobre estado completo** (sem endereços de VB); deduplicação de `vkCmdSetVertexInputEXT`; otimização incremental só com `verify`. |
| Variantes de pipeline órfãs fora do cache em disco → Ocarina caindo a 9 FPS no AMD (`4bba193`) | **Zero variante de pipeline fora do cache persistente.** Toda variante (incluindo prepass/estado dinâmico) entra pela mesma chave serializável em disco. |
| `PostedSlot` de ~25 KiB estourando L2 de 512 KiB do Zen 3 (`55fcfdf`, `+3,64 FPS` ao baixar p/ 1,4 KiB) | **Orçamento de tamanho em compilação** (`const assert` em `size_of` de `GpuOp`/`RenderPacket`) com payloads delta em arena linear de quadro; tabelas quentes dimensionadas para L1D/L2. |
| 36k fins de render pass/s por sampling de depth apenas ligado (`27d5598`) | Todo `GpuOp` declara separadamente `reads`, `bound_attachments` e **`actually_written_attachments`** (write masks, depth/stencil write, clear). Render pass só quebra por escrita real. |
| 674 `Finish()`/s em snapshots de lista (`41a5b1c`, `+18,5%`) e submissão tardia (`b79ebac`) | Readbacks/snapshots aceitam lotes com uma única `GpuFenceSeq`; flush mid-stream de command buffer é desacoplado de `WorkSeq` para sobrepor GPU do host. |
| Explosão de `VkRenderPass`/`VkFramebuffer` e destruição síncrona de `VkImage` (`90891fe1`) | **Baseline Vulkan 1.3+:** `dynamic_rendering`, `extended_dynamic_state` (1/2/3), `timeline_semaphore` (`GpuFenceSeq`), `graphics_pipeline_library` e **`AsyncVkFreeQueue`** fora do caminho do draw. |
| Queries fragmentadas, relatórios de 16 B cortando página e occlusion em clear (`09210ad4`, `577b4656`, `949b82ff`) | `QueryCache` marca cobertura exata em bytes (16 B completos), empacota spans com **1 barreira por lote**, e nunca inicia occlusion query em `loadOp = CLEAR` adiado. |
| `RangeSet` em árvore, heap em batches, `SCOPE_EXIT`, hash 256 B (`fd5128a4`, `588bab99`, `77c0ca4`), divisão 64-bit em `CNTPCT` (`77575a5d`) | `RangeSet` plano, `SmallVec`, arenas lineares, dirty bitmasks (`trailing_zeros()`), bit-mixing em endereços alinhados, `CNTPCT` via multiplicação `u128` sem divisão, e decodificador TIC/TSC único (`c8953647`). |
| Cache de shaders quebrando ao mudar política, lowering Ampere→Maxwell ou bug SPIR-V CAS (`7b3e333a`) | IR única no superconjunto Ampere; chave inclui `translate_policy_bits` + `translator_revision`; `spirv-val` obrigatório nos testes de `viberden-shader`. |
| `False sharing` e telemetria interferindo na medida (`LendReason::Diagnostic`) | `#[repr(align(64))]` em estruturas cross-thread; telemetria em níveis (`Off \| Frame \| Zone`) que **nunca altera o caminho de execução**; ferramentas intrusivas marcam a rodada como não-benchmark. |

### 8.3 Pipeline de Shaders (`viberden-shader`)
```text
  [Maxwell Bytecode (Switch 1)] ──┐
                                  ├──► [IR Ampere (superconjunto, SSA puro)] ──► [Passes] ──► [SPIR-V]
  [Ampere/NX2 Bytecode (Switch 2)]┘                                                              │
                                                                                                 ▼
                                                                             [viberden-gpu-vk: VkPipeline]
```
- **100% `#![forbid(unsafe_code)]`** da decodificação até a geração de palavras `u32` SPIR-V.
- **Chave de cache por conteúdo + revisão explícita:**
  `ShaderCacheKey = Hash(bytecode_bytes, guest_stage_and_header, translate_policy_bits, translator_revision)`.
  Trocar qualquer política que afeta tradução ou incrementar `translator_revision` nunca reutiliza
  entrada antiga silenciosamente.
- **Falha fechada e visível:** instrução desconhecida ou bit não modelado gera erro explícito e
  contador (no `exact` recusa; mitigação com aviso só se declarada em política).
- **Compilação fora do caminho do quadro:** quando habilitada por política, o `Shader Compile Pool`
  recebe `(ShaderCacheKey, SnapshotImutável)` e devolve o SPIR-V / pipeline compilado sem tocar
  estado mutável da GPU.

### 8.4 Apresentação e Vídeo (Backpressure garantido)
- Serviços `vi` (Switch 1) e `vi2` (Switch 2) gerenciam a fila de buffers de exibição como
  contrato de backpressure: um buffer entregue pelo guest só é sinalizado como livre para reuso
  depois que o apresentador Vulkan terminou de lê-lo (`GpuFenceSeq` concluído ou cópia concluída).
- O mesmo contrato vale para `NVDEC` (quando implementado): memória de bitstream e frames
  decodificados nunca são liberados ao guest enquanto o decodificador ou compositor ainda os lê.
- **Abstração mínima de destino (`PresentTarget`):**
  - `WindowSurface(NativeWindowHandle)` — swapchain Vulkan na janela/slot do frontend;
  - `HeadlessTarget` (`VK_EXT_headless_surface` / offscreen) — replay `.vrtrace`, testes na nuvem
    e screenshots determinísticos.

---

## 9. Captura e Replay Determinístico (`.vrtrace`)

Construído **antes do primeiro jogo pesado** (requisito do `PRINCIPLES.md`), incorporando as
lições do `.lxtrace` (`xLichx/docs/nx2/gpu-trace.md`) e fechando seus buracos conhecidos desde o
formato v1.

### Princípios do formato `.vrtrace`
- Grava **apenas entradas do guest** (nunca chamadas Vulkan): reexecuta tradução de shaders,
  coerência, caches e backend Vulkan do build atual.
- Cabeçalho fixo (magic `VRTRACE1`, versão, metadados JSON de `Config` + revisão) seguido de
  stream comprimido (`zstd`) de registros `(RecordType, payload_len, payload)`:
  1. **Snapshot (fronteira controlada com dreno único):**
     - `AddressSpaceCreate`, `GmmuMap`, `SmmuMap` (preservando aliasing);
     - `ChannelCreate`, `EngineState` (registradores, macro RAM, QMD, syncpoints, regiões de
       semaphore);
     - `MemoryBlob` deduplicado por hash XXH3-128 + `MemoryRangeRef` (páginas zeradas omitidas);
     - `SnapshotEnd`.
  2. **Stream ordenado (a partir do snapshot):**
     - `CpuWrite(GuestPAddr, bytes)` — bytes exatos escritos pela CPU antes do próximo comando GPU;
     - `GpuSubmit(ChannelHandle, gpfifo_entries, inline_words)`;
     - `GmmuMap` / **`GmmuUnmap`** / `SmmuMap` / **`SmmuUnmap`** (unmaps e mudanças de sparse
       incluídos desde v1);
     - `SemaphoreRegionChange` e `ChannelResume` (ordem explícita de retomada de canais);
     - `Present(layers, crop, transform, fences)`;
     - `End`.
- **Validação obrigatória de integridade (Round-Trip):**
  `viberden-cli replay A.vrtrace --record B.vrtrace --record-from K` deve produzir hashes de frame
  idênticos em `A` e `B` a partir do present `K`.
- **Privacidade e testes:** traces de jogos comerciais ficam fora do repositório; traces sintéticos
  e casos mínimos de regressão vivem nos testes e rodam headless em lavapipe na nuvem.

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
  warning com o motivo e incrementa contador. Nunca promove para modo relaxado automaticamente.
- **Chave temporária (experimento):** marcada como `experimental` ou env descartável com prazo;
  ou vira política formal após provar ganho e passar em testes/mutação, ou é apagada.

### 10.2 Log obrigatório, saúde do guest e diagnósticos sem interferência
- Toda sessão abre o log com um bloco fixo gerado em `build.rs`:
  - commit git + sufixo **`-dirty` obrigatório** se houver qualquer arquivo modificado no build
    (evidência: `Vibeden 3f34a7c`, binário sujo mentindo como limpo no log);
  - perfil (`debug`/`release`), flags de compilação/LTO e target triple;
  - plataforma, CPU, GPU, versão do driver Vulkan e Validation Layers ativas;
  - `[Policy] effective:` todas as políticas com modo efetivo, origem (`default`/`profile`/`env`) e
    notas de mitigação ativas;
  - título (ID/nome), layout de memória configurado e se há perfil de usuário carregado.
- **Saúde explícita do guest em `TelemetrySnapshot` e `viberden-control::status()`:**
  - Expõe contadores monotônicos `svc_breaks`, `unmapped_faults`, `oom_alloc_failures`,
    `gpu_device_errors` e `verify_mismatches`.
  - Ferramentas de medição e automação **abortam imediatamente** se `svc_breaks > 0` ou erro fatal
    ocorrer — um jogo morto continuando a dar `Present` a 60 Hz noutra thread nunca passa por
    benchmark válido (evidência: `Vibeden e001b02`).
- **Contadores vs medição quente (invariante de não-interferência):**
  - Contadores de erro, recusa, descarte, mitigação e `verify` mismatch ficam **sempre ligados**.
  - Logs de erros repetitivos vindos do guest (ex.: leituras/escritas unmapped em loop) aplicam
    **throttling / rate-limiting** mantendo contagem exata no sumário (evita inundar disco e travar
    o emulador por I/O; evidência: `xFritchx 9e71f06`).
  - Medições de caminho quente (timers por draw/pass/zona) ficam atrás de guarda barata e medida
    e **nunca podem alterar o caminho de execução** (proibido forçar sync/flush/fallback ao ligar
    estatísticas; evidência: `LendReason::Diagnostic` em `Vibeden/docs/status.md`).
  - Ferramentas intrusivas (`verify`, `trace_record`, `frame_dump`, Validation Layers) declaram
    interferência no log e marcam `benchmark_valid = false` no snapshot.

---

## 11. Fronteira de Controle, Frontend e Temas Qt

O núcleo não sabe que existe Qt nem `winit`. Toda interação externa passa por `viberden-control`:

### 11.1 Superfície de controle (`viberden-control`)
Exposta como API Rust limpa, com ponte C opcional (para acoplar in-process ao launcher Qt) e
servidor local JSON-RPC opcional (para CLI, automação e depuração ao vivo):
- **Sessão:** `load_title(path, profile)`, `start()`, `pause()`, `resume()`, `stop()`, `reset()`.
- **Superfície de vídeo:** `attach_surface(NativeWindowHandle, Extent2D)`, `resize_surface(Extent2D)`,
  `detach_surface()` — o núcleo **não assume posse exclusiva da janela**, suportando reparenting
  e troca entre janela separada, layout principal e `gameSurface` (`Slot`) do sistema de temas do
  `Vibeden` (`src/yuzu/theme/game_surface.h`).
- **Entrada:** envio de estado de controles/teclado por valor para o serviço `hid`.
- **Observabilidade:** `status()`, `telemetry_snapshot()`, `effective_policies()`, `log_tail()`,
  `screenshot()`, `trace_start()` / `trace_stop()`, `frame_dump()`.
- **Perfis por título:** leitura/escrita dos arquivos de perfil por título (dados visíveis e
  editáveis pelo usuário na UI ou manualmente em texto).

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

| Fixado AGORA (Fase 0 — antes do primeiro jogo) | Deliberadamente ABERTO (só após traces reais + teto medido) |
| --- | --- |
| Workspace Rust + separação `#![forbid(unsafe_code)]` vs ilhas `unsafe` | Ligar anéis SPSC / threads separadas (`GpuFront`, `GpuBack`, `GpuRender`) |
| `Session` como dono único sem globais mutáveis + shutdown em fases | Granularidade sub-página de dirty tracking (4 B / 64 B) e espelhos lock-free |
| Os 10 fatos separados por tipo e `Handle<Domain>` com geração | Read-trap assíncrono / early landing em lote (`trap-early`) |
| Pipeline `Front → Back → Recorder` por valor (`const assert` de tamanho) + `Recorder` dono único do estado de `VkCommandBuffer` | Mitigações de descarte de imagens contidas / superseded targets |
| CPU nunca trava mutex de cache (`PageLedger` com *quiet state*, bitmap 2 níveis, `RangeSet` plano, `WriterId` `CpuCore`≠`HleService`, buffer≠textura, `align(64)`) | Otimizações avançadas de root tables e reutilização agressiva de uniformes |
| Tradução obrigatória `translate_span` por segmentos (`MappingEpoch`) + pouso seguro de readback por `(WorkSeq, ContentEpoch)` + read-trap com fonte única | JIT de macros GPU / detecção de command lists indiretos escritos pela GPU |
| `GpuOp` com `reads`/`bound`/`actually_written`, arenas lineares, readbacks em lote, `QueryCache` (16 B + 1 barreira/lote), `CNTPCT` `u128` e flush mid-stream | Estratégia de cache de pipelines em disco (app vs driver) e heurísticas por vendor |
| Baseline Vulkan 1.3+ + zero variante de pipeline fora do cache + `AsyncVkFreeQueue` + Validation Layers + decodificador TIC/TSC único | Políticas relaxadas de query/semaphore/acquire (derivadas do `exact`) |
| Tabela única de políticas + `exact` + `verify` + `build.rs` (`-dirty`) + saúde do guest (`svc_breaks`/OOM) + log com throttling + telemetria sem interferência | — |
| Interface `CpuCore` + `InterpA64` + FFI `dynarmic` (base Vibeden) + `viberden-cpu-oracle` + `cpu_jit_off` | JIT próprio de CPU (somente se `dynarmic` for teto demonstrado) |
| IR única de shader no superconjunto Ampere + chave contendo políticas e revisão + `spirv-val` obrigatório | Transcodificação ASTC→BC em compute e otimizações específicas por vendor |
| Formato `.vrtrace` (com unmaps) + replay headless + teste de round-trip | — |
| Fronteira `viberden-control` + `PresentTarget` desacoplado de toolkit | Estratégia definitiva de composição do overlay de temas |
