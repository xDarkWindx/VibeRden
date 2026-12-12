# Fase 1 — Passagem de Trabalho (Rodadas 1 e 2)

Arquivo descartável único de passagem da Fase 1 (sobrescrever no lugar; `git rm` ao encerrar a Fase 1).
Contratos compartilhados da **Etapa 1.0** (`1.0.1`–`1.0.6`) fechados, revisados em `93bea21` (`origin/revisar/fase1-contratos`), aprovados em `181dd28` e integrados na `dev`.

---

## 1. Frentes paralelas e posse exclusiva de arquivos

Nenhuma frente altera `Cargo.toml` raiz, `Cargo.lock`, `xtask`, `docs/architecture.md` ou `docs/status.md` (posse exclusiva do Integrador F na `dev`). Cada worktree mantém seu próprio `target/` (nunca compartilhar `CARGO_TARGET_DIR`). Novos crates só entram no workspace com seu primeiro lote real testável (`xtask/src/main.rs:279-291`).

| Frente | Worktree / Branch | Rodada 1 (rumo ao Degrau 1A `nxdiag`) | Rodada 2 (rumo ao Degrau 1B `amberlith` e 1º jogo) |
| --- | --- | --- | --- |
| **A** | `E:\GitRepos\VibeRden-wt\front-a-interp` · `feat/phase1-interp-a64` | `crates/viberden-cpu-interp/` (Camada 1 `pure`, `#![forbid(unsafe_code)]`) + vetores dourados de 3ª fonte | Correções diferenciais da CPU (`[D5]`, `[D7]`) |
| **B** | `E:\GitRepos\VibeRden-wt\front-b-dynarmic` · `feat/phase1-dynarmic-base` | `crates/viberden-cpu-dynarmic/` (loader dinâmico + ponte C++20 + `dynarmic-base` de `Vibeden@3c88b753` + patch-set obrigatório + `viberden-cpu-oracle`) | Estabilização diferencial `verify-base` + cobertura Windows/Linux |
| **C** | `E:\GitRepos\VibeRden-wt\front-c-host-mem` · `feat/phase1-host-mem` | `crates/viberden-host-mem/` (Camada 2 `unsafe-island`: `DeviceMemory`, visão de serviço + arena fastmem `FastmemArenaOwner`, `HostPage` subpágina > 4 KiB, `SessionCoherenceGate`, escrita atômica em 2 fases `[B4]`, `PhysicalExclusiveMonitor`, scratch por produtor efetivo, `impl GuestMemoryAccess`, sem VEH/`sigaction`) | Integração completa com `Back` Vulkan e cenários de concorrência/readback |
| **D** | `E:\GitRepos\VibeRden-wt\front-d-hos` · `feat/phase1-hos` | `crates/viberden-hos/` (Camada 1 `pure`: `KPageTable` com `[B9]`, `KHandleTable`, loader NRO/NSO/NPDM, scheduler 1 thread/core, SVCs, CMIF/TIPC, `ServiceGapReport`, casos-semente §14.1) | Serviços HOS estendidos e integração de VI (`vi` + fila de buffers de apresentação) |
| **E** | `E:\GitRepos\VibeRden-wt\front-e-maxwell` · `feat/phase1-maxwell` | `crates/viberden-hw-spec/src/maxwell/` (com 2ª fonte independente `rnndb`/`deko3d`/`libnx`) + `crates/viberden-gpu-core/src/maxwell/` (GPFIFO/Puller, Macros MME, Maxwell 2D/3D/DMA, TIC/TSC único, emissão de `GpuOp` preservando `synthetic.rs`) | `crates/viberden-shader/` + integração real do `Back` Vulkan (`crates/viberden-gpu-vk/`) |
| **F** | `E:\GitRepos\VibeRden` · `dev` | Integração por lotes curtos (≤ ~400 LOC produção), `Cargo.toml`, `Cargo.lock`, `xtask` (`spirv-val` antes de `viberden-shader`), revisões independentes, `docs/architecture.md`, `docs/status.md` | Replay/captura `.vrtrace`, validação pré-WSI, `nxdiag`, `amberlith`, 1º jogo |

---

## 2. Regras de validação R5 e provas obrigatórias da Frente B (`181dd28` `[D]`)

Além das validações fail-closed já fixadas na Etapa 1.0 (`processor_count == monitor->GetProcessorCount()`, `processor_id < processor_count`, mesma identidade de imagem `image_id`, `ALLOW_UNSAFE_OPTIMIZATIONS` proibido em `Base`, `ENABLE_REGALLOC_BRANCH_GUARD` exigido em debug/`Verify`, `HOOK_DATA_CACHE_OPS` exige `check_halt_on_memory_access != 0`, posse tipada `Arc<dyn FastmemArenaOwner>` em `new_with_fastmem`):

- **`Exact` e `Verify` exigem:** `check_halt_on_memory_access != 0` (faltas precisas, mesmo quando `HOOK_DATA_CACHE_OPS == 0`), `enable_cycle_counting != 0` e **recusam** `CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS` (com ou sem arena).
- **Todos os modos (incluindo `Fast`) recusam:** `CONFIG_FLAG_FASTMEM_EXCLUSIVE_ACCESS` com `fastmem_arena_ptr == NULL`.
- **Provas obrigatórias no JIT real antes de anunciar suporte às otimizações correspondentes:** faltas precisas, orçamento determinístico de ciclos e reservas exclusivas físicas via `PhysicalExclusiveMonitor`.

---

## 3. Patch-set obrigatório de corretude de `dynarmic-base` (`Vibeden@3c88b753`)

Ao compilar `dynarmic-base` na Frente B, aplicam-se sobre `Vibeden@3c88b753`:

1. **`[B3 addendum]`:** ajustar `emit_x64_memory.cpp.inc:252-255,311-314` (e `CLREX`) para delegar cargas/escritas exclusivas diretamente a `memory_read_exclusive_*` / `memory_write_exclusive_*` / `memory_clear_exclusive` sem reter `Dynarmic::ExclusiveMonitor::Lock()` através de callbacks bloqueantes (`docs/architecture.md:442`).
2. **`[B6]`:** cherry-pick `4bcd3ca3` (alocar `ScratchGpr` antes de branches em `EmitFPFixedU64ToSingle` + auditar `EmitVAddrLookup` na integração de tabela de páginas), cherry-pick `97e7c73d` (guarda de `RegAlloc` em debug e `verify-base`, falhando fechado se configurada sem suporte), e máscara `host_feature_mask` em `block_of_code.cpp:79-96` (permitindo forçar caminho sem AVX512F). O conjunto `289b7bc0` / `fast` fica explicitamente para a Fase 2.
3. **`[B8]`:** em `A64EmitX64::EmitA64DataCacheOperationRaised` (`a64_emit_x64.cpp:525-529`), emitir `EmitCheckMemoryAbort(ctx, inst)` (rebobinando `PC` via `inst->GetArg(0)` `LocationDescriptor` e executando `ForceReturnFromRunCode()`), além de checagem de `halt_reason` em `EmitA64InstructionCacheOperationRaised`.
4. **`[D5]` / `[D7]`:** fronteira de orçamento/latência sob `BlockLinking + enable_cycle_counting` (`a64_emit_x64.cpp:147-151,664-686`) e distinção de retry interno LSE `CAS`/`LDADD` vs `B .` sob `Step()` (`block_of_code.cpp:286-291`, `load_store_exclusive.cpp:34-45,104-113`).
5. **Testes obrigatórios no JIT real (Frente B):** `[B5]` `LDR` panic + `STR [sentinela]`; `[B6]` guarda detecta emissor antigo e corrigido empata com `InterpA64` sem AVX512F sob pressão de GPRs (bit 63 = 0 e 1, Windows e Linux); `[B7]` `ADD` em `0x1FFC` + `0x2000` NX/`Unmapped` em cache frio e quente vs 2 passos de `InterpA64` + concessão de `X`/invalidação; `[B8]` `DC ZVA` em RO + `STR [sentinela]` (fault e panic) e sucesso 64 B vs `InterpA64`; `[D5]` loop ligado + `budget < block_len`; `[D7]` LSE retry vs `B .`; `[D1]` mascaramento executável x64 de `FPCR`/`FPSR`.

---

## 4. Matriz de aceitação — Regressões históricas do Vibeden (`c4d7de9`)

Critérios de aceitação obrigatórios nas frentes reais conforme cada consumidor entra em uso (complementando `docs/architecture.md` §13.1):

- **Memória, concorrência e ciclo de vida:**
  - *C + Back:* suspender operação de 2 segmentos na fence e remapear apenas o segundo; revalidar identidade, época, permissão e produtor da faixa inteira; preservar escrita nova contra pouso antigo; cobrir mapeamento descontínuo e alias (`7c93c0e7`, `6dd9ce3d`, `cef42c45`, `f9d2d0c9`).
  - *C (Windows / página host > 4 KiB):* desmapear o meio de três regiões preservando laterais RO e sem acesso (`f48984e9`), e preservar proteção por subpágina.
  - *C / D:* leituras concorrentes de serviço e do último núcleo com áreas temporárias próprias e fila por produtor efetivo — ID de serviço nunca indexa vetor de núcleos (`09563d63`, `7d9a21e3`); encerramento de sessão publicando `STOP` antes de acordar timer e fechando admissão de novos mapas antes de drenar aceitos e desmontar memória (`52ea15f9`, `526b31b2`).
- **Imagem e ordem de execução (Degrau 1B em diante):**
  - *E → Back:* envio palavra a palavra, rajadas e corte no meio do upload mantendo bytes/ordem/contagem de draws instanciados (`9fca3e8f`, `8dcbeb8d`); ordinal interno fixo preservado em retries; dois escritores sobrepostos no mesmo `WorkSeq` com leitura intermediária (`docs/architecture.md:731-742`).
  - *C / E → Back:* clear DMA com sentinelas, relatório de consulta de 16 B atravessando página, leitura de uniforme no mesmo tick após escrita por alias, timestamp/invalidação (`5982c380`, `577b4656`, `4d29c416`), e consulta de oclusão com clear diferido (`09210ad4`).
  - *Back Vulkan (Frente E Rodada 2):* leitura de cor após escrita estilo Bananza em AMD (blocos 64×64, `10145453`), profundidade apenas carregada sem fins de passe desnecessários (`27d55981`), e sincronização/layout legais (ou recusa explícita em `exact`) para leitura+escrita no mesmo draw.
  - *E + Back:* alternância RT/Zeta dinâmica estilo FE (`45e54ea2`), reemissão de vertex buffer em novo submit (`b8cd8bf5`), `compute → indireto → draw` entre submits (`e901b647`), reinterpretação depth/stencil e atlas atrasado lido vários quadros depois (`b3fa2509`).
  - *Shaders (Frente E Rodada 2 + F):* além de `spirv-val`, checagem estrutural de realimentação do laço CAS e escopo/semântica de barreiras sob contenção com timeout (`7b3e333a`, `96ba6df6`).
  - *VI + Replay (Frente D Rodada 2 + F):* em `exact`, pixels pré-WSI contra valores independentes, tolerâncias declaradas antes do teste, e bissecção do primeiro passe divergente (`docs/architecture.md:1402-1410`).
- **Custo e critérios de promoção:**
  - *Fase 1:* telemetria de alocações, tempo de espera por motivo, cópias, bytes de readback, submissões, fins de passe e despertares por pacote, separando espera necessária de serialização (`2524207d`, `94a99458`), mantendo `exact` como referência.
  - *Fase 2:* pressão de VRAM com remapeamento esparso, atualização de 1 camada e temporários ASTC em voo em GPU de 8 GB (`834736d0`, `8f45ec86`), recompilações ao reabrir jogo (`4bba193f`), avaliação de `dynarmic-fast` incluindo os 4 casos de `289b7bc0`, e promoção de padrão relaxado somente com A/B (N ≥ 3, ruído declarado, cauda e 1% low) em NVIDIA + AMD no Windows (§13.1).
