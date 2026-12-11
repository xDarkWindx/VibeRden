# Auditoria geral da `dev` (`29e158f`, 2026-12-11)

Arquivo descartável de passagem entre sessões: `git rm` quando os itens abaixo forem fechados.

**Veredito:** `cargo xtask check` sai `1` num container de nuvem limpo (root). Há 1 defeito real
de teste que também cega a mutação, um verde dependente de pacotes não declarados e um
cross-check Windows que não cobre `cli`/`gpu-vk`, onde o `clippy -D warnings` quebra. O código
puro está bem defendido (fuzz: 0 pânicos em 1M de mutações).

## Bloqueadores

1. **Teste quebra como root** — `crates/viberden-cli/src/replay.rs:1215-1234`
   (`temp_file_guard_and_stage_sibling_handle_drop_disarm_and_already_exists_retry`) espera falha
   ao criar arquivo em diretório `0o555`; root ignora a permissão e `.err().unwrap()` (`:1230`)
   entra em pânico. Verificado: uid 0 cria arquivo em `0555`. Entrou em `541bf32`. Efeito
   colateral: é o único teste que mata 7 mutantes (`:258`, `:271`, `:276`, `:320`), então
   `--mutants` em root não roda nesse arquivo (baseline falha). Correção: provocar o erro de I/O
   sem depender de permissão (ex.: pai que é arquivo, já usado no passo 5) ou detectar uid 0 e
   falhar com mensagem — nunca pular em silêncio.
2. **Verde depende de pacotes não declarados** — sem `mesa-vulkan-drivers`,
   `vulkan-validationlayers` e `spirv-tools`, 30/374 testes falham (28 `gpu-vk`, 1 `cli` Vulkan,
   1 do item 1). Com eles: 373/374 e replay sintético real no llvmpipe com validação (3 quadros,
   `round_trip: status=ok compared=2`, `validation_errors=0`). Medido. Mitigação: setup script do
   ambiente de nuvem com esses pacotes.
3. **Cross-check Windows não cobre crates com código de plataforma** — estágio `[5/6]`
   (`xtask/src/main.rs:525-528`) só confere os 7 crates puros. Manual em
   `x86_64-pc-windows-msvc`: `cargo check` passa; `cargo clippy -D warnings` falha com
   `needless_bool` em `crates/viberden-cli/src/replay.rs:183-193` (sem o bloco `#[cfg(unix)]`).
   `cargo xtask check` nativo no Windows quebra no estágio 3; contradiz "cross-check Windows
   verde" do lote 0.6.

## Médios

4. **Desenho à frente do consumidor** — `viberden-memory-model` (~5.1k LOC produção): fora do
   crate só `GmmuAddressSpace`/`MappingEpochClock` são usados (por `gpu-core`).
   `viberden-control` (~1.6k) sem consumidor; `viberden-session` (~2.5k) só usado por `control`.
   O único executável (`cli replay`) não passa por `Session`/`SessionLifecycle`, divergindo de
   "estado de sessão sob um único dono" e de `architecture.md` §2 (cli "usa apenas
   viberden-control"; na prática usa `gpu-core`, `gpu-vk`, `policy`, `types`). Verificado por grep.
5. **`loom`/`miri` ainda não rodaram** — `SessionLifecycle` (`crates/viberden-session/src/
   lifecycle.rs:367-500`) é máquina de estados com CAS própria. `accept_producer_submission`
   (`:390`) é check-then-act: produtor pode receber `true` e enfileirar após `StoppingProducers`;
   a corretude depende de `stop_producers` fazer join, o que o contrato não declara. Hipótese.
6. **Estágio 6 pode ser pulado em silêncio** — ramo "viberden-cli not yet present"
   (`xtask/src/main.rs:540-542`) passa verde se o crate for renomeado; agora deve falhar.
7. **Orçamento de LOC estourado** — `d3c7698` autorizou ≤ 600 LOC produção na cli; hoje ~883
   (`replay.rs` 633, `args.rs` 191, `main.rs` 59) após os fixes da revisão, sem nova autorização.

## Conferido e sólido

- `#![forbid(unsafe_code)]` nos 7 crates puros e em 4 módulos de `gpu-vk`; lints anti-pânico,
  aritmética e `SAFETY` em `deny`; só 9 `#[expect]` com motivo; sem `static mut`; único global é
  o `OnceLock` do loader Vulkan (`crates/viberden-gpu-vk/src/context.rs:34-45`).
- Fuzz por mutação do `.vrtrace` com XXH3 recalculado → `decode_trace` + `replay_document` +
  `replay_document_from(2)`: 1M iterações em build debug (`overflow-checks`), 0 pânicos (180k
  decodificados, 127k replays completos). Medido.
- `cargo-mutants` em `crates/viberden-cli/src/replay.rs`: 68 mortos, 9 inviáveis, 7 sobreviventes
  — todos cobertos só pelo teste do item 1 (pulado para o baseline passar).
- Commits no formato `área: ...`, assunto ≤ 150, corpo ≤ 6 linhas, sem ID de modelo, sem binários
  rastreados; contagem 374 testes / 19 suítes confere com `docs/status.md`.

## Ordem sugerida

1 → 3 (corrigir `needless_bool` + incluir `cli`/`gpu-vk` no cross-check) → 6 → 2 (feito via setup
script do ambiente). 4 e 5 são decisões do planejador antes da Fase 1.
