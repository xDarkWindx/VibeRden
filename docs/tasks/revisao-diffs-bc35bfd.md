# Revisão do lote 0.6 e das correções da auditoria

**Parecer em 11/12/2026 — segurar a promoção de `bc35bfd` à `main`.** O replay Vulkan aceita apresentar pixels fora da área inicializada e o CLI pode validar um binário sem otimização para benchmark. A validade da fronteira de quadro também precisa de uma regra explícita na integração da Fase 1.

| Intervalo revisado | Resultado | `cargo xtask check` |
| --- | --- | --- |
| [29e158f → 2345cf5](https://github.com/xDarkWindx/VibeRden/compare/29e158f...2345cf5) · 5 commits | Nenhuma regressão bloqueante identificada em `paths_refer_to_same_file`, staging do CLI, cross-check do `xtask` ou documentação de `SessionLifecycle`. Os achados da [auditoria original](https://github.com/xDarkWindx/VibeRden/commit/197676de7277e83a89b73462a0285eea073e754f) continuam aplicáveis a essa revisão. | 375 testes em 19 suítes |
| [2345cf5 → bc35bfd](https://github.com/xDarkWindx/VibeRden/compare/2345cf5...bc35bfd) · 15 commits | Dois casos adicionais reproduzidos impedem o fechamento integral da auditoria. | 401 testes em 19 suítes |

## Bloqueadores reproduzidos em `bc35bfd`

### 1. Vulkan apresenta uma imagem maior que a área inicializada

Em `VkHeadlessRenderer::render_frame_packets`, usei os pacotes de `build_synthetic_clear_quad_trace(1, 16, 16)`, removi `DrawQuad` e alterei apenas `width` e `height` de `BeginRenderPass` para 8. Mantive o `CLEAR` e o `Present` de 16×16. O renderer aceitou o quadro com 192 dos 256 pixels fora do clear. No llvmpipe, o canal vermelho valeu 16 em (0, 0) e 0 em (15, 15). As Validation Layers registraram zero erros e avisos. O valor fora da área é indefinido e pode variar por execução ou driver.

`cmd_begin_color_rendering` limita o clear à área de renderização. `prepare_present` usa o layout da imagem inteira e confere o recorte contra as dimensões alocadas. A transição de layout passa a satisfazer a guarda mesmo quando só parte da imagem recebeu conteúdo. O teste de controle com `LOAD` inicial retornou `load_uninitialized_image`, como esperado. [Área de renderização](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-gpu-vk/src/cmd_ops.rs#L287-L318) · [Layout](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-gpu-vk/src/headless.rs#L375-L389) · [Apresentação](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-gpu-vk/src/headless.rs#L423-L439)

**Critério de fechamento.** Exigir inicialização integral no primeiro uso ou rastrear a região definida e recusar `LOAD` e `Present` que a excedam. Cobrir clear 8×8 seguido de apresentação 16×16 e o controle positivo com clear integral.

### 2. O CLI confirma otimização diferente da aplicada ao executável

Em um checkout limpo de `bc35bfd` com Rust 1.100.0, executei os comandos abaixo.

```sh
cargo rustc --release --locked -p viberden-cli -vv -- -C opt-level=0 -C debug-assertions=no
target/release/viberden-cli replay --synthetic-clear-quad --out /tmp/viberden-review-opt0
```

A invocação final do `rustc` contém `-C opt-level=3` seguido de `-C opt-level=0`. O último valor prevalece. O cabeçalho registrou `opt=3 debug_assertions=false`, `rustflags=""`, `binary_confirmed=true` e `benchmark_clean=true`. Isso permite comparar medições com níveis de otimização diferentes sob a mesma identificação.

`build.rs` lê `OPT_LEVEL` e `CARGO_ENCODED_RUSTFLAGS`. Os argumentos finais de `cargo rustc --` chegam diretamente ao compilador do binário. Como as assertions coincidem com o perfil release, `BuildIdentity::from_binary_env` aceita a confirmação. [Coleta](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-cli/build.rs#L31-L66) · [Confirmação](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-build-info/src/lib.rs#L135-L194) · [Validade](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-build-info/src/lib.rs#L292-L317)

**Critério de fechamento.** Vincular a confirmação aos argumentos efetivos da compilação final. Se a evidência for insuficiente, marcar o benchmark como inválido. Testar o executável acima e uma compilação release convencional como controle.

## Fase 1 — validade da fronteira após retomada

Com superfície anexada e sessão `Running`, chamei `on_guest_present()`, guardei `FrameBoundary(1)` e executei `pause_by_user()` e `resume_by_user()`. Com `is_paused() == false`, `set_quiescent_policy(PresentFilter, "nearest", RuntimeControl, fronteira_anterior)` retornou `Ok([])`.

`resume_by_user` preserva `active_frame_boundary`. `is_at_quiescent_point` aceita o último ID enquanto ele estiver ativo. O ensaio comprova a reutilização da prova após a retomada. O risco de mudança durante a execução do próximo quadro depende da integração do produtor. Definir quando a fronteira termina e testar a recusa da prova anterior assim que o guest voltar a executar. [Pausa e verificação](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-session/src/runtime.rs#L647-L715) · [Publicação da fronteira](https://github.com/xDarkWindx/VibeRden/blob/bc35bfd/crates/viberden-session/src/runtime.rs#L729-L747)

## Controles repetidos em `bc35bfd`

| Cenário | Resultado observado |
| --- | --- |
| `complete_readback_landing` com staging de 31 bytes para cópia de 32 | `StagingOutOfBounds` preservou `Landing(11)`. A nova tentativa copiou 32 de 64 bytes e deixou a página em `Producer`, com o restante intacto. |
| `commit_surface_plan` após `detach_surface` | `StalePlan` com revisão esperada 1 e atual 2. |
| `shutdown_with_clock` com `remaining_armed=1` | Saída `Unclean` e contador final 1. |
| Replay de `CpuWrite` sobre imagem em cache | CLI encerrou com código 1 e informou falta de suporte a upload. |
| Replay com `VIBERDEN_POLICY=gpu_threading=split` | CLI encerrou com código 1 e indicou `exact` como modo implementado. |

Nos dois commits, o cross-check cobriu sete crates puros para Windows e Android e três adicionais para Windows. O replay sintético executou três quadros com validação no llvmpipe e comparou dois no round-trip. `git diff --check 29e158f..bc35bfd` passou. A rodada usou Linux e Vulkan por software. Testes de mutação e execução nativa em GPUs Windows ficaram fora do escopo.
