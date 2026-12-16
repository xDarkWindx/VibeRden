# W31 — dar tela nos cinco jogos (handoff)

Arquivo descartável: `git rm` ao encerrar. Base: `origin/dev` `5a08ff2`. Esta branch (`wip/…`) é uma
cópia de segurança: commits grandes, **sem revisão e sem a rodada de testes final**. Não integrar na
`dev` como está.

## Pedido
Corrigir até Dead Cells, Kirby's Dream Buffet, Enter the Gungeon, Capcom Arcade 2nd Stadium e Broforce
darem imagem, portando do `Vibeden` o que faltar; enviar em branch remota separada; só testes parciais,
logo antes de enviar; rodar em modo relaxado (`VIBERDEN_POLICY=gpu_residency=resident`).

## Estado (medido, uma rodada de 70–100 s por jogo)
| Jogo | Imagem |
|---|---|
| Broforce | logos da 24 Games e da Unity |
| Enter the Gungeon | carregamento e tela de título |
| Dead Cells | logo da Motion Twin |
| Kirby | ícone de carregamento; não sai dele |
| Capcom Arcade 2nd | **cinza**; carregando, sem conteúdo |

## Falta
1. **Kirby:** um shader de compute ainda falha em `0x0190` (`global memory address not resolvable`). O
   ponteiro vem de `c0[0x280]` em outro bloco. `reg_origin.rs` (fluxo de dados entre blocos) foi feito
   para isso e a falha continua: conferir se a passada `Probe` em `cfg.rs` retorna erro e se a origem
   de R44/R45 e R46/R47 chega ao bloco. Também falta BRX/JMX (tabela de saltos em constant buffer,
   `Vibeden` `indirect_branch_table_track.cpp`) e não há decodificador de vídeo (nvdec/vic).
2. **Capcom:** `kepler_compute_storage_image_dim` em `kepler_compute_sink.rs`: só aceita imagem 2D.
3. Testes: os listados abaixo; atualizar os antigos que esperam `LOP X/CC…`, `flow_test not supported`,
   `maxwell_compute_i2m`, `FMUL/FADD/FFMA … rounding`, `ISCADD CC`.
4. Subir `TRANSLATOR_REVISION` (a saída dos shaders mudou), `fmt`, `clippy`, testes de `viberden-hos`,
   `hw-spec`, `gpu-core`, `shader`, `host-mem` e dos módulos tocados de `cli` e `gpu-vk`.
5. Separar em um efeito por commit, documentar as ferramentas em `docs/tools.md`, remover este arquivo e
   enviar como `work/w31-first-frame`.
6. Agent Mail pendente: revisar #386 (Lote 3C-2), #387, #388 e #389 (`origin/work/config-unbounded`).

## O que mudou e por quê
- **hos:** relatório do guest no log (`guest_report.rs`), `GetInfo` 20, rotação de prioridade a cada
  10 ms, áudio no ritmo do relógio do guest, usuário pré-selecionado, `InverseDisplay` na fila de
  buffers, leitura de storage até 128 MiB.
- **cpu/host-mem:** atômicos do guest dentro do JIT no modo relaxado (Gungeon: 14 G passos de 65 s para
  26 s), sem `VirtualProtect` por `LDXR` com um só executor, cache de código de 512 MiB.
- **gpu-vk:** busca só os vértices usados; índices de 8 bits; `DirtySurfaceIndex` publica as faixas
  físicas sujas, então uma escrita da GPU fora delas não acorda a thread Vulkan (Capcom ~2× mais passos).
- **gpu-core:** QMD 1.7, upload inline pela classe compute, draw/clear sem zeta.
- **shader:** condition codes (LOP, IADD, ISCADD, FADD/FMUL/FFMA) e flow tests, S2R 28/30/31,
  arredondamento aceito como a referência, `IADD.CC`+`IADD.X` em endereço global, `reg_origin.rs`.
- **cli:** motivo de quadro não exibido no log; janela lenta pula quadros em vez de derrubar a conexão;
  conversão de quadro por linha; poll de controle a cada 2 ms.

## Ferramentas
- `tools/windows/run_games.py`: roda vários jogos, captura PNGs, gera `sheet.png` e resume os erros.
- `tools/windows/sample_profile.py`: onde a CPU gasta tempo, com símbolos
  (`CARGO_PROFILE_RELEASE_DEBUG=1`).

## Hipóteses já descartadas
- Cache de código do JIT cheio / recompilação em laço: 6 M de instruções distintas compiladas uma vez.
- `gpu_residency=exact` como causa da lentidão do Capcom: mesmo tempo nos dois modos.
- Limite conhecido: todos os núcleos do guest rodam numa thread do host.
