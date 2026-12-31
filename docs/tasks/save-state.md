# Save state: passagem

Retomado em 2026-12-31. Desenho e o que existe: `docs/architecture.md` §9.2. `git rm` deste
arquivo quando o trabalho fechar.

## Onde está

- Branch local **`claude/save-load-state-optimization-69c009`** (worktree em `.claude/worktrees/`), que segue de `d7799a2b`,
  a ponta da `exp/save-state`. Enviada ao `origin` com o mesmo nome em 2026-12-31, a pedido do usuário. Já contém `origin/exp/ocarina-60-locked` até `c15e0eb4`.
- Pedido do usuário: juntar a `exp/ocarina-60-locked` de tempos em tempos (a rotina não envia nada) e acelerar a carga.
- Os 60 FPS de Ocarina estão com o agente `nvidia-sala`, dono da `exp/ocarina-60-locked`.
- Ordem do usuário para desempenho desde 2026-12-30: só otimizar e olhar a imagem (FE e Ocarina, parado e girando);
  testes e revisão quando chegar a 60 FPS. Duas rodadas por pergunta, a terceira só na dúvida.

## O que funciona (medido em 2026-12-31, RX 9070 XT, cache do driver quente)

- Salvar e carregar em Fire Emblem e Ocarina: `not_the_same=none`, 0 erros de GPU na carga.
- F5 e F9 na GUI de verdade, em janela e em tela cheia, com o progresso na barra e no cartão.
- Do começo da sessão ao primeiro quadro:

| commit | mudança | Fire Emblem | Ocarina |
|---|---|---|---|
| `d7799a2b` | ponto de partida | 3,46 s | 5,30 s |
| `a97e3cc4`, `41c6dac8` | memória lida por todas as threads enquanto o processo volta; pipelines num arquivo por jogo | 3,15 s | 4,74 s |
| `6e03b814` | buffers de textura reusados da leitura até a cópia para a GPU | 2,92 s | 4,32 s |
| `e9fe2741` | merge da branch de Ocarina | não medido quente | 3,42 s (uma rodada) |

- **Fechar o jogo antes de carregar** (`83c154bc`): 9,8 → 2,3 s em Ocarina. A GUI desistia aos 5 s e matava o emulador, então
  todo F9 pagava 5 s. O que sobra é o Windows recebendo de volta ~10 GB.
- `a463e094` conserta uma carga que nunca mais desenhava: canal da GPU parado num semáforo na hora de salvar. O estado que
  mostrou o defeito é `state/files/parked.vrstate`.

## Depois do primeiro quadro: o código da cena (`72a97530`, `cc1a36d8`)

"Tempo até o primeiro quadro" escondia a maior parte da espera: em Ocarina a thread do jogo rodava código frio enquanto os
núcleos traduziam a lista de todas as cenas (444 mil blocos). O estado agora leva o que cada núcleo roda nos 2 s depois do corte, e
a carga traduz isso primeiro, com o jogo parado por até 1,5 s. Desenho em `docs/architecture.md` §9.2.

| quadros por segundo depois do primeiro (2026-12-31) | primeiro quadro | 1º, 2º, 3º... segundo |
|---|---|---|
| Ocarina, estado sem a lista | 3,4 s | 1, 3, 3, 5, 6, 5, 13, 11, 17, 22, 32 |
| Ocarina, com a lista (`s30`, mesma vista) | 5,0 s | 10, 20, 25, 33, 37, 39 |
| Fire Emblem, estado sem a lista | 2,9 s | 7, 18, 22, 38, 52, 58, 63 |
| Fire Emblem, com a lista (`s32`, mesma vista) | 3,2 s | 46, 59, 61, 60 |

- O que não serviu: "tudo o que rodou nesta sessão" (vindo do boot são 418 mil blocos, com a abertura na frente: 237 quadros em 13 s
  contra 478); uma lista só para todos os núcleos (6,4 s até o primeiro quadro); traduzir o resto da lista sem pausa (−25% de FPS).
- Um estado antigo carrega como antes; salvar de novo já leva a lista. Uma build anterior recusa o arquivo novo (`an unknown block`).
- Salvar ficou ~0,5 a 1 s mais longo no fundo (o jogo não espera por isso), por causa da janela de 2 s.
- Jogo normal, Ocarina, `s25` contra `s31`, duas duplas: 38,4 e 38,2 contra 38,0 e 37,9 FPS. Perto do ruído, mas do mesmo lado.
- Medir com `code.sh <build> <nome> <jogo> <estado>` e `ramp.py`; `steady.py` para o FPS estável.

## Aberto

1. **Quadro branco em Ocarina** (raro, já visto em 2026-12-28): por um quadro, a folhagem ou o Link saem brancos e estourados.
   Existe desde antes da retomada: `s16` (`87c44cef`) em 2 de 11 rodadas; builds novas em 5 de 17. Alternadas, 0 de 5 nas duas, e
   depois de Fire Emblem 2 de 3 na `s16` contra 0 de 3 na `s24`. Causa desconhecida. Descartado: pipeline novo (acontece com 0
   compilados) e o reuso de buffers (acontece sem ele). Medir com `ab.sh` ou `after_fe.sh`. O `nvidia-sala` foi avisado.
   Na `s31` apareceu na primeira foto depois de salvar: pista de que uma parada do jogo pode provocar.
2. Na primeira carga de cada jogo o arquivo novo de pipelines está vazio: 36 s em FE e 65 s em Ocarina, uma vez só. Compilar em
   várias threads encurtaria. Um pipeline de compute sozinho leva até 7 s, e aí o log acusa `present_fence_not_reached` (limite de 5 s).
3. Resto da carga de Ocarina: ~0,9 s com o jogo em código frio, a caminhada das texturas (armar a vigia ~0,43 s; criar imagens e
   copiar ~1,4 s), ~1,0 s depois dela, 0,45 s antes da sessão. Ideias: decodificar direto na memória de envio; armar a vigia em lote.
4. Carga no mesmo processo (grande; tiraria os 2,3 s de fechar), 32 bits e um núcleo só, totais de `ZPass`, imagem no `StateInfo`.
5. Uma dupla em Ocarina de `cpu_accuracy=unsafe,cpu_cold_code=translate,fastmem_fault_site=keep` para decidir o `FAST_PRESET`.
6. Testes, mutação e revisão (`agy-quarto`, por mail) quando chegar a 60 FPS.

## Fatos que custaram tempo

- A primeira execução de cada build é lenta (cache do driver AMD vazio: FE 6,0 contra 3,9 s). Descartar.
- SMT o tempo todo nos núcleos do jogo **não** serve: o ganho inicial em FE não se repetiu (girando 84,3 → 80,5 FPS), e o
  `nvidia-sala` mediu −0,8 FPS parado e +40% de espera em `hos_lock` em Ocarina, num 5700X.
- Os testes de `viberden-gpu-vk` não compilam nesta branch (170 erros, assinaturas que mudaram na de desempenho). O teste de
  `spare_buffers.rs` passou compilado à parte e falha com três defeitos plantados. Os de `viberden-gpu-core` também não, só por
  causa do módulo de testes de `constants_ahead.rs` (`bind`, `look_up`): sem ele, os outros compilam e passam.
- `viberden-host-mem`: 159 passam e 1 falha sempre, `an_inline_write_to_open_pages_does_not_wait_for_the_gate`: espera uma contagem
  por página (`begun_write_epoch() >= 3`), e desde o `8f50464e` (da outra branch) um lote conta uma vez só. É do `nvidia-sala`.
- **Janela presa** (`678c5f75`): a GUI mata o emulador que não fecha em 5 s, e ele não fecha enquanto o driver compila um pipeline
  (visto com F9 na abertura de Ocarina, com shaders novos para o driver). A janela dele continuava tomada e o jogo seguinte ficava
  sem imagem (`VkResult(-1000000001)`). Agora cada jogo ganha a sua. Matar o processo fora de uma compilação não reproduz.
- **Fechar durante um save** (`4e6262de`): o canal de controle atende um cliente por vez, e o save o ocupa até o arquivo terminar. O
  pedido de sair falhava na hora e o estado se perdia.
- Interface da GUI toda branca com o jogo desenhando certo: é o OpenGL do Windows, não a build. Aconteceu em 2026-12-31 e um
  programa de teste que só pinta uma janela de vermelho também saiu branco.
- Suítes em 2026-12-31: passam `viberden-gui` (108), `-hos` (737), `-cpu-dynarmic` (177), `-cpu-interp` (122), `-theme`, `-state`,
  `-types`, `-session` e `-policy`. Salvar e carregar volta exato também em Metroid Dread, Sonic Mania, Kirby and the
  Forgotten Land, Hades, Dead Cells e Persona 3 Portable (primeiro quadro em 0,4 a 1,1 s).
- Build do CLI numa worktree falha por caminho com mais de 260 caracteres (CMake): use `--target-dir` curto.
- `viberden-cli`: 308 passam e 1 falha, `a_landing_in_the_middle_of_a_batch_sends_the_ops_that_it_waits_for`, que perdeu o
  cenário no `f4be1208` (da outra branch).

## Ferramentas (fora do git)

- `E:\Temp\oot-60fps\cl\`: `cli-wt.ps1 -Name sN -Repo <worktree>` (build do CLI; a GUI é `cargo build -p viberden-gui`, copiada para
  `sN\bin`), `ld.sh <nome> <jogo> <build>...` (uma carga por build, tempo até o primeiro quadro), `exit.ps1` (tempo para fechar),
  `exitprof.sh` (perfil de quem fecha), `chk.sh <build>` (conferência depois de um merge: nos dois jogos carrega,
  salva dali e carrega de novo), `round.sh` (o mesmo a partir do boot), `ab.sh` + `white.ps1` (fotos em série e
  áreas brancas nelas), `st.sh`, `g.py`, `sheet.ps1`. Builds: `s16` = `87c44cef`, `s17` = `d7799a2b`, `s19` = `41c6dac8`,
  `s20` = `6e03b814`, `s24` = `caa281f9`, `s25` = `847a9eba` (merge do `c15e0eb4`), `s31` = `cc1a36d8`, `s34` = `4e6262de` (CLI do `a374386a`).
- `E:\Temp\oot-60fps\ui\ui.ps1`: abre a GUI de verdade com uma pasta de usuário à parte, aperta F5/F9/F11 e fotografa a janela.
  `logs.sh` resume as sessões, `pair.sh <número> <build>` repete a janela presa (`s33x` muda cada shader com `VR_SALT`).
- `cl\other.py <build> <segundos> <parte do nome>...`: abre outros jogos, salva, carrega e fotografa.
- `E:\Temp\oot-60fps\state\files\{fe,oot,parked}.vrstate`; `again` e `tmp` são sobrescritos pelas rodadas.
- Agent mail: roda neste PC, numa aba do Terminal (`am serve-http`), e para se o app fechar. Como entrar:
  `EmuRoms\agent-mail\LEIA-ME.txt`. Assunto no fio `save-state`. `HostThreadPlacement` e `on_translated_ahead`
  ficam com este trabalho.

## Avisos para o usuário

- A GUI instalada é de 23/12: para usar save states é preciso uma build nova.
- O `maxwell3d.vkcache` antigo (248 MB, `%LOCALAPPDATA%\VibeRden\pipeline-cache\`) não é mais lido e pode ser apagado.
- O arquivo de atualização do Triangle Strategy (`[0100CC80140F8800][v65536].nsp`) está danificado. Broforce e Hollow Knight
  fecham sozinhos.
