# Save state: passagem

Pausado a pedido do usuário em 2026-12-31. Desenho e o que existe: `docs/architecture.md` §9.2. `git rm` deste
arquivo quando o trabalho fechar.

## Onde está

- Branch **`exp/save-state`, só nesta máquina**: nada dela foi enviado ao remoto. Já contém
  `origin/exp/ocarina-60-locked` até `7c002d7e`; a `dev` não tinha nada novo.
- Pedido do usuário: implementar o save state, juntando a `exp/ocarina-60-locked` de hora em hora para não acumular
  conflito e sem enviar nada nessa rotina. Depois de exato e confiável, diminuir o arquivo e acelerar a carga. O agendamento
  de hora em hora foi desligado com a pausa.
- Os 60 FPS de Ocarina estão com o agente `nvidia-sala`, dono da `exp/ocarina-60-locked`.
- Ordem do usuário para desempenho desde 2026-12-30: só otimizar e olhar a imagem (FE e Ocarina, parado e girando);
  testes e revisão quando chegar a 60 FPS. Duas rodadas por pergunta, a terceira só na dúvida.

## O que funciona (medido)

- Salvar e carregar em Fire Emblem e Ocarina: `not_the_same=none`, 0 erros de GPU, imagem certa parada e girando.
- GUI: F9 e "continuar do último estado" no menu do jogo (`626ac71a`). O menu só foi conferido por teste, não na tela.
- `3834b783` conserta a queda do Engage que veio do `106dc0ca`; a outra branch tem o mesmo conserto em `8003e9f6`.
- Tempo até o primeiro quadro, com o cache do driver quente:

| commit | mudança | Fire Emblem | Ocarina |
|---|---|---|---|
| `def6d2cb` | núcleos do jogo usam os pares SMT só enquanto traduzem código de partidas anteriores | 4,6 → 3,8 s | 5,9 → 5,6 s |
| `87c44cef` | reusa o buffer de textura de tamanho parecido | 3,82 → 3,81 s | 5,59 → 5,60 s |

  FPS jogando com `def6d2cb`: igual, dentro do ruído, nos dois jogos.

## Aberto: `36e5f541`, compila, **nunca rodou**

Passa a cópia dos bytes das texturas para as threads que decodificam (`DetachedRead`, `ImageGpuMemoryBus::detached_read`,
`TextureDecodeCache::decode_on_bus`).

- **Por quê:** no perfil de Ocarina, a thread de imagem gasta 12% de 5 s (~0,6 s) em `read_physical`; em FE, 6,5% (~0,33 s).
  O `87c44cef` tirou a alocação do perfil e não mudou o tempo, então o limite parece ser a cópia numa thread só (hipótese).
- **Por que deve ser exato:** o draw espera todas as texturas, então o diário ainda guarda o que comandos posteriores
  sobrescreveram. A thread de imagem confere o mapeamento, pousa e arma a vigia antes; a cópia confere depois a época do
  mapeamento e o diário, e, se um dos dois falhar, o bus relê.
- **Falta:** gerar a build, conferir `not_the_same=none`, 0 erros de GPU e as imagens, e medir contra `s16` alternando.
  Contar quantas texturas usam o caminho novo: só vale para memória física contígua, o resto segue na thread de imagem.
- Se não der ganho, reverter; aí o `87c44cef` também fica sem ganho medido que o justifique.

## Depois disso

1. Continuar do último estado e F9 → primeira imagem na GUI real. O OpenGL desta máquina está quebrado (até uma janela mínima
   fica branca, com GPU timeouts no log do Windows) e provavelmente precisa reiniciar o PC. A imagem do jogo, em Vulkan, está boa.
2. Resto da carga: ler o arquivo (FE 1,0 s de 2,6 GB; Ocarina 1,6 s de 4,2 GB) e armar a vigia das texturas (Ocarina ~0,35 s).
3. Carga no mesmo processo (grande), 32 bits e um núcleo só, totais de `ZPass`, imagem no `StateInfo`, comando no `ctl.py`.
4. Uma dupla em Ocarina de `cpu_accuracy=unsafe,cpu_cold_code=translate,fastmem_fault_site=keep` para decidir o `FAST_PRESET`.

## Fatos que custaram tempo

- A primeira execução de cada build é lenta (cache do driver AMD vazio: FE 6,0 contra 3,9 s). Descartar.
- SMT o tempo todo nos núcleos do jogo **não** serve: o ganho inicial em FE não se repetiu (girando 84,3 → 80,5 FPS), e o
  `nvidia-sala` mediu −0,8 FPS parado e +40% de espera em `hos_lock` em Ocarina, num 5700X.
- Os testes de `viberden-gpu-vk` não compilam nesta branch (170 erros, assinaturas que mudaram na de desempenho). O teste de
  `spare_buffers.rs` passou compilado à parte e falha com três defeitos plantados.
- `viberden-cli`: 307 passam e 1 falha, `a_landing_in_the_middle_of_a_batch_sends_the_ops_that_it_waits_for`, que perdeu o
  cenário no `f4be1208` (da outra branch). `viberden-hos`, `runner::`: 42 passam. Nenhum rodou depois do `87c44cef`.

## Ferramentas (fora do git)

- `E:\Temp\oot-60fps\cl\`: `cli.ps1 -Name sN` (build do CLI numa pasta que já tem `bin`), `st.sh` (uma rodada),
  `g.py <build> <nome> --game fe|oot` (FPS parado e girando), `prof_load2.sh` (perfil de threads durante a carga), `tl.py`, `sheet.ps1`.
  Builds: `s15` = `a64e7b8d`, `s16` = `87c44cef`. O executável da GUI nelas é antigo.
- `E:\Temp\oot-60fps\state\`: `files\{fe,oot,again}.vrstate`, `fmt.py`, `ed.py`. Rascunhos e worktrees em `E:\Temp\oot-60fps`
  ainda não foram limpos.
- Agent mail: roda neste PC, numa aba do Terminal (`am serve-http`), e para se o app fechar. Como entrar:
  `EmuRoms\agent-mail\LEIA-ME.txt`. O `nvidia-sala` já sabe do `def6d2cb` e que `HostThreadPlacement` e `on_translated_ahead`
  ficam com este trabalho; ainda não sabe do `87c44cef` nem do `36e5f541`.

## Avisos para o usuário

- A GUI instalada é de 23/12: para usar save states é preciso uma build nova.
- O arquivo de atualização do Triangle Strategy (`[0100CC80140F8800][v65536].nsp`) está danificado. Broforce e Hollow Knight
  fecham sozinhos.
