# Passagem: biblioteca de jogos (`work/library-titles`)

Descartável: `git rm` ao encerrar. Pausado em 2026-12-25 a pedido do usuário. A `dev` está em `8b7d5b1f`; nada
desta branch foi para lá.

## Bloqueio: a placa se perde no Fire Emblem (não integrar antes de resolver)

Regressão desta branch, medida na RX 9070 XT ao carregar a Praça (Título → Continue → Yes):

| Build | Políticas | Resultado |
| --- | --- | --- |
| `5fffca15` | `gpu_threading=split` | 3 de 3 cargas boas; `22,83` e `22,97 FPS` parado na Praça (mediana 48 ms) |
| `8849604f` | `gpu_threading=split,cpu_cold_code=interpret` | 3 de 4 cargas perdem a placa; a que passou deu `13,90 FPS` (mediana 70 ms) e um `present_fence_not_reached` |

- Medido: `vkQueueSubmit` devolve `VkResult(-4)` (`DEVICE_LOST`) e o Windows registra `LiveKernelEvent 141` no mesmo
  segundo. Depois disso o jogo cai com `HostArenaFault` em `pc=0x807d440`: é consequência, não causa.
- Não separado ainda: se vem do código ou de `cpu_cold_code=interpret`, que a build antiga não tem.
- Próximo passo: repetir com `cpu_cold_code=translate`; depois bissectar `5fffca15..8849604f` por esta cena, com pelo
  menos 4 cargas por ponto. Com o cache quente, o título fica na tela dos 14 aos 33 s: A aos 22, 31 e 41 s. Fora
  dessa janela o jogo passa ao vídeo de abertura e a rodada não vale (a Praça tem mais de 2.900 desenhos por quadro).
- Pista, só hipótese: o Vibeden (`96ba6df6`) decora com `Coherent` os *storage buffers* de shaders que usam
  `LDG.CG` e ordena a memória do dispositivo nas barreiras; o nosso tradutor não faz isso. Como a build antiga também não
  fazia, sozinho não explica a regressão. Os nossos laços de `CAS` já usam o valor devolvido (`24a58262`).
- Falha à parte: o primeiro erro sai no log como `maxwell3d_vk_backend_error`, sem o detalhe do Vulkan. Ele se perde em
  `maxwell_3d_sink/handles.rs` (`readback_dirty_ssbo_records` e `land_filtered_with_inner`).

## Ocarina, antes e agora (3 rodadas de cada, mesmos botões)

| Cena | `5fffca15` | `9465fd14` | com `image_alias=gpu` |
| --- | --- | --- | --- |
| Abertura | `41,9` | `41,5` | `41,4` |
| Lista de saves | `9,7` | `9,5` | `9,3` |
| Mundo, com o carregamento | `0,8–1,2` | `1,0–1,4` | `1,1–1,9` |

- As otimizações da biblioteca não se refletem nele. Uma das 3 rodadas antigas caiu; as novas, nenhuma em 8.
- Lista de saves: três imagens de armazenamento de *compute* por quadro leem por cima de imagens desenhadas. É o caso que
  `image_alias=gpu` resolve para desenhos; `try_hand_over` não é chamado em `compute.rs`.
- Mundo: comparação de janelas de SSBO byte a byte (`refresh_gpu_dirty_clean_pages`) e checagem de sobreposição
  (`DirtySsboIndex::overlaps_exact_phys`). O resto da cena do *Capcom Arcade 2nd Stadium* é o mesmo.

## Falta, em ordem

1. O bloqueio acima.
2. A/B de `image_alias` (`land` contra `gpu`, N ≥ 3) e, se ganhar, os perfis rápidos.
3. Amberlith de Switch 1 e de Switch 2 sem falhas nossas.
4. Biblioteca inteira uma vez; seção 1 do `status.md` (rascunho abaixo) e âncoras do Ocarina e do FE.
5. Cada commit compila sozinho (falta de `af9d6c5e` em diante), `cargo xtask check` completo (não roda desde
   `8b7d5b1f`), revisão de `8849604f`, conferência de que não há firmware nem chaves, e então a `dev`.

O tradutor não tem `CASP` (o do Vibeden também não); o interpretador tem. O jogo pararia com `UndefinedInstruction` quando
o bloco fosse traduzido; nenhum da biblioteca mostrou isso.

### Rascunho da seção 1 do status

**Marco atual:** (a preencher no fechamento)

- **Base Switch 1 madura (Waves 1–29):** CPU A64 + A32 (`Interp`, `dynarmic-base`, `dynarmic-fast`, oráculos nas duas bibliotecas), `viberden-shader` (`TRANSLATOR_REVISION 48`), 3D + compute + 2D + apresentação em Vulkan, VIC/NVDEC com vídeo, HOS com 97 serviços, `.vrtrace`, saves, atualizações, DLC, mods, cheats, perfis por jogo e GUI.
- **Biblioteca comercial Switch 1 ao vivo (RX 9070 XT, uma placa só):** (a preencher com a rodada da biblioteca inteira)
- **Imagens que usam a mesma memória** (architecture §7.4.3 e §7.4.4) eram a causa dos jogos abaixo de 10 FPS. A troca dentro da placa vive na política `image_alias=gpu`; o padrão segue `land` até o A/B nos dois fabricantes. 
- **Travas e threads:** `cargo xtask stress` (tools.md §1.2) passa com 40% do processador ocupado, nos três motores e como Switch 2.

**Falta para jogos específicos:**

- *Eiyuden Chronicle* pede a atualização do jogo. *New Super Mario Bros. U* cai sem o firmware (ponteiro nulo em `pc=0x1218578`). *Capcom Arcade 2nd Stadium* tem duas texturas *bindless* cujo índice o tradutor não rastreia.
- *Switch Sports*: o vídeo é copiado por cima de uma profundidade desenhada (~26 esperas de 14 ms por segundo). Caminhos: escrever só os bytes da cópia em `MaxwellBackExecutor::write_dma_operand`, ou um gancho no `Maxwell3dDrawSink` com `image_alias=gpu`.
- *Little Nightmares*: a janela de 64 KiB da constante 1 cai em cima do mapa de sombras; só some com conversão na placa.
- *Dragon Quest XI*: a queda na abertura foi resolvida na raiz (threads no núcleo certo e `cpu_cold_code=interpret`, architecture §5.1): 0 quedas em 19 com 40% do processador ocupado.

**Esperas que ainda sobram:** draws indiretos lidos na CPU (*Rune Factory Guardians*, 27 por segundo; *Switch Sports*, 60 por segundo); imagem recusada pelo casador de *storage* quando outra superfície suja a cobre; primeira escrita de uma imagem por compute espera o worker; relatório numa página que tem outro registro é escrito na hora; textura do banco com só parte dos níveis desenhados mostra zero no resto; trava do kernel segurada por até `2,8 ms` em `nvhost-nvdec`/`nvhost-vic`.

**Próximas ideias, por retorno esperado (hipóteses):**

1. Lista de blocos traduzidos guardada entre partidas e compilada antes de o jogo precisar (`PrecompileShared` já existe na biblioteca rápida; o Vibeden faz isso). Tira a tradução, os quadros e o som perdidos da segunda partida em diante.
2. Ler o código do guest em pedaços, e não por instrução, na tradução (10% dela) e trocar as alocações por bloco (outros 10%).
3. Submissões de Host1x fora da trava do kernel; conversor de vídeo dividido entre threads (`4,6 ms` por quadro Full HD).

**Switch 2 adiantado (RX 9070 XT):**

- *Ocarina* (`0400486024DEC000`): `40` aberturas seguidas sem trava, save carrega, mundo igual à referência da NVIDIA e HUD estável. 
- `amberlith-ounce-1.31.0` (`quick`, sem `nvn2`, que exige o NVN em alto nível): (a medir)
- Opcodes Ampere sem tradução (param com erro claro): `double`, atômicos em memória compartilhada, formas *bindless* de textura e imagem, `ULDCG`, `AL2P` e `UBRA`, entre outros.
- Lacunas conhecidas, sem travamento nem corrupção observados: contador de pixels não acorda quem espera pelo valor dele (o canal só relê de tempos em tempos); limite de invocações por grupo de malha não conferido (o de grupos é); sobreposição RT/ZETA conferida pela faixa inteira.

**Pendências abertas para o próximo lote:** `#348 [D1]` (`LDC.IS` declara 18 UBOs e `fetch_stage_cbufs` ainda rejeita slot vazio com `maxwell3d_missing_cbuf`), `#348 [D2]` (preencher `demote_to_helper_invocation`, `dual_source_blend`, `vertex_input_types`, `uint`/`sint`/`sampled_buffer_tex_mask` em `viberden-gpu-vk`), `#330 [D1]`, `#325 [D1]`/`[D2]`, `#323 [D2]/[D3]/[D4]/[D6]/[D7]`, `#304 [D1]/[D2]` e `D-A32W1-1`.
