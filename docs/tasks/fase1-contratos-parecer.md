# Parecer externo — Contratos da Etapa 1.0

**Bloqueado para congelar os contratos e abrir as cinco frentes.** Corrigir B1–B9
e devolver para revisão apenas os trechos alterados e seus critérios de teste.
O trabalho independente de 1.0.1 e 1.0.5 pode avançar. Para fechar 1.0, definir
o comportamento, o responsável e o teste de cada bloqueio. Executar os casos
que exigem JIT, HOS ou GPU reais quando a respectiva frente os integrar.

## Escopo e evidência

Li integralmente os cinco anexos. As linhas sem nome de arquivo remetem a
`fase1-contratos.md` (271 linhas, SHA-256
`3fcb300fe4df20c3ba5b006d370cadf57282e5d2d42e84773f9073c2c5d58ee5`).
A autoria informou `feat/phase1-contracts@f91598f`. A branch e o objeto não estavam
disponíveis no remoto para confirmar identidade. Em divergências prevalece o consolidado.

Base de conferência no VibeRden em `23f1ed0`. Referências do Dynarmic relativas a
`Vibeden@3c88b753/src/dynarmic/src/dynarmic/`. Os números B e D abaixo são locais a este parecer.
Confrontei o plano de arquitetura com as matrizes e consultei o histórico de
`src` do Vibeden até `8f45ec86` por tema. Os casos históricos indicam riscos a
exercitar no VibeRden. A revisão não reproduziu esses defeitos em execução.

## Bloqueantes

### [B1] Uma falha pode virar um contexto válido e zerado — 1.0.2 e 1.0.3

Linhas 113–115, 176 e 195, `fase1-103-dynarmic-abi.md:85–88,229–231,287`.
Se `get_context` falhar ou devolver reserva inválida, o scheduler pode salvar
`CpuContext::default()` na KThread ou no snapshot antes de a próxima execução
entregar `InternalFault`. O contador e o log não impedem o consumo desses registradores.

**Fechamento.** Tornar a leitura falível no próprio `CpuCore` e propagar a falha
antes de publicar ou trocar o contexto. Definir também a reação aos erros de restauração
e TLS. Injetar erro da ABI e `_reserved != 0` pela interface comum. O último contexto
válido deve permanecer intacto, sem retomada com estado parcial.

### [B2] Uma segunda IRQ pode desaparecer durante a confirmação — 1.0.2

Linhas 65, 93–106 e 117, `fase1-102-cpu-core.md:81–86,154–155,334–336`.
O dono observa IRQ e trata o evento A. Antes de limpar, um timer publica B no mesmo
bit já ligado. O `fetch_and` seguinte apaga ambos. Na reentrada, o dono vê zero e
limpa EXT ou trata o wake como espúrio. Essa ordem é válida até com `SeqCst`.
A prova cobre a entrada no JIT, mas não o reconhecimento da fonte.

**Fechamento.** Definir a fonte persistente do trabalho e a ordem de confirmação.
Por exemplo, consumir atomicamente o bit antes de drenar a fonte e revalidá-la antes
de dormir. Explicitar a semântica de nível de PAUSE e STOP. Forçar A → observação →
B → limpeza em teste determinístico e demonstrar que B é atendido sem terceiro sinal.

### [B3] A reserva exclusiva não acompanha todas as escritas físicas — 1.0.2–1.0.4

Linhas 127–129, 184, 190, 215–217 e 268, `fase1-103-dynarmic-abi.md:166–181,210–215`.
O núcleo faz LDXR e lê A. Outro escritor grava B e depois A na mesma posição física,
inclusive por outro endereço virtual. O CAS com `expected = A` pode aceitar STXR
mesmo após a perda da reserva. O monitor recebe endereço virtual
(`interface/exclusive_monitor.h:33–43,48–63`). Falta o contrato que liga as escritas
comuns, inclusive fastmem, às reservas de ambos os backends.

**Fechamento.** Definir como a leitura exclusiva registra a reserva e como cada
escritor a invalida por faixa física, de forma indivisível em relação ao commit de
STXR. Verificar em ambos os backends o caso A → B → A por alias, uma escrita HLE,
uma troca de contexto e o sucesso sem interferência. STXR rejeitado não altera RAM,
época ou log.

O protocolo também precisa respeitar `docs/architecture.md:442`.
`backend/x64/emit_x64_memory.cpp.inc:252–255,311–314` chama a memória sob o
bloqueio do monitor (`interface/exclusive_monitor.h:36–44,54–64` e
`backend/x64/exclusive_monitor.cpp:32–54`). A leitura pode aguardar a GPU
(`fase1-104-mem-access.md:152,251–253`). Se o pouso precisar limpar o mesmo
monitor, a espera é circular. Resolver esperas fora da seção crítica e revalidar
a reserva e o mapeamento ao entrar. Forçar LDXR sobre produtor pendente e
demonstrar progresso de outro núcleo em faixa independente até liberar a fence.

### [B4] A escrita pode falhar depois de modificar a RAM — 1.0.4

Linhas 206–218 e 268, `fase1-104-mem-access.md:250–253,263`.
A sequência proposta grava, atualiza o ledger e só então enfileira cada segmento.
Com dois segmentos físicos e uma vaga, o segundo registro falha após a cópia
(`crates/viberden-memory-model/src/write_log.rs:179–185,278–289`).
Além disso, `page_ledger.rs:2357–2373` pode devolver `Ok(BlockedByProducer)`
ou falhar ao avançar a época. A GPU pode consumir uma versão antiga ou um pouso
sobrescrever a escrita. O desenho atribui mutações ao host enquanto
`docs/architecture.md:383–385,415,728–730` reserva o ledger ao Back.

**Fechamento.** Nomear quem serializa a transição com o Back e como cada escritor
obtém seu acesso exclusivo. Validar a faixa toda, estabilizar o mapeamento, resolver
produtores e garantir capacidade de publicação antes da cópia. Especificar o que
ocorre se uma faixa excede a capacidade total da fila. Testar dois segmentos com
uma vaga, escritor desconhecido e produtor rearmado. A recusa deve preservar os
bytes e não publicar parte da operação. O sucesso deve publicar cada faixa uma vez.

### [B5] Pânico em callback de memória pode deixar o bloco continuar — 1.0.3

Linhas 79–80 e 184–186, `fase1-103-dynarmic-abi.md:125,148,191,291`.
A ponte sinaliza apenas `UserDefined4` no pânico. Na base x64,
`backend/x64/a64_emit_x64_memory.cpp:412–430` testa especificamente `MemoryAbort`
após o acesso. Uma leitura interrompida pode deixar a instrução seguinte usar um
resultado inválido e gravá-lo antes da saída do bloco.

**Fechamento.** Definir saída imediata e segura para callbacks falhos, inicializar
as saídas consumidas pela ponte e preservar a causa `FfiCallbackPanic` acima de
`MemoryFault`. No caminho de dados preciso, sinalizar também `MemoryAbort` ou provar
mecanismo equivalente. Na Frente B, executar uma carga seguida de store no mesmo
bloco JIT, injetar pânico na carga e conferir sentinela intacta e causa exata.
A vtable simulada valida a conversão, mas não a saída do código gerado.

### [B6] A base escolhida contém a alocação condicional de UCVTF — 1.0.3 e Frente B

Linhas 169, 181–183 e 267, `fase1-103-dynarmic-abi.md:155,195` e
`docs/architecture.md:491–519`. Sem AVX512F, `EmitFPFixedU64ToSingle` em
`backend/x64/emit_x64_floating_point.cpp:2050–2084` emite `js` na linha 2069
e pede `ScratchGpr` na 2075. Sob pressão, o alocador pode salvar um registrador
apenas no caminho com bit 63 ligado e assumir que o salvou nos dois. A base é
anterior à correção `4bcd3ca3` e à guarda `97e7c73d` exigida em debug e verify.
O caso de corrupção no Windows foi registrado numa versão posterior do Vibeden.
Na base confirmei o padrão de emissão por inspeção.

**Fechamento.** Incluir na especificação da base a alocação antes da bifurcação
e a guarda efetiva. Auditar também o outro emissor alterado em `4bcd3ca3`
(`EmitVAddrLookup`) ao integrar a tabela de páginas. Rejeitar configuração
obrigatória sem suporte. Conferir a
máscara no emissor (`backend/x64/block_of_code.cpp:79–96`). Forçar o caminho
sem AVX512F, com pressão de GPRs e os dois valores do bit 63. A guarda deve
detectar o emissor antigo. No corrigido, comparar resultado, registradores
vivos e FPSR com `InterpA64` em `verify-base` no Windows e Linux, em ordem total.
Manter a avaliação de `fast` na Fase 2, inclusive os quatro casos de `289b7bc0`.

### [B7] A tradução pode antecipar uma falta de execução — 1.0.2 e 1.0.3

Linhas 79, 126, 180 e 184–186, `fase1-103-dynarmic-abi.md:124,171,191`.
Coloque um ADD no último endereço de instrução de uma página executável e
negue execução à próxima. `Run` traduz o bloco antes de entrar nele
(`backend/x64/a64_interface.cpp:74–88,244–263`). A busca seguinte já pode falhar
durante a tradução (`frontend/A64/translate/a64_translate.cpp:23–37`). Aplicar a
regra geral de `MemoryAbort` nessa busca impede até o ADD de rodar, pois a entrada
testa a parada antes do salto (`backend/x64/block_of_code.cpp:266–270`).

**Fechamento.** Para falta de execução do guest na tradução, devolver
`std::nullopt` ao tradutor e emitir `NoExecuteFault` para aquele PC. Só entregar
a falta quando o fluxo atingir esse PC. Preservar o tratamento fatal de falhas
internas. Comparar o JIT com e sem cache a dois passos do interpretador. Exigir um ADD,
PC da página seguinte e causa correta para `PermissionDenied` e `Unmapped`.
Conceder execução, invalidar o bloco afetado e verificar que o código novo roda.

### [B8] O callback de DC ZVA pode falhar e o bloco continuar — 1.0.3

Linhas 79, 131 e 184, `fase1-103-dynarmic-abi.md:148,155,183,191`.
Com `HOOK_DATA_CACHE_OPS` ligado, a tradução mantém o callback e continua
(`frontend/A64/translate/impl/sys_dc.cpp:10–12,31–33`, `ir/opt_passes.cpp:446–449`).
`backend/x64/a64_emit_x64.cpp:525–529` chama o host e segue sem o teste de
aborto das cargas e escritas (`backend/x64/emit_x64_memory.cpp.inc:105,183`).
Mesmo que B5 arme `MemoryAbort`, uma escrita posterior ainda pode ocorrer.

**Fechamento.** Garantir uma saída precisa no ponto do callback falho. No JIT real,
executar `DC ZVA` em página somente leitura seguido por uma gravação em sentinela
gravável no mesmo bloco. Conferir PC, causa e ambas as regiões intactas. Repetir
com pânico. No sucesso, comparar com A o bloco de 64 bytes alinhado para baixo,
os bytes vizinhos e a execução única da instrução seguinte.

### [B9] O contrato de zero permite apagar páginas vivas de um alias — 1.0.4, C e D

Linha 217 e `fase1-104-mem-access.md:137–147,158,253,294` associam o zero
privilegiado a `svcMapMemory` e `svcUnmapMemory` sem delimitar a condição.
Em `Vibeden@8f45ec86/src/core/hle/kernel/k_page_table_base.cpp:1074–1105,1177–1199`,
o destino recebe o mesmo grupo físico da origem. O kernel restringe a origem
e restaura suas permissões ao remover o alias. Zerar nesses passos destrói dados.
A sequência também consta em `Atmosphere-NX/Atmosphere`, arquivo
`libraries/libmesosphere/source/kern_k_page_table_base.cpp:879–940,990`
(blob `5f1a5b19b829118605b3123e94988f524473f906`).

**Fechamento.** D identifica quando há obrigação real de zerar. C separa mudança
de mapeamento (`MappingEpoch`) de escrita (`ContentEpoch`). Gravar A na origem,
mapear, ler A pelo destino, gravar B em parte do destino e desmapear. Conferir B
na origem, vizinhos intactos, permissões restauradas e nenhum registro de zero
pelo simples map/unmap. Manter um caso positivo de zero com publicação conforme B4.

## Observações para o integrador

- **[D1]** Linhas 47–57, 175 e `fase1-103-dynarmic-abi.md:80–86,287`.
  Separar a cópia sem perda da ABI do estado executável. A base x64 preserva
  NZCV em `a64_jitstate.h:59–65` e mascara FPCR/FPSR em `a64_jitstate.cpp:54–61,112–117`
  sob `backend/x64/`. Definir o tratamento dos demais bits no oráculo e testar
  set/get na biblioteca real, além do round-trip entre structs.
- **[D2]** Linhas 181 e 190. Ao criar o núcleo, conferir a contagem gravada no
  monitor real. Um monitor de quatro posições com configuração de seis e ID cinco
  passa nas verificações isoladas. Rejeitar antes de construir o JIT.
- **[D3]** Linhas 239–249. Tratar 39 bits como padrão e conferir os metadados do
  processo. `Vibeden@8f45ec86/src/core/hle/kernel/k_process.cpp:1218–1231` e
  `k_page_table_base.h:156–162` também distinguem A64 de 36 bits. Recusar
  explicitamente esse caso se ficar fora do escopo. No mesmo repositório,
  `board/nintendo/nx/k_system_control.cpp:130–132` identifica 6547 MiB como escolha
  do emulador para 8 GiB. Preservar essa ressalva ao expor o dado.
- **[D4]** Sincronizar `fase1-102-cpu-core.md:250,265` e `fase1-105-hw-spec.md:62,153`
  com as linhas 133 e 239 do consolidado (`u32` e método derivado). Atribuir ao
  integrador a migração de `crates/viberden-session/src/runtime.rs:685–705` para
  evitar duas fontes de layout e núcleos. Validar também combinações rejeitadas.
- **[D5] Orçamento e parada (A/B/D).** A prova das linhas 100–106 cobre a publicação.
  Com blocos ligados e contagem ativa, `backend/x64/a64_emit_x64.cpp:147–151,664–686`
  debita ciclos por bloco e decide o salto pelo saldo. Especificar o limite de
  latência de PAUSE/STOP e a fronteira de comparação dos backends. Injetar o sinal
  em loop já ligado e repetir com orçamento menor que o bloco. Conferir ticks,
  PC e efeitos antes de vencer um timer.
- **[D6] Timer (1.0.5/D).** `fase1-105-hw-spec.md:136,163` prova arredondamento
  de uma duração. Se houver fração de tick no relógio de partida, com 32 ns por
  tick, partir de 31 ns e somar 2 ns como `floor(31/32) + ceil(2/32)` acorda
  em 32 ns. Arredondar o prazo absoluto de 33 ns para o tick 2 ou revalidar o
  prazo. Se o tempo virtual só avança por ticks inteiros, documentar essa premissa.
- **[D7] Ao habilitar LSE (A/B).** Linhas 72, 105 e 195. `Step` é armado antes
  de executar (`backend/x64/block_of_code.cpp:286–291`). CAS/LDADD podem repetir
  internamente no mesmo PC em `frontend/A64/translate/impl/load_store_exclusive.cpp:34–45,104–113`.
  Forçar `write_exclusive` falso e depois verdadeiro. Um `step` precisa completar
  uma instrução e uma única atualização. Distinguir a repetição interna de `B .`,
  que conclui sem mudar PC.

## Regressões do Vibeden a cobrir nos componentes reais

Os hashes curtos nesta seção remetem ao Vibeden. São casos de aceitação para
as frentes indicadas, conforme o consumidor entrar em uso. Reaproveitar os
cenários de `docs/architecture.md:1719–1743`. Evitar duplicá-los em mocks de 1.0.

### Memória, concorrência e ciclo de vida

- **C + Back.** Suspender uma operação de dois segmentos na fence e remapear
  apenas o segundo. Revalidar identidade, época, permissão e produtor da faixa
  inteira antes de operar (`docs/architecture.md:616–628`). Preservar a nova
  escrita contra o pouso antigo e só desarmar após confirmar os bytes.
  Cobrir mapeamento descontínuo e alias (`7c93c0e7`, `6dd9ce3d`, `cef42c45`, `f9d2d0c9`).
- **C.** No Windows, desmapear o meio de três regiões e conferir que as laterais
  continuam somente leitura e sem acesso, respectivamente (`f48984e9`). Em página
  host maior que 4 KiB, conferir o caminho que preserva a proteção de cada subpágina.
- **C/D.** Fazer leituras concorrentes de serviço e do último núcleo, cada uma
  com área temporária própria. Reservar uma fila por produtor efetivo. Um ID de
  serviço não pode indexar o vetor de núcleos (`09563d63`, `7d9a21e3`). No fim da
  sessão, publicar STOP antes de acordar o timer e fechar a admissão de novos
  mapas antes de drenar os aceitos e desmontar a memória (`52ea15f9`, `526b31b2`).
  Forçar essa ordem com um pedido em voo e conferir que o encerramento termina.

### Imagem e ordem de execução

Linhas 265–271. E cobre a decodificação e `GpuOp`. Antes do degrau 1B, F precisa
atribuir a integração de VI, Back Vulkan e shaders. A lista da rodada não nomeia
os responsáveis por essa entrega. `crates/viberden-gpu-core/src/pipeline.rs:57–83,707–729`
ainda modela clear e quad sintéticos. O contador de feedback preservado registra
uma decisão do rastreador. A legalidade do uso simultâneo depende do backend real.

- **E → Back.** Alimentar o mesmo envio palavra a palavra, em rajadas e com corte
  no meio do upload. Comparar bytes, ordem e contagem de draws instanciados
  (`9fca3e8f`, `8dcbeb8d`). Fixar o ordinal interno de cada operação antes de otimizar
  e preservá-lo em retries. Usar dois escritores sobrepostos no mesmo `WorkSeq`,
  com leitura intermediária (`docs/architecture.md:731–742`).
- **C/E → Back.** Clear DMA em palavras com sentinelas em bytes, relatório de
  consulta de 16 bytes atravessando página e leitura de uniforme no mesmo tick
  após escrita por alias. Verificar também o timestamp e a invalidação efetiva
  (`5982c380`, `577b4656`, `4d29c416`). Com clear diferido, conferir início e fim
  da consulta de oclusão em torno do trabalho que de fato desenha (`09210ad4`).
- **Back Vulkan.** Reproduzir a leitura de cor após escrita associada ao
  quadriculado de Bananza (blocos de 64 × 64 zerados em AMD, `10145453`).
  Comparar com profundidade apenas carregada
  e contar fins de passe desnecessários (`27d55981`). Para leitura e escrita no
  mesmo draw, demonstrar sincronização e layout legais ou recusar o caso em
  `exact`. Encerrar o passe anterior sozinho não resolve esse conflito.
- **E + Back.** Alternar RT e Zeta com estado dinâmico e conferir luz e sombras
  como no FE (`45e54ea2`). Forçar novo submit sem trocar o buffer de vértices e
  verificar que o vínculo é reemitido (`b8cd8bf5`). Cobrir compute → indireto →
  draw entre submits (`e901b647`), reinterpretação depth/stencil e atlas desenhado
  uma vez com pipeline atrasado, lido vários quadros depois (`b3fa2509`).
- **Shaders.** Além de `spirv-val`, verificar estruturalmente que o laço CAS
  realimenta a tentativa com o valor retornado pela troca, e que escopo e
  semântica das barreiras incluem os recursos acessados. Exercitar contenção
  com progresso limitado por timeout e saída conhecida (`7b3e333a`, `96ba6df6`).
- **VI + replay.** Em `exact`, comparar pixels pré-WSI com valores independentes,
  extensão, sequência, movimento e persistência nos quadros seguintes. Declarar
  tolerâncias antes do teste. Hashes iguais no round-trip comprovam repetibilidade.
  No primeiro desvio, localizar o primeiro passe divergente e rastrear o escritor
  (`docs/architecture.md:1402–1410`). Usar cenas sintéticas agora e os jogos NX2
  na Fase 2.

### Custo e critérios de promoção

- **Fase 1.** `fase1-104-mem-access.md:205` aloca acima de 64 bytes. Restringir
  esse caminho a uso esporádico ou reutilizar área por agente. Contar alocações,
  tempo de espera por motivo, cópias, bytes de readback, submissões, fins de
  passe e despertares por pacote. Separar espera necessária de serialização
  entre subsistemas (`2524207d`, `94a99458`). Manter `exact` como referência.
- **Fase 2.** Sob pressão de VRAM, misturar remapeamento esparso, atualização de
  uma camada e temporários ASTC em voo. Conferir bytes, pixels, pico e saldo após
  fence e cancelamento (`834736d0`, `8f45ec86`). Repetir em placa de 8 GB. Medir
  recompilações das mesmas variantes ao reabrir o jogo e custo na entrada
  da cena (`4bba193f`). Para mudar um
  padrão, comparar a mesma cena e configuração, A/B com N ≥ 3, ruído declarado,
  cauda e 1% low. Validar em NVIDIA e AMD no Windows conforme §13.1.

## Verificação realizada

Recalculei tamanhos, alinhamentos e offsets das seis estruturas em modelo C de
64 bits, os quatro tamanhos de pool em bytes e os dois limites de conversão
de ticks em `u64`. Conferem. A revisão de código de referência foi dirigida aos
trechos citados. Sem execução de JIT, testes Rust, mutação ou medição de desempenho.
O material avaliado contém desenhos e matrizes de teste.
