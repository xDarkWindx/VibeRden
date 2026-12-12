# Parecer externo — Contratos da Etapa 1.0

**Bloqueado para congelar os contratos e abrir as cinco frentes.** Corrigir B1–B5
e devolver para revisão apenas os trechos alterados e seus critérios de teste.
O trabalho independente de 1.0.1 e 1.0.5 pode avançar. Os achados são de desenho.

## Escopo e evidência

Li integralmente os cinco anexos. As linhas sem nome de arquivo remetem a
`fase1-contratos.md` (271 linhas, SHA-256
`3fcb300fe4df20c3ba5b006d370cadf57282e5d2d42e84773f9073c2c5d58ee5`).
A autoria informou `feat/phase1-contracts@f91598f`. A branch e o objeto não estavam
disponíveis no remoto para confirmar identidade. Em divergências prevalece o consolidado.

Base de conferência no VibeRden em `fde51d3`. Referências do Dynarmic relativas a
`Vibeden@3c88b753/src/dynarmic/src/dynarmic/`. Os números B e D abaixo são locais a este parecer.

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

## Verificação realizada

Recalculei tamanhos, alinhamentos e offsets das seis estruturas em modelo C de
64 bits, os quatro tamanhos de pool em bytes e os dois limites de conversão
de ticks em `u64`. Conferem. A revisão de código de referência foi dirigida aos
trechos citados. Sem execução de JIT, testes Rust, mutação ou medição de desempenho.
O material avaliado contém desenhos e matrizes de teste.
