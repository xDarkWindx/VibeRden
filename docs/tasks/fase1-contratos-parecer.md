# Parecer externo — Etapa 1.0 por lote

**Bloqueado para integrar o conjunto e congelar os contratos.** Devolver apenas
as correções de R1–R8 e seus testes. As aprovações abaixo valem para o escopo de
1.0. O código das frentes A–F será conferido quando existir.

Revisei `origin/revisar/fase1-contratos@042e5649ad2022cf6ade77d0a5a8458039353a76`
sobre `c4d7de9` (16 commits, 28 arquivos). Linhas relativas a esse HEAD.
`CPU/` indica `crates/viberden-types/src/cpu/` e `JIT/` indica
`crates/viberden-cpu-dynarmic/src/`. `Plano` indica `docs/tasks/fase1-contratos.md`.

| Lote | Veredito | Evidência e pendências |
| --- | --- | --- |
| 1.0.1 · Contexto e paradas | Aprovado | `CPU/context.rs:82–97,172–179,280–322,367–413` e `CPU/halt.rs:35–40,108–126,252–299`. NZCV, FPSR, ordem dos pares SIMD e interrupções não vazias. |
| 1.0.2 · Núcleo e ambiente | Bloqueado | R1 e R2. B1 e o consumo antes da drenagem de B2 estão contemplados em `CPU/core.rs:97–127` e `CPU/interrupt.rs:117–126,158–175`. |
| 1.0.3 · ABI Dynarmic | Bloqueado | R1–R7. Cabeçalho válido em C11 e C++20. Os testes da ponte real continuam na Frente B. |
| 1.0.4 · Acesso à memória | Aprovado como contrato | `crates/viberden-memory-model/src/guest_access.rs:198–220,240–259,478–555,577–588,617–630`. B4 e B9 definidos. Há uma limitação reproduzida no mock abaixo. |
| 1.0.5 · Plataforma | Aprovado | `crates/viberden-hw-spec/src/platform.rs:90–134,150–183,189–275,448–512`. Conferem os quatro pools, os dois limites de ticks e o prazo absoluto de D6. Ressalva de fonte NX2 mantida. |
| 1.0.6 · Integração | Bloqueado | R8 e bloqueios herdados. A divisão de VI, Vulkan, shaders e replay e os critérios visuais constam no Plano:288–315. |

## Bloqueantes

### [B] R1 · Preservar a reserva entre duas instruções da mesma thread

`CPU/env.rs:200–205` e Plano:139,201 mandam limpar a reserva no “halt”.
`StepComplete` e `TicksExhausted` também são `HaltReason`. Limpar em cada
retorno de `step` faz `LDXR` seguido de `STXR` falhar sempre no oráculo.
Na base `Vibeden@3c88b753`, `src/dynarmic/src/dynarmic/backend/x64/emit_x64_memory.cpp.inc:302–307`
salta sobre a escrita se o estado local está zerado. No sentido inverso,
`CPU/core.rs:139–143` e `JIT/lib.rs:384–394` só limpam via handle nativo,
sem receber o ambiente que guarda a reserva física e a proteção da página.

**Fechar** definindo os eventos exatos de limpeza e o responsável por limpar
ambos os estados fora do JIT. Testar dois passos e dois orçamentos sem troca
de thread, com sucesso sem interferência. Repetir com CLREX, troca de thread e
escrita A → B → A por alias. Exigir falha de STXR sem efeito e retirada da
proteção quando não houver outra reserva. Incluir o caminho de 128 bits.

### [B] R2 · Falha de controle permite continuar com código ou reserva antigos

`CPU/core.rs:129–143`, `JIT/lib.rs:196–215,353–394,1213–1220`. Injetei
`VIBERDEN_STATUS_INTERNAL_ERROR` em `invalidate_cache_range`. O contador subiu
para 1 e o `step` seguinte chamou o backend uma vez e devolveu `StepComplete`.
O mesmo tratamento vale para `clear_cache` e `clear_exclusive_state`. Após
reescrever código, o núcleo pode executar a tradução anterior.

**Fechar** propagando o erro pelo contrato comum e impedindo reentrada até
recuperação válida, ou tornando a falha fatal para o núcleo. Injetar os três
erros e exigir zero chamadas subsequentes a `run` e `step` enquanto inválido.

### [B] R3 · A arena fastmem pode morrer antes do núcleo

`JIT/abi.rs:402–406,1024–1052` e `JIT/lib.rs:100–108,121–165`. Com Rust seguro
criei um núcleo usando o endereço de um vetor de 4096 bytes, 12 bits e tamanho
4096. Pude liberar o vetor com o núcleo vivo. A validação confere a geometria.
O risco de acesso inválido surge quando o JIT real usa o endereço retido.

**Fechar** vinculando o núcleo a um dono da arena com endereço estável e vida
até a destruição, ou isolando a criação com ponteiro cru em uma API `unsafe`
com obrigações explícitas. Até lá, o construtor seguro pode recusar fastmem.
Verificar que código seguro não consegue liberar a arena primeiro.

### [B] R4 · Monitor e núcleo podem pertencer a bibliotecas diferentes

`JIT/library.rs:142–157,171–210,220–225,274–299` e `JIT/lib.rs:121–145`.
Com dois registros públicos carreguei tabelas simuladas Base e Fast no mesmo
processo e criei o núcleo Fast com o monitor Base. O ponteiro confere com o
monitor recebido, mas falta a identidade da imagem. O teste em
`JIT/lib.rs:946–969` já mistura registros distintos ao simular erros de criação.

**Fechar** restringindo a injeção de tabelas ao carregador confiável e aos
testes. Exigir registro único de produção e associar o monitor à imagem que
o criou. Rejeitar a mistura antes de chamar `create`, inclusive para duas
instâncias incompatíveis da mesma variante. Preservar reuso entre sessões.

### [B] R5 · A configuração Base aceita otimizações proibidas

`JIT/abi.rs:141–150,1003–1021` e `JIT/lib.rs:121–145`. Na imagem Base simulada,
ativei `CONFIG_FLAG_ALLOW_UNSAFE_OPTIMIZATIONS` e passei `CONFIG_FLAGS_ALL_KNOWN`.
A criação teve sucesso, embora a própria ABI proíba esse bit em Base. O chamador
também fornece a máscara que deveria informar o suporte efetivo da biblioteca.

**Fechar** separando capacidade da imagem e política autorizada. Recusar o bit
em Base mesmo com suporte declarado. Obter capacidades de fonte confiável e
exigir a guarda de B6 em debug e verify. Testar rejeição antes de `create` e
conferir a configuração aplicada na ponte real.

### [B] R6 · Falta a verificação de concorrência exigida para o wake

Plano:213 declara cobertura em `loom`. `docs/architecture.md:148–152,1889`
exige essa prova para primitivas próprias. `JIT/wake.rs:80–107,111–149` combina
admissão por CAS, contagem de chamadas e destruição. Os testes em
`JIT/wake.rs:206–289,341–377` usam threads reais. Não encontrei `loom` no
código nem no `Cargo.lock` desse HEAD. Não observei falha de destruição no
protocolo de produção.

**Fechar** exercitando com `loom` a lógica usada em produção, incluindo admissão
concorrente com fechamento, último retorno, dois produtores e wake tardio.
Exigir progresso, destruição única e nenhum uso após destruição. Corrigir a
declaração de cobertura até existir evidência.

### [B] R7 · Testes paralelos compartilham o log de destruição

`JIT/lib.rs:441,475–480,512–519,887–892,972–977`. O mutex protege cada acesso,
mas outro teste pode substituir `NEXT_DROP_LOG` entre a criação do monitor e
a do núcleo. No HEAD original, os seis testes de `tests::` que usam
`make_image_and_monitor`, com seis threads, falharam na 12ª execução em
`lib.rs:975`. O log já continha uma destruição antes de `drop(core)`.

**Fechar** atribuindo um log por instância de teste e vinculando o núcleo ao
log do próprio monitor. Forçar duas criações intercaladas e verificar a sequência
`core, monitor` de cada par, mantendo o paralelismo.

### [B] R8 · Sessão publica como efetivos layouts sem pool de aplicação

`crates/viberden-session/src/runtime.rs:686–702,1112,1415–1436` e
`crates/viberden-hw-spec/src/platform.rs:154–183,318–370`. Executei os dois
testes. A sessão aceita Switch 2 com 4, 6 ou 8 GiB e Switch 1 com 12 GiB.
Para as mesmas quatro combinações a plataforma retorna `None`. A permissão
dos overrides já existia. A integração deixou dois contratos incompatíveis
para quem dimensionar a RAM e o heap.

**Fechar** resolvendo layout e pool juntos na abertura da sessão. Recusar
combinações sem pool com erro explícito ou definir o suporte correspondente
na fonte única. Verificar a matriz completa, incluindo `auto`, no resultado
da abertura e no log efetivo.

## Observações [D] e limites de aceite

- **B4, modelo de teste.** Em `crates/viberden-memory-model/src/guest_access.rs:931–1013`,
  `let _` descarta `Ok(BlockedByProducer)` de `page_ledger.rs:2357–2373` após
  copiar os bytes. Armei um produtor de imagem em PA 0, mapeei VA 0x1000
  e escrevi um byte. Obtive `Ok(())`, RAM `0xAA`, uma entrada na fila e
  `ContentEpoch` ainda em 0. Fazer o mock recusar produtor ativo antes da cópia
  se ele não modela o pouso. Na Frente C exigir revalidação integral após a
  espera. O resultado observado é do mock, sem implementação de host-mem nesta faixa.
- **D5, latência.** `CPU/core.rs:73–77` e Plano:105. Com saldo 5, bloco de 4
  seguido de outro de 4, o segundo entra com saldo 1. Podem rodar 8 instruções
  até a saída. A base x64 debita no final e encadeia por saldo positivo
  (`backend/x64/a64_emit_x64.cpp:147–151,664–686`). Corrigir a fórmula ou
  mudar a checagem. Sem ligação, `run` ainda pode executar um bloco inteiro.
- **ABI.** `JIT/lib.rs:240–248` e `JIT/convert.rs:368–379` aceitam qualquer
  parada decodificada. Injetei `TicksExhausted` em `step` e o valor chegou ao
  chamador. Recusar também `StepComplete` em `run`. Plano:83 deve exigir uma
  instrução concluída antes de converter invalidação em `StepComplete`.
- **Desempenho.** `JIT/lib.rs:223–226` e `JIT/trampoline.rs:45–59` usam
  `dyn CpuEnv` nas leituras, em conflito com `docs/architecture.md:105–106`.
  Preservar a segurança para ambientes distintos de `042e564`. Avaliar tabela
  especializada por chamada ou enum fechado e medir no caminho real.
- **Rastreabilidade.** Plano:278 cita `3b0bbf2` para 1.0.5. Na faixa publicada
  constam `ee2d278` e `5411c26`. Plano:96 pede B antes de `take`. Os dois casos
  de `CPU/interrupt.rs:433–489` injetam B depois. Incluir a ordem exata.
- **Escopo futuro.** B5–B8, D1, D2 e D7 têm critérios de integração na seção 4
  do Plano. Exigir as provas na biblioteca real, inclusive PC preciso, efeitos
  posteriores à falha, FPSR, capacidade do monitor e retry LSE. A matriz da
  seção 8 cobre imagem e custo por frente. Esta rodada não comprova pixels ou FPS.

## Verificação

`git diff --check` na faixa, cabeçalho com GCC C11 e G++ C++20, Rust 1.100.0
em Linux x64. Executei os testes dirigidos de R7 e R8 no HEAD original.
Em cópia isolada com testes temporários adicionais, mantive o código de produção
intacto e reproduzi R2–R5, o retorno indevido de `step` e o caso do mock B4.
A ponte simulada não acessou memória liberada nem executou código nativo do JIT.
Não repeti `xtask check`, mutação ou validação de hardware. O 6/6 foi informado
pela autoria e pode coexistir com a falha intermitente de R7.
