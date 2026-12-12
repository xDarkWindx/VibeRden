# Parecer externo — Etapa 1.0, revisão do delta

**Bloqueado para integração por duas pendências em 1.0.3 e 1.0.6.**
R1–R4, R6 e R7 fechados no escopo de contratos. Em R5 e R8, os casos
originais passaram. Devolver somente os dois caminhos abaixo e seus testes.

Revisei os 8 commits de `042e564..6fd34bd` em `origin/revisar/fase1-contratos`,
HEAD `6fd34bdeb1ac72dc18f5b564007b4f729cc9e70f`. Linhas relativas a esse HEAD.
`JIT/` indica `crates/viberden-cpu-dynarmic/src/`. Referências nativas relativas
a `Vibeden@3c88b753/src/dynarmic/src/dynarmic/`.

## [B] R5 · A política de execução ainda permite combinações incompatíveis

Em `JIT/lib.rs:205–231` e `JIT/abi.rs:1016–1086`, Base rejeita otimizações
inseguras e a guarda de registradores é exigida em debug e Verify. Porém,
partindo de `default_config` (`JIT/lib.rs:1114–1137`), reproduzi três casos
independentes em **ambos** os modos `Exact` e `Verify`. Nas seis criações,
`DynarmicA64::new` chamou o backend simulado e retornou sucesso.

| Alteração isolada | Consequência na base nativa escolhida |
| --- | --- |
| Retirar `HOOK_DATA_CACHE_OPS` e definir `check_halt_on_memory_access = 0` | `backend/x64/a64_emit_x64_memory.cpp:412–415` omite o teste de aborto também para cargas e stores comuns. Uma instrução posterior à falha pode executar. Contraria `docs/tasks/fase1-contratos.md:81`. O teste `JIT/abi.rs:1688–1695,1757–1764` hoje exige aceitar essa combinação em Exact. |
| Definir `enable_cycle_counting = 0` | `interface/A64/config.h:314–316` desliga `GetTicksRemaining` e `AddTicks`. A checagem de entrada em `JIT/lib.rs:300–307` só detecta saldo já zerado. Um loop com saldo inicial positivo pode continuar sem devolver o controle por orçamento. |
| Ativar `FASTMEM_EXCLUSIVE_ACCESS` mantendo a arena nula | `backend/x64/a64_emit_x64_memory.cpp:356–361,396–401` seleciona a emissão inline de LDXR/STXR. `backend/x64/emit_x64_memory.cpp.inc:339–343,409–413` exige ponteiro fastmem válido. |

**Fechamento.** Rejeitar as combinações antes de `create`. Exigir faltas precisas
e contagem de ciclos em Exact e Verify enquanto não houver mecanismo equivalente.
Recusar exclusivas inline sem arena em qualquer modo. Com arena, só anunciar
suporte quando o caminho preservar o monitor físico de R1. Inverter a expectativa
incorreta e testar as seis recusas com zero chamadas ao backend, mantendo casos
válidos de controle. Na Frente B, conferir os efeitos com uma carga falha seguida
de store e um loop com orçamento positivo. Os efeitos nativos são deduzidos do
código de referência. A reprodução aqui cobre a aceitação pela ponte Rust.

## [B] R8 · A política muda para auto, mas a sessão conserva o layout anterior

`crates/viberden-session/src/runtime.rs:435–474,581–595,746–766,1202–1225` e
`crates/viberden-policy/src/registry.rs:92–103`. A abertura agora aceita as seis
combinações válidas e rejeita as quatro inválidas antes de consumir o ID.
O novo layout armazenado diverge da política quando a sessão sofre um rebaixamento.

**Reproduzido na sessão real de teste.** Abri Switch 1 com `memory_layout=6gb` e
chamei `downgrade_policy_to_exact(PolicyId::MemoryLayout, "test")`. A política
passou a `Auto` e o log anunciou `memory_layout=auto(safe_downgrade)`. O mesmo
log e a telemetria indicaram 6 GiB. O pool continuou em 5.154.799.616 bytes.
Para Switch 1, `auto` resolve 4 GiB e 3.444.572.160 bytes. Uma sessão recriada
a partir da política registrada terá outro layout.

**Fechamento.** Como o layout pertence à sessão, preferir recusar a mudança
após a abertura antes de alterar a política ou registrar sucesso. Se houver
uma etapa em que a mudança ainda é válida, atualizar política, layout e pool
juntos antes de expor o resultado. Testar 6 e 8 GiB → `auto` no Switch 1,
incluindo o estado anterior em caso de recusa, log, contador e telemetria.
Preservar a matriz de abertura em `runtime.rs:1509–1584`.

## Demais lotes e evidência de fechamento

- **1.0.1 e 1.0.5 aprovados.** Sem alteração de contexto, paradas ou fatos de plataforma.
- **1.0.2 aprovado.** `crates/viberden-types/src/cpu/core.rs:99–139,180–211`
  distingue retornos que preservam a reserva das limpezas obrigatórias.
  `interrupt.rs:492–518` cobre a segunda IRQ antes do consumo.
- **1.0.3, R1–R4 fechados.** `JIT/lib.rs:145–155,166–231,282–298,344–351,364–369,465–528`.
  Conferi LL/SC de 64 e 128 bits, recusa após erro de controle, retenção da
  arena, identidade do monitor e rejeição de paradas trocadas. `JIT/trampoline.rs:38–59,633–650`
  usa o ambiente concreto da chamada.
- **1.0.3, R6 e R7 fechados.** `JIT/wake.rs:212–234,249–285,643–760` e
  `JIT/lib.rs:1139–1153,1354–1375`. Os quatro modelos loom usam a máquina de
  estados de produção. Os logs de destruição agora são por instância.
- **1.0.4 aprovado como contrato.** `crates/viberden-memory-model/src/guest_access.rs:947–1014,2013–2074`.
  O mock recusa produtor ativo antes da cópia. Conferi a contagem de alocações
  para valores maiores que 64 bytes. A espera e o pouso reais cabem à Frente C.

**[D] Precisão das evidências.** Em `docs/tasks/fase1-contratos.md:5,188`, ajustar
o estado do parecer e qualificar a cobertura de loom. O modelo com dois produtores
limita a exploração a duas preempções (`JIT/wake.rs:696–699`). Em
`JIT/lib.rs:1810–1811,1842–1865`, o teste de retenção usa o endereço de um
`u64` para representar 64 GiB. Usar uma arena própria de 4 KiB com 12 bits
no caso positivo para cumprir as garantias de `FastmemArenaOwner`.

## Verificação dirigida

Linux x64, Rust 1.100.0. Passaram 30 testes selecionados da branch, incluindo
os quatro modelos loom. Repeti um grupo de seis testes com seis threads por
100 rodadas sem reproduzir a falha de R7. Cabeçalho aceito em C11 e C++20 e
`git diff --check` limpo. As reproduções de R5 e R8 usaram testes temporários
em cópia isolada com o código de produção intacto. Não repeti o `xtask check`
completo, mutação ou validação de hardware. Sem execução do JIT nativo, GPU ou
medição de desempenho nesta rodada.
