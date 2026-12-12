# Parecer externo — Etapa 1.0

**Aprovados os seis lotes para integração na dev. Zero bloqueantes de contrato.**
R5 e R8 fechados. Permanecem válidas as aprovações de R1–R4, R6 e R7 do
parecer `8d5c3d8`. Após integrar e verificar a dev, o orquestrador pode abrir
as cinco frentes da Rodada 1 conforme o plano.

Revisão independente dos três commits `6fd34bd..93bea21` de
`origin/revisar/fase1-contratos`. As linhas abaixo referem-se a
`93bea2107a2802fe0f308d6bb1e4dc3694bae6cb`.

## R5 · 1.0.3 · Política do JIT

`crates/viberden-cpu-dynarmic/src/abi.rs:1068–1100` e `lib.rs:221–231,1906–1979`
no mesmo diretório. Exact e Verify exigem faltas precisas e contagem de ciclos.
Ambos recusam exclusivas inline mesmo com arena. Sem arena, todos os modos
recusam essa opção.

Na imagem Fast simulada, as nove configurações inválidas resultaram em zero
chamadas a `create` e os três controles válidos chegaram ao backend. Repeti
os seis casos originais na imagem Base simulada. Todas as recusas ocorreram
antes de `create` e os dois controles válidos passaram.

## R8 · 1.0.6 · Layout da sessão

`crates/viberden-session/src/runtime.rs:582–605,1519–1594,1619–1670`.
A sessão recusa alterar `MemoryLayout` antes de modificar a política.
A matriz de abertura passou nas dez combinações. Em Switch 1 com 6 e 8 GiB,
a recusa preservou política, layout, pool e telemetria. Repeti a tentativa
duas vezes por layout e confirmei que o log completo de inicialização e o
contador `safe_downgrades` permaneceram idênticos aos valores iniciais.

## Evidência e limites

Passaram dez testes dirigidos da branch e dois testes adicionais em cópia
isolada, com Rust 1.100.0 em Linux x64. `git diff --check` limpo.
A arena positiva de teste possui 4 KiB próprios (`lib.rs:1773–1783,1866–1886`).
`docs/tasks/fase1-contratos.md:188` registra o limite de duas preempções
do modelo loom com dois produtores.

**[D]** Ao integrar a Frente B, completar a lista de validações de
`docs/tasks/fase1-contratos.md:173` com as restrições de R5 acima.
Manter as provas de faltas precisas, orçamento e reservas físicas no JIT real
antes de anunciar suporte às otimizações correspondentes.

Esta revisão cobre o delta de contratos. Não repeti `cargo xtask check` ou
mutação nem executei o JIT nativo ou a GPU física nesta rodada.
