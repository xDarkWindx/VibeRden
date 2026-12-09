# Parecer do plano na `dev` (descartável: `git rm` quando o planejador decidir os `[D]`)

**Veredito:** nenhum `[B]` aberto. As três correções foram escritas por quem apontou os
bloqueios, então ainda pedem conferência de um segundo agente antes de valerem como fechadas.

| `[B]` | Onde fechou | Condição de fechamento |
| --- | --- | --- |
| Falta de fastmem com dois tratadores do SO competindo | `docs/architecture.md` §6.3 item 4 | Um único decisor de falta; `viberden-host-mem` não instala VEH/`sigaction` para a arena |
| Cross-check Windows na nuvem quebra com dependência C/C++ em crate puro | §2 e `docs/tools.md` §1 | Medido: `zstd` falha, `ruzstd` passa em `x86_64-pc-windows-msvc` e `aarch64-linux-android` (1 rodada cada) |
| Porta do `dynarmic-fast` inalcançável como escrita | §6.2 | Cada correção de `289b7bc0` fecha com teste discriminante ou nota de inalcançabilidade |

## `[D]` para o planejador decidir

1. **Coluna "Fixado AGORA" voltou a inchar** (`docs/architecture.md:868`, `:654`): cerca de doze
   ferramentas de bring-up e "mesh/task shaders completos" entram como fundação. Não são baratos
   nem difíceis de retroajustar; cabem em "construído junto com o primeiro consumidor".
2. **Duas afirmações sem fonte** (`docs/architecture.md:656-657`, `:663-664`): "16 slots estáticos
   na RE Engine / PRAGMATA" e "12–82 s em `texture_pass.cpp`". Não achei em `xLichx`
   (`docs/nx2`, `tools/nx2`) nem no `Vibeden` fora do `_archive`. Citar a origem ou tirar o exemplo.
3. **Leitura de volta em lote está nos dois lados** (`docs/architecture.md:528-531` exige no
   `exact`; `:634` lista como lição pós-trace). Mesma coisa com a arena linear (`:561` contra
   `:639` e a linha de §12 em `:858`). Escolher um lado.
4. **`docs/tools.md:130-150` duplica a lista de métodos de `viberden-control`** de §11.1/§14, para
   ferramentas que ainda não existem. Vira tabela mantida à mão; gerar do código quando existir.
5. **`cpu_backend=verify` não diz qual biblioteca compara** (`docs/architecture.md:388`), e
   `docs/status.md:24` põe a `fast` já na Fase 1, antes da porta de §6.2.
6. **D4 segue aberta** (`docs/status.md:33`): onde rodam os traces comerciais.

**Não rodei:** nada em Windows, nenhum build do `dynarmic`, `xFritchx` não foi lido.
