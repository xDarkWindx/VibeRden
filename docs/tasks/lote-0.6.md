# Parecer do lote 0.6

**Veredito: bloqueado para promoção à `main`.** Revisão de `7063250..bbfc737` na `dev`. Os seis bloqueios abaixo trazem o caminho observado no código e o caso que deve confirmar a correção.

## Bloqueios

### [B1] Recursos Vulkan são destruídos sem confirmação de conclusão

Em `execute_present`, `vkQueueSubmit` já aceitou o trabalho quando `vkWaitSemaphores` é chamado. Um erro de espera, como `VK_ERROR_OUT_OF_HOST_MEMORY`, pode ocorrer com trabalho em voo. Mesmo assim, o renderer destrói os buffers de readback e staging. O shutdown e o descarte da swapchain também prosseguem quando a espera por idle falha. A VUID 00922 exige a conclusão dos comandos que referenciam o buffer. [Submit](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/headless.rs#L383-L397) · [Espera e liberação](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/headless.rs#L438-L457) · [Shutdown](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/context.rs#L55-L68) · [Swapchain](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/swapchain.rs#L115-L134) · [Vulkan](https://docs.vulkan.org/refpages/latest/refpages/source/vkDestroyBuffer.html) · [Erros de espera](https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitSemaphores.html)

Para fechar, injete um erro de espera após um submit aceito e verifique que buffers, memória e command buffer continuam retidos até a conclusão confirmada ou o tratamento de perda do dispositivo. Verifique o caminho de teardown com erro de idle também.

### [B2] O recorte perde imagens que já foram renderizadas

`TraceRecorder::open` captura mapeamentos, registradores, syncpoints e RAM. Uma imagem renderizada vive no backend Vulkan e seu conteúdo não é restaurado pelo snapshot. Se o primeiro quadro limpa a imagem e o segundo apenas a reapresenta, o original lê a imagem anterior. O recorte iniciado no segundo quadro cria uma imagem em `UNDEFINED` e segue até o readback sem inicializá-la. O sintético atual faz clear a cada quadro. [Snapshot](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-core/src/replay/record_from.rs#L46-L104) · [Present](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-core/src/replay/mod.rs#L611-L632) · [Imagem Vulkan](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/resources.rs#L255-L271) · [Sintético](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-core/src/synthetic.rs#L445-L472)

Para fechar, teste `--record-from 2` com um quadro 2 que reapresenta o quadro 1 sem novo draw ou clear. Exija o mesmo hash nos dois replays. Se esse corte for excluído do escopo da Fase 0, formalize a restrição e rejeite o recorte antes de publicar o arquivo. Uma apresentação sem pixels definidos precisa falhar de forma explícita.

### [B3] O cache de imagens usa o endereço virtual mesmo depois de remapeá-lo

`ImageKey` guarda espaço, VA e dimensões. `GmmuMap` e `GmmuUnmap` alteram a tradução, porém deixam a chave de imagem válida. Assim, após desenhar vermelho em `VA A → PA P` e azul em `VA B → PA Q`, remapear `A → Q` e apresentar `A` ainda seleciona a imagem vermelha. O replay verifica que o intervalo está mapeado e descarta o lastro físico antes da consulta ao cache. [Chave](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-core/src/replay/mod.rs#L127-L128) · [Remapeamento](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-core/src/replay/mod.rs#L346-L362) · [Seleção da imagem](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-core/src/replay/mod.rs#L620-L632)

Para fechar, teste o remapeamento e dois aliases para o mesmo lastro. O present deve refletir os pixels do lastro efetivo. Se o caso ficar fora do recorte sintético, devolva erro explícito ao detectar a dependência em vez de reutilizar a imagem anterior.

### [B4] Arquivos de saída do CLI podem sobrescrever o trace de entrada

A guarda compara caminhos apenas quando `--record` está presente e só verifica o destino de `--record` contra os demais caminhos. Uma entrada que coincide com `<out>/hashes.txt` ou `<out>/summary.txt` é lida e depois truncada pela escrita do relatório. Para arquivos existentes, caminhos canônicos diferentes também podem apontar para o mesmo arquivo por hard link. [Guarda](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-cli/src/replay.rs#L72-L126) · [Chamada](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-cli/src/replay.rs#L331-L346) · [Escrita](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-cli/src/replay.rs#L389-L395)

Para fechar, teste colisão direta e por alias entre a entrada e cada saída. O CLI deve deixar os bytes da entrada intactos. Inclua a colisão entre os próprios destinos, para que uma saída não substitua a outra.

### [B5] O CLI substitui o recorte antes de validar o round-trip

`run_replay` escreve diretamente no caminho de `--record` e só então relê, renderiza e compara o recorte. Qualquer erro nessa segunda execução, inclusive divergência de hash, deixa o novo arquivo publicado e pode apagar uma captura anterior válida. [Gravação e verificação](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-cli/src/replay.rs#L370-L386)

Para fechar, valide a partir de um temporário no diretório de destino e publique somente depois do round-trip aprovado. Force uma divergência ou erro no replay de B e comprove que o destino existente mantém os bytes originais e que um destino novo continua ausente.

### [B6] Um quadro abortado deixa handles de recursos registrados

`apply_non_present` insere buffers, imagens e pipelines à medida que processa `Create*`. Se um pacote posterior falha antes do submit, `abort_pre_acquire` só restaura o estado do recorder e libera staging. Reenviar a lista corrigida com os mesmos handles falha por duplicidade. Os casos de recuperação atuais usam recursos previamente criados ou falham antes de inserir um recurso novo. [Inserções](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/headless.rs#L218-L251) · [Abortamento](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/headless.rs#L126-L145) · [Testes atuais](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/crates/viberden-gpu-vk/src/headless.rs#L901-L994)

Para fechar, crie um recurso novo num quadro, provoque um erro num pacote posterior antes do submit e reapresente o quadro corrigido com o mesmo handle. A segunda tentativa deve submeter uma vez e encerrar sem vazamentos nem erros das Validation Layers.

## Verificação

- Conferi 34 blobs de código, testes e documentação contra a árvore Git de `bbfc737`. Os seis achados são de leitura do código. Confirmei em arquivos descartáveis que a escrita por hard link altera o arquivo original, mesmo com caminhos canônicos distintos.
- O estágio 6 exige três quadros, Validation Layers e dois hashes comparados a partir do quadro 2. O cenário gera clear a cada quadro. [Estágio](https://github.com/xDarkWindx/VibeRden/blob/bbfc737/xtask/src/main.rs#L296-L328)
- `cargo xtask check` retornou 127 neste ambiente porque `cargo` está ausente. Esta revisão não reproduziu a execução em Vulkan, mutantes nem os cross-checks reportados no status.
