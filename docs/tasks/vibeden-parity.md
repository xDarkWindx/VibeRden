# Referência Vibeden — Fire Emblem: Fortune's Weave (`04007EF01F8AE000`)

Documento vivo de referência gráfica e de desempenho da branch `perf/vibeden-parity` (`git rm` ao encerrar a campanha, conforme `AGENTS.md §2`). Artefatos brutos (logs, CSV, `.etl`, pilhas HTML e PNGs 1080p) ficam **fora do git** em `E:\Temp\perf-parity\vibeden-ref\`.

## 1. Ambiente e configuração capturada

- **Host:** Windows 11 26H2 (`26300.10251`), AMD Ryzen 7 5800X3D (8C/16T), 48 GiB RAM, AMD Radeon RX 9070 XT (16 GiB VRAM, driver `26.11.2` / `2.0.416`, Vulkan `1.4.359`).
- **Build Vibeden de referência:** `vibeden.exe` `dev-bbee42460b-dev` (Release MSVC 1952, DebugInfo Embedded / `vibeden.pdb`, PGO OFF).
- **ROM e save:** `FW-update-131072.nup` (`04007EF01F8AE000`), mesmo save na Praça (`Location Dagsion`, `3/6 Tue 7:21`), mod `60 FPS` ativo (IPS em `main`).
- **Configuração efetiva do Vibeden:** `gpu_accuracy=Low`, `resolution_setup=Res1X`, `use_vsync=Immediate`, `use_asynchronous_shaders=true`, `async_presentation=true`, `accelerate_astc=Gpu`, `astc_recompression=Uncompressed`, `force_max_clock=true`, `scaling_filter=ScaleForce`, `anti_aliasing=Smaa`, `max_anisotropy=X16`, `memory_layout_mode=Memory_12Gb`, cache de shaders aquecido (`780` registros na Captura 1, `929` na Captura 2).
- **Políticas L4 efetivas relevantes (`[Policy] effective`, todas `default`):** `render_thread=on`, `gpu_thread_placement=pin` (`front=0xc`, `back=0x30`, `render=0xc0`, `guest=0xff03`), `native_read_back=trap-early`, `native_acquire_fences=idle`, `acquire_equal=latched`, `acquire_answer=noted`, `gpu_written_lists=indirect`, `held_write_answer=mirror`, `cpu_write_buffer_notice=self`, `cpu_write_texture_notice=map`, `guest_read_protection=owner`, `uniform_keep_reuse=pool`, `posted_blit=on`, `posted_buffer_ops=on`, `posted_fence=on`, `handle_table_read=staged`, `read_landing=batch`, `vk_pipeline_cache=auto` (driver AMD), `inline_upload_defer=caches`.

---

## 2. Captura 1 — Logs no nível `medio` + Screenshots 1080p

- **Comando:** `vibeden.ps1 run -Profile medio -Game FW-update-131072.nup -DebugServer` (`EDEN_BACK_THREAD_STATS=2`), rota automatizada Título → Continue → Praça + 40 s parado.
- **Saídas locais:** `E:\Temp\perf-parity\vibeden-ref\capture1-medio\` (`20261220-092907_Main_medio_bbee424.txt`, `.info`, `.frametimes1.csv`, `title.png`, `plaza.png`, `plaza_end.png`).

### Métricas medidas (`perf_report.py`)

| Cena / Janela | Quadros | FPS médio | Frame médio | Mediana | p95 | `>40 ms/min` | `1% low` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Título** (janela `#3`, `15..19 s`) | 237 | **59,0 FPS** | 16,9 ms | 16,6 ms | — | — | 22,6 FPS |
| **Praça trecho automático** (`27,6..115,6 s`, inclui compilação de 95 PSOs) | 4.711 | **53,5 FPS** | 18,7 ms | — | — | 31/min (46) | 11,3 FPS |
| **Praça estacionária** (`64..116 s`, 13 relatórios, pós-compilação) | 3.084 | **59,33 FPS** | **16,9 ms** | **16,4 ms** | **20,6 ms** | **0/min (0)** | **44,8 FPS** |

### Orçamento de threads e contadores na Praça estacionária (`64..116 s` / Relatório `#24`)

- **Draws por quadro:** **3.737** (`2` lent em `GPUBack`, **3.736** postados para `GPURender` — **99,95%** descarregados da Back thread).
- **Coalescência de instâncias (`Draw ends D4`):** `660.882` instâncias/s absorvidas no front (`33.579` deferred draws/s = **20,68 instâncias/draw**).
- **Back busy por draw (lent + posted, inclui compute/macros/esperas):** **4,07 µs/draw** (sd `0,6%`).
- **Compute:** `12.102` dispatches/s (~`204/quadro`), consumindo apenas **`7,4%`** da `GPUBack` (~`1,25 ms/quadro`).
- **VRAM:** `9.351 MiB` estáveis de `15.419 MiB` (`texture cache = 9.350 MiB`, `3` imagens criadas/deletadas por segundo).
- **Threads (mais ocupada de cada grupo, `%` da janela e trabalho por quadro):**
  - `Game CPU`: `69,9%` (**11,8 ms/f**)
  - `GPU Front`: `63,9%` + `0,0%` spin (**10,8 ms/f**) — `0` split drains/s (`0 µs/s`); `114.304` publishes/s (`169,6` words/publish)
  - `GPU Back`: `87,8%` + `4,7%` spin (**14,8 ms/f**) — **gargalo final da cena**
  - `GPU Render`: `52,9%` + `30,2%` spin (**8,9 ms/f** de trabalho real)
  - `Vulkan Worker`: `48,0%` (**8,1 ms/f**)
  - `GPU Fence`: `0,7%` (**0,1 ms/f**)
- **Spans de draw (% do tempo de parede no Relatório `#24`):**
  - Em **`E` (`GPUBack`)**: `stage buffers 15,0%`, `buffers 9,9%`, `compute 7,4%`, `post entry 6,7%`, `capture handles 3,2%`, `lock wait 2,1%`, `storage bind 1,6%`, `clear 0,9%`, `composite 0,6%`, `setup 0,6%`, `post configure 0,5%`, `bind stage 0,3%`, `inline upload 0,2%`.
  - Em **`R` (`GPURender`)**: `push images 14,1%`, `post configure 9,2%`, `tail 6,8%`, `resolve 6,4%`, `handles 5,4%`, `desc record 2,5%`, `setup 2,2%`, `post entry 1,9%`, `query prepare 0,7%`, `lock wait 0,4%`, `desc compare 0,3%`.
- **Taxas de acerto dos caminhos rápidos (Relatório `#24`):**
  - `NativeMacroHle`: **94,5%** hits (`236,2M` hits vs `13,85M` unmatched).
  - `CbEqualSkip`: **56,5%** das escritas de CB puladas como idênticas (`237,4 MiB` economizados).
  - `UniformKeep` pool: `38,44M` same-tick hits + `731k` cross-tick hits; `NativeRootTables`: `1,50M` hits vs `214` misses (**99,99%**).
  - `GeometryBindMemo`: **85,8%** bindings mantidos (`376,6k/s` vs `62,5k/s`); **99,74%** buffer syncs pulados (`588,2k/s` vs `1,56k/s`); **99,57%** storage syncs pulados (`170,1k/s` vs `730/s`).
  - `QMD inline`: **91,2%** (`22,55k/s` vs `2,19k/s`).
  - `OnCPUWrite` cache locks: `2,64M/s` slow writes filtrados por `StoreMemo` + `self`/`map` para apenas **`9.484/s`** locks em `123` páginas distintas (`5,98 ms/s` = **0,1 ms/f**).

---

## 3. Captura 2 — WPR separada (perfil `play`, sem overhead de stats)

- **Execução:** `vibeden.ps1 run -Profile play -Game FW-update-131072.nup -DebugServer` (sem `EDEN_BACK_THREAD_STATS`), 15 s de estabilização na Praça (`59,04 FPS` pré-WPR) → `\WPR-Start` (`wpr -start CPU -filemode`) → 20 s parado → `\WPR-Stop`.
- **Saídas locais:** `E:\Temp\perf-parity\vibeden-ref\capture2-wpr\` (`vibeden_fe_plaza.etl` de `817 MiB`, `25,75 s`, `1.361` quadros / `~53,13 FPS` sob rastreio de kernel, `etl_ledger_per_{sec,frame}.txt`, `xperf_profile_by_thread.txt`, `stack_*.html`, `wpr_threads_summary.txt`, `plaza_post_wpr.png`).

### `etl_ledger.py` — CPU e cadeia de espera por quadro (`1.368` quadros em `25,75 s`)

| Thread | CPU % | CPU/quadro | Espera/quadro | Esperas/q | Principal despertador (`ms/q`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `GPUBack` (`3628`) | **86,3%** | **16,25 ms** | 2,57 ms | 3,3 | `GPU` (`2,50 ms`, quase toda enquanto `GPU` espera `CPUCore_3`: `2,37 ms`); `GPURender` só `0,01 ms` |
| `GPURender` (`29748`) | **76,2%** | **14,34 ms** | 4,48 ms | 2,4 | `GPUBack` (`4,48 ms`, 100% alimentado pelo ring de `GPUBack`) |
| `CPUCore_0` (`29800`) | **72,9%** | **13,73 ms** | 5,05 ms | 67,2 | Kernel/guest scheduler |
| `GPU` Front (`10312`) | **64,1%** | **12,06 ms** | 6,75 ms | 3,5 | `CPUCore_3` (`2,86 ms`), `GPUBack` (`2,79 ms`), `VSyncThread` (`0,61 ms`), `CPUCore_0` (`0,46 ms`) |
| `VulkanWorker` (`9280`) | **50,7%** | **9,55 ms** | 9,25 ms | 96,0 | Fila de comandos Vulkan / driver AMD |
| `CPUCore_1..4` | 32–35% | 6,1–6,6 ms | — | — | `CPUCore_5`: `12,6%` (`2,37 ms`); `HostTiming`: `26,2%` (`4,94 ms`) |
| `VulkanPresent` / `GPUFence` | 1,4% / 1,1% | 0,27 / 0,20 ms | ~18,6 ms | 1,6 / 7,1 | Desacoplados fora do caminho crítico |

### Perfil amostrado simbolizado (`xperf -symbols`, `vibeden.pdb`)

- **Por módulo no processo `vibeden.exe`:** `vibeden.exe` **46,1%**, JIT guest (`Unknown` em `CPUCore_*`) **26,8%**, `ntoskrnl.exe` **11,3%**, `amdvlk64.dll` **7,8%**, `vcruntime140.dll` (`memcpy`) **3,7%**, `ntdll.dll` **1,7%**, `amdkmdag.sys` **1,0%**.
- **Top funções por thread (`xperf -a stack -event Profile`):**
  - **`GPUBack` (`86,3%`):** `BackLoopImpl` (`99,8%` inc / `7,2%` self) → `Maxwell3D::CallMethod` (`69,9%`) → `DrawManager::ProcessDraw` (`52,9%`) → `RasterizerVulkan::TryPostDraw` (`51,7%` inc / `3,5%` self) → `GraphicsPipeline::ConfigureEHalf` (`16,9%`) → `BufferCache::BindHostStageBuffers` (`15,6%`) / `BindHostGraphicsUniformBuffers` (`10,7%`, self `BindGraphicsUniformBuffer 2,3%`, `RenderView::Pack 1,9%`, `BindHostGraphicsUniformBuffer 1,9%`, `ApplyQuietMacroWrites 1,6%`, `ViewFeed::FillStages 1,6%`).
  - **`GPU` Front (`64,1%`):** `DmaPusher::ProcessCommandsImpl` (`83,8%` inc / `7,7%` self) → `Maxwell3D::FrontRunMacro` (`46,8%` inc / `6,2%` self), `FrontCallMultiMethod` (`39,6%`), `FrontWrite` (`34,3%` inc / `16,8%` self), `DmaPusher::CallMethod` (`31,3%` inc / `6,5%` self), `FrontRunOnBack` (`4,6%` self), `GpuSplit::BatchWrite/Reserve/Commit` (`11,2%` self somados).
  - **`GPURender` (`76,2%`):** `RasterizerVulkan::PlayDraw` (`76,0%` inc / `1,9%` self) → `GraphicsPipeline::ConfigureSplitImpl` (`54,6%` em duas instâncias) → `PushImageDescriptors` (`20,1%`); spin/wait `WaitForPacket` + `MonitorWaitU64Change` (`18,0%` self); `vcruntime140.dll` memcpy (`15,1%` self); `TextureCache::PrepareImage` (`2,7%` self), `DescriptorTable::ReadIfChanged` (`1,9%` self), `UpdateVertexInput` (`1,6%` self), `VertexBuffersExt` (`1,5%` self).
  - **`VulkanWorker` (`50,7%`):** `Scheduler::WorkerThread` (`97,4%`) → `GraphicsPipeline::ConfigureDraw` lambda (`40,8%` inc), `DrawDirect` lambda (`15,4%` inc), driver `amdvlk64.dll` (~`30%+` inc / top 6 funções self exclusivas = `25,8%`).
  - **`CPUCore_0` (`72,9%`):** código JIT guest `71,5%` self (`82,9%` inc), `Kernel::Svc::Call` `8,1%` inc, `Memory::Impl::Write` `6,7%` inc (`HandleRasterizerWriteFast` `0,9%` self, `GPUDirtyMemoryManager::CollectOne` `0,6%` self).

---

## 4. Comparação direta: VibeRden (`b6de58f`) vs. Vibeden (`bbee42460b`) na Praça

| Dimensão | VibeRden (`b6de58f`, `--perf-preset fast`) | Vibeden (`bbee42460b`, `Low` + `render_thread=on`) | Gap / Causa raiz |
| --- | --- | --- | --- |
| **FPS estacionário na Praça** | **11,1 FPS** (tail **11,6 FPS**, ~88 ms/f) | **59,33 FPS** (`16,9 ms/f`, `1% low 44,8 FPS`) | **5,3x** (~71 ms/f) |
| **FPS no Título** | **43,2 FPS** (tail **46,9 FPS**) | **59,0–60,0 FPS** | **1,3–1,4x** |
| **Arquitetura de threads GPU** | 2 threads: `Puller` (`~62 ms/f`, faz Front+Back+Compute) → `VulkanWorker` (`~18,5 ms/f` CPU + `9,6 ms/f` wait) | 4 estágios paralelos pinados: `Front` (`10,8 ms`) ∥ `Back` (`14,8 ms`) ∥ `Render` (`8,9 ms`) ∥ `Worker` (`8,1 ms`) | No VibeRden, Front + Back + Compute serializam numa única thread (`62 ms/f` vs `max(10,8, 14,8) = 14,8 ms/f`) |
| **Custo de Front (`3f` / pushbuffer + MME)** | ~`16,5 ms/f` (dentro do Puller) | `10,8 ms/f` em thread própria (`NativeMacroHle` 94,5%, `CbEqualSkip` 56,5%, coalescência de instâncias) | Falta expandir `NativeMacroHle`, `CbEqualSkip` e coalescência de instâncias (`20,7x`) |
| **Custo de Back 3D (`3o` draw prep)** | ~`36,0 ms/f` (dentro do Puller) | `14,8 ms/f` em `GPUBack` (`4,07 µs/draw`, `UniformKeep` 99,99% root hit, `GeometryBindMemo` 99,7% sync skip) | Falta dirty-bit / bind memo em `tex`/`cb`/`gm`/`rt`/`sh`, VA bbox lock-free em `DirtySsboIndex` e pool de UBOs |
| **Custo de Compute (`cp`)** | ~`8,5 ms/f` (`cb` sem cache + `wb` com `VirtualProtect`) | ~`1,25 ms/f` (`7,4%` de `GPUBack`, `QMD inline` 91,2%) | Cache de CB em compute + coalescer `VirtualProtect` em `cp wb` (M12d-4) |
| **Lado Vulkan (`Render + Worker`)** | ~`18,5 ms/f` CPU numa thread | `8,9 ms` (`GPURender`) + `8,1 ms` (`VulkanWorker`) = `17,0 ms` somados em 2 threads | Custo total quase empatado! Split + `EDS`/`dynamic_rendering`/`descriptor_buffer` destrava >50 FPS quando o Puller cair |

---

## 5. Referência gráfica — Divergências visuais reais (Praça, `Tue 7:21–7:23`)

Comparação visual direta entre `capture1-medio/plaza.png` (Vibeden, `Tue 7:21`) e `m12d3b_plaza/plaza_f1420.png` (VibeRden `b6de58f`, `Tue 7:23`) no mesmo ângulo de câmera e mesmo ponto do save:

1. **Iluminação global / exposição / céu muito escuros no VibeRden (RESOLVIDO):**
   - *Sintoma original:* queda exata de `22,25x` (`+4,49 EV`, `EV100 = 18,89` vs `14,40` no Vibeden) no target de auto-exposição `3x1 R16_FLOAT` (`VR eid 38851` vs `VB eid 12636`).
   - *Causas raiz (todas no frontend Ampere do `viberden-shader`):*
     1. Falta de particionamento Wave64 (`subgroup_size > 32`, RX 9070 XT) em `S2R SR_LANEID`, `REDUX`, `R2UR`, `MATCH`, `SHFL` (+ `clamp`/`seg_mask`/`in_range`), `ISBERD`, `MOVM` e `LDSM` (`lower_io.rs`, `lower_mem.rs`), fazendo o histograma `cs_38572` perder metade das warps (`12800` vs `25600`) e corrompendo reduções de warp.
     2. `ISETP.EX` / `UISETP.EX` (`lower_int.rs`) ignorava o bit `.EX` (bit 72) e o predicado da palavra baixa (bits 68..71), quebrando todas as comparações inteiras de 64 bits dos percentis no redutor `cs_38851`.
     3. `IMAD.HI` (`0x027`) somava apenas `c_lo` em vez do operando 64-bit `c_lo:c_hi` com carry da palavra baixa + carry-out, e `IMAD.WIDE` (`0x025`/`0x0A5`) descartava o predicado de carry-out (`bits(81, 3)`), corrompendo a divisão inteira 64-bit por Newton-Raphson do redutor `cs_38851`.
2. **Árvores e faixas ausentes na Praça no VibeRden (RESOLVIDO):**
   - *Sintoma original:* todas as 6 árvores do primeiro plano e faixas entre colunas sumiam (174 draws do G-Buffer com `firstInstance > 0`, ex. `VR eid 33943` vs `VB eid 10873`, deslocadas de `w=14.9..45.5` para `w=153..161`).
   - *Causa raiz:* `SysVal::InstanceIndex` (`ALD 0x2F8`) emitia `BuiltIn InstanceIndex` puro em vez de `BuiltIn InstanceIndex - BuiltIn BaseInstance` (`emit_io.rs`, `emit.rs`, `ops.rs`, `types.rs`), somando `firstInstance` em dobro com o `base_instance` de `CB0`; habilitado `VkPhysicalDeviceVulkan11Features::shader_draw_parameters` em `context.rs`.
3. **Validação pós-correção (paridade visual 100% em `exact` e `fast`):**
   - `vfix3_exact_plaza` (`exact`, `dynarmic`, `plaza_f1421.png` + `title.png`) e `vfix3_fast_plaza` (`fast`, `dynarmic-fast`, `plaza_f1422.png` + `title.png`, `2560x1440`): exposição diurna, céu azul, sombras, 6 árvores de primeiro plano, banners e título idênticos ao oráculo Vibeden; `svc_breaks=0`, `gpu_device_errors=0`, `ssbo_alias_rejects=0`, `verify_mismatches=0`.
   - Regressão Switch 1 (Maxwell): Broforce 200f (`exact`, `dynarmic`) `EXIT=0`, `svc_breaks=0`, `gpu_device_errors=0`, `verify_mismatches=0`.
