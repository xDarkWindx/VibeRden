# Bindless texture heap (FE title screen)

Throwaway task file (`git rm` when done). Branch `work/fe-nx2-bringup`.

## Why

FE `fs_846d8b433d35323d` (title-screen composite) samples textures whose handles are not traceable to
one cbuf word: `c[9][(R33 << 3) + 0x340]` (dynamic cbuf offset, @0xc7d0/0xc7e0) and
`R100 = LDG [...]` (handle loaded from global memory, TXQ @0x8ac0). On hardware the handle is just
`tic_index | tsc_index << 20` into the bound TIC/TSC pools. Reference: Vibeden
`backend/spirv/emit_spirv_image.cpp:466-495` (`BindlessHeapImage/Texture`),
`spirv_emit_context.cpp:1903` (`DefineBindlessTextureHeap`), `shader_info.h:455-458`,
`texture_cache.h:6058` (`SyncBindlessTextureHeap`).

## Contract

- **Shader (pure):** texture instructions get `heap_handle: Option<ValueId>`. A handle that cannot be
  traced to a cbuf word becomes a heap access when `DeviceCaps::supports_bindless_texture_heap`;
  otherwise the old fail-closed error stays. `ResourceInfo::bindless_heap_targets` (bitmask of
  `TexTarget`s used through the heap). SPIR-V: `DescriptorSet 1`, binding 0 = `SAMPLER[4096]`,
  bindings 1..=7 = `SAMPLED_IMAGE[32768]` per target (1D, 2D, 3D, Cube, 1DArray, 2DArray,
  CubeArray), float sampled type, depth "unknown". `tic = min(handle & 0xFFFFF, 32767)`,
  `tsc = linked_tsc ? tic : (handle >> 20) & 4095`; every index/pointer/load/`OpSampledImage`
  decorated `NonUniform`. MS and buffer targets through the heap: fail closed.
- **gpu-vk (one owner: the 3D recorder):** one persistent heap set, layout flags
  `UPDATE_AFTER_BIND_POOL` + bindings `PARTIALLY_BOUND | UPDATE_AFTER_BIND`. Every slot is written
  once with a typed 1x1 zero view (null = reads 0, as a TIC of another kind does) and a default
  sampler. Pipelines that use the heap add set 1 to their layout; others are unchanged.
- **Population:** a slot holds the view of TIC `i` in the binding of its view type (other bindings
  keep null). Integer formats stay null (float sampled type; counted).

## Performance (user requirement)

- Pipelines without heap access pay nothing.
- Per heap draw, the sync is skipped entirely when the TIC/TSC pool words and the global write
  epoch are unchanged since the last sync (fast path: one compare).
- Otherwise only slots whose raw TIC/TSC words or content changed are re-decoded (existing
  `TextureDecodeCache` + resident `content_id` upload, so unchanged pixels never re-upload) and only
  changed descriptors are written.
- Heap updates happen only between submissions (all 3D submits wait); an update ends a fused batch.
- Resident texture eviction must null any heap slot that references the evicted view.

## Steps

1. Shader: IR field + frontend fallback + SPIR-V + spirv-val tests (FE words).
2. gpu-vk: device feature (`descriptorBindingSampledImageUpdateAfterBind`,
   `shaderSampledImageArrayNonUniformIndexing`, `descriptorBindingPartiallyBound`) + limits check;
   `DeviceCaps::supports_bindless_texture_heap` only when all hold.
3. gpu-vk: heap object (layout, pool, set, null views), pipeline layout with set 1.
4. Sink: heap sync (pool snapshot + per-slot decode) and recorder writes; eviction hook.
5. Probe FE title screen; compare against Vibeden screenshot (title at ~25 s).

## State (handoff)

- Done: steps 1 (shader, commits `5b7e941`, `f2f22d9`). FE `fs_846d8b433d35323d` translates and passes
  spirv-val with the heap on. gpu-vk still sets `supports_bindless_texture_heap: false`
  (`maxwell_3d/limits.rs` `to_shader_device_caps`).
- gpu-vk findings for steps 2-4:
  - Draws are batched in one command buffer (`acquire_batched_command_buffer`, `flush_pending_batch`
    submits and waits). Rule: if a heap slot changes and the pending batch bound the heap, flush first.
  - Per-draw textures: sink `fetch_maxwell_textures_2d_inner_diag` (TIC/TSC read, null checks,
    `try_resolve_resident_tex_binding` for RT-as-texture, `TextureDecodeCache::get_or_decode_with_fast_path`)
    → recorder `upload_texture_with_content_id` → `bound_textures[(stage, slot)]`. Eviction of
    textures/samplers spares anything in `bound_textures`; heap slots must be protected the same way.
  - Refactor the per-TIC part of that resolver into a function reused by the heap sync (slot = TIC index).
  - Fast path: skip the sync when pools, `gmmu_mapping_generation` and `global_write_epoch` are unchanged.
    RT-as-texture slots also need re-resolving when a resident surface is recreated.
