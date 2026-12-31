//! Lock-free Maxwell 3D pipeline cache and bounded background `PipelineCompilePool`
//! (`unsafe-island`, `docs/architecture.md` §8.3, §8.6.1).
//!
//! Compilation (`viberden-shader` translation + `vkCreateShaderModule` + `vkCreateGraphicsPipelines`)
//! ALWAYS executes outside the cache `Mutex`. Per-key `InFlight` slots deduplicate concurrent
//! prefetch/draw requests and wake draw callers via a per-key `Condvar` (never dropping a draw).

use crate::resident_surfaces::FxHashMap;
use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use ash::vk;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_policy::DepthD24EarlyZMode;
use viberden_shader::{ShaderBytecodeDigest, TranslateConfig, XfbConfig};

use crate::VkBackendError as E;
use crate::context_probe::vk_err;
use crate::maxwell_3d::{
    AsyncPipelineCompileMode, CompilePipelineInputs, Maxwell3dDeviceLimits, Maxwell3dPipelineKey,
    Maxwell3dTopology, Maxwell3dVertexLayout, Maxwell3dVkPipeline, PipelineCompileRequest,
    PipelineLayoutCache, compile_maxwell_pipeline_unlocked, compute_pipeline_key_with_depth_policy,
    compute_pipeline_key_with_depth_policy_and_digests,
};
use crate::maxwell_3d_state::{
    BlendState, DepthState, Maxwell3dSampleCount, MaxwellDepthFormat, RasterizerState, StencilState,
};
use crate::shader_disk_cache::ShaderDiskCache;

type Res<T> = Result<T, E>;

const MAX_WORKER_THREADS: usize = 8;

/// Default hard cap on pending background pipeline prefetch jobs to prevent unbounded memory growth.
pub const MAX_PREFETCH_QUEUE_DEPTH: usize = 1024;

/// Default hard cap on ready compiled Vulkan graphics pipelines retained in [`PipelineCompilePool`].
pub const DEFAULT_MAX_COMPILED_PIPELINES: usize = 16_384;

/// Shader pipelines being built and built since the session opened, for the frontend.
///
/// Relaxed counters: a reader may see `built` advance before `building` drops, which only shifts a
/// status label by one poll.
#[derive(Debug, Default)]
pub struct ShaderBuildCounters {
    building: AtomicU32,
    built: AtomicU64,
    reused: AtomicU64,
}

/// One reading of [`ShaderBuildCounters`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShaderBuildSnapshot {
    /// Pipelines queued or compiling right now.
    pub building: u32,
    /// Pipelines whose build ended, with or without a pipeline.
    pub built: u64,
    /// Pipelines that the driver had in its cache, so nothing was built.
    pub reused: u64,
}

impl ShaderBuildCounters {
    /// Reads both counters.
    #[must_use]
    pub fn snapshot(&self) -> ShaderBuildSnapshot {
        ShaderBuildSnapshot {
            building: self.building.load(Ordering::Relaxed),
            built: self.built.load(Ordering::Relaxed),
            reused: self.reused.load(Ordering::Relaxed),
        }
    }

    /// Counts one build until the returned ticket drops, on every path out of the build.
    pub(crate) fn start(self: &Arc<Self>) -> ShaderBuildTicket {
        self.building.fetch_add(1, Ordering::Relaxed);
        ShaderBuildTicket {
            counters: Arc::clone(self),
            reused: false,
        }
    }
}

/// Keeps one build counted as running.
pub(crate) struct ShaderBuildTicket {
    counters: Arc<ShaderBuildCounters>,
    reused: bool,
}

impl ShaderBuildTicket {
    /// The build is over. `from_cache`: the driver had the pipeline, and built nothing.
    pub(crate) fn finish(mut self, from_cache: bool) {
        self.reused = from_cache;
    }
}

impl Drop for ShaderBuildTicket {
    fn drop(&mut self) {
        let counters = &self.counters;
        counters.building.fetch_sub(1, Ordering::Relaxed);
        let ended = if self.reused {
            &counters.reused
        } else {
            &counters.built
        };
        ended.fetch_add(1, Ordering::Relaxed);
    }
}

/// One reading of per-process `DEVICE_LOCAL` VRAM usage and remaining OS budget.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramUsageSnapshot {
    /// Device-local VRAM currently used by this process, in bytes.
    pub used_bytes: u64,
    /// Remaining device-local VRAM budget available to this process, in bytes.
    pub free_bytes: u64,
    /// Allocations that did not fit in what `vram_limit` leaves of the card.
    pub refusals: u64,
}

/// Who holds the memory of the card, in bytes. What nobody here names is the rest of
/// [`VramUsageSnapshot::used_bytes`]: the driver's own, the swapchain, the readback buffers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct VramHolders {
    /// Textures decoded from guest memory.
    pub textures: u64,
    /// Images that the game draws to, as many bytes as they have in guest memory.
    pub surfaces: u64,
    /// Buffers with guest memory: storage, vertices, indices.
    pub buffers: u64,
    /// Copies of surfaces that draws read while they draw to them.
    pub copies: u64,
    /// Images that nobody uses, kept for the next that has their shape.
    pub spare_images: u64,
    /// Parts of the shared allocations that nobody has.
    pub unused_parts: u64,
}

impl fmt::Display for VramHolders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "textures={} surfaces={} buffers={} copies={} spare_images={} unused_parts={}",
            self.textures >> 20,
            self.surfaces >> 20,
            self.buffers >> 20,
            self.copies >> 20,
            self.spare_images >> 20,
            self.unused_parts >> 20
        )
    }
}

/// Live `DEVICE_LOCAL` VRAM usage published by the Vulkan worker for the frontend overlay.
#[derive(Debug, Default)]
pub struct VramUsageCounters {
    available: AtomicBool,
    used_bytes: AtomicU64,
    free_bytes: AtomicU64,
    refusals: AtomicU64,
    holders: Mutex<VramHolders>,
}

impl VramUsageCounters {
    /// Who held the memory at the latest reading.
    #[must_use]
    pub fn holders(&self) -> VramHolders {
        *self.holders.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn store_holders(&self, holders: VramHolders) {
        *self.holders.lock().unwrap_or_else(PoisonError::into_inner) = holders;
    }

    /// Returns the latest reading, or `None` when the GPU does not expose `VK_EXT_memory_budget`
    /// or no sample has been recorded yet.
    #[must_use]
    pub fn snapshot(&self) -> Option<VramUsageSnapshot> {
        if !self.available.load(Ordering::Acquire) {
            return None;
        }
        Some(VramUsageSnapshot {
            used_bytes: self.used_bytes.load(Ordering::Relaxed),
            free_bytes: self.free_bytes.load(Ordering::Relaxed),
            refusals: self.refusals.load(Ordering::Relaxed),
        })
    }

    /// Publishes a new reading from the Vulkan worker thread.
    pub(crate) fn store(&self, snap: VramUsageSnapshot) {
        self.used_bytes.store(snap.used_bytes, Ordering::Relaxed);
        self.free_bytes.store(snap.free_bytes, Ordering::Relaxed);
        self.refusals.store(snap.refusals, Ordering::Relaxed);
        self.available.store(true, Ordering::Release);
    }
}

const fn is_prefetch_queue_full(depth: usize, cap: usize) -> bool {
    depth >= cap
}

enum InFlightOutcome {
    Pending,
    Ready(Arc<Maxwell3dVkPipeline>),
    Failed(E),
}

struct InFlightSlot {
    state: Mutex<InFlightOutcome>,
    condvar: Condvar,
}

impl InFlightSlot {
    fn new() -> Self {
        Self {
            state: Mutex::new(InFlightOutcome::Pending),
            condvar: Condvar::new(),
        }
    }

    fn complete(&self, outcome: Res<Arc<Maxwell3dVkPipeline>>) {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        *guard = match outcome {
            Ok(pipe) => InFlightOutcome::Ready(pipe),
            Err(err) => InFlightOutcome::Failed(err),
        };
        self.condvar.notify_all();
    }

    fn wait(&self) -> Res<Arc<Maxwell3dVkPipeline>> {
        let mut guard = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            match &*guard {
                InFlightOutcome::Pending => {
                    guard = self
                        .condvar
                        .wait(guard)
                        .unwrap_or_else(PoisonError::into_inner);
                }
                InFlightOutcome::Ready(pipe) => return Ok(Arc::clone(pipe)),
                InFlightOutcome::Failed(err) => return Err(err.clone()),
            }
        }
    }
}

enum CacheEntry {
    InFlight(Arc<InFlightSlot>),
    Ready {
        pipe: Arc<Maxwell3dVkPipeline>,
        last_used_seq: u64,
    },
}

fn came_from_cache(compiled: &Res<Maxwell3dVkPipeline>) -> bool {
    compiled.as_ref().is_ok_and(|pipeline| pipeline.from_cache)
}

struct CompileJob {
    key: Maxwell3dPipelineKey,
    req: PipelineCompileRequest,
    slot: Arc<InFlightSlot>,
    building: ShaderBuildTicket,
}

struct QueueState {
    jobs: VecDeque<CompileJob>,
    shutdown: bool,
}

struct CacheState {
    entries: FxHashMap<Maxwell3dPipelineKey, CacheEntry>,
    next_lru_seq: u64,
    ready_count: usize,
    retired: Vec<Arc<Maxwell3dVkPipeline>>,
}

impl CacheState {
    fn new() -> Self {
        Self {
            entries: FxHashMap::default(),
            next_lru_seq: 0,
            ready_count: 0,
            retired: Vec::new(),
        }
    }

    const fn next_seq(&mut self) -> u64 {
        self.next_lru_seq = self.next_lru_seq.wrapping_add(1);
        self.next_lru_seq
    }

    fn sweep_retired(&mut self) -> Vec<Maxwell3dVkPipeline> {
        let mut to_destroy = Vec::new();
        let mut still_retired = Vec::new();
        for ret in self.retired.drain(..) {
            match Arc::try_unwrap(ret) {
                Ok(owned) => to_destroy.push(owned),
                Err(still_used) => still_retired.push(still_used),
            }
        }
        self.retired = still_retired;
        to_destroy
    }

    fn insert_ready_and_evict(
        &mut self,
        key: &Maxwell3dPipelineKey,
        pipe: Arc<Maxwell3dVkPipeline>,
        max_compiled_pipelines: usize,
    ) -> (Vec<Maxwell3dVkPipeline>, u64) {
        let seq = self.next_seq();
        let prev = self.entries.insert(
            key.clone(),
            CacheEntry::Ready {
                pipe,
                last_used_seq: seq,
            },
        );
        if !matches!(prev, Some(CacheEntry::Ready { .. })) {
            self.ready_count = self.ready_count.saturating_add(1);
        }
        let mut to_destroy = Vec::new();
        let mut evicted = 0u64;
        while self.ready_count > max_compiled_pipelines {
            let oldest_key = self
                .entries
                .iter()
                .filter_map(|(k, entry)| match entry {
                    CacheEntry::Ready { last_used_seq, .. } => Some((k, *last_used_seq)),
                    CacheEntry::InFlight(_) => None,
                })
                .min_by_key(|(_, seq_val)| *seq_val)
                .map(|(k, _)| k.clone());
            let Some(oldest) = oldest_key else {
                break;
            };
            if let Some(CacheEntry::Ready { pipe: old_pipe, .. }) = self.entries.remove(&oldest) {
                self.ready_count = self.ready_count.saturating_sub(1);
                evicted = evicted.saturating_add(1);
                match Arc::try_unwrap(old_pipe) {
                    Ok(owned) => to_destroy.push(owned),
                    Err(still_used) => self.retired.push(still_used),
                }
            }
        }
        to_destroy.extend(self.sweep_retired());
        (to_destroy, evicted)
    }
}

struct PoolShared {
    dev: ash::Device,
    vk_pipeline_cache: vk::PipelineCache,
    device_limits: Maxwell3dDeviceLimits,
    translate_config: TranslateConfig,
    depth_d24_early_z: DepthD24EarlyZMode,
    sample_count: Maxwell3dSampleCount,
    max_queue_depth: usize,
    max_compiled_pipelines: usize,
    cache: Mutex<CacheState>,
    layouts: Mutex<PipelineLayoutCache>,
    queue: Mutex<QueueState>,
    queue_cv: Condvar,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    pipelines_evicted: AtomicU64,
    async_prefetches_completed: AtomicU64,
    async_waits_on_inflight: AtomicU64,
    prefetch_queue_full_drops: AtomicU64,
    shader_builds: Arc<ShaderBuildCounters>,
    kept_shaders: Option<Arc<ShaderDiskCache>>,
}

impl PoolShared {
    fn finish_slot(
        &self,
        key: &Maxwell3dPipelineKey,
        slot: &InFlightSlot,
        result: Res<Maxwell3dVkPipeline>,
        is_prefetch: bool,
    ) -> Res<Arc<Maxwell3dVkPipeline>> {
        match result {
            Ok(pipe) => {
                let pipe = Arc::new(pipe);
                let (to_destroy, evicted) = {
                    let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
                    guard.insert_ready_and_evict(
                        key,
                        Arc::clone(&pipe),
                        self.max_compiled_pipelines,
                    )
                };
                for old in to_destroy {
                    old.destroy(&self.dev);
                }
                self.pipelines_evicted.fetch_add(evicted, Ordering::Relaxed);
                slot.complete(Ok(Arc::clone(&pipe)));
                if is_prefetch {
                    self.async_prefetches_completed
                        .fetch_add(1, Ordering::Relaxed);
                } else {
                    self.cache_misses.fetch_add(1, Ordering::Relaxed);
                }
                Ok(pipe)
            }
            Err(err) => {
                {
                    let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
                    guard.entries.remove(key);
                }
                slot.complete(Err(err.clone()));
                Err(err)
            }
        }
    }

    fn worker_loop(self: Arc<Self>) {
        loop {
            let job = {
                let mut q = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
                loop {
                    if let Some(job) = q.jobs.pop_front() {
                        break Some(job);
                    }
                    if q.shutdown {
                        break None;
                    }
                    q = self
                        .queue_cv
                        .wait(q)
                        .unwrap_or_else(PoisonError::into_inner);
                }
            };
            let Some(job) = job else {
                break;
            };
            // Compile completely outside both the cache and queue locks.
            let compiled = compile_maxwell_pipeline_unlocked(
                &self.dev,
                self.vk_pipeline_cache,
                &self.layouts,
                &CompilePipelineInputs {
                    vs_bytecode: &job.req.vs_bytecode,
                    tcs_bytecode: None,
                    tes_bytecode: None,
                    gs_bytecode: job.req.gs_bytecode.as_deref(),
                    fs_bytecode: &job.req.fs_bytecode,
                    target_formats: &[Some(job.req.target_format)],
                    depth_format: Some(job.req.depth_format),
                    topology: job.req.topology,
                    vertex_layout: &job.req.vertex_layout,
                    depth_state: job.req.depth_state,
                    stencil_state: job.req.stencil_state,
                    blend_states: &[job.req.blend_state],
                    rasterizer_state: job.req.rasterizer_state,
                    device_limits: &self.device_limits,
                    translate_config: &self.translate_config,
                    depth_d24_early_z: self.depth_d24_early_z,
                    sample_count: self.sample_count,
                    isa: job.req.rasterizer_state.shader_isa,
                    xfb: None,
                    kept_shaders: self.kept_shaders.as_deref(),
                },
            );
            job.building.finish(came_from_cache(&compiled));
            let _ = self.finish_slot(&job.key, &job.slot, compiled, true);
        }
    }
}

pub(crate) struct PipelineCompilePool {
    mode: AsyncPipelineCompileMode,
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl PipelineCompilePool {
    #[expect(
        clippy::too_many_arguments,
        reason = "internal pool constructor groups Vulkan device, limits, and bounded caps"
    )]
    pub(crate) fn new(
        dev: ash::Device,
        vk_pipeline_cache: vk::PipelineCache,
        device_limits: Maxwell3dDeviceLimits,
        translate_config: TranslateConfig,
        depth_d24_early_z: DepthD24EarlyZMode,
        sample_count: Maxwell3dSampleCount,
        mode: AsyncPipelineCompileMode,
        requested_workers: usize,
        max_queue_depth: usize,
        max_compiled_pipelines: usize,
        shader_builds: Arc<ShaderBuildCounters>,
        kept_shaders: Option<Arc<ShaderDiskCache>>,
    ) -> Res<Self> {
        if max_compiled_pipelines == 0 {
            return Err(E::RecorderStateViolation("zero_max_compiled_pipelines"));
        }
        let shared = Arc::new(PoolShared {
            dev,
            vk_pipeline_cache,
            device_limits,
            translate_config,
            depth_d24_early_z,
            sample_count,
            max_queue_depth,
            max_compiled_pipelines,
            cache: Mutex::new(CacheState::new()),
            layouts: Mutex::new(PipelineLayoutCache::default()),
            queue: Mutex::new(QueueState {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            pipelines_evicted: AtomicU64::new(0),
            async_prefetches_completed: AtomicU64::new(0),
            async_waits_on_inflight: AtomicU64::new(0),
            prefetch_queue_full_drops: AtomicU64::new(0),
            shader_builds,
            kept_shaders,
        });

        let worker_count = match mode {
            AsyncPipelineCompileMode::Off => 0,
            AsyncPipelineCompileMode::Graphics => requested_workers.clamp(1, MAX_WORKER_THREADS),
        };
        let mut workers = Vec::with_capacity(worker_count);
        for idx in 0..worker_count {
            let worker_shared = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("vk-pipe-compile-{idx}"))
                .spawn(move || {
                    Arc::clone(&worker_shared).worker_loop();
                    let unstarted = {
                        let mut q = worker_shared
                            .queue
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        q.shutdown = true;
                        std::mem::take(&mut q.jobs)
                    };
                    let mut cache = worker_shared
                        .cache
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    for job in unstarted {
                        cache.entries.remove(&job.key);
                        job.slot.complete(Err(vk_err(
                            "pipeline_pool_shutdown",
                            vk::Result::ERROR_DEVICE_LOST,
                        )));
                    }
                    worker_shared.queue_cv.notify_all();
                })
                .map_err(|_| {
                    vk_err(
                        "spawn_pipeline_compile_worker",
                        vk::Result::ERROR_INITIALIZATION_FAILED,
                    )
                });
            match handle {
                Ok(h) => workers.push(h),
                Err(err) => {
                    let mut pool = Self {
                        mode,
                        shared,
                        workers,
                    };
                    pool.shutdown_workers();
                    return Err(err);
                }
            }
        }
        Ok(Self {
            mode,
            shared,
            workers,
        })
    }

    pub(crate) const fn mode(&self) -> AsyncPipelineCompileMode {
        self.mode
    }

    pub(crate) fn cache_hits(&self) -> u64 {
        self.shared.cache_hits.load(Ordering::Relaxed)
    }

    pub(crate) fn cache_misses(&self) -> u64 {
        self.shared.cache_misses.load(Ordering::Relaxed)
    }

    pub(crate) fn pipelines_evicted(&self) -> u64 {
        self.shared.pipelines_evicted.load(Ordering::Relaxed)
    }

    pub(crate) fn async_prefetches_completed(&self) -> u64 {
        self.shared
            .async_prefetches_completed
            .load(Ordering::Relaxed)
    }

    pub(crate) fn async_waits_on_inflight(&self) -> u64 {
        self.shared.async_waits_on_inflight.load(Ordering::Relaxed)
    }

    pub(crate) fn prefetch_queue_full_drops(&self) -> u64 {
        self.shared
            .prefetch_queue_full_drops
            .load(Ordering::Relaxed)
    }

    pub(crate) fn ready_pipeline_count(&self) -> usize {
        self.shared
            .cache
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .ready_count
    }

    /// Enqueues a non-blocking background compile when `AsyncPipelineCompileMode::Graphics` is active.
    pub(crate) fn prefetch(&self, req: PipelineCompileRequest) -> Res<()> {
        let key = compute_pipeline_key_with_depth_policy(
            &req.vs_bytecode,
            None,
            None,
            req.gs_bytecode.as_deref(),
            &req.fs_bytecode,
            &[Some(req.target_format)],
            req.depth_format,
            req.topology,
            &req.vertex_layout,
            req.depth_state,
            req.stencil_state,
            &[req.blend_state],
            &req.rasterizer_state,
            &self.shared.device_limits,
            &self.shared.translate_config,
            self.shared.depth_d24_early_z,
            self.shared.sample_count,
        )?;
        if self.mode == AsyncPipelineCompileMode::Off {
            return Ok(());
        }
        let slot = {
            let mut guard = self
                .shared
                .cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if guard.entries.contains_key(&key) {
                return Ok(());
            }
            let slot = Arc::new(InFlightSlot::new());
            guard
                .entries
                .insert(key.clone(), CacheEntry::InFlight(Arc::clone(&slot)));
            slot
        };
        {
            let mut q = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if q.shutdown {
                drop(q);
                let mut guard = self
                    .shared
                    .cache
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.entries.remove(&key);
                slot.complete(Err(vk_err(
                    "pipeline_pool_shutdown",
                    vk::Result::ERROR_DEVICE_LOST,
                )));
                return Err(vk_err(
                    "pipeline_pool_shutdown",
                    vk::Result::ERROR_DEVICE_LOST,
                ));
            }
            if is_prefetch_queue_full(q.jobs.len(), self.shared.max_queue_depth) {
                drop(q);
                let mut guard = self
                    .shared
                    .cache
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                guard.entries.remove(&key);
                slot.complete(Err(E::RecorderStateViolation("prefetch_queue_full")));
                self.shared
                    .prefetch_queue_full_drops
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            q.jobs.push_back(CompileJob {
                key,
                req,
                slot,
                building: self.shared.shader_builds.start(),
            });
        }
        self.shared.queue_cv.notify_one();
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "pipeline lookup takes all optional stages, precomputed bytecode digests, graphics state, and optional XFB"
    )]
    pub(crate) fn get_or_compile_with_digests(
        &self,
        vs_bytecode: &[u8],
        vs_digest: Option<ShaderBytecodeDigest>,
        ctrl_bytecode: Option<&[u8]>,
        ctrl_digest: Option<ShaderBytecodeDigest>,
        eval_bytecode: Option<&[u8]>,
        eval_digest: Option<ShaderBytecodeDigest>,
        gs_bytecode: Option<&[u8]>,
        gs_digest: Option<ShaderBytecodeDigest>,
        fs_bytecode: &[u8],
        fs_digest: Option<ShaderBytecodeDigest>,
        target_formats: &[Option<MaxwellRtFormat>],
        depth_format: Option<MaxwellDepthFormat>,
        topology: Maxwell3dTopology,
        vertex_layout: &Maxwell3dVertexLayout,
        depth_state: DepthState,
        stencil_state: StencilState,
        blend_states: &[BlendState],
        rasterizer_state: &RasterizerState,
        xfb: Option<&Arc<XfbConfig>>,
    ) -> Res<Arc<Maxwell3dVkPipeline>> {
        enum Lookup {
            Ready(Arc<Maxwell3dVkPipeline>),
            Wait(Arc<InFlightSlot>),
            Compile(Arc<InFlightSlot>),
        }
        let key = compute_pipeline_key_with_depth_policy_and_digests(
            vs_bytecode,
            vs_digest,
            ctrl_bytecode,
            ctrl_digest,
            eval_bytecode,
            eval_digest,
            gs_bytecode,
            gs_digest,
            fs_bytecode,
            fs_digest,
            target_formats,
            depth_format,
            topology,
            vertex_layout,
            depth_state,
            stencil_state,
            blend_states,
            rasterizer_state,
            &self.shared.device_limits,
            &self.shared.translate_config,
            self.shared.depth_d24_early_z,
            self.shared.sample_count,
            xfb,
        )?;
        let (action, retired_to_destroy) = {
            let mut guard = self
                .shared
                .cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let next_seq = guard.next_seq();
            let lookup = match guard.entries.get_mut(&key) {
                Some(CacheEntry::Ready {
                    pipe,
                    last_used_seq,
                }) => {
                    *last_used_seq = next_seq;
                    Lookup::Ready(Arc::clone(pipe))
                }
                Some(CacheEntry::InFlight(slot)) => Lookup::Wait(Arc::clone(slot)),
                None => {
                    let slot = Arc::new(InFlightSlot::new());
                    guard
                        .entries
                        .insert(key.clone(), CacheEntry::InFlight(Arc::clone(&slot)));
                    Lookup::Compile(slot)
                }
            };
            let retired = guard.sweep_retired();
            (lookup, retired)
        };
        for old in retired_to_destroy {
            old.destroy(&self.shared.dev);
        }

        match action {
            Lookup::Ready(pipe) => {
                self.shared.cache_hits.fetch_add(1, Ordering::Relaxed);
                Ok(pipe)
            }
            Lookup::Wait(slot) => {
                self.shared
                    .async_waits_on_inflight
                    .fetch_add(1, Ordering::Relaxed);
                slot.wait()
            }
            Lookup::Compile(slot) => {
                let building = self.shared.shader_builds.start();
                let compiled = compile_maxwell_pipeline_unlocked(
                    &self.shared.dev,
                    self.shared.vk_pipeline_cache,
                    &self.shared.layouts,
                    &CompilePipelineInputs {
                        vs_bytecode,
                        tcs_bytecode: ctrl_bytecode,
                        tes_bytecode: eval_bytecode,
                        gs_bytecode,
                        fs_bytecode,
                        target_formats,
                        depth_format,
                        topology,
                        vertex_layout,
                        depth_state,
                        stencil_state,
                        blend_states,
                        rasterizer_state: *rasterizer_state,
                        device_limits: &self.shared.device_limits,
                        translate_config: &self.shared.translate_config,
                        depth_d24_early_z: self.shared.depth_d24_early_z,
                        sample_count: self.shared.sample_count,
                        isa: rasterizer_state.shader_isa,
                        xfb,
                        kept_shaders: self.shared.kept_shaders.as_deref(),
                    },
                );
                building.finish(came_from_cache(&compiled));
                self.shared.finish_slot(&key, &slot, compiled, false)
            }
        }
    }

    /// Signals shutdown, drains unstarted jobs, and joins ALL worker threads before any Vulkan
    /// handle teardown (`VkPipeline`, `VkPipelineCache`, `VkDevice`).
    pub(crate) fn shutdown_workers(&mut self) {
        let unstarted = {
            let mut q = self
                .shared
                .queue
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            q.shutdown = true;
            std::mem::take(&mut q.jobs)
        };
        if !unstarted.is_empty() {
            let mut cache = self
                .shared
                .cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for job in unstarted {
                cache.entries.remove(&job.key);
                job.slot.complete(Err(vk_err(
                    "pipeline_pool_shutdown",
                    vk::Result::ERROR_DEVICE_LOST,
                )));
            }
        }
        self.shared.queue_cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }

    /// Drains and destroys all compiled pipelines after workers are joined and device is idle.
    pub(crate) fn destroy_cached_pipelines(&self, dev: &ash::Device) {
        let ready: Vec<Arc<Maxwell3dVkPipeline>> = {
            let mut guard = self
                .shared
                .cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            guard.ready_count = 0;
            let mut pipes: Vec<Arc<Maxwell3dVkPipeline>> = guard
                .entries
                .drain()
                .filter_map(|(_, entry)| match entry {
                    CacheEntry::Ready { pipe, .. } => Some(pipe),
                    CacheEntry::InFlight(_) => None,
                })
                .collect();
            pipes.append(&mut guard.retired);
            pipes
        };
        for pipe in ready {
            pipe.destroy(dev);
        }
        self.shared
            .layouts
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .destroy(dev);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use ash::vk;

    use super::{
        CacheState, DEFAULT_MAX_COMPILED_PIPELINES, MAX_PREFETCH_QUEUE_DEPTH, Maxwell3dVkPipeline,
        ShaderBuildCounters, ShaderBuildSnapshot, is_prefetch_queue_full,
    };

    #[test]
    fn a_pipeline_from_the_cache_of_the_driver_is_not_one_that_was_built() {
        let counters = Arc::<ShaderBuildCounters>::default();
        let building = counters.start();
        let reusing = counters.start();
        let failing = counters.start();
        assert_eq!(counters.snapshot().building, 3);
        building.finish(false);
        reusing.finish(true);
        drop(failing);
        let ended = ShaderBuildSnapshot {
            building: 0,
            built: 2,
            reused: 1,
        };
        assert_eq!(counters.snapshot(), ended);
    }

    #[test]
    fn prefetch_queue_full_boundary_checks() {
        assert_eq!(MAX_PREFETCH_QUEUE_DEPTH, 1024);
        assert_eq!(DEFAULT_MAX_COMPILED_PIPELINES, 16_384);
        assert!(!is_prefetch_queue_full(0, 1));
        assert!(is_prefetch_queue_full(1, 1));
        assert!(is_prefetch_queue_full(2, 1));
        assert!(is_prefetch_queue_full(0, 0));
    }

    #[test]
    fn cache_state_seq_is_monotonic_and_sweep_retired_reaps_unreferenced() {
        let mut st = CacheState::new();
        assert_eq!(st.next_seq(), 1);
        assert_eq!(st.next_seq(), 2);
        assert_eq!(st.next_seq(), 3);

        let dummy = Arc::new(Maxwell3dVkPipeline {
            pipeline: vk::Pipeline::null(),
            is_mesh: false,
            pipeline_layout: vk::PipelineLayout::null(),
            descriptor_set_layout: vk::DescriptorSetLayout::null(),
            heap_set_layout: vk::DescriptorSetLayout::null(),
            cbuf_bindings: Vec::new(),
            use_dynamic_ubos: false,
            ssbo_bindings: Vec::new(),
            tex2d_bindings: Vec::new(),
            storage_image_bindings: Vec::new(),
            reads_instance_id: false,
            from_cache: false,
        });
        let held = Arc::clone(&dummy);
        st.retired.push(dummy);
        // While external Arc is held, sweep keeps it in retired.
        assert!(st.sweep_retired().is_empty());
        assert_eq!(st.retired.len(), 1);
        // Once external Arc drops, sweep reaps it for destruction.
        drop(held);
        assert_eq!(st.sweep_retired().len(), 1);
        assert!(st.retired.is_empty());
    }
}
