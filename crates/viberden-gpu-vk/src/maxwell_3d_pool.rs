//! Lock-free Maxwell 3D pipeline cache and bounded background `PipelineCompilePool`
//! (`unsafe-island`, `docs/architecture.md` §8.3, §8.6.1).
//!
//! Compilation (`viberden-shader` translation + `vkCreateShaderModule` + `vkCreateGraphicsPipelines`)
//! ALWAYS executes outside the cache `Mutex`. Per-key `InFlight` slots deduplicate concurrent
//! prefetch/draw requests and wake draw callers via a per-key `Condvar` (never dropping a draw).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use ash::vk;
use viberden_hw_spec::maxwell::MaxwellRtFormat;
use viberden_shader::TranslateConfig;

use crate::VkBackendError as E;
use crate::context_probe::vk_err;
use crate::maxwell_3d::{
    AsyncPipelineCompileMode, CompilePipelineInputs, Maxwell3dDeviceLimits, Maxwell3dPipelineKey,
    Maxwell3dTopology, Maxwell3dVertexLayout, Maxwell3dVkPipeline, PipelineCompileRequest,
    compile_maxwell_pipeline_unlocked, compute_pipeline_key,
};
use crate::maxwell_3d_state::{BlendState, DepthState, RasterizerState, StencilState};

type Res<T> = Result<T, E>;

const MAX_WORKER_THREADS: usize = 4;

/// Default hard cap on pending background pipeline prefetch jobs to prevent unbounded memory growth.
pub const MAX_PREFETCH_QUEUE_DEPTH: usize = 64;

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
    Ready(Arc<Maxwell3dVkPipeline>),
}

struct CompileJob {
    key: Maxwell3dPipelineKey,
    req: PipelineCompileRequest,
    slot: Arc<InFlightSlot>,
}

struct QueueState {
    jobs: VecDeque<CompileJob>,
    shutdown: bool,
}

struct PoolShared {
    dev: ash::Device,
    vk_pipeline_cache: vk::PipelineCache,
    device_limits: Maxwell3dDeviceLimits,
    translate_config: TranslateConfig,
    max_queue_depth: usize,
    cache: Mutex<HashMap<Maxwell3dPipelineKey, CacheEntry>>,
    queue: Mutex<QueueState>,
    queue_cv: Condvar,
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    async_prefetches_completed: AtomicU64,
    async_waits_on_inflight: AtomicU64,
    prefetch_queue_full_drops: AtomicU64,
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
                {
                    let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
                    guard.insert(key.clone(), CacheEntry::Ready(Arc::clone(&pipe)));
                }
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
                    guard.remove(key);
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
                &CompilePipelineInputs {
                    vs_bytecode: &job.req.vs_bytecode,
                    fs_bytecode: &job.req.fs_bytecode,
                    target_format: job.req.target_format,
                    topology: job.req.topology,
                    vertex_layout: &job.req.vertex_layout,
                    depth_state: job.req.depth_state,
                    stencil_state: job.req.stencil_state,
                    blend_state: job.req.blend_state,
                    rasterizer_state: job.req.rasterizer_state,
                    device_limits: &self.device_limits,
                    translate_config: &self.translate_config,
                },
            );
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
    pub(crate) fn new(
        dev: ash::Device,
        vk_pipeline_cache: vk::PipelineCache,
        device_limits: Maxwell3dDeviceLimits,
        translate_config: TranslateConfig,
        mode: AsyncPipelineCompileMode,
        requested_workers: usize,
        max_queue_depth: usize,
    ) -> Res<Self> {
        let shared = Arc::new(PoolShared {
            dev,
            vk_pipeline_cache,
            device_limits,
            translate_config,
            max_queue_depth,
            cache: Mutex::new(HashMap::new()),
            queue: Mutex::new(QueueState {
                jobs: VecDeque::new(),
                shutdown: false,
            }),
            queue_cv: Condvar::new(),
            cache_hits: AtomicU64::new(0),
            cache_misses: AtomicU64::new(0),
            async_prefetches_completed: AtomicU64::new(0),
            async_waits_on_inflight: AtomicU64::new(0),
            prefetch_queue_full_drops: AtomicU64::new(0),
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
                        cache.remove(&job.key);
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
            .values()
            .filter(|entry| matches!(entry, CacheEntry::Ready(_)))
            .count()
    }

    /// Enqueues a non-blocking background compile when `AsyncPipelineCompileMode::Graphics` is active.
    pub(crate) fn prefetch(&self, req: PipelineCompileRequest) -> Res<()> {
        let key = compute_pipeline_key(
            &req.vs_bytecode,
            &req.fs_bytecode,
            req.target_format,
            req.topology,
            &req.vertex_layout,
            req.depth_state,
            req.stencil_state,
            req.blend_state,
            req.rasterizer_state,
            &self.shared.device_limits,
            &self.shared.translate_config,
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
            if guard.contains_key(&key) {
                return Ok(());
            }
            let slot = Arc::new(InFlightSlot::new());
            guard.insert(key.clone(), CacheEntry::InFlight(Arc::clone(&slot)));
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
                guard.remove(&key);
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
                guard.remove(&key);
                slot.complete(Err(E::RecorderStateViolation("prefetch_queue_full")));
                self.shared
                    .prefetch_queue_full_drops
                    .fetch_add(1, Ordering::Relaxed);
                return Ok(());
            }
            q.jobs.push_back(CompileJob { key, req, slot });
        }
        self.shared.queue_cv.notify_one();
        Ok(())
    }

    /// Returns a cached pipeline immediately on hit, waits on the key's condvar if `InFlight`,
    /// or compiles lock-free on the calling thread on miss.
    #[expect(
        clippy::too_many_arguments,
        reason = "internal cache lookup takes all pipeline key components directly"
    )]
    pub(crate) fn get_or_compile(
        &self,
        vs_bytecode: &[u8],
        fs_bytecode: &[u8],
        target_format: MaxwellRtFormat,
        topology: Maxwell3dTopology,
        vertex_layout: &Maxwell3dVertexLayout,
        depth_state: DepthState,
        stencil_state: StencilState,
        blend_state: BlendState,
        rasterizer_state: RasterizerState,
    ) -> Res<Arc<Maxwell3dVkPipeline>> {
        enum Lookup {
            Ready(Arc<Maxwell3dVkPipeline>),
            Wait(Arc<InFlightSlot>),
            Compile(Arc<InFlightSlot>),
        }
        let key = compute_pipeline_key(
            vs_bytecode,
            fs_bytecode,
            target_format,
            topology,
            vertex_layout,
            depth_state,
            stencil_state,
            blend_state,
            rasterizer_state,
            &self.shared.device_limits,
            &self.shared.translate_config,
        )?;
        let action = {
            let mut guard = self
                .shared
                .cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            match guard.get(&key) {
                Some(CacheEntry::Ready(pipe)) => Lookup::Ready(Arc::clone(pipe)),
                Some(CacheEntry::InFlight(slot)) => Lookup::Wait(Arc::clone(slot)),
                None => {
                    let slot = Arc::new(InFlightSlot::new());
                    guard.insert(key.clone(), CacheEntry::InFlight(Arc::clone(&slot)));
                    Lookup::Compile(slot)
                }
            }
        };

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
                let compiled = compile_maxwell_pipeline_unlocked(
                    &self.shared.dev,
                    self.shared.vk_pipeline_cache,
                    &CompilePipelineInputs {
                        vs_bytecode,
                        fs_bytecode,
                        target_format,
                        topology,
                        vertex_layout,
                        depth_state,
                        stencil_state,
                        blend_state,
                        rasterizer_state,
                        device_limits: &self.shared.device_limits,
                        translate_config: &self.shared.translate_config,
                    },
                );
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
                cache.remove(&job.key);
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
            guard
                .drain()
                .filter_map(|(_, entry)| match entry {
                    CacheEntry::Ready(pipe) => Some(pipe),
                    CacheEntry::InFlight(_) => None,
                })
                .collect()
        };
        for pipe in ready {
            pipe.destroy(dev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_PREFETCH_QUEUE_DEPTH, is_prefetch_queue_full};

    #[test]
    fn prefetch_queue_full_boundary_checks() {
        assert_eq!(MAX_PREFETCH_QUEUE_DEPTH, 64);
        assert!(!is_prefetch_queue_full(0, 1));
        assert!(is_prefetch_queue_full(1, 1));
        assert!(is_prefetch_queue_full(2, 1));
        assert!(is_prefetch_queue_full(0, 0));
    }
}
