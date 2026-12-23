//! Saves the pipeline cache of the driver to disk while the game runs.
//!
//! A game compiles thousands of pipelines in its first minutes. Saving them only when the session
//! ends loses them all if it never ends cleanly. The copy and the write take tens of milliseconds,
//! so they run on a thread of their own.

use std::path::PathBuf;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::pipeline_disk_cache::save_pipeline_cache_to_disk;
use super::{Maxwell3dVkSession, Res, finished_err};
use crate::VkBackendError as E;
use crate::context_probe::vk_err;
use crate::resources::dev_handles;

pub(super) struct PipelineCacheSaver {
    running: Option<JoinHandle<()>>,
    /// Pipelines that were built when the last save started.
    saved_builds: u64,
    last_save: Instant,
}

impl PipelineCacheSaver {
    pub(super) fn new(builds: u64) -> Self {
        Self {
            running: None,
            saved_builds: builds,
            last_save: Instant::now(),
        }
    }

    /// Waits for the save in progress. Call it before touching the file or destroying the cache.
    pub(super) fn wait(&mut self) {
        if let Some(running) = self.running.take() {
            // The thread reports its own result, and a panic there leaves the file untouched.
            let _ = running.join();
        }
    }
}

impl Maxwell3dVkSession {
    /// Starts saving the pipeline cache if pipelines were built since the last save and `interval`
    /// passed. `report` gets the result on the saving thread.
    pub(crate) fn save_new_pipelines_in_background(
        &mut self,
        path: PathBuf,
        interval: Duration,
        report: impl FnOnce(Res<bool>) + Send + 'static,
    ) -> Res<()> {
        let builds = self.shader_builds.snapshot().built;
        let saver = &mut self.pipeline_cache_saver;
        if builds == saver.saved_builds
            || saver.last_save.elapsed() < interval
            || saver.running.as_ref().is_some_and(|t| !t.is_finished())
        {
            return Ok(());
        }
        saver.wait();
        let identity = self.pipeline_cache_identity()?;
        let ctx = self.context.as_ref().ok_or_else(finished_err)?;
        let dev = dev_handles(ctx)?.1.clone();
        let cache = self.vk_pipeline_cache;
        let running = thread::Builder::new()
            .name(String::from("viberden-vk-pcache"))
            .spawn(move || {
                // SAFETY: the session joins this thread before it destroys the cache or the device,
                // and reading a cache needs no lock against pipelines that are being added to it.
                let bytes = unsafe { dev.get_pipeline_cache_data(cache) }
                    .map_err(|e| vk_err("vkGetPipelineCacheData", e));
                report(bytes.and_then(|bytes| {
                    if bytes.is_empty() {
                        return Ok(false);
                    }
                    save_pipeline_cache_to_disk(&path, &identity, &bytes)?;
                    Ok(true)
                }));
            })
            .map_err(|e| E::ReadbackError(format!("pipeline cache thread failed: {e}")))?;
        let saver = &mut self.pipeline_cache_saver;
        saver.running = Some(running);
        saver.saved_builds = builds;
        saver.last_save = Instant::now();
        Ok(())
    }

    /// Waits for the background save, so another one can write the file.
    pub(crate) fn wait_for_pipeline_cache_save(&mut self) {
        self.pipeline_cache_saver.wait();
    }
}
