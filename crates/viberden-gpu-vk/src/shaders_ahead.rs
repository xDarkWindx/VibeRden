//! Shows the driver the shaders of earlier runs while the game is still in its menus.
//!
//! A driver may do most of its work on a shader when the module is made, and not when a pipeline
//! uses it. AMD's takes about 7 ms for each after an update of the emulator, when its own cache is
//! empty, and a scene that loads asks for a thousand of them on the thread that submits. The driver
//! remembers what it did, so a thread of its own makes every known module once and lets it go.
//! Nobody waits for that thread: a module that it has not reached costs what it always did.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use ash::vk;

use crate::shader_disk_cache::ShaderDiskCache;

static SHOWN: AtomicU64 = AtomicU64::new(0);
static TOOK_US: AtomicU64 = AtomicU64::new(0);

/// Shaders shown to the driver ahead of their first draw, and the microseconds that took.
#[must_use]
pub fn shaders_ahead_outcome() -> (u64, u64) {
    (
        SHOWN.load(Ordering::Relaxed),
        TOOK_US.load(Ordering::Relaxed),
    )
}

/// Ends its thread when dropped, which has to come before the device goes.
pub(crate) struct ShadersAhead {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ShadersAhead {
    pub(crate) fn start(dev: Arc<ash::Device>, known: Arc<ShaderDiskCache>) -> Option<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let thread = thread::Builder::new()
            .name(String::from("viberden-shader-ahead"))
            .spawn({
                let stop = Arc::clone(&stop);
                move || {
                    known.each_module(|spirv| {
                        let since = Instant::now();
                        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
                        // SAFETY: `each_module` checked the words, and the device outlives this
                        // thread, which `drop` joins.
                        if let Ok(module) = unsafe { dev.create_shader_module(&info, None) } {
                            // SAFETY: made above and never used.
                            unsafe { dev.destroy_shader_module(module, None) };
                            SHOWN.fetch_add(1, Ordering::Relaxed);
                        }
                        let took = u64::try_from(since.elapsed().as_micros()).unwrap_or(u64::MAX);
                        TOOK_US.fetch_add(took, Ordering::Relaxed);
                        !stop.load(Ordering::Acquire)
                    });
                }
            })
            .ok()?;
        Some(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for ShadersAhead {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
