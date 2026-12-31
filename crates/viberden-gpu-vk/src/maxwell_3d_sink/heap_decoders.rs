//! Threads that turn the bytes of heap textures into images while the image thread reads the next
//! ones.
//!
//! The first draw of a scene brings every texture of the heap at once, gigabytes of them. Whoever
//! asks gets them back in the order it handed them over, so the cache ends up the same however fast
//! each thread was.

use std::collections::VecDeque;
use std::sync::mpsc::{self, Receiver, Sender, SyncSender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};

use viberden_gpu_core::maxwell::GpuExecError;
use viberden_shader::TexTarget;

use super::bindless_heap::{PendingBatchTexDecode, finalize_heap_decoded_tex};
use super::texture_cache::TextureDecodeCache;
use super::tic::{
    DecodedTexture2d, TextureSnapshot, TicDecodedData, read_tic_texture_data_with_reader_ex,
};

const MAX_THREADS: usize = 12;
/// Bytes that wait for a thread or for their turn, as the guest stores them.
const MAX_WAITING_BYTES: usize = 192 << 20;
/// Buffers that wait for the next texture. New ones cost a page fault every 4 KiB.
const MAX_SPARE_BYTES: usize = 64 << 20;

/// How the textures of a session become images.
#[derive(Debug, Clone, Copy)]
pub(super) struct DecodeOptions {
    pub(super) turing_gob_swap: bool,
    pub(super) recompress_bc3: bool,
    pub(super) gpu_astc: bool,
}

struct Job {
    pending: PendingBatchTexDecode,
    options: DecodeOptions,
    reply: SyncSender<Finished>,
}

struct Finished {
    pending: PendingBatchTexDecode,
    decoded: Result<TicDecodedData, GpuExecError>,
}

impl Finished {
    fn new(
        mut pending: PendingBatchTexDecode,
        options: DecodeOptions,
        with_astc_threads: bool,
    ) -> Self {
        pending.hash_if_missing();
        let decoded = read_tic_texture_data_with_reader_ex(
            &pending.tic,
            options.turing_gob_swap,
            options.recompress_bc3,
            options.gpu_astc,
            with_astc_threads,
            &mut TextureSnapshot {
                base: pending.tic.address,
                bytes: &pending.raw_guest,
            },
        );
        Self { pending, decoded }
    }
}

/// The threads. They end with this value.
#[derive(Debug)]
pub(super) struct HeapDecoders {
    jobs: Option<Sender<Job>>,
    threads: Vec<JoinHandle<()>>,
}

impl HeapDecoders {
    pub(super) fn new() -> Self {
        let (jobs, queue) = mpsc::channel::<Job>();
        let queue = Arc::new(Mutex::new(queue));
        let count = thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(MAX_THREADS);
        // Without some of the threads the others do their work, and without any `send` hands the job
        // back.
        let threads = (0..count)
            .filter_map(|_| {
                let queue = Arc::clone(&queue);
                thread::Builder::new()
                    .name(String::from("viberden-textures"))
                    .spawn(move || work(&queue))
                    .ok()
            })
            .collect();
        Self {
            jobs: Some(jobs),
            threads,
        }
    }

    /// The answer comes through the receiver.
    fn send(&self, pending: PendingBatchTexDecode, options: DecodeOptions) -> Receiver<Finished> {
        let (reply, answer) = mpsc::sync_channel(1);
        let job = Job {
            pending,
            options,
            reply,
        };
        let unsent = match &self.jobs {
            Some(jobs) => jobs.send(job).err().map(|unsent| unsent.0),
            None => Some(job),
        };
        if let Some(job) = unsent {
            run(job);
        }
        answer
    }
}

impl Drop for HeapDecoders {
    fn drop(&mut self) {
        self.jobs = None;
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}

fn run(job: Job) {
    // Nobody waits for the answer when the draw failed.
    let _ = job
        .reply
        .send(Finished::new(job.pending, job.options, false));
}

fn work(queue: &Mutex<Receiver<Job>>) {
    loop {
        let job = queue.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok(job) = job else { return };
        run(job);
    }
}

struct Waiting {
    slot: u32,
    target: TexTarget,
    bytes: usize,
    answer: Receiver<Finished>,
}

/// The textures of one walk through the heap that are not images yet.
pub(super) struct HeapDecodeQueue {
    options: DecodeOptions,
    /// A texture on its own is decoded by whoever asks for it, with the ASTC threads.
    alone: Option<(u32, TexTarget, PendingBatchTexDecode)>,
    waiting: VecDeque<Waiting>,
    waiting_bytes: usize,
}

/// Buffers for the bytes of textures.
#[derive(Default)]
pub(super) struct SpareBuffers {
    buffers: Vec<Vec<u8>>,
    bytes: usize,
}

impl SpareBuffers {
    /// A buffer with anything in it.
    pub(super) fn take(&mut self, len: usize) -> Vec<u8> {
        let mut buffer = self.buffers.pop().unwrap_or_default();
        self.bytes = self.bytes.saturating_sub(buffer.len());
        if buffer.capacity() < len {
            // Growing would copy what nobody reads.
            return vec![0; len];
        }
        buffer.resize(len, 0);
        buffer
    }

    fn keep(&mut self, buffer: Vec<u8>) {
        let bytes = self.bytes.saturating_add(buffer.len());
        if bytes <= MAX_SPARE_BYTES {
            self.bytes = bytes;
            self.buffers.push(buffer);
        }
    }

    fn clear(&mut self) {
        *self = Self::default();
    }
}

impl HeapDecodeQueue {
    pub(super) const fn new(options: DecodeOptions) -> Self {
        Self {
            options,
            alone: None,
            waiting: VecDeque::new(),
            waiting_bytes: 0,
        }
    }

    pub(super) fn push(
        &mut self,
        slot: u32,
        target: TexTarget,
        pending: PendingBatchTexDecode,
        cache: &mut TextureDecodeCache,
    ) {
        if self.waiting.is_empty() && self.alone.is_none() {
            self.alone = Some((slot, target, pending));
            return;
        }
        if let Some((slot, target, pending)) = self.alone.take() {
            self.send(slot, target, pending, cache);
        }
        self.send(slot, target, pending, cache);
    }

    fn send(
        &mut self,
        slot: u32,
        target: TexTarget,
        pending: PendingBatchTexDecode,
        cache: &mut TextureDecodeCache,
    ) {
        let bytes = pending.raw_guest.len();
        self.waiting_bytes = self.waiting_bytes.saturating_add(bytes);
        let answer = cache.heap_decoders().send(pending, self.options);
        self.waiting.push_back(Waiting {
            slot,
            target,
            bytes,
            answer,
        });
    }

    /// The next texture, now in the cache, if too many wait.
    pub(super) fn pop_excess(&mut self, cache: &mut TextureDecodeCache) -> Option<HeapTexture> {
        (self.waiting_bytes > MAX_WAITING_BYTES)
            .then(|| self.pop(cache))
            .flatten()
    }

    /// The next texture, now in the cache. `None` when there are no more.
    pub(super) fn pop(&mut self, cache: &mut TextureDecodeCache) -> Option<HeapTexture> {
        let (slot, target, finished) = if let Some(first) = self.waiting.pop_front() {
            self.waiting_bytes = self.waiting_bytes.saturating_sub(first.bytes);
            (first.slot, first.target, first.answer.recv().ok())
        } else {
            let Some((slot, target, pending)) = self.alone.take() else {
                cache.spare_buffers.clear();
                return None;
            };
            let finished = Finished::new(pending, self.options, true);
            (slot, target, Some(finished))
        };
        let Some(Finished {
            mut pending,
            decoded,
        }) = finished
        else {
            let lost = GpuExecError::InvalidSurface("heap_batch_decode_missing");
            return Some((slot, Err(lost)));
        };
        cache
            .spare_buffers
            .keep(std::mem::take(&mut pending.raw_guest));
        let tic = pending.tic;
        let texture = decoded.map(|decoded| {
            let decoded = cache.commit_batch_decode(pending, decoded);
            finalize_heap_decoded_tex(slot, target, &tic, decoded)
        });
        Some((slot, texture))
    }
}

/// The slot of a texture and what came out of it.
pub(super) type HeapTexture = (u32, Result<Option<DecodedTexture2d>, GpuExecError>);
