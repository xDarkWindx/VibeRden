//! Keeps the clock of the card up while a game sends it work (`gpu_clock=held`).
//!
//! The GPU of a game that is held back by the host is idle between short bursts, and a driver
//! that sees a card half idle lowers its clock: every burst that the host then waits for takes
//! longer. A thread with a Vulkan device of its own keeps one small dispatch running for as long
//! as submissions arrive. It shares nothing with the device of the game but the card.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ash::vk;

use crate::VkBackendError as E;
use crate::astc_gpu::create_compute_pipeline;
use crate::context::load_vulkan_entry;
use crate::context_probe::vk_err;

const CLOCK_HOLD_SPV: &[u8] = include_bytes!("../shaders/clock_hold.spv");
const BUFFER_BYTES: u64 = 2 * 1024 * 1024;
const GROUPS: u32 = 64;
/// The card may slow down when the game has not sent anything for this long.
const QUIET: Duration = Duration::from_millis(100);
/// Minimum cadence between keep-awake dispatches. GPU clock-down idle thresholds are tens of
/// milliseconds on desktop/mobile drivers, so pacing at ~250 Hz holds boost clocks while avoiding
/// 5,000 submits/s of WDDM kernel lock contention and CPU burn.
const PACE: Duration = Duration::from_millis(4);
const FENCE_TIMEOUT_NS: u64 = 1_000_000_000;

/// How the last hold went, for the summary of the session.
static OUTCOME: Mutex<String> = Mutex::new(String::new());

fn note(outcome: String) {
    *OUTCOME.lock().unwrap_or_else(PoisonError::into_inner) = outcome;
}

/// What became of `gpu_clock=held`; empty when the driver set the clock all along.
#[must_use]
pub fn clock_hold_outcome() -> String {
    (OUTCOME.lock().unwrap_or_else(PoisonError::into_inner)).clone()
}

/// Runs the thread; the card is let go when this is dropped.
pub(crate) struct ClockHold {
    submits: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl ClockHold {
    /// Holds the clock of the card with this name and these ids.
    pub(crate) fn start(card: vk::PhysicalDeviceProperties) -> Option<Self> {
        let submits = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread = thread::Builder::new()
            .name(String::from("viberden-gpu-clock"))
            .spawn({
                let (submits, stop) = (Arc::clone(&submits), Arc::clone(&stop));
                move || {
                    let ended = Keeper::new(&card).and_then(|keeper| keeper.run(&submits, &stop));
                    note(match ended {
                        Ok(rounds) => format!("held rounds={rounds}"),
                        Err(err) => format!("gave up, the driver picks the clock: {err:?}"),
                    });
                }
            })
            .ok()?;
        Some(Self {
            submits,
            stop,
            thread: Some(thread),
        })
    }

    /// The game sent work: the card is kept awake for a while longer.
    #[inline]
    pub(crate) fn note_submit(&self) {
        self.submits.fetch_add(1, Ordering::Relaxed);
    }
}

impl Drop for ClockHold {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread.thread().unpark();
            let _ = thread.join();
        }
    }
}

struct Keeper {
    instance: ash::Instance,
    device: Option<ash::Device>,
    queue: vk::Queue,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    set_layout: vk::DescriptorSetLayout,
    sets: vk::DescriptorPool,
    pipeline: (vk::PipelineLayout, vk::Pipeline),
    commands: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Keeper {
    fn new(card: &vk::PhysicalDeviceProperties) -> Result<Self, E> {
        let entry = load_vulkan_entry()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        // SAFETY: `info` and `app` live across the call.
        let instance = unsafe { entry.create_instance(&info, None) }
            .map_err(|r| vk_err("vkCreateInstance(clock_hold)", r))?;
        let mut made = Self {
            instance,
            device: None,
            queue: vk::Queue::null(),
            buffer: vk::Buffer::null(),
            memory: vk::DeviceMemory::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            sets: vk::DescriptorPool::null(),
            pipeline: (vk::PipelineLayout::null(), vk::Pipeline::null()),
            commands: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
        };
        made.build(card)?;
        Ok(made)
    }

    fn build(&mut self, card: &vk::PhysicalDeviceProperties) -> Result<(), E> {
        // SAFETY: `self.instance` is live.
        let cards = unsafe { self.instance.enumerate_physical_devices() }
            .map_err(|r| vk_err("vkEnumeratePhysicalDevices(clock_hold)", r))?;
        let physical = cards
            .into_iter()
            .find(|&candidate| {
                // SAFETY: `candidate` belongs to `self.instance`.
                let found = unsafe { self.instance.get_physical_device_properties(candidate) };
                found.pipeline_cache_uuid == card.pipeline_cache_uuid
                    && found.vendor_id == card.vendor_id
                    && found.device_id == card.device_id
            })
            .ok_or(E::RecorderStateViolation("clock_hold_card_not_found"))?;
        // SAFETY: `physical` belongs to `self.instance`.
        let families =
            unsafe { (self.instance).get_physical_device_queue_family_properties(physical) };
        // Prefer a dedicated async-compute queue family (`COMPUTE && !GRAPHICS`) when available so
        // keep-awake dispatches do not preempt the game's graphics context on NVIDIA/AMD desktop
        // drivers; fall back to `GRAPHICS | COMPUTE` on single-family GPUs (e.g. Adreno 600+).
        let family = families
            .iter()
            .position(|f| {
                f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                    && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .or_else(|| {
                families.iter().position(|f| {
                    (f.queue_flags).contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                })
            })
            .and_then(|i| u32::try_from(i).ok())
            .ok_or(E::RecorderStateViolation("clock_hold_queue_not_found"))?;
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&[0.0])];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        // SAFETY: `info` and what it points to live across the call.
        let device = unsafe { self.instance.create_device(physical, &info, None) }
            .map_err(|r| vk_err("vkCreateDevice(clock_hold)", r))?;
        let dev = &*self.device.insert(device);
        // SAFETY: the device was made with one queue of `family`.
        self.queue = unsafe { dev.get_device_queue(family, 0) };

        let info = vk::BufferCreateInfo::default()
            .size(BUFFER_BYTES)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER);
        // SAFETY: `dev` is live, as in every call below.
        self.buffer = unsafe { dev.create_buffer(&info, None) }
            .map_err(|r| vk_err("vkCreateBuffer(clock_hold)", r))?;
        // SAFETY: `self.buffer` was made above on `dev`.
        let needs = unsafe { dev.get_buffer_memory_requirements(self.buffer) };
        // SAFETY: `physical` belongs to `self.instance`.
        let types = unsafe { (self.instance).get_physical_device_memory_properties(physical) };
        let kind = types
            .memory_types_as_slice()
            .iter()
            .enumerate()
            .find_map(|(i, t)| {
                let i = u32::try_from(i).ok()?;
                let allowed = needs.memory_type_bits & 1u32.checked_shl(i)? != 0;
                let local = (t.property_flags).contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
                (allowed && local).then_some(i)
            })
            .ok_or(E::RecorderStateViolation("clock_hold_memory_not_found"))?;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(needs.size)
            .memory_type_index(kind);
        // SAFETY: the size and the type are what the buffer asks for.
        self.memory = unsafe { dev.allocate_memory(&info, None) }
            .map_err(|r| vk_err("vkAllocateMemory(clock_hold)", r))?;
        // SAFETY: the memory is new and as large as the buffer needs.
        unsafe { dev.bind_buffer_memory(self.buffer, self.memory, 0) }
            .map_err(|r| vk_err("vkBindBufferMemory(clock_hold)", r))?;

        let bindings = [vk::DescriptorSetLayoutBinding::default()
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)];
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: `info` lives across the call.
        self.set_layout = unsafe { dev.create_descriptor_set_layout(&info, None) }
            .map_err(|r| vk_err("vkCreateDescriptorSetLayout(clock_hold)", r))?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&sizes);
        // SAFETY: `info` lives across the call.
        self.sets = unsafe { dev.create_descriptor_pool(&info, None) }
            .map_err(|r| vk_err("vkCreateDescriptorPool(clock_hold)", r))?;
        let layouts = [self.set_layout];
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.sets)
            .set_layouts(&layouts);
        // SAFETY: the pool has room for the one set.
        let sets = unsafe { dev.allocate_descriptor_sets(&info) }
            .map_err(|r| vk_err("vkAllocateDescriptorSets(clock_hold)", r))?;
        let whole = [vk::DescriptorBufferInfo::default()
            .buffer(self.buffer)
            .range(vk::WHOLE_SIZE)];
        let set = sets.first().copied().unwrap_or_default();
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&whole);
        // SAFETY: the set and the buffer are live and no command uses them yet.
        unsafe { dev.update_descriptor_sets(&[write], &[]) };
        self.pipeline = create_compute_pipeline(dev, CLOCK_HOLD_SPV, self.set_layout, 4)?;

        let info = vk::CommandPoolCreateInfo::default().queue_family_index(family);
        // SAFETY: `family` is a queue family of `dev`.
        self.commands = unsafe { dev.create_command_pool(&info, None) }
            .map_err(|r| vk_err("vkCreateCommandPool(clock_hold)", r))?;
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.commands)
            .command_buffer_count(1);
        // SAFETY: the pool was made above.
        let commands = unsafe { dev.allocate_command_buffers(&info) }
            .map_err(|r| vk_err("vkAllocateCommandBuffers(clock_hold)", r))?;
        self.command = commands.first().copied().unwrap_or_default();
        let begin = vk::CommandBufferBeginInfo::default();
        // SAFETY: the command buffer is new, and all that it binds outlives it: `Drop` waits.
        unsafe {
            dev.begin_command_buffer(self.command, &begin)
                .map_err(|r| vk_err("vkBeginCommandBuffer(clock_hold)", r))?;
            let point = vk::PipelineBindPoint::COMPUTE;
            dev.cmd_bind_descriptor_sets(self.command, point, self.pipeline.0, 0, &[set], &[]);
            dev.cmd_bind_pipeline(self.command, point, self.pipeline.1);
            dev.cmd_dispatch(self.command, GROUPS, GROUPS, 1);
            dev.end_command_buffer(self.command)
                .map_err(|r| vk_err("vkEndCommandBuffer(clock_hold)", r))?;
        }
        // SAFETY: `dev` is live.
        self.fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }
            .map_err(|r| vk_err("vkCreateFence(clock_hold)", r))?;
        Ok(())
    }

    fn run(&self, submits: &AtomicU64, stop: &AtomicBool) -> Result<u64, E> {
        let mut rounds = 0_u64;
        let Some(dev) = self.device.as_ref() else {
            return Ok(rounds);
        };
        note(String::from("held"));
        let commands = [self.command];
        let work = [vk::SubmitInfo::default().command_buffers(&commands)];
        let (mut seen, mut last) = (0, None::<Instant>);
        while !stop.load(Ordering::Acquire) {
            let now = submits.load(Ordering::Relaxed);
            if now != seen {
                (seen, last) = (now, Some(Instant::now()));
            }
            if last.is_none_or(|at| at.elapsed() > QUIET) {
                thread::park_timeout(QUIET / 5);
                continue;
            }
            // SAFETY: only this thread uses the queue, the fence and the command buffer, which the
            // wait below leaves idle for the next round.
            unsafe {
                dev.queue_submit(self.queue, &work, self.fence)
                    .map_err(|r| vk_err("vkQueueSubmit(clock_hold)", r))?;
                dev.wait_for_fences(&[self.fence], true, FENCE_TIMEOUT_NS)
                    .map_err(|r| vk_err("vkWaitForFences(clock_hold)", r))?;
                dev.reset_fences(&[self.fence])
                    .map_err(|r| vk_err("vkResetFences(clock_hold)", r))?;
            }
            rounds = rounds.saturating_add(1);
            if !stop.load(Ordering::Acquire) {
                thread::park_timeout(PACE);
            }
        }
        Ok(rounds)
    }
}

impl Drop for Keeper {
    fn drop(&mut self) {
        // SAFETY: the device is idle before anything goes, every handle was made on it or is null,
        // and the instance goes last.
        unsafe {
            if let Some(dev) = self.device.take() {
                let _ = dev.device_wait_idle();
                dev.destroy_fence(self.fence, None);
                dev.destroy_command_pool(self.commands, None);
                dev.destroy_pipeline(self.pipeline.1, None);
                dev.destroy_pipeline_layout(self.pipeline.0, None);
                dev.destroy_descriptor_pool(self.sets, None);
                dev.destroy_descriptor_set_layout(self.set_layout, None);
                dev.destroy_buffer(self.buffer, None);
                dev.free_memory(self.memory, None);
                dev.destroy_device(None);
            }
            self.instance.destroy_instance(None);
        }
    }
}
