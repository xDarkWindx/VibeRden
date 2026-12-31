//! Which operations the card had begun and not finished when the device was lost.
//!
//! The card itself writes a number into host memory as each operation begins and again as it ends,
//! so the trail can still be read when nothing else of the device can. Only on drivers with
//! `VK_AMD_buffer_marker`; elsewhere every call is a no-op.

use std::fmt;
use std::sync::{Mutex, PoisonError};

use ash::vk;

use crate::VkBackendError as E;
use crate::context::VkHeadlessContext;
use crate::resources::{VkBufferEntry, dev_handles};

/// Operations remembered; a submission holds at most this many.
const STEPS: u32 = 1 << 13;
const BYTES_PER_STEP: u64 = 8;
/// Unfinished operations named in the report. The first ones are the ones to look at.
const NAMED: usize = 12;

static REPORT: Mutex<Option<String>> = Mutex::new(None);

/// What the card was doing when the device was lost, once that happened.
#[must_use]
pub fn crash_trail_report() -> Option<String> {
    REPORT
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    Dispatch {
        shader: u64,
        grid: [u32; 3],
        is_indirect: bool,
    },
    RenderPass {
        size: [u32; 2],
    },
    Draw {
        /// First and last shader, by the start of the hash of their SPIR-V.
        shaders: [u64; 2],
        /// Vertices, indices or mesh groups, and instances.
        count: [u32; 2],
        is_mesh: bool,
        is_indexed: bool,
        is_indirect: bool,
        /// The card itself decides whether the draw runs.
        is_predicated: bool,
    },
    HandOver,
}

impl fmt::Display for Step {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Dispatch {
                shader,
                grid: [x, y, z],
                is_indirect,
            } => {
                write!(f, "dispatch shader={shader:#018x} grid=")?;
                if is_indirect {
                    write!(f, "indirect")
                } else {
                    write!(f, "{x}x{y}x{z}")
                }
            }
            Self::RenderPass { size: [w, h] } => write!(f, "render_pass {w}x{h}"),
            Self::Draw {
                shaders: [first, last],
                count: [count, instances],
                is_mesh,
                is_indexed,
                is_indirect,
                is_predicated,
            } => {
                let kind = match (is_mesh, is_indexed) {
                    (true, _) => "mesh_draw",
                    (false, true) => "indexed_draw",
                    (false, false) => "draw",
                };
                write!(f, "{kind} shaders={first:#018x},{last:#018x} ")?;
                if is_indirect {
                    write!(f, "indirect")
                } else {
                    write!(f, "count={count} instances={instances}")
                }?;
                if is_predicated {
                    write!(f, " predicated")
                } else {
                    Ok(())
                }
            }
            Self::HandOver => write!(f, "hand_over"),
        }
    }
}

/// An operation that has begun; goes back with [`CrashTrail::end`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Begun(u32);

#[derive(Default)]
pub(crate) struct CrashTrail {
    enabled: bool,
    marks: Option<VkBufferEntry>,
    /// Number, submission and what it is, at the place that the number names.
    steps: Vec<(u32, u64, Step)>,
    last: u32,
    is_reported: bool,
}

impl CrashTrail {
    /// Creates a trail enabled only when `ctx` exposes `VK_AMD_buffer_marker`.
    #[must_use]
    pub(crate) fn new(ctx: &VkHeadlessContext) -> Self {
        let enabled = dev_handles(ctx).is_ok_and(|(h, _)| h.buffer_marker.is_some());
        Self {
            enabled,
            ..Self::default()
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_enabled(&self) -> bool {
        self.enabled
    }

    const fn place(number: u32) -> u32 {
        number % STEPS
    }

    /// Notes that `step` of `submit` is next in `cb`.
    #[inline(always)]
    pub(crate) fn begin(
        &mut self,
        ctx: &VkHeadlessContext,
        cb: vk::CommandBuffer,
        submit: u64,
        step: Step,
    ) -> Result<Option<Begun>, E> {
        if !self.enabled {
            return Ok(None);
        }
        self.begin_enabled(ctx, cb, submit, step)
    }

    #[cold]
    #[inline(never)]
    fn begin_enabled(
        &mut self,
        ctx: &VkHeadlessContext,
        cb: vk::CommandBuffer,
        submit: u64,
        step: Step,
    ) -> Result<Option<Begun>, E> {
        let (h, _) = dev_handles(ctx)?;
        let Some(marker) = h.buffer_marker.as_ref() else {
            return Ok(None);
        };
        if self.marks.is_none() {
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            self.marks = Some(VkBufferEntry::create(
                ctx,
                u64::from(STEPS) * BYTES_PER_STEP,
                vk::BufferUsageFlags::TRANSFER_DST,
                host,
                false,
            )?);
        }
        let Some(marks) = self.marks.as_ref() else {
            return Ok(None);
        };
        // Zero is what the memory may hold before the card writes.
        self.last = self.last.checked_add(1).unwrap_or(1);
        let place = Self::place(self.last);
        let at = usize::try_from(place).unwrap_or(0);
        let entry = (self.last, submit, step);
        if let Some(old) = self.steps.get_mut(at) {
            *old = entry;
        } else {
            self.steps.resize(at, (0, 0, Step::HandOver));
            self.steps.push(entry);
        }
        // SAFETY: `cb` is recording, and both words of `place` are inside `marks`, which was made
        // with `TRANSFER_DST` and lives until the device is idle.
        unsafe {
            marker.cmd_write_buffer_marker(
                cb,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                marks.buffer,
                u64::from(place) * BYTES_PER_STEP,
                self.last,
            );
        }
        Ok(Some(Begun(self.last)))
    }

    /// Notes that everything recorded in `cb` since `begun` belongs to it.
    #[inline(always)]
    pub(crate) fn end(&self, ctx: &VkHeadlessContext, cb: vk::CommandBuffer, begun: Option<Begun>) {
        if !self.enabled {
            return;
        }
        if let Some(Begun(number)) = begun {
            self.end_enabled(ctx, cb, number);
        }
    }

    #[cold]
    #[inline(never)]
    fn end_enabled(&self, ctx: &VkHeadlessContext, cb: vk::CommandBuffer, number: u32) {
        let (Some(marks), Ok((h, _))) = (self.marks.as_ref(), dev_handles(ctx)) else {
            return;
        };
        let Some(marker) = h.buffer_marker.as_ref() else {
            return;
        };
        // SAFETY: as in `begin`; the second word of the same place.
        unsafe {
            marker.cmd_write_buffer_marker(
                cb,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                marks.buffer,
                u64::from(Self::place(number)) * BYTES_PER_STEP + 4,
                number,
            );
        }
    }

    /// Keeps the report for [`crash_trail_report`]. Only the first call after a loss counts.
    pub(crate) fn report_loss(&mut self, ctx: &VkHeadlessContext) {
        if std::mem::replace(&mut self.is_reported, true) {
            return;
        }
        let text = format!("{} | {}", self.describe(), describe_fault(ctx));
        *REPORT.lock().unwrap_or_else(PoisonError::into_inner) = Some(text);
    }

    fn describe(&self) -> String {
        let Some(marks) = self.marks.as_ref() else {
            return String::from("no trail (driver without VK_AMD_buffer_marker)");
        };
        let len = usize::try_from(u64::from(STEPS) * BYTES_PER_STEP).unwrap_or(0);
        let Ok(bytes) = marks.mapped_slice(len) else {
            return String::from("no trail (its memory cannot be read)");
        };
        describe_steps(&self.steps, bytes)
    }

    /// The caller has waited for the GPU to go idle, or lost it.
    pub(crate) fn destroy(&mut self, ctx: &VkHeadlessContext) {
        if let Some(marks) = self.marks.take() {
            marks.destroy(ctx);
        }
    }
}

/// What the driver says about the loss.
fn describe_fault(ctx: &VkHeadlessContext) -> String {
    let Ok((h, dev)) = dev_handles(ctx) else {
        return String::from("fault: no device");
    };
    let Some(fault) = h.device_fault.as_ref() else {
        return String::from("fault: not told (driver without VK_EXT_device_fault)");
    };
    let query = fault.fp().get_device_fault_info_ext;
    let mut counts = vk::DeviceFaultCountsEXT::default();
    // SAFETY: `dev` is lost, which is when this may be asked, and a null `info` asks for the counts.
    let asked = unsafe { query(dev.handle(), &raw mut counts, std::ptr::null_mut()) };
    if asked != vk::Result::SUCCESS {
        return format!("fault: not told ({asked:?})");
    }
    let of = |count: u32| usize::try_from(count).unwrap_or(0);
    let mut addresses =
        vec![vk::DeviceFaultAddressInfoEXT::default(); of(counts.address_info_count)];
    let mut vendor = vec![vk::DeviceFaultVendorInfoEXT::default(); of(counts.vendor_info_count)];
    counts.vendor_binary_size = 0;
    let mut info = vk::DeviceFaultInfoEXT {
        p_address_infos: addresses.as_mut_ptr(),
        p_vendor_infos: vendor.as_mut_ptr(),
        ..Default::default()
    };
    // SAFETY: both arrays have as many elements as `counts` says and live across the call.
    let told = unsafe { query(dev.handle(), &raw mut counts, &raw mut info) };
    if told.as_raw() < 0 {
        return format!("fault: not told ({told:?})");
    }
    let text = |bytes: &[std::ffi::c_char]| -> String {
        (bytes.iter())
            .map(|&byte| char::from(byte.to_ne_bytes()[0]))
            .take_while(|&letter| letter != '\0')
            .collect()
    };
    let mut out = format!("fault: {}", text(&info.description));
    for address in addresses.iter().take(of(counts.address_info_count)) {
        out.push_str(&format!(
            " address={:#x}/{:#x}:{:?}",
            address.reported_address, address.address_precision, address.address_type
        ));
    }
    for one in vendor.iter().take(of(counts.vendor_info_count)) {
        out.push_str(&format!(
            " vendor={}:{:#x}:{:#x}",
            text(&one.description),
            one.vendor_fault_code,
            one.vendor_fault_data
        ));
    }
    out
}

fn describe_steps(steps: &[(u32, u64, Step)], marks: &[u8]) -> String {
    let word = |at: usize| {
        marks
            .get(at..)
            .and_then(|rest| rest.first_chunk::<4>())
            .map_or(0, |bytes| u32::from_le_bytes(*bytes))
    };
    let mut open: Vec<(u32, u64, Step)> = Vec::new();
    let (mut waiting, mut last_done) = (0_u32, 0_u32);
    for (place, &(number, submit, step)) in steps.iter().enumerate() {
        if number == 0 {
            continue;
        }
        let at = place.saturating_mul(8);
        if word(at.saturating_add(4)) == number {
            last_done = last_done.max(number);
        } else if word(at) == number {
            open.push((number, submit, step));
        } else {
            waiting = waiting.saturating_add(1);
        }
    }
    open.sort_unstable_by_key(|&(number, ..)| number);
    let mut text = format!(
        "last_finished={last_done} begun_not_finished={} not_begun={waiting}",
        open.len()
    );
    for (number, submit, step) in open.iter().take(NAMED) {
        text.push_str(&format!(" | {number} submit={submit} {step}"));
    }
    text
}
