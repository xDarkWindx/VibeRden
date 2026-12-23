//! Threads that ask to keep their core (`disable_count` in the thread-local region).
//!
//! The SDK takes its user-space spin locks with this count raised. If such a thread lost its core to
//! one of higher priority that wants the same lock, the second would spin forever on the core that
//! the first needs to let go. So the kernel pins the thread it interrupts, and the thread gives the
//! core up with `svcSynchronizePreemptionState` once it sees `interrupt_flag`.

use viberden_memory_model::GuestMemoryAccess;
use viberden_types::{ByteLen, KernelObjectHandle, WriterId};

use crate::kernel_objects::KObject;
use crate::svc::{KernelState, SvcRequest};

const DISABLE_COUNT_OFFSET: u64 = 0x100;
const INTERRUPT_FLAG_OFFSET: u64 = 0x102;

/// Gives `core` back to `thread`, which lost it to an interrupt, if the thread asked to keep it.
///
/// A thread that a system call of its own took off the core is not interrupted: do not call this.
pub(crate) fn pin_if_asked(
    kernel: &mut KernelState,
    mem: &mut dyn GuestMemoryAccess,
    core: u8,
    thread: KernelObjectHandle,
) -> bool {
    let mut count = [0_u8; 2];
    let Some(at) = tls_field(kernel, thread, DISABLE_COUNT_OFFSET) else {
        return false;
    };
    if mem.read_bytes(at, &mut count).is_err() || count == [0, 0] {
        return false;
    }
    if !kernel.pin_thread(core, thread) {
        return false;
    }
    write_interrupt_flag(kernel, mem, thread, 1);
    true
}

/// `svcSynchronizePreemptionState`: `caller` no longer needs the core for itself.
pub(crate) fn synchronize(
    kernel: &mut KernelState,
    mem: &mut dyn GuestMemoryAccess,
    caller: KernelObjectHandle,
) {
    write_interrupt_flag(kernel, mem, caller, 0);
    let _ = kernel.dispatch_svc(caller, SvcRequest::SynchronizePreemptionState, None);
}

fn write_interrupt_flag(
    kernel: &KernelState,
    mem: &mut dyn GuestMemoryAccess,
    thread: KernelObjectHandle,
    flag: u16,
) {
    if let Some(at) = tls_field(kernel, thread, INTERRUPT_FLAG_OFFSET) {
        // The page of a live thread is always mapped; the count was just read from it.
        let _ = mem.write_bytes(at, WriterId::HleService(0), &flag.to_le_bytes());
    }
}

fn tls_field(
    kernel: &KernelState,
    thread: KernelObjectHandle,
    offset: u64,
) -> Option<viberden_types::GuestVAddr> {
    let tls = kernel
        .objects()
        .get(thread)
        .ok()
        .and_then(KObject::as_thread)?
        .tls_addr;
    tls.checked_add(ByteLen::new(offset))
}

/// Which thread each core ran last, for the runners that play all cores on one host thread: a core
/// can lose its thread there while another core has its turn.
#[derive(Debug, Default)]
pub(crate) struct CoreTurns(Vec<Option<KernelObjectHandle>>);

impl CoreTurns {
    /// Looks at the threads that lost their core since the last call and pins those that asked.
    pub(crate) fn pin_interrupted(
        &mut self,
        kernel: &mut KernelState,
        mem: &mut dyn GuestMemoryAccess,
    ) {
        let before = std::mem::take(&mut self.0);
        for (core, thread) in (0..kernel.scheduler().core_count()).zip(before) {
            if let Some(thread) = thread
                && kernel.scheduler().running_thread(core) != Some(thread)
            {
                pin_if_asked(kernel, mem, core, thread);
            }
        }
        kernel.scheduler_mut().end_settled_stop_waits();
        self.0 = (0..kernel.scheduler().core_count())
            .map(|core| kernel.scheduler().running_thread(core))
            .collect();
    }

    /// The thread on `core` made a system call: whoever has the core now got it without an interrupt.
    pub(crate) fn after_system_call(&mut self, kernel: &KernelState, core: u8) {
        if let Some(slot) = self.0.get_mut(usize::from(core)) {
            *slot = kernel.scheduler().running_thread(core);
        }
    }
}
