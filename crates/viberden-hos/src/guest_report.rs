//! Guest-side diagnostic snapshot: where every thread stands, how it got there, and which service
//! calls it is making (`#![forbid(unsafe_code)]`).
//!
//! The runner captures one when the guest stops and whenever the host asks for it (for example
//! when a game runs for seconds without presenting a frame), so the session log names the stuck
//! thread instead of only the stop reason. Capturing only reads guest state.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use viberden_memory_model::GuestMemoryAccess;
use viberden_types::{GuestVAddr, KernelObjectHandle};

use crate::kernel_objects::{KObject, KThread, ThreadState};
use crate::memory_types::{MemoryPermission, MemoryState};
use crate::result::ResultCode;
use crate::svc::KernelState;

/// Maximum frames walked per thread. Frame records are guest data and may form a cycle.
pub const MAX_BACKTRACE_FRAMES: usize = 32;
/// Maximum service commands listed per snapshot.
pub const MAX_REPORTED_CALLS: usize = 12;
/// Maximum distinct `(interface, command)` pairs tracked by [`ServiceCallStats`].
pub const MAX_TRACKED_CALLS: usize = 1024;
const MAX_MODULES: usize = 32;
const MAX_QUERIED_REGIONS: usize = 8192;
const MAX_SYMBOLS_PER_MODULE: u64 = 1 << 18;
const MAX_NAME_BYTES: usize = 256;
const ELF64_SYM_SIZE: u64 = 24;

/// Call counters of one service command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServiceCallCounters {
    /// Number of dispatched requests.
    pub calls: u64,
    /// Number of requests answered with a failure result.
    pub failures: u64,
    /// Most recent failure result.
    pub last_failure: ResultCode,
}

/// Per-command service call counters owned by the IPC router.
#[derive(Debug, Clone, Default)]
pub struct ServiceCallStats {
    entries: BTreeMap<(&'static str, u32), ServiceCallCounters>,
    untracked_calls: u64,
}

impl ServiceCallStats {
    /// Counts one dispatched request and its result.
    pub fn record(&mut self, interface: &'static str, cmd_id: u32, result: ResultCode) {
        let key = (interface, cmd_id);
        if self.entries.len() >= MAX_TRACKED_CALLS && !self.entries.contains_key(&key) {
            self.untracked_calls = self.untracked_calls.saturating_add(1);
            return;
        }
        let entry = self.entries.entry(key).or_insert(ServiceCallCounters {
            calls: 0,
            failures: 0,
            last_failure: ResultCode::SUCCESS,
        });
        entry.calls = entry.calls.saturating_add(1);
        if !result.is_success() {
            entry.failures = entry.failures.saturating_add(1);
            entry.last_failure = result;
        }
    }

    /// Returns the counters of one command, if it was ever called.
    #[must_use]
    pub fn get(&self, interface: &'static str, cmd_id: u32) -> Option<ServiceCallCounters> {
        self.entries.get(&(interface, cmd_id)).copied()
    }

    /// Requests not attributed to a command because [`MAX_TRACKED_CALLS`] was reached.
    #[must_use]
    pub const fn untracked_calls(&self) -> u64 {
        self.untracked_calls
    }

    fn top_by(&self, metric: impl Fn(&ServiceCallCounters) -> u64) -> Vec<ServiceCallLine> {
        let mut lines: Vec<(u64, ServiceCallLine)> = self
            .entries
            .iter()
            .filter(|(_, c)| metric(c) > 0)
            .map(|(&(interface, cmd_id), c)| {
                (
                    metric(c),
                    ServiceCallLine {
                        interface,
                        cmd_id,
                        counters: *c,
                    },
                )
            })
            .collect();
        lines.sort_by_key(|(m, _)| std::cmp::Reverse(*m));
        lines
            .into_iter()
            .take(MAX_REPORTED_CALLS)
            .map(|(_, line)| line)
            .collect()
    }
}

/// One service command in a [`GuestSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServiceCallLine {
    /// CMIF interface name.
    pub interface: &'static str,
    /// CMIF / TIPC command id.
    pub cmd_id: u32,
    /// Counters at capture time.
    pub counters: ServiceCallCounters,
}

/// Architectural registers of one thread, independent of its instruction set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThreadRegisters {
    /// Kernel object of the thread.
    pub handle: KernelObjectHandle,
    /// `true` for `AArch32`, whose frame records are two 32-bit words.
    pub is_a32: bool,
    /// Program counter.
    pub pc: u64,
    /// Link register.
    pub lr: u64,
    /// Frame pointer (`X29` / `R11`).
    pub fp: u64,
    /// Stack pointer.
    pub sp: u64,
    /// General-purpose registers in architectural order.
    pub gprs: Vec<u64>,
}

/// Resolved guest code address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeLocation {
    /// Guest virtual address.
    pub address: u64,
    /// `module+offset` and, when the module exports it, the enclosing symbol.
    pub label: String,
}

/// State of one guest thread at capture time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestThreadSnapshot {
    /// Horizon thread id.
    pub thread_id: u64,
    /// Thread name set through `nn::os::SetThreadName`, if any.
    pub name: Option<String>,
    /// Scheduling state.
    pub state: ThreadState,
    /// Effective priority.
    pub priority: u8,
    /// Preferred core.
    pub core: u8,
    /// What the thread is blocked on (empty when it can run).
    pub waiting_for: String,
    /// Program counter followed by its callers.
    pub backtrace: Vec<CodeLocation>,
}

/// Immutable diagnostic copy of the guest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuestSnapshot {
    /// Guest system tick at capture.
    pub tick: u64,
    /// Every live thread.
    pub threads: Vec<GuestThreadSnapshot>,
    /// Thread that was executing, with its registers.
    pub active: Option<(u64, ThreadRegisters)>,
    /// Most called service commands.
    pub busiest_calls: Vec<ServiceCallLine>,
    /// Service commands that returned failures.
    pub failing_calls: Vec<ServiceCallLine>,
}

impl GuestSnapshot {
    /// Reads the guest state. Unreadable guest memory shortens the report, never fails it.
    pub fn capture(
        kernel: &KernelState,
        mem: &mut dyn GuestMemoryAccess,
        registers: &[ThreadRegisters],
        active: Option<KernelObjectHandle>,
        calls: &ServiceCallStats,
    ) -> Self {
        let mut modules = find_modules(kernel, mem);
        let mut threads = Vec::with_capacity(registers.len());
        let mut active_regs = None;
        for regs in registers {
            let Some(thread) = kernel
                .objects()
                .get(regs.handle)
                .ok()
                .and_then(KObject::as_thread)
            else {
                continue;
            };
            if active == Some(regs.handle) {
                active_regs = Some((thread.thread_id, regs.clone()));
            }
            threads.push(GuestThreadSnapshot {
                thread_id: thread.thread_id,
                name: thread_name(mem, thread, regs.is_a32),
                state: thread.state,
                priority: thread.priority,
                core: thread.ideal_core,
                waiting_for: describe_wait(kernel, thread),
                backtrace: walk_frames(mem, regs)
                    .into_iter()
                    .map(|address| CodeLocation {
                        address,
                        label: resolve(&mut modules, mem, address),
                    })
                    .collect(),
            });
        }
        Self {
            tick: kernel.system_tick(),
            threads,
            active: active_regs,
            busiest_calls: calls.top_by(|c| c.calls),
            failing_calls: calls.top_by(|c| c.failures),
        }
    }

    /// Formats the snapshot as `[Guest]` session log lines.
    #[must_use]
    pub fn log_lines(&self, trigger: &str) -> Vec<String> {
        let mut out = vec![format!(
            "[Guest] snapshot trigger={trigger} tick={} threads={}",
            self.tick,
            self.threads.len()
        )];
        if let Some((id, regs)) = &self.active {
            let mut line = format!(
                "[Guest][regs] thread={id} pc=0x{:x} lr=0x{:x} sp=0x{:x}",
                regs.pc, regs.lr, regs.sp
            );
            let prefix = if regs.is_a32 { 'r' } else { 'x' };
            for (i, value) in regs.gprs.iter().enumerate() {
                let _ = write!(line, " {prefix}{i}=0x{value:x}");
            }
            out.push(line);
        }
        for t in &self.threads {
            let mut line = format!(
                "[Guest][thread] id={} name=\"{}\" state={:?} prio={} core={}",
                t.thread_id,
                t.name.as_deref().unwrap_or(""),
                t.state,
                t.priority,
                t.core
            );
            if !t.waiting_for.is_empty() {
                let _ = write!(line, " waits={}", t.waiting_for);
            }
            out.push(line);
            let mut stack = String::from("[Guest][stack]");
            for loc in &t.backtrace {
                let _ = write!(stack, " <- {}", loc.label);
            }
            out.push(stack);
        }
        for (tag, lines) in [
            ("calls", &self.busiest_calls),
            ("failed", &self.failing_calls),
        ] {
            for c in lines {
                let mut line = format!(
                    "[Guest][{tag}] {} cmd={} calls={} failures={}",
                    c.interface, c.cmd_id, c.counters.calls, c.counters.failures
                );
                if c.counters.failures > 0 {
                    let _ = write!(line, " last=0x{:x}", c.counters.last_failure.raw());
                }
                out.push(line);
            }
        }
        out
    }
}

/// Hand-off between the host, which asks for snapshots, and the runner, which owns the guest.
#[derive(Debug, Default)]
pub struct GuestDiagnostics {
    requested: AtomicBool,
    latest: Mutex<Option<GuestSnapshot>>,
}

impl GuestDiagnostics {
    /// Asks the runner for a snapshot at its next quantum boundary.
    pub fn request(&self) {
        self.requested.store(true, Ordering::Release);
    }

    /// Takes the most recent snapshot, if one was captured since the last call.
    #[must_use]
    pub fn take(&self) -> Option<GuestSnapshot> {
        self.latest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }

    pub(crate) fn take_request(&self) -> bool {
        // Plain load first: this runs at every quantum boundary and is almost always false.
        self.requested.load(Ordering::Relaxed) && self.requested.swap(false, Ordering::AcqRel)
    }

    pub(crate) fn publish(&self, snapshot: GuestSnapshot) {
        *self
            .latest
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(snapshot);
    }
}

struct Symbol {
    offset: u64,
    size: u64,
    name_offset: u64,
}

struct Module {
    base: u64,
    end: u64,
    name: String,
    /// Loaded on first use: most modules never appear in a stack.
    symbols: Option<(u64, Vec<Symbol>)>,
}

fn read_u32(mem: &mut dyn GuestMemoryAccess, addr: u64) -> Option<u32> {
    let mut buf = [0_u8; 4];
    mem.read_bytes(GuestVAddr::new(addr), &mut buf).ok()?;
    Some(u32::from_le_bytes(buf))
}

fn read_u64(mem: &mut dyn GuestMemoryAccess, addr: u64) -> Option<u64> {
    let mut buf = [0_u8; 8];
    mem.read_bytes(GuestVAddr::new(addr), &mut buf).ok()?;
    Some(u64::from_le_bytes(buf))
}

/// Reads a printable C string, stopping at the first unreadable byte.
fn read_name(mem: &mut dyn GuestMemoryAccess, addr: u64) -> Option<String> {
    let mut out = String::new();
    for i in 0..MAX_NAME_BYTES {
        let mut byte = [0_u8; 1];
        let at = addr.checked_add(u64::try_from(i).ok()?)?;
        if mem.read_bytes(GuestVAddr::new(at), &mut byte).is_err() {
            break;
        }
        let [b] = byte;
        if b == 0 {
            break;
        }
        // The log is line-based and quotes names.
        out.push(if (0x20..0x7F).contains(&b) && b != b'"' {
            char::from(b)
        } else {
            '?'
        });
    }
    (!out.is_empty()).then_some(out)
}

/// Lists loaded modules: each is an executable `Code` region followed by its read-only data,
/// which starts with `{ u32 zero, u32 length, path }`.
fn find_modules(kernel: &KernelState, mem: &mut dyn GuestMemoryAccess) -> Vec<Module> {
    let mut modules: Vec<Module> = Vec::new();
    let mut cursor = 0_u64;
    for _ in 0..MAX_QUERIED_REGIONS {
        let (info, _) = kernel.page_table().query_memory(GuestVAddr::new(cursor));
        let base = info.base_address.get();
        let Some(next) = base.checked_add(info.size.get()).filter(|&n| n > cursor) else {
            break;
        };
        if info.state() == Some(MemoryState::Code)
            && info.permission.contains(MemoryPermission::READ_EXECUTE)
            && modules.len() < MAX_MODULES
        {
            let name = read_u32(mem, next.saturating_add(4))
                .filter(|&len| len > 0 && len < 1024)
                .and_then(|_| read_name(mem, next.saturating_add(8)))
                .map_or_else(
                    || format!("module{}", modules.len()),
                    |path| {
                        path.rsplit(['/', '\\'])
                            .next()
                            .unwrap_or_default()
                            .to_owned()
                    },
                );
            modules.push(Module {
                base,
                end: next,
                name,
                symbols: None,
            });
        }
        cursor = next;
    }
    modules
}

/// Loads exported function symbols through `MOD0` -> `.dynamic`.
fn load_symbols(mem: &mut dyn GuestMemoryAccess, base: u64) -> Option<(u64, Vec<Symbol>)> {
    const DT_HASH: u64 = 4;
    const DT_STRTAB: u64 = 5;
    const DT_SYMTAB: u64 = 6;
    let mod0 = base.checked_add(u64::from(read_u32(mem, base.checked_add(4)?)?))?;
    if read_u32(mem, mod0)? != u32::from_le_bytes(*b"MOD0") {
        return None;
    }
    let dynamic = mod0.checked_add(u64::from(read_u32(mem, mod0.checked_add(4)?)?))?;
    let (mut hash, mut strtab, mut symtab) = (None, None, None);
    for i in 0..128_u64 {
        let at = dynamic.checked_add(i.checked_mul(16)?)?;
        let tag = read_u64(mem, at)?;
        let value = read_u64(mem, at.checked_add(8)?)?;
        // `rtld` rebases nothing here: values stay module-relative until relocated.
        let addr = if value >= base {
            value
        } else {
            base.checked_add(value)?
        };
        match tag {
            0 => break,
            DT_HASH => hash = Some(addr),
            DT_STRTAB => strtab = Some(addr),
            DT_SYMTAB => symtab = Some(addr),
            _ => {}
        }
    }
    let (hash, strtab, symtab) = (hash?, strtab?, symtab?);
    let count = u64::from(read_u32(mem, hash.checked_add(4)?)?).min(MAX_SYMBOLS_PER_MODULE);
    let mut raw = vec![0_u8; usize::try_from(count.checked_mul(ELF64_SYM_SIZE)?).ok()?];
    mem.read_bytes(GuestVAddr::new(symtab), &mut raw).ok()?;
    let mut symbols: Vec<Symbol> = raw
        .as_chunks::<24>()
        .0
        .iter()
        .filter_map(|s| {
            let [
                n0,
                n1,
                n2,
                n3,
                info,
                _,
                _,
                _,
                v0,
                v1,
                v2,
                v3,
                v4,
                v5,
                v6,
                v7,
                s0,
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
            ] = *s;
            let offset = u64::from_le_bytes([v0, v1, v2, v3, v4, v5, v6, v7]);
            // STT_FUNC only.
            (info & 0xF == 2 && offset != 0).then(|| Symbol {
                offset,
                size: u64::from_le_bytes([s0, s1, s2, s3, s4, s5, s6, s7]),
                name_offset: u64::from(u32::from_le_bytes([n0, n1, n2, n3])),
            })
        })
        .collect();
    symbols.sort_by_key(|s| s.offset);
    Some((strtab, symbols))
}

fn resolve(modules: &mut [Module], mem: &mut dyn GuestMemoryAccess, address: u64) -> String {
    let Some(module) = modules
        .iter_mut()
        .find(|m| (m.base..m.end).contains(&address))
    else {
        return format!("0x{address:x}");
    };
    let offset = address.saturating_sub(module.base);
    let base = module.base;
    let (strtab, symbols) = module
        .symbols
        .get_or_insert_with(|| load_symbols(mem, base).unwrap_or((0, Vec::new())));
    let mut label = format!("{}+0x{offset:x}", module.name);
    let idx = symbols.partition_point(|s| s.offset <= offset);
    if let Some(sym) = idx.checked_sub(1).and_then(|i| symbols.get(i))
        && offset.saturating_sub(sym.offset) < sym.size
        && let Some(name) = strtab
            .checked_add(sym.name_offset)
            .and_then(|at| read_name(mem, at))
    {
        let _ = write!(label, "({name})");
    }
    label
}

/// Follows AAPCS frame records: `fp -> { previous fp, return address }`.
fn walk_frames(mem: &mut dyn GuestMemoryAccess, regs: &ThreadRegisters) -> Vec<u64> {
    let mut out = vec![regs.pc];
    if regs.lr != 0 {
        out.push(regs.lr);
    }
    let mut fp = regs.fp;
    while out.len() < MAX_BACKTRACE_FRAMES && fp != 0 && fp.is_multiple_of(4) {
        let record = if regs.is_a32 {
            read_u32(mem, fp)
                .zip(fp.checked_add(4).and_then(|a| read_u32(mem, a)))
                .map(|(next, ret)| (u64::from(next), u64::from(ret)))
        } else {
            read_u64(mem, fp).zip(fp.checked_add(8).and_then(|a| read_u64(mem, a)))
        };
        let Some((next, ret)) = record else {
            break;
        };
        // A leaf that already saved its frame reports LR twice.
        if ret != 0 && out.last() != Some(&ret) {
            out.push(ret);
        }
        if next <= fp {
            break;
        }
        fp = next;
    }
    out
}

/// Reads `nn::os::ThreadType::name` through the pointer `nnSdk` keeps at the end of the TLS slot.
fn thread_name(mem: &mut dyn GuestMemoryAccess, thread: &KThread, is_a32: bool) -> Option<String> {
    let tls = thread.tls_addr.get();
    let read_ptr = |mem: &mut dyn GuestMemoryAccess, at: u64| {
        if is_a32 {
            read_u32(mem, at).map(u64::from)
        } else {
            read_u64(mem, at)
        }
    };
    let (type_slot, version_off, old_name_off, new_name_off) = if is_a32 {
        (0x1FC_u64, 0x26_u64, 0xE4_u64, 0xE8_u64)
    } else {
        (0x1F8, 0x46, 0x1A0, 0x1A8)
    };
    let thread_type = read_ptr(mem, tls.checked_add(type_slot)?)?;
    if thread_type == 0 || (thread.arg != 0 && thread.arg != thread_type) {
        return None;
    }
    let mut version = [0_u8; 2];
    mem.read_bytes(
        GuestVAddr::new(thread_type.checked_add(version_off)?),
        &mut version,
    )
    .ok()?;
    let name_off = if u16::from_le_bytes(version) == 1 {
        old_name_off
    } else {
        new_name_off
    };
    let name_ptr = read_ptr(mem, thread_type.checked_add(name_off)?)?;
    if name_ptr == 0 {
        return None;
    }
    read_name(mem, name_ptr)
}

fn describe_wait(kernel: &KernelState, thread: &KThread) -> String {
    let mut out = String::new();
    match thread.state {
        ThreadState::WaitingSync => {
            out.push_str("sync[");
            for (i, &h) in thread.wait_objects.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(match kernel.objects().get(h) {
                    Ok(KObject::Event(_)) => "event",
                    Ok(KObject::Thread(_)) => "thread",
                    Ok(_) => "object",
                    Err(_) => "closed",
                });
            }
            out.push(']');
        }
        ThreadState::WaitingMutex => {
            let owner = thread
                .waiting_mutex_owner
                .and_then(|h| kernel.objects().get(h).ok())
                .and_then(KObject::as_thread)
                .map_or(0, |t| t.thread_id);
            let _ = write!(
                out,
                "mutex@0x{:x} owner={owner}",
                thread.waiting_mutex_addr.map_or(0, GuestVAddr::get)
            );
        }
        ThreadState::WaitingCondVar => {
            let _ = write!(
                out,
                "condvar@0x{:x}",
                thread.waiting_condvar_addr.map_or(0, GuestVAddr::get)
            );
        }
        ThreadState::Sleeping => out.push_str("sleep"),
        ThreadState::Created
        | ThreadState::Runnable
        | ThreadState::Running
        | ThreadState::Terminated => return out,
    }
    if let Some(wake) = thread.wake_tick {
        let _ = write!(out, " until_tick={wake}");
    }
    out
}
