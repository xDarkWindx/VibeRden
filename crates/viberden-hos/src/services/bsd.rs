//! Horizon OS `bsd:u` / `bsd:s` offline deterministic socket service (`#![forbid(unsafe_code)]`).
//!
//! Reference: `Vibeden/src/core/hle/service/sockets/bsd.cpp` and `sockets.h`.
//!
//! Per `docs/architecture.md §3.2`, this pure Layer 1 service **NEVER** opens any host OS socket
//! or accesses the network. It maintains a bounded in-memory descriptor table (`MAX_BSD_FDS = 128`)
//! and returns deterministic offline BSD errno codes (`ENETDOWN`, `ENOTCONN`, `EAGAIN`, `EBADF`,
//! `EINVAL`, `EMFILE`, `EAFNOSUPPORT`, `EOPNOTSUPP`).

use std::sync::{Arc, Mutex};

use crate::ipc::{
    IpcContext, IpcRequest, IpcResponse, ServiceCmdMeta, ServiceCmdStatus, ServiceHandler,
};
use crate::result::ResultCode;

/// Maximum simultaneous open descriptors per BSD service state (matches Horizon `MAX_FD = 128`).
pub const MAX_BSD_FDS: usize = 128;
/// `AF_INET` address family (`Domain::INET = 2`).
pub const BSD_AF_INET: u32 = 2;
/// `SOCK_STREAM` (`Type::STREAM = 1`).
pub const BSD_SOCK_STREAM: u32 = 1;
/// `SOCK_DGRAM` (`Type::DGRAM = 2`).
pub const BSD_SOCK_DGRAM: u32 = 2;
/// `F_GETFL` fcntl command (`3`).
pub const BSD_F_GETFL: i32 = 3;
/// `F_SETFL` fcntl command (`4`).
pub const BSD_F_SETFL: i32 = 4;
/// `O_NONBLOCK` flag bit (`0x0800` on Horizon `nn::socket`).
pub const BSD_O_NONBLOCK: i32 = 0x0800;
/// Size of IPv4 `sockaddr_in` (`16` bytes).
pub const BSD_SOCKADDR_IN_SIZE: usize = 16;
/// Size of one Horizon `PollFD` entry (`fd: i32`, `events: u16`, `revents: u16` = `8` bytes).
pub const BSD_POLLFD_SIZE: usize = 8;
/// `POLLNVAL` bit (`0x0020`, invalid/closed descriptor).
pub const BSD_POLLNVAL: u16 = 0x0020;
/// `SOL_SOCKET` socket option level (`0xFFFF`).
pub const BSD_SOL_SOCKET: u32 = 0xFFFF;
/// `IPPROTO_TCP` socket option level (`6`).
pub const BSD_IPPROTO_TCP: u32 = 6;
/// `SO_REUSEADDR` (`0x0004`).
pub const BSD_SO_REUSEADDR: u32 = 0x0004;
/// `SO_KEEPALIVE` (`0x0008`).
pub const BSD_SO_KEEPALIVE: u32 = 0x0008;
/// `SO_BROADCAST` (`0x0020`).
pub const BSD_SO_BROADCAST: u32 = 0x0020;
/// `SO_LINGER` (`0x0080`).
pub const BSD_SO_LINGER: u32 = 0x0080;
/// `SO_NOSIGPIPE` (`0x0800`).
pub const BSD_SO_NOSIGPIPE: u32 = 0x0800;
/// `SO_SNDBUF` (`0x1001`).
pub const BSD_SO_SNDBUF: u32 = 0x1001;
/// `SO_RCVBUF` (`0x1002`).
pub const BSD_SO_RCVBUF: u32 = 0x1002;
/// `SO_SNDTIMEO` (`0x1005`).
pub const BSD_SO_SNDTIMEO: u32 = 0x1005;
/// `SO_RCVTIMEO` (`0x1006`).
pub const BSD_SO_RCVTIMEO: u32 = 0x1006;
/// `SO_ERROR` (`0x1007`, read-only).
pub const BSD_SO_ERROR: u32 = 0x1007;
/// `SO_TYPE` (`0x1008`, read-only).
pub const BSD_SO_TYPE: u32 = 0x1008;
/// `TCP_NODELAY` (`0x0001` at `IPPROTO_TCP`).
pub const BSD_TCP_NODELAY: u32 = 0x0001;

/// Deterministic Switch Horizon BSD errno values (`Vibeden/src/core/hle/service/sockets/sockets.h`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BsdErrno {
    /// Operation succeeded (`0`).
    Success = 0,
    /// Bad file descriptor (`9`).
    Badf = 9,
    /// Resource temporarily unavailable (`11`).
    Again = 11,
    /// Invalid argument (`22`).
    Inval = 22,
    /// Too many open files (`24`).
    Mfile = 24,
    /// Value out of range (`33`).
    Dom = 33,
    /// Network is down (`50`).
    NetDown = 50,
    /// Protocol option not available (`92`).
    NoProtoOpt = 92,
    /// Operation not supported (`95`).
    OpNotSupp = 95,
    /// Address family not supported (`97`).
    AfNoSupport = 97,
    /// Socket is not connected (`107`).
    NotConn = 107,
}

/// Static command table for `bsd::IClient` (`bsd:u` / `bsd:s`).
pub const BSD_CLIENT_COMMANDS: &[ServiceCmdMeta] = &[
    ServiceCmdMeta {
        cmd_id: 0,
        name: "RegisterClient",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 1,
        name: "StartMonitoring",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 2,
        name: "Socket",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 3,
        name: "SocketExempt",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 5,
        name: "Select",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 6,
        name: "Poll",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 8,
        name: "Recv",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 9,
        name: "RecvFrom",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 10,
        name: "Send",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 11,
        name: "SendTo",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 12,
        name: "Accept",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 13,
        name: "Bind",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 14,
        name: "Connect",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 15,
        name: "GetPeerName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 16,
        name: "GetSockName",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 17,
        name: "GetSockOpt",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 18,
        name: "Listen",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 20,
        name: "Fcntl",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 21,
        name: "SetSockOpt",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 22,
        name: "Shutdown",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 24,
        name: "Write",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 25,
        name: "Read",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 26,
        name: "Close",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 27,
        name: "DuplicateSocket",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 31,
        name: "EventFd",
        status: ServiceCmdStatus::Implemented,
    },
    ServiceCmdMeta {
        cmd_id: 36,
        name: "RegisterClientSwitch2",
        status: ServiceCmdStatus::Implemented,
    },
];

/// Local socket options persisted per offline socket for `SetSockOpt` / `GetSockOpt`.
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors independent POSIX/Horizon boolean socket options"
)]
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct OfflineSockOpts {
    pub reuse_addr: bool,
    pub keep_alive: bool,
    pub broadcast: bool,
    pub no_sigpipe: bool,
    pub tcp_nodelay: bool,
    pub linger: (u32, u32),
    pub snd_buf: u32,
    pub rcv_buf: u32,
    pub snd_timeo: ([u8; 16], usize),
    pub rcv_timeo: ([u8; 16], usize),
}

impl Default for OfflineSockOpts {
    fn default() -> Self {
        Self {
            reuse_addr: false,
            keep_alive: false,
            broadcast: false,
            no_sigpipe: false,
            tcp_nodelay: false,
            linger: (0, 0),
            snd_buf: 65_536,
            rcv_buf: 65_536,
            snd_timeo: ([0_u8; 16], 16),
            rcv_timeo: ([0_u8; 16], 16),
        }
    }
}

/// In-memory offline socket descriptor entry (zero host OS resources).
#[derive(Debug, Clone, PartialEq, Eq, viberden_state::SaveState)]
pub struct OfflineSocket {
    /// Address family (`BSD_AF_INET`).
    pub domain: u32,
    /// Socket type (`BSD_SOCK_STREAM` or `BSD_SOCK_DGRAM`).
    pub socket_type: u32,
    /// Protocol number passed by guest.
    pub protocol: u32,
    /// Whether `O_NONBLOCK` is enabled via `Fcntl`.
    pub non_blocking: bool,
    /// Optional bound local `sockaddr_in` bytes (`16` bytes).
    pub bound_addr: Option<[u8; BSD_SOCKADDR_IN_SIZE]>,
    /// Whether `Listen` was called on this stream socket.
    pub listening: bool,
    /// Whether this socket was created via `SocketExempt` (cmd 3).
    pub exempt: bool,
    /// Shutdown bitmask (`bit 0 = read`, `bit 1 = write`).
    pub shutdown_mask: u8,
    /// Stored local socket options.
    pub opts: OfflineSockOpts,
}

// Duplicates share the event counter and file status flags (Vibeden bsd.cpp).
#[derive(Debug, Clone, viberden_state::SaveState)]
enum Descriptor {
    Socket(OfflineSocket),
    Event(Arc<Mutex<EventFd>>),
}

#[derive(Debug, viberden_state::SaveState)]
struct EventFd {
    counter: u64,
    semaphore: bool,
    nonblocking: bool,
}

impl EventFd {
    const MAX: u64 = u64::MAX - 1;
    fn ready(&self) -> u16 {
        u16::from(self.counter != 0) | (u16::from(self.counter < Self::MAX) << 2)
    }
    fn io(&mut self, req: &IpcRequest<'_>) -> IpcResponse {
        let mut resp = bsd_ret_errno(8, BsdErrno::Success);
        if req.cmd_id == 24 {
            let Some(bytes) = req.auto_in(0).first_chunk::<8>() else {
                return bsd_ret_errno(-1, BsdErrno::Inval);
            };
            let n = u64::from_le_bytes(*bytes);
            if n == u64::MAX {
                return bsd_ret_errno(-1, BsdErrno::Inval);
            }
            let Some(sum) = self.counter.checked_add(n).filter(|&sum| sum <= Self::MAX) else {
                return self.blocked();
            };
            self.counter = sum;
        } else {
            if req.auto_out_cap(0) < 8 {
                return bsd_ret_errno(-1, BsdErrno::Inval);
            }
            if self.counter == 0 {
                return self.blocked();
            }
            let n = if self.semaphore { 1 } else { self.counter };
            self.counter = self.counter.saturating_sub(n);
            resp.push_auto_out(req, 0, n.to_le_bytes().to_vec());
        }
        resp
    }
    fn blocked(&self) -> IpcResponse {
        if self.nonblocking {
            bsd_ret_errno(-1, BsdErrno::Again)
        } else {
            IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
        }
    }
}

/// Per-session offline BSD descriptor table shared across `bsd:u` / `bsd:s` sessions.
#[derive(Debug, Clone, viberden_state::SaveState)]
pub struct BsdState {
    /// Whether `RegisterClient` has been called at least once.
    pub client_registered: bool,
    /// Whether `StartMonitoring` has been called at least once.
    pub monitoring_started: bool,
    offline_rejections: u64,
    infinite_timeout_immediate_returns: u64,
    slots: Vec<Option<Descriptor>>,
}

impl Default for BsdState {
    fn default() -> Self {
        Self::new()
    }
}

impl BsdState {
    /// Creates a fresh empty offline [`BsdState`] with `MAX_BSD_FDS` free descriptor slots.
    #[must_use]
    pub fn new() -> Self {
        Self {
            client_registered: false,
            monitoring_started: false,
            offline_rejections: 0,
            infinite_timeout_immediate_returns: 0,
            slots: vec![None; MAX_BSD_FDS],
        }
    }

    /// Returns the number of deterministic offline/unconnected socket rejections returned so far.
    #[must_use]
    pub const fn offline_rejections(&self) -> u64 {
        self.offline_rejections
    }

    /// Returns the number of offline `Select`/`Poll` calls with an infinite timeout that returned
    /// immediately with zero ready descriptors.
    #[must_use]
    pub const fn infinite_timeout_immediate_returns(&self) -> u64 {
        self.infinite_timeout_immediate_returns
    }

    /// Returns the number of currently open offline socket descriptors.
    #[must_use]
    pub fn open_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    /// Looks up an open descriptor by `fd`.
    #[must_use]
    pub fn get(&self, fd: i32) -> Option<&OfflineSocket> {
        let idx = usize::try_from(fd).ok()?;
        let Descriptor::Socket(sock) = self.slots.get(idx)?.as_ref()? else {
            return None;
        };
        Some(sock)
    }
    fn descriptor(&self, fd: i32) -> Option<&Descriptor> {
        self.slots.get(usize::try_from(fd).ok()?)?.as_ref()
    }

    fn has_event_fd_below(&self, limit: usize) -> bool {
        self.slots
            .iter()
            .take(limit)
            .any(|slot| matches!(slot, Some(Descriptor::Event(_))))
    }

    fn get_mut(&mut self, fd: i32) -> Option<&mut OfflineSocket> {
        let idx = usize::try_from(fd).ok()?;
        let Descriptor::Socket(sock) = self.slots.get_mut(idx)?.as_mut()? else {
            return None;
        };
        Some(sock)
    }

    fn alloc_slot(&mut self, sock: Descriptor) -> Result<i32, BsdErrno> {
        let Some((idx, slot)) = self.slots.iter_mut().enumerate().find(|(_, s)| s.is_none()) else {
            return Err(BsdErrno::Mfile);
        };
        let Ok(fd) = i32::try_from(idx) else {
            return Err(BsdErrno::Mfile);
        };
        *slot = Some(sock);
        Ok(fd)
    }

    fn close_fd(&mut self, fd: i32) -> BsdErrno {
        let Ok(idx) = usize::try_from(fd) else {
            return BsdErrno::Badf;
        };
        let Some(slot) = self.slots.get_mut(idx) else {
            return BsdErrno::Badf;
        };
        if slot.take().is_some() {
            BsdErrno::Success
        } else {
            BsdErrno::Badf
        }
    }
}

/// Maximum wait slice (ms) for an unready `bsd` `Poll`/`Select` watching a local `EventFd`.
const BSD_POLL_EVENTFD_SLICE_MS: u64 = 5;
/// Maximum wait slice (ms) for an unready offline `bsd` `Poll`/`Select` with no `EventFd`.
const BSD_POLL_OFFLINE_SLICE_MS: u64 = 25;

fn apply_bsd_poll_delay(ctx: &mut IpcContext<'_>, delay_ms: u64) {
    if delay_ms == 0 {
        return;
    }
    let delay_ticks = u64::from(ctx.cntfrq_hz())
        .saturating_mul(delay_ms)
        .checked_div(1_000)
        .unwrap_or(0)
        .max(1);
    ctx.delay_reply_until(ctx.system_tick().saturating_add(delay_ticks));
}

/// Horizon OS `bsd:u` / `bsd:s` service handler (`#![forbid(unsafe_code)]`).
#[derive(Debug, viberden_state::SaveState)]
pub struct BsdService {
    service_name: &'static str,
    is_user: bool,
    state: Arc<Mutex<BsdState>>,
}

impl BsdService {
    /// Creates a new `bsd:u` (`is_user = true`) or `bsd:s` (`is_user = false`) handler sharing `state`.
    #[must_use]
    pub const fn new(
        service_name: &'static str,
        is_user: bool,
        state: Arc<Mutex<BsdState>>,
    ) -> Self {
        Self {
            service_name,
            is_user,
            state,
        }
    }

    fn handle_socket(&self, req: &IpcRequest<'_>, exempt: bool) -> IpcResponse {
        let (Some(domain), Some(socket_type), Some(protocol)) = (
            read_u32_le(req.raw_in, 0),
            read_u32_le(req.raw_in, 4),
            read_u32_le(req.raw_in, 8),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if domain != BSD_AF_INET {
            return bsd_ret_errno(-1, BsdErrno::AfNoSupport);
        }
        if socket_type != BSD_SOCK_STREAM && socket_type != BSD_SOCK_DGRAM {
            return bsd_ret_errno(-1, BsdErrno::Inval);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let sock = OfflineSocket {
            domain,
            socket_type,
            protocol,
            non_blocking: false,
            bound_addr: None,
            listening: false,
            exempt,
            shutdown_mask: 0,
            opts: OfflineSockOpts::default(),
        };
        match guard.alloc_slot(Descriptor::Socket(sock)) {
            Ok(fd) => bsd_ret_errno(fd, BsdErrno::Success),
            Err(errno) => bsd_ret_errno(-1, errno),
        }
    }

    fn handle_select(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let (resp, delay_ms) = self.handle_select_inner(req);
        apply_bsd_poll_delay(ctx, delay_ms);
        resp
    }

    fn handle_select_inner(&self, req: &IpcRequest<'_>) -> (IpcResponse, u64) {
        let (Some(nfds), Some(sec), Some(usec), Some(&timeout_is_null)) = (
            read_i32_le(req.raw_in, 0),
            read_i64_le(req.raw_in, 8),
            read_i64_le(req.raw_in, 16),
            req.raw_in.get(24),
        ) else {
            return (IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE), 0);
        };
        let Ok(nfds_usize) = usize::try_from(nfds) else {
            return (bsd_ret_errno(-1, BsdErrno::Inval), 0);
        };
        if nfds_usize > MAX_BSD_FDS {
            return (bsd_ret_errno(-1, BsdErrno::Inval), 0);
        }
        let is_infinite_timeout = timeout_is_null != 0;
        if !is_infinite_timeout && (sec < 0 || !(0..1_000_000).contains(&usec)) {
            return (bsd_ret_errno(-1, BsdErrno::Inval), 0);
        }
        let Ok(mut guard) = self.state.lock() else {
            return (IpcResponse::err(ResultCode::KERNEL_INVALID_STATE), 0);
        };
        if is_infinite_timeout {
            guard.infinite_timeout_immediate_returns =
                guard.infinite_timeout_immediate_returns.saturating_add(1);
        }
        let has_event_fd = guard.has_event_fd_below(nfds_usize);
        drop(guard);
        let timeout_ms = if is_infinite_timeout {
            u64::MAX
        } else {
            let sec_ms = u64::try_from(sec).unwrap_or(0).saturating_mul(1_000);
            let usec_ms = u64::try_from(usec).unwrap_or(0).div_ceil(1_000);
            sec_ms.saturating_add(usec_ms)
        };
        let cap_ms = if has_event_fd {
            BSD_POLL_EVENTFD_SLICE_MS
        } else {
            BSD_POLL_OFFLINE_SLICE_MS
        };
        let delay_ms = timeout_ms.min(cap_ms);
        // Bound each output fd_set bitmap to `MAX_BSD_FDS / 8` (16 bytes, matching
        // `Vibeden bsd.cpp:871-872, 925`) so a guest-controlled Buffer B length cannot OOM the host.
        let max_fd_set_bytes = MAX_BSD_FDS / 8;
        let mut resp = bsd_ret_errno(0, BsdErrno::Success);
        for idx in 0..3 {
            let len = req.auto_out_cap(idx);
            resp.push_auto_out(req, idx, vec![0_u8; len.min(max_fd_set_bytes)]);
        }
        (resp, delay_ms)
    }

    fn handle_poll(&self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        let (resp, delay_ms) = self.handle_poll_inner(req);
        apply_bsd_poll_delay(ctx, delay_ms);
        resp
    }

    fn handle_poll_inner(&self, req: &IpcRequest<'_>) -> (IpcResponse, u64) {
        let (Some(nfds), Some(timeout)) = (read_i32_le(req.raw_in, 0), read_i32_le(req.raw_in, 4))
        else {
            return (IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE), 0);
        };
        let Ok(nfds_usize) = usize::try_from(nfds) else {
            return (bsd_ret_errno(-1, BsdErrno::Inval), 0);
        };
        if nfds_usize > MAX_BSD_FDS {
            return (bsd_ret_errno(-1, BsdErrno::Inval), 0);
        }
        let is_infinite_timeout = timeout < 0;
        let timeout_ms = if is_infinite_timeout {
            u64::MAX
        } else {
            u64::try_from(timeout).unwrap_or(0)
        };
        if nfds_usize == 0 {
            if is_infinite_timeout {
                let Ok(mut guard) = self.state.lock() else {
                    return (IpcResponse::err(ResultCode::KERNEL_INVALID_STATE), 0);
                };
                guard.infinite_timeout_immediate_returns =
                    guard.infinite_timeout_immediate_returns.saturating_add(1);
            }
            return (
                bsd_ret_errno(0, BsdErrno::Success),
                timeout_ms.min(BSD_POLL_OFFLINE_SLICE_MS),
            );
        }
        let needed_bytes = nfds_usize.saturating_mul(BSD_POLLFD_SIZE);
        let in_buf = req.auto_in(0);
        let out_cap = req.auto_out_cap(0);
        if in_buf.len() < needed_bytes || out_cap < needed_bytes {
            return (bsd_ret_errno(-1, BsdErrno::Inval), 0);
        }
        let Ok(mut guard) = self.state.lock() else {
            return (IpcResponse::err(ResultCode::KERNEL_INVALID_STATE), 0);
        };
        let mut out = vec![0_u8; needed_bytes];
        let mut ready_count: i32 = 0;
        let mut has_event_fd = false;
        for idx in 0..nfds_usize {
            let off = idx.saturating_mul(BSD_POLLFD_SIZE);
            let fd = read_i32_le(in_buf, off).unwrap_or(0);
            let events_end = off.saturating_add(6);
            if let (Some(src), Some(dst)) =
                (in_buf.get(off..events_end), out.get_mut(off..events_end))
            {
                dst.copy_from_slice(src);
            }
            let revents = match guard.descriptor(fd) {
                Some(Descriptor::Event(event)) => {
                    has_event_fd = true;
                    let Ok(event) = event.lock() else {
                        return (IpcResponse::err(ResultCode::KERNEL_INVALID_STATE), 0);
                    };
                    let requested = read_u32_le(in_buf, off.saturating_add(4)).unwrap_or(0);
                    event.ready() & u16::try_from(requested & 0xFFFF).unwrap_or(0)
                }
                Some(Descriptor::Socket(_)) => 0,
                None if fd < 0 => 0,
                None => BSD_POLLNVAL,
            };
            if revents != 0 {
                ready_count = ready_count.saturating_add(1);
            }
            if let Some(rev_dst) = out.get_mut(events_end..off.saturating_add(BSD_POLLFD_SIZE)) {
                rev_dst.copy_from_slice(&revents.to_le_bytes());
            }
        }
        if ready_count == 0 && is_infinite_timeout {
            guard.infinite_timeout_immediate_returns =
                guard.infinite_timeout_immediate_returns.saturating_add(1);
        }
        let delay_ms = if ready_count == 0 {
            let cap_ms = if has_event_fd {
                BSD_POLL_EVENTFD_SLICE_MS
            } else {
                BSD_POLL_OFFLINE_SLICE_MS
            };
            timeout_ms.min(cap_ms)
        } else {
            0
        };
        let mut resp = bsd_ret_errno(ready_count, BsdErrno::Success);
        resp.push_auto_out(req, 0, out);
        (resp, delay_ms)
    }

    fn handle_bind(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(fd) = read_i32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let addr_buf = req.auto_in(0);
        let Some(raw_addr) = addr_buf.get(..BSD_SOCKADDR_IN_SIZE) else {
            return bsd_ret_errno(-1, BsdErrno::Inval);
        };
        let mut addr_arr = [0_u8; BSD_SOCKADDR_IN_SIZE];
        addr_arr.copy_from_slice(raw_addr);
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(sock) = guard.get_mut(fd) else {
            return bsd_ret_errno(-1, BsdErrno::Badf);
        };
        sock.bound_addr = Some(addr_arr);
        bsd_ret_errno(0, BsdErrno::Success)
    }

    fn handle_get_sock_name(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(fd) = read_i32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(sock) = guard.get(fd) else {
            return bsd_ret_errno_len(-1, BsdErrno::Badf, 0);
        };
        let addr = sock.bound_addr.unwrap_or_else(|| {
            let mut empty = [0_u8; BSD_SOCKADDR_IN_SIZE];
            empty[0] = 16; // sa_len
            empty[1] = 2; // AF_INET
            empty
        });
        let out_cap = req.auto_out_cap(0);
        let write_len = out_cap.min(addr.len());
        let mut resp =
            bsd_ret_errno_len(0, BsdErrno::Success, u32::try_from(write_len).unwrap_or(0));
        if write_len != 0
            && let Some(slice) = addr.get(..write_len)
        {
            let mut out = slice.to_vec();
            if let Some(first) = out.first_mut() {
                *first = u8::try_from(write_len).unwrap_or(16);
            }
            resp.push_auto_out(req, 0, out);
        }
        resp
    }

    fn handle_get_sock_opt(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(fd), Some(level), Some(optname)) = (
            read_i32_le(req.raw_in, 0),
            read_u32_le(req.raw_in, 4),
            read_u32_le(req.raw_in, 8),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(sock) = guard.get(fd) else {
            return bsd_ret_errno_len(-1, BsdErrno::Badf, 0);
        };
        let val_bytes = match read_sock_opt_bytes(sock, level, optname) {
            Ok(bytes) => bytes,
            Err(errno) => return bsd_ret_errno_len(-1, errno, 0),
        };
        let out_cap = req.auto_out_cap(0);
        let write_len = out_cap.min(val_bytes.len());
        let mut resp =
            bsd_ret_errno_len(0, BsdErrno::Success, u32::try_from(write_len).unwrap_or(0));
        if write_len != 0
            && let Some(slice) = val_bytes.get(..write_len)
        {
            resp.push_auto_out(req, 0, slice.to_vec());
        }
        resp
    }

    fn handle_set_sock_opt(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(fd), Some(level), Some(optname)) = (
            read_i32_le(req.raw_in, 0),
            read_u32_le(req.raw_in, 4),
            read_u32_le(req.raw_in, 8),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(sock) = guard.get_mut(fd) else {
            return bsd_ret_errno(-1, BsdErrno::Badf);
        };
        let optval = req.auto_in(0);
        match write_sock_opt_bytes(sock, level, optname, optval) {
            Ok(()) => bsd_ret_errno(0, BsdErrno::Success),
            Err(errno) => bsd_ret_errno(-1, errno),
        }
    }

    fn handle_fcntl(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(fd), Some(cmd), Some(arg)) = (
            read_i32_le(req.raw_in, 0),
            read_i32_le(req.raw_in, 4),
            read_i32_le(req.raw_in, 8),
        ) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let mut event_guard;
        let flags_ref = if let Some(Descriptor::Event(event)) = guard.descriptor(fd) {
            let Ok(locked) = event.lock() else {
                return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
            };
            event_guard = locked;
            &mut event_guard.nonblocking
        } else if let Some(sock) = guard.get_mut(fd) {
            &mut sock.non_blocking
        } else {
            return bsd_ret_errno(-1, BsdErrno::Badf);
        };
        match cmd {
            BSD_F_GETFL => {
                let flags = if *flags_ref { BSD_O_NONBLOCK } else { 0 };
                bsd_ret_errno(flags, BsdErrno::Success)
            }
            BSD_F_SETFL => {
                *flags_ref = (arg & BSD_O_NONBLOCK) != 0;
                bsd_ret_errno(0, BsdErrno::Success)
            }
            _ => bsd_ret_errno(-1, BsdErrno::OpNotSupp),
        }
    }

    fn handle_shutdown(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let (Some(fd), Some(how)) = (read_i32_le(req.raw_in, 0), read_i32_le(req.raw_in, 4)) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if !(0..=2).contains(&how) {
            return bsd_ret_errno(-1, BsdErrno::Inval);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(sock) = guard.get_mut(fd) else {
            return bsd_ret_errno(-1, BsdErrno::Badf);
        };
        if how == 0 || how == 2 {
            sock.shutdown_mask |= 1;
        }
        if how == 1 || how == 2 {
            sock.shutdown_mask |= 2;
        }
        bsd_ret_errno(0, BsdErrno::Success)
    }

    fn handle_duplicate_socket(&self, req: &IpcRequest<'_>) -> IpcResponse {
        let Some(fd) = read_i32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        if self.is_user {
            return bsd_ret_errno(0, BsdErrno::Inval);
        }
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let Some(cloned) = guard.descriptor(fd).cloned() else {
            return bsd_ret_errno(-1, BsdErrno::Badf);
        };
        match guard.alloc_slot(cloned) {
            Ok(new_fd) => bsd_ret_errno(new_fd, BsdErrno::Success),
            Err(errno) => bsd_ret_errno(-1, errno),
        }
    }

    fn handle_fd_offline_err(
        &self,
        req: &IpcRequest<'_>,
        min_raw_in: usize,
        offline_errno: BsdErrno,
        nonblock_errno: Option<BsdErrno>,
        with_len_word: bool,
    ) -> IpcResponse {
        if req.raw_in.len() < min_raw_in {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        }
        let Some(fd) = read_i32_le(req.raw_in, 0) else {
            return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
        };
        let Ok(mut guard) = self.state.lock() else {
            return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
        };
        let errno = match guard.get(fd) {
            Some(sock) => {
                let err = if sock.non_blocking
                    && let Some(nb) = nonblock_errno
                {
                    nb
                } else {
                    offline_errno
                };
                guard.offline_rejections = guard.offline_rejections.saturating_add(1);
                err
            }
            None => BsdErrno::Badf,
        };
        if with_len_word {
            bsd_ret_errno_len(-1, errno, 0)
        } else {
            bsd_ret_errno(-1, errno)
        }
    }
}

impl ServiceHandler for BsdService {
    crate::ipc::saved_service!(BsdService);

    fn service_name(&self) -> &'static str {
        self.service_name
    }

    fn interface_name(&self) -> &'static str {
        "bsd::IClient"
    }

    fn command_table(&self) -> &'static [ServiceCmdMeta] {
        BSD_CLIENT_COMMANDS
    }

    fn handle_request(&mut self, ctx: &mut IpcContext<'_>, req: &IpcRequest<'_>) -> IpcResponse {
        match req.cmd_id {
            0 | 36 => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.client_registered = true;
                }
                IpcResponse::ok_raw((BsdErrno::Success as u32).to_le_bytes().to_vec())
            }
            1 => {
                if let Ok(mut guard) = self.state.lock() {
                    guard.monitoring_started = true;
                }
                IpcResponse::ok()
            }
            2 => self.handle_socket(req, false),
            3 => self.handle_socket(req, true),
            5 => self.handle_select(ctx, req),
            6 => self.handle_poll(ctx, req),
            8 => {
                self.handle_fd_offline_err(req, 8, BsdErrno::NotConn, Some(BsdErrno::Again), false)
            }
            9 => self.handle_fd_offline_err(req, 8, BsdErrno::NotConn, Some(BsdErrno::Again), true),
            10 => self.handle_fd_offline_err(req, 8, BsdErrno::NotConn, None, false),
            11 => self.handle_fd_offline_err(req, 8, BsdErrno::NetDown, None, false),
            12 => self.handle_fd_offline_err(req, 4, BsdErrno::Inval, Some(BsdErrno::Again), true),
            13 => self.handle_bind(req),
            14 => self.handle_fd_offline_err(req, 4, BsdErrno::NetDown, None, false),
            15 => self.handle_fd_offline_err(req, 4, BsdErrno::NotConn, None, true),
            16 => self.handle_get_sock_name(req),
            17 => self.handle_get_sock_opt(req),
            18 => {
                let (Some(fd), Some(_backlog)) =
                    (read_i32_le(req.raw_in, 0), read_i32_le(req.raw_in, 4))
                else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                match guard.get_mut(fd) {
                    Some(sock) if sock.socket_type == BSD_SOCK_STREAM => {
                        sock.listening = true;
                        bsd_ret_errno(0, BsdErrno::Success)
                    }
                    Some(_) => bsd_ret_errno(-1, BsdErrno::OpNotSupp),
                    None => bsd_ret_errno(-1, BsdErrno::Badf),
                }
            }
            20 => self.handle_fcntl(req),
            21 => self.handle_set_sock_opt(req),
            22 => self.handle_shutdown(req),
            24 | 25 => {
                let Ok(guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                if let Some(Descriptor::Event(event)) =
                    read_i32_le(req.raw_in, 0).and_then(|fd| guard.descriptor(fd))
                {
                    let Ok(mut event) = event.lock() else {
                        return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                    };
                    return event.io(req);
                }
                drop(guard);
                self.handle_fd_offline_err(req, 4, BsdErrno::NotConn, None, false)
            }
            31 => {
                // Flags precede the aligned initial value, not the POSIX argument order.
                let (Some(flags), Some(bytes)) = (
                    read_u32_le(req.raw_in, 0),
                    req.raw_in.get(8..16).and_then(|v| v.first_chunk::<8>()),
                ) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let counter = u64::from_le_bytes(*bytes);
                // Vibeden EventFdImpl ignores unknown flag bits. Rejecting them
                // breaks callers that also request descriptor-local flags.
                if counter == u64::MAX {
                    return bsd_ret_errno(-1, BsdErrno::Inval);
                }
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let event = EventFd {
                    counter,
                    semaphore: flags & 1 != 0,
                    nonblocking: flags & 4 != 0,
                };
                match guard.alloc_slot(Descriptor::Event(Arc::new(Mutex::new(event)))) {
                    Ok(fd) => bsd_ret_errno(fd, BsdErrno::Success),
                    Err(errno) => bsd_ret_errno(-1, errno),
                }
            }
            26 => {
                let Some(fd) = read_i32_le(req.raw_in, 0) else {
                    return IpcResponse::err(ResultCode::CMIF_INVALID_IN_RAW_SIZE);
                };
                let Ok(mut guard) = self.state.lock() else {
                    return IpcResponse::err(ResultCode::KERNEL_INVALID_STATE);
                };
                let errno = guard.close_fd(fd);
                bsd_ret_errno(if errno == BsdErrno::Success { 0 } else { -1 }, errno)
            }
            27 => self.handle_duplicate_socket(req),
            _ => {
                ctx.record_unimplemented(self.interface_name(), req.cmd_id, req);
                IpcResponse::err(ResultCode::KERNEL_NOT_IMPLEMENTED)
            }
        }
    }
}

fn bsd_ret_errno(ret: i32, errno: BsdErrno) -> IpcResponse {
    let mut raw = Vec::with_capacity(8);
    raw.extend_from_slice(&ret.to_le_bytes());
    raw.extend_from_slice(&(errno as u32).to_le_bytes());
    IpcResponse::ok_raw(raw)
}

fn bsd_ret_errno_len(ret: i32, errno: BsdErrno, len: u32) -> IpcResponse {
    let mut raw = Vec::with_capacity(12);
    raw.extend_from_slice(&ret.to_le_bytes());
    raw.extend_from_slice(&(errno as u32).to_le_bytes());
    raw.extend_from_slice(&len.to_le_bytes());
    IpcResponse::ok_raw(raw)
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    let end = offset.checked_add(4)?;
    let arr: [u8; 4] = bytes.get(offset..end)?.try_into().ok()?;
    Some(i32::from_le_bytes(arr))
}

fn read_i64_le(bytes: &[u8], offset: usize) -> Option<i64> {
    let end = offset.checked_add(8)?;
    let arr: [u8; 8] = bytes.get(offset..end)?.try_into().ok()?;
    Some(i64::from_le_bytes(arr))
}

fn write_sock_opt_bytes(
    sock: &mut OfflineSocket,
    level: u32,
    optname: u32,
    optval: &[u8],
) -> Result<(), BsdErrno> {
    match (level, optname) {
        (BSD_IPPROTO_TCP, BSD_TCP_NODELAY) => {
            if sock.socket_type != BSD_SOCK_STREAM {
                return Err(BsdErrno::OpNotSupp);
            }
            let val = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)?;
            sock.opts.tcp_nodelay = val != 0;
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_REUSEADDR) => {
            sock.opts.reuse_addr = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)? != 0;
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_KEEPALIVE) => {
            sock.opts.keep_alive = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)? != 0;
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_BROADCAST) => {
            sock.opts.broadcast = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)? != 0;
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_NOSIGPIPE) => {
            sock.opts.no_sigpipe = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)? != 0;
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_SNDBUF) => {
            sock.opts.snd_buf = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)?;
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_RCVBUF) => {
            sock.opts.rcv_buf = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)?;
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_LINGER) => {
            let onoff = read_u32_le(optval, 0).ok_or(BsdErrno::Inval)?;
            let linger = read_u32_le(optval, 4).ok_or(BsdErrno::Inval)?;
            sock.opts.linger = (onoff, linger);
            Ok(())
        }
        (BSD_SOL_SOCKET, BSD_SO_SNDTIMEO) => store_timeo(&mut sock.opts.snd_timeo, optval),
        (BSD_SOL_SOCKET, BSD_SO_RCVTIMEO) => store_timeo(&mut sock.opts.rcv_timeo, optval),
        _ => Err(BsdErrno::NoProtoOpt),
    }
}

fn store_timeo(slot: &mut ([u8; 16], usize), optval: &[u8]) -> Result<(), BsdErrno> {
    if optval.len() < 8 {
        return Err(BsdErrno::Inval);
    }
    let copy_len = optval.len().min(16);
    let mut buf = [0_u8; 16];
    if let (Some(src), Some(dst)) = (optval.get(..copy_len), buf.get_mut(..copy_len)) {
        dst.copy_from_slice(src);
    }
    if copy_len == buf.len()
        && let ([sec, usec], _) = buf.as_chunks::<8>()
        && (i64::from_le_bytes(*sec) < 0 || !(0..1_000_000).contains(&i64::from_le_bytes(*usec)))
    {
        return Err(BsdErrno::Dom);
    }
    *slot = (buf, copy_len);
    Ok(())
}

fn read_sock_opt_bytes(
    sock: &OfflineSocket,
    level: u32,
    optname: u32,
) -> Result<Vec<u8>, BsdErrno> {
    match (level, optname) {
        (BSD_IPPROTO_TCP, BSD_TCP_NODELAY) => {
            if sock.socket_type != BSD_SOCK_STREAM {
                return Err(BsdErrno::OpNotSupp);
            }
            Ok(u32::from(sock.opts.tcp_nodelay).to_le_bytes().to_vec())
        }
        (BSD_SOL_SOCKET, BSD_SO_REUSEADDR) => {
            Ok(u32::from(sock.opts.reuse_addr).to_le_bytes().to_vec())
        }
        (BSD_SOL_SOCKET, BSD_SO_KEEPALIVE) => {
            Ok(u32::from(sock.opts.keep_alive).to_le_bytes().to_vec())
        }
        (BSD_SOL_SOCKET, BSD_SO_BROADCAST) => {
            Ok(u32::from(sock.opts.broadcast).to_le_bytes().to_vec())
        }
        (BSD_SOL_SOCKET, BSD_SO_NOSIGPIPE) => {
            Ok(u32::from(sock.opts.no_sigpipe).to_le_bytes().to_vec())
        }
        (BSD_SOL_SOCKET, BSD_SO_SNDBUF) => Ok(sock.opts.snd_buf.to_le_bytes().to_vec()),
        (BSD_SOL_SOCKET, BSD_SO_RCVBUF) => Ok(sock.opts.rcv_buf.to_le_bytes().to_vec()),
        (BSD_SOL_SOCKET, BSD_SO_LINGER) => {
            let mut out = Vec::with_capacity(8);
            out.extend_from_slice(&sock.opts.linger.0.to_le_bytes());
            out.extend_from_slice(&sock.opts.linger.1.to_le_bytes());
            Ok(out)
        }
        (BSD_SOL_SOCKET, BSD_SO_SNDTIMEO) => {
            let (buf, len) = sock.opts.snd_timeo;
            Ok(buf.get(..len).unwrap_or(&[]).to_vec())
        }
        (BSD_SOL_SOCKET, BSD_SO_RCVTIMEO) => {
            let (buf, len) = sock.opts.rcv_timeo;
            Ok(buf.get(..len).unwrap_or(&[]).to_vec())
        }
        (BSD_SOL_SOCKET, BSD_SO_ERROR) => Ok(0_u32.to_le_bytes().to_vec()),
        (BSD_SOL_SOCKET, BSD_SO_TYPE) => Ok(sock.socket_type.to_le_bytes().to_vec()),
        _ => Err(BsdErrno::NoProtoOpt),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use viberden_hw_spec::PlatformFacts;

    use super::{
        BSD_AF_INET, BSD_CLIENT_COMMANDS, BSD_F_GETFL, BSD_F_SETFL, BSD_O_NONBLOCK, BSD_SOCK_DGRAM,
        BSD_SOCK_STREAM, BSD_SOCKADDR_IN_SIZE, BsdErrno, BsdService, BsdState, MAX_BSD_FDS,
    };
    use crate::ipc::ServiceHandler;
    use crate::result::ResultCode;
    use crate::services::test_harness::make_kernel;

    struct BsdCallResult {
        result: ResultCode,
        raw_out: Vec<u8>,
        out_buffers_b: Vec<Vec<u8>>,
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test helper bridging IpcRouter CMIF request/response"
    )]
    fn call_session(
        router: &mut crate::ipc::IpcRouter,
        kernel: &mut crate::svc::KernelState,
        caller: viberden_types::KernelObjectHandle,
        sess: viberden_types::KernelObjectHandle,
        mem: &mut crate::services::test_harness::MockGuestMem,
        cmd_id: u32,
        raw_in: &[u8],
        buffers_a: &[&[u8]],
        buffer_b_lens: &[usize],
    ) -> BsdCallResult {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::{BUF_A0_VA, BUF_B0_VA, build_cmif_req, send_cmif};

        let mut a_descs = Vec::new();
        for (i, buf) in buffers_a.iter().enumerate() {
            let va = BUF_A0_VA.saturating_add(u64::try_from(i).unwrap().saturating_mul(0x100));
            mem.write_raw(va, buf);
            a_descs.push(BufferDescriptorABW {
                size: u64::try_from(buf.len()).unwrap(),
                address: va,
                flags: 0,
            });
        }
        let mut b_descs = Vec::new();
        for (i, &len) in buffer_b_lens.iter().enumerate() {
            let va = BUF_B0_VA.saturating_add(u64::try_from(i).unwrap().saturating_mul(0x100));
            mem.write_raw(va, &vec![0xAA_u8; len]);
            b_descs.push(BufferDescriptorABW {
                size: u64::try_from(len).unwrap(),
                address: va,
                flags: 0,
            });
        }
        let req = build_cmif_req(false, &[], &[], &a_descs, &b_descs, &[], cmd_id, raw_in);
        let resp = send_cmif(router, kernel, caller, sess, mem, &req);
        let mut out_b = Vec::new();
        for (i, &len) in buffer_b_lens.iter().enumerate() {
            let va = BUF_B0_VA.saturating_add(u64::try_from(i).unwrap().saturating_mul(0x100));
            out_b.push(mem.read_raw(va, len));
        }
        BsdCallResult {
            result: resp.result,
            raw_out: resp.raw_out,
            out_buffers_b: out_b,
        }
    }

    fn call(
        svc: &mut BsdService,
        cmd_id: u32,
        raw_in: &[u8],
        buffers_a: &[&[u8]],
        buffer_b_lens: &[usize],
    ) -> BsdCallResult {
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = crate::ipc::IpcRouter::new().unwrap();
        let name = svc.service_name();
        let is_user = svc.is_user;
        let state = Arc::clone(&svc.state);
        router
            .registry_mut()
            .register(name, move || {
                Box::new(BsdService::new(name, is_user, Arc::clone(&state)))
            })
            .unwrap();
        let (_gh, sess) =
            crate::services::test_harness::open_direct_session(&mut kernel, &mut router, name);
        let mut mem = crate::services::test_harness::MockGuestMem::new();
        call_session(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            cmd_id,
            raw_in,
            buffers_a,
            buffer_b_lens,
        )
    }

    fn parse_ret_errno(raw: &[u8]) -> (i32, u32) {
        (
            i32::from_le_bytes(raw[0..4].try_into().unwrap()),
            u32::from_le_bytes(raw[4..8].try_into().unwrap()),
        )
    }

    #[test]
    fn poll_reads_pollfds_from_x_and_writes_them_to_c() {
        // Ocarina's gRPC poller: an empty A next to the X pollfd list, a 0-byte B next to C.
        let state = Arc::new(Mutex::new(BsdState::default()));
        let fd = state
            .lock()
            .unwrap()
            .alloc_slot(super::Descriptor::Event(Arc::new(Mutex::new(
                super::EventFd {
                    counter: 1,
                    semaphore: false,
                    nonblocking: true,
                },
            ))))
            .unwrap();
        let svc = BsdService::new("bsd:u", true, Arc::clone(&state));
        let mut pollfd = fd.to_le_bytes().to_vec();
        pollfd.extend_from_slice(&1_u32.to_le_bytes()); // events = POLLIN, revents = 0
        let raw_in = [1_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat();
        let buffers_a = [Vec::new()];
        let buffers_x = [pollfd];
        let req = crate::ipc::IpcRequest {
            is_tipc: false,
            cmd_id: 6,
            caller_pid: None,
            raw_in: &raw_in,
            buffers_x: &buffers_x,
            buffers_a: &buffers_a,
            buffer_b_lens: &[0],
            buffer_c_lens: &[8],
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
        };
        let (resp, delay_ms) = svc.handle_poll_inner(&req);
        assert_eq!(delay_ms, 0);
        assert_eq!(parse_ret_errno(&resp.raw_out), (1, 0));
        assert_eq!(resp.out_buffers_b, [] as [(usize, std::vec::Vec<u8>); 0]);
        let [(0, out)] = resp.out_buffers_c.as_slice() else {
            panic!("pollfd list goes to C: {resp:?}")
        };
        assert_eq!(out[..6], buffers_x[0][..6]);
        assert_eq!(u16::from_le_bytes([out[6], out[7]]), 1);
    }

    #[test]
    fn bsd_register_monitor_socket_lifecycle_and_offline_errors() {
        let state = Arc::new(Mutex::new(BsdState::default()));
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));
        assert_eq!(bsd_u.service_name(), "bsd:u");
        assert_eq!(bsd_u.interface_name(), "bsd::IClient");
        assert_eq!(bsd_u.command_table().len(), BSD_CLIENT_COMMANDS.len());

        // RegisterClient (0 & 36) and StartMonitoring (1).
        let r0 = call(&mut bsd_u, 0, &[], &[], &[]);
        assert_eq!(r0.result, ResultCode::SUCCESS);
        assert_eq!(&r0.raw_out[..4], &0_u32.to_le_bytes());
        assert!(state.lock().unwrap().client_registered);
        let r1 = call(&mut bsd_u, 1, &0_u64.to_le_bytes(), &[], &[]);
        assert_eq!(r1.result, ResultCode::SUCCESS);
        assert!(state.lock().unwrap().monitoring_started);
        assert_eq!(
            call(&mut bsd_u, 36, &[], &[], &[]).result,
            ResultCode::SUCCESS
        );

        // Socket validation: truncated, bad domain, bad type, valid TCP & exempt UDP.
        assert_eq!(
            call(&mut bsd_u, 2, &[], &[], &[]).result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
        let mut bad_dom = Vec::new();
        bad_dom.extend_from_slice(&99_u32.to_le_bytes());
        bad_dom.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        bad_dom.extend_from_slice(&6_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 2, &bad_dom, &[], &[]).raw_out),
            (-1, BsdErrno::AfNoSupport as u32)
        );
        let mut bad_type = Vec::new();
        bad_type.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        bad_type.extend_from_slice(&99_u32.to_le_bytes());
        bad_type.extend_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 2, &bad_type, &[], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );

        let mut tcp_in = Vec::new();
        tcp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        tcp_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        tcp_in.extend_from_slice(&6_u32.to_le_bytes());
        let (fd0, e0) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        assert_eq!((fd0, e0), (0, BsdErrno::Success as u32));
        assert_eq!(state.lock().unwrap().open_count(), 1);
        assert!(!state.lock().unwrap().get(fd0).unwrap().exempt);
        assert_eq!(state.lock().unwrap().get(fd0).unwrap().shutdown_mask, 0);

        let mut udp_in = Vec::new();
        udp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        udp_in.extend_from_slice(&BSD_SOCK_DGRAM.to_le_bytes());
        udp_in.extend_from_slice(&17_u32.to_le_bytes());
        let (fd1, e1) = parse_ret_errno(&call(&mut bsd_u, 3, &udp_in, &[], &[]).raw_out);
        assert_eq!((fd1, e1), (1, BsdErrno::Success as u32));
        assert!(state.lock().unwrap().get(fd1).unwrap().exempt);
        assert_eq!(state.lock().unwrap().get(fd1).unwrap().shutdown_mask, 0);

        // Bind, GetSockName, GetPeerName, Connect (ENETDOWN), Listen, SetSockOpt, GetSockOpt.
        let mut addr = [0_u8; BSD_SOCKADDR_IN_SIZE];
        addr[0] = 16;
        addr[1] = 2;
        addr[2..4].copy_from_slice(&8080_u16.to_be_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 13, &fd0.to_le_bytes(), &[&addr], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        let gsn = call(&mut bsd_u, 16, &fd0.to_le_bytes(), &[], &[16]);
        assert_eq!(parse_ret_errno(&gsn.raw_out), (0, BsdErrno::Success as u32));
        assert_eq!(
            u32::from_le_bytes(gsn.raw_out[8..12].try_into().unwrap()),
            16
        );
        assert_eq!(gsn.out_buffers_b[0], addr);
        let gsn_unbound = call(&mut bsd_u, 16, &fd1.to_le_bytes(), &[], &[16]);
        assert_eq!(gsn_unbound.out_buffers_b[0][1], 2);

        let gpn = call(&mut bsd_u, 15, &fd0.to_le_bytes(), &[], &[16]);
        assert_eq!(
            parse_ret_errno(&gpn.raw_out),
            (-1, BsdErrno::NotConn as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 14, &fd0.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::NetDown as u32)
        );

        let mut listen_tcp = Vec::new();
        listen_tcp.extend_from_slice(&fd0.to_le_bytes());
        listen_tcp.extend_from_slice(&4_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 18, &listen_tcp, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        let mut listen_udp = Vec::new();
        listen_udp.extend_from_slice(&fd1.to_le_bytes());
        listen_udp.extend_from_slice(&4_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 18, &listen_udp, &[], &[]).raw_out),
            (-1, BsdErrno::OpNotSupp as u32)
        );

        let mut opt_in = Vec::new();
        opt_in.extend_from_slice(&fd0.to_le_bytes());
        opt_in.extend_from_slice(&0xFFFF_u32.to_le_bytes());
        opt_in.extend_from_slice(&4_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &opt_in, &[&1_u32.to_le_bytes()], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        let gso = call(&mut bsd_u, 17, &opt_in, &[], &[4]);
        assert_eq!(parse_ret_errno(&gso.raw_out), (0, BsdErrno::Success as u32));
        assert_eq!(gso.out_buffers_b[0], vec![1, 0, 0, 0]);
    }

    #[test]
    fn bsd_eventfd_shared_counter_and_poll() {
        let mut svc = BsdService::new("bsd:s", false, Arc::new(Mutex::new(BsdState::new())));
        let mut init = [0u8; 16];
        init[0] = 5 | 0x80; // Unknown flags must not invalidate the counter.
        init[8] = 2;
        let (fd, err) = parse_ret_errno(&call(&mut svc, 31, &init, &[], &[]).raw_out);
        assert_eq!((fd, err), (0, 0));
        let (dup, err) = parse_ret_errno(&call(&mut svc, 27, &fd.to_le_bytes(), &[], &[]).raw_out);
        assert_eq!((dup, err), (1, 0));
        for ready in [5, 5, 4] {
            let resp = call(
                &mut svc,
                6,
                &1u64.to_le_bytes(),
                &[&[0, 0, 0, 0, 5, 0, 0, 0]],
                &[8],
            );
            assert_eq!(resp.out_buffers_b[0][6], ready);
            let read = call(&mut svc, 25, &dup.to_le_bytes(), &[], &[8]);
            if ready == 5 {
                assert_eq!(read.out_buffers_b[0], 1u64.to_le_bytes());
            } else {
                assert_eq!(parse_ret_errno(&read.raw_out), (-1, BsdErrno::Again as u32));
            }
        }
        assert_eq!(
            parse_ret_errno(
                &call(&mut svc, 24, &fd.to_le_bytes(), &[&3u64.to_le_bytes()], &[]).raw_out
            ),
            (8, 0)
        );
        assert_eq!(
            call(&mut svc, 25, &dup.to_le_bytes(), &[], &[8]).out_buffers_b[0],
            1u64.to_le_bytes()
        );
    }

    #[test]
    fn bsd_fcntl_nonblock_io_shutdown_and_close() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));
        let mut tcp_in = Vec::new();
        tcp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        tcp_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        tcp_in.extend_from_slice(&6_u32.to_le_bytes());
        let (fd0, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);

        // Fcntl F_GETFL / F_SETFL toggles O_NONBLOCK -> Recv/RecvFrom/Accept return EAGAIN.
        let mut fcntl_get = Vec::new();
        fcntl_get.extend_from_slice(&fd0.to_le_bytes());
        fcntl_get.extend_from_slice(&BSD_F_GETFL.to_le_bytes());
        fcntl_get.extend_from_slice(&0_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl_get, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        let mut fcntl_set = Vec::new();
        fcntl_set.extend_from_slice(&fd0.to_le_bytes());
        fcntl_set.extend_from_slice(&BSD_F_SETFL.to_le_bytes());
        fcntl_set.extend_from_slice(&BSD_O_NONBLOCK.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl_set, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl_get, &[], &[]).raw_out),
            (BSD_O_NONBLOCK, BsdErrno::Success as u32)
        );
        let mut io_in = Vec::new();
        io_in.extend_from_slice(&fd0.to_le_bytes());
        io_in.extend_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 8, &io_in, &[], &[16]).raw_out),
            (-1, BsdErrno::Again as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 9, &io_in, &[], &[16, 16]).raw_out),
            (-1, BsdErrno::Again as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 10, &io_in, &[], &[]).raw_out),
            (-1, BsdErrno::NotConn as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 11, &io_in, &[], &[]).raw_out),
            (-1, BsdErrno::NetDown as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 12, &fd0.to_le_bytes(), &[], &[16]).raw_out),
            (-1, BsdErrno::Again as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 24, &fd0.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::NotConn as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 25, &fd0.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::NotConn as u32)
        );

        // Shutdown (how=2) and Close.
        let mut shut_in = Vec::new();
        shut_in.extend_from_slice(&fd0.to_le_bytes());
        shut_in.extend_from_slice(&2_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 22, &shut_in, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(state.lock().unwrap().get(fd0).unwrap().shutdown_mask, 3);
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 26, &fd0.to_le_bytes(), &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 26, &fd0.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );
    }

    #[test]
    fn bsd_select_poll_duplicate_capacity_and_error_edges() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));
        let mut bsd_s = BsdService::new("bsd:s", false, Arc::clone(&state));

        // Select valid & invalid inputs.
        let mut sel = vec![0_u8; 32];
        sel[0..4].copy_from_slice(&8_i32.to_le_bytes());
        sel[24] = 1; // timeout_is_null
        let sel_ok = call(&mut bsd_u, 5, &sel, &[], &[8, 8]);
        assert_eq!(
            parse_ret_errno(&sel_ok.raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(sel_ok.out_buffers_b.len(), 2);
        sel[0..4].copy_from_slice(&(-1_i32).to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 5, &sel, &[], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        sel[0..4].copy_from_slice(&1_i32.to_le_bytes());
        sel[24] = 0;
        sel[16..24].copy_from_slice(&1_000_000_i64.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 5, &sel, &[], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );

        // Poll valid (with buffers), short buffer, and negative nfds.
        let mut poll_ok = Vec::new();
        poll_ok.extend_from_slice(&2_i32.to_le_bytes());
        poll_ok.extend_from_slice(&0_i32.to_le_bytes());
        let mut poll_fds = vec![0_u8; 16];
        poll_fds[0..4].copy_from_slice(&(-1_i32).to_le_bytes());
        poll_fds[8..12].copy_from_slice(&(-2_i32).to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_ok, &[&poll_fds], &[16]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_ok, &[], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        let mut poll_bad = Vec::new();
        poll_bad.extend_from_slice(&(-1_i32).to_le_bytes());
        poll_bad.extend_from_slice(&0_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_bad, &[], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );

        // DuplicateSocket: bsd:u rejects with EINVAL; bsd:s duplicates valid fd and enforces MAX_BSD_FDS.
        let mut tcp_in = Vec::new();
        tcp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        tcp_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        tcp_in.extend_from_slice(&6_u32.to_le_bytes());
        let (fd0, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        let mut dup_in = vec![0_u8; 16];
        dup_in[0..4].copy_from_slice(&fd0.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 27, &dup_in, &[], &[]).raw_out),
            (0, BsdErrno::Inval as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_s, 27, &dup_in, &[], &[]).raw_out),
            (1, BsdErrno::Success as u32)
        );
        for _ in 2..MAX_BSD_FDS {
            let (fd, err) = parse_ret_errno(&call(&mut bsd_s, 2, &tcp_in, &[], &[]).raw_out);
            assert!(fd >= 0 && err == BsdErrno::Success as u32);
        }
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_s, 2, &tcp_in, &[], &[]).raw_out),
            (-1, BsdErrno::Mfile as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_s, 27, &dup_in, &[], &[]).raw_out),
            (-1, BsdErrno::Mfile as u32)
        );

        // Unknown command records unimplemented and returns KERNEL_NOT_IMPLEMENTED.
        assert_eq!(
            call(&mut bsd_u, 999, &[], &[], &[]).result,
            ResultCode::KERNEL_NOT_IMPLEMENTED
        );
    }

    #[test]
    fn bsd_boundary_ret_codes_and_setopt_coverage() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        assert_eq!(state.lock().unwrap().open_count(), 0);
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));

        let mut tcp_in = Vec::new();
        tcp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        tcp_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        tcp_in.extend_from_slice(&6_u32.to_le_bytes());
        let (fd0, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        let (_fd1, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        assert_eq!(state.lock().unwrap().open_count(), 2);

        // Select: nfds == 0, sec == 0, sec == 1, and timeout_is_null == 1 with negative sec/usec.
        let mut sel = vec![0_u8; 25];
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 5, &sel, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        sel[8..16].copy_from_slice(&1_i64.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 5, &sel, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        sel[8..16].copy_from_slice(&(-1_i64).to_le_bytes());
        sel[16..24].copy_from_slice(&(-1_i64).to_le_bytes());
        sel[24] = 1;
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 5, &sel, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );

        // Poll: nfds == 0 succeeds.
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &[0_u8; 8], &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );

        // Bind error return codes: missing addr, short addr, bad fd.
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 13, &fd0.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 13, &fd0.to_le_bytes(), &[&[0_u8; 4]], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        assert_eq!(
            parse_ret_errno(
                &call(&mut bsd_u, 13, &99_i32.to_le_bytes(), &[&[0_u8; 16]], &[]).raw_out
            ),
            (-1, BsdErrno::Badf as u32)
        );

        // GetSockName & GetSockOpt: bad fd returns -1, zero out_cap pushes no B buffer.
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 16, &99_i32.to_le_bytes(), &[], &[16]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );
        let gsn_empty = call(&mut bsd_u, 16, &fd0.to_le_bytes(), &[], &[]);
        assert_eq!(
            parse_ret_errno(&gsn_empty.raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(gsn_empty.out_buffers_b.len(), 0);

        let mut opt_bad = Vec::new();
        opt_bad.extend_from_slice(&99_i32.to_le_bytes());
        opt_bad.extend_from_slice(&0_u32.to_le_bytes());
        opt_bad.extend_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 17, &opt_bad, &[], &[4]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );
        let mut opt_ok = Vec::new();
        opt_ok.extend_from_slice(&fd0.to_le_bytes());
        opt_ok.extend_from_slice(&super::BSD_SOL_SOCKET.to_le_bytes());
        opt_ok.extend_from_slice(&super::BSD_SO_REUSEADDR.to_le_bytes());
        let sockopt_empty = call(&mut bsd_u, 17, &opt_ok, &[], &[]);
        assert_eq!(
            parse_ret_errno(&sockopt_empty.raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(sockopt_empty.out_buffers_b.len(), 0);

        // SetSockOpt (21): valid fd + payload, bad fd, truncated raw_in.
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &opt_ok, &[&1_u32.to_le_bytes()], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &opt_bad, &[], &[]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );
        assert_eq!(
            call(&mut bsd_u, 21, &[], &[], &[]).result,
            ResultCode::CMIF_INVALID_IN_RAW_SIZE
        );
    }

    #[test]
    fn bsd_boundary_ret_codes_fcntl_shutdown_and_recv() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));
        let mut bsd_s = BsdService::new("bsd:s", false, Arc::clone(&state));
        let mut tcp_in = Vec::new();
        tcp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        tcp_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        tcp_in.extend_from_slice(&6_u32.to_le_bytes());
        let (fd0, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        let (fd1, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);

        // Fcntl: clear non_blocking with arg=0, bad fd, unsupported cmd.
        let mut fcntl = Vec::new();
        fcntl.extend_from_slice(&fd0.to_le_bytes());
        fcntl.extend_from_slice(&BSD_F_SETFL.to_le_bytes());
        fcntl.extend_from_slice(&BSD_O_NONBLOCK.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        fcntl[8..12].copy_from_slice(&0_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        fcntl[4..8].copy_from_slice(&BSD_F_GETFL.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        fcntl[4..8].copy_from_slice(&99_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl, &[], &[]).raw_out),
            (-1, BsdErrno::OpNotSupp as u32)
        );
        fcntl[0..4].copy_from_slice(&99_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 20, &fcntl, &[], &[]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );

        // Shutdown: invalid how, bad fd, and exact shutdown_mask for how=0 vs how=1.
        let mut shut = [0_u8; 8];
        shut[0..4].copy_from_slice(&fd0.to_le_bytes());
        shut[4..8].copy_from_slice(&3_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 22, &shut, &[], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        shut[4..8].copy_from_slice(&0_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 22, &shut, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(state.lock().unwrap().get(fd0).unwrap().shutdown_mask, 1);
        shut[0..4].copy_from_slice(&fd1.to_le_bytes());
        shut[4..8].copy_from_slice(&1_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 22, &shut, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(state.lock().unwrap().get(fd1).unwrap().shutdown_mask, 2);
        shut[0..4].copy_from_slice(&99_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 22, &shut, &[], &[]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );

        // Listen on bad fd, DuplicateSocket on bad fd, and Recv with exact min_raw_in (8 bytes).
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 18, &[99, 0, 0, 0, 1, 0, 0, 0], &[], &[]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_s, 27, &99_i32.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );
        // Recv (cmd 8, min_raw_in = 8) with empty payload gets exact 8-byte CMIF raw_in (fd = 0).
        assert_eq!(fd0, 0);
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 8, &[], &[], &[]).raw_out),
            (-1, BsdErrno::NotConn as u32)
        );
    }

    #[test]
    fn bsd_poll_overwrites_revents_and_reports_pollnval_and_short_buffers() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));
        let mut tcp_in = Vec::new();
        tcp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        tcp_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        tcp_in.extend_from_slice(&6_u32.to_le_bytes());
        let (fd_open, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        let (fd_closed, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 26, &fd_closed.to_le_bytes(), &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );

        // 3 entries: open fd (stale revents 0x0005 -> cleared to 0), closed fd (-> POLLNVAL), negative fd (-> 0).
        let mut in_fds = Vec::with_capacity(24);
        for (fd, ev, stale_rev) in [
            (fd_open, 0x0001_u16, 0x0005_u16),
            (fd_closed, 0x0004_u16, 0x0001_u16),
            (-1_i32, 0x0001_u16, 0x00FF_u16),
        ] {
            in_fds.extend_from_slice(&fd.to_le_bytes());
            in_fds.extend_from_slice(&ev.to_le_bytes());
            in_fds.extend_from_slice(&stale_rev.to_le_bytes());
        }
        let mut poll_raw = Vec::new();
        poll_raw.extend_from_slice(&3_i32.to_le_bytes());
        poll_raw.extend_from_slice(&0_i32.to_le_bytes());

        // `call` pre-fills output buffer B with 0xAA sentinel bytes.
        let resp = call(&mut bsd_u, 6, &poll_raw, &[&in_fds], &[24]);
        assert_eq!(
            parse_ret_errno(&resp.raw_out),
            (1, BsdErrno::Success as u32)
        );
        let out = &resp.out_buffers_b[0];
        assert_eq!(out.len(), 24);
        assert_eq!(i32::from_le_bytes(out[0..4].try_into().unwrap()), fd_open);
        assert_eq!(u16::from_le_bytes(out[4..6].try_into().unwrap()), 0x0001);
        assert_eq!(u16::from_le_bytes(out[6..8].try_into().unwrap()), 0);
        assert_eq!(
            i32::from_le_bytes(out[8..12].try_into().unwrap()),
            fd_closed
        );
        assert_eq!(u16::from_le_bytes(out[12..14].try_into().unwrap()), 0x0004);
        assert_eq!(u16::from_le_bytes(out[14..16].try_into().unwrap()), 0x0020);
        assert_eq!(i32::from_le_bytes(out[16..20].try_into().unwrap()), -1);
        assert_eq!(u16::from_le_bytes(out[20..22].try_into().unwrap()), 0x0001);
        assert_eq!(u16::from_le_bytes(out[22..24].try_into().unwrap()), 0);

        // Oversized input/output buffers succeed, closed fd 0 reports POLLNVAL (not negative),
        // and nfds == MAX_BSD_FDS succeeds while MAX_BSD_FDS + 2 fails with EINVAL.
        let mut over_in = in_fds.clone();
        over_in.extend_from_slice(&[0_u8; 8]);
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_raw, &[&over_in], &[32]).raw_out),
            (1, BsdErrno::Success as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 26, &fd_open.to_le_bytes(), &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        let closed0_resp = call(&mut bsd_u, 6, &poll_raw, &[&in_fds], &[24]);
        assert_eq!(
            parse_ret_errno(&closed0_resp.raw_out),
            (2, BsdErrno::Success as u32)
        );
        assert_eq!(
            u16::from_le_bytes(closed0_resp.out_buffers_b[0][6..8].try_into().unwrap()),
            0x0020
        );
        let max_buf = vec![0xFF_u8; MAX_BSD_FDS * 8];
        let mut max_raw = Vec::new();
        max_raw.extend_from_slice(&i32::try_from(MAX_BSD_FDS).unwrap().to_le_bytes());
        max_raw.extend_from_slice(&0_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &max_raw, &[&max_buf], &[max_buf.len()]).raw_out),
            (0, BsdErrno::Success as u32)
        );

        // Short input buffer, short output buffer B, and nfds > MAX_BSD_FDS fail with EINVAL.
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_raw, &[&in_fds[..16]], &[24]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_raw, &[&in_fds], &[16]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        for extra in [1_i32, 2_i32] {
            let mut too_many = Vec::new();
            too_many
                .extend_from_slice(&(i32::try_from(MAX_BSD_FDS).unwrap() + extra).to_le_bytes());
            too_many.extend_from_slice(&0_i32.to_le_bytes());
            assert_eq!(
                parse_ret_errno(&call(&mut bsd_u, 6, &too_many, &[&in_fds], &[24]).raw_out),
                (-1, BsdErrno::Inval as u32)
            );
        }
    }

    #[test]
    fn bsd_sockopt_roundtrip_unknown_and_short_payloads() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));
        let mut tcp_in = Vec::new();
        tcp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        tcp_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        tcp_in.extend_from_slice(&6_u32.to_le_bytes());
        let (tcp_fd, _) = parse_ret_errno(&call(&mut bsd_u, 2, &tcp_in, &[], &[]).raw_out);
        let mut udp_in = Vec::new();
        udp_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        udp_in.extend_from_slice(&BSD_SOCK_DGRAM.to_le_bytes());
        udp_in.extend_from_slice(&17_u32.to_le_bytes());
        let (udp_fd, _) = parse_ret_errno(&call(&mut bsd_u, 2, &udp_in, &[], &[]).raw_out);

        let opt_hdr = |fd: i32, level: u32, opt: u32| -> Vec<u8> {
            let mut v = Vec::with_capacity(12);
            v.extend_from_slice(&fd.to_le_bytes());
            v.extend_from_slice(&level.to_le_bytes());
            v.extend_from_slice(&opt.to_le_bytes());
            v
        };

        // TCP_NODELAY 1/0 round-trip on stream; rejected with OpNotSupp on datagram.
        let nodelay = opt_hdr(tcp_fd, super::BSD_IPPROTO_TCP, super::BSD_TCP_NODELAY);
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &nodelay, &[&1_u32.to_le_bytes()], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            call(&mut bsd_u, 17, &nodelay, &[], &[4]).out_buffers_b[0],
            1_u32.to_le_bytes()
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &nodelay, &[&0_u32.to_le_bytes()], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            call(&mut bsd_u, 17, &nodelay, &[], &[4]).out_buffers_b[0],
            0_u32.to_le_bytes()
        );
        let udp_nodelay = opt_hdr(udp_fd, super::BSD_IPPROTO_TCP, super::BSD_TCP_NODELAY);
        assert_eq!(
            parse_ret_errno(
                &call(&mut bsd_u, 21, &udp_nodelay, &[&1_u32.to_le_bytes()], &[]).raw_out
            ),
            (-1, BsdErrno::OpNotSupp as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 17, &udp_nodelay, &[], &[4]).raw_out),
            (-1, BsdErrno::OpNotSupp as u32)
        );

        // SOL_SOCKET bool/u32/linger/timeo/read-only round-trips.
        for opt in [
            super::BSD_SO_REUSEADDR,
            super::BSD_SO_KEEPALIVE,
            super::BSD_SO_BROADCAST,
            super::BSD_SO_NOSIGPIPE,
        ] {
            let hdr = opt_hdr(tcp_fd, super::BSD_SOL_SOCKET, opt);
            assert_eq!(
                parse_ret_errno(&call(&mut bsd_u, 21, &hdr, &[&1_u32.to_le_bytes()], &[]).raw_out),
                (0, BsdErrno::Success as u32)
            );
            assert_eq!(
                call(&mut bsd_u, 17, &hdr, &[], &[4]).out_buffers_b[0],
                1_u32.to_le_bytes()
            );
        }
        for opt in [super::BSD_SO_SNDBUF, super::BSD_SO_RCVBUF] {
            let hdr = opt_hdr(tcp_fd, super::BSD_SOL_SOCKET, opt);
            assert_eq!(
                parse_ret_errno(
                    &call(&mut bsd_u, 21, &hdr, &[&131_072_u32.to_le_bytes()], &[]).raw_out
                ),
                (0, BsdErrno::Success as u32)
            );
            assert_eq!(
                call(&mut bsd_u, 17, &hdr, &[], &[4]).out_buffers_b[0],
                131_072_u32.to_le_bytes()
            );
        }
        let linger_hdr = opt_hdr(tcp_fd, super::BSD_SOL_SOCKET, super::BSD_SO_LINGER);
        let mut linger_val = Vec::new();
        linger_val.extend_from_slice(&1_u32.to_le_bytes());
        linger_val.extend_from_slice(&5_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &linger_hdr, &[&linger_val], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            call(&mut bsd_u, 17, &linger_hdr, &[], &[8]).out_buffers_b[0],
            linger_val
        );
        for opt in [super::BSD_SO_SNDTIMEO, super::BSD_SO_RCVTIMEO] {
            let hdr = opt_hdr(tcp_fd, super::BSD_SOL_SOCKET, opt);
            let tv = [1_u8, 2, 3, 4, 5, 6, 7, 8];
            assert_eq!(
                parse_ret_errno(&call(&mut bsd_u, 21, &hdr, &[&tv], &[]).raw_out),
                (0, BsdErrno::Success as u32)
            );
            assert_eq!(call(&mut bsd_u, 17, &hdr, &[], &[8]).out_buffers_b[0], tv);
            for (sec, usec, ret) in [
                (0_i64, 1_000_000_i64, (-1, BsdErrno::Dom as u32)),
                (0, -1, (-1, BsdErrno::Dom as u32)),
                (-1, 0, (-1, BsdErrno::Dom as u32)),
                (0, 999_999, (0, BsdErrno::Success as u32)),
            ] {
                let val = [sec.to_le_bytes(), usec.to_le_bytes()].concat();
                let resp = call(&mut bsd_u, 21, &hdr, &[&val], &[]);
                assert_eq!(parse_ret_errno(&resp.raw_out), ret, "{sec} s {usec} us");
            }
            assert_eq!(
                parse_ret_errno(&call(&mut bsd_u, 21, &hdr, &[&[0_u8; 4]], &[]).raw_out),
                (-1, BsdErrno::Inval as u32)
            );
        }
        assert_eq!(
            call(
                &mut bsd_u,
                17,
                &opt_hdr(tcp_fd, super::BSD_SOL_SOCKET, super::BSD_SO_ERROR),
                &[],
                &[4]
            )
            .out_buffers_b[0],
            0_u32.to_le_bytes()
        );
        assert_eq!(
            call(
                &mut bsd_u,
                17,
                &opt_hdr(tcp_fd, super::BSD_SOL_SOCKET, super::BSD_SO_TYPE),
                &[],
                &[4]
            )
            .out_buffers_b[0],
            BSD_SOCK_STREAM.to_le_bytes()
        );

        // Short payload -> EINVAL; unknown option -> ENOPROTOOPT.
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &nodelay, &[&[1_u8; 2]], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &linger_hdr, &[&[1_u8; 4]], &[]).raw_out),
            (-1, BsdErrno::Inval as u32)
        );
        let unknown = opt_hdr(tcp_fd, super::BSD_SOL_SOCKET, 0x9999);
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 21, &unknown, &[&1_u32.to_le_bytes()], &[]).raw_out),
            (-1, BsdErrno::NoProtoOpt as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 17, &unknown, &[], &[4]).raw_out),
            (-1, BsdErrno::NoProtoOpt as u32)
        );
    }

    #[test]
    fn bsd_tracks_offline_rejections_and_infinite_timeout_immediate_returns() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        let mut bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));
        assert_eq!(state.lock().unwrap().offline_rejections(), 0);
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            0
        );

        let mut sock_in = Vec::new();
        sock_in.extend_from_slice(&BSD_AF_INET.to_le_bytes());
        sock_in.extend_from_slice(&BSD_SOCK_STREAM.to_le_bytes());
        sock_in.extend_from_slice(&0_u32.to_le_bytes());
        let (fd, err) = parse_ret_errno(&call(&mut bsd_u, 2, &sock_in, &[], &[]).raw_out);
        assert_eq!(err, BsdErrno::Success as u32);
        assert_eq!(state.lock().unwrap().offline_rejections(), 0);

        // Invalid fd returns EBADF and does NOT increment offline_rejections.
        let mut bad_fd_in = Vec::new();
        bad_fd_in.extend_from_slice(&99_i32.to_le_bytes());
        bad_fd_in.extend_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 14, &bad_fd_in, &[], &[]).raw_out),
            (-1, BsdErrno::Badf as u32)
        );
        assert_eq!(state.lock().unwrap().offline_rejections(), 0);

        // Offline operations on open fd increment offline_rejections deterministically.
        let mut fd_flags = Vec::new();
        fd_flags.extend_from_slice(&fd.to_le_bytes());
        fd_flags.extend_from_slice(&0_u32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 14, &fd.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::NetDown as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 8, &fd_flags, &[], &[]).raw_out),
            (-1, BsdErrno::NotConn as u32)
        );
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 24, &fd.to_le_bytes(), &[], &[]).raw_out),
            (-1, BsdErrno::NotConn as u32)
        );
        assert_eq!(state.lock().unwrap().offline_rejections(), 3);

        // Select: finite timeout (timeout_is_null = 0) does NOT increment counter;
        // infinite timeout (timeout_is_null = 1) DOES increment counter.
        let mut sel_finite = vec![0_u8; 25];
        sel_finite[0..4].copy_from_slice(&1_i32.to_le_bytes());
        sel_finite[8..16].copy_from_slice(&0_i64.to_le_bytes());
        sel_finite[16..24].copy_from_slice(&500_i64.to_le_bytes());
        sel_finite[24] = 0;
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 5, &sel_finite, &[], &[8]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            0
        );

        let mut sel_inf = vec![0_u8; 25];
        sel_inf[0..4].copy_from_slice(&1_i32.to_le_bytes());
        sel_inf[8..16].copy_from_slice(&(-1_i64).to_le_bytes());
        sel_inf[16..24].copy_from_slice(&(-1_i64).to_le_bytes());
        sel_inf[24] = 1;
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 5, &sel_inf, &[], &[8]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            1
        );

        // Poll with nfds == 0: finite timeout (0, +10) -> 0; infinite timeout (-1) -> increments.
        let mut poll_zero_finite = Vec::new();
        poll_zero_finite.extend_from_slice(&0_i32.to_le_bytes());
        poll_zero_finite.extend_from_slice(&0_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_zero_finite, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            1
        );

        let mut poll_zero_inf = Vec::new();
        poll_zero_inf.extend_from_slice(&0_i32.to_le_bytes());
        poll_zero_inf.extend_from_slice(&(-1_i32).to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_zero_inf, &[], &[]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            2
        );

        // Poll with valid open fd: finite timeout (10 ms) -> 0 ready, counter unchanged;
        // infinite timeout (-1) -> 0 ready, counter increments.
        let mut pfd_valid = Vec::new();
        pfd_valid.extend_from_slice(&fd.to_le_bytes());
        pfd_valid.extend_from_slice(&1_u16.to_le_bytes());
        pfd_valid.extend_from_slice(&0_u16.to_le_bytes());
        let mut poll_one_finite = Vec::new();
        poll_one_finite.extend_from_slice(&1_i32.to_le_bytes());
        poll_one_finite.extend_from_slice(&10_i32.to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_one_finite, &[&pfd_valid], &[8]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            2
        );

        let mut poll_one_inf = Vec::new();
        poll_one_inf.extend_from_slice(&1_i32.to_le_bytes());
        poll_one_inf.extend_from_slice(&(-1_i32).to_le_bytes());
        assert_eq!(
            parse_ret_errno(&call(&mut bsd_u, 6, &poll_one_inf, &[&pfd_valid], &[8]).raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            3
        );

        // Poll with invalid fd + infinite timeout (-1): POLLNVAL checked first -> ready_count == 1
        // and infinite_timeout_immediate_returns MUST NOT increment.
        let mut pfd_invalid = Vec::new();
        pfd_invalid.extend_from_slice(&77_i32.to_le_bytes());
        pfd_invalid.extend_from_slice(&1_u16.to_le_bytes());
        pfd_invalid.extend_from_slice(&0_u16.to_le_bytes());
        let inv_resp = call(&mut bsd_u, 6, &poll_one_inf, &[&pfd_invalid], &[8]);
        assert_eq!(
            parse_ret_errno(&inv_resp.raw_out),
            (1, BsdErrno::Success as u32)
        );
        assert_eq!(
            u16::from_le_bytes([inv_resp.out_buffers_b[0][6], inv_resp.out_buffers_b[0][7]]),
            super::BSD_POLLNVAL
        );
        assert_eq!(
            state.lock().unwrap().infinite_timeout_immediate_returns(),
            3
        );
    }

    #[test]
    fn bsd_select_caps_output_fd_set_buffers_to_max_bsd_fds_bitmap_size() {
        use crate::ipc::wire::BufferDescriptorABW;
        use crate::services::test_harness::{
            BUF_B0_VA, MockGuestMem, build_cmif_req, open_direct_session, send_cmif,
        };

        let state = Arc::new(Mutex::new(BsdState::new()));
        let bsd_u = BsdService::new("bsd:u", true, Arc::clone(&state));

        let mut sel = vec![0_u8; 32];
        sel[0..4].copy_from_slice(&8_i32.to_le_bytes());
        sel[24] = 1; // timeout_is_null
        let huge_len = 1_usize << 28; // 256 MiB malicious guest Buffer B descriptor

        // 1. Direct `handle_select` call proves bounded 16-byte allocation (`MAX_BSD_FDS / 8`)
        //    and zero host OOM for huge guest Buffer B lengths.
        let req = crate::ipc::IpcRequest {
            is_tipc: false,
            cmd_id: 5,
            raw_in: &sel,
            buffers_a: &[],
            buffer_b_lens: &[8, 16, huge_len],
            buffers_x: &[],
            buffer_c_lens: &[],
            copy_handles: &[],
            move_handles: &[],
            caller_pid: None,
            domain_in_objects: &[],
        };
        let (resp, delay_ms) = bsd_u.handle_select_inner(&req);
        assert_eq!(delay_ms, super::BSD_POLL_OFFLINE_SLICE_MS);
        assert_eq!(
            parse_ret_errno(&resp.raw_out),
            (0, BsdErrno::Success as u32)
        );
        assert_eq!(resp.out_buffers_b.len(), 3);
        assert_eq!(resp.out_buffers_b[0], (0, vec![0_u8; 8]));
        assert_eq!(resp.out_buffers_b[1], (1, vec![0_u8; 16]));
        assert_eq!(resp.out_buffers_b[2], (2, vec![0_u8; MAX_BSD_FDS / 8]));
        assert_eq!(resp.out_buffers_b[2].1.len(), 16);

        // 2. End-to-end CMIF dispatch with a 256 MiB Buffer B descriptor zeroes only the first
        //    16 bytes and leaves trailing guest memory untouched without OOM.
        let (mut kernel, caller) = make_kernel(viberden_hw_spec::PlatformFacts::SWITCH1);
        let mut router = crate::ipc::IpcRouter::new().unwrap();
        let _set = crate::services::register_default_services(router.registry_mut()).unwrap();
        let (_gh, sess) = open_direct_session(&mut kernel, &mut router, "bsd:u");
        let mut mem = MockGuestMem::new();
        mem.write_raw(BUF_B0_VA, &[0xAA_u8; 32]);
        let huge_b = BufferDescriptorABW {
            size: u64::try_from(huge_len).unwrap(),
            address: BUF_B0_VA,
            flags: 0,
        };
        let frame = build_cmif_req(false, &[], &[], &[], &[huge_b], &[], 5, &sel);
        let cmif_resp = send_cmif(&mut router, &mut kernel, caller, sess, &mut mem, &frame);
        assert_eq!(
            parse_ret_errno(&cmif_resp.raw_out),
            (0, BsdErrno::Success as u32)
        );
        let after = mem.read_raw(BUF_B0_VA, 32);
        assert_eq!(&after[..16], &[0_u8; 16]);
        assert_eq!(&after[16..], &[0xAA_u8; 16]);

        // 3. nfds == MAX_BSD_FDS (128) succeeds; nfds > MAX_BSD_FDS (129) with a 128 B fd_set
        //    buffer and negative nfds both return EINVAL (#216 D-W21-2).
        let make_sel_raw = |nfds: i32| {
            let mut raw = Vec::new();
            raw.extend_from_slice(&nfds.to_le_bytes());
            raw.extend_from_slice(&0_u32.to_le_bytes());
            raw.extend_from_slice(&0_i64.to_le_bytes());
            raw.extend_from_slice(&0_i64.to_le_bytes());
            raw.push(0_u8);
            raw
        };
        for (nfds, expected_ret, expected_errno, expect_out_bufs) in [
            (128_i32, 0_i32, BsdErrno::Success as u32, 1usize),
            (129_i32, -1_i32, BsdErrno::Inval as u32, 0usize),
            (-1_i32, -1_i32, BsdErrno::Inval as u32, 0usize),
        ] {
            let sel_raw = make_sel_raw(nfds);
            let req = crate::ipc::IpcRequest {
                is_tipc: false,
                cmd_id: 5,
                raw_in: &sel_raw,
                buffers_a: &[],
                buffer_b_lens: &[128],
                buffers_x: &[],
                buffer_c_lens: &[],
                copy_handles: &[],
                move_handles: &[],
                caller_pid: None,
                domain_in_objects: &[],
            };
            let (resp, _) = bsd_u.handle_select_inner(&req);
            assert_eq!(
                parse_ret_errno(&resp.raw_out),
                (expected_ret, expected_errno)
            );
            assert_eq!(resp.out_buffers_b.len(), expect_out_bufs);
        }
    }

    fn make_poll_req<'a>(raw_in: &'a [u8], bufs_a: &'a [Vec<u8>]) -> crate::ipc::IpcRequest<'a> {
        crate::ipc::IpcRequest {
            is_tipc: false,
            cmd_id: 6,
            caller_pid: None,
            raw_in,
            buffers_x: &[],
            buffers_a: bufs_a,
            buffer_b_lens: &[8],
            buffer_c_lens: &[],
            copy_handles: &[],
            move_handles: &[],
            domain_in_objects: &[],
        }
    }

    #[test]
    fn bsd_poll_and_select_delay_reply_on_nonzero_timeout_and_skip_when_ready_or_zero() {
        let state = Arc::new(Mutex::new(BsdState::new()));
        let event_fd = state
            .lock()
            .unwrap()
            .alloc_slot(super::Descriptor::Event(Arc::new(Mutex::new(
                super::EventFd {
                    counter: 0,
                    semaphore: false,
                    nonblocking: true,
                },
            ))))
            .unwrap();
        let sock_fd = state
            .lock()
            .unwrap()
            .alloc_slot(super::Descriptor::Socket(super::OfflineSocket {
                domain: BSD_AF_INET,
                socket_type: BSD_SOCK_STREAM,
                protocol: 0,
                non_blocking: false,
                bound_addr: None,
                listening: false,
                exempt: false,
                shutdown_mask: 0,
                opts: super::OfflineSockOpts::default(),
            }))
            .unwrap();
        let svc = BsdService::new("bsd:u", true, Arc::clone(&state));

        // 1. Unready EventFd with timeout == 0 -> immediate return (delay_ms == 0).
        let mut ev_pfd = event_fd.to_le_bytes().to_vec();
        ev_pfd.extend_from_slice(&1_u32.to_le_bytes());
        let bufs_ev = [ev_pfd];
        let raw_zero = [1_i32.to_le_bytes(), 0_i32.to_le_bytes()].concat();
        assert_eq!(
            svc.handle_poll_inner(&make_poll_req(&raw_zero, &bufs_ev)).1,
            0
        );

        // 2. Unready EventFd with infinite timeout -> bounded 5 ms slice.
        let raw_inf = [1_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat();
        assert_eq!(
            svc.handle_poll_inner(&make_poll_req(&raw_inf, &bufs_ev)).1,
            super::BSD_POLL_EVENTFD_SLICE_MS
        );

        // 3. Unready offline Socket with infinite timeout -> bounded 25 ms slice; 10 ms -> 10 ms.
        let mut socket_entry = sock_fd.to_le_bytes().to_vec();
        socket_entry.extend_from_slice(&1_u32.to_le_bytes());
        let bufs_sock = [socket_entry];
        assert_eq!(
            svc.handle_poll_inner(&make_poll_req(&raw_inf, &bufs_sock))
                .1,
            super::BSD_POLL_OFFLINE_SLICE_MS
        );
        let raw_10ms = [1_i32.to_le_bytes(), 10_i32.to_le_bytes()].concat();
        assert_eq!(
            svc.handle_poll_inner(&make_poll_req(&raw_10ms, &bufs_sock))
                .1,
            10
        );

        // 4. End-to-end CMIF Poll puts caller thread to sleep until system_tick + delay_ticks.
        let (mut kernel, caller) = make_kernel(PlatformFacts::SWITCH1);
        let mut router = crate::ipc::IpcRouter::new().unwrap();
        let state_ref = Arc::clone(&state);
        router
            .registry_mut()
            .register("bsd:u", move || {
                Box::new(BsdService::new("bsd:u", true, Arc::clone(&state_ref)))
            })
            .unwrap();
        let (_gh, sess) =
            crate::services::test_harness::open_direct_session(&mut kernel, &mut router, "bsd:u");
        let mut mem = crate::services::test_harness::MockGuestMem::new();
        let resp = call_session(
            &mut router,
            &mut kernel,
            caller,
            sess,
            &mut mem,
            6,
            &raw_inf,
            &[&bufs_ev[0]],
            &[8],
        );
        assert_eq!(resp.result, ResultCode::SUCCESS);
        let expected_wake = u64::from(kernel.platform().cntfrq_hz)
            .saturating_mul(super::BSD_POLL_EVENTFD_SLICE_MS)
            / 1_000;
        assert_eq!(kernel.pending_reply_tick(), Some(expected_wake));
    }
}
